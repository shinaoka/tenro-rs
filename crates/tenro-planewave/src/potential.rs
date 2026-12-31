//! Hartree and LDA potential and energy terms on the dense box.
//!
//! The formulas are those of the specification book
//! (`ab-initio-common-rust-substrate` at `SPEC_VERSION`
//! `f48f8f6a72d37e251842fdb51e85fc624b3d71b4`, Hamiltonian and density:
//! "Fourier conventions", "Potentials"):
//!
//! ```text
//! V_H(G) = 4 pi n_G / G^2  (G != 0, G = 0 dropped)
//! E_H    = (Omega / 2) sum_{G != 0} 4 pi |n_G|^2 / G^2
//! E_xc   = (Omega / N) sum_r n(r) eps_xc(n(r))
//! V_xc(r) = d(n eps_xc)/dn = vrho_xc(n(r))
//! ```
//!
//! with `n_G = (1/N) sum_r n(r) exp(-i G.r)` on the dense sphere. The XC
//! functional is evaluated by `xcx` (Slater exchange and Perdew-Wang 1992
//! correlation for `LDA-PW`, unpolarized). `xcx` returns zero energy and zero
//! potential for densities below its `1e-15` threshold, including negative
//! values; the C1 admissible-density cut of the book and spin/GGA terms belong
//! to step 2b.5. A non-finite (NaN or infinite) density is rejected with
//! [`PlanewaveError::NonFinite`] before Hartree or XC evaluation.
//!
//! The potential is the derivative of the discrete energy with respect to the
//! dense-grid density values: `dE_H/dn(r) = (Omega/N) V_H(r)` and
//! `dE_xc/dn(r) = (Omega/N) V_xc(r)`. The stored SIRIUS field
//! `xc_energy_density` is the energy per particle `eps_xc`; the total energy is
//! `(Omega/N) sum_r n(r) eps_xc(r)`. SIRIUS clips negative densities in its XC
//! kernel and returns the uncut derivative; this slice evaluates `xcx`
//! directly, so densities below `1e-15` (including negative values) contribute
//! zero energy and potential, while non-finite densities are rejected (the C1
//! admissible-density cut belongs to step 2b.5).
//!
//! `V_eff = V_loc + V_H + V_xc` is assembled on the dense box and brought to
//! the wavefunction (coarse) box with the T2.1 map
//! [`BoxMap::dense_to_coarse`], the adjoint of the smooth-density zero
//! padding. SIRIUS symmetrizes its stored effective potential over the crystal
//! space group and stores it on the dense sphere (components outside the sphere
//! are cut); the part-2a field here is the direct sum (no symmetry) on the same
//! dense sphere, and comparisons with the stored field apply both the symmetry
//! projection and the dense-sphere cut.

use std::f64::consts::PI;
use std::sync::Arc;

use tenferro_cpu::CpuEngine;
use tenferro_tensor::Complex64;
use tenro_atomdata::{Species, XcLabel};
use tenro_crystal::Cell;
use xcx::{Functional, FunctionalId, Spin, XcInput};

use crate::atoms::VlocSum;
use crate::comm::ProcessGrid;
use crate::error::PlanewaveError;
use crate::fft::{DenseFft, DenseLayout};
use crate::fields::{BoxMap, GField, RealField, g_to_real, real_to_g};
use crate::sphere::{FftBox, GSphere, Sphere};

/// Unpolarized LDA functional evaluated on the dense grid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum XcFunctional {
    /// Slater exchange + Perdew-Wang 1992 correlation (`LDA-PW`,
    /// `XC_LDA_X` + `XC_LDA_C_PW`).
    LdaPw,
}

impl XcFunctional {
    /// Map a dataset label to an unpolarized LDA functional of part 2a.
    ///
    /// # Errors
    ///
    /// Returns [`PlanewaveError::Unsupported`] for labels other than `LDA-PW`
    /// (GGA, spin and other LDA parametrizations are outside step 2a.7).
    pub fn from_label(label: &XcLabel) -> Result<Self, PlanewaveError> {
        match label {
            XcLabel::LdaPw => Ok(Self::LdaPw),
            _ => Err(PlanewaveError::Unsupported {
                what: "XC functional other than LDA-PW (step 2b.5)",
            }),
        }
    }
}

/// Energy terms of the dense-grid potential for a given density.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PotentialEnergies {
    /// Hartree energy `E_H` in Ha.
    pub hartree: f64,
    /// Hartree integral `(Omega/N) sum_r n V_H = 2 E_H` in Ha.
    pub hartree_integral: f64,
    /// Exchange-correlation energy `E_xc` in Ha.
    pub xc: f64,
    /// Local-potential integral `(Omega/N) sum_r n V_loc` in Ha.
    pub local: f64,
    /// XC-potential integral `(Omega/N) sum_r n V_xc` in Ha.
    pub xc_integral: f64,
    /// Effective-potential integral `(Omega/N) sum_r n V_eff` in Ha.
    pub effective_integral: f64,
}

/// Caller-owned dense and coarse fields written by [`Potential::compute_into`].
pub struct PotentialFields {
    v_local: RealField,
    v_hartree: RealField,
    v_xc: RealField,
    v_eff: RealField,
    v_eff_coarse: RealField,
    xc_energy_density: RealField,
}

impl PotentialFields {
    /// Allocate zero-filled fields on the dense and coarse boxes.
    pub fn new(dense: FftBox, coarse: FftBox) -> Result<Self, PlanewaveError> {
        Ok(Self {
            v_local: RealField::zeros(dense, 1)?,
            v_hartree: RealField::zeros(dense, 1)?,
            v_xc: RealField::zeros(dense, 1)?,
            v_eff: RealField::zeros(dense, 1)?,
            v_eff_coarse: RealField::zeros(coarse, 1)?,
            xc_energy_density: RealField::zeros(dense, 1)?,
        })
    }

    /// Local ionic potential on the dense box.
    pub fn v_local(&self) -> &RealField {
        &self.v_local
    }

    /// Hartree potential on the dense box.
    pub fn v_hartree(&self) -> &RealField {
        &self.v_hartree
    }

    /// XC potential on the dense box.
    pub fn v_xc(&self) -> &RealField {
        &self.v_xc
    }

    /// `V_eff = V_loc + V_H + V_xc` on the dense box.
    pub fn v_eff(&self) -> &RealField {
        &self.v_eff
    }

    /// `V_eff` on the wavefunction (coarse) box through the T2.1 map.
    pub fn v_eff_coarse(&self) -> &RealField {
        &self.v_eff_coarse
    }

    /// XC energy per particle `eps_xc` on the dense box (the field SIRIUS
    /// stores as `xc_energy_density`; `E_xc = (Omega/N) sum n eps_xc`).
    pub fn xc_energy_density(&self) -> &RealField {
        &self.xc_energy_density
    }
}

/// Hartree, LDA XC and effective-potential plan on the dense box.
pub struct Potential {
    volume: f64,
    dense: FftBox,
    coarse: FftBox,
    sphere: Arc<Sphere>,
    dense_fft: DenseFft,
    box_map: BoxMap,
    hartree_factor: Vec<f64>,
    exchange: Functional,
    correlation: Functional,
    g_scratch: GField,
}

impl Potential {
    /// Build the dense-grid potential plan.
    ///
    /// `sphere` is the dense density sphere, `dense` the dense FFT box and
    /// `coarse` the wavefunction box. `dense_layout` and `grid` must be the
    /// serial layouts of part 2a.
    ///
    /// # Errors
    ///
    /// Returns [`PlanewaveError::InvalidData`] if the volume is not positive
    /// and finite, [`PlanewaveError::ModeMismatch`] if `sphere` is not
    /// [`GSphere::Full`], and propagates box, map, field and functional
    /// construction errors.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        cell: &Cell,
        sphere: Arc<Sphere>,
        dense: FftBox,
        coarse: FftBox,
        dense_layout: Arc<DenseLayout>,
        grid: Arc<ProcessGrid>,
        xc: XcFunctional,
    ) -> Result<Self, PlanewaveError> {
        let volume = cell.volume();
        if !volume.is_finite() || volume <= 0.0 {
            return Err(PlanewaveError::InvalidData {
                what: "cell volume must be positive and finite",
            });
        }
        if sphere.mode() != GSphere::Full {
            return Err(PlanewaveError::ModeMismatch {
                expected: GSphere::Full,
                found: sphere.mode(),
            });
        }
        let dense_fft = DenseFft::new(Arc::clone(&dense_layout), Arc::clone(&sphere), dense)?;
        let box_map = BoxMap::new(coarse, dense, Arc::clone(&dense_layout), grid)?;
        let reciprocal = *cell.reciprocal();
        let g0 = sphere.g0_index();
        let mut hartree_factor = Vec::with_capacity(sphere.len());
        for (row, &g) in sphere.g_vecs().iter().enumerate() {
            if Some(row) == g0 {
                hartree_factor.push(0.0);
                continue;
            }
            let q = [f64::from(g[0]), f64::from(g[1]), f64::from(g[2])];
            let q_cart = [
                q[0] * reciprocal[0][0] + q[1] * reciprocal[1][0] + q[2] * reciprocal[2][0],
                q[0] * reciprocal[0][1] + q[1] * reciprocal[1][1] + q[2] * reciprocal[2][1],
                q[0] * reciprocal[0][2] + q[1] * reciprocal[1][2] + q[2] * reciprocal[2][2],
            ];
            let q2 = q_cart[0] * q_cart[0] + q_cart[1] * q_cart[1] + q_cart[2] * q_cart[2];
            if !q2.is_finite() || q2 <= 0.0 {
                return Err(PlanewaveError::InvalidData {
                    what: "non-zero G vector has zero squared length",
                });
            }
            hartree_factor.push(4.0 * PI / q2);
        }
        let (exchange, correlation) = match xc {
            XcFunctional::LdaPw => (
                Functional::new(FunctionalId::LdaX, Spin::Unpolarized)?,
                Functional::new(FunctionalId::LdaCPw, Spin::Unpolarized)?,
            ),
        };
        let g_scratch = GField::zeros(Arc::clone(&sphere), 1)?;
        Ok(Self {
            volume,
            dense,
            coarse,
            sphere,
            dense_fft,
            box_map,
            hartree_factor,
            exchange,
            correlation,
            g_scratch,
        })
    }

    /// Dense FFT box.
    pub fn dense(&self) -> FftBox {
        self.dense
    }

    /// Wavefunction (coarse) FFT box.
    pub fn coarse(&self) -> FftBox {
        self.coarse
    }

    /// Dense density sphere.
    pub fn sphere(&self) -> &Arc<Sphere> {
        &self.sphere
    }

    /// Cell volume `Omega` in bohr^3.
    pub fn volume(&self) -> f64 {
        self.volume
    }

    fn validate_dense(&self, field: &RealField, what: &'static str) -> Result<(), PlanewaveError> {
        if field.box_() != self.dense {
            return Err(PlanewaveError::ShapeMismatch {
                what,
                expected: self.dense.len(),
                actual: field.box_().len(),
            });
        }
        if field.ncomp() != 1 {
            return Err(PlanewaveError::InvalidComponentCount {
                ncomp: field.ncomp(),
            });
        }
        Ok(())
    }

    fn validate_finite_density(&self, density: &RealField) -> Result<(), PlanewaveError> {
        if density.data_slice().iter().any(|value| !value.is_finite()) {
            return Err(PlanewaveError::NonFinite { what: "density" });
        }
        Ok(())
    }

    /// Hartree potential `V_H(r)` and energy `E_H` from `density` on the dense
    /// box, writing `V_H` into `v_hartree`. `G = 0` is dropped.
    ///
    /// # Errors
    ///
    /// Returns [`PlanewaveError::NonFinite`] if the density has a NaN or
    /// infinite value, shape errors for a wrong box or component count, and
    /// propagates FFT and tensor errors.
    pub fn hartree_into(
        &mut self,
        engine: &mut CpuEngine,
        density: &RealField,
        v_hartree: &mut RealField,
    ) -> Result<f64, PlanewaveError> {
        self.validate_dense(density, "dense density box")?;
        self.validate_dense(v_hartree, "Hartree potential box")?;
        self.validate_finite_density(density)?;
        real_to_g(&mut self.dense_fft, engine, density, &mut self.g_scratch)?;
        let mut sum = 0.0;
        {
            let data = self.g_scratch.data_mut();
            for (row, value) in data.iter_mut().enumerate() {
                let factor = self.hartree_factor[row];
                if factor == 0.0 {
                    *value = Complex64::new(0.0, 0.0);
                    continue;
                }
                sum += value.norm_sqr() * factor;
                *value = Complex64::new(value.re * factor, value.im * factor);
            }
        }
        g_to_real(&mut self.dense_fft, engine, &self.g_scratch, v_hartree)?;
        Ok(0.5 * self.volume * sum)
    }

    /// XC potential `V_xc(r)`, energy per particle `eps_xc(r)` and energy
    /// `E_xc` from `density` on the dense box.
    ///
    /// `v_xc` receives `vrho_xc(n(r))`; `xc_energy_density` receives
    /// `eps_xc(n(r))`, the field SIRIUS stores under that name.
    ///
    /// # Errors
    ///
    /// Returns [`PlanewaveError::NonFinite`] if the density has a NaN or
    /// infinite value, shape errors for a wrong box or component count, and
    /// propagates `xcx` evaluation errors.
    pub fn xc_into(
        &mut self,
        density: &RealField,
        v_xc: &mut RealField,
        xc_energy_density: &mut RealField,
    ) -> Result<f64, PlanewaveError> {
        self.validate_dense(density, "dense density box")?;
        self.validate_dense(v_xc, "XC potential box")?;
        self.validate_dense(xc_energy_density, "XC energy-density box")?;
        self.validate_finite_density(density)?;
        let rho = density.data_slice();
        let np = rho.len();
        let input = XcInput::lda(rho);
        let exchange = self.exchange.eval(np, &input)?;
        let correlation = self.correlation.eval(np, &input)?;
        let v_xc_data = v_xc.data_mut();
        let eps_data = xc_energy_density.data_mut();
        let mut energy = 0.0;
        for index in 0..np {
            let eps = exchange.exc[index] + correlation.exc[index];
            v_xc_data[index] = exchange.vrho[index] + correlation.vrho[index];
            eps_data[index] = eps;
            energy += rho[index] * eps;
        }
        Ok(self.volume / np as f64 * energy)
    }

    /// Local ionic potential `V_loc(r)` from `vloc` on the dense box.
    ///
    /// # Errors
    ///
    /// Returns shape errors for a wrong box or component count, and propagates
    /// the `V_loc(G)` sphere, range and FFT errors.
    pub fn local_into(
        &mut self,
        engine: &mut CpuEngine,
        vloc: &VlocSum,
        v_local: &mut RealField,
    ) -> Result<(), PlanewaveError> {
        self.validate_dense(v_local, "local potential box")?;
        vloc.evaluate_into(&self.sphere, &mut self.g_scratch)?;
        g_to_real(&mut self.dense_fft, engine, &self.g_scratch, v_local)
    }

    /// Assemble `V_eff = V_loc + V_H + V_xc` on the dense box and bring it to
    /// the wavefunction (coarse) box through [`BoxMap::dense_to_coarse`].
    ///
    /// # Errors
    ///
    /// Returns shape errors for wrong boxes or component counts, and propagates
    /// map and FFT errors.
    pub fn assemble_into(
        &mut self,
        engine: &mut CpuEngine,
        v_local: &RealField,
        v_hartree: &RealField,
        v_xc: &RealField,
        v_eff: &mut RealField,
        v_eff_coarse: &mut RealField,
    ) -> Result<(), PlanewaveError> {
        self.validate_dense(v_local, "local potential box")?;
        self.validate_dense(v_hartree, "Hartree potential box")?;
        self.validate_dense(v_xc, "XC potential box")?;
        self.validate_dense(v_eff, "effective potential box")?;
        if v_eff_coarse.box_() != self.coarse {
            return Err(PlanewaveError::ShapeMismatch {
                what: "coarse effective potential box",
                expected: self.coarse.len(),
                actual: v_eff_coarse.box_().len(),
            });
        }
        if v_eff_coarse.ncomp() != 1 {
            return Err(PlanewaveError::InvalidComponentCount {
                ncomp: v_eff_coarse.ncomp(),
            });
        }
        let local = v_local.data_slice();
        let hartree = v_hartree.data_slice();
        let xc = v_xc.data_slice();
        let out = v_eff.data_mut();
        for index in 0..out.len() {
            out[index] = local[index] + hartree[index] + xc[index];
        }
        self.box_map.dense_to_coarse(engine, v_eff, v_eff_coarse)
    }

    /// Compute all dense-grid fields and energy terms into caller-owned
    /// buffers.
    ///
    /// # Errors
    ///
    /// Propagates the errors of [`Self::hartree_into`], [`Self::xc_into`],
    /// [`Self::local_into`] and [`Self::assemble_into`].
    pub fn compute_into(
        &mut self,
        engine: &mut CpuEngine,
        density: &RealField,
        vloc: &VlocSum,
        fields: &mut PotentialFields,
    ) -> Result<PotentialEnergies, PlanewaveError> {
        let hartree = self.hartree_into(engine, density, &mut fields.v_hartree)?;
        let xc = self.xc_into(density, &mut fields.v_xc, &mut fields.xc_energy_density)?;
        self.local_into(engine, vloc, &mut fields.v_local)?;
        self.assemble_into(
            engine,
            &fields.v_local,
            &fields.v_hartree,
            &fields.v_xc,
            &mut fields.v_eff,
            &mut fields.v_eff_coarse,
        )?;
        let weight = self.volume / density.data_slice().len() as f64;
        let rho = density.data_slice();
        let mut hartree_integral = 0.0;
        let mut local = 0.0;
        let mut xc_integral = 0.0;
        let mut effective_integral = 0.0;
        for (index, &n) in rho.iter().enumerate() {
            hartree_integral += n * fields.v_hartree.data_slice()[index];
            local += n * fields.v_local.data_slice()[index];
            xc_integral += n * fields.v_xc.data_slice()[index];
            effective_integral += n * fields.v_eff.data_slice()[index];
        }
        Ok(PotentialEnergies {
            hartree,
            hartree_integral: weight * hartree_integral,
            xc,
            local: weight * local,
            xc_integral: weight * xc_integral,
            effective_integral: weight * effective_integral,
        })
    }
}

/// Sum of `V_loc(G)` over the atoms of a cell on `sphere`; helper for callers
/// that build a [`VlocSum`] from the same species list.
pub fn vloc_sum(
    cell: &Cell,
    species: &[Species],
    sphere: &Arc<Sphere>,
) -> Result<VlocSum, PlanewaveError> {
    let reciprocal = *cell.reciprocal();
    let mut max_q = 0.0f64;
    for &g in sphere.g_vecs() {
        let q = [f64::from(g[0]), f64::from(g[1]), f64::from(g[2])];
        let q_cart = [
            q[0] * reciprocal[0][0] + q[1] * reciprocal[1][0] + q[2] * reciprocal[2][0],
            q[0] * reciprocal[0][1] + q[1] * reciprocal[1][1] + q[2] * reciprocal[2][1],
            q[0] * reciprocal[0][2] + q[1] * reciprocal[1][2] + q[2] * reciprocal[2][2],
        ];
        let norm = (q_cart[0] * q_cart[0] + q_cart[1] * q_cart[1] + q_cart[2] * q_cart[2]).sqrt();
        max_q = max_q.max(norm);
    }
    let q_max = tenro_atomdata::bessel::extended_q_max(max_q);
    VlocSum::new(cell, species, q_max)
}
