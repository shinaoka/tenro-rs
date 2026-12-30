//! Atomic start density on the dense sphere and its dense box.
//!
//! The book's Start density (Hamiltonian and density) is
//!
//! ```text
//! n_G = c / Omega * sum_a exp(-i G.R_a) int 4 pi r^2 rho_at^a(r) j_0(Gr) dr,
//! Omega n_0 = N_el,
//! ```
//!
//! with `4 pi r^2 rho_at` from `PP_RHOATOM` and one factor `c` that sets the
//! electron number. The density is assembled on the density sphere (components
//! outside the sphere are dropped) and brought to the dense box through the
//! T2.1 map. A slightly negative real-space density is not clipped here.

use std::f64::consts::PI;
use std::fmt;
use std::sync::Arc;

use tenferro_cpu::CpuEngine;
use tenro_atomdata::Species;
use tenro_atomdata::bessel::{BesselTransformTable, DEFAULT_Q_SPACING, extended_q_max};
use tenro_crystal::Cell;

use super::{norm_sq, phase_from_fractional};
use crate::error::PlanewaveError;
use crate::fft::DenseFft;
use crate::fields::{GField, RealField, g_to_real};
use crate::sphere::GSphere;

/// Warning produced by the atomic start density.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum StartDensityWarning {
    /// For a neutral cell, the factor `c` that sets the electron number
    /// differs from 1 by more than 0.05.
    DensityFactor {
        /// Factor applied to the atomic densities.
        c: f64,
    },
}

impl fmt::Display for StartDensityWarning {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DensityFactor { c } => write!(
                f,
                "atomic start density factor c = {c:.6} differs from 1 by more than 0.05; the dataset or electron count is doubtful"
            ),
        }
    }
}

/// Atomic start density in G space on the density sphere and in real space on
/// the dense box.
#[derive(Debug)]
pub struct StartDensity {
    g_field: GField,
    real_field: RealField,
    c: f64,
    electron_number: f64,
    neutral: bool,
    warning: Option<StartDensityWarning>,
}

impl StartDensity {
    /// Start density on the dense sphere.
    pub fn g_field(&self) -> &GField {
        &self.g_field
    }

    /// Start density on the dense box (through the T2.1 map).
    pub fn real_field(&self) -> &RealField {
        &self.real_field
    }

    /// Factor `c` that sets the electron number.
    pub fn factor_c(&self) -> f64 {
        self.c
    }

    /// Requested electron number `N_el`.
    pub fn electron_number(&self) -> f64 {
        self.electron_number
    }

    /// Whether the calculation was marked neutral.
    pub fn is_neutral(&self) -> bool {
        self.neutral
    }

    /// Warning for a neutral cell with `|c - 1| > 0.05`.
    pub fn warning(&self) -> Option<StartDensityWarning> {
        self.warning
    }
}

/// Build the atomic start density of `cell` on `dense_fft`'s density sphere
/// and map it into the dense box.
///
/// `electron_number` is `N_el`; for a neutral cell use the sum of
/// `z_valence` over the cell's atoms and pass `neutral = true`. A missing
/// atomic density is a typed error. The warning for `|c - 1| > 0.05` is
/// returned for neutral cells; nothing is printed inside the library.
///
/// # Errors
///
/// Returns [`PlanewaveError::InvalidElectronNumber`] if `electron_number` is
/// negative or not finite, [`PlanewaveError::ModeMismatch`] if `dense_fft`'s
/// sphere is not [`GSphere::Full`], [`PlanewaveError::InvalidAtomSpecies`] for
/// an out-of-range species index, [`PlanewaveError::MissingAtomicDensity`] if
/// any species has no `PP_RHOATOM` data, [`PlanewaveError::ShapeMismatch`] if
/// the atomic density length disagrees with the radial grid,
/// [`PlanewaveError::ZeroAtomicDensity`] if the total atomic charge is not
/// positive and finite, [`PlanewaveError::InvalidData`] if the density sphere
/// has no `G = 0` or the electron-number check fails, and propagates radial
/// Bessel and FFT errors.
pub fn start_density(
    engine: &mut CpuEngine,
    dense_fft: &mut DenseFft,
    cell: &Cell,
    species: &[Species],
    electron_number: f64,
    neutral: bool,
) -> Result<StartDensity, PlanewaveError> {
    if !electron_number.is_finite() || electron_number < 0.0 {
        return Err(PlanewaveError::InvalidElectronNumber {
            value: electron_number,
        });
    }
    let sphere = Arc::clone(dense_fft.sphere());
    if sphere.mode() != GSphere::Full {
        return Err(PlanewaveError::ModeMismatch {
            expected: GSphere::Full,
            found: sphere.mode(),
        });
    }
    for (atom, entry) in cell.atoms().iter().enumerate() {
        if entry.species >= species.len() {
            return Err(PlanewaveError::InvalidAtomSpecies {
                atom,
                species: entry.species,
                species_count: species.len(),
            });
        }
    }
    let reciprocal = *cell.reciprocal();
    let mut max_q = 0.0f64;
    for &g in sphere.g_vecs() {
        let q_frac = [f64::from(g[0]), f64::from(g[1]), f64::from(g[2])];
        let q_cart = [
            q_frac[0] * reciprocal[0][0]
                + q_frac[1] * reciprocal[1][0]
                + q_frac[2] * reciprocal[2][0],
            q_frac[0] * reciprocal[0][1]
                + q_frac[1] * reciprocal[1][1]
                + q_frac[2] * reciprocal[2][1],
            q_frac[0] * reciprocal[0][2]
                + q_frac[1] * reciprocal[1][2]
                + q_frac[2] * reciprocal[2][2],
        ];
        max_q = max_q.max(norm_sq(q_cart).sqrt());
    }
    let q_max = extended_q_max(max_q);

    let mut tables = Vec::with_capacity(species.len());
    let mut atom_charges = Vec::with_capacity(species.len());
    for (index, item) in species.iter().enumerate() {
        if item.atomic.density.is_empty() {
            return Err(PlanewaveError::MissingAtomicDensity { species: index });
        }
        if item.atomic.density.len() != item.grid.len() {
            return Err(PlanewaveError::ShapeMismatch {
                what: "atomic density radial values",
                expected: item.grid.len(),
                actual: item.atomic.density.len(),
            });
        }
        let values: Vec<f64> = item
            .atomic
            .density
            .iter()
            .map(|&density| 4.0 * PI * density)
            .collect();
        let table = BesselTransformTable::new(&item.grid, &values, 0, q_max, DEFAULT_Q_SPACING)?;
        let charge = table.value(0.0)?;
        if !charge.is_finite() {
            return Err(PlanewaveError::ZeroAtomicDensity { total: charge });
        }
        tables.push(table);
        atom_charges.push(charge);
    }

    let mut raw_total = 0.0;
    for entry in cell.atoms() {
        raw_total += atom_charges[entry.species];
    }
    if !raw_total.is_finite() || raw_total <= 0.0 {
        return Err(PlanewaveError::ZeroAtomicDensity { total: raw_total });
    }
    let c = electron_number / raw_total;
    let scale = c / cell.volume();

    let mut g_field = GField::zeros(Arc::clone(&sphere), 1)?;
    {
        let data = g_field.data_mut();
        for (row, &g) in sphere.g_vecs().iter().enumerate() {
            let q_frac = [f64::from(g[0]), f64::from(g[1]), f64::from(g[2])];
            let q_cart = [
                q_frac[0] * reciprocal[0][0]
                    + q_frac[1] * reciprocal[1][0]
                    + q_frac[2] * reciprocal[2][0],
                q_frac[0] * reciprocal[0][1]
                    + q_frac[1] * reciprocal[1][1]
                    + q_frac[2] * reciprocal[2][1],
                q_frac[0] * reciprocal[0][2]
                    + q_frac[1] * reciprocal[1][2]
                    + q_frac[2] * reciprocal[2][2],
            ];
            let q_norm = norm_sq(q_cart).sqrt();
            let mut re = 0.0;
            let mut im = 0.0;
            for entry in cell.atoms() {
                let transform = tables[entry.species].value(q_norm)?;
                let phase = phase_from_fractional(entry.position, q_frac)?;
                re += transform * phase.re;
                im += transform * phase.im;
            }
            data[row] = tenferro_tensor::Complex64::new(scale * re, scale * im);
        }
    }
    let g0 = sphere.g0_index().ok_or(PlanewaveError::InvalidData {
        what: "density sphere has no G = 0",
    })?;
    let density_electrons = cell.volume() * g_field.data_slice()[g0].re;
    let tolerance = 1.0e-10 * electron_number.max(1.0);
    if (density_electrons - electron_number).abs() > tolerance {
        return Err(PlanewaveError::InvalidData {
            what: "start density does not have the requested electron number",
        });
    }

    let mut real_field = RealField::zeros(dense_fft.box_(), 1)?;
    g_to_real(dense_fft, engine, &g_field, &mut real_field)?;

    let warning = if neutral && (c - 1.0).abs() > 0.05 {
        Some(StartDensityWarning::DensityFactor { c })
    } else {
        None
    };
    Ok(StartDensity {
        g_field,
        real_field,
        c,
        electron_number,
        neutral,
        warning,
    })
}
