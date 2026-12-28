// Portions of this file are adapted from Wannier.jl
// (`src/tightbinding/Rspace_scheme.jl`, `src/tightbinding/construction.jl`,
// `src/interpolation/fourier_kernel.jl`, `src/tightbinding/Rspace_domain.jl`)
// at commit 873c02d74fb5f4991832208faf3eb0bd6842da70.
// Copyright (c) 2018 Antoine Levitt, Sami Siraj-Dine
// Copyright (c) 2021 Junfeng Qiao
// SPDX-License-Identifier: MIT
//!
//! Hamiltonian in the Wannier basis, cell images, interpolated bands and
//! velocities.
//!
//! The formulas follow the *After localization* section of the PAW Wannier
//! chapter and the notation section of the LCAO Wannier chapter of the book:
//!
//! ```text
//! H_W(k) = U(k)^dagger eps(k) U(k)
//! H(R)   = 1/N_k sum_k e^{-i k.R} H_W(k)
//! H(k)   = sum_R e^{i k.R} H(R) / degeneracy(R)
//! ```
//!
//! On a shifted mesh `k = k0 + q`, moving a hopping to an equivalent image
//! `R + T` multiplies it by `e^{-i k0.T}`; the direct transform above already
//! has this property. Boundary ties of the Wigner-Seitz supercell are kept as
//! separate images, each divided by its degeneracy, so the interpolated
//! Hamiltonian is Hermitian off the mesh. The cell-image selection and
//! degeneracy convention follow Wannier.jl (and therefore Wannier90's
//! documented `hr.dat` convention).
//!
//! Following the *After localization* section of the book, D4 uses the plain
//! Wigner-Seitz image choice for every pair (all images in the Wigner-Seitz
//! cell). The pair-dependent `MinimumDistance` choice (Wannier.jl's default)
//! is deferred.
//!
//! `k` is in fractional reciprocal coordinates, `R` is an integer lattice
//! vector, and the lattice is stored as rows in the same length unit as the
//! caller (bohr for [`tenro_crystal::Cell`]). Energies keep the caller's unit.
//! Velocities are `d eps / d k_cart`, in energy times the lattice length unit.

use std::collections::{HashMap, HashSet};

use tenferro_cpu::CpuEngine;
use tenferro_linalg::LinalgOps;
use tenferro_tensor::{Complex64, TypedTensor};
use tenro_crystal::{Cell, Matrix3, UniformMesh};

use crate::files::HrDat;
use crate::{ComplexMatrix, Result, WannierError};

const TAU: f64 = std::f64::consts::TAU;

/// Options of the Wigner-Seitz cell-image selection.
#[derive(Clone, Debug, PartialEq)]
pub struct ImageOptions {
    /// Initial radius of the supercell-translation search in each direction
    /// (`ws_search_size` in Wannier90; Wannier.jl's default is 3). The box is
    /// grown adaptively while a minimizer lies on its boundary.
    pub max_cell: usize,
    /// Tolerance for equidistant images, in the caller's length unit (bohr
    /// for [`tenro_crystal::Cell`], not Angstrom). This corresponds to
    /// Wannier90's `ws_distance_tol`; default `1e-5`.
    pub distance_tolerance: f64,
}

impl Default for ImageOptions {
    fn default() -> Self {
        Self {
            max_cell: 3,
            distance_tolerance: 1.0e-5,
        }
    }
}

/// Cell images of a k-point mesh in the Wigner-Seitz supercell.
///
/// Every image `R` in the Wigner-Seitz cell of the supercell lattice is kept,
/// including all boundary ties. Its degeneracy is the number of equivalent
/// shortest supercell images; interpolation divides the hopping of `R` by
/// this degeneracy.
#[derive(Clone, Debug, PartialEq)]
pub struct CellImages {
    r_vectors: Vec<[i32; 3]>,
    degeneracies: Vec<u32>,
}

impl CellImages {
    /// Builds cell images from explicit vectors and degeneracies.
    ///
    /// # Errors
    ///
    /// Rejects empty input, mismatched lengths, zero degeneracies and duplicate
    /// vectors.
    pub fn new(r_vectors: Vec<[i32; 3]>, degeneracies: Vec<u32>) -> Result<Self> {
        if r_vectors.is_empty() {
            return Err(WannierError::InvalidInput {
                context: "cell images must not be empty",
            });
        }
        if degeneracies.len() != r_vectors.len() {
            return Err(WannierError::DimensionMismatch {
                context: "cell image degeneracies",
                expected: r_vectors.len(),
                actual: degeneracies.len(),
            });
        }
        if degeneracies.contains(&0) {
            return Err(WannierError::InvalidInput {
                context: "cell image degeneracy must be positive",
            });
        }
        let mut seen = HashSet::with_capacity(r_vectors.len());
        for r in &r_vectors {
            if !seen.insert(*r) {
                return Err(WannierError::InvalidInput {
                    context: "duplicate cell image",
                });
            }
        }
        Ok(Self {
            r_vectors,
            degeneracies,
        })
    }

    /// Selects the Wigner-Seitz images of a uniform mesh.
    ///
    /// `lattice` holds the primitive lattice vectors as rows; `dims` are the
    /// numbers of k points along the three reciprocal axes. The supercell
    /// translations are `T = (n0*dims[0], n1*dims[1], n2*dims[2])` in integer
    /// primitive lattice coordinates. The search starts at
    /// `options.max_cell` and grows while a minimizing image lies on its
    /// boundary or the box does not yet cover the bounding ellipsoid of all
    /// images within the distance tolerance of the minimum. The selected set is
    /// then checked against a separate enumeration of that ellipsoid, so a
    /// truncated search is an error and not a silently smaller image set.
    ///
    /// # Errors
    ///
    /// Rejects an invalid lattice or mesh, invalid options, an index overflow,
    /// and an incomplete image set.
    pub fn wigner_seitz(
        lattice: Matrix3,
        dims: [usize; 3],
        options: &ImageOptions,
    ) -> Result<Self> {
        validate_lattice(lattice)?;
        if dims.contains(&0) {
            return Err(WannierError::InvalidInput {
                context: "mesh dimension must be positive",
            });
        }
        if options.max_cell == 0 {
            return Err(WannierError::InvalidInput {
                context: "max_cell must be positive",
            });
        }
        if !options.distance_tolerance.is_finite() || options.distance_tolerance <= 0.0 {
            return Err(WannierError::InvalidInput {
                context: "invalid image distance tolerance",
            });
        }
        dims[0]
            .checked_mul(dims[1])
            .and_then(|value| value.checked_mul(dims[2]))
            .ok_or(WannierError::InvalidInput {
                context: "mesh size overflow",
            })?;

        let dims_i64 = [
            i64::try_from(dims[0]).map_err(|_| WannierError::InvalidInput {
                context: "mesh dimension too large",
            })?,
            i64::try_from(dims[1]).map_err(|_| WannierError::InvalidInput {
                context: "mesh dimension too large",
            })?,
            i64::try_from(dims[2]).map_err(|_| WannierError::InvalidInput {
                context: "mesh dimension too large",
            })?,
        ];
        let max_cell = i64::try_from(options.max_cell).map_err(|_| WannierError::InvalidInput {
            context: "max_cell too large",
        })?;
        if max_cell
            .checked_mul(dims_i64.iter().copied().max().unwrap_or(1))
            .is_none()
        {
            return Err(WannierError::InvalidInput {
                context: "cell image index overflow",
            });
        }

        let tolerance = options.distance_tolerance;
        let (inverse, inverse_column_norms) = supercell_inverse(lattice, dims_i64)?;

        let mut included: Vec<([i32; 3], u32)> = Vec::new();
        for q0 in 0..dims_i64[0] {
            for q1 in 0..dims_i64[1] {
                for q2 in 0..dims_i64[2] {
                    let q = [q0, q1, q2];
                    let t_center = ellipsoid_center(lattice_cartesian(lattice, q), inverse);
                    let mut box_size = max_cell;
                    let mut growth = 0_u32;
                    loop {
                        let mut min_sq = f64::INFINITY;
                        for t0 in -box_size..=box_size {
                            for t1 in -box_size..=box_size {
                                for t2 in -box_size..=box_size {
                                    let r = offset_image(q, [t0, t1, t2], dims_i64)?;
                                    let r_cart = lattice_cartesian(lattice, r);
                                    let norm_sq = dot(r_cart, r_cart);
                                    if norm_sq < min_sq {
                                        min_sq = norm_sq;
                                    }
                                }
                            }
                        }
                        let min_distance = min_sq.sqrt();
                        let mut minimizers = Vec::new();
                        let mut on_boundary = false;
                        for t0 in -box_size..=box_size {
                            for t1 in -box_size..=box_size {
                                for t2 in -box_size..=box_size {
                                    let r = offset_image(q, [t0, t1, t2], dims_i64)?;
                                    let r_cart = lattice_cartesian(lattice, r);
                                    let distance = dot(r_cart, r_cart).sqrt();
                                    if (distance - min_distance).abs() < tolerance {
                                        if t0.abs() == box_size
                                            || t1.abs() == box_size
                                            || t2.abs() == box_size
                                        {
                                            on_boundary = true;
                                        }
                                        minimizers.push(r);
                                    }
                                }
                            }
                        }
                        // Any image within radius = min_distance + tolerance lies in
                        // this ellipsoid bound. Requiring the box to cover it makes
                        // the minimizer set complete, not only free of boundary ties.
                        let radius = min_distance + tolerance;
                        let mut required_box = 0_i64;
                        for axis in 0..3 {
                            let bound = t_center[axis].abs() + radius * inverse_column_norms[axis];
                            if !bound.is_finite() || bound.ceil() > i64::MAX as f64 {
                                return Err(WannierError::IncompleteCellImages {
                                    context: "adaptive image search overflow",
                                });
                            }
                            let bound = bound.ceil() as i64;
                            if bound > required_box {
                                required_box = bound;
                            }
                        }
                        if on_boundary || box_size < required_box {
                            growth += 1;
                            if growth > 32 {
                                return Err(WannierError::IncompleteCellImages {
                                    context: "adaptive image search did not terminate",
                                });
                            }
                            let doubled = box_size.checked_mul(2).ok_or(
                                WannierError::IncompleteCellImages {
                                    context: "adaptive image search overflow",
                                },
                            )?;
                            box_size = doubled.max(required_box);
                            continue;
                        }
                        let degeneracy = u32::try_from(minimizers.len()).map_err(|_| {
                            WannierError::InvalidInput {
                                context: "cell image degeneracy overflow",
                            }
                        })?;
                        for r in minimizers {
                            let r32 = [
                                i32::try_from(r[0]).map_err(|_| WannierError::InvalidInput {
                                    context: "cell image index overflow",
                                })?,
                                i32::try_from(r[1]).map_err(|_| WannierError::InvalidInput {
                                    context: "cell image index overflow",
                                })?,
                                i32::try_from(r[2]).map_err(|_| WannierError::InvalidInput {
                                    context: "cell image index overflow",
                                })?,
                            ];
                            included.push((r32, degeneracy));
                        }
                        break;
                    }
                }
            }
        }

        check_image_completeness(lattice, dims_i64, tolerance, &included)?;
        included.sort_by_key(|(r, _)| (r[0], r[1], r[2]));
        let (r_vectors, degeneracies): (Vec<_>, Vec<_>) = included.into_iter().unzip();
        Self::new(r_vectors, degeneracies)
    }

    /// Integer lattice vectors of the images, sorted lexicographically.
    pub fn r_vectors(&self) -> &[[i32; 3]] {
        &self.r_vectors
    }

    /// Degeneracy of each image.
    pub fn degeneracies(&self) -> &[u32] {
        &self.degeneracies
    }

    /// Number of images.
    pub fn len(&self) -> usize {
        self.r_vectors.len()
    }

    /// Always false: a cell-image set has at least one image.
    pub fn is_empty(&self) -> bool {
        false
    }
}

/// Wannier-basis Hamiltonian on the cell images of a k-point mesh.
///
/// `hoppings[r]` is the Wannier90 `H_mn(R)` in the caller's energy unit,
/// before division by the degeneracy of `R`. Interpolation uses
/// `H(k) = sum_R e^{2 pi i k.R} H(R) / degeneracy(R)`.
#[derive(Clone, Debug, PartialEq)]
pub struct WannierHamiltonian {
    lattice: Matrix3,
    images: CellImages,
    hoppings: Vec<ComplexMatrix>,
}

impl WannierHamiltonian {
    /// Builds the Wannier Hamiltonian from eigenvalues and gauge matrices.
    ///
    /// `mesh` supplies the actual k points (including a possible shift) in
    /// mesh order. `eigenvalues` is in eV or any caller unit, stored as
    /// `eigenvalues[k * num_bands + band]`. `gauge[k]` is the `num_bands` by
    /// `num_wann` isometric matrix `U(k)` (`U(k)^dagger U(k) = 1`) from
    /// localization/disentanglement (isolated bands have
    /// `num_bands == num_wann`). `U(k)` is relative to the input overlaps:
    /// after a projected start the caller passes `U_initial * unitaries`, and
    /// D3 supplies full `num_bands` rows with zeros outside the window.
    ///
    /// # Errors
    ///
    /// Rejects inconsistent shapes, non-finite values, non-isometric gauge
    /// matrices, an invalid lattice and cell-image selection errors.
    pub fn from_gauge(
        lattice: Matrix3,
        mesh: &UniformMesh,
        eigenvalues: &[f64],
        gauge: &[ComplexMatrix],
        options: &ImageOptions,
    ) -> Result<Self> {
        validate_lattice(lattice)?;
        let n_k = mesh.len();
        if gauge.len() != n_k {
            return Err(WannierError::DimensionMismatch {
                context: "gauge matrices",
                expected: n_k,
                actual: gauge.len(),
            });
        }
        let first = &gauge[0];
        let num_bands = first.nrows();
        let num_wann = first.ncols();
        if num_bands == 0 || num_wann == 0 {
            return Err(WannierError::InvalidInput {
                context: "gauge matrix must not be empty",
            });
        }
        let expected_eigenvalues =
            n_k.checked_mul(num_bands)
                .ok_or(WannierError::InvalidInput {
                    context: "eigenvalue count overflow",
                })?;
        if eigenvalues.len() != expected_eigenvalues {
            return Err(WannierError::DimensionMismatch {
                context: "eigenvalues",
                expected: expected_eigenvalues,
                actual: eigenvalues.len(),
            });
        }
        for matrix in gauge {
            if matrix.nrows() != num_bands || matrix.ncols() != num_wann {
                return Err(WannierError::DimensionMismatch {
                    context: "gauge matrix shape",
                    expected: num_bands * num_wann,
                    actual: matrix.nrows() * matrix.ncols(),
                });
            }
            for value in matrix.data() {
                if !value.re.is_finite() || !value.im.is_finite() {
                    return Err(WannierError::NonFinite {
                        context: "gauge matrix",
                    });
                }
            }
        }
        for (k_index, matrix) in gauge.iter().enumerate() {
            let mut max_residual = 0.0_f64;
            for col_a in 0..num_wann {
                for col_b in 0..num_wann {
                    let mut sum = Complex64::new(0.0, 0.0);
                    for band in 0..num_bands {
                        sum += matrix.get(band, col_a).conj() * matrix.get(band, col_b);
                    }
                    let target = if col_a == col_b { 1.0 } else { 0.0 };
                    max_residual = max_residual.max((sum - target).norm());
                }
            }
            if max_residual > 1.0e-8 {
                return Err(WannierError::NonIsometricGauge {
                    k: k_index,
                    max_residual,
                });
            }
        }
        for value in eigenvalues {
            if !value.is_finite() {
                return Err(WannierError::NonFinite {
                    context: "eigenvalues",
                });
            }
        }

        let images = CellImages::wigner_seitz(lattice, mesh.dims(), options)?;
        let kpoints: Vec<[f64; 3]> = mesh.points().collect();
        let inv_nk = 1.0 / n_k as f64;

        // H_W(k) = U(k)^dagger diag(eps(k)) U(k). The matrices are small; the
        // scalar loops avoid constructing and dispatching a tensor per k point
        // and involve no factorization. The eigensolver calls below go through
        // tenferro.
        let mut bloch = Vec::with_capacity(n_k);
        for k in 0..n_k {
            let mut h = ComplexMatrix::zeros(num_wann, num_wann);
            let u = &gauge[k];
            for band in 0..num_bands {
                let energy = eigenvalues[k * num_bands + band];
                for col in 0..num_wann {
                    let factor = u.get(band, col) * energy;
                    for row in 0..num_wann {
                        *h.get_mut(row, col) += u.get(band, row).conj() * factor;
                    }
                }
            }
            bloch.push(h);
        }

        let mut hoppings = Vec::with_capacity(images.len());
        for r in images.r_vectors() {
            let mut hopping = ComplexMatrix::zeros(num_wann, num_wann);
            for (k_index, k) in kpoints.iter().enumerate() {
                let angle = -TAU * dot_frac(*k, *r);
                let (sin, cos) = angle.sin_cos();
                let phase = Complex64::new(cos * inv_nk, sin * inv_nk);
                let h = &bloch[k_index];
                for (target, value) in hopping.data_mut().iter_mut().zip(h.data()) {
                    *target += *value * phase;
                }
            }
            hoppings.push(hopping);
        }

        Ok(Self {
            lattice,
            images,
            hoppings,
        })
    }

    /// Builds a Wannier Hamiltonian from `hr.dat` data and a lattice.
    ///
    /// The lattice rows are in the same length unit as the caller; the hopping
    /// matrices keep the file's eV unit.
    ///
    /// # Errors
    ///
    /// Rejects an invalid lattice, inconsistent dimensions, non-finite values
    /// and duplicate or zero-degeneracy cell images.
    pub fn from_hr_dat(data: &HrDat, lattice: Matrix3) -> Result<Self> {
        validate_lattice(lattice)?;
        if data.num_wann == 0 {
            return Err(WannierError::InvalidInput {
                context: "hr.dat num_wann must be positive",
            });
        }
        let images = CellImages::new(data.r_vectors.clone(), data.degeneracies.clone())?;
        if data.hoppings.len() != images.len() {
            return Err(WannierError::DimensionMismatch {
                context: "hr.dat hopping matrices",
                expected: images.len(),
                actual: data.hoppings.len(),
            });
        }
        for matrix in &data.hoppings {
            if matrix.nrows() != data.num_wann || matrix.ncols() != data.num_wann {
                return Err(WannierError::DimensionMismatch {
                    context: "hr.dat hopping matrix",
                    expected: data.num_wann * data.num_wann,
                    actual: matrix.nrows() * matrix.ncols(),
                });
            }
            for value in matrix.data() {
                if !value.re.is_finite() || !value.im.is_finite() {
                    return Err(WannierError::NonFinite {
                        context: "hr.dat hopping matrix",
                    });
                }
            }
        }
        Ok(Self {
            lattice,
            images,
            hoppings: data.hoppings.clone(),
        })
    }

    /// Converts the Hamiltonian to Wannier90 `hr.dat` data.
    ///
    /// `energy_scale` multiplies the stored energy unit to eV (use `1.0` when
    /// the Hamiltonian is already in eV).
    ///
    /// # Errors
    ///
    /// Rejects a non-finite or zero scale.
    pub fn to_hr_dat(&self, header: impl Into<String>, energy_scale: f64) -> Result<HrDat> {
        if !energy_scale.is_finite() || energy_scale == 0.0 {
            return Err(WannierError::InvalidInput {
                context: "energy scale must be finite and nonzero",
            });
        }
        let hoppings = self
            .hoppings
            .iter()
            .map(|matrix| {
                let mut scaled = matrix.clone();
                for value in scaled.data_mut() {
                    *value *= energy_scale;
                }
                scaled
            })
            .collect();
        Ok(HrDat {
            header: header.into(),
            num_wann: self.num_wann(),
            r_vectors: self.images.r_vectors().to_vec(),
            degeneracies: self.images.degeneracies().to_vec(),
            hoppings,
        })
    }

    /// Lattice vectors (rows) in the caller's length unit.
    pub fn lattice(&self) -> &Matrix3 {
        &self.lattice
    }

    /// Cell images of the Hamiltonian.
    pub fn images(&self) -> &CellImages {
        &self.images
    }

    /// Number of Wannier functions.
    pub fn num_wann(&self) -> usize {
        self.hoppings[0].nrows()
    }

    /// `H_mn(R)` matrices before division by the degeneracy.
    pub fn hoppings(&self) -> &[ComplexMatrix] {
        &self.hoppings
    }

    /// Evaluates the interpolated Hamiltonian `H(k)` at fractional `k`.
    ///
    /// `out` is overwritten. No allocation is done in the loop over images.
    ///
    /// # Errors
    ///
    /// Rejects a non-finite `k` or a wrong `out` shape.
    pub fn hamiltonian_at(&self, k_frac: [f64; 3], out: &mut ComplexMatrix) -> Result<()> {
        if !k_frac.iter().all(|value| value.is_finite()) {
            return Err(WannierError::NonFinite { context: "k point" });
        }
        let n_w = self.num_wann();
        if out.nrows() != n_w || out.ncols() != n_w {
            return Err(WannierError::DimensionMismatch {
                context: "interpolated Hamiltonian",
                expected: n_w * n_w,
                actual: out.nrows() * out.ncols(),
            });
        }
        out.data_mut().fill(Complex64::new(0.0, 0.0));
        for (index, r) in self.images.r_vectors().iter().enumerate() {
            let inv_degeneracy = 1.0 / self.images.degeneracies()[index] as f64;
            let angle = TAU * dot_frac(k_frac, *r);
            let (sin, cos) = angle.sin_cos();
            let phase = Complex64::new(cos * inv_degeneracy, sin * inv_degeneracy);
            let hopping = &self.hoppings[index];
            for (target, value) in out.data_mut().iter_mut().zip(hopping.data()) {
                *target += *value * phase;
            }
        }
        Ok(())
    }

    /// Evaluates `dH/dk_alpha` for the three Cartesian components of `k`.
    ///
    /// The derivative is with respect to Cartesian `k` in inverse lattice
    /// length, so the result has energy times lattice length. `out[alpha]` is
    /// overwritten. No allocation is done in the loop over images.
    ///
    /// # Errors
    ///
    /// Rejects a non-finite `k` or wrong matrix shapes.
    pub fn hamiltonian_gradient_at(
        &self,
        k_frac: [f64; 3],
        out: &mut [ComplexMatrix; 3],
    ) -> Result<()> {
        if !k_frac.iter().all(|value| value.is_finite()) {
            return Err(WannierError::NonFinite { context: "k point" });
        }
        let n_w = self.num_wann();
        for matrix in out.iter_mut() {
            if matrix.nrows() != n_w || matrix.ncols() != n_w {
                return Err(WannierError::DimensionMismatch {
                    context: "Hamiltonian gradient matrix",
                    expected: n_w * n_w,
                    actual: matrix.nrows() * matrix.ncols(),
                });
            }
            matrix.data_mut().fill(Complex64::new(0.0, 0.0));
        }
        for (index, r) in self.images.r_vectors().iter().enumerate() {
            let inv_degeneracy = 1.0 / self.images.degeneracies()[index] as f64;
            let r_cart = lattice_cartesian(self.lattice, [r[0] as i64, r[1] as i64, r[2] as i64]);
            let angle = TAU * dot_frac(k_frac, *r);
            let (sin, cos) = angle.sin_cos();
            let phase = Complex64::new(cos * inv_degeneracy, sin * inv_degeneracy);
            let hopping = &self.hoppings[index];
            for alpha in 0..3 {
                let factor = Complex64::new(0.0, r_cart[alpha]) * phase;
                for (target, value) in out[alpha].data_mut().iter_mut().zip(hopping.data()) {
                    *target += *value * factor;
                }
            }
        }
        Ok(())
    }

    /// Evaluates the interpolated band energies at fractional `k`.
    ///
    /// `energies` is overwritten with ascending eigenvalues. The
    /// diagonalization goes through tenferro.
    ///
    /// # Errors
    ///
    /// Rejects a wrong buffer length, a non-finite `k` or a linear algebra
    /// failure.
    pub fn bands_at(&self, k_frac: [f64; 3], energies: &mut [f64]) -> Result<()> {
        let n_w = self.num_wann();
        if energies.len() != n_w {
            return Err(WannierError::DimensionMismatch {
                context: "band energies",
                expected: n_w,
                actual: energies.len(),
            });
        }
        let mut h = ComplexMatrix::zeros(n_w, n_w);
        self.hamiltonian_at(k_frac, &mut h)?;
        let tensor =
            TypedTensor::<Complex64>::from_vec_col_major(vec![n_w, n_w], h.data().to_vec())?;
        let mut engine = CpuEngine::serial();
        let eigh = tensor.eigh(&mut engine)?;
        let values = eigh.values.host_data()?;
        energies.copy_from_slice(values);
        Ok(())
    }

    /// Evaluates the band velocities `d eps_n / d k_cart` at fractional `k`.
    ///
    /// `velocities[band][alpha]` is overwritten, in energy times lattice
    /// length. At an exact degeneracy individual diagonal velocities depend on
    /// the eigenvector basis inside the degenerate subspace.
    ///
    /// # Errors
    ///
    /// Rejects a wrong buffer length, a non-finite `k` or a linear algebra
    /// failure.
    pub fn velocities_at(&self, k_frac: [f64; 3], velocities: &mut [[f64; 3]]) -> Result<()> {
        let n_w = self.num_wann();
        if velocities.len() != n_w {
            return Err(WannierError::DimensionMismatch {
                context: "band velocities",
                expected: n_w,
                actual: velocities.len(),
            });
        }
        let mut h = ComplexMatrix::zeros(n_w, n_w);
        self.hamiltonian_at(k_frac, &mut h)?;
        let mut gradient = [
            ComplexMatrix::zeros(n_w, n_w),
            ComplexMatrix::zeros(n_w, n_w),
            ComplexMatrix::zeros(n_w, n_w),
        ];
        self.hamiltonian_gradient_at(k_frac, &mut gradient)?;
        let tensor =
            TypedTensor::<Complex64>::from_vec_col_major(vec![n_w, n_w], h.data().to_vec())?;
        let mut engine = CpuEngine::serial();
        let eigh = tensor.eigh(&mut engine)?;
        let vectors = eigh.vectors.host_data()?;
        for band in 0..n_w {
            for alpha in 0..3 {
                let mut sum = Complex64::new(0.0, 0.0);
                for col in 0..n_w {
                    let v_col = vectors[band * n_w + col];
                    for row in 0..n_w {
                        let v_row = vectors[band * n_w + row];
                        sum += v_row.conj() * gradient[alpha].get(row, col) * v_col;
                    }
                }
                velocities[band][alpha] = sum.re;
            }
        }
        Ok(())
    }

    /// Evaluates interpolated band energies at several fractional k points.
    ///
    /// # Errors
    ///
    /// Propagates [`Self::bands_at`] errors.
    pub fn interpolated_bands(&self, kpoints: &[[f64; 3]]) -> Result<Vec<Vec<f64>>> {
        let mut result = Vec::with_capacity(kpoints.len());
        for &k in kpoints {
            let mut energies = vec![0.0_f64; self.num_wann()];
            self.bands_at(k, &mut energies)?;
            result.push(energies);
        }
        Ok(result)
    }

    /// Evaluates interpolated band velocities at several fractional k points.
    ///
    /// # Errors
    ///
    /// Propagates [`Self::velocities_at`] errors.
    pub fn interpolated_velocities(&self, kpoints: &[[f64; 3]]) -> Result<Vec<Vec<[f64; 3]>>> {
        let mut result = Vec::with_capacity(kpoints.len());
        for &k in kpoints {
            let mut velocities = vec![[0.0_f64; 3]; self.num_wann()];
            self.velocities_at(k, &mut velocities)?;
            result.push(velocities);
        }
        Ok(result)
    }
}

fn offset_image(q: [i64; 3], t: [i64; 3], dims: [i64; 3]) -> Result<[i64; 3]> {
    let mut r = [0_i64; 3];
    for axis in 0..3 {
        let shift = t[axis]
            .checked_mul(dims[axis])
            .ok_or(WannierError::IncompleteCellImages {
                context: "adaptive image search overflow",
            })?;
        r[axis] = q[axis]
            .checked_add(shift)
            .ok_or(WannierError::IncompleteCellImages {
                context: "adaptive image search overflow",
            })?;
    }
    Ok(r)
}

/// Inverse of the supercell lattice and the Euclidean norms of its columns.
///
/// The supercell lattice rows are `S_i = dims_i * lattice_i`. A point
/// `r = q + t * dims` has Cartesian coordinates `r_cart = q_cart + t^T S`, so
/// the bound on `t` for a given `|r_cart|` follows from `S^{-1}`.
fn supercell_inverse(lattice: Matrix3, dims: [i64; 3]) -> Result<(Matrix3, [f64; 3])> {
    let mut supercell = [[0.0_f64; 3]; 3];
    for axis in 0..3 {
        let scale = dims[axis] as f64;
        for component in 0..3 {
            supercell[axis][component] = lattice[axis][component] * scale;
        }
    }
    let inverse = invert_3x3(supercell).ok_or(WannierError::IncompleteCellImages {
        context: "supercell lattice is singular",
    })?;
    let mut column_norms = [0.0_f64; 3];
    for axis in 0..3 {
        let norm_sq: f64 = (0..3)
            .map(|row| inverse[row][axis] * inverse[row][axis])
            .sum();
        column_norms[axis] = norm_sq.sqrt();
        if !column_norms[axis].is_finite() {
            return Err(WannierError::IncompleteCellImages {
                context: "adaptive image search overflow",
            });
        }
    }
    Ok((inverse, column_norms))
}

/// Real-valued supercell translation `t` that moves `q_cart` to the origin.
fn ellipsoid_center(q_cart: [f64; 3], inverse: Matrix3) -> [f64; 3] {
    let mut center = [0.0_f64; 3];
    for axis in 0..3 {
        let mut sum = 0.0_f64;
        for row in 0..3 {
            sum += q_cart[row] * inverse[row][axis];
        }
        center[axis] = -sum;
    }
    center
}

/// Checks that `images` holds every Wigner-Seitz image of every mesh class.
///
/// The check does not use the search box. For each class it takes the shortest
/// distance `d` found in `images` and enumerates all supercell translations in
/// the bounding box of the ellipsoid `|q_cart + t^T S| <= d + tolerance`. Every
/// image at least as short as `d + tolerance` lies there, even if `d` is not
/// the true minimum, so a shorter image or a missing tie is always seen.
fn check_image_completeness(
    lattice: Matrix3,
    dims: [i64; 3],
    tolerance: f64,
    images: &[([i32; 3], u32)],
) -> Result<()> {
    struct Class {
        degeneracy: u32,
        count: usize,
        shortest: f64,
        longest: f64,
    }

    let (inverse, column_norms) = supercell_inverse(lattice, dims)?;
    let mut classes: HashMap<[i64; 3], Class> = HashMap::new();
    for (r, degeneracy) in images {
        let r = r.map(i64::from);
        let key = [
            r[0].rem_euclid(dims[0]),
            r[1].rem_euclid(dims[1]),
            r[2].rem_euclid(dims[2]),
        ];
        let r_cart = lattice_cartesian(lattice, r);
        let distance = dot(r_cart, r_cart).sqrt();
        let class = classes.entry(key).or_insert(Class {
            degeneracy: *degeneracy,
            count: 0,
            shortest: distance,
            longest: distance,
        });
        if class.degeneracy != *degeneracy {
            return Err(WannierError::IncompleteCellImages {
                context: "inconsistent degeneracy inside an image class",
            });
        }
        class.count += 1;
        class.shortest = class.shortest.min(distance);
        class.longest = class.longest.max(distance);
    }
    for q0 in 0..dims[0] {
        for q1 in 0..dims[1] {
            for q2 in 0..dims[2] {
                let q = [q0, q1, q2];
                let Some(class) = classes.get(&q) else {
                    return Err(WannierError::IncompleteCellImages {
                        context: "missing image class",
                    });
                };
                if class.count != class.degeneracy as usize {
                    return Err(WannierError::IncompleteCellImages {
                        context: "image count differs from degeneracy",
                    });
                }
                if class.longest - class.shortest >= tolerance {
                    return Err(WannierError::IncompleteCellImages {
                        context: "image class holds an image that is not shortest",
                    });
                }
                let center = ellipsoid_center(lattice_cartesian(lattice, q), inverse);
                let radius = class.shortest + tolerance;
                let mut lower = [0_i64; 3];
                let mut upper = [0_i64; 3];
                for axis in 0..3 {
                    let extent = radius * column_norms[axis];
                    // Rounding outwards only adds candidates; the distance decides.
                    lower[axis] = (center[axis] - extent).floor() as i64;
                    upper[axis] = (center[axis] + extent).ceil() as i64;
                }
                let mut ties = 0_usize;
                for t0 in lower[0]..=upper[0] {
                    for t1 in lower[1]..=upper[1] {
                        for t2 in lower[2]..=upper[2] {
                            let r = offset_image(q, [t0, t1, t2], dims)?;
                            let r_cart = lattice_cartesian(lattice, r);
                            let difference = dot(r_cart, r_cart).sqrt() - class.shortest;
                            if difference < 0.0 {
                                return Err(WannierError::IncompleteCellImages {
                                    context: "a shorter image lies outside the searched box",
                                });
                            }
                            if difference < tolerance {
                                ties += 1;
                            }
                        }
                    }
                }
                if ties != class.count {
                    return Err(WannierError::IncompleteCellImages {
                        context: "a tied image lies outside the searched box",
                    });
                }
            }
        }
    }
    Ok(())
}

fn invert_3x3(matrix: [[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    let [[a, b, c], [d, e, f], [g, h, i]] = matrix;
    let det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
    if !det.is_finite() || det == 0.0 {
        return None;
    }
    let inv_det = 1.0 / det;
    let inverse = [
        [
            (e * i - f * h) * inv_det,
            (c * h - b * i) * inv_det,
            (b * f - c * e) * inv_det,
        ],
        [
            (f * g - d * i) * inv_det,
            (a * i - c * g) * inv_det,
            (c * d - a * f) * inv_det,
        ],
        [
            (d * h - e * g) * inv_det,
            (b * g - a * h) * inv_det,
            (a * e - b * d) * inv_det,
        ],
    ];
    if inverse
        .iter()
        .all(|row| row.iter().all(|value| value.is_finite()))
    {
        Some(inverse)
    } else {
        None
    }
}

fn validate_lattice(lattice: Matrix3) -> Result<()> {
    if !lattice
        .iter()
        .all(|row| row.iter().all(|value| value.is_finite()))
    {
        return Err(WannierError::NonFinite { context: "lattice" });
    }
    Cell::new(lattice, Vec::new()).map_err(|_| WannierError::InvalidInput {
        context: "singular lattice",
    })?;
    Ok(())
}

fn lattice_cartesian(lattice: Matrix3, vector: [i64; 3]) -> [f64; 3] {
    let f = [vector[0] as f64, vector[1] as f64, vector[2] as f64];
    [
        lattice[0][0] * f[0] + lattice[1][0] * f[1] + lattice[2][0] * f[2],
        lattice[0][1] * f[0] + lattice[1][1] * f[1] + lattice[2][1] * f[2],
        lattice[0][2] * f[0] + lattice[1][2] * f[1] + lattice[2][2] * f[2],
    ]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn dot_frac(k: [f64; 3], r: [i32; 3]) -> f64 {
    k[0] * r[0] as f64 + k[1] * r[1] as f64 + k[2] * r[2] as f64
}

#[cfg(test)]
mod tests;
