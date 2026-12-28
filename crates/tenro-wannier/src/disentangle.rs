//! Disentanglement of entangled bands with energy windows or per-k band sets.
//!
//! The subspace selection follows Souza, Marzari and Vanderbilt (PRB 65,
//! 035109) as summarized in section 1.2 of the LCAO part of the book: at each
//! k point an `N_W`-dimensional subspace is chosen from the allowed bands so
//! that the gauge-invariant spread `Omega_I` decreases. Frozen states are
//! included in every iterate, excluded states are absent from every iterate,
//! and the remaining free states are chosen from the eigenvectors of the
//! neighbour-projection matrix `Z(k)` with the largest eigenvalues. After
//! disentanglement the gauge-dependent spread is minimized by the isolated-band
//! solver of [`crate::localization`]. Isolated bands (`N_band == N_W`) skip
//! the subspace search and are localized directly.
//!
//! A start subspace that is already invariant under the neighbour projection
//! can be a non-minimal stationary point of the SMV iteration (for example a
//! coordinate subspace of a diagonal model, where `Z(k)` has no weight on the
//! omitted band); such a start stops with `converged == true` at a spread
//! above the minimum.
//!
//! The projectability of a band follows the projectability section of the PAW
//! part of the book: `p_m = (A O^+ A^dagger)_{mm}`, with the pseudo-inverse of
//! the trial-orbital overlap `O` and a diagonalization inside degenerate band
//! groups.

use tenferro_cpu::CpuEngine;
use tenferro_linalg::LinalgOps;
use tenferro_tensor::{Complex64, TypedTensor};

use crate::localization::{LocalizationOptions, localize};
use crate::shells::Shells;
use crate::spread::Spread;
use crate::{ComplexMatrix, Result, WannierError};

/// Smallest inner-window width that still freezes bands (eV), from section
/// 1.5 of the LCAO part of the book.
pub const MIN_INNER_WINDOW_WIDTH: f64 = 1.0e-6;

/// Default tolerance for grouping equal eigenvalues (eV).
pub const DEFAULT_DEGENERACY_TOLERANCE: f64 = 1.0e-6;

/// Per-k classification of bands into frozen, excluded and free sets.
///
/// Masks are stored flat with k as the outer index:
/// `index = k * n_band + band`. A band is free when it is neither frozen nor
/// excluded. The masks are validated by
/// [`validate_band_selection`].
#[derive(Clone, Debug, PartialEq)]
pub struct BandSelection {
    /// Number of k points.
    pub n_k: usize,
    /// Number of bands at each k point.
    pub n_band: usize,
    /// Frozen mask in `(k, band)` order.
    pub frozen: Vec<bool>,
    /// Excluded mask in `(k, band)` order.
    pub excluded: Vec<bool>,
}

impl BandSelection {
    /// Builds a selection from flat masks.
    ///
    /// # Errors
    ///
    /// Returns [`WannierError::DimensionMismatch`] when a mask length is not
    /// `n_k * n_band` and [`WannierError::InvalidInput`] when a dimension is
    /// zero or overflows.
    pub fn new(n_k: usize, n_band: usize, frozen: Vec<bool>, excluded: Vec<bool>) -> Result<Self> {
        if n_k == 0 {
            return Err(WannierError::InvalidInput {
                context: "n_k must be positive",
            });
        }
        if n_band == 0 {
            return Err(WannierError::InvalidInput {
                context: "n_band must be positive",
            });
        }
        let expected = n_k.checked_mul(n_band).ok_or(WannierError::InvalidInput {
            context: "band selection size overflow",
        })?;
        if frozen.len() != expected {
            return Err(WannierError::DimensionMismatch {
                context: "frozen band mask",
                expected,
                actual: frozen.len(),
            });
        }
        if excluded.len() != expected {
            return Err(WannierError::DimensionMismatch {
                context: "excluded band mask",
                expected,
                actual: excluded.len(),
            });
        }
        Ok(Self {
            n_k,
            n_band,
            frozen,
            excluded,
        })
    }

    /// Whether `band` at `k` is frozen.
    ///
    /// # Panics
    ///
    /// Panics when `k` or `band` is outside the selection.
    pub fn is_frozen(&self, k: usize, band: usize) -> bool {
        self.frozen[k * self.n_band + band]
    }

    /// Whether `band` at `k` is excluded.
    ///
    /// # Panics
    ///
    /// Panics when `k` or `band` is outside the selection.
    pub fn is_excluded(&self, k: usize, band: usize) -> bool {
        self.excluded[k * self.n_band + band]
    }

    /// Whether `band` at `k` is free (neither frozen nor excluded).
    ///
    /// # Panics
    ///
    /// Panics when `k` or `band` is outside the selection.
    pub fn is_free(&self, k: usize, band: usize) -> bool {
        !self.is_frozen(k, band) && !self.is_excluded(k, band)
    }
}

/// Builds a band selection from outer and inner (frozen) energy windows.
///
/// A band is included when `outer[0] <= e < outer[1]` and frozen when the
/// inner window is active and `frozen[0] <= e < frozen[1]`. An inner window
/// narrower than [`MIN_INNER_WINDOW_WIDTH`] is ignored, as in section 1.5 of
/// the book. A band frozen outside the outer window remains both frozen and
/// excluded; [`validate_band_selection`] then reports it as
/// [`WannierError::BandFrozenAndExcluded`] with its k point, spin and band.
///
/// # Errors
///
/// Rejects inconsistent lengths, non-finite eigenvalues or window edges, and
/// an upper edge below the lower edge.
pub fn band_selection_from_windows(
    eigenvalues: &[f64],
    n_k: usize,
    n_band: usize,
    outer: [f64; 2],
    frozen: Option<[f64; 2]>,
) -> Result<BandSelection> {
    if n_k == 0 || n_band == 0 {
        return Err(WannierError::InvalidInput {
            context: "n_k and n_band must be positive",
        });
    }
    let expected = n_k.checked_mul(n_band).ok_or(WannierError::InvalidInput {
        context: "eigenvalue count overflow",
    })?;
    if eigenvalues.len() != expected {
        return Err(WannierError::DimensionMismatch {
            context: "eigenvalues",
            expected,
            actual: eigenvalues.len(),
        });
    }
    if eigenvalues.iter().any(|value| !value.is_finite()) {
        return Err(WannierError::NonFinite {
            context: "eigenvalues",
        });
    }
    validate_window("outer window", outer)?;
    let frozen_window = match frozen {
        Some(window) => {
            validate_window("inner window", window)?;
            if window[1] - window[0] < MIN_INNER_WINDOW_WIDTH {
                None
            } else {
                Some(window)
            }
        }
        None => None,
    };

    let mut frozen_mask = vec![false; expected];
    let mut excluded_mask = vec![false; expected];
    for k in 0..n_k {
        for band in 0..n_band {
            let index = k * n_band + band;
            let energy = eigenvalues[index];
            let included = energy >= outer[0] && energy < outer[1];
            excluded_mask[index] = !included;
            if let Some(window) = frozen_window {
                frozen_mask[index] = energy >= window[0] && energy < window[1];
            }
        }
    }
    if let Some(window) = frozen_window
        && (window[0] < outer[0] || window[1] > outer[1])
        && !frozen_mask
            .iter()
            .zip(excluded_mask.iter())
            .any(|(frozen, excluded)| *frozen && *excluded)
    {
        return Err(WannierError::InvalidInput {
            context: "inner window must lie inside the outer window",
        });
    }
    BandSelection::new(n_k, n_band, frozen_mask, excluded_mask)
}

fn validate_window(context: &'static str, window: [f64; 2]) -> Result<()> {
    if window[0].is_nan() || window[1].is_nan() {
        return Err(WannierError::NonFinite { context });
    }
    if window[1] < window[0] {
        return Err(WannierError::InvalidInput {
            context: "window upper edge must not lie below its lower edge",
        });
    }
    Ok(())
}

/// Result of the projectability computation.
#[derive(Clone, Debug, PartialEq)]
pub struct Projectability {
    /// Projectabilities in `(k, band)` order.
    pub values: Vec<f64>,
    /// Rotation matrices `R(k)` applied to the band basis: `A' = R^dagger A`
    /// and `M'(k,b) = R(k)^dagger M(k,b) R(k+b)`. The rotation is block
    /// diagonal inside degenerate eigenvalue groups and identity elsewhere.
    pub rotations: Vec<ComplexMatrix>,
}

/// Computes per-band projectabilities `p_m = (A O^+ A^dagger)_{mm}`.
///
/// `projections` holds one `N_band x N_trial` matrix `A(k)` per k point and
/// `trial_overlaps` one `N_trial x N_trial` overlap matrix `O(k)` of the trial
/// orbitals in their metric. The pseudo-inverse removes dependent trial
/// directions, so a duplicated trial changes nothing. When
/// `degeneracy_tolerance > 0`, the projectability matrix is diagonalized
/// inside every group of eigenvalues of `eigenvalues` (flat, `k * n_band +
/// band` order) whose gap is at most the tolerance; the returned rotations
/// carry the corresponding change of the band basis.
///
/// # Errors
///
/// Rejects inconsistent shapes, non-finite input, a negative tolerance and
/// linear algebra failures from tenferro.
pub fn projectability(
    projections: &[ComplexMatrix],
    trial_overlaps: &[ComplexMatrix],
    eigenvalues: &[f64],
    degeneracy_tolerance: f64,
) -> Result<Projectability> {
    if projections.is_empty() {
        return Err(WannierError::InvalidInput {
            context: "projections must not be empty",
        });
    }
    if !degeneracy_tolerance.is_finite() || degeneracy_tolerance < 0.0 {
        return Err(WannierError::InvalidInput {
            context: "invalid degeneracy tolerance",
        });
    }
    let n_k = projections.len();
    if trial_overlaps.len() != n_k {
        return Err(WannierError::DimensionMismatch {
            context: "trial overlaps",
            expected: n_k,
            actual: trial_overlaps.len(),
        });
    }
    let n_band = projections[0].nrows();
    let n_trial = projections[0].ncols();
    if n_band == 0 || n_trial == 0 {
        return Err(WannierError::InvalidInput {
            context: "projection matrix has zero size",
        });
    }
    let expected_eigenvalues = n_k.checked_mul(n_band).ok_or(WannierError::InvalidInput {
        context: "eigenvalue count overflow",
    })?;
    if eigenvalues.len() != expected_eigenvalues {
        return Err(WannierError::DimensionMismatch {
            context: "eigenvalues",
            expected: expected_eigenvalues,
            actual: eigenvalues.len(),
        });
    }
    if eigenvalues.iter().any(|value| !value.is_finite()) {
        return Err(WannierError::NonFinite {
            context: "eigenvalues",
        });
    }
    for matrix in projections {
        if matrix.nrows() != n_band || matrix.ncols() != n_trial {
            return Err(WannierError::DimensionMismatch {
                context: "projection matrix",
                expected: n_band * n_trial,
                actual: matrix.nrows() * matrix.ncols(),
            });
        }
        check_finite(matrix, "projection matrix")?;
    }
    for matrix in trial_overlaps {
        if !matrix.is_square() || matrix.nrows() != n_trial {
            return Err(WannierError::DimensionMismatch {
                context: "trial overlap matrix",
                expected: n_trial * n_trial,
                actual: matrix.nrows() * matrix.ncols(),
            });
        }
        check_finite(matrix, "trial overlap matrix")?;
    }

    let mut engine = CpuEngine::serial();
    let mut values = vec![0.0_f64; expected_eigenvalues];
    let mut rotations = Vec::with_capacity(n_k);

    for k in 0..n_k {
        let overlap = &trial_overlaps[k];
        // Symmetrize O so the Hermitian eigensolver sees an exactly Hermitian
        // matrix even after file or arithmetic roundoff.
        let mut hermitian = ComplexMatrix::zeros(n_trial, n_trial);
        for column in 0..n_trial {
            for row in 0..n_trial {
                let forward = overlap.get(row, column);
                let backward = overlap.get(column, row);
                *hermitian.get_mut(row, column) =
                    (forward + backward.conj()) * Complex64::new(0.5, 0.0);
            }
        }
        let tensor = TypedTensor::<Complex64>::from_vec_col_major(
            vec![n_trial, n_trial],
            hermitian.data().to_vec(),
        )?;
        let eigh = tensor.eigh(&mut engine)?;
        let eigenvalues_overlap = eigh.values.host_data()?.to_vec();
        let eigenvectors_overlap = eigh.vectors.host_data()?.to_vec();
        let vectors = ComplexMatrix::from_col_major(n_trial, n_trial, eigenvectors_overlap)?;
        let max_abs = eigenvalues_overlap
            .iter()
            .fold(0.0_f64, |acc, value| acc.max(value.abs()));
        // Relative cutoff: drop eigenvalues at roundoff of the largest one so
        // a duplicated trial direction is removed by the pseudo-inverse.
        let cutoff = 1.0e-12 * max_abs;
        let mut inverse = ComplexMatrix::zeros(n_trial, n_trial);
        for (index, &lambda) in eigenvalues_overlap.iter().enumerate() {
            if lambda < -cutoff {
                return Err(WannierError::NegativeTrialOverlap {
                    k,
                    eigenvalue: lambda,
                });
            }
            if lambda.abs() <= cutoff {
                continue;
            }
            let scale = Complex64::new(1.0 / lambda, 0.0);
            for column in 0..n_trial {
                let right = vectors.get(column, index).conj();
                for row in 0..n_trial {
                    let left = vectors.get(row, index);
                    *inverse.get_mut(row, column) += left * right * scale;
                }
            }
        }
        let projection = &projections[k];
        let p_matrix = matmul(&matmul(projection, &inverse), &adjoint(projection));

        let mut rotation = identity(n_band);
        if degeneracy_tolerance > 0.0 {
            let mut order: Vec<usize> = (0..n_band).collect();
            order.sort_by(|&left, &right| {
                eigenvalues[k * n_band + left]
                    .total_cmp(&eigenvalues[k * n_band + right])
                    .then_with(|| left.cmp(&right))
            });
            let mut start = 0usize;
            while start < order.len() {
                let mut end = start + 1;
                while end < order.len()
                    && eigenvalues[k * n_band + order[end]]
                        - eigenvalues[k * n_band + order[end - 1]]
                        <= degeneracy_tolerance
                {
                    end += 1;
                }
                let size = end - start;
                if size > 1 {
                    let group = &order[start..end];
                    let mut block = ComplexMatrix::zeros(size, size);
                    for (column, &band_col) in group.iter().enumerate() {
                        for (row, &band_row) in group.iter().enumerate() {
                            *block.get_mut(row, column) = p_matrix.get(band_row, band_col);
                        }
                    }
                    let block_tensor = TypedTensor::<Complex64>::from_vec_col_major(
                        vec![size, size],
                        block.data().to_vec(),
                    )?;
                    let block_eigh = block_tensor.eigh(&mut engine)?;
                    let block_vectors = block_eigh.vectors.host_data()?.to_vec();
                    let block_vectors = ComplexMatrix::from_col_major(size, size, block_vectors)?;
                    for (column, &band_col) in group.iter().enumerate() {
                        for (row, &band_row) in group.iter().enumerate() {
                            *rotation.get_mut(band_row, band_col) = block_vectors.get(row, column);
                        }
                    }
                }
                start = end;
            }
        }
        let rotated = matmul(&matmul(&adjoint(&rotation), &p_matrix), &rotation);
        for band in 0..n_band {
            let value = rotated.get(band, band).re;
            if !value.is_finite() {
                return Err(WannierError::NonFinite {
                    context: "projectability",
                });
            }
            // Suppress roundoff of order machine epsilon in p_m near zero.
            values[k * n_band + band] = if value.abs() < 1.0e-14 { 0.0 } else { value };
        }
        rotations.push(rotation);
    }

    Ok(Projectability { values, rotations })
}

/// Refines a selection with projectability thresholds.
///
/// Inside the already allowed states, `projectability_max` freezes states
/// whose projectability reaches the threshold, and `projectability_min`
/// excludes states whose projectability lies below it unless they are frozen.
/// A state excluded by an energy window stays excluded.
///
/// # Errors
///
/// Rejects mismatched shapes, non-finite projectabilities and thresholds
/// outside `[0, 1]` or with `min > max`.
pub fn refine_selection_with_projectability(
    selection: &BandSelection,
    projectabilities: &[f64],
    projectability_min: Option<f64>,
    projectability_max: Option<f64>,
) -> Result<BandSelection> {
    let expected =
        selection
            .n_k
            .checked_mul(selection.n_band)
            .ok_or(WannierError::InvalidInput {
                context: "projectability count overflow",
            })?;
    if projectabilities.len() != expected {
        return Err(WannierError::DimensionMismatch {
            context: "projectabilities",
            expected,
            actual: projectabilities.len(),
        });
    }
    if projectabilities.iter().any(|value| !value.is_finite()) {
        return Err(WannierError::NonFinite {
            context: "projectabilities",
        });
    }
    for threshold in [projectability_min, projectability_max]
        .into_iter()
        .flatten()
    {
        if !threshold.is_finite() || !(0.0..=1.0).contains(&threshold) {
            return Err(WannierError::InvalidInput {
                context: "projectability threshold must lie in [0, 1]",
            });
        }
    }
    if let (Some(minimum), Some(maximum)) = (projectability_min, projectability_max)
        && minimum > maximum
    {
        return Err(WannierError::InvalidInput {
            context: "projectability_min must not exceed projectability_max",
        });
    }
    let mut frozen = selection.frozen.clone();
    let mut excluded = selection.excluded.clone();
    for index in 0..expected {
        if excluded[index] {
            continue;
        }
        let p = projectabilities[index];
        if let Some(maximum) = projectability_max
            && p >= maximum
        {
            frozen[index] = true;
        }
        if !frozen[index]
            && let Some(minimum) = projectability_min
            && p < minimum
        {
            excluded[index] = true;
        }
    }
    BandSelection::new(selection.n_k, selection.n_band, frozen, excluded)
}

/// Validates a band selection against `n_wann` Wannier functions.
///
/// # Errors
///
/// Reports the first violation in band order at each k point:
/// [`WannierError::BandFrozenAndExcluded`],
/// [`WannierError::TooManyFrozenBands`] or
/// [`WannierError::TooFewAllowedBands`], each naming k, spin and band.
pub fn validate_band_selection(
    selection: &BandSelection,
    n_wann: usize,
    spin: usize,
) -> Result<()> {
    if n_wann == 0 {
        return Err(WannierError::InvalidInput {
            context: "n_wann must be positive",
        });
    }
    if selection.n_k == 0 || selection.n_band == 0 {
        return Err(WannierError::InvalidInput {
            context: "band selection dimensions must be positive",
        });
    }
    let expected =
        selection
            .n_k
            .checked_mul(selection.n_band)
            .ok_or(WannierError::InvalidInput {
                context: "band selection size overflow",
            })?;
    if selection.frozen.len() != expected || selection.excluded.len() != expected {
        return Err(WannierError::InvalidInput {
            context: "inconsistent band selection masks",
        });
    }
    for k in 0..selection.n_k {
        let base = k * selection.n_band;
        for band in 0..selection.n_band {
            if selection.frozen[base + band] && selection.excluded[base + band] {
                return Err(WannierError::BandFrozenAndExcluded { k, spin, band });
            }
        }
        let mut frozen_count = 0usize;
        let mut first_excluded = None;
        for band in 0..selection.n_band {
            if selection.frozen[base + band] {
                frozen_count += 1;
                if frozen_count > n_wann {
                    return Err(WannierError::TooManyFrozenBands {
                        k,
                        spin,
                        band,
                        frozen: frozen_count,
                        n_wann,
                    });
                }
            }
            if selection.excluded[base + band] && first_excluded.is_none() {
                first_excluded = Some(band);
            }
        }
        let allowed = (0..selection.n_band)
            .filter(|&band| !selection.excluded[base + band])
            .count();
        if allowed < n_wann {
            let band = first_excluded.unwrap_or_else(|| selection.n_band.saturating_sub(1));
            return Err(WannierError::TooFewAllowedBands {
                k,
                spin,
                band,
                allowed,
                n_wann,
            });
        }
    }
    Ok(())
}

/// Options of the disentanglement solver.
#[derive(Clone, Debug, PartialEq)]
pub struct DisentanglementOptions {
    /// Maximum number of subspace (SMV) iterations.
    pub max_disentanglement_iterations: usize,
    /// Convergence tolerance on the change of `Omega_I` between iterations.
    pub omega_i_tolerance: f64,
    /// Linear mixing `Z_new <- (1 - mixing) Z_new + mixing Z_previous`.
    pub mixing: f64,
    /// Options of the gauge-dependent localization stage.
    pub localization: LocalizationOptions,
}

impl Default for DisentanglementOptions {
    fn default() -> Self {
        Self {
            max_disentanglement_iterations: 200,
            omega_i_tolerance: 1.0e-8,
            mixing: 0.5,
            localization: LocalizationOptions::default(),
        }
    }
}

/// Result of the disentanglement and localization solver.
#[derive(Clone, Debug, PartialEq)]
pub struct DisentanglementResult {
    /// Spread components at the final gauge.
    pub spread: Spread,
    /// Wannier centers `rbar_n` at the final gauge.
    pub centers: Vec<[f64; 3]>,
    /// Norm of the gauge-dependent spread gradient at the final gauge.
    pub gradient_norm: f64,
    /// Whether both disentanglement and localization converged.
    pub converged: bool,
    /// Number of subspace iterations performed.
    pub disentanglement_iterations: usize,
    /// Number of accepted localization iterations.
    pub localization_iterations: usize,
    /// Whether the subspace search reached its `Omega_I` tolerance.
    pub disentanglement_converged: bool,
    /// Whether the gauge localization reached its gradient tolerance.
    pub localization_converged: bool,
    /// Final transformation `U(k)` of shape `N_band x N_W`, in k order.
    pub unitaries: Vec<ComplexMatrix>,
    /// Overlap matrices in the final Wannier gauge, in `(k, link)` order.
    pub overlaps: Vec<ComplexMatrix>,
}

fn validate_options(options: &DisentanglementOptions) -> Result<()> {
    if options.max_disentanglement_iterations == 0 {
        return Err(WannierError::InvalidInput {
            context: "max_disentanglement_iterations must be positive",
        });
    }
    if !options.omega_i_tolerance.is_finite() || options.omega_i_tolerance < 0.0 {
        return Err(WannierError::InvalidInput {
            context: "invalid omega_i tolerance",
        });
    }
    if !options.mixing.is_finite() || !(0.0..1.0).contains(&options.mixing) {
        return Err(WannierError::InvalidInput {
            context: "mixing must lie in [0, 1)",
        });
    }
    Ok(())
}

fn check_finite(matrix: &ComplexMatrix, context: &'static str) -> Result<()> {
    for value in matrix.data() {
        if !value.re.is_finite() || !value.im.is_finite() {
            return Err(WannierError::NonFinite { context });
        }
    }
    Ok(())
}

fn identity(order: usize) -> ComplexMatrix {
    let mut matrix = ComplexMatrix::zeros(order, order);
    for index in 0..order {
        *matrix.get_mut(index, index) = Complex64::new(1.0, 0.0);
    }
    matrix
}

fn matmul(a: &ComplexMatrix, b: &ComplexMatrix) -> ComplexMatrix {
    let rows = a.nrows();
    let cols = b.ncols();
    let mut out = ComplexMatrix::zeros(rows, cols);
    matmul_into(&mut out, a, b);
    out
}

fn matmul_into(out: &mut ComplexMatrix, a: &ComplexMatrix, b: &ComplexMatrix) {
    debug_assert_eq!(a.ncols(), b.nrows());
    debug_assert_eq!(out.nrows(), a.nrows());
    debug_assert_eq!(out.ncols(), b.ncols());
    let rows = a.nrows();
    let inner = a.ncols();
    let cols = b.ncols();
    out.data_mut().fill(Complex64::new(0.0, 0.0));
    for column in 0..cols {
        for index in 0..inner {
            let b_value = b.get(index, column);
            if b_value.re == 0.0 && b_value.im == 0.0 {
                continue;
            }
            for row in 0..rows {
                *out.get_mut(row, column) += a.get(row, index) * b_value;
            }
        }
    }
}

fn matmul_adjoint_left_into(out: &mut ComplexMatrix, a: &ComplexMatrix, b: &ComplexMatrix) {
    debug_assert_eq!(a.nrows(), b.nrows());
    debug_assert_eq!(out.nrows(), a.ncols());
    debug_assert_eq!(out.ncols(), b.ncols());
    let rows = a.ncols();
    let inner = a.nrows();
    let cols = b.ncols();
    out.data_mut().fill(Complex64::new(0.0, 0.0));
    for column in 0..cols {
        for index in 0..inner {
            let b_value = b.get(index, column);
            if b_value.re == 0.0 && b_value.im == 0.0 {
                continue;
            }
            for row in 0..rows {
                *out.get_mut(row, column) += a.get(index, row).conj() * b_value;
            }
        }
    }
}

fn adjoint(a: &ComplexMatrix) -> ComplexMatrix {
    let mut out = ComplexMatrix::zeros(a.ncols(), a.nrows());
    for column in 0..a.ncols() {
        for row in 0..a.nrows() {
            *out.get_mut(column, row) = a.get(row, column).conj();
        }
    }
    out
}

// The dense matrix products and Gram-Schmidt steps in this module are small
// fixed-order operations (N_band x N_W, typically a few elements) executed
// once per k point, link or iteration. Hand-written scalar loops keep the
// caller's column-major layout without constructing and dispatching a tensor
// per call; no factorization is involved. The eigen-decompositions and the
// SVD still go through tenferro.

fn polar_factor(
    matrix: &ComplexMatrix,
    k: usize,
    spin: usize,
    band: usize,
    engine: &mut CpuEngine,
) -> Result<ComplexMatrix> {
    let order = matrix.nrows();
    let tensor =
        TypedTensor::<Complex64>::from_vec_col_major(vec![order, order], matrix.data().to_vec())?;
    let svd = tensor.svd(engine)?;
    let singular_values = svd.s.host_data()?.to_vec();
    let max_singular = singular_values
        .iter()
        .fold(0.0_f64, |acc, &value| acc.max(value));
    // Relative cutoff: singular values at roundoff of the largest one are
    // treated as zero rank, matching the starting Gram matrix rank test.
    let cutoff = 1.0e-12 * max_singular;
    let rank = singular_values
        .iter()
        .filter(|&&value| value > cutoff)
        .count();
    if rank < order {
        return Err(WannierError::InsufficientStartRank {
            k,
            spin,
            band,
            rank,
            required: order,
        });
    }
    let u = ComplexMatrix::from_col_major(order, order, svd.u.host_data()?.to_vec())?;
    let vh = ComplexMatrix::from_col_major(order, order, svd.vh.host_data()?.to_vec())?;
    Ok(matmul(&u, &vh))
}

/// Rotates each subspace inside itself to the gauge closest to the supplied
/// projections: `V <- V polar(V^dagger A)`. Book section 1.3 fixes the initial
/// `U` of isolated bands as `polar(A)`; for entangled bands this preserves the
/// selected subspace (and with it every frozen/excluded constraint).
fn align_subspace_gauge(
    subspaces: Vec<ComplexMatrix>,
    projections: &[ComplexMatrix],
    selection: &BandSelection,
    spin: usize,
    engine: &mut CpuEngine,
) -> Result<Vec<ComplexMatrix>> {
    let mut aligned = Vec::with_capacity(subspaces.len());
    for (k, (subspace, projection)) in subspaces.iter().zip(projections.iter()).enumerate() {
        let n_wann = subspace.ncols();
        let mut overlap = ComplexMatrix::zeros(n_wann, n_wann);
        matmul_adjoint_left_into(&mut overlap, subspace, projection);
        let band = (0..selection.n_band)
            .rev()
            .find(|&band| !selection.is_excluded(k, band))
            .unwrap_or(0);
        let polar = polar_factor(&overlap, k, spin, band, engine)?;
        aligned.push(matmul(subspace, &polar));
    }
    Ok(aligned)
}

fn validate_disentangle_inputs(
    shells: &Shells,
    overlaps: &[ComplexMatrix],
    neighbors: &[usize],
    selection: &BandSelection,
) -> Result<(usize, usize, usize)> {
    if shells.n_links() == 0 {
        return Err(WannierError::InvalidInput {
            context: "shells have no links",
        });
    }
    if overlaps.is_empty() {
        return Err(WannierError::InvalidInput {
            context: "overlaps must not be empty",
        });
    }
    let n_links = shells.n_links();
    if !overlaps.len().is_multiple_of(n_links) {
        return Err(WannierError::DimensionMismatch {
            context: "overlap count",
            expected: overlaps.len().div_ceil(n_links) * n_links,
            actual: overlaps.len(),
        });
    }
    let n_k = overlaps.len() / n_links;
    if n_k == 0 {
        return Err(WannierError::InvalidInput {
            context: "n_k must be positive",
        });
    }
    let n_band = overlaps[0].nrows();
    if n_band == 0 {
        return Err(WannierError::InvalidInput {
            context: "overlap matrix has zero size",
        });
    }
    for matrix in overlaps {
        if !matrix.is_square() || matrix.nrows() != n_band {
            return Err(WannierError::DimensionMismatch {
                context: "square overlap matrix",
                expected: n_band * n_band,
                actual: matrix.nrows() * matrix.ncols(),
            });
        }
        check_finite(matrix, "overlap matrix")?;
    }
    let expected_neighbors = n_k.checked_mul(n_links).ok_or(WannierError::InvalidInput {
        context: "link neighbor count overflow",
    })?;
    if neighbors.len() != expected_neighbors {
        return Err(WannierError::DimensionMismatch {
            context: "link neighbors",
            expected: expected_neighbors,
            actual: neighbors.len(),
        });
    }
    for &neighbor in neighbors {
        if neighbor >= n_k {
            return Err(WannierError::InvalidInput {
                context: "link neighbor index out of range",
            });
        }
    }
    if selection.n_k != n_k || selection.n_band != n_band {
        return Err(WannierError::DimensionMismatch {
            context: "band selection shape",
            expected: n_k * n_band,
            actual: selection.frozen.len(),
        });
    }
    let expected_bands = n_k.checked_mul(n_band).ok_or(WannierError::InvalidInput {
        context: "band selection size overflow",
    })?;
    if selection.frozen.len() != expected_bands || selection.excluded.len() != expected_bands {
        return Err(WannierError::InvalidInput {
            context: "inconsistent band selection masks",
        });
    }
    Ok((n_k, n_band, n_links))
}

fn allowed_rows(selection: &BandSelection, k: usize, frozen: bool) -> Vec<usize> {
    let base = k * selection.n_band;
    (0..selection.n_band)
        .filter(|&band| {
            if frozen {
                selection.frozen[base + band]
            } else {
                !selection.frozen[base + band] && !selection.excluded[base + band]
            }
        })
        .collect()
}

fn initial_subspace(
    n_k: usize,
    n_band: usize,
    n_wann: usize,
    selection: &BandSelection,
    projections: Option<&[ComplexMatrix]>,
    spin: usize,
) -> Result<Vec<ComplexMatrix>> {
    let mut engine = CpuEngine::serial();
    if n_band == n_wann {
        return Ok(vec![identity(n_wann); n_k]);
    }
    let projections = projections.ok_or(WannierError::InvalidInput {
        context: "entangled disentanglement requires initial projections",
    })?;

    let mut subspaces = Vec::with_capacity(n_k);
    for (k, projection) in projections.iter().enumerate() {
        let frozen = allowed_rows(selection, k, true);
        let free = allowed_rows(selection, k, false);
        let n_frozen = frozen.len();
        let n_active = n_wann - n_frozen;
        if n_active > free.len() {
            return Err(WannierError::TooFewAllowedBands {
                k,
                spin,
                band: free.last().copied().unwrap_or(0),
                allowed: n_band
                    - selection.excluded[k * n_band..(k + 1) * n_band]
                        .iter()
                        .filter(|&&value| value)
                        .count(),
                n_wann,
            });
        }
        let mut subspace = ComplexMatrix::zeros(n_band, n_wann);
        for (column, &band) in frozen.iter().enumerate() {
            *subspace.get_mut(band, column) = Complex64::new(1.0, 0.0);
        }
        if n_active > 0 {
            // B is the projection restricted to the free allowed rows.
            let n_free = free.len();
            let mut b = ComplexMatrix::zeros(n_free, n_wann);
            for (row, &band) in free.iter().enumerate() {
                for column in 0..n_wann {
                    *b.get_mut(row, column) = projection.get(band, column);
                }
            }
            if n_active == n_wann {
                // Full-rank start: orthonormalize the supplied columns in
                // place instead of choosing an arbitrary eigenbasis of the
                // (possibly identity) Gram matrix.
                for column in 0..n_wann {
                    for previous in 0..column {
                        // Coefficient <q_previous | b_column> of the previous
                        // orthonormal column q_previous.
                        let mut overlap = Complex64::new(0.0, 0.0);
                        for (row, &band) in free.iter().enumerate() {
                            overlap += subspace.get(band, previous).conj() * b.get(row, column);
                        }
                        for (row, &band) in free.iter().enumerate() {
                            let value = b.get(row, column) - overlap * subspace.get(band, previous);
                            *b.get_mut(row, column) = value;
                        }
                    }
                    let norm_sq: f64 = (0..n_free)
                        .map(|row| {
                            let value = b.get(row, column);
                            value.re * value.re + value.im * value.im
                        })
                        .sum();
                    let norm = norm_sq.sqrt();
                    // Projections are dimensionless O(1) inputs; a residual at
                    // or below 1e-12 is roundoff and the column is dependent.
                    if norm <= 1.0e-12 || !norm.is_finite() {
                        return Err(WannierError::InsufficientStartRank {
                            k,
                            spin,
                            band: free.last().copied().unwrap_or(0),
                            rank: column,
                            required: n_active,
                        });
                    }
                    for (row, &band) in free.iter().enumerate() {
                        *subspace.get_mut(band, column) =
                            b.get(row, column) / Complex64::new(norm, 0.0);
                    }
                }
                subspaces.push(subspace);
                continue;
            }
            let mut gram = ComplexMatrix::zeros(n_wann, n_wann);
            for column in 0..n_wann {
                for other in 0..n_wann {
                    let mut sum = Complex64::new(0.0, 0.0);
                    for row in 0..n_free {
                        sum += b.get(row, column).conj() * b.get(row, other);
                    }
                    *gram.get_mut(column, other) = sum;
                }
            }
            for column in 0..n_wann {
                for row in column + 1..n_wann {
                    let value = (gram.get(row, column) + gram.get(column, row).conj())
                        * Complex64::new(0.5, 0.0);
                    *gram.get_mut(row, column) = value;
                    *gram.get_mut(column, row) = value.conj();
                }
            }
            let tensor = TypedTensor::<Complex64>::from_vec_col_major(
                vec![n_wann, n_wann],
                gram.data().to_vec(),
            )?;
            let eigh = tensor.eigh(&mut engine)?;
            let values = eigh.values.host_data()?.to_vec();
            let vectors = eigh.vectors.host_data()?.to_vec();
            let vectors = ComplexMatrix::from_col_major(n_wann, n_wann, vectors)?;
            let max_lambda = values.iter().fold(0.0_f64, |acc, value| acc.max(*value));
            // Relative cutoff: treat Gram eigenvalues at roundoff of the
            // largest one as zero when counting the available rank.
            let cutoff = 1.0e-12 * max_lambda;
            let mut order: Vec<usize> = (0..n_wann).collect();
            order.sort_by(|&left, &right| {
                values[right]
                    .total_cmp(&values[left])
                    .then_with(|| left.cmp(&right))
            });
            let rank = values.iter().filter(|value| **value > cutoff).count();
            if rank < n_active {
                return Err(WannierError::InsufficientStartRank {
                    k,
                    spin,
                    band: free.last().copied().unwrap_or(0),
                    rank,
                    required: n_active,
                });
            }
            for (active, &eigenvector_index) in order.iter().take(n_active).enumerate() {
                let lambda = values[eigenvector_index];
                let inv_sqrt = Complex64::new(1.0 / lambda.sqrt(), 0.0);
                let mut vector = vec![Complex64::new(0.0, 0.0); n_free];
                for (row, value) in vector.iter_mut().enumerate() {
                    let mut sum = Complex64::new(0.0, 0.0);
                    for column in 0..n_wann {
                        sum += b.get(row, column) * vectors.get(column, eigenvector_index);
                    }
                    *value = sum * inv_sqrt;
                }
                // Re-orthonormalize against earlier active vectors to remove
                // roundoff from nearly degenerate eigenvalues of B^dagger B.
                for earlier in 0..active {
                    // Coefficient <q_earlier | vector>, with the conjugate on
                    // the earlier orthonormal column.
                    let mut overlap = Complex64::new(0.0, 0.0);
                    for row in 0..n_free {
                        overlap += subspace.get(free[row], n_frozen + earlier).conj() * vector[row];
                    }
                    for row in 0..n_free {
                        vector[row] -= overlap * subspace.get(free[row], n_frozen + earlier);
                    }
                }
                let norm_sq: f64 = vector
                    .iter()
                    .map(|value| value.re * value.re + value.im * value.im)
                    .sum();
                let norm = norm_sq.sqrt();
                if norm == 0.0 || !norm.is_finite() {
                    return Err(WannierError::InsufficientStartRank {
                        k,
                        spin,
                        band: free.last().copied().unwrap_or(0),
                        rank: active,
                        required: n_active,
                    });
                }
                for row in 0..n_free {
                    *subspace.get_mut(free[row], n_frozen + active) =
                        vector[row] / Complex64::new(norm, 0.0);
                }
            }
        }
        subspaces.push(subspace);
    }
    Ok(subspaces)
}

fn project_overlaps(
    n_k: usize,
    n_links: usize,
    n_band: usize,
    n_wann: usize,
    overlaps: &[ComplexMatrix],
    neighbors: &[usize],
    subspaces: &[ComplexMatrix],
) -> Vec<ComplexMatrix> {
    let mut projected = Vec::with_capacity(n_k * n_links);
    let mut product = ComplexMatrix::zeros(n_band, n_wann);
    for k in 0..n_k {
        for link in 0..n_links {
            let index = k * n_links + link;
            matmul_into(&mut product, &overlaps[index], &subspaces[neighbors[index]]);
            let mut matrix = ComplexMatrix::zeros(n_wann, n_wann);
            matmul_adjoint_left_into(&mut matrix, &subspaces[k], &product);
            projected.push(matrix);
        }
    }
    projected
}

fn omega_i_from_overlaps(
    shells: &Shells,
    n_k: usize,
    n_wann: usize,
    overlaps: &[ComplexMatrix],
) -> f64 {
    let links = shells.links();
    let n_links = links.len();
    let inv_nk = 1.0 / n_k as f64;
    let mut omega_i = 0.0_f64;
    for k in 0..n_k {
        for (link_index, link) in links.iter().enumerate() {
            let matrix = &overlaps[k * n_links + link_index];
            let mut sum_sq = 0.0_f64;
            for value in matrix.data() {
                sum_sq += value.re * value.re + value.im * value.im;
            }
            omega_i += link.weight * (n_wann as f64 - sum_sq);
        }
    }
    omega_i * inv_nk
}

fn build_z(
    n_k: usize,
    n_band: usize,
    n_wann: usize,
    overlaps: &[ComplexMatrix],
    neighbors: &[usize],
    subspaces: &[ComplexMatrix],
    shells: &Shells,
) -> Vec<ComplexMatrix> {
    let links = shells.links();
    let n_links = links.len();
    let mut result = Vec::with_capacity(n_k);
    let mut product = ComplexMatrix::zeros(n_band, n_wann);
    for k in 0..n_k {
        let mut z = ComplexMatrix::zeros(n_band, n_band);
        for (link_index, link) in links.iter().enumerate() {
            let index = k * n_links + link_index;
            let neighbor = neighbors[index];
            matmul_into(&mut product, &overlaps[index], &subspaces[neighbor]);
            let weight = link.weight;
            let product_data = product.data();
            let z_data = z.data_mut();
            for column in 0..n_band {
                for row in 0..n_band {
                    let mut sum = Complex64::new(0.0, 0.0);
                    for inner in 0..n_wann {
                        sum += product_data[inner * n_band + row]
                            * product_data[inner * n_band + column].conj();
                    }
                    z_data[column * n_band + row] += sum * weight;
                }
            }
        }
        result.push(z);
    }
    result
}

fn mix_z(new: &[ComplexMatrix], previous: &[ComplexMatrix], mixing: f64) -> Vec<ComplexMatrix> {
    new.iter()
        .zip(previous.iter())
        .map(|(left, right)| {
            let mut mixed = ComplexMatrix::zeros(left.nrows(), left.ncols());
            for (out, (a, b)) in mixed
                .data_mut()
                .iter_mut()
                .zip(left.data().iter().zip(right.data().iter()))
            {
                *out = *a * (1.0 - mixing) + *b * mixing;
            }
            mixed
        })
        .collect()
}

fn select_subspace(
    n_k: usize,
    n_band: usize,
    n_wann: usize,
    selection: &BandSelection,
    z: &[ComplexMatrix],
    previous: &[ComplexMatrix],
    engine: &mut CpuEngine,
) -> Result<Vec<ComplexMatrix>> {
    let mut subspaces = Vec::with_capacity(n_k);
    for k in 0..n_k {
        let frozen = allowed_rows(selection, k, true);
        let free = allowed_rows(selection, k, false);
        let n_frozen = frozen.len();
        let n_active = n_wann - n_frozen;
        let mut subspace = ComplexMatrix::zeros(n_band, n_wann);
        for (column, &band) in frozen.iter().enumerate() {
            *subspace.get_mut(band, column) = Complex64::new(1.0, 0.0);
        }
        if n_active > 0 {
            let n_free = free.len();
            if n_active == n_free {
                for (offset, &band) in free.iter().enumerate() {
                    *subspace.get_mut(band, n_frozen + offset) = Complex64::new(1.0, 0.0);
                }
            } else {
                let mut block = ComplexMatrix::zeros(n_free, n_free);
                for column in 0..n_free {
                    for row in 0..n_free {
                        *block.get_mut(row, column) = z[k].get(free[row], free[column]);
                    }
                }
                for column in 0..n_free {
                    for row in column + 1..n_free {
                        let value = (block.get(row, column) + block.get(column, row).conj())
                            * Complex64::new(0.5, 0.0);
                        *block.get_mut(row, column) = value;
                        *block.get_mut(column, row) = value.conj();
                    }
                }
                let tensor = TypedTensor::<Complex64>::from_vec_col_major(
                    vec![n_free, n_free],
                    block.data().to_vec(),
                )?;
                let eigh = tensor.eigh(engine)?;
                let values = eigh.values.host_data()?.to_vec();
                let vectors = eigh.vectors.host_data()?.to_vec();
                let vectors = ComplexMatrix::from_col_major(n_free, n_free, vectors)?;
                let mut order: Vec<usize> = (0..n_free).collect();
                order.sort_by(|&left, &right| {
                    values[right]
                        .total_cmp(&values[left])
                        .then_with(|| left.cmp(&right))
                });
                for (active, &eigenvector_index) in order.iter().take(n_active).enumerate() {
                    for (row, &band) in free.iter().enumerate() {
                        *subspace.get_mut(band, n_frozen + active) =
                            vectors.get(row, eigenvector_index);
                    }
                }
            }
            // The eigensolver leaves an arbitrary phase on every eigenvector.
            // Align it with the previous subspace column so an unchanged
            // subspace keeps a smooth gauge instead of accumulating a random
            // phase winding around the k mesh.
            for active in 0..n_active {
                let column = n_frozen + active;
                let mut overlap = Complex64::new(0.0, 0.0);
                for band in 0..n_band {
                    overlap += previous[k].get(band, column).conj() * subspace.get(band, column);
                }
                let magnitude = (overlap.re * overlap.re + overlap.im * overlap.im).sqrt();
                // A nearly orthogonal previous column carries no usable phase.
                if magnitude > 1.0e-12 {
                    // <prev|new> = |o| e^{i theta}; multiply new by e^{-i theta}
                    // so its phase matches prev.
                    let phase = Complex64::new(overlap.re / magnitude, -overlap.im / magnitude);
                    for band in 0..n_band {
                        let value = subspace.get(band, column) * phase;
                        *subspace.get_mut(band, column) = value;
                    }
                }
            }
        }
        subspaces.push(subspace);
    }
    Ok(subspaces)
}

/// Disentangles and localizes an entangled (or isolated) manifold.
///
/// `overlaps` are the `N_band x N_band` overlap matrices in `(k, link)` order
/// matching [`Shells::links`]; `neighbors[k * n_links + link]` is the k-point
/// index of `k + b`. `selection` gives the frozen and excluded bands at every
/// k point; `spin` only labels errors. For entangled manifolds
/// (`N_band > N_W`), `projections` must hold one `N_band x N_W` matrix per k
/// point and supply the `N_W - N_frozen` independent free directions among
/// the allowed bands. For an isolated manifold (`N_band == N_W`) the
/// projections may be omitted and the bands are localized directly.
///
/// # Errors
///
/// Returns the typed band-selection errors of [`validate_band_selection`], an
/// insufficient starting rank, shape and finiteness errors, and the typed
/// errors of [`crate::localization::localize`] including a vanishing diagonal
/// overlap. A run that reaches an iteration limit is returned with
/// `converged == false`.
pub fn disentangle(
    shells: &Shells,
    overlaps: &[ComplexMatrix],
    neighbors: &[usize],
    projections: Option<&[ComplexMatrix]>,
    selection: &BandSelection,
    spin: usize,
    options: &DisentanglementOptions,
) -> Result<DisentanglementResult> {
    validate_options(options)?;
    let (n_k, n_band, n_links) =
        validate_disentangle_inputs(shells, overlaps, neighbors, selection)?;
    let n_wann = match projections {
        Some(matrices) => {
            if matrices.len() != n_k {
                return Err(WannierError::DimensionMismatch {
                    context: "projection count",
                    expected: n_k,
                    actual: matrices.len(),
                });
            }
            matrices[0].ncols()
        }
        None => n_band,
    };
    if n_wann == 0 || n_wann > n_band {
        return Err(WannierError::InvalidInput {
            context: "n_wann must lie in [1, n_band]",
        });
    }
    if let Some(matrices) = projections {
        for matrix in matrices {
            if matrix.nrows() != n_band || matrix.ncols() != n_wann {
                return Err(WannierError::DimensionMismatch {
                    context: "projection matrix",
                    expected: n_band * n_wann,
                    actual: matrix.nrows() * matrix.ncols(),
                });
            }
            check_finite(matrix, "projection matrix")?;
        }
    }
    validate_band_selection(selection, n_wann, spin)?;

    let mut subspaces = initial_subspace(n_k, n_band, n_wann, selection, projections, spin)?;
    let mut engine = CpuEngine::serial();
    let mut disentanglement_converged = n_band == n_wann;
    let mut disentanglement_iterations = 0usize;
    if n_band > n_wann {
        let mut projected = project_overlaps(
            n_k, n_links, n_band, n_wann, overlaps, neighbors, &subspaces,
        );
        let mut omega_i = omega_i_from_overlaps(shells, n_k, n_wann, &projected);
        let mut previous_z: Option<Vec<ComplexMatrix>> = None;
        while disentanglement_iterations < options.max_disentanglement_iterations {
            let z_new = build_z(n_k, n_band, n_wann, overlaps, neighbors, &subspaces, shells);
            let z_used = match &previous_z {
                Some(previous) => mix_z(&z_new, previous, options.mixing),
                None => z_new,
            };
            let new_subspaces = select_subspace(
                n_k,
                n_band,
                n_wann,
                selection,
                &z_used,
                &subspaces,
                &mut engine,
            )?;
            projected = project_overlaps(
                n_k,
                n_links,
                n_band,
                n_wann,
                overlaps,
                neighbors,
                &new_subspaces,
            );
            let new_omega_i = omega_i_from_overlaps(shells, n_k, n_wann, &projected);
            let change = (new_omega_i - omega_i).abs();
            subspaces = new_subspaces;
            omega_i = new_omega_i;
            previous_z = Some(z_used);
            disentanglement_iterations += 1;
            if change <= options.omega_i_tolerance {
                disentanglement_converged = true;
                break;
            }
        }
    }

    if let Some(projections) = projections {
        subspaces = align_subspace_gauge(subspaces, projections, selection, spin, &mut engine)?;
    }

    let projected = project_overlaps(
        n_k, n_links, n_band, n_wann, overlaps, neighbors, &subspaces,
    );
    let localization = localize(
        shells,
        n_k,
        &projected,
        neighbors,
        spin,
        &options.localization,
    )?;
    let mut unitaries = Vec::with_capacity(n_k);
    for (subspace, unitary) in subspaces.iter().zip(localization.unitaries.iter()) {
        unitaries.push(matmul(subspace, unitary));
    }
    Ok(DisentanglementResult {
        spread: localization.spread,
        centers: localization.centers,
        gradient_norm: localization.gradient_norm,
        converged: disentanglement_converged && localization.converged,
        disentanglement_iterations,
        localization_iterations: localization.iterations,
        disentanglement_converged,
        localization_converged: localization.converged,
        unitaries,
        overlaps: localization.overlaps,
    })
}

#[cfg(test)]
mod tests;
