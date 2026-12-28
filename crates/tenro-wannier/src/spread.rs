//! Marzari-Vanderbilt spread functional and its gauge gradient.
//!
//! The formulas are those of section 1.1 of the LCAO part of the book:
//!
//! ```text
//! rbar_n = -1/N_k sum_{k,b} w_b b Im ln M_nn(k,b)
//! Omega_I  = 1/N_k sum_{k,b} w_b (N_W - sum_{mn} |M_mn|^2)
//! Omega_OD = 1/N_k sum_{k,b} w_b sum_{m != n} |M_mn|^2
//! Omega_D  = 1/N_k sum_{k,b} w_b sum_n (-Im ln M_nn - b . rbar_n)^2
//! ```
//!
//! Overlap matrices are supplied in the order of [`crate::shells::Shells::links`],
//! with k points as the outer index: `overlaps[k * n_links + link]`. In this
//! step (plain lists of points, no iteration) `Im ln M_nn` uses the principal
//! branch returned by `atan2`; continuity across minimization iterations belongs
//! to the localization step.
//!
//! The gradient formula requires symmetric link sets (for every `b` in a shell,
//! `-b` is in the same shell) and overlaps satisfying
//! `M(k,b)† = M(k+b,-b)`. `spread` itself does not require these conditions,
//! while `gradient` rejects an unpaired shell with
//! [`WannierError::MissingOppositeVector`].

use tenferro_tensor::Complex64;

use crate::shells::{OPPOSITE_VECTOR_TOLERANCE, Shells, missing_opposite_vector};
use crate::{ComplexMatrix, Result, WannierError};

/// A diagonal overlap magnitude below this value is treated as vanishing.
///
/// The book names `1e-8` as the small-overlap threshold in section 1.7 of the
/// LCAO part; the spread needs `ln M_nn` and the gradient divides by `M_nn`.
pub const DIAGONAL_OVERLAP_TOLERANCE: f64 = 1e-8;

/// The three Marzari-Vanderbilt spread components, in squared length units.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Spread {
    /// Gauge-invariant spread `Omega_I`.
    pub omega_i: f64,
    /// Diagonal gauge-dependent spread `Omega_D`.
    pub omega_d: f64,
    /// Off-diagonal gauge-dependent spread `Omega_OD`.
    pub omega_od: f64,
}

impl Spread {
    /// Total spread `Omega_I + Omega_D + Omega_OD`.
    pub fn total(&self) -> f64 {
        self.omega_i + self.omega_d + self.omega_od
    }
}

fn validate_overlaps(shells: &Shells, n_k: usize, overlaps: &[ComplexMatrix]) -> Result<usize> {
    if n_k == 0 {
        return Err(WannierError::InvalidInput {
            context: "n_k must be positive",
        });
    }
    let n_links = shells.n_links();
    if n_links == 0 {
        return Err(WannierError::InvalidInput {
            context: "shells have no links",
        });
    }
    let expected = n_k.checked_mul(n_links).ok_or(WannierError::InvalidInput {
        context: "overlap count overflow",
    })?;
    if overlaps.len() != expected {
        return Err(WannierError::DimensionMismatch {
            context: "overlap count",
            expected,
            actual: overlaps.len(),
        });
    }
    let n_w = overlaps[0].nrows();
    if n_w == 0 {
        return Err(WannierError::InvalidInput {
            context: "overlap matrix has zero size",
        });
    }
    for matrix in overlaps {
        if !matrix.is_square() {
            return Err(WannierError::DimensionMismatch {
                context: "square overlap matrix",
                expected: n_w * n_w,
                actual: matrix.nrows() * matrix.ncols(),
            });
        }
        if matrix.nrows() != n_w {
            return Err(WannierError::DimensionMismatch {
                context: "overlap matrix order",
                expected: n_w,
                actual: matrix.nrows(),
            });
        }
        for value in matrix.data() {
            if !value.re.is_finite() || !value.im.is_finite() {
                return Err(WannierError::NonFinite {
                    context: "overlap matrix",
                });
            }
        }
    }
    Ok(n_w)
}

fn diagonal_overlap(
    matrix: &ComplexMatrix,
    band: usize,
    k: usize,
    spin: usize,
    link: usize,
) -> Result<(Complex64, f64)> {
    let d = matrix.get(band, band);
    let magnitude_sq = d.re * d.re + d.im * d.im;
    if !magnitude_sq.is_finite() {
        return Err(WannierError::NonFinite {
            context: "diagonal overlap",
        });
    }
    if magnitude_sq < DIAGONAL_OVERLAP_TOLERANCE * DIAGONAL_OVERLAP_TOLERANCE {
        return Err(WannierError::ZeroDiagonalOverlap {
            k,
            spin,
            link,
            band,
        });
    }
    let phase = d.im.atan2(d.re);
    Ok((d, phase))
}

/// Evaluates the spread components and fills `centers` with `rbar_n`.
///
/// `centers` must have length equal to the overlap matrix order and is
/// overwritten. No allocation is done in the loop over k points, links and
/// bands.
///
/// # Errors
///
/// Returns [`WannierError::DimensionMismatch`] for inconsistent shapes,
/// [`WannierError::ZeroDiagonalOverlap`] naming k, spin, link and band when a
/// diagonal overlap vanishes, or [`WannierError::InvalidInput`] for an empty
/// problem.
pub fn spread(
    shells: &Shells,
    n_k: usize,
    overlaps: &[ComplexMatrix],
    spin: usize,
    centers: &mut [[f64; 3]],
) -> Result<Spread> {
    let n_w = validate_overlaps(shells, n_k, overlaps)?;
    if centers.len() != n_w {
        return Err(WannierError::DimensionMismatch {
            context: "centers",
            expected: n_w,
            actual: centers.len(),
        });
    }
    centers.fill([0.0; 3]);
    let links = shells.links();
    let n_links = links.len();
    let inv_nk = 1.0 / n_k as f64;
    let mut omega_i = 0.0_f64;
    let mut omega_od = 0.0_f64;

    for k in 0..n_k {
        for (link_index, link) in links.iter().enumerate() {
            let matrix = &overlaps[k * n_links + link_index];
            let weight = link.weight;
            let b = link.b;
            let mut sum_sq = 0.0_f64;
            let mut diagonal_sq = 0.0_f64;
            let data = matrix.data();
            for column in 0..n_w {
                for row in 0..n_w {
                    let value = data[column * n_w + row];
                    let magnitude_sq = value.re * value.re + value.im * value.im;
                    sum_sq += magnitude_sq;
                    if row == column {
                        diagonal_sq += magnitude_sq;
                    }
                }
                let (_, phase) = diagonal_overlap(matrix, column, k, spin, link_index)?;
                let factor = -inv_nk * weight * phase;
                centers[column][0] += factor * b[0];
                centers[column][1] += factor * b[1];
                centers[column][2] += factor * b[2];
            }
            omega_i += weight * (n_w as f64 - sum_sq);
            omega_od += weight * (sum_sq - diagonal_sq);
        }
    }

    let mut omega_d = 0.0_f64;
    for k in 0..n_k {
        for (link_index, link) in links.iter().enumerate() {
            let matrix = &overlaps[k * n_links + link_index];
            let weight = link.weight;
            let b = link.b;
            for (band, center) in centers.iter().enumerate() {
                let (_, phase) = diagonal_overlap(matrix, band, k, spin, link_index)?;
                let dot = b[0] * center[0] + b[1] * center[1] + b[2] * center[2];
                let residual = -phase - dot;
                omega_d += weight * residual * residual;
            }
        }
    }

    Ok(Spread {
        omega_i: omega_i * inv_nk,
        omega_d: omega_d * inv_nk,
        omega_od: omega_od * inv_nk,
    })
}

/// Evaluates the gauge gradient `G(k)` for the supplied centers `rbar_n`.
///
/// `gradient` must have length `n_k`; each matrix must be square of the
/// overlap order and is overwritten with `G(k)`. The gradient is anti-Hermitian
/// and satisfies
/// `d Omega(U exp(eps H)) / d eps = 1/N_k sum_k Tr(G(k) H(k))` for
/// anti-Hermitian `H(k)`. The formula requires every shell to contain `-b`
/// whenever it contains `b`, and the overlaps to satisfy
/// `M(k,b)† = M(k+b,-b)`. No allocation is done in the loop over k points,
/// links and bands.
///
/// # Errors
///
/// Returns the same shape, input and vanishing-diagonal-overlap errors as
/// [`spread`], plus [`WannierError::MissingOppositeVector`] when a shell does
/// not contain both `b` and `-b`.
pub fn gradient(
    shells: &Shells,
    n_k: usize,
    overlaps: &[ComplexMatrix],
    spin: usize,
    centers: &[[f64; 3]],
    gradient: &mut [ComplexMatrix],
) -> Result<()> {
    let n_w = validate_overlaps(shells, n_k, overlaps)?;
    for (index, shell) in shells.shells().iter().enumerate() {
        if let Some(b) = missing_opposite_vector(&shell.vectors, OPPOSITE_VECTOR_TOLERANCE) {
            return Err(WannierError::MissingOppositeVector { shell: index, b });
        }
    }
    if centers.len() != n_w {
        return Err(WannierError::DimensionMismatch {
            context: "centers",
            expected: n_w,
            actual: centers.len(),
        });
    }
    if gradient.len() != n_k {
        return Err(WannierError::DimensionMismatch {
            context: "gradient matrices",
            expected: n_k,
            actual: gradient.len(),
        });
    }
    for matrix in gradient.iter() {
        if !matrix.is_square() {
            return Err(WannierError::DimensionMismatch {
                context: "square gradient matrix",
                expected: n_w * n_w,
                actual: matrix.nrows() * matrix.ncols(),
            });
        }
        if matrix.nrows() != n_w {
            return Err(WannierError::DimensionMismatch {
                context: "gradient matrix order",
                expected: n_w,
                actual: matrix.nrows(),
            });
        }
    }

    let links = shells.links();
    let n_links = links.len();
    let inv_2i = Complex64::new(0.0, -0.5);
    let half = Complex64::new(0.5, 0.0);
    let zero = Complex64::new(0.0, 0.0);

    for k in 0..n_k {
        let out = &mut gradient[k];
        out.data_mut().fill(zero);
        for (link_index, link) in links.iter().enumerate() {
            let matrix = &overlaps[k * n_links + link_index];
            let b = link.b;
            let factor = Complex64::new(4.0 * link.weight, 0.0);
            for (column, center) in centers.iter().enumerate() {
                let (d, phase) = diagonal_overlap(matrix, column, k, spin, link_index)?;
                let magnitude_sq = d.re * d.re + d.im * d.im;
                let inv_d = d.conj() * (1.0 / magnitude_sq);
                let dot = b[0] * center[0] + b[1] * center[1] + b[2] * center[2];
                let factor_phase = Complex64::new(phase + dot, 0.0);
                let data = out.data_mut();
                for row in 0..n_w {
                    let mmn = matrix.get(row, column);
                    let r = mmn * d.conj();
                    let t = mmn * inv_d * factor_phase;
                    let term = t * inv_2i;
                    let half_r = r * half;
                    let forward = column * n_w + row;
                    let backward = row * n_w + column;
                    data[forward] += factor * (half_r - term);
                    data[backward] += factor * (term.conj() - half_r.conj());
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
