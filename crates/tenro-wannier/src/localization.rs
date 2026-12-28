//! Localization of isolated bands by conjugate gradients on unitary matrices.
//!
//! The spread and its gauge gradient are those of [`crate::spread`] (section
//! 1.1 of the LCAO part of the book). The minimization follows section 1.7 of
//! the same chapter: the gauge is updated by `U(k) <- U(k) exp(H(k))` with an
//! anti-Hermitian step `H(k)`, and convergence is judged by the norm of the
//! gradient. Unlike the continuous branch tracking of section 1.7, the spread
//! and gradient use the principal branch of `Im ln M_nn`, the same convention
//! as [`crate::spread`]. For isolated bands the overlap matrices already have
//! the Wannier dimension, so this is the localization step of the Wannier
//! solver without disentanglement.

use tenferro_cpu::CpuEngine;
use tenferro_linalg::LinalgOps;
use tenferro_tensor::{Complex64, TypedTensor};

use crate::shells::Shells;
use crate::spread::{Spread, gradient, spread, validate_overlaps};
use crate::{ComplexMatrix, Result, WannierError};

/// Options of the isolated-band localization solver.
#[derive(Clone, Debug, PartialEq)]
pub struct LocalizationOptions {
    /// Maximum number of accepted conjugate-gradient steps.
    pub max_iterations: usize,
    /// Convergence threshold on the gradient norm
    /// `sqrt((1/N_k) sum_k ||G(k)||_F^2)`.
    pub gradient_tolerance: f64,
    /// Initial line-search step. The update is
    /// `H(k) = step * D(k) / (4 * |sum_b w_b|)` where `D` is the
    /// conjugate-gradient direction.
    pub initial_step: f64,
    /// Maximum number of Armijo backtracking trials per iteration.
    pub max_line_search_steps: usize,
}

impl Default for LocalizationOptions {
    fn default() -> Self {
        Self {
            max_iterations: 200,
            gradient_tolerance: 1e-8,
            initial_step: 0.5,
            max_line_search_steps: 40,
        }
    }
}

/// Result of the isolated-band localization solver.
#[derive(Clone, Debug, PartialEq)]
pub struct LocalizationResult {
    /// Spread components at the final gauge.
    pub spread: Spread,
    /// Wannier centers `rbar_n` at the final gauge.
    pub centers: Vec<[f64; 3]>,
    /// Norm `sqrt((1/N_k) sum_k ||G(k)||_F^2)` of the final gradient.
    pub gradient_norm: f64,
    /// Whether the gradient norm reached the requested tolerance.
    pub converged: bool,
    /// Number of accepted conjugate-gradient steps.
    pub iterations: usize,
    /// Gauge matrices `U(k)` applied to the input overlaps, in k order.
    pub unitaries: Vec<ComplexMatrix>,
    /// Overlap matrices in the final gauge, in `(k, link)` order.
    pub overlaps: Vec<ComplexMatrix>,
}

fn validate_options(options: &LocalizationOptions) -> Result<()> {
    if options.max_iterations == 0 {
        return Err(WannierError::InvalidInput {
            context: "max_iterations must be positive",
        });
    }
    if !options.gradient_tolerance.is_finite() || options.gradient_tolerance < 0.0 {
        return Err(WannierError::InvalidInput {
            context: "invalid gradient tolerance",
        });
    }
    if !options.initial_step.is_finite() || options.initial_step <= 0.0 {
        return Err(WannierError::InvalidInput {
            context: "initial_step must be finite and positive",
        });
    }
    if options.max_line_search_steps == 0 {
        return Err(WannierError::InvalidInput {
            context: "max_line_search_steps must be positive",
        });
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

// Small fixed-order N_W x N_W products in the caller's column-major layout.
// They are used once per k point and link per gauge update; tenferro's tensor
// construction and dispatch would dominate here, and no factorization is
// involved. The dense linear algebra of the solver (the overlap shape and
// gradient reductions) follows the same scalar loops as `spread`.

fn matmul(a: &ComplexMatrix, b: &ComplexMatrix) -> ComplexMatrix {
    let n = a.nrows();
    let mut out = ComplexMatrix::zeros(n, n);
    for column in 0..n {
        for row in 0..n {
            let mut sum = Complex64::new(0.0, 0.0);
            for inner in 0..n {
                sum += a.get(row, inner) * b.get(inner, column);
            }
            *out.get_mut(row, column) = sum;
        }
    }
    out
}

fn adjoint(a: &ComplexMatrix) -> ComplexMatrix {
    let n = a.nrows();
    let mut out = ComplexMatrix::zeros(n, n);
    for row in 0..n {
        for column in 0..n {
            *out.get_mut(column, row) = a.get(row, column).conj();
        }
    }
    out
}

fn add(a: &ComplexMatrix, b: &ComplexMatrix, factor: f64) -> ComplexMatrix {
    let mut out = a.clone();
    for (target, value) in out.data_mut().iter_mut().zip(b.data()) {
        *target += *value * factor;
    }
    out
}

fn scale(a: &ComplexMatrix, factor: f64) -> ComplexMatrix {
    let mut out = a.clone();
    for value in out.data_mut() {
        *value *= factor;
    }
    out
}

fn frobenius_norm(a: &ComplexMatrix) -> f64 {
    let mut max_abs = 0.0_f64;
    for value in a.data() {
        max_abs = max_abs.max(value.re.abs()).max(value.im.abs());
    }
    if max_abs == 0.0 {
        return 0.0;
    }
    if !max_abs.is_finite() {
        return f64::INFINITY;
    }
    let mut sum = 0.0_f64;
    for value in a.data() {
        let re = value.re / max_abs;
        let im = value.im / max_abs;
        sum += re * re + im * im;
    }
    max_abs * sum.sqrt()
}

/// Inner product `Re Tr(A^dagger B) = sum_ij Re(conj(A_ij) B_ij)`.
fn matrix_inner_product(a: &ComplexMatrix, b: &ComplexMatrix) -> f64 {
    let mut sum = 0.0_f64;
    for (x, y) in a.data().iter().zip(b.data().iter()) {
        sum += x.re * y.re + x.im * y.im;
    }
    sum
}

fn inner_product(a: &[ComplexMatrix], b: &[ComplexMatrix]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(left, right)| matrix_inner_product(left, right))
        .sum()
}

/// Exponentiates an anti-Hermitian matrix by scaling and squaring a Taylor
/// series. The result is unitary to rounding.
fn exp_anti_hermitian(h: &ComplexMatrix) -> ComplexMatrix {
    let order = h.nrows();
    let mut scaled = h.clone();
    let mut squarings = 0usize;
    loop {
        let norm = frobenius_norm(&scaled);
        if norm <= 0.5 {
            break;
        }
        if !scaled
            .data()
            .iter()
            .all(|value| value.re.is_finite() && value.im.is_finite())
        {
            return identity(order);
        }
        scaled = scale(&scaled, 0.5);
        squarings += 1;
        if squarings > 2000 {
            return identity(order);
        }
    }
    let mut result = identity(order);
    let mut term = identity(order);
    for degree in 1..=20 {
        term = scale(&matmul(&term, &scaled), 1.0 / degree as f64);
        result = add(&result, &term, 1.0);
    }
    for _ in 0..squarings {
        result = matmul(&result, &result);
    }
    result
}

fn alternate_unitary(order: usize, attempt: usize) -> Result<ComplexMatrix> {
    let mut state =
        0x9e37_79b9_7f4a_7c15_u64 ^ (attempt as u64 + 1).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    let mut next = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let unit = ((state >> 11) as f64) / ((1_u64 << 53) as f64);
        2.0 * unit - 1.0
    };
    let data: Vec<Complex64> = (0..order * order)
        .map(|_| Complex64::new(next(), next()))
        .collect();
    let tensor = TypedTensor::<Complex64>::from_vec_col_major(vec![order, order], data)?;
    let mut engine = CpuEngine::serial();
    let qr = tensor.qr(&mut engine)?;
    ComplexMatrix::from_col_major(order, order, qr.q.host_data()?.to_vec())
}

fn gradient_norm(gradient: &[ComplexMatrix], n_k: usize) -> f64 {
    (inner_product(gradient, gradient) / n_k as f64).sqrt()
}

/// Applies a unitary gauge update to all overlap matrices.
///
/// With `exponents[k] = exp(H(k))`, the new overlaps are
/// `exponents[k]^dagger * overlaps[k, link] * exponents[neighbor]`.
fn transform_overlaps(
    overlaps: &[ComplexMatrix],
    neighbors: &[usize],
    exponents: &[ComplexMatrix],
    n_k: usize,
    n_links: usize,
) -> Vec<ComplexMatrix> {
    let mut out = Vec::with_capacity(overlaps.len());
    for k in 0..n_k {
        let left = adjoint(&exponents[k]);
        for link in 0..n_links {
            let index = k * n_links + link;
            let right = &exponents[neighbors[index]];
            out.push(matmul(&matmul(&left, &overlaps[index]), right));
        }
    }
    out
}

/// Localizes isolated bands starting from the supplied overlap matrices.
///
/// `overlaps` are in `(k, link)` order matching [`Shells::links`], and
/// `neighbors[k * n_links + link]` is the k-point index of `k + b` for that
/// link. The solver minimizes the gauge-dependent part of the spread by
/// nonlinear conjugate gradients with Armijo backtracking, using the same
/// principal branch of `Im ln M_nn` as [`crate::spread::spread`] and
/// [`crate::spread::gradient`]. Continuous branch tracking from an arbitrary
/// input gauge can preserve a nonzero phase winding and stall above the
/// minimum, so the objective stays identical to D1's spread.
///
/// If the input has a vanishing diagonal overlap, a few deterministic
/// alternative gauges are tried at the reported k point, with a separate
/// budget for each k point, before the typed
/// [`WannierError::ZeroDiagonalOverlap`] is returned.
///
/// # Errors
///
/// Rejects inconsistent shapes, an invalid neighbor index, unpaired shells,
/// non-finite input and vanishing diagonal overlaps through the same typed
/// errors as [`crate::spread::spread`] and [`crate::spread::gradient`].
pub fn localize(
    shells: &Shells,
    n_k: usize,
    overlaps: &[ComplexMatrix],
    neighbors: &[usize],
    spin: usize,
    options: &LocalizationOptions,
) -> Result<LocalizationResult> {
    validate_options(options)?;
    let n_w = validate_overlaps(shells, n_k, overlaps)?;
    let n_links = shells.n_links();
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

    const MAX_ALTERNATE_GAUGES_PER_K: usize = 8;
    let mut unitaries = vec![identity(n_w); n_k];
    let mut current = overlaps.to_vec();
    let mut centers = vec![[0.0_f64; 3]; n_w];
    let mut alternate_attempts = vec![0usize; n_k];
    let mut current_spread = loop {
        match spread(shells, n_k, &current, spin, &mut centers) {
            Ok(value) => break value,
            Err(error) => {
                let zero_k = match &error {
                    WannierError::ZeroDiagonalOverlap { k, .. } => Some(*k),
                    _ => None,
                };
                if let Some(k) = zero_k
                    && n_w > 1
                    && alternate_attempts[k] < MAX_ALTERNATE_GAUGES_PER_K
                {
                    let gauge = alternate_unitary(n_w, alternate_attempts[k])?;
                    alternate_attempts[k] += 1;
                    let mut exponents = vec![identity(n_w); n_k];
                    exponents[k] = gauge;
                    current = transform_overlaps(&current, neighbors, &exponents, n_k, n_links);
                    unitaries[k] = matmul(&unitaries[k], &exponents[k]);
                    continue;
                }
                return Err(error);
            }
        }
    };
    let mut gradient_matrix = vec![ComplexMatrix::zeros(n_w, n_w); n_k];
    gradient(shells, n_k, &current, spin, &centers, &mut gradient_matrix)?;
    let mut current_gradient_norm = gradient_norm(&gradient_matrix, n_k);
    let mut converged = current_gradient_norm <= options.gradient_tolerance;
    let mut iterations = 0usize;
    let mut previous_gradient: Vec<ComplexMatrix> = Vec::new();
    let mut previous_direction: Vec<ComplexMatrix> = Vec::new();
    let mut have_previous = false;
    let mut step = options.initial_step;

    let weight_total: f64 = shells.links().iter().map(|link| link.weight).sum();
    let step_scale = if weight_total != 0.0 {
        1.0 / (4.0 * weight_total.abs())
    } else {
        1.0
    };

    while !converged && iterations < options.max_iterations {
        let mut direction = vec![ComplexMatrix::zeros(n_w, n_w); n_k];
        if have_previous {
            let mut numerator = 0.0_f64;
            let mut denominator = 0.0_f64;
            for k in 0..n_k {
                let difference = add(&gradient_matrix[k], &previous_gradient[k], -1.0);
                numerator += matrix_inner_product(&difference, &gradient_matrix[k]);
                denominator += matrix_inner_product(&previous_gradient[k], &previous_gradient[k]);
            }
            let beta = if denominator > 0.0 {
                (numerator / denominator).max(0.0)
            } else {
                0.0
            };
            for k in 0..n_k {
                direction[k] = add(&gradient_matrix[k], &previous_direction[k], beta);
            }
            let descent = inner_product(&gradient_matrix, &direction);
            if !descent.is_finite() || descent <= 0.0 {
                direction.clone_from(&gradient_matrix);
            }
        } else {
            direction.clone_from(&gradient_matrix);
        }

        let directional = inner_product(&gradient_matrix, &direction);
        if !directional.is_finite() || directional <= 0.0 {
            break;
        }
        let slope = -step_scale * directional / n_k as f64;

        let mut alpha = step;
        let mut trials = 0usize;
        let mut accepted = false;
        let mut trial_overlaps = current.clone();
        let mut trial_centers = centers.clone();
        let mut trial_spread = current_spread;
        let mut exponents = vec![ComplexMatrix::zeros(n_w, n_w); n_k];
        for _ in 0..options.max_line_search_steps {
            let mut expand = false;
            let mut finite_step = true;
            for k in 0..n_k {
                let h = scale(&direction[k], alpha * step_scale);
                if !h
                    .data()
                    .iter()
                    .all(|value| value.re.is_finite() && value.im.is_finite())
                {
                    finite_step = false;
                    break;
                }
                let norm = frobenius_norm(&h);
                if !norm.is_finite() || norm > 1.0e6 {
                    finite_step = false;
                    break;
                }
                exponents[k] = exp_anti_hermitian(&h);
            }
            if !finite_step {
                trials += 1;
                alpha *= 0.5;
                if alpha < 1.0e-14 {
                    break;
                }
                continue;
            }
            trial_overlaps = transform_overlaps(&current, neighbors, &exponents, n_k, n_links);
            let evaluation = spread(shells, n_k, &trial_overlaps, spin, &mut trial_centers);
            match evaluation {
                Ok(candidate) => {
                    let armijo =
                        candidate.total() <= current_spread.total() + 1.0e-4 * alpha * slope;
                    let predicted_decrease = -alpha * slope;
                    let directional_accept =
                        if predicted_decrease <= 1.0e-12 * current_spread.total().abs() {
                            // Near the minimum the decrease is below the resolution
                            // of the total spread. Check the approximate Wolfe
                            // conditions on the directional derivative instead.
                            let mut trial_gradient = vec![ComplexMatrix::zeros(n_w, n_w); n_k];
                            gradient(
                                shells,
                                n_k,
                                &trial_overlaps,
                                spin,
                                &trial_centers,
                                &mut trial_gradient,
                            )?;
                            let mut transported_direction = Vec::with_capacity(n_k);
                            for k in 0..n_k {
                                let left = adjoint(&exponents[k]);
                                transported_direction
                                    .push(matmul(&matmul(&left, &direction[k]), &exponents[k]));
                            }
                            let trial_slope = -step_scale
                                * inner_product(&trial_gradient, &transported_direction)
                                / n_k as f64;
                            let curvature = 0.9 * slope;
                            if trial_slope < curvature {
                                // The step is too short for the curvature
                                // condition; enlarge it instead of backtracking.
                                expand = true;
                            }
                            trial_slope >= curvature && trial_slope <= (2.0 * 1.0e-4 - 1.0) * slope
                        } else {
                            armijo
                        };
                    if directional_accept {
                        trial_spread = candidate;
                        accepted = true;
                        break;
                    }
                }
                Err(WannierError::ZeroDiagonalOverlap { .. }) => {
                    // A large trial step can push a diagonal overlap through
                    // zero; shorten the step and try again.
                }
                Err(error) => return Err(error),
            }
            trials += 1;
            if expand {
                alpha *= 2.0;
                if alpha > 1.0e12 {
                    break;
                }
            } else {
                alpha *= 0.5;
                if alpha < 1.0e-14 {
                    break;
                }
            }
        }
        if !accepted {
            break;
        }
        step = if trials == 0 {
            alpha * 2.0
        } else {
            alpha * 1.5
        };

        iterations += 1;
        for k in 0..n_k {
            unitaries[k] = matmul(&unitaries[k], &exponents[k]);
        }
        let mut transported_gradient = Vec::with_capacity(n_k);
        for k in 0..n_k {
            let left = adjoint(&exponents[k]);
            transported_gradient.push(matmul(&matmul(&left, &gradient_matrix[k]), &exponents[k]));
        }
        previous_gradient = transported_gradient;
        previous_direction = direction;
        have_previous = true;
        current = trial_overlaps;
        centers = trial_centers;
        current_spread = trial_spread;
        gradient(shells, n_k, &current, spin, &centers, &mut gradient_matrix)?;
        current_gradient_norm = gradient_norm(&gradient_matrix, n_k);
        if current_gradient_norm <= options.gradient_tolerance {
            converged = true;
            break;
        }
    }

    Ok(LocalizationResult {
        spread: current_spread,
        centers,
        gradient_norm: current_gradient_norm,
        converged,
        iterations,
        unitaries,
        overlaps: current,
    })
}

#[cfg(test)]
mod tests;
