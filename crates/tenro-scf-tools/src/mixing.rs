//! Stabilized Anderson mixing over a caller-provided vector space.
//!
//! Ported from SIRIUS `src/mixer/anderson_stable_mixer.hpp` and
//! `src/mixer/mixer.hpp` at commit 035af6f177f761aa2eb9fdb94b30921f9c0a6b2e.
//! Copyright (c), ETH Zurich. All rights reserved.
//! SPDX-License-Identifier: BSD-3-Clause
//!
//! The mixer solves only the small least-squares problem. The vectors and
//! their history stay in the caller's storage (host, ranks or device) behind
//! [`MixingSpace`]. The least-squares problem is solved in the metric of that
//! space from a batch of inner products, with a two-pass Gram-Schmidt QR that
//! drops nearly dependent directions and a triangular solve through tenferro.
//! A mixing step minimizes
//!
//! ```text
//! || g_n - sum_j alpha_j (g_j - g_{j-1}) ||,
//! ```
//!
//! where `g = P(F(x) - x)` is the preconditioned residual, and updates
//!
//! ```text
//! x_{n+1} = x_n + beta * g_n
//!           - beta * sum_j h_j q_j
//!           - sum_j alpha_j (x_j - x_{j-1}),
//! ```
//!
//! with `Q R` the QR factorization of the residual differences and
//! `h = Q^T g_n`, `R alpha = h`. The update uses only linear combinations of
//! caller-owned vectors, so the vectors never leave their layout.

use std::error::Error;
use std::fmt;

use tenferro_cpu::CpuEngine;
use tenferro_linalg::{LinalgOps, TriangularSolveOptions, Uplo};
use tenferro_tensor::TypedTensor;

/// Relative residual norm below which a new residual difference is treated
/// as linearly dependent on the stored directions and dropped.
const DROP_REL_TOL: f64 = 1.0e-10;

/// Operations the mixer needs from the caller's vector space.
///
/// `Vector` is an opaque handle or value for the caller's vector type. The
/// implementation keeps the data where it lives (host, ranks or device) and
/// performs every reduction over ranks/owners in a fixed order.
pub trait MixingSpace {
    /// Caller's vector type.
    type Vector: Clone;
    /// Error returned by the caller's vector operations.
    type Error: Error + 'static;

    /// Computes the batch of inner products `<a[i], b[j]>` in the metric.
    ///
    /// Writes `a.len() * b.len()` values row-major into `out`, so entry
    /// `(i, j)` is at `i * b.len() + j`. The whole batch is one reduction over
    /// the owners of the vector data.
    fn inner_products(
        &mut self,
        a: &[&Self::Vector],
        b: &[&Self::Vector],
        out: &mut [f64],
    ) -> Result<(), Self::Error>;

    /// Writes `out = sum_i coefficients[i] * vectors[i]`.
    fn linear_combination(
        &mut self,
        coefficients: &[f64],
        vectors: &[&Self::Vector],
        out: &mut Self::Vector,
    ) -> Result<(), Self::Error>;

    /// Applies the preconditioner to `input` and writes the result to `output`.
    fn precondition(
        &mut self,
        input: &Self::Vector,
        output: &mut Self::Vector,
    ) -> Result<(), Self::Error>;

    /// Allocates a zero vector with the same layout as `like`.
    fn zeros_like(&mut self, like: &Self::Vector) -> Result<Self::Vector, Self::Error>;
}

/// Error in the configuration of an [`Anderson`] mixer.
#[derive(Debug, Clone, PartialEq)]
pub enum MixingConfigError {
    /// The history limit must be at least one.
    ZeroHistory,
    /// `beta` must be finite and strictly positive.
    InvalidBeta { beta: f64 },
}

impl fmt::Display for MixingConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroHistory => write!(f, "Anderson history limit must be at least one"),
            Self::InvalidBeta { beta } => {
                write!(f, "Anderson beta must be finite and positive, got {beta}")
            }
        }
    }
}

impl Error for MixingConfigError {}

/// Error from one mixing step.
#[derive(Debug)]
pub enum MixingError<E> {
    /// An inner product was not finite.
    NonFiniteInnerProduct { row: usize, col: usize, value: f64 },
    /// A coefficient passed to a linear combination was not finite.
    NonFiniteCoefficient { index: usize, value: f64 },
    /// A diagonal entry of the QR factor was not positive and finite.
    SingularDirection { index: usize, diagonal: f64 },
    /// The small triangular solve through tenferro failed.
    LinearAlgebra(tenferro_tensor::Error),
    /// The caller's vector space operation failed.
    Space { operation: &'static str, source: E },
}

impl<E: fmt::Display> fmt::Display for MixingError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFiniteInnerProduct { row, col, value } => {
                write!(f, "non-finite inner product at ({row}, {col}): {value}")
            }
            Self::NonFiniteCoefficient { index, value } => {
                write!(f, "non-finite mixing coefficient at index {index}: {value}")
            }
            Self::SingularDirection { index, diagonal } => {
                write!(
                    f,
                    "singular Anderson direction at index {index}: diagonal {diagonal}"
                )
            }
            Self::LinearAlgebra(error) => {
                write!(f, "small Anderson least-squares solve failed: {error}")
            }
            Self::Space { operation, source } => {
                write!(f, "mixing space operation `{operation}` failed: {source}")
            }
        }
    }
}

impl<E: Error + 'static> Error for MixingError<E> {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::LinearAlgebra(error) => Some(error),
            Self::Space { source, .. } => Some(source),
            _ => None,
        }
    }
}

/// Report returned by one mixing step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MixReport {
    /// Number of residual differences kept after the step.
    pub history_len: usize,
    /// Whether the new residual difference was dropped as dependent.
    pub new_direction_dropped: bool,
}

/// Saved state of an [`Anderson`] mixer, including the history vectors.
///
/// The state can be cloned and restored later; continuing from a restored
/// state is bitwise identical to continuing from the original.
#[derive(Clone, Debug)]
pub struct MixerState<V> {
    max_history: usize,
    beta: f64,
    /// Orthonormal basis of the stored preconditioned residual differences.
    q: Vec<V>,
    /// Upper-triangular `R` in row-major order, `q.len() x q.len()`.
    r: Vec<f64>,
    /// Raw iterate differences matching the original residual-difference columns.
    dx: Vec<V>,
    previous_input: Option<V>,
    previous_residual: Option<V>,
    dropped_directions: usize,
}

/// Stabilized Anderson mixer with a bounded history.
///
/// `max_history` is the maximum number of residual-difference directions kept.
pub struct Anderson<V> {
    state: MixerState<V>,
}

impl<V> Anderson<V> {
    /// Creates a mixer with at most `max_history` residual-difference
    /// directions and damping factor `beta`.
    ///
    /// # Errors
    ///
    /// Returns [`MixingConfigError::ZeroHistory`] for `max_history == 0` and
    /// [`MixingConfigError::InvalidBeta`] unless `beta` is finite and positive.
    pub fn new(max_history: usize, beta: f64) -> Result<Self, MixingConfigError> {
        if max_history == 0 {
            return Err(MixingConfigError::ZeroHistory);
        }
        if !beta.is_finite() || beta <= 0.0 {
            return Err(MixingConfigError::InvalidBeta { beta });
        }
        Ok(Self {
            state: MixerState {
                max_history,
                beta,
                q: Vec::new(),
                r: Vec::new(),
                dx: Vec::new(),
                previous_input: None,
                previous_residual: None,
                dropped_directions: 0,
            },
        })
    }

    /// Returns the configured history limit.
    pub fn max_history(&self) -> usize {
        self.state.max_history
    }

    /// Returns the damping factor `beta`.
    pub fn beta(&self) -> f64 {
        self.state.beta
    }

    /// Returns the number of residual differences currently stored.
    pub fn history_len(&self) -> usize {
        self.state.q.len()
    }

    /// Returns the total number of directions dropped as dependent.
    pub fn dropped_directions(&self) -> usize {
        self.state.dropped_directions
    }
}

impl<V: Clone> Anderson<V> {
    /// Saves the complete mixer state, including the history vectors.
    pub fn save(&self) -> MixerState<V> {
        self.state.clone()
    }

    /// Restores a mixer from a previously saved state.
    pub fn restore(state: MixerState<V>) -> Self {
        Self { state }
    }

    /// Performs one Anderson mixing step.
    ///
    /// `input` is the current iterate `x_n`, `output` is `F(x_n)`, and
    /// `mixed` receives `x_{n+1}`. The first step without history is
    /// `mixed = input + beta * P(output - input)`.
    ///
    /// # Errors
    ///
    /// Returns [`MixingError`] if an inner product or coefficient is not
    /// finite, if the small triangular system is singular, if tenferro fails,
    /// or if the caller's [`MixingSpace`] operation fails.
    pub fn mix<S>(
        &mut self,
        space: &mut S,
        input: &V,
        output: &V,
        mixed: &mut V,
    ) -> Result<MixReport, MixingError<S::Error>>
    where
        S: MixingSpace<Vector = V>,
    {
        // Residual f = output - input, then preconditioned residual g = P f.
        let mut residual = space.zeros_like(input).map_err(space_error("zeros_like"))?;
        space
            .linear_combination(&[1.0, -1.0], &[output, input], &mut residual)
            .map_err(space_error("linear_combination"))?;
        let mut g = space.zeros_like(input).map_err(space_error("zeros_like"))?;
        space
            .precondition(&residual, &mut g)
            .map_err(space_error("precondition"))?;

        let mut dropped_new = false;
        let h = if self.state.previous_input.is_some() && self.state.previous_residual.is_some() {
            let (dx_new, dg_new) = {
                let previous_input = self
                    .state
                    .previous_input
                    .as_ref()
                    .expect("checked previous_input");
                let previous_residual = self
                    .state
                    .previous_residual
                    .as_ref()
                    .expect("checked previous_residual");
                let mut dx_new = space.zeros_like(input).map_err(space_error("zeros_like"))?;
                space
                    .linear_combination(&[1.0, -1.0], &[input, previous_input], &mut dx_new)
                    .map_err(space_error("linear_combination"))?;
                let mut dg_new = space.zeros_like(input).map_err(space_error("zeros_like"))?;
                space
                    .linear_combination(&[1.0, -1.0], &[&g, previous_residual], &mut dg_new)
                    .map_err(space_error("linear_combination"))?;
                (dx_new, dg_new)
            };
            let (h, dropped) = self.add_direction(space, &dg_new, dx_new, &g)?;
            dropped_new = dropped;
            h
        } else {
            Vec::new()
        };

        let alpha = self.solve_r(&h)?;
        let m = self.state.q.len();
        debug_assert_eq!(h.len(), m);
        debug_assert_eq!(alpha.len(), m);
        debug_assert_eq!(self.state.dx.len(), m);

        // mixed = input + beta*g - beta * sum h_i q_i - sum alpha_i dx_i.
        let mut coefficients = Vec::with_capacity(2 + 2 * m);
        let mut vectors: Vec<&V> = Vec::with_capacity(2 + 2 * m);
        coefficients.push(1.0);
        vectors.push(input);
        coefficients.push(self.state.beta);
        vectors.push(&g);
        for (i, q_i) in self.state.q.iter().enumerate() {
            coefficients.push(-self.state.beta * h[i]);
            vectors.push(q_i);
        }
        for (i, dx_i) in self.state.dx.iter().enumerate() {
            coefficients.push(-alpha[i]);
            vectors.push(dx_i);
        }
        for (index, &value) in coefficients.iter().enumerate() {
            if !value.is_finite() {
                return Err(MixingError::NonFiniteCoefficient { index, value });
            }
        }
        space
            .linear_combination(&coefficients, &vectors, mixed)
            .map_err(space_error("linear_combination"))?;

        self.state.previous_input = Some(input.clone());
        self.state.previous_residual = Some(g);

        Ok(MixReport {
            history_len: self.state.q.len(),
            new_direction_dropped: dropped_new,
        })
    }

    /// Adds one residual difference to the history, dropping it if it is
    /// nearly dependent on the stored directions. Returns `h = Q^T g` for the
    /// resulting basis.
    fn add_direction<S>(
        &mut self,
        space: &mut S,
        dg_new: &V,
        dx_new: V,
        g: &V,
    ) -> Result<(Vec<f64>, bool), MixingError<S::Error>>
    where
        S: MixingSpace<Vector = V>,
    {
        let k = self.state.q.len();

        // Batch A: Q^T dg_new, Q^T g, ||dg_new||^2, <dg_new, g>.
        let mut a: Vec<&V> = self.state.q.iter().collect();
        a.push(dg_new);
        let b = [dg_new, g];
        let mut products = vec![0.0; (k + 1) * 2];
        space
            .inner_products(&a, &b, &mut products)
            .map_err(space_error("inner_products"))?;
        check_inner_products(&products, k + 1, 2)?;

        let c: Vec<f64> = (0..k).map(|i| products[2 * i]).collect();
        let h_old: Vec<f64> = (0..k).map(|i| products[2 * i + 1]).collect();
        let original_norm_sq = products[2 * k];
        let dg_dot_g = products[2 * k + 1];

        if original_norm_sq <= 0.0 {
            self.state.dropped_directions += 1;
            return Ok((h_old, true));
        }

        // First Gram-Schmidt pass: w1 = dg_new - sum c_i q_i.
        let mut w1 = space
            .zeros_like(dg_new)
            .map_err(space_error("zeros_like"))?;
        let mut coefficients = Vec::with_capacity(k + 1);
        let mut vectors: Vec<&V> = Vec::with_capacity(k + 1);
        coefficients.push(1.0);
        vectors.push(dg_new);
        for (i, q_i) in self.state.q.iter().enumerate() {
            coefficients.push(-c[i]);
            vectors.push(q_i);
        }
        space
            .linear_combination(&coefficients, &vectors, &mut w1)
            .map_err(space_error("linear_combination"))?;

        // Batch B: Q^T w1 and ||w1||^2 for the second pass.
        let mut a2: Vec<&V> = self.state.q.iter().collect();
        a2.push(&w1);
        let b2 = [&w1];
        let mut products2 = vec![0.0; k + 1];
        space
            .inner_products(&a2, &b2, &mut products2)
            .map_err(space_error("inner_products"))?;
        check_inner_products(&products2, k + 1, 1)?;
        let c2 = &products2[..k];
        let norm_sq_w1 = products2[k];
        let c2_sq: f64 = c2.iter().map(|value| value * value).sum();
        let norm_sq = (norm_sq_w1 - c2_sq).max(0.0);

        let threshold_sq = DROP_REL_TOL * DROP_REL_TOL * original_norm_sq;
        if !norm_sq.is_finite() || norm_sq <= threshold_sq {
            self.state.dropped_directions += 1;
            return Ok((h_old, true));
        }

        // Second pass: w2 = dg_new - sum (c_i + c2_i) q_i.
        let total: Vec<f64> = (0..k).map(|i| c[i] + c2[i]).collect();
        let mut coefficients2 = Vec::with_capacity(k + 1);
        let mut vectors2: Vec<&V> = Vec::with_capacity(k + 1);
        coefficients2.push(1.0);
        vectors2.push(dg_new);
        for (i, q_i) in self.state.q.iter().enumerate() {
            coefficients2.push(-total[i]);
            vectors2.push(q_i);
        }
        space
            .linear_combination(&coefficients2, &vectors2, &mut w1)
            .map_err(space_error("linear_combination"))?;

        let norm = norm_sq.sqrt();
        if !norm.is_finite() || norm <= 0.0 {
            self.state.dropped_directions += 1;
            return Ok((h_old, true));
        }
        let mut q_new = space.zeros_like(&w1).map_err(space_error("zeros_like"))?;
        space
            .linear_combination(&[1.0 / norm], &[&w1], &mut q_new)
            .map_err(space_error("linear_combination"))?;

        let projected = total
            .iter()
            .zip(h_old.iter())
            .map(|(coefficient, h_i)| coefficient * h_i)
            .sum::<f64>();
        let h_new = (dg_dot_g - projected) / norm;
        if !h_new.is_finite() {
            return Err(MixingError::NonFiniteCoefficient {
                index: k,
                value: h_new,
            });
        }

        // Extend R with the new column (total, norm).
        let new_m = k + 1;
        let mut new_r = vec![0.0; new_m * new_m];
        for col in 0..k {
            for row in 0..=col {
                new_r[row * new_m + col] = self.state.r[row * k + col];
            }
        }
        for row in 0..k {
            new_r[row * new_m + k] = total[row];
        }
        new_r[k * new_m + k] = norm;

        self.state.q.push(q_new);
        self.state.dx.push(dx_new);
        self.state.r = new_r;

        let mut h = h_old;
        h.push(h_new);

        if self.state.q.len() > self.state.max_history {
            h = self.drop_oldest(space, h)?;
        }
        Ok((h, false))
    }

    /// Drops the oldest original direction from `A = Q R` with Givens
    /// rotations, keeping the remaining basis orthonormal and `R` triangular.
    fn drop_oldest<S>(
        &mut self,
        space: &mut S,
        mut h: Vec<f64>,
    ) -> Result<Vec<f64>, MixingError<S::Error>>
    where
        S: MixingSpace<Vector = V>,
    {
        let m = self.state.q.len();
        debug_assert_eq!(h.len(), m);
        debug_assert_eq!(self.state.r.len(), m * m);
        let mut r = self.state.r.clone();

        for row in 1..m {
            let a = r[(row - 1) * m + row];
            let b = r[row * m + row];
            let rho = a.hypot(b);
            let (c, s) = if rho == 0.0 {
                (1.0, 0.0)
            } else {
                (a / rho, b / rho)
            };
            r[(row - 1) * m + row] = rho;
            r[row * m + row] = 0.0;
            for col in (row + 1)..m {
                let top = r[(row - 1) * m + col];
                let bottom = r[row * m + col];
                r[(row - 1) * m + col] = c * top + s * bottom;
                r[row * m + col] = -s * top + c * bottom;
            }
            let h_top = h[row - 1];
            let h_bottom = h[row];
            h[row - 1] = c * h_top + s * h_bottom;
            h[row] = -s * h_top + c * h_bottom;

            let q_top = {
                let refs = [&self.state.q[row - 1], &self.state.q[row]];
                let mut out = space
                    .zeros_like(&self.state.q[row - 1])
                    .map_err(space_error("zeros_like"))?;
                space
                    .linear_combination(&[c, s], &refs, &mut out)
                    .map_err(space_error("linear_combination"))?;
                out
            };
            let q_bottom = {
                let refs = [&self.state.q[row - 1], &self.state.q[row]];
                let mut out = space
                    .zeros_like(&self.state.q[row])
                    .map_err(space_error("zeros_like"))?;
                space
                    .linear_combination(&[-s, c], &refs, &mut out)
                    .map_err(space_error("linear_combination"))?;
                out
            };
            self.state.q[row - 1] = q_top;
            self.state.q[row] = q_bottom;
        }

        let new_m = m - 1;
        let mut new_r = vec![0.0; new_m * new_m];
        for col in 0..new_m {
            for row in 0..=col {
                new_r[row * new_m + col] = r[row * m + col + 1];
            }
        }
        self.state.q.pop();
        self.state.dx.remove(0);
        self.state.r = new_r;
        h.pop();
        Ok(h)
    }

    /// Solves the small upper-triangular system `R alpha = h` through
    /// tenferro on the host.
    fn solve_r<E>(&self, h: &[f64]) -> Result<Vec<f64>, MixingError<E>> {
        let m = self.state.q.len();
        if m == 0 {
            return Ok(Vec::new());
        }
        debug_assert_eq!(h.len(), m);
        debug_assert_eq!(self.state.r.len(), m * m);
        for index in 0..m {
            let diagonal = self.state.r[index * m + index];
            if !diagonal.is_finite() || diagonal <= 0.0 {
                return Err(MixingError::SingularDirection { index, diagonal });
            }
        }
        let mut r_col_major = vec![0.0; m * m];
        for col in 0..m {
            for row in 0..m {
                r_col_major[col * m + row] = self.state.r[row * m + col];
            }
        }
        let r = TypedTensor::<f64>::from_vec_col_major(vec![m, m], r_col_major)
            .map_err(MixingError::LinearAlgebra)?;
        let b = TypedTensor::<f64>::from_vec_col_major(vec![m, 1], h.to_vec())
            .map_err(MixingError::LinearAlgebra)?;
        let mut engine = CpuEngine::serial();
        let options = TriangularSolveOptions::default().uplo(Uplo::Upper);
        let solution = r
            .triangular_solve_with(&b, &options, &mut engine)
            .map_err(MixingError::LinearAlgebra)?;
        let data = solution.host_data().map_err(MixingError::LinearAlgebra)?;
        Ok(data.to_vec())
    }
}

fn space_error<E>(operation: &'static str) -> impl FnOnce(E) -> MixingError<E> {
    move |source| MixingError::Space { operation, source }
}

fn check_inner_products<E>(values: &[f64], rows: usize, cols: usize) -> Result<(), MixingError<E>> {
    for (index, &value) in values.iter().enumerate() {
        if !value.is_finite() {
            return Err(MixingError::NonFiniteInnerProduct {
                row: index / cols,
                col: index % cols,
                value,
            });
        }
    }
    debug_assert_eq!(values.len(), rows * cols);
    Ok(())
}
