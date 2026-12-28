//! Stabilized Anderson mixing over a caller-provided vector space.
//!
//! Ported from SIRIUS `src/mixer/anderson_stable_mixer.hpp` and
//! `src/mixer/mixer.hpp` at commit 035af6f177f761aa2eb9fdb94b30921f9c0a6b2e.
//! Copyright (c), ETH Zurich. All rights reserved.
//! SPDX-License-Identifier: BSD-3-Clause
//!
//! Reference paper: Fang, Haw-ren, and Yousef Saad, "Two classes of
//! multisecant methods for nonlinear acceleration", Numerical Linear Algebra
//! with Applications 16.3 (2009): 197-221.
//!
//! The mixer solves only the small least-squares problem. The vectors and
//! their history stay in the caller's storage (host, ranks or device) behind
//! [`MixingSpace`]. The least-squares problem is solved in the metric of that
//! space from a batch of inner products, with a two-pass Gram-Schmidt QR that
//! drops nearly dependent directions and a triangular solve through tenferro.
//! Once there is history, a step needs two dependent batches of inner products:
//! one for `Q^T dg_new` and `dg_new`, and one for the second Gram-Schmidt pass
//! over the new direction. A mixing step minimizes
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
//!
//! The Gram-Schmidt orthogonalization and the Givens downdate of `R` are
//! hand-written because the basis vectors are opaque caller-owned values that
//! can only be combined through [`MixingSpace::linear_combination`]; tenferro
//! handles the dense host triangular solve.

use std::error::Error;
use std::fmt;

use tenferro_cpu::CpuEngine;
use tenferro_linalg::{LinalgOps, TriangularSolveOptions, Uplo};
use tenferro_tensor::TypedTensor;

/// Relative residual norm below which a new residual difference is treated
/// as linearly dependent on the stored directions and dropped.
///
/// The test is `||w2|| <= 1e-10 * ||dg_new||`. The value sits above the
/// roundoff left by the two-pass Gram-Schmidt (about `eps` times the condition
/// of the stored basis, which for a long SCF history can reach `1e-12`), and
/// below the size of a genuine new residual direction. Directions much shorter
/// than this only carry roundoff: normalizing them amplifies noise into `q` and
/// `R` and makes the mixing coefficient pure noise.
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
    ///
    /// # Errors
    ///
    /// Returns the implementation's error if the reduction fails.
    fn inner_products(
        &mut self,
        a: &[&Self::Vector],
        b: &[&Self::Vector],
        out: &mut [f64],
    ) -> Result<(), Self::Error>;

    /// Writes `out = sum_i coefficients[i] * vectors[i]`.
    ///
    /// # Errors
    ///
    /// Returns the implementation's error if the combination fails.
    fn linear_combination(
        &mut self,
        coefficients: &[f64],
        vectors: &[&Self::Vector],
        out: &mut Self::Vector,
    ) -> Result<(), Self::Error>;

    /// Applies the preconditioner to `input` and writes the result to `output`.
    ///
    /// # Errors
    ///
    /// Returns the implementation's error if the preconditioner fails.
    fn precondition(
        &mut self,
        input: &Self::Vector,
        output: &mut Self::Vector,
    ) -> Result<(), Self::Error>;

    /// Allocates a zero vector with the same layout as `like`.
    ///
    /// # Errors
    ///
    /// Returns the implementation's error if the allocation fails.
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
/// state is bitwise identical to continuing from the original. Its fields are
/// public so a caller can serialize them to disk and rebuild the state later.
#[derive(Clone, Debug)]
pub struct MixerState<V> {
    /// Maximum number of residual-difference directions kept.
    pub max_history: usize,
    /// Damping factor `beta`.
    pub beta: f64,
    /// Orthonormal basis of the stored preconditioned residual differences.
    pub q: Vec<V>,
    /// Upper-triangular `R` in row-major order, `q.len() x q.len()`.
    pub r: Vec<f64>,
    /// Raw iterate differences matching the original residual-difference columns.
    pub dx: Vec<V>,
    /// Input of the previous mixing step, if any.
    pub previous_input: Option<V>,
    /// Preconditioned residual of the previous mixing step, if any.
    pub previous_residual: Option<V>,
    /// Total number of directions dropped as dependent.
    pub dropped_directions: usize,
}

/// Stabilized Anderson mixer with a bounded history.
///
/// `max_history` is the maximum number of residual-difference directions kept.
///
/// # Examples
///
/// ```
/// use std::convert::Infallible;
/// use tenro_scf_tools::{Anderson, MixingSpace};
///
/// struct IdentitySpace;
///
/// impl MixingSpace for IdentitySpace {
///     type Vector = Vec<f64>;
///     type Error = Infallible;
///
///     fn inner_products(
///         &mut self,
///         a: &[&Vec<f64>],
///         b: &[&Vec<f64>],
///         out: &mut [f64],
///     ) -> Result<(), Infallible> {
///         for (i, ai) in a.iter().enumerate() {
///             for (j, bj) in b.iter().enumerate() {
///                 out[i * b.len() + j] = ai.iter().zip(bj.iter()).map(|(x, y)| x * y).sum();
///             }
///         }
///         Ok(())
///     }
///
///     fn linear_combination(
///         &mut self,
///         coefficients: &[f64],
///         vectors: &[&Vec<f64>],
///         out: &mut Vec<f64>,
///     ) -> Result<(), Infallible> {
///         out.fill(0.0);
///         for (coefficient, vector) in coefficients.iter().zip(vectors) {
///             for (slot, value) in out.iter_mut().zip(vector.iter()) {
///                 *slot += coefficient * value;
///             }
///         }
///         Ok(())
///     }
///
///     fn precondition(
///         &mut self,
///         input: &Vec<f64>,
///         output: &mut Vec<f64>,
///     ) -> Result<(), Infallible> {
///         output.copy_from_slice(input);
///         Ok(())
///     }
///
///     fn zeros_like(&mut self, like: &Vec<f64>) -> Result<Vec<f64>, Infallible> {
///         Ok(vec![0.0; like.len()])
///     }
/// }
///
/// let mut space = IdentitySpace;
/// let mut mixer = Anderson::new(4, 0.5).unwrap();
/// let input = vec![1.0, 2.0];
/// let output = vec![1.2, 2.4];
/// let mut mixed = vec![0.0; 2];
/// let report = mixer.mix(&mut space, &input, &output, &mut mixed).unwrap();
/// assert_eq!(report.history_len, 0);
/// ```
#[derive(Debug)]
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

/// History change proposed by one step, committed only after the whole step
/// has succeeded so a failed `mix` leaves the mixer unchanged.
enum Proposal<V> {
    /// The new direction was dropped (or there was no history yet).
    Unchanged { h: Vec<f64>, dropped_new: bool },
    /// A new direction was appended without dropping the oldest.
    Appended {
        q_new: V,
        dx_new: V,
        r_new: Vec<f64>,
        h: Vec<f64>,
    },
    /// A new direction was appended and the oldest was rotated out.
    Rotated {
        history: OwnedHistory<V>,
        h: Vec<f64>,
    },
}

struct OwnedHistory<V> {
    q: Vec<V>,
    dx: Vec<V>,
    r: Vec<f64>,
}

struct DroppedHistory<V> {
    history: OwnedHistory<V>,
    h: Vec<f64>,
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
    /// A failed step leaves the mixer unchanged, so retrying the same step is
    /// safe.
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

        let proposal = if let (Some(previous_input), Some(previous_residual)) = (
            self.state.previous_input.as_ref(),
            self.state.previous_residual.as_ref(),
        ) {
            let mut dx_new = space.zeros_like(input).map_err(space_error("zeros_like"))?;
            space
                .linear_combination(&[1.0, -1.0], &[input, previous_input], &mut dx_new)
                .map_err(space_error("linear_combination"))?;
            let mut dg_new = space.zeros_like(input).map_err(space_error("zeros_like"))?;
            space
                .linear_combination(&[1.0, -1.0], &[&g, previous_residual], &mut dg_new)
                .map_err(space_error("linear_combination"))?;
            self.propose_direction(space, &dg_new, dx_new, &g)?
        } else {
            Proposal::Unchanged {
                h: Vec::new(),
                dropped_new: false,
            }
        };

        let mut q_vectors: Vec<&V> = Vec::new();
        let mut dx_vectors: Vec<&V> = Vec::new();
        let (m, r_slice, h_slice): (usize, &[f64], &[f64]) = match &proposal {
            Proposal::Unchanged { h, .. } => {
                q_vectors.extend(self.state.q.iter());
                dx_vectors.extend(self.state.dx.iter());
                (self.state.q.len(), &self.state.r, &h[..])
            }
            Proposal::Appended {
                q_new,
                dx_new,
                r_new,
                h,
            } => {
                q_vectors.extend(self.state.q.iter());
                q_vectors.push(q_new);
                dx_vectors.extend(self.state.dx.iter());
                dx_vectors.push(dx_new);
                (q_vectors.len(), &r_new[..], &h[..])
            }
            Proposal::Rotated { history, h } => {
                q_vectors.extend(history.q.iter());
                dx_vectors.extend(history.dx.iter());
                (history.q.len(), &history.r[..], &h[..])
            }
        };
        let alpha = solve_r::<S::Error>(r_slice, m, h_slice)?;
        debug_assert_eq!(h_slice.len(), m);
        debug_assert_eq!(alpha.len(), m);
        debug_assert_eq!(dx_vectors.len(), m);

        // mixed = input + beta*g - beta * sum h_i q_i - sum alpha_i dx_i.
        let mut coefficients = Vec::with_capacity(2 + 2 * m);
        let mut vectors: Vec<&V> = Vec::with_capacity(2 + 2 * m);
        coefficients.push(1.0);
        vectors.push(input);
        coefficients.push(self.state.beta);
        vectors.push(&g);
        for (i, q_i) in q_vectors.iter().enumerate() {
            coefficients.push(-self.state.beta * h_slice[i]);
            vectors.push(q_i);
        }
        for (i, dx_i) in dx_vectors.iter().enumerate() {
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
        drop(vectors);
        drop(q_vectors);
        drop(dx_vectors);

        let (history_len, new_direction_dropped) = match proposal {
            Proposal::Unchanged { dropped_new, .. } => {
                if dropped_new {
                    self.state.dropped_directions += 1;
                }
                (self.state.q.len(), dropped_new)
            }
            Proposal::Appended {
                q_new,
                dx_new,
                r_new,
                ..
            } => {
                self.state.q.push(q_new);
                self.state.dx.push(dx_new);
                self.state.r = r_new;
                (self.state.q.len(), false)
            }
            Proposal::Rotated { history, .. } => {
                self.state.q = history.q;
                self.state.dx = history.dx;
                self.state.r = history.r;
                (self.state.q.len(), false)
            }
        };

        self.state.previous_input = Some(input.clone());
        self.state.previous_residual = Some(g);

        Ok(MixReport {
            history_len,
            new_direction_dropped,
        })
    }

    /// Builds the proposed history change for one residual difference, without
    /// mutating the mixer. Returns `h = Q^T g` for the resulting basis.
    fn propose_direction<S>(
        &self,
        space: &mut S,
        dg_new: &V,
        dx_new: V,
        g: &V,
    ) -> Result<Proposal<V>, MixingError<S::Error>>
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

        if original_norm_sq <= 0.0 {
            return Ok(Proposal::Unchanged {
                h: h_old,
                dropped_new: true,
            });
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

        // Batch B: Q^T w1, <w1, g> and ||w1||^2 for the second pass and for
        // the newest coefficient h_new = (<w1, g> - c2 . h_old) / ||w2||.
        let mut a2: Vec<&V> = self.state.q.iter().collect();
        a2.push(&w1);
        let b2 = [&w1, g];
        let mut products2 = vec![0.0; (k + 1) * 2];
        space
            .inner_products(&a2, &b2, &mut products2)
            .map_err(space_error("inner_products"))?;
        check_inner_products(&products2, k + 1, 2)?;
        let c2: Vec<f64> = (0..k).map(|i| products2[2 * i]).collect();
        let norm_sq_w1 = products2[2 * k];
        let w1_dot_g = products2[2 * k + 1];
        let c2_sq: f64 = c2.iter().map(|value| value * value).sum();
        let norm_sq = (norm_sq_w1 - c2_sq).max(0.0);

        let threshold_sq = DROP_REL_TOL * DROP_REL_TOL * original_norm_sq;
        if !norm_sq.is_finite() || norm_sq <= threshold_sq {
            return Ok(Proposal::Unchanged {
                h: h_old,
                dropped_new: true,
            });
        }

        // Second Gram-Schmidt pass: w2 = w1 - sum c2_i q_i. Updating w1 in
        // place (through a fresh output) keeps the small correction from being
        // lost in the larger first-pass coefficients.
        let total: Vec<f64> = (0..k).map(|i| c[i] + c2[i]).collect();
        let mut coefficients2 = Vec::with_capacity(k + 1);
        let mut vectors2: Vec<&V> = Vec::with_capacity(k + 1);
        coefficients2.push(1.0);
        vectors2.push(&w1);
        for (i, q_i) in self.state.q.iter().enumerate() {
            coefficients2.push(-c2[i]);
            vectors2.push(q_i);
        }
        let mut w2 = space.zeros_like(&w1).map_err(space_error("zeros_like"))?;
        space
            .linear_combination(&coefficients2, &vectors2, &mut w2)
            .map_err(space_error("linear_combination"))?;
        w1 = w2;

        let norm = norm_sq.sqrt();
        if !norm.is_finite() || norm <= 0.0 {
            return Ok(Proposal::Unchanged {
                h: h_old,
                dropped_new: true,
            });
        }
        let mut q_new = space.zeros_like(&w1).map_err(space_error("zeros_like"))?;
        space
            .linear_combination(&[1.0 / norm], &[&w1], &mut q_new)
            .map_err(space_error("linear_combination"))?;

        let c2_dot_h_old = c2
            .iter()
            .zip(h_old.iter())
            .map(|(coefficient, h_i)| coefficient * h_i)
            .sum::<f64>();
        let h_new = (w1_dot_g - c2_dot_h_old) / norm;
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

        let mut h = h_old;
        h.push(h_new);

        if new_m > self.state.max_history {
            let mut q = self.state.q.clone();
            q.push(q_new);
            let mut dx = self.state.dx.clone();
            dx.push(dx_new);
            let dropped = drop_oldest(space, q, dx, new_r, h)?;
            Ok(Proposal::Rotated {
                history: dropped.history,
                h: dropped.h,
            })
        } else {
            Ok(Proposal::Appended {
                q_new,
                dx_new,
                r_new: new_r,
                h,
            })
        }
    }
}

/// Drops the oldest original direction from `A = Q R` with Givens rotations,
/// keeping the remaining basis orthonormal and `R` triangular.
///
/// The rotations are hand-written because the `Q` vectors are caller-owned
/// values that can only be combined through [`MixingSpace::linear_combination`];
/// `R` is a small host matrix. The inputs are local copies, so an error leaves
/// the mixer's stored history untouched.
fn drop_oldest<S, V>(
    space: &mut S,
    mut q: Vec<V>,
    mut dx: Vec<V>,
    mut r: Vec<f64>,
    mut h: Vec<f64>,
) -> Result<DroppedHistory<V>, MixingError<S::Error>>
where
    S: MixingSpace<Vector = V>,
{
    let m = q.len();
    debug_assert_eq!(h.len(), m);
    debug_assert_eq!(r.len(), m * m);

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

        let (q_top, q_bottom) = {
            let refs = [&q[row - 1], &q[row]];
            let mut top = space
                .zeros_like(&q[row - 1])
                .map_err(space_error("zeros_like"))?;
            space
                .linear_combination(&[c, s], &refs, &mut top)
                .map_err(space_error("linear_combination"))?;
            let mut bottom = space
                .zeros_like(&q[row])
                .map_err(space_error("zeros_like"))?;
            space
                .linear_combination(&[-s, c], &refs, &mut bottom)
                .map_err(space_error("linear_combination"))?;
            (top, bottom)
        };
        q[row - 1] = q_top;
        q[row] = q_bottom;
    }

    let new_m = m - 1;
    let mut new_r = vec![0.0; new_m * new_m];
    for col in 0..new_m {
        for row in 0..=col {
            new_r[row * new_m + col] = r[row * m + col + 1];
        }
    }
    q.pop();
    dx.remove(0);
    h.pop();
    Ok(DroppedHistory {
        history: OwnedHistory { q, dx, r: new_r },
        h,
    })
}

/// Solves the small upper-triangular system `R alpha = h` through tenferro on
/// the host.
fn solve_r<E>(r: &[f64], m: usize, h: &[f64]) -> Result<Vec<f64>, MixingError<E>> {
    if m == 0 {
        return Ok(Vec::new());
    }
    debug_assert_eq!(h.len(), m);
    debug_assert_eq!(r.len(), m * m);
    for index in 0..m {
        let diagonal = r[index * m + index];
        if !diagonal.is_finite() || diagonal <= 0.0 {
            return Err(MixingError::SingularDirection { index, diagonal });
        }
    }
    let mut r_col_major = vec![0.0; m * m];
    for col in 0..m {
        for row in 0..m {
            r_col_major[col * m + row] = r[row * m + col];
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
