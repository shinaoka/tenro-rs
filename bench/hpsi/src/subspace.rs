//! Prototype subspace loop: Gram, orthonormalize, eigh, rotate (step 0.12).
//!
//! The loop works on a block `X` of `m` trial vectors and the blocks `H X` and
//! `S X`. It forms the two Gram matrices `X† (H X)` and `X† (S X)`, diagonalizes
//! the overlap Gram to orthonormalize the subspace and detect a lost rank, solves
//! the projected Hermitian problem, and rotates `X` into the Ritz vectors. All
//! linear algebra goes through `tenferro-linalg` / `tenferro` destination-taking
//! entry points; buffers are sized for `max_cols` and viewed at the current size
//! so that changing the subspace size does not reallocate.

use num_complex::Complex64;
use tenferro_cpu::CpuEngine;
use tenferro_linalg::{Eigh, EighOptions, LinalgOps};
use tenferro_tensor::{
    Dest, DotGeneralAccumulation, DotGeneralConfig, DType, TensorDot, TensorRead, TensorView,
    TensorViewMut, TensorWrite, TypedTensorView, TypedTensorViewMut,
};

use crate::error::HpsiError;

/// Configuration of the subspace prototype.
#[derive(Clone, Copy, Debug)]
pub struct SubspaceConfig {
    /// Relative threshold on the overlap Gram eigenvalues below which a column
    /// is treated as linearly dependent. Default: `1e-12` of the largest
    /// eigenvalue.
    pub rank_tol: f64,
}

impl Default for SubspaceConfig {
    fn default() -> Self {
        Self { rank_tol: 1e-12 }
    }
}

/// Outcome of one subspace step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SubspaceStep {
    /// Number of trial columns passed in.
    pub n_in: usize,
    /// Number of columns retained after the lost-rank check.
    pub n_kept: usize,
}

/// Preallocated subspace-loop buffers for a block with at most `max_cols` columns.
pub struct SubspacePlan {
    engine: CpuEngine,
    n_g: usize,
    max_cols: usize,
    rank_tol: f64,
    h_sub: Vec<Complex64>,
    s_sub: Vec<Complex64>,
    tmp: Vec<Complex64>,
    c_mat: Vec<Complex64>,
    h_orth: Vec<Complex64>,
    s_vals: Vec<f64>,
    s_vecs: Vec<Complex64>,
    h_vals: Vec<f64>,
    h_vecs: Vec<Complex64>,
    z_mat: Vec<Complex64>,
}

impl SubspacePlan {
    /// Allocate the plan for `n_g` plane waves and at most `max_cols` vectors.
    pub fn new(n_g: usize, max_cols: usize, config: SubspaceConfig) -> Result<Self, HpsiError> {
        if n_g == 0 {
            return Err(HpsiError::InvalidWavefunctionLength { expected: 1, actual: 0 });
        }
        if max_cols == 0 {
            return Err(HpsiError::SubspaceInvalidColumns {
                n_cols: 0,
                max_cols,
            });
        }
        if !config.rank_tol.is_finite() || config.rank_tol <= 0.0 {
            return Err(HpsiError::InvalidSubspaceTolerance(config.rank_tol));
        }
        let sq = max_cols * max_cols;
        Ok(Self {
            engine: CpuEngine::serial(),
            n_g,
            max_cols,
            rank_tol: config.rank_tol,
            h_sub: vec![Complex64::new(0.0, 0.0); sq],
            s_sub: vec![Complex64::new(0.0, 0.0); sq],
            tmp: vec![Complex64::new(0.0, 0.0); sq],
            c_mat: vec![Complex64::new(0.0, 0.0); sq],
            h_orth: vec![Complex64::new(0.0, 0.0); sq],
            s_vals: vec![0.0; max_cols],
            s_vecs: vec![Complex64::new(0.0, 0.0); sq],
            h_vals: vec![0.0; max_cols],
            h_vecs: vec![Complex64::new(0.0, 0.0); sq],
            z_mat: vec![Complex64::new(0.0, 0.0); sq],
        })
    }

    /// Number of plane-wave rows.
    pub const fn n_g(&self) -> usize {
        self.n_g
    }

    /// Maximum number of subspace columns.
    pub const fn max_cols(&self) -> usize {
        self.max_cols
    }

    /// Ritz values of the last step, in ascending order of the projected problem.
    pub fn ritz_values(&self, step: SubspaceStep) -> &[f64] {
        &self.h_vals[..step.n_kept]
    }

    /// Run one subspace step.
    ///
    /// `x`, `hx` and `sx` are compact column-major `[n_g, m]` blocks (length
    /// `n_g * m`). The rotated Ritz vectors are written to the first
    /// `n_g * step.n_kept` elements of `x_out` in compact column-major
    /// `[n_g, n_kept]` order.
    pub fn step(
        &mut self,
        x: &[Complex64],
        hx: &[Complex64],
        sx: &[Complex64],
        x_out: &mut [Complex64],
        m: usize,
    ) -> Result<SubspaceStep, HpsiError> {
        if m == 0 || m > self.max_cols {
            return Err(HpsiError::SubspaceInvalidColumns {
                n_cols: m,
                max_cols: self.max_cols,
            });
        }
        let expected = self.n_g * m;
        for (label, len) in [("x", x.len()), ("H x", hx.len()), ("S x", sx.len())] {
            if len != expected {
                return Err(HpsiError::WavefunctionMismatch {
                    context: label,
                    expected,
                    actual: len,
                });
            }
        }
        if x_out.len() < expected {
            return Err(HpsiError::WavefunctionMismatch {
                context: "rotated output",
                expected,
                actual: x_out.len(),
            });
        }

        let Self {
            engine,
            n_g,
            rank_tol,
            h_sub,
            s_sub,
            tmp,
            c_mat,
            h_orth,
            s_vals,
            s_vecs,
            h_vals,
            h_vecs,
            z_mat,
            ..
        } = self;
        let n_g = *n_g;
        let mm = m * m;

        // 1. Gram matrices H_sub = X† (H X), S_sub = X† (S X).
        let x_read = read_c64(&[n_g, m], &[1, n_g as isize], x)?;
        let hx_read = read_c64(&[n_g, m], &[1, n_g as isize], hx)?;
        let sx_read = read_c64(&[n_g, m], &[1, n_g as isize], sx)?;
        let gram_cfg = DotGeneralConfig {
            lhs_contracting_dims: [0].as_slice().into(),
            rhs_contracting_dims: [0].as_slice().into(),
            lhs_batch_dims: [].as_slice().into(),
            rhs_batch_dims: [].as_slice().into(),
        };
        dot_into(
            engine,
            x_read.clone(),
            hx_read,
            &gram_cfg,
            true,
            write_c64(&[m, m], &[1, m as isize], &mut h_sub[..mm])?,
        )?;
        dot_into(
            engine,
            x_read.clone(),
            sx_read,
            &gram_cfg,
            true,
            write_c64(&[m, m], &[1, m as isize], &mut s_sub[..mm])?,
        )?;

        // 2. Orthonormalize: spectral factorization of the overlap Gram. This
        // also exposes a lost rank; dependent columns are dropped.
        let s_sub_read = read_c64(&[m, m], &[1, m as isize], &s_sub[..mm])?;
        s_sub_read.eigh_into(
            &EighOptions::default(),
            engine,
            Eigh {
                values: Dest::overwrite(write_f64(&[m], &[1], &mut s_vals[..m])?),
                vectors: Dest::overwrite(write_c64(
                    &[m, m],
                    &[1, m as isize],
                    &mut s_vecs[..mm],
                )?),
            },
        )?;
        let max_eig = s_vals[..m].iter().copied().fold(f64::NEG_INFINITY, f64::max);
        if !max_eig.is_finite() {
            return Err(HpsiError::SubspaceNonFiniteEigenvalue);
        }
        let threshold = max_eig * *rank_tol;
        let mut n_kept = 0usize;
        for old_col in 0..m {
            if s_vals[old_col] <= threshold {
                continue;
            }
            // C = U_s[:, kept] diag(w_s^{-1/2}); C has shape [m, n_kept].
            let scale = 1.0 / s_vals[old_col].sqrt();
            let src = &s_vecs[old_col * m..(old_col + 1) * m];
            let dst = &mut c_mat[n_kept * m..(n_kept + 1) * m];
            for row in 0..m {
                dst[row] = src[row] * scale;
            }
            n_kept += 1;
        }
        if n_kept == 0 {
            return Err(HpsiError::SubspaceLostRank { n_cols: m });
        }
        let c_read = read_c64(&[m, n_kept], &[1, m as isize], &c_mat[..m * n_kept])?;

        // 3. Projected Hermitian problem H_orth = C† H_sub C.
        let h_sub_read = read_c64(&[m, m], &[1, m as isize], &h_sub[..mm])?;
        let left_cfg = DotGeneralConfig {
            lhs_contracting_dims: [1].as_slice().into(),
            rhs_contracting_dims: [0].as_slice().into(),
            lhs_batch_dims: [].as_slice().into(),
            rhs_batch_dims: [].as_slice().into(),
        };
        dot_into(
            engine,
            h_sub_read,
            c_read.clone(),
            &left_cfg,
            false,
            write_c64(
                &[m, n_kept],
                &[1, m as isize],
                &mut tmp[..m * n_kept],
            )?,
        )?;
        let tmp_read = read_c64(&[m, n_kept], &[1, m as isize], &tmp[..m * n_kept])?;
        dot_into(
            engine,
            c_read.clone(),
            tmp_read,
            &gram_cfg,
            true,
            write_c64(
                &[n_kept, n_kept],
                &[1, n_kept as isize],
                &mut h_orth[..n_kept * n_kept],
            )?,
        )?;

        let h_orth_read = read_c64(
            &[n_kept, n_kept],
            &[1, n_kept as isize],
            &h_orth[..n_kept * n_kept],
        )?;
        h_orth_read.eigh_into(
            &EighOptions::default(),
            engine,
            Eigh {
                values: Dest::overwrite(write_f64(&[n_kept], &[1], &mut h_vals[..n_kept])?),
                vectors: Dest::overwrite(write_c64(
                    &[n_kept, n_kept],
                    &[1, n_kept as isize],
                    &mut h_vecs[..n_kept * n_kept],
                )?),
            },
        )?;

        // 4. Rotate: Z = C W_h, X_out = X Z.
        let h_vecs_read = read_c64(
            &[n_kept, n_kept],
            &[1, n_kept as isize],
            &h_vecs[..n_kept * n_kept],
        )?;
        dot_into(
            engine,
            c_read,
            h_vecs_read,
            &left_cfg,
            false,
            write_c64(
                &[m, n_kept],
                &[1, m as isize],
                &mut z_mat[..m * n_kept],
            )?,
        )?;
        let z_read = read_c64(&[m, n_kept], &[1, m as isize], &z_mat[..m * n_kept])?;
        dot_into(
            engine,
            x_read,
            z_read,
            &left_cfg,
            false,
            write_c64(
                &[n_g, n_kept],
                &[1, n_g as isize],
                &mut x_out[..n_g * n_kept],
            )?,
        )?;

        Ok(SubspaceStep { n_in: m, n_kept })
    }
}

fn read_c64<'a>(
    shape: &[usize],
    strides: &[isize],
    data: &'a [Complex64],
) -> Result<TensorRead<'a>, HpsiError> {
    let view = TypedTensorView::<Complex64>::from_slice(shape, strides, 0, data)?;
    Ok(TensorRead::from_view(TensorView::C64(view)))
}

fn write_c64<'a>(
    shape: &[usize],
    strides: &[isize],
    data: &'a mut [Complex64],
) -> Result<TensorWrite<'a>, HpsiError> {
    let view = TypedTensorViewMut::<Complex64>::from_slice(shape, strides, 0, data)?;
    Ok(TensorWrite::from_view(TensorViewMut::C64(view)))
}

fn write_f64<'a>(
    shape: &[usize],
    strides: &[isize],
    data: &'a mut [f64],
) -> Result<TensorWrite<'a>, HpsiError> {
    let view = TypedTensorViewMut::<f64>::from_slice(shape, strides, 0, data)?;
    Ok(TensorWrite::from_view(TensorViewMut::F64(view)))
}

fn dot_into(
    engine: &mut CpuEngine,
    lhs: TensorRead<'_>,
    rhs: TensorRead<'_>,
    config: &DotGeneralConfig,
    lhs_conj: bool,
    out: TensorWrite<'_>,
) -> Result<(), HpsiError> {
    let mut accumulation = DotGeneralAccumulation::overwrite(DType::C64)?;
    accumulation.lhs_conj = lhs_conj;
    engine.dot_general_read_into_accum(lhs, rhs, config, accumulation, out)?;
    Ok(())
}
