//! Small replicated subspace algebra for the 2a Davidson loop.
//!
//! Cholesky is tried first for the S-orthonormalization of a block. It falls
//! back to an eigenvalue-based orthonormalization when Cholesky fails, when a
//! pivot is small relative to the largest one, or when the resulting
//! transformation does not make the block orthonormal to the required
//! tolerance. Near-zero overlap eigenvalues are dropped and counted; a clearly
//! negative eigenvalue is a typed error.

use tenferro_cpu::CpuEngine;
use tenferro_tensor::Complex;

use crate::eigen::error::{EigenError, Result};
use crate::eigen::scalar::{RealScalar, c_conj, c_scale, c_sub, c_zero};
use crate::eigen::types::{KsId, SubspaceBlock};

fn max_real<T: RealScalar>(a: T, b: T) -> T {
    if a < b { b } else { a }
}

fn tol_rel<T: RealScalar>(floor: f64) -> T {
    let eps = T::EPSILON;
    let hundred_eps = eps * T::from_f64(100.0);
    let floor = T::from_f64(floor);
    max_real(floor, hundred_eps)
}

fn dot_into<T: RealScalar>(
    engine: &mut CpuEngine,
    shape_a: [usize; 2],
    shape_b: [usize; 2],
    shape_out: [usize; 2],
    contract_lhs: usize,
    contract_rhs: usize,
    lhs_conj: bool,
    a: &[Complex<T>],
    b: &[Complex<T>],
    out: &mut [Complex<T>],
) -> Result<()> {
    T::linalg_dot(
        shape_a,
        shape_b,
        shape_out,
        contract_lhs,
        contract_rhs,
        lhs_conj,
        a,
        b,
        out,
        engine,
    )
    .map_err(|source| EigenError::LinearAlgebra {
        operation: "dot_general",
        source,
    })
}

/// Reusable buffers and the tenferro engine for the subspace factorizations.
pub(crate) struct SubspaceLinalg<T: RealScalar> {
    pub engine: CpuEngine,
    s_copy: Vec<Complex<T>>,
    l_buf: Vec<Complex<T>>,
    y_buf: Vec<Complex<T>>,
    ident_buf: Vec<Complex<T>>,
    c_buf: Vec<Complex<T>>,
    tmp_mat: Vec<Complex<T>>,
    check_buf: Vec<Complex<T>>,
    eig_vals: Vec<T>,
    eig_vecs: Vec<Complex<T>>,
    max_m: usize,
}

impl<T: RealScalar> SubspaceLinalg<T> {
    /// Allocate the scratch for matrices up to `max_m x max_m`.
    pub fn new(max_m: usize) -> Self {
        let mm = max_m * max_m;
        let mut data = Vec::with_capacity(mm);
        data.resize(mm, c_zero());
        Self {
            engine: CpuEngine::serial(),
            s_copy: data.clone(),
            l_buf: data.clone(),
            y_buf: data.clone(),
            ident_buf: data.clone(),
            c_buf: data.clone(),
            tmp_mat: data.clone(),
            check_buf: data.clone(),
            eig_vals: vec![T::zero(); max_m],
            eig_vecs: data,
            max_m,
        }
    }

    /// Maximum matrix size of this scratch.
    pub fn max_m(&self) -> usize {
        self.max_m
    }

    /// Whether the active `p x p` block of `s` is the identity to the
    /// orthonormalization tolerance.
    pub fn is_identity_like(&self, s: &SubspaceBlock<T>, slot: usize, p: usize) -> bool {
        if p == 0 {
            return true;
        }
        let tol = tol_rel::<T>(1e-9);
        for col in 0..p {
            for row in 0..p {
                let value = s.get(slot, row, col);
                let want = if row == col {
                    Complex::new(T::one(), T::zero())
                } else {
                    c_zero()
                };
                let diff = c_sub(value, want);
                let mag = diff.re.abs() + diff.im.abs();
                if !(mag <= tol) {
                    return false;
                }
            }
        }
        true
    }

    /// Orthonormalize the compact `p x p` Hermitian overlap matrix `s` into
    /// `c` (column-major, at least `p x p` capacity), returning the kept count.
    pub fn orthonormalize_raw(
        &mut self,
        p: usize,
        s: &[Complex<T>],
        c: &mut [Complex<T>],
        slot: KsId,
        dropped: &mut usize,
    ) -> Result<usize> {
        if p == 0 {
            return Ok(0);
        }
        debug_assert!(p <= self.max_m);
        let pp = p * p;
        let drop_tol = tol_rel::<T>(1e-12);
        let pivot_tol = drop_tol.sqrt();
        let ortho_tol = tol_rel::<T>(1e-9);
        let neg_tol = tol_rel::<T>(1e-10);

        // First attempt: Cholesky of S = L L^H, C = L^{-H}.
        if T::linalg_cholesky_lower(
            p,
            s,
            &mut self.l_buf[..pp],
            &mut self.engine,
        )
        .is_ok()
        {
            let mut pivot_min = T::from_f64(f64::INFINITY);
            let mut pivot_max = T::zero();
            let mut pivots_finite = true;
            for i in 0..p {
                let diag = self.l_buf[i + p * i].re.abs();
                if !diag.is_finite() {
                    pivots_finite = false;
                    break;
                }
                if diag < pivot_min {
                    pivot_min = diag;
                }
                if pivot_max < diag {
                    pivot_max = diag;
                }
            }
            if pivots_finite && pivot_max > T::zero() && pivot_min > pivot_tol * pivot_max {
                self.ident_buf[..pp].fill(c_zero());
                for i in 0..p {
                    self.ident_buf[i + p * i] = Complex::new(T::one(), T::zero());
                }
                let solved = T::linalg_triangular_lower_solve(
                    p,
                    p,
                    &self.l_buf[..pp],
                    &self.ident_buf[..pp],
                    &mut self.y_buf[..pp],
                    &mut self.engine,
                );
                if solved.is_ok() {
                    // C = Y^H where Y = L^{-1}.
                    for col in 0..p {
                        for row in 0..p {
                            c[row + p * col] = c_conj(self.y_buf[col + p * row]);
                        }
                    }
                    // Check C^H S C against the identity.
                    let check_ok = {
                        let SubspaceLinalg {
                            engine,
                            tmp_mat,
                            check_buf,
                            ..
                        } = self;
                        dot_into(
                            engine,
                            [p, p],
                            [p, p],
                            [p, p],
                            1,
                            0,
                            false,
                            s,
                            &c[..pp],
                            &mut tmp_mat[..pp],
                        )
                        .and_then(|()| {
                            dot_into(
                                engine,
                                [p, p],
                                [p, p],
                                [p, p],
                                0,
                                0,
                                true,
                                &c[..pp],
                                &tmp_mat[..pp],
                                &mut check_buf[..pp],
                            )
                        })
                        .is_ok()
                    };
                    if check_ok {
                        let mut err = T::zero();
                        for col in 0..p {
                            for row in 0..p {
                                let value = self.check_buf[row + p * col];
                                let want = if row == col {
                                    Complex::new(T::one(), T::zero())
                                } else {
                                    c_zero()
                                };
                                let diff = c_sub(value, want);
                                let mag = diff.re.abs() + diff.im.abs();
                                if err < mag {
                                    err = mag;
                                }
                            }
                        }
                        if err <= ortho_tol {
                            return Ok(p);
                        }
                    }
                }
            }
        }

        // Fallback: eigenvalue-based orthonormalization of the overlap.
        T::linalg_eigh(
            p,
            s,
            &mut self.eig_vals[..p],
            &mut self.eig_vecs[..pp],
            &mut self.engine,
        )
        .map_err(|source| EigenError::LinearAlgebra {
            operation: "eigh(overlap)",
            source,
        })?;
        let mut scale = T::zero();
        for &value in &self.eig_vals[..p] {
            if !value.is_finite() {
                return Err(EigenError::Backend {
                    operation: "eigh(overlap)",
                    message: "non-finite overlap eigenvalue".to_string(),
                });
            }
            let mag = value.abs();
            if scale < mag {
                scale = mag;
            }
        }
        let neg_threshold = neg_tol * scale;
        for &value in &self.eig_vals[..p] {
            if value < T::zero() - neg_threshold {
                return Err(EigenError::NegativeOverlapEigenvalue {
                    slot,
                    eigenvalue: value.to_f64(),
                    threshold: (T::zero() - neg_threshold).to_f64(),
                });
            }
        }
        let drop_threshold = drop_tol * scale;
        let mut kept = 0usize;
        c[..pp].fill(c_zero());
        for old_col in 0..p {
            let value = self.eig_vals[old_col];
            if value <= drop_threshold {
                continue;
            }
            let inv_sqrt = T::one() / value.sqrt();
            for row in 0..p {
                let u = self.eig_vecs[row + p * old_col];
                c[row + p * kept] = c_scale(u, inv_sqrt);
            }
            kept += 1;
        }
        *dropped += p - kept;
        Ok(kept)
    }

    /// Orthonormalize one slot of a block from its overlap matrix `s_proj`,
    /// writing the transformation into `c_block`. Allocation-free.
    #[allow(clippy::too_many_arguments)]
    pub fn orthonormalize_slot(
        &mut self,
        s_proj: &SubspaceBlock<T>,
        slot: usize,
        p: usize,
        ks: KsId,
        c_block: &mut SubspaceBlock<T>,
        dropped: &mut usize,
    ) -> Result<usize> {
        if p == 0 {
            c_block.n_rows[slot] = 0;
            c_block.n_cols[slot] = 0;
            return Ok(0);
        }
        let pp = p * p;
        let mut s_local = std::mem::take(&mut self.s_copy);
        for col in 0..p {
            for row in 0..p {
                s_local[row + p * col] = s_proj.get(slot, row, col);
            }
        }
        // Swap the compact buffers out to avoid aliasing `self` in
        // `orthonormalize_raw`; no allocation takes place.
        let mut c_local = std::mem::take(&mut self.c_buf);
        let result =
            self.orthonormalize_raw(p, &s_local[..pp], &mut c_local[..pp], ks, dropped);
        self.s_copy = s_local;
        self.c_buf = c_local;
        let kept = result?;
        c_block.n_rows[slot] = p;
        c_block.n_cols[slot] = kept;
        for col in 0..c_block.max_cols {
            for row in 0..c_block.max_rows {
                c_block.set(slot, row, col, c_zero());
            }
        }
        for col in 0..kept {
            for row in 0..p {
                c_block.set(slot, row, col, self.c_buf[row + p * col]);
            }
        }
        Ok(kept)
    }
}
