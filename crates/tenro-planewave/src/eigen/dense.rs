//! One-rank dense test operators and the replicated tenferro metric of 2a.
//!
//! The metric owns all dense subspace linear algebra of the 2a slice: Gram
//! matrices, rotations, norms, and the projected Hermitian solve. Subspace
//! matrices are replicated per slot. The dense operator applies a given dense
//! `H` and optional `S` matrix per slot and is the test operator of step 2a.5,
//! independent of the real plane-wave operator (2a.4).

use std::cell::RefCell;
use std::rc::Rc;

use tenferro_cpu::CpuEngine;
use tenferro_tensor::Complex;

use crate::eigen::error::{EigenError, Result};
use crate::eigen::linalg::{SubspaceLinalg, is_identity_like};
use crate::eigen::scalar::{RealScalar, c_add, c_mul, c_zero};
use crate::eigen::traits::{BlockMetric, BlockOperator};
use crate::eigen::types::{GSphere, KsId, RitzValues, SubspaceBlock, Tensor, WaveBlock};

/// The caller's engine, shared by the metric and the solver so that all dense
/// algebra of a solve runs on one thread team. Each operation borrows it only
/// while it runs.
pub type SharedEngine = Rc<RefCell<CpuEngine>>;

fn reject_real_gamma(sphere: GSphere, context: &'static str) -> Result<()> {
    // The half sphere needs the weighted real inner product, which this metric
    // does not have; the plain complex product of the stored rows would be
    // silently wrong.
    match sphere {
        GSphere::Full => Ok(()),
        GSphere::RealGamma => Err(EigenError::Unsupported {
            context,
            feature: "real wavefunctions on the half sphere (GSphere::RealGamma)",
        }),
    }
}

fn zero_slot<T: RealScalar>(block: &mut SubspaceBlock<T>, slot: usize) {
    for col in 0..block.max_cols {
        for row in 0..block.max_rows {
            block.set(slot, row, col, c_zero());
        }
    }
}

#[allow(clippy::too_many_arguments)]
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

/// A dense Hermitian operator on one or more slots.
#[derive(Clone, Debug)]
pub struct DenseOperator<T: RealScalar> {
    /// Slot identities.
    pub slots: Vec<KsId>,
    /// Valid G rows per slot.
    pub n_g: Vec<usize>,
    /// Spinor components.
    pub n_spinor: usize,
    /// Dense H matrices per slot, `[rows, rows]` column-major.
    pub h: Vec<Vec<Complex<T>>>,
    /// Optional dense S matrices per slot, `[rows, rows]` column-major.
    pub s: Option<Vec<Vec<Complex<T>>>>,
}

impl<T: RealScalar> DenseOperator<T> {
    /// Build a dense operator from per-slot matrices.
    pub fn new(
        slots: Vec<KsId>,
        n_g: Vec<usize>,
        n_spinor: usize,
        h: Vec<Vec<Complex<T>>>,
        s: Option<Vec<Vec<Complex<T>>>>,
    ) -> Result<Self> {
        if slots.len() != n_g.len() || slots.len() != h.len() {
            return Err(EigenError::DimensionMismatch {
                context: "DenseOperator slots",
                expected: slots.len(),
                actual: h.len(),
            });
        }
        for (slot, &g) in n_g.iter().enumerate() {
            let rows = g * n_spinor;
            if h[slot].len() != rows * rows {
                return Err(EigenError::DimensionMismatch {
                    context: "DenseOperator H",
                    expected: rows * rows,
                    actual: h[slot].len(),
                });
            }
        }
        if let Some(ref s) = s {
            if s.len() != slots.len() {
                return Err(EigenError::DimensionMismatch {
                    context: "DenseOperator S",
                    expected: slots.len(),
                    actual: s.len(),
                });
            }
            for (slot, &g) in n_g.iter().enumerate() {
                let rows = g * n_spinor;
                if s[slot].len() != rows * rows {
                    return Err(EigenError::DimensionMismatch {
                        context: "DenseOperator S",
                        expected: rows * rows,
                        actual: s[slot].len(),
                    });
                }
            }
        }
        Ok(Self {
            slots,
            n_g,
            n_spinor,
            h,
            s,
        })
    }

    fn slot_index(&self, slot: KsId) -> Option<usize> {
        self.slots.iter().position(|&id| id == slot)
    }

    fn apply_one(
        &self,
        op_slot: usize,
        input: &WaveBlock<T>,
        out: &mut WaveBlock<T>,
        matrix: &[Complex<T>],
        psi_slot: usize,
    ) {
        let g_max = input.n_g_max();
        let rows = self.n_g[op_slot] * input.n_spinor;
        let n_band = input.n_band[psi_slot];
        for band in 0..n_band {
            let out_col = out.column_mut(psi_slot, band);
            out_col.fill(c_zero());
            let in_col = input.column(psi_slot, band);
            for col in 0..rows {
                let coeff = in_col[(col % self.n_g[op_slot]) + g_max * (col / self.n_g[op_slot])];
                if coeff.re == T::zero() && coeff.im == T::zero() {
                    continue;
                }
                for row in 0..rows {
                    let m = matrix[row + rows * col];
                    let dst = (row % self.n_g[op_slot]) + g_max * (row / self.n_g[op_slot]);
                    out_col[dst] = c_add(out_col[dst], c_mul(m, coeff));
                }
            }
        }
    }
}

impl<T: RealScalar> BlockOperator<T> for DenseOperator<T> {
    fn apply(
        &mut self,
        psi: &WaveBlock<T>,
        h: &mut WaveBlock<T>,
        mut s: Option<&mut WaveBlock<T>>,
    ) -> Result<()> {
        reject_real_gamma(psi.sphere, "DenseOperator::apply")?;
        if s.is_none() && self.s.is_some() {
            return Err(EigenError::InvalidInput {
                context: "DenseOperator::apply",
                message: "the operator has S != 1 but no S buffer was supplied".to_string(),
            });
        }
        if psi.n_spinor != self.n_spinor {
            return Err(EigenError::DimensionMismatch {
                context: "DenseOperator::apply spinor",
                expected: self.n_spinor,
                actual: psi.n_spinor,
            });
        }
        if h.slots != psi.slots
            || h.n_g != psi.n_g
            || h.n_g_max() != psi.n_g_max()
            || h.n_spinor != psi.n_spinor
        {
            return Err(EigenError::DimensionMismatch {
                context: "DenseOperator::apply output layout",
                expected: psi.slots.len(),
                actual: h.slots.len(),
            });
        }
        h.n_band.clone_from(&psi.n_band);
        h.zero_unused_columns();
        if let Some(ref mut s_block) = s {
            if self.s.is_none() {
                return Err(EigenError::InvalidInput {
                    context: "DenseOperator::apply",
                    message: "S buffer supplied but the operator has S = 1".to_string(),
                });
            }
            if s_block.slots != psi.slots
                || s_block.n_g != psi.n_g
                || s_block.n_g_max() != psi.n_g_max()
                || s_block.n_spinor != psi.n_spinor
            {
                return Err(EigenError::DimensionMismatch {
                    context: "DenseOperator::apply S layout",
                    expected: psi.slots.len(),
                    actual: s_block.slots.len(),
                });
            }
            s_block.n_band.clone_from(&psi.n_band);
            s_block.zero_unused_columns();
        }
        for slot in 0..psi.n_slots() {
            let slot_id = psi.slots[slot];
            let op_slot = self
                .slot_index(slot_id)
                .ok_or_else(|| EigenError::InvalidInput {
                    context: "DenseOperator::apply",
                    message: "slot not present in the operator".to_string(),
                })?;
            if psi.n_g[slot] != self.n_g[op_slot] {
                return Err(EigenError::DimensionMismatch {
                    context: "DenseOperator::apply n_g",
                    expected: self.n_g[op_slot],
                    actual: psi.n_g[slot],
                });
            }
            self.apply_one(op_slot, psi, h, &self.h[op_slot], slot);
            if let Some(ref mut s_block) = s {
                let smat = &self.s.as_ref().unwrap()[op_slot];
                self.apply_one(op_slot, psi, s_block, smat, slot);
            }
        }
        Ok(())
    }

    fn diagonals(
        &self,
        slots: &[KsId],
        h: &mut Tensor<T>,
        mut s: Option<&mut Tensor<T>>,
    ) -> Result<()> {
        let n_g_max = h.shape[0];
        let n_spinor = h.shape[1];
        let n_slots = h.shape[2];
        if n_slots != slots.len() {
            return Err(EigenError::DimensionMismatch {
                context: "DenseOperator::diagonals slots",
                expected: slots.len(),
                actual: n_slots,
            });
        }
        if s.is_some() != self.s.is_some() {
            return Err(EigenError::InvalidInput {
                context: "DenseOperator::diagonals",
                message: "an S buffer must be supplied exactly when the operator has S != 1"
                    .to_string(),
            });
        }
        h.data.fill(T::zero());
        if let Some(ref mut s_tensor) = s {
            if s_tensor.shape != h.shape {
                return Err(EigenError::DimensionMismatch {
                    context: "DenseOperator::diagonals S shape",
                    expected: h.shape.iter().product(),
                    actual: s_tensor.data.len(),
                });
            }
            s_tensor.data.fill(T::zero());
        }
        for (slot_pos, slot_id) in slots.iter().enumerate() {
            let op_slot = self
                .slot_index(*slot_id)
                .ok_or_else(|| EigenError::InvalidInput {
                    context: "DenseOperator::diagonals",
                    message: "slot not present in the operator".to_string(),
                })?;
            let rows = self.n_g[op_slot] * self.n_spinor;
            if n_spinor != self.n_spinor || n_g_max < self.n_g[op_slot] {
                return Err(EigenError::DimensionMismatch {
                    context: "DenseOperator::diagonals layout",
                    expected: self.n_g[op_slot],
                    actual: n_g_max,
                });
            }
            for spinor in 0..n_spinor {
                for g in 0..self.n_g[op_slot] {
                    let r = g + self.n_g[op_slot] * spinor;
                    let idx = g + n_g_max * (spinor + n_spinor * slot_pos);
                    h.data[idx] = self.h[op_slot][r + rows * r].re;
                    if let Some(ref mut s_tensor) = s {
                        let smat = &self.s.as_ref().unwrap()[op_slot];
                        s_tensor.data[idx] = smat[r + rows * r].re;
                    }
                }
            }
        }
        Ok(())
    }
}

/// One call of a projected eigensolver, recorded for the dispatch tests.
#[cfg(test)]
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum ProjectedSolve {
    /// Standard problems of these slots in one batch.
    Standard(Vec<usize>),
    /// The generalized problem of one slot.
    Generalized(usize),
}

struct DenseMetricScratch<T: RealScalar> {
    out_buf: Vec<Complex<T>>,
    a_buf: Vec<Complex<T>>,
    norms_buf: Vec<Complex<T>>,
    batch_in: Vec<Complex<T>>,
    batch_vecs: Vec<Complex<T>>,
    batch_vals: Vec<T>,
    work1: Vec<Complex<T>>,
    work2: Vec<Complex<T>>,
    work3: Vec<Complex<T>>,
    work4: Vec<Complex<T>>,
    eig_vals: Vec<T>,
    eig_vecs: Vec<Complex<T>>,
    group: Vec<usize>,
    marked: Vec<bool>,
    standard: Vec<bool>,
    linalg: Option<SubspaceLinalg<T>>,
    #[cfg(test)]
    solves: Vec<ProjectedSolve>,
}

impl<T: RealScalar> DenseMetricScratch<T> {
    fn new() -> Self {
        Self {
            out_buf: Vec::new(),
            a_buf: Vec::new(),
            norms_buf: Vec::new(),
            batch_in: Vec::new(),
            batch_vecs: Vec::new(),
            batch_vals: Vec::new(),
            work1: Vec::new(),
            work2: Vec::new(),
            work3: Vec::new(),
            work4: Vec::new(),
            eig_vals: Vec::new(),
            eig_vecs: Vec::new(),
            group: Vec::new(),
            marked: Vec::new(),
            standard: Vec::new(),
            linalg: None,
            #[cfg(test)]
            solves: Vec::new(),
        }
    }
}

fn ensure<T: RealScalar>(buf: &mut Vec<T>, len: usize) {
    if buf.len() < len {
        buf.resize(len, T::zero());
    }
}

fn ensure_complex<T: RealScalar>(buf: &mut Vec<Complex<T>>, len: usize) {
    if buf.len() < len {
        buf.resize(len, c_zero());
    }
}

/// One-rank metric with replicated subspace matrices, backed by tenferro.
pub struct DenseMetric<T: RealScalar> {
    engine: SharedEngine,
    scratch: RefCell<DenseMetricScratch<T>>,
}

impl<T: RealScalar> DenseMetric<T> {
    /// Create a metric with empty scratch buffers on the caller's engine.
    pub fn new(engine: SharedEngine) -> Self {
        Self {
            engine,
            scratch: RefCell::new(DenseMetricScratch::new()),
        }
    }

    /// Take the eigensolver calls recorded since the last call.
    #[cfg(test)]
    pub(crate) fn take_solves(&self) -> Vec<ProjectedSolve> {
        std::mem::take(&mut self.scratch.borrow_mut().solves)
    }
}

impl<T: RealScalar> BlockMetric<T> for DenseMetric<T> {
    fn gram(&self, a: &WaveBlock<T>, b: &WaveBlock<T>, out: &mut SubspaceBlock<T>) -> Result<()> {
        reject_real_gamma(a.sphere, "DenseMetric::gram")?;
        reject_real_gamma(b.sphere, "DenseMetric::gram")?;
        if a.slots != b.slots
            || a.n_g != b.n_g
            || a.n_spinor != b.n_spinor
            || a.n_g_max() != b.n_g_max()
        {
            return Err(EigenError::DimensionMismatch {
                context: "DenseMetric::gram layout",
                expected: a.slots.len(),
                actual: b.slots.len(),
            });
        }
        if out.n_slots() != a.n_slots() {
            return Err(EigenError::DimensionMismatch {
                context: "DenseMetric::gram output slots",
                expected: a.slots.len(),
                actual: out.n_slots(),
            });
        }
        let rows = a.rows_alloc();
        let mut engine = self.engine.borrow_mut();
        let mut scratch = self.scratch.borrow_mut();
        let out_buf = &mut scratch.out_buf;
        for slot in 0..a.n_slots() {
            let p = a.n_band[slot];
            let q = b.n_band[slot];
            if out.max_rows < p || out.max_cols < q {
                return Err(EigenError::DimensionMismatch {
                    context: "DenseMetric::gram output capacity",
                    expected: p.max(q),
                    actual: out.max_rows.min(out.max_cols),
                });
            }
            out.n_rows[slot] = p;
            out.n_cols[slot] = q;
            zero_slot(out, slot);
            if p == 0 || q == 0 {
                continue;
            }
            ensure_complex(out_buf, p * q);
            let a_base = a.slot_base(slot);
            let b_base = b.slot_base(slot);
            let a_slice = &a.data[a_base..a_base + rows * p];
            let b_slice = &b.data[b_base..b_base + rows * q];
            dot_into(
                &mut engine,
                [rows, p],
                [rows, q],
                [p, q],
                0,
                0,
                true,
                a_slice,
                b_slice,
                &mut out_buf[..p * q],
            )?;
            for col in 0..q {
                for row in 0..p {
                    out.set(slot, row, col, out_buf[row + p * col]);
                }
            }
        }
        Ok(())
    }

    fn solve(
        &self,
        h: &SubspaceBlock<T>,
        s: Option<&SubspaceBlock<T>>,
        z: &mut SubspaceBlock<T>,
        e: &mut RitzValues,
    ) -> Result<()> {
        let n_slots = h.n_slots();
        if z.n_slots() != n_slots || e.n_slots() != n_slots {
            return Err(EigenError::DimensionMismatch {
                context: "DenseMetric::solve slots",
                expected: n_slots,
                actual: z.n_slots(),
            });
        }
        if let Some(s_block) = s
            && s_block.n_slots() != n_slots
        {
            return Err(EigenError::DimensionMismatch {
                context: "DenseMetric::solve overlap slots",
                expected: n_slots,
                actual: s_block.n_slots(),
            });
        }
        let mut engine = self.engine.borrow_mut();
        let mut scratch = self.scratch.borrow_mut();
        scratch.marked.resize(n_slots, false);
        scratch.marked.fill(false);
        scratch.group.clear();
        // One slot with a non-identity overlap must not take the others out of
        // the batches, so the path is chosen per slot.
        scratch.standard.resize(n_slots, true);
        scratch.standard.fill(true);
        if let Some(s_block) = s {
            for slot in 0..n_slots {
                let p = h.n_rows[slot];
                if s_block.n_rows[slot] != p || s_block.n_cols[slot] != p {
                    return Err(EigenError::DimensionMismatch {
                        context: "DenseMetric::solve overlap shape",
                        expected: p,
                        actual: s_block.n_rows[slot],
                    });
                }
                scratch.standard[slot] = is_identity_like(s_block, slot, p);
            }
        }
        for slot in 0..n_slots {
            if scratch.marked[slot] {
                continue;
            }
            let p = h.n_rows[slot];
            if p == 0 {
                scratch.marked[slot] = true;
                z.n_rows[slot] = 0;
                z.n_cols[slot] = 0;
                e.n_band[slot] = 0;
                e.dropped[slot] = 0;
                zero_slot(z, slot);
                continue;
            }
            if h.n_cols[slot] != p {
                return Err(EigenError::DimensionMismatch {
                    context: "DenseMetric::solve H shape",
                    expected: p,
                    actual: h.n_cols[slot],
                });
            }
            let q = z.n_cols[slot];
            if q > p || q > e.max_band {
                return Err(EigenError::DimensionMismatch {
                    context: "DenseMetric::solve output bands",
                    expected: p.min(e.max_band),
                    actual: q,
                });
            }
            if let Some(s_block) = s
                && !scratch.standard[slot]
            {
                // Generalized path, one slot at a time.
                #[cfg(test)]
                scratch.solves.push(ProjectedSolve::Generalized(slot));
                solve_generalized_slot(&mut engine, &mut scratch, h, s_block, slot, p, q, z, e)?;
                scratch.marked[slot] = true;
                continue;
            }
            // Standard path: batch slots of equal active dimension.
            scratch.group.clear();
            scratch.group.push(slot);
            scratch.marked[slot] = true;
            for other in (slot + 1)..n_slots {
                if !scratch.marked[other] && scratch.standard[other] && h.n_rows[other] == p {
                    scratch.group.push(other);
                    scratch.marked[other] = true;
                }
            }
            let batch = scratch.group.len();
            let group = std::mem::take(&mut scratch.group);
            #[cfg(test)]
            scratch.solves.push(ProjectedSolve::Standard(group.clone()));
            let pp = p * p;
            ensure_complex(&mut scratch.batch_in, pp * batch);
            ensure_complex(&mut scratch.batch_vecs, pp * batch);
            ensure(&mut scratch.batch_vals, p * batch);
            for (b, &idx) in group.iter().enumerate() {
                let offset = b * pp;
                for col in 0..p {
                    for row in 0..p {
                        scratch.batch_in[offset + row + p * col] = h.get(idx, row, col);
                    }
                }
            }
            {
                let DenseMetricScratch {
                    batch_in,
                    batch_vecs,
                    batch_vals,
                    ..
                } = &mut *scratch;
                T::linalg_eigh_batch(
                    p,
                    batch,
                    &batch_in[..pp * batch],
                    &mut batch_vals[..p * batch],
                    &mut batch_vecs[..pp * batch],
                    &mut engine,
                )
                .map_err(|source| EigenError::LinearAlgebra {
                    operation: "eigh_batch",
                    source,
                })?;
            }
            for (b, &idx) in group.iter().enumerate() {
                let q_s = z.n_cols[idx];
                let offset = b * pp;
                z.n_rows[idx] = p;
                z.n_cols[idx] = q_s;
                zero_slot(z, idx);
                for col in 0..q_s {
                    for row in 0..p {
                        z.set(idx, row, col, scratch.batch_vecs[offset + row + p * col]);
                    }
                }
                e.n_band[idx] = q_s;
                e.dropped[idx] = 0;
                for band in 0..q_s {
                    e.set(idx, band, scratch.batch_vals[band + p * b].to_f64());
                }
            }
            scratch.group = group;
        }
        Ok(())
    }

    fn rotate(&self, a: &WaveBlock<T>, z: &SubspaceBlock<T>, x: &mut WaveBlock<T>) -> Result<()> {
        reject_real_gamma(a.sphere, "DenseMetric::rotate")?;
        reject_real_gamma(x.sphere, "DenseMetric::rotate")?;
        if a.slots != x.slots
            || a.n_g != x.n_g
            || a.n_g_max() != x.n_g_max()
            || a.n_spinor != x.n_spinor
            || a.n_slots() != z.n_slots()
        {
            return Err(EigenError::DimensionMismatch {
                context: "DenseMetric::rotate layout",
                expected: a.slots.len(),
                actual: z.n_slots(),
            });
        }
        let rows = a.rows_alloc();
        let mut engine = self.engine.borrow_mut();
        let mut scratch = self.scratch.borrow_mut();
        for slot in 0..a.n_slots() {
            let p = a.n_band[slot];
            let q = z.n_cols[slot];
            if z.n_rows[slot] != p {
                return Err(EigenError::DimensionMismatch {
                    context: "DenseMetric::rotate Z rows",
                    expected: p,
                    actual: z.n_rows[slot],
                });
            }
            if x.max_band < q {
                return Err(EigenError::DimensionMismatch {
                    context: "DenseMetric::rotate output capacity",
                    expected: q,
                    actual: x.max_band,
                });
            }
            x.n_band[slot] = q;
            if q == 0 {
                continue;
            }
            if p == 0 {
                let rows = x.rows_alloc();
                let x_base = x.slot_base(slot);
                for v in &mut x.data[x_base..x_base + rows * q] {
                    *v = c_zero();
                }
                continue;
            }
            let pq = p * q;
            ensure_complex(&mut scratch.a_buf, pq);
            ensure_complex(&mut scratch.out_buf, rows * q);
            for col in 0..q {
                for row in 0..p {
                    scratch.a_buf[row + p * col] = z.get(slot, row, col);
                }
            }
            let a_base = a.slot_base(slot);
            let a_slice = &a.data[a_base..a_base + rows * p];
            let DenseMetricScratch { a_buf, out_buf, .. } = &mut *scratch;
            dot_into(
                &mut engine,
                [rows, p],
                [p, q],
                [rows, q],
                1,
                0,
                false,
                a_slice,
                &a_buf[..pq],
                &mut out_buf[..rows * q],
            )?;
            let x_base = x.slot_base(slot);
            x.data[x_base..x_base + rows * q].copy_from_slice(&scratch.out_buf[..rows * q]);
        }
        x.zero_unused_columns();
        Ok(())
    }

    fn norms_sq(&self, a: &WaveBlock<T>, out: &mut Tensor<T>) -> Result<()> {
        reject_real_gamma(a.sphere, "DenseMetric::norms_sq")?;
        let max_active = a.n_band.iter().copied().max().unwrap_or(0);
        if out.shape.len() != 2 || out.shape[1] < a.n_slots() || out.shape[0] < max_active {
            return Err(EigenError::DimensionMismatch {
                context: "DenseMetric::norms_sq output shape",
                expected: max_active,
                actual: out.shape.first().copied().unwrap_or(0),
            });
        }
        let rows = a.rows_alloc();
        let mut engine = self.engine.borrow_mut();
        let mut scratch = self.scratch.borrow_mut();
        for slot in 0..a.n_slots() {
            let p = a.n_band[slot];
            let n_rows = out.shape[0];
            for band in 0..n_rows {
                out.data[band + n_rows * slot] = T::zero();
            }
            if p == 0 {
                continue;
            }
            ensure_complex(&mut scratch.norms_buf, p * p);
            let a_base = a.slot_base(slot);
            let a_slice = &a.data[a_base..a_base + rows * p];
            let norms_buf = &mut scratch.norms_buf;
            dot_into(
                &mut engine,
                [rows, p],
                [rows, p],
                [p, p],
                0,
                0,
                true,
                a_slice,
                a_slice,
                &mut norms_buf[..p * p],
            )?;
            for band in 0..p {
                out.data[band + n_rows * slot] = scratch.norms_buf[band + p * band].re;
            }
        }
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn solve_generalized_slot<T: RealScalar>(
    engine: &mut CpuEngine,
    scratch: &mut DenseMetricScratch<T>,
    h: &SubspaceBlock<T>,
    s: &SubspaceBlock<T>,
    slot: usize,
    p: usize,
    q: usize,
    z: &mut SubspaceBlock<T>,
    e: &mut RitzValues,
) -> Result<()> {
    let pp = p * p;
    if scratch.linalg.as_ref().is_none_or(|l| l.max_m() < p) {
        scratch.linalg = Some(SubspaceLinalg::new(p));
    }
    ensure_complex(&mut scratch.work1, pp);
    ensure_complex(&mut scratch.work2, pp);
    ensure_complex(&mut scratch.work3, pp);
    ensure_complex(&mut scratch.work4, pp);
    ensure(&mut scratch.eig_vals, p);
    ensure_complex(&mut scratch.eig_vecs, pp);

    let mut s_local = std::mem::take(&mut scratch.work1);
    for col in 0..p {
        for row in 0..p {
            s_local[row + p * col] = s.get(slot, row, col);
        }
    }
    let mut dropped = 0usize;
    let kept = {
        let DenseMetricScratch { linalg, work2, .. } = &mut *scratch;
        let linalg = linalg.as_mut().unwrap();
        linalg.orthonormalize_raw(
            engine,
            p,
            &s_local[..pp],
            &mut work2[..pp],
            KsId { k: slot, spin: 0 },
            &mut dropped,
        )
    };
    scratch.work1 = s_local;
    let kept = kept?;
    e.dropped[slot] = dropped;
    if kept == 0 {
        z.n_rows[slot] = p;
        z.n_cols[slot] = 0;
        e.n_band[slot] = 0;
        zero_slot(z, slot);
        return Ok(());
    }
    let q_out = q.min(kept);
    // work3 = H (copied compact).
    for col in 0..p {
        for row in 0..p {
            scratch.work3[row + p * col] = h.get(slot, row, col);
        }
    }
    // work1 = H * C, shapes [p,p] * [p,kept].
    let mut h_local = std::mem::take(&mut scratch.work1);
    {
        let DenseMetricScratch { work2, work3, .. } = &mut *scratch;
        dot_into(
            engine,
            [p, p],
            [p, kept],
            [p, kept],
            1,
            0,
            false,
            &work3[..pp],
            &work2[..p * kept],
            &mut h_local[..p * kept],
        )?;
    }
    scratch.work1 = h_local;
    // work4 = C^H (H C), shapes [p,kept]^H [p,kept] -> [kept,kept].
    {
        let DenseMetricScratch {
            work1,
            work2,
            work4,
            ..
        } = &mut *scratch;
        dot_into(
            engine,
            [p, kept],
            [p, kept],
            [kept, kept],
            0,
            0,
            true,
            &work2[..p * kept],
            &work1[..p * kept],
            &mut work4[..kept * kept],
        )?;
    }
    scratch.work1[..kept * kept].copy_from_slice(&scratch.work4[..kept * kept]);
    {
        let DenseMetricScratch {
            work1,
            eig_vals,
            eig_vecs,
            ..
        } = &mut *scratch;
        T::linalg_eigh(
            kept,
            &work1[..kept * kept],
            &mut eig_vals[..kept],
            &mut eig_vecs[..kept * kept],
            engine,
        )
        .map_err(|source| EigenError::LinearAlgebra {
            operation: "eigh(projected)",
            source,
        })?;
    }
    // work1 = C * Y (p x kept * kept x q_out).
    {
        let DenseMetricScratch {
            work1,
            work2,
            eig_vecs,
            ..
        } = &mut *scratch;
        dot_into(
            engine,
            [p, kept],
            [kept, q_out],
            [p, q_out],
            1,
            0,
            false,
            &work2[..p * kept],
            &eig_vecs[..kept * q_out],
            &mut work1[..p * q_out],
        )?;
    }
    z.n_rows[slot] = p;
    z.n_cols[slot] = q_out;
    zero_slot(z, slot);
    for col in 0..q_out {
        for row in 0..p {
            z.set(slot, row, col, scratch.work1[row + p * col]);
        }
    }
    e.n_band[slot] = q_out;
    for (band, &value) in scratch.eig_vals.iter().take(q_out).enumerate() {
        e.set(slot, band, value.to_f64());
    }
    Ok(())
}
