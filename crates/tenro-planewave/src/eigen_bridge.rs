//! Adapter between the block Davidson types of [`crate::eigen`] and the
//! plane-wave layout operator of [`crate::operator`].
//!
//! The eigensolver of step 2a.5 was developed against its own compact
//! `WaveBlock`/`BlockOperator` types; the plane-wave layout of steps 2a.1–2a.4
//! uses `crate::sphere::WaveBlock` and `crate::operator::BlockOperator`. This
//! module owns the translation without allocating in the steady state: the
//! layout blocks and diagonal buffers are allocated once, and each call copies
//! only the active valid rows into the layout blocks and back. The operator's
//! `SharedEngine` handle is shared with `DenseMetric` and the solver so the
//! whole solve runs on one thread team.

use std::cell::RefCell;
use std::sync::Arc;

use tenferro_tensor::TypedTensor;

use crate::comm::ProcessGrid;
use crate::eigen::error::EigenError;
use crate::eigen::traits::BlockOperator as EigenBlockOperator;
use crate::eigen::types::{KsId as EigenKsId, Tensor as EigenTensor, WaveBlock as EigenWaveBlock};
use crate::error::PlanewaveError;
use crate::operator::BlockOperator as LayoutBlockOperator;
use crate::sphere::{BandMap, GMap, GSphere, KsId as LayoutKsId, WaveBlock as LayoutWaveBlock};

fn layout_id(id: EigenKsId) -> LayoutKsId {
    LayoutKsId {
        k: id.k,
        spin: id.spin,
    }
}

fn eigen_id(id: LayoutKsId) -> EigenKsId {
    EigenKsId {
        k: id.k,
        spin: id.spin,
    }
}

fn backend(operation: &'static str, error: PlanewaveError) -> EigenError {
    EigenError::Backend {
        operation,
        message: error.to_string(),
    }
}

/// Block operator adapter for the layout `PlaneWaveOperator`.
pub struct LayoutOperator<O: LayoutBlockOperator<f64>> {
    inner: O,
    layout_slots: Vec<LayoutKsId>,
    eigen_slots: Vec<EigenKsId>,
    n_g_max: usize,
    spinor: usize,
    max_band: usize,
    psi: LayoutWaveBlock<f64>,
    h: LayoutWaveBlock<f64>,
    s: LayoutWaveBlock<f64>,
    diag_h: RefCell<TypedTensor<f64>>,
    diag_s: RefCell<TypedTensor<f64>>,
}

impl<O: LayoutBlockOperator<f64>> LayoutOperator<O> {
    /// Wrap `inner` for the slot layout and band capacity of `template`.
    ///
    /// `grid` and `g_owner` must be the serial process grid and explicit G
    /// ownership map used by `inner`; `sphere` is `GSphere::Full` for part 2a.
    ///
    /// # Errors
    ///
    /// Returns typed layout errors if the template is not a full-sphere block
    /// with a consistent process grid or if the scratch blocks cannot be built.
    pub fn new(
        inner: O,
        template: &EigenWaveBlock<f64>,
        grid: Arc<ProcessGrid>,
        g_owner: Arc<GMap>,
        sphere: GSphere,
    ) -> Result<Self, PlanewaveError> {
        if template.sphere != crate::eigen::GSphere::Full || sphere != GSphere::Full {
            return Err(PlanewaveError::Unsupported {
                what: "eigen bridge on the half sphere at Gamma (step 2b.2)",
            });
        }
        if grid.pg() != 1 || grid.pb() != 1 {
            return Err(PlanewaveError::Unsupported {
                what: "eigen bridge with more than one rank (step 2b.7)",
            });
        }
        let mut layout_slots: Vec<LayoutKsId> =
            template.slots.iter().copied().map(layout_id).collect();
        layout_slots.sort_unstable();
        layout_slots.dedup();
        if layout_slots.len() != template.slots.len() {
            return Err(PlanewaveError::InvalidSlots);
        }
        let eigen_slots: Vec<EigenKsId> = layout_slots.iter().copied().map(eigen_id).collect();
        let n_slots = layout_slots.len();
        let n_g_max = template.n_g_max();
        let spinor = template.n_spinor;
        let max_band = template.max_band;
        let band_map = BandMap::block_cyclic(&vec![max_band; n_slots], &grid, 1, false)?;
        let make_block = || {
            LayoutWaveBlock::<f64>::zeros(
                layout_slots.clone(),
                sphere,
                spinor,
                Arc::clone(&grid),
                Arc::clone(&g_owner),
                band_map.clone(),
            )
        };
        let psi = make_block()?;
        let h = make_block()?;
        let s = make_block()?;
        let expected_shape = [n_g_max, spinor, max_band, n_slots];
        if psi.data().shape() != expected_shape {
            return Err(PlanewaveError::ShapeMismatch {
                what: "eigen bridge layout block shape",
                expected: n_g_max * spinor * max_band * n_slots,
                actual: psi.data().shape().iter().product(),
            });
        }
        let diag_len = n_g_max * spinor * n_slots;
        let diag_h =
            TypedTensor::from_vec_col_major([n_g_max, spinor, n_slots], vec![0.0f64; diag_len])
                .map_err(PlanewaveError::Tensor)?;
        let diag_s =
            TypedTensor::from_vec_col_major([n_g_max, spinor, n_slots], vec![0.0f64; diag_len])
                .map_err(PlanewaveError::Tensor)?;
        Ok(Self {
            inner,
            layout_slots,
            eigen_slots,
            n_g_max,
            spinor,
            max_band,
            psi,
            h,
            s,
            diag_h: RefCell::new(diag_h),
            diag_s: RefCell::new(diag_s),
        })
    }

    /// Mutable access to the wrapped layout operator (for example to replace
    /// the effective potential between SCF steps).
    pub fn inner_mut(&mut self) -> &mut O {
        &mut self.inner
    }

    /// Immutable access to the wrapped layout operator.
    pub fn inner(&self) -> &O {
        &self.inner
    }

    fn layout_index(&self, id: EigenKsId) -> Option<usize> {
        let target = layout_id(id);
        self.layout_slots.iter().position(|&slot| slot == target)
    }

    fn set_widths(&mut self, block: &EigenWaveBlock<f64>) -> Result<(), PlanewaveError> {
        for li in 0..self.layout_slots.len() {
            let width = block
                .slots
                .iter()
                .position(|&id| layout_id(id) == self.layout_slots[li])
                .map_or(0, |ei| block.n_band[ei]);
            self.psi.set_local_width(li, width)?;
            self.h.set_local_width(li, width)?;
            self.s.set_local_width(li, width)?;
        }
        Ok(())
    }

    fn copy_in(&mut self, src: &EigenWaveBlock<f64>) -> Result<(), PlanewaveError> {
        self.set_widths(src)?;
        let g_max = self.n_g_max;
        let spinor = self.spinor;
        let band_cap = self.max_band;
        let n_slots = self.layout_slots.len();
        let rows_alloc = g_max * spinor;
        let src_g_max = src.n_g_max();
        let src_rows = src_g_max * spinor;
        for (ei, &id) in src.slots.iter().enumerate() {
            let Some(li) = self.layout_index(id) else {
                return Err(PlanewaveError::MissingKsId { id: layout_id(id) });
            };
            let width = src.n_band[ei];
            let n_g = src.n_g[ei];
            for band in 0..width {
                let dst_start = li * rows_alloc * band_cap + band * rows_alloc;
                let dst = &mut self.psi.data_mut()[dst_start..dst_start + rows_alloc];
                dst.fill(tenferro_tensor::Complex64::new(0.0, 0.0));
                let src_col = src.column(ei, band);
                for sa in 0..spinor {
                    for row in 0..n_g {
                        dst[row + g_max * sa] = src_col[row + src_g_max * sa];
                    }
                }
            }
            let _ = (n_slots, src_rows);
        }
        Ok(())
    }

    fn copy_out(
        src: &LayoutWaveBlock<f64>,
        dst: &mut EigenWaveBlock<f64>,
        n_g_max: usize,
        spinor: usize,
        max_band: usize,
        layout_slots: &[LayoutKsId],
    ) -> Result<(), PlanewaveError> {
        let rows_alloc = n_g_max * spinor;
        let band_cap = max_band;
        let g_max = n_g_max;
        let n_slots = dst.slots.len();
        for ei in 0..n_slots {
            let target = layout_id(dst.slots[ei]);
            let Some(li) = layout_slots.iter().position(|&slot| slot == target) else {
                return Err(PlanewaveError::MissingKsId { id: target });
            };
            let width = dst.n_band[ei];
            let n_g = dst.n_g[ei];
            for band in 0..width {
                let src_start = li * rows_alloc * band_cap + band * rows_alloc;
                let src_col = &src.data_slice()[src_start..src_start + rows_alloc];
                let dst_col = dst.column_mut(ei, band);
                dst_col.fill(tenferro_tensor::Complex64::new(0.0, 0.0));
                for sa in 0..spinor {
                    for row in 0..n_g {
                        dst_col[row + g_max * sa] = src_col[row + g_max * sa];
                    }
                }
            }
        }
        Ok(())
    }
}

impl<O: LayoutBlockOperator<f64>> EigenBlockOperator<f64> for LayoutOperator<O> {
    fn apply(
        &mut self,
        psi: &EigenWaveBlock<f64>,
        h: &mut EigenWaveBlock<f64>,
        mut s: Option<&mut EigenWaveBlock<f64>>,
    ) -> Result<(), EigenError> {
        let expected_shape = [
            self.n_g_max,
            self.spinor,
            self.max_band,
            self.layout_slots.len(),
        ];
        if psi.n_g_max() != self.n_g_max
            || psi.n_spinor != self.spinor
            || psi.max_band != self.max_band
            || self.psi.data().shape() != expected_shape
        {
            return Err(EigenError::DimensionMismatch {
                context: "LayoutOperator::apply layout",
                expected: self.n_g_max,
                actual: psi.n_g_max(),
            });
        }
        if h.n_band.len() != psi.n_band.len() {
            return Err(EigenError::DimensionMismatch {
                context: "LayoutOperator::apply H bands",
                expected: psi.n_band.len(),
                actual: h.n_band.len(),
            });
        }
        h.n_band.copy_from_slice(&psi.n_band);
        h.zero_unused_columns();
        self.copy_in(psi).map_err(|e| backend("apply", e))?;
        if let Some(s_block) = s.as_deref_mut() {
            if s_block.n_band.len() != psi.n_band.len() {
                return Err(EigenError::DimensionMismatch {
                    context: "LayoutOperator::apply S bands",
                    expected: psi.n_band.len(),
                    actual: s_block.n_band.len(),
                });
            }
            s_block.n_band.copy_from_slice(&psi.n_band);
            s_block.zero_unused_columns();
        }
        let result = if s.is_some() {
            self.inner.apply(&self.psi, &mut self.h, Some(&mut self.s))
        } else {
            self.inner.apply(&self.psi, &mut self.h, None)
        };
        result.map_err(|e| backend("apply", e))?;
        Self::copy_out(
            &self.h,
            h,
            self.n_g_max,
            self.spinor,
            self.max_band,
            &self.layout_slots,
        )
        .map_err(|e| backend("apply", e))?;
        if let Some(s_block) = s {
            Self::copy_out(
                &self.s,
                s_block,
                self.n_g_max,
                self.spinor,
                self.max_band,
                &self.layout_slots,
            )
            .map_err(|e| backend("apply", e))?;
        }
        Ok(())
    }

    fn diagonals(
        &self,
        slots: &[EigenKsId],
        h: &mut EigenTensor<f64>,
        s: Option<&mut EigenTensor<f64>>,
    ) -> Result<(), EigenError> {
        if slots.len() != self.layout_slots.len()
            || slots.iter().zip(&self.eigen_slots).any(|(&a, &b)| a != b)
        {
            return Err(EigenError::InvalidInput {
                context: "LayoutOperator::diagonals",
                message: "requested slots do not match the operator slots".to_string(),
            });
        }
        let expected_shape = [self.n_g_max, self.spinor, self.layout_slots.len()];
        if h.shape != expected_shape {
            return Err(EigenError::DimensionMismatch {
                context: "LayoutOperator::diagonals H shape",
                expected: expected_shape.iter().product(),
                actual: h.shape.iter().product(),
            });
        }
        let diag_h = &mut *self.diag_h.borrow_mut();
        let mut diag_s = self.diag_s.borrow_mut();
        let s_scratch = if s.is_some() {
            Some(&mut *diag_s)
        } else {
            None
        };
        self.inner
            .diagonals(&self.layout_slots, diag_h, s_scratch)
            .map_err(|e| backend("diagonals", e))?;
        let h_data = diag_h.as_slice().map_err(EigenError::from)?;
        h.data.copy_from_slice(h_data);
        if let Some(s_tensor) = s {
            if s_tensor.shape != expected_shape {
                return Err(EigenError::DimensionMismatch {
                    context: "LayoutOperator::diagonals S shape",
                    expected: expected_shape.iter().product(),
                    actual: s_tensor.shape.iter().product(),
                });
            }
            let s_data = diag_s.as_slice().map_err(EigenError::from)?;
            s_tensor.data.copy_from_slice(s_data);
        }
        Ok(())
    }
}
