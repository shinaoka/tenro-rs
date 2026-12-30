//! Wavefunction and dense-grid FFTs (one-rank paths of part 2a).

use std::sync::{Arc, Mutex};

use tenferro_cpu::CpuEngine;
use tenferro_fft::{FftExecutor, FftNorm, FftnOptions};
use tenferro_tensor::{
    Complex, Complex64, TensorViewMut, TensorWrite, TypedTensor, TypedTensorViewMut,
};

use crate::comm::ProcessGrid;
use crate::error::PlanewaveError;
use crate::scalar::{WaveScalar, cadd, cnorm_sq, cscale};
use crate::sphere::{FftBox, GMap, GSphere, KsId, Sphere, SphereBoxMap, WaveBlock};

/// Dense-grid rank layout; serial in part 2a, independent of `ProcessGrid`.
#[derive(Clone, Debug)]
pub struct DenseLayout {
    size: usize,
    rank: usize,
}

impl DenseLayout {
    /// Serial layout (one dense-grid rank).
    pub fn serial() -> Arc<Self> {
        Arc::new(Self { size: 1, rank: 0 })
    }

    /// Number of dense-grid ranks.
    pub fn size(&self) -> usize {
        self.size
    }

    /// Rank in the dense-grid layout.
    pub fn rank(&self) -> usize {
        self.rank
    }
}

#[derive(Clone, Copy, Debug)]
struct BatchDesc {
    slot: usize,
    local_start: usize,
    count: usize,
}

struct WorkerSlot<T: WaveScalar> {
    box_buf: Vec<Complex<T>>,
    density_buf: Vec<T>,
    executor: FftExecutor,
    engine: CpuEngine,
    err: Option<PlanewaveError>,
}

impl<T: WaveScalar> WorkerSlot<T> {
    fn new() -> Self {
        Self {
            box_buf: Vec::new(),
            density_buf: Vec::new(),
            executor: FftExecutor::default(),
            engine: CpuEngine::serial(),
            err: None,
        }
    }
}

/// One-rank variant (a) wavefunction FFT: whole FFTs of distributed bands, one
/// thread team over bands, `batch_size` bands per batch/thread.
pub struct WavefunctionFft<T: WaveScalar> {
    coarse: FftBox,
    grid: Arc<ProcessGrid>,
    slots: Vec<KsId>,
    g_map: Arc<GMap>,
    maps: Vec<Arc<SphereBoxMap>>,
    batch_size: usize,
    opts: FftnOptions,
    workers: Vec<WorkerSlot<T>>,
    batches: Vec<BatchDesc>,
    shares: Vec<usize>,
}

impl<T: WaveScalar> WavefunctionFft<T> {
    /// Build a plan. Returns a typed unsupported error for `P_G > 1` until 2b.7.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        coarse: FftBox,
        grid: Arc<ProcessGrid>,
        slots: Vec<KsId>,
        g_map: Arc<GMap>,
        maps: Vec<(KsId, Arc<SphereBoxMap>)>,
        batch_size: usize,
    ) -> Result<Self, PlanewaveError> {
        if batch_size == 0 {
            return Err(PlanewaveError::InvalidBlockSize { block_size: 0 });
        }
        if grid.pg() > 1 {
            return Err(PlanewaveError::Unsupported {
                what: "WavefunctionFft with P_G > 1 (step 2b.7)",
            });
        }
        if slots.windows(2).any(|pair| pair[0] >= pair[1]) {
            return Err(PlanewaveError::InvalidSlots);
        }
        if g_map.n_slots() != slots.len() {
            return Err(PlanewaveError::ShapeMismatch {
                what: "GMap slots",
                expected: slots.len(),
                actual: g_map.n_slots(),
            });
        }
        if g_map.pg() != grid.pg() || g_map.rank_g() != grid.rank_g() {
            return Err(PlanewaveError::IncompatibleBlocks { what: "GMap grid" });
        }
        let mut slot_maps = Vec::with_capacity(slots.len());
        for slot in &slots {
            let map = maps
                .iter()
                .find(|(id, _)| id == slot)
                .map(|(_, map)| Arc::clone(map))
                .ok_or(PlanewaveError::InvalidData {
                    what: "missing SphereBoxMap for a slot",
                })?;
            if map.box_().dims() != coarse.dims() {
                return Err(PlanewaveError::ShapeMismatch {
                    what: "SphereBoxMap box",
                    expected: coarse.len(),
                    actual: map.box_().len(),
                });
            }
            let slot_index = slots
                .iter()
                .position(|id| id == slot)
                .expect("slot came from slots");
            if map.sphere().len() != g_map.owner_slot(slot_index).len() {
                return Err(PlanewaveError::ShapeMismatch {
                    what: "SphereBoxMap sphere",
                    expected: g_map.owner_slot(slot_index).len(),
                    actual: map.sphere().len(),
                });
            }
            slot_maps.push(map);
        }
        let opts = FftnOptions::default()
            .axes(vec![0, 1, 2])
            .norm(FftNorm::Forward);
        Ok(Self {
            coarse,
            grid,
            slots,
            g_map,
            maps: slot_maps,
            batch_size,
            opts,
            workers: Vec::new(),
            batches: Vec::new(),
            shares: Vec::new(),
        })
    }

    /// Coarse box.
    pub fn box_(&self) -> FftBox {
        self.coarse
    }

    /// Process grid.
    pub fn grid(&self) -> &Arc<ProcessGrid> {
        &self.grid
    }

    /// Slots.
    pub fn slots(&self) -> &[KsId] {
        &self.slots
    }

    /// Batch size (bands per batch/thread).
    pub fn batch_size(&self) -> usize {
        self.batch_size
    }

    fn ensure_workers(&mut self, needed: usize) {
        while self.workers.len() < needed {
            self.workers.push(WorkerSlot::new());
        }
    }

    fn validate_block(&self, block: &WaveBlock<T>) -> Result<(), PlanewaveError> {
        if block.sphere() == GSphere::RealGamma {
            return Err(PlanewaveError::Unsupported {
                what: "RealGamma wavefunction transform (step 2b.2)",
            });
        }
        if block.slots() != self.slots.as_slice() {
            return Err(PlanewaveError::IncompatibleBlocks { what: "slots" });
        }
        if block.grid().pg() != self.grid.pg()
            || block.grid().pb() != self.grid.pb()
            || block.grid().rank_g() != self.grid.rank_g()
            || block.grid().rank_b() != self.grid.rank_b()
        {
            return Err(PlanewaveError::IncompatibleBlocks {
                what: "process grid",
            });
        }
        if block.g_owner().local() != self.g_map.local()
            || block.g_owner().owner() != self.g_map.owner()
        {
            return Err(PlanewaveError::IncompatibleBlocks {
                what: "G ownership",
            });
        }
        for slot in 0..self.slots.len() {
            if self.maps[slot].sphere().mode() != block.sphere() {
                return Err(PlanewaveError::ModeMismatch {
                    expected: block.sphere(),
                    found: self.maps[slot].sphere().mode(),
                });
            }
        }
        Ok(())
    }

    fn build_batches(&mut self, block: &WaveBlock<T>) {
        self.batches.clear();
        for slot in 0..self.slots.len() {
            let local_bands = block.band_local(slot);
            let mut start = 0usize;
            while start < local_bands {
                let count = self.batch_size.min(local_bands - start);
                self.batches.push(BatchDesc {
                    slot,
                    local_start: start,
                    count,
                });
                start += count;
            }
        }
    }

    fn check_potential(&self, v: &TypedTensor<T>, spinor: usize) -> Result<(), PlanewaveError> {
        let shape = v.shape();
        if shape.len() != 3 && shape.len() != 4 {
            return Err(PlanewaveError::ShapeMismatch {
                what: "potential rank",
                expected: 3,
                actual: shape.len(),
            });
        }
        let dims = self.coarse.dims();
        for axis in 0..3 {
            if shape[axis] != dims[axis] {
                return Err(PlanewaveError::ShapeMismatch {
                    what: "potential box",
                    expected: dims[axis],
                    actual: shape[axis],
                });
            }
        }
        if shape.len() == 4 {
            let ncomp = shape[3];
            if !matches!(ncomp, 1 | 2 | 4) {
                return Err(PlanewaveError::InvalidComponentCount { ncomp });
            }
            if spinor == 2 && !matches!(ncomp, 1 | 4) {
                return Err(PlanewaveError::InvalidComponentCount { ncomp });
            }
            if spinor == 1 {
                for slot in &self.slots {
                    if slot.spin >= ncomp {
                        return Err(PlanewaveError::ShapeMismatch {
                            what: "potential spin component",
                            expected: ncomp,
                            actual: slot.spin + 1,
                        });
                    }
                }
            }
        }
        Ok(())
    }

    /// Full sphere → coarse box → multiply by `v` → coarse box → sphere round
    /// trip per batch, on the workers of `engine`'s team.
    ///
    /// Normalization: the forward transform is the plain sum `e^{+iG·r}` and
    /// the backward transform carries `1/N`. The caller applies `1/√Ω` in
    /// physical quantities such as the density.
    pub fn apply_local(
        &mut self,
        engine: &mut CpuEngine,
        v: &TypedTensor<T>,
        psi: &WaveBlock<T>,
        out: &mut WaveBlock<T>,
    ) -> Result<(), PlanewaveError> {
        self.validate_block(psi)?;
        self.validate_block(out)?;
        psi.ensure_compatible(out)?;
        let spinor = psi.spinor();
        self.check_potential(v, spinor)?;
        self.build_batches(psi);
        if self.batches.is_empty() {
            return Ok(());
        }
        let n_threads = engine.num_threads().max(1);
        let tasks = self.batches.len().min(n_threads);
        self.ensure_workers(tasks);
        self.shares.clear();
        self.shares.resize(tasks, 1);

        let v_shape_slice = v.shape();
        let mut v_shape = [0usize; 4];
        for (i, &d) in v_shape_slice.iter().enumerate() {
            v_shape[i] = d;
        }
        let v_rank = v_shape_slice.len();
        let v_data = v
            .as_slice()
            .map_err(|error| PlanewaveError::Tensor(error.to_string()))?;
        let psi_data = psi.data_slice();
        let n_g = psi.n_g();
        let out_shape = [
            out.data().shape()[0],
            out.data().shape()[1],
            out.data().shape()[2],
            out.data().shape()[3],
        ];
        let out_slice = out.data_mut();
        let out_mutex = Mutex::new(out_slice);

        let Self {
            coarse,
            slots,
            g_map,
            maps,
            opts,
            workers,
            batches,
            shares,
            ..
        } = self;
        let box_len = coarse.len();
        let dims = coarse.dims();
        let batch_total = batches.len();
        let shares_ref: &[usize] = shares;
        let worker_slots = &mut workers[..tasks];
        let maps_ref: &[Arc<SphereBoxMap>] = maps;
        let batches_ref: &[BatchDesc] = batches;
        let slots_ref: &[KsId] = slots;
        let g_map_ref: &GMap = g_map.as_ref();
        let v_scalar = v_rank == 3;
        let v_ncomp = if v_scalar { 1 } else { v_shape[3] };

        let result = engine.with_exec(|exec| -> Result<(), PlanewaveError> {
            let token = exec.token();
            token
                .fork_sized_slots(shares_ref, worker_slots, |task, slot, _child| {
                    let outcome = (|| -> Result<(), PlanewaveError> {
                        let start = task * batch_total / tasks;
                        let end = (task + 1) * batch_total / tasks;
                        for batch in &batches_ref[start..end] {
                            let slot_index = batch.slot;
                            let map = maps_ref[slot_index].as_ref();
                            let spin = slots_ref[slot_index].spin;
                            let n_g_local = n_g[slot_index];
                            let count = batch.count;
                            let needed = box_len * spinor * count;
                            if slot.box_buf.len() < needed {
                                slot.box_buf
                                    .resize(needed, Complex::new(T::zero(), T::zero()));
                            }
                            slot.box_buf[..needed].fill(Complex::new(T::zero(), T::zero()));
                            let g_local = g_map_ref.local_slot(slot_index);
                            for b in 0..count {
                                for spin_axis in 0..spinor {
                                    for (row, &global_g) in
                                        g_local.iter().take(n_g_local).enumerate()
                                    {
                                        let box_index = map.box_index(global_g);
                                        let local_band = batch.local_start + b;
                                        let src = row
                                            + out_shape[0]
                                                * (spin_axis
                                                    + spinor
                                                        * (local_band + out_shape[2] * slot_index));
                                        let dst = box_index + box_len * (spin_axis + spinor * b);
                                        slot.box_buf[dst] = psi_data[src];
                                    }
                                }
                            }
                            let shape = [dims[0], dims[1], dims[2], spinor, count];
                            T::ifftn_in_place(
                                &mut slot.executor,
                                &mut slot.engine,
                                &shape,
                                &mut slot.box_buf[..needed],
                                opts,
                            )?;
                            // Multiply by the potential on the coarse box.
                            for r in 0..box_len {
                                if spinor == 1 {
                                    let component = if v_scalar || v_ncomp == 1 { 0 } else { spin };
                                    let vval = v_data[r + box_len * component];
                                    for b in 0..count {
                                        let index = r + box_len * b;
                                        slot.box_buf[index] = cscale(slot.box_buf[index], vval);
                                    }
                                } else if v_scalar || v_ncomp == 1 {
                                    let vval = v_data[r];
                                    for b in 0..count {
                                        let base = r + box_len * (2 * b);
                                        slot.box_buf[base] = cscale(slot.box_buf[base], vval);
                                        slot.box_buf[base + box_len] =
                                            cscale(slot.box_buf[base + box_len], vval);
                                    }
                                } else {
                                    let v0 = v_data[r];
                                    let vx = v_data[r + box_len];
                                    let vy = v_data[r + box_len * 2];
                                    let vz = v_data[r + box_len * 3];
                                    let v00 = v0.add(vz);
                                    let v11 = v0.sub(vz);
                                    for b in 0..count {
                                        let base = r + box_len * (2 * b);
                                        let a = slot.box_buf[base];
                                        let c = slot.box_buf[base + box_len];
                                        let first = cadd(
                                            cscale(a, v00),
                                            Complex::new(
                                                vx.mul(c.re).add(vy.mul(c.im)),
                                                vx.mul(c.im).sub(vy.mul(c.re)),
                                            ),
                                        );
                                        let second = cadd(
                                            Complex::new(
                                                vx.mul(a.re).sub(vy.mul(a.im)),
                                                vx.mul(a.im).add(vy.mul(a.re)),
                                            ),
                                            cscale(c, v11),
                                        );
                                        slot.box_buf[base] = first;
                                        slot.box_buf[base + box_len] = second;
                                    }
                                }
                            }
                            T::fftn_in_place(
                                &mut slot.executor,
                                &mut slot.engine,
                                &shape,
                                &mut slot.box_buf[..needed],
                                opts,
                            )?;
                            let mut guard = out_mutex.lock().map_err(|_| PlanewaveError::Comm {
                                what: "wavefunction output mutex poisoned",
                            })?;
                            let out_data: &mut [Complex<T>] = &mut guard;
                            for b in 0..count {
                                for spin_axis in 0..spinor {
                                    for (row, &global_g) in
                                        g_local.iter().take(n_g_local).enumerate()
                                    {
                                        let box_index = map.box_index(global_g);
                                        let local_band = batch.local_start + b;
                                        let dst = row
                                            + out_shape[0]
                                                * (spin_axis
                                                    + spinor
                                                        * (local_band + out_shape[2] * slot_index));
                                        let src = box_index + box_len * (spin_axis + spinor * b);
                                        out_data[dst] = slot.box_buf[src];
                                    }
                                }
                            }
                        }
                        Ok(())
                    })();
                    if let Err(error) = outcome {
                        slot.err = Some(error);
                    }
                })
                .map_err(|error| PlanewaveError::ThreadPool(error.to_string()))?;
            Ok(())
        });
        result.map_err(|error| PlanewaveError::Tensor(error.to_string()))??;
        for worker in self.workers[..tasks].iter_mut() {
            if let Some(error) = worker.err.take() {
                return Err(error);
            }
        }
        Ok(())
    }

    /// Accumulate the smooth density `Σ w |Σ_G c_G e^{iG·r}|²` into `rho`.
    ///
    /// `weights[slot][local_band]` holds the band weights. `rho` has shape
    /// `[n0, n1, n2, ncomp]` with `ncomp = 1` (charge) or, for spinors,
    /// `ncomp = 4` in the order `(charge, m_x, m_y, m_z)`. The output is added
    /// to `rho`; no `1/Ω` factor is applied here. Partial sums are taken per
    /// worker and added in fixed worker order.
    pub fn accumulate_density(
        &mut self,
        engine: &mut CpuEngine,
        psi: &WaveBlock<T>,
        weights: &[Vec<T>],
        rho: &mut TypedTensor<T>,
    ) -> Result<(), PlanewaveError> {
        self.validate_block(psi)?;
        let spinor = psi.spinor();
        if weights.len() != self.slots.len() {
            return Err(PlanewaveError::ShapeMismatch {
                what: "density weights slots",
                expected: self.slots.len(),
                actual: weights.len(),
            });
        }
        for (slot, slot_weights) in weights.iter().enumerate().take(self.slots.len()) {
            let expected = psi.band_local(slot);
            if slot_weights.len() != expected {
                return Err(PlanewaveError::ShapeMismatch {
                    what: "density weights bands",
                    expected,
                    actual: slot_weights.len(),
                });
            }
        }
        let rho_shape = rho.shape();
        let dims = self.coarse.dims();
        if rho_shape.len() != 4 {
            return Err(PlanewaveError::ShapeMismatch {
                what: "density rank",
                expected: 4,
                actual: rho_shape.len(),
            });
        }
        for axis in 0..3 {
            if rho_shape[axis] != dims[axis] {
                return Err(PlanewaveError::ShapeMismatch {
                    what: "density box",
                    expected: dims[axis],
                    actual: rho_shape[axis],
                });
            }
        }
        let ncomp = rho_shape[3];
        if !(ncomp == 1 || (spinor == 2 && ncomp == 4)) {
            return Err(PlanewaveError::InvalidComponentCount { ncomp });
        }
        self.build_batches(psi);
        if self.batches.is_empty() {
            return Ok(());
        }
        let n_threads = engine.num_threads().max(1);
        let tasks = self.batches.len().min(n_threads);
        self.ensure_workers(tasks);
        self.shares.clear();
        self.shares.resize(tasks, 1);

        let psi_data = psi.data_slice();
        let psi_shape = [
            psi.data().shape()[0],
            psi.data().shape()[1],
            psi.data().shape()[2],
            psi.data().shape()[3],
        ];
        let n_g = psi.n_g();
        let box_len = self.coarse.len();
        let needed_density = box_len * ncomp;
        for worker in self.workers[..tasks].iter_mut() {
            if worker.density_buf.len() < needed_density {
                worker.density_buf.resize(needed_density, T::zero());
            }
            worker.density_buf[..needed_density].fill(T::zero());
        }

        let Self {
            coarse,
            slots,
            g_map,
            maps,
            opts,
            workers,
            batches,
            shares,
            ..
        } = self;
        let dims = coarse.dims();
        let batch_total = batches.len();
        let shares_ref: &[usize] = shares;
        let worker_slots = &mut workers[..tasks];
        let maps_ref: &[Arc<SphereBoxMap>] = maps;
        let batches_ref: &[BatchDesc] = batches;
        let g_map_ref: &GMap = g_map.as_ref();
        let _ = slots;

        let result = engine.with_exec(|exec| -> Result<(), PlanewaveError> {
            let token = exec.token();
            token
                .fork_sized_slots(shares_ref, worker_slots, |task, slot, _child| {
                    let outcome = (|| -> Result<(), PlanewaveError> {
                        let start = task * batch_total / tasks;
                        let end = (task + 1) * batch_total / tasks;
                        for batch in &batches_ref[start..end] {
                            let slot_index = batch.slot;
                            let map = maps_ref[slot_index].as_ref();
                            let n_g_local = n_g[slot_index];
                            let count = batch.count;
                            let needed = box_len * spinor * count;
                            if slot.box_buf.len() < needed {
                                slot.box_buf
                                    .resize(needed, Complex::new(T::zero(), T::zero()));
                            }
                            slot.box_buf[..needed].fill(Complex::new(T::zero(), T::zero()));
                            let g_local = g_map_ref.local_slot(slot_index);
                            for b in 0..count {
                                for spin_axis in 0..spinor {
                                    for (row, &global_g) in
                                        g_local.iter().take(n_g_local).enumerate()
                                    {
                                        let box_index = map.box_index(global_g);
                                        let local_band = batch.local_start + b;
                                        let src = row
                                            + psi_shape[0]
                                                * (spin_axis
                                                    + spinor
                                                        * (local_band + psi_shape[2] * slot_index));
                                        let dst = box_index + box_len * (spin_axis + spinor * b);
                                        slot.box_buf[dst] = psi_data[src];
                                    }
                                }
                            }
                            let shape = [dims[0], dims[1], dims[2], spinor, count];
                            T::ifftn_in_place(
                                &mut slot.executor,
                                &mut slot.engine,
                                &shape,
                                &mut slot.box_buf[..needed],
                                opts,
                            )?;
                            for b in 0..count {
                                let weight = weights[slot_index][batch.local_start + b];
                                if spinor == 1 {
                                    for r in 0..box_len {
                                        let value = slot.box_buf[r + box_len * b];
                                        let contribution = weight.mul(cnorm_sq(value));
                                        slot.density_buf[r] = slot.density_buf[r].add(contribution);
                                    }
                                } else {
                                    for r in 0..box_len {
                                        let base = r + box_len * (2 * b);
                                        let a = slot.box_buf[base];
                                        let c = slot.box_buf[base + box_len];
                                        let aa = cnorm_sq(a);
                                        let cc = cnorm_sq(c);
                                        let charge = aa.add(cc);
                                        slot.density_buf[r] =
                                            slot.density_buf[r].add(weight.mul(charge));
                                        if ncomp == 4 {
                                            let re_ab = a.re.mul(c.re).add(a.im.mul(c.im));
                                            let im_ab = a.re.mul(c.im).sub(a.im.mul(c.re));
                                            let two = T::from_f64(2.0);
                                            let mx = two.mul(re_ab);
                                            let my = two.mul(im_ab);
                                            let mz = aa.sub(cc);
                                            slot.density_buf[r + box_len] =
                                                slot.density_buf[r + box_len].add(weight.mul(mx));
                                            slot.density_buf[r + box_len * 2] = slot.density_buf
                                                [r + box_len * 2]
                                                .add(weight.mul(my));
                                            slot.density_buf[r + box_len * 3] = slot.density_buf
                                                [r + box_len * 3]
                                                .add(weight.mul(mz));
                                        }
                                    }
                                }
                            }
                        }
                        Ok(())
                    })();
                    if let Err(error) = outcome {
                        slot.err = Some(error);
                    }
                })
                .map_err(|error| PlanewaveError::ThreadPool(error.to_string()))?;
            Ok(())
        });
        result.map_err(|error| PlanewaveError::Tensor(error.to_string()))??;
        for worker in self.workers[..tasks].iter_mut() {
            if let Some(error) = worker.err.take() {
                return Err(error);
            }
        }
        let rho_data = rho
            .host_data_mut()
            .map_err(|error| PlanewaveError::Tensor(error.to_string()))?;
        for (idx, value) in rho_data[..needed_density].iter_mut().enumerate() {
            let mut sum = T::zero();
            for worker in self.workers[..tasks].iter() {
                sum = sum.add(worker.density_buf[idx]);
            }
            *value = value.add(sum);
        }
        Ok(())
    }

    /// Whole-block test helper: expand all valid sphere coefficients to the
    /// coarse box `[n0, n1, n2, spinor, band_local, slot]`.
    pub fn expand_block(
        &mut self,
        engine: &mut CpuEngine,
        block: &WaveBlock<T>,
        out: &mut TypedTensor<Complex<T>>,
    ) -> Result<(), PlanewaveError> {
        self.validate_block(block)?;
        let spinor = block.spinor();
        let dims = self.coarse.dims();
        let box_len = self.coarse.len();
        let shape_slice = out.shape();
        let mut shape = [0usize; 6];
        for (i, &d) in shape_slice.iter().enumerate() {
            shape[i] = d;
        }
        let shape_len = shape_slice.len();
        let band_max = block.data().shape()[2];
        if shape_len != 6
            || shape[0] != dims[0]
            || shape[1] != dims[1]
            || shape[2] != dims[2]
            || shape[3] != spinor
            || shape[4] < band_max
            || shape[5] != self.slots.len()
        {
            return Err(PlanewaveError::ShapeMismatch {
                what: "expand_block output shape",
                expected: dims[0] * dims[1] * dims[2] * spinor * band_max * self.slots.len(),
                actual: out.n_elements(),
            });
        }
        let out_data = out
            .host_data_mut()
            .map_err(|error| PlanewaveError::Tensor(error.to_string()))?;
        out_data.fill(Complex::new(T::zero(), T::zero()));
        self.ensure_workers(1);
        let worker = &mut self.workers[0];
        let psi_data = block.data_slice();
        let g_max = block.data().shape()[0];
        let band_local_max = block.data().shape()[2];
        let band_out = shape[4];
        for slot_index in 0..self.slots.len() {
            let map = self.maps[slot_index].as_ref();
            let g_local = block.g_owner().local_slot(slot_index);
            let n_g_local = block.n_g()[slot_index];
            for band in 0..block.band_local(slot_index) {
                let needed = box_len * spinor;
                if worker.box_buf.len() < needed {
                    worker
                        .box_buf
                        .resize(needed, Complex::new(T::zero(), T::zero()));
                }
                worker.box_buf[..needed].fill(Complex::new(T::zero(), T::zero()));
                for spin_axis in 0..spinor {
                    for (row, &global_g) in g_local.iter().take(n_g_local).enumerate() {
                        let box_index = map.box_index(global_g);
                        let src = row
                            + g_max * (spin_axis + spinor * (band + band_local_max * slot_index));
                        worker.box_buf[box_index + box_len * spin_axis] = psi_data[src];
                    }
                }
                let fft_shape = [dims[0], dims[1], dims[2], spinor];
                T::ifftn_in_place(
                    &mut worker.executor,
                    engine,
                    &fft_shape,
                    &mut worker.box_buf[..needed],
                    &self.opts,
                )?;
                for spin_axis in 0..spinor {
                    for r in 0..box_len {
                        let dst =
                            r + box_len * (spin_axis + spinor * (band + band_out * slot_index));
                        out_data[dst] = worker.box_buf[r + box_len * spin_axis];
                    }
                }
            }
        }
        Ok(())
    }

    /// Whole-block test helper: gather a coarse-box tensor
    /// `[n0, n1, n2, spinor, band_local, slot]` back to the sphere.
    pub fn gather_block(
        &mut self,
        engine: &mut CpuEngine,
        input: &TypedTensor<Complex<T>>,
        block: &mut WaveBlock<T>,
    ) -> Result<(), PlanewaveError> {
        self.validate_block(block)?;
        let spinor = block.spinor();
        let dims = self.coarse.dims();
        let box_len = self.coarse.len();
        let shape = input.shape();
        let band_max = block.data().shape()[2];
        if shape.len() != 6
            || shape[0] != dims[0]
            || shape[1] != dims[1]
            || shape[2] != dims[2]
            || shape[3] != spinor
            || shape[4] < band_max
            || shape[5] != self.slots.len()
        {
            return Err(PlanewaveError::ShapeMismatch {
                what: "gather_block input shape",
                expected: dims[0] * dims[1] * dims[2] * spinor * band_max * self.slots.len(),
                actual: input.n_elements(),
            });
        }
        let input_data = input
            .as_slice()
            .map_err(|error| PlanewaveError::Tensor(error.to_string()))?;
        self.ensure_workers(1);
        let worker = &mut self.workers[0];
        let band_out = shape[4];
        let g_max = block.data().shape()[0];
        let band_local_max = block.data().shape()[2];
        for slot_index in 0..self.slots.len() {
            let map = self.maps[slot_index].as_ref();
            let g_local = block.g_owner().local_slot(slot_index).to_vec();
            let n_g_local = block.n_g()[slot_index];
            for band in 0..block.band_local(slot_index) {
                let needed = box_len * spinor;
                if worker.box_buf.len() < needed {
                    worker
                        .box_buf
                        .resize(needed, Complex::new(T::zero(), T::zero()));
                }
                for spin_axis in 0..spinor {
                    for r in 0..box_len {
                        let src =
                            r + box_len * (spin_axis + spinor * (band + band_out * slot_index));
                        worker.box_buf[r + box_len * spin_axis] = input_data[src];
                    }
                }
                let fft_shape = [dims[0], dims[1], dims[2], spinor];
                T::fftn_in_place(
                    &mut worker.executor,
                    engine,
                    &fft_shape,
                    &mut worker.box_buf[..needed],
                    &self.opts,
                )?;
                let block_data = block.data_mut();
                for spin_axis in 0..spinor {
                    for (row, &global_g) in g_local.iter().take(n_g_local).enumerate() {
                        let box_index = map.box_index(global_g);
                        let dst = row
                            + g_max * (spin_axis + spinor * (band + band_local_max * slot_index));
                        block_data[dst] = worker.box_buf[box_index + box_len * spin_axis];
                    }
                }
            }
        }
        Ok(())
    }
}

pub(crate) fn tensor_write_c64<'a>(
    shape: &[usize],
    data: &'a mut [Complex64],
) -> Result<TensorWrite<'a>, PlanewaveError> {
    let mut strides = [0isize; 8];
    let mut stride = 1isize;
    for (index, &extent) in shape.iter().enumerate() {
        strides[index] = stride;
        stride *= extent as isize;
    }
    let view = TypedTensorViewMut::<Complex64>::from_slice(shape, &strides[..shape.len()], 0, data)
        .map_err(|error| PlanewaveError::Tensor(error.to_string()))?;
    Ok(TensorWrite::from_view(TensorViewMut::C64(view)))
}

/// Local dense-grid FFT on a real field with `ncomp` components.
pub struct DenseFft {
    layout: Arc<DenseLayout>,
    map: SphereBoxMap,
    box_: FftBox,
    executor: FftExecutor,
    fwd: FftnOptions,
    inv: FftnOptions,
    buf: Vec<Complex64>,
}

impl DenseFft {
    /// Build a dense FFT plan, validating strict containment of the sphere.
    pub fn new(
        layout: Arc<DenseLayout>,
        sphere: Arc<Sphere>,
        box_: FftBox,
    ) -> Result<Self, PlanewaveError> {
        if layout.size() != 1 {
            return Err(PlanewaveError::Unsupported {
                what: "DenseFft with more than one dense-grid rank (step 2b.7)",
            });
        }
        let map = SphereBoxMap::dense(sphere, box_)?;
        let fwd = FftnOptions::default()
            .axes(vec![0, 1, 2])
            .norm(FftNorm::Forward);
        let inv = FftnOptions::default()
            .axes(vec![0, 1, 2])
            .norm(FftNorm::Forward);
        Ok(Self {
            layout,
            map,
            box_,
            executor: FftExecutor::default(),
            fwd,
            inv,
            buf: vec![Complex64::new(0.0, 0.0); box_.len() * 4],
        })
    }

    /// Dense layout.
    pub fn layout(&self) -> &Arc<DenseLayout> {
        &self.layout
    }

    /// Dense sphere.
    pub fn sphere(&self) -> &Arc<Sphere> {
        self.map.sphere()
    }

    /// Dense box.
    pub fn box_(&self) -> FftBox {
        self.box_
    }

    fn validate_shapes(
        &self,
        g_shape: &[usize],
        r_shape: &[usize],
    ) -> Result<usize, PlanewaveError> {
        if g_shape.len() != 2 {
            return Err(PlanewaveError::ShapeMismatch {
                what: "GField rank",
                expected: 2,
                actual: g_shape.len(),
            });
        }
        if r_shape.len() != 4 {
            return Err(PlanewaveError::ShapeMismatch {
                what: "RealField rank",
                expected: 4,
                actual: r_shape.len(),
            });
        }
        if g_shape[0] != self.map.sphere().len() {
            return Err(PlanewaveError::ShapeMismatch {
                what: "GField G rows",
                expected: self.map.sphere().len(),
                actual: g_shape[0],
            });
        }
        let dims = self.box_.dims();
        for axis in 0..3 {
            if r_shape[axis] != dims[axis] {
                return Err(PlanewaveError::ShapeMismatch {
                    what: "RealField box",
                    expected: dims[axis],
                    actual: r_shape[axis],
                });
            }
        }
        let ncomp = g_shape[1];
        if r_shape[3] != ncomp {
            return Err(PlanewaveError::ShapeMismatch {
                what: "RealField components",
                expected: ncomp,
                actual: r_shape[3],
            });
        }
        if !matches!(ncomp, 1 | 2 | 4) {
            return Err(PlanewaveError::InvalidComponentCount { ncomp });
        }
        Ok(ncomp)
    }

    /// G → real box: plain sum `e^{+iG·r}` per component.
    pub fn to_box(
        &mut self,
        engine: &mut CpuEngine,
        g: &TypedTensor<Complex64>,
        r: &mut TypedTensor<f64>,
    ) -> Result<(), PlanewaveError> {
        let ncomp = self.validate_shapes(g.shape(), r.shape())?;
        let box_len = self.box_.len();
        let g_data = g
            .as_slice()
            .map_err(|error| PlanewaveError::Tensor(error.to_string()))?;
        let r_data = r
            .host_data_mut()
            .map_err(|error| PlanewaveError::Tensor(error.to_string()))?;
        let needed = box_len * ncomp;
        self.buf[..needed].fill(Complex64::new(0.0, 0.0));
        let n_g = self.map.sphere().len();
        for row in 0..n_g {
            let box_index = self.map.box_index(row);
            for comp in 0..ncomp {
                self.buf[box_index + box_len * comp] = g_data[row + n_g * comp];
            }
        }
        let dims = self.box_.dims();
        let shape = [dims[0], dims[1], dims[2], ncomp];
        let write = tensor_write_c64(&shape, &mut self.buf[..needed])?;
        self.executor
            .ifftn_in_place(write, &self.inv, engine)
            .map_err(|error| PlanewaveError::Tensor(error.to_string()))?;
        for (index, value) in r_data[..needed].iter_mut().enumerate() {
            *value = self.buf[index].re;
        }
        Ok(())
    }

    /// Real box → G: `1/N` times sum `e^{-iG·r}` per component.
    pub fn from_box(
        &mut self,
        engine: &mut CpuEngine,
        r: &TypedTensor<f64>,
        g: &mut TypedTensor<Complex64>,
    ) -> Result<(), PlanewaveError> {
        let ncomp = self.validate_shapes(g.shape(), r.shape())?;
        let box_len = self.box_.len();
        let r_data = r
            .as_slice()
            .map_err(|error| PlanewaveError::Tensor(error.to_string()))?;
        let g_data = g
            .host_data_mut()
            .map_err(|error| PlanewaveError::Tensor(error.to_string()))?;
        let needed = box_len * ncomp;
        for (index, &value) in r_data[..needed].iter().enumerate() {
            self.buf[index] = Complex64::new(value, 0.0);
        }
        let dims = self.box_.dims();
        let shape = [dims[0], dims[1], dims[2], ncomp];
        let write = tensor_write_c64(&shape, &mut self.buf[..needed])?;
        self.executor
            .fftn_in_place(write, &self.fwd, engine)
            .map_err(|error| PlanewaveError::Tensor(error.to_string()))?;
        let n_g = self.map.sphere().len();
        for row in 0..n_g {
            let box_index = self.map.box_index(row);
            for comp in 0..ncomp {
                g_data[row + n_g * comp] = self.buf[box_index + box_len * comp];
            }
        }
        Ok(())
    }
}
