//! Wavefunction and dense-grid FFTs (one-rank paths of part 2a).

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use tenferro_cpu::CpuEngine;
use tenferro_fft::{FftExecutor, FftLines, FftNorm, FftnOptions};
use tenferro_tensor::{
    Complex, Complex64, TensorViewMut, TensorWrite, TypedTensor, TypedTensorViewMut,
};

use crate::comm::ProcessGrid;
use crate::error::PlanewaveError;
use crate::scalar::{WaveScalar, cadd, cnorm_sq, cscale};
use crate::sphere::{FftBox, GMap, GSphere, KsId, Sphere, SphereBoxMap, WaveBlock};
use crate::timing::{
    LOCAL_STAGES, STAGE_FFT_BACKWARD, STAGE_FFT_FORWARD, STAGE_GATHER, STAGE_LOCAL_POTENTIAL,
    STAGE_SCATTER, StageTimer,
};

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
    fn new(box_capacity: usize, density_capacity: usize) -> Self {
        Self {
            box_buf: Vec::with_capacity(box_capacity),
            density_buf: Vec::with_capacity(density_capacity),
            executor: FftExecutor::default(),
            engine: CpuEngine::serial(),
            err: None,
        }
    }
}

/// Bands that share one complex box.
fn bands_per_box(mode: GSphere) -> usize {
    match mode {
        GSphere::Full => 1,
        GSphere::RealGamma => 2,
    }
}

/// Expand `columns` coefficient columns (leading extent `g_max`) into cleared
/// boxes: one box per column on the full sphere.
///
/// At real Gamma columns `2 j` and `2 j + 1` fill box `j` with
/// `c_1(G) + i c_2(G)` at `G` and `c_1(G)^* + i c_2(G)^*` at `-G`, whose
/// transform is `psi_1(r) + i psi_2(r)`; a last odd column is alone. The
/// coefficient at `G = 0` is real.
fn fill_boxes<T: WaveScalar>(
    map: &SphereBoxMap,
    g_local: &[usize],
    box_len: usize,
    source: &[Complex<T>],
    g_max: usize,
    columns: usize,
    boxes: &mut [Complex<T>],
) {
    if map.sphere().mode() == GSphere::Full {
        for column in 0..columns {
            let values = &source[g_max * column..][..g_local.len()];
            let target = &mut boxes[box_len * column..][..box_len];
            for (&value, &global_g) in values.iter().zip(g_local) {
                target[map.box_index(global_g)] = value;
            }
        }
        return;
    }
    let zero = Complex::new(T::zero(), T::zero());
    for (pair, target) in boxes.chunks_exact_mut(box_len).enumerate() {
        let first = &source[g_max * 2 * pair..][..g_local.len()];
        let second =
            (2 * pair + 1 < columns).then(|| &source[g_max * (2 * pair + 1)..][..g_local.len()]);
        for (row, &global_g) in g_local.iter().enumerate() {
            let a = first[row];
            let b = second.map_or(zero, |values| values[row]);
            let index = map.box_index(global_g);
            match map.partner_box_index(global_g) {
                Some(partner) => {
                    target[index] = Complex::new(a.re.sub(b.im), a.im.add(b.re));
                    target[partner] = Complex::new(a.re.add(b.im), b.re.sub(a.im));
                }
                None => target[index] = Complex::new(a.re, b.re),
            }
        }
    }
}

/// Collect coefficient columns from boxes, the inverse of [`fill_boxes`].
///
/// At real Gamma `c_1 = (phi(G) + phi(-G)^*) / 2` and
/// `c_2 = (phi(G) - phi(-G)^*) / (2 i)`.
fn take_boxes<T: WaveScalar>(
    map: &SphereBoxMap,
    g_local: &[usize],
    box_len: usize,
    boxes: &[Complex<T>],
    target: &mut [Complex<T>],
    g_max: usize,
    columns: usize,
) {
    if map.sphere().mode() == GSphere::Full {
        for column in 0..columns {
            let source = &boxes[box_len * column..][..box_len];
            let values = &mut target[g_max * column..][..g_local.len()];
            for (value, &global_g) in values.iter_mut().zip(g_local) {
                *value = source[map.box_index(global_g)];
            }
        }
        return;
    }
    if g_local.is_empty() {
        return;
    }
    let half = T::from_f64(0.5);
    let zero = T::zero();
    for (column, values) in target.chunks_mut(g_max).take(columns).enumerate() {
        let source = &boxes[box_len * (column / 2)..][..box_len];
        for (value, &global_g) in values.iter_mut().zip(g_local) {
            let plus = source[map.box_index(global_g)];
            *value = match (map.partner_box_index(global_g), column % 2) {
                (Some(partner), 0) => {
                    let minus = source[partner];
                    Complex::new(
                        half.mul(plus.re.add(minus.re)),
                        half.mul(plus.im.sub(minus.im)),
                    )
                }
                (Some(partner), _) => {
                    let minus = source[partner];
                    Complex::new(
                        half.mul(plus.im.add(minus.im)),
                        half.mul(minus.re.sub(plus.re)),
                    )
                }
                (None, 0) => Complex::new(plus.re, zero),
                (None, _) => Complex::new(plus.im, zero),
            };
        }
    }
}

struct SlotLineOpts {
    g_to_r: FftnOptions,
    r_to_g: FftnOptions,
}

/// One-rank variant (a) wavefunction FFT: whole FFTs of distributed bands, one
/// thread team over bands, `batch_size` bands per batch/thread (pairs of bands
/// for real wavefunctions at Gamma).
pub struct WavefunctionFft<T: WaveScalar> {
    coarse: FftBox,
    grid: Arc<ProcessGrid>,
    slots: Vec<KsId>,
    g_map: Arc<GMap>,
    maps: BTreeMap<KsId, Arc<SphereBoxMap>>,
    batch_size: usize,
    threads: usize,
    opts: FftnOptions,
    line_opts: BTreeMap<KsId, SlotLineOpts>,
    line_selective: bool,
    workers: Vec<WorkerSlot<T>>,
    batches: Vec<BatchDesc>,
    shares: Vec<usize>,
}

impl<T: WaveScalar> WavefunctionFft<T> {
    /// Build a plan from the caller's engine and maps. Returns a typed
    /// unsupported error for `P_G > 1` until 2b.7.
    ///
    /// The engine's thread width is fixed at planning: per-worker buffers are
    /// sized here and first touched by the workers that use them. A later call
    /// with an engine of a different width returns a typed error.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        engine: &mut CpuEngine,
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
        if g_map.pg() != grid.pg() || g_map.rank_g() != grid.rank_g() {
            return Err(PlanewaveError::IncompatibleBlocks { what: "GMap grid" });
        }
        let mut map_table = BTreeMap::new();
        for (id, map) in maps {
            if map_table.insert(id, map).is_some() {
                return Err(PlanewaveError::InvalidData {
                    what: "duplicate SphereBoxMap for a slot",
                });
            }
        }
        for id in &slots {
            let map = map_table
                .get(id)
                .cloned()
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
            let owner_len = g_map.owner_slot(*id)?.len();
            if map.sphere().len() != owner_len {
                return Err(PlanewaveError::ShapeMismatch {
                    what: "SphereBoxMap sphere",
                    expected: owner_len,
                    actual: map.sphere().len(),
                });
            }
        }
        let opts = FftnOptions::default()
            .axes(vec![0, 1, 2])
            .norm(FftNorm::Forward);
        let n0 = coarse.dims()[0];
        let mut line_opts = BTreeMap::new();
        for id in &slots {
            let map = map_table
                .get(id)
                .ok_or(PlanewaveError::MissingKsId { id: *id })?;
            // At real Gamma the boxes also hold the partners at -G.
            let partners =
                (0..map.box_indices().len()).filter_map(|row| map.partner_box_index(row));
            let mut sticks: Vec<usize> = map
                .box_indices()
                .iter()
                .copied()
                .chain(partners)
                .map(|box_index| box_index / n0)
                .collect();
            sticks.sort_unstable();
            sticks.dedup();
            let g_to_r = FftnOptions::default()
                .axes(vec![0, 1, 2])
                .norm(FftNorm::Forward)
                .lines(Some(FftLines::nonzero_input(sticks.clone())));
            let r_to_g = FftnOptions::default()
                .axes(vec![2, 1, 0])
                .norm(FftNorm::Forward)
                .lines(Some(FftLines::needed_output(sticks)));
            line_opts.insert(*id, SlotLineOpts { g_to_r, r_to_g });
        }
        let threads = engine.num_threads().max(1);
        let box_capacity = coarse
            .len()
            .checked_mul(2)
            .and_then(|v| v.checked_mul(batch_size))
            .ok_or(PlanewaveError::BoxOverflow)?;
        let density_capacity = coarse
            .len()
            .checked_mul(4)
            .ok_or(PlanewaveError::BoxOverflow)?;
        let workers = (0..threads)
            .map(|_| WorkerSlot::new(box_capacity, density_capacity))
            .collect();
        Ok(Self {
            coarse,
            grid,
            slots,
            g_map,
            maps: map_table,
            batch_size,
            threads,
            opts,
            line_opts,
            line_selective: true,
            workers,
            batches: Vec::new(),
            shares: vec![1usize; threads],
        })
    }

    /// Enable or disable line-selective FFT in [`Self::apply_local`].
    ///
    /// Enabled by default. Disabling falls back to transforming the full box.
    pub fn set_line_selective(&mut self, enabled: bool) {
        self.line_selective = enabled;
    }

    /// Whether [`Self::apply_local`] uses line-selective FFTs.
    pub fn line_selective(&self) -> bool {
        self.line_selective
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

    /// Batch size (bands, or pairs of bands at real Gamma, per batch/thread).
    pub fn batch_size(&self) -> usize {
        self.batch_size
    }

    fn check_engine_width(&self, engine: &CpuEngine) -> Result<(), PlanewaveError> {
        let width = engine.num_threads().max(1);
        if width != self.threads {
            return Err(PlanewaveError::EngineWidthMismatch {
                expected: self.threads,
                actual: width,
            });
        }
        Ok(())
    }

    fn validate_block(&self, block: &WaveBlock<T>) -> Result<(), PlanewaveError> {
        for id in block.slots() {
            if self.slots.binary_search(id).is_err() {
                return Err(PlanewaveError::IncompatibleBlocks { what: "slots" });
            }
            let map = self
                .maps
                .get(id)
                .ok_or(PlanewaveError::MissingKsId { id: *id })?;
            if map.sphere().mode() != block.sphere() {
                return Err(PlanewaveError::ModeMismatch {
                    expected: block.sphere(),
                    found: map.sphere().mode(),
                });
            }
            if block.g_owner().local_slot(*id)? != self.g_map.local_slot(*id)?
                || block.g_owner().owner_slot(*id)? != self.g_map.owner_slot(*id)?
            {
                return Err(PlanewaveError::IncompatibleBlocks {
                    what: "G ownership",
                });
            }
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
        Ok(())
    }

    /// Split the local bands into batches of at most `batch_size` boxes per
    /// spinor component. At real Gamma a box holds two bands, so a slot with an
    /// odd band count ends with one band alone.
    fn build_batches(&mut self, block: &WaveBlock<T>) {
        let batch_bands = self.batch_size * bands_per_box(block.sphere());
        self.batches.clear();
        for slot in 0..block.slots().len() {
            let local_bands = block.band_local(slot);
            let mut start = 0usize;
            while start < local_bands {
                let count = batch_bands.min(local_bands - start);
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
            if spinor == 1 && !matches!(ncomp, 1 | 2) {
                return Err(PlanewaveError::InvalidComponentCount { ncomp });
            }
        }
        Ok(())
    }

    /// Sphere → coarse box → multiply by `v` → coarse box → sphere round trip
    /// per batch, on the workers of `engine`'s team.
    ///
    /// Real wavefunctions on the half sphere at Gamma are transformed two at a
    /// time as `psi_1 + i psi_2`, which the real potential does not mix.
    ///
    /// Normalization: the forward transform is the plain sum `e^{+iG·r}` and
    /// the backward transform carries `1/N`. The caller applies `1/√Ω` in
    /// physical quantities such as the density.
    ///
    /// Potential components: a rank-3 tensor or a rank-4 tensor with one
    /// component is a scalar potential. For `spinor == 1` with two components,
    /// the components are `(up, down)` and a slot uses the component selected by
    /// `KsId.spin`. For `spinor == 2` with four components, the order is
    /// `(charge, m_x, m_y, m_z)` and the local operator is
    /// `V = v_0 I + v_x σ_x + v_y σ_y + v_z σ_z`.
    pub fn apply_local(
        &mut self,
        engine: &mut CpuEngine,
        v: &TypedTensor<T>,
        psi: &WaveBlock<T>,
        out: &mut WaveBlock<T>,
    ) -> Result<(), PlanewaveError> {
        self.apply_local_inner(engine, v, psi, out, None)
    }

    pub(crate) fn apply_local_inner(
        &mut self,
        engine: &mut CpuEngine,
        v: &TypedTensor<T>,
        psi: &WaveBlock<T>,
        out: &mut WaveBlock<T>,
        timer: Option<&StageTimer>,
    ) -> Result<(), PlanewaveError> {
        self.check_engine_width(engine)?;
        self.validate_block(psi)?;
        self.validate_block(out)?;
        psi.ensure_compatible(out)?;
        let spinor = psi.spinor();
        self.check_potential(v, spinor)?;
        let v_shape_slice = v.shape();
        let v_rank = v_shape_slice.len();
        let v_ncomp = if v_rank == 3 { 1 } else { v_shape_slice[3] };
        if spinor == 1 && v_ncomp == 2 {
            for id in psi.slots() {
                if id.spin >= 2 {
                    return Err(PlanewaveError::ShapeMismatch {
                        what: "potential spin component",
                        expected: 2,
                        actual: id.spin + 1,
                    });
                }
            }
        }
        self.build_batches(psi);
        if self.batches.is_empty() {
            return Ok(());
        }
        let tasks = self.batches.len().min(self.threads);
        for worker in self.workers[..tasks].iter_mut() {
            worker.err = None;
        }

        let mut v_shape = [0usize; 4];
        for (i, &d) in v_shape_slice.iter().enumerate() {
            v_shape[i] = d;
        }
        let v_data = v.as_slice().map_err(PlanewaveError::Tensor)?;
        let psi_data = psi.data_slice();
        let n_g = psi.n_g();
        let block_slots = psi.slots();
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
            g_map,
            maps,
            opts,
            line_opts,
            line_selective,
            workers,
            batches,
            shares,
            ..
        } = self;
        let box_len = coarse.len();
        let dims = coarse.dims();
        let batch_total = batches.len();
        let shares_ref: &[usize] = &shares[..tasks];
        let worker_slots = &mut workers[..tasks];
        let maps_ref: &BTreeMap<KsId, Arc<SphereBoxMap>> = maps;
        let opts_ref: &FftnOptions = opts;
        let line_opts_ref: &BTreeMap<KsId, SlotLineOpts> = line_opts;
        let use_line_selective = *line_selective;
        let batches_ref: &[BatchDesc] = batches;
        let block_slots_ref: &[KsId] = block_slots;
        let g_map_ref: &GMap = g_map.as_ref();
        let v_scalar = v_rank == 3;
        let mode = psi.sphere();

        let result = engine.with_exec(|exec| -> Result<(), PlanewaveError> {
            let token = exec.token();
            token
                .fork_sized_slots(shares_ref, worker_slots, |task, slot, _child| {
                    let outcome = (|| -> Result<(), PlanewaveError> {
                        let mut stage_ns = [0u64; LOCAL_STAGES];
                        let start = task * batch_total / tasks;
                        let end = (task + 1) * batch_total / tasks;
                        for batch in &batches_ref[start..end] {
                            let slot_index = batch.slot;
                            let id = block_slots_ref[slot_index];
                            let map = maps_ref
                                .get(&id)
                                .ok_or(PlanewaveError::MissingKsId { id })?;
                            let (g_to_r_opts, r_to_g_opts) = if use_line_selective {
                                let slot_line = line_opts_ref
                                    .get(&id)
                                    .ok_or(PlanewaveError::MissingKsId { id })?;
                                (&slot_line.g_to_r, &slot_line.r_to_g)
                            } else {
                                (opts_ref, opts_ref)
                            };
                            let spin = id.spin;
                            let n_g_local = n_g[slot_index];
                            let count = batch.count;
                            let boxes = count.div_ceil(bands_per_box(mode));
                            let needed = box_len * spinor * boxes;
                            let g_local = g_map_ref.local_slot(id)?;
                            let stage_start = timer.map(|_| Instant::now());
                            if slot.box_buf.len() < needed {
                                slot.box_buf
                                    .resize(needed, Complex::new(T::zero(), T::zero()));
                            }
                            slot.box_buf[..needed].fill(Complex::new(T::zero(), T::zero()));
                            let first = out_shape[0]
                                * spinor
                                * (batch.local_start + out_shape[2] * slot_index);
                            fill_boxes(
                                map,
                                &g_local[..n_g_local],
                                box_len,
                                &psi_data[first..],
                                out_shape[0],
                                spinor * count,
                                &mut slot.box_buf[..needed],
                            );
                            if let Some(start) = stage_start {
                                stage_ns[STAGE_GATHER] += start.elapsed().as_nanos() as u64;
                            }
                            let shape = [dims[0], dims[1], dims[2], spinor, boxes];
                            let stage_start = timer.map(|_| Instant::now());
                            T::ifftn_in_place(
                                &mut slot.executor,
                                &mut slot.engine,
                                &shape,
                                &mut slot.box_buf[..needed],
                                g_to_r_opts,
                            )?;
                            if let Some(start) = stage_start {
                                stage_ns[STAGE_FFT_FORWARD] += start.elapsed().as_nanos() as u64;
                            }
                            // Multiply by the potential on the coarse box.
                            let stage_start = timer.map(|_| Instant::now());
                            for r in 0..box_len {
                                if spinor == 1 {
                                    let component = if v_scalar || v_ncomp == 1 { 0 } else { spin };
                                    let vval = v_data[r + box_len * component];
                                    for b in 0..boxes {
                                        let index = r + box_len * b;
                                        slot.box_buf[index] = cscale(slot.box_buf[index], vval);
                                    }
                                } else if v_scalar || v_ncomp == 1 {
                                    let vval = v_data[r];
                                    for b in 0..boxes {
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
                                    for b in 0..boxes {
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
                            if let Some(start) = stage_start {
                                stage_ns[STAGE_LOCAL_POTENTIAL] +=
                                    start.elapsed().as_nanos() as u64;
                            }
                            let stage_start = timer.map(|_| Instant::now());
                            T::fftn_in_place(
                                &mut slot.executor,
                                &mut slot.engine,
                                &shape,
                                &mut slot.box_buf[..needed],
                                r_to_g_opts,
                            )?;
                            if let Some(start) = stage_start {
                                stage_ns[STAGE_FFT_BACKWARD] += start.elapsed().as_nanos() as u64;
                            }
                            let stage_start = timer.map(|_| Instant::now());
                            let mut guard = out_mutex.lock().map_err(|_| PlanewaveError::Comm {
                                what: "wavefunction output mutex poisoned",
                            })?;
                            let out_data: &mut [Complex<T>] = &mut guard;
                            take_boxes(
                                map,
                                &g_local[..n_g_local],
                                box_len,
                                &slot.box_buf[..needed],
                                &mut out_data[first..],
                                out_shape[0],
                                spinor * count,
                            );
                            if let Some(start) = stage_start {
                                stage_ns[STAGE_SCATTER] += start.elapsed().as_nanos() as u64;
                            }
                        }
                        if let Some(timer) = timer {
                            timer.add_local(task, &stage_ns);
                        }
                        Ok(())
                    })();
                    if let Err(error) = outcome {
                        slot.err = Some(error);
                    }
                })
                .map_err(PlanewaveError::ThreadPool)?;
            Ok(())
        });
        result.map_err(PlanewaveError::Tensor)??;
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
    /// worker and added in fixed worker order. Accumulation is in `T`, so with
    /// `T = f32` the density is accumulated in `f32` (issue #82; `f32` is not
    /// used in part 2a and `docs/performance.md` keeps the density in `f64`).
    pub fn accumulate_density(
        &mut self,
        engine: &mut CpuEngine,
        psi: &WaveBlock<T>,
        weights: &[Vec<T>],
        rho: &mut TypedTensor<T>,
    ) -> Result<(), PlanewaveError> {
        self.check_engine_width(engine)?;
        self.validate_block(psi)?;
        let spinor = psi.spinor();
        if weights.len() != psi.slots().len() {
            return Err(PlanewaveError::ShapeMismatch {
                what: "density weights slots",
                expected: psi.slots().len(),
                actual: weights.len(),
            });
        }
        for (slot, slot_weights) in weights.iter().enumerate() {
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
        let tasks = self.batches.len().min(self.threads);
        for worker in self.workers[..tasks].iter_mut() {
            worker.err = None;
        }

        let psi_data = psi.data_slice();
        let psi_shape = [
            psi.data().shape()[0],
            psi.data().shape()[1],
            psi.data().shape()[2],
            psi.data().shape()[3],
        ];
        let n_g = psi.n_g();
        let block_slots = psi.slots();
        let box_len = self.coarse.len();
        let needed_density = box_len * ncomp;

        let Self {
            coarse,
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
        let shares_ref: &[usize] = &shares[..tasks];
        let worker_slots = &mut workers[..tasks];
        let maps_ref: &BTreeMap<KsId, Arc<SphereBoxMap>> = maps;
        let batches_ref: &[BatchDesc] = batches;
        let block_slots_ref: &[KsId] = block_slots;
        let g_map_ref: &GMap = g_map.as_ref();
        let mode = psi.sphere();

        let result = engine.with_exec(|exec| -> Result<(), PlanewaveError> {
            let token = exec.token();
            token
                .fork_sized_slots(shares_ref, worker_slots, |task, slot, _child| {
                    let outcome = (|| -> Result<(), PlanewaveError> {
                        if slot.density_buf.len() < needed_density {
                            slot.density_buf.resize(needed_density, T::zero());
                        }
                        slot.density_buf[..needed_density].fill(T::zero());
                        let start = task * batch_total / tasks;
                        let end = (task + 1) * batch_total / tasks;
                        for batch in &batches_ref[start..end] {
                            let slot_index = batch.slot;
                            let id = block_slots_ref[slot_index];
                            let map = maps_ref
                                .get(&id)
                                .ok_or(PlanewaveError::MissingKsId { id })?;
                            let n_g_local = n_g[slot_index];
                            let count = batch.count;
                            let boxes = count.div_ceil(bands_per_box(mode));
                            let needed = box_len * spinor * boxes;
                            if slot.box_buf.len() < needed {
                                slot.box_buf
                                    .resize(needed, Complex::new(T::zero(), T::zero()));
                            }
                            slot.box_buf[..needed].fill(Complex::new(T::zero(), T::zero()));
                            let g_local = g_map_ref.local_slot(id)?;
                            let first = psi_shape[0]
                                * spinor
                                * (batch.local_start + psi_shape[2] * slot_index);
                            fill_boxes(
                                map,
                                &g_local[..n_g_local],
                                box_len,
                                &psi_data[first..],
                                psi_shape[0],
                                spinor * count,
                                &mut slot.box_buf[..needed],
                            );
                            let shape = [dims[0], dims[1], dims[2], spinor, boxes];
                            T::ifftn_in_place(
                                &mut slot.executor,
                                &mut slot.engine,
                                &shape,
                                &mut slot.box_buf[..needed],
                                opts,
                            )?;
                            if mode == GSphere::RealGamma {
                                // |psi_1|^2 and |psi_2|^2 are the squares of the
                                // real and imaginary parts.
                                let bands = &weights[slot_index][batch.local_start..][..count];
                                for (b, pair) in bands.chunks(2).enumerate() {
                                    let w1 = pair[0];
                                    let w2 = pair.get(1).copied().unwrap_or_else(T::zero);
                                    let values = &slot.box_buf[box_len * b..][..box_len];
                                    for (sum, value) in slot.density_buf.iter_mut().zip(values) {
                                        *sum = sum
                                            .add(w1.mul(value.re.mul(value.re)))
                                            .add(w2.mul(value.im.mul(value.im)));
                                    }
                                }
                                continue;
                            }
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
                .map_err(PlanewaveError::ThreadPool)?;
            Ok(())
        });
        result.map_err(PlanewaveError::Tensor)??;
        for worker in self.workers[..tasks].iter_mut() {
            if let Some(error) = worker.err.take() {
                return Err(error);
            }
        }
        let rho_data = rho.host_data_mut().map_err(PlanewaveError::Tensor)?;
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
        self.check_engine_width(engine)?;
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
        let n_slots = block.slots().len();
        if shape_len != 6
            || shape[0] != dims[0]
            || shape[1] != dims[1]
            || shape[2] != dims[2]
            || shape[3] != spinor
            || shape[4] < band_max
            || shape[5] != n_slots
        {
            return Err(PlanewaveError::ShapeMismatch {
                what: "expand_block output shape",
                expected: dims[0] * dims[1] * dims[2] * spinor * band_max * n_slots,
                actual: out.n_elements(),
            });
        }
        let out_data = out.host_data_mut().map_err(PlanewaveError::Tensor)?;
        out_data.fill(Complex::new(T::zero(), T::zero()));
        let worker = &mut self.workers[0];
        let psi_data = block.data_slice();
        let g_max = block.data().shape()[0];
        let band_local_max = block.data().shape()[2];
        let band_out = shape[4];
        for (slot_index, id) in block.slots().iter().enumerate() {
            let map = self
                .maps
                .get(id)
                .ok_or(PlanewaveError::MissingKsId { id: *id })?;
            let g_local = block.g_owner().local_slot(*id)?;
            let n_g_local = block.n_g()[slot_index];
            for band in 0..block.band_local(slot_index) {
                let needed = box_len * spinor;
                if worker.box_buf.len() < needed {
                    worker
                        .box_buf
                        .resize(needed, Complex::new(T::zero(), T::zero()));
                }
                worker.box_buf[..needed].fill(Complex::new(T::zero(), T::zero()));
                fill_boxes(
                    map,
                    &g_local[..n_g_local],
                    box_len,
                    &psi_data[g_max * spinor * (band + band_local_max * slot_index)..],
                    g_max,
                    spinor,
                    &mut worker.box_buf[..needed],
                );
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
        self.check_engine_width(engine)?;
        self.validate_block(block)?;
        let spinor = block.spinor();
        let dims = self.coarse.dims();
        let box_len = self.coarse.len();
        let shape = input.shape();
        let band_max = block.data().shape()[2];
        let n_slots = block.slots().len();
        if shape.len() != 6
            || shape[0] != dims[0]
            || shape[1] != dims[1]
            || shape[2] != dims[2]
            || shape[3] != spinor
            || shape[4] < band_max
            || shape[5] != n_slots
        {
            return Err(PlanewaveError::ShapeMismatch {
                what: "gather_block input shape",
                expected: dims[0] * dims[1] * dims[2] * spinor * band_max * n_slots,
                actual: input.n_elements(),
            });
        }
        let input_data = input.as_slice().map_err(PlanewaveError::Tensor)?;
        let worker = &mut self.workers[0];
        let band_out = shape[4];
        let g_max = block.data().shape()[0];
        let band_local_max = block.data().shape()[2];
        let block_slots = block.slots().to_vec();
        for (slot_index, id) in block_slots.iter().enumerate() {
            let map = self
                .maps
                .get(id)
                .ok_or(PlanewaveError::MissingKsId { id: *id })?;
            let g_local = block.g_owner().local_slot(*id)?.to_vec();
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
                take_boxes(
                    map,
                    &g_local[..n_g_local],
                    box_len,
                    &worker.box_buf[..needed],
                    &mut block_data[g_max * spinor * (band + band_local_max * slot_index)..],
                    g_max,
                    spinor,
                );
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
        .map_err(PlanewaveError::Tensor)?;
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
        let g_data = g.as_slice().map_err(PlanewaveError::Tensor)?;
        let r_data = r.host_data_mut().map_err(PlanewaveError::Tensor)?;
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
            .map_err(PlanewaveError::Tensor)?;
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
        let r_data = r.as_slice().map_err(PlanewaveError::Tensor)?;
        let g_data = g.host_data_mut().map_err(PlanewaveError::Tensor)?;
        let needed = box_len * ncomp;
        for (index, &value) in r_data[..needed].iter().enumerate() {
            self.buf[index] = Complex64::new(value, 0.0);
        }
        let dims = self.box_.dims();
        let shape = [dims[0], dims[1], dims[2], ncomp];
        let write = tensor_write_c64(&shape, &mut self.buf[..needed])?;
        self.executor
            .fftn_in_place(write, &self.fwd, engine)
            .map_err(PlanewaveError::Tensor)?;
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
