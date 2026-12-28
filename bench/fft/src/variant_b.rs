//! Variant (b): full box with pencil-rs `MpiFftPlan`.

use std::sync::Arc;
use std::time::{Duration, Instant};

use mpi::collective::{CommunicatorCollectives, SystemOperation};
use num_complex::Complex64;
use pencil_array::{ExtraShape, MpiTopology, Pencil, PencilArray};
use pencil_fft::{
    CpuEngine as PencilEngine, DistributedLayout, FftNorm, FftnOptions, MpiFftPlan,
    MpiFftRunOptions, MpiFftWorkspace, TransposeMethod,
};
use threadteam::Pool;

use crate::comm::Comm;
use crate::error::FftBenchError;
use crate::layout::{GDistributedLayout, WaveBlockG};
use crate::sphere::{GSphere, LineCounts, SkipMode};
use crate::sphere_map::{SphereMap, WavefunctionMode};
use crate::variant_a::{
    BenchmarkReport, DurationSummary, FftBackendKind, RoundTripTiming, ThreadingMode,
};

/// Configuration for a [`VariantBPlan`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VariantBConfig {
    /// Number of threads used by the local FFT stages.
    pub n_threads: usize,
    /// Number of complex FFT lanes per batch (bands, or band pairs at Γ).
    pub batch_size: usize,
    /// `tenferro-fft` backend (RustFFT or optional FFTW).
    pub backend: FftBackendKind,
    /// Full sphere or real-Γ half sphere with two bands packed per FFT.
    pub mode: WavefunctionMode,
}

impl Default for VariantBConfig {
    fn default() -> Self {
        Self {
            n_threads: 1,
            batch_size: usize::MAX,
            backend: FftBackendKind::RustFft,
            mode: WavefunctionMode::Full,
        }
    }
}

struct PencilBatch {
    n_lanes: usize,
    plan: MpiFftPlan<Complex64, Complex64, 3, 1>,
    workspace: MpiFftWorkspace<Complex64, 3, 1>,
    g_array: PencilArray<Complex64, 3, 1>,
    r_array: PencilArray<Complex64, 3, 1>,
    fwd_send_counts: Vec<usize>,
    fwd_send_displs: Vec<usize>,
    fwd_recv_counts: Vec<usize>,
    fwd_recv_displs: Vec<usize>,
    rev_send_counts: Vec<usize>,
    rev_send_displs: Vec<usize>,
    rev_recv_counts: Vec<usize>,
    rev_recv_displs: Vec<usize>,
    send_buf: Vec<Complex64>,
    recv_buf: Vec<Complex64>,
    z_plus_tmp: Vec<Complex64>,
    z_minus_tmp: Vec<Complex64>,
    fwd_cursors: Vec<usize>,
}

impl PencilBatch {
    fn new(
        topology: Arc<MpiTopology<1>>,
        shape: [usize; 3],
        n_lanes: usize,
        engine: &mut PencilEngine,
    ) -> Result<Self, FftBenchError> {
        let input = Pencil::<3, 1>::new_default(topology, shape)
            .map_err(|e| FftBenchError::Pencil(e.to_string()))?;
        let extra = ExtraShape::new([n_lanes]).map_err(|e| FftBenchError::Pencil(e.to_string()))?;
        let options = FftnOptions::default().norm(FftNorm::Forward);
        let layout = DistributedLayout {
            transpose_method: TransposeMethod::AllToAllv,
            permute_dims: false,
        };
        let plan = MpiFftPlan::<Complex64, Complex64, 3, 1>::fftn(
            input,
            extra.clone(),
            &options,
            layout,
            Ok(engine),
        )
        .map_err(|e| FftBenchError::Pencil(e.to_string()))?;
        let workspace = plan
            .allocate_workspace()
            .map_err(|e| FftBenchError::Pencil(e.to_string()))?;
        let zero = Complex64::new(0.0, 0.0);
        let g_array = PencilArray::from_elem(plan.output_pencil().clone(), extra.clone(), zero)
            .map_err(|e| FftBenchError::Pencil(e.to_string()))?;
        let r_array = PencilArray::from_elem(plan.input_pencil().clone(), extra, zero)
            .map_err(|e| FftBenchError::Pencil(e.to_string()))?;
        Ok(Self {
            n_lanes,
            plan,
            workspace,
            g_array,
            r_array,
            fwd_send_counts: Vec::new(),
            fwd_send_displs: Vec::new(),
            fwd_recv_counts: Vec::new(),
            fwd_recv_displs: Vec::new(),
            rev_send_counts: Vec::new(),
            rev_send_displs: Vec::new(),
            rev_recv_counts: Vec::new(),
            rev_recv_displs: Vec::new(),
            send_buf: Vec::new(),
            recv_buf: Vec::new(),
            z_plus_tmp: Vec::new(),
            z_minus_tmp: Vec::new(),
            fwd_cursors: Vec::new(),
        })
    }

    fn build_exchange(
        &mut self,
        map: &SphereMap,
        g_layout: &GDistributedLayout,
        g_decomp: &GDecompInfo,
    ) -> Result<(), FftBenchError> {
        let nranks = g_layout.nranks();
        let rank = g_layout.rank();
        let n_lanes = self.n_lanes;
        let mut targets = vec![vec![0usize; nranks]; nranks];
        for (src, row) in targets.iter_mut().enumerate() {
            for &canon_idx in g_layout.rank_g_indices(src) {
                let (plus_owner, _) = g_decomp.target(map.plus_box(canon_idx));
                row[plus_owner] += 1;
                if let Some(mb) = map.minus_box(canon_idx) {
                    let (minus_owner, _) = g_decomp.target(mb);
                    row[minus_owner] += 1;
                }
            }
        }

        let mut fwd_send_counts = Vec::with_capacity(nranks);
        let mut fwd_send_displs = Vec::with_capacity(nranks);
        let mut fwd_recv_counts = Vec::with_capacity(nranks);
        let mut fwd_recv_displs = Vec::with_capacity(nranks);
        let mut send_off = 0usize;
        let mut recv_off = 0usize;
        for (&send_targets, recv_row) in targets[rank].iter().zip(targets.iter()) {
            fwd_send_displs.push(send_off);
            let count = n_lanes * send_targets;
            fwd_send_counts.push(count);
            send_off += count;

            fwd_recv_displs.push(recv_off);
            let count = n_lanes * recv_row[rank];
            fwd_recv_counts.push(count);
            recv_off += count;
        }
        let rev_send_counts = fwd_recv_counts.clone();
        let rev_send_displs = fwd_recv_displs.clone();
        let rev_recv_counts = fwd_send_counts.clone();
        let rev_recv_displs = fwd_send_displs.clone();
        let send_len = send_off.max(recv_off);
        let recv_len = recv_off.max(send_off);
        let tmp_len = g_layout.n_g_local() * n_lanes;
        self.fwd_send_counts = fwd_send_counts;
        self.fwd_send_displs = fwd_send_displs.clone();
        self.fwd_recv_counts = fwd_recv_counts;
        self.fwd_recv_displs = fwd_recv_displs;
        self.rev_send_counts = rev_send_counts;
        self.rev_send_displs = rev_send_displs;
        self.rev_recv_counts = rev_recv_counts;
        self.rev_recv_displs = rev_recv_displs;
        self.fwd_cursors = fwd_send_displs;
        self.send_buf = bytemuck::allocation::zeroed_vec(send_len);
        self.recv_buf = bytemuck::allocation::zeroed_vec(recv_len);
        self.z_plus_tmp = bytemuck::allocation::zeroed_vec(tmp_len);
        self.z_minus_tmp = bytemuck::allocation::zeroed_vec(tmp_len);
        Ok(())
    }
}

/// Preallocated plan for variant (b) on one rank.
pub struct VariantBPlan {
    map: SphereMap,
    g_layout: GDistributedLayout,
    config: VariantBConfig,
    engine: PencilEngine,
    n_bands: usize,
    n_lanes_total: usize,
    full_batch_size: usize,
    g_decomp: GDecompInfo,
    local_line_per_lane: [usize; 3],
    v_local: Vec<f64>,
    full_batch: Box<PencilBatch>,
    rem_batch: Option<Box<PencilBatch>>,
}

impl VariantBPlan {
    /// Construct a preallocated variant (b) plan on the given MPI communicator.
    pub fn new<C: mpi::traits::Communicator>(
        world: &C,
        sphere: GSphere,
        g_layout: GDistributedLayout,
        v_real: &[f64],
        config: VariantBConfig,
    ) -> Result<Self, FftBenchError> {
        if config.n_threads == 0 {
            return Err(FftBenchError::InvalidThreadCount(config.n_threads));
        }
        if config.batch_size == 0 {
            return Err(FftBenchError::InvalidBatchSize(config.batch_size));
        }
        let map = SphereMap::new(sphere, config.mode)?;
        let full = map.full();
        let stored = map.stored();
        if v_real.len() != full.box_len() {
            return Err(FftBenchError::PotentialLenMismatch {
                expected: full.box_len(),
                actual: v_real.len(),
            });
        }
        if g_layout.n_g_global() != stored.n_g() {
            return Err(FftBenchError::WavefunctionLenMismatch {
                expected: stored.n_g(),
                actual: g_layout.n_g_global(),
            });
        }
        let nranks = g_layout.nranks();
        let rank = g_layout.rank();
        let world_size = usize::try_from(world.size())
            .map_err(|_| FftBenchError::Mpi("negative world size".into()))?;
        let world_rank = usize::try_from(world.rank())
            .map_err(|_| FftBenchError::Mpi("negative world rank".into()))?;
        if world_size != nranks || world_rank != rank {
            return Err(FftBenchError::CommMismatch {
                expected_rank: rank,
                expected_size: nranks,
                actual_rank: world_rank,
                actual_size: world_size,
            });
        }

        let topology = MpiTopology::<1>::new(world, [nranks])
            .map_err(|e| FftBenchError::Pencil(e.to_string()))?;
        let mut engine =
            agree_result(world, build_pencil_engine(config.n_threads, config.backend))?;

        let [n0, n1, n2] = full.box_dims();
        let n_bands = g_layout.n_bands();
        let n_lanes_total = config.mode.n_lanes(n_bands);
        let full_batch_size = config.batch_size.min(n_lanes_total);
        let mut full_batch = Box::new(agree_result(
            world,
            PencilBatch::new(
                Arc::clone(&topology),
                [n0, n1, n2],
                full_batch_size,
                &mut engine,
            ),
        )?);

        let output_pencil = full_batch.plan.output_pencil().clone();
        let decomp_axis = output_pencil.decomposition()[0].index();
        let global_extent = [n0, n1, n2][decomp_axis];
        let mut decomp_owner = vec![usize::MAX; global_extent];
        let mut decomp_local = vec![usize::MAX; global_extent];
        for c in 0..nranks {
            let r = usize::try_from(
                topology
                    .rank_at([c])
                    .map_err(|e| FftBenchError::Pencil(e.to_string()))?,
            )
            .map_err(|_| FftBenchError::Mpi("negative cartesian rank".into()))?;
            let ranges = output_pencil
                .ranges_at([c])
                .map_err(|e| FftBenchError::Pencil(e.to_string()))?;
            let range = &ranges[decomp_axis];
            for coord in range.clone() {
                decomp_owner[coord] = r;
                decomp_local[coord] = coord - range.start;
            }
        }
        let local_shape = output_pencil.local_shape_logical();
        let g_decomp = GDecompInfo {
            axis: decomp_axis,
            owner: decomp_owner,
            local: decomp_local,
            local_shape,
            spatial_stride: local_shape[0] * local_shape[1] * local_shape[2],
            n0,
            n1,
        };
        full_batch.build_exchange(&map, &g_layout, &g_decomp)?;

        let rem_lanes = n_lanes_total % full_batch_size;
        let rem_batch = if rem_lanes > 0 {
            let mut rem = Box::new(agree_result(
                world,
                PencilBatch::new(Arc::clone(&topology), [n0, n1, n2], rem_lanes, &mut engine),
            )?);
            rem.build_exchange(&map, &g_layout, &g_decomp)?;
            Some(rem)
        } else {
            None
        };

        let input_pencil = full_batch.plan.input_pencil().clone();
        let n2_local = input_pencil.local_shape_logical()[2];
        let n1_local = output_pencil.local_shape_logical()[1];
        let local_line_per_lane = [n1 * n2_local, n0 * n2_local, n0 * n1_local];
        let r2_range = input_pencil.local_ranges()[2].clone();
        let spatial_len = n0 * n1 * n2_local;
        let mut v_local = vec![0.0_f64; spatial_len];
        for i2_local in 0..n2_local {
            let global_i2 = r2_range.start + i2_local;
            for i1 in 0..n1 {
                for i0 in 0..n0 {
                    let global_idx = i0 + n0 * (i1 + n1 * global_i2);
                    let local_idx = i0 + n0 * (i1 + n1 * i2_local);
                    v_local[local_idx] = v_real[global_idx];
                }
            }
        }

        Ok(Self {
            map,
            g_layout,
            config,
            engine,
            n_bands,
            n_lanes_total,
            full_batch_size,
            g_decomp,
            local_line_per_lane,
            v_local,
            full_batch,
            rem_batch,
        })
    }
}

fn agree_result<T, C: mpi::traits::Communicator>(
    world: &C,
    local: Result<T, FftBenchError>,
) -> Result<T, FftBenchError> {
    let ok = u64::from(local.is_ok());
    let mut min_ok = 0u64;
    let mut max_ok = 0u64;
    world.all_reduce_into(&ok, &mut min_ok, SystemOperation::min());
    world.all_reduce_into(&ok, &mut max_ok, SystemOperation::max());
    if min_ok == 1 && max_ok == 1 {
        local
    } else {
        match local {
            Err(err) => Err(err),
            Ok(_) => Err(FftBenchError::Mpi(
                "pencil-rs setup failed on another rank".into(),
            )),
        }
    }
}

fn build_pencil_engine(
    n_threads: usize,
    backend: FftBackendKind,
) -> Result<PencilEngine, FftBenchError> {
    #[allow(unused_mut)]
    let mut use_fftw = false;
    match backend {
        FftBackendKind::RustFft => {}
        #[cfg(feature = "fftw")]
        FftBackendKind::Fftw(_) => use_fftw = true,
    }
    #[allow(unused_mut)]
    let mut engine = if n_threads <= 1 || use_fftw {
        PencilEngine::serial()
    } else {
        let pool = Pool::builder()
            .threads(n_threads)
            .build()
            .map_err(|e| FftBenchError::ThreadPool(e.to_string()))?;
        PencilEngine::new(pool)
    };
    match backend {
        FftBackendKind::RustFft => {}
        #[cfg(feature = "fftw")]
        FftBackendKind::Fftw(planning) => {
            use std::num::NonZeroUsize;
            let planning = match planning {
                tenferro_fft::FftwPlanning::Estimate => pencil_fft::FftwPlanning::Estimate,
                tenferro_fft::FftwPlanning::Measure => pencil_fft::FftwPlanning::Measure,
            };
            let threads = NonZeroUsize::new(n_threads).unwrap_or(NonZeroUsize::MIN);
            let fftw = pencil_fft::Fftw::load(planning, threads)
                .map_err(|e| FftBenchError::Fftw(e.to_string()))?;
            fftw.install(&mut engine);
        }
    }
    Ok(engine)
}

fn box_coords(flat: usize, n0: usize, n1: usize) -> (usize, usize, usize) {
    let i0 = flat % n0;
    let i1 = (flat / n0) % n1;
    let i2 = flat / (n0 * n1);
    (i0, i1, i2)
}

struct GDecompInfo {
    axis: usize,
    owner: Vec<usize>,
    local: Vec<usize>,
    local_shape: [usize; 3],
    spatial_stride: usize,
    n0: usize,
    n1: usize,
}

impl GDecompInfo {
    /// Returns `(owner_rank, local_spatial_index_without_lane)` for a flat box index.
    fn target(&self, flat: usize) -> (usize, usize) {
        let (i0, i1, i2) = box_coords(flat, self.n0, self.n1);
        let mut coords = [i0, i1, i2];
        let global_coord = coords[self.axis];
        let owner = self.owner[global_coord];
        coords[self.axis] = self.local[global_coord];
        let idx = coords[0] + self.local_shape[0] * (coords[1] + self.local_shape[1] * coords[2]);
        (owner, idx)
    }
}

#[allow(clippy::too_many_arguments)]
fn pack_forward_send(
    batch: &mut PencilBatch,
    map: &SphereMap,
    g_layout: &GDistributedLayout,
    g_decomp: &GDecompInfo,
    mode: WavefunctionMode,
    lane_start: usize,
    n_bands: usize,
    n_g_local: usize,
    psi_data: &[Complex64],
) {
    for (cursor, &start) in batch
        .fwd_cursors
        .iter_mut()
        .zip(batch.fwd_send_displs.iter())
    {
        *cursor = start;
    }
    let n_lanes = batch.n_lanes;
    for (lg, &canon_idx) in g_layout.local_g_indices().iter().enumerate() {
        let (d_plus, _) = g_decomp.target(map.plus_box(canon_idx));
        let d_minus = map.minus_box(canon_idx).map(|b| g_decomp.target(b).0);
        let is_origin = map.minus_box(canon_idx).is_none();
        for local_lane in 0..n_lanes {
            let global_lane = lane_start + local_lane;
            let (c0, c1) = match mode {
                WavefunctionMode::Full => (psi_data[global_lane * n_g_local + lg], None),
                WavefunctionMode::RealGamma => {
                    let b0 = 2 * global_lane;
                    let b1 = b0 + 1;
                    let c0 = psi_data[b0 * n_g_local + lg];
                    let c1 = (b1 < n_bands).then(|| psi_data[b1 * n_g_local + lg]);
                    (c0, c1)
                }
            };
            let (z_plus, z_minus) = map.pack_coeff(c0, c1, is_origin);
            let off = &mut batch.fwd_cursors[d_plus];
            batch.send_buf[*off] = z_plus;
            *off += 1;
            if let Some(dm) = d_minus {
                let off = &mut batch.fwd_cursors[dm];
                batch.send_buf[*off] = z_minus.expect("real-gamma non-origin has partner");
                *off += 1;
            }
        }
    }
}

fn unpack_forward_recv(
    batch: &mut PencilBatch,
    map: &SphereMap,
    g_layout: &GDistributedLayout,
    g_decomp: &GDecompInfo,
) {
    let nranks = g_layout.nranks();
    let rank = g_layout.rank();
    let n_lanes = batch.n_lanes;
    let stride = g_decomp.spatial_stride;
    let g_slice = batch.g_array.as_mut_slice();
    g_slice.fill(Complex64::new(0.0, 0.0));
    for src in 0..nranks {
        let mut off = batch.fwd_recv_displs[src];
        for &canon_idx in g_layout.rank_g_indices(src) {
            let (plus_owner, plus_idx) = g_decomp.target(map.plus_box(canon_idx));
            let minus = map.minus_box(canon_idx).map(|b| g_decomp.target(b));
            for local_lane in 0..n_lanes {
                if plus_owner == rank {
                    g_slice[plus_idx + stride * local_lane] = batch.recv_buf[off];
                    off += 1;
                }
                if let Some((mo, mi)) = minus
                    && mo == rank
                {
                    g_slice[mi + stride * local_lane] = batch.recv_buf[off];
                    off += 1;
                }
            }
        }
    }
}

fn pack_reverse_send(
    batch: &mut PencilBatch,
    map: &SphereMap,
    g_layout: &GDistributedLayout,
    g_decomp: &GDecompInfo,
) {
    let nranks = g_layout.nranks();
    let rank = g_layout.rank();
    let n_lanes = batch.n_lanes;
    let stride = g_decomp.spatial_stride;
    let g_slice = batch.g_array.as_slice();
    for dest in 0..nranks {
        let mut off = batch.rev_send_displs[dest];
        for &canon_idx in g_layout.rank_g_indices(dest) {
            let (plus_owner, plus_idx) = g_decomp.target(map.plus_box(canon_idx));
            let minus = map.minus_box(canon_idx).map(|b| g_decomp.target(b));
            for local_lane in 0..n_lanes {
                if plus_owner == rank {
                    batch.send_buf[off] = g_slice[plus_idx + stride * local_lane];
                    off += 1;
                }
                if let Some((mo, mi)) = minus
                    && mo == rank
                {
                    batch.send_buf[off] = g_slice[mi + stride * local_lane];
                    off += 1;
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn unpack_reverse_recv(
    batch: &mut PencilBatch,
    map: &SphereMap,
    g_layout: &GDistributedLayout,
    g_decomp: &GDecompInfo,
    mode: WavefunctionMode,
    lane_start: usize,
    n_bands: usize,
    n_g_local: usize,
    out_data: &mut [Complex64],
) {
    let nranks = g_layout.nranks();
    let n_lanes = batch.n_lanes;
    batch.z_plus_tmp.fill(Complex64::new(0.0, 0.0));
    batch.z_minus_tmp.fill(Complex64::new(0.0, 0.0));
    for src in 0..nranks {
        let mut off = batch.rev_recv_displs[src];
        for (lg, &canon_idx) in g_layout.local_g_indices().iter().enumerate() {
            let plus_owner = g_decomp.target(map.plus_box(canon_idx)).0;
            let minus_owner = map.minus_box(canon_idx).map(|b| g_decomp.target(b).0);
            for local_lane in 0..n_lanes {
                let tmp_idx = lg * n_lanes + local_lane;
                if plus_owner == src {
                    batch.z_plus_tmp[tmp_idx] = batch.recv_buf[off];
                    off += 1;
                }
                if minus_owner == Some(src) {
                    batch.z_minus_tmp[tmp_idx] = batch.recv_buf[off];
                    off += 1;
                }
            }
        }
    }
    for (lg, &canon_idx) in g_layout.local_g_indices().iter().enumerate() {
        let is_origin = map.minus_box(canon_idx).is_none();
        let has_minus = map.minus_box(canon_idx).is_some();
        for local_lane in 0..n_lanes {
            let global_lane = lane_start + local_lane;
            let tmp_idx = lg * n_lanes + local_lane;
            let z_plus = batch.z_plus_tmp[tmp_idx];
            let z_minus = has_minus.then(|| batch.z_minus_tmp[tmp_idx]);
            match mode {
                WavefunctionMode::Full => {
                    out_data[global_lane * n_g_local + lg] = z_plus;
                }
                WavefunctionMode::RealGamma => {
                    let b0 = 2 * global_lane;
                    let b1 = b0 + 1;
                    let has_second = b1 < n_bands;
                    let (c0, c1) = map.unpack_coeff(z_plus, z_minus, is_origin, has_second);
                    out_data[b0 * n_g_local + lg] = c0;
                    if let Some(c1) = c1 {
                        out_data[b1 * n_g_local + lg] = c1;
                    }
                }
            }
        }
    }
}

fn multiply_potential(r_slice: &mut [Complex64], spatial_len: usize, v_local: &[f64]) {
    if spatial_len == 0 {
        return;
    }
    for lane_block in r_slice.chunks_exact_mut(spatial_len) {
        for (cell, &v) in lane_block.iter_mut().zip(v_local.iter()) {
            *cell *= v;
        }
    }
}

fn report_transpose(timing: &Option<pencil_fft::TransformTiming<3>>) -> Duration {
    timing
        .as_ref()
        .map(|t| t.stages.iter().map(|s| s.transpose).sum())
        .unwrap_or(Duration::ZERO)
}

impl VariantBPlan {
    /// Underlying stored sphere (half sphere in real-Γ mode).
    pub fn sphere(&self) -> &GSphere {
        self.map.stored()
    }

    /// Full sphere geometry used for the FFT box and active sticks.
    pub fn full_sphere(&self) -> &GSphere {
        self.map.full()
    }

    /// Common start and end G-distributed layout.
    pub fn g_layout(&self) -> &GDistributedLayout {
        &self.g_layout
    }

    /// Plan configuration.
    pub const fn config(&self) -> VariantBConfig {
        self.config
    }

    /// Exact 1D FFT line counts per axis (one direction, one lane, full box).
    pub fn line_counts(&self) -> LineCounts {
        self.map.line_counts(SkipMode::None)
    }

    /// Number of complex FFT lanes (bands, or band pairs at Γ).
    pub const fn n_lanes(&self) -> usize {
        self.n_lanes_total
    }

    fn validate_call(
        &self,
        comm: &dyn Comm,
        psi: &WaveBlockG,
        out: &mut WaveBlockG,
    ) -> Result<(), FftBenchError> {
        if comm.rank() != self.g_layout.rank() || comm.size() != self.g_layout.nranks() {
            return Err(FftBenchError::CommMismatch {
                expected_rank: self.g_layout.rank(),
                expected_size: self.g_layout.nranks(),
                actual_rank: comm.rank(),
                actual_size: comm.size(),
            });
        }
        let expected = self.g_layout.local_len();
        if psi.as_slice().len() != expected {
            return Err(FftBenchError::WavefunctionLenMismatch {
                expected,
                actual: psi.as_slice().len(),
            });
        }
        if out.as_slice().len() != expected {
            return Err(FftBenchError::WavefunctionLenMismatch {
                expected,
                actual: out.as_slice().len(),
            });
        }
        Ok(())
    }

    /// Execute one complete round trip, returning the timing breakdown.
    pub fn apply_timed(
        &mut self,
        comm: &dyn Comm,
        psi: &WaveBlockG,
        out: &mut WaveBlockG,
    ) -> Result<RoundTripTiming, FftBenchError> {
        let (timing, _) = self.apply_timed_with_line_audit(comm, psi, out)?;
        Ok(timing)
    }

    /// Same as [`Self::apply_timed`], additionally returning the 1D FFT line
    /// audit `[forward, backward][axis]` across all batches on this rank.
    pub fn apply_timed_with_line_audit(
        &mut self,
        comm: &dyn Comm,
        psi: &WaveBlockG,
        out: &mut WaveBlockG,
    ) -> Result<(RoundTripTiming, [[usize; 3]; 2]), FftBenchError> {
        self.validate_call(comm, psi, out)?;
        let total_start = Instant::now();
        let mut transpose_forward = Duration::ZERO;
        let mut local_fft = Duration::ZERO;
        let mut internal_transpose = Duration::ZERO;
        let mut load_imbalance = Duration::ZERO;
        let mut transpose_backward = Duration::ZERO;

        let mode = self.config.mode;
        let n_bands = self.n_bands;
        let n_g_local = self.g_layout.n_g_local();
        let spatial_len = self.v_local.len();
        let mut run = MpiFftRunOptions::default();
        run.timing = true;

        let mut lane_start = 0usize;
        while lane_start < self.n_lanes_total {
            let n_lanes = self.full_batch_size.min(self.n_lanes_total - lane_start);
            let batch: &mut PencilBatch = if n_lanes == self.full_batch_size {
                &mut self.full_batch
            } else {
                self.rem_batch
                    .as_mut()
                    .expect("remainder pencil batch must exist")
            };

            let t_fwd = Instant::now();
            pack_forward_send(
                batch,
                &self.map,
                &self.g_layout,
                &self.g_decomp,
                mode,
                lane_start,
                n_bands,
                n_g_local,
                psi.as_slice(),
            );
            let fwd_send_len: usize = batch.fwd_send_counts.iter().sum();
            let fwd_recv_len: usize = batch.fwd_recv_counts.iter().sum();
            comm.all_to_all_v(
                &batch.send_buf[..fwd_send_len],
                &batch.fwd_send_counts,
                &batch.fwd_send_displs,
                &mut batch.recv_buf[..fwd_recv_len],
                &batch.fwd_recv_counts,
                &batch.fwd_recv_displs,
            )?;
            unpack_forward_recv(batch, &self.map, &self.g_layout, &self.g_decomp);
            transpose_forward += t_fwd.elapsed();

            let t_local = Instant::now();
            let report_inv = batch
                .plan
                .inverse_into(
                    &batch.g_array,
                    &mut batch.r_array,
                    &mut batch.workspace,
                    &run,
                    &mut self.engine,
                )
                .map_err(|e| FftBenchError::Pencil(e.to_string()))?;
            let inv_transpose = report_transpose(&report_inv.timing);
            multiply_potential(batch.r_array.as_mut_slice(), spatial_len, &self.v_local);
            let report_fwd = batch
                .plan
                .forward_into(
                    &batch.r_array,
                    &mut batch.g_array,
                    &mut batch.workspace,
                    &run,
                    &mut self.engine,
                )
                .map_err(|e| FftBenchError::Pencil(e.to_string()))?;
            let fwd_transpose = report_transpose(&report_fwd.timing);
            let pencil_transpose = inv_transpose + fwd_transpose;
            internal_transpose += pencil_transpose;
            local_fft += t_local.elapsed().saturating_sub(pencil_transpose);

            let t_imb = Instant::now();
            comm.barrier()?;
            load_imbalance += t_imb.elapsed();

            let t_bwd = Instant::now();
            pack_reverse_send(batch, &self.map, &self.g_layout, &self.g_decomp);
            let rev_send_len: usize = batch.rev_send_counts.iter().sum();
            let rev_recv_len: usize = batch.rev_recv_counts.iter().sum();
            comm.all_to_all_v(
                &batch.send_buf[..rev_send_len],
                &batch.rev_send_counts,
                &batch.rev_send_displs,
                &mut batch.recv_buf[..rev_recv_len],
                &batch.rev_recv_counts,
                &batch.rev_recv_displs,
            )?;
            unpack_reverse_recv(
                batch,
                &self.map,
                &self.g_layout,
                &self.g_decomp,
                mode,
                lane_start,
                n_bands,
                n_g_local,
                out.as_mut_slice(),
            );
            transpose_backward += t_bwd.elapsed();

            lane_start += n_lanes;
        }

        let local_lines = [
            self.local_line_per_lane[0] * self.n_lanes_total,
            self.local_line_per_lane[1] * self.n_lanes_total,
            self.local_line_per_lane[2] * self.n_lanes_total,
        ];
        let line_counts = [local_lines, local_lines];
        let total = total_start.elapsed();
        Ok((
            RoundTripTiming {
                transpose_forward,
                local_fft,
                internal_transpose,
                load_imbalance,
                transpose_backward,
                total,
            },
            line_counts,
        ))
    }

    /// Run `warmup` untimed iterations and `iters` barrier-synchronized timed
    /// iterations.
    pub fn benchmark(
        &mut self,
        comm: &dyn Comm,
        psi: &WaveBlockG,
        out: &mut WaveBlockG,
        warmup: usize,
        iters: usize,
    ) -> Result<BenchmarkReport, FftBenchError> {
        if iters == 0 {
            return Err(FftBenchError::Cli("iters must be at least 1".into()));
        }
        for _ in 0..warmup {
            self.apply_timed(comm, psi, out)?;
        }
        let mut samples = Vec::with_capacity(iters);
        let mut total_secs = Vec::with_capacity(iters);
        let mut transpose_secs = Vec::with_capacity(iters);
        let mut local_fft_secs = Vec::with_capacity(iters);
        let mut internal_transpose_secs = Vec::with_capacity(iters);
        let mut imbalance_secs = Vec::with_capacity(iters);
        for _ in 0..iters {
            comm.barrier()?;
            let timing = self.apply_timed(comm, psi, out)?;
            let fwd_s = comm.all_reduce_max_f64(timing.transpose_forward.as_secs_f64())?;
            let fft_s = comm.all_reduce_max_f64(timing.local_fft.as_secs_f64())?;
            let itr_s = comm.all_reduce_max_f64(timing.internal_transpose.as_secs_f64())?;
            let imb_s = comm.all_reduce_max_f64(timing.load_imbalance.as_secs_f64())?;
            let bwd_s = comm.all_reduce_max_f64(timing.transpose_backward.as_secs_f64())?;
            let tr_s = comm.all_reduce_max_f64(timing.transpose_total().as_secs_f64())?;
            let tot_s = comm.all_reduce_max_f64(timing.total.as_secs_f64())?;
            samples.push(RoundTripTiming {
                transpose_forward: Duration::from_secs_f64(fwd_s),
                local_fft: Duration::from_secs_f64(fft_s),
                internal_transpose: Duration::from_secs_f64(itr_s),
                load_imbalance: Duration::from_secs_f64(imb_s),
                transpose_backward: Duration::from_secs_f64(bwd_s),
                total: Duration::from_secs_f64(tot_s),
            });
            total_secs.push(tot_s);
            transpose_secs.push(tr_s);
            local_fft_secs.push(fft_s);
            internal_transpose_secs.push(itr_s);
            imbalance_secs.push(imb_s);
        }
        Ok(BenchmarkReport {
            effective_threading: if self.config.n_threads > 1 {
                ThreadingMode::InsideFft
            } else {
                ThreadingMode::OverBands
            },
            line_counts: self.line_counts(),
            total: DurationSummary::from_secs(&total_secs),
            transpose: DurationSummary::from_secs(&transpose_secs),
            local_fft: DurationSummary::from_secs(&local_fft_secs),
            internal_transpose: DurationSummary::from_secs(&internal_transpose_secs),
            load_imbalance: DurationSummary::from_secs(&imbalance_secs),
            samples,
        })
    }
}
