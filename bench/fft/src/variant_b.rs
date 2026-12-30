//! Variant (b): full box with pencil-rs distributed FFT.
//!
//! `InsideFft` uses `pencil_fft::MpiFftPlan` with a multi-threaded engine.
//! `OverBands` keeps the MPI collectives on the calling thread while packing,
//! unpacking, the local unpack of each pencil transpose, and the local axis
//! transforms run on the thread team over band batches.

use std::ops::Range;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use mpi::collective::{CommunicatorCollectives, SystemOperation};
use num_complex::Complex64;
use pencil_array::{
    AllToAllvTransposePlan, ExtraShape, MpiTopology, Pencil, PencilArray, PencilArrayView,
    PencilArrayViewMut, TransposeWorkspace,
};
use pencil_fft::{
    CpuEngine as PencilEngine, DistributedLayout, FftNorm, FftnOptions, MpiFftPlan,
    MpiFftRunOptions, MpiFftWorkspace, TransposeMethod,
};
use tenferro_cpu::CpuEngine as LocalCpuEngine;
use tenferro_fft::{FftExecutor, FftOptions};
use tenferro_tensor::{TypedTensorViewMut, TypedTensorWrite};
use threadteam::{Exec, Pool};

use crate::comm::Comm;
use crate::error::FftBenchError;
use crate::layout::{GDistributedLayout, WaveBlockG};
use crate::sphere::{GSphere, LineCounts, SkipMode};
use crate::sphere_map::{SphereMap, WavefunctionMode};
use crate::variant_a::{
    BenchmarkReport, DurationSummary, FftBackendKind, OverBandsPool, RoundTripTiming,
    ThreadingMode, build_cpu_engine,
};

/// Configuration for a [`VariantBPlan`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VariantBConfig {
    /// Threading strategy inside each rank.
    pub threading: ThreadingMode,
    /// Number of threads available to this rank.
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
            threading: ThreadingMode::OverBands,
            n_threads: 1,
            batch_size: usize::MAX,
            backend: FftBackendKind::RustFft,
            mode: WavefunctionMode::Full,
        }
    }
}

struct ExchangeBuffers {
    n_lanes: usize,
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

impl ExchangeBuffers {
    fn new(n_lanes: usize) -> Self {
        Self {
            n_lanes,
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
        }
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

struct PencilBatch {
    exchange: ExchangeBuffers,
    plan: MpiFftPlan<Complex64, Complex64, 3, 1>,
    workspace: MpiFftWorkspace<Complex64, 3, 1>,
    g_array: PencilArray<Complex64, 3, 1>,
    r_array: PencilArray<Complex64, 3, 1>,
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
            exchange: ExchangeBuffers::new(n_lanes),
            plan,
            workspace,
            g_array,
            r_array,
        })
    }

    fn build_exchange(
        &mut self,
        map: &SphereMap,
        g_layout: &GDistributedLayout,
        g_decomp: &GDecompInfo,
    ) -> Result<(), FftBenchError> {
        self.exchange.build_exchange(map, g_layout, g_decomp)
    }
}

/// Sendable per-batch storage touched by the local over-bands workers.
struct OverBandsBatchBuffers {
    n_lanes: usize,
    g_storage: Vec<Complex64>,
    r_storage: Vec<Complex64>,
}

struct OverBandsBatch {
    lane_start: usize,
    exchange: ExchangeBuffers,
    extra: ExtraShape,
    g_pencil: Arc<Pencil<3, 1>>,
    r_pencil: Arc<Pencil<3, 1>>,
    g_to_r_plan: AllToAllvTransposePlan<3, 1>,
    r_to_g_plan: AllToAllvTransposePlan<3, 1>,
    g_to_r_workspace: TransposeWorkspace<Complex64>,
    r_to_g_workspace: TransposeWorkspace<Complex64>,
}

impl OverBandsBatch {
    fn new(
        g_pencil: Arc<Pencil<3, 1>>,
        r_pencil: Arc<Pencil<3, 1>>,
        lane_start: usize,
        n_lanes: usize,
    ) -> Result<(Self, OverBandsBatchBuffers), FftBenchError> {
        let extra = ExtraShape::new([n_lanes]).map_err(|e| FftBenchError::Pencil(e.to_string()))?;
        let g_len = g_pencil
            .local_len()
            .checked_mul(n_lanes)
            .ok_or_else(|| FftBenchError::Pencil("array length overflow".into()))?;
        let r_len = r_pencil
            .local_len()
            .checked_mul(n_lanes)
            .ok_or_else(|| FftBenchError::Pencil("array length overflow".into()))?;
        let g_to_r_plan =
            AllToAllvTransposePlan::<3, 1>::new(Arc::clone(&g_pencil), Arc::clone(&r_pencil))
                .map_err(|e| FftBenchError::Pencil(e.to_string()))?;
        let r_to_g_plan =
            AllToAllvTransposePlan::<3, 1>::new(Arc::clone(&r_pencil), Arc::clone(&g_pencil))
                .map_err(|e| FftBenchError::Pencil(e.to_string()))?;
        let g_to_r_req = g_to_r_plan
            .workspace_requirements(&extra)
            .map_err(|e| FftBenchError::Pencil(e.to_string()))?;
        let r_to_g_req = r_to_g_plan
            .workspace_requirements(&extra)
            .map_err(|e| FftBenchError::Pencil(e.to_string()))?;
        let batch = Self {
            lane_start,
            exchange: ExchangeBuffers::new(n_lanes),
            extra,
            g_pencil,
            r_pencil,
            g_to_r_plan,
            r_to_g_plan,
            g_to_r_workspace: TransposeWorkspace::from_vecs(
                bytemuck::allocation::zeroed_vec(g_to_r_req.send_len),
                bytemuck::allocation::zeroed_vec(g_to_r_req.receive_len),
            ),
            r_to_g_workspace: TransposeWorkspace::from_vecs(
                bytemuck::allocation::zeroed_vec(r_to_g_req.send_len),
                bytemuck::allocation::zeroed_vec(r_to_g_req.receive_len),
            ),
        };
        let buffers = OverBandsBatchBuffers {
            n_lanes,
            g_storage: bytemuck::allocation::zeroed_vec(g_len),
            r_storage: bytemuck::allocation::zeroed_vec(r_len),
        };
        Ok((batch, buffers))
    }

    fn build_exchange(
        &mut self,
        map: &SphereMap,
        g_layout: &GDistributedLayout,
        g_decomp: &GDecompInfo,
    ) -> Result<(), FftBenchError> {
        self.exchange.build_exchange(map, g_layout, g_decomp)
    }

    fn transpose_g_to_r(
        &mut self,
        buffers: &mut OverBandsBatchBuffers,
        exec: Exec<'_>,
    ) -> Result<Duration, FftBenchError> {
        let Self {
            extra,
            g_pencil,
            r_pencil,
            g_to_r_plan,
            g_to_r_workspace,
            ..
        } = self;
        let src = PencilArrayView::from_slice(g_pencil, extra, &buffers.g_storage)
            .map_err(|e| FftBenchError::Pencil(e.to_string()))?;
        let dst = PencilArrayViewMut::from_slice_mut(r_pencil, extra, &mut buffers.r_storage)
            .map_err(|e| FftBenchError::Pencil(e.to_string()))?;
        let timing = g_to_r_plan
            .execute_views_with_timing_and_exec(src, dst, g_to_r_workspace, exec)
            .map_err(|e| FftBenchError::Pencil(e.to_string()))?;
        Ok(timing.total)
    }

    fn transpose_r_to_g(
        &mut self,
        buffers: &mut OverBandsBatchBuffers,
        exec: Exec<'_>,
    ) -> Result<Duration, FftBenchError> {
        let Self {
            extra,
            g_pencil,
            r_pencil,
            r_to_g_plan,
            r_to_g_workspace,
            ..
        } = self;
        let src = PencilArrayView::from_slice(r_pencil, extra, &buffers.r_storage)
            .map_err(|e| FftBenchError::Pencil(e.to_string()))?;
        let dst = PencilArrayViewMut::from_slice_mut(g_pencil, extra, &mut buffers.g_storage)
            .map_err(|e| FftBenchError::Pencil(e.to_string()))?;
        let timing = r_to_g_plan
            .execute_views_with_timing_and_exec(src, dst, r_to_g_workspace, exec)
            .map_err(|e| FftBenchError::Pencil(e.to_string()))?;
        Ok(timing.total)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LocalOp {
    Touch,
    InverseG,
    MiddleR,
    ForwardG,
}

struct OverBandsWorker {
    engine: LocalCpuEngine,
    executor: FftExecutor,
    range: Range<usize>,
}

struct OverBandsState {
    pool: Option<OverBandsPool>,
    shares: Vec<usize>,
    g_dims: [usize; 3],
    r_dims: [usize; 3],
}

enum PlanBatches {
    InsideFft {
        engine: Box<PencilEngine>,
        full_batch: Box<PencilBatch>,
        rem_batch: Option<Box<PencilBatch>>,
    },
    OverBands {
        batches: Vec<OverBandsBatch>,
        buffers: Vec<OverBandsBatchBuffers>,
        workers: Vec<OverBandsWorker>,
        state: Box<OverBandsState>,
    },
}

/// Preallocated plan for variant (b) on one rank.
pub struct VariantBPlan {
    map: SphereMap,
    g_layout: GDistributedLayout,
    config: VariantBConfig,
    effective_threading: ThreadingMode,
    n_bands: usize,
    n_lanes_total: usize,
    full_batch_size: usize,
    g_decomp: GDecompInfo,
    local_line_per_lane: [usize; 3],
    v_local: Vec<f64>,
    batches: PlanBatches,
}

fn compute_g_decomp(
    output_pencil: &Pencil<3, 1>,
    nranks: usize,
    [n0, n1, n2]: [usize; 3],
) -> Result<GDecompInfo, FftBenchError> {
    let topology = output_pencil.topology();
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
    Ok(GDecompInfo {
        axis: decomp_axis,
        owner: decomp_owner,
        local: decomp_local,
        local_shape,
        spatial_stride: local_shape[0] * local_shape[1] * local_shape[2],
        n0,
        n1,
    })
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

        let [n0, n1, n2] = full.box_dims();
        let n_bands = g_layout.n_bands();
        let n_lanes_total = config.mode.n_lanes(n_bands);
        let effective_threading = match config.threading {
            ThreadingMode::OverBands => ThreadingMode::OverBands,
            ThreadingMode::InsideFft => ThreadingMode::InsideFft,
            ThreadingMode::Auto => {
                if n_lanes_total >= config.n_threads {
                    ThreadingMode::OverBands
                } else {
                    ThreadingMode::InsideFft
                }
            }
        };
        let full_batch_size = config.batch_size.min(n_lanes_total);
        let mut over_band_pencils: Option<(Arc<Pencil<3, 1>>, Arc<Pencil<3, 1>>)> = None;

        let mut batches = if effective_threading == ThreadingMode::InsideFft {
            let topology = MpiTopology::<1>::new(world, [nranks])
                .map_err(|e| FftBenchError::Pencil(e.to_string()))?;
            let mut engine =
                agree_result(world, build_pencil_engine(config.n_threads, config.backend))?;
            let mut full_batch = Box::new(agree_result(
                world,
                PencilBatch::new(
                    Arc::clone(&topology),
                    [n0, n1, n2],
                    full_batch_size,
                    &mut engine,
                ),
            )?);
            let g_decomp = compute_g_decomp(full_batch.plan.output_pencil(), nranks, [n0, n1, n2])?;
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
            PlanBatches::InsideFft {
                engine: Box::new(engine),
                full_batch,
                rem_batch,
            }
        } else {
            let topology = MpiTopology::<1>::new(world, [nranks])
                .map_err(|e| FftBenchError::Pencil(e.to_string()))?;
            let r_pencil = Pencil::<3, 1>::new(Arc::clone(&topology), [n0, n1, n2], [2])
                .map_err(|e| FftBenchError::Pencil(e.to_string()))?;
            let g_pencil = Pencil::<3, 1>::new(Arc::clone(&topology), [n0, n1, n2], [1])
                .map_err(|e| FftBenchError::Pencil(e.to_string()))?;
            let active_workers = config.n_threads.min(n_lanes_total.max(1));
            let pool = if active_workers > 1 {
                Some(agree_result(
                    world,
                    OverBandsPool::build(active_workers, nranks == 1),
                )?)
            } else {
                None
            };
            let base_lanes = n_lanes_total / active_workers;
            let rem_lanes = n_lanes_total % active_workers;
            let mut batches = Vec::new();
            let mut buffers = Vec::new();
            let mut workers = Vec::with_capacity(active_workers);
            let mut lane_start = 0usize;
            for w in 0..active_workers {
                let worker_lanes = base_lanes + usize::from(w < rem_lanes);
                let worker_lane_start = lane_start;
                let worker_lane_end = worker_lane_start + worker_lanes;
                let range_start = batches.len();
                let mut local_lane_start = worker_lane_start;
                while local_lane_start < worker_lane_end {
                    let n_lanes = config.batch_size.min(worker_lane_end - local_lane_start);
                    let (batch, batch_buffers) = agree_result(
                        world,
                        OverBandsBatch::new(
                            Arc::clone(&g_pencil),
                            Arc::clone(&r_pencil),
                            local_lane_start,
                            n_lanes,
                        ),
                    )?;
                    batches.push(batch);
                    buffers.push(batch_buffers);
                    local_lane_start += n_lanes;
                }
                let engine = agree_result(world, build_cpu_engine(1, config.backend, nranks == 1))?;
                workers.push(OverBandsWorker {
                    engine,
                    executor: FftExecutor::default(),
                    range: range_start..batches.len(),
                });
                lane_start = worker_lane_end;
            }
            let g_decomp = compute_g_decomp(&g_pencil, nranks, [n0, n1, n2])?;
            for batch in &mut batches {
                batch.build_exchange(&map, &g_layout, &g_decomp)?;
            }
            over_band_pencils = Some((r_pencil.clone(), g_pencil.clone()));
            PlanBatches::OverBands {
                batches,
                buffers,
                workers,
                state: Box::new(OverBandsState {
                    pool,
                    shares: vec![1usize; active_workers],
                    g_dims: g_pencil.local_shape_logical(),
                    r_dims: r_pencil.local_shape_logical(),
                }),
            }
        };

        let (input_pencil, output_pencil) = match &batches {
            PlanBatches::InsideFft { full_batch, .. } => (
                full_batch.plan.input_pencil().clone(),
                full_batch.plan.output_pencil().clone(),
            ),
            PlanBatches::OverBands { .. } => over_band_pencils
                .clone()
                .expect("over-bands pencils are constructed"),
        };
        let g_decomp = compute_g_decomp(&output_pencil, nranks, [n0, n1, n2])?;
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

        if let PlanBatches::OverBands {
            workers,
            buffers,
            state,
            ..
        } = &mut batches
        {
            // First-touch worker storage on the threads that use it.
            agree_result(
                world,
                run_over_bands_local(LocalOp::Touch, state, workers, buffers, &[], 0),
            )?;
        }

        Ok(Self {
            map,
            g_layout,
            config,
            effective_threading,
            n_bands,
            n_lanes_total,
            full_batch_size,
            g_decomp,
            local_line_per_lane,
            v_local,
            batches,
        })
    }
}

fn transform_lanes(
    storage: &mut [Complex64],
    dims3: [usize; 3],
    n_lanes: usize,
    axis: usize,
    forward: bool,
    executor: &mut FftExecutor,
    engine: &mut LocalCpuEngine,
) -> Result<(), FftBenchError> {
    let [d0, d1, d2] = dims3;
    let dims = [d0, d1, d2, n_lanes];
    let strides = [1, d0 as isize, (d0 * d1) as isize, (d0 * d1 * d2) as isize];
    let view = TypedTensorViewMut::from_slice(dims, strides, 0, storage)?;
    let opts = FftOptions::default()
        .axis(axis as isize)
        .norm(tenferro_fft::FftNorm::Forward);
    if forward {
        executor.fft_in_place(
            TypedTensorWrite::from_view(view).into_tensor_write(),
            &opts,
            engine,
        )?;
    } else {
        executor.ifft_in_place(
            TypedTensorWrite::from_view(view).into_tensor_write(),
            &opts,
            engine,
        )?;
    }
    Ok(())
}

struct OverBandsLocalSlot<'a> {
    engine: &'a mut LocalCpuEngine,
    executor: &'a mut FftExecutor,
    buffers: &'a mut [OverBandsBatchBuffers],
    error: Option<FftBenchError>,
}

/// Maximum number of over-bands workers whose local slots are kept on the
/// stack without heap allocation. Larger teams fall back to a `Vec`.
const MAX_STACK_SLOTS: usize = 256;

fn execute_local_op(
    slot: &mut OverBandsLocalSlot<'_>,
    op: LocalOp,
    g_dims: [usize; 3],
    r_dims: [usize; 3],
    v_local: &[f64],
    spatial_len: usize,
) -> Result<(), FftBenchError> {
    let OverBandsLocalSlot {
        engine,
        executor,
        buffers,
        ..
    } = slot;
    for batch in buffers.iter_mut() {
        let n_lanes = batch.n_lanes;
        let g = &mut batch.g_storage[..];
        let r = &mut batch.r_storage[..];
        match op {
            LocalOp::Touch => {
                g.fill(Complex64::new(0.0, 0.0));
                r.fill(Complex64::new(0.0, 0.0));
            }
            LocalOp::InverseG => {
                transform_lanes(g, g_dims, n_lanes, 2, false, executor, engine)?;
            }
            LocalOp::MiddleR => {
                transform_lanes(r, r_dims, n_lanes, 1, false, executor, engine)?;
                transform_lanes(r, r_dims, n_lanes, 0, false, executor, engine)?;
                multiply_potential(r, spatial_len, v_local);
                transform_lanes(r, r_dims, n_lanes, 0, true, executor, engine)?;
                transform_lanes(r, r_dims, n_lanes, 1, true, executor, engine)?;
            }
            LocalOp::ForwardG => {
                transform_lanes(g, g_dims, n_lanes, 2, true, executor, engine)?;
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_local_slots(
    pool: &mut Option<OverBandsPool>,
    shares: &[usize],
    slots: &mut [Option<OverBandsLocalSlot<'_>>],
    op: LocalOp,
    g_dims: [usize; 3],
    r_dims: [usize; 3],
    v_local: &[f64],
    spatial_len: usize,
) -> Result<(), FftBenchError> {
    if let Some(pool) = pool
        && slots.len() > 1
    {
        let shares = &shares[..slots.len()];
        pool.with_exec(slots.len(), |exec| {
            exec.fork_sized_slots(shares, slots, |_, slot, _| {
                let slot = slot.as_mut().expect("local slot initialized");
                if let Err(err) = execute_local_op(slot, op, g_dims, r_dims, v_local, spatial_len) {
                    slot.error = Some(err);
                }
            })
            .map_err(|e| FftBenchError::ThreadPool(e.to_string()))
        })??;
        for slot in slots.iter_mut() {
            let slot = slot.as_mut().expect("local slot initialized");
            if let Some(err) = slot.error.take() {
                return Err(err);
            }
        }
    } else {
        for slot in slots.iter_mut() {
            let slot = slot.as_mut().expect("local slot initialized");
            execute_local_op(slot, op, g_dims, r_dims, v_local, spatial_len)?;
        }
    }
    Ok(())
}

fn run_over_bands_local(
    op: LocalOp,
    state: &mut OverBandsState,
    workers: &mut [OverBandsWorker],
    buffers: &mut [OverBandsBatchBuffers],
    v_local: &[f64],
    spatial_len: usize,
) -> Result<(), FftBenchError> {
    let OverBandsState {
        pool,
        shares,
        g_dims,
        r_dims,
    } = state;
    let g_dims = *g_dims;
    let r_dims = *r_dims;
    let n_workers = workers.len();
    let mut rest = buffers;
    if n_workers <= MAX_STACK_SLOTS {
        let mut slots: [Option<OverBandsLocalSlot<'_>>; MAX_STACK_SLOTS] =
            std::array::from_fn(|_| None);
        for (slot, worker) in slots.iter_mut().zip(workers.iter_mut()) {
            let (head, tail) = rest.split_at_mut(worker.range.len());
            rest = tail;
            *slot = Some(OverBandsLocalSlot {
                engine: &mut worker.engine,
                executor: &mut worker.executor,
                buffers: head,
                error: None,
            });
        }
        run_local_slots(
            pool,
            shares,
            &mut slots[..n_workers],
            op,
            g_dims,
            r_dims,
            v_local,
            spatial_len,
        )
    } else {
        let mut slots: Vec<Option<OverBandsLocalSlot<'_>>> = Vec::with_capacity(n_workers);
        for worker in workers.iter_mut() {
            let (head, tail) = rest.split_at_mut(worker.range.len());
            rest = tail;
            slots.push(Some(OverBandsLocalSlot {
                engine: &mut worker.engine,
                executor: &mut worker.executor,
                buffers: head,
                error: None,
            }));
        }
        run_local_slots(
            pool,
            shares,
            &mut slots,
            op,
            g_dims,
            r_dims,
            v_local,
            spatial_len,
        )
    }
}

/// Element range in a band-major output buffer for `n_lanes` lanes starting
/// at `lane_start` (two bands per lane in real-Γ mode, clipped to `n_bands`).
fn out_element_range(
    mode: WavefunctionMode,
    lane_start: usize,
    n_lanes: usize,
    n_bands: usize,
    n_g_local: usize,
) -> Range<usize> {
    let (band_start, band_end) = match mode {
        WavefunctionMode::Full => (lane_start, lane_start + n_lanes),
        WavefunctionMode::RealGamma => (2 * lane_start, (2 * (lane_start + n_lanes)).min(n_bands)),
    };
    band_start * n_g_local..band_end * n_g_local
}

struct BatchIoSlot<'a> {
    lane_start: usize,
    exchange: &'a mut ExchangeBuffers,
    buffers: &'a mut OverBandsBatchBuffers,
    out: &'a mut [Complex64],
}

/// Run `f` over disjoint per-batch I/O on the over-bands thread team.
/// `out_data` is partitioned by each batch's lane range when non-empty;
/// callers that do not write an output buffer pass an empty slice.
#[allow(clippy::too_many_arguments)]
fn run_batch_groups(
    state: &mut OverBandsState,
    batches: &mut [OverBandsBatch],
    buffers: &mut [OverBandsBatchBuffers],
    out_data: &mut [Complex64],
    mode: WavefunctionMode,
    n_bands: usize,
    n_g_local: usize,
    f: impl Fn(usize, &mut ExchangeBuffers, &mut OverBandsBatchBuffers, &mut [Complex64]) + Sync,
) -> Result<(), FftBenchError> {
    debug_assert_eq!(batches.len(), buffers.len());
    let OverBandsState { pool, shares, .. } = state;
    let has_out = !out_data.is_empty();
    let active_workers = shares.len();
    let mut rest_batches = batches;
    let mut rest_buffers = buffers;
    let mut rest_out = out_data;
    while !rest_batches.is_empty() {
        let chunk_len = rest_batches.len().min(MAX_STACK_SLOTS);
        let (chunk_batches, tail_batches) = rest_batches.split_at_mut(chunk_len);
        let (chunk_buffers, tail_buffers) = rest_buffers.split_at_mut(chunk_len);
        let mut slots: [Option<BatchIoSlot<'_>>; MAX_STACK_SLOTS] = std::array::from_fn(|_| None);
        for (i, (batch, batch_buffers)) in chunk_batches
            .iter_mut()
            .zip(chunk_buffers.iter_mut())
            .enumerate()
        {
            let out_len = if has_out {
                out_element_range(
                    mode,
                    batch.lane_start,
                    batch.exchange.n_lanes,
                    n_bands,
                    n_g_local,
                )
                .len()
            } else {
                0
            };
            let (out, tail_out) = rest_out.split_at_mut(out_len);
            rest_out = tail_out;
            slots[i] = Some(BatchIoSlot {
                lane_start: batch.lane_start,
                exchange: &mut batch.exchange,
                buffers: batch_buffers,
                out,
            });
        }
        let jobs = active_workers.min(chunk_len);
        if let Some(pool) = pool
            && jobs > 1
        {
            let slot_iter = Mutex::new(slots[..chunk_len].iter_mut());
            pool.with_exec(jobs, |exec| {
                exec.fork(jobs, |_, _| {
                    loop {
                        let next = {
                            let mut guard = slot_iter.lock().unwrap();
                            guard.next()
                        };
                        let Some(slot) = next else { break };
                        let slot = slot.as_mut().expect("batch I/O slot initialized");
                        f(slot.lane_start, slot.exchange, slot.buffers, slot.out);
                    }
                });
            })?;
        } else {
            for slot in slots[..chunk_len].iter_mut() {
                let slot = slot.as_mut().expect("batch I/O slot initialized");
                f(slot.lane_start, slot.exchange, slot.buffers, slot.out);
            }
        }
        rest_batches = tail_batches;
        rest_buffers = tail_buffers;
    }
    Ok(())
}

/// Execute the per-batch pencil transpose collectively on the calling thread,
/// lending the over-bands team to its local unpack.
fn transpose_over_bands(
    state: &mut OverBandsState,
    batches: &mut [OverBandsBatch],
    buffers: &mut [OverBandsBatchBuffers],
    g_to_r: bool,
) -> Result<Duration, FftBenchError> {
    let OverBandsState { pool, shares, .. } = state;
    if let Some(pool) = pool {
        let width = shares.len();
        pool.with_exec(width, |mut exec| -> Result<Duration, FftBenchError> {
            let mut total = Duration::ZERO;
            for (batch, batch_buffers) in batches.iter_mut().zip(buffers.iter_mut()) {
                total += if g_to_r {
                    batch.transpose_g_to_r(batch_buffers, exec.reborrow())?
                } else {
                    batch.transpose_r_to_g(batch_buffers, exec.reborrow())?
                };
            }
            Ok(total)
        })?
    } else {
        let mut total = Duration::ZERO;
        for (batch, batch_buffers) in batches.iter_mut().zip(buffers.iter_mut()) {
            total += if g_to_r {
                batch.transpose_g_to_r(batch_buffers, Exec::serial())?
            } else {
                batch.transpose_r_to_g(batch_buffers, Exec::serial())?
            };
        }
        Ok(total)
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
    exchange: &mut ExchangeBuffers,
    map: &SphereMap,
    g_layout: &GDistributedLayout,
    g_decomp: &GDecompInfo,
    mode: WavefunctionMode,
    lane_start: usize,
    n_bands: usize,
    n_g_local: usize,
    psi_data: &[Complex64],
) {
    for (cursor, &start) in exchange
        .fwd_cursors
        .iter_mut()
        .zip(exchange.fwd_send_displs.iter())
    {
        *cursor = start;
    }
    let n_lanes = exchange.n_lanes;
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
            let off = &mut exchange.fwd_cursors[d_plus];
            exchange.send_buf[*off] = z_plus;
            *off += 1;
            if let Some(dm) = d_minus {
                let off = &mut exchange.fwd_cursors[dm];
                exchange.send_buf[*off] = z_minus.expect("real-gamma non-origin has partner");
                *off += 1;
            }
        }
    }
}

fn unpack_forward_recv(
    exchange: &mut ExchangeBuffers,
    g_slice: &mut [Complex64],
    map: &SphereMap,
    g_layout: &GDistributedLayout,
    g_decomp: &GDecompInfo,
) {
    let nranks = g_layout.nranks();
    let rank = g_layout.rank();
    let n_lanes = exchange.n_lanes;
    let stride = g_decomp.spatial_stride;
    g_slice.fill(Complex64::new(0.0, 0.0));
    for src in 0..nranks {
        let mut off = exchange.fwd_recv_displs[src];
        for &canon_idx in g_layout.rank_g_indices(src) {
            let (plus_owner, plus_idx) = g_decomp.target(map.plus_box(canon_idx));
            let minus = map.minus_box(canon_idx).map(|b| g_decomp.target(b));
            for local_lane in 0..n_lanes {
                if plus_owner == rank {
                    g_slice[plus_idx + stride * local_lane] = exchange.recv_buf[off];
                    off += 1;
                }
                if let Some((mo, mi)) = minus
                    && mo == rank
                {
                    g_slice[mi + stride * local_lane] = exchange.recv_buf[off];
                    off += 1;
                }
            }
        }
    }
}

fn pack_reverse_send(
    exchange: &mut ExchangeBuffers,
    g_slice: &[Complex64],
    map: &SphereMap,
    g_layout: &GDistributedLayout,
    g_decomp: &GDecompInfo,
) {
    let nranks = g_layout.nranks();
    let rank = g_layout.rank();
    let n_lanes = exchange.n_lanes;
    let stride = g_decomp.spatial_stride;
    for dest in 0..nranks {
        let mut off = exchange.rev_send_displs[dest];
        for &canon_idx in g_layout.rank_g_indices(dest) {
            let (plus_owner, plus_idx) = g_decomp.target(map.plus_box(canon_idx));
            let minus = map.minus_box(canon_idx).map(|b| g_decomp.target(b));
            for local_lane in 0..n_lanes {
                if plus_owner == rank {
                    exchange.send_buf[off] = g_slice[plus_idx + stride * local_lane];
                    off += 1;
                }
                if let Some((mo, mi)) = minus
                    && mo == rank
                {
                    exchange.send_buf[off] = g_slice[mi + stride * local_lane];
                    off += 1;
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn unpack_reverse_recv(
    exchange: &mut ExchangeBuffers,
    out_data: &mut [Complex64],
    map: &SphereMap,
    g_layout: &GDistributedLayout,
    g_decomp: &GDecompInfo,
    mode: WavefunctionMode,
    n_g_local: usize,
) {
    let nranks = g_layout.nranks();
    let n_lanes = exchange.n_lanes;
    exchange.z_plus_tmp.fill(Complex64::new(0.0, 0.0));
    exchange.z_minus_tmp.fill(Complex64::new(0.0, 0.0));
    for src in 0..nranks {
        let mut off = exchange.rev_recv_displs[src];
        for (lg, &canon_idx) in g_layout.local_g_indices().iter().enumerate() {
            let plus_owner = g_decomp.target(map.plus_box(canon_idx)).0;
            let minus_owner = map.minus_box(canon_idx).map(|b| g_decomp.target(b).0);
            for local_lane in 0..n_lanes {
                let tmp_idx = lg * n_lanes + local_lane;
                if plus_owner == src {
                    exchange.z_plus_tmp[tmp_idx] = exchange.recv_buf[off];
                    off += 1;
                }
                if minus_owner == Some(src) {
                    exchange.z_minus_tmp[tmp_idx] = exchange.recv_buf[off];
                    off += 1;
                }
            }
        }
    }
    for (lg, &canon_idx) in g_layout.local_g_indices().iter().enumerate() {
        let is_origin = map.minus_box(canon_idx).is_none();
        let has_minus = map.minus_box(canon_idx).is_some();
        for local_lane in 0..n_lanes {
            let tmp_idx = lg * n_lanes + local_lane;
            let z_plus = exchange.z_plus_tmp[tmp_idx];
            let z_minus = has_minus.then(|| exchange.z_minus_tmp[tmp_idx]);
            match mode {
                WavefunctionMode::Full => {
                    out_data[local_lane * n_g_local + lg] = z_plus;
                }
                WavefunctionMode::RealGamma => {
                    let b0 = 2 * local_lane;
                    let b1 = b0 + 1;
                    let has_second = (b1 + 1) * n_g_local <= out_data.len();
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

    /// Effective threading mode after resolving [`ThreadingMode::Auto`].
    pub const fn effective_threading(&self) -> ThreadingMode {
        self.effective_threading
    }

    /// Engine owning the over-bands worker team, if one was reserved.
    /// Other computations can reuse it so the rank has one team instead of
    /// building a second pool.
    pub fn shared_engine_mut(&mut self) -> Option<&mut tenferro_cpu::CpuEngine> {
        match &mut self.batches {
            PlanBatches::OverBands { state, .. } => match state.pool.as_mut()? {
                OverBandsPool::Engine(engine) => Some(engine),
                OverBandsPool::Pool(_) => None,
            },
            PlanBatches::InsideFft { .. } => None,
        }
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
        match self.effective_threading {
            ThreadingMode::OverBands => self.apply_over_bands(comm, psi, out),
            ThreadingMode::InsideFft => self.apply_inside_fft(comm, psi, out),
            ThreadingMode::Auto => unreachable!("resolved at plan construction"),
        }
    }

    fn apply_inside_fft(
        &mut self,
        comm: &dyn Comm,
        psi: &WaveBlockG,
        out: &mut WaveBlockG,
    ) -> Result<(RoundTripTiming, [[usize; 3]; 2]), FftBenchError> {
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
        let n_lanes_total = self.n_lanes_total;
        let full_batch_size = self.full_batch_size;
        let local_line_per_lane = self.local_line_per_lane;
        let mut run = MpiFftRunOptions::default();
        run.timing = true;

        let PlanBatches::InsideFft {
            engine,
            full_batch,
            rem_batch,
        } = &mut self.batches
        else {
            unreachable!("inside-fft plan has inside-fft batches");
        };
        let map = &self.map;
        let g_layout = &self.g_layout;
        let g_decomp = &self.g_decomp;
        let v_local = &self.v_local;

        let mut lane_start = 0usize;
        while lane_start < n_lanes_total {
            let n_lanes = full_batch_size.min(n_lanes_total - lane_start);
            let batch: &mut PencilBatch = if n_lanes == full_batch_size {
                full_batch
            } else {
                rem_batch
                    .as_mut()
                    .expect("remainder pencil batch must exist")
            };

            let t_fwd = Instant::now();
            pack_forward_send(
                &mut batch.exchange,
                map,
                g_layout,
                g_decomp,
                mode,
                lane_start,
                n_bands,
                n_g_local,
                psi.as_slice(),
            );
            let fwd_send_len: usize = batch.exchange.fwd_send_counts.iter().sum();
            let fwd_recv_len: usize = batch.exchange.fwd_recv_counts.iter().sum();
            comm.all_to_all_v(
                &batch.exchange.send_buf[..fwd_send_len],
                &batch.exchange.fwd_send_counts,
                &batch.exchange.fwd_send_displs,
                &mut batch.exchange.recv_buf[..fwd_recv_len],
                &batch.exchange.fwd_recv_counts,
                &batch.exchange.fwd_recv_displs,
            )?;
            {
                let mut g_view = batch.g_array.view_mut();
                unpack_forward_recv(
                    &mut batch.exchange,
                    g_view.as_mut_slice(),
                    map,
                    g_layout,
                    g_decomp,
                );
            }
            transpose_forward += t_fwd.elapsed();

            let t_local = Instant::now();
            let report_inv = batch
                .plan
                .inverse_into(
                    &batch.g_array,
                    &mut batch.r_array,
                    &mut batch.workspace,
                    &run,
                    engine,
                )
                .map_err(|e| FftBenchError::Pencil(e.to_string()))?;
            let inv_transpose = report_transpose(&report_inv.timing);
            {
                let mut r_view = batch.r_array.view_mut();
                multiply_potential(r_view.as_mut_slice(), spatial_len, v_local);
            }
            let report_fwd = batch
                .plan
                .forward_into(
                    &batch.r_array,
                    &mut batch.g_array,
                    &mut batch.workspace,
                    &run,
                    engine,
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
            pack_reverse_send(
                &mut batch.exchange,
                batch.g_array.as_slice(),
                map,
                g_layout,
                g_decomp,
            );
            let rev_send_len: usize = batch.exchange.rev_send_counts.iter().sum();
            let rev_recv_len: usize = batch.exchange.rev_recv_counts.iter().sum();
            comm.all_to_all_v(
                &batch.exchange.send_buf[..rev_send_len],
                &batch.exchange.rev_send_counts,
                &batch.exchange.rev_send_displs,
                &mut batch.exchange.recv_buf[..rev_recv_len],
                &batch.exchange.rev_recv_counts,
                &batch.exchange.rev_recv_displs,
            )?;
            let out_range = out_element_range(mode, lane_start, n_lanes, n_bands, n_g_local);
            unpack_reverse_recv(
                &mut batch.exchange,
                &mut out.as_mut_slice()[out_range],
                map,
                g_layout,
                g_decomp,
                mode,
                n_g_local,
            );
            transpose_backward += t_bwd.elapsed();

            lane_start += n_lanes;
        }

        let local_lines = [
            local_line_per_lane[0] * n_lanes_total,
            local_line_per_lane[1] * n_lanes_total,
            local_line_per_lane[2] * n_lanes_total,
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

    fn apply_over_bands(
        &mut self,
        comm: &dyn Comm,
        psi: &WaveBlockG,
        out: &mut WaveBlockG,
    ) -> Result<(RoundTripTiming, [[usize; 3]; 2]), FftBenchError> {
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
        let n_lanes_total = self.n_lanes_total;
        let local_line_per_lane = self.local_line_per_lane;
        let map = &self.map;
        let g_layout = &self.g_layout;
        let g_decomp = &self.g_decomp;
        let v_local = &self.v_local;
        let PlanBatches::OverBands {
            batches,
            buffers,
            workers,
            state,
        } = &mut self.batches
        else {
            unreachable!("over-bands plan has over-bands batches");
        };

        let t_fwd = Instant::now();
        run_batch_groups(
            state,
            batches,
            buffers,
            &mut [],
            mode,
            n_bands,
            n_g_local,
            |lane_start, exchange, _buffers, _out| {
                pack_forward_send(
                    exchange,
                    map,
                    g_layout,
                    g_decomp,
                    mode,
                    lane_start,
                    n_bands,
                    n_g_local,
                    psi.as_slice(),
                );
            },
        )?;
        for batch in batches.iter_mut() {
            let fwd_send_len: usize = batch.exchange.fwd_send_counts.iter().sum();
            let fwd_recv_len: usize = batch.exchange.fwd_recv_counts.iter().sum();
            comm.all_to_all_v(
                &batch.exchange.send_buf[..fwd_send_len],
                &batch.exchange.fwd_send_counts,
                &batch.exchange.fwd_send_displs,
                &mut batch.exchange.recv_buf[..fwd_recv_len],
                &batch.exchange.fwd_recv_counts,
                &batch.exchange.fwd_recv_displs,
            )?;
        }
        run_batch_groups(
            state,
            batches,
            buffers,
            &mut [],
            mode,
            n_bands,
            n_g_local,
            |_lane_start, exchange, batch_buffers, _out| {
                unpack_forward_recv(
                    exchange,
                    &mut batch_buffers.g_storage,
                    map,
                    g_layout,
                    g_decomp,
                );
            },
        )?;
        transpose_forward += t_fwd.elapsed();

        let t_local_g = Instant::now();
        run_over_bands_local(
            LocalOp::InverseG,
            state,
            workers,
            buffers,
            v_local,
            spatial_len,
        )?;
        local_fft += t_local_g.elapsed();

        internal_transpose += transpose_over_bands(state, batches, buffers, true)?;

        let t_local_r = Instant::now();
        run_over_bands_local(
            LocalOp::MiddleR,
            state,
            workers,
            buffers,
            v_local,
            spatial_len,
        )?;
        local_fft += t_local_r.elapsed();

        internal_transpose += transpose_over_bands(state, batches, buffers, false)?;

        let t_local_g2 = Instant::now();
        run_over_bands_local(
            LocalOp::ForwardG,
            state,
            workers,
            buffers,
            v_local,
            spatial_len,
        )?;
        local_fft += t_local_g2.elapsed();

        let t_imb = Instant::now();
        comm.barrier()?;
        load_imbalance += t_imb.elapsed();

        let t_bwd = Instant::now();
        run_batch_groups(
            state,
            batches,
            buffers,
            &mut [],
            mode,
            n_bands,
            n_g_local,
            |_lane_start, exchange, batch_buffers, _out| {
                pack_reverse_send(exchange, &batch_buffers.g_storage, map, g_layout, g_decomp);
            },
        )?;
        for batch in batches.iter_mut() {
            let rev_send_len: usize = batch.exchange.rev_send_counts.iter().sum();
            let rev_recv_len: usize = batch.exchange.rev_recv_counts.iter().sum();
            comm.all_to_all_v(
                &batch.exchange.send_buf[..rev_send_len],
                &batch.exchange.rev_send_counts,
                &batch.exchange.rev_send_displs,
                &mut batch.exchange.recv_buf[..rev_recv_len],
                &batch.exchange.rev_recv_counts,
                &batch.exchange.rev_recv_displs,
            )?;
        }
        run_batch_groups(
            state,
            batches,
            buffers,
            out.as_mut_slice(),
            mode,
            n_bands,
            n_g_local,
            |_lane_start, exchange, _buffers, batch_out| {
                unpack_reverse_recv(
                    exchange, batch_out, map, g_layout, g_decomp, mode, n_g_local,
                );
            },
        )?;
        transpose_backward += t_bwd.elapsed();

        let local_lines = [
            local_line_per_lane[0] * n_lanes_total,
            local_line_per_lane[1] * n_lanes_total,
            local_line_per_lane[2] * n_lanes_total,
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
            effective_threading: self.effective_threading,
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
