//! Variant (a): whole-band 3D FFTs after an all-to-all of the sphere.
//!
//! Starts and ends in the common G-distributed layout (`WaveBlockG`).
//! Supports all three skip modes (`None`, `FirstAxis`, `FirstTwoAxes`),
//! threads over bands vs. threads inside one FFT, configurable batch size,
//! and RustFFT or optional FFTW backends of `tenferro-fft`.

use std::num::NonZeroUsize;
use std::ops::Range;
use std::time::{Duration, Instant};

use num_complex::Complex64;
use tenferro_cpu::CpuEngine;
use tenferro_fft::{FftExecutor, FftNorm, FftOptions, FftnOptions};
use tenferro_tensor::{TypedTensorViewMut, TypedTensorWrite};
use threadteam::{Exec, Pool, ProcBind};

use crate::comm::Comm;
use crate::error::FftBenchError;
use crate::layout::{BandDistribution, GDistributedLayout, WaveBlockG};
use crate::sphere::{GSphere, LineCounts, SkipMode};
use crate::sphere_map::{SphereMap, WavefunctionMode};

/// Maximum number of concurrent slice chunks dispatched on the stack without
/// heap allocation in the hot loop.
const MAX_STACK_CHUNKS: usize = 256;

/// Minimum flat element count per task for element-wise parallel loops.
const MIN_ELEM_CHUNK: usize = 64;

/// Which `tenferro-fft` CPU provider executes the 1D/ND C2C transforms.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FftBackendKind {
    /// Default pure-Rust RustFFT backend (the shipped backend).
    RustFft,
    /// Optional dynamically loaded FFTW backend (GPL; for information only).
    #[cfg(feature = "fftw")]
    Fftw(tenferro_fft::FftwPlanning),
}

impl FftBackendKind {
    /// Short label for reports and tables.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::RustFft => "rustfft",
            #[cfg(feature = "fftw")]
            Self::Fftw(tenferro_fft::FftwPlanning::Estimate) => "fftw-estimate",
            #[cfg(feature = "fftw")]
            Self::Fftw(tenferro_fft::FftwPlanning::Measure) => "fftw-measure",
        }
    }
}

/// How threads are deployed inside a rank.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ThreadingMode {
    /// Parallelize over bands (or packed band pairs at Γ): each worker thread
    /// runs serial local transforms on its own bands or band batches. For
    /// variant (b) the MPI collectives stay on the calling thread while the
    /// exchange pack/unpack, local transpose unpack, and local axis transforms
    /// run on the thread team over lane batches.
    OverBands,
    /// Parallelize inside each FFT: one multi-threaded engine processes local
    /// bands sequentially in batches. Variant (a) also threads the surrounding
    /// zero-fill, scatter, potential multiply, gather, and pack/unpack loops;
    /// variant (b) uses the `pencil_fft` plan engine threads; variant (c) uses
    /// the engine threads inside its local axis transforms.
    InsideFft,
    /// Follow `docs/performance.md`: choose `OverBands` when there are at least
    /// as many lanes as threads, otherwise `InsideFft`. Variant (a) counts the
    /// maximum local band lanes per rank (`mode.n_lanes(ceil(n_bands /
    /// nranks))`), resolved uniformly across ranks; variants (b) and (c) keep
    /// all bands in every rank's G layout and count the total lanes. At Γ one
    /// lane holds two bands.
    Auto,
}

impl ThreadingMode {
    /// Short label for reports and tables.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::OverBands => "over-bands",
            Self::InsideFft => "inside-fft",
            Self::Auto => "auto",
        }
    }
}

/// Configuration for a [`VariantAPlan`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VariantAConfig {
    /// Which empty 1D lines are skipped.
    pub skip_mode: SkipMode,
    /// Threading strategy inside each rank.
    pub threading: ThreadingMode,
    /// Number of threads available to this rank.
    pub n_threads: usize,
    /// Number of bands transformed together per local FFT batch.
    pub batch_size: usize,
    /// `tenferro-fft` backend (RustFFT or optional FFTW).
    pub backend: FftBackendKind,
    /// Full sphere or real-Γ half sphere with two bands packed per FFT.
    pub mode: WavefunctionMode,
}

impl Default for VariantAConfig {
    fn default() -> Self {
        Self {
            skip_mode: SkipMode::FirstTwoAxes,
            threading: ThreadingMode::OverBands,
            n_threads: 1,
            batch_size: 1,
            backend: FftBackendKind::RustFft,
            mode: WavefunctionMode::Full,
        }
    }
}

/// Breakdown of one complete round trip (`G sphere -> box -> *V(r) -> sphere`),
/// reporting transpose time, local FFT time, and cross-rank load imbalance
/// separately.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RoundTripTiming {
    /// Forward all-to-all (`G-distributed -> band-distributed`) + local unpack.
    pub transpose_forward: Duration,
    /// Local scatter, 3D IFFT, multiply by `V(r)`, 3D FFT, gather across local bands.
    pub local_fft: Duration,
    /// Transpose/exchange time inside the distributed FFT backend (pencil-rs);
    /// zero for locally executed variants.
    pub internal_transpose: Duration,
    /// Barrier wait between local FFTs and the backward transpose, capturing
    /// cross-rank load imbalance (e.g., uneven band counts or `nranks > n_bands`)
    /// so it is not attributed to `transpose_backward`.
    pub load_imbalance: Duration,
    /// Local pack + backward all-to-all (`band-distributed -> G-distributed`).
    pub transpose_backward: Duration,
    /// Total round-trip wall duration (including `load_imbalance`).
    pub total: Duration,
}

impl RoundTripTiming {
    /// Combined transpose duration (forward + backward), excluding cross-rank
    /// load-imbalance barrier wait.
    pub fn transpose_total(&self) -> Duration {
        self.transpose_forward + self.transpose_backward
    }
}

/// Summary statistics (median, min, max) across timed iterations.
#[derive(Clone, Copy, Debug, Default)]
pub struct DurationSummary {
    /// Median duration in seconds.
    pub median_s: f64,
    /// Minimum duration in seconds.
    pub min_s: f64,
    /// Maximum duration in seconds.
    pub max_s: f64,
}

impl DurationSummary {
    /// Compute median, min, and max from a non-empty slice of durations (in seconds).
    pub fn from_secs(samples: &[f64]) -> Self {
        assert!(!samples.is_empty(), "need at least one timing sample");
        let mut sorted = samples.to_vec();
        sorted.sort_by(f64::total_cmp);
        let n = sorted.len();
        let median_s = if n % 2 == 1 {
            sorted[n / 2]
        } else {
            0.5 * (sorted[n / 2 - 1] + sorted[n / 2])
        };
        Self {
            median_s,
            min_s: sorted[0],
            max_s: sorted[n - 1],
        }
    }
}

/// Aggregated benchmark report for a run of [`VariantAPlan::benchmark`].
#[derive(Clone, Debug)]
pub struct BenchmarkReport {
    /// Effective threading mode (`OverBands` or `InsideFft`, resolved uniformly
    /// across all ranks when [`ThreadingMode::Auto`] is selected).
    pub effective_threading: ThreadingMode,
    /// Exact integer 1D line counts per axis.
    pub line_counts: LineCounts,
    /// Total round-trip time summary across iterations (max across ranks per iter,
    /// including `load_imbalance`).
    pub total: DurationSummary,
    /// Combined transpose time summary (forward + backward, max across ranks per iter,
    /// excluding cross-rank load-imbalance wait).
    pub transpose: DurationSummary,
    /// Local FFT + potential time summary (max across ranks per iter).
    pub local_fft: DurationSummary,
    /// Internal distributed-FFT transpose time summary (max across ranks per iter).
    pub internal_transpose: DurationSummary,
    /// Cross-rank load-imbalance barrier wait between local FFTs and backward
    /// transpose (max across ranks per iter).
    pub load_imbalance: DurationSummary,
    /// Per-iteration synchronized samples (seconds).
    pub samples: Vec<RoundTripTiming>,
}

/// Pre-built `FftnOptions` descriptors so the timed loop never allocates axis `Vec`s.
struct CachedNDimOpts {
    ifft_012: FftnOptions,
    fft_210: FftnOptions,
    ifft_12: FftnOptions,
    fft_21: FftnOptions,
}

impl CachedNDimOpts {
    fn new() -> Self {
        Self {
            ifft_012: FftnOptions::default()
                .axes(vec![0, 1, 2])
                .norm(FftNorm::Forward),
            fft_210: FftnOptions::default()
                .axes(vec![2, 1, 0])
                .norm(FftNorm::Backward),
            ifft_12: FftnOptions::default()
                .axes(vec![1, 2])
                .norm(FftNorm::Forward),
            fft_21: FftnOptions::default()
                .axes(vec![2, 1])
                .norm(FftNorm::Backward),
        }
    }
}

/// Execution backend for `OverBands` mode and rank-local parallel loops.
///
/// Reserves a persistent team so worker `i` stays mapped to the same thread
/// between first-touch initialization and timed iterations, falling back to a
/// plain `Pool` if reservation is refused. With one rank the pool is pinned to
/// the calling thread's CPUs; with multiple ranks it is left unpinned so
/// in-process simulated ranks do not pin their teams onto the same CPUs. The
/// reserved team lives inside a `CpuEngine` so callers can run their own
/// contractions on the same team instead of building a second pool.
pub(crate) enum OverBandsPool {
    Engine(Box<CpuEngine>),
    Pool(Pool),
}

impl OverBandsPool {
    pub(crate) fn build(n_threads: usize, pin: bool) -> Result<Self, FftBenchError> {
        let mut builder = Pool::builder().threads(n_threads);
        if !pin {
            builder = builder.proc_bind(&[ProcBind::Unpinned]);
        }
        let pool = builder
            .build()
            .map_err(|e| FftBenchError::ThreadPool(e.to_string()))?;
        match CpuEngine::try_new(pool) {
            Ok(engine) => Ok(Self::Engine(Box::new(engine))),
            Err(err) => Ok(Self::Pool(err.into_pool())),
        }
    }

    pub(crate) fn width(&self) -> usize {
        match self {
            Self::Engine(engine) => engine.num_threads(),
            Self::Pool(pool) => pool.width().get(),
        }
    }

    pub(crate) fn with_exec<R>(
        &mut self,
        width: usize,
        f: impl FnOnce(Exec<'_>) -> R,
    ) -> Result<R, FftBenchError> {
        match self {
            Self::Engine(engine) => {
                let width = NonZeroUsize::new(width).unwrap_or(NonZeroUsize::MIN);
                engine
                    .with_exec(|exec| f(exec.token().limit(width)))
                    .map_err(|e| FftBenchError::ThreadPool(e.to_string()))
            }
            Self::Pool(pool) => {
                let exec =
                    Exec::new(pool, width).map_err(|e| FftBenchError::ThreadPool(e.to_string()))?;
                Ok(f(exec))
            }
        }
    }
}

/// Allocate `len` zeroed complex elements and write every element on the
/// calling thread so pages are first-touched on this thread's NUMA domain.
fn alloc_first_touch_complex(len: usize) -> Vec<Complex64> {
    if len == 0 {
        return Vec::new();
    }
    let mut buf = Vec::with_capacity(len);
    buf.resize(len, Complex64::new(0.0, 0.0));
    buf
}

/// Per-worker preallocated buffers and FFT executor so the hot loop performs no
/// heap allocation and avoids false sharing.
struct WorkerState {
    band_range: Range<usize>,
    engine: CpuEngine,
    executor: FftExecutor,
    box_buf: Vec<Complex64>,
    sticks_buf: Vec<Complex64>,
    out_bands: Vec<Complex64>,
    last_line_counts: [[usize; 3]; 2],
    last_error: Option<FftBenchError>,
}

impl WorkerState {
    /// Construct a worker shell with empty buffers so each worker thread can
    /// allocate and first-touch its own buffers on its own core/NUMA domain.
    fn new_unallocated(band_range: Range<usize>, engine: CpuEngine) -> Self {
        Self {
            band_range,
            engine,
            executor: FftExecutor::default(),
            box_buf: Vec::new(),
            sticks_buf: Vec::new(),
            out_bands: Vec::new(),
            last_line_counts: [[0; 3]; 2],
            last_error: None,
        }
    }

    /// Allocate and first-touch this worker's scratch and output buffers on the
    /// calling thread (used on each `OverBands` worker thread).
    fn allocate_and_first_touch(
        &mut self,
        map: &SphereMap,
        batch_size: usize,
        skip_mode: SkipMode,
    ) {
        if self.band_range.is_empty() {
            return;
        }
        let full = map.full();
        let effective_lanes = batch_size.min(map.mode().n_lanes(self.band_range.len()));
        self.box_buf = alloc_first_touch_complex(full.box_len() * effective_lanes);
        self.sticks_buf = match skip_mode {
            SkipMode::None => Vec::new(),
            SkipMode::FirstAxis | SkipMode::FirstTwoAxes => alloc_first_touch_complex(
                full.box_dims()[0] * full.sticks().len() * effective_lanes,
            ),
        };
        self.out_bands = alloc_first_touch_complex(map.stored().n_g() * self.band_range.len());
    }

    /// Allocate and parallel-touch this worker's shared buffers across the
    /// threads of `self.engine` (used in `InsideFft` mode).
    fn allocate_and_parallel_touch(
        &mut self,
        map: &SphereMap,
        batch_size: usize,
        skip_mode: SkipMode,
    ) -> Result<(), FftBenchError> {
        if self.band_range.is_empty() {
            return Ok(());
        }
        let full = map.full();
        let effective_lanes = batch_size.min(map.mode().n_lanes(self.band_range.len()));
        let box_len = full.box_len() * effective_lanes;
        let sticks_len = match skip_mode {
            SkipMode::None => 0,
            SkipMode::FirstAxis | SkipMode::FirstTwoAxes => {
                full.box_dims()[0] * full.sticks().len() * effective_lanes
            }
        };
        let out_len = map.stored().n_g() * self.band_range.len();

        // Zeroed allocations leave the anonymous pages unfaulted; the
        // parallel fills below first-touch them on the engine's worker threads.
        self.box_buf = bytemuck::allocation::zeroed_vec(box_len);
        self.sticks_buf = bytemuck::allocation::zeroed_vec(sticks_len);
        self.out_bands = bytemuck::allocation::zeroed_vec(out_len);

        for_chunks_mut_on_engine(
            &mut self.engine,
            &mut self.box_buf,
            1,
            MIN_ELEM_CHUNK,
            |_, c| {
                c.fill(Complex64::new(0.0, 0.0));
            },
        )?;
        for_chunks_mut_on_engine(
            &mut self.engine,
            &mut self.sticks_buf,
            1,
            MIN_ELEM_CHUNK,
            |_, c| {
                c.fill(Complex64::new(0.0, 0.0));
            },
        )?;
        for_chunks_mut_on_engine(
            &mut self.engine,
            &mut self.out_bands,
            1,
            MIN_ELEM_CHUNK,
            |_, c| {
                c.fill(Complex64::new(0.0, 0.0));
            },
        )?;
        Ok(())
    }
}

/// Preallocated plan for variant (a) on one rank.
pub struct VariantAPlan {
    map: SphereMap,
    g_layout: GDistributedLayout,
    band_dist: BandDistribution,
    config: VariantAConfig,
    effective_threading: ThreadingMode,
    ndim_opts: CachedNDimOpts,
    /// `v_real[r] / box_len`, absorbing the `1 / N` FFT normalization into the
    /// real-space potential multiplication so all 1D FFT stages run unscaled.
    v_scaled: Vec<f64>,
    /// Starting index in rank-grouped G order (`psi_band` / `out_bands`) for
    /// each canonical stick `0..full_sphere.sticks().len()`.
    stick_perm_offsets: Vec<usize>,
    /// Per rank-grouped stored-G position: `+G` and `-G` box/stick targets.
    perm_plus_box: Vec<usize>,
    perm_plus_stick: Vec<usize>,
    perm_plus_i0: Vec<usize>,
    perm_minus_box: Vec<Option<usize>>,
    perm_minus_stick: Vec<Option<usize>>,
    perm_minus_i0: Vec<Option<usize>>,
    /// Maps each local band index `0..n_bands_local` to `(worker_idx, local_band_in_worker)`.
    band_to_worker: Vec<(usize, usize)>,
    /// Forward all-to-all counts/displacements (`G -> band`).
    fwd_send_counts: Vec<usize>,
    fwd_send_displs: Vec<usize>,
    fwd_recv_counts: Vec<usize>,
    fwd_recv_displs: Vec<usize>,
    /// Backward all-to-all counts/displacements (`band -> G`).
    bwd_send_counts: Vec<usize>,
    bwd_send_displs: Vec<usize>,
    bwd_recv_counts: Vec<usize>,
    bwd_recv_displs: Vec<usize>,
    /// Preallocated receive buffer for forward all-to-all.
    recv_buf: Vec<Complex64>,
    /// Unpacked whole-band buffer `[n_g_global, n_bands_local]` in rank-grouped G order.
    psi_band: Vec<Complex64>,
    /// Packed send buffer for backward all-to-all.
    send_buf: Vec<Complex64>,
    /// Thread backend used when `effective_threading == OverBands` and `n_threads > 1`.
    over_bands_pool: Option<OverBandsPool>,
    /// Fixed unit shares `[1; active_workers]` for `Exec::fork_sized_slots`.
    worker_shares: Vec<usize>,
    /// Per-worker states (length 1 for `InsideFft`, length `active_workers` for `OverBands`).
    workers: Vec<WorkerState>,
}

impl VariantAPlan {
    /// Construct a preallocated variant (a) plan for `sphere`, `g_layout`, and
    /// real-space potential `v_real` (length `n0 * n1 * n2`, column-major).
    pub fn new(
        sphere: GSphere,
        g_layout: GDistributedLayout,
        v_real: &[f64],
        config: VariantAConfig,
    ) -> Result<Self, FftBenchError> {
        if config.batch_size == 0 {
            return Err(FftBenchError::InvalidBatchSize(config.batch_size));
        }
        if config.n_threads == 0 {
            return Err(FftBenchError::InvalidThreadCount(config.n_threads));
        }
        let map = SphereMap::new(sphere, config.mode)?;
        let full = map.full();
        if v_real.len() != full.box_len() {
            return Err(FftBenchError::PotentialLenMismatch {
                expected: full.box_len(),
                actual: v_real.len(),
            });
        }
        if g_layout.n_g_global() != map.stored().n_g() {
            return Err(FftBenchError::WavefunctionLenMismatch {
                expected: map.stored().n_g(),
                actual: g_layout.n_g_global(),
            });
        }

        let nranks = g_layout.nranks();
        let rank = g_layout.rank();
        let pin_team = nranks == 1;
        let band_dist = BandDistribution::new(g_layout.n_bands(), nranks, rank)?;
        let n_bands_local = band_dist.n_bands_local();
        let n_g_local = g_layout.n_g_local();
        let n_g_global = g_layout.n_g_global();

        // Resolve `Auto` uniformly across all ranks from the global maximum
        // local band count so every rank chooses the exact same mode.
        let effective_threading = match config.threading {
            ThreadingMode::OverBands => ThreadingMode::OverBands,
            ThreadingMode::InsideFft => ThreadingMode::InsideFft,
            ThreadingMode::Auto => {
                let max_lanes_local = match config.mode {
                    WavefunctionMode::Full => band_dist.max_bands_local(),
                    WavefunctionMode::RealGamma => band_dist.max_bands_local().div_ceil(2),
                };
                if max_lanes_local >= config.n_threads {
                    ThreadingMode::OverBands
                } else {
                    ThreadingMode::InsideFft
                }
            }
        };

        // Precompute the starting offset of every canonical stick inside the
        // rank-grouped G layout (each stick is owned whole by one rank).
        let stick_perm_offsets: Vec<usize> =
            if map.is_real_gamma() {
                Vec::new()
            } else {
                let mut global_to_perm = vec![0usize; n_g_global];
                for (perm_idx, &global_idx) in g_layout.perm_to_global().iter().enumerate() {
                    global_to_perm[global_idx] = perm_idx;
                }
                map.full()
                    .sticks()
                    .iter()
                    .map(|stick| {
                        let perm_start = global_to_perm[stick.g_range.start];
                        debug_assert!(
                            stick.g_range.clone().enumerate().all(|(k, g_idx)| g_layout
                                .perm_to_global()[perm_start + k]
                                == g_idx)
                        );
                        perm_start
                    })
                    .collect()
            };

        let mut perm_plus_box = Vec::with_capacity(n_g_global);
        let mut perm_plus_stick = Vec::with_capacity(n_g_global);
        let mut perm_plus_i0 = Vec::with_capacity(n_g_global);
        let mut perm_minus_box = Vec::with_capacity(n_g_global);
        let mut perm_minus_stick = Vec::with_capacity(n_g_global);
        let mut perm_minus_i0 = Vec::with_capacity(n_g_global);
        for &global_idx in g_layout.perm_to_global() {
            perm_plus_box.push(map.plus_box(global_idx));
            perm_plus_stick.push(map.plus_stick(global_idx));
            perm_plus_i0.push(map.plus_i0(global_idx));
            perm_minus_box.push(map.minus_box(global_idx));
            perm_minus_stick.push(map.minus_stick(global_idx));
            perm_minus_i0.push(map.minus_i0(global_idx));
        }

        // Precompute Alltoallv metadata for forward (G -> band) and backward (band -> G).
        let mut fwd_send_counts = Vec::with_capacity(nranks);
        let mut fwd_send_displs = Vec::with_capacity(nranks);
        let mut fwd_recv_counts = Vec::with_capacity(nranks);
        let mut fwd_recv_displs = Vec::with_capacity(nranks);

        let g_offsets = g_layout.rank_g_offsets();
        for (peer, &g_off) in g_offsets.iter().enumerate().take(nranks) {
            let peer_bands = band_dist.band_range(peer);
            fwd_send_displs.push(peer_bands.start * n_g_local);
            fwd_send_counts.push(peer_bands.len() * n_g_local);

            let peer_g = g_layout.n_g_of_rank(peer);
            fwd_recv_displs.push(g_off * n_bands_local);
            fwd_recv_counts.push(peer_g * n_bands_local);
        }

        // Backward exchange is the exact transpose of forward.
        let bwd_send_counts = fwd_recv_counts.clone();
        let bwd_send_displs = fwd_recv_displs.clone();
        let bwd_recv_counts = fwd_send_counts.clone();
        let bwd_recv_displs = fwd_send_displs.clone();

        let (mut over_bands_pool, mut workers) = match effective_threading {
            ThreadingMode::OverBands => {
                let n_local_lanes = config.mode.n_lanes(n_bands_local);
                let active_workers = config.n_threads.min(n_local_lanes.max(1));
                let pool = if config.n_threads > 1 && n_bands_local > 0 {
                    Some(OverBandsPool::build(config.n_threads, pin_team)?)
                } else {
                    None
                };
                let base = n_local_lanes / active_workers;
                let rem = n_local_lanes % active_workers;
                let mut workers = Vec::with_capacity(active_workers);
                let mut lane_start = 0usize;
                for w in 0..active_workers {
                    let lane_count = base + usize::from(w < rem);
                    let (band_start, band_end) = match config.mode {
                        WavefunctionMode::Full => (lane_start, lane_start + lane_count),
                        WavefunctionMode::RealGamma => (
                            2 * lane_start,
                            (2 * (lane_start + lane_count)).min(n_bands_local),
                        ),
                    };
                    let engine = build_cpu_engine(1, config.backend, pin_team)?;
                    workers.push(WorkerState::new_unallocated(band_start..band_end, engine));
                    lane_start += lane_count;
                }
                (pool, workers)
            }
            ThreadingMode::InsideFft => {
                let engine_threads = if n_bands_local > 0 {
                    config.n_threads
                } else {
                    1
                };
                let engine = build_cpu_engine(engine_threads, config.backend, pin_team)?;
                let worker = WorkerState::new_unallocated(0..n_bands_local, engine);
                (None, vec![worker])
            }
            ThreadingMode::Auto => unreachable!("resolved above"),
        };

        let worker_shares = vec![1usize; workers.len()];

        // First-touch worker scratch and output buffers on the threads that use them.
        match effective_threading {
            ThreadingMode::OverBands => {
                let active_workers = workers.len();
                if let Some(pool) = &mut over_bands_pool
                    && active_workers > 1
                {
                    let shares = &worker_shares[..active_workers];
                    let map_ref = &map;
                    let batch_size = config.batch_size;
                    let skip_mode = config.skip_mode;
                    pool.with_exec(active_workers, |exec| {
                        exec.fork_sized_slots(shares, &mut workers[..active_workers], |_, w, _| {
                            w.allocate_and_first_touch(map_ref, batch_size, skip_mode);
                        })
                        .map_err(|e| FftBenchError::ThreadPool(e.to_string()))
                    })??;
                } else {
                    workers[0].allocate_and_first_touch(&map, config.batch_size, config.skip_mode);
                }
            }
            ThreadingMode::InsideFft => {
                workers[0].allocate_and_parallel_touch(
                    &map,
                    config.batch_size,
                    config.skip_mode,
                )?;
            }
            ThreadingMode::Auto => unreachable!("resolved above"),
        }

        let mut band_to_worker = vec![(0usize, 0usize); n_bands_local];
        for (w_idx, worker) in workers.iter().enumerate() {
            for (local_w, lb) in worker.band_range.clone().enumerate() {
                band_to_worker[lb] = (w_idx, local_w);
            }
        }

        // First-touch `v_scaled` (`vec![0.0_f64; box_len]` uses `alloc_zeroed`,
        // leaving anonymous pages unfaulted until written on the worker threads).
        let inv_n = 1.0 / (full.box_len() as f64);
        let mut v_scaled = vec![0.0_f64; full.box_len()];
        let fill_v = |offset: usize, chunk: &mut [f64]| {
            let src = &v_real[offset..offset + chunk.len()];
            for (dst, &val) in chunk.iter_mut().zip(src.iter()) {
                *dst = val * inv_n;
            }
        };
        if let Some(pool) = &mut over_bands_pool {
            let width = pool.width();
            pool.with_exec(width, |exec| {
                for_chunks_mut_on_exec(exec, &mut v_scaled, 1, MIN_ELEM_CHUNK, fill_v)
            })??;
        } else {
            for_chunks_mut_on_engine(
                &mut workers[0].engine,
                &mut v_scaled,
                1,
                MIN_ELEM_CHUNK,
                fill_v,
            )?;
        }

        // Preallocate and parallel-touch exchange / band buffers.
        let total_band_elems = n_g_global * n_bands_local;
        let mut recv_buf = bytemuck::allocation::zeroed_vec(total_band_elems);
        let mut psi_band = bytemuck::allocation::zeroed_vec(total_band_elems);
        let mut send_buf = bytemuck::allocation::zeroed_vec(total_band_elems);
        if total_band_elems > 0 {
            let touch_zero = |_: usize, chunk: &mut [Complex64]| {
                chunk.fill(Complex64::new(0.0, 0.0));
            };
            if let Some(pool) = &mut over_bands_pool {
                let width = pool.width();
                for buf in [&mut recv_buf, &mut psi_band, &mut send_buf] {
                    pool.with_exec(width, |exec| {
                        for_chunks_mut_on_exec(exec, buf, 1, MIN_ELEM_CHUNK, touch_zero)
                    })??;
                }
            } else {
                for buf in [&mut recv_buf, &mut psi_band, &mut send_buf] {
                    for_chunks_mut_on_engine(
                        &mut workers[0].engine,
                        buf,
                        1,
                        MIN_ELEM_CHUNK,
                        touch_zero,
                    )?;
                }
            }
        }

        Ok(Self {
            map,
            g_layout,
            band_dist,
            config,
            effective_threading,
            ndim_opts: CachedNDimOpts::new(),
            v_scaled,
            stick_perm_offsets,
            perm_plus_box,
            perm_plus_stick,
            perm_plus_i0,
            perm_minus_box,
            perm_minus_stick,
            perm_minus_i0,
            band_to_worker,
            fwd_send_counts,
            fwd_send_displs,
            fwd_recv_counts,
            fwd_recv_displs,
            bwd_send_counts,
            bwd_send_displs,
            bwd_recv_counts,
            bwd_recv_displs,
            recv_buf,
            psi_band,
            send_buf,
            over_bands_pool,
            worker_shares,
            workers,
        })
    }

    /// Underlying stored integer sphere (half sphere in real-Γ mode).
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

    /// Band distribution across ranks.
    pub fn band_distribution(&self) -> &BandDistribution {
        &self.band_dist
    }

    /// Plan configuration.
    pub const fn config(&self) -> VariantAConfig {
        self.config
    }

    /// Effective threading mode after resolving [`ThreadingMode::Auto`] uniformly
    /// across all ranks.
    pub const fn effective_threading(&self) -> ThreadingMode {
        self.effective_threading
    }

    /// Exact integer 1D FFT line counts per axis for this plan's skip mode.
    pub fn line_counts(&self) -> LineCounts {
        self.map.line_counts(self.config.skip_mode)
    }

    /// Engine owning the reserved team used by `OverBands` mode, if one was
    /// reserved. Other computations can run on this engine so the rank has one
    /// team instead of building a second pool.
    pub fn shared_engine_mut(&mut self) -> Option<&mut CpuEngine> {
        match &mut self.over_bands_pool {
            Some(OverBandsPool::Engine(engine)) => Some(engine),
            _ => None,
        }
    }

    /// Total number of cached `tenferro-fft` plan entries across all workers.
    pub fn cached_plan_entries(&self) -> usize {
        self.workers
            .iter()
            .map(|w| w.executor.cache_stats().entries)
            .sum()
    }

    /// Execute one complete round trip (`G sphere -> box -> *V(r) -> sphere`),
    /// returning the timing breakdown (forward transpose, local FFT,
    /// load-imbalance barrier wait, backward transpose, and total).
    pub fn apply_timed(
        &mut self,
        comm: &dyn Comm,
        psi: &WaveBlockG,
        out: &mut WaveBlockG,
    ) -> Result<RoundTripTiming, FftBenchError> {
        let (timing, _) = self.apply_timed_with_line_audit(comm, psi, out)?;
        Ok(timing)
    }

    /// Same as [`Self::apply_timed`], additionally returning the total number
    /// of 1D FFT lines submitted to `tenferro-fft` per axis across all local
    /// bands in the forward (`G -> r`) and backward (`r -> G`) directions,
    /// `[fwd, bwd]`.
    pub fn apply_timed_with_line_audit(
        &mut self,
        comm: &dyn Comm,
        psi: &WaveBlockG,
        out: &mut WaveBlockG,
    ) -> Result<(RoundTripTiming, [[usize; 3]; 2]), FftBenchError> {
        self.validate_call(comm, psi, out)?;

        let total_start = Instant::now();

        // 1. Forward transpose: G-distributed -> band-distributed.
        let t_fwd = Instant::now();
        comm.all_to_all_v(
            psi.as_slice(),
            &self.fwd_send_counts,
            &self.fwd_send_displs,
            &mut self.recv_buf,
            &self.fwd_recv_counts,
            &self.fwd_recv_displs,
        )?;
        self.unpack_forward()?;
        let transpose_forward = t_fwd.elapsed();

        // 2. Local whole-band 3D FFTs + multiplication by V(r).
        let t_fft = Instant::now();
        let line_counts = self.run_local_ffts()?;
        let local_fft = t_fft.elapsed();

        // 2b. Synchronize before the backward transpose so cross-rank load
        // imbalance (uneven bands or `nranks > n_bands`) is reported separately
        // rather than inflating `transpose_backward`.
        let t_imb = Instant::now();
        comm.barrier()?;
        let load_imbalance = t_imb.elapsed();

        // 3. Backward transpose: band-distributed -> G-distributed.
        let t_bwd = Instant::now();
        self.pack_backward()?;
        comm.all_to_all_v(
            &self.send_buf,
            &self.bwd_send_counts,
            &self.bwd_send_displs,
            out.as_mut_slice(),
            &self.bwd_recv_counts,
            &self.bwd_recv_displs,
        )?;
        let transpose_backward = t_bwd.elapsed();

        let total = total_start.elapsed();
        Ok((
            RoundTripTiming {
                transpose_forward,
                local_fft,
                internal_transpose: Duration::ZERO,
                load_imbalance,
                transpose_backward,
                total,
            },
            line_counts,
        ))
    }

    /// Run `warmup` untimed iterations followed by `iters` barrier-synchronized
    /// timed iterations, returning rank-synchronized median and spread statistics.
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

    /// Unpack `recv_buf` (grouped by source rank `[n_g(src), n_bands_local]`)
    /// into `psi_band` (`[n_g_global, n_bands_local]` in rank-grouped G order),
    /// parallelized across the rank's threads.
    fn unpack_forward(&mut self) -> Result<(), FftBenchError> {
        let n_bands_local = self.band_dist.n_bands_local();
        if n_bands_local == 0 {
            return Ok(());
        }
        let n_g_global = self.g_layout.n_g_global();
        let nranks = self.g_layout.nranks();
        let g_offsets = self.g_layout.rank_g_offsets();
        let recv_buf = &self.recv_buf;
        let psi_band = &mut self.psi_band;

        let op = |offset: usize, chunk: &mut [Complex64]| {
            unpack_psi_band_chunk(
                offset,
                chunk,
                recv_buf,
                g_offsets,
                nranks,
                n_g_global,
                n_bands_local,
            );
        };

        if let Some(pool) = &mut self.over_bands_pool {
            let width = pool.width();
            pool.with_exec(width, |exec| {
                for_chunks_mut_on_exec(exec, psi_band, 1, MIN_ELEM_CHUNK, op)
            })??;
        } else {
            for_chunks_mut_on_engine(&mut self.workers[0].engine, psi_band, 1, MIN_ELEM_CHUNK, op)?;
        }
        Ok(())
    }

    /// Pack worker outputs `[n_g_global, worker_bands]` into `send_buf`
    /// grouped by destination rank `[n_g(dst), n_bands_local]`, parallelized
    /// across the rank's threads.
    fn pack_backward(&mut self) -> Result<(), FftBenchError> {
        let n_bands_local = self.band_dist.n_bands_local();
        if n_bands_local == 0 {
            return Ok(());
        }
        let n_g_global = self.g_layout.n_g_global();
        let nranks = self.g_layout.nranks();
        let g_offsets = self.g_layout.rank_g_offsets();
        let send_buf = &mut self.send_buf;

        if let Some(pool) = &mut self.over_bands_pool {
            let width = pool.width();
            let workers = &self.workers;
            let band_to_worker = &self.band_to_worker;
            pool.with_exec(width, |exec| {
                for_chunks_mut_on_exec(exec, send_buf, 1, MIN_ELEM_CHUNK, |offset, chunk| {
                    pack_send_buf_chunk(
                        offset,
                        chunk,
                        g_offsets,
                        nranks,
                        n_g_global,
                        n_bands_local,
                        |lb| {
                            let (w_idx, local_w) = band_to_worker[lb];
                            &workers[w_idx].out_bands
                                [local_w * n_g_global..(local_w + 1) * n_g_global]
                        },
                    );
                })
            })??;
        } else {
            let worker = &mut self.workers[0];
            let engine = &mut worker.engine;
            let out_bands = &worker.out_bands;
            for_chunks_mut_on_engine(engine, send_buf, 1, MIN_ELEM_CHUNK, |offset, chunk| {
                pack_send_buf_chunk(
                    offset,
                    chunk,
                    g_offsets,
                    nranks,
                    n_g_global,
                    n_bands_local,
                    |lb| &out_bands[lb * n_g_global..(lb + 1) * n_g_global],
                );
            })?;
        }
        Ok(())
    }

    fn run_local_ffts(&mut self) -> Result<[[usize; 3]; 2], FftBenchError> {
        let n_bands_local = self.band_dist.n_bands_local();
        if n_bands_local == 0 {
            return Ok([[0; 3]; 2]);
        }

        let map = &self.map;
        let perm_box = self.g_layout.perm_box_indices();
        let perm_stick = self.g_layout.perm_stick_i0_indices();
        let stick_perm_offsets = &self.stick_perm_offsets;
        let perm_plus_box = &self.perm_plus_box;
        let perm_plus_stick = &self.perm_plus_stick;
        let perm_plus_i0 = &self.perm_plus_i0;
        let perm_minus_box = &self.perm_minus_box;
        let perm_minus_stick = &self.perm_minus_stick;
        let perm_minus_i0 = &self.perm_minus_i0;
        let psi_band = &self.psi_band;
        let v_scaled = &self.v_scaled;
        let ndim_opts = &self.ndim_opts;
        let skip_mode = self.config.skip_mode;
        let batch_size = self.config.batch_size;

        let mut total_counts = [[0usize; 3]; 2];
        let active_workers = self.workers.len();

        if let Some(pool) = &mut self.over_bands_pool
            && active_workers > 1
        {
            let shares = &self.worker_shares[..active_workers];
            let workers = &mut self.workers[..active_workers];
            pool.with_exec(active_workers, |exec| {
                exec.fork_sized_slots(shares, workers, |_, worker, _| {
                    match execute_worker_bands(
                        worker,
                        map,
                        perm_box,
                        perm_stick,
                        stick_perm_offsets,
                        perm_plus_box,
                        perm_plus_stick,
                        perm_plus_i0,
                        perm_minus_box,
                        perm_minus_stick,
                        perm_minus_i0,
                        psi_band,
                        v_scaled,
                        ndim_opts,
                        skip_mode,
                        batch_size,
                    ) {
                        Ok(counts) => {
                            worker.last_line_counts = counts;
                            worker.last_error = None;
                        }
                        Err(err) => {
                            worker.last_line_counts = [[0; 3]; 2];
                            worker.last_error = Some(err);
                        }
                    }
                })
                .map_err(|e| FftBenchError::ThreadPool(e.to_string()))
            })??;

            for worker in &mut self.workers {
                if let Some(err) = worker.last_error.take() {
                    return Err(err);
                }
                for (dir_counts, worker_counts) in
                    total_counts.iter_mut().zip(worker.last_line_counts.iter())
                {
                    for (total, &count) in dir_counts.iter_mut().zip(worker_counts.iter()) {
                        *total += count;
                    }
                }
            }
        } else {
            total_counts = execute_worker_bands(
                &mut self.workers[0],
                map,
                perm_box,
                perm_stick,
                stick_perm_offsets,
                perm_plus_box,
                perm_plus_stick,
                perm_plus_i0,
                perm_minus_box,
                perm_minus_stick,
                perm_minus_i0,
                psi_band,
                v_scaled,
                ndim_opts,
                skip_mode,
                batch_size,
            )?;
        }

        Ok(total_counts)
    }
}

/// Partition `slice` into at most `token.budget()` disjoint chunks (each a
/// multiple of `unit` elements) and execute `f(unit_offset, chunk)` in parallel
/// on `token` with zero heap allocation up to `MAX_STACK_CHUNKS` threads.
fn for_chunks_mut_on_exec<T: Send>(
    token: Exec<'_>,
    slice: &mut [T],
    unit: usize,
    min_units_per_task: usize,
    f: impl Fn(usize, &mut [T]) + Sync,
) -> Result<(), FftBenchError> {
    debug_assert!(unit > 0);
    debug_assert_eq!(slice.len() % unit, 0);
    let total_units = slice.len() / unit;
    if total_units == 0 {
        return Ok(());
    }
    let budget = token.budget().get();
    let max_tasks = total_units
        .div_ceil(min_units_per_task.max(1))
        .min(budget)
        .max(1);
    if max_tasks <= 1 {
        f(0, slice);
        return Ok(());
    }

    if max_tasks <= MAX_STACK_CHUNKS {
        let shares = [1usize; MAX_STACK_CHUNKS];
        let mut slots: [(usize, &mut [T]); MAX_STACK_CHUNKS] =
            std::array::from_fn(|_| (0, &mut [][..]));
        let base = total_units / max_tasks;
        let rem = total_units % max_tasks;
        let mut rest = slice;
        let mut unit_off = 0usize;
        for (i, slot) in slots.iter_mut().enumerate().take(max_tasks) {
            let u_len = base + usize::from(i < rem);
            let (head, tail) = rest.split_at_mut(u_len * unit);
            *slot = (unit_off, head);
            unit_off += u_len;
            rest = tail;
        }
        token
            .fork_sized_slots(
                &shares[..max_tasks],
                &mut slots[..max_tasks],
                |_, (off, chunk), _| f(*off, chunk),
            )
            .map_err(|e| FftBenchError::ThreadPool(e.to_string()))?;
    } else {
        let shares = vec![1usize; max_tasks];
        let mut slots: Vec<(usize, &mut [T])> = Vec::with_capacity(max_tasks);
        let base = total_units / max_tasks;
        let rem = total_units % max_tasks;
        let mut rest = slice;
        let mut unit_off = 0usize;
        for i in 0..max_tasks {
            let u_len = base + usize::from(i < rem);
            let (head, tail) = rest.split_at_mut(u_len * unit);
            slots.push((unit_off, head));
            unit_off += u_len;
            rest = tail;
        }
        token
            .fork_sized_slots(&shares, &mut slots, |_, (off, chunk), _| f(*off, chunk))
            .map_err(|e| FftBenchError::ThreadPool(e.to_string()))?;
    }
    Ok(())
}

/// Dispatch a disjoint-chunk parallel loop on a `CpuEngine`'s thread team
/// (inline with zero overhead when `engine.num_threads() <= 1`).
pub(crate) fn for_chunks_mut_on_engine<T: Send>(
    engine: &mut CpuEngine,
    slice: &mut [T],
    unit: usize,
    min_units_per_task: usize,
    f: impl Fn(usize, &mut [T]) + Sync,
) -> Result<(), FftBenchError> {
    if slice.is_empty() {
        return Ok(());
    }
    if engine.num_threads() <= 1 || slice.len() / unit <= min_units_per_task.max(1) {
        f(0, slice);
        return Ok(());
    }
    engine
        .with_exec(|exec| for_chunks_mut_on_exec(exec.token(), slice, unit, min_units_per_task, f))
        .map_err(FftBenchError::Fft)?
}

fn unpack_psi_band_chunk(
    offset: usize,
    chunk: &mut [Complex64],
    recv_buf: &[Complex64],
    g_offsets: &[usize],
    nranks: usize,
    n_g_global: usize,
    n_bands_local: usize,
) {
    let mut rem = chunk;
    let mut pos = offset;
    while !rem.is_empty() {
        let lb = pos / n_g_global;
        let g_pos = pos % n_g_global;
        let band_take = rem.len().min(n_g_global - g_pos);
        let (band_seg, band_tail) = rem.split_at_mut(band_take);

        let g_end = g_pos + band_take;
        let mut src = g_offsets[1..=nranks].partition_point(|&end| end <= g_pos);
        let mut seg_rem = band_seg;
        let mut cur_g = g_pos;
        while cur_g < g_end {
            let r_start = g_offsets[src];
            let r_end = g_offsets[src + 1];
            let src_g = r_end - r_start;
            if src_g > 0 {
                let hi = g_end.min(r_end);
                let copy_len = hi - cur_g;
                let (dst_part, rest_part) = seg_rem.split_at_mut(copy_len);
                let recv_base = r_start * n_bands_local;
                let s0 = recv_base + lb * src_g + (cur_g - r_start);
                dst_part.copy_from_slice(&recv_buf[s0..s0 + copy_len]);
                seg_rem = rest_part;
                cur_g = hi;
            }
            src += 1;
        }

        rem = band_tail;
        pos += band_take;
    }
}

fn pack_send_buf_chunk<'a, F>(
    offset: usize,
    chunk: &mut [Complex64],
    g_offsets: &[usize],
    nranks: usize,
    n_g_global: usize,
    n_bands_local: usize,
    band_out_slice: F,
) where
    F: Fn(usize) -> &'a [Complex64],
{
    let mut rem = chunk;
    let mut pos = offset;
    let mut dst = g_offsets[1..=nranks].partition_point(|&g_end| g_end * n_bands_local <= pos);
    while !rem.is_empty() {
        let r_start = g_offsets[dst];
        let r_end = g_offsets[dst + 1];
        let dst_g = r_end - r_start;
        if dst_g == 0 {
            dst += 1;
            continue;
        }
        let block_start = r_start * n_bands_local;
        let block_end = r_end * n_bands_local;
        let block_take = rem.len().min(block_end - pos);
        let (mut block_seg, rest_after_block) = rem.split_at_mut(block_take);
        let mut rel = pos - block_start;
        while !block_seg.is_empty() {
            let lb = rel / dst_g;
            let g_in_dst = rel % dst_g;
            let copy_len = block_seg.len().min(dst_g - g_in_dst);
            let (dst_part, seg_tail) = block_seg.split_at_mut(copy_len);
            let src_band = band_out_slice(lb);
            debug_assert_eq!(src_band.len(), n_g_global);
            let s0 = r_start + g_in_dst;
            dst_part.copy_from_slice(&src_band[s0..s0 + copy_len]);
            block_seg = seg_tail;
            rel += copy_len;
        }
        rem = rest_after_block;
        pos += block_take;
        dst += 1;
    }
}

/// Zero-fill `active_box` and scatter `in_bands` into it in parallel across
/// `engine`'s thread team (fused per `n0`-aligned chunk for cache locality).
fn parallel_scatter_sphere_to_box(
    engine: &mut CpuEngine,
    sphere: &GSphere,
    stick_perm_offsets: &[usize],
    in_bands: &[Complex64],
    active_box: &mut [Complex64],
) -> Result<(), FftBenchError> {
    let [n0, n1, n2] = sphere.box_dims();
    let n_box_sticks = n1 * n2;
    let n_g = sphere.n_g();
    let sticks = sphere.sticks();
    let stick_i0_indices = sphere.stick_i0_indices();

    for_chunks_mut_on_engine(engine, active_box, n0, 1, |box_stick_off, chunk| {
        chunk.fill(Complex64::new(0.0, 0.0));
        let mut rem = chunk;
        let mut global_bs = box_stick_off;
        while !rem.is_empty() {
            let lb = global_bs / n_box_sticks;
            let bs_in_band = global_bs % n_box_sticks;
            let bs_take = (rem.len() / n0).min(n_box_sticks - bs_in_band);
            let (seg, tail) = rem.split_at_mut(bs_take * n0);
            let base_elem = bs_in_band * n0;
            let end_elem = (bs_in_band + bs_take) * n0;
            let first_s = sticks.partition_point(|st| st.box_stick_offset < base_elem);
            let src_band = &in_bands[lb * n_g..(lb + 1) * n_g];
            for (s_idx, stick) in sticks.iter().enumerate().skip(first_s) {
                if stick.box_stick_offset >= end_elem {
                    break;
                }
                let d0 = stick.box_stick_offset - base_elem;
                let dst_stick = &mut seg[d0..d0 + n0];
                let perm_start = stick_perm_offsets[s_idx];
                let g_start = stick.g_range.start;
                let g_len = stick.g_range.len();
                let stick_base = s_idx * n0;
                for k in 0..g_len {
                    let i0 = stick_i0_indices[g_start + k] - stick_base;
                    dst_stick[i0] = src_band[perm_start + k];
                }
            }
            rem = tail;
            global_bs += bs_take;
        }
    })
}

/// Zero-fill `active_sticks` and scatter `in_bands` into compact active sticks
/// in parallel across `engine`'s thread team.
fn parallel_scatter_sphere_to_sticks(
    engine: &mut CpuEngine,
    sphere: &GSphere,
    stick_perm_offsets: &[usize],
    in_bands: &[Complex64],
    active_sticks: &mut [Complex64],
) -> Result<(), FftBenchError> {
    let n0 = sphere.box_dims()[0];
    let n_g = sphere.n_g();
    let sticks = sphere.sticks();
    let n_sticks = sticks.len();
    let stick_i0_indices = sphere.stick_i0_indices();

    for_chunks_mut_on_engine(engine, active_sticks, n0, 1, |stick_off, chunk| {
        chunk.fill(Complex64::new(0.0, 0.0));
        let n_chunk_sticks = chunk.len() / n0;
        for local_s in 0..n_chunk_sticks {
            let global_s = stick_off + local_s;
            let lb = global_s / n_sticks;
            let s_idx = global_s % n_sticks;
            let stick = &sticks[s_idx];
            let perm_start = stick_perm_offsets[s_idx];
            let g_start = stick.g_range.start;
            let g_len = stick.g_range.len();
            let stick_base = s_idx * n0;
            let src_band = &in_bands[lb * n_g..(lb + 1) * n_g];
            let dst_stick = &mut chunk[local_s * n0..(local_s + 1) * n0];
            for k in 0..g_len {
                let i0 = stick_i0_indices[g_start + k] - stick_base;
                dst_stick[i0] = src_band[perm_start + k];
            }
        }
    })
}

/// Zero-fill `active_box` and scatter transformed sticks from `active_sticks`
/// into it in parallel across `engine`'s thread team.
fn parallel_scatter_sticks_to_box(
    engine: &mut CpuEngine,
    sphere: &GSphere,
    active_sticks: &[Complex64],
    active_box: &mut [Complex64],
) -> Result<(), FftBenchError> {
    let [n0, n1, n2] = sphere.box_dims();
    let n_box_sticks = n1 * n2;
    let sticks = sphere.sticks();
    let stick_band_len = n0 * sticks.len();

    for_chunks_mut_on_engine(engine, active_box, n0, 1, |box_stick_off, chunk| {
        chunk.fill(Complex64::new(0.0, 0.0));
        let mut rem = chunk;
        let mut global_bs = box_stick_off;
        while !rem.is_empty() {
            let lb = global_bs / n_box_sticks;
            let bs_in_band = global_bs % n_box_sticks;
            let bs_take = (rem.len() / n0).min(n_box_sticks - bs_in_band);
            let (seg, tail) = rem.split_at_mut(bs_take * n0);
            let base_elem = bs_in_band * n0;
            let end_elem = (bs_in_band + bs_take) * n0;
            let first_s = sticks.partition_point(|st| st.box_stick_offset < base_elem);
            let src_sticks = &active_sticks[lb * stick_band_len..(lb + 1) * stick_band_len];
            for (s_idx, stick) in sticks.iter().enumerate().skip(first_s) {
                if stick.box_stick_offset >= end_elem {
                    break;
                }
                let s0 = s_idx * n0;
                let d0 = stick.box_stick_offset - base_elem;
                seg[d0..d0 + n0].copy_from_slice(&src_sticks[s0..s0 + n0]);
            }
            rem = tail;
            global_bs += bs_take;
        }
    })
}

/// Multiply every band in `active_box` pointwise by `v_scaled` in parallel
/// across `engine`'s thread team.
fn parallel_mul_potential(
    engine: &mut CpuEngine,
    active_box: &mut [Complex64],
    v_scaled: &[f64],
) -> Result<(), FftBenchError> {
    let box_len = v_scaled.len();
    for_chunks_mut_on_engine(engine, active_box, 1, MIN_ELEM_CHUNK, |offset, chunk| {
        let mut rem = chunk;
        let mut idx = offset % box_len;
        while !rem.is_empty() {
            let take = rem.len().min(box_len - idx);
            let (seg, tail) = rem.split_at_mut(take);
            let v_seg = &v_scaled[idx..idx + take];
            for (cell, &v) in seg.iter_mut().zip(v_seg.iter()) {
                *cell *= v;
            }
            rem = tail;
            idx = 0;
        }
    })
}

/// Gather active sticks from `active_box` into `active_sticks` in parallel
/// across `engine`'s thread team.
fn parallel_gather_sticks_from_box(
    engine: &mut CpuEngine,
    sphere: &GSphere,
    active_box: &[Complex64],
    active_sticks: &mut [Complex64],
) -> Result<(), FftBenchError> {
    let n0 = sphere.box_dims()[0];
    let box_len = sphere.box_len();
    let sticks = sphere.sticks();
    let n_sticks = sticks.len();

    for_chunks_mut_on_engine(engine, active_sticks, n0, 1, |stick_off, chunk| {
        let n_chunk_sticks = chunk.len() / n0;
        for local_s in 0..n_chunk_sticks {
            let global_s = stick_off + local_s;
            let lb = global_s / n_sticks;
            let s_idx = global_s % n_sticks;
            let s0 = sticks[s_idx].box_stick_offset;
            let src_box = &active_box[lb * box_len..(lb + 1) * box_len];
            chunk[local_s * n0..(local_s + 1) * n0].copy_from_slice(&src_box[s0..s0 + n0]);
        }
    })
}

/// Gather sphere coefficients from `src_buf` (either `active_box` or
/// `active_sticks`) into `out_bands` in parallel across `engine`'s thread team.
fn parallel_gather_to_sphere(
    engine: &mut CpuEngine,
    src_buf: &[Complex64],
    src_band_stride: usize,
    perm: &[usize],
    out_bands: &mut [Complex64],
) -> Result<(), FftBenchError> {
    let n_g = perm.len();
    for_chunks_mut_on_engine(engine, out_bands, 1, MIN_ELEM_CHUNK, |offset, chunk| {
        let mut rem = chunk;
        let mut pos = offset;
        while !rem.is_empty() {
            let lb = pos / n_g;
            let g_off = pos % n_g;
            let take = rem.len().min(n_g - g_off);
            let (seg, tail) = rem.split_at_mut(take);
            let src = &src_buf[lb * src_band_stride..(lb + 1) * src_band_stride];
            for (dst_val, &idx) in seg.iter_mut().zip(&perm[g_off..g_off + take]) {
                *dst_val = src[idx];
            }
            rem = tail;
            pos += take;
        }
    })
}

#[allow(clippy::too_many_arguments)]
fn parallel_scatter_gamma_to_box(
    engine: &mut CpuEngine,
    box_len: usize,
    n_g: usize,
    perm_plus_box: &[usize],
    perm_minus_box: &[Option<usize>],
    in_bands: &[Complex64],
    active_box: &mut [Complex64],
) -> Result<(), FftBenchError> {
    let band_count = in_bands.len() / n_g;
    for_chunks_mut_on_engine(engine, active_box, box_len, 1, |lane_start, chunk| {
        let lanes = chunk.len() / box_len;
        for local_lane in 0..lanes {
            let lane = lane_start + local_lane;
            let lane_chunk = &mut chunk[local_lane * box_len..(local_lane + 1) * box_len];
            lane_chunk.fill(Complex64::new(0.0, 0.0));
            let b0 = &in_bands[(2 * lane) * n_g..(2 * lane + 1) * n_g];
            let b1 = (2 * lane + 1 < band_count)
                .then(|| &in_bands[(2 * lane + 1) * n_g..(2 * lane + 2) * n_g]);
            for gpos in 0..n_g {
                let c0 = b0[gpos];
                let c1 = b1.map_or(Complex64::new(0.0, 0.0), |b| b[gpos]);
                let p = perm_plus_box[gpos];
                match perm_minus_box[gpos] {
                    None => {
                        lane_chunk[p] = Complex64::new(c0.re, c1.re);
                    }
                    Some(m) => {
                        lane_chunk[p] = c0 + Complex64::new(0.0, 1.0) * c1;
                        lane_chunk[m] = c0.conj() + Complex64::new(0.0, 1.0) * c1.conj();
                    }
                }
            }
        }
    })
}

#[allow(clippy::too_many_arguments)]
fn parallel_scatter_gamma_to_sticks(
    engine: &mut CpuEngine,
    n0: usize,
    n_sticks: usize,
    n_g: usize,
    perm_plus_stick: &[usize],
    perm_plus_i0: &[usize],
    perm_minus_stick: &[Option<usize>],
    perm_minus_i0: &[Option<usize>],
    in_bands: &[Complex64],
    active_sticks: &mut [Complex64],
) -> Result<(), FftBenchError> {
    let stick_band_len = n0 * n_sticks;
    let band_count = in_bands.len() / n_g;
    for_chunks_mut_on_engine(
        engine,
        active_sticks,
        stick_band_len,
        1,
        |lane_start, chunk| {
            let lanes = chunk.len() / stick_band_len;
            for local_lane in 0..lanes {
                let lane = lane_start + local_lane;
                let lane_chunk =
                    &mut chunk[local_lane * stick_band_len..(local_lane + 1) * stick_band_len];
                lane_chunk.fill(Complex64::new(0.0, 0.0));
                let b0 = &in_bands[(2 * lane) * n_g..(2 * lane + 1) * n_g];
                let b1 = (2 * lane + 1 < band_count)
                    .then(|| &in_bands[(2 * lane + 1) * n_g..(2 * lane + 2) * n_g]);
                for gpos in 0..n_g {
                    let c0 = b0[gpos];
                    let c1 = b1.map_or(Complex64::new(0.0, 0.0), |b| b[gpos]);
                    let p = perm_plus_stick[gpos] * n0 + perm_plus_i0[gpos];
                    match (perm_minus_stick[gpos], perm_minus_i0[gpos]) {
                        (Some(ms), Some(mi)) => {
                            lane_chunk[p] = c0 + Complex64::new(0.0, 1.0) * c1;
                            lane_chunk[ms * n0 + mi] =
                                c0.conj() + Complex64::new(0.0, 1.0) * c1.conj();
                        }
                        _ => {
                            lane_chunk[p] = Complex64::new(c0.re, c1.re);
                        }
                    }
                }
            }
        },
    )
}

#[allow(clippy::too_many_arguments)]
fn parallel_gather_gamma_from_box(
    engine: &mut CpuEngine,
    box_len: usize,
    n_g: usize,
    perm_plus_box: &[usize],
    perm_minus_box: &[Option<usize>],
    active_box: &[Complex64],
    out_bands: &mut [Complex64],
) -> Result<(), FftBenchError> {
    for_chunks_mut_on_engine(engine, out_bands, n_g, 1, |band_start, chunk| {
        let bands = chunk.len() / n_g;
        for local_band in 0..bands {
            let band = band_start + local_band;
            let lane = band / 2;
            let second = band % 2 == 1;
            let box_lane = &active_box[lane * box_len..(lane + 1) * box_len];
            let band_chunk = &mut chunk[local_band * n_g..(local_band + 1) * n_g];
            for gpos in 0..n_g {
                let z_plus = box_lane[perm_plus_box[gpos]];
                band_chunk[gpos] = match perm_minus_box[gpos] {
                    None => {
                        if second {
                            Complex64::new(z_plus.im, 0.0)
                        } else {
                            Complex64::new(z_plus.re, 0.0)
                        }
                    }
                    Some(m) => {
                        let z_minus = box_lane[m];
                        if second {
                            (z_plus - z_minus.conj()) * Complex64::new(0.0, -0.5)
                        } else {
                            (z_plus + z_minus.conj()) * 0.5
                        }
                    }
                };
            }
        }
    })
}

#[allow(clippy::too_many_arguments)]
fn parallel_gather_gamma_from_sticks(
    engine: &mut CpuEngine,
    n0: usize,
    n_sticks: usize,
    n_g: usize,
    perm_plus_stick: &[usize],
    perm_plus_i0: &[usize],
    perm_minus_stick: &[Option<usize>],
    perm_minus_i0: &[Option<usize>],
    active_sticks: &[Complex64],
    out_bands: &mut [Complex64],
) -> Result<(), FftBenchError> {
    let stick_band_len = n0 * n_sticks;
    for_chunks_mut_on_engine(engine, out_bands, n_g, 1, |band_start, chunk| {
        let bands = chunk.len() / n_g;
        for local_band in 0..bands {
            let band = band_start + local_band;
            let lane = band / 2;
            let second = band % 2 == 1;
            let src = &active_sticks[lane * stick_band_len..(lane + 1) * stick_band_len];
            let band_chunk = &mut chunk[local_band * n_g..(local_band + 1) * n_g];
            for gpos in 0..n_g {
                let p = perm_plus_stick[gpos] * n0 + perm_plus_i0[gpos];
                let z_plus = src[p];
                band_chunk[gpos] = match (perm_minus_stick[gpos], perm_minus_i0[gpos]) {
                    (Some(ms), Some(mi)) => {
                        let z_minus = src[ms * n0 + mi];
                        if second {
                            (z_plus - z_minus.conj()) * Complex64::new(0.0, -0.5)
                        } else {
                            (z_plus + z_minus.conj()) * 0.5
                        }
                    }
                    _ => {
                        if second {
                            Complex64::new(z_plus.im, 0.0)
                        } else {
                            Complex64::new(z_plus.re, 0.0)
                        }
                    }
                };
            }
        }
    })
}

/// Build a `CpuEngine` configured with `n_threads` and the selected FFT backend.
/// The pool is pinned when `pin` is true and left unpinned otherwise.
pub(crate) fn build_cpu_engine(
    n_threads: usize,
    backend: FftBackendKind,
    pin: bool,
) -> Result<CpuEngine, FftBenchError> {
    #[allow(unused_mut)]
    let mut engine = if n_threads <= 1 {
        CpuEngine::serial()
    } else {
        let mut builder = Pool::builder().threads(n_threads);
        if !pin {
            builder = builder.proc_bind(&[ProcBind::Unpinned]);
        }
        let pool = builder
            .build()
            .map_err(|e| FftBenchError::ThreadPool(e.to_string()))?;
        CpuEngine::new(pool)
    };

    match backend {
        FftBackendKind::RustFft => {}
        #[cfg(feature = "fftw")]
        FftBackendKind::Fftw(planning) => {
            use std::num::NonZeroUsize;
            use tenferro_fft::Fftw;
            let threads = NonZeroUsize::new(n_threads).unwrap_or(NonZeroUsize::MIN);
            let fftw =
                Fftw::load(planning, threads).map_err(|e| FftBenchError::Fftw(e.to_string()))?;
            fftw.install(&mut engine);
        }
    }

    Ok(engine)
}

#[allow(clippy::too_many_arguments)]
fn execute_worker_bands(
    worker: &mut WorkerState,
    map: &SphereMap,
    perm_box: &[usize],
    perm_stick: &[usize],
    stick_perm_offsets: &[usize],
    perm_plus_box: &[usize],
    perm_plus_stick: &[usize],
    perm_plus_i0: &[usize],
    perm_minus_box: &[Option<usize>],
    perm_minus_stick: &[Option<usize>],
    perm_minus_i0: &[Option<usize>],
    psi_band: &[Complex64],
    v_scaled: &[f64],
    ndim_opts: &CachedNDimOpts,
    skip_mode: SkipMode,
    batch_size: usize,
) -> Result<[[usize; 3]; 2], FftBenchError> {
    let full = map.full();
    let mode = map.mode();
    let n_g = map.stored().n_g();
    let total_bands = worker.band_range.len();
    let global_band_start = worker.band_range.start;
    let mut line_counts = [[0usize; 3]; 2];

    let total_lanes = mode.n_lanes(total_bands);
    let mut local_lane_start = 0usize;
    while local_lane_start < total_lanes {
        let b_lanes = batch_size.min(total_lanes - local_lane_start);
        let (band_start, band_count) = match mode {
            WavefunctionMode::Full => (local_lane_start, b_lanes),
            WavefunctionMode::RealGamma => {
                let bs = 2 * local_lane_start;
                let bc = (2 * b_lanes).min(total_bands - bs);
                (bs, bc)
            }
        };
        let in_slice = &psi_band[(global_band_start + band_start) * n_g
            ..(global_band_start + band_start + band_count) * n_g];
        let out_slice = &mut worker.out_bands[band_start * n_g..(band_start + band_count) * n_g];

        let batch_counts = match (mode, skip_mode) {
            (WavefunctionMode::Full, SkipMode::None) => run_batch_full_box(
                &mut worker.executor,
                &mut worker.engine,
                &mut worker.box_buf,
                full,
                perm_box,
                stick_perm_offsets,
                v_scaled,
                ndim_opts,
                in_slice,
                out_slice,
                b_lanes,
            )?,
            (WavefunctionMode::Full, SkipMode::FirstAxis) => run_batch_skip_first(
                &mut worker.executor,
                &mut worker.engine,
                &mut worker.box_buf,
                &mut worker.sticks_buf,
                full,
                perm_stick,
                stick_perm_offsets,
                v_scaled,
                ndim_opts,
                in_slice,
                out_slice,
                b_lanes,
            )?,
            (WavefunctionMode::Full, SkipMode::FirstTwoAxes) => run_batch_skip_first_two(
                &mut worker.executor,
                &mut worker.engine,
                &mut worker.box_buf,
                &mut worker.sticks_buf,
                full,
                perm_stick,
                stick_perm_offsets,
                v_scaled,
                in_slice,
                out_slice,
                b_lanes,
            )?,
            (WavefunctionMode::RealGamma, SkipMode::None) => run_batch_full_box_gamma(
                &mut worker.executor,
                &mut worker.engine,
                &mut worker.box_buf,
                full,
                n_g,
                perm_plus_box,
                perm_minus_box,
                v_scaled,
                ndim_opts,
                in_slice,
                out_slice,
                b_lanes,
            )?,
            (WavefunctionMode::RealGamma, SkipMode::FirstAxis) => run_batch_skip_first_gamma(
                &mut worker.executor,
                &mut worker.engine,
                &mut worker.box_buf,
                &mut worker.sticks_buf,
                full,
                n_g,
                perm_plus_stick,
                perm_plus_i0,
                perm_minus_stick,
                perm_minus_i0,
                v_scaled,
                ndim_opts,
                in_slice,
                out_slice,
                b_lanes,
            )?,
            (WavefunctionMode::RealGamma, SkipMode::FirstTwoAxes) => {
                run_batch_skip_first_two_gamma(
                    &mut worker.executor,
                    &mut worker.engine,
                    &mut worker.box_buf,
                    &mut worker.sticks_buf,
                    full,
                    n_g,
                    perm_plus_stick,
                    perm_plus_i0,
                    perm_minus_stick,
                    perm_minus_i0,
                    v_scaled,
                    in_slice,
                    out_slice,
                    b_lanes,
                )?
            }
        };

        for dir in 0..2 {
            for axis in 0..3 {
                line_counts[dir][axis] += batch_counts[dir][axis];
            }
        }
        local_lane_start += b_lanes;
    }

    Ok(line_counts)
}

#[allow(clippy::too_many_arguments)]
fn run_batch_full_box(
    executor: &mut FftExecutor,
    engine: &mut CpuEngine,
    box_buf: &mut [Complex64],
    sphere: &GSphere,
    perm_box: &[usize],
    stick_perm_offsets: &[usize],
    v_scaled: &[f64],
    ndim_opts: &CachedNDimOpts,
    in_bands: &[Complex64],
    out_bands: &mut [Complex64],
    b_count: usize,
) -> Result<[[usize; 3]; 2], FftBenchError> {
    let [n0, n1, n2] = sphere.box_dims();
    let box_len = sphere.box_len();
    let active_box = &mut box_buf[..box_len * b_count];

    // 1. Zero-fill + scatter sphere -> full 3D box.
    parallel_scatter_sphere_to_box(engine, sphere, stick_perm_offsets, in_bands, active_box)?;

    // 2. 3D IFFT (G -> r), unscaled (`FftNorm::Forward`).
    let box_strides = [1_isize, n0 as isize, (n0 * n1) as isize, box_len as isize];
    {
        let view =
            TypedTensorViewMut::from_slice([n0, n1, n2, b_count], box_strides, 0, active_box)?;
        executor.ifftn_in_place(
            TypedTensorWrite::from_view(view).into_tensor_write(),
            &ndim_opts.ifft_012,
            engine,
        )?;
    }

    // 3. Multiply by pre-scaled real potential V(r) / N.
    parallel_mul_potential(engine, active_box, v_scaled)?;

    // 4. 3D FFT (r -> G), unscaled (`FftNorm::Backward`, since 1/N is in v_scaled).
    {
        let view =
            TypedTensorViewMut::from_slice([n0, n1, n2, b_count], box_strides, 0, active_box)?;
        executor.fftn_in_place(
            TypedTensorWrite::from_view(view).into_tensor_write(),
            &ndim_opts.fft_210,
            engine,
        )?;
    }

    // 5. Gather box -> sphere.
    parallel_gather_to_sphere(engine, active_box, box_len, perm_box, out_bands)?;

    let per_dir = [n1 * n2 * b_count, n0 * n2 * b_count, n0 * n1 * b_count];
    Ok([per_dir, per_dir])
}

#[allow(clippy::too_many_arguments)]
fn run_batch_skip_first(
    executor: &mut FftExecutor,
    engine: &mut CpuEngine,
    box_buf: &mut [Complex64],
    sticks_buf: &mut [Complex64],
    sphere: &GSphere,
    perm_stick: &[usize],
    stick_perm_offsets: &[usize],
    v_scaled: &[f64],
    ndim_opts: &CachedNDimOpts,
    in_bands: &[Complex64],
    out_bands: &mut [Complex64],
    b_count: usize,
) -> Result<[[usize; 3]; 2], FftBenchError> {
    let [n0, n1, n2] = sphere.box_dims();
    let box_len = sphere.box_len();
    let n_sticks = sphere.sticks().len();
    let stick_band_len = n0 * n_sticks;
    let active_sticks = &mut sticks_buf[..stick_band_len * b_count];
    let active_box = &mut box_buf[..box_len * b_count];

    // 1. Zero-fill + scatter sphere -> compact active sticks `[n0, n_sticks * b_count]`.
    parallel_scatter_sphere_to_sticks(engine, sphere, stick_perm_offsets, in_bands, active_sticks)?;

    let stick_strides = [1_isize, n0 as isize];
    let box_strides = [1_isize, n0 as isize, (n0 * n1) as isize, box_len as isize];

    // 2. Axis-0 1D IFFT on active sticks only.
    let ifft0 = FftOptions::default().axis(0).norm(FftNorm::Forward);
    {
        let view = TypedTensorViewMut::from_slice(
            [n0, n_sticks * b_count],
            stick_strides,
            0,
            active_sticks,
        )?;
        executor.ifft_in_place(
            TypedTensorWrite::from_view(view).into_tensor_write(),
            &ifft0,
            engine,
        )?;
    }

    // 3. Zero-fill + scatter transformed sticks into full box.
    parallel_scatter_sticks_to_box(engine, sphere, active_sticks, active_box)?;

    // 4. Axes 1 & 2 IFFT over the full box.
    {
        let view =
            TypedTensorViewMut::from_slice([n0, n1, n2, b_count], box_strides, 0, active_box)?;
        executor.ifftn_in_place(
            TypedTensorWrite::from_view(view).into_tensor_write(),
            &ndim_opts.ifft_12,
            engine,
        )?;
    }

    // 5. Multiply by V(r) / N.
    parallel_mul_potential(engine, active_box, v_scaled)?;

    // 6. Axes 2 & 1 FFT over the full box.
    {
        let view =
            TypedTensorViewMut::from_slice([n0, n1, n2, b_count], box_strides, 0, active_box)?;
        executor.fftn_in_place(
            TypedTensorWrite::from_view(view).into_tensor_write(),
            &ndim_opts.fft_21,
            engine,
        )?;
    }

    // 7. Gather active sticks from box.
    parallel_gather_sticks_from_box(engine, sphere, active_box, active_sticks)?;

    // 8. Axis-0 1D FFT on active sticks only.
    let fft0 = FftOptions::default().axis(0).norm(FftNorm::Backward);
    {
        let view = TypedTensorViewMut::from_slice(
            [n0, n_sticks * b_count],
            stick_strides,
            0,
            active_sticks,
        )?;
        executor.fft_in_place(
            TypedTensorWrite::from_view(view).into_tensor_write(),
            &fft0,
            engine,
        )?;
    }

    // 9. Gather sphere from active sticks.
    parallel_gather_to_sphere(engine, active_sticks, stick_band_len, perm_stick, out_bands)?;

    let per_dir = [n_sticks * b_count, n0 * n2 * b_count, n0 * n1 * b_count];
    Ok([per_dir, per_dir])
}

#[allow(clippy::too_many_arguments)]
fn run_batch_skip_first_two(
    executor: &mut FftExecutor,
    engine: &mut CpuEngine,
    box_buf: &mut [Complex64],
    sticks_buf: &mut [Complex64],
    sphere: &GSphere,
    perm_stick: &[usize],
    stick_perm_offsets: &[usize],
    v_scaled: &[f64],
    in_bands: &[Complex64],
    out_bands: &mut [Complex64],
    b_count: usize,
) -> Result<[[usize; 3]; 2], FftBenchError> {
    let [n0, n1, n2] = sphere.box_dims();
    let box_len = sphere.box_len();
    let n_sticks = sphere.sticks().len();
    let stick_band_len = n0 * n_sticks;
    let active_sticks = &mut sticks_buf[..stick_band_len * b_count];
    let active_box = &mut box_buf[..box_len * b_count];
    let active_i2_ranges = sphere.active_i2_ranges();

    // 1. Zero-fill + scatter sphere -> compact active sticks `[n0, n_sticks * b_count]`.
    parallel_scatter_sphere_to_sticks(engine, sphere, stick_perm_offsets, in_bands, active_sticks)?;

    let stick_strides = [1_isize, n0 as isize];
    let slab_strides = [1_isize, n0 as isize, (n0 * n1) as isize];
    let box_strides = [1_isize, n0 as isize, (n0 * n1) as isize, box_len as isize];

    // 2. Axis-0 1D IFFT on active sticks only.
    let ifft0 = FftOptions::default().axis(0).norm(FftNorm::Forward);
    {
        let view = TypedTensorViewMut::from_slice(
            [n0, n_sticks * b_count],
            stick_strides,
            0,
            active_sticks,
        )?;
        executor.ifft_in_place(
            TypedTensorWrite::from_view(view).into_tensor_write(),
            &ifft0,
            engine,
        )?;
    }

    // 3. Zero-fill + scatter transformed sticks into box (inactive sticks & slabs stay 0).
    parallel_scatter_sticks_to_box(engine, sphere, active_sticks, active_box)?;

    // 4. Axis-1 1D IFFT on active `i2` slab ranges only (zero-copy contiguous views).
    let ifft1 = FftOptions::default().axis(1).norm(FftNorm::Forward);
    let mut fwd_axis1_lines = 0usize;
    for lb in 0..b_count {
        let band_offset = lb * box_len;
        for range in active_i2_ranges {
            let slab_len = range.end - range.start;
            let offset = (band_offset + range.start * n0 * n1) as isize;
            let view = TypedTensorViewMut::from_slice(
                [n0, n1, slab_len],
                slab_strides,
                offset,
                active_box,
            )?;
            executor.ifft_in_place(
                TypedTensorWrite::from_view(view).into_tensor_write(),
                &ifft1,
                engine,
            )?;
            fwd_axis1_lines += n0 * slab_len;
        }
    }

    // 5. Axis-2 1D IFFT over all `(r0, r1)` lines.
    let ifft2 = FftOptions::default().axis(2).norm(FftNorm::Forward);
    {
        let view =
            TypedTensorViewMut::from_slice([n0, n1, n2, b_count], box_strides, 0, active_box)?;
        executor.ifft_in_place(
            TypedTensorWrite::from_view(view).into_tensor_write(),
            &ifft2,
            engine,
        )?;
    }

    // 6. Multiply by V(r) / N.
    parallel_mul_potential(engine, active_box, v_scaled)?;

    // 7. Axis-2 1D FFT over all `(r0, r1)` lines.
    let fft2 = FftOptions::default().axis(2).norm(FftNorm::Backward);
    {
        let view =
            TypedTensorViewMut::from_slice([n0, n1, n2, b_count], box_strides, 0, active_box)?;
        executor.fft_in_place(
            TypedTensorWrite::from_view(view).into_tensor_write(),
            &fft2,
            engine,
        )?;
    }

    // 8. Axis-1 1D FFT on active `i2` slab ranges only.
    let fft1 = FftOptions::default().axis(1).norm(FftNorm::Backward);
    let mut bwd_axis1_lines = 0usize;
    for lb in 0..b_count {
        let band_offset = lb * box_len;
        for range in active_i2_ranges {
            let slab_len = range.end - range.start;
            let offset = (band_offset + range.start * n0 * n1) as isize;
            let view = TypedTensorViewMut::from_slice(
                [n0, n1, slab_len],
                slab_strides,
                offset,
                active_box,
            )?;
            executor.fft_in_place(
                TypedTensorWrite::from_view(view).into_tensor_write(),
                &fft1,
                engine,
            )?;
            bwd_axis1_lines += n0 * slab_len;
        }
    }

    // 9. Gather active sticks from box.
    parallel_gather_sticks_from_box(engine, sphere, active_box, active_sticks)?;

    // 10. Axis-0 1D FFT on active sticks only.
    let fft0 = FftOptions::default().axis(0).norm(FftNorm::Backward);
    {
        let view = TypedTensorViewMut::from_slice(
            [n0, n_sticks * b_count],
            stick_strides,
            0,
            active_sticks,
        )?;
        executor.fft_in_place(
            TypedTensorWrite::from_view(view).into_tensor_write(),
            &fft0,
            engine,
        )?;
    }

    // 11. Gather sphere from active sticks.
    parallel_gather_to_sphere(engine, active_sticks, stick_band_len, perm_stick, out_bands)?;

    Ok([
        [n_sticks * b_count, fwd_axis1_lines, n0 * n1 * b_count],
        [n_sticks * b_count, bwd_axis1_lines, n0 * n1 * b_count],
    ])
}

#[allow(clippy::too_many_arguments)]
fn run_batch_full_box_gamma(
    executor: &mut FftExecutor,
    engine: &mut CpuEngine,
    box_buf: &mut [Complex64],
    sphere: &GSphere,
    n_g: usize,
    perm_plus_box: &[usize],
    perm_minus_box: &[Option<usize>],
    v_scaled: &[f64],
    ndim_opts: &CachedNDimOpts,
    in_bands: &[Complex64],
    out_bands: &mut [Complex64],
    b_lanes: usize,
) -> Result<[[usize; 3]; 2], FftBenchError> {
    let [n0, n1, n2] = sphere.box_dims();
    let box_len = sphere.box_len();
    let active_box = &mut box_buf[..box_len * b_lanes];

    parallel_scatter_gamma_to_box(
        engine,
        box_len,
        n_g,
        perm_plus_box,
        perm_minus_box,
        in_bands,
        active_box,
    )?;

    let box_strides = [1_isize, n0 as isize, (n0 * n1) as isize, box_len as isize];
    {
        let view =
            TypedTensorViewMut::from_slice([n0, n1, n2, b_lanes], box_strides, 0, active_box)?;
        executor.ifftn_in_place(
            TypedTensorWrite::from_view(view).into_tensor_write(),
            &ndim_opts.ifft_012,
            engine,
        )?;
    }

    parallel_mul_potential(engine, active_box, v_scaled)?;

    {
        let view =
            TypedTensorViewMut::from_slice([n0, n1, n2, b_lanes], box_strides, 0, active_box)?;
        executor.fftn_in_place(
            TypedTensorWrite::from_view(view).into_tensor_write(),
            &ndim_opts.fft_210,
            engine,
        )?;
    }

    parallel_gather_gamma_from_box(
        engine,
        box_len,
        n_g,
        perm_plus_box,
        perm_minus_box,
        active_box,
        out_bands,
    )?;

    let per_dir = [n1 * n2 * b_lanes, n0 * n2 * b_lanes, n0 * n1 * b_lanes];
    Ok([per_dir, per_dir])
}

#[allow(clippy::too_many_arguments)]
fn run_batch_skip_first_gamma(
    executor: &mut FftExecutor,
    engine: &mut CpuEngine,
    box_buf: &mut [Complex64],
    sticks_buf: &mut [Complex64],
    sphere: &GSphere,
    n_g: usize,
    perm_plus_stick: &[usize],
    perm_plus_i0: &[usize],
    perm_minus_stick: &[Option<usize>],
    perm_minus_i0: &[Option<usize>],
    v_scaled: &[f64],
    ndim_opts: &CachedNDimOpts,
    in_bands: &[Complex64],
    out_bands: &mut [Complex64],
    b_lanes: usize,
) -> Result<[[usize; 3]; 2], FftBenchError> {
    let [n0, n1, n2] = sphere.box_dims();
    let box_len = sphere.box_len();
    let n_sticks = sphere.sticks().len();
    let stick_band_len = n0 * n_sticks;
    let active_sticks = &mut sticks_buf[..stick_band_len * b_lanes];
    let active_box = &mut box_buf[..box_len * b_lanes];

    parallel_scatter_gamma_to_sticks(
        engine,
        n0,
        n_sticks,
        n_g,
        perm_plus_stick,
        perm_plus_i0,
        perm_minus_stick,
        perm_minus_i0,
        in_bands,
        active_sticks,
    )?;

    let stick_strides = [1_isize, n0 as isize];
    let box_strides = [1_isize, n0 as isize, (n0 * n1) as isize, box_len as isize];

    let ifft0 = FftOptions::default().axis(0).norm(FftNorm::Forward);
    {
        let view = TypedTensorViewMut::from_slice(
            [n0, n_sticks * b_lanes],
            stick_strides,
            0,
            active_sticks,
        )?;
        executor.ifft_in_place(
            TypedTensorWrite::from_view(view).into_tensor_write(),
            &ifft0,
            engine,
        )?;
    }

    parallel_scatter_sticks_to_box(engine, sphere, active_sticks, active_box)?;

    {
        let view =
            TypedTensorViewMut::from_slice([n0, n1, n2, b_lanes], box_strides, 0, active_box)?;
        executor.ifftn_in_place(
            TypedTensorWrite::from_view(view).into_tensor_write(),
            &ndim_opts.ifft_12,
            engine,
        )?;
    }

    parallel_mul_potential(engine, active_box, v_scaled)?;

    {
        let view =
            TypedTensorViewMut::from_slice([n0, n1, n2, b_lanes], box_strides, 0, active_box)?;
        executor.fftn_in_place(
            TypedTensorWrite::from_view(view).into_tensor_write(),
            &ndim_opts.fft_21,
            engine,
        )?;
    }

    parallel_gather_sticks_from_box(engine, sphere, active_box, active_sticks)?;

    let fft0 = FftOptions::default().axis(0).norm(FftNorm::Backward);
    {
        let view = TypedTensorViewMut::from_slice(
            [n0, n_sticks * b_lanes],
            stick_strides,
            0,
            active_sticks,
        )?;
        executor.fft_in_place(
            TypedTensorWrite::from_view(view).into_tensor_write(),
            &fft0,
            engine,
        )?;
    }

    parallel_gather_gamma_from_sticks(
        engine,
        n0,
        n_sticks,
        n_g,
        perm_plus_stick,
        perm_plus_i0,
        perm_minus_stick,
        perm_minus_i0,
        active_sticks,
        out_bands,
    )?;

    let per_dir = [n_sticks * b_lanes, n0 * n2 * b_lanes, n0 * n1 * b_lanes];
    Ok([per_dir, per_dir])
}

#[allow(clippy::too_many_arguments)]
fn run_batch_skip_first_two_gamma(
    executor: &mut FftExecutor,
    engine: &mut CpuEngine,
    box_buf: &mut [Complex64],
    sticks_buf: &mut [Complex64],
    sphere: &GSphere,
    n_g: usize,
    perm_plus_stick: &[usize],
    perm_plus_i0: &[usize],
    perm_minus_stick: &[Option<usize>],
    perm_minus_i0: &[Option<usize>],
    v_scaled: &[f64],
    in_bands: &[Complex64],
    out_bands: &mut [Complex64],
    b_lanes: usize,
) -> Result<[[usize; 3]; 2], FftBenchError> {
    let [n0, n1, n2] = sphere.box_dims();
    let box_len = sphere.box_len();
    let n_sticks = sphere.sticks().len();
    let stick_band_len = n0 * n_sticks;
    let active_sticks = &mut sticks_buf[..stick_band_len * b_lanes];
    let active_box = &mut box_buf[..box_len * b_lanes];
    let active_i2_ranges = sphere.active_i2_ranges();

    parallel_scatter_gamma_to_sticks(
        engine,
        n0,
        n_sticks,
        n_g,
        perm_plus_stick,
        perm_plus_i0,
        perm_minus_stick,
        perm_minus_i0,
        in_bands,
        active_sticks,
    )?;

    let stick_strides = [1_isize, n0 as isize];
    let slab_strides = [1_isize, n0 as isize, (n0 * n1) as isize];
    let box_strides = [1_isize, n0 as isize, (n0 * n1) as isize, box_len as isize];

    let ifft0 = FftOptions::default().axis(0).norm(FftNorm::Forward);
    {
        let view = TypedTensorViewMut::from_slice(
            [n0, n_sticks * b_lanes],
            stick_strides,
            0,
            active_sticks,
        )?;
        executor.ifft_in_place(
            TypedTensorWrite::from_view(view).into_tensor_write(),
            &ifft0,
            engine,
        )?;
    }

    parallel_scatter_sticks_to_box(engine, sphere, active_sticks, active_box)?;

    let ifft1 = FftOptions::default().axis(1).norm(FftNorm::Forward);
    let mut fwd_axis1_lines = 0usize;
    for lb in 0..b_lanes {
        let band_offset = lb * box_len;
        for range in active_i2_ranges {
            let slab_len = range.end - range.start;
            let offset = (band_offset + range.start * n0 * n1) as isize;
            let view = TypedTensorViewMut::from_slice(
                [n0, n1, slab_len],
                slab_strides,
                offset,
                active_box,
            )?;
            executor.ifft_in_place(
                TypedTensorWrite::from_view(view).into_tensor_write(),
                &ifft1,
                engine,
            )?;
            fwd_axis1_lines += n0 * slab_len;
        }
    }

    let ifft2 = FftOptions::default().axis(2).norm(FftNorm::Forward);
    {
        let view =
            TypedTensorViewMut::from_slice([n0, n1, n2, b_lanes], box_strides, 0, active_box)?;
        executor.ifft_in_place(
            TypedTensorWrite::from_view(view).into_tensor_write(),
            &ifft2,
            engine,
        )?;
    }

    parallel_mul_potential(engine, active_box, v_scaled)?;

    let fft2 = FftOptions::default().axis(2).norm(FftNorm::Backward);
    {
        let view =
            TypedTensorViewMut::from_slice([n0, n1, n2, b_lanes], box_strides, 0, active_box)?;
        executor.fft_in_place(
            TypedTensorWrite::from_view(view).into_tensor_write(),
            &fft2,
            engine,
        )?;
    }

    let fft1 = FftOptions::default().axis(1).norm(FftNorm::Backward);
    let mut bwd_axis1_lines = 0usize;
    for lb in 0..b_lanes {
        let band_offset = lb * box_len;
        for range in active_i2_ranges {
            let slab_len = range.end - range.start;
            let offset = (band_offset + range.start * n0 * n1) as isize;
            let view = TypedTensorViewMut::from_slice(
                [n0, n1, slab_len],
                slab_strides,
                offset,
                active_box,
            )?;
            executor.fft_in_place(
                TypedTensorWrite::from_view(view).into_tensor_write(),
                &fft1,
                engine,
            )?;
            bwd_axis1_lines += n0 * slab_len;
        }
    }

    parallel_gather_sticks_from_box(engine, sphere, active_box, active_sticks)?;

    let fft0 = FftOptions::default().axis(0).norm(FftNorm::Backward);
    {
        let view = TypedTensorViewMut::from_slice(
            [n0, n_sticks * b_lanes],
            stick_strides,
            0,
            active_sticks,
        )?;
        executor.fft_in_place(
            TypedTensorWrite::from_view(view).into_tensor_write(),
            &fft0,
            engine,
        )?;
    }

    parallel_gather_gamma_from_sticks(
        engine,
        n0,
        n_sticks,
        n_g,
        perm_plus_stick,
        perm_plus_i0,
        perm_minus_stick,
        perm_minus_i0,
        active_sticks,
        out_bands,
    )?;

    Ok([
        [n_sticks * b_lanes, fwd_axis1_lines, n0 * n1 * b_lanes],
        [n_sticks * b_lanes, bwd_axis1_lines, n0 * n1 * b_lanes],
    ])
}
