//! Variant (a): whole-band 3D FFTs after an all-to-all of the sphere.
//!
//! Starts and ends in the common G-distributed layout (`WaveBlockG`).
//! Supports all three skip modes (`None`, `FirstAxis`, `FirstTwoAxes`),
//! threads over bands vs. threads inside one FFT, configurable batch size,
//! and RustFFT or optional FFTW backends of `tenferro-fft`.

use std::ops::Range;
use std::time::{Duration, Instant};

use num_complex::Complex64;
use tenferro_cpu::CpuEngine;
use tenferro_fft::{FftExecutor, FftNorm, FftOptions, FftnOptions};
use tenferro_tensor::{TypedTensorViewMut, TypedTensorWrite};
use threadteam::{Exec, Pool};

use crate::comm::Comm;
use crate::error::FftBenchError;
use crate::layout::{BandDistribution, GDistributedLayout, WaveBlockG};
use crate::sphere::{GSphere, LineCounts, SkipMode};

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

/// How threads are deployed inside a rank for variant (a).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ThreadingMode {
    /// Parallelize over bands: each worker thread runs serial 3D FFTs on its own
    /// subset of local bands.
    OverBands,
    /// Parallelize inside each FFT: one multi-threaded `CpuEngine` processes
    /// local bands sequentially in batches.
    InsideFft,
    /// Follow `docs/performance.md`: thread over bands when `n_bands_local >= n_threads`,
    /// otherwise thread inside the FFT.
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
}

impl Default for VariantAConfig {
    fn default() -> Self {
        Self {
            skip_mode: SkipMode::FirstTwoAxes,
            threading: ThreadingMode::OverBands,
            n_threads: 1,
            batch_size: 1,
            backend: FftBackendKind::RustFft,
        }
    }
}

/// Breakdown of one complete round trip (`G sphere -> box -> *V(r) -> sphere`),
/// reporting transpose time separately from local FFT work.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RoundTripTiming {
    /// Forward all-to-all (`G-distributed -> band-distributed`) + local unpack.
    pub transpose_forward: Duration,
    /// Local scatter, 3D IFFT, multiply by `V(r)`, 3D FFT, gather across local bands.
    pub local_fft: Duration,
    /// Local pack + backward all-to-all (`band-distributed -> G-distributed`).
    pub transpose_backward: Duration,
    /// Total round-trip wall duration.
    pub total: Duration,
}

impl RoundTripTiming {
    /// Combined transpose duration (forward + backward).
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
    /// Effective threading mode (`OverBands` or `InsideFft`, after resolving `Auto`).
    pub effective_threading: ThreadingMode,
    /// Exact integer 1D line counts per axis.
    pub line_counts: LineCounts,
    /// Total round-trip time summary across iterations (max across ranks per iter).
    pub total: DurationSummary,
    /// Combined transpose time summary (forward + backward, max across ranks per iter).
    pub transpose: DurationSummary,
    /// Local FFT + potential time summary (max across ranks per iter).
    pub local_fft: DurationSummary,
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

/// Per-worker preallocated buffers and FFT executor so the hot loop performs no
/// heap allocation and avoids false sharing.
struct WorkerState {
    band_range: Range<usize>,
    engine: CpuEngine,
    executor: FftExecutor,
    box_buf: Vec<Complex64>,
    sticks_buf: Vec<Complex64>,
    out_bands: Vec<Complex64>,
    last_audit: [[usize; 3]; 2],
    last_error: Option<FftBenchError>,
}

impl WorkerState {
    fn new(
        sphere: &GSphere,
        band_range: Range<usize>,
        batch_size: usize,
        skip_mode: SkipMode,
        engine: CpuEngine,
    ) -> Self {
        let effective_batch = batch_size.min(band_range.len().max(1));
        let box_buf = vec![Complex64::new(0.0, 0.0); sphere.box_len() * effective_batch];
        let sticks_buf = match skip_mode {
            SkipMode::None => Vec::new(),
            SkipMode::FirstAxis | SkipMode::FirstTwoAxes => {
                vec![
                    Complex64::new(0.0, 0.0);
                    sphere.box_dims()[0] * sphere.sticks().len() * effective_batch
                ]
            }
        };
        let out_bands = vec![Complex64::new(0.0, 0.0); sphere.n_g() * band_range.len()];
        Self {
            band_range,
            engine,
            executor: FftExecutor::default(),
            box_buf,
            sticks_buf,
            out_bands,
            last_audit: [[0; 3]; 2],
            last_error: None,
        }
    }
}

/// Preallocated plan for variant (a) on one rank.
pub struct VariantAPlan {
    sphere: GSphere,
    g_layout: GDistributedLayout,
    band_dist: BandDistribution,
    config: VariantAConfig,
    effective_threading: ThreadingMode,
    ndim_opts: CachedNDimOpts,
    /// `v_real[r] / box_len`, absorbing the `1 / N` FFT normalization into the
    /// real-space potential multiplication so all 1D FFT stages run unscaled.
    v_scaled: Vec<f64>,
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
    /// Thread pool used when `effective_threading == OverBands` and `active_workers > 1`.
    over_bands_pool: Option<Pool>,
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
        if v_real.len() != sphere.box_len() {
            return Err(FftBenchError::PotentialLenMismatch {
                expected: sphere.box_len(),
                actual: v_real.len(),
            });
        }

        let nranks = g_layout.nranks();
        let rank = g_layout.rank();
        let band_dist = BandDistribution::new(g_layout.n_bands(), nranks, rank)?;
        let n_bands_local = band_dist.n_bands_local();
        let n_g_local = g_layout.n_g_local();
        let n_g_global = g_layout.n_g_global();

        let effective_threading = match config.threading {
            ThreadingMode::OverBands => ThreadingMode::OverBands,
            ThreadingMode::InsideFft => ThreadingMode::InsideFft,
            ThreadingMode::Auto => {
                if n_bands_local >= config.n_threads {
                    ThreadingMode::OverBands
                } else {
                    ThreadingMode::InsideFft
                }
            }
        };

        let inv_n = 1.0 / (sphere.box_len() as f64);
        let v_scaled: Vec<f64> = v_real.iter().map(|&v| v * inv_n).collect();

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

        let total_band_elems = n_g_global * n_bands_local;
        let recv_buf = vec![Complex64::new(0.0, 0.0); total_band_elems];
        let psi_band = vec![Complex64::new(0.0, 0.0); total_band_elems];
        let send_buf = vec![Complex64::new(0.0, 0.0); total_band_elems];

        let (over_bands_pool, workers) = match effective_threading {
            ThreadingMode::OverBands => {
                let active_workers = config.n_threads.min(n_bands_local.max(1));
                let pool = if active_workers > 1 {
                    Some(
                        Pool::builder()
                            .threads(active_workers)
                            .build()
                            .map_err(|e| FftBenchError::ThreadPool(e.to_string()))?,
                    )
                } else {
                    None
                };
                let base = n_bands_local / active_workers;
                let rem = n_bands_local % active_workers;
                let mut workers = Vec::with_capacity(active_workers);
                let mut start = 0usize;
                for w in 0..active_workers {
                    let count = base + usize::from(w < rem);
                    let engine = build_cpu_engine(1, config.backend)?;
                    workers.push(WorkerState::new(
                        &sphere,
                        start..start + count,
                        config.batch_size,
                        config.skip_mode,
                        engine,
                    ));
                    start += count;
                }
                (pool, workers)
            }
            ThreadingMode::InsideFft => {
                let engine = build_cpu_engine(config.n_threads, config.backend)?;
                let worker = WorkerState::new(
                    &sphere,
                    0..n_bands_local,
                    config.batch_size,
                    config.skip_mode,
                    engine,
                );
                (None, vec![worker])
            }
            ThreadingMode::Auto => unreachable!("resolved above"),
        };

        let worker_shares = vec![1usize; workers.len()];

        Ok(Self {
            sphere,
            g_layout,
            band_dist,
            config,
            effective_threading,
            ndim_opts: CachedNDimOpts::new(),
            v_scaled,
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

    /// Underlying integer sphere.
    pub fn sphere(&self) -> &GSphere {
        &self.sphere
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

    /// Effective threading mode after resolving [`ThreadingMode::Auto`].
    pub const fn effective_threading(&self) -> ThreadingMode {
        self.effective_threading
    }

    /// Exact integer 1D FFT line counts per axis for this plan's skip mode.
    pub fn line_counts(&self) -> LineCounts {
        self.sphere.line_counts(self.config.skip_mode)
    }

    /// Total number of cached `tenferro-fft` plan entries across all workers.
    pub fn cached_plan_entries(&self) -> usize {
        self.workers
            .iter()
            .map(|w| w.executor.cache_stats().entries)
            .sum()
    }

    /// Execute one complete round trip (`G sphere -> box -> *V(r) -> sphere`),
    /// returning timing breakdown (transpose vs. local FFT) and also recording
    /// the exact count of 1D FFT lines executed per axis on one band in one direction.
    pub fn apply_timed(
        &mut self,
        comm: &dyn Comm,
        psi: &WaveBlockG,
        out: &mut WaveBlockG,
    ) -> Result<RoundTripTiming, FftBenchError> {
        let (timing, _) = self.apply_timed_with_line_audit(comm, psi, out)?;
        Ok(timing)
    }

    /// Same as [`Self::apply_timed`], additionally returning the audited exact
    /// total number of 1D FFT lines executed across all local bands in one
    /// direction (`G -> r`) and in the reverse direction (`r -> G`), `[fwd, bwd]`.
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
        self.unpack_forward();
        let transpose_forward = t_fwd.elapsed();

        // 2. Local whole-band 3D FFTs + multiplication by V(r).
        let t_fft = Instant::now();
        let line_audit = self.run_local_ffts()?;
        let local_fft = t_fft.elapsed();

        // 3. Backward transpose: band-distributed -> G-distributed.
        let t_bwd = Instant::now();
        self.pack_backward();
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
                transpose_backward,
                total,
            },
            line_audit,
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

        for _ in 0..iters {
            comm.barrier()?;
            let timing = self.apply_timed(comm, psi, out)?;
            let fwd_s = comm.all_reduce_max_f64(timing.transpose_forward.as_secs_f64())?;
            let fft_s = comm.all_reduce_max_f64(timing.local_fft.as_secs_f64())?;
            let bwd_s = comm.all_reduce_max_f64(timing.transpose_backward.as_secs_f64())?;
            let tr_s = comm.all_reduce_max_f64(timing.transpose_total().as_secs_f64())?;
            let tot_s = comm.all_reduce_max_f64(timing.total.as_secs_f64())?;

            samples.push(RoundTripTiming {
                transpose_forward: Duration::from_secs_f64(fwd_s),
                local_fft: Duration::from_secs_f64(fft_s),
                transpose_backward: Duration::from_secs_f64(bwd_s),
                total: Duration::from_secs_f64(tot_s),
            });
            total_secs.push(tot_s);
            transpose_secs.push(tr_s);
            local_fft_secs.push(fft_s);
        }

        Ok(BenchmarkReport {
            effective_threading: self.effective_threading,
            line_counts: self.line_counts(),
            total: DurationSummary::from_secs(&total_secs),
            transpose: DurationSummary::from_secs(&transpose_secs),
            local_fft: DurationSummary::from_secs(&local_fft_secs),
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
    /// into `psi_band` (`[n_g_global, n_bands_local]` in rank-grouped G order).
    fn unpack_forward(&mut self) {
        let n_bands_local = self.band_dist.n_bands_local();
        if n_bands_local == 0 {
            return;
        }
        let n_g_global = self.g_layout.n_g_global();
        let nranks = self.g_layout.nranks();
        let g_offsets = self.g_layout.rank_g_offsets();

        for (src, &dst_g_offset) in g_offsets.iter().enumerate().take(nranks) {
            let src_g = self.g_layout.n_g_of_rank(src);
            if src_g == 0 {
                continue;
            }
            let recv_base = dst_g_offset * n_bands_local;
            for lb in 0..n_bands_local {
                let s0 = recv_base + lb * src_g;
                let d0 = lb * n_g_global + dst_g_offset;
                self.psi_band[d0..d0 + src_g].copy_from_slice(&self.recv_buf[s0..s0 + src_g]);
            }
        }
    }

    /// Pack worker outputs `[n_g_global, worker_bands]` into `send_buf`
    /// grouped by destination rank `[n_g(dst), n_bands_local]`.
    fn pack_backward(&mut self) {
        let n_bands_local = self.band_dist.n_bands_local();
        if n_bands_local == 0 {
            return;
        }
        let n_g_global = self.g_layout.n_g_global();
        let nranks = self.g_layout.nranks();
        let g_offsets = self.g_layout.rank_g_offsets();

        for worker in &self.workers {
            let b_start = worker.band_range.start;
            let b_len = worker.band_range.len();
            for (dst, &src_g_offset) in g_offsets.iter().enumerate().take(nranks) {
                let dst_g = self.g_layout.n_g_of_rank(dst);
                if dst_g == 0 {
                    continue;
                }
                let send_base = src_g_offset * n_bands_local;
                for local_w in 0..b_len {
                    let lb = b_start + local_w;
                    let s0 = local_w * n_g_global + src_g_offset;
                    let d0 = send_base + lb * dst_g;
                    self.send_buf[d0..d0 + dst_g]
                        .copy_from_slice(&worker.out_bands[s0..s0 + dst_g]);
                }
            }
        }
    }

    fn run_local_ffts(&mut self) -> Result<[[usize; 3]; 2], FftBenchError> {
        let n_bands_local = self.band_dist.n_bands_local();
        if n_bands_local == 0 {
            return Ok([[0; 3]; 2]);
        }

        let sphere = &self.sphere;
        let perm_box = self.g_layout.perm_box_indices();
        let perm_stick = self.g_layout.perm_stick_i0_indices();
        let psi_band = &self.psi_band;
        let v_scaled = &self.v_scaled;
        let ndim_opts = &self.ndim_opts;
        let skip_mode = self.config.skip_mode;
        let batch_size = self.config.batch_size;

        let mut total_audit = [[0usize; 3]; 2];
        let active_workers = self.workers.len();

        if let Some(pool) = &self.over_bands_pool {
            let exec = Exec::new(pool, active_workers)
                .map_err(|e| FftBenchError::ThreadPool(e.to_string()))?;
            let shares = &self.worker_shares[..active_workers];
            exec.fork_sized_slots(
                shares,
                &mut self.workers[..active_workers],
                |_, worker, _| match execute_worker_bands(
                    worker, sphere, perm_box, perm_stick, psi_band, v_scaled, ndim_opts, skip_mode,
                    batch_size,
                ) {
                    Ok(counts) => {
                        worker.last_audit = counts;
                        worker.last_error = None;
                    }
                    Err(err) => {
                        worker.last_audit = [[0; 3]; 2];
                        worker.last_error = Some(err);
                    }
                },
            )
            .map_err(|e| FftBenchError::ThreadPool(e.to_string()))?;

            for worker in &mut self.workers {
                if let Some(err) = worker.last_error.take() {
                    return Err(err);
                }
                for dir in 0..2 {
                    for axis in 0..3 {
                        total_audit[dir][axis] += worker.last_audit[dir][axis];
                    }
                }
            }
        } else {
            total_audit = execute_worker_bands(
                &mut self.workers[0],
                sphere,
                perm_box,
                perm_stick,
                psi_band,
                v_scaled,
                ndim_opts,
                skip_mode,
                batch_size,
            )?;
        }

        Ok(total_audit)
    }
}

/// Build a `CpuEngine` configured with `n_threads` and the selected FFT backend.
fn build_cpu_engine(n_threads: usize, backend: FftBackendKind) -> Result<CpuEngine, FftBenchError> {
    #[allow(unused_mut)]
    let mut engine = if n_threads <= 1 {
        CpuEngine::serial()
    } else {
        let pool = Pool::builder()
            .threads(n_threads)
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
    sphere: &GSphere,
    perm_box: &[usize],
    perm_stick: &[usize],
    psi_band: &[Complex64],
    v_scaled: &[f64],
    ndim_opts: &CachedNDimOpts,
    skip_mode: SkipMode,
    batch_size: usize,
) -> Result<[[usize; 3]; 2], FftBenchError> {
    let n_g = sphere.n_g();
    let total_bands = worker.band_range.len();
    let global_band_start = worker.band_range.start;
    let mut audit = [[0usize; 3]; 2];

    let mut local_start = 0usize;
    while local_start < total_bands {
        let b_count = batch_size.min(total_bands - local_start);
        let in_slice = &psi_band[(global_band_start + local_start) * n_g
            ..(global_band_start + local_start + b_count) * n_g];
        let out_slice = &mut worker.out_bands[local_start * n_g..(local_start + b_count) * n_g];

        let batch_audit = match skip_mode {
            SkipMode::None => run_batch_full_box(
                &mut worker.executor,
                &mut worker.engine,
                &mut worker.box_buf,
                sphere,
                perm_box,
                v_scaled,
                ndim_opts,
                in_slice,
                out_slice,
                b_count,
            )?,
            SkipMode::FirstAxis => run_batch_skip_first(
                &mut worker.executor,
                &mut worker.engine,
                &mut worker.box_buf,
                &mut worker.sticks_buf,
                sphere,
                perm_stick,
                v_scaled,
                ndim_opts,
                in_slice,
                out_slice,
                b_count,
            )?,
            SkipMode::FirstTwoAxes => run_batch_skip_first_two(
                &mut worker.executor,
                &mut worker.engine,
                &mut worker.box_buf,
                &mut worker.sticks_buf,
                sphere,
                perm_stick,
                v_scaled,
                in_slice,
                out_slice,
                b_count,
            )?,
        };

        for dir in 0..2 {
            for axis in 0..3 {
                audit[dir][axis] += batch_audit[dir][axis];
            }
        }
        local_start += b_count;
    }

    Ok(audit)
}

#[allow(clippy::too_many_arguments)]
fn run_batch_full_box(
    executor: &mut FftExecutor,
    engine: &mut CpuEngine,
    box_buf: &mut [Complex64],
    sphere: &GSphere,
    perm_box: &[usize],
    v_scaled: &[f64],
    ndim_opts: &CachedNDimOpts,
    in_bands: &[Complex64],
    out_bands: &mut [Complex64],
    b_count: usize,
) -> Result<[[usize; 3]; 2], FftBenchError> {
    let [n0, n1, n2] = sphere.box_dims();
    let box_len = sphere.box_len();
    let n_g = sphere.n_g();
    let active_box = &mut box_buf[..box_len * b_count];

    // Scatter sphere -> full 3D box.
    active_box.fill(Complex64::new(0.0, 0.0));
    for lb in 0..b_count {
        let src = &in_bands[lb * n_g..(lb + 1) * n_g];
        let dst = &mut active_box[lb * box_len..(lb + 1) * box_len];
        for (&idx, &val) in perm_box.iter().zip(src.iter()) {
            dst[idx] = val;
        }
    }

    // 3D IFFT (G -> r), unscaled (`FftNorm::Forward`).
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

    // Multiply by pre-scaled real potential V(r) / N.
    for lb in 0..b_count {
        let grid = &mut active_box[lb * box_len..(lb + 1) * box_len];
        for (cell, &v) in grid.iter_mut().zip(v_scaled.iter()) {
            *cell *= v;
        }
    }

    // 3D FFT (r -> G), unscaled (`FftNorm::Backward`, since 1/N is in v_scaled).
    {
        let view =
            TypedTensorViewMut::from_slice([n0, n1, n2, b_count], box_strides, 0, active_box)?;
        executor.fftn_in_place(
            TypedTensorWrite::from_view(view).into_tensor_write(),
            &ndim_opts.fft_210,
            engine,
        )?;
    }

    // Gather box -> sphere.
    for lb in 0..b_count {
        let src = &active_box[lb * box_len..(lb + 1) * box_len];
        let dst = &mut out_bands[lb * n_g..(lb + 1) * n_g];
        for (dst_val, &idx) in dst.iter_mut().zip(perm_box.iter()) {
            *dst_val = src[idx];
        }
    }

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
    v_scaled: &[f64],
    ndim_opts: &CachedNDimOpts,
    in_bands: &[Complex64],
    out_bands: &mut [Complex64],
    b_count: usize,
) -> Result<[[usize; 3]; 2], FftBenchError> {
    let [n0, n1, n2] = sphere.box_dims();
    let box_len = sphere.box_len();
    let n_g = sphere.n_g();
    let sticks = sphere.sticks();
    let n_sticks = sticks.len();
    let stick_band_len = n0 * n_sticks;
    let active_sticks = &mut sticks_buf[..stick_band_len * b_count];
    let active_box = &mut box_buf[..box_len * b_count];

    // 1. Scatter sphere -> compact active sticks `[n0, n_sticks * b_count]`.
    active_sticks.fill(Complex64::new(0.0, 0.0));
    for lb in 0..b_count {
        let src = &in_bands[lb * n_g..(lb + 1) * n_g];
        let dst = &mut active_sticks[lb * stick_band_len..(lb + 1) * stick_band_len];
        for (&idx, &val) in perm_stick.iter().zip(src.iter()) {
            dst[idx] = val;
        }
    }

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

    // 3. Scatter transformed sticks into zeroed full box.
    active_box.fill(Complex64::new(0.0, 0.0));
    for lb in 0..b_count {
        let src_sticks = &active_sticks[lb * stick_band_len..(lb + 1) * stick_band_len];
        let dst_box = &mut active_box[lb * box_len..(lb + 1) * box_len];
        for (s_idx, stick) in sticks.iter().enumerate() {
            let s0 = s_idx * n0;
            let d0 = stick.box_stick_offset;
            dst_box[d0..d0 + n0].copy_from_slice(&src_sticks[s0..s0 + n0]);
        }
    }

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
    for lb in 0..b_count {
        let grid = &mut active_box[lb * box_len..(lb + 1) * box_len];
        for (cell, &v) in grid.iter_mut().zip(v_scaled.iter()) {
            *cell *= v;
        }
    }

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
    for lb in 0..b_count {
        let src_box = &active_box[lb * box_len..(lb + 1) * box_len];
        let dst_sticks = &mut active_sticks[lb * stick_band_len..(lb + 1) * stick_band_len];
        for (s_idx, stick) in sticks.iter().enumerate() {
            let s0 = stick.box_stick_offset;
            let d0 = s_idx * n0;
            dst_sticks[d0..d0 + n0].copy_from_slice(&src_box[s0..s0 + n0]);
        }
    }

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
    for lb in 0..b_count {
        let src = &active_sticks[lb * stick_band_len..(lb + 1) * stick_band_len];
        let dst = &mut out_bands[lb * n_g..(lb + 1) * n_g];
        for (dst_val, &idx) in dst.iter_mut().zip(perm_stick.iter()) {
            *dst_val = src[idx];
        }
    }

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
    v_scaled: &[f64],
    in_bands: &[Complex64],
    out_bands: &mut [Complex64],
    b_count: usize,
) -> Result<[[usize; 3]; 2], FftBenchError> {
    let [n0, n1, n2] = sphere.box_dims();
    let box_len = sphere.box_len();
    let n_g = sphere.n_g();
    let sticks = sphere.sticks();
    let n_sticks = sticks.len();
    let stick_band_len = n0 * n_sticks;
    let active_sticks = &mut sticks_buf[..stick_band_len * b_count];
    let active_box = &mut box_buf[..box_len * b_count];
    let active_i2_ranges = sphere.active_i2_ranges();

    // 1. Scatter sphere -> compact active sticks `[n0, n_sticks * b_count]`.
    active_sticks.fill(Complex64::new(0.0, 0.0));
    for lb in 0..b_count {
        let src = &in_bands[lb * n_g..(lb + 1) * n_g];
        let dst = &mut active_sticks[lb * stick_band_len..(lb + 1) * stick_band_len];
        for (&idx, &val) in perm_stick.iter().zip(src.iter()) {
            dst[idx] = val;
        }
    }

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

    // 3. Scatter transformed sticks into zeroed box (inactive sticks & slabs stay 0).
    active_box.fill(Complex64::new(0.0, 0.0));
    for lb in 0..b_count {
        let src_sticks = &active_sticks[lb * stick_band_len..(lb + 1) * stick_band_len];
        let dst_box = &mut active_box[lb * box_len..(lb + 1) * box_len];
        for (s_idx, stick) in sticks.iter().enumerate() {
            let s0 = s_idx * n0;
            let d0 = stick.box_stick_offset;
            dst_box[d0..d0 + n0].copy_from_slice(&src_sticks[s0..s0 + n0]);
        }
    }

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
    for lb in 0..b_count {
        let grid = &mut active_box[lb * box_len..(lb + 1) * box_len];
        for (cell, &v) in grid.iter_mut().zip(v_scaled.iter()) {
            *cell *= v;
        }
    }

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
    for lb in 0..b_count {
        let src_box = &active_box[lb * box_len..(lb + 1) * box_len];
        let dst_sticks = &mut active_sticks[lb * stick_band_len..(lb + 1) * stick_band_len];
        for (s_idx, stick) in sticks.iter().enumerate() {
            let s0 = stick.box_stick_offset;
            let d0 = s_idx * n0;
            dst_sticks[d0..d0 + n0].copy_from_slice(&src_box[s0..s0 + n0]);
        }
    }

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
    for lb in 0..b_count {
        let src = &active_sticks[lb * stick_band_len..(lb + 1) * stick_band_len];
        let dst = &mut out_bands[lb * n_g..(lb + 1) * n_g];
        for (dst_val, &idx) in dst.iter_mut().zip(perm_stick.iter()) {
            *dst_val = src[idx];
        }
    }

    Ok([
        [n_sticks * b_count, fwd_axis1_lines, n0 * n1 * b_count],
        [n_sticks * b_count, bwd_axis1_lines, n0 * n1 * b_count],
    ])
}
