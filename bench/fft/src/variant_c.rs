//! Variant (c): sphere columns only with a single exchange.
//!
//! Each rank starts with whole stored sphere columns (the GEMM layout), does
//! the axis-0 transform locally, exchanges the active columns once to an
//! axis-0 plane decomposition, does the axis-1/axis-2 transforms locally,
//! multiplies by `V(r)`, and reverses the sequence.

use std::ops::Range;
use std::time::{Duration, Instant};

use num_complex::Complex64;
use tenferro_cpu::CpuEngine;
use tenferro_fft::{FftExecutor, FftNorm, FftOptions};
use tenferro_tensor::{TypedTensorViewMut, TypedTensorWrite};

use crate::comm::Comm;
use crate::error::FftBenchError;
use crate::layout::{GDistributedLayout, WaveBlockG};
use crate::sphere::{GSphere, LineCounts, SkipMode, wrap_index};
use crate::sphere_map::{SphereMap, WavefunctionMode};
use crate::variant_a::{
    BenchmarkReport, DurationSummary, FftBackendKind, RoundTripTiming, ThreadingMode,
    build_cpu_engine, for_chunks_mut_on_engine,
};

/// Configuration for a [`VariantCPlan`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VariantCConfig {
    /// Number of threads inside the local FFTs.
    pub n_threads: usize,
    /// Number of complex FFT lanes (bands, or band pairs at Γ) per batch.
    pub batch_size: usize,
    /// `tenferro-fft` backend (RustFFT or optional FFTW).
    pub backend: FftBackendKind,
    /// Full sphere or real-Γ half sphere with two bands packed per FFT.
    pub mode: WavefunctionMode,
}

impl Default for VariantCConfig {
    fn default() -> Self {
        Self {
            n_threads: 1,
            batch_size: usize::MAX,
            backend: FftBackendKind::RustFft,
            mode: WavefunctionMode::Full,
        }
    }
}

struct BatchMeta {
    lane_start: usize,
    n_lanes: usize,
    fwd_send_counts: Vec<usize>,
    fwd_send_displs: Vec<usize>,
    fwd_recv_counts: Vec<usize>,
    fwd_recv_displs: Vec<usize>,
    bwd_send_counts: Vec<usize>,
    bwd_send_displs: Vec<usize>,
    bwd_recv_counts: Vec<usize>,
    bwd_recv_displs: Vec<usize>,
}

/// Preallocated plan for variant (c) on one rank.
pub struct VariantCPlan {
    map: SphereMap,
    g_layout: GDistributedLayout,
    config: VariantCConfig,
    engine: CpuEngine,
    executor: FftExecutor,
    n_bands: usize,
    n_lanes_total: usize,
    n_local_sticks: usize,
    rank_active_sticks: Vec<Vec<usize>>,
    local_plus_stick: Vec<usize>,
    local_plus_i0: Vec<usize>,
    local_minus_stick: Vec<Option<usize>>,
    local_minus_i0: Vec<Option<usize>>,
    r0_ranges: Vec<Range<usize>>,
    r0_count: usize,
    batches: Vec<BatchMeta>,
    v_scaled_local: Vec<f64>,
    stick_buf: Vec<Complex64>,
    box_buf: Vec<Complex64>,
    send_buf: Vec<Complex64>,
    recv_buf: Vec<Complex64>,
    ifft0: FftOptions,
    fft0: FftOptions,
    ifft1: FftOptions,
    fft1: FftOptions,
    ifft2: FftOptions,
    fft2: FftOptions,
}

impl VariantCPlan {
    /// Construct a preallocated variant (c) plan.
    pub fn new(
        sphere: GSphere,
        g_layout: GDistributedLayout,
        v_real: &[f64],
        config: VariantCConfig,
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
        let [n0, n1, n2] = full.box_dims();
        if nranks > n0 {
            return Err(FftBenchError::PlaneCountExceeded { nranks, planes: n0 });
        }

        // Owner rank of every stored G vector.
        let mut owner_by_g = vec![usize::MAX; stored.n_g()];
        for r in 0..nranks {
            for &g in g_layout.rank_g_indices(r) {
                owner_by_g[g] = r;
            }
        }

        // Map each full-sphere stick to its owner rank and local active index.
        let mut full_stick_lookup = std::collections::BTreeMap::new();
        for (s_idx, stick) in full.sticks().iter().enumerate() {
            full_stick_lookup.insert((stick.i2, stick.i1), s_idx);
        }
        let mut rank_active_sticks: Vec<Vec<usize>> = vec![Vec::new(); nranks];
        for stick in stored.sticks() {
            let owner = owner_by_g[stick.g_range.start];
            debug_assert!(stick.g_range.clone().all(|g| owner_by_g[g] == owner));
            if !map.is_real_gamma() {
                let fs = full_stick_lookup[&(stick.i2, stick.i1)];
                rank_active_sticks[owner].push(fs);
            } else if stick.g1 == 0 && stick.g2 == 0 {
                let fs = full_stick_lookup[&(0, 0)];
                rank_active_sticks[owner].push(fs);
            } else {
                let plus = full_stick_lookup[&(stick.i2, stick.i1)];
                let minus =
                    full_stick_lookup[&(wrap_index(-stick.g2, n2), wrap_index(-stick.g1, n1))];
                rank_active_sticks[owner].push(plus);
                rank_active_sticks[owner].push(minus);
            }
        }
        let mut full_stick_owner = vec![(usize::MAX, usize::MAX); full.sticks().len()];
        for (r, sticks) in rank_active_sticks.iter().enumerate() {
            for (local_idx, &fs) in sticks.iter().enumerate() {
                debug_assert_eq!(full_stick_owner[fs], (usize::MAX, usize::MAX));
                full_stick_owner[fs] = (r, local_idx);
            }
        }
        debug_assert!(full_stick_owner.iter().all(|&(r, _)| r != usize::MAX));

        let n_local_sticks = rank_active_sticks[rank].len();
        let n_g_local = g_layout.n_g_local();
        let mut local_plus_stick = Vec::with_capacity(n_g_local);
        let mut local_plus_i0 = Vec::with_capacity(n_g_local);
        let mut local_minus_stick = Vec::with_capacity(n_g_local);
        let mut local_minus_i0 = Vec::with_capacity(n_g_local);
        for &canon_idx in g_layout.local_g_indices() {
            let plus_full = map.plus_stick(canon_idx);
            let (plus_owner, plus_local) = full_stick_owner[plus_full];
            debug_assert_eq!(plus_owner, rank);
            local_plus_stick.push(plus_local);
            local_plus_i0.push(map.plus_i0(canon_idx));
            match map.minus_stick(canon_idx) {
                Some(minus_full) => {
                    let (minus_owner, minus_local) = full_stick_owner[minus_full];
                    debug_assert_eq!(minus_owner, rank);
                    local_minus_stick.push(Some(minus_local));
                    local_minus_i0.push(map.minus_i0(canon_idx));
                }
                None => {
                    local_minus_stick.push(None);
                    local_minus_i0.push(None);
                }
            }
        }

        // Contiguous partition of the n0 planes across ranks.
        let base = n0 / nranks;
        let rem = n0 % nranks;
        let mut r0_ranges = Vec::with_capacity(nranks);
        let mut start = 0usize;
        for r in 0..nranks {
            let count = base + usize::from(r < rem);
            r0_ranges.push(start..start + count);
            start += count;
        }
        let r0_start = r0_ranges[rank].start;
        let r0_count = r0_ranges[rank].len();

        let n_bands = g_layout.n_bands();
        let n_lanes_total = config.mode.n_lanes(n_bands);
        let mut batches = Vec::new();
        let mut lane_start = 0usize;
        while lane_start < n_lanes_total {
            let n_lanes = config.batch_size.min(n_lanes_total - lane_start);
            let mut fwd_send_counts = Vec::with_capacity(nranks);
            let mut fwd_send_displs = Vec::with_capacity(nranks);
            let mut fwd_recv_counts = Vec::with_capacity(nranks);
            let mut fwd_recv_displs = Vec::with_capacity(nranks);
            let mut send_off = 0usize;
            let mut recv_off = 0usize;
            for d in 0..nranks {
                fwd_send_displs.push(send_off);
                let count = n_lanes * n_local_sticks * r0_ranges[d].len();
                fwd_send_counts.push(count);
                send_off += count;

                fwd_recv_displs.push(recv_off);
                let count = n_lanes * rank_active_sticks[d].len() * r0_count;
                fwd_recv_counts.push(count);
                recv_off += count;
            }
            let bwd_send_counts = fwd_recv_counts.clone();
            let bwd_send_displs = fwd_recv_displs.clone();
            let bwd_recv_counts = fwd_send_counts.clone();
            let bwd_recv_displs = fwd_send_displs.clone();
            batches.push(BatchMeta {
                lane_start,
                n_lanes,
                fwd_send_counts,
                fwd_send_displs,
                fwd_recv_counts,
                fwd_recv_displs,
                bwd_send_counts,
                bwd_send_displs,
                bwd_recv_counts,
                bwd_recv_displs,
            });
            lane_start += n_lanes;
        }

        let n0_local = r0_count;
        let spatial_len = n0_local * n1 * n2;
        let box_len = full.box_len();
        let mut v_scaled_local = vec![0.0_f64; spatial_len];
        let inv_n = 1.0 / (box_len as f64);
        for i2 in 0..n2 {
            for i1 in 0..n1 {
                for r0_local in 0..n0_local {
                    let global_r0 = r0_start + r0_local;
                    let global_idx = global_r0 + n0 * (i1 + n1 * i2);
                    let local_idx = r0_local + n0_local * (i1 + n1 * i2);
                    v_scaled_local[local_idx] = v_real[global_idx] * inv_n;
                }
            }
        }

        let max_lanes = batches.iter().map(|b| b.n_lanes).max().unwrap_or(0);
        let max_send = batches
            .iter()
            .map(|b| {
                b.fwd_send_counts
                    .iter()
                    .sum::<usize>()
                    .max(b.bwd_send_counts.iter().sum::<usize>())
            })
            .max()
            .unwrap_or(0);
        let max_recv = batches
            .iter()
            .map(|b| {
                b.fwd_recv_counts
                    .iter()
                    .sum::<usize>()
                    .max(b.bwd_recv_counts.iter().sum::<usize>())
            })
            .max()
            .unwrap_or(0);

        let engine = build_cpu_engine(config.n_threads, config.backend, nranks == 1)?;
        Ok(Self {
            map,
            g_layout,
            config,
            engine,
            executor: FftExecutor::default(),
            n_bands,
            n_lanes_total,
            n_local_sticks,
            rank_active_sticks,
            local_plus_stick,
            local_plus_i0,
            local_minus_stick,
            local_minus_i0,
            r0_ranges,
            r0_count,
            batches,
            v_scaled_local,
            stick_buf: bytemuck::allocation::zeroed_vec(n0 * n_local_sticks * max_lanes),
            box_buf: bytemuck::allocation::zeroed_vec(spatial_len * max_lanes),
            send_buf: bytemuck::allocation::zeroed_vec(max_send),
            recv_buf: bytemuck::allocation::zeroed_vec(max_recv),
            ifft0: FftOptions::default().axis(0).norm(FftNorm::Forward),
            fft0: FftOptions::default().axis(0).norm(FftNorm::Backward),
            ifft1: FftOptions::default().axis(1).norm(FftNorm::Forward),
            fft1: FftOptions::default().axis(1).norm(FftNorm::Backward),
            ifft2: FftOptions::default().axis(2).norm(FftNorm::Forward),
            fft2: FftOptions::default().axis(2).norm(FftNorm::Backward),
        })
    }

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
    pub const fn config(&self) -> VariantCConfig {
        self.config
    }

    /// Engine owning the plan's thread team (serial when `n_threads <= 1`).
    /// Callers can reuse it for other contractions so the rank has one team
    /// instead of two.
    pub fn shared_engine_mut(&mut self) -> &mut CpuEngine {
        &mut self.engine
    }

    /// Exact 1D FFT line counts per axis (one direction, one lane).
    pub fn line_counts(&self) -> LineCounts {
        self.map.line_counts(SkipMode::FirstTwoAxes)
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
        let mut load_imbalance = Duration::ZERO;
        let mut transpose_backward = Duration::ZERO;
        let mut line_counts = [[0usize; 3]; 2];

        let full = self.map.full();
        let [n0, n1, n2] = full.box_dims();
        let n0_local = self.r0_count;
        let spatial_len = n0_local * n1 * n2;
        let mode = self.config.mode;
        let n_bands = self.n_bands;
        let n_g_local = self.g_layout.n_g_local();
        let n_local_sticks = self.n_local_sticks;

        for b in 0..self.batches.len() {
            let lane_start = self.batches[b].lane_start;
            let n_lanes = self.batches[b].n_lanes;
            let batch_band_start = match mode {
                WavefunctionMode::Full => lane_start,
                WavefunctionMode::RealGamma => 2 * lane_start,
            };
            let batch_band_count = match mode {
                WavefunctionMode::Full => n_lanes,
                WavefunctionMode::RealGamma => (2 * n_lanes).min(n_bands - batch_band_start),
            };

            let stick_len = n0 * n_local_sticks * n_lanes;
            let box_len = spatial_len * n_lanes;
            let fwd_send_len: usize = self.batches[b].fwd_send_counts.iter().sum();
            let fwd_recv_len: usize = self.batches[b].fwd_recv_counts.iter().sum();
            let bwd_send_len: usize = self.batches[b].bwd_send_counts.iter().sum();
            let bwd_recv_len: usize = self.batches[b].bwd_recv_counts.iter().sum();

            let t_local = Instant::now();
            pack_input_to_sticks(
                &mut self.engine,
                mode,
                n0,
                n_local_sticks,
                lane_start,
                n_bands,
                n_g_local,
                &self.local_plus_stick,
                &self.local_plus_i0,
                &self.local_minus_stick,
                &self.local_minus_i0,
                psi.as_slice(),
                &mut self.stick_buf[..stick_len],
            )?;
            if n_local_sticks > 0 {
                line_counts[0][0] += axis0_transform(
                    &mut self.executor,
                    &mut self.engine,
                    &mut self.stick_buf[..stick_len],
                    n0,
                    n_local_sticks * n_lanes,
                    &self.ifft0,
                )?;
            }
            local_fft += t_local.elapsed();

            let t_fwd = Instant::now();
            pack_forward_send(
                n_lanes,
                n0,
                n_local_sticks,
                &self.r0_ranges,
                &self.batches[b].fwd_send_displs,
                &self.stick_buf[..stick_len],
                &mut self.send_buf[..fwd_send_len],
            );
            comm.all_to_all_v(
                &self.send_buf[..fwd_send_len],
                &self.batches[b].fwd_send_counts,
                &self.batches[b].fwd_send_displs,
                &mut self.recv_buf[..fwd_recv_len],
                &self.batches[b].fwd_recv_counts,
                &self.batches[b].fwd_recv_displs,
            )?;
            unpack_forward_recv(
                n_lanes,
                n0_local,
                n1,
                n2,
                self.r0_count,
                &self.rank_active_sticks,
                full.sticks(),
                &self.batches[b].fwd_recv_displs,
                &self.recv_buf[..fwd_recv_len],
                &mut self.box_buf[..box_len],
            );
            transpose_forward += t_fwd.elapsed();

            let t_local2 = Instant::now();
            line_counts[0][1] += axis1_transform(
                &mut self.executor,
                &mut self.engine,
                &mut self.box_buf[..box_len],
                n0_local,
                n1,
                n2,
                n_lanes,
                full.active_i2(),
                &self.ifft1,
            )?;
            line_counts[0][2] += axis2_transform(
                &mut self.executor,
                &mut self.engine,
                &mut self.box_buf[..box_len],
                n0_local,
                n1,
                n2,
                n_lanes,
                &self.ifft2,
            )?;
            multiply_potential(
                &mut self.engine,
                &mut self.box_buf[..box_len],
                spatial_len,
                &self.v_scaled_local,
            )?;
            line_counts[1][2] += axis2_transform(
                &mut self.executor,
                &mut self.engine,
                &mut self.box_buf[..box_len],
                n0_local,
                n1,
                n2,
                n_lanes,
                &self.fft2,
            )?;
            line_counts[1][1] += axis1_transform(
                &mut self.executor,
                &mut self.engine,
                &mut self.box_buf[..box_len],
                n0_local,
                n1,
                n2,
                n_lanes,
                full.active_i2(),
                &self.fft1,
            )?;
            local_fft += t_local2.elapsed();

            let t_imb = Instant::now();
            comm.barrier()?;
            load_imbalance += t_imb.elapsed();

            let t_bwd = Instant::now();
            pack_backward_send(
                n_lanes,
                n0_local,
                n1,
                n2,
                self.r0_count,
                &self.rank_active_sticks,
                full.sticks(),
                &self.batches[b].bwd_send_displs,
                &self.box_buf[..box_len],
                &mut self.send_buf[..bwd_send_len],
            );
            comm.all_to_all_v(
                &self.send_buf[..bwd_send_len],
                &self.batches[b].bwd_send_counts,
                &self.batches[b].bwd_send_displs,
                &mut self.recv_buf[..bwd_recv_len],
                &self.batches[b].bwd_recv_counts,
                &self.batches[b].bwd_recv_displs,
            )?;
            unpack_backward_recv(
                n_lanes,
                n0,
                n_local_sticks,
                &self.r0_ranges,
                &self.batches[b].bwd_recv_displs,
                &self.recv_buf[..bwd_recv_len],
                &mut self.stick_buf[..stick_len],
            );
            transpose_backward += t_bwd.elapsed();

            let t_local3 = Instant::now();
            if n_local_sticks > 0 {
                line_counts[1][0] += axis0_transform(
                    &mut self.executor,
                    &mut self.engine,
                    &mut self.stick_buf[..stick_len],
                    n0,
                    n_local_sticks * n_lanes,
                    &self.fft0,
                )?;
            }
            let out_start = batch_band_start * n_g_local;
            let out_end = (batch_band_start + batch_band_count) * n_g_local;
            gather_sticks_to_output(
                &mut self.engine,
                mode,
                n0,
                n_local_sticks,
                n_g_local,
                &self.local_plus_stick,
                &self.local_plus_i0,
                &self.local_minus_stick,
                &self.local_minus_i0,
                &self.stick_buf[..stick_len],
                &mut out.as_mut_slice()[out_start..out_end],
            )?;
            local_fft += t_local3.elapsed();
        }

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

#[allow(clippy::too_many_arguments)]
fn pack_input_to_sticks(
    engine: &mut CpuEngine,
    mode: WavefunctionMode,
    n0: usize,
    n_local_sticks: usize,
    lane_start: usize,
    n_bands: usize,
    n_g_local: usize,
    local_plus_stick: &[usize],
    local_plus_i0: &[usize],
    local_minus_stick: &[Option<usize>],
    local_minus_i0: &[Option<usize>],
    psi_data: &[Complex64],
    stick_buf: &mut [Complex64],
) -> Result<(), FftBenchError> {
    if n_local_sticks == 0 || n_g_local == 0 {
        return Ok(());
    }
    let lane_block = n0 * n_local_sticks;
    for_chunks_mut_on_engine(engine, stick_buf, lane_block, 1, |lane_off, chunk| {
        let lanes = chunk.len() / lane_block;
        for local_lane in 0..lanes {
            let lane = lane_start + lane_off + local_lane;
            let lane_chunk = &mut chunk[local_lane * lane_block..(local_lane + 1) * lane_block];
            lane_chunk.fill(Complex64::new(0.0, 0.0));
            match mode {
                WavefunctionMode::Full => {
                    let band = lane;
                    let src = &psi_data[band * n_g_local..(band + 1) * n_g_local];
                    for lg in 0..n_g_local {
                        let dst = local_plus_i0[lg] + n0 * local_plus_stick[lg];
                        lane_chunk[dst] = src[lg];
                    }
                }
                WavefunctionMode::RealGamma => {
                    let b0 = 2 * lane;
                    let b1 = b0 + 1;
                    let s0 = &psi_data[b0 * n_g_local..(b0 + 1) * n_g_local];
                    let s1 =
                        (b1 < n_bands).then(|| &psi_data[b1 * n_g_local..(b1 + 1) * n_g_local]);
                    for lg in 0..n_g_local {
                        let c0 = s0[lg];
                        let c1 = s1.map_or(Complex64::new(0.0, 0.0), |s| s[lg]);
                        let p = local_plus_i0[lg] + n0 * local_plus_stick[lg];
                        match (local_minus_stick[lg], local_minus_i0[lg]) {
                            (Some(ms), Some(mi)) => {
                                lane_chunk[p] = c0 + Complex64::new(0.0, 1.0) * c1;
                                lane_chunk[mi + n0 * ms] =
                                    c0.conj() + Complex64::new(0.0, 1.0) * c1.conj();
                            }
                            _ => {
                                lane_chunk[p] = Complex64::new(c0.re, c1.re);
                            }
                        }
                    }
                }
            }
        }
    })
}

#[allow(clippy::too_many_arguments)]
fn gather_sticks_to_output(
    engine: &mut CpuEngine,
    mode: WavefunctionMode,
    n0: usize,
    n_local_sticks: usize,
    n_g_local: usize,
    local_plus_stick: &[usize],
    local_plus_i0: &[usize],
    local_minus_stick: &[Option<usize>],
    local_minus_i0: &[Option<usize>],
    stick_buf: &[Complex64],
    out_batch: &mut [Complex64],
) -> Result<(), FftBenchError> {
    if n_g_local == 0 || out_batch.is_empty() {
        return Ok(());
    }
    let lane_block = n0 * n_local_sticks;
    for_chunks_mut_on_engine(engine, out_batch, n_g_local, 1, |band_start, chunk| {
        let bands = chunk.len() / n_g_local;
        for local_band in 0..bands {
            let band = band_start + local_band;
            let band_chunk = &mut chunk[local_band * n_g_local..(local_band + 1) * n_g_local];
            match mode {
                WavefunctionMode::Full => {
                    let lane = band;
                    let src = &stick_buf[lane * lane_block..(lane + 1) * lane_block];
                    for lg in 0..n_g_local {
                        band_chunk[lg] = src[local_plus_i0[lg] + n0 * local_plus_stick[lg]];
                    }
                }
                WavefunctionMode::RealGamma => {
                    let lane = band / 2;
                    let second = band % 2 == 1;
                    let src = &stick_buf[lane * lane_block..(lane + 1) * lane_block];
                    for lg in 0..n_g_local {
                        let z_plus = src[local_plus_i0[lg] + n0 * local_plus_stick[lg]];
                        band_chunk[lg] = match (local_minus_stick[lg], local_minus_i0[lg]) {
                            (Some(ms), Some(mi)) => {
                                let z_minus = src[mi + n0 * ms];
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
            }
        }
    })
}

fn pack_forward_send(
    n_lanes: usize,
    n0: usize,
    n_local_sticks: usize,
    r0_ranges: &[Range<usize>],
    send_displs: &[usize],
    stick_buf: &[Complex64],
    send_buf: &mut [Complex64],
) {
    for (d, range) in r0_ranges.iter().enumerate() {
        let mut off = send_displs[d];
        for lane in 0..n_lanes {
            let base = lane * n_local_sticks;
            for s in 0..n_local_sticks {
                let col = n0 * (base + s);
                for r0 in range.clone() {
                    send_buf[off] = stick_buf[r0 + col];
                    off += 1;
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn unpack_forward_recv(
    n_lanes: usize,
    n0_local: usize,
    n1: usize,
    n2: usize,
    r0_count: usize,
    rank_active_sticks: &[Vec<usize>],
    full_sticks: &[crate::sphere::Stick],
    recv_displs: &[usize],
    recv_buf: &[Complex64],
    box_buf: &mut [Complex64],
) {
    box_buf.fill(Complex64::new(0.0, 0.0));
    for (src, sticks) in rank_active_sticks.iter().enumerate() {
        let mut off = recv_displs[src];
        for lane in 0..n_lanes {
            for &fs in sticks {
                let stick = &full_sticks[fs];
                let base = n0_local * (stick.i1 + n1 * (stick.i2 + n2 * lane));
                for r0_local in 0..r0_count {
                    box_buf[base + r0_local] = recv_buf[off];
                    off += 1;
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn pack_backward_send(
    n_lanes: usize,
    n0_local: usize,
    n1: usize,
    n2: usize,
    r0_count: usize,
    rank_active_sticks: &[Vec<usize>],
    full_sticks: &[crate::sphere::Stick],
    send_displs: &[usize],
    box_buf: &[Complex64],
    send_buf: &mut [Complex64],
) {
    for (dest, sticks) in rank_active_sticks.iter().enumerate() {
        let mut off = send_displs[dest];
        for lane in 0..n_lanes {
            for &fs in sticks {
                let stick = &full_sticks[fs];
                let base = n0_local * (stick.i1 + n1 * (stick.i2 + n2 * lane));
                for r0_local in 0..r0_count {
                    send_buf[off] = box_buf[base + r0_local];
                    off += 1;
                }
            }
        }
    }
}

fn unpack_backward_recv(
    n_lanes: usize,
    n0: usize,
    n_local_sticks: usize,
    r0_ranges: &[Range<usize>],
    recv_displs: &[usize],
    recv_buf: &[Complex64],
    stick_buf: &mut [Complex64],
) {
    for (src, range) in r0_ranges.iter().enumerate() {
        let mut off = recv_displs[src];
        for lane in 0..n_lanes {
            let base = lane * n_local_sticks;
            for s in 0..n_local_sticks {
                let col = n0 * (base + s);
                for r0 in range.clone() {
                    stick_buf[r0 + col] = recv_buf[off];
                    off += 1;
                }
            }
        }
    }
}

fn axis0_transform(
    executor: &mut FftExecutor,
    engine: &mut CpuEngine,
    stick_buf: &mut [Complex64],
    n0: usize,
    columns: usize,
    opts: &FftOptions,
) -> Result<usize, FftBenchError> {
    if stick_buf.is_empty() {
        return Ok(0);
    }
    let view = TypedTensorViewMut::from_slice([n0, columns], [1, n0 as isize], 0, stick_buf)?;
    if opts.norm == FftNorm::Forward {
        executor.ifft_in_place(
            TypedTensorWrite::from_view(view).into_tensor_write(),
            opts,
            engine,
        )?;
    } else {
        executor.fft_in_place(
            TypedTensorWrite::from_view(view).into_tensor_write(),
            opts,
            engine,
        )?;
    }
    Ok(columns)
}

#[allow(clippy::too_many_arguments)]
fn axis1_transform(
    executor: &mut FftExecutor,
    engine: &mut CpuEngine,
    box_buf: &mut [Complex64],
    n0_local: usize,
    n1: usize,
    n2: usize,
    n_lanes: usize,
    active_i2: &[usize],
    opts: &FftOptions,
) -> Result<usize, FftBenchError> {
    let slab_len = n0_local * n1;
    let mut lines = 0usize;
    for lane in 0..n_lanes {
        for &i2 in active_i2 {
            let offset = slab_len * (i2 + n2 * lane);
            let view = TypedTensorViewMut::from_slice(
                [n0_local, n1],
                [1, n0_local as isize],
                offset as isize,
                box_buf,
            )?;
            if opts.norm == FftNorm::Forward {
                executor.ifft_in_place(
                    TypedTensorWrite::from_view(view).into_tensor_write(),
                    opts,
                    engine,
                )?;
            } else {
                executor.fft_in_place(
                    TypedTensorWrite::from_view(view).into_tensor_write(),
                    opts,
                    engine,
                )?;
            }
            lines += n0_local;
        }
    }
    Ok(lines)
}

#[allow(clippy::too_many_arguments)]
fn axis2_transform(
    executor: &mut FftExecutor,
    engine: &mut CpuEngine,
    box_buf: &mut [Complex64],
    n0_local: usize,
    n1: usize,
    n2: usize,
    n_lanes: usize,
    opts: &FftOptions,
) -> Result<usize, FftBenchError> {
    let view = TypedTensorViewMut::from_slice(
        [n0_local, n1, n2, n_lanes],
        [
            1,
            n0_local as isize,
            (n0_local * n1) as isize,
            (n0_local * n1 * n2) as isize,
        ],
        0,
        box_buf,
    )?;
    if opts.norm == FftNorm::Forward {
        executor.ifft_in_place(
            TypedTensorWrite::from_view(view).into_tensor_write(),
            opts,
            engine,
        )?;
    } else {
        executor.fft_in_place(
            TypedTensorWrite::from_view(view).into_tensor_write(),
            opts,
            engine,
        )?;
    }
    Ok(n0_local * n1 * n_lanes)
}

fn multiply_potential(
    engine: &mut CpuEngine,
    box_buf: &mut [Complex64],
    spatial_len: usize,
    v_local: &[f64],
) -> Result<(), FftBenchError> {
    for_chunks_mut_on_engine(engine, box_buf, spatial_len, 1, |_, chunk| {
        let lanes = chunk.len() / spatial_len;
        for lane in 0..lanes {
            let seg = &mut chunk[lane * spatial_len..(lane + 1) * spatial_len];
            for (cell, &v) in seg.iter_mut().zip(v_local.iter()) {
                *cell *= v;
            }
        }
    })
}
