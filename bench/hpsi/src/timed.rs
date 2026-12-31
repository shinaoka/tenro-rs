//! Timed prototype of one block application of `H` and `S` using the FFT
//! variants of `bench/fft` (step 0.12).
//!
//! This module is a prototype. It runs the local potential through variant (a)
//! (whole-band 3D FFTs) or variant (c) (sphere columns only) and the nonlocal
//! projectors through `tenferro` GEMMs, with the sum of the projector
//! amplitudes over G-sharing ranks inside the timed kernel. Timings are split
//! into FFT, projection, back-projection and rest. It is double precision only:
//! single precision is covered by the step 0.11 `HpsiPlan`. `TimedConfig::n_threads`
//! sizes the per-rank FFT variant's thread team, and the back-projection
//! contractions (`B D P` / `B q P`) reuse that same team's `tenferro` engine.
//! The projection contractions (`B† ψ` and the per-atom `D P` / `q P` blocks),
//! the rank sum and the small elementwise loops stay on a serial engine: running
//! the projection on the shared team alternates contraction partition shapes
//! and reallocates the workspace's team barriers every call, breaking the
//! zero-allocation steady state. Sharing one team per rank between the FFT and
//! the back-projection avoids building a second pool on the same CPUs (which
//! made the small and slab cases 5-9x slower with 2-4 threads). The team is
//! pinned when `nranks == 1` and left unpinned when `nranks > 1`, so simulated
//! ranks in one process do not pin their teams onto the same CPUs.

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use num_complex::Complex64;
use tenferro_cpu::CpuEngine;
use tenferro_tensor::{
    DType, DotGeneralAccumulation, DotGeneralConfig, TensorDot, TensorRead, TensorView,
    TensorViewMut, TensorWrite, TypedTensorView, TypedTensorViewMut,
};
use tenro_bench_fft::{
    Comm, FftBackendKind, FftBenchError, GDistributedLayout, GSphere, RoundTripTiming, SerialComm,
    SimulatedComm, SkipMode, VariantAConfig, VariantAPlan, VariantCConfig, VariantCPlan,
    WaveBlockG, WavefunctionMode,
};

use crate::error::HpsiError;
use crate::geometry::{Geometry, SphereMode};
use crate::potential::Potential;
use crate::projectors::Projectors;

/// Which FFT variant from `bench/fft` executes the local potential.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FftVariant {
    /// Variant (a): whole-band 3D FFTs after an all-to-all of the sphere.
    A,
    /// Variant (c): sphere columns only with a single exchange.
    C,
}

impl FftVariant {
    /// Short label for reports.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::A => "a",
            Self::C => "c",
        }
    }
}

/// Configuration of the timed prototype plan.
#[derive(Clone, Copy, Debug)]
pub struct TimedConfig {
    /// FFT variant.
    pub variant: FftVariant,
    /// Threads used inside one rank.
    pub n_threads: usize,
    /// FFT batch size (lanes per call).
    pub batch_size: usize,
    /// Empty-line skipping for variant (a).
    pub skip_mode: SkipMode,
    /// FFT backend.
    pub backend: FftBackendKind,
    /// Number of ranks in the communicator.
    pub nranks: usize,
    /// This rank.
    pub rank: usize,
}

impl Default for TimedConfig {
    fn default() -> Self {
        Self {
            variant: FftVariant::A,
            n_threads: 1,
            batch_size: 1,
            skip_mode: SkipMode::FirstTwoAxes,
            backend: FftBackendKind::RustFft,
            nranks: 1,
            rank: 0,
        }
    }
}

/// Time of one block application split by part.
#[derive(Clone, Copy, Debug, Default)]
pub struct HpsiTiming {
    /// Local potential round trip through the FFT variant (transpose + local
    /// FFT + multiply by `V` + backward transpose).
    pub fft: Duration,
    /// Transpose parts of `fft` (forward plus backward).
    pub fft_transpose: Duration,
    /// Local 3D FFT and potential multiplication part of `fft`.
    pub fft_local: Duration,
    /// Projector amplitudes `P = B† ψ` (including the sum over G-sharing
    /// ranks) and the per-atom `D P` / `q P` blocks.
    pub projection: Duration,
    /// Back-projection `B (D P)` and `B (q P)`.
    pub back_projection: Duration,
    /// Everything else: kinetic diagonal, `S ψ = ψ` copy, adding the local
    /// potential, validation and call overhead.
    pub rest: Duration,
    /// Whole application.
    pub total: Duration,
}

/// Communicator with the extra sum used by the nonlocal projector amplitudes.
pub trait HpsiComm: Comm {
    /// View as the base FFT benchmark communicator.
    fn as_comm(&self) -> &dyn Comm;

    /// Sum a complex buffer over all ranks in place.
    fn all_reduce_sum_complex(&self, data: &mut [Complex64]) -> Result<(), HpsiError>;
}

impl HpsiComm for SerialComm {
    fn as_comm(&self) -> &dyn Comm {
        self
    }

    fn all_reduce_sum_complex(&self, _data: &mut [Complex64]) -> Result<(), HpsiError> {
        Ok(())
    }
}

struct SimulatedSum {
    slots: Mutex<Vec<Vec<Complex64>>>,
}

/// In-process simulated multi-rank communicator with a complex sum reduction.
#[derive(Clone)]
pub struct SimulatedHpsiComm {
    inner: SimulatedComm,
    sum: Arc<SimulatedSum>,
}

impl SimulatedHpsiComm {
    /// Create one communicator per rank.
    pub fn group(nranks: usize) -> Result<Vec<Self>, HpsiError> {
        let inner = SimulatedComm::group(nranks)?;
        let sum = Arc::new(SimulatedSum {
            slots: Mutex::new(vec![Vec::new(); nranks]),
        });
        Ok(inner
            .into_iter()
            .map(|inner| Self {
                inner,
                sum: Arc::clone(&sum),
            })
            .collect())
    }
}

impl Comm for SimulatedHpsiComm {
    fn rank(&self) -> usize {
        self.inner.rank()
    }

    fn size(&self) -> usize {
        self.inner.size()
    }

    fn barrier(&self) -> Result<(), FftBenchError> {
        self.inner.barrier()
    }

    fn all_to_all_v(
        &self,
        send: &[Complex64],
        send_counts: &[usize],
        send_displs: &[usize],
        recv: &mut [Complex64],
        recv_counts: &[usize],
        recv_displs: &[usize],
    ) -> Result<(), FftBenchError> {
        self.inner.all_to_all_v(
            send,
            send_counts,
            send_displs,
            recv,
            recv_counts,
            recv_displs,
        )
    }

    fn all_reduce_max_f64(&self, value: f64) -> Result<f64, FftBenchError> {
        self.inner.all_reduce_max_f64(value)
    }
}

impl HpsiComm for SimulatedHpsiComm {
    fn as_comm(&self) -> &dyn Comm {
        self
    }

    fn all_reduce_sum_complex(&self, data: &mut [Complex64]) -> Result<(), HpsiError> {
        let rank = self.rank();
        {
            let mut slots = self
                .sum
                .slots
                .lock()
                .map_err(|_| HpsiError::SimulatedCommPoisoned)?;
            if slots[rank].len() != data.len() {
                slots[rank].resize(data.len(), Complex64::new(0.0, 0.0));
            }
            slots[rank].copy_from_slice(data);
        }
        self.barrier()?;
        {
            let slots = self
                .sum
                .slots
                .lock()
                .map_err(|_| HpsiError::SimulatedCommPoisoned)?;
            for value in data.iter_mut() {
                *value = Complex64::new(0.0, 0.0);
            }
            for slot in slots.iter() {
                for (dst, src) in data.iter_mut().zip(slot.iter()) {
                    *dst += *src;
                }
            }
        }
        self.barrier()?;
        Ok(())
    }
}

enum LocalFftPlan {
    A(Box<VariantAPlan>),
    C(Box<VariantCPlan>),
}

impl LocalFftPlan {
    fn apply_timed(
        &mut self,
        comm: &dyn Comm,
        psi: &WaveBlockG,
        out: &mut WaveBlockG,
    ) -> Result<RoundTripTiming, FftBenchError> {
        match self {
            Self::A(plan) => plan.apply_timed(comm, psi, out),
            Self::C(plan) => plan.apply_timed(comm, psi, out),
        }
    }

    /// Engine owning the FFT thread team, when the variant has one. The timed
    /// plan runs its projector GEMMs on this engine so the rank has one team
    /// instead of a second pool.
    fn shared_engine_mut(&mut self) -> Option<&mut CpuEngine> {
        match self {
            Self::A(plan) => plan.shared_engine_mut(),
            Self::C(plan) => plan.shared_engine_mut(),
        }
    }
}

/// Preallocated timed prototype plan on one rank.
pub struct TimedHpsiPlan {
    layout: GDistributedLayout,
    n_cols: usize,
    n_g_local: usize,
    real_gamma: bool,
    g0_local: Option<usize>,
    kinetic_local: Vec<f64>,
    projectors: Projectors<f64>,
    local_b: Vec<Vec<Complex64>>,
    local_plan: LocalFftPlan,
    vpsi: WaveBlockG,
    p_buf: Vec<Complex64>,
    x_h: Vec<Complex64>,
    x_s: Vec<Complex64>,
    serial_engine: CpuEngine,
}

impl TimedHpsiPlan {
    /// Build a timed plan for one rank of `config.nranks`.
    pub fn new(
        geometry: Geometry,
        potential: Potential<f64>,
        projectors: Projectors<f64>,
        config: TimedConfig,
    ) -> Result<Self, HpsiError> {
        potential.validate(&geometry)?;
        projectors.validate(&geometry)?;
        if geometry.n_spinor() != 1 {
            return Err(HpsiError::UnsupportedTimedSpinor(geometry.n_spinor()));
        }
        if config.nranks == 0 || config.rank >= config.nranks {
            return Err(HpsiError::InvalidRankConfig {
                rank: config.rank,
                nranks: config.nranks,
            });
        }
        let mode = match geometry.mode() {
            SphereMode::Full => WavefunctionMode::Full,
            SphereMode::RealGamma => WavefunctionMode::RealGamma,
        };
        let stored_sphere = match geometry.mode() {
            SphereMode::Full => geometry.sphere().clone(),
            SphereMode::RealGamma => GSphere::from_g_vecs(
                geometry.box_dims(),
                geometry.sphere().radius(),
                geometry.stored_g_vecs().to_vec(),
            )?,
        };
        let n_cols = geometry.n_spinor() * geometry.n_band();
        let layout = GDistributedLayout::new(&stored_sphere, n_cols, config.nranks, config.rank)?;
        let n_g_local = layout.n_g_local();
        let real_gamma = geometry.mode() == SphereMode::RealGamma;
        let g0_local = layout
            .local_g_indices()
            .iter()
            .position(|&g| stored_sphere.g_vecs()[g] == [0, 0, 0]);
        let kinetic_local: Vec<f64> = layout
            .local_g_indices()
            .iter()
            .map(|&g| geometry.kinetic_f64()[g])
            .collect();

        let v_real = &potential.fields[0];
        let mut local_plan = match config.variant {
            FftVariant::A => {
                let cfg = VariantAConfig {
                    skip_mode: config.skip_mode,
                    threading: tenro_bench_fft::ThreadingMode::OverBands,
                    n_threads: config.n_threads,
                    batch_size: config.batch_size,
                    backend: config.backend,
                    mode,
                };
                LocalFftPlan::A(Box::new(VariantAPlan::new(
                    stored_sphere,
                    layout.clone(),
                    v_real,
                    cfg,
                )?))
            }
            FftVariant::C => {
                let cfg = VariantCConfig {
                    threading: tenro_bench_fft::ThreadingMode::InsideFft,
                    n_threads: config.n_threads,
                    batch_size: config.batch_size,
                    backend: config.backend,
                    mode,
                };
                LocalFftPlan::C(Box::new(VariantCPlan::new(
                    stored_sphere,
                    layout.clone(),
                    v_real,
                    cfg,
                )?))
            }
        };

        let mut local_b = Vec::with_capacity(projectors.chunks.len());
        let mut max_proj = 0usize;
        for chunk in &projectors.chunks {
            let n_proj_chunk = chunk.atom_range.len() * projectors.n_chan_per_atom;
            max_proj = max_proj.max(n_proj_chunk);
            let n_g_stored = geometry.stored_n_g();
            let mut b = vec![Complex64::new(0.0, 0.0); n_g_local * n_proj_chunk];
            for p in 0..n_proj_chunk {
                for (lg, &g) in layout.local_g_indices().iter().enumerate() {
                    b[lg + n_g_local * p] = chunk.b[g + n_g_stored * p];
                }
            }
            local_b.push(b);
        }
        if config.n_threads > 1
            && local_plan
                .shared_engine_mut()
                .is_none_or(|engine| engine.num_threads() <= 1)
        {
            eprintln!("note: FFT thread team could not be reserved; back-projection runs serial");
        }
        let scratch_len = max_proj * n_cols;
        let vpsi = WaveBlockG::zeros(&layout);
        // The back-projection GEMMs reuse the FFT variant's engine when it owns
        // a reserved team, so the rank has one team instead of a second pool.
        // The team is pinned for one rank and unpinned for multiple ranks. A
        // second pinned pool stalled both (small and slab were 5-9x slower with
        // 2-4 threads); `serial_engine` runs the projection contractions and is
        // the fallback when the FFT variant has no reserved team.
        Ok(Self {
            layout,
            n_cols,
            n_g_local,
            real_gamma,
            g0_local,
            kinetic_local,
            projectors,
            local_b,
            local_plan,
            vpsi,
            p_buf: vec![Complex64::new(0.0, 0.0); scratch_len],
            x_h: vec![Complex64::new(0.0, 0.0); scratch_len],
            x_s: vec![Complex64::new(0.0, 0.0); scratch_len],
            serial_engine: CpuEngine::serial(),
        })
    }

    /// Common G-distributed layout of this rank.
    pub fn layout(&self) -> &GDistributedLayout {
        &self.layout
    }

    /// Engine owning the plan's FFT thread team, if one was reserved. The
    /// timed plan also runs its back-projection GEMMs on this engine.
    pub fn shared_engine_mut(&mut self) -> Option<&mut CpuEngine> {
        self.local_plan.shared_engine_mut()
    }

    /// Apply `H` and optionally `S` to one rank-local block.
    pub fn apply_hs(
        &mut self,
        comm: &dyn HpsiComm,
        psi: &WaveBlockG,
        h: &mut WaveBlockG,
        mut s: Option<&mut WaveBlockG>,
    ) -> Result<HpsiTiming, HpsiError> {
        let expected = self.layout.local_len();
        if comm.rank() != self.layout.rank() || comm.size() != self.layout.nranks() {
            return Err(HpsiError::WavefunctionMismatch {
                context: "communicator rank/size",
                expected: self.layout.nranks(),
                actual: comm.size(),
            });
        }
        for (label, len) in [("psi", psi.as_slice().len()), ("H psi", h.as_slice().len())] {
            if len != expected {
                return Err(HpsiError::WavefunctionMismatch {
                    context: label,
                    expected,
                    actual: len,
                });
            }
        }
        if let Some(s_block) = s.as_deref()
            && s_block.as_slice().len() != expected
        {
            return Err(HpsiError::WavefunctionMismatch {
                context: "S psi",
                expected,
                actual: s_block.as_slice().len(),
            });
        }
        if psi.n_g_local() != self.n_g_local || psi.n_bands() != self.n_cols {
            return Err(HpsiError::WavefunctionMismatch {
                context: "psi shape",
                expected,
                actual: psi.as_slice().len(),
            });
        }

        let total_start = Instant::now();
        let n_cols = self.n_cols;
        let n_g = self.n_g_local;

        // Kinetic diagonal and S = psi (rest).
        for col in 0..n_cols {
            let start = col * n_g;
            let h_col = &mut h.as_mut_slice()[start..start + n_g];
            let psi_col = &psi.as_slice()[start..start + n_g];
            for ((dst, src), &kinetic) in h_col
                .iter_mut()
                .zip(psi_col)
                .zip(self.kinetic_local.iter().take(n_g))
            {
                *dst = *src * Complex64::new(kinetic, 0.0);
            }
        }
        if let Some(s_block) = s.as_deref_mut() {
            s_block.as_mut_slice().copy_from_slice(psi.as_slice());
        }

        // Local potential through the selected FFT variant.
        let round_trip = self
            .local_plan
            .apply_timed(comm.as_comm(), psi, &mut self.vpsi)?;
        let fft = round_trip.total;
        let fft_transpose = round_trip.transpose_total();
        let fft_local = round_trip.local_fft;
        for (dst, src) in h.as_mut_slice().iter_mut().zip(self.vpsi.as_slice().iter()) {
            *dst += *src;
        }

        // Nonlocal projectors: P = sum_r B_r† psi_r, then D P / q P, then B X.
        let mut projection = Duration::ZERO;
        let mut back_projection = Duration::ZERO;
        let n_g_bands = n_cols;
        let contract_cfg = DotGeneralConfig {
            lhs_contracting_dims: [0].as_slice().into(),
            rhs_contracting_dims: [0].as_slice().into(),
            lhs_batch_dims: [].as_slice().into(),
            rhs_batch_dims: [].as_slice().into(),
        };
        let back_cfg = DotGeneralConfig {
            lhs_contracting_dims: [1].as_slice().into(),
            rhs_contracting_dims: [0].as_slice().into(),
            lhs_batch_dims: [].as_slice().into(),
            rhs_batch_dims: [].as_slice().into(),
        };
        let psi_read = read_c64(&[n_g, n_g_bands], &[1, n_g as isize], psi.as_slice())?;
        let mut shared_engine = self.local_plan.shared_engine_mut();
        for (chunk_idx, chunk) in self.projectors.chunks.iter().enumerate() {
            let n_proj_chunk = chunk.atom_range.len() * self.projectors.n_chan_per_atom;
            let p_len = n_proj_chunk * n_cols;
            let b = &self.local_b[chunk_idx];

            let t_proj = Instant::now();
            let b_read = read_c64(
                &[n_g, n_proj_chunk],
                &[1, n_g as isize],
                &b[..n_g * n_proj_chunk],
            )?;
            dot_into(
                &mut self.serial_engine,
                b_read.clone(),
                psi_read.clone(),
                &contract_cfg,
                true,
                false,
                write_c64(
                    &[n_proj_chunk, n_cols],
                    &[1, n_proj_chunk as isize],
                    &mut self.p_buf[..p_len],
                )?,
            )?;
            if self.real_gamma {
                // Real-Γ inner product: 2 Re sum_{G != 0} B* psi + B0* psi0.
                // Each rank contributes 2 Re of its local rows; the owner of
                // G = 0 subtracts one copy of the G = 0 term.
                for p in 0..n_proj_chunk {
                    let b0 = self.g0_local.map(|lg| b[lg + n_g * p]);
                    for col in 0..n_cols {
                        let index = p + n_proj_chunk * col;
                        let raw = self.p_buf[index];
                        let correction = match (self.g0_local, b0) {
                            (Some(lg), Some(b0)) => {
                                let psi0 = psi.as_slice()[lg + n_g * col];
                                (b0.conj() * psi0).re
                            }
                            _ => 0.0,
                        };
                        self.p_buf[index] = Complex64::new(2.0 * raw.re - correction, 0.0);
                    }
                }
            }
            comm.all_reduce_sum_complex(&mut self.p_buf[..p_len])?;

            // D P and q P block diagonal in atoms.
            let atom_cfg = DotGeneralConfig {
                lhs_contracting_dims: [1].as_slice().into(),
                rhs_contracting_dims: [0].as_slice().into(),
                lhs_batch_dims: [].as_slice().into(),
                rhs_batch_dims: [].as_slice().into(),
            };
            let n_chan = self.projectors.n_chan_per_atom;
            for (local_atom, d_block) in chunk.d.iter().enumerate() {
                let start = local_atom * n_chan;
                let d_read = read_c64(
                    &[n_chan, n_chan],
                    &[1, n_chan as isize],
                    &d_block[..n_chan * n_chan],
                )?;
                let p_read = read_c64(
                    &[n_chan, n_cols],
                    &[1, n_proj_chunk as isize],
                    &self.p_buf[start..p_len],
                )?;
                dot_into(
                    &mut self.serial_engine,
                    d_read,
                    p_read,
                    &atom_cfg,
                    false,
                    false,
                    write_c64(
                        &[n_chan, n_cols],
                        &[1, n_proj_chunk as isize],
                        &mut self.x_h[start..p_len],
                    )?,
                )?;
            }
            if s.is_some() {
                for (local_atom, q_block) in chunk.q.iter().enumerate() {
                    let start = local_atom * n_chan;
                    let q_read = read_c64(
                        &[n_chan, n_chan],
                        &[1, n_chan as isize],
                        &q_block[..n_chan * n_chan],
                    )?;
                    let p_read = read_c64(
                        &[n_chan, n_cols],
                        &[1, n_proj_chunk as isize],
                        &self.p_buf[start..p_len],
                    )?;
                    dot_into(
                        &mut self.serial_engine,
                        q_read,
                        p_read,
                        &atom_cfg,
                        false,
                        false,
                        write_c64(
                            &[n_chan, n_cols],
                            &[1, n_proj_chunk as isize],
                            &mut self.x_s[start..p_len],
                        )?,
                    )?;
                }
            }
            projection += t_proj.elapsed();

            let t_back = Instant::now();
            let engine = match shared_engine.as_deref_mut() {
                Some(engine) => engine,
                None => &mut self.serial_engine,
            };
            let x_h_read = read_c64(
                &[n_proj_chunk, n_cols],
                &[1, n_proj_chunk as isize],
                &self.x_h[..p_len],
            )?;
            dot_into(
                engine,
                b_read,
                x_h_read,
                &back_cfg,
                false,
                true,
                write_c64(&[n_g, n_cols], &[1, n_g as isize], h.as_mut_slice())?,
            )?;
            if let Some(s_block) = s.as_deref_mut() {
                let x_s_read = read_c64(
                    &[n_proj_chunk, n_cols],
                    &[1, n_proj_chunk as isize],
                    &self.x_s[..p_len],
                )?;
                let b_read_s = read_c64(
                    &[n_g, n_proj_chunk],
                    &[1, n_g as isize],
                    &self.local_b[chunk_idx][..n_g * n_proj_chunk],
                )?;
                dot_into(
                    engine,
                    b_read_s,
                    x_s_read,
                    &back_cfg,
                    false,
                    true,
                    write_c64(&[n_g, n_cols], &[1, n_g as isize], s_block.as_mut_slice())?,
                )?;
            }
            back_projection += t_back.elapsed();
        }

        let total = total_start.elapsed();
        let rest = total
            .saturating_sub(fft)
            .saturating_sub(projection)
            .saturating_sub(back_projection);
        Ok(HpsiTiming {
            fft,
            fft_transpose,
            fft_local,
            projection,
            back_projection,
            rest,
            total,
        })
    }
}

fn read_c64<'a>(
    shape: &[usize],
    strides: &[isize],
    data: &'a [Complex64],
) -> Result<TensorRead<'a>, HpsiError> {
    let view = TypedTensorView::<Complex64>::from_slice(shape, strides, 0, data)?;
    Ok(TensorRead::from_view(TensorView::C64(view)))
}

fn write_c64<'a>(
    shape: &[usize],
    strides: &[isize],
    data: &'a mut [Complex64],
) -> Result<TensorWrite<'a>, HpsiError> {
    let view = TypedTensorViewMut::<Complex64>::from_slice(shape, strides, 0, data)?;
    Ok(TensorWrite::from_view(TensorViewMut::C64(view)))
}

#[allow(clippy::too_many_arguments)]
fn dot_into(
    engine: &mut CpuEngine,
    lhs: TensorRead<'_>,
    rhs: TensorRead<'_>,
    config: &DotGeneralConfig,
    lhs_conj: bool,
    accumulate: bool,
    out: TensorWrite<'_>,
) -> Result<(), HpsiError> {
    let mut accumulation = if accumulate {
        DotGeneralAccumulation::add_to(DType::C64)?
    } else {
        DotGeneralAccumulation::overwrite(DType::C64)?
    };
    accumulation.lhs_conj = lhs_conj;
    engine.dot_general_read_into_accum(lhs, rhs, config, accumulation, out)?;
    Ok(())
}
