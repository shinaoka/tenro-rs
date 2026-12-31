//! Optional per-stage wall-clock timing for `PlaneWaveOperator::apply`.

use std::sync::atomic::{AtomicU64, Ordering};

pub(crate) const LOCAL_STAGES: usize = 5;
pub(crate) const STAGE_GATHER: usize = 0;
pub(crate) const STAGE_FFT_FORWARD: usize = 1;
pub(crate) const STAGE_LOCAL_POTENTIAL: usize = 2;
pub(crate) const STAGE_FFT_BACKWARD: usize = 3;
pub(crate) const STAGE_SCATTER: usize = 4;

/// Per-stage wall-clock times of one [`crate::PlaneWaveOperator::apply`] call,
/// in nanoseconds.
///
/// The stages are the local-part gather (sphere to box), the forward 3D FFT
/// (sphere to box, `ifftn`), the pointwise local potential multiplication, the
/// backward 3D FFT (box to sphere, `fftn`), the scatter (box to sphere), the
/// nonlocal projection (`P†ψ`, `D`, `Pψ` together), and the kinetic diagonal
/// multiplication.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StageTimings {
    /// Gather of the sphere coefficients into the coarse box.
    pub gather_ns: u64,
    /// Forward 3D FFT (sphere to box).
    pub fft_forward_ns: u64,
    /// Pointwise multiplication by `V_eff` on the coarse box.
    pub local_potential_ns: u64,
    /// Backward 3D FFT (box to sphere).
    pub fft_backward_ns: u64,
    /// Scatter of the coarse box back to the sphere.
    pub scatter_ns: u64,
    /// Nonlocal projection `P†ψ`, `D`, `Pψ`.
    pub nonlocal_ns: u64,
    /// Kinetic diagonal multiplication.
    pub kinetic_ns: u64,
}

impl StageTimings {
    /// Sum of all seven stages in nanoseconds.
    pub fn sum_ns(&self) -> u64 {
        self.gather_ns
            + self.fft_forward_ns
            + self.local_potential_ns
            + self.fft_backward_ns
            + self.scatter_ns
            + self.nonlocal_ns
            + self.kinetic_ns
    }
}

/// Shared accumulators behind the optional timer of one operator.
///
/// The local-part stages are recorded per task of the thread team. Reading
/// takes the largest per-task time for each stage, so at more than one thread
/// the local stages report the wall time of the slowest worker. The operator
/// level stages (`nonlocal`, `kinetic`) run on the calling thread.
pub(crate) struct StageTimer {
    workers: Vec<[AtomicU64; LOCAL_STAGES]>,
    nonlocal_ns: AtomicU64,
    kinetic_ns: AtomicU64,
}

impl StageTimer {
    pub(crate) fn new(workers: usize) -> Self {
        Self {
            workers: (0..workers.max(1)).map(|_| Default::default()).collect(),
            nonlocal_ns: AtomicU64::new(0),
            kinetic_ns: AtomicU64::new(0),
        }
    }

    pub(crate) fn add_local(&self, task: usize, stages: &[u64; LOCAL_STAGES]) {
        let Some(slot) = self.workers.get(task) else {
            return;
        };
        for (counter, &ns) in slot.iter().zip(stages) {
            counter.fetch_add(ns, Ordering::Relaxed);
        }
    }

    pub(crate) fn add_nonlocal(&self, ns: u64) {
        self.nonlocal_ns.fetch_add(ns, Ordering::Relaxed);
    }

    pub(crate) fn add_kinetic(&self, ns: u64) {
        self.kinetic_ns.fetch_add(ns, Ordering::Relaxed);
    }

    pub(crate) fn take(&self) -> StageTimings {
        let local = |stage: usize| -> u64 {
            self.workers
                .iter()
                .map(|slot| slot[stage].swap(0, Ordering::Relaxed))
                .max()
                .unwrap_or(0)
        };
        StageTimings {
            gather_ns: local(STAGE_GATHER),
            fft_forward_ns: local(STAGE_FFT_FORWARD),
            local_potential_ns: local(STAGE_LOCAL_POTENTIAL),
            fft_backward_ns: local(STAGE_FFT_BACKWARD),
            scatter_ns: local(STAGE_SCATTER),
            nonlocal_ns: self.nonlocal_ns.swap(0, Ordering::Relaxed),
            kinetic_ns: self.kinetic_ns.swap(0, Ordering::Relaxed),
        }
    }
}
