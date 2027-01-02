//! Optional per-stage wall-clock timing for `PlaneWaveOperator::apply`.

use std::sync::atomic::{AtomicU64, Ordering};

pub(crate) const LOCAL_STAGES: usize = 5;
pub(crate) const STAGE_GATHER: usize = 0;
pub(crate) const STAGE_FFT_FORWARD: usize = 1;
pub(crate) const STAGE_LOCAL_POTENTIAL: usize = 2;
pub(crate) const STAGE_FFT_BACKWARD: usize = 3;
pub(crate) const STAGE_SCATTER: usize = 4;

pub(crate) const NONLOCAL_STAGES: usize = 3;
pub(crate) const STAGE_NONLOCAL_PROJECTION: usize = 0;
pub(crate) const STAGE_NONLOCAL_D: usize = 1;
pub(crate) const STAGE_NONLOCAL_BACK_PROJECTION: usize = 2;

/// Per-stage wall-clock times of one [`crate::BlockOperator::apply`] call,
/// in nanoseconds.
///
/// The seven top-level stages are the local-part gather (sphere to box), the
/// forward 3D FFT (`G -> r`, sphere to box, `ifftn`), the pointwise local
/// potential multiplication, the backward 3D FFT (`r -> G`, box to sphere,
/// `fftn`), the scatter (box to sphere), the nonlocal application (`P†ψ`, `D`,
/// `Pψ` together), and the kinetic diagonal multiplication.
///
/// `nonlocal_projection_ns`, `nonlocal_d_ns`, and `nonlocal_back_projection_ns`
/// time the compute sub-stages `P = B^H ψ`, `X = D P`, and `H ψ += B X` inside
/// `nonlocal_ns` (plus, in the G-row split path, the worker-partial reduction
/// into `P` and write-back into `H ψ`). They do not include the `P_G > 1`
/// column reduction and its packing/unpacking or thread fork/join overhead,
/// which remain inside `nonlocal_ns`. They are not added on top of
/// `nonlocal_ns` in [`Self::sum_ns`]. When `S ψ` is requested from an operator
/// with an overlap metric, `X = q P` counts as `nonlocal_d_ns` and
/// `S ψ += B X` as `nonlocal_back_projection_ns`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StageTimings {
    /// Gather of the sphere coefficients into the coarse box.
    pub gather_ns: u64,
    /// Inverse 3D FFT (`G -> r`, sphere to box, `ifftn`).
    pub fft_forward_ns: u64,
    /// Pointwise multiplication by `V_eff` on the coarse box.
    pub local_potential_ns: u64,
    /// Forward 3D FFT (`r -> G`, box to sphere, `fftn`).
    pub fft_backward_ns: u64,
    /// Scatter of the coarse box back to the sphere.
    pub scatter_ns: u64,
    /// Nonlocal application (`P†ψ`, column sum and packing if `P_G > 1`, `D`, `Pψ`).
    pub nonlocal_ns: u64,
    /// Nonlocal projection `P = B^H ψ` (slowest worker when multi-threaded; excludes `P_G > 1` column reduction and packing).
    pub nonlocal_projection_ns: u64,
    /// Nonlocal on-site matrix application `X = D P` (slowest worker when multi-threaded).
    pub nonlocal_d_ns: u64,
    /// Nonlocal back-projection `H ψ += B X` (slowest worker when multi-threaded).
    pub nonlocal_back_projection_ns: u64,
    /// Kinetic diagonal multiplication.
    pub kinetic_ns: u64,
}

impl StageTimings {
    /// Sum of the seven top-level stages in nanoseconds.
    ///
    /// Uses `nonlocal_ns` rather than adding the `nonlocal_*_ns` sub-stages,
    /// which time the compute sub-stages inside `nonlocal_ns` (excluding
    /// `P_G > 1` column reduction and packing).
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
/// The local-part and nonlocal sub-stages are recorded per task of the thread
/// team. Reading takes the largest per-task time for each per-worker stage, so
/// at more than one thread those stages report the wall time of the slowest
/// worker. The operator-level totals (`nonlocal_ns`, `kinetic_ns`) run on the
/// calling thread.
pub(crate) struct StageTimer {
    workers: Vec<[AtomicU64; LOCAL_STAGES]>,
    nonlocal_workers: Vec<[AtomicU64; NONLOCAL_STAGES]>,
    nonlocal_ns: AtomicU64,
    kinetic_ns: AtomicU64,
}

impl StageTimer {
    pub(crate) fn new(workers: usize) -> Self {
        let count = workers.max(1);
        Self {
            workers: (0..count).map(|_| Default::default()).collect(),
            nonlocal_workers: (0..count).map(|_| Default::default()).collect(),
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

    pub(crate) fn add_nonlocal_stages(&self, task: usize, stages: &[u64; NONLOCAL_STAGES]) {
        let Some(slot) = self.nonlocal_workers.get(task) else {
            return;
        };
        for (counter, &ns) in slot.iter().zip(stages) {
            counter.fetch_add(ns, Ordering::Relaxed);
        }
    }

    pub(crate) fn add_nonlocal_stage_all(&self, stage: usize, ns: u64) {
        if stage >= NONLOCAL_STAGES {
            return;
        }
        for slot in &self.nonlocal_workers {
            slot[stage].fetch_add(ns, Ordering::Relaxed);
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
        let nonlocal = |stage: usize| -> u64 {
            self.nonlocal_workers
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
            nonlocal_projection_ns: nonlocal(STAGE_NONLOCAL_PROJECTION),
            nonlocal_d_ns: nonlocal(STAGE_NONLOCAL_D),
            nonlocal_back_projection_ns: nonlocal(STAGE_NONLOCAL_BACK_PROJECTION),
            kinetic_ns: self.kinetic_ns.swap(0, Ordering::Relaxed),
        }
    }
}
