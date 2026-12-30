//! The T0.5 traits the block Davidson solver depends on.
//!
//! The signatures follow `docs/architecture.md` (`BlockMetric`, `BlockOperator`).
//! They are declared locally here until the layout traits of #66 land on main.

use crate::eigen::error::Result;
use crate::eigen::scalar::RealScalar;
use crate::eigen::types::{KsId, RitzValues, SubspaceBlock, Tensor, WaveBlock};

/// Inner products, projected solve, rotations and norms over all plane waves
/// of a k group.
pub trait BlockMetric<T: RealScalar> {
    /// `A^H B` per slot, written into `out` with active shape `[A_cols, B_cols]`.
    fn gram(&self, a: &WaveBlock<T>, b: &WaveBlock<T>, out: &mut SubspaceBlock<T>) -> Result<()>;

    /// Solve the projected problem in the layout of `h`; `z` stays in that
    /// layout. `s` is `None` when the basis of every slot is orthonormal to the
    /// required tolerance. Otherwise the slots whose own overlap is the identity
    /// to that tolerance are still solved as standard problems, in batches of
    /// equal dimension. `e.dropped` receives the near-zero directions dropped in
    /// each slot.
    fn solve(
        &self,
        h: &SubspaceBlock<T>,
        s: Option<&SubspaceBlock<T>>,
        z: &mut SubspaceBlock<T>,
        e: &mut RitzValues,
    ) -> Result<()>;

    /// `x = A Z` for wavefunctions, `H` wavefunctions and `S` wavefunctions.
    fn rotate(&self, a: &WaveBlock<T>, z: &SubspaceBlock<T>, x: &mut WaveBlock<T>) -> Result<()>;

    /// Squared norms `[band, slot]` of the active columns of `a`.
    fn norms_sq(&self, a: &WaveBlock<T>, out: &mut Tensor<T>) -> Result<()>;
}

/// Application of `H` and `S` to a block of wavefunctions.
pub trait BlockOperator<T: RealScalar> {
    /// Write `H psi` and `S psi`; `s` is `None` when `S = 1`.
    fn apply(
        &mut self,
        psi: &WaveBlock<T>,
        h: &mut WaveBlock<T>,
        s: Option<&mut WaveBlock<T>>,
    ) -> Result<()>;

    /// Diagonals of `H` and `S` for the preconditioner, shape
    /// `[G_local_max, spinor, slot]` for `slots`.
    fn diagonals(&self, slots: &[KsId], h: &mut Tensor<T>, s: Option<&mut Tensor<T>>)
    -> Result<()>;
}
