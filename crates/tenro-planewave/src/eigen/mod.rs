//! Block Davidson over the T0.5 `BlockOperator` and `BlockMetric` traits.
//!
//! This is the part 2a slice of T2.4 (step 2a.5): it is developed against dense
//! test operators and does not depend on the real plane-wave operator (2a.4) or
//! on the layout modules of 2a.1/2a.2. The trait definitions and `WaveBlock`
//! layout types are carried locally with the signatures of
//! `docs/architecture.md` until the T0.5 types land on `main`.
//!
//! Specification book: commit `369a3120b50ec7470970810affe4ab8739ecd029`
//! (`SPEC_VERSION`), chapter "Eigensolver and SCF", section "Block Davidson",
//! and "Operations on divided wavefunctions".

pub mod davidson;
pub mod dense;
pub mod error;
pub mod linalg;
pub mod scalar;
pub mod traits;
pub mod types;

pub use davidson::{
    BandResult, DavidsonOptions, DavidsonResult, DavidsonSolver, SlotResult, davidson,
};
pub use dense::{DenseMetric, DenseOperator};
pub use error::{EigenError, Result};
pub use scalar::RealScalar;
pub use traits::{BlockMetric, BlockOperator};
pub use types::{GSphere, KsId, RitzValues, SubspaceBlock, Tensor, WaveBlock};

#[cfg(test)]
mod tests;
