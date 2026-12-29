//! Prototype of one block application of H and S with synthetic projectors
//! (`bench/hpsi`, steps 0.11 and 0.12 of T0.4).
//!
//! This crate is a prototype: it is outside the workspace and no crate depends
//! on it. Step 0.11 implements the local part (kinetic plus `V_eff`) and the
//! nonlocal projectors (`P = B† Ψ`, `H Ψ += B (D P)`, `S Ψ = Ψ + B (q P)`) for
//! block shapes `[G, spinor, band]`, projector chunks, single and double
//! precision, and the full-sphere and real Γ modes, compared with a dense matrix
//! in the tests. Step 0.12 adds the preallocated subspace loop (`subspace`) and
//! the double-precision timing driver (`timed`, `bench-hpsi`).
//!
//! Equations and conventions: specification book at the commit in
//! `SPEC_VERSION`, *Hamiltonian and density: Applying H and S*.

pub mod error;
pub mod geometry;
pub mod plan;
pub mod potential;
pub mod precision;
pub mod projectors;
pub mod reference;
pub mod subspace;
pub mod timed;
pub mod waveblock;

pub use error::HpsiError;
pub use geometry::{Geometry, SphereMode};
pub use plan::HpsiPlan;
pub use potential::Potential;
pub use precision::Precision;
pub use projectors::{ProjectorChunk, Projectors};
pub use subspace::{SubspaceConfig, SubspacePlan, SubspaceStep};
pub use timed::{FftVariant, HpsiComm, HpsiTiming, SimulatedHpsiComm, TimedConfig, TimedHpsiPlan};
pub use waveblock::WaveBlock;
