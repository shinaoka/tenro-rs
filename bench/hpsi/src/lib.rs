//! Prototype of one block application of H and S with synthetic projectors
//! (`bench/hpsi`, step 0.11 of T0.4).
//!
//! This crate is a prototype: it is outside the workspace, no crate depends on
//! it, and it has no timing driver. It implements the local part (kinetic plus
//! `V_eff`) and the nonlocal projectors (`P = B† Ψ`, `H Ψ += B (D P)`,
//! `S Ψ = Ψ + B (q P)`) for block shapes `[G, spinor, band]`, projector chunks,
//! single and double precision, and the full-sphere and real Γ modes. The
//! result is compared with a dense matrix in the tests.
//!
//! Equations and conventions: specification book at the commit in
//! `SPEC_VERSION`, *Hamiltonian and density: Applying H and S*.

pub mod error;
pub mod geometry;
pub mod plan;
pub mod potential;
pub mod precision;
pub mod projectors;
pub mod subspace;
pub mod timed;
pub mod reference;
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
