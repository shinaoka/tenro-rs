//! Everything that touches the plane-wave layout.
//!
//! Modules are ordered `comm → sphere → fft → fields → atoms`:
//! - [`comm`]: communicator trait, one-rank and simulated ranks, process grid.
//! - [`sphere`]: G and k+G spheres, FFT boxes, ownership maps, wavefunction blocks.
//! - [`fft`]: one-rank wavefunction and dense-grid FFTs.
//! - [`fields`]: dense-grid and G-space fields, map between the coarse and dense boxes.
//! - [`atoms`]: projector blocks in chunks, atom blocks of `D` and `q`, `V_loc(G)`
//!   and the atomic start density.
//! - [`operator`]: block application of `H` and `S`, complex or real at Gamma.
//! - [`metric`]: inner products of wavefunction columns in both sphere modes.
//! - [`density`]: smooth valence density on the coarse and dense boxes.
//! - [`eigen`]: block Davidson eigensolver and dense test operators.
//! - [`eigen_bridge`]: adapter from the eigensolver's compact blocks to the
//!   layout operator, keeping one shared thread team and no steady-state
//!   allocation.

pub mod atoms;
pub mod comm;
pub mod density;
pub mod eigen;
pub mod eigen_bridge;
pub mod error;
pub mod fft;
pub mod fields;
pub mod metric;
mod nonlocal;
pub mod operator;
pub mod potential;
mod scalar;
pub mod sphere;
mod timing;

pub use atoms::{
    AugmentationIntegrals, ProjectorChunk, ProjectorChunkSource, ProjectorTable, StartDensity,
    StartDensityWarning, StoredProjectorChunks, StructureFactors, VlocSum, VlocTable,
    ionic_d_blocks, start_density,
};
pub use comm::{Comm, ProcessGrid, SerialComm, SimulatedComm};
pub use density::Density;
pub use eigen_bridge::LayoutOperator;
pub use error::PlanewaveError;
pub use fft::{DenseFft, DenseLayout, WavefunctionFft};
pub use fields::{BoxMap, GField, RealField, g_to_real, real_to_g};
pub use metric::{block_norms_sq, block_overlap};
pub use operator::{BlockOperator, PlaneWaveOperator};
pub use potential::{Potential, PotentialEnergies, PotentialFields, XcFunctional, vloc_sum};
pub use scalar::WaveScalar;
pub use sphere::{
    BandEntry, BandMap, FftBox, GMap, GSphere, KsId, Sphere, SphereBoxMap, WaveBlock,
};
pub use timing::StageTimings;
