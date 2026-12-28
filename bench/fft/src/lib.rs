//! Wavefunction 3D FFT benchmark (`bench/fft`, step 0.8 of T0.3).
//!
//! Benchmarks the local-potential round trip
//! `G sphere -> box -> multiply by real V(r) -> sphere`
//! starting and ending in the common G-distributed layout of GEMM.

pub mod comm;
pub mod error;
pub mod layout;
pub mod reference;
pub mod sphere;
pub mod variant_a;

pub use comm::{Comm, SerialComm, SimulatedComm};
#[cfg(feature = "mpi")]
pub use comm::MpiComm;
pub use error::FftBenchError;
pub use layout::{
    BandDistribution, GDistributedLayout, WaveBlockG, synthetic_coeff, synthetic_potential,
};
pub use sphere::{GSphere, LineCounts, SkipMode, Stick};
pub use variant_a::{
    BenchmarkReport, DurationSummary, FftBackendKind, RoundTripTiming, ThreadingMode,
    VariantAConfig, VariantAPlan,
};
