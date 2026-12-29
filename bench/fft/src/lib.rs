//! Wavefunction 3D FFT benchmark (`bench/fft`, steps 0.8 and 0.9 of T0.3).
//!
//! Benchmarks the local-potential round trip
//! `G sphere -> box -> multiply by real V(r) -> sphere`
//! starting and ending in the common G-distributed layout of GEMM, for
//! variants (a), (b) and (c), full spheres and real-Γ half spheres.

pub mod comm;
pub mod error;
pub mod layout;
pub mod reference;
pub mod sphere;
pub mod sphere_map;
pub mod variant_a;
#[cfg(feature = "mpi")]
pub mod variant_b;
pub mod variant_c;

#[cfg(feature = "mpi")]
pub use comm::MpiComm;
pub use comm::{Comm, SerialComm, SimulatedComm};
pub use error::FftBenchError;
pub use layout::{
    BandDistribution, GDistributedLayout, WaveBlockG, synthetic_coeff, synthetic_potential,
};
pub use sphere::{GSphere, LineCounts, SkipMode, Stick};
pub use sphere_map::{SphereMap, WavefunctionMode};
pub use variant_a::{
    BenchmarkReport, DurationSummary, FftBackendKind, RoundTripTiming, ThreadingMode,
    VariantAConfig, VariantAPlan,
};
#[cfg(feature = "mpi")]
pub use variant_b::{VariantBConfig, VariantBPlan};
pub use variant_c::{VariantCConfig, VariantCPlan};
