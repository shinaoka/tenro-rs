//! Typed errors for the `bench/hpsi` prototype.

use thiserror::Error;

/// Error returned when validating inputs, building a plan, or applying H and S.
#[derive(Debug, Error)]
pub enum HpsiError {
    /// Integer sphere construction or validation failed.
    #[error(transparent)]
    Sphere(#[from] tenro_bench_fft::FftBenchError),

    /// Spinor axis length must be 1 or 2.
    #[error("spinor axis length must be 1 or 2, got {0}")]
    InvalidSpinorCount(usize),

    /// Band count must be at least 1.
    #[error("number of bands must be at least 1, got {0}")]
    InvalidBandCount(usize),

    /// Atom count must be at least 1.
    #[error("number of atoms must be at least 1, got {0}")]
    InvalidAtomCount(usize),

    /// Projector channel count per atom must be at least 1.
    #[error("number of projector channels per atom must be at least 1, got {0}")]
    InvalidChannelCount(usize),

    /// Chunk size (atoms per chunk) must be at least 1.
    #[error("projector chunk size must be at least 1, got {0}")]
    InvalidChunkSize(usize),

    /// Real Γ mode requires k = 0.
    #[error("real Γ mode requires k = [0, 0, 0], got {k:?}")]
    RealGammaNeedsKZero {
        /// Supplied k vector.
        k: [f64; 3],
    },

    /// Real Γ mode is only defined for scalar (spinor length 1) wavefunctions.
    #[error("real Γ mode requires spinor length 1, got {0}")]
    RealGammaNeedsScalarSpinor(usize),

    /// Real Γ mode requires real `G = 0` coefficients and real `D`/`q` blocks.
    #[error("real Γ mode requires a real value for {context}")]
    RealGammaRequiresReal {
        /// Which input is not real.
        context: &'static str,
    },

    /// Real Γ mode requires real symmetric `D`/`q` blocks.
    #[error("real Γ mode requires a real symmetric {context}")]
    RealGammaRequiresSymmetric {
        /// Which block is not symmetric.
        context: &'static str,
    },

    /// Full-sphere mode requires Hermitian `D`/`q` blocks.
    #[error("full-sphere mode requires a Hermitian {context}")]
    ProjectorRequiresHermitian {
        /// Which block is not Hermitian.
        context: &'static str,
    },

    /// The full sphere is missing the partner `-G` of a retained `G`.
    #[error("sphere is missing the partner -G = {0:?}")]
    MissingPartner([i32; 3]),

    /// Potential field count or length does not match the geometry.
    #[error("potential mismatch: {context} (expected {expected}, got {actual})")]
    PotentialMismatch {
        /// Which part failed validation.
        context: &'static str,
        /// Expected count or length.
        expected: usize,
        /// Actual count or length.
        actual: usize,
    },

    /// Wavefunction buffer shape or length does not match the geometry.
    #[error("wavefunction mismatch: {context} (expected {expected}, got {actual})")]
    WavefunctionMismatch {
        /// Which part failed validation.
        context: &'static str,
        /// Expected count or length.
        expected: usize,
        /// Actual count or length.
        actual: usize,
    },

    /// Projector data does not match the geometry or block layout.
    #[error("projector mismatch: {context} (expected {expected}, got {actual})")]
    ProjectorMismatch {
        /// Which part failed validation.
        context: &'static str,
        /// Expected count or length.
        expected: usize,
        /// Actual count or length.
        actual: usize,
    },

    /// Wavefunction buffer length does not match the requested dimensions.
    #[error("wavefunction length mismatch: expected {expected}, got {actual}")]
    InvalidWavefunctionLength {
        /// Expected length.
        expected: usize,
        /// Actual length.
        actual: usize,
    },

    /// Subspace column count outside `1..=max_cols`.
    #[error("subspace columns {n_cols} outside 1..={max_cols}")]
    SubspaceInvalidColumns {
        /// Supplied column count.
        n_cols: usize,
        /// Plan capacity.
        max_cols: usize,
    },

    /// Relative rank threshold must be finite and positive.
    #[error("invalid subspace rank tolerance {0}")]
    InvalidSubspaceTolerance(f64),

    /// Every overlap Gram eigenvalue fell below the rank threshold.
    #[error("subspace lost all rank: none of {n_cols} columns kept")]
    SubspaceLostRank {
        /// Supplied column count.
        n_cols: usize,
    },

    /// An overlap Gram eigenvalue was not finite.
    #[error("subspace overlap Gram has a non-finite eigenvalue")]
    SubspaceNonFiniteEigenvalue,

    /// An overlap Gram eigenvalue is clearly negative, so `S` is not positive
    /// semidefinite.
    #[error("subspace overlap Gram has a negative eigenvalue {eigenvalue:e} below {threshold:e}")]
    SubspaceNegativeOverlap {
        /// Negative eigenvalue found.
        eigenvalue: f64,
        /// Allowed negative noise threshold.
        threshold: f64,
    },

    /// Rank index outside `0..nranks`.
    #[error("rank {rank} outside 0..{nranks}")]
    InvalidRankConfig {
        /// Supplied rank.
        rank: usize,
        /// Communicator size.
        nranks: usize,
    },

    /// The timed prototype currently supports scalar spinors only.
    #[error("timed H/S plan supports scalar spinor blocks, got spinor length {0}")]
    UnsupportedTimedSpinor(usize),

    /// A simulated-communicator mutex was poisoned.
    #[error("simulated communicator lock poisoned")]
    SimulatedCommPoisoned,

    /// Building the per-rank tenferro thread pool failed.
    #[error("thread pool error: {0}")]
    ThreadPool(String),

    /// Underlying tenferro tensor / FFT / contraction failure.
    #[error("tenferro error: {0}")]
    Tensor(#[from] tenferro_tensor::Error),
}
