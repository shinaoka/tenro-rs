//! Typed errors for the wavefunction FFT benchmark.

use thiserror::Error;

/// Error returned when validating inputs, constructing plans, or running FFT variants.
#[derive(Debug, Error)]
pub enum FftBenchError {
    /// One of the FFT box dimensions is smaller than 2.
    #[error("FFT box dimension on axis {axis} must be at least 2, got {len}")]
    InvalidBoxDim {
        /// Axis index (`0`, `1`, or `2`).
        axis: usize,
        /// Supplied box extent.
        len: usize,
    },

    /// The sphere cutoff radius is non-positive or non-finite.
    #[error("sphere radius must be finite and positive, got {radius}")]
    InvalidRadius {
        /// Supplied radius.
        radius: f64,
    },

    /// The sphere contains no integer reciprocal-lattice vectors.
    #[error("integer sphere is empty")]
    EmptySphere,

    /// Two retained wavevectors have a component difference that reaches or
    /// exceeds the Nyquist frequency `N / 2` along `axis`, causing aliasing of
    /// `V_loc` matrix elements.
    #[error(
        "aliasing on axis {axis}: max difference {max_diff} is not strictly below half the box length {box_len}/2"
    )]
    AliasingBoundary {
        /// Axis index (`0`, `1`, or `2`).
        axis: usize,
        /// Maximum difference `g_max - g_min` along `axis`.
        max_diff: i32,
        /// FFT box length along `axis`.
        box_len: usize,
    },

    /// Band count must be at least 1.
    #[error("number of bands must be at least 1, got {0}")]
    InvalidBandCount(usize),

    /// Batch size must be at least 1.
    #[error("batch size must be at least 1, got {0}")]
    InvalidBatchSize(usize),

    /// Thread count must be at least 1.
    #[error("thread count must be at least 1, got {0}")]
    InvalidThreadCount(usize),

    /// Communicator size must be at least 1.
    #[error("rank count must be at least 1, got {0}")]
    InvalidRankCount(usize),

    /// The communicator has more ranks than there are planes along axis 0.
    #[error("rank count {nranks} exceeds the number of axis-0 planes {planes}")]
    PlaneCountExceeded {
        /// Number of ranks.
        nranks: usize,
        /// Number of planes along axis 0.
        planes: usize,
    },

    /// Rank index is out of range for the communicator size.
    #[error("rank {rank} is out of range for {nranks} ranks")]
    InvalidRank {
        /// Rank index.
        rank: usize,
        /// Communicator size.
        nranks: usize,
    },

    /// Real-space potential slice length does not match the FFT box size.
    #[error("potential length mismatch: expected {expected}, got {actual}")]
    PotentialLenMismatch {
        /// Expected number of box grid points (`n0 * n1 * n2`).
        expected: usize,
        /// Actual slice length.
        actual: usize,
    },

    /// Wavefunction buffer length does not match the layout.
    #[error("wavefunction length mismatch: expected {expected}, got {actual}")]
    WavefunctionLenMismatch {
        /// Expected number of complex elements.
        expected: usize,
        /// Actual slice length.
        actual: usize,
    },

    /// Communicator rank or size does not match the planned layout.
    #[error(
        "communicator mismatch: plan expects rank {expected_rank}/{expected_size}, got {actual_rank}/{actual_size}"
    )]
    CommMismatch {
        /// Planned rank.
        expected_rank: usize,
        /// Planned communicator size.
        expected_size: usize,
        /// Actual rank.
        actual_rank: usize,
        /// Actual communicator size.
        actual_size: usize,
    },

    /// Underlying `tenferro-fft` / `tenferro-tensor` failure.
    #[error("FFT execution error: {0}")]
    Fft(#[from] tenferro_tensor::Error),

    /// `threadteam` pool or dispatch failure.
    #[error("thread pool error: {0}")]
    ThreadPool(String),

    /// Optional FFTW provider failure or unavailable feature.
    #[error("FFTW backend error: {0}")]
    Fftw(String),

    /// MPI collective or count-conversion error.
    #[error("MPI error: {0}")]
    Mpi(String),

    /// `pencil-rs` plan, array, or distributed-FFT error.
    #[error("pencil-rs error: {0}")]
    Pencil(String),

    /// Command-line argument parsing error.
    #[error("CLI error: {0}")]
    Cli(String),
}
