//! Typed errors of the plane-wave layout modules.

use std::fmt;

use crate::sphere::GSphere;

/// Error returned by the communicator, sphere, FFT and field modules.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum PlanewaveError {
    /// An FFT box dimension is smaller than two.
    InvalidBoxDim {
        /// Axis index (`0`, `1`, or `2`).
        axis: usize,
        /// Supplied extent.
        len: usize,
    },
    /// The FFT box element count overflows.
    BoxOverflow,
    /// A cutoff energy is negative or not finite.
    InvalidCutoff {
        /// Supplied cutoff in Hartree.
        cutoff_ha: f64,
    },
    /// A floating-point input is not finite.
    NonFinite {
        /// What was supplied.
        what: &'static str,
    },
    /// The sphere contains no reciprocal-lattice vector.
    EmptySphere,
    /// RealGamma requires k = 0.
    InvalidKPointForRealGamma {
        /// Supplied fractional k point.
        k_frac: [f64; 3],
    },
    /// RealGamma is not available for spinors.
    SpinorRealGamma,
    /// Two sphere modes were combined where one is required.
    ModeMismatch {
        /// Expected mode.
        expected: GSphere,
        /// Supplied mode.
        found: GSphere,
    },
    /// A box is too small for the strict containment or difference rule.
    BoxTooSmall {
        /// Which rule failed (`"coarse difference"` or `"dense containment"`).
        rule: &'static str,
        /// Axis index (`0`, `1`, or `2`).
        axis: usize,
        /// Largest retained index or difference on this axis.
        max_index: i64,
        /// Box length on this axis.
        box_len: usize,
    },
    /// A requested operation is not implemented in part 2a.
    Unsupported {
        /// What is unsupported.
        what: &'static str,
    },
    /// A tensor or slice has an unexpected shape or length.
    ShapeMismatch {
        /// What was checked.
        what: &'static str,
        /// Expected size.
        expected: usize,
        /// Actual size.
        actual: usize,
    },
    /// Blocks cannot be combined.
    IncompatibleBlocks {
        /// What differs.
        what: &'static str,
    },
    /// A communicator rank is out of range.
    InvalidRank {
        /// Rank index.
        rank: usize,
        /// Communicator size.
        size: usize,
    },
    /// A process grid or communicator shape is invalid.
    InvalidGrid {
        /// What is invalid.
        what: &'static str,
    },
    /// A band count is invalid.
    InvalidBandCount(usize),
    /// A block size must be at least one.
    InvalidBlockSize {
        /// Supplied block size.
        block_size: usize,
    },
    /// Gamma band pairs need an even block size.
    OddBlockSizeWithGammaPairs {
        /// Supplied block size.
        block_size: usize,
    },
    /// A slot index is out of range.
    InvalidSlot {
        /// Supplied slot.
        slot: usize,
        /// Number of slots.
        slots: usize,
    },
    /// A global band index is out of range.
    InvalidBandId {
        /// Slot index.
        slot: usize,
        /// Supplied band id.
        band: usize,
        /// Number of bands in the slot.
        n_bands: usize,
    },
    /// Slots are not in strictly increasing `(k, spin)` order or repeat.
    InvalidSlots,
    /// A component count is not supported.
    InvalidComponentCount {
        /// Supplied component count.
        ncomp: usize,
    },
    /// A field or block contains a non-finite value where one is required.
    InvalidData {
        /// What was checked.
        what: &'static str,
    },
    /// A collective was called with mismatched counts or displacements.
    Comm {
        /// What is wrong.
        what: &'static str,
    },
    /// A thread-team dispatch failed.
    ThreadPool(String),
    /// An underlying tenferro error.
    Tensor(String),
}

impl fmt::Display for PlanewaveError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidBoxDim { axis, len } => {
                write!(
                    f,
                    "FFT box dimension on axis {axis} must be at least 2, got {len}"
                )
            }
            Self::BoxOverflow => write!(f, "FFT box element count overflows"),
            Self::InvalidCutoff { cutoff_ha } => {
                write!(f, "cutoff must be finite and non-negative, got {cutoff_ha}")
            }
            Self::NonFinite { what } => write!(f, "{what} contains a non-finite value"),
            Self::EmptySphere => write!(f, "sphere contains no reciprocal-lattice vector"),
            Self::InvalidKPointForRealGamma { k_frac } => {
                write!(f, "RealGamma requires k = 0, got {k_frac:?}")
            }
            Self::SpinorRealGamma => write!(f, "RealGamma cannot be used with spinors"),
            Self::ModeMismatch { expected, found } => {
                write!(
                    f,
                    "sphere mode mismatch: expected {expected:?}, got {found:?}"
                )
            }
            Self::BoxTooSmall {
                rule,
                axis,
                max_index,
                box_len,
            } => write!(
                f,
                "{rule} rule failed on axis {axis}: largest index {max_index} reaches half the box length {box_len}"
            ),
            Self::Unsupported { what } => write!(f, "unsupported in part 2a: {what}"),
            Self::ShapeMismatch {
                what,
                expected,
                actual,
            } => write!(f, "{what} mismatch: expected {expected}, got {actual}"),
            Self::IncompatibleBlocks { what } => write!(f, "incompatible blocks: {what}"),
            Self::InvalidRank { rank, size } => {
                write!(
                    f,
                    "rank {rank} is out of range for communicator size {size}"
                )
            }
            Self::InvalidGrid { what } => write!(f, "invalid process grid: {what}"),
            Self::InvalidBandCount(n) => write!(f, "band count must be at least 1, got {n}"),
            Self::InvalidBlockSize { block_size } => {
                write!(f, "block size must be at least 1, got {block_size}")
            }
            Self::OddBlockSizeWithGammaPairs { block_size } => {
                write!(
                    f,
                    "odd block size {block_size} cannot carry Gamma band pairs"
                )
            }
            Self::InvalidSlot { slot, slots } => {
                write!(f, "slot {slot} is out of range for {slots} slots")
            }
            Self::InvalidBandId {
                slot,
                band,
                n_bands,
            } => write!(
                f,
                "band {band} is out of range for slot {slot} with {n_bands} bands"
            ),
            Self::InvalidSlots => write!(f, "slots must be unique and ordered by (k, spin)"),
            Self::InvalidComponentCount { ncomp } => {
                write!(f, "component count must be 1, 2 or 4, got {ncomp}")
            }
            Self::InvalidData { what } => write!(f, "invalid data: {what}"),
            Self::Comm { what } => write!(f, "communicator error: {what}"),
            Self::ThreadPool(message) => write!(f, "thread team error: {message}"),
            Self::Tensor(message) => write!(f, "tensor error: {message}"),
        }
    }
}

impl std::error::Error for PlanewaveError {}

impl From<tenferro_tensor::Error> for PlanewaveError {
    fn from(error: tenferro_tensor::Error) -> Self {
        Self::Tensor(error.to_string())
    }
}
