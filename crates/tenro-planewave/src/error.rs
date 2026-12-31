//! Typed errors of the plane-wave layout modules.

use std::fmt;

use tenro_atomdata::{BesselError, HarmonicError, SplineError};
use xcx::XcError;

use crate::sphere::{GSphere, KsId};

/// Error returned by the communicator, sphere, FFT and field modules.
#[derive(Debug)]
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
    /// A band owned by this column has a nonzero weight but is not local,
    /// for example because compaction removed it.
    OccupiedBandNotLocal {
        /// Slot index.
        slot: usize,
        /// Global band id.
        band: usize,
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
    /// A slot identity has no entry in a map.
    MissingKsId {
        /// Missing slot identity.
        id: KsId,
    },
    /// A band map needs more local band columns than the block's fixed capacity.
    BandCapacityExceeded {
        /// Slot index.
        slot: usize,
        /// Required local band columns.
        needed: usize,
        /// Fixed band capacity of the block.
        capacity: usize,
    },
    /// A transform table was built with an invalid upper q limit.
    InvalidQRange {
        /// Supplied upper end.
        q_max: f64,
    },
    /// A wave number lies outside the transform table `[0, q_max]`.
    QOutOfRange {
        /// Requested wave number.
        q: f64,
        /// Upper end of the table.
        q_max: f64,
    },
    /// A radial Bessel transform failed.
    Bessel(BesselError),
    /// A radial spline failed.
    Spline(SplineError),
    /// A real spherical harmonic evaluation failed.
    Harmonic(HarmonicError),
    /// An atom references a species outside the supplied list.
    InvalidAtomSpecies {
        /// Atom index in the cell.
        atom: usize,
        /// Supplied species index.
        species: usize,
        /// Number of supplied species.
        species_count: usize,
    },
    /// A species has no atomic density for the start density.
    MissingAtomicDensity {
        /// Species index.
        species: usize,
    },
    /// The requested electron number is not finite or is negative.
    InvalidElectronNumber {
        /// Supplied electron number.
        value: f64,
    },
    /// The atomic densities integrate to zero or a non-finite value.
    ZeroAtomicDensity {
        /// Total raw atomic charge.
        total: f64,
    },
    /// A later call used an engine with a different thread-team width than the plan.
    EngineWidthMismatch {
        /// Width the plan was built with.
        expected: usize,
        /// Width of the engine supplied to the call.
        actual: usize,
    },
    /// A collective was called with mismatched counts or displacements.
    Comm {
        /// What is wrong.
        what: &'static str,
    },
    /// A thread-team dispatch failed.
    ThreadPool(threadteam::Error),
    /// An underlying xcx functional evaluation error.
    Xc(XcError),
    /// An underlying tenferro error.
    Tensor(tenferro_tensor::Error),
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
            Self::OccupiedBandNotLocal { slot, band } => write!(
                f,
                "band {band} of slot {slot} is owned by this column but not local"
            ),
            Self::InvalidSlots => write!(f, "slots must be unique and ordered by (k, spin)"),
            Self::InvalidComponentCount { ncomp } => {
                write!(f, "component count must be 1, 2 or 4, got {ncomp}")
            }
            Self::InvalidData { what } => write!(f, "invalid data: {what}"),
            Self::MissingKsId { id } => {
                write!(f, "no entry for slot k={} spin={}", id.k, id.spin)
            }
            Self::BandCapacityExceeded {
                slot,
                needed,
                capacity,
            } => write!(
                f,
                "slot {slot} needs {needed} local band columns, capacity is {capacity}"
            ),
            Self::InvalidQRange { q_max } => {
                write!(
                    f,
                    "transform table q_max = {q_max} must be finite and positive"
                )
            }
            Self::QOutOfRange { q, q_max } => {
                write!(f, "q = {q} is outside the transform table [0, {q_max}]")
            }
            Self::Bessel(error) => write!(f, "Bessel transform failed: {error}"),
            Self::Spline(error) => write!(f, "radial spline failed: {error}"),
            Self::Harmonic(error) => write!(f, "real spherical harmonic failed: {error}"),
            Self::InvalidAtomSpecies {
                atom,
                species,
                species_count,
            } => write!(
                f,
                "atom {atom} references species {species} outside 0..{species_count}"
            ),
            Self::MissingAtomicDensity { species } => {
                write!(
                    f,
                    "species {species} has no atomic density for the start density"
                )
            }
            Self::InvalidElectronNumber { value } => {
                write!(
                    f,
                    "electron number must be finite and non-negative, got {value}"
                )
            }
            Self::ZeroAtomicDensity { total } => {
                write!(
                    f,
                    "atomic densities integrate to {total}; cannot set the electron number"
                )
            }
            Self::EngineWidthMismatch { expected, actual } => write!(
                f,
                "engine thread width {actual} differs from the plan width {expected}"
            ),
            Self::Comm { what } => write!(f, "communicator error: {what}"),
            Self::ThreadPool(error) => write!(f, "thread team error: {error}"),
            Self::Xc(error) => write!(f, "exchange-correlation functional error: {error}"),
            Self::Tensor(error) => write!(f, "tensor error: {error}"),
        }
    }
}

impl std::error::Error for PlanewaveError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Bessel(error) => Some(error),
            Self::Spline(error) => Some(error),
            Self::Harmonic(error) => Some(error),
            Self::ThreadPool(error) => Some(error),
            Self::Xc(error) => Some(error),
            Self::Tensor(error) => Some(error),
            _ => None,
        }
    }
}

impl From<BesselError> for PlanewaveError {
    fn from(error: BesselError) -> Self {
        match error {
            BesselError::OutOfRange { q, q_max } => Self::QOutOfRange { q, q_max },
            BesselError::InvalidQRange { q_max } => Self::InvalidQRange { q_max },
            other => Self::Bessel(other),
        }
    }
}

impl From<SplineError> for PlanewaveError {
    fn from(error: SplineError) -> Self {
        Self::Spline(error)
    }
}

impl From<HarmonicError> for PlanewaveError {
    fn from(error: HarmonicError) -> Self {
        Self::Harmonic(error)
    }
}

impl From<XcError> for PlanewaveError {
    fn from(error: XcError) -> Self {
        Self::Xc(error)
    }
}

impl From<tenferro_tensor::Error> for PlanewaveError {
    fn from(error: tenferro_tensor::Error) -> Self {
        Self::Tensor(error)
    }
}

impl From<threadteam::Error> for PlanewaveError {
    fn from(error: threadteam::Error) -> Self {
        Self::ThreadPool(error)
    }
}
