//! Typed errors of the block Davidson solver.

use std::fmt;

use crate::eigen::types::KsId;

/// Result alias of the eigensolver.
pub type Result<T> = std::result::Result<T, EigenError>;

/// Error returned by the Davidson solver or by a dense test backend.
#[derive(Debug)]
#[non_exhaustive]
pub enum EigenError {
    /// A shape or layout did not match what the operation requires.
    DimensionMismatch {
        /// What was checked.
        context: &'static str,
        /// Required size.
        expected: usize,
        /// Actual size.
        actual: usize,
    },
    /// More requested plus added bands than the dimension of a slot.
    TooManyBands {
        /// Slot whose dimension is too small.
        slot: KsId,
        /// Requested plus added bands.
        requested: usize,
        /// Independent coefficients of the slot.
        dimension: usize,
    },
    /// A slot's overlap matrix has a clearly negative eigenvalue.
    NegativeOverlapEigenvalue {
        /// Slot whose overlap matrix was factorized.
        slot: KsId,
        /// The negative eigenvalue.
        eigenvalue: f64,
        /// Threshold below which the eigenvalue is clearly negative.
        threshold: f64,
    },
    /// The maximum subspace leaves no room for one block of residuals.
    SubspaceTooSmall {
        /// Slot for which the subspace is too small.
        slot: KsId,
        /// Maximum subspace asked for.
        max_subspace: usize,
        /// Smallest accepted value, `min(2 * (n_band + n_added), dimension)`.
        required: usize,
    },
    /// The operation is not implemented for this kind of block.
    Unsupported {
        /// Operation that was called.
        context: &'static str,
        /// What is not supported.
        feature: &'static str,
    },
    /// An option or a supplied buffer has an invalid value.
    InvalidInput {
        /// What was rejected.
        context: &'static str,
        /// Description of the rejection.
        message: String,
    },
    /// The initial basis could not be filled to the requested band count.
    RankDeficientStart {
        /// Slot whose basis stayed short.
        slot: KsId,
        /// Bands needed.
        needed: usize,
        /// Independent vectors obtained.
        got: usize,
    },
    /// A linear algebra call through tenferro failed.
    LinearAlgebra {
        /// Operation that failed.
        operation: &'static str,
        /// Error reported by tenferro.
        source: tenferro_tensor::Error,
    },
    /// A block operator or metric backend reported a failure.
    Backend {
        /// Operation that failed.
        operation: &'static str,
        /// Description from the backend.
        message: String,
    },
}

impl fmt::Display for EigenError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DimensionMismatch {
                context,
                expected,
                actual,
            } => write!(
                f,
                "dimension mismatch in {context}: expected {expected}, got {actual}"
            ),
            Self::TooManyBands {
                slot,
                requested,
                dimension,
            } => write!(
                f,
                "slot (k={}, spin={}) asks for {requested} bands but the dimension is {dimension}",
                slot.k, slot.spin
            ),
            Self::NegativeOverlapEigenvalue {
                slot,
                eigenvalue,
                threshold,
            } => write!(
                f,
                "slot (k={}, spin={}) overlap has a clearly negative eigenvalue {eigenvalue:e} below {threshold:e}",
                slot.k, slot.spin
            ),
            Self::SubspaceTooSmall {
                slot,
                max_subspace,
                required,
            } => write!(
                f,
                "slot (k={}, spin={}) needs a maximum subspace of at least {required}, got {max_subspace}",
                slot.k, slot.spin
            ),
            Self::Unsupported { context, feature } => {
                write!(f, "{context} does not support {feature}")
            }
            Self::InvalidInput { context, message } => {
                write!(f, "invalid {context}: {message}")
            }
            Self::RankDeficientStart { slot, needed, got } => write!(
                f,
                "slot (k={}, spin={}) basis has rank {got}, fewer than the {needed} requested bands",
                slot.k, slot.spin
            ),
            Self::LinearAlgebra { operation, source } => {
                write!(f, "linear algebra operation `{operation}` failed: {source}")
            }
            Self::Backend { operation, message } => {
                write!(f, "backend operation `{operation}` failed: {message}")
            }
        }
    }
}

impl std::error::Error for EigenError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::LinearAlgebra { source, .. } => Some(source),
            _ => None,
        }
    }
}

impl From<tenferro_tensor::Error> for EigenError {
    fn from(error: tenferro_tensor::Error) -> Self {
        Self::LinearAlgebra {
            operation: "tenferro",
            source: error,
        }
    }
}
