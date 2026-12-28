//! Typed errors of the Wannier module.

use std::fmt;

/// Kind of a malformed Wannier90 text file.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ParseErrorKind {
    /// A line had a different number of fields than the format requires.
    UnexpectedTokenCount,
    /// A field could not be parsed as an integer.
    ExpectedInteger,
    /// A field could not be parsed as a real number.
    ExpectedFloat,
    /// The file ended before a required line or block.
    UnexpectedEof,
    /// A required block is absent.
    MissingBlock(&'static str),
    /// A block appears more than once.
    DuplicateBlock(&'static str),
    /// A block name is not part of the documented format.
    UnexpectedBlock,
    /// A logical value is not `T`/`F` (or an accepted spelling).
    InvalidBool,
    /// A one-based index is outside its valid range.
    InvalidIndex,
    /// A block was opened but not closed.
    IncompleteBlock,
    /// An entry is present more than once.
    DuplicateEntry,
    /// An entry required by the header is absent.
    MissingEntry,
    /// Content follows the end of the documented data.
    UnexpectedContent,
    /// A value is outside its allowed range.
    InvalidValue,
}

impl fmt::Display for ParseErrorKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnexpectedTokenCount => f.write_str("unexpected number of fields"),
            Self::ExpectedInteger => f.write_str("expected an integer"),
            Self::ExpectedFloat => f.write_str("expected a real number"),
            Self::UnexpectedEof => f.write_str("unexpected end of file"),
            Self::MissingBlock(name) => write!(f, "missing block `{name}`"),
            Self::DuplicateBlock(name) => write!(f, "duplicate block `{name}`"),
            Self::UnexpectedBlock => f.write_str("unexpected block"),
            Self::InvalidBool => f.write_str("expected a logical value"),
            Self::InvalidIndex => f.write_str("index out of range"),
            Self::IncompleteBlock => f.write_str("unterminated block"),
            Self::DuplicateEntry => f.write_str("duplicate entry"),
            Self::MissingEntry => f.write_str("missing entry"),
            Self::UnexpectedContent => f.write_str("unexpected trailing content"),
            Self::InvalidValue => f.write_str("invalid value"),
        }
    }
}

/// Error returned by the Wannier module.
#[derive(Debug)]
#[non_exhaustive]
pub enum WannierError {
    /// Reading or writing a file failed.
    Io(std::io::Error),
    /// Parsing a Wannier90 file failed.
    Parse {
        /// Name of the file kind (for example `mmn`).
        file: &'static str,
        /// One-based line number.
        line: usize,
        /// What went wrong at that line.
        kind: ParseErrorKind,
    },
    /// A slice or matrix has the wrong shape.
    DimensionMismatch {
        /// What was being checked.
        context: &'static str,
        /// Required size.
        expected: usize,
        /// Actual size.
        actual: usize,
    },
    /// A diagonal overlap vanishes (or is too small to define `ln M_nn`).
    ZeroDiagonalOverlap {
        /// Zero-based k-point index.
        k: usize,
        /// Spin index.
        spin: usize,
        /// Zero-based link (neighbor) index.
        link: usize,
        /// Zero-based band index.
        band: usize,
    },
    /// A band was marked both frozen and excluded at the same k point.
    BandFrozenAndExcluded {
        /// Zero-based k-point index.
        k: usize,
        /// Spin index.
        spin: usize,
        /// Zero-based band index.
        band: usize,
    },
    /// More bands were frozen than there are Wannier functions.
    TooManyFrozenBands {
        /// Zero-based k-point index.
        k: usize,
        /// Spin index.
        spin: usize,
        /// Zero-based band index that exceeds the frozen capacity.
        band: usize,
        /// Number of frozen bands at this k point.
        frozen: usize,
        /// Number of Wannier functions.
        n_wann: usize,
    },
    /// Fewer bands are allowed in the subspace than there are Wannier functions.
    TooFewAllowedBands {
        /// Zero-based k-point index.
        k: usize,
        /// Spin index.
        spin: usize,
        /// Zero-based band index at which the allowed set is insufficient.
        band: usize,
        /// Number of allowed bands at this k point.
        allowed: usize,
        /// Number of Wannier functions.
        n_wann: usize,
    },
    /// The starting projections do not span the required free subspace, or
    /// their overlap with the selected subspace is rank deficient.
    InsufficientStartRank {
        /// Zero-based k-point index.
        k: usize,
        /// Spin index.
        spin: usize,
        /// Zero-based band index of the last allowed band (or 0 if none).
        band: usize,
        /// Rank available among the allowed free bands.
        rank: usize,
        /// Number of free directions required.
        required: usize,
    },
    /// The trial-orbital overlap has a clearly negative eigenvalue.
    NegativeTrialOverlap {
        /// Zero-based k-point index.
        k: usize,
        /// The negative eigenvalue.
        eigenvalue: f64,
    },
    /// A shell contains a b vector but not its opposite `-b`.
    MissingOppositeVector {
        /// Zero-based shell index.
        shell: usize,
        /// The b vector whose opposite is absent.
        b: [f64; 3],
    },
    /// The completeness relation of a set of shells is not satisfied.
    IncompleteShells {
        /// Largest absolute residual of the six independent components.
        max_residual: f64,
    },
    /// The shell search ended without satisfying the completeness relation.
    ShellSearchFailed {
        /// Number of candidate shells examined.
        shells_tried: usize,
        /// Largest residual of the last least-squares fit.
        max_residual: f64,
    },
    /// An input value is not usable.
    InvalidInput {
        /// What was rejected.
        context: &'static str,
    },
    /// The Wigner-Seitz cell-image search did not find a complete image set.
    IncompleteCellImages {
        /// What failed.
        context: &'static str,
    },
    /// A gauge matrix `U(k)` is not isometric (`U(k)^dagger U(k) != 1`).
    NonIsometricGauge {
        /// Zero-based k-point index.
        k: usize,
        /// Largest absolute residual of `U(k)^dagger U(k) - 1`.
        max_residual: f64,
    },
    /// A non-finite value was supplied.
    NonFinite {
        /// What was being checked.
        context: &'static str,
    },
    /// A linear algebra call through tenferro failed.
    LinearAlgebra(Box<tenferro_tensor::Error>),
}

impl fmt::Display for WannierError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => write!(f, "I/O error: {error}"),
            Self::Parse { file, line, kind } => {
                write!(f, "cannot parse .{file} file at line {line}: {kind}")
            }
            Self::DimensionMismatch {
                context,
                expected,
                actual,
            } => write!(f, "{context}: expected {expected} elements, got {actual}"),
            Self::ZeroDiagonalOverlap {
                k,
                spin,
                link,
                band,
            } => write!(
                f,
                "vanishing diagonal overlap M_{band},{band} at k={k}, spin={spin}, \
                 link={link}; try a finer mesh or another subspace"
            ),
            Self::BandFrozenAndExcluded { k, spin, band } => write!(
                f,
                "band {band} at k={k}, spin={spin} is both frozen and excluded"
            ),
            Self::TooManyFrozenBands {
                k,
                spin,
                band,
                frozen,
                n_wann,
            } => write!(
                f,
                "too many frozen bands at k={k}, spin={spin}: {frozen} frozen bands \
                 (band {band} exceeds the capacity of {n_wann} Wannier functions)"
            ),
            Self::TooFewAllowedBands {
                k,
                spin,
                band,
                allowed,
                n_wann,
            } => write!(
                f,
                "too few allowed bands at k={k}, spin={spin}: {allowed} allowed bands \
                 (band {band}; need {n_wann} Wannier functions)"
            ),
            Self::InsufficientStartRank {
                k,
                spin,
                band,
                rank,
                required,
            } => write!(
                f,
                "starting projections at k={k}, spin={spin} (band {band}) supply rank \
                 {rank}, but {required} independent free directions are required"
            ),
            Self::NegativeTrialOverlap { k, eigenvalue } => write!(
                f,
                "trial overlap at k={k} has negative eigenvalue {eigenvalue:.3e}"
            ),
            Self::MissingOppositeVector { shell, b } => write!(
                f,
                "shell {shell} contains b=[{}, {}, {}] without its opposite -b",
                b[0], b[1], b[2]
            ),
            Self::IncompleteShells { max_residual } => write!(
                f,
                "completeness relation not satisfied: max residual {max_residual:.3e}"
            ),
            Self::ShellSearchFailed {
                shells_tried,
                max_residual,
            } => write!(
                f,
                "no complete set of b-vector shells after {shells_tried} candidate shells \
                 (max residual {max_residual:.3e}); raise max_shells or check the k mesh"
            ),
            Self::InvalidInput { context } => write!(f, "invalid input: {context}"),
            Self::IncompleteCellImages { context } => {
                write!(f, "incomplete Wigner-Seitz cell images: {context}")
            }
            Self::NonIsometricGauge { k, max_residual } => write!(
                f,
                "gauge matrix at k={k} is not isometric: max residual {max_residual:.3e}"
            ),
            Self::NonFinite { context } => write!(f, "non-finite value in {context}"),
            Self::LinearAlgebra(error) => write!(f, "linear algebra error: {error}"),
        }
    }
}

impl std::error::Error for WannierError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            Self::LinearAlgebra(error) => Some(error.as_ref()),
            _ => None,
        }
    }
}

impl From<std::io::Error> for WannierError {
    fn from(error: std::io::Error) -> Self {
        Self::Io(error)
    }
}

impl From<tenferro_tensor::Error> for WannierError {
    fn from(error: tenferro_tensor::Error) -> Self {
        Self::LinearAlgebra(Box::new(error))
    }
}
