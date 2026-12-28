//! The internal dataset form: one [`Species`] independent of the file format.
//!
//! The types follow the "Quantities needed by the formulation" table and the
//! two conventions of the book (`methods/paw/modules/datasets.md` and
//! `functional-onsite.md`) at the commit in `SPEC_VERSION`
//! (`0deab0f02ca6e5bee86a3c7ac820f39708f6acc1`). Radial arrays are true radial
//! functions on the species [`RadialGrid`] (not multiplied by `r` or by
//! `4 pi r^2`), lengths are in bohr and energies in Hartree. Real harmonics
//! use the common order of the book.
//!
//! A `Species` is built either by a file reader or by the synthetic
//! constructors of [`crate::synthetic`]. [`Species::validate`] checks the
//! structural invariants of the internal form; the dataset-kind physics checks
//! of the reader are separate.

use std::collections::HashSet;
use std::fmt;

use crate::harmonics::MAX_HARMONIC_L;
use crate::radial_grid::RadialGrid;
use crate::transform::{PairRadialFunction, allowed_pair_l};

/// Kind of dataset, taken from the file header and never inferred from the
/// optional data.
///
/// # Examples
///
/// ```
/// use tenro_atomdata::species::DatasetKind;
///
/// assert_eq!(DatasetKind::Paw.to_string(), "PAW");
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DatasetKind {
    /// Norm-conserving pseudopotential.
    NormConserving,
    /// Ultrasoft pseudopotential.
    Ultrasoft,
    /// Projector augmented-wave dataset.
    Paw,
}

impl fmt::Display for DatasetKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NormConserving => formatter.write_str("norm-conserving"),
            Self::Ultrasoft => formatter.write_str("ultrasoft"),
            Self::Paw => formatter.write_str("PAW"),
        }
    }
}

/// How the compensation charge enters the functional.
///
/// The book's two conventions are properties of the dataset, not options of
/// the user. UPF data use the augmented convention; PAW-XML data with a zero
/// potential use the separate convention.
///
/// # Examples
///
/// ```
/// use tenro_atomdata::species::Convention;
///
/// assert_ne!(Convention::Augmented, Convention::Separate);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Convention {
    /// Compensation charge enters Hartree, XC and the local potential.
    Augmented,
    /// Compensation charge enters only the Hartree term.
    Separate,
}

/// Label of the exchange-correlation functional of a dataset.
///
/// The label must match the functional used in the calculation; the reader
/// keeps the file label unchanged.
///
/// # Examples
///
/// ```
/// use tenro_atomdata::species::XcLabel;
///
/// assert_eq!(XcLabel::Pbe.to_string(), "PBE");
/// assert_eq!(XcLabel::Other("SCAN".to_owned()).to_string(), "SCAN");
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum XcLabel {
    /// Perdew-Wang LDA.
    LdaPw,
    /// Perdew-Zunger LDA.
    LdaPz,
    /// Perdew-Burke-Ernzerhof GGA.
    Pbe,
    /// PBEsol GGA.
    Pbesol,
    /// BLYP GGA.
    Blyp,
    /// Any other label, kept as written in the dataset.
    Other(String),
}

impl fmt::Display for XcLabel {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LdaPw => formatter.write_str("LDA-PW"),
            Self::LdaPz => formatter.write_str("LDA-PZ"),
            Self::Pbe => formatter.write_str("PBE"),
            Self::Pbesol => formatter.write_str("PBEsol"),
            Self::Blyp => formatter.write_str("BLYP"),
            Self::Other(label) => formatter.write_str(label),
        }
    }
}

/// Identity of the dataset that produced a [`Species`].
///
/// # Examples
///
/// ```
/// use tenro_atomdata::species::Provenance;
///
/// let provenance = Provenance::Synthetic {
///     name: "test".to_owned(),
/// };
/// assert!(matches!(provenance, Provenance::Synthetic { .. }));
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Provenance {
    /// A synthetic dataset built in code.
    Synthetic {
        /// Name of the synthetic model.
        name: String,
    },
    /// A dataset read from a file.
    File {
        /// File name as recorded in the dataset manifest.
        name: String,
        /// SHA-256 of the file in lower-case hexadecimal.
        sha256: String,
    },
}

/// A dense column-major matrix of `f64` values.
///
/// The crate has no linear-algebra dependency, so the small matrices of a
/// species (`D_ion`, `Delta T_ij`) use this storage. Entry `(row, column)` is
/// at `data[row + column * rows]`.
///
/// # Examples
///
/// ```
/// use tenro_atomdata::species::Matrix;
///
/// let matrix = Matrix::from_fn(2, 2, |row, column| (row + 10 * column) as f64);
/// assert_eq!(matrix.rows(), 2);
/// assert_eq!(matrix.cols(), 2);
/// assert_eq!(matrix.get(1, 1), 11.0);
/// assert_eq!(matrix.data(), &[0.0, 1.0, 10.0, 11.0]);
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct Matrix {
    rows: usize,
    columns: usize,
    data: Vec<f64>,
}

impl Matrix {
    /// A zero matrix with `rows` rows and `columns` columns.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenro_atomdata::species::Matrix;
    ///
    /// let matrix = Matrix::zeros(2, 3);
    /// assert_eq!(matrix.data().len(), 6);
    /// assert!(matrix.data().iter().all(|&value| value == 0.0));
    /// ```
    pub fn zeros(rows: usize, columns: usize) -> Self {
        Self {
            rows,
            columns,
            data: vec![0.0; rows * columns],
        }
    }

    /// Build a matrix by calling `f(row, column)` for every entry.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenro_atomdata::species::Matrix;
    ///
    /// let identity = Matrix::from_fn(2, 2, |row, column| if row == column { 1.0 } else { 0.0 });
    /// assert_eq!(identity.get(0, 0), 1.0);
    /// assert_eq!(identity.get(0, 1), 0.0);
    /// ```
    pub fn from_fn(rows: usize, columns: usize, mut f: impl FnMut(usize, usize) -> f64) -> Self {
        let mut data = Vec::with_capacity(rows * columns);
        for column in 0..columns {
            for row in 0..rows {
                data.push(f(row, column));
            }
        }
        Self {
            rows,
            columns,
            data,
        }
    }

    /// Number of rows.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Number of columns.
    pub fn cols(&self) -> usize {
        self.columns
    }

    /// Column-major storage.
    pub fn data(&self) -> &[f64] {
        &self.data
    }

    /// Value at `(row, column)`.
    ///
    /// # Panics
    ///
    /// Panics when `row` or `column` is outside the matrix.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenro_atomdata::species::Matrix;
    ///
    /// let matrix = Matrix::zeros(2, 2);
    /// assert_eq!(matrix.get(1, 0), 0.0);
    /// ```
    pub fn get(&self, row: usize, column: usize) -> f64 {
        assert!(row < self.rows, "row {row} is outside 0..{}", self.rows);
        assert!(
            column < self.columns,
            "column {column} is outside 0..{}",
            self.columns
        );
        self.data[row + column * self.rows]
    }
}

/// One radial projector channel: angular momentum, optional `j` label and the
/// true radial projector function.
///
/// For a scalar dataset `j` is `None`. Fully relativistic files keep their
/// `(l, j)` label here; the scalar solver later rejects those channels.
///
/// # Examples
///
/// ```
/// use tenro_atomdata::species::Channel;
///
/// let channel = Channel {
///     l: 1,
///     j: None,
///     radial: vec![0.0, 1.0, 0.5, 0.0],
/// };
/// assert_eq!(channel.l, 1);
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct Channel {
    /// Angular momentum `l`.
    pub l: usize,
    /// Optional total angular momentum `j` (a half-integer for relativistic
    /// channels).
    pub j: Option<f64>,
    /// True radial projector function `p_i(r)` on the species grid.
    pub radial: Vec<f64>,
}

/// Local ionic potential `V_loc(r)`.
///
/// In the augmented convention this is the local potential of the file with
/// the tail `-Z_v / r` included. In the separate convention the local
/// potential is absent (zero) and the functional uses
/// [`PartialWaves::zero_potential`].
///
/// # Examples
///
/// ```
/// use tenro_atomdata::species::LocalPotential;
///
/// let local = LocalPotential { radial: vec![-1.0, -0.5, -0.25, 0.0] };
/// assert_eq!(local.radial.len(), 4);
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct LocalPotential {
    /// True radial function `V_loc(r)` in Hartree.
    pub radial: Vec<f64>,
}

/// Smooth and, for PAW, all-electron core densities.
///
/// Densities are true radial densities without the `4 pi r^2` factor.
///
/// # Examples
///
/// ```
/// use tenro_atomdata::species::CoreDensity;
///
/// let core = CoreDensity {
///     smooth: vec![1.0, 0.5, 0.0, 0.0],
///     all_electron: None,
/// };
/// assert!(core.all_electron.is_none());
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct CoreDensity {
    /// Smooth core density `n~_c(r)` (UPF `PP_NLCC`).
    pub smooth: Vec<f64>,
    /// All-electron core density `n_c(r)` (UPF `PP_AE_NLCC`), PAW only.
    pub all_electron: Option<Vec<f64>>,
}

/// One radial coefficient of the separate (shape-function) convention.
///
/// The value is `int r^{l+2} (phi_i phi_j - phi~_i phi~_j) dr`, the radial
/// part of the book's `Delta_{ijL}`; the Gaunt coefficient `G_{ijL}` is
/// applied when the angular expansion is formed. Keeping it radial makes the
/// pairwise and shape tables use the same radial convention.
///
/// # Examples
///
/// ```
/// use tenro_atomdata::species::DeltaIjl;
///
/// let coefficient = DeltaIjl {
///     channel_i: 0,
///     channel_j: 0,
///     l: 0,
///     value: 0.25,
/// };
/// assert_eq!(coefficient.l, 0);
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct DeltaIjl {
    /// First radial channel.
    pub channel_i: usize,
    /// Second radial channel.
    pub channel_j: usize,
    /// Angular momentum `l` of the expansion channel.
    pub l: usize,
    /// Radial integral without the Gaunt coefficient.
    pub value: f64,
}

/// Compensation charge of a species.
///
/// * [`Augmentation::Pairwise`] stores the radial pair functions
///   `Q^l_{ij}(r)` of the file (augmented convention, UPF).
/// * [`Augmentation::Shape`] stores shape functions `g_l(r)` with
///   `int r^{l+2} g_l(r) dr = 1` and the radial coefficients `Delta_{ijl}`
///   (separate convention, PAW-XML with zero potential).
///
/// # Examples
///
/// ```
/// use tenro_atomdata::species::Augmentation;
/// use tenro_atomdata::transform::PairRadialFunction;
///
/// let augmentation = Augmentation::Pairwise {
///     cutoff_index: 3,
///     q_ijl: vec![PairRadialFunction {
///         channel_i: 0,
///         channel_j: 0,
///         l: 0,
///         values: vec![1.0, 0.5, 0.0, 0.0],
///     }],
/// };
/// assert!(matches!(augmentation, Augmentation::Pairwise { .. }));
/// ```
#[derive(Clone, Debug, PartialEq)]
pub enum Augmentation {
    /// Pairwise augmentation functions `Q^l_{ij}(r)` (augmented convention).
    Pairwise {
        /// Index of the last grid point inside the augmentation cutoff;
        /// one-center integrals run over `0..=cutoff_index`. It may differ
        /// from the support of the projectors.
        cutoff_index: usize,
        /// Radial pair functions for every allowed `(i, j, l)`.
        q_ijl: Vec<PairRadialFunction>,
    },
    /// Shape functions `g_l(r)` and coefficients `Delta_{ijl}` (separate
    /// convention).
    Shape {
        /// Index of the last grid point inside the augmentation cutoff;
        /// one-center integrals run over `0..=cutoff_index`.
        cutoff_index: usize,
        /// Shape functions `g_l(r)` for `l = 0, 1, ...`.
        g_l: Vec<Vec<f64>>,
        /// Radial coefficients for every allowed `(i, j, l)`.
        delta_ijl: Vec<DeltaIjl>,
    },
}

/// Partial waves and separate-convention data of a dataset that contains them.
///
/// PAW data always have partial waves. Ultrasoft files may also carry them;
/// `DatasetKind` still decides whether the on-site energy is switched on.
///
/// # Examples
///
/// ```
/// use tenro_atomdata::species::PartialWaves;
///
/// let waves = PartialWaves {
///     all_electron: vec![vec![1.0, 0.5, 0.0, 0.0]],
///     smooth: vec![vec![1.0, 0.4, 0.0, 0.0]],
///     zero_potential: None,
///     kinetic_differences: None,
///     core_energy: Some(-1.0),
///     reference_occupations: Some(vec![1.0]),
/// };
/// assert_eq!(waves.all_electron.len(), waves.smooth.len());
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct PartialWaves {
    /// All-electron partial waves `phi_i(r)`.
    pub all_electron: Vec<Vec<f64>>,
    /// Smooth partial waves `phi~_i(r)`.
    pub smooth: Vec<Vec<f64>>,
    /// Zero potential `vbar(r)` of the separate convention.
    pub zero_potential: Option<Vec<f64>>,
    /// Kinetic-energy differences `Delta T_ij` of the separate convention.
    pub kinetic_differences: Option<Matrix>,
    /// Core energy of the reference atom in Hartree (UPF `PP_PAW core_energy`
    /// divided by 2), when the file provides it.
    pub core_energy: Option<f64>,
    /// Reference-atom occupation per magnetic component of each radial
    /// channel (`PP_OCCUPATIONS` divided by `2 l + 1` for scalar channels and
    /// by `2 j + 1` for relativistic `(l, j)` channels), when the file provides
    /// it; kept apart from the start-orbital occupations.
    pub reference_occupations: Option<Vec<f64>>,
}

/// One optional start orbital from the atomic guess (`PP_CHI`).
///
/// # Examples
///
/// ```
/// use tenro_atomdata::species::StartOrbital;
///
/// let orbital = StartOrbital {
///     l: 0,
///     j: Some(0.5),
///     radial: vec![0.0, 1.0, 0.5, 0.0],
///     occupation: Some(1.0),
/// };
/// assert_eq!(orbital.l, 0);
/// assert_eq!(orbital.j, Some(0.5));
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct StartOrbital {
    /// Angular momentum of the start orbital.
    pub l: usize,
    /// Total angular momentum `j` when the dataset supplies it.
    pub j: Option<f64>,
    /// True radial function `chi(r)` (`PP_CHI / r`).
    pub radial: Vec<f64>,
    /// Optional occupation of the start orbital.
    pub occupation: Option<f64>,
}

/// Atomic start guess: the atomic valence density and optional start
/// orbitals.
///
/// # Examples
///
/// ```
/// use tenro_atomdata::species::AtomicGuess;
///
/// let guess = AtomicGuess {
///     density: vec![0.0, 0.0, 0.0, 0.0],
///     orbitals: Vec::new(),
/// };
/// assert!(guess.orbitals.is_empty());
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct AtomicGuess {
    /// True radial atomic valence density `rho_at(r)` (`PP_RHOATOM / (4 pi r^2)`).
    pub density: Vec<f64>,
    /// Optional start orbitals.
    pub orbitals: Vec<StartOrbital>,
}

/// One species after reading or from a synthetic model, independent of the
/// file format.
///
/// Missing terms are absent (`None`), not zero-filled. `kind` comes from the
/// header; optional fields never change it.
///
/// # Examples
///
/// ```
/// use tenro_atomdata::species::{DatasetKind, Species};
///
/// let species = tenro_atomdata::synthetic::norm_conserving().unwrap();
/// assert_eq!(species.kind, DatasetKind::NormConserving);
/// assert!(species.validate().is_ok());
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct Species {
    /// Dataset kind from the header.
    pub kind: DatasetKind,
    /// Radial grid of every radial function of the species.
    pub grid: RadialGrid,
    /// Radial projector channels.
    pub projectors: Vec<Channel>,
    /// Local ionic potential (zero in the separate convention).
    pub local: LocalPotential,
    /// Smooth core and, for PAW, all-electron core.
    pub core: Option<CoreDensity>,
    /// Compensation charge, absent for norm-conserving data.
    pub augmentation: Option<Augmentation>,
    /// Partial waves and separate-convention data, present for PAW and
    /// optionally for ultrasoft data.
    pub paw: Option<PartialWaves>,
    /// Compensation-charge convention of the dataset.
    pub convention: Convention,
    /// Ionic nonlocal matrix `D^ion_ij` between radial channels (zero matrix
    /// of size `projectors.len()` in the separate convention).
    pub d_ion: Matrix,
    /// Valence charge `Z_v` in electrons.
    pub z_valence: f64,
    /// Nuclear charge `Z` in electrons (atomic number). The separate
    /// convention needs it for the neutral compensation monopole.
    pub nuclear_charge: f64,
    /// Exchange-correlation functional label of the dataset.
    pub xc: XcLabel,
    /// Atomic start guess.
    pub atomic: AtomicGuess,
    /// Identity of the dataset.
    pub provenance: Provenance,
}

/// Error returned when validating the internal dataset form.
///
/// # Examples
///
/// ```
/// use tenro_atomdata::species::{Species, SpeciesError};
/// use tenro_atomdata::synthetic;
///
/// let mut species = synthetic::norm_conserving().unwrap();
/// species.d_ion = tenro_atomdata::species::Matrix::zeros(1, 1);
/// assert!(matches!(
///     species.validate(),
///     Err(SpeciesError::DionicDimensionMismatch { .. })
/// ));
/// ```
#[derive(Clone, Debug, PartialEq)]
pub enum SpeciesError {
    /// `z_valence` is not finite or is negative.
    InvalidValenceCharge {
        /// Supplied value.
        value: f64,
    },
    /// `nuclear_charge` is not finite or is below `z_valence`.
    InvalidNuclearCharge {
        /// Supplied value.
        value: f64,
    },
    /// A radial array does not have one entry per grid point.
    RadialLengthMismatch {
        /// Field name.
        field: &'static str,
        /// Grid length.
        expected: usize,
        /// Supplied length.
        actual: usize,
    },
    /// A radial or scalar value is not finite.
    NonFiniteValue {
        /// Field name.
        field: &'static str,
        /// Index of the offending value.
        index: usize,
    },
    /// A matrix entry is not finite.
    NonFiniteMatrix {
        /// Field name.
        field: &'static str,
        /// Row of the offending entry.
        row: usize,
        /// Column of the offending entry.
        column: usize,
    },
    /// An angular momentum is above the supported harmonic range.
    UnsupportedL {
        /// Field name.
        field: &'static str,
        /// Requested angular momentum.
        l: usize,
        /// Largest supported angular momentum.
        max: usize,
    },
    /// A projector channel has a `j` that is not `l ± 1/2`.
    InvalidChannelJ {
        /// Channel index.
        channel: usize,
        /// Angular momentum `l` of the channel.
        l: usize,
        /// Supplied `j`.
        j: f64,
    },
    /// The dimension of `d_ion` does not match the projector channels.
    DionicDimensionMismatch {
        /// Number of projector channels.
        channels: usize,
        /// Rows of `d_ion`.
        rows: usize,
        /// Columns of `d_ion`.
        columns: usize,
    },
    /// `d_ion` is not symmetric.
    AsymmetricDionic {
        /// Row of the offending entry.
        row: usize,
        /// Column of the offending entry.
        column: usize,
    },
    /// `d_ion` couples channels of different angular momentum.
    DionicAngularMismatch {
        /// First channel.
        channel_i: usize,
        /// Second channel.
        channel_j: usize,
        /// Angular momentum of the first channel.
        l_i: usize,
        /// Angular momentum of the second channel.
        l_j: usize,
    },
    /// A field required or forbidden by the dataset kind is present or absent.
    KindFieldMismatch {
        /// Dataset kind.
        kind: DatasetKind,
        /// Field name.
        field: &'static str,
        /// Whether the kind requires the field.
        expected_present: bool,
        /// Whether the field is present.
        actual_present: bool,
    },
    /// The separate convention is only defined for PAW data.
    SeparateRequiresPaw {
        /// Dataset kind.
        kind: DatasetKind,
    },
    /// The augmentation representation does not match the convention.
    AugmentationConventionMismatch {
        /// Declared convention.
        convention: Convention,
        /// Whether the augmentation is stored as shape functions.
        shape: bool,
    },
    /// A field of the separate convention is missing.
    MissingSeparateField {
        /// Field name.
        field: &'static str,
    },
    /// A field that belongs to the separate convention is present in the
    /// augmented convention.
    UnexpectedSeparateField {
        /// Field name.
        field: &'static str,
    },
    /// A field that must be zero in the separate convention is nonzero.
    NonZeroSeparateField {
        /// Field name.
        field: &'static str,
    },
    /// The augmentation cutoff index is outside the radial grid.
    AugmentationCutoffOutOfRange {
        /// Supplied cutoff index.
        cutoff_index: usize,
        /// Number of grid points.
        grid_len: usize,
    },
    /// A channel index of an augmentation entry is outside the projector list.
    AugmentationChannelOutOfRange {
        /// Field name.
        field: &'static str,
        /// Offending channel index.
        channel: usize,
        /// Number of projector channels.
        channels: usize,
    },
    /// An augmentation entry uses an angular momentum forbidden for its pair.
    ForbiddenAugmentationL {
        /// First channel.
        channel_i: usize,
        /// Second channel.
        channel_j: usize,
        /// Angular momentum.
        l: usize,
    },
    /// An augmentation entry was supplied twice.
    DuplicateAugmentationEntry {
        /// First channel.
        channel_i: usize,
        /// Second channel.
        channel_j: usize,
        /// Angular momentum.
        l: usize,
    },
    /// An allowed augmentation entry is missing.
    MissingAugmentationEntry {
        /// First channel.
        channel_i: usize,
        /// Second channel.
        channel_j: usize,
        /// Angular momentum.
        l: usize,
    },
    /// A shape function required by a coefficient is missing.
    MissingShapeFunction {
        /// Angular momentum.
        l: usize,
        /// Number of supplied shape functions.
        available: usize,
    },
    /// The partial-wave arrays do not match the channel list.
    PartialWaveCountMismatch {
        /// Number of radial channels.
        channels: usize,
        /// Number of all-electron partial waves.
        all_electron: usize,
        /// Number of smooth partial waves.
        smooth: usize,
    },
    /// The kinetic-difference matrix does not match the channel list.
    KineticDimensionMismatch {
        /// Number of radial channels.
        channels: usize,
        /// Rows of the matrix.
        rows: usize,
        /// Columns of the matrix.
        columns: usize,
    },
    /// The reference-occupation array does not match the channel list.
    ReferenceOccupationCountMismatch {
        /// Number of radial channels.
        channels: usize,
        /// Supplied number of occupations.
        occupations: usize,
    },
}

impl fmt::Display for SpeciesError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidValenceCharge { value } => {
                write!(
                    formatter,
                    "z_valence = {value} must be finite and non-negative"
                )
            }
            Self::InvalidNuclearCharge { value } => {
                write!(
                    formatter,
                    "nuclear_charge = {value} must be finite and at least z_valence"
                )
            }
            Self::RadialLengthMismatch {
                field,
                expected,
                actual,
            } => write!(
                formatter,
                "{field} has {actual} values, the radial grid has {expected}"
            ),
            Self::NonFiniteValue { field, index } => {
                write!(formatter, "{field}[{index}] is not finite")
            }
            Self::NonFiniteMatrix { field, row, column } => {
                write!(formatter, "{field}({row}, {column}) is not finite")
            }
            Self::UnsupportedL { field, l, max } => {
                write!(formatter, "{field} uses l = {l}, above the supported {max}")
            }
            Self::InvalidChannelJ { channel, l, j } => write!(
                formatter,
                "projector {channel} has j = {j}, not l + 1/2 or l - 1/2 for l = {l}"
            ),
            Self::DionicDimensionMismatch {
                channels,
                rows,
                columns,
            } => write!(
                formatter,
                "d_ion is {rows} x {columns}, expected {channels} x {channels}"
            ),
            Self::AsymmetricDionic { row, column } => write!(
                formatter,
                "d_ion({row}, {column}) differs from d_ion({column}, {row})"
            ),
            Self::DionicAngularMismatch {
                channel_i,
                channel_j,
                l_i,
                l_j,
            } => write!(
                formatter,
                "d_ion({channel_i}, {channel_j}) couples l = {l_i} and l = {l_j}"
            ),
            Self::KindFieldMismatch {
                kind,
                field,
                expected_present,
                actual_present,
            } => write!(
                formatter,
                "{kind} data must have {field} present = {expected_present}, got {actual_present}"
            ),
            Self::SeparateRequiresPaw { kind } => {
                write!(
                    formatter,
                    "the separate convention is not defined for {kind} data"
                )
            }
            Self::AugmentationConventionMismatch { convention, shape } => write!(
                formatter,
                "augmentation representation (shape = {shape}) does not match convention {convention:?}"
            ),
            Self::MissingSeparateField { field } => {
                write!(formatter, "the separate convention requires {field}")
            }
            Self::UnexpectedSeparateField { field } => {
                write!(formatter, "{field} belongs to the separate convention only")
            }
            Self::NonZeroSeparateField { field } => {
                write!(formatter, "{field} must be zero in the separate convention")
            }
            Self::AugmentationCutoffOutOfRange {
                cutoff_index,
                grid_len,
            } => write!(
                formatter,
                "augmentation cutoff index {cutoff_index} is outside the {grid_len}-point grid"
            ),
            Self::AugmentationChannelOutOfRange {
                field,
                channel,
                channels,
            } => write!(
                formatter,
                "{field} references channel {channel}, but there are {channels} channels"
            ),
            Self::ForbiddenAugmentationL {
                channel_i,
                channel_j,
                l,
            } => write!(
                formatter,
                "augmentation angular momentum l = {l} is forbidden for pair ({channel_i}, {channel_j})"
            ),
            Self::DuplicateAugmentationEntry {
                channel_i,
                channel_j,
                l,
            } => write!(
                formatter,
                "augmentation entry ({channel_i}, {channel_j}, l = {l}) was supplied twice"
            ),
            Self::MissingAugmentationEntry {
                channel_i,
                channel_j,
                l,
            } => write!(
                formatter,
                "augmentation entry ({channel_i}, {channel_j}, l = {l}) is missing"
            ),
            Self::MissingShapeFunction { l, available } => write!(
                formatter,
                "shape function g_{l} is required, only {available} functions were supplied"
            ),
            Self::PartialWaveCountMismatch {
                channels,
                all_electron,
                smooth,
            } => write!(
                formatter,
                "expected {channels} partial waves, got {all_electron} all-electron and {smooth} smooth"
            ),
            Self::KineticDimensionMismatch {
                channels,
                rows,
                columns,
            } => write!(
                formatter,
                "kinetic_differences is {rows} x {columns}, expected {channels} x {channels}"
            ),
            Self::ReferenceOccupationCountMismatch {
                channels,
                occupations,
            } => write!(
                formatter,
                "expected {channels} reference occupations, got {occupations}"
            ),
        }
    }
}

impl std::error::Error for SpeciesError {}

fn check_radial(field: &'static str, values: &[f64], grid_len: usize) -> Result<(), SpeciesError> {
    if values.len() != grid_len {
        return Err(SpeciesError::RadialLengthMismatch {
            field,
            expected: grid_len,
            actual: values.len(),
        });
    }
    for (index, &value) in values.iter().enumerate() {
        if !value.is_finite() {
            return Err(SpeciesError::NonFiniteValue { field, index });
        }
    }
    Ok(())
}

fn check_matrix(field: &'static str, matrix: &Matrix) -> Result<(), SpeciesError> {
    for (index, &value) in matrix.data().iter().enumerate() {
        if !value.is_finite() {
            let row = index % matrix.rows();
            let column = index / matrix.rows();
            return Err(SpeciesError::NonFiniteMatrix { field, row, column });
        }
    }
    Ok(())
}

fn check_augmentation_entries(
    field: &'static str,
    channels: &[Channel],
    entries: impl Iterator<Item = (usize, usize, usize)>,
) -> Result<(), SpeciesError> {
    let mut seen = HashSet::new();
    for (channel_i, channel_j, l) in entries {
        for channel in [channel_i, channel_j] {
            if channel >= channels.len() {
                return Err(SpeciesError::AugmentationChannelOutOfRange {
                    field,
                    channel,
                    channels: channels.len(),
                });
            }
        }
        let (i, j) = if channel_i <= channel_j {
            (channel_i, channel_j)
        } else {
            (channel_j, channel_i)
        };
        let (li, lj) = (channels[i].l, channels[j].l);
        if l < li.abs_diff(lj) || l > li + lj || !(li + lj + l).is_multiple_of(2) {
            return Err(SpeciesError::ForbiddenAugmentationL {
                channel_i: i,
                channel_j: j,
                l,
            });
        }
        if !seen.insert((i, j, l)) {
            return Err(SpeciesError::DuplicateAugmentationEntry {
                channel_i: i,
                channel_j: j,
                l,
            });
        }
    }
    for i in 0..channels.len() {
        for j in i..channels.len() {
            for l in allowed_pair_l(channels[i].l, channels[j].l) {
                if !seen.contains(&(i, j, l)) {
                    return Err(SpeciesError::MissingAugmentationEntry {
                        channel_i: i,
                        channel_j: j,
                        l,
                    });
                }
            }
        }
    }
    Ok(())
}

impl Species {
    /// Checks the structural invariants of the internal dataset form.
    ///
    /// This checks array lengths, finiteness, angular-momentum ranges, the
    /// consistency of optional fields with `kind` and `convention`, and that
    /// every allowed augmentation pair is present exactly once. The physics
    /// checks of a dataset kind (projector duality, multipoles, tails) are
    /// done separately by the dataset checks.
    ///
    /// # Errors
    ///
    /// Returns a [`SpeciesError`] naming the first failed invariant.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenro_atomdata::species::Species;
    ///
    /// let species = tenro_atomdata::synthetic::paw_separate().unwrap();
    /// species.validate().unwrap();
    /// ```
    pub fn validate(&self) -> Result<(), SpeciesError> {
        if !self.z_valence.is_finite() || self.z_valence < 0.0 {
            return Err(SpeciesError::InvalidValenceCharge {
                value: self.z_valence,
            });
        }
        if !self.nuclear_charge.is_finite() || self.nuclear_charge < self.z_valence {
            return Err(SpeciesError::InvalidNuclearCharge {
                value: self.nuclear_charge,
            });
        }
        let grid_len = self.grid.len();
        check_radial("local.radial", &self.local.radial, grid_len)?;
        for (channel, projector) in self.projectors.iter().enumerate() {
            check_radial("projectors.radial", &projector.radial, grid_len)?;
            if projector.l > MAX_HARMONIC_L {
                return Err(SpeciesError::UnsupportedL {
                    field: "projectors",
                    l: projector.l,
                    max: MAX_HARMONIC_L,
                });
            }
            if let Some(j) = projector.j {
                if !j.is_finite() {
                    return Err(SpeciesError::NonFiniteValue {
                        field: "projectors.j",
                        index: channel,
                    });
                }
                let l = projector.l as f64;
                if j != l + 0.5 && (projector.l == 0 || j != l - 0.5) {
                    return Err(SpeciesError::InvalidChannelJ {
                        channel,
                        l: projector.l,
                        j,
                    });
                }
            }
        }
        let channels = self.projectors.len();
        if self.d_ion.rows() != channels || self.d_ion.cols() != channels {
            return Err(SpeciesError::DionicDimensionMismatch {
                channels,
                rows: self.d_ion.rows(),
                columns: self.d_ion.cols(),
            });
        }
        check_matrix("d_ion", &self.d_ion)?;
        for row in 0..channels {
            for column in row + 1..channels {
                let upper = self.d_ion.get(row, column);
                let lower = self.d_ion.get(column, row);
                if upper != lower {
                    return Err(SpeciesError::AsymmetricDionic { row, column });
                }
                if self.projectors[row].l != self.projectors[column].l && upper != 0.0 {
                    return Err(SpeciesError::DionicAngularMismatch {
                        channel_i: row,
                        channel_j: column,
                        l_i: self.projectors[row].l,
                        l_j: self.projectors[column].l,
                    });
                }
            }
        }
        if let Some(core) = &self.core {
            check_radial("core.smooth", &core.smooth, grid_len)?;
            if let Some(all_electron) = &core.all_electron {
                check_radial("core.all_electron", all_electron, grid_len)?;
                if self.kind != DatasetKind::Paw {
                    return Err(SpeciesError::KindFieldMismatch {
                        kind: self.kind,
                        field: "core.all_electron",
                        expected_present: false,
                        actual_present: true,
                    });
                }
            }
        }

        let has_augmentation = self.augmentation.is_some();
        match self.kind {
            DatasetKind::NormConserving => {
                if has_augmentation {
                    return Err(SpeciesError::KindFieldMismatch {
                        kind: self.kind,
                        field: "augmentation",
                        expected_present: false,
                        actual_present: true,
                    });
                }
                if self.paw.is_some() {
                    return Err(SpeciesError::KindFieldMismatch {
                        kind: self.kind,
                        field: "paw",
                        expected_present: false,
                        actual_present: true,
                    });
                }
            }
            DatasetKind::Ultrasoft | DatasetKind::Paw => {
                if !has_augmentation {
                    return Err(SpeciesError::KindFieldMismatch {
                        kind: self.kind,
                        field: "augmentation",
                        expected_present: true,
                        actual_present: false,
                    });
                }
                if self.kind == DatasetKind::Paw {
                    if self.paw.is_none() {
                        return Err(SpeciesError::KindFieldMismatch {
                            kind: self.kind,
                            field: "paw",
                            expected_present: true,
                            actual_present: false,
                        });
                    }
                    if self.core.is_none() {
                        return Err(SpeciesError::KindFieldMismatch {
                            kind: self.kind,
                            field: "core",
                            expected_present: true,
                            actual_present: false,
                        });
                    }
                    if self
                        .core
                        .as_ref()
                        .is_some_and(|core| core.all_electron.is_none())
                    {
                        return Err(SpeciesError::KindFieldMismatch {
                            kind: self.kind,
                            field: "core.all_electron",
                            expected_present: true,
                            actual_present: false,
                        });
                    }
                }
            }
        }
        if self.convention == Convention::Separate && self.kind != DatasetKind::Paw {
            return Err(SpeciesError::SeparateRequiresPaw { kind: self.kind });
        }
        if let Some(augmentation) = &self.augmentation {
            match (augmentation, self.convention) {
                (
                    Augmentation::Pairwise {
                        cutoff_index,
                        q_ijl,
                    },
                    Convention::Augmented,
                ) => {
                    if *cutoff_index >= grid_len {
                        return Err(SpeciesError::AugmentationCutoffOutOfRange {
                            cutoff_index: *cutoff_index,
                            grid_len,
                        });
                    }
                    for function in q_ijl {
                        check_radial("augmentation.q_ijl.values", &function.values, grid_len)?;
                    }
                    check_augmentation_entries(
                        "augmentation.q_ijl",
                        &self.projectors,
                        q_ijl
                            .iter()
                            .map(|function| (function.channel_i, function.channel_j, function.l)),
                    )?;
                }
                (
                    Augmentation::Shape {
                        cutoff_index,
                        g_l,
                        delta_ijl,
                    },
                    Convention::Separate,
                ) => {
                    if *cutoff_index >= grid_len {
                        return Err(SpeciesError::AugmentationCutoffOutOfRange {
                            cutoff_index: *cutoff_index,
                            grid_len,
                        });
                    }
                    for values in g_l {
                        check_radial("augmentation.g_l", values, grid_len)?;
                    }
                    for (index, entry) in delta_ijl.iter().enumerate() {
                        if !entry.value.is_finite() {
                            return Err(SpeciesError::NonFiniteValue {
                                field: "augmentation.delta_ijl.value",
                                index,
                            });
                        }
                        if entry.l >= g_l.len() {
                            return Err(SpeciesError::MissingShapeFunction {
                                l: entry.l,
                                available: g_l.len(),
                            });
                        }
                    }
                    check_augmentation_entries(
                        "augmentation.delta_ijl",
                        &self.projectors,
                        delta_ijl
                            .iter()
                            .map(|entry| (entry.channel_i, entry.channel_j, entry.l)),
                    )?;
                }
                (Augmentation::Pairwise { .. }, Convention::Separate) => {
                    return Err(SpeciesError::AugmentationConventionMismatch {
                        convention: self.convention,
                        shape: false,
                    });
                }
                (Augmentation::Shape { .. }, Convention::Augmented) => {
                    return Err(SpeciesError::AugmentationConventionMismatch {
                        convention: self.convention,
                        shape: true,
                    });
                }
            }
        }
        if self.convention == Convention::Separate {
            if self.local.radial.iter().any(|&value| value != 0.0) {
                return Err(SpeciesError::NonZeroSeparateField {
                    field: "local.radial",
                });
            }
            if self.d_ion.data().iter().any(|&value| value != 0.0) {
                return Err(SpeciesError::NonZeroSeparateField { field: "d_ion" });
            }
        }
        if let Some(paw) = &self.paw {
            if paw.all_electron.len() != channels || paw.smooth.len() != channels {
                return Err(SpeciesError::PartialWaveCountMismatch {
                    channels,
                    all_electron: paw.all_electron.len(),
                    smooth: paw.smooth.len(),
                });
            }
            for values in &paw.all_electron {
                check_radial("paw.all_electron", values, grid_len)?;
            }
            for values in &paw.smooth {
                check_radial("paw.smooth", values, grid_len)?;
            }
            if let Some(core_energy) = paw.core_energy
                && !core_energy.is_finite()
            {
                return Err(SpeciesError::NonFiniteValue {
                    field: "paw.core_energy",
                    index: 0,
                });
            }
            if let Some(occupations) = &paw.reference_occupations {
                if occupations.len() != channels {
                    return Err(SpeciesError::ReferenceOccupationCountMismatch {
                        channels,
                        occupations: occupations.len(),
                    });
                }
                for (index, &occupation) in occupations.iter().enumerate() {
                    if !occupation.is_finite() {
                        return Err(SpeciesError::NonFiniteValue {
                            field: "paw.reference_occupations",
                            index,
                        });
                    }
                }
            }
            match self.convention {
                Convention::Separate => {
                    let Some(zero_potential) = &paw.zero_potential else {
                        return Err(SpeciesError::MissingSeparateField {
                            field: "paw.zero_potential",
                        });
                    };
                    check_radial("paw.zero_potential", zero_potential, grid_len)?;
                    let Some(kinetic) = &paw.kinetic_differences else {
                        return Err(SpeciesError::MissingSeparateField {
                            field: "paw.kinetic_differences",
                        });
                    };
                    if kinetic.rows() != channels || kinetic.cols() != channels {
                        return Err(SpeciesError::KineticDimensionMismatch {
                            channels,
                            rows: kinetic.rows(),
                            columns: kinetic.cols(),
                        });
                    }
                    check_matrix("paw.kinetic_differences", kinetic)?;
                }
                Convention::Augmented => {
                    if paw.zero_potential.is_some() {
                        return Err(SpeciesError::UnexpectedSeparateField {
                            field: "paw.zero_potential",
                        });
                    }
                    if paw.kinetic_differences.is_some() {
                        return Err(SpeciesError::UnexpectedSeparateField {
                            field: "paw.kinetic_differences",
                        });
                    }
                }
            }
        }
        check_radial("atomic.density", &self.atomic.density, grid_len)?;
        for (orbital, start) in self.atomic.orbitals.iter().enumerate() {
            if start.l > MAX_HARMONIC_L {
                return Err(SpeciesError::UnsupportedL {
                    field: "atomic.orbitals",
                    l: start.l,
                    max: MAX_HARMONIC_L,
                });
            }
            check_radial("atomic.orbitals.radial", &start.radial, grid_len)?;
            if let Some(occupation) = start.occupation
                && !occupation.is_finite()
            {
                return Err(SpeciesError::NonFiniteValue {
                    field: "atomic.orbitals.occupation",
                    index: orbital,
                });
            }
        }
        Ok(())
    }
}
