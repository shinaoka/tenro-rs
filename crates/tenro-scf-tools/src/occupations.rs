//! Occupations, entropy term and chemical potential.
//!
//! The reduced energy of a level is `x = (e - mu) / width`, so that the
//! occupation of one spin state is a function of `x` only. The low-level
//! [`Smearing::occupation`] returns `f0(x)` (from 1 at `x -> -inf` to 0 at
//! `x -> +inf`) and [`Smearing::entropy`] returns the dimensionless `g(x)`
//! such that the free-energy contribution of one spin state is
//! `width * g(x)` (that is, `-T S` in the book's notation). The pair satisfies
//! `g'(x) = -x f0'(x)`, which is the book's `dF/dN = mu` at fixed levels and
//! width.
//!
//! The published formulas are used:
//! * Gaussian: `f0(x) = erfc(x)/2`, `g(x) = -exp(-x^2)/(2 sqrt(pi))`.
//! * Fermi-Dirac: `f0(x) = 1/(1 + exp(x))`,
//!   `g(x) = f0 ln f0 + (1 - f0) ln(1 - f0)`.
//! * Methfessel-Paxton, first order (Methfessel & Paxton, PRB 40, 3616
//!   (1989)): `f0(x) = erfc(x)/2 - x exp(-x^2)/(2 sqrt(pi))`. The entropy is
//!   derived from the pair relation: `g(x) = (x^2/2 - 1/4) exp(-x^2)/sqrt(pi)`.
//!   The occupations are not cut off at zero.
//! * Marzari-Vanderbilt cold smearing (Marzari, Vanderbilt, De Vita & Payne,
//!   PRL 82, 3296 (1999)) with `y = -x - 1/sqrt(2)`:
//!   `f0(x) = (1 + erf(y))/2 + exp(-y^2)/sqrt(2 pi)`,
//!   `g(x) = y exp(-y^2)/sqrt(2 pi)`.
//!
//! The factor of the width is included in the high-level entropy term; the
//! scaling test in the unit tests checks it.
//!
//! Provenance: the conventions for Gaussian, Fermi-Dirac and Marzari-Vanderbilt
//! smearing were checked against SIRIUS `dft/smearing` at commit 035af6f; no
//! file is copied or ported from SIRIUS. The Methfessel-Paxton pair is from the
//! published paper (Methfessel & Paxton, PRB 40, 3616 (1989)) and the relation
//! `g'(x) = -x f'(x)`. No GPL source was read or used.

use std::fmt;

/// Smearing scheme.
///
/// ```
/// use tenro_scf_tools::Smearing;
///
/// let scheme = Smearing::Gaussian;
/// assert!((scheme.occupation(0.0) - 0.5).abs() < 1e-15);
/// assert!(scheme.entropy(0.0) < 0.0);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Smearing {
    /// Fixed occupations (insulator): occupied levels get the full spin
    /// degeneracy, empty levels zero. The number of occupied bands per
    /// `(k, spin)` slot is determined by the electron number.
    Fixed,
    /// Gaussian smearing.
    Gaussian,
    /// Fermi-Dirac smearing.
    FermiDirac,
    /// First-order Methfessel-Paxton smearing.
    MethfesselPaxton,
    /// Marzari-Vanderbilt cold smearing.
    MarzariVanderbilt,
}

const SQRT_PI: f64 = 1.772_453_850_905_516;
const SQRT_2PI: f64 = 2.506_628_274_631_000_7;
const INV_SQRT_2: f64 = std::f64::consts::FRAC_1_SQRT_2;

/// Distance `(eps_top - mu) / width` below which the highest band is reported.
///
/// The bounds make the remaining occupation and entropy of the highest band
/// negligible compared with the electron-number tolerance of `1e-12`. The
/// Fermi-Dirac tail decays only exponentially, hence its larger bound.
const TAIL_BOUND_GAUSSIAN: f64 = 8.0;
const TAIL_BOUND_FERMI_DIRAC: f64 = 32.0;
const TAIL_BOUND_METHFESSEL_PAXTON: f64 = 8.0;
const TAIL_BOUND_MARZARI_VANDERBILT: f64 = 8.0;

/// Tolerance of the electron number and of the residual at a root.
const N_TOLERANCE: f64 = 1e-12;

/// Multiplier of `f64::EPSILON` used to recognise rounding noise in sums of
/// k-point weights and band capacities.
const ROUNDING_FACTOR: f64 = 16.0;

/// A small residual or derivative relative to the largest term is re-evaluated
/// in the log domain so that underflow or cancellation does not turn it into a
/// zero.
const NORMAL_SUM_REL_TOL: f64 = 1e-12;

/// Magnitude below which tail or derivative terms (or
/// `NORMAL_SUM_REL_TOL * max_abs`) approach the IEEE 754 subnormal range
/// (`f64::MIN_POSITIVE ~ 2.225e-308`). Re-evaluating the sign in the log
/// domain below this threshold avoids subnormal quantization and partial
/// underflow of individual terms (e.g. wide gaps around 50-55 w and beyond).
const NORMAL_SUM_MIN_MAGNITUDE: f64 = 1e-250;

/// Dimensionless slope below which the selected root is reported as flat.
/// The slope is `dN/du` with `u = mu/width`; the comparison is relative to
/// the total k-point weight times the spin degeneracy (one band's capacity),
/// so adding empty bands does not change the warning.
const SMALL_SLOPE_RATIO: f64 = 1e-3;

/// Relative distance to the Gaussian reference below which two roots are
/// considered equally near (an error) or almost equally near (a warning).
const ROOT_TIE_ERROR: f64 = 1e-9;
const ROOT_TIE_WARNING: f64 = 1e-2;

impl Smearing {
    /// Occupation `f0(x)` of one spin state at reduced energy
    /// `x = (e - mu) / width`.
    ///
    /// For [`Smearing::Fixed`] this is the step function `1` for `x < 0` and
    /// `0` for `x > 0`; the high-level function uses the fixed band filling
    /// instead.
    pub fn occupation(self, x: f64) -> f64 {
        match self {
            Smearing::Fixed => {
                if x < 0.0 {
                    1.0
                } else if x > 0.0 {
                    0.0
                } else {
                    0.5
                }
            }
            Smearing::Gaussian => 0.5 * erfc(x),
            Smearing::FermiDirac => fermi_dirac_occupation(x),
            Smearing::MethfesselPaxton => methfessel_paxton_occupation(x),
            Smearing::MarzariVanderbilt => marzari_vanderbilt_occupation(x),
        }
    }

    /// Dimensionless entropy `g(x)` such that the free-energy contribution of
    /// one spin state is `width * g(x)` (the `-T S` term of the book).
    pub fn entropy(self, x: f64) -> f64 {
        match self {
            Smearing::Fixed => 0.0,
            Smearing::Gaussian => gaussian_entropy(x),
            Smearing::FermiDirac => fermi_dirac_entropy(x),
            Smearing::MethfesselPaxton => methfessel_paxton_entropy(x),
            Smearing::MarzariVanderbilt => marzari_vanderbilt_entropy(x),
        }
    }

    /// Derivative `df0/dx` of [`Smearing::occupation`].
    pub fn occupation_derivative(self, x: f64) -> f64 {
        match self {
            Smearing::Fixed => 0.0,
            Smearing::Gaussian => -(-x * x).exp() / SQRT_PI,
            Smearing::FermiDirac => fermi_dirac_derivative(x),
            Smearing::MethfesselPaxton => methfessel_paxton_derivative(x),
            Smearing::MarzariVanderbilt => marzari_vanderbilt_derivative(x),
        }
    }

    fn tail_bound(self) -> Option<f64> {
        match self {
            Smearing::Fixed => None,
            Smearing::Gaussian => Some(TAIL_BOUND_GAUSSIAN),
            Smearing::FermiDirac => Some(TAIL_BOUND_FERMI_DIRAC),
            Smearing::MethfesselPaxton => Some(TAIL_BOUND_METHFESSEL_PAXTON),
            Smearing::MarzariVanderbilt => Some(TAIL_BOUND_MARZARI_VANDERBILT),
        }
    }
}

fn gaussian_entropy(x: f64) -> f64 {
    let x2 = x * x;
    if x2 > 745.0 {
        0.0
    } else {
        -(-x2).exp() / (2.0 * SQRT_PI)
    }
}

fn erfc(x: f64) -> f64 {
    if x >= 2.0 {
        erfc_continued_fraction(x)
    } else if x <= -2.0 {
        2.0 - erfc_continued_fraction(-x)
    } else {
        1.0 - erf_series(x)
    }
}

/// Power series of erf for `|x| < 2`.
fn erf_series(x: f64) -> f64 {
    let x2 = x * x;
    let mut term = x;
    let mut sum = x;
    let mut n = 1.0;
    loop {
        term *= -x2 / n;
        let add = term / (2.0 * n + 1.0);
        sum += add;
        n += 1.0;
        if add.abs() <= 1e-18 * sum.abs() || n > 200.0 {
            break;
        }
    }
    2.0 / SQRT_PI * sum
}

fn erfc_cf_factor(x: f64) -> f64 {
    // Continued fraction for erfc(x), x >= 2:
    // erfc(x) = exp(-x^2)/sqrt(pi) * 1/(x + (1/2)/(x + (1)/(x + (3/2)/(x+...))))
    // Evaluate with modified Lentz.
    let tiny = 1e-300;
    let mut f = x;
    let mut c = f;
    let mut d = 0.0;
    for n in 1..=300 {
        let a = 0.5 * (n as f64);
        d = x + a * d;
        if d.abs() < tiny {
            d = tiny;
        }
        c = x + a / c;
        if c.abs() < tiny {
            c = tiny;
        }
        d = 1.0 / d;
        let delta = c * d;
        f *= delta;
        if (delta - 1.0).abs() < 1e-17 {
            break;
        }
    }
    f
}

fn erfc_continued_fraction(x: f64) -> f64 {
    (-x * x).exp() / (SQRT_PI * erfc_cf_factor(x))
}

/// Natural logarithm of `erfc(x)` for `x >= 0`, including the range where
/// `erfc` itself underflows.
fn log_erfc_nonneg(x: f64) -> f64 {
    if x < 2.0 {
        erfc(x).ln()
    } else if x > 1e150 {
        f64::NEG_INFINITY
    } else {
        let f = erfc_cf_factor(x);
        -x * x - (SQRT_PI * f).ln()
    }
}

/// Natural logarithm of `erfc(x)` for any finite `x`.
fn log_erfc_real(x: f64) -> f64 {
    if x >= 0.0 {
        log_erfc_nonneg(x)
    } else {
        let erfc_pos = erfc(-x);
        std::f64::consts::LN_2 + (-0.5 * erfc_pos).ln_1p()
    }
}

fn fermi_dirac_occupation(x: f64) -> f64 {
    if x >= 0.0 {
        let e = (-x).exp();
        e / (1.0 + e)
    } else {
        let e = x.exp();
        1.0 / (1.0 + e)
    }
}

fn fermi_dirac_derivative(x: f64) -> f64 {
    let ax = x.abs();
    let e = (-ax).exp();
    let f = e / (1.0 + e);
    -f * (1.0 - f)
}

fn fermi_dirac_entropy(x: f64) -> f64 {
    let ax = x.abs();
    let e = (-ax).exp();
    if e == 0.0 {
        return 0.0;
    }
    let f = e / (1.0 + e);
    -(ax * f + e.ln_1p())
}

fn methfessel_paxton_occupation(x: f64) -> f64 {
    let x2 = x * x;
    if x2 > 745.0 {
        return if x < 0.0 { 1.0 } else { 0.0 };
    }
    let gauss = 0.5 * erfc(x);
    let correction = -x * (-x2).exp() / (2.0 * SQRT_PI);
    gauss + correction
}

fn methfessel_paxton_derivative(x: f64) -> f64 {
    let x2 = x * x;
    if x2 > 745.0 {
        return 0.0;
    }
    (-x2).exp() * (x2 - 1.5) / SQRT_PI
}

fn methfessel_paxton_entropy(x: f64) -> f64 {
    let x2 = x * x;
    if x2 > 745.0 {
        return 0.0;
    }
    (0.5 * x2 - 0.25) * (-x2).exp() / SQRT_PI
}

fn marzari_vanderbilt_y(x: f64) -> f64 {
    -x - INV_SQRT_2
}

fn marzari_vanderbilt_occupation(x: f64) -> f64 {
    let y = marzari_vanderbilt_y(x);
    let y2 = y * y;
    let tail = if y2 > 745.0 {
        0.0
    } else {
        (-y2).exp() / SQRT_2PI
    };
    0.5 * erfc(-y) + tail
}

fn marzari_vanderbilt_derivative(x: f64) -> f64 {
    let y = marzari_vanderbilt_y(x);
    let y2 = y * y;
    if y2 > 745.0 {
        return 0.0;
    }
    (-y2).exp() * (std::f64::consts::SQRT_2 * y - 1.0) / SQRT_PI
}

fn marzari_vanderbilt_entropy(x: f64) -> f64 {
    let y = marzari_vanderbilt_y(x);
    let y2 = y * y;
    if y2 > 745.0 {
        return 0.0;
    }
    y * (-y2).exp() / SQRT_2PI
}

/// `1 - f0(x)` evaluated without cancellation for `x < 0` (and correctly for
/// other values as well).
fn occupation_complement(smearing: Smearing, x: f64) -> f64 {
    match smearing {
        Smearing::Fixed => 1.0 - smearing.occupation(x),
        Smearing::Gaussian => {
            if x <= 0.0 {
                0.5 * erfc(-x)
            } else {
                1.0 - 0.5 * erfc(x)
            }
        }
        Smearing::FermiDirac => {
            if x <= 0.0 {
                let e = x.exp();
                e / (1.0 + e)
            } else {
                1.0 - fermi_dirac_occupation(x)
            }
        }
        Smearing::MethfesselPaxton => {
            if x < 0.0 {
                let a = -x;
                let a2 = a * a;
                if a2 > 745.0 {
                    0.0
                } else {
                    0.5 * erfc(a) - a * (-a2).exp() / (2.0 * SQRT_PI)
                }
            } else {
                1.0 - methfessel_paxton_occupation(x)
            }
        }
        Smearing::MarzariVanderbilt => {
            if x < 0.0 {
                let y = marzari_vanderbilt_y(x);
                let y2 = y * y;
                if y2 > 745.0 {
                    0.0
                } else {
                    0.5 * erfc(y) - (-y2).exp() / SQRT_2PI
                }
            } else {
                1.0 - marzari_vanderbilt_occupation(x)
            }
        }
    }
}

/// Eigenvalues of one k point and one spin channel.
///
/// ```
/// use tenro_scf_tools::KsBands;
///
/// let eigenvalues = [-0.5, 0.5];
/// let slot = KsBands {
///     k: 0,
///     spin: 0,
///     weight: 1.0,
///     eigenvalues: &eigenvalues,
/// };
/// assert_eq!(slot.eigenvalues.len(), 2);
/// ```
#[derive(Clone, Copy, Debug)]
pub struct KsBands<'a> {
    /// k-point index (reported in warnings).
    pub k: usize,
    /// Spin-channel index (reported in warnings).
    pub spin: usize,
    /// Weight `w_k` of this k point, without the spin degeneracy.
    pub weight: f64,
    /// Eigenvalues in Hartree, in ascending order.
    pub eigenvalues: &'a [f64],
}

/// Input of [`occupations`].
///
/// ```
/// use tenro_scf_tools::{KsBands, OccupationsInput, Smearing};
///
/// let eigenvalues = [-0.5, 0.5];
/// let slots = [KsBands {
///     k: 0,
///     spin: 0,
///     weight: 1.0,
///     eigenvalues: &eigenvalues,
/// }];
/// let input = OccupationsInput {
///     slots: &slots,
///     spin_degeneracy: 2.0,
///     electron_count: 1.0,
///     smearing: Smearing::Gaussian,
///     width: 0.2,
/// };
/// assert_eq!(input.slots.len(), 1);
/// ```
#[derive(Clone, Copy, Debug)]
pub struct OccupationsInput<'a> {
    /// All `(k, spin)` slots. A spin-polarized calculation passes both spin
    /// channels with `spin_degeneracy = 1`; an unpolarized calculation passes
    /// one channel per k point with `spin_degeneracy = 2`.
    pub slots: &'a [KsBands<'a>],
    /// Number of spin states represented by each level (`2` for unpolarized,
    /// `1` when the spin channels are supplied separately).
    pub spin_degeneracy: f64,
    /// Target electron number.
    pub electron_count: f64,
    /// Smearing scheme.
    pub smearing: Smearing,
    /// Smearing width in Hartree. Ignored for [`Smearing::Fixed`].
    pub width: f64,
}

/// Occupations `f_nk` of individual levels, including the spin degeneracy.
///
/// ```
/// use tenro_scf_tools::{
///     KsBands, LevelOccupations, OccupationsInput, Smearing, occupations,
/// };
///
/// let eigenvalues = [-0.5, 0.5];
/// let slots = [KsBands {
///     k: 0,
///     spin: 0,
///     weight: 1.0,
///     eigenvalues: &eigenvalues,
/// }];
/// let result = occupations(&OccupationsInput {
///     slots: &slots,
///     spin_degeneracy: 2.0,
///     electron_count: 1.0,
///     smearing: Smearing::FermiDirac,
///     width: 0.2,
/// })
/// .unwrap();
/// let f: LevelOccupations = result.f;
/// assert_eq!(f.as_slice().len(), 2);
/// for (value, &eps) in f.iter().zip(&eigenvalues) {
///     let expected = 2.0
///         * Smearing::FermiDirac.occupation((eps - result.chemical_potential) / 0.2);
///     assert!((value - expected).abs() < 1e-12);
/// }
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct LevelOccupations(Vec<f64>);

impl LevelOccupations {
    /// Borrow the values in the order of the input slots and bands.
    pub fn as_slice(&self) -> &[f64] {
        &self.0
    }

    /// Consume and return the values.
    pub fn into_vec(self) -> Vec<f64> {
        self.0
    }
}

impl std::ops::Deref for LevelOccupations {
    type Target = [f64];

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

/// Integration weights `F_nk = w_k f_nk`, the only occupation array used in
/// density, band sum and derivatives.
///
/// ```
/// use tenro_scf_tools::{
///     KsBands, OccupationsInput, Smearing, WeightedOccupations, occupations,
/// };
///
/// let eigenvalues = [-0.5, 0.5];
/// let slots = [KsBands {
///     k: 0,
///     spin: 0,
///     weight: 1.0,
///     eigenvalues: &eigenvalues,
/// }];
/// let result = occupations(&OccupationsInput {
///     slots: &slots,
///     spin_degeneracy: 2.0,
///     electron_count: 1.0,
///     smearing: Smearing::Gaussian,
///     width: 0.2,
/// })
/// .unwrap();
/// let weighted: WeightedOccupations = result.weighted;
/// assert_eq!(weighted.as_slice().len(), 2);
/// assert!((weighted[0] - slots[0].weight * result.f[0]).abs() < 1e-15);
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct WeightedOccupations(Vec<f64>);

impl WeightedOccupations {
    /// Borrow the values in the order of the input slots and bands.
    pub fn as_slice(&self) -> &[f64] {
        &self.0
    }

    /// Consume and return the values.
    pub fn into_vec(self) -> Vec<f64> {
        self.0
    }
}

impl std::ops::Deref for WeightedOccupations {
    type Target = [f64];

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

/// Non-fatal reports from the occupation calculation.
#[derive(Clone, Debug, PartialEq)]
pub enum Warning {
    /// The highest band of this `(k, spin)` slot is closer to the chemical
    /// potential than the scheme's tail bound; `distance` is
    /// `(eps_top - mu) / width`. This test uses the distance only, never the
    /// value of the occupation.
    TopBandTooClose {
        /// k-point index of the slot.
        k: usize,
        /// Spin-channel index of the slot.
        spin: usize,
        /// `(eps_top - mu) / width`.
        distance: f64,
    },
    /// `dN/du` at the selected root is small or negative (`u = mu/width`).
    SmallOrNegativeSlope {
        /// Dimensionless slope `dN/du`.
        slope: f64,
    },
    /// Another root is almost equally far from the Gaussian reference as the
    /// selected root.
    NearlyEquidistantRoot {
        /// Selected chemical potential.
        selected: f64,
        /// Other chemical potential.
        other: f64,
    },
    /// With fixed occupations, two k points of the same spin channel have a
    /// different number of filled bands.
    FixedFilledBandsDiffer {
        /// Spin-channel index.
        spin: usize,
        /// k-point index of this slot.
        k: usize,
        /// Number of filled bands at this k point.
        filled: usize,
        /// k-point index of the reference slot of the same spin.
        reference_k: usize,
        /// Number of filled bands at the reference k point.
        reference_filled: usize,
    },
}

/// Typed errors of the occupation calculation.
#[derive(Clone, Debug, PartialEq)]
pub enum OccupationsError {
    /// A smeared scheme needs a positive finite width.
    InvalidWidth {
        /// Supplied width.
        width: f64,
    },
    /// The spin degeneracy must be positive and finite.
    InvalidSpinDegeneracy {
        /// Supplied degeneracy.
        spin_degeneracy: f64,
    },
    /// The electron number must be positive and finite.
    InvalidElectronCount {
        /// Supplied electron number.
        electron_count: f64,
    },
    /// A k-point weight must be non-negative and finite, and the total weight
    /// must be positive.
    InvalidWeight {
        /// Index of the offending slot.
        index: usize,
        /// Supplied weight.
        weight: f64,
    },
    /// A slot with positive weight has no eigenvalues.
    EmptySlot {
        /// Index of the offending slot.
        index: usize,
    },
    /// An eigenvalue is NaN or infinite.
    InvalidEigenvalue {
        /// k-point index of the slot.
        k: usize,
        /// Spin-channel index of the slot.
        spin: usize,
        /// Band index inside the slot.
        band: usize,
        /// Supplied eigenvalue.
        value: f64,
    },
    /// The eigenvalues of a slot are not in ascending order.
    UnsortedEigenvalues {
        /// k-point index of the slot.
        k: usize,
        /// Spin-channel index of the slot.
        spin: usize,
        /// Band index inside the slot at which the order breaks.
        band: usize,
        /// Previous eigenvalue.
        previous: f64,
        /// Supplied eigenvalue smaller than `previous`.
        value: f64,
    },
    /// The electron number equals or exceeds the nominal capacity of the
    /// bands (equals is also an error for smeared schemes because the tail
    /// must be covered).
    TooFewBands {
        /// Target electron number.
        electron_count: f64,
        /// Nominal capacity `sum_slots w_k * spin_degeneracy * n_bands`.
        capacity: f64,
    },
    /// Fixed occupations cannot represent this electron number exactly as a
    /// weighted sum of filled levels.
    FixedOccupationsIncompatible {
        /// Target electron number.
        electron_count: f64,
    },
    /// No chemical potential root was found.
    NoChemicalPotential {
        /// Target electron number.
        electron_count: f64,
    },
    /// Two roots are equally near the Gaussian reference.
    AmbiguousChemicalPotential {
        /// First root.
        first: f64,
        /// Second root.
        second: f64,
    },
    /// The bisection did not reach its tolerance.
    NotConverged {
        /// Target electron number.
        electron_count: f64,
    },
}

impl fmt::Display for OccupationsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            OccupationsError::InvalidWidth { width } => {
                write!(f, "smearing width must be positive and finite, got {width}")
            }
            OccupationsError::InvalidSpinDegeneracy { spin_degeneracy } => write!(
                f,
                "spin degeneracy must be positive and finite, got {spin_degeneracy}"
            ),
            OccupationsError::InvalidElectronCount { electron_count } => write!(
                f,
                "electron number must be positive and finite, got {electron_count}"
            ),
            OccupationsError::InvalidWeight { index, weight } => write!(
                f,
                "k-point weight of slot {index} must be non-negative and finite, got {weight}"
            ),
            OccupationsError::EmptySlot { index } => {
                write!(f, "slot {index} has positive weight but no bands")
            }
            OccupationsError::InvalidEigenvalue {
                k,
                spin,
                band,
                value,
            } => write!(
                f,
                "eigenvalue of band {band} at k {k}, spin {spin} must be finite, got {value}"
            ),
            OccupationsError::UnsortedEigenvalues {
                k,
                spin,
                band,
                previous,
                value,
            } => write!(
                f,
                "eigenvalues at k {k}, spin {spin} are not ascending: band {band} is {value}, after {previous}"
            ),
            OccupationsError::TooFewBands {
                electron_count,
                capacity,
            } => write!(
                f,
                "too few bands: electron number {electron_count} reaches or exceeds the capacity {capacity}"
            ),
            OccupationsError::FixedOccupationsIncompatible { electron_count } => write!(
                f,
                "fixed occupations cannot represent electron number {electron_count} as a weighted sum of filled levels"
            ),
            OccupationsError::NoChemicalPotential { electron_count } => {
                write!(
                    f,
                    "no chemical potential found for electron number {electron_count}"
                )
            }
            OccupationsError::AmbiguousChemicalPotential { first, second } => write!(
                f,
                "two roots are equally near the Gaussian chemical potential: {first} and {second}"
            ),
            OccupationsError::NotConverged { electron_count } => write!(
                f,
                "chemical potential bisection did not converge for electron number {electron_count}"
            ),
        }
    }
}

impl std::error::Error for OccupationsError {}

/// Result of [`occupations`].
///
/// ```
/// use tenro_scf_tools::{KsBands, OccupationsInput, Smearing, occupations};
///
/// let eigenvalues = [-1.0, 1.0];
/// let slots = [KsBands {
///     k: 0,
///     spin: 0,
///     weight: 1.0,
///     eigenvalues: &eigenvalues,
/// }];
/// let result = occupations(&OccupationsInput {
///     slots: &slots,
///     spin_degeneracy: 1.0,
///     electron_count: 1.0,
///     smearing: Smearing::Gaussian,
///     width: 0.5,
/// })
/// .unwrap();
/// assert!((result.electron_count - 1.0).abs() < 1e-12);
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct Occupations {
    /// Chemical potential. For [`Smearing::Fixed`] this is the highest
    /// occupied level.
    pub chemical_potential: f64,
    /// Occupations `f_nk` per level (including the spin degeneracy).
    pub f: LevelOccupations,
    /// Integration weights `F_nk = w_k f_nk`.
    pub weighted: WeightedOccupations,
    /// `sum_nk F_nk`.
    pub electron_count: f64,
    /// Band sum `sum_nk F_nk eps_nk`.
    pub band_sum: f64,
    /// The entropy energy term `-T S` (zero for fixed occupations).
    pub entropy_term: f64,
    /// Free energy `band_sum + entropy_term`.
    pub free_energy: f64,
    /// For [`Smearing::Fixed`], `(HOMO, LUMO)` when `LUMO > HOMO`.
    pub gap: Option<(f64, f64)>,
    /// Non-fatal reports, in deterministic order.
    pub warnings: Vec<Warning>,
}

/// Compute occupations, the entropy term and the chemical potential.
///
/// The input eigenvalues are in ascending order. The returned arrays follow
/// the order of `input.slots` and, inside each slot, the order of the
/// eigenvalues.
///
/// For nonmonotonic smearing (Methfessel-Paxton and Marzari-Vanderbilt) the
/// root nearest the Gaussian chemical potential is selected. Local extrema of
/// the derivative that split the branches are searched on a uniform grid of
/// step `0.05` in `u = mu / width`; extrema narrower than this step can be
/// missed.
///
/// # Errors
///
/// Returns a typed [`OccupationsError`] if:
/// * the spin degeneracy, electron count, width or a k-point weight is invalid;
/// * a slot with positive weight has no bands, an eigenvalue is not finite, or
///   the eigenvalues of a slot are not ascending;
/// * the electron count reaches or exceeds the band capacity (with a rounding
///   tolerance), or fixed occupations cannot represent it as a weighted sum of
///   filled levels;
/// * no chemical potential root exists, two roots are equally near the
///   Gaussian reference, the bisection cannot bracket a root, or the returned
///   electron number misses the tolerance because one representable step in
///   the chemical potential is too coarse.
///
/// # Examples
///
/// ```
/// use tenro_scf_tools::{KsBands, OccupationsInput, Smearing, occupations};
///
/// let eigenvalues = [-1.0, 1.0];
/// let slots = [KsBands {
///     k: 0,
///     spin: 0,
///     weight: 1.0,
///     eigenvalues: &eigenvalues,
/// }];
/// let result = occupations(&OccupationsInput {
///     slots: &slots,
///     spin_degeneracy: 2.0,
///     electron_count: 1.0,
///     smearing: Smearing::FermiDirac,
///     width: 0.2,
/// })
/// .unwrap();
/// assert!((result.electron_count - 1.0).abs() < 1e-12);
/// assert!(result.free_energy.is_finite());
/// ```
pub fn occupations(input: &OccupationsInput<'_>) -> Result<Occupations, OccupationsError> {
    validate(input)?;

    let mut total_weight_sum = CompensatedSum::new();
    for slot in input.slots {
        total_weight_sum.add(slot.weight * input.spin_degeneracy);
    }
    let total_weight = total_weight_sum.total();
    if total_weight <= 0.0 {
        return Err(OccupationsError::InvalidWeight {
            index: 0,
            weight: 0.0,
        });
    }

    if input.smearing == Smearing::Fixed {
        return fixed_occupations(input);
    }

    let mut capacity_sum = CompensatedSum::new();
    for slot in input.slots {
        capacity_sum.add(slot.weight * input.spin_degeneracy * slot.eigenvalues.len() as f64);
    }
    let capacity = capacity_sum.total();
    let capacity_tolerance =
        ROUNDING_FACTOR * f64::EPSILON * (capacity.abs() + input.electron_count.abs());
    if input.electron_count >= capacity - capacity_tolerance {
        return Err(OccupationsError::TooFewBands {
            electron_count: input.electron_count,
            capacity,
        });
    }

    let spectrum = Spectrum::new(
        input.slots,
        input.spin_degeneracy,
        input.width,
        input.electron_count,
    );

    let mut warnings = Vec::new();
    let u = match input.smearing {
        Smearing::Gaussian | Smearing::FermiDirac => {
            let u = find_monotonic_root(&spectrum, input.smearing, None)?;
            let slope = spectrum.derivative_u(input.smearing, u);
            if slope <= SMALL_SLOPE_RATIO * total_weight {
                warnings.push(Warning::SmallOrNegativeSlope { slope });
            }
            u
        }
        Smearing::MethfesselPaxton | Smearing::MarzariVanderbilt => {
            let (u, selection_warnings) =
                find_nonmonotonic_root(&spectrum, input.smearing, total_weight)?;
            warnings.extend(selection_warnings);
            u
        }
        Smearing::Fixed => unreachable!(),
    };

    let mu = spectrum.root_to_mu(u);
    let mut f = Vec::with_capacity(total_levels(input.slots));
    let mut weighted = Vec::with_capacity(total_levels(input.slots));
    let mut electron_count = CompensatedSum::new();
    let mut band_sum = CompensatedSum::new();
    let mut entropy_term = CompensatedSum::new();

    for slot in input.slots {
        for &eps in slot.eigenvalues {
            let x = spectrum.reduced_energy(eps) - u;
            let f0 = input.smearing.occupation(x);
            let f_level = input.spin_degeneracy * f0;
            let f_weighted = slot.weight * f_level;
            f.push(f_level);
            weighted.push(f_weighted);
            electron_count.add(f_weighted);
            band_sum.add(f_weighted * eps);
            entropy_term
                .add(slot.weight * input.spin_degeneracy * input.width * input.smearing.entropy(x));
        }
    }

    let electron_count = electron_count.total();
    let band_sum = band_sum.total();
    let entropy_term = entropy_term.total();
    let free_energy = band_sum + entropy_term;

    if (electron_count - input.electron_count).abs() > N_TOLERANCE {
        return Err(OccupationsError::NotConverged {
            electron_count: input.electron_count,
        });
    }

    if let Some(bound) = input.smearing.tail_bound() {
        for slot in input.slots {
            if let Some(&eps_top) = slot.eigenvalues.last() {
                let distance = spectrum.reduced_energy(eps_top) - u;
                if distance < bound {
                    warnings.push(Warning::TopBandTooClose {
                        k: slot.k,
                        spin: slot.spin,
                        distance,
                    });
                }
            }
        }
    }

    Ok(Occupations {
        chemical_potential: mu,
        f: LevelOccupations(f),
        weighted: WeightedOccupations(weighted),
        electron_count,
        band_sum,
        entropy_term,
        free_energy,
        gap: None,
        warnings,
    })
}

fn total_levels(slots: &[KsBands<'_>]) -> usize {
    slots.iter().map(|slot| slot.eigenvalues.len()).sum()
}

fn validate(input: &OccupationsInput<'_>) -> Result<(), OccupationsError> {
    if !input.spin_degeneracy.is_finite() || input.spin_degeneracy <= 0.0 {
        return Err(OccupationsError::InvalidSpinDegeneracy {
            spin_degeneracy: input.spin_degeneracy,
        });
    }
    if !input.electron_count.is_finite() || input.electron_count <= 0.0 {
        return Err(OccupationsError::InvalidElectronCount {
            electron_count: input.electron_count,
        });
    }
    if input.smearing != Smearing::Fixed && (!input.width.is_finite() || input.width <= 0.0) {
        return Err(OccupationsError::InvalidWidth { width: input.width });
    }
    for (index, slot) in input.slots.iter().enumerate() {
        if !slot.weight.is_finite() || slot.weight < 0.0 {
            return Err(OccupationsError::InvalidWeight {
                index,
                weight: slot.weight,
            });
        }
        if slot.weight > 0.0 && slot.eigenvalues.is_empty() {
            return Err(OccupationsError::EmptySlot { index });
        }
        let mut previous = None;
        for (band, &value) in slot.eigenvalues.iter().enumerate() {
            if !value.is_finite() {
                return Err(OccupationsError::InvalidEigenvalue {
                    k: slot.k,
                    spin: slot.spin,
                    band,
                    value,
                });
            }
            if let Some(previous) = previous
                && value < previous
            {
                return Err(OccupationsError::UnsortedEigenvalues {
                    k: slot.k,
                    spin: slot.spin,
                    band,
                    previous,
                    value,
                });
            }
            previous = Some(value);
        }
    }
    Ok(())
}

fn fixed_occupations(input: &OccupationsInput<'_>) -> Result<Occupations, OccupationsError> {
    let capacity = input
        .slots
        .iter()
        .map(|slot| slot.weight * input.spin_degeneracy * slot.eigenvalues.len() as f64)
        .sum::<f64>();
    if input.electron_count > capacity + N_TOLERANCE {
        return Err(OccupationsError::TooFewBands {
            electron_count: input.electron_count,
            capacity,
        });
    }

    let total = total_levels(input.slots);
    let mut entries: Vec<(f64, usize, f64)> = Vec::with_capacity(total);
    let mut flat_index = 0;
    for slot in input.slots {
        let level_capacity = slot.weight * input.spin_degeneracy;
        for &eps in slot.eigenvalues {
            entries.push((eps, flat_index, level_capacity));
            flat_index += 1;
        }
    }
    entries.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    let mut selected = vec![false; total];
    let mut cumulative = 0.0;
    let mut compensation = 0.0;
    let mut cut = None;
    for (index, &(_, _, level_capacity)) in entries.iter().enumerate() {
        let y = level_capacity - compensation;
        let t = cumulative + y;
        compensation = (t - cumulative) - y;
        cumulative = t;
        if (cumulative - input.electron_count).abs() <= N_TOLERANCE {
            cut = Some(index + 1);
            break;
        }
        if cumulative > input.electron_count + N_TOLERANCE {
            break;
        }
    }
    let Some(cut) = cut else {
        return Err(OccupationsError::FixedOccupationsIncompatible {
            electron_count: input.electron_count,
        });
    };
    for &(_, flat, _) in &entries[..cut] {
        selected[flat] = true;
    }

    let mut f = Vec::with_capacity(total);
    let mut weighted = Vec::with_capacity(total);
    let mut electron_count = CompensatedSum::new();
    let mut band_sum = CompensatedSum::new();
    let mut highest_occupied = f64::NEG_INFINITY;
    let mut lowest_unoccupied = f64::INFINITY;
    let mut flat_index = 0;
    let mut filled_per_spin: Vec<(usize, usize, usize)> = Vec::new();
    let mut warnings = Vec::new();

    for slot in input.slots {
        let has_weight = slot.weight > 0.0;
        let mut filled = 0usize;
        for &eps in slot.eigenvalues {
            let occupied = selected[flat_index];
            if has_weight && occupied {
                filled += 1;
            }
            let f_level = if occupied { input.spin_degeneracy } else { 0.0 };
            let f_weighted = slot.weight * f_level;
            f.push(f_level);
            weighted.push(f_weighted);
            electron_count.add(f_weighted);
            band_sum.add(f_weighted * eps);
            if has_weight {
                if occupied {
                    highest_occupied = highest_occupied.max(eps);
                } else {
                    lowest_unoccupied = lowest_unoccupied.min(eps);
                }
            }
            flat_index += 1;
        }
        if has_weight {
            if let Some(&(_, reference_k, reference_filled)) = filled_per_spin
                .iter()
                .find(|&&(spin, _, _)| spin == slot.spin)
            {
                if reference_filled != filled {
                    warnings.push(Warning::FixedFilledBandsDiffer {
                        spin: slot.spin,
                        k: slot.k,
                        filled,
                        reference_k,
                        reference_filled,
                    });
                }
            } else {
                filled_per_spin.push((slot.spin, slot.k, filled));
            }
        }
    }

    let electron_count = electron_count.total();
    let band_sum = band_sum.total();
    if (electron_count - input.electron_count).abs() > N_TOLERANCE {
        return Err(OccupationsError::FixedOccupationsIncompatible {
            electron_count: input.electron_count,
        });
    }
    if !highest_occupied.is_finite() {
        return Err(OccupationsError::InvalidElectronCount {
            electron_count: input.electron_count,
        });
    }

    let gap = if lowest_unoccupied.is_finite() && lowest_unoccupied > highest_occupied {
        Some((highest_occupied, lowest_unoccupied))
    } else {
        None
    };

    Ok(Occupations {
        chemical_potential: highest_occupied,
        f: LevelOccupations(f),
        weighted: WeightedOccupations(weighted),
        electron_count,
        band_sum,
        entropy_term: 0.0,
        free_energy: band_sum,
        gap,
        warnings,
    })
}

#[derive(Clone, Copy)]
struct CompensatedSum {
    sum: f64,
    compensation: f64,
}

impl CompensatedSum {
    fn new() -> Self {
        Self {
            sum: 0.0,
            compensation: 0.0,
        }
    }

    fn add(&mut self, value: f64) {
        let t = self.sum + value;
        if self.sum.abs() >= value.abs() {
            self.compensation += (self.sum - t) + value;
        } else {
            self.compensation += (value - t) + self.sum;
        }
        self.sum = t;
    }

    fn total(&self) -> f64 {
        self.sum + self.compensation
    }
}

fn log_add_exp(a: f64, b: f64) -> f64 {
    if a == f64::NEG_INFINITY {
        return b;
    }
    if b == f64::NEG_INFINITY {
        return a;
    }
    if a >= b {
        a + (b - a).exp().ln_1p()
    } else {
        b + (a - b).exp().ln_1p()
    }
}

/// `log(exp(a) - exp(b))` for `a > b`, or `None` if `a == b`.
fn log_sub_exp(a: f64, b: f64) -> Option<f64> {
    if a < b {
        return log_sub_exp(b, a);
    }
    if a == b {
        return None;
    }
    let d = b - a;
    if d < -745.0 {
        return Some(a);
    }
    let m = d.exp_m1();
    if m == 0.0 || m == -1.0 {
        return None;
    }
    Some(a + (-m).ln())
}

fn signed_log_sub(log_a: f64, log_b: f64) -> Option<(i8, f64)> {
    if log_a == log_b {
        return None;
    }
    if log_a > log_b {
        log_sub_exp(log_a, log_b).map(|log_mag| (1, log_mag))
    } else {
        log_sub_exp(log_b, log_a).map(|log_mag| (-1, log_mag))
    }
}

/// Logarithm of `|f0(a)|` for the Methfessel-Paxton tail at `a >= 2`,
/// evaluated directly from the `erfc` continued fraction without forming
/// `exp(-a^2)` so it never underflows or loses subnormal digits.
fn mp_log_tail_large(a: f64) -> f64 {
    if a > 1e150 {
        return f64::NEG_INFINITY;
    }
    let factor = a - 1.0 / erfc_cf_factor(a);
    -a * a - (2.0 * SQRT_PI).ln() + factor.ln()
}

/// Signed logarithm of one level's contribution to `N - capacity_below`:
/// `-w (1 - f)` for a level below `mu` (`x < 0`) and `+w f` for a level
/// above `mu`. The weight is added by the caller.
fn tail_log_magnitude(smearing: Smearing, x: f64) -> Option<(i8, f64)> {
    let a = x.abs();
    match smearing {
        Smearing::Fixed => None,
        Smearing::Gaussian => {
            let sign = if x < 0.0 { -1 } else { 1 };
            let log_mag = 0.5_f64.ln() + log_erfc_nonneg(a);
            Some((sign, log_mag))
        }
        Smearing::FermiDirac => {
            let sign = if x < 0.0 { -1 } else { 1 };
            let log_mag = -(a + (-a).exp().ln_1p());
            Some((sign, log_mag))
        }
        Smearing::MethfesselPaxton => {
            let (tail_sign, log_mag) = if a >= 2.0 {
                (-1, mp_log_tail_large(a))
            } else {
                let x2 = a * a;
                let tail = 0.5 * erfc(a) - a * (-x2).exp() / (2.0 * SQRT_PI);
                if tail == 0.0 {
                    return None;
                }
                (if tail > 0.0 { 1 } else { -1 }, tail.abs().ln())
            };
            let sign = if x < 0.0 { -tail_sign } else { tail_sign };
            Some((sign, log_mag))
        }
        Smearing::MarzariVanderbilt => {
            if x >= 0.0 {
                let u = x + INV_SQRT_2;
                let log_first = 0.5_f64.ln() + log_erfc_nonneg(u);
                let log_second = if u > 1e150 {
                    f64::NEG_INFINITY
                } else {
                    -u * u - SQRT_2PI.ln()
                };
                Some((1, log_add_exp(log_first, log_second)))
            } else {
                let a = -x;
                let y = a - INV_SQRT_2;
                let log_first = 0.5_f64.ln() + log_erfc_real(y);
                let log_second = if y.abs() > 1e150 {
                    f64::NEG_INFINITY
                } else {
                    -y * y - SQRT_2PI.ln()
                };
                let (comp_sign, log_mag) = signed_log_sub(log_first, log_second)?;
                Some((-comp_sign, log_mag))
            }
        }
    }
}

/// Signed logarithm of one level's contribution to `dN/du`, i.e. `-f0'(x)`.
/// The weight is added by the caller.
fn derivative_log_magnitude(smearing: Smearing, x: f64) -> Option<(i8, f64)> {
    match smearing {
        Smearing::Fixed => None,
        Smearing::Gaussian => {
            if x.abs() > 1e150 {
                None
            } else {
                Some((1, -x * x - SQRT_PI.ln()))
            }
        }
        Smearing::FermiDirac => {
            let a = x.abs();
            Some((1, -a - 2.0 * (-a).exp().ln_1p()))
        }
        Smearing::MethfesselPaxton => {
            if x.abs() > 1e150 {
                return None;
            }
            let x2 = x * x;
            let factor = 1.5 - x2;
            if factor == 0.0 {
                return None;
            }
            let sign = if factor > 0.0 { 1 } else { -1 };
            Some((sign, -x2 + factor.abs().ln() - SQRT_PI.ln()))
        }
        Smearing::MarzariVanderbilt => {
            let y = marzari_vanderbilt_y(x);
            if y.abs() > 1e150 {
                return None;
            }
            let factor = 1.0 - std::f64::consts::SQRT_2 * y;
            if factor == 0.0 {
                return None;
            }
            let sign = if factor > 0.0 { 1 } else { -1 };
            Some((sign, -y * y + factor.abs().ln() - SQRT_PI.ln()))
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Sign {
    Negative,
    Zero,
    Positive,
}

impl Sign {
    fn from_value(value: f64) -> Self {
        if value > 0.0 {
            Self::Positive
        } else if value < 0.0 {
            Self::Negative
        } else {
            Self::Zero
        }
    }
}

#[derive(Clone, Copy)]
struct Residual {
    /// Compensated residual with a baseline within rounding set to zero.
    value: f64,
    /// Robust sign; uses the log-domain comparison when `value` underflows or
    /// cancels.
    sign: Sign,
}

struct Spectrum<'a> {
    slots: &'a [KsBands<'a>],
    spin_degeneracy: f64,
    width: f64,
    inv_width: f64,
    target: f64,
    origin_energy: f64,
}

impl<'a> Spectrum<'a> {
    fn new(slots: &'a [KsBands<'a>], spin_degeneracy: f64, width: f64, target: f64) -> Self {
        let inv_width = 1.0 / width;
        let mut fallback_origin = f64::INFINITY;
        let mut levels: Vec<(f64, f64)> = Vec::new();
        for slot in slots {
            if slot.weight == 0.0 {
                continue;
            }
            let level_weight = slot.weight * spin_degeneracy;
            for &eps in slot.eigenvalues {
                fallback_origin = fallback_origin.min(eps);
                levels.push((eps, level_weight));
            }
        }
        // Use the level where the cumulative weight reaches the target as the
        // origin. That level is near the chemical potential, so reduced
        // energies near mu keep their digits even when far semicore states
        // dominate the mean energy.
        levels.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut cumulative = CompensatedSum::new();
        let mut origin_energy = fallback_origin;
        for &(eps, level_weight) in &levels {
            cumulative.add(level_weight);
            if cumulative.total() >= target {
                origin_energy = eps;
                break;
            }
        }
        if !origin_energy.is_finite() {
            origin_energy = 0.0;
        }
        Self {
            slots,
            spin_degeneracy,
            width,
            inv_width,
            target,
            origin_energy,
        }
    }

    fn reduced_energy(&self, eps: f64) -> f64 {
        (eps - self.origin_energy) * self.inv_width
    }

    fn root_to_mu(&self, u: f64) -> f64 {
        self.origin_energy + u * self.width
    }

    fn residual(&self, smearing: Smearing, u: f64) -> Residual {
        let mut capacity_below = CompensatedSum::new();
        let mut terms = CompensatedSum::new();
        let mut max_abs = 0.0;
        let mut max_tail = 0.0;
        for slot in self.slots {
            let weight = slot.weight * self.spin_degeneracy;
            if weight == 0.0 {
                continue;
            }
            for &eps in slot.eigenvalues {
                let x = self.reduced_energy(eps) - u;
                let (tail, term) = if x < 0.0 {
                    capacity_below.add(weight);
                    let tail = occupation_complement(smearing, x);
                    (tail, -weight * tail)
                } else {
                    let tail = smearing.occupation(x);
                    (tail, weight * tail)
                };
                terms.add(term);
                let abs = term.abs();
                if abs > max_abs {
                    max_abs = abs;
                }
                let tail_abs = tail.abs();
                if tail_abs > max_tail {
                    max_tail = tail_abs;
                }
            }
        }
        let capacity_below = capacity_below.total();
        let baseline = capacity_below - self.target;
        let baseline_tolerance =
            ROUNDING_FACTOR * f64::EPSILON * (capacity_below.abs() + self.target.abs());
        let baseline_zeroed = baseline.abs() <= baseline_tolerance;
        let baseline_used = if baseline_zeroed { 0.0 } else { baseline };
        let value = baseline_used + terms.total();
        let sign = if baseline_zeroed
            && (max_abs <= NORMAL_SUM_MIN_MAGNITUDE
                || max_tail <= NORMAL_SUM_MIN_MAGNITUDE
                || value.abs() <= NORMAL_SUM_REL_TOL * max_abs)
        {
            self.log_residual_sign(smearing, u)
        } else {
            Sign::from_value(value)
        };
        Residual { value, sign }
    }

    fn log_residual_sign(&self, smearing: Smearing, u: f64) -> Sign {
        let mut log_positive = f64::NEG_INFINITY;
        let mut log_negative = f64::NEG_INFINITY;
        for slot in self.slots {
            let weight = slot.weight * self.spin_degeneracy;
            if weight == 0.0 {
                continue;
            }
            let log_weight = weight.ln();
            for &eps in slot.eigenvalues {
                let x = self.reduced_energy(eps) - u;
                let Some((sign, log_mag)) = tail_log_magnitude(smearing, x) else {
                    continue;
                };
                let term_log = log_weight + log_mag;
                if sign > 0 {
                    log_positive = log_add_exp(log_positive, term_log);
                } else {
                    log_negative = log_add_exp(log_negative, term_log);
                }
            }
        }
        if log_positive > log_negative {
            Sign::Positive
        } else if log_negative > log_positive {
            Sign::Negative
        } else {
            Sign::Zero
        }
    }

    fn residual_sign(&self, smearing: Smearing, u: f64) -> Sign {
        self.residual(smearing, u).sign
    }

    fn derivative_u(&self, smearing: Smearing, u: f64) -> f64 {
        let mut sum = CompensatedSum::new();
        for slot in self.slots {
            let weight = slot.weight * self.spin_degeneracy;
            if weight == 0.0 {
                continue;
            }
            for &eps in slot.eigenvalues {
                let x = self.reduced_energy(eps) - u;
                sum.add(-weight * smearing.occupation_derivative(x));
            }
        }
        sum.total()
    }

    fn derivative_sign(&self, smearing: Smearing, u: f64) -> Sign {
        let mut sum = CompensatedSum::new();
        let mut max_abs = 0.0;
        let mut max_deriv = 0.0;
        for slot in self.slots {
            let weight = slot.weight * self.spin_degeneracy;
            if weight == 0.0 {
                continue;
            }
            for &eps in slot.eigenvalues {
                let x = self.reduced_energy(eps) - u;
                let deriv = -smearing.occupation_derivative(x);
                let term = weight * deriv;
                sum.add(term);
                let abs = term.abs();
                if abs > max_abs {
                    max_abs = abs;
                }
                let deriv_abs = deriv.abs();
                if deriv_abs > max_deriv {
                    max_deriv = deriv_abs;
                }
            }
        }
        let value = sum.total();
        if max_abs <= NORMAL_SUM_MIN_MAGNITUDE
            || max_deriv <= NORMAL_SUM_MIN_MAGNITUDE
            || value.abs() <= NORMAL_SUM_REL_TOL * max_abs
        {
            self.log_derivative_sign(smearing, u)
        } else {
            Sign::from_value(value)
        }
    }

    fn log_derivative_sign(&self, smearing: Smearing, u: f64) -> Sign {
        let mut log_positive = f64::NEG_INFINITY;
        let mut log_negative = f64::NEG_INFINITY;
        for slot in self.slots {
            let weight = slot.weight * self.spin_degeneracy;
            if weight == 0.0 {
                continue;
            }
            let log_weight = weight.ln();
            for &eps in slot.eigenvalues {
                let x = self.reduced_energy(eps) - u;
                let Some((sign, log_mag)) = derivative_log_magnitude(smearing, x) else {
                    continue;
                };
                let term_log = log_weight + log_mag;
                if sign > 0 {
                    log_positive = log_add_exp(log_positive, term_log);
                } else {
                    log_negative = log_add_exp(log_negative, term_log);
                }
            }
        }
        if log_positive > log_negative {
            Sign::Positive
        } else if log_negative > log_positive {
            Sign::Negative
        } else {
            Sign::Zero
        }
    }

    fn reduced_range(&self) -> (f64, f64) {
        let mut min_e = f64::INFINITY;
        let mut max_e = f64::NEG_INFINITY;
        for slot in self.slots {
            if slot.weight == 0.0 {
                continue;
            }
            if let Some(&first) = slot.eigenvalues.first() {
                min_e = min_e.min(self.reduced_energy(first));
            }
            if let Some(&last) = slot.eigenvalues.last() {
                max_e = max_e.max(self.reduced_energy(last));
            }
        }
        if !min_e.is_finite() || !max_e.is_finite() {
            (0.0, 0.0)
        } else {
            (min_e, max_e)
        }
    }
}

fn find_monotonic_root(
    spectrum: &Spectrum<'_>,
    smearing: Smearing,
    bracket: Option<(f64, f64)>,
) -> Result<f64, OccupationsError> {
    let (min_e, max_e) = spectrum.reduced_range();
    let (mut lo, mut hi) = match bracket {
        Some((a, b)) if a.is_finite() && b.is_finite() && a < b => (a, b),
        _ => (min_e - 1.0, max_e + 1.0),
    };
    if !lo.is_finite() || !hi.is_finite() {
        return Err(OccupationsError::NoChemicalPotential {
            electron_count: spectrum.target,
        });
    }
    let mut slo = spectrum.residual_sign(smearing, lo);
    let mut shi = spectrum.residual_sign(smearing, hi);
    let mut span = (hi - lo).abs().max(1.0);
    let mut ok = false;
    for _ in 0..100 {
        if slo != Sign::Positive && shi != Sign::Negative {
            ok = true;
            break;
        }
        if slo == Sign::Positive {
            lo -= span;
            slo = spectrum.residual_sign(smearing, lo);
        }
        if shi == Sign::Negative {
            hi += span;
            shi = spectrum.residual_sign(smearing, hi);
        }
        span *= 2.0;
        if !lo.is_finite() || !hi.is_finite() {
            break;
        }
    }
    if !ok {
        return Err(OccupationsError::NoChemicalPotential {
            electron_count: spectrum.target,
        });
    }
    Ok(bisect_residual(spectrum, smearing, lo, hi, slo, shi))
}

fn bisect_residual(
    spectrum: &Spectrum<'_>,
    smearing: Smearing,
    mut lo: f64,
    mut hi: f64,
    mut slo: Sign,
    shi: Sign,
) -> f64 {
    if slo == Sign::Zero {
        return lo;
    }
    if shi == Sign::Zero {
        return hi;
    }
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if mid == lo || mid == hi {
            // The bracket has collapsed to adjacent floats; this is the best
            // representable root. The caller checks the final electron number
            // against the tolerance and reports `NotConverged` if it misses.
            return mid;
        }
        let sm = spectrum.residual_sign(smearing, mid);
        if sm == Sign::Zero {
            return mid;
        }
        if sm == slo {
            lo = mid;
            slo = sm;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

fn find_nonmonotonic_root(
    spectrum: &Spectrum<'_>,
    smearing: Smearing,
    total_weight: f64,
) -> Result<(f64, Vec<Warning>), OccupationsError> {
    let u_gaussian = find_monotonic_root(spectrum, Smearing::Gaussian, None)?;
    let mut radius = 12.0;
    let mut roots = Vec::new();
    for _ in 0..16 {
        let a = u_gaussian - radius;
        let b = u_gaussian + radius;
        roots = collect_roots(spectrum, smearing, a, b);
        if !roots.is_empty() {
            break;
        }
        radius *= 2.0;
    }
    if roots.is_empty() {
        return Err(OccupationsError::NoChemicalPotential {
            electron_count: spectrum.target,
        });
    }

    let mut ranked: Vec<(f64, f64)> = roots
        .into_iter()
        .map(|root| ((root - u_gaussian).abs(), root))
        .collect();
    ranked.sort_by(|a, b| a.0.total_cmp(&b.0));

    let (best_distance, best_root) = ranked[0];
    let mut warnings = Vec::new();
    if let Some(&(second_distance, second_root)) = ranked.get(1) {
        let tie_tol = ROOT_TIE_ERROR * (1.0 + best_distance);
        if (second_distance - best_distance).abs() <= tie_tol {
            return Err(OccupationsError::AmbiguousChemicalPotential {
                first: spectrum.root_to_mu(best_root),
                second: spectrum.root_to_mu(second_root),
            });
        }
        let near_tol = ROOT_TIE_WARNING * (1.0 + best_distance);
        if second_distance - best_distance <= near_tol {
            warnings.push(Warning::NearlyEquidistantRoot {
                selected: spectrum.root_to_mu(best_root),
                other: spectrum.root_to_mu(second_root),
            });
        }
    }

    let slope = spectrum.derivative_u(smearing, best_root);
    if slope <= SMALL_SLOPE_RATIO * total_weight {
        warnings.push(Warning::SmallOrNegativeSlope { slope });
    }

    Ok((best_root, warnings))
}

/// Collect the roots of `N(u) = target` in `[a, b]`.
///
/// The derivative extrema that split the nonmonotonic branches are located on
/// a uniform grid with step `0.05` in `u = mu / width`; a sign change of the
/// derivative between grid points is refined by bisection. Very narrow
/// extrema (less than the grid step) can therefore be missed; this is the
/// documented limitation of the nonmonotonic root selection.
fn collect_roots(spectrum: &Spectrum<'_>, smearing: Smearing, a: f64, b: f64) -> Vec<f64> {
    const GRID_STEP: f64 = 0.05;
    let steps = (((b - a) / GRID_STEP).ceil() as usize).max(1);
    let mut extrema = Vec::new();

    let first_u = a;
    let first_s = spectrum.derivative_sign(smearing, first_u);
    let mut last_nonzero = if first_s != Sign::Zero {
        Some((first_u, first_s))
    } else {
        None
    };
    for i in 1..=steps {
        let u = if i == steps {
            b
        } else {
            a + (b - a) * (i as f64) / (steps as f64)
        };
        let s = spectrum.derivative_sign(smearing, u);
        if s == Sign::Zero {
            continue;
        }
        if let Some((previous_u, previous_s)) = last_nonzero
            && previous_s != s
        {
            extrema.push(bisect_derivative(
                spectrum, smearing, previous_u, u, previous_s, s,
            ));
        }
        last_nonzero = Some((u, s));
    }

    if last_nonzero.is_none()
        && a < b
        && spectrum.residual_sign(smearing, a) == spectrum.residual_sign(smearing, b)
    {
        // The derivative vanished over the whole interval (for example if the
        // exponent itself overflowed `f64` in an astronomically wide gap).
        // Its midpoint is a stationary point to within the rounding of the
        // search; accept it if N agrees with the target within the
        // electron-number tolerance. When the residual changes sign across the
        // interval, the sign-change search already finds the root.
        extrema.push(0.5 * (a + b));
    }

    extrema.sort_by(f64::total_cmp);
    let mut breakpoints = Vec::with_capacity(extrema.len() + 2);
    breakpoints.push(a);
    for &e in &extrema {
        if e > a && e < b {
            let close = breakpoints
                .last()
                .is_some_and(|&last| (e - last).abs() <= 64.0 * f64::EPSILON * (1.0 + e.abs()));
            if !close {
                breakpoints.push(e);
            }
        }
    }
    breakpoints.push(b);

    let residuals: Vec<Residual> = breakpoints
        .iter()
        .map(|&u| spectrum.residual(smearing, u))
        .collect();

    let mut roots = Vec::new();
    for (index, &u) in breakpoints.iter().enumerate() {
        if residuals[index].sign == Sign::Zero {
            roots.push(u);
        }
    }
    for i in 0..breakpoints.len().saturating_sub(1) {
        let s0 = residuals[i].sign;
        let s1 = residuals[i + 1].sign;
        if s0 != Sign::Zero && s1 != Sign::Zero && s0 != s1 {
            roots.push(bisect_residual(
                spectrum,
                smearing,
                breakpoints[i],
                breakpoints[i + 1],
                s0,
                s1,
            ));
        }
    }
    // A tangent root (two roots merging without a sign change, or the
    // minimum of a positive residual in a wide gap) sits at an extremum
    // whose electron number agrees with the target within the absolute
    // electron-number tolerance. This also accepts an extremum whose terms
    // underflowed to zero.
    for index in 1..breakpoints.len().saturating_sub(1) {
        let residual = residuals[index];
        if residual.sign != Sign::Zero && residual.value.abs() <= N_TOLERANCE {
            roots.push(breakpoints[index]);
        }
    }

    roots.sort_by(f64::total_cmp);
    let mut unique = Vec::with_capacity(roots.len());
    for root in roots {
        let close = unique.last().is_some_and(|&last: &f64| {
            (root - last).abs() <= 64.0 * f64::EPSILON * (1.0 + root.abs())
        });
        if !close {
            unique.push(root);
        }
    }
    unique
}

fn bisect_derivative(
    spectrum: &Spectrum<'_>,
    smearing: Smearing,
    mut lo: f64,
    mut hi: f64,
    mut slo: Sign,
    shi: Sign,
) -> f64 {
    if slo == Sign::Zero {
        return lo;
    }
    if shi == Sign::Zero {
        return hi;
    }
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if mid == lo || mid == hi {
            return mid;
        }
        let sm = spectrum.derivative_sign(smearing, mid);
        if sm == Sign::Zero {
            return mid;
        }
        if sm == slo {
            lo = mid;
            slo = sm;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

#[cfg(test)]
mod tests;
