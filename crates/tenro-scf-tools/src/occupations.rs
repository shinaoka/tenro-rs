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

use std::fmt;

/// Smearing scheme.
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

/// Dimensionless slope below which the selected root is reported as flat.
/// The slope is `dN/du` with `u = mu/width`; the comparison is relative to
/// the nominal capacity of the bands.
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

fn erfc_continued_fraction(x: f64) -> f64 {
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
    (-x * x).exp() / (SQRT_PI * f)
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
pub fn occupations(input: &OccupationsInput<'_>) -> Result<Occupations, OccupationsError> {
    validate(input)?;

    let total_weight = input
        .slots
        .iter()
        .map(|slot| slot.weight * input.spin_degeneracy)
        .sum::<f64>();
    if total_weight <= 0.0 {
        return Err(OccupationsError::InvalidWeight {
            index: 0,
            weight: 0.0,
        });
    }

    if input.smearing == Smearing::Fixed {
        return fixed_occupations(input);
    }

    let capacity = input
        .slots
        .iter()
        .map(|slot| slot.weight * input.spin_degeneracy * slot.eigenvalues.len() as f64)
        .sum::<f64>();
    if input.electron_count >= capacity {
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
            if slope <= SMALL_SLOPE_RATIO * capacity {
                warnings.push(Warning::SmallOrNegativeSlope { slope });
            }
            u
        }
        Smearing::MethfesselPaxton | Smearing::MarzariVanderbilt => {
            let (u, selection_warnings) =
                find_nonmonotonic_root(&spectrum, input.smearing, capacity)?;
            warnings.extend(selection_warnings);
            u
        }
        Smearing::Fixed => unreachable!(),
    };

    let mu = spectrum.root_to_mu(u);
    let mut f = Vec::with_capacity(total_levels(input.slots));
    let mut weighted = Vec::with_capacity(total_levels(input.slots));
    let mut electron_count = 0.0;
    let mut band_sum = 0.0;
    let mut entropy_term = 0.0;

    for slot in input.slots {
        for &eps in slot.eigenvalues {
            let x = spectrum.reduced_energy(eps) - u;
            let f0 = input.smearing.occupation(x);
            let f_level = input.spin_degeneracy * f0;
            let f_weighted = slot.weight * f_level;
            f.push(f_level);
            weighted.push(f_weighted);
            electron_count += f_weighted;
            band_sum += f_weighted * eps;
            entropy_term +=
                slot.weight * input.spin_degeneracy * input.width * input.smearing.entropy(x);
        }
    }

    let free_energy = band_sum + entropy_term;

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
    let mut electron_count = 0.0;
    let mut band_sum = 0.0;
    let mut highest_occupied = f64::NEG_INFINITY;
    let mut lowest_unoccupied = f64::INFINITY;
    let mut flat_index = 0;

    for slot in input.slots {
        let has_weight = slot.weight > 0.0;
        for &eps in slot.eigenvalues {
            let occupied = selected[flat_index];
            let f_level = if occupied { input.spin_degeneracy } else { 0.0 };
            let f_weighted = slot.weight * f_level;
            f.push(f_level);
            weighted.push(f_weighted);
            electron_count += f_weighted;
            band_sum += f_weighted * eps;
            if has_weight {
                if occupied {
                    highest_occupied = highest_occupied.max(eps);
                } else {
                    lowest_unoccupied = lowest_unoccupied.min(eps);
                }
            }
            flat_index += 1;
        }
    }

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
        warnings: Vec::new(),
    })
}

struct Spectrum<'a> {
    slots: &'a [KsBands<'a>],
    spin_degeneracy: f64,
    width: f64,
    inv_width: f64,
    target: f64,
    origin: f64,
}

impl<'a> Spectrum<'a> {
    fn new(slots: &'a [KsBands<'a>], spin_degeneracy: f64, width: f64, target: f64) -> Self {
        let inv_width = 1.0 / width;
        let mut origin = f64::INFINITY;
        for slot in slots {
            if slot.weight == 0.0 {
                continue;
            }
            if let Some(&first) = slot.eigenvalues.first() {
                origin = origin.min(first * inv_width);
            }
        }
        if !origin.is_finite() {
            origin = 0.0;
        }
        Self {
            slots,
            spin_degeneracy,
            width,
            inv_width,
            target,
            origin,
        }
    }

    fn reduced_energy(&self, eps: f64) -> f64 {
        eps * self.inv_width - self.origin
    }

    fn root_to_mu(&self, u: f64) -> f64 {
        (self.origin + u) * self.width
    }

    fn residual_u(&self, smearing: Smearing, u: f64) -> f64 {
        let mut sum = 0.0;
        let mut capacity_below = 0.0;
        for slot in self.slots {
            let weight = slot.weight * self.spin_degeneracy;
            if weight == 0.0 {
                continue;
            }
            for &eps in slot.eigenvalues {
                let x = self.reduced_energy(eps) - u;
                if x < 0.0 {
                    capacity_below += weight;
                    sum -= weight * occupation_complement(smearing, x);
                } else {
                    sum += weight * smearing.occupation(x);
                }
            }
        }
        (capacity_below - self.target) + sum
    }

    fn derivative_u(&self, smearing: Smearing, u: f64) -> f64 {
        let mut sum = 0.0;
        for slot in self.slots {
            let weight = slot.weight * self.spin_degeneracy;
            if weight == 0.0 {
                continue;
            }
            for &eps in slot.eigenvalues {
                let x = self.reduced_energy(eps) - u;
                sum -= weight * smearing.occupation_derivative(x);
            }
        }
        sum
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
    let mut flo = spectrum.residual_u(smearing, lo);
    let mut fhi = spectrum.residual_u(smearing, hi);
    let mut span = (hi - lo).abs().max(1.0);
    let mut ok = false;
    for _ in 0..100 {
        if flo <= 0.0 && fhi >= 0.0 {
            ok = true;
            break;
        }
        if flo > 0.0 {
            lo -= span;
            flo = spectrum.residual_u(smearing, lo);
        }
        if fhi < 0.0 {
            hi += span;
            fhi = spectrum.residual_u(smearing, hi);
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
    bisect_residual(spectrum, smearing, lo, hi, flo, fhi)
}

fn bisect_residual(
    spectrum: &Spectrum<'_>,
    smearing: Smearing,
    mut lo: f64,
    mut hi: f64,
    mut flo: f64,
    fhi: f64,
) -> Result<f64, OccupationsError> {
    if flo == 0.0 {
        return Ok(lo);
    }
    if fhi == 0.0 {
        return Ok(hi);
    }
    let mut mid = 0.5 * (lo + hi);
    for _ in 0..200 {
        mid = 0.5 * (lo + hi);
        if mid == lo || mid == hi {
            break;
        }
        let fm = spectrum.residual_u(smearing, mid);
        if fm == 0.0 {
            return Ok(mid);
        }
        if (flo < 0.0) == (fm < 0.0) {
            lo = mid;
            flo = fm;
        } else {
            hi = mid;
        }
    }
    if spectrum.residual_u(smearing, mid).abs() <= N_TOLERANCE {
        Ok(mid)
    } else {
        Err(OccupationsError::NotConverged {
            electron_count: spectrum.target,
        })
    }
}

fn find_nonmonotonic_root(
    spectrum: &Spectrum<'_>,
    smearing: Smearing,
    capacity: f64,
) -> Result<(f64, Vec<Warning>), OccupationsError> {
    let u_gaussian = find_monotonic_root(spectrum, Smearing::Gaussian, None)?;
    let mut radius = 12.0;
    let mut roots = Vec::new();
    for _ in 0..3 {
        roots = collect_roots(spectrum, smearing, u_gaussian - radius, u_gaussian + radius);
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
    if slope <= SMALL_SLOPE_RATIO * capacity {
        warnings.push(Warning::SmallOrNegativeSlope { slope });
    }

    Ok((best_root, warnings))
}

fn collect_roots(spectrum: &Spectrum<'_>, smearing: Smearing, a: f64, b: f64) -> Vec<f64> {
    const GRID_STEP: f64 = 0.05;
    let steps = (((b - a) / GRID_STEP).ceil() as usize).max(1);
    let mut extrema = Vec::new();

    let mut prev_u = a;
    let mut prev_d = spectrum.derivative_u(smearing, prev_u);
    for i in 1..=steps {
        let u = if i == steps {
            b
        } else {
            a + (b - a) * (i as f64) / (steps as f64)
        };
        let d = spectrum.derivative_u(smearing, u);
        if prev_d == 0.0 {
            extrema.push(prev_u);
        } else if (prev_d < 0.0) != (d < 0.0) && d != 0.0 {
            extrema.push(bisect_derivative(spectrum, smearing, prev_u, u, prev_d, d));
        } else if d == 0.0 {
            extrema.push(u);
        }
        prev_u = u;
        prev_d = d;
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

    let values: Vec<f64> = breakpoints
        .iter()
        .map(|&u| spectrum.residual_u(smearing, u))
        .collect();

    let mut roots = Vec::new();
    for (index, &u) in breakpoints.iter().enumerate() {
        if values[index].abs() <= N_TOLERANCE {
            roots.push(u);
        }
    }
    for i in 0..breakpoints.len().saturating_sub(1) {
        let u0 = breakpoints[i];
        let u1 = breakpoints[i + 1];
        let f0 = values[i];
        let f1 = values[i + 1];
        if f0 != 0.0
            && f1 != 0.0
            && (f0 < 0.0) != (f1 < 0.0)
            && let Ok(root) = bisect_residual(spectrum, smearing, u0, u1, f0, f1)
        {
            roots.push(root);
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
    mut dlo: f64,
    dhi: f64,
) -> f64 {
    if dlo == 0.0 {
        return lo;
    }
    if dhi == 0.0 {
        return hi;
    }
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if mid == lo || mid == hi {
            return mid;
        }
        let dm = spectrum.derivative_u(smearing, mid);
        if dm == 0.0 {
            return mid;
        }
        if (dlo < 0.0) == (dm < 0.0) {
            lo = mid;
            dlo = dm;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gaussian_root_independent_of_bracket() {
        let eigenvalues = [0.0, 40.0];
        let slots = [KsBands {
            k: 0,
            spin: 0,
            weight: 1.0,
            eigenvalues: &eigenvalues,
        }];
        let spectrum = Spectrum::new(&slots, 1.0, 1.0, 1.0);
        let from_none = find_monotonic_root(&spectrum, Smearing::Gaussian, None).unwrap();
        let from_left =
            find_monotonic_root(&spectrum, Smearing::Gaussian, Some((-100.0, 0.0))).unwrap();
        let from_right =
            find_monotonic_root(&spectrum, Smearing::Gaussian, Some((0.0, 100.0))).unwrap();
        for root in [from_none, from_left, from_right] {
            assert!((root - 20.0).abs() <= 1e-9, "root {root}");
        }
    }

    #[test]
    fn gaussian_root_independent_of_energy_origin() {
        let eigenvalues = [0.0, 40.0];
        let shifted = [1.0e6, 1.0e6 + 40.0];
        let slots = [KsBands {
            k: 0,
            spin: 0,
            weight: 1.0,
            eigenvalues: &eigenvalues,
        }];
        let shifted_slots = [KsBands {
            k: 0,
            spin: 0,
            weight: 1.0,
            eigenvalues: &shifted,
        }];
        let base = Spectrum::new(&slots, 1.0, 1.0, 1.0);
        let shifted = Spectrum::new(&shifted_slots, 1.0, 1.0, 1.0);
        let root = find_monotonic_root(&base, Smearing::Gaussian, None).unwrap();
        let shifted_root = find_monotonic_root(&shifted, Smearing::Gaussian, None).unwrap();
        assert!((base.root_to_mu(root) - 20.0).abs() <= 1e-9);
        assert!((shifted.root_to_mu(shifted_root) - (1.0e6 + 20.0)).abs() <= 1e-6);
    }

    #[test]
    fn erfc_accuracy() {
        let cases = [
            (-2.0, 1.995_322_265_018_952_8),
            (-1.0, 1.842_700_792_949_715),
            (-0.5, 1.520_499_877_813_046_5),
            (0.0, 1.0),
            (0.5, 0.479_500_122_186_953_5),
            (1.0, 0.157_299_207_050_285_13),
            (1.5, 0.033_894_853_524_689_274),
            (2.0, 0.004_677_734_981_047_265),
            (3.0, 2.209_049_699_858_543_8e-5),
            (5.0, 1.537_459_794_428_035_1e-12),
            (10.0, 2.088_487_583_762_545e-45),
        ];
        for (x, expected) in cases {
            let actual = erfc(x);
            assert!(
                (actual - expected).abs() <= 1e-13 * expected.abs().max(1e-300),
                "erfc({x}) = {actual:e}, expected {expected:e}"
            );
        }
    }
}
