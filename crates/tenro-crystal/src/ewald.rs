//! Ewald energy, forces and stress for point charges in a neutral cell with a
//! uniform neutralizing background.
//!
//! Portions derived from SIRIUS `src/dft/energy.cpp` and `src/dft/energy.hpp`
//! (`ewald_energy`), `src/geometry/force.cpp` (`calc_forces_ewald`) and
//! `src/geometry/stress.cpp` (`calc_stress_ewald`) at commit
//! 035af6f177f761aa2eb9fdb94b30921f9c0a6b2e.
//! Copyright (c), ETH Zurich. All rights reserved.
//! SPDX-License-Identifier: BSD-3-Clause
//!
//! The `erfc` helper is not from SIRIUS. It is written from published formulas:
//! the power series for `erf` (DLMF section 7.6) and Laplace's continued
//! fraction for `erfc` (DLMF section 7.9), evaluated with the modified Lentz
//! algorithm (Lentz, Applied Optics 15, 668, 1976).

use std::f64::consts::PI;
use std::fmt;

use crate::{Cell, CellError, Matrix3, Vector3};

/// Cutoffs used by [`EwaldOptions::converged`].
///
/// The real-space cutoff is `6 / sqrt(lambda)` and the reciprocal-space cutoff
/// is `sqrt(160 * lambda)`.
const REAL_CUTOFF_FACTOR: f64 = 6.0;
const RECIPROCAL_CUTOFF_SQUARED_FACTOR: f64 = 160.0;

/// Parameters of an Ewald summation.
///
/// `lambda` is the splitting parameter in bohr^-2: the Coulomb kernel is
/// split with `erfc(sqrt(lambda) * r) / r` in real space and
/// `exp(-G^2 / (4 * lambda)) / G^2` in reciprocal space. `real_cutoff` is in
/// bohr and `reciprocal_cutoff` is in bohr^-1; lattice vectors with distance
/// (or norm) above the corresponding cutoff are omitted.
///
/// # Examples
///
/// ```
/// use tenro_crystal::EwaldOptions;
///
/// let options = EwaldOptions::converged(1.0).unwrap();
/// assert_eq!(options.lambda, 1.0);
/// assert!(options.real_cutoff > 0.0);
/// assert!(options.reciprocal_cutoff > 0.0);
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct EwaldOptions {
    /// Splitting parameter in bohr^-2.
    pub lambda: f64,
    /// Real-space cutoff in bohr.
    pub real_cutoff: f64,
    /// Reciprocal-space cutoff in bohr^-1.
    pub reciprocal_cutoff: f64,
}

impl EwaldOptions {
    /// Builds options whose truncation error is below roughly `1e-14` in
    /// double precision for a reasonable splitting parameter.
    ///
    /// # Errors
    ///
    /// Returns [`EwaldError::NonFiniteLambda`] or
    /// [`EwaldError::NonPositiveLambda`] for an invalid `lambda`, and the
    /// cutoff errors of [`EwaldError`] if the derived cutoffs are not finite
    /// and positive.
    pub fn converged(lambda: f64) -> Result<Self, EwaldError> {
        validate_lambda(lambda)?;
        let options = Self {
            lambda,
            real_cutoff: REAL_CUTOFF_FACTOR / lambda.sqrt(),
            reciprocal_cutoff: (RECIPROCAL_CUTOFF_SQUARED_FACTOR * lambda).sqrt(),
        };
        validate_cutoffs(&options)?;
        Ok(options)
    }
}

/// Errors from an Ewald summation.
#[derive(Debug, Clone, PartialEq)]
pub enum EwaldError {
    /// The number of charges does not match the number of atoms in the cell.
    ChargeCountMismatch {
        /// Number of supplied charges.
        charges: usize,
        /// Number of atoms in the cell.
        atoms: usize,
    },
    /// A charge is not finite.
    NonFiniteCharge {
        /// Index of the offending charge.
        index: usize,
    },
    /// The splitting parameter is not finite.
    NonFiniteLambda,
    /// The splitting parameter is not positive.
    NonPositiveLambda {
        /// Offending splitting parameter.
        lambda: f64,
    },
    /// The real-space cutoff is not finite.
    NonFiniteRealCutoff,
    /// The real-space cutoff is not positive.
    NonPositiveRealCutoff {
        /// Offending real-space cutoff.
        cutoff: f64,
    },
    /// The reciprocal-space cutoff is not finite.
    NonFiniteReciprocalCutoff,
    /// The reciprocal-space cutoff is not positive.
    NonPositiveReciprocalCutoff {
        /// Offending reciprocal-space cutoff.
        cutoff: f64,
    },
    /// The reciprocal-space cutoff needs lattice indices that overflow.
    ReciprocalCutoffTooLarge,
    /// Two atoms coincide at a zero lattice translation.
    CoincidentAtoms {
        /// Index of the atom being summed.
        atom: usize,
        /// Index of the coincident neighbour.
        neighbor: usize,
        /// Lattice translation of the neighbour.
        shift: [i32; 3],
    },
    /// The periodic neighbour search failed.
    Cell(CellError),
}

impl fmt::Display for EwaldError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ChargeCountMismatch { charges, atoms } => {
                write!(
                    f,
                    "received {charges} charges for a cell with {atoms} atoms"
                )
            }
            Self::NonFiniteCharge { index } => write!(f, "charge {index} is not finite"),
            Self::NonFiniteLambda => write!(f, "Ewald splitting parameter is not finite"),
            Self::NonPositiveLambda { lambda } => {
                write!(
                    f,
                    "Ewald splitting parameter must be positive, got {lambda}"
                )
            }
            Self::NonFiniteRealCutoff => write!(f, "Ewald real-space cutoff is not finite"),
            Self::NonPositiveRealCutoff { cutoff } => {
                write!(f, "Ewald real-space cutoff must be positive, got {cutoff}")
            }
            Self::NonFiniteReciprocalCutoff => {
                write!(f, "Ewald reciprocal-space cutoff is not finite")
            }
            Self::NonPositiveReciprocalCutoff { cutoff } => {
                write!(
                    f,
                    "Ewald reciprocal-space cutoff must be positive, got {cutoff}"
                )
            }
            Self::ReciprocalCutoffTooLarge => {
                write!(f, "Ewald reciprocal-space cutoff is too large")
            }
            Self::CoincidentAtoms {
                atom,
                neighbor,
                shift,
            } => write!(f, "atoms {atom} and {neighbor} coincide at shift {shift:?}"),
            Self::Cell(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for EwaldError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Cell(error) => Some(error),
            _ => None,
        }
    }
}

impl From<CellError> for EwaldError {
    fn from(error: CellError) -> Self {
        Self::Cell(error)
    }
}

/// Result of an Ewald summation.
///
/// `energy` is in Hartree, `forces` are in Hartree/bohr (one vector per atom,
/// ordered like the cell's atoms), and `stress` is the symmetric tensor
/// `(1 / volume) * dE / d(strain)` in Hartree/bohr^3 with rows indexed by the
/// first Cartesian component. Positive diagonal components mean tension.
#[derive(Debug, Clone, PartialEq)]
pub struct EwaldResult {
    /// Ion-ion plus background Ewald energy in Hartree.
    pub energy: f64,
    /// Cartesian forces on the atoms in Hartree/bohr.
    pub forces: Vec<Vector3>,
    /// Cartesian stress tensor in Hartree/bohr^3.
    pub stress: Matrix3,
}

/// Computes the Ewald energy, forces and stress of point charges.
///
/// The cell is neutralized by a uniform background of charge
/// `-sum(charges)` (the convention used with Quantum ESPRESSO when
/// `tot_charge = 0`). `charges` holds the ionic charges `Z_I` in units of the
/// elementary charge, one per atom of `cell`.
///
/// # Errors
///
/// Returns [`EwaldError::ChargeCountMismatch`] if `charges` and the cell have
/// different lengths, [`EwaldError::NonFiniteCharge`] for a non-finite charge,
/// the option errors of [`EwaldOptions`], [`EwaldError::CoincidentAtoms`] if
/// two atoms coincide, and [`EwaldError::Cell`] if the periodic neighbour
/// search fails.
///
/// # Examples
///
/// ```
/// use tenro_crystal::{Atom, Cell, EwaldOptions, ewald};
///
/// let cell = Cell::new(
///     [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
///     vec![Atom::new([0.0, 0.0, 0.0], 0).unwrap()],
/// )
/// .unwrap();
/// let result = ewald(&cell, &[1.0], &EwaldOptions::converged(1.0).unwrap()).unwrap();
/// assert!((result.energy + 1.41864873974031).abs() < 1.0e-10);
/// ```
pub fn ewald(
    cell: &Cell,
    charges: &[f64],
    options: &EwaldOptions,
) -> Result<EwaldResult, EwaldError> {
    validate_cutoffs(options)?;
    let atoms = cell.atoms();
    if charges.len() != atoms.len() {
        return Err(EwaldError::ChargeCountMismatch {
            charges: charges.len(),
            atoms: atoms.len(),
        });
    }
    for (index, &charge) in charges.iter().enumerate() {
        if !charge.is_finite() {
            return Err(EwaldError::NonFiniteCharge { index });
        }
    }

    let lambda = options.lambda;
    let sqrt_lambda = lambda.sqrt();
    let omega = cell.volume();
    let two_pi = 2.0 * PI;
    let n_atoms = atoms.len();

    let mut total_charge = 0.0;
    let mut charge_square_sum = 0.0;
    for &charge in charges {
        total_charge += charge;
        charge_square_sum += charge * charge;
    }

    let mut energy = 0.0;
    let mut forces = vec![[0.0; 3]; n_atoms];
    let mut stress = [[0.0; 3]; 3];

    let lattice = *cell.lattice();
    let two_pi_inverse = 1.0 / two_pi;
    let mut bounds = [0_i64; 3];
    for axis in 0..3 {
        let vector = lattice[axis];
        let length = dot(vector, vector).sqrt();
        let max_shift = (options.reciprocal_cutoff * length * two_pi_inverse).ceil() + 1.0;
        if !max_shift.is_finite() || max_shift > i32::MAX as f64 {
            return Err(EwaldError::ReciprocalCutoffTooLarge);
        }
        bounds[axis] = max_shift as i64;
    }

    let reciprocal_cutoff_sq = options.reciprocal_cutoff * options.reciprocal_cutoff;
    let mut phases = vec![(0.0_f64, 0.0_f64); n_atoms];
    for n0 in -bounds[0]..=bounds[0] {
        for n1 in -bounds[1]..=bounds[1] {
            for n2 in -bounds[2]..=bounds[2] {
                if n0 == 0 && n1 == 0 && n2 == 0 {
                    continue;
                }
                let g = cell.reciprocal_to_cartesian([n0 as f64, n1 as f64, n2 as f64]);
                let g2 = dot(g, g);
                if g2 > reciprocal_cutoff_sq {
                    continue;
                }

                let mut rho_re = 0.0;
                let mut rho_im = 0.0;
                for j in 0..n_atoms {
                    let frac = atoms[j].position;
                    let phase =
                        two_pi * (n0 as f64 * frac[0] + n1 as f64 * frac[1] + n2 as f64 * frac[2]);
                    let cos = phase.cos();
                    let sin = phase.sin();
                    phases[j] = (cos, sin);
                    rho_re += charges[j] * cos;
                    rho_im += charges[j] * sin;
                }

                let rho_sq = rho_re * rho_re + rho_im * rho_im;
                let g2_lambda = g2 / (4.0 * lambda);
                let kernel = (-g2_lambda).exp() / g2;
                energy += (two_pi / omega) * kernel * rho_sq;

                let force_prefactor = 2.0 * two_pi / omega;
                for i in 0..n_atoms {
                    let (cos_i, sin_i) = phases[i];
                    let sine_sum = sin_i * rho_re - cos_i * rho_im;
                    let scalar = force_prefactor * charges[i] * kernel * sine_sum;
                    for axis in 0..3 {
                        forces[i][axis] += scalar * g[axis];
                    }
                }

                let a1 = two_pi * rho_sq / (omega * omega) * kernel;
                let g_factor = a1 * 2.0 * (g2_lambda + 1.0) / g2;
                for mu in 0..3 {
                    for nu in 0..3 {
                        stress[mu][nu] += g_factor * g[mu] * g[nu];
                    }
                    stress[mu][mu] -= a1;
                }
            }
        }
    }

    let background_stress = two_pi * (total_charge / omega).powi(2) / (4.0 * lambda);
    for (axis, row) in stress.iter_mut().enumerate() {
        row[axis] += background_stress;
    }
    energy -= (two_pi / omega) * total_charge * total_charge / (4.0 * lambda);
    energy -= charge_square_sum * (lambda / PI).sqrt();

    let sqrt_lambda_over_pi = (lambda / PI).sqrt();
    for i in 0..n_atoms {
        let zi = charges[i];
        let origin = atoms[i].position;
        let neighbors = cell.neighbors(i, options.real_cutoff)?;
        for neighbor in neighbors {
            let j = neighbor.atom;
            let zj = charges[j];
            let distance = neighbor.distance;
            if distance == 0.0 {
                return Err(EwaldError::CoincidentAtoms {
                    atom: i,
                    neighbor: j,
                    shift: neighbor.shift,
                });
            }
            let frac = [
                atoms[j].position[0] - origin[0] + neighbor.shift[0] as f64,
                atoms[j].position[1] - origin[1] + neighbor.shift[1] as f64,
                atoms[j].position[2] - origin[2] + neighbor.shift[2] as f64,
            ];
            let r = cell.fractional_to_cartesian(frac);
            let erfc_term = erfc(sqrt_lambda * distance) / distance;
            let gaussian_term = 2.0 * sqrt_lambda_over_pi * (-lambda * distance * distance).exp();
            let common = erfc_term + gaussian_term;

            energy += 0.5 * zi * zj * erfc_term;
            let pair_coeff = -zi * zj * common / (distance * distance);
            for axis in 0..3 {
                forces[i][axis] += pair_coeff * r[axis];
            }
            let stress_coeff = 0.5 * pair_coeff / omega;
            for mu in 0..3 {
                for nu in 0..3 {
                    stress[mu][nu] += stress_coeff * r[mu] * r[nu];
                }
            }
        }
    }

    Ok(EwaldResult {
        energy,
        forces,
        stress,
    })
}

fn validate_lambda(lambda: f64) -> Result<(), EwaldError> {
    if !lambda.is_finite() {
        return Err(EwaldError::NonFiniteLambda);
    }
    if lambda <= 0.0 {
        return Err(EwaldError::NonPositiveLambda { lambda });
    }
    Ok(())
}

fn validate_cutoffs(options: &EwaldOptions) -> Result<(), EwaldError> {
    validate_lambda(options.lambda)?;
    if !options.real_cutoff.is_finite() {
        return Err(EwaldError::NonFiniteRealCutoff);
    }
    if options.real_cutoff <= 0.0 {
        return Err(EwaldError::NonPositiveRealCutoff {
            cutoff: options.real_cutoff,
        });
    }
    if !options.reciprocal_cutoff.is_finite() {
        return Err(EwaldError::NonFiniteReciprocalCutoff);
    }
    if options.reciprocal_cutoff <= 0.0 {
        return Err(EwaldError::NonPositiveReciprocalCutoff {
            cutoff: options.reciprocal_cutoff,
        });
    }
    Ok(())
}

fn erfc(x: f64) -> f64 {
    // The standard library's `f64::erfc` is still unstable. Below x = 1.5 the
    // power series of `erf` (DLMF 7.6) is summed and subtracted from one; near
    // the switch that subtraction loses a couple of digits. Above it Laplace's
    // continued fraction for `erfc` (DLMF 7.9), evaluated with the modified
    // Lentz algorithm, avoids the cancellation. The result is near, not exactly,
    // double precision.
    if x < 1.5 {
        let x2 = x * x;
        let mut term = x;
        let mut sum = x;
        for n in 1..=200 {
            term *= -x2 / n as f64;
            let add = term / (2 * n + 1) as f64;
            sum += add;
            if add.abs() <= 1.0e-18 * sum.abs() {
                break;
            }
        }
        return 1.0 - (2.0 / PI.sqrt()) * sum;
    }

    // erfc(x) = exp(-x^2) / sqrt(pi) / (x + (1/2)/(x + 1/(x + (3/2)/(x + ...))))
    let floor = 1.0e-300;
    let mut c = 1.0 / floor;
    let mut d = 1.0 / x;
    let mut fraction = d;
    for i in 1..=1000 {
        let numerator = 0.5 * i as f64;
        d = x + numerator * d;
        if d.abs() < floor {
            d = floor;
        }
        c = x + numerator / c;
        if c.abs() < floor {
            c = floor;
        }
        d = 1.0 / d;
        let step = d * c;
        fraction *= step;
        if (step - 1.0).abs() <= 1.0e-16 {
            break;
        }
    }
    (-x * x).exp() / PI.sqrt() * fraction
}

fn dot(a: Vector3, b: Vector3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
