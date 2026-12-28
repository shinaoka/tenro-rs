//! Rotation matrices of real spherical harmonics for proper and improper
//! orthogonal transformations.
//!
//! The matrix is obtained by exact quadrature projection onto the orthonormal
//! real-harmonic basis. For `l <= 8` the product `S_{l,mu}(R r) S_{l,nu}(r)`
//! has spherical degree at most `16`, so the 110-point Lebedev rule (degree
//! 17) integrates it exactly to rounding error. This avoids Euler-angle
//! singularities and handles improper rotations directly.
//!
//! The quadrature projection uses the real harmonics of
//! [`crate::harmonics`] and the Lebedev rule of [`crate::lebedev`].

use std::fmt;

use crate::harmonics::{HarmonicError, MAX_HARMONIC_L, real_harmonics_into};
use crate::lebedev::{LebedevError, LebedevRule};

const ROTATION_QUADRATURE_POINTS: usize = 110;
const ORTHOGONAL_TOLERANCE: f64 = 1e-10;

/// Error returned while building rotation matrices of real harmonics.
///
/// # Examples
///
/// ```
/// use tenro_atomdata::{RotationError, rotation_matrix};
///
/// let error = rotation_matrix(9, [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
///     .unwrap_err();
/// assert_eq!(error, RotationError::UnsupportedL { l: 9, max: 8 });
/// ```
#[derive(Clone, Debug, PartialEq)]
pub enum RotationError {
    /// Angular momentum is above [`MAX_HARMONIC_L`].
    UnsupportedL {
        /// Requested angular momentum.
        l: usize,
        /// Supported maximum.
        max: usize,
    },
    /// A matrix entry is not finite.
    NonFiniteMatrix {
        /// Row index.
        row: usize,
        /// Column index.
        column: usize,
    },
    /// The supplied 3x3 matrix is not orthogonal within the tolerance.
    NotOrthogonal {
        /// Largest absolute deviation of `R^T R` from the identity.
        residual: f64,
    },
    /// The determinant of the orthogonal matrix is not `+1` or `-1`.
    InvalidDeterminant {
        /// Computed determinant.
        det: f64,
    },
    /// The internal Lebedev rule could not be constructed.
    Quadrature(LebedevError),
    /// Evaluation of a real spherical harmonic failed.
    Harmonic(HarmonicError),
}

impl fmt::Display for RotationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedL { l, max } => {
                write!(f, "harmonic rotations support l <= {max}, got l = {l}")
            }
            Self::NonFiniteMatrix { row, column } => {
                write!(f, "rotation matrix entry ({row}, {column}) is not finite")
            }
            Self::NotOrthogonal { residual } => {
                write!(
                    f,
                    "rotation matrix is not orthogonal: max |R^T R - I| = {residual:e}"
                )
            }
            Self::InvalidDeterminant { det } => {
                write!(f, "rotation matrix determinant is {det}, expected +1 or -1")
            }
            Self::Quadrature(error) => write!(f, "Lebedev quadrature failed: {error}"),
            Self::Harmonic(error) => write!(f, "harmonic evaluation failed: {error}"),
        }
    }
}

impl std::error::Error for RotationError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Quadrature(error) => Some(error),
            Self::Harmonic(error) => Some(error),
            _ => None,
        }
    }
}

impl From<LebedevError> for RotationError {
    fn from(error: LebedevError) -> Self {
        Self::Quadrature(error)
    }
}

impl From<HarmonicError> for RotationError {
    fn from(error: HarmonicError) -> Self {
        Self::Harmonic(error)
    }
}

fn validate_l(l: usize) -> Result<(), RotationError> {
    if l > MAX_HARMONIC_L {
        return Err(RotationError::UnsupportedL {
            l,
            max: MAX_HARMONIC_L,
        });
    }
    Ok(())
}

fn determinant(rotation: &[[f64; 3]; 3]) -> f64 {
    rotation[0][0] * (rotation[1][1] * rotation[2][2] - rotation[1][2] * rotation[2][1])
        - rotation[0][1] * (rotation[1][0] * rotation[2][2] - rotation[1][2] * rotation[2][0])
        + rotation[0][2] * (rotation[1][0] * rotation[2][1] - rotation[1][1] * rotation[2][0])
}

fn validate_rotation(rotation: &[[f64; 3]; 3]) -> Result<(), RotationError> {
    for (row, values) in rotation.iter().enumerate() {
        for (column, &value) in values.iter().enumerate() {
            if !value.is_finite() {
                return Err(RotationError::NonFiniteMatrix { row, column });
            }
        }
    }
    let mut residual = 0.0_f64;
    for i in 0..3 {
        for j in 0..3 {
            let dot: f64 = rotation.iter().map(|row| row[i] * row[j]).sum();
            let expected = if i == j { 1.0 } else { 0.0 };
            residual = residual.max((dot - expected).abs());
        }
    }
    if residual > ORTHOGONAL_TOLERANCE {
        return Err(RotationError::NotOrthogonal { residual });
    }
    let det = determinant(rotation);
    if (det.abs() - 1.0).abs() > ORTHOGONAL_TOLERANCE {
        return Err(RotationError::InvalidDeterminant { det });
    }
    Ok(())
}

fn apply(rotation: &[[f64; 3]; 3], vector: [f64; 3]) -> [f64; 3] {
    [
        rotation[0][0] * vector[0] + rotation[0][1] * vector[1] + rotation[0][2] * vector[2],
        rotation[1][0] * vector[0] + rotation[1][1] * vector[1] + rotation[1][2] * vector[2],
        rotation[2][0] * vector[0] + rotation[2][1] * vector[1] + rotation[2][2] * vector[2],
    ]
}

fn rotation_matrix_with_rule(
    l: usize,
    rotation: &[[f64; 3]; 3],
    rule: &LebedevRule,
) -> Result<Vec<f64>, RotationError> {
    validate_l(l)?;
    validate_rotation(rotation)?;
    let n = 2 * l + 1;
    let mut matrix = vec![0.0; n * n];
    let mut base = vec![0.0; n];
    let mut moved = vec![0.0; n];
    for (&point, &weight) in rule.points().iter().zip(rule.weights()) {
        real_harmonics_into(l, point, &mut base)?;
        let rotated = apply(rotation, point);
        real_harmonics_into(l, rotated, &mut moved)?;
        for nu in 0..n {
            for mu in 0..n {
                matrix[nu * n + mu] += weight * moved[mu] * base[nu];
            }
        }
    }
    Ok(matrix)
}

/// Builds the `(2l+1) x (2l+1)` real-harmonic rotation matrix for `l`.
///
/// `rotation` is a 3x3 orthogonal matrix with determinant `+1` or `-1`, stored
/// row-major (`rotation[row][column]`) and acting on Cartesian vectors as
/// `r' = R r`. The returned matrix is stored column-major: the entry for row
/// `mu` and column `nu` is at `matrix[nu * (2l+1) + mu]`, and satisfies
///
/// `S_{l,mu}(R r) = Σ_nu matrix[mu, nu] S_{l,nu}(r)`.
///
/// Orthogonality and composition hold to rounding for orthogonal input
/// matrices. An input accepted only within the `1e-10` validation tolerance
/// yields a matrix with a correspondingly larger residual.
///
/// # Errors
///
/// Returns [`RotationError::UnsupportedL`] if `l > MAX_HARMONIC_L`,
/// [`RotationError::NonFiniteMatrix`] for a non-finite entry,
/// [`RotationError::NotOrthogonal`] if `R^T R` deviates from the identity by
/// more than `1e-10`, [`RotationError::InvalidDeterminant`] if `|det R|` is
/// not `1` within `1e-10`, and [`RotationError::Quadrature`] if the internal
/// Lebedev rule cannot be built.
///
/// # Examples
///
/// ```
/// use tenro_atomdata::rotation_matrix;
///
/// let identity = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
/// let matrix = rotation_matrix(2, identity).unwrap();
/// assert_eq!(matrix.len(), 25);
/// assert!((matrix[0] - 1.0).abs() < 1e-14);
/// ```
pub fn rotation_matrix(l: usize, rotation: [[f64; 3]; 3]) -> Result<Vec<f64>, RotationError> {
    let rule = LebedevRule::new(ROTATION_QUADRATURE_POINTS)?;
    rotation_matrix_with_rule(l, &rotation, &rule)
}

/// Builds the real-harmonic rotation matrices for all `0 <= l <= lmax`.
///
/// The returned vector is indexed by `l`; each matrix follows the storage and
/// action convention of [`rotation_matrix`].
///
/// # Errors
///
/// Same as [`rotation_matrix`], with `UnsupportedL` checked against `lmax`.
///
/// # Examples
///
/// ```
/// use tenro_atomdata::rotation_matrices;
///
/// let inversion = [[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]];
/// let matrices = rotation_matrices(1, inversion).unwrap();
/// assert_eq!(matrices.len(), 2);
/// assert!((matrices[1][0] - (-1.0)).abs() < 1e-14);
/// ```
pub fn rotation_matrices(
    lmax: usize,
    rotation: [[f64; 3]; 3],
) -> Result<Vec<Vec<f64>>, RotationError> {
    validate_l(lmax)?;
    let rule = LebedevRule::new(ROTATION_QUADRATURE_POINTS)?;
    let mut matrices = Vec::with_capacity(lmax + 1);
    for l in 0..=lmax {
        matrices.push(rotation_matrix_with_rule(l, &rotation, &rule)?);
    }
    Ok(matrices)
}
