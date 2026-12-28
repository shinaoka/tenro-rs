//! Spherical Bessel functions and radial Bessel-transform tables.
//!
//! The radial transform follows the Fourier convention of the book
//! (`conventions/notation.md`):
//!
//! ```text
//! F_l(q) = int_0^inf dr r^2 f(r) j_l(q r)
//! ```
//!
//! The spherical Bessel functions are evaluated with `tsci-specials`. The
//! transform of a radial function on a [`RadialGrid`] is tabulated on a uniform
//! `q` mesh (`DEFAULT_Q_SPACING` = `0.01` bohr^-1 by default) and interpolated
//! with a not-a-knot cubic spline. The derivative with respect to `q` is
//! tabulated on the same mesh from the exact derivative of the Bessel kernel
//! and interpolated independently, so that it does not inherit the loss of one
//! order of accuracy of differentiating the value spline.
//!
//! Radial integration uses the not-a-knot cubic spline of `f(r)` and
//! Gauss-Legendre quadrature on each segment. Segments are subdivided when
//! `q_max * width` exceeds `2`, which keeps the Bessel kernel well resolved on
//! coarse radial grids.

use std::f64::consts::PI;
use std::fmt;

use tsci_specials::{spherical_jn, spherical_jn_derivative};

use crate::radial_grid::{RadialGrid, RadialGridError};
use crate::spline::{CubicSpline, SplineError};

/// Default spacing of a tabulated Bessel transform in bohr^-1.
///
/// A table covering `[0, q_max]` with this spacing has
/// `ceil(q_max / DEFAULT_Q_SPACING) + 1` knots.
pub const DEFAULT_Q_SPACING: f64 = 0.01;

/// Adds the strain margin of SIRIUS to a requested maximum `q`: `max(10, 0.1 q_max)`.
///
/// A table built for a cell must leave room for a compressed cell, whose
/// reciprocal vectors are longer. Callers pass `extended_q_max(q_needed)` to a
/// table constructor; the table itself never extrapolates beyond its range.
///
/// # Examples
///
/// ```
/// use tenro_atomdata::bessel::extended_q_max;
///
/// assert_eq!(extended_q_max(10.0), 20.0);
/// assert!((extended_q_max(200.0) - 220.0).abs() < 1e-12);
/// ```
pub fn extended_q_max(q_max: f64) -> f64 {
    q_max + 10.0_f64.max(0.1 * q_max)
}

/// Spherical Bessel function of the first kind `j_l(x)` for `l >= 0`.
///
/// Delegates to `tsci_specials::spherical_jn`. For `x >= 0`, `j_0(0) = 1` and
/// `j_l(0) = 0` for `l >= 1`.
///
/// # Examples
///
/// ```
/// use tenro_atomdata::bessel::spherical_bessel_j;
///
/// assert!((spherical_bessel_j(0, 1.0) - 1.0_f64.sin()).abs() < 1e-15);
/// assert_eq!(spherical_bessel_j(2, 0.0), 0.0);
/// ```
pub fn spherical_bessel_j(l: usize, x: f64) -> f64 {
    spherical_jn(l as i64, x)
}

/// Derivative `j_l'(x)` of the spherical Bessel function of the first kind.
///
/// Delegates to `tsci_specials::spherical_jn_derivative`. In particular
/// `j_1'(0) = 1/3` and `j_l'(0) = 0` for `l != 1`.
///
/// # Examples
///
/// ```
/// use tenro_atomdata::bessel::spherical_bessel_j_derivative;
///
/// assert!((spherical_bessel_j_derivative(0, 2.0) + 2.0_f64.sin() / 4.0 - 2.0_f64.cos() / 2.0).abs() < 1e-12);
/// assert!((spherical_bessel_j_derivative(1, 0.0) - 1.0 / 3.0).abs() < 1e-15);
/// ```
pub fn spherical_bessel_j_derivative(l: usize, x: f64) -> f64 {
    spherical_jn_derivative(l as i64, x)
}

/// Error returned while constructing or evaluating a Bessel transform table.
///
/// # Examples
///
/// ```
/// use tenro_atomdata::bessel::{BesselError, BesselTransformTable, DEFAULT_Q_SPACING};
/// use tenro_atomdata::RadialGrid;
///
/// let grid = RadialGrid::linear(8, 0.0, 1.0).unwrap();
/// let values: Vec<f64> = grid.r().iter().map(|&r| (-r * r).exp()).collect();
/// let table = BesselTransformTable::new(&grid, &values, 0, 1.0, DEFAULT_Q_SPACING).unwrap();
/// assert!(matches!(table.value(2.0), Err(BesselError::OutOfRange { .. })));
/// ```
#[derive(Clone, Debug, PartialEq)]
pub enum BesselError {
    /// Construction or evaluation of the radial cubic spline failed.
    Spline(SplineError),
    /// Construction of the uniform `q` grid failed.
    Grid(RadialGridError),
    /// The requested `q` lies outside `[0, q_max]`.
    OutOfRange {
        /// Requested wave number.
        q: f64,
        /// Upper end of the table.
        q_max: f64,
    },
    /// The upper end of the `q` mesh is not finite and positive.
    InvalidQRange {
        /// Supplied upper end.
        q_max: f64,
    },
    /// The requested `q` mesh spacing is not finite and positive.
    InvalidSpacing {
        /// Supplied spacing.
        spacing: f64,
    },
    /// The internal Gauss-Legendre rule could not be generated.
    Quadrature,
}

impl fmt::Display for BesselError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Spline(error) => write!(f, "radial spline failed: {error}"),
            Self::Grid(error) => write!(f, "q mesh failed: {error}"),
            Self::OutOfRange { q, q_max } => {
                write!(f, "q = {q} is outside the transform table [0, {q_max}]")
            }
            Self::InvalidQRange { q_max } => {
                write!(
                    f,
                    "transform table q_max = {q_max} must be finite and positive"
                )
            }
            Self::InvalidSpacing { spacing } => {
                write!(
                    f,
                    "transform table spacing = {spacing} must be finite and positive"
                )
            }
            Self::Quadrature => f.write_str("failed to build the internal Gauss-Legendre rule"),
        }
    }
}

impl std::error::Error for BesselError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Spline(error) => Some(error),
            Self::Grid(error) => Some(error),
            _ => None,
        }
    }
}

impl From<SplineError> for BesselError {
    fn from(error: SplineError) -> Self {
        Self::Spline(error)
    }
}

impl From<RadialGridError> for BesselError {
    fn from(error: RadialGridError) -> Self {
        Self::Grid(error)
    }
}

const SMALL_PHASE: f64 = 0.25;
const MAX_SEGMENT_PHASE: f64 = 2.0;

/// A radial function represented at Gauss-Legendre nodes for Bessel transforms.
#[derive(Clone, Debug)]
struct RadialQuadrature {
    r: Vec<f64>,
    wr: Vec<f64>,
}

impl RadialQuadrature {
    fn new(grid: &RadialGrid, values: &[f64], q_max: f64) -> Result<Self, BesselError> {
        let spline = CubicSpline::new(grid, values)?;
        let rule4 = tsci_specials::roots_legendre(4).map_err(|_| BesselError::Quadrature)?;
        let rule8 = tsci_specials::roots_legendre(8).map_err(|_| BesselError::Quadrature)?;
        let r_grid = grid.r();
        let mut r = Vec::new();
        let mut wr = Vec::new();
        for segment in 0..grid.len() - 1 {
            let coeffs = spline.coeffs(segment);
            if coeffs.iter().all(|&value| value == 0.0) {
                continue;
            }
            let x0 = r_grid[segment];
            let width = grid.interval(segment);
            let phase = q_max * width;
            let (nodes, weights, subdivisions) = if phase <= SMALL_PHASE {
                (rule4.nodes(), rule4.weights(), 1)
            } else if phase <= MAX_SEGMENT_PHASE {
                (rule8.nodes(), rule8.weights(), 1)
            } else {
                let subdivisions = (phase / MAX_SEGMENT_PHASE).ceil() as usize;
                (rule8.nodes(), rule8.weights(), subdivisions)
            };
            let sub_width = width / subdivisions as f64;
            for sub in 0..subdivisions {
                let a = x0 + sub as f64 * sub_width;
                let b = a + sub_width;
                let mid = 0.5 * (a + b);
                let half = 0.5 * (b - a);
                for (&node, &weight) in nodes.iter().zip(weights) {
                    let radius = mid + half * node;
                    let value = spline.value_local(segment, radius - x0);
                    r.push(radius);
                    wr.push(half * weight * radius * radius * value);
                }
            }
        }
        Ok(Self { r, wr })
    }

    fn value(&self, l: usize, q: f64) -> f64 {
        if q == 0.0 {
            return if l == 0 { self.wr.iter().sum() } else { 0.0 };
        }
        let mut value = 0.0;
        for (&r, &wr) in self.r.iter().zip(&self.wr) {
            value += wr * spherical_jn(l as i64, q * r);
        }
        value
    }

    fn value_and_derivative(&self, l: usize, q: f64) -> (f64, f64) {
        if q == 0.0 {
            let value = if l == 0 { self.wr.iter().sum() } else { 0.0 };
            let derivative = if l == 1 {
                self.wr
                    .iter()
                    .zip(&self.r)
                    .map(|(&wr, &r)| wr * r / 3.0)
                    .sum()
            } else {
                0.0
            };
            return (value, derivative);
        }
        let mut value = 0.0;
        let mut derivative = 0.0;
        for (&r, &wr) in self.r.iter().zip(&self.wr) {
            let x = q * r;
            let jl = spherical_jn(l as i64, x);
            let jlp1 = spherical_jn(l as i64 + 1, x);
            // d j_l(q r) / d q = r * (l/x j_l(x) - j_{l+1}(x))
            let djl_dq = r * ((l as f64 / x) * jl - jlp1);
            value += wr * jl;
            derivative += wr * djl_dq;
        }
        (value, derivative)
    }
}

/// Tabulated radial Bessel transform of one function on a uniform `q` mesh.
///
/// The transform is `F_l(q) = int r^2 f(r) j_l(q r) dr`, with `f` interpolated
/// on its [`RadialGrid`] by a not-a-knot cubic spline and integrated as
/// described in the [module documentation](crate::bessel).
///
/// # Examples
///
/// ```
/// use tenro_atomdata::bessel::{BesselTransformTable, DEFAULT_Q_SPACING};
/// use tenro_atomdata::RadialGrid;
///
/// let grid = RadialGrid::linear(201, 0.0, 8.0).unwrap();
/// let values: Vec<f64> = grid.r().iter().map(|&r| (-r * r).exp()).collect();
/// let table = BesselTransformTable::new(&grid, &values, 0, 2.0, DEFAULT_Q_SPACING).unwrap();
/// let f0 = table.value(0.0).unwrap();
/// assert!((f0 - std::f64::consts::PI.sqrt() / 4.0).abs() < 1e-6);
/// ```
#[derive(Clone, Debug)]
pub struct BesselTransformTable {
    l: usize,
    q_grid: RadialGrid,
    nodal_values: Vec<f64>,
    nodal_derivatives: Vec<f64>,
    derivatives: CubicSpline,
}

impl BesselTransformTable {
    /// Builds the table of `int r^2 f(r) j_l(q r) dr` on `[0, q_max]`.
    ///
    /// `spacing` is the largest allowed step in `q`; the actual uniform step is
    /// `q_max / ceil(q_max / spacing)` and the knots include both `0` and
    /// `q_max`. Use [`DEFAULT_Q_SPACING`] and [`extended_q_max`] for the
    /// documented mesh with room for strain.
    ///
    /// # Errors
    ///
    /// Returns [`BesselError::InvalidQRange`] or
    /// [`BesselError::InvalidSpacing`] for non-positive or non-finite mesh
    /// parameters, [`BesselError::Spline`] if the radial values cannot be
    /// interpolated, [`BesselError::Quadrature`] if the internal quadrature
    /// rule fails, and [`BesselError::Grid`] if the uniform `q` grid cannot be
    /// built.
    pub fn new(
        grid: &RadialGrid,
        values: &[f64],
        l: usize,
        q_max: f64,
        spacing: f64,
    ) -> Result<Self, BesselError> {
        if !q_max.is_finite() || q_max <= 0.0 {
            return Err(BesselError::InvalidQRange { q_max });
        }
        if !spacing.is_finite() || spacing <= 0.0 {
            return Err(BesselError::InvalidSpacing { spacing });
        }
        let quadrature = RadialQuadrature::new(grid, values, q_max)?;
        let intervals = ((q_max / spacing).ceil() as usize).max(3);
        let num_points = intervals + 1;
        let q_grid = RadialGrid::linear(num_points, 0.0, q_max)?;
        let dq = q_max / intervals as f64;
        let mut nodal_values = Vec::with_capacity(num_points);
        let mut nodal_derivatives = Vec::with_capacity(num_points);
        for iq in 0..num_points {
            let q = iq as f64 * dq;
            let (value, derivative) = quadrature.value_and_derivative(l, q);
            nodal_values.push(value);
            nodal_derivatives.push(derivative);
        }
        let derivatives = CubicSpline::new(&q_grid, &nodal_derivatives)?;
        Ok(Self {
            l,
            q_grid,
            nodal_values,
            nodal_derivatives,
            derivatives,
        })
    }

    /// Angular momentum `l` of the transform.
    pub fn l(&self) -> usize {
        self.l
    }

    /// Upper end of the `q` range covered by the table.
    pub fn q_max(&self) -> f64 {
        self.q_grid.last()
    }

    /// Uniform spacing of the `q` knots.
    pub fn q_spacing(&self) -> f64 {
        self.q_grid.r()[1] - self.q_grid.r()[0]
    }

    /// Number of `q` knots.
    pub fn len(&self) -> usize {
        self.q_grid.len()
    }

    /// True if the table has no knots (never true for a constructed table).
    pub fn is_empty(&self) -> bool {
        self.q_grid.is_empty()
    }

    fn check_q(&self, q: f64) -> Result<(), BesselError> {
        if !q.is_finite() || q < 0.0 || q > self.q_max() {
            return Err(BesselError::OutOfRange {
                q,
                q_max: self.q_max(),
            });
        }
        Ok(())
    }

    /// Interpolated value `F_l(q)`.
    ///
    /// Uses cubic Hermite interpolation from the tabulated values and their
    /// exact derivatives at the `q` knots.
    ///
    /// # Errors
    ///
    /// Returns [`BesselError::OutOfRange`] if `q` is outside `[0, q_max]`.
    pub fn value(&self, q: f64) -> Result<f64, BesselError> {
        self.check_q(q)?;
        let dq = self.q_spacing();
        let last = self.nodal_values.len() - 1;
        let position = q / dq;
        if position >= last as f64 {
            return Ok(self.nodal_values[last]);
        }
        let segment = (position.floor() as usize).min(last - 1);
        let t = position - segment as f64;
        let t2 = t * t;
        let t3 = t2 * t;
        let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
        let h10 = t3 - 2.0 * t2 + t;
        let h01 = -2.0 * t3 + 3.0 * t2;
        let h11 = t3 - t2;
        Ok(h00 * self.nodal_values[segment]
            + h10 * dq * self.nodal_derivatives[segment]
            + h01 * self.nodal_values[segment + 1]
            + h11 * dq * self.nodal_derivatives[segment + 1])
    }

    /// Interpolated derivative `dF_l(q)/dq`.
    ///
    /// # Errors
    ///
    /// Returns [`BesselError::OutOfRange`] if `q` is outside `[0, q_max]`.
    pub fn derivative(&self, q: f64) -> Result<f64, BesselError> {
        self.check_q(q)?;
        Ok(self.derivatives.eval(q)?)
    }

    /// Evaluate `F_l(q)` and `dF_l(q)/dq` together.
    ///
    /// # Errors
    ///
    /// Returns [`BesselError::OutOfRange`] if `q` is outside `[0, q_max]`.
    pub fn value_and_derivative(&self, q: f64) -> Result<(f64, f64), BesselError> {
        Ok((self.value(q)?, self.derivative(q)?))
    }
}

/// Evaluates `int r^2 f(r) j_l(q r) dr` directly at one `q`.
///
/// This uses the same radial spline and quadrature as
/// [`BesselTransformTable`], without tabulating over `q`.
///
/// # Errors
///
/// Same as [`BesselTransformTable::new`] for invalid inputs.
///
/// # Examples
///
/// ```
/// use tenro_atomdata::bessel::radial_bessel_transform;
/// use tenro_atomdata::RadialGrid;
///
/// let grid = RadialGrid::linear(201, 0.0, 8.0).unwrap();
/// let values: Vec<f64> = grid.r().iter().map(|&r| (-r * r).exp()).collect();
/// let f0 = radial_bessel_transform(&grid, &values, 0, 0.0).unwrap();
/// assert!((f0 - std::f64::consts::PI.sqrt() / 4.0).abs() < 1e-6);
/// ```
pub fn radial_bessel_transform(
    grid: &RadialGrid,
    values: &[f64],
    l: usize,
    q: f64,
) -> Result<f64, BesselError> {
    if !q.is_finite() || q < 0.0 {
        return Err(BesselError::InvalidQRange { q_max: q });
    }
    let q_scale = q.max(1.0);
    let quadrature = RadialQuadrature::new(grid, values, q_scale)?;
    Ok(quadrature.value(l, q))
}

/// The constant `4 pi` used by the reciprocal-space kernels.
pub(crate) const FOUR_PI: f64 = 4.0 * PI;
