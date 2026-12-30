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
//! `q` mesh (`DEFAULT_Q_SPACING` = `0.01` bohr^-1 by default) together with its
//! first and second derivatives with respect to `q`. Values are interpolated
//! with a quintic Hermite rule from the nodal values, first derivatives and
//! second derivatives (`O(h^6)` error); the derivative is the derivative of
//! that same interpolant. The mesh resolves transforms that vary on a wave
//! number scale well above the spacing; a diffuse transform whose scale
//! approaches `spacing` needs a correspondingly finer mesh passed by the
//! caller.
//!
//! Radial integration uses the not-a-knot cubic spline of `f(r)` and
//! Gauss-Legendre quadrature on each segment. Segments use a 4-point rule for
//! `q_max * width <= 0.25`, an 8-point rule up to `2`, and subdivide above
//! `2`, which keeps the Bessel kernel well resolved on coarse radial grids.
//!
//! Accuracy on the documented mesh is measured against closed-form Gaussian
//! transforms `f(r) = r^l exp(-a r^2)`. The relative interpolation error is
//! below `1e-9` for `l <= 3`. On a 401-point linear grid for `l = 0..=8`, the
//! interpolated table agrees with [`radial_bessel_transform`] evaluated on the
//! same radial data to within `1e-12` (measured worst below `1e-14`), which
//! isolates the quintic Hermite interpolation from the radial-spline error.
//! The direct closed-form comparison (before interpolation) depends on the
//! radial grid spacing: on the tests' `0.002` bohr linear grid it is below
//! `1e-10`; a `0.01` bohr grid gives about `1e-10` for `l = 0` and `4e-10` for
//! `l = 4`, and a 1200-point logarithmic grid about `1e-8`.
//!
//! Provenance: the table conventions and the strain margin follow SIRIUS
//! `src/radial/radial_integrals.hpp`, `src/radial/radial_integrals.cpp`,
//! `src/density/augmentation_operator.hpp` and
//! `src/density/augmentation_operator.cpp` at commit
//! `035af6f177f761aa2eb9fdb94b30921f9c0a6b2e` (BSD-3-Clause). No code was
//! copied.

use std::f64::consts::PI;
use std::fmt;

use tsci_specials::{spherical_jn, spherical_jn_derivative};

use crate::radial_grid::RadialGrid;
use crate::spline::{CubicSpline, SplineError};

/// Default spacing of a tabulated Bessel transform in bohr^-1.
///
/// A table covering `[0, q_max]` with this spacing has
/// `max(ceil(q_max / DEFAULT_Q_SPACING), 3) + 1` knots.
pub const DEFAULT_Q_SPACING: f64 = 0.01;

/// Adds the strain margin of a requested maximum `q`: `max(10, 0.1 q_max)`.
///
/// A table built for a cell must leave room for a compressed cell, whose
/// reciprocal vectors are longer. Callers pass `extended_q_max(q_needed)` to a
/// table constructor; the table itself never extrapolates beyond its range.
/// The margin follows the convention of SIRIUS
/// `src/radial/radial_integrals.hpp` at commit
/// `035af6f177f761aa2eb9fdb94b30921f9c0a6b2e`; no code is copied.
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
    /// The requested wave number is negative or not finite.
    InvalidQ {
        /// Supplied wave number.
        q: f64,
    },
    /// The requested `q` mesh spacing is not finite and positive, or is so
    /// small that the mesh would exceed the maximum knot count.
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
            Self::OutOfRange { q, q_max } => {
                write!(f, "q = {q} is outside the transform table [0, {q_max}]")
            }
            Self::InvalidQRange { q_max } => {
                write!(
                    f,
                    "transform table q_max = {q_max} must be finite and positive"
                )
            }
            Self::InvalidQ { q } => {
                write!(f, "q = {q} must be finite and non-negative")
            }
            Self::InvalidSpacing { spacing } => {
                write!(
                    f,
                    "transform table spacing = {spacing} must be finite, positive and large enough to keep at most {MAX_Q_INTERVALS} intervals"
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
            _ => None,
        }
    }
}

impl From<SplineError> for BesselError {
    fn from(error: SplineError) -> Self {
        Self::Spline(error)
    }
}

const SMALL_PHASE: f64 = 0.25;
const MAX_SEGMENT_PHASE: f64 = 2.0;

/// Maximum number of `q` intervals in a tabulated Bessel transform.
const MAX_Q_INTERVALS: usize = 1 << 20;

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
        for (segment, &x0) in r_grid.iter().enumerate().take(grid.len() - 1) {
            let coeffs = spline.coeffs(segment);
            if coeffs.iter().all(|&value| value == 0.0) {
                continue;
            }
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

    fn value_derivatives(&self, l: usize, q: f64) -> (f64, f64, f64) {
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
            let jl_second = match l {
                0 => -1.0 / 3.0,
                2 => 2.0 / 15.0,
                _ => 0.0,
            };
            let second_derivative = if jl_second == 0.0 {
                0.0
            } else {
                self.wr
                    .iter()
                    .zip(&self.r)
                    .map(|(&wr, &r)| wr * r * r * jl_second)
                    .sum()
            };
            return (value, derivative, second_derivative);
        }
        let lf = l as f64;
        let mut value = 0.0;
        let mut derivative = 0.0;
        let mut second_derivative = 0.0;
        for (&r, &wr) in self.r.iter().zip(&self.wr) {
            let x = q * r;
            let jl = spherical_jn(l as i64, x);
            let jlp1 = spherical_jn(l as i64 + 1, x);
            // d j_l(x)/dx = l/x j_l(x) - j_{l+1}(x)
            let jl_prime = (lf / x) * jl - jlp1;
            // Bessel equation: j_l'' = (l(l-1)/x^2 - 1) j_l + 2/x j_{l+1}
            let jl_second = (lf * (lf - 1.0) / (x * x) - 1.0) * jl + 2.0 / x * jlp1;
            value += wr * jl;
            derivative += wr * r * jl_prime;
            second_derivative += wr * r * r * jl_second;
        }
        (value, derivative, second_derivative)
    }
}

fn q_intervals(q_max: f64, spacing: f64) -> Result<usize, BesselError> {
    let intervals = (q_max / spacing).ceil();
    if !intervals.is_finite() || intervals > MAX_Q_INTERVALS as f64 {
        return Err(BesselError::InvalidSpacing { spacing });
    }
    Ok((intervals as usize).max(3))
}

pub(crate) fn effective_q_spacing(q_max: f64, spacing: f64) -> Result<f64, BesselError> {
    Ok(q_max / q_intervals(q_max, spacing)? as f64)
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
    q_max: f64,
    spacing: f64,
    nodal_values: Vec<f64>,
    nodal_derivatives: Vec<f64>,
    nodal_second_derivatives: Vec<f64>,
}

impl BesselTransformTable {
    /// Builds the table of `int r^2 f(r) j_l(q r) dr` on `[0, q_max]`.
    ///
    /// `spacing` is the largest allowed step in `q`; the actual uniform step is
    /// `q_max / intervals` with `intervals = max(ceil(q_max / spacing), 3)` and
    /// the knots include both `0` and `q_max`. Use [`DEFAULT_Q_SPACING`] and
    /// [`extended_q_max`] for the documented mesh with room for strain.
    ///
    /// # Errors
    ///
    /// Returns [`BesselError::InvalidQRange`] or
    /// [`BesselError::InvalidSpacing`] for non-positive or non-finite mesh
    /// parameters or a spacing too small to keep the number of `q` intervals
    /// at most `2^20`, [`BesselError::Spline`] if the radial values cannot be
    /// interpolated, and [`BesselError::Quadrature`] if the internal quadrature
    /// rule fails.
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
        let intervals = q_intervals(q_max, spacing)?;
        let num_points = intervals + 1;
        let dq = q_max / intervals as f64;
        let mut nodal_values = Vec::with_capacity(num_points);
        let mut nodal_derivatives = Vec::with_capacity(num_points);
        let mut nodal_second_derivatives = Vec::with_capacity(num_points);
        for iq in 0..num_points {
            let q = iq as f64 * dq;
            let (value, derivative, second_derivative) = quadrature.value_derivatives(l, q);
            nodal_values.push(value);
            nodal_derivatives.push(derivative);
            nodal_second_derivatives.push(second_derivative);
        }
        Ok(Self {
            l,
            q_max,
            spacing: dq,
            nodal_values,
            nodal_derivatives,
            nodal_second_derivatives,
        })
    }

    /// Angular momentum `l` of the transform.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenro_atomdata::bessel::{BesselTransformTable, DEFAULT_Q_SPACING};
    /// use tenro_atomdata::RadialGrid;
    ///
    /// let grid = RadialGrid::linear(9, 0.0, 1.0).unwrap();
    /// let values: Vec<f64> = grid.r().iter().map(|&r| (-r * r).exp()).collect();
    /// let table = BesselTransformTable::new(&grid, &values, 0, 1.0, DEFAULT_Q_SPACING).unwrap();
    /// assert_eq!(table.l(), 0);
    /// ```
    pub fn l(&self) -> usize {
        self.l
    }

    /// Upper end of the `q` range covered by the table.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenro_atomdata::bessel::{BesselTransformTable, DEFAULT_Q_SPACING};
    /// use tenro_atomdata::RadialGrid;
    ///
    /// let grid = RadialGrid::linear(9, 0.0, 1.0).unwrap();
    /// let values: Vec<f64> = grid.r().iter().map(|&r| (-r * r).exp()).collect();
    /// let table = BesselTransformTable::new(&grid, &values, 0, 1.0, DEFAULT_Q_SPACING).unwrap();
    /// assert_eq!(table.q_max(), 1.0);
    /// ```
    pub fn q_max(&self) -> f64 {
        self.q_max
    }

    /// Actual uniform spacing of the `q` knots.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenro_atomdata::bessel::{BesselTransformTable, DEFAULT_Q_SPACING};
    /// use tenro_atomdata::RadialGrid;
    ///
    /// let grid = RadialGrid::linear(9, 0.0, 1.0).unwrap();
    /// let values: Vec<f64> = grid.r().iter().map(|&r| (-r * r).exp()).collect();
    /// let table = BesselTransformTable::new(&grid, &values, 0, 1.0, DEFAULT_Q_SPACING).unwrap();
    /// assert!((table.q_spacing() - 0.01).abs() < 1e-15);
    /// ```
    pub fn q_spacing(&self) -> f64 {
        self.spacing
    }

    /// Number of `q` knots.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenro_atomdata::bessel::{BesselTransformTable, DEFAULT_Q_SPACING};
    /// use tenro_atomdata::RadialGrid;
    ///
    /// let grid = RadialGrid::linear(9, 0.0, 1.0).unwrap();
    /// let values: Vec<f64> = grid.r().iter().map(|&r| (-r * r).exp()).collect();
    /// let table = BesselTransformTable::new(&grid, &values, 0, 1.0, DEFAULT_Q_SPACING).unwrap();
    /// assert_eq!(table.len(), 101);
    /// ```
    pub fn len(&self) -> usize {
        self.nodal_values.len()
    }

    /// True if the table has no knots (never true for a constructed table).
    ///
    /// # Examples
    ///
    /// ```
    /// use tenro_atomdata::bessel::{BesselTransformTable, DEFAULT_Q_SPACING};
    /// use tenro_atomdata::RadialGrid;
    ///
    /// let grid = RadialGrid::linear(9, 0.0, 1.0).unwrap();
    /// let values: Vec<f64> = grid.r().iter().map(|&r| (-r * r).exp()).collect();
    /// let table = BesselTransformTable::new(&grid, &values, 0, 1.0, DEFAULT_Q_SPACING).unwrap();
    /// assert!(!table.is_empty());
    /// ```
    pub fn is_empty(&self) -> bool {
        self.nodal_values.is_empty()
    }

    fn check_q(&self, q: f64) -> Result<(), BesselError> {
        if !q.is_finite() || q < 0.0 || q > self.q_max {
            return Err(BesselError::OutOfRange {
                q,
                q_max: self.q_max,
            });
        }
        Ok(())
    }

    fn hermite_basis(&self, q: f64) -> (usize, f64) {
        let last = self.nodal_values.len() - 1;
        let position = q / self.spacing;
        if position >= last as f64 {
            return (last, 0.0);
        }
        let segment = (position.floor() as usize).min(last - 1);
        (segment, position - segment as f64)
    }

    /// Interpolated value `F_l(q)`.
    ///
    /// Uses quintic Hermite interpolation from the tabulated value, first
    /// derivative and second derivative at the `q` knots.
    ///
    /// # Errors
    ///
    /// Returns [`BesselError::OutOfRange`] if `q` is outside `[0, q_max]`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenro_atomdata::bessel::{BesselTransformTable, DEFAULT_Q_SPACING};
    /// use tenro_atomdata::RadialGrid;
    ///
    /// let grid = RadialGrid::linear(9, 0.0, 1.0).unwrap();
    /// let values: Vec<f64> = grid.r().iter().map(|&r| (-r * r).exp()).collect();
    /// let table = BesselTransformTable::new(&grid, &values, 0, 1.0, DEFAULT_Q_SPACING).unwrap();
    /// assert!(table.value(0.5).unwrap() > 0.0);
    /// ```
    pub fn value(&self, q: f64) -> Result<f64, BesselError> {
        self.check_q(q)?;
        let (segment, t) = self.hermite_basis(q);
        if t == 0.0 && segment == self.nodal_values.len() - 1 {
            return Ok(self.nodal_values[segment]);
        }
        let t2 = t * t;
        let t3 = t2 * t;
        let t4 = t2 * t2;
        let t5 = t4 * t;
        let h0 = 1.0 - 10.0 * t3 + 15.0 * t4 - 6.0 * t5;
        let h1 = t - 6.0 * t3 + 8.0 * t4 - 3.0 * t5;
        let h2 = 0.5 * t2 - 1.5 * t3 + 1.5 * t4 - 0.5 * t5;
        let h3 = 10.0 * t3 - 15.0 * t4 + 6.0 * t5;
        let h4 = -4.0 * t3 + 7.0 * t4 - 3.0 * t5;
        let h5 = 0.5 * t3 - t4 + 0.5 * t5;
        let h = self.spacing;
        let h2_scale = h * h;
        Ok(h0 * self.nodal_values[segment]
            + h1 * h * self.nodal_derivatives[segment]
            + h2 * h2_scale * self.nodal_second_derivatives[segment]
            + h3 * self.nodal_values[segment + 1]
            + h4 * h * self.nodal_derivatives[segment + 1]
            + h5 * h2_scale * self.nodal_second_derivatives[segment + 1])
    }

    /// Interpolated derivative `dF_l(q)/dq`.
    ///
    /// This is the derivative of the quintic Hermite interpolant used by
    /// [`Self::value`].
    ///
    /// # Errors
    ///
    /// Returns [`BesselError::OutOfRange`] if `q` is outside `[0, q_max]`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenro_atomdata::bessel::{BesselTransformTable, DEFAULT_Q_SPACING};
    /// use tenro_atomdata::RadialGrid;
    ///
    /// let grid = RadialGrid::linear(9, 0.0, 1.0).unwrap();
    /// let values: Vec<f64> = grid.r().iter().map(|&r| (-r * r).exp()).collect();
    /// let table = BesselTransformTable::new(&grid, &values, 0, 1.0, DEFAULT_Q_SPACING).unwrap();
    /// assert!(table.derivative(0.5).unwrap() < 0.0);
    /// ```
    pub fn derivative(&self, q: f64) -> Result<f64, BesselError> {
        self.check_q(q)?;
        let (segment, t) = self.hermite_basis(q);
        if t == 0.0 && segment == self.nodal_values.len() - 1 {
            return Ok(self.nodal_derivatives[segment]);
        }
        let t2 = t * t;
        let t3 = t2 * t;
        let t4 = t2 * t2;
        let d0 = -30.0 * t2 + 60.0 * t3 - 30.0 * t4;
        let d1 = 1.0 - 18.0 * t2 + 32.0 * t3 - 15.0 * t4;
        let d2 = t - 4.5 * t2 + 6.0 * t3 - 2.5 * t4;
        let d3 = -d0;
        let d4 = -12.0 * t2 + 28.0 * t3 - 15.0 * t4;
        let d5 = 1.5 * t2 - 4.0 * t3 + 2.5 * t4;
        let h = self.spacing;
        Ok((d0 / h) * self.nodal_values[segment]
            + d1 * self.nodal_derivatives[segment]
            + h * d2 * self.nodal_second_derivatives[segment]
            + (d3 / h) * self.nodal_values[segment + 1]
            + d4 * self.nodal_derivatives[segment + 1]
            + h * d5 * self.nodal_second_derivatives[segment + 1])
    }

    /// Evaluate `F_l(q)` and `dF_l(q)/dq` together.
    ///
    /// # Errors
    ///
    /// Returns [`BesselError::OutOfRange`] if `q` is outside `[0, q_max]`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenro_atomdata::bessel::{BesselTransformTable, DEFAULT_Q_SPACING};
    /// use tenro_atomdata::RadialGrid;
    ///
    /// let grid = RadialGrid::linear(9, 0.0, 1.0).unwrap();
    /// let values: Vec<f64> = grid.r().iter().map(|&r| (-r * r).exp()).collect();
    /// let table = BesselTransformTable::new(&grid, &values, 0, 1.0, DEFAULT_Q_SPACING).unwrap();
    /// let (value, derivative) = table.value_and_derivative(0.5).unwrap();
    /// assert_eq!(value, table.value(0.5).unwrap());
    /// assert_eq!(derivative, table.derivative(0.5).unwrap());
    /// ```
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
/// Returns [`BesselError::InvalidQ`] for a negative or non-finite `q`,
/// [`BesselError::Spline`] if the radial values cannot be interpolated, and
/// [`BesselError::Quadrature`] if the internal quadrature rule fails.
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
        return Err(BesselError::InvalidQ { q });
    }
    let q_scale = q.max(1.0);
    let quadrature = RadialQuadrature::new(grid, values, q_scale)?;
    Ok(quadrature.value(l, q))
}

/// The constant `4 pi` used by the reciprocal-space kernels.
pub(crate) const FOUR_PI: f64 = 4.0 * PI;

/// One requested table in a shared Bessel-transform build.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SharedTableRequest {
    /// Index of the radial spline in the caller's slice.
    pub function: usize,
    /// Angular momentum `l` of the transform.
    pub l: usize,
}

/// Weighted radial spline values for one function over its active segments in
/// a shared quadrature mesh.
struct FunctionQuadrature {
    wr: Vec<f64>,
    /// Contiguous runs `(node_start, node_end, wr_start)` into the shared `r`
    /// array and this function's `wr` array.
    runs: Vec<(usize, usize, usize)>,
}

/// Number of radial quadrature nodes processed per cache-resident chunk.
const SHARED_NODE_CHUNK: usize = 128;

/// Builds multiple [`BesselTransformTable`]s on one radial grid and `q` mesh
/// while evaluating `j_k(q r)` at most once per `(k, q, r)` across all
/// requested functions and angular momenta.
///
/// The resulting tables are bitwise identical to calling
/// [`BesselTransformTable::new`] for each request individually.
pub(crate) fn build_shared_tables_with_eval(
    grid: &RadialGrid,
    splines: &[CubicSpline],
    requests: &[SharedTableRequest],
    q_max: f64,
    spacing: f64,
    mut eval_jn: impl FnMut(usize, f64) -> f64,
) -> Result<Vec<BesselTransformTable>, BesselError> {
    if !q_max.is_finite() || q_max <= 0.0 {
        return Err(BesselError::InvalidQRange { q_max });
    }
    if !spacing.is_finite() || spacing <= 0.0 {
        return Err(BesselError::InvalidSpacing { spacing });
    }
    let intervals = q_intervals(q_max, spacing)?;
    let num_points = intervals + 1;
    let dq = q_max / intervals as f64;
    if requests.is_empty() {
        return Ok(Vec::new());
    }

    let rule4 = tsci_specials::roots_legendre(4).map_err(|_| BesselError::Quadrature)?;
    let rule8 = tsci_specials::roots_legendre(8).map_err(|_| BesselError::Quadrature)?;
    let r_grid = grid.r();
    let num_segments = grid.len() - 1;

    let mut shared_r = Vec::new();
    let mut funcs: Vec<FunctionQuadrature> = (0..splines.len())
        .map(|_| FunctionQuadrature {
            wr: Vec::new(),
            runs: Vec::new(),
        })
        .collect();
    let mut active_splines = Vec::with_capacity(splines.len());
    let mut seg_base_weights = Vec::new();

    for (segment, &x0) in r_grid.iter().enumerate().take(num_segments) {
        active_splines.clear();
        for (func_idx, spline) in splines.iter().enumerate() {
            debug_assert_eq!(spline.len(), grid.len());
            let coeffs = spline.coeffs(segment);
            if !coeffs.iter().all(|&value| value == 0.0) {
                active_splines.push(func_idx);
            }
        }
        if active_splines.is_empty() {
            continue;
        }

        let node_start = shared_r.len();
        seg_base_weights.clear();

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
                shared_r.push(radius);
                seg_base_weights.push(half * weight * radius * radius);
            }
        }
        let node_end = shared_r.len();
        let seg_r = &shared_r[node_start..node_end];

        for &func_idx in &active_splines {
            let spline = &splines[func_idx];
            let func = &mut funcs[func_idx];
            let wr_start = func.wr.len();
            for (&radius, &base_weight) in seg_r.iter().zip(&seg_base_weights) {
                let value = spline.value_local(segment, radius - x0);
                func.wr.push(base_weight * value);
            }
            if let Some(last) = func.runs.last_mut()
                && last.1 == node_start
            {
                last.1 = node_end;
            } else {
                func.runs.push((node_start, node_end, wr_start));
            }
        }
    }

    let num_tables = requests.len();
    let max_l = requests.iter().map(|req| req.l).max().unwrap_or(0);
    let mut l_groups: Vec<Vec<usize>> = vec![Vec::new(); max_l + 1];
    for (table_idx, req) in requests.iter().enumerate() {
        l_groups[req.l].push(table_idx);
    }

    let mut present_ls = Vec::new();
    let mut needed_order_flag = vec![false; max_l + 2];
    for (l, group) in l_groups.iter().enumerate() {
        if !group.is_empty() {
            present_ls.push(l);
            needed_order_flag[l] = true;
            needed_order_flag[l + 1] = true;
        }
    }
    let needed_orders: Vec<usize> = needed_order_flag
        .iter()
        .enumerate()
        .filter_map(|(k, &needed)| needed.then_some(k))
        .collect();
    let mut order_slot = vec![0usize; max_l + 2];
    for (slot, &k) in needed_orders.iter().enumerate() {
        order_slot[k] = slot;
    }

    let mut l_max_node = vec![0usize; max_l + 1];
    let mut order_max_node = vec![0usize; needed_orders.len()];
    for req in requests {
        let table_end = funcs[req.function]
            .runs
            .last()
            .map_or(0, |&(_, end, _)| end);
        l_max_node[req.l] = l_max_node[req.l].max(table_end);
        let slot_l = order_slot[req.l];
        let slot_lp1 = order_slot[req.l + 1];
        order_max_node[slot_l] = order_max_node[slot_l].max(table_end);
        order_max_node[slot_lp1] = order_max_node[slot_lp1].max(table_end);
    }

    let mut nodal_values: Vec<Vec<f64>> = (0..num_tables)
        .map(|_| Vec::with_capacity(num_points))
        .collect();
    let mut nodal_derivatives: Vec<Vec<f64>> = (0..num_tables)
        .map(|_| Vec::with_capacity(num_points))
        .collect();
    let mut nodal_second_derivatives: Vec<Vec<f64>> = (0..num_tables)
        .map(|_| Vec::with_capacity(num_points))
        .collect();

    // q = 0 knot (iq = 0): matches RadialQuadrature::value_derivatives(l, 0.0).
    for (table_idx, req) in requests.iter().enumerate() {
        let func = &funcs[req.function];
        let value = if req.l == 0 {
            func.wr.iter().copied().sum()
        } else {
            0.0
        };
        let derivative = if req.l == 1 {
            let mut sum = 0.0;
            for &(node_start, node_end, wr_base) in &func.runs {
                let len = node_end - node_start;
                for (&wr, &r) in func.wr[wr_base..wr_base + len]
                    .iter()
                    .zip(&shared_r[node_start..node_end])
                {
                    sum += wr * r / 3.0;
                }
            }
            sum
        } else {
            0.0
        };
        let jl_second = match req.l {
            0 => -1.0 / 3.0,
            2 => 2.0 / 15.0,
            _ => 0.0,
        };
        let second_derivative = if jl_second == 0.0 {
            0.0
        } else {
            let mut sum = 0.0;
            for &(node_start, node_end, wr_base) in &func.runs {
                let len = node_end - node_start;
                for (&wr, &r) in func.wr[wr_base..wr_base + len]
                    .iter()
                    .zip(&shared_r[node_start..node_end])
                {
                    sum += wr * r * r * jl_second;
                }
            }
            sum
        };
        nodal_values[table_idx].push(value);
        nodal_derivatives[table_idx].push(derivative);
        nodal_second_derivatives[table_idx].push(second_derivative);
    }

    let mut j_buf = vec![0.0_f64; needed_orders.len() * SHARED_NODE_CHUNK];
    let mut jlp_buf = [0.0_f64; SHARED_NODE_CHUNK];
    let mut jls_buf = [0.0_f64; SHARED_NODE_CHUNK];
    let mut acc_val = vec![0.0_f64; num_tables];
    let mut acc_der = vec![0.0_f64; num_tables];
    let mut acc_sec = vec![0.0_f64; num_tables];
    let mut run_cursor = vec![0usize; num_tables];

    let total_nodes = shared_r.len();
    for iq in 1..num_points {
        let q = iq as f64 * dq;
        acc_val.fill(0.0);
        acc_der.fill(0.0);
        acc_sec.fill(0.0);
        run_cursor.fill(0);

        let mut chunk_start = 0;
        while chunk_start < total_nodes {
            let chunk_end = (chunk_start + SHARED_NODE_CHUNK).min(total_nodes);
            let r_chunk = &shared_r[chunk_start..chunk_end];

            for (slot, &k) in needed_orders.iter().enumerate() {
                let active_end = order_max_node[slot].min(chunk_end);
                if active_end <= chunk_start {
                    continue;
                }
                let active_len = active_end - chunk_start;
                let j_slice =
                    &mut j_buf[slot * SHARED_NODE_CHUNK..slot * SHARED_NODE_CHUNK + active_len];
                for (dst, &radius) in j_slice.iter_mut().zip(&r_chunk[..active_len]) {
                    *dst = eval_jn(k, q * radius);
                }
            }

            for &l in &present_ls {
                let active_end = l_max_node[l].min(chunk_end);
                if active_end <= chunk_start {
                    continue;
                }
                let active_len = active_end - chunk_start;
                let lf = l as f64;
                let jl_base = order_slot[l] * SHARED_NODE_CHUNK;
                let jlp1_base = order_slot[l + 1] * SHARED_NODE_CHUNK;
                let jl_chunk = &j_buf[jl_base..jl_base + active_len];
                let jlp1_chunk = &j_buf[jlp1_base..jlp1_base + active_len];
                for i in 0..active_len {
                    let x = q * r_chunk[i];
                    let jl = jl_chunk[i];
                    let jlp1 = jlp1_chunk[i];
                    // d j_l(x)/dx = l/x j_l(x) - j_{l+1}(x)
                    jlp_buf[i] = (lf / x) * jl - jlp1;
                    // Bessel equation: j_l'' = (l(l-1)/x^2 - 1) j_l + 2/x j_{l+1}
                    jls_buf[i] = (lf * (lf - 1.0) / (x * x) - 1.0) * jl + 2.0 / x * jlp1;
                }

                for &table_idx in &l_groups[l] {
                    let func = &funcs[requests[table_idx].function];
                    let runs = &func.runs;
                    let mut cursor = run_cursor[table_idx];
                    while cursor < runs.len() && runs[cursor].1 <= chunk_start {
                        cursor += 1;
                    }
                    let mut val = acc_val[table_idx];
                    let mut der = acc_der[table_idx];
                    let mut sec = acc_sec[table_idx];
                    while cursor < runs.len() && runs[cursor].0 < active_end {
                        let (run_start, run_end, wr_base) = runs[cursor];
                        let lo = run_start.max(chunk_start);
                        let hi = run_end.min(active_end);
                        let local_lo = lo - chunk_start;
                        let local_hi = hi - chunk_start;
                        let wr_lo = wr_base + (lo - run_start);
                        let len = hi - lo;
                        let wr_slice = &func.wr[wr_lo..wr_lo + len];
                        let r_slice = &r_chunk[local_lo..local_hi];
                        let jl_slice = &jl_chunk[local_lo..local_hi];
                        let jlp_slice = &jlp_buf[local_lo..local_hi];
                        let jls_slice = &jls_buf[local_lo..local_hi];
                        for i in 0..len {
                            let wr = wr_slice[i];
                            let radius = r_slice[i];
                            val += wr * jl_slice[i];
                            der += wr * radius * jlp_slice[i];
                            sec += wr * radius * radius * jls_slice[i];
                        }
                        if run_end <= chunk_end {
                            cursor += 1;
                        } else {
                            break;
                        }
                    }
                    run_cursor[table_idx] = cursor;
                    acc_val[table_idx] = val;
                    acc_der[table_idx] = der;
                    acc_sec[table_idx] = sec;
                }
            }

            chunk_start = chunk_end;
        }

        for table_idx in 0..num_tables {
            nodal_values[table_idx].push(acc_val[table_idx]);
            nodal_derivatives[table_idx].push(acc_der[table_idx]);
            nodal_second_derivatives[table_idx].push(acc_sec[table_idx]);
        }
    }

    let tables = requests
        .iter()
        .zip(nodal_values)
        .zip(nodal_derivatives)
        .zip(nodal_second_derivatives)
        .map(
            |(((req, values), derivatives), second_derivatives)| BesselTransformTable {
                l: req.l,
                q_max,
                spacing: dq,
                nodal_values: values,
                nodal_derivatives: derivatives,
                nodal_second_derivatives: second_derivatives,
            },
        )
        .collect();
    Ok(tables)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_build_shares_bessel_evaluations_across_functions_and_orders() {
        let grid = RadialGrid::linear(41, 0.0, 4.0).unwrap();
        let q_max = 1.0;
        let spacing = 0.05;
        let nonzero_q_knots = 20usize;
        // 40 segments with width 0.1 and q_max * width = 0.1 <= 0.25 -> 4 nodes each.
        let active_nodes = 40 * 4;
        let per_order = active_nodes * nonzero_q_knots;

        let values: Vec<Vec<f64>> = [0.8_f64, 1.3, 1.9]
            .into_iter()
            .map(|a| grid.r().iter().map(|&r| (-a * r * r).exp()).collect())
            .collect();
        let splines: Vec<CubicSpline> = values
            .iter()
            .map(|v| CubicSpline::new(&grid, v).unwrap())
            .collect();

        // Case 1: adjacent orders l = 0, 1, 2 with two functions each (6 tables).
        // Unshared would evaluate 2 * 6 = 12 orders per (q, r); sharing evaluates
        // only k = 0, 1, 2, 3 (4 orders) once each.
        let requests = [
            SharedTableRequest { function: 0, l: 0 },
            SharedTableRequest { function: 1, l: 0 },
            SharedTableRequest { function: 0, l: 1 },
            SharedTableRequest { function: 2, l: 1 },
            SharedTableRequest { function: 1, l: 2 },
            SharedTableRequest { function: 2, l: 2 },
        ];
        let mut calls_per_order = [0usize; 6];
        let tables =
            build_shared_tables_with_eval(&grid, &splines, &requests, q_max, spacing, |k, x| {
                calls_per_order[k] += 1;
                spherical_bessel_j(k, x)
            })
            .unwrap();
        assert_eq!(
            calls_per_order,
            [per_order, per_order, per_order, per_order, 0, 0]
        );

        let qs = [0.0, 0.05, 0.23, 0.71, q_max];
        for (req, table) in requests.iter().zip(&tables) {
            let reference =
                BesselTransformTable::new(&grid, &values[req.function], req.l, q_max, spacing)
                    .unwrap();
            assert_eq!(table.l(), reference.l());
            assert_eq!(table.q_spacing().to_bits(), reference.q_spacing().to_bits());
            for &q in &qs {
                assert_eq!(
                    table.value(q).unwrap().to_bits(),
                    reference.value(q).unwrap().to_bits()
                );
                assert_eq!(
                    table.derivative(q).unwrap().to_bits(),
                    reference.derivative(q).unwrap().to_bits()
                );
            }
        }

        // Case 2: non-contiguous orders l = 0 and l = 4 must skip unused k = 2, 3.
        let sparse_requests = [
            SharedTableRequest { function: 0, l: 0 },
            SharedTableRequest { function: 1, l: 0 },
            SharedTableRequest { function: 1, l: 4 },
            SharedTableRequest { function: 2, l: 4 },
        ];
        let mut sparse_calls = [0usize; 6];
        let sparse_tables = build_shared_tables_with_eval(
            &grid,
            &splines,
            &sparse_requests,
            q_max,
            spacing,
            |k, x| {
                sparse_calls[k] += 1;
                spherical_bessel_j(k, x)
            },
        )
        .unwrap();
        assert_eq!(
            sparse_calls,
            [per_order, per_order, 0, 0, per_order, per_order]
        );
        for (req, table) in sparse_requests.iter().zip(&sparse_tables) {
            let reference =
                BesselTransformTable::new(&grid, &values[req.function], req.l, q_max, spacing)
                    .unwrap();
            for &q in &qs {
                assert_eq!(
                    table.value(q).unwrap().to_bits(),
                    reference.value(q).unwrap().to_bits()
                );
            }
        }
    }

    #[test]
    fn shared_build_skips_inactive_functions_and_empty_requests() {
        let grid = RadialGrid::linear(21, 0.0, 2.0).unwrap();
        let q_max = 1.0;
        let spacing = 0.1;
        let active_nodes = 20 * 4;
        let nonzero_q_knots = 10usize;
        let per_order = active_nodes * nonzero_q_knots;

        let nonzero: Vec<f64> = grid.r().iter().map(|&r| (-r * r).exp()).collect();
        let zeros = vec![0.0; grid.len()];
        let splines = [
            CubicSpline::new(&grid, &nonzero).unwrap(),
            CubicSpline::new(&grid, &zeros).unwrap(),
        ];

        // Empty requests evaluate nothing.
        let mut calls = 0usize;
        let empty = build_shared_tables_with_eval(&grid, &splines, &[], q_max, spacing, |k, x| {
            calls += 1;
            spherical_bessel_j(k, x)
        })
        .unwrap();
        assert!(empty.is_empty());
        assert_eq!(calls, 0);

        // An identically zero function at l = 4 must not trigger j_4 or j_5 evaluations.
        let requests = [
            SharedTableRequest { function: 0, l: 0 },
            SharedTableRequest { function: 1, l: 4 },
        ];
        let mut calls_per_order = [0usize; 6];
        let tables =
            build_shared_tables_with_eval(&grid, &splines, &requests, q_max, spacing, |k, x| {
                calls_per_order[k] += 1;
                spherical_bessel_j(k, x)
            })
            .unwrap();
        assert_eq!(calls_per_order, [per_order, per_order, 0, 0, 0, 0]);
        assert_eq!(tables[1].value(0.5).unwrap(), 0.0);
        assert_eq!(tables[1].derivative(0.5).unwrap(), 0.0);

        // All-zero batch evaluates nothing.
        let mut zero_calls = 0usize;
        let all_zero = build_shared_tables_with_eval(
            &grid,
            &splines,
            &[SharedTableRequest { function: 1, l: 2 }],
            q_max,
            spacing,
            |k, x| {
                zero_calls += 1;
                spherical_bessel_j(k, x)
            },
        )
        .unwrap();
        assert_eq!(zero_calls, 0);
        assert_eq!(all_zero[0].value(0.5).unwrap(), 0.0);

        // Mixed active support: a sharply localized function at l = 4 underflows
        // to exact zero spline coefficients in the outer tail (~600 segments
        // beyond the peak) while a broader l = 0 function remains active across
        // the full grid. Verify j_4 and j_5 are only evaluated over the
        // localized function's active nodes and match bitwise.
        let wide_grid = RadialGrid::linear(701, 0.0, 20.0).unwrap();
        let broad: Vec<f64> = wide_grid
            .r()
            .iter()
            .map(|&r| (-0.01 * r * r).exp())
            .collect();
        let narrow: Vec<f64> = wide_grid
            .r()
            .iter()
            .map(|&r| (-50.0 * r * r).exp())
            .collect();
        let broad_spline = CubicSpline::new(&wide_grid, &broad).unwrap();
        let narrow_spline = CubicSpline::new(&wide_grid, &narrow).unwrap();
        let narrow_active_segs = (0..wide_grid.len() - 1)
            .filter(|&seg| !narrow_spline.coeffs(seg).iter().all(|&v| v == 0.0))
            .count();
        assert!(
            narrow_active_segs < wide_grid.len() - 1,
            "narrow spline should have exact-zero outer tail segments"
        );
        let mixed_spacing = 0.25;
        let mixed_splines = [broad_spline, narrow_spline];
        let mixed_requests = [
            SharedTableRequest { function: 0, l: 0 },
            SharedTableRequest { function: 1, l: 4 },
        ];
        let mut mixed_calls = [0usize; 6];
        let mixed_tables = build_shared_tables_with_eval(
            &wide_grid,
            &mixed_splines,
            &mixed_requests,
            q_max,
            mixed_spacing,
            |k, x| {
                mixed_calls[k] += 1;
                spherical_bessel_j(k, x)
            },
        )
        .unwrap();
        assert!(
            mixed_calls[4] < mixed_calls[0],
            "j_4 calls ({}) should be fewer than j_0 calls ({}) due to shorter support",
            mixed_calls[4],
            mixed_calls[0],
        );
        assert_eq!(mixed_calls[4], mixed_calls[5]);
        assert_eq!(mixed_calls[2], 0);
        assert_eq!(mixed_calls[3], 0);
        let ref_broad =
            BesselTransformTable::new(&wide_grid, &broad, 0, q_max, mixed_spacing).unwrap();
        let ref_narrow =
            BesselTransformTable::new(&wide_grid, &narrow, 4, q_max, mixed_spacing).unwrap();
        for &q in &[0.0, 0.25, 0.73, q_max] {
            assert_eq!(
                mixed_tables[0].value(q).unwrap().to_bits(),
                ref_broad.value(q).unwrap().to_bits()
            );
            assert_eq!(
                mixed_tables[0].derivative(q).unwrap().to_bits(),
                ref_broad.derivative(q).unwrap().to_bits()
            );
            assert_eq!(
                mixed_tables[1].value(q).unwrap().to_bits(),
                ref_narrow.value(q).unwrap().to_bits()
            );
            assert_eq!(
                mixed_tables[1].derivative(q).unwrap().to_bits(),
                ref_narrow.derivative(q).unwrap().to_bits()
            );
        }

        // Typed mesh validation still applies on empty batches.
        assert!(matches!(
            build_shared_tables_with_eval(&grid, &splines, &[], 0.0, spacing, spherical_bessel_j),
            Err(BesselError::InvalidQRange { .. })
        ));
        assert!(matches!(
            build_shared_tables_with_eval(&grid, &splines, &[], q_max, 0.0, spherical_bessel_j),
            Err(BesselError::InvalidSpacing { .. })
        ));
    }
}
