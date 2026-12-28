//! Cubic splines with not-a-knot boundary conditions.
//!
//! Ported from SIRIUS `src/radial/spline.hpp` at commit
//! 035af6f177f761aa2eb9fdb94b30921f9c0a6b2e.
//! Copyright (c), ETH Zurich. All rights reserved.
//! SPDX-License-Identifier: BSD-3-Clause

use std::fmt;

use crate::radial_grid::RadialGrid;

/// A cubic spline on a [`RadialGrid`] with not-a-knot boundary conditions.
///
/// On the segment `[r_i, r_{i+1}]` the spline is
/// `a_i + b_i t + c_i t^2 + d_i t^3` with `t = r - r_i`.
///
/// # Examples
///
/// ```
/// use tenro_atomdata::{CubicSpline, RadialGrid};
///
/// let grid = RadialGrid::linear(5, 0.0, 1.0).unwrap();
/// let values: Vec<f64> = grid.r().iter().map(|&r| r * r).collect();
/// let spline = CubicSpline::new(&grid, &values).unwrap();
/// assert!((spline.eval(0.5).unwrap() - 0.25).abs() < 1e-12);
/// ```
#[derive(Debug, Clone)]
pub struct CubicSpline {
    grid: RadialGrid,
    coeffs: Vec<[f64; 4]>,
}

/// Error returned by [`CubicSpline`].
///
/// # Examples
///
/// ```
/// use tenro_atomdata::{CubicSpline, RadialGrid, SplineError};
///
/// let grid = RadialGrid::linear(3, 0.0, 1.0).unwrap();
/// let error = CubicSpline::new(&grid, &[0.0, 0.0, 0.0]).unwrap_err();
/// assert_eq!(error, SplineError::TooFewPoints { len: 3 });
/// ```
#[derive(Debug, Clone, PartialEq)]
pub enum SplineError {
    /// A cubic spline needs at least four grid points.
    TooFewPoints { len: usize },
    /// The number of values does not match the grid.
    LengthMismatch { values: usize, grid: usize },
    /// Evaluation point is outside the grid.
    OutOfRange { x: f64, first: f64, last: f64 },
    /// Derivative order is larger than 3.
    InvalidDerivativeOrder { order: usize },
    /// The tridiagonal interpolation system is singular.
    SingularSystem { index: usize },
    /// A spline value is not finite.
    NonFiniteValue { index: usize },
    /// The weighted integral diverges at `r = 0`.
    DivergentIntegral { power: i32 },
}

impl fmt::Display for SplineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooFewPoints { len } => {
                write!(f, "a cubic spline needs at least four points, got {len}")
            }
            Self::LengthMismatch { values, grid } => {
                write!(f, "values has {values} points but the grid has {grid}")
            }
            Self::OutOfRange { x, first, last } => {
                write!(f, "x = {x} is outside the grid [{first}, {last}]")
            }
            Self::InvalidDerivativeOrder { order } => {
                write!(f, "derivative order {order} is larger than 3")
            }
            Self::SingularSystem { index } => {
                write!(f, "spline interpolation system is singular at {index}")
            }
            Self::NonFiniteValue { index } => {
                write!(f, "values[{index}] is not finite")
            }
            Self::DivergentIntegral { power } => {
                write!(f, "integral of r^{power} f(r) diverges at r = 0")
            }
        }
    }
}

impl std::error::Error for SplineError {}

/// Solve a tridiagonal system with partial pivoting.
///
/// The spline equations are scalar tridiagonal equations on the grid. The
/// hand-written solve avoids a tenferro dependency in `atomdata`, which has
/// none in the dependency table.
fn solve_tridiagonal(
    dl: &mut [f64],
    d: &mut [f64],
    du: &mut [f64],
    b: &mut [f64],
) -> Result<(), SplineError> {
    let n = d.len();
    for i in 0..n - 1 {
        if dl[i].abs() == 0.0 {
            if d[i].abs() == 0.0 {
                return Err(SplineError::SingularSystem { index: i + 1 });
            }
        } else if d[i].abs() >= dl[i].abs() {
            let mult = dl[i] / d[i];
            d[i + 1] -= mult * du[i];
            b[i + 1] -= mult * b[i];
            if i < n - 2 {
                dl[i] = 0.0;
            }
        } else {
            let mult = d[i] / dl[i];
            d[i] = dl[i];
            let tmp = d[i + 1];
            d[i + 1] = du[i] - mult * tmp;
            if i < n - 2 {
                let next_upper = du[i + 1];
                dl[i] = next_upper;
                du[i + 1] = -mult * next_upper;
            }
            du[i] = tmp;
            let tmp_b = b[i];
            b[i] = b[i + 1];
            b[i + 1] = tmp_b - mult * b[i + 1];
        }
    }
    if d[n - 1].abs() == 0.0 {
        return Err(SplineError::SingularSystem { index: n });
    }
    b[n - 1] /= d[n - 1];
    if n > 1 {
        b[n - 2] = (b[n - 2] - du[n - 2] * b[n - 1]) / d[n - 2];
    }
    for i in (0..n.saturating_sub(2)).rev() {
        b[i] = (b[i] - du[i] * b[i + 1] - dl[i] * b[i + 2]) / d[i];
    }
    Ok(())
}

impl CubicSpline {
    /// Interpolate nodal `values` on `grid` with a cubic spline.
    ///
    /// # Errors
    ///
    /// Returns [`SplineError::TooFewPoints`] if the grid has fewer than four
    /// points, [`SplineError::LengthMismatch`] if `values` does not match the
    /// grid length, [`SplineError::NonFiniteValue`] if a value is not finite,
    /// and [`SplineError::SingularSystem`] if the interpolation system is
    /// singular.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenro_atomdata::{CubicSpline, RadialGrid};
    ///
    /// let grid = RadialGrid::linear(5, 0.0, 1.0).unwrap();
    /// let values: Vec<f64> = grid.r().iter().map(|&r| r * r).collect();
    /// let spline = CubicSpline::new(&grid, &values).unwrap();
    /// assert!((spline.eval(0.5).unwrap() - 0.25).abs() < 1e-12);
    /// assert!((spline.integrate(0).unwrap() - 1.0 / 3.0).abs() < 1e-12);
    /// ```
    pub fn new(grid: &RadialGrid, values: &[f64]) -> Result<Self, SplineError> {
        let n = grid.len();
        if n < 4 {
            return Err(SplineError::TooFewPoints { len: n });
        }
        if values.len() != n {
            return Err(SplineError::LengthMismatch {
                values: values.len(),
                grid: n,
            });
        }
        for (index, &value) in values.iter().enumerate() {
            if !value.is_finite() {
                return Err(SplineError::NonFiniteValue { index });
            }
        }
        let r = grid.r();
        let h: Vec<f64> = (0..n - 1).map(|i| grid.interval(i)).collect();
        let dy: Vec<f64> = (0..n - 1)
            .map(|i| (values[i + 1] - values[i]) / h[i])
            .collect();
        let mut dl = vec![0.0; n];
        let mut d = vec![0.0; n];
        let mut du = vec![0.0; n];
        let mut rhs = vec![0.0; n];
        for i in 0..n - 2 {
            rhs[i + 1] = 6.0 * (dy[i + 1] - dy[i]);
        }
        rhs[0] = rhs[1];
        rhs[n - 1] = rhs[n - 2];
        for i in 0..n - 2 {
            d[i + 1] = 2.0 * (r[i + 2] - r[i]);
        }
        du[..n - 1].copy_from_slice(&h);
        dl[..n - 1].copy_from_slice(&h);
        let h0 = h[0];
        let h1 = h[1];
        d[0] = h0 - (h1 / h0) * h1;
        du[0] = h1 * ((h1 / h0) + 1.0) + 2.0 * (h0 + h1);
        let h0 = h[n - 2];
        let h1 = h[n - 3];
        d[n - 1] = h0 - (h1 / h0) * h1;
        dl[n - 2] = h1 * ((h1 / h0) + 1.0) + 2.0 * (h0 + h1);
        solve_tridiagonal(&mut dl, &mut d, &mut du, &mut rhs)?;
        let m = rhs;
        let mut coeffs = vec![[0.0; 4]; n];
        for i in 0..n - 1 {
            coeffs[i][0] = values[i];
            coeffs[i][2] = m[i] / 2.0;
            let t = (m[i + 1] - m[i]) / 6.0;
            coeffs[i][1] = dy[i] - (coeffs[i][2] + t) * h[i];
            coeffs[i][3] = t / h[i];
        }
        coeffs[n - 1][0] = values[n - 1];
        Ok(Self {
            grid: grid.clone(),
            coeffs,
        })
    }

    /// The underlying grid.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenro_atomdata::{CubicSpline, RadialGrid};
    ///
    /// let grid = RadialGrid::linear(5, 0.0, 1.0).unwrap();
    /// let values: Vec<f64> = grid.r().iter().map(|&r| r * r).collect();
    /// let spline = CubicSpline::new(&grid, &values).unwrap();
    /// assert_eq!(spline.grid().len(), 5);
    /// ```
    pub fn grid(&self) -> &RadialGrid {
        &self.grid
    }

    /// Number of grid points.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenro_atomdata::{CubicSpline, RadialGrid};
    ///
    /// let grid = RadialGrid::linear(5, 0.0, 1.0).unwrap();
    /// let values: Vec<f64> = grid.r().iter().map(|&r| r * r).collect();
    /// let spline = CubicSpline::new(&grid, &values).unwrap();
    /// assert_eq!(spline.len(), 5);
    /// ```
    pub fn len(&self) -> usize {
        self.grid.len()
    }

    /// True if the spline has no points (never true for a valid spline).
    ///
    /// # Examples
    ///
    /// ```
    /// use tenro_atomdata::{CubicSpline, RadialGrid};
    ///
    /// let grid = RadialGrid::linear(5, 0.0, 1.0).unwrap();
    /// let values: Vec<f64> = grid.r().iter().map(|&r| r * r).collect();
    /// let spline = CubicSpline::new(&grid, &values).unwrap();
    /// assert!(!spline.is_empty());
    /// ```
    pub fn is_empty(&self) -> bool {
        self.coeffs.is_empty()
    }

    /// Nodal value at grid point `i`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenro_atomdata::{CubicSpline, RadialGrid};
    ///
    /// let grid = RadialGrid::linear(5, 0.0, 1.0).unwrap();
    /// let values: Vec<f64> = grid.r().iter().map(|&r| r * r).collect();
    /// let spline = CubicSpline::new(&grid, &values).unwrap();
    /// assert!((spline.value_at_node(2) - 0.25).abs() < 1e-12);
    /// ```
    pub fn value_at_node(&self, i: usize) -> f64 {
        self.coeffs[i][0]
    }

    /// Coefficients `[a, b, c, d]` of segment `i`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenro_atomdata::{CubicSpline, RadialGrid};
    ///
    /// let grid = RadialGrid::linear(5, 0.0, 1.0).unwrap();
    /// let values: Vec<f64> = grid.r().iter().map(|&r| r * r).collect();
    /// let spline = CubicSpline::new(&grid, &values).unwrap();
    /// let coeffs = spline.coeffs(0);
    /// assert!(coeffs[0].abs() < 1e-12);
    /// assert!((coeffs[2] - 1.0).abs() < 1e-10);
    /// ```
    pub fn coeffs(&self, i: usize) -> [f64; 4] {
        self.coeffs[i]
    }

    /// Value at offset `dx` from grid point `i` in segment `i`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenro_atomdata::{CubicSpline, RadialGrid};
    ///
    /// let grid = RadialGrid::linear(5, 0.0, 1.0).unwrap();
    /// let values: Vec<f64> = grid.r().iter().map(|&r| r * r).collect();
    /// let spline = CubicSpline::new(&grid, &values).unwrap();
    /// assert!((spline.value_local(0, 0.25) - 0.0625).abs() < 1e-12);
    /// ```
    pub fn value_local(&self, i: usize, dx: f64) -> f64 {
        let c = self.coeffs[i];
        c[0] + dx * (c[1] + dx * (c[2] + dx * c[3]))
    }

    /// Derivative of order `order` at offset `dx` from grid point `i`.
    fn deriv_local(&self, i: usize, dx: f64, order: usize) -> f64 {
        let c = self.coeffs[i];
        match order {
            0 => c[0] + dx * (c[1] + dx * (c[2] + dx * c[3])),
            1 => c[1] + (2.0 * c[2] + 3.0 * c[3] * dx) * dx,
            2 => 2.0 * c[2] + 6.0 * c[3] * dx,
            3 => 6.0 * c[3],
            _ => f64::NAN,
        }
    }

    /// Evaluate the spline at `x`.
    ///
    /// # Errors
    ///
    /// Returns [`SplineError::OutOfRange`] if `x` lies outside the grid.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenro_atomdata::{CubicSpline, RadialGrid};
    ///
    /// let grid = RadialGrid::linear(5, 0.0, 1.0).unwrap();
    /// let values: Vec<f64> = grid.r().iter().map(|&r| r * r).collect();
    /// let spline = CubicSpline::new(&grid, &values).unwrap();
    /// assert!((spline.eval(0.5).unwrap() - 0.25).abs() < 1e-12);
    /// ```
    pub fn eval(&self, x: f64) -> Result<f64, SplineError> {
        self.eval_deriv(x, 0)
    }

    /// Evaluate derivative of order `order` at `x`.
    ///
    /// # Errors
    ///
    /// Returns [`SplineError::InvalidDerivativeOrder`] if `order` is larger
    /// than 3, and [`SplineError::OutOfRange`] if `x` lies outside the grid.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenro_atomdata::{CubicSpline, RadialGrid};
    ///
    /// let grid = RadialGrid::linear(5, 0.0, 1.0).unwrap();
    /// let values: Vec<f64> = grid.r().iter().map(|&r| r * r).collect();
    /// let spline = CubicSpline::new(&grid, &values).unwrap();
    /// assert!((spline.eval_deriv(0.5, 1).unwrap() - 1.0).abs() < 1e-12);
    /// ```
    pub fn eval_deriv(&self, x: f64, order: usize) -> Result<f64, SplineError> {
        if order > 3 {
            return Err(SplineError::InvalidDerivativeOrder { order });
        }
        let i = self.grid.segment_index(x).ok_or(SplineError::OutOfRange {
            x,
            first: self.grid.first(),
            last: self.grid.last(),
        })?;
        let dx = x - self.grid.r()[i];
        Ok(self.deriv_local(i, dx, order))
    }

    /// Integral of `r^power * f(r)` over the whole grid.
    ///
    /// `power` may be any integer; the cases `-1` to `-4` are integrated
    /// analytically with their logarithmic terms. If the grid starts at `r = 0`
    /// and the first segment's integrand has a vanishing leading part, the
    /// first segment is integrated by its limit at the origin.
    ///
    /// # Errors
    ///
    /// Returns [`SplineError::DivergentIntegral`] if `power < 0`, `r[0] == 0`
    /// and the first segment's weighted integrand does not have a finite
    /// integral at the origin.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenro_atomdata::{CubicSpline, RadialGrid};
    ///
    /// let grid = RadialGrid::linear(5, 0.0, 1.0).unwrap();
    /// let values: Vec<f64> = grid.r().iter().map(|&r| r * r).collect();
    /// let spline = CubicSpline::new(&grid, &values).unwrap();
    /// assert!((spline.integrate(0).unwrap() - 1.0 / 3.0).abs() < 1e-12);
    /// ```
    pub fn integrate(&self, power: i32) -> Result<f64, SplineError> {
        let cumulative = self.integrate_cumulative(power)?;
        Ok(cumulative[self.len() - 1])
    }

    /// Cumulative integrals `g_i = ∫_{r_0}^{r_i} r^power f(r) dr` at all grid
    /// points, with `g_0 = 0`.
    ///
    /// # Errors
    ///
    /// Returns [`SplineError::DivergentIntegral`] if `power < 0`, `r[0] == 0`
    /// and the first segment's weighted integrand does not have a finite
    /// integral at the origin.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenro_atomdata::{CubicSpline, RadialGrid};
    ///
    /// let grid = RadialGrid::linear(5, 0.0, 1.0).unwrap();
    /// let values: Vec<f64> = grid.r().iter().map(|&r| r * r).collect();
    /// let spline = CubicSpline::new(&grid, &values).unwrap();
    /// let cumulative = spline.integrate_cumulative(0).unwrap();
    /// assert_eq!(cumulative[0], 0.0);
    /// assert!((cumulative[4] - 1.0 / 3.0).abs() < 1e-12);
    /// ```
    pub fn integrate_cumulative(&self, power: i32) -> Result<Vec<f64>, SplineError> {
        let n = self.len();
        let r = self.grid.r();
        let mut g = vec![0.0; n];
        for i in 0..n - 1 {
            let x0 = r[i];
            let x1 = r[i + 1];
            let dx = x1 - x0;
            let a0 = self.coeffs[i][0];
            let a1 = self.coeffs[i][1];
            let a2 = self.coeffs[i][2];
            let a3 = self.coeffs[i][3];
            let val = if power < 0 && x0 == 0.0 {
                let coeffs = self.coeffs[i];
                let scale = coeffs
                    .iter()
                    .enumerate()
                    .map(|(k, &c)| (c * x1.powi(k as i32)).abs())
                    .fold(0.0_f64, f64::max);
                let tolerance = 1e-13 * scale;
                let mut total = 0.0;
                for (k, &c) in coeffs.iter().enumerate() {
                    if c == 0.0 {
                        continue;
                    }
                    let exponent = power as i64 + k as i64 + 1;
                    if exponent <= 0 {
                        if (c * x1.powi(k as i32)).abs() <= tolerance {
                            continue;
                        }
                        return Err(SplineError::DivergentIntegral { power });
                    }
                    total += c * x1.powi(exponent as i32) / exponent as f64;
                }
                total
            } else {
                match power {
                    0 => {
                        let t = 1.0 / 3.0;
                        (((a3 * dx * 0.25 + a2 * t) * dx + a1 * 0.5) * dx + a0) * dx
                    }
                    2 => {
                        let p5 = dx * a3 / 6.0 + (a2 + 2.0 * a3 * x0) / 5.0;
                        let p4 = dx * p5 + (a1 + x0 * (2.0 * a2 + a3 * x0)) / 4.0;
                        let p3 = dx * p4 + (a0 + x0 * (2.0 * a1 + a2 * x0)) / 3.0;
                        let p2 = dx * p3 + x0 * (2.0 * a0 + a1 * x0) / 2.0;
                        let p1 = dx * p2 + a0 * x0 * x0;
                        dx * p1
                    }
                    -1 => {
                        (dx / 6.0)
                            * (6.0 * a1
                                + x0 * (-9.0 * a2 + 11.0 * a3 * x0)
                                + x1 * (3.0 * a2 - 7.0 * a3 * x0 + 2.0 * a3 * x1))
                            + (-a0 + x0 * (a1 + x0 * (-a2 + a3 * x0))) * (x0 / x1).ln()
                    }
                    -2 => {
                        (a2 * dx - 5.0 * a3 * x0 * dx / 2.0 - a1 * (dx / x1)
                            + a0 * (dx / x0 / x1)
                            + (x0 / x1) * dx * (a2 - a3 * x0)
                            + a3 * x1 * dx / 2.0)
                            + (a1 + x0 * (-2.0 * a2 + 3.0 * a3 * x0)) * (x1 / x0).ln()
                    }
                    -3 => {
                        dx * (a0 * (x0 + x1)
                            + x0 * (a1 * dx
                                + x0 * (a2 * x0 - a3 * x0 * x0 - 3.0 * a2 * x1
                                    + 5.0 * a3 * x0 * x1
                                    + 2.0 * a3 * x1 * x1)))
                            / (x0 * x1 * x0 * x1)
                            / 2.0
                            + (-a2 + 3.0 * a3 * x0) * (x0 / x1).ln()
                    }
                    -4 => {
                        (2.0 * a0 * (-x0 * x0 * x0 + x1 * x1 * x1)
                            - x0 * dx
                                * (-a1 * dx * (2.0 * x0 + x1)
                                    + x0 * (-2.0 * a2 * dx * dx
                                        + a3 * x0
                                            * (2.0 * x0 * x0 - 7.0 * x0 * x1 + 11.0 * x1 * x1))))
                            / (x0 * x1 * x0 * x1 * x0 * x1)
                            / 6.0
                            + a3 * (x1 / x0).ln()
                    }
                    m => {
                        let c0 = a0 - x0 * (a1 - x0 * (a2 - a3 * x0));
                        let c1 = a1 - x0 * (2.0 * a2 - 3.0 * a3 * x0);
                        let c2 = a2 - 3.0 * a3 * x0;
                        let c3 = a3;
                        let mut total = 0.0;
                        for (k, c) in [c0, c1, c2, c3].into_iter().enumerate() {
                            let exponent = m + k as i32 + 1;
                            let denominator = exponent as f64;
                            total += c * (x1.powi(exponent) - x0.powi(exponent)) / denominator;
                        }
                        total
                    }
                }
            };
            g[i + 1] = g[i] + val;
        }
        Ok(g)
    }
}
