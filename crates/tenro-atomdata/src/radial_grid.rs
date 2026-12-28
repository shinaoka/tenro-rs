//! Radial grids given by `r` and `dr/di`, and integration on them.
//!
//! Portions derived from SIRIUS `src/radial/radial_grid.hpp` and
//! `src/radial/radial_grid.cpp` at commit
//! 035af6f177f761aa2eb9fdb94b30921f9c0a6b2e.
//! Copyright (c), ETH Zurich. All rights reserved.
//! SPDX-License-Identifier: BSD-3-Clause

use std::fmt;

/// A one-dimensional radial grid: the points `r` and the derivative
/// `dr/di` with respect to the grid index.
///
/// # Examples
///
/// ```
/// use tenro_atomdata::RadialGrid;
///
/// let grid = RadialGrid::linear(5, 0.0, 1.0).unwrap();
/// assert_eq!(grid.len(), 5);
/// assert_eq!(grid.last(), 1.0);
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct RadialGrid {
    r: Vec<f64>,
    dr_di: Vec<f64>,
}

/// Error returned while constructing or using a [`RadialGrid`].
///
/// # Examples
///
/// ```
/// use tenro_atomdata::{RadialGrid, RadialGridError};
///
/// let error = RadialGrid::new(vec![0.0], vec![0.0]).unwrap_err();
/// assert_eq!(error, RadialGridError::TooFewPoints { len: 1 });
/// ```
#[derive(Debug, Clone, PartialEq)]
pub enum RadialGridError {
    /// A grid needs at least two points.
    TooFewPoints { len: usize },
    /// `r` and `dr/di` have different lengths.
    LengthMismatch { r: usize, dr_di: usize },
    /// `r` and `dr/di` have different lengths from the supplied values.
    ValuesLengthMismatch { values: usize, grid: usize },
    /// A radius is not finite.
    NonFiniteRadius { index: usize },
    /// A radius is negative.
    NegativeRadius { index: usize, value: f64 },
    /// The radii are not strictly increasing.
    NonIncreasingRadius {
        index: usize,
        previous: f64,
        current: f64,
    },
    /// `dr/di` is not finite.
    NonFiniteDrDi { index: usize },
    /// `dr/di` is negative.
    NegativeDrDi { index: usize, value: f64 },
    /// `dr/di` is zero at every grid point.
    ZeroDrDi,
    /// The requested range or exponent is invalid.
    InvalidParameter { name: &'static str, value: f64 },
}

impl fmt::Display for RadialGridError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooFewPoints { len } => {
                write!(f, "a radial grid needs at least two points, got {len}")
            }
            Self::LengthMismatch { r, dr_di } => {
                write!(f, "r has {r} points but dr/di has {dr_di}")
            }
            Self::ValuesLengthMismatch { values, grid } => {
                write!(f, "values has {values} points but the grid has {grid}")
            }
            Self::NonFiniteRadius { index } => {
                write!(f, "r[{index}] is not finite")
            }
            Self::NegativeRadius { index, value } => {
                write!(f, "r[{index}] = {value} is negative")
            }
            Self::NonIncreasingRadius {
                index,
                previous,
                current,
            } => write!(
                f,
                "r[{index}] = {current} is not greater than r[{}] = {previous}",
                index - 1
            ),
            Self::NonFiniteDrDi { index } => {
                write!(f, "dr/di[{index}] is not finite")
            }
            Self::NegativeDrDi { index, value } => {
                write!(f, "dr/di[{index}] = {value} is negative")
            }
            Self::ZeroDrDi => {
                write!(f, "dr/di is zero at every grid point")
            }
            Self::InvalidParameter { name, value } => {
                write!(f, "invalid radial grid parameter {name} = {value}")
            }
        }
    }
}

impl std::error::Error for RadialGridError {}

impl RadialGrid {
    /// Build a grid from the points `r` and the derivative `dr/di`.
    ///
    /// # Errors
    ///
    /// Returns [`RadialGridError::TooFewPoints`] for fewer than two points,
    /// [`RadialGridError::LengthMismatch`] if the vectors differ in length,
    /// [`RadialGridError::NonFiniteRadius`], [`RadialGridError::NegativeRadius`]
    /// or [`RadialGridError::NonIncreasingRadius`] for invalid radii,
    /// [`RadialGridError::NonFiniteDrDi`], [`RadialGridError::NegativeDrDi`]
    /// or [`RadialGridError::ZeroDrDi`] for invalid derivatives.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenro_atomdata::RadialGrid;
    ///
    /// let grid = RadialGrid::new(vec![0.0, 1.0], vec![0.0, 1.0]).unwrap();
    /// assert_eq!(grid.len(), 2);
    /// ```
    pub fn new(r: Vec<f64>, dr_di: Vec<f64>) -> Result<Self, RadialGridError> {
        let len = r.len();
        if len < 2 {
            return Err(RadialGridError::TooFewPoints { len });
        }
        if dr_di.len() != len {
            return Err(RadialGridError::LengthMismatch {
                r: len,
                dr_di: dr_di.len(),
            });
        }
        for (index, &value) in r.iter().enumerate() {
            if !value.is_finite() {
                return Err(RadialGridError::NonFiniteRadius { index });
            }
            if value < 0.0 {
                return Err(RadialGridError::NegativeRadius { index, value });
            }
            if index > 0 && value <= r[index - 1] {
                return Err(RadialGridError::NonIncreasingRadius {
                    index,
                    previous: r[index - 1],
                    current: value,
                });
            }
        }
        for (index, &value) in dr_di.iter().enumerate() {
            if !value.is_finite() {
                return Err(RadialGridError::NonFiniteDrDi { index });
            }
            if value < 0.0 {
                return Err(RadialGridError::NegativeDrDi { index, value });
            }
        }
        if dr_di.iter().all(|&value| value == 0.0) {
            return Err(RadialGridError::ZeroDrDi);
        }
        Ok(Self { r, dr_di })
    }

    /// Build a uniform grid with `num_points` points from `r_min` to `r_max`.
    ///
    /// # Errors
    ///
    /// Returns [`RadialGridError`] if `num_points` is below two, if `r_min` or
    /// `r_max` is not finite or does not satisfy `0 <= r_min < r_max`, or if the
    /// generated grid fails [`RadialGrid::new`] validation.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenro_atomdata::RadialGrid;
    ///
    /// let grid = RadialGrid::linear(5, 0.0, 1.0).unwrap();
    /// assert!((grid.r()[1] - 0.25).abs() < 1e-15);
    /// ```
    pub fn linear(num_points: usize, r_min: f64, r_max: f64) -> Result<Self, RadialGridError> {
        Self::power(num_points, r_min, r_max, 1.0)
    }

    /// Build a power grid `r_i = r_min + (r_max - r_min) t^p`,
    /// `t = i / (num_points - 1)`.
    ///
    /// # Errors
    ///
    /// Returns [`RadialGridError`] if `num_points` is below two, if `r_min`,
    /// `r_max` or `p` is not finite or violates `0 <= r_min < r_max` or
    /// `p >= 1`, or if the generated grid fails [`RadialGrid::new`] validation.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenro_atomdata::RadialGrid;
    ///
    /// let grid = RadialGrid::power(5, 0.0, 1.0, 2.0).unwrap();
    /// assert!((grid.r()[2] - 0.25).abs() < 1e-15);
    /// ```
    pub fn power(
        num_points: usize,
        r_min: f64,
        r_max: f64,
        p: f64,
    ) -> Result<Self, RadialGridError> {
        Self::validate_generated(num_points, r_min, r_max, p)?;
        let n = num_points;
        let last = (n - 1) as f64;
        let mut r = Vec::with_capacity(n);
        let mut dr_di = Vec::with_capacity(n);
        for i in 0..n {
            let t = i as f64 / last;
            let t_power = t.powf(p);
            r.push(r_min + (r_max - r_min) * t_power);
            dr_di.push((r_max - r_min) * p * t.powf(p - 1.0) / last);
        }
        r[0] = r_min;
        r[n - 1] = r_max;
        Self::new(r, dr_di)
    }

    /// Build an exponential grid
    /// `r_i = r_min (r_max / r_min)^(t^p)`, `t = i / (num_points - 1)`.
    ///
    /// # Errors
    ///
    /// Returns [`RadialGridError`] if `num_points` is below two, if `r_min`,
    /// `r_max` or `p` is not finite or violates `0 < r_min < r_max` or
    /// `p >= 1`, or if the generated grid fails [`RadialGrid::new`] validation.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenro_atomdata::RadialGrid;
    ///
    /// let grid = RadialGrid::exponential(5, 1.0, 16.0, 1.0).unwrap();
    /// assert!((grid.r()[2] - 4.0).abs() < 1e-12);
    /// ```
    pub fn exponential(
        num_points: usize,
        r_min: f64,
        r_max: f64,
        p: f64,
    ) -> Result<Self, RadialGridError> {
        Self::validate_generated(num_points, r_min, r_max, p)?;
        if r_min <= 0.0 {
            return Err(RadialGridError::InvalidParameter {
                name: "r_min",
                value: r_min,
            });
        }
        let n = num_points;
        let last = (n - 1) as f64;
        let ratio = r_max / r_min;
        let log_ratio = ratio.ln();
        let mut r = Vec::with_capacity(n);
        let mut dr_di = Vec::with_capacity(n);
        for i in 0..n {
            let t = i as f64 / last;
            let t_power = t.powf(p);
            let radius = r_min * ratio.powf(t_power);
            r.push(radius);
            dr_di.push(radius * log_ratio * p * t.powf(p - 1.0) / last);
        }
        r[0] = r_min;
        r[n - 1] = r_max;
        Self::new(r, dr_di)
    }

    /// Build a grid that is linear near the origin and exponential further
    /// out, as in SIRIUS `Radial_grid_lin_exp`.
    ///
    /// # Errors
    ///
    /// Returns [`RadialGridError`] if `num_points` is below two, if `r_min`,
    /// `r_max` or `p` is not finite or violates `0 <= r_min < r_max` or
    /// `p >= 1`, or if the generated grid fails [`RadialGrid::new`] validation.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenro_atomdata::RadialGrid;
    ///
    /// let grid = RadialGrid::linear_exponential(5, 0.0, 1.0, 1.0).unwrap();
    /// assert_eq!(grid.first(), 0.0);
    /// assert_eq!(grid.last(), 1.0);
    /// ```
    pub fn linear_exponential(
        num_points: usize,
        r_min: f64,
        r_max: f64,
        p: f64,
    ) -> Result<Self, RadialGridError> {
        Self::validate_generated(num_points, r_min, r_max, p)?;
        let n = num_points;
        let last = (n - 1) as f64;
        let beta = 1e-6 * n as f64 / (r_max - r_min);
        let a = 1.0 / (1.0_f64.exp() + beta - 1.0);
        let mut r = Vec::with_capacity(n);
        let mut dr_di = Vec::with_capacity(n);
        for i in 0..n {
            let t = i as f64 / last;
            let t_power = t.powf(p);
            let exp_t = t_power.exp();
            r.push(r_min + (r_max - r_min) * (beta * t + exp_t - 1.0) * a);
            let derivative = (r_max - r_min) * a * (beta + exp_t * p * t.powf(p - 1.0)) / last;
            dr_di.push(derivative);
        }
        r[0] = r_min;
        r[n - 1] = r_max;
        Self::new(r, dr_di)
    }

    fn validate_generated(
        num_points: usize,
        r_min: f64,
        r_max: f64,
        p: f64,
    ) -> Result<(), RadialGridError> {
        if num_points < 2 {
            return Err(RadialGridError::TooFewPoints { len: num_points });
        }
        if !r_min.is_finite() || r_min < 0.0 {
            return Err(RadialGridError::InvalidParameter {
                name: "r_min",
                value: r_min,
            });
        }
        if !r_max.is_finite() || r_max <= r_min {
            return Err(RadialGridError::InvalidParameter {
                name: "r_max",
                value: r_max,
            });
        }
        if !p.is_finite() || p < 1.0 {
            return Err(RadialGridError::InvalidParameter {
                name: "p",
                value: p,
            });
        }
        Ok(())
    }

    /// Number of grid points.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenro_atomdata::RadialGrid;
    ///
    /// let grid = RadialGrid::linear(5, 0.0, 1.0).unwrap();
    /// assert_eq!(grid.len(), 5);
    /// ```
    pub fn len(&self) -> usize {
        self.r.len()
    }

    /// True if the grid has no points (never true for a valid grid).
    ///
    /// # Examples
    ///
    /// ```
    /// use tenro_atomdata::RadialGrid;
    ///
    /// let grid = RadialGrid::linear(5, 0.0, 1.0).unwrap();
    /// assert!(!grid.is_empty());
    /// ```
    pub fn is_empty(&self) -> bool {
        self.r.is_empty()
    }

    /// The grid points `r_i`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenro_atomdata::RadialGrid;
    ///
    /// let grid = RadialGrid::linear(3, 0.0, 1.0).unwrap();
    /// assert_eq!(grid.r(), &[0.0, 0.5, 1.0]);
    /// ```
    pub fn r(&self) -> &[f64] {
        &self.r
    }

    /// The derivatives `dr/di` at the grid points.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenro_atomdata::RadialGrid;
    ///
    /// let grid = RadialGrid::linear(3, 0.0, 1.0).unwrap();
    /// assert_eq!(grid.dr_di(), &[0.5, 0.5, 0.5]);
    /// ```
    pub fn dr_di(&self) -> &[f64] {
        &self.dr_di
    }

    /// First grid point.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenro_atomdata::RadialGrid;
    ///
    /// let grid = RadialGrid::linear(5, 0.1, 1.0).unwrap();
    /// assert_eq!(grid.first(), 0.1);
    /// ```
    pub fn first(&self) -> f64 {
        self.r[0]
    }

    /// Last grid point.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenro_atomdata::RadialGrid;
    ///
    /// let grid = RadialGrid::linear(5, 0.1, 1.0).unwrap();
    /// assert_eq!(grid.last(), 1.0);
    /// ```
    pub fn last(&self) -> f64 {
        self.r[self.r.len() - 1]
    }

    /// Width `r_{i+1} - r_i` of the interval starting at point `i`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenro_atomdata::RadialGrid;
    ///
    /// let grid = RadialGrid::linear(5, 0.0, 1.0).unwrap();
    /// assert!((grid.interval(0) - 0.25).abs() < 1e-15);
    /// ```
    pub fn interval(&self, i: usize) -> f64 {
        self.r[i + 1] - self.r[i]
    }

    /// Index of the interval containing `x`, clamped to the last interval at
    /// the last grid point. Returns `None` outside the grid.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenro_atomdata::RadialGrid;
    ///
    /// let grid = RadialGrid::linear(5, 0.0, 1.0).unwrap();
    /// assert_eq!(grid.segment_index(0.3), Some(1));
    /// assert_eq!(grid.segment_index(1.0), Some(3));
    /// assert_eq!(grid.segment_index(1.1), None);
    /// ```
    pub fn segment_index(&self, x: f64) -> Option<usize> {
        let n = self.r.len();
        if x.is_nan() || x < self.r[0] || x > self.r[n - 1] {
            return None;
        }
        if x == self.r[n - 1] {
            return Some(n - 2);
        }
        let upper = self.r.partition_point(|&value| value <= x);
        Some(upper - 1)
    }

    /// Simpson weights for integration over the grid index, multiplied by
    /// `dr/di`. An even number of points uses Simpson's 3/8 rule on the last
    /// three intervals.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenro_atomdata::RadialGrid;
    ///
    /// let grid = RadialGrid::linear(5, 0.0, 1.0).unwrap();
    /// let values: Vec<f64> = grid.r().iter().map(|&r| r * r * r).collect();
    /// let integral: f64 = grid
    ///     .integration_weights()
    ///     .iter()
    ///     .zip(&values)
    ///     .map(|(w, v)| w * v)
    ///     .sum();
    /// assert!((integral - 0.25).abs() < 1e-14);
    /// ```
    pub fn integration_weights(&self) -> Vec<f64> {
        let n = self.len();
        self.dr_di
            .iter()
            .enumerate()
            .map(|(i, &derivative)| simpson_index_weight(n, i) * derivative)
            .collect()
    }

    /// Integrate the first `count` samples of `values` over `r`, using the
    /// stored `dr/di` and the composite Simpson rule for a grid of `count`
    /// points. Used for one-center integrals that stop at a cutoff index.
    pub(crate) fn integrate_prefix(&self, values: &[f64], count: usize) -> f64 {
        debug_assert_eq!(values.len(), self.len());
        let count = count.min(values.len()).min(self.len());
        if count < 2 {
            return 0.0;
        }
        let mut sum = 0.0;
        for (index, (&value, &derivative)) in values.iter().zip(&self.dr_di).take(count).enumerate()
        {
            sum += value * simpson_index_weight(count, index) * derivative;
        }
        sum
    }

    /// Integrate samples `values` at the grid points over `r`, using the
    /// stored `dr/di` (composite Simpson rule on the index variable).
    ///
    /// # Errors
    ///
    /// Returns [`RadialGridError::ValuesLengthMismatch`] if `values` does not
    /// have one entry per grid point.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenro_atomdata::RadialGrid;
    ///
    /// let grid = RadialGrid::linear(5, 0.0, 1.0).unwrap();
    /// let values: Vec<f64> = grid.r().iter().map(|&r| r * r).collect();
    /// let integral = grid.integrate(&values).unwrap();
    /// assert!((integral - 1.0 / 3.0).abs() < 1e-13);
    /// ```
    pub fn integrate(&self, values: &[f64]) -> Result<f64, RadialGridError> {
        let n = self.len();
        if values.len() != n {
            return Err(RadialGridError::ValuesLengthMismatch {
                values: values.len(),
                grid: n,
            });
        }
        let mut sum = 0.0;
        for (i, (&value, &derivative)) in values.iter().zip(&self.dr_di).enumerate() {
            let weight = simpson_index_weight(n, i) * derivative;
            sum += value * weight;
        }
        Ok(sum)
    }
}

/// Weight of grid point `i` for composite Simpson integration over the index
/// variable, without the `dr/di` factor.
fn simpson_index_weight(n: usize, i: usize) -> f64 {
    match n {
        0 | 1 => 0.0,
        2 => 0.5,
        3 => {
            if i == 1 {
                4.0 / 3.0
            } else {
                1.0 / 3.0
            }
        }
        _ if n % 2 == 1 => {
            if i == 0 || i == n - 1 {
                1.0 / 3.0
            } else if i % 2 == 1 {
                4.0 / 3.0
            } else {
                2.0 / 3.0
            }
        }
        _ if n == 4 => {
            if i == 0 || i == 3 {
                3.0 / 8.0
            } else {
                9.0 / 8.0
            }
        }
        _ => {
            let last = n - 4;
            let mut weight = if i <= last {
                if i == 0 || i == last {
                    1.0 / 3.0
                } else if i % 2 == 1 {
                    4.0 / 3.0
                } else {
                    2.0 / 3.0
                }
            } else {
                0.0
            };
            if i == n - 4 {
                weight += 3.0 / 8.0;
            } else if i == n - 3 || i == n - 2 {
                weight += 9.0 / 8.0;
            } else if i == n - 1 {
                weight += 3.0 / 8.0;
            }
            weight
        }
    }
}
