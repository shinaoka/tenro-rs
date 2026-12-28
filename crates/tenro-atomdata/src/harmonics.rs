//! Real spherical harmonics in the ordering of the book's PAO chapter, with
//! Cartesian gradients.
//!
//! Portions derived from SIRIUS `src/core/sf/specfunc.hpp` and
//! `src/core/sht/sht.cpp` at commit
//! 035af6f177f761aa2eb9fdb94b30921f9c0a6b2e, reordered and extended for the
//! book's real harmonics and pole-safe Cartesian gradients.
//! Copyright (c), ETH Zurich. All rights reserved.
//!
//! Portions also derived from shinaoka/sphaira-rs
//! `crates/sphaira-atomdata/src/ylm/mod.rs` at commit
//! 8daaddca4d00e7e6a52b92b50c5eb8bfc1011f4d.
//! Copyright (c) 2026 Hiroshi Shinaoka and contributors.
//! Licensed under MIT OR Apache-2.0.
//! SPDX-License-Identifier: BSD-3-Clause AND MIT

use std::f64::consts::PI;
use std::fmt;

/// Largest angular momentum supported by the harmonic evaluators.
pub const MAX_HARMONIC_L: usize = 8;

const INV_SQRT_4PI: f64 = 0.282_094_791_773_878_14;

/// Kind of a real spherical-harmonic component.
///
/// # Examples
///
/// ```
/// use tenro_atomdata::{HarmonicKind, component_at};
///
/// let component = component_at(1, 0).unwrap();
/// assert_eq!(component.kind, HarmonicKind::Cos);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HarmonicKind {
    /// `m = 0`.
    Zero,
    /// Proportional to `cos(m phi)`.
    Cos,
    /// Proportional to `sin(m phi)`.
    Sin,
}

/// `(|m|, kind)` of one component of a real spherical-harmonic shell.
///
/// # Examples
///
/// ```
/// use tenro_atomdata::{HarmonicComponent, HarmonicKind, component_at};
///
/// let component = component_at(2, 1).unwrap();
/// assert_eq!(
///     component,
///     HarmonicComponent {
///         m: 2,
///         kind: HarmonicKind::Cos
///     }
/// );
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HarmonicComponent {
    /// Absolute magnetic quantum number.
    pub m: usize,
    /// Cosine, sine or `m = 0`.
    pub kind: HarmonicKind,
}

/// Error returned while evaluating real spherical harmonics or their products
/// with a radial factor.
///
/// # Examples
///
/// ```
/// use tenro_atomdata::{HarmonicError, real_harmonics};
///
/// let error = real_harmonics(9, [1.0, 0.0, 0.0]).unwrap_err();
/// assert_eq!(error, HarmonicError::UnsupportedL { l: 9, max: 8 });
/// ```
#[derive(Clone, Debug, PartialEq)]
pub enum HarmonicError {
    /// Angular momentum is above [`MAX_HARMONIC_L`].
    UnsupportedL {
        /// Requested angular momentum.
        l: usize,
        /// Supported maximum.
        max: usize,
    },
    /// A component index is outside `0..2l+1`.
    InvalidComponent {
        /// Angular momentum.
        l: usize,
        /// Requested component index.
        mu: usize,
    },
    /// A direction or position vector is zero, where the harmonic is undefined.
    ZeroVector,
    /// An input coordinate or radial factor is not finite.
    NonFiniteInput {
        /// Index of the offending value.
        index: usize,
    },
    /// The output value buffer does not have `2l+1` entries.
    ValuesLengthMismatch {
        /// Required length.
        expected: usize,
        /// Supplied length.
        actual: usize,
    },
    /// The output gradient buffer does not have `2l+1` entries.
    GradientsLengthMismatch {
        /// Required length.
        expected: usize,
        /// Supplied length.
        actual: usize,
    },
}

impl fmt::Display for HarmonicError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedL { l, max } => {
                write!(
                    f,
                    "real spherical harmonics support l <= {max}, got l = {l}"
                )
            }
            Self::InvalidComponent { l, mu } => {
                write!(f, "component {mu} is outside 0..{} for l = {l}", 2 * l + 1)
            }
            Self::ZeroVector => write!(
                f,
                "real spherical harmonics are undefined at the zero vector"
            ),
            Self::NonFiniteInput { index } => {
                write!(f, "input value at index {index} is not finite")
            }
            Self::ValuesLengthMismatch { expected, actual } => {
                write!(f, "value buffer has {actual} entries, expected {expected}")
            }
            Self::GradientsLengthMismatch { expected, actual } => {
                write!(
                    f,
                    "gradient buffer has {actual} entries, expected {expected}"
                )
            }
        }
    }
}

impl std::error::Error for HarmonicError {}

/// Component `(m, kind)` at index `mu` for angular momentum `l`.
///
/// The ordering follows the book's PAO chapter: `l = 0` is `1`; `l = 1` is
/// `x, y, z`; `l = 2` is `3z^2-1, x^2-y^2, xy, xz, yz`; and `l >= 3` is
/// `m = 0, cos phi, sin phi, ..., cos l phi, sin l phi`.
///
/// # Errors
///
/// Returns [`HarmonicError::UnsupportedL`] if `l > MAX_HARMONIC_L` and
/// [`HarmonicError::InvalidComponent`] if `mu >= 2l+1`.
///
/// # Examples
///
/// ```
/// use tenro_atomdata::{HarmonicKind, component_at};
///
/// let c = component_at(1, 0).unwrap();
/// assert_eq!((c.m, c.kind), (1, HarmonicKind::Cos));
/// let d = component_at(2, 1).unwrap();
/// assert_eq!((d.m, d.kind), (2, HarmonicKind::Cos));
/// ```
pub fn component_at(l: usize, mu: usize) -> Result<HarmonicComponent, HarmonicError> {
    validate_l(l)?;
    if mu > 2 * l {
        return Err(HarmonicError::InvalidComponent { l, mu });
    }
    Ok(component_at_unchecked(l, mu))
}

/// Component ordering of shell `l`, with `2l+1` entries.
///
/// # Errors
///
/// Returns [`HarmonicError::UnsupportedL`] if `l > MAX_HARMONIC_L`.
///
/// # Examples
///
/// ```
/// use tenro_atomdata::{HarmonicKind, component_order};
///
/// let order = component_order(2).unwrap();
/// assert_eq!(order.len(), 5);
/// assert_eq!((order[0].m, order[0].kind), (0, HarmonicKind::Zero));
/// assert_eq!((order[1].m, order[1].kind), (2, HarmonicKind::Cos));
/// ```
pub fn component_order(l: usize) -> Result<Vec<HarmonicComponent>, HarmonicError> {
    validate_l(l)?;
    Ok(component_order_unchecked(l))
}

pub(crate) fn component_order_unchecked(l: usize) -> Vec<HarmonicComponent> {
    (0..=2 * l)
        .map(|mu| component_at_unchecked(l, mu))
        .collect()
}

fn validate_l(l: usize) -> Result<(), HarmonicError> {
    if l > MAX_HARMONIC_L {
        return Err(HarmonicError::UnsupportedL {
            l,
            max: MAX_HARMONIC_L,
        });
    }
    Ok(())
}

fn component_at_unchecked(l: usize, mu: usize) -> HarmonicComponent {
    match l {
        0 => HarmonicComponent {
            m: 0,
            kind: HarmonicKind::Zero,
        },
        1 => match mu {
            0 => HarmonicComponent {
                m: 1,
                kind: HarmonicKind::Cos,
            },
            1 => HarmonicComponent {
                m: 1,
                kind: HarmonicKind::Sin,
            },
            _ => HarmonicComponent {
                m: 0,
                kind: HarmonicKind::Zero,
            },
        },
        2 => match mu {
            0 => HarmonicComponent {
                m: 0,
                kind: HarmonicKind::Zero,
            },
            1 => HarmonicComponent {
                m: 2,
                kind: HarmonicKind::Cos,
            },
            2 => HarmonicComponent {
                m: 2,
                kind: HarmonicKind::Sin,
            },
            3 => HarmonicComponent {
                m: 1,
                kind: HarmonicKind::Cos,
            },
            _ => HarmonicComponent {
                m: 1,
                kind: HarmonicKind::Sin,
            },
        },
        _ => {
            if mu == 0 {
                HarmonicComponent {
                    m: 0,
                    kind: HarmonicKind::Zero,
                }
            } else if mu % 2 == 1 {
                HarmonicComponent {
                    m: mu.div_ceil(2),
                    kind: HarmonicKind::Cos,
                }
            } else {
                HarmonicComponent {
                    m: mu / 2,
                    kind: HarmonicKind::Sin,
                }
            }
        }
    }
}

/// `Q_l^m(z) = d^m P_l(z) / dz^m` for the unnormalised Legendre polynomial.
fn legendre_deriv(l: usize, m: usize, z: f64) -> f64 {
    if m > l {
        return 0.0;
    }
    let mut q_mm = 1.0;
    for k in 1..=m {
        q_mm *= (2 * k - 1) as f64;
    }
    if l == m {
        return q_mm;
    }
    let mut prev = q_mm;
    let mut cur = (2 * m + 1) as f64 * z * q_mm;
    for ll in m + 2..=l {
        let next = ((2 * ll - 1) as f64 * z * cur - (ll + m - 1) as f64 * prev) / (ll - m) as f64;
        prev = cur;
        cur = next;
    }
    cur
}

/// Normalisation `N_lm` so that `S_lm = N_lm Q_l^m(z) {1, Re, Im}(x+iy)^m`
/// is orthonormal on the unit sphere.
fn norm(l: usize, m: usize) -> f64 {
    if m == 0 {
        return ((2 * l + 1) as f64 / (4.0 * PI)).sqrt();
    }
    let mut ratio = 1.0;
    for k in l - m + 1..=l + m {
        ratio /= k as f64;
    }
    ((2 * l + 1) as f64 / (2.0 * PI) * ratio).sqrt()
}

/// Writes values (and optionally gradients with respect to the unit vector `u`)
/// of `S_{l,mu}(u)` into caller-provided slices.
fn core_into(l: usize, u: [f64; 3], values: &mut [f64], mut gradients: Option<&mut [[f64; 3]]>) {
    let [x, y, z] = u;
    for (mu, value) in values.iter_mut().enumerate() {
        let component = component_at_unchecked(l, mu);
        let m = component.m;
        let mut c = 1.0;
        let mut s = 0.0;
        let mut c_prev = 0.0;
        let mut s_prev = 0.0;
        for _ in 0..m {
            c_prev = c;
            s_prev = s;
            let next_c = x * c - y * s;
            let next_s = x * s + y * c;
            c = next_c;
            s = next_s;
        }
        let n = norm(l, m);
        let q = legendre_deriv(l, m, z);
        let (angular, dangular_dx, dangular_dy) = match component.kind {
            HarmonicKind::Zero => (1.0, 0.0, 0.0),
            HarmonicKind::Cos => (c, m as f64 * c_prev, -(m as f64) * s_prev),
            HarmonicKind::Sin => (s, m as f64 * s_prev, m as f64 * c_prev),
        };
        *value = n * q * angular;
        if let Some(ref mut g) = gradients {
            let dq = legendre_deriv(l, m + 1, z);
            g[mu] = [n * q * dangular_dx, n * q * dangular_dy, n * dq * angular];
        }
    }
}

fn validate_position(position: [f64; 3]) -> Result<(), HarmonicError> {
    for (index, value) in position.iter().enumerate() {
        if !value.is_finite() {
            return Err(HarmonicError::NonFiniteInput { index });
        }
    }
    Ok(())
}

fn normalize_position(position: [f64; 3]) -> Result<([f64; 3], f64, f64), HarmonicError> {
    validate_position(position)?;
    let max_abs = position[0]
        .abs()
        .max(position[1].abs())
        .max(position[2].abs());
    if max_abs == 0.0 {
        return Err(HarmonicError::ZeroVector);
    }
    let scaled = [
        position[0] / max_abs,
        position[1] / max_abs,
        position[2] / max_abs,
    ];
    let scaled_radius = scaled[0].hypot(scaled[1]).hypot(scaled[2]);
    let unit = [
        scaled[0] / scaled_radius,
        scaled[1] / scaled_radius,
        scaled[2] / scaled_radius,
    ];
    Ok((unit, scaled_radius, max_abs))
}

/// Writes `S_{l,mu}(direction)` for `mu = 0..2l+1` into `out`.
///
/// `direction` need not be normalised; it must be nonzero and finite. The
/// values are polynomials in the unit vector, so there is no division by
/// `sin(theta)` and the evaluation is stable at both poles.
///
/// # Errors
///
/// Returns [`HarmonicError::UnsupportedL`] if `l > MAX_HARMONIC_L`,
/// [`HarmonicError::ValuesLengthMismatch`] if `out.len() != 2l+1`,
/// [`HarmonicError::NonFiniteInput`] for a non-finite component, and
/// [`HarmonicError::ZeroVector`] for the zero vector.
///
/// # Examples
///
/// ```
/// use tenro_atomdata::real_harmonics_into;
///
/// let mut y = [0.0; 3];
/// real_harmonics_into(1, [0.0, 0.0, 2.0], &mut y).unwrap();
/// assert!(y[0].abs() < 1e-15 && y[1].abs() < 1e-15);
/// assert!((y[2] - (3.0 / (4.0 * std::f64::consts::PI)).sqrt()).abs() < 1e-15);
/// ```
pub fn real_harmonics_into(
    l: usize,
    direction: [f64; 3],
    out: &mut [f64],
) -> Result<(), HarmonicError> {
    validate_l(l)?;
    let expected = 2 * l + 1;
    if out.len() != expected {
        return Err(HarmonicError::ValuesLengthMismatch {
            expected,
            actual: out.len(),
        });
    }
    let (u, _, _) = normalize_position(direction)?;
    core_into(l, u, out, None);
    Ok(())
}

/// Allocates and returns `S_{l,mu}(direction)` for `mu = 0..2l+1`.
///
/// # Errors
///
/// Same as [`real_harmonics_into`].
///
/// # Examples
///
/// ```
/// use tenro_atomdata::real_harmonics;
///
/// let p = real_harmonics(1, [0.0, 0.0, 1.0]).unwrap();
/// assert!((p[2] - (3.0 / (4.0 * std::f64::consts::PI)).sqrt()).abs() < 1e-15);
/// ```
pub fn real_harmonics(l: usize, direction: [f64; 3]) -> Result<Vec<f64>, HarmonicError> {
    validate_l(l)?;
    let mut out = vec![0.0; 2 * l + 1];
    real_harmonics_into(l, direction, &mut out)?;
    Ok(out)
}

/// Writes values and Cartesian gradients of `S_{l,mu}(r / |r|)` into
/// caller-provided slices.
///
/// The gradient is with respect to the Cartesian vector `r`, is tangential and
/// scales as `1/|r|`, and is evaluated without `1/sin(theta)` terms. `r` must
/// be nonzero.
///
/// # Errors
///
/// Returns [`HarmonicError::UnsupportedL`] if `l > MAX_HARMONIC_L`,
/// [`HarmonicError::ValuesLengthMismatch`] or
/// [`HarmonicError::GradientsLengthMismatch`] for wrong buffer lengths,
/// [`HarmonicError::NonFiniteInput`] for a non-finite coordinate, and
/// [`HarmonicError::ZeroVector`] for `r = 0`.
///
/// # Examples
///
/// ```
/// use tenro_atomdata::real_harmonics_with_gradients_into;
///
/// let mut values = [0.0; 3];
/// let mut grads = [[0.0; 3]; 3];
/// real_harmonics_with_gradients_into(1, [0.0, 0.0, 1.0], &mut values, &mut grads).unwrap();
/// let c = (3.0 / (4.0 * std::f64::consts::PI)).sqrt();
/// assert!((grads[0][0] - c).abs() < 1e-15);
/// ```
pub fn real_harmonics_with_gradients_into(
    l: usize,
    position: [f64; 3],
    values: &mut [f64],
    gradients: &mut [[f64; 3]],
) -> Result<(), HarmonicError> {
    validate_l(l)?;
    let expected = 2 * l + 1;
    if values.len() != expected {
        return Err(HarmonicError::ValuesLengthMismatch {
            expected,
            actual: values.len(),
        });
    }
    if gradients.len() != expected {
        return Err(HarmonicError::GradientsLengthMismatch {
            expected,
            actual: gradients.len(),
        });
    }
    let (u, scaled_radius, max_abs) = normalize_position(position)?;
    core_into(l, u, values, Some(gradients));
    for g in gradients.iter_mut() {
        // (u x g) x u avoids the cancellation of g - (g . u) u near an axis,
        // where u's largest component rounds to 1 and the small tangential
        // component would otherwise be lost.
        let cross = [
            u[1] * g[2] - u[2] * g[1],
            u[2] * g[0] - u[0] * g[2],
            u[0] * g[1] - u[1] * g[0],
        ];
        let projected = [
            cross[1] * u[2] - cross[2] * u[1],
            cross[2] * u[0] - cross[0] * u[2],
            cross[0] * u[1] - cross[1] * u[0],
        ];
        *g = [
            projected[0] / scaled_radius / max_abs,
            projected[1] / scaled_radius / max_abs,
            projected[2] / scaled_radius / max_abs,
        ];
    }
    Ok(())
}

/// Allocates and returns values and Cartesian gradients of
/// `S_{l,mu}(r / |r|)`.
///
/// # Errors
///
/// Same as [`real_harmonics_with_gradients_into`].
///
/// # Examples
///
/// ```
/// use tenro_atomdata::real_harmonics_with_gradients;
///
/// let (values, gradients) = real_harmonics_with_gradients(1, [1.0, 0.0, 0.0]).unwrap();
/// let c = (3.0 / (4.0 * std::f64::consts::PI)).sqrt();
/// assert!((values[0] - c).abs() < 1e-15);
/// assert!(gradients[0][1].abs() < 1e-15);
/// ```
pub fn real_harmonics_with_gradients(
    l: usize,
    position: [f64; 3],
) -> Result<(Vec<f64>, Vec<[f64; 3]>), HarmonicError> {
    validate_l(l)?;
    let mut values = vec![0.0; 2 * l + 1];
    let mut gradients = vec![[0.0; 3]; 2 * l + 1];
    real_harmonics_with_gradients_into(l, position, &mut values, &mut gradients)?;
    Ok((values, gradients))
}

/// Writes the regular solid harmonics `r^l S_{l,mu}(r / |r|)` into `out`.
///
/// The result is a homogeneous polynomial of degree `l` in `(x, y, z)` and is
/// defined at `r = 0`: for `l = 0` it is `1 / sqrt(4 pi)`, and for `l > 0` it
/// is zero. This is the limit at the origin used for products of a radial
/// function behaving as `r^l` and a harmonic.
///
/// # Errors
///
/// Returns [`HarmonicError::UnsupportedL`] if `l > MAX_HARMONIC_L`,
/// [`HarmonicError::ValuesLengthMismatch`] if `out.len() != 2l+1`, and
/// [`HarmonicError::NonFiniteInput`] for a non-finite coordinate.
///
/// # Examples
///
/// ```
/// use tenro_atomdata::solid_harmonics_into;
///
/// let mut s = [0.0; 3];
/// solid_harmonics_into(1, [1.0, 0.0, 0.0], &mut s).unwrap();
/// let c = (3.0 / (4.0 * std::f64::consts::PI)).sqrt();
/// assert!((s[0] - c).abs() < 1e-15);
/// solid_harmonics_into(1, [0.0, 0.0, 0.0], &mut s).unwrap();
/// assert_eq!(s, [0.0; 3]);
/// ```
pub fn solid_harmonics_into(
    l: usize,
    position: [f64; 3],
    out: &mut [f64],
) -> Result<(), HarmonicError> {
    validate_l(l)?;
    let expected = 2 * l + 1;
    if out.len() != expected {
        return Err(HarmonicError::ValuesLengthMismatch {
            expected,
            actual: out.len(),
        });
    }
    validate_position(position)?;
    let max_abs = position[0]
        .abs()
        .max(position[1].abs())
        .max(position[2].abs());
    if max_abs == 0.0 {
        out.fill(0.0);
        if l == 0 {
            out[0] = INV_SQRT_4PI;
        }
        return Ok(());
    }
    let scaled = [
        position[0] / max_abs,
        position[1] / max_abs,
        position[2] / max_abs,
    ];
    let scaled_radius = scaled[0].hypot(scaled[1]).hypot(scaled[2]);
    let unit = [
        scaled[0] / scaled_radius,
        scaled[1] / scaled_radius,
        scaled[2] / scaled_radius,
    ];
    core_into(l, unit, out, None);
    for value in out.iter_mut() {
        if *value == 0.0 {
            continue;
        }
        for _ in 0..l {
            *value *= scaled_radius;
        }
        for _ in 0..l {
            *value *= max_abs;
        }
    }
    Ok(())
}

/// Writes `R(r) S_{l,mu}(r / |r|)` into `out`, where `R(r) = r^l g(r)` and
/// `g` is the supplied finite `radial_over_r_l` value.
///
/// This is the product of a radial factor with a harmonic for which the origin
/// limit is well defined: at `r = 0` the output is zero for `l > 0`, and
/// `g(0) / sqrt(4 pi)` for `l = 0`.
///
/// # Errors
///
/// Returns [`HarmonicError::UnsupportedL`] if `l > MAX_HARMONIC_L`,
/// [`HarmonicError::ValuesLengthMismatch`] if `out.len() != 2l+1`,
/// [`HarmonicError::NonFiniteInput`] for a non-finite coordinate or radial
/// factor.
///
/// # Examples
///
/// ```
/// use tenro_atomdata::radial_harmonic_into;
///
/// let mut out = [0.0; 1];
/// radial_harmonic_into(0, [0.0, 0.0, 0.0], 2.0, &mut out).unwrap();
/// assert!((out[0] - 2.0 / (4.0 * std::f64::consts::PI).sqrt()).abs() < 1e-15);
/// ```
pub fn radial_harmonic_into(
    l: usize,
    position: [f64; 3],
    radial_over_r_l: f64,
    out: &mut [f64],
) -> Result<(), HarmonicError> {
    if !radial_over_r_l.is_finite() {
        return Err(HarmonicError::NonFiniteInput { index: 0 });
    }
    validate_l(l)?;
    let expected = 2 * l + 1;
    if out.len() != expected {
        return Err(HarmonicError::ValuesLengthMismatch {
            expected,
            actual: out.len(),
        });
    }
    validate_position(position)?;
    let max_abs = position[0]
        .abs()
        .max(position[1].abs())
        .max(position[2].abs());
    if max_abs == 0.0 {
        out.fill(0.0);
        if l == 0 {
            out[0] = radial_over_r_l * INV_SQRT_4PI;
        }
        return Ok(());
    }
    let scaled = [
        position[0] / max_abs,
        position[1] / max_abs,
        position[2] / max_abs,
    ];
    let scaled_radius = scaled[0].hypot(scaled[1]).hypot(scaled[2]);
    let unit = [
        scaled[0] / scaled_radius,
        scaled[1] / scaled_radius,
        scaled[2] / scaled_radius,
    ];
    core_into(l, unit, out, None);
    for value in out.iter_mut() {
        if *value != 0.0 {
            *value = scale_radial_value(*value, radial_over_r_l, max_abs, scaled_radius, l);
        }
    }
    Ok(())
}

/// Splits a finite nonzero `x` into `(m, e)` with `x = m * 2^e` and
/// `|m| in [1, 2)`.
fn split_f64(x: f64) -> (f64, i32) {
    debug_assert!(x.is_finite() && x != 0.0);
    let bits = x.to_bits();
    let sign = bits & (1u64 << 63);
    let abs_bits = bits & !(1u64 << 63);
    let exponent_field = ((abs_bits >> 52) & 0x7ff) as i32;
    if exponent_field == 0 {
        let scaled = f64::from_bits(abs_bits) * 18_014_398_509_481_984.0;
        let (mantissa, exponent) = split_f64(scaled);
        return (mantissa.copysign(x), exponent - 54);
    }
    let exponent = exponent_field - 1023;
    let mantissa_bits = sign | (abs_bits & 0x000f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000;
    (f64::from_bits(mantissa_bits), exponent)
}

/// Computes `value * radial * (max_abs * scaled_radius)^l` by tracking binary
/// exponents, so neither an overflowing `r^l` nor an underflowing product
/// destroys the result when the factors cancel.
fn scale_radial_value(value: f64, radial: f64, max_abs: f64, scaled_radius: f64, l: usize) -> f64 {
    if value == 0.0 || radial == 0.0 {
        return 0.0;
    }
    let (mv, ev) = split_f64(value);
    let (mg, eg) = split_f64(radial);
    let (ma, ea) = split_f64(max_abs);
    let (mr, er) = split_f64(scaled_radius);
    let pair = ma * mr;
    let mut mantissa = mv * mg;
    for _ in 0..l {
        mantissa *= pair;
    }
    let mut exponent = ev + eg + l as i32 * (ea + er);
    let (normalized, extra) = split_f64(mantissa);
    let mantissa = normalized;
    exponent += extra;
    if exponent > 1023 {
        return mantissa.signum() * f64::INFINITY;
    }
    if exponent < -1074 {
        return 0.0 * mantissa.signum();
    }
    if exponent >= -1022 {
        mantissa * 2f64.powi(exponent)
    } else {
        (mantissa * 2f64.powi(exponent + 54)) * 2f64.powi(-54)
    }
}
