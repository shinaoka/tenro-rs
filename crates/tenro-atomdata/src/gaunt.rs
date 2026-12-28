//! Sparse real Gaunt coefficients `G(l1 mu1, l2 mu2, L lambda)`.
//!
//! The coefficients are computed from Racah's finite sum for the Wigner 3j
//! symbols (DLMF 34.3.10), transformed to the book's real harmonics. The sparse
//! storage follows SIRIUS `src/core/sht/gaunt.hpp` at commit
//! 035af6f177f761aa2eb9fdb94b30921f9c0a6b2e; the GSL-based `gaunt_yyy` of
//! SIRIUS is not used.
//! Copyright (c), ETH Zurich. All rights reserved.
//!
//! Portions also derived from shinaoka/sphaira-rs
//! `crates/sphaira-twocenter/src/gaunt.rs` at commit
//! 8daaddca4d00e7e6a52b92b50c5eb8bfc1011f4d.
//! Copyright (c) 2026 Hiroshi Shinaoka and contributors.
//! Licensed under MIT OR Apache-2.0.
//! SPDX-License-Identifier: BSD-3-Clause AND MIT

use std::f64::consts::{FRAC_1_SQRT_2, PI};
use std::fmt;

use crate::harmonics::{HarmonicKind, MAX_HARMONIC_L, component_order_unchecked};

/// One nonzero entry of the real Gaunt tensor for a fixed `(l1, l2, L)`.
///
/// # Examples
///
/// ```
/// use tenro_atomdata::GauntTable;
///
/// let table = GauntTable::new(1, 1).unwrap();
/// let entry = table.entries(1, 1, 0).unwrap()[0];
/// assert_eq!((entry.mu1, entry.mu2, entry.lambda), (0, 0, 0));
/// assert!(entry.coeff > 0.0);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GauntEntry {
    /// Component index `0..2*l1+1` of the first harmonic.
    pub mu1: usize,
    /// Component index `0..2*l2+1` of the second harmonic.
    pub mu2: usize,
    /// Component index `0..2*L+1` of the third harmonic.
    pub lambda: usize,
    /// `∫ dΩ S_{l1,mu1} S_{l2,mu2} S_{L,lambda}`.
    pub coeff: f64,
}

/// Error returned by the sparse real Gaunt table.
///
/// # Examples
///
/// ```
/// use tenro_atomdata::{GauntError, GauntTable};
///
/// let error = GauntTable::new(9, 0).unwrap_err();
/// assert!(matches!(error, GauntError::UnsupportedL { l: 9, max: 8 }));
/// ```
#[derive(Clone, Debug, PartialEq)]
pub enum GauntError {
    /// A requested angular momentum is above the supported maximum.
    UnsupportedL {
        /// Requested angular momentum.
        l: usize,
        /// Supported maximum.
        max: usize,
    },
    /// A query is outside the range built into the table.
    OutOfRange {
        /// First angular momentum.
        l1: usize,
        /// Second angular momentum.
        l2: usize,
        /// Maximum first angular momentum of the table.
        l1_max: usize,
        /// Maximum second angular momentum of the table.
        l2_max: usize,
    },
    /// A component index is outside its shell.
    InvalidComponent {
        /// Angular momentum of the shell.
        l: usize,
        /// Requested component index.
        index: usize,
        /// Required number of components.
        expected: usize,
    },
}

impl fmt::Display for GauntError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedL { l, max } => {
                write!(f, "real Gaunt coefficients support l <= {max}, got l = {l}")
            }
            Self::OutOfRange {
                l1,
                l2,
                l1_max,
                l2_max,
            } => write!(
                f,
                "Gaunt query ({l1}, {l2}) is outside the table range l1 <= {l1_max}, l2 <= {l2_max}"
            ),
            Self::InvalidComponent { l, index, expected } => {
                write!(f, "component {index} is outside 0..{expected} for l = {l}")
            }
        }
    }
}

impl std::error::Error for GauntError {}

/// Sparse table of real Gaunt coefficients
/// `G(l1 mu1, l2 mu2, L lambda) = ∫ dΩ S_{l1,mu1} S_{l2,mu2} S_{L,lambda}`.
///
/// The table covers `0 <= l1 <= l1_max`, `0 <= l2 <= l2_max`, and all allowed
/// `L` with `|l1 - l2| <= L <= l1 + l2` and `l1 + l2 + L` even.
///
/// # Examples
///
/// ```
/// use tenro_atomdata::GauntTable;
///
/// let table = GauntTable::new(2, 2).unwrap();
/// let entries = table.entries(1, 1, 0).unwrap();
/// assert_eq!(entries.len(), 3);
/// let inv_sqrt_4pi = 1.0 / (4.0 * std::f64::consts::PI).sqrt();
/// for e in entries {
///     assert_eq!(e.mu1, e.mu2);
///     assert!((e.coeff - inv_sqrt_4pi).abs() < 1e-14);
/// }
/// ```
#[derive(Clone, Debug)]
pub struct GauntTable {
    l1_max: usize,
    l2_max: usize,
    blocks: Vec<Vec<(usize, Vec<GauntEntry>)>>,
}

impl GauntTable {
    /// Builds all nonzero real Gaunt coefficients for `0 <= l1 <= l1_max`,
    /// `0 <= l2 <= l2_max`.
    ///
    /// # Errors
    ///
    /// Returns [`GauntError::UnsupportedL`] if `l1_max` or `l2_max` exceeds
    /// [`MAX_HARMONIC_L`].
    ///
    /// # Examples
    ///
    /// ```
    /// use tenro_atomdata::GauntTable;
    ///
    /// let table = GauntTable::new(2, 1).unwrap();
    /// assert_eq!((table.l1_max(), table.l2_max()), (2, 1));
    /// ```
    pub fn new(l1_max: usize, l2_max: usize) -> Result<Self, GauntError> {
        for l in [l1_max, l2_max] {
            if l > MAX_HARMONIC_L {
                return Err(GauntError::UnsupportedL {
                    l,
                    max: MAX_HARMONIC_L,
                });
            }
        }
        let max_l = l1_max + l2_max;
        let ln_fact = precompute_ln_factorials(2 * max_l + 2);
        let transforms: Vec<ComplexRows> = (0..=max_l).map(real_from_complex_rows).collect();

        let stride = l2_max + 1;
        let mut blocks = Vec::with_capacity((l1_max + 1) * stride);
        for l1 in 0..=l1_max {
            for l2 in 0..=l2_max {
                let mut l_list = Vec::new();
                let mut big_l = l1.abs_diff(l2);
                while big_l <= l1 + l2 {
                    let entries = compute_real_gaunt_block(
                        l1,
                        l2,
                        big_l,
                        &transforms[l1],
                        &transforms[l2],
                        &transforms[big_l],
                        &ln_fact,
                    );
                    l_list.push((big_l, entries));
                    big_l += 2;
                }
                blocks.push(l_list);
            }
        }
        Ok(Self {
            l1_max,
            l2_max,
            blocks,
        })
    }

    /// Maximum `l1` covered by this table.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenro_atomdata::GauntTable;
    ///
    /// let table = GauntTable::new(3, 2).unwrap();
    /// assert_eq!(table.l1_max(), 3);
    /// ```
    pub fn l1_max(&self) -> usize {
        self.l1_max
    }

    /// Maximum `l2` covered by this table.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenro_atomdata::GauntTable;
    ///
    /// let table = GauntTable::new(3, 2).unwrap();
    /// assert_eq!(table.l2_max(), 2);
    /// ```
    pub fn l2_max(&self) -> usize {
        self.l2_max
    }

    /// All `(L, entries)` pairs for `(l1, l2)`, ordered by increasing `L`.
    ///
    /// # Errors
    ///
    /// Returns [`GauntError::OutOfRange`] if `l1` or `l2` is outside the
    /// range built into the table.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenro_atomdata::GauntTable;
    ///
    /// let table = GauntTable::new(1, 1).unwrap();
    /// let blocks = table.l_blocks(1, 1).unwrap();
    /// assert_eq!(blocks.iter().map(|(l, _)| *l).collect::<Vec<_>>(), vec![0, 2]);
    /// ```
    pub fn l_blocks(
        &self,
        l1: usize,
        l2: usize,
    ) -> Result<&[(usize, Vec<GauntEntry>)], GauntError> {
        self.check_query(l1, l2)?;
        Ok(&self.blocks[l1 * (self.l2_max + 1) + l2])
    }

    /// Nonzero entries for a specific `(l1, l2, L)` triple.
    ///
    /// Returns an empty slice when the triangle or parity selection rule
    /// forbids the triple.
    ///
    /// # Errors
    ///
    /// Returns [`GauntError::OutOfRange`] if `l1` or `l2` is outside the
    /// range built into the table.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenro_atomdata::GauntTable;
    ///
    /// let table = GauntTable::new(2, 2).unwrap();
    /// assert!(table.entries(1, 1, 1).unwrap().is_empty());
    /// assert!(!table.entries(1, 1, 2).unwrap().is_empty());
    /// ```
    pub fn entries(&self, l1: usize, l2: usize, big_l: usize) -> Result<&[GauntEntry], GauntError> {
        self.check_query(l1, l2)?;
        let l_min = l1.abs_diff(l2);
        if big_l < l_min || big_l > l1 + l2 || !(l1 + l2 + big_l).is_multiple_of(2) {
            return Ok(&[]);
        }
        let index = (big_l - l_min) / 2;
        Ok(&self.blocks[l1 * (self.l2_max + 1) + l2][index].1)
    }

    /// Value of one real Gaunt coefficient, or zero if the triple is forbidden
    /// or the entry is below the sparse storage threshold.
    ///
    /// # Errors
    ///
    /// Returns [`GauntError::OutOfRange`] if `l1` or `l2` is outside the
    /// range built into the table, and [`GauntError::InvalidComponent`] if
    /// `mu1`, `mu2` or `lambda` is outside its shell.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenro_atomdata::GauntTable;
    ///
    /// let table = GauntTable::new(1, 1).unwrap();
    /// let value = table.coefficient(1, 2, 1, 2, 0, 0).unwrap();
    /// assert!((value - 1.0 / (4.0 * std::f64::consts::PI).sqrt()).abs() < 1e-14);
    /// ```
    pub fn coefficient(
        &self,
        l1: usize,
        mu1: usize,
        l2: usize,
        mu2: usize,
        big_l: usize,
        lambda: usize,
    ) -> Result<f64, GauntError> {
        self.check_query(l1, l2)?;
        if mu1 > 2 * l1 {
            return Err(GauntError::InvalidComponent {
                l: l1,
                index: mu1,
                expected: 2 * l1 + 1,
            });
        }
        if mu2 > 2 * l2 {
            return Err(GauntError::InvalidComponent {
                l: l2,
                index: mu2,
                expected: 2 * l2 + 1,
            });
        }
        let expected_lambda = big_l.saturating_mul(2).saturating_add(1);
        if lambda >= expected_lambda {
            return Err(GauntError::InvalidComponent {
                l: big_l,
                index: lambda,
                expected: expected_lambda,
            });
        }
        let entries = self.entries(l1, l2, big_l)?;
        Ok(entries
            .iter()
            .find(|e| e.mu1 == mu1 && e.mu2 == mu2 && e.lambda == lambda)
            .map_or(0.0, |e| e.coeff))
    }

    fn check_query(&self, l1: usize, l2: usize) -> Result<(), GauntError> {
        if l1 > self.l1_max || l2 > self.l2_max {
            return Err(GauntError::OutOfRange {
                l1,
                l2,
                l1_max: self.l1_max,
                l2_max: self.l2_max,
            });
        }
        Ok(())
    }
}

type ComplexRows = Vec<Vec<(i32, [f64; 2])>>;

/// Sparse rows of the unitary matrix `U^(l)` with `S_{l,mu} = Σ_m U_{mu,m} Y_{l,m}`.
fn real_from_complex_rows(l: usize) -> ComplexRows {
    component_order_unchecked(l)
        .into_iter()
        .map(|component| {
            let m = component.m as i32;
            let sign = if component.m.is_multiple_of(2) {
                1.0
            } else {
                -1.0
            };
            match component.kind {
                HarmonicKind::Zero => vec![(0, [1.0, 0.0])],
                HarmonicKind::Cos => {
                    vec![(m, [sign * FRAC_1_SQRT_2, 0.0]), (-m, [FRAC_1_SQRT_2, 0.0])]
                }
                HarmonicKind::Sin => vec![
                    (m, [0.0, -sign * FRAC_1_SQRT_2]),
                    (-m, [0.0, FRAC_1_SQRT_2]),
                ],
            }
        })
        .collect()
}

fn compute_real_gaunt_block(
    l1: usize,
    l2: usize,
    big_l: usize,
    u1: &ComplexRows,
    u2: &ComplexRows,
    ul: &ComplexRows,
    ln_fact: &[f64],
) -> Vec<GauntEntry> {
    let pref = (((2 * l1 + 1) * (2 * l2 + 1) * (2 * big_l + 1)) as f64 / (4.0 * PI)).sqrt();
    let w3j_zero = wigner_3j(l1, l2, big_l, 0, 0, 0, ln_fact);
    if w3j_zero == 0.0 {
        return Vec::new();
    }
    let common = pref * w3j_zero;

    let mut entries = Vec::new();
    for (mu1, row1) in u1.iter().enumerate() {
        for (mu2, row2) in u2.iter().enumerate() {
            for (lambda, row_l) in ul.iter().enumerate() {
                let mut sum_re = 0.0;
                let mut sum_im = 0.0;
                for &(m1, c1) in row1 {
                    let c1_conj = [c1[0], -c1[1]];
                    let sign_m1 = if m1.rem_euclid(2) == 0 { 1.0 } else { -1.0 };
                    for &(m2, c2) in row2 {
                        let p12 = cmul(c1_conj, c2);
                        for &(ml, cl) in row_l {
                            if m1 != m2 + ml {
                                continue;
                            }
                            let g_complex =
                                common * sign_m1 * wigner_3j(l1, l2, big_l, -m1, m2, ml, ln_fact);
                            let p = cmul(p12, cl);
                            sum_re += p[0] * g_complex;
                            sum_im += p[1] * g_complex;
                        }
                    }
                }
                debug_assert!(
                    sum_im.abs() < 1e-12,
                    "real Gaunt imaginary residual {sum_im}"
                );
                // Values at rounding level (~1e-15) are cancellation noise of
                // the Racah sum, not physical coefficients: the smallest true
                // coefficient for l <= 8 is about 1.8e-5. The 1e-12 threshold
                // drops the noise while retaining every true coefficient.
                if sum_re.abs() > 1e-12 {
                    entries.push(GauntEntry {
                        mu1,
                        mu2,
                        lambda,
                        coeff: sum_re,
                    });
                }
            }
        }
    }
    entries
}

#[inline]
fn cmul(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]]
}

fn precompute_ln_factorials(n_max: usize) -> Vec<f64> {
    let mut out = vec![0.0; n_max + 1];
    for n in 1..=n_max {
        out[n] = out[n - 1] + (n as f64).ln();
    }
    out
}

/// Wigner 3j symbol `(j1 j2 j3; m1 m2 m3)` via Racah's finite sum.
fn wigner_3j(j1: usize, j2: usize, j3: usize, m1: i32, m2: i32, m3: i32, ln_fact: &[f64]) -> f64 {
    if m1 + m2 + m3 != 0 {
        return 0.0;
    }
    let (j1i, j2i, j3i) = (j1 as i32, j2 as i32, j3 as i32);
    if m1.abs() > j1i || m2.abs() > j2i || m3.abs() > j3i {
        return 0.0;
    }
    if j3 < j1.abs_diff(j2) || j3 > j1 + j2 {
        return 0.0;
    }

    let a = (j1 + j2 - j3) as i32;
    let b = (j1 + j3 - j2) as i32;
    let c = (j2 + j3 - j1) as i32;
    let total = j1 + j2 + j3 + 1;

    let ln_tri =
        0.5 * (ln_fact[a as usize] + ln_fact[b as usize] + ln_fact[c as usize] - ln_fact[total]);
    let ln_m = 0.5
        * (ln_fact[(j1i + m1) as usize]
            + ln_fact[(j1i - m1) as usize]
            + ln_fact[(j2i + m2) as usize]
            + ln_fact[(j2i - m2) as usize]
            + ln_fact[(j3i + m3) as usize]
            + ln_fact[(j3i - m3) as usize]);
    let ln_pref = ln_tri + ln_m;

    let t_min = 0.max(j2i - j3i - m1).max(j1i - j3i + m2);
    let t_max = a.min(j1i - m1).min(j2i + m2);
    if t_min > t_max {
        return 0.0;
    }

    let mut sum = 0.0;
    for t in t_min..=t_max {
        let ln_den = ln_fact[t as usize]
            + ln_fact[(a - t) as usize]
            + ln_fact[(j1i - m1 - t) as usize]
            + ln_fact[(j2i + m2 - t) as usize]
            + ln_fact[(j3i - j2i + m1 + t) as usize]
            + ln_fact[(j3i - j1i - m2 + t) as usize];
        let term = (ln_pref - ln_den).exp();
        if t.rem_euclid(2) == 0 {
            sum += term;
        } else {
            sum -= term;
        }
    }

    let outer_exp = j1i - j2i - m3;
    if outer_exp.rem_euclid(2) == 0 {
        sum
    } else {
        -sum
    }
}
