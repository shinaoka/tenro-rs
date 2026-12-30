//! Pair-function Bessel transforms and the `Q(G)` / `Q(b)` kernels.
//!
//! Both reciprocal-space kernels use one transform kernel on pair radial
//! functions. Two distinct tables are built on it:
//!
//! * [`AugmentationTransform`] — the augmentation transform of the functions
//!   `Q^L_{ij}(r)` stored in the dataset file, used in the SCF (`Q(G)`).
//! * [`OverlapTransform`] — the overlap transform of
//!   `phi_i phi_j - phi~_i phi~_j` for PAW data, used for Wannier functions
//!   (`Q(b)`). For ultrasoft data this is the augmentation transform itself,
//!   whether or not the file contains partial waves; use
//!   [`OverlapTransform::from_augmentation`].
//!
//! The two transforms agree at zero momentum only (both give the pair moment
//! `q_ij`); away from zero their shapes differ.
//!
//! The angular kernel follows `methods/paw/modules/hamiltonian-density.md`
//! and `methods/paw/modules/wannier.md`:
//!
//! ```text
//! Q_{ij}(q) = 4 pi sum_L (-i)^l Y_L(qhat) G_{ijL}
//!             int r^2 Q^l_{ij}(r) j_l(q r) dr
//! ```
//!
//! with the real harmonics and Gaunt coefficients of this crate.
//!
//! Table construction shares the radial quadrature mesh and spherical Bessel
//! evaluations `j_k(q r)` across all pair functions and angular-momentum
//! orders of a species. For a species with largest expansion order `l_max`,
//! `N_r` active radial quadrature nodes and `N_q` momentum knots, at most
//! `(l_max + 2) * N_r * (N_q - 1)` spherical Bessel evaluations are performed,
//! independent of the number of projector channels or pair functions. The
//! resulting tables are bitwise identical to building each
//! [`BesselTransformTable`] individually.
//!
//! Provenance: the augmentation-table and overlap-table conventions follow
//! SIRIUS `src/radial/radial_integrals.hpp`,
//! `src/radial/radial_integrals.cpp`,
//! `src/density/augmentation_operator.hpp` and
//! `src/density/augmentation_operator.cpp` at commit
//! `035af6f177f761aa2eb9fdb94b30921f9c0a6b2e` (BSD-3-Clause). No code was
//! copied.

use std::fmt;

use crate::bessel::{
    BesselError, BesselTransformTable, FOUR_PI, SharedTableRequest, build_shared_tables_with_eval,
    effective_q_spacing, spherical_bessel_j,
};
use crate::gaunt::{GauntError, GauntTable};
use crate::harmonics::{HarmonicError, MAX_HARMONIC_L, real_harmonics_into};
use crate::radial_grid::RadialGrid;
use crate::spline::CubicSpline;

/// A pair radial function `f_{ij}^l(r)` to be transformed.
///
/// `channel_i` and `channel_j` index the radial projector channels (packed as
/// `i <= j`; either order is accepted), `l` is the angular momentum of the
/// expansion channel and `values` holds the true radial function on the
/// radial grid of the table.
///
/// # Examples
///
/// ```
/// use tenro_atomdata::transform::PairRadialFunction;
///
/// let function = PairRadialFunction {
///     channel_i: 0,
///     channel_j: 0,
///     l: 0,
///     values: vec![1.0, 0.5, 0.1, 0.0],
/// };
/// assert_eq!(function.l, 0);
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct PairRadialFunction {
    /// First radial channel index.
    pub channel_i: usize,
    /// Second radial channel index.
    pub channel_j: usize,
    /// Angular momentum `l` of the expansion channel.
    pub l: usize,
    /// Radial function values on the radial grid.
    pub values: Vec<f64>,
}

/// A complex value returned by the `Q(q)` kernels.
///
/// # Examples
///
/// ```
/// use tenro_atomdata::transform::ComplexValue;
///
/// let value = ComplexValue::new(1.5, -0.25);
/// assert_eq!((value.re, value.im), (1.5, -0.25));
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ComplexValue {
    /// Real part.
    pub re: f64,
    /// Imaginary part.
    pub im: f64,
}

impl ComplexValue {
    /// Creates a complex value from its real and imaginary parts.
    pub const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }
}

/// Error returned while building or evaluating pair transforms and `Q` kernels.
///
/// # Examples
///
/// ```
/// use tenro_atomdata::transform::{AugmentationTransform, PairTransformError};
/// use tenro_atomdata::RadialGrid;
///
/// let grid = RadialGrid::linear(4, 0.0, 1.0).unwrap();
/// let error = AugmentationTransform::from_pair_functions(&grid, &[0], &[], 1.0, 0.0)
///     .unwrap_err();
/// assert!(matches!(error, PairTransformError::Bessel(_)));
/// ```
#[derive(Clone, Debug, PartialEq)]
pub enum PairTransformError {
    /// Construction or evaluation of one radial transform table failed.
    Bessel(BesselError),
    /// A channel index is outside the channel list.
    InvalidChannel {
        /// Requested channel.
        channel: usize,
        /// Number of channels.
        channels: usize,
    },
    /// An angular component is outside `0..2l+1`.
    InvalidComponent {
        /// Angular momentum of the shell.
        l: usize,
        /// Requested component index.
        index: usize,
    },
    /// A pair function was supplied for an angular momentum forbidden by the
    /// triangle and parity rules.
    ForbiddenPairL {
        /// First channel.
        channel_i: usize,
        /// Second channel.
        channel_j: usize,
        /// Supplied angular momentum.
        l: usize,
    },
    /// A pair function for the same `(i, j, l)` was supplied twice.
    DuplicatePairFunction {
        /// First channel.
        channel_i: usize,
        /// Second channel.
        channel_j: usize,
        /// Angular momentum.
        l: usize,
    },
    /// No pair function was supplied for an allowed `(i, j, l)`.
    MissingPairFunction {
        /// First channel.
        channel_i: usize,
        /// Second channel.
        channel_j: usize,
        /// Angular momentum.
        l: usize,
    },
    /// The partial-wave arrays do not match the channel list.
    PartialWaveCountMismatch {
        /// Number of radial channels.
        channels: usize,
        /// Number of all-electron partial waves.
        all_electron: usize,
        /// Number of smooth partial waves.
        smooth: usize,
    },
    /// A partial-wave array does not match the radial grid.
    PartialWaveLengthMismatch {
        /// Channel index.
        channel: usize,
        /// Grid length.
        grid: usize,
        /// Supplied array length.
        values: usize,
    },
    /// A component of a momentum vector is not finite.
    NonFiniteVector {
        /// Component index.
        index: usize,
    },
    /// An angular momentum is above [`MAX_HARMONIC_L`], so the real harmonics
    /// cannot be evaluated for the `Q` kernel.
    UnsupportedHarmonicL {
        /// Requested angular momentum.
        l: usize,
        /// Largest supported angular momentum.
        max: usize,
    },
    /// Evaluation of a Gaunt coefficient failed.
    Gaunt(GauntError),
    /// Evaluation of a real spherical harmonic failed.
    Harmonic(HarmonicError),
}

impl fmt::Display for PairTransformError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Bessel(error) => write!(f, "Bessel transform failed: {error}"),
            Self::InvalidChannel { channel, channels } => {
                write!(f, "channel {channel} is outside 0..{channels}")
            }
            Self::InvalidComponent { l, index } => {
                write!(
                    f,
                    "component {index} is outside 0..{} for l = {l}",
                    2 * l + 1
                )
            }
            Self::ForbiddenPairL {
                channel_i,
                channel_j,
                l,
            } => write!(
                f,
                "angular momentum {l} is forbidden for the channel pair ({channel_i}, {channel_j})"
            ),
            Self::DuplicatePairFunction {
                channel_i,
                channel_j,
                l,
            } => write!(
                f,
                "pair function ({channel_i}, {channel_j}, l = {l}) was supplied twice"
            ),
            Self::MissingPairFunction {
                channel_i,
                channel_j,
                l,
            } => write!(
                f,
                "pair function ({channel_i}, {channel_j}, l = {l}) is missing"
            ),
            Self::PartialWaveCountMismatch {
                channels,
                all_electron,
                smooth,
            } => write!(
                f,
                "expected {channels} partial waves, got {all_electron} all-electron and {smooth} smooth"
            ),
            Self::PartialWaveLengthMismatch {
                channel,
                grid,
                values,
            } => write!(
                f,
                "partial wave of channel {channel} has {values} points, grid has {grid}"
            ),
            Self::NonFiniteVector { index } => {
                write!(f, "momentum component {index} is not finite")
            }
            Self::UnsupportedHarmonicL { l, max } => {
                write!(
                    f,
                    "real harmonics for the Q kernel support l <= {max}, got {l}"
                )
            }
            Self::Gaunt(error) => write!(f, "Gaunt coefficient failed: {error}"),
            Self::Harmonic(error) => write!(f, "harmonic evaluation failed: {error}"),
        }
    }
}

impl std::error::Error for PairTransformError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Bessel(error) => Some(error),
            Self::Gaunt(error) => Some(error),
            Self::Harmonic(error) => Some(error),
            _ => None,
        }
    }
}

impl From<BesselError> for PairTransformError {
    fn from(error: BesselError) -> Self {
        Self::Bessel(error)
    }
}

impl From<GauntError> for PairTransformError {
    fn from(error: GauntError) -> Self {
        Self::Gaunt(error)
    }
}

impl From<HarmonicError> for PairTransformError {
    fn from(error: HarmonicError) -> Self {
        Self::Harmonic(error)
    }
}

fn packed_pair_index(i: usize, j: usize) -> usize {
    let (a, b) = if i <= j { (i, j) } else { (j, i) };
    b * (b + 1) / 2 + a
}

pub(crate) fn allowed_pair_l(li: usize, lj: usize) -> impl Iterator<Item = usize> {
    let first = li.abs_diff(lj);
    let last = li + lj;
    (first..=last).step_by(2)
}

#[derive(Clone, Debug)]
struct PairTransformTable {
    channel_l: Vec<usize>,
    l_max: usize,
    q_max: f64,
    q_spacing: f64,
    transforms: Vec<Option<BesselTransformTable>>,
}

impl PairTransformTable {
    fn allocate(channel_l: &[usize], q_max: f64, spacing: f64) -> Result<Self, PairTransformError> {
        if !q_max.is_finite() || q_max <= 0.0 {
            return Err(BesselError::InvalidQRange { q_max }.into());
        }
        if !spacing.is_finite() || spacing <= 0.0 {
            return Err(BesselError::InvalidSpacing { spacing }.into());
        }
        let n = channel_l.len();
        let pairs = n * (n + 1) / 2;
        let l_max = 2 * channel_l.iter().copied().max().unwrap_or(0);
        Ok(Self {
            channel_l: channel_l.to_vec(),
            l_max,
            q_max,
            q_spacing: effective_q_spacing(q_max, spacing)?,
            transforms: vec![None; pairs * (l_max + 1)],
        })
    }

    fn slot_for_pair(
        &self,
        channel_i: usize,
        channel_j: usize,
        l: usize,
    ) -> Result<usize, PairTransformError> {
        let n = self.channel_l.len();
        if channel_i >= n {
            return Err(PairTransformError::InvalidChannel {
                channel: channel_i,
                channels: n,
            });
        }
        if channel_j >= n {
            return Err(PairTransformError::InvalidChannel {
                channel: channel_j,
                channels: n,
            });
        }
        let li = self.channel_l[channel_i];
        let lj = self.channel_l[channel_j];
        if l < li.abs_diff(lj) || l > li + lj || !(li + lj + l).is_multiple_of(2) {
            return Err(PairTransformError::ForbiddenPairL {
                channel_i,
                channel_j,
                l,
            });
        }
        let pair = packed_pair_index(channel_i, channel_j);
        Ok(pair * (self.l_max + 1) + l)
    }

    fn validate_complete_slots(&self, seen: &[bool]) -> Result<(), PairTransformError> {
        let n = self.channel_l.len();
        for channel_i in 0..n {
            for channel_j in channel_i..n {
                let li = self.channel_l[channel_i];
                let lj = self.channel_l[channel_j];
                let pair = packed_pair_index(channel_i, channel_j);
                for l in allowed_pair_l(li, lj) {
                    let slot = pair * (self.l_max + 1) + l;
                    if !seen[slot] {
                        return Err(PairTransformError::MissingPairFunction {
                            channel_i,
                            channel_j,
                            l,
                        });
                    }
                }
            }
        }
        Ok(())
    }

    fn from_pair_functions_with_eval(
        grid: &RadialGrid,
        channel_l: &[usize],
        functions: &[PairRadialFunction],
        q_max: f64,
        spacing: f64,
        eval_jn: impl FnMut(usize, f64) -> f64,
    ) -> Result<Self, PairTransformError> {
        let mut table = Self::allocate(channel_l, q_max, spacing)?;
        let mut seen = vec![false; table.transforms.len()];
        let mut slots = Vec::with_capacity(functions.len());
        let mut splines = Vec::with_capacity(functions.len());
        let mut requests = Vec::with_capacity(functions.len());
        for function in functions {
            let slot = table.slot_for_pair(function.channel_i, function.channel_j, function.l)?;
            if seen[slot] {
                return Err(PairTransformError::DuplicatePairFunction {
                    channel_i: function.channel_i,
                    channel_j: function.channel_j,
                    l: function.l,
                });
            }
            seen[slot] = true;
            let spline = CubicSpline::new(grid, &function.values).map_err(BesselError::from)?;
            let func_idx = splines.len();
            splines.push(spline);
            slots.push(slot);
            requests.push(SharedTableRequest {
                function: func_idx,
                l: function.l,
            });
        }
        table.validate_complete_slots(&seen)?;
        let built =
            build_shared_tables_with_eval(grid, &splines, &requests, q_max, spacing, eval_jn)?;
        for (slot, bessel_table) in slots.into_iter().zip(built) {
            table.transforms[slot] = Some(bessel_table);
        }
        Ok(table)
    }

    fn from_partial_waves_with_eval(
        grid: &RadialGrid,
        channel_l: &[usize],
        all_electron: &[Vec<f64>],
        smooth: &[Vec<f64>],
        q_max: f64,
        spacing: f64,
        eval_jn: impl FnMut(usize, f64) -> f64,
    ) -> Result<Self, PairTransformError> {
        let n = channel_l.len();
        if all_electron.len() != n || smooth.len() != n {
            return Err(PairTransformError::PartialWaveCountMismatch {
                channels: n,
                all_electron: all_electron.len(),
                smooth: smooth.len(),
            });
        }
        for channel in 0..n {
            for values in [&all_electron[channel], &smooth[channel]] {
                if values.len() != grid.len() {
                    return Err(PairTransformError::PartialWaveLengthMismatch {
                        channel,
                        grid: grid.len(),
                        values: values.len(),
                    });
                }
            }
        }
        let mut table = Self::allocate(channel_l, q_max, spacing)?;
        let pairs = n * (n + 1) / 2;
        let mut splines = Vec::with_capacity(pairs);
        let mut slots = Vec::new();
        let mut requests = Vec::new();
        let mut difference = vec![0.0; grid.len()];
        for channel_i in 0..n {
            for channel_j in channel_i..n {
                for index in 0..grid.len() {
                    difference[index] = all_electron[channel_i][index]
                        * all_electron[channel_j][index]
                        - smooth[channel_i][index] * smooth[channel_j][index];
                }
                let spline = CubicSpline::new(grid, &difference).map_err(BesselError::from)?;
                let func_idx = splines.len();
                splines.push(spline);
                let li = channel_l[channel_i];
                let lj = channel_l[channel_j];
                let pair = packed_pair_index(channel_i, channel_j);
                for l in allowed_pair_l(li, lj) {
                    let slot = pair * (table.l_max + 1) + l;
                    slots.push(slot);
                    requests.push(SharedTableRequest {
                        function: func_idx,
                        l,
                    });
                }
            }
        }
        let built =
            build_shared_tables_with_eval(grid, &splines, &requests, q_max, spacing, eval_jn)?;
        for (slot, bessel_table) in slots.into_iter().zip(built) {
            table.transforms[slot] = Some(bessel_table);
        }
        Ok(table)
    }

    fn channel_l(&self, channel: usize) -> Result<usize, PairTransformError> {
        self.channel_l
            .get(channel)
            .copied()
            .ok_or(PairTransformError::InvalidChannel {
                channel,
                channels: self.channel_l.len(),
            })
    }

    fn check_components(
        &self,
        channel_i: usize,
        mu_i: usize,
        channel_j: usize,
        mu_j: usize,
    ) -> Result<(usize, usize), PairTransformError> {
        let li = self.channel_l(channel_i)?;
        let lj = self.channel_l(channel_j)?;
        if mu_i > 2 * li {
            return Err(PairTransformError::InvalidComponent { l: li, index: mu_i });
        }
        if mu_j > 2 * lj {
            return Err(PairTransformError::InvalidComponent { l: lj, index: mu_j });
        }
        Ok((li, lj))
    }

    fn radial_value(
        &self,
        channel_i: usize,
        channel_j: usize,
        l: usize,
        q: f64,
    ) -> Result<f64, PairTransformError> {
        let li = self.channel_l(channel_i)?;
        let lj = self.channel_l(channel_j)?;
        if l < li.abs_diff(lj) || l > li + lj || !(li + lj + l).is_multiple_of(2) {
            return Ok(0.0);
        }
        let pair = packed_pair_index(channel_i, channel_j);
        let slot = pair * (self.l_max + 1) + l;
        let table =
            self.transforms[slot]
                .as_ref()
                .ok_or(PairTransformError::MissingPairFunction {
                    channel_i,
                    channel_j,
                    l,
                })?;
        Ok(table.value(q)?)
    }

    fn radial_derivative(
        &self,
        channel_i: usize,
        channel_j: usize,
        l: usize,
        q: f64,
    ) -> Result<f64, PairTransformError> {
        let li = self.channel_l(channel_i)?;
        let lj = self.channel_l(channel_j)?;
        if l < li.abs_diff(lj) || l > li + lj || !(li + lj + l).is_multiple_of(2) {
            return Ok(0.0);
        }
        let pair = packed_pair_index(channel_i, channel_j);
        let slot = pair * (self.l_max + 1) + l;
        let table =
            self.transforms[slot]
                .as_ref()
                .ok_or(PairTransformError::MissingPairFunction {
                    channel_i,
                    channel_j,
                    l,
                })?;
        Ok(table.derivative(q)?)
    }

    fn q_value(
        &self,
        gaunt: &GauntTable,
        channel_i: usize,
        mu_i: usize,
        channel_j: usize,
        mu_j: usize,
        vector: [f64; 3],
    ) -> Result<ComplexValue, PairTransformError> {
        let (li, lj) = self.check_components(channel_i, mu_i, channel_j, mu_j)?;
        for (index, &component) in vector.iter().enumerate() {
            if !component.is_finite() {
                return Err(PairTransformError::NonFiniteVector { index });
            }
        }
        let radius = vector[0].hypot(vector[1]).hypot(vector[2]);
        if radius == 0.0 {
            if li != lj {
                return Ok(ComplexValue::new(0.0, 0.0));
            }
            let f0 = self.radial_value(channel_i, channel_j, 0, 0.0)?;
            let g = gaunt.coefficient(li, mu_i, lj, mu_j, 0, 0)?;
            let y00 = 1.0 / FOUR_PI.sqrt();
            return Ok(ComplexValue::new(FOUR_PI * g * y00 * f0, 0.0));
        }
        let mut re = 0.0;
        let mut im = 0.0;
        let mut harmonics = [0.0_f64; 2 * MAX_HARMONIC_L + 1];
        for l in allowed_pair_l(li, lj) {
            if l > MAX_HARMONIC_L {
                return Err(PairTransformError::UnsupportedHarmonicL {
                    l,
                    max: MAX_HARMONIC_L,
                });
            }
            let transform = self.radial_value(channel_i, channel_j, l, radius)?;
            if transform == 0.0 {
                continue;
            }
            real_harmonics_into(l, vector, &mut harmonics[..2 * l + 1])?;
            let entries = gaunt.entries(li, lj, l)?;
            let mut sum = 0.0;
            for entry in entries {
                if entry.mu1 == mu_i && entry.mu2 == mu_j {
                    sum += entry.coeff * harmonics[entry.lambda];
                }
            }
            let sum = FOUR_PI * transform * sum;
            match l % 4 {
                0 => re += sum,
                1 => im -= sum,
                2 => re -= sum,
                _ => im += sum,
            }
        }
        Ok(ComplexValue::new(re, im))
    }
}

/// The augmentation transform of a species, used in the SCF for `Q(G)`.
///
/// Built from the pair functions `Q^l_{ij}(r)` of the dataset file.
///
/// # Examples
///
/// ```
/// use tenro_atomdata::transform::{AugmentationTransform, PairRadialFunction};
/// use tenro_atomdata::RadialGrid;
///
/// let grid = RadialGrid::linear(16, 0.0, 1.0).unwrap();
/// let values: Vec<f64> = grid.r().iter().map(|&r| (-r * r).exp()).collect();
/// let functions = [PairRadialFunction {
///     channel_i: 0,
///     channel_j: 0,
///     l: 0,
///     values,
/// }];
/// let transform = AugmentationTransform::from_pair_functions(&grid, &[0], &functions, 2.0, 0.05).unwrap();
/// assert!(transform.q_max() >= 2.0);
/// ```
#[derive(Clone, Debug)]
pub struct AugmentationTransform {
    inner: PairTransformTable,
}

/// The overlap transform of a species, used for Wannier overlaps `Q(b)`.
///
/// For PAW data it is built from the all-electron and smooth partial waves.
/// For ultrasoft data it is the augmentation transform itself, also when the
/// file contains partial waves; build it with
/// [`OverlapTransform::from_augmentation`].
///
/// # Examples
///
/// ```
/// use tenro_atomdata::transform::{
///     AugmentationTransform, OverlapTransform, PairRadialFunction,
/// };
/// use tenro_atomdata::RadialGrid;
///
/// let grid = RadialGrid::linear(16, 0.0, 1.0).unwrap();
/// let values: Vec<f64> = grid.r().iter().map(|&r| (-r * r).exp()).collect();
/// let functions = [PairRadialFunction {
///     channel_i: 0,
///     channel_j: 0,
///     l: 0,
///     values,
/// }];
/// let augmentation = AugmentationTransform::from_pair_functions(&grid, &[0], &functions, 2.0, 0.05).unwrap();
/// let overlap = OverlapTransform::from_augmentation(&augmentation);
/// assert_eq!(overlap.q_max(), augmentation.q_max());
/// ```
#[derive(Clone, Debug)]
pub struct OverlapTransform {
    inner: PairTransformTable,
}

impl AugmentationTransform {
    /// Builds the augmentation transform from pair radial functions.
    ///
    /// Every allowed `(channel_i, channel_j, l)` must be supplied exactly once.
    /// Use [`crate::bessel::extended_q_max`] for the requested `q_max` when the
    /// table must leave room for a strain.
    ///
    /// # Errors
    ///
    /// Returns [`PairTransformError`] for invalid mesh parameters, channel
    /// indices, forbidden or duplicate functions, missing allowed functions,
    /// or a radial spline/transform failure.
    pub fn from_pair_functions(
        grid: &RadialGrid,
        channel_l: &[usize],
        functions: &[PairRadialFunction],
        q_max: f64,
        spacing: f64,
    ) -> Result<Self, PairTransformError> {
        let inner = PairTransformTable::from_pair_functions_with_eval(
            grid,
            channel_l,
            functions,
            q_max,
            spacing,
            spherical_bessel_j,
        )?;
        Ok(Self { inner })
    }
}

impl OverlapTransform {
    /// Builds the overlap transform of ultrasoft data from its augmentation
    /// transform.
    ///
    /// This is a copy of the augmentation table: for ultrasoft data the
    /// overlap transform is the augmentation transform, also when partial
    /// waves are present in the file.
    pub fn from_augmentation(augmentation: &AugmentationTransform) -> Self {
        Self {
            inner: augmentation.inner.clone(),
        }
    }

    /// Builds the overlap transform of PAW data from all-electron and smooth
    /// partial waves.
    ///
    /// For every pair `(i, j)` the radial function
    /// `phi_i phi_j - phi~_i phi~_j` is transformed for every allowed angular
    /// momentum. The arrays are true radial functions on `grid`.
    ///
    /// # Errors
    ///
    /// Returns [`PairTransformError`] for invalid mesh parameters, mismatched
    /// partial-wave arrays, or a radial spline/transform failure.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenro_atomdata::transform::OverlapTransform;
    /// use tenro_atomdata::RadialGrid;
    ///
    /// let grid = RadialGrid::linear(16, 0.0, 1.0).unwrap();
    /// let phi: Vec<f64> = grid.r().iter().map(|&r| (-r * r).exp()).collect();
    /// let smooth = vec![0.0; grid.len()];
    /// let overlap = OverlapTransform::from_partial_waves(
    ///     &grid,
    ///     &[0],
    ///     &[phi],
    ///     &[smooth],
    ///     1.0,
    ///     0.05,
    /// )
    /// .unwrap();
    /// assert!(overlap.monopole_moment(0, 0).unwrap() > 0.0);
    /// ```
    pub fn from_partial_waves(
        grid: &RadialGrid,
        channel_l: &[usize],
        all_electron: &[Vec<f64>],
        smooth: &[Vec<f64>],
        q_max: f64,
        spacing: f64,
    ) -> Result<Self, PairTransformError> {
        let inner = PairTransformTable::from_partial_waves_with_eval(
            grid,
            channel_l,
            all_electron,
            smooth,
            q_max,
            spacing,
            spherical_bessel_j,
        )?;
        Ok(Self { inner })
    }
}

macro_rules! impl_pair_transform_methods {
    ($type:ty) => {
        impl $type {
            /// Number of radial channels in the table.
            pub fn channel_count(&self) -> usize {
                self.inner.channel_l.len()
            }

            /// Angular momentum of radial channel `channel`.
            ///
            /// # Errors
            ///
            /// Returns [`PairTransformError::InvalidChannel`] if the index is
            /// outside the channel list.
            pub fn channel_l(&self, channel: usize) -> Result<usize, PairTransformError> {
                self.inner.channel_l(channel)
            }

            /// Largest angular momentum in the pair table.
            pub fn l_max(&self) -> usize {
                self.inner.l_max
            }

            /// Upper end of the `q` range covered by the table.
            pub fn q_max(&self) -> f64 {
                self.inner.q_max
            }

            /// Effective uniform spacing of the `q` knots: the requested
            /// spacing rounded down so that it divides `q_max`.
            pub fn q_spacing(&self) -> f64 {
                self.inner.q_spacing
            }

            /// Interpolated radial transform `F^l_{ij}(q)`.
            ///
            /// Returns zero when `l` is forbidden for the channel pair.
            ///
            /// # Errors
            ///
            /// Returns [`PairTransformError`] for an invalid channel, a missing
            /// table entry, or a `q` outside `[0, q_max]`.
            pub fn radial_value(
                &self,
                channel_i: usize,
                channel_j: usize,
                l: usize,
                q: f64,
            ) -> Result<f64, PairTransformError> {
                self.inner.radial_value(channel_i, channel_j, l, q)
            }

            /// Interpolated derivative `dF^l_{ij}(q)/dq`.
            ///
            /// Returns zero when `l` is forbidden for the channel pair.
            ///
            /// # Errors
            ///
            /// Same as [`Self::radial_value`].
            pub fn radial_derivative(
                &self,
                channel_i: usize,
                channel_j: usize,
                l: usize,
                q: f64,
            ) -> Result<f64, PairTransformError> {
                self.inner.radial_derivative(channel_i, channel_j, l, q)
            }

            /// Pair moment `q_ij = int r^2 Q^0_{ij}(r) dr` of two channels.
            ///
            /// Returns zero when the two channels have different angular
            /// momenta.
            ///
            /// # Errors
            ///
            /// Same as [`Self::radial_value`].
            pub fn monopole_moment(
                &self,
                channel_i: usize,
                channel_j: usize,
            ) -> Result<f64, PairTransformError> {
                let li = self.inner.channel_l(channel_i)?;
                let lj = self.inner.channel_l(channel_j)?;
                if li != lj {
                    return Ok(0.0);
                }
                self.inner.radial_value(channel_i, channel_j, 0, 0.0)
            }
        }
    };
}

impl_pair_transform_methods!(AugmentationTransform);
impl_pair_transform_methods!(OverlapTransform);

impl AugmentationTransform {
    /// Evaluates the reciprocal-space kernel `Q(G)`:
    /// `Q_{ij}(q) = 4 pi sum_L (-i)^l Y_L(qhat) G_{ijL} F^l_{ij}(q)`.
    ///
    /// `channel_i` and `channel_j` are radial channels, `mu_i` and `mu_j`
    /// select components of their real harmonics, and `vector` is the
    /// Cartesian reciprocal vector `G`. At the zero vector the direction is
    /// undefined and the kernel returns the monopole limit
    /// `delta_{l_i l_j} delta_{mu_i mu_j} q_ij`.
    ///
    /// # Errors
    ///
    /// Returns [`PairTransformError`] for invalid channels or components, a
    /// non-finite vector, an angular momentum above [`MAX_HARMONIC_L`], a
    /// Gaunt/harmonic failure, or a vector outside the table's `q` range.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenro_atomdata::transform::{AugmentationTransform, PairRadialFunction};
    /// use tenro_atomdata::{GauntTable, RadialGrid};
    ///
    /// let grid = RadialGrid::linear(16, 0.0, 1.0).unwrap();
    /// let values: Vec<f64> = grid.r().iter().map(|&r| (-r * r).exp()).collect();
    /// let augmentation = AugmentationTransform::from_pair_functions(
    ///     &grid,
    ///     &[0],
    ///     &[PairRadialFunction { channel_i: 0, channel_j: 0, l: 0, values }],
    ///     1.0,
    ///     0.05,
    /// )
    /// .unwrap();
    /// let gaunt = GauntTable::new(0, 0).unwrap();
    /// let q0 = augmentation.q_value(&gaunt, 0, 0, 0, 0, [0.0, 0.0, 0.0]).unwrap();
    /// assert!((q0.re - augmentation.monopole_moment(0, 0).unwrap()).abs() < 1e-12);
    /// ```
    pub fn q_value(
        &self,
        gaunt: &GauntTable,
        channel_i: usize,
        mu_i: usize,
        channel_j: usize,
        mu_j: usize,
        vector: [f64; 3],
    ) -> Result<ComplexValue, PairTransformError> {
        self.inner
            .q_value(gaunt, channel_i, mu_i, channel_j, mu_j, vector)
    }
}

impl OverlapTransform {
    /// Evaluates the reciprocal-space kernel `Q(b)`:
    /// `Q_{ij}(q) = 4 pi sum_L (-i)^l Y_L(qhat) G_{ijL} F^l_{ij}(q)`.
    ///
    /// `channel_i` and `channel_j` are radial channels, `mu_i` and `mu_j`
    /// select components of their real harmonics, and `vector` is the
    /// Cartesian reciprocal vector `b`. At the zero vector the direction is
    /// undefined and the kernel returns the monopole limit
    /// `delta_{l_i l_j} delta_{mu_i mu_j} q_ij`.
    ///
    /// # Errors
    ///
    /// Returns [`PairTransformError`] for invalid channels or components, a
    /// non-finite vector, an angular momentum above [`MAX_HARMONIC_L`], a
    /// Gaunt/harmonic failure, or a vector outside the table's `q` range.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenro_atomdata::transform::OverlapTransform;
    /// use tenro_atomdata::{GauntTable, RadialGrid};
    ///
    /// let grid = RadialGrid::linear(16, 0.0, 1.0).unwrap();
    /// let phi: Vec<f64> = grid.r().iter().map(|&r| (-r * r).exp()).collect();
    /// let overlap = OverlapTransform::from_partial_waves(
    ///     &grid,
    ///     &[0],
    ///     &[phi],
    ///     &[vec![0.0; grid.len()]],
    ///     1.0,
    ///     0.05,
    /// )
    /// .unwrap();
    /// let gaunt = GauntTable::new(0, 0).unwrap();
    /// let q0 = overlap.q_value(&gaunt, 0, 0, 0, 0, [0.0, 0.0, 0.0]).unwrap();
    /// assert!((q0.re - overlap.monopole_moment(0, 0).unwrap()).abs() < 1e-12);
    /// ```
    pub fn q_value(
        &self,
        gaunt: &GauntTable,
        channel_i: usize,
        mu_i: usize,
        channel_j: usize,
        mu_j: usize,
        vector: [f64; 3],
    ) -> Result<ComplexValue, PairTransformError> {
        self.inner
            .q_value(gaunt, channel_i, mu_i, channel_j, mu_j, vector)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_pair_functions(grid: &RadialGrid, channel_l: &[usize]) -> Vec<PairRadialFunction> {
        let mut functions = Vec::new();
        for i in 0..channel_l.len() {
            for j in i..channel_l.len() {
                let li = channel_l[i];
                let lj = channel_l[j];
                let a = 1.0 + 0.1 * (i + j) as f64;
                for l in allowed_pair_l(li, lj) {
                    let values = grid
                        .r()
                        .iter()
                        .map(|&r| r.powi(l as i32) * (-a * r * r).exp())
                        .collect();
                    functions.push(PairRadialFunction {
                        channel_i: i,
                        channel_j: j,
                        l,
                        values,
                    });
                }
            }
        }
        functions
    }

    #[test]
    fn pair_transform_bessel_cost_is_bounded_independently_of_channel_count() {
        let grid = RadialGrid::linear(41, 0.0, 4.0).unwrap();
        let q_max = 1.0;
        let spacing = 0.05;
        // 40 segments * 4 nodes/segment = 160 active quadrature nodes, 20 non-zero q knots.
        let active_nodes = 40 * 4;
        let nonzero_q_knots = 20usize;
        let l_max = 4usize;
        let bound = (l_max + 2) * active_nodes * nonzero_q_knots;

        // 1s1p1d (10 pair functions), 2s2p2d (34 pair functions), 3s3p3d (72 pair functions):
        // all share l_max = 4 and perform the exact same number of j_k evaluations.
        for channel_l in [
            &[0usize, 1, 2][..],
            &[0, 0, 1, 1, 2, 2][..],
            &[0, 0, 0, 1, 1, 1, 2, 2, 2][..],
        ] {
            let functions = synthetic_pair_functions(&grid, channel_l);
            let mut aug_calls = 0usize;
            let table = PairTransformTable::from_pair_functions_with_eval(
                &grid,
                channel_l,
                &functions,
                q_max,
                spacing,
                |k, x| {
                    aug_calls += 1;
                    spherical_bessel_j(k, x)
                },
            )
            .unwrap();
            assert_eq!(table.l_max, l_max);
            assert_eq!(
                aug_calls,
                bound,
                "augmentation Bessel calls for {} channels ({} functions) must equal (l_max + 2) * N_r * (N_q - 1)",
                channel_l.len(),
                functions.len(),
            );

            let all_electron: Vec<Vec<f64>> = channel_l
                .iter()
                .enumerate()
                .map(|(idx, &l)| {
                    let a = 1.0 + 0.1 * idx as f64;
                    grid.r()
                        .iter()
                        .map(|&r| r.powi(l as i32) * (-a * r * r).exp())
                        .collect()
                })
                .collect();
            let smooth: Vec<Vec<f64>> = channel_l
                .iter()
                .enumerate()
                .map(|(idx, &l)| {
                    let a = 1.5 + 0.1 * idx as f64;
                    grid.r()
                        .iter()
                        .map(|&r| 0.5 * r.powi(l as i32) * (-a * r * r).exp())
                        .collect()
                })
                .collect();
            let mut ovl_calls = 0usize;
            let ovl = PairTransformTable::from_partial_waves_with_eval(
                &grid,
                channel_l,
                &all_electron,
                &smooth,
                q_max,
                spacing,
                |k, x| {
                    ovl_calls += 1;
                    spherical_bessel_j(k, x)
                },
            )
            .unwrap();
            assert_eq!(ovl.l_max, l_max);
            assert_eq!(
                ovl_calls,
                bound,
                "overlap Bessel calls for {} channels must equal (l_max + 2) * N_r * (N_q - 1)",
                channel_l.len(),
            );
        }

        // Zeroing all l = 4 pair functions eliminates j_5 evaluations completely.
        let channel_l = [0usize, 0, 1, 1, 2, 2];
        let mut functions = synthetic_pair_functions(&grid, &channel_l);
        for function in &mut functions {
            if function.l == 4 {
                function.values.fill(0.0);
            }
        }
        let mut calls_per_order = [0usize; 6];
        PairTransformTable::from_pair_functions_with_eval(
            &grid,
            &channel_l,
            &functions,
            q_max,
            spacing,
            |k, x| {
                calls_per_order[k] += 1;
                spherical_bessel_j(k, x)
            },
        )
        .unwrap();
        let per_order = active_nodes * nonzero_q_knots;
        assert_eq!(
            calls_per_order,
            [per_order, per_order, per_order, per_order, per_order, 0]
        );
    }
}
