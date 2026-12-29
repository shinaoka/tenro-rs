//! Integer reciprocal-space sphere, active sticks/slabs, boundary validation,
//! and exact 1D FFT line counts.

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::PI;
use std::ops::Range;

use crate::error::FftBenchError;

/// Which empty 1D FFT lines variant (a) skips.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SkipMode {
    /// Transform the full 3D box along all three axes.
    None,
    /// Skip empty lines along the first axis (axis 0) only.
    FirstAxis,
    /// Skip empty lines along the first and second axes (axes 0 and 1).
    FirstTwoAxes,
}

impl SkipMode {
    /// All three skip modes of variant (a), in order.
    pub const ALL: [Self; 3] = [Self::None, Self::FirstAxis, Self::FirstTwoAxes];

    /// Short human-readable label for CLI output and tables.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::FirstAxis => "first-axis",
            Self::FirstTwoAxes => "first-two-axes",
        }
    }
}

/// One active 1D line (stick) along axis 0 for a fixed `(g1, g2)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Stick {
    /// Signed integer index along axis 1.
    pub g1: i32,
    /// Signed integer index along axis 2.
    pub g2: i32,
    /// Wrapped box index `g1.rem_euclid(n1)` along axis 1.
    pub i1: usize,
    /// Wrapped box index `g2.rem_euclid(n2)` along axis 2.
    pub i2: usize,
    /// Contiguous range in [`GSphere::g_vecs`] belonging to this stick.
    pub g_range: Range<usize>,
    /// Starting flat index `(i1 + n1 * i2) * n0` in a column-major `[n0, n1, n2]` box.
    pub box_stick_offset: usize,
}

/// Exact 1D FFT line counts per axis for one direction (`G -> r` or `r -> G`)
/// computed directly from the integer sphere.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LineCounts {
    /// Skip mode for which `active_per_axis` was computed.
    pub skip_mode: SkipMode,
    /// Full-box 1D line counts `[n1 * n2, n0 * n2, n0 * n1]`.
    pub full_box_per_axis: [usize; 3],
    /// Executed 1D line counts `[axis0, axis1, axis2]` in one direction.
    pub active_per_axis: [usize; 3],
}

impl LineCounts {
    /// Sum of executed 1D lines across all three axes in one direction.
    pub const fn per_direction_total(&self) -> usize {
        self.active_per_axis[0] + self.active_per_axis[1] + self.active_per_axis[2]
    }

    /// Sum of executed 1D lines across both directions (`G -> r` and `r -> G`) for one band.
    pub const fn round_trip_total(&self) -> usize {
        2 * self.per_direction_total()
    }

    /// Sum of full-box 1D lines across all three axes in one direction.
    pub const fn full_box_per_direction_total(&self) -> usize {
        self.full_box_per_axis[0] + self.full_box_per_axis[1] + self.full_box_per_axis[2]
    }

    /// Exact fraction of full-box 1D lines executed on each axis.
    pub fn axis_fractions(&self) -> [f64; 3] {
        [
            self.active_per_axis[0] as f64 / self.full_box_per_axis[0] as f64,
            self.active_per_axis[1] as f64 / self.full_box_per_axis[1] as f64,
            self.active_per_axis[2] as f64 / self.full_box_per_axis[2] as f64,
        ]
    }

    /// Exact total fraction of full-box 1D lines executed across all three axes.
    pub fn total_fraction(&self) -> f64 {
        self.per_direction_total() as f64 / self.full_box_per_direction_total() as f64
    }

    /// Large-box asymptotic fractions for an ideal sphere of radius `N / 4` in a
    /// cubic `N^3` box, as listed in `docs/performance.md`:
    /// - `None`: `(1, 1, 1)` -> `1.0`
    /// - `FirstAxis`: `(pi/16, 1, 1)` -> `(pi/16 + 2) / 3` (~0.7321)
    /// - `FirstTwoAxes`: `(pi/16, 1/2, 1)` -> `(pi/16 + 1.5) / 3` (~0.5654)
    pub fn asymptotic_cubic_limit(mode: SkipMode) -> ([f64; 3], f64) {
        let disk = PI / 16.0;
        match mode {
            SkipMode::None => ([1.0, 1.0, 1.0], 1.0),
            SkipMode::FirstAxis => ([disk, 1.0, 1.0], (disk + 2.0) / 3.0),
            SkipMode::FirstTwoAxes => ([disk, 0.5, 1.0], (disk + 1.5) / 3.0),
        }
    }
}

/// Integer reciprocal-space sphere embedded in a 3D column-major FFT box
/// `[n0, n1, n2]`.
#[derive(Clone, Debug)]
pub struct GSphere {
    box_dims: [usize; 3],
    radius: f64,
    g_vecs: Vec<[i32; 3]>,
    box_indices: Vec<usize>,
    stick_i0_indices: Vec<usize>,
    sticks: Vec<Stick>,
    active_i2: Vec<usize>,
    active_i2_ranges: Vec<Range<usize>>,
    g_min: [i32; 3],
    g_max: [i32; 3],
}

impl GSphere {
    /// Default sphere radius slightly below `1/4` of the shortest box edge so
    /// that all component differences stay strictly below `N / 2`.
    pub fn standard_radius(box_dims: [usize; 3]) -> f64 {
        let min_dim = box_dims[0].min(box_dims[1]).min(box_dims[2]);
        (min_dim as f64) * 0.25 - 0.01
    }

    /// Build the integer sphere `{ g in Z^3 : g0^2 + g1^2 + g2^2 <= radius^2 }`
    /// for a column-major 3D FFT box `[n0, n1, n2]`.
    ///
    /// Rejects any sphere where a difference of two retained components reaches
    /// or exceeds `N / 2` along any axis (`2 * (g_max - g_min) >= N`).
    pub fn new(box_dims: [usize; 3], radius: f64) -> Result<Self, FftBenchError> {
        for (axis, &len) in box_dims.iter().enumerate() {
            if len < 2 {
                return Err(FftBenchError::InvalidBoxDim { axis, len });
            }
        }
        if !radius.is_finite() || radius <= 0.0 {
            return Err(FftBenchError::InvalidRadius { radius });
        }

        // Fast pre-check before enumerating: `(±g_bound, 0, 0)` always lies in
        // the sphere, so `max_diff >= 2 * g_bound`.
        let g_bound_f = radius.floor();
        for (axis, &len) in box_dims.iter().enumerate() {
            if g_bound_f * 4.0 >= len as f64 {
                let max_diff = if g_bound_f * 2.0 <= i32::MAX as f64 {
                    (g_bound_f as i32) * 2
                } else {
                    i32::MAX
                };
                return Err(FftBenchError::AliasingBoundary {
                    axis,
                    max_diff,
                    box_len: len,
                });
            }
        }

        let g_bound = g_bound_f as i32;
        let r2 = radius * radius;
        let mut g_vecs = Vec::new();
        for g2 in -g_bound..=g_bound {
            let r2_rem2 = r2 - (g2 as f64) * (g2 as f64);
            if r2_rem2 < 0.0 {
                continue;
            }
            let b1 = r2_rem2.sqrt().floor() as i32;
            for g1 in -b1..=b1 {
                let r2_rem1 = r2_rem2 - (g1 as f64) * (g1 as f64);
                if r2_rem1 < 0.0 {
                    continue;
                }
                let b0 = r2_rem1.sqrt().floor() as i32;
                for g0 in -b0..=b0 {
                    let norm2 = (g0 as f64).mul_add(
                        g0 as f64,
                        (g1 as f64).mul_add(g1 as f64, (g2 as f64) * (g2 as f64)),
                    );
                    if norm2 <= r2 {
                        g_vecs.push([g0, g1, g2]);
                    }
                }
            }
        }

        Self::from_g_vecs(box_dims, radius, g_vecs)
    }

    /// Build a sphere from an explicit list of integer G vectors (deduplicated
    /// and canonically ordered by stick `(i2, i1)` then `g0`), validating that
    /// all component differences stay strictly below `N / 2`.
    pub fn from_g_vecs(
        box_dims: [usize; 3],
        radius: f64,
        g_vecs_in: Vec<[i32; 3]>,
    ) -> Result<Self, FftBenchError> {
        for (axis, &len) in box_dims.iter().enumerate() {
            if len < 2 {
                return Err(FftBenchError::InvalidBoxDim { axis, len });
            }
        }
        if g_vecs_in.is_empty() {
            return Err(FftBenchError::EmptySphere);
        }

        let mut g_min = [i32::MAX; 3];
        let mut g_max = [i32::MIN; 3];
        for g in &g_vecs_in {
            for d in 0..3 {
                g_min[d] = g_min[d].min(g[d]);
                g_max[d] = g_max[d].max(g[d]);
            }
        }
        for d in 0..3 {
            let max_diff = g_max[d].saturating_sub(g_min[d]);
            if (max_diff as i64) * 2 >= box_dims[d] as i64 {
                return Err(FftBenchError::AliasingBoundary {
                    axis: d,
                    max_diff,
                    box_len: box_dims[d],
                });
            }
        }

        let [n0, n1, n2] = box_dims;
        // Group unique G vectors by wrapped stick key `(i2, i1)` so sticks are
        // ordered in memory-friendly box order.
        let mut by_stick: BTreeMap<(usize, usize), (i32, i32, BTreeSet<i32>)> = BTreeMap::new();
        for [g0, g1, g2] in g_vecs_in {
            let i1 = wrap_index(g1, n1);
            let i2 = wrap_index(g2, n2);
            by_stick
                .entry((i2, i1))
                .or_insert_with(|| (g1, g2, BTreeSet::new()))
                .2
                .insert(g0);
        }

        let mut g_vecs = Vec::new();
        let mut box_indices = Vec::new();
        let mut stick_i0_indices = Vec::new();
        let mut sticks = Vec::with_capacity(by_stick.len());
        let mut active_i2_set = BTreeSet::new();

        for ((i2, i1), (g1, g2, g0s)) in by_stick {
            let stick_idx = sticks.len();
            let start = g_vecs.len();
            let box_stick_offset = (i1 + n1 * i2) * n0;
            active_i2_set.insert(i2);
            for g0 in g0s {
                let i0 = wrap_index(g0, n0);
                g_vecs.push([g0, g1, g2]);
                box_indices.push(box_stick_offset + i0);
                stick_i0_indices.push(stick_idx * n0 + i0);
            }
            let end = g_vecs.len();
            sticks.push(Stick {
                g1,
                g2,
                i1,
                i2,
                g_range: start..end,
                box_stick_offset,
            });
        }

        let active_i2: Vec<usize> = active_i2_set.into_iter().collect();
        let active_i2_ranges = contiguous_ranges(&active_i2);

        Ok(Self {
            box_dims,
            radius,
            g_vecs,
            box_indices,
            stick_i0_indices,
            sticks,
            active_i2,
            active_i2_ranges,
            g_min,
            g_max,
        })
    }

    /// Box dimensions `[n0, n1, n2]` (column-major: axis 0 is contiguous).
    pub const fn box_dims(&self) -> [usize; 3] {
        self.box_dims
    }

    /// Total number of FFT box grid points `n0 * n1 * n2`.
    pub const fn box_len(&self) -> usize {
        self.box_dims[0] * self.box_dims[1] * self.box_dims[2]
    }

    /// Cutoff radius used to construct this sphere.
    pub const fn radius(&self) -> f64 {
        self.radius
    }

    /// Total number of G vectors in the sphere.
    pub fn n_g(&self) -> usize {
        self.g_vecs.len()
    }

    /// All integer G vectors in canonical stick-grouped order.
    pub fn g_vecs(&self) -> &[[i32; 3]] {
        &self.g_vecs
    }

    /// Flat column-major box index `i0 + n0 * (i1 + n1 * i2)` for each G vector.
    pub fn box_indices(&self) -> &[usize] {
        &self.box_indices
    }

    /// Flat index `i0 + n0 * stick_idx` inside the compact `[n0, n_sticks]` buffer.
    pub fn stick_i0_indices(&self) -> &[usize] {
        &self.stick_i0_indices
    }

    /// All active `(g1, g2)` sticks along axis 0 (`|P_{12}(S)|`).
    pub fn sticks(&self) -> &[Stick] {
        &self.sticks
    }

    /// Sorted distinct wrapped `i2` indices of active slabs (`|P_2(S)|`).
    pub fn active_i2(&self) -> &[usize] {
        &self.active_i2
    }

    /// Maximal contiguous `i2` ranges covering [`Self::active_i2`].
    pub fn active_i2_ranges(&self) -> &[Range<usize>] {
        &self.active_i2_ranges
    }

    /// Minimum retained integer G component on each axis.
    pub const fn g_min(&self) -> [i32; 3] {
        self.g_min
    }

    /// Maximum retained integer G component on each axis.
    pub const fn g_max(&self) -> [i32; 3] {
        self.g_max
    }

    /// Build the stored half sphere for real Γ wavefunctions: one of each
    /// pair `±G` is kept (whole sticks except the origin stick, where only
    /// `g0 >= 0` is kept) plus the origin `G = 0`.
    pub fn real_gamma_half(&self) -> Result<Self, FftBenchError> {
        let mut half = Vec::with_capacity(self.g_vecs.len() / 2 + 1);
        for &g in &self.g_vecs {
            let keep = g[2] > 0 || (g[2] == 0 && g[1] > 0) || (g[2] == 0 && g[1] == 0 && g[0] >= 0);
            if keep {
                half.push(g);
            }
        }
        Self::from_g_vecs(self.box_dims, self.radius, half)
    }

    /// Expand a stored real-Γ half sphere back to the full integer sphere by
    /// adding every partner `-G` (the origin is kept once).
    pub fn expand_real_gamma(&self) -> Result<Self, FftBenchError> {
        let mut full = Vec::with_capacity(self.g_vecs.len() * 2);
        for &g in &self.g_vecs {
            full.push(g);
            if g != [0, 0, 0] {
                full.push([-g[0], -g[1], -g[2]]);
            }
        }
        Self::from_g_vecs(self.box_dims, self.radius, full)
    }

    /// Exact 1D FFT line counts per axis for the given [`SkipMode`].
    pub fn line_counts(&self, skip_mode: SkipMode) -> LineCounts {
        let [n0, n1, n2] = self.box_dims;
        let full_box_per_axis = [n1 * n2, n0 * n2, n0 * n1];
        let active_per_axis = match skip_mode {
            SkipMode::None => full_box_per_axis,
            SkipMode::FirstAxis => [self.sticks.len(), n0 * n2, n0 * n1],
            SkipMode::FirstTwoAxes => [self.sticks.len(), n0 * self.active_i2.len(), n0 * n1],
        };
        LineCounts {
            skip_mode,
            full_box_per_axis,
            active_per_axis,
        }
    }
}

/// Map a signed integer reciprocal coordinate `g` into `[0, n)`.
#[inline]
pub fn wrap_index(g: i32, n: usize) -> usize {
    g.rem_euclid(n as i32) as usize
}

/// Run-length encode a strictly increasing slice of indices into maximal
/// half-open contiguous ranges.
fn contiguous_ranges(sorted: &[usize]) -> Vec<Range<usize>> {
    let mut ranges = Vec::new();
    let mut iter = sorted.iter().copied();
    let Some(mut start) = iter.next() else {
        return ranges;
    };
    let mut prev = start;
    for x in iter {
        if x == prev + 1 {
            prev = x;
        } else {
            ranges.push(start..prev + 1);
            start = x;
            prev = x;
        }
    }
    ranges.push(start..prev + 1);
    ranges
}

#[cfg(test)]
mod tests;
