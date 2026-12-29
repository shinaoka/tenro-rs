//! Common start and end G-distributed wavefunction layout (the layout of GEMM)
//! and the band-distributed layout used by variant (a).

use std::ops::Range;

use num_complex::Complex64;

use crate::error::FftBenchError;
use crate::sphere::GSphere;

/// Common start and end distribution of wavefunction coefficients `[G_local, n_bands]`
/// (column-major) across ranks, matching the G-distributed layout of GEMM.
///
/// Whole axis-0 sticks are assigned to ranks by greedy load balancing on stick
/// length so that every rank holds nearly `N_G / nranks` G vectors while
/// keeping sticks intact for sphere-column variants.
#[derive(Clone, Debug)]
pub struct GDistributedLayout {
    n_g_global: usize,
    n_bands: usize,
    nranks: usize,
    rank: usize,
    /// For each rank `r`, the global sphere indices owned by rank `r`.
    rank_g_indices: Vec<Vec<usize>>,
    /// Prefix sums of `rank_g_indices[r].len()`, length `nranks + 1`.
    rank_g_offsets: Vec<usize>,
    /// Global sphere index for each position `0..n_g_global` in the rank-grouped
    /// order `[rank 0's Gs, rank 1's Gs, ..., rank (P-1)'s Gs]`.
    perm_to_global: Vec<usize>,
    /// Precomputed flat box indices in rank-grouped G order.
    perm_box_indices: Vec<usize>,
    /// Precomputed flat stick-buffer indices in rank-grouped G order.
    perm_stick_i0_indices: Vec<usize>,
}

impl GDistributedLayout {
    /// Partition `sphere` across `nranks` for `n_bands` bands, from the view of `rank`.
    pub fn new(
        sphere: &GSphere,
        n_bands: usize,
        nranks: usize,
        rank: usize,
    ) -> Result<Self, FftBenchError> {
        if n_bands == 0 {
            return Err(FftBenchError::InvalidBandCount(n_bands));
        }
        if nranks == 0 {
            return Err(FftBenchError::InvalidRankCount(nranks));
        }
        if rank >= nranks {
            return Err(FftBenchError::InvalidRank { rank, nranks });
        }

        // Greedy assignment of whole sticks by descending length (ties broken
        // deterministically by stick index in canonical `(i2, i1)` order).
        let mut stick_order: Vec<usize> = (0..sphere.sticks().len()).collect();
        stick_order.sort_by(|&a, &b| {
            let la = sphere.sticks()[a].g_range.len();
            let lb = sphere.sticks()[b].g_range.len();
            lb.cmp(&la).then_with(|| a.cmp(&b))
        });

        let mut rank_sticks: Vec<Vec<usize>> = vec![Vec::new(); nranks];
        let mut rank_loads = vec![0usize; nranks];
        for stick_idx in stick_order {
            let stick_len = sphere.sticks()[stick_idx].g_range.len();
            let target = (0..nranks)
                .min_by_key(|&r| (rank_loads[r], r))
                .expect("nranks >= 1");
            rank_sticks[target].push(stick_idx);
            rank_loads[target] += stick_len;
        }

        let mut rank_g_indices = Vec::with_capacity(nranks);
        let mut rank_g_offsets = Vec::with_capacity(nranks + 1);
        let mut perm_to_global = Vec::with_capacity(sphere.n_g());
        let mut perm_box_indices = Vec::with_capacity(sphere.n_g());
        let mut perm_stick_i0_indices = Vec::with_capacity(sphere.n_g());

        let mut offset = 0usize;
        rank_g_offsets.push(0);
        for mut sticks_on_rank in rank_sticks {
            // Keep sticks on each rank in canonical `(i2, i1)` order.
            sticks_on_rank.sort_unstable();
            let mut g_list = Vec::new();
            for stick_idx in sticks_on_rank {
                for g_idx in sphere.sticks()[stick_idx].g_range.clone() {
                    g_list.push(g_idx);
                    perm_to_global.push(g_idx);
                    perm_box_indices.push(sphere.box_indices()[g_idx]);
                    perm_stick_i0_indices.push(sphere.stick_i0_indices()[g_idx]);
                }
            }
            offset += g_list.len();
            rank_g_offsets.push(offset);
            rank_g_indices.push(g_list);
        }

        debug_assert_eq!(offset, sphere.n_g());

        Ok(Self {
            n_g_global: sphere.n_g(),
            n_bands,
            nranks,
            rank,
            rank_g_indices,
            rank_g_offsets,
            perm_to_global,
            perm_box_indices,
            perm_stick_i0_indices,
        })
    }

    /// Total number of G vectors in the sphere across all ranks.
    pub const fn n_g_global(&self) -> usize {
        self.n_g_global
    }

    /// Number of G vectors owned by `self.rank()`.
    pub fn n_g_local(&self) -> usize {
        self.rank_g_indices[self.rank].len()
    }

    /// Number of G vectors owned by `rank`.
    pub fn n_g_of_rank(&self, rank: usize) -> usize {
        self.rank_g_indices[rank].len()
    }

    /// Total number of bands in the block.
    pub const fn n_bands(&self) -> usize {
        self.n_bands
    }

    /// Communicator size for this layout.
    pub const fn nranks(&self) -> usize {
        self.nranks
    }

    /// Local rank index.
    pub const fn rank(&self) -> usize {
        self.rank
    }

    /// Global sphere indices owned by `self.rank()`.
    pub fn local_g_indices(&self) -> &[usize] {
        &self.rank_g_indices[self.rank]
    }

    /// Global sphere indices owned by `rank`.
    pub fn rank_g_indices(&self, rank: usize) -> &[usize] {
        &self.rank_g_indices[rank]
    }

    /// Prefix offsets `rank_g_offsets[r]..rank_g_offsets[r + 1]` in the
    /// rank-grouped G order.
    pub fn rank_g_offsets(&self) -> &[usize] {
        &self.rank_g_offsets
    }

    /// Mapping from rank-grouped G index `0..n_g_global` to canonical global
    /// sphere index.
    pub fn perm_to_global(&self) -> &[usize] {
        &self.perm_to_global
    }

    /// Flat box indices in rank-grouped G order (used directly by variant (a)
    /// scatter/gather).
    pub fn perm_box_indices(&self) -> &[usize] {
        &self.perm_box_indices
    }

    /// Flat `[n0, n_sticks]` stick-buffer indices in rank-grouped G order.
    pub fn perm_stick_i0_indices(&self) -> &[usize] {
        &self.perm_stick_i0_indices
    }

    /// Number of complex elements stored on this rank (`n_g_local * n_bands`).
    pub fn local_len(&self) -> usize {
        self.n_g_local() * self.n_bands
    }
}

/// Contiguous balanced partition of bands across ranks for variant (a).
#[derive(Clone, Debug)]
pub struct BandDistribution {
    n_bands: usize,
    nranks: usize,
    rank: usize,
    band_ranges: Vec<Range<usize>>,
}

impl BandDistribution {
    /// Partition `n_bands` across `nranks` into contiguous ranges.
    ///
    /// When `nranks > n_bands`, trailing ranks receive an empty range `n_bands..n_bands`.
    pub fn new(n_bands: usize, nranks: usize, rank: usize) -> Result<Self, FftBenchError> {
        if n_bands == 0 {
            return Err(FftBenchError::InvalidBandCount(n_bands));
        }
        if nranks == 0 {
            return Err(FftBenchError::InvalidRankCount(nranks));
        }
        if rank >= nranks {
            return Err(FftBenchError::InvalidRank { rank, nranks });
        }
        let base = n_bands / nranks;
        let rem = n_bands % nranks;
        let mut band_ranges = Vec::with_capacity(nranks);
        let mut start = 0usize;
        for r in 0..nranks {
            let count = base + usize::from(r < rem);
            band_ranges.push(start..start + count);
            start += count;
        }
        Ok(Self {
            n_bands,
            nranks,
            rank,
            band_ranges,
        })
    }

    /// Total bands across all ranks.
    pub const fn n_bands(&self) -> usize {
        self.n_bands
    }

    /// Communicator size.
    pub const fn nranks(&self) -> usize {
        self.nranks
    }

    /// Local rank index.
    pub const fn rank(&self) -> usize {
        self.rank
    }

    /// Global band range owned by `rank`.
    pub fn band_range(&self, rank: usize) -> Range<usize> {
        self.band_ranges[rank].clone()
    }

    /// Global band range owned by this rank.
    pub fn local_band_range(&self) -> Range<usize> {
        self.band_ranges[self.rank].clone()
    }

    /// Number of bands owned by this rank.
    pub fn n_bands_local(&self) -> usize {
        self.band_ranges[self.rank].len()
    }

    /// Maximum number of bands owned by any rank (`ceil(n_bands / nranks)`).
    pub const fn max_bands_local(&self) -> usize {
        self.n_bands.div_ceil(self.nranks)
    }
}

/// Wavefunction block stored in the common G-distributed layout `[n_g_local, n_bands]`
/// (column-major: band `b` occupies `b * n_g_local .. (b + 1) * n_g_local`).
#[derive(Clone, Debug)]
pub struct WaveBlockG {
    n_g_local: usize,
    n_bands: usize,
    data: Vec<Complex64>,
}

impl WaveBlockG {
    /// Allocate a zero-filled block for `layout`.
    pub fn zeros(layout: &GDistributedLayout) -> Self {
        Self {
            n_g_local: layout.n_g_local(),
            n_bands: layout.n_bands(),
            data: vec![Complex64::new(0.0, 0.0); layout.local_len()],
        }
    }

    /// Wrap an existing `[n_g_local, n_bands]` column-major buffer.
    pub fn from_vec(
        layout: &GDistributedLayout,
        data: Vec<Complex64>,
    ) -> Result<Self, FftBenchError> {
        let expected = layout.local_len();
        if data.len() != expected {
            return Err(FftBenchError::WavefunctionLenMismatch {
                expected,
                actual: data.len(),
            });
        }
        Ok(Self {
            n_g_local: layout.n_g_local(),
            n_bands: layout.n_bands(),
            data,
        })
    }

    /// Deterministically populate a rank-independent synthetic wavefunction
    /// from `(g_vec, band, seed)` so that serial and multi-rank runs start from
    /// the exact same global coefficients.
    pub fn synthetic(sphere: &GSphere, layout: &GDistributedLayout, seed: u64) -> Self {
        let n_g_local = layout.n_g_local();
        let n_bands = layout.n_bands();
        let mut data = vec![Complex64::new(0.0, 0.0); n_g_local * n_bands];
        let g_vecs = sphere.g_vecs();
        for band in 0..n_bands {
            let col = &mut data[band * n_g_local..(band + 1) * n_g_local];
            for (lg, &g_idx) in layout.local_g_indices().iter().enumerate() {
                col[lg] = synthetic_coeff(g_vecs[g_idx], band, seed);
            }
        }
        Self {
            n_g_local,
            n_bands,
            data,
        }
    }

    /// Deterministically populate a real-Γ half-sphere block from
    /// `(g_vec, band, seed)`, keeping the `G = 0` coefficient real.
    pub fn synthetic_real_gamma(sphere: &GSphere, layout: &GDistributedLayout, seed: u64) -> Self {
        let mut block = Self::synthetic(sphere, layout, seed);
        let n_g_local = layout.n_g_local();
        let g_vecs = sphere.g_vecs();
        for band in 0..layout.n_bands() {
            let col = &mut block.data[band * n_g_local..(band + 1) * n_g_local];
            for (lg, &g_idx) in layout.local_g_indices().iter().enumerate() {
                if g_vecs[g_idx] == [0, 0, 0] {
                    col[lg].im = 0.0;
                }
            }
        }
        block
    }

    /// Number of local G rows on this rank.
    pub const fn n_g_local(&self) -> usize {
        self.n_g_local
    }

    /// Total number of bands.
    pub const fn n_bands(&self) -> usize {
        self.n_bands
    }

    /// Flat column-major data slice `[n_g_local, n_bands]`.
    pub fn as_slice(&self) -> &[Complex64] {
        &self.data
    }

    /// Mutable flat column-major data slice `[n_g_local, n_bands]`.
    pub fn as_mut_slice(&mut self) -> &mut [Complex64] {
        &mut self.data
    }

    /// Local G column for a single `band`.
    pub fn band_slice(&self, band: usize) -> &[Complex64] {
        let start = band * self.n_g_local;
        &self.data[start..start + self.n_g_local]
    }
}

/// Deterministic smooth real-space potential `V(r)` on a column-major `[n0, n1, n2]` box.
pub fn synthetic_potential(box_dims: [usize; 3], seed: u64) -> Vec<f64> {
    let [n0, n1, n2] = box_dims;
    let mut v = vec![0.0_f64; n0 * n1 * n2];
    let phase = (seed as f64) * 0.37;
    for i2 in 0..n2 {
        let z = 2.0 * std::f64::consts::PI * (i2 as f64) / (n2 as f64);
        for i1 in 0..n1 {
            let y = 2.0 * std::f64::consts::PI * (i1 as f64) / (n1 as f64);
            for i0 in 0..n0 {
                let x = 2.0 * std::f64::consts::PI * (i0 as f64) / (n0 as f64);
                let idx = i0 + n0 * (i1 + n1 * i2);
                v[idx] = 0.5
                    + 0.35 * (x + 2.0 * y - z + phase).cos()
                    + 0.25 * (2.0 * x - y + 3.0 * z - 0.5 * phase).sin()
                    + 0.15 * (x * 3.0 + z * 2.0).cos() * (y + phase).sin();
            }
        }
    }
    v
}

/// Pure deterministic complex coefficient from `(g_vec, band, seed)`.
pub fn synthetic_coeff(g: [i32; 3], band: usize, seed: u64) -> Complex64 {
    let key = splitmix64(
        seed.wrapping_add((band as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
            ^ ((g[0] as i64 as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9))
            ^ ((g[1] as i64 as u64).wrapping_mul(0x94D0_49BB_1331_11EB))
            ^ ((g[2] as i64 as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93)),
    );
    let key2 = splitmix64(key.wrapping_add(1));
    let u0 = ((key >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)) * 2.0 - 1.0;
    let u1 = ((key2 >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)) * 2.0 - 1.0;
    let g2 = (g[0] as f64).mul_add(
        g[0] as f64,
        (g[1] as f64).mul_add(g[1] as f64, (g[2] as f64) * (g[2] as f64)),
    );
    let decay = 1.0 / (1.0 + 0.25 * g2);
    Complex64::new(u0 * decay, u1 * decay)
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}
