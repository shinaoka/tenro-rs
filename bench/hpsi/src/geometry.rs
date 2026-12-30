//! Synthetic G-sphere geometry for the full-sphere and real Γ modes.

use std::collections::HashMap;

use tenro_bench_fft::GSphere;

use crate::error::HpsiError;

/// Which representation of the wavefunction sphere is stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SphereMode {
    /// Complex coefficients on the whole sphere (always valid).
    Full,
    /// Half of the sphere for real orbitals at Γ (k = 0, scalar spinor).
    RealGamma,
}

/// Integer sphere, stored G list, box indices and kinetic energies.
#[derive(Clone, Debug)]
pub struct Geometry {
    sphere: GSphere,
    mode: SphereMode,
    n_spinor: usize,
    n_band: usize,
    k: [f64; 3],
    stored_g_vecs: Vec<[i32; 3]>,
    /// Box index for each stored G vector.
    box_index_of_stored: Vec<usize>,
    /// Box index of the partner `-G` for each stored G vector (real Γ only).
    neg_box_index_of_stored: Option<Vec<usize>>,
    /// Full-sphere index for each stored G vector.
    stored_to_full: Vec<usize>,
    /// Full-sphere index of `-G` for each full-sphere G vector (real Γ only).
    full_partner: Option<Vec<usize>>,
    /// Stored index of `G = 0` (real Γ only).
    g0_stored: Option<usize>,
    /// Kinetic energy `1/2 |k + G|^2` for each stored G vector.
    kinetic: Vec<f64>,
}

fn is_stored_real_gamma_half(g: [i32; 3]) -> bool {
    // Same whole-stick convention as `tenro_bench_fft::GSphere::real_gamma_half`:
    // keep sticks with g2 > 0, then g2 == 0 and g1 > 0, and on the origin stick
    // g0 >= 0. This keeps every non-origin stick whole, which variant (c)
    // requires for its stick-owned layout.
    g[2] > 0 || (g[2] == 0 && (g[1] > 0 || (g[1] == 0 && g[0] >= 0)))
}

fn ellipsoid_g_vecs(radii: [f64; 3]) -> Vec<[i32; 3]> {
    let bounds = radii.map(|radius| radius.floor() as i32);
    let mut g_vecs = Vec::new();
    for g2 in -bounds[2]..=bounds[2] {
        let rem2 = 1.0 - (g2 as f64 / radii[2]).powi(2);
        if rem2 < 0.0 {
            continue;
        }
        let b1 = (radii[1] * rem2.sqrt()).floor() as i32;
        for g1 in -b1..=b1 {
            let rem1 = rem2 - (g1 as f64 / radii[1]).powi(2);
            if rem1 < 0.0 {
                continue;
            }
            let b0 = (radii[0] * rem1.sqrt()).floor() as i32;
            for g0 in -b0..=b0 {
                let scaled = (g0 as f64 / radii[0]).powi(2)
                    + (g1 as f64 / radii[1]).powi(2)
                    + (g2 as f64 / radii[2]).powi(2);
                if scaled <= 1.0 {
                    g_vecs.push([g0, g1, g2]);
                }
            }
        }
    }
    g_vecs
}

impl Geometry {
    /// Build a synthetic isotropic sphere in a column-major box `[n0, n1, n2]`.
    ///
    /// For [`SphereMode::RealGamma`] the half sphere contains `G = 0` and one
    /// representative of each pair `±G`; `k` must be zero and `n_spinor` must
    /// be 1.
    pub fn new(
        box_dims: [usize; 3],
        radius: f64,
        mode: SphereMode,
        n_spinor: usize,
        n_band: usize,
        k: [f64; 3],
    ) -> Result<Self, HpsiError> {
        Self::with_g_radii(box_dims, [radius; 3], mode, n_spinor, n_band, k)
    }

    /// Build a synthetic ellipsoidal sphere in integer G indices:
    /// `(g0/r0)^2 + (g1/r1)^2 + (g2/r2)^2 <= 1`. Equal radii give the same
    /// sphere as [`Self::new`].
    ///
    /// For [`SphereMode::RealGamma`] the half sphere contains `G = 0` and one
    /// representative of each pair `±G`; `k` must be zero and `n_spinor` must
    /// be 1.
    pub fn with_g_radii(
        box_dims: [usize; 3],
        radii: [f64; 3],
        mode: SphereMode,
        n_spinor: usize,
        n_band: usize,
        k: [f64; 3],
    ) -> Result<Self, HpsiError> {
        if n_spinor == 0 || n_spinor > 2 {
            return Err(HpsiError::InvalidSpinorCount(n_spinor));
        }
        if n_band == 0 {
            return Err(HpsiError::InvalidBandCount(n_band));
        }
        if mode == SphereMode::RealGamma {
            if n_spinor != 1 {
                return Err(HpsiError::RealGammaNeedsScalarSpinor(n_spinor));
            }
            if k != [0.0, 0.0, 0.0] {
                return Err(HpsiError::RealGammaNeedsKZero { k });
            }
        }
        for radius in radii {
            if !radius.is_finite() || radius <= 0.0 {
                return Err(tenro_bench_fft::FftBenchError::InvalidRadius { radius }.into());
            }
        }

        let sphere = if radii[0] == radii[1] && radii[1] == radii[2] {
            GSphere::new(box_dims, radii[0])?
        } else {
            let radius = radii[0].max(radii[1]).max(radii[2]);
            GSphere::from_g_vecs(box_dims, radius, ellipsoid_g_vecs(radii))?
        };
        let full_g = sphere.g_vecs();
        let full_box = sphere.box_indices();
        let n_g_full = full_g.len();

        let (
            stored_g_vecs,
            box_index_of_stored,
            neg_box_index_of_stored,
            stored_to_full,
            full_partner,
            g0_stored,
        ) = match mode {
            SphereMode::Full => {
                let stored = full_g.to_vec();
                let g0 = stored.iter().position(|&g| g == [0, 0, 0]);
                (
                    stored,
                    full_box.to_vec(),
                    None,
                    (0..n_g_full).collect(),
                    None,
                    g0,
                )
            }
            SphereMode::RealGamma => {
                let mut index_of = HashMap::with_capacity(n_g_full);
                for (index, &g) in full_g.iter().enumerate() {
                    index_of.insert(g, index);
                }
                let mut partner = vec![0usize; n_g_full];
                for (index, &g) in full_g.iter().enumerate() {
                    let neg = [-g[0], -g[1], -g[2]];
                    let Some(&neg_index) = index_of.get(&neg) else {
                        return Err(HpsiError::MissingPartner(neg));
                    };
                    partner[index] = neg_index;
                }

                let mut stored_indices = Vec::new();
                for (index, &g) in full_g.iter().enumerate() {
                    if is_stored_real_gamma_half(g) {
                        stored_indices.push(index);
                    }
                }
                let stored_g_vecs: Vec<[i32; 3]> = stored_indices
                    .iter()
                    .map(|&full_index| full_g[full_index])
                    .collect();
                let box_index_of_stored: Vec<usize> = stored_indices
                    .iter()
                    .map(|&full_index| full_box[full_index])
                    .collect();
                let neg_box_index_of_stored: Vec<usize> = stored_indices
                    .iter()
                    .map(|&full_index| full_box[partner[full_index]])
                    .collect();
                let g0_stored = stored_g_vecs.iter().position(|&g| g == [0, 0, 0]);
                (
                    stored_g_vecs,
                    box_index_of_stored,
                    Some(neg_box_index_of_stored),
                    stored_indices,
                    Some(partner),
                    g0_stored,
                )
            }
        };

        let kinetic = stored_g_vecs
            .iter()
            .map(|g| {
                let q0 = k[0] + g[0] as f64;
                let q1 = k[1] + g[1] as f64;
                let q2 = k[2] + g[2] as f64;
                0.5 * (q0 * q0 + q1 * q1 + q2 * q2)
            })
            .collect();

        Ok(Self {
            sphere,
            mode,
            n_spinor,
            n_band,
            k,
            stored_g_vecs,
            box_index_of_stored,
            neg_box_index_of_stored,
            stored_to_full,
            full_partner,
            g0_stored,
            kinetic,
        })
    }

    /// Underlying full-sphere geometry.
    pub fn sphere(&self) -> &GSphere {
        &self.sphere
    }

    /// Stored sphere mode.
    pub const fn mode(&self) -> SphereMode {
        self.mode
    }

    /// Spinor axis length (1 or 2).
    pub const fn n_spinor(&self) -> usize {
        self.n_spinor
    }

    /// Number of bands in the block.
    pub const fn n_band(&self) -> usize {
        self.n_band
    }

    /// Bloch wavevector `k`.
    pub const fn k(&self) -> [f64; 3] {
        self.k
    }

    /// Number of G vectors stored in a wavefunction block (half sphere at Γ).
    pub fn stored_n_g(&self) -> usize {
        self.stored_g_vecs.len()
    }

    /// Number of G vectors in the full sphere.
    pub fn full_n_g(&self) -> usize {
        self.sphere.n_g()
    }

    /// FFT box dimensions.
    pub const fn box_dims(&self) -> [usize; 3] {
        self.sphere.box_dims()
    }

    /// Number of grid points in the FFT box.
    pub const fn box_len(&self) -> usize {
        self.sphere.box_len()
    }

    /// Integer G vectors in stored order.
    pub fn stored_g_vecs(&self) -> &[[i32; 3]] {
        &self.stored_g_vecs
    }

    /// Integer G vector at stored index `index`.
    pub fn stored_g(&self, index: usize) -> [i32; 3] {
        self.stored_g_vecs[index]
    }

    /// Box index for stored index `index`.
    pub fn box_index(&self, index: usize) -> usize {
        self.box_index_of_stored[index]
    }

    /// Box index of the partner `-G` for stored index `index` (real Γ only).
    pub fn neg_box_index(&self, index: usize) -> Option<usize> {
        self.neg_box_index_of_stored
            .as_ref()
            .map(|indices| indices[index])
    }

    /// Full-sphere index for stored index `index`.
    pub fn stored_to_full(&self, index: usize) -> usize {
        self.stored_to_full[index]
    }

    /// Full-sphere index of `-G` (real Γ only).
    pub fn full_partner(&self, full_index: usize) -> Option<usize> {
        self.full_partner
            .as_ref()
            .map(|partner| partner[full_index])
    }

    /// Stored index of `G = 0`, when present.
    pub fn g0_stored(&self) -> Option<usize> {
        self.g0_stored
    }

    /// Kinetic energies `1/2 |k + G|^2` in stored order.
    pub fn kinetic_f64(&self) -> &[f64] {
        &self.kinetic
    }
}
