//! Synthetic projector blocks grouped in chunks of atoms.

use std::ops::Range;

use num_complex::Complex;

use crate::error::HpsiError;
use crate::geometry::{Geometry, SphereMode};
use crate::precision::Precision;

/// One chunk of atoms with its projector matrix `B` and per-atom `D`, `q` blocks.
#[derive(Clone, Debug)]
pub struct ProjectorChunk<T: Precision> {
    /// Global atom indices covered by this chunk.
    pub atom_range: Range<usize>,
    /// Projector matrix `[stored G, projector]` in column-major order.
    pub b: Vec<Complex<T>>,
    /// `D` blocks per atom in this chunk, column-major `[dim_atom, dim_atom]`.
    pub d: Vec<Vec<Complex<T>>>,
    /// `q` blocks per atom in this chunk, column-major `[dim_atom, dim_atom]`.
    pub q: Vec<Vec<Complex<T>>>,
}

/// Chunked synthetic projectors with `D` and `q` block diagonal in atoms.
#[derive(Clone, Debug)]
pub struct Projectors<T: Precision> {
    /// Projector chunks in increasing atom order.
    pub chunks: Vec<ProjectorChunk<T>>,
    /// Total number of atoms.
    pub n_atoms: usize,
    /// Number of projector channels per atom.
    pub n_chan_per_atom: usize,
    /// Spinor axis length of the blocks.
    pub n_spinor: usize,
}

impl<T: Precision> Projectors<T> {
    /// Deterministic synthetic projectors.
    ///
    /// In real Γ mode `B` at `G = 0` is real and `D`/`q` are real symmetric;
    /// the full-sphere `B` is then recovered by `B(-G) = B(G)^*`. In the
    /// full-sphere mode `B` is arbitrary complex and `D`/`q` are Hermitian, with
    /// `q` positive semidefinite.
    pub fn synthetic(
        geometry: &Geometry,
        n_atoms: usize,
        n_chan_per_atom: usize,
        chunk_atoms: usize,
        seed: u64,
    ) -> Result<Self, HpsiError> {
        if n_atoms == 0 {
            return Err(HpsiError::InvalidAtomCount(n_atoms));
        }
        if n_chan_per_atom == 0 {
            return Err(HpsiError::InvalidChannelCount(n_chan_per_atom));
        }
        if chunk_atoms == 0 {
            return Err(HpsiError::InvalidChunkSize(chunk_atoms));
        }
        let n_spinor = geometry.n_spinor();
        let n_g = geometry.stored_n_g();
        let real_gamma = geometry.mode() == SphereMode::RealGamma;
        let dim_atom = n_chan_per_atom * n_spinor;

        let mut chunks = Vec::new();
        let mut atom_start = 0usize;
        while atom_start < n_atoms {
            let atom_end = (atom_start + chunk_atoms).min(n_atoms);
            let atoms_in_chunk = atom_end - atom_start;
            let n_proj_chunk = atoms_in_chunk * n_chan_per_atom;

            let mut b = vec![Complex::new(T::zero(), T::zero()); n_g * n_proj_chunk];
            for local_p in 0..n_proj_chunk {
                let global_p = atom_start * n_chan_per_atom + local_p;
                for g in 0..n_g {
                    let g_vec = geometry.stored_g(g);
                    let raw = tenro_bench_fft::synthetic_coeff(
                        g_vec,
                        global_p,
                        seed ^ 0xB5AD_4ECE_DA1C_E2A9,
                    );
                    let value = if real_gamma && g_vec == [0, 0, 0] {
                        Complex::new(T::cast_from_f64(raw.re), T::zero())
                    } else {
                        Complex::new(T::cast_from_f64(raw.re), T::cast_from_f64(raw.im))
                    };
                    b[g + n_g * local_p] = value;
                }
            }

            let mut d_blocks = Vec::with_capacity(atoms_in_chunk);
            let mut q_blocks = Vec::with_capacity(atoms_in_chunk);
            for local_atom in 0..atoms_in_chunk {
                let atom = atom_start + local_atom;
                let mut state = seed
                    ^ ((atom as u64).wrapping_add(1)).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    ^ 0x243F_6A88_85A3_08D3;
                let (d, q) = synthetic_atom_blocks(dim_atom, real_gamma, &mut state);
                let d = d
                    .into_iter()
                    .map(|z| Complex::new(T::cast_from_f64(z.re), T::cast_from_f64(z.im)))
                    .collect();
                let q = q
                    .into_iter()
                    .map(|z| Complex::new(T::cast_from_f64(z.re), T::cast_from_f64(z.im)))
                    .collect();
                d_blocks.push(d);
                q_blocks.push(q);
            }

            chunks.push(ProjectorChunk {
                atom_range: atom_start..atom_end,
                b,
                d: d_blocks,
                q: q_blocks,
            });
            atom_start = atom_end;
        }

        Ok(Self {
            chunks,
            n_atoms,
            n_chan_per_atom,
            n_spinor,
        })
    }

    /// Total number of projectors across all atoms.
    pub fn n_proj(&self) -> usize {
        self.n_atoms * self.n_chan_per_atom
    }

    /// Validate chunk structure, matrix lengths and mode compatibility.
    ///
    /// In real Γ mode `D` and `q` are required to be real symmetric (as
    /// generated by [`Self::synthetic`]), and `B` at `G = 0` must be real; in
    /// the full-sphere mode `D` and `q` are required to be Hermitian. The
    /// partner `B(-G) = B(G)^*` is reconstructed by the dense reference and by
    /// the full-sphere comparison.
    pub fn validate(&self, geometry: &Geometry) -> Result<(), HpsiError> {
        if self.n_spinor != geometry.n_spinor() {
            return Err(HpsiError::ProjectorMismatch {
                context: "spinor dimension",
                expected: geometry.n_spinor(),
                actual: self.n_spinor,
            });
        }
        let n_g = geometry.stored_n_g();
        let dim_atom = self.n_chan_per_atom * self.n_spinor;
        let mut next_atom = 0usize;
        for chunk in &self.chunks {
            if chunk.atom_range.start != next_atom {
                return Err(HpsiError::ProjectorMismatch {
                    context: "contiguous atom ranges",
                    expected: next_atom,
                    actual: chunk.atom_range.start,
                });
            }
            let atoms_in_chunk = chunk.atom_range.len();
            let n_proj_chunk = atoms_in_chunk * self.n_chan_per_atom;
            let expected_b = n_g * n_proj_chunk;
            if chunk.b.len() != expected_b {
                return Err(HpsiError::ProjectorMismatch {
                    context: "B buffer length",
                    expected: expected_b,
                    actual: chunk.b.len(),
                });
            }
            if chunk.d.len() != atoms_in_chunk {
                return Err(HpsiError::ProjectorMismatch {
                    context: "D block count",
                    expected: atoms_in_chunk,
                    actual: chunk.d.len(),
                });
            }
            if chunk.q.len() != atoms_in_chunk {
                return Err(HpsiError::ProjectorMismatch {
                    context: "q block count",
                    expected: atoms_in_chunk,
                    actual: chunk.q.len(),
                });
            }
            let expected_block = dim_atom * dim_atom;
            for block in chunk.d.iter().chain(chunk.q.iter()) {
                if block.len() != expected_block {
                    return Err(HpsiError::ProjectorMismatch {
                        context: "atom block length",
                        expected: expected_block,
                        actual: block.len(),
                    });
                }
            }
            next_atom = chunk.atom_range.end;
        }
        if next_atom != self.n_atoms {
            return Err(HpsiError::ProjectorMismatch {
                context: "atom coverage",
                expected: self.n_atoms,
                actual: next_atom,
            });
        }
        match geometry.mode() {
            SphereMode::RealGamma => {
                let g0 = geometry
                    .g0_stored()
                    .ok_or(HpsiError::MissingPartner([0, 0, 0]))?;
                for chunk in &self.chunks {
                    let n_proj_chunk = chunk.atom_range.len() * self.n_chan_per_atom;
                    for local_p in 0..n_proj_chunk {
                        if chunk.b[g0 + n_g * local_p].im != T::zero() {
                            return Err(HpsiError::RealGammaRequiresReal {
                                context: "projector B at G = 0",
                            });
                        }
                    }
                    for block in chunk.d.iter() {
                        if block.iter().any(|value| value.im != T::zero()) {
                            return Err(HpsiError::RealGammaRequiresReal { context: "D block" });
                        }
                        if !is_real_symmetric(block, dim_atom) {
                            return Err(HpsiError::RealGammaRequiresSymmetric {
                                context: "D block",
                            });
                        }
                    }
                    for block in chunk.q.iter() {
                        if block.iter().any(|value| value.im != T::zero()) {
                            return Err(HpsiError::RealGammaRequiresReal { context: "q block" });
                        }
                        if !is_real_symmetric(block, dim_atom) {
                            return Err(HpsiError::RealGammaRequiresSymmetric {
                                context: "q block",
                            });
                        }
                    }
                }
            }
            SphereMode::Full => {
                for chunk in &self.chunks {
                    for block in chunk.d.iter() {
                        if !is_hermitian(block, dim_atom) {
                            return Err(HpsiError::ProjectorRequiresHermitian {
                                context: "D block",
                            });
                        }
                    }
                    for block in chunk.q.iter() {
                        if !is_hermitian(block, dim_atom) {
                            return Err(HpsiError::ProjectorRequiresHermitian {
                                context: "q block",
                            });
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Maximum projector count in any chunk.
    pub fn max_chunk_proj(&self) -> usize {
        self.chunks
            .iter()
            .map(|chunk| chunk.atom_range.len() * self.n_chan_per_atom)
            .max()
            .unwrap_or(0)
    }
}

fn is_real_symmetric<T: Precision>(block: &[Complex<T>], dim: usize) -> bool {
    for col in 0..dim {
        for row in 0..dim {
            let a = block[row + dim * col];
            let b = block[col + dim * row];
            if a.im != T::zero() || b.im != T::zero() || a.re != b.re {
                return false;
            }
        }
    }
    true
}

fn is_hermitian<T: Precision>(block: &[Complex<T>], dim: usize) -> bool {
    for col in 0..dim {
        for row in 0..dim {
            if block[row + dim * col] != block[col + dim * row].conj() {
                return false;
            }
        }
    }
    true
}

fn synthetic_atom_blocks(
    dim: usize,
    real: bool,
    state: &mut u64,
) -> (Vec<Complex<f64>>, Vec<Complex<f64>>) {
    let mut raw = vec![Complex::new(0.0, 0.0); dim * dim];
    for col in 0..dim {
        for row in 0..dim {
            raw[row + dim * col] = next_complex(state, real);
        }
    }
    let mut d = vec![Complex::new(0.0, 0.0); dim * dim];
    for col in 0..dim {
        for row in 0..dim {
            let a = raw[row + dim * col];
            let b = raw[col + dim * row].conj();
            d[row + dim * col] = (a + b) * 0.5;
        }
    }

    let mut a = vec![Complex::new(0.0, 0.0); dim * dim];
    for col in 0..dim {
        for row in 0..dim {
            a[row + dim * col] = next_complex(state, real);
        }
    }
    let scale = 1.0 / dim as f64;
    let mut q = vec![Complex::new(0.0, 0.0); dim * dim];
    for col in 0..dim {
        for row in 0..dim {
            let mut sum = Complex::new(0.0, 0.0);
            for k in 0..dim {
                let left = a[row + dim * k];
                let right = if real {
                    a[col + dim * k]
                } else {
                    a[col + dim * k].conj()
                };
                sum += left * right;
            }
            q[row + dim * col] = sum * scale;
        }
    }
    (d, q)
}

fn next_complex(state: &mut u64, real: bool) -> Complex<f64> {
    let re = next_unit(state);
    let im = if real { 0.0 } else { next_unit(state) };
    Complex::new(re, im)
}

fn next_unit(state: &mut u64) -> f64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    ((z >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)) * 2.0 - 1.0
}
