//! Dense reference matrices for the small cases used in tests.
//!
//! This module is a test reference: it builds the full H and S matrices in the
//! plane-wave basis by direct Fourier sums and scalar loops, independent of the
//! FFT and projector kernels.

use std::f64::consts::TAU;

use num_complex::Complex64;

use crate::error::HpsiError;
use crate::geometry::{Geometry, SphereMode};
use crate::potential::Potential;
use crate::precision::Precision;
use crate::projectors::Projectors;
use crate::waveblock::WaveBlock;

/// Build the dense `H` and `S` matrices (column-major `[dim, dim]`, `dim =
/// full_n_g * n_spinor`) for the geometry, potential and projectors.
pub fn dense_hs_f64<T: Precision>(
    geometry: &Geometry,
    potential: &Potential<T>,
    projectors: &Projectors<T>,
) -> Result<(Vec<Complex64>, Vec<Complex64>), HpsiError> {
    let dims = geometry.box_dims();
    let [n0, n1, n2] = dims;
    let box_len = geometry.box_len();
    let n_g_full = geometry.full_n_g();
    let n_spinor = geometry.n_spinor();
    let dim = n_g_full * n_spinor;
    let n_chan = projectors.n_chan_per_atom;
    let dim_atom = n_chan * n_spinor;

    let g_vecs = geometry.sphere().g_vecs();
    let k = geometry.k();

    let fields_f64: Vec<Vec<f64>> = potential
        .fields
        .iter()
        .map(|field| field.iter().map(|value| value.cast_to_f64()).collect())
        .collect();
    let v_hat: Vec<Vec<Complex64>> = fields_f64
        .iter()
        .map(|field| direct_dft_3d_real(field, dims))
        .collect();

    let mut h = vec![Complex64::new(0.0, 0.0); dim * dim];
    let mut s = vec![Complex64::new(0.0, 0.0); dim * dim];

    // Kinetic diagonal.
    for (i, &g) in g_vecs.iter().enumerate() {
        let q0 = k[0] + g[0] as f64;
        let q1 = k[1] + g[1] as f64;
        let q2 = k[2] + g[2] as f64;
        let kinetic = 0.5 * (q0 * q0 + q1 * q1 + q2 * q2);
        for spinor in 0..n_spinor {
            let row = i + n_g_full * spinor;
            h[row + dim * row] += Complex64::new(kinetic, 0.0);
            s[row + dim * row] += Complex64::new(1.0, 0.0);
        }
    }

    // Local potential matrix elements V_{G - G'}.
    for (i, &gi) in g_vecs.iter().enumerate() {
        for (j, &gj) in g_vecs.iter().enumerate() {
            let d0 = (gi[0] - gj[0]).rem_euclid(n0 as i32) as usize;
            let d1 = (gi[1] - gj[1]).rem_euclid(n1 as i32) as usize;
            let d2 = (gi[2] - gj[2]).rem_euclid(n2 as i32) as usize;
            let box_index = d0 + n0 * (d1 + n1 * d2);
            debug_assert!(box_index < box_len);
            if n_spinor == 1 {
                let value = v_hat[0][box_index];
                let row = i;
                let col = j;
                h[row + dim * col] += value;
            } else {
                let v0 = v_hat[0][box_index];
                let vx = v_hat[1][box_index];
                let vy = v_hat[2][box_index];
                let vz = v_hat[3][box_index];
                for s_row in 0..2 {
                    for s_col in 0..2 {
                        let value = match (s_row, s_col) {
                            (0, 0) => v0 + vz,
                            (0, 1) => vx - Complex64::new(0.0, 1.0) * vy,
                            (1, 0) => vx + Complex64::new(0.0, 1.0) * vy,
                            (1, 1) => v0 - vz,
                            _ => unreachable!(),
                        };
                        let row = i + n_g_full * s_row;
                        let col = j + n_g_full * s_col;
                        h[row + dim * col] += value;
                    }
                }
            }
        }
    }

    // Nonlocal projectors: sum over atoms of B_a D_a B_a† and B_a q_a B_a†.
    let full_b = full_projector_matrix(geometry, projectors)?;
    let blocks = atom_blocks_f64(projectors);
    for (atom, (d_block, q_block)) in blocks.iter().enumerate() {
        let p_offset = atom * n_chan;
        for i in 0..n_g_full {
            for j in 0..n_g_full {
                for s_row in 0..n_spinor {
                    for s_col in 0..n_spinor {
                        let row_p = s_row;
                        let col_p = s_col;
                        let mut h_sum = Complex64::new(0.0, 0.0);
                        let mut s_sum = Complex64::new(0.0, 0.0);
                        for c_out in 0..n_chan {
                            let b_i = full_b[i + n_g_full * (p_offset + c_out)];
                            let r = c_out + n_chan * row_p;
                            for c_in in 0..n_chan {
                                let b_j_conj = full_b[j + n_g_full * (p_offset + c_in)].conj();
                                let c = c_in + n_chan * col_p;
                                let factor = b_i * b_j_conj;
                                h_sum += factor * d_block[r + dim_atom * c];
                                s_sum += factor * q_block[r + dim_atom * c];
                            }
                        }
                        let row = i + n_g_full * s_row;
                        let col = j + n_g_full * s_col;
                        h[row + dim * col] += h_sum;
                        s[row + dim * col] += s_sum;
                    }
                }
            }
        }
    }

    Ok((h, s))
}

/// Apply the dense H and S matrices to `psi` and return both outputs in the
/// wavefunction block layout (converted to `f64`).
pub fn dense_apply_f64<T: Precision>(
    geometry: &Geometry,
    potential: &Potential<T>,
    projectors: &Projectors<T>,
    psi: &WaveBlock<T>,
) -> Result<(Vec<Complex64>, Vec<Complex64>), HpsiError> {
    let (h, s) = dense_hs_f64(geometry, potential, projectors)?;
    let n_g_full = geometry.full_n_g();
    let n_spinor = geometry.n_spinor();
    let n_band = geometry.n_band();
    let dim = n_g_full * n_spinor;
    let n_g_stored = geometry.stored_n_g();

    let psi_data: Vec<Complex64> = psi
        .data()
        .iter()
        .map(|value| Complex64::new(value.re.cast_to_f64(), value.im.cast_to_f64()))
        .collect();

    let psi_full = match geometry.mode() {
        SphereMode::Full => psi_data.clone(),
        SphereMode::RealGamma => {
            let mut full = vec![Complex64::new(0.0, 0.0); n_g_full * n_band];
            for band in 0..n_band {
                for stored in 0..n_g_stored {
                    let full_index = geometry.stored_to_full(stored);
                    let neg_index = geometry
                        .full_partner(full_index)
                        .ok_or(HpsiError::MissingPartner([0, 0, 0]))?;
                    let value = psi_data[stored + n_g_stored * band];
                    full[full_index + n_g_full * band] = value;
                    if neg_index != full_index {
                        full[neg_index + n_g_full * band] = value.conj();
                    }
                }
            }
            full
        }
    };

    let mut h_full = vec![Complex64::new(0.0, 0.0); dim * n_band];
    let mut s_full = vec![Complex64::new(0.0, 0.0); dim * n_band];
    for band in 0..n_band {
        for row in 0..dim {
            let mut h_sum = Complex64::new(0.0, 0.0);
            let mut s_sum = Complex64::new(0.0, 0.0);
            for col in 0..dim {
                let value = psi_full[col + dim * band];
                h_sum += h[row + dim * col] * value;
                s_sum += s[row + dim * col] * value;
            }
            h_full[row + dim * band] = h_sum;
            s_full[row + dim * band] = s_sum;
        }
    }

    match geometry.mode() {
        SphereMode::Full => Ok((h_full, s_full)),
        SphereMode::RealGamma => {
            let mut h_half = vec![Complex64::new(0.0, 0.0); n_g_stored * n_band];
            let mut s_half = vec![Complex64::new(0.0, 0.0); n_g_stored * n_band];
            for band in 0..n_band {
                for stored in 0..n_g_stored {
                    let full_index = geometry.stored_to_full(stored);
                    h_half[stored + n_g_stored * band] = h_full[full_index + n_g_full * band];
                    s_half[stored + n_g_stored * band] = s_full[full_index + n_g_full * band];
                }
            }
            Ok((h_half, s_half))
        }
    }
}

/// Full-sphere projector matrix `[full_n_g, n_proj]` in `f64`, reconstructing
/// `B(-G) = B(G)^*` in real Γ mode.
pub fn full_projector_matrix<T: Precision>(
    geometry: &Geometry,
    projectors: &Projectors<T>,
) -> Result<Vec<Complex64>, HpsiError> {
    let n_g_full = geometry.full_n_g();
    let n_g_stored = geometry.stored_n_g();
    let n_proj = projectors.n_proj();
    let mut full = vec![Complex64::new(0.0, 0.0); n_g_full * n_proj];
    let n_chan = projectors.n_chan_per_atom;
    for chunk in &projectors.chunks {
        let n_proj_chunk = chunk.atom_range.len() * n_chan;
        for local_p in 0..n_proj_chunk {
            let global_p = chunk.atom_range.start * n_chan + local_p;
            for stored in 0..n_g_stored {
                let raw = chunk.b[stored + n_g_stored * local_p];
                let value = Complex64::new(raw.re.cast_to_f64(), raw.im.cast_to_f64());
                match geometry.mode() {
                    SphereMode::Full => {
                        full[stored + n_g_full * global_p] = value;
                    }
                    SphereMode::RealGamma => {
                        let full_index = geometry.stored_to_full(stored);
                        let neg_index = geometry
                            .full_partner(full_index)
                            .ok_or(HpsiError::MissingPartner([0, 0, 0]))?;
                        full[full_index + n_g_full * global_p] = value;
                        if neg_index != full_index {
                            full[neg_index + n_g_full * global_p] = value.conj();
                        }
                    }
                }
            }
        }
    }
    Ok(full)
}

/// Per-atom `(D, q)` blocks in `f64`, in atom order.
pub fn atom_blocks_f64<T: Precision>(
    projectors: &Projectors<T>,
) -> Vec<(Vec<Complex64>, Vec<Complex64>)> {
    let mut blocks = Vec::with_capacity(projectors.n_atoms);
    for chunk in &projectors.chunks {
        for (d, q) in chunk.d.iter().zip(chunk.q.iter()) {
            let d_f64 = d
                .iter()
                .map(|value| Complex64::new(value.re.cast_to_f64(), value.im.cast_to_f64()))
                .collect();
            let q_f64 = q
                .iter()
                .map(|value| Complex64::new(value.re.cast_to_f64(), value.im.cast_to_f64()))
                .collect();
            blocks.push((d_f64, q_f64));
        }
    }
    blocks
}

/// Exact separable 3D forward DFT of a real grid with `1 / N` normalization:
/// `V_hat[k] = (1 / (n0 n1 n2)) sum_r V[r] exp(-2 pi i k . r / N)`.
/// Same convention as `bench/fft/src/reference.rs`.
fn direct_dft_3d_real(v_real: &[f64], [n0, n1, n2]: [usize; 3]) -> Vec<Complex64> {
    let mut tmp0 = vec![Complex64::new(0.0, 0.0); n0 * n1 * n2];
    for i2 in 0..n2 {
        for i1 in 0..n1 {
            let base = (i1 + n1 * i2) * n0;
            for k0 in 0..n0 {
                let mut acc = Complex64::new(0.0, 0.0);
                let factor = -TAU * (k0 as f64) / (n0 as f64);
                for r0 in 0..n0 {
                    let (sin, cos) = (factor * r0 as f64).sin_cos();
                    let val = v_real[base + r0];
                    acc += Complex64::new(val * cos, val * sin);
                }
                tmp0[base + k0] = acc;
            }
        }
    }

    let mut tmp1 = vec![Complex64::new(0.0, 0.0); n0 * n1 * n2];
    for i2 in 0..n2 {
        for k0 in 0..n0 {
            for k1 in 0..n1 {
                let mut acc = Complex64::new(0.0, 0.0);
                let factor = -TAU * (k1 as f64) / (n1 as f64);
                for r1 in 0..n1 {
                    let (sin, cos) = (factor * r1 as f64).sin_cos();
                    let w = Complex64::new(cos, sin);
                    acc += tmp0[k0 + n0 * (r1 + n1 * i2)] * w;
                }
                tmp1[k0 + n0 * (k1 + n1 * i2)] = acc;
            }
        }
    }

    let inv_n = 1.0 / ((n0 * n1 * n2) as f64);
    let mut out = vec![Complex64::new(0.0, 0.0); n0 * n1 * n2];
    for k1 in 0..n1 {
        for k0 in 0..n0 {
            for k2 in 0..n2 {
                let mut acc = Complex64::new(0.0, 0.0);
                let factor = -TAU * (k2 as f64) / (n2 as f64);
                for r2 in 0..n2 {
                    let (sin, cos) = (factor * r2 as f64).sin_cos();
                    let w = Complex64::new(cos, sin);
                    acc += tmp1[k0 + n0 * (k1 + n1 * r2)] * w;
                }
                out[k0 + n0 * (k1 + n1 * k2)] = acc * inv_n;
            }
        }
    }
    out
}
