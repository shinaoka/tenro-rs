//! Direct dense G-space reference for the local potential operator
//! `G sphere -> box -> multiply by V(r) -> sphere`, independent of any FFT library.

use std::f64::consts::TAU;

use num_complex::Complex64;

use crate::error::FftBenchError;
use crate::sphere::GSphere;

/// Apply the local potential `V(r)` to a full-sphere block `[n_g, n_bands]`
/// (column-major) by computing the exact dense G-space convolution matrix
/// `V_{G - G'} = (1 / N) sum_r V(r) exp(-i (G - G') . r)` directly.
///
/// Intended only for small test boxes (`O(N_G * N_box + N_G^2 * N_bands)`).
pub fn apply_v_loc_dense(
    sphere: &GSphere,
    v_real: &[f64],
    psi_global: &[Complex64],
    n_bands: usize,
) -> Result<Vec<Complex64>, FftBenchError> {
    let [n0, n1, n2] = sphere.box_dims();
    let box_len = sphere.box_len();
    if v_real.len() != box_len {
        return Err(FftBenchError::PotentialLenMismatch {
            expected: box_len,
            actual: v_real.len(),
        });
    }
    let n_g = sphere.n_g();
    if psi_global.len() != n_g * n_bands {
        return Err(FftBenchError::WavefunctionLenMismatch {
            expected: n_g * n_bands,
            actual: psi_global.len(),
        });
    }

    // Compute exact Fourier coefficients V(dG) for all difference vectors dG = G - G'.
    // Because the sphere satisfies `2 * (g_max - g_min) < N`, every difference
    // `dG` maps uniquely onto a wrapped box index `(di0, di1, di2)` without
    // aliasing.
    let v_hat = direct_dft_3d_real(v_real, [n0, n1, n2]);
    let g_vecs = sphere.g_vecs();

    let mut out = vec![Complex64::new(0.0, 0.0); n_g * n_bands];
    for i in 0..n_g {
        let gi = g_vecs[i];
        for j in 0..n_g {
            let gj = g_vecs[j];
            let di0 = (gi[0] - gj[0]).rem_euclid(n0 as i32) as usize;
            let di1 = (gi[1] - gj[1]).rem_euclid(n1 as i32) as usize;
            let di2 = (gi[2] - gj[2]).rem_euclid(n2 as i32) as usize;
            let vij = v_hat[di0 + n0 * (di1 + n1 * di2)];
            for band in 0..n_bands {
                out[band * n_g + i] += vij * psi_global[band * n_g + j];
            }
        }
    }
    Ok(out)
}

/// Exact separable 3D forward DFT of a real grid with `1 / N` normalization:
/// `V_hat[k] = (1 / (n0 n1 n2)) sum_r V[r] exp(-2 pi i k . r / N)`.
///
/// Shared with `bench/hpsi`'s dense reference so both prototypes use one
/// Fourier convention.
pub fn direct_dft_3d_real(v_real: &[f64], [n0, n1, n2]: [usize; 3]) -> Vec<Complex64> {
    let mut tmp0 = vec![Complex64::new(0.0, 0.0); n0 * n1 * n2];
    // Axis 0
    for i2 in 0..n2 {
        for i1 in 0..n1 {
            let base = (i1 + n1 * i2) * n0;
            for k0 in 0..n0 {
                let mut acc = Complex64::new(0.0, 0.0);
                let factor = -TAU * (k0 as f64) / (n0 as f64);
                for r0 in 0..n0 {
                    let angle = factor * (r0 as f64);
                    let (s, c) = angle.sin_cos();
                    let val = v_real[base + r0];
                    acc += Complex64::new(val * c, val * s);
                }
                tmp0[base + k0] = acc;
            }
        }
    }

    // Axis 1
    let mut tmp1 = vec![Complex64::new(0.0, 0.0); n0 * n1 * n2];
    for i2 in 0..n2 {
        for k0 in 0..n0 {
            for k1 in 0..n1 {
                let mut acc = Complex64::new(0.0, 0.0);
                let factor = -TAU * (k1 as f64) / (n1 as f64);
                for r1 in 0..n1 {
                    let angle = factor * (r1 as f64);
                    let (s, c) = angle.sin_cos();
                    let w = Complex64::new(c, s);
                    acc += tmp0[k0 + n0 * (r1 + n1 * i2)] * w;
                }
                tmp1[k0 + n0 * (k1 + n1 * i2)] = acc;
            }
        }
    }

    // Axis 2 + normalization 1 / (n0 * n1 * n2)
    let inv_n = 1.0 / ((n0 * n1 * n2) as f64);
    let mut out = vec![Complex64::new(0.0, 0.0); n0 * n1 * n2];
    for k1 in 0..n1 {
        for k0 in 0..n0 {
            for k2 in 0..n2 {
                let mut acc = Complex64::new(0.0, 0.0);
                let factor = -TAU * (k2 as f64) / (n2 as f64);
                for r2 in 0..n2 {
                    let angle = factor * (r2 as f64);
                    let (s, c) = angle.sin_cos();
                    let w = Complex64::new(c, s);
                    acc += tmp1[k0 + n0 * (k1 + n1 * r2)] * w;
                }
                out[k0 + n0 * (k1 + n1 * k2)] = acc * inv_n;
            }
        }
    }
    out
}
