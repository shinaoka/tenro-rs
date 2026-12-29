#![cfg(feature = "fftw")]
//! FFTW backend check against the dense G-space reference.

use std::collections::BTreeMap;
use std::num::NonZeroUsize;

use num_complex::Complex64;
use tenro_bench_fft::{
    FftBackendKind, GDistributedLayout, GSphere, SerialComm, SkipMode, ThreadingMode,
    VariantAConfig, VariantAPlan, VariantCConfig, VariantCPlan, WaveBlockG, WavefunctionMode,
    reference::apply_v_loc_dense, synthetic_coeff, synthetic_potential,
};

fn build_global_psi(sphere: &GSphere, n_bands: usize, seed: u64) -> Vec<Complex64> {
    let n_g = sphere.n_g();
    let mut psi = vec![Complex64::new(0.0, 0.0); n_g * n_bands];
    for band in 0..n_bands {
        for (g_idx, &g) in sphere.g_vecs().iter().enumerate() {
            psi[band * n_g + g_idx] = synthetic_coeff(g, band, seed);
        }
    }
    psi
}

#[test]
fn fftw_backend_matches_dense_reference() {
    let _fftw = tenferro_fft::Fftw::load(tenferro_fft::FftwPlanning::Estimate, NonZeroUsize::MIN)
        .expect("libfftw3 is required to run the FFTW dense-reference test");

    let box_dims = [8, 8, 8];
    let sphere = GSphere::new(box_dims, GSphere::standard_radius(box_dims)).unwrap();
    let v_real = synthetic_potential(box_dims, 607);
    let n_bands = 3usize;
    let psi_global = build_global_psi(&sphere, n_bands, 607);
    let ref_global = apply_v_loc_dense(&sphere, &v_real, &psi_global, n_bands).unwrap();
    let layout = GDistributedLayout::new(&sphere, n_bands, 1, 0).unwrap();
    let psi = WaveBlockG::synthetic(&sphere, &layout, 607);
    let mut out = WaveBlockG::zeros(&layout);

    for skip_mode in SkipMode::ALL {
        for n_threads in [1usize, 2] {
            let cfg = VariantAConfig {
                skip_mode,
                threading: ThreadingMode::OverBands,
                n_threads,
                batch_size: 2,
                backend: FftBackendKind::Fftw(tenferro_fft::FftwPlanning::Estimate),
                mode: WavefunctionMode::Full,
            };
            let mut plan = VariantAPlan::new(sphere.clone(), layout.clone(), &v_real, cfg).unwrap();
            plan.apply_timed(&SerialComm, &psi, &mut out).unwrap();
            for band in 0..n_bands {
                for (lg, &g_idx) in layout.local_g_indices().iter().enumerate() {
                    let got = out.band_slice(band)[lg];
                    let want = ref_global[band * sphere.n_g() + g_idx];
                    assert!(
                        (got - want).norm() < 1e-12,
                        "FFTW variant a skip={skip_mode:?} threads={n_threads} band={band}: got {got:?} want {want:?}"
                    );
                }
            }
        }
    }

    // Variant (c) with FFTW and the real-Γ half sphere.
    let full = sphere;
    let half = full.real_gamma_half().unwrap();
    let mut full_index = BTreeMap::new();
    for (idx, &g) in full.g_vecs().iter().enumerate() {
        full_index.insert(g, idx);
    }
    let gamma_bands = 3usize;
    let gamma_layout = GDistributedLayout::new(&half, gamma_bands, 1, 0).unwrap();
    let gamma_psi = WaveBlockG::synthetic_real_gamma(&half, &gamma_layout, 607);
    let mut gamma_out = WaveBlockG::zeros(&gamma_layout);
    let n_g_full = full.n_g();
    let mut psi_full = vec![Complex64::new(0.0, 0.0); n_g_full * gamma_bands];
    for band in 0..gamma_bands {
        for &g in half.g_vecs() {
            let mut c = synthetic_coeff(g, band, 607);
            if g == [0, 0, 0] {
                c.im = 0.0;
            }
            let ip = full_index[&g];
            psi_full[band * n_g_full + ip] = c;
            if g != [0, 0, 0] {
                let im = full_index[&[-g[0], -g[1], -g[2]]];
                psi_full[band * n_g_full + im] = c.conj();
            }
        }
    }
    let gamma_ref = apply_v_loc_dense(&full, &v_real, &psi_full, gamma_bands).unwrap();
    let cfg = VariantCConfig {
        threading: ThreadingMode::OverBands,
        n_threads: 2,
        batch_size: 2,
        backend: FftBackendKind::Fftw(tenferro_fft::FftwPlanning::Estimate),
        mode: WavefunctionMode::RealGamma,
    };
    let mut plan = VariantCPlan::new(half.clone(), gamma_layout.clone(), &v_real, cfg).unwrap();
    plan.apply_timed(&SerialComm, &gamma_psi, &mut gamma_out)
        .unwrap();
    for band in 0..gamma_bands {
        for (lg, &g_idx) in gamma_layout.local_g_indices().iter().enumerate() {
            let g = half.g_vecs()[g_idx];
            let got = gamma_out.band_slice(band)[lg];
            let want = gamma_ref[band * n_g_full + full_index[&g]];
            assert!(
                (got - want).norm() < 1e-12,
                "FFTW variant c gamma band={band} g={g:?}: got {got:?} want {want:?}"
            );
        }
    }
}
