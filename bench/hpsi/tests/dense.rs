use num_complex::Complex;
use tenro_bench_hpsi::reference::{dense_apply_f64, dense_hs_f64};
use tenro_bench_hpsi::{
    Geometry, HpsiError, HpsiPlan, Potential, Precision, ProjectorChunk, Projectors, SphereMode,
    WaveBlock,
};

fn max_abs_diff(actual: &[Complex<f64>], expected: &[Complex<f64>]) -> f64 {
    assert_eq!(actual.len(), expected.len());
    actual
        .iter()
        .zip(expected.iter())
        .map(|(a, e)| {
            let norm = (*a - *e).norm();
            assert!(norm.is_finite(), "non-finite difference");
            norm
        })
        .fold(0.0, f64::max)
}

fn max_norm(values: &[Complex<f64>]) -> f64 {
    values.iter().map(|v| v.norm()).fold(0.0, f64::max)
}

fn assert_positive_definite(matrix: &[Complex<f64>], dim: usize) {
    let mut lower = vec![Complex::new(0.0, 0.0); dim * dim];
    for col in 0..dim {
        for row in col..dim {
            let mut sum = matrix[row + dim * col];
            for k in 0..col {
                sum -= lower[row + dim * k] * lower[col + dim * k].conj();
            }
            if row == col {
                assert!(
                    sum.re > 0.0 && sum.im.abs() < 1e-11,
                    "S not positive definite at pivot {col}: {sum:?}"
                );
                lower[row + dim * col] = Complex::new(sum.re.sqrt(), 0.0);
            } else {
                lower[row + dim * col] = sum / lower[col + dim * col].re;
            }
        }
    }
}

fn check_real_gamma_reuse<T: Precision>(tol: f64) {
    let geometry = Geometry::new(
        [9, 11, 13],
        2.2,
        SphereMode::RealGamma,
        1,
        2,
        [0.0, 0.0, 0.0],
    )
    .unwrap();
    let potential = Potential::<T>::synthetic(&geometry, 109);
    let projectors = Projectors::<T>::synthetic(&geometry, 2, 2, 1, 113).unwrap();
    let psi = WaveBlock::<T>::synthetic(&geometry, 127);
    let mut plan = HpsiPlan::new(geometry.clone(), potential.clone(), projectors.clone()).unwrap();
    let mut h = WaveBlock::zeros(&geometry);
    let mut s = WaveBlock::zeros(&geometry);
    plan.apply_hs(&psi, &mut h, Some(&mut s)).unwrap();
    let h_first = h.data().to_vec();
    let s_first = s.data().to_vec();
    let g0 = geometry.g0_stored().unwrap();
    let n_g = geometry.stored_n_g();
    for band in 0..geometry.n_band() {
        assert!(h.data()[g0 + n_g * band].im == T::zero());
        assert!(s.data()[g0 + n_g * band].im == T::zero());
    }
    plan.apply_hs(&psi, &mut h, Some(&mut s)).unwrap();
    assert!(h.data() == h_first.as_slice());
    assert!(s.data() == s_first.as_slice());

    let mut h_of_h = WaveBlock::zeros(&geometry);
    let mut s_of_h = WaveBlock::zeros(&geometry);
    plan.apply_hs(&h, &mut h_of_h, Some(&mut s_of_h)).unwrap();
    let (h_ref, s_ref) = dense_apply_f64(&geometry, &potential, &projectors, &h).unwrap();
    let scale = max_norm(&h_ref).max(max_norm(&s_ref)).max(1.0);
    let h_err = max_abs_diff(&to_f64(h_of_h.data()), &h_ref);
    let s_err = max_abs_diff(&to_f64(s_of_h.data()), &s_ref);
    assert!(
        h_err / scale < tol,
        "H(H psi) relative error {:.3e}",
        h_err / scale
    );
    assert!(
        s_err / scale < tol,
        "S(H psi) relative error {:.3e}",
        s_err / scale
    );
}

fn run_plan<T: Precision>(
    geometry: &Geometry,
    potential: &Potential<T>,
    projectors: &Projectors<T>,
    psi: &WaveBlock<T>,
) -> (Vec<Complex<T>>, Vec<Complex<T>>) {
    let mut plan = HpsiPlan::new(geometry.clone(), potential.clone(), projectors.clone()).unwrap();
    let mut h = WaveBlock::zeros(geometry);
    let mut s = WaveBlock::zeros(geometry);
    plan.apply_hs(psi, &mut h, Some(&mut s)).unwrap();
    (h.data().to_vec(), s.data().to_vec())
}

fn to_f64<T: Precision>(data: &[Complex<T>]) -> Vec<Complex<f64>> {
    data.iter()
        .map(|z| Complex::new(z.re.cast_to_f64(), z.im.cast_to_f64()))
        .collect()
}

fn expand_waveblock_to_full(
    real_geometry: &Geometry,
    full_geometry: &Geometry,
    psi: &WaveBlock<f64>,
) -> WaveBlock<f64> {
    let n_g_half = real_geometry.stored_n_g();
    let n_g_full = full_geometry.full_n_g();
    let n_band = real_geometry.n_band();
    let mut data = vec![Complex::new(0.0, 0.0); n_g_full * n_band];
    for band in 0..n_band {
        for stored in 0..n_g_half {
            let full_index = real_geometry.stored_to_full(stored);
            let neg_index = real_geometry.full_partner(full_index).unwrap();
            let value = psi.data()[stored + n_g_half * band];
            data[full_index + n_g_full * band] = value;
            if neg_index != full_index {
                data[neg_index + n_g_full * band] = value.conj();
            }
        }
    }
    WaveBlock::from_vec(full_geometry, data).unwrap()
}

fn expand_projectors_to_full(
    real_geometry: &Geometry,
    full_geometry: &Geometry,
    projectors: &Projectors<f64>,
) -> Projectors<f64> {
    let n_g_half = real_geometry.stored_n_g();
    let n_g_full = full_geometry.full_n_g();
    let n_chan = projectors.n_chan_per_atom;
    let mut chunks = Vec::new();
    for chunk in &projectors.chunks {
        let n_proj_chunk = chunk.atom_range.len() * n_chan;
        let mut b = vec![Complex::new(0.0, 0.0); n_g_full * n_proj_chunk];
        for local_p in 0..n_proj_chunk {
            for stored in 0..n_g_half {
                let value = chunk.b[stored + n_g_half * local_p];
                let full_index = real_geometry.stored_to_full(stored);
                let neg_index = real_geometry.full_partner(full_index).unwrap();
                b[full_index + n_g_full * local_p] = value;
                if neg_index != full_index {
                    b[neg_index + n_g_full * local_p] = value.conj();
                }
            }
        }
        chunks.push(ProjectorChunk {
            atom_range: chunk.atom_range.clone(),
            b,
            d: chunk.d.clone(),
            q: chunk.q.clone(),
        });
    }
    Projectors {
        chunks,
        n_atoms: projectors.n_atoms,
        n_chan_per_atom: n_chan,
        n_spinor: 1,
    }
}

#[test]
fn full_sphere_double_matches_dense() {
    let geometry =
        Geometry::new([8, 8, 8], 1.7, SphereMode::Full, 1, 3, [0.13, -0.21, 0.07]).unwrap();
    let potential = Potential::<f64>::synthetic(&geometry, 3);
    let projectors = Projectors::<f64>::synthetic(&geometry, 2, 2, 1, 7).unwrap();
    let psi = WaveBlock::<f64>::synthetic(&geometry, 11);
    let (h, s) = run_plan(&geometry, &potential, &projectors, &psi);
    let (h_ref, s_ref) = dense_apply_f64(&geometry, &potential, &projectors, &psi).unwrap();
    let h_err = max_abs_diff(&to_f64(&h), &h_ref);
    let s_err = max_abs_diff(&to_f64(&s), &s_ref);
    assert!(h_err < 1e-11, "H max error {h_err:.3e}");
    assert!(s_err < 1e-11, "S max error {s_err:.3e}");
}

#[test]
fn full_sphere_spinor_double_matches_dense() {
    let geometry = Geometry::new([8, 8, 8], 1.7, SphereMode::Full, 2, 2, [0.1, 0.2, -0.3]).unwrap();
    let potential = Potential::<f64>::synthetic(&geometry, 5);
    let projectors = Projectors::<f64>::synthetic(&geometry, 2, 2, 2, 13).unwrap();
    let psi = WaveBlock::<f64>::synthetic(&geometry, 17);
    let (h, s) = run_plan(&geometry, &potential, &projectors, &psi);
    let (h_ref, s_ref) = dense_apply_f64(&geometry, &potential, &projectors, &psi).unwrap();
    let h_err = max_abs_diff(&to_f64(&h), &h_ref);
    let s_err = max_abs_diff(&to_f64(&s), &s_ref);
    assert!(h_err < 1e-11, "H max error {h_err:.3e}");
    assert!(s_err < 1e-11, "S max error {s_err:.3e}");
}

#[test]
fn real_gamma_matches_dense_and_full_sphere() {
    let real_geometry =
        Geometry::new([8, 8, 8], 1.7, SphereMode::RealGamma, 1, 3, [0.0, 0.0, 0.0]).unwrap();
    let potential = Potential::<f64>::synthetic(&real_geometry, 19);
    let projectors = Projectors::<f64>::synthetic(&real_geometry, 2, 2, 1, 23).unwrap();
    let psi = WaveBlock::<f64>::synthetic(&real_geometry, 29);

    let (h, s) = run_plan(&real_geometry, &potential, &projectors, &psi);
    let (h_ref, s_ref) = dense_apply_f64(&real_geometry, &potential, &projectors, &psi).unwrap();
    let h_err = max_abs_diff(&to_f64(&h), &h_ref);
    let s_err = max_abs_diff(&to_f64(&s), &s_ref);
    assert!(h_err < 1e-11, "H max error {h_err:.3e}");
    assert!(s_err < 1e-11, "S max error {s_err:.3e}");

    let full_geometry =
        Geometry::new([8, 8, 8], 1.7, SphereMode::Full, 1, 3, [0.0, 0.0, 0.0]).unwrap();
    let full_potential = Potential::<f64>::synthetic(&full_geometry, 19);
    let full_projectors = expand_projectors_to_full(&real_geometry, &full_geometry, &projectors);
    let full_psi = expand_waveblock_to_full(&real_geometry, &full_geometry, &psi);
    let (h_full, s_full) = run_plan(&full_geometry, &full_potential, &full_projectors, &full_psi);

    let n_g_half = real_geometry.stored_n_g();
    let n_g_full = full_geometry.full_n_g();
    let n_band = real_geometry.n_band();
    let mut h_from_full = vec![Complex::new(0.0, 0.0); n_g_half * n_band];
    let mut s_from_full = vec![Complex::new(0.0, 0.0); n_g_half * n_band];
    for band in 0..n_band {
        for stored in 0..n_g_half {
            let full_index = real_geometry.stored_to_full(stored);
            h_from_full[stored + n_g_half * band] = h_full[full_index + n_g_full * band];
            s_from_full[stored + n_g_half * band] = s_full[full_index + n_g_full * band];
        }
    }
    let h_diff = max_abs_diff(&to_f64(&h), &h_from_full);
    let s_diff = max_abs_diff(&to_f64(&s), &s_from_full);
    assert!(h_diff < 1e-11, "real Γ vs full H error {h_diff:.3e}");
    assert!(s_diff < 1e-11, "real Γ vs full S error {s_diff:.3e}");
}

#[test]
fn single_precision_matches_dense() {
    let geometry =
        Geometry::new([8, 8, 8], 1.7, SphereMode::Full, 2, 2, [0.11, -0.07, 0.05]).unwrap();
    let potential = Potential::<f32>::synthetic(&geometry, 31);
    let projectors = Projectors::<f32>::synthetic(&geometry, 2, 2, 1, 37).unwrap();
    let psi = WaveBlock::<f32>::synthetic(&geometry, 41);
    let (h, s) = run_plan(&geometry, &potential, &projectors, &psi);
    let (h_ref, s_ref) = dense_apply_f64(&geometry, &potential, &projectors, &psi).unwrap();
    let scale = max_norm(&h_ref).max(max_norm(&s_ref)).max(1.0);
    let h_err = max_abs_diff(&to_f64(&h), &h_ref);
    let s_err = max_abs_diff(&to_f64(&s), &s_ref);
    assert!(
        h_err / scale < 5e-6,
        "f32 H relative error {:.3e}",
        h_err / scale
    );
    assert!(
        s_err / scale < 5e-6,
        "f32 S relative error {:.3e}",
        s_err / scale
    );
}

#[test]
fn real_gamma_single_precision_matches_dense() {
    let geometry =
        Geometry::new([8, 8, 8], 1.7, SphereMode::RealGamma, 1, 2, [0.0, 0.0, 0.0]).unwrap();
    let potential = Potential::<f32>::synthetic(&geometry, 43);
    let projectors = Projectors::<f32>::synthetic(&geometry, 2, 2, 1, 47).unwrap();
    let psi = WaveBlock::<f32>::synthetic(&geometry, 53);
    let (h, s) = run_plan(&geometry, &potential, &projectors, &psi);
    let (h_ref, s_ref) = dense_apply_f64(&geometry, &potential, &projectors, &psi).unwrap();
    let scale = max_norm(&h_ref).max(max_norm(&s_ref)).max(1.0);
    let h_err = max_abs_diff(&to_f64(&h), &h_ref);
    let s_err = max_abs_diff(&to_f64(&s), &s_ref);
    assert!(
        h_err / scale < 5e-6,
        "f32 real Γ H relative error {:.3e}",
        h_err / scale
    );
    assert!(
        s_err / scale < 5e-6,
        "f32 real Γ S relative error {:.3e}",
        s_err / scale
    );
}

#[test]
fn projector_chunks_match_single_chunk() {
    let geometry =
        Geometry::new([8, 8, 8], 1.7, SphereMode::Full, 1, 3, [0.05, 0.0, -0.02]).unwrap();
    let potential = Potential::<f64>::synthetic(&geometry, 59);
    let chunked = Projectors::<f64>::synthetic(&geometry, 3, 2, 2, 61).unwrap();
    let single = Projectors::<f64>::synthetic(&geometry, 3, 2, 3, 61).unwrap();
    let psi = WaveBlock::<f64>::synthetic(&geometry, 67);
    let (h_chunked, s_chunked) = run_plan(&geometry, &potential, &chunked, &psi);
    let (h_single, s_single) = run_plan(&geometry, &potential, &single, &psi);
    let h_diff = max_abs_diff(&to_f64(&h_chunked), &to_f64(&h_single));
    let s_diff = max_abs_diff(&to_f64(&s_chunked), &to_f64(&s_single));
    assert!(h_diff < 1e-12, "chunked H diff {h_diff:.3e}");
    assert!(s_diff < 1e-12, "chunked S diff {s_diff:.3e}");
}

#[test]
fn local_part_alone_matches_dense() {
    let geometry = Geometry::new([8, 8, 8], 1.7, SphereMode::Full, 1, 3, [0.2, -0.1, 0.3]).unwrap();
    let potential = Potential::<f64>::synthetic(&geometry, 71);
    let mut projectors = Projectors::<f64>::synthetic(&geometry, 2, 2, 1, 73).unwrap();
    for chunk in &mut projectors.chunks {
        for block in chunk.d.iter_mut().chain(chunk.q.iter_mut()) {
            block.fill(Complex::new(0.0, 0.0));
        }
    }
    let psi = WaveBlock::<f64>::synthetic(&geometry, 79);
    let (h, s) = run_plan(&geometry, &potential, &projectors, &psi);
    let (h_ref, s_ref) = dense_apply_f64(&geometry, &potential, &projectors, &psi).unwrap();
    let h_err = max_abs_diff(&to_f64(&h), &h_ref);
    let s_err = max_abs_diff(&to_f64(&s), &s_ref);
    assert!(h_err < 1e-11, "local H max error {h_err:.3e}");
    assert!(s_err < 1e-12, "local S max error {s_err:.3e}");
}

#[test]
fn dense_h_is_hermitian_and_s_positive_definite() {
    let geometry = Geometry::new([8, 8, 8], 1.7, SphereMode::Full, 2, 2, [0.0, 0.1, 0.0]).unwrap();
    let potential = Potential::<f64>::synthetic(&geometry, 83);
    let projectors = Projectors::<f64>::synthetic(&geometry, 2, 2, 2, 89).unwrap();
    let (h, s) = dense_hs_f64(&geometry, &potential, &projectors).unwrap();
    let dim = geometry.full_n_g() * geometry.n_spinor();
    for row in 0..dim {
        for col in 0..dim {
            let h_diff = (h[row + dim * col] - h[col + dim * row].conj()).norm();
            let s_diff = (s[row + dim * col] - s[col + dim * row].conj()).norm();
            assert!(
                h_diff < 1e-11,
                "H not Hermitian at ({row},{col}): {h_diff:.3e}"
            );
            assert!(
                s_diff < 1e-11,
                "S not Hermitian at ({row},{col}): {s_diff:.3e}"
            );
        }
    }
    assert_positive_definite(&s, dim);
}

#[test]
fn real_gamma_reuses_buffers_and_accepts_h_psi_f64() {
    check_real_gamma_reuse::<f64>(1e-11);
}

#[test]
fn real_gamma_reuses_buffers_and_accepts_h_psi_f32() {
    check_real_gamma_reuse::<f32>(5e-6);
}

#[test]
fn validation_rejects_invalid_modes_and_sizes() {
    let err = Geometry::new([8, 8, 8], 1.7, SphereMode::RealGamma, 2, 2, [0.0; 3])
        .expect_err("real Γ with spinor 2 must fail");
    assert!(matches!(err, HpsiError::RealGammaNeedsScalarSpinor(2)));

    let err = Geometry::new([8, 8, 8], 1.7, SphereMode::RealGamma, 1, 2, [0.1, 0.0, 0.0])
        .expect_err("real Γ with k != 0 must fail");
    assert!(matches!(err, HpsiError::RealGammaNeedsKZero { .. }));

    let geometry = Geometry::new([8, 8, 8], 1.7, SphereMode::Full, 1, 2, [0.0; 3]).unwrap();
    let err =
        Projectors::<f64>::synthetic(&geometry, 1, 1, 0, 1).expect_err("zero chunk size must fail");
    assert!(matches!(err, HpsiError::InvalidChunkSize(0)));

    let real_geometry =
        Geometry::new([9, 11, 13], 2.2, SphereMode::RealGamma, 1, 1, [0.0; 3]).unwrap();
    let mut psi = WaveBlock::<f64>::synthetic(&real_geometry, 131);
    let g0 = real_geometry.g0_stored().unwrap();
    psi.data_mut()[g0].im = 1.0;
    let err = psi.validate_input_for(&real_geometry).unwrap_err();
    assert!(matches!(err, HpsiError::RealGammaRequiresReal { .. }));
    assert!(psi.validate_for(&real_geometry).is_ok());

    let mut projectors = Projectors::<f64>::synthetic(&geometry, 1, 2, 1, 137).unwrap();
    projectors.chunks[0].d[0][1] = Complex::new(1.0, 1.0);
    let err = projectors.validate(&geometry).unwrap_err();
    assert!(matches!(err, HpsiError::ProjectorRequiresHermitian { .. }));

    let mut real_projectors = Projectors::<f64>::synthetic(&real_geometry, 1, 2, 1, 139).unwrap();
    real_projectors.chunks[0].d[0][1] += Complex::new(1.0, 0.0);
    let err = real_projectors.validate(&real_geometry).unwrap_err();
    assert!(matches!(err, HpsiError::RealGammaRequiresSymmetric { .. }));
}

#[test]
fn anisotropic_sphere_matches_dense() {
    let geometry = Geometry::with_g_radii(
        [8, 8, 12],
        [1.7, 1.7, 2.9],
        SphereMode::Full,
        1,
        2,
        [0.07, 0.0, -0.04],
    )
    .unwrap();
    let isotropic =
        Geometry::new([8, 8, 12], 1.7, SphereMode::Full, 1, 2, [0.07, 0.0, -0.04]).unwrap();
    assert!(geometry.full_n_g() > isotropic.full_n_g());
    let potential = Potential::<f64>::synthetic(&geometry, 107);
    let projectors = Projectors::<f64>::synthetic(&geometry, 2, 2, 1, 109).unwrap();
    let psi = WaveBlock::<f64>::synthetic(&geometry, 113);
    let (h, s) = run_plan(&geometry, &potential, &projectors, &psi);
    let (h_ref, s_ref) = dense_apply_f64(&geometry, &potential, &projectors, &psi).unwrap();
    let h_err = max_abs_diff(&to_f64(&h), &h_ref);
    let s_err = max_abs_diff(&to_f64(&s), &s_ref);
    assert!(h_err < 1e-11, "anisotropic H max error {h_err:.3e}");
    assert!(s_err < 1e-11, "anisotropic S max error {s_err:.3e}");
}

#[test]
fn non_cubic_box_matches_dense() {
    let geometry =
        Geometry::new([8, 10, 12], 1.7, SphereMode::Full, 1, 2, [0.07, 0.0, -0.04]).unwrap();
    let potential = Potential::<f64>::synthetic(&geometry, 97);
    let projectors = Projectors::<f64>::synthetic(&geometry, 2, 2, 1, 101).unwrap();
    let psi = WaveBlock::<f64>::synthetic(&geometry, 103);
    let (h, s) = run_plan(&geometry, &potential, &projectors, &psi);
    let (h_ref, s_ref) = dense_apply_f64(&geometry, &potential, &projectors, &psi).unwrap();
    let h_err = max_abs_diff(&to_f64(&h), &h_ref);
    let s_err = max_abs_diff(&to_f64(&s), &s_ref);
    assert!(h_err < 1e-11, "non-cubic H max error {h_err:.3e}");
    assert!(s_err < 1e-11, "non-cubic S max error {s_err:.3e}");
}
