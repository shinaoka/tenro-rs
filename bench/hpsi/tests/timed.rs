use num_complex::Complex64;
use tenro_bench_fft::{Comm, GDistributedLayout, SerialComm, WaveBlockG};
use tenro_bench_hpsi::reference::dense_apply_f64;
use tenro_bench_hpsi::{
    FftVariant, Geometry, HpsiComm, Potential, Projectors, SimulatedHpsiComm, SphereMode,
    TimedConfig, TimedHpsiPlan, WaveBlock,
};

fn max_abs_diff(actual: &[Complex64], expected: &[Complex64]) -> f64 {
    assert_eq!(actual.len(), expected.len());
    actual
        .iter()
        .zip(expected.iter())
        .map(|(a, e)| {
            let d = (*a - *e).norm();
            assert!(d.is_finite(), "non-finite difference");
            d
        })
        .fold(0.0, f64::max)
}

fn local_block(global: &[Complex64], layout: &GDistributedLayout, n_cols: usize) -> WaveBlockG {
    let n_g_stored = layout.n_g_global();
    let n_g_local = layout.n_g_local();
    let mut data = vec![Complex64::new(0.0, 0.0); n_g_local * n_cols];
    for col in 0..n_cols {
        for (lg, &g) in layout.local_g_indices().iter().enumerate() {
            data[lg + n_g_local * col] = global[g + n_g_stored * col];
        }
    }
    WaveBlockG::from_vec(layout, data).unwrap()
}

fn run_one_rank<C: HpsiComm>(
    comm: &C,
    geometry: &Geometry,
    potential: &Potential<f64>,
    projectors: &Projectors<f64>,
    variant: FftVariant,
    n_threads: usize,
    psi_global: &[Complex64],
) -> (Vec<Complex64>, Vec<Complex64>) {
    let n_cols = geometry.n_spinor() * geometry.n_band();
    let cfg = TimedConfig {
        variant,
        n_threads,
        batch_size: 1,
        skip_mode: tenro_bench_fft::SkipMode::FirstTwoAxes,
        backend: tenro_bench_fft::FftBackendKind::RustFft,
        nranks: comm.size(),
        rank: comm.rank(),
    };
    let mut plan =
        TimedHpsiPlan::new(geometry.clone(), potential.clone(), projectors.clone(), cfg).unwrap();
    let layout = plan.layout().clone();
    let psi = local_block(psi_global, &layout, n_cols);
    let mut h = WaveBlockG::zeros(&layout);
    let mut s = WaveBlockG::zeros(&layout);
    let timing = plan.apply_hs(comm, &psi, &mut h, Some(&mut s)).unwrap();
    assert!(timing.total.as_secs_f64() >= 0.0);
    assert!(timing.fft.as_secs_f64() >= 0.0);
    assert!(timing.projection.as_secs_f64() >= 0.0);
    assert!(timing.back_projection.as_secs_f64() >= 0.0);
    assert!(timing.rest.as_secs_f64() >= 0.0);
    let n_g_stored = layout.n_g_global();
    let n_g_local = layout.n_g_local();
    let mut h_global = vec![Complex64::new(0.0, 0.0); n_g_stored * n_cols];
    let mut s_global = vec![Complex64::new(0.0, 0.0); n_g_stored * n_cols];
    for col in 0..n_cols {
        for (lg, &g) in layout.local_g_indices().iter().enumerate() {
            h_global[g + n_g_stored * col] = h.as_slice()[lg + n_g_local * col];
            s_global[g + n_g_stored * col] = s.as_slice()[lg + n_g_local * col];
        }
    }
    (h_global, s_global)
}

fn run_ranks(
    geometry: &Geometry,
    potential: &Potential<f64>,
    projectors: &Projectors<f64>,
    variant: FftVariant,
    nranks: usize,
    n_threads: usize,
    psi_global: &[Complex64],
) -> (Vec<Complex64>, Vec<Complex64>) {
    if nranks == 1 {
        return run_one_rank(
            &SerialComm,
            geometry,
            potential,
            projectors,
            variant,
            n_threads,
            psi_global,
        );
    }
    let comms = SimulatedHpsiComm::group(nranks).unwrap();
    let n_cols = geometry.n_spinor() * geometry.n_band();
    let results: Vec<(Vec<Complex64>, Vec<Complex64>)> = std::thread::scope(|scope| {
        let handles: Vec<_> = comms
            .iter()
            .map(|comm| {
                let geometry = geometry.clone();
                let potential = potential.clone();
                let projectors = projectors.clone();
                scope.spawn(move || {
                    let cfg = TimedConfig {
                        variant,
                        n_threads,
                        batch_size: 1,
                        skip_mode: tenro_bench_fft::SkipMode::FirstTwoAxes,
                        backend: tenro_bench_fft::FftBackendKind::RustFft,
                        nranks: comm.size(),
                        rank: comm.rank(),
                    };
                    let mut plan = TimedHpsiPlan::new(
                        geometry.clone(),
                        potential.clone(),
                        projectors.clone(),
                        cfg,
                    )
                    .unwrap();
                    let layout = plan.layout().clone();
                    let psi = local_block(psi_global, &layout, n_cols);
                    let mut h = WaveBlockG::zeros(&layout);
                    let mut s = WaveBlockG::zeros(&layout);
                    plan.apply_hs(comm, &psi, &mut h, Some(&mut s)).unwrap();
                    let n_g_stored = layout.n_g_global();
                    let n_g_local = layout.n_g_local();
                    let mut h_global = vec![Complex64::new(0.0, 0.0); n_g_stored * n_cols];
                    let mut s_global = vec![Complex64::new(0.0, 0.0); n_g_stored * n_cols];
                    for col in 0..n_cols {
                        for (lg, &g) in layout.local_g_indices().iter().enumerate() {
                            h_global[g + n_g_stored * col] = h.as_slice()[lg + n_g_local * col];
                            s_global[g + n_g_stored * col] = s.as_slice()[lg + n_g_local * col];
                        }
                    }
                    (h_global, s_global)
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let n_g_stored = geometry.stored_n_g();
    let mut h_total = vec![Complex64::new(0.0, 0.0); n_g_stored * n_cols];
    let mut s_total = vec![Complex64::new(0.0, 0.0); n_g_stored * n_cols];
    for (h_rank, s_rank) in results {
        for (dst, src) in h_total.iter_mut().zip(h_rank.iter()) {
            *dst += *src;
        }
        for (dst, src) in s_total.iter_mut().zip(s_rank.iter()) {
            *dst += *src;
        }
    }
    (h_total, s_total)
}

#[allow(clippy::too_many_arguments)]
fn check_case(
    geometry: Geometry,
    n_atoms: usize,
    n_chan: usize,
    chunk_atoms: usize,
    seed: u64,
    variants: &[FftVariant],
    ranks: &[usize],
    n_threads: usize,
) {
    let potential = Potential::<f64>::synthetic(&geometry, seed);
    let projectors =
        Projectors::<f64>::synthetic(&geometry, n_atoms, n_chan, chunk_atoms, seed + 3).unwrap();
    let psi = WaveBlock::<f64>::synthetic(&geometry, seed + 7);
    let psi_global: Vec<Complex64> = psi.data().to_vec();
    let (h_ref, s_ref) = dense_apply_f64(&geometry, &potential, &projectors, &psi).unwrap();
    for &variant in variants {
        for &nranks in ranks {
            let (h, s) = run_ranks(
                &geometry,
                &potential,
                &projectors,
                variant,
                nranks,
                n_threads,
                &psi_global,
            );
            let h_err = max_abs_diff(&h, &h_ref);
            let s_err = max_abs_diff(&s, &s_ref);
            assert!(
                h_err < 1e-11,
                "variant {:?} ranks {}: H error {:.3e}",
                variant,
                nranks,
                h_err
            );
            assert!(
                s_err < 1e-11,
                "variant {:?} ranks {}: S error {:.3e}",
                variant,
                nranks,
                s_err
            );
        }
    }
}

#[test]
fn timed_full_sphere_matches_dense_for_both_variants_and_simulated_ranks() {
    let geometry =
        Geometry::new([8, 8, 8], 1.7, SphereMode::Full, 1, 3, [0.13, -0.21, 0.07]).unwrap();
    check_case(
        geometry,
        3,
        2,
        2,
        11,
        &[FftVariant::A, FftVariant::C],
        &[1, 2, 3],
        1,
    );
}

#[test]
fn timed_anisotropic_sphere_matches_dense() {
    let geometry = Geometry::with_g_radii(
        [8, 8, 12],
        [1.7, 1.7, 2.9],
        SphereMode::Full,
        1,
        3,
        [0.13, -0.21, 0.07],
    )
    .unwrap();
    check_case(
        geometry,
        3,
        2,
        2,
        29,
        &[FftVariant::A, FftVariant::C],
        &[1],
        1,
    );
}

#[test]
fn timed_real_gamma_matches_dense_for_both_variants_and_simulated_ranks() {
    let geometry =
        Geometry::new([8, 8, 8], 1.7, SphereMode::RealGamma, 1, 4, [0.0, 0.0, 0.0]).unwrap();
    check_case(
        geometry,
        2,
        2,
        1,
        19,
        &[FftVariant::A, FftVariant::C],
        &[1, 2, 3],
        1,
    );
}

#[test]
fn timed_threaded_plan_matches_dense() {
    let geometry =
        Geometry::new([8, 8, 8], 1.7, SphereMode::Full, 1, 3, [0.13, -0.21, 0.07]).unwrap();
    check_case(
        geometry,
        3,
        2,
        2,
        11,
        &[FftVariant::A, FftVariant::C],
        &[1],
        2,
    );
}

#[test]
fn timed_real_gamma_threaded_plan_matches_dense() {
    let geometry =
        Geometry::new([8, 8, 8], 1.7, SphereMode::RealGamma, 1, 4, [0.0, 0.0, 0.0]).unwrap();
    check_case(
        geometry,
        2,
        2,
        1,
        19,
        &[FftVariant::A, FftVariant::C],
        &[1],
        2,
    );
}

#[test]
fn timed_simulated_ranks_with_threads_match_dense() {
    let geometry =
        Geometry::new([8, 8, 8], 1.7, SphereMode::Full, 1, 3, [0.13, -0.21, 0.07]).unwrap();
    check_case(
        geometry,
        3,
        2,
        2,
        11,
        &[FftVariant::A, FftVariant::C],
        &[2, 3],
        2,
    );
}
