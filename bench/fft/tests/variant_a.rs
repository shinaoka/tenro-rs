use std::collections::BTreeSet;

use num_complex::Complex64;
use tenro_bench_fft::{
    Comm, DurationSummary, FftBackendKind, FftBenchError, GDistributedLayout, GSphere,
    RoundTripTiming, SerialComm, SimulatedComm, SkipMode, ThreadingMode, VariantAConfig,
    VariantAPlan, WaveBlockG, WavefunctionMode, reference::apply_v_loc_dense, synthetic_coeff,
    synthetic_potential,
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

fn max_diff_against_global(
    layout: &GDistributedLayout,
    local_out: &WaveBlockG,
    global_ref: &[Complex64],
) -> f64 {
    let n_g_global = layout.n_g_global();
    let n_g_local = layout.n_g_local();
    let mut max_err = 0.0_f64;
    for band in 0..layout.n_bands() {
        let col = local_out.band_slice(band);
        assert_eq!(col.len(), n_g_local);
        for (lg, &g_idx) in layout.local_g_indices().iter().enumerate() {
            let err = (col[lg] - global_ref[band * n_g_global + g_idx]).norm();
            if err > max_err {
                max_err = err;
            }
        }
    }
    max_err
}

#[test]
fn common_layout_partition_is_disjoint_complete_and_balanced() {
    let sphere = GSphere::new([12, 12, 12], GSphere::standard_radius([12, 12, 12])).unwrap();
    for nranks in [1usize, 2, 3, 4, 5, 7, 16] {
        let mut seen = BTreeSet::new();
        let mut total = 0usize;
        let mut min_load = usize::MAX;
        let mut max_load = 0usize;
        for r in 0..nranks {
            let layout = GDistributedLayout::new(&sphere, 4, nranks, r).unwrap();
            let local = layout.local_g_indices();
            total += local.len();
            min_load = min_load.min(local.len());
            max_load = max_load.max(local.len());
            for &g_idx in local {
                assert!(
                    seen.insert(g_idx),
                    "nranks={nranks}: duplicate g_idx={g_idx} on rank {r}"
                );
            }
            if r == 0 {
                // perm_to_global must be a bijection on 0..n_g.
                let perm: BTreeSet<usize> = layout.perm_to_global().iter().copied().collect();
                assert_eq!(perm.len(), sphere.n_g());
            }
        }
        assert_eq!(total, sphere.n_g());
        assert_eq!(seen.len(), sphere.n_g());
        // Greedy stick balancing keeps rank load spread within the longest stick.
        let max_stick = sphere
            .sticks()
            .iter()
            .map(|s| s.g_range.len())
            .max()
            .unwrap();
        assert!(
            max_load - min_load <= max_stick,
            "nranks={nranks}: spread {} > max_stick {max_stick}",
            max_load - min_load
        );
    }
}

#[test]
fn all_skip_modes_match_dense_reference_and_exact_line_audit() {
    let cases = [
        ([8, 8, 8], GSphere::standard_radius([8, 8, 8]), 5usize),
        ([8, 10, 12], GSphere::standard_radius([8, 10, 12]), 4usize),
        ([9, 9, 9], GSphere::standard_radius([9, 9, 9]), 3usize),
    ];

    for (box_dims, radius, n_bands) in cases {
        let sphere = GSphere::new(box_dims, radius).unwrap();
        let v_real = synthetic_potential(box_dims, 17);
        let psi_global = build_global_psi(&sphere, n_bands, 17);
        let ref_global = apply_v_loc_dense(&sphere, &v_real, &psi_global, n_bands).unwrap();

        let layout = GDistributedLayout::new(&sphere, n_bands, 1, 0).unwrap();
        let psi = WaveBlockG::synthetic(&sphere, &layout, 17);
        let mut out = WaveBlockG::zeros(&layout);
        let comm = SerialComm;

        for skip_mode in SkipMode::ALL {
            let expected_1dir = sphere.line_counts(skip_mode).active_per_axis;
            let expected_total = [
                expected_1dir[0] * n_bands,
                expected_1dir[1] * n_bands,
                expected_1dir[2] * n_bands,
            ];

            for batch_size in [1usize, 2, 3, 6] {
                let cfg = VariantAConfig {
                    skip_mode,
                    threading: ThreadingMode::OverBands,
                    n_threads: 1,
                    batch_size,
                    backend: FftBackendKind::RustFft,
                    mode: WavefunctionMode::Full,
                };
                let mut plan =
                    VariantAPlan::new(sphere.clone(), layout.clone(), &v_real, cfg).unwrap();
                let (_, audit) = plan
                    .apply_timed_with_line_audit(&comm, &psi, &mut out)
                    .unwrap();

                assert_eq!(
                    audit[0], expected_total,
                    "forward 1D line count mismatch for box={box_dims:?} skip={skip_mode:?} batch={batch_size}"
                );
                assert_eq!(
                    audit[1], expected_total,
                    "backward 1D line count mismatch for box={box_dims:?} skip={skip_mode:?} batch={batch_size}"
                );

                let err = max_diff_against_global(&layout, &out, &ref_global);
                assert!(
                    err < 1e-12,
                    "box={box_dims:?} skip={skip_mode:?} batch={batch_size}: max err {err:.3e}"
                );
            }
        }
    }
}

#[test]
fn identity_potential_and_hermiticity_hold_for_all_skip_modes() {
    let box_dims = [10, 10, 10];
    let sphere = GSphere::new(box_dims, GSphere::standard_radius(box_dims)).unwrap();
    let n_bands = 4;
    let layout = GDistributedLayout::new(&sphere, n_bands, 1, 0).unwrap();
    let psi = WaveBlockG::synthetic(&sphere, &layout, 101);
    let phi = WaveBlockG::synthetic(&sphere, &layout, 202);
    let mut out_psi = WaveBlockG::zeros(&layout);
    let mut out_phi = WaveBlockG::zeros(&layout);
    let comm = SerialComm;

    let v_ones = vec![1.0_f64; sphere.box_len()];
    let v_real = synthetic_potential(box_dims, 303);

    for skip_mode in SkipMode::ALL {
        // V(r) = 1 -> exact identity on the sphere.
        let cfg = VariantAConfig {
            skip_mode,
            ..VariantAConfig::default()
        };
        let mut id_plan = VariantAPlan::new(sphere.clone(), layout.clone(), &v_ones, cfg).unwrap();
        id_plan.apply_timed(&comm, &psi, &mut out_psi).unwrap();
        let max_id_err = psi
            .as_slice()
            .iter()
            .zip(out_psi.as_slice().iter())
            .map(|(a, b)| (*a - *b).norm())
            .fold(0.0_f64, f64::max);
        assert!(
            max_id_err < 1e-13,
            "skip={skip_mode:?}: identity err {max_id_err:.3e}"
        );

        // Real V(r) -> Hermitian: <phi | V psi> == <V phi | psi>.
        let mut plan = VariantAPlan::new(sphere.clone(), layout.clone(), &v_real, cfg).unwrap();
        plan.apply_timed(&comm, &psi, &mut out_psi).unwrap();
        plan.apply_timed(&comm, &phi, &mut out_phi).unwrap();
        for b in 0..n_bands {
            let lhs: Complex64 = phi
                .band_slice(b)
                .iter()
                .zip(out_psi.band_slice(b).iter())
                .map(|(p, vp)| p.conj() * vp)
                .sum();
            let rhs: Complex64 = out_phi
                .band_slice(b)
                .iter()
                .zip(psi.band_slice(b).iter())
                .map(|(vp, p)| vp.conj() * p)
                .sum();
            let diff = (lhs - rhs).norm();
            assert!(
                diff < 1e-12,
                "skip={skip_mode:?} band={b}: Hermiticity diff {diff:.3e}"
            );
        }
    }
}

#[test]
fn threading_modes_and_auto_rule_match_dense_reference() {
    let box_dims = [10, 10, 10];
    let sphere = GSphere::new(box_dims, GSphere::standard_radius(box_dims)).unwrap();
    let v_real = synthetic_potential(box_dims, 55);
    let comm = SerialComm;

    // Case 1: n_bands (6) >= n_threads (4) -> Auto chooses OverBands.
    // Case 2: n_bands (2) < n_threads (4) -> Auto chooses InsideFft.
    for (n_bands, expected_auto) in [
        (6usize, ThreadingMode::OverBands),
        (2usize, ThreadingMode::InsideFft),
    ] {
        let psi_global = build_global_psi(&sphere, n_bands, 55);
        let ref_global = apply_v_loc_dense(&sphere, &v_real, &psi_global, n_bands).unwrap();
        let layout = GDistributedLayout::new(&sphere, n_bands, 1, 0).unwrap();
        let psi = WaveBlockG::synthetic(&sphere, &layout, 55);
        let mut out = WaveBlockG::zeros(&layout);

        for threading in [
            ThreadingMode::OverBands,
            ThreadingMode::InsideFft,
            ThreadingMode::Auto,
        ] {
            for skip_mode in SkipMode::ALL {
                for batch_size in [1usize, 2] {
                    let cfg = VariantAConfig {
                        skip_mode,
                        threading,
                        n_threads: 4,
                        batch_size,
                        backend: FftBackendKind::RustFft,
                        mode: WavefunctionMode::Full,
                    };
                    let mut plan =
                        VariantAPlan::new(sphere.clone(), layout.clone(), &v_real, cfg).unwrap();
                    if threading == ThreadingMode::Auto {
                        assert_eq!(plan.effective_threading(), expected_auto);
                    }
                    plan.apply_timed(&comm, &psi, &mut out).unwrap();
                    let err = max_diff_against_global(&layout, &out, &ref_global);
                    assert!(
                        err < 1e-12,
                        "n_bands={n_bands} threading={threading:?} skip={skip_mode:?} batch={batch_size}: err {err:.3e}"
                    );
                }
            }
        }
    }
}

#[test]
fn multi_rank_simulated_comm_matches_dense_including_more_ranks_than_bands() {
    let box_dims = [8, 10, 8];
    let sphere = GSphere::new(box_dims, GSphere::standard_radius(box_dims)).unwrap();
    let v_real = synthetic_potential(box_dims, 77);

    // Test both nranks <= n_bands and nranks > n_bands (e.g. 5 ranks, 3 bands).
    for (nranks, n_bands) in [(2usize, 5usize), (3, 7), (4, 4), (5, 3)] {
        let psi_global = build_global_psi(&sphere, n_bands, 77);
        let ref_global = apply_v_loc_dense(&sphere, &v_real, &psi_global, n_bands).unwrap();

        for skip_mode in SkipMode::ALL {
            for threading in [ThreadingMode::OverBands, ThreadingMode::InsideFft] {
                let comms = SimulatedComm::group(nranks).unwrap();
                let results: Vec<(GDistributedLayout, WaveBlockG, [[usize; 3]; 2])> =
                    std::thread::scope(|s| {
                        let handles: Vec<_> = comms
                            .into_iter()
                            .map(|comm| {
                                let sphere = sphere.clone();
                                let v_real = &v_real;
                                s.spawn(move || {
                                    let rank = comm.rank();
                                    let layout =
                                        GDistributedLayout::new(&sphere, n_bands, nranks, rank)
                                            .unwrap();
                                    let psi = WaveBlockG::synthetic(&sphere, &layout, 77);
                                    let mut out = WaveBlockG::zeros(&layout);
                                    let cfg = VariantAConfig {
                                        skip_mode,
                                        threading,
                                        n_threads: 2,
                                        batch_size: 2,
                                        backend: FftBackendKind::RustFft,
                                        mode: WavefunctionMode::Full,
                                    };
                                    let mut plan = VariantAPlan::new(
                                        sphere.clone(),
                                        layout.clone(),
                                        v_real,
                                        cfg,
                                    )
                                    .unwrap();
                                    let (_, audit) = plan
                                        .apply_timed_with_line_audit(&comm, &psi, &mut out)
                                        .unwrap();
                                    (layout, out, audit)
                                })
                            })
                            .collect();
                        handles.into_iter().map(|h| h.join().unwrap()).collect()
                    });

                let mut total_audit = [[0usize; 3]; 2];
                for (layout, out, audit) in &results {
                    let err = max_diff_against_global(layout, out, &ref_global);
                    assert!(
                        err < 1e-12,
                        "nranks={nranks} n_bands={n_bands} skip={skip_mode:?} threading={threading:?} rank={}: err {err:.3e}",
                        layout.rank()
                    );
                    for dir in 0..2 {
                        for axis in 0..3 {
                            total_audit[dir][axis] += audit[dir][axis];
                        }
                    }
                }
                let per_band = sphere.line_counts(skip_mode).active_per_axis;
                let expected = [
                    per_band[0] * n_bands,
                    per_band[1] * n_bands,
                    per_band[2] * n_bands,
                ];
                assert_eq!(total_audit[0], expected);
                assert_eq!(total_audit[1], expected);
            }
        }
    }
}

#[test]
fn bitwise_reproducibility_and_plan_cache_reuse_and_benchmark_timings() {
    let box_dims = [10, 10, 10];
    let sphere = GSphere::new(box_dims, GSphere::standard_radius(box_dims)).unwrap();
    let v_real = synthetic_potential(box_dims, 99);
    let nranks = 2;
    let n_bands = 5;

    let comms = SimulatedComm::group(nranks).unwrap();
    let outputs: Vec<(Vec<Complex64>, Vec<Complex64>)> = std::thread::scope(|s| {
        let handles: Vec<_> = comms
            .into_iter()
            .map(|comm| {
                let sphere = sphere.clone();
                let v_real = &v_real;
                s.spawn(move || {
                    let rank = comm.rank();
                    let layout = GDistributedLayout::new(&sphere, n_bands, nranks, rank).unwrap();
                    let psi = WaveBlockG::synthetic(&sphere, &layout, 99);
                    let mut out1 = WaveBlockG::zeros(&layout);
                    let mut out2 = WaveBlockG::zeros(&layout);
                    let cfg = VariantAConfig {
                        skip_mode: SkipMode::FirstTwoAxes,
                        threading: ThreadingMode::OverBands,
                        n_threads: 2,
                        batch_size: 2,
                        backend: FftBackendKind::RustFft,
                        mode: WavefunctionMode::Full,
                    };
                    let mut plan =
                        VariantAPlan::new(sphere.clone(), layout.clone(), v_real, cfg).unwrap();

                    // Warmup + benchmark reports separate transpose, local FFT,
                    // and load-imbalance timings.
                    let report = plan.benchmark(&comm, &psi, &mut out1, 1, 3).unwrap();
                    assert_eq!(report.samples.len(), 3);
                    assert!(report.total.min_s <= report.total.median_s);
                    assert!(report.total.median_s <= report.total.max_s);
                    assert!(report.transpose.min_s <= report.transpose.median_s);
                    assert!(report.local_fft.min_s <= report.local_fft.median_s);
                    assert!(report.load_imbalance.min_s <= report.load_imbalance.median_s);
                    assert!(report.load_imbalance.median_s <= report.load_imbalance.max_s);

                    // Plan cache entries stabilize after warmup.
                    let cached_before = plan.cached_plan_entries();
                    assert!(cached_before > 0);
                    plan.apply_timed(&comm, &psi, &mut out2).unwrap();
                    assert_eq!(plan.cached_plan_entries(), cached_before);

                    (out1.as_slice().to_vec(), out2.as_slice().to_vec())
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    for (r, (o1, o2)) in outputs.iter().enumerate() {
        assert_eq!(o1, o2, "rank {r}: repeated run was not bitwise identical");
    }
}

#[test]
fn load_imbalance_wait_is_reported_separately_from_transpose_when_nranks_exceeds_bands() {
    let box_dims = [24, 24, 24];
    let sphere = GSphere::new(box_dims, GSphere::standard_radius(box_dims)).unwrap();
    let v_real = synthetic_potential(box_dims, 141);
    let nranks = 2;
    let n_bands = 1;
    let iters = 5;

    let comms = SimulatedComm::group(nranks).unwrap();
    let per_rank: Vec<(
        usize,
        Vec<RoundTripTiming>,
        tenro_bench_fft::BenchmarkReport,
    )> = std::thread::scope(|s| {
        let handles: Vec<_> = comms
            .into_iter()
            .map(|comm| {
                let sphere = sphere.clone();
                let v_real = &v_real;
                s.spawn(move || {
                    let rank = comm.rank();
                    let layout = GDistributedLayout::new(&sphere, n_bands, nranks, rank).unwrap();
                    let psi = WaveBlockG::synthetic(&sphere, &layout, 141);
                    let mut out = WaveBlockG::zeros(&layout);
                    let cfg = VariantAConfig {
                        skip_mode: SkipMode::FirstTwoAxes,
                        threading: ThreadingMode::OverBands,
                        n_threads: 1,
                        batch_size: 1,
                        backend: FftBackendKind::RustFft,
                        mode: WavefunctionMode::Full,
                    };
                    let mut plan = VariantAPlan::new(sphere.clone(), layout, v_real, cfg).unwrap();
                    let n_bands_local = plan.band_distribution().n_bands_local();

                    // Warm up plan caches before collecting per-rank timings.
                    plan.apply_timed(&comm, &psi, &mut out).unwrap();

                    let mut local_timings = Vec::with_capacity(iters);
                    for _ in 0..iters {
                        comm.barrier().unwrap();
                        local_timings.push(plan.apply_timed(&comm, &psi, &mut out).unwrap());
                    }

                    let report = plan.benchmark(&comm, &psi, &mut out, 1, iters).unwrap();
                    (n_bands_local, local_timings, report)
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let (r0_bands, _, _) = &per_rank[0];
    let (r1_bands, r1_timings, report) = &per_rank[1];
    assert_eq!(*r0_bands, 1);
    assert_eq!(*r1_bands, 0);

    // On the idle rank (0 local bands), the wait for rank 0's local FFT must
    // appear in `load_imbalance`, not in `transpose_backward` or `transpose_total`,
    // and must still be included in `total`.
    for t in r1_timings {
        assert!(
            t.total >= t.load_imbalance,
            "total ({:?}) must include load_imbalance ({:?})",
            t.total,
            t.load_imbalance
        );
    }
    let r1_imb_med = DurationSummary::from_secs(
        &r1_timings
            .iter()
            .map(|t| t.load_imbalance.as_secs_f64())
            .collect::<Vec<_>>(),
    )
    .median_s;
    let r1_fft_med = DurationSummary::from_secs(
        &r1_timings
            .iter()
            .map(|t| t.local_fft.as_secs_f64())
            .collect::<Vec<_>>(),
    )
    .median_s;
    let r1_tr_bwd_med = DurationSummary::from_secs(
        &r1_timings
            .iter()
            .map(|t| t.transpose_backward.as_secs_f64())
            .collect::<Vec<_>>(),
    )
    .median_s;
    let r1_tr_tot_med = DurationSummary::from_secs(
        &r1_timings
            .iter()
            .map(|t| t.transpose_total().as_secs_f64())
            .collect::<Vec<_>>(),
    )
    .median_s;

    assert!(
        r1_imb_med > r1_fft_med,
        "idle rank should report wait as load_imbalance ({r1_imb_med:.3e}s) > local_fft ({r1_fft_med:.3e}s)"
    );
    assert!(
        r1_imb_med > r1_tr_bwd_med,
        "idle rank wait must be in load_imbalance ({r1_imb_med:.3e}s), not transpose_backward ({r1_tr_bwd_med:.3e}s)"
    );
    assert!(
        r1_imb_med > r1_tr_tot_med,
        "idle rank wait must be in load_imbalance ({r1_imb_med:.3e}s), not transpose_total ({r1_tr_tot_med:.3e}s)"
    );
    assert!(
        report.load_imbalance.median_s > report.transpose.median_s,
        "synchronized report load_imbalance ({:.3e}s) should exceed transpose ({:.3e}s) when nranks > n_bands",
        report.load_imbalance.median_s,
        report.transpose.median_s
    );
    assert!(
        report.total.median_s >= report.load_imbalance.median_s,
        "synchronized total ({:.3e}s) must include load_imbalance ({:.3e}s)",
        report.total.median_s,
        report.load_imbalance.median_s
    );
}

#[test]
fn auto_threading_resolves_uniformly_across_ranks_with_uneven_bands() {
    let box_dims = [8, 8, 8];
    let sphere = GSphere::new(box_dims, GSphere::standard_radius(box_dims)).unwrap();
    let v_real = synthetic_potential(box_dims, 151);
    let nranks = 2;
    let n_threads = 4;

    // 7 bands across 2 ranks -> rank 0 has 4 bands, rank 1 has 3 bands:
    // ceil(7 / 2) = 4 >= 4 -> all ranks uniformly choose OverBands.
    // 5 bands across 2 ranks -> rank 0 has 3 bands, rank 1 has 2 bands:
    // ceil(5 / 2) = 3 < 4 -> all ranks uniformly choose InsideFft.
    for (n_bands, expected_mode) in [
        (7usize, ThreadingMode::OverBands),
        (5usize, ThreadingMode::InsideFft),
    ] {
        let psi_global = build_global_psi(&sphere, n_bands, 151);
        let ref_global = apply_v_loc_dense(&sphere, &v_real, &psi_global, n_bands).unwrap();
        let comms = SimulatedComm::group(nranks).unwrap();
        let results: Vec<(GDistributedLayout, WaveBlockG, ThreadingMode)> =
            std::thread::scope(|s| {
                let handles: Vec<_> = comms
                    .into_iter()
                    .map(|comm| {
                        let sphere = sphere.clone();
                        let v_real = &v_real;
                        s.spawn(move || {
                            let rank = comm.rank();
                            let layout =
                                GDistributedLayout::new(&sphere, n_bands, nranks, rank).unwrap();
                            let psi = WaveBlockG::synthetic(&sphere, &layout, 151);
                            let mut out = WaveBlockG::zeros(&layout);
                            let cfg = VariantAConfig {
                                skip_mode: SkipMode::FirstTwoAxes,
                                threading: ThreadingMode::Auto,
                                n_threads,
                                batch_size: 2,
                                backend: FftBackendKind::RustFft,
                                mode: WavefunctionMode::Full,
                            };
                            let mut plan =
                                VariantAPlan::new(sphere.clone(), layout.clone(), v_real, cfg)
                                    .unwrap();
                            let effective = plan.effective_threading();
                            plan.apply_timed(&comm, &psi, &mut out).unwrap();
                            (layout, out, effective)
                        })
                    })
                    .collect();
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });

        for (layout, out, effective) in &results {
            assert_eq!(
                *effective,
                expected_mode,
                "nranks={nranks} n_bands={n_bands} rank={}: expected uniform {expected_mode:?}, got {effective:?}",
                layout.rank()
            );
            let err = max_diff_against_global(layout, out, &ref_global);
            assert!(
                err < 1e-12,
                "nranks={nranks} n_bands={n_bands} rank={}: err {err:.3e}",
                layout.rank()
            );
        }
    }
}

#[test]
fn simulated_comm_count_mismatch_returns_error_without_hanging() {
    let comms = SimulatedComm::group(2).unwrap();
    let results: Vec<Result<(), FftBenchError>> = std::thread::scope(|s| {
        let handles: Vec<_> = comms
            .into_iter()
            .map(|comm| {
                s.spawn(move || {
                    if comm.rank() == 0 {
                        let send = vec![Complex64::new(1.0, 0.0); 2];
                        let mut recv = vec![Complex64::new(0.0, 0.0); 1];
                        // Sends 2 elements to rank 1, expects 1 from rank 1.
                        comm.all_to_all_v(&send, &[0, 2], &[0, 0], &mut recv, &[0, 1], &[0, 0])
                    } else {
                        let send = vec![Complex64::new(2.0, 0.0); 1];
                        let mut recv = vec![Complex64::new(0.0, 0.0); 3];
                        // Sends 1 element to rank 0, but wrongly expects 3 from rank 0.
                        comm.all_to_all_v(&send, &[1, 0], &[0, 0], &mut recv, &[3, 0], &[0, 0])
                    }
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    assert!(results[0].is_ok(), "rank 0 should complete cleanly");
    assert!(
        matches!(results[1], Err(FftBenchError::Mpi(_))),
        "rank 1 should report count mismatch error, got {:?}",
        results[1]
    );
}

#[test]
fn real_gamma_half_sphere_matches_full_sphere_dense_reference() {
    let box_dims = [8, 8, 8];
    let full = GSphere::new(box_dims, GSphere::standard_radius(box_dims)).unwrap();
    let half = full.real_gamma_half().unwrap();
    let v_real = synthetic_potential(box_dims, 211);

    // Map full-sphere G vector -> index.
    let mut full_index = std::collections::BTreeMap::new();
    for (idx, &g) in full.g_vecs().iter().enumerate() {
        full_index.insert(g, idx);
    }

    for n_bands in [1usize, 2, 3, 5] {
        let layout = GDistributedLayout::new(&half, n_bands, 1, 0).unwrap();
        let psi = WaveBlockG::synthetic_real_gamma(&half, &layout, 211);
        let mut out = WaveBlockG::zeros(&layout);
        let comm = SerialComm;

        // Build the full-sphere coefficients (Hermitian partners) and the dense reference.
        let n_g_full = full.n_g();
        let mut psi_full = vec![Complex64::new(0.0, 0.0); n_g_full * n_bands];
        for band in 0..n_bands {
            for (lg, &g_idx) in layout.local_g_indices().iter().enumerate() {
                let g = half.g_vecs()[g_idx];
                let c = psi.band_slice(band)[lg];
                let ip = full_index[&g];
                psi_full[band * n_g_full + ip] = c;
                if g != [0, 0, 0] {
                    let im = full_index[&[-g[0], -g[1], -g[2]]];
                    psi_full[band * n_g_full + im] = c.conj();
                }
            }
        }
        let ref_full = apply_v_loc_dense(&full, &v_real, &psi_full, n_bands).unwrap();

        for skip_mode in SkipMode::ALL {
            let per_axis = full.line_counts(skip_mode).active_per_axis;
            for batch_size in [1usize, 2, 4] {
                for threading in [ThreadingMode::OverBands, ThreadingMode::InsideFft] {
                    let expected_lanes = n_bands.div_ceil(2);
                    let expected = [
                        per_axis[0] * expected_lanes,
                        per_axis[1] * expected_lanes,
                        per_axis[2] * expected_lanes,
                    ];
                    let cfg = VariantAConfig {
                        skip_mode,
                        threading,
                        n_threads: 2,
                        batch_size,
                        backend: FftBackendKind::RustFft,
                        mode: WavefunctionMode::RealGamma,
                    };
                    let mut plan =
                        VariantAPlan::new(half.clone(), layout.clone(), &v_real, cfg).unwrap();
                    let (_, audit) = plan
                        .apply_timed_with_line_audit(&comm, &psi, &mut out)
                        .unwrap();
                    assert_eq!(
                        audit[0], expected,
                        "gamma n_bands={n_bands} skip={skip_mode:?} batch={batch_size}: fwd audit"
                    );
                    assert_eq!(audit[1], expected, "gamma bwd audit");
                    for band in 0..n_bands {
                        for (lg, &g_idx) in layout.local_g_indices().iter().enumerate() {
                            let g = half.g_vecs()[g_idx];
                            let want = ref_full[band * n_g_full + full_index[&g]];
                            let got = out.band_slice(band)[lg];
                            assert!(
                                (got - want).norm() < 1e-12,
                                "gamma n_bands={n_bands} skip={skip_mode:?} batch={batch_size} threading={threading:?} band={band} g={g:?}: got {got:?} want {want:?}"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn multi_rank_real_gamma_matches_dense_reference() {
    let box_dims = [8, 8, 8];
    let full = GSphere::new(box_dims, GSphere::standard_radius(box_dims)).unwrap();
    let half = full.real_gamma_half().unwrap();
    let v_real = synthetic_potential(box_dims, 223);
    let mut full_index = std::collections::BTreeMap::new();
    for (idx, &g) in full.g_vecs().iter().enumerate() {
        full_index.insert(g, idx);
    }
    let n_g_full = full.n_g();

    for n_bands in [3usize, 5] {
        let mut psi_full = vec![Complex64::new(0.0, 0.0); n_g_full * n_bands];
        for band in 0..n_bands {
            for &g in half.g_vecs() {
                let mut c = synthetic_coeff(g, band, 223);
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
        let ref_full = apply_v_loc_dense(&full, &v_real, &psi_full, n_bands).unwrap();

        for nranks in [2usize, 3] {
            let comms = SimulatedComm::group(nranks).unwrap();
            let results: Vec<(GDistributedLayout, WaveBlockG)> = std::thread::scope(|s| {
                let handles: Vec<_> = comms
                    .into_iter()
                    .map(|comm| {
                        let half = half.clone();
                        let v_real = &v_real;
                        s.spawn(move || {
                            let rank = comm.rank();
                            let layout =
                                GDistributedLayout::new(&half, n_bands, nranks, rank).unwrap();
                            let psi = WaveBlockG::synthetic_real_gamma(&half, &layout, 223);
                            let mut out = WaveBlockG::zeros(&layout);
                            let cfg = VariantAConfig {
                                skip_mode: SkipMode::FirstTwoAxes,
                                threading: ThreadingMode::OverBands,
                                n_threads: 2,
                                batch_size: 2,
                                backend: FftBackendKind::RustFft,
                                mode: WavefunctionMode::RealGamma,
                            };
                            let mut plan =
                                VariantAPlan::new(half.clone(), layout.clone(), v_real, cfg)
                                    .unwrap();
                            plan.apply_timed(&comm, &psi, &mut out).unwrap();
                            (layout, out)
                        })
                    })
                    .collect();
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });
            for (layout, out) in &results {
                for band in 0..n_bands {
                    for (lg, &g_idx) in layout.local_g_indices().iter().enumerate() {
                        let g = half.g_vecs()[g_idx];
                        let got = out.band_slice(band)[lg];
                        let want = ref_full[band * n_g_full + full_index[&g]];
                        assert!(
                            (got - want).norm() < 1e-12,
                            "variant a gamma nranks={nranks} n_bands={n_bands} rank={} band={band}: got {got:?} want {want:?}",
                            layout.rank()
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn auto_threading_at_gamma_uses_packed_lane_count() {
    let box_dims = [8, 8, 8];
    let full = GSphere::new(box_dims, GSphere::standard_radius(box_dims)).unwrap();
    let half = full.real_gamma_half().unwrap();
    let v_real = synthetic_potential(box_dims, 157);
    let nranks = 2;
    let n_threads = 4;

    // 7 bands -> max 4 local bands -> 2 packed lanes < 4 threads: InsideFft.
    // 13 bands -> max 7 local bands -> 4 packed lanes >= 4 threads: OverBands.
    for (n_bands, expected_mode) in [
        (7usize, ThreadingMode::InsideFft),
        (13usize, ThreadingMode::OverBands),
    ] {
        let comms = SimulatedComm::group(nranks).unwrap();
        let effective: Vec<ThreadingMode> = std::thread::scope(|s| {
            let handles: Vec<_> = comms
                .into_iter()
                .map(|comm| {
                    let half = half.clone();
                    let v_real = &v_real;
                    s.spawn(move || {
                        let rank = comm.rank();
                        let layout = GDistributedLayout::new(&half, n_bands, nranks, rank).unwrap();
                        let cfg = VariantAConfig {
                            skip_mode: SkipMode::FirstTwoAxes,
                            threading: ThreadingMode::Auto,
                            n_threads,
                            batch_size: 2,
                            backend: FftBackendKind::RustFft,
                            mode: WavefunctionMode::RealGamma,
                        };
                        let plan = VariantAPlan::new(half.clone(), layout, v_real, cfg).unwrap();
                        plan.effective_threading()
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for mode in effective {
            assert_eq!(mode, expected_mode, "n_bands={n_bands}");
        }
    }
}
