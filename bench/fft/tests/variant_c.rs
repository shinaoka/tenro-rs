use std::collections::BTreeMap;

use num_complex::Complex64;
use tenro_bench_fft::{
    Comm, FftBackendKind, GDistributedLayout, GSphere, SerialComm, SimulatedComm, SkipMode,
    ThreadingMode, VariantCConfig, VariantCPlan, WaveBlockG, WavefunctionMode,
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

fn full_index_map(sphere: &GSphere) -> BTreeMap<[i32; 3], usize> {
    sphere
        .g_vecs()
        .iter()
        .enumerate()
        .map(|(i, &g)| (g, i))
        .collect()
}

#[test]
fn variant_c_full_sphere_matches_dense_reference_serial_and_simulated() {
    let box_dims = [8, 10, 8];
    let sphere = GSphere::new(box_dims, GSphere::standard_radius(box_dims)).unwrap();
    let v_real = synthetic_potential(box_dims, 307);
    let per_axis = sphere.line_counts(SkipMode::FirstTwoAxes).active_per_axis;

    for n_bands in [1usize, 3, 5] {
        let psi_global = build_global_psi(&sphere, n_bands, 307);
        let ref_global = apply_v_loc_dense(&sphere, &v_real, &psi_global, n_bands).unwrap();

        // Serial check, including exact line audit.
        let layout = GDistributedLayout::new(&sphere, n_bands, 1, 0).unwrap();
        let psi = WaveBlockG::synthetic(&sphere, &layout, 307);
        let mut out = WaveBlockG::zeros(&layout);
        for batch_size in [1usize, 2, usize::MAX] {
            let cfg = VariantCConfig {
                threading: ThreadingMode::InsideFft,
                n_threads: 2,
                batch_size,
                backend: FftBackendKind::RustFft,
                mode: WavefunctionMode::Full,
            };
            let mut plan = VariantCPlan::new(sphere.clone(), layout.clone(), &v_real, cfg).unwrap();
            let (_, audit) = plan
                .apply_timed_with_line_audit(&SerialComm, &psi, &mut out)
                .unwrap();
            let expected = [
                per_axis[0] * n_bands,
                per_axis[1] * n_bands,
                per_axis[2] * n_bands,
            ];
            assert_eq!(audit[0], expected, "serial fwd audit n_bands={n_bands}");
            assert_eq!(audit[1], expected, "serial bwd audit n_bands={n_bands}");
            for band in 0..n_bands {
                for (lg, &g_idx) in layout.local_g_indices().iter().enumerate() {
                    let got = out.band_slice(band)[lg];
                    let want = ref_global[band * sphere.n_g() + g_idx];
                    assert!(
                        (got - want).norm() < 1e-12,
                        "serial n_bands={n_bands} batch={batch_size} band={band}: got {got:?} want {want:?}"
                    );
                }
            }
        }

        // Simulated multi-rank check.
        for nranks in [2usize, 3] {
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
                                let psi = WaveBlockG::synthetic(&sphere, &layout, 307);
                                let mut out = WaveBlockG::zeros(&layout);
                                let cfg = VariantCConfig {
                                    threading: ThreadingMode::InsideFft,
                                    n_threads: 2,
                                    batch_size: 2,
                                    backend: FftBackendKind::RustFft,
                                    mode: WavefunctionMode::Full,
                                };
                                let mut plan =
                                    VariantCPlan::new(sphere.clone(), layout.clone(), v_real, cfg)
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
                for band in 0..n_bands {
                    for (lg, &g_idx) in layout.local_g_indices().iter().enumerate() {
                        let got = out.band_slice(band)[lg];
                        let want = ref_global[band * sphere.n_g() + g_idx];
                        assert!(
                            (got - want).norm() < 1e-12,
                            "nranks={nranks} n_bands={n_bands} rank={} band={band}: got {got:?} want {want:?}",
                            layout.rank()
                        );
                    }
                }
                for (total_dir, audit_dir) in total_audit.iter_mut().zip(audit.iter()) {
                    for (total, &count) in total_dir.iter_mut().zip(audit_dir.iter()) {
                        *total += count;
                    }
                }
            }
            let expected = [
                per_axis[0] * n_bands,
                per_axis[1] * n_bands,
                per_axis[2] * n_bands,
            ];
            assert_eq!(
                total_audit[0], expected,
                "nranks={nranks} n_bands={n_bands}: fwd audit"
            );
            assert_eq!(
                total_audit[1], expected,
                "nranks={nranks} n_bands={n_bands}: bwd audit"
            );
        }
    }
}

#[test]
fn variant_c_real_gamma_matches_full_dense_reference() {
    let box_dims = [8, 8, 8];
    let full = GSphere::new(box_dims, GSphere::standard_radius(box_dims)).unwrap();
    let half = full.real_gamma_half().unwrap();
    let v_real = synthetic_potential(box_dims, 401);
    let full_index = full_index_map(&full);
    let per_axis = full.line_counts(SkipMode::FirstTwoAxes).active_per_axis;

    for n_bands in [1usize, 2, 3, 5] {
        let lanes = n_bands.div_ceil(2);
        let layout = GDistributedLayout::new(&half, n_bands, 1, 0).unwrap();
        let psi = WaveBlockG::synthetic_real_gamma(&half, &layout, 401);
        let mut out = WaveBlockG::zeros(&layout);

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

        for batch_size in [1usize, 2, usize::MAX] {
            let cfg = VariantCConfig {
                threading: ThreadingMode::InsideFft,
                n_threads: 2,
                batch_size,
                backend: FftBackendKind::RustFft,
                mode: WavefunctionMode::RealGamma,
            };
            let mut plan = VariantCPlan::new(half.clone(), layout.clone(), &v_real, cfg).unwrap();
            let (_, audit) = plan
                .apply_timed_with_line_audit(&SerialComm, &psi, &mut out)
                .unwrap();
            let expected = [
                per_axis[0] * lanes,
                per_axis[1] * lanes,
                per_axis[2] * lanes,
            ];
            assert_eq!(
                audit[0], expected,
                "gamma serial n_bands={n_bands} batch={batch_size}: fwd audit"
            );
            assert_eq!(audit[1], expected, "gamma serial bwd audit");
            for band in 0..n_bands {
                for (lg, &g_idx) in layout.local_g_indices().iter().enumerate() {
                    let g = half.g_vecs()[g_idx];
                    let want = ref_full[band * n_g_full + full_index[&g]];
                    let got = out.band_slice(band)[lg];
                    assert!(
                        (got - want).norm() < 1e-12,
                        "gamma serial n_bands={n_bands} batch={batch_size} band={band} g={g:?}: got {got:?} want {want:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn variant_c_rejects_more_ranks_than_axis0_planes() {
    let box_dims = [4, 8, 8];
    let sphere = GSphere::new(box_dims, GSphere::standard_radius(box_dims)).unwrap();
    let v_real = synthetic_potential(box_dims, 5);
    let nranks = 5;
    let layout = GDistributedLayout::new(&sphere, 2, nranks, 0).unwrap();
    let cfg = VariantCConfig {
        threading: ThreadingMode::InsideFft,
        n_threads: 1,
        batch_size: 1,
        backend: FftBackendKind::RustFft,
        mode: WavefunctionMode::Full,
    };
    let result = VariantCPlan::new(sphere, layout, &v_real, cfg);
    assert!(matches!(
        result,
        Err(tenro_bench_fft::FftBenchError::PlaneCountExceeded {
            nranks: 5,
            planes: 4
        })
    ));
}

#[test]
fn variant_c_real_gamma_multi_rank_matches_dense_reference() {
    let box_dims = [8, 8, 8];
    let full = GSphere::new(box_dims, GSphere::standard_radius(box_dims)).unwrap();
    let half = full.real_gamma_half().unwrap();
    let v_real = synthetic_potential(box_dims, 409);
    let full_index = full_index_map(&full);
    let n_g_full = full.n_g();
    let per_axis = full.line_counts(SkipMode::FirstTwoAxes).active_per_axis;

    for n_bands in [3usize, 5] {
        let lanes = n_bands.div_ceil(2);
        let mut psi_full = vec![Complex64::new(0.0, 0.0); n_g_full * n_bands];
        for band in 0..n_bands {
            for &g in half.g_vecs() {
                let mut c = synthetic_coeff(g, band, 409);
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
            let results: Vec<(GDistributedLayout, WaveBlockG, [[usize; 3]; 2])> =
                std::thread::scope(|s| {
                    let handles: Vec<_> = comms
                        .into_iter()
                        .map(|comm| {
                            let half = half.clone();
                            let v_real = &v_real;
                            s.spawn(move || {
                                let rank = comm.rank();
                                let layout =
                                    GDistributedLayout::new(&half, n_bands, nranks, rank).unwrap();
                                let psi = WaveBlockG::synthetic_real_gamma(&half, &layout, 409);
                                let mut out = WaveBlockG::zeros(&layout);
                                let cfg = VariantCConfig {
                                    threading: ThreadingMode::InsideFft,
                                    n_threads: 2,
                                    batch_size: 2,
                                    backend: FftBackendKind::RustFft,
                                    mode: WavefunctionMode::RealGamma,
                                };
                                let mut plan =
                                    VariantCPlan::new(half.clone(), layout.clone(), v_real, cfg)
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
                for band in 0..n_bands {
                    for (lg, &g_idx) in layout.local_g_indices().iter().enumerate() {
                        let g = half.g_vecs()[g_idx];
                        let got = out.band_slice(band)[lg];
                        let want = ref_full[band * n_g_full + full_index[&g]];
                        assert!(
                            (got - want).norm() < 1e-12,
                            "variant c gamma nranks={nranks} n_bands={n_bands} rank={} band={band}: got {got:?} want {want:?}",
                            layout.rank()
                        );
                    }
                }
                for (total_dir, audit_dir) in total_audit.iter_mut().zip(audit.iter()) {
                    for (total, &count) in total_dir.iter_mut().zip(audit_dir.iter()) {
                        *total += count;
                    }
                }
            }
            let expected = [
                per_axis[0] * lanes,
                per_axis[1] * lanes,
                per_axis[2] * lanes,
            ];
            assert_eq!(total_audit[0], expected);
            assert_eq!(total_audit[1], expected);
        }
    }
}

fn assert_outputs_close(layout: &GDistributedLayout, a: &WaveBlockG, b: &WaveBlockG, ctx: &str) {
    for band in 0..layout.n_bands() {
        let left = a.band_slice(band);
        let right = b.band_slice(band);
        for (lg, &g_idx) in layout.local_g_indices().iter().enumerate() {
            let diff = (left[lg] - right[lg]).norm();
            assert!(
                diff < 1e-12,
                "{ctx} rank={} band={band} g_idx={g_idx}: diff {diff:.3e}",
                layout.rank()
            );
        }
    }
}

#[test]
fn variant_c_over_bands_agrees_with_inside_fft_and_auto_resolves() {
    let full = GSphere::new([8, 8, 8], GSphere::standard_radius([8, 8, 8])).unwrap();
    let half = full.real_gamma_half().unwrap();
    let v_real = synthetic_potential([8, 8, 8], 613);
    let per_axis = full.line_counts(SkipMode::FirstTwoAxes).active_per_axis;

    for (sphere, mode) in [
        (full.clone(), WavefunctionMode::Full),
        (half.clone(), WavefunctionMode::RealGamma),
    ] {
        for n_bands in [3usize, 5] {
            let layout = GDistributedLayout::new(&sphere, n_bands, 1, 0).unwrap();
            let psi = match mode {
                WavefunctionMode::Full => WaveBlockG::synthetic(&sphere, &layout, 613),
                WavefunctionMode::RealGamma => {
                    WaveBlockG::synthetic_real_gamma(&sphere, &layout, 613)
                }
            };
            let mut out = WaveBlockG::zeros(&layout);
            let lanes = mode.n_lanes(n_bands);
            let expected = [
                per_axis[0] * lanes,
                per_axis[1] * lanes,
                per_axis[2] * lanes,
            ];
            for batch_size in [1usize, 2, usize::MAX] {
                let mut outputs = Vec::new();
                for threading in [ThreadingMode::OverBands, ThreadingMode::InsideFft] {
                    let cfg = VariantCConfig {
                        threading,
                        n_threads: 2,
                        batch_size,
                        backend: FftBackendKind::RustFft,
                        mode,
                    };
                    let mut plan =
                        VariantCPlan::new(sphere.clone(), layout.clone(), &v_real, cfg).unwrap();
                    assert_eq!(plan.effective_threading(), threading);
                    let (_, audit) = plan
                        .apply_timed_with_line_audit(&SerialComm, &psi, &mut out)
                        .unwrap();
                    assert_eq!(
                        audit,
                        [expected, expected],
                        "mode={mode:?} n_bands={n_bands} batch={batch_size} threading={threading:?}"
                    );
                    outputs.push(out.as_slice().to_vec());
                }
                assert!(
                    outputs[0]
                        .iter()
                        .zip(outputs[1].iter())
                        .map(|(a, b)| (*a - *b).norm())
                        .fold(0.0_f64, f64::max)
                        < 1e-12,
                    "over-bands vs inside-fft mismatch mode={mode:?} n_bands={n_bands} batch={batch_size}"
                );
            }

            // Auto chooses over-bands when lanes >= threads and inside-fft otherwise.
            for (n_threads, expected_mode) in [
                (
                    2usize,
                    if lanes >= 2 {
                        ThreadingMode::OverBands
                    } else {
                        ThreadingMode::InsideFft
                    },
                ),
                (lanes + 1, ThreadingMode::InsideFft),
            ] {
                let cfg = VariantCConfig {
                    threading: ThreadingMode::Auto,
                    n_threads,
                    batch_size: 2,
                    backend: FftBackendKind::RustFft,
                    mode,
                };
                let plan = VariantCPlan::new(sphere.clone(), layout.clone(), &v_real, cfg).unwrap();
                assert_eq!(
                    plan.effective_threading(),
                    expected_mode,
                    "auto mode={mode:?} n_bands={n_bands} lanes={lanes} threads={n_threads}"
                );
            }
        }
    }

    // Simulated multi-rank over-bands agrees with inside-fft, in both modes.
    let n_bands = 3;
    for (sphere, mode) in [
        (full.clone(), WavefunctionMode::Full),
        (half.clone(), WavefunctionMode::RealGamma),
    ] {
        for nranks in [2usize, 3] {
            let comms = SimulatedComm::group(nranks).unwrap();
            let results: Vec<(GDistributedLayout, Vec<Complex64>, Vec<Complex64>)> =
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
                                let psi = match mode {
                                    WavefunctionMode::Full => {
                                        WaveBlockG::synthetic(&sphere, &layout, 613)
                                    }
                                    WavefunctionMode::RealGamma => {
                                        WaveBlockG::synthetic_real_gamma(&sphere, &layout, 613)
                                    }
                                };
                                let mut out = WaveBlockG::zeros(&layout);
                                let mut outputs = Vec::new();
                                for threading in
                                    [ThreadingMode::OverBands, ThreadingMode::InsideFft]
                                {
                                    let cfg = VariantCConfig {
                                        threading,
                                        n_threads: 2,
                                        batch_size: 2,
                                        backend: FftBackendKind::RustFft,
                                        mode,
                                    };
                                    let mut plan = VariantCPlan::new(
                                        sphere.clone(),
                                        layout.clone(),
                                        v_real,
                                        cfg,
                                    )
                                    .unwrap();
                                    plan.apply_timed(&comm, &psi, &mut out).unwrap();
                                    outputs.push(out.as_slice().to_vec());
                                }
                                let inside = outputs.pop().unwrap();
                                let over = outputs.pop().unwrap();
                                (layout, over, inside)
                            })
                        })
                        .collect();
                    handles.into_iter().map(|h| h.join().unwrap()).collect()
                });
            for (layout, over, inside) in &results {
                let a = WaveBlockG::from_vec(layout, over.clone()).unwrap();
                let b = WaveBlockG::from_vec(layout, inside.clone()).unwrap();
                assert_outputs_close(
                    layout,
                    &a,
                    &b,
                    &format!("simulated multi-rank variant c mode={mode:?} nranks={nranks}"),
                );
            }
        }
    }
}

#[test]
fn variant_c_shared_engine_width_matches_threads() {
    let box_dims = [8, 8, 8];
    let sphere = GSphere::new(box_dims, GSphere::standard_radius(box_dims)).unwrap();
    let v_real = synthetic_potential(box_dims, 709);
    let n_bands = 4;
    let layout = GDistributedLayout::new(&sphere, n_bands, 1, 0).unwrap();
    for threading in [ThreadingMode::OverBands, ThreadingMode::InsideFft] {
        let cfg = VariantCConfig {
            threading,
            n_threads: 4,
            batch_size: 1,
            backend: FftBackendKind::RustFft,
            mode: WavefunctionMode::Full,
        };
        let mut plan = VariantCPlan::new(sphere.clone(), layout.clone(), &v_real, cfg).unwrap();
        assert_eq!(plan.effective_threading(), threading);
        assert_eq!(
            plan.shared_engine_mut().map(|engine| engine.num_threads()),
            Some(4),
            "variant c shared engine width for {threading:?} at 4 threads"
        );
    }
}
