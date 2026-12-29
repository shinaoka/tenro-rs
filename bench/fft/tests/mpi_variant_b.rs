//! Real MPI integration test for variant (b), run under `mpirun -np N` in CI.

use std::collections::BTreeMap;

use mpi::collective::{CommunicatorCollectives, SystemOperation};
use num_complex::Complex64;
use tenro_bench_fft::{
    Comm, FftBackendKind, GDistributedLayout, GSphere, MpiComm, SkipMode, VariantBConfig,
    VariantBPlan, WaveBlockG, WavefunctionMode, reference::apply_v_loc_dense, synthetic_coeff,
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

fn total_audit<C: mpi::traits::Communicator>(world: &C, audit: [[usize; 3]; 2]) -> [[usize; 3]; 2] {
    let mut out = [[0usize; 3]; 2];
    for (dir_out, dir_audit) in out.iter_mut().zip(audit.iter()) {
        let local = dir_audit.map(|v| v as u64);
        let mut sum = [0u64; 3];
        world.all_reduce_into(&local, &mut sum, SystemOperation::sum());
        for (slot, value) in dir_out.iter_mut().zip(sum.iter()) {
            *slot = *value as usize;
        }
    }
    out
}

fn check_local_output(
    layout: &GDistributedLayout,
    out: &WaveBlockG,
    ref_global: &[Complex64],
    sphere_n_g: usize,
    context: &str,
) {
    for band in 0..layout.n_bands() {
        for (lg, &g_idx) in layout.local_g_indices().iter().enumerate() {
            let got = out.band_slice(band)[lg];
            let want = ref_global[band * sphere_n_g + g_idx];
            assert!(
                (got - want).norm() < 1e-12,
                "{context} rank={} band={band}: got {got:?} want {want:?}",
                layout.rank()
            );
        }
    }
}

#[test]
fn mpi_variant_b_matches_dense_reference_full_and_gamma() {
    let (universe, _provided) = mpi::initialize_with_threading(mpi::Threading::Funneled)
        .expect("MPI initialization failed");
    let world = universe.world();
    let comm = MpiComm::new(&world).expect("wrap MPI communicator");
    let nranks = comm.size();
    let rank = comm.rank();

    let box_dims = [8, 8, 8];
    let full = GSphere::new(box_dims, GSphere::standard_radius(box_dims)).unwrap();
    let v_real = synthetic_potential(box_dims, 503);
    let per_axis_full = full.line_counts(SkipMode::None).active_per_axis;

    // Full sphere cases.
    for n_bands in [1usize, 3, 5] {
        let psi_global = build_global_psi(&full, n_bands, 503);
        let ref_global = apply_v_loc_dense(&full, &v_real, &psi_global, n_bands).unwrap();
        let layout = GDistributedLayout::new(&full, n_bands, nranks, rank).unwrap();
        let psi = WaveBlockG::synthetic(&full, &layout, 503);
        let mut out = WaveBlockG::zeros(&layout);
        for batch_size in [1usize, 2, usize::MAX] {
            for n_threads in [1usize, 2] {
                let cfg = VariantBConfig {
                    n_threads,
                    batch_size,
                    backend: FftBackendKind::RustFft,
                    mode: WavefunctionMode::Full,
                };
                let mut plan =
                    VariantBPlan::new(&world, full.clone(), layout.clone(), &v_real, cfg).unwrap();
                let (_, audit) = plan
                    .apply_timed_with_line_audit(&comm, &psi, &mut out)
                    .unwrap();
                let expected = [
                    per_axis_full[0] * n_bands,
                    per_axis_full[1] * n_bands,
                    per_axis_full[2] * n_bands,
                ];
                let sum = total_audit(&world, audit);
                assert_eq!(
                    sum[0], expected,
                    "variant b full n_bands={n_bands} batch={batch_size}: fwd audit sum"
                );
                assert_eq!(sum[1], expected, "variant b full bwd audit sum");
                check_local_output(
                    &layout,
                    &out,
                    &ref_global,
                    full.n_g(),
                    &format!(
                        "variant b full n_bands={n_bands} batch={batch_size} threads={n_threads}"
                    ),
                );
            }
        }
    }

    // Real-Γ half-sphere cases with packed band pairs and an odd last band.
    let half = full.real_gamma_half().unwrap();
    let mut full_index = BTreeMap::new();
    for (idx, &g) in full.g_vecs().iter().enumerate() {
        full_index.insert(g, idx);
    }
    for n_bands in [1usize, 2, 3, 5] {
        let lanes = n_bands.div_ceil(2);
        let layout = GDistributedLayout::new(&half, n_bands, nranks, rank).unwrap();
        let psi = WaveBlockG::synthetic_real_gamma(&half, &layout, 503);
        let mut out = WaveBlockG::zeros(&layout);

        let n_g_full = full.n_g();
        let mut psi_full = vec![Complex64::new(0.0, 0.0); n_g_full * n_bands];
        for band in 0..n_bands {
            for &g in half.g_vecs() {
                let mut c = synthetic_coeff(g, band, 503);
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
        let ref_global = apply_v_loc_dense(&full, &v_real, &psi_full, n_bands).unwrap();

        for batch_size in [1usize, 2, usize::MAX] {
            let cfg = VariantBConfig {
                n_threads: 2,
                batch_size,
                backend: FftBackendKind::RustFft,
                mode: WavefunctionMode::RealGamma,
            };
            let mut plan =
                VariantBPlan::new(&world, half.clone(), layout.clone(), &v_real, cfg).unwrap();
            let (_, audit) = plan
                .apply_timed_with_line_audit(&comm, &psi, &mut out)
                .unwrap();
            let expected = [
                per_axis_full[0] * lanes,
                per_axis_full[1] * lanes,
                per_axis_full[2] * lanes,
            ];
            let sum = total_audit(&world, audit);
            assert_eq!(
                sum[0], expected,
                "variant b gamma n_bands={n_bands} batch={batch_size}: fwd audit sum"
            );
            assert_eq!(sum[1], expected, "variant b gamma bwd audit sum");

            for band in 0..n_bands {
                for (lg, &g_idx) in layout.local_g_indices().iter().enumerate() {
                    let g = half.g_vecs()[g_idx];
                    let got = out.band_slice(band)[lg];
                    let want = ref_global[band * n_g_full + full_index[&g]];
                    assert!(
                        (got - want).norm() < 1e-12,
                        "variant b gamma n_bands={n_bands} batch={batch_size} band={band} g={g:?}: got {got:?} want {want:?}"
                    );
                }
            }
        }
    }
}
