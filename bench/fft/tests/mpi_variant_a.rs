//! Real MPI integration test for variant (a), run under `mpirun -np 2` in CI.

use num_complex::Complex64;
use tenro_bench_fft::{
    Comm, FftBackendKind, GDistributedLayout, GSphere, MpiComm, SkipMode, ThreadingMode,
    VariantAConfig, VariantAPlan, WaveBlockG, WavefunctionMode, reference::apply_v_loc_dense,
    synthetic_coeff, synthetic_potential,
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
fn mpi_variant_a_matches_dense_reference() {
    let (universe, _provided) = mpi::initialize_with_threading(mpi::Threading::Funneled)
        .expect("MPI initialization failed");
    let world = universe.world();
    let comm = MpiComm::new(&world).expect("wrap MPI communicator");
    let nranks = comm.size();
    let rank = comm.rank();

    let box_dims = [10, 10, 10];
    let sphere = GSphere::new(box_dims, GSphere::standard_radius(box_dims)).unwrap();
    let v_real = synthetic_potential(box_dims, 123);

    // Test both n_bands >= nranks (5 bands) and n_bands < nranks (1 band under -np 2).
    for n_bands in [5usize, 1] {
        let psi_global = build_global_psi(&sphere, n_bands, 123);
        let ref_global = apply_v_loc_dense(&sphere, &v_real, &psi_global, n_bands).unwrap();
        let layout = GDistributedLayout::new(&sphere, n_bands, nranks, rank).unwrap();
        let psi = WaveBlockG::synthetic(&sphere, &layout, 123);
        let mut out = WaveBlockG::zeros(&layout);

        for skip_mode in SkipMode::ALL {
            for threading in [ThreadingMode::OverBands, ThreadingMode::InsideFft] {
                let cfg = VariantAConfig {
                    skip_mode,
                    threading,
                    n_threads: 2,
                    batch_size: 2,
                    backend: FftBackendKind::RustFft,
                    mode: WavefunctionMode::Full,
                };
                let mut plan =
                    VariantAPlan::new(sphere.clone(), layout.clone(), &v_real, cfg).unwrap();
                let report = plan.benchmark(&comm, &psi, &mut out, 1, 2).unwrap();
                assert_eq!(report.samples.len(), 2);

                let n_g_global = layout.n_g_global();
                let mut max_err = 0.0_f64;
                for band in 0..n_bands {
                    let col = out.band_slice(band);
                    for (lg, &g_idx) in layout.local_g_indices().iter().enumerate() {
                        let err = (col[lg] - ref_global[band * n_g_global + g_idx]).norm();
                        max_err = max_err.max(err);
                    }
                }
                assert!(
                    max_err < 1e-12,
                    "MPI rank={rank}/{nranks} n_bands={n_bands} skip={skip_mode:?} threading={threading:?}: err {max_err:.3e}"
                );
            }
        }
    }
}
