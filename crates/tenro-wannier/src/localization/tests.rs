use tenferro_cpu::CpuEngine;
use tenferro_linalg::LinalgOps;
use tenferro_tensor::{Complex64, TypedTensor};

use super::{
    LocalizationOptions, LocalizationResult, adjoint, exp_anti_hermitian, localize, matmul, scale,
    transform_overlaps,
};
use crate::shells::{Shell, Shells};
use crate::spread::{gradient, spread};
use crate::{ComplexMatrix, WannierError};

fn complex(re: f64, im: f64) -> Complex64 {
    Complex64::new(re, im)
}

struct Lcg(u64);

impl Lcg {
    fn next_f64(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let unit = ((self.0 >> 11) as f64) / ((1_u64 << 53) as f64);
        2.0 * unit - 1.0
    }
}

fn random_unitary(rng: &mut Lcg, order: usize, engine: &mut CpuEngine) -> ComplexMatrix {
    let data: Vec<Complex64> = (0..order * order)
        .map(|_| complex(rng.next_f64(), rng.next_f64()))
        .collect();
    let tensor = TypedTensor::<Complex64>::from_vec_col_major(vec![order, order], data).unwrap();
    let qr = tensor.qr(engine).unwrap();
    ComplexMatrix::from_col_major(order, order, qr.q.host_data().unwrap().to_vec()).unwrap()
}

fn random_anti_hermitian(rng: &mut Lcg, order: usize) -> ComplexMatrix {
    let mut out = ComplexMatrix::zeros(order, order);
    for column in 0..order {
        *out.get_mut(column, column) = complex(0.0, rng.next_f64());
        for row in column + 1..order {
            let value = complex(rng.next_f64(), rng.next_f64());
            *out.get_mut(row, column) = value;
            *out.get_mut(column, row) = -value.conj();
        }
    }
    out
}

fn cubic_shells(b: f64) -> Shells {
    let weight = 1.0 / (2.0 * b * b);
    Shells::new(vec![Shell {
        vectors: vec![
            [b, 0.0, 0.0],
            [-b, 0.0, 0.0],
            [0.0, b, 0.0],
            [0.0, -b, 0.0],
            [0.0, 0.0, b],
            [0.0, 0.0, -b],
        ],
        weight,
    }])
    .unwrap()
}

const LINK_OFFSETS: [[isize; 3]; 6] = [
    [1, 0, 0],
    [-1, 0, 0],
    [0, 1, 0],
    [0, -1, 0],
    [0, 0, 1],
    [0, 0, -1],
];

fn plain_neighbors(n_k: usize) -> Vec<usize> {
    let mut neighbors = Vec::with_capacity(n_k * 6);
    for k in 0..n_k {
        for link in 0..6 {
            let delta = match link {
                0 | 2 | 4 => 1isize,
                _ => -1isize,
            };
            neighbors.push((k as isize + delta).rem_euclid(n_k as isize) as usize);
        }
    }
    neighbors
}

fn symmetric_problem(
    n_k: usize,
    seed: u64,
) -> (Shells, Vec<ComplexMatrix>, Vec<usize>, [[f64; 3]; 2]) {
    let shells = cubic_shells(0.5);
    let neighbors = plain_neighbors(n_k);
    let taus = [[0.13, 0.21, 0.07], [0.37, -0.18, 0.29]];
    let mut rng = Lcg(seed);
    let mut engine = CpuEngine::serial();
    let bases: Vec<ComplexMatrix> = (0..n_k)
        .map(|_| random_unitary(&mut rng, 2, &mut engine))
        .collect();
    let mut overlaps = Vec::with_capacity(n_k * shells.n_links());
    for k in 0..n_k {
        for (link_index, link) in shells.links().iter().enumerate() {
            let next = neighbors[k * shells.n_links() + link_index];
            let mut diagonal = ComplexMatrix::zeros(2, 2);
            for (band, tau) in taus.iter().enumerate() {
                let dot = link.b[0] * tau[0] + link.b[1] * tau[1] + link.b[2] * tau[2];
                let magnitude = 1.0 - 0.08 * (band as f64 + 1.0);
                *diagonal.get_mut(band, band) =
                    complex(magnitude * (-dot).cos(), magnitude * (-dot).sin());
            }
            let left = adjoint(&bases[k]);
            let right = &bases[next];
            overlaps.push(matmul(&matmul(&left, &diagonal), right));
        }
    }
    (shells, overlaps, neighbors, taus)
}

fn tight_binding_diagonal_overlaps(
    shells: &Shells,
    taus: &[[f64; 3]; 2],
    widths: [f64; 2],
) -> Vec<ComplexMatrix> {
    shells
        .links()
        .iter()
        .map(|link| {
            let mut diagonal = ComplexMatrix::zeros(2, 2);
            let b_sq = link.b[0] * link.b[0] + link.b[1] * link.b[1] + link.b[2] * link.b[2];
            for (band, tau) in taus.iter().enumerate() {
                let dot = link.b[0] * tau[0] + link.b[1] * tau[1] + link.b[2] * tau[2];
                let magnitude = (-0.5 * widths[band] * widths[band] * b_sq).exp();
                *diagonal.get_mut(band, band) =
                    complex(magnitude * (-dot).cos(), magnitude * (-dot).sin());
            }
            diagonal
        })
        .collect()
}

fn gauge_overlaps(
    overlaps: &[ComplexMatrix],
    neighbors: &[usize],
    gauges: &[ComplexMatrix],
    n_k: usize,
    n_links: usize,
) -> Vec<ComplexMatrix> {
    let mut out = Vec::with_capacity(n_k * n_links);
    for k in 0..n_k {
        for link in 0..n_links {
            let index = k * n_links + link;
            let next = neighbors[index];
            let left = adjoint(&gauges[k]);
            let right = &gauges[next];
            out.push(matmul(&matmul(&left, &overlaps[index]), right));
        }
    }
    out
}

fn tight_binding_model() -> (Shells, Vec<ComplexMatrix>, Vec<usize>, [[f64; 3]; 2], f64) {
    const N: usize = 4;
    let b = std::f64::consts::TAU / N as f64;
    let shells = cubic_shells(b);
    let n_k = N * N * N;
    let n_links = shells.n_links();
    let mut neighbors = Vec::with_capacity(n_k * n_links);
    let mut kpoints = Vec::with_capacity(n_k);
    for ix in 0..N {
        for iy in 0..N {
            for iz in 0..N {
                kpoints.push([
                    std::f64::consts::TAU * ix as f64 / N as f64,
                    std::f64::consts::TAU * iy as f64 / N as f64,
                    std::f64::consts::TAU * iz as f64 / N as f64,
                ]);
                for offset in LINK_OFFSETS {
                    let jx = (ix as isize + offset[0]).rem_euclid(N as isize) as usize;
                    let jy = (iy as isize + offset[1]).rem_euclid(N as isize) as usize;
                    let jz = (iz as isize + offset[2]).rem_euclid(N as isize) as usize;
                    neighbors.push((jx * N + jy) * N + jz);
                }
            }
        }
    }

    let taus = [[0.13, 0.21, 0.07], [0.37, -0.18, 0.29]];
    let widths = [0.22_f64, 0.31_f64];
    let link_diagonals = tight_binding_diagonal_overlaps(&shells, &taus, widths);
    let mut engine = CpuEngine::serial();
    let mut eigenvectors = Vec::with_capacity(n_k);
    for k in &kpoints {
        let kx = k[0];
        let ky = k[1];
        let kz = k[2];
        let h00 = -0.5 + 0.6 * kx.cos() + 0.1 * ky.cos();
        let h11 = 0.25 - 0.35 * kx.cos() + 0.2 * kz.cos();
        let off = complex(
            0.3 * (0.6 * kx.cos() + 0.2 * kz.sin()),
            0.25 * kx.sin() + 0.15 * ky.cos(),
        );
        let hamiltonian = ComplexMatrix::from_col_major(
            2,
            2,
            vec![complex(h00, 0.0), off.conj(), off, complex(h11, 0.0)],
        )
        .unwrap();
        let tensor =
            TypedTensor::<Complex64>::from_vec_col_major(vec![2, 2], hamiltonian.data().to_vec())
                .unwrap();
        let eigh = tensor.eigh(&mut engine).unwrap();
        eigenvectors.push(
            ComplexMatrix::from_col_major(2, 2, eigh.vectors.host_data().unwrap().to_vec())
                .unwrap(),
        );
    }

    let mut overlaps = Vec::with_capacity(n_k * n_links);
    for k in 0..n_k {
        for link_index in 0..n_links {
            let next = neighbors[k * n_links + link_index];
            let left = adjoint(&eigenvectors[k]);
            let right = &eigenvectors[next];
            overlaps.push(matmul(&matmul(&left, &link_diagonals[link_index]), right));
        }
    }

    let expected_omega_i = shells
        .links()
        .iter()
        .map(|link| {
            let b_sq = link.b[0] * link.b[0] + link.b[1] * link.b[1] + link.b[2] * link.b[2];
            let sum_sq: f64 = widths
                .iter()
                .map(|width| (-width * width * b_sq).exp())
                .sum();
            link.weight * (2.0 - sum_sq)
        })
        .sum::<f64>();
    (shells, overlaps, neighbors, taus, expected_omega_i)
}

#[test]
fn tight_binding_model_localizes_to_known_centers_and_spreads() {
    let (shells, base, neighbors, taus, expected_omega_i) = tight_binding_model();
    let n_k = 64usize;
    let n_links = shells.n_links();
    let mut centers = [[0.0; 3]; 2];
    let base_spread = spread(&shells, n_k, &base, 0, &mut centers).unwrap();
    assert!((base_spread.omega_i - expected_omega_i).abs() < 1e-11);
    assert!(base_spread.omega_i > 0.1);

    let mut rng = Lcg(0x9e37_79b9_u64);
    let mut engine = CpuEngine::serial();
    let gauge: Vec<ComplexMatrix> = (0..n_k)
        .map(|_| random_unitary(&mut rng, 2, &mut engine))
        .collect();
    let gauged = gauge_overlaps(&base, &neighbors, &gauge, n_k, n_links);
    let gauged_spread = spread(&shells, n_k, &gauged, 0, &mut centers).unwrap();
    assert!((gauged_spread.omega_i - base_spread.omega_i).abs() < 1e-11);
    let initial_gauge_part = gauged_spread.omega_d + gauged_spread.omega_od;
    assert!(initial_gauge_part > 1e-3);

    let options = LocalizationOptions::default();
    let result = localize(&shells, n_k, &gauged, &neighbors, 0, &options).unwrap();
    assert!(result.converged, "solver did not converge: {:?}", result);
    assert!(result.iterations <= options.max_iterations);
    assert!(result.gradient_norm <= options.gradient_tolerance);
    assert!((result.spread.omega_i - base_spread.omega_i).abs() < 1e-10);
    assert!(result.spread.omega_d + result.spread.omega_od < 1e-8);
    assert!(result.spread.total() < gauged_spread.total());

    let mut found = [false; 2];
    for center in &result.centers {
        for (index, tau) in taus.iter().enumerate() {
            let error = (center[0] - tau[0]).abs()
                + (center[1] - tau[1]).abs()
                + (center[2] - tau[2]).abs();
            if error < 1e-5 {
                found[index] = true;
            }
        }
    }
    assert!(
        found.iter().all(|&hit| hit),
        "centers: {:?}",
        result.centers
    );

    let mut check_centers = [[0.0; 3]; 2];
    let recomputed = spread(&shells, n_k, &result.overlaps, 0, &mut check_centers).unwrap();
    assert!((recomputed.total() - result.spread.total()).abs() < 1e-10);
    assert!((recomputed.omega_i - result.spread.omega_i).abs() < 1e-10);
}

#[test]
fn gradient_matches_finite_difference_through_localization_gauge_update() {
    let (shells, overlaps, neighbors, _taus) = symmetric_problem(3, 0x1234_5678_u64);
    let n_k = 3usize;
    let n_links = shells.n_links();
    let mut centers = [[0.0; 3]; 2];
    spread(&shells, n_k, &overlaps, 0, &mut centers).unwrap();
    let mut gradients = vec![ComplexMatrix::zeros(2, 2); n_k];
    gradient(&shells, n_k, &overlaps, 0, &centers, &mut gradients).unwrap();

    let mut rng = Lcg(0xdead_beef_u64);
    let perturbations: Vec<ComplexMatrix> = (0..n_k)
        .map(|_| random_anti_hermitian(&mut rng, 2))
        .collect();
    let mut trace_sum = 0.0_f64;
    for k in 0..n_k {
        for row in 0..2 {
            for column in 0..2 {
                let g = gradients[k].get(row, column);
                let h = perturbations[k].get(column, row);
                trace_sum += g.re * h.re - g.im * h.im;
            }
        }
    }
    let predicted = trace_sum / n_k as f64;

    let step = 1.0e-6;
    let mut totals = [0.0_f64; 2];
    for (index, sign) in [1.0_f64, -1.0_f64].into_iter().enumerate() {
        let exponents: Vec<ComplexMatrix> = perturbations
            .iter()
            .map(|h| exp_anti_hermitian(&scale(h, sign * step)))
            .collect();
        let perturbed = transform_overlaps(&overlaps, &neighbors, &exponents, n_k, n_links);
        let mut local_centers = [[0.0; 3]; 2];
        let value = spread(&shells, n_k, &perturbed, 0, &mut local_centers).unwrap();
        totals[index] = value.total();
    }
    let finite_difference = (totals[0] - totals[1]) / (2.0 * step);
    assert!(
        (finite_difference - predicted).abs() < 1e-5,
        "finite difference {finite_difference} vs predicted {predicted}"
    );
}

#[test]
fn solver_reports_unconverged_result_without_claiming_convergence() {
    let (shells, overlaps, neighbors, _taus) = symmetric_problem(3, 0x0bad_f00d_u64);
    let options = LocalizationOptions {
        max_iterations: 1,
        gradient_tolerance: 0.0,
        ..LocalizationOptions::default()
    };
    let result = localize(&shells, 3, &overlaps, &neighbors, 0, &options).unwrap();
    assert!(!result.converged);
    assert_eq!(result.iterations, 1);
    assert!(result.gradient_norm > 0.0);
}

#[test]
fn localize_rejects_bad_neighbors_and_options() {
    let (shells, overlaps, neighbors, _taus) = symmetric_problem(2, 42);
    let mut bad = neighbors.clone();
    bad[0] = 2;
    match localize(
        &shells,
        2,
        &overlaps,
        &bad,
        0,
        &LocalizationOptions::default(),
    ) {
        Err(WannierError::InvalidInput { .. }) => {}
        other => panic!("expected InvalidInput, got {other:?}"),
    }
    let short = &neighbors[..neighbors.len() - 1];
    match localize(
        &shells,
        2,
        &overlaps,
        short,
        0,
        &LocalizationOptions::default(),
    ) {
        Err(WannierError::DimensionMismatch { .. }) => {}
        other => panic!("expected DimensionMismatch, got {other:?}"),
    }
    let options = LocalizationOptions {
        max_iterations: 0,
        ..LocalizationOptions::default()
    };
    assert!(matches!(
        localize(&shells, 2, &overlaps, &neighbors, 0, &options),
        Err(WannierError::InvalidInput { .. })
    ));
}

#[test]
fn vanishing_diagonal_overlap_returns_typed_error() {
    let shells = cubic_shells(0.5);
    let n_k = 2usize;
    let n_links = shells.n_links();
    let mut neighbors = Vec::with_capacity(n_k * n_links);
    for k in 0..n_k {
        for _ in 0..n_links {
            neighbors.push(1 - k);
        }
    }
    let identity = ComplexMatrix::from_col_major(
        2,
        2,
        vec![
            complex(1.0, 0.0),
            complex(0.0, 0.0),
            complex(0.0, 0.0),
            complex(1.0, 0.0),
        ],
    )
    .unwrap();
    let swap = ComplexMatrix::from_col_major(
        2,
        2,
        vec![
            complex(0.0, 0.0),
            complex(1.0, 0.0),
            complex(1.0, 0.0),
            complex(0.0, 0.0),
        ],
    )
    .unwrap();
    let mut overlaps = vec![identity; n_k * n_links];
    let k = 1usize;
    let link = 2usize;
    overlaps[k * n_links + link] = swap;
    match localize(
        &shells,
        n_k,
        &overlaps,
        &neighbors,
        1,
        &LocalizationOptions::default(),
    ) {
        Err(WannierError::ZeroDiagonalOverlap {
            k: error_k,
            spin,
            link: error_link,
            band,
        }) => {
            assert_eq!(error_k, k);
            assert_eq!(spin, 1);
            assert_eq!(error_link, link);
            assert_eq!(band, 0);
        }
        other => panic!("expected ZeroDiagonalOverlap, got {other:?}"),
    }
}

#[test]
fn localize_converges_for_several_fixed_random_gauges() {
    let (shells, base, neighbors, taus, _expected_omega_i) = tight_binding_model();
    let n_k = 64usize;
    let n_links = shells.n_links();
    let options = LocalizationOptions::default();
    for seed in [4u64, 10, 15] {
        let mut rng = Lcg(0x9e37_79b9_u64 ^ seed);
        let mut engine = CpuEngine::serial();
        let gauge: Vec<ComplexMatrix> = (0..n_k)
            .map(|_| random_unitary(&mut rng, 2, &mut engine))
            .collect();
        let gauged = gauge_overlaps(&base, &neighbors, &gauge, n_k, n_links);
        let result = localize(&shells, n_k, &gauged, &neighbors, 0, &options).unwrap();
        assert!(result.converged, "seed {seed}: {:?}", result);
        assert!(result.gradient_norm <= options.gradient_tolerance);
        assert!(result.spread.omega_d + result.spread.omega_od < 1e-8);
        for tau in &taus {
            let found = result.centers.iter().any(|center| {
                (center[0] - tau[0]).abs() + (center[1] - tau[1]).abs() + (center[2] - tau[2]).abs()
                    < 1e-5
            });
            assert!(found, "seed {seed}: centers {:?}", result.centers);
        }
    }
}

#[test]
fn localize_converges_from_near_minimum_starts() {
    let (shells, _base, neighbors, taus, _expected_omega_i) = tight_binding_model();
    let n_k = 64usize;
    let n_links = shells.n_links();
    let link_diagonals = tight_binding_diagonal_overlaps(&shells, &taus, [0.22_f64, 0.31_f64]);
    let diagonal: Vec<ComplexMatrix> = (0..n_k)
        .flat_map(|_| link_diagonals.iter().cloned())
        .collect();
    let options = LocalizationOptions::default();
    let epsilon = 1.0e-7;
    for seed in [0u64, 4, 7, 10] {
        let mut rng = Lcg(0x1234_5678_u64 ^ seed);
        let gauge: Vec<ComplexMatrix> = (0..n_k)
            .map(|_| {
                let h = random_anti_hermitian(&mut rng, 2);
                exp_anti_hermitian(&scale(&h, epsilon))
            })
            .collect();
        let gauged = gauge_overlaps(&diagonal, &neighbors, &gauge, n_k, n_links);
        let result = localize(&shells, n_k, &gauged, &neighbors, 0, &options).unwrap();
        assert!(result.converged, "seed {seed}: {:?}", result);
        assert!(result.gradient_norm <= options.gradient_tolerance);
        assert!(result.spread.omega_d + result.spread.omega_od < 1e-8);
        for tau in &taus {
            let found = result.centers.iter().any(|center| {
                (center[0] - tau[0]).abs() + (center[1] - tau[1]).abs() + (center[2] - tau[2]).abs()
                    < 1e-5
            });
            assert!(found, "seed {seed}: centers {:?}", result.centers);
        }
    }
}

#[test]
fn localize_converges_for_point_orbitals_with_zero_total_spread() {
    let (shells, _base, neighbors, taus, _expected_omega_i) = tight_binding_model();
    let n_k = 64usize;
    let n_links = shells.n_links();
    let link_diagonals = tight_binding_diagonal_overlaps(&shells, &taus, [0.0, 0.0]);
    let base: Vec<ComplexMatrix> = (0..n_k)
        .flat_map(|_| link_diagonals.iter().cloned())
        .collect();
    let options = LocalizationOptions::default();
    let mut centers = [[0.0; 3]; 2];
    let base_spread = spread(&shells, n_k, &base, 0, &mut centers).unwrap();
    assert!(base_spread.total() < 1e-12, "{:?}", base_spread);
    let epsilon = 1.0e-7;
    for seed in [0u64, 4, 7, 10, 15, 19, 23, 31] {
        let mut rng = Lcg(0x1234_5678_u64 ^ seed);
        let gauge: Vec<ComplexMatrix> = (0..n_k)
            .map(|_| {
                let h = random_anti_hermitian(&mut rng, 2);
                exp_anti_hermitian(&scale(&h, epsilon))
            })
            .collect();
        let gauged = gauge_overlaps(&base, &neighbors, &gauge, n_k, n_links);
        let result = localize(&shells, n_k, &gauged, &neighbors, 0, &options).unwrap();
        assert!(result.converged, "seed {seed}: {:?}", result);
        assert!(result.gradient_norm <= options.gradient_tolerance);
        assert!(
            result.spread.omega_d + result.spread.omega_od < 1e-8,
            "seed {seed}: {:?}",
            result
        );
        for tau in &taus {
            let found = result.centers.iter().any(|center| {
                (center[0] - tau[0]).abs() + (center[1] - tau[1]).abs() + (center[2] - tau[2]).abs()
                    < 1e-5
            });
            assert!(found, "seed {seed}: centers {:?}", result.centers);
        }
    }
}

fn assert_unitaries_reproduce_overlaps(
    overlaps: &[ComplexMatrix],
    neighbors: &[usize],
    n_k: usize,
    n_links: usize,
    result: &LocalizationResult,
) {
    let order = overlaps[0].nrows();
    for unitary in &result.unitaries {
        let product = matmul(&adjoint(unitary), unitary);
        for row in 0..order {
            for column in 0..order {
                let expected = if row == column {
                    complex(1.0, 0.0)
                } else {
                    complex(0.0, 0.0)
                };
                assert!((product.get(row, column) - expected).norm() < 1e-10);
            }
        }
    }
    let reproduced = gauge_overlaps(overlaps, neighbors, &result.unitaries, n_k, n_links);
    for (actual, expected) in result.overlaps.iter().zip(reproduced.iter()) {
        for (left, right) in actual.data().iter().zip(expected.data().iter()) {
            assert!((*left - *right).norm() < 1e-10);
        }
    }
}

#[test]
fn result_unitaries_are_unitary_and_reproduce_overlaps() {
    let (shells, overlaps, neighbors, _taus) = symmetric_problem(3, 0x1234_5678_u64);
    let n_k = 3usize;
    let n_links = shells.n_links();
    let result = localize(
        &shells,
        n_k,
        &overlaps,
        &neighbors,
        0,
        &LocalizationOptions::default(),
    )
    .unwrap();
    assert_unitaries_reproduce_overlaps(&overlaps, &neighbors, n_k, n_links, &result);
}

#[test]
fn huge_initial_step_returns_without_hanging() {
    let (shells, overlaps, neighbors, _taus) = symmetric_problem(2, 0xfeed_beef_u64);
    let options = LocalizationOptions {
        max_iterations: 1,
        gradient_tolerance: 0.0,
        initial_step: 1.0e200,
        max_line_search_steps: 2,
    };
    let result = localize(&shells, 2, &overlaps, &neighbors, 0, &options).unwrap();
    assert!(!result.converged);
}
