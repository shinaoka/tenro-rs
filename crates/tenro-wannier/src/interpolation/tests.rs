use std::io::Cursor;

use tenferro_cpu::CpuEngine;
use tenferro_linalg::LinalgOps;
use tenferro_tensor::{Complex64, TypedTensor};
use tenro_crystal::{Matrix3, UniformMesh};

use super::{CellImages, ImageOptions, WannierHamiltonian};
use crate::files::{read_hr_dat, write_hr_dat};
use crate::{ComplexMatrix, WannierError};

fn complex(re: f64, im: f64) -> Complex64 {
    Complex64::new(re, im)
}

fn cubic_lattice(a: f64) -> Matrix3 {
    [[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]]
}

fn fast_images() -> ImageOptions {
    ImageOptions {
        max_cell: 1,
        ..ImageOptions::default()
    }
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

fn rotated_diagonal(energies: &[f64], u: &ComplexMatrix) -> ComplexMatrix {
    let n_w = u.ncols();
    let mut h = ComplexMatrix::zeros(n_w, n_w);
    for (band, &energy) in energies.iter().enumerate().take(u.nrows()) {
        for row in 0..n_w {
            for col in 0..n_w {
                *h.get_mut(row, col) += u.get(band, row).conj() * energy * u.get(band, col);
            }
        }
    }
    h
}

fn max_matrix_difference(a: &ComplexMatrix, b: &ComplexMatrix) -> f64 {
    a.data()
        .iter()
        .zip(b.data().iter())
        .map(|(left, right)| (*left - *right).norm())
        .fold(0.0_f64, f64::max)
}

fn sample_gauge(
    mesh: &UniformMesh,
    num_bands: usize,
    seed: u64,
) -> (Vec<f64>, Vec<ComplexMatrix>, Vec<ComplexMatrix>) {
    let n_k = mesh.len();
    let mut rng = Lcg(seed);
    let mut engine = CpuEngine::serial();
    let gauge: Vec<ComplexMatrix> = (0..n_k)
        .map(|_| random_unitary(&mut rng, num_bands, &mut engine))
        .collect();
    let mut eigenvalues = Vec::with_capacity(n_k * num_bands);
    let mut expected = Vec::with_capacity(n_k);
    for (k_index, k) in mesh.points().enumerate() {
        let phase = std::f64::consts::TAU
            * (k[0] * 0.31 + k[1] * 0.17 - k[2] * 0.23 + k_index as f64 * 0.013);
        let energies: Vec<f64> = (0..num_bands)
            .map(|band| {
                (band as f64 - 0.5) * 1.7
                    + 0.4 * (phase + band as f64 * 0.7).sin()
                    + 0.2 * (2.0 * phase - band as f64).cos()
            })
            .collect();
        expected.push(rotated_diagonal(&energies, &gauge[k_index]));
        eigenvalues.extend_from_slice(&energies);
    }
    (eigenvalues, gauge, expected)
}

#[test]
fn cell_images_match_wigner_seitz_degeneracies() {
    let lattice = cubic_lattice(2.0);
    let options = ImageOptions::default();
    let images = CellImages::wigner_seitz(lattice, [2, 2, 2], &options).unwrap();
    assert_eq!(images.len(), 27);
    let mut origin_degeneracy = 0;
    for (r, &degeneracy) in images.r_vectors().iter().zip(images.degeneracies()) {
        assert!(r.iter().all(|&value| (-1..=1).contains(&value)));
        let nonzero = r.iter().filter(|&&value| value != 0).count();
        assert_eq!(degeneracy, 1_u32 << nonzero, "r={r:?}");
        if *r == [0, 0, 0] {
            origin_degeneracy = degeneracy;
        }
    }
    assert_eq!(origin_degeneracy, 1);

    let gamma = CellImages::wigner_seitz(lattice, [1, 1, 1], &options).unwrap();
    assert_eq!(gamma.r_vectors(), &[[0, 0, 0]]);
    assert_eq!(gamma.degeneracies(), &[1]);

    let four = CellImages::wigner_seitz(
        lattice,
        [4, 4, 4],
        &ImageOptions {
            max_cell: 1,
            ..ImageOptions::default()
        },
    )
    .unwrap();
    assert_eq!(four.len(), 125);
    for (r, &degeneracy) in four.r_vectors().iter().zip(four.degeneracies()) {
        assert!(r.iter().all(|&value| (-2..=2).contains(&value)));
        let expected: u32 = r
            .iter()
            .map(|&value| if value.abs() == 2 { 2 } else { 1 })
            .product();
        assert_eq!(degeneracy, expected, "r={r:?}");
    }
}

#[test]
fn from_gauge_reproduces_hamiltonian_on_gamma_and_shifted_meshes() {
    let lattice = cubic_lattice(2.0);
    let options = fast_images();
    for shift in [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5], [0.5, 0.0, 0.0]] {
        let mesh = UniformMesh::new([2, 2, 2], shift).unwrap();
        let (eigenvalues, gauge, expected) = sample_gauge(&mesh, 2, 0x1234_5678_u64);
        let hamiltonian =
            WannierHamiltonian::from_gauge(lattice, &mesh, &eigenvalues, &gauge, &options).unwrap();
        let mut out = ComplexMatrix::zeros(2, 2);
        for (k_index, k) in mesh.points().enumerate() {
            hamiltonian.hamiltonian_at(k, &mut out).unwrap();
            let difference = max_matrix_difference(&out, &expected[k_index]);
            assert!(
                difference < 1.0e-11,
                "shift {shift:?}, k={k:?}: difference {difference}"
            );
            let mut bands = [0.0_f64; 2];
            hamiltonian.bands_at(k, &mut bands).unwrap();
            let mut input_bands = [eigenvalues[k_index * 2], eigenvalues[k_index * 2 + 1]];
            input_bands.sort_by(f64::total_cmp);
            for band in 0..2 {
                assert!(
                    (bands[band] - input_bands[band]).abs() < 1.0e-10,
                    "shift {shift:?}, k={k:?}, band {band}: {} vs {}",
                    bands[band],
                    input_bands[band]
                );
            }
        }
    }
}

#[test]
fn hr_dat_round_trip_reproduces_hamiltonian_on_half_shifted_mesh() {
    let lattice = cubic_lattice(2.0);
    // 4x4x4 has interior images and tied boundary images at |R_i| = 2, so the
    // hopping crosses the supercell boundary on a shifted mesh.
    let mesh = UniformMesh::new([4, 4, 4], [0.5, 0.0, 0.0]).unwrap();
    let (eigenvalues, gauge, expected) = sample_gauge(&mesh, 2, 0x9e37_79b9_u64);
    let original =
        WannierHamiltonian::from_gauge(lattice, &mesh, &eigenvalues, &gauge, &fast_images())
            .unwrap();

    let data = original.to_hr_dat("round trip", 1.0).unwrap();
    let mut bytes = Vec::new();
    write_hr_dat(&mut bytes, &data).unwrap();
    let parsed = read_hr_dat(Cursor::new(bytes)).unwrap();
    assert_eq!(parsed, data);
    let rebuilt = WannierHamiltonian::from_hr_dat(&parsed, lattice).unwrap();
    assert_eq!(rebuilt.images(), original.images());

    let mut from_original = ComplexMatrix::zeros(2, 2);
    let mut from_rebuilt = ComplexMatrix::zeros(2, 2);
    for (k_index, k) in mesh.points().enumerate() {
        original.hamiltonian_at(k, &mut from_original).unwrap();
        rebuilt.hamiltonian_at(k, &mut from_rebuilt).unwrap();
        assert!(max_matrix_difference(&from_original, &expected[k_index]) < 1.0e-11);
        assert!(max_matrix_difference(&from_rebuilt, &from_original) < 1.0e-12);
    }
    for k in [[0.13, 0.27, 0.41], [0.31, -0.17, 0.22]] {
        original.hamiltonian_at(k, &mut from_original).unwrap();
        rebuilt.hamiltonian_at(k, &mut from_rebuilt).unwrap();
        assert!(max_matrix_difference(&from_rebuilt, &from_original) < 1.0e-12);
    }
}

#[test]
fn interpolated_hamiltonian_is_hermitian_off_mesh_when_images_tie() {
    let lattice = cubic_lattice(2.0);
    let mesh = UniformMesh::new([2, 2, 2], [0.5, 0.5, 0.5]).unwrap();
    let (eigenvalues, gauge, _) = sample_gauge(&mesh, 2, 0x0bad_f00d_u64);
    let hamiltonian =
        WannierHamiltonian::from_gauge(lattice, &mesh, &eigenvalues, &gauge, &fast_images())
            .unwrap();
    // The 2x2x2 Wigner-Seitz cell has tied boundary images (degeneracies
    // 2, 4 and 8), so this exercises the even splitting.
    assert!(hamiltonian.images().degeneracies().iter().any(|&d| d > 1));
    let mut h = ComplexMatrix::zeros(2, 2);
    for k in [[0.13, 0.27, 0.41], [0.37, 0.11, 0.29], [-0.19, 0.43, 0.07]] {
        hamiltonian.hamiltonian_at(k, &mut h).unwrap();
        for row in 0..2 {
            for col in 0..2 {
                let difference = (h.get(row, col) - h.get(col, row).conj()).norm();
                assert!(difference < 1.0e-12, "k={k:?}, ({row},{col}): {difference}");
            }
        }
    }
}

#[test]
fn shifted_mesh_hopping_image_phase_follows_k0() {
    let lattice = cubic_lattice(2.0);
    let mesh = UniformMesh::new([2, 2, 2], [0.5, 0.0, 0.0]).unwrap();
    let (eigenvalues, gauge, _) = sample_gauge(&mesh, 1, 0xfeed_beef_u64);
    let hamiltonian =
        WannierHamiltonian::from_gauge(lattice, &mesh, &eigenvalues, &gauge, &fast_images())
            .unwrap();
    let find = |r: [i32; 3]| {
        hamiltonian
            .images()
            .r_vectors()
            .iter()
            .position(|&vector| vector == r)
            .unwrap()
    };
    let positive = find([1, 0, 0]);
    let negative = find([-1, 0, 0]);
    // T = (-2, 0, 0), k0 = (0.25, 0, 0): e^{-i k0.T} = -1.
    let mut expected = hamiltonian.hoppings()[positive].clone();
    for value in expected.data_mut() {
        *value *= -1.0;
    }
    assert!(max_matrix_difference(&hamiltonian.hoppings()[negative], &expected) < 1.0e-11);
}

#[test]
fn velocities_match_finite_difference_of_interpolated_bands() {
    let a = 2.0_f64;
    let lattice = cubic_lattice(a);
    let mesh = UniformMesh::new([2, 2, 2], [0.0, 0.0, 0.0]).unwrap();
    let (eigenvalues, gauge, _) = sample_gauge(&mesh, 2, 0x0123_4567_u64);
    let hamiltonian =
        WannierHamiltonian::from_gauge(lattice, &mesh, &eigenvalues, &gauge, &fast_images())
            .unwrap();
    let k = [0.17, 0.23, 0.31];
    let mut energies = [0.0_f64; 2];
    hamiltonian.bands_at(k, &mut energies).unwrap();
    assert!((energies[1] - energies[0]).abs() > 1.0e-3);
    let mut velocities = [[0.0_f64; 3]; 2];
    hamiltonian.velocities_at(k, &mut velocities).unwrap();

    let mut gradient = [
        ComplexMatrix::zeros(2, 2),
        ComplexMatrix::zeros(2, 2),
        ComplexMatrix::zeros(2, 2),
    ];
    hamiltonian
        .hamiltonian_gradient_at(k, &mut gradient)
        .unwrap();

    let step = 1.0e-6;
    let mut plus = ComplexMatrix::zeros(2, 2);
    let mut minus = ComplexMatrix::zeros(2, 2);
    let mut plus_bands = [0.0_f64; 2];
    let mut minus_bands = [0.0_f64; 2];
    for alpha in 0..3 {
        let mut k_plus = k;
        let mut k_minus = k;
        k_plus[alpha] += step;
        k_minus[alpha] -= step;
        hamiltonian.hamiltonian_at(k_plus, &mut plus).unwrap();
        hamiltonian.hamiltonian_at(k_minus, &mut minus).unwrap();
        let scale = a / std::f64::consts::TAU;
        for row in 0..2 {
            for col in 0..2 {
                let derivative = scale * (plus.get(row, col) - minus.get(row, col)) / (2.0 * step);
                assert!(
                    (derivative - gradient[alpha].get(row, col)).norm() < 1.0e-6,
                    "gradient alpha={alpha}, ({row},{col})"
                );
            }
        }
        hamiltonian.bands_at(k_plus, &mut plus_bands).unwrap();
        hamiltonian.bands_at(k_minus, &mut minus_bands).unwrap();
        for band in 0..2 {
            let derivative = scale * (plus_bands[band] - minus_bands[band]) / (2.0 * step);
            assert!(
                (derivative - velocities[band][alpha]).abs() < 1.0e-6,
                "band {band}, alpha {alpha}: {derivative} vs {}",
                velocities[band][alpha]
            );
        }
    }
}

#[test]
fn rectangular_gauge_interpolates_u_dagger_eps_u() {
    let lattice = cubic_lattice(2.0);
    let mesh = UniformMesh::new([2, 2, 2], [0.5, 0.5, 0.0]).unwrap();
    let num_bands = 3;
    let num_wann = 2;
    let n_k = mesh.len();
    let mut rng = Lcg(0x5151_aaaa_u64);
    let gauge: Vec<ComplexMatrix> = (0..n_k)
        .map(|_| {
            let data: Vec<Complex64> = (0..num_bands * num_wann)
                .map(|_| complex(rng.next_f64(), rng.next_f64()))
                .collect();
            ComplexMatrix::from_col_major(num_bands, num_wann, data).unwrap()
        })
        .collect();
    let mut eigenvalues = Vec::with_capacity(n_k * num_bands);
    for k_index in 0..n_k {
        for band in 0..num_bands {
            eigenvalues.push(-1.0 + band as f64 + 0.1 * k_index as f64);
        }
    }
    let hamiltonian =
        WannierHamiltonian::from_gauge(lattice, &mesh, &eigenvalues, &gauge, &fast_images())
            .unwrap();
    let mut out = ComplexMatrix::zeros(num_wann, num_wann);
    for (k_index, k) in mesh.points().enumerate() {
        let energies = &eigenvalues[k_index * num_bands..(k_index + 1) * num_bands];
        let mut expected = ComplexMatrix::zeros(num_wann, num_wann);
        for (band, &energy) in energies.iter().enumerate() {
            for row in 0..num_wann {
                for col in 0..num_wann {
                    *expected.get_mut(row, col) += gauge[k_index].get(band, row).conj()
                        * energy
                        * gauge[k_index].get(band, col);
                }
            }
        }
        hamiltonian.hamiltonian_at(k, &mut out).unwrap();
        assert!(max_matrix_difference(&out, &expected) < 1.0e-11);
    }
}

#[test]
fn interpolation_rejects_bad_shapes_and_non_finite_inputs() {
    let lattice = cubic_lattice(2.0);
    let mesh = UniformMesh::new([2, 2, 2], [0.0, 0.0, 0.0]).unwrap();
    let (eigenvalues, gauge, _) = sample_gauge(&mesh, 2, 7);
    let short = &gauge[..gauge.len() - 1];
    match WannierHamiltonian::from_gauge(lattice, &mesh, &eigenvalues, short, &fast_images()) {
        Err(WannierError::DimensionMismatch { context, .. }) => {
            assert_eq!(context, "gauge matrices");
        }
        other => panic!("expected DimensionMismatch, got {other:?}"),
    }
    let mut bad_eigenvalues = eigenvalues.clone();
    bad_eigenvalues[0] = f64::NAN;
    match WannierHamiltonian::from_gauge(lattice, &mesh, &bad_eigenvalues, &gauge, &fast_images()) {
        Err(WannierError::NonFinite { .. }) => {}
        other => panic!("expected NonFinite, got {other:?}"),
    }
    let hamiltonian =
        WannierHamiltonian::from_gauge(lattice, &mesh, &eigenvalues, &gauge, &fast_images())
            .unwrap();
    let mut wrong = ComplexMatrix::zeros(1, 1);
    assert!(matches!(
        hamiltonian.hamiltonian_at([0.0, 0.0, 0.0], &mut wrong),
        Err(WannierError::DimensionMismatch { .. })
    ));
    let mut energies = [0.0_f64; 1];
    assert!(matches!(
        hamiltonian.bands_at([0.0, 0.0, 0.0], &mut energies),
        Err(WannierError::DimensionMismatch { .. })
    ));
    assert!(matches!(
        CellImages::wigner_seitz(
            lattice,
            [2, 2, 2],
            &ImageOptions {
                max_cell: 0,
                ..ImageOptions::default()
            }
        ),
        Err(WannierError::InvalidInput { .. })
    ));
}
