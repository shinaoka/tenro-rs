use std::collections::BTreeMap;
use std::io::Cursor;

use tenferro_cpu::CpuEngine;
use tenferro_linalg::LinalgOps;
use tenferro_tensor::{Complex64, TypedTensor};
use tenro_crystal::{Matrix3, UniformMesh};

use super::{CellImages, ImageOptions, WannierHamiltonian, check_image_completeness};
use crate::files::{read_hr_dat, write_hr_dat};
use crate::{ComplexMatrix, WannierError};

// Matrix and band tolerances of 1e-11/1e-12 keep a small margin over the
// inverse-DFT and eigensolver round-off, which is ~1e-15 on these meshes.
// Finite-difference velocity checks use a 1e-6 tolerance: the central
// difference error is O(step^2) plus round-off/step at step = 1e-6.

fn complex(re: f64, im: f64) -> Complex64 {
    Complex64::new(re, im)
}

fn cubic_lattice(a: f64) -> Matrix3 {
    [[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]]
}

fn hexagonal_lattice(a: f64, c: f64) -> Matrix3 {
    [
        [a, 0.0, 0.0],
        [-0.5 * a, 0.5 * 3.0_f64.sqrt() * a, 0.0],
        [0.0, 0.0, c],
    ]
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

fn random_isometry(rng: &mut Lcg, nrows: usize, ncols: usize) -> ComplexMatrix {
    assert!(nrows >= ncols);
    let mut columns: Vec<Vec<Complex64>> = Vec::with_capacity(ncols);
    for _ in 0..ncols {
        let mut vector: Vec<Complex64> = (0..nrows)
            .map(|_| complex(rng.next_f64(), rng.next_f64()))
            .collect();
        for column in &columns {
            let mut overlap = complex(0.0, 0.0);
            for row in 0..nrows {
                overlap += column[row].conj() * vector[row];
            }
            for row in 0..nrows {
                vector[row] -= overlap * column[row];
            }
        }
        let norm = vector
            .iter()
            .map(|value| value.re * value.re + value.im * value.im)
            .sum::<f64>()
            .sqrt();
        for value in &mut vector {
            *value /= norm;
        }
        columns.push(vector);
    }
    let mut data = vec![complex(0.0, 0.0); nrows * ncols];
    for (column, values) in columns.iter().enumerate() {
        for row in 0..nrows {
            data[column * nrows + row] = values[row];
        }
    }
    ComplexMatrix::from_col_major(nrows, ncols, data).unwrap()
}

fn hermitian_gauge_and_eigenvalues(h: &ComplexMatrix) -> (Vec<f64>, ComplexMatrix) {
    let n = h.nrows();
    let tensor =
        TypedTensor::<Complex64>::from_vec_col_major(vec![n, n], h.data().to_vec()).unwrap();
    let mut engine = CpuEngine::serial();
    let eigh = tensor.eigh(&mut engine).unwrap();
    let eigenvalues = eigh.values.host_data().unwrap().to_vec();
    let vectors = eigh.vectors.host_data().unwrap();
    // H = V D V^dagger = U^dagger D U with U = V^dagger.
    let mut u = ComplexMatrix::zeros(n, n);
    for band in 0..n {
        for wann in 0..n {
            *u.get_mut(band, wann) = vectors[band * n + wann].conj();
        }
    }
    (eigenvalues, u)
}

/// Wigner-Seitz images from a plain scan of a fixed box of supercell
/// translations, much larger than any image of the cells tested here needs.
/// It shares no code with the adaptive search or its completeness check.
fn reference_images(lattice: Matrix3, dims: [usize; 3]) -> BTreeMap<[i32; 3], u32> {
    const REACH: i32 = 10;
    let tolerance = ImageOptions::default().distance_tolerance;
    let dims = dims.map(|value| value as i32);
    let mut reference = BTreeMap::new();
    for q0 in 0..dims[0] {
        for q1 in 0..dims[1] {
            for q2 in 0..dims[2] {
                let mut candidates = Vec::new();
                for t0 in -REACH..=REACH {
                    for t1 in -REACH..=REACH {
                        for t2 in -REACH..=REACH {
                            let r = [q0 + t0 * dims[0], q1 + t1 * dims[1], q2 + t2 * dims[2]];
                            let norm_sq: f64 = (0..3)
                                .map(|c| {
                                    let x: f64 =
                                        (0..3).map(|row| f64::from(r[row]) * lattice[row][c]).sum();
                                    x * x
                                })
                                .sum();
                            candidates.push((norm_sq.sqrt(), r));
                        }
                    }
                }
                let shortest = candidates
                    .iter()
                    .fold(f64::INFINITY, |least, (distance, _)| least.min(*distance));
                candidates.retain(|(distance, _)| distance - shortest < tolerance);
                let degeneracy = candidates.len() as u32;
                reference.extend(candidates.into_iter().map(|(_, r)| (r, degeneracy)));
            }
        }
    }
    reference
}

fn assert_complete_images(images: &CellImages, lattice: Matrix3, dims: [usize; 3]) {
    let selected: BTreeMap<[i32; 3], u32> = images
        .r_vectors()
        .iter()
        .copied()
        .zip(images.degeneracies().iter().copied())
        .collect();
    assert_eq!(selected.len(), images.len(), "duplicate image");
    assert_eq!(selected, reference_images(lattice, dims), "dims {dims:?}");
}

fn assert_literal_images(
    lattice: Matrix3,
    dims: [usize; 3],
    max_cell: usize,
    expected: &[([i32; 3], u32)],
) {
    let options = ImageOptions {
        max_cell,
        ..ImageOptions::default()
    };
    let images = CellImages::wigner_seitz(lattice, dims, &options).unwrap();
    let selected: Vec<([i32; 3], u32)> = images
        .r_vectors()
        .iter()
        .copied()
        .zip(images.degeneracies().iter().copied())
        .collect();
    assert_eq!(selected, expected);
}

/// Largest supercell translation, in any direction, that takes the mesh
/// representative `0 <= q < dims` to `r`.
fn translation_reach(r: [i32; 3], dims: [usize; 3]) -> usize {
    (0..3)
        .map(|axis| r[axis].div_euclid(dims[axis] as i32).unsigned_abs() as usize)
        .max()
        .unwrap()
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
            // The inverse-DFT and eigensolver round-off is ~1e-15; this keeps
            // a small margin.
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
        .map(|_| random_isometry(&mut rng, num_bands, num_wann))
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

#[test]
fn from_gauge_rejects_non_isometric_gauge() {
    let lattice = cubic_lattice(2.0);
    let mesh = UniformMesh::new([1, 1, 1], [0.0, 0.0, 0.0]).unwrap();
    let eigenvalues = [0.0, 1.0];
    let mut gauge = ComplexMatrix::zeros(2, 2);
    *gauge.get_mut(0, 0) = complex(1.0, 0.0);
    *gauge.get_mut(1, 1) = complex(1.0, 0.0);
    *gauge.get_mut(0, 1) = complex(0.5, 0.0);
    match WannierHamiltonian::from_gauge(lattice, &mesh, &eigenvalues, &[gauge], &fast_images()) {
        Err(WannierError::NonIsometricGauge { k, max_residual }) => {
            assert_eq!(k, 0);
            assert!(max_residual > 1.0e-8);
        }
        other => panic!("expected NonIsometricGauge, got {other:?}"),
    }
}

#[test]
fn anisotropic_and_skewed_cells_use_adaptive_complete_images() {
    let default = ImageOptions::default();
    // fcc primitive lattice.
    let fcc = [[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]];
    // bcc primitive lattice.
    let bcc = [[-0.5, 0.5, 0.5], [0.5, -0.5, 0.5], [0.5, 0.5, -0.5]];
    // a2 = 3.6 a1 + y.
    let skewed = [[1.0, 0.0, 0.0], [3.6, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let hex = hexagonal_lattice(1.0, 1.6);
    let cases: [(Matrix3, [usize; 3], ImageOptions, u64); 4] = [
        (fcc, [1, 1, 8], default.clone(), 0x1111_2222_u64),
        (hex, [1, 12, 1], default.clone(), 0x3333_4444_u64),
        (skewed, [3, 3, 3], default, 0x5555_6666_u64),
        (
            bcc,
            [2, 2, 8],
            ImageOptions {
                max_cell: 2,
                ..ImageOptions::default()
            },
            0x7777_8888_u64,
        ),
    ];
    for (lattice, dims, options, seed) in cases {
        let mesh = UniformMesh::new(dims, [0.0, 0.0, 0.0]).unwrap();
        let images = CellImages::wigner_seitz(lattice, dims, &options).unwrap();
        assert_complete_images(&images, lattice, dims);
        let (eigenvalues, gauge, expected) = sample_gauge(&mesh, 2, seed);
        let hamiltonian =
            WannierHamiltonian::from_gauge(lattice, &mesh, &eigenvalues, &gauge, &options).unwrap();
        let mut out = ComplexMatrix::zeros(2, 2);
        for (k_index, k) in mesh.points().enumerate() {
            hamiltonian.hamiltonian_at(k, &mut out).unwrap();
            let difference = max_matrix_difference(&out, &expected[k_index]);
            assert!(
                difference < 1.0e-11,
                "dims {dims:?}, k={k:?}: difference {difference}"
            );
        }
    }
}

// Literal image sets below were computed by an exhaustive scan of the supercell
// translations |t_i| <= 10 and are unchanged for |t_i| <= 14.

const FCC: Matrix3 = [[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]];

const FCC_1X1X8_IMAGES: [([i32; 3], u32); 21] = [
    ([-2, -1, 4], 6),
    ([-1, -2, 4], 6),
    ([-1, -1, 2], 3),
    ([-1, -1, 3], 1),
    ([-1, -1, 4], 6),
    ([-1, 0, 1], 3),
    ([-1, 0, 2], 3),
    ([0, -1, 1], 3),
    ([0, -1, 2], 3),
    ([0, 0, -1], 3),
    ([0, 0, 0], 1),
    ([0, 0, 1], 3),
    ([0, 1, -2], 3),
    ([0, 1, -1], 3),
    ([1, 0, -2], 3),
    ([1, 0, -1], 3),
    ([1, 1, -4], 6),
    ([1, 1, -3], 1),
    ([1, 1, -2], 3),
    ([1, 2, -4], 6),
    ([2, 1, -4], 6),
];

#[test]
fn fcc_images_grow_beyond_an_initial_box_of_one() {
    let dims = [1, 1, 8];
    // Four of the six ties of the class (0, 0, 4) need |t| = 2.
    for tie in [[-2, -1, 4], [-1, -2, 4], [1, 2, -4], [2, 1, -4]] {
        assert!(translation_reach(tie, dims) > 1);
        assert!(FCC_1X1X8_IMAGES.contains(&(tie, 6)));
    }
    assert_literal_images(FCC, dims, 1, &FCC_1X1X8_IMAGES);
}

#[test]
fn hexagonal_images_grow_beyond_an_initial_box_of_two() {
    let dims = [1, 12, 1];
    let expected = [
        ([-3, -6, 0], 2),
        ([-3, -5, 0], 2),
        ([-2, -5, 0], 2),
        ([-2, -4, 0], 1),
        ([-2, -3, 0], 2),
        ([-1, -3, 0], 2),
        ([-1, -2, 0], 1),
        ([-1, -1, 0], 2),
        ([0, -1, 0], 2),
        ([0, 0, 0], 1),
        ([0, 1, 0], 2),
        ([1, 1, 0], 2),
        ([1, 2, 0], 1),
        ([1, 3, 0], 2),
        ([2, 3, 0], 2),
        ([2, 4, 0], 1),
        ([2, 5, 0], 2),
        ([3, 5, 0], 2),
        ([3, 6, 0], 2),
    ];
    // Images with |a1 component| = 3 need |t| = 3, outside the initial box.
    // (3, 5, 0) is the missing tie of (2, 5, 0), and (-3, -5, 0) of (-2, -5, 0).
    for tie in [[-3, -6, 0], [-3, -5, 0], [3, 5, 0], [3, 6, 0]] {
        assert!(translation_reach(tie, dims) > 2);
        assert!(expected.contains(&(tie, 2)));
    }
    assert_literal_images(hexagonal_lattice(1.0, 1.6), dims, 2, &expected);
}

#[test]
fn skewed_images_grow_although_no_minimizer_is_on_the_box_boundary() {
    // a2 = 3.5 a1 + 0.5 y, so |7 a1 - 2 a2| = |a1|. In the box |t| <= 2 the
    // class (1, 0, 0) has the shortest images (1, 0, 0) and (-1, 0, 0) at
    // t0 = 0 and -1, away from the boundary. The other two ties are at t0 = 3
    // and -4, so only the ellipsoid bound shows that the box is too small.
    let lattice = [[1.0, 0.0, 0.0], [3.5, 0.5, 0.0], [0.0, 0.0, 1.0]];
    let dims = [2, 2, 1];
    let expected = [
        ([-7, 2, 0], 4),
        ([-4, 1, 0], 2),
        ([-3, 1, 0], 2),
        ([-1, 0, 0], 4),
        ([0, 0, 0], 1),
        ([1, 0, 0], 4),
        ([3, -1, 0], 2),
        ([4, -1, 0], 2),
        ([7, -2, 0], 4),
    ];
    assert_eq!(translation_reach([-1, 0, 0], dims), 1);
    assert_eq!(translation_reach([7, -2, 0], dims), 3);
    assert_eq!(translation_reach([-7, 2, 0], dims), 4);
    assert_literal_images(lattice, dims, 2, &expected);
}

#[test]
fn completeness_check_rejects_truncated_image_sets() {
    let check = |images: &[([i32; 3], u32)]| {
        check_image_completeness(
            FCC,
            [1, 1, 8],
            ImageOptions::default().distance_tolerance,
            images,
        )
    };
    let context = |images: &[([i32; 3], u32)]| match check(images) {
        Err(WannierError::IncompleteCellImages { context }) => context,
        other => panic!("expected IncompleteCellImages, got {other:?}"),
    };
    check(&FCC_1X1X8_IMAGES).unwrap();

    // The set of a search truncated at |t| <= 1: the class (0, 0, 4) keeps two
    // of its six ties and a self-consistent degeneracy of 2.
    let truncated: Vec<([i32; 3], u32)> = FCC_1X1X8_IMAGES
        .iter()
        .filter(|(r, _)| translation_reach(*r, [1, 1, 8]) <= 1)
        .map(|&(r, degeneracy)| (r, if degeneracy == 6 { 2 } else { degeneracy }))
        .collect();
    assert_eq!(truncated.len(), 17);
    assert_eq!(
        context(&truncated),
        "a tied image lies outside the searched box"
    );

    // The class of (1, 1, -3) represented only by a longer image.
    let mut longer = FCC_1X1X8_IMAGES.to_vec();
    for (r, _) in &mut longer {
        if *r == [1, 1, -3] {
            *r = [0, 0, 5];
        }
    }
    assert_eq!(
        context(&longer),
        "a shorter image lies outside the searched box"
    );
}

fn model_hopping(r: [i32; 3]) -> ComplexMatrix {
    let r0 = r[0] as f64;
    let r1 = r[1] as f64;
    let r2 = r[2] as f64;
    let scalar = complex(1.0 + 0.2 * (r0 * r0 + r1 * r1 + r2 * r2), 0.7 * r0);
    let base = [
        [complex(0.4, 0.0), complex(0.25, -0.15)],
        [complex(0.25, 0.15), complex(-0.3, 0.0)],
    ];
    let mut matrix = ComplexMatrix::zeros(2, 2);
    for (row, values) in base.iter().enumerate() {
        for (col, value) in values.iter().enumerate() {
            *matrix.get_mut(row, col) = *value * scalar;
        }
    }
    matrix
}

fn model_bloch(images: &CellImages, k: [f64; 3]) -> ComplexMatrix {
    let mut h = ComplexMatrix::zeros(2, 2);
    for (index, r) in images.r_vectors().iter().enumerate() {
        let inv_degeneracy = 1.0 / images.degeneracies()[index] as f64;
        let angle =
            std::f64::consts::TAU * (k[0] * r[0] as f64 + k[1] * r[1] as f64 + k[2] * r[2] as f64);
        let (sin, cos) = angle.sin_cos();
        let phase = complex(cos * inv_degeneracy, sin * inv_degeneracy);
        let hopping = model_hopping(*r);
        for (target, value) in h.data_mut().iter_mut().zip(hopping.data()) {
            *target += *value * phase;
        }
    }
    h
}

#[test]
fn tight_binding_hoppings_keep_fourier_sign_and_undivided_ties() {
    let lattice = cubic_lattice(2.0);
    let dims = [3, 2, 2];
    let options = ImageOptions::default();
    let images = CellImages::wigner_seitz(lattice, dims, &options).unwrap();
    assert_complete_images(&images, lattice, dims);
    let mesh = UniformMesh::new(dims, [0.0, 0.0, 0.0]).unwrap();
    let mut eigenvalues = Vec::new();
    let mut gauge = Vec::new();
    for k in mesh.points() {
        let h = model_bloch(&images, k);
        let (values, u) = hermitian_gauge_and_eigenvalues(&h);
        eigenvalues.extend(values);
        gauge.push(u);
    }
    let hamiltonian =
        WannierHamiltonian::from_gauge(lattice, &mesh, &eigenvalues, &gauge, &options).unwrap();
    let find = |r: [i32; 3]| {
        images
            .r_vectors()
            .iter()
            .position(|&vector| vector == r)
            .unwrap()
    };
    for (index, r) in images.r_vectors().iter().enumerate() {
        let expected = model_hopping(*r);
        let difference = max_matrix_difference(&hamiltonian.hoppings()[index], &expected);
        assert!(
            difference < 1.0e-11,
            "R={r:?}: hopping difference {difference}"
        );
    }
    let positive = find([1, 0, 0]);
    let negative = find([-1, 0, 0]);
    let tied_positive = find([0, 1, 0]);
    let tied_negative = find([0, -1, 0]);
    assert!(
        max_matrix_difference(
            &hamiltonian.hoppings()[positive],
            &hamiltonian.hoppings()[negative]
        ) > 1.0e-3
    );
    assert_eq!(images.degeneracies()[tied_positive], 2);
    assert!(
        max_matrix_difference(
            &hamiltonian.hoppings()[tied_positive],
            &model_hopping([0, 1, 0])
        ) < 1.0e-11
    );
    assert!(
        max_matrix_difference(
            &hamiltonian.hoppings()[tied_positive],
            &hamiltonian.hoppings()[tied_negative]
        ) < 1.0e-12
    );

    let k = [0.17, 0.23, 0.31];
    let mut out = ComplexMatrix::zeros(2, 2);
    hamiltonian.hamiltonian_at(k, &mut out).unwrap();
    let expected_bloch = model_bloch(&images, k);
    assert!(max_matrix_difference(&out, &expected_bloch) < 1.0e-11);

    let data = hamiltonian.to_hr_dat("tight binding", 1.0).unwrap();
    let hr_index = |r: [i32; 3]| {
        data.r_vectors
            .iter()
            .position(|&vector| vector == r)
            .unwrap()
    };
    let positive_value = model_hopping([1, 0, 0]).get(0, 1);
    let negative_value = model_hopping([-1, 0, 0]).get(0, 1);
    let tied_value = model_hopping([0, 1, 0]).get(0, 1);
    assert!((data.hoppings[hr_index([1, 0, 0])].get(0, 1) - positive_value).norm() < 1.0e-11);
    assert!((data.hoppings[hr_index([-1, 0, 0])].get(0, 1) - negative_value).norm() < 1.0e-11);
    assert!((positive_value - negative_value).norm() > 1.0e-3);
    assert_eq!(data.degeneracies[hr_index([0, 1, 0])], 2);
    assert!((data.hoppings[hr_index([0, 1, 0])].get(0, 1) - tied_value).norm() < 1.0e-11);
    assert!((tied_value * 0.5 - tied_value).norm() > 1.0e-3);

    let mut bytes = Vec::new();
    write_hr_dat(&mut bytes, &data).unwrap();
    let text = String::from_utf8(bytes).unwrap();
    let line = text
        .lines()
        .find(|line| {
            let fields: Vec<&str> = line.split_whitespace().collect();
            fields.len() == 7
                && fields[0] == "0"
                && fields[1] == "1"
                && fields[2] == "0"
                && fields[3] == "1"
                && fields[4] == "2"
        })
        .unwrap();
    let fields: Vec<&str> = line.split_whitespace().collect();
    let parsed = complex(
        fields[5].parse::<f64>().unwrap(),
        fields[6].parse::<f64>().unwrap(),
    );
    assert!((parsed - tied_value).norm() < 1.0e-11);
}

#[test]
fn hexagonal_images_have_literal_vectors_and_degeneracies() {
    let lattice = hexagonal_lattice(2.0, 5.0);
    let dims = [3, 3, 1];
    let images = CellImages::wigner_seitz(lattice, dims, &ImageOptions::default()).unwrap();
    let expected_vectors = [
        [-2, -1, 0],
        [-1, -2, 0],
        [-1, -1, 0],
        [-1, 0, 0],
        [-1, 1, 0],
        [0, -1, 0],
        [0, 0, 0],
        [0, 1, 0],
        [1, -1, 0],
        [1, 0, 0],
        [1, 1, 0],
        [1, 2, 0],
        [2, 1, 0],
    ];
    let expected_degeneracies = [3, 3, 1, 1, 3, 1, 1, 1, 3, 1, 1, 3, 3];
    assert_eq!(images.r_vectors(), &expected_vectors);
    assert_eq!(images.degeneracies(), &expected_degeneracies);
    assert_complete_images(&images, lattice, dims);
}

#[test]
fn velocities_match_cartesian_finite_difference_on_hexagonal_lattice() {
    let lattice = hexagonal_lattice(2.0, 3.0);
    let mesh = UniformMesh::new([2, 2, 2], [0.0, 0.0, 0.0]).unwrap();
    let (eigenvalues, gauge, _) = sample_gauge(&mesh, 2, 0x0123_4567_u64);
    let hamiltonian = WannierHamiltonian::from_gauge(
        lattice,
        &mesh,
        &eigenvalues,
        &gauge,
        &ImageOptions::default(),
    )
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
        // k_cart = k_frac * B with B = 2 pi A^{-T}, so a Cartesian step
        // along alpha changes k_frac by step/(2 pi) times column alpha of A.
        let mut k_plus = k;
        let mut k_minus = k;
        for row in 0..3 {
            let delta = step / std::f64::consts::TAU * lattice[row][alpha];
            k_plus[row] += delta;
            k_minus[row] -= delta;
        }
        hamiltonian.hamiltonian_at(k_plus, &mut plus).unwrap();
        hamiltonian.hamiltonian_at(k_minus, &mut minus).unwrap();
        for row in 0..2 {
            for col in 0..2 {
                let derivative = (plus.get(row, col) - minus.get(row, col)) / (2.0 * step);
                assert!(
                    (derivative - gradient[alpha].get(row, col)).norm() < 1.0e-6,
                    "gradient alpha={alpha}, ({row},{col})"
                );
            }
        }
        hamiltonian.bands_at(k_plus, &mut plus_bands).unwrap();
        hamiltonian.bands_at(k_minus, &mut minus_bands).unwrap();
        for band in 0..2 {
            let derivative = (plus_bands[band] - minus_bands[band]) / (2.0 * step);
            assert!(
                (derivative - velocities[band][alpha]).abs() < 1.0e-6,
                "band {band}, alpha {alpha}: {derivative} vs {}",
                velocities[band][alpha]
            );
        }
    }
}
