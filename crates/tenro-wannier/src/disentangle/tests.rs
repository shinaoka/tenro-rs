use tenferro_cpu::CpuEngine;
use tenferro_linalg::LinalgOps;
use tenferro_tensor::{Complex64, TypedTensor};

use super::{
    BandSelection, DEFAULT_DEGENERACY_TOLERANCE, DisentanglementOptions, DisentanglementResult,
    band_selection_from_windows, disentangle, initial_subspace, projectability,
    refine_selection_with_projectability, validate_band_selection,
};
use crate::localization::{LocalizationOptions, localize};
use crate::shells::{Shell, Shells};
use crate::spread::{gradient, spread};
use crate::{ComplexMatrix, WannierError};

fn complex(re: f64, im: f64) -> Complex64 {
    Complex64::new(re, im)
}

fn matmul(a: &ComplexMatrix, b: &ComplexMatrix) -> ComplexMatrix {
    assert_eq!(a.ncols(), b.nrows());
    let mut out = ComplexMatrix::zeros(a.nrows(), b.ncols());
    for column in 0..b.ncols() {
        for inner in 0..a.ncols() {
            let b_value = b.get(inner, column);
            for row in 0..a.nrows() {
                *out.get_mut(row, column) += a.get(row, inner) * b_value;
            }
        }
    }
    out
}

fn adjoint(a: &ComplexMatrix) -> ComplexMatrix {
    let mut out = ComplexMatrix::zeros(a.ncols(), a.nrows());
    for row in 0..a.nrows() {
        for column in 0..a.ncols() {
            *out.get_mut(column, row) = a.get(row, column).conj();
        }
    }
    out
}

fn identity(order: usize) -> ComplexMatrix {
    let mut out = ComplexMatrix::zeros(order, order);
    for index in 0..order {
        *out.get_mut(index, index) = complex(1.0, 0.0);
    }
    out
}

fn scale(a: &ComplexMatrix, factor: f64) -> ComplexMatrix {
    let mut out = a.clone();
    for value in out.data_mut() {
        *value *= factor;
    }
    out
}

fn add(a: &ComplexMatrix, b: &ComplexMatrix, factor: f64) -> ComplexMatrix {
    let mut out = a.clone();
    for (target, value) in out.data_mut().iter_mut().zip(b.data()) {
        *target += *value * factor;
    }
    out
}

fn exp_anti_hermitian(h: &ComplexMatrix) -> ComplexMatrix {
    let order = h.nrows();
    let mut norm_sq = 0.0;
    for value in h.data() {
        norm_sq += value.re * value.re + value.im * value.im;
    }
    let mut scale_count = 0usize;
    let mut scaled = h.clone();
    while norm_sq.sqrt() > 0.25 {
        scaled = scale(&scaled, 0.5);
        norm_sq /= 4.0;
        scale_count += 1;
    }
    let mut result = identity(order);
    let mut term = identity(order);
    for degree in 1..=16 {
        term = scale(&matmul(&term, &scaled), 1.0 / degree as f64);
        result = add(&result, &term, 1.0);
    }
    for _ in 0..scale_count {
        result = matmul(&result, &result);
    }
    result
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

fn selection(n_k: usize, n_band: usize, frozen: &[bool], excluded: &[bool]) -> BandSelection {
    let frozen = frozen
        .iter()
        .cycle()
        .take(n_k * n_band)
        .copied()
        .collect::<Vec<_>>();
    let excluded = excluded
        .iter()
        .cycle()
        .take(n_k * n_band)
        .copied()
        .collect::<Vec<_>>();
    BandSelection::new(n_k, n_band, frozen, excluded).unwrap()
}

fn diagonal_link(link: &[f64; 3], taus: &[[f64; 3]], magnitudes: &[f64]) -> ComplexMatrix {
    let order = taus.len();
    let mut matrix = ComplexMatrix::zeros(order, order);
    for band in 0..order {
        let tau = taus[band];
        let dot = link[0] * tau[0] + link[1] * tau[1] + link[2] * tau[2];
        *matrix.get_mut(band, band) = complex(
            magnitudes[band] * (-dot).cos(),
            magnitudes[band] * (-dot).sin(),
        );
    }
    matrix
}

struct Model {
    shells: Shells,
    overlaps: Vec<ComplexMatrix>,
    neighbors: Vec<usize>,
    n_k: usize,
    n_band: usize,
    n_wann: usize,
    taus: Vec<[f64; 3]>,
    gauges: Vec<ComplexMatrix>,
    expected_omega_i: f64,
}

fn tight_binding_entangled(seed: u64, gauged: bool) -> Model {
    const N_K: usize = 4;
    const N_BAND: usize = 3;
    const N_WANN: usize = 2;
    let b = std::f64::consts::TAU / N_K as f64;
    let shells = cubic_shells(b);
    let neighbors = plain_neighbors(N_K);
    let n_links = shells.n_links();
    let taus = vec![[0.13, 0.21, 0.07], [0.37, -0.18, 0.29], [0.05, 0.33, -0.12]];
    let widths = [0.22_f64, 0.31_f64, 0.45_f64];
    let mut rng = Lcg(seed);
    let mut engine = CpuEngine::serial();
    let gauges: Vec<ComplexMatrix> = (0..N_K)
        .map(|_| {
            if gauged {
                random_unitary(&mut rng, N_BAND, &mut engine)
            } else {
                identity(N_BAND)
            }
        })
        .collect();
    let link_matrices: Vec<ComplexMatrix> = shells
        .links()
        .iter()
        .map(|link| {
            let b_sq = link.b[0] * link.b[0] + link.b[1] * link.b[1] + link.b[2] * link.b[2];
            let magnitudes: Vec<f64> = widths
                .iter()
                .map(|width| (-0.5 * width * width * b_sq).exp())
                .collect();
            diagonal_link(&link.b, &taus, &magnitudes)
        })
        .collect();
    let mut overlaps = Vec::with_capacity(N_K * n_links);
    for k in 0..N_K {
        for (link_index, _) in shells.links().iter().enumerate() {
            let next = neighbors[k * n_links + link_index];
            let left = adjoint(&gauges[k]);
            let right = &gauges[next];
            overlaps.push(matmul(&matmul(&left, &link_matrices[link_index]), right));
        }
    }
    let expected_omega_i = shells
        .links()
        .iter()
        .map(|link| {
            let b_sq = link.b[0] * link.b[0] + link.b[1] * link.b[1] + link.b[2] * link.b[2];
            let sum_sq: f64 = widths[..N_WANN]
                .iter()
                .map(|width| (-width * width * b_sq).exp())
                .sum();
            link.weight * (N_WANN as f64 - sum_sq)
        })
        .sum::<f64>();
    Model {
        shells,
        overlaps,
        neighbors,
        n_k: N_K,
        n_band: N_BAND,
        n_wann: N_WANN,
        taus,
        gauges,
        expected_omega_i,
    }
}

fn projections_from_gauges(model: &Model, selected: &[usize]) -> Vec<ComplexMatrix> {
    let mut projections = Vec::with_capacity(model.n_k);
    for gauge in &model.gauges {
        let mut columns = ComplexMatrix::zeros(model.n_band, model.n_wann);
        for (column, &band) in selected.iter().enumerate() {
            *columns.get_mut(band, column) = complex(1.0, 0.0);
        }
        projections.push(matmul(&adjoint(gauge), &columns));
    }
    projections
}

fn projections_from_physical_columns(model: &Model, columns: &ComplexMatrix) -> Vec<ComplexMatrix> {
    model
        .gauges
        .iter()
        .map(|gauge| matmul(&adjoint(gauge), columns))
        .collect()
}

fn random_gauges(seed: u64, n_k: usize, order: usize) -> Vec<ComplexMatrix> {
    let mut rng = Lcg(seed);
    let mut engine = CpuEngine::serial();
    (0..n_k)
        .map(|_| random_unitary(&mut rng, order, &mut engine))
        .collect()
}

fn mesh3d_neighbors(n_side: usize, steps: &[isize]) -> Vec<usize> {
    let n = n_side as isize;
    let neighbor = |x: isize, y: isize, z: isize| -> usize {
        let x = x.rem_euclid(n) as usize;
        let y = y.rem_euclid(n) as usize;
        let z = z.rem_euclid(n) as usize;
        (z * n_side + y) * n_side + x
    };
    let mut out = Vec::with_capacity(n_side * n_side * n_side * 6 * steps.len());
    for k in 0..n_side * n_side * n_side {
        let kx = (k % n_side) as isize;
        let ky = ((k / n_side) % n_side) as isize;
        let kz = (k / (n_side * n_side)) as isize;
        for &step in steps {
            out.push(neighbor(kx + step, ky, kz));
            out.push(neighbor(kx - step, ky, kz));
            out.push(neighbor(kx, ky + step, kz));
            out.push(neighbor(kx, ky - step, kz));
            out.push(neighbor(kx, ky, kz + step));
            out.push(neighbor(kx, ky, kz - step));
        }
    }
    out
}

fn cubic_shells_with_steps(b: f64, steps: &[(isize, f64)]) -> Shells {
    let shells = steps
        .iter()
        .map(|&(step, weight)| {
            let d = step as f64 * b;
            Shell {
                vectors: vec![
                    [d, 0.0, 0.0],
                    [-d, 0.0, 0.0],
                    [0.0, d, 0.0],
                    [0.0, -d, 0.0],
                    [0.0, 0.0, d],
                    [0.0, 0.0, -d],
                ],
                weight,
            }
        })
        .collect();
    Shells::new(shells).unwrap()
}

fn gaussian_link_matrices(
    shells: &Shells,
    taus: &[[f64; 3]],
    widths: &[f64],
) -> Vec<ComplexMatrix> {
    let mut matrices = Vec::with_capacity(shells.n_links());
    for shell in shells.shells() {
        for b in &shell.vectors {
            let b_sq = b[0] * b[0] + b[1] * b[1] + b[2] * b[2];
            let magnitudes: Vec<f64> = widths
                .iter()
                .map(|width| (-0.5 * width * width * b_sq).exp())
                .collect();
            matrices.push(diagonal_link(b, taus, &magnitudes));
        }
    }
    matrices
}

fn model_from_parts(
    shells: Shells,
    neighbors: Vec<usize>,
    n_band: usize,
    n_wann: usize,
    taus: Vec<[f64; 3]>,
    link_matrices: &[ComplexMatrix],
    gauges: Vec<ComplexMatrix>,
) -> Model {
    let n_k = gauges.len();
    let n_links = shells.n_links();
    assert_eq!(neighbors.len(), n_k * n_links);
    assert_eq!(link_matrices.len(), n_links);
    let mut overlaps = Vec::with_capacity(n_k * n_links);
    for k in 0..n_k {
        for link_index in 0..n_links {
            let next = neighbors[k * n_links + link_index];
            overlaps.push(matmul(
                &matmul(&adjoint(&gauges[k]), &link_matrices[link_index]),
                &gauges[next],
            ));
        }
    }
    Model {
        shells,
        overlaps,
        neighbors,
        n_k,
        n_band,
        n_wann,
        taus,
        gauges,
        expected_omega_i: 0.0,
    }
}

fn assert_unitaries_and_overlaps(model: &Model, result: &DisentanglementResult) {
    assert_eq!(result.unitaries.len(), model.n_k);
    for (k, unitary) in result.unitaries.iter().enumerate() {
        assert_eq!(unitary.nrows(), model.n_band);
        assert_eq!(unitary.ncols(), model.n_wann);
        let gram = matmul(&adjoint(unitary), unitary);
        for row in 0..model.n_wann {
            for column in 0..model.n_wann {
                let expected = if row == column {
                    complex(1.0, 0.0)
                } else {
                    complex(0.0, 0.0)
                };
                let error = (gram.get(row, column) - expected).norm();
                assert!(
                    error < 1.0e-14,
                    "U^dagger U at k={k}, ({row},{column}) is off by {error:.3e}"
                );
            }
        }
    }
    let n_links = model.shells.n_links();
    assert_eq!(result.overlaps.len(), model.n_k * n_links);
    for k in 0..model.n_k {
        for link in 0..n_links {
            let index = k * n_links + link;
            let next = model.neighbors[index];
            let expected = matmul(
                &matmul(&adjoint(&result.unitaries[k]), &model.overlaps[index]),
                &result.unitaries[next],
            );
            let actual = &result.overlaps[index];
            for (left, right) in expected.data().iter().zip(actual.data().iter()) {
                let error = (*left - *right).norm();
                assert!(
                    error < 1.0e-14,
                    "U(k)^dagger M U(k+b) differs from result.overlaps at k={k}, link={link}: {error:.3e}"
                );
            }
        }
    }
}

fn assert_centres(centers: &[[f64; 3]], expected: &[[f64; 3]], tolerance: f64) {
    assert_eq!(centers.len(), expected.len(), "{centers:?}");
    for tau in expected {
        let found = centers.iter().any(|center| {
            (center[0] - tau[0]).abs() + (center[1] - tau[1]).abs() + (center[2] - tau[2]).abs()
                < tolerance
        });
        assert!(found, "centers {centers:?} missing {tau:?}");
    }
}

#[test]
fn impossible_band_sets_return_typed_errors_with_k_spin_band() {
    let n_k = 2;
    let n_band = 3;
    let n_wann = 2;

    let conflict = selection(n_k, n_band, &[false, true, false], &[false, true, false]);
    match validate_band_selection(&conflict, n_wann, 2) {
        Err(WannierError::BandFrozenAndExcluded { k, spin, band }) => {
            assert_eq!((k, spin, band), (0, 2, 1));
        }
        other => panic!("expected BandFrozenAndExcluded, got {other:?}"),
    }

    let too_many = selection(n_k, n_band, &[true, true, true], &[false, false, false]);
    match validate_band_selection(&too_many, n_wann, 1) {
        Err(WannierError::TooManyFrozenBands {
            k,
            spin,
            band,
            frozen,
            n_wann: reported,
        }) => {
            assert_eq!((k, spin, band, frozen, reported), (0, 1, 2, 3, 2));
        }
        other => panic!("expected TooManyFrozenBands, got {other:?}"),
    }

    let too_few = selection(n_k, n_band, &[false, false, false], &[true, true, false]);
    match validate_band_selection(&too_few, n_wann, 3) {
        Err(WannierError::TooFewAllowedBands {
            k,
            spin,
            band,
            allowed,
            n_wann: reported,
        }) => {
            assert_eq!((k, spin, band, allowed, reported), (0, 3, 0, 1, 2));
        }
        other => panic!("expected TooFewAllowedBands, got {other:?}"),
    }
}

#[test]
fn windows_combine_and_report_conflicting_frozen_excluded_band() {
    // Outer window [0, 2), inner window [1, 3): band 1 is frozen and
    // excluded (energy 2.5 lies in the inner window but outside the outer).
    let eigenvalues = [0.5, 2.5, 1.5];
    let selection =
        band_selection_from_windows(&eigenvalues, 1, 3, [0.0, 2.0], Some([1.0, 3.0])).unwrap();
    assert!(!selection.is_frozen(0, 0));
    assert!(selection.is_frozen(0, 1) && selection.is_excluded(0, 1));
    assert!(selection.is_frozen(0, 2) && !selection.is_excluded(0, 2));
    match validate_band_selection(&selection, 1, 2) {
        Err(WannierError::BandFrozenAndExcluded { k, spin, band }) => {
            assert_eq!((k, spin, band), (0, 2, 1));
        }
        other => panic!("expected BandFrozenAndExcluded, got {other:?}"),
    }

    // Alone each window gives a valid selection: outer [0, 2) leaves band 1
    // out, inner [1, 3) freezes bands 1 and 2 inside the outer window.
    let outer_only = band_selection_from_windows(&[0.5, 1.5, 2.5], 1, 3, [0.0, 2.0], None).unwrap();
    validate_band_selection(&outer_only, 2, 0).unwrap();
    let inner_only =
        band_selection_from_windows(&[0.5, 1.5, 2.5], 1, 3, [0.0, 3.0], Some([1.0, 3.0])).unwrap();
    validate_band_selection(&inner_only, 2, 0).unwrap();

    // An inner window extending outside the outer window is an error even
    // when no band falls in the protruding part.
    match band_selection_from_windows(&[0.5, 1.5], 1, 2, [0.0, 2.0], Some([0.5, 3.0])) {
        Err(WannierError::InvalidInput { .. }) => {}
        other => panic!("expected InvalidInput for inner outside outer, got {other:?}"),
    }

    // A narrow inner window is ignored, as section 1.5 of the book says.
    let narrow =
        band_selection_from_windows(&[0.5, 1.5], 1, 2, [0.0, 2.0], Some([1.0, 1.0 + 1e-8]))
            .unwrap();
    assert!(narrow.frozen.iter().all(|value| !*value));
}

#[test]
fn projectability_removes_duplicate_trials_and_diagonalizes_degenerate_doublet() {
    let a = ComplexMatrix::from_col_major(
        2,
        1,
        vec![
            complex(std::f64::consts::FRAC_1_SQRT_2, 0.0),
            complex(0.0, 0.0),
        ],
    )
    .unwrap();
    let o = ComplexMatrix::from_col_major(1, 1, vec![complex(1.0, 0.0)]).unwrap();
    let single = projectability(
        std::slice::from_ref(&a),
        std::slice::from_ref(&o),
        &[0.0, 1.0],
        DEFAULT_DEGENERACY_TOLERANCE,
    )
    .unwrap();
    assert!((single.values[0] - 0.5).abs() < 1e-12);
    assert!(single.values[1].abs() < 1e-12);

    let duplicated = ComplexMatrix::from_col_major(
        2,
        2,
        vec![a.get(0, 0), a.get(1, 0), a.get(0, 0), a.get(1, 0)],
    )
    .unwrap();
    let o_duplicated = ComplexMatrix::from_col_major(
        2,
        2,
        vec![
            complex(1.0, 0.0),
            complex(1.0, 0.0),
            complex(1.0, 0.0),
            complex(1.0, 0.0),
        ],
    )
    .unwrap();
    let duplicate = projectability(
        &[duplicated],
        &[o_duplicated],
        &[0.0, 1.0],
        DEFAULT_DEGENERACY_TOLERANCE,
    )
    .unwrap();
    for (left, right) in single.values.iter().zip(duplicate.values.iter()) {
        assert!((left - right).abs() < 1e-12);
    }

    // A degenerate doublet: the diagonal of A O^+ A^dagger depends on the
    // arbitrary band basis, but diagonalizing inside the doublet gives the
    // same eigenvalues [0, 1] after any rotation of the doublet.
    let eigenvalues = [0.0, 0.0];
    let mut rng = Lcg(0x51a7_3e11_u64);
    let mut engine = CpuEngine::serial();
    let rotation = random_unitary(&mut rng, 2, &mut engine);
    let raw =
        ComplexMatrix::from_col_major(2, 1, vec![complex(0.6, 0.0), complex(0.8, 0.0)]).unwrap();
    let rotated = matmul(&adjoint(&rotation), &raw);
    let base = projectability(
        std::slice::from_ref(&raw),
        std::slice::from_ref(&o),
        &eigenvalues,
        DEFAULT_DEGENERACY_TOLERANCE,
    )
    .unwrap();
    let turned = projectability(
        std::slice::from_ref(&rotated),
        &[o],
        &eigenvalues,
        DEFAULT_DEGENERACY_TOLERANCE,
    )
    .unwrap();
    let mut base_values = base.values.clone();
    let mut turned_values = turned.values.clone();
    base_values.sort_by(f64::total_cmp);
    turned_values.sort_by(f64::total_cmp);
    for (left, right) in base_values.iter().zip(turned_values.iter()) {
        assert!(
            (left - right).abs() < 1e-12,
            "{base_values:?} vs {turned_values:?}"
        );
    }
    assert!((base_values[0]).abs() < 1e-12);
    assert!((base_values[1] - 1.0).abs() < 1e-12);
    // Applying the returned rotation makes the projectability matrix diagonal
    // with the same eigenvalues, so the rotated doublet selects the same
    // physical subspace.
    for (input, projection) in [(&raw, &base), (&rotated, &turned)] {
        let applied = matmul(&adjoint(&projection.rotations[0]), input);
        let diagonal = projectability(
            &[applied],
            &[ComplexMatrix::from_col_major(1, 1, vec![complex(1.0, 0.0)]).unwrap()],
            &eigenvalues,
            0.0,
        )
        .unwrap();
        let mut values = diagonal.values.clone();
        values.sort_by(f64::total_cmp);
        assert!(values[0].abs() < 1e-12, "{values:?}");
        assert!((values[1] - 1.0).abs() < 1e-12, "{values:?}");
    }
}

#[test]
fn projectability_thresholds_refine_a_selection() {
    let base = selection(1, 3, &[false, false, false], &[false, false, true]);
    let refined =
        refine_selection_with_projectability(&base, &[0.9, 0.2, 0.99], Some(0.3), Some(0.8))
            .unwrap();
    assert!(refined.is_frozen(0, 0));
    assert!(!refined.is_free(0, 1) && refined.is_excluded(0, 1));
    // Band 2 was excluded by the energy window and stays excluded.
    assert!(refined.is_excluded(0, 2) && !refined.is_frozen(0, 2));
}

#[test]
fn frozen_state_stays_in_and_excluded_state_stays_out_when_spread_prefers_otherwise() {
    let n_k = 4;
    let n_band = 4;
    let n_wann = 2;
    let b = std::f64::consts::TAU / n_k as f64;
    let shells = cubic_shells(b);
    let neighbors = plain_neighbors(n_k);
    let n_links = shells.n_links();
    let taus = vec![
        [0.0, 0.0, 0.0],
        [0.1, 0.2, 0.0],
        [0.2, 0.1, 0.1],
        [0.3, 0.0, 0.2],
    ];
    // Frozen band 0 has the worst overlap, excluded band 3 the best.
    let magnitudes = [0.1_f64, 0.5, 0.6, 0.99];
    let link_matrices: Vec<ComplexMatrix> = shells
        .links()
        .iter()
        .map(|link| diagonal_link(&link.b, &taus, &magnitudes))
        .collect();
    let mut overlaps = Vec::with_capacity(n_k * n_links);
    for _k in 0..n_k {
        for matrix in &link_matrices {
            overlaps.push(matrix.clone());
        }
    }
    // Start with free directions that contain both free bands 1 and 2, so the
    // subspace iteration has a choice; the excluded band 3 is also present in
    // the projection but must be dropped.
    let mut projections = Vec::new();
    for _ in 0..n_k {
        projections.push(
            ComplexMatrix::from_col_major(
                n_band,
                n_wann,
                vec![
                    complex(0.1, 0.0),
                    complex(0.7, 0.0),
                    complex(0.7, 0.0),
                    complex(0.9, 0.0),
                    complex(0.1, 0.0),
                    complex(0.4, 0.0),
                    complex(0.4, 0.0),
                    complex(0.8, 0.0),
                ],
            )
            .unwrap(),
        );
    }
    let chosen = selection(
        n_k,
        n_band,
        &[true, false, false, false],
        &[false, false, false, true],
    );
    let options = DisentanglementOptions {
        omega_i_tolerance: 1e-12,
        localization: LocalizationOptions {
            max_iterations: 50,
            ..LocalizationOptions::default()
        },
        ..DisentanglementOptions::default()
    };
    let result = disentangle(
        &shells,
        &overlaps,
        &neighbors,
        Some(&projections),
        &chosen,
        0,
        &options,
    )
    .unwrap();
    assert!(result.converged, "{result:?}");
    // Subspace projector P = U U^dagger.
    for (k, u) in result.unitaries.iter().enumerate().take(n_k) {
        let projector = matmul(u, &adjoint(u));
        assert!((projector.get(0, 0).re - 1.0).abs() < 1e-10);
        for other in 1..n_band {
            assert!(projector.get(0, other).norm() < 1e-10);
        }
        for row in 0..n_band {
            assert!(u.get(row, 0).norm() < 1e-10 || row == 0 || row == 1 || row == 2);
            assert!(u.get(row, 0).norm() < 1e-10 || row != 3);
        }
        for column in 0..n_wann {
            assert!(
                u.get(3, column).norm() < 1e-10,
                "excluded band leaked at k={k}"
            );
        }
        // The free direction must be band 2, not band 1: the spread prefers
        // the larger overlap 0.6 over 0.5.
        assert!((projector.get(2, 2).re - 1.0).abs() < 1e-8);
        assert!(projector.get(1, 1).re.abs() < 1e-8);
    }

    // Without the frozen/excluded constraints the excluded band 3 wins.
    let free = selection(n_k, n_band, &[false; 4], &[false; 4]);
    let unconstrained = disentangle(
        &shells,
        &overlaps,
        &neighbors,
        Some(&projections),
        &free,
        0,
        &options,
    )
    .unwrap();
    assert!(unconstrained.converged, "{unconstrained:?}");
    let projector = matmul(
        &unconstrained.unitaries[0],
        &adjoint(&unconstrained.unitaries[0]),
    );
    assert!((projector.get(3, 3).re - 1.0).abs() < 1e-8);
}

#[test]
fn disentangle_with_windows_recovers_known_centres_and_invariant_spread() {
    let base = tight_binding_entangled(0x1234_5678_u64, false);
    let gauged = tight_binding_entangled(0x1234_5678_u64, true);
    let options = DisentanglementOptions {
        omega_i_tolerance: 1e-10,
        localization: LocalizationOptions {
            max_iterations: 100,
            gradient_tolerance: 1e-8,
            ..LocalizationOptions::default()
        },
        ..DisentanglementOptions::default()
    };
    let eigenvalues = [0.0_f64, 1.0, 2.0].repeat(base.n_k);
    let window =
        band_selection_from_windows(&eigenvalues, base.n_k, base.n_band, [-1.0, 10.0], None)
            .unwrap();
    let projections_base = projections_from_gauges(&base, &[0, 1]);
    let projections_gauged = projections_from_gauges(&gauged, &[0, 1]);
    let result_base = disentangle(
        &base.shells,
        &base.overlaps,
        &base.neighbors,
        Some(&projections_base),
        &window,
        0,
        &options,
    )
    .unwrap();
    let result_gauged = disentangle(
        &gauged.shells,
        &gauged.overlaps,
        &gauged.neighbors,
        Some(&projections_gauged),
        &window,
        0,
        &options,
    )
    .unwrap();
    assert!(result_base.converged, "{result_base:?}");
    assert!(result_gauged.converged, "{result_gauged:?}");
    assert!((result_base.spread.omega_i - base.expected_omega_i).abs() < 1e-8);
    assert!((result_gauged.spread.omega_i - base.expected_omega_i).abs() < 1e-8);
    assert!((result_base.spread.omega_i - result_gauged.spread.omega_i).abs() < 1e-9);
    assert!(result_gauged.spread.omega_d + result_gauged.spread.omega_od < 1e-7);
    for tau in &base.taus[..base.n_wann] {
        let found = result_gauged.centers.iter().any(|center| {
            (center[0] - tau[0]).abs() + (center[1] - tau[1]).abs() + (center[2] - tau[2]).abs()
                < 1e-5
        });
        assert!(
            found,
            "centers {:?} missing {:?}",
            result_gauged.centers, tau
        );
    }
}

#[test]
fn gradient_matches_finite_difference_on_disentangled_overlaps() {
    let model = tight_binding_entangled(0x2222_3333_u64, true);
    let window = selection(model.n_k, model.n_band, &[false; 3], &[false; 3]);
    let projections = projections_from_gauges(&model, &[0, 1]);
    let options = DisentanglementOptions {
        localization: LocalizationOptions {
            max_iterations: 100,
            gradient_tolerance: 1e-8,
            ..LocalizationOptions::default()
        },
        ..DisentanglementOptions::default()
    };
    let result = disentangle(
        &model.shells,
        &model.overlaps,
        &model.neighbors,
        Some(&projections),
        &window,
        0,
        &options,
    )
    .unwrap();
    let n_links = model.shells.n_links();
    let mut centers = vec![[0.0; 3]; model.n_wann];
    spread(&model.shells, model.n_k, &result.overlaps, 0, &mut centers).unwrap();
    let mut gradients = vec![ComplexMatrix::zeros(model.n_wann, model.n_wann); model.n_k];
    gradient(
        &model.shells,
        model.n_k,
        &result.overlaps,
        0,
        &centers,
        &mut gradients,
    )
    .unwrap();
    let mut rng = Lcg(0xdead_beef_u64);
    let perturbations: Vec<ComplexMatrix> = (0..model.n_k)
        .map(|_| random_anti_hermitian(&mut rng, model.n_wann))
        .collect();
    let mut trace_sum = 0.0_f64;
    for k in 0..model.n_k {
        for row in 0..model.n_wann {
            for column in 0..model.n_wann {
                let g = gradients[k].get(row, column);
                let h = perturbations[k].get(column, row);
                trace_sum += g.re * h.re - g.im * h.im;
            }
        }
    }
    let predicted = trace_sum / model.n_k as f64;
    let step = 1e-6;
    let mut totals = [0.0_f64; 2];
    for (index, sign) in [1.0_f64, -1.0_f64].into_iter().enumerate() {
        let exponents: Vec<ComplexMatrix> = perturbations
            .iter()
            .map(|h| exp_anti_hermitian(&scale(h, sign * step)))
            .collect();
        let mut perturbed = Vec::with_capacity(model.n_k * n_links);
        for k in 0..model.n_k {
            for link in 0..n_links {
                let original = &result.overlaps[k * n_links + link];
                let next = model.neighbors[k * n_links + link];
                perturbed.push(matmul(
                    &matmul(&adjoint(&exponents[k]), original),
                    &exponents[next],
                ));
            }
        }
        let mut local_centers = vec![[0.0; 3]; model.n_wann];
        let value = spread(&model.shells, model.n_k, &perturbed, 0, &mut local_centers).unwrap();
        totals[index] = value.total();
    }
    let finite_difference = (totals[0] - totals[1]) / (2.0 * step);
    assert!(
        (finite_difference - predicted).abs() < 1e-5,
        "finite difference {finite_difference} vs predicted {predicted}"
    );
}

#[test]
fn isolated_bands_are_a_special_case_without_disentanglement_iterations() {
    const N_K: usize = 4;
    const N_BAND: usize = 2;
    let b = std::f64::consts::TAU / N_K as f64;
    let shells = cubic_shells(b);
    let neighbors = plain_neighbors(N_K);
    let n_links = shells.n_links();
    let taus = [[0.13, 0.21, 0.07], [0.37, -0.18, 0.29]];
    let widths = [0.22_f64, 0.31_f64];
    let mut rng = Lcg(0x9999);
    let mut engine = CpuEngine::serial();
    let gauges: Vec<ComplexMatrix> = (0..N_K)
        .map(|_| random_unitary(&mut rng, N_BAND, &mut engine))
        .collect();
    let link_matrices: Vec<ComplexMatrix> = shells
        .links()
        .iter()
        .map(|link| {
            let b_sq = link.b[0] * link.b[0] + link.b[1] * link.b[1] + link.b[2] * link.b[2];
            let magnitudes: Vec<f64> = widths
                .iter()
                .map(|width| (-0.5 * width * width * b_sq).exp())
                .collect();
            diagonal_link(&link.b, &taus, &magnitudes)
        })
        .collect();
    let mut overlaps = Vec::with_capacity(N_K * n_links);
    for k in 0..N_K {
        for (link_index, _) in shells.links().iter().enumerate() {
            let next = neighbors[k * n_links + link_index];
            overlaps.push(matmul(
                &matmul(&adjoint(&gauges[k]), &link_matrices[link_index]),
                &gauges[next],
            ));
        }
    }
    let selection = selection(N_K, N_BAND, &[false, false], &[false, false]);
    let options = DisentanglementOptions {
        localization: LocalizationOptions {
            max_iterations: 100,
            gradient_tolerance: 1e-8,
            ..LocalizationOptions::default()
        },
        ..DisentanglementOptions::default()
    };
    let result = disentangle(
        &shells, &overlaps, &neighbors, None, &selection, 0, &options,
    )
    .unwrap();
    let reference = localize(
        &shells,
        N_K,
        &overlaps,
        &neighbors,
        0,
        &options.localization,
    )
    .unwrap();
    assert_eq!(result.disentanglement_iterations, 0);
    assert!(result.disentanglement_converged);
    assert_eq!(result.converged, reference.converged);
    assert_eq!(result.localization_converged, reference.converged);
    assert_eq!(result.localization_iterations, reference.iterations);
    assert!((result.spread.total() - reference.spread.total()).abs() < 1e-12);
    assert!((result.gradient_norm - reference.gradient_norm).abs() < 1e-12);
    for (left, right) in result.overlaps.iter().zip(reference.overlaps.iter()) {
        for (a, b) in left.data().iter().zip(right.data().iter()) {
            assert!((*a - *b).norm() < 1e-12);
        }
    }
}

#[test]
fn iteration_limit_is_not_reported_as_converged() {
    let model = tight_binding_entangled(0x5555_6666_u64, true);
    // A coordinate subspace such as physical bands {0, 2} is a stationary
    // point of the SMV map for this diagonal model even though its Omega_I is
    // above the minimum: Z(k) has no support on the omitted band, so a
    // symmetric start can stop with converged == true at a non-minimal spread.
    // Start from a mixed subspace instead so one SMV step really changes both
    // the subspace and Omega_I.
    let inv = std::f64::consts::FRAC_1_SQRT_2;
    let columns = ComplexMatrix::from_col_major(
        3,
        2,
        vec![
            complex(0.0, 0.0),
            complex(1.0, 0.0),
            complex(0.0, 0.0),
            complex(inv, 0.0),
            complex(0.0, 0.0),
            complex(inv, 0.0),
        ],
    )
    .unwrap();
    let projections = projections_from_physical_columns(&model, &columns);
    let selection = selection(model.n_k, model.n_band, &[false; 3], &[false; 3]);
    let options = DisentanglementOptions {
        max_disentanglement_iterations: 1,
        omega_i_tolerance: 0.0,
        localization: LocalizationOptions {
            max_iterations: 50,
            ..LocalizationOptions::default()
        },
        ..DisentanglementOptions::default()
    };
    let result = disentangle(
        &model.shells,
        &model.overlaps,
        &model.neighbors,
        Some(&projections),
        &selection,
        0,
        &options,
    )
    .unwrap();
    assert_eq!(result.disentanglement_iterations, 1);
    assert!(!result.disentanglement_converged);
    assert!(!result.converged);
}

#[test]
fn frozen_energy_window_keeps_frozen_band_and_lets_free_band_win() {
    let n_k = 4;
    let n_band = 3;
    let n_wann = 2;
    let b = std::f64::consts::TAU / n_k as f64;
    let shells = cubic_shells(b);
    let neighbors = plain_neighbors(n_k);
    let n_links = shells.n_links();
    let taus = vec![[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0]];
    let magnitudes = [0.1_f64, 0.8, 0.9];
    let link_matrices: Vec<ComplexMatrix> = shells
        .links()
        .iter()
        .map(|link| diagonal_link(&link.b, &taus, &magnitudes))
        .collect();
    let mut overlaps = Vec::with_capacity(n_k * n_links);
    for _ in 0..n_k {
        for matrix in &link_matrices {
            overlaps.push(matrix.clone());
        }
    }
    let eigenvalues = [0.0_f64, 1.0, 2.0].repeat(n_k);
    // Outer window includes all three bands; inner window freezes band 0.
    let window =
        band_selection_from_windows(&eigenvalues, n_k, n_band, [-0.5, 2.5], Some([-0.5, 0.5]))
            .unwrap();
    assert!(window.is_frozen(0, 0));
    let mut projections = Vec::new();
    for _ in 0..n_k {
        projections.push(
            ComplexMatrix::from_col_major(
                n_band,
                n_wann,
                vec![
                    complex(0.5, 0.0),
                    complex(0.7, 0.0),
                    complex(0.7, 0.0),
                    complex(0.5, 0.0),
                    complex(0.4, 0.0),
                    complex(0.4, 0.0),
                ],
            )
            .unwrap(),
        );
    }
    let options = DisentanglementOptions {
        omega_i_tolerance: 1e-12,
        localization: LocalizationOptions {
            max_iterations: 50,
            ..LocalizationOptions::default()
        },
        ..DisentanglementOptions::default()
    };
    let result = disentangle(
        &shells,
        &overlaps,
        &neighbors,
        Some(&projections),
        &window,
        0,
        &options,
    )
    .unwrap();
    assert!(result.converged, "{result:?}");
    let projector = matmul(&result.unitaries[0], &adjoint(&result.unitaries[0]));
    assert!((projector.get(0, 0).re - 1.0).abs() < 1e-10);
    for other in 1..n_band {
        assert!(projector.get(0, other).norm() < 1e-10);
    }
    assert!((projector.get(2, 2).re - 1.0).abs() < 1e-8);
    assert!(projector.get(1, 1).re.abs() < 1e-8);
}

#[test]
fn disentangle_propagates_vanishing_diagonal_overlap_error() {
    let shells = cubic_shells(0.5);
    let n_k = 2usize;
    let n_links = shells.n_links();
    let neighbors = plain_neighbors(n_k);
    let identity = ComplexMatrix::from_col_major(1, 1, vec![complex(1.0, 0.0)]).unwrap();
    let zero = ComplexMatrix::from_col_major(1, 1, vec![complex(0.0, 0.0)]).unwrap();
    let mut overlaps = vec![identity; n_k * n_links];
    let k = 1usize;
    let link = 2usize;
    overlaps[k * n_links + link] = zero;
    let selection = selection(n_k, 1, &[false], &[false]);
    match disentangle(
        &shells,
        &overlaps,
        &neighbors,
        None,
        &selection,
        1,
        &DisentanglementOptions::default(),
    ) {
        Err(WannierError::ZeroDiagonalOverlap {
            k: error_k,
            spin,
            link: error_link,
            band,
        }) => {
            assert_eq!((error_k, spin, error_link, band), (k, 1, link, 0));
        }
        other => panic!("expected ZeroDiagonalOverlap, got {other:?}"),
    }
}

#[test]
fn disentangle_rejects_rank_deficient_start_and_bad_shapes() {
    let model = tight_binding_entangled(7, false);
    let selection = selection(model.n_k, model.n_band, &[false; 3], &[false; 3]);
    let zero_projections = vec![ComplexMatrix::zeros(model.n_band, model.n_wann); model.n_k];
    match disentangle(
        &model.shells,
        &model.overlaps,
        &model.neighbors,
        Some(&zero_projections),
        &selection,
        0,
        &DisentanglementOptions::default(),
    ) {
        Err(WannierError::InsufficientStartRank { k, spin, .. }) => {
            assert_eq!((k, spin), (0, 0));
        }
        other => panic!("expected InsufficientStartRank, got {other:?}"),
    }
    let mut bad_overlaps = model.overlaps.clone();
    bad_overlaps[0] = ComplexMatrix::zeros(2, 2);
    match disentangle(
        &model.shells,
        &bad_overlaps,
        &model.neighbors,
        Some(&projections_from_gauges(&model, &[0, 1])),
        &selection,
        0,
        &DisentanglementOptions::default(),
    ) {
        Err(WannierError::DimensionMismatch { .. }) => {}
        other => panic!("expected DimensionMismatch, got {other:?}"),
    }
}

#[test]
fn isolated_3d_mesh_recovers_known_centres_from_nonunitary_projections() {
    let n_side = 2usize;
    let n_k = n_side * n_side * n_side;
    let b = std::f64::consts::TAU / n_side as f64;
    let shells = cubic_shells(b);
    let neighbors = mesh3d_neighbors(n_side, &[1]);
    let taus = vec![[0.13, 0.21, 0.07], [0.37, -0.18, 0.29]];
    let widths = [0.22, 0.31];
    let link_matrices = gaussian_link_matrices(&shells, &taus, &widths);
    let gauges = random_gauges(0x3d_1501_u64, n_k, 2);
    let model = model_from_parts(
        shells,
        neighbors,
        2,
        2,
        taus.clone(),
        &link_matrices,
        gauges,
    );
    // A = G^dagger diag(1, 0.5) is non-unitary; its polar factor is G^dagger.
    let columns = ComplexMatrix::from_col_major(
        2,
        2,
        vec![
            complex(1.0, 0.0),
            complex(0.0, 0.0),
            complex(0.0, 0.0),
            complex(0.5, 0.0),
        ],
    )
    .unwrap();
    let projections = projections_from_physical_columns(&model, &columns);
    let selection = selection(n_k, 2, &[false; 2], &[false; 2]);
    let options = DisentanglementOptions {
        omega_i_tolerance: 1e-10,
        localization: LocalizationOptions {
            max_iterations: 100,
            gradient_tolerance: 1e-8,
            ..LocalizationOptions::default()
        },
        ..DisentanglementOptions::default()
    };
    let result = disentangle(
        &model.shells,
        &model.overlaps,
        &model.neighbors,
        Some(&projections),
        &selection,
        0,
        &options,
    )
    .unwrap();
    assert!(result.converged, "{result:?}");
    assert_eq!(result.disentanglement_iterations, 0);
    // Book section 1.3: the isolated-band initial gauge is polar(A) = G^dagger.
    // The physical diagonal overlaps are already stationary there, so the
    // localization stage takes no step and U(k) must equal G^dagger exactly.
    assert_eq!(result.localization_iterations, 0, "{result:?}");
    for (k, unitary) in result.unitaries.iter().enumerate() {
        let expected = adjoint(&model.gauges[k]);
        for (left, right) in unitary.data().iter().zip(expected.data().iter()) {
            assert!(
                (*left - *right).norm() < 1e-10,
                "U(k) at k={k} is not polar(A) = G^dagger"
            );
        }
    }
    assert_unitaries_and_overlaps(&model, &result);
    assert!(
        result.spread.omega_d + result.spread.omega_od < 1e-7,
        "{:?}",
        result.spread
    );
    assert_centres(&result.centers, &taus, 1e-5);
}

#[test]
fn free_bands_3d_mesh_with_random_gauge_and_mixed_start_recover_known_centres() {
    let n_side = 2usize;
    let n_k = n_side * n_side * n_side;
    let b = std::f64::consts::TAU / n_side as f64;
    let shells = cubic_shells(b);
    let neighbors = mesh3d_neighbors(n_side, &[1]);
    let taus = vec![[0.13, 0.21, 0.07], [0.37, -0.18, 0.29], [0.05, 0.33, -0.12]];
    let widths = [0.22, 0.31, 0.45];
    let link_matrices = gaussian_link_matrices(&shells, &taus, &widths);
    let gauges = random_gauges(0x3d_f2ee_u64, n_k, 3);
    let model = model_from_parts(
        shells,
        neighbors,
        3,
        2,
        taus.clone(),
        &link_matrices,
        gauges,
    );
    let inv = std::f64::consts::FRAC_1_SQRT_2;
    // Mixed start e0 and (e1 + e2)/sqrt(2): not the final {0, 1} subspace.
    let columns = ComplexMatrix::from_col_major(
        3,
        2,
        vec![
            complex(1.0, 0.0),
            complex(0.0, 0.0),
            complex(0.0, 0.0),
            complex(0.0, 0.0),
            complex(inv, 0.0),
            complex(inv, 0.0),
        ],
    )
    .unwrap();
    let projections = projections_from_physical_columns(&model, &columns);
    let selection = selection(n_k, 3, &[false; 3], &[false; 3]);
    let options = DisentanglementOptions {
        omega_i_tolerance: 1e-10,
        localization: LocalizationOptions {
            max_iterations: 100,
            gradient_tolerance: 1e-8,
            ..LocalizationOptions::default()
        },
        ..DisentanglementOptions::default()
    };
    let result = disentangle(
        &model.shells,
        &model.overlaps,
        &model.neighbors,
        Some(&projections),
        &selection,
        0,
        &options,
    )
    .unwrap();
    assert!(result.converged, "{result:?}");
    assert!(result.disentanglement_iterations > 0);
    assert_unitaries_and_overlaps(&model, &result);
    assert!(
        result.spread.omega_d + result.spread.omega_od < 1e-7,
        "{:?}",
        result.spread
    );
    assert_centres(&result.centers, &taus[..2], 1e-5);
}

#[test]
fn frozen_bands_3d_mesh_with_random_free_gauge_and_mixed_start_recover_known_centres() {
    let n_side = 2usize;
    let n_k = n_side * n_side * n_side;
    let b = std::f64::consts::TAU / n_side as f64;
    let shells = cubic_shells(b);
    let neighbors = mesh3d_neighbors(n_side, &[1]);
    let taus = vec![
        [0.13, 0.21, 0.07],
        [0.37, -0.18, 0.29],
        [0.05, 0.33, -0.12],
        [0.41, 0.02, -0.27],
    ];
    let widths = [0.22, 0.28, 0.36, 0.55];
    let link_matrices = gaussian_link_matrices(&shells, &taus, &widths);
    let mut rng = Lcg(0x3d_f20e_u64);
    let mut engine = CpuEngine::serial();
    let gauges: Vec<ComplexMatrix> = (0..n_k)
        .map(|_| {
            let free = random_unitary(&mut rng, 3, &mut engine);
            let mut gauge = ComplexMatrix::zeros(4, 4);
            *gauge.get_mut(0, 0) = complex(1.0, 0.0);
            for column in 0..3 {
                for row in 0..3 {
                    *gauge.get_mut(1 + row, 1 + column) = free.get(row, column);
                }
            }
            gauge
        })
        .collect();
    let model = model_from_parts(
        shells,
        neighbors,
        4,
        3,
        taus.clone(),
        &link_matrices,
        gauges,
    );
    let inv = std::f64::consts::FRAC_1_SQRT_2;
    // Frozen e0; the free columns mix the target bands 1, 2 with band 3.
    let columns = ComplexMatrix::from_col_major(
        4,
        3,
        vec![
            complex(1.0, 0.0),
            complex(0.0, 0.0),
            complex(0.0, 0.0),
            complex(0.0, 0.0),
            complex(0.0, 0.0),
            complex(inv, 0.0),
            complex(0.0, 0.0),
            complex(inv, 0.0),
            complex(0.0, 0.0),
            complex(0.0, 0.0),
            complex(inv, 0.0),
            complex(inv, 0.0),
        ],
    )
    .unwrap();
    let projections = projections_from_physical_columns(&model, &columns);
    let selection = selection(
        n_k,
        4,
        &[true, false, false, false],
        &[false, false, false, false],
    );
    let options = DisentanglementOptions {
        omega_i_tolerance: 1e-10,
        localization: LocalizationOptions {
            max_iterations: 100,
            gradient_tolerance: 1e-8,
            ..LocalizationOptions::default()
        },
        ..DisentanglementOptions::default()
    };
    let result = disentangle(
        &model.shells,
        &model.overlaps,
        &model.neighbors,
        Some(&projections),
        &selection,
        0,
        &options,
    )
    .unwrap();
    assert!(result.converged, "{result:?}");
    assert!(result.disentanglement_iterations > 0);
    assert_unitaries_and_overlaps(&model, &result);
    assert!(
        result.spread.omega_d + result.spread.omega_od < 1e-7,
        "{:?}",
        result.spread
    );
    assert_centres(&result.centers, &taus[..3], 1e-5);
    for (k, unitary) in result.unitaries.iter().enumerate() {
        let projector = matmul(unitary, &adjoint(unitary));
        assert!(
            (projector.get(0, 0).re - 1.0).abs() < 1e-10,
            "frozen band left the subspace at k={k}"
        );
        for other in 1..4 {
            assert!(
                projector.get(0, other).norm() < 1e-10 && projector.get(other, 0).norm() < 1e-10,
                "frozen band mixed with band {other} at k={k}"
            );
        }
    }
}

#[test]
fn two_shells_with_different_weights_select_and_recover_known_centres() {
    let n_side = 4usize;
    let n_k = n_side * n_side * n_side;
    let b = std::f64::consts::TAU / n_side as f64;
    let w1 = 0.18_f64;
    let w2 = (1.0 / (2.0 * b * b) - w1) / 4.0;
    assert!(w2 > 0.0 && (w1 - w2).abs() > 1e-2);
    let shells = cubic_shells_with_steps(b, &[(1, w1), (2, w2)]);
    let neighbors = mesh3d_neighbors(n_side, &[1, 2]);
    let taus = vec![[0.13, 0.21, 0.07], [0.37, -0.18, 0.29], [0.05, 0.33, -0.12]];
    let magnitudes_by_shell = [[0.4_f64, 0.2, 0.35], [0.1_f64, 0.9, 0.9]];
    let mut link_matrices = Vec::with_capacity(shells.n_links());
    for (shell_index, shell) in shells.shells().iter().enumerate() {
        for b_vec in &shell.vectors {
            link_matrices.push(diagonal_link(
                b_vec,
                &taus,
                &magnitudes_by_shell[shell_index],
            ));
        }
    }
    let gauges = random_gauges(0x2_5e11_5eed_u64, n_k, 3);
    let model = model_from_parts(
        shells,
        neighbors,
        3,
        2,
        taus.clone(),
        &link_matrices,
        gauges,
    );
    let inv = std::f64::consts::FRAC_1_SQRT_2;
    // Mixed start: e0 and (e1 + e2)/sqrt(2). Under the real weights the
    // optimum is {0, 2}; replacing the link weights by their signs would pick
    // {1, 2} instead.
    let columns = ComplexMatrix::from_col_major(
        3,
        2,
        vec![
            complex(1.0, 0.0),
            complex(0.0, 0.0),
            complex(0.0, 0.0),
            complex(0.0, 0.0),
            complex(inv, 0.0),
            complex(inv, 0.0),
        ],
    )
    .unwrap();
    let projections = projections_from_physical_columns(&model, &columns);
    let selection = selection(n_k, 3, &[false; 3], &[false; 3]);
    let options = DisentanglementOptions {
        omega_i_tolerance: 1e-10,
        localization: LocalizationOptions {
            max_iterations: 100,
            gradient_tolerance: 1e-8,
            ..LocalizationOptions::default()
        },
        ..DisentanglementOptions::default()
    };
    let result = disentangle(
        &model.shells,
        &model.overlaps,
        &model.neighbors,
        Some(&projections),
        &selection,
        0,
        &options,
    )
    .unwrap();
    assert!(result.converged, "{result:?}");
    assert!(result.disentanglement_iterations > 0);
    assert_unitaries_and_overlaps(&model, &result);
    assert!(
        result.spread.omega_d + result.spread.omega_od < 1e-7,
        "{:?}",
        result.spread
    );
    assert_centres(&result.centers, &[taus[0], taus[2]], 1e-5);
    let mut expected_omega_i = 0.0_f64;
    for (shell_index, shell) in model.shells.shells().iter().enumerate() {
        let magnitudes = magnitudes_by_shell[shell_index];
        let sum_sq = magnitudes[0] * magnitudes[0] + magnitudes[2] * magnitudes[2];
        expected_omega_i += shell.vectors.len() as f64 * shell.weight * (2.0 - sum_sq);
    }
    assert!(
        (result.spread.omega_i - expected_omega_i).abs() < 1e-8,
        "omega_i {} vs weighted expectation {expected_omega_i}",
        result.spread.omega_i
    );
}

#[test]
fn complex_rank_deficient_projections_return_insufficient_start_rank() {
    let model = tight_binding_entangled(0x0b2_u64, true);
    let selection = selection(model.n_k, model.n_band, &[false; 3], &[false; 3]);
    let col0 = [complex(1.0, 0.0), complex(0.5, 0.2), complex(-0.3, 0.4)];
    let factors = [
        complex(0.0, 1.0),
        complex(
            std::f64::consts::FRAC_1_SQRT_2,
            std::f64::consts::FRAC_1_SQRT_2,
        ),
    ];
    for factor in factors {
        let mut projections = Vec::new();
        for _ in 0..model.n_k {
            let col1 = col0.map(|value| value * factor);
            projections.push(
                ComplexMatrix::from_col_major(
                    3,
                    2,
                    vec![col0[0], col0[1], col0[2], col1[0], col1[1], col1[2]],
                )
                .unwrap(),
            );
        }
        // The rank check must already reject the complex dependent columns
        // in the starting Gram-Schmidt step, before any later stage can.
        match initial_subspace(
            model.n_k,
            model.n_band,
            model.n_wann,
            &selection,
            Some(&projections),
            2,
        ) {
            Err(WannierError::InsufficientStartRank {
                k,
                spin,
                band,
                rank,
                required,
            }) => {
                assert_eq!((k, spin, band, rank, required), (0, 2, 2, 1, 2));
            }
            other => panic!("expected InsufficientStartRank, got {other:?}"),
        }
        match disentangle(
            &model.shells,
            &model.overlaps,
            &model.neighbors,
            Some(&projections),
            &selection,
            2,
            &DisentanglementOptions::default(),
        ) {
            Err(WannierError::InsufficientStartRank {
                k,
                spin,
                band,
                rank,
                required,
            }) => {
                assert_eq!((k, spin, band, rank, required), (0, 2, 2, 1, 2));
            }
            other => panic!("expected InsufficientStartRank, got {other:?}"),
        }
    }
}

#[test]
fn complex_non_orthogonal_projections_are_orthonormalized() {
    let n_k = 2usize;
    let n_band = 3usize;
    let n_wann = 2usize;
    let columns = ComplexMatrix::from_col_major(
        3,
        2,
        vec![
            complex(1.0, 0.0),
            complex(0.5, 0.2),
            complex(-0.3, 0.4),
            complex(0.2, -0.7),
            complex(0.8, 0.1),
            complex(0.4, 0.6),
        ],
    )
    .unwrap();
    let projections = vec![columns; n_k];
    let start_selection = selection(n_k, 3, &[false; 3], &[false; 3]);
    let subspaces =
        initial_subspace(n_k, n_band, n_wann, &start_selection, Some(&projections), 0).unwrap();
    for subspace in &subspaces {
        let gram = matmul(&adjoint(subspace), subspace);
        for row in 0..n_wann {
            for column in 0..n_wann {
                let expected = if row == column {
                    complex(1.0, 0.0)
                } else {
                    complex(0.0, 0.0)
                };
                assert!(
                    (gram.get(row, column) - expected).norm() < 1e-13,
                    "V^dagger V is not the identity: {gram:?}"
                );
            }
        }
    }

    // The same projections multiplied by a complex invertible matrix span the
    // same subspace and must give the same invariant spread and centres.
    let model = tight_binding_entangled(0x0c0a_1e5e_u64, true);
    let base_projections = projections_from_gauges(&model, &[0, 1]);
    let c = ComplexMatrix::from_col_major(
        2,
        2,
        vec![
            complex(1.0, 0.0),
            complex(0.4, -0.2),
            complex(0.3, 0.5),
            complex(1.2, -0.1),
        ],
    )
    .unwrap();
    let scaled: Vec<ComplexMatrix> = base_projections
        .iter()
        .map(|projection| matmul(projection, &c))
        .collect();
    let selection = selection(model.n_k, model.n_band, &[false; 3], &[false; 3]);
    let options = DisentanglementOptions {
        omega_i_tolerance: 1e-10,
        localization: LocalizationOptions {
            max_iterations: 100,
            gradient_tolerance: 1e-8,
            ..LocalizationOptions::default()
        },
        ..DisentanglementOptions::default()
    };
    let result = disentangle(
        &model.shells,
        &model.overlaps,
        &model.neighbors,
        Some(&scaled),
        &selection,
        0,
        &options,
    )
    .unwrap();
    assert!(result.converged, "{result:?}");
    assert!(
        (result.spread.omega_i - model.expected_omega_i).abs() < 1e-8,
        "{} vs {}",
        result.spread.omega_i,
        model.expected_omega_i
    );
    assert_unitaries_and_overlaps(&model, &result);
    assert_centres(&result.centers, &model.taus[..2], 1e-5);
}

#[test]
fn rank_deficient_overlap_with_selected_subspace_returns_typed_error() {
    let model = tight_binding_entangled(0x0b1_u64, true);
    let selection = selection(
        model.n_k,
        model.n_band,
        &[true, false, false],
        &[false, false, false],
    );
    // The frozen row is zero, so V^dagger A is rank one after SMV even though
    // the free block has rank two.
    let projections = vec![
        ComplexMatrix::from_col_major(
            3,
            2,
            vec![
                complex(0.0, 0.0),
                complex(1.0, 0.0),
                complex(0.0, 0.0),
                complex(0.0, 0.0),
                complex(0.0, 0.0),
                complex(1.0, 0.0),
            ],
        )
        .unwrap();
        model.n_k
    ];
    match disentangle(
        &model.shells,
        &model.overlaps,
        &model.neighbors,
        Some(&projections),
        &selection,
        1,
        &DisentanglementOptions::default(),
    ) {
        Err(WannierError::InsufficientStartRank {
            k,
            spin,
            rank,
            required,
            ..
        }) => {
            assert_eq!((k, spin, rank, required), (0, 1, 1, 2));
        }
        other => panic!("expected InsufficientStartRank, got {other:?}"),
    }
}

#[test]
fn isolated_rank_deficient_projections_return_typed_error() {
    let n_k = 2usize;
    let shells = cubic_shells(0.5);
    let neighbors = plain_neighbors(n_k);
    let n_links = shells.n_links();
    let identity_matrix = ComplexMatrix::from_col_major(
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
    let overlaps = vec![identity_matrix; n_k * n_links];
    let rank_one = ComplexMatrix::from_col_major(
        2,
        2,
        vec![
            complex(1.0, 0.0),
            complex(0.0, 0.0),
            complex(0.0, 0.0),
            complex(0.0, 0.0),
        ],
    )
    .unwrap();
    let projections = vec![rank_one; n_k];
    let selection = selection(n_k, 2, &[false; 2], &[false; 2]);
    match disentangle(
        &shells,
        &overlaps,
        &neighbors,
        Some(&projections),
        &selection,
        3,
        &DisentanglementOptions::default(),
    ) {
        Err(WannierError::InsufficientStartRank {
            k,
            spin,
            band,
            rank,
            required,
        }) => {
            assert_eq!((k, spin, band, rank, required), (0, 3, 1, 1, 2));
        }
        other => panic!("expected InsufficientStartRank, got {other:?}"),
    }
}

#[test]
fn projectability_rejects_negative_trial_overlap_eigenvalue_with_k() {
    let projection =
        ComplexMatrix::from_col_major(1, 2, vec![complex(1.0, 0.0), complex(0.0, 0.0)]).unwrap();
    let positive = ComplexMatrix::from_col_major(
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
    let negative = ComplexMatrix::from_col_major(
        2,
        2,
        vec![
            complex(1.0, 0.0),
            complex(0.0, 0.0),
            complex(0.0, 0.0),
            complex(-1.0e-6, 0.0),
        ],
    )
    .unwrap();
    match projectability(
        &[projection.clone(), projection],
        &[positive, negative],
        &[0.0, 0.0],
        DEFAULT_DEGENERACY_TOLERANCE,
    ) {
        Err(WannierError::NegativeTrialOverlap { k, eigenvalue }) => {
            assert_eq!(k, 1);
            assert!((eigenvalue + 1.0e-6).abs() < 1e-12);
        }
        other => panic!("expected NegativeTrialOverlap, got {other:?}"),
    }
}

#[test]
fn degenerate_doublet_rotation_applies_to_overlaps_and_projections_end_to_end() {
    let n_k = 1usize;
    let shells = cubic_shells(0.5);
    let neighbors = plain_neighbors(n_k);
    let taus = vec![[0.1, 0.2, 0.3], [0.4, -0.1, 0.2]];
    let magnitudes = [0.9_f64, 0.8];
    let link_matrices: Vec<ComplexMatrix> = shells
        .links()
        .iter()
        .map(|link| diagonal_link(&link.b, &taus, &magnitudes))
        .collect();
    let model = model_from_parts(
        shells,
        neighbors,
        2,
        1,
        taus.clone(),
        &link_matrices,
        vec![identity(2)],
    );
    let overlap = ComplexMatrix::from_col_major(1, 1, vec![complex(1.0, 0.0)]).unwrap();
    let raw =
        ComplexMatrix::from_col_major(2, 1, vec![complex(0.6, 0.0), complex(0.8, 0.0)]).unwrap();
    let projected = projectability(
        std::slice::from_ref(&raw),
        std::slice::from_ref(&overlap),
        &[0.0, 0.0],
        DEFAULT_DEGENERACY_TOLERANCE,
    )
    .unwrap();
    let rotation = &projected.rotations[0];
    let rotated_projection = matmul(&adjoint(rotation), &raw);
    let rotated_overlaps: Vec<ComplexMatrix> = model
        .overlaps
        .iter()
        .map(|matrix| matmul(&matmul(&adjoint(rotation), matrix), rotation))
        .collect();
    let selection = selection(n_k, 2, &[false; 2], &[false; 2]);
    let options = DisentanglementOptions {
        omega_i_tolerance: 1e-8,
        mixing: 0.0,
        localization: LocalizationOptions {
            max_iterations: 50,
            gradient_tolerance: 1e-8,
            ..LocalizationOptions::default()
        },
        ..DisentanglementOptions::default()
    };
    let base = disentangle(
        &model.shells,
        &model.overlaps,
        &model.neighbors,
        Some(std::slice::from_ref(&raw)),
        &selection,
        0,
        &options,
    )
    .unwrap();
    let rotated = disentangle(
        &model.shells,
        &rotated_overlaps,
        &model.neighbors,
        Some(std::slice::from_ref(&rotated_projection)),
        &selection,
        0,
        &options,
    )
    .unwrap();
    assert!(base.converged, "{base:?}");
    assert!(rotated.converged, "{rotated:?}");
    assert!(
        (base.spread.omega_i - rotated.spread.omega_i).abs() < 1e-12,
        "{:?} vs {:?}",
        base.spread,
        rotated.spread
    );
    assert!((base.spread.total() - rotated.spread.total()).abs() < 1e-10);
    assert_centres(&base.centers, &rotated.centers, 1e-10);
}
