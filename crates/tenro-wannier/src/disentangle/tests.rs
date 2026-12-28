use tenferro_cpu::CpuEngine;
use tenferro_linalg::LinalgOps;
use tenferro_tensor::{Complex64, TypedTensor};

use super::{
    BandSelection, DEFAULT_DEGENERACY_TOLERANCE, DisentanglementOptions,
    band_selection_from_windows, disentangle, projectability, refine_selection_with_projectability,
    validate_band_selection,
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
    // Start on physical bands 0 and 2; band 1 has the larger overlap, so one
    // SMV step changes the subspace and Omega_I.
    let projections = projections_from_gauges(&model, &[0, 2]);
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
