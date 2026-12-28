use tenferro_cpu::CpuEngine;
use tenferro_linalg::LinalgOps;
use tenferro_tensor::{Complex64, TypedTensor};

use super::{Spread, gradient, spread};
use crate::shells::{Shell, ShellSearchOptions, Shells, find_shells};
use crate::{ComplexMatrix, WannierError};

fn cubic_shells() -> Shells {
    Shells::new(vec![Shell {
        vectors: vec![
            [0.5, 0.0, 0.0],
            [-0.5, 0.0, 0.0],
            [0.0, 0.5, 0.0],
            [0.0, -0.5, 0.0],
            [0.0, 0.0, 0.5],
            [0.0, 0.0, -0.5],
        ],
        weight: 2.0,
    }])
    .unwrap()
}

fn complex(re: f64, im: f64) -> Complex64 {
    Complex64::new(re, im)
}

fn matmul(a: &ComplexMatrix, b: &ComplexMatrix) -> ComplexMatrix {
    assert_eq!(a.nrows(), b.nrows());
    let n = a.nrows();
    assert_eq!(a.ncols(), n);
    assert_eq!(b.ncols(), n);
    let mut out = ComplexMatrix::zeros(n, n);
    for row in 0..n {
        for col in 0..n {
            let mut sum = complex(0.0, 0.0);
            for inner in 0..n {
                sum += a.get(row, inner) * b.get(inner, col);
            }
            *out.get_mut(row, col) = sum;
        }
    }
    out
}

fn adjoint(a: &ComplexMatrix) -> ComplexMatrix {
    let mut out = ComplexMatrix::zeros(a.ncols(), a.nrows());
    for row in 0..a.nrows() {
        for col in 0..a.ncols() {
            *out.get_mut(col, row) = a.get(row, col).conj();
        }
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

fn add(a: &ComplexMatrix, b: &ComplexMatrix) -> ComplexMatrix {
    let mut out = a.clone();
    for (target, value) in out.data_mut().iter_mut().zip(b.data()) {
        *target += *value;
    }
    out
}

fn exp_series(h: &ComplexMatrix, step: f64) -> ComplexMatrix {
    let n = h.nrows();
    let mut result = ComplexMatrix::zeros(n, n);
    for index in 0..n {
        *result.get_mut(index, index) = complex(1.0, 0.0);
    }
    let scaled = scale(h, step);
    let mut term = ComplexMatrix::zeros(n, n);
    for index in 0..n {
        *term.get_mut(index, index) = complex(1.0, 0.0);
    }
    for order in 1..=6 {
        term = scale(&matmul(&term, &scaled), 1.0 / order as f64);
        result = add(&result, &term);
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

fn random_unitary(rng: &mut Lcg, engine: &mut CpuEngine) -> ComplexMatrix {
    let data: Vec<Complex64> = (0..4)
        .map(|_| complex(rng.next_f64(), rng.next_f64()))
        .collect();
    let tensor = TypedTensor::<Complex64>::from_vec_col_major(vec![2, 2], data).unwrap();
    let qr = tensor.qr(engine).unwrap();
    let q = qr.q.host_data().unwrap().to_vec();
    ComplexMatrix::from_col_major(2, 2, q).unwrap()
}

fn base_overlap(k: usize, link: usize) -> ComplexMatrix {
    let phase = (k * 3 + link * 5) as f64;
    let data = vec![
        complex(1.0 + 0.05 * phase.sin(), 0.1 + 0.03 * phase.cos()),
        complex(-0.1 + 0.04 * phase.cos(), 0.03 * phase.sin()),
        complex(0.2 + 0.05 * phase.sin(), 0.05 * phase.cos()),
        complex(0.8 - 0.04 * phase.cos(), -0.2 + 0.03 * phase.sin()),
    ];
    ComplexMatrix::from_col_major(2, 2, data).unwrap()
}

#[test]
fn known_centers_give_zero_spread() {
    let shells = cubic_shells();
    let taus = [[0.1, 0.2, 0.3], [-0.2, 0.4, 0.05]];
    let n_k = 4usize;
    let n_links = shells.n_links();
    let mut overlaps = Vec::with_capacity(n_k * n_links);
    for _k in 0..n_k {
        for link in shells.links() {
            let mut matrix = ComplexMatrix::zeros(2, 2);
            for (band, tau) in taus.iter().enumerate() {
                let dot = link.b[0] * tau[0] + link.b[1] * tau[1] + link.b[2] * tau[2];
                *matrix.get_mut(band, band) = complex((-dot).cos(), (-dot).sin());
            }
            overlaps.push(matrix);
        }
    }
    let mut centers = [[0.0; 3]; 2];
    let result = spread(&shells, n_k, &overlaps, 0, &mut centers).unwrap();
    for (band, tau) in taus.iter().enumerate() {
        for alpha in 0..3 {
            assert!((centers[band][alpha] - tau[alpha]).abs() < 1e-12);
        }
    }
    assert!(result.omega_i.abs() < 1e-12);
    assert!(result.omega_d.abs() < 1e-12);
    assert!(result.omega_od.abs() < 1e-12);
    assert!(result.total().abs() < 1e-12);
}

#[test]
fn invariant_spread_is_unchanged_by_random_gauges() {
    let shells = cubic_shells();
    let n_k = 3usize;
    let n_links = shells.n_links();
    let offsets = [1usize, n_k - 1, 1, n_k - 1, 1, n_k - 1];
    let mut base = Vec::with_capacity(n_k * n_links);
    for k in 0..n_k {
        for link in 0..n_links {
            base.push(base_overlap(k, link));
        }
    }
    let mut centers = [[0.0; 3]; 2];
    let reference = spread(&shells, n_k, &base, 0, &mut centers).unwrap();

    let mut rng = Lcg(0x5eed_1234_u64);
    let mut engine = CpuEngine::serial();
    let unitaries: Vec<ComplexMatrix> = (0..n_k)
        .map(|_| random_unitary(&mut rng, &mut engine))
        .collect();
    let mut transformed = Vec::with_capacity(n_k * n_links);
    for k in 0..n_k {
        for (link, &offset) in offsets.iter().enumerate() {
            let next = (k + offset) % n_k;
            let left = adjoint(&unitaries[k]);
            let right = &unitaries[next];
            transformed.push(matmul(&matmul(&left, &base_overlap(k, link)), right));
        }
    }
    let gauged = spread(&shells, n_k, &transformed, 0, &mut centers).unwrap();
    assert!((reference.omega_i - gauged.omega_i).abs() < 1e-11);
    assert!(reference.omega_i.abs() > 1e-8);
}

#[test]
fn gradient_matches_finite_difference() {
    let shells = cubic_shells();
    let n_k = 3usize;
    let n_links = shells.n_links();
    let offsets = [1usize, 2, 1, 2, 1, 2];
    let taus = [[0.13, 0.21, 0.07], [-0.17, 0.09, 0.31]];
    let mut rng = Lcg(0x1234_5678_u64);
    let mut engine = CpuEngine::serial();
    let bases: Vec<ComplexMatrix> = (0..n_k)
        .map(|_| random_unitary(&mut rng, &mut engine))
        .collect();
    let mut overlaps = Vec::with_capacity(n_k * n_links);
    for k in 0..n_k {
        for (link_index, link) in shells.links().iter().enumerate() {
            let next = (k + offsets[link_index]) % n_k;
            let mut diagonal = ComplexMatrix::zeros(2, 2);
            for (band, tau) in taus.iter().enumerate() {
                let dot = link.b[0] * tau[0] + link.b[1] * tau[1] + link.b[2] * tau[2];
                *diagonal.get_mut(band, band) = complex((-dot).cos(), (-dot).sin());
            }
            let left = adjoint(&bases[k]);
            let right = &bases[next];
            overlaps.push(matmul(&matmul(&left, &diagonal), right));
        }
    }
    let mut centers = [[0.0; 3]; 2];
    spread(&shells, n_k, &overlaps, 0, &mut centers).unwrap();
    let mut gradients = vec![ComplexMatrix::zeros(2, 2); n_k];
    gradient(&shells, n_k, &overlaps, 0, &centers, &mut gradients).unwrap();
    for g in &gradients {
        let gt = adjoint(g);
        for row in 0..2 {
            for col in 0..2 {
                let diff = g.get(row, col) + gt.get(row, col);
                assert!(diff.norm() < 1e-12);
            }
        }
    }

    let perturbations = [
        ComplexMatrix::from_col_major(
            2,
            2,
            vec![
                complex(0.0, 0.2),
                complex(-0.5, -0.2),
                complex(0.5, -0.2),
                complex(0.0, -0.1),
            ],
        )
        .unwrap(),
        ComplexMatrix::from_col_major(
            2,
            2,
            vec![
                complex(0.0, -0.15),
                complex(0.3, 0.1),
                complex(-0.3, 0.1),
                complex(0.0, 0.05),
            ],
        )
        .unwrap(),
        ComplexMatrix::from_col_major(
            2,
            2,
            vec![
                complex(0.0, 0.1),
                complex(-0.2, 0.15),
                complex(0.2, 0.15),
                complex(0.0, -0.05),
            ],
        )
        .unwrap(),
    ];
    let mut trace_sum = complex(0.0, 0.0);
    for k in 0..n_k {
        let g = &gradients[k];
        let h = &perturbations[k];
        for row in 0..2 {
            for col in 0..2 {
                trace_sum += g.get(row, col) * h.get(col, row);
            }
        }
    }
    assert!(trace_sum.im.abs() < 1e-10);
    let predicted = trace_sum.re / n_k as f64;

    let step = 1e-6;
    let mut totals = [0.0_f64; 2];
    for (index, sign) in [1.0_f64, -1.0_f64].into_iter().enumerate() {
        let exponents: Vec<ComplexMatrix> = perturbations
            .iter()
            .map(|h| exp_series(h, sign * step))
            .collect();
        let mut perturbed = Vec::with_capacity(n_k * n_links);
        for k in 0..n_k {
            for (link, &offset) in offsets.iter().enumerate() {
                let next = (k + offset) % n_k;
                let left = adjoint(&exponents[k]);
                let right = &exponents[next];
                let original = &overlaps[k * n_links + link];
                perturbed.push(matmul(&matmul(&left, original), right));
            }
        }
        let mut local_centers = [[0.0; 3]; 2];
        let value: Spread = spread(&shells, n_k, &perturbed, 0, &mut local_centers).unwrap();
        totals[index] = value.total();
    }
    let finite_difference = (totals[0] - totals[1]) / (2.0 * step);
    assert!(
        (finite_difference - predicted).abs() < 1e-5,
        "finite difference {finite_difference} vs predicted {predicted}"
    );
}

#[test]
fn vanishing_diagonal_overlap_names_k_spin_link_and_band() {
    let shells = Shells::new(vec![Shell {
        vectors: vec![[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]],
        weight: 1.0,
    }])
    .unwrap();
    let mut overlaps = vec![ComplexMatrix::zeros(2, 2); 4];
    for matrix in &mut overlaps {
        *matrix.get_mut(0, 0) = complex(1.0, 0.0);
        *matrix.get_mut(1, 1) = complex(1.0, 0.0);
    }
    // k = 1, link = 0, band = 1
    *overlaps[2].get_mut(1, 1) = complex(0.0, 0.0);
    let mut centers = [[0.0; 3]; 2];
    match spread(&shells, 2, &overlaps, 3, &mut centers) {
        Err(WannierError::ZeroDiagonalOverlap {
            k,
            spin,
            link,
            band,
        }) => {
            assert_eq!((k, spin, link, band), (1, 3, 0, 1));
        }
        other => panic!("expected ZeroDiagonalOverlap, got {other:?}"),
    }
    let mut gradients = vec![ComplexMatrix::zeros(2, 2); 2];
    match gradient(&shells, 2, &overlaps, 3, &centers, &mut gradients) {
        Err(WannierError::ZeroDiagonalOverlap {
            k,
            spin,
            link,
            band,
        }) => {
            assert_eq!((k, spin, link, band), (1, 3, 0, 1));
        }
        other => panic!("expected ZeroDiagonalOverlap, got {other:?}"),
    }
}

#[test]
fn fixed_input_matches_hand_computed_spread_and_centers() {
    let shells = cubic_shells();
    let tau = [0.1, 0.2, 0.3];
    let phi = 0.5_f64;
    let mut overlaps = Vec::with_capacity(shells.n_links());
    for link in shells.links() {
        let dot = link.b[0] * tau[0] + link.b[1] * tau[1] + link.b[2] * tau[2];
        let angle = -dot + phi;
        let diagonal = complex(angle.cos(), angle.sin());
        let mut matrix = ComplexMatrix::zeros(2, 2);
        *matrix.get_mut(0, 0) = diagonal;
        *matrix.get_mut(1, 1) = diagonal;
        *matrix.get_mut(0, 1) = complex(0.5, 0.0);
        *matrix.get_mut(1, 0) = complex(0.5, 0.0);
        overlaps.push(matrix);
    }
    let mut centers = [[0.0; 3]; 2];
    let result = spread(&shells, 1, &overlaps, 0, &mut centers).unwrap();
    // The negative Omega_I comes from this deliberately unphysical input.
    assert!((result.omega_i + 6.0).abs() < 1e-12);
    assert!((result.omega_d - 6.0).abs() < 1e-12);
    assert!((result.omega_od - 6.0).abs() < 1e-12);
    assert!((result.total() - 6.0).abs() < 1e-12);
    for center in centers {
        for alpha in 0..3 {
            assert!((center[alpha] - tau[alpha]).abs() < 1e-12);
        }
    }
}

#[test]
fn non_finite_off_diagonal_is_rejected_by_spread_and_gradient() {
    let shells = cubic_shells();
    let n_links = shells.n_links();
    for (re, im) in [(f64::NAN, 0.0), (0.0, f64::INFINITY)] {
        let mut overlaps = vec![ComplexMatrix::zeros(2, 2); n_links];
        for matrix in &mut overlaps {
            *matrix.get_mut(0, 0) = complex(1.0, 0.0);
            *matrix.get_mut(1, 1) = complex(1.0, 0.0);
        }
        *overlaps[0].get_mut(0, 1) = complex(re, im);
        let mut centers = [[0.0; 3]; 2];
        match spread(&shells, 1, &overlaps, 0, &mut centers) {
            Err(WannierError::NonFinite { .. }) => {}
            other => panic!("expected NonFinite from spread, got {other:?}"),
        }
        let mut gradients = vec![ComplexMatrix::zeros(2, 2); 1];
        match gradient(&shells, 1, &overlaps, 0, &[[0.0; 3]; 2], &mut gradients) {
            Err(WannierError::NonFinite { .. }) => {}
            other => panic!("expected NonFinite from gradient, got {other:?}"),
        }
    }
}

#[test]
fn gradient_rejects_unpaired_shells() {
    let shells = Shells::new(vec![Shell {
        vectors: vec![[0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.5]],
        weight: 4.0,
    }])
    .unwrap();
    let overlaps = vec![
        ComplexMatrix::from_col_major(1, 1, vec![complex(1.0, 0.0)]).unwrap(),
        ComplexMatrix::from_col_major(1, 1, vec![complex(1.0, 0.0)]).unwrap(),
        ComplexMatrix::from_col_major(1, 1, vec![complex(1.0, 0.0)]).unwrap(),
    ];
    let mut gradients = vec![ComplexMatrix::zeros(1, 1)];
    match gradient(&shells, 1, &overlaps, 0, &[[0.0; 3]], &mut gradients) {
        Err(WannierError::MissingOppositeVector { shell, b }) => {
            assert_eq!(shell, 0);
            assert_eq!(b, [0.5, 0.0, 0.0]);
        }
        other => panic!("expected MissingOppositeVector, got {other:?}"),
    }
}

#[test]
fn one_band_vanishing_overlap_is_reported() {
    let shells = Shells::new(vec![Shell {
        vectors: vec![[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]],
        weight: 1.0,
    }])
    .unwrap();
    let mut overlaps = vec![ComplexMatrix::zeros(1, 1); 2];
    *overlaps[0].get_mut(0, 0) = complex(1.0, 0.0);
    let mut centers = [[0.0; 3]];
    match spread(&shells, 1, &overlaps, 0, &mut centers) {
        Err(WannierError::ZeroDiagonalOverlap {
            k,
            spin,
            link,
            band,
        }) => {
            assert_eq!((k, spin, link, band), (0, 0, 1, 0));
        }
        other => panic!("expected ZeroDiagonalOverlap, got {other:?}"),
    }
}

#[test]
fn gradient_accepts_rounded_opposite_vectors_from_find_shells() {
    // Half-shifted 3x3x3 mesh values rounded to 8 decimals: +b and -b differ
    // by about 3e-8 relative, which is inside the default length tolerance.
    let positive = [0.33333333_f64; 3];
    let negative = -0.33333334_f64;
    let candidates = vec![
        [positive[0], 0.0, 0.0],
        [negative, 0.0, 0.0],
        [0.0, positive[1], 0.0],
        [0.0, negative, 0.0],
        [0.0, 0.0, positive[2]],
        [0.0, 0.0, negative],
    ];
    let shells = find_shells(&candidates, &ShellSearchOptions::default()).unwrap();
    let overlaps = vec![
        ComplexMatrix::from_col_major(1, 1, vec![complex(1.0, 0.0)]).unwrap();
        shells.n_links()
    ];
    let mut gradients = vec![ComplexMatrix::zeros(1, 1)];
    gradient(&shells, 1, &overlaps, 0, &[[0.0; 3]], &mut gradients).unwrap();
}
