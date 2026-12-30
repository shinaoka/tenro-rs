#![allow(clippy::needless_range_loop)]
use std::cell::RefCell;
use std::rc::Rc;

use tenferro_cpu::CpuEngine;
use tenferro_tensor::Complex;

use crate::eigen::davidson::{DavidsonOptions, DavidsonSolver};
use crate::eigen::dense::{DenseMetric, DenseOperator, ProjectedSolve, SharedEngine};
use crate::eigen::error::EigenError;
use crate::eigen::linalg::SubspaceLinalg;
use crate::eigen::scalar::{RealScalar, c_add, c_conj, c_mul, c_new, c_scale, c_zero};
use crate::eigen::traits::{BlockMetric, BlockOperator};
use crate::eigen::types::{GSphere, KsId, RitzValues, SubspaceBlock, Tensor, WaveBlock};

fn shared_engine() -> SharedEngine {
    Rc::new(RefCell::new(CpuEngine::serial()))
}

fn lcg(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let bits = *state >> 11;
    (bits as f64) / ((1u64 << 53) as f64)
}

fn random_complex<T: RealScalar>(state: &mut u64) -> Complex<T> {
    c_new(
        T::from_f64(2.0 * lcg(state) - 1.0),
        T::from_f64(2.0 * lcg(state) - 1.0),
    )
}

fn hermitian<T: RealScalar>(n: usize, seed: u64, shift: f64) -> Vec<Complex<T>> {
    let mut state = seed;
    let mut raw: Vec<Complex<T>> = vec![c_zero(); n * n];
    for v in &mut raw {
        *v = random_complex(&mut state);
    }
    let mut h: Vec<Complex<T>> = vec![c_zero(); n * n];
    for col in 0..n {
        for row in 0..n {
            let a = raw[row + n * col];
            let b = c_conj(raw[col + n * row]);
            h[row + n * col] = c_new(
                T::from_f64(0.5) * (a.re + b.re),
                T::from_f64(0.5) * (a.im + b.im),
            );
        }
        h[col + n * col] = c_add(h[col + n * col], c_new(T::from_f64(shift), T::zero()));
    }
    h
}

fn spd<T: RealScalar>(n: usize, seed: u64, shift: f64) -> Vec<Complex<T>> {
    let mut state = seed;
    let mut a: Vec<Complex<T>> = vec![c_zero(); n * n];
    for v in &mut a {
        *v = random_complex(&mut state);
    }
    let mut s: Vec<Complex<T>> = vec![c_zero(); n * n];
    for col in 0..n {
        for row in 0..n {
            let mut sum: Complex<T> = c_zero();
            for k in 0..n {
                sum = c_add(sum, c_mul(a[row + n * k], c_conj(a[col + n * k])));
            }
            s[row + n * col] = c_new(
                sum.re / T::from_f64(n as f64),
                sum.im / T::from_f64(n as f64),
            );
        }
        s[col + n * col] = c_add(s[col + n * col], c_new(T::from_f64(shift), T::zero()));
    }
    s
}

fn dense_generalized_values<T: RealScalar>(
    h: &[Complex<T>],
    s: Option<&[Complex<T>]>,
    n: usize,
) -> Vec<f64> {
    let mut engine = CpuEngine::serial();
    let mut vals = vec![T::zero(); n];
    if let Some(s_mat) = s {
        let mut linalg = SubspaceLinalg::<T>::new(n);
        let mut c = vec![c_zero(); n * n];
        let mut dropped = 0usize;
        let kept = linalg
            .orthonormalize_raw(
                &mut engine,
                n,
                s_mat,
                &mut c,
                KsId { k: 0, spin: 0 },
                &mut dropped,
            )
            .unwrap();
        assert_eq!(kept, n);
        // hc = h * c, shape [n, n]
        let mut hc = vec![c_zero(); n * n];
        for col in 0..n {
            for row in 0..n {
                let mut sum = c_zero();
                for k in 0..n {
                    sum = c_add(sum, c_mul(h[row + n * k], c[k + n * col]));
                }
                hc[row + n * col] = sum;
            }
        }
        // h_orth = c^H hc
        let mut horth = vec![c_zero(); n * n];
        for col in 0..n {
            for row in 0..n {
                let mut sum = c_zero();
                for k in 0..n {
                    sum = c_add(sum, c_mul(c_conj(c[k + n * row]), hc[k + n * col]));
                }
                horth[row + n * col] = sum;
            }
        }
        let mut vecs = vec![c_zero(); n * n];
        T::linalg_eigh(n, &horth, &mut vals, &mut vecs, &mut engine).unwrap();
        vals.into_iter().map(|v| v.to_f64()).collect()
    } else {
        let mut vecs = vec![c_zero(); n * n];
        T::linalg_eigh(n, h, &mut vals, &mut vecs, &mut engine).unwrap();
        vals.into_iter().map(|v| v.to_f64()).collect()
    }
}

fn make_start<T: RealScalar>(
    slots: &[KsId],
    n_g: usize,
    n_spinor: usize,
    max_band: usize,
    slot_columns: &[Vec<Vec<Complex<T>>>],
) -> WaveBlock<T> {
    let mut block = WaveBlock::new(
        slots.to_vec(),
        vec![n_g; slots.len()],
        n_spinor,
        max_band,
        GSphere::Full,
    );
    for (slot, cols) in slot_columns.iter().enumerate().take(slots.len()) {
        block.n_band[slot] = cols.len();
        for (band, col) in cols.iter().enumerate() {
            block.column_mut(slot, band)[..col.len()].copy_from_slice(col);
        }
    }
    block
}

fn random_columns<T: RealScalar>(n: usize, count: usize, seed: u64) -> Vec<Vec<Complex<T>>> {
    let mut state = seed;
    let mut cols = Vec::with_capacity(count);
    for _ in 0..count {
        let mut col = Vec::with_capacity(n);
        for _ in 0..n {
            col.push(random_complex(&mut state));
        }
        cols.push(col);
    }
    cols
}

fn unit<T: RealScalar>(n: usize, index: usize) -> Vec<Complex<T>> {
    let mut v = vec![c_zero(); n];
    v[index] = c_new(T::one(), T::zero());
    v
}

fn assert_close(a: f64, b: f64, tol: f64, what: &str) {
    assert!((a - b).abs() <= tol, "{what}: {a} vs {b} (tol {tol})");
}

#[test]
fn random_hermitian_pencil_matches_dense_diagonalization() {
    let n = 8usize;
    let h: Vec<Complex<f64>> = hermitian(n, 11, 0.0);
    let s: Vec<Complex<f64>> = spd(n, 22, 0.5);
    let slots = vec![KsId { k: 0, spin: 0 }];
    let start_cols = vec![random_columns::<f64>(n, 3, 33)];
    let start = make_start(&slots, n, 1, 4, &start_cols);
    let mut options = DavidsonOptions::new(3);
    options.tol_wanted = 1e-10;
    options.has_overlap = true;
    options.max_iter = 60;
    let engine = shared_engine();
    let metric = DenseMetric::<f64>::new(Rc::clone(&engine));
    let mut op =
        DenseOperator::new(slots, vec![n], 1, vec![h.clone()], Some(vec![s.clone()])).unwrap();
    let mut solver = DavidsonSolver::new(options, Rc::clone(&engine), &start).unwrap();
    solver.solve(&metric, &mut op, &start).unwrap();
    let result = solver.result();
    let reference = dense_generalized_values(&h, Some(&s), n);
    assert!(result.all_converged, "solver did not converge: {result:?}");
    for band in 0..3 {
        assert_close(
            result.slots[0].bands[band].value,
            reference[band],
            1e-8,
            "Ritz value",
        );
        assert!(result.slots[0].bands[band].converged);
        assert!(result.slots[0].bands[band].residual_norm <= 1e-10);
    }
    // S-orthonormality of the returned Ritz vectors.
    let ritz = &result.ritz;
    for a in 0..3 {
        for b in 0..3 {
            let ca = ritz.column(0, a);
            let cb = ritz.column(0, b);
            let mut sum = c_zero();
            for i in 0..n {
                for j in 0..n {
                    let term = c_mul(c_conj(ca[i]), c_mul(s[i + n * j], cb[j]));
                    sum = c_add(sum, term);
                }
            }
            let want = if a == b { 1.0 } else { 0.0 };
            assert!((sum.re - want).abs() < 1e-8 && sum.im.abs() < 1e-8);
        }
    }
}

#[test]
fn clustered_and_degenerate_eigenvalues_match_dense() {
    let n = 8usize;
    // Build H = U diag(values) U^H with repeated and clustered values.
    let values = [0.0, 0.0, 1.0e-6, 1.0e-6, 2.0, 2.0 + 1e-7, 5.0, 10.0];
    let mut state = 101u64;
    let mut u = vec![c_zero(); n * n];
    for col in 0..n {
        for row in 0..n {
            u[row + n * col] = random_complex(&mut state);
        }
        // Gram-Schmidt.
        for prev in 0..col {
            let mut dot = c_zero();
            for r in 0..n {
                dot = c_add(dot, c_mul(c_conj(u[r + n * prev]), u[r + n * col]));
            }
            for r in 0..n {
                let p = u[r + n * prev];
                let sub = c_mul(dot, p);
                u[r + n * col] = c_new(u[r + n * col].re - sub.re, u[r + n * col].im - sub.im);
            }
        }
        let mut norm = 0.0;
        for r in 0..n {
            norm += u[r + n * col].re * u[r + n * col].re + u[r + n * col].im * u[r + n * col].im;
        }
        let inv = 1.0 / norm.sqrt();
        for r in 0..n {
            u[r + n * col] = c_new(u[r + n * col].re * inv, u[r + n * col].im * inv);
        }
    }
    let mut h = vec![c_zero(); n * n];
    for col in 0..n {
        for row in 0..n {
            let mut sum = c_zero();
            // Direct U diag U^H.
            for k in 0..n {
                let a = u[row + n * k];
                let b = c_conj(u[col + n * k]);
                let term = c_mul(a, c_new(values[k], 0.0));
                sum = c_add(sum, c_mul(term, b));
            }
            h[row + n * col] = sum;
        }
    }
    let slots = vec![KsId { k: 0, spin: 0 }];
    let start_cols = vec![random_columns::<f64>(n, 4, 77)];
    let start = make_start(&slots, n, 1, 5, &start_cols);
    let mut options = DavidsonOptions::new(4);
    options.tol_wanted = 1e-9;
    options.max_iter = 80;
    let engine = shared_engine();
    let metric = DenseMetric::<f64>::new(Rc::clone(&engine));
    let mut op = DenseOperator::new(slots, vec![n], 1, vec![h.clone()], None).unwrap();
    let mut solver = DavidsonSolver::new(options, Rc::clone(&engine), &start).unwrap();
    solver.solve(&metric, &mut op, &start).unwrap();
    let result = solver.result();
    let reference = dense_generalized_values(&h, None, n);
    assert!(result.all_converged);
    for band in 0..4 {
        assert_close(
            result.slots[0].bands[band].value,
            reference[band],
            1e-7,
            "clustered value",
        );
    }
}

#[test]
fn duplicated_exact_eigenvectors_in_start_are_dropped_and_counted() {
    let n = 6usize;
    let h: Vec<Complex<f64>> = (0..n * n)
        .map(|idx| {
            let row = idx % n;
            let col = idx / n;
            c_new(if row == col { (row + 1) as f64 } else { 0.0 }, 0.0)
        })
        .collect();
    let slots = vec![KsId { k: 0, spin: 0 }];
    // Columns e0, e0 (duplicate), e1. Rank 2 < n_band 3; solver must fill.
    let start_cols = vec![vec![
        unit::<f64>(n, 0),
        unit::<f64>(n, 0),
        unit::<f64>(n, 1),
    ]];
    let start = make_start(&slots, n, 1, 4, &start_cols);
    let mut options = DavidsonOptions::new(3);
    options.tol_wanted = 1e-10;
    let engine = shared_engine();
    let metric = DenseMetric::<f64>::new(Rc::clone(&engine));
    let mut op = DenseOperator::new(slots, vec![n], 1, vec![h], None).unwrap();
    let mut solver = DavidsonSolver::new(options, Rc::clone(&engine), &start).unwrap();
    solver.solve(&metric, &mut op, &start).unwrap();
    let result = solver.result();
    assert!(result.all_converged);
    assert!(result.dropped_directions >= 1);
    for band in 0..3 {
        assert_close(
            result.slots[0].bands[band].value,
            (band + 1) as f64,
            1e-8,
            "value",
        );
    }
}

#[test]
fn unchanged_non_invariant_block_is_not_converged() {
    let n = 3usize;
    let h: Vec<Complex<f64>> = vec![
        c_new(1.0, 0.0),
        c_new(0.0, 0.0),
        c_new(0.0, 0.0),
        c_new(0.0, 0.0),
        c_new(2.0, 0.0),
        c_new(0.0, 0.0),
        c_new(0.0, 0.0),
        c_new(0.0, 0.0),
        c_new(3.0, 0.0),
    ];
    let slots = vec![KsId { k: 0, spin: 0 }];
    let inv_sqrt2 = 1.0 / 2.0f64.sqrt();
    let v = vec![c_new(inv_sqrt2, 0.0), c_new(inv_sqrt2, 0.0), c_zero()];
    let start_cols = vec![vec![v]];
    let start = make_start(&slots, n, 1, 2, &start_cols);
    let mut options = DavidsonOptions::new(1);
    options.tol_wanted = 1e-14;
    options.max_iter = 1;
    let engine = shared_engine();
    let metric = DenseMetric::<f64>::new(Rc::clone(&engine));
    let mut op = DenseOperator::new(slots, vec![n], 1, vec![h], None).unwrap();
    let mut solver = DavidsonSolver::new(options, Rc::clone(&engine), &start).unwrap();
    solver.solve(&metric, &mut op, &start).unwrap();
    let result = solver.result();
    let band = &result.slots[0].bands[0];
    assert!(!band.converged);
    assert!(
        band.residual_norm > 1e-10,
        "residual was {}",
        band.residual_norm
    );
    assert!(!result.all_converged);
}

#[test]
fn two_slots_lock_at_different_rates_and_ignore_unused_columns() {
    let n = 6usize;
    let h0: Vec<Complex<f64>> = (0..n * n)
        .map(|idx| {
            let row = idx % n;
            let col = idx / n;
            c_new(if row == col { row as f64 } else { 0.0 }, 0.0)
        })
        .collect();
    let h1: Vec<Complex<f64>> = hermitian(n, 909, 0.0);
    let slots = vec![KsId { k: 0, spin: 0 }, KsId { k: 1, spin: 0 }];
    let mut c0 = vec![unit::<f64>(n, 0), unit::<f64>(n, 1)];
    // Slot 1 has a wider start block; extra columns are inactive.
    let c1 = random_columns::<f64>(n, 3, 55);
    c0.truncate(2);
    let start_cols = vec![c0, c1];
    let mut start = make_start(&slots, n, 1, 4, &start_cols);
    // Put NaNs into the unused columns of both slots.
    for slot in 0..2 {
        for band in start.n_band[slot]..start.max_band {
            start.column_mut(slot, band).fill(c_new(f64::NAN, f64::NAN));
        }
    }
    let mut options = DavidsonOptions::new(2);
    options.tol_wanted = 1e-9;
    options.max_iter = 80;
    options.max_subspace = Some(5);
    let engine = shared_engine();
    let metric = DenseMetric::<f64>::new(Rc::clone(&engine));
    let mut op = DenseOperator::new(slots, vec![n, n], 1, vec![h0, h1.clone()], None).unwrap();
    let mut solver = DavidsonSolver::new(options, Rc::clone(&engine), &start).unwrap();
    solver.solve(&metric, &mut op, &start).unwrap();
    let result = solver.result();
    assert!(result.all_converged);
    assert!(
        result.iterations >= 2,
        "slot 0 should converge earlier and be compacted"
    );
    assert!(result.slots[0].converged && result.slots[1].converged);
    assert_close(result.slots[0].bands[0].value, 0.0, 1e-8, "slot0 band0");
    assert_close(result.slots[0].bands[1].value, 1.0, 1e-8, "slot0 band1");
    let reference = dense_generalized_values(&h1, None, n);
    for band in 0..2 {
        assert_close(
            result.slots[1].bands[band].value,
            reference[band],
            1e-7,
            "slot1 value",
        );
    }
}

#[test]
fn two_slots_lock_different_numbers_of_bands_in_one_iteration() {
    struct WidthOperator<T: RealScalar> {
        inner: DenseOperator<T>,
        widths: Vec<Vec<usize>>,
    }
    impl<T: RealScalar> BlockOperator<T> for WidthOperator<T> {
        fn apply(
            &mut self,
            psi: &WaveBlock<T>,
            h: &mut WaveBlock<T>,
            s: Option<&mut WaveBlock<T>>,
        ) -> Result<(), EigenError> {
            self.widths.push(psi.n_band.clone());
            self.inner.apply(psi, h, s)
        }
        fn diagonals(
            &self,
            slots: &[KsId],
            h: &mut crate::eigen::types::Tensor<T>,
            s: Option<&mut crate::eigen::types::Tensor<T>>,
        ) -> Result<(), EigenError> {
            self.inner.diagonals(slots, h, s)
        }
    }
    let n = 6usize;
    let h: Vec<Complex<f64>> = (0..n * n)
        .map(|idx| {
            let row = idx % n;
            let col = idx / n;
            c_new(if row == col { row as f64 } else { 0.0 }, 0.0)
        })
        .collect();
    let slots = vec![KsId { k: 0, spin: 0 }, KsId { k: 1, spin: 0 }];
    let mut slot0 = vec![unit::<f64>(n, 0), unit::<f64>(n, 1)];
    slot0.extend(random_columns::<f64>(n, 1, 321));
    let slot1 = random_columns::<f64>(n, 3, 654);
    let start_cols = vec![slot0, slot1];
    let start = make_start(&slots, n, 1, 3, &start_cols);
    let mut options = DavidsonOptions::new(3);
    options.tol_wanted = 1e-12;
    options.max_iter = 1;
    options.max_subspace = Some(6);
    let engine = shared_engine();
    let metric = DenseMetric::<f64>::new(Rc::clone(&engine));
    let inner = DenseOperator::new(slots, vec![n, n], 1, vec![h.clone(), h], None).unwrap();
    let mut op = WidthOperator {
        inner,
        widths: Vec::new(),
    };
    let mut solver = DavidsonSolver::new(options, Rc::clone(&engine), &start).unwrap();
    solver.solve(&metric, &mut op, &start).unwrap();
    assert!(op.widths.len() >= 2, "widths: {:?}", op.widths);
    assert_eq!(op.widths[0], vec![3, 3]);
    // Slot 0 has two exact locked bands and one unconverged; slot 1 has three.
    assert_eq!(op.widths[1], vec![1, 3]);
}

#[test]
fn dense_metric_solves_mixed_active_widths_in_batches() {
    let metric = DenseMetric::<f64>::new(shared_engine());
    let mut h = SubspaceBlock::<f64>::zeros(3, 4, 4);
    // Slots 0 and 1 have p=2, slot 2 has p=3.
    h.n_rows.copy_from_slice(&[2, 2, 3]);
    h.n_cols.copy_from_slice(&[2, 2, 3]);
    for (slot, diag) in [vec![1.0, 3.0], vec![-2.0, 4.0], vec![5.0, 1.0, 2.0]]
        .into_iter()
        .enumerate()
    {
        for (i, value) in diag.iter().enumerate() {
            h.set(slot, i, i, c_new(*value, 0.0));
        }
    }
    let mut z = SubspaceBlock::<f64>::zeros(3, 4, 4);
    z.n_rows.copy_from_slice(&[2, 2, 3]);
    z.n_cols.copy_from_slice(&[2, 2, 3]);
    let mut e = crate::eigen::types::RitzValues::new(3, 3);
    e.n_band.copy_from_slice(&[2, 2, 3]);
    metric.solve(&h, None, &mut z, &mut e).unwrap();
    let got0 = e.slot_values(0);
    let got1 = e.slot_values(1);
    let got2 = e.slot_values(2);
    assert_close(got0[0], 1.0, 1e-10, "slot0");
    assert_close(got0[1], 3.0, 1e-10, "slot0");
    assert_close(got1[0], -2.0, 1e-10, "slot1");
    assert_close(got1[1], 4.0, 1e-10, "slot1");
    assert_close(got2[0], 1.0, 1e-10, "slot2");
    assert_close(got2[1], 2.0, 1e-10, "slot2");
    assert_close(got2[2], 5.0, 1e-10, "slot2");
}

#[test]
fn added_bands_use_looser_tolerance_and_never_false_converge() {
    let n = 3usize;
    let h: Vec<Complex<f64>> = vec![
        c_new(0.0, 0.0),
        c_zero(),
        c_zero(),
        c_zero(),
        c_new(1.0, 0.0),
        c_zero(),
        c_zero(),
        c_zero(),
        c_new(2.0, 0.0),
    ];
    let slots = vec![KsId { k: 0, spin: 0 }];
    let eps = 1e-3;
    let v = vec![
        c_zero(),
        c_new((1.0 - eps * eps).sqrt(), 0.0),
        c_new(eps, 0.0),
    ];
    let start_cols = vec![vec![unit::<f64>(n, 0), v]];
    let start = make_start(&slots, n, 1, 3, &start_cols);
    let engine = shared_engine();
    let metric = DenseMetric::<f64>::new(Rc::clone(&engine));
    let mut op = DenseOperator::new(slots.clone(), vec![n], 1, vec![h.clone()], None).unwrap();
    // Looser tolerance accepts the added band whose residual is above the wanted tol.
    let mut options = DavidsonOptions::new(1);
    options.n_added = 1;
    options.tol_wanted = 1e-12;
    options.tol_added = 1e-2;
    options.max_iter = 1;
    let mut solver = DavidsonSolver::new(options, Rc::clone(&engine), &start).unwrap();
    solver.solve(&metric, &mut op, &start).unwrap();
    let result = solver.result();
    let wanted = &result.slots[0].bands[0];
    let added = &result.slots[0].bands[1];
    assert!(wanted.converged);
    assert!(added.converged);
    assert!(added.residual_norm > 1e-12);
    assert!(added.residual_norm <= 1e-2);
    assert!(result.all_converged);

    // Stricter tolerance for the added band rejects the same residual.
    let mut options = DavidsonOptions::new(1);
    options.n_added = 1;
    options.tol_wanted = 1e-12;
    options.tol_added = 1e-5;
    options.max_iter = 1;
    let mut solver = DavidsonSolver::new(options, Rc::clone(&engine), &start).unwrap();
    solver.solve(&metric, &mut op, &start).unwrap();
    let result = solver.result();
    assert!(!result.slots[0].bands[1].converged);
    assert!(!result.slots[0].converged);
    assert!(!result.all_converged);
}

#[test]
fn book_added_vector_finds_lower_state_and_identities_survive_sorting() {
    let n = 3usize;
    let h: Vec<Complex<f64>> = vec![
        c_new(0.0, 0.0),
        c_zero(),
        c_zero(),
        c_zero(),
        c_new(1.0, 0.0),
        c_zero(),
        c_zero(),
        c_zero(),
        c_new(100.0, 0.0),
    ];
    let slots = vec![KsId { k: 0, spin: 0 }];
    let inv_sqrt2 = 1.0 / 2.0f64.sqrt();
    let carried = unit::<f64>(n, 1); // e2 in 1-based notation (eigenvalue 1)
    let added = vec![c_new(inv_sqrt2, 0.0), c_zero(), c_new(inv_sqrt2, 0.0)];
    let start_cols = vec![vec![carried, added]];
    let start = make_start(&slots, n, 1, 3, &start_cols);
    let mut options = DavidsonOptions::new(1);
    options.n_added = 1;
    options.tol_wanted = 1e-10;
    options.tol_added = 1e-8;
    options.max_iter = 80;
    options.max_subspace = Some(3);
    let engine = shared_engine();
    let metric = DenseMetric::<f64>::new(Rc::clone(&engine));
    let mut op = DenseOperator::new(slots, vec![n], 1, vec![h], None).unwrap();
    let mut solver = DavidsonSolver::new(options, Rc::clone(&engine), &start).unwrap();
    solver.solve(&metric, &mut op, &start).unwrap();
    let result = solver.result();
    assert!(result.all_converged, "result: {result:?}");
    assert_close(result.slots[0].bands[0].value, 0.0, 1e-8, "lowest value");
    assert_close(result.slots[0].bands[1].value, 1.0, 1e-8, "second value");
    let mut ids: Vec<usize> = result.slots[0].bands.iter().map(|b| b.identity).collect();
    ids.sort();
    assert_eq!(ids, vec![0, 1]);
    // The carried exact state keeps its identity 0 at value 1.
    assert_eq!(result.slots[0].bands[1].identity, 0);
}

#[test]
fn locked_added_band_stays_in_rayleigh_ritz_while_wanted_band_converges() {
    let n = 4usize;
    let h: Vec<Complex<f64>> = (0..n * n)
        .map(|idx| {
            let row = idx % n;
            let col = idx / n;
            c_new(if row == col { row as f64 } else { 0.0 }, 0.0)
        })
        .collect();
    let slots = vec![KsId { k: 0, spin: 0 }];
    // The wanted start vector has no component along the added exact e0.
    let wanted = vec![c_zero(), c_new(0.4, 0.0), c_new(0.3, 0.0), c_new(0.5, 0.0)];
    let start_cols = vec![vec![wanted, unit::<f64>(n, 0)]];
    let start = make_start(&slots, n, 1, 3, &start_cols);
    let mut options = DavidsonOptions::new(1);
    options.n_added = 1;
    options.tol_wanted = 1e-10;
    options.tol_added = 1e-8;
    options.max_iter = 80;
    options.max_subspace = Some(4);
    let engine = shared_engine();
    let metric = DenseMetric::<f64>::new(Rc::clone(&engine));
    let mut op = DenseOperator::new(slots, vec![n], 1, vec![h], None).unwrap();
    let mut solver = DavidsonSolver::new(options, Rc::clone(&engine), &start).unwrap();
    solver.solve(&metric, &mut op, &start).unwrap();
    let result = solver.result();
    assert!(result.all_converged, "result: {result:?}");
    assert_close(
        result.slots[0].bands[0].value,
        0.0,
        1e-8,
        "added band moved to requested set",
    );
    assert_close(
        result.slots[0].bands[1].value,
        1.0,
        1e-8,
        "wanted band value",
    );
    assert!(result.slots[0].bands[0].residual_norm <= 1e-10);
    assert!(result.slots[0].bands[1].residual_norm <= 1e-8);
}

#[test]
fn restart_uses_current_psi_without_reapplying_h_and_s() {
    struct CountingOperator<T: RealScalar> {
        inner: DenseOperator<T>,
        widths: Vec<usize>,
    }
    impl<T: RealScalar> BlockOperator<T> for CountingOperator<T> {
        fn apply(
            &mut self,
            psi: &WaveBlock<T>,
            h: &mut WaveBlock<T>,
            s: Option<&mut WaveBlock<T>>,
        ) -> Result<(), EigenError> {
            self.widths.push(psi.n_band.iter().sum());
            self.inner.apply(psi, h, s)
        }
        fn diagonals(
            &self,
            slots: &[KsId],
            h: &mut crate::eigen::types::Tensor<T>,
            s: Option<&mut crate::eigen::types::Tensor<T>>,
        ) -> Result<(), EigenError> {
            self.inner.diagonals(slots, h, s)
        }
    }
    let n = 6usize;
    let h: Vec<Complex<f64>> = (0..n * n)
        .map(|idx| {
            let row = idx % n;
            let col = idx / n;
            c_new(if row == col { row as f64 } else { 0.0 }, 0.0)
        })
        .collect();
    let slots = vec![KsId { k: 0, spin: 0 }];
    let start_cols = vec![random_columns::<f64>(n, 2, 123)];
    let start = make_start(&slots, n, 1, 3, &start_cols);
    let mut options = DavidsonOptions::new(2);
    options.tol_wanted = 1e-10;
    options.max_iter = 100;
    options.max_subspace = Some(4);
    let engine = shared_engine();
    let metric = DenseMetric::<f64>::new(Rc::clone(&engine));
    let inner = DenseOperator::new(slots, vec![n], 1, vec![h], None).unwrap();
    let mut op = CountingOperator {
        inner,
        widths: Vec::new(),
    };
    let mut solver = DavidsonSolver::new(options, Rc::clone(&engine), &start).unwrap();
    solver.solve(&metric, &mut op, &start).unwrap();
    let result = solver.result();
    assert!(result.all_converged);
    // One application for the start block and one per expansion; the last
    // iteration converges without one. A restart that applied H again to its
    // basis would add a call or a wider block.
    assert_eq!(op.widths.len(), result.iterations);
    assert!(op.widths.iter().all(|&width| width <= 2));
    // The basis holds two bands and two corrections, so more corrections than
    // that need restarts.
    let corrections: usize = op.widths[1..].iter().sum();
    assert!(corrections > 2, "no restart happened: {:?}", op.widths);
    for band in 0..2 {
        assert_close(
            result.slots[0].bands[band].value,
            band as f64,
            1e-8,
            "value",
        );
    }
    assert!(result.slots[0].bands[0].value <= result.slots[0].bands[1].value);
}

#[test]
fn orthonormalization_falls_back_and_counts_dropped_directions() {
    // Near-parallel vectors: Cholesky passes the pivot test but its result is
    // not orthonormal to tolerance, so the eigenvalue fallback is used.
    let delta = 1e-5f64;
    let s = vec![
        c_new(1.0, 0.0),
        c_new(1.0, 0.0),
        c_new(1.0, 0.0),
        c_new(1.0 + delta * delta, 0.0),
    ];
    let mut linalg = SubspaceLinalg::<f64>::new(2);
    let mut c = vec![c_zero(); 4];
    let mut dropped = 0usize;
    let kept = linalg
        .orthonormalize_raw(
            &mut CpuEngine::serial(),
            2,
            &s,
            &mut c,
            KsId { k: 0, spin: 0 },
            &mut dropped,
        )
        .unwrap();
    assert_eq!(kept, 2);
    assert_eq!(dropped, 0);
    // C^H S C = I up to rounding amplified by the condition number of S
    // (about 9e-4 here, not a tight bound).
    let mut prod = [c_zero(); 4];
    for col in 0..2 {
        for row in 0..2 {
            let mut sum = c_zero();
            for i in 0..2 {
                for j in 0..2 {
                    sum = c_add(
                        sum,
                        c_mul(c_conj(c[i + 2 * row]), c_mul(s[i + 2 * j], c[j + 2 * col])),
                    );
                }
            }
            prod[row + 2 * col] = sum;
        }
    }
    let w = delta * delta / 4.0;
    let bound = 100.0 * f64::EPSILON / w;
    for col in 0..2 {
        for row in 0..2 {
            let want = if row == col { 1.0 } else { 0.0 };
            assert!(
                (prod[row + 2 * col].re - want).abs() <= bound,
                "prod({row},{col}) = {:?}, bound {bound:e}",
                prod[row + 2 * col]
            );
            assert!(prod[row + 2 * col].im.abs() <= bound);
        }
    }

    // Small pivot: the near-zero overlap direction is dropped and counted.
    let s2 = vec![c_new(1.0, 0.0), c_zero(), c_zero(), c_new(1e-14, 0.0)];
    let mut linalg2 = SubspaceLinalg::<f64>::new(2);
    let mut c2 = vec![c_zero(); 4];
    let mut dropped2 = 0usize;
    let kept2 = linalg2
        .orthonormalize_raw(
            &mut CpuEngine::serial(),
            2,
            &s2,
            &mut c2,
            KsId { k: 0, spin: 0 },
            &mut dropped2,
        )
        .unwrap();
    assert_eq!(kept2, 1);
    assert_eq!(dropped2, 1);
}

#[test]
fn negative_overlap_eigenvalue_and_too_many_bands_are_typed_errors() {
    let n = 3usize;
    let h: Vec<Complex<f64>> = vec![
        c_new(1.0, 0.0),
        c_zero(),
        c_zero(),
        c_zero(),
        c_new(2.0, 0.0),
        c_zero(),
        c_zero(),
        c_zero(),
        c_new(3.0, 0.0),
    ];
    let s: Vec<Complex<f64>> = vec![
        c_new(1.0, 0.0),
        c_zero(),
        c_zero(),
        c_zero(),
        c_new(1.0, 0.0),
        c_zero(),
        c_zero(),
        c_zero(),
        c_new(-1.0, 0.0),
    ];
    let slots = vec![KsId { k: 0, spin: 0 }];
    let start_cols = vec![vec![
        unit::<f64>(n, 0),
        unit::<f64>(n, 1),
        unit::<f64>(n, 2),
    ]];
    let start = make_start(&slots, n, 1, 3, &start_cols);
    let mut options = DavidsonOptions::new(2);
    options.has_overlap = true;
    options.max_subspace = Some(3);
    let engine = shared_engine();
    let metric = DenseMetric::<f64>::new(Rc::clone(&engine));
    let mut op = DenseOperator::new(slots.clone(), vec![n], 1, vec![h], Some(vec![s])).unwrap();
    let mut solver = DavidsonSolver::new(options, Rc::clone(&engine), &start).unwrap();
    let err = solver.solve(&metric, &mut op, &start).unwrap_err();
    assert!(
        matches!(err, EigenError::NegativeOverlapEigenvalue { .. }),
        "expected negative overlap error, got {err:?}"
    );

    // More requested plus added bands than the dimension.
    let too_many = DavidsonOptions::new(2);
    let mut opts = too_many;
    opts.n_added = 2;
    let err = DavidsonSolver::<f64>::new(opts, Rc::clone(&engine), &start)
        .err()
        .unwrap();
    assert!(
        matches!(
            err,
            EigenError::TooManyBands {
                requested: 4,
                dimension: 3,
                ..
            }
        ),
        "expected too-many-bands error, got {err:?}"
    );
}

#[test]
fn dense_metric_generalized_solve_matches_dense_reference() {
    let metric = DenseMetric::<f64>::new(shared_engine());
    let h_mat = vec![
        c_new(2.0, 0.0),
        c_new(1.0, 0.0),
        c_new(1.0, 0.0),
        c_new(3.0, 0.0),
    ];
    let s_mat = vec![
        c_new(2.0, 0.0),
        c_new(0.5, 0.0),
        c_new(0.5, 0.0),
        c_new(1.0, 0.0),
    ];
    let mut h = SubspaceBlock::<f64>::zeros(1, 2, 2);
    let mut s = SubspaceBlock::<f64>::zeros(1, 2, 2);
    h.n_rows[0] = 2;
    h.n_cols[0] = 2;
    s.n_rows[0] = 2;
    s.n_cols[0] = 2;
    for col in 0..2 {
        for row in 0..2 {
            h.set(0, row, col, h_mat[row + 2 * col]);
            s.set(0, row, col, s_mat[row + 2 * col]);
        }
    }
    let mut z = SubspaceBlock::<f64>::zeros(1, 2, 2);
    z.n_rows[0] = 2;
    z.n_cols[0] = 2;
    let mut e = crate::eigen::types::RitzValues::new(1, 2);
    metric.solve(&h, Some(&s), &mut z, &mut e).unwrap();
    let reference = dense_generalized_values(&h_mat, Some(&s_mat), 2);
    let got = e.slot_values(0);
    assert_eq!(got.len(), 2);
    assert_close(got[0], reference[0], 1e-10, "generalized value 0");
    assert_close(got[1], reference[1], 1e-10, "generalized value 1");
    // Residual of each returned vector H z = lambda S z.
    for band in 0..2 {
        let lambda = got[band];
        for row in 0..2 {
            let mut lhs = c_zero();
            let mut rhs = c_zero();
            for col in 0..2 {
                let zc = z.get(0, col, band);
                lhs = c_add(lhs, c_mul(h_mat[row + 2 * col], zc));
                rhs = c_add(rhs, c_scale(c_mul(s_mat[row + 2 * col], zc), lambda));
            }
            let diff = c_new(lhs.re - rhs.re, lhs.im - rhs.im);
            assert!(diff.re.abs() + diff.im.abs() < 1e-9);
        }
    }
}

#[test]
fn single_precision_smoke() {
    let n = 3usize;
    let h: Vec<Complex<f32>> = (0..n * n)
        .map(|idx| {
            let row = idx % n;
            let col = idx / n;
            c_new(if row == col { row as f32 } else { 0.0 }, 0.0)
        })
        .collect();
    let slots = vec![KsId { k: 0, spin: 0 }];
    let start_cols = vec![random_columns::<f32>(n, 1, 42)];
    let start = make_start(&slots, n, 1, 2, &start_cols);
    let mut options = DavidsonOptions::new(1);
    options.tol_wanted = 1e-4;
    options.max_iter = 40;
    let engine = shared_engine();
    let metric = DenseMetric::<f32>::new(Rc::clone(&engine));
    let mut op = DenseOperator::new(slots, vec![n], 1, vec![h], None).unwrap();
    let mut solver = DavidsonSolver::new(options, Rc::clone(&engine), &start).unwrap();
    solver.solve(&metric, &mut op, &start).unwrap();
    let result = solver.result();
    assert!(result.all_converged);
    assert_close(result.slots[0].bands[0].value, 0.0, 1e-4, "f32 value");
}

/// Records the active widths of every application of `H`.
struct RecordingOperator {
    inner: DenseOperator<f64>,
    widths: Vec<Vec<usize>>,
}

impl BlockOperator<f64> for RecordingOperator {
    fn apply(
        &mut self,
        psi: &WaveBlock<f64>,
        h: &mut WaveBlock<f64>,
        s: Option<&mut WaveBlock<f64>>,
    ) -> Result<(), EigenError> {
        self.widths.push(psi.n_band.clone());
        self.inner.apply(psi, h, s)
    }
    fn diagonals(
        &self,
        slots: &[KsId],
        h: &mut Tensor<f64>,
        s: Option<&mut Tensor<f64>>,
    ) -> Result<(), EigenError> {
        self.inner.diagonals(slots, h, s)
    }
}

/// `diag(0, 1, ..)` plus a small random Hermitian coupling.
fn dominant_diagonal(n: usize, seed: u64) -> Vec<Complex<f64>> {
    let mut h = hermitian::<f64>(n, seed, 0.0);
    for col in 0..n {
        for row in 0..n {
            h[row + n * col] = c_scale(h[row + n * col], 0.1);
        }
        h[col + n * col] = c_add(h[col + n * col], c_new(col as f64, 0.0));
    }
    h
}

#[test]
fn soft_locked_added_band_does_not_block_the_wanted_band() {
    // The book's test: three states, start in span(e2, e3), weak H13, stronger
    // H12. The added band e3 has the residual |H13| and is locked at once, but
    // the wanted band can reach its tight tolerance only with e3 in the
    // Rayleigh-Ritz step.
    let n = 3usize;
    let (h12, h13) = (0.3, 1e-3);
    let mut h = vec![c_zero::<f64>(); n * n];
    for (i, value) in [3.0, 0.0, 1.0].into_iter().enumerate() {
        h[i + n * i] = c_new(value, 0.0);
    }
    for (row, col, value) in [(0, 1, h12), (0, 2, h13)] {
        h[row + n * col] = c_new(value, 0.0);
        h[col + n * row] = c_new(value, 0.0);
    }
    let slots = vec![KsId { k: 0, spin: 0 }];
    let start = make_start(
        &slots,
        n,
        1,
        2,
        &[vec![unit::<f64>(n, 1), unit::<f64>(n, 2)]],
    );
    let mut options = DavidsonOptions::new(1);
    options.n_added = 1;
    options.tol_wanted = 1e-10;
    options.tol_added = 1e-2;
    let tol_wanted = options.tol_wanted;
    let engine = shared_engine();
    let metric = DenseMetric::<f64>::new(Rc::clone(&engine));
    let mut op = RecordingOperator {
        inner: DenseOperator::new(slots, vec![n], 1, vec![h.clone()], None).unwrap(),
        widths: Vec::new(),
    };
    let mut solver = DavidsonSolver::new(options, Rc::clone(&engine), &start).unwrap();
    solver.solve(&metric, &mut op, &start).unwrap();
    let result = solver.result();
    // The added band was locked in the first step: one correction, not two.
    assert_eq!(op.widths[0], vec![2]);
    assert_eq!(op.widths[1], vec![1]);
    assert!(result.all_converged, "result: {result:?}");

    let reference = dense_generalized_values(&h, None, n);
    let bands = &result.slots[0].bands;
    assert_close(bands[0].value, reference[0], 1e-12, "wanted band");
    assert_close(bands[1].value, reference[1], 1e-2, "added band");
    assert!(bands[0].residual_norm <= tol_wanted);
    assert_eq!((bands[0].identity, bands[1].identity), (0, 1));

    // Without e3 in the subspace the best wanted vector is the lowest one of
    // span(e1, e2). Its residual along e3 cannot be removed and is far above
    // the tolerance, so the checks above fail for a solver that locks hard.
    let mean = 1.5f64;
    let low = mean - (mean * mean + h12 * h12).sqrt();
    let (c1, c2) = (low, h12);
    let blocked = (h13 * c1 / (c1 * c1 + c2 * c2).sqrt()).abs();
    assert!(blocked > 1e4 * tol_wanted, "blocked residual {blocked:e}");
    assert!((low - reference[0]).abs() > 1e-9);
}

#[test]
fn small_correction_next_to_a_large_one_is_not_dropped() {
    // Band 0 starts close to convergence and band 1 far from it, so their
    // corrections differ by about seven orders of magnitude.
    let n = 40usize;
    let h = dominant_diagonal(n, 5);
    let mut values = vec![0.0f64; n];
    let mut vectors = vec![c_zero(); n * n];
    f64::linalg_eigh(n, &h, &mut values, &mut vectors, &mut CpuEngine::serial()).unwrap();
    let mut columns = random_columns::<f64>(n, 2, 17);
    for row in 0..n {
        columns[0][row] = c_add(vectors[row], c_scale(columns[0][row], 1e-8));
    }
    let slots = vec![KsId { k: 0, spin: 0 }];
    let start = make_start(&slots, n, 1, 2, &[columns]);
    let run = |max_iter: usize| {
        let mut options = DavidsonOptions::new(2);
        options.max_iter = max_iter;
        let engine = shared_engine();
        let metric = DenseMetric::<f64>::new(Rc::clone(&engine));
        let mut op = DenseOperator::new(slots.clone(), vec![n], 1, vec![h.clone()], None).unwrap();
        let mut solver = DavidsonSolver::new(options, engine, &start).unwrap();
        solver.solve(&metric, &mut op, &start).unwrap();
        solver.result().clone()
    };
    let first = run(1);
    let small = first.slots[0].bands[0].residual_norm;
    let large = first.slots[0].bands[1].residual_norm;
    assert!(small > 1e-10 && large > 1e6 * small, "{small:e} {large:e}");
    // One correction already reduces the small residual.
    let second = run(2);
    assert!(second.slots[0].bands[0].residual_norm < 0.3 * small);
    let last = run(100);
    assert!(last.all_converged);
    assert_eq!(last.dropped_directions, 0);
    for band in 0..2 {
        assert_close(
            last.slots[0].bands[band].value,
            values[band],
            1e-10,
            "value",
        );
    }
}

#[test]
fn subspace_without_room_for_a_residual_block_is_a_typed_error() {
    let slots = vec![KsId { k: 3, spin: 1 }];
    let build = |n: usize, max_subspace: usize| {
        let start = make_start(&slots, n, 1, 3, &[random_columns::<f64>(n, 3, 1)]);
        let mut options = DavidsonOptions::new(2);
        options.n_added = 1;
        options.max_subspace = Some(max_subspace);
        DavidsonSolver::<f64>::new(options, shared_engine(), &start).err()
    };
    // Added bands count: two blocks of 2 + 1 bands.
    for max_subspace in [2, 3, 5] {
        match build(40, max_subspace) {
            Some(EigenError::SubspaceTooSmall {
                slot,
                max_subspace: got,
                required: 6,
            }) => assert_eq!((slot, got), (slots[0], max_subspace)),
            other => panic!("max_subspace {max_subspace}: {other:?}"),
        }
    }
    assert!(build(40, 6).is_none());
    // The dimension is the limit in a small problem.
    assert!(matches!(
        build(5, 4),
        Some(EigenError::SubspaceTooSmall { required: 5, .. })
    ));
    assert!(build(5, 5).is_none());
}

#[test]
fn larger_slot_converging_first_does_not_disturb_the_smaller_one() {
    for n_spinor in [1usize, 2] {
        for n_g in [[12usize, 9], [9, 12]] {
            let large = if n_g[0] > n_g[1] { 0 } else { 1 };
            let small = 1 - large;
            let slots = vec![KsId { k: 0, spin: 0 }, KsId { k: 1, spin: 0 }];
            let mut matrices = Vec::new();
            let mut start =
                WaveBlock::<f64>::new(slots.clone(), n_g.to_vec(), n_spinor, 2, GSphere::Full);
            let stride = start.n_g_max();
            for slot in 0..2 {
                let rows = n_g[slot] * n_spinor;
                let mut h = dominant_diagonal(rows, 21);
                let mut columns = random_columns::<f64>(rows, 2, 8);
                if slot == large {
                    // Diagonal H with exact start vectors: converged at once.
                    for (idx, value) in h.iter_mut().enumerate() {
                        let (row, col) = (idx % rows, idx / rows);
                        *value = c_new(if row == col { row as f64 } else { 0.0 }, 0.0);
                    }
                    columns = vec![unit(rows, 0), unit(rows, 1)];
                }
                matrices.push(h);
                start.n_band[slot] = 2;
                for (band, column) in columns.iter().enumerate() {
                    for (row, &value) in column.iter().enumerate() {
                        let dst = row % n_g[slot] + stride * (row / n_g[slot]);
                        start.column_mut(slot, band)[dst] = value;
                    }
                }
            }
            let mut options = DavidsonOptions::new(2);
            options.tol_wanted = 1e-9;
            let engine = shared_engine();
            let metric = DenseMetric::<f64>::new(Rc::clone(&engine));
            let mut op = RecordingOperator {
                inner: DenseOperator::new(slots, n_g.to_vec(), n_spinor, matrices.clone(), None)
                    .unwrap(),
                widths: Vec::new(),
            };
            let mut solver = DavidsonSolver::new(options, engine, &start).unwrap();
            solver.solve(&metric, &mut op, &start).unwrap();
            let result = solver.result();
            let what = format!("n_g {n_g:?}, n_spinor {n_spinor}");
            // Only the smaller slot is left after the first step.
            assert_eq!(op.widths[1], vec![2], "{what}");
            assert!(result.all_converged, "{what}: {:?}", result.slots);
            for slot in [small, large] {
                let rows = n_g[slot] * n_spinor;
                let h = &matrices[slot];
                let reference = dense_generalized_values(h, None, rows);
                for band in 0..2 {
                    let value = result.slots[slot].bands[band].value;
                    assert_close(value, reference[band], 1e-10, &what);
                    // Residual and norm of the returned vector itself.
                    let column = result.ritz.column(slot, band);
                    let x: Vec<_> = (0..rows)
                        .map(|row| column[row % n_g[slot] + stride * (row / n_g[slot])])
                        .collect();
                    let (mut norm, mut residual) = (0.0, 0.0);
                    for row in 0..rows {
                        let mut sum = c_scale(x[row], -value);
                        for col in 0..rows {
                            sum = c_add(sum, c_mul(h[row + rows * col], x[col]));
                        }
                        norm += x[row].re * x[row].re + x[row].im * x[row].im;
                        residual += sum.re * sum.re + sum.im * sum.im;
                    }
                    assert_close(norm, 1.0, 1e-10, &what);
                    assert!(residual.sqrt() < 2e-9, "{what}: {residual:e}");
                }
            }
        }
    }
}

#[test]
fn half_sphere_blocks_are_a_typed_error() {
    let n = 4usize;
    let slots = vec![KsId { k: 0, spin: 0 }];
    let mut block = WaveBlock::<f64>::new(slots.clone(), vec![n], 1, 2, GSphere::RealGamma);
    block.n_band[0] = 1;
    block.column_mut(0, 0)[1] = c_new(1.0, 0.0);
    let engine = shared_engine();
    let unsupported = |result: Result<(), EigenError>| {
        assert!(
            matches!(result, Err(EigenError::Unsupported { .. })),
            "{result:?}"
        );
    };
    let options = DavidsonOptions::new(1);
    unsupported(DavidsonSolver::new(options, Rc::clone(&engine), &block).map(|_| ()));
    let metric = DenseMetric::<f64>::new(engine);
    let mut gram = SubspaceBlock::zeros(1, 2, 2);
    unsupported(metric.gram(&block, &block, &mut gram));
    unsupported(metric.norms_sq(&block, &mut Tensor::zeros(vec![2, 1])));
    let mut out = block.clone();
    gram.n_rows[0] = 1;
    gram.n_cols[0] = 1;
    unsupported(metric.rotate(&block, &gram, &mut out));
    let h = dominant_diagonal(n, 3);
    let mut op = DenseOperator::new(slots, vec![n], 1, vec![h], None).unwrap();
    unsupported(op.apply(&block, &mut out, None));
}

#[test]
fn overlap_of_the_operator_is_never_ignored() {
    let n = 6usize;
    let slots = vec![KsId { k: 0, spin: 0 }];
    let start = make_start(&slots, n, 1, 2, &[random_columns::<f64>(n, 2, 4)]);
    for operator_has_s in [true, false] {
        let s = operator_has_s.then(|| vec![spd::<f64>(n, 22, 0.5)]);
        let h = vec![dominant_diagonal(n, 3)];
        let mut op = DenseOperator::new(slots.clone(), vec![n], 1, h, s).unwrap();
        let mut options = DavidsonOptions::new(2);
        options.has_overlap = !operator_has_s;
        let engine = shared_engine();
        let metric = DenseMetric::<f64>::new(Rc::clone(&engine));
        let mut solver = DavidsonSolver::new(options, engine, &start).unwrap();
        let err = solver.solve(&metric, &mut op, &start).unwrap_err();
        assert!(matches!(err, EigenError::InvalidInput { .. }), "{err:?}");
        let mut diag_h = Tensor::zeros(vec![n, 1, 1]);
        let mut diag_s = Tensor::zeros(vec![n, 1, 1]);
        let s_buffer = (!operator_has_s).then_some(&mut diag_s);
        let err = op.diagonals(&slots, &mut diag_h, s_buffer).unwrap_err();
        assert!(matches!(err, EigenError::InvalidInput { .. }), "{err:?}");
    }
}

#[test]
fn one_generalized_slot_does_not_break_the_standard_batches() {
    // Slots 0, 1 and 3 have width 2, slot 2 has width 3; only slot 1 has an
    // overlap that is not the identity.
    let widths = [2usize, 2, 3, 2];
    let metric = DenseMetric::<f64>::new(shared_engine());
    let mut h = SubspaceBlock::<f64>::zeros(4, 3, 3);
    let mut s = SubspaceBlock::<f64>::zeros(4, 3, 3);
    let mut z = SubspaceBlock::<f64>::zeros(4, 3, 3);
    let mut references = Vec::new();
    for (slot, &p) in widths.iter().enumerate() {
        let h_mat = hermitian::<f64>(p, 40 + slot as u64, 0.0);
        let mut s_mat = vec![c_zero(); p * p];
        for i in 0..p {
            s_mat[i + p * i] = c_new(1.0, 0.0);
        }
        if slot == 1 {
            s_mat = spd::<f64>(p, 9, 0.5);
        }
        for block in [&mut h, &mut s, &mut z] {
            block.n_rows[slot] = p;
            block.n_cols[slot] = p;
        }
        for col in 0..p {
            for row in 0..p {
                h.set(slot, row, col, h_mat[row + p * col]);
                s.set(slot, row, col, s_mat[row + p * col]);
            }
        }
        references.push(dense_generalized_values(&h_mat, Some(&s_mat), p));
    }
    let mut e = RitzValues::new(4, 3);
    metric.solve(&h, Some(&s), &mut z, &mut e).unwrap();
    assert_eq!(
        metric.take_solves(),
        vec![
            ProjectedSolve::Standard(vec![0, 3]),
            ProjectedSolve::Generalized(1),
            ProjectedSolve::Standard(vec![2]),
        ]
    );
    for (slot, reference) in references.iter().enumerate() {
        assert_eq!(e.slot_values(slot).len(), widths[slot]);
        for (&value, &want) in e.slot_values(slot).iter().zip(reference) {
            assert_close(value, want, 1e-12, "mixed solve");
        }
    }
}

/// How [`SpoilingMetric`] changes the second Ritz vector of a slot.
#[derive(Clone, Copy)]
enum Spoil {
    /// Add this multiple of the first Ritz vector.
    Tilt(f64),
    /// Replace it by the first Ritz vector.
    Duplicate,
}

/// What [`SpoilingMetric`] saw in one projected solve.
struct SolveRecord {
    h: SubspaceBlock<f64>,
    s: Option<SubspaceBlock<f64>>,
    e: RitzValues,
}

/// The dense metric, except that chosen projected solves return Ritz vectors
/// that are not orthonormal, as an ill-conditioned pencil can. This is the only
/// way for a test to reach a restart with a bad overlap on purpose.
struct SpoilingMetric {
    inner: DenseMetric<f64>,
    spoil: Spoil,
    slots: Vec<usize>,
    calls: Vec<usize>,
    records: RefCell<Vec<SolveRecord>>,
}

impl BlockMetric<f64> for SpoilingMetric {
    fn gram(
        &self,
        a: &WaveBlock<f64>,
        b: &WaveBlock<f64>,
        out: &mut SubspaceBlock<f64>,
    ) -> Result<(), EigenError> {
        self.inner.gram(a, b, out)
    }
    fn solve(
        &self,
        h: &SubspaceBlock<f64>,
        s: Option<&SubspaceBlock<f64>>,
        z: &mut SubspaceBlock<f64>,
        e: &mut RitzValues,
    ) -> Result<(), EigenError> {
        self.inner.solve(h, s, z, e)?;
        let mut records = self.records.borrow_mut();
        if self.calls.contains(&records.len()) {
            for &slot in &self.slots {
                for row in 0..z.n_rows[slot] {
                    let first = z.get(slot, row, 0);
                    let value = match self.spoil {
                        Spoil::Tilt(t) => c_add(z.get(slot, row, 1), c_scale(first, t)),
                        Spoil::Duplicate => first,
                    };
                    z.set(slot, row, 1, value);
                }
            }
        }
        records.push(SolveRecord {
            h: h.clone(),
            s: s.cloned(),
            e: e.clone(),
        });
        Ok(())
    }
    fn rotate(
        &self,
        a: &WaveBlock<f64>,
        z: &SubspaceBlock<f64>,
        x: &mut WaveBlock<f64>,
    ) -> Result<(), EigenError> {
        self.inner.rotate(a, z, x)
    }
    fn norms_sq(&self, a: &WaveBlock<f64>, out: &mut Tensor<f64>) -> Result<(), EigenError> {
        self.inner.norms_sq(a, out)
    }
}

/// Three slots of two bands whose basis is full from the second iteration on,
/// so that each later projected solve follows a restart. Checks the returned
/// pairs against dense diagonalization and that no restart applied `H` again.
fn solve_with_spoiled_restarts(
    has_overlap: bool,
    spoil: Spoil,
    spoiled_slots: &[usize],
    calls: &[usize],
) -> (usize, SpoilingMetric) {
    let n = 12usize;
    let slots: Vec<KsId> = (0..3).map(|k| KsId { k, spin: 0 }).collect();
    let h: Vec<_> = (0..3).map(|k| dominant_diagonal(n, 60 + k)).collect();
    let s: Option<Vec<_>> = has_overlap.then(|| {
        (0..3)
            .map(|k| {
                let mut s = spd::<f64>(n, 70 + k, 0.0);
                for value in &mut s {
                    *value = c_scale(*value, 0.1);
                }
                for i in 0..n {
                    s[i + n * i] = c_add(s[i + n * i], c_new(1.0, 0.0));
                }
                s
            })
            .collect()
    });
    let columns: Vec<_> = (0..3)
        .map(|k| random_columns::<f64>(n, 2, 80 + k))
        .collect();
    let start = make_start(&slots, n, 1, 2, &columns);
    let mut options = DavidsonOptions::new(2);
    options.max_subspace = Some(4);
    options.max_iter = 300;
    options.has_overlap = has_overlap;
    let engine = shared_engine();
    let metric = SpoilingMetric {
        inner: DenseMetric::new(Rc::clone(&engine)),
        spoil,
        slots: spoiled_slots.to_vec(),
        calls: calls.to_vec(),
        records: RefCell::new(Vec::new()),
    };
    let mut op = RecordingOperator {
        inner: DenseOperator::new(slots, vec![n; 3], 1, h.clone(), s.clone()).unwrap(),
        widths: Vec::new(),
    };
    let mut solver = DavidsonSolver::new(options, engine, &start).unwrap();
    solver.solve(&metric, &mut op, &start).unwrap();
    let result = solver.result();
    assert!(result.all_converged, "{:?}", result.slots);
    // One application for the start block and one per expansion block.
    assert_eq!(op.widths.len(), result.iterations);
    assert!(op.widths.iter().flatten().all(|&width| width <= 2));
    for slot in 0..3 {
        let s_mat = s.as_ref().map(|s| s[slot].as_slice());
        let reference = dense_generalized_values(&h[slot], s_mat, n);
        for a in 0..2 {
            let value = result.slots[slot].bands[a].value;
            assert_close(value, reference[a], 1e-9, "value after the restarts");
            for b in 0..2 {
                let (ca, cb) = (result.ritz.column(slot, a), result.ritz.column(slot, b));
                let mut sum = c_zero();
                for i in 0..n {
                    let sb = match s_mat {
                        Some(s) => {
                            (0..n).fold(c_zero(), |acc, j| c_add(acc, c_mul(s[i + n * j], cb[j])))
                        }
                        None => cb[i],
                    };
                    sum = c_add(sum, c_mul(c_conj(ca[i]), sb));
                }
                let want = if a == b { 1.0 } else { 0.0 };
                assert_close(sum.re, want, 1e-8, "overlap of the returned vectors");
                assert_close(sum.im, 0.0, 1e-8, "overlap of the returned vectors");
            }
        }
    }
    (result.dropped_directions, metric)
}

#[test]
fn restart_measures_the_overlap_of_the_retained_vectors() {
    let tilt = 1e-3;
    for has_overlap in [false, true] {
        // The second solve is followed by the first restart.
        let (_, metric) = solve_with_spoiled_restarts(has_overlap, Spoil::Tilt(tilt), &[1], &[1]);
        let records = metric.records.borrow();
        assert_eq!(records[2].h.n_rows, vec![4, 4, 4]);
        let s = records[2].s.as_ref().expect("the overlap was discarded");
        // <phi0|S|phi1> = tilt and <phi0|H|phi1> = tilt * e0 for the spoiled slot.
        let e0 = records[1].e.slot_values(1)[0];
        assert!(e0.abs() > 1e-3, "{e0}");
        assert_close(s.get(1, 0, 1).re, tilt, 1e-10, "retained overlap");
        assert_close(s.get(1, 1, 0).re, tilt, 1e-10, "retained overlap");
        let h = &records[2].h;
        assert_close(h.get(1, 0, 1).re, tilt * e0, 1e-10, "retained H");
        assert_close(h.get(1, 1, 0).re, tilt * e0, 1e-10, "retained H");
        // The retained blocks of the other slots passed the check.
        for slot in [0, 2] {
            for (row, col, want) in [(0, 0, 1.0), (0, 1, 0.0), (1, 0, 0.0), (1, 1, 1.0)] {
                assert_eq!(s.get(slot, row, col), c_new(want, 0.0));
            }
        }
        // Only the spoiled slot leaves the batch, and only for that solve.
        let solves = metric.inner.take_solves();
        assert_eq!(
            solves[..5],
            [
                ProjectedSolve::Standard(vec![0, 1, 2]),
                ProjectedSolve::Standard(vec![0, 1, 2]),
                ProjectedSolve::Standard(vec![0, 2]),
                ProjectedSolve::Generalized(1),
                ProjectedSolve::Standard(vec![0, 1, 2]),
            ]
        );
    }
}

#[test]
fn directions_dropped_in_the_projected_solve_are_counted() {
    for has_overlap in [false, true] {
        // Two slots restart twice with two equal Ritz vectors. Each time the
        // next projected solve drops one direction per slot.
        let (dropped, metric) =
            solve_with_spoiled_restarts(has_overlap, Spoil::Duplicate, &[0, 2], &[1, 3]);
        let records = metric.records.borrow();
        for call in [2, 4] {
            assert_eq!(records[call].e.dropped, vec![1, 0, 1], "call {call}");
        }
        let in_solves: usize = records.iter().flat_map(|r| &r.e.dropped).sum();
        assert_eq!(in_solves, 4);
        assert_eq!(dropped, 4);
        // Without the spoiled restarts nothing is dropped.
        let (dropped, _) = solve_with_spoiled_restarts(has_overlap, Spoil::Duplicate, &[], &[]);
        assert_eq!(dropped, 0);
    }
}
