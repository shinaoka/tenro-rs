use num_complex::Complex64;
use tenro_bench_hpsi::{HpsiError, SubspaceConfig, SubspacePlan};

fn sample_matrix(n: usize, seed: u64) -> Vec<Complex64> {
    let mut data = vec![Complex64::new(0.0, 0.0); n * n];
    for col in 0..n {
        for row in 0..n {
            let raw = tenro_bench_fft::synthetic_coeff([row as i32, col as i32, 0], 0, seed);
            data[row + n * col] = raw;
        }
    }
    data
}

fn hermitian(n: usize, seed: u64, shift: f64) -> Vec<Complex64> {
    let raw = sample_matrix(n, seed);
    let mut h = vec![Complex64::new(0.0, 0.0); n * n];
    for col in 0..n {
        for row in 0..n {
            let a = raw[row + n * col];
            let b = raw[col + n * row].conj();
            h[row + n * col] = (a + b) * 0.5;
        }
        h[col + n * col] += Complex64::new(shift, 0.0);
    }
    h
}

fn spd(n: usize, seed: u64) -> Vec<Complex64> {
    let a = sample_matrix(n, seed);
    let mut s = vec![Complex64::new(0.0, 0.0); n * n];
    for col in 0..n {
        for row in 0..n {
            let mut sum = Complex64::new(0.0, 0.0);
            for k in 0..n {
                sum += a[row + n * k] * a[col + n * k].conj();
            }
            s[row + n * col] =
                sum / (n as f64) + Complex64::new(if row == col { 2.0 } else { 0.0 }, 0.0);
        }
    }
    s
}

fn matmul(
    a: &[Complex64],
    b: &[Complex64],
    rows: usize,
    mid: usize,
    cols: usize,
) -> Vec<Complex64> {
    let mut out = vec![Complex64::new(0.0, 0.0); rows * cols];
    for col in 0..cols {
        for row in 0..rows {
            let mut sum = Complex64::new(0.0, 0.0);
            for k in 0..mid {
                sum += a[row + rows * k] * b[k + mid * col];
            }
            out[row + rows * col] = sum;
        }
    }
    out
}

fn adjoint(a: &[Complex64], rows: usize, cols: usize) -> Vec<Complex64> {
    let mut out = vec![Complex64::new(0.0, 0.0); cols * rows];
    for col in 0..cols {
        for row in 0..rows {
            out[col + cols * row] = a[row + rows * col].conj();
        }
    }
    out
}

fn max_abs(a: &[Complex64]) -> f64 {
    a.iter().map(|z| z.norm()).fold(0.0, f64::max)
}

fn solve_complex(
    mut a: Vec<Complex64>,
    mut b: Vec<Complex64>,
    n: usize,
    nrhs: usize,
) -> Vec<Complex64> {
    // Gaussian elimination with partial pivoting; test reference only.
    for col in 0..n {
        let mut pivot = col;
        let mut best = a[col + n * col].norm();
        for row in (col + 1)..n {
            let val = a[row + n * col].norm();
            if val > best {
                best = val;
                pivot = row;
            }
        }
        assert!(best > 1e-14, "singular test system");
        if pivot != col {
            for k in 0..n {
                a.swap(col + n * k, pivot + n * k);
            }
            for k in 0..nrhs {
                b.swap(col + n * k, pivot + n * k);
            }
        }
        let diag = a[col + n * col];
        for row in (col + 1)..n {
            let factor = a[row + n * col] / diag;
            for k in col..n {
                let v = a[col + n * k];
                a[row + n * k] -= factor * v;
            }
            for k in 0..nrhs {
                let v = b[col + n * k];
                b[row + n * k] -= factor * v;
            }
        }
    }
    for col in (0..n).rev() {
        let diag = a[col + n * col];
        for row in 0..col {
            let factor = a[row + n * col] / diag;
            for k in 0..nrhs {
                let v = b[col + n * k];
                b[row + n * k] -= factor * v;
            }
        }
    }
    for k in 0..nrhs {
        for row in 0..n {
            b[row + n * k] /= a[row + n * row];
        }
    }
    b
}

#[allow(clippy::too_many_arguments)]
fn check_step(
    plan: &mut SubspacePlan,
    n_g: usize,
    x: &[Complex64],
    h: &[Complex64],
    s: &[Complex64],
    m: usize,
    expected_kept: usize,
    span_cols: usize,
) {
    let hx = matmul(h, x, n_g, n_g, m);
    let sx = matmul(s, x, n_g, n_g, m);
    let mut x_out = vec![Complex64::new(0.0, 0.0); n_g * m];
    let step = plan.step(x, &hx, &sx, &mut x_out, m).unwrap();
    assert_eq!(step.n_in, m);
    assert_eq!(step.n_kept, expected_kept);
    let kept = step.n_kept;
    let x_out = &x_out[..n_g * kept];
    let evals = plan.ritz_values(step).to_vec();
    assert!(evals.windows(2).all(|w| w[0] <= w[1] + 1e-10));

    // X_out† S X_out = I.
    let sx_out = matmul(s, x_out, n_g, n_g, kept);
    let gram = matmul(&adjoint(x_out, n_g, kept), &sx_out, kept, n_g, kept);
    for col in 0..kept {
        for row in 0..kept {
            let want = if row == col { 1.0 } else { 0.0 };
            let got = gram[row + kept * col];
            assert!(
                (got - Complex64::new(want, 0.0)).norm() < 1e-10,
                "orthonormality ({row},{col}) = {got:?}"
            );
        }
    }

    // Projected Hamiltonian in the rotated basis is diagonal with `evals`.
    let hx_out = matmul(h, x_out, n_g, n_g, kept);
    let projected_h = matmul(&adjoint(x_out, n_g, kept), &hx_out, kept, n_g, kept);
    for col in 0..kept {
        for row in 0..kept {
            let want = if row == col { evals[col] } else { 0.0 };
            let got = projected_h[row + kept * col];
            assert!(
                (got - Complex64::new(want, 0.0)).norm() < 1e-10,
                "projected H ({row},{col}) = {got:?}, want {want}"
            );
        }
    }

    // X_out stays in the span of the first `span_cols` columns of X.
    let mut basis = vec![Complex64::new(0.0, 0.0); n_g * span_cols];
    for col in 0..span_cols {
        for row in 0..n_g {
            basis[row + n_g * col] = x[row + n_g * col];
        }
    }
    let gram_b = matmul(
        &adjoint(&basis, n_g, span_cols),
        &basis,
        span_cols,
        n_g,
        span_cols,
    );
    let rhs = matmul(
        &adjoint(&basis, n_g, span_cols),
        x_out,
        span_cols,
        n_g,
        kept,
    );
    let coeff = solve_complex(gram_b, rhs, span_cols, kept);
    let reconstructed = matmul(&basis, &coeff, n_g, span_cols, kept);
    let scale = max_abs(x_out).max(1.0);
    let span_err = max_abs(
        &reconstructed
            .iter()
            .zip(x_out.iter())
            .map(|(a, b)| *a - *b)
            .collect::<Vec<_>>(),
    ) / scale;
    assert!(
        span_err < 1e-10,
        "rotated block left the subspace: {span_err:.3e}"
    );
}

#[test]
fn subspace_step_matches_rayleigh_ritz_at_changing_sizes() {
    let n_g = 10;
    let max_cols = 6;
    let s = spd(n_g, 101);
    let h = hermitian(n_g, 202, 0.0);
    let x_full = sample_matrix(n_g, 303);
    let mut plan = SubspacePlan::new(n_g, max_cols, SubspaceConfig::default()).unwrap();
    for m in [3usize, 6, 4, 5, 2, 6] {
        let mut x = vec![Complex64::new(0.0, 0.0); n_g * m];
        for col in 0..m {
            for row in 0..n_g {
                x[row + n_g * col] = x_full[row + n_g * col];
            }
        }
        check_step(&mut plan, n_g, &x, &h, &s, m, m, m);
    }
}

#[test]
fn subspace_step_drops_lost_rank_columns() {
    let n_g = 8;
    let max_cols = 4;
    let s = spd(n_g, 404);
    let h = hermitian(n_g, 505, 0.0);
    let base = sample_matrix(n_g, 606);
    let m = 4;
    // Columns 0, 1, 2, and column 3 = column 0 + column 1 (linearly dependent).
    let mut x = vec![Complex64::new(0.0, 0.0); n_g * m];
    for row in 0..n_g {
        x[row] = base[row];
        x[row + n_g] = base[row + n_g];
        x[row + 2 * n_g] = base[row + 2 * n_g];
        x[row + 3 * n_g] = base[row] + base[row + n_g];
    }
    let mut plan = SubspacePlan::new(n_g, max_cols, SubspaceConfig::default()).unwrap();
    check_step(&mut plan, n_g, &x, &h, &s, m, 3, 3);

    // Two identical columns: rank 1.
    let mut x_dup = vec![Complex64::new(0.0, 0.0); n_g * 2];
    x_dup[..n_g].copy_from_slice(&base[..n_g]);
    x_dup[n_g..2 * n_g].copy_from_slice(&base[..n_g]);
    check_step(&mut plan, n_g, &x_dup, &h, &s, 2, 1, 1);

    // Zero block: all rank lost.
    let x_zero = vec![Complex64::new(0.0, 0.0); n_g * 2];
    let hx_zero = vec![Complex64::new(0.0, 0.0); n_g * 2];
    let sx_zero = vec![Complex64::new(0.0, 0.0); n_g * 2];
    let mut out = vec![Complex64::new(0.0, 0.0); n_g * 2];
    let err = plan
        .step(&x_zero, &hx_zero, &sx_zero, &mut out, 2)
        .unwrap_err();
    assert!(matches!(err, HpsiError::SubspaceLostRank { n_cols: 2 }));
}

#[test]
fn subspace_step_rejects_negative_overlap_eigenvalue() {
    let n_g = 4;
    let max_cols = 4;
    let h = hermitian(n_g, 707, 0.0);
    let mut s = vec![Complex64::new(0.0, 0.0); n_g * n_g];
    for i in 0..3 {
        s[i + n_g * i] = Complex64::new(1.0, 0.0);
    }
    s[3 + n_g * 3] = Complex64::new(-1.0, 0.0);
    let mut x = vec![Complex64::new(0.0, 0.0); n_g * n_g];
    for i in 0..n_g {
        x[i + n_g * i] = Complex64::new(1.0, 0.0);
    }
    let hx = matmul(&h, &x, n_g, n_g, n_g);
    let sx = matmul(&s, &x, n_g, n_g, n_g);
    let mut out = vec![Complex64::new(0.0, 0.0); n_g * n_g];
    let mut plan = SubspacePlan::new(n_g, max_cols, SubspaceConfig::default()).unwrap();
    let err = plan.step(&x, &hx, &sx, &mut out, n_g).unwrap_err();
    assert!(
        matches!(err, HpsiError::SubspaceNegativeOverlap { .. }),
        "expected negative-overlap error, got {err:?}"
    );
}

#[test]
fn subspace_step_near_rank_cutoff_keeps_column_with_eps_over_w_error() {
    let n_g = 4;
    let max_cols = 4;
    let h = hermitian(n_g, 808, 0.0);
    let s = vec![
        Complex64::new(1.0, 0.0),
        Complex64::new(0.0, 0.0),
        Complex64::new(0.0, 0.0),
        Complex64::new(0.0, 0.0),
        Complex64::new(0.0, 0.0),
        Complex64::new(1.0, 0.0),
        Complex64::new(0.0, 0.0),
        Complex64::new(0.0, 0.0),
        Complex64::new(0.0, 0.0),
        Complex64::new(0.0, 0.0),
        Complex64::new(1.0, 0.0),
        Complex64::new(0.0, 0.0),
        Complex64::new(0.0, 0.0),
        Complex64::new(0.0, 0.0),
        Complex64::new(0.0, 0.0),
        Complex64::new(1.0, 0.0),
    ];
    let mut plan = SubspacePlan::new(n_g, max_cols, SubspaceConfig::default()).unwrap();

    // Column 3 = e0 + delta e3: the overlap Gram has eigenvalues ~2, 1, 1 and
    // delta^2 / 2, so the relative smallest eigenvalue is w ~ delta^2 / 4.
    let delta = 2.0e-5;
    let mut x = vec![Complex64::new(0.0, 0.0); n_g * n_g];
    for i in 0..n_g {
        x[i + n_g * i] = Complex64::new(1.0, 0.0);
    }
    x[n_g * 3] = Complex64::new(1.0, 0.0);
    x[3 + n_g * 3] = Complex64::new(delta, 0.0);
    let hx = matmul(&h, &x, n_g, n_g, n_g);
    let sx = matmul(&s, &x, n_g, n_g, n_g);
    let mut out = vec![Complex64::new(0.0, 0.0); n_g * n_g];
    let step = plan.step(&x, &hx, &sx, &mut out, n_g).unwrap();
    assert_eq!(step.n_kept, 4);
    let gram = matmul(&adjoint(&out, n_g, 4), &out, 4, n_g, 4);
    let mut orth_err = 0.0f64;
    for col in 0..4 {
        for row in 0..4 {
            let want = if row == col { 1.0 } else { 0.0 };
            orth_err = orth_err.max((gram[row + 4 * col] - Complex64::new(want, 0.0)).norm());
        }
    }
    let w = delta * delta / 4.0;
    let bound = 100.0 * f64::EPSILON / w;
    assert!(
        orth_err <= bound,
        "near-cutoff orthonormality error {orth_err:.3e} exceeds O(eps/w) bound {bound:.3e} (w={w:.3e})"
    );

    // Just below the cutoff the nearly dependent column is dropped.
    let delta = 1.0e-7;
    let mut x_below = vec![Complex64::new(0.0, 0.0); n_g * n_g];
    for i in 0..n_g {
        x_below[i + n_g * i] = Complex64::new(1.0, 0.0);
    }
    x_below[n_g * 3] = Complex64::new(1.0, 0.0);
    x_below[3 + n_g * 3] = Complex64::new(delta, 0.0);
    let hx_below = matmul(&h, &x_below, n_g, n_g, n_g);
    let sx_below = matmul(&s, &x_below, n_g, n_g, n_g);
    let step_below = plan
        .step(&x_below, &hx_below, &sx_below, &mut out, n_g)
        .unwrap();
    assert_eq!(step_below.n_kept, 3);
}
