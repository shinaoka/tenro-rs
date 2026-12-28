use tenro_atomdata::{
    MAX_HARMONIC_L, RotationError, real_harmonics, rotation_matrices, rotation_matrix,
};

fn mat_mul3(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            for k in 0..3 {
                out[i][j] += a[i][k] * b[k][j];
            }
        }
    }
    out
}

fn transpose3(a: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = a[j][i];
        }
    }
    out
}

fn apply3(a: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        a[0][0] * v[0] + a[0][1] * v[1] + a[0][2] * v[2],
        a[1][0] * v[0] + a[1][1] * v[1] + a[1][2] * v[2],
        a[2][0] * v[0] + a[2][1] * v[1] + a[2][2] * v[2],
    ]
}

fn rz(angle: f64) -> [[f64; 3]; 3] {
    let (s, c) = angle.sin_cos();
    [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
}

fn ry(angle: f64) -> [[f64; 3]; 3] {
    let (s, c) = angle.sin_cos();
    [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]]
}

fn proper_rotation() -> [[f64; 3]; 3] {
    mat_mul3(mat_mul3(rz(0.3), ry(-0.4)), rz(0.7))
}

fn reflection() -> [[f64; 3]; 3] {
    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]]
}

fn random_units(n: usize) -> Vec<[f64; 3]> {
    let mut state = 0x2545_F491_4F6C_DD1Du64;
    let mut next = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
    };
    let mut points = Vec::new();
    while points.len() < n {
        let p = [next(), next(), next()];
        let r2 = p[0] * p[0] + p[1] * p[1] + p[2] * p[2];
        if r2 > 0.1 && r2 < 1.0 {
            let r = r2.sqrt();
            points.push([p[0] / r, p[1] / r, p[2] / r]);
        }
    }
    points
}

fn max_orthogonality_residual(matrix: &[f64], n: usize) -> f64 {
    let mut worst = 0.0_f64;
    for i in 0..n {
        for j in 0..n {
            let mut dot = 0.0;
            for k in 0..n {
                dot += matrix[i * n + k] * matrix[j * n + k];
            }
            let expected = if i == j { 1.0 } else { 0.0 };
            worst = worst.max((dot - expected).abs());
        }
    }
    worst
}

fn mat_mul_col_major(a: &[f64], b: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![0.0; n * n];
    for col in 0..n {
        for row in 0..n {
            let mut sum = 0.0;
            for k in 0..n {
                sum += a[k * n + row] * b[col * n + k];
            }
            out[col * n + row] = sum;
        }
    }
    out
}

#[test]
fn proper_and_improper_matrices_are_orthogonal_and_act_on_harmonics() {
    let proper = proper_rotation();
    let improper = reflection();
    let points = random_units(4);
    for l in 0..=MAX_HARMONIC_L {
        for rotation in [proper, improper] {
            let matrix = rotation_matrix(l, rotation).unwrap();
            let n = 2 * l + 1;
            assert_eq!(matrix.len(), n * n);
            let residual = max_orthogonality_residual(&matrix, n);
            assert!(
                residual < 1e-12,
                "l={l} orthogonality residual {residual:e}"
            );
            for &point in &points {
                let rotated = apply3(rotation, point);
                let lhs = real_harmonics(l, rotated).unwrap();
                let base = real_harmonics(l, point).unwrap();
                for mu in 0..n {
                    let mut rhs = 0.0;
                    for nu in 0..n {
                        rhs += matrix[nu * n + mu] * base[nu];
                    }
                    let diff = (lhs[mu] - rhs).abs();
                    assert!(diff < 1e-12, "l={l} mu={mu} action residual {diff:e}");
                }
            }
        }
        let negated_proper = proper.map(|row| row.map(|value| -value));
        let proper_matrix = rotation_matrix(l, proper).unwrap();
        let improper_matrix = rotation_matrix(l, negated_proper).unwrap();
        let sign = if l % 2 == 0 { 1.0 } else { -1.0 };
        for (a, b) in proper_matrix.iter().zip(&improper_matrix) {
            assert!((sign * a - b).abs() < 1e-12);
        }
    }
}

#[test]
fn matrices_compose_and_invert_by_transpose() {
    let r1 = proper_rotation();
    let r2 = mat_mul3(rz(-1.1), ry(0.8));
    let product = mat_mul3(r1, r2);
    let r2_improper = mat_mul3(reflection(), r2);
    for l in 0..=MAX_HARMONIC_L {
        let n = 2 * l + 1;
        let d1 = rotation_matrix(l, r1).unwrap();
        let d2 = rotation_matrix(l, r2).unwrap();
        let d_product = rotation_matrix(l, product).unwrap();
        let composed = mat_mul_col_major(&d1, &d2, n);
        let mut worst = 0.0_f64;
        for (a, b) in d_product.iter().zip(&composed) {
            worst = worst.max((a - b).abs());
        }
        assert!(worst < 1e-12, "l={l} composition residual {worst:e}");

        let d_improper = rotation_matrix(l, r2_improper).unwrap();
        let d_reflection = rotation_matrix(l, reflection()).unwrap();
        let composed_improper = mat_mul_col_major(&d_reflection, &d2, n);
        let mut worst_improper = 0.0_f64;
        for (a, b) in d_improper.iter().zip(&composed_improper) {
            worst_improper = worst_improper.max((a - b).abs());
        }
        assert!(
            worst_improper < 1e-12,
            "l={l} improper composition residual {worst_improper:e}"
        );

        let inverse = rotation_matrix(l, transpose3(r1)).unwrap();
        let identity = mat_mul_col_major(&d1, &inverse, n);
        for i in 0..n {
            for j in 0..n {
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!((identity[j * n + i] - expected).abs() < 1e-12);
            }
        }
    }
}

#[test]
fn matrices_for_all_shells_and_errors() {
    let inversion = [[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]];
    let matrices = rotation_matrices(MAX_HARMONIC_L, inversion).unwrap();
    assert_eq!(matrices.len(), MAX_HARMONIC_L + 1);
    for (l, matrix) in matrices.iter().enumerate() {
        let n = 2 * l + 1;
        let sign = if l % 2 == 0 { 1.0 } else { -1.0 };
        for col in 0..n {
            for row in 0..n {
                let expected = if row == col { sign } else { 0.0 };
                assert!((matrix[col * n + row] - expected).abs() < 1e-13);
            }
        }
    }
    assert!(matches!(
        rotation_matrix(9, inversion),
        Err(RotationError::UnsupportedL { l: 9, max: 8 })
    ));
    assert!(matches!(
        rotation_matrix(1, [[1.0, 0.0, 0.0], [0.0, f64::NAN, 0.0], [0.0, 0.0, 1.0]]),
        Err(RotationError::NonFiniteMatrix { row: 1, column: 1 })
    ));
    assert!(matches!(
        rotation_matrix(1, [[2.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
        Err(RotationError::NotOrthogonal { .. })
    ));
    let mut slightly_off = proper_rotation();
    slightly_off[0][0] += 1.0e-8;
    assert!(matches!(
        rotation_matrix(1, slightly_off),
        Err(RotationError::NotOrthogonal { .. })
    ));
}
