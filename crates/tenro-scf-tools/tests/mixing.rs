use std::convert::Infallible;

use tenro_scf_tools::{Anderson, MixingConfigError, MixingSpace};

/// Plain host vector implementation of [`MixingSpace`] used by the tests.
struct HostSpace {
    preconditioner: Option<Vec<f64>>,
}

impl HostSpace {
    fn identity() -> Self {
        Self {
            preconditioner: None,
        }
    }

    fn diagonal(diagonal: Vec<f64>) -> Self {
        Self {
            preconditioner: Some(diagonal),
        }
    }
}

impl MixingSpace for HostSpace {
    type Vector = Vec<f64>;
    type Error = Infallible;

    fn inner_products(
        &mut self,
        a: &[&Vec<f64>],
        b: &[&Vec<f64>],
        out: &mut [f64],
    ) -> Result<(), Self::Error> {
        assert_eq!(out.len(), a.len() * b.len());
        for (i, ai) in a.iter().enumerate() {
            for (j, bj) in b.iter().enumerate() {
                assert_eq!(ai.len(), bj.len());
                let mut sum = 0.0;
                for (x, y) in ai.iter().zip(bj.iter()) {
                    sum += x * y;
                }
                out[i * b.len() + j] = sum;
            }
        }
        Ok(())
    }

    fn linear_combination(
        &mut self,
        coefficients: &[f64],
        vectors: &[&Vec<f64>],
        out: &mut Vec<f64>,
    ) -> Result<(), Self::Error> {
        assert_eq!(coefficients.len(), vectors.len());
        if let Some(first) = vectors.first() {
            assert_eq!(out.len(), first.len());
        }
        out.fill(0.0);
        for (coefficient, vector) in coefficients.iter().zip(vectors.iter()) {
            for (slot, value) in out.iter_mut().zip(vector.iter()) {
                *slot += coefficient * value;
            }
        }
        Ok(())
    }

    fn precondition(&mut self, input: &Vec<f64>, output: &mut Vec<f64>) -> Result<(), Self::Error> {
        assert_eq!(input.len(), output.len());
        match &self.preconditioner {
            Some(diagonal) => {
                assert_eq!(diagonal.len(), input.len());
                for ((out, value), weight) in
                    output.iter_mut().zip(input.iter()).zip(diagonal.iter())
                {
                    *out = weight * value;
                }
            }
            None => output.copy_from_slice(input),
        }
        Ok(())
    }

    fn zeros_like(&mut self, like: &Vec<f64>) -> Result<Vec<f64>, Self::Error> {
        Ok(vec![0.0; like.len()])
    }
}

fn matrix_vector(matrix: &[Vec<f64>], vector: &[f64]) -> Vec<f64> {
    matrix
        .iter()
        .map(|row| row.iter().zip(vector.iter()).map(|(a, b)| a * b).sum())
        .collect()
}

/// Fixed-point map F(x) = A x + b of a regular linear problem.
fn affine_map(matrix: &[Vec<f64>], b: &[f64], x: &[f64]) -> Vec<f64> {
    let mut out = matrix_vector(matrix, x);
    for (slot, value) in out.iter_mut().zip(b.iter()) {
        *slot += value;
    }
    out
}

fn residual_norm(matrix: &[Vec<f64>], b: &[f64], x: &[f64]) -> f64 {
    let y = affine_map(matrix, b, x);
    y.iter()
        .zip(x.iter())
        .map(|(y_i, x_i)| (y_i - x_i) * (y_i - x_i))
        .sum::<f64>()
        .sqrt()
}

/// Symmetric tridiagonal A with diagonal `diag` and off-diagonal `off`.
fn tridiagonal(n: usize, diag: f64, off: f64) -> Vec<Vec<f64>> {
    let mut matrix = vec![vec![0.0; n]; n];
    for i in 0..n {
        matrix[i][i] = diag;
        if i + 1 < n {
            matrix[i][i + 1] = off;
            matrix[i + 1][i] = off;
        }
    }
    matrix
}

fn fixed_rhs(n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| ((i as f64 + 1.0) * 0.37).sin() + 0.1 * (i as f64 + 1.0))
        .collect()
}

fn fixed_start(n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| ((i as f64 + 1.0) * 0.71).cos() - 0.05 * (i as f64))
        .collect()
}

#[test]
fn first_step_applies_damping_and_preconditioner() {
    let mut space = HostSpace::diagonal(vec![2.0, 3.0, 4.0]);
    let mut mixer = Anderson::new(4, 0.5).unwrap();
    let x = vec![1.0, 2.0, 3.0];
    let y = vec![1.5, 1.0, 4.0];
    let mut mixed = vec![0.0; 3];
    let report = mixer.mix(&mut space, &x, &y, &mut mixed).unwrap();
    assert_eq!(report.history_len, 0);
    assert!(!report.new_direction_dropped);
    // mixed = x + beta * P * (y - x)
    let expected = [
        1.0 + 0.5 * 2.0 * (1.5 - 1.0),
        2.0 + 0.5 * 3.0 * (1.0 - 2.0),
        3.0 + 0.5 * 4.0 * (4.0 - 3.0),
    ];
    for (got, want) in mixed.iter().zip(expected) {
        assert!((got - want).abs() < 1e-15, "{got} != {want}");
    }
}

#[test]
fn regular_linear_problem_terminates_within_n_plus_one_steps() {
    let n = 6;
    let matrix = tridiagonal(n, 0.5, 0.1);
    let b = fixed_rhs(n);
    let mut x = fixed_start(n);
    let mut space = HostSpace::identity();
    let mut mixer = Anderson::new(n, 0.7).unwrap();
    let tolerance = 1.0e-10;
    let mut steps = 0usize;
    for _ in 0..=n {
        let y = affine_map(&matrix, &b, &x);
        let mut next = vec![0.0; n];
        mixer.mix(&mut space, &x, &y, &mut next).unwrap();
        x = next;
        steps += 1;
        if residual_norm(&matrix, &b, &x) < tolerance {
            break;
        }
    }
    let residual = residual_norm(&matrix, &b, &x);
    assert!(
        residual < tolerance,
        "residual {residual} after {steps} steps (limit {})",
        n + 1
    );
    assert!(steps <= n + 1, "took {steps} steps");
    assert_eq!(
        mixer.dropped_directions(),
        0,
        "a regular problem must not drop directions"
    );
}

#[test]
fn bounded_history_still_converges_to_tolerance() {
    let n = 10;
    let matrix = tridiagonal(n, 0.5, 0.1);
    let b = fixed_rhs(n);
    let mut x = fixed_start(n);
    let mut space = HostSpace::identity();
    let mut mixer = Anderson::new(3, 0.7).unwrap();
    let tolerance = 1.0e-10;
    let mut steps = 0usize;
    for _ in 0..400 {
        let y = affine_map(&matrix, &b, &x);
        let mut next = vec![0.0; n];
        mixer.mix(&mut space, &x, &y, &mut next).unwrap();
        x = next;
        steps += 1;
        if residual_norm(&matrix, &b, &x) < tolerance {
            break;
        }
    }
    let residual = residual_norm(&matrix, &b, &x);
    assert!(
        residual < tolerance,
        "residual {residual} after {steps} steps"
    );
    assert!(mixer.history_len() <= 3);
}

#[test]
fn nearly_dependent_directions_are_dropped_and_residual_converges() {
    let n = 6;
    let mut matrix = vec![vec![0.0; n]; n];
    for i in 0..n {
        matrix[i][i] = 0.5 + 1.0e-12 * (i as f64 + 1.0);
        if i + 1 < n {
            matrix[i][i + 1] = 1.0e-12;
            matrix[i + 1][i] = 1.0e-12;
        }
    }
    let b = fixed_rhs(n);
    let mut x = fixed_start(n);
    let mut space = HostSpace::identity();
    let mut mixer = Anderson::new(4, 0.7).unwrap();
    let tolerance = 1.0e-13;
    let mut steps = 0usize;
    for _ in 0..200 {
        let y = affine_map(&matrix, &b, &x);
        let mut next = vec![0.0; n];
        mixer.mix(&mut space, &x, &y, &mut next).unwrap();
        x = next;
        steps += 1;
        if residual_norm(&matrix, &b, &x) < tolerance {
            break;
        }
    }
    let residual = residual_norm(&matrix, &b, &x);
    assert!(
        residual < tolerance,
        "residual {residual} after {steps} steps"
    );
    assert!(
        mixer.dropped_directions() > 0,
        "the nearly dependent directions must exercise the drop path"
    );
}

#[test]
fn saved_and_restored_runs_are_bitwise_equal() {
    let n = 8;
    let matrix = tridiagonal(n, 0.45, 0.08);
    let b = fixed_rhs(n);
    let total_steps = 30;
    let save_at = 13;
    let mut space = HostSpace::identity();

    let mut x = fixed_start(n);
    let mut mixer = Anderson::new(4, 0.7).unwrap();
    let mut saved = None;
    let mut trace = Vec::new();
    for step in 0..total_steps {
        if step == save_at {
            saved = Some((x.clone(), mixer.save()));
        }
        let y = affine_map(&matrix, &b, &x);
        let mut next = vec![0.0; n];
        mixer.mix(&mut space, &x, &y, &mut next).unwrap();
        x = next;
        if step >= save_at {
            trace.push(x.iter().map(|value| value.to_bits()).collect::<Vec<u64>>());
        }
    }

    let (saved_x, saved_state) = saved.expect("saved state");
    assert_eq!(mixer.history_len(), 4);
    let mut restored_x = saved_x;
    let mut restored = Anderson::restore(saved_state);
    for step in save_at..total_steps {
        let y = affine_map(&matrix, &b, &restored_x);
        let mut next = vec![0.0; n];
        restored
            .mix(&mut space, &restored_x, &y, &mut next)
            .unwrap();
        restored_x = next;
        let restored_bits: Vec<u64> = restored_x.iter().map(|value| value.to_bits()).collect();
        assert_eq!(restored_bits, trace[step - save_at]);
    }

    assert_eq!(restored.dropped_directions(), mixer.dropped_directions());
}

#[test]
fn configuration_is_validated() {
    assert!(matches!(
        Anderson::<Vec<f64>>::new(0, 0.7),
        Err(MixingConfigError::ZeroHistory)
    ));
    assert!(matches!(
        Anderson::<Vec<f64>>::new(4, 0.0),
        Err(MixingConfigError::InvalidBeta { .. })
    ));
    assert!(matches!(
        Anderson::<Vec<f64>>::new(4, f64::NAN),
        Err(MixingConfigError::InvalidBeta { .. })
    ));
}
