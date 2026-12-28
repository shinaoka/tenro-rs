use std::convert::Infallible;
use std::error::Error;
use std::fmt;

use tenro_scf_tools::{Anderson, MixerState, MixingConfigError, MixingError, MixingSpace};

/// Plain host vector implementation of [`MixingSpace`] used by the tests.
struct HostSpace {
    metric: Option<Vec<f64>>,
    preconditioner: Option<Vec<f64>>,
}

impl HostSpace {
    fn identity() -> Self {
        Self {
            metric: None,
            preconditioner: None,
        }
    }

    fn diagonal(diagonal: Vec<f64>) -> Self {
        Self {
            metric: None,
            preconditioner: Some(diagonal),
        }
    }

    fn with_metric_and_preconditioner(metric: Vec<f64>, preconditioner: Vec<f64>) -> Self {
        Self {
            metric: Some(metric),
            preconditioner: Some(preconditioner),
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
                for (k, (x, y)) in ai.iter().zip(bj.iter()).enumerate() {
                    let product = x * y;
                    sum += match &self.metric {
                        Some(metric) => metric[k] * product,
                        None => product,
                    };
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

#[derive(Debug)]
struct SpaceFailure;

impl fmt::Display for SpaceFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "injected space failure")
    }
}

impl Error for SpaceFailure {}

/// Host space that fails on the n-th `linear_combination` call.
struct FailingSpace {
    inner: HostSpace,
    fail_at: usize,
    calls: usize,
}

impl MixingSpace for FailingSpace {
    type Vector = Vec<f64>;
    type Error = SpaceFailure;

    fn inner_products(
        &mut self,
        a: &[&Vec<f64>],
        b: &[&Vec<f64>],
        out: &mut [f64],
    ) -> Result<(), Self::Error> {
        match self.inner.inner_products(a, b, out) {
            Ok(()) => Ok(()),
            Err(never) => match never {},
        }
    }

    fn linear_combination(
        &mut self,
        coefficients: &[f64],
        vectors: &[&Vec<f64>],
        out: &mut Vec<f64>,
    ) -> Result<(), Self::Error> {
        self.calls += 1;
        if self.calls == self.fail_at {
            return Err(SpaceFailure);
        }
        match self.inner.linear_combination(coefficients, vectors, out) {
            Ok(()) => Ok(()),
            Err(never) => match never {},
        }
    }

    fn precondition(&mut self, input: &Vec<f64>, output: &mut Vec<f64>) -> Result<(), Self::Error> {
        match self.inner.precondition(input, output) {
            Ok(()) => Ok(()),
            Err(never) => match never {},
        }
    }

    fn zeros_like(&mut self, like: &Vec<f64>) -> Result<Vec<f64>, Self::Error> {
        match self.inner.zeros_like(like) {
            Ok(vector) => Ok(vector),
            Err(never) => match never {},
        }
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

fn vector_bits(vector: &[f64]) -> Vec<u64> {
    vector.iter().map(|value| value.to_bits()).collect()
}

fn option_bits(vector: &Option<Vec<f64>>) -> Option<Vec<u64>> {
    vector.as_deref().map(vector_bits)
}

fn assert_state_equal(left: &MixerState<Vec<f64>>, right: &MixerState<Vec<f64>>) {
    assert_eq!(left.max_history, right.max_history);
    assert_eq!(left.beta.to_bits(), right.beta.to_bits());
    assert_eq!(left.dropped_directions, right.dropped_directions);
    assert_eq!(left.r.len(), right.r.len());
    assert_eq!(vector_bits(&left.r), vector_bits(&right.r));
    assert_eq!(left.q.len(), right.q.len());
    for (a, b) in left.q.iter().zip(right.q.iter()) {
        assert_eq!(vector_bits(a), vector_bits(b));
    }
    for (a, b) in left.dx.iter().zip(right.dx.iter()) {
        assert_eq!(vector_bits(a), vector_bits(b));
    }
    assert_eq!(
        option_bits(&left.previous_input),
        option_bits(&right.previous_input)
    );
    assert_eq!(
        option_bits(&left.previous_residual),
        option_bits(&right.previous_residual)
    );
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
fn preconditioner_and_metric_are_used_with_history() {
    let n = 6;
    let matrix = tridiagonal(n, 0.5, 0.1);
    let b = fixed_rhs(n);
    let mut x = fixed_start(n);
    let metric: Vec<f64> = (0..n).map(|i| 1.0 + 0.5 * i as f64).collect();
    let preconditioner: Vec<f64> = (0..n).map(|i| 1.0 / (1.0 + 0.25 * i as f64)).collect();
    let mut space = HostSpace::with_metric_and_preconditioner(metric, preconditioner);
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
    assert!(mixer.history_len() >= 1);
    assert_eq!(mixer.dropped_directions(), 0);
}

#[test]
fn second_gram_schmidt_pass_keeps_basis_orthonormal() {
    let n = 4;
    let mut space = HostSpace::identity();
    let mut mixer = Anderson::new(4, 0.5).unwrap();
    let x0 = vec![0.0; n];
    let f1 = vec![0.3, -0.7, 1.1, 0.2];
    let mut mixed = vec![0.0; n];
    mixer.mix(&mut space, &x0, &f1, &mut mixed).unwrap();

    let f2 = vec![-0.2, 0.9, 0.4, -0.6];
    mixer.mix(&mut space, &x0, &f2, &mut mixed).unwrap();
    let state = mixer.save();
    assert_eq!(state.q.len(), 1);
    let q0 = state.q[0].clone();

    // dg3 = q0 + delta * p with p orthogonal to q0: the first Gram-Schmidt
    // pass leaves an O(eps / delta) component along q0 that the second pass
    // must remove.
    let delta = 1.0e-8;
    let mut p = vec![0.0; n];
    p[0] = -q0[1];
    p[1] = q0[0];
    let f3: Vec<f64> = (0..n).map(|i| f2[i] + q0[i] + delta * p[i]).collect();
    mixer.mix(&mut space, &x0, &f3, &mut mixed).unwrap();
    let state = mixer.save();
    assert_eq!(state.q.len(), 2);

    let dot: f64 = state.q[0]
        .iter()
        .zip(state.q[1].iter())
        .map(|(a, b)| a * b)
        .sum();
    assert!(dot.abs() < 1e-12, "q basis lost orthogonality: {dot}");
    let norm: f64 = state.q[1].iter().map(|v| v * v).sum::<f64>().sqrt();
    assert!((norm - 1.0).abs() < 1e-12, "q1 norm is {norm}");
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
fn failed_mix_leaves_state_unchanged_and_retry_is_correct() {
    let n = 6;
    let matrix = tridiagonal(n, 0.5, 0.1);
    let b = fixed_rhs(n);
    let mut x = fixed_start(n);
    let mut space = HostSpace::identity();
    let mut mixer = Anderson::new(3, 0.7).unwrap();
    // Four steps fill the history; the next step appends and drops the oldest.
    for _ in 0..4 {
        let y = affine_map(&matrix, &b, &x);
        let mut next = vec![0.0; n];
        mixer.mix(&mut space, &x, &y, &mut next).unwrap();
        x = next;
    }
    assert_eq!(mixer.history_len(), 3);

    let y = affine_map(&matrix, &b, &x);
    let snapshot = mixer.save();
    let mut reference_mixed = vec![0.0; n];
    let reference_report = mixer.mix(&mut space, &x, &y, &mut reference_mixed).unwrap();
    let reference_state = mixer.save();

    let mut fail_at = 1usize;
    loop {
        let mut candidate = Anderson::restore(snapshot.clone());
        let mut failing = FailingSpace {
            inner: HostSpace::identity(),
            fail_at,
            calls: 0,
        };
        let mut mixed = vec![0.0; n];
        match candidate.mix(&mut failing, &x, &y, &mut mixed) {
            Ok(report) => {
                assert_eq!(fail_at, 14, "full-history step should have 13 calls");
                assert_eq!(report, reference_report);
                assert_eq!(vector_bits(&mixed), vector_bits(&reference_mixed));
                break;
            }
            Err(MixingError::Space {
                operation: "linear_combination",
                ..
            }) => {
                assert_state_equal(&candidate.save(), &snapshot);
                let mut retry_mixed = vec![0.0; n];
                let retry_report = candidate.mix(&mut space, &x, &y, &mut retry_mixed).unwrap();
                assert_eq!(retry_report, reference_report, "fail_at={fail_at}");
                assert_eq!(
                    vector_bits(&retry_mixed),
                    vector_bits(&reference_mixed),
                    "fail_at={fail_at}"
                );
                assert_state_equal(&candidate.save(), &reference_state);
                fail_at += 1;
            }
            Err(other) => panic!("unexpected error at fail_at={fail_at}: {other}"),
        }
    }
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

#[test]
fn mixing_error_variants_are_reported() {
    let mut space = HostSpace::identity();
    let mut mixer = Anderson::new(2, 0.5).unwrap();
    let mut mixed = vec![0.0; 2];

    // NonFiniteInnerProduct: a NaN residual poisons the history inner products.
    mixer
        .mix(&mut space, &vec![1.0, 0.0], &vec![2.0, 0.0], &mut mixed)
        .unwrap();
    let error = mixer
        .mix(
            &mut space,
            &vec![f64::NAN, 0.0],
            &vec![0.0, 0.0],
            &mut mixed,
        )
        .unwrap_err();
    assert!(matches!(error, MixingError::NonFiniteInnerProduct { .. }));

    // SingularDirection: a zero diagonal in R is rejected before the solve.
    let singular = MixerState {
        max_history: 2,
        beta: 0.5,
        q: vec![vec![1.0, 0.0]],
        r: vec![0.0],
        dx: vec![vec![1.0, 0.0]],
        previous_input: Some(vec![0.0, 0.0]),
        previous_residual: Some(vec![0.0, 0.0]),
        dropped_directions: 0,
    };
    let mut mixer = Anderson::restore(singular);
    let error = mixer
        .mix(&mut space, &vec![0.0, 0.0], &vec![0.0, 1.0], &mut mixed)
        .unwrap_err();
    assert!(matches!(
        error,
        MixingError::SingularDirection { index: 0, .. }
    ));

    // NonFiniteCoefficient: an underflowing R diagonal makes alpha overflow.
    let tiny = MixerState {
        max_history: 2,
        beta: 0.5,
        q: vec![vec![1.0, 0.0]],
        r: vec![5.0e-324],
        dx: vec![vec![1.0, 0.0]],
        previous_input: Some(vec![0.0, 0.0]),
        previous_residual: Some(vec![0.5, 0.0]),
        dropped_directions: 0,
    };
    let mut mixer = Anderson::restore(tiny);
    let error = mixer
        .mix(&mut space, &vec![0.0, 0.0], &vec![1.0, 2.0], &mut mixed)
        .unwrap_err();
    assert!(matches!(error, MixingError::NonFiniteCoefficient { .. }));
}
