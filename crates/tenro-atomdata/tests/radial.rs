use tenro_atomdata::{CubicSpline, RadialGrid, RadialGridError, SplineError};

fn assert_close(actual: f64, expected: f64, tol: f64, what: &str) {
    let diff = (actual - expected).abs();
    assert!(
        diff <= tol,
        "{what}: actual {actual:.17e}, expected {expected:.17e}, diff {diff:.3e} > {tol:.3e}"
    );
}

#[test]
fn grid_validation_is_typed() {
    assert!(matches!(
        RadialGrid::new(vec![1.0], vec![1.0]),
        Err(RadialGridError::TooFewPoints { len: 1 })
    ));
    assert!(matches!(
        RadialGrid::new(vec![0.0, 1.0], vec![1.0]),
        Err(RadialGridError::LengthMismatch { r: 2, dr_di: 1 })
    ));
    assert!(matches!(
        RadialGrid::new(vec![-1.0, 1.0], vec![1.0, 1.0]),
        Err(RadialGridError::NegativeRadius { index: 0, .. })
    ));
    assert!(matches!(
        RadialGrid::new(vec![0.0, 1.0, 1.0], vec![1.0, 1.0, 1.0]),
        Err(RadialGridError::NonIncreasingRadius { index: 2, .. })
    ));
    assert!(matches!(
        RadialGrid::new(vec![0.0, 1.0], vec![1.0, -1.0]),
        Err(RadialGridError::NegativeDrDi { index: 1, .. })
    ));
    assert!(matches!(
        RadialGrid::new(vec![0.0, 1.0], vec![0.0, 0.0]),
        Err(RadialGridError::ZeroDrDi)
    ));
    let grid = RadialGrid::new(vec![0.0, 1.0], vec![0.0, 1.0]).unwrap();
    assert_eq!(grid.first(), 0.0);
    assert_eq!(grid.last(), 1.0);
    assert_eq!(grid.len(), 2);
    assert_eq!(grid.segment_index(0.0), Some(0));
    assert_eq!(grid.segment_index(1.0), Some(0));
    assert_eq!(grid.segment_index(1.5), None);
}

#[test]
fn grid_integration_matches_simpson_weights() {
    let grid = RadialGrid::linear(5, 0.0, 1.0).unwrap();
    let values: Vec<f64> = grid.r().iter().map(|&r| r * r * r).collect();
    let integral = grid.integrate(&values).unwrap();
    assert_close(integral, 0.25, 1e-14, "Simpson 1/3 of r^3");
    let weights = grid.integration_weights();
    let dot: f64 = weights.iter().zip(&values).map(|(w, v)| w * v).sum();
    assert_close(dot, integral, 1e-15, "weights and integrate agree");

    let even = RadialGrid::linear(6, 0.0, 1.0).unwrap();
    let even_values: Vec<f64> = even.r().iter().map(|&r| r * r * r).collect();
    let even_integral = even.integrate(&even_values).unwrap();
    assert_close(even_integral, 0.25, 1e-14, "Simpson 3/8 tail of r^3");

    // r(t) = t^2 on t = 0, 1/4, 1/2, 3/4, 1, with dr/di = 2t.
    let r = vec![0.0, 1.0 / 16.0, 0.25, 9.0 / 16.0, 1.0];
    let dr_di = vec![0.0, 0.125, 0.25, 0.375, 0.5];
    let curved = RadialGrid::new(r.clone(), dr_di).unwrap();
    let ones = vec![1.0; r.len()];
    assert_close(curved.integrate(&ones).unwrap(), 1.0, 1e-14, "∫ dr");
    let sqrt_r: Vec<f64> = r.iter().map(|&x| x.sqrt()).collect();
    assert_close(
        curved.integrate(&sqrt_r).unwrap(),
        2.0 / 3.0,
        1e-14,
        "∫ sqrt(r) dr",
    );
    assert!(matches!(
        curved.integrate(&[1.0, 2.0]),
        Err(RadialGridError::ValuesLengthMismatch { .. })
    ));
}

#[test]
fn generated_grids_are_valid() {
    let lin = RadialGrid::linear(11, 0.0, 2.0).unwrap();
    assert_eq!(lin.first(), 0.0);
    assert_eq!(lin.last(), 2.0);
    for &d in lin.dr_di() {
        assert_close(d, 0.2, 1e-15, "linear dr/di");
    }

    let exp = RadialGrid::exponential(11, 1e-3, 1.0, 1.0).unwrap();
    assert_eq!(exp.first(), 1e-3);
    assert_eq!(exp.last(), 1.0);
    assert!(exp.dr_di().iter().all(|&d| d > 0.0));

    let pow = RadialGrid::power(11, 0.0, 1.0, 2.0).unwrap();
    assert_eq!(pow.first(), 0.0);
    assert_eq!(pow.last(), 1.0);
    assert_eq!(pow.dr_di()[0], 0.0);
    assert!(pow.dr_di()[10] > 0.0);

    let lin_exp = RadialGrid::linear_exponential(11, 0.0, 4.0, 6.0).unwrap();
    assert_eq!(lin_exp.first(), 0.0);
    assert_eq!(lin_exp.last(), 4.0);
    assert!(lin_exp.dr_di().iter().all(|&d| d >= 0.0));
}

#[test]
fn generated_dr_di_matches_finite_differences() {
    let grids = [
        ("linear", RadialGrid::linear(2001, 0.0, 1.0).unwrap()),
        ("power", RadialGrid::power(2001, 0.0, 1.0, 2.5).unwrap()),
        (
            "exponential",
            RadialGrid::exponential(2001, 0.1, 2.0, 2.5).unwrap(),
        ),
        (
            "linear-exponential",
            RadialGrid::linear_exponential(2001, 0.0, 4.0, 2.5).unwrap(),
        ),
    ];
    for (name, grid) in grids {
        let r = grid.r();
        let n = r.len();
        let derivative = grid.dr_di();
        for (i, &analytic) in derivative.iter().enumerate() {
            let finite_difference = if i == 0 {
                (-3.0 * r[0] + 4.0 * r[1] - r[2]) / 2.0
            } else if i == n - 1 {
                (3.0 * r[n - 1] - 4.0 * r[n - 2] + r[n - 3]) / 2.0
            } else {
                (r[i + 1] - r[i - 1]) / 2.0
            };
            assert_close(
                analytic,
                finite_difference,
                1e-7,
                &format!("{name} dr/di[{i}]"),
            );
        }
    }
}

#[test]
fn spline_reproduces_cubic_exactly() {
    let grid = RadialGrid::linear(8, 0.0, 1.0).unwrap();
    let values: Vec<f64> = grid.r().iter().map(|&x| x * x * x).collect();
    let spline = CubicSpline::new(&grid, &values).unwrap();
    for &x in &[0.0, 0.07, 0.33, 0.5, 0.92, 1.0] {
        assert_close(spline.eval(x).unwrap(), x * x * x, 1e-12, "cubic value");
        assert_close(
            spline.eval_deriv(x, 1).unwrap(),
            3.0 * x * x,
            1e-11,
            "cubic first derivative",
        );
        assert_close(
            spline.eval_deriv(x, 2).unwrap(),
            6.0 * x,
            1e-10,
            "cubic second derivative",
        );
        assert_close(spline.eval_deriv(x, 3).unwrap(), 6.0, 1e-9, "cubic third");
    }
    assert!(matches!(
        spline.eval_deriv(0.5, 4),
        Err(SplineError::InvalidDerivativeOrder { order: 4 })
    ));
    assert!(matches!(
        spline.eval(-0.1),
        Err(SplineError::OutOfRange { .. })
    ));
    assert!(matches!(
        spline.eval(1.1),
        Err(SplineError::OutOfRange { .. })
    ));
}

#[test]
fn spline_derivatives_of_exp() {
    let grid = RadialGrid::linear(2001, 0.0, 1.0).unwrap();
    let values: Vec<f64> = grid.r().iter().map(|&x| x.exp()).collect();
    let spline = CubicSpline::new(&grid, &values).unwrap();
    for &x in &[0.0_f64, 0.13, 0.5, 0.77, 1.0] {
        let exact = x.exp();
        assert_close(spline.eval(x).unwrap(), exact, 1e-9, "exp value");
        assert_close(spline.eval_deriv(x, 1).unwrap(), exact, 1e-8, "exp first");
        assert_close(spline.eval_deriv(x, 2).unwrap(), exact, 1e-6, "exp second");
    }
}

#[test]
fn spline_integral_of_polynomials() {
    let grid = RadialGrid::linear(6, 0.0, 1.0).unwrap();
    let values: Vec<f64> = grid.r().iter().map(|&x| x * x).collect();
    let spline = CubicSpline::new(&grid, &values).unwrap();
    assert_close(spline.integrate(0).unwrap(), 1.0 / 3.0, 1e-13, "∫ r^2 dr");
    assert_close(spline.integrate(1).unwrap(), 1.0 / 4.0, 1e-13, "∫ r^3 dr");
    assert_close(spline.integrate(2).unwrap(), 1.0 / 5.0, 1e-13, "∫ r^4 dr");
    let cumulative = spline.integrate_cumulative(0).unwrap();
    assert_eq!(cumulative[0], 0.0);
    assert_close(cumulative[5], 1.0 / 3.0, 1e-13, "cumulative endpoint");
}

#[test]
fn spline_four_and_five_point_integrals() {
    let grid4 = RadialGrid::new(vec![0.0, 1.0, 2.0, 3.0], vec![1.0; 4]).unwrap();
    let spline4 = CubicSpline::new(&grid4, &[0.0, 1.0, 0.0, 0.0]).unwrap();
    assert_close(
        spline4.integrate(0).unwrap(),
        1.125,
        1e-13,
        "4-point spline integral",
    );

    let grid5 = RadialGrid::new(vec![0.0, 1.0, 2.0, 3.0, 4.0], vec![1.0; 5]).unwrap();
    let spline5 = CubicSpline::new(&grid5, &[0.0, 1.0, 0.0, 0.0, 5.0]).unwrap();
    assert_close(
        spline5.integrate(0).unwrap(),
        3.0,
        1e-13,
        "5-point spline integral",
    );
}

#[test]
fn spline_integrates_sin_with_all_powers() {
    let grid = RadialGrid::exponential(5000, 0.1, 7.13, 1.0).unwrap();
    let values: Vec<f64> = grid.r().iter().map(|&x| x.sin()).collect();
    let spline = CubicSpline::new(&grid, &values).unwrap();
    let cases = [
        (0, 0.3326313127230704),
        (1, -3.973877090504168),
        (2, -23.66503552796384),
        (3, -101.989998166403),
        (4, -341.6457111811293),
        (-1, 1.367605245879218),
        (-2, 2.710875755556171),
        (-3, 9.22907091561693),
        (-4, 49.40653515725798),
        (-5, 331.7312413927384),
    ];
    for (power, exact) in cases {
        let value = spline.integrate(power).unwrap();
        let relative = (value - exact).abs() / exact.abs();
        assert!(
            relative <= 1e-10,
            "power {power}: value {value:.17e}, exact {exact:.17e}, relative {relative:.3e}"
        );
    }
}

#[test]
fn spline_integrates_at_origin_with_negative_powers() {
    let grid = RadialGrid::linear(101, 0.0, 1.0).unwrap();
    let r = grid.r();

    let linear_values: Vec<f64> = r.to_vec();
    let linear = CubicSpline::new(&grid, &linear_values).unwrap();
    assert_close(
        linear.integrate(-1).unwrap(),
        1.0,
        1e-13,
        "∫ r^-1 * r dr at r = 0",
    );

    let quadratic_values: Vec<f64> = r.iter().map(|&x| x * x).collect();
    let quadratic = CubicSpline::new(&grid, &quadratic_values).unwrap();
    assert_close(
        quadratic.integrate(-2).unwrap(),
        1.0,
        1e-13,
        "∫ r^-2 * r^2 dr at r = 0",
    );

    let ones = vec![1.0; r.len()];
    let constant = CubicSpline::new(&grid, &ones).unwrap();
    assert!(matches!(
        constant.integrate(-1),
        Err(SplineError::DivergentIntegral { power: -1 })
    ));

    let quartic_values: Vec<f64> = r.iter().map(|&x| x * x * x * x).collect();
    let quartic = CubicSpline::new(&grid, &quartic_values).unwrap();
    let value = quartic.integrate(-1).unwrap();
    assert!(value.is_finite());
    assert_close(value, 0.25, 1e-3, "∫ r^-1 * r^4 dr at r = 0");
    assert!(matches!(
        quartic.integrate(-5),
        Err(SplineError::DivergentIntegral { power: -5 })
    ));
}

#[test]
fn spline_construction_errors() {
    let short = RadialGrid::new(vec![0.0, 1.0, 2.0], vec![1.0; 3]).unwrap();
    assert!(matches!(
        CubicSpline::new(&short, &[0.0, 1.0, 2.0]),
        Err(SplineError::TooFewPoints { len: 3 })
    ));
    let grid = RadialGrid::linear(4, 0.0, 3.0).unwrap();
    assert!(matches!(
        CubicSpline::new(&grid, &[0.0, 1.0]),
        Err(SplineError::LengthMismatch { values: 2, grid: 4 })
    ));
    assert!(matches!(
        CubicSpline::new(&grid, &[0.0, 1.0, f64::NAN, 3.0]),
        Err(SplineError::NonFiniteValue { index: 2 })
    ));
}
