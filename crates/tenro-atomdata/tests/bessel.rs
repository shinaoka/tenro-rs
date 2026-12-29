use std::f64::consts::PI;

use tenro_atomdata::RadialGrid;
use tenro_atomdata::bessel::{
    BesselError, BesselTransformTable, DEFAULT_Q_SPACING, extended_q_max, radial_bessel_transform,
    spherical_bessel_j, spherical_bessel_j_derivative,
};

fn gaussian_grid() -> RadialGrid {
    RadialGrid::linear(4001, 0.0, 8.0).unwrap()
}

/// `f(r) = r^l exp(-a r^2)` on the test grid.
fn gaussian_values(grid: &RadialGrid, l: usize, a: f64) -> Vec<f64> {
    grid.r()
        .iter()
        .map(|&r| r.powi(l as i32) * (-a * r * r).exp())
        .collect()
}

/// `int r^2 r^l exp(-a r^2) j_l(q r) dr`.
fn gaussian_transform(l: usize, a: f64, q: f64) -> f64 {
    PI.sqrt() * q.powi(l as i32) / (2.0_f64.powi(l as i32 + 2) * a.powf(l as f64 + 1.5))
        * (-q * q / (4.0 * a)).exp()
}

#[test]
fn spherical_bessel_matches_closed_forms_and_derivatives() {
    for &x in &[1.0_f64, 1.5, 4.0, 9.0, 25.0] {
        let (s, c) = x.sin_cos();
        let j0 = s / x;
        let j1 = s / (x * x) - c / x;
        let j2 = (3.0 / (x * x) - 1.0) * s / x - 3.0 * c / (x * x);
        let j3 = (15.0 / x.powi(3) - 6.0 / x) * s / x - (15.0 / (x * x) - 1.0) * c / x;
        for (l, exact) in [j0, j1, j2, j3].into_iter().enumerate() {
            let got = spherical_bessel_j(l, x);
            let tol = 1e-12 * exact.abs().max(1e-12);
            assert!(
                (got - exact).abs() <= tol,
                "l={l} x={x}: got {got}, expected {exact}"
            );
        }
        assert!((spherical_bessel_j_derivative(0, x) + spherical_bessel_j(1, x)).abs() < 1e-12);
        assert!((spherical_bessel_j_derivative(1, x) - (j0 - 2.0 * j1 / x)).abs() < 1e-11);
    }
    for l in 0..4usize {
        let df: f64 = (1..=l).map(|k| (2 * k + 1) as f64).product();
        for &x in &[1e-6_f64, 0.01, 0.3] {
            let exact = x.powi(l as i32) / df * (1.0 - x * x / (2.0 * (2 * l + 3) as f64));
            let tol = (2.0 * x.powi(l as i32 + 4) + 1e-15 * x.powi(l as i32)) / df;
            assert!(
                (spherical_bessel_j(l, x) - exact).abs() <= tol,
                "small-x l={l} x={x}"
            );
        }
    }
    assert_eq!(spherical_bessel_j(0, 0.0), 1.0);
    assert_eq!(spherical_bessel_j(2, 0.0), 0.0);
    assert!((spherical_bessel_j_derivative(1, 0.0) - 1.0 / 3.0).abs() < 1e-15);
    assert_eq!(spherical_bessel_j_derivative(0, 0.0), 0.0);
    assert_eq!(spherical_bessel_j_derivative(2, 0.0), 0.0);
}

/// Direct closed-form comparison on the 0.002 bohr test grid. The attainable
/// tolerance depends on the radial grid spacing; see the module documentation
/// of `tenro_atomdata::bessel` for the 0.01 bohr and logarithmic-grid values.
#[test]
fn gaussian_transforms_match_closed_forms_to_1e_10() {
    let grid = gaussian_grid();
    let cases = [(0usize, 1.0), (1, 1.3), (2, 0.8), (3, 2.0)];
    let qs = [0.0, 0.4, 1.0, 1.7, 2.5, 3.3];
    for (l, a) in cases {
        let values = gaussian_values(&grid, l, a);
        for q in qs {
            let got = radial_bessel_transform(&grid, &values, l, q).unwrap();
            let exact = gaussian_transform(l, a, q);
            if exact == 0.0 {
                assert!(got.abs() < 1e-14, "l={l} q={q}: got {got}");
            } else {
                let relative = (got - exact).abs() / exact.abs();
                assert!(
                    relative < 1e-10,
                    "l={l} a={a} q={q}: got {got:.17e}, exact {exact:.17e}, relative {relative:.3e}"
                );
            }
        }
    }
}

#[test]
fn interpolated_transform_is_accurate_on_documented_mesh() {
    let grid = gaussian_grid();
    let l = 0;
    let a = 1.0;
    let values = gaussian_values(&grid, l, a);
    let q_max = 4.0;
    let table = BesselTransformTable::new(&grid, &values, l, q_max, DEFAULT_Q_SPACING).unwrap();
    assert!((table.q_spacing() - DEFAULT_Q_SPACING).abs() < 1e-15);
    assert_eq!(table.len(), (q_max / DEFAULT_Q_SPACING).ceil() as usize + 1);
    assert_eq!(table.l(), l);
    assert!((table.q_max() - q_max).abs() < 1e-15);
    let dq = table.q_spacing();
    let mut worst = 0.0_f64;
    for k in 0..((q_max / dq) as usize) {
        let q = (k as f64 + 0.5) * dq;
        let exact = gaussian_transform(l, a, q);
        let got = table.value(q).unwrap();
        let relative = (got - exact).abs() / exact.abs();
        worst = worst.max(relative);
        assert!(
            relative < 1e-9,
            "q={q}: got {got:.17e}, exact {exact:.17e}, relative {relative:.3e}"
        );
    }
    assert!(worst < 1e-9, "worst interpolation error {worst:.3e}");

    // Derivative: d/dq [C exp(-q^2/(4a))] = -q/(2a) * F(q).
    for k in 0..((q_max / dq) as usize) {
        let q = (k as f64 + 0.75) * dq;
        if q == 0.0 {
            continue;
        }
        let exact = gaussian_transform(l, a, q);
        let exact_derivative = -q / (2.0 * a) * exact;
        let got = table.derivative(q).unwrap();
        let (value, derivative) = table.value_and_derivative(q).unwrap();
        assert_eq!(value, table.value(q).unwrap());
        assert_eq!(derivative, got);
        let relative = (got - exact_derivative).abs() / exact_derivative.abs();
        assert!(
            relative < 1e-7,
            "derivative q={q}: got {got:.17e}, exact {exact_derivative:.17e}, relative {relative:.3e}"
        );
    }
}

#[test]
fn interpolated_diffuse_and_non_s_gaussians_are_accurate_on_documented_mesh() {
    let grid = RadialGrid::linear(2001, 0.0, 20.0).unwrap();
    for (l, a, q_max) in [(0usize, 0.1, 2.0), (2, 0.5, 3.0)] {
        let values = gaussian_values(&grid, l, a);
        let table = BesselTransformTable::new(&grid, &values, l, q_max, DEFAULT_Q_SPACING).unwrap();
        let dq = table.q_spacing();
        for k in 0..((q_max / dq) as usize) {
            let q = (k as f64 + 0.37) * dq;
            let exact = gaussian_transform(l, a, q);
            let got = table.value(q).unwrap();
            let relative = (got - exact).abs() / exact.abs();
            assert!(
                relative < 1e-9,
                "l={l} a={a} q={q}: got {got:.17e}, exact {exact:.17e}, relative {relative:.3e}"
            );
        }
    }
}

#[test]
fn interpolation_agrees_with_direct_transform_on_same_data() {
    let grid = RadialGrid::linear(401, 0.0, 8.0).unwrap();
    let a = 1.0;
    let q_max = 4.0;
    for l in 0..=8 {
        let values = gaussian_values(&grid, l, a);
        let table = BesselTransformTable::new(&grid, &values, l, q_max, DEFAULT_Q_SPACING).unwrap();
        let dq = table.q_spacing();
        let mut worst = 0.0_f64;
        for k in 0..((q_max / dq) as usize) {
            let q = (k as f64 + 0.5) * dq;
            let direct = radial_bessel_transform(&grid, &values, l, q).unwrap();
            let got = table.value(q).unwrap();
            worst = worst.max((got - direct).abs());
            assert!(
                (got - direct).abs() <= 1e-12,
                "l={l} q={q}: table {got:.17e}, direct {direct:.17e}"
            );
        }
        assert!(
            worst <= 1e-12,
            "l={l}: worst interpolation error {worst:.3e}"
        );
    }
}

/// The constant spline is exact, so this isolates the 8-point and subdivided
/// quadrature rules on coarse radial grids.
#[test]
fn constant_function_quadrature_rules_match_closed_form() {
    for n in [5usize, 21, 101] {
        let grid = RadialGrid::linear(n, 0.0, 10.0).unwrap();
        let values = vec![1.0; n];
        for &q in &[3.1_f64, 11.7, 29.3] {
            let x = 10.0 * q;
            let exact = (x.sin() - x * x.cos()) / (q * q * q);
            let got = radial_bessel_transform(&grid, &values, 0, q).unwrap();
            let relative = (got - exact).abs() / exact.abs();
            assert!(
                relative < 1e-12,
                "n={n} q={q}: got {got:.17e}, exact {exact:.17e}, relative {relative:.3e}"
            );
        }
    }
}

#[test]
fn direct_transform_rejects_negative_q_with_a_clear_message() {
    let grid = gaussian_grid();
    let values = gaussian_values(&grid, 0, 1.0);
    let error = radial_bessel_transform(&grid, &values, 0, -0.1).unwrap_err();
    assert!(matches!(error, BesselError::InvalidQ { q } if q == -0.1));
    assert!(error.to_string().contains("non-negative"));
    assert!(!error.to_string().contains("table"));
    let error = radial_bessel_transform(&grid, &values, 0, f64::NAN).unwrap_err();
    assert!(matches!(error, BesselError::InvalidQ { .. }));
}

#[test]
fn q_spacing_reports_the_effective_step() {
    let grid = gaussian_grid();
    let values = gaussian_values(&grid, 0, 1.0);
    let table = BesselTransformTable::new(&grid, &values, 0, 1.0, 0.3).unwrap();
    assert!((table.q_spacing() - 0.25).abs() < 1e-15);
    assert_eq!(table.len(), 5);
}

#[test]
fn table_range_and_mesh_validation_are_typed() {
    let grid = gaussian_grid();
    let values = gaussian_values(&grid, 0, 1.0);
    let table = BesselTransformTable::new(&grid, &values, 0, 1.0, DEFAULT_Q_SPACING).unwrap();
    assert!(matches!(
        table.value(-0.1),
        Err(BesselError::OutOfRange { .. })
    ));
    assert!(matches!(
        table.value(1.1),
        Err(BesselError::OutOfRange { .. })
    ));
    assert!(matches!(
        table.derivative(f64::NAN),
        Err(BesselError::OutOfRange { .. })
    ));
    assert!(matches!(
        BesselTransformTable::new(&grid, &values, 0, 0.0, DEFAULT_Q_SPACING),
        Err(BesselError::InvalidQRange { .. })
    ));
    assert!(matches!(
        BesselTransformTable::new(&grid, &values, 0, 1.0, 0.0),
        Err(BesselError::InvalidSpacing { .. })
    ));
    assert!(matches!(
        BesselTransformTable::new(&grid, &values, 0, 1.0, 1e-300),
        Err(BesselError::InvalidSpacing { .. })
    ));
    assert!(matches!(
        BesselTransformTable::new(&grid, &values, 0, 1.0, 2.0_f64.powi(-64)),
        Err(BesselError::InvalidSpacing { .. })
    ));
    assert!(matches!(
        BesselTransformTable::new(&grid, &values, 0, 1.0, 1e-15),
        Err(BesselError::InvalidSpacing { .. })
    ));
    assert!(matches!(
        BesselTransformTable::new(&grid, &[0.0, 1.0], 0, 1.0, DEFAULT_Q_SPACING),
        Err(BesselError::Spline(_))
    ));
    assert_eq!(extended_q_max(10.0), 20.0);
    assert!((extended_q_max(100.0) - 110.0).abs() < 1e-12);
}
