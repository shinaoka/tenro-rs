use std::f64::consts::PI;

use tenro_atomdata::{DEFAULT_LEBEDEV_POINTS, LebedevError, LebedevRule, SUPPORTED_LEBEDEV_ORDERS};

fn odd_double_factorial(m: i32) -> f64 {
    if m <= 0 {
        return 1.0;
    }
    let mut value = 1.0;
    let mut k = m;
    while k >= 1 {
        value *= k as f64;
        k -= 2;
    }
    value
}

fn sphere_moment(a: usize, b: usize, c: usize) -> f64 {
    if a % 2 == 1 || b % 2 == 1 || c % 2 == 1 {
        return 0.0;
    }
    let aa = (a / 2) as i32;
    let bb = (b / 2) as i32;
    let cc = (c / 2) as i32;
    let numerator = odd_double_factorial(2 * aa - 1)
        * odd_double_factorial(2 * bb - 1)
        * odd_double_factorial(2 * cc - 1);
    let denominator = odd_double_factorial(2 * (aa + bb + cc) + 1);
    4.0 * PI * numerator / denominator
}

#[test]
fn supported_rules_have_declared_size_degree_and_weights() {
    let expected = [
        (50, 11),
        (110, 17),
        (194, 23),
        (302, 29),
        (434, 35),
        (590, 41),
    ];
    assert_eq!(
        SUPPORTED_LEBEDEV_ORDERS,
        expected.iter().map(|(n, _)| *n).collect::<Vec<_>>()
    );
    assert_eq!(DEFAULT_LEBEDEV_POINTS, 590);
    for (n_points, degree) in expected {
        let rule = LebedevRule::new(n_points).unwrap();
        assert_eq!(rule.len(), n_points);
        assert!(!rule.is_empty());
        assert_eq!(rule.algebraic_degree(), degree);
        let total: f64 = rule.weights().iter().sum();
        assert!(
            (total - 4.0 * PI).abs() < 1e-13,
            "{n_points}: weight sum residual {:e}",
            total - 4.0 * PI
        );
        assert!(rule.weights().iter().all(|&w| w > 0.0));
        for point in rule.points() {
            let norm = point[0].hypot(point[1]).hypot(point[2]);
            assert!((norm - 1.0).abs() < 1e-14, "{n_points}: point norm {norm}");
        }
    }
    assert!(matches!(
        LebedevRule::new(6),
        Err(LebedevError::UnsupportedOrder { n_points: 6 })
    ));
    assert!(matches!(
        LebedevRule::new(49),
        Err(LebedevError::UnsupportedOrder { n_points: 49 })
    ));
}

#[test]
fn rules_integrate_all_monomials_through_declared_degree() {
    let expected = [
        (50, 11),
        (110, 17),
        (194, 23),
        (302, 29),
        (434, 35),
        (590, 41),
    ];
    for (n_points, degree) in expected {
        let rule = LebedevRule::new(n_points).unwrap();
        let mut x_powers = vec![vec![1.0; n_points]; degree + 1];
        let mut y_powers = vec![vec![1.0; n_points]; degree + 1];
        let mut z_powers = vec![vec![1.0; n_points]; degree + 1];
        for (p, point) in rule.points().iter().enumerate() {
            for k in 1..=degree {
                x_powers[k][p] = x_powers[k - 1][p] * point[0];
                y_powers[k][p] = y_powers[k - 1][p] * point[1];
                z_powers[k][p] = z_powers[k - 1][p] * point[2];
            }
        }
        let mut worst = 0.0_f64;
        for (a, xa) in x_powers.iter().enumerate() {
            for (b, yb) in y_powers.iter().enumerate().take(degree - a + 1) {
                for (c, zc) in z_powers.iter().enumerate().take(degree - a - b + 1) {
                    let quad: f64 = rule
                        .weights()
                        .iter()
                        .enumerate()
                        .map(|(p, &weight)| weight * xa[p] * yb[p] * zc[p])
                        .sum();
                    let exact = sphere_moment(a, b, c);
                    worst = worst.max((quad - exact).abs());
                }
            }
        }
        assert!(
            worst < 1e-13,
            "{n_points}: monomial integration residual {worst:e}"
        );
    }
}
