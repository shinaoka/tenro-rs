use std::f64::consts::PI;

use tenro_atomdata::{
    HarmonicError, HarmonicKind, LebedevRule, MAX_HARMONIC_L, component_at, component_order,
    radial_harmonic_into, real_harmonics, real_harmonics_into, real_harmonics_with_gradients,
    real_harmonics_with_gradients_into, solid_harmonics_into,
};

fn assert_close(actual: f64, expected: f64, tol: f64, what: &str) {
    let diff = (actual - expected).abs();
    assert!(
        diff <= tol,
        "{what}: actual {actual:.17e}, expected {expected:.17e}, diff {diff:.3e} > {tol:.3e}"
    );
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

fn legendre_p(l: usize, x: f64) -> f64 {
    let (mut p0, mut p1) = (1.0, x);
    if l == 0 {
        return p0;
    }
    for k in 2..=l {
        let p2 = ((2 * k - 1) as f64 * x * p1 - (k - 1) as f64 * p0) / k as f64;
        p0 = p1;
        p1 = p2;
    }
    p1
}

#[test]
fn component_order_matches_book_table() {
    assert_eq!(
        component_order(0).unwrap(),
        vec![tenro_atomdata::HarmonicComponent {
            m: 0,
            kind: HarmonicKind::Zero
        }]
    );
    let p = component_order(1).unwrap();
    assert_eq!((p[0].m, p[0].kind), (1, HarmonicKind::Cos));
    assert_eq!((p[1].m, p[1].kind), (1, HarmonicKind::Sin));
    assert_eq!((p[2].m, p[2].kind), (0, HarmonicKind::Zero));
    let d = component_order(2).unwrap();
    let d_expected = [
        (0, HarmonicKind::Zero),
        (2, HarmonicKind::Cos),
        (2, HarmonicKind::Sin),
        (1, HarmonicKind::Cos),
        (1, HarmonicKind::Sin),
    ];
    for (i, expected) in d_expected.into_iter().enumerate() {
        assert_eq!((d[i].m, d[i].kind), expected);
    }
    let f = component_order(3).unwrap();
    let f_expected = [
        (0, HarmonicKind::Zero),
        (1, HarmonicKind::Cos),
        (1, HarmonicKind::Sin),
        (2, HarmonicKind::Cos),
        (2, HarmonicKind::Sin),
        (3, HarmonicKind::Cos),
        (3, HarmonicKind::Sin),
    ];
    for (i, expected) in f_expected.into_iter().enumerate() {
        assert_eq!((f[i].m, f[i].kind), expected);
    }
    assert_eq!(
        component_at(4, 8).unwrap(),
        tenro_atomdata::HarmonicComponent {
            m: 4,
            kind: HarmonicKind::Sin
        }
    );
    assert!(matches!(
        component_at(1, 3),
        Err(HarmonicError::InvalidComponent { l: 1, mu: 3 })
    ));
    assert!(matches!(
        component_at(MAX_HARMONIC_L + 1, 0),
        Err(HarmonicError::UnsupportedL { l: 9, max: 8 })
    ));
}

#[test]
fn explicit_cartesian_polynomials_up_to_l3() {
    type Poly = fn([f64; 3]) -> f64;
    let polys: [Vec<Poly>; 4] = [
        vec![|_| 1.0],
        vec![|u| u[0], |u| u[1], |u| u[2]],
        vec![
            |u| 3.0 * u[2] * u[2] - 1.0,
            |u| u[0] * u[0] - u[1] * u[1],
            |u| u[0] * u[1],
            |u| u[0] * u[2],
            |u| u[1] * u[2],
        ],
        vec![
            |u| u[2] * (5.0 * u[2] * u[2] - 3.0),
            |u| u[0] * (5.0 * u[2] * u[2] - 1.0),
            |u| u[1] * (5.0 * u[2] * u[2] - 1.0),
            |u| u[2] * (u[0] * u[0] - u[1] * u[1]),
            |u| u[0] * u[1] * u[2],
            |u| u[0] * (u[0] * u[0] - 3.0 * u[1] * u[1]),
            |u| u[1] * (3.0 * u[0] * u[0] - u[1] * u[1]),
        ],
    ];
    let points = random_units(10);
    for (l, shell) in polys.iter().enumerate() {
        let values0 = real_harmonics(l, points[0]).unwrap();
        for (mu, poly) in shell.iter().enumerate() {
            let ratio = values0[mu] / poly(points[0]);
            assert!(ratio > 0.0, "l={l} mu={mu}: coefficient must be positive");
            for &u in &points {
                let got = real_harmonics(l, u).unwrap()[mu];
                assert_close(got, ratio * poly(u), 1e-13, "polynomial value");
            }
        }
    }
    let u = [0.3, -0.5, 0.812_403_840_463_596_1];
    let d = real_harmonics(2, u).unwrap();
    let expected = [
        (5.0 / (16.0 * PI)).sqrt() * (3.0 * u[2] * u[2] - 1.0),
        (15.0 / (16.0 * PI)).sqrt() * (u[0] * u[0] - u[1] * u[1]),
        (15.0 / (4.0 * PI)).sqrt() * u[0] * u[1],
        (15.0 / (4.0 * PI)).sqrt() * u[0] * u[2],
        (15.0 / (4.0 * PI)).sqrt() * u[1] * u[2],
    ];
    for (i, &value) in expected.iter().enumerate() {
        assert_close(d[i], value, 1e-14, "d coefficient");
    }
}

#[test]
fn orthonormality_on_lebedev_grid_up_to_l8() {
    let rule = LebedevRule::new(110).unwrap();
    let lmax = MAX_HARMONIC_L;
    let n = (lmax + 1) * (lmax + 1);
    let mut values = vec![vec![0.0; n]; rule.len()];
    for (point_index, &point) in rule.points().iter().enumerate() {
        let mut offset = 0;
        for l in 0..=lmax {
            let count = 2 * l + 1;
            real_harmonics_into(l, point, &mut values[point_index][offset..offset + count])
                .unwrap();
            offset += count;
        }
    }
    let mut worst = 0.0_f64;
    for a in 0..n {
        for b in 0..=a {
            let mut sum = 0.0;
            for (point_index, &weight) in rule.weights().iter().enumerate() {
                sum += weight * values[point_index][a] * values[point_index][b];
            }
            let expected = if a == b { 1.0 } else { 0.0 };
            worst = worst.max((sum - expected).abs());
        }
    }
    assert!(worst < 1e-13, "orthonormality residual {worst:e}");
}

#[test]
fn addition_theorem_up_to_l8() {
    let points = random_units(8);
    for l in 0..=MAX_HARMONIC_L {
        for a in &points {
            for b in &points {
                let sa = real_harmonics(l, *a).unwrap();
                let sb = real_harmonics(l, *b).unwrap();
                let lhs: f64 = sa.iter().zip(&sb).map(|(x, y)| x * y).sum();
                let cosine = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
                let rhs = (2 * l + 1) as f64 / (4.0 * PI) * legendre_p(l, cosine);
                assert_close(lhs, rhs, 1e-13, "addition theorem");
            }
        }
    }
}

#[test]
fn gradients_match_finite_differences_up_to_l8() {
    let mut points = random_units(4);
    points.push([1.0e-9, 0.0, 1.0]);
    points.push([0.0, 0.0, 1.0]);
    points.push([0.0, 0.0, -1.0]);
    let h = 1.0e-6;
    let mut worst = 0.0_f64;
    for l in 0..=MAX_HARMONIC_L {
        for u in &points {
            let r = [1.3 * u[0], 1.3 * u[1], 1.3 * u[2]];
            let (_, gradients) = real_harmonics_with_gradients(l, r).unwrap();
            for axis in 0..3 {
                let mut rp = r;
                let mut rm = r;
                rp[axis] += h;
                rm[axis] -= h;
                let sp = real_harmonics(l, rp).unwrap();
                let sm = real_harmonics(l, rm).unwrap();
                for mu in 0..2 * l + 1 {
                    let fd = (sp[mu] - sm[mu]) / (2.0 * h);
                    worst = worst.max((fd - gradients[mu][axis]).abs());
                }
            }
        }
    }
    assert!(
        worst < 1e-7,
        "finite-difference gradient residual {worst:e}"
    );
}

#[test]
fn gradients_at_poles_are_finite_and_regular() {
    let c = (3.0 / (4.0 * PI)).sqrt();
    for l in 0..=MAX_HARMONIC_L {
        for position in [[0.0, 0.0, 1.0], [0.0, 0.0, -1.0], [0.0, 0.0, 2.5]] {
            let (values, gradients) = real_harmonics_with_gradients(l, position).unwrap();
            assert!(values.iter().all(|v| v.is_finite()));
            assert!(
                gradients
                    .iter()
                    .all(|g| g.iter().all(|component| component.is_finite()))
            );
        }
    }
    let (values, gradients) = real_harmonics_with_gradients(1, [0.0, 0.0, 1.0]).unwrap();
    assert_close(values[2], c, 1e-15, "p_z at north pole");
    assert_close(gradients[0][0], c, 1e-15, "d p_x / dx at north pole");
    assert_close(gradients[1][1], c, 1e-15, "d p_y / dy at north pole");
    assert!(gradients[2][2].abs() < 1e-15);

    let near_pole = [1.0e-110, 0.0, 1.0e-100];
    let (_, gradients) = real_harmonics_with_gradients(1, near_pole).unwrap();
    let expected_dz = c * 1.0e-220 / 1.0e-300;
    assert_close(
        gradients[2][2],
        expected_dz,
        1e-12 * expected_dz,
        "d p_z / dz near north pole",
    );
}

#[test]
fn zero_vector_is_rejected_and_origin_limit_is_defined() {
    assert_eq!(real_harmonics(1, [0.0; 3]), Err(HarmonicError::ZeroVector));
    assert_eq!(
        real_harmonics_with_gradients(2, [0.0; 3]),
        Err(HarmonicError::ZeroVector)
    );
    let mut out = [0.0; 1];
    solid_harmonics_into(0, [0.0; 3], &mut out).unwrap();
    assert_close(
        out[0],
        1.0 / (4.0 * PI).sqrt(),
        1e-16,
        "solid l=0 at origin",
    );

    let directions = random_units(4);
    for l in 0..=MAX_HARMONIC_L {
        let mut at_origin = vec![1.0; 2 * l + 1];
        radial_harmonic_into(l, [0.0; 3], 1.0, &mut at_origin).unwrap();
        let expected = if l == 0 { 1.0 / (4.0 * PI).sqrt() } else { 0.0 };
        for (mu, &value) in at_origin.iter().enumerate() {
            assert_close(value, expected, 1e-16, &format!("origin l={l} mu={mu}"));
        }
        for &direction in &directions {
            let radius = 1.0e-16;
            let position = [
                radius * direction[0],
                radius * direction[1],
                radius * direction[2],
            ];
            let g = (-0.5 * radius * radius).exp();
            let mut limit = vec![0.0; 2 * l + 1];
            radial_harmonic_into(l, position, g, &mut limit).unwrap();
            let harmonic = real_harmonics(l, direction).unwrap();
            let scale = radius.powi(l as i32) * g;
            for (mu, &value) in limit.iter().enumerate() {
                assert_close(
                    value / scale,
                    harmonic[mu],
                    1e-12,
                    &format!("small-r product / r^l l={l} mu={mu}"),
                );
            }
        }
        let position: [f64; 3] = [0.7, -1.1, 0.4];
        let radius =
            (position[0] * position[0] + position[1] * position[1] + position[2] * position[2])
                .sqrt();
        let g = (-0.5 * radius * radius).exp();
        let mut product = vec![0.0; 2 * l + 1];
        radial_harmonic_into(l, position, g, &mut product).unwrap();
        let harmonic = real_harmonics(l, position).unwrap();
        let scale = g * radius.powi(l as i32);
        for (mu, &value) in product.iter().enumerate() {
            assert_close(
                value,
                scale * harmonic[mu],
                1e-13,
                &format!("product l={l} mu={mu}"),
            );
        }
    }
}

#[test]
fn solid_harmonics_include_full_radius_power() {
    let position: [f64; 3] = [0.7, -1.1, 0.4];
    let radius =
        (position[0] * position[0] + position[1] * position[1] + position[2] * position[2]).sqrt();
    for l in 0..=MAX_HARMONIC_L {
        let mut solid = vec![0.0; 2 * l + 1];
        solid_harmonics_into(l, position, &mut solid).unwrap();
        let harmonic = real_harmonics(l, position).unwrap();
        let scale = radius.powi(l as i32);
        for (mu, &value) in solid.iter().enumerate() {
            let expected = scale * harmonic[mu];
            assert_close(
                value,
                expected,
                1e-13 * expected.abs().max(1.0),
                &format!("solid harmonic l={l} mu={mu}"),
            );
        }
    }
}

#[test]
fn extreme_directions_normalize_without_overflow() {
    let huge = [f64::MAX; 3];
    let huge_values = real_harmonics(1, huge).unwrap();
    let unit_values = real_harmonics(1, [1.0, 1.0, 1.0]).unwrap();
    for (a, b) in huge_values.iter().zip(&unit_values) {
        assert_close(*a, *b, 1e-15, "huge direction");
    }
    assert!(huge_values.iter().all(|v| v.is_finite()));
    let tiny = [1.0e-320, 0.0, 0.0];
    let tiny_values = real_harmonics(1, tiny).unwrap();
    assert_close(
        tiny_values[0],
        (3.0 / (4.0 * PI)).sqrt(),
        1e-15,
        "subnormal direction",
    );
    let (_, huge_gradients) = real_harmonics_with_gradients(1, huge).unwrap();
    assert!(
        huge_gradients
            .iter()
            .all(|g| g.iter().all(|v| v.is_finite()))
    );
    assert!(huge_gradients[0][0].abs() > 0.0);
    let subnormal = [4.0e-309, 0.0, 0.0];
    let (subnormal_values, subnormal_gradients) =
        real_harmonics_with_gradients(1, subnormal).unwrap();
    assert!(subnormal_values.iter().all(|v| v.is_finite()));
    assert!(
        subnormal_gradients
            .iter()
            .all(|g| g.iter().all(|v| v.is_finite()))
    );
    let expected = (3.0 / (4.0 * PI)).sqrt() / 4.0e-309;
    assert_close(
        subnormal_gradients[1][1],
        expected,
        1e-12 * expected,
        "subnormal gradient",
    );
    let (_, zero_gradients) = real_harmonics_with_gradients(0, subnormal).unwrap();
    assert_eq!(zero_gradients, vec![[0.0; 3]]);
    let mut solid = [0.0; 5];
    solid_harmonics_into(2, [1.0e155, 1.0, 0.0], &mut solid).unwrap();
    let xy_expected = (15.0 / (4.0 * PI)).sqrt() * 1.0e155;
    assert_close(solid[2], xy_expected, 1e-12 * xy_expected, "solid xy");
    let mut radial = [0.0; 5];
    radial_harmonic_into(2, [1.0e155, 0.0, 0.0], 1.0e-310, &mut radial).unwrap();
    let radial_expected = (15.0 / (16.0 * PI)).sqrt();
    assert_close(
        radial[1],
        radial_expected,
        1e-12 * radial_expected,
        "radial-harmonic cancellation",
    );
    let mut radial_xy = [0.0; 5];
    radial_harmonic_into(2, [1.0e155, 1.0, 0.0], 1.0, &mut radial_xy).unwrap();
    let radial_xy_expected = (15.0 / (4.0 * PI)).sqrt() * 1.0e155;
    assert_close(
        radial_xy[2],
        radial_xy_expected,
        1e-12 * radial_xy_expected,
        "radial-harmonic xy overflow",
    );
    let mut radial_xy_tiny = [0.0; 5];
    radial_harmonic_into(2, [1.0e155, 1.0, 0.0], 1.0e-310, &mut radial_xy_tiny).unwrap();
    let radial_xy_tiny_expected = (15.0 / (4.0 * PI)).sqrt() * 1.0e-155;
    assert_close(
        radial_xy_tiny[2],
        radial_xy_tiny_expected,
        1e-12 * radial_xy_tiny_expected,
        "radial-harmonic xy underflow",
    );
    let mut zero_radial = [f64::NAN; 5];
    radial_harmonic_into(2, [1.0e155, 0.0, 0.0], 0.0, &mut zero_radial).unwrap();
    assert_eq!(zero_radial, [0.0; 5]);
    assert!(matches!(
        real_harmonics(usize::MAX, [1.0, 0.0, 0.0]),
        Err(HarmonicError::UnsupportedL { .. })
    ));
    assert!(matches!(
        real_harmonics_with_gradients(usize::MAX, [1.0, 0.0, 0.0]),
        Err(HarmonicError::UnsupportedL { .. })
    ));
}

#[test]
fn errors_are_typed() {
    assert!(matches!(
        real_harmonics(9, [1.0, 0.0, 0.0]),
        Err(HarmonicError::UnsupportedL { l: 9, max: 8 })
    ));
    let mut short = [0.0; 2];
    assert!(matches!(
        real_harmonics_into(1, [1.0, 0.0, 0.0], &mut short),
        Err(HarmonicError::ValuesLengthMismatch {
            expected: 3,
            actual: 2
        })
    ));
    let mut values = [0.0; 3];
    let mut gradients = [[0.0; 3]; 2];
    assert!(matches!(
        real_harmonics_with_gradients_into(1, [1.0, 0.0, 0.0], &mut values, &mut gradients),
        Err(HarmonicError::GradientsLengthMismatch {
            expected: 3,
            actual: 2
        })
    ));
    assert!(matches!(
        real_harmonics(1, [f64::NAN, 0.0, 1.0]),
        Err(HarmonicError::NonFiniteInput { index: 0 })
    ));
    let mut out = [0.0; 1];
    assert!(matches!(
        radial_harmonic_into(0, [0.0; 3], f64::INFINITY, &mut out),
        Err(HarmonicError::NonFiniteInput { .. })
    ));
}
