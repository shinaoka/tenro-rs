use std::f64::consts::{PI, TAU};

use tenro_atomdata::{GauntError, GauntTable, real_harmonics};

fn gauss_legendre(n: usize) -> Vec<(f64, f64)> {
    (0..n)
        .map(|i| {
            let mut x = (PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
            let mut dp = 1.0;
            for _ in 0..100 {
                let (mut p0, mut p1) = (1.0, x);
                for k in 2..=n {
                    let p2 = ((2 * k - 1) as f64 * x * p1 - (k - 1) as f64 * p0) / k as f64;
                    p0 = p1;
                    p1 = p2;
                }
                dp = n as f64 * (x * p1 - p0) / (x * x - 1.0);
                let dx = p1 / dp;
                x -= dx;
                if dx.abs() < 1e-16 {
                    break;
                }
            }
            (x, 2.0 / ((1.0 - x * x) * dp * dp))
        })
        .collect()
}

fn sphere_quadrature(nz: usize, nphi: usize) -> Vec<([f64; 3], f64)> {
    let mut quadrature = Vec::with_capacity(nz * nphi);
    for (z, wz) in gauss_legendre(nz) {
        let s = (1.0 - z * z).max(0.0).sqrt();
        for j in 0..nphi {
            let phi = TAU * j as f64 / nphi as f64;
            let (sin_phi, cos_phi) = phi.sin_cos();
            quadrature.push(([s * cos_phi, s * sin_phi, z], wz * TAU / nphi as f64));
        }
    }
    quadrature
}

#[test]
fn real_gaunt_matches_spherical_quadrature_up_to_l3() {
    let table = GauntTable::new(3, 3).unwrap();
    let quadrature = sphere_quadrature(16, 32);
    let ylms: Vec<Vec<Vec<f64>>> = (0..=6)
        .map(|l| {
            quadrature
                .iter()
                .map(|&(direction, _)| real_harmonics(l, direction).unwrap())
                .collect()
        })
        .collect();
    let mut worst = 0.0_f64;
    for l1 in 0..=3usize {
        for l2 in 0..=3usize {
            let mut big_l = l1.abs_diff(l2);
            while big_l <= l1 + l2 {
                for mu1 in 0..=2 * l1 {
                    for mu2 in 0..=2 * l2 {
                        for lambda in 0..=2 * big_l {
                            let quad: f64 = quadrature
                                .iter()
                                .enumerate()
                                .map(|(q, &(_, weight))| {
                                    weight
                                        * ylms[l1][q][mu1]
                                        * ylms[l2][q][mu2]
                                        * ylms[big_l][q][lambda]
                                })
                                .sum();
                            let got = table.coefficient(l1, mu1, l2, mu2, big_l, lambda).unwrap();
                            worst = worst.max((got - quad).abs());
                        }
                    }
                }
                big_l += 2;
            }
        }
    }
    assert!(worst < 1e-13, "Gaunt quadrature residual {worst:e}");
}

fn legendre_deriv_test(l: usize, m: usize, z: f64) -> f64 {
    if m > l {
        return 0.0;
    }
    let mut q_mm = 1.0;
    for k in 1..=m {
        q_mm *= (2 * k - 1) as f64;
    }
    if l == m {
        return q_mm;
    }
    let mut prev = q_mm;
    let mut cur = (2 * m + 1) as f64 * z * q_mm;
    for ll in m + 2..=l {
        let next = ((2 * ll - 1) as f64 * z * cur - (ll + m - 1) as f64 * prev) / (ll - m) as f64;
        prev = cur;
        cur = next;
    }
    cur
}

fn norm_test(l: usize, m: usize) -> f64 {
    if m == 0 {
        return ((2 * l + 1) as f64 / (4.0 * PI)).sqrt();
    }
    let mut ratio = 1.0;
    for k in l - m + 1..=l + m {
        ratio /= k as f64;
    }
    ((2 * l + 1) as f64 / (2.0 * PI) * ratio).sqrt()
}

fn real_ylm_test(l: usize, direction: [f64; 3]) -> Vec<f64> {
    let radius =
        (direction[0] * direction[0] + direction[1] * direction[1] + direction[2] * direction[2])
            .sqrt();
    let [x, y, z] = [
        direction[0] / radius,
        direction[1] / radius,
        direction[2] / radius,
    ];
    let mut out = vec![0.0; 2 * l + 1];
    for (mu, value) in out.iter_mut().enumerate() {
        let (m, kind) = if l == 0 {
            (0, 0)
        } else if l == 1 {
            match mu {
                0 => (1, 1),
                1 => (1, 2),
                _ => (0, 0),
            }
        } else if l == 2 {
            match mu {
                0 => (0, 0),
                1 => (2, 1),
                2 => (2, 2),
                3 => (1, 1),
                _ => (1, 2),
            }
        } else if mu == 0 {
            (0, 0)
        } else if mu % 2 == 1 {
            (mu.div_ceil(2), 1)
        } else {
            (mu / 2, 2)
        };
        let mut c = 1.0;
        let mut s = 0.0;
        for _ in 0..m {
            let next_c = x * c - y * s;
            let next_s = x * s + y * c;
            c = next_c;
            s = next_s;
        }
        let angular = match kind {
            0 => 1.0,
            1 => c,
            _ => s,
        };
        *value = norm_test(l, m) * legendre_deriv_test(l, m, z) * angular;
    }
    out
}

#[test]
fn high_l_gaunt_matches_quadrature() {
    let table = GauntTable::new(8, 8).unwrap();
    let quadrature = sphere_quadrature(20, 40);
    for (l1, l2, big_l) in [(8usize, 8usize, 16usize), (5, 6, 11)] {
        let by_point = |l: usize| -> Vec<Vec<f64>> {
            quadrature
                .iter()
                .map(|&(direction, _)| real_ylm_test(l, direction))
                .collect()
        };
        let transpose = |values: &[Vec<f64>]| -> Vec<Vec<f64>> {
            let n = values[0].len();
            (0..n)
                .map(|component| values.iter().map(|row| row[component]).collect())
                .collect()
        };
        let y1 = transpose(&by_point(l1));
        let y2 = transpose(&by_point(l2));
        let yl = transpose(&by_point(big_l));
        let mut worst = 0.0_f64;
        for (mu1, y1_mu) in y1.iter().enumerate() {
            for (mu2, y2_mu) in y2.iter().enumerate() {
                for (lambda, yl_lambda) in yl.iter().enumerate() {
                    let quad: f64 = quadrature
                        .iter()
                        .enumerate()
                        .map(|(q, &(_, weight))| weight * y1_mu[q] * y2_mu[q] * yl_lambda[q])
                        .sum();
                    let got = table.coefficient(l1, mu1, l2, mu2, big_l, lambda).unwrap();
                    worst = worst.max((got - quad).abs());
                }
            }
        }
        assert!(
            worst < 1e-13,
            "({l1},{l2},{big_l}) quadrature residual {worst:e}"
        );
    }
}

#[test]
fn table_shape_selection_rules_and_errors() {
    let table = GauntTable::new(2, 2).unwrap();
    assert_eq!(table.l1_max(), 2);
    assert_eq!(table.l2_max(), 2);
    let blocks = table.l_blocks(1, 1).unwrap();
    assert_eq!(
        blocks.iter().map(|(l, _)| *l).collect::<Vec<_>>(),
        vec![0, 2]
    );
    assert!(table.entries(1, 1, 1).unwrap().is_empty());
    assert!(table.entries(1, 1, 4).unwrap().is_empty());
    let entries = table.entries(1, 1, 0).unwrap();
    assert_eq!(entries.len(), 3);
    let inv_sqrt_4pi = 1.0 / (4.0 * PI).sqrt();
    for e in entries {
        assert_eq!(e.mu1, e.mu2);
        assert!((e.coeff - inv_sqrt_4pi).abs() < 1e-14);
    }
    assert!(matches!(
        table.entries(3, 0, 3),
        Err(GauntError::OutOfRange { l1: 3, l2: 0, .. })
    ));
    assert!(matches!(
        GauntTable::new(9, 0),
        Err(GauntError::UnsupportedL { l: 9, max: 8 })
    ));
    assert!(matches!(
        table.coefficient(1, 4, 1, 0, 0, 0),
        Err(GauntError::InvalidComponent {
            l: 1,
            index: 4,
            expected: 3
        })
    ));
    let large = GauntTable::new(8, 8).unwrap();
    assert!(
        large
            .entries(8, 8, 16)
            .unwrap()
            .iter()
            .any(|e| e.coeff.abs() > 1e-6)
    );
}
