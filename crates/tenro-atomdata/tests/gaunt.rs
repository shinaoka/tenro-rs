use std::f64::consts::{PI, TAU};

use tenro_atomdata::{GauntError, GauntTable, LebedevRule, real_harmonics, real_harmonics_into};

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

#[test]
fn high_l_gaunt_matches_quadrature() {
    let table = GauntTable::new(8, 8).unwrap();
    let quadrature = sphere_quadrature(20, 40);
    for (l1, l2, big_l) in [
        (8usize, 8usize, 8usize),
        (8, 8, 6),
        (8, 6, 8),
        (5, 6, 8),
        (7, 8, 7),
    ] {
        let by_point = |l: usize| -> Vec<Vec<f64>> {
            quadrature
                .iter()
                .map(|&(direction, _)| real_harmonics(l, direction).unwrap())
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
fn gaunt_permutation_symmetry_at_high_l() {
    let table = GauntTable::new(8, 8).unwrap();
    let (l1, l2, big_l) = (8usize, 6usize, 8usize);
    let entries = table.entries(l1, l2, big_l).unwrap();
    assert!(!entries.is_empty());
    let mut worst = 0.0_f64;
    for entry in entries {
        let swapped = table
            .coefficient(l2, entry.mu2, l1, entry.mu1, big_l, entry.lambda)
            .unwrap();
        let inner = table
            .coefficient(l1, entry.mu1, big_l, entry.lambda, l2, entry.mu2)
            .unwrap();
        let last = table
            .coefficient(big_l, entry.lambda, l2, entry.mu2, l1, entry.mu1)
            .unwrap();
        worst = worst
            .max((swapped - entry.coeff).abs())
            .max((inner - entry.coeff).abs())
            .max((last - entry.coeff).abs());
    }
    assert!(worst < 1e-13, "Gaunt permutation residual {worst:e}");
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

#[test]
fn closure_identity_covers_all_l_up_to_8() {
    let table = GauntTable::new(8, 8).unwrap();
    let rule = LebedevRule::new(434).unwrap();
    let points = rule.points();
    let weights = rule.weights();
    let harmonics: Vec<Vec<Vec<f64>>> = (0..=8)
        .map(|l| {
            points
                .iter()
                .map(|&point| {
                    let mut values = vec![0.0; 2 * l + 1];
                    real_harmonics_into(l, point, &mut values).unwrap();
                    values
                })
                .collect()
        })
        .collect();

    let mut worst = 0.0_f64;
    for l1 in 0..=8usize {
        for l2 in 0..=8usize {
            let n1 = 2 * l1 + 1;
            let n2 = 2 * l2 + 1;
            let n = n1 * n2;
            let mut lhs = vec![0.0; n * n];
            let mut big_l = l1.abs_diff(l2);
            while big_l <= l1 + l2 {
                let entries = table.entries(l1, l2, big_l).unwrap();
                let mut groups: Vec<Vec<(usize, f64)>> = vec![Vec::new(); 2 * big_l + 1];
                for entry in entries {
                    groups[entry.lambda].push((entry.mu1 * n2 + entry.mu2, entry.coeff));
                }
                for group in groups {
                    for (i, &(a, ca)) in group.iter().enumerate() {
                        for &(b, cb) in &group[i..] {
                            let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
                            lhs[lo * n + hi] += ca * cb;
                        }
                    }
                }
                big_l += 2;
            }

            let mut rhs = vec![0.0; n * n];
            let mut products = vec![0.0; n];
            for (q, &weight) in weights.iter().enumerate() {
                let y1 = &harmonics[l1][q];
                let y2 = &harmonics[l2][q];
                for mu1 in 0..n1 {
                    for mu2 in 0..n2 {
                        products[mu1 * n2 + mu2] = y1[mu1] * y2[mu2];
                    }
                }
                for a in 0..n {
                    let fa = weight * products[a];
                    for b in a..n {
                        rhs[a * n + b] += fa * products[b];
                    }
                }
            }
            for a in 0..n {
                for b in a..n {
                    let diff = (lhs[a * n + b] - rhs[a * n + b]).abs();
                    worst = worst.max(diff);
                }
            }
        }
    }
    assert!(worst < 1e-13, "Gaunt closure identity residual {worst:e}");
}

#[test]
fn table_contains_no_cancellation_noise() {
    let table = GauntTable::new(8, 8).unwrap();
    let mut smallest = f64::INFINITY;
    for l1 in 0..=8 {
        for l2 in 0..=8 {
            for (_, entries) in table.l_blocks(l1, l2).unwrap() {
                for entry in entries {
                    smallest = smallest.min(entry.coeff.abs());
                }
            }
        }
    }
    assert!(
        smallest > 1e-12,
        "stored Gaunt coefficient {smallest:e} is cancellation noise"
    );
    // These four rounding-level entries were kept by the old 1e-15 cutoff.
    for (l1, mu1, l2, mu2, big_l, lambda) in [
        (3, 0, 8, 7, 9, 7),
        (3, 0, 8, 8, 9, 8),
        (8, 7, 3, 0, 9, 7),
        (8, 8, 3, 0, 9, 8),
    ] {
        assert_eq!(
            table.coefficient(l1, mu1, l2, mu2, big_l, lambda).unwrap(),
            0.0,
            "cancellation noise stored at ({l1} {mu1}, {l2} {mu2}, {big_l} {lambda})"
        );
    }
}
