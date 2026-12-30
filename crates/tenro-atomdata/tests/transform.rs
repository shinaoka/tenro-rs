use std::f64::consts::PI;

use tenro_atomdata::bessel::{
    BesselTransformTable, DEFAULT_Q_SPACING, spherical_bessel_j_derivative,
};
use tenro_atomdata::transform::{
    AugmentationTransform, ComplexValue, OverlapTransform, PairRadialFunction, PairTransformError,
};
use tenro_atomdata::{GauntTable, RadialGrid, real_harmonics_into};

fn grid() -> RadialGrid {
    RadialGrid::linear(4001, 0.0, 6.0).unwrap()
}

fn gaussian(grid: &RadialGrid, a: f64) -> Vec<f64> {
    grid.r().iter().map(|&r| (-a * r * r).exp()).collect()
}

fn sampled(grid: &RadialGrid, f: impl Fn(f64) -> f64) -> Vec<f64> {
    grid.r().iter().map(|&r| f(r)).collect()
}

fn assert_close(actual: f64, expected: f64, tol: f64, what: &str) {
    let diff = (actual - expected).abs();
    assert!(
        diff <= tol,
        "{what}: actual {actual:.17e}, expected {expected:.17e}, diff {diff:.3e} > {tol:.3e}"
    );
}

/// Direct three-dimensional Fourier transform
/// `int d^3r exp(-i q.r) f(r) S_{li,mu_i}(rhat) S_{lj,mu_j}(rhat)`,
/// evaluated by Gauss-Legendre radial and polar quadrature and a uniform
/// azimuthal rule. It does not use the Bessel table or Gaunt coefficients.
fn fourier_reference<F: Fn(f64) -> f64>(
    f: &F,
    li: usize,
    mu_i: usize,
    lj: usize,
    mu_j: usize,
    q: [f64; 3],
) -> ComplexValue {
    const RADIAL_MAX: f64 = 6.0;
    const N_PHI: usize = 32;
    let radial = tsci_specials::roots_legendre(48).unwrap();
    let polar = tsci_specials::roots_legendre(20).unwrap();
    let phi_step = 2.0 * PI / N_PHI as f64;
    let mut yi = vec![0.0; 2 * li + 1];
    let mut yj = vec![0.0; 2 * lj + 1];
    let mut re = 0.0;
    let mut im = 0.0;
    for (&x, &wx) in radial.nodes().iter().zip(radial.weights()) {
        let r = 0.5 * RADIAL_MAX * (x + 1.0);
        let radial_weight = 0.5 * RADIAL_MAX * wx * r * r * f(r);
        for (&cos_theta, &w_theta) in polar.nodes().iter().zip(polar.weights()) {
            let sin_theta = (1.0 - cos_theta * cos_theta).sqrt();
            for k in 0..N_PHI {
                let phi = (k as f64 + 0.5) * phi_step;
                let direction = [sin_theta * phi.cos(), sin_theta * phi.sin(), cos_theta];
                real_harmonics_into(li, direction, &mut yi).unwrap();
                real_harmonics_into(lj, direction, &mut yj).unwrap();
                let phase = r * (q[0] * direction[0] + q[1] * direction[1] + q[2] * direction[2]);
                let weight = radial_weight * w_theta * phi_step * yi[mu_i] * yj[mu_j];
                re += weight * phase.cos();
                im -= weight * phase.sin();
            }
        }
    }
    ComplexValue::new(re, im)
}

/// Direct quadrature of `d/dq int r^2 f(r) j_l(q r) dr`.
fn radial_derivative_reference<F: Fn(f64) -> f64>(f: &F, l: usize, q: f64) -> f64 {
    const RADIAL_MAX: f64 = 6.0;
    let radial = tsci_specials::roots_legendre(96).unwrap();
    radial
        .nodes()
        .iter()
        .zip(radial.weights())
        .map(|(&x, &wx)| {
            let r = 0.5 * RADIAL_MAX * (x + 1.0);
            let weight = 0.5 * RADIAL_MAX * wx * r * r * r * f(r);
            weight * spherical_bessel_j_derivative(l, q * r)
        })
        .sum()
}

#[test]
fn ultrasoft_without_partial_waves_uses_augmentation_transform_and_q0_is_q() {
    let grid = grid();
    let a = 1.0;
    let q_radial = gaussian(&grid, a);
    let functions = [PairRadialFunction {
        channel_i: 0,
        channel_j: 0,
        l: 0,
        values: q_radial,
    }];
    let augmentation =
        AugmentationTransform::from_pair_functions(&grid, &[0], &functions, 2.0, DEFAULT_Q_SPACING)
            .unwrap();
    let overlap = OverlapTransform::from_augmentation(&augmentation);
    let gaunt = GauntTable::new(0, 0).unwrap();
    let moment = PI.sqrt() / (4.0 * a.powf(1.5));
    assert_close(
        augmentation.monopole_moment(0, 0).unwrap(),
        moment,
        1e-12,
        "augmentation moment",
    );
    assert_close(
        overlap.monopole_moment(0, 0).unwrap(),
        moment,
        1e-12,
        "overlap moment",
    );
    let q0_aug = augmentation
        .q_value(&gaunt, 0, 0, 0, 0, [0.0, 0.0, 0.0])
        .unwrap();
    let q0_overlap = overlap
        .q_value(&gaunt, 0, 0, 0, 0, [0.0, 0.0, 0.0])
        .unwrap();
    assert_close(q0_aug.re, moment, 1e-12, "Q_aug(0) = q");
    assert_close(q0_overlap.re, moment, 1e-12, "Q_overlap(0) = q");
    assert_eq!(q0_aug.im, 0.0);
    assert_eq!(q0_overlap.im, 0.0);

    let q_vector: [f64; 3] = [0.7, -0.4, 0.5];
    let q_norm = q_vector[0].hypot(q_vector[1]).hypot(q_vector[2]);
    let expected = moment * (-q_norm * q_norm / (4.0 * a)).exp();
    for q in [
        augmentation.q_value(&gaunt, 0, 0, 0, 0, q_vector).unwrap(),
        overlap.q_value(&gaunt, 0, 0, 0, 0, q_vector).unwrap(),
    ] {
        assert_close(q.re, expected, 1e-9, "Q(b) of copied augmentation");
        assert_close(q.im, 0.0, 1e-14, "Q(b) imaginary part");
    }
}

#[test]
fn synthetic_paw_pair_agrees_at_zero_and_differs_at_finite_vector() {
    let grid = grid();
    // phi = exp(-r^2), phi_tilde = c exp(-2 r^2), with c^2 = sqrt(2), so
    // the smooth moment is half the all-electron moment.
    let phi = gaussian(&grid, 1.0);
    let c = 2.0_f64.powf(0.25);
    let phi_tilde: Vec<f64> = gaussian(&grid, 2.0)
        .into_iter()
        .map(|value| c * value)
        .collect();
    // The augmentation function has the same moment as phi^2 - phi_tilde^2
    // but a different shape: a single Gaussian exp(-a r^2).
    let a = 2.0_f64.powf(5.0 / 3.0);
    let q_augmentation = gaussian(&grid, a);
    let augmentation = AugmentationTransform::from_pair_functions(
        &grid,
        &[0],
        &[PairRadialFunction {
            channel_i: 0,
            channel_j: 0,
            l: 0,
            values: q_augmentation,
        }],
        1.2,
        DEFAULT_Q_SPACING,
    )
    .unwrap();
    let overlap = OverlapTransform::from_partial_waves(
        &grid,
        &[0],
        &[phi],
        &[phi_tilde],
        1.2,
        DEFAULT_Q_SPACING,
    )
    .unwrap();
    let gaunt = GauntTable::new(0, 0).unwrap();
    let moment_phi = PI.sqrt() / (4.0 * 2.0_f64.powf(1.5));
    let c2 = c * c;
    let moment_tilde = c2 * PI.sqrt() / (4.0 * 4.0_f64.powf(1.5));
    let q_expected = moment_phi - moment_tilde;
    assert_close(
        q_expected,
        PI.sqrt() / (4.0 * 2.0_f64.powf(2.5)),
        1e-15,
        "moment",
    );

    let q0_aug = augmentation
        .q_value(&gaunt, 0, 0, 0, 0, [0.0, 0.0, 0.0])
        .unwrap();
    let q0_overlap = overlap
        .q_value(&gaunt, 0, 0, 0, 0, [0.0, 0.0, 0.0])
        .unwrap();
    assert_close(q0_aug.re, q_expected, 1e-12, "augmentation at zero");
    assert_close(q0_overlap.re, q_expected, 1e-12, "overlap at zero");
    assert_close(q0_aug.re, q0_overlap.re, 1e-12, "tables agree at zero");

    let b = [0.7, -0.4, 0.5];
    let b2 = b[0] * b[0] + b[1] * b[1] + b[2] * b[2];
    let reference_aug = q_expected * (-b2 / (4.0 * a)).exp();
    let reference_overlap = moment_phi * (-b2 / 8.0).exp() - moment_tilde * (-b2 / 16.0).exp();
    assert!(
        (reference_aug - reference_overlap).abs() > 1e-3,
        "the two reference values must differ at the stated vector"
    );
    let got_aug = augmentation.q_value(&gaunt, 0, 0, 0, 0, b).unwrap();
    let got_overlap = overlap.q_value(&gaunt, 0, 0, 0, 0, b).unwrap();
    assert_close(got_aug.re, reference_aug, 1e-9, "augmentation at b");
    assert_close(got_overlap.re, reference_overlap, 1e-9, "overlap at b");
    assert_close(got_aug.im, 0.0, 1e-14, "augmentation imaginary");
    assert_close(got_overlap.im, 0.0, 1e-14, "overlap imaginary");
    assert!((got_aug.re - got_overlap.re).abs() > 1e-3);
}

#[test]
fn angular_kernel_uses_gaunt_coefficients_and_phase() {
    let grid = grid();
    // s and p channels. The s-p pair has only L = 1, so Q is purely imaginary.
    let s = gaussian(&grid, 1.0);
    let p = gaussian(&grid, 1.5);
    let q_s = s.clone();
    let q_sp = s.clone();
    let q_pp_l0 = p.clone();
    let q_pp_l2 = p.clone();
    let functions = [
        PairRadialFunction {
            channel_i: 0,
            channel_j: 0,
            l: 0,
            values: q_s,
        },
        PairRadialFunction {
            channel_i: 0,
            channel_j: 1,
            l: 1,
            values: q_sp,
        },
        PairRadialFunction {
            channel_i: 1,
            channel_j: 1,
            l: 0,
            values: q_pp_l0,
        },
        PairRadialFunction {
            channel_i: 1,
            channel_j: 1,
            l: 2,
            values: q_pp_l2,
        },
    ];
    let transform = AugmentationTransform::from_pair_functions(
        &grid,
        &[0, 1],
        &functions,
        0.8,
        DEFAULT_Q_SPACING,
    )
    .unwrap();
    let gaunt = GauntTable::new(1, 1).unwrap();
    let q: [f64; 3] = [0.4, -0.3, 0.2];
    let norm = q[0].hypot(q[1]).hypot(q[2]);

    let sp = transform.q_value(&gaunt, 0, 0, 1, 2, q).unwrap();
    let radial_l1 = transform.radial_value(0, 1, 1, norm).unwrap();
    let y_pz = tenro_atomdata::real_harmonics(1, q).unwrap()[2];
    let expected_im = -4.0 * PI * radial_l1 * y_pz * (1.0 / (4.0 * PI).sqrt());
    assert_close(sp.re, 0.0, 1e-13, "s-p real part");
    assert_close(sp.im, expected_im, 1e-10, "s-p imaginary part");

    // Forbidden component pairs vanish.
    assert_eq!(transform.radial_value(0, 1, 0, norm).unwrap(), 0.0);
    assert_eq!(transform.radial_value(1, 1, 1, norm).unwrap(), 0.0);
}

#[test]
fn p_and_d_pair_kernels_match_direct_fourier_transform() {
    let grid = grid();
    let a = 1.0;
    let f = gaussian(&grid, a);
    let f_ref = |r: f64| (-a * r * r).exp();
    let q = [0.4, -0.3, 0.2];

    let pp = AugmentationTransform::from_pair_functions(
        &grid,
        &[1],
        &[
            PairRadialFunction {
                channel_i: 0,
                channel_j: 0,
                l: 0,
                values: f.clone(),
            },
            PairRadialFunction {
                channel_i: 0,
                channel_j: 0,
                l: 2,
                values: f.clone(),
            },
        ],
        1.0,
        DEFAULT_Q_SPACING,
    )
    .unwrap();
    let gaunt_pp = GauntTable::new(1, 1).unwrap();
    for mu_i in 0..3 {
        for mu_j in 0..3 {
            let got = pp.q_value(&gaunt_pp, 0, mu_i, 0, mu_j, q).unwrap();
            let expected = fourier_reference(&f_ref, 1, mu_i, 1, mu_j, q);
            let what = format!("p-p mu=({mu_i},{mu_j})");
            assert_close(got.re, expected.re, 1e-9, &format!("{what} real"));
            assert_close(got.im, expected.im, 1e-9, &format!("{what} imaginary"));
        }
    }

    let dd = AugmentationTransform::from_pair_functions(
        &grid,
        &[2],
        &[
            PairRadialFunction {
                channel_i: 0,
                channel_j: 0,
                l: 0,
                values: f.clone(),
            },
            PairRadialFunction {
                channel_i: 0,
                channel_j: 0,
                l: 2,
                values: f.clone(),
            },
            PairRadialFunction {
                channel_i: 0,
                channel_j: 0,
                l: 4,
                values: f.clone(),
            },
        ],
        1.0,
        DEFAULT_Q_SPACING,
    )
    .unwrap();
    let gaunt_dd = GauntTable::new(2, 2).unwrap();
    for mu_i in 0..5 {
        for mu_j in 0..5 {
            let got = dd.q_value(&gaunt_dd, 0, mu_i, 0, mu_j, q).unwrap();
            let expected = fourier_reference(&f_ref, 2, mu_i, 2, mu_j, q);
            let what = format!("d-d mu=({mu_i},{mu_j})");
            assert_close(got.re, expected.re, 1e-9, &format!("{what} real"));
            assert_close(got.im, expected.im, 1e-9, &format!("{what} imaginary"));
        }
    }

    let pd = AugmentationTransform::from_pair_functions(
        &grid,
        &[1, 2],
        &[
            PairRadialFunction {
                channel_i: 0,
                channel_j: 0,
                l: 0,
                values: f.clone(),
            },
            PairRadialFunction {
                channel_i: 0,
                channel_j: 0,
                l: 2,
                values: f.clone(),
            },
            PairRadialFunction {
                channel_i: 0,
                channel_j: 1,
                l: 1,
                values: f.clone(),
            },
            PairRadialFunction {
                channel_i: 0,
                channel_j: 1,
                l: 3,
                values: f.clone(),
            },
            PairRadialFunction {
                channel_i: 1,
                channel_j: 1,
                l: 0,
                values: f.clone(),
            },
            PairRadialFunction {
                channel_i: 1,
                channel_j: 1,
                l: 2,
                values: f.clone(),
            },
            PairRadialFunction {
                channel_i: 1,
                channel_j: 1,
                l: 4,
                values: f,
            },
        ],
        1.0,
        DEFAULT_Q_SPACING,
    )
    .unwrap();
    let gaunt_pd = GauntTable::new(1, 2).unwrap();
    for mu_i in 0..3 {
        for mu_j in 0..5 {
            let got = pd.q_value(&gaunt_pd, 0, mu_i, 1, mu_j, q).unwrap();
            let expected = fourier_reference(&f_ref, 1, mu_i, 2, mu_j, q);
            let what = format!("p-d mu=({mu_i},{mu_j})");
            assert_close(got.re, expected.re, 1e-9, &format!("{what} real"));
            assert_close(got.im, expected.im, 1e-9, &format!("{what} imaginary"));
        }
    }
}

#[test]
fn q_at_zero_is_the_pair_moment_for_a_p_channel() {
    let grid = grid();
    let a = 1.0;
    let f = gaussian(&grid, a);
    let pp = AugmentationTransform::from_pair_functions(
        &grid,
        &[1],
        &[
            PairRadialFunction {
                channel_i: 0,
                channel_j: 0,
                l: 0,
                values: f.clone(),
            },
            PairRadialFunction {
                channel_i: 0,
                channel_j: 0,
                l: 2,
                values: f,
            },
        ],
        1.0,
        DEFAULT_Q_SPACING,
    )
    .unwrap();
    let moment = PI.sqrt() / (4.0 * a.powf(1.5));
    assert_close(
        pp.monopole_moment(0, 0).unwrap(),
        moment,
        1e-12,
        "p-channel moment",
    );
    let gaunt = GauntTable::new(1, 1).unwrap();
    for mu_i in 0..3 {
        for mu_j in 0..3 {
            let q0 = pp
                .q_value(&gaunt, 0, mu_i, 0, mu_j, [0.0, 0.0, 0.0])
                .unwrap();
            let expected = if mu_i == mu_j { moment } else { 0.0 };
            assert_close(q0.re, expected, 1e-12, &format!("Q(0) mu=({mu_i},{mu_j})"));
            assert_eq!(q0.im, 0.0);
        }
    }
}

#[test]
fn swapped_channel_order_agrees_and_s_p_matches_direct_fourier_transform() {
    let grid = grid();
    let a = 1.0;
    let f = gaussian(&grid, a);
    let f_ref = |r: f64| (-a * r * r).exp();
    let transform = AugmentationTransform::from_pair_functions(
        &grid,
        &[0, 1],
        &[
            PairRadialFunction {
                channel_i: 0,
                channel_j: 0,
                l: 0,
                values: f.clone(),
            },
            // Supply the s-p pair with the channels reversed.
            PairRadialFunction {
                channel_i: 1,
                channel_j: 0,
                l: 1,
                values: f.clone(),
            },
            PairRadialFunction {
                channel_i: 1,
                channel_j: 1,
                l: 0,
                values: f.clone(),
            },
            PairRadialFunction {
                channel_i: 1,
                channel_j: 1,
                l: 2,
                values: f,
            },
        ],
        1.0,
        DEFAULT_Q_SPACING,
    )
    .unwrap();
    let gaunt = GauntTable::new(1, 1).unwrap();
    let q = [0.4, -0.3, 0.2];
    for mu_p in 0..3 {
        let forward = transform.q_value(&gaunt, 0, 0, 1, mu_p, q).unwrap();
        let swapped = transform.q_value(&gaunt, 1, mu_p, 0, 0, q).unwrap();
        assert_close(forward.re, swapped.re, 1e-13, "s-p swapped real");
        assert_close(forward.im, swapped.im, 1e-13, "s-p swapped imaginary");
        let expected = fourier_reference(&f_ref, 0, 0, 1, mu_p, q);
        let what = format!("s-p mu={mu_p}");
        assert_close(forward.re, expected.re, 1e-9, &format!("{what} real"));
        assert_close(forward.im, expected.im, 1e-9, &format!("{what} imaginary"));
    }
    let norm = q[0].hypot(q[1]).hypot(q[2]);
    assert_close(
        transform.radial_value(0, 1, 1, norm).unwrap(),
        transform.radial_value(1, 0, 1, norm).unwrap(),
        1e-15,
        "s-p radial_value symmetry",
    );
    assert_close(
        transform.radial_derivative(0, 1, 1, norm).unwrap(),
        transform.radial_derivative(1, 0, 1, norm).unwrap(),
        1e-15,
        "s-p radial_derivative symmetry",
    );
    let q0 = transform
        .q_value(&gaunt, 0, 0, 1, 0, [0.0, 0.0, 0.0])
        .unwrap();
    assert_eq!(q0, ComplexValue::new(0.0, 0.0));
}

#[test]
fn partial_wave_overlap_with_two_channels_matches_direct_fourier_transform() {
    let grid = grid();
    let phi0 = |r: f64| (-r * r).exp();
    let phi1 = |r: f64| r * (-1.3 * r * r).exp();
    let smooth0 = |r: f64| 0.7 * (-2.0 * r * r).exp();
    let smooth1 = |r: f64| 0.6 * r * (-2.2 * r * r).exp();
    let all_electron: [fn(f64) -> f64; 2] = [phi0, phi1];
    let smooth: [fn(f64) -> f64; 2] = [smooth0, smooth1];
    let all_electron_values = [sampled(&grid, phi0), sampled(&grid, phi1)];
    let smooth_values = [sampled(&grid, smooth0), sampled(&grid, smooth1)];
    let channel_l = [0, 1];
    let overlap = OverlapTransform::from_partial_waves(
        &grid,
        &channel_l,
        &all_electron_values,
        &smooth_values,
        1.0,
        DEFAULT_Q_SPACING,
    )
    .unwrap();
    let gaunt = GauntTable::new(1, 1).unwrap();
    let q = [0.4, -0.3, 0.2];
    for (channel_i, mu_i, channel_j, mu_j) in [
        (0usize, 0usize, 0usize, 0usize),
        (0, 0, 1, 2),
        (1, 0, 1, 0),
        (1, 1, 1, 2),
    ] {
        let got = overlap
            .q_value(&gaunt, channel_i, mu_i, channel_j, mu_j, q)
            .unwrap();
        let difference = |r: f64| {
            all_electron[channel_i](r) * all_electron[channel_j](r)
                - smooth[channel_i](r) * smooth[channel_j](r)
        };
        let expected = fourier_reference(
            &difference,
            channel_l[channel_i],
            mu_i,
            channel_l[channel_j],
            mu_j,
            q,
        );
        let what = format!("partial waves ({channel_i},{mu_i})-({channel_j},{mu_j})");
        assert_close(got.re, expected.re, 1e-9, &format!("{what} real"));
        assert_close(got.im, expected.im, 1e-9, &format!("{what} imaginary"));
    }
}

#[test]
fn pair_radial_derivative_matches_direct_quadrature() {
    let grid = grid();
    let a = 1.0;
    let f = gaussian(&grid, a);
    let f_ref = |r: f64| (-a * r * r).exp();
    let transform = AugmentationTransform::from_pair_functions(
        &grid,
        &[0, 1],
        &[
            PairRadialFunction {
                channel_i: 0,
                channel_j: 0,
                l: 0,
                values: f.clone(),
            },
            PairRadialFunction {
                channel_i: 0,
                channel_j: 1,
                l: 1,
                values: f.clone(),
            },
            PairRadialFunction {
                channel_i: 1,
                channel_j: 1,
                l: 0,
                values: f.clone(),
            },
            PairRadialFunction {
                channel_i: 1,
                channel_j: 1,
                l: 2,
                values: f,
            },
        ],
        1.0,
        DEFAULT_Q_SPACING,
    )
    .unwrap();
    let q = 0.37;
    for (channel_i, channel_j, l) in [(0, 0, 0), (0, 1, 1), (1, 1, 0), (1, 1, 2)] {
        let got = transform
            .radial_derivative(channel_i, channel_j, l, q)
            .unwrap();
        let expected = radial_derivative_reference(&f_ref, l, q);
        assert_close(
            got,
            expected,
            1e-8,
            &format!("radial_derivative ({channel_i},{channel_j}, l={l})"),
        );
    }
}

#[test]
fn transforms_report_the_effective_q_spacing() {
    let grid = grid();
    let f = gaussian(&grid, 1.0);
    let augmentation = AugmentationTransform::from_pair_functions(
        &grid,
        &[0],
        &[PairRadialFunction {
            channel_i: 0,
            channel_j: 0,
            l: 0,
            values: f.clone(),
        }],
        1.0,
        0.3,
    )
    .unwrap();
    assert!((augmentation.q_spacing() - 0.25).abs() < 1e-15);
    let overlap = OverlapTransform::from_augmentation(&augmentation);
    assert!((overlap.q_spacing() - 0.25).abs() < 1e-15);
    let smooth = vec![0.0; grid.len()];
    let overlap_paw =
        OverlapTransform::from_partial_waves(&grid, &[0], &[f], &[smooth], 1.0, 0.3).unwrap();
    assert!((overlap_paw.q_spacing() - 0.25).abs() < 1e-15);
}

#[test]
fn pair_table_validation_is_typed() {
    let grid = grid();
    let values = gaussian(&grid, 1.0);
    let functions = [PairRadialFunction {
        channel_i: 0,
        channel_j: 0,
        l: 0,
        values,
    }];
    let table = AugmentationTransform::from_pair_functions(
        &grid,
        &[0, 1],
        &functions,
        1.0,
        DEFAULT_Q_SPACING,
    )
    .unwrap_err();
    assert!(matches!(
        table,
        PairTransformError::MissingPairFunction {
            channel_i: 0,
            channel_j: 1,
            l: 1
        }
    ));

    let values = gaussian(&grid, 1.0);
    let duplicate = [
        PairRadialFunction {
            channel_i: 0,
            channel_j: 0,
            l: 0,
            values: values.clone(),
        },
        PairRadialFunction {
            channel_i: 0,
            channel_j: 0,
            l: 0,
            values,
        },
    ];
    assert!(matches!(
        AugmentationTransform::from_pair_functions(&grid, &[0], &duplicate, 1.0, DEFAULT_Q_SPACING),
        Err(PairTransformError::DuplicatePairFunction { .. })
    ));

    let values = gaussian(&grid, 1.0);
    let forbidden = [PairRadialFunction {
        channel_i: 0,
        channel_j: 0,
        l: 1,
        values,
    }];
    assert!(matches!(
        AugmentationTransform::from_pair_functions(&grid, &[0], &forbidden, 1.0, DEFAULT_Q_SPACING),
        Err(PairTransformError::ForbiddenPairL { .. })
    ));

    let values = gaussian(&grid, 1.0);
    let ok = [PairRadialFunction {
        channel_i: 0,
        channel_j: 0,
        l: 0,
        values,
    }];
    let table =
        AugmentationTransform::from_pair_functions(&grid, &[0], &ok, 1.0, DEFAULT_Q_SPACING)
            .unwrap();
    let gaunt = GauntTable::new(0, 0).unwrap();
    assert!(matches!(
        table.q_value(&gaunt, 0, 1, 0, 0, [0.0, 0.0, 1.0]),
        Err(PairTransformError::InvalidComponent { .. })
    ));
    assert!(matches!(
        table.q_value(&gaunt, 0, 0, 0, 0, [f64::NAN, 0.0, 0.0]),
        Err(PairTransformError::NonFiniteVector { index: 0 })
    ));
    assert!(matches!(
        table.q_value(&gaunt, 0, 0, 0, 0, [0.0, 0.0, 2.0]),
        Err(PairTransformError::Bessel(
            tenro_atomdata::BesselError::OutOfRange { .. }
        ))
    ));
    assert!(matches!(
        OverlapTransform::from_partial_waves(
            &grid,
            &[0],
            &[vec![0.0; grid.len()]],
            &[],
            1.0,
            DEFAULT_Q_SPACING
        ),
        Err(PairTransformError::PartialWaveCountMismatch { .. })
    ));
    let _ = ComplexValue::new(0.0, 0.0);
}

#[test]
fn shared_pair_transforms_are_bitwise_equal_to_individual_bessel_tables() {
    let grid = RadialGrid::linear(61, 0.0, 5.0).unwrap();
    let channel_l = [0usize, 0, 1, 1, 2, 2];
    let q_max = 2.0;
    let spacing = 0.05;
    let qs = [0.0, 0.05, 0.137, 0.725, 1.5, 1.999, q_max];

    // Augmentation transform: 2s2p2d species with distinct pair functions and one
    // identically zero function.
    let mut functions = Vec::new();
    for i in 0..channel_l.len() {
        for j in i..channel_l.len() {
            let li = channel_l[i];
            let lj = channel_l[j];
            let a = 0.8 + 0.15 * (i + j) as f64;
            for l in (li.abs_diff(lj)..=li + lj).step_by(2) {
                let values = if i == 4 && j == 5 && l == 4 {
                    vec![0.0; grid.len()]
                } else {
                    grid.r()
                        .iter()
                        .map(|&r| r.powi(l as i32) * (-a * r * r).exp())
                        .collect()
                };
                functions.push(PairRadialFunction {
                    channel_i: i,
                    channel_j: j,
                    l,
                    values,
                });
            }
        }
    }
    let augmentation =
        AugmentationTransform::from_pair_functions(&grid, &channel_l, &functions, q_max, spacing)
            .unwrap();
    for function in &functions {
        let reference =
            BesselTransformTable::new(&grid, &function.values, function.l, q_max, spacing).unwrap();
        assert_eq!(
            augmentation.q_spacing().to_bits(),
            reference.q_spacing().to_bits()
        );
        for &q in &qs {
            let got_v = augmentation
                .radial_value(function.channel_i, function.channel_j, function.l, q)
                .unwrap();
            let exp_v = reference.value(q).unwrap();
            assert_eq!(
                got_v.to_bits(),
                exp_v.to_bits(),
                "augmentation value mismatch at ({}, {}, l={}, q={q})",
                function.channel_i,
                function.channel_j,
                function.l,
            );
            let got_d = augmentation
                .radial_derivative(function.channel_i, function.channel_j, function.l, q)
                .unwrap();
            let exp_d = reference.derivative(q).unwrap();
            assert_eq!(
                got_d.to_bits(),
                exp_d.to_bits(),
                "augmentation derivative mismatch at ({}, {}, l={}, q={q})",
                function.channel_i,
                function.channel_j,
                function.l,
            );
        }
    }

    // Overlap transform from partial waves: 2s2p2d species with one channel
    // having identical all-electron and smooth waves (identically zero diagonal
    // difference).
    let all_electron: Vec<Vec<f64>> = channel_l
        .iter()
        .enumerate()
        .map(|(idx, &l)| {
            let a = 0.9 + 0.12 * idx as f64;
            grid.r()
                .iter()
                .map(|&r| r.powi(l as i32) * (-a * r * r).exp())
                .collect()
        })
        .collect();
    let mut smooth: Vec<Vec<f64>> = channel_l
        .iter()
        .enumerate()
        .map(|(idx, &l)| {
            let a = 1.4 + 0.12 * idx as f64;
            grid.r()
                .iter()
                .map(|&r| 0.6 * r.powi(l as i32) * (-a * r * r).exp())
                .collect()
        })
        .collect();
    smooth[5] = all_electron[5].clone();

    let overlap = OverlapTransform::from_partial_waves(
        &grid,
        &channel_l,
        &all_electron,
        &smooth,
        q_max,
        spacing,
    )
    .unwrap();
    for i in 0..channel_l.len() {
        for j in i..channel_l.len() {
            let difference: Vec<f64> = (0..grid.len())
                .map(|idx| {
                    all_electron[i][idx] * all_electron[j][idx] - smooth[i][idx] * smooth[j][idx]
                })
                .collect();
            let li = channel_l[i];
            let lj = channel_l[j];
            for l in (li.abs_diff(lj)..=li + lj).step_by(2) {
                let reference =
                    BesselTransformTable::new(&grid, &difference, l, q_max, spacing).unwrap();
                for &q in &qs {
                    assert_eq!(
                        overlap.radial_value(i, j, l, q).unwrap().to_bits(),
                        reference.value(q).unwrap().to_bits(),
                        "overlap value mismatch at ({i}, {j}, l={l}, q={q})",
                    );
                    assert_eq!(
                        overlap.radial_derivative(i, j, l, q).unwrap().to_bits(),
                        reference.derivative(q).unwrap().to_bits(),
                        "overlap derivative mismatch at ({i}, {j}, l={l}, q={q})",
                    );
                }
            }
        }
    }

    // Non-dividing spacing (q_max = 3.0, spacing = 3.0 / 29.0) matches
    // BesselTransformTable::new bitwise.
    let odd_q_max = 3.0;
    let odd_spacing = 3.0 / 29.0;
    let single = [PairRadialFunction {
        channel_i: 0,
        channel_j: 0,
        l: 0,
        values: gaussian(&grid, 1.0),
    }];
    let aug_odd =
        AugmentationTransform::from_pair_functions(&grid, &[0], &single, odd_q_max, odd_spacing)
            .unwrap();
    let ref_odd =
        BesselTransformTable::new(&grid, &single[0].values, 0, odd_q_max, odd_spacing).unwrap();
    assert_eq!(aug_odd.q_spacing().to_bits(), ref_odd.q_spacing().to_bits());
    for &q in &[0.0, 0.37, 1.5, odd_q_max] {
        assert_eq!(
            aug_odd.radial_value(0, 0, 0, q).unwrap().to_bits(),
            ref_odd.value(q).unwrap().to_bits()
        );
        assert_eq!(
            aug_odd.radial_derivative(0, 0, 0, q).unwrap().to_bits(),
            ref_odd.derivative(q).unwrap().to_bits()
        );
    }
}
