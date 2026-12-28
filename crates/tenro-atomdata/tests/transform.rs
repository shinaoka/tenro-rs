use std::f64::consts::PI;

use tenro_atomdata::bessel::DEFAULT_Q_SPACING;
use tenro_atomdata::transform::{
    AugmentationTransform, ComplexValue, OverlapTransform, PairRadialFunction, PairTransformError,
};
use tenro_atomdata::{GauntTable, RadialGrid};

fn grid() -> RadialGrid {
    RadialGrid::linear(4001, 0.0, 6.0).unwrap()
}

fn gaussian(grid: &RadialGrid, a: f64) -> Vec<f64> {
    grid.r().iter().map(|&r| (-a * r * r).exp()).collect()
}

fn assert_close(actual: f64, expected: f64, tol: f64, what: &str) {
    let diff = (actual - expected).abs();
    assert!(
        diff <= tol,
        "{what}: actual {actual:.17e}, expected {expected:.17e}, diff {diff:.3e} > {tol:.3e}"
    );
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
