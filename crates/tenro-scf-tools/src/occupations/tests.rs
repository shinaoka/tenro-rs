use super::*;

#[test]
fn gaussian_root_independent_of_bracket() {
    let eigenvalues = [0.0, 40.0];
    let slots = [KsBands {
        k: 0,
        spin: 0,
        weight: 1.0,
        eigenvalues: &eigenvalues,
    }];
    let spectrum = Spectrum::new(&slots, 1.0, 1.0, 1.0);
    let from_none = find_monotonic_root(&spectrum, Smearing::Gaussian, None).unwrap();
    let from_left =
        find_monotonic_root(&spectrum, Smearing::Gaussian, Some((-100.0, 0.0))).unwrap();
    let from_right =
        find_monotonic_root(&spectrum, Smearing::Gaussian, Some((0.0, 100.0))).unwrap();
    for root in [from_none, from_left, from_right] {
        assert!((root - 20.0).abs() <= 1e-9, "root {root}");
    }
}

#[test]
fn gaussian_root_independent_of_energy_origin() {
    let eigenvalues = [0.0, 40.0];
    let shifted = [1.0e6, 1.0e6 + 40.0];
    let slots = [KsBands {
        k: 0,
        spin: 0,
        weight: 1.0,
        eigenvalues: &eigenvalues,
    }];
    let shifted_slots = [KsBands {
        k: 0,
        spin: 0,
        weight: 1.0,
        eigenvalues: &shifted,
    }];
    let base = Spectrum::new(&slots, 1.0, 1.0, 1.0);
    let shifted = Spectrum::new(&shifted_slots, 1.0, 1.0, 1.0);
    let root = find_monotonic_root(&base, Smearing::Gaussian, None).unwrap();
    let shifted_root = find_monotonic_root(&shifted, Smearing::Gaussian, None).unwrap();
    assert!((base.root_to_mu(root) - 20.0).abs() <= 1e-9);
    assert!((shifted.root_to_mu(shifted_root) - (1.0e6 + 20.0)).abs() <= 1e-6);
}

#[test]
fn erfc_accuracy() {
    let cases = [
        (-2.0, 1.995_322_265_018_952_8),
        (-1.0, 1.842_700_792_949_715),
        (-0.5, 1.520_499_877_813_046_5),
        (0.0, 1.0),
        (0.5, 0.479_500_122_186_953_5),
        (1.0, 0.157_299_207_050_285_13),
        (1.5, 0.033_894_853_524_689_274),
        (2.0, 0.004_677_734_981_047_265),
        (3.0, 2.209_049_699_858_543_8e-5),
        (5.0, 1.537_459_794_428_035_1e-12),
        (10.0, 2.088_487_583_762_545e-45),
    ];
    for (x, expected) in cases {
        let actual = erfc(x);
        assert!(
            (actual - expected).abs() <= 1e-13 * expected.abs().max(1e-300),
            "erfc({x}) = {actual:e}, expected {expected:e}"
        );
    }
}

#[test]
fn mp_log_tail_large_matches_direct_formula() {
    for a in [2.0, 3.0, 5.0, 10.0, 20.0, 25.0] {
        let direct = (0.5 * erfc(a) - a * (-a * a).exp() / (2.0 * SQRT_PI))
            .abs()
            .ln();
        let actual = mp_log_tail_large(a);
        assert!(
            (actual - direct).abs() <= 1e-12 * direct.abs().max(1.0),
            "a = {a}: actual {actual:.16e}, direct {direct:.16e}"
        );
    }
    // Smooth across the a = 2.0 switch in tail_log_magnitude.
    let (_, below) = tail_log_magnitude(Smearing::MethfesselPaxton, 2.0 - 1e-12).unwrap();
    let (_, above) = tail_log_magnitude(Smearing::MethfesselPaxton, 2.0 + 1e-12).unwrap();
    assert!((above - below).abs() < 1e-10, "below {below} above {above}");
}

#[test]
fn derivative_log_magnitude_matches_direct_formula() {
    assert_eq!(derivative_log_magnitude(Smearing::Fixed, 0.0), None);
    let xs = [
        -20.0, -5.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 5.0, 20.0,
    ];
    for smearing in [
        Smearing::Gaussian,
        Smearing::FermiDirac,
        Smearing::MethfesselPaxton,
        Smearing::MarzariVanderbilt,
    ] {
        for x in xs {
            let direct = -smearing.occupation_derivative(x);
            let expected_sign = if direct > 0.0 { 1 } else { -1 };
            let (sign, log_mag) = derivative_log_magnitude(smearing, x)
                .unwrap_or_else(|| panic!("{smearing:?} at x={x} returned None"));
            assert_eq!(sign, expected_sign, "{smearing:?} at x={x}");
            let expected_log = direct.abs().ln();
            assert!(
                (log_mag - expected_log).abs() <= 1e-12 * expected_log.abs().max(1.0),
                "{smearing:?} at x={x}: log_mag {log_mag:.16e}, expected {expected_log:.16e}"
            );
        }
    }

    // Wide-gap MV derivative sign stays nonzero and switches across the
    // residual minimum even when `derivative_u` underflows to 0.0.
    let eigenvalues = [0.0, 100.0];
    let slots = [KsBands {
        k: 0,
        spin: 0,
        weight: 1.0,
        eigenvalues: &eigenvalues,
    }];
    let spectrum = Spectrum::new(&slots, 1.0, 1.0, 1.0);
    assert_eq!(
        spectrum.derivative_u(Smearing::MarzariVanderbilt, 50.0),
        0.0
    );
    assert_eq!(
        spectrum.derivative_sign(Smearing::MarzariVanderbilt, 50.0),
        Sign::Negative
    );
    assert_eq!(
        spectrum.derivative_sign(Smearing::MarzariVanderbilt, 51.0),
        Sign::Positive
    );
}
