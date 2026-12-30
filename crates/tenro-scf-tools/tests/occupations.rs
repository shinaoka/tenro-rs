use tenro_scf_tools::{
    KsBands, OccupationsError, OccupationsInput, Smearing, Warning, occupations,
};

fn assert_close(actual: f64, expected: f64, tol: f64) {
    assert!(
        (actual - expected).abs() <= tol,
        "actual {actual:.16e} expected {expected:.16e} diff {:.3e} tol {tol:.3e}",
        (actual - expected).abs()
    );
}

fn smeared_schemes() -> [Smearing; 4] {
    [
        Smearing::Gaussian,
        Smearing::FermiDirac,
        Smearing::MethfesselPaxton,
        Smearing::MarzariVanderbilt,
    ]
}

fn run_single(
    eigenvalues: &[f64],
    weight: f64,
    spin_degeneracy: f64,
    electron_count: f64,
    smearing: Smearing,
    width: f64,
) -> Result<tenro_scf_tools::Occupations, OccupationsError> {
    let slots = [KsBands {
        k: 0,
        spin: 0,
        weight,
        eigenvalues,
    }];
    occupations(&OccupationsInput {
        slots: &slots,
        spin_degeneracy,
        electron_count,
        smearing,
        width,
    })
}

#[test]
fn smearing_formulas_and_entropy_pair() {
    // Values at x = 0.
    assert_close(Smearing::Gaussian.occupation(0.0), 0.5, 1e-15);
    assert_close(
        Smearing::Gaussian.entropy(0.0),
        -1.0 / (2.0 * std::f64::consts::PI.sqrt()),
        1e-15,
    );
    assert_close(Smearing::FermiDirac.occupation(0.0), 0.5, 1e-15);
    assert_close(
        Smearing::FermiDirac.entropy(0.0),
        -std::f64::consts::LN_2,
        1e-15,
    );
    assert_close(Smearing::MethfesselPaxton.occupation(0.0), 0.5, 1e-15);
    assert_close(
        Smearing::MethfesselPaxton.entropy(0.0),
        -1.0 / (4.0 * std::f64::consts::PI.sqrt()),
        1e-15,
    );
    assert_close(
        Smearing::MarzariVanderbilt.occupation(0.0),
        0.40062597845060044,
        1e-14,
    );
    assert_close(
        Smearing::MarzariVanderbilt.entropy(0.0),
        -0.17109914015610974,
        1e-14,
    );

    // Methfessel-Paxton occupations are not cut off at zero and may exceed
    // one in the opposite tail.
    assert!(Smearing::MethfesselPaxton.occupation(1.5) < 0.0);
    assert!(Smearing::MethfesselPaxton.occupation(-1.0) > 1.0);

    // The pair relation g'(x) = -x f'(x), and the analytic derivative
    // against a central difference.
    let points = [-3.0, -1.5, -0.3, 0.2, 1.0, 2.5];
    let h = 1e-5;
    for smearing in smeared_schemes() {
        for &x in &points {
            let f_prime = smearing.occupation_derivative(x);
            let f_diff = (smearing.occupation(x + h) - smearing.occupation(x - h)) / (2.0 * h);
            assert_close(f_prime, f_diff, 1e-7);

            let g_prime = (smearing.entropy(x + h) - smearing.entropy(x - h)) / (2.0 * h);
            assert_close(g_prime, -x * f_prime, 1e-7);
        }
    }
}

#[test]
fn scaling_levels_and_width_scales_free_energy_only() {
    let e0 = [-1.2, -0.3, 0.4, 1.1];
    let e1 = [-0.9, 0.0, 0.7, 1.5];
    let weights = [0.35, 0.65];
    let width = 0.7;
    let scale = 3.0;
    let target = 2.3;

    let slots = [
        KsBands {
            k: 0,
            spin: 0,
            weight: weights[0],
            eigenvalues: &e0,
        },
        KsBands {
            k: 1,
            spin: 0,
            weight: weights[1],
            eigenvalues: &e1,
        },
    ];
    let e0_scaled: Vec<f64> = e0.iter().map(|x| x * scale).collect();
    let e1_scaled: Vec<f64> = e1.iter().map(|x| x * scale).collect();
    let slots_scaled = [
        KsBands {
            k: 0,
            spin: 0,
            weight: weights[0],
            eigenvalues: &e0_scaled,
        },
        KsBands {
            k: 1,
            spin: 0,
            weight: weights[1],
            eigenvalues: &e1_scaled,
        },
    ];

    for smearing in smeared_schemes() {
        let base = occupations(&OccupationsInput {
            slots: &slots,
            spin_degeneracy: 2.0,
            electron_count: target,
            smearing,
            width,
        })
        .unwrap();
        let scaled = occupations(&OccupationsInput {
            slots: &slots_scaled,
            spin_degeneracy: 2.0,
            electron_count: target,
            smearing,
            width: width * scale,
        })
        .unwrap();
        for (a, b) in base.f.iter().zip(scaled.f.iter()) {
            assert_close(*b, *a, 1e-12);
        }
        for (a, b) in base.weighted.iter().zip(scaled.weighted.iter()) {
            assert_close(*b, *a, 1e-12);
        }
        assert_close(
            scaled.chemical_potential,
            base.chemical_potential * scale,
            1e-10,
        );
        assert_close(scaled.entropy_term, base.entropy_term * scale, 1e-10);
        assert_close(scaled.free_energy, base.free_energy * scale, 1e-10);
        assert_close(scaled.electron_count, base.electron_count, 1e-12);
    }

    // Fixed occupations as well.
    let base = occupations(&OccupationsInput {
        slots: &slots,
        spin_degeneracy: 2.0,
        electron_count: 2.0,
        smearing: Smearing::Fixed,
        width: 0.0,
    })
    .unwrap();
    let scaled = occupations(&OccupationsInput {
        slots: &slots_scaled,
        spin_degeneracy: 2.0,
        electron_count: 2.0,
        smearing: Smearing::Fixed,
        width: 0.0,
    })
    .unwrap();
    assert_eq!(base.f, scaled.f);
    assert_eq!(base.weighted, scaled.weighted);
    assert_close(
        scaled.chemical_potential,
        base.chemical_potential * scale,
        1e-12,
    );
    assert_close(scaled.free_energy, base.free_energy * scale, 1e-12);
    assert_close(scaled.entropy_term, 0.0, 1e-15);
}

#[test]
fn electron_number_and_band_sum_match_explicit_sums() {
    let e0 = [-1.0, -0.2, 0.6];
    let e1 = [-0.7, 0.1, 0.9];
    let weights = [0.25, 0.75];
    let target = 1.6;

    // Two spin channels supplied separately, unequal k weights.
    let slots = [
        KsBands {
            k: 0,
            spin: 0,
            weight: weights[0],
            eigenvalues: &e0,
        },
        KsBands {
            k: 0,
            spin: 1,
            weight: weights[0],
            eigenvalues: &e1,
        },
        KsBands {
            k: 1,
            spin: 0,
            weight: weights[1],
            eigenvalues: &e1,
        },
        KsBands {
            k: 1,
            spin: 1,
            weight: weights[1],
            eigenvalues: &e0,
        },
    ];
    for smearing in smeared_schemes() {
        let result = occupations(&OccupationsInput {
            slots: &slots,
            spin_degeneracy: 1.0,
            electron_count: target,
            smearing,
            width: 0.8,
        })
        .unwrap();
        assert_close(result.electron_count, target, 1e-12);
        let mut explicit_n = 0.0;
        let mut explicit_band_sum = 0.0;
        let mut index = 0;
        for slot in slots {
            for &eps in slot.eigenvalues {
                assert_close(result.weighted[index], slot.weight * result.f[index], 1e-14);
                explicit_n += result.weighted[index];
                explicit_band_sum += result.weighted[index] * eps;
                index += 1;
            }
        }
        assert_close(result.electron_count, explicit_n, 1e-14);
        assert_close(result.band_sum, explicit_band_sum, 1e-13);
        assert_close(
            result.free_energy,
            result.band_sum + result.entropy_term,
            1e-14,
        );
    }

    // Unpolarized spin degeneracy two, with unequal k weights.
    let slots_unpol = [
        KsBands {
            k: 0,
            spin: 0,
            weight: weights[0],
            eigenvalues: &e0,
        },
        KsBands {
            k: 1,
            spin: 0,
            weight: weights[1],
            eigenvalues: &e1,
        },
    ];
    for smearing in smeared_schemes() {
        let result = occupations(&OccupationsInput {
            slots: &slots_unpol,
            spin_degeneracy: 2.0,
            electron_count: 2.7,
            smearing,
            width: 0.6,
        })
        .unwrap();
        assert_close(result.electron_count, 2.7, 1e-12);
        let mut explicit_n = 0.0;
        for (i, slot) in slots_unpol.iter().enumerate() {
            for (j, _) in slot.eigenvalues.iter().enumerate() {
                let idx = i * 3 + j;
                assert_close(result.weighted[idx], slot.weight * result.f[idx], 1e-14);
                explicit_n += result.weighted[idx];
            }
        }
        assert_close(result.electron_count, explicit_n, 1e-14);
    }
}

#[test]
fn fixed_occupations_gap_and_errors() {
    let e0 = [0.0, 0.5];
    let e1 = [0.1, 0.6];
    let slots = [
        KsBands {
            k: 0,
            spin: 0,
            weight: 0.4,
            eigenvalues: &e0,
        },
        KsBands {
            k: 1,
            spin: 0,
            weight: 0.6,
            eigenvalues: &e1,
        },
    ];
    let result = occupations(&OccupationsInput {
        slots: &slots,
        spin_degeneracy: 2.0,
        electron_count: 2.0,
        smearing: Smearing::Fixed,
        width: 0.0,
    })
    .unwrap();
    assert_eq!(result.f.as_slice(), &[2.0, 0.0, 2.0, 0.0]);
    assert_eq!(result.weighted.as_slice(), &[0.8, 0.0, 1.2, 0.0]);
    assert_close(result.electron_count, 2.0, 1e-14);
    assert_close(result.chemical_potential, 0.1, 1e-14);
    assert_close(result.band_sum, 0.12, 1e-14);
    assert_close(result.free_energy, 0.12, 1e-14);
    assert_close(result.entropy_term, 0.0, 1e-15);
    assert_eq!(result.gap, Some((0.1, 0.5)));

    let error = occupations(&OccupationsInput {
        slots: &slots,
        spin_degeneracy: 2.0,
        electron_count: 1.0,
        smearing: Smearing::Fixed,
        width: 0.0,
    })
    .unwrap_err();
    assert!(matches!(
        error,
        OccupationsError::FixedOccupationsIncompatible { .. }
    ));

    let error = occupations(&OccupationsInput {
        slots: &slots,
        spin_degeneracy: 2.0,
        electron_count: 5.0,
        smearing: Smearing::Fixed,
        width: 0.0,
    })
    .unwrap_err();
    assert!(matches!(error, OccupationsError::TooFewBands { .. }));

    // Unequal spin populations: fill the lowest levels across both spin
    // channels, which gives the gap (1, 2) here.
    let up = [0.0, 1.0, 10.0];
    let down = [2.0, 3.0, 11.0];
    let spin_slots = [
        KsBands {
            k: 0,
            spin: 0,
            weight: 1.0,
            eigenvalues: &up,
        },
        KsBands {
            k: 0,
            spin: 1,
            weight: 1.0,
            eigenvalues: &down,
        },
    ];
    let result = occupations(&OccupationsInput {
        slots: &spin_slots,
        spin_degeneracy: 1.0,
        electron_count: 2.0,
        smearing: Smearing::Fixed,
        width: 0.0,
    })
    .unwrap();
    assert_eq!(result.f.as_slice(), &[1.0, 1.0, 0.0, 0.0, 0.0, 0.0]);
    assert_close(result.electron_count, 2.0, 1e-12);
    assert_eq!(result.gap, Some((1.0, 2.0)));
    assert_close(result.chemical_potential, 1.0, 1e-15);

    // An odd electron number is allowed when the spin channels are separate.
    let odd = occupations(&OccupationsInput {
        slots: &spin_slots,
        spin_degeneracy: 1.0,
        electron_count: 1.0,
        smearing: Smearing::Fixed,
        width: 0.0,
    })
    .unwrap();
    assert_eq!(odd.f.as_slice(), &[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    assert_close(odd.electron_count, 1.0, 1e-12);
    assert_eq!(odd.gap, Some((0.0, 1.0)));

    // A tolerance just outside 1e-12 is not accepted silently.
    let e = [0.0, 1.0];
    let tight = [KsBands {
        k: 0,
        spin: 0,
        weight: 1.0,
        eigenvalues: &e,
    }];
    let error = occupations(&OccupationsInput {
        slots: &tight,
        spin_degeneracy: 2.0,
        electron_count: 2.0 + 1.5e-12,
        smearing: Smearing::Fixed,
        width: 0.0,
    })
    .unwrap_err();
    assert!(matches!(
        error,
        OccupationsError::FixedOccupationsIncompatible { .. }
    ));
}

#[test]
fn too_few_bands_is_an_error() {
    let e = [0.0];
    let slots = [KsBands {
        k: 0,
        spin: 0,
        weight: 1.0,
        eigenvalues: &e,
    }];
    for smearing in smeared_schemes() {
        let error = occupations(&OccupationsInput {
            slots: &slots,
            spin_degeneracy: 1.0,
            electron_count: 1.0,
            smearing,
            width: 0.5,
        })
        .unwrap_err();
        assert!(matches!(error, OccupationsError::TooFewBands { .. }));
    }
}

#[test]
fn free_energy_derivative_equals_chemical_potential() {
    let e0 = [-1.0, -0.3, 0.5];
    let e1 = [-0.8, 0.1, 0.8];
    let slots = [
        KsBands {
            k: 0,
            spin: 0,
            weight: 0.35,
            eigenvalues: &e0,
        },
        KsBands {
            k: 1,
            spin: 0,
            weight: 0.65,
            eigenvalues: &e1,
        },
    ];
    let width = 0.7;
    let target = 2.3;
    let h = 1e-5;
    for smearing in smeared_schemes() {
        let run = |n: f64| {
            occupations(&OccupationsInput {
                slots: &slots,
                spin_degeneracy: 2.0,
                electron_count: n,
                smearing,
                width,
            })
            .unwrap()
        };
        let at = run(target);
        let plus = run(target + h);
        let minus = run(target - h);
        let derivative = (plus.free_energy - minus.free_energy) / (2.0 * h);
        assert_close(derivative, at.chemical_potential, 1e-6);
    }
}

#[test]
fn wide_gap_gaussian_mu_is_mid_gap() {
    let w = 1.0;
    let e = [0.0, 40.0 * w];
    let result = run_single(&e, 1.0, 1.0, 1.0, Smearing::Gaussian, w).unwrap();
    assert_close(result.chemical_potential, 20.0 * w, 1e-9);
    assert_close(result.electron_count, 1.0, 1e-12);

    // Methfessel-Paxton has a root at the same symmetric point.
    let result = run_single(&e, 1.0, 1.0, 1.0, Smearing::MethfesselPaxton, w).unwrap();
    assert_close(result.chemical_potential, 20.0 * w, 1e-9);
    assert_close(result.electron_count, 1.0, 1e-12);

    // Unequal k weights whose sum is one must not leave baseline rounding
    // noise in the electrons-minus-holes comparison.
    let slots = [
        KsBands {
            k: 0,
            spin: 0,
            weight: 0.7,
            eigenvalues: &e,
        },
        KsBands {
            k: 1,
            spin: 0,
            weight: 0.3,
            eigenvalues: &e,
        },
    ];
    let result = occupations(&OccupationsInput {
        slots: &slots,
        spin_degeneracy: 1.0,
        electron_count: 1.0,
        smearing: Smearing::Gaussian,
        width: w,
    })
    .unwrap();
    assert_close(result.chemical_potential, 20.0 * w, 1e-9);
    assert_close(result.electron_count, 1.0, 1e-12);
}

#[test]
fn nonmonotonic_multiple_roots_choose_nearest_to_gaussian() {
    // Two levels at +/-2w, one electron, one spin: Gaussian mu is 0;
    // first-order Methfessel-Paxton also has roots at about +/-1.1579.
    let w = 1.0;
    let e = [-2.0 * w, 2.0 * w];
    for smearing in [Smearing::MethfesselPaxton, Smearing::MarzariVanderbilt] {
        let result = run_single(&e, 1.0, 1.0, 1.0, smearing, w).unwrap();
        assert_close(result.electron_count, 1.0, 1e-12);
        if smearing == Smearing::MethfesselPaxton {
            assert_close(result.chemical_potential, 0.0, 1e-9);
        }
    }

    // Marzari-Vanderbilt with the same spectrum has three roots for this
    // target; the selected one is the root nearest the Gaussian reference.
    let result = run_single(&e, 1.0, 1.0, 1.035, Smearing::MarzariVanderbilt, w).unwrap();
    assert_close(result.electron_count, 1.035, 1e-12);
    assert_close(result.chemical_potential, 1.038151569271538, 1e-8);
}

#[test]
fn nonmonotonic_root_selection_and_merger_warning() {
    let w = 1.0;
    let e = [-2.0 * w, 1.0 * w];
    let smearing = Smearing::MethfesselPaxton;

    // Locate the local maximum of N(u) for the two-level spectrum.
    let n_value = |u: f64| smearing.occupation(-2.0 - u) + smearing.occupation(1.0 - u);
    let n_derivative = |u: f64| {
        -(smearing.occupation_derivative(-2.0 - u) + smearing.occupation_derivative(1.0 - u))
    };
    let mut lo = -1.0;
    let mut hi = -0.7;
    assert!(n_derivative(lo) > 0.0 && n_derivative(hi) < 0.0);
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if n_derivative(mid) > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let u_max = 0.5 * (lo + hi);
    let n_max = n_value(u_max);

    // Tangent root: accepted if N agrees within tolerance, with a slope
    // warning.
    let result = run_single(&e, 1.0, 1.0, n_max, smearing, w).unwrap();
    // The tangent root is accepted by its electron-number tolerance, so its
    // position is only as tight as the rounding of N near the extremum.
    assert_close(result.chemical_potential, u_max, 1e-5);
    assert_close(result.electron_count, n_max, 1e-12);
    assert!(
        result
            .warnings
            .iter()
            .any(|warning| matches!(warning, Warning::SmallOrNegativeSlope { .. }))
    );

    // Just below the maximum there are two roots near the merger; the
    // selection and warning respond to a small change on both sides.
    let below = run_single(&e, 1.0, 1.0, n_max - 1e-5, smearing, w).unwrap();
    assert_close(below.electron_count, n_max - 1e-5, 1e-12);
    assert!(
        below
            .warnings
            .iter()
            .any(|warning| matches!(warning, Warning::SmallOrNegativeSlope { .. }))
    );
    assert!(
        below
            .warnings
            .iter()
            .any(|warning| matches!(warning, Warning::NearlyEquidistantRoot { .. }))
    );

    let above = run_single(&e, 1.0, 1.0, n_max + 1e-5, smearing, w).unwrap();
    assert_close(above.electron_count, n_max + 1e-5, 1e-12);
    // Above the local maximum the two near roots have disappeared and the
    // nearest root is on the far side, so mu jumps across the merger.
    assert!(above.chemical_potential > 0.0);
    assert!(below.chemical_potential < -0.5);
}

#[test]
fn ambiguous_roots_are_an_error() {
    // Marzari-Vanderbilt, levels -2 and +2, one electron, weight 1:
    // at this target two roots are equally far from the Gaussian mu.
    let e = [-2.0, 2.0];
    let error = run_single(
        &e,
        1.0,
        1.0,
        1.0223743275049584,
        Smearing::MarzariVanderbilt,
        1.0,
    )
    .unwrap_err();
    assert!(matches!(
        error,
        OccupationsError::AmbiguousChemicalPotential { .. }
    ));
}

#[test]
fn top_band_distance_warning_uses_distance_not_occupation() {
    // Methfessel-Paxton occupation vanishes at x0 ~ 0.84188; a top band at
    // x0 must still be reported by its distance.
    let mut lo = 0.5;
    let mut hi = 1.0;
    let smearing = Smearing::MethfesselPaxton;
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if smearing.occupation(lo) * smearing.occupation(mid) <= 0.0 {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let x0 = 0.5 * (lo + hi);
    assert!(smearing.occupation(x0).abs() < 1e-15);

    let e = [0.0, x0];
    let result = run_single(&e, 1.0, 1.0, 0.5, smearing, 1.0).unwrap();
    assert_close(result.chemical_potential, 0.0, 1e-9);
    assert!(result.f[1].abs() < 1e-12);
    let found = result
        .warnings
        .iter()
        .find_map(|warning| match warning {
            Warning::TopBandTooClose { k, spin, distance } => Some((*k, *spin, *distance)),
            _ => None,
        })
        .expect("top band warning");
    assert_eq!(found.0, 0);
    assert_eq!(found.1, 0);
    assert_close(found.2, x0, 1e-9);
}

#[test]
fn adding_bands_does_not_change_mu_or_weighted_occupations() {
    let base = [-1.0, 0.0, 1.0];
    let extended = [-1.0, 0.0, 1.0, 40.0];
    let width = 1.0;
    let target = 1.2;
    for smearing in smeared_schemes() {
        let a = run_single(&base, 1.0, 1.0, target, smearing, width).unwrap();
        let b = run_single(&extended, 1.0, 1.0, target, smearing, width).unwrap();
        assert_close(b.chemical_potential, a.chemical_potential, 1e-9);
        for i in 0..a.weighted.len() {
            assert_close(b.weighted[i], a.weighted[i], 1e-11);
        }
        assert_close(b.electron_count, a.electron_count, 1e-12);
        assert_close(b.free_energy, a.free_energy, 1e-11);
    }
}

#[test]
fn top_band_warning_reports_each_slot() {
    let e_close = [0.0, 0.5];
    let e_far = [-1.0, 30.0];
    let slots = [
        KsBands {
            k: 0,
            spin: 0,
            weight: 0.4,
            eigenvalues: &e_far,
        },
        KsBands {
            k: 1,
            spin: 1,
            weight: 0.6,
            eigenvalues: &e_close,
        },
    ];
    let result = occupations(&OccupationsInput {
        slots: &slots,
        spin_degeneracy: 1.0,
        electron_count: 0.8,
        smearing: Smearing::Gaussian,
        width: 1.0,
    })
    .unwrap();
    let warnings: Vec<(usize, usize)> = result
        .warnings
        .iter()
        .filter_map(|warning| match warning {
            Warning::TopBandTooClose { k, spin, .. } => Some((*k, *spin)),
            _ => None,
        })
        .collect();
    assert_eq!(warnings, vec![(1, 1)]);
}

#[test]
fn wide_gap_mu_is_independent_of_weight_rounding() {
    let w = 1.0;
    let e = [0.0, 40.0 * w];
    let weight_sets = [
        vec![0.7, 0.3],
        vec![0.7, 0.2, 0.1],
        vec![1.0 / 49.0; 49],
        vec![1.0 / 300.0; 300],
    ];
    for smearing in smeared_schemes() {
        let mut reference = None;
        for weights in &weight_sets {
            let slots: Vec<KsBands> = weights
                .iter()
                .enumerate()
                .map(|(k, &weight)| KsBands {
                    k,
                    spin: 0,
                    weight,
                    eigenvalues: &e,
                })
                .collect();
            let result = occupations(&OccupationsInput {
                slots: &slots,
                spin_degeneracy: 1.0,
                electron_count: 1.0,
                smearing,
                width: w,
            })
            .unwrap();
            assert_close(result.electron_count, 1.0, 1e-12);
            if smearing == Smearing::Gaussian || smearing == Smearing::MethfesselPaxton {
                assert_close(result.chemical_potential, 20.0 * w, 1e-9);
            }
            if smearing == Smearing::MethfesselPaxton {
                assert_close(result.free_energy, 0.0, 1e-12);
            }
            match reference {
                None => reference = Some(result.chemical_potential),
                Some(mu) => assert_close(result.chemical_potential, mu, 1e-9),
            }
        }
    }

    // Uniform meshes 1..=300: the rounding of sum(1/nk) must not move mu.
    for nk in 1..=300usize {
        let weights = vec![1.0 / nk as f64; nk];
        let slots: Vec<KsBands> = weights
            .iter()
            .enumerate()
            .map(|(k, &weight)| KsBands {
                k,
                spin: 0,
                weight,
                eigenvalues: &e,
            })
            .collect();
        let result = occupations(&OccupationsInput {
            slots: &slots,
            spin_degeneracy: 1.0,
            electron_count: 1.0,
            smearing: Smearing::Gaussian,
            width: w,
        })
        .unwrap();
        assert_close(result.chemical_potential, 20.0 * w, 1e-9);
        assert_close(result.electron_count, 1.0, 1e-12);
    }
}

#[test]
fn wide_gap_mu_is_independent_of_empty_bands() {
    let width = 1.0;
    let base = [0.0, 100.0];
    let with_130 = [0.0, 100.0, 130.0];
    let with_170 = [0.0, 100.0, 170.0];
    for smearing in smeared_schemes() {
        let a = run_single(&base, 1.0, 1.0, 1.0, smearing, width).unwrap();
        let b = run_single(&with_130, 1.0, 1.0, 1.0, smearing, width).unwrap();
        let c = run_single(&with_170, 1.0, 1.0, 1.0, smearing, width).unwrap();
        assert_close(b.chemical_potential, a.chemical_potential, 1e-9);
        assert_close(c.chemical_potential, a.chemical_potential, 1e-9);
        assert_close(b.free_energy, a.free_energy, 1e-9);
        assert_close(c.free_energy, a.free_energy, 1e-9);
        assert_close(b.electron_count, 1.0, 1e-12);
        assert_close(c.electron_count, 1.0, 1e-12);
        if smearing != Smearing::MarzariVanderbilt {
            assert_close(a.chemical_potential, 50.0, 1e-9);
        }
    }
}

#[test]
fn methfessel_paxton_wide_insulator_gap_selects_root() {
    // 0.436 Ha gap (87w) at w = 0.005 Ha: the derivative underflows to zero
    // across the search window while the M-P residual still changes sign.
    let k0 = [-0.1, -0.01, 0.464, 0.541];
    let k1 = [-0.139, -0.009, 0.427, 0.512];
    let slots = [
        KsBands {
            k: 0,
            spin: 0,
            weight: 0.5,
            eigenvalues: &k0,
        },
        KsBands {
            k: 1,
            spin: 0,
            weight: 0.5,
            eigenvalues: &k1,
        },
    ];
    let result = occupations(&OccupationsInput {
        slots: &slots,
        spin_degeneracy: 2.0,
        electron_count: 4.0,
        smearing: Smearing::MethfesselPaxton,
        width: 0.005,
    })
    .unwrap();
    assert!(
        result.chemical_potential > -0.009 && result.chemical_potential < 0.427,
        "mu {}",
        result.chemical_potential
    );
    assert!(
        !result
            .warnings
            .iter()
            .any(|warning| matches!(warning, Warning::NearlyEquidistantRoot { .. })),
        "warnings {:?}",
        result.warnings
    );
}

#[test]
fn steep_metal_with_dense_band_converges_to_tolerance() {
    // Semicore states at -3.4 Ha or -20 Ha plus a dense 0.4 Ha wide band,
    // w = 0.005 Ha. The chemical potential lies inside the dense band at a
    // non-integer filling, so the origin must be near mu and the bracket
    // collapses to adjacent floats with a slope * ulp(mu) above 1e-12.
    let width = 0.005;
    let atoms = 512usize;
    let target = atoms as f64 * 11.3;
    for semicore in [-3.4, -20.0] {
        let mut base = Vec::new();
        for _ in 0..atoms {
            for _ in 0..9 {
                base.push(semicore);
            }
        }
        let band_levels = 5 * atoms;
        for j in 0..band_levels {
            base.push(-0.2 + 0.4 * j as f64 / (band_levels as f64 - 1.0));
        }
        base.sort_by(f64::total_cmp);
        let mut max_error = 0.0_f64;
        for k in 0..20 {
            let shift = 0.001 * k as f64;
            let shifted: Vec<f64> = base.iter().map(|x| x + shift).collect();
            let result = run_single(&shifted, 1.0, 1.0, target, Smearing::Gaussian, width)
                .unwrap_or_else(|error| panic!("semicore {semicore}, shift {shift}: {error:?}"));
            let error = (result.electron_count - target).abs();
            max_error = max_error.max(error);
            assert!(
                error <= 1e-12,
                "semicore {semicore}, shift {shift}: error {error:e}"
            );
            assert!(
                (result.chemical_potential - shift).abs() < 0.25,
                "semicore {semicore}, shift {shift}: mu {}",
                result.chemical_potential
            );
        }
        assert!(max_error <= 1e-12, "max error {max_error:e}");
    }
}

#[test]
fn marzari_vanderbilt_wide_gap_mu_and_free_energy() {
    let w = 1.0;
    for gap in [11.0, 12.0, 14.0, 20.0, 40.0, 100.0] {
        let base = [0.0, gap * w];
        let with_empty = [0.0, gap * w, 130.0];
        let a = run_single(&base, 1.0, 1.0, 1.0, Smearing::MarzariVanderbilt, w).unwrap();
        let b = run_single(&with_empty, 1.0, 1.0, 1.0, Smearing::MarzariVanderbilt, w).unwrap();
        for result in [&a, &b] {
            assert_close(result.electron_count, 1.0, 1e-12);
            assert!(
                result.chemical_potential > 0.0 && result.chemical_potential < gap * w,
                "gap {gap}: mu {}",
                result.chemical_potential
            );
            assert!(
                result.free_energy.abs() <= 1e-12,
                "gap {gap}: F {:.3e}",
                result.free_energy
            );
        }
        assert_close(b.chemical_potential, a.chemical_potential, 1e-9);
        assert_close(b.free_energy, a.free_energy, 1e-12);
    }

    // Realistic insulator: 8 k points, 4 filled bands, gap above 0.2 Ha,
    // w = 0.005 Ha (a 40-width gap).
    let eigenvalues = [-0.05, -0.04, -0.03, -0.02, 0.18];
    let slots: Vec<KsBands> = (0..8)
        .map(|k| KsBands {
            k,
            spin: 0,
            weight: 1.0 / 8.0,
            eigenvalues: &eigenvalues,
        })
        .collect();
    let result = occupations(&OccupationsInput {
        slots: &slots,
        spin_degeneracy: 2.0,
        electron_count: 8.0,
        smearing: Smearing::MarzariVanderbilt,
        width: 0.005,
    })
    .unwrap();
    assert_close(result.electron_count, 8.0, 1e-12);
    assert!(
        result.chemical_potential > -0.02 && result.chemical_potential < 0.18,
        "mu {}",
        result.chemical_potential
    );
    assert_close(result.free_energy, -0.28, 1e-12);
}

#[test]
fn marzari_vanderbilt_low_filling_finds_root() {
    let w = 1.0;
    let e = [0.0, 60.0];
    for target in [0.03, 0.0295, 0.029, 0.02, 0.01, 0.001] {
        let result = run_single(&e, 1.0, 1.0, target, Smearing::MarzariVanderbilt, w)
            .unwrap_or_else(|error| panic!("target {target}: {error:?}"));
        assert_close(result.electron_count, target, 1e-12);
        assert!(
            result.chemical_potential < -0.9,
            "target {target}: mu {}",
            result.chemical_potential
        );
    }

    // Many levels close to zero plus an empty level high above; the root lies
    // below the lower level by more than one width.
    let mut dense = Vec::new();
    for j in 0..80 {
        dense.push(-0.1 + 0.2 * j as f64 / 79.0);
    }
    dense.push(60.0);
    let result = run_single(&dense, 1.0, 1.0, 1.0, Smearing::MarzariVanderbilt, w).unwrap();
    assert_close(result.electron_count, 1.0, 1e-12);
    assert!(
        result.chemical_potential < -0.9,
        "mu {}",
        result.chemical_potential
    );
}

#[test]
fn missed_electron_number_tolerance_returns_not_converged() {
    // With a very large degeneracy, one representable step in mu changes the
    // electron number by more than 1e-12, so no returned mu can meet the
    // tolerance. The failure must be reported, not returned as Ok.
    let e = [0.0];
    let degeneracy = 1.0e8;
    let target = 0.3 * degeneracy + 0.123_456_789;
    let error = run_single(&e, 1.0, degeneracy, target, Smearing::Gaussian, 1.0).unwrap_err();
    assert!(
        matches!(error, OccupationsError::NotConverged { electron_count } if electron_count == target),
        "{error:?}"
    );
}

#[test]
fn nonmonotonic_search_keeps_the_nearest_bracketed_root() {
    let smearing = Smearing::MethfesselPaxton;
    let target = 301.9;
    let s = 0.1265;
    let mut e = vec![-700.0];
    for _ in 0..300 {
        e.push(s - 2.0);
    }
    for _ in 0..300 {
        e.push(s + 2.0);
    }
    e.sort_by(f64::total_cmp);
    let gaussian = run_single(&e, 1.0, 1.0, target, Smearing::Gaussian, 1.0).unwrap();
    let result = run_single(&e, 1.0, 1.0, target, smearing, 1.0).unwrap();
    assert_close(result.electron_count, target, 1e-12);
    // The nearest root is close to s, not the far root near -1.017.
    assert!((result.chemical_potential - s).abs() < 0.1);
    assert!((result.chemical_potential + 1.017).abs() > 0.5);
    assert!((result.chemical_potential - gaussian.chemical_potential).abs() < 0.3);
}

#[test]
fn too_few_bands_tolerates_weight_rounding() {
    let e = [0.0, 0.01, 0.02, 0.03];
    for nk in 1..=300usize {
        let weights = vec![1.0 / nk as f64; nk];
        let slots: Vec<KsBands> = weights
            .iter()
            .enumerate()
            .map(|(k, &weight)| KsBands {
                k,
                spin: 0,
                weight,
                eigenvalues: &e,
            })
            .collect();
        let error = occupations(&OccupationsInput {
            slots: &slots,
            spin_degeneracy: 2.0,
            electron_count: 8.0,
            smearing: Smearing::Gaussian,
            width: 0.5,
        })
        .unwrap_err();
        assert!(
            matches!(error, OccupationsError::TooFewBands { .. }),
            "nk = {nk}: {error:?}"
        );
    }
}

#[test]
fn invalid_inputs_are_typed_errors() {
    // Non-finite eigenvalues, for fixed and smeared schemes.
    for smearing in [Smearing::Fixed, Smearing::Gaussian, Smearing::FermiDirac] {
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let e = [0.0, 1.0, bad];
            let slots = [KsBands {
                k: 0,
                spin: 0,
                weight: 1.0,
                eigenvalues: &e,
            }];
            let error = occupations(&OccupationsInput {
                slots: &slots,
                spin_degeneracy: 2.0,
                electron_count: 2.0,
                smearing,
                width: 0.5,
            })
            .unwrap_err();
            assert!(
                matches!(error, OccupationsError::InvalidEigenvalue { .. }),
                "{smearing:?}, {bad}: {error:?}"
            );
        }
    }

    // Descending eigenvalues are rejected; degenerate levels are allowed.
    let descending = [1.0, 0.0];
    let slots = [KsBands {
        k: 0,
        spin: 0,
        weight: 1.0,
        eigenvalues: &descending,
    }];
    let error = occupations(&OccupationsInput {
        slots: &slots,
        spin_degeneracy: 1.0,
        electron_count: 1.0,
        smearing: Smearing::Gaussian,
        width: 0.5,
    })
    .unwrap_err();
    assert!(matches!(
        error,
        OccupationsError::UnsortedEigenvalues { .. }
    ));

    let degenerate = [0.0, 0.0];
    let slots = [KsBands {
        k: 0,
        spin: 0,
        weight: 1.0,
        eigenvalues: &degenerate,
    }];
    occupations(&OccupationsInput {
        slots: &slots,
        spin_degeneracy: 1.0,
        electron_count: 1.0,
        smearing: Smearing::Gaussian,
        width: 0.5,
    })
    .unwrap();

    // A positive-weight slot with no bands is an error; a zero-weight empty
    // slot is allowed.
    let empty: [f64; 0] = [];
    let occupied = [0.0, 1.0];
    let slots = [KsBands {
        k: 0,
        spin: 0,
        weight: 1.0,
        eigenvalues: &empty,
    }];
    let error = occupations(&OccupationsInput {
        slots: &slots,
        spin_degeneracy: 1.0,
        electron_count: 1.0,
        smearing: Smearing::Gaussian,
        width: 0.5,
    })
    .unwrap_err();
    assert!(matches!(error, OccupationsError::EmptySlot { index: 0 }));

    let slots = [
        KsBands {
            k: 0,
            spin: 0,
            weight: 1.0,
            eigenvalues: &occupied,
        },
        KsBands {
            k: 1,
            spin: 0,
            weight: 0.0,
            eigenvalues: &empty,
        },
    ];
    occupations(&OccupationsInput {
        slots: &slots,
        spin_degeneracy: 1.0,
        electron_count: 1.0,
        smearing: Smearing::Gaussian,
        width: 0.5,
    })
    .unwrap();
}

#[test]
fn fixed_occupations_warn_on_different_filled_band_counts() {
    let e0 = [0.0, 0.5, 0.9];
    let e1 = [0.1, 0.2, 0.25];
    let slots = [
        KsBands {
            k: 0,
            spin: 0,
            weight: 0.5,
            eigenvalues: &e0,
        },
        KsBands {
            k: 1,
            spin: 0,
            weight: 0.5,
            eigenvalues: &e1,
        },
    ];
    let result = occupations(&OccupationsInput {
        slots: &slots,
        spin_degeneracy: 2.0,
        electron_count: 4.0,
        smearing: Smearing::Fixed,
        width: 0.0,
    })
    .unwrap();
    assert_eq!(result.f.as_slice(), &[2.0, 0.0, 0.0, 2.0, 2.0, 2.0]);
    assert!(result.warnings.iter().any(|warning| matches!(
        warning,
        Warning::FixedFilledBandsDiffer {
            spin: 0,
            k: 1,
            filled: 3,
            reference_k: 0,
            reference_filled: 1,
        }
    )));
}

#[test]
fn adding_an_empty_band_does_not_change_small_slope_warning() {
    let smearing = Smearing::MethfesselPaxton;
    let e = [-2.0, 1.0];
    // Find a target near the local maximum of N(u), where the slope is small.
    let n_value = |u: f64| smearing.occupation(-2.0 - u) + smearing.occupation(1.0 - u);
    let n_derivative = |u: f64| {
        -(smearing.occupation_derivative(-2.0 - u) + smearing.occupation_derivative(1.0 - u))
    };
    let mut lo = -1.0;
    let mut hi = -0.7;
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if n_derivative(mid) > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let target = n_value(0.5 * (lo + hi));
    let base = run_single(&e, 1.0, 1.0, target, smearing, 1.0).unwrap();
    let extended_e = [-2.0, 1.0, 40.0];
    let extended = run_single(&extended_e, 1.0, 1.0, target, smearing, 1.0).unwrap();
    assert!(
        base.warnings
            .iter()
            .any(|w| matches!(w, Warning::SmallOrNegativeSlope { .. }))
    );
    assert!(
        extended
            .warnings
            .iter()
            .any(|w| matches!(w, Warning::SmallOrNegativeSlope { .. }))
    );
}

#[test]
fn subnormal_tail_gap_matches_independent_root() {
    // Regression test for #27: in the subnormal-tail window (gaps around
    // 50-54.6 w for Methfessel-Paxton and Gaussian, ~1420-1490 w for
    // Fermi-Dirac), raw tail sums lose subnormal precision or partially
    // underflow while remaining nonzero, so `mu` drifted by up to ~1e-2 w
    // unless the sign comparison switched to the log domain before subnormal
    // loss.
    let sqrt_pi = std::f64::consts::PI.sqrt();
    let log_add = |a: f64, b: f64| -> f64 {
        if a == f64::NEG_INFINITY {
            b
        } else if b == f64::NEG_INFINITY {
            a
        } else if a >= b {
            a + (b - a).exp().ln_1p()
        } else {
            b + (a - b).exp().ln_1p()
        }
    };
    // Independent asymptotic log-magnitude for Methfessel-Paxton (valid for
    // a >= 10 to machine precision, independent of the solver's implementation).
    let indep_mp_log_tail = |a: f64| -> f64 {
        let a2 = a * a;
        let inv_2a2 = 0.5 / a2;
        let mut term = 1.0;
        let mut series = 1.0;
        for k in 1..=12 {
            term *= -(2.0 * k as f64 - 1.0) * inv_2a2;
            series += term;
            if term.abs() <= 1e-18 {
                break;
            }
        }
        -a2 - (2.0 * sqrt_pi).ln() + (a - series / a).ln()
    };
    let indep_gauss_log_tail = |a: f64| -> f64 {
        let a2 = a * a;
        let inv_2a2 = 0.5 / a2;
        let mut term = 1.0;
        let mut series = 1.0;
        for k in 1..=12 {
            term *= -(2.0 * k as f64 - 1.0) * inv_2a2;
            series += term;
            if term.abs() <= 1e-18 {
                break;
            }
        }
        -a2 - (2.0 * sqrt_pi * a).ln() + series.ln()
    };

    let independent_root = |slots: &[KsBands<'_>],
                            spin_deg: f64,
                            w: f64,
                            lo_mu: f64,
                            hi_mu: f64,
                            log_tail: &dyn Fn(f64) -> f64,
                            mp_signs: bool|
     -> f64 {
        let mut lo = lo_mu;
        let mut hi = hi_mu;
        for _ in 0..120 {
            let mid = 0.5 * (lo + hi);
            let mut lp = f64::NEG_INFINITY;
            let mut ln = f64::NEG_INFINITY;
            for slot in slots {
                let lw = (slot.weight * spin_deg).ln();
                for &eps in slot.eigenvalues {
                    let x = (eps - mid) / w;
                    let lm = log_tail(x.abs());
                    let positive = if mp_signs { x < 0.0 } else { x >= 0.0 };
                    if positive {
                        lp = log_add(lp, lw + lm);
                    } else {
                        ln = log_add(ln, lw + lm);
                    }
                }
            }
            // MP residual decreases across the gap (positive near VBM,
            // negative near CBM); Gaussian/FD residual increases across
            // the gap (negative near VBM, positive near CBM).
            let move_lo = if mp_signs { lp > ln } else { lp < ln };
            if move_lo {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        0.5 * (lo + hi)
    };

    // Tolerance of 1e-11 w (the pre-fix drift reaches ~6e-3 w to 1.6e-2 w).
    let tol_w = 1e-11;
    let w = 0.005;

    // Asymmetric 2-k-point insulators across 50-54.5 w where the VBM is on k0
    // and the CBM is on k1, covering both moderate and strongly unequal weights.
    for gap_w in [50.0, 52.0, 53.5, 54.0, 54.4, 54.5] {
        for k0_weight in [0.25, 0.01, 1e-4, 1e-6] {
            let k0 = [-0.1, 0.0, (gap_w + 4.0) * w, (gap_w + 8.0) * w];
            let k1 = [-0.1, -4.0 * w, gap_w * w, (gap_w + 6.0) * w];
            let slots = [
                KsBands {
                    k: 0,
                    spin: 0,
                    weight: k0_weight,
                    eigenvalues: &k0,
                },
                KsBands {
                    k: 1,
                    spin: 0,
                    weight: 1.0 - k0_weight,
                    eigenvalues: &k1,
                },
            ];

            let mp = occupations(&OccupationsInput {
                slots: &slots,
                spin_degeneracy: 2.0,
                electron_count: 4.0,
                smearing: Smearing::MethfesselPaxton,
                width: w,
            })
            .unwrap();
            let mp_expected = independent_root(
                &slots,
                2.0,
                w,
                10.0 * w,
                (gap_w - 10.0) * w,
                &indep_mp_log_tail,
                true,
            );
            assert_close(mp.chemical_potential / w, mp_expected / w, tol_w);
            assert_close(mp.electron_count, 4.0, 1e-12);
            assert!(
                !mp.warnings
                    .iter()
                    .any(|warning| matches!(warning, Warning::NearlyEquidistantRoot { .. })),
                "gap {gap_w}w weight {k0_weight}: warnings {:?}",
                mp.warnings
            );

            let gauss = occupations(&OccupationsInput {
                slots: &slots,
                spin_degeneracy: 2.0,
                electron_count: 4.0,
                smearing: Smearing::Gaussian,
                width: w,
            })
            .unwrap();
            let gauss_expected = independent_root(
                &slots,
                2.0,
                w,
                10.0 * w,
                (gap_w - 10.0) * w,
                &indep_gauss_log_tail,
                false,
            );
            assert_close(gauss.chemical_potential / w, gauss_expected / w, tol_w);
            assert_close(gauss.electron_count, 4.0, 1e-12);
        }
    }

    // Fermi-Dirac subnormal-tail window (~1420-1490 w).
    let gap_fd = 1460.0;
    let k0_fd = [-1.0, 0.0, (gap_fd + 10.0) * w];
    let k1_fd = [-1.0, -10.0 * w, gap_fd * w];
    let slots_fd = [
        KsBands {
            k: 0,
            spin: 0,
            weight: 1e-4,
            eigenvalues: &k0_fd,
        },
        KsBands {
            k: 1,
            spin: 0,
            weight: 1.0 - 1e-4,
            eigenvalues: &k1_fd,
        },
    ];
    let fd = occupations(&OccupationsInput {
        slots: &slots_fd,
        spin_degeneracy: 2.0,
        electron_count: 4.0,
        smearing: Smearing::FermiDirac,
        width: w,
    })
    .unwrap();
    let indep_fd_log_tail = |a: f64| -> f64 { -a };
    let fd_expected = independent_root(
        &slots_fd,
        2.0,
        w,
        100.0 * w,
        (gap_fd - 100.0) * w,
        &indep_fd_log_tail,
        false,
    );
    assert_close(fd.chemical_potential / w, fd_expected / w, tol_w);
    assert_close(fd.electron_count, 4.0, 1e-12);
}

#[test]
fn marzari_vanderbilt_wide_gap_minimum_matches_independent_derivative_zero() {
    // Regression test for #59: in Marzari-Vanderbilt smearing, the residual
    // inside a wide insulator gap is strictly positive and its minimum (where
    // dN/du = 0) is selected as mu. Past ~53 w, raw `derivative_u` loses
    // subnormal precision or underflows to 0.0, causing `bisect_derivative`
    // (or the all-zero fallback) to stop far from the true minimum.
    let inv_sqrt_2 = std::f64::consts::FRAC_1_SQRT_2;
    let sqrt_2 = std::f64::consts::SQRT_2;
    let log_add = |a: f64, b: f64| -> f64 {
        if a == f64::NEG_INFINITY {
            b
        } else if b == f64::NEG_INFINITY {
            a
        } else if a >= b {
            a + (b - a).exp().ln_1p()
        } else {
            b + (a - b).exp().ln_1p()
        }
    };

    // Independent log-domain zero of dN/du = sum_nk W_nk (1 - sqrt(2)*y) / sqrt(pi) * exp(-y^2)
    // with y = -x - 1/sqrt(2), x = (eps - mu) / w.
    let independent_mv_minimum =
        |slots: &[KsBands<'_>], spin_deg: f64, w: f64, lo_mu: f64, hi_mu: f64| -> f64 {
            let mut lo = lo_mu;
            let mut hi = hi_mu;
            for _ in 0..120 {
                let mid = 0.5 * (lo + hi);
                let mut lp = f64::NEG_INFINITY;
                let mut ln = f64::NEG_INFINITY;
                for slot in slots {
                    let lw = (slot.weight * spin_deg).ln();
                    for &eps in slot.eigenvalues {
                        let x = (eps - mid) / w;
                        let y = -x - inv_sqrt_2;
                        let factor = 1.0 - sqrt_2 * y;
                        if factor == 0.0 {
                            continue;
                        }
                        let log_mag = lw - y * y + factor.abs().ln();
                        if factor > 0.0 {
                            lp = log_add(lp, log_mag);
                        } else {
                            ln = log_add(ln, log_mag);
                        }
                    }
                }
                // Inside the gap, dN/du < 0 near VBM and dN/du > 0 near CBM.
                if ln > lp {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            0.5 * (lo + hi)
        };

    let tol_w = 1e-11;
    let w = 0.005;

    // 1. Symmetric 2-level gaps from moderate (no underflow) to very wide.
    for gap_w in [30.0, 50.0, 53.5, 54.0, 55.0, 60.0, 80.0, 100.0, 200.0] {
        let e = [0.0, gap_w * w];
        let slots = [KsBands {
            k: 0,
            spin: 0,
            weight: 1.0,
            eigenvalues: &e,
        }];
        let mv = occupations(&OccupationsInput {
            slots: &slots,
            spin_degeneracy: 2.0,
            electron_count: 2.0,
            smearing: Smearing::MarzariVanderbilt,
            width: w,
        })
        .unwrap();
        let expected = independent_mv_minimum(&slots, 2.0, w, 5.0 * w, (gap_w - 5.0) * w);
        let err_w = (mv.chemical_potential - expected).abs() / w;
        assert!(
            err_w <= tol_w,
            "symmetric gap {gap_w}w: mu/w {:.15}, expected/w {:.15}, err {err_w:.3e} w",
            mv.chemical_potential / w,
            expected / w
        );
        assert_close(mv.electron_count, 2.0, 1e-12);
    }

    // 2. Asymmetric 2-k-point insulators across subnormal and full-underflow
    // gaps, with both moderate and strongly unequal weights.
    for gap_w in [50.0, 53.0, 53.5, 54.0, 54.5, 55.0, 60.0, 80.0, 100.0] {
        for k0_weight in [0.5, 0.25, 0.01, 1e-4, 1e-6] {
            let k0 = [-0.1, 0.0, (gap_w + 4.0) * w, (gap_w + 8.0) * w];
            let k1 = [-0.1, -4.0 * w, gap_w * w, (gap_w + 6.0) * w];
            let slots = [
                KsBands {
                    k: 0,
                    spin: 0,
                    weight: k0_weight,
                    eigenvalues: &k0,
                },
                KsBands {
                    k: 1,
                    spin: 0,
                    weight: 1.0 - k0_weight,
                    eigenvalues: &k1,
                },
            ];
            let mv = occupations(&OccupationsInput {
                slots: &slots,
                spin_degeneracy: 2.0,
                electron_count: 4.0,
                smearing: Smearing::MarzariVanderbilt,
                width: w,
            })
            .unwrap();
            let expected = independent_mv_minimum(&slots, 2.0, w, 10.0 * w, (gap_w - 10.0) * w);
            let err_w = (mv.chemical_potential - expected).abs() / w;
            assert!(
                err_w <= tol_w,
                "asymmetric gap {gap_w}w weight {k0_weight}: mu/w {:.15}, expected/w {:.15}, err {err_w:.3e} w",
                mv.chemical_potential / w,
                expected / w
            );
            assert_close(mv.electron_count, 4.0, 1e-12);
            assert!(
                !mv.warnings
                    .iter()
                    .any(|warning| matches!(warning, Warning::NearlyEquidistantRoot { .. })),
                "gap {gap_w}w weight {k0_weight}: warnings {:?}",
                mv.warnings
            );
        }
    }
}
