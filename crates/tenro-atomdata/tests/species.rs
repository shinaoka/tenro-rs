use std::f64::consts::PI;

use tenro_atomdata::GauntTable;
use tenro_atomdata::species::{
    Augmentation, Convention, DatasetKind, Matrix, Species, SpeciesError, XcLabel,
};
use tenro_atomdata::synthetic;
use tenro_atomdata::transform::{AugmentationTransform, OverlapTransform};
fn allowed_l(i: usize, j: usize, species: &Species) -> Vec<usize> {
    let li = species.projectors[i].l;
    let lj = species.projectors[j].l;
    let first = li.abs_diff(lj);
    let last = li + lj;
    (first..=last).step_by(2).collect()
}

fn radial_integral(species: &Species, values: &[f64]) -> f64 {
    species.grid.integrate(values).unwrap()
}

#[test]
fn synthetic_species_cover_all_kinds_and_conventions() {
    let nc = synthetic::norm_conserving().unwrap();
    assert_eq!(nc.kind, DatasetKind::NormConserving);
    assert_eq!(nc.convention, Convention::Augmented);
    assert!(nc.augmentation.is_none());
    assert!(nc.paw.is_none());
    assert!(nc.core.is_none());
    assert_eq!(nc.xc, XcLabel::LdaPw);
    assert_eq!(nc.d_ion.rows(), nc.projectors.len());
    assert_eq!(nc.d_ion.cols(), nc.projectors.len());

    let us = synthetic::ultrasoft().unwrap();
    assert_eq!(us.kind, DatasetKind::Ultrasoft);
    assert_eq!(us.convention, Convention::Augmented);
    assert!(matches!(
        us.augmentation,
        Some(Augmentation::Pairwise { .. })
    ));
    assert!(us.paw.is_none());
    let core = us.core.as_ref().unwrap();
    assert!(core.all_electron.is_none());

    let paw_aug = synthetic::paw_augmented().unwrap();
    assert_eq!(paw_aug.kind, DatasetKind::Paw);
    assert_eq!(paw_aug.convention, Convention::Augmented);
    assert!(matches!(
        paw_aug.augmentation,
        Some(Augmentation::Pairwise { .. })
    ));
    let waves = paw_aug.paw.as_ref().unwrap();
    assert!(waves.zero_potential.is_none());
    assert!(waves.kinetic_differences.is_none());
    let core = paw_aug.core.as_ref().unwrap();
    assert!(core.all_electron.is_some());

    let paw_sep = synthetic::paw_separate().unwrap();
    assert_eq!(paw_sep.kind, DatasetKind::Paw);
    assert_eq!(paw_sep.convention, Convention::Separate);
    assert!(matches!(
        paw_sep.augmentation,
        Some(Augmentation::Shape { .. })
    ));
    let waves = paw_sep.paw.as_ref().unwrap();
    assert!(waves.zero_potential.is_some());
    assert!(waves.kinetic_differences.is_some());
    assert_eq!(paw_sep.d_ion, Matrix::zeros(3, 3));
    assert!(paw_sep.local.radial.iter().all(|&value| value == 0.0));

    for species in [&nc, &us, &paw_aug, &paw_sep] {
        species.validate().unwrap();
        let channels = species.projectors.len();
        for i in 0..channels {
            for j in 0..channels {
                assert_eq!(species.d_ion.get(i, j), species.d_ion.get(j, i));
                if species.projectors[i].l != species.projectors[j].l {
                    assert_eq!(species.d_ion.get(i, j), 0.0);
                }
            }
        }
    }
    for species in [&nc, &us] {
        assert_eq!(species.nuclear_charge, species.z_valence);
    }
    for species in [&paw_aug, &paw_sep] {
        let all_electron = species
            .core
            .as_ref()
            .unwrap()
            .all_electron
            .as_ref()
            .unwrap();
        let values: Vec<f64> = all_electron
            .iter()
            .zip(species.grid.r())
            .map(|(&density, &r)| 4.0 * PI * r * r * density)
            .collect();
        let n_core = radial_integral(species, &values);
        assert!(
            (species.z_valence + n_core - species.nuclear_charge).abs() < 1e-11,
            "Z_v {} + N_core {n_core} differs from Z {}",
            species.z_valence,
            species.nuclear_charge
        );
        assert!(species.z_valence < species.nuclear_charge);
    }
}

#[test]
fn synthetic_local_potentials_have_the_valence_charge_tail() {
    // V_loc(r) = -Z_v / sqrt(r^2 + 0.5^2), so the tail is -Z_v / r with the
    // valence charge, not the nuclear charge.
    for species in [
        synthetic::norm_conserving().unwrap(),
        synthetic::ultrasoft().unwrap(),
        synthetic::paw_augmented().unwrap(),
    ] {
        for (&value, &r) in species.local.radial.iter().zip(species.grid.r()) {
            let charge = -value * (r * r + 0.25).sqrt();
            assert!(
                (charge - species.z_valence).abs() < 1e-12,
                "V_loc at r = {r} has charge {charge}, expected Z_v {}",
                species.z_valence
            );
        }
    }
}

#[test]
fn synthetic_ultrasoft_pair_functions_vanish_at_origin_as_r_to_the_l() {
    let species = synthetic::ultrasoft().unwrap();
    let Some(Augmentation::Pairwise { q_ijl, .. }) = &species.augmentation else {
        panic!("ultrasoft species must use pairwise augmentation");
    };
    for function in q_ijl {
        if function.l > 0 {
            assert_eq!(
                function.values[0], 0.0,
                "Q^{}(0) must vanish for l = {}",
                function.l, function.l
            );
        }
    }
}

#[test]
fn synthetic_paw_core_densities_are_true_densities() {
    let species = synthetic::paw_augmented().unwrap();
    let core = species.core.as_ref().unwrap();
    let y00 = 1.0 / (4.0 * PI).sqrt();
    let all_electron = core.all_electron.as_ref().unwrap();
    for (index, &r) in species.grid.r().iter().enumerate() {
        let smooth_expected = y00 * 0.7 * (-1.5 * r * r).exp();
        let all_electron_expected = y00 * 4.0 * (-3.0 * r).exp();
        assert!((core.smooth[index] - smooth_expected).abs() < 1e-14);
        assert!((all_electron[index] - all_electron_expected).abs() < 1e-14);
    }
}

#[test]
fn synthetic_paw_kinetic_differences_follow_from_the_partial_waves() {
    let species = synthetic::paw_separate().unwrap();
    let waves = species.paw.as_ref().unwrap();
    let kinetic = waves.kinetic_differences.as_ref().unwrap();
    let r = species.grid.r();
    let channels = species.projectors.len();
    let l_values = [0usize, 0, 1];
    let all_electron: Vec<Vec<f64>> = vec![
        r.iter().map(|&x| (-1.7 * x).exp()).collect(),
        r.iter().map(|&x| (1.0 - x) * (-x).exp()).collect(),
        r.iter().map(|&x| x * (-1.1 * x).exp()).collect(),
    ];
    let smooth: Vec<Vec<f64>> = vec![
        r.iter().map(|&x| (-0.6 * x * x).exp()).collect(),
        r.iter().map(|&x| 0.3 - 0.2 * x * x).collect(),
        r.iter().map(|&x| x * (-0.5 * x * x).exp()).collect(),
    ];
    let all_electron_derivatives: Vec<Vec<f64>> = vec![
        r.iter().map(|&x| -1.7 * (-1.7 * x).exp()).collect(),
        r.iter().map(|&x| (x - 2.0) * (-x).exp()).collect(),
        r.iter()
            .map(|&x| (1.0 - 1.1 * x) * (-1.1 * x).exp())
            .collect(),
    ];
    let smooth_derivatives: Vec<Vec<f64>> = vec![
        r.iter().map(|&x| -1.2 * x * (-0.6 * x * x).exp()).collect(),
        r.iter().map(|&x| -0.4 * x).collect(),
        r.iter()
            .map(|&x| (1.0 - x * x) * (-0.5 * x * x).exp())
            .collect(),
    ];
    let integral = |values: &[f64]| species.grid.integrate(values).unwrap();
    for i in 0..channels {
        for j in 0..channels {
            let expected = if l_values[i] == l_values[j] {
                let l = l_values[i];
                let gradient = |derivatives: &[Vec<f64>]| {
                    let values: Vec<f64> = r
                        .iter()
                        .enumerate()
                        .map(|(k, &x)| x * x * derivatives[i][k] * derivatives[j][k])
                        .collect();
                    integral(&values)
                };
                let value = |waves: &[Vec<f64>]| {
                    let values: Vec<f64> = r
                        .iter()
                        .enumerate()
                        .map(|(k, _)| waves[i][k] * waves[j][k])
                        .collect();
                    integral(&values)
                };
                0.5 * (gradient(&all_electron_derivatives) - gradient(&smooth_derivatives))
                    + 0.5 * (l * (l + 1)) as f64 * (value(&all_electron) - value(&smooth))
            } else {
                0.0
            };
            let actual = kinetic.get(i, j);
            assert!(
                (actual - expected).abs() < 1e-8,
                "kinetic ({i}, {j}) = {actual}, expected {expected}"
            );
        }
    }
    assert_eq!(kinetic.get(0, 2), 0.0);
}

#[test]
fn synthetic_atomic_densities_integrate_to_the_valence_charge() {
    for species in [
        synthetic::norm_conserving().unwrap(),
        synthetic::ultrasoft().unwrap(),
        synthetic::paw_augmented().unwrap(),
        synthetic::paw_separate().unwrap(),
    ] {
        let values: Vec<f64> = species
            .atomic
            .density
            .iter()
            .zip(species.grid.r())
            .map(|(&density, &r)| 4.0 * PI * r * r * density)
            .collect();
        let charge = radial_integral(&species, &values);
        assert!(
            (charge - species.z_valence).abs() < 1e-11,
            "atomic charge {charge} differs from Z_v {}",
            species.z_valence
        );
    }
}

#[test]
fn synthetic_paw_projectors_are_dual_to_the_smooth_partial_waves() {
    for species in [
        synthetic::paw_augmented().unwrap(),
        synthetic::paw_separate().unwrap(),
    ] {
        let waves = species.paw.as_ref().unwrap();
        let channels = species.projectors.len();
        for i in 0..channels {
            for j in 0..channels {
                if species.projectors[i].l != species.projectors[j].l {
                    continue;
                }
                let values: Vec<f64> = species
                    .grid
                    .r()
                    .iter()
                    .enumerate()
                    .map(|(index, &r)| {
                        r * r * species.projectors[i].radial[index] * waves.smooth[j][index]
                    })
                    .collect();
                let overlap = radial_integral(&species, &values);
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (overlap - expected).abs() < 1e-11,
                    "<p_{i}|phi~_{j}> = {overlap}, expected {expected}"
                );
            }
        }
    }
}

#[test]
fn synthetic_paw_pairwise_augmentation_matches_the_partial_wave_difference() {
    let species = synthetic::paw_augmented().unwrap();
    let waves = species.paw.as_ref().unwrap();
    let Some(Augmentation::Pairwise { q_ijl, .. }) = &species.augmentation else {
        panic!("augmented PAW species must use pairwise augmentation");
    };
    let channels = species.projectors.len();
    for i in 0..channels {
        for j in i..channels {
            let difference: Vec<f64> = (0..species.grid.len())
                .map(|index| {
                    waves.all_electron[i][index] * waves.all_electron[j][index]
                        - waves.smooth[i][index] * waves.smooth[j][index]
                })
                .collect();
            let allowed = allowed_l(i, j, &species);
            for &l in &allowed {
                let function = q_ijl
                    .iter()
                    .find(|function| {
                        let (ci, cj) = if function.channel_i <= function.channel_j {
                            (function.channel_i, function.channel_j)
                        } else {
                            (function.channel_j, function.channel_i)
                        };
                        ci == i && cj == j && function.l == l
                    })
                    .unwrap_or_else(|| panic!("missing pair ({i}, {j}, l = {l})"));
                let weighted_difference: Vec<f64> = difference
                    .iter()
                    .zip(species.grid.r())
                    .map(|(&value, &r)| value * r.powi((2 + l) as i32))
                    .collect();
                let expected_moment = radial_integral(&species, &weighted_difference);
                let weighted_q: Vec<f64> = function
                    .values
                    .iter()
                    .zip(species.grid.r())
                    .map(|(&value, &r)| value * r.powi((2 + l) as i32))
                    .collect();
                let moment = radial_integral(&species, &weighted_q);
                assert!(
                    (moment - expected_moment).abs() < 1e-12,
                    "pair ({i}, {j}, l = {l}) moment {moment}, expected {expected_moment}"
                );
                assert!(
                    function
                        .values
                        .iter()
                        .zip(&difference)
                        .any(|(&actual, &expected)| (actual - expected).abs() > 1e-6),
                    "pair ({i}, {j}, l = {l}) must differ from the pointwise partial-wave difference"
                );
            }
        }
    }
}

#[test]
fn synthetic_paw_shape_functions_are_normalized_and_match_the_pairwise_moments() {
    let augmented = synthetic::paw_augmented().unwrap();
    let separate = synthetic::paw_separate().unwrap();
    let waves = separate.paw.as_ref().unwrap();
    let Some(Augmentation::Shape { g_l, delta_ijl, .. }) = &separate.augmentation else {
        panic!("separate PAW species must use shape functions");
    };
    for (l, g) in g_l.iter().enumerate() {
        let values: Vec<f64> = g
            .iter()
            .zip(separate.grid.r())
            .map(|(&value, &r)| value * r.powi((2 + l) as i32))
            .collect();
        let norm = radial_integral(&separate, &values);
        assert!((norm - 1.0).abs() < 1e-12, "g_{l} norm is {norm}");
    }
    let channels = separate.projectors.len();
    for i in 0..channels {
        for j in i..channels {
            let difference: Vec<f64> = (0..separate.grid.len())
                .map(|index| {
                    waves.all_electron[i][index] * waves.all_electron[j][index]
                        - waves.smooth[i][index] * waves.smooth[j][index]
                })
                .collect();
            for l in allowed_l(i, j, &separate) {
                let entry = delta_ijl
                    .iter()
                    .find(|entry| {
                        let (ci, cj) = if entry.channel_i <= entry.channel_j {
                            (entry.channel_i, entry.channel_j)
                        } else {
                            (entry.channel_j, entry.channel_i)
                        };
                        ci == i && cj == j && entry.l == l
                    })
                    .unwrap_or_else(|| panic!("missing delta ({i}, {j}, l = {l})"));
                let weighted: Vec<f64> = difference
                    .iter()
                    .zip(separate.grid.r())
                    .map(|(&value, &r)| value * r.powi((2 + l) as i32))
                    .collect();
                let expected = radial_integral(&separate, &weighted);
                assert!(
                    (entry.value - expected).abs() < 1e-12,
                    "delta ({i}, {j}, l = {l}) = {}, expected {expected}",
                    entry.value
                );
            }
            for l in allowed_l(i, j, &separate) {
                let augmented_moment = {
                    let Some(Augmentation::Pairwise { q_ijl, .. }) = &augmented.augmentation else {
                        panic!("augmented species must use pairwise augmentation");
                    };
                    let function = q_ijl
                        .iter()
                        .find(|function| {
                            let (ci, cj) = if function.channel_i <= function.channel_j {
                                (function.channel_i, function.channel_j)
                            } else {
                                (function.channel_j, function.channel_i)
                            };
                            ci == i && cj == j && function.l == l
                        })
                        .unwrap();
                    let weighted: Vec<f64> = function
                        .values
                        .iter()
                        .zip(augmented.grid.r())
                        .map(|(&value, &r)| value * r.powi((2 + l) as i32))
                        .collect();
                    radial_integral(&augmented, &weighted)
                };
                let separate_entry = delta_ijl
                    .iter()
                    .find(|entry| {
                        let (ci, cj) = if entry.channel_i <= entry.channel_j {
                            (entry.channel_i, entry.channel_j)
                        } else {
                            (entry.channel_j, entry.channel_i)
                        };
                        ci == i && cj == j && entry.l == l
                    })
                    .unwrap();
                assert!(
                    (separate_entry.value - augmented_moment).abs() < 1e-12,
                    "pair ({i}, {j}, l = {l}) separate {0} != augmented {augmented_moment}",
                    separate_entry.value
                );
            }
        }
    }
}

#[test]
fn synthetic_paw_augmentation_and_overlap_transforms_agree_at_zero_and_differ_at_finite_vector() {
    let species = synthetic::paw_augmented().unwrap();
    let waves = species.paw.as_ref().unwrap();
    let channel_l: Vec<usize> = species.projectors.iter().map(|p| p.l).collect();
    let Some(Augmentation::Pairwise { q_ijl, .. }) = &species.augmentation else {
        panic!("augmented PAW species must use pairwise augmentation");
    };
    let augmentation =
        AugmentationTransform::from_pair_functions(&species.grid, &channel_l, q_ijl, 0.8, 0.05)
            .unwrap();
    let overlap = OverlapTransform::from_partial_waves(
        &species.grid,
        &channel_l,
        &waves.all_electron,
        &waves.smooth,
        0.8,
        0.05,
    )
    .unwrap();
    let gaunt = GauntTable::new(1, 1).unwrap();
    let zero_augmentation = augmentation.q_value(&gaunt, 0, 0, 0, 0, [0.0; 3]).unwrap();
    let zero_overlap = overlap.q_value(&gaunt, 0, 0, 0, 0, [0.0; 3]).unwrap();
    assert!((zero_augmentation.re - zero_overlap.re).abs() < 1e-10);
    let vector = [0.4, 0.3, 0.2];
    let augmentation_value = augmentation.q_value(&gaunt, 0, 0, 0, 0, vector).unwrap();
    let overlap_value = overlap.q_value(&gaunt, 0, 0, 0, 0, vector).unwrap();
    assert!(
        (augmentation_value.re - overlap_value.re).abs() > 1e-3,
        "the two transforms must differ at a finite vector"
    );
}

#[test]
fn synthetic_augmentation_cutoffs_cover_the_grid() {
    for species in [
        synthetic::ultrasoft().unwrap(),
        synthetic::paw_augmented().unwrap(),
        synthetic::paw_separate().unwrap(),
    ] {
        let cutoff = match species.augmentation.as_ref().unwrap() {
            Augmentation::Pairwise { cutoff_index, .. }
            | Augmentation::Shape { cutoff_index, .. } => *cutoff_index,
        };
        assert_eq!(cutoff, species.grid.len() - 1);
    }
}

#[test]
fn ultrasoft_with_partial_waves_needs_no_paw_metadata() {
    let mut species = synthetic::paw_augmented().unwrap();
    species.kind = DatasetKind::Ultrasoft;
    species.core.as_mut().unwrap().all_electron = None;
    let waves = species.paw.as_mut().unwrap();
    waves.core_energy = None;
    waves.reference_occupations = None;
    species.validate().unwrap();
}

#[test]
fn validation_reports_typed_structural_errors() {
    let mut species = synthetic::norm_conserving().unwrap();
    species.d_ion = Matrix::zeros(1, 1);
    assert!(matches!(
        species.validate(),
        Err(SpeciesError::DionicDimensionMismatch { .. })
    ));

    let mut species = synthetic::norm_conserving().unwrap();
    species.local.radial.pop();
    assert!(matches!(
        species.validate(),
        Err(SpeciesError::RadialLengthMismatch { .. })
    ));

    let mut species = synthetic::norm_conserving().unwrap();
    species.projectors[0].l = 9;
    assert!(matches!(
        species.validate(),
        Err(SpeciesError::UnsupportedL { l: 9, .. })
    ));

    let mut species = synthetic::norm_conserving().unwrap();
    species.z_valence = f64::NAN;
    assert!(matches!(
        species.validate(),
        Err(SpeciesError::InvalidValenceCharge { .. })
    ));

    let mut species = synthetic::norm_conserving().unwrap();
    species.augmentation = synthetic::ultrasoft().unwrap().augmentation;
    assert!(matches!(
        species.validate(),
        Err(SpeciesError::KindFieldMismatch {
            kind: DatasetKind::NormConserving,
            field: "augmentation",
            ..
        })
    ));

    let mut species = synthetic::paw_augmented().unwrap();
    species.convention = Convention::Separate;
    assert!(matches!(
        species.validate(),
        Err(SpeciesError::AugmentationConventionMismatch {
            convention: Convention::Separate,
            shape: false
        })
    ));

    let mut species = synthetic::paw_separate().unwrap();
    species.paw.as_mut().unwrap().zero_potential = None;
    assert!(matches!(
        species.validate(),
        Err(SpeciesError::MissingSeparateField {
            field: "paw.zero_potential"
        })
    ));

    let mut species = synthetic::ultrasoft().unwrap();
    if let Some(Augmentation::Pairwise { q_ijl, .. }) = &mut species.augmentation {
        q_ijl.pop();
    }
    assert!(matches!(
        species.validate(),
        Err(SpeciesError::MissingAugmentationEntry { .. })
    ));

    let mut species = synthetic::norm_conserving().unwrap();
    species.nuclear_charge = species.z_valence - 1.0;
    assert!(matches!(
        species.validate(),
        Err(SpeciesError::InvalidNuclearCharge { .. })
    ));

    let mut species = synthetic::ultrasoft().unwrap();
    let grid_len = species.grid.len();
    if let Some(Augmentation::Pairwise { cutoff_index, .. }) = &mut species.augmentation {
        *cutoff_index = grid_len;
    }
    assert!(matches!(
        species.validate(),
        Err(SpeciesError::AugmentationCutoffOutOfRange {
            cutoff_index,
            grid_len: len,
        }) if cutoff_index == grid_len && len == grid_len
    ));

    let mut species = synthetic::paw_augmented().unwrap();
    species.core = None;
    assert!(matches!(
        species.validate(),
        Err(SpeciesError::KindFieldMismatch {
            kind: DatasetKind::Paw,
            field: "core",
            expected_present: true,
            actual_present: false,
        })
    ));

    let mut species = synthetic::paw_augmented().unwrap();
    species.core.as_mut().unwrap().all_electron = None;
    assert!(matches!(
        species.validate(),
        Err(SpeciesError::KindFieldMismatch {
            kind: DatasetKind::Paw,
            field: "core.all_electron",
            expected_present: true,
            actual_present: false,
        })
    ));

    let mut species = synthetic::paw_separate().unwrap();
    species.local.radial[0] = 1.0;
    assert!(matches!(
        species.validate(),
        Err(SpeciesError::NonZeroSeparateField {
            field: "local.radial"
        })
    ));

    let mut species = synthetic::paw_separate().unwrap();
    species.d_ion = Matrix::from_fn(
        3,
        3,
        |row, column| {
            if row == 0 && column == 0 { 1.0 } else { 0.0 }
        },
    );
    assert!(matches!(
        species.validate(),
        Err(SpeciesError::NonZeroSeparateField { field: "d_ion" })
    ));
}

#[test]
fn validation_rejects_cross_l_and_asymmetric_d_ion() {
    let mut species = synthetic::norm_conserving().unwrap();
    species.d_ion = Matrix::from_fn(2, 2, |row, column| if row != column { 0.1 } else { 0.0 });
    assert!(matches!(
        species.validate(),
        Err(SpeciesError::DionicAngularMismatch {
            channel_i: 0,
            channel_j: 1,
            l_i: 0,
            l_j: 1,
        })
    ));

    let mut species = synthetic::paw_augmented().unwrap();
    species.d_ion = Matrix::from_fn(3, 3, |row, column| {
        if (row == 1 && column == 2) || (row == 2 && column == 1) {
            0.05
        } else {
            0.0
        }
    });
    assert!(matches!(
        species.validate(),
        Err(SpeciesError::DionicAngularMismatch {
            channel_i: 1,
            channel_j: 2,
            l_i: 0,
            l_j: 1,
        })
    ));

    let mut species = synthetic::norm_conserving().unwrap();
    species.d_ion = Matrix::from_fn(
        2,
        2,
        |row, column| {
            if row == 0 && column == 1 { 0.1 } else { 0.0 }
        },
    );
    assert!(matches!(
        species.validate(),
        Err(SpeciesError::AsymmetricDionic { row: 0, column: 1 })
    ));
}

#[test]
fn validation_rejects_j_outside_l_plus_or_minus_one_half() {
    let mut species = synthetic::norm_conserving().unwrap();
    species.projectors[0].j = Some(0.5);
    species.projectors[1].j = Some(1.5);
    species.validate().unwrap();

    let mut species = synthetic::norm_conserving().unwrap();
    species.projectors[0].j = Some(7.25);
    assert!(matches!(
        species.validate(),
        Err(SpeciesError::InvalidChannelJ {
            channel: 0,
            l: 0,
            ..
        })
    ));

    let mut species = synthetic::norm_conserving().unwrap();
    species.projectors[1].j = Some(7.25);
    assert!(matches!(
        species.validate(),
        Err(SpeciesError::InvalidChannelJ {
            channel: 1,
            l: 1,
            ..
        })
    ));
}

#[test]
fn validation_reports_the_nonfinite_delta_ijl_index() {
    let mut species = synthetic::paw_separate().unwrap();
    let Some(Augmentation::Shape { delta_ijl, .. }) = &mut species.augmentation else {
        panic!("separate PAW species must use shape functions");
    };
    delta_ijl[3].value = f64::NAN;
    assert!(matches!(
        species.validate(),
        Err(SpeciesError::NonFiniteValue {
            field: "augmentation.delta_ijl.value",
            index: 3,
        })
    ));
}
