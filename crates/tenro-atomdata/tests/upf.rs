use tenro_atomdata::RadialGrid;
use tenro_atomdata::dataset;
use tenro_atomdata::species::{Augmentation, Convention, DatasetKind, Provenance, XcLabel};
use tenro_atomdata::upf::{
    UpfError, UpfWarning, from_file_with_warnings, from_str, from_str_with_warnings,
};

fn format_values(values: &[f64]) -> String {
    values
        .iter()
        .map(|value| format!("{value:.16e}"))
        .collect::<Vec<_>>()
        .join(" ")
}

fn linear_grid(n: usize, r0: f64, r_max: f64) -> (Vec<f64>, Vec<f64>, RadialGrid) {
    let dr = (r_max - r0) / (n - 1) as f64;
    let r: Vec<f64> = (0..n).map(|i| r0 + i as f64 * dr).collect();
    let rab = vec![dr; n];
    let grid = RadialGrid::new(r.clone(), rab.clone()).unwrap();
    (r, rab, grid)
}

fn normalized_rhoatom(grid: &RadialGrid, z: f64) -> Vec<f64> {
    let raw: Vec<f64> = grid
        .r()
        .iter()
        .map(|&radius| radius * radius * (-radius).exp())
        .collect();
    let integral = grid.integrate(&raw).unwrap();
    raw.into_iter().map(|value| z * value / integral).collect()
}

fn integrate_odd_prefix(grid: &RadialGrid, values: &[f64], count: usize) -> f64 {
    assert!(
        count % 2 == 1,
        "only odd prefix counts are used by the fixtures"
    );
    let dr = grid.r()[1] - grid.r()[0];
    let mut sum = 0.0;
    for (index, &value) in values.iter().take(count).enumerate() {
        let weight = if index == 0 || index == count - 1 {
            1.0 / 3.0
        } else if index % 2 == 1 {
            4.0 / 3.0
        } else {
            2.0 / 3.0
        };
        sum += value * weight * dr;
    }
    sum
}

fn map_section_numbers(text: &str, tag: &str, map: impl Fn(usize, f64) -> f64) -> String {
    let open = format!("<{tag}");
    let close = format!("</{tag}>");
    let open_start = text.find(&open).unwrap();
    let body_start = open_start + text[open_start..].find('>').unwrap() + 1;
    let body_end = body_start + text[body_start..].find(&close).unwrap();
    let values: Vec<String> = text[body_start..body_end]
        .split_whitespace()
        .enumerate()
        .map(|(index, token)| format!("{:.16e}", map(index, token.parse::<f64>().unwrap())))
        .collect();
    format!(
        "{}{}{}",
        &text[..body_start],
        values.join(" "),
        &text[body_end..]
    )
}

fn assert_local_tail_warning(
    name: &str,
    warnings: &[UpfWarning],
    expected_file: &str,
    expected_delta: f64,
    expected_radius: f64,
) {
    let mut found = 0;
    for warning in warnings {
        if let UpfWarning::LocalPotentialTail {
            file,
            residual_ry_bohr,
            radius_bohr,
            ..
        } = warning
        {
            found += 1;
            assert_eq!(file, expected_file, "{name}: tail warning file");
            assert!(
                (*residual_ry_bohr - expected_delta).abs() <= expected_delta * 1e-3 + 1e-12,
                "{name}: tail residual {residual_ry_bohr:e} != {expected_delta:e}"
            );
            assert!(
                (*radius_bohr - expected_radius).abs() <= 5e-4,
                "{name}: tail radius {radius_bohr} != {expected_radius}"
            );
        }
    }
    assert_eq!(found, 1, "{name}: expected one tail warning: {warnings:?}");
}

fn assert_no_local_tail_warning(name: &str, warnings: &[UpfWarning]) {
    assert!(
        warnings
            .iter()
            .all(|warning| !matches!(warning, UpfWarning::LocalPotentialTail { .. })),
        "{name}: unexpected tail warning {warnings:?}"
    );
}

fn remove_element(text: &str, tag: &str) -> String {
    let open = format!("<{tag}");
    let close = format!("</{tag}>");
    let open_start = text.find(&open).unwrap();
    let close_start = open_start + text[open_start..].find(&close).unwrap() + close.len();
    format!("{}{}", &text[..open_start], &text[close_start..])
}

struct NcSpec {
    header_attrs: String,
    projectors: Vec<(usize, usize, Vec<f64>)>,
    dij: Vec<f64>,
    spin_orbit: String,
    extra_sections: String,
    zero_origin: bool,
    grid: Option<(Vec<f64>, Vec<f64>)>,
}

fn nc_upf(spec: NcSpec) -> String {
    let (r, rab, grid) = if let Some((r, rab)) = spec.grid {
        let grid = RadialGrid::new(r.clone(), rab.clone()).unwrap();
        (r, rab, grid)
    } else if spec.zero_origin {
        linear_grid(9, 0.0, 4.0)
    } else {
        linear_grid(9, 0.5, 4.5)
    };
    let local: Vec<f64> = r
        .iter()
        .map(|&radius| {
            if radius == 0.0 {
                -2.0 / r[1]
            } else {
                -2.0 / radius
            }
        })
        .collect();
    let rhoatom = normalized_rhoatom(&grid, 1.0);
    let mut betas = String::new();
    for (index, (l, cutoff, raw)) in spec.projectors.iter().enumerate() {
        betas.push_str(&format!(
            r#"<PP_BETA.{} index="{}" label="P" angular_momentum="{}" cutoff_radius_index="{}">{}</PP_BETA.{}>"#,
            index + 1,
            index + 1,
            l,
            cutoff,
            format_values(raw),
            index + 1
        ));
    }
    format!(
        r#"<UPF version="2.0.1">
  <PP_HEADER {} number_of_wfc="0" number_of_proj="{}"/>
  <PP_MESH mesh="{}">
    <PP_R>{}</PP_R>
    <PP_RAB>{}</PP_RAB>
  </PP_MESH>
  {}
  <PP_LOCAL>{}</PP_LOCAL>
  <PP_NONLOCAL>
    {}
    <PP_DIJ>{}</PP_DIJ>
  </PP_NONLOCAL>
  {}
  <PP_RHOATOM>{}</PP_RHOATOM>
</UPF>"#,
        spec.header_attrs,
        spec.projectors.len(),
        r.len(),
        format_values(&r),
        format_values(&rab),
        spec.extra_sections,
        format_values(&local),
        betas,
        format_values(&spec.dij),
        spec.spin_orbit,
        format_values(&rhoatom),
    )
}

fn base_nc_header(extra: &str) -> String {
    format!(
        r#"element="H" pseudo_type="NC" relativistic="scalar"
    is_ultrasoft="F" is_paw="F" is_coulomb="F" has_so="F" has_wfc="F"
    has_gipaw="F" core_correction="false" functional="PBE" z_valence="1.0"
    l_max="1" l_max_rho="0" l_local="0" mesh_size="9" {extra}"#
    )
}

fn full_rel_header() -> String {
    base_nc_header("")
        .replace("relativistic=\"scalar\"", "relativistic=\"full\"")
        .replace("has_so=\"F\"", "has_so=\"true\"")
}

fn single_channel_nc() -> NcSpec {
    let (r, _, _) = linear_grid(9, 0.5, 4.5);
    let beta: Vec<f64> = r
        .iter()
        .map(|&radius| radius * (-radius * radius).exp())
        .collect();
    NcSpec {
        header_attrs: base_nc_header(""),
        projectors: vec![(0, 6, beta)],
        dij: vec![0.5],
        spin_orbit: String::new(),
        extra_sections: String::new(),
        zero_origin: false,
        grid: None,
    }
}

#[test]
fn reads_reference_paw_file() {
    let Some(path) = dataset::test_file("Si.pbe-n-kjpaw_psl.1.0.0.UPF").expect("lookup") else {
        return;
    };
    let (species, warnings) = from_file_with_warnings(&path).expect("read PAW file");
    assert!(warnings.is_empty());
    assert_eq!(species.kind, DatasetKind::Paw);
    assert_eq!(species.convention, Convention::Augmented);
    assert_eq!(species.projectors.len(), 6);
    assert_eq!(species.z_valence, 4.0);
    assert_eq!(species.nuclear_charge, 14.0);
    assert_eq!(species.xc, XcLabel::Pbe);
    assert!(species.core.is_some());
    assert!(species.paw.is_some());
    let Some(Augmentation::Pairwise {
        cutoff_index,
        q_ijl,
    }) = &species.augmentation
    else {
        panic!("PAW must use pairwise augmentation");
    };
    // PP_AUGMENTATION cutoff_r_index="837" is a one-based endpoint.
    assert_eq!(*cutoff_index, 836);
    assert_eq!(q_ijl.len(), 34);
    // PP_BETA cutoff_radius_index="829" is kept apart from the augmentation cutoff.
    for projector in &species.projectors {
        assert!(projector.radial[829..].iter().all(|&value| value == 0.0));
        assert!(projector.radial[..829].iter().any(|&value| value != 0.0));
    }
    let waves = species.paw.as_ref().unwrap();
    assert_eq!(waves.all_electron.len(), 6);
    assert_eq!(waves.smooth.len(), 6);
    let occupations = waves.reference_occupations.as_ref().unwrap();
    assert_eq!(occupations.len(), 6);
    assert!((occupations[2] - 2.0 / 3.0).abs() < 1e-14);
    assert_eq!(species.atomic.orbitals.len(), 2);
    assert_eq!(species.atomic.orbitals[0].occupation, Some(2.0));
    assert_eq!(species.atomic.orbitals[1].occupation, Some(2.0));
    assert!(matches!(
        &species.provenance,
        Provenance::File { name, sha256 }
            if name == "Si.pbe-n-kjpaw_psl.1.0.0.UPF"
                && sha256 == "8f630aadb55097e3b456a4a7c49b0aabafb5c4b8ef586ff15fe247f98361d39e"
    ));
}

#[test]
fn reads_reference_ultrasoft_file_without_partial_waves() {
    let Some(path) = dataset::test_file("Si.pbe-n-rrkjus_psl.1.0.0.UPF").expect("lookup") else {
        return;
    };
    let (species, warnings) = from_file_with_warnings(&path).expect("read ultrasoft file");
    assert!(warnings.is_empty());
    assert_eq!(species.kind, DatasetKind::Ultrasoft);
    assert_eq!(species.projectors.len(), 6);
    assert!(species.core.is_some());
    assert!(species.paw.is_none());
    let Some(Augmentation::Pairwise { q_ijl, .. }) = &species.augmentation else {
        panic!("ultrasoft data must use pairwise augmentation");
    };
    assert_eq!(q_ijl.len(), 34);
    assert_eq!(species.atomic.orbitals.len(), 2);
    assert_eq!(species.atomic.orbitals[0].occupation, Some(2.0));
    assert!(matches!(
        &species.provenance,
        Provenance::File { name, sha256 }
            if name == "Si.pbe-n-rrkjus_psl.1.0.0.UPF"
                && sha256 == "669fb75395a9d26973b0ea1ce8223bbcb30d3396c5d48bf5e794d1243c52375a"
    ));
}

#[test]
fn reads_reference_norm_conserving_file_without_partial_waves() {
    let Some(path) = dataset::test_file("Si.pw-mt_fhi.UPF").expect("lookup") else {
        return;
    };
    let (species, warnings) = from_file_with_warnings(&path).expect("read norm-conserving file");
    assert!(warnings.is_empty());
    assert_eq!(species.kind, DatasetKind::NormConserving);
    assert_eq!(species.projectors.len(), 3);
    assert_eq!(species.projectors[2].l, 3);
    assert!(species.core.is_none());
    assert!(species.augmentation.is_none());
    assert!(species.paw.is_none());
    assert_eq!(species.xc, XcLabel::LdaPw);
    for projector in &species.projectors {
        assert!(projector.radial[345..].iter().all(|&value| value == 0.0));
    }
    assert_eq!(species.atomic.orbitals.len(), 4);
    assert!(matches!(
        &species.provenance,
        Provenance::File { name, sha256 }
            if name == "Si.pw-mt_fhi.UPF"
                && sha256 == "6af85a098ae3dbc4b76c3995bda941d2b67950df43d4a4c3dc7db41bae27e35c"
    ));
}

#[test]
fn rejects_non_upf_input() {
    let error = from_str("<not-upf/>").unwrap_err();
    assert!(matches!(error, UpfError::UnsupportedVersion { .. }));
}

#[test]
fn ignores_nlcc_when_flag_is_off_and_warns() {
    let mut spec = single_channel_nc();
    spec.extra_sections = "<PP_NLCC>1 2 3 4 5 6 7 8 9</PP_NLCC>".to_owned();
    let (species, warnings) = tenro_atomdata::upf::from_str_with_warnings(&nc_upf(spec)).unwrap();
    assert!(species.core.is_none());
    assert_eq!(
        warnings,
        vec![UpfWarning::IgnoredNlcc {
            element: "H".to_owned()
        }]
    );
}

#[test]
fn reads_zero_origin_grid_and_uses_the_limit() {
    let (r, _, _) = linear_grid(9, 0.0, 4.0);
    let mut spec = single_channel_nc();
    spec.zero_origin = true;
    spec.projectors = vec![
        (0, 9, r.clone()),
        (1, 9, r.iter().map(|&radius| radius * radius).collect()),
    ];
    spec.dij = vec![0.5, 0.0, 0.0, 0.5];
    let species = from_str(&nc_upf(spec)).expect("zero-origin file");
    assert_eq!(species.grid.first(), 0.0);
    for (index, &radius) in species.grid.r().iter().enumerate() {
        assert!((species.projectors[0].radial[index] - 1.0).abs() < 1e-14);
        assert!((species.projectors[1].radial[index] - radius).abs() < 1e-14);
    }
    assert_eq!(species.projectors[1].radial[0], 0.0);
    assert!(species.atomic.density.iter().all(|value| value.is_finite()));
}

#[test]
fn accepts_two_p_channels_with_off_diagonal_d_ion() {
    let (r, _, _) = linear_grid(9, 0.5, 4.5);
    let beta: Vec<f64> = r
        .iter()
        .map(|&radius| radius * (-radius * radius).exp())
        .collect();
    let mut spec = single_channel_nc();
    spec.header_attrs = base_nc_header("").replace("l_max=\"1\"", "l_max=\"2\"");
    spec.projectors = vec![
        (1, 6, beta.clone()),
        (1, 6, beta.iter().map(|&value| 0.5 * value).collect()),
    ];
    spec.dij = vec![0.5, 0.2, 0.2, 0.4];
    let species = from_str(&nc_upf(spec)).expect("two p channels");
    assert_eq!(species.projectors.len(), 2);
    assert_eq!(species.d_ion.get(0, 1), 0.1);
    assert_eq!(species.d_ion.get(1, 0), 0.1);
}

#[test]
fn rejects_d_ion_coupling_across_l_or_j() {
    let (r, _, _) = linear_grid(9, 0.5, 4.5);
    let beta: Vec<f64> = r
        .iter()
        .map(|&radius| radius * (-radius * radius).exp())
        .collect();
    let mut spec = single_channel_nc();
    spec.projectors = vec![(0, 6, beta.clone()), (1, 6, beta.clone())];
    spec.dij = vec![0.5, 0.1, 0.1, 0.4];
    let error = from_str(&nc_upf(spec)).unwrap_err();
    assert!(matches!(
        error,
        UpfError::CheckFailed {
            check: "D_ion channel coupling",
            ..
        }
    ));

    let spin_orbit = r#"<PP_SPIN_ORB>
    <PP_RELBETA.1 index="1" lll="1" jjj="0.5"/>
    <PP_RELBETA.2 index="2" lll="1" jjj="1.5"/>
  </PP_SPIN_ORB>"#;
    let mut spec = single_channel_nc();
    spec.header_attrs = full_rel_header();
    spec.projectors = vec![(1, 6, beta.clone()), (1, 6, beta)];
    spec.dij = vec![0.5, 0.1, 0.1, 0.4];
    spec.spin_orbit = spin_orbit.to_owned();
    let error = from_str(&nc_upf(spec)).unwrap_err();
    assert!(matches!(
        error,
        UpfError::CheckFailed {
            check: "D_ion channel coupling",
            ..
        }
    ));
}

#[test]
fn keeps_relativistic_j_labels() {
    let (r, _, _) = linear_grid(9, 0.5, 4.5);
    let beta: Vec<f64> = r
        .iter()
        .map(|&radius| radius * (-radius * radius).exp())
        .collect();
    let spin_orbit = r#"<PP_SPIN_ORB>
    <PP_RELBETA.1 index="1" lll="1" jjj="0.5"/>
    <PP_RELBETA.2 index="2" lll="1" jjj="1.5"/>
  </PP_SPIN_ORB>"#;
    let mut spec = single_channel_nc();
    spec.header_attrs = full_rel_header();
    spec.projectors = vec![(1, 6, beta.clone()), (1, 6, beta)];
    spec.dij = vec![0.5, 0.0, 0.0, 0.4];
    spec.spin_orbit = spin_orbit.to_owned();
    let species = from_str(&nc_upf(spec)).expect("relativistic file");
    assert_eq!(species.projectors[0].j, Some(0.5));
    assert_eq!(species.projectors[1].j, Some(1.5));
}

#[test]
fn rejects_semilocal_coulomb_and_gipaw_only_kinds() {
    let mut spec = single_channel_nc();
    spec.header_attrs = base_nc_header("").replace("pseudo_type=\"NC\"", "pseudo_type=\"SL\"");
    spec.projectors.clear();
    spec.dij.clear();
    let error = from_str(&nc_upf(spec)).unwrap_err();
    assert!(matches!(
        error,
        UpfError::UnsupportedKind { kind, .. } if kind == "semilocal"
    ));

    let mut spec = single_channel_nc();
    spec.header_attrs = base_nc_header("").replace("is_coulomb=\"F\"", "is_coulomb=\"true\"");
    let error = from_str(&nc_upf(spec)).unwrap_err();
    assert!(matches!(
        error,
        UpfError::UnsupportedKind { kind, .. } if kind == "Coulomb"
    ));

    let header = base_nc_header("").replace("has_gipaw=\"F\"", "has_gipaw=\"true\"");
    let text = format!(
        r#"<UPF version="2.0.1"><PP_HEADER {header} number_of_wfc="0" number_of_proj="0"/><PP_GIPAW/></UPF>"#
    );
    let error = from_str(&text).unwrap_err();
    assert!(matches!(
        error,
        UpfError::UnsupportedKind { kind, .. } if kind == "GIPAW-only"
    ));
}

#[test]
fn rejects_semilocal_only_file_with_nc_header() {
    let mut spec = single_channel_nc();
    spec.projectors.clear();
    spec.dij.clear();
    spec.extra_sections = "<PP_SEMILOCAL>0.0 0.0</PP_SEMILOCAL>".to_owned();
    let error = from_str(&nc_upf(spec)).unwrap_err();
    assert!(matches!(
        error,
        UpfError::UnsupportedKind { kind, .. } if kind == "semilocal"
    ));
}

#[test]
fn damaged_files_return_typed_errors_naming_the_element() {
    let mut spec = single_channel_nc();
    spec.header_attrs = base_nc_header("").replace("element=\"H\" ", "");
    let error = from_str(&nc_upf(spec)).unwrap_err();
    assert!(matches!(error, UpfError::MissingElement { .. }));

    let mut text = nc_upf(single_channel_nc());
    let r_line = text
        .split("<PP_R>")
        .nth(1)
        .unwrap()
        .split("</PP_R>")
        .next()
        .unwrap()
        .to_owned();
    text = text.replace(&r_line, "0.5 1.0");
    let error = from_str(&text).unwrap_err();
    assert!(matches!(
        error,
        UpfError::WrongLength { ref element, .. } if element == "H"
    ));

    let mut text = nc_upf(single_channel_nc());
    let local = text
        .split("<PP_LOCAL>")
        .nth(1)
        .unwrap()
        .split("</PP_LOCAL>")
        .next()
        .unwrap()
        .to_owned();
    text = text.replace(&local, "not-a-number");
    let error = from_str(&text).unwrap_err();
    assert!(matches!(
        error,
        UpfError::InvalidNumber { ref element, ref token, .. }
            if element == "H" && token == "not-a-number"
    ));
}

fn us_fixture(q_override: Option<f64>, legacy_polynomial: bool) -> String {
    let (r, rab, grid) = linear_grid(21, 0.25, 4.25);
    let local: Vec<f64> = r.iter().map(|&radius| -2.0 / radius).collect();
    let rhoatom = normalized_rhoatom(&grid, 1.0);
    let beta: Vec<f64> = r
        .iter()
        .map(|&radius| radius * (-radius * radius).exp())
        .collect();
    let cutoff_count = 15;
    let (weighted, q0_values, polynomial_sections, q_with_l) = if legacy_polynomial {
        let c0 = 1.0;
        let c1 = -0.5;
        let inner = 1.5;
        let expected: Vec<f64> = r.iter().map(|&radius| c0 + c1 * radius * radius).collect();
        let effective: Vec<f64> = r
            .iter()
            .zip(&expected)
            .map(|(&radius, &value)| radius * radius * value)
            .collect();
        let stored: Vec<f64> = r
            .iter()
            .enumerate()
            .map(|(index, &radius)| {
                if radius < inner {
                    0.0
                } else {
                    radius * radius * expected[index]
                }
            })
            .collect();
        (
            effective,
            stored,
            format!(
                r#"<PP_RINNER>{}</PP_RINNER><PP_QFCOEF>{}</PP_QFCOEF>"#,
                format_values(&[inner]),
                format_values(&[c0, c1])
            ),
            false,
        )
    } else {
        let q_values: Vec<f64> = r
            .iter()
            .map(|&radius| radius * radius * (-radius * radius).exp())
            .collect();
        (q_values.clone(), q_values, String::new(), true)
    };
    let q0 = q_override.unwrap_or_else(|| grid.integrate(&weighted).unwrap());
    let augmentation = if q_with_l {
        format!(
            r#"<PP_AUGMENTATION q_with_l="true" nqf="0" nqlc="1" cutoff_r_index="19">
      <PP_Q>{}</PP_Q>
      <PP_QIJL.1.1.0 first_index="1" second_index="1" composite_index="1" angular_momentum="0">{}</PP_QIJL.1.1.0>
    </PP_AUGMENTATION>"#,
            format_values(&[q0]),
            format_values(&q0_values)
        )
    } else {
        format!(
            r#"<PP_AUGMENTATION q_with_l="false" nqf="2" nqlc="1" cutoff_r_index="19">
      <PP_Q>{}</PP_Q>
      {}
      <PP_QIJ.1.1 first_index="1" second_index="1" composite_index="1">{}</PP_QIJ.1.1>
    </PP_AUGMENTATION>"#,
            format_values(&[q0]),
            polynomial_sections,
            format_values(&q0_values)
        )
    };
    format!(
        r#"<UPF version="2.0.1">
  <PP_HEADER element="H" pseudo_type="USPP" relativistic="scalar"
    is_ultrasoft="true" is_paw="false" is_coulomb="false" has_so="false"
    has_wfc="false" has_gipaw="false" core_correction="false" functional="PBE"
    z_valence="1.0" l_max="0" l_max_rho="0" l_local="0" mesh_size="21"
    number_of_wfc="0" number_of_proj="1"/>
  <PP_MESH mesh="21">
    <PP_R>{}</PP_R>
    <PP_RAB>{}</PP_RAB>
  </PP_MESH>
  <PP_LOCAL>{}</PP_LOCAL>
  <PP_NONLOCAL>
    <PP_BETA.1 index="1" label="S" angular_momentum="0" cutoff_radius_index="{}">{}</PP_BETA.1>
    <PP_DIJ>0.5</PP_DIJ>
    {}
  </PP_NONLOCAL>
  <PP_RHOATOM>{}</PP_RHOATOM>
</UPF>"#,
        format_values(&r),
        format_values(&rab),
        format_values(&local),
        cutoff_count,
        format_values(&beta),
        augmentation,
        format_values(&rhoatom),
    )
}

fn two_channel_us_fixture(channel_scales: [f64; 2]) -> String {
    two_channel_us_fixture_with_amplitudes(channel_scales, [[1.0, 0.4], [0.4, 0.8]], 1.0)
}

fn two_channel_us_fixture_with_amplitudes(
    channel_scales: [f64; 2],
    amplitudes: [[f64; 2]; 2],
    q0_12_factor: f64,
) -> String {
    let (r, rab, grid) = linear_grid(21, 0.25, 4.25);
    let local: Vec<f64> = r.iter().map(|&radius| -2.0 / radius).collect();
    let rhoatom = normalized_rhoatom(&grid, 1.0);
    let shape: Vec<f64> = r
        .iter()
        .map(|&radius| radius * radius * (-radius * radius).exp())
        .collect();
    let integral = grid.integrate(&shape).unwrap();
    let mut pp_q = Vec::with_capacity(4);
    for i in 0..2 {
        for j in 0..2 {
            pp_q.push(
                amplitudes[i][j] * channel_scales[i] * channel_scales[j] * integral * (1.0 - 5e-5),
            );
        }
    }
    let scaled_beta = |channel: usize| -> Vec<f64> {
        let scale = channel_scales[channel];
        r.iter()
            .map(|&radius| scale * radius * (-radius * radius).exp())
            .collect()
    };
    let q0_values = |i: usize, j: usize, factor: f64| -> Vec<f64> {
        let scale = channel_scales[i] * channel_scales[j] * amplitudes[i][j] * factor;
        shape.iter().map(|&value| scale * value).collect()
    };
    format!(
        r#"<UPF version="2.0.1">
  <PP_HEADER element="H" pseudo_type="USPP" relativistic="scalar"
    is_ultrasoft="true" is_paw="false" is_coulomb="false" has_so="false"
    has_wfc="false" has_gipaw="false" core_correction="false" functional="PBE"
    z_valence="1.0" l_max="0" l_max_rho="0" l_local="0" mesh_size="21"
    number_of_wfc="0" number_of_proj="2"/>
  <PP_MESH mesh="21">
    <PP_R>{}</PP_R>
    <PP_RAB>{}</PP_RAB>
  </PP_MESH>
  <PP_LOCAL>{}</PP_LOCAL>
  <PP_NONLOCAL>
    <PP_BETA.1 index="1" label="S" angular_momentum="0" cutoff_radius_index="15">{}</PP_BETA.1>
    <PP_BETA.2 index="2" label="S" angular_momentum="0" cutoff_radius_index="15">{}</PP_BETA.2>
    <PP_DIJ>0.5 0.0 0.0 0.6</PP_DIJ>
    <PP_AUGMENTATION q_with_l="true" nqf="0" nqlc="1" cutoff_r_index="19">
      <PP_Q>{}</PP_Q>
      <PP_QIJL.1.1.0 first_index="1" second_index="1" composite_index="1" angular_momentum="0">{}</PP_QIJL.1.1.0>
      <PP_QIJL.1.2.0 first_index="1" second_index="2" composite_index="2" angular_momentum="0">{}</PP_QIJL.1.2.0>
      <PP_QIJL.2.2.0 first_index="2" second_index="2" composite_index="3" angular_momentum="0">{}</PP_QIJL.2.2.0>
    </PP_AUGMENTATION>
  </PP_NONLOCAL>
  <PP_RHOATOM>{}</PP_RHOATOM>
</UPF>"#,
        format_values(&r),
        format_values(&rab),
        format_values(&local),
        format_values(&scaled_beta(0)),
        format_values(&scaled_beta(1)),
        format_values(&pp_q),
        format_values(&q0_values(0, 0, 1.0)),
        format_values(&q0_values(0, 1, q0_12_factor)),
        format_values(&q0_values(1, 1, 1.0)),
        format_values(&rhoatom),
    )
}

#[test]
fn reads_ultrasoft_and_legacy_qij_with_polynomial_coefficients() {
    let species = from_str(&us_fixture(None, false)).expect("US QIJL file");
    assert_eq!(species.kind, DatasetKind::Ultrasoft);
    let Some(Augmentation::Pairwise {
        cutoff_index,
        q_ijl,
    }) = &species.augmentation
    else {
        panic!("missing augmentation");
    };
    assert_eq!(*cutoff_index, 18);
    assert_eq!(q_ijl.len(), 1);

    let species = from_str(&us_fixture(None, true)).expect("US legacy QIJ file");
    let Some(Augmentation::Pairwise { q_ijl, .. }) = &species.augmentation else {
        panic!("missing augmentation");
    };
    assert_eq!(q_ijl.len(), 1);
    let r = species.grid.r();
    for (index, &radius) in r.iter().enumerate() {
        let expected = 1.0 - 0.5 * radius * radius;
        assert!(
            (q_ijl[0].values[index] - expected).abs() < 1e-10,
            "Q(r={radius}) = {}, expected {expected}",
            q_ijl[0].values[index]
        );
    }
}

#[test]
fn rejects_bad_polynomial_dimensions_and_ignores_numeric_comments() {
    let text = us_fixture(None, true).replace("nqlc=\"1\"", "nqlc=\"0\"");
    let error = from_str(&text).unwrap_err();
    assert!(matches!(
        error,
        UpfError::InvalidAttribute {
            ref attribute,
            ..
        } if attribute == "nqlc"
    ));

    let text = us_fixture(None, true);
    let start = text.find("<PP_RINNER>").unwrap() + "<PP_RINNER>".len();
    let end = start + text[start..].find("</PP_RINNER>").unwrap();
    let text = format!("{}<!-- empty -->{}", &text[..start], &text[end..]);
    let error = from_str(&text).unwrap_err();
    assert!(matches!(
        error,
        UpfError::WrongLength {
            ref section,
            ..
        } if section == "PP_RINNER"
    ));

    let text = nc_upf(single_channel_nc())
        .replace("</PP_R>", "<!-- a comment inside a numeric body --></PP_R>");
    from_str(&text).expect("numeric body with a comment");
}

#[test]
fn ultrasoft_q_check_fails_for_inconsistent_pp_q() {
    let error = from_str(&us_fixture(Some(123.0), false)).unwrap_err();
    assert!(matches!(
        error,
        UpfError::CheckFailed {
            check: "integral of Q^0 against PP_Q",
            ..
        }
    ));
}

#[test]
fn pp_q_check_is_invariant_under_projector_rescaling() {
    let species = from_str(&two_channel_us_fixture([1.0, 1.0])).expect("unscaled fixture");
    assert_eq!(species.projectors.len(), 2);
    for scale in [1e-6, 1e4] {
        let scaled = from_str(&two_channel_us_fixture([1.0, scale])).expect("rescaled projector");
        assert_eq!(scaled.projectors.len(), 2);
        for (base, rescaled) in species.projectors[1]
            .radial
            .iter()
            .zip(&scaled.projectors[1].radial)
        {
            assert!((rescaled - scale * base).abs() <= scale * base.abs() * 1e-12);
        }
    }
}

#[test]
fn pp_q_check_refuses_a_wrong_factor_in_one_q0_pair() {
    for scales in [[1.0, 1.0], [1.0, 1e-6], [1e4, 1.0]] {
        let text = two_channel_us_fixture(scales);
        let text = map_section_numbers(&text, "PP_QIJL.1.2.0", |_, value| 1.01 * value);
        let error = from_str(&text).unwrap_err();
        assert!(
            matches!(
                error,
                UpfError::CheckFailed {
                    check: "integral of Q^0 against PP_Q",
                    ..
                }
            ),
            "{scales:?}: {error:?}"
        );
    }
}

#[test]
fn pp_q_check_pins_both_scale_terms() {
    // |PP_Q_ij| dominates sqrt(|PP_Q_ii * PP_Q_jj|): the residual is above
    // 1e-4 * sqrt(...) and below 1e-4 * |PP_Q_ij|.
    let text = two_channel_us_fixture_with_amplitudes(
        [1.0, 1.0],
        [[1.0, 4.0], [4.0, 1.0]],
        1.0 - 5e-5 - 7e-5,
    );
    from_str(&text).expect("the off-diagonal PP_Q term sets the scale");

    // sqrt(|PP_Q_ii * PP_Q_jj|) dominates |PP_Q_ij|: the residual is above
    // 1e-4 * |PP_Q_ij| and below 1e-4 * sqrt(...).
    let text = two_channel_us_fixture_with_amplitudes(
        [1.0, 1.0],
        [[1.0, 0.1], [0.1, 1.0]],
        1.0 - 5e-5 + 5e-4,
    );
    from_str(&text).expect("the sqrt diagonal term sets the scale");
}

#[test]
fn pp_q_check_zero_case_bounds_the_integral_itself() {
    let base = two_channel_us_fixture([1.0, 1.0]);
    let zero = map_section_numbers(&base, "PP_Q", |_, _| 0.0);
    let zero = map_section_numbers(&zero, "PP_QIJL.1.1.0", |_, _| 0.0);
    let zero = map_section_numbers(&zero, "PP_QIJL.1.2.0", |_, _| 0.0);
    let zero = map_section_numbers(&zero, "PP_QIJL.2.2.0", |_, _| 0.0);
    from_str(&zero).expect("zero Q^0 and zero PP_Q");

    let nonzero = map_section_numbers(
        &zero,
        "PP_QIJL.1.1.0",
        |index, value| {
            if index == 5 { 1.0 } else { value }
        },
    );
    let error = from_str(&nonzero).unwrap_err();
    assert!(
        matches!(
            error,
            UpfError::CheckFailed {
                check: "integral of Q^0 against PP_Q",
                value,
                tolerance,
                ..
            } if value > 1e-4 && (tolerance - 1e-4).abs() < 1e-15
        ),
        "{error:?}"
    );
}

#[test]
fn cached_augmented_files_still_pass_the_pp_q_check() {
    // Files fetched by pull-request CI: a missing file is a skip locally and
    // a failure in CI through `test_file`.
    let ci_files = [
        "Al.pbe-n-kjpaw_psl.1.0.0.UPF",
        "Al.pbe-n-rrkjus_psl.1.0.0.UPF",
        "Fe.pbe-sp-van_ak.UPF",
        "Fe.pbe-spn-kjpaw_psl.1.0.0.UPF",
        "Fe.pbe-spn-rrkjus_psl.1.0.0.UPF",
        "O.pbe-n-kjpaw_psl.1.0.0.UPF",
        "O.pbe-n-rrkjus_psl.1.0.0.UPF",
        "O.pbe-van_ak.UPF",
        "Pt.rel-pbe-n-rrkjus_psl.1.0.0.UPF",
        "Si.pbe-n-kjpaw_psl.1.0.0.UPF",
        "Si.pbe-n-rrkjus_psl.1.0.0.UPF",
        "Ti.pbe-spn-kjpaw_psl.1.0.0.UPF",
        "Ti.pbe-spn-rrkjus_psl.1.0.0.UPF",
    ];
    // Fetched only by nightly: print a visible skip when absent, unless
    // TENRO_REQUIRE_ALL_DATASETS is set.
    let nightly_files = [
        "Cu.pbe-dn-kjpaw_psl.1.0.0.UPF",
        "Cu.pbe-dn-rrkjus_psl.1.0.0.UPF",
        "Si.pz-n-kjpaw_psl.0.1.UPF",
        "Si.pz-n-rrkjus_psl.0.1.UPF",
        "Sr.pbe-spn-kjpaw_psl.1.0.0.UPF",
        "Sr.pbe-spn-rrkjus_psl.1.0.0.UPF",
        "V.pbe-spnl-kjpaw_psl.1.0.0.UPF",
        "V.pbe-spnl-rrkjus_psl.1.0.0.UPF",
    ];
    let require_all =
        std::env::var_os("TENRO_REQUIRE_ALL_DATASETS").is_some_and(|value| !value.is_empty());
    let mut checked = 0;
    for name in ci_files {
        let Some(path) = dataset::test_file(name).expect("dataset lookup") else {
            continue;
        };
        from_file_with_warnings(&path).unwrap_or_else(|error| panic!("{name}: {error}"));
        checked += 1;
    }
    for name in nightly_files {
        match dataset::find(name) {
            Ok(path) => {
                from_file_with_warnings(&path).unwrap_or_else(|error| panic!("{name}: {error}"));
                checked += 1;
            }
            Err(error) if require_all => panic!("{name}: {error}"),
            Err(error) => eprintln!("skipping: dataset {name} is not cached ({error})"),
        }
    }
    eprintln!("checked {checked} cached augmented dataset files");
}

#[test]
fn reads_jth_v2_files_when_directory_is_set() {
    let Some(directory) = std::env::var_os("TENRO_JTH_UPF_DIR") else {
        eprintln!("skipping: TENRO_JTH_UPF_DIR is not set");
        return;
    };
    let directory = std::path::PathBuf::from(directory);
    for name in [
        "O.GGA_PBE-JTH.UPF",
        "V.GGA_PBE-JTH.UPF",
        "Sr.GGA_PBE-JTH.UPF",
    ] {
        let path = directory.join(name);
        let (species, warnings) =
            from_file_with_warnings(&path).unwrap_or_else(|error| panic!("{name}: {error}"));
        assert_eq!(species.kind, DatasetKind::Paw, "{name}");
        assert!(species.paw.is_some(), "{name}");
        assert!(
            warnings.is_empty(),
            "{name}: unexpected warnings: {warnings:?}"
        );
        eprintln!(
            "{name}: read with {} warnings: {warnings:?}",
            warnings.len()
        );
    }
}

fn paw_fixture(projector_scale: f64) -> String {
    let (r, rab, grid) = linear_grid(21, 0.25, 4.25);
    let local: Vec<f64> = r.iter().map(|&radius| -2.0 / radius).collect();
    let rhoatom = normalized_rhoatom(&grid, 1.0);
    let smooth: Vec<f64> = r.iter().map(|&radius| (-radius * radius).exp()).collect();
    let all_electron: Vec<f64> = r
        .iter()
        .map(|&radius| (1.0 + 0.3 * radius) * (-radius * radius).exp())
        .collect();
    let beta_cutoff_count = 15;
    let normalization_values: Vec<f64> = r
        .iter()
        .zip(&smooth)
        .map(|(&radius, &value)| radius * radius * value * value)
        .collect();
    let normalization: f64 = (0..beta_cutoff_count)
        .map(|index| {
            let weight = if index == 0 || index == beta_cutoff_count - 1 {
                1.0 / 3.0
            } else if index % 2 == 1 {
                4.0 / 3.0
            } else {
                2.0 / 3.0
            };
            weight * normalization_values[index] * 0.2
        })
        .sum();
    let projector: Vec<f64> = r
        .iter()
        .zip(&smooth)
        .map(|(&radius, &value)| radius * projector_scale * value / normalization)
        .collect();
    let cutoff_count = 19;
    let difference: Vec<f64> = r
        .iter()
        .enumerate()
        .map(|(index, &radius)| {
            if index < cutoff_count {
                radius
                    * radius
                    * (all_electron[index] * all_electron[index] - smooth[index] * smooth[index])
            } else {
                0.0
            }
        })
        .collect();
    let q = grid.integrate(&difference).unwrap();
    let ae_raw: Vec<f64> = r
        .iter()
        .zip(&all_electron)
        .map(|(&radius, &value)| radius * value)
        .collect();
    let ps_raw: Vec<f64> = r
        .iter()
        .zip(&smooth)
        .map(|(&radius, &value)| radius * value)
        .collect();
    let chi_raw: Vec<f64> = r
        .iter()
        .map(|&radius| radius * (-1.5 * radius * radius).exp())
        .collect();
    let nlcc: Vec<f64> = r.iter().map(|&radius| (-2.0 * radius).exp()).collect();
    let ae_nlcc: Vec<f64> = r.iter().map(|&radius| (-radius).exp()).collect();
    format!(
        r#"<UPF version="2.0.1">
  <PP_HEADER element="H" pseudo_type="PAW" relativistic="scalar"
    is_ultrasoft="true" is_paw="true" is_coulomb="false" has_so="false"
    has_wfc="true" has_gipaw="false" core_correction="true" functional="PBE"
    z_valence="1.0" l_max="0" l_max_rho="0" l_local="0" mesh_size="21"
    number_of_wfc="1" number_of_proj="1"/>
  <PP_MESH mesh="21">
    <PP_R>{}</PP_R>
    <PP_RAB>{}</PP_RAB>
  </PP_MESH>
  <PP_NLCC>{}</PP_NLCC>
  <PP_LOCAL>{}</PP_LOCAL>
  <PP_NONLOCAL>
    <PP_BETA.1 index="1" label="S" angular_momentum="0" cutoff_radius_index="{}">{}</PP_BETA.1>
    <PP_DIJ>0.5</PP_DIJ>
    <PP_AUGMENTATION q_with_l="true" nqf="0" nqlc="1" cutoff_r_index="{}">
      <PP_Q>{}</PP_Q>
      <PP_QIJL.1.1.0 first_index="1" second_index="1" composite_index="1" angular_momentum="0">{}</PP_QIJL.1.1.0>
    </PP_AUGMENTATION>
  </PP_NONLOCAL>
  <PP_PSWFC>
    <PP_CHI.1 index="1" label="S" l="0" occupation="0.75">{}</PP_CHI.1>
  </PP_PSWFC>
  <PP_FULL_WFC number_of_wfc="1">
    <PP_AEWFC.1 index="1" label="S" l="0">{}</PP_AEWFC.1>
    <PP_PSWFC.1 index="1" label="S" l="0">{}</PP_PSWFC.1>
  </PP_FULL_WFC>
  <PP_RHOATOM>{}</PP_RHOATOM>
  <PP_PAW paw_data_format="2" core_energy="-10.0">
    <PP_OCCUPATIONS>2.0</PP_OCCUPATIONS>
    <PP_AE_NLCC>{}</PP_AE_NLCC>
  </PP_PAW>
</UPF>"#,
        format_values(&r),
        format_values(&rab),
        format_values(&nlcc),
        format_values(&local),
        beta_cutoff_count,
        format_values(&projector),
        cutoff_count,
        format_values(&[q]),
        format_values(&difference),
        format_values(&chi_raw),
        format_values(&ae_raw),
        format_values(&ps_raw),
        format_values(&rhoatom),
        format_values(&ae_nlcc),
    )
}

fn two_channel_paw_fixture(
    channel_scales: [f64; 2],
    diagonal_multipole_factor: f64,
    cross_pp_q: f64,
    cross_multipole_residual: f64,
    diagonal_pp_q_factor: f64,
) -> String {
    let (r, rab, grid) = linear_grid(21, 0.25, 4.25);
    let local: Vec<f64> = r.iter().map(|&radius| -2.0 / radius).collect();
    let rhoatom = normalized_rhoatom(&grid, 1.0);
    let cutoff_count = 19;
    let beta_cutoff_count = 19;
    let make_wave = |low: usize, high: usize, slope: f64, scale: f64| -> (Vec<f64>, Vec<f64>) {
        let mut smooth = Vec::with_capacity(r.len());
        let mut all_electron = Vec::with_capacity(r.len());
        for (index, &radius) in r.iter().enumerate() {
            if (low..=high).contains(&index) {
                let ps = scale * radius * (-radius * radius).exp();
                smooth.push(ps);
                all_electron.push((1.0 + slope * radius) * ps);
            } else {
                smooth.push(0.0);
                all_electron.push(0.0);
            }
        }
        (all_electron, smooth)
    };
    let (ae0, ps0) = make_wave(1, 8, 0.3, channel_scales[0]);
    let (ae1, ps1) = make_wave(10, 17, 0.2, channel_scales[1]);
    let all_electron = [ae0, ae1];
    let smooth = [ps0, ps1];
    let beta_raw: [Vec<f64>; 2] = std::array::from_fn(|channel| {
        let values: Vec<f64> = r
            .iter()
            .enumerate()
            .map(|(index, &radius)| {
                radius * radius * smooth[channel][index] * smooth[channel][index]
            })
            .collect();
        let norm = integrate_odd_prefix(&grid, &values, beta_cutoff_count);
        r.iter()
            .enumerate()
            .map(|(index, &radius)| radius * smooth[channel][index] / norm)
            .collect()
    });
    let difference = |i: usize, j: usize, index: usize| -> f64 {
        all_electron[i][index] * all_electron[j][index] - smooth[i][index] * smooth[j][index]
    };
    let pp_q_pair = |i: usize, j: usize| -> f64 {
        let values: Vec<f64> = r
            .iter()
            .enumerate()
            .map(|(index, &radius)| radius * radius * difference(i, j, index))
            .collect();
        integrate_odd_prefix(&grid, &values, cutoff_count)
    };
    let pp_q = [
        diagonal_pp_q_factor * pp_q_pair(0, 0),
        cross_pp_q,
        cross_pp_q,
        pp_q_pair(1, 1),
    ];
    let base_qijl_l0 = |i: usize| -> Vec<f64> {
        r.iter()
            .enumerate()
            .map(|(index, &radius)| {
                if index < cutoff_count {
                    radius * radius * difference(i, i, index)
                } else {
                    0.0
                }
            })
            .collect()
    };
    let qijl_l0 = |i: usize| -> Vec<f64> {
        let factor = if i == 0 { diagonal_pp_q_factor } else { 1.0 };
        base_qijl_l0(i)
            .iter()
            .map(|&value| factor * value)
            .collect()
    };
    let qijl_l2 = |i: usize| -> Vec<f64> {
        base_qijl_l0(i)
            .iter()
            .map(|&value| diagonal_multipole_factor * value)
            .collect()
    };
    let g: Vec<f64> = r.iter().map(|&radius| (-radius * radius).exp()).collect();
    let cross_l0 = if cross_pp_q == 0.0 {
        vec![0.0; r.len()]
    } else {
        let weighted: Vec<f64> = r
            .iter()
            .enumerate()
            .map(|(index, &radius)| {
                if index <= 15 {
                    radius * radius * g[index]
                } else {
                    0.0
                }
            })
            .collect();
        let norm = grid.integrate(&weighted).unwrap();
        let coeff = cross_pp_q / norm;
        r.iter()
            .enumerate()
            .map(|(index, &radius)| {
                if index <= 15 {
                    radius * radius * coeff * g[index]
                } else {
                    0.0
                }
            })
            .collect()
    };
    let cross_l2 = if cross_multipole_residual == 0.0 {
        vec![0.0; r.len()]
    } else {
        let weighted: Vec<f64> = r
            .iter()
            .enumerate()
            .map(|(index, &radius)| {
                if index <= 15 {
                    radius.powi(4) * g[index]
                } else {
                    0.0
                }
            })
            .collect();
        let norm = integrate_odd_prefix(&grid, &weighted, cutoff_count);
        let coeff = cross_multipole_residual / norm;
        r.iter()
            .enumerate()
            .map(|(index, &radius)| {
                if index <= 15 {
                    radius * radius * coeff * g[index]
                } else {
                    0.0
                }
            })
            .collect()
    };
    let ae_raw = |channel: usize| -> Vec<f64> {
        r.iter()
            .enumerate()
            .map(|(index, &radius)| radius * all_electron[channel][index])
            .collect()
    };
    let ps_raw = |channel: usize| -> Vec<f64> {
        r.iter()
            .enumerate()
            .map(|(index, &radius)| radius * smooth[channel][index])
            .collect()
    };
    let chi_raw: Vec<f64> = r
        .iter()
        .map(|&radius| radius * (-1.5 * radius * radius).exp())
        .collect();
    let nlcc: Vec<f64> = r.iter().map(|&radius| (-2.0 * radius).exp()).collect();
    let ae_nlcc: Vec<f64> = r.iter().map(|&radius| (-radius).exp()).collect();
    format!(
        r#"<UPF version="2.0.1">
  <PP_HEADER element="H" pseudo_type="PAW" relativistic="scalar"
    is_ultrasoft="true" is_paw="true" is_coulomb="false" has_so="false"
    has_wfc="true" has_gipaw="false" core_correction="true" functional="PBE"
    z_valence="1.0" l_max="1" l_max_rho="0" l_local="0" mesh_size="21"
    number_of_wfc="1" number_of_proj="2"/>
  <PP_MESH mesh="21">
    <PP_R>{}</PP_R>
    <PP_RAB>{}</PP_RAB>
  </PP_MESH>
  <PP_NLCC>{}</PP_NLCC>
  <PP_LOCAL>{}</PP_LOCAL>
  <PP_NONLOCAL>
    <PP_BETA.1 index="1" label="P" angular_momentum="1" cutoff_radius_index="{}">{}</PP_BETA.1>
    <PP_BETA.2 index="2" label="P" angular_momentum="1" cutoff_radius_index="{}">{}</PP_BETA.2>
    <PP_DIJ>0.5 0.0 0.0 0.6</PP_DIJ>
    <PP_AUGMENTATION q_with_l="true" nqf="0" nqlc="3" cutoff_r_index="{}">
      <PP_Q>{}</PP_Q>
      <PP_QIJL.1.1.0 first_index="1" second_index="1" composite_index="1" angular_momentum="0">{}</PP_QIJL.1.1.0>
      <PP_QIJL.1.1.2 first_index="1" second_index="1" composite_index="2" angular_momentum="2">{}</PP_QIJL.1.1.2>
      <PP_QIJL.1.2.0 first_index="1" second_index="2" composite_index="3" angular_momentum="0">{}</PP_QIJL.1.2.0>
      <PP_QIJL.1.2.2 first_index="1" second_index="2" composite_index="4" angular_momentum="2">{}</PP_QIJL.1.2.2>
      <PP_QIJL.2.2.0 first_index="2" second_index="2" composite_index="5" angular_momentum="0">{}</PP_QIJL.2.2.0>
      <PP_QIJL.2.2.2 first_index="2" second_index="2" composite_index="6" angular_momentum="2">{}</PP_QIJL.2.2.2>
    </PP_AUGMENTATION>
  </PP_NONLOCAL>
  <PP_PSWFC>
    <PP_CHI.1 index="1" label="S" l="0" occupation="0.75">{}</PP_CHI.1>
  </PP_PSWFC>
  <PP_FULL_WFC number_of_wfc="2">
    <PP_AEWFC.1 index="1" label="P" l="1">{}</PP_AEWFC.1>
    <PP_PSWFC.1 index="1" label="P" l="1">{}</PP_PSWFC.1>
    <PP_AEWFC.2 index="2" label="P" l="1">{}</PP_AEWFC.2>
    <PP_PSWFC.2 index="2" label="P" l="1">{}</PP_PSWFC.2>
  </PP_FULL_WFC>
  <PP_RHOATOM>{}</PP_RHOATOM>
  <PP_PAW paw_data_format="2" core_energy="-10.0">
    <PP_OCCUPATIONS>2.0 0.0</PP_OCCUPATIONS>
    <PP_AE_NLCC>{}</PP_AE_NLCC>
  </PP_PAW>
</UPF>"#,
        format_values(&r),
        format_values(&rab),
        format_values(&nlcc),
        format_values(&local),
        beta_cutoff_count,
        format_values(&beta_raw[0]),
        beta_cutoff_count,
        format_values(&beta_raw[1]),
        cutoff_count,
        format_values(&pp_q),
        format_values(&qijl_l0(0)),
        format_values(&qijl_l2(0)),
        format_values(&cross_l0),
        format_values(&cross_l2),
        format_values(&qijl_l0(1)),
        format_values(&qijl_l2(1)),
        format_values(&chi_raw),
        format_values(&ae_raw(0)),
        format_values(&ps_raw(0)),
        format_values(&ae_raw(1)),
        format_values(&ps_raw(1)),
        format_values(&rhoatom),
        format_values(&ae_nlcc),
    )
}

fn paw_zero_scale_fixture(pp_q_value: f64, multipole_l2_residual: f64) -> String {
    let (r, rab, grid) = linear_grid(21, 0.25, 4.25);
    let local: Vec<f64> = r.iter().map(|&radius| -2.0 / radius).collect();
    let rhoatom = normalized_rhoatom(&grid, 1.0);
    let cutoff_count = 11;
    let beta_cutoff_count = 17;
    let smooth: Vec<f64> = r
        .iter()
        .enumerate()
        .map(|(index, &radius)| {
            if (11..=16).contains(&index) {
                radius * (-radius * radius).exp()
            } else {
                0.0
            }
        })
        .collect();
    let all_electron: Vec<f64> = r
        .iter()
        .enumerate()
        .map(|(index, &radius)| {
            if (11..=16).contains(&index) {
                (1.0 + 0.3 * radius) * smooth[index]
            } else {
                0.0
            }
        })
        .collect();
    let normalization_values: Vec<f64> = r
        .iter()
        .enumerate()
        .map(|(index, &radius)| radius * radius * smooth[index] * smooth[index])
        .collect();
    let normalization = integrate_odd_prefix(&grid, &normalization_values, beta_cutoff_count);
    let beta_raw: Vec<f64> = r
        .iter()
        .enumerate()
        .map(|(index, &radius)| radius * smooth[index] / normalization)
        .collect();
    let g: Vec<f64> = r.iter().map(|&radius| (-radius * radius).exp()).collect();
    let raw_l0 = if pp_q_value == 0.0 {
        vec![0.0; r.len()]
    } else {
        let weighted: Vec<f64> = r
            .iter()
            .enumerate()
            .map(|(index, &radius)| {
                if index <= 8 {
                    radius * radius * g[index]
                } else {
                    0.0
                }
            })
            .collect();
        let norm = grid.integrate(&weighted).unwrap();
        let coeff = pp_q_value / norm;
        r.iter()
            .enumerate()
            .map(|(index, &radius)| {
                if index <= 8 {
                    radius * radius * coeff * g[index]
                } else {
                    0.0
                }
            })
            .collect()
    };
    let raw_l2 = if multipole_l2_residual == 0.0 {
        vec![0.0; r.len()]
    } else {
        let weighted: Vec<f64> = r
            .iter()
            .enumerate()
            .map(|(index, &radius)| {
                if index <= 8 {
                    radius.powi(4) * g[index]
                } else {
                    0.0
                }
            })
            .collect();
        let norm = integrate_odd_prefix(&grid, &weighted, cutoff_count);
        let coeff = multipole_l2_residual / norm;
        r.iter()
            .enumerate()
            .map(|(index, &radius)| {
                if index <= 8 {
                    radius * radius * coeff * g[index]
                } else {
                    0.0
                }
            })
            .collect()
    };
    let ae_raw: Vec<f64> = r
        .iter()
        .enumerate()
        .map(|(index, &radius)| radius * all_electron[index])
        .collect();
    let ps_raw: Vec<f64> = r
        .iter()
        .enumerate()
        .map(|(index, &radius)| radius * smooth[index])
        .collect();
    let chi_raw: Vec<f64> = r
        .iter()
        .map(|&radius| radius * (-1.5 * radius * radius).exp())
        .collect();
    let nlcc: Vec<f64> = r.iter().map(|&radius| (-2.0 * radius).exp()).collect();
    let ae_nlcc: Vec<f64> = r.iter().map(|&radius| (-radius).exp()).collect();
    format!(
        r#"<UPF version="2.0.1">
  <PP_HEADER element="H" pseudo_type="PAW" relativistic="scalar"
    is_ultrasoft="true" is_paw="true" is_coulomb="false" has_so="false"
    has_wfc="true" has_gipaw="false" core_correction="true" functional="PBE"
    z_valence="1.0" l_max="1" l_max_rho="0" l_local="0" mesh_size="21"
    number_of_wfc="1" number_of_proj="1"/>
  <PP_MESH mesh="21">
    <PP_R>{}</PP_R>
    <PP_RAB>{}</PP_RAB>
  </PP_MESH>
  <PP_NLCC>{}</PP_NLCC>
  <PP_LOCAL>{}</PP_LOCAL>
  <PP_NONLOCAL>
    <PP_BETA.1 index="1" label="P" angular_momentum="1" cutoff_radius_index="{}">{}</PP_BETA.1>
    <PP_DIJ>0.5</PP_DIJ>
    <PP_AUGMENTATION q_with_l="true" nqf="0" nqlc="3" cutoff_r_index="{}">
      <PP_Q>{}</PP_Q>
      <PP_QIJL.1.1.0 first_index="1" second_index="1" composite_index="1" angular_momentum="0">{}</PP_QIJL.1.1.0>
      <PP_QIJL.1.1.2 first_index="1" second_index="1" composite_index="2" angular_momentum="2">{}</PP_QIJL.1.1.2>
    </PP_AUGMENTATION>
  </PP_NONLOCAL>
  <PP_PSWFC>
    <PP_CHI.1 index="1" label="S" l="0" occupation="0.75">{}</PP_CHI.1>
  </PP_PSWFC>
  <PP_FULL_WFC number_of_wfc="1">
    <PP_AEWFC.1 index="1" label="P" l="1">{}</PP_AEWFC.1>
    <PP_PSWFC.1 index="1" label="P" l="1">{}</PP_PSWFC.1>
  </PP_FULL_WFC>
  <PP_RHOATOM>{}</PP_RHOATOM>
  <PP_PAW paw_data_format="2" core_energy="-10.0">
    <PP_OCCUPATIONS>2.0</PP_OCCUPATIONS>
    <PP_AE_NLCC>{}</PP_AE_NLCC>
  </PP_PAW>
</UPF>"#,
        format_values(&r),
        format_values(&rab),
        format_values(&nlcc),
        format_values(&local),
        beta_cutoff_count,
        format_values(&beta_raw),
        cutoff_count,
        format_values(&[pp_q_value]),
        format_values(&raw_l0),
        format_values(&raw_l2),
        format_values(&chi_raw),
        format_values(&ae_raw),
        format_values(&ps_raw),
        format_values(&rhoatom),
        format_values(&ae_nlcc),
    )
}

#[test]
fn reads_paw_with_dual_projectors_occupations_and_checks() {
    let species = from_str(&paw_fixture(1.0)).expect("PAW fixture");
    assert_eq!(species.kind, DatasetKind::Paw);
    let waves = species.paw.as_ref().unwrap();
    assert_eq!(waves.core_energy, Some(-5.0));
    assert_eq!(waves.reference_occupations, Some(vec![2.0]));
    assert_eq!(species.atomic.orbitals.len(), 1);
    assert_eq!(species.atomic.orbitals[0].occupation, Some(0.75));
    assert!(
        species.atomic.orbitals[0]
            .radial
            .iter()
            .all(|value| value.is_finite())
    );
    assert!(species.atomic.density.iter().all(|value| value.is_finite()));
    let core = species.core.as_ref().unwrap();
    assert!(core.all_electron.is_some());
}

#[test]
fn paw_duality_failure_is_reported() {
    let error = from_str(&paw_fixture(2.0)).unwrap_err();
    assert!(matches!(
        error,
        UpfError::CheckFailed {
            check: "projector duality",
            ..
        }
    ));
}

#[test]
fn paw_multipole_check_is_invariant_under_channel_rescaling() {
    // Factor 1.0002 puts the multipole residual at about 6.2e-5 * S (passes);
    // 1.0005 puts it at about 1.5e-4 * S (fails).
    for (factor, should_pass) in [(1.0002, true), (1.0005, false)] {
        for scales in [[1.0, 1.0], [1e4, 1.0], [1e-6, 1.0]] {
            let text = two_channel_paw_fixture(scales, factor, 0.0, 0.0, 1.0);
            let result = from_str(&text);
            if should_pass {
                result
                    .unwrap_or_else(|error| panic!("scales {scales:?}, factor {factor}: {error}"));
            } else {
                let error = result.expect_err("multipole residual above tolerance");
                assert!(
                    matches!(
                        error,
                        UpfError::CheckFailed {
                            check: "PP_QIJL multipole against partial-wave difference",
                            ..
                        }
                    ),
                    "scales {scales:?}, factor {factor}: {error:?}"
                );
            }
        }
    }
}

#[test]
fn paw_pp_q_check_is_invariant_under_channel_rescaling_with_nonzero_scale() {
    // Factor 1.0002 puts the PP_Q residual at about 5.4e-5 * S (passes);
    // 1.0005 puts it at about 1.35e-4 * S (fails).
    for (factor, should_pass) in [(1.0002, true), (1.0005, false)] {
        for scales in [[1.0, 1.0], [1e4, 1.0], [1e-6, 1.0]] {
            let text = two_channel_paw_fixture(scales, 1.0, 0.0, 0.0, factor);
            let result = from_str(&text);
            if should_pass {
                result
                    .unwrap_or_else(|error| panic!("scales {scales:?}, factor {factor}: {error}"));
            } else {
                let error = result.expect_err("PP_Q residual above tolerance");
                assert!(
                    matches!(
                        error,
                        UpfError::CheckFailed {
                            check: "PP_Q against partial-wave difference",
                            ..
                        }
                    ),
                    "scales {scales:?}, factor {factor}: {error:?}"
                );
            }
        }
    }
}

#[test]
fn paw_multipole_check_refuses_a_wrong_factor_in_one_multipole() {
    let text = two_channel_paw_fixture([1.0, 1.0], 1.01, 0.0, 0.0, 1.0);
    let error = from_str(&text).unwrap_err();
    assert!(
        matches!(
            error,
            UpfError::CheckFailed {
                check: "PP_QIJL multipole against partial-wave difference",
                ..
            }
        ),
        "{error:?}"
    );
}

#[test]
fn paw_partial_wave_checks_use_one_over_1e4_when_the_scale_is_zero() {
    // The partial waves vanish on the augmentation range: S = 0, so the
    // residuals themselves must be at most 1e-4.
    from_str(&paw_zero_scale_fixture(5e-5, 5e-5)).expect("residuals at 5e-5 pass");

    let error = from_str(&paw_zero_scale_fixture(2e-4, 0.0)).unwrap_err();
    assert!(
        matches!(
            error,
            UpfError::CheckFailed {
                check: "PP_Q against partial-wave difference",
                value,
                tolerance,
                ..
            } if value > 1e-4 && (tolerance - 1e-4).abs() < 1e-15
        ),
        "{error:?}"
    );

    let error = from_str(&paw_zero_scale_fixture(0.0, 2e-4)).unwrap_err();
    assert!(
        matches!(
            error,
            UpfError::CheckFailed {
                check: "PP_QIJL multipole against partial-wave difference",
                value,
                tolerance,
                ..
            } if value > 1e-4 && (tolerance - 1e-4).abs() < 1e-15
        ),
        "{error:?}"
    );
}

#[test]
fn paw_cross_pair_checks_use_one_over_1e4_when_the_scale_is_zero() {
    // Cross pair with S = 0: PP_Q is nonzero, so the PP_Q check must reject it.
    let error = from_str(&two_channel_paw_fixture([1.0, 1.0], 1.0, 2e-4, 0.0, 1.0)).unwrap_err();
    assert!(
        matches!(
            error,
            UpfError::CheckFailed {
                check: "PP_Q against partial-wave difference",
                ..
            }
        ),
        "{error:?}"
    );
    // A nonzero cross multipole is rejected against the same S = 0 rule.
    let error = from_str(&two_channel_paw_fixture([1.0, 1.0], 1.0, 0.0, 2e-4, 1.0)).unwrap_err();
    assert!(
        matches!(
            error,
            UpfError::CheckFailed {
                check: "PP_QIJL multipole against partial-wave difference",
                ..
            }
        ),
        "{error:?}"
    );
}

#[test]
fn accepts_legacy_polynomial_tag_alias() {
    let text = us_fixture(None, true).replace("PP_QFCOEF", "PP_QFCOEFF");
    let species = from_str(&text).expect("legacy PP_QFCOEFF alias");
    assert_eq!(species.kind, DatasetKind::Ultrasoft);
}

#[test]
fn warns_on_real_polynomial_ultrasoft_files_at_the_local_tail() {
    for (name, element, expected_r, expected_delta) in [
        ("O.pbe-van_ak.UPF", "O", 8.085, 9.143e-6),
        ("Fe.pbe-sp-van_ak.UPF", "Fe", 8.011, 3.674e-6),
    ] {
        let Some(path) = dataset::test_file(name).expect("lookup") else {
            return;
        };
        let (species, warnings) =
            from_file_with_warnings(&path).unwrap_or_else(|error| panic!("{name}: {error}"));
        assert_eq!(species.kind, DatasetKind::Ultrasoft, "{name}");
        assert_eq!(species.xc, XcLabel::Pbe, "{name}");
        assert!(
            matches!(species.augmentation, Some(Augmentation::Pairwise { .. })),
            "{name}"
        );
        assert_local_tail_warning(name, &warnings, name, expected_delta, expected_r);
        if element == "Fe" {
            assert!(
                warnings
                    .iter()
                    .any(|warning| matches!(warning, UpfWarning::ValenceChargeMismatch { .. })),
                "{name}: expected a valence-charge warning, got {warnings:?}"
            );
            assert!(
                warnings.iter().all(|warning| matches!(
                    warning,
                    UpfWarning::ValenceChargeMismatch { .. }
                        | UpfWarning::LocalPotentialTail { .. }
                )),
                "{name}: unexpected warning {warnings:?}"
            );
        } else {
            assert!(
                warnings
                    .iter()
                    .all(|warning| matches!(warning, UpfWarning::LocalPotentialTail { .. })),
                "{name}: unexpected warning {warnings:?}"
            );
        }
        let checked = species
            .grid
            .r()
            .iter()
            .position(|&radius| radius >= 8.0)
            .unwrap_or(species.grid.r().len() - 1);
        let residual = 2.0
            * (species.grid.r()[checked] * species.local.radial[checked] + species.z_valence).abs();
        assert!(
            (residual - expected_delta).abs() <= expected_delta * 1e-3 + 1e-12,
            "{name}: {element} tail residual {residual:e} != {expected_delta:e}"
        );
    }
}

#[test]
fn reads_all_first_set_reference_files_with_the_expected_tail_band() {
    let cases = [
        (
            "Si.pbe-n-kjpaw_psl.1.0.0.UPF",
            DatasetKind::Paw,
            4.0,
            8.052,
            3.691e-7,
        ),
        (
            "Si.pbe-n-rrkjus_psl.1.0.0.UPF",
            DatasetKind::Ultrasoft,
            4.0,
            8.052,
            1.977e-7,
        ),
        (
            "Si_ONCV_PBE-1.2.upf",
            DatasetKind::NormConserving,
            4.0,
            6.010,
            4.211e-6,
        ),
        (
            "O.pbe-n-kjpaw_psl.1.0.0.UPF",
            DatasetKind::Paw,
            6.0,
            8.029,
            6.034e-8,
        ),
        (
            "O.pbe-n-rrkjus_psl.1.0.0.UPF",
            DatasetKind::Ultrasoft,
            6.0,
            8.029,
            1.584e-6,
        ),
        (
            "O_ONCV_PBE-1.2.upf",
            DatasetKind::NormConserving,
            6.0,
            6.010,
            1.079e-5,
        ),
        (
            "Al.pbe-n-kjpaw_psl.1.0.0.UPF",
            DatasetKind::Paw,
            3.0,
            8.045,
            2.951e-7,
        ),
        (
            "Al.pbe-n-rrkjus_psl.1.0.0.UPF",
            DatasetKind::Ultrasoft,
            3.0,
            8.045,
            9.738e-7,
        ),
        (
            "Al_ONCV_PBE-1.2.upf",
            DatasetKind::NormConserving,
            11.0,
            6.010,
            1.581e-7,
        ),
        (
            "Fe.pbe-spn-kjpaw_psl.1.0.0.UPF",
            DatasetKind::Paw,
            16.0,
            8.100,
            1.362e-6,
        ),
        (
            "Fe.pbe-spn-rrkjus_psl.1.0.0.UPF",
            DatasetKind::Ultrasoft,
            16.0,
            8.100,
            4.774e-6,
        ),
        (
            "Fe_ONCV_PBE-1.2.upf",
            DatasetKind::NormConserving,
            16.0,
            6.010,
            3.468e-5,
        ),
        (
            "Ti.pbe-spn-kjpaw_psl.1.0.0.UPF",
            DatasetKind::Paw,
            12.0,
            8.036,
            1.949e-7,
        ),
        (
            "Ti.pbe-spn-rrkjus_psl.1.0.0.UPF",
            DatasetKind::Ultrasoft,
            12.0,
            8.036,
            6.785e-6,
        ),
        (
            "Ti_ONCV_PBE-1.2.upf",
            DatasetKind::NormConserving,
            12.0,
            6.010,
            3.774e-6,
        ),
    ];
    for (name, kind, z_valence, expected_r, expected_delta) in cases {
        let Some(path) = dataset::test_file(name).expect("lookup") else {
            return;
        };
        let (species, warnings) =
            from_file_with_warnings(&path).unwrap_or_else(|error| panic!("{name}: {error}"));
        assert_eq!(species.kind, kind, "{name}");
        assert_eq!(species.z_valence, z_valence, "{name}");
        let checked = species
            .grid
            .r()
            .iter()
            .position(|&radius| radius >= 8.0)
            .unwrap_or(species.grid.r().len() - 1);
        let checked_r = species.grid.r()[checked];
        assert!(
            (checked_r - expected_r).abs() <= 5e-4,
            "{name}: check radius {checked_r} != {expected_r}"
        );
        let residual = 2.0 * (checked_r * species.local.radial[checked] + species.z_valence).abs();
        assert!(
            (residual - expected_delta).abs() <= expected_delta * 1e-3 + 1e-12,
            "{name}: tail residual {residual:e} != {expected_delta:e}"
        );
        if expected_delta > 1e-6 {
            assert_local_tail_warning(name, &warnings, name, expected_delta, expected_r);
        } else {
            assert_no_local_tail_warning(name, &warnings);
        }
        assert!(
            warnings.iter().all(|warning| matches!(
                warning,
                UpfWarning::ValenceChargeMismatch { .. } | UpfWarning::LocalPotentialTail { .. }
            )),
            "{name}: unexpected warning {warnings:?}"
        );
        for warning in &warnings {
            let UpfWarning::ValenceChargeMismatch {
                integrated,
                z_valence: warned_z,
                relative_difference,
                r_max,
                ..
            } = warning
            else {
                continue;
            };
            assert_eq!(*warned_z, z_valence, "{name}");
            assert!((*integrated - z_valence).abs() > 1e-2, "{name}");
            assert!(
                (*relative_difference - (*integrated - z_valence).abs() / z_valence).abs() < 1e-14,
                "{name}"
            );
            assert_eq!(*r_max, species.grid.last(), "{name}");
        }
    }
}

#[test]
fn warns_on_real_relativistic_ultrasoft_file_at_the_local_tail() {
    let Some(path) = dataset::test_file("Pt.rel-pbe-n-rrkjus_psl.1.0.0.UPF").expect("lookup")
    else {
        return;
    };
    let (species, warnings) = from_file_with_warnings(&path).expect("read Pt ultrasoft file");
    assert_eq!(species.kind, DatasetKind::Ultrasoft);
    assert_eq!(species.projectors.len(), 10);
    assert!(species.projectors.iter().all(|channel| channel.j.is_some()));
    assert_eq!(species.atomic.orbitals.len(), 5);
    assert_eq!(species.xc, XcLabel::Pbe);
    assert_local_tail_warning(
        "Pt",
        &warnings,
        "Pt.rel-pbe-n-rrkjus_psl.1.0.0.UPF",
        7.127e-6,
        8.011,
    );
    assert!(
        warnings
            .iter()
            .all(|warning| matches!(warning, UpfWarning::LocalPotentialTail { .. })),
        "unexpected warning {warnings:?}"
    );
    let checked = species
        .grid
        .r()
        .iter()
        .position(|&radius| radius >= 8.0)
        .unwrap_or(species.grid.r().len() - 1);
    let residual =
        2.0 * (species.grid.r()[checked] * species.local.radial[checked] + species.z_valence).abs();
    assert!(
        (residual - 7.127e-6).abs() <= 7.127e-6 * 1e-3 + 1e-12,
        "Pt tail residual {residual:e}"
    );
}

#[test]
fn ignores_nlcc_wrong_length_when_flag_is_off() {
    let mut spec = single_channel_nc();
    spec.extra_sections = "<PP_NLCC>1 2</PP_NLCC>".to_owned();
    let (species, warnings) = tenro_atomdata::upf::from_str_with_warnings(&nc_upf(spec)).unwrap();
    assert!(species.core.is_none());
    assert_eq!(
        warnings,
        vec![UpfWarning::IgnoredNlcc {
            element: "H".to_owned()
        }]
    );
}

#[test]
fn rejects_core_correction_without_nlcc() {
    let mut spec = single_channel_nc();
    spec.header_attrs = spec
        .header_attrs
        .replace("core_correction=\"false\"", "core_correction=\"true\"");
    let error = from_str(&nc_upf(spec)).unwrap_err();
    assert!(matches!(
        error,
        UpfError::MissingSection { ref section, .. } if section == "PP_NLCC"
    ));
}

#[test]
fn rejects_missing_section_in_an_otherwise_valid_file() {
    let text = remove_element(&nc_upf(single_channel_nc()), "PP_LOCAL");
    let error = from_str(&text).unwrap_err();
    assert!(matches!(
        error,
        UpfError::MissingSection { ref element, ref section }
            if element == "H" && section == "PP_LOCAL"
    ));
}

#[test]
fn accepts_local_only_file_without_nonlocal_section() {
    let mut spec = single_channel_nc();
    spec.projectors.clear();
    spec.dij.clear();
    let text = remove_element(&nc_upf(spec), "PP_NONLOCAL");
    let species = from_str(&text).expect("local-only file");
    assert_eq!(species.kind, DatasetKind::NormConserving);
    assert!(species.projectors.is_empty());
    assert_eq!(species.d_ion.rows(), 0);
    assert_eq!(species.d_ion.cols(), 0);
}

#[test]
fn zeroes_d_ion_coupling_below_the_check_tolerance() {
    let (r, _, _) = linear_grid(9, 0.5, 4.5);
    let beta: Vec<f64> = r
        .iter()
        .map(|&radius| radius * (-radius * radius).exp())
        .collect();
    let mut spec = single_channel_nc();
    spec.header_attrs = base_nc_header("").replace("l_max=\"1\"", "l_max=\"2\"");
    spec.projectors = vec![(0, 6, beta.clone()), (1, 6, beta)];
    spec.dij = vec![0.5, 1e-13, 1e-13, 0.4];
    let species = from_str(&nc_upf(spec)).expect("small D coupling is zeroed");
    assert_eq!(species.d_ion.get(0, 1), 0.0);
    assert_eq!(species.d_ion.get(1, 0), 0.0);
}

#[test]
fn maps_common_functional_labels() {
    for (label, expected) in [
        ("LDA", XcLabel::LdaPz),
        ("LDA-PZ", XcLabel::LdaPz),
        ("SLA PW PBE PBE", XcLabel::Pbe),
        ("SLA PW PBX PBC", XcLabel::Pbe),
        ("SLA PZ NOGX NOGC", XcLabel::LdaPz),
    ] {
        let mut spec = single_channel_nc();
        spec.header_attrs =
            base_nc_header("").replace("functional=\"PBE\"", &format!("functional=\"{label}\""));
        let species = from_str(&nc_upf(spec)).unwrap_or_else(|error| panic!("{label}: {error}"));
        assert_eq!(species.xc, expected, "{label}");
    }
}

#[test]
fn start_orbital_keeps_its_j_label() {
    let (r, _, _) = linear_grid(9, 0.5, 4.5);
    let chi: Vec<f64> = r
        .iter()
        .map(|&radius| radius * (-radius * radius).exp())
        .collect();
    let text = nc_upf(single_channel_nc())
        .replace("number_of_wfc=\"0\"", "number_of_wfc=\"1\"")
        .replace(
            "<PP_RHOATOM>",
            &format!(
                "<PP_PSWFC><PP_CHI.1 index=\"1\" label=\"P\" l=\"1\" j=\"1.5\" occupation=\"0.0\">{}</PP_CHI.1></PP_PSWFC>\n  <PP_RHOATOM>",
                format_values(&chi)
            ),
        );
    let species = from_str(&text).expect("start orbital with j");
    assert_eq!(species.atomic.orbitals.len(), 1);
    assert_eq!(species.atomic.orbitals[0].l, 1);
    assert_eq!(species.atomic.orbitals[0].j, Some(1.5));
}

#[test]
fn io_and_grid_errors_keep_their_source() {
    let error = from_file_with_warnings("this-file-does-not-exist.UPF").unwrap_err();
    assert!(matches!(error, UpfError::Io { .. }));
    assert!(std::error::Error::source(&error).is_some());

    let text = map_section_numbers(&nc_upf(single_channel_nc()), "PP_R", |index, value| {
        if index == 1 { -value } else { value }
    });
    let error = from_str(&text).unwrap_err();
    assert!(matches!(error, UpfError::Grid { .. }));
    assert!(std::error::Error::source(&error).is_some());
}

#[test]
fn paw_pp_q_and_multipole_checks_fail_when_inconsistent() {
    let text = map_section_numbers(&paw_fixture(1.0), "PP_AEWFC.1", |_, value| 1.2 * value);
    let error = from_str(&text).unwrap_err();
    assert!(matches!(
        error,
        UpfError::CheckFailed {
            check: "PP_Q against partial-wave difference",
            ..
        }
    ));

    // Move charge inside the augmentation cutoff and compensate outside it so
    // the full Q^0 integral still matches PP_Q, while the cutoff multipole
    // integral no longer matches the partial-wave difference.
    let text = map_section_numbers(
        &paw_fixture(1.0),
        "PP_QIJL.1.1.0",
        |index, value| match index {
            1 => value + 0.1,
            20 => value - 0.4,
            _ => value,
        },
    );
    let error = from_str(&text).unwrap_err();
    assert!(matches!(
        error,
        UpfError::CheckFailed {
            check: "PP_QIJL multipole against partial-wave difference",
            ..
        }
    ));
}

#[test]
fn rejects_bad_local_potential_tail() {
    let text = map_section_numbers(&nc_upf(single_channel_nc()), "PP_LOCAL", |_, value| {
        value + 1e-2
    });
    let error = from_str(&text).unwrap_err();
    assert!(
        matches!(
            error,
            UpfError::CheckFailed {
                check: "local potential tail",
                value,
                tolerance,
                ..
            } if (value - 4.5e-2).abs() < 1e-9 && tolerance == 1e-3
        ),
        "{error:?}"
    );
}

#[test]
fn tail_check_uses_the_first_point_at_or_above_eight_bohr_and_the_three_bands() {
    let (r, rab, _) = linear_grid(21, 0.5, 10.5);
    let mut spec = single_channel_nc();
    spec.header_attrs = base_nc_header("").replace("mesh_size=\"9\"", "mesh_size=\"21\"");
    spec.grid = Some((r.clone(), rab));
    spec.projectors = vec![(
        0,
        6,
        r.iter()
            .map(|&radius| radius * (-radius * radius).exp())
            .collect(),
    )];
    let base = nc_upf(spec);
    let at_eight = r.iter().position(|&radius| radius >= 8.0).unwrap();
    let below_eight = r.iter().rposition(|&radius| radius < 8.0).unwrap();
    let last = r.len() - 1;
    assert_eq!(r[at_eight], 8.0);
    // Points before 8 bohr and after the first point >= 8 bohr are ignored,
    // even with a residual far above the error band.
    let text = map_section_numbers(&base, "PP_LOCAL", |index, value| {
        if index == below_eight || index == last {
            value + 1.0 / r[index]
        } else {
            value
        }
    });
    let (_, warnings) = from_str_with_warnings(&text).expect("first point >= 8 bohr");
    assert_no_local_tail_warning("ignored points", &warnings);

    let with_delta = |delta: f64| {
        map_section_numbers(&base, "PP_LOCAL", |index, value| {
            if index == at_eight {
                value + delta / r[index]
            } else {
                value
            }
        })
    };

    let accepted = 1e-6 * (1.0 - 1e-3);
    let (_, warnings) = from_str_with_warnings(&with_delta(accepted)).expect("accepted band");
    assert_no_local_tail_warning("just below 1e-6", &warnings);

    let warned_low = 1e-6 * (1.0 + 1e-3);
    let (_, warnings) =
        from_str_with_warnings(&with_delta(warned_low)).expect("warning band just above 1e-6");
    assert_local_tail_warning(
        "just above 1e-6",
        &warnings,
        "<memory>",
        warned_low,
        r[at_eight],
    );
    let warning = warnings
        .iter()
        .find(|warning| matches!(warning, UpfWarning::LocalPotentialTail { .. }))
        .unwrap();
    assert!(
        warning.to_string().contains(&format!("{warned_low:.3e}")),
        "warning does not include delta: {warning}"
    );
    assert!(
        warning.to_string().contains("<memory>"),
        "warning does not include the file: {warning}"
    );

    let warned_high = 1e-3 * (1.0 - 1e-3);
    let (_, warnings) =
        from_str_with_warnings(&with_delta(warned_high)).expect("warning band just below 1e-3");
    assert_local_tail_warning(
        "just below 1e-3",
        &warnings,
        "<memory>",
        warned_high,
        r[at_eight],
    );

    let rejected = 1e-3 * (1.0 + 1e-3);
    let error = from_str(&with_delta(rejected)).unwrap_err();
    assert!(
        matches!(
            error,
            UpfError::CheckFailed {
                check: "local potential tail",
                value,
                tolerance,
                ..
            } if (value - rejected).abs() <= rejected * 1e-6 && tolerance == 1e-3
        ),
        "{error:?}"
    );

    // A warning at the selected point is kept even when a later point would
    // be an error.
    let text = map_section_numbers(&base, "PP_LOCAL", |index, value| {
        if index == at_eight {
            value + 5e-4 / r[index]
        } else if index == last {
            value + 1.0 / r[index]
        } else {
            value
        }
    });
    let (_, warnings) = from_str_with_warnings(&text).expect("first >= 8 bohr wins");
    assert_local_tail_warning(
        "first >= 8 bohr wins",
        &warnings,
        "<memory>",
        5e-4,
        r[at_eight],
    );
}

#[test]
fn tail_check_uses_the_last_point_of_a_shorter_grid() {
    let base = nc_upf(single_channel_nc());
    let r = linear_grid(9, 0.5, 4.5).0;
    let last = r.len() - 1;
    // An earlier point with a residual above the error band is ignored.
    let text = map_section_numbers(&base, "PP_LOCAL", |index, value| {
        if index == 0 {
            value + 1.0 / r[index]
        } else {
            value
        }
    });
    let (_, warnings) = from_str_with_warnings(&text).expect("last point of a short grid");
    assert_no_local_tail_warning("earlier point ignored", &warnings);

    let warning_delta = 5e-4;
    let text = map_section_numbers(&base, "PP_LOCAL", |index, value| {
        if index == last {
            value + warning_delta / r[index]
        } else {
            value
        }
    });
    let (_, warnings) = from_str_with_warnings(&text).expect("short grid warning");
    assert_local_tail_warning(
        "short grid warning",
        &warnings,
        "<memory>",
        warning_delta,
        r[last],
    );

    let error_delta = 2e-3;
    let text = map_section_numbers(&base, "PP_LOCAL", |index, value| {
        if index == last {
            value + error_delta / r[index]
        } else {
            value
        }
    });
    let error = from_str(&text).unwrap_err();
    assert!(
        matches!(
            error,
            UpfError::CheckFailed {
                check: "local potential tail",
                value,
                tolerance,
                ..
            } if (value - error_delta).abs() <= error_delta * 1e-6 && tolerance == 1e-3
        ),
        "{error:?}"
    );
}
