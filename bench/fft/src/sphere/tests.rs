use super::*;

fn brute_force_disk_count(radius: f64) -> usize {
    let b = radius.floor() as i32;
    let r2 = radius * radius;
    let mut count = 0usize;
    for g2 in -b..=b {
        for g1 in -b..=b {
            let norm2 = (g1 as f64).mul_add(g1 as f64, (g2 as f64) * (g2 as f64));
            if norm2 <= r2 {
                count += 1;
            }
        }
    }
    count
}

#[test]
fn boundary_case_rejected_for_even_cubic_boxes() {
    for n in [8usize, 16, 48, 96, 192] {
        // Exact boundary R = N / 4 retains ±(N/4), whose difference is N/2 -> must be rejected.
        let boundary_r = (n as f64) * 0.25;
        let err = GSphere::new([n, n, n], boundary_r).unwrap_err();
        assert!(
            matches!(
                err,
                FftBenchError::AliasingBoundary {
                    axis: 0,
                    max_diff,
                    box_len
                } if box_len == n && max_diff == (n / 2) as i32
            ),
            "expected AliasingBoundary for N={n}, got {err:?}"
        );

        // Standard radius slightly below N / 4 stays strictly inside.
        let r = GSphere::standard_radius([n, n, n]);
        let sphere = GSphere::new([n, n, n], r).unwrap();
        for d in 0..3 {
            let diff = sphere.g_max()[d] - sphere.g_min()[d];
            assert!(
                (diff as usize) * 2 < n,
                "N={n} axis={d}: diff={diff} must satisfy 2*diff < {n}"
            );
        }
    }
}

#[test]
fn boundary_case_rejected_for_odd_non_cubic_and_shifted_spheres() {
    // Odd box: N = 15 -> max allowed difference is 7 (2*7 = 14 < 15).
    let err = GSphere::new([15, 15, 15], 4.0).unwrap_err();
    assert!(matches!(
        err,
        FftBenchError::AliasingBoundary {
            axis: 0,
            max_diff: 8,
            box_len: 15
        }
    ));
    let odd_ok = GSphere::new([15, 15, 15], GSphere::standard_radius([15, 15, 15])).unwrap();
    assert_eq!(odd_ok.g_max(), [3, 3, 3]);
    assert_eq!(odd_ok.g_min(), [-3, -3, -3]);

    // Non-cubic box [16, 12, 14]: R = 3.0 hits Nyquist on axis 1 (len 12) first.
    let err = GSphere::new([16, 12, 14], 3.0).unwrap_err();
    assert!(matches!(
        err,
        FftBenchError::AliasingBoundary {
            axis: 1,
            max_diff: 6,
            box_len: 12
        }
    ));

    // Asymmetric shifted explicit G list: g0 in {-2, 4} -> diff 6 = 12/2 -> rejected.
    let err = GSphere::from_g_vecs([12, 12, 12], 4.0, vec![[-2, 0, 0], [4, 0, 0]]).unwrap_err();
    assert!(matches!(
        err,
        FftBenchError::AliasingBoundary {
            axis: 0,
            max_diff: 6,
            box_len: 12
        }
    ));

    // Asymmetric shifted explicit G list: g0 in {-2, 3} -> diff 5 < 12/2 -> accepted.
    let ok = GSphere::from_g_vecs([12, 12, 12], 3.0, vec![[-2, 0, 0], [3, 0, 0]]).unwrap();
    assert_eq!(ok.n_g(), 2);
}

#[test]
fn invalid_sphere_inputs_return_typed_errors() {
    assert!(matches!(
        GSphere::new([1, 8, 8], 1.5),
        Err(FftBenchError::InvalidBoxDim { axis: 0, len: 1 })
    ));
    assert!(matches!(
        GSphere::new([8, 8, 8], 0.0),
        Err(FftBenchError::InvalidRadius { .. })
    ));
    assert!(matches!(
        GSphere::new([8, 8, 8], f64::NAN),
        Err(FftBenchError::InvalidRadius { .. })
    ));
    assert!(matches!(
        GSphere::new([8, 8, 8], f64::INFINITY),
        Err(FftBenchError::InvalidRadius { .. })
    ));
    assert!(matches!(
        GSphere::from_g_vecs([8, 8, 8], 1.0, vec![]),
        Err(FftBenchError::EmptySphere)
    ));
}

#[test]
fn exact_line_counts_match_integer_geometry_and_approach_asymptotic_limit() {
    let mut prev_frac_first = 0.0_f64;
    let mut prev_frac_two = 0.0_f64;
    let (_, lim_first) = LineCounts::asymptotic_cubic_limit(SkipMode::FirstAxis);
    let (_, lim_two) = LineCounts::asymptotic_cubic_limit(SkipMode::FirstTwoAxes);

    for n in [16usize, 48, 96, 192] {
        let r = GSphere::standard_radius([n, n, n]);
        let sphere = GSphere::new([n, n, n], r).unwrap();

        let expected_sticks = brute_force_disk_count(r);
        let expected_i2 = 2 * (r.floor() as usize) + 1;

        assert_eq!(sphere.sticks().len(), expected_sticks);
        assert_eq!(sphere.active_i2().len(), expected_i2);

        // Contiguous i2 ranges must cover active_i2 with no gaps or duplicates.
        let reconstructed_i2: Vec<usize> = sphere
            .active_i2_ranges()
            .iter()
            .flat_map(|r| r.clone())
            .collect();
        assert_eq!(reconstructed_i2, sphere.active_i2());
        assert!(sphere.active_i2_ranges().len() <= 2);

        let lc_none = sphere.line_counts(SkipMode::None);
        assert_eq!(lc_none.active_per_axis, [n * n, n * n, n * n]);
        assert!((lc_none.total_fraction() - 1.0).abs() < 1e-15);

        let lc_first = sphere.line_counts(SkipMode::FirstAxis);
        assert_eq!(lc_first.active_per_axis, [expected_sticks, n * n, n * n]);
        assert_eq!(
            lc_first.round_trip_total(),
            2 * lc_first.per_direction_total()
        );

        let lc_two = sphere.line_counts(SkipMode::FirstTwoAxes);
        assert_eq!(
            lc_two.active_per_axis,
            [expected_sticks, n * expected_i2, n * n]
        );
        assert_eq!(lc_two.round_trip_total(), 2 * lc_two.per_direction_total());

        // Because R = N/4 - 0.01 < N/4, exact integer fractions approach the
        // large-box limit from below as N grows (48 -> 96 -> 192).
        let f1 = lc_first.total_fraction();
        let f2 = lc_two.total_fraction();
        assert!(
            f1 < lim_first,
            "N={n}: {f1} should be below limit {lim_first}"
        );
        assert!(f2 < lim_two, "N={n}: {f2} should be below limit {lim_two}");
        assert!(
            f1 > prev_frac_first,
            "N={n}: FirstAxis fraction should grow toward limit"
        );
        assert!(
            f2 > prev_frac_two,
            "N={n}: FirstTwoAxes fraction should grow toward limit"
        );
        prev_frac_first = f1;
        prev_frac_two = f2;
    }

    // At 192^3, exact fractions are close to the large-box asymptotic limits
    // (~0.7321 and ~0.5654) from docs/performance.md.
    assert!(
        (prev_frac_first - lim_first).abs() < 0.01,
        "192^3 FirstAxis fraction {prev_frac_first} vs limit {lim_first}"
    );
    assert!(
        (prev_frac_two - lim_two).abs() < 0.01,
        "192^3 FirstTwoAxes fraction {prev_frac_two} vs limit {lim_two}"
    );
}
