mod common;

use std::sync::Arc;

use common::{cubic_cell, hermite_g_field, lcg, random_complex};
use tenferro_cpu::CpuEngine;
use tenferro_tensor::{Complex64, TypedTensor};
use tenro_planewave::{
    BandMap, BoxMap, DenseFft, DenseLayout, FftBox, GField, GMap, GSphere, KsId, PlanewaveError,
    ProcessGrid, RealField, Sphere, SphereBoxMap, WaveBlock, WavefunctionFft, g_to_real, real_to_g,
};

fn valid_index(
    g_max: usize,
    spinor: usize,
    band_max: usize,
    g: usize,
    s: usize,
    b: usize,
    slot: usize,
) -> usize {
    g + g_max * (s + spinor * (b + band_max * slot))
}

#[test]
fn wavefunction_round_trip_apply_local_and_density() {
    let cell = cubic_cell(4.0);
    let sphere = Arc::new(Sphere::new([0.0, 0.0, 0.0], 2.0, GSphere::Full, &cell).unwrap());
    let box_ = FftBox::new([8, 8, 8]).unwrap();
    let grid = ProcessGrid::serial();
    let slots = vec![KsId { k: 0, spin: 0 }];
    let g_map = Arc::new(GMap::partition(&[Arc::clone(&sphere)], &grid).unwrap());
    let band_map = BandMap::block_cyclic(&[3usize], &grid, 1, false).unwrap();
    let map = Arc::new(SphereBoxMap::coarse(Arc::clone(&sphere), box_).unwrap());
    let mut psi = WaveBlock::<f64>::zeros(
        slots.clone(),
        GSphere::Full,
        1,
        Arc::clone(&grid),
        Arc::clone(&g_map),
        band_map,
    )
    .unwrap();
    let n_g = sphere.len();
    let mut rng = 17u64;
    for b in 0..3 {
        for g in 0..n_g {
            let idx = valid_index(n_g, 1, 3, g, 0, b, 0);
            psi.data_mut()[idx] = random_complex(&mut rng);
        }
    }
    let mut fft = WavefunctionFft::new(
        box_,
        Arc::clone(&grid),
        slots.clone(),
        Arc::clone(&g_map),
        vec![(slots[0], Arc::clone(&map))],
        1,
    )
    .unwrap();
    let mut engine = CpuEngine::serial();

    let box_len = box_.len();
    let mut expanded = TypedTensor::from_vec_col_major(
        [8, 8, 8, 1, 3, 1],
        vec![Complex64::new(0.0, 0.0); box_len * 3],
    )
    .unwrap();
    fft.expand_block(&mut engine, &psi, &mut expanded).unwrap();
    let mut gathered = WaveBlock::<f64>::zeros(
        slots.clone(),
        GSphere::Full,
        1,
        Arc::clone(&grid),
        Arc::clone(&g_map),
        BandMap::block_cyclic(&[3usize], &grid, 1, false).unwrap(),
    )
    .unwrap();
    fft.gather_block(&mut engine, &expanded, &mut gathered)
        .unwrap();
    for b in 0..3 {
        for g in 0..n_g {
            let idx = valid_index(n_g, 1, 3, g, 0, b, 0);
            assert!(
                (gathered.data_slice()[idx] - psi.data_slice()[idx]).norm() < 1e-10,
                "round trip mismatch at band {b} row {g}"
            );
        }
    }

    let ones = TypedTensor::from_vec_col_major([8, 8, 8], vec![1.0f64; box_len]).unwrap();
    let mut out = WaveBlock::<f64>::zeros(
        slots.clone(),
        GSphere::Full,
        1,
        Arc::clone(&grid),
        Arc::clone(&g_map),
        BandMap::block_cyclic(&[3usize], &grid, 1, false).unwrap(),
    )
    .unwrap();
    fft.apply_local(&mut engine, &ones, &psi, &mut out).unwrap();
    for b in 0..3 {
        for g in 0..n_g {
            let idx = valid_index(n_g, 1, 3, g, 0, b, 0);
            assert!((out.data_slice()[idx] - psi.data_slice()[idx]).norm() < 1e-10);
        }
    }
    let scale = TypedTensor::from_vec_col_major([8, 8, 8], vec![1.5f64; box_len]).unwrap();
    fft.apply_local(&mut engine, &scale, &psi, &mut out)
        .unwrap();
    for b in 0..3 {
        for g in 0..n_g {
            let idx = valid_index(n_g, 1, 3, g, 0, b, 0);
            assert!((out.data_slice()[idx] - psi.data_slice()[idx] * 1.5).norm() < 1e-10);
        }
    }

    let weights = vec![vec![1.0f64, 2.0, -0.5]];
    let mut rho = TypedTensor::from_vec_col_major([8, 8, 8, 1], vec![0.0f64; box_len]).unwrap();
    fft.accumulate_density(&mut engine, &psi, &weights, &mut rho)
        .unwrap();
    let expanded_data = expanded.as_slice().unwrap();
    let rho_data = rho.as_slice().unwrap();
    for r in 0..box_len {
        let mut expected = 0.0f64;
        for b in 0..3 {
            let value = expanded_data[r + box_len * b];
            expected += weights[0][b] * value.norm_sqr();
        }
        assert!(
            (rho_data[r] - expected).abs() < 1e-9,
            "density mismatch at {r}: {} vs {expected}",
            rho_data[r]
        );
    }
}

#[test]
fn spinor_layout_padding_nan_and_density() {
    let cell = cubic_cell(4.0);
    let sphere = Arc::new(Sphere::new([0.0, 0.0, 0.0], 2.0, GSphere::Full, &cell).unwrap());
    let box_ = FftBox::new([8, 8, 8]).unwrap();
    let grid = ProcessGrid::serial();
    let slots = vec![KsId { k: 0, spin: 0 }];
    let g_map = Arc::new(GMap::partition(&[Arc::clone(&sphere)], &grid).unwrap());
    let band_map = BandMap::block_cyclic(&[2usize], &grid, 1, false).unwrap();
    let map = Arc::new(SphereBoxMap::coarse(Arc::clone(&sphere), box_).unwrap());
    let n_g = sphere.len();
    let g_max = n_g + 2;
    let band_max = 3;
    let nan = Complex64::new(f64::NAN, f64::NAN);
    let mut data = vec![nan; g_max * 2 * band_max];
    let mut rng = 23u64;
    for b in 0..2 {
        for s in 0..2 {
            for g in 0..n_g {
                let idx = valid_index(g_max, 2, band_max, g, s, b, 0);
                data[idx] = random_complex(&mut rng);
            }
        }
    }
    let padded_tensor =
        TypedTensor::from_vec_col_major([g_max, 2, band_max, 1], data.clone()).unwrap();
    let padded = WaveBlock::<f64>::from_data(
        padded_tensor,
        slots.clone(),
        GSphere::Full,
        2,
        Arc::clone(&grid),
        Arc::clone(&g_map),
        band_map.clone(),
    )
    .unwrap();
    assert_eq!(padded.spinor(), 2);
    assert_eq!(padded.dim()[0], n_g * 2);
    assert_eq!(padded.n_band()[0], 2);
    let mut minimal = WaveBlock::<f64>::zeros(
        slots.clone(),
        GSphere::Full,
        2,
        Arc::clone(&grid),
        Arc::clone(&g_map),
        band_map,
    )
    .unwrap();
    for b in 0..2 {
        for s in 0..2 {
            for g in 0..n_g {
                let src = valid_index(g_max, 2, band_max, g, s, b, 0);
                let dst = valid_index(n_g, 2, 2, g, s, b, 0);
                minimal.data_mut()[dst] = data[src];
            }
        }
    }
    let mut fft = WavefunctionFft::new(
        box_,
        Arc::clone(&grid),
        slots.clone(),
        Arc::clone(&g_map),
        vec![(slots[0], map)],
        1,
    )
    .unwrap();
    let mut engine = CpuEngine::serial();
    let ones = TypedTensor::from_vec_col_major([8, 8, 8], vec![1.0f64; box_.len()]).unwrap();
    let mut out_padded = WaveBlock::<f64>::from_data(
        TypedTensor::from_vec_col_major([g_max, 2, band_max, 1], vec![nan; g_max * 2 * band_max])
            .unwrap(),
        slots.clone(),
        GSphere::Full,
        2,
        Arc::clone(&grid),
        Arc::clone(&g_map),
        padded.band_owner().clone(),
    )
    .unwrap();
    let mut out_minimal = WaveBlock::<f64>::zeros(
        slots.clone(),
        GSphere::Full,
        2,
        Arc::clone(&grid),
        Arc::clone(&g_map),
        padded.band_owner().clone(),
    )
    .unwrap();
    fft.apply_local(&mut engine, &ones, &padded, &mut out_padded)
        .unwrap();
    fft.apply_local(&mut engine, &ones, &minimal, &mut out_minimal)
        .unwrap();
    for b in 0..2 {
        for s in 0..2 {
            for g in 0..n_g {
                let a = valid_index(g_max, 2, band_max, g, s, b, 0);
                let b_idx = valid_index(n_g, 2, 2, g, s, b, 0);
                assert_eq!(out_padded.data_slice()[a], out_minimal.data_slice()[b_idx]);
            }
        }
    }
    // Padding rows and the unused band column stay NaN.
    for s in 0..2 {
        for g in n_g..g_max {
            let idx = valid_index(g_max, 2, band_max, g, s, 0, 0);
            assert!(out_padded.data_slice()[idx].re.is_nan());
        }
    }
    for s in 0..2 {
        for g in 0..g_max {
            let idx = valid_index(g_max, 2, band_max, g, s, 2, 0);
            assert!(out_padded.data_slice()[idx].re.is_nan());
        }
    }

    // Spinor density: charge and magnetization components.
    let zero_sphere = Arc::new(Sphere::new([0.0, 0.0, 0.0], 0.0, GSphere::Full, &cell).unwrap());
    let small_box = FftBox::new([2, 2, 2]).unwrap();
    let g_map0 = Arc::new(GMap::partition(&[Arc::clone(&zero_sphere)], &grid).unwrap());
    let band_map0 = BandMap::block_cyclic(&[1usize], &grid, 1, false).unwrap();
    let map0 = Arc::new(SphereBoxMap::coarse(Arc::clone(&zero_sphere), small_box).unwrap());
    let mut spin_psi = WaveBlock::<f64>::zeros(
        slots.clone(),
        GSphere::Full,
        2,
        Arc::clone(&grid),
        Arc::clone(&g_map0),
        band_map0,
    )
    .unwrap();
    // a = 1, b = i at G = 0.
    let g0 = zero_sphere.g0_index().unwrap();
    spin_psi.data_mut()[valid_index(1, 2, 1, g0, 0, 0, 0)] = Complex64::new(1.0, 0.0);
    spin_psi.data_mut()[valid_index(1, 2, 1, g0, 1, 0, 0)] = Complex64::new(0.0, 1.0);
    let mut spin_fft = WavefunctionFft::new(
        small_box,
        Arc::clone(&grid),
        slots.clone(),
        Arc::clone(&g_map0),
        vec![(slots[0], map0)],
        1,
    )
    .unwrap();
    let mut rho = TypedTensor::from_vec_col_major([2, 2, 2, 4], vec![0.0f64; 32]).unwrap();
    spin_fft
        .accumulate_density(&mut engine, &spin_psi, &[vec![1.0]], &mut rho)
        .unwrap();
    let rho_data = rho.as_slice().unwrap();
    for r in 0..8 {
        assert!((rho_data[r] - 2.0).abs() < 1e-12, "charge");
        assert!(rho_data[r + 8].abs() < 1e-12, "mx");
        assert!((rho_data[r + 16] - 2.0).abs() < 1e-12, "my");
        assert!(rho_data[r + 24].abs() < 1e-12, "mz");
    }
}

#[test]
fn real_gamma_transform_and_pg_rejections() {
    let cell = cubic_cell(4.0);
    let gamma = Arc::new(Sphere::new([0.0, 0.0, 0.0], 2.0, GSphere::RealGamma, &cell).unwrap());
    let box_ = FftBox::new([8, 8, 8]).unwrap();
    let slots = vec![KsId { k: 0, spin: 0 }];
    let gamma_c = Arc::clone(&gamma);
    let slots_a = slots.clone();
    ProcessGrid::run_simulated(1, 1, move |grid| {
        let g_map = Arc::new(GMap::partition(&[Arc::clone(&gamma_c)], &grid)?);
        let band_map = BandMap::block_cyclic(&[2usize], &grid, 2, true)?;
        let map = Arc::new(SphereBoxMap::coarse(Arc::clone(&gamma_c), box_)?);
        let mut block = WaveBlock::<f64>::zeros(
            slots_a.clone(),
            GSphere::RealGamma,
            1,
            Arc::clone(&grid),
            Arc::clone(&g_map),
            band_map,
        )?;
        let mut out = WaveBlock::<f64>::zeros(
            slots_a.clone(),
            GSphere::RealGamma,
            1,
            Arc::clone(&grid),
            Arc::clone(&g_map),
            BandMap::block_cyclic(&[2usize], &grid, 2, true)?,
        )?;
        let mut fft = WavefunctionFft::new(
            box_,
            Arc::clone(&grid),
            slots_a.clone(),
            g_map,
            vec![(slots_a[0], map)],
            1,
        )?;
        let mut engine = CpuEngine::serial();
        let v = TypedTensor::from_vec_col_major([8, 8, 8], vec![1.0f64; box_.len()]).unwrap();
        let err = fft
            .apply_local(&mut engine, &v, &block, &mut out)
            .unwrap_err();
        assert!(matches!(err, PlanewaveError::Unsupported { .. }));
        let _ = &mut block;
        Ok(())
    })
    .unwrap();

    let full = Arc::new(Sphere::new([0.0, 0.0, 0.0], 2.0, GSphere::Full, &cell).unwrap());
    let full_c = Arc::clone(&full);
    let slots_b = slots.clone();
    ProcessGrid::run_simulated(2, 1, move |grid| {
        let g_map = Arc::new(GMap::partition(&[Arc::clone(&full_c)], &grid)?);
        let map = Arc::new(SphereBoxMap::coarse(Arc::clone(&full_c), box_)?);
        let err = match WavefunctionFft::<f64>::new(
            box_,
            Arc::clone(&grid),
            slots_b.clone(),
            g_map,
            vec![(slots_b[0], map)],
            1,
        ) {
            Ok(_) => panic!("P_G > 1 must be rejected"),
            Err(err) => err,
        };
        assert!(matches!(err, PlanewaveError::Unsupported { .. }));
        Ok(())
    })
    .unwrap();
}

#[test]
fn dense_fft_round_trip_and_conventions() {
    let cell = cubic_cell(4.0);
    let sphere = Arc::new(Sphere::density(2.0, &cell).unwrap());
    let box_ = FftBox::new([8, 8, 8]).unwrap();
    let mut fft = DenseFft::new(DenseLayout::serial(), Arc::clone(&sphere), box_).unwrap();
    let mut engine = CpuEngine::serial();
    let g_tensor = hermite_g_field(&sphere, 2, 99);
    let g = GField::new(Arc::clone(&sphere), g_tensor).unwrap();
    let mut r = RealField::zeros(box_, 2).unwrap();
    g_to_real(&mut fft, &mut engine, &g, &mut r).unwrap();
    let mut g2 = GField::zeros(Arc::clone(&sphere), 2).unwrap();
    real_to_g(&mut fft, &mut engine, &r, &mut g2).unwrap();
    for (a, b) in g.data_slice().iter().zip(g2.data_slice().iter()) {
        assert!((*a - *b).norm() < 1e-11);
    }

    // G = 0 coefficient 1 gives constant real field 1; the reverse carries 1/N.
    let g0 = sphere.g0_index().unwrap();
    let mut single = vec![Complex64::new(0.0, 0.0); sphere.len()];
    single[g0] = Complex64::new(1.0, 0.0);
    let g_one = GField::new(
        Arc::clone(&sphere),
        TypedTensor::from_vec_col_major([sphere.len(), 1], single).unwrap(),
    )
    .unwrap();
    let mut r_one = RealField::zeros(box_, 1).unwrap();
    g_to_real(&mut fft, &mut engine, &g_one, &mut r_one).unwrap();
    assert!(r_one.data_slice().iter().all(|&v| (v - 1.0).abs() < 1e-12));
    let r_const = RealField::new(
        box_,
        TypedTensor::from_vec_col_major([8, 8, 8, 1], vec![1.0f64; box_.len()]).unwrap(),
    )
    .unwrap();
    let mut g_back = GField::zeros(Arc::clone(&sphere), 1).unwrap();
    real_to_g(&mut fft, &mut engine, &r_const, &mut g_back).unwrap();
    assert!((g_back.data_slice()[g0] - Complex64::new(1.0, 0.0)).norm() < 1e-12);
    for (idx, value) in g_back.data_slice().iter().enumerate() {
        if idx != g0 {
            assert!(value.norm() < 1e-12);
        }
    }

    // Dense sphere that reaches Nyquist is rejected.
    let too_large = Arc::new(Sphere::density(5.0, &cell).unwrap());
    let err = match DenseFft::new(
        DenseLayout::serial(),
        too_large,
        FftBox::new([4, 4, 4]).unwrap(),
    ) {
        Ok(_) => panic!("too-small dense box must be rejected"),
        Err(err) => err,
    };
    assert!(matches!(err, PlanewaveError::BoxTooSmall { .. }));
}

#[test]
fn box_map_adjoint_unequal_boxes_and_nyquist() {
    let coarse = FftBox::new([8, 8, 8]).unwrap();
    let dense = FftBox::new([12, 12, 12]).unwrap();
    let grid = ProcessGrid::serial();
    let mut map = BoxMap::new(coarse, dense, DenseLayout::serial(), Arc::clone(&grid)).unwrap();
    let mut engine = CpuEngine::serial();
    let coarse_len = coarse.len();
    let dense_len = dense.len();

    for ncomp in [1usize, 2] {
        let mut rng = 31u64 + ncomp as u64;
        let coarse_data = (0..coarse_len * ncomp).map(|_| lcg(&mut rng)).collect();
        let dense_data = (0..dense_len * ncomp).map(|_| lcg(&mut rng)).collect();
        let coarse_field = RealField::new(
            coarse,
            TypedTensor::from_vec_col_major([8, 8, 8, ncomp], coarse_data).unwrap(),
        )
        .unwrap();
        let dense_field = RealField::new(
            dense,
            TypedTensor::from_vec_col_major([12, 12, 12, ncomp], dense_data).unwrap(),
        )
        .unwrap();
        let mut padded = RealField::zeros(dense, ncomp).unwrap();
        map.coarse_to_dense(&mut engine, &coarse_field, &mut padded)
            .unwrap();
        let mut dropped = RealField::zeros(coarse, ncomp).unwrap();
        map.dense_to_coarse(&mut engine, &dense_field, &mut dropped)
            .unwrap();
        let mut lhs = 0.0f64;
        let mut rhs = 0.0f64;
        for comp in 0..ncomp {
            for r in 0..dense_len {
                lhs += padded.data_slice()[r + dense_len * comp]
                    * dense_field.data_slice()[r + dense_len * comp];
            }
            for r in 0..coarse_len {
                rhs += coarse_field.data_slice()[r + coarse_len * comp]
                    * dropped.data_slice()[r + coarse_len * comp];
            }
        }
        lhs /= dense_len as f64;
        rhs /= coarse_len as f64;
        let scale = lhs.abs().max(rhs.abs()).max(1.0);
        assert!(
            (lhs - rhs).abs() < 1e-10 * scale,
            "adjoint mismatch for ncomp={ncomp}: {lhs} vs {rhs}"
        );
    }

    // A field with a coarse Nyquist-plane component maps to zero.
    let mut nyquist = vec![0.0f64; coarse_len];
    for i2 in 0..8 {
        for i1 in 0..8 {
            for i0 in 0..8 {
                let flat = i0 + 8 * (i1 + 8 * i2);
                nyquist[flat] = if i0 % 2 == 0 { 1.0 } else { -1.0 };
            }
        }
    }
    let nyquist_field = RealField::new(
        coarse,
        TypedTensor::from_vec_col_major([8, 8, 8, 1], nyquist).unwrap(),
    )
    .unwrap();
    let mut nyquist_dense = RealField::zeros(dense, 1).unwrap();
    map.coarse_to_dense(&mut engine, &nyquist_field, &mut nyquist_dense)
        .unwrap();
    assert!(nyquist_dense.data_slice().iter().all(|&v| v.abs() < 1e-11));

    // A smooth coarse field round-trips through the dense box.
    let mut smooth = vec![0.0f64; coarse_len];
    for i2 in 0..8 {
        for i1 in 0..8 {
            for i0 in 0..8 {
                let flat = i0 + 8 * (i1 + 8 * i2);
                smooth[flat] = (2.0 * std::f64::consts::PI * i0 as f64 / 8.0).cos()
                    + 0.5 * (2.0 * std::f64::consts::PI * 2.0 * i1 as f64 / 8.0).sin();
            }
        }
    }
    let smooth_field = RealField::new(
        coarse,
        TypedTensor::from_vec_col_major([8, 8, 8, 1], smooth.clone()).unwrap(),
    )
    .unwrap();
    let mut smooth_dense = RealField::zeros(dense, 1).unwrap();
    map.coarse_to_dense(&mut engine, &smooth_field, &mut smooth_dense)
        .unwrap();
    let mut smooth_back = RealField::zeros(coarse, 1).unwrap();
    map.dense_to_coarse(&mut engine, &smooth_dense, &mut smooth_back)
        .unwrap();
    for (a, b) in smooth.iter().zip(smooth_back.data_slice().iter()) {
        assert!((a - b).abs() < 1e-10);
    }

    // A dense mode outside the coarse box is dropped.
    let mut high = vec![0.0f64; dense_len];
    for i2 in 0..12 {
        for i1 in 0..12 {
            for i0 in 0..12 {
                let flat = i0 + 12 * (i1 + 12 * i2);
                high[flat] = (2.0 * std::f64::consts::PI * 4.0 * i0 as f64 / 12.0).cos();
            }
        }
    }
    let high_field = RealField::new(
        dense,
        TypedTensor::from_vec_col_major([12, 12, 12, 1], high).unwrap(),
    )
    .unwrap();
    let mut high_coarse = RealField::zeros(coarse, 1).unwrap();
    map.dense_to_coarse(&mut engine, &high_field, &mut high_coarse)
        .unwrap();
    assert!(high_coarse.data_slice().iter().all(|&v| v.abs() < 1e-10));

    // Dense box smaller than coarse box is rejected.
    let err = BoxMap::new(dense, coarse, DenseLayout::serial(), Arc::clone(&grid))
        .err()
        .unwrap();
    assert!(matches!(err, PlanewaveError::BoxTooSmall { .. }));
}
