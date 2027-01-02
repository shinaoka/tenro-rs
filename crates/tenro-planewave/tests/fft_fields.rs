mod common;

use std::sync::Arc;

use common::{cubic_cell, hermite_g_field, lcg, random_complex};
use tenferro_cpu::{CpuEngine, Pool};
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
    let id0 = slots[0];
    let g_map = Arc::new(GMap::partition(&[(id0, Arc::clone(&sphere))], &grid).unwrap());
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
    let mut engine = CpuEngine::serial();
    let mut fft = WavefunctionFft::new(
        &mut engine,
        box_,
        Arc::clone(&grid),
        slots.clone(),
        Arc::clone(&g_map),
        vec![(slots[0], Arc::clone(&map))],
        1,
    )
    .unwrap();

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
    let id0 = slots[0];
    let g_map = Arc::new(GMap::partition(&[(id0, Arc::clone(&sphere))], &grid).unwrap());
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
    let mut engine = CpuEngine::serial();
    let mut fft = WavefunctionFft::new(
        &mut engine,
        box_,
        Arc::clone(&grid),
        slots.clone(),
        Arc::clone(&g_map),
        vec![(slots[0], map)],
        1,
    )
    .unwrap();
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
    let g_map0 = Arc::new(GMap::partition(&[(id0, Arc::clone(&zero_sphere))], &grid).unwrap());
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
        &mut engine,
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
fn real_gamma_transform_round_trip_and_pg_rejection() {
    let cell = cubic_cell(4.0);
    let gamma = Arc::new(Sphere::new([0.0, 0.0, 0.0], 2.0, GSphere::RealGamma, &cell).unwrap());
    let box_ = FftBox::new([8, 8, 8]).unwrap();
    let slots = vec![KsId { k: 0, spin: 0 }];
    let gamma_c = Arc::clone(&gamma);
    let slots_a = slots.clone();
    ProcessGrid::run_simulated(1, 1, move |grid| {
        let id = slots_a[0];
        let g_map = Arc::new(GMap::partition(&[(id, Arc::clone(&gamma_c))], &grid)?);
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
        let mut engine = CpuEngine::serial();
        let mut fft = WavefunctionFft::new(
            &mut engine,
            box_,
            Arc::clone(&grid),
            slots_a.clone(),
            g_map,
            vec![(slots_a[0], map)],
            1,
        )?;
        let v = TypedTensor::from_vec_col_major([8, 8, 8], vec![1.0f64; box_.len()]).unwrap();
        // V = 1 returns the coefficients: two bands in one box, and the real
        // coefficient at G = 0.
        let mut seed = 77u64;
        for value in block.data_mut() {
            *value = random_complex(&mut seed);
        }
        let g0 = gamma_c.g0_index().unwrap();
        for band in 0..2 {
            block.data_mut()[g0 + gamma_c.len() * band].im = 0.0;
        }
        fft.apply_local(&mut engine, &v, &block, &mut out)?;
        for (actual, expected) in out.data_slice().iter().zip(block.data_slice()) {
            assert!((actual - expected).norm() < 1.0e-13);
        }
        // Each expanded orbital is real in space, and gathers back.
        let mut boxes = TypedTensor::from_vec_col_major(
            [8, 8, 8, 1, 2, 1],
            vec![Complex64::new(0.0, 0.0); 2 * box_.len()],
        )
        .unwrap();
        fft.expand_block(&mut engine, &block, &mut boxes)?;
        assert!(
            boxes
                .as_slice()
                .unwrap()
                .iter()
                .all(|value| value.im.abs() < 1.0e-12)
        );
        fft.gather_block(&mut engine, &boxes, &mut out)?;
        for (actual, expected) in out.data_slice().iter().zip(block.data_slice()) {
            assert!((actual - expected).norm() < 1.0e-13);
        }
        Ok(())
    })
    .unwrap();

    let full = Arc::new(Sphere::new([0.0, 0.0, 0.0], 2.0, GSphere::Full, &cell).unwrap());
    let full_c = Arc::clone(&full);
    let slots_b = slots.clone();
    ProcessGrid::run_simulated(2, 1, move |grid| {
        let id = slots_b[0];
        let g_map = Arc::new(GMap::partition(&[(id, Arc::clone(&full_c))], &grid)?);
        let map = Arc::new(SphereBoxMap::coarse(Arc::clone(&full_c), box_)?);
        let mut engine = CpuEngine::serial();
        let err = match WavefunctionFft::<f64>::new(
            &mut engine,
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

fn mode_potential(box_: FftBox, c0: f64, modes: &[([i32; 3], Complex64)]) -> TypedTensor<f64> {
    let [n0, n1, n2] = box_.dims();
    let mut data = vec![0.0f64; box_.len()];
    for i2 in 0..n2 {
        for i1 in 0..n1 {
            for i0 in 0..n0 {
                let mut value = c0;
                for (q, amp) in modes {
                    let phase = 2.0
                        * std::f64::consts::PI
                        * (f64::from(q[0]) * i0 as f64 / n0 as f64
                            + f64::from(q[1]) * i1 as f64 / n1 as f64
                            + f64::from(q[2]) * i2 as f64 / n2 as f64);
                    let (sin, cos) = phase.sin_cos();
                    value += 2.0 * (amp.re * cos - amp.im * sin);
                }
                data[i0 + n0 * (i1 + n1 * i2)] = value;
            }
        }
    }
    TypedTensor::from_vec_col_major([n0, n1, n2], data).unwrap()
}

fn mode_coeff(c0: f64, modes: &[([i32; 3], Complex64)], q: [i32; 3]) -> Complex64 {
    if q == [0, 0, 0] {
        return Complex64::new(c0, 0.0);
    }
    for (mq, amp) in modes {
        if *mq == q {
            return *amp;
        }
        if [-mq[0], -mq[1], -mq[2]] == q {
            return amp.conj();
        }
    }
    Complex64::new(0.0, 0.0)
}

fn bitwise_eq(a: &[Complex64], b: &[Complex64]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b.iter())
            .all(|(x, y)| x.re.to_bits() == y.re.to_bits() && x.im.to_bits() == y.im.to_bits())
}

#[test]
fn apply_local_matches_direct_dense_matrix_scalar_collinear_spinor() {
    let cell = cubic_cell(4.0);
    let k = [0.1, 0.2, -0.15];
    let sphere = Arc::new(Sphere::new(k, 2.0, GSphere::Full, &cell).unwrap());
    let box_ = FftBox::new([12, 10, 14]).unwrap();
    let grid = ProcessGrid::serial();
    let _coarse = SphereBoxMap::coarse(Arc::clone(&sphere), box_).unwrap();
    let n_g = sphere.len();
    let modes_a = vec![
        ([1, 0, 0], Complex64::new(0.4, -0.3)),
        ([0, 1, 0], Complex64::new(-0.2, 0.5)),
        ([0, 0, 1], Complex64::new(0.7, 0.1)),
        ([1, -1, 0], Complex64::new(0.3, 0.6)),
        ([0, 1, -1], Complex64::new(-0.5, 0.2)),
        ([-1, 0, 1], Complex64::new(0.15, -0.25)),
    ];
    let modes_b = vec![
        ([1, 1, 0], Complex64::new(0.25, 0.35)),
        ([0, -1, 1], Complex64::new(-0.45, 0.15)),
        ([1, 0, -1], Complex64::new(0.5, -0.2)),
    ];
    let modes_c = vec![
        ([1, 0, 1], Complex64::new(-0.3, 0.2)),
        ([0, 1, 1], Complex64::new(0.35, -0.45)),
    ];
    let modes_d = vec![
        ([2, 0, 0], Complex64::new(0.2, 0.1)),
        ([0, 2, 0], Complex64::new(-0.15, 0.25)),
    ];

    // Scalar potential (rank-3 tensor).
    {
        let slots = vec![KsId { k: 0, spin: 0 }];
        let id0 = slots[0];
        let g_map = Arc::new(GMap::partition(&[(id0, Arc::clone(&sphere))], &grid).unwrap());
        let band_map = BandMap::block_cyclic(&[2usize], &grid, 1, false).unwrap();
        let map = Arc::new(SphereBoxMap::coarse(Arc::clone(&sphere), box_).unwrap());
        let mut psi = WaveBlock::<f64>::zeros(
            slots.clone(),
            GSphere::Full,
            1,
            Arc::clone(&grid),
            Arc::clone(&g_map),
            band_map.clone(),
        )
        .unwrap();
        let mut rng = 101u64;
        for b in 0..2 {
            for g in 0..n_g {
                psi.data_mut()[valid_index(n_g, 1, 2, g, 0, b, 0)] = random_complex(&mut rng);
            }
        }
        let mut out = WaveBlock::<f64>::zeros(
            slots.clone(),
            GSphere::Full,
            1,
            Arc::clone(&grid),
            Arc::clone(&g_map),
            band_map,
        )
        .unwrap();
        let mut engine = CpuEngine::serial();
        let mut fft = WavefunctionFft::new(
            &mut engine,
            box_,
            Arc::clone(&grid),
            slots.clone(),
            Arc::clone(&g_map),
            vec![(id0, map)],
            2,
        )
        .unwrap();
        let v = mode_potential(box_, 0.6, &modes_a);
        fft.apply_local(&mut engine, &v, &psi, &mut out).unwrap();
        let psi_data = psi.data_slice().to_vec();
        for b in 0..2 {
            for g_idx in 0..n_g {
                let g = sphere.g_vecs()[g_idx];
                let mut expected = Complex64::new(0.0, 0.0);
                for (gp_idx, &gp) in sphere.g_vecs().iter().enumerate() {
                    let q = [g[0] - gp[0], g[1] - gp[1], g[2] - gp[2]];
                    let vq = mode_coeff(0.6, &modes_a, q);
                    let c = psi_data[valid_index(n_g, 1, 2, gp_idx, 0, b, 0)];
                    expected += vq * c;
                }
                let got = out.data_slice()[valid_index(n_g, 1, 2, g_idx, 0, b, 0)];
                assert!((got - expected).norm() < 1e-10, "scalar mismatch");
            }
        }
    }

    // Collinear spin potential with two components and two spin slots.
    {
        let slots = vec![KsId { k: 0, spin: 0 }, KsId { k: 0, spin: 1 }];
        let g_map = Arc::new(
            GMap::partition(
                &[
                    (slots[0], Arc::clone(&sphere)),
                    (slots[1], Arc::clone(&sphere)),
                ],
                &grid,
            )
            .unwrap(),
        );
        let band_map = BandMap::block_cyclic(&[2usize, 2usize], &grid, 1, false).unwrap();
        let map = Arc::new(SphereBoxMap::coarse(Arc::clone(&sphere), box_).unwrap());
        let mut psi = WaveBlock::<f64>::zeros(
            slots.clone(),
            GSphere::Full,
            1,
            Arc::clone(&grid),
            Arc::clone(&g_map),
            band_map.clone(),
        )
        .unwrap();
        let mut rng = 202u64;
        for s in 0..2 {
            for b in 0..2 {
                for g in 0..n_g {
                    psi.data_mut()[valid_index(n_g, 1, 2, g, 0, b, s)] = random_complex(&mut rng);
                }
            }
        }
        let mut out = WaveBlock::<f64>::zeros(
            slots.clone(),
            GSphere::Full,
            1,
            Arc::clone(&grid),
            Arc::clone(&g_map),
            band_map,
        )
        .unwrap();
        let mut engine = CpuEngine::serial();
        let mut fft = WavefunctionFft::new(
            &mut engine,
            box_,
            Arc::clone(&grid),
            slots.clone(),
            Arc::clone(&g_map),
            vec![(slots[0], Arc::clone(&map)), (slots[1], Arc::clone(&map))],
            2,
        )
        .unwrap();
        let v_up = mode_potential(box_, 0.8, &modes_a);
        let v_dn = mode_potential(box_, -0.4, &modes_b);
        let box_len = box_.len();
        let up_data = v_up.as_slice().unwrap();
        let dn_data = v_dn.as_slice().unwrap();
        let mut v_data = vec![0.0f64; box_len * 2];
        v_data[..box_len].copy_from_slice(up_data);
        v_data[box_len..].copy_from_slice(dn_data);
        let [n0, n1, n2] = box_.dims();
        let v = TypedTensor::from_vec_col_major([n0, n1, n2, 2], v_data).unwrap();
        fft.apply_local(&mut engine, &v, &psi, &mut out).unwrap();
        let psi_data = psi.data_slice().to_vec();
        for s in 0..2 {
            let modes = if s == 0 { &modes_a } else { &modes_b };
            let c0 = if s == 0 { 0.8 } else { -0.4 };
            for b in 0..2 {
                for g_idx in 0..n_g {
                    let g = sphere.g_vecs()[g_idx];
                    let mut expected = Complex64::new(0.0, 0.0);
                    for (gp_idx, &gp) in sphere.g_vecs().iter().enumerate() {
                        let q = [g[0] - gp[0], g[1] - gp[1], g[2] - gp[2]];
                        let vq = mode_coeff(c0, modes, q);
                        let c = psi_data[valid_index(n_g, 1, 2, gp_idx, 0, b, s)];
                        expected += vq * c;
                    }
                    let got = out.data_slice()[valid_index(n_g, 1, 2, g_idx, 0, b, s)];
                    assert!((got - expected).norm() < 1e-10, "collinear mismatch");
                }
            }
        }
    }

    // Four-component spinor potential on one spinor slot.
    {
        let slots = vec![KsId { k: 0, spin: 0 }];
        let id0 = slots[0];
        let g_map = Arc::new(GMap::partition(&[(id0, Arc::clone(&sphere))], &grid).unwrap());
        let band_map = BandMap::block_cyclic(&[2usize], &grid, 1, false).unwrap();
        let map = Arc::new(SphereBoxMap::coarse(Arc::clone(&sphere), box_).unwrap());
        let mut psi = WaveBlock::<f64>::zeros(
            slots.clone(),
            GSphere::Full,
            2,
            Arc::clone(&grid),
            Arc::clone(&g_map),
            band_map.clone(),
        )
        .unwrap();
        let mut rng = 303u64;
        for b in 0..2 {
            for s in 0..2 {
                for g in 0..n_g {
                    psi.data_mut()[valid_index(n_g, 2, 2, g, s, b, 0)] = random_complex(&mut rng);
                }
            }
        }
        let mut out = WaveBlock::<f64>::zeros(
            slots.clone(),
            GSphere::Full,
            2,
            Arc::clone(&grid),
            Arc::clone(&g_map),
            band_map,
        )
        .unwrap();
        let mut engine = CpuEngine::serial();
        let mut fft = WavefunctionFft::new(
            &mut engine,
            box_,
            Arc::clone(&grid),
            slots.clone(),
            Arc::clone(&g_map),
            vec![(id0, map)],
            2,
        )
        .unwrap();
        let components = [
            mode_potential(box_, 0.3, &modes_a),
            mode_potential(box_, -0.2, &modes_b),
            mode_potential(box_, 0.1, &modes_c),
            mode_potential(box_, 0.5, &modes_d),
        ];
        let box_len = box_.len();
        let [n0, n1, n2] = box_.dims();
        let mut v_data = vec![0.0f64; box_len * 4];
        for (comp, tensor) in components.iter().enumerate() {
            let slice = tensor.as_slice().unwrap();
            for r in 0..box_len {
                v_data[r + box_len * comp] = slice[r];
            }
        }
        let v = TypedTensor::from_vec_col_major([n0, n1, n2, 4], v_data).unwrap();
        fft.apply_local(&mut engine, &v, &psi, &mut out).unwrap();
        let psi_data = psi.data_slice().to_vec();
        let i_unit = Complex64::new(0.0, 1.0);
        for b in 0..2 {
            for g_idx in 0..n_g {
                let g = sphere.g_vecs()[g_idx];
                let mut exp0 = Complex64::new(0.0, 0.0);
                let mut exp1 = Complex64::new(0.0, 0.0);
                for (gp_idx, &gp) in sphere.g_vecs().iter().enumerate() {
                    let q = [g[0] - gp[0], g[1] - gp[1], g[2] - gp[2]];
                    let v0 = mode_coeff(0.3, &modes_a, q);
                    let vx = mode_coeff(-0.2, &modes_b, q);
                    let vy = mode_coeff(0.1, &modes_c, q);
                    let vz = mode_coeff(0.5, &modes_d, q);
                    let a = psi_data[valid_index(n_g, 2, 2, gp_idx, 0, b, 0)];
                    let c = psi_data[valid_index(n_g, 2, 2, gp_idx, 1, b, 0)];
                    exp0 += (v0 + vz) * a + (vx - i_unit * vy) * c;
                    exp1 += (vx + i_unit * vy) * a + (v0 - vz) * c;
                }
                let got0 = out.data_slice()[valid_index(n_g, 2, 2, g_idx, 0, b, 0)];
                let got1 = out.data_slice()[valid_index(n_g, 2, 2, g_idx, 1, b, 0)];
                assert!((got0 - exp0).norm() < 1e-10, "spinor up mismatch");
                assert!((got1 - exp1).norm() < 1e-10, "spinor down mismatch");
            }
        }
    }
}

#[test]
fn book_nyquist_case_matches_dense_veff_matrix() {
    let cell = cubic_cell(4.0);
    let sphere = Arc::new(Sphere::new([0.0, 0.0, 0.0], 5.0, GSphere::Full, &cell).unwrap());
    assert!(sphere.g_vecs().contains(&[-2, 0, 0]));
    assert!(sphere.g_vecs().contains(&[2, 0, 0]));
    let small = FftBox::new([8, 8, 8]).unwrap();
    let err = SphereBoxMap::coarse(Arc::clone(&sphere), small).unwrap_err();
    assert!(matches!(err, PlanewaveError::BoxTooSmall { .. }));

    let box_ = FftBox::new([10, 10, 10]).unwrap();
    let grid = ProcessGrid::serial();
    let slots = vec![KsId { k: 0, spin: 0 }];
    let id0 = slots[0];
    let g_map = Arc::new(GMap::partition(&[(id0, Arc::clone(&sphere))], &grid).unwrap());
    let band_map = BandMap::block_cyclic(&[1usize], &grid, 1, false).unwrap();
    let map = Arc::new(SphereBoxMap::coarse(Arc::clone(&sphere), box_).unwrap());
    let n_g = sphere.len();
    let mut psi = WaveBlock::<f64>::zeros(
        slots.clone(),
        GSphere::Full,
        1,
        Arc::clone(&grid),
        Arc::clone(&g_map),
        band_map.clone(),
    )
    .unwrap();
    let mut rng = 404u64;
    for g in 0..n_g {
        psi.data_mut()[valid_index(n_g, 1, 1, g, 0, 0, 0)] = random_complex(&mut rng);
    }
    let mut out = WaveBlock::<f64>::zeros(
        slots.clone(),
        GSphere::Full,
        1,
        Arc::clone(&grid),
        Arc::clone(&g_map),
        band_map,
    )
    .unwrap();
    let mut engine = CpuEngine::serial();
    let mut fft = WavefunctionFft::new(
        &mut engine,
        box_,
        Arc::clone(&grid),
        slots.clone(),
        Arc::clone(&g_map),
        vec![(id0, map)],
        1,
    )
    .unwrap();
    // Q = (4, 0, 0) is the Nyquist plane of the rejected 8^3 box and an
    // interior dense component of the 10^3 box.
    let modes = vec![([4, 0, 0], Complex64::new(1.3, 0.7))];
    let v = mode_potential(box_, 0.2, &modes);
    fft.apply_local(&mut engine, &v, &psi, &mut out).unwrap();
    let psi_data = psi.data_slice().to_vec();
    for g_idx in 0..n_g {
        let g = sphere.g_vecs()[g_idx];
        let mut expected = Complex64::new(0.0, 0.0);
        for (gp_idx, &gp) in sphere.g_vecs().iter().enumerate() {
            let q = [g[0] - gp[0], g[1] - gp[1], g[2] - gp[2]];
            let vq = mode_coeff(0.2, &modes, q);
            expected += vq * psi_data[valid_index(n_g, 1, 1, gp_idx, 0, 0, 0)];
        }
        let got = out.data_slice()[valid_index(n_g, 1, 1, g_idx, 0, 0, 0)];
        assert!(
            (got - expected).norm() < 1e-10,
            "Nyquist dense matrix mismatch"
        );
    }
}

#[test]
fn multithread_batch_repeatability_engine_width_and_subset_block() {
    let cell = cubic_cell(4.0);
    let sphere0 = Arc::new(Sphere::new([0.1, -0.2, 0.05], 1.5, GSphere::Full, &cell).unwrap());
    let sphere1 = Arc::new(Sphere::new([-0.25, 0.1, 0.15], 2.0, GSphere::Full, &cell).unwrap());
    assert_ne!(sphere0.len(), sphere1.len());
    let box_ = FftBox::new([10, 8, 12]).unwrap();
    let grid = ProcessGrid::serial();
    let slots = vec![KsId { k: 0, spin: 0 }, KsId { k: 1, spin: 0 }];
    let g_map = Arc::new(
        GMap::partition(
            &[
                (slots[0], Arc::clone(&sphere0)),
                (slots[1], Arc::clone(&sphere1)),
            ],
            &grid,
        )
        .unwrap(),
    );
    let map0 = Arc::new(SphereBoxMap::coarse(Arc::clone(&sphere0), box_).unwrap());
    let map1 = Arc::new(SphereBoxMap::coarse(Arc::clone(&sphere1), box_).unwrap());
    let band_map = BandMap::block_cyclic(&[3usize, 3usize], &grid, 1, false).unwrap();
    let n_g = [sphere0.len(), sphere1.len()];
    let g_max = n_g[0].max(n_g[1]);
    let mut psi = WaveBlock::<f64>::zeros(
        slots.clone(),
        GSphere::Full,
        1,
        Arc::clone(&grid),
        Arc::clone(&g_map),
        band_map.clone(),
    )
    .unwrap();
    let mut rng = 505u64;
    for (s, &n_s) in n_g.iter().enumerate() {
        for b in 0..3 {
            for g in 0..n_s {
                psi.data_mut()[valid_index(g_max, 1, 3, g, 0, b, s)] = random_complex(&mut rng);
            }
        }
    }
    let modes = vec![
        ([1, 0, 0], Complex64::new(0.5, 0.2)),
        ([0, 1, 0], Complex64::new(-0.3, 0.4)),
    ];
    let v = mode_potential(box_, 0.9, &modes);
    let mut out = WaveBlock::<f64>::zeros(
        slots.clone(),
        GSphere::Full,
        1,
        Arc::clone(&grid),
        Arc::clone(&g_map),
        band_map.clone(),
    )
    .unwrap();
    let weights = vec![vec![1.0f64, 2.0, -0.5], vec![0.25, -0.75, 1.5]];
    let box_len = box_.len();
    let mut rho = TypedTensor::from_vec_col_major([10, 8, 12, 1], vec![0.0f64; box_len]).unwrap();

    let pool = Pool::builder().threads(3).build().unwrap();
    let mut engine = CpuEngine::try_new(pool).unwrap();
    assert_eq!(engine.num_threads(), 3);
    let mut fft = WavefunctionFft::new(
        &mut engine,
        box_,
        Arc::clone(&grid),
        slots.clone(),
        Arc::clone(&g_map),
        vec![(slots[1], Arc::clone(&map1)), (slots[0], Arc::clone(&map0))],
        2,
    )
    .unwrap();
    fft.apply_local(&mut engine, &v, &psi, &mut out).unwrap();
    let first = out.data_slice().to_vec();
    fft.apply_local(&mut engine, &v, &psi, &mut out).unwrap();
    let second = out.data_slice().to_vec();
    assert!(
        bitwise_eq(&first, &second),
        "apply_local must be bitwise repeatable"
    );

    let psi_data = psi.data_slice().to_vec();
    for (s, sphere) in [&*sphere0, &*sphere1].into_iter().enumerate() {
        for b in 0..3 {
            for g_idx in 0..sphere.len() {
                let g = sphere.g_vecs()[g_idx];
                let mut expected = Complex64::new(0.0, 0.0);
                for (gp_idx, &gp) in sphere.g_vecs().iter().enumerate() {
                    let q = [g[0] - gp[0], g[1] - gp[1], g[2] - gp[2]];
                    let vq = mode_coeff(0.9, &modes, q);
                    let c = psi_data[valid_index(g_max, 1, 3, gp_idx, 0, b, s)];
                    expected += vq * c;
                }
                let got = first[valid_index(g_max, 1, 3, g_idx, 0, b, s)];
                assert!(
                    (got - expected).norm() < 1e-10,
                    "slot {s} band {b} G index {g_idx} mismatch"
                );
            }
        }
    }

    fft.accumulate_density(&mut engine, &psi, &weights, &mut rho)
        .unwrap();
    let rho_first = rho.as_slice().unwrap().to_vec();
    let mut rho2 = TypedTensor::from_vec_col_major([10, 8, 12, 1], vec![0.0f64; box_len]).unwrap();
    fft.accumulate_density(&mut engine, &psi, &weights, &mut rho2)
        .unwrap();
    assert_eq!(rho_first, rho2.as_slice().unwrap());
    let [n0, n1, n2] = box_.dims();
    for i2 in 0..n2 {
        for i1 in 0..n1 {
            for i0 in 0..n0 {
                let mut expected = 0.0f64;
                for (s, sphere) in [&*sphere0, &*sphere1].into_iter().enumerate() {
                    for b in 0..3 {
                        let mut value = Complex64::new(0.0, 0.0);
                        for (g_idx, &g) in sphere.g_vecs().iter().enumerate() {
                            let phase = 2.0
                                * std::f64::consts::PI
                                * (f64::from(g[0]) * i0 as f64 / n0 as f64
                                    + f64::from(g[1]) * i1 as f64 / n1 as f64
                                    + f64::from(g[2]) * i2 as f64 / n2 as f64);
                            let (sin, cos) = phase.sin_cos();
                            let c = psi_data[valid_index(g_max, 1, 3, g_idx, 0, b, s)];
                            value += c * Complex64::new(cos, sin);
                        }
                        expected += weights[s][b] * value.norm_sqr();
                    }
                }
                let r = i0 + n0 * (i1 + n1 * i2);
                assert!(
                    (rho_first[r] - expected).abs() < 1e-9,
                    "density mismatch at {r}: {} vs {expected}",
                    rho_first[r]
                );
            }
        }
    }

    // Serial reference agrees within tolerance.
    let mut serial_engine = CpuEngine::serial();
    let mut serial_fft = WavefunctionFft::new(
        &mut serial_engine,
        box_,
        Arc::clone(&grid),
        slots.clone(),
        Arc::clone(&g_map),
        vec![(slots[1], Arc::clone(&map1)), (slots[0], Arc::clone(&map0))],
        2,
    )
    .unwrap();
    let mut serial_out = WaveBlock::<f64>::zeros(
        slots.clone(),
        GSphere::Full,
        1,
        Arc::clone(&grid),
        Arc::clone(&g_map),
        band_map.clone(),
    )
    .unwrap();
    serial_fft
        .apply_local(&mut serial_engine, &v, &psi, &mut serial_out)
        .unwrap();
    for (a, b) in serial_out.data_slice().iter().zip(first.iter()) {
        assert!((*a - *b).norm() < 1e-11);
    }
    let mut serial_rho =
        TypedTensor::from_vec_col_major([10, 8, 12, 1], vec![0.0f64; box_len]).unwrap();
    serial_fft
        .accumulate_density(&mut serial_engine, &psi, &weights, &mut serial_rho)
        .unwrap();
    for (a, b) in rho_first.iter().zip(serial_rho.as_slice().unwrap().iter()) {
        assert!((a - b).abs() < 1e-11);
    }

    // F1: a different engine width later is a typed error.
    let mut other_engine = CpuEngine::serial();
    let err = fft
        .apply_local(&mut other_engine, &v, &psi, &mut out)
        .unwrap_err();
    assert!(matches!(
        err,
        PlanewaveError::EngineWidthMismatch {
            expected: 3,
            actual: 1
        }
    ));
    let err = fft
        .accumulate_density(&mut other_engine, &psi, &weights, &mut rho)
        .unwrap_err();
    assert!(matches!(err, PlanewaveError::EngineWidthMismatch { .. }));

    // S3: the plan covers both slots, but a block with one slot is accepted.
    let one_slot = vec![slots[1]];
    let one_band_map = BandMap::block_cyclic(&[2usize], &grid, 1, false).unwrap();
    let mut one = WaveBlock::<f64>::zeros(
        one_slot.clone(),
        GSphere::Full,
        1,
        Arc::clone(&grid),
        Arc::clone(&g_map),
        one_band_map.clone(),
    )
    .unwrap();
    let mut rng = 606u64;
    for b in 0..2 {
        for g in 0..n_g[1] {
            one.data_mut()[valid_index(g_max, 1, 2, g, 0, b, 0)] = random_complex(&mut rng);
        }
    }
    let mut one_out = WaveBlock::<f64>::zeros(
        one_slot.clone(),
        GSphere::Full,
        1,
        Arc::clone(&grid),
        Arc::clone(&g_map),
        one_band_map,
    )
    .unwrap();
    let v_const = TypedTensor::from_vec_col_major([n0, n1, n2], vec![0.9f64; box_.len()]).unwrap();
    fft.apply_local(&mut engine, &v_const, &one, &mut one_out)
        .unwrap();
    for b in 0..2 {
        for g in 0..n_g[1] {
            let idx = valid_index(g_max, 1, 2, g, 0, b, 0);
            assert!((one_out.data_slice()[idx] - one.data_slice()[idx] * 0.9).norm() < 1e-10);
        }
    }

    // Four-component V with spinor == 1 and two-component V with spinor == 2
    // are typed errors, not silent use of the first components.
    let mut scalar_block = WaveBlock::<f64>::zeros(
        vec![KsId { k: 0, spin: 0 }],
        GSphere::Full,
        1,
        Arc::clone(&grid),
        Arc::clone(&g_map),
        BandMap::block_cyclic(&[1usize], &grid, 1, false).unwrap(),
    )
    .unwrap();
    let mut scalar_out = WaveBlock::<f64>::zeros(
        vec![KsId { k: 0, spin: 0 }],
        GSphere::Full,
        1,
        Arc::clone(&grid),
        Arc::clone(&g_map),
        BandMap::block_cyclic(&[1usize], &grid, 1, false).unwrap(),
    )
    .unwrap();
    let v4 = TypedTensor::from_vec_col_major([n0, n1, n2, 4], vec![0.0f64; box_len * 4]).unwrap();
    let err = serial_fft
        .apply_local(&mut serial_engine, &v4, &scalar_block, &mut scalar_out)
        .unwrap_err();
    assert!(matches!(err, PlanewaveError::InvalidComponentCount { .. }));
    let v2 = TypedTensor::from_vec_col_major([n0, n1, n2, 2], vec![0.0f64; box_len * 2]).unwrap();
    let spinor_block = WaveBlock::<f64>::zeros(
        vec![KsId { k: 0, spin: 0 }],
        GSphere::Full,
        2,
        Arc::clone(&grid),
        Arc::clone(&g_map),
        BandMap::block_cyclic(&[1usize], &grid, 1, false).unwrap(),
    )
    .unwrap();
    let mut spinor_out = WaveBlock::<f64>::zeros(
        vec![KsId { k: 0, spin: 0 }],
        GSphere::Full,
        2,
        Arc::clone(&grid),
        Arc::clone(&g_map),
        BandMap::block_cyclic(&[1usize], &grid, 1, false).unwrap(),
    )
    .unwrap();
    let err = serial_fft
        .apply_local(&mut serial_engine, &v2, &spinor_block, &mut spinor_out)
        .unwrap_err();
    assert!(matches!(err, PlanewaveError::InvalidComponentCount { .. }));
    let _ = &mut scalar_block;
}
