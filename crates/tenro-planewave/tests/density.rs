mod common;

use std::collections::BTreeMap;
use std::sync::Arc;

use common::{cubic_cell, random_complex};
use tenferro_cpu::CpuEngine;
use tenferro_tensor::{Complex64, TypedTensor};
use tenro_crystal::Cell;
use tenro_planewave::{
    BandMap, DenseFft, DenseLayout, Density, FftBox, GField, GMap, GSphere, KsId, PlanewaveError,
    ProcessGrid, RealField, Sphere, SphereBoxMap, WaveBlock, WavefunctionFft, g_to_real, real_to_g,
};

type Coeffs = Vec<Vec<Vec<Complex64>>>;

fn index(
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

fn normalized_band(n_g: usize, seed: &mut u64) -> Vec<Complex64> {
    let mut data: Vec<Complex64> = (0..n_g).map(|_| random_complex(seed)).collect();
    let norm2: f64 = data.iter().map(|value| value.norm_sqr()).sum();
    let scale = norm2.sqrt();
    for value in &mut data {
        *value = Complex64::new(value.re / scale, value.im / scale);
    }
    data
}

fn make_coeffs(spheres: &[Arc<Sphere>], n_bands: usize, seed: u64) -> Coeffs {
    let mut rng = seed;
    let mut coeffs = Vec::new();
    for sphere in spheres {
        let slot = (0..n_bands)
            .map(|_| normalized_band(sphere.len(), &mut rng))
            .collect();
        coeffs.push(slot);
    }
    coeffs
}

#[allow(clippy::too_many_arguments)]
fn build_block(
    spheres: &[Arc<Sphere>],
    slots: &[KsId],
    grid: &Arc<ProcessGrid>,
    g_map: &Arc<GMap>,
    band_map: &BandMap,
    coeffs: &Coeffs,
    spinor: usize,
    pad_g: usize,
    pad_band: usize,
) -> WaveBlock<f64> {
    let mut g_max = 0usize;
    let mut band_max = 0usize;
    for (slot, id) in slots.iter().enumerate() {
        g_max = g_max.max(g_map.local_slot(*id).unwrap().len());
        band_max = band_max.max(band_map.local_slot(slot).len());
    }
    g_max += pad_g;
    band_max += pad_band;
    let nan = Complex64::new(f64::NAN, f64::NAN);
    let mut data = vec![nan; g_max * spinor * band_max * slots.len()];
    for (slot, id) in slots.iter().enumerate() {
        let local_g = g_map.local_slot(*id).unwrap();
        let local_bands = band_map.local_slot(slot);
        let n_g = spheres[slot].len();
        for (b, &global_band) in local_bands.iter().enumerate() {
            for (row, &global_g) in local_g.iter().enumerate() {
                for spin_axis in 0..spinor {
                    let value = if spin_axis == 0 {
                        coeffs[slot][global_band][global_g]
                    } else {
                        Complex64::new(0.0, 0.0)
                    };
                    data[index(g_max, spinor, band_max, row, spin_axis, b, slot)] = value;
                }
            }
        }
        let _ = n_g;
    }
    let tensor =
        TypedTensor::from_vec_col_major([g_max, spinor, band_max, slots.len()], data).unwrap();
    WaveBlock::from_data(
        tensor,
        slots.to_vec(),
        GSphere::Full,
        spinor,
        Arc::clone(grid),
        Arc::clone(g_map),
        band_map.clone(),
    )
    .unwrap()
}

fn mode_field(box_: FftBox, c0: f64, modes: &[([i32; 3], Complex64)]) -> TypedTensor<f64> {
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

#[allow(clippy::too_many_arguments)]
fn direct_density_at(
    cell: &Cell,
    spheres: &[Arc<Sphere>],
    coeffs: &Coeffs,
    weights: &[Vec<f64>],
    box_: FftBox,
    i0: usize,
    i1: usize,
    i2: usize,
) -> f64 {
    let [n0, n1, n2] = box_.dims();
    let mut total = 0.0;
    for (slot, sphere) in spheres.iter().enumerate() {
        for (band, &weight) in weights[slot].iter().enumerate() {
            let mut psi = Complex64::new(0.0, 0.0);
            for (g_idx, &g) in sphere.g_vecs().iter().enumerate() {
                let phase = 2.0
                    * std::f64::consts::PI
                    * (f64::from(g[0]) * i0 as f64 / n0 as f64
                        + f64::from(g[1]) * i1 as f64 / n1 as f64
                        + f64::from(g[2]) * i2 as f64 / n2 as f64);
                let (sin, cos) = phase.sin_cos();
                psi += coeffs[slot][band][g_idx] * Complex64::new(cos, sin);
            }
            total += weight * psi.norm_sqr();
        }
    }
    total / cell.volume()
}

#[allow(clippy::too_many_arguments)]
fn direct_spinor_density_at(
    cell: &Cell,
    sphere: &Sphere,
    coeffs: &[(Vec<Complex64>, Vec<Complex64>)],
    weights: &[f64],
    box_: FftBox,
    i0: usize,
    i1: usize,
    i2: usize,
) -> [f64; 4] {
    let [n0, n1, n2] = box_.dims();
    let mut total = [0.0f64; 4];
    for (band, &weight) in weights.iter().enumerate() {
        let (a_coeffs, c_coeffs) = &coeffs[band];
        let mut a = Complex64::new(0.0, 0.0);
        let mut c = Complex64::new(0.0, 0.0);
        for (g_idx, &g) in sphere.g_vecs().iter().enumerate() {
            let phase = 2.0
                * std::f64::consts::PI
                * (f64::from(g[0]) * i0 as f64 / n0 as f64
                    + f64::from(g[1]) * i1 as f64 / n1 as f64
                    + f64::from(g[2]) * i2 as f64 / n2 as f64);
            let (sin, cos) = phase.sin_cos();
            let factor = Complex64::new(cos, sin);
            a += a_coeffs[g_idx] * factor;
            c += c_coeffs[g_idx] * factor;
        }
        let a2 = a.norm_sqr();
        let c2 = c.norm_sqr();
        let cross = a.conj() * c;
        total[0] += weight * (a2 + c2);
        total[1] += weight * 2.0 * cross.re;
        total[2] += weight * 2.0 * cross.im;
        total[3] += weight * (a2 - c2);
    }
    let inv = 1.0 / cell.volume();
    for value in &mut total {
        *value *= inv;
    }
    total
}

fn assert_field_close(got: &[f64], expected: &[f64], what: &str) {
    let scale = expected
        .iter()
        .map(|v| v.abs())
        .fold(0.0f64, f64::max)
        .max(1.0);
    for (index, (a, b)) in got.iter().zip(expected.iter()).enumerate() {
        assert!(
            (a - b).abs() < 1e-10 * scale,
            "{what} mismatch at {index}: {a} vs {b}"
        );
    }
}

#[test]
fn density_direct_formula_g_components_and_zero_padding() {
    let cell = cubic_cell(4.0);
    let sphere = Arc::new(Sphere::new([0.0, 0.0, 0.0], 2.0, GSphere::Full, &cell).unwrap());
    let spheres = vec![Arc::clone(&sphere), Arc::clone(&sphere)];
    let slots = vec![KsId { k: 0, spin: 0 }, KsId { k: 1, spin: 0 }];
    let n_bands = 3;
    let coeffs = make_coeffs(&spheres, n_bands, 123);
    let weights = vec![vec![1.5, 0.5, 0.0], vec![1.0, 1.0, 0.0]];
    let coarse = FftBox::new([8, 8, 8]).unwrap();
    let dense = FftBox::new([12, 12, 12]).unwrap();
    let grid = ProcessGrid::serial();
    let g_map = Arc::new(
        GMap::partition(
            &[
                (slots[0], Arc::clone(&spheres[0])),
                (slots[1], Arc::clone(&spheres[1])),
            ],
            &grid,
        )
        .unwrap(),
    );
    let band_map = BandMap::block_cyclic(&[n_bands, n_bands], &grid, 1, false).unwrap();
    let block = build_block(&spheres, &slots, &grid, &g_map, &band_map, &coeffs, 1, 0, 0);
    let map = Arc::new(SphereBoxMap::coarse(Arc::clone(&sphere), coarse).unwrap());
    let maps = vec![(slots[0], Arc::clone(&map)), (slots[1], Arc::clone(&map))];
    let mut engine = CpuEngine::serial();
    let mut density = Density::new(
        &mut engine,
        cell.volume(),
        coarse,
        dense,
        DenseLayout::serial(),
        Arc::clone(&grid),
        slots.clone(),
        Arc::clone(&g_map),
        maps,
        1,
    )
    .unwrap();
    let mut coarse_field = RealField::zeros(coarse, 1).unwrap();
    let mut dense_field = RealField::zeros(dense, 1).unwrap();
    density
        .compute_coarse(&mut engine, &block, &weights, &mut coarse_field)
        .unwrap();
    density
        .compute_dense(&mut engine, &block, &weights, &mut dense_field)
        .unwrap();

    let mut expected_coarse = Vec::with_capacity(coarse.len());
    let [c0, c1, c2] = coarse.dims();
    for i2 in 0..c2 {
        for i1 in 0..c1 {
            for i0 in 0..c0 {
                expected_coarse.push(direct_density_at(
                    &cell, &spheres, &coeffs, &weights, coarse, i0, i1, i2,
                ));
            }
        }
    }
    assert_field_close(
        coarse_field.data_slice(),
        &expected_coarse,
        "coarse density",
    );

    let mut expected_dense = Vec::with_capacity(dense.len());
    let [d0, d1, d2] = dense.dims();
    for i2 in 0..d2 {
        for i1 in 0..d1 {
            for i0 in 0..d0 {
                expected_dense.push(direct_density_at(
                    &cell, &spheres, &coeffs, &weights, dense, i0, i1, i2,
                ));
            }
        }
    }
    assert_field_close(dense_field.data_slice(), &expected_dense, "dense density");

    // G components on the dense sphere, including zero-padded modes outside
    // the coarse box.
    let dense_sphere = Arc::new(Sphere::density(32.0, &cell).unwrap());
    let mut dense_fft =
        DenseFft::new(DenseLayout::serial(), Arc::clone(&dense_sphere), dense).unwrap();
    let mut g_density = GField::zeros(Arc::clone(&dense_sphere), 1).unwrap();
    real_to_g(&mut dense_fft, &mut engine, &dense_field, &mut g_density).unwrap();
    let mut g_to_real_check = RealField::zeros(dense, 1).unwrap();
    g_to_real(
        &mut dense_fft,
        &mut engine,
        &g_density,
        &mut g_to_real_check,
    )
    .unwrap();
    assert_field_close(
        g_to_real_check.data_slice(),
        dense_field.data_slice(),
        "dense G round trip",
    );
    let mut maps_by_slot = Vec::new();
    for sphere_s in &spheres {
        let mut map = BTreeMap::new();
        for (g_idx, &g) in sphere_s.g_vecs().iter().enumerate() {
            map.insert(g, g_idx);
        }
        maps_by_slot.push(map);
    }
    let mut expected_g = Vec::with_capacity(dense_sphere.len());
    for &q in dense_sphere.g_vecs() {
        let mut total = Complex64::new(0.0, 0.0);
        for (slot, sphere_s) in spheres.iter().enumerate() {
            let map = &maps_by_slot[slot];
            for (band, &weight) in weights[slot].iter().enumerate() {
                if weight == 0.0 {
                    continue;
                }
                for (g_idx, &g) in sphere_s.g_vecs().iter().enumerate() {
                    let gp = [g[0] + q[0], g[1] + q[1], g[2] + q[2]];
                    if let Some(&gp_idx) = map.get(&gp) {
                        total +=
                            coeffs[slot][band][gp_idx] * coeffs[slot][band][g_idx].conj() * weight;
                    }
                }
            }
        }
        expected_g.push(total / cell.volume());
    }
    let scale = expected_g
        .iter()
        .map(|v| v.norm())
        .fold(0.0f64, f64::max)
        .max(1.0);
    for (idx, (got, expected)) in g_density
        .data_slice()
        .iter()
        .zip(expected_g.iter())
        .enumerate()
    {
        assert!(
            (*got - *expected).norm() < 1e-10 * scale,
            "G density mismatch at {idx}: {got:?} vs {expected:?}"
        );
    }
    for &q in &[[4, 0, 0], [0, 4, 0], [0, 0, 5]] {
        let idx = dense_sphere
            .g_vecs()
            .iter()
            .position(|&g| g == q)
            .expect("high mode in dense sphere");
        assert!(
            g_density.data_slice()[idx].norm() < 1e-10,
            "zero-padded mode {q:?} must vanish"
        );
    }
}

#[test]
fn simulated_ownership_shapes_match_serial_with_nan_padding_and_locks() {
    let cell = cubic_cell(4.0);
    let sphere = Arc::new(Sphere::new([0.0, 0.0, 0.0], 2.0, GSphere::Full, &cell).unwrap());
    let spheres = vec![Arc::clone(&sphere), Arc::clone(&sphere)];
    let slots = vec![KsId { k: 0, spin: 0 }, KsId { k: 1, spin: 0 }];
    let n_bands = 5;
    let coeffs = Arc::new(make_coeffs(&spheres, n_bands, 456));
    let weights = vec![
        vec![1.5, 1.0, 0.5, 0.25, 0.0],
        vec![0.75, 1.25, 0.5, 0.0, 0.0],
    ];
    let coarse = FftBox::new([8, 8, 8]).unwrap();
    let dense = FftBox::new([12, 12, 12]).unwrap();

    // Serial reference.
    let serial_grid = ProcessGrid::serial();
    let serial_g_map = Arc::new(
        GMap::partition(
            &[
                (slots[0], Arc::clone(&spheres[0])),
                (slots[1], Arc::clone(&spheres[1])),
            ],
            &serial_grid,
        )
        .unwrap(),
    );
    let serial_band_map =
        BandMap::block_cyclic(&[n_bands, n_bands], &serial_grid, 1, false).unwrap();
    let serial_block = build_block(
        &spheres,
        &slots,
        &serial_grid,
        &serial_g_map,
        &serial_band_map,
        &coeffs,
        1,
        0,
        0,
    );
    let serial_map = Arc::new(SphereBoxMap::coarse(Arc::clone(&sphere), coarse).unwrap());
    let mut serial_engine = CpuEngine::serial();
    let mut serial_density = Density::new(
        &mut serial_engine,
        cell.volume(),
        coarse,
        dense,
        DenseLayout::serial(),
        Arc::clone(&serial_grid),
        slots.clone(),
        Arc::clone(&serial_g_map),
        vec![
            (slots[0], Arc::clone(&serial_map)),
            (slots[1], Arc::clone(&serial_map)),
        ],
        2,
    )
    .unwrap();
    let mut ref_coarse = RealField::zeros(coarse, 1).unwrap();
    let mut ref_dense = RealField::zeros(dense, 1).unwrap();
    serial_density
        .compute_coarse(&mut serial_engine, &serial_block, &weights, &mut ref_coarse)
        .unwrap();
    serial_density
        .compute_dense(&mut serial_engine, &serial_block, &weights, &mut ref_dense)
        .unwrap();
    let ref_coarse = ref_coarse.data_slice().to_vec();
    let ref_dense = ref_dense.data_slice().to_vec();

    // A locked band must contribute; dropping its weight changes the density.
    let mut no_locked_weights = weights.clone();
    no_locked_weights[0][0] = 0.0;
    no_locked_weights[1][2] = 0.0;
    let mut without_locked = RealField::zeros(coarse, 1).unwrap();
    serial_density
        .compute_coarse(
            &mut serial_engine,
            &serial_block,
            &no_locked_weights,
            &mut without_locked,
        )
        .unwrap();
    let diff = without_locked
        .data_slice()
        .iter()
        .zip(ref_coarse.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    assert!(diff > 1e-3, "locked band weight must affect the density");

    let mut shape_results = Vec::new();
    for (pg, pb) in [(1usize, 1usize), (1, 2), (2, 1), (2, 2)] {
        let spheres_c = spheres.clone();
        let slots_c = slots.clone();
        let coeffs_c = Arc::clone(&coeffs);
        let weights_c = weights.clone();
        let volume = cell.volume();
        let results = ProcessGrid::run_simulated(pg, pb, move |grid| {
            let entries: Vec<(KsId, Arc<Sphere>)> = slots_c
                .iter()
                .enumerate()
                .map(|(s, id)| (*id, Arc::clone(&spheres_c[s])))
                .collect();
            let g_map = Arc::new(GMap::partition(&entries, &grid)?);
            let mut band_map = BandMap::block_cyclic(&[n_bands, n_bands], &grid, 2, false)?;
            band_map.lock(0, 0, true)?;
            band_map.lock(1, 2, true)?;
            let block = build_block(
                &spheres_c, &slots_c, &grid, &g_map, &band_map, &coeffs_c, 1, 2, 1,
            );
            // Padding rows and the unused band column are NaN in the block.
            let nan_count = block
                .data_slice()
                .iter()
                .filter(|value| value.re.is_nan())
                .count();
            assert!(nan_count > 0, "test block must carry NaN padding");
            let map = Arc::new(SphereBoxMap::coarse(Arc::clone(&spheres_c[0]), coarse)?);
            let mut engine = CpuEngine::serial();
            let mut density = Density::new(
                &mut engine,
                volume,
                coarse,
                dense,
                DenseLayout::serial(),
                Arc::clone(&grid),
                slots_c.clone(),
                Arc::clone(&g_map),
                vec![
                    (slots_c[0], Arc::clone(&map)),
                    (slots_c[1], Arc::clone(&map)),
                ],
                2,
            )?;
            let mut out_coarse = RealField::zeros(coarse, 1)?;
            let mut out_dense = RealField::zeros(dense, 1)?;
            density.compute_coarse(&mut engine, &block, &weights_c, &mut out_coarse)?;
            density.compute_dense(&mut engine, &block, &weights_c, &mut out_dense)?;
            // Repeat on the same plan: bitwise repeatable for this rank shape.
            let mut again = RealField::zeros(coarse, 1)?;
            density.compute_coarse(&mut engine, &block, &weights_c, &mut again)?;
            let bitwise = out_coarse
                .data_slice()
                .iter()
                .zip(again.data_slice().iter())
                .all(|(a, b)| a.to_bits() == b.to_bits());
            Ok((
                grid.rank_g(),
                grid.rank_b(),
                out_coarse.data_slice().to_vec(),
                out_dense.data_slice().to_vec(),
                bitwise,
            ))
        })
        .unwrap();
        for rank in &results {
            assert!(rank.4, "repeated density must be bitwise equal");
            assert_field_close(&rank.2, &ref_coarse, "split coarse density");
            assert_field_close(&rank.3, &ref_dense, "split dense density");
        }
        shape_results.push((pg, pb, results.len()));
    }
    assert_eq!(
        shape_results
            .iter()
            .map(|(_, _, ranks)| *ranks)
            .collect::<Vec<_>>(),
        vec![1, 2, 2, 4]
    );
}

#[test]
fn empty_parts_and_real_gamma_density() {
    let cell = cubic_cell(4.0);
    let sphere = Arc::new(Sphere::new([0.0, 0.0, 0.0], 0.0, GSphere::Full, &cell).unwrap());
    assert_eq!(sphere.len(), 1);
    let slots = vec![KsId { k: 0, spin: 0 }];
    let weights = vec![vec![2.0]];
    let coeffs = Arc::new(vec![vec![vec![Complex64::new(1.0, 0.0)]]]);
    let coarse = FftBox::new([4, 4, 4]).unwrap();
    let dense = FftBox::new([6, 6, 6]).unwrap();
    let expected = 2.0 / cell.volume();

    for (pg, pb) in [(1usize, 1usize), (1, 2), (2, 1), (2, 2)] {
        let sphere_c = Arc::clone(&sphere);
        let slots_c = slots.clone();
        let coeffs_c = Arc::clone(&coeffs);
        let weights_c = weights.clone();
        let volume = cell.volume();
        let results = ProcessGrid::run_simulated(pg, pb, move |grid| {
            let id = slots_c[0];
            let g_map = Arc::new(GMap::partition(&[(id, Arc::clone(&sphere_c))], &grid)?);
            let band_map = BandMap::block_cyclic(&[1usize], &grid, 1, false)?;
            let block = build_block(
                &[Arc::clone(&sphere_c)],
                &slots_c,
                &grid,
                &g_map,
                &band_map,
                &coeffs_c,
                1,
                2,
                1,
            );
            let map = Arc::new(SphereBoxMap::coarse(Arc::clone(&sphere_c), coarse)?);
            let mut engine = CpuEngine::serial();
            let mut density = Density::new(
                &mut engine,
                volume,
                coarse,
                dense,
                DenseLayout::serial(),
                Arc::clone(&grid),
                slots_c.clone(),
                Arc::clone(&g_map),
                vec![(id, map)],
                1,
            )?;
            let mut out_coarse = RealField::zeros(coarse, 1)?;
            let mut out_dense = RealField::zeros(dense, 1)?;
            density.compute_coarse(&mut engine, &block, &weights_c, &mut out_coarse)?;
            density.compute_dense(&mut engine, &block, &weights_c, &mut out_dense)?;
            Ok((
                out_coarse.data_slice().to_vec(),
                out_dense.data_slice().to_vec(),
            ))
        })
        .unwrap();
        for (coarse_out, dense_out) in results {
            for value in coarse_out {
                assert!((value - expected).abs() < 1e-12);
            }
            for value in dense_out {
                assert!((value - expected).abs() < 1e-12);
            }
        }
    }

    // Two real orbitals on the half sphere: the constant, and
    // sqrt(2) cos(G.r) with c(G) = c(-G) = 1 / sqrt(2).
    let gamma = Arc::new(Sphere::new([0.0, 0.0, 0.0], 2.0, GSphere::RealGamma, &cell).unwrap());
    let grid = ProcessGrid::serial();
    let id = slots[0];
    let g_map = Arc::new(GMap::partition(&[(id, Arc::clone(&gamma))], &grid).unwrap());
    let band_map = BandMap::block_cyclic(&[2usize], &grid, 2, true).unwrap();
    let mut block = WaveBlock::<f64>::zeros(
        slots.clone(),
        GSphere::RealGamma,
        1,
        Arc::clone(&grid),
        Arc::clone(&g_map),
        band_map,
    )
    .unwrap();
    let gamma_coarse = FftBox::new([8, 8, 8]).unwrap();
    let gamma_dense = FftBox::new([8, 8, 8]).unwrap();
    let map = Arc::new(SphereBoxMap::coarse(Arc::clone(&gamma), gamma_coarse).unwrap());
    let mut engine = CpuEngine::serial();
    let mut density = Density::new(
        &mut engine,
        cell.volume(),
        gamma_coarse,
        gamma_dense,
        DenseLayout::serial(),
        Arc::clone(&grid),
        slots.clone(),
        Arc::clone(&g_map),
        vec![(id, map)],
        1,
    )
    .unwrap();
    let mut out = RealField::zeros(gamma_coarse, 1).unwrap();
    let g0 = gamma.g0_index().unwrap();
    let wave = gamma.g_vecs().iter().position(|&g| g == [1, 0, 0]).unwrap();
    block.data_mut()[g0] = Complex64::new(1.0, 0.0);
    block.data_mut()[wave + gamma.len()] = Complex64::new(0.5f64.sqrt(), 0.0);
    density
        .compute_coarse(&mut engine, &block, &[vec![1.0, 0.5]], &mut out)
        .unwrap();
    for (index, value) in out.data_slice().iter().enumerate() {
        let phase = 2.0 * std::f64::consts::PI * (index % 8) as f64 / 8.0;
        let expected = (1.0 + 0.5 * 2.0 * phase.cos().powi(2)) / cell.volume();
        assert!((value - expected).abs() < 1.0e-13);
    }
}

#[test]
fn density_and_effective_potential_adjointness_including_outside_box() {
    let cell = cubic_cell(4.0);
    let sphere = Arc::new(Sphere::new([0.0, 0.0, 0.0], 2.0, GSphere::Full, &cell).unwrap());
    let spheres = vec![Arc::clone(&sphere)];
    let slots = vec![KsId { k: 0, spin: 0 }];
    let n_bands = 2;
    let coeffs = make_coeffs(&spheres, n_bands, 789);
    let weights = vec![vec![1.5, 0.5]];
    let coarse = FftBox::new([8, 8, 8]).unwrap();
    let dense = FftBox::new([12, 12, 12]).unwrap();
    let grid = ProcessGrid::serial();
    let g_map = Arc::new(GMap::partition(&[(slots[0], Arc::clone(&sphere))], &grid).unwrap());
    let band_map = BandMap::block_cyclic(&[n_bands], &grid, 1, false).unwrap();
    let block = build_block(&spheres, &slots, &grid, &g_map, &band_map, &coeffs, 1, 0, 0);
    let map = Arc::new(SphereBoxMap::coarse(Arc::clone(&sphere), coarse).unwrap());
    let mut engine = CpuEngine::serial();
    let mut density = Density::new(
        &mut engine,
        cell.volume(),
        coarse,
        dense,
        DenseLayout::serial(),
        Arc::clone(&grid),
        slots.clone(),
        Arc::clone(&g_map),
        vec![(slots[0], Arc::clone(&map))],
        1,
    )
    .unwrap();
    let mut n_coarse = RealField::zeros(coarse, 1).unwrap();
    let mut n_dense = RealField::zeros(dense, 1).unwrap();
    density
        .compute_coarse(&mut engine, &block, &weights, &mut n_coarse)
        .unwrap();
    density
        .compute_dense(&mut engine, &block, &weights, &mut n_dense)
        .unwrap();

    let modes = vec![
        ([1, 0, 0], Complex64::new(0.7, -0.2)),
        ([5, 0, 0], Complex64::new(1.2, 0.4)),
        ([0, 0, 5], Complex64::new(-0.6, 0.8)),
    ];
    let v_tensor = mode_field(dense, 0.9, &modes);
    let v_dense = RealField::new(
        dense,
        TypedTensor::from_vec_col_major([12, 12, 12, 1], {
            let mut data = vec![0.0f64; dense.len()];
            data.copy_from_slice(v_tensor.as_slice().unwrap());
            data
        })
        .unwrap(),
    )
    .unwrap();
    let mut v_coarse = RealField::zeros(coarse, 1).unwrap();
    density
        .dense_to_coarse(&mut engine, &v_dense, &mut v_coarse)
        .unwrap();

    let mut lhs = 0.0f64;
    for (v, n) in v_dense.data_slice().iter().zip(n_dense.data_slice().iter()) {
        lhs += v * n;
    }
    lhs /= dense.len() as f64;
    let mut rhs = 0.0f64;
    for (v, n) in v_coarse
        .data_slice()
        .iter()
        .zip(n_coarse.data_slice().iter())
    {
        rhs += v * n;
    }
    rhs /= coarse.len() as f64;
    let scale = lhs.abs().max(rhs.abs()).max(1.0);
    assert!(
        (lhs - rhs).abs() < 1e-10 * scale,
        "density map adjoint mismatch: {lhs} vs {rhs}"
    );

    // The potential has components outside the coarse box; dropping them in
    // the adjoint direction must not change the inner product with the
    // smooth density.
    let mut v_back = RealField::zeros(dense, 1).unwrap();
    density
        .coarse_to_dense(&mut engine, &v_coarse, &mut v_back)
        .unwrap();
    let diff = v_dense
        .data_slice()
        .iter()
        .zip(v_back.data_slice().iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    assert!(
        diff > 1e-3,
        "test potential must be nonzero outside the box"
    );

    // The same inner product is obtained by applying V_eff on the
    // wavefunction box to psi and contracting with the occupations F.
    let mut psi_fft = WavefunctionFft::<f64>::new(
        &mut engine,
        coarse,
        Arc::clone(&grid),
        slots.clone(),
        Arc::clone(&g_map),
        vec![(slots[0], Arc::clone(&map))],
        1,
    )
    .unwrap();
    let mut v_psi = WaveBlock::<f64>::zeros(
        slots.clone(),
        GSphere::Full,
        1,
        Arc::clone(&grid),
        Arc::clone(&g_map),
        band_map,
    )
    .unwrap();
    psi_fft
        .apply_local(&mut engine, v_coarse.data(), &block, &mut v_psi)
        .unwrap();
    let mut integral_psi = 0.0f64;
    let n_g = sphere.len();
    let g_max = block.data().shape()[0];
    let band_max = block.data().shape()[2];
    for (band, &weight) in weights[0].iter().enumerate() {
        let mut inner = 0.0f64;
        for g in 0..n_g {
            let idx = index(g_max, 1, band_max, g, 0, band, 0);
            let a = block.data_slice()[idx];
            let b = v_psi.data_slice()[idx];
            inner += (a.conj() * b).re;
        }
        integral_psi += weight * inner;
    }
    let expected_integral = cell.volume() * lhs;
    let scale = integral_psi.abs().max(expected_integral.abs()).max(1.0);
    assert!(
        (integral_psi - expected_integral).abs() < 1e-10 * scale,
        "V_eff contraction mismatch: {integral_psi} vs {expected_integral}"
    );
}

#[test]
fn spinor_density_charge_and_magnetization_components() {
    let cell = cubic_cell(4.0);
    let sphere = Arc::new(Sphere::new([0.0, 0.0, 0.0], 0.0, GSphere::Full, &cell).unwrap());
    let slots = vec![KsId { k: 0, spin: 0 }];
    let id = slots[0];
    let coarse = FftBox::new([4, 4, 4]).unwrap();
    let dense = FftBox::new([6, 6, 6]).unwrap();
    let grid = ProcessGrid::serial();
    let g_map = Arc::new(GMap::partition(&[(id, Arc::clone(&sphere))], &grid).unwrap());
    let band_map = BandMap::block_cyclic(&[1usize], &grid, 1, false).unwrap();
    let mut block = WaveBlock::<f64>::zeros(
        slots.clone(),
        GSphere::Full,
        2,
        Arc::clone(&grid),
        Arc::clone(&g_map),
        band_map,
    )
    .unwrap();
    let g0 = sphere.g0_index().unwrap();
    let g_max = block.data().shape()[0];
    block.data_mut()[index(g_max, 2, 1, g0, 0, 0, 0)] = Complex64::new(1.0, 0.0);
    block.data_mut()[index(g_max, 2, 1, g0, 1, 0, 0)] = Complex64::new(0.0, 1.0);
    let map = Arc::new(SphereBoxMap::coarse(Arc::clone(&sphere), coarse).unwrap());
    let mut engine = CpuEngine::serial();
    let mut density = Density::new(
        &mut engine,
        cell.volume(),
        coarse,
        dense,
        DenseLayout::serial(),
        Arc::clone(&grid),
        slots.clone(),
        Arc::clone(&g_map),
        vec![(id, map)],
        1,
    )
    .unwrap();
    let weights = vec![vec![1.0]];
    let mut out = RealField::zeros(coarse, 4).unwrap();
    density
        .compute_coarse(&mut engine, &block, &weights, &mut out)
        .unwrap();
    let box_len = coarse.len();
    let charge = 2.0 / cell.volume();
    for r in 0..box_len {
        assert!((out.data_slice()[r] - charge).abs() < 1e-12);
        assert!(out.data_slice()[r + box_len].abs() < 1e-12);
        assert!((out.data_slice()[r + 2 * box_len] - charge).abs() < 1e-12);
        assert!(out.data_slice()[r + 3 * box_len].abs() < 1e-12);
    }
}

#[test]
fn compacted_occupied_band_is_a_typed_error() {
    let cell = cubic_cell(4.0);
    let sphere = Arc::new(Sphere::new([0.0, 0.0, 0.0], 0.0, GSphere::Full, &cell).unwrap());
    let slots = vec![KsId { k: 0, spin: 0 }];
    let id = slots[0];
    let coarse = FftBox::new([4, 4, 4]).unwrap();
    let dense = FftBox::new([4, 4, 4]).unwrap();
    let grid = ProcessGrid::serial();
    let g_map = Arc::new(GMap::partition(&[(id, Arc::clone(&sphere))], &grid).unwrap());
    let mut band_map = BandMap::block_cyclic(&[3usize], &grid, 1, false).unwrap();
    // Keep only global band 1: band 0 is owned by this column and dropped.
    band_map.compact(0, &[1]).unwrap();
    let block = WaveBlock::<f64>::zeros(
        slots.clone(),
        GSphere::Full,
        1,
        Arc::clone(&grid),
        Arc::clone(&g_map),
        band_map,
    )
    .unwrap();
    let map = Arc::new(SphereBoxMap::coarse(Arc::clone(&sphere), coarse).unwrap());
    let mut engine = CpuEngine::serial();
    let mut density = Density::new(
        &mut engine,
        cell.volume(),
        coarse,
        dense,
        DenseLayout::serial(),
        Arc::clone(&grid),
        slots.clone(),
        Arc::clone(&g_map),
        vec![(id, map)],
        1,
    )
    .unwrap();
    let mut out = RealField::zeros(coarse, 1).unwrap();
    let err = density
        .compute_coarse(&mut engine, &block, &[vec![1.0, 0.5, 0.0]], &mut out)
        .unwrap_err();
    assert!(
        matches!(
            err,
            PlanewaveError::OccupiedBandNotLocal { slot: 0, band: 0 }
        ),
        "expected OccupiedBandNotLocal, got {err:?}"
    );
    // A dropped band with zero weight contributes nothing and is allowed.
    density
        .compute_coarse(&mut engine, &block, &[vec![0.0, 0.5, 0.0]], &mut out)
        .unwrap();

    // With P_b = 2 the weight of a band owned by another column is ignored.
    // Both columns compact to keep only band 0: rank 1 owns band 1 and keeps
    // no local bands, but band 0 (owned by rank 0) has nonzero weight on rank
    // 1 and must not raise there.
    let sphere_c = Arc::clone(&sphere);
    let slots_c = slots.clone();
    let volume = cell.volume();
    let results = ProcessGrid::run_simulated(1, 2, move |grid| {
        let id = KsId { k: 0, spin: 0 };
        let g_map = Arc::new(GMap::partition(&[(id, Arc::clone(&sphere_c))], &grid)?);
        let mut band_map = BandMap::block_cyclic(&[2usize], &grid, 1, false)?;
        band_map.compact(0, &[0])?;
        let block = WaveBlock::<f64>::zeros(
            slots_c.clone(),
            GSphere::Full,
            1,
            Arc::clone(&grid),
            Arc::clone(&g_map),
            band_map,
        )?;
        let map = Arc::new(SphereBoxMap::coarse(Arc::clone(&sphere_c), coarse)?);
        let mut engine = CpuEngine::serial();
        let mut density = Density::new(
            &mut engine,
            volume,
            coarse,
            dense,
            DenseLayout::serial(),
            Arc::clone(&grid),
            slots_c.clone(),
            Arc::clone(&g_map),
            vec![(id, map)],
            1,
        )?;
        let mut out = RealField::zeros(coarse, 1)?;
        density.compute_coarse(&mut engine, &block, &[vec![1.0, 0.0]], &mut out)?;
        Ok(grid.rank_b())
    })
    .unwrap();
    assert_eq!(results.len(), 2);

    // Dropping every band: all ranks agree on the first missing band.
    let sphere_c = Arc::clone(&sphere);
    let slots_c = slots.clone();
    let results = ProcessGrid::run_simulated(1, 2, move |grid| {
        let id = KsId { k: 0, spin: 0 };
        let g_map = Arc::new(GMap::partition(&[(id, Arc::clone(&sphere_c))], &grid)?);
        let mut band_map = BandMap::block_cyclic(&[2usize], &grid, 1, false)?;
        band_map.compact(0, &[])?;
        let block = WaveBlock::<f64>::zeros(
            slots_c.clone(),
            GSphere::Full,
            1,
            Arc::clone(&grid),
            Arc::clone(&g_map),
            band_map,
        )?;
        let map = Arc::new(SphereBoxMap::coarse(Arc::clone(&sphere_c), coarse)?);
        let mut engine = CpuEngine::serial();
        let mut density = Density::new(
            &mut engine,
            volume,
            coarse,
            dense,
            DenseLayout::serial(),
            Arc::clone(&grid),
            slots_c.clone(),
            Arc::clone(&g_map),
            vec![(id, map)],
            1,
        )?;
        let mut out = RealField::zeros(coarse, 1)?;
        let error = density
            .compute_coarse(&mut engine, &block, &[vec![1.0, 1.0]], &mut out)
            .unwrap_err();
        Ok((grid.rank_b(), error))
    })
    .unwrap();
    for (rank_b, error) in results {
        assert!(
            matches!(
                error,
                PlanewaveError::OccupiedBandNotLocal { slot: 0, band: 0 }
            ),
            "rank {rank_b} must report the agreed dropped band, got {error:?}"
        );
    }
}

#[test]
fn one_column_dropping_occupied_band_is_collective_error() {
    let cell = cubic_cell(4.0);
    let sphere = Arc::new(Sphere::new([0.0, 0.0, 0.0], 0.0, GSphere::Full, &cell).unwrap());
    let slots = vec![KsId { k: 0, spin: 0 }];
    let coarse = FftBox::new([4, 4, 4]).unwrap();
    let dense = FftBox::new([4, 4, 4]).unwrap();
    let volume = cell.volume();
    for (pg, pb) in [(1usize, 2usize), (2, 2)] {
        for weights in [vec![vec![1.0, 1.0]], vec![vec![0.0, 1.0]]] {
            let expect_error = weights[0][0] != 0.0;
            let sphere_c = Arc::clone(&sphere);
            let slots_c = slots.clone();
            let weights_c = weights.clone();
            let results = ProcessGrid::run_simulated(pg, pb, move |grid| {
                let id = slots_c[0];
                let g_map = Arc::new(GMap::partition(&[(id, Arc::clone(&sphere_c))], &grid)?);
                let mut band_map = BandMap::block_cyclic(&[2usize], &grid, 1, false)?;
                // Column 0 owns band 0 and drops it; column 1 owns and keeps
                // band 1, so only one column sees a missing occupied band.
                band_map.compact(0, &[1])?;
                let block = WaveBlock::<f64>::zeros(
                    slots_c.clone(),
                    GSphere::Full,
                    1,
                    Arc::clone(&grid),
                    Arc::clone(&g_map),
                    band_map,
                )?;
                let map = Arc::new(SphereBoxMap::coarse(Arc::clone(&sphere_c), coarse)?);
                let mut engine = CpuEngine::serial();
                let mut density = Density::new(
                    &mut engine,
                    volume,
                    coarse,
                    dense,
                    DenseLayout::serial(),
                    Arc::clone(&grid),
                    slots_c.clone(),
                    Arc::clone(&g_map),
                    vec![(id, map)],
                    1,
                )?;
                let mut out = RealField::zeros(coarse, 1)?;
                let result = density.compute_coarse(&mut engine, &block, &weights_c, &mut out);
                Ok((grid.rank_g(), grid.rank_b(), result))
            })
            .unwrap();
            assert_eq!(results.len(), pg * pb);
            for (rank_g, rank_b, result) in results {
                if expect_error {
                    match result {
                        Err(PlanewaveError::OccupiedBandNotLocal { slot: 0, band: 0 }) => {}
                        other => panic!(
                            "({pg}x{pb}) rank ({rank_g},{rank_b}) must return the agreed \
                             OccupiedBandNotLocal for band 0, got {other:?}"
                        ),
                    }
                } else {
                    assert!(
                        result.is_ok(),
                        "({pg}x{pb}) rank ({rank_g},{rank_b}) zero-weight dropped band must \
                         be accepted, got {result:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn permuted_g_rows_match_serial_density() {
    let cell = cubic_cell(4.0);
    let sphere = Arc::new(Sphere::new([0.0, 0.0, 0.0], 2.0, GSphere::Full, &cell).unwrap());
    let spheres = vec![Arc::clone(&sphere)];
    let slots = vec![KsId { k: 0, spin: 0 }];
    let n_bands = 2;
    let coeffs = Arc::new(make_coeffs(&spheres, n_bands, 2024));
    let weights = vec![vec![1.5, 0.5]];
    let coarse = FftBox::new([6, 6, 6]).unwrap();
    let dense = FftBox::new([8, 8, 8]).unwrap();

    // Serial reference.
    let serial_grid = ProcessGrid::serial();
    let serial_g_map =
        Arc::new(GMap::partition(&[(slots[0], Arc::clone(&sphere))], &serial_grid).unwrap());
    let serial_band_map = BandMap::block_cyclic(&[n_bands], &serial_grid, 1, false).unwrap();
    let serial_block = build_block(
        &spheres,
        &slots,
        &serial_grid,
        &serial_g_map,
        &serial_band_map,
        &coeffs,
        1,
        0,
        0,
    );
    let serial_map = Arc::new(SphereBoxMap::coarse(Arc::clone(&sphere), coarse).unwrap());
    let mut serial_engine = CpuEngine::serial();
    let mut serial_density = Density::new(
        &mut serial_engine,
        cell.volume(),
        coarse,
        dense,
        DenseLayout::serial(),
        Arc::clone(&serial_grid),
        slots.clone(),
        Arc::clone(&serial_g_map),
        vec![(slots[0], Arc::clone(&serial_map))],
        1,
    )
    .unwrap();
    let mut ref_coarse = RealField::zeros(coarse, 1).unwrap();
    let mut ref_dense = RealField::zeros(dense, 1).unwrap();
    serial_density
        .compute_coarse(&mut serial_engine, &serial_block, &weights, &mut ref_coarse)
        .unwrap();
    serial_density
        .compute_dense(&mut serial_engine, &serial_block, &weights, &mut ref_dense)
        .unwrap();
    let ref_coarse = ref_coarse.data_slice().to_vec();
    let ref_dense = ref_dense.data_slice().to_vec();

    // P_G = 2, P_b = 1: whole sticks alternate between the two columns, so the
    // local G rows of each rank are a permuted (interleaved) subset of the
    // canonical sphere order, not a contiguous block.
    let sphere_c = Arc::clone(&sphere);
    let slots_c = slots.clone();
    let coeffs_c = Arc::clone(&coeffs);
    let weights_c = weights.clone();
    let volume = cell.volume();
    let results = ProcessGrid::run_simulated(2, 1, move |grid| {
        let id = slots_c[0];
        let g_map = Arc::new(GMap::partition(&[(id, Arc::clone(&sphere_c))], &grid)?);
        let band_map = BandMap::block_cyclic(&[n_bands], &grid, 1, false)?;
        let block = build_block(
            &[Arc::clone(&sphere_c)],
            &slots_c,
            &grid,
            &g_map,
            &band_map,
            &coeffs_c,
            1,
            0,
            0,
        );
        let map = Arc::new(SphereBoxMap::coarse(Arc::clone(&sphere_c), coarse)?);
        let mut engine = CpuEngine::serial();
        let mut density = Density::new(
            &mut engine,
            volume,
            coarse,
            dense,
            DenseLayout::serial(),
            Arc::clone(&grid),
            slots_c.clone(),
            Arc::clone(&g_map),
            vec![(id, map)],
            1,
        )?;
        let mut out_coarse = RealField::zeros(coarse, 1)?;
        let mut out_dense = RealField::zeros(dense, 1)?;
        density.compute_coarse(&mut engine, &block, &weights_c, &mut out_coarse)?;
        density.compute_dense(&mut engine, &block, &weights_c, &mut out_dense)?;
        Ok((
            grid.rank_g(),
            g_map.local_slot(id)?.to_vec(),
            g_map.owner_slot(id)?.to_vec(),
            out_coarse.data_slice().to_vec(),
            out_dense.data_slice().to_vec(),
        ))
    })
    .unwrap();
    let owner = &results[0].2;
    let transitions = owner.windows(2).filter(|pair| pair[0] != pair[1]).count();
    assert!(
        transitions >= 2,
        "P_G = 2 split must interleave G rows, got owner sequence {owner:?}"
    );
    for rank in &results {
        let rank_g = rank.0;
        assert!(!rank.1.is_empty(), "both G columns must own rows");
        let expected_local: Vec<usize> = owner
            .iter()
            .enumerate()
            .filter(|(_, o)| **o == rank_g)
            .map(|(g, _)| g)
            .collect();
        assert_eq!(rank.1, expected_local, "local G rows are a permuted subset");
        assert_field_close(&rank.3, &ref_coarse, "permuted-G coarse density");
        assert_field_close(&rank.4, &ref_dense, "permuted-G dense density");
    }
}

#[test]
fn spinor_density_beyond_one_rank_at_gamma_g0() {
    let cell = cubic_cell(4.0);
    let sphere = Arc::new(Sphere::new([0.0, 0.0, 0.0], 0.0, GSphere::Full, &cell).unwrap());
    assert_eq!(sphere.len(), 1);
    let g0 = sphere.g0_index().unwrap();
    let slots = vec![KsId { k: 0, spin: 0 }];
    let coarse = FftBox::new([4, 4, 4]).unwrap();
    let dense = FftBox::new([4, 4, 4]).unwrap();
    let mut rng = 5150u64;
    let coeffs: Vec<Vec<[Complex64; 2]>> = vec![
        (0..2)
            .map(|_| [random_complex(&mut rng), random_complex(&mut rng)])
            .collect(),
    ];
    let weights = vec![vec![1.5, 0.5]];
    let volume = cell.volume();
    let mut expected = [0.0f64; 4];
    for (band, &weight) in weights[0].iter().enumerate() {
        let [a, c] = coeffs[0][band];
        expected[0] += weight * (a.norm_sqr() + c.norm_sqr());
        expected[1] += weight * 2.0 * (a.re * c.re + a.im * c.im);
        expected[2] += weight * 2.0 * (a.re * c.im - a.im * c.re);
        expected[3] += weight * (a.norm_sqr() - c.norm_sqr());
    }
    for value in &mut expected {
        *value /= volume;
    }
    let coeffs = Arc::new(coeffs);
    let weights_c = weights.clone();
    for (pg, pb) in [(1usize, 1usize), (1, 2), (2, 1), (2, 2)] {
        let sphere_c = Arc::clone(&sphere);
        let slots_c = slots.clone();
        let coeffs_c = Arc::clone(&coeffs);
        let weights_c = weights_c.clone();
        let results = ProcessGrid::run_simulated(pg, pb, move |grid| {
            let id = slots_c[0];
            let g_map = Arc::new(GMap::partition(&[(id, Arc::clone(&sphere_c))], &grid)?);
            let band_map = BandMap::block_cyclic(&[2usize], &grid, 1, false)?;
            let local_g = g_map.local_slot(id)?;
            let local_bands = band_map.local_slot(0);
            let g_max = local_g.len().max(1);
            let band_max = local_bands.len().max(1);
            let mut data = vec![Complex64::new(0.0, 0.0); g_max * 2 * band_max];
            for (b_idx, &global_band) in local_bands.iter().enumerate() {
                for (row, &global_g) in local_g.iter().enumerate() {
                    if global_g == g0 {
                        let [a, c] = coeffs_c[0][global_band];
                        data[index(g_max, 2, band_max, row, 0, b_idx, 0)] = a;
                        data[index(g_max, 2, band_max, row, 1, b_idx, 0)] = c;
                    }
                }
            }
            let tensor = TypedTensor::from_vec_col_major([g_max, 2, band_max, 1], data)?;
            let block = WaveBlock::from_data(
                tensor,
                slots_c.clone(),
                GSphere::Full,
                2,
                Arc::clone(&grid),
                Arc::clone(&g_map),
                band_map,
            )?;
            let map = Arc::new(SphereBoxMap::coarse(Arc::clone(&sphere_c), coarse)?);
            let mut engine = CpuEngine::serial();
            let mut density = Density::new(
                &mut engine,
                volume,
                coarse,
                dense,
                DenseLayout::serial(),
                Arc::clone(&grid),
                slots_c.clone(),
                Arc::clone(&g_map),
                vec![(id, map)],
                1,
            )?;
            let mut out = RealField::zeros(coarse, 4)?;
            density.compute_coarse(&mut engine, &block, &weights_c, &mut out)?;
            Ok(out.data_slice().to_vec())
        })
        .unwrap();
        for out in results {
            let box_len = coarse.len();
            for r in 0..box_len {
                for (comp, &want) in expected.iter().enumerate() {
                    let got = out[r + box_len * comp];
                    assert!(
                        (got - want).abs() < 1e-12,
                        "spinor G=0 ({pg}x{pb}) comp {comp} at {r}: {got} vs {want}"
                    );
                }
            }
        }
    }
}

#[test]
fn spinor_density_with_several_g_vectors_matches_direct_formula() {
    let cell = cubic_cell(4.0);
    let sphere = Arc::new(Sphere::new([0.0, 0.0, 0.0], 2.0, GSphere::Full, &cell).unwrap());
    assert!(sphere.len() > 1, "test needs several G vectors");
    let slots = vec![KsId { k: 0, spin: 0 }];
    let id = slots[0];
    let n_bands = 2;
    let weights = vec![vec![1.25, 0.75]];
    let coarse = FftBox::new([6, 6, 6]).unwrap();
    let dense = FftBox::new([6, 6, 6]).unwrap();
    let mut rng = 8181u64;
    let coeffs: Vec<Vec<(Vec<Complex64>, Vec<Complex64>)>> = vec![
        (0..n_bands)
            .map(|_| {
                (
                    normalized_band(sphere.len(), &mut rng),
                    normalized_band(sphere.len(), &mut rng),
                )
            })
            .collect(),
    ];
    let [n0, n1, n2] = coarse.dims();
    let mut expected = vec![0.0f64; coarse.len() * 4];
    for i2 in 0..n2 {
        for i1 in 0..n1 {
            for i0 in 0..n0 {
                let r = i0 + n0 * (i1 + n1 * i2);
                let comps = direct_spinor_density_at(
                    &cell,
                    &sphere,
                    &coeffs[0],
                    &weights[0],
                    coarse,
                    i0,
                    i1,
                    i2,
                );
                for comp in 0..4 {
                    expected[r + coarse.len() * comp] = comps[comp];
                }
            }
        }
    }
    let coeffs = Arc::new(coeffs);
    let weights_c = weights.clone();
    let volume = cell.volume();
    for (pg, pb) in [(1usize, 1usize), (1, 2), (2, 1), (2, 2)] {
        let sphere_c = Arc::clone(&sphere);
        let slots_c = slots.clone();
        let coeffs_c = Arc::clone(&coeffs);
        let weights_c = weights_c.clone();
        let results = ProcessGrid::run_simulated(pg, pb, move |grid| {
            let g_map = Arc::new(GMap::partition(&[(id, Arc::clone(&sphere_c))], &grid)?);
            let band_map = BandMap::block_cyclic(&[n_bands], &grid, 1, false)?;
            let local_g = g_map.local_slot(id)?;
            let local_bands = band_map.local_slot(0);
            let g_max = local_g.len().max(1);
            let band_max = local_bands.len().max(1);
            let nan = Complex64::new(f64::NAN, f64::NAN);
            let mut data = vec![nan; g_max * 2 * band_max];
            for (b_idx, &global_band) in local_bands.iter().enumerate() {
                let (a_coeffs, c_coeffs) = &coeffs_c[0][global_band];
                for (row, &global_g) in local_g.iter().enumerate() {
                    data[index(g_max, 2, band_max, row, 0, b_idx, 0)] = a_coeffs[global_g];
                    data[index(g_max, 2, band_max, row, 1, b_idx, 0)] = c_coeffs[global_g];
                }
            }
            let tensor = TypedTensor::from_vec_col_major([g_max, 2, band_max, 1], data)?;
            let block = WaveBlock::from_data(
                tensor,
                slots_c.clone(),
                GSphere::Full,
                2,
                Arc::clone(&grid),
                Arc::clone(&g_map),
                band_map,
            )?;
            let map = Arc::new(SphereBoxMap::coarse(Arc::clone(&sphere_c), coarse)?);
            let mut engine = CpuEngine::serial();
            let mut density = Density::new(
                &mut engine,
                volume,
                coarse,
                dense,
                DenseLayout::serial(),
                Arc::clone(&grid),
                slots_c.clone(),
                Arc::clone(&g_map),
                vec![(id, map)],
                1,
            )?;
            let mut out = RealField::zeros(coarse, 4)?;
            density.compute_coarse(&mut engine, &block, &weights_c, &mut out)?;
            Ok(out.data_slice().to_vec())
        })
        .unwrap();
        assert_eq!(results.len(), pg * pb);
        let scale = expected
            .iter()
            .map(|v| v.abs())
            .fold(0.0f64, f64::max)
            .max(1.0);
        for out in results {
            for (idx, (&got, &want)) in out.iter().zip(expected.iter()).enumerate() {
                assert!(
                    (got - want).abs() < 1e-10 * scale,
                    "spinor multi-G ({pg}x{pb}) at {idx}: {got} vs {want}"
                );
            }
        }
    }
}
