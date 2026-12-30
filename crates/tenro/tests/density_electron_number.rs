use std::sync::Arc;

use tenferro_cpu::CpuEngine;
use tenferro_tensor::{Complex64, TypedTensor};
use tenro_crystal::Cell;
use tenro_planewave::{
    BandMap, DenseLayout, Density, FftBox, GMap, GSphere, KsId, ProcessGrid, RealField, Sphere,
    SphereBoxMap, WaveBlock,
};
use tenro_scf_tools::{KsBands, OccupationsInput, Smearing, occupations};

fn lcg(seed: &mut u64) -> f64 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let bits = (*seed >> 11) as f64 / ((1u64 << 53) as f64);
    bits * 2.0 - 1.0
}

fn random_complex(seed: &mut u64) -> Complex64 {
    Complex64::new(lcg(seed), lcg(seed))
}

fn run_case(
    cell: &Cell,
    slot_keys: &[(usize, usize, f64)],
    spin_degeneracy: f64,
    electron_count: f64,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let k_fracs = [[0.0, 0.0, 0.0], [0.25, 0.0, 0.0]];
    let spheres: Vec<Arc<Sphere>> = (0..slot_keys.len())
        .map(|slot| {
            let k = slot_keys[slot].0;
            Arc::new(Sphere::new(k_fracs[k], 2.0, GSphere::Full, cell).unwrap())
        })
        .collect();
    let n_bands = 3usize;
    let eigenvalues = [-1.0f64, 0.5, 2.0];
    let band_inputs: Vec<KsBands<'_>> = slot_keys
        .iter()
        .map(|&(k, spin, weight)| KsBands {
            k,
            spin,
            weight,
            eigenvalues: &eigenvalues,
        })
        .collect();
    let result = occupations(&OccupationsInput {
        slots: &band_inputs,
        spin_degeneracy,
        electron_count,
        smearing: Smearing::Fixed,
        width: 0.0,
    })
    .unwrap();
    let weighted_sum: f64 = result.weighted.iter().sum();
    assert!((weighted_sum - electron_count).abs() < 1e-12);
    for (slot, &weight) in slot_keys.iter().enumerate() {
        for band in 0..n_bands {
            let idx = slot * n_bands + band;
            assert!(
                (result.weighted[idx] - weight.2 * result.f[idx]).abs() < 1e-14,
                "F must be w_k f"
            );
        }
    }

    let slots: Vec<KsId> = slot_keys
        .iter()
        .map(|&(k, spin, _)| KsId { k, spin })
        .collect();
    let weights: Vec<Vec<f64>> = (0..slots.len())
        .map(|slot| {
            (0..n_bands)
                .map(|band| result.weighted[slot * n_bands + band])
                .collect()
        })
        .collect();
    let coarse = FftBox::new([8, 8, 8]).unwrap();
    let dense = FftBox::new([12, 12, 12]).unwrap();
    let grid = ProcessGrid::serial();
    let entries: Vec<(KsId, Arc<Sphere>)> = slots
        .iter()
        .enumerate()
        .map(|(slot, id)| (*id, Arc::clone(&spheres[slot])))
        .collect();
    let g_map = Arc::new(GMap::partition(&entries, &grid).unwrap());
    let band_map = BandMap::block_cyclic(&vec![n_bands; slots.len()], &grid, 1, false).unwrap();
    let g_max = spheres.iter().map(|sphere| sphere.len()).max().unwrap();
    let mut data = vec![Complex64::new(0.0, 0.0); g_max * n_bands * slots.len()];
    let mut rng = 42u64;
    for (slot, sphere) in spheres.iter().enumerate() {
        for band in 0..n_bands {
            let mut column: Vec<Complex64> = (0..sphere.len())
                .map(|_| random_complex(&mut rng))
                .collect();
            let norm2: f64 = column.iter().map(|value| value.norm_sqr()).sum();
            let scale = norm2.sqrt();
            for value in &mut column {
                *value = Complex64::new(value.re / scale, value.im / scale);
            }
            for (g, value) in column.into_iter().enumerate() {
                data[g + g_max * (band + n_bands * slot)] = value;
            }
        }
    }
    let block = WaveBlock::from_data(
        TypedTensor::from_vec_col_major([g_max, 1, n_bands, slots.len()], data).unwrap(),
        slots.clone(),
        GSphere::Full,
        1,
        Arc::clone(&grid),
        Arc::clone(&g_map),
        band_map,
    )
    .unwrap();
    let maps: Vec<(KsId, Arc<SphereBoxMap>)> = slots
        .iter()
        .enumerate()
        .map(|(slot, id)| {
            (
                *id,
                Arc::new(SphereBoxMap::coarse(Arc::clone(&spheres[slot]), coarse).unwrap()),
            )
        })
        .collect();
    let mut engine = CpuEngine::serial();
    let mut density = Density::new(
        &mut engine,
        cell.volume(),
        coarse,
        dense,
        DenseLayout::serial(),
        Arc::clone(&grid),
        slots,
        Arc::clone(&g_map),
        maps,
        1,
    )
    .unwrap();
    let mut field = RealField::zeros(dense, 1).unwrap();
    density
        .compute_dense(&mut engine, &block, &weights, &mut field)
        .unwrap();
    let integral = cell.volume() / dense.len() as f64 * field.data_slice().iter().sum::<f64>();
    (result.f.to_vec(), result.weighted.to_vec(), vec![integral])
}

#[test]
fn electron_number_from_fixed_occupations_unequal_k_weights_and_spins() {
    let cell = Cell::new(
        [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        Vec::new(),
    )
    .unwrap();
    // Unpolarized: one spin channel per k, f includes the factor 2.
    let unpolarized_keys = [(0usize, 0usize, 0.25f64), (1, 0, 0.75)];
    let (f, weighted, integral) = run_case(&cell, &unpolarized_keys, 2.0, 4.0);
    assert!(
        f.iter()
            .filter(|&&value| value > 0.0)
            .all(|&value| value == 2.0)
    );
    assert_eq!(weighted.len(), 6);
    assert!(
        (integral[0] - 4.0).abs() < 1e-10,
        "unpolarized electron number: {}",
        integral[0]
    );

    // Two explicit spin channels per k, unequal k weights.
    let spin_keys = [
        (0usize, 0usize, 0.25f64),
        (0, 1, 0.25),
        (1, 0, 0.75),
        (1, 1, 0.75),
    ];
    let (f, weighted, integral) = run_case(&cell, &spin_keys, 1.0, 4.0);
    assert!(
        f.iter()
            .filter(|&&value| value > 0.0)
            .all(|&value| value == 1.0)
    );
    assert_eq!(weighted.len(), 12);
    assert!(
        (integral[0] - 4.0).abs() < 1e-10,
        "spin-channel electron number: {}",
        integral[0]
    );
}
