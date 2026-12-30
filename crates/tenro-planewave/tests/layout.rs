mod common;

use std::sync::Arc;

use common::{cubic_cell, q_norm2, skewed_cell};
use tenro_planewave::{
    BandMap, FftBox, GMap, GSphere, KsId, PlanewaveError, ProcessGrid, Sphere, SphereBoxMap,
    WaveBlock,
};

#[derive(Debug)]
struct RankLayout {
    rank_g: usize,
    rank_b: usize,
    g_local: Vec<usize>,
    g_owner: Vec<usize>,
    band_global: Vec<(usize, bool)>,
    band_local: Vec<usize>,
}

#[test]
fn sphere_skewed_cell_matches_brute_force() {
    let cell = skewed_cell();
    for k_frac in [[0.0, 0.0, 0.0], [0.1, -0.2, 0.3]] {
        let cutoff = 1.5;
        let sphere = Sphere::new(k_frac, cutoff, GSphere::Full, &cell).unwrap();
        let mut expected = Vec::new();
        for g2 in -6..=6 {
            for g1 in -6..=6 {
                for g0 in -6..=6 {
                    if q_norm2(&cell, k_frac, [g0, g1, g2]) <= 2.0 * cutoff + 1e-9 {
                        expected.push([g0, g1, g2]);
                    }
                }
            }
        }
        expected.sort_by(|a, b| (a[2], a[1], a[0]).cmp(&(b[2], b[1], b[0])));
        assert_eq!(sphere.g_vecs(), expected.as_slice());
        assert!(sphere.g0_index().is_some());
        assert_eq!(sphere.mode(), GSphere::Full);
        assert!(sphere.weights().iter().all(|&w| w == 1.0));
    }
}

#[test]
fn real_gamma_sphere_half_pairs_and_rejections() {
    let cell = cubic_cell(4.0);
    let sphere = Sphere::new([0.0, 0.0, 0.0], 2.0, GSphere::RealGamma, &cell).unwrap();
    assert_eq!(sphere.mode(), GSphere::RealGamma);
    let g0 = sphere.g0_index().unwrap();
    assert_eq!(sphere.g_vecs()[g0], [0, 0, 0]);
    assert_eq!(sphere.weights()[g0], 1.0);
    for (idx, &g) in sphere.g_vecs().iter().enumerate() {
        if g != [0, 0, 0] {
            assert_eq!(sphere.weights()[idx], 2.0);
            assert!(!sphere.g_vecs().contains(&[-g[0], -g[1], -g[2]]));
        }
    }
    assert_eq!(sphere.independent_count(), 2 * sphere.len() - 1);

    let err = Sphere::new([0.1, 0.0, 0.0], 2.0, GSphere::RealGamma, &cell).unwrap_err();
    assert!(matches!(
        err,
        PlanewaveError::InvalidKPointForRealGamma { .. }
    ));
}

#[test]
fn sphere_box_map_rules_and_typed_errors() {
    let cell = cubic_cell(4.0);
    let sphere = Arc::new(Sphere::new([0.0, 0.0, 0.0], 2.0, GSphere::Full, &cell).unwrap());
    let small = FftBox::new([4, 4, 4]).unwrap();
    let large = FftBox::new([8, 8, 8]).unwrap();
    let err = SphereBoxMap::coarse(Arc::clone(&sphere), small).unwrap_err();
    assert!(matches!(err, PlanewaveError::BoxTooSmall { .. }));
    let map = SphereBoxMap::coarse(Arc::clone(&sphere), large).unwrap();
    assert_eq!(map.box_indices().len(), sphere.len());
    for (row, &g) in sphere.g_vecs().iter().enumerate() {
        assert_eq!(map.box_index(row), large.wrap_index(g));
        assert!(map.partner_box_index(row).is_none());
    }

    // A density sphere reaching the Nyquist plane is rejected.
    let dense_sphere = Arc::new(Sphere::density(5.0, &cell).unwrap());
    let err = SphereBoxMap::dense(Arc::clone(&dense_sphere), small).unwrap_err();
    assert!(matches!(err, PlanewaveError::BoxTooSmall { .. }));
    let map = SphereBoxMap::dense(Arc::clone(&dense_sphere), large).unwrap();
    assert_eq!(map.box_indices().len(), dense_sphere.len());

    // RealGamma coarse difference is taken over the full ±G set.
    let gamma = Arc::new(Sphere::new([0.0, 0.0, 0.0], 2.0, GSphere::RealGamma, &cell).unwrap());
    let err = SphereBoxMap::coarse(Arc::clone(&gamma), small).unwrap_err();
    assert!(matches!(err, PlanewaveError::BoxTooSmall { .. }));
    let map = SphereBoxMap::coarse(Arc::clone(&gamma), large).unwrap();
    let g0 = gamma.g0_index().unwrap();
    assert!(map.partner_box_index(g0).is_none());
    for (row, &g) in gamma.g_vecs().iter().enumerate() {
        if g != [0, 0, 0] {
            assert_eq!(
                map.partner_box_index(row),
                Some(large.wrap_index([-g[0], -g[1], -g[2]]))
            );
        }
    }
    let err = SphereBoxMap::dense(Arc::clone(&gamma), large).unwrap_err();
    assert!(matches!(err, PlanewaveError::ModeMismatch { .. }));

    let err = FftBox::new([8, 1, 8]).unwrap_err();
    assert!(matches!(
        err,
        PlanewaveError::InvalidBoxDim { axis: 1, len: 1 }
    ));
}

#[test]
fn ownership_shapes_give_consistent_serial_partitions() {
    let cell = cubic_cell(4.0);
    let sphere = Arc::new(Sphere::new([0.0, 0.0, 0.0], 2.5, GSphere::Full, &cell).unwrap());
    let n_bands = [5usize];

    for (p_g, p_b) in [(1usize, 1usize), (1, 2), (2, 1), (2, 2), (3, 2)] {
        let sphere_c = Arc::clone(&sphere);
        let ranks = ProcessGrid::run_simulated(p_g, p_b, move |grid| {
            let id = KsId { k: 0, spin: 0 };
            let g_map = GMap::partition(&[(id, Arc::clone(&sphere_c))], &grid)?;
            let band_map = BandMap::block_cyclic(&n_bands, &grid, 1, false)?;
            Ok(RankLayout {
                rank_g: grid.rank_g(),
                rank_b: grid.rank_b(),
                g_local: g_map.local_slot(id)?.to_vec(),
                g_owner: g_map.owner_slot(id)?.to_vec(),
                band_global: band_map
                    .global_slot(0)
                    .iter()
                    .map(|entry| (entry.owner, entry.locked))
                    .collect(),
                band_local: band_map.local_slot(0).to_vec(),
            })
        })
        .unwrap();
        assert_eq!(ranks.len(), p_g * p_b);
        let owner = &ranks[0].g_owner;
        let band_global = &ranks[0].band_global;
        for rank in &ranks {
            assert_eq!(
                &rank.g_owner, owner,
                "G owner table must match on all ranks"
            );
            assert_eq!(
                &rank.band_global, band_global,
                "band table must match on all ranks"
            );
            assert!(rank.g_local.windows(2).all(|w| w[0] < w[1]));
            assert!(rank.band_local.windows(2).all(|w| w[0] < w[1]));
            for &global in &rank.g_local {
                assert_eq!(owner[global], rank.rank_g);
            }
            for &global in &rank.band_local {
                assert_eq!(band_global[global].0, rank.rank_b);
            }
            for &g in &rank.g_local {
                assert!(g < sphere.len());
            }
            for &b in &rank.band_local {
                assert!(b < 5);
            }
        }
        // Every G owned once, same local list for ranks with the same rank_g.
        let mut union_g = Vec::new();
        for rank_g in 0..p_g {
            let lists: Vec<&Vec<usize>> = ranks
                .iter()
                .filter(|rank| rank.rank_g == rank_g)
                .map(|rank| &rank.g_local)
                .collect();
            for list in &lists[1..] {
                assert_eq!(*list, lists[0]);
            }
            union_g.extend_from_slice(lists[0]);
        }
        union_g.sort_unstable();
        assert_eq!(union_g, (0..sphere.len()).collect::<Vec<_>>());
        let g0 = sphere.g0_index().unwrap();
        assert_eq!(
            union_g.iter().filter(|&&g| g == g0).count(),
            1,
            "G = 0 is owned once"
        );
        // Every band owned once; same local list for ranks with the same rank_b.
        let mut union_b = Vec::new();
        for rank_b in 0..p_b {
            let lists: Vec<&Vec<usize>> = ranks
                .iter()
                .filter(|rank| rank.rank_b == rank_b)
                .map(|rank| &rank.band_local)
                .collect();
            for list in &lists[1..] {
                assert_eq!(*list, lists[0]);
            }
            union_b.extend_from_slice(lists[0]);
        }
        union_b.sort_unstable();
        assert_eq!(union_b, (0..5).collect::<Vec<_>>());
        if p_g == 1 && p_b == 1 {
            assert_eq!(ranks[0].g_local, (0..sphere.len()).collect::<Vec<_>>());
            assert!(ranks[0].g_owner.iter().all(|&owner| owner == 0));
            assert_eq!(ranks[0].band_local, vec![0, 1, 2, 3, 4]);
            assert!(ranks[0].band_global.iter().all(|&(owner, _)| owner == 0));
        }
    }
}

#[test]
fn uneven_and_empty_parts_are_allowed() {
    let cell = cubic_cell(4.0);
    // Cutoff 0 gives only G = 0.
    let sphere = Arc::new(Sphere::new([0.0, 0.0, 0.0], 0.0, GSphere::Full, &cell).unwrap());
    assert_eq!(sphere.len(), 1);
    let ranks = ProcessGrid::run_simulated(4, 3, move |grid| {
        let id = KsId { k: 0, spin: 0 };
        let g_map = GMap::partition(&[(id, Arc::clone(&sphere))], &grid)?;
        let band_map = BandMap::block_cyclic(&[1usize], &grid, 1, false)?;
        Ok((
            grid.rank_g(),
            grid.rank_b(),
            g_map.local_slot(id)?.len(),
            band_map.local_slot(0).len(),
        ))
    })
    .unwrap();
    let nonempty_g = ranks.iter().filter(|r| r.2 > 0).count();
    let nonempty_b = ranks.iter().filter(|r| r.3 > 0).count();
    assert_eq!(nonempty_g, 3, "one rank_g owns G = 0 on each rank_b");
    assert_eq!(nonempty_b, 4, "one rank_b owns band 0 on each rank_g");
}

#[test]
fn locking_and_compaction_preserve_global_ids() {
    let cell = cubic_cell(4.0);
    let sphere = Arc::new(Sphere::new([0.0, 0.0, 0.0], 0.0, GSphere::Full, &cell).unwrap());
    let slots = vec![KsId { k: 0, spin: 0 }];
    let slots_c = slots.clone();
    let sphere_c = Arc::clone(&sphere);
    let results = ProcessGrid::run_simulated(1, 2, move |grid| {
        let id = KsId { k: 0, spin: 0 };
        let g_map = Arc::new(GMap::partition(&[(id, Arc::clone(&sphere_c))], &grid)?);
        let mut band_map = BandMap::block_cyclic(&[2usize], &grid, 2, false)?;
        band_map.lock(0, 0, true)?;
        band_map.lock(0, 1, true)?;
        let block = WaveBlock::<f64>::zeros(
            slots_c.clone(),
            GSphere::Full,
            1,
            Arc::clone(&grid),
            Arc::clone(&g_map),
            band_map.clone(),
        )?;
        let active = block.n_unlocked(0);
        let local_len = block.band_local(0);
        let dim = block.dim()[0];
        let mut compacted = band_map;
        compacted.compact(0, &[1])?;
        let kept = compacted.local_slot(0).to_vec();
        let locked = compacted
            .global_slot(0)
            .iter()
            .map(|e| e.locked)
            .collect::<Vec<_>>();
        Ok((grid.rank_b(), active, local_len, dim, kept, locked))
    })
    .unwrap();
    let rank0 = results.iter().find(|r| r.0 == 0).unwrap();
    let rank1 = results.iter().find(|r| r.0 == 1).unwrap();
    assert_eq!(
        rank0.1, 0,
        "locking all owned bands leaves zero active bands"
    );
    assert_eq!(rank0.2, 2);
    assert_eq!(rank1.2, 0);
    assert_eq!(rank0.3, 1);
    assert_eq!(rank0.4, vec![1], "compaction keeps global id 1");
    assert_eq!(rank0.5, vec![true, true]);
}

#[test]
fn gamma_pairs_and_spinor_rejections() {
    let cell = cubic_cell(4.0);
    let gamma = Arc::new(Sphere::new([0.0, 0.0, 0.0], 2.0, GSphere::RealGamma, &cell).unwrap());
    let slots = vec![KsId { k: 0, spin: 0 }];
    let gamma_c = Arc::clone(&gamma);
    let results = ProcessGrid::run_simulated(1, 2, move |grid| {
        let id = KsId { k: 0, spin: 0 };
        let g_map = Arc::new(GMap::partition(&[(id, Arc::clone(&gamma_c))], &grid)?);
        let band_map = BandMap::block_cyclic(&[3usize], &grid, 2, true)?;
        let entries = band_map
            .global_slot(0)
            .iter()
            .map(|e| e.owner)
            .collect::<Vec<_>>();
        let local = band_map.local_slot(0).to_vec();
        let block = WaveBlock::<f64>::zeros(
            vec![id],
            GSphere::RealGamma,
            1,
            Arc::clone(&grid),
            Arc::clone(&g_map),
            band_map,
        )?;
        Ok((grid.rank_b(), entries, local, block.dim()[0]))
    })
    .unwrap();
    assert_eq!(results[0].1[0], results[0].1[1], "pair stays in one column");
    assert_ne!(results[0].1[2], results[0].1[0], "odd last band is alone");
    assert_eq!(results[0].3, 2 * gamma.len() - 1);

    // Odd block_size with gamma_pairs is rejected.
    ProcessGrid::run_simulated(1, 1, |grid| {
        let err = BandMap::block_cyclic(&[3usize], &grid, 1, true).unwrap_err();
        assert!(matches!(
            err,
            PlanewaveError::OddBlockSizeWithGammaPairs { .. }
        ));
        Ok(())
    })
    .unwrap();

    // Spinor + RealGamma rejected by WaveBlock.
    let slots_a = slots.clone();
    ProcessGrid::run_simulated(1, 1, move |grid| {
        let id = KsId { k: 0, spin: 0 };
        let g_map = Arc::new(GMap::partition(&[(id, Arc::clone(&gamma))], &grid)?);
        let band_map = BandMap::block_cyclic(&[3usize], &grid, 2, true)?;
        let err = WaveBlock::<f64>::zeros(
            slots_a.clone(),
            GSphere::RealGamma,
            2,
            Arc::clone(&grid),
            g_map,
            band_map,
        )
        .unwrap_err();
        assert!(matches!(err, PlanewaveError::SpinorRealGamma));
        Ok(())
    })
    .unwrap();

    // Full sphere with gamma_pairs map is rejected by WaveBlock.
    let full = Arc::new(Sphere::new([0.0, 0.0, 0.0], 2.0, GSphere::Full, &cell).unwrap());
    let slots_b = slots.clone();
    ProcessGrid::run_simulated(1, 1, move |grid| {
        let id = KsId { k: 0, spin: 0 };
        let g_map = Arc::new(GMap::partition(&[(id, Arc::clone(&full))], &grid)?);
        let band_map = BandMap::block_cyclic(&[2usize], &grid, 2, true)?;
        let err = WaveBlock::<f64>::zeros(
            slots_b.clone(),
            GSphere::Full,
            1,
            Arc::clone(&grid),
            g_map,
            band_map,
        )
        .unwrap_err();
        assert!(matches!(err, PlanewaveError::IncompatibleBlocks { .. }));
        Ok(())
    })
    .unwrap();
}

#[test]
fn coarse_difference_rule_at_nonzero_k_and_s2_in_place_changes() {
    let cell = cubic_cell(4.0);
    // Reviewer example: cubic a = 4, k = (1/2, 0, 0), 4 Ha retains G0 in
    // {-2, ..., 1}, largest difference 3; N = 7 is therefore valid.
    let shifted = Arc::new(Sphere::new([0.5, 0.0, 0.0], 4.0, GSphere::Full, &cell).unwrap());
    let g0: Vec<i32> = shifted.g_vecs().iter().map(|g| g[0]).collect();
    assert_eq!(*g0.iter().min().unwrap(), -2);
    assert_eq!(*g0.iter().max().unwrap(), 1);
    let box7 = FftBox::new([7, 7, 7]).unwrap();
    let map = SphereBoxMap::coarse(Arc::clone(&shifted), box7).unwrap();
    assert_eq!(map.box_indices().len(), shifted.len());
    let err =
        SphereBoxMap::coarse(Arc::clone(&shifted), FftBox::new([6, 7, 7]).unwrap()).unwrap_err();
    assert!(matches!(err, PlanewaveError::BoxTooSmall { axis: 0, .. }));

    // S2: fixed capacity, in-place band map/width changes, slot removal, and
    // BandMap append/unlock.
    let sphere = Arc::new(Sphere::new([0.0, 0.0, 0.0], 2.0, GSphere::Full, &cell).unwrap());
    let slots = vec![KsId { k: 0, spin: 0 }, KsId { k: 1, spin: 0 }];
    let slots_c = slots.clone();
    let sphere_c = Arc::clone(&sphere);
    let results = ProcessGrid::run_simulated(1, 2, move |grid| {
        let entries = vec![
            (KsId { k: 0, spin: 0 }, Arc::clone(&sphere_c)),
            (KsId { k: 1, spin: 0 }, Arc::clone(&sphere_c)),
        ];
        let g_map = Arc::new(GMap::partition(&entries, &grid)?);
        let band_map = BandMap::block_cyclic(&[2usize, 2usize], &grid, 1, false)?;
        let capacity = 4usize;
        let n_g = g_map.local_slot(KsId { k: 0, spin: 0 })?.len();
        let zero = tenferro_tensor::Complex64::new(0.0, 0.0);
        let data = tenferro_tensor::TypedTensor::from_vec_col_major(
            [n_g, 1, capacity, 2],
            vec![zero; n_g * capacity * 2],
        )
        .unwrap();
        let mut block = WaveBlock::<f64>::from_data(
            data,
            slots_c.clone(),
            GSphere::Full,
            1,
            Arc::clone(&grid),
            Arc::clone(&g_map),
            band_map,
        )?;
        let shape_before = block.data().shape().to_vec();
        let stride = n_g * capacity;
        for slot in 0..2 {
            for k in 0..stride {
                block.data_mut()[slot * stride + k] =
                    tenferro_tensor::Complex64::new((slot * stride + k) as f64 + 1.0, 0.25);
            }
        }
        // Grow the map with two appended columns on the second slot, lock one
        // local band of slot 1 on each band rank, and check that n_band counts
        // locked columns while n_unlocked does not.
        let mut grown = block.band_owner().clone();
        grown.append(1, 2)?;
        grown.lock(1, 0, true)?;
        grown.lock(1, 1, true)?;
        block.set_band_map(grown)?;
        let widths = block.n_band().to_vec();
        let unlocked_with_locks = (block.n_unlocked(0), block.n_unlocked(1));
        let mut unlocked = block.band_owner().clone();
        unlocked.unlock(1, 0)?;
        unlocked.unlock(1, 1)?;
        block.set_band_map(unlocked)?;
        let unlocked_after_grow = (block.n_unlocked(0), block.n_unlocked(1));
        // A map exceeding the fixed capacity is rejected without changing data.
        let mut too_wide = block.band_owner().clone();
        too_wide.append(0, 2 * capacity + 1)?;
        let err = block.set_band_map(too_wide).unwrap_err();
        assert!(matches!(err, PlanewaveError::BandCapacityExceeded { .. }));
        // Checked width change keeps the prefix of the local list.
        let old_len = block.band_local(1);
        if old_len > 0 {
            block.set_band_width(1, old_len - 1)?;
        }
        let width_after = block.band_local(1);
        let err = block.set_band_width(0, capacity + 1).unwrap_err();
        assert!(matches!(err, PlanewaveError::BandCapacityExceeded { .. }));
        let shape_after_map = block.data().shape().to_vec();
        // In-place slot removal shifts the remaining slot data and keeps capacity.
        let expected_remaining = block.data_slice()[stride..2 * stride].to_vec();
        block.remove_slot(0)?;
        let shape_after_remove = block.data().shape().to_vec();
        assert_eq!(
            block.data_slice(),
            expected_remaining.as_slice(),
            "slot removal keeps the remaining slot data"
        );
        let remaining = block.slots().to_vec();
        let err = block.remove_slot(3).unwrap_err();
        assert!(matches!(err, PlanewaveError::InvalidSlot { .. }));
        Ok((
            grid.rank_b(),
            capacity,
            shape_before,
            shape_after_map,
            shape_after_remove,
            widths,
            unlocked_after_grow,
            width_after,
            remaining,
            unlocked_with_locks,
        ))
    })
    .unwrap();
    for rank in &results {
        assert_eq!(rank.2, rank.3, "band map change keeps the data shape");
        assert_eq!(rank.2[2], rank.1, "fixed band capacity");
        assert_eq!(rank.4[2], rank.1, "removal keeps the fixed capacity");
        assert_eq!(rank.4[3], 1);
        assert_eq!(rank.8, vec![KsId { k: 1, spin: 0 }]);
        assert_eq!(rank.5, vec![1, 2], "n_band counts locked local bands");
        assert_eq!(
            rank.9,
            (1, 1),
            "n_unlocked excludes the locked local band of each rank"
        );
    }
    // block_size 1 over P_b 2 gives even ids to rank 0 and odd ids to rank 1.
    let r0 = results.iter().find(|r| r.0 == 0).unwrap();
    let r1 = results.iter().find(|r| r.0 == 1).unwrap();
    assert_eq!(r0.5, vec![1, 2], "rank 0 owns even band ids 0 and 2");
    assert_eq!(r1.5, vec![1, 2], "rank 1 owns odd band ids 1 and 3");
    assert_eq!(r0.6, (1, 2));
    assert_eq!(r1.6, (1, 2), "unlock releases the lock");
    assert_eq!(r0.7, 1, "width change truncates slot 1 to one column");
    assert_eq!(r1.7, 1);
}

#[test]
fn simulated_ranks_cover_skewed_gamma_half_and_spinor_blocks() {
    let skewed =
        Arc::new(Sphere::new([0.1, -0.2, 0.3], 1.5, GSphere::Full, &skewed_cell()).unwrap());
    let skewed_c = Arc::clone(&skewed);
    let skewed_ranks = ProcessGrid::run_simulated(2, 2, move |grid| {
        let id = KsId { k: 0, spin: 0 };
        let g_map = GMap::partition(&[(id, Arc::clone(&skewed_c))], &grid)?;
        let band_map = BandMap::block_cyclic(&[5usize], &grid, 2, false)?;
        let block = WaveBlock::<f64>::zeros(
            vec![id],
            GSphere::Full,
            1,
            Arc::clone(&grid),
            Arc::new(g_map.clone()),
            band_map,
        )?;
        Ok((
            grid.rank_g(),
            grid.rank_b(),
            g_map.owner_slot(id)?.to_vec(),
            g_map.local_slot(id)?.to_vec(),
            block.n_band()[0],
            block.dim()[0],
            block.band_local(0),
            block.band_owner().local_slot(0).to_vec(),
        ))
    })
    .unwrap();
    let owner = &skewed_ranks[0].2;
    for rank in &skewed_ranks {
        assert_eq!(&rank.2, owner, "skewed G owner table agrees on all ranks");
        assert_eq!(rank.5, skewed.len());
        assert_eq!(rank.4, rank.6);
        for &g in &rank.3 {
            assert_eq!(owner[g], rank.0);
        }
    }
    let mut all_g = Vec::new();
    for rank_g in 0..2 {
        let list = skewed_ranks
            .iter()
            .find(|r| r.0 == rank_g && r.1 == 0)
            .unwrap()
            .3
            .clone();
        all_g.extend(list);
    }
    all_g.sort_unstable();
    assert_eq!(all_g, (0..skewed.len()).collect::<Vec<_>>());
    // Band ownership union over rank_b, independent of rank_g.
    let mut all_b = Vec::new();
    for rank_b in 0..2 {
        let local = &skewed_ranks
            .iter()
            .find(|r| r.0 == 0 && r.1 == rank_b)
            .unwrap()
            .7;
        all_b.extend(local.iter().copied());
    }
    all_b.sort_unstable();
    assert_eq!(all_b, (0..5).collect::<Vec<_>>());

    // Gamma half sphere with P_G = 3 > 1 and P_b = 2.
    let cell = cubic_cell(4.0);
    let gamma = Arc::new(Sphere::new([0.0, 0.0, 0.0], 2.0, GSphere::RealGamma, &cell).unwrap());
    let gamma_c = Arc::clone(&gamma);
    let gamma_ranks = ProcessGrid::run_simulated(3, 2, move |grid| {
        let id = KsId { k: 0, spin: 0 };
        let g_map = GMap::partition(&[(id, Arc::clone(&gamma_c))], &grid)?;
        let band_map = BandMap::block_cyclic(&[5usize], &grid, 2, true)?;
        let block = WaveBlock::<f64>::zeros(
            vec![id],
            GSphere::RealGamma,
            1,
            Arc::clone(&grid),
            Arc::new(g_map.clone()),
            band_map.clone(),
        )?;
        Ok((
            grid.rank_g(),
            grid.rank_b(),
            g_map.owner_slot(id)?.to_vec(),
            g_map.local_slot(id)?.to_vec(),
            band_map
                .global_slot(0)
                .iter()
                .map(|e| e.owner)
                .collect::<Vec<_>>(),
            block.dim()[0],
            block.n_band()[0],
            block.band_capacity(),
        ))
    })
    .unwrap();
    let owner = &gamma_ranks[0].2;
    for rank in &gamma_ranks {
        assert_eq!(&rank.2, owner);
        assert_eq!(rank.5, 2 * gamma.len() - 1);
        assert_eq!(rank.6, rank.7);
        assert_eq!(rank.4[0], rank.4[1], "Gamma pair stays in one column");
        assert_ne!(rank.4[2], rank.4[0], "odd last band is alone");
    }
    let g0 = gamma.g0_index().unwrap();
    let g0_owners: Vec<usize> = gamma_ranks
        .iter()
        .filter(|r| r.1 == 0)
        .map(|r| r.2[g0])
        .collect();
    assert_eq!(g0_owners.len(), 3);
    let owned_once = gamma_ranks
        .iter()
        .filter(|r| r.1 == 0 && r.2[g0] == r.0)
        .count();
    assert_eq!(owned_once, 1, "G = 0 is owned by exactly one G rank");

    // Spinor block on a divided grid.
    let full = Arc::new(Sphere::new([0.0, 0.0, 0.0], 2.0, GSphere::Full, &cell).unwrap());
    let full_c = Arc::clone(&full);
    let spin_ranks = ProcessGrid::run_simulated(2, 2, move |grid| {
        let id = KsId { k: 0, spin: 0 };
        let g_map = Arc::new(GMap::partition(&[(id, Arc::clone(&full_c))], &grid)?);
        let band_map = BandMap::block_cyclic(&[4usize], &grid, 1, false)?;
        let block = WaveBlock::<f64>::zeros(
            vec![id],
            GSphere::Full,
            2,
            Arc::clone(&grid),
            Arc::clone(&g_map),
            band_map,
        )?;
        Ok((
            grid.rank_g(),
            grid.rank_b(),
            block.spinor(),
            block.dim()[0],
            block.n_g()[0],
            g_map.local_slot(id)?.len(),
            block.data().shape().to_vec(),
            block.band_local(0),
        ))
    })
    .unwrap();
    for rank in &spin_ranks {
        assert_eq!(rank.2, 2);
        assert_eq!(rank.3, full.len() * 2);
        assert_eq!(rank.4, rank.5);
        assert_eq!(rank.6, vec![rank.5, 2, rank.7, 1]);
    }
}
