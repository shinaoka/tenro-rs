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
            let g_map = GMap::partition(&[Arc::clone(&sphere_c)], &grid)?;
            let band_map = BandMap::block_cyclic(&n_bands, &grid, 1, false)?;
            Ok(RankLayout {
                rank_g: grid.rank_g(),
                rank_b: grid.rank_b(),
                g_local: g_map.local_slot(0).to_vec(),
                g_owner: g_map.owner_slot(0).to_vec(),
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
        let g_map = GMap::partition(&[Arc::clone(&sphere)], &grid)?;
        let band_map = BandMap::block_cyclic(&[1usize], &grid, 1, false)?;
        Ok((
            grid.rank_g(),
            grid.rank_b(),
            g_map.local_slot(0).len(),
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
        let g_map = Arc::new(GMap::partition(&[Arc::clone(&sphere_c)], &grid)?);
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
        let active = block.n_band()[0];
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
        let g_map = Arc::new(GMap::partition(&[Arc::clone(&gamma_c)], &grid)?);
        let band_map = BandMap::block_cyclic(&[3usize], &grid, 2, true)?;
        let entries = band_map
            .global_slot(0)
            .iter()
            .map(|e| e.owner)
            .collect::<Vec<_>>();
        let local = band_map.local_slot(0).to_vec();
        let block = WaveBlock::<f64>::zeros(
            vec![KsId { k: 0, spin: 0 }],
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
        let g_map = Arc::new(GMap::partition(&[Arc::clone(&gamma)], &grid)?);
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
        let g_map = Arc::new(GMap::partition(&[Arc::clone(&full)], &grid)?);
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
