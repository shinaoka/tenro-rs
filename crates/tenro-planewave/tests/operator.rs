mod common;

use std::sync::Arc;

use common::{cubic_cell, random_complex};
use tenferro_cpu::CpuEngine;
use tenferro_tensor::{Complex64, TypedTensor};
use tenro_atomdata::Species;
use tenro_atomdata::bessel::extended_q_max;
use tenro_atomdata::synthetic;
use tenro_crystal::{Atom, Cell};
use tenro_planewave::atoms::{ProjectorChunkSource, ProjectorTable};
use tenro_planewave::{
    BandMap, BlockOperator, FftBox, GMap, GSphere, KsId, PlaneWaveOperator, PlanewaveError,
    ProcessGrid, Sphere, SphereBoxMap, WaveBlock,
};

fn cell_with_atoms(lattice: [[f64; 3]; 3], atoms: &[([f64; 3], usize)]) -> Cell {
    Cell::new(
        lattice,
        atoms
            .iter()
            .map(|&(position, species)| Atom::new(position, species).unwrap())
            .collect(),
    )
    .unwrap()
}

fn species_basis(species: &Species) -> usize {
    species
        .projectors
        .iter()
        .map(|channel| 2 * channel.l + 1)
        .sum()
}

fn tensor_from_parts(shape: &[usize], data: &[f64]) -> TypedTensor<f64> {
    TypedTensor::from_vec_col_major(shape, data.to_vec()).unwrap()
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

fn hermitian_blocks(rows: &[usize], seed: u64) -> Vec<Vec<Complex64>> {
    let mut rng = seed;
    let mut out = Vec::new();
    for &n in rows {
        let mut raw = vec![Complex64::new(0.0, 0.0); n * n];
        for value in &mut raw {
            *value = random_complex(&mut rng);
        }
        let mut d = vec![Complex64::new(0.0, 0.0); n * n];
        for col in 0..n {
            for row in 0..n {
                let a = raw[row + n * col];
                let b = raw[col + n * row].conj();
                d[row + n * col] = (a + b) * 0.5;
            }
        }
        out.push(d);
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn dense_h_slot(
    cell: &Cell,
    table: &ProjectorTable,
    id: KsId,
    sphere: &Arc<Sphere>,
    potential_modes: &[([i32; 3], Complex64)],
    potential_c0: f64,
    potential4: Option<&[TypedTensor<f64>; 4]>,
    d_blocks: &[Vec<Complex64>],
    spinor: usize,
) -> Vec<Complex64> {
    let n_g = sphere.len();
    let dim = n_g * spinor;
    let mut h = vec![Complex64::new(0.0, 0.0); dim * dim];
    let reciprocal = *cell.reciprocal();
    let k_frac = sphere.k_frac();
    let ts = table
        .slots()
        .iter()
        .position(|slot| *slot == id)
        .expect("slot in table");
    for (gi, &g) in sphere.g_vecs().iter().enumerate() {
        let q_frac = [
            k_frac[0] + f64::from(g[0]),
            k_frac[1] + f64::from(g[1]),
            k_frac[2] + f64::from(g[2]),
        ];
        let q_cart = [
            q_frac[0] * reciprocal[0][0]
                + q_frac[1] * reciprocal[1][0]
                + q_frac[2] * reciprocal[2][0],
            q_frac[0] * reciprocal[0][1]
                + q_frac[1] * reciprocal[1][1]
                + q_frac[2] * reciprocal[2][1],
            q_frac[0] * reciprocal[0][2]
                + q_frac[1] * reciprocal[1][2]
                + q_frac[2] * reciprocal[2][2],
        ];
        let kinetic = 0.5 * (q_cart[0] * q_cart[0] + q_cart[1] * q_cart[1] + q_cart[2] * q_cart[2]);
        for sa in 0..spinor {
            let row = gi + n_g * sa;
            h[row + dim * row] += Complex64::new(kinetic, 0.0);
        }
        for (gj, &gp) in sphere.g_vecs().iter().enumerate() {
            if potential4.is_none() {
                let q = [g[0] - gp[0], g[1] - gp[1], g[2] - gp[2]];
                let v = mode_coeff(potential_c0, potential_modes, q);
                for sa in 0..spinor {
                    let row = gi + n_g * sa;
                    let col = gj + n_g * sa;
                    h[row + dim * col] += v;
                }
            }
        }
    }
    if let Some(fields) = potential4 {
        // fields are already real-space component tensors; direct Fourier sums
        // on the coarse box give their matrix elements.
        let shape = fields[0].shape();
        let box_len = shape[0] * shape[1] * shape[2];
        let fdata: Vec<&[f64]> = fields
            .iter()
            .map(|field| field.as_slice().unwrap())
            .collect();
        let dft = |comp: usize, q: [i32; 3]| -> Complex64 {
            let [m0, m1, m2] = [shape[0], shape[1], shape[2]];
            let mut sum = Complex64::new(0.0, 0.0);
            for i2 in 0..m2 {
                for i1 in 0..m1 {
                    for i0 in 0..m0 {
                        let phase = -2.0
                            * std::f64::consts::PI
                            * (f64::from(q[0]) * i0 as f64 / m0 as f64
                                + f64::from(q[1]) * i1 as f64 / m1 as f64
                                + f64::from(q[2]) * i2 as f64 / m2 as f64);
                        let (sin, cos) = phase.sin_cos();
                        let flat = i0 + m0 * (i1 + m1 * i2);
                        sum += fdata[comp][flat] * Complex64::new(cos, sin);
                    }
                }
            }
            sum / box_len as f64
        };
        for (gi, &g) in sphere.g_vecs().iter().enumerate() {
            for (gj, &gp) in sphere.g_vecs().iter().enumerate() {
                let q = [g[0] - gp[0], g[1] - gp[1], g[2] - gp[2]];
                let v0 = dft(0, q);
                let vx = dft(1, q);
                let vy = dft(2, q);
                let vz = dft(3, q);
                let blocks = [
                    [v0 + vz, vx - Complex64::new(0.0, 1.0) * vy],
                    [vx + Complex64::new(0.0, 1.0) * vy, v0 - vz],
                ];
                for (sa, row_blocks) in blocks.iter().enumerate() {
                    for (sb, &block) in row_blocks.iter().enumerate() {
                        let row = gi + n_g * sa;
                        let col = gj + n_g * sb;
                        h[row + dim * col] += block;
                    }
                }
            }
        }
    }

    // Nonlocal B D B^H.
    let mut source = table.chunks();
    while let Some(chunk) = source.next_chunk().unwrap() {
        let slice = chunk.slot_slice(ts).unwrap();
        let g_max_chunk = chunk.g_max();
        let mut col_offset = 0usize;
        for (local_atom, &n_basis) in chunk.atom_basis().iter().enumerate() {
            let atom = chunk.atom_start() + local_atom;
            let rows = n_basis * spinor;
            let d = &d_blocks[atom];
            for i in 0..n_g {
                for j in 0..n_g {
                    for sa in 0..spinor {
                        for sb in 0..spinor {
                            let mut sum = Complex64::new(0.0, 0.0);
                            for p in 0..n_basis {
                                let bi = slice[i + g_max_chunk * (col_offset + p)];
                                for q in 0..n_basis {
                                    let bj = slice[j + g_max_chunk * (col_offset + q)];
                                    let di = (p + n_basis * sa) + rows * (q + n_basis * sb);
                                    sum += bi * d[di] * bj.conj();
                                }
                            }
                            let row = i + n_g * sa;
                            let col = j + n_g * sb;
                            h[row + dim * col] += sum;
                        }
                    }
                }
            }
            col_offset += n_basis;
        }
    }
    h
}

#[allow(clippy::too_many_arguments)]
fn build_block(
    spheres: &[Arc<Sphere>],
    slots: &[KsId],
    grid: &Arc<ProcessGrid>,
    g_map: &Arc<GMap>,
    band_map: &BandMap,
    spinor: usize,
    pad_g: usize,
    pad_band: usize,
    seed: u64,
    fill_nan: bool,
) -> WaveBlock<f64> {
    let mut g_max = 0usize;
    let mut band_max = 0usize;
    for (slot, id) in slots.iter().enumerate() {
        g_max = g_max.max(g_map.local_slot(*id).unwrap().len());
        band_max = band_max.max(band_map.local_slot(slot).len());
    }
    let _ = spheres;
    g_max += pad_g;
    band_max += pad_band;
    let nan = Complex64::new(f64::NAN, f64::NAN);
    let mut data = vec![
        if fill_nan {
            nan
        } else {
            Complex64::new(0.0, 0.0)
        };
        g_max * spinor * band_max * slots.len()
    ];
    let mut rng = seed;
    for (slot, id) in slots.iter().enumerate() {
        let local_g = g_map.local_slot(*id).unwrap();
        let n_bands = band_map.local_slot(slot).len();
        for band in 0..n_bands {
            for sa in 0..spinor {
                for row in 0..local_g.len() {
                    let idx = row + g_max * (sa + spinor * (band + band_max * slot));
                    data[idx] = random_complex(&mut rng);
                }
            }
        }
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

fn max_abs_complex(values: &[Complex64]) -> f64 {
    values
        .iter()
        .map(|value| value.re.hypot(value.im))
        .fold(0.0, f64::max)
}

fn assert_complex_close(actual: &[Complex64], expected: &[Complex64], what: &str) {
    let scale = max_abs_complex(expected).max(1.0);
    let tol = 1.0e-9 * scale;
    for (index, (a, b)) in actual.iter().zip(expected).enumerate() {
        let diff = (a.re - b.re).hypot(a.im - b.im);
        assert!(
            diff <= tol,
            "{what}: mismatch at {index}: {a:?} vs {b:?}, diff {diff:e} > {tol:e}"
        );
    }
}

struct Setup {
    cell: Cell,
    species: Species,
    coarse: FftBox,
    slots: Vec<KsId>,
    spheres: Vec<Arc<Sphere>>,
    entries: Vec<(KsId, Arc<Sphere>)>,
    grid: Arc<ProcessGrid>,
    g_map: Arc<GMap>,
    maps: Vec<(KsId, Arc<SphereBoxMap>)>,
    table: ProjectorTable,
    band_map: BandMap,
    basis: usize,
    atoms: usize,
}

fn setup(n_bands: &[usize], spinor: usize) -> Setup {
    let species = synthetic::norm_conserving().unwrap();
    let cell = cell_with_atoms(
        [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        &[([0.0, 0.0, 0.0], 0), ([0.25, 0.25, 0.25], 0)],
    );
    let coarse = FftBox::new([10, 8, 12]).unwrap();
    let slots = vec![KsId { k: 0, spin: 0 }, KsId { k: 1, spin: 0 }];
    let spheres = vec![
        Arc::new(Sphere::new([0.0, 0.0, 0.0], 1.2, GSphere::Full, &cell).unwrap()),
        Arc::new(Sphere::new([0.1, -0.2, 0.15], 1.2, GSphere::Full, &cell).unwrap()),
    ];
    let entries = vec![
        (slots[0], Arc::clone(&spheres[0])),
        (slots[1], Arc::clone(&spheres[1])),
    ];
    let grid = ProcessGrid::serial();
    let g_map = Arc::new(GMap::partition(&entries, &grid).unwrap());
    let maps = vec![
        (
            slots[0],
            Arc::new(SphereBoxMap::coarse(Arc::clone(&spheres[0]), coarse).unwrap()),
        ),
        (
            slots[1],
            Arc::new(SphereBoxMap::coarse(Arc::clone(&spheres[1]), coarse).unwrap()),
        ),
    ];
    let table = ProjectorTable::new(
        &cell,
        std::slice::from_ref(&species),
        Arc::clone(&grid),
        Arc::clone(&g_map),
        &entries,
        1,
        4.0,
    )
    .unwrap();
    let band_map = BandMap::block_cyclic(n_bands, &grid, 1, false).unwrap();
    let basis = species_basis(&species);
    let atoms = cell.atoms().len();
    let _ = spinor;
    Setup {
        cell,
        species,
        coarse,
        slots,
        spheres,
        entries,
        grid,
        g_map,
        maps,
        table,
        band_map,
        basis,
        atoms,
    }
}

fn build_operator(
    setup: &Setup,
    potential: TypedTensor<f64>,
    d_blocks: Vec<Vec<Complex64>>,
    spinor: usize,
) -> PlaneWaveOperator<f64> {
    PlaneWaveOperator::new(
        CpuEngine::serial(),
        setup.coarse,
        &setup.cell,
        spinor,
        potential,
        setup.table.clone(),
        setup.maps.clone(),
        d_blocks,
        2,
    )
    .unwrap()
}

#[test]
fn operator_matches_dense_each_term_together_and_is_hermitian() {
    let setup = setup(&[2, 3], 1);
    let modes = vec![
        ([1, 0, 0], Complex64::new(0.4, -0.3)),
        ([0, 1, 0], Complex64::new(-0.2, 0.5)),
        ([0, 0, 1], Complex64::new(0.7, 0.1)),
        ([1, -1, 0], Complex64::new(0.3, 0.6)),
        ([0, 1, -1], Complex64::new(-0.5, 0.2)),
        ([-1, 0, 1], Complex64::new(0.15, -0.25)),
    ];
    let zero_d = vec![vec![Complex64::new(0.0, 0.0); setup.basis * setup.basis]; setup.atoms];
    let d_blocks = hermitian_blocks(&vec![setup.basis; setup.atoms], 0x1234_5678_9abc_def0);

    let psi = build_block(
        &setup.spheres,
        &setup.slots,
        &setup.grid,
        &setup.g_map,
        &setup.band_map,
        1,
        2,
        1,
        11,
        true,
    );
    let g_max = psi.data().shape()[0];
    let band_cap = psi.data().shape()[2];

    let case_names = ["kinetic", "kinetic+local", "kinetic+nonlocal", "all"];
    let mut dense_mats = Vec::new();
    for name in case_names {
        let potential = if name == "kinetic" || name == "kinetic+nonlocal" {
            mode_potential(setup.coarse, 0.0, &[])
        } else {
            mode_potential(setup.coarse, 0.6, &modes)
        };
        let d_blocks = if name == "kinetic" || name == "kinetic+local" {
            zero_d.clone()
        } else {
            d_blocks.clone()
        };
        let mut operator = build_operator(&setup, potential, d_blocks.clone(), 1);
        let mut h = build_block(
            &setup.spheres,
            &setup.slots,
            &setup.grid,
            &setup.g_map,
            &setup.band_map,
            1,
            2,
            1,
            999,
            true,
        );
        let mut s = build_block(
            &setup.spheres,
            &setup.slots,
            &setup.grid,
            &setup.g_map,
            &setup.band_map,
            1,
            2,
            1,
            1001,
            true,
        );
        operator.apply(&psi, &mut h, Some(&mut s)).unwrap();
        // S = 1 image on valid active rows; padding may stay NaN.
        for (slot, id) in setup.slots.iter().enumerate() {
            let n_g = setup.g_map.local_slot(*id).unwrap().len();
            let n_bands = setup.band_map.local_slot(slot).len();
            for band in 0..n_bands {
                for row in 0..n_g {
                    let idx = row + g_max * (band + band_cap * slot);
                    assert_eq!(s.data_slice()[idx], psi.data_slice()[idx], "{name}: S = 1");
                }
            }
        }
        let mut all_actual = Vec::new();
        let mut all_expected = Vec::new();
        for (slot, id) in setup.slots.iter().enumerate() {
            let n_g = setup.spheres[slot].len();
            let dim = n_g;
            let (case_modes, case_c0): (&[([i32; 3], Complex64)], f64) =
                if name == "kinetic" || name == "kinetic+nonlocal" {
                    (&[], 0.0)
                } else {
                    (&modes, 0.6)
                };
            let dense = dense_h_slot(
                &setup.cell,
                &setup.table,
                *id,
                &setup.spheres[slot],
                case_modes,
                case_c0,
                None,
                &d_blocks,
                1,
            );
            // Check Hermiticity of the dense matrix once per case/slot.
            let scale = max_abs_complex(&dense).max(1.0);
            for col in 0..dim {
                for row in 0..dim {
                    let a = dense[row + dim * col];
                    let b = dense[col + dim * row].conj();
                    assert!(
                        (a - b).norm() <= 1.0e-9 * scale,
                        "{name}: dense H not Hermitian at ({row},{col})"
                    );
                }
            }
            if name == "all" {
                dense_mats.push(dense.clone());
            }
            let local_bands = setup.band_map.local_slot(slot);
            for (local_band, &global_band) in local_bands.iter().enumerate() {
                let mut psi_full = vec![Complex64::new(0.0, 0.0); dim];
                let mut h_full = vec![Complex64::new(0.0, 0.0); dim];
                for g in 0..n_g {
                    psi_full[g] = psi.data_slice()[g + g_max * (local_band + band_cap * slot)];
                    h_full[g] = h.data_slice()[g + g_max * (local_band + band_cap * slot)];
                }
                let mut expected = vec![Complex64::new(0.0, 0.0); dim];
                for row in 0..dim {
                    for col in 0..dim {
                        expected[row] += dense[row + dim * col] * psi_full[col];
                    }
                }
                let _ = global_band;
                all_actual.extend_from_slice(&h_full);
                all_expected.extend_from_slice(&expected);
            }
        }
        assert_complex_close(&all_actual, &all_expected, name);
    }

    // Explicitly isolate local and nonlocal contributions from the difference
    // against kinetic-only on the same block.
    let mut kinetic_operator = build_operator(
        &setup,
        mode_potential(setup.coarse, 0.0, &[]),
        zero_d.clone(),
        1,
    );
    let mut kinetic_out = build_block(
        &setup.spheres,
        &setup.slots,
        &setup.grid,
        &setup.g_map,
        &setup.band_map,
        1,
        2,
        1,
        0,
        false,
    );
    kinetic_operator
        .apply(&psi, &mut kinetic_out, None)
        .unwrap();
    let mut local_only =
        build_operator(&setup, mode_potential(setup.coarse, 0.6, &modes), zero_d, 1);
    let mut local_out = build_block(
        &setup.spheres,
        &setup.slots,
        &setup.grid,
        &setup.g_map,
        &setup.band_map,
        1,
        2,
        1,
        0,
        false,
    );
    local_only.apply(&psi, &mut local_out, None).unwrap();
    let mut nonlocal_only =
        build_operator(&setup, mode_potential(setup.coarse, 0.0, &[]), d_blocks, 1);
    let mut nonlocal_out = build_block(
        &setup.spheres,
        &setup.slots,
        &setup.grid,
        &setup.g_map,
        &setup.band_map,
        1,
        2,
        1,
        0,
        false,
    );
    nonlocal_only.apply(&psi, &mut nonlocal_out, None).unwrap();
    let max_local = (0..local_out.data_slice().len())
        .map(|i| (local_out.data_slice()[i] - kinetic_out.data_slice()[i]).norm())
        .fold(0.0f64, f64::max);
    let max_nonlocal = (0..nonlocal_out.data_slice().len())
        .map(|i| (nonlocal_out.data_slice()[i] - kinetic_out.data_slice()[i]).norm())
        .fold(0.0f64, f64::max);
    assert!(max_local > 1.0e-6, "local term must be nonzero");
    assert!(max_nonlocal > 1.0e-6, "nonlocal term must be nonzero");

    // Hermitian bilinear form of the full operator on two random blocks.
    let a = build_block(
        &setup.spheres,
        &setup.slots,
        &setup.grid,
        &setup.g_map,
        &setup.band_map,
        1,
        0,
        0,
        21,
        false,
    );
    let b = build_block(
        &setup.spheres,
        &setup.slots,
        &setup.grid,
        &setup.g_map,
        &setup.band_map,
        1,
        0,
        0,
        22,
        false,
    );
    let full = build_operator(
        &setup,
        mode_potential(setup.coarse, 0.6, &modes),
        hermitian_blocks(&vec![setup.basis; setup.atoms], 0x1234_5678_9abc_def0),
        1,
    );
    let mut full_mut = full;
    let mut ha = WaveBlock::zeros(
        setup.slots.clone(),
        GSphere::Full,
        1,
        Arc::clone(&setup.grid),
        Arc::clone(&setup.g_map),
        setup.band_map.clone(),
    )
    .unwrap();
    let mut hb = WaveBlock::zeros(
        setup.slots.clone(),
        GSphere::Full,
        1,
        Arc::clone(&setup.grid),
        Arc::clone(&setup.g_map),
        setup.band_map.clone(),
    )
    .unwrap();
    full_mut.apply(&a, &mut ha, None).unwrap();
    full_mut.apply(&b, &mut hb, None).unwrap();
    let inner = |x: &WaveBlock<f64>, y: &WaveBlock<f64>| -> Complex64 {
        let x_shape = x.data().shape();
        let mut sum = Complex64::new(0.0, 0.0);
        for (slot, id) in setup.slots.iter().enumerate() {
            let n_g = setup.g_map.local_slot(*id).unwrap().len();
            let n_bands = setup.band_map.local_slot(slot).len();
            for band in 0..n_bands {
                for row in 0..n_g {
                    let idx = row + x_shape[0] * (band + x_shape[2] * slot);
                    sum += x.data_slice()[idx].conj() * y.data_slice()[idx];
                }
            }
        }
        sum
    };
    let lhs = inner(&a, &hb);
    let rhs = inner(&b, &ha).conj();
    assert!(
        (lhs - rhs).norm() <= 1.0e-9 * lhs.norm().max(1.0),
        "operator not Hermitian: {lhs:?} vs {rhs:?}"
    );
    let _ = dense_mats;
}

#[test]
fn diagonals_match_dense_slots_padding_and_potential_change() {
    let setup = setup(&[2, 3], 1);
    let modes_a = vec![
        ([1, 0, 0], Complex64::new(0.4, -0.3)),
        ([0, 1, 0], Complex64::new(-0.2, 0.5)),
    ];
    let modes_b = vec![
        ([0, 0, 1], Complex64::new(0.7, 0.1)),
        ([1, 1, 0], Complex64::new(-0.35, 0.25)),
    ];
    let d_blocks = hermitian_blocks(&vec![setup.basis; setup.atoms], 0xabcd_ef01_2345_6789);
    let mut operator = build_operator(
        &setup,
        mode_potential(setup.coarse, 0.6, &modes_a),
        d_blocks.clone(),
        1,
    );
    let dense: Vec<Vec<Complex64>> = setup
        .slots
        .iter()
        .enumerate()
        .map(|(slot, id)| {
            dense_h_slot(
                &setup.cell,
                &setup.table,
                *id,
                &setup.spheres[slot],
                &modes_a,
                0.6,
                None,
                &d_blocks,
                1,
            )
        })
        .collect();

    let g_max_buf = setup
        .slots
        .iter()
        .map(|id| setup.g_map.local_slot(*id).unwrap().len())
        .max()
        .unwrap()
        + 2;
    let mut h_diag = TypedTensor::from_vec_col_major(
        [g_max_buf, 1, setup.slots.len()],
        vec![f64::NAN; g_max_buf * setup.slots.len()],
    )
    .unwrap();
    let mut s_diag = TypedTensor::from_vec_col_major(
        [g_max_buf, 1, setup.slots.len()],
        vec![f64::NAN; g_max_buf * setup.slots.len()],
    )
    .unwrap();
    // Request the slots in reverse order to prove identity lookup.
    let requested = [setup.slots[1], setup.slots[0]];
    operator
        .diagonals(&requested, &mut h_diag, Some(&mut s_diag))
        .unwrap();
    let h_data = h_diag.as_slice().unwrap();
    let s_data = s_diag.as_slice().unwrap();
    for (slot_pos, id) in requested.iter().enumerate() {
        let original_slot = setup.slots.iter().position(|slot| slot == id).unwrap();
        let n_g = setup.g_map.local_slot(*id).unwrap().len();
        let dim = setup.spheres[original_slot].len();
        let mat = &dense[original_slot];
        for row in 0..n_g {
            let expected = mat[row + dim * row].re;
            let actual = h_data[row + g_max_buf * slot_pos];
            assert!(
                (actual - expected).abs() <= 1.0e-9 * expected.abs().max(1.0),
                "diagonal mismatch slot {id:?} row {row}: {actual} vs {expected}"
            );
            assert_eq!(s_data[row + g_max_buf * slot_pos], 1.0);
        }
        for row in n_g..g_max_buf {
            assert!(h_data[row + g_max_buf * slot_pos].is_nan());
            assert!(s_data[row + g_max_buf * slot_pos].is_nan());
        }
    }

    // Changing the potential invalidates the cached diagonals.
    operator
        .set_potential(mode_potential(setup.coarse, -0.3, &modes_b))
        .unwrap();
    let mut h_new = TypedTensor::from_vec_col_major(
        [g_max_buf, 1, setup.slots.len()],
        vec![0.0f64; g_max_buf * setup.slots.len()],
    )
    .unwrap();
    operator.diagonals(&setup.slots, &mut h_new, None).unwrap();
    let h_new_data = h_new.as_slice().unwrap();
    for (slot_pos, id) in setup.slots.iter().enumerate() {
        let n_g = setup.g_map.local_slot(*id).unwrap().len();
        let dense_new = dense_h_slot(
            &setup.cell,
            &setup.table,
            *id,
            &setup.spheres[slot_pos],
            &modes_b,
            -0.3,
            None,
            &d_blocks,
            1,
        );
        let dim = setup.spheres[slot_pos].len();
        for row in 0..n_g {
            let expected = dense_new[row + dim * row].re;
            let actual = h_new_data[row + g_max_buf * slot_pos];
            assert!(
                (actual - expected).abs() <= 1.0e-9 * expected.abs().max(1.0),
                "updated diagonal mismatch slot {id:?} row {row}"
            );
        }
    }
}

#[test]
fn spinor_components_stay_together_with_four_component_potential() {
    let setup = setup(&[2], 2);
    let slots = vec![setup.slots[0]];
    let entries = vec![setup.entries[0].clone()];
    let grid = Arc::clone(&setup.grid);
    let g_map = Arc::new(GMap::partition(&entries, &grid).unwrap());
    let map = setup.maps[0].clone();
    let table = ProjectorTable::new(
        &setup.cell,
        std::slice::from_ref(&setup.species),
        Arc::clone(&grid),
        Arc::clone(&g_map),
        &entries,
        1,
        4.0,
    )
    .unwrap();
    let band_map = BandMap::block_cyclic(&[2], &grid, 1, false).unwrap();
    let d_blocks = hermitian_blocks(&[2 * setup.basis, 2 * setup.basis], 0x5555_aaaa_3333_cccc);
    let modes = vec![
        ([1, 0, 0], Complex64::new(0.3, -0.2)),
        ([0, 1, 0], Complex64::new(-0.1, 0.4)),
    ];
    let v0 = mode_potential(setup.coarse, 0.5, &modes);
    let vx = mode_potential(setup.coarse, 0.2, &modes);
    let vy = mode_potential(setup.coarse, -0.15, &modes);
    let vz = mode_potential(setup.coarse, 0.25, &modes);
    let [n0, n1, n2] = setup.coarse.dims();
    let box_len = setup.coarse.len();
    let mut v_data = vec![0.0f64; box_len * 4];
    for (comp, field) in [&v0, &vx, &vy, &vz].iter().enumerate() {
        v_data[comp * box_len..(comp + 1) * box_len].copy_from_slice(field.as_slice().unwrap());
    }
    let potential = TypedTensor::from_vec_col_major([n0, n1, n2, 4], v_data.clone()).unwrap();
    let operator = PlaneWaveOperator::new(
        CpuEngine::serial(),
        setup.coarse,
        &setup.cell,
        2,
        potential,
        table.clone(),
        vec![setup.maps[0].clone()],
        d_blocks.clone(),
        2,
    )
    .unwrap();
    let _ = map;
    let psi = build_block(
        &[Arc::clone(&setup.spheres[0])],
        &slots,
        &grid,
        &g_map,
        &band_map,
        2,
        2,
        1,
        77,
        true,
    );
    let mut h = build_block(
        &[Arc::clone(&setup.spheres[0])],
        &slots,
        &grid,
        &g_map,
        &band_map,
        2,
        2,
        1,
        78,
        true,
    );
    let mut operator = operator;
    operator.apply(&psi, &mut h, None).unwrap();
    assert_eq!(psi.n_band(), &[2], "spinor must not double band count");

    let dense = dense_h_slot(
        &setup.cell,
        &table,
        slots[0],
        &setup.spheres[0],
        &modes,
        0.5,
        Some(&[v0, vx, vy, vz]),
        &d_blocks,
        2,
    );
    let n_g = setup.spheres[0].len();
    let dim = 2 * n_g;
    let g_max = psi.data().shape()[0];
    let mut actual = Vec::new();
    let mut expected = Vec::new();
    for band in 0..2 {
        let mut psi_full = vec![Complex64::new(0.0, 0.0); dim];
        for sa in 0..2 {
            for g in 0..n_g {
                psi_full[g + n_g * sa] = psi.data_slice()[g + g_max * (sa + 2 * band)];
            }
        }
        let mut h_full = vec![Complex64::new(0.0, 0.0); dim];
        for row in 0..dim {
            for col in 0..dim {
                h_full[row] += dense[row + dim * col] * psi_full[col];
            }
        }
        for sa in 0..2 {
            for g in 0..n_g {
                actual.push(h.data_slice()[g + g_max * (sa + 2 * band)]);
                expected.push(h_full[g + n_g * sa]);
            }
        }
    }
    assert_complex_close(&actual, &expected, "spinor four-component potential");

    let g_max_buf = n_g + 1;
    let mut diag =
        TypedTensor::from_vec_col_major([g_max_buf, 2, 1], vec![0.0f64; g_max_buf * 2]).unwrap();
    operator.diagonals(&slots, &mut diag, None).unwrap();
    let diag_data = diag.as_slice().unwrap();
    for sa in 0..2 {
        for g in 0..n_g {
            let expected = dense[(g + n_g * sa) + dim * (g + n_g * sa)].re;
            let actual = diag_data[g + g_max_buf * sa];
            assert!(
                (actual - expected).abs() <= 1.0e-9 * expected.abs().max(1.0),
                "spinor diagonal mismatch sa {sa} row {g}: {actual} vs {expected}"
            );
        }
    }
}

#[test]
fn collinear_spin_slots_and_subset_blocks_match_dense() {
    let species = synthetic::norm_conserving().unwrap();
    let cell = cell_with_atoms(
        [[4.0, 0.0, 0.0], [1.1, 4.3, 0.0], [0.4, 0.9, 3.8]],
        &[([0.05, 0.1, 0.0], 0), ([0.3, 0.25, 0.4], 0)],
    );
    let coarse = FftBox::new([12, 10, 12]).unwrap();
    let slots = [
        KsId { k: 0, spin: 0 },
        KsId { k: 0, spin: 1 },
        KsId { k: 3, spin: 0 },
        KsId { k: 3, spin: 1 },
    ];
    let ks = [[0.0; 3], [0.0; 3], [0.1, -0.2, 0.15], [0.1, -0.2, 0.15]];
    let spheres: Vec<_> = ks
        .iter()
        .map(|k| Arc::new(Sphere::new(*k, 1.2, GSphere::Full, &cell).unwrap()))
        .collect();
    let entries: Vec<_> = slots.iter().copied().zip(spheres.iter().cloned()).collect();
    let grid = ProcessGrid::serial();
    let g_map = Arc::new(GMap::partition(&entries, &grid).unwrap());
    let maps: Vec<_> = entries
        .iter()
        .map(|(id, sphere)| {
            (
                *id,
                Arc::new(SphereBoxMap::coarse(Arc::clone(sphere), coarse).unwrap()),
            )
        })
        .collect();
    let table = ProjectorTable::new(
        &cell,
        std::slice::from_ref(&species),
        Arc::clone(&grid),
        Arc::clone(&g_map),
        &entries,
        1,
        4.0,
    )
    .unwrap();
    let basis = species_basis(&species);
    let d_blocks = hermitian_blocks(&[basis, basis], 77);
    let modes = vec![
        ([1, 0, 0], Complex64::new(0.4, -0.3)),
        ([0, 1, -1], Complex64::new(-0.5, 0.2)),
    ];
    let up = mode_potential(coarse, 0.6, &modes);
    let down = mode_potential(coarse, -0.9, &modes);
    let [n0, n1, n2] = coarse.dims();
    let mut v = up.as_slice().unwrap().to_vec();
    v.extend_from_slice(down.as_slice().unwrap());
    let c0 = |id: KsId| if id.spin == 0 { 0.6 } else { -0.9 };
    let dense: Vec<Vec<Complex64>> = slots
        .iter()
        .enumerate()
        .map(|(slot, id)| {
            dense_h_slot(
                &cell,
                &table,
                *id,
                &spheres[slot],
                &modes,
                c0(*id),
                None,
                &d_blocks,
                1,
            )
        })
        .collect();

    for (threads, batch) in [(1usize, 1usize), (2, 3), (4, 1)] {
        let engine = if threads == 1 {
            CpuEngine::serial()
        } else {
            let pool = tenferro_cpu::Pool::builder()
                .threads(threads)
                .build()
                .unwrap();
            CpuEngine::try_new(pool).unwrap()
        };
        let potential = TypedTensor::from_vec_col_major([n0, n1, n2, 2], v.clone()).unwrap();
        let mut operator = PlaneWaveOperator::new(
            engine,
            coarse,
            &cell,
            1,
            potential,
            table.clone(),
            maps.clone(),
            d_blocks.clone(),
            batch,
        )
        .unwrap();
        for which in [vec![0, 1, 2, 3], vec![3], vec![1], vec![1, 2]] {
            let ids: Vec<KsId> = which.iter().map(|&slot| slots[slot]).collect();
            let bands = vec![5usize; ids.len()];
            let band_map = BandMap::block_cyclic(&bands, &grid, 1, false).unwrap();
            let psi = build_block(&spheres, &ids, &grid, &g_map, &band_map, 1, 3, 2, 5, true);
            let mut h = build_block(&spheres, &ids, &grid, &g_map, &band_map, 1, 3, 2, 6, true);
            operator.apply(&psi, &mut h, None).unwrap();
            let g_max = psi.data().shape()[0];
            let band_cap = psi.data().shape()[2];
            let mut diag = TypedTensor::from_vec_col_major(
                [g_max, 1, ids.len()],
                vec![f64::NAN; g_max * ids.len()],
            )
            .unwrap();
            operator.diagonals(&ids, &mut diag, None).unwrap();
            let diag_data = diag.as_slice().unwrap();
            let mut actual = Vec::new();
            let mut expected = Vec::new();
            for (block_slot, &slot_index) in which.iter().enumerate() {
                let id = slots[slot_index];
                let n_g = spheres[slot_index].len();
                let mat = &dense[slot_index];
                for row in 0..n_g {
                    let actual_diag = diag_data[row + g_max * block_slot];
                    let expected_diag = mat[row + n_g * row].re;
                    assert!(
                        (actual_diag - expected_diag).abs()
                            <= 1.0e-9 * expected_diag.abs().max(1.0),
                        "threads {threads} batch {batch} slots {which:?} diag {id:?} row {row}: \
                         {actual_diag} vs {expected_diag}"
                    );
                }
                for band in 0..psi.band_local(block_slot) {
                    for row in 0..n_g {
                        let mut value = Complex64::new(0.0, 0.0);
                        for col in 0..n_g {
                            let psi_value =
                                psi.data_slice()[col + g_max * (band + band_cap * block_slot)];
                            value += mat[row + n_g * col] * psi_value;
                        }
                        expected.push(value);
                        actual.push(h.data_slice()[row + g_max * (band + band_cap * block_slot)]);
                    }
                }
            }
            assert_complex_close(
                &actual,
                &expected,
                &format!("threads {threads} batch {batch} slots {which:?}"),
            );
        }
    }
}

#[test]
fn simulated_g_and_band_splits_keep_layout_ownership_and_nan_padding() {
    let species = synthetic::norm_conserving().unwrap();
    let cell = cell_with_atoms(
        [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        &[([0.0, 0.0, 0.0], 0), ([0.25, 0.25, 0.25], 0)],
    );
    let coarse = FftBox::new([8, 8, 8]).unwrap();
    let slots = vec![KsId { k: 0, spin: 0 }, KsId { k: 1, spin: 0 }];
    let spheres = vec![
        Arc::new(Sphere::new([0.0, 0.0, 0.0], 0.8, GSphere::Full, &cell).unwrap()),
        Arc::new(Sphere::new([0.1, -0.2, 0.1], 0.8, GSphere::Full, &cell).unwrap()),
    ];
    let basis = species_basis(&species);
    let d_blocks = Arc::new(hermitian_blocks(&[basis, basis], 0x9999_1111_2222_3333));
    let potential_tensor = mode_potential(
        coarse,
        0.4,
        &[
            ([1, 0, 0], Complex64::new(0.2, -0.1)),
            ([0, 1, 0], Complex64::new(-0.15, 0.3)),
        ],
    );
    let potential_parts = Arc::new((
        potential_tensor.shape().to_vec(),
        potential_tensor.as_slice().unwrap().to_vec(),
    ));
    let n_bands = [4usize, 4usize];

    // Serial reference.
    let serial_grid = ProcessGrid::serial();
    let serial_entries: Vec<(KsId, Arc<Sphere>)> = slots
        .iter()
        .enumerate()
        .map(|(s, id)| (*id, Arc::clone(&spheres[s])))
        .collect();
    let serial_g_map = Arc::new(GMap::partition(&serial_entries, &serial_grid).unwrap());
    let serial_maps: Vec<_> = slots
        .iter()
        .enumerate()
        .map(|(s, id)| {
            (
                *id,
                Arc::new(SphereBoxMap::coarse(Arc::clone(&spheres[s]), coarse).unwrap()),
            )
        })
        .collect();
    let serial_table = ProjectorTable::new(
        &cell,
        std::slice::from_ref(&species),
        Arc::clone(&serial_grid),
        Arc::clone(&serial_g_map),
        &serial_entries,
        1,
        4.0,
    )
    .unwrap();
    // Every G row carries a nonzero projector in the ownership maps.
    for id in &slots {
        let ts = serial_table
            .slots()
            .iter()
            .position(|slot| slot == id)
            .unwrap();
        let mut source = serial_table.chunks();
        let mut chunks_seen = 0usize;
        while let Some(chunk) = source.next_chunk().unwrap() {
            chunks_seen += 1;
            let slice = chunk.slot_slice(ts).unwrap();
            let g_max = chunk.g_max();
            for row in 0..chunk.valid_rows(ts).unwrap() {
                let mut norm = 0.0f64;
                for p in 0..chunk.n_projectors() {
                    norm += slice[row + g_max * p].norm();
                }
                assert!(
                    norm > 0.0,
                    "projector must be nonzero on every owned G row of slot {id:?}"
                );
            }
        }
        assert!(chunks_seen > 0);
        assert_eq!(
            chunks_seen * serial_g_map.owner_slot(*id).unwrap().len(),
            chunks_seen * spheres[slots.iter().position(|s| s == id).unwrap()].len()
        );
    }
    let serial_band_map = BandMap::block_cyclic(&n_bands, &serial_grid, 1, false).unwrap();
    let serial_psi = build_block(
        &spheres,
        &slots,
        &serial_grid,
        &serial_g_map,
        &serial_band_map,
        1,
        1,
        1,
        123,
        true,
    );
    let mut serial_op = PlaneWaveOperator::new(
        CpuEngine::serial(),
        coarse,
        &cell,
        1,
        tensor_from_parts(&potential_parts.0, &potential_parts.1),
        serial_table,
        serial_maps,
        (*d_blocks).clone(),
        2,
    )
    .unwrap();
    let mut serial_h = build_block(
        &spheres,
        &slots,
        &serial_grid,
        &serial_g_map,
        &serial_band_map,
        1,
        1,
        1,
        999,
        true,
    );
    serial_op.apply(&serial_psi, &mut serial_h, None).unwrap();

    for (pg, pb) in [(1usize, 1usize), (1, 2), (2, 1), (2, 2)] {
        let species_c = species.clone();
        let cell_c = cell.clone();
        let slots_c = slots.clone();
        let spheres_c = spheres.clone();
        let potential_c = Arc::clone(&potential_parts);
        let d_blocks_c = Arc::clone(&d_blocks);
        let serial_psi_data = serial_psi.data_slice().to_vec();
        let serial_psi_shape = serial_psi.data().shape().to_vec();
        let serial_psi_data_c = serial_psi_data.clone();
        let serial_psi_shape_c = serial_psi_shape.clone();
        let serial_h_data = serial_h.data_slice().to_vec();
        let serial_h_shape = serial_h.data().shape().to_vec();
        let serial_psi_n_g = serial_psi.n_g().to_vec();
        let serial_psi_slots = serial_psi.slots().to_vec();
        let serial_psi_band_local: Vec<usize> = (0..slots_c.len())
            .map(|s| serial_psi.band_local(s))
            .collect();
        let serial_band_map_c = serial_band_map.clone();
        let results = ProcessGrid::run_simulated(pg, pb, move |grid| {
            let entries: Vec<(KsId, Arc<Sphere>)> = slots_c
                .iter()
                .enumerate()
                .map(|(s, id)| (*id, Arc::clone(&spheres_c[s])))
                .collect();
            let g_map = Arc::new(GMap::partition(&entries, &grid)?);
            let mut maps = Vec::with_capacity(slots_c.len());
            for (s, id) in slots_c.iter().enumerate() {
                maps.push((
                    *id,
                    Arc::new(SphereBoxMap::coarse(Arc::clone(&spheres_c[s]), coarse)?),
                ));
            }
            let table = ProjectorTable::new(
                &cell_c,
                std::slice::from_ref(&species_c),
                Arc::clone(&grid),
                Arc::clone(&g_map),
                &entries,
                1,
                4.0,
            )?;
            let band_map = BandMap::block_cyclic(&n_bands, &grid, 1, false)?;
            let mut psi = build_block(
                &spheres_c, &slots_c, &grid, &g_map, &band_map, 1, 2, 1, 123, true,
            );
            {
                let psi_shape = psi.data().shape().to_vec();
                for (slot, id) in slots_c.iter().enumerate() {
                    let local_g = g_map.local_slot(*id)?;
                    let local_bands = band_map.local_slot(slot);
                    for (local_band, &global_band) in local_bands.iter().enumerate() {
                        for (row, &global_g) in local_g.iter().enumerate() {
                            let src = global_g
                                + serial_psi_shape_c[0]
                                    * (global_band + serial_psi_shape_c[2] * slot);
                            let dst = row + psi_shape[0] * (local_band + psi_shape[2] * slot);
                            psi.data_mut()[dst] = serial_psi_data_c[src];
                        }
                    }
                }
            }
            let mut h = build_block(
                &spheres_c, &slots_c, &grid, &g_map, &band_map, 1, 2, 1, 456, true,
            );
            let mut op = PlaneWaveOperator::new(
                CpuEngine::serial(),
                coarse,
                &cell_c,
                1,
                tensor_from_parts(&potential_c.0, &potential_c.1),
                table,
                maps,
                (*d_blocks_c).clone(),
                1,
            )?;
            op.apply(&psi, &mut h, None)?;
            let mut diag = TypedTensor::from_vec_col_major(
                [psi.data().shape()[0], 1, slots_c.len()],
                vec![f64::NAN; psi.data().shape()[0] * slots_c.len()],
            )?;
            op.diagonals(&slots_c, &mut diag, None)?;
            let mut rows = Vec::new();
            let psi_shape = psi.data().shape();
            let h_shape = h.data().shape();
            for (slot, id) in slots_c.iter().enumerate() {
                let local_g = g_map.local_slot(*id)?;
                let local_bands = band_map.local_slot(slot);
                for (local_band, &global_band) in local_bands.iter().enumerate() {
                    for (row, &global_g) in local_g.iter().enumerate() {
                        let idx = row + psi_shape[0] * (local_band + psi_shape[2] * slot);
                        let h_idx = row + h_shape[0] * (local_band + h_shape[2] * slot);
                        rows.push((
                            *id,
                            global_band,
                            global_g,
                            h.data_slice()[h_idx],
                            psi.data_slice()[idx],
                        ));
                    }
                }
            }
            let mut diag_rows = Vec::new();
            for (slot, id) in slots_c.iter().enumerate() {
                let local_g = g_map.local_slot(*id)?;
                let n_g = local_g.len();
                for (row, &global_g) in local_g.iter().enumerate() {
                    diag_rows.push((
                        *id,
                        global_g,
                        diag.as_slice()?[row + psi_shape[0] * slot],
                        n_g,
                    ));
                }
            }
            let serial_diag = {
                // The serial reference diagonal is obtained once outside; here
                // we only return local rows and compare in the caller through
                // the serial operator's own diagonal.
                diag_rows
            };
            Ok((grid.rank_g(), grid.rank_b(), rows, serial_diag))
        })
        .unwrap();
        // Serial diagonal reference.
        let mut serial_diag = TypedTensor::from_vec_col_major(
            [serial_h_shape[0], 1, slots.len()],
            vec![0.0f64; serial_h_shape[0] * slots.len()],
        )
        .unwrap();
        // Rebuild a serial operator just for the diagonal reference.
        let serial_entries2: Vec<(KsId, Arc<Sphere>)> = slots
            .iter()
            .enumerate()
            .map(|(s, id)| (*id, Arc::clone(&spheres[s])))
            .collect();
        let serial_g_map2 = Arc::new(GMap::partition(&serial_entries2, &serial_grid).unwrap());
        let serial_maps2: Vec<_> = slots
            .iter()
            .enumerate()
            .map(|(s, id)| {
                (
                    *id,
                    Arc::new(SphereBoxMap::coarse(Arc::clone(&spheres[s]), coarse).unwrap()),
                )
            })
            .collect();
        let serial_table2 = ProjectorTable::new(
            &cell,
            std::slice::from_ref(&species),
            Arc::clone(&serial_grid),
            Arc::clone(&serial_g_map2),
            &serial_entries2,
            1,
            4.0,
        )
        .unwrap();
        let serial_op2 = PlaneWaveOperator::new(
            CpuEngine::serial(),
            coarse,
            &cell,
            1,
            tensor_from_parts(&potential_parts.0, &potential_parts.1),
            serial_table2,
            serial_maps2,
            (*d_blocks).clone(),
            2,
        )
        .unwrap();
        serial_op2
            .diagonals(&slots, &mut serial_diag, None)
            .unwrap();

        let serial_slot_pos = |id: KsId| slots.iter().position(|slot| *slot == id).unwrap();
        for (rank_g, rank_b, rows, diag_rows) in results {
            let _ = (rank_g, rank_b);
            for (id, global_band, global_g, actual_h, actual_psi) in rows {
                let slot = serial_slot_pos(id);
                let row = serial_g_map
                    .local_slot(id)
                    .unwrap()
                    .iter()
                    .position(|&g| g == global_g)
                    .unwrap();
                let idx = row + serial_psi_shape[0] * (global_band + serial_psi_shape[2] * slot);
                let expected_h = serial_h_data
                    [row + serial_h_shape[0] * (global_band + serial_h_shape[2] * slot)];
                assert!(
                    (actual_h - expected_h).norm()
                        <= 1.0e-9 * max_abs_complex(&[expected_h]).max(1.0),
                    "split H mismatch shape {pg}x{pb} slot {id:?} band {global_band} G {global_g}"
                );
                let expected_psi = serial_psi_data[idx];
                assert!(
                    (actual_psi - expected_psi).norm()
                        <= 1.0e-9 * max_abs_complex(&[expected_psi]).max(1.0),
                    "split psi mismatch shape {pg}x{pb} slot {id:?} band {global_band} G {global_g}"
                );
                let _ = serial_psi_n_g[slot];
                let _ = serial_psi_slots[slot];
                let _ = serial_psi_band_local[slot];
                let _ = serial_band_map_c.local_slot(slot);
            }
            for (id, global_g, actual_diag, _n_g) in diag_rows {
                let slot = serial_slot_pos(id);
                let row = serial_g_map
                    .local_slot(id)
                    .unwrap()
                    .iter()
                    .position(|&g| g == global_g)
                    .unwrap();
                let expected = serial_diag.as_slice().unwrap()[row + serial_h_shape[0] * slot];
                assert!(
                    (actual_diag - expected).abs() <= 1.0e-9 * expected.abs().max(1.0),
                    "split diagonal mismatch shape {pg}x{pb} slot {id:?} G {global_g}"
                );
            }
        }
    }
}

#[test]
fn operator_typed_errors_and_real_gamma_diagonal_note() {
    let setup = setup(&[1, 1], 1);
    let potential = mode_potential(setup.coarse, 0.0, &[]);
    let d_blocks = vec![vec![Complex64::new(0.0, 0.0); setup.basis * setup.basis]; setup.atoms];
    let mut op = build_operator(&setup, potential, d_blocks, 1);
    let psi = build_block(
        &setup.spheres,
        &setup.slots,
        &setup.grid,
        &setup.g_map,
        &setup.band_map,
        1,
        0,
        0,
        5,
        false,
    );
    let mut wrong = build_block(
        &setup.spheres,
        &setup.slots,
        &setup.grid,
        &setup.g_map,
        &setup.band_map,
        1,
        0,
        0,
        6,
        false,
    );
    wrong.remove_slot(0).unwrap();
    let err = op.apply(&psi, &mut wrong, None).unwrap_err();
    assert!(matches!(err, PlanewaveError::IncompatibleBlocks { .. }));

    // The half sphere is a mode of the whole operator: real orbitals are refused
    // by an operator on full spheres (the positive tests are in
    // tests/overlap_gamma.rs).
    let gamma_cell = cubic_cell(4.0);
    let gamma =
        Arc::new(Sphere::new([0.0, 0.0, 0.0], 0.8, GSphere::RealGamma, &gamma_cell).unwrap());
    let id = setup.slots[0];
    let grid = ProcessGrid::serial();
    let g_map = Arc::new(GMap::partition(&[(id, gamma)], &grid).unwrap());
    let zeros = || {
        WaveBlock::<f64>::zeros(
            vec![id],
            GSphere::RealGamma,
            1,
            Arc::clone(&grid),
            Arc::clone(&g_map),
            BandMap::block_cyclic(&[1], &grid, 2, true).unwrap(),
        )
        .unwrap()
    };
    let err = op.apply(&zeros(), &mut zeros(), None).unwrap_err();
    assert!(matches!(err, PlanewaveError::ModeMismatch { .. }));
}

#[test]
fn operator_rejects_non_finite_potential_and_d() {
    let setup = setup(&[1, 1], 1);
    let good_potential = mode_potential(setup.coarse, 0.2, &[]);
    let good_data = good_potential.as_slice().unwrap().to_vec();
    let d_blocks = hermitian_blocks(&vec![setup.basis; setup.atoms], 0x0f0f_1234_5678_9abc);
    let build = |potential: TypedTensor<f64>, d: Vec<Vec<Complex64>>| {
        PlaneWaveOperator::new(
            CpuEngine::serial(),
            setup.coarse,
            &setup.cell,
            1,
            potential,
            setup.table.clone(),
            setup.maps.clone(),
            d,
            2,
        )
        .map(|_| ())
    };

    let mut nan_data = good_data.clone();
    nan_data[3] = f64::NAN;
    let nan_potential = TypedTensor::from_vec_col_major(setup.coarse.dims(), nan_data).unwrap();
    let err = build(nan_potential, d_blocks.clone()).unwrap_err();
    assert!(
        matches!(err, PlanewaveError::NonFinite { what: "potential" }),
        "NaN potential in new: {err:?}"
    );

    let mut inf_data = good_data;
    inf_data[5] = f64::INFINITY;
    let inf_potential = TypedTensor::from_vec_col_major(setup.coarse.dims(), inf_data).unwrap();
    let mut operator = build_operator(&setup, good_potential, d_blocks.clone(), 1);
    let err = operator.set_potential(inf_potential).unwrap_err();
    assert!(
        matches!(err, PlanewaveError::NonFinite { what: "potential" }),
        "infinite potential in set_potential: {err:?}"
    );

    let mut bad_d = d_blocks;
    bad_d[0][0] = Complex64::new(f64::NAN, 0.0);
    let good_potential = mode_potential(setup.coarse, 0.2, &[]);
    let err = build(good_potential, bad_d).unwrap_err();
    assert!(
        matches!(err, PlanewaveError::NonFinite { what: "D" }),
        "NaN D in new: {err:?}"
    );

    let good_potential = mode_potential(setup.coarse, 0.2, &[]);
    let mut bad_d = hermitian_blocks(&vec![setup.basis; setup.atoms], 0x1111);
    bad_d[1][0] = Complex64::new(0.0, f64::INFINITY);
    let err = build(good_potential, bad_d).unwrap_err();
    assert!(
        matches!(err, PlanewaveError::NonFinite { what: "D" }),
        "infinite D in new: {err:?}"
    );
}

#[test]
fn multi_atom_projector_chunk_matches_single_atom_chunks() {
    let setup = setup(&[2, 3], 1);
    let modes = vec![
        ([1, 0, 0], Complex64::new(0.4, -0.3)),
        ([0, 1, 0], Complex64::new(-0.2, 0.5)),
        ([0, 0, 1], Complex64::new(0.7, 0.1)),
    ];
    let potential = mode_potential(setup.coarse, 0.6, &modes);
    let d_blocks = hermitian_blocks(&vec![setup.basis; setup.atoms], 0x1111_2222_3333_4444);
    let psi = build_block(
        &setup.spheres,
        &setup.slots,
        &setup.grid,
        &setup.g_map,
        &setup.band_map,
        1,
        2,
        1,
        37,
        true,
    );
    let mut single = build_operator(
        &setup,
        mode_potential(setup.coarse, 0.6, &modes),
        d_blocks.clone(),
        1,
    );
    let mut out_single = build_block(
        &setup.spheres,
        &setup.slots,
        &setup.grid,
        &setup.g_map,
        &setup.band_map,
        1,
        2,
        1,
        0,
        false,
    );
    single.apply(&psi, &mut out_single, None).unwrap();

    let table_all = ProjectorTable::new(
        &setup.cell,
        std::slice::from_ref(&setup.species),
        Arc::clone(&setup.grid),
        Arc::clone(&setup.g_map),
        &setup.entries,
        setup.atoms,
        4.0,
    )
    .unwrap();
    let mut multi = PlaneWaveOperator::new(
        CpuEngine::serial(),
        setup.coarse,
        &setup.cell,
        1,
        potential,
        table_all,
        setup.maps.clone(),
        d_blocks,
        2,
    )
    .unwrap();
    let mut out_multi = build_block(
        &setup.spheres,
        &setup.slots,
        &setup.grid,
        &setup.g_map,
        &setup.band_map,
        1,
        2,
        1,
        0,
        false,
    );
    multi.apply(&psi, &mut out_multi, None).unwrap();
    let scale = max_abs_complex(out_single.data_slice()).max(1.0);
    for (index, (a, b)) in out_single
        .data_slice()
        .iter()
        .zip(out_multi.data_slice())
        .enumerate()
    {
        let diff = (a.re - b.re).hypot(a.im - b.im);
        assert!(
            diff <= 1.0e-9 * scale,
            "multi-atom chunk mismatch at {index}: {a:?} vs {b:?}, diff {diff:e}"
        );
    }
}

#[test]
fn stage_timer_splits_apply_without_changing_result() {
    let setup = setup(&[2, 3], 1);
    let modes = vec![
        ([1, 0, 0], Complex64::new(0.4, -0.3)),
        ([0, 1, 0], Complex64::new(-0.2, 0.5)),
    ];
    let d_blocks = hermitian_blocks(&vec![setup.basis; setup.atoms], 0x2468_ace0_1357_9bdf);
    let psi = build_block(
        &setup.spheres,
        &setup.slots,
        &setup.grid,
        &setup.g_map,
        &setup.band_map,
        1,
        2,
        1,
        17,
        true,
    );
    let mut h_untimed = build_block(
        &setup.spheres,
        &setup.slots,
        &setup.grid,
        &setup.g_map,
        &setup.band_map,
        1,
        2,
        1,
        29,
        false,
    );
    let mut h_timed = build_block(
        &setup.spheres,
        &setup.slots,
        &setup.grid,
        &setup.g_map,
        &setup.band_map,
        1,
        2,
        1,
        29,
        false,
    );
    let mut untimed = build_operator(
        &setup,
        mode_potential(setup.coarse, 0.6, &modes),
        d_blocks.clone(),
        1,
    );
    let mut timed = build_operator(
        &setup,
        mode_potential(setup.coarse, 0.6, &modes),
        d_blocks,
        1,
    );

    untimed.apply(&psi, &mut h_untimed, None).unwrap();
    assert!(timed.take_stage_timings().is_none());
    timed.enable_stage_timing();
    timed.apply(&psi, &mut h_timed, None).unwrap();
    assert_eq!(h_timed.data_slice(), h_untimed.data_slice());

    let timings = timed.take_stage_timings().unwrap();
    assert!(timings.gather_ns > 0, "gather stage was not timed");
    assert!(timings.fft_forward_ns > 0, "forward FFT was not timed");
    assert!(
        timings.local_potential_ns > 0,
        "local potential was not timed"
    );
    assert!(timings.fft_backward_ns > 0, "backward FFT was not timed");
    assert!(timings.scatter_ns > 0, "scatter stage was not timed");
    assert!(timings.nonlocal_ns > 0, "nonlocal stage was not timed");
    assert!(
        timings.nonlocal_projection_ns > 0,
        "nonlocal projection stage was not timed"
    );
    assert!(timings.nonlocal_d_ns > 0, "nonlocal D stage was not timed");
    assert!(
        timings.nonlocal_back_projection_ns > 0,
        "nonlocal back-projection stage was not timed"
    );
    assert!(
        timings.nonlocal_projection_ns
            + timings.nonlocal_d_ns
            + timings.nonlocal_back_projection_ns
            <= timings.nonlocal_ns,
        "serial nonlocal sub-stages exceeded nonlocal_ns"
    );
    assert!(timings.kinetic_ns > 0, "kinetic stage was not timed");
    assert_eq!(
        timings.sum_ns(),
        timings.gather_ns
            + timings.fft_forward_ns
            + timings.local_potential_ns
            + timings.fft_backward_ns
            + timings.scatter_ns
            + timings.nonlocal_ns
            + timings.kinetic_ns
    );
    let reset = timed.take_stage_timings().unwrap();
    assert_eq!(reset.sum_ns(), 0);
    assert_eq!(reset.nonlocal_projection_ns, 0);
    assert_eq!(reset.nonlocal_d_ns, 0);
    assert_eq!(reset.nonlocal_back_projection_ns, 0);
    timed.disable_stage_timing();
    assert!(timed.take_stage_timings().is_none());
}

#[test]
fn simulated_g_and_band_splits_threaded_spinor_and_uneven_bands() {
    let species = synthetic::norm_conserving().unwrap();
    let cell = cell_with_atoms(
        [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        &[
            ([0.0, 0.0, 0.0], 0),
            ([0.25, 0.25, 0.25], 0),
            ([0.5, 0.1, 0.6], 0),
        ],
    );
    let coarse = FftBox::new([8, 8, 8]).unwrap();
    let slots = vec![KsId { k: 0, spin: 0 }, KsId { k: 1, spin: 0 }];
    let spheres = vec![
        Arc::new(Sphere::new([0.0, 0.0, 0.0], 0.85, GSphere::Full, &cell).unwrap()),
        Arc::new(Sphere::new([0.1, -0.2, 0.1], 0.85, GSphere::Full, &cell).unwrap()),
    ];
    let basis = species_basis(&species);
    let threads = 3usize;
    let modes = vec![
        ([1, 0, 0], Complex64::new(0.2, -0.1)),
        ([0, 1, 0], Complex64::new(-0.15, 0.3)),
    ];
    let [n0, n1, n2] = coarse.dims();
    let box_len = coarse.len();

    for spinor in [1usize, 2] {
        let d_blocks = Arc::new(hermitian_blocks(
            &[basis * spinor, basis * spinor, basis * spinor],
            0x7777_1111_2222_3333 ^ (spinor as u64),
        ));
        let potential_parts = if spinor == 1 {
            let pot = mode_potential(coarse, 0.4, &modes);
            Arc::new((pot.shape().to_vec(), pot.as_slice().unwrap().to_vec()))
        } else {
            let v0 = mode_potential(coarse, 0.4, &modes);
            let vx = mode_potential(coarse, 0.15, &modes);
            let vy = mode_potential(coarse, -0.1, &modes);
            let vz = mode_potential(coarse, 0.2, &modes);
            let mut v_data = vec![0.0f64; box_len * 4];
            for (comp, field) in [&v0, &vx, &vy, &vz].iter().enumerate() {
                v_data[comp * box_len..(comp + 1) * box_len]
                    .copy_from_slice(field.as_slice().unwrap());
            }
            Arc::new((vec![n0, n1, n2, 4], v_data))
        };

        for (pg, pb) in [(2usize, 1usize), (3, 1), (2, 2)] {
            // Choose band counts so every rank holds [5, 7] local bands:
            // neither is divisible by threads = 3, and both exceed 3 so all
            // worker tasks run with uneven band ranges in Phases 1-3.
            let n_bands = [5 * pb, 7 * pb];

            let serial_grid = ProcessGrid::serial();
            let serial_entries: Vec<(KsId, Arc<Sphere>)> = slots
                .iter()
                .enumerate()
                .map(|(s, id)| (*id, Arc::clone(&spheres[s])))
                .collect();
            let serial_g_map = Arc::new(GMap::partition(&serial_entries, &serial_grid).unwrap());
            let serial_maps: Vec<_> = slots
                .iter()
                .enumerate()
                .map(|(s, id)| {
                    (
                        *id,
                        Arc::new(SphereBoxMap::coarse(Arc::clone(&spheres[s]), coarse).unwrap()),
                    )
                })
                .collect();
            let serial_table = ProjectorTable::new(
                &cell,
                std::slice::from_ref(&species),
                Arc::clone(&serial_grid),
                Arc::clone(&serial_g_map),
                &serial_entries,
                2,
                4.0,
            )
            .unwrap();
            let serial_band_map = BandMap::block_cyclic(&n_bands, &serial_grid, 1, false).unwrap();
            let serial_psi = build_block(
                &spheres,
                &slots,
                &serial_grid,
                &serial_g_map,
                &serial_band_map,
                spinor,
                1,
                1,
                321 + spinor as u64,
                true,
            );
            let mut serial_op = PlaneWaveOperator::new(
                CpuEngine::serial(),
                coarse,
                &cell,
                spinor,
                tensor_from_parts(&potential_parts.0, &potential_parts.1),
                serial_table,
                serial_maps,
                (*d_blocks).clone(),
                2,
            )
            .unwrap();
            let mut serial_h = build_block(
                &spheres,
                &slots,
                &serial_grid,
                &serial_g_map,
                &serial_band_map,
                spinor,
                1,
                1,
                999,
                true,
            );
            serial_op.apply(&serial_psi, &mut serial_h, None).unwrap();

            let species_c = species.clone();
            let cell_c = cell.clone();
            let slots_c = slots.clone();
            let spheres_c = spheres.clone();
            let potential_c = Arc::clone(&potential_parts);
            let d_blocks_c = Arc::clone(&d_blocks);
            let serial_psi_data = serial_psi.data_slice().to_vec();
            let serial_psi_shape = serial_psi.data().shape().to_vec();
            let serial_h_data = serial_h.data_slice().to_vec();
            let serial_h_shape = serial_h.data().shape().to_vec();

            let results = ProcessGrid::run_simulated(pg, pb, move |grid| {
                let entries: Vec<(KsId, Arc<Sphere>)> = slots_c
                    .iter()
                    .enumerate()
                    .map(|(s, id)| (*id, Arc::clone(&spheres_c[s])))
                    .collect();
                let g_map = Arc::new(GMap::partition(&entries, &grid)?);
                let maps: Vec<_> = slots_c
                    .iter()
                    .enumerate()
                    .map(|(s, id)| {
                        Ok::<_, PlanewaveError>((
                            *id,
                            Arc::new(SphereBoxMap::coarse(Arc::clone(&spheres_c[s]), coarse)?),
                        ))
                    })
                    .collect::<Result<_, _>>()?;
                let table = ProjectorTable::new(
                    &cell_c,
                    std::slice::from_ref(&species_c),
                    Arc::clone(&grid),
                    Arc::clone(&g_map),
                    &entries,
                    2,
                    4.0,
                )?;
                let band_map = BandMap::block_cyclic(&n_bands, &grid, 1, false)?;
                for slot in 0..slots_c.len() {
                    let local_b = band_map.local_slot(slot).len();
                    assert!(
                        local_b > threads && local_b % threads != 0,
                        "expected uneven local band count > {threads}, got {local_b}"
                    );
                }
                let mut psi = build_block(
                    &spheres_c, &slots_c, &grid, &g_map, &band_map, spinor, 2, 1, 123, true,
                );
                {
                    let psi_shape = psi.data().shape().to_vec();
                    for (slot, id) in slots_c.iter().enumerate() {
                        let local_g = g_map.local_slot(*id)?;
                        let local_bands = band_map.local_slot(slot);
                        for (local_band, &global_band) in local_bands.iter().enumerate() {
                            for sa in 0..spinor {
                                for (row, &global_g) in local_g.iter().enumerate() {
                                    let src = global_g
                                        + serial_psi_shape[0]
                                            * (sa
                                                + spinor
                                                    * (global_band + serial_psi_shape[2] * slot));
                                    let dst = row
                                        + psi_shape[0]
                                            * (sa + spinor * (local_band + psi_shape[2] * slot));
                                    psi.data_mut()[dst] = serial_psi_data[src];
                                }
                            }
                        }
                    }
                }
                let mut h = build_block(
                    &spheres_c, &slots_c, &grid, &g_map, &band_map, spinor, 2, 1, 456, true,
                );
                let mut h_repeat = build_block(
                    &spheres_c, &slots_c, &grid, &g_map, &band_map, spinor, 2, 1, 789, true,
                );
                let pool = tenferro_cpu::Pool::builder()
                    .threads(threads)
                    .build()
                    .unwrap();
                let engine = CpuEngine::try_new(pool).unwrap();
                let mut op = PlaneWaveOperator::new(
                    engine,
                    coarse,
                    &cell_c,
                    spinor,
                    tensor_from_parts(&potential_c.0, &potential_c.1),
                    table,
                    maps,
                    (*d_blocks_c).clone(),
                    2,
                )?;
                op.apply(&psi, &mut h, None)?;
                op.apply(&psi, &mut h_repeat, None)?;

                let h_shape = h.data().shape();
                let mut rows = Vec::new();
                for (slot, id) in slots_c.iter().enumerate() {
                    let local_g = g_map.local_slot(*id)?;
                    let local_bands = band_map.local_slot(slot);
                    for (local_band, &global_band) in local_bands.iter().enumerate() {
                        for sa in 0..spinor {
                            for (row, &global_g) in local_g.iter().enumerate() {
                                let h_idx = row
                                    + h_shape[0]
                                        * (sa + spinor * (local_band + h_shape[2] * slot));
                                assert_eq!(
                                    h.data_slice()[h_idx],
                                    h_repeat.data_slice()[h_idx],
                                    "pg={pg} pb={pb} spinor={spinor} repeated apply must be bitwise equal"
                                );
                                rows.push((*id, global_band, sa, global_g, h.data_slice()[h_idx]));
                            }
                        }
                    }
                }
                Ok(rows)
            })
            .unwrap();

            let mut actual = Vec::new();
            let mut expected = Vec::new();
            for rows in results {
                for (id, global_band, sa, global_g, actual_h) in rows {
                    let slot = slots.iter().position(|s| *s == id).unwrap();
                    let row = serial_g_map
                        .local_slot(id)
                        .unwrap()
                        .iter()
                        .position(|&g| g == global_g)
                        .unwrap();
                    let idx = row
                        + serial_h_shape[0]
                            * (sa + spinor * (global_band + serial_h_shape[2] * slot));
                    actual.push(actual_h);
                    expected.push(serial_h_data[idx]);
                }
            }
            let scale = max_abs_complex(&expected).max(1.0);
            let max_err = actual
                .iter()
                .zip(&expected)
                .map(|(a, b)| (*a - *b).norm())
                .fold(0.0f64, f64::max);
            assert!(
                max_err <= 1.0e-12 * scale,
                "threaded split mismatch pg={pg} pb={pb} spinor={spinor}: max_err={max_err:e}, scale={scale:e}"
            );
        }
    }
}

#[test]
fn simulated_g_and_band_splits_g_row_fallback_matches_serial_and_is_deterministic() {
    // Issue #105: with a large projector table and few bands per worker, the
    // pg > 1 path also uses the G-row split fallback.  16 atoms x 18 projectors
    // with n_g large enough that each rank's local table exceeds the table-size floor.
    let mut species = synthetic::norm_conserving().unwrap();
    let s = species.projectors[0].clone();
    let p_channel = species.projectors[1].clone();
    let mut d_channel = p_channel.clone();
    d_channel.l = 2;
    species.projectors = vec![
        s.clone(),
        s,
        p_channel.clone(),
        p_channel,
        d_channel.clone(),
        d_channel,
    ];
    let basis = species_basis(&species);
    assert_eq!(basis, 18);
    let n_atoms = 16usize;
    let mut atoms = Vec::with_capacity(n_atoms);
    for n2 in 0..2 {
        for n1 in 0..2 {
            for n0 in 0..2 {
                for b in [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]] {
                    atoms.push((
                        [
                            (n0 as f64 + b[0]) / 2.0,
                            (n1 as f64 + b[1]) / 2.0,
                            (n2 as f64 + b[2]) / 2.0,
                        ],
                        0usize,
                    ));
                }
            }
        }
    }
    let cell = cell_with_atoms([[9.0, 0.0, 0.0], [0.0, 9.0, 0.0], [0.0, 0.0, 9.0]], &atoms);
    let coarse = FftBox::new([40, 40, 40]).unwrap();
    let slot = KsId { k: 0, spin: 0 };
    let sphere = Arc::new(Sphere::new([0.0, 0.0, 0.0], 24.0, GSphere::Full, &cell).unwrap());
    let spinor = 2usize;
    let n_bands = 2usize;
    let threads = 2usize;
    let d_rows = vec![basis * spinor; n_atoms];
    let d_blocks = hermitian_blocks(&d_rows, 0x1050_7777_1111_2222);
    let zero_potential = || tensor_from_parts(&[40, 40, 40], &vec![0.0f64; coarse.len()]);

    let reciprocal = *cell.reciprocal();
    let max_q = sphere
        .g_vecs()
        .iter()
        .map(|&g| {
            let q = [f64::from(g[0]), f64::from(g[1]), f64::from(g[2])];
            let q_cart = [
                q[0] * reciprocal[0][0] + q[1] * reciprocal[1][0] + q[2] * reciprocal[2][0],
                q[0] * reciprocal[0][1] + q[1] * reciprocal[1][1] + q[2] * reciprocal[2][1],
                q[0] * reciprocal[0][2] + q[1] * reciprocal[1][2] + q[2] * reciprocal[2][2],
            ];
            (q_cart[0] * q_cart[0] + q_cart[1] * q_cart[1] + q_cart[2] * q_cart[2]).sqrt()
        })
        .fold(0.0f64, f64::max);
    let q_max = extended_q_max(max_q);

    let serial_grid = ProcessGrid::serial();
    let serial_entries = vec![(slot, Arc::clone(&sphere))];
    let serial_g_map = Arc::new(GMap::partition(&serial_entries, &serial_grid).unwrap());
    let serial_maps = vec![(
        slot,
        Arc::new(SphereBoxMap::coarse(Arc::clone(&sphere), coarse).unwrap()),
    )];
    let serial_table = ProjectorTable::new(
        &cell,
        std::slice::from_ref(&species),
        Arc::clone(&serial_grid),
        Arc::clone(&serial_g_map),
        &serial_entries,
        2,
        q_max,
    )
    .unwrap();
    let serial_band_map = BandMap::block_cyclic(&[n_bands], &serial_grid, 1, false).unwrap();
    let spheres = vec![Arc::clone(&sphere)];
    let slots = vec![slot];
    let serial_psi = build_block(
        &spheres,
        &slots,
        &serial_grid,
        &serial_g_map,
        &serial_band_map,
        spinor,
        1,
        1,
        321,
        true,
    );
    let mut serial_op = PlaneWaveOperator::new(
        CpuEngine::serial(),
        coarse,
        &cell,
        spinor,
        zero_potential(),
        serial_table,
        serial_maps,
        d_blocks.clone(),
        2,
    )
    .unwrap();
    let mut serial_h = build_block(
        &spheres,
        &slots,
        &serial_grid,
        &serial_g_map,
        &serial_band_map,
        spinor,
        1,
        1,
        999,
        true,
    );
    serial_op.apply(&serial_psi, &mut serial_h, None).unwrap();
    let serial_psi_data = serial_psi.data_slice().to_vec();
    let serial_psi_shape = serial_psi.data().shape().to_vec();
    let serial_h_data = serial_h.data_slice().to_vec();
    let serial_h_shape = serial_h.data().shape().to_vec();

    let species_c = species.clone();
    let cell_c = cell.clone();
    let sphere_c = Arc::clone(&sphere);
    let d_blocks_c = d_blocks.clone();

    let results = ProcessGrid::run_simulated(2, 1, move |grid| {
        let entries = vec![(slot, Arc::clone(&sphere_c))];
        let g_map = Arc::new(GMap::partition(&entries, &grid)?);
        let local_g = g_map.local_slot(slot)?;
        let table_bytes = local_g.len() * n_atoms * basis * std::mem::size_of::<Complex64>();
        assert!(
            table_bytes >= (4 << 20),
            "pg>1 fallback test shape must exceed the threshold: local_n_g={}, bytes={}",
            local_g.len(),
            table_bytes
        );
        let maps = vec![(
            slot,
            Arc::new(SphereBoxMap::coarse(Arc::clone(&sphere_c), coarse)?),
        )];
        let table = ProjectorTable::new(
            &cell_c,
            std::slice::from_ref(&species_c),
            Arc::clone(&grid),
            Arc::clone(&g_map),
            &entries,
            2,
            q_max,
        )?;
        let band_map = BandMap::block_cyclic(&[n_bands], &grid, 1, false)?;
        let local_spheres = vec![Arc::clone(&sphere_c)];
        let mut psi = build_block(
            &local_spheres,
            &slots,
            &grid,
            &g_map,
            &band_map,
            spinor,
            1,
            1,
            123,
            true,
        );
        {
            let psi_shape = psi.data().shape().to_vec();
            let local_bands = band_map.local_slot(0);
            for (local_band, &global_band) in local_bands.iter().enumerate() {
                for sa in 0..spinor {
                    for (row, &global_g) in local_g.iter().enumerate() {
                        let src = global_g + serial_psi_shape[0] * (sa + spinor * global_band);
                        let dst = row + psi_shape[0] * (sa + spinor * local_band);
                        psi.data_mut()[dst] = serial_psi_data[src];
                    }
                }
            }
        }
        let mut h = build_block(
            &local_spheres,
            &slots,
            &grid,
            &g_map,
            &band_map,
            spinor,
            1,
            1,
            456,
            true,
        );
        let mut h_repeat = build_block(
            &local_spheres,
            &slots,
            &grid,
            &g_map,
            &band_map,
            spinor,
            1,
            1,
            456,
            true,
        );
        let pool = tenferro_cpu::Pool::builder()
            .threads(threads)
            .build()
            .unwrap();
        let engine = CpuEngine::try_new(pool).unwrap();
        let mut op = PlaneWaveOperator::new(
            engine,
            coarse,
            &cell_c,
            spinor,
            zero_potential(),
            table,
            maps,
            d_blocks_c.clone(),
            2,
        )?;
        op.apply(&psi, &mut h, None)?;
        #[cfg(debug_assertions)]
        assert!(
            op.nonlocal_g_row_split_taken(),
            "pg>1 G-row fallback must take the split path"
        );
        op.apply(&psi, &mut h_repeat, None)?;
        let h_shape = h.data().shape();
        let mut rows = Vec::new();
        for (row, &global_g) in local_g.iter().enumerate() {
            for local_band in 0..band_map.local_slot(0).len() {
                for sa in 0..spinor {
                    let idx = row + h_shape[0] * (sa + spinor * local_band);
                    let value = h.data_slice()[idx];
                    assert_eq!(
                        value,
                        h_repeat.data_slice()[idx],
                        "repeated pg>1 G-row split apply must be bitwise equal"
                    );
                    rows.push((local_band, sa, global_g, value));
                }
            }
        }
        Ok(rows)
    })
    .unwrap();

    let local_bands = serial_band_map.local_slot(0);
    let serial_local_g = serial_g_map.local_slot(slot).unwrap();
    let mut actual = Vec::new();
    let mut expected = Vec::new();
    for rows in results {
        for (local_band, sa, global_g, actual_h) in rows {
            let global_band = local_bands[local_band];
            let row = serial_local_g.iter().position(|&g| g == global_g).unwrap();
            let idx = row + serial_h_shape[0] * (sa + spinor * global_band);
            actual.push(actual_h);
            expected.push(serial_h_data[idx]);
        }
    }
    let scale = max_abs_complex(&expected).max(1.0);
    let max_err = actual
        .iter()
        .zip(&expected)
        .map(|(a, b)| (*a - *b).norm())
        .fold(0.0f64, f64::max);
    assert!(
        max_err <= 1.0e-12 * scale,
        "pg>1 G-row split mismatch: max_err={max_err:e}, scale={scale:e}"
    );
}

#[test]
fn line_selective_fft_matches_full_box_apply_to_1e_12() {
    let species = synthetic::norm_conserving().unwrap();
    let basis = species_basis(&species);
    let cell = cell_with_atoms(
        [[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 6.0]],
        &[([0.0, 0.0, 0.0], 0), ([0.25, 0.25, 0.25], 0)],
    );
    let coarse = FftBox::new([14, 16, 18]).unwrap();
    let grid = ProcessGrid::serial();
    let slots = vec![KsId { k: 0, spin: 0 }, KsId { k: 1, spin: 0 }];
    let spheres = vec![
        Arc::new(Sphere::new([0.0, 0.0, 0.0], 2.0, GSphere::Full, &cell).unwrap()),
        Arc::new(Sphere::new([0.1, -0.2, 0.15], 2.0, GSphere::Full, &cell).unwrap()),
    ];
    let entries: Vec<(KsId, Arc<Sphere>)> = slots
        .iter()
        .enumerate()
        .map(|(s, id)| (*id, Arc::clone(&spheres[s])))
        .collect();
    let g_map = Arc::new(GMap::partition(&entries, &grid).unwrap());
    let maps: Vec<_> = slots
        .iter()
        .enumerate()
        .map(|(s, id)| {
            (
                *id,
                Arc::new(SphereBoxMap::coarse(Arc::clone(&spheres[s]), coarse).unwrap()),
            )
        })
        .collect();
    let table = ProjectorTable::new(
        &cell,
        std::slice::from_ref(&species),
        Arc::clone(&grid),
        Arc::clone(&g_map),
        &entries,
        2,
        6.0,
    )
    .unwrap();
    let modes = vec![
        ([1, 0, 0], Complex64::new(0.25, -0.1)),
        ([0, 1, -1], Complex64::new(-0.15, 0.2)),
    ];
    let band_map = BandMap::block_cyclic(&[4, 3], &grid, 1, false).unwrap();

    for spinor in [1usize, 2] {
        let d_blocks = hermitian_blocks(
            &[basis * spinor, basis * spinor],
            0x5151_0000 + spinor as u64,
        );
        let pot_parts = if spinor == 1 {
            let pot = mode_potential(coarse, 0.4, &modes);
            (pot.shape().to_vec(), pot.as_slice().unwrap().to_vec())
        } else {
            let [n0, n1, n2] = coarse.dims();
            let box_len = coarse.len();
            let v0 = mode_potential(coarse, 0.4, &modes);
            let vx = mode_potential(coarse, 0.12, &modes);
            let vy = mode_potential(coarse, -0.08, &modes);
            let vz = mode_potential(coarse, 0.19, &modes);
            let mut v_data = vec![0.0f64; box_len * 4];
            for (comp, field) in [&v0, &vx, &vy, &vz].iter().enumerate() {
                v_data[comp * box_len..(comp + 1) * box_len]
                    .copy_from_slice(field.as_slice().unwrap());
            }
            (vec![n0, n1, n2, 4], v_data)
        };
        for threads in [1usize, 2] {
            let engine = if threads == 1 {
                CpuEngine::serial()
            } else {
                let pool = tenferro_cpu::Pool::builder()
                    .threads(threads)
                    .build()
                    .unwrap();
                CpuEngine::try_new(pool).unwrap()
            };
            let mut op = PlaneWaveOperator::new(
                engine,
                coarse,
                &cell,
                spinor,
                tensor_from_parts(&pot_parts.0, &pot_parts.1),
                table.clone(),
                maps.clone(),
                d_blocks.clone(),
                2,
            )
            .unwrap();
            let psi = build_block(
                &spheres,
                &slots,
                &grid,
                &g_map,
                &band_map,
                spinor,
                1,
                1,
                0x1234_5678 + spinor as u64,
                true,
            );
            let mut h_new = build_block(
                &spheres, &slots, &grid, &g_map, &band_map, spinor, 1, 1, 111, true,
            );
            let mut h_old = build_block(
                &spheres, &slots, &grid, &g_map, &band_map, spinor, 1, 1, 222, true,
            );

            op.set_line_selective_fft(true);
            op.apply(&psi, &mut h_new, None).unwrap();
            op.set_line_selective_fft(false);
            op.apply(&psi, &mut h_old, None).unwrap();

            let shape = h_new.data().shape();
            let mut max_err = 0.0f64;
            let mut max_ref = 0.0f64;
            for (slot_idx, _) in slots.iter().enumerate() {
                let n_g = h_new.n_g()[slot_idx];
                let n_b = h_new.band_local(slot_idx);
                for b in 0..n_b {
                    for s in 0..spinor {
                        for row in 0..n_g {
                            let idx = row + shape[0] * (s + spinor * (b + shape[2] * slot_idx));
                            let a = h_new.data_slice()[idx];
                            let r = h_old.data_slice()[idx];
                            max_err = max_err.max((a - r).norm());
                            max_ref = max_ref.max(r.norm());
                        }
                    }
                }
            }
            let rel = max_err / max_ref.max(1.0);
            assert!(
                rel <= 1.0e-12,
                "line-selective vs full-box apply mismatch (spinor={spinor}, threads={threads}): max_err={max_err:e}, max_ref={max_ref:e}, rel={rel:e}"
            );
        }
    }
}

/// Tolerance of the per-chunk back projection against the per-atom path
/// (`atom_chunk_size = 1`), relative to the largest element of the per-atom
/// result.  The two differ only in how the projector terms of one H element are
/// grouped, so the difference is rounding: at most `4.1e-16` was seen.
const CHUNK_TOLERANCE: f64 = 1.0e-14;

/// Seven atoms of two species with 4 and 18 projectors.
///
/// With 3 atoms per chunk every full chunk mixes the species and the last chunk
/// holds one atom; with 4 the last chunk holds three.
struct MixedChunkCase {
    species: Vec<Species>,
    cell: Cell,
    coarse: FftBox,
    sphere: Arc<Sphere>,
    d_blocks: Vec<Vec<Complex64>>,
    n_projectors: usize,
    q_max: f64,
}

const MIXED_SLOT: KsId = KsId { k: 0, spin: 0 };

fn mixed_chunk_case(box_len: usize, cutoff: f64) -> MixedChunkCase {
    let small = synthetic::norm_conserving().unwrap();
    let mut large = small.clone();
    let s = large.projectors[0].clone();
    let p = large.projectors[1].clone();
    let mut d = p.clone();
    d.l = 2;
    large.projectors = vec![s.clone(), s, p.clone(), p, d.clone(), d];
    let species = vec![small, large];
    let atoms = [
        ([0.0, 0.0, 0.0], 0),
        ([0.25, 0.25, 0.25], 1),
        ([0.5, 0.1, 0.6], 1),
        ([0.75, 0.6, 0.3], 0),
        ([0.1, 0.7, 0.45], 1),
        ([0.6, 0.4, 0.9], 0),
        ([0.35, 0.85, 0.15], 0),
    ];
    let basis: Vec<usize> = atoms
        .iter()
        .map(|&(_, index)| species_basis(&species[index]))
        .collect();
    assert_eq!(basis, [4, 18, 18, 4, 18, 4, 4]);
    let cell = cell_with_atoms([[9.0, 0.0, 0.0], [0.0, 9.0, 0.0], [0.0, 0.0, 9.0]], &atoms);
    let sphere = Arc::new(Sphere::new([0.1, -0.2, 0.15], cutoff, GSphere::Full, &cell).unwrap());
    MixedChunkCase {
        species,
        coarse: FftBox::new([box_len; 3]).unwrap(),
        sphere,
        d_blocks: hermitian_blocks(&basis, 0x0111_2027_0102_0001),
        n_projectors: basis.iter().sum(),
        // `|G+k|^2 / 2 <= cutoff`; the radial table needs no larger margin here.
        q_max: (2.0 * cutoff).sqrt() + 1.0,
        cell,
    }
}

impl MixedChunkCase {
    fn entries(&self) -> Vec<(KsId, Arc<Sphere>)> {
        vec![(MIXED_SLOT, Arc::clone(&self.sphere))]
    }

    fn table(
        &self,
        grid: &Arc<ProcessGrid>,
        g_map: &Arc<GMap>,
        atom_chunk_size: usize,
    ) -> ProjectorTable {
        ProjectorTable::new(
            &self.cell,
            &self.species,
            Arc::clone(grid),
            Arc::clone(g_map),
            &self.entries(),
            atom_chunk_size,
            self.q_max,
        )
        .unwrap()
    }

    fn operator(
        &self,
        table: &ProjectorTable,
        threads: usize,
        with_d: bool,
    ) -> PlaneWaveOperator<f64> {
        let engine = if threads == 1 {
            CpuEngine::serial()
        } else {
            let pool = tenferro_cpu::Pool::builder()
                .threads(threads)
                .build()
                .unwrap();
            CpuEngine::try_new(pool).unwrap()
        };
        let mut d_blocks = self.d_blocks.clone();
        if !with_d {
            for value in d_blocks.iter_mut().flatten() {
                *value = Complex64::new(0.0, 0.0);
            }
        }
        let modes = [
            ([1, 0, 0], Complex64::new(0.4, -0.3)),
            ([0, 1, -1], Complex64::new(-0.2, 0.5)),
        ];
        let map = Arc::new(SphereBoxMap::coarse(Arc::clone(&self.sphere), self.coarse).unwrap());
        PlaneWaveOperator::new(
            engine,
            self.coarse,
            &self.cell,
            1,
            mode_potential(self.coarse, 0.6, &modes),
            table.clone(),
            vec![(MIXED_SLOT, map)],
            d_blocks,
            2,
        )
        .unwrap()
    }

    /// Random block with one padding row, so the H stride differs from `n_g`.
    fn random_block(
        &self,
        grid: &Arc<ProcessGrid>,
        g_map: &Arc<GMap>,
        n_bands: usize,
        seed: u64,
    ) -> WaveBlock<f64> {
        let band_map = BandMap::block_cyclic(&[n_bands], grid, 1, false).unwrap();
        build_block(
            &[Arc::clone(&self.sphere)],
            &[MIXED_SLOT],
            grid,
            g_map,
            &band_map,
            1,
            1,
            0,
            seed,
            false,
        )
    }
}

fn apply_to_new(op: &mut PlaneWaveOperator<f64>, psi: &WaveBlock<f64>) -> Vec<Complex64> {
    let shape = psi.data().shape().to_vec();
    let zeros = vec![Complex64::new(0.0, 0.0); psi.data_slice().len()];
    let mut h = WaveBlock::from_data(
        TypedTensor::from_vec_col_major([shape[0], shape[1], shape[2], shape[3]], zeros).unwrap(),
        psi.slots().to_vec(),
        GSphere::Full,
        1,
        Arc::clone(psi.grid()),
        Arc::clone(psi.g_owner()),
        BandMap::block_cyclic(&[psi.band_local(0)], psi.grid(), 1, false).unwrap(),
    )
    .unwrap();
    op.apply(psi, &mut h, None).unwrap();
    h.data_slice().to_vec()
}

fn max_diff(a: &[Complex64], b: &[Complex64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).norm())
        .fold(0.0, f64::max)
}

/// `nonlocal` is the largest element of the nonlocal part alone; it must be far
/// above the tolerance for the comparison to say anything about it.
fn assert_chunk_close(actual: &[Complex64], per_atom: &[Complex64], nonlocal: f64, what: &str) {
    let tolerance = CHUNK_TOLERANCE * max_abs_complex(per_atom);
    assert!(
        nonlocal > 1.0e9 * tolerance,
        "{what}: nonlocal part {nonlocal:e} is too small"
    );
    let diff = max_diff(actual, per_atom);
    assert!(
        diff <= tolerance,
        "{what}: max difference {diff:e} > {tolerance:e}"
    );
}

#[test]
fn chunked_back_projection_matches_per_atom_matrix_and_is_hermitian() {
    let case = mixed_chunk_case(12, 2.0);
    let n_g = case.sphere.len();
    let grid = ProcessGrid::serial();
    let g_map = Arc::new(GMap::partition(&case.entries(), &grid).unwrap());

    // The unit vectors as bands give the full H matrix, one column per band.
    let mut unit = case.random_block(&grid, &g_map, n_g, 1);
    let g_max = unit.data().shape()[0];
    assert_eq!(g_max, n_g + 1);
    for (index, value) in unit.data_mut().iter_mut().enumerate() {
        let on = index % g_max == index / g_max;
        *value = Complex64::new(if on { 1.0 } else { 0.0 }, 0.0);
    }
    // Fewer and more bands than threads, and a count that 4 does not divide.
    let blocks = [1usize, 3, 7, 30]
        .map(|n_bands| case.random_block(&grid, &g_map, n_bands, 40 + n_bands as u64));

    let tables = [1usize, 3, 4, 7, 16].map(|size| (size, case.table(&grid, &g_map, size)));
    for threads in [1usize, 4] {
        let mut per_atom = case.operator(&tables[0].1, threads, true);
        let mut without_d = case.operator(&tables[0].1, threads, false);
        let matrix_ref = apply_to_new(&mut per_atom, &unit);
        let matrix_scale = max_diff(&matrix_ref, &apply_to_new(&mut without_d, &unit));
        let block_refs: Vec<(Vec<Complex64>, f64)> = blocks
            .iter()
            .map(|psi| {
                let h = apply_to_new(&mut per_atom, psi);
                let scale = max_diff(&h, &apply_to_new(&mut without_d, psi));
                (h, scale)
            })
            .collect();

        for (atom_chunk_size, table) in &tables {
            let what = format!("threads {threads}, atom_chunk_size {atom_chunk_size}");
            let mut op = case.operator(table, threads, true);
            let matrix = apply_to_new(&mut op, &unit);
            assert_chunk_close(&matrix, &matrix_ref, matrix_scale, &what);
            for (psi, (h_ref, scale)) in blocks.iter().zip(&block_refs) {
                let h = apply_to_new(&mut op, psi);
                let n_bands = psi.band_local(0);
                assert_chunk_close(&h, h_ref, *scale, &format!("{what}, {n_bands} bands"));
            }
            // Hermiticity at the tolerance of the dense check in
            // `operator_matches_dense_each_term_together_and_is_hermitian`.
            let scale = max_abs_complex(&matrix).max(1.0);
            for col in 0..n_g {
                for row in 0..=col {
                    let a = matrix[row + g_max * col];
                    let b = matrix[col + g_max * row].conj();
                    assert!(
                        (a - b).norm() <= 1.0e-9 * scale,
                        "{what}: H not Hermitian at ({row},{col})"
                    );
                }
            }
            #[cfg(debug_assertions)]
            assert!(!op.nonlocal_g_row_split_taken(), "{what}: band path");
        }
    }
}

#[test]
fn chunked_back_projection_g_row_split_matches_per_atom() {
    // The projector table must reach the 4 MiB floor of the G-row split.
    let case = mixed_chunk_case(40, 24.0);
    let table_bytes = case.sphere.len() * case.n_projectors * std::mem::size_of::<Complex64>();
    assert!(table_bytes >= 4 << 20, "table has {table_bytes} bytes");
    let grid = ProcessGrid::serial();
    let g_map = Arc::new(GMap::partition(&case.entries(), &grid).unwrap());
    let psi = case.random_block(&grid, &g_map, 5, 77);
    // One thread has no split: it is the reference of the band path.
    let table = case.table(&grid, &g_map, 1);
    let serial = apply_to_new(&mut case.operator(&table, 1, true), &psi);
    let scale = max_diff(
        &serial,
        &apply_to_new(&mut case.operator(&table, 1, false), &psi),
    );
    let per_atom = apply_to_new(&mut case.operator(&table, 4, true), &psi);
    for atom_chunk_size in [3usize, 7] {
        let what = format!("G-row split, atom_chunk_size {atom_chunk_size}");
        let mut op = case.operator(&case.table(&grid, &g_map, atom_chunk_size), 4, true);
        let h = apply_to_new(&mut op, &psi);
        #[cfg(debug_assertions)]
        assert!(op.nonlocal_g_row_split_taken(), "{what}: split path");
        assert_chunk_close(&h, &per_atom, scale, &what);
        assert_chunk_close(&h, &serial, scale, &format!("{what}, against one thread"));
        assert_eq!(h, apply_to_new(&mut op, &psi), "{what}: repeated apply");
    }
}

#[test]
fn chunked_back_projection_matches_per_atom_with_split_g_column() {
    // `P_G = 2` keeps P per atom for the column sum and uses the separate back
    // projection of that path.
    ProcessGrid::run_simulated(2, 1, |grid| {
        let case = mixed_chunk_case(12, 2.0);
        let g_map = Arc::new(GMap::partition(&case.entries(), &grid)?);
        let psi = case.random_block(&grid, &g_map, 7, 90 + grid.rank_g() as u64);
        let tables = [1usize, 3, 4, 7].map(|size| (size, case.table(&grid, &g_map, size)));
        for threads in [1usize, 4] {
            let per_atom = apply_to_new(&mut case.operator(&tables[0].1, threads, true), &psi);
            let without_d = apply_to_new(&mut case.operator(&tables[0].1, threads, false), &psi);
            let scale = max_diff(&per_atom, &without_d);
            for (atom_chunk_size, table) in &tables[1..] {
                let h = apply_to_new(&mut case.operator(table, threads, true), &psi);
                let what = format!("P_G = 2, threads {threads}, atom_chunk_size {atom_chunk_size}");
                assert_chunk_close(&h, &per_atom, scale, &what);
            }
        }
        Ok(())
    })
    .unwrap();
}
