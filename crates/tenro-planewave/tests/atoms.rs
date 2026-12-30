mod common;

use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::path::PathBuf;
use std::sync::Arc;

use common::skewed_cell;
use tenferro_cpu::CpuEngine;
use tenferro_tensor::Complex64;
use tenro_atomdata::bessel::{BesselTransformTable, DEFAULT_Q_SPACING, radial_bessel_transform};
use tenro_atomdata::dataset;
use tenro_atomdata::reference::ReferenceFile;
use tenro_atomdata::species::Species;
use tenro_atomdata::synthetic;
use tenro_atomdata::upf;
use tenro_atomdata::{CubicSpline, HarmonicKind, RadialGrid, component_at, real_harmonics_into};
use tenro_crystal::{Atom, Cell};
use tenro_planewave::atoms::{
    ProjectorChunkSource, ProjectorTable, StartDensityWarning, VlocSum, VlocTable, start_density,
};
use tenro_planewave::{
    DenseFft, DenseLayout, FftBox, GField, GMap, GSphere, KsId, PlanewaveError, ProcessGrid,
    RealField, Sphere, g_to_real, real_to_g,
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

fn dense_setup(
    cell: &Cell,
    cutoff_ha: f64,
    box_dims: [usize; 3],
) -> (Arc<Sphere>, FftBox, DenseFft, CpuEngine) {
    let sphere = Arc::new(Sphere::density(cutoff_ha, cell).unwrap());
    let box_ = FftBox::new(box_dims).unwrap();
    let fft = DenseFft::new(DenseLayout::serial(), Arc::clone(&sphere), box_).unwrap();
    (sphere, box_, fft, CpuEngine::serial())
}

fn max_complex_abs(values: &[Complex64]) -> f64 {
    values
        .iter()
        .map(|value| value.re.hypot(value.im))
        .fold(0.0, f64::max)
}

#[test]
fn projector_chunks_match_formula_and_s_p_harmonic_order_and_signs() {
    let species = synthetic::norm_conserving().unwrap();
    let cell = cell_with_atoms(
        [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        &[
            ([0.0, 0.0, 0.0], 0),
            ([0.25, 0.1, 0.3], 0),
            ([0.5, 0.5, 0.5], 0),
        ],
    );
    let grid = ProcessGrid::serial();
    let slots = vec![
        KsId { k: 0, spin: 0 },
        KsId { k: 1, spin: 0 },
        KsId { k: 1, spin: 1 },
    ];
    let sphere0 = Arc::new(Sphere::new([0.0, 0.0, 0.0], 1.5, GSphere::Full, &cell).unwrap());
    let sphere1 = Arc::new(Sphere::new([0.1, -0.2, 0.3], 1.5, GSphere::Full, &cell).unwrap());
    let entries = vec![
        (slots[0], Arc::clone(&sphere0)),
        (slots[1], Arc::clone(&sphere1)),
        (slots[2], Arc::clone(&sphere1)),
    ];
    let g_map = Arc::new(GMap::partition(&entries, &grid).unwrap());
    let q_max = 2.0;
    let table = ProjectorTable::new(
        &cell,
        std::slice::from_ref(&species),
        Arc::clone(&grid),
        Arc::clone(&g_map),
        &entries,
        1,
        q_max,
    )
    .unwrap();
    assert_eq!(table.chunk_count(), 3);
    assert_eq!(table.slots(), slots.as_slice());

    let volume = cell.volume();
    let prefactor = 4.0 * PI / volume.sqrt();
    let reciprocal = *cell.reciprocal();
    let mut channel_tables = Vec::new();
    for channel in &species.projectors {
        channel_tables.push(
            BesselTransformTable::new(
                &species.grid,
                &channel.radial,
                channel.l,
                10.0,
                DEFAULT_Q_SPACING,
            )
            .unwrap(),
        );
    }
    let mut source = table.chunks();
    let mut chunk_count = 0usize;
    while let Some(chunk) = source.next_chunk().unwrap() {
        chunk_count += 1;
        assert_eq!(chunk.atom_count(), 1);
        assert_eq!(chunk.n_projectors(), 4);
        assert_eq!(chunk.atom_basis(), &[4]);
        assert_eq!(chunk.shape(), [chunk.g_max(), 4, 3]);
        let atom_index = chunk.atom_start();
        let atom = &cell.atoms()[atom_index];
        for (slot, id) in slots.iter().enumerate() {
            let sphere = if id.k == 0 {
                Arc::clone(&sphere0)
            } else {
                Arc::clone(&sphere1)
            };
            let valid = chunk.valid_rows(slot).unwrap();
            assert_eq!(valid, sphere.len());
            let global = chunk.global_g(slot).unwrap();
            assert_eq!(global, g_map.local_slot(*id).unwrap());
            let slice = chunk.slot_slice(slot).unwrap();
            for (row, &global_g) in global.iter().enumerate() {
                let g = sphere.g_vecs()[global_g];
                let q_frac = [
                    sphere.k_frac()[0] + f64::from(g[0]),
                    sphere.k_frac()[1] + f64::from(g[1]),
                    sphere.k_frac()[2] + f64::from(g[2]),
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
                let q_norm =
                    (q_cart[0] * q_cart[0] + q_cart[1] * q_cart[1] + q_cart[2] * q_cart[2]).sqrt();
                let phase_angle = -2.0
                    * PI
                    * (q_frac[0] * atom.position[0]
                        + q_frac[1] * atom.position[1]
                        + q_frac[2] * atom.position[2]);
                let phase = Complex64::new(phase_angle.cos(), phase_angle.sin());
                let mut column = 0usize;
                for (channel_index, channel) in species.projectors.iter().enumerate() {
                    let transform = channel_tables[channel_index].value(q_norm).unwrap();
                    let mut harmonics = vec![0.0; 2 * channel.l + 1];
                    if q_norm == 0.0 {
                        if channel.l == 0 {
                            harmonics[0] = 1.0 / (4.0 * PI).sqrt();
                        }
                    } else {
                        real_harmonics_into(channel.l, q_cart, &mut harmonics).unwrap();
                    }
                    let phase_factor = match channel.l % 4 {
                        0 => Complex64::new(1.0, 0.0),
                        1 => Complex64::new(0.0, -1.0),
                        2 => Complex64::new(-1.0, 0.0),
                        _ => Complex64::new(0.0, 1.0),
                    };
                    for harmonic in harmonics {
                        let amplitude = prefactor * harmonic * transform;
                        let rotated = Complex64::new(
                            phase_factor.re * phase.re - phase_factor.im * phase.im,
                            phase_factor.re * phase.im + phase_factor.im * phase.re,
                        );
                        let expected =
                            Complex64::new(rotated.re * amplitude, rotated.im * amplitude);
                        let actual = slice[row + chunk.g_max() * column];
                        assert!(
                            (actual.re - expected.re).abs() < 1e-9
                                && (actual.im - expected.im).abs() < 1e-9,
                            "slot {slot} row {row} column {column}: actual {actual:?}, expected {expected:?}"
                        );
                        column += 1;
                    }
                }
                assert_eq!(column, chunk.n_projectors());
            }
        }
    }
    assert_eq!(chunk_count, 3);
    source.reset();
    assert!(source.next_chunk().unwrap().is_some());

    // s-p order and signs: q along +x, +y, +z hits one p component each.
    let axis_cell = cell_with_atoms(
        [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        &[([0.0, 0.0, 0.0], 0)],
    );
    let axis_sphere =
        Arc::new(Sphere::new([0.0, 0.0, 0.0], 0.7, GSphere::Full, &axis_cell).unwrap());
    let axis_slots = [KsId { k: 0, spin: 0 }];
    let axis_entries = vec![(axis_slots[0], Arc::clone(&axis_sphere))];
    let axis_map = Arc::new(GMap::partition(&axis_entries, &grid).unwrap());
    let axis_table = ProjectorTable::new(
        &axis_cell,
        std::slice::from_ref(&species),
        Arc::clone(&grid),
        axis_map,
        &axis_entries,
        1,
        2.0,
    )
    .unwrap();
    let mut axis_source = axis_table.chunks();
    let axis_chunk = axis_source.next_chunk().unwrap().unwrap();
    let axis_slice = axis_chunk.slot_slice(0).unwrap();
    let g_max = axis_chunk.g_max();
    for row in 0..axis_chunk.valid_rows(0).unwrap() {
        let g = axis_sphere.g_vecs()[axis_chunk.global_g(0).unwrap()[row]];
        // Column 0 is s; columns 1, 2, 3 are p_x, p_y, p_z.
        if g == [1, 0, 0] {
            assert!(axis_slice[row + g_max].im < -1e-6);
            assert!(axis_slice[row + g_max * 2].norm() < 1e-9);
            assert!(axis_slice[row + g_max * 3].norm() < 1e-9);
        } else if g == [0, 1, 0] {
            assert!(axis_slice[row + g_max].norm() < 1e-9);
            assert!(axis_slice[row + g_max * 2].im < -1e-6);
            assert!(axis_slice[row + g_max * 3].norm() < 1e-9);
        } else if g == [0, 0, 1] {
            assert!(axis_slice[row + g_max].norm() < 1e-9);
            assert!(axis_slice[row + g_max * 2].norm() < 1e-9);
            assert!(axis_slice[row + g_max * 3].im < -1e-6);
        }
    }
}

fn reference_dir() -> Option<(PathBuf, bool)> {
    if let Some(dir) = std::env::var_os("TENRO_REFERENCE_DIR") {
        let base = PathBuf::from(dir);
        assert!(
            base.is_dir(),
            "TENRO_REFERENCE_DIR is set to {}, which is not a directory",
            base.display()
        );
        return Some((base, true));
    }
    let base =
        std::env::var_os("HOME").map(|home| PathBuf::from(home).join("work/tenro-ref/p68.3"))?;
    if base.is_dir() {
        Some((base, false))
    } else {
        None
    }
}

fn stored_reference(case: &str) -> Option<ReferenceFile> {
    let (dir, required) = reference_dir()?;
    let path = dir
        .join(format!("stage2-gate-{case}-lda"))
        .join(format!("stage2-gate-{case}-lda.ref"));
    if !path.is_file() {
        assert!(
            !required,
            "TENRO_REFERENCE_DIR is set, but stored reference {} is missing",
            path.display()
        );
        eprintln!("skipping: stored reference {} is missing", path.display());
        return None;
    }
    Some(ReferenceFile::read_file(&path).unwrap())
}

fn stored_species(filename: &str) -> Option<Species> {
    let Some(path) = dataset::test_file(filename).expect("dataset lookup") else {
        eprintln!("skipping: dataset {filename} is missing");
        return None;
    };
    Some(upf::from_file(&path).expect("dataset reads"))
}

fn read_common_cell(record: &tenro_atomdata::reference::Record) -> Cell {
    let num_atoms = record.integer("num_atoms").unwrap() as usize;
    let num_types = record.integer("num_atom_types").unwrap() as usize;
    let lattice = record.expect_f64_shape("lattice_vectors", &[3, 3]).unwrap();
    let positions = record
        .expect_f64_shape("atom_positions_fractional", &[num_atoms, 3])
        .unwrap();
    let type_of_atom = record
        .expect_i64_shape("atom_type_of_atom", &[num_atoms])
        .unwrap();
    assert_eq!(num_types, 1, "stored cases have one atom type");
    let atoms: Vec<Atom> = (0..num_atoms)
        .map(|atom| {
            let p = &positions[3 * atom..3 * atom + 3];
            Atom::new([p[0], p[1], p[2]], type_of_atom[atom] as usize).unwrap()
        })
        .collect();
    Cell::new(
        [
            [lattice[0], lattice[1], lattice[2]],
            [lattice[3], lattice[4], lattice[5]],
            [lattice[6], lattice[7], lattice[8]],
        ],
        atoms,
    )
    .unwrap()
}

fn our_mu_for_sirius(l: usize, m: i64) -> (usize, f64) {
    if m == 0 {
        let mu = (0..2 * l + 1)
            .find(|&mu| component_at(l, mu).unwrap().kind == HarmonicKind::Zero)
            .unwrap();
        (mu, 1.0)
    } else if m > 0 {
        let mu = (0..2 * l + 1)
            .find(|&mu| {
                let c = component_at(l, mu).unwrap();
                c.kind == HarmonicKind::Cos && c.m == m as usize
            })
            .unwrap();
        let sign = if m % 2 == 0 { 1.0 } else { -1.0 };
        (mu, sign)
    } else {
        let m_abs = (-m) as usize;
        let mu = (0..2 * l + 1)
            .find(|&mu| {
                let c = component_at(l, mu).unwrap();
                c.kind == HarmonicKind::Sin && c.m == m_abs
            })
            .unwrap();
        (mu, -1.0)
    }
}

#[test]
fn projector_values_match_stored_sirius_records() {
    let cases = [
        ("nc", "Si.pw-mt_fhi.UPF"),
        ("us", "Si.pz-n-rrkjus_psl.0.1.UPF"),
        ("paw", "Si.pz-n-kjpaw_psl.0.1.UPF"),
    ];
    let mut checked = 0usize;
    for (case, filename) in cases {
        let Some(reference) = stored_reference(case) else {
            continue;
        };
        let Some(species) = stored_species(filename) else {
            continue;
        };
        let record = reference.record("projectors").unwrap();
        let cell = read_common_cell(record);
        let num_atoms = record.integer("num_atoms").unwrap() as usize;
        let num_types = record.integer("num_atom_types").unwrap() as usize;
        let atom_basis = record
            .expect_i64_shape("atom_basis_size", &[num_atoms])
            .unwrap();
        let type_of_atom = record
            .expect_i64_shape("atom_type_of_atom", &[num_atoms])
            .unwrap();
        let type_nbf = record
            .expect_i64_shape("atom_type_nbf", &[num_types])
            .unwrap();
        let mut indexb_l = Vec::new();
        let mut indexb_m = Vec::new();
        let mut indexb_idxrf = Vec::new();
        for (t, &nbf) in type_nbf.iter().enumerate().take(num_types) {
            let nbf = nbf as usize;
            indexb_l.push(
                record
                    .expect_i64_shape(&format!("atom_type.{t}_indexb_l"), &[nbf])
                    .unwrap()
                    .to_vec(),
            );
            indexb_m.push(
                record
                    .expect_i64_shape(&format!("atom_type.{t}_indexb_m"), &[nbf])
                    .unwrap()
                    .to_vec(),
            );
            indexb_idxrf.push(
                record
                    .expect_i64_shape(&format!("atom_type.{t}_indexb_idxrf"), &[nbf])
                    .unwrap()
                    .to_vec(),
            );
        }
        let gk_cutoff = record.scalar("gk_cutoff").unwrap();
        let kpoints = record
            .expect_f64_shape("kpoints_fractional", &[1, 3])
            .unwrap();
        let k_frac = [kpoints[0], kpoints[1], kpoints[2]];
        let ngk = record.integer("projector_0_num_gkvec").unwrap() as usize;
        let gk_miller = record
            .expect_i64_shape("projector_0_gkvec_miller", &[ngk, 3])
            .unwrap();
        let ref_values = record
            .expect_c128_shape(
                "projector_0_values",
                &[ngk, num_atoms * atom_basis[0] as usize],
            )
            .unwrap();
        let max_abs = ref_values
            .iter()
            .map(|value| value.re.hypot(value.im))
            .fold(0.0, f64::max);
        let tolerance = 1.0e-6 * max_abs;

        let sphere = Arc::new(
            Sphere::new(k_frac, 0.5 * gk_cutoff * gk_cutoff, GSphere::Full, &cell).unwrap(),
        );
        assert_eq!(
            sphere.len(),
            ngk,
            "{case}: sphere G count differs from stored record"
        );
        let mut ref_row = BTreeMap::new();
        for row in 0..ngk {
            ref_row.insert(
                [
                    gk_miller[3 * row],
                    gk_miller[3 * row + 1],
                    gk_miller[3 * row + 2],
                ],
                row,
            );
        }
        let grid = ProcessGrid::serial();
        let id = KsId { k: 0, spin: 0 };
        let entries = vec![(id, Arc::clone(&sphere))];
        let g_map = Arc::new(GMap::partition(&entries, &grid).unwrap());
        let reciprocal = *cell.reciprocal();
        let mut max_q = 0.0f64;
        for &g in sphere.g_vecs() {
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
            max_q = max_q.max(
                (q_cart[0] * q_cart[0] + q_cart[1] * q_cart[1] + q_cart[2] * q_cart[2]).sqrt(),
            );
        }
        let table = ProjectorTable::new(
            &cell,
            std::slice::from_ref(&species),
            Arc::clone(&grid),
            g_map,
            &entries,
            1,
            max_q + 1.0e-9,
        )
        .unwrap();
        let total_beta: usize = atom_basis.iter().map(|&value| value as usize).sum();
        let mut atom_column_offset = Vec::with_capacity(num_atoms);
        let mut running = 0usize;
        for &nbf in atom_basis {
            atom_column_offset.push(running);
            running += nbf as usize;
        }
        let mut max_diff = 0.0f64;
        let mut source = table.chunks();
        while let Some(chunk) = source.next_chunk().unwrap() {
            for atom in chunk.atom_start()..chunk.atom_start() + chunk.atom_count() {
                let local_atom = atom - chunk.atom_start();
                let atom_col = chunk.atom_basis()[..local_atom].iter().sum::<usize>();
                let t = type_of_atom[atom] as usize;
                let mut channel_offset = vec![0usize; species.projectors.len()];
                let mut offset = 0usize;
                for (channel_index, channel) in species.projectors.iter().enumerate() {
                    channel_offset[channel_index] = offset;
                    offset += 2 * channel.l + 1;
                }
                let row_global = chunk.global_g(0).unwrap();
                for (row, &global_g) in row_global.iter().enumerate() {
                    let g = sphere.g_vecs()[global_g];
                    let ref_index = ref_row[&[i64::from(g[0]), i64::from(g[1]), i64::from(g[2])]];
                    for xi in 0..atom_basis[atom] as usize {
                        let l = indexb_l[t][xi] as usize;
                        let m = indexb_m[t][xi];
                        let idxrf = indexb_idxrf[t][xi] as usize;
                        assert_eq!(species.projectors[idxrf].l, l);
                        let (mu, sign) = our_mu_for_sirius(l, m);
                        let our_col = atom_col + channel_offset[idxrf] + mu;
                        let actual = chunk.value(0, row, our_col).unwrap();
                        let expected_ref =
                            ref_values[ref_index * total_beta + atom_column_offset[atom] + xi];
                        let expected =
                            Complex64::new(sign * expected_ref.re, sign * expected_ref.im);
                        let diff = (actual.re - expected.re).hypot(actual.im - expected.im);
                        max_diff = max_diff.max(diff);
                        assert!(
                            diff <= tolerance,
                            "{case}: projector mismatch atom {atom} column {xi} row {row}: actual {actual:?}, expected {expected:?}, diff {diff:e} > {tolerance:e}"
                        );
                    }
                }
            }
        }
        eprintln!("{case}: projectors max diff {max_diff:e} (tolerance {tolerance:e})");
        checked += 1;
    }
    if checked == 0 {
        eprintln!("skipping: no stored projector references or datasets available");
    }
}

#[test]
fn vloc_tables_match_stored_sirius_records() {
    let cases = [
        ("nc", "Si.pw-mt_fhi.UPF"),
        ("us", "Si.pz-n-rrkjus_psl.0.1.UPF"),
        ("paw", "Si.pz-n-kjpaw_psl.0.1.UPF"),
    ];
    let mut checked = 0usize;
    for (case, filename) in cases {
        let Some(reference) = stored_reference(case) else {
            continue;
        };
        let Some(species) = stored_species(filename) else {
            continue;
        };
        let record = reference.record("vloc").unwrap();
        let last_index = record.integer("vloc_type_0_last_index").unwrap() as usize;
        let q_max = record.scalar("vloc_type_0_qmax").unwrap();
        let zero_ref = record.scalar("vloc_type_0_zero").unwrap();
        let r_ref = record
            .expect_f64_shape("vloc_type_0_r", &[last_index + 1])
            .unwrap();
        let vr_ref = record
            .expect_f64_shape("vloc_type_0_vr", &[last_index + 1])
            .unwrap();
        for (index, (&r, &vr)) in r_ref.iter().zip(vr_ref).enumerate() {
            assert!(
                (species.grid.r()[index] - r).abs() < 1e-10,
                "{case}: radial grid differs at {index}"
            );
            assert!(
                (species.local.radial[index] - vr).abs() < 1e-10,
                "{case}: local potential differs at {index}"
            );
        }
        let mut truncated = species.clone();
        truncated.grid = RadialGrid::new(
            species.grid.r()[..=last_index].to_vec(),
            species.grid.dr_di()[..=last_index].to_vec(),
        )
        .unwrap();
        truncated.local.radial = species.local.radial[..=last_index].to_vec();
        let table = VlocTable::new(&truncated, q_max).unwrap();
        let zero_diff = (table.zero_bracket() - zero_ref).abs();
        assert!(
            zero_diff < 1e-6,
            "{case}: V_loc(0) bracket {} differs from stored {} by {zero_diff:e}",
            table.zero_bracket(),
            zero_ref
        );
        let num_gvec = record.integer("num_gvec").unwrap() as usize;
        let gvec_cart = record
            .expect_f64_shape("gvec_cartesian", &[num_gvec, 3])
            .unwrap();
        let q_first_shell = (0..num_gvec)
            .map(|i| {
                let g = &gvec_cart[3 * i..3 * i + 3];
                (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt()
            })
            .filter(|&q| q > 0.0)
            .fold(f64::INFINITY, f64::min);
        assert!(q_first_shell.is_finite() && q_first_shell > 0.0);
        let q_values = record.f64_array("vloc_type_0_q_nonzero").unwrap().1;
        let values = record.f64_array("vloc_type_0_value_nonzero").unwrap().1;
        // Take the field-rule scale only over q >= the first G shell so the
        // small-q Coulomb singularity does not inflate the tolerance.
        let max_abs = q_values
            .iter()
            .zip(values)
            .filter(|&(&q, _)| q >= q_first_shell)
            .map(|(_, &value)| value.abs())
            .fold(0.0, f64::max);
        assert!(max_abs > 0.0);
        let tolerance = 1.0e-6 * max_abs;
        let mut max_diff = 0.0f64;
        for (&q, &expected) in q_values.iter().zip(values) {
            let actual = table.radial_bracket(q).unwrap();
            let diff = (actual - expected).abs();
            max_diff = max_diff.max(diff);
            assert!(
                diff <= tolerance,
                "{case}: V_loc bracket at q={q} differs: actual {actual:e}, expected {expected:e}, diff {diff:e} > {tolerance:e}"
            );
        }
        let err = table.radial_bracket(q_max + 1.0e-3).unwrap_err();
        assert!(matches!(err, PlanewaveError::QOutOfRange { .. }));
        eprintln!(
            "{case}: V_loc zero diff {zero_diff:e}, max bracket diff {max_diff:e} (tolerance {tolerance:e})"
        );
        checked += 1;
    }
    if checked == 0 {
        eprintln!("skipping: no stored vloc references or datasets available");
    }
}

#[test]
fn vloc_direct_quadrature_translation_and_permutation() {
    let species = synthetic::norm_conserving().unwrap();
    let z = species.z_valence;
    let grid = species.grid.clone();
    let mut short_values = Vec::with_capacity(grid.len());
    let mut zero_values = Vec::with_capacity(grid.len());
    for (&r, &v) in grid.r().iter().zip(&species.local.radial) {
        short_values.push(if r == 0.0 {
            v + z * 2.0 / PI.sqrt()
        } else {
            v + z * tsci_specials::erf(r) / r
        });
        zero_values.push(r * r * v + z * r);
    }
    let q_max = 5.0;
    let table = VlocTable::new(&species, q_max).unwrap();
    assert_eq!(table.q_max(), q_max);
    let zero_direct = radial_bessel_transform(&grid, &short_values, 0, 0.0).unwrap() + z / 4.0;
    assert!(
        (table.zero_bracket() - zero_direct).abs() < 1e-8,
        "V_loc(0) direct difference: {} vs {zero_direct}",
        table.zero_bracket()
    );
    let zero_spline = CubicSpline::new(&grid, &zero_values)
        .unwrap()
        .integrate(0)
        .unwrap();
    assert!((table.zero_bracket() - zero_spline).abs() < 1e-12);
    for q in [1.0e-4, 0.01357, 0.34567, 1.23456, 2.71, 3.0, 4.321, 5.0] {
        let transform = radial_bessel_transform(&grid, &short_values, 0, q).unwrap();
        let coulomb = z * (-q * q / 4.0).exp() / (q * q);
        let expected = transform - coulomb;
        let actual = table.radial_bracket(q).unwrap();
        if q < 0.1 {
            // Absolute bound on the regular short-range part so the 1/q^2
            // Coulomb term at small q cannot mask errors.
            let actual_short = actual + coulomb;
            assert!(
                (actual_short - transform).abs() < 1.0e-6,
                "V_loc short-range part at q={q}: actual {actual_short:e}, direct {transform:e}"
            );
        } else {
            assert!(
                (actual - expected).abs() < 1.0e-9 * expected.abs().max(1.0),
                "V_loc bracket at q={q}: actual {actual:e}, direct {expected:e}"
            );
        }
    }
    let err = table.radial_bracket(q_max + 1.0e-4).unwrap_err();
    assert!(matches!(err, PlanewaveError::QOutOfRange { .. }));

    // Two species with different potentials, then translation and permutation.
    let species_a = species.clone();
    let mut species_b = species.clone();
    species_b.local.radial = species_b.local.radial.iter().map(|&v| 0.6 * v).collect();
    species_b.z_valence *= 0.6;
    let lattice = [[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]];
    let cell = cell_with_atoms(lattice, &[([0.0, 0.0, 0.0], 0), ([0.23, 0.31, 0.17], 1)]);
    let sphere = Arc::new(Sphere::density(2.0, &cell).unwrap());
    let q_max_sum = 3.0;
    let sum = VlocSum::new(&cell, &[species_a.clone(), species_b.clone()], q_max_sum).unwrap();
    let field = sum.evaluate(Arc::clone(&sphere)).unwrap();
    let g0 = sphere.g0_index().unwrap();
    let expected_zero = 4.0 * PI / cell.volume()
        * (sum.tables()[0].zero_bracket() + sum.tables()[1].zero_bracket());
    assert!((field.data_slice()[g0].re - expected_zero).abs() < 1e-12);
    assert!(field.data_slice()[g0].im.abs() < 1e-14);
    let max_abs = max_complex_abs(field.data_slice());

    let shift = [0.13, -0.27, 0.41];
    let translated = cell_with_atoms(
        lattice,
        &[
            ([shift[0], shift[1], shift[2]], 0),
            ([0.23 + shift[0], 0.31 + shift[1], 0.17 + shift[2]], 1),
        ],
    );
    let sum_t = VlocSum::new(
        &translated,
        &[species_a.clone(), species_b.clone()],
        q_max_sum,
    )
    .unwrap();
    let field_t = sum_t.evaluate(Arc::clone(&sphere)).unwrap();
    for (row, &g) in sphere.g_vecs().iter().enumerate() {
        let angle = -2.0
            * PI
            * (f64::from(g[0]) * shift[0]
                + f64::from(g[1]) * shift[1]
                + f64::from(g[2]) * shift[2]);
        let phase = Complex64::new(angle.cos(), angle.sin());
        let expected = Complex64::new(
            field.data_slice()[row].re * phase.re - field.data_slice()[row].im * phase.im,
            field.data_slice()[row].re * phase.im + field.data_slice()[row].im * phase.re,
        );
        let actual = field_t.data_slice()[row];
        assert!(
            (actual.re - expected.re).hypot(actual.im - expected.im) < 1e-12 * max_abs,
            "translation phase mismatch at row {row}"
        );
    }
    let norm_original: f64 = field
        .data_slice()
        .iter()
        .map(|value| value.re * value.re + value.im * value.im)
        .sum();
    let norm_translated: f64 = field_t
        .data_slice()
        .iter()
        .map(|value| value.re * value.re + value.im * value.im)
        .sum();
    assert!((norm_original - norm_translated).abs() < 1e-12 * max_abs * max_abs);

    let permuted = cell_with_atoms(lattice, &[([0.23, 0.31, 0.17], 1), ([0.0, 0.0, 0.0], 0)]);
    let sum_p = VlocSum::new(
        &permuted,
        &[species_a.clone(), species_b.clone()],
        q_max_sum,
    )
    .unwrap();
    let field_p = sum_p.evaluate(Arc::clone(&sphere)).unwrap();
    for (row, (a, b)) in field
        .data_slice()
        .iter()
        .zip(field_p.data_slice())
        .enumerate()
    {
        assert!(
            (a.re - b.re).hypot(a.im - b.im) < 1e-12 * max_abs,
            "permutation changed V_loc at row {row}"
        );
    }
    assert_eq!(
        sum.structure_factors().positions(),
        cell.atoms()
            .iter()
            .map(|atom| atom.position)
            .collect::<Vec<_>>()
            .as_slice()
    );
    let small_sum = VlocSum::new(&cell, &[species_a, species_b], 0.5).unwrap();
    let err = small_sum.evaluate(Arc::clone(&sphere)).unwrap_err();
    assert!(matches!(err, PlanewaveError::QOutOfRange { .. }));
}

#[test]
fn start_density_electron_number_projection_and_box_map() {
    let species = synthetic::norm_conserving().unwrap();
    let cell = cell_with_atoms(
        [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        &[([0.0, 0.0, 0.0], 0), ([0.25, 0.25, 0.25], 0)],
    );
    let (sphere, box_, mut fft, mut engine) = dense_setup(&cell, 2.0, [8, 8, 8]);
    let electron_number = 2.0 * species.z_valence;
    let start = start_density(
        &mut engine,
        &mut fft,
        &cell,
        std::slice::from_ref(&species),
        electron_number,
        true,
    )
    .unwrap();
    assert_eq!(start.warning(), None);
    assert!(start.is_neutral());
    assert_eq!(start.electron_number(), electron_number);
    let c = start.factor_c();
    assert!((c - 1.0).abs() < 1e-5, "c = {c}");
    let omega = cell.volume();
    let g0 = sphere.g0_index().unwrap();
    let g_data = start.g_field().data_slice();
    assert!((omega * g_data[g0].re - electron_number).abs() < 1e-9);
    assert!(g_data[g0].im.abs() < 1e-12);
    let real = start.real_field();
    assert_eq!(real.box_(), box_);
    let average = real.data_slice().iter().sum::<f64>() / box_.len() as f64;
    assert!((omega * average - electron_number).abs() < 1e-8);

    // Compare the G components with direct quadrature of PP_RHOATOM and the
    // book's structure factor.
    let density_values: Vec<f64> = species
        .atomic
        .density
        .iter()
        .map(|&density| 4.0 * PI * density)
        .collect();
    let reciprocal = *cell.reciprocal();
    for (row, &g) in sphere.g_vecs().iter().enumerate() {
        let q_frac = [f64::from(g[0]), f64::from(g[1]), f64::from(g[2])];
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
        let q_norm = (q_cart[0] * q_cart[0] + q_cart[1] * q_cart[1] + q_cart[2] * q_cart[2]).sqrt();
        let transform = radial_bessel_transform(&species.grid, &density_values, 0, q_norm).unwrap();
        let mut sum = Complex64::new(0.0, 0.0);
        for atom in cell.atoms() {
            let angle = -2.0
                * PI
                * (q_frac[0] * atom.position[0]
                    + q_frac[1] * atom.position[1]
                    + q_frac[2] * atom.position[2]);
            let phase = Complex64::new(angle.cos(), angle.sin());
            sum.re += transform * phase.re;
            sum.im += transform * phase.im;
        }
        let expected = Complex64::new(c / omega * sum.re, c / omega * sum.im);
        let actual = g_data[row];
        assert!(
            (actual.re - expected.re).hypot(actual.im - expected.im) < 1e-8,
            "start density G mismatch at row {row}: {actual:?} vs {expected:?}"
        );
    }

    // Compare the real field with the explicit sum over the density sphere.
    let [n0, n1, n2] = box_.dims();
    for &[i0, i1, i2] in &[[0usize, 0, 0], [1, 2, 3], [3, 1, 4], [5, 6, 7]] {
        let r = [
            i0 as f64 / n0 as f64,
            i1 as f64 / n1 as f64,
            i2 as f64 / n2 as f64,
        ];
        let mut expected = 0.0;
        for (row, &g) in sphere.g_vecs().iter().enumerate() {
            let angle = 2.0
                * PI
                * (f64::from(g[0]) * r[0] + f64::from(g[1]) * r[1] + f64::from(g[2]) * r[2]);
            expected += g_data[row].re * angle.cos() - g_data[row].im * angle.sin();
        }
        let flat = i0 + n0 * (i1 + n1 * i2);
        let actual = real.data_slice()[flat];
        assert!(
            (actual - expected).abs() < 1e-9,
            "dense box mismatch at ({i0},{i1},{i2}): {actual} vs {expected}"
        );
    }

    // The same G field goes through the T2.1 map and back.
    let mut back = GField::zeros(Arc::clone(&sphere), 1).unwrap();
    real_to_g(&mut fft, &mut engine, real, &mut back).unwrap();
    for (a, b) in g_data.iter().zip(back.data_slice()) {
        assert!((a.re - b.re).hypot(a.im - b.im) < 1e-10);
    }
    let mut again = RealField::zeros(box_, 1).unwrap();
    g_to_real(&mut fft, &mut engine, start.g_field(), &mut again).unwrap();
    assert_eq!(again.data_slice(), real.data_slice());
}

#[test]
fn start_density_warning_missing_density_and_signed_density() {
    let base = synthetic::norm_conserving().unwrap();
    let cell = cell_with_atoms(
        [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        &[([0.0, 0.0, 0.0], 0)],
    );
    let (_, _, mut fft, mut engine) = dense_setup(&cell, 1.0, [8, 8, 8]);
    let electron_number = base.z_valence;

    // Scale the atomic density so that c differs from 1 by more than 0.05.
    let mut scaled = base.clone();
    scaled.atomic.density = scaled
        .atomic
        .density
        .iter()
        .map(|&value| 0.8 * value)
        .collect();
    let neutral = start_density(
        &mut engine,
        &mut fft,
        &cell,
        std::slice::from_ref(&scaled),
        electron_number,
        true,
    )
    .unwrap();
    let c = neutral.factor_c();
    assert!(c > 1.2 && c < 1.3, "c = {c}");
    match neutral.warning() {
        Some(StartDensityWarning::DensityFactor { c: warned }) => {
            assert!((warned - c).abs() < 1e-15);
        }
        other => panic!("expected DensityFactor warning, got {other:?}"),
    }
    assert!(
        StartDensityWarning::DensityFactor { c }
            .to_string()
            .contains("0.05")
    );
    let nonneutral = start_density(
        &mut engine,
        &mut fft,
        &cell,
        std::slice::from_ref(&scaled),
        electron_number,
        false,
    )
    .unwrap();
    assert_eq!(nonneutral.warning(), None);
    assert!(!nonneutral.is_neutral());
    let omega = cell.volume();
    let g0 = fft.sphere().g0_index().unwrap();
    assert!((omega * nonneutral.g_field().data_slice()[g0].re - electron_number).abs() < 1e-9);

    let mut missing = base.clone();
    missing.atomic.density.clear();
    let err = start_density(
        &mut engine,
        &mut fft,
        &cell,
        std::slice::from_ref(&missing),
        electron_number,
        true,
    )
    .unwrap_err();
    assert!(matches!(
        err,
        PlanewaveError::MissingAtomicDensity { species: 0 }
    ));
    let err = start_density(
        &mut engine,
        &mut fft,
        &cell,
        std::slice::from_ref(&base),
        f64::NAN,
        true,
    )
    .unwrap_err();
    assert!(matches!(err, PlanewaveError::InvalidElectronNumber { .. }));

    // A signed atomic density with positive total charge is kept unclipped.
    let mut signed = base.clone();
    let raw: Vec<f64> = signed
        .grid
        .r()
        .iter()
        .map(|&r| (-r * r).exp() * (1.0 - 0.5 * r * r))
        .collect();
    let weighted: Vec<f64> = raw
        .iter()
        .zip(signed.grid.r())
        .map(|(&value, &r)| 4.0 * PI * r * r * value)
        .collect();
    let norm = signed.grid.integrate(&weighted).unwrap();
    signed.atomic.density = raw
        .into_iter()
        .map(|value| signed.z_valence * value / norm)
        .collect();
    let signed_cell = cell_with_atoms(
        [[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 6.0]],
        &[([0.0, 0.0, 0.0], 0)],
    );
    let (_, _, mut signed_fft, mut signed_engine) = dense_setup(&signed_cell, 3.0, [12, 12, 12]);
    let start = start_density(
        &mut signed_engine,
        &mut signed_fft,
        &signed_cell,
        std::slice::from_ref(&signed),
        signed.z_valence,
        true,
    )
    .unwrap();
    let min = start
        .real_field()
        .data_slice()
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    assert!(
        min < -1e-4,
        "signed start density should have negative values, got min {min}"
    );
    let omega = signed_cell.volume();
    let g0 = signed_fft.sphere().g0_index().unwrap();
    assert!((omega * start.g_field().data_slice()[g0].re - signed.z_valence).abs() < 1e-8);
}

#[test]
fn projector_chunks_under_simulated_ranks_and_uneven_g_parts() {
    let species = synthetic::norm_conserving().unwrap();
    let lattice = *skewed_cell().lattice();
    let cell = cell_with_atoms(
        lattice,
        &[
            ([0.0, 0.0, 0.0], 0),
            ([0.21, 0.37, 0.13], 0),
            ([0.41, 0.07, 0.33], 0),
        ],
    );
    let species_list = vec![species];
    let slots = vec![KsId { k: 0, spin: 0 }, KsId { k: 1, spin: 1 }];
    let sphere0 = Arc::new(Sphere::new([0.0, 0.0, 0.0], 0.8, GSphere::Full, &cell).unwrap());
    let sphere1 = Arc::new(Sphere::new([0.1, -0.2, 0.3], 1.0, GSphere::Full, &cell).unwrap());
    let q_max = 2.0;

    let mut baseline: BTreeMap<(KsId, usize, usize, usize, usize), Complex64> = BTreeMap::new();
    for (p_g, p_b) in [(1usize, 1usize), (1, 2), (2, 1), (2, 2), (3, 2)] {
        let cell_ref = &cell;
        let species_ref = &species_list;
        let slots_ref = &slots;
        let sphere0_c = Arc::clone(&sphere0);
        let sphere1_c = Arc::clone(&sphere1);
        let results = ProcessGrid::run_simulated(p_g, p_b, move |grid| {
            let entries = vec![
                (slots_ref[0], Arc::clone(&sphere0_c)),
                (slots_ref[1], Arc::clone(&sphere1_c)),
            ];
            let g_map = Arc::new(GMap::partition(&entries, &grid)?);
            let table = ProjectorTable::new(
                cell_ref,
                species_ref,
                Arc::clone(&grid),
                g_map,
                &entries,
                2,
                q_max,
            )?;
            let mut source = table.chunks();
            let mut rows = Vec::new();
            while let Some(chunk) = source.next_chunk()? {
                for (slot, id) in slots_ref.iter().enumerate() {
                    let global = chunk.global_g(slot)?;
                    let valid = chunk.valid_rows(slot)?;
                    for (row, &global_g) in global.iter().take(valid).enumerate() {
                        for projector in 0..chunk.n_projectors() {
                            let value = chunk.value(slot, row, projector)?;
                            rows.push((
                                *id,
                                global_g,
                                chunk.atom_start(),
                                chunk.atom_count(),
                                projector,
                                value.re,
                                value.im,
                            ));
                        }
                    }
                }
            }
            Ok((grid.rank_g(), grid.rank_b(), table.chunk_count(), rows))
        })
        .unwrap();
        assert_eq!(results.len(), p_g * p_b);
        for result in &results {
            assert_eq!(result.2, 2, "atom-range chunks split 3 atoms into 2 + 1");
        }
        // Ranks in one process row (same rank_g, different rank_b) have
        // identical read-only projector copies.
        for rank_g in 0..p_g {
            let copies: Vec<&Vec<_>> = results
                .iter()
                .filter(|r| r.0 == rank_g)
                .map(|r| &r.3)
                .collect();
            for copy in &copies[1..] {
                assert_eq!(*copy, copies[0], "row copies differ for rank_g {rank_g}");
            }
        }
        // Union over rank_g equals the serial result.
        let mut union = Vec::new();
        for rank_g in 0..p_g {
            let rank = results.iter().find(|r| r.0 == rank_g && r.1 == 0).unwrap();
            union.extend(rank.3.iter().cloned());
        }
        if p_g == 1 && p_b == 1 {
            for &(id, global_g, atom_start, atom_count, projector, re, im) in &union {
                baseline.insert(
                    (id, global_g, atom_start, atom_count, projector),
                    Complex64::new(re, im),
                );
            }
        } else {
            for &(id, global_g, atom_start, atom_count, projector, re, im) in &union {
                let expected = baseline[&(id, global_g, atom_start, atom_count, projector)];
                assert!(
                    (re - expected.re).abs() < 1e-12 && (im - expected.im).abs() < 1e-12,
                    "shape {p_g}x{p_b} differs from serial at {id:?} G={global_g}"
                );
            }
            assert_eq!(
                union.len(),
                baseline.len(),
                "shape {p_g}x{p_b} does not cover every projector row"
            );
        }
    }
}

#[test]
fn projector_table_typed_errors() {
    let species = synthetic::norm_conserving().unwrap();
    let cell = cell_with_atoms(
        [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        &[([0.0, 0.0, 0.0], 0)],
    );
    let grid = ProcessGrid::serial();
    let id = KsId { k: 0, spin: 0 };
    let sphere = Arc::new(Sphere::new([0.1, 0.2, 0.3], 1.0, GSphere::Full, &cell).unwrap());
    let entries = vec![(id, Arc::clone(&sphere))];
    let g_map = Arc::new(GMap::partition(&entries, &grid).unwrap());
    let err = ProjectorTable::new(
        &cell,
        std::slice::from_ref(&species),
        Arc::clone(&grid),
        Arc::clone(&g_map),
        &entries,
        1,
        0.5,
    )
    .unwrap_err();
    assert!(matches!(err, PlanewaveError::QOutOfRange { .. }));
    let err = ProjectorTable::new(
        &cell,
        std::slice::from_ref(&species),
        Arc::clone(&grid),
        Arc::clone(&g_map),
        &entries,
        0,
        2.0,
    )
    .unwrap_err();
    assert!(matches!(
        err,
        PlanewaveError::InvalidBlockSize { block_size: 0 }
    ));
    let gamma = Arc::new(Sphere::new([0.0, 0.0, 0.0], 1.0, GSphere::RealGamma, &cell).unwrap());
    let gamma_entries = vec![(id, Arc::clone(&gamma))];
    let gamma_map = Arc::new(GMap::partition(&gamma_entries, &grid).unwrap());
    let err = ProjectorTable::new(
        &cell,
        std::slice::from_ref(&species),
        Arc::clone(&grid),
        gamma_map,
        &gamma_entries,
        1,
        2.0,
    )
    .unwrap_err();
    assert!(matches!(err, PlanewaveError::Unsupported { .. }));

    let bad_cell = cell_with_atoms(
        [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        &[([0.0, 0.0, 0.0], 7)],
    );
    let err = ProjectorTable::new(
        &bad_cell,
        std::slice::from_ref(&species),
        grid,
        g_map,
        &entries,
        1,
        2.0,
    )
    .unwrap_err();
    assert!(matches!(err, PlanewaveError::InvalidAtomSpecies { .. }));
}
