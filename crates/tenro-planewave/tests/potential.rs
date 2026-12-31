mod common;

use std::collections::HashMap;
use std::f64::consts::PI;
use std::path::PathBuf;
use std::sync::Arc;

use common::cubic_cell;
use tenferro_cpu::CpuEngine;
use tenferro_tensor::Complex64;
use tenro_atomdata::dataset;
use tenro_atomdata::reference::{Array, ReferenceFile};
use tenro_atomdata::species::Species;
use tenro_atomdata::synthetic;
use tenro_atomdata::upf;
use tenro_crystal::{Atom, Cell, Symmetry, SymmetryOptions};
use tenro_planewave::{
    BoxMap, DenseFft, DenseLayout, FftBox, GField, Potential, PotentialFields, ProcessGrid,
    RealField, Sphere, XcFunctional, g_to_real, real_to_g, vloc_sum,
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

fn max_abs(values: &[f64]) -> f64 {
    values.iter().map(|value| value.abs()).fold(0.0, f64::max)
}

fn field_tolerance(reference: &[f64]) -> f64 {
    let scale = max_abs(reference);
    if scale > 0.0 { 1.0e-6 * scale } else { 1.0e-6 }
}

fn assert_field_close(got: &[f64], expected: &[f64], what: &str) -> f64 {
    assert_eq!(got.len(), expected.len(), "{what}: length");
    let tolerance = field_tolerance(expected);
    let mut max_diff = 0.0f64;
    for (index, (&a, &b)) in got.iter().zip(expected).enumerate() {
        let diff = (a - b).abs();
        max_diff = max_diff.max(diff);
        assert!(
            diff <= tolerance,
            "{what} mismatch at {index}: got {a:e}, expected {b:e}, diff {diff:e} > {tolerance:e}"
        );
    }
    max_diff
}

fn mode_density(
    sphere: &Arc<Sphere>,
    box_: FftBox,
    g0_value: f64,
    modes: &[([i32; 3], Complex64)],
) -> RealField {
    let mut g = GField::zeros(Arc::clone(sphere), 1).unwrap();
    let index: HashMap<[i32; 3], usize> = sphere
        .g_vecs()
        .iter()
        .enumerate()
        .map(|(row, &g)| (g, row))
        .collect();
    {
        let data = g.data_mut();
        data[index[&[0, 0, 0]]] = Complex64::new(g0_value, 0.0);
        for &(miller, coefficient) in modes {
            let row = index[&miller];
            data[row] = coefficient;
            let partner = index[&[-miller[0], -miller[1], -miller[2]]];
            data[partner] = Complex64::new(coefficient.re, -coefficient.im);
        }
    }
    let mut field = RealField::zeros(box_, 1).unwrap();
    let mut fft = DenseFft::new(DenseLayout::serial(), Arc::clone(sphere), box_).unwrap();
    let mut engine = CpuEngine::serial();
    g_to_real(&mut fft, &mut engine, &g, &mut field).unwrap();
    field
}

fn mode_coefficient(sphere: &Arc<Sphere>, field: &RealField, miller: [i32; 3]) -> Complex64 {
    let row = sphere.g_vecs().iter().position(|&g| g == miller).unwrap();
    let mut fft = DenseFft::new(DenseLayout::serial(), Arc::clone(sphere), field.box_()).unwrap();
    let mut g = GField::zeros(Arc::clone(sphere), 1).unwrap();
    let mut engine = CpuEngine::serial();
    real_to_g(&mut fft, &mut engine, field, &mut g).unwrap();
    g.data_slice()[row]
}

fn nyquist_max(field: &RealField) -> f64 {
    let [n0, n1, n2] = field.box_().dims();
    let data = field.data_slice();
    let mut worst = 0.0f64;
    for k in 0..n2 {
        for j in 0..n1 {
            for i in 0..n0 {
                if !(n0 % 2 == 0 && i == n0 / 2
                    || n1 % 2 == 0 && j == n1 / 2
                    || n2 % 2 == 0 && k == n2 / 2)
                {
                    continue;
                }
                let mut re = 0.0;
                let mut im = 0.0;
                for z in 0..n2 {
                    for y in 0..n1 {
                        for x in 0..n0 {
                            let value = data[x + n0 * (y + n1 * z)];
                            let phase = 2.0
                                * PI
                                * (i as f64 * x as f64 / n0 as f64
                                    + j as f64 * y as f64 / n1 as f64
                                    + k as f64 * z as f64 / n2 as f64);
                            let (sin, cos) = phase.sin_cos();
                            re += value * cos;
                            im -= value * sin;
                        }
                    }
                }
                let n = (n0 * n1 * n2) as f64;
                worst = worst.max((re / n).hypot(im / n));
            }
        }
    }
    worst
}

#[test]
fn hartree_closed_form_g0_translation_and_nyquist() {
    let cell = cubic_cell(4.0);
    let sphere = Arc::new(Sphere::density(1.5, &cell).unwrap());
    let box_ = FftBox::new([8, 8, 8]).unwrap();
    let coarse = FftBox::new([8, 8, 8]).unwrap();
    let reciprocal = *cell.reciprocal();
    let q_cart = |g: [i32; 3]| {
        let q = [f64::from(g[0]), f64::from(g[1]), f64::from(g[2])];
        [
            q[0] * reciprocal[0][0] + q[1] * reciprocal[1][0] + q[2] * reciprocal[2][0],
            q[0] * reciprocal[0][1] + q[1] * reciprocal[1][1] + q[2] * reciprocal[2][1],
            q[0] * reciprocal[0][2] + q[1] * reciprocal[1][2] + q[2] * reciprocal[2][2],
        ]
    };
    let modes = [
        ([1, 0, 0], Complex64::new(0.04, 0.01)),
        ([0, 1, 0], Complex64::new(-0.02, 0.03)),
        ([0, 0, 1], Complex64::new(0.01, -0.025)),
    ];
    let density = mode_density(&sphere, box_, 0.5, &modes);
    let mut potential = Potential::new(
        &cell,
        Arc::clone(&sphere),
        box_,
        coarse,
        DenseLayout::serial(),
        ProcessGrid::serial(),
        XcFunctional::LdaPw,
    )
    .unwrap();
    let mut engine = CpuEngine::serial();
    let mut v_h = RealField::zeros(box_, 1).unwrap();
    let e_h = potential
        .hartree_into(&mut engine, &density, &mut v_h)
        .unwrap();

    // Direct analytic G-space potential and energy.
    let mut expected = vec![0.0; box_.len()];
    let [n0, n1, n2] = box_.dims();
    let mut energy_sum = 0.0;
    for &g in sphere.g_vecs() {
        if g == [0, 0, 0] {
            continue;
        }
        let q = q_cart(g);
        let q2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2];
        let n_g = mode_coefficient(&sphere, &density, g);
        assert!(
            (n_g - expected_coefficient(g, &modes)).norm() < 1.0e-12,
            "density coefficient at {g:?}"
        );
        let factor = 4.0 * PI / q2;
        energy_sum += n_g.norm_sqr() * factor;
        for z in 0..n2 {
            for y in 0..n1 {
                for x in 0..n0 {
                    let phase = 2.0
                        * PI
                        * (f64::from(g[0]) * x as f64 / n0 as f64
                            + f64::from(g[1]) * y as f64 / n1 as f64
                            + f64::from(g[2]) * z as f64 / n2 as f64);
                    let (sin, cos) = phase.sin_cos();
                    let value = n_g.re * cos - n_g.im * sin;
                    expected[x + n0 * (y + n1 * z)] += factor * value;
                }
            }
        }
    }
    let expected_e = 0.5 * cell.volume() * energy_sum;
    let max_diff = assert_field_close(v_h.data_slice(), &expected, "Hartree potential");
    assert!(
        (e_h - expected_e).abs() < 1.0e-12 * expected_e.abs().max(1.0),
        "Hartree energy {e_h} vs {expected_e}"
    );
    assert!(max_diff < 1.0e-11, "Hartree max diff {max_diff:e}");
    assert!(
        nyquist_max(&v_h) < 1.0e-12,
        "Hartree potential has Nyquist components: {:e}",
        nyquist_max(&v_h)
    );

    // G = 0 is dropped: changing the constant part leaves V_H and E_H unchanged.
    let density_shifted_g0 = mode_density(&sphere, box_, 1.3, &modes);
    let mut v_h_g0 = RealField::zeros(box_, 1).unwrap();
    let e_h_g0 = potential
        .hartree_into(&mut engine, &density_shifted_g0, &mut v_h_g0)
        .unwrap();
    assert!((e_h - e_h_g0).abs() < 1.0e-12 * expected_e.abs().max(1.0));
    assert_field_close(v_h_g0.data_slice(), v_h.data_slice(), "G=0 shift");
    assert!(max_abs(v_h.data_slice()) > 0.01);

    // Translation of the density leaves E_H invariant.
    let shift = [0.13, 0.27, 0.41];
    let mut translated_modes = Vec::new();
    for &(miller, coefficient) in &modes {
        let angle = -2.0
            * PI
            * (f64::from(miller[0]) * shift[0]
                + f64::from(miller[1]) * shift[1]
                + f64::from(miller[2]) * shift[2]);
        let (sin, cos) = angle.sin_cos();
        let rotated = Complex64::new(
            coefficient.re * cos - coefficient.im * sin,
            coefficient.re * sin + coefficient.im * cos,
        );
        translated_modes.push((miller, rotated));
    }
    let density_t = mode_density(&sphere, box_, 0.5, &translated_modes);
    let mut v_h_t = RealField::zeros(box_, 1).unwrap();
    let e_h_t = potential
        .hartree_into(&mut engine, &density_t, &mut v_h_t)
        .unwrap();
    assert!(
        (e_h_t - e_h).abs() < 1.0e-12 * e_h.abs().max(1.0),
        "translated E_H {e_h_t} vs {e_h}"
    );
}

fn expected_coefficient(miller: [i32; 3], modes: &[([i32; 3], Complex64)]) -> Complex64 {
    if let Some((_, c)) = modes.iter().find(|(g, _)| *g == miller) {
        return *c;
    }
    let partner = [-miller[0], -miller[1], -miller[2]];
    if let Some((_, c)) = modes.iter().find(|(g, _)| *g == partner) {
        return Complex64::new(c.re, -c.im);
    }
    Complex64::new(0.0, 0.0)
}

fn five_point_derivative(values: &[f64], h: f64) -> f64 {
    (values[0] - 8.0 * values[1] + 8.0 * values[3] - values[4]) / (12.0 * h)
}

#[test]
fn discrete_energy_derivative_matches_hartree_and_xc_potentials() {
    let cell = cubic_cell(4.0);
    let sphere = Arc::new(Sphere::density(1.5, &cell).unwrap());
    let box_ = FftBox::new([8, 8, 8]).unwrap();
    let coarse = FftBox::new([8, 8, 8]).unwrap();
    let modes = [
        ([1, 0, 0], Complex64::new(0.03, 0.01)),
        ([0, 1, 0], Complex64::new(-0.015, 0.02)),
        ([0, 0, 1], Complex64::new(0.01, -0.02)),
    ];
    let mut density = mode_density(&sphere, box_, 0.6, &modes);
    let mut potential = Potential::new(
        &cell,
        Arc::clone(&sphere),
        box_,
        coarse,
        DenseLayout::serial(),
        ProcessGrid::serial(),
        XcFunctional::LdaPw,
    )
    .unwrap();
    let mut engine = CpuEngine::serial();
    let mut v_h = RealField::zeros(box_, 1).unwrap();
    let mut v_xc = RealField::zeros(box_, 1).unwrap();
    let mut eps = RealField::zeros(box_, 1).unwrap();
    potential
        .hartree_into(&mut engine, &density, &mut v_h)
        .unwrap();
    potential.xc_into(&density, &mut v_xc, &mut eps).unwrap();
    let weight = cell.volume() / box_.len() as f64;
    let base = density.data_slice().to_vec();
    let base_vh = v_h.data_slice().to_vec();
    let base_vxc = v_xc.data_slice().to_vec();
    let points = [0usize, 1, 17, 63, 200, 333, 511];
    let h = 1.0e-4;
    for &point in &points {
        let mut total = Vec::with_capacity(5);
        let mut hartree = Vec::with_capacity(5);
        let mut xc = Vec::with_capacity(5);
        for step in -2i32..=2 {
            let mut values = base.clone();
            values[point] += f64::from(step) * h;
            density.data_mut().copy_from_slice(&values);
            let e_h = potential
                .hartree_into(&mut engine, &density, &mut v_h)
                .unwrap();
            let e_xc = potential.xc_into(&density, &mut v_xc, &mut eps).unwrap();
            hartree.push(e_h);
            xc.push(e_xc);
            total.push(e_h + e_xc);
        }
        let d_total = five_point_derivative(&total, h);
        let expected_total = weight * (base_vh[point] + base_vxc[point]);
        let scale = expected_total.abs().max(1.0);
        assert!(
            (d_total - expected_total).abs() < 1.0e-8 * scale,
            "point {point}: d(E_H+E_xc)/dn = {d_total:e}, expected {expected_total:e}, diff {:e}",
            (d_total - expected_total).abs()
        );
        let d_h = five_point_derivative(&hartree, h);
        let expected_h = weight * base_vh[point];
        assert!(
            (d_h - expected_h).abs() < 1.0e-8 * expected_h.abs().max(1.0),
            "point {point}: dE_H/dn = {d_h:e}, expected {expected_h:e}"
        );
        let d_xc = five_point_derivative(&xc, h);
        let expected_xc = weight * base_vxc[point];
        assert!(
            (d_xc - expected_xc).abs() < 1.0e-8 * expected_xc.abs().max(1.0),
            "point {point}: dE_xc/dn = {d_xc:e}, expected {expected_xc:e}"
        );
    }
    density.data_mut().copy_from_slice(&base);
}

#[test]
fn effective_potential_is_assembled_and_mapped_to_coarse_box() {
    let cell = cell_with_atoms(
        [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        &[([0.0, 0.0, 0.0], 0)],
    );
    let species = synthetic::norm_conserving().unwrap();
    let dense = FftBox::new([12, 12, 12]).unwrap();
    let coarse = FftBox::new([8, 8, 8]).unwrap();
    let sphere = Arc::new(Sphere::density(3.0, &cell).unwrap());
    let density = mode_density(
        &sphere,
        dense,
        0.5,
        &[
            ([1, 0, 0], Complex64::new(0.03, 0.01)),
            ([1, 1, 0], Complex64::new(-0.02, 0.005)),
        ],
    );
    let vloc = vloc_sum(&cell, &[species], &sphere).unwrap();
    let mut potential = Potential::new(
        &cell,
        Arc::clone(&sphere),
        dense,
        coarse,
        DenseLayout::serial(),
        ProcessGrid::serial(),
        XcFunctional::LdaPw,
    )
    .unwrap();
    let mut fields = PotentialFields::new(dense, coarse).unwrap();
    let mut engine = CpuEngine::serial();
    potential
        .compute_into(&mut engine, &density, &vloc, &mut fields)
        .unwrap();

    // V_eff is the direct sum on the dense box.
    let sum: Vec<f64> = fields
        .v_local()
        .data_slice()
        .iter()
        .zip(fields.v_hartree().data_slice())
        .zip(fields.v_xc().data_slice())
        .map(|((&a, &b), &c)| a + b + c)
        .collect();
    assert_field_close(fields.v_eff().data_slice(), &sum, "V_eff sum");
    assert!(max_abs(fields.v_local().data_slice()) > 1.0e-3);
    assert!(max_abs(fields.v_hartree().data_slice()) > 1.0e-3);
    assert!(max_abs(fields.v_xc().data_slice()) > 1.0e-3);

    // The coarse field is the T2.1 dense_to_coarse map of V_eff.
    let mut map = BoxMap::new(coarse, dense, DenseLayout::serial(), ProcessGrid::serial()).unwrap();
    let mut expected_coarse = RealField::zeros(coarse, 1).unwrap();
    map.dense_to_coarse(&mut engine, fields.v_eff(), &mut expected_coarse)
        .unwrap();
    let diff = max_abs(
        fields
            .v_eff_coarse()
            .data_slice()
            .iter()
            .zip(expected_coarse.data_slice())
            .map(|(a, b)| a - b)
            .collect::<Vec<_>>()
            .as_slice(),
    );
    assert!(diff < 1.0e-12, "coarse V_eff differs from map: {diff:e}");

    // Adjoint identity: <coarse_to_dense(g), V_eff>_dense = <g, dense_to_coarse(V_eff)>_coarse
    // with the grid-normalized real-space inner products.
    let [c0, c1, c2] = coarse.dims();
    let mut g_coarse = RealField::zeros(coarse, 1).unwrap();
    for k in 0..c2 {
        for j in 0..c1 {
            for i in 0..c0 {
                let value = 0.5
                    + 0.1 * (2.0 * PI * i as f64 / c0 as f64).cos()
                    + 0.07 * (2.0 * PI * j as f64 / c1 as f64).sin();
                g_coarse.data_mut()[i + c0 * (j + c1 * k)] = value;
            }
        }
    }
    let mut g_dense = RealField::zeros(dense, 1).unwrap();
    map.coarse_to_dense(&mut engine, &g_coarse, &mut g_dense)
        .unwrap();
    let dense_inner: f64 = g_dense
        .data_slice()
        .iter()
        .zip(fields.v_eff().data_slice())
        .map(|(a, b)| a * b)
        .sum::<f64>()
        / dense.len() as f64;
    let coarse_inner: f64 = g_coarse
        .data_slice()
        .iter()
        .zip(fields.v_eff_coarse().data_slice())
        .map(|(a, b)| a * b)
        .sum::<f64>()
        / coarse.len() as f64;
    assert!(
        (dense_inner - coarse_inner).abs() < 1.0e-12 * dense_inner.abs().max(1.0),
        "adjoint identity: dense {dense_inner:e} vs coarse {coarse_inner:e}"
    );

    // A component outside the coarse box is dropped by the map.
    let mut dense_only = fields.v_eff().data_slice().to_vec();
    let [d0, d1, d2] = dense.dims();
    for k in 0..d2 {
        for j in 0..d1 {
            for i in 0..d0 {
                let phase = 2.0 * PI * (4.0 * i as f64 / d0 as f64 + 4.0 * j as f64 / d1 as f64);
                dense_only[i + d0 * (j + d1 * k)] += 0.1 * phase.cos();
            }
        }
    }
    let mut dense_field = RealField::zeros(dense, 1).unwrap();
    dense_field.data_mut().copy_from_slice(&dense_only);
    let mut coarse_field = RealField::zeros(coarse, 1).unwrap();
    map.dense_to_coarse(&mut engine, &dense_field, &mut coarse_field)
        .unwrap();
    let kept: Vec<f64> = fields
        .v_eff()
        .data_slice()
        .iter()
        .zip(dense_only.iter())
        .map(|(a, b)| b - a)
        .collect();
    let mut dropped = RealField::zeros(dense, 1).unwrap();
    dropped.data_mut().copy_from_slice(&kept);
    let mut dropped_coarse = RealField::zeros(coarse, 1).unwrap();
    map.dense_to_coarse(&mut engine, &dropped, &mut dropped_coarse)
        .unwrap();
    assert!(
        max_abs(dropped_coarse.data_slice()) < 1.0e-12,
        "coarse box kept a component outside it: {:e}",
        max_abs(dropped_coarse.data_slice())
    );
}

fn is_ci() -> bool {
    std::env::var_os("CI").is_some_and(|value| {
        let text = value.to_string_lossy();
        !text.is_empty() && text != "0" && !text.eq_ignore_ascii_case("false")
    })
}

fn full_reference_path(dir: &std::path::Path, case: &str) -> PathBuf {
    dir.join(format!("stage2-gate-{case}-lda"))
        .join(format!("stage2-gate-{case}-lda.ref"))
}

fn committed_excerpt(case: &str) -> Option<PathBuf> {
    if case != "nc" {
        return None;
    }
    Some(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../reference/level2-nc-lda.ref"))
}

fn stored_reference(case: &str) -> Option<ReferenceFile> {
    if let Some(dir) = std::env::var_os("TENRO_REFERENCE_DIR") {
        let base = PathBuf::from(dir);
        assert!(
            base.is_dir(),
            "TENRO_REFERENCE_DIR is set to {}, which is not a directory",
            base.display()
        );
        let path = full_reference_path(&base, case);
        assert!(
            path.is_file(),
            "TENRO_REFERENCE_DIR is set, but stored reference {} is missing",
            path.display()
        );
        return Some(ReferenceFile::read_file(&path).unwrap());
    }
    if let Some(home) = std::env::var_os("HOME") {
        let base = PathBuf::from(home).join("work/tenro-ref/p68.3");
        let path = full_reference_path(&base, case);
        if path.is_file() {
            return Some(ReferenceFile::read_file(&path).unwrap());
        }
    }
    let Some(path) = committed_excerpt(case) else {
        assert!(
            !is_ci(),
            "stored SIRIUS reference for case {case} is missing in CI"
        );
        eprintln!("skipping: stored SIRIUS reference for case {case} is missing");
        return None;
    };
    if !path.is_file() {
        assert!(
            !is_ci(),
            "stored SIRIUS reference excerpt {} is missing in CI",
            path.display()
        );
        eprintln!(
            "skipping: stored SIRIUS reference excerpt {} is missing",
            path.display()
        );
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

fn f64_array(record: &tenro_atomdata::reference::Record, name: &str) -> (Vec<usize>, Vec<f64>) {
    match record.arrays.get(name).unwrap() {
        Array::F64 { dims, data } => (dims.clone(), data.clone()),
        other => panic!("{name}: expected f64 array, got {other:?}"),
    }
}

fn i64_array(record: &tenro_atomdata::reference::Record, name: &str) -> (Vec<usize>, Vec<i64>) {
    match record.arrays.get(name).unwrap() {
        Array::I64 { dims, data } => (dims.clone(), data.clone()),
        other => panic!("{name}: expected i64 array, got {other:?}"),
    }
}

fn row_major_to_col(dims: &[usize], data: &[f64]) -> Vec<f64> {
    let [nx, ny, nz] = [dims[0], dims[1], dims[2]];
    let mut out = vec![0.0; data.len()];
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let row_major = (x * ny + y) * nz + z;
                let col_major = x + nx * (y + ny * z);
                out[col_major] = data[row_major];
            }
        }
    }
    out
}

fn cell_from_record(record: &tenro_atomdata::reference::Record) -> Cell {
    let lattice = f64_array(record, "lattice_vectors").1;
    let positions = f64_array(record, "atom_positions_fractional").1;
    let types = i64_array(record, "atom_type_of_atom").1;
    let atoms = positions
        .chunks(3)
        .zip(types)
        .map(|(p, t)| Atom::new([p[0], p[1], p[2]], t as usize).unwrap())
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

fn symmetrize_field(sphere: &Arc<Sphere>, field: &RealField, symmetry: &Symmetry) -> RealField {
    let mut fft = DenseFft::new(DenseLayout::serial(), Arc::clone(sphere), field.box_()).unwrap();
    let mut g = GField::zeros(Arc::clone(sphere), 1).unwrap();
    let mut engine = CpuEngine::serial();
    real_to_g(&mut fft, &mut engine, field, &mut g).unwrap();
    let index: HashMap<[i32; 3], usize> = sphere
        .g_vecs()
        .iter()
        .enumerate()
        .map(|(row, &g)| (g, row))
        .collect();
    let operations = symmetry.spatial_operations();
    let norm = 1.0 / operations.len() as f64;
    let mut out = GField::zeros(Arc::clone(sphere), 1).unwrap();
    for (row, &miller) in sphere.g_vecs().iter().enumerate() {
        let mut acc = Complex64::new(0.0, 0.0);
        for operation in &operations {
            let image = operation.map_g_vector(miller).unwrap();
            let source = g.data_slice()[index[&image]];
            let [pr, pi] = operation.g_vector_phase(miller);
            acc.re += source.re * pr - source.im * pi;
            acc.im += source.re * pi + source.im * pr;
        }
        out.data_mut()[row] = Complex64::new(acc.re * norm, acc.im * norm);
    }
    let mut result = RealField::zeros(field.box_(), 1).unwrap();
    g_to_real(&mut fft, &mut engine, &out, &mut result).unwrap();
    result
}

#[test]
fn potential_matches_stored_sirius_records() {
    let Some(reference) = stored_reference("nc") else {
        return;
    };
    let Some(species) = stored_species("Si.pw-mt_fhi.UPF") else {
        return;
    };
    let record = reference.record("potential").unwrap();
    let energy_record = reference.record("energy-terms").unwrap();
    let cell = cell_from_record(record);
    let num_atoms = record.integer("num_atoms").unwrap() as usize;
    let gk_cutoff = record.scalar("gk_cutoff").unwrap();
    let dense_cutoff = 2.0 * gk_cutoff * gk_cutoff;
    let sphere = Arc::new(Sphere::density(dense_cutoff, &cell).unwrap());
    let num_gvec = record.integer("num_gvec").unwrap() as usize;
    assert_eq!(
        sphere.len(),
        2 * num_gvec - 1,
        "full dense sphere from stored half-sphere count"
    );
    let dense_dims = i64_array(record, "fft_grid")
        .1
        .iter()
        .map(|&x| x as usize)
        .collect::<Vec<_>>();
    let coarse_dims = i64_array(record, "fft_coarse_grid")
        .1
        .iter()
        .map(|&x| x as usize)
        .collect::<Vec<_>>();
    let dense = FftBox::new([dense_dims[0], dense_dims[1], dense_dims[2]]).unwrap();
    let coarse = FftBox::new([coarse_dims[0], coarse_dims[1], coarse_dims[2]]).unwrap();
    let (density_dims, density_data) = f64_array(record, "density_valence_charge");
    let mut density = RealField::zeros(dense, 1).unwrap();
    density
        .data_mut()
        .copy_from_slice(&row_major_to_col(&density_dims, &density_data));
    let vloc = vloc_sum(&cell, std::slice::from_ref(&species), &sphere).unwrap();
    let mut potential = Potential::new(
        &cell,
        Arc::clone(&sphere),
        dense,
        coarse,
        DenseLayout::serial(),
        ProcessGrid::serial(),
        XcFunctional::LdaPw,
    )
    .unwrap();
    let mut fields = PotentialFields::new(dense, coarse).unwrap();
    let mut engine = CpuEngine::serial();
    let energies = potential
        .compute_into(&mut engine, &density, &vloc, &mut fields)
        .unwrap();

    let stored_field = |name: &str| -> Vec<f64> {
        let (dims, data) = f64_array(record, name);
        row_major_to_col(&dims, &data)
    };
    let v_local_ref = stored_field("v_local");
    let v_hartree_ref = stored_field("v_hartree");
    let v_xc_ref = stored_field("v_xc_charge");
    let v_eff_ref = stored_field("v_eff_charge");
    let xc_energy_ref = stored_field("xc_energy_density");

    let d_vloc = assert_field_close(
        fields.v_local().data_slice(),
        &v_local_ref,
        "stored v_local",
    );
    let d_vh = assert_field_close(
        fields.v_hartree().data_slice(),
        &v_hartree_ref,
        "stored v_hartree",
    );
    let d_vxc = assert_field_close(fields.v_xc().data_slice(), &v_xc_ref, "stored v_xc_charge");
    let d_eps = assert_field_close(
        fields.xc_energy_density().data_slice(),
        &xc_energy_ref,
        "stored xc_energy_density",
    );

    // SIRIUS symmetrizes its stored effective potential over the crystal space
    // group (use_symmetry=1) and stores it on the dense sphere; the part-2a
    // field is the direct sum on the same dense sphere. Apply the crystal-group
    // projection and the dense-sphere cut (real_to_g/g_to_real) for this
    // comparison only.
    let symmetry = Symmetry::new(&cell, &SymmetryOptions::new(1.0e-5)).unwrap();
    let v_eff_sym = symmetrize_field(&sphere, fields.v_eff(), &symmetry);
    let d_veff = assert_field_close(
        v_eff_sym.data_slice(),
        &v_eff_ref,
        "stored v_eff_charge (symmetrized like SIRIUS)",
    );
    let v_eff_coarse_sym = symmetrize_field(&sphere, fields.v_eff_coarse(), &symmetry);
    let d_veff_coarse = assert_field_close(
        v_eff_coarse_sym.data_slice(),
        &v_eff_ref,
        "stored v_eff_charge from coarse box",
    );
    eprintln!(
        "stored potential max diffs: vloc {d_vloc:e}, vh {d_vh:e}, vxc {d_vxc:e}, eps {d_eps:e}, veff {d_veff:e}, veff_coarse {d_veff_coarse:e}"
    );

    let tol_energy = 1.0e-6 * num_atoms as f64;
    let compare_energy = |name: &str, got: f64, reference_value: f64| {
        let diff = (got - reference_value).abs();
        assert!(
            diff <= tol_energy,
            "energy term {name}: got {got:e}, reference {reference_value:e}, diff {diff:e} > {tol_energy:e}"
        );
        eprintln!("energy {name}: got {got:e}, ref {reference_value:e}, diff {diff:e}");
    };
    compare_energy(
        "e_hartree",
        energies.hartree,
        energy_record.scalar("e_hartree").unwrap(),
    );
    compare_energy(
        "vha",
        energies.hartree_integral,
        energy_record.scalar("vha").unwrap(),
    );
    compare_energy("exc", energies.xc, energy_record.scalar("exc").unwrap());
    compare_energy(
        "vloc",
        energies.local,
        energy_record.scalar("vloc").unwrap(),
    );
    compare_energy(
        "vxc",
        energies.xc_integral,
        energy_record.scalar("vxc").unwrap(),
    );
    compare_energy(
        "veff",
        energies.effective_integral,
        energy_record.scalar("veff").unwrap(),
    );
    assert!(
        (energies.hartree_integral - 2.0 * energies.hartree).abs()
            < 1.0e-10 * energies.hartree.abs().max(1.0),
        "vha vs 2 E_H"
    );
}

#[test]
fn xc_functional_label_and_field_errors() {
    use tenro_atomdata::XcLabel;
    assert_eq!(
        XcFunctional::from_label(&XcLabel::LdaPw).unwrap(),
        XcFunctional::LdaPw
    );
    assert!(matches!(
        XcFunctional::from_label(&XcLabel::Pbe),
        Err(tenro_planewave::PlanewaveError::Unsupported { .. })
    ));
    let cell = cubic_cell(4.0);
    let sphere = Arc::new(Sphere::density(1.5, &cell).unwrap());
    let box_ = FftBox::new([8, 8, 8]).unwrap();
    let other_box = FftBox::new([10, 10, 10]).unwrap();
    let mut potential = Potential::new(
        &cell,
        Arc::clone(&sphere),
        box_,
        box_,
        DenseLayout::serial(),
        ProcessGrid::serial(),
        XcFunctional::LdaPw,
    )
    .unwrap();
    let density = RealField::zeros(box_, 1).unwrap();
    let mut wrong = RealField::zeros(other_box, 1).unwrap();
    let err = potential
        .hartree_into(&mut CpuEngine::serial(), &density, &mut wrong)
        .unwrap_err();
    assert!(matches!(
        err,
        tenro_planewave::PlanewaveError::ShapeMismatch { .. }
    ));
    let mut v_xc = RealField::zeros(box_, 1).unwrap();
    let mut eps = RealField::zeros(box_, 1).unwrap();
    let e_xc = potential.xc_into(&density, &mut v_xc, &mut eps).unwrap();
    assert_eq!(e_xc, 0.0);
}

#[test]
fn negative_density_contributes_zero_and_non_finite_density_is_rejected() {
    let cell = cubic_cell(4.0);
    let sphere = Arc::new(Sphere::density(1.5, &cell).unwrap());
    let box_ = FftBox::new([8, 8, 8]).unwrap();
    let mut potential = Potential::new(
        &cell,
        Arc::clone(&sphere),
        box_,
        box_,
        DenseLayout::serial(),
        ProcessGrid::serial(),
        XcFunctional::LdaPw,
    )
    .unwrap();
    let mut density = RealField::zeros(box_, 1).unwrap();
    {
        let rho = density.data_mut();
        rho[0] = -0.2;
        rho[1] = -1.0e-20;
        rho[2] = 0.0;
        rho[3] = 1.0e-16;
        rho[4] = 0.1;
    }
    let mut v_xc = RealField::zeros(box_, 1).unwrap();
    let mut eps = RealField::zeros(box_, 1).unwrap();
    let energy = potential.xc_into(&density, &mut v_xc, &mut eps).unwrap();
    assert!(
        energy.is_finite(),
        "XC energy with negative density: {energy}"
    );
    let weight = cell.volume() / box_.len() as f64;
    let expected = weight * 0.1 * eps.data_slice()[4];
    assert!((energy - expected).abs() <= 1.0e-14 * expected.abs().max(1.0));
    for &index in &[0usize, 1, 2, 3] {
        assert_eq!(v_xc.data_slice()[index], 0.0, "v_xc[{index}]");
        assert_eq!(eps.data_slice()[index], 0.0, "eps[{index}]");
    }
    assert!(v_xc.data_slice()[4].is_finite() && v_xc.data_slice()[4] != 0.0);
    assert!(eps.data_slice()[4].is_finite() && eps.data_slice()[4] != 0.0);

    // A NaN or infinite density is a typed error, not a finite energy.
    let mut v_h = RealField::zeros(box_, 1).unwrap();
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        density.data_mut()[5] = bad;
        let err = potential
            .xc_into(&density, &mut v_xc, &mut eps)
            .unwrap_err();
        assert!(
            matches!(
                err,
                tenro_planewave::PlanewaveError::NonFinite { what: "density" }
            ),
            "xc_into error for density value {bad}: {err:?}"
        );
        let err = potential
            .hartree_into(&mut CpuEngine::serial(), &density, &mut v_h)
            .unwrap_err();
        assert!(
            matches!(
                err,
                tenro_planewave::PlanewaveError::NonFinite { what: "density" }
            ),
            "hartree_into error for density value {bad}: {err:?}"
        );
    }
}

#[test]
fn uniform_density_matches_slater_exchange_and_pw92_correlation() {
    let cell = cubic_cell(4.0);
    let sphere = Arc::new(Sphere::density(1.5, &cell).unwrap());
    let box_ = FftBox::new([8, 8, 8]).unwrap();
    let mut potential = Potential::new(
        &cell,
        Arc::clone(&sphere),
        box_,
        box_,
        DenseLayout::serial(),
        ProcessGrid::serial(),
        XcFunctional::LdaPw,
    )
    .unwrap();
    // rs = 1: n = 3 / (4 pi), Slater exchange and PW92 correlation (Ha).
    let n = 0.238732414637843f64;
    let eps_expected = -0.517939157467547f64;
    let v_expected = -0.6783457838330402f64;
    let mut density = RealField::zeros(box_, 1).unwrap();
    density.data_mut().fill(n);
    let mut v_xc = RealField::zeros(box_, 1).unwrap();
    let mut eps = RealField::zeros(box_, 1).unwrap();
    let energy = potential.xc_into(&density, &mut v_xc, &mut eps).unwrap();
    let expected_energy = cell.volume() * n * eps_expected;
    assert!(
        (energy - expected_energy).abs() <= 1.0e-10 * expected_energy.abs(),
        "uniform XC energy {energy} vs {expected_energy}"
    );
    for (index, (&v, &e)) in v_xc
        .data_slice()
        .iter()
        .zip(eps.data_slice().iter())
        .enumerate()
    {
        assert!(
            (v - v_expected).abs() <= 1.0e-10,
            "uniform v_xc[{index}] = {v} vs {v_expected}"
        );
        assert!(
            (e - eps_expected).abs() <= 1.0e-10,
            "uniform eps_xc[{index}] = {e} vs {eps_expected}"
        );
    }
}
