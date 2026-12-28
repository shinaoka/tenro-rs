use std::f64::consts::PI;

use tenro_crystal::{
    Atom, Cell, FullMesh, KList, KMeshError, Path, Representatives, Symmetry, SymmetryError,
    SymmetryOptions, UniformMesh, WEIGHT_TOL,
};

fn assert_close(actual: f64, expected: f64, tol: f64) {
    assert!(
        (actual - expected).abs() <= tol,
        "expected {expected}, got {actual} (tol {tol})"
    );
}

fn assert_vec_close(actual: [f64; 3], expected: [f64; 3], tol: f64) {
    for axis in 0..3 {
        assert_close(actual[axis], expected[axis], tol);
    }
}

fn simple_cubic() -> Cell {
    Cell::new(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        vec![Atom::new([0.0, 0.0, 0.0], 0).unwrap()],
    )
    .unwrap()
}

fn hexagonal() -> Cell {
    Cell::new(
        [
            [1.0, 0.0, 0.0],
            [-0.5, 3.0_f64.sqrt() / 2.0, 0.0],
            [0.0, 0.0, 1.5],
        ],
        vec![Atom::new([0.0, 0.0, 0.0], 0).unwrap()],
    )
    .unwrap()
}

fn cscl() -> Cell {
    Cell::new(
        [[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]],
        vec![
            Atom::new([0.0, 0.0, 0.0], 0).unwrap(),
            Atom::new([0.5, 0.5, 0.5], 1).unwrap(),
        ],
    )
    .unwrap()
}

fn bcc_same_species() -> Cell {
    Cell::new(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        vec![
            Atom::new([0.0, 0.0, 0.0], 0).unwrap(),
            Atom::new([0.5, 0.5, 0.5], 0).unwrap(),
        ],
    )
    .unwrap()
}

fn zincblende() -> Cell {
    Cell::new(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        vec![
            Atom::new([0.0, 0.0, 0.0], 0).unwrap(),
            Atom::new([0.25, 0.25, 0.25], 1).unwrap(),
        ],
    )
    .unwrap()
}

fn diamond_primitive() -> Cell {
    Cell::new(
        [[0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]],
        vec![
            Atom::new([0.0, 0.0, 0.0], 0).unwrap(),
            Atom::new([0.25, 0.25, 0.25], 0).unwrap(),
        ],
    )
    .unwrap()
}

fn fcc_conventional() -> Cell {
    Cell::new(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        vec![
            Atom::new([0.0, 0.0, 0.0], 0).unwrap(),
            Atom::new([0.0, 0.5, 0.5], 0).unwrap(),
            Atom::new([0.5, 0.0, 0.5], 0).unwrap(),
            Atom::new([0.5, 0.5, 0.0], 0).unwrap(),
        ],
    )
    .unwrap()
}

fn fcc_supercell() -> Cell {
    let base = [
        [0.0, 0.0, 0.0],
        [0.0, 0.5, 0.5],
        [0.5, 0.0, 0.5],
        [0.5, 0.5, 0.0],
    ];
    let mut atoms = Vec::new();
    for i in 0..2 {
        for j in 0..2 {
            for k in 0..2 {
                for position in base {
                    atoms.push(
                        Atom::new(
                            [
                                (i as f64 + position[0]) / 2.0,
                                (j as f64 + position[1]) / 2.0,
                                (k as f64 + position[2]) / 2.0,
                            ],
                            0,
                        )
                        .unwrap(),
                    );
                }
            }
        }
    }
    Cell::new([[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]], atoms).unwrap()
}

fn mos2_monolayer(round_decimals: Option<i32>) -> Cell {
    let a = 6.0;
    let c = 20.0;
    let mut third = 1.0 / 3.0;
    let mut two_thirds = 2.0 / 3.0;
    if let Some(decimals) = round_decimals {
        let scale = 10_f64.powi(decimals);
        third = (third * scale).round() / scale;
        two_thirds = (two_thirds * scale).round() / scale;
    }
    Cell::new(
        [
            [a, 0.0, 0.0],
            [-0.5 * a, a * 3.0_f64.sqrt() / 2.0, 0.0],
            [0.0, 0.0, c],
        ],
        vec![
            Atom::new([third, two_thirds, 0.5], 0).unwrap(),
            Atom::new([two_thirds, third, 0.6], 1).unwrap(),
            Atom::new([two_thirds, third, 0.4], 1).unwrap(),
        ],
    )
    .unwrap()
}

fn next_uniform(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let bits = (*state >> 11) as f64 / (1_u64 << 53) as f64;
    2.0 * bits - 1.0
}

fn with_cartesian_noise(cell: &Cell, amplitude: f64, state: &mut u64) -> Cell {
    let atoms = cell
        .atoms()
        .iter()
        .map(|atom| {
            let mut cart = cell.fractional_to_cartesian(atom.position);
            for component in &mut cart {
                *component += amplitude * next_uniform(state);
            }
            Atom::new(cell.cartesian_to_fractional(cart), atom.species).unwrap()
        })
        .collect();
    Cell::new(*cell.lattice(), atoms).unwrap()
}

fn mat_mul(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for (row, out_row) in out.iter_mut().enumerate() {
        for (col, value) in out_row.iter_mut().enumerate() {
            for k in 0..3 {
                *value += a[row][k] * b[k][col];
            }
        }
    }
    out
}

fn transpose(a: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    [
        [a[0][0], a[1][0], a[2][0]],
        [a[0][1], a[1][1], a[2][1]],
        [a[0][2], a[1][2], a[2][2]],
    ]
}

fn mat_vec(a: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        a[0][0] * v[0] + a[0][1] * v[1] + a[0][2] * v[2],
        a[1][0] * v[0] + a[1][1] * v[1] + a[1][2] * v[2],
        a[2][0] * v[0] + a[2][1] * v[1] + a[2][2] * v[2],
    ]
}

fn transpose_int(a: [[i32; 3]; 3]) -> [[i32; 3]; 3] {
    [
        [a[0][0], a[1][0], a[2][0]],
        [a[0][1], a[1][1], a[2][1]],
        [a[0][2], a[1][2], a[2][2]],
    ]
}

fn mat_mul_int(a: [[i32; 3]; 3], b: [[i32; 3]; 3]) -> [[i32; 3]; 3] {
    let mut out = [[0_i32; 3]; 3];
    for (row, out_row) in out.iter_mut().enumerate() {
        for (col, value) in out_row.iter_mut().enumerate() {
            for k in 0..3 {
                *value += a[row][k] * b[k][col];
            }
        }
    }
    out
}

fn mat_vec_int(a: [[i32; 3]; 3], v: [i32; 3]) -> [i32; 3] {
    [
        a[0][0] * v[0] + a[0][1] * v[1] + a[0][2] * v[2],
        a[1][0] * v[0] + a[1][1] * v[1] + a[1][2] * v[2],
        a[2][0] * v[0] + a[2][1] * v[1] + a[2][2] * v[2],
    ]
}

fn apply_int(a: [[i32; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        a[0][0] as f64 * v[0] + a[0][1] as f64 * v[1] + a[0][2] as f64 * v[2],
        a[1][0] as f64 * v[0] + a[1][1] as f64 * v[1] + a[1][2] as f64 * v[2],
        a[2][0] as f64 * v[0] + a[2][1] as f64 * v[1] + a[2][2] as f64 * v[2],
    ]
}

fn determinant_f64(m: [[f64; 3]; 3]) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

fn circular_diff(a: f64, b: f64) -> f64 {
    let diff = (a - b).abs();
    diff.min(1.0 - diff)
}

fn wrap(value: f64) -> f64 {
    let wrapped = value.rem_euclid(1.0);
    if wrapped >= 1.0 { 0.0 } else { wrapped }
}

fn assert_translations_match(a: [f64; 3], b: [f64; 3], tol: f64) {
    for axis in 0..3 {
        assert!(
            circular_diff(a[axis], b[axis]) <= tol,
            "translation mismatch on axis {axis}: {a:?} vs {b:?}"
        );
    }
}

fn find_operation(symmetry: &Symmetry, rotation: [[i32; 3]; 3], translation: [f64; 3]) -> bool {
    symmetry.operations().iter().any(|operation| {
        operation.rotation() == rotation
            && (0..3)
                .all(|axis| circular_diff(operation.translation()[axis], translation[axis]) <= 1e-8)
    })
}

fn rotation_maps_mesh(rotation: &tenro_crystal::ReciprocalRotation, mesh: &UniformMesh) -> bool {
    let points: Vec<[f64; 3]> = mesh.points().collect();
    for point in &points {
        let image = rotation.apply(*point);
        let found = points.iter().any(|candidate| {
            (0..3).all(|axis| circular_diff(candidate[axis], image[axis]) <= 1e-9)
        });
        if !found {
            return false;
        }
    }
    true
}

fn negate_rotation(
    rotation: tenro_crystal::ReciprocalRotation,
) -> tenro_crystal::ReciprocalRotation {
    tenro_crystal::ReciprocalRotation::new(rotation.matrix().map(|row| row.map(|value| -value)))
}

fn assert_group_closed(symmetry: &Symmetry) {
    assert!(!symmetry.is_empty());
    let identity = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
    assert!(find_operation(symmetry, identity, [0.0; 3]));
    for left in symmetry.operations() {
        for right in symmetry.operations() {
            let rotation = mat_mul_int(left.rotation(), right.rotation());
            let rotated = apply_int(left.rotation(), right.translation());
            let translation = [
                wrap(rotated[0] + left.translation()[0]),
                wrap(rotated[1] + left.translation()[1]),
                wrap(rotated[2] + left.translation()[2]),
            ];
            assert!(
                find_operation(symmetry, rotation, translation),
                "composition of {:?} and {:?} is not in the group",
                left.rotation(),
                right.rotation()
            );
        }
    }
}

fn symmetric_function(k: [f64; 3]) -> f64 {
    (2.0 * PI * k[0]).cos() + (2.0 * PI * k[1]).cos() + (2.0 * PI * k[2]).cos()
}

fn symmetric_function2(k: [f64; 3]) -> f64 {
    (2.0 * PI * k[0]).cos() * (2.0 * PI * k[1]).cos() * (2.0 * PI * k[2]).cos()
}

fn assert_reduced_sum_matches_full(mesh: &UniformMesh, symmetry: &Symmetry) {
    let full = FullMesh::uniform(mesh.clone());
    let representatives = symmetry.reduce_uniform_mesh(mesh).unwrap();
    assert_close(representatives.weight_sum(), 1.0, WEIGHT_TOL);
    for point in representatives.points() {
        assert!(point.weight > 0.0);
    }
    let full_sum: f64 = full
        .points()
        .iter()
        .map(|point| point.weight * symmetric_function(point.frac))
        .sum();
    let reduced_sum: f64 = representatives
        .points()
        .iter()
        .map(|point| point.weight * symmetric_function(point.frac))
        .sum();
    assert_close(reduced_sum, full_sum, 1e-12);

    let full_sum2: f64 = full
        .points()
        .iter()
        .map(|point| point.weight * symmetric_function2(point.frac))
        .sum();
    let reduced_sum2: f64 = representatives
        .points()
        .iter()
        .map(|point| point.weight * symmetric_function2(point.frac))
        .sum();
    assert_close(reduced_sum2, full_sum2, 1e-12);
}

#[test]
fn cubic_cell_has_48_operations_and_cartesian_rotations() {
    let cell = simple_cubic();
    let symmetry = Symmetry::new(&cell, &SymmetryOptions::new(1e-5)).unwrap();
    assert_eq!(symmetry.len(), 48);
    assert!(symmetry.time_reversal());
    let mut proper = 0;
    for operation in symmetry.operations() {
        assert_eq!(operation.atom_map(), &[0]);
        assert_eq!(operation.atom_shifts(), &[[0, 0, 0]]);
        assert_eq!(operation.inverse_atom_map(), &[0]);
        assert_eq!(operation.inverse_atom_shifts(), &[[0, 0, 0]]);
        assert_eq!(operation.determinant().abs(), 1);
        if operation.is_proper() {
            proper += 1;
        }
        let cartesian = operation.cartesian_rotation();
        let product = mat_mul(cartesian, transpose(cartesian));
        for (row, product_row) in product.iter().enumerate() {
            for (col, &value) in product_row.iter().enumerate() {
                assert_close(value, if row == col { 1.0 } else { 0.0 }, 1e-12);
            }
        }
        assert_close(
            determinant_f64(cartesian),
            f64::from(operation.determinant()),
            1e-12,
        );
        let proper_rotation = operation.proper_cartesian_rotation();
        assert_close(determinant_f64(proper_rotation), 1.0, 1e-12);
        assert_translations_match(operation.translation(), [0.0; 3], 1e-9);
    }
    assert_eq!(proper, 24);
    assert_group_closed(&symmetry);
}

#[test]
fn hexagonal_reciprocal_rotation_matches_cartesian_rotation() {
    let cell = hexagonal();
    let symmetry = Symmetry::new(&cell, &SymmetryOptions::new(1e-5)).unwrap();
    assert_eq!(symmetry.len(), 24);
    let k_frac = [0.13, 0.27, 0.41];
    let k_cart = cell.reciprocal_to_cartesian(k_frac);
    for operation in symmetry.operations() {
        let rotated_cart = mat_vec(operation.cartesian_rotation(), k_cart);
        let rotated_frac = cell.cartesian_to_reciprocal(rotated_cart);
        let image = operation.reciprocal_rotation().apply(k_frac);
        for axis in 0..3 {
            let diff = rotated_frac[axis] - image[axis];
            assert_close(diff - diff.round(), 0.0, 1e-10);
        }
    }
}

#[test]
fn atom_maps_and_shifts_map_positions_and_invert() {
    let cell = cscl();
    let symmetry = Symmetry::new(&cell, &SymmetryOptions::new(1e-5)).unwrap();
    assert_eq!(symmetry.len(), 48);
    for operation in symmetry.operations() {
        let rotation = operation.rotation();
        let translation = operation.translation();
        let atom_count = cell.atoms().len();
        let mut seen = vec![false; atom_count];
        for atom in 0..atom_count {
            let image = operation.atom_map()[atom];
            assert!(!seen[image]);
            seen[image] = true;
            assert_eq!(cell.atoms()[image].species, cell.atoms()[atom].species);
            let rotated = apply_int(rotation, cell.atoms()[atom].position);
            let transformed = [
                rotated[0] + translation[0],
                rotated[1] + translation[1],
                rotated[2] + translation[2],
            ];
            let shift = operation.atom_shifts()[atom];
            let target = [
                cell.atoms()[image].position[0] + f64::from(shift[0]),
                cell.atoms()[image].position[1] + f64::from(shift[1]),
                cell.atoms()[image].position[2] + f64::from(shift[2]),
            ];
            assert_vec_close(transformed, target, 1e-10);
        }
        let inverse = operation.inverse_atom_map();
        for atom in 0..atom_count {
            let image = operation.atom_map()[atom];
            assert_eq!(inverse[image], atom);
            let inverse_rotation = transpose_int(operation.reciprocal_rotation_matrix());
            let rotated_shift = mat_vec_int(inverse_rotation, operation.atom_shifts()[atom]);
            assert_eq!(
                operation.inverse_atom_shifts()[image],
                [-rotated_shift[0], -rotated_shift[1], -rotated_shift[2]]
            );
        }
    }
}

#[test]
fn fft_grid_filter_keeps_only_compatible_operations() {
    let cell = simple_cubic();
    let options = SymmetryOptions::new(1e-5);
    let full = Symmetry::new(&cell, &options).unwrap();
    assert_eq!(full.len(), 48);

    let mut options_444 = options.clone();
    options_444.fft_grid = Some([4, 4, 4]);
    let grid444 = Symmetry::new(&cell, &options_444).unwrap();
    assert_eq!(grid444.len(), 48);

    let mut options_464 = options.clone();
    options_464.fft_grid = Some([4, 6, 4]);
    let grid464 = Symmetry::new(&cell, &options_464).unwrap();
    assert_eq!(grid464.len(), 16);
    assert!(grid464.len() < full.len());
    for operation in grid464.operations() {
        for n0 in 0..4 {
            for n1 in 0..6 {
                for n2 in 0..4 {
                    let point = [n0 as f64 / 4.0, n1 as f64 / 6.0, n2 as f64 / 4.0];
                    let rotated = apply_int(operation.rotation(), point);
                    let transformed = [
                        rotated[0] + operation.translation()[0],
                        rotated[1] + operation.translation()[1],
                        rotated[2] + operation.translation()[2],
                    ];
                    let dims = [4.0, 6.0, 4.0];
                    for axis in 0..3 {
                        let steps = transformed[axis] * dims[axis];
                        assert_close(steps - steps.round(), 0.0, 1e-9);
                    }
                }
            }
        }
    }

    let bcc = bcc_same_species();
    let full_bcc = Symmetry::new(&bcc, &options).unwrap();
    assert!(full_bcc.operations().iter().any(|operation| {
        operation
            .translation()
            .iter()
            .any(|&t| circular_diff(t, 0.5) < 1e-8)
    }));
    let mut options_bcc_even = options.clone();
    options_bcc_even.fft_grid = Some([4, 4, 4]);
    let bcc_even = Symmetry::new(&bcc, &options_bcc_even).unwrap();
    assert_eq!(bcc_even.len(), full_bcc.len());

    let mut options_bcc_odd = options;
    options_bcc_odd.fft_grid = Some([5, 5, 5]);
    let bcc_odd = Symmetry::new(&bcc, &options_bcc_odd).unwrap();
    assert!(bcc_odd.len() < full_bcc.len());
    for operation in bcc_odd.operations() {
        for axis in 0..3 {
            let steps = operation.translation()[axis] * 5.0;
            assert_close(steps - steps.round(), 0.0, 1e-9);
        }
    }
}

#[test]
fn magnetic_moments_reduce_the_group() {
    let cell = bcc_same_species();
    let options = SymmetryOptions::new(1e-5);
    let full = Symmetry::new(&cell, &options).unwrap();
    let full_len = full.len();
    assert!(full_len >= 48);

    let mut zero = options.clone();
    zero.magnetic_moments = Some(vec![0.0, 0.0]);
    let zero_symmetry = Symmetry::new(&cell, &zero).unwrap();
    assert_eq!(zero_symmetry.len(), full_len);
    assert!(zero_symmetry.time_reversal());

    let mut ferromagnetic = options.clone();
    ferromagnetic.magnetic_moments = Some(vec![1.0, 1.0]);
    let ferro = Symmetry::new(&cell, &ferromagnetic).unwrap();
    assert_eq!(ferro.len(), full_len);
    assert!(!ferro.time_reversal());

    let mut antiferromagnetic = options;
    antiferromagnetic.magnetic_moments = Some(vec![1.0, -1.0]);
    let antiferro = Symmetry::new(&cell, &antiferromagnetic).unwrap();
    let expected: Vec<_> = full
        .operations()
        .iter()
        .filter(|operation| {
            let map = operation.atom_map();
            map[0] == 0 && map[1] == 1
        })
        .cloned()
        .collect();
    assert_eq!(antiferro.len(), expected.len());
    assert!(antiferro.len() < full_len);
    assert!(!antiferro.is_empty());
    assert!(!antiferro.time_reversal());
    for operation in antiferro.operations() {
        assert_eq!(operation.atom_map(), &[0, 1]);
    }
    assert_group_closed(&antiferro);
}

#[test]
fn magnetic_moments_disable_time_reversal_in_k_reduction() {
    let cell = zincblende();
    let mesh = UniformMesh::new([4, 4, 4], [0.0; 3]).unwrap();
    let options = SymmetryOptions::new(1e-5);
    let nonmagnetic = Symmetry::new(&cell, &options).unwrap();
    assert!(nonmagnetic.time_reversal());

    let mut magnetic_options = options;
    magnetic_options.magnetic_moments = Some(vec![1.0, 1.0]);
    let magnetic = Symmetry::new(&cell, &magnetic_options).unwrap();
    assert!(!magnetic.time_reversal());
    assert_eq!(magnetic.len(), nonmagnetic.len());

    let nonmagnetic_reps = nonmagnetic.reduce_uniform_mesh(&mesh).unwrap();
    let magnetic_reps = magnetic.reduce_uniform_mesh(&mesh).unwrap();
    assert!(magnetic_reps.len() > nonmagnetic_reps.len());
    assert_close(nonmagnetic_reps.weight_sum(), 1.0, WEIGHT_TOL);
    assert_close(magnetic_reps.weight_sum(), 1.0, WEIGHT_TOL);
    assert_eq!(
        nonmagnetic.reciprocal_rotations().len(),
        2 * magnetic.reciprocal_rotations().len()
    );

    for (symmetry, representatives) in [
        (&nonmagnetic, &nonmagnetic_reps),
        (&magnetic, &magnetic_reps),
    ] {
        let expanded = symmetry.expand_representatives(representatives).unwrap();
        assert_eq!(expanded.len(), mesh.len());
        assert_close(expanded.weight_sum(), 1.0, WEIGHT_TOL);
        for point in expanded.points() {
            assert_close(point.weight, mesh.weight(), WEIGHT_TOL);
        }
    }
}

#[test]
fn antiferromagnetic_spatial_subgroup_reduces_k_mesh() {
    let cell = Cell::new(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        vec![
            Atom::new([0.0, 0.0, 0.0], 0).unwrap(),
            Atom::new([0.25, 0.25, 0.25], 0).unwrap(),
        ],
    )
    .unwrap();
    let mesh = UniformMesh::new([4, 4, 4], [0.0; 3]).unwrap();
    let options = SymmetryOptions::new(1e-5);
    let nonmagnetic = Symmetry::new(&cell, &options).unwrap();
    let mut afm_options = options;
    afm_options.magnetic_moments = Some(vec![1.0, -1.0]);
    let afm = Symmetry::new(&cell, &afm_options).unwrap();
    assert!(!afm.time_reversal());
    assert!(afm.len() < nonmagnetic.len());

    let nonmagnetic_reps = nonmagnetic.reduce_uniform_mesh(&mesh).unwrap();
    let afm_reps = afm.reduce_uniform_mesh(&mesh).unwrap();
    assert!(afm_reps.len() > nonmagnetic_reps.len());
    assert_close(afm_reps.weight_sum(), 1.0, WEIGHT_TOL);

    let full = FullMesh::uniform(mesh.clone());
    let full_sum: f64 = full
        .points()
        .iter()
        .map(|point| point.weight * symmetric_function(point.frac))
        .sum();
    let reduced_sum: f64 = afm_reps
        .points()
        .iter()
        .map(|point| point.weight * symmetric_function(point.frac))
        .sum();
    assert_close(reduced_sum, full_sum, 1e-12);

    let expanded = afm.expand_representatives(&afm_reps).unwrap();
    assert_eq!(expanded.len(), mesh.len());
    assert_close(expanded.weight_sum(), 1.0, WEIGHT_TOL);
}

#[test]
fn combined_time_reversal_and_rotation_can_preserve_a_shifted_mesh() {
    let cell = zincblende();
    let symmetry = Symmetry::new(&cell, &SymmetryOptions::new(1e-5)).unwrap();
    assert!(symmetry.time_reversal());
    let mesh = UniformMesh::new([4, 4, 4], [0.25, 0.75, 0.0]).unwrap();
    let inversion = tenro_crystal::ReciprocalRotation::new([[-1, 0, 0], [0, -1, 0], [0, 0, -1]]);
    assert!(!rotation_maps_mesh(&inversion, &mesh));
    let filtered = symmetry.filter_for_uniform_mesh(&mesh).unwrap();
    let filtered_rotations = filtered.reciprocal_rotations();
    for operation in filtered.operations() {
        let effective = operation.effective_reciprocal_rotation();
        assert!(filtered_rotations.contains(&effective));
        assert!(rotation_maps_mesh(&effective, &mesh));
    }
    let mut found_combined = false;
    for operation in symmetry.operations() {
        let rotation = operation.reciprocal_rotation();
        let negated = negate_rotation(rotation);
        if !rotation_maps_mesh(&rotation, &mesh) && rotation_maps_mesh(&negated, &mesh) {
            found_combined = true;
            assert!(!filtered_rotations.contains(&rotation));
            assert!(filtered_rotations.contains(&negated));
            assert!(filtered.operations().iter().any(|accepted| {
                accepted.time_reversal()
                    && accepted.reciprocal_rotation() == rotation
                    && accepted.effective_reciprocal_rotation() == negated
            }));
        }
    }
    assert!(
        found_combined,
        "the zincblende shifted mesh must have a combined operation"
    );
    assert_reduced_sum_matches_full(&mesh, &symmetry);
    let representatives = symmetry.reduce_uniform_mesh(&mesh).unwrap();
    let expanded = filtered.expand_representatives(&representatives).unwrap();
    assert_eq!(expanded.len(), mesh.len());
}

#[test]
fn nonclosed_magnetic_tolerance_selection_is_rejected() {
    let cell = Cell::new(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        vec![
            Atom::new([0.25, 0.0, 0.0], 0).unwrap(),
            Atom::new([0.0, 0.25, 0.0], 0).unwrap(),
            Atom::new([0.0, 0.0, 0.25], 0).unwrap(),
        ],
    )
    .unwrap();
    let tolerance = 1.0e-4;
    let mut options = SymmetryOptions::new(1e-5);
    options.magnetic_moments = Some(vec![1.0, 1.0 + 0.75 * tolerance, 1.0 + 1.5 * tolerance]);
    options.magnetic_tolerance = tolerance;
    assert!(matches!(
        Symmetry::new(&cell, &options),
        Err(SymmetryError::NotClosed { .. })
    ));
}

#[test]
fn nonclosed_mesh_filter_is_rejected() {
    let cell = simple_cubic();
    let symmetry = Symmetry::new(&cell, &SymmetryOptions::new(1e-5)).unwrap();
    let mesh = UniformMesh::new([4, 4, 4], [0.0, 3e-9, 6e-9]).unwrap();
    assert!(matches!(
        symmetry.filter_for_uniform_mesh(&mesh),
        Err(SymmetryError::NotClosed { .. })
    ));
    assert!(matches!(
        symmetry.reduce_uniform_mesh(&mesh),
        Err(SymmetryError::NotClosed { .. })
    ));
}

#[test]
fn incomplete_expansion_under_weaker_group_is_rejected() {
    let cell = zincblende();
    let mesh = UniformMesh::new([4, 4, 4], [0.0; 3]).unwrap();
    let options = SymmetryOptions::new(1e-5);
    let nonmagnetic = Symmetry::new(&cell, &options).unwrap();
    let representatives = nonmagnetic.reduce_uniform_mesh(&mesh).unwrap();

    let mut magnetic_options = options;
    magnetic_options.magnetic_moments = Some(vec![1.0, 1.0]);
    let magnetic = Symmetry::new(&cell, &magnetic_options).unwrap();
    assert!(!magnetic.time_reversal());
    assert!(matches!(
        magnetic.expand_representatives(&representatives),
        Err(SymmetryError::IncompleteExpansion { .. })
    ));
}

#[test]
fn full_mesh_filter_checks_supplied_weights() {
    let cell = simple_cubic();
    let symmetry = Symmetry::new(&cell, &SymmetryOptions::new(1e-5)).unwrap();
    let points = [
        [0.0, 0.0, 0.0],
        [0.25, 0.0, 0.0],
        [0.5, 0.0, 0.0],
        [0.75, 0.0, 0.0],
    ];
    let inversion = tenro_crystal::ReciprocalRotation::new([[-1, 0, 0], [0, -1, 0], [0, 0, -1]]);

    let equal = FullMesh::from_explicit(&points, &[0.25; 4]).unwrap();
    assert!(equal.uniform_mesh().is_some());
    assert!(
        symmetry
            .filter_for_full_mesh(&equal)
            .unwrap()
            .reciprocal_rotations()
            .contains(&inversion)
    );

    let unequal_weights = [0.25, 0.25 + 0.75e-9, 0.25, 0.25 - 0.75e-9];
    let unequal = FullMesh::from_explicit(&points, &unequal_weights).unwrap();
    assert!(unequal.uniform_mesh().is_some());
    assert!(
        !symmetry
            .filter_for_full_mesh(&unequal)
            .unwrap()
            .reciprocal_rotations()
            .contains(&inversion)
    );
    let KList::Representatives(reduced) =
        symmetry.reduce_k_list(&KList::FullMesh(unequal)).unwrap()
    else {
        panic!("expected representatives");
    };
    assert_eq!(reduced.len(), 4);
    assert_close(reduced.weight_sum(), 1.0, WEIGHT_TOL);

    let expanded = symmetry.expand_representatives(&reduced).unwrap();
    assert_eq!(expanded.len(), 4);
    for (point, &weight) in points.iter().zip(unequal_weights.iter()) {
        let found = expanded
            .points()
            .iter()
            .find(|candidate| {
                (0..3).all(|axis| circular_diff(candidate.frac[axis], point[axis]) <= 1e-9)
            })
            .unwrap();
        assert_close(found.weight, weight, 1e-14);
    }
}

#[test]
fn representative_reduction_preserves_supplied_weights() {
    let cell = simple_cubic();
    let symmetry = Symmetry::new(&cell, &SymmetryOptions::new(1e-5)).unwrap();
    let plus = 3.0 / 8.0 + 2.25e-9;
    let minus = 3.0 / 8.0 - 2.25e-9;
    let representatives = Representatives::new([
        ([0.0, 0.0, 0.0], 1.0 / 8.0),
        ([0.5, 0.0, 0.0], plus),
        ([0.5, 0.5, 0.0], minus),
        ([0.5, 0.5, 0.5], 1.0 / 8.0),
    ])
    .unwrap();

    let reduced = symmetry
        .reduce_k_list(&KList::Representatives(representatives))
        .unwrap();
    let KList::Representatives(reduced) = reduced else {
        panic!("expected representatives");
    };
    assert_eq!(reduced.len(), 4);
    let mut saw_plus = false;
    let mut saw_minus = false;
    for point in reduced.points() {
        if (point.weight - plus).abs() <= 1e-12 {
            saw_plus = true;
        }
        if (point.weight - minus).abs() <= 1e-12 {
            saw_minus = true;
        }
    }
    assert!(saw_plus && saw_minus);
    assert_close(reduced.weight_sum(), 1.0, WEIGHT_TOL);

    let expanded = symmetry.expand_representatives(&reduced).unwrap();
    assert_eq!(expanded.len(), 8);
}

#[test]
fn inverse_atom_map_holds_with_nonzero_translations() {
    let cell = fcc_conventional();
    let symmetry = Symmetry::new(&cell, &SymmetryOptions::new(1e-5)).unwrap();
    let atom_count = cell.atoms().len();
    let mut found_nonzero = false;
    let mut found_three_cycle = false;
    for operation in symmetry.operations() {
        if operation
            .translation()
            .iter()
            .any(|&value| circular_diff(value, 0.0) > 1e-8)
        {
            found_nonzero = true;
        }
        let map = operation.atom_map();
        if (0..atom_count).any(|atom| map[map[map[atom]]] == atom && map[atom] != atom) {
            found_three_cycle = true;
        }
        let inverse_rotation = transpose_int(operation.reciprocal_rotation_matrix());
        let inverse_translation =
            apply_int(inverse_rotation, operation.translation()).map(|value| -value);
        for image in 0..atom_count {
            let atom = operation.inverse_atom_map()[image];
            assert_eq!(operation.atom_map()[atom], image);
            let rotated_shift = mat_vec_int(inverse_rotation, operation.atom_shifts()[atom]);
            assert_eq!(
                operation.inverse_atom_shifts()[image],
                [-rotated_shift[0], -rotated_shift[1], -rotated_shift[2]]
            );
            let rotated = apply_int(inverse_rotation, cell.atoms()[image].position);
            let transformed = [
                rotated[0] + inverse_translation[0],
                rotated[1] + inverse_translation[1],
                rotated[2] + inverse_translation[2],
            ];
            let shift = operation.inverse_atom_shifts()[image];
            let target = [
                cell.atoms()[atom].position[0] + f64::from(shift[0]),
                cell.atoms()[atom].position[1] + f64::from(shift[1]),
                cell.atoms()[atom].position[2] + f64::from(shift[2]),
            ];
            assert_vec_close(transformed, target, 1e-10);
        }
    }
    assert!(found_nonzero);
    assert!(found_three_cycle);
}

#[test]
fn reduced_mesh_matches_full_mesh_for_cubic_4x6x4_and_shifted() {
    let cell = simple_cubic();
    let options = SymmetryOptions::new(1e-5);
    let symmetry = Symmetry::new(&cell, &options).unwrap();

    for shift in [
        [0.0, 0.0, 0.0],
        [0.5, 0.5, 0.5],
        [0.5, 0.0, 0.0],
        [0.0, 0.5, 0.0],
    ] {
        let mesh = UniformMesh::new([4, 6, 4], shift).unwrap();
        assert_reduced_sum_matches_full(&mesh, &symmetry);
    }

    let mesh_464 = UniformMesh::new([4, 6, 4], [0.0; 3]).unwrap();
    let filtered_464 = symmetry.filter_for_uniform_mesh(&mesh_464).unwrap();
    assert!(filtered_464.len() < symmetry.len());
    let mesh_shifted = UniformMesh::new([4, 4, 4], [0.5, 0.0, 0.0]).unwrap();
    let filtered_shifted = symmetry.filter_for_uniform_mesh(&mesh_shifted).unwrap();
    assert!(filtered_shifted.len() < symmetry.len());

    for (mesh, filtered) in [(mesh_464, filtered_464), (mesh_shifted, filtered_shifted)] {
        let full = FullMesh::uniform(mesh.clone());
        let representatives = symmetry.reduce_uniform_mesh(&mesh).unwrap();
        assert_close(representatives.weight_sum(), 1.0, WEIGHT_TOL);
        let full_sum: f64 = full
            .points()
            .iter()
            .map(|point| point.weight * symmetric_function(point.frac))
            .sum();
        let reduced_sum: f64 = representatives
            .points()
            .iter()
            .map(|point| point.weight * symmetric_function(point.frac))
            .sum();
        assert_close(reduced_sum, full_sum, 1e-12);

        let rotations = filtered.reciprocal_rotations();
        let expanded = representatives.expand(&rotations).unwrap();
        assert_eq!(expanded.len(), mesh.len());
        let via_symmetry = filtered.expand_representatives(&representatives).unwrap();
        assert_eq!(via_symmetry.len(), mesh.len());
        assert_eq!(
            filtered
                .filter_for_full_mesh(&FullMesh::uniform(mesh.clone()))
                .unwrap()
                .len(),
            filtered.len()
        );
        assert_close(expanded.weight_sum(), 1.0, WEIGHT_TOL);
        for point in expanded.points() {
            assert_close(point.weight, mesh.weight(), WEIGHT_TOL);
        }
        let uniform = expanded.uniform_mesh().unwrap();
        assert_eq!(uniform.dims(), mesh.dims());
        for axis in 0..3 {
            assert_close(uniform.shift()[axis], mesh.shift()[axis], 1e-9);
        }
    }
}

#[test]
fn reduced_mesh_works_for_shifted_464_meshes() {
    let cell = simple_cubic();
    let symmetry = Symmetry::new(&cell, &SymmetryOptions::new(1e-5)).unwrap();
    for shift in [[0.5, 0.5, 0.5], [0.5, 0.0, 0.5]] {
        let mesh = UniformMesh::new([4, 6, 4], shift).unwrap();
        assert_reduced_sum_matches_full(&mesh, &symmetry);
        let filtered = symmetry.filter_for_uniform_mesh(&mesh).unwrap();
        let representatives = symmetry.reduce_uniform_mesh(&mesh).unwrap();
        let expanded = representatives
            .expand(&filtered.reciprocal_rotations())
            .unwrap();
        assert_eq!(expanded.len(), mesh.len());
        for point in expanded.points() {
            assert_close(point.weight, mesh.weight(), WEIGHT_TOL);
        }
    }
}

#[test]
fn k_list_kinds_are_preserved_by_reduction() {
    let cell = simple_cubic();
    let symmetry = Symmetry::new(&cell, &SymmetryOptions::new(1e-5)).unwrap();

    let mesh = UniformMesh::new([2, 2, 2], [0.0; 3]).unwrap();
    let full = KList::FullMesh(FullMesh::uniform(mesh.clone()));
    let reduced = symmetry.reduce_k_list(&full).unwrap();
    let KList::Representatives(representatives) = reduced else {
        panic!("uniform full mesh must reduce to representatives");
    };
    assert_close(representatives.weight_sum(), 1.0, WEIGHT_TOL);

    let path = Path::new([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]).unwrap();
    let reduced_path = symmetry.reduce_k_list(&KList::Path(path.clone())).unwrap();
    assert_eq!(reduced_path, KList::Path(path));

    let explicit_points = [[0.0, 0.0, 0.0], [0.25, 0.0, 0.0]];
    let explicit = FullMesh::from_explicit(&explicit_points, &[0.25, 0.75]).unwrap();
    let reduced_explicit = symmetry
        .reduce_k_list(&KList::FullMesh(explicit.clone()))
        .unwrap();
    assert_eq!(reduced_explicit, KList::FullMesh(explicit));

    let representatives = Representatives::new([
        ([0.0, 0.0, 0.0], 1.0 / 8.0),
        ([0.5, 0.0, 0.0], 3.0 / 8.0),
        ([0.5, 0.5, 0.0], 3.0 / 8.0),
        ([0.5, 0.5, 0.5], 1.0 / 8.0),
    ])
    .unwrap();
    let expanded = symmetry.expand_representatives(&representatives).unwrap();
    assert_eq!(expanded.len(), 8);
    let reduced_reps = symmetry
        .reduce_k_list(&KList::Representatives(representatives))
        .unwrap();
    assert!(matches!(reduced_reps, KList::Representatives(_)));
    let KList::Representatives(reduced_reps) = reduced_reps else {
        panic!("expected representatives");
    };
    assert_close(reduced_reps.weight_sum(), 1.0, WEIGHT_TOL);
}

#[test]
fn reduce_k_list_round_trip_keeps_lower_symmetry_mesh_subgroup() {
    let cell = simple_cubic();
    let symmetry = Symmetry::new(&cell, &SymmetryOptions::new(1e-5)).unwrap();
    for shift in [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]] {
        let mesh = UniformMesh::new([4, 6, 4], shift).unwrap();
        let full = KList::FullMesh(FullMesh::uniform(mesh.clone()));
        let reduced = symmetry.reduce_k_list(&full).unwrap();
        let KList::Representatives(representatives) = &reduced else {
            panic!("expected representatives");
        };
        let source = representatives.source_mesh().unwrap();
        assert_eq!(source.dims(), [4, 6, 4]);
        for axis in 0..3 {
            assert_close(source.shift()[axis], mesh.shift()[axis], 1e-9);
        }
        let reduced_again = symmetry.reduce_k_list(&reduced).unwrap();
        assert_eq!(reduced_again, reduced);
    }
}

#[test]
fn overlapping_representatives_and_ambiguous_lists_are_rejected() {
    let cell = simple_cubic();
    let symmetry = Symmetry::new(&cell, &SymmetryOptions::new(1e-5)).unwrap();
    let reps = Representatives::new([([0.25, 0.0, 0.0], 0.5), ([0.75, 0.0, 0.0], 0.5)]).unwrap();
    assert!(matches!(
        symmetry.expand_representatives(&reps),
        Err(SymmetryError::KMesh(KMeshError::DuplicatePoint { .. }))
    ));

    let ambiguous_points = [[0.0, 0.0, 0.0], [0.25, 0.0, 0.0], [0.5, 0.0, 0.0]];
    assert_eq!(
        KList::classify_explicit(&ambiguous_points, None),
        Err(KMeshError::AmbiguousList)
    );
}

#[test]
fn declared_representatives_expand_with_crystal_group_before_fft_filter() {
    let cell = simple_cubic();
    let options = SymmetryOptions::new(1e-5);
    let full = Symmetry::new(&cell, &options).unwrap();
    let mesh = UniformMesh::new([4, 4, 4], [0.0; 3]).unwrap();
    let source_reps = full.reduce_uniform_mesh(&mesh).unwrap();
    let declared = Representatives::new(
        source_reps
            .points()
            .iter()
            .map(|point| (point.frac, point.weight)),
    )
    .unwrap();

    let mut fft_options = options;
    fft_options.fft_grid = Some([24, 30, 24]);
    let filtered = Symmetry::new(&cell, &fft_options).unwrap();
    assert_eq!(filtered.len(), 16);

    let expanded = filtered.expand_representatives(&declared).unwrap();
    assert_eq!(expanded.len(), 64);
    for axis in 0..3 {
        let average: f64 = expanded
            .points()
            .iter()
            .map(|point| point.weight * (2.0 * PI * point.frac[axis]).cos().powi(2))
            .sum();
        assert_close(average, 0.5, 1e-12);
    }

    let reduced = filtered
        .reduce_k_list(&KList::Representatives(declared))
        .unwrap();
    let KList::Representatives(reduced) = reduced else {
        panic!("expected representatives");
    };
    assert_close(reduced.weight_sum(), 1.0, WEIGHT_TOL);
    let reduced_again = filtered
        .reduce_k_list(&KList::Representatives(reduced.clone()))
        .unwrap();
    assert_eq!(reduced_again, KList::Representatives(reduced));
}

#[test]
fn noisy_diamond_with_fft_grid_keeps_the_closed_group() {
    let cell = diamond_primitive();
    let mut state = 0x1234_5678_9abc_def0_u64;
    for amplitude in [1.0e-9, 1.0e-8, 3.0e-8, 1.0e-7] {
        for sample in 0..8 {
            let noisy = with_cartesian_noise(&cell, amplitude, &mut state);
            let mut options = SymmetryOptions::new(1e-5);
            options.fft_grid = Some([24, 24, 24]);
            let symmetry = Symmetry::new(&noisy, &options).unwrap_or_else(|error| {
                panic!("amplitude {amplitude}, sample {sample}: {error}");
            });
            assert_eq!(symmetry.len(), 48, "amplitude {amplitude}, sample {sample}");
            assert!(symmetry.time_reversal());
            for operation in symmetry.operations() {
                for axis in 0..3 {
                    let steps = operation.translation()[axis] * 24.0;
                    assert_close(steps - steps.round(), 0.0, 1e-12);
                }
            }
        }
    }
}

#[test]
fn noisy_cells_with_fft_grid_keep_atom_shift_relations() {
    let cells = [
        ("diamond", diamond_primitive()),
        ("fcc", fcc_conventional()),
        ("hexagonal", hexagonal()),
    ];
    let symprec = 1e-5;
    let mut state = 0x2468_ace0_1357_9bdf_u64;
    for (name, cell) in &cells {
        for amplitude in [1.0e-9, 1.0e-8, 1.0e-7] {
            for sample in 0..6 {
                let noisy = with_cartesian_noise(cell, amplitude, &mut state);
                let mut options = SymmetryOptions::new(symprec);
                options.fft_grid = Some([24, 24, 24]);
                let symmetry = Symmetry::new(&noisy, &options).unwrap_or_else(|error| {
                    panic!("{name}, amplitude {amplitude}, sample {sample}: {error}");
                });
                let atoms = noisy.atoms();
                for operation in symmetry.operations() {
                    let rotation = operation.rotation();
                    let translation = operation.translation();
                    let inverse_rotation = transpose_int(operation.reciprocal_rotation_matrix());
                    let inverse_translation =
                        apply_int(inverse_rotation, translation).map(|value| -value);
                    for atom in 0..atoms.len() {
                        let image = operation.atom_map()[atom];
                        let rotated = apply_int(rotation, atoms[atom].position);
                        let transformed = [
                            rotated[0] + translation[0],
                            rotated[1] + translation[1],
                            rotated[2] + translation[2],
                        ];
                        let shift = operation.atom_shifts()[atom];
                        let target = [
                            atoms[image].position[0] + f64::from(shift[0]),
                            atoms[image].position[1] + f64::from(shift[1]),
                            atoms[image].position[2] + f64::from(shift[2]),
                        ];
                        let residual = [
                            transformed[0] - target[0],
                            transformed[1] - target[1],
                            transformed[2] - target[2],
                        ];
                        let cartesian = noisy.fractional_to_cartesian(residual);
                        let distance = (cartesian[0] * cartesian[0]
                            + cartesian[1] * cartesian[1]
                            + cartesian[2] * cartesian[2])
                            .sqrt();
                        assert!(
                            distance <= 4.0 * symprec,
                            "{name}, amplitude {amplitude}, sample {sample}: forward relation failed for atom {atom} by {distance}"
                        );

                        assert_eq!(operation.inverse_atom_map()[image], atom);
                        let rotated_shift = mat_vec_int(inverse_rotation, shift);
                        assert_eq!(
                            operation.inverse_atom_shifts()[image],
                            [-rotated_shift[0], -rotated_shift[1], -rotated_shift[2]]
                        );
                        let rotated_image = apply_int(inverse_rotation, atoms[image].position);
                        let inverse_transformed = [
                            rotated_image[0] + inverse_translation[0],
                            rotated_image[1] + inverse_translation[1],
                            rotated_image[2] + inverse_translation[2],
                        ];
                        let inverse_shift = operation.inverse_atom_shifts()[image];
                        let inverse_target = [
                            atoms[atom].position[0] + f64::from(inverse_shift[0]),
                            atoms[atom].position[1] + f64::from(inverse_shift[1]),
                            atoms[atom].position[2] + f64::from(inverse_shift[2]),
                        ];
                        let inverse_residual = [
                            inverse_transformed[0] - inverse_target[0],
                            inverse_transformed[1] - inverse_target[1],
                            inverse_transformed[2] - inverse_target[2],
                        ];
                        let inverse_cartesian = noisy.fractional_to_cartesian(inverse_residual);
                        let inverse_distance = (inverse_cartesian[0] * inverse_cartesian[0]
                            + inverse_cartesian[1] * inverse_cartesian[1]
                            + inverse_cartesian[2] * inverse_cartesian[2])
                            .sqrt();
                        assert!(
                            inverse_distance <= 4.0 * symprec,
                            "{name}, amplitude {amplitude}, sample {sample}: inverse relation failed for atom {atom} by {inverse_distance}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn mesh_filtered_group_expands_declared_representatives_within_mesh_subgroup() {
    let cells = [("sc", simple_cubic()), ("diamond", diamond_primitive())];
    let meshes = [
        UniformMesh::new([4, 4, 4], [0.5, 0.0, 0.0]).unwrap(),
        UniformMesh::new([4, 4, 4], [0.5, 0.5, 0.5]).unwrap(),
        UniformMesh::new([4, 6, 4], [0.0; 3]).unwrap(),
    ];
    for (name, cell) in &cells {
        let symmetry = Symmetry::new(cell, &SymmetryOptions::new(1e-5)).unwrap();
        for mesh in &meshes {
            let filtered = symmetry.filter_for_uniform_mesh(mesh).unwrap();
            let source_reps = filtered.reduce_uniform_mesh(mesh).unwrap();
            let declared = Representatives::new(
                source_reps
                    .points()
                    .iter()
                    .map(|point| (point.frac, point.weight)),
            )
            .unwrap();
            let expanded = filtered.expand_representatives(&declared).unwrap();
            assert_eq!(
                expanded.len(),
                mesh.len(),
                "{name}, dims {:?}, shift {:?}",
                mesh.dims(),
                mesh.shift()
            );
            assert_close(expanded.weight_sum(), 1.0, WEIGHT_TOL);
            for point in expanded.points() {
                assert_close(point.weight, mesh.weight(), WEIGHT_TOL);
            }
            let uniform = expanded.uniform_mesh().unwrap();
            assert_eq!(uniform.dims(), mesh.dims());
            for axis in 0..3 {
                assert_close(uniform.shift()[axis], mesh.shift()[axis], 1e-9);
            }
        }
    }
}

#[test]
fn rounded_mos2_monolayer_keeps_its_fft_compatible_symmetry() {
    let exact = mos2_monolayer(None);
    let rounded = mos2_monolayer(Some(8));
    let options = SymmetryOptions::new(1e-5);
    let exact_symmetry = Symmetry::new(&exact, &options).unwrap();
    assert_eq!(exact_symmetry.len(), 12);

    let mut fft_options = options;
    fft_options.fft_grid = Some([36, 36, 180]);
    let rounded_symmetry = Symmetry::new(&rounded, &fft_options).unwrap();
    assert_eq!(rounded_symmetry.len(), exact_symmetry.len());
}

#[test]
fn noisy_fcc_atom_maps_use_moyo_tolerance() {
    let cell = fcc_conventional();
    let mut state = 0x0fed_cba9_8765_4321_u64;
    for (ratio, expected_len) in [(0.3, Some(192)), (0.4, Some(192)), (0.5, None)] {
        let amplitude = ratio * 1e-5;
        for sample in 0..12 {
            let noisy = with_cartesian_noise(&cell, amplitude, &mut state);
            let symmetry = Symmetry::new(&noisy, &SymmetryOptions::new(1e-5))
                .unwrap_or_else(|error| panic!("ratio {ratio}, sample {sample}: {error}"));
            if let Some(expected_len) = expected_len {
                assert_eq!(
                    symmetry.len(),
                    expected_len,
                    "ratio {ratio}, sample {sample}"
                );
            }
        }
    }
}

#[test]
fn fcc_supercell_symmetry_and_reduction() {
    let cell = fcc_supercell();
    let symmetry = Symmetry::new(&cell, &SymmetryOptions::new(1e-5)).unwrap();
    assert_eq!(symmetry.len(), 1536);
    let mesh = UniformMesh::new([4, 4, 4], [0.0; 3]).unwrap();
    let representatives = symmetry.reduce_uniform_mesh(&mesh).unwrap();
    assert_close(representatives.weight_sum(), 1.0, WEIGHT_TOL);
    let expanded = symmetry.expand_representatives(&representatives).unwrap();
    assert_eq!(expanded.len(), mesh.len());
    assert_close(expanded.weight_sum(), 1.0, WEIGHT_TOL);
}

#[test]
fn symmetry_options_validate_inputs() {
    let cell = simple_cubic();
    assert_eq!(
        Symmetry::new(&cell, &SymmetryOptions::new(0.0)),
        Err(SymmetryError::NonPositiveSymprec { symprec: 0.0 })
    );
    assert!(matches!(
        Symmetry::new(&cell, &SymmetryOptions::new(f64::NAN)),
        Err(SymmetryError::NonFiniteSymprec { .. })
    ));
    let mut options = SymmetryOptions::new(1e-5);
    options.fft_grid = Some([4, 0, 4]);
    assert_eq!(
        Symmetry::new(&cell, &options),
        Err(SymmetryError::ZeroFftGridDimension { axis: 1 })
    );
    let mut options = SymmetryOptions::new(1e-5);
    options.magnetic_moments = Some(vec![1.0, 2.0]);
    assert_eq!(
        Symmetry::new(&cell, &options),
        Err(SymmetryError::MagneticMomentsLengthMismatch {
            atoms: 1,
            moments: 2
        })
    );
    let mut options = SymmetryOptions::new(1e-5);
    options.magnetic_moments = Some(vec![f64::INFINITY]);
    assert_eq!(
        Symmetry::new(&cell, &options),
        Err(SymmetryError::NonFiniteMoment { index: 0 })
    );
    let mut options = SymmetryOptions::new(1e-5);
    options.magnetic_tolerance = -1.0;
    assert_eq!(
        Symmetry::new(&cell, &options),
        Err(SymmetryError::NegativeMagneticTolerance { tolerance: -1.0 })
    );
    let wrapped = SymmetryError::KMesh(KMeshError::EmptyList);
    assert!(std::error::Error::source(&wrapped).is_some());
}
