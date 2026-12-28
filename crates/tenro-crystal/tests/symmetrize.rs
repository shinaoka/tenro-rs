use std::f64::consts::PI;

use tenro_crystal::{
    Atom, Cell, Symmetry, SymmetryError, SymmetryOperation, SymmetryOptions, UniformMesh,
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

fn two_atom_cubic() -> Cell {
    Cell::new(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        vec![
            Atom::new([0.0, 0.0, 0.0], 0).unwrap(),
            Atom::new([0.25, 0.25, 0.25], 1).unwrap(),
        ],
    )
    .unwrap()
}

fn trigonal_three_atoms() -> Cell {
    Cell::new(
        [
            [1.0, 0.0, 0.0],
            [-0.5, 3.0_f64.sqrt() / 2.0, 0.0],
            [0.0, 0.0, 1.5],
        ],
        vec![
            Atom::new([0.125, 0.25, 0.125], 0).unwrap(),
            Atom::new([0.75, 0.875, 0.125], 0).unwrap(),
            Atom::new([0.125, 0.875, 0.125], 0).unwrap(),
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

fn tetragonal_dimer() -> Cell {
    Cell::new(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.5]],
        vec![
            Atom::new([0.0, 0.0, 0.2], 0).unwrap(),
            Atom::new([0.0, 0.0, 0.8], 0).unwrap(),
        ],
    )
    .unwrap()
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

fn apply_int(a: [[i32; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        a[0][0] as f64 * v[0] + a[0][1] as f64 * v[1] + a[0][2] as f64 * v[2],
        a[1][0] as f64 * v[0] + a[1][1] as f64 * v[1] + a[1][2] as f64 * v[2],
        a[2][0] as f64 * v[0] + a[2][1] as f64 * v[1] + a[2][2] as f64 * v[2],
    ]
}

fn wrap(value: f64) -> f64 {
    let wrapped = value.rem_euclid(1.0);
    if wrapped >= 1.0 { 0.0 } else { wrapped }
}

fn circular_diff(a: f64, b: f64) -> f64 {
    let diff = (a - b).abs();
    diff.min(1.0 - diff)
}

fn find_operation(
    symmetry: &Symmetry,
    rotation: [[i32; 3]; 3],
    translation: [f64; 3],
) -> Option<&SymmetryOperation> {
    symmetry.operations().iter().find(|operation| {
        operation.rotation() == rotation
            && (0..3)
                .all(|axis| circular_diff(operation.translation()[axis], translation[axis]) <= 1e-8)
    })
}

fn composed_operation<'a>(
    symmetry: &'a Symmetry,
    left: &SymmetryOperation,
    right: &SymmetryOperation,
) -> &'a SymmetryOperation {
    let rotation = mat_mul_int(left.rotation(), right.rotation());
    let rotated = apply_int(left.rotation(), right.translation());
    let translation = [
        wrap(rotated[0] + left.translation()[0]),
        wrap(rotated[1] + left.translation()[1]),
        wrap(rotated[2] + left.translation()[2]),
    ];
    find_operation(symmetry, rotation, translation).expect("group is closed")
}

fn cmul(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]]
}

fn assert_complex_close(actual: [f64; 2], expected: [f64; 2], tol: f64) {
    assert_close(actual[0], expected[0], tol);
    assert_close(actual[1], expected[1], tol);
}

fn check_g_vector_action(cell: &Cell) {
    let symmetry = Symmetry::new(cell, &SymmetryOptions::new(1e-5)).unwrap();
    let vectors = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, -2, 3], [-2, 1, 0]];
    for g in vectors {
        let g_cart = cell.reciprocal_to_cartesian([g[0] as f64, g[1] as f64, g[2] as f64]);
        for operation in symmetry.operations() {
            let image = operation.map_g_vector(g).unwrap();
            let image_cart =
                cell.reciprocal_to_cartesian([image[0] as f64, image[1] as f64, image[2] as f64]);
            let rotated = mat_vec(operation.cartesian_rotation(), g_cart);
            assert_vec_close(image_cart, rotated, 1e-10);
        }
        for left in symmetry.operations() {
            for right in symmetry.operations() {
                let composed = composed_operation(&symmetry, left, right);
                assert_eq!(
                    composed.map_g_vector(g).unwrap(),
                    left.map_g_vector(right.map_g_vector(g).unwrap()).unwrap()
                );
            }
        }
    }
}

#[test]
fn g_vector_action_matches_cartesian_rotation_and_group_composition() {
    check_g_vector_action(&simple_cubic());
    check_g_vector_action(&hexagonal());
    check_g_vector_action(&two_atom_cubic());
}

#[test]
fn g_vector_phase_is_consistent_with_images_and_group_composition() {
    let cells = [
        simple_cubic(),
        hexagonal(),
        two_atom_cubic(),
        bcc_same_species(),
    ];
    let vectors = [[1, 0, 0], [1, 2, -1], [-2, 1, 3]];
    for cell in &cells {
        let symmetry = Symmetry::new(cell, &SymmetryOptions::new(1e-5)).unwrap();
        for g in vectors {
            for operation in symmetry.operations() {
                let image = operation.map_g_vector(g).unwrap();
                let phase = operation.g_vector_phase(image);
                assert_close(phase[0] * phase[0] + phase[1] * phase[1], 1.0, 1e-12);
                let negated = operation.map_g_vector([-g[0], -g[1], -g[2]]).unwrap();
                assert_eq!(negated, [-image[0], -image[1], -image[2]]);
                let negated_phase = operation.g_vector_phase(negated);
                assert_complex_close(negated_phase, [phase[0], -phase[1]], 1e-12);
            }
            for left in symmetry.operations() {
                for right in symmetry.operations() {
                    let composed = composed_operation(&symmetry, left, right);
                    let image_right = right.map_g_vector(g).unwrap();
                    let image = left.map_g_vector(image_right).unwrap();
                    assert_eq!(image, composed.map_g_vector(g).unwrap());
                    let product = cmul(
                        left.g_vector_phase(image),
                        right.g_vector_phase(image_right),
                    );
                    assert_complex_close(product, composed.g_vector_phase(image), 1e-10);
                }
            }
        }
    }
}

#[test]
fn g_vector_phase_uses_fractional_translation() {
    let cell = bcc_same_species();
    let symmetry = Symmetry::new(&cell, &SymmetryOptions::new(1e-5)).unwrap();
    let translation = find_operation(
        &symmetry,
        [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        [0.5, 0.5, 0.5],
    )
    .expect("bcc has a half-cell translation");
    let phase = translation.g_vector_phase([1, 0, 0]);
    assert_complex_close(phase, [-1.0, 0.0], 1e-12);
    let phase_even = translation.g_vector_phase([1, 1, 0]);
    assert_complex_close(phase_even, [1.0, 0.0], 1e-12);
    let phase_odd = translation.g_vector_phase([0, 0, 1]);
    assert_complex_close(phase_odd, [-1.0, 0.0], 1e-12);
    let direct = translation.g_vector_phase([1, -2, 3]);
    let angle = -2.0 * PI * (0.5 - 1.0 + 1.5);
    assert_complex_close(direct, [angle.cos(), angle.sin()], 1e-12);
}

#[test]
fn cubic_symmetrization_kills_vectors_and_isotropizes_stress() {
    let cell = simple_cubic();
    let symmetry = Symmetry::new(&cell, &SymmetryOptions::new(1e-5)).unwrap();
    let mut forces = [[1.0, 2.0, 3.0]];
    symmetry.symmetrize_forces(&mut forces).unwrap();
    assert_vec_close(forces[0], [0.0, 0.0, 0.0], 1e-12);

    let mut stress = [[1.0, 0.5, 0.2], [0.3, 2.0, 0.7], [0.1, 0.4, 3.0]];
    symmetry.symmetrize_stress(&mut stress);
    let expected = [[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]];
    for row in 0..3 {
        assert_vec_close(stress[row], expected[row], 1e-12);
    }
    let once = stress;
    symmetry.symmetrize_stress(&mut stress);
    for row in 0..3 {
        assert_vec_close(stress[row], once[row], 1e-14);
    }
}

#[test]
fn tetragonal_dimer_force_symmetrization_permutes_atoms() {
    let cell = tetragonal_dimer();
    let symmetry = Symmetry::new(&cell, &SymmetryOptions::new(1e-5)).unwrap();
    let input = [[0.3, -0.2, 1.1], [-0.5, 0.4, 0.7]];
    let mut forces = input;
    symmetry.symmetrize_forces(&mut forces).unwrap();
    assert_vec_close(forces[0], [0.0, 0.0, 0.2], 1e-12);
    assert_vec_close(forces[1], [0.0, 0.0, -0.2], 1e-12);

    for operation in symmetry.operations() {
        let map = operation.atom_map();
        let rotation = operation.cartesian_rotation();
        for atom in 0..2 {
            let expected = mat_vec(rotation, forces[atom]);
            assert_vec_close(forces[map[atom]], expected, 1e-12);
        }
    }
    let once = forces;
    symmetry.symmetrize_forces(&mut forces).unwrap();
    assert_vec_close(forces[0], once[0], 1e-14);
    assert_vec_close(forces[1], once[1], 1e-14);
}

#[test]
fn magnetic_subgroup_is_used_for_force_symmetrization() {
    let cell = tetragonal_dimer();
    let mut options = SymmetryOptions::new(1e-5);
    options.magnetic_moments = Some(vec![1.0, -1.0]);
    let magnetic = Symmetry::new(&cell, &options).unwrap();
    let nonmagnetic = Symmetry::new(&cell, &SymmetryOptions::new(1e-5)).unwrap();
    assert!(magnetic.len() < nonmagnetic.len());

    let input = [[0.3, -0.2, 1.1], [-0.5, 0.4, 0.7]];
    let mut magnetic_forces = input;
    magnetic.symmetrize_forces(&mut magnetic_forces).unwrap();
    assert_vec_close(magnetic_forces[0], [0.0, 0.0, 1.1], 1e-12);
    assert_vec_close(magnetic_forces[1], [0.0, 0.0, 0.7], 1e-12);

    let mut nonmagnetic_forces = input;
    nonmagnetic
        .symmetrize_forces(&mut nonmagnetic_forces)
        .unwrap();
    assert_vec_close(nonmagnetic_forces[0], [0.0, 0.0, 0.2], 1e-12);
    assert_vec_close(nonmagnetic_forces[1], [0.0, 0.0, -0.2], 1e-12);

    for operation in magnetic.operations() {
        let map = operation.atom_map();
        let rotation = operation.cartesian_rotation();
        for atom in 0..2 {
            let expected = mat_vec(rotation, magnetic_forces[atom]);
            assert_vec_close(magnetic_forces[map[atom]], expected, 1e-12);
        }
    }
}

#[test]
fn mesh_filtered_group_is_used_for_symmetrization() {
    let cell = simple_cubic();
    let symmetry = Symmetry::new(&cell, &SymmetryOptions::new(1e-5)).unwrap();
    let mesh = UniformMesh::new([4, 6, 4], [0.0; 3]).unwrap();
    let filtered = symmetry.filter_for_uniform_mesh(&mesh).unwrap();
    assert!(filtered.len() < symmetry.len());

    let mut stress = [[1.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 3.0]];
    filtered.symmetrize_stress(&mut stress);
    assert_close(stress[0][0], 2.0, 1e-12);
    assert_close(stress[1][1], 5.0, 1e-12);
    assert_close(stress[2][2], 2.0, 1e-12);
    assert_close(stress[0][1], 0.0, 1e-12);

    let mut cubic_stress = [[1.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 3.0]];
    symmetry.symmetrize_stress(&mut cubic_stress);
    for (axis, row) in cubic_stress.iter().enumerate() {
        for (col, &value) in row.iter().enumerate() {
            assert_close(value, if axis == col { 3.0 } else { 0.0 }, 1e-12);
        }
    }
    for operation in filtered.operations() {
        let rotation = operation.cartesian_rotation();
        let transformed = mat_mul(transpose(rotation), mat_mul(stress, rotation));
        for row in 0..3 {
            assert_vec_close(transformed[row], stress[row], 1e-12);
        }
    }
}

#[test]
fn spatial_operations_collapse_time_reversal_duplicates() {
    let cell = two_atom_cubic();
    let symmetry = Symmetry::new(&cell, &SymmetryOptions::new(1e-5)).unwrap();
    let mesh = UniformMesh::new([4, 4, 4], [0.0; 3]).unwrap();
    let filtered = symmetry.filter_for_uniform_mesh(&mesh).unwrap();
    assert!(
        filtered
            .operations()
            .iter()
            .any(|operation| operation.time_reversal())
    );
    let spatial = filtered.spatial_operations();
    assert!(!spatial.is_empty());
    assert!(spatial.len() < filtered.len());
    assert_eq!(spatial.len(), symmetry.len());
    for (index, left) in spatial.iter().enumerate() {
        for right in spatial.iter().skip(index + 1) {
            assert!(
                left.rotation() != right.rotation()
                    || left
                        .translation()
                        .iter()
                        .zip(right.translation().iter())
                        .any(|(a, b)| circular_diff(*a, *b) > 1e-12)
            );
        }
    }
    for operation in filtered.operations() {
        assert!(spatial.iter().any(|candidate| {
            candidate.rotation() == operation.rotation()
                && candidate
                    .translation()
                    .iter()
                    .zip(operation.translation().iter())
                    .all(|(a, b)| circular_diff(*a, *b) <= 1e-12)
        }));
    }

    let input = [[0.3, -0.2, 1.1], [-0.5, 0.4, 0.7]];
    let mut forces = input;
    filtered.symmetrize_forces(&mut forces).unwrap();
    for operation in &spatial {
        let map = operation.atom_map();
        let rotation = operation.cartesian_rotation();
        for atom in 0..2 {
            let expected = mat_vec(rotation, forces[atom]);
            assert_vec_close(forces[map[atom]], expected, 1e-12);
        }
    }
}

#[test]
fn g_vector_action_ignores_time_reversal_on_filtered_group() {
    let cell = simple_cubic();
    let symmetry = Symmetry::new(&cell, &SymmetryOptions::new(1e-5)).unwrap();
    let mesh = UniformMesh::new([4, 4, 4], [0.0; 3]).unwrap();
    let filtered = symmetry.filter_for_uniform_mesh(&mesh).unwrap();
    assert!(
        filtered
            .operations()
            .iter()
            .any(|operation| operation.time_reversal())
    );
    let vectors = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, -2, 3], [-2, 1, 0]];
    for g in vectors {
        let g_cart = cell.reciprocal_to_cartesian([g[0] as f64, g[1] as f64, g[2] as f64]);
        for operation in filtered.operations() {
            let image = operation.map_g_vector(g).unwrap();
            let image_cart =
                cell.reciprocal_to_cartesian([image[0] as f64, image[1] as f64, image[2] as f64]);
            let rotated = mat_vec(operation.cartesian_rotation(), g_cart);
            assert_vec_close(image_cart, rotated, 1e-10);
        }
    }
}

#[test]
fn threefold_force_symmetrization_follows_rotation_and_atom_map() {
    let cell = trigonal_three_atoms();
    let symmetry = Symmetry::new(&cell, &SymmetryOptions::new(1e-5)).unwrap();
    let threefold = symmetry
        .operations()
        .iter()
        .find(|operation| operation.rotation() == [[0, -1, 0], [1, -1, 0], [0, 0, 1]])
        .expect("three-fold rotation");
    let map = threefold.atom_map();
    assert_eq!(map.len(), 3);
    for (atom, &image) in map.iter().enumerate() {
        assert_ne!(atom, image, "three-fold map must cycle all atoms");
    }

    let input = [[0.7, -0.3, 1.1], [-0.4, 0.9, -0.2], [0.2, 0.5, 0.8]];
    let mut forces = input;
    symmetry.symmetrize_forces(&mut forces).unwrap();
    for operation in symmetry.operations() {
        let map = operation.atom_map();
        let rotation = operation.cartesian_rotation();
        for atom in 0..3 {
            let expected = mat_vec(rotation, forces[atom]);
            assert_vec_close(forces[map[atom]], expected, 1e-12);
        }
    }
}

#[test]
fn g_vector_phase_has_an_independent_non_real_value() {
    let cell = Cell::new(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        vec![Atom::new([0.125, 0.0, 0.0], 0).unwrap()],
    )
    .unwrap();
    let symmetry = Symmetry::new(&cell, &SymmetryOptions::new(1e-5)).unwrap();
    let inversion = symmetry
        .operations()
        .iter()
        .find(|operation| operation.rotation() == [[-1, 0, 0], [0, -1, 0], [0, 0, -1]])
        .expect("inversion about the atom");
    assert_vec_close(inversion.translation(), [0.25, 0.0, 0.0], 1e-12);
    let g = [1, 0, 0];
    let image = inversion.map_g_vector(g).unwrap();
    assert_eq!(image, [-1, 0, 0]);
    assert_complex_close(inversion.g_vector_phase(image), [0.0, 1.0], 1e-12);
    assert_complex_close(inversion.g_vector_phase(g), [0.0, -1.0], 1e-12);
}

#[test]
fn g_vector_overflow_is_rejected() {
    let cell = simple_cubic();
    let symmetry = Symmetry::new(&cell, &SymmetryOptions::new(1e-5)).unwrap();
    let inversion = symmetry
        .operations()
        .iter()
        .find(|operation| operation.rotation() == [[-1, 0, 0], [0, -1, 0], [0, 0, -1]])
        .unwrap();
    assert_eq!(
        inversion.map_g_vector([i32::MIN, 0, 0]),
        Err(SymmetryError::GVectorOverflow {
            vector: [i32::MIN, 0, 0]
        })
    );
}

#[test]
fn identity_only_group_returns_the_symmetric_part_of_stress() {
    let cell = Cell::new(
        [[1.0, 0.0, 0.0], [0.13, 1.1, 0.0], [0.07, 0.19, 1.2]],
        vec![
            Atom::new([0.123, 0.456, 0.789], 0).unwrap(),
            Atom::new([0.271, 0.314, 0.198], 1).unwrap(),
        ],
    )
    .unwrap();
    let symmetry = Symmetry::new(&cell, &SymmetryOptions::new(1e-5)).unwrap();
    assert_eq!(symmetry.len(), 1);
    let mut stress = [[1.0, 2.0, 0.5], [4.0, 5.0, 0.25], [0.0, 0.75, 6.0]];
    symmetry.symmetrize_stress(&mut stress);
    assert_vec_close(stress[0], [1.0, 3.0, 0.25], 1e-12);
    assert_vec_close(stress[1], [3.0, 5.0, 0.5], 1e-12);
    assert_vec_close(stress[2], [0.25, 0.5, 6.0], 1e-12);
}

#[test]
fn gamma_mesh_filter_keeps_time_reversal_duplicates_before_spatial_projection() {
    let cell = two_atom_cubic();
    let symmetry = Symmetry::new(&cell, &SymmetryOptions::new(1e-5)).unwrap();
    let mesh = UniformMesh::new([4, 4, 4], [0.0; 3]).unwrap();
    let filtered = symmetry.filter_for_uniform_mesh(&mesh).unwrap();
    let spatial = filtered.spatial_operations();
    assert_eq!(filtered.len(), 2 * spatial.len());
    assert_eq!(spatial.len(), symmetry.len());
}

#[test]
fn force_count_mismatch_is_rejected() {
    let cell = simple_cubic();
    let symmetry = Symmetry::new(&cell, &SymmetryOptions::new(1e-5)).unwrap();
    let mut forces = [[0.0; 3]; 2];
    assert_eq!(
        symmetry.symmetrize_forces(&mut forces),
        Err(SymmetryError::ForceCountMismatch {
            atoms: 1,
            forces: 2
        })
    );
    assert_eq!(
        SymmetryError::ForceCountMismatch {
            atoms: 1,
            forces: 2
        }
        .to_string(),
        "got 2 force vectors for 1 atoms"
    );
}
