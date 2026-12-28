use std::f64::consts::PI;

use tenro_crystal::{Atom, Cell, CellError};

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

fn skewed_lattice() -> [[f64; 3]; 3] {
    [[2.0, 0.0, 0.0], [1.0, 3.0, 0.0], [0.5, 0.25, 4.0]]
}

#[test]
fn cubic_cell_volume_and_reciprocal() {
    let cell = simple_cubic();
    assert_close(cell.volume(), 1.0, 1e-14);
    let reciprocal = *cell.reciprocal();
    for (i, b_row) in reciprocal.iter().enumerate() {
        for (j, b) in b_row.iter().enumerate() {
            let expected = if i == j { 2.0 * PI } else { 0.0 };
            assert_close(*b, expected, 1e-14);
        }
    }
}

#[test]
fn skewed_cell_reciprocal_relations_and_round_trips() {
    let cell = Cell::new(skewed_lattice(), Vec::new()).unwrap();
    assert_close(cell.volume(), 24.0, 1e-12);

    let lattice = *cell.lattice();
    let reciprocal = *cell.reciprocal();
    for (i, a) in lattice.iter().enumerate() {
        for (j, b) in reciprocal.iter().enumerate() {
            let dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
            let expected = if i == j { 2.0 * PI } else { 0.0 };
            assert_close(dot, expected, 1e-12);
        }
    }

    let frac = [0.3, -0.2, 1.7];
    let cart = cell.fractional_to_cartesian(frac);
    let back = cell.cartesian_to_fractional(cart);
    assert_vec_close(back, frac, 1e-12);

    let k_frac = [0.125, -0.375, 0.5];
    let k_cart = cell.reciprocal_to_cartesian(k_frac);
    let k_back = cell.cartesian_to_reciprocal(k_cart);
    assert_vec_close(k_back, k_frac, 1e-12);
}

#[test]
fn left_handed_lattice_has_positive_volume_and_dual_basis() {
    let lattice = [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]];
    let cell = Cell::new(lattice, Vec::new()).unwrap();
    assert_close(cell.volume(), 1.0, 1e-14);
    let reciprocal = *cell.reciprocal();
    for (i, a) in lattice.iter().enumerate() {
        for (j, b) in reciprocal.iter().enumerate() {
            let dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
            let expected = if i == j { 2.0 * PI } else { 0.0 };
            assert_close(dot, expected, 1e-14);
        }
    }
}

#[test]
fn rejects_bad_lattices_and_positions() {
    let singular = Cell::new(
        [[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
        Vec::new(),
    );
    assert_eq!(singular, Err(CellError::SingularLattice));

    let zero = Cell::new([[0.0; 3]; 3], Vec::new());
    assert_eq!(zero, Err(CellError::SingularLattice));

    let non_finite = Cell::new(
        [[f64::NAN, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        Vec::new(),
    );
    assert_eq!(non_finite, Err(CellError::NonFiniteLattice));

    let bad_atom = Cell::new(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        vec![Atom {
            position: [f64::INFINITY, 0.0, 0.0],
            species: 0,
        }],
    );
    assert_eq!(bad_atom, Err(CellError::NonFiniteAtomPosition { index: 0 }));
    assert_eq!(
        Atom::new([f64::INFINITY, 0.0, 0.0], 0),
        Err(CellError::NonFinitePosition)
    );
}

#[test]
fn atom_positions_are_wrapped_and_mapped_to_cartesian() {
    let cell = Cell::new(
        [[2.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 4.0]],
        vec![Atom::new([-0.25, 1.25, 0.5], 7).unwrap()],
    )
    .unwrap();
    let atom = &cell.atoms()[0];
    assert_eq!(atom.species, 7);
    assert_vec_close(atom.position, [0.75, 0.25, 0.5], 1e-14);
    assert_vec_close(cell.atom_cartesian(0).unwrap(), [1.5, 0.75, 2.0], 1e-14);
}

#[test]
fn neighbor_search_simple_cubic_shells() {
    let cell = simple_cubic();
    let neighbors = cell.neighbors(0, 1.05).unwrap();
    assert_eq!(neighbors.len(), 6);
    let shifts: Vec<[i32; 3]> = neighbors.iter().map(|neighbor| neighbor.shift).collect();
    assert_eq!(
        shifts,
        vec![
            [-1, 0, 0],
            [0, -1, 0],
            [0, 0, -1],
            [0, 0, 1],
            [0, 1, 0],
            [1, 0, 0]
        ]
    );
    for neighbor in &neighbors {
        assert_eq!(neighbor.atom, 0);
        assert_close(neighbor.distance, 1.0, 1e-14);
    }

    let exact = cell.neighbors(0, 1.0).unwrap();
    assert_eq!(exact.len(), 6);
    let empty = cell.neighbors(0, 0.99).unwrap();
    assert!(empty.is_empty());

    let second_shell = cell.neighbors(0, 1.42).unwrap();
    assert_eq!(second_shell.len(), 18);
    assert_close(second_shell[6].distance, 2.0_f64.sqrt(), 1e-14);
}

#[test]
fn neighbor_search_with_two_atoms_and_ordering() {
    let cell = Cell::new(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        vec![
            Atom::new([0.0, 0.0, 0.0], 0).unwrap(),
            Atom::new([0.5, 0.0, 0.0], 0).unwrap(),
        ],
    )
    .unwrap();
    let neighbors = cell.neighbors(0, 0.51).unwrap();
    assert_eq!(neighbors.len(), 2);
    assert_eq!(neighbors[0].atom, 1);
    assert_eq!(neighbors[0].shift, [-1, 0, 0]);
    assert_eq!(neighbors[1].atom, 1);
    assert_eq!(neighbors[1].shift, [0, 0, 0]);
    assert_close(neighbors[0].distance, 0.5, 1e-14);
    assert_close(neighbors[1].distance, 0.5, 1e-14);
}

#[test]
fn neighbor_search_matches_brute_force_in_skewed_cell() {
    let lattice = [[2.0, 0.0, 0.0], [3.0, 1.0, 0.0], [2.5, 1.5, 1.0]];
    let cell = Cell::new(
        lattice,
        vec![
            Atom::new([0.1, 0.2, 0.3], 0).unwrap(),
            Atom::new([0.6, 0.1, 0.8], 1).unwrap(),
        ],
    )
    .unwrap();
    let cutoff = 2.5;
    let neighbors = cell.neighbors(0, cutoff).unwrap();

    let mut brute = Vec::new();
    let origin = cell.atoms()[0].position;
    for (index, atom) in cell.atoms().iter().enumerate() {
        for n0 in -8_i32..=8 {
            for n1 in -8_i32..=8 {
                for n2 in -8_i32..=8 {
                    if index == 0 && n0 == 0 && n1 == 0 && n2 == 0 {
                        continue;
                    }
                    let frac = [
                        atom.position[0] - origin[0] + n0 as f64,
                        atom.position[1] - origin[1] + n1 as f64,
                        atom.position[2] - origin[2] + n2 as f64,
                    ];
                    let cart = cell.fractional_to_cartesian(frac);
                    let distance =
                        (cart[0] * cart[0] + cart[1] * cart[1] + cart[2] * cart[2]).sqrt();
                    if distance <= cutoff {
                        brute.push((index, [n0, n1, n2], distance));
                    }
                }
            }
        }
    }
    let mut neighbor_keys: Vec<(usize, [i32; 3])> = neighbors
        .iter()
        .map(|neighbor| (neighbor.atom, neighbor.shift))
        .collect();
    let mut brute_keys: Vec<(usize, [i32; 3])> = brute
        .iter()
        .map(|&(atom, shift, _)| (atom, shift))
        .collect();
    neighbor_keys.sort_unstable();
    brute_keys.sort_unstable();
    assert_eq!(neighbor_keys, brute_keys);
    assert!(
        neighbors
            .iter()
            .any(|neighbor| neighbor.shift.iter().any(|&shift| shift.abs() > 1))
    );
    for neighbor in &neighbors {
        let distance = brute
            .iter()
            .find(|&&(atom, shift, _)| atom == neighbor.atom && shift == neighbor.shift)
            .unwrap()
            .2;
        assert_close(neighbor.distance, distance, 1e-12);
    }
    for pair in neighbors.windows(2) {
        assert!(pair[0].distance <= pair[1].distance);
    }
}

#[test]
fn neighbor_search_rejects_bad_arguments() {
    let cell = simple_cubic();
    assert_eq!(
        cell.neighbors(1, 1.0),
        Err(CellError::AtomIndexOutOfBounds { index: 1, len: 1 })
    );
    assert_eq!(
        cell.neighbors(0, -0.1),
        Err(CellError::NegativeCutoff { cutoff: -0.1 })
    );
    assert_eq!(cell.neighbors(0, f64::NAN), Err(CellError::NonFiniteCutoff));
}

#[test]
fn tiny_lattice_keeps_reciprocal_finite() {
    let side = 1.0e-105;
    let cell = Cell::new(
        [[side, 0.0, 0.0], [0.0, side, 0.0], [0.0, 0.0, side]],
        Vec::new(),
    )
    .unwrap();
    assert_close(cell.volume(), side.powi(3), 0.0);
    for row in cell.reciprocal() {
        for component in row {
            assert!(component.is_finite());
        }
    }
    let expected = 2.0 * PI / side;
    let relative = (cell.reciprocal()[0][0] - expected).abs() / expected;
    assert!(relative <= 1.0e-8, "relative error {relative}");
}

#[test]
fn elongated_lattice_is_not_singular() {
    let cell = Cell::new(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0e7]],
        Vec::new(),
    )
    .unwrap();
    assert_close(cell.volume(), 1.0e7, 1e-3);
}
