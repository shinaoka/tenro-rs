use tenro_crystal::{Atom, Cell, EwaldError, EwaldOptions, EwaldResult, Matrix3, ewald};

fn assert_close(actual: f64, expected: f64, tol: f64) {
    assert!(
        (actual - expected).abs() <= tol,
        "expected {expected}, got {actual} (diff {}, tol {tol})",
        (actual - expected).abs()
    );
}

fn cubic_cell(side: f64, atoms: Vec<Atom>) -> Cell {
    Cell::new(
        [[side, 0.0, 0.0], [0.0, side, 0.0], [0.0, 0.0, side]],
        atoms,
    )
    .unwrap()
}

fn nacl_cell() -> (Cell, Vec<f64>) {
    // Conventional cubic cell, side 2 r0, four ion pairs.
    let side = 2.0;
    let mut atoms = Vec::new();
    for position in [
        [0.0, 0.0, 0.0],
        [0.0, 0.5, 0.5],
        [0.5, 0.0, 0.5],
        [0.5, 0.5, 0.0],
        [0.5, 0.0, 0.0],
        [0.0, 0.5, 0.0],
        [0.0, 0.0, 0.5],
        [0.5, 0.5, 0.5],
    ] {
        atoms.push(Atom::new(position, 0).unwrap());
    }
    (
        cubic_cell(side, atoms),
        vec![1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0],
    )
}

fn cscl_cell() -> (Cell, Vec<f64>) {
    // Conventional cubic cell, side 2 r0 / sqrt(3), one ion pair.
    let side = 2.0 / 3.0_f64.sqrt();
    let atoms = vec![
        Atom::new([0.0, 0.0, 0.0], 0).unwrap(),
        Atom::new([0.5, 0.5, 0.5], 1).unwrap(),
    ];
    (cubic_cell(side, atoms), vec![1.0, -1.0])
}

fn zns_cell() -> (Cell, Vec<f64>) {
    // Zinc-blende conventional cubic cell, side 4 r0 / sqrt(3), four ion pairs.
    let side = 4.0 / 3.0_f64.sqrt();
    let mut atoms = Vec::new();
    for position in [
        [0.0, 0.0, 0.0],
        [0.0, 0.5, 0.5],
        [0.5, 0.0, 0.5],
        [0.5, 0.5, 0.0],
        [0.25, 0.25, 0.25],
        [0.25, 0.75, 0.75],
        [0.75, 0.25, 0.75],
        [0.75, 0.75, 0.25],
    ] {
        atoms.push(Atom::new(position, 0).unwrap());
    }
    (
        cubic_cell(side, atoms),
        vec![1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0],
    )
}

fn skewed_cell() -> (Cell, Vec<f64>) {
    let lattice = [[2.0, 0.1, 0.0], [0.2, 2.3, 0.1], [0.0, 0.3, 2.1]];
    let cell = Cell::new(
        lattice,
        vec![
            Atom::new([0.1, 0.2, 0.3], 0).unwrap(),
            Atom::new([0.55, 0.15, 0.7], 1).unwrap(),
        ],
    )
    .unwrap();
    (cell, vec![1.0, -1.0])
}

fn low_symmetry_cell() -> (Cell, Vec<f64>) {
    // Unequal charges with a nonzero total charge (3 + 5 + 1 = 9).
    let lattice = [[2.0, 0.1, 0.0], [0.2, 2.3, 0.1], [0.0, 0.3, 2.1]];
    let cell = Cell::new(
        lattice,
        vec![
            Atom::new([0.1, 0.2, 0.3], 0).unwrap(),
            Atom::new([0.55, 0.15, 0.7], 1).unwrap(),
            Atom::new([0.35, 0.65, 0.45], 2).unwrap(),
        ],
    )
    .unwrap();
    (cell, vec![3.0, 5.0, 1.0])
}

fn assert_forces_match_finite_differences(
    cell: &Cell,
    charges: &[f64],
    options: &EwaldOptions,
    result: &EwaldResult,
) {
    let step = 1.0e-5;
    for atom in 0..cell.atoms().len() {
        for (axis, &force) in result.forces[atom].iter().enumerate() {
            let displacement = cell.cartesian_to_fractional([
                if axis == 0 { step } else { 0.0 },
                if axis == 1 { step } else { 0.0 },
                if axis == 2 { step } else { 0.0 },
            ]);
            let mut plus_atoms = cell.atoms().to_vec();
            let mut minus_atoms = cell.atoms().to_vec();
            for (component, delta) in displacement.iter().enumerate() {
                plus_atoms[atom].position[component] += *delta;
                minus_atoms[atom].position[component] -= *delta;
            }
            let plus = Cell::new(*cell.lattice(), plus_atoms).unwrap();
            let minus = Cell::new(*cell.lattice(), minus_atoms).unwrap();
            let energy_plus = ewald(&plus, charges, options).unwrap().energy;
            let energy_minus = ewald(&minus, charges, options).unwrap().energy;
            let finite_difference = -(energy_plus - energy_minus) / (2.0 * step);
            assert_close(force, finite_difference, 1.0e-8);
        }
    }
}

fn deformed_lattice(lattice: &Matrix3, strain: &Matrix3) -> Matrix3 {
    let mut out = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let mut value = lattice[i][j];
            for k in 0..3 {
                value += lattice[i][k] * strain[j][k];
            }
            out[i][j] = value;
        }
    }
    out
}

fn assert_stress_match_finite_differences(
    cell: &Cell,
    charges: &[f64],
    options: &EwaldOptions,
    result: &EwaldResult,
) {
    let step = 1.0e-5;
    for mu in 0..3 {
        for nu in 0..3 {
            let mut strain = [[0.0; 3]; 3];
            if mu == nu {
                strain[mu][mu] = 1.0;
            } else {
                strain[mu][nu] = 0.5;
                strain[nu][mu] = 0.5;
            }
            let mut plus_strain = [[0.0; 3]; 3];
            let mut minus_strain = [[0.0; 3]; 3];
            for i in 0..3 {
                for j in 0..3 {
                    plus_strain[i][j] = step * strain[i][j];
                    minus_strain[i][j] = -step * strain[i][j];
                }
            }
            let plus_lattice = deformed_lattice(cell.lattice(), &plus_strain);
            let minus_lattice = deformed_lattice(cell.lattice(), &minus_strain);
            let plus = Cell::new(plus_lattice, cell.atoms().to_vec()).unwrap();
            let minus = Cell::new(minus_lattice, cell.atoms().to_vec()).unwrap();
            let energy_plus = ewald(&plus, charges, options).unwrap().energy;
            let energy_minus = ewald(&minus, charges, options).unwrap().energy;
            let finite_difference = (energy_plus - energy_minus) / (2.0 * step * cell.volume());
            assert_close(result.stress[mu][nu], finite_difference, 1.0e-8);
        }
    }
}

#[test]
fn one_ion_with_background_matches_published_values() {
    // Simple-cubic one-component plasma with a uniform neutralizing background.
    // Published Madelung constant: alpha = 2.83729747948062.
    // For a cubic cell of side L = 1: E = -alpha / 2 and the isotropic stress
    // (positive tension) is alpha / 6.
    let alpha = 2.83729747948062;
    let cell = cubic_cell(1.0, vec![Atom::new([0.0, 0.0, 0.0], 0).unwrap()]);
    let options = EwaldOptions::converged(1.0).unwrap();
    let result = ewald(&cell, &[1.0], &options).unwrap();

    assert_close(result.energy, -alpha / 2.0, 1.0e-10);
    for axis in 0..3 {
        assert_close(result.forces[0][axis], 0.0, 1.0e-10);
        for (other, &value) in result.stress[axis].iter().enumerate() {
            let expected = if axis == other { alpha / 6.0 } else { 0.0 };
            assert_close(value, expected, 1.0e-10);
        }
    }
}

#[test]
fn madelung_constants_of_nacl_cscl_and_zns() {
    // Published Madelung constants (energy per ion pair -alpha / r0).
    let cases = [
        ("NaCl", nacl_cell(), 4.0, 1.7475645946331822),
        ("CsCl", cscl_cell(), 1.0, 1.76267477307099),
        ("ZnS", zns_cell(), 4.0, 1.638055053388788),
    ];
    let options = EwaldOptions::converged(1.0).unwrap();
    for (name, (cell, charges), pairs, expected) in cases {
        let result = ewald(&cell, &charges, &options).unwrap();
        let alpha = -result.energy / pairs;
        assert!(
            (alpha - expected).abs() <= 1.0e-10,
            "{name}: expected Madelung constant {expected}, got {alpha}"
        );
    }
}

#[test]
fn energy_and_stress_are_independent_of_splitting_parameter() {
    let (cell, charges) = nacl_cell();
    let mut reference: Option<(f64, Matrix3)> = None;
    for lambda in [0.5, 1.0, 2.0] {
        let options = EwaldOptions::converged(lambda).unwrap();
        let result = ewald(&cell, &charges, &options).unwrap();
        if let Some((energy, stress)) = reference {
            assert_close(result.energy, energy, 1.0e-10);
            for (mu, result_row) in result.stress.iter().enumerate() {
                for (nu, &value) in result_row.iter().enumerate() {
                    assert_close(value, stress[mu][nu], 1.0e-10);
                }
            }
        } else {
            reference = Some((result.energy, result.stress));
        }
    }
}

#[test]
fn forces_match_finite_differences() {
    let (cell, charges) = skewed_cell();
    let options = EwaldOptions::converged(0.8).unwrap();
    let result = ewald(&cell, &charges, &options).unwrap();
    assert_forces_match_finite_differences(&cell, &charges, &options, &result);
}

#[test]
fn stress_matches_finite_differences() {
    let (cell, charges) = skewed_cell();
    let options = EwaldOptions::converged(0.8).unwrap();
    let result = ewald(&cell, &charges, &options).unwrap();
    assert_stress_match_finite_differences(&cell, &charges, &options, &result);
}

#[test]
fn low_symmetry_unequal_charges_with_background_are_consistent() {
    // Z = 3, 5, 1 has unequal charges and nonzero total charge (9); the cell
    // has no symmetry, so background, self and pair terms are all exercised.
    let (cell, charges) = low_symmetry_cell();
    let lambdas = [0.2, 0.5, 0.8, 1.2, 2.0];
    let options: Vec<_> = lambdas
        .iter()
        .map(|&lambda| EwaldOptions::converged(lambda).unwrap())
        .collect();
    let results: Vec<_> = options
        .iter()
        .map(|options| ewald(&cell, &charges, options).unwrap())
        .collect();

    let reference = &results[0];
    for result in &results[1..] {
        assert_close(result.energy, reference.energy, 1.0e-10);
        for atom in 0..cell.atoms().len() {
            for axis in 0..3 {
                assert_close(
                    result.forces[atom][axis],
                    reference.forces[atom][axis],
                    1.0e-10,
                );
            }
        }
        for mu in 0..3 {
            for nu in 0..3 {
                assert_close(result.stress[mu][nu], reference.stress[mu][nu], 1.0e-10);
            }
        }
    }

    // lambda = 0.8
    assert_forces_match_finite_differences(&cell, &charges, &options[2], &results[2]);
    assert_stress_match_finite_differences(&cell, &charges, &options[2], &results[2]);
}

#[test]
fn rejects_invalid_inputs() {
    let cell = cubic_cell(1.0, vec![Atom::new([0.0, 0.0, 0.0], 0).unwrap()]);
    let options = EwaldOptions::converged(1.0).unwrap();
    assert_eq!(
        ewald(&cell, &[1.0, -1.0], &options),
        Err(EwaldError::ChargeCountMismatch {
            charges: 2,
            atoms: 1
        })
    );
    assert_eq!(
        ewald(&cell, &[f64::INFINITY], &options),
        Err(EwaldError::NonFiniteCharge { index: 0 })
    );
    assert_eq!(
        EwaldOptions::converged(0.0),
        Err(EwaldError::NonPositiveLambda { lambda: 0.0 })
    );
    assert_eq!(
        EwaldOptions::converged(f64::NAN),
        Err(EwaldError::NonFiniteLambda)
    );

    let coincident = cubic_cell(
        1.0,
        vec![
            Atom::new([0.0, 0.0, 0.0], 0).unwrap(),
            Atom::new([0.0, 0.0, 0.0], 0).unwrap(),
        ],
    );
    assert_eq!(
        ewald(&coincident, &[1.0, -1.0], &options),
        Err(EwaldError::CoincidentAtoms {
            atom: 0,
            neighbor: 1,
            shift: [0, 0, 0]
        })
    );
}
