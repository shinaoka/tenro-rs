//! Readers for the stored SIRIUS records (`reference/README.md`).

use std::path::PathBuf;

use tenro_atomdata::dataset;
use tenro_atomdata::reference::ReferenceFile;
use tenro_atomdata::species::Species;
use tenro_atomdata::upf;
use tenro_atomdata::{HarmonicKind, component_at};
use tenro_crystal::{Atom, Cell};

pub fn reference_dir() -> Option<(PathBuf, bool)> {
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

pub fn stored_reference(case: &str) -> Option<ReferenceFile> {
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

pub fn stored_species(filename: &str) -> Option<Species> {
    let Some(path) = dataset::test_file(filename).expect("dataset lookup") else {
        let required = reference_dir().is_some_and(|(_, required)| required);
        assert!(
            !required,
            "TENRO_REFERENCE_DIR is set, but dataset {filename} is missing"
        );
        eprintln!("skipping: dataset {filename} is missing");
        return None;
    };
    Some(upf::from_file(&path).expect("dataset reads"))
}

pub fn read_common_cell(record: &tenro_atomdata::reference::Record) -> Cell {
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

pub fn our_mu_for_sirius(l: usize, m: i64) -> (usize, f64) {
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
