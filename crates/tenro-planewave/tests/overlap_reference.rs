//! `q`, `Q(G)`, `D` with augmentation, `H` and `S` of the ultrasoft and PAW gate
//! cells against the stored SIRIUS records (step 2b.2).
//!
//! The records live outside the repository (`reference/README.md`); without
//! them, or without the datasets, the tests print a message and pass. With
//! `TENRO_REFERENCE_DIR` set, a missing record or dataset is a failure.

mod common;

use std::collections::BTreeMap;
use std::sync::{Arc, LazyLock};

use common::reference::{our_mu_for_sirius, read_common_cell, stored_reference, stored_species};
use tenferro_cpu::CpuEngine;
use tenferro_tensor::{Complex64, TypedTensor};
use tenro_atomdata::bessel::DEFAULT_Q_SPACING;
use tenro_atomdata::reference::{Record, ReferenceFile};
use tenro_atomdata::{Augmentation, AugmentationTransform, GauntTable, Species};
use tenro_crystal::Cell;
use tenro_planewave::{
    AugmentationIntegrals, BandMap, BlockOperator, DenseFft, DenseLayout, FftBox, GField, GMap,
    GSphere, KsId, PlaneWaveOperator, ProcessGrid, ProjectorTable, RealField, Sphere, SphereBoxMap,
    WaveBlock, block_norms_sq, block_overlap, ionic_d_blocks,
};

/// Relative tolerance of projectors, `Q(G)`, `q` and `D` (`docs/testing.md`).
const COMPONENT: f64 = 1.0e-6;
/// Tolerance of eigenvalues in hartree (`docs/testing.md`).
const EIGENVALUE: f64 = 1.0e-6;
/// Limit of `||H psi - e S psi||` of a stored orbital in hartree.
///
/// This is a regression threshold for the stored records, not a derived bound.
/// The largest residuals measured on the full sphere / at real Gamma are
/// 7.31e-7 / 6.90e-7 Ha (ultrasoft) and 8.61e-7 / 8.58e-7 Ha (PAW).
///
/// The size is plausible for the convergence of the records. Their last Davidson
/// run stops when no eigenvalue changes by more than
/// `step_iter_solver_tolerance = 1e-12` Ha. With the kinetic cutoff
/// `gk_cutoff^2 / 2 = 12.5` Ha as the energy scale of `H - e S`, this
/// corresponds to residuals of the order of `sqrt(1e-12 * 12.5) = 3.5e-6` Ha.
/// That is a scale estimate only: `H - e S` is indefinite for the higher bands,
/// and the cutoff is not an upper bound of it. The test checks that the two
/// numbers of the record still give this scale.
const RESIDUAL: f64 = 3.6e-6;

const ID: KsId = KsId { k: 0, spin: 0 };

struct Case {
    name: &'static str,
    file: ReferenceFile,
    cell: Cell,
    species: Species,
    /// Our projector component and sign of each SIRIUS basis function.
    order: Vec<(usize, f64)>,
    /// `q`, the ionic plus augmentation part of `D`, and the latter alone.
    q: Vec<Vec<Complex64>>,
    d: Vec<Vec<Complex64>>,
    d_augmentation: Vec<Vec<Complex64>>,
}

/// The available cases; their radial tables are built once for all tests.
static CASES: LazyLock<Vec<Case>> = LazyLock::new(cases);

fn cases() -> Vec<Case> {
    let mut out = Vec::new();
    for (name, dataset) in [
        ("us", "Si.pz-n-rrkjus_psl.0.1.UPF"),
        ("paw", "Si.pz-n-kjpaw_psl.0.1.UPF"),
    ] {
        // The dataset is needed, and in CI required, only where a record exists.
        let Some(file) = stored_reference(name) else {
            continue;
        };
        let Some(species) = stored_species(dataset) else {
            continue;
        };
        let record = file.record("d-operator").unwrap();
        let cell = read_common_cell(record);
        let n = record.expect_i64_shape("atom_type_nbf", &[1]).unwrap()[0] as usize;
        let l = record
            .expect_i64_shape("atom_type.0_indexb_l", &[n])
            .unwrap();
        let m = record
            .expect_i64_shape("atom_type.0_indexb_m", &[n])
            .unwrap();
        let channel = record
            .expect_i64_shape("atom_type.0_indexb_idxrf", &[n])
            .unwrap();
        let mut offsets = vec![0usize];
        for item in &species.projectors {
            offsets.push(offsets.last().unwrap() + 2 * item.l + 1);
        }
        let order = (0..n)
            .map(|xi| {
                let (mu, sign) = our_mu_for_sirius(l[xi] as usize, m[xi]);
                (offsets[channel[xi] as usize] + mu, sign)
            })
            .collect();
        let mut case = Case {
            name,
            file,
            cell,
            species,
            order,
            q: Vec::new(),
            d: Vec::new(),
            d_augmentation: Vec::new(),
        };
        case.fill_blocks();
        out.push(case);
    }
    if out.is_empty() {
        eprintln!("skipping: no stored ultrasoft or PAW references or datasets available");
    }
    out
}

impl Case {
    fn record(&self, kind: &str) -> &Record {
        self.file.record(kind).unwrap()
    }

    /// SIRIUS matrix `[atom][i, j]` of a d-operator array in our basis order.
    fn matrix(&self, name: &str) -> Vec<Vec<f64>> {
        let n = self.order.len();
        let atoms = self.cell.atoms().len();
        let data = self
            .record("d-operator")
            .expect_f64_shape(name, &[atoms * n * n, 1])
            .unwrap();
        data.chunks(n * n)
            .map(|block| self.reorder(block))
            .collect()
    }

    fn reorder(&self, block: &[f64]) -> Vec<f64> {
        let n = self.order.len();
        let mut out = vec![0.0; n * n];
        for (a, &(i, si)) in self.order.iter().enumerate() {
            for (b, &(j, sj)) in self.order.iter().enumerate() {
                out[i + n * j] = si * sj * block[a * n + b];
            }
        }
        out
    }

    /// `V_eff` of the `potential` record on the dense box.
    fn v_eff(&self) -> (FftBox, RealField) {
        let record = self.record("potential");
        let dims = record.expect_i64_shape("fft_grid", &[3]).unwrap();
        let dims = [dims[0] as usize, dims[1] as usize, dims[2] as usize];
        let data = record.expect_f64_shape("v_eff_charge", &dims).unwrap();
        let box_ = FftBox::new(dims).unwrap();
        let mut field = RealField::zeros(box_, 1).unwrap();
        for (x, plane) in data.chunks(dims[1] * dims[2]).enumerate() {
            for (y, line) in plane.chunks(dims[2]).enumerate() {
                for (z, &value) in line.iter().enumerate() {
                    field.data_mut()[x + dims[0] * (y + dims[1] * z)] = value;
                }
            }
        }
        (box_, field)
    }

    /// Atom blocks from the dataset and the stored `V_eff`.
    fn fill_blocks(&mut self) {
        let species = std::slice::from_ref(&self.species);
        let cutoff = self.record("d-operator").scalar("pw_cutoff").unwrap();
        let sphere = Arc::new(Sphere::density(0.5 * cutoff * cutoff, &self.cell).unwrap());
        let mut augmentation =
            AugmentationIntegrals::new(&self.cell, species, cutoff + 1.0e-9).unwrap();
        let (box_, v_eff) = self.v_eff();
        let mut engine = CpuEngine::serial();
        let mut v_g = TypedTensor::from_vec_col_major(
            [sphere.len(), 1],
            vec![Complex64::new(0.0, 0.0); sphere.len()],
        )
        .unwrap();
        DenseFft::new(DenseLayout::serial(), Arc::clone(&sphere), box_)
            .unwrap()
            .from_box(&mut engine, v_eff.data(), &mut v_g)
            .unwrap();
        let v_g = GField::new(sphere, v_g).unwrap();
        let mut total = ionic_d_blocks(&self.cell, species, 1).unwrap();
        let mut alone: Vec<Vec<Complex64>> = total
            .iter()
            .map(|block| vec![Complex64::new(0.0, 0.0); block.len()])
            .collect();
        for blocks in [&mut total, &mut alone] {
            augmentation
                .add_potential_integrals(&mut engine, &v_g, 1, blocks)
                .unwrap();
        }
        self.q = augmentation.overlap_blocks(1).unwrap();
        self.d = total;
        self.d_augmentation = alone;
    }
}

/// Largest of `values`; every one must be finite.
///
/// `f64::max` drops a NaN, and an infinite scale would accept any difference.
fn largest(values: impl IntoIterator<Item = f64>, what: &str) -> f64 {
    let mut worst = 0.0f64;
    for (index, value) in values.into_iter().enumerate() {
        assert!(value.is_finite(), "{what}, element {index}: {value:e}");
        worst = worst.max(value);
    }
    worst
}

/// Largest difference relative to the largest reference element.
fn check(actual: impl Iterator<Item = Complex64>, expected: &[Complex64], what: &str) {
    let actual: Vec<Complex64> = actual.collect();
    assert_eq!(actual.len(), expected.len(), "{what}");
    let scale = largest(
        expected.iter().map(|value| value.norm()),
        &format!("{what}, reference"),
    );
    let worst = largest(
        actual
            .iter()
            .zip(expected)
            .map(|(value, reference)| (value - reference).norm()),
        &format!("{what}, difference"),
    );
    eprintln!("{what}: largest difference {worst:e} of {scale:e}");
    assert!(
        scale > 0.0 && worst <= COMPONENT * scale,
        "{what}: {worst:e} of {scale:e}"
    );
}

/// Largest residual norm; every one must be finite and within [`RESIDUAL`].
fn check_residuals(norms_sq: &[f64], what: &str) -> f64 {
    let mut worst = 0.0f64;
    for (band, norm) in norms_sq.iter().map(|value| value.sqrt()).enumerate() {
        // A NaN fails this comparison, but would be lost in `f64::max`.
        assert!(norm <= RESIDUAL, "{what}, band {band}: residual {norm:e}");
        worst = worst.max(norm);
    }
    worst
}

fn complex(values: &[f64]) -> Vec<Complex64> {
    values
        .iter()
        .map(|&value| Complex64::new(value, 0.0))
        .collect()
}

#[test]
fn overlap_charges_and_q_of_g_match_sirius() {
    for case in CASES.iter() {
        let n = case.order.len();
        let stored = case
            .record("augmentation-q")
            .expect_f64_shape("aug_type_0_q_mtrx", &[n, n])
            .unwrap();
        for block in &case.q {
            check(
                block.iter().copied(),
                &complex(&case.reorder(stored)),
                &format!("{}: q", case.name),
            );
        }

        // Q(G) with 1/omega, packed pairs in the SIRIUS basis order.
        let record = case.record("augmentation-q");
        let n_g = record.integer("num_gvec").unwrap() as usize;
        let pairs = n * (n + 1) / 2;
        let pair_i = record
            .expect_i64_shape("aug_type_0_pair_i", &[pairs])
            .unwrap();
        let pair_j = record
            .expect_i64_shape("aug_type_0_pair_j", &[pairs])
            .unwrap();
        let cartesian = record
            .expect_f64_shape("gvec_cartesian", &[n_g, 3])
            .unwrap();
        let stored = record
            .expect_c128_shape("aug_type_0_q_pw", &[pairs, n_g])
            .unwrap();
        let Some(Augmentation::Pairwise { q_ijl, .. }) = &case.species.augmentation else {
            panic!("pairwise augmentation expected");
        };
        let l: Vec<usize> = case.species.projectors.iter().map(|item| item.l).collect();
        let transform = AugmentationTransform::from_pair_functions(
            &case.species.grid,
            &l,
            q_ijl,
            record.scalar("pw_cutoff").unwrap() + 1.0e-9,
            DEFAULT_Q_SPACING,
        )
        .unwrap();
        let l_max = l.iter().copied().max().unwrap();
        let gaunt = GauntTable::new(l_max, l_max).unwrap();
        let components: Vec<(usize, usize)> = l
            .iter()
            .enumerate()
            .flat_map(|(channel, &l)| (0..2 * l + 1).map(move |mu| (channel, mu)))
            .collect();
        let omega = case.cell.volume();
        let mut ours = Vec::new();
        let mut expected = Vec::new();
        for pair in 0..pairs {
            let (i, si) = case.order[pair_i[pair] as usize];
            let (j, sj) = case.order[pair_j[pair] as usize];
            // Every 7th G vector keeps this in the seconds range unoptimized.
            for g in (0..n_g).step_by(7) {
                let vector = std::array::from_fn(|axis| cartesian[3 * g + axis]);
                let (ci, mi) = components[i];
                let (cj, mj) = components[j];
                let value = transform.q_value(&gaunt, ci, mi, cj, mj, vector).unwrap();
                ours.push(Complex64::new(value.re, value.im) * (si * sj / omega));
                let reference = stored[pair * n_g + g];
                expected.push(Complex64::new(reference.re, reference.im));
            }
        }
        check(ours.into_iter(), &expected, &format!("{}: Q(G)", case.name));
    }
}

#[test]
fn d_with_augmentation_matches_sirius() {
    for case in CASES.iter() {
        let (total, alone) = (&case.d, &case.d_augmentation);
        let augmentation = case.matrix("d_augmentation");
        let onsite = case.matrix("d_onsite");
        let complete = case.matrix("d_complete");
        for atom in 0..total.len() {
            check(
                alone[atom].iter().copied(),
                &complex(&augmentation[atom]),
                &format!("{}: augmentation part of D, atom {atom}", case.name),
            );
            // The PAW on-site part is taken from the record (steps 2b.12-2b.14).
            let sum = total[atom].iter().zip(&onsite[atom]).map(|(d, o)| d + o);
            check(
                sum,
                &complex(&complete[atom]),
                &format!("{}: complete D, atom {atom}", case.name),
            );
        }
    }
}

#[test]
fn stored_wavefunctions_are_s_orthonormal_eigenvectors() {
    for case in CASES.iter() {
        let record = case.record("energy-terms");
        let n_bands = record.integer("num_bands").unwrap() as usize;
        let energies = record
            .expect_f64_shape("band_energies", &[1, 1, n_bands])
            .unwrap();
        let gk = record.scalar("gk_cutoff").unwrap();
        let step = case
            .record("scf-step")
            .scalar("step_iter_solver_tolerance")
            .unwrap();
        assert!(
            (step * 0.5 * gk * gk).sqrt() <= RESIDUAL,
            "{}: the record is converged to {step:e} Ha only",
            case.name
        );
        let sphere =
            Arc::new(Sphere::new([0.0; 3], 0.5 * gk * gk, GSphere::Full, &case.cell).unwrap());
        let n_g = sphere.len();
        let miller = record
            .expect_i64_shape("wf_0_gkvec_miller", &[n_g, 3])
            .unwrap();
        let stored = record
            .expect_c128_shape("wf_0_coeffs", &[n_g, 1, n_bands])
            .unwrap();
        let rows: BTreeMap<[i32; 3], usize> = miller
            .chunks(3)
            .enumerate()
            .map(|(row, g)| ([g[0] as i32, g[1] as i32, g[2] as i32], row))
            .collect();
        let coefficient = |g: [i32; 3], band: usize| {
            let value = stored[rows[&g] * n_bands + band];
            Complex64::new(value.re, value.im)
        };

        // H of the record: V_eff on the wavefunction box and the complete D.
        let (_, v_eff) = case.v_eff();
        let mut d = case.d.clone();
        for (block, onsite) in d.iter_mut().zip(case.matrix("d_onsite")) {
            for (value, onsite) in block.iter_mut().zip(onsite) {
                *value += onsite;
            }
        }
        let dims = record.expect_i64_shape("fft_coarse_grid", &[3]).unwrap();
        let coarse = FftBox::new([dims[0] as usize, dims[1] as usize, dims[2] as usize]).unwrap();
        assert_eq!(coarse, v_eff.box_(), "the gate cells use one box");
        let [n0, n1, n2] = coarse.dims();
        let grid = ProcessGrid::serial();

        let run = |mode: GSphere,
                   n_bands: usize,
                   f: &dyn Fn([i32; 3], usize) -> Complex64,
                   energy: &dyn Fn(usize) -> f64| {
            let sphere = Arc::new(Sphere::new([0.0; 3], 0.5 * gk * gk, mode, &case.cell).unwrap());
            let entries = [(ID, Arc::clone(&sphere))];
            let g_map = Arc::new(GMap::partition(&entries, &grid).unwrap());
            let table = ProjectorTable::new(
                &case.cell,
                std::slice::from_ref(&case.species),
                Arc::clone(&grid),
                Arc::clone(&g_map),
                &entries,
                2,
                gk + 1.0e-9,
            )
            .unwrap();
            let map = Arc::new(SphereBoxMap::coarse(Arc::clone(&sphere), coarse).unwrap());
            let potential =
                TypedTensor::from_vec_col_major([n0, n1, n2], v_eff.data_slice().to_vec()).unwrap();
            let mut operator = PlaneWaveOperator::new(
                CpuEngine::serial(),
                coarse,
                &case.cell,
                1,
                potential,
                table,
                vec![(ID, map)],
                d.clone(),
                1,
            )
            .unwrap();
            operator.set_overlap(Some(&case.q)).unwrap();
            let bands =
                BandMap::block_cyclic(&[n_bands], &grid, 2, mode == GSphere::RealGamma).unwrap();
            let zeros = || {
                WaveBlock::<f64>::zeros(
                    vec![ID],
                    mode,
                    1,
                    Arc::clone(&grid),
                    Arc::clone(&g_map),
                    bands.clone(),
                )
                .unwrap()
            };
            let (mut psi, mut h, mut s) = (zeros(), zeros(), zeros());
            let n_g = sphere.len();
            for band in 0..n_bands {
                for (row, &g) in sphere.g_vecs().iter().enumerate() {
                    psi.data_mut()[row + n_g * band] = f(g, band);
                }
            }
            operator.apply(&psi, &mut h, Some(&mut s)).unwrap();
            let mut engine = CpuEngine::serial();
            let h_matrix = block_overlap(&mut engine, &sphere, &psi, &h, 0).unwrap();
            let s_matrix = block_overlap(&mut engine, &sphere, &psi, &s, 0).unwrap();
            for (index, (value, overlap)) in h.data_mut().iter_mut().zip(s.data_slice()).enumerate()
            {
                *value -= overlap * energy(index / n_g);
            }
            let residuals = block_norms_sq(&sphere, &h, 0).unwrap();
            (h_matrix, s_matrix, residuals)
        };

        let (h, s, residuals) = run(GSphere::Full, n_bands, &coefficient, &|band| energies[band]);
        assert_eq!(s.len(), n_bands * n_bands, "{}", case.name);
        assert_eq!(h.len(), n_bands * n_bands, "{}", case.name);
        let delta = |index: usize| {
            if index % n_bands == index / n_bands {
                1.0
            } else {
                0.0
            }
        };
        let worst_s = largest(
            s.iter()
                .enumerate()
                .map(|(index, value)| (value - delta(index)).norm()),
            &format!("{}: <psi|S|psi> - 1", case.name),
        );
        let worst_h = largest(
            h.iter()
                .enumerate()
                .map(|(index, value)| (value - delta(index) * energies[index / n_bands]).norm()),
            &format!("{}: <psi|H|psi> - e", case.name),
        );
        assert_eq!(residuals.len(), n_bands, "{}", case.name);
        let worst_residual = check_residuals(&residuals, case.name);
        eprintln!(
            "{}: <psi|S|psi> - 1 {worst_s:e}, <psi|H|psi> - e {worst_h:e} Ha, residual norm {worst_residual:e}",
            case.name
        );
        assert!(worst_s <= COMPONENT, "{}: {worst_s:e}", case.name);
        assert!(worst_h <= EIGENVALUE, "{}: {worst_h:e}", case.name);

        // At Gamma the real and the imaginary part (in real space) of an
        // orbital are both eigenvectors. Apply H and S to them in both modes.
        let part = |g: [i32; 3], band: usize| {
            let (plus, minus) = (
                coefficient(g, band / 2),
                coefficient(g.map(|x| -x), band / 2),
            );
            if band.is_multiple_of(2) {
                (plus + minus.conj()) * 0.5
            } else {
                (plus - minus.conj()) * Complex64::new(0.0, -0.5)
            }
        };
        let energy = |band: usize| energies[band / 2];
        let full = run(GSphere::Full, 2 * n_bands, &part, &energy);
        let gamma = run(GSphere::RealGamma, 2 * n_bands, &part, &energy);
        assert_eq!(full.0.len(), gamma.0.len(), "{}", case.name);
        assert_eq!(full.1.len(), gamma.1.len(), "{}", case.name);
        assert_eq!(full.2.len(), gamma.2.len(), "{}", case.name);
        let matrices = full
            .0
            .iter()
            .zip(&gamma.0)
            .chain(full.1.iter().zip(&gamma.1))
            .map(|(a, b)| (a - b).norm());
        let norms = full
            .2
            .iter()
            .zip(&gamma.2)
            .map(|(a, b)| (a.sqrt() - b.sqrt()).abs());
        let worst = largest(
            matrices.chain(norms),
            &format!("{}: real Gamma against full sphere", case.name),
        );
        assert_eq!(gamma.2.len(), 2 * n_bands, "{}", case.name);
        check_residuals(&full.2, &format!("{}: real parts, full sphere", case.name));
        let worst_real = check_residuals(&gamma.2, &format!("{}: real Gamma", case.name));
        eprintln!(
            "{}: real Gamma against full sphere {worst:e}, residual norm {worst_real:e}",
            case.name
        );
        assert!(worst <= 1.0e-10, "{}: {worst:e}", case.name);
        assert!(worst_real <= worst_residual + 1.0e-10);
    }
}
