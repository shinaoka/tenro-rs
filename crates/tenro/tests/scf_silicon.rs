//! Serial silicon SCF driver of step 2a.8 (T3.1 part 2a slice).
//!
//! The driver is an integration test of the `tenro` crate: the loop is not
//! public API. It uses the T0.5 layout blocks with explicit G and band
//! ownership on the serial 1 x 1 process grid, the T2.3 Hamiltonian operator,
//! the T2.4 block Davidson solver, the T2.5 smooth density, the T2.6 Hartree
//! and LDA potential, the T2.2 atomic start density and `V_loc`, the T1.4
//! fixed occupations and the T1.3 Ewald energy. Reductions are single-rank and
//! ordered; the FFT variant (a) runs on one thread team.
#![allow(unsafe_code)] // A counting global allocator must be declared `unsafe impl`.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell as ThreadCell;
use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;

use tenferro_cpu::CpuEngine;
use tenferro_tensor::{Complex64, TypedTensor};
use tenro_atomdata::Species;
use tenro_atomdata::bessel::extended_q_max;
use tenro_atomdata::dataset;
use tenro_atomdata::reference::ReferenceFile;
use tenro_atomdata::upf;
use tenro_crystal::{Atom, Cell, EwaldOptions, FullMesh, UniformMesh, ewald};
use tenro_planewave::atoms::{ProjectorChunkSource, ProjectorTable};
use tenro_planewave::eigen::{
    DavidsonOptions, DavidsonSolver, DenseMetric, GSphere as EigenGSphere, KsId as EigenKsId,
    WaveBlock as EigenWaveBlock,
};
use tenro_planewave::{
    BandMap, DenseFft, DenseLayout, Density, FftBox, GField, GMap, GSphere, KsId, LayoutOperator,
    PlaneWaveOperator, Potential, PotentialFields, ProcessGrid, RealField, Sphere, SphereBoxMap,
    WaveBlock, XcFunctional, real_to_g, start_density, vloc_sum,
};
use tenro_scf_tools::{KsBands, OccupationsInput, Smearing, occupations};

const BOHR_TO_ANGSTROM: f64 = 0.529177210903;
const GK_CUTOFF_BOHR: f64 = 5.0;
const PW_CUTOFF_BOHR: f64 = 10.0;
const FFT_DIM: usize = 27;
const N_BAND: usize = 4;
const N_ADDED: usize = 2;
const N_TOTAL: usize = N_BAND + N_ADDED;
const SOLVER_SUBSPACE: usize = 32;
/// QE 7.6 (conda-forge build mpi_openmpi_hdb26816_104), black-box run at the
/// same cutoffs (ecutwfc 25 Ry, ecutrho 100 Ry), 27^3 FFT grid, 1x1x1 Gamma
/// mesh and Si.pw-mt_fhi.UPF: `! total energy = -14.61337023 Ry`.
/// Kept for diagnostic printout; the QE comparison basis uses `Si.pz-vbc.UPF`
/// (`docs/testing.md`).
const QE_TOTAL_ENERGY_RY: f64 = -14.61337023;

/// Tolerance (mRy/atom) for the silicon SCF total energy and energy terms
/// against the stored reference, approved by the owner on 2027-01-02 (see
/// `docs/testing.md`). `0.002 mRy/atom` equals `1.0e-6 Ha/atom` (`2.0e-6 Ha`
/// for the two-atom diamond Si cell).
const SILICON_SCF_ENERGY_TOL_MRY_PER_ATOM: f64 = 0.002;
const HA_PER_MRY: f64 = 0.5e-3;
const EXPECTED_SIRIUS_CASE: &str = "stage2-gate-nc-lda";
const EXPECTED_SIRIUS_VERSION: &str = "035af6f177f761aa2eb9fdb94b30921f9c0a6b2e";
const EXPECTED_SIRIUS_DATASET: &str =
    "si-nc-lda=6af85a098ae3dbc4b76c3995bda941d2b67950df43d4a4c3dc7db41bae27e35c";

struct CountingAllocator;

// Per-thread counters: the test harness prints a "running for over 60 seconds"
// warning from its watchdog thread, and a process-wide counter can pick up
// that thread's allocations when the slow SCF run crosses the 60 s mark.
thread_local! {
    static ARMED: ThreadCell<bool> = const { ThreadCell::new(false) };
    static ALLOCATIONS: ThreadCell<usize> = const { ThreadCell::new(0) };
}

fn note_allocation() {
    // `try_with` keeps the hook from panicking during thread teardown.
    let _ = ARMED.try_with(|armed| {
        if armed.get() {
            let _ = ALLOCATIONS.try_with(|count| count.set(count.get() + 1));
        }
    });
}

// SAFETY: forwards every method to the system allocator unchanged; the counter
// only observes calls on the measuring thread while armed.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            note_allocation();
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let new_ptr = unsafe { System.realloc(ptr, layout, new_size) };
        if !new_ptr.is_null() {
            note_allocation();
        }
        new_ptr
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

fn measure(operation: impl FnOnce()) -> usize {
    ALLOCATIONS.with(|count| count.set(0));
    ARMED.with(|armed| armed.set(true));
    operation();
    ARMED.with(|armed| armed.set(false));
    ALLOCATIONS.with(|count| count.get())
}

fn lcg(seed: &mut u64) -> f64 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let bits = (*seed >> 11) as f64 / ((1u64 << 53) as f64);
    bits * 2.0 - 1.0
}

fn diamond_cell() -> Cell {
    let a = 5.43 / BOHR_TO_ANGSTROM;
    let half = 0.5 * a;
    Cell::new(
        [[0.0, half, half], [half, 0.0, half], [half, half, 0.0]],
        vec![
            Atom::new([0.0, 0.0, 0.0], 0).unwrap(),
            Atom::new([0.25, 0.25, 0.25], 0).unwrap(),
        ],
    )
    .unwrap()
}

fn d_block(species: &Species) -> Vec<Complex64> {
    let basis: usize = species.projectors.iter().map(|c| 2 * c.l + 1).sum();
    let mut offsets = Vec::with_capacity(species.projectors.len());
    let mut offset = 0usize;
    for channel in &species.projectors {
        offsets.push(offset);
        offset += 2 * channel.l + 1;
    }
    let mut block = vec![Complex64::new(0.0, 0.0); basis * basis];
    for i in 0..species.projectors.len() {
        for j in 0..species.projectors.len() {
            let value = species.d_ion.get(i, j);
            if value == 0.0 {
                continue;
            }
            assert_eq!(species.projectors[i].l, species.projectors[j].l);
            let dim = 2 * species.projectors[i].l + 1;
            for m in 0..dim {
                let row = offsets[i] + m;
                let col = offsets[j] + m;
                block[row + basis * col] = Complex64::new(value, 0.0);
            }
        }
    }
    block
}

fn kinetic_values(cell: &Cell, sphere: &Sphere) -> Vec<f64> {
    let reciprocal = *cell.reciprocal();
    let k = sphere.k_frac();
    sphere
        .g_vecs()
        .iter()
        .map(|&g| {
            let q = [
                k[0] + f64::from(g[0]),
                k[1] + f64::from(g[1]),
                k[2] + f64::from(g[2]),
            ];
            let q_cart = [
                q[0] * reciprocal[0][0] + q[1] * reciprocal[1][0] + q[2] * reciprocal[2][0],
                q[0] * reciprocal[0][1] + q[1] * reciprocal[1][1] + q[2] * reciprocal[2][1],
                q[0] * reciprocal[0][2] + q[1] * reciprocal[1][2] + q[2] * reciprocal[2][2],
            ];
            0.5 * (q_cart[0] * q_cart[0] + q_cart[1] * q_cart[1] + q_cart[2] * q_cart[2])
        })
        .collect()
}

fn hartree_factors(cell: &Cell, sphere: &Sphere) -> Vec<f64> {
    let reciprocal = *cell.reciprocal();
    sphere
        .g_vecs()
        .iter()
        .map(|&g| {
            if g == [0, 0, 0] {
                return 0.0;
            }
            let q = [f64::from(g[0]), f64::from(g[1]), f64::from(g[2])];
            let q_cart = [
                q[0] * reciprocal[0][0] + q[1] * reciprocal[1][0] + q[2] * reciprocal[2][0],
                q[0] * reciprocal[0][1] + q[1] * reciprocal[1][1] + q[2] * reciprocal[2][1],
                q[0] * reciprocal[0][2] + q[1] * reciprocal[1][2] + q[2] * reciprocal[2][2],
            ];
            let q2 = q_cart[0] * q_cart[0] + q_cart[1] * q_cart[1] + q_cart[2] * q_cart[2];
            4.0 * std::f64::consts::PI / q2
        })
        .collect()
}

fn kinetic_energy(
    layout_psi: &WaveBlock<f64>,
    weights: &[Vec<f64>],
    kinetic: &[f64],
    g_map: &GMap,
    slot_id: KsId,
) -> f64 {
    let g_max = layout_psi.data().shape()[0];
    let data = layout_psi.data_slice();
    let local_g = g_map.local_slot(slot_id).unwrap();
    let mut energy = 0.0;
    for (band, &weight) in weights[0].iter().enumerate() {
        if weight == 0.0 {
            continue;
        }
        for (row, &global_g) in local_g.iter().enumerate() {
            let c = data[row + g_max * band];
            energy += weight * kinetic[global_g] * c.norm_sqr();
        }
    }
    energy
}

fn nonlocal_energy(
    table: &ProjectorTable,
    d: &[Complex64],
    layout_psi: &WaveBlock<f64>,
    weights: &[Vec<f64>],
    p_buf: &mut [Complex64],
) -> f64 {
    let g_max = layout_psi.data().shape()[0];
    let psi = layout_psi.data_slice();
    let mut energy = 0.0;
    let mut source = table.chunks();
    while let Some(chunk) = source.next_chunk().unwrap() {
        let valid = chunk.valid_rows(0).unwrap();
        let chunk_slice = chunk.slot_slice(0).unwrap();
        let chunk_g_max = chunk.g_max();
        let mut col_offset = 0usize;
        for &n_basis in chunk.atom_basis() {
            for (band, &weight) in weights[0].iter().enumerate().take(N_TOTAL) {
                if weight == 0.0 {
                    continue;
                }
                p_buf[..n_basis].fill(Complex64::new(0.0, 0.0));
                for row in 0..valid {
                    let psi_val = psi[row + g_max * band];
                    for i in 0..n_basis {
                        let b = chunk_slice[row + chunk_g_max * (col_offset + i)];
                        p_buf[i] += b.conj() * psi_val;
                    }
                }
                for i in 0..n_basis {
                    for j in 0..n_basis {
                        let dij = d[i + n_basis * j];
                        energy += weight * (p_buf[i].conj() * dij * p_buf[j]).re;
                    }
                }
            }
            col_offset += n_basis;
        }
    }
    energy
}

#[derive(Clone, Copy, Debug, Default)]
struct EnergyReport {
    kinetic: f64,
    nonlocal: f64,
    local: f64,
    hartree: f64,
    xc: f64,
    ewald: f64,
    band_sum: f64,
    direct_total: f64,
    harris_total: f64,
}

struct CommittedSiliconReference {
    total: f64,
    kin: f64,
    kin_smooth_pw: f64,
    vloc: f64,
    e_hartree: f64,
    exc: f64,
    ewald: f64,
    eval_sum: f64,
}

impl CommittedSiliconReference {
    fn nonlocal(&self) -> f64 {
        self.kin - self.kin_smooth_pw
    }
}

fn load_committed_reference() -> CommittedSiliconReference {
    let path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../reference/gate-case-manifest.tsv");
    let content = fs::read_to_string(&path).unwrap_or_else(|error| {
        panic!(
            "committed reference manifest {} must be readable in CI and locally: {error}",
            path.display()
        )
    });
    let mut lines = content.lines();
    let header = lines
        .next()
        .expect("reference/gate-case-manifest.tsv must have a header line");
    let columns: Vec<&str> = header.split('\t').collect();
    assert_eq!(
        columns,
        [
            "case", "quantity", "program", "version", "value", "unit", "input", "datasets",
            "command", "machine", "source"
        ],
        "unexpected header in {}",
        path.display()
    );
    let mut values = HashMap::new();
    for line in lines {
        if line.is_empty() {
            continue;
        }
        let fields: Vec<&str> = line.split('\t').collect();
        assert_eq!(
            fields.len(),
            11,
            "malformed row in {}: {line}",
            path.display()
        );
        if fields[0] != EXPECTED_SIRIUS_CASE {
            continue;
        }
        assert_eq!(
            fields[2], "SIRIUS",
            "unexpected program for {EXPECTED_SIRIUS_CASE}"
        );
        assert_eq!(
            fields[3], EXPECTED_SIRIUS_VERSION,
            "unexpected SIRIUS version for {EXPECTED_SIRIUS_CASE}"
        );
        assert_eq!(
            fields[5], "Ha",
            "unexpected unit for {EXPECTED_SIRIUS_CASE}"
        );
        assert_eq!(
            fields[7], EXPECTED_SIRIUS_DATASET,
            "unexpected dataset provenance for {EXPECTED_SIRIUS_CASE}"
        );
        let value: f64 = fields[4].parse().unwrap_or_else(|error| {
            panic!("invalid float {:?} for {}: {error}", fields[4], fields[1])
        });
        let prior = values.insert(fields[1].to_owned(), value);
        assert!(
            prior.is_none(),
            "duplicate quantity {} for {EXPECTED_SIRIUS_CASE}",
            fields[1]
        );
    }
    let take = |name: &str| -> f64 {
        *values.get(name).unwrap_or_else(|| {
            panic!(
                "missing {EXPECTED_SIRIUS_CASE} quantity {name:?} in {}",
                path.display()
            )
        })
    };
    CommittedSiliconReference {
        total: take("total"),
        kin: take("kin"),
        kin_smooth_pw: take("kin_smooth_pw"),
        vloc: take("vloc"),
        e_hartree: take("e_hartree"),
        exc: take("exc"),
        ewald: take("ewald"),
        eval_sum: take("eval_sum"),
    }
}

fn stored_reference() -> Option<ReferenceFile> {
    let (base, required) = if let Some(dir) = std::env::var_os("TENRO_REFERENCE_DIR") {
        let base = PathBuf::from(dir);
        assert!(
            base.is_dir(),
            "TENRO_REFERENCE_DIR is set to {}, which is not a directory",
            base.display()
        );
        (base, true)
    } else {
        let base = PathBuf::from(std::env::var_os("HOME")?).join("work/tenro-ref/p68.3");
        if !base.is_dir() {
            return None;
        }
        (base, false)
    };
    let path = base
        .join("stage2-gate-nc-lda")
        .join("stage2-gate-nc-lda.ref");
    if !path.is_file() {
        assert!(
            !required,
            "TENRO_REFERENCE_DIR is set, but stored reference {} is missing",
            path.display()
        );
        eprintln!(
            "skipping stored SIRIUS comparison: {} is missing",
            path.display()
        );
        return None;
    }
    Some(ReferenceFile::read_file(&path).unwrap())
}

#[test]
fn scf_silicon() {
    let Some(path) = dataset::test_file("Si.pw-mt_fhi.UPF").expect("dataset lookup") else {
        eprintln!("skipping: Si.pw-mt_fhi.UPF is missing");
        return;
    };
    let species = vec![upf::from_file(&path).expect("Si UPF reads")];
    assert_eq!(species[0].z_valence, 4.0);
    let cell = diamond_cell();
    let electron_number = 8.0;

    let coarse = FftBox::new([FFT_DIM; 3]).unwrap();
    let dense = FftBox::new([FFT_DIM; 3]).unwrap();
    let wf_cutoff_ha = 0.5 * GK_CUTOFF_BOHR * GK_CUTOFF_BOHR;
    let dense_cutoff_ha = 0.5 * PW_CUTOFF_BOHR * PW_CUTOFF_BOHR;
    let wf_sphere =
        Arc::new(Sphere::new([0.0, 0.0, 0.0], wf_cutoff_ha, GSphere::Full, &cell).unwrap());
    let dense_sphere = Arc::new(Sphere::density(dense_cutoff_ha, &cell).unwrap());
    assert_eq!(wf_sphere.len(), 537);
    assert_eq!(dense_sphere.len(), 4573);

    let mesh = FullMesh::uniform(UniformMesh::new([1, 1, 1], [0.0, 0.0, 0.0]).unwrap());
    let kpoint = mesh.points()[0].clone();
    let slot_id = KsId { k: 0, spin: 0 };
    let eigen_slot = EigenKsId { k: 0, spin: 0 };
    let grid = ProcessGrid::serial();
    let entries = vec![(slot_id, Arc::clone(&wf_sphere))];
    let g_map = Arc::new(GMap::partition(&entries, &grid).unwrap());
    let sphere_map = Arc::new(SphereBoxMap::coarse(Arc::clone(&wf_sphere), coarse).unwrap());
    let maps = vec![(slot_id, Arc::clone(&sphere_map))];

    let reciprocal = *cell.reciprocal();
    let max_q = wf_sphere
        .g_vecs()
        .iter()
        .map(|&g| {
            let q = [
                kpoint.frac[0] + f64::from(g[0]),
                kpoint.frac[1] + f64::from(g[1]),
                kpoint.frac[2] + f64::from(g[2]),
            ];
            let q_cart = [
                q[0] * reciprocal[0][0] + q[1] * reciprocal[1][0] + q[2] * reciprocal[2][0],
                q[0] * reciprocal[0][1] + q[1] * reciprocal[1][1] + q[2] * reciprocal[2][1],
                q[0] * reciprocal[0][2] + q[1] * reciprocal[1][2] + q[2] * reciprocal[2][2],
            ];
            (q_cart[0] * q_cart[0] + q_cart[1] * q_cart[1] + q_cart[2] * q_cart[2]).sqrt()
        })
        .fold(0.0f64, f64::max);
    let q_max = extended_q_max(max_q);
    let table = ProjectorTable::new(
        &cell,
        &species,
        Arc::clone(&grid),
        Arc::clone(&g_map),
        &entries,
        2,
        q_max,
    )
    .unwrap();
    let d_ion = d_block(&species[0]);
    let basis: usize = species[0].projectors.iter().map(|c| 2 * c.l + 1).sum();
    let d_blocks = vec![d_ion.clone(); cell.atoms().len()];

    let band_map = BandMap::block_cyclic(&[N_TOTAL], &grid, 1, false).unwrap();
    let mut layout_psi = WaveBlock::<f64>::zeros(
        vec![slot_id],
        GSphere::Full,
        1,
        Arc::clone(&grid),
        Arc::clone(&g_map),
        band_map,
    )
    .unwrap();

    let mut engine = CpuEngine::serial();
    let dense_layout = DenseLayout::serial();
    let mut dense_fft =
        DenseFft::new(Arc::clone(&dense_layout), Arc::clone(&dense_sphere), dense).unwrap();
    let start_density_field = start_density(
        &mut engine,
        &mut dense_fft,
        &cell,
        &species,
        electron_number,
        true,
    )
    .unwrap();
    assert_eq!(start_density_field.electron_number(), electron_number);
    assert_eq!(start_density_field.warning(), None);
    let mut n_in = RealField::zeros(dense, 1).unwrap();
    n_in.data_mut()
        .copy_from_slice(start_density_field.real_field().data_slice());
    let start_integral = cell.volume() / dense.len() as f64 * n_in.data_slice().iter().sum::<f64>();
    assert!((start_integral - electron_number).abs() < 1.0e-9);

    let mut n_out = RealField::zeros(dense, 1).unwrap();
    let mut delta_field = RealField::zeros(dense, 1).unwrap();
    let mut delta_g = GField::zeros(Arc::clone(&dense_sphere), 1).unwrap();
    let mut fields = PotentialFields::new(dense, coarse).unwrap();
    let mut potential = Potential::new(
        &cell,
        Arc::clone(&dense_sphere),
        dense,
        coarse,
        Arc::clone(&dense_layout),
        Arc::clone(&grid),
        XcFunctional::LdaPw,
    )
    .unwrap();
    let vloc = vloc_sum(&cell, &species, &dense_sphere).unwrap();
    let charges = vec![species[0].z_valence; cell.atoms().len()];
    let ewald_energy = ewald(&cell, &charges, &EwaldOptions::converged(1.0).unwrap())
        .unwrap()
        .energy;

    let mut density = Density::new(
        &mut engine,
        cell.volume(),
        coarse,
        dense,
        Arc::clone(&dense_layout),
        Arc::clone(&grid),
        vec![slot_id],
        Arc::clone(&g_map),
        maps.clone(),
        2,
    )
    .unwrap();

    let initial_potential =
        TypedTensor::from_vec_col_major([FFT_DIM, FFT_DIM, FFT_DIM], vec![0.0f64; coarse.len()])
            .unwrap();
    let mut potential_tensor =
        TypedTensor::from_vec_col_major([FFT_DIM, FFT_DIM, FFT_DIM], vec![0.0f64; coarse.len()])
            .unwrap();
    let operator = PlaneWaveOperator::new(
        engine,
        coarse,
        &cell,
        1,
        initial_potential,
        table.clone(),
        maps.clone(),
        d_blocks.clone(),
        2,
    )
    .unwrap();
    let engine_handle = operator.engine();
    let solver_band_capacity = SOLVER_SUBSPACE.min(wf_sphere.len());
    let mut layout_operator = LayoutOperator::new(
        operator,
        &EigenWaveBlock::<f64>::new(
            vec![eigen_slot],
            vec![wf_sphere.len()],
            1,
            solver_band_capacity,
            EigenGSphere::Full,
        ),
        Arc::clone(&grid),
        Arc::clone(&g_map),
        GSphere::Full,
    )
    .unwrap();

    let mut start = EigenWaveBlock::<f64>::new(
        vec![eigen_slot],
        vec![wf_sphere.len()],
        1,
        N_TOTAL,
        EigenGSphere::Full,
    );
    start.n_band[0] = N_TOTAL;
    {
        let mut rng = 0x5eed_1234u64;
        for band in 0..N_TOTAL {
            let col = start.column_mut(0, band);
            for value in col.iter_mut().take(wf_sphere.len()) {
                *value = Complex64::new(lcg(&mut rng), lcg(&mut rng));
            }
        }
    }
    let mut options = DavidsonOptions::new(N_BAND);
    options.n_added = N_ADDED;
    options.tol_wanted = 1.0e-8;
    options.tol_added = 1.0e-6;
    options.max_iter = 100;
    options.max_subspace = Some(solver_band_capacity);
    options.seed = 0x1234_5678;
    options.has_overlap = false;
    let metric = DenseMetric::<f64>::new(Rc::clone(&engine_handle));
    let mut solver = DavidsonSolver::new(options, Rc::clone(&engine_handle), &start).unwrap();

    // Fixed occupations from T1.4: F = w_k f is constant for the insulator.
    let dummy_eigenvalues = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
    let fixed = occupations(&OccupationsInput {
        slots: &[KsBands {
            k: 0,
            spin: 0,
            weight: kpoint.weight,
            eigenvalues: &dummy_eigenvalues,
        }],
        spin_degeneracy: 2.0,
        electron_count: electron_number,
        smearing: Smearing::Fixed,
        width: 0.0,
    })
    .unwrap();
    let weights = vec![fixed.weighted.to_vec()];
    assert_eq!(weights[0].len(), N_TOTAL);
    assert!((weights[0].iter().sum::<f64>() - electron_number).abs() < 1e-12);
    assert_eq!(&weights[0][..N_BAND], &[2.0; N_BAND]);
    assert!(weights[0][N_BAND..].iter().all(|&w| w == 0.0));

    let kinetic = kinetic_values(&cell, &wf_sphere);
    let h_factors = hartree_factors(&cell, &dense_sphere);
    let mut p_buf = vec![Complex64::new(0.0, 0.0); basis];
    let mut eigenvalues = vec![0.0f64; N_TOTAL];
    let beta = 0.5;
    let density_tol = 1.0e-8;
    let max_scf = 100;
    let mut converged = false;
    let mut report = EnergyReport::default();
    let mut iterations = 0usize;
    let mut density_residual = f64::INFINITY;
    let mut electron_count = 0.0;

    for iteration in 0..max_scf {
        iterations = iteration + 1;
        let energies_in = {
            let mut engine_guard = engine_handle.borrow_mut();
            potential
                .compute_into(&mut engine_guard, &n_in, &vloc, &mut fields)
                .unwrap()
        };
        let v_eff_data = fields.v_eff_coarse().data_slice();
        potential_tensor
            .host_data_mut()
            .unwrap()
            .copy_from_slice(v_eff_data);
        layout_operator
            .inner_mut()
            .update_potential(&potential_tensor)
            .unwrap();

        solver.solve(&metric, &mut layout_operator, &start).unwrap();
        assert!(
            solver.result().all_converged,
            "Davidson did not converge in SCF iteration {iteration}"
        );
        for (band, result) in solver.result().slots[0].bands.iter().enumerate() {
            eigenvalues[band] = result.value;
        }
        {
            let result = solver.result();
            start.data.copy_from_slice(&result.ritz.data);
            start.n_band.copy_from_slice(&result.ritz.n_band);
            layout_psi.data_mut().copy_from_slice(&result.ritz.data);
        }

        {
            let mut engine_guard = engine_handle.borrow_mut();
            density
                .compute_dense(&mut engine_guard, &layout_psi, &weights, &mut n_out)
                .unwrap();
        }
        electron_count =
            cell.volume() / dense.len() as f64 * n_out.data_slice().iter().sum::<f64>();
        assert!(
            (electron_count - electron_number).abs() < 1.0e-9,
            "electron number {} differs from {}",
            electron_count,
            electron_number
        );

        {
            let out = n_out.data_slice();
            let inp = n_in.data_slice();
            let delta = delta_field.data_mut();
            for index in 0..out.len() {
                delta[index] = out[index] - inp[index];
            }
            let mut engine_guard = engine_handle.borrow_mut();
            real_to_g(
                &mut dense_fft,
                &mut engine_guard,
                &delta_field,
                &mut delta_g,
            )
            .unwrap();
        }
        let mut norm_sq = 0.0;
        for (row, value) in delta_g.data_slice().iter().enumerate() {
            norm_sq += h_factors[row] * value.norm_sqr();
        }
        density_residual = (0.5 * cell.volume() * norm_sq).sqrt();

        let band_sum: f64 = weights[0]
            .iter()
            .zip(eigenvalues.iter())
            .map(|(&w, &e)| w * e)
            .sum();
        let harris_total = band_sum - energies_in.hartree_integral - energies_in.xc_integral
            + energies_in.hartree
            + energies_in.xc
            + ewald_energy;

        // Direct functional of the output states and the output density.
        let energies_out = {
            let mut engine_guard = engine_handle.borrow_mut();
            potential
                .compute_into(&mut engine_guard, &n_out, &vloc, &mut fields)
                .unwrap()
        };
        let kinetic_e = kinetic_energy(&layout_psi, &weights, &kinetic, &g_map, slot_id);
        let nonlocal_e = nonlocal_energy(&table, &d_ion, &layout_psi, &weights, &mut p_buf);
        let direct_total = kinetic_e
            + nonlocal_e
            + energies_out.local
            + energies_out.hartree
            + energies_out.xc
            + ewald_energy;
        report = EnergyReport {
            kinetic: kinetic_e,
            nonlocal: nonlocal_e,
            local: energies_out.local,
            hartree: energies_out.hartree,
            xc: energies_out.xc,
            ewald: ewald_energy,
            band_sum,
            direct_total,
            harris_total,
        };

        if density_residual <= density_tol {
            converged = true;
            break;
        }
        let out = n_out.data_slice();
        let inp = n_in.data_mut();
        for index in 0..inp.len() {
            inp[index] = (1.0 - beta) * inp[index] + beta * out[index];
        }
    }
    assert!(converged, "SCF did not converge in {max_scf} iterations");
    let fixed_final = occupations(&OccupationsInput {
        slots: &[KsBands {
            k: 0,
            spin: 0,
            weight: kpoint.weight,
            eigenvalues: &eigenvalues,
        }],
        spin_degeneracy: 2.0,
        electron_count: electron_number,
        smearing: Smearing::Fixed,
        width: 0.0,
    })
    .unwrap();
    assert_eq!(fixed_final.weighted.as_slice(), weights[0].as_slice());
    assert!((fixed_final.band_sum - report.band_sum).abs() < 1e-12);

    eprintln!(
        "SCF converged in {iterations} iterations: density residual {density_residual:.3e}, electron number {electron_count:.12}"
    );
    eprintln!("kinetic (smooth) = {:.10}", report.kinetic);
    eprintln!("nonlocal ionic  = {:.10}", report.nonlocal);
    eprintln!("kinetic+nonloc  = {:.10}", report.kinetic + report.nonlocal);
    eprintln!("local           = {:.10}", report.local);
    eprintln!("Hartree         = {:.10}", report.hartree);
    eprintln!("XC              = {:.10}", report.xc);
    eprintln!("Ewald           = {:.10}", report.ewald);
    eprintln!("band sum        = {:.10}", report.band_sum);
    eprintln!("direct total    = {:.10}", report.direct_total);
    eprintln!("Harris total    = {:.10}", report.harris_total);
    eprintln!(
        "estimator diff  = {:.3e}",
        report.direct_total - report.harris_total
    );
    eprintln!("eigenvalues Ha  = {:?}", eigenvalues);
    eprintln!(
        "direct per atom = {:.10}",
        report.direct_total / cell.atoms().len() as f64
    );
    assert!((report.direct_total - report.harris_total).abs() < 1.0e-6);
    assert!((electron_count - electron_number).abs() < 1.0e-9);

    // Committed SIRIUS 7.13 reference energies for `stage2-gate-nc-lda`
    // (`reference/gate-case-manifest.tsv`): checked in CI (where `si-nc-lda` is
    // fetched and its absence is an error) and locally when `Si.pw-mt_fhi.UPF`
    // is cached, on this fixed 25/100 Ry, 27^3 Gamma input.
    let committed_ref = load_committed_reference();
    let num_atoms = cell.atoms().len() as f64;
    let tol_ha = SILICON_SCF_ENERGY_TOL_MRY_PER_ATOM * HA_PER_MRY * num_atoms;
    let compare = |name: &str, got: f64, expected: f64| {
        let diff_ha = (got - expected).abs();
        let diff_mry_atom = diff_ha / (HA_PER_MRY * num_atoms);
        eprintln!(
            "SIRIUS {name}: got {got:.10} Ha, ref {expected:.10} Ha, diff {diff_ha:.3e} Ha ({diff_mry_atom:.6} mRy/atom, tol {SILICON_SCF_ENERGY_TOL_MRY_PER_ATOM} mRy/atom)"
        );
        assert!(
            diff_ha <= tol_ha,
            "energy term {name}: got {got:e} Ha, reference {expected:e} Ha, diff {diff_ha:e} Ha ({diff_mry_atom:.6} mRy/atom) > {tol_ha:e} Ha ({SILICON_SCF_ENERGY_TOL_MRY_PER_ATOM} mRy/atom)"
        );
    };
    compare("kin_smooth_pw", report.kinetic, committed_ref.kin_smooth_pw);
    compare("nonlocal", report.nonlocal, committed_ref.nonlocal());
    compare("kin", report.kinetic + report.nonlocal, committed_ref.kin);
    compare("vloc", report.local, committed_ref.vloc);
    compare("e_hartree", report.hartree, committed_ref.e_hartree);
    compare("exc", report.xc, committed_ref.exc);
    compare("ewald", report.ewald, committed_ref.ewald);
    compare("eval_sum", report.band_sum, committed_ref.eval_sum);
    compare("total", report.direct_total, committed_ref.total);

    // Full out-of-tree SIRIUS `.ref` record when present: verify manifest
    // consistency and compare the converged Kohn-Sham eigenvalues.
    if let Some(reference) = stored_reference() {
        let record = reference.record("energy-terms").unwrap();
        for (name, committed) in [
            ("kin_smooth_pw", committed_ref.kin_smooth_pw),
            ("kin", committed_ref.kin),
            ("vloc", committed_ref.vloc),
            ("e_hartree", committed_ref.e_hartree),
            ("exc", committed_ref.exc),
            ("ewald", committed_ref.ewald),
            ("eval_sum", committed_ref.eval_sum),
            ("total", committed_ref.total),
        ] {
            let from_ref = record.scalar(name).unwrap();
            assert!(
                (from_ref - committed).abs() <= 1.0e-15 * committed.abs().max(1.0),
                "committed manifest disagrees with stored .ref for {name}: manifest {committed:e}, .ref {from_ref:e}"
            );
        }
        let ref_bands = record
            .expect_f64_shape("band_energies", &[1, 1, 14])
            .unwrap();
        for band in 0..N_TOTAL {
            let diff = (eigenvalues[band] - ref_bands[band]).abs();
            assert!(
                diff <= 1.0e-6,
                "eigenvalue {band}: got {}, reference {}, diff {diff:e}",
                eigenvalues[band],
                ref_bands[band]
            );
        }
    }

    let qe_total_ha = 0.5 * QE_TOTAL_ENERGY_RY;
    let qe_diff_mry_atom = (report.direct_total - qe_total_ha) * 2000.0 / cell.atoms().len() as f64;
    eprintln!(
        "QE black-box total {:.10} Ha, tenro {:.10} Ha, difference {:.4} mRy/atom (documented projector-cutoff offset on Si.pw-mt_fhi.UPF; QE comparison basis uses Si.pz-vbc.UPF)",
        qe_total_ha, report.direct_total, qe_diff_mry_atom
    );

    // Steady-state allocation check: perturb the converged start so the
    // measured Davidson solve is a real solve (not the one-iteration no-op of
    // an already converged start), warm up the solver on that start, then
    // measure the identical solve. A full SCF step calls
    // Potential::compute_into twice (input and output density), so its two
    // xcx evaluations per call account for eight result vectors; mixing and
    // Davidson allocate nothing.
    let mut prng = 0x77u64;
    for value in start.data.iter_mut() {
        *value += Complex64::new(1.0e-2 * lcg(&mut prng), 1.0e-2 * lcg(&mut prng));
    }
    solver.solve(&metric, &mut layout_operator, &start).unwrap();
    let davidson_alloc = measure(|| {
        solver.solve(&metric, &mut layout_operator, &start).unwrap();
    });
    let davidson_iterations = solver.result().iterations;
    let step_alloc = measure(|| {
        let _ = {
            let mut engine_guard = engine_handle.borrow_mut();
            potential
                .compute_into(&mut engine_guard, &n_in, &vloc, &mut fields)
                .unwrap()
        };
        let v_eff_data = fields.v_eff_coarse().data_slice();
        potential_tensor
            .host_data_mut()
            .unwrap()
            .copy_from_slice(v_eff_data);
        layout_operator
            .inner_mut()
            .update_potential(&potential_tensor)
            .unwrap();
        solver.solve(&metric, &mut layout_operator, &start).unwrap();
        {
            let result = solver.result();
            start.data.copy_from_slice(&result.ritz.data);
            start.n_band.copy_from_slice(&result.ritz.n_band);
            layout_psi.data_mut().copy_from_slice(&result.ritz.data);
        }
        {
            let mut engine_guard = engine_handle.borrow_mut();
            density
                .compute_dense(&mut engine_guard, &layout_psi, &weights, &mut n_out)
                .unwrap();
        }
        {
            let out = n_out.data_slice();
            let inp = n_in.data_slice();
            let delta = delta_field.data_mut();
            for index in 0..out.len() {
                delta[index] = out[index] - inp[index];
            }
            let mut engine_guard = engine_handle.borrow_mut();
            real_to_g(
                &mut dense_fft,
                &mut engine_guard,
                &delta_field,
                &mut delta_g,
            )
            .unwrap();
        }
        let mut norm_sq = 0.0;
        for (row, value) in delta_g.data_slice().iter().enumerate() {
            norm_sq += h_factors[row] * value.norm_sqr();
        }
        let _ = norm_sq.sqrt();
        let kin = kinetic_energy(&layout_psi, &weights, &kinetic, &g_map, slot_id);
        let nonl = nonlocal_energy(&table, &d_ion, &layout_psi, &weights, &mut p_buf);
        let _ = kin + nonl;
        let energies_out = {
            let mut engine_guard = engine_handle.borrow_mut();
            potential
                .compute_into(&mut engine_guard, &n_out, &vloc, &mut fields)
                .unwrap()
        };
        let _ = (
            energies_out.local,
            energies_out.hartree,
            energies_out.xc,
            energies_out.hartree_integral,
            energies_out.xc_integral,
        );
        let out = n_out.data_slice();
        let inp = n_in.data_mut();
        for index in 0..inp.len() {
            inp[index] = (1.0 - beta) * inp[index] + beta * out[index];
        }
    });
    eprintln!(
        "steady-state allocations: Davidson {davidson_alloc} ({davidson_iterations} iterations), full SCF step {step_alloc} (two compute_into calls = eight xcx result vectors; Davidson and mixing zero)"
    );
    assert!(
        davidson_iterations > 1,
        "allocation check did not run a real Davidson solve"
    );
    assert_eq!(davidson_alloc, 0, "Davidson allocated after warm-up");
    assert_eq!(
        step_alloc, 8,
        "SCF step allocated beyond the eight xcx result vectors"
    );
}
