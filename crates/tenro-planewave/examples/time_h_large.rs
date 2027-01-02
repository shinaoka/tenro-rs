//! Timing driver for one block application of `H` on the size-M target cell
//! (issue #93).
//!
//! Builds a 4x4x4 supercell of the two-atom diamond Si primitive cell
//! (128 atoms, lattice constant 5.43 A), the plane-wave sphere at 50 Ry
//! (25 Ha, |G+k| <= 7.071 bohr^-1), the 132x132x132 box, the stored
//! projectors of `si-paw-pbe` (18 per atom), the ionic `D` blocks, and a
//! reproducible potential, then times one `apply` (`H`, `S = 1`) on a
//! 640-band block at Gamma.
//!
//! The potential is the bare, unscreened ionic local potential `V_loc(G)`
//! of the 128 Si atoms from `si-paw-pbe` (summed over the atoms, with no
//! screening by the electron density), evaluated on the
//! dense sphere at `pw_cutoff = 2 gk_cutoff` (100 Ha) and transformed to the
//! 132x132x132 dense/coarse box. It is finite and reproducible from the
//! dataset alone. In the current norm-conserving operator the local part is
//! applied on the wavefunction (coarse) box, whose dimensions are the same
//! here as the dense box.
//!
//! The dataset comes from the cache of `tenro_atomdata::dataset`
//! (`$TENRO_DATASET_CACHE`, else `$XDG_CACHE_HOME/tenro/datasets`, else
//! `$HOME/.cache/tenro/datasets`).
//!
//! `--threads N` builds a `tenferro_cpu::Pool` with `N` threads and hands it to
//! `CpuEngine` (`CpuEngine::serial()` for `N = 1`), as in `time_h`. The driver
//! does not pin itself; pin the process outside.
//!
//! `--stages` enables `PlaneWaveOperator`'s zero-allocation per-stage timer
//! and prints per-stage medians over the timed iterations (`r -> G` forward
//! FFT, `G -> r` backward FFT, sphere-to-box gather, box-to-sphere scatter,
//! local potential, kinetic diagonal, nonlocal projection, nonlocal `D`, and
//! nonlocal back-projection). At 1 thread, all stages are sequential
//! wall-clock intervals on one thread, so the driver reports ms, percent of
//! total, the per-apply median untimed remainder (`stage_rest`), `stage_sum`,
//! and `stage_total`. At more than 1 thread, per-worker stage counters take
//! the slowest worker independently per stage and can come from different
//! workers, so the driver labels those worker maxima as non-additive rather
//! than presenting a wall-clock split or `stage_rest`. Default is off, leaving
//! output unchanged.
//!
//! `--overlap` applies `H` and `S` together, with the overlap `q_ij` of the
//! dataset (the counterpart of the `hs_*_ms` rows of the SIRIUS driver).
//! `--gamma` stores real orbitals on the half sphere at Gamma. `--bands N`
//! replaces the 640 bands. `--overlap` and `--gamma` each add an output line;
//! `--bands` changes the value of the existing `bands` line. Without these
//! options the output is unchanged.
#![allow(unsafe_code)] // A counting global allocator must be declared `unsafe impl`.

use std::alloc::{GlobalAlloc, Layout, System};
use std::env;
use std::path::PathBuf;
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Instant;

use tenferro_cpu::CpuEngine;
use tenferro_tensor::{Complex64, TypedTensor};
use tenro_atomdata::Species;
use tenro_atomdata::bessel::extended_q_max;
use tenro_atomdata::dataset;
use tenro_atomdata::upf;
use tenro_crystal::{Atom, Cell};
use tenro_planewave::atoms::{AugmentationIntegrals, ProjectorTable, VlocSum};
use tenro_planewave::{
    BandMap, BlockOperator, DenseFft, DenseLayout, FftBox, GField, GMap, GSphere, KsId,
    PlaneWaveOperator, ProcessGrid, RealField, Sphere, SphereBoxMap, StageTimings, WaveBlock,
    g_to_real,
};

const A_ANGSTROM: f64 = 5.43;
const BOHR_TO_ANGSTROM: f64 = 0.529177210903;
const SUPERCELL_REPEAT: usize = 4;
const ATOMS: usize = 128;
const BANDS: usize = 640;
const PROJECTORS_PER_ATOM: usize = 18;
const EXPECTED_PLANE_WAVES: usize = 103_379;
const ECUTWFC_RY: f64 = 50.0;
const FFT_DIMS: [usize; 3] = [132, 132, 132];

struct CountingAllocator;

static ARMED: AtomicBool = AtomicBool::new(false);
static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);

// SAFETY: forwards every method to the system allocator unchanged; the counter
// only observes calls while armed.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() && ARMED.load(Ordering::Relaxed) {
            ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let new_ptr = unsafe { System.realloc(ptr, layout, new_size) };
        if !new_ptr.is_null() && ARMED.load(Ordering::Relaxed) {
            ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        }
        new_ptr
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

fn measure_allocations(operation: impl FnOnce()) -> usize {
    ALLOCATIONS.store(0, Ordering::Relaxed);
    ARMED.store(true, Ordering::Relaxed);
    operation();
    ARMED.store(false, Ordering::Relaxed);
    ALLOCATIONS.load(Ordering::Relaxed)
}

fn lcg(seed: &mut u64) -> f64 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let bits = (*seed >> 11) as f64 / ((1u64 << 53) as f64);
    bits * 2.0 - 1.0
}

fn dataset_path() -> Result<PathBuf, Box<dyn std::error::Error>> {
    dataset::find("Si.pbe-n-kjpaw_psl.1.0.0.UPF").map_err(|error| {
        format!(
            "{error} (set TENRO_DATASET_CACHE or run scripts/fetch-datasets.py --only si-paw-pbe)"
        )
        .into()
    })
}

fn build_cell() -> Result<Cell, Box<dyn std::error::Error>> {
    let a_bohr = A_ANGSTROM / BOHR_TO_ANGSTROM;
    // 4x4x4 primitive cells of diamond Si: primitive vectors
    // a/2 (0,1,1), a/2 (1,0,1), a/2 (1,1,0), multiplied by 4.
    let lattice = [
        [0.0, 2.0 * a_bohr, 2.0 * a_bohr],
        [2.0 * a_bohr, 0.0, 2.0 * a_bohr],
        [2.0 * a_bohr, 2.0 * a_bohr, 0.0],
    ];
    let mut atoms = Vec::with_capacity(ATOMS);
    let basis = [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]];
    for n2 in 0..SUPERCELL_REPEAT {
        for n1 in 0..SUPERCELL_REPEAT {
            for n0 in 0..SUPERCELL_REPEAT {
                for b in &basis {
                    let repeat = SUPERCELL_REPEAT as f64;
                    atoms.push(Atom::new(
                        [
                            (n0 as f64 + b[0]) / repeat,
                            (n1 as f64 + b[1]) / repeat,
                            (n2 as f64 + b[2]) / repeat,
                        ],
                        0,
                    )?);
                }
            }
        }
    }
    if atoms.len() != ATOMS {
        return Err(format!("expected {ATOMS} atoms, built {}", atoms.len()).into());
    }
    Cell::new(lattice, atoms).map_err(Into::into)
}

fn d_block(species: &Species) -> Result<Vec<Complex64>, Box<dyn std::error::Error>> {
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
            if species.projectors[i].l != species.projectors[j].l {
                return Err("ionic D couples projectors of different l".into());
            }
            let dim = 2 * species.projectors[i].l + 1;
            for m in 0..dim {
                let row = offsets[i] + m;
                let col = offsets[j] + m;
                block[row + basis * col] = Complex64::new(value, 0.0);
            }
        }
    }
    Ok(block)
}

fn build_potential(
    cell: &Cell,
    species: &Species,
    box_: FftBox,
) -> Result<TypedTensor<f64>, Box<dyn std::error::Error>> {
    let gk_cutoff = ECUTWFC_RY.sqrt();
    let pw_cutoff = 2.0 * gk_cutoff;
    let dense_cutoff_ha = 0.5 * pw_cutoff * pw_cutoff;
    let dense_sphere = Arc::new(Sphere::new(
        [0.0, 0.0, 0.0],
        dense_cutoff_ha,
        GSphere::Full,
        cell,
    )?);
    let vloc = VlocSum::new(
        cell,
        std::slice::from_ref(species),
        extended_q_max(pw_cutoff),
    )?;
    let mut dense_fft = DenseFft::new(DenseLayout::serial(), Arc::clone(&dense_sphere), box_)?;
    let mut gfield = GField::zeros(Arc::clone(&dense_sphere), 1)?;
    vloc.evaluate_into(&dense_sphere, &mut gfield)?;
    let mut real = RealField::zeros(box_, 1)?;
    let mut setup_engine = CpuEngine::serial();
    g_to_real(&mut dense_fft, &mut setup_engine, &gfield, &mut real)?;
    if let Some(bad) = real.data_slice().iter().position(|v| !v.is_finite()) {
        return Err(format!("potential is non-finite at flat index {bad}").into());
    }
    let dims = box_.dims();
    TypedTensor::from_vec_col_major(dims, real.data_slice().to_vec()).map_err(Into::into)
}

fn git_head() -> String {
    Command::new("git")
        .arg("-C")
        .arg(env!("CARGO_MANIFEST_DIR"))
        .args(["rev-parse", "HEAD"])
        .output()
        .ok()
        .filter(|output| output.status.success())
        .map(|output| String::from_utf8_lossy(&output.stdout).trim().to_owned())
        .filter(|head| !head.is_empty())
        .unwrap_or_else(|| "unknown".to_owned())
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(|a, b| a.total_cmp(b));
    let mid = values.len() / 2;
    if values.len().is_multiple_of(2) {
        0.5 * (values[mid - 1] + values[mid])
    } else {
        values[mid]
    }
}

fn median_stage_ms(samples: &[StageTimings], extract: impl Fn(&StageTimings) -> u64) -> f64 {
    let mut values: Vec<f64> = samples
        .iter()
        .map(|sample| extract(sample) as f64 * 1.0e-6)
        .collect();
    median(&mut values)
}

fn named_stages_sum_ms(sample: &StageTimings) -> f64 {
    (sample.fft_backward_ns
        + sample.fft_forward_ns
        + sample.gather_ns
        + sample.scatter_ns
        + sample.local_potential_ns
        + sample.kinetic_ns
        + sample.nonlocal_projection_ns
        + sample.nonlocal_d_ns
        + sample.nonlocal_back_projection_ns) as f64
        * 1.0e-6
}

fn parse_value(
    args: &mut impl Iterator<Item = String>,
    flag: &str,
) -> Result<usize, Box<dyn std::error::Error>> {
    let text = args.next().ok_or_else(|| format!("{flag} needs a value"))?;
    Ok(text
        .parse::<usize>()
        .map_err(|_| format!("{flag} expects a non-negative integer, got {text:?}"))?)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut threads = 1usize;
    let mut warmup = 2usize;
    let mut iters = 10usize;
    let mut stages = false;
    let mut overlap = false;
    let mut gamma = false;
    let mut bands = BANDS;
    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--threads" => threads = parse_value(&mut args, "--threads")?,
            "--warmup" => warmup = parse_value(&mut args, "--warmup")?,
            "--iters" => iters = parse_value(&mut args, "--iters")?,
            "--stages" => stages = true,
            "--overlap" => overlap = true,
            "--gamma" => gamma = true,
            "--bands" => bands = parse_value(&mut args, "--bands")?,
            other => {
                return Err(format!(
                    "unknown argument {other:?}; usage: time_h_large [--threads N] [--warmup N] [--iters N] [--stages] [--overlap] [--gamma] [--bands N]"
                )
                .into());
            }
        }
    }
    if threads == 0 || iters == 0 || bands == 0 {
        return Err("--threads, --iters and --bands must be at least 1".into());
    }
    let mode = if gamma {
        GSphere::RealGamma
    } else {
        GSphere::Full
    };

    let species = upf::from_file(&dataset_path()?)?;
    let cell = build_cell()?;
    let basis: usize = species.projectors.iter().map(|c| 2 * c.l + 1).sum();
    if basis != PROJECTORS_PER_ATOM {
        return Err(format!(
            "si-paw-pbe expects {PROJECTORS_PER_ATOM} projectors per atom, got {basis}"
        )
        .into());
    }

    let coarse = FftBox::new(FFT_DIMS)?;
    let potential = build_potential(&cell, &species, coarse)?;

    let sphere = Arc::new(Sphere::new([0.0, 0.0, 0.0], 0.5 * ECUTWFC_RY, mode, &cell)?);
    // The half sphere holds G = 0 and one of each pair +-G.
    let plane_waves = if gamma {
        2 * sphere.len() - 1
    } else {
        sphere.len()
    };
    if plane_waves != EXPECTED_PLANE_WAVES {
        return Err(format!(
            "size-M cell expects {EXPECTED_PLANE_WAVES} plane waves, got {plane_waves}"
        )
        .into());
    }

    let grid = ProcessGrid::serial();
    let slot = KsId { k: 0, spin: 0 };
    let entries = vec![(slot, Arc::clone(&sphere))];
    let g_map = Arc::new(GMap::partition(&entries, &grid)?);
    let maps = vec![(
        slot,
        Arc::new(SphereBoxMap::coarse(Arc::clone(&sphere), coarse)?),
    )];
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
    let table = ProjectorTable::new(
        &cell,
        std::slice::from_ref(&species),
        Arc::clone(&grid),
        Arc::clone(&g_map),
        &entries,
        16,
        extended_q_max(max_q),
    )?;
    let d_ion = d_block(&species)?;
    let d_blocks = vec![d_ion; cell.atoms().len()];

    let engine = if threads == 1 {
        CpuEngine::serial()
    } else {
        let pool = tenferro_cpu::Pool::builder()
            .threads(threads)
            .build()
            .map_err(|error| format!("cannot build thread pool: {error}"))?;
        CpuEngine::try_new(pool).map_err(|error| format!("cannot create engine: {error}"))?
    };
    let engine_threads = engine.num_threads();
    if engine_threads != threads {
        return Err(format!("engine reports {engine_threads} threads, requested {threads}").into());
    }
    let mut operator = PlaneWaveOperator::new(
        engine, coarse, &cell, 1, potential, table, maps, d_blocks, 1,
    )?;
    if overlap {
        // Only Q(0) is used here; the q range of the table is the smallest useful one.
        let augmentation =
            AugmentationIntegrals::new(&cell, std::slice::from_ref(&species), extended_q_max(0.0))?;
        operator.set_overlap(Some(&augmentation.overlap_blocks(1)?))?;
    }
    if stages {
        operator.enable_stage_timing();
    }

    let band_map = BandMap::block_cyclic(&[bands], &grid, if gamma { 2 } else { 1 }, gamma)?;
    let mut psi = WaveBlock::<f64>::zeros(
        vec![slot],
        mode,
        1,
        Arc::clone(&grid),
        Arc::clone(&g_map),
        band_map.clone(),
    )?;
    let mut rng = 0x5eed_1234u64;
    for value in psi.data_mut() {
        *value = Complex64::new(lcg(&mut rng), lcg(&mut rng));
    }
    if gamma {
        // The G = 0 coefficient of a real orbital is real.
        let g0 = sphere
            .g0_index()
            .ok_or("the half sphere must contain G = 0")?;
        for band in psi.data_mut().chunks_exact_mut(sphere.len()) {
            band[g0].im = 0.0;
        }
    }
    let mut h = WaveBlock::<f64>::zeros(
        vec![slot],
        mode,
        1,
        Arc::clone(&grid),
        Arc::clone(&g_map),
        band_map.clone(),
    )?;
    let mut s = if overlap {
        Some(WaveBlock::<f64>::zeros(
            vec![slot],
            mode,
            1,
            Arc::clone(&grid),
            Arc::clone(&g_map),
            band_map,
        )?)
    } else {
        None
    };

    for _ in 0..warmup {
        operator.apply(&psi, &mut h, s.as_mut())?;
    }
    let allocations = measure_allocations(|| {
        operator
            .apply(&psi, &mut h, s.as_mut())
            .expect("steady-state apply");
    });
    if stages {
        let _ = operator.take_stage_timings();
    }
    let mut raw_samples = Vec::with_capacity(iters);
    let mut stage_samples = if stages {
        Vec::with_capacity(iters)
    } else {
        Vec::new()
    };
    for _ in 0..iters {
        let start = Instant::now();
        operator.apply(&psi, &mut h, s.as_mut())?;
        raw_samples.push(start.elapsed().as_secs_f64() * 1.0e3);
        if stages {
            stage_samples.push(
                operator
                    .take_stage_timings()
                    .ok_or("stage timing was not enabled")?,
            );
        }
    }
    let mut sorted_samples = raw_samples.clone();
    let median_ms = median(&mut sorted_samples);
    let min = sorted_samples[0];
    let max = sorted_samples[sorted_samples.len() - 1];

    println!("case size-m-128-atom");
    println!("cell diamond_si_supercell_4x4x4");
    println!("lattice_constant_angstrom {A_ANGSTROM}");
    println!("atoms {}", cell.atoms().len());
    println!("volume_bohr3 {:.6}", cell.volume());
    println!(
        "volume_per_atom_bohr3 {:.6}",
        cell.volume() / cell.atoms().len() as f64
    );
    println!("plane_waves {}", sphere.len());
    println!("bands {bands}");
    println!(
        "fft_dims {} {} {}",
        coarse.dims()[0],
        coarse.dims()[1],
        coarse.dims()[2]
    );
    println!("projectors_per_atom {basis}");
    println!("potential vloc_bare_ionic_dense_box");
    println!("potential_pw_cutoff_bohr {:.6}", 2.0 * ECUTWFC_RY.sqrt());
    println!("threads {threads}");
    println!("warmup {warmup}");
    println!("iters {iters}");
    println!("git_head {}", git_head());
    if overlap {
        println!("applied h_and_s");
    }
    if gamma {
        println!("sphere real_gamma");
    }
    println!("steady_state_allocations {allocations}");
    println!("median_ms {median_ms:.6}");
    println!("min_ms {min:.6}");
    println!("max_ms {max:.6}");

    if stages {
        // Note: `StageTimings::fft_backward_ns` times `fftn` (r -> G, forward
        // transform in SIRIUS/physics convention) and `fft_forward_ns` times
        // `ifftn` (G -> r, backward transform).
        let fft_forward_r_to_g_ms =
            median_stage_ms(&stage_samples, |sample| sample.fft_backward_ns);
        let fft_backward_g_to_r_ms =
            median_stage_ms(&stage_samples, |sample| sample.fft_forward_ns);
        let gather_ms = median_stage_ms(&stage_samples, |sample| sample.gather_ns);
        let scatter_ms = median_stage_ms(&stage_samples, |sample| sample.scatter_ns);
        let local_potential_ms =
            median_stage_ms(&stage_samples, |sample| sample.local_potential_ns);
        let kinetic_ms = median_stage_ms(&stage_samples, |sample| sample.kinetic_ns);
        let nonlocal_projection_ms =
            median_stage_ms(&stage_samples, |sample| sample.nonlocal_projection_ns);
        let nonlocal_d_ms = median_stage_ms(&stage_samples, |sample| sample.nonlocal_d_ns);
        let nonlocal_back_projection_ms =
            median_stage_ms(&stage_samples, |sample| sample.nonlocal_back_projection_ns);

        if threads == 1 {
            let mut per_apply_sum_ms: Vec<f64> =
                stage_samples.iter().map(named_stages_sum_ms).collect();
            let mut per_apply_rest_ms: Vec<f64> = raw_samples
                .iter()
                .zip(&per_apply_sum_ms)
                .map(|(&total_ms, &sum_ms)| total_ms - sum_ms)
                .collect();
            let stage_sum_ms = median(&mut per_apply_sum_ms);
            let stage_rest_ms = median(&mut per_apply_rest_ms);
            let pct = |ms: f64| -> f64 {
                if median_ms > 0.0 {
                    100.0 * ms / median_ms
                } else {
                    0.0
                }
            };

            println!("stage_mode serial_wall_clock");
            println!(
                "stage_fft_forward_r_to_g {fft_forward_r_to_g_ms:.6} ms {:.2}%",
                pct(fft_forward_r_to_g_ms)
            );
            println!(
                "stage_fft_backward_g_to_r {fft_backward_g_to_r_ms:.6} ms {:.2}%",
                pct(fft_backward_g_to_r_ms)
            );
            println!(
                "stage_gather_sphere_to_box {gather_ms:.6} ms {:.2}%",
                pct(gather_ms)
            );
            println!(
                "stage_scatter_box_to_sphere {scatter_ms:.6} ms {:.2}%",
                pct(scatter_ms)
            );
            println!(
                "stage_local_potential {local_potential_ms:.6} ms {:.2}%",
                pct(local_potential_ms)
            );
            println!("stage_kinetic {kinetic_ms:.6} ms {:.2}%", pct(kinetic_ms));
            println!(
                "stage_nonlocal_projection {nonlocal_projection_ms:.6} ms {:.2}%",
                pct(nonlocal_projection_ms)
            );
            println!(
                "stage_nonlocal_d {nonlocal_d_ms:.6} ms {:.2}%",
                pct(nonlocal_d_ms)
            );
            println!(
                "stage_nonlocal_back_projection {nonlocal_back_projection_ms:.6} ms {:.2}%",
                pct(nonlocal_back_projection_ms)
            );
            println!(
                "stage_rest {stage_rest_ms:.6} ms {:.2}%",
                pct(stage_rest_ms)
            );
            println!("stage_sum {stage_sum_ms:.6} ms {:.2}%", pct(stage_sum_ms));
            println!("stage_total {median_ms:.6} ms {:.2}%", pct(median_ms));
        } else {
            // At >1 thread, per-worker local and nonlocal sub-stage counters
            // report the maximum across workers independently per stage, so
            // maxima may come from different workers and are non-additive.
            let nonlocal_total_ms = median_stage_ms(&stage_samples, |sample| sample.nonlocal_ns);
            let mut per_apply_sum_ms: Vec<f64> =
                stage_samples.iter().map(named_stages_sum_ms).collect();
            let stage_sum_ms = median(&mut per_apply_sum_ms);

            println!("stage_mode parallel_worker_max_non_additive");
            println!(
                "stage_fft_forward_r_to_g_max_worker {fft_forward_r_to_g_ms:.6} ms non_additive"
            );
            println!(
                "stage_fft_backward_g_to_r_max_worker {fft_backward_g_to_r_ms:.6} ms non_additive"
            );
            println!("stage_gather_sphere_to_box_max_worker {gather_ms:.6} ms non_additive");
            println!("stage_scatter_box_to_sphere_max_worker {scatter_ms:.6} ms non_additive");
            println!("stage_local_potential_max_worker {local_potential_ms:.6} ms non_additive");
            println!("stage_kinetic_wall {kinetic_ms:.6} ms");
            println!("stage_nonlocal_wall {nonlocal_total_ms:.6} ms");
            println!(
                "stage_nonlocal_projection_max_worker {nonlocal_projection_ms:.6} ms non_additive"
            );
            println!("stage_nonlocal_d_max_worker {nonlocal_d_ms:.6} ms non_additive");
            println!(
                "stage_nonlocal_back_projection_max_worker {nonlocal_back_projection_ms:.6} ms non_additive"
            );
            println!("stage_sum_non_additive {stage_sum_ms:.6} ms non_additive");
            println!("stage_total_wall {median_ms:.6} ms");
        }
    }
    Ok(())
}
