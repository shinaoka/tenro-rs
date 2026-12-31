//! Timing driver for one block application of `H` (part 2a gate).
//!
//! Loads the stored T0.2 `stage2-gate-nc-lda` record and the
//! `Si.pw-mt_fhi.UPF` dataset, builds the one-rank, one-k-group
//! `PlaneWaveOperator` (variant (a), batch 1) on the box `27x27x27`, and times
//! `apply` (`H`, `S = 1`) on the 537-plane-wave, 14-band block at Gamma.
//!
//! The record is read from
//! `$TENRO_REFERENCE_DIR/stage2-gate-nc-lda/stage2-gate-nc-lda.ref`, or
//! `~/work/tenro-ref/p68.3/stage2-gate-nc-lda/stage2-gate-nc-lda.ref` when
//! `TENRO_REFERENCE_DIR` is unset. The dataset comes from the cache of
//! `tenro_atomdata::dataset` (`$TENRO_DATASET_CACHE`, else
//! `$XDG_CACHE_HOME/tenro/datasets`, else `$HOME/.cache/tenro/datasets`).
//!
//! `--threads N` builds a `tenferro_cpu::Pool` with `N` threads and hands it to
//! `CpuEngine` (`CpuEngine::serial()` for `N = 1`). That one thread team is
//! the setting offered by the crate and tenferro: it sizes the variant (a)
//! FFT plan workers and the GEMM pool, and the operator refuses an engine of a
//! different width. The driver does not pin itself; pin the process outside.
#![allow(unsafe_code)] // A counting global allocator must be declared `unsafe impl`.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell as ThreadCell;
use std::env;
use std::path::PathBuf;
use std::process::Command;
use std::sync::Arc;
use std::time::Instant;

use tenferro_cpu::CpuEngine;
use tenferro_tensor::{Complex64, TypedTensor};
use tenro_atomdata::Species;
use tenro_atomdata::bessel::extended_q_max;
use tenro_atomdata::dataset;
use tenro_atomdata::reference::{Record, ReferenceFile};
use tenro_atomdata::upf;
use tenro_crystal::{Atom, Cell};
use tenro_planewave::atoms::ProjectorTable;
use tenro_planewave::{
    BandMap, BlockOperator, FftBox, GMap, GSphere, KsId, PlaneWaveOperator, ProcessGrid, Sphere,
    SphereBoxMap, StageTimings, WaveBlock,
};

struct CountingAllocator;

// Per-thread counters: another thread in the process (the test harness
// watchdog, a pool worker, or a concurrently running test) may allocate while
// a measurement is armed; only the measuring thread's allocations count.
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

fn measure_allocations(operation: impl FnOnce()) -> usize {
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

fn reference_path() -> Result<PathBuf, Box<dyn std::error::Error>> {
    let base = if let Some(dir) = env::var_os("TENRO_REFERENCE_DIR") {
        PathBuf::from(dir)
    } else {
        let home = env::var_os("HOME")
            .ok_or("HOME is unset: cannot locate the stored reference; set TENRO_REFERENCE_DIR")?;
        PathBuf::from(home).join("work/tenro-ref/p68.3")
    };
    let path = base
        .join("stage2-gate-nc-lda")
        .join("stage2-gate-nc-lda.ref");
    if !path.is_file() {
        return Err(format!(
            "stored reference is missing at {} (set TENRO_REFERENCE_DIR to its parent directory)",
            path.display()
        )
        .into());
    }
    Ok(path)
}

fn dataset_path() -> Result<PathBuf, Box<dyn std::error::Error>> {
    dataset::find("Si.pw-mt_fhi.UPF").map_err(|error| {
        format!(
            "{error} (set TENRO_DATASET_CACHE or run scripts/fetch-datasets.py --only si-nc-lda)"
        )
        .into()
    })
}

fn read_cell(record: &Record) -> Result<Cell, Box<dyn std::error::Error>> {
    let lattice = record.expect_f64_shape("lattice_vectors", &[3, 3])?;
    let positions = record.expect_f64_shape("atom_positions_fractional", &[2, 3])?;
    let types = record.expect_i64_shape("atom_type_of_atom", &[2])?;
    let atoms: Vec<Atom> = (0..2)
        .map(|atom| {
            let p = &positions[3 * atom..3 * atom + 3];
            Atom::new([p[0], p[1], p[2]], types[atom] as usize)
        })
        .collect::<Result<_, _>>()?;
    Cell::new(
        [
            [lattice[0], lattice[1], lattice[2]],
            [lattice[3], lattice[4], lattice[5]],
            [lattice[6], lattice[7], lattice[8]],
        ],
        atoms,
    )
    .map_err(Into::into)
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
    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--threads" => threads = parse_value(&mut args, "--threads")?,
            "--warmup" => warmup = parse_value(&mut args, "--warmup")?,
            "--iters" => iters = parse_value(&mut args, "--iters")?,
            other => {
                return Err(format!(
                    "unknown argument {other:?}; usage: time_h [--threads N] [--warmup N] [--iters N]"
                )
                .into());
            }
        }
    }
    if threads == 0 || iters == 0 {
        return Err("--threads and --iters must be at least 1".into());
    }

    let reference = ReferenceFile::read_file(reference_path()?)?;
    let species = upf::from_file(&dataset_path()?)?;
    let potential_record = reference
        .record("potential")
        .ok_or("stored reference has no potential record")?;
    let cell = read_cell(potential_record)?;
    if cell.atoms().len() != 2 {
        return Err("stage2-gate-nc-lda must have two atoms".into());
    }
    let basis: usize = species.projectors.iter().map(|c| 2 * c.l + 1).sum();
    if basis != 11 {
        return Err(
            format!("stage2-gate-nc-lda expects 11 projectors per atom, got {basis}").into(),
        );
    }

    let fft_dims = potential_record.expect_i64_shape("fft_coarse_grid", &[3])?;
    let dims = [
        fft_dims[0] as usize,
        fft_dims[1] as usize,
        fft_dims[2] as usize,
    ];
    if dims != [27, 27, 27] {
        return Err(format!("stage2-gate-nc-lda expects a 27x27x27 box, got {dims:?}").into());
    }
    let coarse = FftBox::new(dims)?;
    let n_bands = potential_record.integer("num_bands")? as usize;
    if n_bands != 14 {
        return Err(format!("stage2-gate-nc-lda expects 14 bands, got {n_bands}").into());
    }
    let gk_cutoff = potential_record.scalar("gk_cutoff")?;

    let (potential_dims, potential_data) = potential_record.f64_array("v_eff_charge")?;
    if potential_dims != dims.as_slice() {
        return Err(format!("v_eff_charge has shape {potential_dims:?}, expected {dims:?}").into());
    }
    let potential =
        TypedTensor::from_vec_col_major(dims, row_major_to_col(potential_dims, potential_data))?;

    let sphere = Arc::new(Sphere::new(
        [0.0, 0.0, 0.0],
        0.5 * gk_cutoff * gk_cutoff,
        GSphere::Full,
        &cell,
    )?);
    if sphere.len() != 537 {
        return Err(format!(
            "stage2-gate-nc-lda expects 537 plane waves, got {}",
            sphere.len()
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
        cell.atoms().len(),
        extended_q_max(max_q),
    )?;
    let d_ion = d_block(&species)?;
    let d_blocks = vec![d_ion; cell.atoms().len()];

    let band_map = BandMap::block_cyclic(&[n_bands], &grid, 1, false)?;
    let mut psi = WaveBlock::<f64>::zeros(
        vec![slot],
        GSphere::Full,
        1,
        Arc::clone(&grid),
        Arc::clone(&g_map),
        band_map.clone(),
    )?;
    let mut rng = 0x5eed_1234u64;
    for value in psi.data_mut() {
        *value = Complex64::new(lcg(&mut rng), lcg(&mut rng));
    }
    let mut h = WaveBlock::<f64>::zeros(
        vec![slot],
        GSphere::Full,
        1,
        Arc::clone(&grid),
        Arc::clone(&g_map),
        band_map,
    )?;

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
    operator.enable_stage_timing();

    for _ in 0..warmup {
        operator.apply(&psi, &mut h, None)?;
    }
    let allocations = measure_allocations(|| {
        operator
            .apply(&psi, &mut h, None)
            .expect("steady-state apply");
    });
    let _ = operator.take_stage_timings();
    let mut samples = Vec::with_capacity(iters);
    let mut stage_samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let start = Instant::now();
        operator.apply(&psi, &mut h, None)?;
        samples.push(start.elapsed().as_secs_f64() * 1.0e3);
        stage_samples.push(
            operator
                .take_stage_timings()
                .ok_or("stage timing was not enabled")?,
        );
    }
    let median_ms = median(&mut samples);
    let min = samples[0];
    let max = samples[samples.len() - 1];

    let stage_fft_forward_ms = median_stage_ms(&stage_samples, |sample| sample.fft_forward_ns);
    let stage_fft_backward_ms = median_stage_ms(&stage_samples, |sample| sample.fft_backward_ns);
    let stage_gather_ms = median_stage_ms(&stage_samples, |sample| sample.gather_ns);
    let stage_scatter_ms = median_stage_ms(&stage_samples, |sample| sample.scatter_ns);
    let stage_local_potential_ms =
        median_stage_ms(&stage_samples, |sample| sample.local_potential_ns);
    let stage_nonlocal_ms = median_stage_ms(&stage_samples, |sample| sample.nonlocal_ns);
    let stage_kinetic_ms = median_stage_ms(&stage_samples, |sample| sample.kinetic_ns);
    let stage_sum_ms = stage_fft_forward_ms
        + stage_fft_backward_ms
        + stage_gather_ms
        + stage_scatter_ms
        + stage_local_potential_ms
        + stage_nonlocal_ms
        + stage_kinetic_ms;
    let stage_diff_ms = stage_sum_ms - median_ms;

    println!("case stage2-gate-nc-lda");
    println!("threads {threads}");
    println!("warmup {warmup}");
    println!("iters {iters}");
    println!("git_head {}", git_head());
    println!("steady_state_allocations {allocations}");
    println!("median_ms {median_ms:.6}");
    println!("min_ms {min:.6}");
    println!("max_ms {max:.6}");
    println!("stage_fft_forward_ms {stage_fft_forward_ms:.6}");
    println!("stage_fft_backward_ms {stage_fft_backward_ms:.6}");
    println!("stage_gather_ms {stage_gather_ms:.6}");
    println!("stage_scatter_ms {stage_scatter_ms:.6}");
    println!("stage_local_potential_ms {stage_local_potential_ms:.6}");
    println!("stage_nonlocal_ms {stage_nonlocal_ms:.6}");
    println!("stage_kinetic_ms {stage_kinetic_ms:.6}");
    println!("stage_sum_ms {stage_sum_ms:.6}");
    println!("stage_diff_ms {stage_diff_ms:.6}");
    Ok(())
}
