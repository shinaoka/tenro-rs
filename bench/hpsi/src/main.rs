//! Timing driver for the block H and S prototype (`bench/hpsi`, step 0.12).
//!
//! Runs one of the three gate cases (small cell, slab, large Γ cell) through
//! the timed H/S plan with variant (a) or (c) of `bench/fft`, on one or more
//! simulated ranks, and prints the median time by part: FFT, projection,
//! back-projection and rest, plus the maximum allocation count in one timed
//! application.
#![allow(unsafe_code)] // A counting global allocator reports steady-state allocations.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::process::ExitCode;

use tenro_bench_fft::{SerialComm, SkipMode, WaveBlockG};
use tenro_bench_hpsi::{
    FftVariant, Geometry, HpsiComm, HpsiTiming, Potential, Projectors, SimulatedHpsiComm,
    SphereMode, TimedConfig, TimedHpsiPlan,
};

thread_local! {
    static COUNT_ALLOCATIONS: Cell<bool> = const { Cell::new(false) };
    static ALLOCATION_COUNT: Cell<usize> = const { Cell::new(0) };
}

struct CountingAllocator;

// SAFETY: forwards every method to the system allocator unchanged; the
// thread-local counter only observes calls while armed.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            record_allocation();
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let new_ptr = unsafe { System.realloc(ptr, layout, new_size) };
        if !new_ptr.is_null() {
            record_allocation();
        }
        new_ptr
    }
}

fn record_allocation() {
    let _ = COUNT_ALLOCATIONS.try_with(|armed| {
        if armed.get() {
            let _ = ALLOCATION_COUNT.try_with(|count| count.set(count.get() + 1));
        }
    });
}

fn measure_allocations<R>(operation: impl FnOnce() -> R) -> (R, usize) {
    let _ = ALLOCATION_COUNT.try_with(|count| count.set(0));
    let _ = COUNT_ALLOCATIONS.try_with(|armed| armed.set(true));
    let output = operation();
    let _ = COUNT_ALLOCATIONS.try_with(|armed| armed.set(false));
    let allocations = ALLOCATION_COUNT.try_with(Cell::get).unwrap_or(0);
    (output, allocations)
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

#[derive(Clone, Copy, Debug)]
struct GateCase {
    name: &'static str,
    box_dims: [usize; 3],
    radii: [f64; 3],
    n_band: usize,
    n_atoms: usize,
    n_chan: usize,
    chunk_atoms: usize,
    mode: SphereMode,
    k: [f64; 3],
}

const CASES: [GateCase; 3] = [
    GateCase {
        name: "small",
        box_dims: [24, 24, 24],
        radii: [5.99; 3],
        n_band: 8,
        n_atoms: 2,
        n_chan: 4,
        chunk_atoms: 1,
        mode: SphereMode::Full,
        k: [0.25, 0.0, 0.0],
    },
    GateCase {
        name: "slab",
        box_dims: [24, 24, 48],
        radii: [5.99, 5.99, 11.99],
        n_band: 12,
        n_atoms: 8,
        n_chan: 4,
        chunk_atoms: 4,
        mode: SphereMode::Full,
        k: [0.1, 0.1, 0.0],
    },
    GateCase {
        name: "gamma",
        box_dims: [64, 64, 64],
        radii: [15.99; 3],
        n_band: 32,
        n_atoms: 64,
        n_chan: 4,
        chunk_atoms: 8,
        mode: SphereMode::RealGamma,
        k: [0.0, 0.0, 0.0],
    },
];

#[derive(Clone, Debug)]
struct Args {
    case: GateCase,
    variant: FftVariant,
    n_ranks: usize,
    n_threads: usize,
    batch_size: usize,
    skip_mode: SkipMode,
    warmup: usize,
    iters: usize,
    seed: u64,
    list_cases: bool,
}

impl Default for Args {
    fn default() -> Self {
        Self {
            case: CASES[0],
            variant: FftVariant::A,
            n_ranks: 1,
            n_threads: 1,
            batch_size: 1,
            skip_mode: SkipMode::FirstTwoAxes,
            warmup: 2,
            iters: 5,
            seed: 42,
            list_cases: false,
        }
    }
}

fn parse_usize(raw: &str, flag: &str) -> Result<usize, String> {
    raw.parse()
        .map_err(|_| format!("invalid {flag} value {raw:?}"))
}

fn parse_box(raw: &str) -> Result<[usize; 3], String> {
    let parts: Vec<&str> = raw.split(',').collect();
    match parts.as_slice() {
        [n] => {
            let v = parse_usize(n, "--box")?;
            Ok([v, v, v])
        }
        [n0, n1, n2] => Ok([
            parse_usize(n0, "--box")?,
            parse_usize(n1, "--box")?,
            parse_usize(n2, "--box")?,
        ]),
        _ => Err(format!("invalid --box {raw:?} (expected N or N0,N1,N2)")),
    }
}

fn parse_k(raw: &str) -> Result<[f64; 3], String> {
    let parts: Vec<&str> = raw.split(',').collect();
    match parts.as_slice() {
        [x, y, z] => {
            let parse = |s: &str| {
                s.parse::<f64>()
                    .map_err(|_| format!("invalid --k component {s:?}"))
            };
            Ok([parse(x)?, parse(y)?, parse(z)?])
        }
        _ => Err(format!("invalid --k {raw:?} (expected kx,ky,kz)")),
    }
}

fn parse_radii(raw: &str) -> Result<[f64; 3], String> {
    let parts: Vec<&str> = raw.split(',').collect();
    match parts.as_slice() {
        [x, y, z] => {
            let parse = |s: &str| {
                s.parse::<f64>()
                    .map_err(|_| format!("invalid --radii component {s:?}"))
            };
            Ok([parse(x)?, parse(y)?, parse(z)?])
        }
        _ => Err(format!("invalid --radii {raw:?} (expected rx,ry,rz)")),
    }
}

fn parse_args() -> Result<Args, String> {
    let mut cfg = Args::default();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                print_usage();
                std::process::exit(0);
            }
            "--list-cases" => cfg.list_cases = true,
            "--case" => {
                let raw = args
                    .next()
                    .ok_or_else(|| "missing value for --case".to_string())?;
                cfg.case = *CASES
                    .iter()
                    .find(|case| case.name == raw)
                    .ok_or_else(|| format!("unknown --case {raw:?} (expected small|slab|gamma)"))?;
            }
            "--box" => {
                let raw = args
                    .next()
                    .ok_or_else(|| "missing value for --box".to_string())?;
                cfg.case.box_dims = parse_box(&raw)?;
            }
            "--radius" => {
                let raw = args
                    .next()
                    .ok_or_else(|| "missing value for --radius".to_string())?;
                let radius = raw
                    .parse()
                    .map_err(|_| format!("invalid --radius {raw:?}"))?;
                cfg.case.radii = [radius; 3];
            }
            "--radii" => {
                let raw = args
                    .next()
                    .ok_or_else(|| "missing value for --radii".to_string())?;
                cfg.case.radii = parse_radii(&raw)?;
            }
            "--bands" => {
                let raw = args
                    .next()
                    .ok_or_else(|| "missing value for --bands".to_string())?;
                cfg.case.n_band = parse_usize(&raw, "--bands")?;
            }
            "--atoms" => {
                let raw = args
                    .next()
                    .ok_or_else(|| "missing value for --atoms".to_string())?;
                cfg.case.n_atoms = parse_usize(&raw, "--atoms")?;
            }
            "--channels" => {
                let raw = args
                    .next()
                    .ok_or_else(|| "missing value for --channels".to_string())?;
                cfg.case.n_chan = parse_usize(&raw, "--channels")?;
            }
            "--chunk-atoms" => {
                let raw = args
                    .next()
                    .ok_or_else(|| "missing value for --chunk-atoms".to_string())?;
                cfg.case.chunk_atoms = parse_usize(&raw, "--chunk-atoms")?;
            }
            "--mode" => {
                let raw = args
                    .next()
                    .ok_or_else(|| "missing value for --mode".to_string())?;
                cfg.case.mode = match raw.as_str() {
                    "full" => SphereMode::Full,
                    "gamma" | "real-gamma" => SphereMode::RealGamma,
                    other => return Err(format!("unknown --mode {other:?} (expected full|gamma)")),
                };
            }
            "--k" => {
                let raw = args
                    .next()
                    .ok_or_else(|| "missing value for --k".to_string())?;
                cfg.case.k = parse_k(&raw)?;
            }
            "--variant" => {
                let raw = args
                    .next()
                    .ok_or_else(|| "missing value for --variant".to_string())?;
                cfg.variant = match raw.as_str() {
                    "a" => FftVariant::A,
                    "c" => FftVariant::C,
                    other => return Err(format!("unknown --variant {other:?} (expected a|c)")),
                };
            }
            "--ranks" => {
                let raw = args
                    .next()
                    .ok_or_else(|| "missing value for --ranks".to_string())?;
                cfg.n_ranks = parse_usize(&raw, "--ranks")?;
            }
            "--threads" => {
                let raw = args
                    .next()
                    .ok_or_else(|| "missing value for --threads".to_string())?;
                cfg.n_threads = parse_usize(&raw, "--threads")?;
            }
            "--batch" => {
                let raw = args
                    .next()
                    .ok_or_else(|| "missing value for --batch".to_string())?;
                cfg.batch_size = parse_usize(&raw, "--batch")?;
            }
            "--skip" => {
                let raw = args
                    .next()
                    .ok_or_else(|| "missing value for --skip".to_string())?;
                cfg.skip_mode = match raw.as_str() {
                    "none" => SkipMode::None,
                    "first" | "first-axis" => SkipMode::FirstAxis,
                    "first-two" | "first-two-axes" => SkipMode::FirstTwoAxes,
                    other => {
                        return Err(format!(
                            "unknown --skip {other:?} (expected none|first|first-two)"
                        ));
                    }
                };
            }
            "--warmup" => {
                let raw = args
                    .next()
                    .ok_or_else(|| "missing value for --warmup".to_string())?;
                cfg.warmup = parse_usize(&raw, "--warmup")?;
            }
            "--iters" => {
                let raw = args
                    .next()
                    .ok_or_else(|| "missing value for --iters".to_string())?;
                cfg.iters = parse_usize(&raw, "--iters")?;
            }
            "--seed" => {
                let raw = args
                    .next()
                    .ok_or_else(|| "missing value for --seed".to_string())?;
                cfg.seed = raw.parse().map_err(|_| format!("invalid --seed {raw:?}"))?;
            }
            other => return Err(format!("unknown argument {other:?}")),
        }
    }
    if cfg.iters == 0 {
        return Err("--iters must be at least 1".into());
    }
    if cfg.n_ranks == 0 {
        return Err("--ranks must be at least 1".into());
    }
    if cfg.n_threads == 0 {
        return Err("--threads must be at least 1".into());
    }
    if cfg.batch_size == 0 {
        return Err("--batch must be at least 1".into());
    }
    Ok(cfg)
}

fn print_usage() {
    println!(
        "bench-hpsi — timed H/S block prototype (T0.4 step 0.12)\n\
         \n\
         OPTIONS:\n\
           --list-cases              Print the three provisional gate-case sizes\n\
           --case NAME               small|slab|gamma (default: small)\n\
           --box N|N0,N1,N2          FFT box dimensions (override)\n\
           --radius R                Integer sphere radius (isotropic override)\n\
           --radii RX,RY,RZ          Ellipsoidal integer G radii (override)\n\
           --bands B                 Bands per block (override)\n\
           --atoms A                 Atoms (override)\n\
           --channels C              Projector channels per atom (override)\n\
           --chunk-atoms K           Atoms per projector chunk (override)\n\
           --mode M                  full|gamma (override)\n\
           --k KX,KY,KZ              Bloch wavevector (override)\n\
           --variant V               a|c (default: a)\n\
           --ranks P                 Simulated ranks (default: 1)\n\
           --threads T               Threads per rank for FFT and back-projection GEMMs (default: 1)\n\
           --batch M                 FFT batch size in lanes (default: 1)\n\
           --skip MODE               none|first|first-two (variant a, default: first-two)\n\
           --warmup W                Warmup iterations (default: 2)\n\
           --iters I                 Timed iterations (default: 5)\n\
           --seed S                  Synthetic data seed (default: 42)"
    );
}

fn median(samples: &[f64]) -> f64 {
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    if n % 2 == 1 {
        sorted[n / 2]
    } else {
        0.5 * (sorted[n / 2 - 1] + sorted[n / 2])
    }
}

fn print_cases() {
    for case in CASES {
        println!(
            "{:<6} box={:?} radii={:?} bands={} atoms={} channels={} chunk_atoms={} mode={} k={:?}",
            case.name,
            case.box_dims,
            case.radii,
            case.n_band,
            case.n_atoms,
            case.n_chan,
            case.chunk_atoms,
            match case.mode {
                SphereMode::Full => "full",
                SphereMode::RealGamma => "gamma",
            },
            case.k
        );
    }
}

fn run_rank<C: HpsiComm>(
    comm: &C,
    cfg: &Args,
    geometry: &Geometry,
    potential: &Potential<f64>,
    projectors: &Projectors<f64>,
) -> Result<(HpsiTiming, usize), String> {
    let timed_cfg = TimedConfig {
        variant: cfg.variant,
        n_threads: cfg.n_threads,
        batch_size: cfg.batch_size,
        skip_mode: cfg.skip_mode,
        backend: tenro_bench_fft::FftBackendKind::RustFft,
        nranks: comm.size(),
        rank: comm.rank(),
    };
    let mut plan = TimedHpsiPlan::new(
        geometry.clone(),
        potential.clone(),
        projectors.clone(),
        timed_cfg,
    )
    .map_err(|err| err.to_string())?;
    let layout = plan.layout().clone();
    let psi = match cfg.case.mode {
        SphereMode::Full => WaveBlockG::synthetic(geometry.sphere(), &layout, cfg.seed),
        SphereMode::RealGamma => {
            let stored = tenro_bench_fft::GSphere::from_g_vecs(
                geometry.box_dims(),
                geometry.sphere().radius(),
                geometry.stored_g_vecs().to_vec(),
            )
            .map_err(|err| err.to_string())?;
            WaveBlockG::synthetic_real_gamma(&stored, &layout, cfg.seed)
        }
    };
    let mut h = WaveBlockG::zeros(&layout);
    let mut s = WaveBlockG::zeros(&layout);
    for _ in 0..cfg.warmup {
        plan.apply_hs(comm, &psi, &mut h, Some(&mut s))
            .map_err(|err| err.to_string())?;
    }
    type TimingGetter = fn(&HpsiTiming) -> f64;
    let parts: [(&str, TimingGetter); 6] = [
        ("fft", |t| t.fft.as_secs_f64()),
        ("fft_transpose", |t| t.fft_transpose.as_secs_f64()),
        ("fft_local", |t| t.fft_local.as_secs_f64()),
        ("projection", |t| t.projection.as_secs_f64()),
        ("back_projection", |t| t.back_projection.as_secs_f64()),
        ("rest", |t| t.rest.as_secs_f64()),
    ];
    let mut part_samples: [Vec<f64>; 6] = std::array::from_fn(|_| Vec::with_capacity(cfg.iters));
    let mut total_samples = Vec::with_capacity(cfg.iters);
    let mut max_allocations = 0usize;
    for _ in 0..cfg.iters {
        comm.barrier().map_err(|err| err.to_string())?;
        let (applied, allocations) = measure_allocations(|| {
            plan.apply_hs(comm, &psi, &mut h, Some(&mut s))
                .map_err(|err| err.to_string())
        });
        let timing = applied?;
        let allocations = comm
            .all_reduce_max_f64(allocations as f64)
            .map_err(|err| err.to_string())? as usize;
        max_allocations = max_allocations.max(allocations);
        let total = comm
            .all_reduce_max_f64(timing.total.as_secs_f64())
            .map_err(|err| err.to_string())?;
        total_samples.push(total);
        for ((_, getter), samples) in parts.iter().zip(part_samples.iter_mut()) {
            let value = comm
                .all_reduce_max_f64(getter(&timing))
                .map_err(|err| err.to_string())?;
            samples.push(value);
        }
    }
    let median_timing = HpsiTiming {
        fft: std::time::Duration::from_secs_f64(median(&part_samples[0])),
        fft_transpose: std::time::Duration::from_secs_f64(median(&part_samples[1])),
        fft_local: std::time::Duration::from_secs_f64(median(&part_samples[2])),
        projection: std::time::Duration::from_secs_f64(median(&part_samples[3])),
        back_projection: std::time::Duration::from_secs_f64(median(&part_samples[4])),
        rest: std::time::Duration::from_secs_f64(median(&part_samples[5])),
        total: std::time::Duration::from_secs_f64(median(&total_samples)),
    };
    Ok((median_timing, max_allocations))
}

fn run_case(cfg: &Args) -> Result<(), String> {
    let geometry = Geometry::with_g_radii(
        cfg.case.box_dims,
        cfg.case.radii,
        cfg.case.mode,
        1,
        cfg.case.n_band,
        cfg.case.k,
    )
    .map_err(|err| err.to_string())?;
    let potential = Potential::<f64>::synthetic(&geometry, cfg.seed ^ 0x1111_2222_3333_4444);
    let projectors = Projectors::<f64>::synthetic(
        &geometry,
        cfg.case.n_atoms,
        cfg.case.n_chan,
        cfg.case.chunk_atoms,
        cfg.seed ^ 0x5555_6666_7777_8888,
    )
    .map_err(|err| err.to_string())?;

    println!(
        "case={} variant={} mode={} box={:?} radii={:?} n_g_full={} n_g_stored={} bands={} atoms={} channels={} chunk_atoms={} ranks={} threads={} batch={} warmup={} iters={} seed={}",
        cfg.case.name,
        cfg.variant.as_str(),
        match cfg.case.mode {
            SphereMode::Full => "full",
            SphereMode::RealGamma => "gamma",
        },
        cfg.case.box_dims,
        cfg.case.radii,
        geometry.full_n_g(),
        geometry.stored_n_g(),
        cfg.case.n_band,
        cfg.case.n_atoms,
        cfg.case.n_chan,
        cfg.case.chunk_atoms,
        cfg.n_ranks,
        cfg.n_threads,
        cfg.batch_size,
        cfg.warmup,
        cfg.iters,
        cfg.seed,
    );

    let result = if cfg.n_ranks == 1 {
        run_rank(&SerialComm, cfg, &geometry, &potential, &projectors)
    } else {
        let comms = SimulatedHpsiComm::group(cfg.n_ranks).map_err(|err| err.to_string())?;
        let results: Vec<Result<(HpsiTiming, usize), String>> = std::thread::scope(|scope| {
            let handles: Vec<_> = comms
                .iter()
                .map(|comm| {
                    let geometry = geometry.clone();
                    let potential = potential.clone();
                    let projectors = projectors.clone();
                    scope.spawn(move || run_rank(comm, cfg, &geometry, &potential, &projectors))
                })
                .collect();
            handles
                .into_iter()
                .map(|handle| {
                    handle
                        .join()
                        .unwrap_or_else(|_| Err("rank thread panicked".into()))
                })
                .collect()
        });
        results
            .into_iter()
            .next()
            .unwrap_or_else(|| Err("no ranks".into()))
    };
    let (timing, allocations) = result?;
    println!(
        "ms: total={:.3} fft={:.3} (transpose={:.3} local_fft={:.3}) projection={:.3} back_projection={:.3} rest={:.3} allocations={}",
        timing.total.as_secs_f64() * 1e3,
        timing.fft.as_secs_f64() * 1e3,
        timing.fft_transpose.as_secs_f64() * 1e3,
        timing.fft_local.as_secs_f64() * 1e3,
        timing.projection.as_secs_f64() * 1e3,
        timing.back_projection.as_secs_f64() * 1e3,
        timing.rest.as_secs_f64() * 1e3,
        allocations,
    );
    Ok(())
}

fn main() -> ExitCode {
    let cfg = match parse_args() {
        Ok(cfg) => cfg,
        Err(err) => {
            eprintln!("error: {err}");
            return ExitCode::FAILURE;
        }
    };
    if cfg.list_cases {
        print_cases();
        return ExitCode::SUCCESS;
    }
    match run_case(&cfg) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}
