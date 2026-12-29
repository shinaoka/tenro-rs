//! Command-line driver for the wavefunction 3D FFT benchmark (`bench/fft`).

use std::process::ExitCode;

#[cfg(not(feature = "mpi"))]
use tenro_bench_fft::SerialComm;
use tenro_bench_fft::{
    Comm, FftBackendKind, FftBenchError, GDistributedLayout, GSphere, LineCounts, SkipMode,
    ThreadingMode, VariantAConfig, VariantAPlan, VariantCConfig, VariantCPlan, WaveBlockG,
    WavefunctionMode, synthetic_potential,
};
#[cfg(feature = "mpi")]
use tenro_bench_fft::{VariantBConfig, VariantBPlan};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum VariantKind {
    A,
    B,
    C,
}

impl VariantKind {
    const fn as_str(self) -> &'static str {
        match self {
            Self::A => "a",
            Self::B => "b",
            Self::C => "c",
        }
    }

    /// Fixed skip mode for variants whose implementation always uses one mode.
    const fn fixed_skip_mode(self) -> Option<SkipMode> {
        match self {
            Self::A => None,
            Self::B => Some(SkipMode::None),
            Self::C => Some(SkipMode::FirstTwoAxes),
        }
    }
}

struct CliArgs {
    variant: VariantKind,
    mode: WavefunctionMode,
    box_dims: [usize; 3],
    radius: Option<f64>,
    n_bands: usize,
    skip_modes: Vec<SkipMode>,
    skip_explicit: bool,
    threading: ThreadingMode,
    n_threads: usize,
    batch_size: usize,
    backend: FftBackendKind,
    warmup: usize,
    iters: usize,
    seed: u64,
    line_counts_only: bool,
}

impl Default for CliArgs {
    fn default() -> Self {
        Self {
            variant: VariantKind::A,
            mode: WavefunctionMode::Full,
            box_dims: [48, 48, 48],
            radius: None,
            n_bands: 16,
            skip_modes: SkipMode::ALL.to_vec(),
            skip_explicit: false,
            threading: ThreadingMode::OverBands,
            n_threads: 1,
            batch_size: 1,
            backend: FftBackendKind::RustFft,
            warmup: 2,
            iters: 5,
            seed: 42,
            line_counts_only: false,
        }
    }
}

fn parse_args() -> Result<CliArgs, FftBenchError> {
    let mut cfg = CliArgs::default();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                print_usage();
                std::process::exit(0);
            }
            "--variant" => {
                let raw = next_val(&mut args, "--variant")?;
                cfg.variant = match raw.as_str() {
                    "a" => VariantKind::A,
                    "b" => VariantKind::B,
                    "c" => VariantKind::C,
                    other => {
                        return Err(FftBenchError::Cli(format!(
                            "unknown --variant {other:?} (expected a|b|c)"
                        )));
                    }
                };
            }
            "--mode" => {
                let raw = next_val(&mut args, "--mode")?;
                cfg.mode = match raw.as_str() {
                    "full" => WavefunctionMode::Full,
                    "gamma" | "gamma-half" => WavefunctionMode::RealGamma,
                    other => {
                        return Err(FftBenchError::Cli(format!(
                            "unknown --mode {other:?} (expected full|gamma)"
                        )));
                    }
                };
            }
            "--box" => {
                let raw = next_val(&mut args, "--box")?;
                cfg.box_dims = parse_box(&raw)?;
            }
            "--radius" => {
                let raw = next_val(&mut args, "--radius")?;
                let r: f64 = raw
                    .parse()
                    .map_err(|_| FftBenchError::Cli(format!("invalid --radius {raw:?}")))?;
                cfg.radius = Some(r);
            }
            "--bands" => {
                cfg.n_bands = parse_usize(&next_val(&mut args, "--bands")?, "--bands")?;
            }
            "--skip" => {
                let raw = next_val(&mut args, "--skip")?;
                cfg.skip_explicit = true;
                cfg.skip_modes = match raw.as_str() {
                    "none" => vec![SkipMode::None],
                    "first" | "first-axis" => vec![SkipMode::FirstAxis],
                    "first-two" | "first-two-axes" => vec![SkipMode::FirstTwoAxes],
                    "all" => SkipMode::ALL.to_vec(),
                    other => {
                        return Err(FftBenchError::Cli(format!(
                            "unknown --skip {other:?} (expected none|first|first-two|all)"
                        )));
                    }
                };
            }
            "--threading" => {
                let raw = next_val(&mut args, "--threading")?;
                cfg.threading = match raw.as_str() {
                    "over-bands" => ThreadingMode::OverBands,
                    "inside-fft" => ThreadingMode::InsideFft,
                    "auto" => ThreadingMode::Auto,
                    other => {
                        return Err(FftBenchError::Cli(format!(
                            "unknown --threading {other:?} (expected over-bands|inside-fft|auto)"
                        )));
                    }
                };
            }
            "--threads" => {
                cfg.n_threads = parse_usize(&next_val(&mut args, "--threads")?, "--threads")?;
            }
            "--batch" => {
                cfg.batch_size = parse_usize(&next_val(&mut args, "--batch")?, "--batch")?;
            }
            "--backend" => {
                let raw = next_val(&mut args, "--backend")?;
                cfg.backend = match raw.as_str() {
                    "rustfft" => FftBackendKind::RustFft,
                    #[cfg(feature = "fftw")]
                    "fftw" | "fftw-estimate" => {
                        FftBackendKind::Fftw(tenferro_fft::FftwPlanning::Estimate)
                    }
                    #[cfg(feature = "fftw")]
                    "fftw-measure" => FftBackendKind::Fftw(tenferro_fft::FftwPlanning::Measure),
                    #[cfg(not(feature = "fftw"))]
                    "fftw" | "fftw-estimate" | "fftw-measure" => {
                        return Err(FftBenchError::Fftw(
                            "rebuild with `--features fftw` to enable the optional FFTW backend"
                                .into(),
                        ));
                    }
                    other => {
                        return Err(FftBenchError::Cli(format!(
                            "unknown --backend {other:?} (expected rustfft|fftw|fftw-measure)"
                        )));
                    }
                };
            }
            "--warmup" => {
                cfg.warmup = parse_usize(&next_val(&mut args, "--warmup")?, "--warmup")?;
            }
            "--iters" => {
                cfg.iters = parse_usize(&next_val(&mut args, "--iters")?, "--iters")?;
            }
            "--seed" => {
                let raw = next_val(&mut args, "--seed")?;
                cfg.seed = raw
                    .parse()
                    .map_err(|_| FftBenchError::Cli(format!("invalid --seed {raw:?}")))?;
            }
            "--line-counts-only" => {
                cfg.line_counts_only = true;
            }
            other => {
                return Err(FftBenchError::Cli(format!("unknown argument {other:?}")));
            }
        }
    }
    if let Some(fixed) = cfg.variant.fixed_skip_mode() {
        if cfg.skip_explicit && !(cfg.skip_modes.len() == 1 && cfg.skip_modes[0] == fixed) {
            let requested = cfg
                .skip_modes
                .iter()
                .map(|mode| mode.as_str())
                .collect::<Vec<_>>()
                .join(",");
            return Err(FftBenchError::Cli(format!(
                "incompatible --skip {requested:?} for --variant {} (effective skip mode is {})",
                cfg.variant.as_str(),
                fixed.as_str()
            )));
        }
        cfg.skip_modes = vec![fixed];
    }
    Ok(cfg)
}

fn next_val(args: &mut impl Iterator<Item = String>, flag: &str) -> Result<String, FftBenchError> {
    args.next()
        .ok_or_else(|| FftBenchError::Cli(format!("missing value for {flag}")))
}

fn parse_usize(raw: &str, flag: &str) -> Result<usize, FftBenchError> {
    raw.parse()
        .map_err(|_| FftBenchError::Cli(format!("invalid {flag} value {raw:?}")))
}

fn parse_box(raw: &str) -> Result<[usize; 3], FftBenchError> {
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
        _ => Err(FftBenchError::Cli(format!(
            "invalid --box {raw:?} (expected N or N0,N1,N2)"
        ))),
    }
}

fn print_usage() {
    println!(
        "bench-fft — wavefunction 3D FFT benchmark (T0.3)\n\
         \n\
         OPTIONS:\n\
           --variant V               a|b|c (default: a)\n\
           --mode M                  full|gamma (default: full)\n\
           --box N|N0,N1,N2          FFT box dimensions (default: 48)\n\
           --radius R                Integer sphere radius (default: min(box)/4 - 0.01)\n\
           --bands B                 Number of bands (default: 16)\n\
           --skip MODE               none|first|first-two|all (default: all)\n\
           --threading MODE          over-bands|inside-fft|auto (default: over-bands)\n\
           --threads T               Threads per rank (default: 1)\n\
           --batch M                 Batch size per FFT call (default: 1)\n\
           --backend NAME            rustfft|fftw|fftw-measure (default: rustfft)\n\
           --warmup W                Warmup iterations (default: 2)\n\
           --iters I                 Timed iterations (default: 5)\n\
           --seed S                  Synthetic data seed (default: 42)\n\
           --line-counts-only        Print exact 1D line counts and exit"
    );
}

fn proc_status_field(field: &str) -> Option<String> {
    let text = std::fs::read_to_string("/proc/self/status").ok()?;
    text.lines().find_map(|line| {
        line.strip_prefix(field)
            .map(|value| value.trim().to_string())
    })
}

struct PreparedCase {
    full: GSphere,
    stored: GSphere,
    layout: GDistributedLayout,
    psi: WaveBlockG,
    out: WaveBlockG,
    v_real: Vec<f64>,
}

fn prepare_case(cfg: &CliArgs, comm: &dyn Comm) -> Result<PreparedCase, FftBenchError> {
    let radius = cfg
        .radius
        .unwrap_or_else(|| GSphere::standard_radius(cfg.box_dims));
    let full = GSphere::new(cfg.box_dims, radius)?;
    let stored = match cfg.mode {
        WavefunctionMode::Full => full.clone(),
        WavefunctionMode::RealGamma => full.real_gamma_half()?,
    };

    if comm.rank() == 0 {
        let [n0, n1, n2] = full.box_dims();
        println!(
            "variant={} mode={} box={n0}x{n1}x{n2} radius={:.4} n_g_full={} n_g_stored={} sticks={} active_i2={} bands={} ranks={} threads={} batch={} backend={}",
            cfg.variant.as_str(),
            cfg.mode.as_str(),
            full.radius(),
            full.n_g(),
            stored.n_g(),
            full.sticks().len(),
            full.active_i2().len(),
            cfg.n_bands,
            comm.size(),
            cfg.n_threads,
            cfg.batch_size,
            cfg.backend.as_str(),
        );
        println!(
            "{:<16} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10}",
            "skip_mode",
            "lines_ax0",
            "lines_ax1",
            "lines_ax2",
            "total_1dir",
            "exact_frac",
            "limit_frac"
        );
        for &mode in &cfg.skip_modes {
            let lc = full.line_counts(mode);
            let (_, limit) = LineCounts::asymptotic_cubic_limit(mode);
            println!(
                "{:<16} {:>10} {:>10} {:>10} {:>10} {:>10.4} {:>10.4}",
                mode.as_str(),
                lc.active_per_axis[0],
                lc.active_per_axis[1],
                lc.active_per_axis[2],
                lc.per_direction_total(),
                lc.total_fraction(),
                limit,
            );
        }
    }

    let layout = GDistributedLayout::new(&stored, cfg.n_bands, comm.size(), comm.rank())?;
    let psi = match cfg.mode {
        WavefunctionMode::Full => WaveBlockG::synthetic(&stored, &layout, cfg.seed),
        WavefunctionMode::RealGamma => WaveBlockG::synthetic_real_gamma(&stored, &layout, cfg.seed),
    };
    let out = WaveBlockG::zeros(&layout);
    let v_real = synthetic_potential(full.box_dims(), cfg.seed);
    Ok(PreparedCase {
        full,
        stored,
        layout,
        psi,
        out,
        v_real,
    })
}

fn print_affinity_header(comm: &dyn Comm, n_threads: usize) {
    let cpus_allowed = proc_status_field("Cpus_allowed_list:").unwrap_or_else(|| "unknown".into());
    let os_threads = proc_status_field("Threads:").unwrap_or_else(|| "unknown".into());
    println!(
        "rank={}/{} cpus_allowed={} threads={} os_threads={}",
        comm.rank(),
        comm.size(),
        cpus_allowed,
        n_threads,
        os_threads,
    );
}

fn print_timing_header(comm: &dyn Comm) {
    if comm.rank() == 0 {
        println!();
        println!(
            "{:<16} {:<11} {:>12} {:>21} {:>12} {:>12} {:>12} {:>12}",
            "skip_mode",
            "threading",
            "total_med_ms",
            "total_min..max_ms",
            "transp_med_ms",
            "fft_med_ms",
            "fft_tr_med_ms",
            "imbal_med_ms"
        );
    }
}

fn print_report_row(comm: &dyn Comm, skip_label: &str, report: &tenro_bench_fft::BenchmarkReport) {
    if comm.rank() == 0 {
        println!(
            "{:<16} {:<11} {:>12.3} {:>9.3}..{:<9.3} {:>12.3} {:>12.3} {:>12.3} {:>12.3}",
            skip_label,
            report.effective_threading.as_str(),
            report.total.median_s * 1e3,
            report.total.min_s * 1e3,
            report.total.max_s * 1e3,
            report.transpose.median_s * 1e3,
            report.local_fft.median_s * 1e3,
            report.internal_transpose.median_s * 1e3,
            report.load_imbalance.median_s * 1e3,
        );
    }
}

fn run_with_comm(cfg: &CliArgs, comm: &dyn Comm) -> Result<(), FftBenchError> {
    let PreparedCase {
        full,
        stored,
        layout,
        psi,
        mut out,
        v_real,
    } = prepare_case(cfg, comm)?;
    if cfg.line_counts_only {
        print_affinity_header(comm, cfg.n_threads);
        return Ok(());
    }
    match cfg.variant {
        VariantKind::A => {
            let mut header_printed = false;
            for &mode in &cfg.skip_modes {
                let plan_cfg = VariantAConfig {
                    skip_mode: mode,
                    threading: cfg.threading,
                    n_threads: cfg.n_threads,
                    batch_size: cfg.batch_size,
                    backend: cfg.backend,
                    mode: cfg.mode,
                };
                let mut plan =
                    VariantAPlan::new(stored.clone(), layout.clone(), &v_real, plan_cfg)?;
                if !header_printed {
                    print_affinity_header(comm, cfg.n_threads);
                    print_timing_header(comm);
                    header_printed = true;
                }
                let report = plan.benchmark(comm, &psi, &mut out, cfg.warmup, cfg.iters)?;
                print_report_row(comm, mode.as_str(), &report);
            }
        }
        VariantKind::B => {
            return Err(FftBenchError::Cli(
                "variant b requires building with --features mpi".into(),
            ));
        }
        VariantKind::C => {
            let plan_cfg = VariantCConfig {
                threading: cfg.threading,
                n_threads: cfg.n_threads,
                batch_size: cfg.batch_size,
                backend: cfg.backend,
                mode: cfg.mode,
            };
            let mut plan = VariantCPlan::new(stored.clone(), layout.clone(), &v_real, plan_cfg)?;
            print_affinity_header(comm, cfg.n_threads);
            print_timing_header(comm);
            let report = plan.benchmark(comm, &psi, &mut out, cfg.warmup, cfg.iters)?;
            print_report_row(comm, cfg.skip_modes[0].as_str(), &report);
        }
    }
    let _ = full;
    Ok(())
}

#[cfg(feature = "mpi")]
fn run_variant_b_cli<C: mpi::traits::Communicator>(
    cfg: &CliArgs,
    world: &C,
) -> Result<(), FftBenchError> {
    let comm = tenro_bench_fft::MpiComm::new(world)?;
    let PreparedCase {
        full: _,
        stored,
        layout,
        psi,
        mut out,
        v_real,
    } = prepare_case(cfg, &comm)?;
    if cfg.line_counts_only {
        print_affinity_header(&comm, cfg.n_threads);
        return Ok(());
    }
    let plan_cfg = VariantBConfig {
        threading: cfg.threading,
        n_threads: cfg.n_threads,
        batch_size: cfg.batch_size,
        backend: cfg.backend,
        mode: cfg.mode,
    };
    let mut plan = VariantBPlan::new(world, stored, layout, &v_real, plan_cfg)?;
    print_affinity_header(&comm, cfg.n_threads);
    print_timing_header(&comm);
    let report = plan.benchmark(&comm, &psi, &mut out, cfg.warmup, cfg.iters)?;
    print_report_row(&comm, cfg.skip_modes[0].as_str(), &report);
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

    #[cfg(feature = "mpi")]
    let res = {
        let Some((universe, _provided)) = mpi::initialize_with_threading(mpi::Threading::Funneled)
        else {
            eprintln!("error: failed to initialize MPI");
            return ExitCode::FAILURE;
        };
        let world = universe.world();
        if cfg.variant == VariantKind::B {
            run_variant_b_cli(&cfg, &world)
        } else {
            match tenro_bench_fft::MpiComm::new(&world) {
                Ok(comm) => run_with_comm(&cfg, &comm),
                Err(err) => Err(err),
            }
        }
    };

    #[cfg(not(feature = "mpi"))]
    let res = {
        if cfg.variant == VariantKind::B {
            Err(FftBenchError::Cli(
                "variant b requires building with --features mpi".into(),
            ))
        } else {
            let comm = SerialComm;
            run_with_comm(&cfg, &comm)
        }
    };

    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}
