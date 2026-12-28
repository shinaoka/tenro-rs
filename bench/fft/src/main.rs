//! Command-line driver for the wavefunction 3D FFT benchmark (`bench/fft`).

use std::process::ExitCode;

#[cfg(not(feature = "mpi"))]
use tenro_bench_fft::SerialComm;
use tenro_bench_fft::{
    Comm, FftBackendKind, FftBenchError, GDistributedLayout, GSphere, LineCounts, SkipMode,
    ThreadingMode, VariantAConfig, VariantAPlan, WaveBlockG, synthetic_potential,
};

struct CliArgs {
    box_dims: [usize; 3],
    radius: Option<f64>,
    n_bands: usize,
    skip_modes: Vec<SkipMode>,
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
            box_dims: [48, 48, 48],
            radius: None,
            n_bands: 16,
            skip_modes: SkipMode::ALL.to_vec(),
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
        "bench-fft — wavefunction 3D FFT benchmark (variant a, step 0.8)\n\
         \n\
         OPTIONS:\n\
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

fn run_with_comm(cfg: &CliArgs, comm: &dyn Comm) -> Result<(), FftBenchError> {
    let radius = cfg
        .radius
        .unwrap_or_else(|| GSphere::standard_radius(cfg.box_dims));
    let sphere = GSphere::new(cfg.box_dims, radius)?;

    if comm.rank() == 0 {
        let [n0, n1, n2] = sphere.box_dims();
        println!(
            "box={n0}x{n1}x{n2} radius={:.4} n_g={} sticks={} active_i2={} bands={} ranks={} threads={} batch={} backend={}",
            sphere.radius(),
            sphere.n_g(),
            sphere.sticks().len(),
            sphere.active_i2().len(),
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
            let lc = sphere.line_counts(mode);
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

    if cfg.line_counts_only {
        return Ok(());
    }

    let layout = GDistributedLayout::new(&sphere, cfg.n_bands, comm.size(), comm.rank())?;
    let psi = WaveBlockG::synthetic(&sphere, &layout, cfg.seed);
    let mut out = WaveBlockG::zeros(&layout);
    let v_real = synthetic_potential(sphere.box_dims(), cfg.seed);

    if comm.rank() == 0 {
        println!();
        println!(
            "{:<16} {:<11} {:>12} {:>21} {:>12} {:>12} {:>12}",
            "skip_mode",
            "threading",
            "total_med_ms",
            "total_min..max_ms",
            "transp_med_ms",
            "fft_med_ms",
            "imbal_med_ms"
        );
    }

    for &mode in &cfg.skip_modes {
        let plan_cfg = VariantAConfig {
            skip_mode: mode,
            threading: cfg.threading,
            n_threads: cfg.n_threads,
            batch_size: cfg.batch_size,
            backend: cfg.backend,
        };
        let mut plan = VariantAPlan::new(sphere.clone(), layout.clone(), &v_real, plan_cfg)?;
        let report = plan.benchmark(comm, &psi, &mut out, cfg.warmup, cfg.iters)?;
        if comm.rank() == 0 {
            println!(
                "{:<16} {:<11} {:>12.3} {:>9.3}..{:<9.3} {:>12.3} {:>12.3} {:>12.3}",
                mode.as_str(),
                report.effective_threading.as_str(),
                report.total.median_s * 1e3,
                report.total.min_s * 1e3,
                report.total.max_s * 1e3,
                report.transpose.median_s * 1e3,
                report.local_fft.median_s * 1e3,
                report.load_imbalance.median_s * 1e3,
            );
        }
    }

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
        match tenro_bench_fft::MpiComm::new(&world) {
            Ok(comm) => run_with_comm(&cfg, &comm),
            Err(err) => Err(err),
        }
    };

    #[cfg(not(feature = "mpi"))]
    let res = {
        let comm = SerialComm;
        run_with_comm(&cfg, &comm)
    };

    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}
