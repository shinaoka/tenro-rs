use std::process::Command;

#[test]
fn cli_reports_exact_line_counts_and_rejects_aliasing_boundary() {
    let bin = env!("CARGO_BIN_EXE_bench-fft");

    let ok = Command::new(bin)
        .args([
            "--box", "16", "--bands", "4", "--warmup", "1", "--iters", "2",
        ])
        .output()
        .expect("run bench-fft");
    assert!(
        ok.status.success(),
        "expected success, stderr: {}",
        String::from_utf8_lossy(&ok.stderr)
    );
    let stdout = String::from_utf8_lossy(&ok.stdout);
    assert!(
        stdout.contains("first-axis"),
        "missing first-axis row:\n{stdout}"
    );
    assert!(
        stdout.contains("first-two-axes"),
        "missing first-two-axes row:\n{stdout}"
    );
    assert!(
        stdout.contains("transp_med_ms"),
        "missing separate transpose timing header:\n{stdout}"
    );
    assert!(
        stdout.contains("imbal_med_ms"),
        "missing separate load-imbalance timing header:\n{stdout}"
    );

    let boundary = Command::new(bin)
        .args(["--box", "48", "--radius", "12.0", "--line-counts-only"])
        .output()
        .expect("run bench-fft boundary case");
    assert!(
        !boundary.status.success(),
        "expected aliasing boundary to be rejected"
    );
    let stderr = String::from_utf8_lossy(&boundary.stderr);
    assert!(
        stderr.contains("aliasing on axis 0"),
        "unexpected stderr:\n{stderr}"
    );
}

#[test]
fn cli_runs_variant_c_and_real_gamma_and_rejects_variant_b_without_mpi() {
    let bin = env!("CARGO_BIN_EXE_bench-fft");

    let c_gamma = Command::new(bin)
        .args([
            "--variant",
            "c",
            "--mode",
            "gamma",
            "--box",
            "8",
            "--bands",
            "3",
            "--batch",
            "2",
            "--warmup",
            "1",
            "--iters",
            "1",
        ])
        .output()
        .expect("run bench-fft variant c gamma");
    assert!(
        c_gamma.status.success(),
        "variant c gamma failed, stderr: {}",
        String::from_utf8_lossy(&c_gamma.stderr)
    );
    let stdout = String::from_utf8_lossy(&c_gamma.stdout);
    assert!(
        stdout.contains("variant=c mode=gamma-half"),
        "missing variant/mode header:\n{stdout}"
    );
    assert!(
        stdout.contains("fft_tr_med_ms"),
        "missing internal transpose column:\n{stdout}"
    );

    #[cfg(not(feature = "mpi"))]
    {
        let b = Command::new(bin)
            .args(["--variant", "b", "--box", "8", "--bands", "2"])
            .output()
            .expect("run bench-fft variant b without mpi");
        assert!(!b.status.success());
        let stderr = String::from_utf8_lossy(&b.stderr);
        assert!(
            stderr.contains("variant b requires building with --features mpi"),
            "unexpected stderr:\n{stderr}"
        );
    }
}

#[test]
fn cli_variant_b_and_c_use_effective_skip_and_reject_incompatible_skip() {
    let bin = env!("CARGO_BIN_EXE_bench-fft");

    // Variant c always uses FirstTwoAxes; both the line-count table and the
    // timing row must show only that effective mode.
    for extra in [vec![], vec!["--skip", "first-two"]] {
        let mut args = vec![
            "--variant",
            "c",
            "--box",
            "8",
            "--bands",
            "3",
            "--warmup",
            "1",
            "--iters",
            "1",
        ];
        args.extend(extra);
        let c = Command::new(bin)
            .args(&args)
            .output()
            .expect("run bench-fft variant c");
        assert!(
            c.status.success(),
            "variant c failed, stderr: {}",
            String::from_utf8_lossy(&c.stderr)
        );
        let stdout = String::from_utf8_lossy(&c.stdout);
        assert!(
            !stdout.lines().any(|line| line.starts_with("none ")),
            "unexpected none row:\n{stdout}"
        );
        assert!(
            !stdout.lines().any(|line| line.starts_with("first-axis ")),
            "unexpected first-axis row:\n{stdout}"
        );
        assert!(
            stdout
                .lines()
                .filter(|line| line.starts_with("first-two-axes"))
                .count()
                >= 2,
            "expected first-two-axes in both line-count table and timing row:\n{stdout}"
        );
    }

    // Incompatible explicit --skip values are rejected for variants b and c.
    for (variant, skip) in [
        ("c", "none"),
        ("c", "first"),
        ("c", "all"),
        ("b", "first"),
        ("b", "first-two"),
        ("b", "all"),
    ] {
        let out = Command::new(bin)
            .args([
                "--variant",
                variant,
                "--skip",
                skip,
                "--box",
                "8",
                "--bands",
                "2",
                "--line-counts-only",
            ])
            .output()
            .expect("run bench-fft with incompatible skip");
        assert!(
            !out.status.success(),
            "--skip {skip} should be rejected for variant {variant}"
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("incompatible --skip"),
            "unexpected stderr for variant {variant} --skip {skip}:\n{stderr}"
        );
    }

    // Variant b's effective mode is none, so an explicit compatible value is
    // accepted by the CLI (it then reaches the MPI feature check when absent).
    #[cfg(not(feature = "mpi"))]
    {
        let out = Command::new(bin)
            .args([
                "--variant",
                "b",
                "--skip",
                "none",
                "--box",
                "8",
                "--bands",
                "2",
                "--line-counts-only",
            ])
            .output()
            .expect("run bench-fft variant b with compatible skip");
        assert!(!out.status.success());
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("variant b requires building with --features mpi"),
            "unexpected stderr:\n{stderr}"
        );
    }
}

#[test]
fn cli_accepts_threading_for_b_and_c_and_prints_affinity_header() {
    let bin = env!("CARGO_BIN_EXE_bench-fft");

    for (requested, expected) in [
        ("over-bands", "over-bands"),
        ("inside-fft", "inside-fft"),
        ("auto", "over-bands"),
    ] {
        let out = Command::new(bin)
            .args([
                "--variant",
                "c",
                "--threading",
                requested,
                "--threads",
                "2",
                "--box",
                "8",
                "--bands",
                "3",
                "--warmup",
                "1",
                "--iters",
                "1",
            ])
            .output()
            .expect("run bench-fft variant c with threading");
        assert!(
            out.status.success(),
            "variant c --threading {requested} failed, stderr: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8_lossy(&out.stdout);
        let rank_line = stdout
            .lines()
            .find(|line| line.starts_with("rank="))
            .unwrap_or_else(|| {
                panic!("missing rank/affinity line for --threading {requested}:\n{stdout}")
            });
        let field = |key: &str| {
            rank_line
                .split_whitespace()
                .find_map(|tok| tok.strip_prefix(key)?.strip_prefix('='))
        };
        assert!(
            field("cpus_allowed").is_some_and(|value| !value.is_empty()),
            "missing CPU affinity on rank line for --threading {requested}: {rank_line}"
        );
        assert_eq!(
            field("threads"),
            Some("2"),
            "wrong requested thread count on rank line for --threading {requested}: {rank_line}"
        );
        let os_threads: usize = field("os_threads")
            .and_then(|value| value.parse().ok())
            .unwrap_or_else(|| {
                panic!(
                    "missing or non-numeric OS thread count on rank line for --threading {requested}: {rank_line}"
                )
            });
        assert!(
            os_threads > 2,
            "OS thread count {os_threads} does not reflect --threads 2 on rank line for --threading {requested}: {rank_line}"
        );
        assert!(
            stdout
                .lines()
                .any(|line| line.contains(&format!(" {expected} "))),
            "missing effective threading {expected} in report row for --threading {requested}:\n{stdout}"
        );
    }

    // Variant b accepts --threading at the CLI; without the MPI feature it
    // still reports that it needs the feature instead of rejecting the flag.
    #[cfg(not(feature = "mpi"))]
    {
        let b = Command::new(bin)
            .args([
                "--variant",
                "b",
                "--threading",
                "inside-fft",
                "--box",
                "8",
                "--bands",
                "2",
                "--line-counts-only",
            ])
            .output()
            .expect("run bench-fft variant b with threading");
        assert!(!b.status.success());
        let stderr = String::from_utf8_lossy(&b.stderr);
        assert!(
            stderr.contains("variant b requires building with --features mpi"),
            "unexpected stderr:\n{stderr}"
        );
    }
}
