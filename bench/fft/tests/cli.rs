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
