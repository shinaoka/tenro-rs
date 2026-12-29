# `bench/fft` — wavefunction FFT benchmark (steps 0.8–0.10)

Wavefunction 3D FFT benchmark for the local-potential round trip
`G sphere -> box -> multiply by real V(r) -> sphere`, starting and ending in
the common G-distributed layout of GEMM, for variants (a), (b) and (c), full
spheres and real-Γ half spheres. It lives in `bench/`, no crate depends on it,
and it is not part of the workspace.

- Specification book: commit `0deab0f02ca6e5bee86a3c7ac820f39708f6acc1`
  (`SPEC_VERSION`).
- No source code was ported in these steps; the files are new prototypes.

## Step 0.10: threading measurements (48³ and 96³)

### Machine and software

- Machine: `evo2` (`EVO-X2`, 16 CPUs visible to the job, `nproc=16`), Slurm
  allocation chain 9541–9565, all jobs `COMPLETED` with `rc=0`.
- `tenro-rs` commit `32be8bd5e2d37ff3d89cd56d315f2d8103d2340f`.
- Harness commit `538231afa961d4e817b006707a1ffe4fc72caad0`.
- Binary SHA-256 `a9ca780a69f5b2b83628f5f2df0b634f012300b07a4cb66a815452270595a478`.
- Dependency versions recorded in `bench/fft/Cargo.lock` at that commit:
  `tenferro-cpu` 0.19.0, `tenferro-fft` 0.19.0, `tenferro-tensor` 0.19.0,
  `pencil-array` and `pencil-fft` 0.1.0 at `pencil-rs` rev
  `be9dd36df29a22c35e19bc916a1289044abe0457`. The `rustc` version used for
  the binary is not recorded in the repository (`rust-version = "1.96"` in
  `bench/fft/Cargo.toml` is only the MSRV).

### Measurements

Only the bound rows are listed. `b` is the over-bands variant and `c` the
inside-fft variant; `r1t16` is 1 rank × 16 threads, `r1t4` is 1 rank × 4
threads, `r4t4-bound` is 4 ranks × 4 threads with rank binding, and `t1` is
one thread. The `diag-...-long` rows are the long diagnostic rows.

| cell | slurm job | total ms | fft ms | transpose ms | imbalance ms | MHz |
|---|---:|---:|---:|---:|---:|---:|
| b48-ob-r1t16 | 9542 | 11.668 | 3.372 | 4.344 | 0.001 | 2000.0 |
| b48-ob-t1 | 9543 | 57.078 | 48.251 | 4.202 | 0.001 | 2000.0 |
| c48-if-r1t16 | 9544 | 11.376 | 9.827 | 1.532 | 0.002 | 2000.0 |
| c48-if-t1 | 9545 | 34.107 | 33.037 | 1.064 | 0.002 | 2000.0 |
| b96-ob-r1t16 | 9546 | 107.730 | 37.904 | 37.285 | 0.001 | 2966.5 |
| b96-ob-t1 | 9547 | 548.628 | 477.843 | 38.438 | 0.001 | 2000.0 |
| c96-if-r1t16 | 9548 | 82.029 | 71.347 | 10.671 | 0.003 | 2955.4 |
| c96-if-t1 | 9549 | 295.817 | 285.356 | 10.436 | 0.004 | 2000.0 |
| b96-ob-r1t4 | 9558 | 230.051 | 158.551 | 38.231 | 0.001 | 2000.0 |
| b96-ob-r4t4-bound | 9560 | 86.145 | 30.579 | 27.722 | 0.523 | 2981.1 |
| c96-if-r1t4 | 9561 | 122.959 | 112.291 | 10.680 | 0.006 | 2000.0 |
| c96-if-r4t4-bound | 9563 | 31.437 | 25.708 | 5.821 | 0.927 | 2961.5 |
| diag-b48-r1t16-long | 9564 | 11.703 | 3.371 | 4.336 | 0.001 | 2989.2 |
| diag-b48-t1-long | 9565 | 56.541 | 47.736 | 4.193 | 0.001 | 2000.0 |

The 192³ cells are pending a repeat with more iterations and will be added
separately.

The MHz column is not the clock at which the running threads executed: 2000.0
is the median over idle cores (the CPU's nominal/idle clock), while busy cores
measured about 2955–2990 MHz. Rows with 2000.0 are therefore not running at
half speed.

Each cell was run once, so these are single-run medians over the timed
iterations, not per-cell error bars. The only repeat evidence for 48³ is the
two diagnostic rows: b48 r1t16 11.668 vs 11.703 ms (+0.3 %) and b48 t1 57.078
vs 56.541 ms (−0.9 %). The owner judged the 48³/96³ bound, one-rank and long
rows consistent with the earlier run at `735e75d2` within 9 %.

### Recommendation

- Small cell (48³): the inside-fft variant (c) is faster at 1 thread
  (34.107 vs 57.078 ms) and at r1t16 (11.376 vs 11.668 ms).
- Many ranks (96³): thread/rank binding matters. For c96, r4t4-bound is
  31.437 ms vs 37.637 ms unbound vs 122.959 ms at r1t4; for b96, r4t4-bound
  is 86.145 ms vs 115.146 ms unbound vs 230.051 ms at r1t4. Variant c beats
  variant b in every bound cell.
