# `bench/fft` — wavefunction FFT benchmark (steps 0.8–0.10)

Wavefunction 3D FFT benchmark for the local-potential round trip
`G sphere -> box -> multiply by real V(r) -> sphere`, starting and ending in
the common G-distributed layout of GEMM, for variants (a), (b) and (c), full
spheres and real-Γ half spheres. It lives in `bench/`, no workspace crate
depends on it (`bench/hpsi` uses it as a path dependency), and it is not part
of the workspace.

- Specification book: commit `0deab0f02ca6e5bee86a3c7ac820f39708f6acc1`
  (`SPEC_VERSION`).
- No source code was ported in these steps; the files are new prototypes.

All three variants match the independent dense G-space reference within
`1e-12` in the tests (`tests/variant_a.rs`, `tests/variant_c.rs`,
`tests/mpi_variant_b.rs`, `tests/fftw_variant_a.rs`). The active 1D line counts
per axis are computed exactly from the integer sphere (`GSphere::line_counts`)
and audited in the tests; the timing output reports the transpose separately
from the local FFT (`transp_med_ms`, `fft_tr_med_ms`).

## Step 0.10: threading measurements (48³ and 96³)

### Machine and software

- Machine: `evo2` (`EVO-X2`, 16 CPUs visible to the job, `nproc=16`), Slurm
  allocation chain 9541–9565, all jobs `COMPLETED` with `rc=0`.
- Clock state: performance governor, boost off, 3.0 GHz cap.
- `tenro-rs` commit `32be8bd5e2d37ff3d89cd56d315f2d8103d2340f`.
- Harness: `tensor4all/tenferro-benchmark` commit
  `538231afa961d4e817b006707a1ffe4fc72caad0`.
- FFT backend: `backend=rustfft` (RustFFT via `tenferro-fft`; FFTW not used).
- Binary SHA-256 `a9ca780a69f5b2b83628f5f2df0b634f012300b07a4cb66a815452270595a478`.
- Compiler: `rustc` 1.100.1 (20ddd0171 2026-11-25), `cargo` 1.100.1
  (3acc79c0c 2026-11-05).
- Dependency versions recorded in `bench/fft/Cargo.lock` at that commit:
  `tenferro-cpu` 0.19.0, `tenferro-fft` 0.19.0, `tenferro-tensor` 0.19.0,
  `pencil-array` and `pencil-fft` 0.1.0 at `pencil-rs` rev
  `be9dd36df29a22c35e19bc916a1289044abe0457`.

### Measurements

The table lists the accepted 48³ and 96³ rows. `b` is variant (b), the full
box with pencil-rs; `c` is variant (c), sphere columns only with one exchange.
The cell names carry the threading mode: `ob` is over-bands and `if` is
inside-fft. Variant (b) was measured only in over-bands mode and variant (c)
only in inside-fft mode, so their difference is not an isolated threading
effect; the variants also use different line skipping, `--skip none` for (b)
and `--skip first-two-axes` for (c). `r1t16` is 1 rank × 16 threads, `r1t4`
is 1 rank × 4 threads, `r4t4-bound` is 4 ranks × 4 threads with rank binding,
and `t1` is one thread. Only the two `r4t4-bound` rows are pinned; the ten
one-rank rows and both long diagnostic rows (`diag-...-long`) have rank
binding off (`bind=none`). All rows use 16 bands on the full sphere with 2
warm-up and 5 timed iterations; the long rows use 20 warm-up + 500 timed
iterations (r1t16) and 2 + 100 (t1).

| cell | slurm job | total ms | total range ms | fft ms | transpose ms | imbalance ms | MHz |
|---|---:|---:|---:|---:|---:|---:|---:|
| b48-ob-r1t16 | 9542 | 11.668 | 11.639..11.919 | 3.372 | 4.344 | 0.001 | 2000.0 |
| b48-ob-t1 | 9543 | 57.078 | 56.850..57.381 | 48.251 | 4.202 | 0.001 | 2000.0 |
| c48-if-r1t16 | 9544 | 11.376 | 11.344..11.493 | 9.827 | 1.532 | 0.002 | 2000.0 |
| c48-if-t1 | 9545 | 34.107 | 34.005..34.128 | 33.037 | 1.064 | 0.002 | 2000.0 |
| b96-ob-r1t16 | 9546 | 107.730 | 107.374..107.860 | 37.904 | 37.285 | 0.001 | 2966.5 |
| b96-ob-t1 | 9547 | 548.628 | 548.210..548.792 | 477.843 | 38.438 | 0.001 | 2000.0 |
| c96-if-r1t16 | 9548 | 82.029 | 81.194..82.270 | 71.347 | 10.671 | 0.003 | 2955.4 |
| c96-if-t1 | 9549 | 295.817 | 295.666..295.929 | 285.356 | 10.436 | 0.004 | 2000.0 |
| b96-ob-r1t4 | 9558 | 230.051 | 229.221..230.315 | 158.551 | 38.231 | 0.001 | 2000.0 |
| b96-ob-r4t4-bound | 9560 | 86.145 | 85.252..90.904 | 30.579 | 27.722 | 0.523 | 2981.1 |
| c96-if-r1t4 | 9561 | 122.959 | 122.671..123.308 | 112.291 | 10.680 | 0.006 | 2000.0 |
| c96-if-r4t4-bound | 9563 | 31.437 | 31.302..31.925 | 25.708 | 5.821 | 0.927 | 2961.5 |
| diag-b48-r1t16-long | 9564 | 11.703 | 11.556..12.447 | 3.371 | 4.336 | 0.001 | 2989.2 |
| diag-b48-t1-long | 9565 | 56.541 | 55.668..57.276 | 47.736 | 4.193 | 0.001 | 2000.0 |

For the variant (b) rows, `fft ms` + `transpose ms` falls short of the total
because of the internal transpose (`fft_tr_med_ms`): at b48-ob-r1t16 they sum
to 7.716 of 11.668 ms, and `fft_tr_med_ms` is 3.957 ms.

The MHz column is the median over all 16 CPUs, not the clock at which the
running threads executed; when most CPUs are idle the median lands on the idle
value (2000.0). Busy-core medians for these rows were 2973.6–2998.8 MHz, so
rows with 2000.0 are not running at half speed.

Each cell was run once, so these are single-run medians over the timed
iterations, with the range column giving the min–max over those iterations,
not per-cell error bars across runs. The 48³ r1t16 ranges do not overlap
(c 11.344–11.493 ms, b 11.639–11.919 ms), supporting the variant (c)
recommendation. The only repeat evidence for 48³ is the two diagnostic rows:
b48 r1t16 11.668 vs 11.703 ms (+0.3 %) and b48 t1 57.078 vs 56.541 ms
(−0.9 %). All 14 listed rows agree with the earlier run at `735e75d2` within
9 % (largest difference +8.7 %, c48-if-t1; both r4t4-bound rows differ by
−0.3 %).

### 192³ cache-set rows (job 10395)

- Machine: `evo2` (`EVO-X2`, AMD Ryzen AI MAX+ 395), Slurm `perf --exclusive`,
  job 10395 `B-p73.8-cache-sets` COMPLETED 0:0, allocated CPUs 0-15 (16 CPUs,
  SMT off, mask 0-15), `nproc 16`, nice 26000, 2027-01-01
  00:47:21–00:49:10 JST (1m49s). Governor `performance`, boost off,
  `scaling_max` 3000 MHz; per-cell median MHz 2963.2–2988.3 over all 20
  cells.
- Software: the baseline commit is `tenro-rs`
  `393c6657e9db2f30c1d8fed97ef5ce08b3aa587a`; the job 10395 binary has
  SHA-256 `9a775d7b...836461`. The `bench/fft/Cargo.lock` at `393c6657` pins
  crates.io `tenferro-fft` 0.19.0, which is **before** tenferro-sci-rs#396
  (merged 2026-12-30T21:21:36Z, `019dd28e`), as well as `tenferro-cpu`
  0.19.0, `tenferro-tensor` 0.19.0, `pencil-array` and `pencil-fft` 0.1.0 at
  `pencil-rs` rev `be9dd36df29a22c35e19bc916a1289044abe0457`, and RustFFT
  6.4.1. The actual job 10395 binary used a `tenferro-fft` build with
  tenferro-sci-rs#396 merged (exact rev not relayed), so 10395 cannot be
  reproduced from the unmodified `Cargo.lock` at `393c6657`.
- Settings: bands=8, ranks=1, threads=16, warmup=1, iters=7; all 20 cells
  rc=0. `L2` = `l2_cache_req_stat.ic_dc_miss_in_l2`. Variant `b` = skip `none`
  / threading `over-bands`; variant `c` = skip `first-two-axes` / threading
  `inside-fft`. `off` = default, `on` = `GLIBC_TUNABLES=glibc.malloc.hugetlb=1`.
  The table below carries the medians. The per-iteration spread of these 20
  cells was not part of the relayed table and is not committed here; it is
  in `~/work/p73.8-cache-sets/{rows,summary}.tsv` on `evo2`.

#### 192³ (n=192), nx=192/194/200

| variant | nx | huge pages | L2 misses | wall s | bench total ms | FFT median ms | MHz med |
|---|---:|---|---:|---:|---:|---:|---:|
| b | 192 | off | 1,784,569,343 | 7 | 587.5 | 329.0 | 2978.2 |
| b | 192 | on | 6,680,166,538 | 9 | 833.3 | 571.9 | 2969.5 |
| b | 194 | off | 535,654,790 | 7 | 543.3 | 287.7 | 2974.8 |
| b | 194 | on | 557,727,152 | 7 | 543.9 | 289.8 | 2978.3 |
| b | 200 | off | 1,447,915,699 | 6 | 578.9 | 317.8 | 2977.9 |
| b | 200 | on | 1,642,957,922 | 7 | 575.2 | 315.0 | 2978.5 |
| c | 192 | off | 1,708,643,727 | 4 | 264.8 | 204.3 | 2970.2 |
| c | 192 | on | 16,274,151,813 | 9 | 1035.0 | 974.1 | 2964.9 |
| c | 194 | off | 306,602,526 | 4 | 205.6 | 147.4 | 2966.8 |
| c | 194 | on | 268,783,978 | 3 | 205.5 | 146.4 | 2981.3 |
| c | 200 | off | 568,248,069 | 3 | 244.2 | 180.0 | 2975.5 |
| c | 200 | on | 1,128,341,589 | 4 | 260.2 | 196.0 | 2969.6 |

#### Controls: 189³ and 200³

| variant | nx | huge pages | L2 misses | wall s | bench total ms | FFT median ms | MHz med |
|---|---:|---|---:|---:|---:|---:|---:|
| b | 189 | off | 681,760,522 | 5 | 476.8 | 234.6 | 2982.4 |
| b | 189 | on | 662,307,057 | 5 | 470.3 | 229.2 | 2984.8 |
| b | 200 | off | 650,306,307 | 7 | 550.4 | 258.1 | 2988.3 |
| b | 200 | on | 604,528,012 | 6 | 545.0 | 255.9 | 2985.7 |
| c | 189 | off | 382,116,269 | 4 | 198.2 | 142.3 | 2963.2 |
| c | 189 | on | 361,709,057 | 3 | 195.9 | 139.6 | 2967.2 |
| c | 200 | off | 365,903,243 | 3 | 218.3 | 147.6 | 2983.5 |
| c | 200 | on | 308,233,603 | 3 | 219.7 | 150.4 | 2979.6 |

At default (huge pages off), nx=192 vs nx=194 has 3.3× (b) and 5.6× (c) the
L2 misses. With huge pages nx=192 blows up: b 6.68e9 misses, 9 s vs 7 s; c
16.27e9 misses, 9 s vs 4 s, FFT 974 vs 204 ms. nx=194 is huge-page-insensitive;
nx=200 is in between and never reaches the 192 cliff; 189 is clean. The
remaining cliff at nx=192 is the box length, not `tenferro-fft`'s cube path (the
tenferro-sci-rs#396 cache-set fix is already in this binary).

### Recommendation

- Small cell (48³): variant (c) is the faster choice. At 1 thread the lead is
  clear (34.107 vs 57.078 ms). At r1t16 it is a small lead: 11.376 vs
  11.668 ms (2.5 %), smaller than the 9 % run-to-run agreement quoted above;
  variant (c) also led at `735e75d2` (11.326 vs 11.771 ms).
- Many ranks (96³): on this node, variant (c) is faster in every listed
  cell. At 16 threads, 4 bound ranks × 4 threads beats 1 rank × 16 threads
  for both variants: c96-if-r4t4-bound 31.437 ms vs c96-if-r1t16 82.029 ms;
  b96-ob-r4t4-bound 86.145 ms vs b96-ob-r1t16 107.730 ms. Variant (c) also
  beats variant (b) in every listed cell, including r1t4 (122.959 vs
  230.051 ms).
- Large cells (192³ and beyond): the box length is the parameter. For a box
  whose length hits the 192-type cache-set conflict (nx=192 here), pad the
  leading dimension to an even length such as 194 (194 is clean and
  huge-page-insensitive; 200 is in between), or avoid such box lengths (189,
  194, 200 are fine). Do not rely on huge pages for nx=192: they make it much
  worse. The layout decision itself was made in #61; in these 16-thread rows
  variant (c) is faster than (b), with the threading/skip difference noted
  above.
