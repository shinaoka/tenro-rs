# `bench/hpsi` — prototype of block H and S (steps 0.11 and 0.12)

Prototype of one block application of the Hamiltonian `H` and overlap `S` with
synthetic projectors on the CPU, checked against a dense matrix, with the
subspace loop and a timed driver. It lives in `bench/`, no crate depends on it,
and it is not part of the workspace.

- Specification book: commit `369a3120b50ec7470970810affe4ab8739ecd029`
  (`SPEC_VERSION`), section *Hamiltonian and density: Applying H and S*.
- `bench/fft` (steps 0.8 and 0.9) is reused for the integer G sphere, the
  synthetic potential and coefficient generators, and the FFT variants (a) and
  (c). This prototype depends on it by path.
- No source code was ported in these steps; the files are new prototypes.

## Step 0.11: local part, projectors and dense comparison

Local part (kinetic plus `V_eff`), synthetic projectors (`P = B† Ψ`,
`H Ψ += B (D P)`, `S Ψ = B (q P)` with `S Ψ += Ψ`, D and q block diagonal in
atoms), block shapes `[G, spinor, band]`, projector chunks, single and double
precision, full sphere and real Γ mode, and comparison with a dense matrix in
`tests/dense.rs`.

## Step 0.12: subspace loop and timed variants

- `src/subspace.rs`: preallocated subspace loop `Gram -> orthonormalize -> eigh
  -> rotate`, double precision and full-sphere mode only. `SubspacePlan` holds
  buffers sized for `max_cols` and views them at the current column count;
  `SubspacePlan::new` visits every column count up to `max_cols` once to fill
  the engine's per-shape plan cache, so changing the subspace size or losing
  rank does not allocate in the loop after construction. That warm-up costs one
  subspace step per column count (measured about 6.4 s for `n_g = 600`,
  `max_cols = 256` on a loaded host). Orthonormalization uses the spectral
  factorization of the overlap Gram; eigenvalues below `rank_tol` (relative to
  the largest eigenvalue, default `1e-12`) are dropped, so a lost rank reduces
  the retained column count instead of producing a singular inverse. A clearly
  negative eigenvalue (below `-max(rank_tol, m * eps)` times the largest
  magnitude, where `m` is the column count) returns
  the typed `SubspaceNegativeOverlap` error instead of being treated as lost
  rank. A single cutoff is used: a nearly dependent column whose Gram
  eigenvalue is just above `rank_tol` is kept and orthonormalized to `O(eps/w)`
  accuracy in the relative eigenvalue `w` (no second pass). Losing all rank
  returns the typed `SubspaceLostRank` error. All contractions and
  factorizations go through `tenferro` / `tenferro-linalg` destination-taking
  entry points. The Gram is a
  plain `X† H X`: a real Γ half-sphere block is not detected and would omit the
  factor `2 Re` and the `G = 0` correction, so the loop must not be used with
  one (see *Still open*).
- `src/timed.rs`: `TimedHpsiPlan` runs the local potential through variant (a)
  or (c) of `bench/fft`, adds the kinetic diagonal, and runs the nonlocal
  projectors through `tenferro` GEMMs. The projector amplitudes `P = B† Ψ` are
  summed over G-sharing ranks inside the timed kernel (in-process simulated
  ranks; real MPI ranks are not wired into this prototype). Timings are split
  into FFT (plus transpose and local FFT), projection (`B† Ψ`, rank sum, `D P`
  and `q P`), back-projection (`B D P` and `B q P`) and rest. The timed plan is
  double precision only (single precision is covered only by the step 0.11
  `HpsiPlan`) and covers scalar spinors in full and real Γ modes; spinor length
  2 stays covered by the step 0.11 dense tests. `TimedConfig::n_threads` sets
  the per-rank thread count for the FFT variant and the back-projection
  contractions (`B D P`/`B q P`), which run on the one `tenferro` engine that
  owns the FFT variant's reserved team. The projection contractions (`B† Ψ` and
  the per-atom `D P`/`q P` blocks), the rank sum and the small elementwise loops
  (kinetic diagonal, scatter/gather, `G = 0` correction) stay on a serial
  engine. The FFT variant and the back-projection share one thread team per
  rank; it is pinned when `nranks == 1` and left unpinned when `nranks > 1`,
  so simulated ranks in one process do not pin their teams onto the same CPUs.
  A second pinned thread pool for the GEMMs shared CPUs with the FFT team and
  stalled both (the `small` and `slab` cases were 5–9x slower with 2–4
  threads), so there is one team per rank. The projection stays serial because
  running it on the shared team alternates contraction partition shapes and
  reallocates the workspace's team barriers per call, which breaks the
  zero-allocation steady state (`tests/timed_alloc.rs`); threading `B† Ψ` is
  left open.
- `src/main.rs` (`bench-hpsi`): timing driver with the three gate cases. The
  presets are provisional until T0.2 stores the gate-case sizes:

  | case | box | G radii | bands | atoms | channels | chunk atoms | mode |
  |---|---|---|---|---|---|---|---|
  | `small` | 24×24×24 | 5.99, 5.99, 5.99 | 8 | 2 | 4 | 1 | full |
  | `slab` | 24×24×48 | 5.99, 5.99, 11.99 | 12 | 8 | 4 | 4 | full |
  | `gamma` | 64×64×64 | 15.99, 15.99, 15.99 | 32 | 64 | 4 | 8 | real Γ |

  The slab uses an ellipsoidal integer-G cutoff with the same physical cutoff
  as the small cell and twice the cell length along the third axis. Every field
  can be overridden on the command line (`--radius R` sets an isotropic sphere,
  `--radii RX,RY,RZ` the ellipsoid). Example:
  `cargo run --manifest-path bench/hpsi/Cargo.toml --bin bench-hpsi -- --case small --variant a --ranks 2 --warmup 1 --iters 2`.
  Each printed part is the median over timed iterations of the maximum over
  ranks, so the parts need not add up to the printed total. The FFT
  load-imbalance wait is included in `fft` but is not printed separately. The
  driver also prints `allocations=`, the maximum over timed iterations of
  the process-wide allocation count during `apply_hs`, including all simulated
  ranks and worker threads. The driver is double precision only.
- `tests/subspace.rs` checks the subspace step against the Rayleigh–Ritz
  identities at changing sizes, with a lost rank, near the rank cutoff, and
  rejects a negative overlap eigenvalue.
- `tests/subspace_alloc.rs` owns a counting global allocator, warms up only at
  the maximum column count, and asserts zero allocations in the subspace loop
  over a sequence of changing sizes and the lost-rank case.
- `tests/timed.rs` compares the timed plan with the dense reference for both
  variants, full, anisotropic and real Γ modes, and 1–3 simulated ranks, and
  checks two-thread plans including real Γ and simulated ranks with threads.
- `tests/timed_alloc.rs` owns a counting global allocator and asserts zero
  allocations in `apply_hs` after warm-up with 1, 2 and 4 threads for both
  variants.

### Still open in step 0.12

- Scope limits: the timed plan and `bench-hpsi` driver are double precision
  only; single precision is covered only by the step 0.11 `HpsiPlan`. The
  subspace loop is double precision and full-sphere only: its Gram is a plain
  `X† H X`, so a real Γ half-sphere block would omit the `2 Re` factor and the
  `G = 0` correction and give a wrong result with no error; real Γ is not
  supported by the subspace loop. `--threads` covers the FFT variants and the
  back-projection contractions (`B D P`/`B q P`), which share the FFT variant's
  thread team; the subspace loop, the projection contractions (`B† Ψ`,
  per-atom `D P`/`q P`) and the elementwise loops stay serial.
- Gamma projector timing uses complex GEMMs, not the planned real-GEMM packing
  of the real Γ layout; variants (a) and (c) already do the two-bands-per-FFT
  packing.
- The reference-machine timing against SIRIUS for the small cell, the slab and
  the large Γ cell waits for T0.2 (the gate-case sizes and SIRIUS timing
  driver) and the reference-machine measurement; `bench-hpsi` prints the part
  breakdown that is to be compared.
- Step 0.10 has not selected the two best FFT variants yet. The timed plan
  supports variants (a) and (c); variant (b) (pencil-rs/MPI) is not wired into
  this prototype, and the simulated-rank reduction is not a real MPI timing.

## Operations outside tenferro

The contractions (`B† Ψ`, `D P`, `q P`, back-projections `B X`, subspace Gram
and rotation) go through `tenferro` `dot_general`; the eigensolver and
orthonormalization factorizations go through `tenferro-linalg`; the 3D FFTs go
through `tenferro-fft` (directly in step 0.11 and through `bench/fft` variants
in step 0.12). The following operations are written outside tenferro:

| Operation | Reason |
|---|---|
| Kinetic diagonal scaling `h[G] = 0.5 |k+G|^2 ψ[G]` | Elementwise diagonal, no contraction or factorization. |
| Scatter/gather between the sphere and the FFT box, and the real-space potential multiplication | Layout permutation and pointwise multiplication; no contraction. In step 0.12 this is inside the `bench/fft` variant plans. |
| Real Γ half-sphere reconstruction (partner conjugation) and the G = 0 correction to the projector inner product | Elementwise pairing and a rank-1 correction; the real-GEMM packing of the performance layout is left to a later step. |
| Subspace rank selection, elementwise `U diag(w^-1/2)` scaling, zero padding with the sentinel diagonal and copying into preallocated buffers | Diagonal scaling and column selection, not a contraction or factorization; the factorizations themselves are `tenferro-linalg` `eigh_into`. |
| Synthetic geometry, potentials, projectors, wavefunctions | Test inputs, not a kernel. |
| Simulated multi-rank complex sum reduction | Test communicator of the prototype; real MPI reductions belong to the plane-wave communicator steps. |
| Timing instrumentation and dense reference matrix construction/multiplication | Prototype driver and test reference only, scalar loops like `bench/fft/src/reference.rs`. |
