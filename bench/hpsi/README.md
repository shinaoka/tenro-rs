# `bench/hpsi` — prototype of block H and S (steps 0.11 and 0.12)

Prototype of one block application of the Hamiltonian `H` and overlap `S` with
synthetic projectors on the CPU, checked against a dense matrix, with the
subspace loop and a timed driver. It lives in `bench/`, no crate depends on it,
and it is not part of the workspace.

- Specification book: commit `0deab0f02ca6e5bee86a3c7ac820f39708f6acc1`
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
  -> rotate`. `SubspacePlan` holds buffers sized for `max_cols` and views them
  at the current column count, so changing the subspace size does not
  reallocate. Orthonormalization uses the spectral factorization of the overlap
  Gram; eigenvalues below `rank_tol` (relative to the largest eigenvalue,
  default `1e-12`) are dropped, so a lost rank reduces the retained column
  count instead of producing a singular inverse. Losing all rank returns the
  typed `SubspaceLostRank` error. All contractions and factorizations go through
  `tenferro` / `tenferro-linalg` destination-taking entry points.
- `src/timed.rs`: `TimedHpsiPlan` runs the local potential through variant (a)
  or (c) of `bench/fft`, adds the kinetic diagonal, and runs the nonlocal
  projectors through `tenferro` GEMMs. The projector amplitudes `P = B† Ψ` are
  summed over G-sharing ranks inside the timed kernel (in-process simulated
  ranks; real MPI ranks are not wired into this prototype). Timings are split
  into FFT (plus transpose and local FFT), projection (`B† Ψ`, rank sum, `D P`
  and `q P`), back-projection (`B D P` and `B q P`) and rest. The timed plan
  covers scalar spinors in full and real Γ modes; spinor length 2 stays covered
  by the step 0.11 dense tests.
- `src/main.rs` (`bench-hpsi`): timing driver with the three gate cases. The
  presets are provisional until T0.2 stores the gate-case sizes:

  | case | box | radius | bands | atoms | channels | chunk atoms | mode |
  |---|---|---|---|---|---|---|---|
  | `small` | 24×24×24 | 5.99 | 8 | 2 | 4 | 1 | full |
  | `slab` | 24×24×48 | 5.99 | 12 | 8 | 4 | 4 | full |
  | `gamma` | 64×64×64 | 15.99 | 32 | 64 | 4 | 8 | real Γ |

  Every field can be overridden on the command line. Example:
  `cargo run --manifest-path bench/hpsi/Cargo.toml --bin bench-hpsi -- --case small --variant a --ranks 2 --warmup 1 --iters 2`.
- `tests/subspace.rs` checks the subspace step against the Rayleigh–Ritz
  identities at changing sizes and with a lost rank.
- `tests/subspace_alloc.rs` owns a counting global allocator and asserts zero
  allocations in the subspace loop after warm-up over a sequence of changing
  sizes and the lost-rank case.
- `tests/timed.rs` compares the timed plan with the dense reference for both
  variants, full and real Γ modes, and 1–3 simulated ranks.

### Still open in step 0.12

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
| Subspace rank selection, elementwise `U diag(w^-1/2)` scaling and copying into preallocated buffers | Diagonal scaling and column selection, not a contraction or factorization; the factorizations themselves are `tenferro-linalg` `eigh_into`. |
| Synthetic geometry, potentials, projectors, wavefunctions | Test inputs, not a kernel. |
| Simulated multi-rank complex sum reduction | Test communicator of the prototype; real MPI reductions belong to the plane-wave communicator steps. |
| Timing instrumentation and dense reference matrix construction/multiplication | Prototype driver and test reference only, scalar loops like `bench/fft/src/reference.rs`. |
