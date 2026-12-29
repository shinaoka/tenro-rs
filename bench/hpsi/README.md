# `bench/hpsi` — prototype of block H and S (step 0.11)

Prototype of one block application of the Hamiltonian `H` and overlap `S` with
synthetic projectors on the CPU, checked against a dense matrix. It lives in
`bench/`, no crate depends on it, and it is not part of the workspace.

- Specification book: commit `0deab0f02ca6e5bee86a3c7ac820f39708f6acc1`
  (`SPEC_VERSION`), section *Hamiltonian and density: Applying H and S*.
- `bench/fft` (step 0.8) is reused for the integer G sphere, the synthetic
  potential and coefficient generators. This prototype depends on it by path.
- Scope of step 0.11: local part (kinetic plus `V_eff`), synthetic projectors
  (`P = B† Ψ`, `H Ψ += B (D P)`, `S Ψ = Ψ + B (q P)`, D and q block diagonal in
  atoms), block shapes `[G, spinor, band]`, projector chunks, single and double
  precision, full sphere and real Γ mode, and comparison with a dense matrix.
- Deferred to step 0.12: timing, the two best FFT variants of step 0.10, the
  three reference sizes against SIRIUS, the subspace loop with an allocation
  count, and the multi-rank sum of the projector amplitudes. Also deferred:
  the real-GEMM packing and two-bands-per-complex-FFT packing of the real Γ
  layout in `docs/performance.md` (this prototype uses complex GEMMs with the
  `G = 0` correction and one complex FFT round trip per band).

## Operations outside tenferro

The contractions (`B† Ψ`, `D P`, `q P`, back-projections `B X`) go through
`tenferro` `dot_general`; the 3D FFTs go through `tenferro-fft` on a
`tenferro-cpu` engine. The following operations are written outside tenferro:

| Operation | Reason |
|---|---|
| Kinetic diagonal scaling `h[G] = 0.5 |k+G|^2 ψ[G]` | Elementwise diagonal, no contraction or factorization. |
| Scatter/gather between the sphere and the FFT box, and the real-space potential multiplication | Layout permutation and pointwise multiplication; no contraction. |
| Real Γ half-sphere reconstruction (partner conjugation) and the G = 0 correction to the projector inner product | Elementwise pairing and a rank-1 correction; the real-GEMM packing of the performance layout is left to the timed step 0.12. |
| Synthetic geometry, potentials, projectors, wavefunctions | Test inputs, not a kernel. |
| Dense reference matrix construction and multiplication | Test reference only, scalar loops like `bench/fft/src/reference.rs`. |
