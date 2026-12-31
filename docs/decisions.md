# Decisions

Status: **decided** (by the maintainer), **proposed** (the working assumption; can still be changed), **open**.

| # | Topic | Status | Content |
|---|---|---|---|
| 1 | Name | decided | `tenro` |
| 2 | Goal | decided (2026-12-30, owner) | Fast accurate calculations for two uses: many cells of 32 to 128 atoms, and large cells (defects, interfaces) up to about 1,000 atoms, with a design that holds to 4,000; QE-comparable numbers |
| 3 | One formulation | decided | PAW, ultrasoft and norm-conserving data go through the same equations and the same code path; missing terms are absent, not zero-filled |
| 4 | QE compatibility | decided | UPF datasets, comparable numbers, a subset of `pw.x` input, files for downstream tools |
| 5 | Hardware order | decided (changed 2026-12-30, owner) | First CPU on several nodes, then one GPU, then several GPUs. Several GPUs are a regular target (sizes L and XL), no longer only "if needed" |
| 6 | Speed | decided | Must not be traded away; gates in [performance.md](performance.md) |
| 7 | Use of SIRIUS | proposed | Port functions and kernels, not the module structure |
| 8 | Repository | decided | One workspace; crates may be split off later |
| 9 | Crates | proposed | The seven of [architecture.md](architecture.md) |
| 10 | Book and repository | decided | The book holds the formulation; this repository holds the implementation |
| 11 | Spin | proposed | Data shapes allow two-component states from the start; collinear spin is implemented first, spin–orbit coupling later |
| 12 | First dataset format | proposed | UPF only in the first version; PAW-XML and psp8 later, with the place for the second PAW convention prepared |
| 13 | First version | proposed | SCF, forces, stress, relaxation, bands, Wannier90 interface (decision 18); no hybrids, DFT+U or linear response |
| 14 | Layout and FFT of wavefunctions | decided (2026-12-30: distribution; 2026-12-31: shapes and local parameters) | Permanent process grid G × bands inside each k group, both dimensions from the first distributed version ([performance.md](performance.md#process-grid-of-a-k-group)). FFT inside a column: variant (a), whole FFTs of whole bands, one thread team over the bands; variant (b) stays the dense-grid FFT and the fallback for ranks in a column exceeding bands; variant (c) stays the candidate for more ranks than bands. The grid shape (P_G, P_b) is a run parameter; its default comes from the model of step 0.14 and is validated on several nodes. |
| 15 | Reference hardware | open | CPU machine for the gates; NVIDIA GPU for the second stage |
| 16 | Dataset files in tests | open | pslibrary is GPL-2.0; files are fetched, not committed |
| 17 | Device kernels | open | tenferro extension points or own CUDA code; decided with the GPU prototype |
| 18 | Wannier interface | decided (2026-12-29, owner) | `tenro-rs` reads `seedname.nnkp` and writes `seedname.mmn`, `seedname.amn` and `seedname.eig`; an unmodified `wannier90.x` does the rest. The Rust solver already in `tenro-wannier` stays as a tested, independent option (not needed for the complete run), with no new features until there is a question of its own to study, such as another algorithm or speed. Wannier90's library mode is a later option, not the first step: a later binding would use an LGPL version, linked dynamically, as an optional feature. |
| 19 | Target sizes | decided (2026-12-30, owner); limits open | Five sizes from 32 to 4,096 atoms with bands, k points, nodes and priorities ([performance.md](performance.md#target-sizes)). Open: the limits for a usable rank count (memory per node, time per SCF step, parallel efficiency) |
| 20 | Eigensolver of stage 2 | decided (2026-12-30, owner) | Block Davidson only. Chebyshev later, as another solver; no S⁻¹ and no spectral bounds in the first interface ([architecture.md](architecture.md#eigensolver-and-distributed-products)) |
| 21 | Distributed matrix products and dense solve | decided (2026-12-30, owner) | dlinalg-rs owns AB, AᴴB and the dense eigenproblem; `tenro-planewave` owns ownership maps, Γ conventions and the adapter. No second distributed GEMM here and no full change of the wavefunctions to one column of ranks for each orthogonalization. Start with the panel products that exist; the COSMA schedule ([dlinalg-rs#44](https://github.com/tensor4all/dlinalg-rs/issues/44)) is chosen explicitly once it exists, and nothing waits for it |
| 22 | Projectors | decided (2026-12-30, owner) | One interface that delivers chunks by atom ranges. First stored; generation on demand later behind the same interface. A run that does not fit its memory budget fails before it allocates |
| 23 | Preconditioner of the SCF | decided (2026-12-30, owner) | A replaceable step, separate from the mixing of the history. Stage 3 starts with none and Kerker. A preconditioner from the local density of states is decided with metal, insulator and metal–vacuum test cases; stage 2 does not depend on it |
