# Implementation plan

[plan.md](plan.md) says **what** each task must reach. This document says **how** the work is done: the steps, their order, what can run in
parallel, and what must be shown before the next stage starts. If the two differ, the acceptance criteria of `plan.md` hold.

## Rules for all stages

- **One step is one pull request**, with its tests. The steps are listed below; `a → b` means that b needs a. Steps in different lanes do not
  touch the same module and can be written at the same time.
- A step is merged only with green CI. A task is closed when the last of its steps is merged and every criterion of its issue is checked.
- **Something runs early.** Stage 2 first builds a thin path through all modules (norm-conserving silicon, one rank) and then widens it. Mistakes
  in the interfaces show there, before ultrasoft, PAW and MPI code depends on them.
- **Reference first.** The values a step is compared with are stored before the step is written, by the scripts of T0.2.
- If a criterion turns out to be impossible or wrong, the implementer stops, reports it in the issue, and the document is corrected first. It
  is not weakened silently.
- **Review by stage** (instead of further reviews of the whole design):
  1. before a stage starts, its task issues are written or updated and reviewed by an AI of another provider, together with the code that exists;
  2. at the end of the stage, the code of the stage is reviewed against its gate in the same way;
  3. the maintainer decides about the next stage.
- Prototypes and benchmarks live in `bench/`, outside the seven crates. No crate depends on them.

## Overview

| Stage | Result that can be shown | Can start when |
|---|---|---|
| 0 | measured layout decision | now; the final measurements need the reference machine (decision 15) |
| 1 | four libraries without MPI, usable alone | after T0.1, in parallel with stage 0 |
| 2 | silicon SCF with norm-conserving data on one rank; then all kernels with augmentation, MPI and on-site terms | step 0.13 approved, T1.1–T1.4 merged; the MPI steps after 0.14 |
| 3 | QE-comparable energies, forces, stress and relaxation for NC, ultrasoft and PAW | gate of stage 2 |
| 4 | complete run from an input file through SCF, `nscf`, `seedname.mmn`/`.amn`/`.eig` (from `seedname.nnkp`) and unmodified `wannier90.x` to interpolated bands from its `hr.dat` (existing Rust solver stays a tested, independent option) | T3.3, T3.6; T1.5 merged |
| 5 | the same SCF on one GPU | the prototype T5.0 after T0.4; T5.1 after stage 2; the rest after T3.4 |

## Stage 0: foundation

| Step | Task | Content |
|---|---|---|
| 0.1 | T0.1 | workspace, lints, profiles, CI per crate |
| 0.2 | T0.1 | script for the dependency table and licences, with its failing examples; MPI job |
| 0.3 | T0.6 | manifest, download script, helper that finds the cache |
| 0.4 | T0.6 | table from calculations to datasets, including an LDA norm-conserving silicon file **without** core correction for part 2a |
| 0.5 | T0.2 | build scripts for SIRIUS and QE at pinned versions; every combination of the table is started once in both |
| 0.6 | T0.2 | driver that writes the component values of SIRIUS; storage format with a small reader in Rust; for the gate of stage 2 a record of **one SCF step**: input density and occupation matrices of the same iteration, settings, D, eigenvalues, occupations, output density and matrices |
| 0.7 | T0.2 | remaining inputs, isolated atoms, energies of the gate cases in both programs; the scripts for timings and memory are kept, the timings themselves are made in step 3.6 |
| 0.8 | T0.3 | `bench/fft`: common start and end layout, variant (a), exact count of lines |
| 0.9 | T0.3 | variants (b) and (c), half spheres at Γ |
| 0.10 | T0.3 | measurements on the reference machine, recommendation |
| 0.11 | T0.4 | `bench/hpsi`: local part, projectors, comparison with a dense matrix |
| 0.12 | T0.4 | subspace loop with a count of allocations; the two best variants of 0.10 in H and S for the small cell, the slab and the large Γ cell; timing against SIRIUS |
| 0.13 | T0.5 | local parameters (FFT variant inside a column, threads, batches); block and interfaces with explicit G and band ownership; final signatures and task issues of part 2a |
| 0.14 | T0.5 | model of the process grid: a complete Davidson step with restarts and locking, the density and the eigenproblem, for several shapes including G only and bands only. For each communicator: number of messages, bytes of the critical rank, inside a node and on the network, and how often. Peak memory per rank and node from the padded parts and all k points held at the same time, compared with a stated capacity: basis blocks, projectors and P, potential copies, FFT and panel buffers, fields and mixer, tiles, eigensolver workspace. Cases: the five target sizes of decision 19, first M, L and XL; for XXL the projectors in chunks or a column over several nodes. Products are priced with the schedule of the calls that are used (`gemm_adjoint_left`, `gemm`), including the change of the band division before and after them, the transfers to and from the solver grid and all buffers that are live together. Result: a provisional default shape and the memory risks |

Order: 0.1 → 0.2 → 0.3 → 0.4 → 0.5 → 0.6 → 0.7; 0.2 → 0.8 → 0.9 → 0.10; 0.8 → 0.11 → 0.12; 0.6 and 0.10 → 0.12; 0.10 and 0.12 → 0.13; 0.10 → 0.14 → 2b.7.
Steps 0.10 and the timing of 0.12 wait for the reference machine; everything else can be written and tested on any machine.

**Gate for part 2a** (one rank). Step 0.13 closed with numbers for one node; the time of H and S meets the target of `performance.md`. If it does
not, the gate is not passed; the maintainer can go on with a recorded exception that names the reason and the remedy. The maintainer decides whether to go on.

**Several nodes.** No machine with several nodes is available until mid-January 2027. The implementation does not wait for it: the MPI steps of part 2b need only the model of 0.14 and are tested on one host. Step 2b.16 is required before multi-node scaling is claimed or the default shape is fixed.

## Stage 1: independent libraries

Four lanes, one per crate. They start when T0.1 is closed (steps 0.1 and 0.2).

| Step | Task | Content |
|---|---|---|
| A1 | T1.1 | radial grid, integration, splines |
| A2 | T1.1 | harmonics with gradients, rotations, Gaunt coefficients, angular grids |
| A3 | T1.1 | Bessel transforms with tables and derivatives; Q(G) and Q(b) kernels |
| A4 | T1.2 | `Species` and synthetic datasets in code |
| A5 | T1.2 | UPF reader with typed errors (needs 0.3) |
| A6 | T1.2 | checks by dataset kind on the whole test set |
| B1 | T1.3 | cell, k meshes, kinds of k lists |
| B2 | T1.3 | Ewald energy, forces, stress |
| B3 | T1.3 | symmetry from moyo: operations, atom maps, magnetic subgroup, reduction of k |
| B4 | T1.3 | action on G vectors, symmetrization of vectors and tensors |
| C1 | T1.4 | occupations, entropy, chemical potential |
| C2 | T1.4 | Anderson mixing, saved state |
| D1 | T1.5 | b vectors, spread and gradient, Wannier90 files (`.nnkp`, `.mmn`, `.amn`, `.eig`) |
| D2 | T1.5 | localization of isolated bands; tight-binding test model (existing Rust solver option) |
| D3 | T1.5 | disentanglement with windows and with given sets (existing Rust solver option) |
| D4 | T1.5 | interpolation, cell images, `hr.dat` (existing Rust solver option) |
| D5 | T1.5 | reference runs of Wannier90 and comparison |

Order: A1 → A3; A2 → A3; A1 → A4 → A5 → A6; A3 → A6. B1 → B2; B1 → B3 → B4. C1 and C2 are independent. D1 → D2 → D3 → D5; D2 → D4. D1 starts with plain lists of points; the k meshes of B1 are connected later.

Per decision 18 (2026-12-29), the main deliverable of the Wannier path is reading `seedname.nnkp` and writing `seedname.mmn`, `seedname.amn` and `seedname.eig` for an unmodified `wannier90.x`. The Rust solver implemented in D2–D4 stays in `tenro-wannier` as a tested, independent option (not needed for the complete run), with no new features until there is a question of its own to study, such as another algorithm or speed.

**Gate.** Each crate passes its tests alone and without MPI. `atomdata` reads every file of the test set, and its transforms agree with the
stored values of SIRIUS where these exist.

## Stage 2: plane-wave kernels

Part 2a is the thin path: norm-conserving, LDA, no spin, full k mesh without symmetry, one rank. The interfaces are those decided in T0.5, with
blocks and k slots from the start, so that nothing has to be rewritten for 2b.

| Step | Task | Content |
|---|---|---|
| 2a.1 | T2.1 | communicator trait with one rank and simulated ranks; spheres; layout types with explicit ownership maps, tested with simulated ranks: parts that do not divide evenly, skewed cells, self-conjugate coefficients and odd pairs at Γ, columns left empty by locking, spinors; shapes 1 × 1, 1 × P, P × 1 and 2 × 2 give the serial result |
| 2a.2 | T2.1 | wavefunction and dense FFT; map between the boxes and its adjoint |
| 2a.3 | T2.2 | projector blocks, V_loc(G), start density |
| 2a.4 | T2.3 | H for a block, against a dense matrix |
| 2a.5 | T2.4 | Davidson, developed against dense test operators; does not wait for 2a.4 |
| 2a.6 | T2.5 | valence density |
| 2a.7 | T2.6 | Hartree and LDA |
| 2a.8 | T3.1 | smallest SCF loop as a serial test driver, without input file: random start vectors plus atomic density, fixed occupations, simple mixing, Ewald energy, energy terms; silicon |

Order: 2a.1 → 2a.2 → 2a.3 → 2a.4 → 2a.8; 2a.2 → 2a.6 → 2a.8; 2a.2 → 2a.7 → 2a.8; 2a.5 → 2a.8. Steps 2a.6 and 2a.7 do not need each other.
Step 2a.7 also needs 2a.3: Hartree and LDA can be written and tested before it, the sum with $V_{loc}(\mathbf G)$ cannot. Steps 2a.3 and 2a.8 start only after `SPEC_VERSION` names a revision of the book with the section "Start density".

What part 2a contains and what it leaves to 2b:

- **Ranks.** The physics runs on one rank. Only the ownership maps and layout types of 2a.1 are tested on simulated ranks. MPI starts at 2b.7.
- **H and S.** 2a.4 applies H for norm-conserving data. The argument for S exists from the start and is `None`. S, augmentation and the time gate of H **and** S belong to 2b.2; 2a.4 records the time of H. An operator without an overlap metric has S = 1 and copies ψ when S ψ is asked for.
- **Real Γ.** 2a.1 has the half sphere in the types and the ownership tests. Transforms, projectors, H, S, overlaps and densities have it since 2b.2. The eigensolver and its metric still return a typed error for it.
- **V_loc.** `atoms` computes the sum over atoms $V_{loc}(\mathbf G)$ on the dense sphere (2a.3). `potential` adds it to Hartree and XC and brings the sum to the wavefunction box (2a.7); this is what "local" means in T2.6.
- **Projectors.** The interface with chunks exists, and the blocks are stored. The generation on demand is not written in 2a.
- **Start.** 2a.8 uses random start vectors with a fixed seed and the start density of the book (Hamiltonian and density). Atomic orbitals as start states come in 3.1.
- **Locking.** 2a.5 locks softly: a converged band gets no corrections and stays in the Rayleigh–Ritz step, the added bands included. 2b.6 adds the S-metric, the loss of rank and warm starts.
- **The driver** of 2a.8 is an integration test of the crate `tenro`. Its loop is not public API.
- **FFT.** Whole bands on one rank with threads over bands (variant (a)). The batch size is a parameter. Its default is open until step 0.10 has measured variant (a) with threads over bands; until then the default is one band per thread, and no result of 2a depends on it.
**Checkpoint.** Silicon agrees with QE within the tolerance of `testing.md`. The signatures are looked at once more; a change is cheap here.

Part 2b widens the kernels. The lanes are independent after 2a.

| Step | Task | Content |
|---|---|---|
| 2b.1 | T2.2 | Q(G), core density, gradient and strain derivatives of the projectors |
| 2b.2 | T2.3 | S and D with augmentation; real wavefunctions at Γ |
| 2b.3 | T2.5 | occupation matrices, augmentation charge and its adjoint |
| 2b.4 | T2.5 | symmetrization of density and occupation matrices |
| 2b.5 | T2.6 | GGA, collinear spin, core correction, cut of negative densities |
| 2b.6 | T2.4 | S-metric, also in the soft locking of 2a.5, loss of rank, warm start after a level crossing |
| 2b.7 | T2.1 | MPI: process grid G × bands with ownership maps and collectives of rows and columns, spheres, FFT and box map |
| 2b.8 | T2.2, T2.3 | MPI: projector chunks with a memory budget checked before allocation, H and S |
| 2b.9 | T2.4 | MPI: overlaps and rotations across band columns, tested on 2 × 2 and an uneven grid with nonzero off-diagonal tiles and a rotation that mixes columns, against the result of one rank; a pair broken by locking and a column without active bands; adapter to the products of dlinalg-rs (panels); grids 1 × 1, 1 × P, P × 1, 2 × 2 and 2 × 3; Davidson with replicated subspace matrices; block-cyclic bands with locking |
| 2b.10 | T2.5, T2.6 | MPI: density with matching planes before the row sum, augmentation, potentials and their way back |
| 2b.11 | T2.4 | distributed subspace problem on its own grid, also smaller than the process grid, with the test cases of 2b.9 |
| 2b.12 | T2.7 | `onsite`: Coulomb tensors, against stored values |
| 2b.13 | T2.7 | `onsite`: LDA, then GGA on the angular grid |
| 2b.14 | T2.7 | `onsite`: grids symmetric under the group; covariance of D |
| 2b.15 | all | replay of the stored SCF step (gate) |
| 2b.16 | T0.5 | on at least two nodes, after the implementation: local part, projection with reduction, Gram matrix, rotation and eigenproblem for several shapes at the target sizes; time of the slowest rank, memory per rank and node, agreement of the numbers; compared with 0.14. Panel products and, if available, the COSMA schedule with the same placement, threads and memory, as complete calls including packing. Fixes the default shape |

Order: 2b.1 → 2b.2, 2b.3; 2b.3 → 2b.4; 2b.7 → 2b.8 → 2b.9 → 2b.11; 2b.2 → 2b.8; 2b.6 → 2b.9; 2b.3 to 2b.5 and 2b.7 → 2b.10; 2b.12 → 2b.13 → 2b.14;
serial steps and 2b.14 → 2b.15; 2b.10, 2b.11 → 2b.16, which may follow the gate of this stage. Each MPI step is tested first with simulated ranks, then with real ones. Steps 2b.12 to 2b.14 need only stage 1
and can start together with 2a.

**Gate.** T2.1 to T2.7 are closed, including the tests with several ranks. The replay of one stored SCF step of SIRIUS (0.6), with density **and** occupation matrices as input, gives the same D, eigenvalues, output
density and output occupation matrices for one norm-conserving, one ultrasoft and one PAW (LDA) case, within the component tolerances of `testing.md`. The speed gate of H and S holds on the CPU.

## Stage 3: total energy and derivatives

| Step | Task | Content |
|---|---|---|
| 3.1 | T3.1 | complete NC loop: metals, mixing, preconditioner as a separate step (none, Kerker), k groups, restart; a metal, an insulator and a metal–vacuum slab as cases for decision 23 |
| 3.2 | T3.6 | `pw.x` input for `scf`, result file, `tenro-cli` |
| 3.3 | T3.2 | ultrasoft |
| 3.4 | T3.3 | PAW without spin; energy zero from isolated atoms |
| 3.5 | T3.3 | collinear spin; Fe; antiferromagnetic cell |
| 3.6 | T3.8 | first timing of whole SCF runs against separate runs of SIRIUS and QE on the same nodes, with peak memory: on one node, and on several nodes with the MPI steps of 2b; list of what is slow |
| 3.7a, b, c | T3.4 | forces for NC; for ultrasoft; for PAW. Each with frozen, reconverged and rank tests |
| 3.8 | T3.5 | stress formulas and numerical check in the **book** |
| 3.9a, b, c | T3.5 | stress for NC; for ultrasoft; for PAW. The same tests |
| 3.10 | T3.6 | input for `relax` and `vc-relax` |
| 3.11 | T3.7 | relaxation of atoms |
| 3.12 | T3.7 | relaxation of the cell |
| 3.13 | T3.8 | work on speed until the gates hold |

Order: 3.1 → 3.3 → 3.4 → 3.5 → 3.7 → 3.9 → 3.12; 3.1 → 3.2 → 3.10 → 3.11 → 3.12; 3.7 → 3.11; 3.8 → 3.9; 3.4 → 3.6; 3.6 and 3.7 → 3.13. Step 3.8 is independent
of the code and can start with stage 2.

The nightly set of difficult metals and magnets starts with 3.5.

**Gate.** T3.1 to T3.8 are closed; in particular `relax` and `vc-relax` end with a verified fresh SCF from the written files (T3.7). All cases of the first set agree with QE in energy, forces and stress; forces and stress agree with finite differences; the CPU gates of
`performance.md` hold for one node, and for several nodes once such a machine is available. From here the program is useful, and a first release is possible.

## Stage 4: Wannier functions

Per decision 18 (2026-12-29), the first way to Wannier functions is the Wannier90 file interface: `tenro-rs` reads `seedname.nnkp` and writes `seedname.mmn`, `seedname.amn` and `seedname.eig`, and an unmodified `wannier90.x` does the rest. The Rust solver already in `tenro-wannier` stays as a tested, independent option (not needed for the complete run), with no new features until there is a question of its own to study, such as another algorithm or speed. Wannier90's library mode is a later option, not the first step (an LGPL version, dynamically linked, as an optional feature).

| Step | Task | Content |
|---|---|---|
| 4.1 | T4.1 | `nscf` and `bands` |
| 4.2 | T4.2 | M for NC, ultrasoft and PAW; links across the zone boundary; read `seedname.nnkp` and write `seedname.mmn` and `seedname.eig` |
| 4.3 | T4.2 | black-box runs that settle Q(b) of QE |
| 4.4 | T4.2 | A from atomic functions; projectabilities; sets of bands; write `seedname.amn` |
| 4.5 | T4.2 | SCDM starts; write `seedname.amn` |
| 4.6 | T4.3 | complete run (input → SCF → `nscf` → `.mmn`, `.amn`, `.eig` from `seedname.nnkp` → unmodified `wannier90.x` → interpolated bands from its `hr.dat`, compared with direct bands): Si, Cu |
| 4.7 | T4.3 | complete run (same chain, with separate files for the two spins): SrVO₃, and Fe with two spins |

Order: 4.1 → 4.2 → 4.3; 4.1 → 4.4; 4.1 → 4.5; 4.2 and 4.4 → 4.6 → 4.7; 4.3 and 4.5 → 4.7.

**Gate.** For each case the k mesh, the k points off the mesh, the `wannier90.x` `.win` settings (including the energy window, and two window choices for the same states) and the largest allowed difference between interpolated bands from `wannier90.x`'s `hr.dat` and direct bands are fixed in the task issue before the first run; they are proposed there and approved by the maintainer. The complete chain (input → SCF → `nscf` → `seedname.mmn`, `seedname.amn`, `seedname.eig` from `seedname.nnkp` → unmodified `wannier90.x` → interpolated bands from its `hr.dat`) runs and matches the direct bands within those limits. The existing Rust solver in `tenro-wannier` stays covered by its T1.5 tests (where the 1e-6 Å² total-spread check against Wannier90 lives) as an independent option, with no new features until there is a question of its own to study (decision 18).

## Stage 5: one GPU

| Step | Task | Content |
|---|---|---|
| 5.1 | T5.0 | prototype and choice of the way to write device kernels; references of SIRIUS on the same GPU |
| 5.2 | T5.1 | FFT, H and S on the device |
| 5.3 | T5.1 | Davidson on the device with blocks of k points |
| 5.4 | T5.2 | density and augmentation |
| 5.5 | T5.2 | potentials, mixing, on-site terms |
| 5.6 | T5.4 | forces and stress |
| 5.7 | T5.3 | many small calculations |

Order: 5.1 → 5.2 → 5.3 → 5.4 → 5.5 → 5.6; 5.5 → 5.7. The CPU stress (3.9c) → 5.6.

**Gate.** Same results as the CPU; the GPU gates of `performance.md` for H, SCF time and peak memory.

Stage 6 (several GPUs, sizes L and XL) follows. Its tasks are written after stage 5; the gate above is for one device. The prototype T5.0 may run earlier. Scaling of the CPU version on several nodes (2b.16) is shown before stage 5 is accepted.

## What needs the maintainer

| When | Decision |
|---|---|
| before steps 0.10, 0.12, 3.6 | reference machine for the CPU gates (decision 15) |
| before step 5.1 | GPU for the gates (decision 15) |
| at each gate | whether the next stage starts |
