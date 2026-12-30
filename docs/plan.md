# Plan

The steps of each task, their order and the gates between stages are in [implementation.md](implementation.md).

Tasks of one stage run in parallel unless a dependency is given. A task is finished when its acceptance criteria hold on `main`.
"Needs" lists what is needed to **finish** a task. Work can often start earlier with synthetic data or provisional sizes; the issues say how.

```text
stage 0  workspace, references, FFT and H prototype ──► layout decision (T0.5)
stage 1  atomdata   crystal   scf-tools   wannier          (independent of the layout; start at once)
stage 2  sphere+fft ─► atoms ─► operator ─► eigen           onsite
                            └─► density, potential
stage 3  SCF: norm-conserving ─► ultrasoft ─► PAW ─► forces, stress ─► input, relaxation
stage 4  bands, PAW overlaps, Wannier90 files (.mmn, .amn, .eig) → wannier90.x
stage 5  one GPU
stage 6  several GPUs for 512 to 1,024 atoms (decision 5); its tasks are written after stage 5
later    spin–orbit, PAW-XML and psp8, DFT+U, hybrids
```

## Stage 0: foundation

| Task | Work | Needs | Accepted when |
|---|---|---|---|
| T0.1 | Workspace with the seven crates (empty), CI (format, lint, test per crate, licence check, MPI job), dependency table check | — | CI is green; a forbidden dependency makes it fail |
| T0.6 | Dataset manifest (URL, SHA-256, kind, licence) and download script for all test elements | T0.1 | every file is fetched and verified on a clean machine |
| T0.2 | Reference runs: scripts that build SIRIUS and run QE for the gate cases on the CPU reference machine; component values; scripts for timings and peak memory | T0.6 | inputs, versions and energies stored; a second run agrees. Whole SCF timings are measured with ours, in separate runs on the same nodes (T3.8) |
| T0.3 | FFT benchmark: whole FFTs of distributed bands with and without skipping zero columns; full box with pencil-rs; sphere columns only (simple version) | T0.1 | table of times for three box sizes and 1 to all cores, plus several ranks on one node. This part is enough for T0.5 and for all of stage 2; the runs on at least two nodes belong to step 2b.16 |
| T0.4 | Prototype of H and S on a block with synthetic projectors on the CPU | T0.2, T0.3 | time per application compared with SIRIUS at equal sizes; agrees with a dense matrix to rounding; the subspace loop runs without allocation after warm-up, or the missing part is filed with a decision who writes it; the two best FFT variants compared on the gate machine for a small cell, the slab and the large Γ cell |
| T0.5 | Layout decision written into `performance.md` and `decisions.md` | T0.2–T0.4 on one node | shapes, batch sizes and thread rules fixed with the measured reasons; the process grid G × bands (decision 14) with a model of its communication and memory. Its validation on at least two nodes comes after the implementation (step 2b.16) and does not block it |

A GPU prototype of T0.4 is added before T0.5 if a machine is available. That work is then T5.0. Otherwise T0.5 keeps the k-block shape, and stage 5 may still change it.

## Stage 1: independent libraries

| Task | Work | Needs | Accepted when |
|---|---|---|---|
| T1.1 | `atomdata`: radial grids, integration, splines, spherical Bessel transforms, real harmonics with gradient, rotations of harmonics, Gaunt coefficients, Q(G) and Q(b) | T0.1 | analytic integrals; harmonics up to l <= 8; Gaunt against quadrature |
| T1.2 | `atomdata`: UPF v2 reader. Try the crate `upf` first | T0.6, T1.1 | the relations of the book's dataset chapter hold for all test files; bad files give typed errors |
| T1.3 | `crystal`: cell, k mesh, symmetry with moyo (operations, atom maps, magnetic subgroup), action on G vectors, Ewald energy, force, stress | T0.1 | Madelung constants; forces and stress by finite differences; group closure |
| T1.4 | `scf-tools`: smearing functions with entropy, chemical potential, Anderson mixing | T0.1 | electron number to 1e-12, also with unequal k weights; mixing: finite termination on a regular linear problem with full history; residual reduction with bounded history |
| T1.5 | `wannier`: Wannier90 files (`.nnkp`, `.mmn`, `.amn`, `.eig`, `hr.dat`), b vectors, and the existing Rust solver (disentanglement, localization, interpolation; reference runs of Wannier90 for one isolated and one entangled case). Per decision 18 (2026-12-29), the main deliverable is the Wannier90 file interface; the Rust solver stays as a tested, independent option (not needed for the complete run), with no new features until there is a question of its own to study, such as another algorithm or speed | T1.3 | tight-binding model with known spreads; same spreads as Wannier90 on given M, A, eigenvalues (total spread to 1e-6 Å²) |

## Stage 2: plane-wave kernels

| Task | Work | Needs | Accepted when |
|---|---|---|---|
| T2.1 | `comm`, `sphere`, `fft`, `fields` with the map between the two boxes | step 0.13; its MPI part step 0.14 | round trips; the box map and its adjoint agree with the serial result for unequal boxes; same result for 1, 2, 4 ranks; no allocation after planning |
| T2.2 | `atoms`: projector tables, blocks, gradient and strain derivatives; Q(G); V_loc(G) with the sum over atoms; core and start densities; structure factors | T0.2, T1.1, T1.2, T2.1 | values against SIRIUS for real files (harmonics converted), V_loc at G = 0 and at ordinary G against SIRIUS, at small G and between knots against direct quadrature; derivatives by finite differences |
| T2.3 | `operator`: block H and S | T2.2 | equals the dense matrix, also with G vectors split over ranks and a projector nonzero on all of them; Hermitian; gate for the time of H and S on the CPU |
| T2.4 | `eigen`: block Davidson over `BlockOperator` and `BlockMetric` | step 0.13; for the distributed layout step 0.14 and T2.1 | random and degenerate problems against dense solutions; two slots that lock different numbers of bands; rows split over two ranks give the Ritz values, residuals and locked bands of the serial run; warm start after a level crossing finds the lowest states, also when the carried states are exact and the missing state is only a part of an added vector; no allocation after warm-up; no false convergence; replicated and distributed subspace matrices agree, with no rank holding all eigenvectors in the second case, and the size at which the second pays is measured |
| T2.5 | `density`: valence density, occupation matrices, augmentation charge and its adjoint, symmetrization (G vectors and occupation matrices) | T1.1, T1.3, T1.4, T2.2 | electron number; adjointness to rounding, also across ranks and for potentials outside the wavefunction box; occupation matrices equal the serial ones with G vectors split over ranks |
| T2.6 | `potential`: Hartree, LDA and GGA by xcx, the sum with V_loc(G) of T2.2 and its way to the wavefunction box | T0.2, T2.2 | derivative of the discrete energy, also where the magnetization vanishes and where a spin density is negative; values against SIRIUS for stored fields without such points anywhere |
| T2.7 | `onsite`: Coulomb tensors, XC on the angular grid, derivatives for each spin | T1.1, T1.2, T0.2 | finite differences; Coulomb and LDA values against SIRIUS for the stored occupation matrices; GGA against independent quadrature; D covariant under the symmetry group and equal for reduced and full mesh |

## Stage 3: total energy and derivatives

| Task | Work | Needs | Accepted when |
|---|---|---|---|
| T3.1 | SCF for norm-conserving data, with start density and start states, energy terms, restart, exchanges between k groups | T0.2, T1.2–T1.4, T2.2–T2.6 | QE tolerance for Si and Al; two groups of two ranks agree with a serial run |
| T3.2 | Ultrasoft: S and augmentation in the loop | T3.1 | QE tolerance for Si, O and Al; two groups of two ranks agree with a serial run in occupation matrices, augmented density, D and energy |
| T3.3 | PAW: on-site terms in the loop; collinear spin | T2.7, T3.2 | the energy zero of PAW data in QE settled with isolated atoms (T0.2); QE tolerance for the first set, including magnetic Fe; an antiferromagnetic cell with symmetry on and off; the rank test of T3.2 for PAW |
| T3.4 | Forces | T3.3 | terms at frozen states and the total after reconvergence, for each dataset kind and for unequal spins; each term equal to the serial one with G vectors split over ranks; reduced and full k mesh agree; QE tolerance |
| T3.5 | Stress. The explicit formulas are first added to the book with a numerical check | T3.4 | as for forces; fixed G lists under strain, with a strain that would change the sphere |
| T3.6 | `pw.x` input subset, result file, `tenro-cli` | T3.1 | all supported modes are parsed and checked; `scf` samples run in both programs; unsupported keywords are rejected |
| T3.7 | Relaxation of atoms and cell | T3.4, T3.5, T3.6 | `relax` and `vc-relax` samples run, and a fresh SCF from the written files alone (structure and k points) is within the tolerance in the relaxed degrees of freedom, also after a loss of symmetry and with k points given as a list (representatives, or a full mesh in `tpiba` after a change of shape); strains that raise and that lower the symmetry of the cell give the result of the full mesh; same minimum as QE, also at a nonzero pressure; gradient in the coordinates of the optimizer against differences at a sheared cell, and the decision to stop by the same gradient; moments of the fresh SCF equal to those of the relaxation; an expansion that outgrows an explicit FFT box is handled; warning when augmentation spheres overlap too much |
| T3.8 | Speed: SCF gate on the CPU | T0.2, T3.4 | gates of `performance.md` |

## Stage 4: Wannier functions

Per decision 18 (2026-12-29), `tenro-rs` reads `seedname.nnkp` and writes `seedname.mmn`, `seedname.amn` and `seedname.eig`; an unmodified `wannier90.x` does the rest. The Rust solver already in `tenro-wannier` stays as a tested, independent option (not needed for the complete run), with no new features until there is a question of its own to study, such as another algorithm or speed. Wannier90's library mode is a later option, not the first step (an LGPL version, dynamically linked, as an optional feature).

| Task | Work | Needs | Accepted when |
|---|---|---|---|
| T4.1 | Non-self-consistent runs: dense meshes and band paths | T3.3, T3.6 | `nscf` and `bands` samples run; eigenvalues against QE |
| T4.2 | M and A from PAW and ultrasoft states; atomic and SCDM starts; projectabilities and the sets of frozen and excluded bands for T1.5; read `seedname.nnkp` and write `seedname.mmn`, `seedname.amn` and `seedname.eig` for unmodified `wannier90.x` | T1.5, T2.7, T4.1 | identities of the book; M and A from the same stored states are equal for a serial run and for two groups of two ranks, including links across the zone boundary with spheres of different size; the choice of Q(b) in QE settled by black-box runs; gauge-invariant spread against QE with unmodified `wannier90.x` if both use the same Q(b), otherwise the outcome (the other transform, or neither) is recorded with the numbers and M is judged by the identities; a doublet cut by `nbnd` is completed or rejected; SCDM starts equal in serial and with two groups |
| T4.3 | Complete run: input → SCF → `nscf` → read `seedname.nnkp` and write `seedname.mmn`, `seedname.amn`, `seedname.eig` → unmodified `wannier90.x` → interpolated bands from its `hr.dat`, compared with direct bands | T1.5, T3.6, T4.2 | full chain (input → SCF → `nscf` → `.mmn`, `.amn`, `.eig` from `seedname.nnkp` → unmodified `wannier90.x` → interpolated bands from its `hr.dat`) runs with two different choices of the subspace for the same states (via two `.win` window settings) and separate files and choices for the two spins of magnetic runs; interpolated bands from `wannier90.x`'s `hr.dat` agree with direct bands of T4.1 for Si, Cu and SrVO3, and for both spins of Fe |

## Stage 5: one GPU

| Task | Work | Needs | Accepted when |
|---|---|---|---|
| T5.0 | GPU prototype: batched FFT, one fused kernel, projector GEMM; choice of the way to write device kernels. SIRIUS on the same GPU: H and S, SCF and memory with the inputs and drivers of T0.2 | decision 15, T0.2, T0.4 | decision 17 closed; subspace loop without allocation on the device, or on the host with fixed buffers; GPU references stored; block of k points and FFT batch measured |
| T5.1 | FFT, H and S, residuals, subspace steps on the device, k blocks | T2.1–T2.4, T5.0 | CPU results within rounding; no transfer to the host inside Davidson except small per-band and subspace data (projected matrices if they are solved there, residual norms and lock decisions), whose cost is included in the timing; no device allocation after warm-up; GPU gate for H |
| T5.2 | Density, augmentation, potentials, on-site terms and mixing (vectors and history) on the device; a part stays on the host only if the complete path is faster | T3.4, T5.1 | same SCF as the CPU; gates for SCF time and peak device memory, against the references of T5.0 |
| T5.4 | Forces and stress on the device | T3.4, T3.5, T5.2 | equal to the CPU; one complete step of a cell relaxation (SCF, forces, stress) is faster than with a copy of the states to the host, otherwise the copy stays |
| T5.3 | Throughput: many small calculations on one GPU | T5.2 | calculations per hour recorded for the gate cases |

## Risks

| Risk | Counter-measure |
|---|---|
| Finding the cause of small differences to QE takes longer than coding | one term at a time; SIRIUS as component reference; terms printed separately |
| SCF does not converge for metals and magnets without tuning | a robustness set of such cells from stage 3 on, run nightly with default settings |
| Missing parts in tenferro or pencil-rs | T0.3 and T0.4 show them early; they are filed upstream with a reproducer |
| `tenro-planewave` grows without structure | module order of `architecture.md` is checked in review |
| Dataset licences | nothing is committed; synthetic data cover level 1 |
| Work spread over too many projects | stage 0 and 1 are small and useful alone; the decision to continue is taken at T0.5 |
