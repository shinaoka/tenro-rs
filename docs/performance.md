# Performance

## Targets

| Order | Target | Parallelism |
|---|---|---|
| 1 | CPU on several nodes (one node is the special case) | threads (threadteam) and MPI |
| 2 | One GPU | the whole calculation on one device, one process |
| 3 | Several GPUs in one calculation (sizes L and XL) | the same process grid over MPI; needs GPU-aware communication, a distributed eigensolver on GPUs and GPU support in pencil-rs |

Two uses are served (decision 2): many calculations of 32 to 128 atoms, for example as data for machine learning, and large cells with defects or interfaces. For the first, a machine with several GPUs runs one calculation per GPU, which needs no
communication between devices. Layouts are chosen for all three targets from the start; kernels are written for the CPU first.
Large systems on several GPUs come third (decision 5). They reuse the distribution over ranks below, with device buffers in the exchanges.

### Target sizes

Named by the maintainer (decision 19). The main target is 100 to 1,000 atoms; the design must hold up to 4,000.

| | S | M | L | XL | XXL |
|---|---|---|---|---|---|
| Atoms | 32 | 128 | 512 | 1,024 | 4,096 |
| Bands | 160 | 640 | 2,560 | 5,120 | 20,480 |
| k points calculated | 32 | 8 | 2 | 1 | 1 |
| CPU nodes | 1 | 1 | 1–4 | 4–16 | 32–128 |
| GPUs | 1 | 1 | 1–4 | 4–16 | 32–128 |
| Priority | high | highest | highest | highest | medium |
| Use | bulk | materials search | defects, surfaces | interfaces, batteries | large-scale research |

The bands are estimates for 8 valence electrons per atom, no spin polarization and 25 % empty bands. 25 % is relative to the occupied bands. The CPU nodes are the first goal. The row of GPUs follows in the order of decision 5: one device for L is a comparison, several devices are the target for L and XL, and the range for XXL is exploratory.

First estimates (`scripts/size-model.py`): 135 bohr³ per atom, cutoff 50 Ry, 13 projectors per atom, complex f64, subspace of 2 $N_b$ with ψ, Hψ and Sψ, for **one** k point held in memory. XL and XXL are taken as real Γ; with a complex scalar state the basis, the projectors and the matrix are twice as large. Spinors double the basis once more; the projectors only if they are stored for each spin component. Work space, padding and dense fields are left out. Step 0.14 replaces the numbers.

| | plane waves, full sphere | edge of a cubic box | basis block in the solver | stored projectors, one copy | one subspace matrix |
|---|---|---|---|---|---|
| S | 2.6e+04 | 73 | 0.396 GB | 0.172 GB | 0.0016 GB |
| M | 1.0e+05 | 116 | 6.34 GB | 2.75 GB | 0.026 GB |
| L | 4.1e+05 | 185 | 101 GB | 43.9 GB | 0.42 GB |
| XL | 8.3e+05 | 233 | 203 GB | 87.9 GB | 0.84 GB |
| XXL | 3.3e+06 | 369 | 3.25e+03 GB | 1.41e+03 GB | 13 GB |

- **Condition for stored projectors.** Every column of the process grid holds one copy. If a column lies inside one node, that node needs the whole copy for each of its columns, plus everything else that is live; more nodes do not help. Where the usable memory of a node is smaller, the projectors are generated in chunks or the column spans several nodes. For XXL (1.4 TB) this is expected on ordinary nodes; for XL (88 GB) it depends on the node.
- A column over several nodes puts the redistribution before the FFTs, or the exchange inside them, and the projector sums on the network, even if the FFTs themselves are local.
- Whether S and M fit on one GPU and up to which size subspace matrices may be replicated is decided with the peak memory of 0.14. For XXL they are kept in tiles.

## Where the time goes

With $N_b$ bands, $N_G$ plane waves, $N_p$ projectors and $N$ FFT points per k point:

| Step | Cost | Kernel |
|---|---|---|
| Local potential, density | $N_b N \log N$ | batched 3D FFT |
| Projections and back | $N_b N_p N_G$ | GEMM |
| Subspace matrices, rotation | $N_b^2 N_G$ | GEMM |
| Subspace eigenproblem | $N_b^3$ | dense eigensolver |
| Augmentation charge, D matrices | $N_{\mathrm{pair}} N_{\mathrm{atom}} N_G^{\mathrm{dense}}$ | GEMM |
| On-site XC | $N_{\mathrm{atom}} N_{\Omega} N_r$ | batched pointwise |

The first four are repeated in every Davidson step; the last two once per SCF step. XC is evaluated a second time where the direct energy functional is reported.
FFTs dominate small cells, GEMM and the eigensolver large ones. Everything else must stay off this list.

## Layouts

- Wavefunctions: `[G, spinor, band]`, column-major, complex; on CPUs normally one block per k point and spin. The general block has a last axis of slots, one slot for each k point and spin (Batches over k points). The spinor axis has length 1 or 2.
- Projectors: `[G, projector]` in chunks of atoms, as in SIRIUS (decision 22). The caller gets a chunk with its valid rows and returns it before the next one; it cannot tell whether the chunk was stored or generated. Chunks alone do not reduce the memory while everything is stored.
- Dense-grid fields: real; distributed over ranks as a pencil-rs array in MPI runs.
- On-site data: `[pair, component, atom]`, grouped by species, so that all atoms of a species form one batch.

### Full sphere and Γ

Two modes, chosen once per calculation and recorded in every wavefunction block (field `sphere`); blocks of different modes are never combined, and the attempt is an error:

- **Full**: complex coefficients on the whole sphere; ordinary complex inner products. Always valid.
- **Real Γ**: only for k = 0, collinear or unpolarized, with a real Hamiltonian. Half of the sphere is stored for real orbitals. The inner product is real:
  $\langle a|b\rangle = 2\,\mathrm{Re}\sum_{G>0}a_G^*b_G + a_0b_0$, where the sum runs over one of each pair ±G and $a_0$ is real. GEMMs are real GEMMs on the
  coefficients as pairs of reals, with a correction for G = 0. Two bands share one complex FFT; an odd last band goes alone. (The book leaves this open; it is the choice of tenro.) Spinors and overlaps for Wannier functions never use this mode; runs for Wannier functions use the full sphere also at Γ.

Projections, overlaps, H, S, residual norms and densities of the Γ mode are tested against the full mode (`tests/overlap_gamma.rs`). The eigensolver does not accept the Γ mode yet.

### Batches over k points

For small cells one k point does not fill a GPU. The number of plane waves differs between k points, but the FFT box does not.
Therefore blocks of several k points use padded arrays `[G_max, spinor, band, k]`, with the true length of each k point kept beside them:

- FFT: any set of (band, k) pairs forms one batch. Each k point has its own map from the sphere to the box.
- GEMM: a kernel that treats several slots as one array of equal length needs zeros beyond the true length of each slot, and writes them itself before it starts. Everywhere else the content of these rows is undefined and is never read; tests fill them with NaN. The padding costs the spread of the sphere sizes.
- Every block carries an ordered list of k and spin identities. The operator looks up its FFT maps, kinetic energies and projectors by identity, never by
  position or length.
- Davidson: the k points of a block advance together, but lock bands at different rates. The number of new vectors per k point is kept beside the block; unused columns
  are zero and are excluded from orthogonalization. Projected problems are solved in batches of equal **active** dimension, the rest one by one; zero padding there would make
  the overlap singular. When a k point has converged, the block is compacted and its identity list changes with it.
- Subspace problems: a batch of matrices of equal size. Open: speed of batched Hermitian eigensolvers on CUDA for sizes of 20–200.

A block of one k point is the ordinary case, so the interfaces take blocks everywhere. On CPUs k points are distributed over ranks and
threads instead, and the block size is normally one.

## CPU

- Thread the bands, not the inside of one FFT, as long as there are at least as many transforms as threads: counted after the redistribution, for the transforms this team can run at the same time (bands of its part of the block, or half as many, rounded up, with band pairs at Γ). For fewer, thread the FFT.
- One rank per NUMA domain. Work arrays are first touched by the threads that use them.
- FFTs work on small batches of bands that fit in the cache; the batch size is a tuning parameter.
- One thread team for FFT, GEMM and pointwise loops. Libraries do not start their own threads.

## Distribution over ranks (CPU)

The ranks are divided into **k groups**. Each k point and spin belongs to one group; this division is always used first because it needs little communication.

### Process grid of a k group

Direction decided by the maintainer (decision 14): **the wavefunctions are distributed over G and over bands from the start.** The layout over ranks is chosen for
large parallel runs. Timings of small boxes or of one node set only local parameters (end of this section).

A k group has $P = P_G P_b$ ranks. The ranks with the same bands form a **process column** (here short: column; never used for a band) of $P_G$ ranks, the ranks with the same G vectors a **row** of $P_b$ ranks.

- A rank holds one permanent block `[G_local_max, spinor, band_local, slot]`: $1/P_G$ of the G vectors of $1/P_b$ of the bands. The global index of every local G vector and band is recorded explicitly.
- $P_b = 1$ gives a division over G only, $P_G = 1$ whole bands on each rank. Both are shapes of the same grid, not other storage backends. $P_b > 1$ is part of the first distributed version.
- The physics does not depend on the shape: solver code applies H, forms overlaps and rotates blocks without handling buffers or knowing the grid.
- The dense eigenproblem has its own grid of ranks with its own size.

| Operation | Exchange | Among |
|---|---|---|
| Local part, density: FFT | none for $P_G = 1$. Otherwise one of two temporary layouts: bands of a batch dealt out as whole bands inside the column ($0.065\,(1-1/P_G)$ of the FFT box per band and direction), or sphere columns with one exchange inside the FFT ($0.20\,(1-1/P_G)$) | column |
| Projections $P=\beta^\dagger\psi$ | sum of $N_p \times$ local bands $\times$ components | column |
| Density, smooth part | partial densities of whole-band FFTs summed plane by plane inside the column, then over the row at matching planes; or sent directly to the owners of the dense grid. The potential takes the reverse way | column, row, k groups |
| Gram matrices $A^\dagger B$ | `gemm_adjoint_left`: panels of A are sent along the row and B stays, so a rank receives $G_{\mathrm{local}} \times$ components $\times (A_{\mathrm{global}}-A_{\mathrm{local}})$ coefficients, with the actual widths (locked vectors included); partial products are summed down the column to the tile owner; then the way to the solver grid | row, then column, then solver grid |
| Rotations $\psi Z$, also of Hψ and Sψ | Z from the solver grid to the product grid; then `gemm`, for each of the three sets: panels of the input bands along the row and panels of $Z$ down the column, no sum of partial results | solver grid, then row and column |
| Norms, residuals | one number per local band | column |

The two fractions are averages for balanced parts, full complex states and a sphere radius of 1/4 of the box edge. The volume of the critical rank is counted from the ownership maps, and traffic inside a node separately from that on the network.

**What this gains and what it costs.**

- Where the memory allows it, a column inside one node keeps FFTs and projector sums off the network. In exchange, Gram matrices and rotations move panels of bands between nodes. For a division over G only it is the other way round. The best shape depends on the size; it is a run parameter with a default from the model of step 0.14.
- **Projectors are copied along a row:** a rank stores $N_G N_p/P_G$ coefficients, whatever $P_b$ is. This can be the largest part of the memory for small $P_G$. They are held in chunks of atoms and regenerated where memory requires it.
- **Locked bands** leave columns with unequal work if bands are divided in contiguous parts. Bands are therefore divided block-cyclically. Locking and compaction are collective: every band keeps a global identity, all ranks of a k group use the same list of active and locked bands, and ψ, Hψ, Sψ and the band data move together when the bands are divided again. That cost is counted. Locked bands stay available for overlaps, rotations and the density. Block-cyclic division does not guarantee work for every column; the actual ownership is checked.
- **Balance over G** is by weight, with whole FFT columns kept together where the FFT layout needs them. The largest and smallest load per rank and node are reported, also for skewed cells and the half sphere at Γ.

**Limits.** Useful work on every rank needs $P_b \le$ bands active in the phase (band pairs at Γ: half of them, rounded up; the two bands of a pair belong to the same column, and to the same rank when they are transformed as whole bands; if locking breaks a pair, the pairs are formed again in a fixed order, or the single band is transformed alone), and for FFTs shared by a column $P_G \le$ usable columns and planes. The active bands are fewer in late Davidson steps than for the density. Empty ranks must still give correct results. The two components of a spinor stay together and do not double the number of bands. The largest useful $P$ is set by these limits, the memory and the measured communication together.

**Eigenproblem.** The size that counts is the largest Davidson dimension $n$ (retained and expansion vectors), not the number of bands. One complex f64 matrix with $n=10^4$ takes 1.6 GB; H, S, the Ritz vectors and the workspace are separate. Large matrices are reduced panel by panel, in a fixed order, to the tiles of the solver ranks, without a full copy on any rank; the Ritz vectors return in panels. The solver grid may be smaller than the k group.

**Threads first inside a node.** The starting point is one pinned rank per NUMA domain, compared with one per node, with a thread team over the local bands or Γ pairs. Every part of the local operator runs on the team, including packing, unpacking and transposition. In the one-node results of T0.3 (96³, 16 bands, variant (b)) the FFTs gain a factor of 12.6 from 1 to 16 threads over bands (478 to 38 ms), but the exchange gains nothing (38 to 37 ms): in this prototype it runs on the calling thread only, like the internal transposition (about 32 ms). Together they are about 70 of 108 ms. Four ranks with four threads were the fastest setting of variant (c) (31 ms, against 82 ms with one rank and 16 threads inside the FFT). Whole bands on one rank with threads over bands (variant (a)) were measured in step 0.13 and chosen for the first distributed version; the numbers are in [Distributed FFT: pencil-rs](#distributed-fft-pencil-rs).

**Small benchmarks choose only:** the number of bands per FFT batch (independent of the ownership), threads per rank, ranks per node, and the FFT variant inside a column. They are no evidence for the shape of the grid over nodes. One host can show that every shape is correct; it cannot show network performance.

The specification book holds the mathematics of the divided operations (which sums cross the division) and their tests in
[the chapter](https://github.com/shinaoka/ab-initio-common-rust-substrate/tree/main/src/methods/paw/modules/distributed-operations.md); `SPEC_VERSION` points to it. This document holds the memory layout, the communication, the threads and the tuning.

**Sources for the implementation.** Qbox (GPL-2.0-or-later) and ABINIT (GPL-3.0) are precedents from papers and manuals only; their source is not read, and this is an independent implementation. Code may be read and ported, with notices, from SPLA (distributed GEMM), COSTA (change of a matrix division), SpFFT and SIRIUS (all BSD-3-Clause; for SIRIUS with the exceptions in [architecture.md](architecture.md#porting-from-sirius)).

Other codes, from papers and manuals (for GPL codes and VASP nothing else was used) and, for SIRIUS, its source. They show that the layout is feasible, not which shape is the fastest here.

| Code | Layout |
|---|---|
| Qbox | **the closest precedent**: the Fourier coefficients themselves are distributed over a grid of G and bands (and k points and spin); FFT communication along the G dimension only ([Gygi 2008](https://qboxcode.org/ibmr-52-01-Gygi.pdf#page=4), p. 4; [roadmap 2022](https://arxiv.org/abs/2209.12747), section on Qbox) |
| ABINIT | bands × FFT grid; transposition within one line of the grid ([Bottin et al. 2007](https://arxiv.org/abs/0707.3405), section 4). The [tutorial](https://docs.abinit.org/tutorial/paral_bandpw/) compares several splits of 64 processes, among them 16 × 4 |
| CASTEP | a talk proposes a logical grid with sides of about $\sqrt P$, because the all-to-all of the FFT limits the scaling ([slides](https://lancaster.ac.uk/staff/drummonn/PAX-HPC_Lancaster/exascale_dft.pdf)) |
| VASP | `NCORE` ranks share the FFT of one band; for MPI runs the advice is at most the cores of a node. With OpenMP or GPUs it is 1 ([manual](https://vasp.at/wiki/NCORE)) |
| QE | G vectors, with further levels; for GPUs the paper finds it often feasible to keep the whole division over G inside one GPU ([Carnimeo et al. 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10601483/), section 2.6) |
| PWDFT | whole FFTs of distributed bands, G layout for GEMM, all-to-all between them; in this layout at most one rank per band ([2019](https://arxiv.org/abs/1905.01348), section 3); the dense eigensolver on fewer ranks, because it became slower with more ([2024](https://arxiv.org/abs/2406.10765), section III-D) |
| SIRIUS | permanent [N × 1], redistributed to [M × K] for the FFT ([`wave_functions.hpp`](https://github.com/electronic-structure/SIRIUS/blob/34057b2d/src/core/wf/wave_functions.hpp)); with `fft_mode = "serial"`, the default of its input schema, the FFT communicator is one rank, so M = 1 ([`simulation_context.hpp`](https://github.com/electronic-structure/SIRIUS/blob/34057b2d/src/context/simulation_context.hpp)) |

### One owner for everything

Every quantity that is summed or updated has exactly one owner. Copies are read-only and are made after the update. This rule prevents double counting.

| Data | Owner | Read-only copies |
|---|---|---|
| Coefficients $c_{G n}$ of a block | in the group, one rank per G vector and band (process grid). For $P_G > 1$ a batch is moved to a temporary FFT layout inside the column and back | — |
| Band norms, residual norms | result of a sum over the column, stored by band identity | the ranks of the column; gathered over the row where the group decides (convergence, locking) |
| Ritz values | the solver grid | all ranks of the group |
| Subspace matrices | small: result of a sum over the group. Large: one rank per tile, reduced directly to it; solved by dlinalg-rs on the solver grid, and the rotation goes back to the process grid panel by panel | small: all ranks of the group. Large: none |
| Projector amplitudes $P=\beta^\dagger\psi$ of a band | result of a sum over the column that owns the band | identical on all ranks of the column |
| Occupations, chemical potential | one global calculation from all eigenvalues | all ranks |
| Dense fields: density, magnetization, potentials, in real space and G space | one rank per part of the grid, among the **grid ranks**: a chosen subset of all ranks, up to all. For small cells it is smaller | none on the dense grid |
| $V_{\mathrm{eff}}$ on the wavefunction box | derived from the dense field | every group: per rank the full box (whole FFTs) or its part (distributed FFT) |
| $\rho^a_{ij}$, D, on-site energies of atom a | one rank per atom, among all ranks | D: all ranks that hold projectors of a, in all groups. $\rho^a_{ij}$: where the augmentation charge is formed |
| Mixer history | with the owners of the dense fields and of the atoms | coefficients of the mixing on all of them, from globally summed inner products |

**Weights.** `scf-tools` returns two arrays with different types: the occupation of the level $f_{nk}$ and the integration weight $F_{nk}=w_kf_{nk}$. $f_{nk}$ contains the spin degeneracy (2 without spin polarization), so the sum of $F$ over all levels is the electron number. $F$ is the $f_n$ of the book and is the only one used in density,
$\rho_{ij}$, band sum and derivatives. The weight $w_k$ appears nowhere else, except once in the entropy.

**Half spectra.** A partner that is not stored contributes the complex conjugate: a pair gives 2 Re z. This holds also for D, whose sum is real (test: a sine potential and an even Q give zero). If the dense grid uses real-to-complex FFTs, sums over G in the table need the weights of that layout: 2 inside, 1 on the planes 0 and N/2 of the compressed axis, where both partners are
stored. This is a different rule from that of the Γ mode of wavefunctions. Tests with a cosine along and across the compressed axis.

### Exchanges

| When | Step | Exchange |
|---|---|---|
| Each application of H and S | local part | exchange inside the column for $P_G > 1$, there and back |
| | nonlocal part | sum of the local parts of P over the column; then each rank forms its rows of $\beta DP$ and $\beta qP$ without further exchange. H and S share the sum |
| Each solver step | subspace matrices, rotations, norms | panels along the row, sums over the column into the tiles (`BlockMetric`) |
| Density | smooth part | each rank accumulates its bands (whole FFTs) or its part of the box (distributed FFT); sum over bands, k points and spins into the G components of the wavefunction box; these go to the owners of the same G on the dense grid |
| | $\rho^a_{ij}$ | P of a band is replicated in its column, so **one** rank contributes for each (k, spin, band, atom); sum over all ranks to the owner of the atom |
| | symmetrization | G components and $\rho^a_{ij}$ go to the owners of their images |
| | augmentation charge | $\rho^a_{ij}$ to the owners of the dense G vectors; each adds the charge of all atoms at its G vectors |
| Mixing | inner products | one global sum over the owners per batch; two dependent batches per step once there is history |
| Potential | Hartree, XC, gradients | distributed FFTs of the grid ranks |
| | augmentation part of D (adjoint of the augmentation charge) | the owners of the dense G vectors contract $V_Q$ with $Q_{ij}(\mathbf G)$ over **all** dense G vectors they own; the parts are summed to the owner of the atom |
| | on-site part of D | owner of the atom, on the symmetric angular grid of the book; with its shortcut where the book allows it, average over equivalent atoms and rotations (exchange between their owners); then D is sent out |
| | $V_{\mathrm{eff}}$ for the wavefunctions | components inside the wavefunction box to every group: the adjoint of the step of the smooth density |
| Energy, forces, stress | replicated scalars: $F_{nk}\varepsilon_{nk}$, entropy, Ewald | added once, by the global occupation calculation or one named rank |
| | sums over G vectors: kinetic energy and its strain derivative, terms of the dense grid | each owner adds its G vectors |
| | projector derivatives $(\partial\beta^\dagger\psi)^\dagger(D-\varepsilon q)P$ | $\partial\beta^\dagger\psi$ is a local part over the G vectors of a rank, P is the complete sum of its bands: **every** rank of the group contracts its G vectors and bands with P, and all parts are added |
| | products of complete P only | one rank per (k, spin, band, atom), as for $\rho^a_{ij}$ |
| | on-site terms | the owner of the atom |
| | total | one global sum over these contributions; then forces and stress are symmetrized with the group of the k reduction |
| Wannier overlaps | $M(\mathbf k,\mathbf b)$ | the group of k owns the link. It receives the coefficients of k + b, matched by the identity of G **including the shift** by a reciprocal vector, never by row number, and the amplitudes P of k + b. Overlaps between bands of different columns need panels along the row, as for Gram matrices; the result is owned by the pair of band identities. Smooth part: sum over the group; atom part: one rank per atom |
| | $A(\mathbf k)$ | SCDM points: selected once per spin in one group and sent to all; the rest is inside the group of k: smooth part summed over the group, atom part from one rank per atom |
| | localization | M, A and eigenvalues to all ranks or to one; first version: one process |

The two boxes differ if `ecutrho` > 4 `ecutwfc`. The sum over P in every application belongs to the kernel and is part of T0.4 and T2.3.

### Tests

- Each exchange that has an adjoint is tested with it: smooth density with $V_{\mathrm{eff}}$ on the box, augmentation charge with the augmentation part of D, with random fields that are nonzero outside
  the wavefunction box.
- $\rho^a_{ij}$, augmented density, D, forces, stress and every energy term by itself (including the entropy) of two groups of two ranks agree with a serial SCF: once norm-conserving, once ultrasoft and once PAW, the last two with unequal boxes,
  with bands and G vectors on both ranks of a group, projectors nonzero on both, and atoms owned by ranks of different groups.

**Boxes.** The wavefunction box holds products of two wavefunctions strictly inside, and the dense box holds the density sphere strictly inside. No retained component lies in a Nyquist plane of its box; a box that is too small is rejected.

## Distributed FFT: pencil-rs

[pencil-rs](https://github.com/tensor4all/pencil-rs) provides the distributed FFT on CPUs. For the **dense grid** (density, Hartree, GGA
gradients) `MpiFftPlan` with `rfftn` can be used as it is.

For **wavefunctions** only a sphere of coefficients is nonzero. For a box that holds products of two wavefunctions exactly, the sphere radius is
1/4 of the box edge. There are three candidates for the FFT inside a column of the process grid. The first and the third are the two temporary layouts of the table above; the second stays in the benchmark for comparison and is
the dense-grid FFT and the fallback for ranks in a column exceeding bands:

| | whole FFTs of distributed bands | full box, pencil-rs | sphere columns only |
|---|---|---|---|
| From the G layout of GEMM to that of the FFT | the sphere, once | the sphere, once | the sphere, once (none if the columns are the GEMM layout) |
| Exchanges inside the FFT | none | the box, once per change of axis | $\pi/16 \approx 0.20$ of the box, once |
| 1D transforms (full box = 1), empty lines skipped along the first axis only | 0.73 | 1 | — |
| the same, skipped along the first and second axis | 0.57 | — | 0.57 |
| Scales to more ranks than bands | no | yes | yes, up to the number of planes |
| State | benchmark in `bench/fft`; skipping empty columns in `tenferro-fft` missing | available in pencil-rs | benchmark in `bench/fft`; distributed sphere plan missing in pencil-rs |

The counts are for an ideal sphere in a cubic box: $(\pi/16+1/2+1)/3$ and $(\pi/16+1+1)/3$. Exchanges are counted per direction. The numbers are operation counts, not timings. Latency, message sizes and cache use can reverse the order. **Task T0.3 measures all three**
for small and large boxes and rank counts, including at least two nodes for the large box, as complete round trips that start and end in the same G layout; the result decides whether a sphere plan over the ranks of a column is written. If it is, it belongs in pencil-rs, because it needs only a set of
columns and no physics. The first candidate also defines the single-node and the GPU case.

**Step 0.13 decided variant (a), whole FFTs of whole bands, one thread team over the bands, for the first distributed version.** Variant (b) stays the dense-grid FFT and the fallback for ranks in a column exceeding bands; variant (c) stays the candidate for more ranks than bands. The measured one-node numbers (p385.2, evo2 EVO-X2, 16 CPUs, boost off, 16 bands, 2 atoms, 4 channels, k = 0.25 0 0, full sphere, 5 iterations after 2 warm-up, ms; zero allocations in all cells) are total time per cell:

| cell | box48 | box96 |
|---|---:|---:|
| 1 rank × 1 thread | 31.66 | 333.8 |
| 1 rank × 16 threads | 3.19 | 33.8 |
| 4 ranks × 4 threads | 2.89 | 90.8 |

The FFT is 85–98 % of the cell (98 % at box48 1×1, 97 % at box96 1×1, 85 % at box96 1×16). Caveats: `mhz_median` is 2000 against the 3000 limit on runs of 3–5 s, so the sampler may catch idle CPUs; the FFT measured is that of f151a445, before tenferro-sci-rs#396; and the 4×4 box96 cell is anomalous (binding check and a box96 repeat with the new FFT are open follow-ups).

**Large boxes: avoid the 192-type cache-set length.** The 192³ rows of job 10395 (`evo2`, 16 CPUs, 8 bands, 1 rank × 16 threads, warmup 1, iters 7; full table in [bench/fft/README.md](../bench/fft/README.md)) show the cache-set cliff at nx=192 with a `tenferro-fft` build that includes the tenferro-sci-rs#396 fix (the job 10395 binary; the `bench/fft/Cargo.lock` at the tested commit `393c6657` still pins crates.io `tenferro-fft` 0.19.0, before #396): at default pages, nx=192 has 3.3× (b) and 5.6× (c) the L2 misses of nx=194, and with huge pages (`glibc.malloc.hugetlb=1`) nx=192 blows up (b 6.68e9 misses and 9 s against 7 s; c 16.27e9 misses, 9 s and FFT 974 ms against 204 ms at nx=192 off). nx=194 is huge-page-insensitive; nx=200 is in between; 189 is clean. For a box whose length hits this conflict, pad the leading dimension to an even length such as 194, or avoid such box lengths (189, 194, 200 are fine); do not rely on huge pages for nx=192. The layout decision itself was made in #61.

## One GPU

- Everything from ψ to H ψ, S ψ, residuals, subspace matrices and density stays on the device. Host copies happen only for I/O and
  for steps shown to be faster on the CPU. This holds for the **active** k blocks. The states of all k points are needed again for the density, after the chemical potential is known; if they do not fit into the
  memory gate, finished blocks wait in host memory. These two transfers count in the SCF time. Peak memory is measured for a growing number of k points. Forces and stress follow in T5.4. Overlaps for Wannier functions run on the host at first, after one copy of the states.
- **Batch the FFT over bands and k points.** In `Local_operator::apply_h` SIRIUS transforms one band at a time. cuFFT accepts
  batches; the batch size is chosen from the free memory. The gain is to be measured.
- Multiply by the potential, scatter and gather are small fused kernels, not chains of tensor operations.
- Projector blocks are generated on the device from radial tables, phases and harmonics. They are stored when
  memory allows and regenerated otherwise.
- Storage for Γ-only runs (half sphere, two bands per FFT) is included from the start, because it changes the layouts. It applies to the CPU too.

## Precision

Early SCF steps may run the wavefunctions in f32, as SIRIUS does (`fp32_to_fp64_rms`), while the density, the
on-site terms and the energies stay in f64. The final steps are always f64. The kernels are therefore generic
over the real type. In the current part-2a code `Density<T>` accumulates in `T`, so `Density<f32>` accumulates
the density in f32 (issue #82); f32 is not used in the serial 2a path, and `Density<f64>` is the path that
keeps the density in f64.

## Gates

Same dataset, cutoffs, k points, accuracy and hardware; the median of repeated runs is recorded. The programs use different convergence criteria, so equal thresholds are not equal accuracy: for each case a tightly
converged run of each program gives its end point, and the loosest settings are used with which energy, forces and (for magnets) the moment are within a fixed distance of it. The end points of the programs must be the same state: total moment and the moments on the atoms, integrated from the spin density of each program by one common script with the same spheres, agree within a stated tolerance (an antiferromagnetic and a nonmagnetic solution both have total moment zero). The moments on the atoms of each timed run are also compared with the end point of the same program, outside the timing. The forces for this test are computed outside the timing (for GPU runs on the CPU, from the same end point). tenro is qualified in the same way. Peak memory is the sum over all processes of the job of their maximum resident
size (on a GPU: the maximum device memory), measured in the same way for all programs.

| Gate | CPU | One GPU |
|---|---|---|
| Time of one application of H and S to the same block (driver program linked to SIRIUS) | not above SIRIUS | not above SIRIUS |
| Time to a converged SCF | not above SIRIUS and QE | not above SIRIUS |
| Peak memory | not above 1.1 × SIRIUS | not above 1.1 × SIRIUS |
| Allocations inside the Davidson loop after warm-up | none | none |

QE is compared only by complete SCF runs: its printed kernel timers cover a different amount of work. SIRIUS and QE are run as unmodified programs, each with
its best thread and rank settings for the time; 
memory is measured with these same settings. The reference of the memory gate is the peak of the **fastest** SIRIUS run of the case on that allocation, and at least one configuration of tenro must pass the time and
the memory gate **together**. Runs with a fixed number of ranks are only a diagnostic of replication. Every number is stored with ranks, k groups and threads.

The CPU gates are judged separately for one node and for several nodes (at least one fixed allocation of two nodes or more with G vectors distributed, all programs on the same nodes). Without such hardware the gate
for several nodes stays open.

Cases: Si (small, many k points), Al or Cu (metal, dense k mesh), a transition-metal oxide (hard projectors), a slab, and a cell of several
hundred atoms at Γ. A change that breaks a gate is not merged without a recorded decision. Fast matrix-multiplication algorithms of
Strassen type are not used.

## Timing driver for H (part 2a gate)

The committed driver `crates/tenro-planewave/examples/time_h.rs` times one block application of `PlaneWaveOperator` (`H`, `S = 1`, one rank, one k group, variant (a), batch 1) on the stored T0.2 record `stage2-gate-nc-lda`: box 27x27x27, `n_g = 537`, 14 bands, 2 atoms, 11 projectors per atom, one k point at Gamma, real `V_eff` from the `potential` record and ionic `D` from `Si.pw-mt_fhi.UPF`. The record is read from `$TENRO_REFERENCE_DIR/stage2-gate-nc-lda/stage2-gate-nc-lda.ref`, or `~/work/tenro-ref/p68.3/stage2-gate-nc-lda/stage2-gate-nc-lda.ref` when `TENRO_REFERENCE_DIR` is unset; the dataset comes from the dataset cache (`$TENRO_DATASET_CACHE`, else `$XDG_CACHE_HOME/tenro/datasets`, else `$HOME/.cache/tenro/datasets`). The driver fails with a message naming the missing path or cache variable when either is absent.

`--threads N` builds a `tenferro_cpu::Pool` with `N` threads and hands it to `CpuEngine` (`CpuEngine::serial()` for `N = 1`). That one thread team is the setting offered by the crate and tenferro: it sizes the variant (a) FFT plan workers and the GEMM pool, and the operator rejects an engine of another width. The driver does not pin itself; the process is pinned by the harness. It prints the median, min and max of the timed `apply` calls in ms, the steady-state allocation count of one `apply` after warm-up, and the settings (`threads`, `warmup`, `iters`, `git_head`). With the optional operator stage timer enabled, it also prints the median of each stage over the same iterations: `stage_fft_forward_ms` (sphere to box, `ifftn`), `stage_fft_backward_ms` (box to sphere, `fftn`), `stage_gather_ms` (sphere coefficients and box zero-fill into the coarse box), `stage_scatter_ms` (coarse box back to the sphere), `stage_local_potential_ms` (pointwise `V_eff` multiplication), `stage_nonlocal_ms` (`P†ψ`, `D`, `Pψ` together) and `stage_kinetic_ms` (diagonal multiplication), followed by `stage_sum_ms` and `stage_diff_ms = stage_sum_ms - median_ms`. The difference is the untimed validation and block setup; at more than one thread each local stage is the largest per-task time (the slowest worker), so the difference also includes thread fork/join and the imbalance of the batch split. The timer is disabled by default, leaves the numerical result unchanged, and allocates nothing inside `apply`.

```sh
TENRO_REFERENCE_DIR=$HOME/work/tenro-ref/p68.3 \
cargo run --release -p tenro-planewave --example time_h -- --threads 1 --warmup 2 --iters 10
TENRO_REFERENCE_DIR=$HOME/work/tenro-ref/p68.3 \
cargo run --release -p tenro-planewave --example time_h -- --threads 8 --warmup 2 --iters 10
```

### Timing driver for H on the size-M cell (issue #93)

`crates/tenro-planewave/examples/time_h_large.rs` times one block application of `PlaneWaveOperator` (`H`, `S = 1`, one rank, one k group, variant (a), batch 1) on the size-M target row: a 4×4×4 supercell of the two-atom diamond Si primitive cell (128 atoms, lattice constant 5.43 Å, 135.05 bohr³ per atom), one k point at Γ, cutoff 50 Ry (25 Ha, `|G+k| <= 7.071 bohr^-1`), 640 bands, and 18 projectors per atom from the `si-paw-pbe` dataset (its six beta channels; the 13 in the target-size table is a generic estimate). The sphere has 103,379 plane waves; the FFT box is 132×132×132 (the smallest smooth box that strictly contains the sphere's difference range and the dense sphere at `pw_cutoff = 2 gk_cutoff`). The potential is the bare, unscreened ionic local potential `V_loc(G)` of the 128 Si atoms from `si-paw-pbe` (summed over the atoms, with no screening by the electron density), evaluated on the dense sphere (100 Ha) and transformed to the 132³ dense/coarse box; it is finite and reproducible from the dataset alone. The ionic `D` blocks come from the dataset's `D^ion`; the default applies `H` alone. `--overlap` applies `H` and `S` together with the overlap `q_ij` of the dataset (to compare with the `hs_*_ms` rows of SIRIUS), `--gamma` uses real orbitals on the half sphere, and `--bands N` changes the number of bands; `time_h_large` prints one more line for `--overlap` and for `--gamma`. No dataset file is stored in the repository. Steady-state allocations of one `apply` are 0 at 1, 8 and 12 threads (the 14,978 allocations previously seen at 8 threads were eliminated in issue #98). Passing `--stages` enables the operator's zero-allocation stage timer and prints per-stage medians: at 1 thread it reports a serial wall-clock split (ms and percent of total) with the per-apply median untimed remainder `stage_rest`, `stage_sum`, and `stage_total`; at more than 1 thread it labels the per-worker stage maxima as non-additive rather than presenting a wall-clock split or `stage_rest`. The default output is unchanged when `--stages` is omitted. For small band blocks at large `n_g` the nonlocal stage splits the local G rows across workers instead of splitting bands, so each worker reads only its slice of the projector table (issue #105; when the projector table is at least 4 MiB, the measured limit against the band-parallel path is 256 bands at 8 threads and 640 bands at 12 threads, the latter also the about 1 GiB staging-buffer cap, see `crates/tenro-planewave/src/nonlocal.rs`). The path-selection limits (256 bands at 8 threads, 640 at 12) were measured on `evo`. The limit ignores the projector count: with few projectors the split can be slower (follow-up).

On `evo2` (job 10661, three rounds alternating `main` `082c927` against head `1b073f8`, median of the nonlocal stage in ms; CPU mask 0-11 for the 12-thread rows, same on both sides; host MHz not recorded here; 128 bands were not measured): Every measured case is faster than `main` (1.4 to 6.9 times). The 8-thread, 640-band row uses the band-parallel path. `evo2` did not compare the two paths, so whether the limit is needed there is open.

| Threads | Atoms | Bands | main (ms) | head (ms) | main/head |
|---:|---:|---:|---:|---:|---:|
| 8 | 8 | 8 | 52.3 | 12.7 | 4.12 |
| 8 | 8 | 12 | 63.2 | 14.9 | 4.24 |
| 8 | 8 | 32 | 66.8 | 31.2 | 2.14 |
| 8 | 8 | 64 | 96.2 | 54.4 | 1.77 |
| 8 | 8 | 256 | 275 | 188 | 1.46 |
| 8 | 8 | 640 | 639 | 458 | 1.40 |
| 8 | 64 | 32 | 559 | 207 | 2.70 |
| 8 | 64 | 48 | 668 | 285 | 2.34 |
| 12 | 8 | 8 | 51.6 | 8.0 | 6.45 |
| 12 | 8 | 12 | 63.7 | 9.2 | 6.92 |
| 12 | 8 | 32 | 82.0 | 20.2 | 4.06 |
| 12 | 8 | 256 | 314 | 139 | 2.26 |
| 12 | 8 | 640 | 659 | 342 | 1.93 |
| 12 | 64 | 32 | 640 | 129 | 4.96 |
| 12 | 64 | 48 | 717 | 179 | 4.01 |

```sh
python3 scripts/fetch-datasets.py --only si-paw-pbe
cargo run --release -p tenro-planewave --example time_h_large -- --threads 1 --warmup 1 --iters 3
cargo run --release -p tenro-planewave --example time_h_large -- --threads 8 --warmup 1 --iters 3
cargo run --release -p tenro-planewave --example time_h_large -- --threads 1 --warmup 1 --iters 3 --overlap
cargo run --release -p tenro-planewave --example time_h_large -- --threads 8 --warmup 1 --iters 3 --overlap
python3 scripts/write-large-h-case-inputs.py --workdir $HOME/work/tenro-ref/size-m-128
python3 scripts/build-sirius-driver.py \
  --root "$HOME/.cache/tenro/reference/sirius" \
  --deps-prefix "$HOME/.cache/tenro/reference/sirius-deps" \
  --build-dir "$HOME/work/tenro-ref/sirius-driver-build" \
  --jobs 4
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  $HOME/work/tenro-ref/sirius-driver-build/tenro-sirius-reference \
  --mode=time-hs \
  --input=$HOME/work/tenro-ref/size-m-128/sirius/sirius.json \
  --warmup 1 --iters 3
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 \
  $HOME/work/tenro-ref/sirius-driver-build/tenro-sirius-reference \
  --mode=time-hs \
  --input=$HOME/work/tenro-ref/size-m-128/sirius/sirius.json \
  --warmup 1 --iters 3
```

`scripts/write-large-h-case-inputs.py` writes the SIRIUS JSON input for the same cell, atoms, cutoffs, Γ-only k mesh, 640 bands, Gaussian smearing (0.005 Ha) and `si-paw-pbe` dataset, with symmetry reduction off so the block matches the full-sphere tenro driver. SIRIUS chooses a 135³ FFT box for this input, about 7 % more points than tenro's 132³, which has to be kept in mind before comparing times. The generated input is also a valid SCF input for `sirius.scf`; the H and S timing path in the SIRIUS reference driver `scripts/reference/sirius_reference.cpp` was added in issue #103 (`--mode=time-hs`, accepting GGA/PBE inputs while keeping the LDA-only record-writing modes unchanged). Building the driver against an existing SIRIUS `035af6f` installation requires the SIRIUS dependency prefix (`--deps-prefix "$HOME/.cache/tenro/reference/sirius-deps"`, the conda/micromamba environment providing GSL and the other SIRIUS libraries); without `--deps-prefix`, CMake cannot find GSL on `evo`.

In `--mode=time-hs` (one rank, one k group, single node, SIRIUS commit `035af6f`), setup (context initialization, initial atomic density, effective potential with PBE XC and PAW `D`, k-point `Hamiltonian_k` preparation, and deterministic 640-band block initialization) runs outside the timer. Each timed iteration measures three calls to `Hamiltonian_k<double>::apply_h_s` on the same block after `--warmup` unrecorded warm-up iterations: `H` alone (`h_*_ms`, matching tenro's `H`-only path), `S` alone (`s_*_ms`), and combined `H` and `S` (`hs_*_ms`, sharing beta-projector generation and `<beta|phi>` as in Davidson). The driver prints `ranks`, `k_groups`, `threads` (`omp_get_max_threads()`), `plane_waves`, `fft_dims` (dense), `fft_coarse_dims` (coarse), `timed_scope`, and median/min/max ms for `H`, `S`, and combined `HS`.

#### 128-atom comparison (`evo2` job 10662)

Measured on `evo2` (job 10662), comparing `tenro` `main` `e16bd23d` (without #106; 132³ FFT box) against SIRIUS `035af6f` (135³ FFT box) at `--warmup 1 --iters 3`. All times are medians of three iterations with spread below 3 %:

| Threads | tenro `H` (`S = 1`) | SIRIUS `H` | SIRIUS `H+S` | tenro / SIRIUS (`H` vs `H`) |
|---:|---:|---:|---:|---:|
| 1 | 70.9 s | 56.2 s | 72.7 s | 1.26× |
| 8 | 11.30 s | 8.25 s | 10.40 s | 1.37× |

What each side applies: tenro applies `H` only with `S = 1` (these rows were measured before the driver had `--overlap`), while SIRIUS times `H` alone and `H+S` together. Compare `H` with `H`, and compare `H+S` only when tenro applies both `H` and `S`.

The time gate ("not above SIRIUS") is **not met** for this size (`1.26×` at 1 thread and `1.37×` at 8 threads on `H` vs `H`).

To break down where the `H` time goes, `time_h_large` was run on `evo2` (job 10694, 2027-01-01 10:42–10:51, revision `dd857c3a`, which includes #106 via squash-merge `1525aa22`, 128 atoms, 640 bands, 132³ box, 2.97 GHz, medians of 3, `--warmup 1 --iters 3`, 0 steady-state allocations).

At 1 thread with `--stages` (`time_h_large --threads 1 --stages --warmup 1 --iters 3`, serial wall clock, total `72307.9 ms`):

| Stage | Median (ms) | Share |
|---|---:|---:|
| `fft_forward_r_to_g` | 12120.9 | 16.76 % |
| `fft_backward_g_to_r` | 11964.3 | 16.55 % |
| `gather` | 634.4 | 0.88 % |
| `scatter` | 266.7 | 0.37 % |
| `local_potential` | 2760.3 | 3.82 % |
| `kinetic` | 65.8 | 0.09 % |
| `nonlocal_projection` | 15502.3 | 21.44 % |
| `nonlocal_d` | 7.2 | 0.01 % |
| `nonlocal_back_projection` | 28979.9 | 40.08 % |
| `stage_rest` | 1.0 | 0.00 % |
| Total (`stage_total`) | 72307.9 | 100.00 % |

Each stage row is a median over the 3 iterations; per-apply `stage_rest` is `1.0 ms` (so the serial per-apply stage sum plus `stage_rest` equals the total).

At 8 threads in the same job (`--threads 8 --warmup 1 --iters 3`, 0 steady-state allocations):

- Without `--stages`: median `11510.5 ms` (min `11311.4 ms`, max `11521.8 ms`).
- With `--stages` (largest worker per stage, **not additive**): `stage_total_wall` `11217.9 ms`; `fft_forward_r_to_g` `1767.7 ms`, `fft_backward_g_to_r` `1667.4 ms`, `gather` `105.8 ms`, `scatter` `118.0 ms`, `local_potential` `356.2 ms`, `kinetic` `67.2 ms` (wall), `nonlocal` `7158.2 ms` (wall), with nonlocal sub-stage worker maxima `nonlocal_projection` `2630.3 ms`, `nonlocal_d` `3.0 ms`, and `nonlocal_back_projection` `4779.7 ms`.

Reading the 1-thread breakdown: the nonlocal part (`nonlocal_projection` + `nonlocal_d` + `nonlocal_back_projection`) is 61.5 % of the `H` time, and `nonlocal_back_projection` alone (40.1 %) costs about twice `nonlocal_projection` (21.4 %); the two FFTs are 33.3 % together, `local_potential` is 3.8 %, and the rest is under 1.5 %.

The rows above were measured with one back-projection GEMM per atom (`k = 18`), which reads and writes the whole `H` block (1.06 GB) once per atom, 128 times per `apply`. That memory traffic, not the arithmetic, bounded the stage.

**Back projection per atom chunk.** With `spinor = 1`, `H += B X` is now one GEMM per projector chunk (`atom_chunk_size` atoms; 16 in this driver, so `k = 288`) on all three paths: band-parallel, G-row split and `P_G > 1`. The projection `P = B^H psi` and the product `X = D P` stay one GEMM per atom. `X` is always written in the chunk layout (leading dimension = projectors of the chunk), which the back projection reads; `P` has that layout only on the band-parallel path with `P_G = 1` and stays in per-atom blocks on the other two. `spinor = 2` stays at one GEMM per atom and component, because the spin-interleaved rows do not form one strided matrix per chunk (issue #111). The result differs from the per-atom order only by rounding; the tests compare the two at `1e-14` of the largest `H` element. The per-chunk `evo2` rows are not measured yet.

Memory with `spinor = 1`, compared with one back-projection GEMM per atom:

| Path | `P` | `X` |
|---|---|---|
| Band-parallel, `P_G = 1` (also 1 thread) | grows: one chunk per worker instead of one atom | grows: one chunk per worker instead of one atom |
| Band-parallel, `P_G > 1` | unchanged: all atoms for the worker's bands, per-atom blocks (the column sum uses them) | grows: one chunk per worker instead of one atom |
| G-row split, any `P_G` | unchanged: all atoms and bands, per-atom blocks (summed over the workers, and over the column for `P_G > 1`) | same size, all atoms and bands; only the layout changes to chunk blocks |

A buffer that holds one chunk has `(projectors of the largest chunk) x (bands of the worker) x 16 bytes` (`Complex64`; 8 bytes for `Complex32`). For the size-M case on the band-parallel path with `P_G = 1` that is `288 x 640 x 16 B = 2.95 MB` each for `P` and `X` at 1 thread, against 0.18 MB each per atom. At more threads on this path the bands are divided among the workers, so the total over the workers is the same.

Stage-counter notes:
- The back-projection GEMM is timed once per projector chunk with `spinor = 1` and once per atom with `spinor = 2`, and charged to `nonlocal_back_projection`.
- In the parallel G-row split path (`back_g_range` in `crates/tenro-planewave/src/nonlocal.rs`), the `nonlocal_back_projection` counter also includes the final add of the workers' `h_part` staging buffers into `H`, but excludes their zero-fill (affects parallel timings only).
- At more than 1 thread, `stage_sum_non_additive` sums the named stage counters rather than the wall total, so it excludes thread fork/join and the `P_G > 1` column reduction (while `stage_nonlocal_wall` reports the enclosing nonlocal interval).
- In serial mode (`threads == 1`), untimed nonlocal dispatch overhead lands in `stage_rest`.

**H and S, and real Γ (step 2b.2).** With an overlap metric, `P = B^H psi` is formed once and used for `H += B (D P)` and `S += B (q P)`; the additional cost of `S` is one more small product per atom and one more back projection. Local measurement on one workstation (i9-13900HX, pinned with `taskset`, 128 atoms, 132³ box, `--warmup 1`, medians of 2 or 3 iterations, 0 steady-state allocations); these are not the `evo2` rows of the time gate, which are still to be measured:

| Threads | Bands | Mode | `H` | `H+S` | `H+S` / `H` |
|---:|---:|---|---:|---:|---:|
| 1 | 64 | full sphere | 12.3 s | 16.8 s | 1.36 |
| 1 | 64 | real Γ | 4.44 s | 5.63 s | 1.27 |
| 8 | 640 | full sphere | 19.7 s | 25.2 s | 1.28 |
| 8 | 640 | real Γ | 8.11 s | 10.97 s | 1.35 |

`H` alone on the full sphere did not change with this step: 19.5 to 19.6 s before and 19.6 to 19.7 s after at 8 threads and 640 bands, 12.3 to 12.4 s before and 12.2 to 12.6 s after at 1 thread and 64 bands.

#### SIRIUS timer trees (`evo2` job 10852)

Measured on `evo2` (job 10852, ended 2027-01-01 21:36 JST, 128 atoms, same input and driver build as job 10662, `SIRIUS_PRINT_TIMING=1`, 8 threads `taskset -c 0-7` then 1 thread `taskset -c 0`, `--mode=time-hs --warmup 1 --iters 3`). Whole-run timer trees, so they include setup; 12 `apply_h_s` calls = warmup + 3 iterations x {`H`, `S`, `H+S`}. The `median` printed by SIRIUS for `apply_h_s` is over all 12 calls (4 `H`-only, 4 `S`-only, 4 `H+S`), so it falls among the `H`-only calls and agrees with the `H` medians of job 10662 (8.25 s at 8 threads, 56.20 s at 1 thread). The driver's own per-kind medians are given below.

8 threads (total 114.88 s):
- `Hamiltonian_k::apply_h_s` 12 calls 93.04 s 80.99%, median 8.34 s, min 4.30 s, max 10.49 s
  - `Local_operator::apply_h` 8 calls 32.74 s (`apply_h|bands` 8 calls, same)
  - `wf::inner` 12 calls 25.85 s
  - `Non_local_operator::apply` 16 calls 33.87 s
- `Beta_projector_generator::generate` 12 calls ~22 us; `Hamiltonian_k` 205.84 us (`prepare_k` 203.16 us); `Q_operator::initialize` 13.09 ms; `finalize` 1.38 ms

1 thread (total 686.82 s):
- `Hamiltonian_k::apply_h_s` 12 calls 647.88 s 94.33%, median 56.15 s, min 33.08 s, max 72.66 s
  - `Local_operator::apply_h` 8 calls 184.99 s 26.93% (`apply_h|bands` 184.55 s, median 23.11 s)
  - `wf::inner` 12 calls 199.41 s 29.03%, median 16.62 s
  - `Non_local_operator::apply` 16 calls 262.91 s 38.28%, median 16.43 s
- `Beta_projector_generator::generate` 12 calls 22.37 us; `Hamiltonian_k` 205.84 us (`prepare_k` 203.16 us); `Q_operator::initialize` 13.09 ms; `finalize` 1.38 ms

The driver's own medians (warm-up and setup excluded): 1 thread `H` 56.15 s, `S` 33.08 s, `H+S` 72.62 s; 8 threads 8.34 s, 4.30 s, 10.49 s (consistent with job 10662: 56.2 / 72.7 s and 8.25 / 10.40 s).

Timer scope (SIRIUS `035af6f` source): `Local_operator::apply_h` contains the SPFFT backward and forward transforms, the `V_eff` multiply and the kinetic term (SIRIUS has no separate FFT timer); `wf::inner` is the `<beta|phi>` projection and runs on every call; `Non_local_operator::apply` is the `D` application plus the back projection (and the `Q` application for `S`). Over the 12 `apply_h_s` calls (4 `H`-only, 4 `S`-only, 4 `H+S`): `Local_operator::apply_h` 8 calls, `wf::inner` 12, `Non_local_operator::apply` 16. Per `H`-only call at 1 thread: 23.11 + 16.62 + 16.43 = 56.16 s; `S`-only 16.62 + 16.43 = 33.05 s; `H+S` 23.11 + 16.62 + 2×16.43 = 72.59 s.

### One-core H FFT benchmark: skipped columns vs FFTW (issue #97)

The committed example `crates/tenro-planewave/examples/bench_fft_h.rs` separates empty-column skipping from the `tenferro-fft` backend (RustFFT vs optional FFTW through `tenferro-fft/fftw`) on one thread (`CpuEngine::serial()`, no pool inside the transform) for the 27³ `stage2-gate-nc-lda` box (2-atom diamond Si, 537 plane waves) and the 132³ size-M box (128-atom 4×4×4 diamond Si supercell, 50 Ry, 103,379 plane waves, as in #93). Both boxes are constructed in-memory so the command runs unchanged on `evo` and `evo2` without dataset files:

```sh
taskset -c 0 cargo run --release -p tenro-planewave --example bench_fft_h -- --warmup 5 --iters 25
# With FFTW (set LD_LIBRARY_PATH or --fftw-dir if libfftw3.so.3/libfftw3f.so.3 are outside the system search path):
taskset -c 0 cargo run --release -p tenro-planewave --features fftw --example bench_fft_h -- --warmup 5 --iters 25
```

Measured on `evo` (`shinaoka-EVO-X1Pro`, AMD Ryzen AI 9 HX 470, pinned to CPU 0 via `taskset -c 0`, governor `performance`, boost enabled, load average 4.0 on 12 cores; RustFFT 6.4.1; FFTW 3.3.11 from `/tmp/evo-w8-ref/sirius-deps/lib`, compiled with SSE2+AVX only, no AVX2/FMA/AVX-512; `--warmup 5 --iters 25`, median ms per single 3D transform; skipped and FFTW outputs checked against full-box RustFFT to `< 1e-12`):

- **27³ (`n_g = 537`)**: active 1D lines per direction are axis 0 `85/729` (11.66%), axis 1 `297/729` (40.74%), axis 2 `729/729` (100.00%), total `50.80%`.
- **132³ (`n_g = 103,379`)**: active 1D lines per direction are axis 0 `2,905/17,424` (16.67%), axis 1 `8,580/17,424` (49.24%), axis 2 `17,424/17,424` (100.00%), total `55.30%`.

| Box | Variant | Forward (ms) | Backward (ms) | Sum (ms) | Speedup vs full RustFFT (fwd / bwd) |
|---|---|---:|---:|---:|---:|
| 27³ | `full_rustfft` | 0.0465 | 0.0541 | 0.1006 | 1.00× / 1.00× |
| 27³ | `skipped_rustfft` | 0.0294 | 0.0283 | 0.0577 | 1.58× / 1.91× |
| 27³ | `full_fftw_estimate` | 0.1348 | 0.1398 | 0.2746 | 0.35× / 0.39× |
| 27³ | `skipped_fftw_estimate` | 0.0765 | 0.0754 | 0.1519 | 0.61× / 0.72× |
| 27³ | `full_fftw_measure` | 0.1306 | 0.1345 | 0.2651 | 0.36× / 0.40× |
| 27³ | `skipped_fftw_measure` | 0.0745 | 0.0725 | 0.1470 | 0.62× / 0.75× |
| 132³ | `full_rustfft` | 13.7882 | 14.4348 | 28.2231 | 1.00× / 1.00× |
| 132³ | `skipped_rustfft` | 8.7982 | 8.1988 | 16.9970 | 1.57× / 1.76× |
| 132³ | `full_fftw_estimate` | 29.4040 | 28.1795 | 57.5835 | 0.47× / 0.51× |
| 132³ | `skipped_fftw_estimate` | 18.1782 | 16.6993 | 34.8775 | 0.76× / 0.86× |
| 132³ | `full_fftw_measure` | 21.5718 | 21.8119 | 43.3837 | 0.64× / 0.66× |
| 132³ | `skipped_fftw_measure` | 12.5547 | 11.8003 | 24.3550 | 1.10× / 1.22× |

Skipping empty lines along axes 0 and 1 gives a 1.57×–1.91× per-direction speedup on both RustFFT and FFTW at both 27³ and 132³, close to the line-count ratios (1/0.508 = 1.97× and 1/0.553 = 1.81×). Through `tenferro-fft`'s current per-axis 1D `plan_many` path with this SSE2/AVX-only FFTW 3.3.11 build, FFTW is slower than RustFFT 6.4.1 (which uses AVX2+FMA at runtime).

Measured on `evo2` (job 10762, EVO-X2, boost off, governor `performance`, 2942-2987 MHz, 16 CPUs, rustc 1.100.0, RustFFT 6.4.1, FFTW 3.3.11 conda-forge built with SSE2+AVX only, checkout `1525aa22`, `taskset -c 0`, `--warmup 5 --iters 25`, median ms per single 3D transform):

| Box | Variant | Forward (ms) | Backward (ms) | Speedup vs full RustFFT (fwd / bwd) |
|---|---|---:|---:|---:|
| 27³ | `full_rustfft` | 0.0834 | 0.0956 | 1.00× / 1.00× |
| 27³ | `skipped_rustfft` | 0.0519 | 0.0487 | 1.61× / 1.96× |
| 27³ | `full_fftw_measure` | 0.2109 | 0.2241 | 0.40× / 0.43× |
| 27³ | `skipped_fftw_measure` | 0.1202 | 0.1205 | 0.69× / 0.79× |
| 132³ | `full_rustfft` | 18.38 | 19.81 | 1.00× / 1.00× |
| 132³ | `skipped_rustfft` | 11.89 | 11.16 | 1.55× / 1.78× |
| 132³ | `full_fftw_estimate` | 45.40 | 43.11 | 0.40× / 0.46× |
| 132³ | `full_fftw_measure` | 30.34 | 31.87 | 0.61× / 0.62× |
| 132³ | `skipped_fftw_measure` | 18.41 | 17.45 | 1.00× / 1.14× |

Same conclusion as on `evo`: skipping empty lines gives 1.55×–1.96× per direction and FFTW with SSE2/AVX only is slower than RustFFT; active line fractions are 27³ 11.66/40.74/100 % (50.80 % total) and 132³ 16.67/49.24/100 % (55.30 %), same as on `evo`.

## What is missing below

Checked on 2026-12-28 (tenferro-rs fdb685c1d, tenferro-sci-rs 9f8f3f9, pencil-rs `dev` be9dd36).

| Need | State | Where |
|---|---|---|
| Batched FFT, GEMM, Cholesky, eigh on CUDA (c64, f64) | available | tenferro, tenferro-fft |
| Writing into caller buffers | GEMM yes; other operations in progress ([tenferro-rs#3349](https://github.com/tensor4all/tenferro-rs/issues/3349)) | tenferro |
| Orthonormalization and eigh without allocation at changing sizes | not checked; T0.4 (CPU) and T5.0 (GPU) test the loop Gram, orthonormalize, eigh, rotate, including loss of rank | tenferro, or an adapter in `tenro-planewave` |
| Local batched FFT that skips zero columns | missing ([tenferro-sci-rs#402](https://github.com/tensor4all/tenferro-sci-rs/issues/402), with the 27³/132³ measurements) | tenferro-fft or `tenro-planewave` |
| Distributed sphere FFT over the communicator of a column | missing; not needed for the first version (variant (a) chosen in step 0.13), needed if variant (c) is chosen for more ranks than bands | pencil-rs |
| MPI collectives on tensors | host point-to-point only ([tenferro-rs#2655](https://github.com/tensor4all/tenferro-rs/issues/2655)) | tenferro-mpi |
| Block Davidson for generalized problems | re-exported but not validated; one process | `tenro-planewave::eigen` |
| Large distributed subspace eigenproblem | CPU version exists, tuning open ([dlinalg-rs#14](https://github.com/tensor4all/dlinalg-rs/issues/14)) | dlinalg-rs |
| Distributed products AB and AᴴB | panel products available ([dlinalg-rs#35](https://github.com/tensor4all/dlinalg-rs/pull/35)); COSMA schedule planned ([dlinalg-rs#44](https://github.com/tensor4all/dlinalg-rs/issues/44)) | dlinalg-rs |
| User-written device kernels | open (decision 17) | T5.0, or the GPU prototype |
| Distributed FFT on device buffers, GPU-aware MPI | missing; needed for several GPUs, after stage 5 | pencil-rs, tenferro-mpi |
| AMD GPUs | not supported | later |
