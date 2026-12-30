# Performance

## Targets

| Order | Target | Parallelism |
|---|---|---|
| 1 | CPU, one node and several nodes | threads (threadteam) and MPI |
| 2 | One GPU | the whole calculation on one device, one process |
| Last, if needed | Several GPUs in one calculation | MPI, with GPU support added to pencil-rs |

The main use is many small calculations. A machine with several GPUs then runs one calculation per GPU, which needs no
communication between devices. Layouts are chosen for the first two targets from the start; kernels are written for the CPU first.
Large systems on several GPUs come last. They reuse the distribution over ranks below, with device buffers in the exchanges.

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

- Wavefunctions: `[G, spinor, band]`, column-major, complex; one block per k point and spin. The spinor axis has length 1 or 2.
- Projectors: `[G, projector]` in chunks of atoms, as in SIRIUS, to bound the memory.
- Dense-grid fields: real; distributed over ranks as a pencil-rs array in MPI runs.
- On-site data: `[pair, component, atom]`, grouped by species, so that all atoms of a species form one batch.

### Full sphere and Γ

Two modes, chosen once per calculation and part of the type of a wavefunction block:

- **Full**: complex coefficients on the whole sphere; ordinary complex inner products. Always valid.
- **Real Γ**: only for k = 0, collinear or unpolarized, with a real Hamiltonian. Half of the sphere is stored for real orbitals. The inner product is real:
  $\langle a|b\rangle = 2\,\mathrm{Re}\sum_{G>0}a_G^*b_G + a_0b_0$, where the sum runs over one of each pair ±G and $a_0$ is real. GEMMs are real GEMMs on the
  coefficients as pairs of reals, with a correction for G = 0. Two bands share one complex FFT; an odd last band goes alone. Spinors and overlaps for Wannier functions never use this mode; runs for Wannier functions use the full sphere also at Γ.

Projections, overlaps, H, S, residual norms and densities of the Γ mode are tested against the full mode.

### Batches over k points

For small cells one k point does not fill a GPU. The number of plane waves differs between k points, but the FFT box does not.
Therefore blocks of several k points use padded arrays `[G_max, spinor, band, k]`, with the true length of each k point kept beside them:

- FFT: any set of (band, k) pairs forms one batch. Each k point has its own map from the sphere to the box.
- GEMM: rows beyond the true length are zero, so inner products are unchanged. The padding costs the spread of the sphere sizes.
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

Proposed and provisional (decision 14): this is the baseline that steps 0.14 and 0.15 compare with the alternative below. The layout over ranks is chosen for large parallel runs, from the communication, the memory and the largest usable number of
ranks at a target size. Timings of small boxes or of one node do not choose it; they set only local parameters (last paragraph of this section).

A k group has $P = M K$ ranks: $K$ **band groups** of $M$ ranks each. Two layouts of a wavefunction block are used:

| Layout | A rank holds | Used for |
|---|---|---|
| **G layout** (permanent) | $1/P$ of the G vectors, all bands of the block | GEMM, projections, inner products, residuals |
| **FFT layout** (temporary) | $1/M$ of the G vectors in whole columns, the bands of its band group | local potential, density |

- The G layout is nested in the FFT layout: whole columns are divided by weight into $M$ parts, then the rows of each part among $K$ permanent owners. Part $m$ of $M$ is the union of $K$ parts of the G layout, so the change of layout is an all-to-all among the $K$ ranks with the same $m$, not among all $P$.
- Good balance does not follow from the nesting: coefficients, columns, output planes and active bands are different weights. A grid is accepted with the largest and smallest load per rank and per node in both layouts, also for skewed cells and the half sphere at Γ.
- Inside a band group, one FFT is shared by $M$ ranks: 1D transforms on the sphere columns, one exchange among $M$ ranks, 2D transforms on the planes.
- $M = 1$ gives whole FFTs of distributed bands, $K = 1$ gives sphere columns only. Both, and everything between, are the same code path with other $M$ and $K$.
- **A band group stays inside one node.** The exchange inside an FFT is then not on the network. Bands and k points are what is divided over nodes.
- **Threads first inside a node.** The default is $M = 1$: one rank per NUMA domain, or per node if that is measured to be better, with a thread team over the bands of the rank. Threads then do what a band group of several ranks would do, without an exchange, with fewer ranks and larger messages on the network, and with one copy of the potential per rank. $M > 1$ is used only where it is measured to be better, for example with fewer bands than ranks times threads.
- This needs every part of the local operator to run on the thread team, including packing, unpacking and transposition. In the one-node results of T0.3 (96³, 16 bands, variant (b)) the FFTs gain a factor of 12.6 from 1 to 16 threads over bands (478 to 38 ms), but the exchange gains nothing (38 to 37 ms): in this prototype it runs on the calling thread only, outside the team, like the internal transposition (about 32 ms). Together they are about 70 of 108 ms. Four ranks with four threads each were the fastest setting of variant (c) (31 ms, against 82 ms with one rank and 16 threads inside the FFT), so the best setting is still to be measured with $M = 1$ and threads over bands (variant (a)).
- The array shape `[G, spinor, band]` is the same in both layouts, and so is every interface above the local operator.

Volume per band and direction, as a fraction of the FFT box, for a sphere radius of 1/4 of the box edge. These are averages for balanced parts and full complex states. They are not bounds: the volume of the critical rank is counted from the ownership maps, and traffic inside a node is counted separately from that on the network.

| Exchange | Among | Volume | Nonempty work on every rank needs |
|---|---|---|---|
| G layout to FFT layout | $K$ ranks | $\frac{4\pi}{3}\frac{1}{64}(1-\frac1K) \approx 0.065\,(1-\frac1K)$ | $K \le$ bands transformed in this phase; with band pairs at Γ, half of them, rounded up |
| inside the FFT | $M$ ranks | $\frac{\pi}{16}(1-\frac1M) \approx 0.20\,(1-\frac1M)$ | $M \le$ usable columns, output planes and ranks of a node |

- **Real Γ:** the coefficients per orbital are about half (the self-conjugate one is counted once). The exchange inside the FFT is counted per transform: a pair of bands shares one, an odd last band has its own.
- **Spinors:** two components per band move together; they do not double the number of bands to divide.
- **Locked bands:** the bands that are transformed are fewer in late Davidson steps than for the density. The limits hold for each phase. Active bands are divided again over the band groups in each application; locked bands keep their place in the G layout, because orthogonalization and rotation still need them.
- **Density and potential:** each band group sums its bands on its own planes; the parts are then summed over the band groups and k groups to the owners of the dense field, with an explicit change of layout where the slabs or G lists differ. The potential takes the way back.

**Sums over the k group.** The amplitudes $P=\beta^\dagger\psi$ (projectors × bands × components; chunks bound the memory, not the traffic), the Gram matrices with active and locked bands, and the norms are summed over all $P$ ranks. They, or the eigenproblem, may limit the scaling before the FFT does.

- **The eigenproblem has its own set of ranks**, chosen independently of $M$ and $K$; it may be smaller than the k group.
- The size that counts is the largest Davidson dimension $n$ (retained and expansion vectors), not the number of bands. One complex f64 matrix with $n=10^4$ takes 1.6 GB; H, S, the Ritz vectors and the workspace are separate. If replicated, every rank holds them.
- Large subspace matrices are reduced panel by panel, in a fixed order, to the tiles of the eigensolver ranks, without a send buffer of $n^2$ numbers. The Ritz vectors come back in panels that rotate ψ, Hψ and Sψ; no rank gathers all of them. Tiles remove the copies, not the sum over G or the delivery of the panels: both are in the model.

**The alternative: a permanent G × band layout.** The bands of the G layout are divided too. Payloads and local memory are smaller, but Gram matrices and rotations then exchange panels between bands. It is compared with the baseline in step 0.14 at the target size, by the complete solver step and not by the FFT alone. Until then no interface of the solver assumes that a rank holds all bands (`BlockMetric`, `BlockOperator`).

**Small benchmarks choose only:** the number of bands per FFT batch, threads per rank, ranks per node, and $M$ within a node. The one-node results of T0.3 are used in this way and are no evidence for the layout over nodes.

Other codes, from papers and manuals (for GPL codes and VASP nothing else was used) and, for SIRIUS, its source. They show what has been tried, not that this grid is the best at our size.

| Code | Layout |
|---|---|
| Qbox | process grid over G, bands, k points and spin; FFT communication along the first dimension only ([roadmap 2022](https://arxiv.org/abs/2209.12747), section on Qbox) |
| ABINIT | bands × FFT grid; transposition within one line of the grid ([Bottin et al. 2007](https://arxiv.org/abs/0707.3405), section 4) |
| CASTEP | a talk proposes a logical grid with sides of about $\sqrt P$, because the all-to-all of the FFT limits the scaling ([slides](https://lancaster.ac.uk/staff/drummonn/PAX-HPC_Lancaster/exascale_dft.pdf)) |
| VASP | `NCORE` ranks share the FFT of one band; for MPI runs the advice is at most the cores of a node. With OpenMP or GPUs it is 1 ([manual](https://vasp.at/wiki/NCORE)) |
| QE | G vectors, with further levels; for GPUs the paper finds it often feasible to keep the whole division over G inside one GPU ([Carnimeo et al. 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10601483/), section 2.6) |
| PWDFT | whole FFTs of distributed bands, G layout for GEMM, all-to-all between them; in this layout at most one rank per band ([2019](https://arxiv.org/abs/1905.01348), section 3); the dense eigensolver on fewer ranks, because it became slower with more ([2024](https://arxiv.org/abs/2406.10765), section III-D) |
| SIRIUS | permanent [N × 1], redistributed to [M × K] for the FFT ([`wave_functions.hpp`](https://github.com/electronic-structure/SIRIUS/blob/34057b2d/src/core/wf/wave_functions.hpp)); with `fft_mode = "serial"`, the default of its input schema, the FFT communicator is one rank, so M = 1 ([`simulation_context.hpp`](https://github.com/electronic-structure/SIRIUS/blob/34057b2d/src/context/simulation_context.hpp)) |

### One owner for everything

Every quantity that is summed or updated has exactly one owner. Copies are read-only and are made after the update. This rule prevents double counting.

| Data | Owner | Read-only copies |
|---|---|---|
| Coefficients $c_{G n}$ of a block | in the group, one rank per G vector (G layout). For the local part and the density the block is moved to the FFT layout of the process grid and back | — |
| Ritz values, band norms | result of a sum over the group | identical on all ranks of the group |
| Subspace matrices | small: result of a sum over the group. Large: one rank per tile, reduced directly to it; solved by dlinalg-rs, and the rotation goes back to the G layout tile by tile | small: all ranks of the group. Large: none |
| Projector amplitudes $P=\beta^\dagger\psi$ | result of a sum over the group | identical on all ranks of the group |
| Occupations, chemical potential | one global calculation from all eigenvalues | all ranks |
| Dense fields: density, magnetization, potentials, in real space and G space | one rank per part of the grid, among the **grid ranks**: a chosen subset of all ranks, up to all. For small cells it is smaller | none on the dense grid |
| $V_{\mathrm{eff}}$ on the wavefunction box | derived from the dense field | every group: per rank the full box (whole FFTs) or its part (distributed FFT) |
| $\rho^a_{ij}$, D, on-site energies of atom a | one rank per atom, among all ranks | D: all ranks that hold projectors of a, in all groups. $\rho^a_{ij}$: where the augmentation charge is formed |
| Mixer history | with the owners of the dense fields and of the atoms | coefficients of the mixing on all of them, from globally summed inner products |

**Weights.** `scf-tools` returns two arrays with different types: the occupation of the level $f_{nk}$ and the integration weight $F_{nk}=w_kf_{nk}$. $F$ is the $f_n$ of the book and is the only one used in density,
$\rho_{ij}$, band sum and derivatives. The weight $w_k$ appears nowhere else, except once in the entropy.

**Half spectra.** A partner that is not stored contributes the complex conjugate: a pair gives 2 Re z. This holds also for D, whose sum is real (test: a sine potential and an even Q give zero). If the dense grid uses real-to-complex FFTs, sums over G in the table need the weights of that layout: 2 inside, 1 on the planes 0 and N/2 of the compressed axis, where both partners are
stored. This is a different rule from that of the Γ mode of wavefunctions. Tests with a cosine along and across the compressed axis.

### Exchanges

| When | Step | Exchange |
|---|---|---|
| Each application of H and S | local part | block to the FFT layout and back |
| | nonlocal part | sum of the local parts of P over the group; then each rank forms its rows of $\beta DP$ and $\beta qP$ without further exchange. H and S share the sum |
| Each solver step | subspace matrices, norms | sum over the group (`BlockMetric`) |
| Density | smooth part | each rank accumulates its bands (whole FFTs) or its part of the box (distributed FFT); sum over bands, k points and spins into the G components of the wavefunction box; these go to the owners of the same G on the dense grid |
| | $\rho^a_{ij}$ | P is replicated in a group, so **one** rank contributes for each (k, spin, band, atom); sum over all ranks to the owner of the atom |
| | symmetrization | G components and $\rho^a_{ij}$ go to the owners of their images |
| | augmentation charge | $\rho^a_{ij}$ to the owners of the dense G vectors; each adds the charge of all atoms at its G vectors |
| Mixing | inner products | one global sum over the owners per batch; two dependent batches per step once there is history |
| Potential | Hartree, XC, gradients | distributed FFTs of the grid ranks |
| | augmentation part of D (adjoint of the augmentation charge) | the owners of the dense G vectors contract $V_Q$ with $Q_{ij}(\mathbf G)$ over **all** dense G vectors they own; the parts are summed to the owner of the atom |
| | on-site part of D | owner of the atom, on the symmetric angular grid of the book; with its shortcut where the book allows it, average over equivalent atoms and rotations (exchange between their owners); then D is sent out |
| | $V_{\mathrm{eff}}$ for the wavefunctions | components inside the wavefunction box to every group: the adjoint of the step of the smooth density |
| Energy, forces, stress | replicated scalars: $F_{nk}\varepsilon_{nk}$, entropy, Ewald | added once, by the global occupation calculation or one named rank |
| | sums over G vectors: kinetic energy and its strain derivative, terms of the dense grid | each owner adds its G vectors |
| | projector derivatives $(\partial\beta^\dagger\psi)^\dagger(D-\varepsilon q)P$ | $\partial\beta^\dagger\psi$ is a local part over the G vectors of a rank, P is the complete sum: **every** rank of the group contracts its part with P, and all parts are added |
| | products of complete P only | one rank per (k, spin, band, atom), as for $\rho^a_{ij}$ |
| | on-site terms | the owner of the atom |
| | total | one global sum over these contributions; then forces and stress are symmetrized with the group of the k reduction |
| Wannier overlaps | $M(\mathbf k,\mathbf b)$ | the group of k owns the link. It receives the coefficients of k + b, matched by the identity of G **including the shift** by a reciprocal vector, never by row number, and the amplitudes P of k + b. Smooth part: sum over the group; atom part: one rank per atom |
| | $A(\mathbf k)$ | SCDM points: selected once per spin in one group and sent to all; the rest is inside the group of k: smooth part summed over the group, atom part from one rank per atom |
| | localization | M, A and eigenvalues to all ranks or to one; first version: one process |

The two boxes differ if `ecutrho` > 4 `ecutwfc`. The sum over P in every application belongs to the kernel and is part of T0.4 and T2.3.

### Tests

- Each exchange that has an adjoint is tested with it: smooth density with $V_{\mathrm{eff}}$ on the box, augmentation charge with the augmentation part of D, with random fields that are nonzero outside
  the wavefunction box.
- $\rho^a_{ij}$, augmented density, D, forces, stress and every energy term by itself (including the entropy) of two groups of two ranks agree with a serial SCF: once norm-conserving, once ultrasoft and once PAW, the last two with unequal boxes,
  with bands and G vectors on both ranks of a group, projectors nonzero on both, and atoms owned by ranks of different groups.

## Distributed FFT: pencil-rs

[pencil-rs](https://github.com/tensor4all/pencil-rs) provides the distributed FFT on CPUs. For the **dense grid** (density, Hartree, GGA
gradients) `MpiFftPlan` with `rfftn` can be used as it is.

For **wavefunctions** only a sphere of coefficients is nonzero. For a box that holds products of two wavefunctions exactly, the sphere radius is
1/4 of the box edge. There are three candidates. The process grid above combines the first (over nodes) and the third (inside a node); the second stays in the benchmark for comparison and is
proposed for the dense grid only:

| | whole FFTs of distributed bands | full box, pencil-rs | sphere columns only |
|---|---|---|---|
| From the G layout of GEMM to that of the FFT | the sphere, once | the sphere, once | the sphere, once (none if the columns are the GEMM layout) |
| Exchanges inside the FFT | none | the box, once per change of axis | $\pi/16 \approx 0.20$ of the box, once |
| 1D transforms (full box = 1), empty lines skipped along the first axis only | 0.73 | 1 | — |
| the same, skipped along the first and second axis | 0.57 | — | 0.57 |
| Scales to more ranks than bands | no | yes | yes, up to the number of planes |
| State | benchmark in `bench/fft`; skipping empty columns in `tenferro-fft` missing | available in pencil-rs | benchmark in `bench/fft`; distributed sphere plan missing in pencil-rs |

The counts are for an ideal sphere in a cubic box: $(\pi/16+1/2+1)/3$ and $(\pi/16+1+1)/3$. Exchanges are counted per direction. The numbers are operation counts, not timings. Latency, message sizes and cache use can reverse the order. **Task T0.3 measures all three**
for small and large boxes and rank counts, including at least two nodes for the large box, as complete round trips that start and end in the same G layout; the result decides whether a sphere plan ($M > 1$) is written. If it is, it belongs in pencil-rs, because it needs only a set of
columns and no physics. The first candidate also defines the single-node and the GPU case.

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
over the real type.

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

## What is missing below

Checked on 2026-12-28 (tenferro-rs fdb685c1d, tenferro-sci-rs 9f8f3f9, pencil-rs `dev` be9dd36).

| Need | State | Where |
|---|---|---|
| Batched FFT, GEMM, Cholesky, eigh on CUDA (c64, f64) | available | tenferro, tenferro-fft |
| Writing into caller buffers | GEMM yes; other operations in progress ([tenferro-rs#3349](https://github.com/tensor4all/tenferro-rs/issues/3349)) | tenferro |
| Orthonormalization and eigh without allocation at changing sizes | not checked; T0.4 (CPU) and T5.0 (GPU) test the loop Gram, orthonormalize, eigh, rotate, including loss of rank | tenferro, or an adapter in `tenro-planewave` |
| Local batched FFT that skips zero columns | missing | tenferro-fft or `tenro-planewave` |
| Distributed sphere FFT over a given communicator ($M > 1$ of the process grid) | missing; needed only if T0.3 says so | pencil-rs |
| MPI collectives on tensors | host point-to-point only ([tenferro-rs#2655](https://github.com/tensor4all/tenferro-rs/issues/2655)) | tenferro-mpi |
| Block Davidson for generalized problems | re-exported but not validated; one process | `tenro-planewave::eigen` |
| Large distributed subspace eigenproblem | CPU version exists, tuning open ([dlinalg-rs#14](https://github.com/tensor4all/dlinalg-rs/issues/14)) | dlinalg-rs |
| User-written device kernels | open (decision 17) | T5.0, or the GPU prototype |
| Distributed FFT on device buffers, GPU-aware MPI | missing; last stage, if needed | pencil-rs, tenferro-mpi |
| AMD GPUs | not supported | later |
