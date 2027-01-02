# Architecture

## When to make a crate

A part becomes a crate only if at least one of these holds. Everything else is a module.

1. Others use it alone.
2. Its heavy dependencies differ (needs MPI or a GPU, or does not).
3. More than one electronic-structure method uses it.

## Crates

| Crate | Contents | Depends on | MPI / GPU |
|---|---|---|---|
| `tenro-atomdata` | dataset readers, internal dataset form, radial grids and integrals, spherical Bessel transforms, real harmonics and their rotations, Gaunt coefficients, transforms of the augmentation functions Q(G) and Q(b) | — | no / no |
| `tenro-crystal` | cell, k mesh, symmetry operations, atom maps and shifts (moyo), Ewald energy, force and stress | — | no / no |
| `tenro-scf-tools` | occupations and chemical potential, Anderson mixing over a vector space given by the caller | — | no / no |
| `tenro-wannier` | b vectors, disentanglement, localization, interpolation, Wannier90 files | `crystal` | no / no |
| `tenro-onsite` | on-site energies, their derivatives, precomputed tensors; PAW species only | `atomdata` | no / optional |
| `tenro-planewave` | everything that touches the plane-wave layout (below) | `atomdata`, `crystal` | yes / yes |
| `tenro` | SCF driver, bands, relaxation, PAW overlaps for Wannier functions, input and output; binary `tenro-cli` | all | yes / yes |

External: tenferro (tensors, GEMM, eigensolvers, FFT), tsci-specials (special functions), pencil-rs (distributed FFT), dlinalg-rs (distributed matrix products and eigensolver, with MPI only), threadteam,
rsmpi-rt, xcx (functionals), moyo.

Modules of `tenro-planewave`, in dependency order:

```text
comm      communicator trait: one rank, simulated ranks, MPI
sphere    G and k+G spheres, columns, maps to FFT boxes, distribution
fft       wavefunction and dense-grid transforms; the variants of performance.md
fields    dense-grid and G-space fields; map between the wavefunction box and the dense box and its adjoint, across ranks
atoms     projector tables, blocks in chunks by atom ranges, augmentation functions, structure factors
operator  block application of H and S
eigen     block Davidson; knows only the traits BlockOperator and BlockMetric
metric    inner products and norms with the weights of the sphere mode; BlockMetric: one rank with tenferro;
          with MPI the adapter to dlinalg-rs
density   valence density, occupation matrices, augmentation charge, symmetrization
          (operations from crystal, rotation of harmonics from atomdata)
potential Hartree, local, XC
forces    force and stress terms
```

This crate is large on purpose: these modules share the layouts, which will change while the speed is tuned. `eigen` does not use the other
modules, so it can leave later.

`operator` never sees whether an atom is PAW. It receives D and q. `density` returns the occupation matrices; the driver passes them to
`tenro-onsite` and adds the result to D. So `planewave` and `onsite` do not depend on each other.

## Rules that keep later separation cheap

1. Dependencies follow the table. `atomdata`, `crystal`, `scf-tools` and `wannier` never depend on `planewave` or MPI.
2. Tests and test data live in the crate, and CI runs each crate alone.
3. Each crate states its licence.
4. There is no common utility crate and no context object. Options are small structs passed by the caller.

## Lifetimes of data

| Lifetime | Examples | Rebuilt when |
|---|---|---|
| Species | radial tables, Gaunt data, on-site tensors | never; the q range of a table is extended when a cell needs it, before the cell is evaluated |
| Basis | integer G lists of the spheres, FFT plans, layout over ranks | a new cutoff or an explicit new basis. **Not** when the cell changes during a relaxation: energy and stress belong to a fixed set of plane waves |
| Cell | Cartesian k + G, kinetic energies, radial tables at the new lengths, Q_ij(G) of each species without phase, volume factors | the cell changes |
| Atoms | phases, projector blocks, sums over atoms (total V_loc(G), core density), Ewald terms | the atoms or the cell move |
| SCF step | V_eff, D, wavefunctions, density | every step |

During a run with a fixed basis and changing cell only operations are used that map every retained G list onto the list of the image k point. A strain can make the cell more symmetric than the basis.
The first version uses the group of the start structure and never adds an operation. An operation is also lost for the k mesh when its rotation in space no longer maps the angular grids of the on-site XC onto each other. When a strain or a displacement removes one, stars of k points split: the run then continues on the full mesh, whose G lists
are derived from the start structure.

SIRIUS keeps all of them in one `Simulation_context`. Here they are separate types, so the borrow checker prevents use of stale data.

## Data types

Names are provisional; the shapes are the contract. Arrays are column-major.

```rust
/// One species after reading, independent of the file format.
pub struct Species {
    pub kind: DatasetKind,                   // NormConserving | Ultrasoft | Paw; from the header, never inferred from optional data
    pub grid: RadialGrid,
    pub projectors: Vec<Channel>,            // l, optional j, radial function
    pub local: LocalPotential,
    pub core: Option<CoreDensity>,
    pub augmentation: Option<Augmentation>,  // Pairwise { cutoff_index, q_ijl } | Shape { cutoff_index, g_l, delta_ijl }
    pub paw: Option<PartialWaves>,
    pub convention: Convention,              // Augmented | Separate
    pub d_ion: Matrix, pub z_valence: f64, pub nuclear_charge: f64,
    pub xc: XcLabel, pub atomic: AtomicGuess, pub provenance: Provenance,
}

pub enum SpinMode { Unpolarized, Collinear, Spinor }

pub struct KsId { k: usize, spin: usize }
pub enum GSphere { Full, RealGamma }         // performance.md, "Full sphere and Γ"

/// Wavefunctions of one or more k points: [G_local_max, n_spinor, band_local, slot]. The block of this rank in the
/// process grid G × bands (performance.md, "Process grid of a k group"); on one rank it is the whole block.
pub struct WaveBlock<T> {
    data: Tensor<Complex<T>>, sphere: GSphere,
    slots: Vec<KsId>,        // which k and spin each slot holds
    grid: Arc<ProcessGrid>,  // row and column communicators; 1 x 1 in a serial run
    g_owner: Arc<GMap>,      // global index of each local row, indexed by KsId (not slot position)
    band_owner: BandMap,     // global identity of each local band, per slot (block-cyclic). The table of all bands with
                             // owner and lock state is the same on all ranks of the k group; the list of local bands
                             // only within a column. `apply` keeps the map, `rotate` takes the map of its output.
                             // For a basis block the global band id is the basis column index.
    n_g: Vec<usize>,         // rows on this rank per slot; the rest is padding
    dim: Vec<usize>,         // independent coefficients over all ranks per slot
    n_band: Vec<usize>,      // valid local band columns per slot, including locked ones; unlocked count is n_unlocked(s)
}

/// On-site matrices of all atoms of one species: [pair, component, atom], pairs packed (i <= j).
/// component = 1 (unpolarized), 2 (collinear), 4 (spinor: charge and three magnetization parts).
pub struct OnsiteBatch { species: SpeciesId, data: Tensor<Complex64> /* f64 where real */ }

/// Inner products over all plane waves of a k group: weights of the sphere mode, the sum over G vectors and spinor
/// components on all ranks, and the delivery of bands that other process columns own are inside. `eigen` never forms a product, a norm or a decision from local rows or local bands.
pub trait BlockMetric<T> {
    /// A^† B per slot. `out` is either replicated on the group (small problems) or distributed in
    /// tiles (large ones); then no rank ever holds the whole matrix.
    fn gram(&self, a: &WaveBlock<T>, b: &WaveBlock<T>, out: &mut SubspaceBlock<T>) -> Result<()>;
    /// Solves the projected problem in the layout of `h`; `z` stays in that layout.
    fn solve(&self, h: &SubspaceBlock<T>, s: Option<&SubspaceBlock<T>>, z: &mut SubspaceBlock<T>, e: &mut RitzValues) -> Result<()>;
    /// x = a Z for psi, H psi and S psi. Collective: a rank owns rows of some bands of `a`, and only tiles of `z`.
    /// Workspace is bounded; no rank gathers all of `z` in the distributed layout.
    fn rotate(&self, a: &WaveBlock<T>, z: &SubspaceBlock<T>, x: &mut WaveBlock<T>) -> Result<()>;
    /// `out` is [band_local, slot], on the device of the block.
    fn norms_sq(&self, a: &WaveBlock<T>, out: &mut Tensor<T>) -> Result<()>;
}

pub trait BlockOperator<T> {
    /// Writes H psi and S psi for a block. `s` is None when S = 1 for all species.
    /// The k points and spins are those of `psi.slots`; the outputs must have the same slots.
    fn apply(&mut self, psi: &WaveBlock<T>, h: &mut WaveBlock<T>, s: Option<&mut WaveBlock<T>>) -> Result<()>;
    /// Diagonals of H and S for the preconditioner (at Γ with real wavefunctions one common value for cosine and sine) for the slots of `slots`, [G_local_max, spinor, slot]: the rows of this rank, on the device of the block.
    /// Written into buffers of the caller; needed again only when the slots or the potential change.
    fn diagonals(&self, slots: &[KsId], h: &mut Tensor<T>, s: Option<&mut Tensor<T>>) -> Result<()>;
}
```

Consequences of one formulation for speed: a species without augmentation adds nothing to S and to the augmentation charge; a species without
partial waves is not passed to `tenro-onsite`. The transforms of pair functions are in `atomdata`, because ultrasoft species need them too. There are two
tables with separate names and types: the **augmentation** transform (function of the file, used in the SCF) and the **overlap** transform (all-electron minus smooth partial waves,
used for Wannier functions). For ultrasoft data the second is the first, also if the file contains partial waves; and such waves never switch on the on-site energy (`kind` decides). They agree only at zero. The test is made once per species, not per atom. If S = 1 for all species, the solver skips every product
with S.

## Eigensolver and distributed products

Decisions 20 and 21. The equations are in the book (Eigensolver and SCF; Operations on divided wavefunctions).

**Solver.** `eigen` takes start vectors, the number of requested states and tolerances, and returns Ritz values, vectors, residual norms and a convergence status for each band.

- For the basis V it keeps HV and, if S ≠ 1, SV, and rotates the three sets with the same Z. The projected overlap is left out only while the basis is orthonormal to the required tolerance.
- Band identities survive soft locking, restart and warm start. Only the corrections (residual, preconditioner, H and S on new vectors) use the number of unlocked bands. Gram matrices, the projected problem and rotations use the real widths of the basis and of the output; softly locked vectors are part of them.

**Who owns what.**

| `tenro-planewave` | dlinalg-rs |
|---|---|
| slots, `GMap`, `BandMap`, lock state, Γ conventions, lifetimes of the workspaces, the adapter | products AB and AᴴB with their schedules, the dense eigensolver, tiles and MPI buffers |

- The adapter builds one global numbering of the rows of a slot (valid G rows and spinor components, no padding), the same for both operands. It lends the local storage where strides, owners and tile edges fit, and packs into bounded tiles otherwise.
- With $D$ the global number of coefficients and $p$, $q$ the actual widths:

| Operation | Call | Result |
|---|---|---|
| Gram, A[D,p]ᴴ B[D,q] | `gemm_adjoint_left` | C[p,q] in tiles, then to the owners of the solver grid |
| Rotation, A[D,p] Z[p,q] | `gemm` | same rows as A, columns as in the target map |
| Dense solve | generalized or standard Hermitian solver | Z stays in tiles until the rotation |

- Conditions of the two calls, checked on all ranks before each of them. All operands lie on the same product grid.

| | same tiles **and** owners | same tiles |
|---|---|---|
| `gemm_adjoint_left`, C = AᴴB | rows of A and B; columns of B and C | columns of A with rows of C |
| `gemm`, X = AZ | rows of A and X; columns of Z and X | columns of A with rows of Z |

  With the lower triangle only, C is square and its row and column tiles agree.
- Bands left after locking or compaction, or another order of the output, can break these conditions. Then the adapter moves the operand to a compatible division of the bands on the product grid, within a bounded buffer, and moves the result to the map that `rotate` was given. Z comes from the solver grid to the product grid before `gemm`.
- S enters through the operand SV and is never applied again inside `gram`. For the half sphere at Γ the real inner product of the book is used, with each weight once, and not a complex AᴴB on the stored half.
- Gram uses the full output. The output of the lower triangle only is used after it has been validated for a proven Hermitian result.
- The solver grid may be smaller than the process grid. All ranks of the k group take part in the transfers, in the same order. Where memory permits, the tiles of Z are transferred once for V, HV and SV. For large cases no rank holds a full H, S or Z.
- Maps and buffers are kept between calls and rebuilt when locking, restart, slot, grid or order of the output changes. There is no allocation per band.
- **COSMA schedule**, when dlinalg-rs has it: requested explicitly for each kind of product, planned with the memory that is really left on the node, and refused on all ranks before the exchange if it does not fit. The strategy that was used is recorded. There is no silent change of the algorithm.

## SCF driver

The mixer in `scf-tools` solves only the small least-squares problem. The vectors and their history stay where they live (host, ranks or device) behind a trait with a batch of inner products in the metric (one global sum per batch; two dependent batches per step once there is history),
linear combination and preconditioner; `tenro` implements it for `ScfState`. The preconditioner acts on the residual of the density before the mixing and can be replaced (decision 23): none and Kerker first.

The loop belongs to `tenro`, not to a shared framework. Only its parts are shared (`tenro-scf-tools`).

```rust
pub struct ScfState { density: GField, onsite: Vec<OnsiteBatch>, waves: Vec<WaveBlock<f64>>, mixer: MixerState, step: usize,
    bands: BandData /* per KsId: eigenvalues, f, F; chemical potential or highest occupied level */ }
pub struct StepReport { energy: EnergyTerms, energy_error: f64, residuals: Vec<f64>, timings: Timings }

impl Scf<'_> {
    pub fn step(&mut self, state: ScfState) -> Result<(ScfState, StepReport)>;
}
```

- `waves` is f64 at the end of every step. If an early step runs in f32, the conversion happens inside the step.
- A caller can run single steps, change the mixing, stop, write the state and continue. A restart gives the same result as an uninterrupted run.
- `step` takes the state by value and returns it; buffers are moved, not copied.
- `bands` belongs to `waves`. Forces and stress use it, and non-self-consistent runs take the reference energy from it.
- The energies are reported term by term, because this is what is compared with other programs.
- `tenro-cli` parses input, builds the typed structures, calls the drivers and writes files. It holds no physics.

## Porting from SIRIUS

At commit 035af6f, 19 directories of SIRIUS (about 71,000 of 110,000 lines) include each other in cycles, and `Simulation_context` is read deep inside
the kernels. Therefore functions are ported and the structure is not.

| Target | Source in SIRIUS | Change |
|---|---|---|
| `planewave::sphere` | `core/fft/gvec` | plain data; no FFT library handle |
| `atomdata` | `core/sht`, `core/sf`, `radial` | pure functions; **not** `core/sht/lebedev_grids.hpp` (below) |
| `planewave::atoms` | `beta_projectors`, `density/augmentation_operator` | tables from `atomdata`; derivatives from the same generator |
| `planewave::operator` | `hamiltonian/local_operator`, `non_local_operator` | batches of bands and k points |
| `planewave::eigen` | `hamiltonian/davidson.hpp`, `residuals.hpp` | no context; no LAPW branches; k blocks |
| `planewave::density` | `density/density.cpp` | no PAW radial densities |
| `onsite` | `potential/paw_potential.cpp` | Coulomb part by precomputed tensors; XC batched over atoms |
| `scf-tools` | `mixer` (stabilized Anderson) | a trait for the vector space; no fields inside |
| `planewave::forces` | `geometry` | one function per term |
| `tenro` (relaxation) | `vcsqnm` | check its own notice first; coordinates, gradients and signs are those of the book (forces and stress), not those of the source |

`lebedev_grids.hpp` is third-party code distributed through CCL, whose header asks for a citation and states no licence. It is not ported. The Gaunt routine in `core/sht/sht.hpp` calls the GNU Scientific Library (GPL); the coefficients are computed from the
published formula or by quadrature, and GSL is linked only to the reference build of SIRIUS. Lebedev rules are generated from published
orbit parameters; `sphaira-grid` (MIT/Apache-2.0) has such an implementation. Before porting any file, check that its own header does not name another origin.

Some comments in SIRIUS refer to the code of QE (GPL). Such parts are written new from published formulas, without using the SIRIUS text. Known at commit 035af6f: the Methfessel–Paxton entropy in
`dft/smearing.cpp` (names `w1gauss.f90`), the spin–orbit case in `hamiltonian/non_local_operator.cpp`, the preconditioner in `multi_cg/multi_cg.hpp`, the local-potential (V_loc) integral in `radial_integrals.cpp` (line 278), whose comment names QE as its origin. Before a file is ported, it is searched for such comments.

The first port also adds the complete licence text of its source to the package of the crate and to the released binaries (BSD-3 condition 2).

Each ported file starts with the origin (file, commit), the copyright line and `SPDX-License-Identifier: BSD-3-Clause`. A crate with such files has the licence
`(MIT OR Apache-2.0) AND BSD-3-Clause`.
