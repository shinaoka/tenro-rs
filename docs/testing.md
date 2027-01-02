# Testing

## Levels

| Level | What | Where | When |
|---|---|---|---|
| 1 | Identities, analytic values, finite differences of one function | each crate | every pull request, well under a second per test |
| 2 | One component against SIRIUS, with stored numbers | each crate | every pull request |
| 3 | Whole calculations against QE | `tenro` | nightly |
| 4 | Speed and memory gates | benchmark programs | on the reference machine, for changes of kernels |

`crates/tenro-planewave/tests/alloc.rs` can fail spuriously (4 allocations instead of 0): the count is process-wide, and the extra allocations are probably from another thread (not traced); tracked in issue #99.

Level 1 uses synthetic datasets with Gaussian radial functions. The Python scripts of the book (`check_paw_design.py`) contain such a model for both PAW
conventions; the same numbers are used as first tests in Rust.

## One term at a time

The formulation allows the terms to be switched on in this order, so that a difference is traced to one of them:

1. Norm-conserving: spheres, FFT, local and nonlocal parts, XC, Ewald, SCF.
2. Ultrasoft: S, augmentation charge, the integral of V with Q.
3. PAW: on-site energies and their derivatives.

Forces and stress follow the same order. Single terms are compared with finite differences at frozen coefficients, occupations and eigenvalues, including the overlap constraint.
Only the total is compared with finite differences of reconverged free energies: the response of the states cancels in the total, not term by term.

## Reference programs

- **SIRIUS** (component level): built from a fixed commit, with small driver programs that print D, q, Q(G), projectors and energy terms
  **together with the inputs they were computed from**, so that a component can be replayed without an SCF. Not used for the entropy of Methfessel–Paxton smearing, which is wrong there.
- **QE** (whole calculations): an unmodified release, run as a black box.
- **Wannier90** (localization): the same M, A and eigenvalues, or QE states.

Each stored number records program, version or commit, input, dataset name and hash, and the command. Regeneration is a script in the repository.

The scripts of step 0.5 are `scripts/build-sirius.py` (SIRIUS at commit `035af6f`, built out of tree with a build manifest),
`scripts/install-qe.py` (the released conda-forge `qe` binary package; QE source is never downloaded or read) and
`scripts/run-reference-sweep.py` (generates the inputs of every calculation in `datasets/calculations.toml` for both programs and
starts each combination once with a time limit, writing the table of started/failed rows). Its smearing model and width
(`--smearing`, `--smearing-width` in Ha; default Gaussian, 0.005 Ha) apply to both programs and are written into the generated
inputs and `sweep-summary.json`. The work directory, dataset cache, build trees and install prefixes are outside the repository.

The scripts of step 0.6 are `scripts/reference/sirius_reference.cpp` (the SIRIUS component driver),
`scripts/build-sirius-driver.py` (builds it out of tree against the SIRIUS install), `scripts/run-sirius-reference.py`
(regenerates the stage-2 gate records and their per-quantity manifest outside the repository),
`scripts/regenerate-level2-excerpt.py` (regenerates the small committed CI excerpt) and
`tenro_atomdata::reference` (the reader for the `tenro-reference` v1 text format). The format and record
conventions are in `docs/reference-format.md`; the repository manifest and stored path are in `reference/README.md`
and `reference/stage2-gate-manifest.tsv`. The committed excerpt `reference/level2-nc-lda.ref` contains the
`potential` and `energy-terms` records of one small norm-conserving silicon cell; the potential test falls back
to it when the full stored records are absent, and a missing excerpt is an error in CI.

The scripts and records of step 0.7 are `scripts/write-gate-case-inputs.py` (writes the committed startup
SIRIUS and QE input decks of the step-0.7 gate cases, SrVO3 and the eight isolated atoms under
`reference/gate-cases/inputs/`; `--check` verifies them), the explicit-geometry fields of
`datasets/calculations.toml` and `scripts/run-reference-sweep.py`, the per-number manifest
`reference/gate-case-manifest.tsv` and the p385.1 second-run status table `reference/gate-case-rerun.tsv`.
The manifest points at the decks actually run: `reference/gate-cases/step07-inputs/` for the step-0.7
short-part campaign (from `evo2:~/work/p357.1-tenro-step0.7/`) and `reference/gate-cases/ev-inputs/` for the
E(V) test (from `evo2:~/work/p365.1-p78.5-ev/`); `reference/gate-case-rerun.tsv` uses the startup decks under
`reference/gate-cases/inputs/`. `reference/README.md` describes the stored cases, settings and sources. No
dataset file and no QE source are in the repository.

## Tolerances against QE at equal settings

| Quantity | Target |
|---|---|
| Total energy | 0.01 mRy/atom |
| Energy differences | 0.001 mRy/atom |
| Forces | 0.01 mRy/bohr |
| Stress (QE values are converted to our sign, positive for tension, when read in; the conversion is tested with shear) | 0.05 kbar |
| Eigenvalues relative to the Fermi level (metals) or the highest occupied level (insulators) of the same SCF mesh | 0.1 meV |

These are targets. If a term cannot reach them because of a different but valid discretization, the cause is documented, and the convergence of both
programs to the same limit is shown instead.

### Silicon norm-conserving UPF projector cutoff (step 2a.8)

Decision (owner, 2026-12-31): the QE gate of the silicon SCF uses `Si.pz-vbc.UPF` (subsection below); `Si.pw-mt_fhi.UPF` remains a documented case with the cause recorded here. The 0.01 mRy/atom tolerance is unchanged.

`Si.pw-mt_fhi.UPF` has `pseudo_type="SL"`, `mesh_size="495"`, `number_of_proj="3"`, `l_max="3"`, `l_local="2"` and `core_correction="F"`. `PP_MESH` describes a 495-point logarithmic grid (`dx = 0.0243998868`, `rmax = 76.6549`, `PP_RAB = r * dx`). Each of the three `PP_BETA.i` tables has `size="495"`, `cutoff_radius_index="345"` and `cutoff_radius="1.9725555241"` (`= r[345]`), with nonzero values through index 345 and exact zeros from index 346. The UPF description therefore has a valid longer radial mesh and a projector whose support ends at index 345; the local potential table is separate.

The unmodified file misses the 0.01 mRy/atom total-energy target against QE 7.6 at equal settings (tenro -7.3067916346 Ha vs QE -14.61337023 Ry = -7.3066851150 Ha per two-atom cell, difference -0.1065 mRy/atom). The cause is how the end of the projectors at `cutoff_radius_index` is treated: tenro transforms the projector on the full mesh, including the step from the last nonzero point at index 345 to zero at 346, while QE/DFTK truncate the projector at the cutoff index and exclude that step on the unmodified file. It is not the local potential (`VlocTable` matches Simpson quadrature on refined meshes to ~1e-8 Ha), not Ewald, and not a radial-table interpolation difference of the local potential. Black-box runs on modified copies of the UPF:

| UPF | tenro (Ha) | QE (Ha) | tenro - QE (mRy/atom) |
|---|---:|---:|---:|
| original (cutoff index 345) | -7.3067916346 | -7.3066851150 | -0.1065 |
| 2x radial mesh | -7.3067625654 | -7.306694150 | -0.0684 |
| 4x radial mesh | -7.3067332597 | -7.306694075 | -0.0392 |
| 8x radial mesh | -7.3067148969 | -7.306694070 | -0.0208 |
| original mesh, cutoff index 375 (added beta values all zero) | -7.3067916346 | -7.306802855 | +0.0112 |
| 4x mesh, same cutoff radius as index 375 (cutoff index 1497) | -7.3067911007 | -7.306791110 | +0.00001 |

DFTK v0.8.2 (Julia 1.13.1, same 537 plane waves, 27^3 FFT grid, Gamma, fixed occupations, LDA-PW, Ecut 12.5 Ha = 25 Ry; UPF copies with only `pseudo_type` changed `SL` -> `NC` for the DFTK reader, numerical tables identical) term by term against tenro on the original, cutoff-375 and 4x-mesh copies (`local` for DFTK is `AtomicLocal + PspCorrection`; differences in mRy/atom):

| Term | orig tenro (Ha) | orig DFTK (Ha) | orig diff | 375 tenro (Ha) | 375 DFTK (Ha) | 375 diff | 4x tenro (Ha) | 4x DFTK (Ha) | 4x diff |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| kinetic | 4.1098290912 | 4.1098149177 | +0.01417 | 4.1098290912 | 4.1098321212 | -0.00303 | 4.1098290396 | 4.1098290372 | +0.000002 |
| nonlocal | 1.6159691312 | 1.6159731900 | -0.00406 | 1.6159691312 | 1.6159677780 | +0.00135 | 1.6159691399 | 1.6159691266 | +0.000013 |
| local | -2.9490471846 | -2.9489145325 | -0.13265 | -2.9490471846 | -2.9490626170 | +0.01543 | -2.9490465156 | -2.9490464945 | -0.000021 |
| one-electron | 2.7767510378 | 2.7768735752 | -0.12254 | 2.7767510378 | 2.7767372822 | +0.01376 | 2.7767516639 | 2.7767516693 | -0.000005 |
| Hartree | 0.8360939652 | 0.8360724216 | +0.02154 | 0.8360939652 | 0.8360963634 | -0.00240 | 0.8360938526 | 0.8360938474 | +0.000005 |
| XC | -2.5201647710 | -2.5201595117 | -0.00526 | -2.5201647710 | -2.5201648396 | +0.00007 | -2.5201647507 | -2.5201647497 | -0.000001 |
| Ewald | -8.3994718665 | -8.3994718665 | 0.00000 | -8.3994718665 | -8.3994718665 | 0.00000 | -8.3994718665 | -8.3994718665 | 0.000000 |
| total | -7.3067916346 | -7.3066853815 | -0.10625 | -7.3067916346 | -7.3068030605 | +0.01143 | -7.3067911007 | -7.3067910994 | -0.000001 |

Between DFTK's original and cutoff-375 runs (only the projector cutoff index changes; `V_loc` and the mesh are identical) DFTK moves by (mRy/atom): kinetic +0.01720, nonlocal -0.00541, local -0.14808, one-electron -0.13629, Hartree +0.02394, XC -0.00533, Ewald 0, total -0.11768. Tenro is unchanged between those two runs because its truncated projector table is already identical (beta is zero beyond index 345). The local term therefore moves through the self-consistent density response to the projector change; the nonlocal term itself changes by only -0.00541 mRy/atom. At the 4x mesh with the cutoff at the same radius the two codes agree term by term to <= 2.1e-5 mRy/atom and in total to 1e-6 mRy/atom (~1.3e-9 Ha). With cutoff index 345 tenro approaches QE's limit only at first order in the mesh spacing; moving the cutoff out makes the codes agree at the common limit. DFTK agrees with QE (total 0.00027 mRy/atom) while tenro agrees with the stored SIRIUS 7.13 energy terms (total 0.0004 mRy/atom). Eigenvalues relative to the highest occupied level agree with QE within QE's 0.1 meV print precision (absolute offset about 0.27 meV).

### Silicon SCF comparison basis with QE, CI check and proposed tolerance (step 2a.8)

#### QE comparison basis and reference provenance

The QE comparison basis for norm-conserving LDA silicon SCF uses `Si.pz-vbc.UPF` (NC, no core correction, radial mesh 431, `l_max=1`, 2 projectors, local `l=0`; SHA-256 `e8d933754cd51c6bb4b2a809151f89e0647e53d878bab88d26e1b5a5d68d5217`). Fixed settings: diamond primitive cell `a = 5.43 Å` (two Si atoms at `(0, 0, 0)` and `(1/4, 1/4, 1/4)`), `ecutwfc = 80 Ry` / `ecutrho = 320 Ry`, FFT `43^3`, k mesh `1x1x1` Gamma, fixed occupations, 8 electrons, LDA-PW (QE `input_dft='PW'`).

`Si.pw-mt_fhi.UPF` (`si-nc-lda`, 25/100 Ry, `27^3` box) is not the QE comparison basis because its radial projector tables (`PP_BETA.1/2/3`, 495-point logarithmic mesh) end discontinuously at `cutoff_radius_index="345"` (nonzero at index 345, exact zeros from index 346 onward). Tenro and SIRIUS transform the projectors on the full radial mesh including that step, while QE and DFTK truncate at `cutoff_radius_index` and exclude it, causing the `-0.1065 mRy/atom` (`-0.106520 mRy/atom`) total-energy offset documented in the subsection above (issue #72 comments 8238899140 and 8239346337). Refining the radial mesh and moving the cutoff into the zero tail removes the offset (`+0.00001 mRy/atom` vs QE, `-0.000001 mRy/atom` vs DFTK).

Reference values come from:

- **QE 7.6** (black-box runs of conda-forge `qe-7.6-mpi_openmpi_hdb26816_104`; QE source is never read): `Si.pz-vbc.UPF` at 80/320 Ry (`43^3` box) and 50/200 Ry (`35^3` box), and `Si.pw-mt_fhi.UPF` at 25/100 Ry (`27^3` box); recorded on issue #72 (comments 8238899140, 8239346337 and 8242346243).
- **SIRIUS 7.13.0** (commit `035af6f177f761aa2eb9fdb94b30921f9c0a6b2e`, step-0.6 component driver `stage2-gate-nc-lda` on `Si.pw-mt_fhi.UPF`, 25/100 Ry, `27^3` box, 1x1x1 Gamma, LDA-PW): full record out of tree (`~/work/tenro-ref/p68.3/stage2-gate-nc-lda/stage2-gate-nc-lda.ref`) and all converged energy terms committed in `reference/gate-case-manifest.tsv`.
- **DFTK v0.8.2** (Julia 1.13.1, independent cross-check on `Si.pw-mt_fhi.UPF` at 25/100 Ry, `27^3` box, with `pseudo_type` changed `SL -> NC` and byte-identical numerical tables; issue #72 comments 8238899140 and 8239346337).

#### Measured differences

On the QE comparison basis (`Si.pz-vbc.UPF`, 80/320 Ry, `43^3` box, QE 7.6 black box against tenro branch `t3.1-scf-silicon`, head `4c51b3b7`; energies in Ha per two-atom cell, difference in mRy/atom; issue #72 comment 8238899140 Table 2 and comment 8242346243):

| term | tenro | QE | tenro − QE (mRy/atom) |
|---|---:|---:|---:|
| one-electron | 2.7909348233 | 2.7909355050 | -0.000682 |
| Hartree E_H | 0.8366054114 | 0.8366053100 | +0.000101 |
| XC | -2.5219272382 | -2.5219272200 | -0.000018 |
| Ewald | -8.3994718665 | -8.3994718650 | -0.000002 |
| total | -7.2938588701 | -7.2938582750 | -0.000595 |

Also checked at 50 Ry / 200 Ry, FFT `35^3` with the same result: `tenro - QE = -0.0006 mRy/atom`.

Summary of all equal-discretization cross-code total-energy and largest-term differences for diamond Si (2-atom cell; `1e-6 Ha/atom = 0.002 mRy/atom`):

| Comparison | Dataset and settings | Total diff (mRy/atom) | Largest energy-term diff (mRy/atom) | Source |
|---|---|---:|---:|---|
| tenro − QE 7.6 | `Si.pz-vbc.UPF`, 80/320 Ry, `43^3` | -0.000595 (`-0.0006`) | one-electron -0.000682 | #72 comment 8238899140 Table 2, 8242346243 |
| tenro − SIRIUS 7.13 | `Si.pw-mt_fhi.UPF`, 25/100 Ry, `27^3` (`stage2-gate-nc-lda`) | -0.000368 (`~0.0004`) | `eval_sum` -0.000520 (`e_hartree` -0.000217, `kin` -0.000195) | #72 comment 8238899140 Table 1, 8239346799, `reference/gate-case-manifest.tsv` |
| DFTK v0.8.2 − QE 7.6 | `Si.pw-mt_fhi.UPF` (`SL -> NC`), 25/100 Ry, `27^3` | -0.000266 (`~0.00027`) | one-electron -0.000355 | #72 comment 8238899140 Table 1 |

#### CI check and proposed tolerance (pending owner decision)

- **CI check (`crates/tenro/tests/scf_silicon.rs`)**: runs in pull-request CI (`test (tenro)`, `msrv`, `no-mpi`, and `mpi` — where each `tenro` test binary runs on two ranks under `mpirun -np 2` with a 120 s timeout — in `.github/workflows/ci.yml`) and nightly CI (`.github/workflows/nightly.yml`) on the fast fixed `stage2-gate-nc-lda` input (`Si.pw-mt_fhi.UPF`, 25/100 Ry, `27^3` box, 1x1x1 Gamma, 2 atoms, fixed occupations, LDA-PW; dataset `si-nc-lda` fetched by `scripts/fetch-datasets.py`). The committed-reference assertions load the SIRIUS 7.13 energy values for `stage2-gate-nc-lda` from `reference/gate-case-manifest.tsv` and check the converged total energy (`direct_total`) and every reported energy term (`kin_smooth_pw`, `nonlocal`, `kin`, `vloc`, `e_hartree`, `exc`, `ewald`, `eval_sum`) within the proposed tolerance below; they run in CI (where the dataset is fetched and its absence is an error), and locally when `Si.pw-mt_fhi.UPF` is cached (outside CI the test skips early if the dataset is absent). The full out-of-tree `.ref` record is only an extra check (when present, it additionally verifies manifest consistency against `.ref` and checks the eigenvalues within `1e-6 Ha`).
- **Proposed tolerance (status: proposed, awaiting owner decision)**: **`0.002 mRy/atom`** (`= 1.0e-6 Ha/atom = 2.0e-6 Ha` per two-atom Si cell), used by the silicon SCF CI assertions (`SILICON_SCF_ENERGY_TOL_MRY_PER_ATOM` in `crates/tenro/tests/scf_silicon.rs`) and proposed for the silicon SCF comparison basis against QE/SIRIUS (pending the owner's decision).
- **Reason**: Across all three equal-discretization silicon comparisons, total-energy differences are `0.000266 mRy/atom` (`DFTK - QE`), `0.000368 mRy/atom` (`tenro - SIRIUS`), and `0.000595 mRy/atom` (`tenro - QE` on `Si.pz-vbc.UPF`), and the largest individual energy-term differences are `0.000520 mRy/atom` (`eval_sum`, `tenro - SIRIUS`) and `0.000682 mRy/atom` (`one-electron`, `tenro - QE`). Setting the tolerance to `0.002 mRy/atom` (`1.0e-6 Ha/atom`) gives a `3.4x` margin on `tenro - QE` total energy (`2.9x` on its largest term), a `5.4x` margin on `tenro - SIRIUS` total energy (`3.8x` on `eval_sum`), and a `7.5x` margin on `DFTK - QE`. It matches the existing `1e-6 Ha/atom` SIRIUS energy-term target below (so no existing tolerance is weakened) while remaining `5x` tighter than the general `0.01 mRy/atom` QE total-energy target above (which remains unchanged). If the owner chooses a different number, updating the CI assertion is a one-line change to `SILICON_SCF_ENERGY_TOL_MRY_PER_ATOM`.

## Tolerances against SIRIUS for components (same input, same grids)

| Quantity | Target |
|---|---|
| Projectors, Q(G), q, D | 1e-6 of the largest element of the block |
| Eigenvalues for a given potential | 1e-6 Ha |
| Output density and occupation matrices of one step | relative norm of the difference 1e-5 |
| Hartree, XC and local potential, effective potential (`v_eff_*`), XC energy density for a given density | largest absolute difference at most 1e-6 of the largest absolute value of the reference field; a field that is zero in the reference: at most 1e-6 Ha |
| Each energy term for a given density and given states | 1e-6 Ha per atom |

SIRIUS interpolates radial tables, which limits the agreement. If a target is missed for this reason, direct quadrature decides which value is right.

## Datasets

UPF files are downloaded by a script that knows URL and SHA-256, into a cache outside the repository. Tests that need a file are skipped locally with a
message when it is absent; in CI its absence is a failure. First set: Si, O, Al, Fe and Ti from pslibrary (PAW and ultrasoft), and
norm-conserving files for the same elements, at least one of them without partial waves. For stage 4 also Cu, Sr and V.

The manifest is `datasets/manifest.toml` (element, kind, functional, role, relativistic flag, core-correction flag, augmentation
flags, primary URL and optional `fallback_urls` list, SHA-256, licence as stated by the source and source name). URLs are tried
in order on a network failure; the URL that served each file is printed and recorded in `<cache>/sources.json`, and the
SHA-256 remains the gate for every file. The table mapping calculations of T0.2 and the stages to
manifest entries is `datasets/calculations.toml`; each calculation names one functional shared by all of its datasets, and an LDA
norm-conserving Si file without core correction is included for part 2a. `python3 scripts/fetch-datasets.py --check` validates both
files, reports missing table entries and checks that the required calculations and T0.2 combinations are present.
`python3 scripts/fetch-datasets.py` downloads every file into `$TENRO_DATASET_CACHE`
(default `$XDG_CACHE_HOME/tenro/datasets`, else `$HOME/.cache/tenro/datasets`), verifies each hash and treats a mismatch as an error.
Tests locate a cached file with `tenro_atomdata::dataset::test_file`: outside CI it prints a skip message and returns `None` when the
file is absent, while under CI (pull requests and nightly) the same absence is an error. Pull-request CI fetches only the datasets the
tests and doctests use (the first-set files, `si-nc-lda` and the reader-test files `o-us-van-ak`, `fe-us-van-ak`, `pt-us-rel-pbe`), while nightly fetches all manifest files.

## Physical checks

- Translation, rotation and permutation of atoms; supercell against primitive cell; symmetric against full k mesh.
- The same result for different numbers of ranks and threads, and for CPU and GPU, within rounding.
- The converged energy does not depend on mixing, start vectors or single-precision start, for a system with one solution. Magnetic runs are compared only at equal moments.
- Full and reduced k mesh give the same density, also for a mesh with lower symmetry than the crystal.
- Two k groups of two ranks each against a serial run.
- An antiferromagnetic cell with symmetry on and off; a magnetic cell with nonzero forces.
- Later: equations of state against the all-electron ACWF data (CC BY 4.0).

The pull-request jobs that run comparisons with real datasets fetch the files they need, check the hashes and treat a missing file as an error. Skipping with a message is for local runs without a network only.
