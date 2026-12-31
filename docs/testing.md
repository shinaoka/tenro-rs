# Testing

## Levels

| Level | What | Where | When |
|---|---|---|---|
| 1 | Identities, analytic values, finite differences of one function | each crate | every pull request, well under a second per test |
| 2 | One component against SIRIUS, with stored numbers | each crate | every pull request |
| 3 | Whole calculations against QE | `tenro` | nightly |
| 4 | Speed and memory gates | benchmark programs | on the reference machine, for changes of kernels |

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
(regenerates the stage-2 gate records and their per-quantity manifest outside the repository) and
`tenro_atomdata::reference` (the reader for the `tenro-reference` v1 text format). The format and record
conventions are in `docs/reference-format.md`; the repository manifest and stored path are in `reference/README.md`
and `reference/stage2-gate-manifest.tsv`.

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

`Si.pw-mt_fhi.UPF` has `cutoff_radius_index="345"` on its three projector tables while the beta values are still nonzero at index 345 and exactly zero from index 346. The unmodified file misses the 0.01 mRy/atom total-energy target against QE 7.6 at equal settings (tenro -7.3067916346 Ha vs QE -14.61337023 Ry = -7.3066851150 Ha per two-atom cell, difference -0.1065 mRy/atom). The cause is how the end of the projectors at `cutoff_radius_index` is treated, not the local potential (`VlocTable` matches Simpson quadrature on refined meshes to ~1e-8 Ha) and not Ewald. Black-box runs on modified copies of the UPF:

| UPF | tenro (Ha) | QE (Ha) | tenro - QE (mRy/atom) |
|---|---:|---:|---:|
| original (cutoff index 345) | -7.3067916346 | -7.3066851150 | -0.1065 |
| 2x radial mesh | -7.3067625654 | -7.306694150 | -0.0684 |
| 4x radial mesh | -7.3067332597 | -7.306694075 | -0.0392 |
| 8x radial mesh | -7.3067148969 | -7.306694070 | -0.0208 |
| original mesh, cutoff index 375 (added beta values all zero) | -7.3067916346 | -7.306802855 | +0.0112 |
| 4x mesh, same cutoff radius as index 375 (index 1497) | -7.3067911007 | -7.306791110 | +0.00001 |

With cutoff index 345 tenro approaches QE's limit only at first order in the mesh spacing; moving the cutoff out makes the two codes agree to about 1e-8 Ha (Ha-level agreement). The tolerance is unchanged; the maintainer decides whether this meets the criterion. Eigenvalues relative to the highest occupied level agree with QE within QE's 0.1 meV print precision (absolute offset about 0.27 meV).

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
