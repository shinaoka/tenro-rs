# Stored SIRIUS reference records (step 0.6)

The records are stored outside the repository, under

```
~/work/tenro-ref/p68.3/
  stage2-gate-nc-lda/stage2-gate-nc-lda.ref
  stage2-gate-us-lda/stage2-gate-us-lda.ref
  stage2-gate-paw-lda/stage2-gate-paw-lda.ref
  manifest.tsv              # one row per stored quantity
  run-summary.json          # host, driver sha256, tolerances, commands
  <id>/sirius/sirius.json   # generated SIRIUS input for each calculation
```

Each `.ref` file contains eight records in the `tenro-reference` v1 format
described in `docs/reference-format.md`: `projectors`, `augmentation-q`,
`d-operator`, `onsite`, `energy-terms`, `vloc`, `potential`, and `scf-step`.
The driver was built out of tree with `scripts/build-sirius-driver.py` against
SIRIUS commit `035af6f177f761aa2eb9fdb94b30921f9c0a6b2e` (release 7.13.0).
The stage-2 gate inputs use the standard diamond Si primitive cell (FCC
primitive vectors and two atoms, lattice constant 5.43 A, one k point at
Gamma, pw_cutoff 10 bohr^-1,
gk_cutoff 5 bohr^-1, smearing width 0.005 Ha), with the LDA functional and
dataset of `datasets/calculations.toml`.  The generic one-atom simple-cubic
sweep cell produced small negative US/PAW densities where SIRIUS clips the XC
field; the diamond cell has positive densities everywhere, so the stored
potentials are admissible references.  No dataset file is in the repository.

## Committed level-2 excerpt

CI runs at least one stored-reference case on every pull request without
keeping the full records in the repository.  The committed excerpt
`reference/level2-nc-lda.ref` (468 KB) contains the `potential` and
`energy-terms` records, including the valence-density arrays, for one small
norm-conserving silicon cell: one Si atom in a simple-cubic cell of 6 bohr,
Gamma only, `pw_cutoff` 4 bohr^-1, `gk_cutoff` 2 bohr^-1, LDA-PW
(`XC_LDA_X`, `XC_LDA_C_PW`), Gaussian smearing width 0.005 Ha, 12 bands,
10^3 dense and coarse FFT grids, and 126 potential G vectors (half sphere).
The provenance recorded in the file is SIRIUS release 7.13.0 at commit
`035af6f177f761aa2eb9fdb94b30921f9c0a6b2e` with dataset `si-nc-lda`
(`Si.pw-mt_fhi.UPF`, SHA-256
`6af85a098ae3dbc4b76c3995bda941d2b67950df43d4a4c3dc7db41bae27e35c`);
it was generated on `evo-w7`.  The full stage-2 gate records stay outside
the repository.

Regenerate the excerpt with:

```sh
python3 scripts/regenerate-level2-excerpt.py \
    --driver <build>/tenro-sirius-reference \
    --workdir <workdir outside the repository>
```

`stage2-gate-manifest.tsv` is the compact repository manifest (one row per
record with program, version, input, dataset hashes, command and machine);
`stage2-gate-run-summary.json` records the host, tolerances and driver hash.
In both committed copies, machine-local absolute paths are replaced by
workdir-relative paths or placeholders (`<driver>`, `<workdir>`,
`<dataset-cache>`); the exact invocation with absolute paths is kept only in
the out-of-tree evidence.  Every record itself repeats the manifest fields, so
every stored number carries its provenance.  The complete per-quantity manifest
is `~/work/tenro-ref/p68.3/manifest.tsv`.

Regenerate with:

```sh
python3 scripts/build-sirius-driver.py \
    --root ~/.cache/tenro/reference/sirius --deps-prefix <deps>
python3 scripts/run-sirius-reference.py \
    --workdir ~/work/tenro-ref/p68.3 \
    --driver ~/.cache/tenro/reference/sirius/driver-build/tenro-sirius-reference
```

## Step-0.7 gate cases, SrVO3 and isolated atoms

`reference/gate-cases/inputs/<case>/{sirius.json,qe.in}` holds the generated
SIRIUS and QE input decks of the step-0.7 cases:

- `gate-si-diamond`, `gate-al-fcc`, `gate-tio2-rutile`, `gate-al-slab` and
  `gate-si-large-gamma` (explicit geometries in `datasets/calculations.toml`);
- `t4.3-srvo3` (cubic SrVO3, a = 3.84 A);
- `t0.2-cu-nc-pbe` and `t0.2-v-nc-pbe` (norm-conserving Cu and V);
- the eight isolated PAW atoms
  `t0.2-isolated-{si,o,al,fe,ti,cu,sr,v}-paw`.

Dataset cache paths are written as `<dataset-cache>`; no dataset file is in
the repository.  The cutoffs are 25/100 Ry (SIRIUS `gk_cutoff` 5,
`pw_cutoff` 10 bohr^-1), the k grids are those of `datasets/calculations.toml`,
and the smearing width is 0.005 Ha (0.01 Ry in QE).  The metallic gate cases
`gate-al-fcc`, `gate-al-slab` and `t4.3-srvo3` use Fermi-Dirac smearing; the
other cases use Gaussian smearing.  Regenerate or check the committed decks
(only `datasets/manifest.toml` and `datasets/calculations.toml` are read; no
dataset content is needed):

```sh
python3 scripts/write-gate-case-inputs.py
python3 scripts/write-gate-case-inputs.py --check
```

`reference/gate-case-manifest.tsv` has one line per stored number with the
columns `case`, `quantity`, `program`, `version`, `value`, `unit`, `input`,
`datasets`, `command`, `machine` and `source`.  It contains:

- SIRIUS 7.13.0 (commit `035af6f177f761aa2eb9fdb94b30921f9c0a6b2e`) and
  QE 7.6 energy terms and internal/free energies of the 13 step-0.7 cases with
  a converged comparison in issue #2: the four converged `gate-*` cases,
  `t0.2-cu-nc-pbe`, `t0.2-v-nc-pbe` and the seven isolated atoms Si, O, Al,
  Ti, V, Cu and Fe.  The values are taken verbatim from the issue #2 step-0.7
  short-part table (2026-12-29 12:23).  That campaign used Gaussian smearing
  for all cases (as noted in issue #2); the committed decks use Fermi-Dirac
  for the metallic gate cases `gate-al-fcc` and `gate-al-slab` as issue #2
  requires (and as the p385.1 rerun did), and the manifest `source` column
  marks the two affected cases.  `gate-si-large-gamma` is not converged and
  has no energy row; the eight isolated atom Sr has a committed input but no
  energy in issue #2.
- The E(V) test numbers from the issue #2 comment of 2026-12-29 20:50 (Al fcc,
  TiO2 rutile and SrVO3, lattice constant +-3 %, 60/500 Ry, Fermi-Dirac
  0.01 Ry), marked with those settings.  Their input decks are not committed or
  regenerated by the script because the comment does not record every input
  (in particular the Sr dataset of the E(V) SrVO3 cells is not recorded in
  issue #2, and the dataset field says so).
- The SIRIUS `energy-terms` values of the existing stage-2 gate records
  `stage2-gate-{nc,us,paw}-lda` from `~/work/tenro-ref/p68.3/`; their input
  path follows `reference/stage2-gate-manifest.tsv` (the full records stay
  outside the repository).

`reference/gate-case-rerun.tsv` records the second run of the 15 step-0.7
cases (including the isolated Sr atom, excluding SrVO3) in both programs from
`tensor4all/tenferro-benchmark` at `data/probes/20261231-p385.1-tenro-gate/`
(main, merge `4eb9a926`): 30 rows, all `started` with exit status 0.  The
benchmark probe has no energy column, so this table records status only.
