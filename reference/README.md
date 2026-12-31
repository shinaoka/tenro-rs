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

Three sets of input decks are committed, all without dataset content (dataset
cache paths are written as `<dataset-cache>`):

- `reference/gate-cases/inputs/<case>/{sirius.json,qe.in}` are the generated
  **startup decks** for 16 cases: the four converged `gate-*` cases plus
  `gate-si-large-gamma`, `t4.3-srvo3`, `t0.2-cu-nc-pbe`, `t0.2-v-nc-pbe` and
  the eight isolated PAW atoms
  `t0.2-isolated-{si,o,al,fe,ti,cu,sr,v}-paw`.  They use 2 SCF iterations
  (SIRIUS `num_dft_iter` 2, QE `electron_maxstep` 2), `conv_thr` 1e-4,
  SIRIUS `energy_tol` 1e-4 and mixer beta 0.7, 25/100 Ry cutoffs and Gaussian
  smearing (Fermi-Dirac for `gate-al-fcc`, `gate-al-slab` and `t4.3-srvo3`).
  These are the inputs of `reference/gate-case-rerun.tsv`; they are not the
  decks that produced the step-0.7 energies.  `t4.3-srvo3` is a Gamma-only
  startup deck at 25/100 Ry with no stored energy in issue #2, which records no
  k mesh for it.  Only `t0.2-isolated-sr-paw` and `t4.3-srvo3` set explicit QE
  FFT grids: 75×75×75 for Sr and 27×27×27 for SrVO3.  The Sr grid is the SIRIUS
  coarse grid of the p385.1 rerun; that run's QE deck had no explicit grid and
  QE chose 75×75×75 itself.  The SrVO3 grid is the SIRIUS coarse grid of the
  p359.1 unstrained run (same cell and cutoffs).  The other 14 startup decks
  leave `nr1/nr2/nr3` unset so QE chooses its own grid; in the p385.1 rerun
  this differed from the SIRIUS grid in four of the 15 cases:
  `gate-al-fcc` QE 18×18×18 vs SIRIUS 20×20×20, `gate-al-slab` 18×18×100 vs
  20×20×100, `gate-si-diamond` 24×24×24 vs 27×27×27 and `gate-tio2-rutile`
  30×30×18 vs 30×30×20.  Regenerate or check the startup decks (only
  `datasets/manifest.toml` and `datasets/calculations.toml` are read; no
  dataset content is needed):

  ```sh
  python3 scripts/write-gate-case-inputs.py
  python3 scripts/write-gate-case-inputs.py --check
  ```

- `reference/gate-cases/step07-inputs/<case>/{sirius.json,qe.in}` are the
  decks actually run in the step-0.7 short-part campaign on evo2
  (`evo2:~/work/p357.1-tenro-step0.7/results/<case>/{sirius/sirius.json,qe/qe.in}`),
  copied verbatim with only the dataset cache path replaced.  They cover the 13
  cases with energy rows in issue #2 plus `gate-si-large-gamma` (the excluded
  2-iteration run; no energy row).  They use 25/100 Ry cutoffs and Gaussian
  smearing for all cases, including `gate-al-fcc` and `gate-al-slab`, as the
  issue #2 short-part table did.  Except for `gate-si-large-gamma`, SIRIUS
  runs used `num_dft_iter` 100, `energy_tol` 1e-6, `density_tol` 1e-6 and
  Anderson beta 0.4, and QE runs used `electron_maxstep` 100, `conv_thr` 1e-8
  and the explicit `nr1/nr2/nr3` of the SIRIUS coarse grid; mixing was plain
  beta 0.4, except `gate-al-slab` and the isolated Ti, V, Fe and Cu atoms,
  which used `local-TF` beta 0.3 (the isolated Si, O and Al atoms used plain
  beta 0.4, as recorded in issue #2).  The `gate-si-large-gamma` deck used
  `num_dft_iter` 2, `energy_tol` 1e-4 and QE `electron_maxstep` 2,
  `conv_thr` 1e-4 (mixing plain beta 0.4, explicit 100×100×100 grid).

- `reference/gate-cases/ev-inputs/<cell>/{sirius.json,qe.in}` are the E(V)
  decks actually run on evo2
  (`evo2:~/work/p365.1-p78.5-ev/results/<cell>/{sirius/sirius.json,qe/qe.in}`),
  again with only the dataset cache path replaced.  The six cells are
  `al-fcc-{vm3,vp3}`, `tio2-{vm3,vp3}` and `srvo3-{vm3,vp3}` (±3 % lattice
  constant).  They use 60/500 Ry cutoffs, Fermi-Dirac smearing (SIRIUS width
  0.005 Ha, QE `degauss` 0.01 Ry), SIRIUS Anderson beta 0.4 and QE plain beta
  0.4.  The data location is `evo2:~/work/p365.1-p78.5-ev/` (bench p365.1).
  The QE decks set only the dense grid (`nr1/nr2/nr3`); QE's smooth grid
  therefore differs from the SIRIUS coarse grid in five of the six cells
  (for example Al −3 %: QE smooth 25³ against SIRIUS coarse 30³).
  Issue #2 states "SIRIUS mixer beta 0.1 for SrVO3", but the p365.1 run
  directory (`result.json`/`summary.json` and the decks) shows both SrVO3 cells
  converged at beta 0.4 with the beta 0.1 fallback not used; the beta 0.1
  diagnostic exists in `evo2:~/work/p359.1-tenro-srvo3/` for the unstrained
  cell.  The committed E(V) decks are the p365.1 decks actually run.

The k grids are those of `datasets/calculations.toml` where a `kgrid` is given;
`t4.3-srvo3`, `t0.2-cu-nc-pbe`, `t0.2-v-nc-pbe` and the isolated atoms have no
`kgrid` entry there and use the script default 1×1×1.  All cases except the
E(V) SrVO3 cells use the datasets of `datasets/manifest.toml`: the E(V)
SrVO3 cells use `Sr.GGA_PBE-JTH.UPF` (`sr-jth-paw-pbe`, SHA-256
`47951298fb1e5a7d78dab3b97e7299f3115f328535fb1ed9e0ae7d4a261901d8`) with
`v-paw-pbe` and `o-paw-pbe`, so that Sr dataset differs from the
`sr-paw-pbe` entry of `datasets/manifest.toml` (`Sr.pbe-spn-kjpaw_psl.1.0.0.UPF`,
SHA-256 `4f88aae73996983d9df8f5e61d8935fce7b0e570a26b89723ac4878fdc7b7a02`);
the Al and TiO2 E(V) datasets match `datasets/manifest.toml`.

`reference/gate-case-manifest.tsv` has one line per stored number with the
columns `case`, `quantity`, `program`, `version`, `value`, `unit`, `input`,
`datasets`, `command`, `machine` and `source`.  It contains:

- SIRIUS 7.13.0 (commit `035af6f177f761aa2eb9fdb94b30921f9c0a6b2e`) and
  QE 7.6 energy terms and internal/free energies of the 13 step-0.7 cases with
  a converged comparison in issue #2: the four converged `gate-*` cases,
  `t0.2-cu-nc-pbe`, `t0.2-v-nc-pbe` and the seven isolated atoms Si, O, Al,
  Ti, V, Cu and Fe.  The values are taken verbatim from the issue #2 step-0.7
  short-part table (2026-12-29 12:23).  Their `input` column names the
  `gate-cases/step07-inputs/` decks from the p357.1 run directory above.
  `gate-si-large-gamma` is not converged and has no energy row; the eighth
  isolated atom Sr has a committed startup input but no energy in issue #2.
- The E(V) test numbers from the issue #2 comment of 2026-12-29 20:50 (Al fcc,
  TiO2 rutile and SrVO3, lattice constant +-3 %, 60/500 Ry, Fermi-Dirac
  0.01 Ry).  Their `input` column names the `gate-cases/ev-inputs/` decks from
  p365.1: the two strain decks of the program for the per-program energy
  changes and all four decks for the derived SIRIUS-QE rows, separated by `;`.
  The `ev-internal-energy-change-per-atom-plus3-minus-minus3` rows are
  differences of internal energy, not free energy (for Al in SIRIUS the
  internal-energy change is 0.1020 mHa/atom against a free-energy change of
  0.0768 mHa/atom).  The SrVO3 `datasets` field records the JTH Sr dataset
  above.
- The SIRIUS `energy-terms` values of the existing stage-2 gate records
  `stage2-gate-{nc,us,paw}-lda` from `~/work/tenro-ref/p68.3/`; their input
  path follows `reference/stage2-gate-manifest.tsv` (the full records stay
  outside the repository).

No manifest row is marked "not recorded": every step-0.7 and E(V) row names a
committed deck, and the stage-2 rows name their out-of-tree record input.

`reference/gate-case-rerun.tsv` records the second run of the 15 step-0.7
cases (including the isolated Sr atom, excluding SrVO3) in both programs from
`tensor4all/tenferro-benchmark` at `data/probes/20261231-p385.1-tenro-gate/`
(main, merge `4eb9a926`): 30 rows, all `started` with exit status 0.  Its
`input` column names the startup decks under `gate-cases/inputs/`.  The
benchmark probe has no energy column, so this table records status only.
