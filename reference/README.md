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
