# QE interface

Conventions and the comparison of numbers are in the book. This file fixes what the program reads and writes. It is written from QE's public input
documentation (`INPUT_PW`), not from its source.

## Principles

- The library takes typed structures. The parser lives in the `tenro` crate and only fills them.
- An unsupported keyword or value is an error that names the keyword. It is never ignored silently. Keywords that only steer QE internals
  (for example `disk_io`, `wf_collect`) are accepted with a warning.
- Input units are those of QE (Ry, bohr or ångström as the card says). Internal units are Hartree and bohr.

## Input subset

| Part | First version |
|---|---|
| `&CONTROL` | `calculation` = `scf`, `nscf`, `bands`, `relax`, `vc-relax`; `prefix`, `outdir`, `pseudo_dir`, `tprnfor`, `tstress`, `etot_conv_thr`, `forc_conv_thr`, `nstep` |
| `&SYSTEM` | `ibrav` = 0; `nat`, `ntyp`, `ecutwfc`, `ecutrho`, `nbnd`, `occupations`, `smearing`, `degauss`, `nspin` = 1, 2, `starting_magnetization`, `nosym`, `noinv`, `nr1`–`nr3`, `nr1s`–`nr3s` |
| `&ELECTRONS` | `conv_thr`, `electron_maxstep`, `mixing_beta`, `mixing_ndim`, `diagonalization` = `david` |
| `&IONS`, `&CELL` | presence accepted; own optimizer; `press` (kbar; the cell minimizes F + pΩ), `cell_dofree` = `all` |
| Cards | `ATOMIC_SPECIES`, `ATOMIC_POSITIONS`, `K_POINTS` (`automatic`, `gamma`, band paths; explicit lists for SCF only if they form a full mesh or complete representatives of one, which is checked), `CELL_PARAMETERS` |
| Later | other `ibrav` values, `tot_charge` other than 0 (needs a stated background convention), `noncolin`, `lspinorb`, the `HUBBARD` card, hybrid functionals |

## Output

- A machine-readable result file (JSON): energies by term, forces, stress, eigenvalues, convergence, timings, dataset hashes, version, final cell and positions. A relaxation also writes them as input cards.
- A short text log for people. It does not imitate the text of `pw.x`.
- Wannier90 interface (decision 18): like `pw2wannier90.x`, `tenro-rs` reads `seedname.nnkp` and writes `seedname.mmn`, `seedname.amn` and `seedname.eig` (one set per spin in magnetic runs); an unmodified `wannier90.x` reads `.win` and those files and produces `hr.dat` and Wannier functions externally.
- `.nnkp` read; `.mmn`, `.amn`, `.eig` and `hr.dat` read and written in `tenro-wannier` (the primary path writes `.mmn`/`.amn`/`.eig` and reads `wannier90.x`'s `hr.dat` for band comparison; the existing Rust solver remains a tested, independent option).
- A restart file of our own (HDF5).
- Open: the QE save directory (XML and HDF5), which would connect EPW and other post-processing programs.

After a relaxation the output contains everything a new run needs: cell, positions and, if the k points were given as a list of any kind, the full mesh with its weights as `K_POINTS crystal`, together with `nosym = .true.` and `noinv = .true.`, which mean that the list is complete and no star is added (a point can otherwise look like a representative when the final structure has more symmetry). Lists are converted to fractional coordinates when they are read: the same `tpiba` numbers mean other k points once the shape of the cell has changed. Explicit FFT sizes are checked against the final cell and enlarged with a message where the new sphere does not fit.
