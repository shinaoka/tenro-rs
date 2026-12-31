# SIRIUS reference record format (`tenro-reference` v1)

The reference driver `scripts/reference/sirius_reference.cpp` writes SIRIUS
component values and one-complete-SCF-step records as text.  The reader is
`tenro_atomdata::reference` in `crates/tenro-atomdata/src/reference.rs`.  The
reader has typed errors (`ReferenceError`) and does not depend on `bench/`.
No dataset file is stored in the repository.

## Syntax

A file starts with the header line

```text
tenro-reference 1
```

followed by zero or more records:

```text
record <kind>
meta <key> <value>
int <key> <integer>
float <key> <real>
array <key> <dtype> <rank> <dim0> ... <dim-1>
<values>
end
```

`dtype` is `f64`, `i64` or `c128`.  `f64` and `i64` arrays have one scalar
per token; `c128` arrays have two scalars (`re im`) per element.  Values may
be wrapped over several lines.  Arrays are flattened in row-major (C) order,
so the last dimension varies fastest.  An array is complete when the product
of its dimensions (twice that for `c128`) tokens has been read.  Empty lines
between records or array lines are ignored.  Duplicate field names, a missing
`end`, an unsupported header version, an unknown directive and a truncated
array are typed errors.

## Common metadata carried by every record

Every record repeats the manifest fields so that every stored number carries
its provenance without an SCF:

- `program` (`SIRIUS`), `version` (SIRIUS git commit, here
  `035af6f177f761aa2eb9fdb94b30921f9c0a6b2e`), `release`, `driver`
- `command`, `machine`, `input`, `calculation`
- `dataset.<dataset-id>` = SHA-256 of the UPF file
- `units` = `bohr, hartree, radians`
- `spin_convention`, `xc_functionals`, `reference_scope`

`reference_scope` records the issue #2 limits: on-site GGA is not stored as a
reference, and the complete D of PAW is compared for LDA only.

## Common input block

The helper `write_common_input` writes the complete cell and settings into
every record: lattice vectors (rows are Cartesian components, columns are
`a0,a1,a2` in bohr, SIRIUS convention), fractional atom positions, atom types
and their basis functions, radial grid sizes, k points and weights, the dense
G-vector list, FFT grid dimensions (fine and coarse), cutoffs, smearing width,
`pseudo_grid_cutoff`, `omega`, the SCF tolerances and iteration count, the
iterative solver and mixer settings, and the SIRIUS density/potential component
convention.

For a pseudopotential calculation with `num_mag_dims = 0` there is one
component (charge).  With collinear spin (`num_mag_dims = 1`) there are two
components: component 0 is charge and component 1 is magnetization along `z`.
Packed occupation matrices use SIRIUS `packed_index(i,j) = j*(j+1)/2 + i` for
`i <= j`; `atom_matrix_offset` indexes full `nbf*nbf` matrices and
`atom_packed_offset` indexes packed `nbf*(nbf+1)/2` matrices.

## Records

### `projectors`

`<G+k|beta>` including the atom phase `exp(-i(G+k).R_a)`, for every k point.
Each k point has `projector_<ik>_gkvec_miller` and
`projector_<ik>_gkvec_cartesian` and
`projector_<ik>_values` with shape `[num_gkvec, num_beta_total]`.  The beta
columns follow atom order and `atom_type.<iat>_indexb_l/m/idxrf`.

### `augmentation-q`

Per atom type `aug_type_<iat>_pair_i/j` (packed pair order), `q_mtrx`
(`Q_ij(0)`, the augmentation integral, shape `[nbf,nbf]`), and `q_pw`
(shape `[nqlm, num_gvec]`).  `Q(G)` of SIRIUS contains `1/omega`; `q_mtrx =
omega * Q(G=0)`.  Norm-conserving species have zero arrays.

### `d-operator`

- `d_complete` shape `[total_matrix, num_spins]`: the complete SIRIUS
  `D_operator` (ionic + augmentation integral + PAW on-site, spin combined).
- `d_augmentation` shape `[total_matrix, num_mag_comp]`: the augmentation
  integral `<V|Q>` alone, i.e. SIRIUS `potential.d_mtrx` minus the PAW
  on-site part.
- `d_onsite` shape `[total_matrix, num_mag_comp]`: the PAW on-site part of D
  alone (`d_mtrx_paw`).
- `d_ion_type_<iat>_matrix` (`D^ion` per atom type radial pair) and
  `q_type_<iat>_matrix` (`q` per atom type basis pair).
- `density_input` (complex G coefficients) and `occupation_input` (packed
  occupation matrices) are the complete input.

SIRIUS `d_mtrx` of the potential is not the complete D: the ionic part and
the spin combination are added in `non_local_operator.cpp`, which is why the
three parts are stored separately.

### `onsite`

- `occupation_input` shape `[total_packed, num_mag_comp]`: packed occupation
  matrices (`density_matrix_aux`) with the spin convention above.
- `d_onsite` shape `[total_matrix, num_mag_comp]`: the on-site part of D
  alone.
- `paw_total_energy`, `paw_hartree_energy`, `paw_xc_energy`,
  `paw_core_xc_energy`, `paw_one_electron_energy`: on-site energies.
  `paw_core_xc_energy` is the XC energy of the frozen core outside the
  augmentation radius that SIRIUS includes in `paw_xc_energy`; it is stored
  separately.

### `energy-terms`

Energy scalars from SIRIUS `energy_dict` plus `kin_smooth_pw` from the
wavefunction coefficients.  `vha` is `energy_vha = integral(rho V_H) = 2 E_H`
and `e_hartree = 0.5 * vha`.  `kin` is SIRIUS `energy_dict["kin"]`, which
contains the nonlocal ionic part; `kin_smooth_pw` is
`0.5 * sum f |G+k|^2 |c|^2` computed directly from the coefficients.  The
record also carries the input density, occupation matrices, eigenvalues,
occupations and wavefunction coefficients (`wf_<ik>_coeffs` shape
`[num_gkvec, num_spins, num_bands]`) for replay without an SCF.  For smeared
runs compare `free`.

### `vloc`

Per atom type:

- `vloc_type_<iat>_r` and `_vr`: the radial grid and local potential values up
  to `vloc_last_index`/`vloc_last_r`, the last radial point used by SIRIUS
  after its cut at `pseudo_grid_cutoff` (10 bohr by default).
- `vloc_type_<iat>_zero`: the special radial value `V_loc(0)` without
  `4*pi/omega` (SIRIUS stores it in the first knot of a spline of a function
  that vanishes there; its interpolated values near zero are wrong).
- `vloc_type_<iat>_q_nonzero` and `_value_nonzero`: the nonzero q knots of
  SIRIUS' linear radial-integral grid (`q = i/(nq-1)*qmax`, `i = 1..nq-1`)
  and the regular short-range transform values there, without `4*pi/omega`.
  `vloc_type_<iat>_qmax` and `_nq` record the grid.  These transform values are
  extracted from SIRIUS' stored radial-integral spline (`values_` and
  `grid_q_`); the driver does not repeat SIRIUS' radial integration.  The
  radial-extent metadata (`last_index`, `last_r`) is still computed with
  SIRIUS' `pseudo_grid_cutoff` index selection to describe the input grid.

`V_loc(G) = 4*pi/omega * sum_atoms exp(-iG.R_a) * v_loc_type(q)`; compare at
nonzero knots only, with the same last radial point.

### `potential`

All arrays are on the dense FFT grid with shape `[nx, ny, nz]` in the format's
row-major order, i.e. `index = (x*ny + y)*nz + z` (SIRIUS' internal x-fastest
order is converted before writing):

- `density_valence_charge`, `density_valence_mag_z`,
  `density_valence_up`, `density_valence_dn`
- `density_core_total`, `density_core_up`, `density_core_dn`
  (core split equally between spins), `rho_xc_total`
- `v_local`, `v_hartree`, `v_xc_charge`, `b_xc_z`
- `v_eff_charge`, `v_eff_mag_z`, `v_eff_up`, `v_eff_dn`,
  `xc_energy_density`

For collinear spin `v_eff_up = v_eff_charge + v_eff_mag_z` and
`v_eff_dn = v_eff_charge - v_eff_mag_z`; for unpolarized calculations the
magnetic arrays are zero and `v_eff_up = v_eff_dn = v_eff_charge`.  The grid,
valence and core densities per spin are the complete input for replaying the
potentials without an SCF.

### `scf-step`

One complete SIRIUS SCF step for the stage-2 gate:

- input state of the same iteration: `density_input` (complex G coefficients,
  shape `[num_mag_comp, num_gvec]`) and `occupation_input` (packed matrices);
- settings: the common input block and `step_iter_solver_tolerance`;
- `d_complete`, `d_onsite`, `d_augmentation`, `q_type_<iat>_matrix`;
- `band_energies` and `band_occupancies` shape
  `[num_kpoints, num_spins, num_bands]`, `efermi`, `energy_fermi`;
- output state generated from the resulting wavefunctions before mixing:
  `density_output` and `occupation_output`.

The driver runs SIRIUS to convergence (with `density_tol`, `energy_tol`,
`iter_tol` and `max_iter` passed on the command line), checks that both the
SCF loop and the recorded step's iterative diagonalization converged, then
performs and records one additional complete SCF step from that state.  The
input density and input occupation matrices are therefore from the same mixed
iteration.  In record-writing modes (`all`, `components`, `scf-step`) the
driver rejects GGA functionals: on-site GGA is not a stored reference and the
complete D of PAW is compared for LDA only.  Timing mode (`--mode=time-hs`,
issue #103) accepts both LDA and GGA/PBE inputs and writes timing output
instead of reference records.

## Driver, build and regeneration

- Driver source: `scripts/reference/sirius_reference.cpp` (single rank,
  linked to the unmodified SIRIUS C++ library; it reads SIRIUS' own JSON
  input).
- Build out of tree: `python3 scripts/build-sirius-driver.py` reuses
  `scripts/build-sirius.py` at commit `035af6f` and writes the executable
  outside the repository.
- Regenerate the three stage-2 gate records:
  `python3 scripts/run-sirius-reference.py --workdir ~/work/tenro-ref/p68.3 --driver <build>/tenro-sirius-reference`
  (writes `stage2-gate-{nc,us,paw}-lda/<id>.ref`, the generated inputs, the
  per-quantity `manifest.tsv` and `run-summary.json` outside the repository).
  The gate inputs use the standard diamond Si primitive cell (FCC primitive
  vectors and two atoms, lattice constant 5.43 A); the generic one-atom
  simple-cubic sweep cell produces
  small negative US/PAW densities where SIRIUS clips the XC field, which the
  book excludes from reference comparisons.  The run script verifies each
  dataset file's SHA-256 before invoking the driver.
- The full stored records are under `~/work/tenro-ref/p68.3/` on the worker
  host; `reference/stage2-gate-manifest.tsv` is the repository record of the
  command and inputs (one row per record, and every record carries the same
  manifest metadata for each of its numbers).  Its machine-local absolute
  paths are replaced by workdir-relative paths and placeholders; the exact
  invocation is kept in the out-of-tree evidence only.  The small committed
  CI excerpt `reference/level2-nc-lda.ref` contains the `potential` and
  `energy-terms` records of one small norm-conserving silicon cell and is
  documented in `reference/README.md`.
