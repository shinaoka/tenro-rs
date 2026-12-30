# Rules for agents and contributors

## Which sources may be read (mandatory)

| Source | Rule |
|---|---|
| Specification book at the commit in `SPEC_VERSION` | first source for equations and conventions |
| SIRIUS, SpFFT, SPLA, COSTA (BSD-3-Clause) | may be read and ported; keep the notice, name file and commit. **Not ported:** parts whose comments name QE or another GPL code as their source ([list](docs/architecture.md#porting-from-sirius)) |
| DFTK.jl, Wannier.jl (MIT) | may be read and ported; keep the notice |
| NWChem (ECL-2.0) | may be read; do not port without a licence decision |
| Quantum ESPRESSO, ABINIT, Qbox, GPAW, libPAW, atompaw (GPL) | do **not** read, search or quote the source; manuals, papers and black-box runs only |
| Wannier90 (LGPL-2.1) | the same as GPL codes; its documented file formats may be implemented |
| VASP, WIEN2k | published results only |

- If the book is insufficient, open an issue there. Do not guess, and do not look into a forbidden source.
- Do not ask another agent for the contents of a forbidden source.
- Each pull request records the book commit, and every ported file with its origin.
- Dataset files (UPF and others) are not committed. See [docs/testing.md](docs/testing.md).

## Repository rules

The [tensor4all shared agent rules](https://github.com/tensor4all/tensor4all-agent-rules/) apply. Read `rules/index.md` first and load only
what the task needs:

```bash
gh api repos/tensor4all/tensor4all-agent-rules/contents/rules/index.md -H 'Accept: application/vnd.github.raw'
```

In addition:

- **Boundaries.** Follow the dependency table in [docs/architecture.md](docs/architecture.md). A new dependency between crates needs a change
  of that table in the same pull request.
- **Dependency check.** After changing a manifest, run `python3 scripts/check-deps.py`. It checks the table in
  [docs/architecture.md](docs/architecture.md), the versions recorded in `[workspace.dependencies]`, crate licences, and the
  `NOTICE`/`THIRD-PARTY` hook for ported code. Its tests run with `python3 -m unittest discover -s scripts/tests -v`.
- **Hot loops.** No allocation, formatting, logging or dynamic dispatch per band, per atom or per grid point.
- **Linear algebra** goes through tenferro. A hand-written contraction or factorization is marked with the reason.
- **Reductions are ordered**: the same number of ranks and threads gives bitwise the same result on a CPU.
- **Errors** are typed. A solver never reports an unconverged result as converged.
- **Build profiles** carry no debug information (`debug = 0`).
- **Tests** are small and fast, with fixed seeds. A tolerance is never relaxed without a stated reason.
- **Performance** changes to a kernel come with a measurement before and after.
- Every AI-written issue, comment and pull request discloses the model that wrote it.
