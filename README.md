# tenro-rs

**tenro-rs is an experimental implementation for research. Its purpose is to test and improve
[tenferro](https://github.com/tensor4all/tenferro-rs), the tensor library it is built on, in a demanding application.**

A plane-wave electronic-structure code in Rust for PAW, ultrasoft and norm-conserving pseudopotentials:
self-consistent field (SCF), forces, stress, bands, structure relaxation and maximally localized Wannier functions.

The name comes from 天狼 (tenrō), the Sino-Japanese name of the star Sirius. Many algorithms follow
[SIRIUS](https://github.com/electronic-structure/SIRIUS). tenro-rs is a separate project and is not endorsed by the SIRIUS or
Quantum ESPRESSO developers.

## Status

Early implementation. The workspace and the `tenro-atomdata` crate (radial grids,
splines, real harmonics with gradients, harmonic rotations, Gaunt coefficients,
Lebedev grids and dataset helpers) are in place; the plane-wave kernels and SCF
driver are not implemented yet.

## Documents

| Document | Content |
|---|---|
| [docs/decisions.md](docs/decisions.md) | What is decided, what is proposed, what is open |
| [docs/architecture.md](docs/architecture.md) | Crates, boundaries, data types, SCF driver, porting from SIRIUS |
| [docs/performance.md](docs/performance.md) | Layouts, threads, MPI, FFT variants, one GPU, gates |
| [docs/qe-interface.md](docs/qe-interface.md) | `pw.x` input subset and output files |
| [docs/testing.md](docs/testing.md) | Test levels, reference programs, tolerances |
| [docs/plan.md](docs/plan.md) | Tasks, dependencies, acceptance criteria, risks |
| [docs/implementation.md](docs/implementation.md) | Steps of each stage, order, parallel lanes, gates, reviews |

Equations, conventions and algorithms are **not** repeated here. They are in the PAW part of the
[specification book](https://github.com/shinaoka/ab-initio-common-rust-substrate/tree/main/src/methods/paw), at the commit recorded in
[`SPEC_VERSION`](SPEC_VERSION).

## Development checks

- `python3 scripts/check-deps.py` compares `cargo metadata` with the dependency table of
  [docs/architecture.md](docs/architecture.md): allowed inter-crate edges, forbidden external dependencies, the versions
  recorded in `[workspace.dependencies]`, crate licences, and the notice hook for ported code.
- `python3 -m unittest discover -s scripts/tests -v` tests that a forbidden dependency, a missing licence, a disallowed
  inter-crate edge and a wrong source or version make the script fail.
- CI also runs a feature-off build (`no-mpi`) and one MPI job (`mpirun -np 2` on the `tenro-planewave` and `tenro` test
  binaries with `--features mpi`).

## Licence

New code: [Apache-2.0](LICENSE-APACHE) or [MIT](LICENSE-MIT), at your option. Crates that contain code ported from SIRIUS or its
libraries also carry BSD-3-Clause and keep the original notices; each crate states its own licence.
