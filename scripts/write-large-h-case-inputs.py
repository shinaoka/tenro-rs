#!/usr/bin/env python3
"""Write the SIRIUS JSON input for the size-M 128-atom H timing case (issue #93).

The cell is a 4x4x4 supercell of the two-atom diamond Si primitive cell
(lattice constant 5.43 A, 128 atoms), one k point at Gamma, the PAW dataset
``si-paw-pbe`` from ``datasets/manifest.toml``, cutoff 50 Ry
(``gk_cutoff = sqrt(50)`` bohr^-1, ``pw_cutoff = 2 gk_cutoff``), Gaussian
smearing of width 0.005 Ha, PBE, 640 bands, and no symmetry reduction so the
SIRIUS block matches the full-sphere tenro driver.  The output is written
outside the repository; no dataset file is written into the repository.

Usage:
  python3 scripts/write-large-h-case-inputs.py --workdir DIR [--cache DIR]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
CELL_REPEAT = 4
A_ANGSTROM = 5.43
ECUTWFC_RY = 50.0
GK_CUTOFF_BOHR = ECUTWFC_RY**0.5
PW_CUTOFF_BOHR = 2.0 * GK_CUTOFF_BOHR
NUM_BANDS = 640
SMEARING_MODEL = "gaussian"
SMEARING_WIDTH_HA = 0.005
FUNCTIONAL = "PBE"
DATASET_ID = "si-paw-pbe"


class LargeCaseError(Exception):
    """An input-generation error."""


def load_script(name: str, filename: str):
    path = Path(__file__).with_name(filename)
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise LargeCaseError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def supercell_positions() -> list[tuple[float, float, float]]:
    basis = ((0.0, 0.0, 0.0), (0.25, 0.25, 0.25))
    positions = []
    for n2 in range(CELL_REPEAT):
        for n1 in range(CELL_REPEAT):
            for n0 in range(CELL_REPEAT):
                for b in basis:
                    positions.append(
                        (
                            (n0 + b[0]) / CELL_REPEAT,
                            (n1 + b[1]) / CELL_REPEAT,
                            (n2 + b[2]) / CELL_REPEAT,
                        )
                    )
    return positions


def build_input(datasets: dict[str, dict], cache_dir: Path, sweep) -> dict:
    calculation = {
        "id": "size-m-si-paw-pbe-128",
        "functional": FUNCTIONAL,
        "datasets": [DATASET_ID],
    }
    smearing = sweep.resolve_smearing(SMEARING_MODEL, SMEARING_WIDTH_HA)
    model = sweep.build_model(calculation, datasets, cache_dir, smearing)
    if len(model["species"]) != 1 or model["species"][0]["element"] != "Si":
        raise LargeCaseError(f"{DATASET_ID} must provide one Si species")
    species = model["species"][0]
    model["cell_angstrom"] = A_ANGSTROM
    model["atoms"] = [
        {
            "species": species["label"],
            "element": species["element"],
            "frac": position,
            "mag": 0.0,
        }
        for position in supercell_positions()
    ]
    sirius_input = sweep.generate_sirius_input(model)
    # 4x the FCC primitive vectors a/2*(0,1,1), a/2*(1,0,1), a/2*(1,1,0);
    # lattice_vectors_scale is the lattice constant a in bohr.
    sirius_input["unit_cell"]["lattice_vectors"] = [
        [0.0, 2.0, 2.0],
        [2.0, 0.0, 2.0],
        [2.0, 2.0, 0.0],
    ]
    params = sirius_input["parameters"]
    params["gk_cutoff"] = GK_CUTOFF_BOHR
    params["pw_cutoff"] = PW_CUTOFF_BOHR
    params["num_bands"] = NUM_BANDS
    params["use_symmetry"] = False
    params["use_ibz"] = False
    return sirius_input


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--workdir",
        type=Path,
        default=Path.home() / "work" / "tenro-ref" / "size-m-128",
        help="directory for the generated input (default: %(default)s)",
    )
    parser.add_argument(
        "--cache",
        type=Path,
        help="dataset cache (default: fetch-datasets.py default)",
    )
    args = parser.parse_args(argv)
    try:
        sweep = load_script("tenro_run_reference_sweep", "run-reference-sweep.py")
        fetch_datasets = sweep.load_fetch_datasets()
        workdir = sweep.outside_repo(args.workdir, "work directory")
        datasets, _ = fetch_datasets.validate(
            REPO_ROOT / "datasets" / "manifest.toml",
            REPO_ROOT / "datasets" / "calculations.toml",
        )
        cache_dir = (
            args.cache if args.cache is not None else fetch_datasets.default_cache_dir()
        ).resolve()
        if cache_dir.is_relative_to(REPO_ROOT):
            raise LargeCaseError(
                f"dataset cache {cache_dir} is inside the repository {REPO_ROOT}"
            )
        sirius_input = build_input(datasets, cache_dir, sweep)
        sirius_dir = workdir / "sirius"
        sirius_dir.mkdir(parents=True, exist_ok=True)
        output = sirius_dir / "sirius.json"
        output.write_text(json.dumps(sirius_input, indent=2) + "\n", encoding="utf-8")
        print(f"large-h-case: wrote {output}")
        return 0
    except Exception as error:
        print(f"write-large-h-case-inputs: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
