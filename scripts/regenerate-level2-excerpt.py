#!/usr/bin/env python3
"""Regenerate the committed level-2 nc SIRIUS reference excerpt.

The full stage-2 gate records stay outside the repository.  This script runs
the SIRIUS reference driver on one small norm-conserving silicon cell and
writes only the `potential` and `energy-terms` records to the committed excerpt
`reference/level2-nc-lda.ref` (paths are replaced by placeholders).

Usage:
  python3 scripts/regenerate-level2-excerpt.py --driver PATH \
      --workdir DIR [--cache DIR] [--output PATH]
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import socket
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
MANIFEST = REPO_ROOT / "datasets" / "manifest.toml"
CALCULATIONS = REPO_ROOT / "datasets" / "calculations.toml"
DEFAULT_OUTPUT = REPO_ROOT / "reference" / "level2-nc-lda.ref"
RECORDS = ("potential", "energy-terms")
DATASET_ID = "si-nc-lda"
DATASET_SHA256 = "6af85a098ae3dbc4b76c3995bda941d2b67950df43d4a4c3dc7db41bae27e35c"


class ExcerptError(Exception):
    """Input or driver error while regenerating the excerpt."""


def load_fetch_datasets():
    path = REPO_ROOT / "scripts" / "fetch-datasets.py"
    spec = importlib.util.spec_from_file_location("tenro_fetch_datasets", path)
    if spec is None or spec.loader is None:
        raise ExcerptError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def outside_repo(path: Path, label: str) -> Path:
    resolved = path.resolve()
    if resolved.is_relative_to(REPO_ROOT):
        raise ExcerptError(f"{label} {resolved} is inside the repository {REPO_ROOT}")
    return resolved


def build_input(dataset_path: Path) -> dict:
    return {
        "control": {"processing_unit": "cpu", "verbosity": 1},
        "parameters": {
            "electronic_structure_method": "pseudopotential",
            "xc_functionals": ["XC_LDA_X", "XC_LDA_C_PW"],
            "smearing_width": 0.005,
            "use_symmetry": True,
            "gk_cutoff": 2.0,
            "pw_cutoff": 4.0,
            "energy_tol": 0.0001,
            "num_dft_iter": 2,
            "ngridk": [1, 1, 1],
            "num_mag_dims": 0,
        },
        "iterative_solver": {"type": "davidson", "num_steps": 20},
        "unit_cell": {
            "lattice_vectors": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            "lattice_vectors_scale": 6.0,
            "atom_types": ["Si"],
            "atom_files": {"Si": str(dataset_path)},
            "atoms": {"Si": [[0.0, 0.0, 0.0]]},
        },
        "mixer": {"beta": 0.7, "type": "anderson", "max_history": 8},
    }


def extract_records(text: str, records: tuple[str, ...]) -> list[str]:
    lines = text.splitlines()
    if not lines or lines[0] != "tenro-reference 1":
        raise ExcerptError("driver output has no tenro-reference 1 header")
    found: dict[str, list[str]] = {}
    index = 0
    while index < len(lines):
        if lines[index].startswith("record "):
            kind = lines[index].split(None, 1)[1]
            end = index
            while end < len(lines) and lines[end] != "end":
                end += 1
            if end == len(lines):
                raise ExcerptError(f"driver output record {kind} has no end")
            if kind in records:
                found[kind] = lines[index : end + 1]
            index = end + 1
        else:
            index += 1
    missing = [kind for kind in records if kind not in found]
    if missing:
        raise ExcerptError("driver output is missing records: " + ", ".join(missing))
    return [line for kind in records for line in found[kind]]


def run(args: argparse.Namespace) -> int:
    workdir = outside_repo(args.workdir, "work directory")
    driver = outside_repo(args.driver, "driver executable")
    if not driver.is_file():
        raise ExcerptError(f"driver executable not found: {driver}")
    fetch_datasets = load_fetch_datasets()
    datasets, _ = fetch_datasets.validate(MANIFEST, CALCULATIONS)
    entry = datasets[DATASET_ID]
    cache = (args.cache if args.cache is not None else fetch_datasets.default_cache_dir()).resolve()
    if cache.is_relative_to(REPO_ROOT):
        raise ExcerptError(f"dataset cache {cache} is inside the repository {REPO_ROOT}")
    dataset_path = (cache / entry["filename"]).resolve()
    if not dataset_path.is_file():
        raise ExcerptError(
            f"missing dataset file {dataset_path}; run scripts/fetch-datasets.py --only {DATASET_ID}"
        )
    actual = hashlib.sha256(dataset_path.read_bytes()).hexdigest()
    if actual != DATASET_SHA256:
        raise ExcerptError(f"dataset {DATASET_ID} has sha256 {actual}, expected {DATASET_SHA256}")

    calc_dir = workdir / "level2-nc-lda"
    calc_dir.mkdir(parents=True, exist_ok=True)
    input_path = calc_dir / "sirius.json"
    output_path = calc_dir / "level2-nc-lda.ref"
    input_path.write_text(json.dumps(build_input(dataset_path), indent=2) + "\n", encoding="utf-8")
    command = [
        str(driver),
        f"--input={input_path}",
        f"--output={output_path}",
        "--mode=components",
        "--calculation=level2-nc-lda",
        f"--dataset={DATASET_ID}={DATASET_SHA256}",
        "--max-iter=50",
        "--density-tol=1e-08",
        "--energy-tol=1e-10",
        "--iter-tol=1e-10",
        "--step-tol=1e-12",
    ]
    placeholder_command = (
        f"<driver> --input=<workdir>/level2-nc-lda/sirius.json "
        f"--output=<workdir>/level2-nc-lda/level2-nc-lda.ref --mode=components "
        f"--calculation=level2-nc-lda --dataset={DATASET_ID}={DATASET_SHA256} "
        "--max-iter=50 --density-tol=1e-08 --energy-tol=1e-10 --iter-tol=1e-10 --step-tol=1e-12"
    )
    command.extend([f"--command={placeholder_command}", f"--machine={args.machine or socket.gethostname()}"])
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    result = subprocess.run(command, cwd=calc_dir, env=env, stdin=subprocess.DEVNULL)
    if result.returncode != 0:
        raise ExcerptError(f"driver failed ({result.returncode})")
    lines = extract_records(output_path.read_text(encoding="utf-8"), RECORDS)
    replacements = {
        str(input_path): "<workdir>/level2-nc-lda/sirius.json",
        str(output_path): "<workdir>/level2-nc-lda/level2-nc-lda.ref",
        str(dataset_path): f"<dataset-cache>/{entry['filename']}",
    }
    cleaned = []
    for line in lines:
        for old, new in replacements.items():
            line = line.replace(old, new)
        cleaned.append(line)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(["tenro-reference 1", *cleaned]) + "\n", encoding="utf-8")
    print(f"wrote {args.output} ({args.output.stat().st_size} bytes)")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--driver", type=Path, required=True, help="tenro-sirius-reference executable")
    parser.add_argument("--workdir", type=Path, required=True, help="work directory outside the repository")
    parser.add_argument("--cache", type=Path, help="dataset cache (default: fetch-datasets.py default)")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="excerpt output path")
    parser.add_argument("--machine", help="machine name recorded in the records")
    args = parser.parse_args(argv)
    try:
        return run(args)
    except Exception as error:
        print(f"regenerate-level2-excerpt: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
