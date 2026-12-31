#!/usr/bin/env python3
"""Write the committed SIRIUS and QE inputs of the step-0.7 gate cases.

The inputs are generated from datasets/calculations.toml and
datasets/manifest.toml with the same functions as
scripts/run-reference-sweep.py.  Dataset cache paths are replaced by the
placeholder `<dataset-cache>`, so no dataset file is stored in the repository.
The smearing model is Fermi-Dirac for the metallic gate cases
(gate-al-fcc, gate-al-slab, t4.3-srvo3) and Gaussian for the others, with
width 0.005 Ha (0.01 Ry in QE), matching issue #2.

Usage:
  python3 scripts/write-gate-case-inputs.py [--output-dir DIR] [--check]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
MANIFEST = REPO_ROOT / "datasets" / "manifest.toml"
CALCULATIONS = REPO_ROOT / "datasets" / "calculations.toml"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "reference" / "gate-cases" / "inputs"
CACHE_PLACEHOLDER = "<dataset-cache>"
SMEARING_WIDTH_HA = 0.005

GATE_CASES = (
    "gate-si-diamond",
    "gate-al-fcc",
    "gate-tio2-rutile",
    "gate-al-slab",
    "gate-si-large-gamma",
    "t4.3-srvo3",
    "t0.2-cu-nc-pbe",
    "t0.2-v-nc-pbe",
    "t0.2-isolated-si-paw",
    "t0.2-isolated-o-paw",
    "t0.2-isolated-al-paw",
    "t0.2-isolated-fe-paw",
    "t0.2-isolated-ti-paw",
    "t0.2-isolated-cu-paw",
    "t0.2-isolated-sr-paw",
    "t0.2-isolated-v-paw",
)
METALLIC_CASES = ("gate-al-fcc", "gate-al-slab", "t4.3-srvo3")
# Explicit QE FFT grids for the startup decks that have them.  The isolated Sr
# grid is the SIRIUS coarse grid of the p385.1 rerun; the SrVO3 grid is the
# SIRIUS coarse grid of the p359.1 unstrained run (same cell and cutoffs).
QE_FFT_GRIDS = {
    "t0.2-isolated-sr-paw": (75, 75, 75),
    "t4.3-srvo3": (27, 27, 27),
}


class GateInputError(Exception):
    """An input-generation or check error."""


def load_sweep():
    path = Path(__file__).with_name("run-reference-sweep.py")
    spec = importlib.util.spec_from_file_location("tenro_run_reference_sweep", path)
    if spec is None or spec.loader is None:
        raise GateInputError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def canonical_inputs(case: str, calculation: dict, datasets: dict, sweep, cache_dir: Path):
    model_name = "fermi-dirac" if case in METALLIC_CASES else "gaussian"
    smearing = sweep.resolve_smearing(model_name, SMEARING_WIDTH_HA)
    model = sweep.build_model(calculation, datasets, cache_dir, smearing)
    sirius = sweep.generate_sirius_input(model)
    sirius["unit_cell"]["atom_files"] = {
        label: f"{CACHE_PLACEHOLDER}/{Path(path).name}"
        for label, path in sirius["unit_cell"]["atom_files"].items()
    }
    qe = sweep.generate_qe_input(model, cache_dir, QE_FFT_GRIDS.get(case))
    qe = qe.replace(str(cache_dir.resolve()), CACHE_PLACEHOLDER)
    sirius_text = json.dumps(sirius, indent=2) + "\n"
    return sirius_text, qe


def write_inputs(output_dir: Path) -> list[str]:
    sweep = load_sweep()
    fetch_datasets = sweep.load_fetch_datasets()
    datasets, calculations = fetch_datasets.validate(MANIFEST, CALCULATIONS)
    by_id = {calculation["id"]: calculation for calculation in calculations}
    missing = [case for case in GATE_CASES if case not in by_id]
    if missing:
        raise GateInputError(f"missing calculation id(s): {', '.join(missing)}")

    written: list[str] = []
    with tempfile.TemporaryDirectory() as temporary:
        cache_dir = Path(temporary) / "cache"
        cache_dir.mkdir()
        for entry in datasets.values():
            (cache_dir / entry["filename"]).write_text("", encoding="utf-8")
        for case in GATE_CASES:
            sirius_text, qe_text = canonical_inputs(
                case, by_id[case], datasets, sweep, cache_dir
            )
            case_dir = output_dir / case
            case_dir.mkdir(parents=True, exist_ok=True)
            (case_dir / "sirius.json").write_text(sirius_text, encoding="utf-8")
            (case_dir / "qe.in").write_text(qe_text, encoding="utf-8")
            written.append(case)
    return written


def check_inputs(output_dir: Path) -> list[str]:
    sweep = load_sweep()
    fetch_datasets = sweep.load_fetch_datasets()
    datasets, calculations = fetch_datasets.validate(MANIFEST, CALCULATIONS)
    by_id = {calculation["id"]: calculation for calculation in calculations}
    missing = [case for case in GATE_CASES if case not in by_id]
    if missing:
        raise GateInputError(f"missing calculation id(s): {', '.join(missing)}")

    problems: list[str] = []
    with tempfile.TemporaryDirectory() as temporary:
        cache_dir = Path(temporary) / "cache"
        cache_dir.mkdir()
        for entry in datasets.values():
            (cache_dir / entry["filename"]).write_text("", encoding="utf-8")
        for case in GATE_CASES:
            sirius_text, qe_text = canonical_inputs(
                case, by_id[case], datasets, sweep, cache_dir
            )
            for name, expected in (("sirius.json", sirius_text), ("qe.in", qe_text)):
                path = output_dir / case / name
                if not path.is_file():
                    problems.append(f"{path}: missing")
                elif path.read_text(encoding="utf-8") != expected:
                    problems.append(f"{path}: differs from regenerated input")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="input directory (default: %(default)s)",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="check that the committed inputs match the regenerated ones",
    )
    args = parser.parse_args(argv)
    try:
        if args.check:
            problems = check_inputs(args.output_dir)
            if problems:
                for problem in problems:
                    print(f"write-gate-case-inputs: {problem}", file=sys.stderr)
                return 1
            print(f"write-gate-case-inputs: ok: {len(GATE_CASES)} cases match")
            return 0
        written = write_inputs(args.output_dir)
        print(f"write-gate-case-inputs: wrote {len(written)} cases to {args.output_dir}")
        return 0
    except Exception as error:
        print(f"write-gate-case-inputs: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
