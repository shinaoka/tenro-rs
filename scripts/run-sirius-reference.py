#!/usr/bin/env python3
"""Run the SIRIUS reference driver for the stage-2 gate calculations.

Inputs are generated with the same calculation table as
scripts/run-reference-sweep.py, but only the SIRIUS JSON input is used.  The
driver outputs and the per-quantity manifest are written outside the
repository.  The default calculations are the three stage-2 gate cases.

Usage:
  python3 scripts/run-sirius-reference.py --workdir DIR \
      --driver PATH/tenro-sirius-reference [--cache DIR] [--only ID[,ID...]]
      [--timeout SECONDS] [--max-iter N]
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import json
import os
import platform
import re
import shlex
import socket
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CALCULATIONS = (
    "stage2-gate-nc-lda",
    "stage2-gate-us-lda",
    "stage2-gate-paw-lda",
)
EXPECTED_RECORDS = (
    "projectors",
    "augmentation-q",
    "d-operator",
    "onsite",
    "energy-terms",
    "vloc",
    "potential",
    "scf-step",
)
MANIFEST_COLUMNS = (
    "calculation",
    "record",
    "quantity",
    "program",
    "version",
    "input",
    "datasets",
    "command",
    "machine",
    "file",
)


class ReferenceRunError(Exception):
    """An input-generation or driver-run error."""


def load_sweep():
    path = Path(__file__).with_name("run-reference-sweep.py")
    spec = importlib.util.spec_from_file_location("tenro_run_reference_sweep", path)
    if spec is None or spec.loader is None:
        raise ReferenceRunError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def outside_repo(path: Path, label: str) -> Path:
    resolved = path.resolve()
    if resolved.is_relative_to(REPO_ROOT):
        raise ReferenceRunError(f"{label} {resolved} is inside the repository {REPO_ROOT}")
    return resolved


def parse_records(text: str) -> list[dict]:
    """Extract per-record metadata and the names of stored quantities."""
    records: list[dict] = []
    current: dict | None = None
    for line in text.splitlines():
        if line.startswith("record "):
            current = {"record": line.split(None, 1)[1], "meta": {}, "quantities": []}
            continue
        if current is None:
            continue
        if line == "end":
            records.append(current)
            current = None
            continue
        parts = line.split(None, 2)
        if not parts:
            continue
        if parts[0] == "meta" and len(parts) >= 3:
            current["meta"][parts[1]] = parts[2]
        elif parts[0] in ("int", "float") and len(parts) >= 3:
            current["quantities"].append(parts[1])
        elif parts[0] == "array" and len(parts) >= 3:
            current["quantities"].append(parts[1])
    if current is not None:
        raise ReferenceRunError("driver output ended inside a record")
    return records


def validate_records(calc_id: str, records: list[dict]) -> None:
    """Require each expected record kind exactly once before publishing."""
    counts = {kind: 0 for kind in EXPECTED_RECORDS}
    unexpected: list[str] = []
    for record in records:
        kind = record["record"]
        if kind in counts:
            counts[kind] += 1
        else:
            unexpected.append(kind)
    missing = [kind for kind, count in counts.items() if count == 0]
    duplicate = [f"{kind} (x{count})" for kind, count in counts.items() if count > 1]
    problems = []
    if missing:
        problems.append("missing " + ", ".join(missing))
    if duplicate:
        problems.append("duplicate " + ", ".join(duplicate))
    if unexpected:
        problems.append("unexpected " + ", ".join(unexpected))
    if problems:
        raise ReferenceRunError(
            f"{calc_id}: incomplete driver output: " + "; ".join(problems)
        )


CALC_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


def safe_calc_dir(workdir: Path, calc_id: str) -> Path:
    if not CALC_ID_RE.fullmatch(calc_id) or calc_id in (".", ".."):
        raise ReferenceRunError(f"invalid calculation id {calc_id!r}")
    calc_dir = (workdir / calc_id).resolve()
    if not calc_dir.is_relative_to(workdir) or calc_dir == workdir:
        raise ReferenceRunError(f"calculation path {calc_dir} escapes {workdir}")
    return calc_dir


def write_gate_input(
    sweep,
    workdir: Path,
    calculation: dict,
    datasets: dict[str, dict],
    cache_dir: Path,
    fetch_datasets,
) -> Path:
    calc_id = calculation["id"]
    calc_dir = safe_calc_dir(workdir, calc_id)
    for ref in calculation["datasets"]:
        entry = datasets[ref]
        path = (cache_dir / entry["filename"]).resolve()
        if not path.is_file():
            raise ReferenceRunError(
                f"{calc_id}: missing dataset file {path} for {ref}; run scripts/fetch-datasets.py"
            )
        actual = fetch_datasets.sha256_file(path)
        if actual != entry["sha256"]:
            raise ReferenceRunError(
                f"{calc_id}: dataset {ref} at {path} has sha256 {actual}, expected {entry['sha256']}"
            )
    model = sweep.build_model(calculation, datasets, cache_dir)
    gate_input = calc_id.startswith("stage2-gate-")
    if gate_input:
        # Use the standard diamond Si primitive cell (FCC primitive vectors
        # and two atoms, a = 5.43 A) for the stage-2 gate cases.  The generic
        # sweep cell (one atom in a simple-cubic 5.43 A box) gives small
        # negative US/PAW densities where SIRIUS clips the XC field; the book
        # excludes such fields from reference comparisons.
        if len(model["species"]) != 1:
            raise ReferenceRunError(f"{calc_id}: stage-2 gate input needs one species")
        species = model["species"][0]
        model["cell_angstrom"] = 5.43
        model["atoms"] = [
            {
                "species": species["label"],
                "element": species["element"],
                "frac": (0.0, 0.0, 0.0),
                "mag": 0.0,
            },
            {
                "species": species["label"],
                "element": species["element"],
                "frac": (0.25, 0.25, 0.25),
                "mag": 0.0,
            },
        ]
    sirius_input = sweep.generate_sirius_input(model)
    if gate_input:
        # FCC primitive vectors in units of the lattice constant a: a/2*(0,1,1),
        # a/2*(1,0,1), a/2*(1,1,0); lattice_vectors_scale is a in bohr.
        sirius_input["unit_cell"]["lattice_vectors"] = [
            [0.0, 0.5, 0.5],
            [0.5, 0.0, 0.5],
            [0.5, 0.5, 0.0],
        ]
    sirius_dir = calc_dir / "sirius"
    sirius_dir.mkdir(parents=True, exist_ok=True)
    input_path = sirius_dir / "sirius.json"
    input_path.write_text(json.dumps(sirius_input, indent=2) + "\n", encoding="utf-8")
    return input_path


def write_manifest(path: Path, rows: list[dict]) -> None:
    lines = ["\t".join(MANIFEST_COLUMNS)]
    for row in rows:
        values = []
        for column in MANIFEST_COLUMNS:
            value = str(row.get(column, "")).replace("\t", " ").replace("\n", " ").strip()
            values.append(value)
        lines.append("\t".join(values))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(args: argparse.Namespace) -> int:
    workdir = outside_repo(args.workdir, "work directory")
    driver = outside_repo(args.driver, "driver executable")
    if not driver.is_file():
        raise ReferenceRunError(f"driver executable not found: {driver}")
    if args.timeout <= 0:
        raise ReferenceRunError("--timeout must be positive")

    sweep = load_sweep()
    fetch_datasets = sweep.load_fetch_datasets()
    datasets, calculations = fetch_datasets.validate(args.manifest, args.calculations)
    by_id = {calculation["id"]: calculation for calculation in calculations}
    requested = []
    for value in args.only:
        requested.extend(part.strip() for part in value.split(","))
    if not requested:
        requested = list(DEFAULT_CALCULATIONS)
    missing = [calc_id for calc_id in requested if calc_id not in by_id]
    if missing:
        raise ReferenceRunError(f"unknown calculation id(s): {', '.join(missing)}")
    cache_dir = (args.cache if args.cache is not None else fetch_datasets.default_cache_dir()).resolve()
    if cache_dir.is_relative_to(REPO_ROOT):
        raise ReferenceRunError(f"dataset cache {cache_dir} is inside the repository {REPO_ROOT}")

    workdir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    machine = args.machine or socket.gethostname()
    for calc_id in requested:
        calculation = by_id[calc_id]
        input_path = write_gate_input(sweep, workdir, calculation, datasets, cache_dir, fetch_datasets)
        calc_dir = safe_calc_dir(workdir, calc_id)
        output_path = calc_dir / f"{calc_id}.ref"
        dataset_args = []
        for ref in calculation["datasets"]:
            entry = datasets[ref]
            dataset_args.append(f"--dataset={ref}={entry['sha256']}")
        base_command = [
            str(driver),
            f"--input={input_path}",
            f"--output={output_path}",
            "--mode=all",
            f"--calculation={calc_id}",
            *dataset_args,
            f"--max-iter={args.max_iter}",
            f"--density-tol={args.density_tol}",
            f"--energy-tol={args.energy_tol}",
            f"--iter-tol={args.iter_tol}",
            f"--step-tol={args.step_tol}",
        ]
        command_text = shlex.join(base_command)
        command = [*base_command, f"--command={command_text}"]
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        if args.ld_library_path:
            env["LD_LIBRARY_PATH"] = args.ld_library_path + (
                os.pathsep + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else ""
            )
        print("+", shlex.join(command), flush=True)
        stdout_path = output_path.with_suffix(".out")
        stderr_path = output_path.with_suffix(".err")
        with stdout_path.open("wb") as stdout_file, stderr_path.open("wb") as stderr_file:
            result = subprocess.run(
                command,
                cwd=output_path.parent,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=stdout_file,
                stderr=stderr_file,
                timeout=args.timeout,
            )
        if result.returncode != 0:
            detail = stderr_path.read_text(encoding="utf-8", errors="replace").strip().splitlines()
            tail = detail[-1] if detail else ""
            raise ReferenceRunError(f"{calc_id}: driver failed ({result.returncode}): {tail}")
        records = parse_records(output_path.read_text(encoding="utf-8"))
        validate_records(calc_id, records)
        for record in records:
            meta = record["meta"]
            datasets_text = ";".join(
                f"{key[len('dataset.'):]}={value}"
                for key, value in sorted(meta.items())
                if key.startswith("dataset.")
            )
            for quantity in record["quantities"]:
                rows.append(
                    {
                        "calculation": calc_id,
                        "record": record["record"],
                        "quantity": quantity,
                        "program": meta.get("program", ""),
                        "version": meta.get("version", ""),
                        "input": str(input_path),
                        "datasets": datasets_text,
                        "command": meta.get("command", command_text),
                        "machine": meta.get("machine", machine),
                        "file": str(output_path),
                    }
                )
        print(f"{calc_id}: wrote {len(records)} records to {output_path}", flush=True)

    manifest_path = workdir / "manifest.tsv"
    write_manifest(manifest_path, rows)
    summary = {
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "host": machine,
        "platform": platform.platform(),
        "workdir": str(workdir),
        "cache_dir": str(cache_dir),
        "driver": str(driver),
        "driver_sha256": __import__("hashlib").sha256(driver.read_bytes()).hexdigest(),
        "max_iter": args.max_iter,
        "density_tol": args.density_tol,
        "energy_tol": args.energy_tol,
        "iter_tol": args.iter_tol,
        "step_tol": args.step_tol,
        "calculations": requested,
        "manifest": str(manifest_path),
        "rows": len(rows),
    }
    (workdir / "run-summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"manifest: {manifest_path} ({len(rows)} rows)")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--workdir",
        type=Path,
        default=Path.home() / "work" / "tenro-ref" / "p68.3",
        help="directory for generated inputs, driver outputs and manifest (default: %(default)s)",
    )
    parser.add_argument("--driver", type=Path, required=True, help="tenro-sirius-reference executable")
    parser.add_argument("--cache", type=Path, help="dataset cache (default: fetch-datasets.py default)")
    parser.add_argument("--manifest", type=Path, default=REPO_ROOT / "datasets" / "manifest.toml")
    parser.add_argument(
        "--calculations", type=Path, default=REPO_ROOT / "datasets" / "calculations.toml"
    )
    parser.add_argument(
        "--only",
        action="append",
        default=[],
        metavar="ID[,ID...]",
        help="run only these calculation ids (default: the three stage-2 gate cases)",
    )
    parser.add_argument("--timeout", type=float, default=300.0, help="seconds per driver run")
    parser.add_argument("--max-iter", type=int, default=50)
    parser.add_argument("--density-tol", type=float, default=1e-8)
    parser.add_argument("--energy-tol", type=float, default=1e-10)
    parser.add_argument("--iter-tol", type=float, default=1e-10)
    parser.add_argument("--step-tol", type=float, default=1e-12)
    parser.add_argument("--machine", help="machine name recorded in the manifest")
    parser.add_argument("--ld-library-path", help="value added to LD_LIBRARY_PATH")
    args = parser.parse_args(argv)
    try:
        return run(args)
    except Exception as error:
        print(f"run-sirius-reference: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
