#!/usr/bin/env python3
"""Generate inputs and start every calculation of T0.2 once in SIRIUS and QE.

Each entry of datasets/calculations.toml is one combination.  For every
combination the runner writes a SIRIUS JSON input and a QE pw.x input using
the elements, species and dataset files of datasets/manifest.toml, then starts
each program once with a short time limit.  No SCF convergence is required and
no timing is recorded.  The table has the columns:

  combination, program, status (started/failed), exit_status, first_error_line

A run that hits the time limit is recorded as started with exit_status=timeout.
The work directory and the dataset cache must be outside the repository.
Exit status 0 means the table was written; failures of individual programs are
recorded in the table and summarized in sweep-summary.json.

Usage:
  python3 scripts/run-reference-sweep.py --workdir DIR \
      --sirius PREFIX/bin/sirius.scf --qe QE/bin/pw.x \
      [--cache DIR] [--timeout SECONDS] [--ranks N] [--only ID[,ID...]] \
      [--smearing MODEL] [--smearing-width HA]

The smearing model (gaussian, fermi-dirac, methfessel-paxton or
marzari-vanderbilt) and width in Hartree apply to both programs and are
written into the generated inputs and sweep-summary.json.  The defaults are
gaussian and 0.005 Ha (0.01 Ry for QE).

A calculation entry may give an explicit geometry instead of the generic
cell: `lattice_angstrom` (3x3 rows), `atoms` (label, frac and optional mag),
`kgrid`, `use_symmetry`, `threads` and `timeout_seconds`.  These fields are
used by the step-0.7 gate cases.
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import json
import math
import os
import platform
import re
import shutil
import signal
import socket
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
BOHR_TO_ANGSTROM = 0.529177210903
GK_CUTOFF_BOHR = 5.0
PW_CUTOFF_BOHR = 10.0
ECUTWFC_RY = GK_CUTOFF_BOHR**2
ECUTRHO_RY = PW_CUTOFF_BOHR**2
SIRIUS_SMEARING_HA = 0.005
QE_SMEARING_RY = 2.0 * SIRIUS_SMEARING_HA
DEFAULT_SMEARING_MODEL = "gaussian"
HA_TO_RY = 2.0
KG_RID = [1, 1, 1]
MAX_MPI_RANKS = 6

TABLE_COLUMNS = ("combination", "program", "status", "exit_status", "first_error_line")

MASSES = {
    "Si": 28.0855,
    "O": 15.999,
    "Al": 26.9815,
    "Fe": 55.845,
    "Ti": 47.867,
    "Cu": 63.546,
    "Sr": 87.62,
    "V": 50.9415,
}

SIRIUS_XC = {
    "PBE": ["XC_GGA_X_PBE", "XC_GGA_C_PBE"],
    "LDA-PW": ["XC_LDA_X", "XC_LDA_C_PW"],
    "LDA-PZ": ["XC_LDA_X", "XC_LDA_C_PZ"],
}

QE_XC = {
    "PBE": "PBE",
    "LDA-PW": "PW",
    "LDA-PZ": "PZ",
}

# canonical model -> (SIRIUS name, QE name)
SMEARING_MODELS = {
    "gaussian": ("gaussian", "gaussian"),
    "fermi-dirac": ("fermi_dirac", "fermi-dirac"),
    "methfessel-paxton": ("methfessel_paxton", "methfessel-paxton"),
    "marzari-vanderbilt": ("cold", "marzari-vanderbilt"),
}
SMEARING_ALIASES = {
    "cold": "marzari-vanderbilt",
}

SPIN_MARKERS = ("magnetic", "antiferromagnetic", "unequal-spins", "two-spins")
ERROR_KEYWORDS = (
    "error",
    "fatal",
    "exception",
    "abort",
    "wrong",
    "missing",
    "cannot",
    "can't",
    "failed",
    "not found",
    "no such file",
    "invalid",
    "unknown",
    "too large",
    "does not exist",
    "crash",
    "stopping",
    "unrecognized",
)


class SweepError(Exception):
    """An input-generation or runner error."""


def load_fetch_datasets():
    path = Path(__file__).with_name("fetch-datasets.py")
    spec = importlib.util.spec_from_file_location("tenro_fetch_datasets", path)
    if spec is None or spec.loader is None:
        raise SweepError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def outside_repo(path: Path, label: str) -> Path:
    resolved = path.resolve()
    if resolved.is_relative_to(REPO_ROOT):
        raise SweepError(f"{label} {resolved} is inside the repository {REPO_ROOT}")
    return resolved


def resolve_smearing(model: str, width_ha: float) -> dict:
    name = model.strip().lower().replace("_", "-")
    name = SMEARING_ALIASES.get(name, name)
    if name not in SMEARING_MODELS:
        allowed = ", ".join(SMEARING_MODELS)
        raise SweepError(f"unsupported smearing model {model!r}; expected one of: {allowed}")
    if not math.isfinite(width_ha) or width_ha <= 0.0:
        raise SweepError(f"smearing width must be positive and finite, got {width_ha}")
    sirius_name, qe_name = SMEARING_MODELS[name]
    return {
        "model": name,
        "width_ha": float(width_ha),
        "sirius": sirius_name,
        "qe": qe_name,
    }


def build_model(
    calculation: dict,
    datasets: dict[str, dict],
    cache_dir: Path,
    smearing: dict | None = None,
) -> dict:
    calc_id = calculation["id"]
    if smearing is None:
        smearing = resolve_smearing(DEFAULT_SMEARING_MODEL, SIRIUS_SMEARING_HA)
    functional = calculation["functional"]
    if functional not in SIRIUS_XC or functional not in QE_XC:
        raise SweepError(f"{calc_id}: unsupported functional {functional!r}")

    species = []
    for ref in calculation["datasets"]:
        entry = datasets[ref]
        path = (cache_dir / entry["filename"]).resolve()
        if not path.is_file():
            raise SweepError(
                f"{calc_id}: missing dataset file {path} for {ref}; run scripts/fetch-datasets.py"
            )
        species.append(
            {
                "id": ref,
                "label": entry["element"],
                "element": entry["element"],
                "filename": entry["filename"],
                "path": path,
                "mass": MASSES.get(entry["element"]),
            }
        )
    for item in species:
        if item["mass"] is None:
            raise SweepError(f"{calc_id}: no atomic mass recorded for {item['element']}")
    elements = [item["element"] for item in species]
    if len(set(elements)) != len(elements):
        raise SweepError(f"{calc_id}: duplicate element in dataset list {elements}")

    spin = any(marker in calc_id for marker in SPIN_MARKERS)
    antiferromagnetic = "antiferromagnetic" in calc_id
    atoms: list[dict] = []
    lattice = None
    kgrid = [int(value) for value in calculation.get("kgrid", KG_RID)]
    use_symmetry = bool(calculation.get("use_symmetry", True))
    threads = int(calculation.get("threads", 1))
    if threads < 1:
        raise SweepError(f"{calc_id}: threads must be >= 1")
    timeout_seconds = float(calculation.get("timeout_seconds", 0.0))
    if timeout_seconds < 0.0:
        raise SweepError(f"{calc_id}: timeout_seconds must be >= 0")

    if calculation.get("lattice_angstrom") is not None:
        # Explicit geometry for the step-0.7 gate cases (see the docstring).
        lattice = [[float(value) for value in row] for row in calculation["lattice_angstrom"]]
        if len(lattice) != 3 or any(len(row) != 3 for row in lattice):
            raise SweepError(f"{calc_id}: lattice_angstrom must be 3x3")
        labels = {item["label"]: item for item in species}
        for atom in calculation.get("atoms", []):
            label = atom.get("label")
            if label not in labels:
                raise SweepError(f"{calc_id}: atom label {label!r} not in datasets")
            frac = [float(value) for value in atom.get("frac", [])]
            if len(frac) != 3:
                raise SweepError(f"{calc_id}: atom {label!r} needs 3 fractional coordinates")
            atoms.append(
                {
                    "species": label,
                    "element": labels[label]["element"],
                    "frac": tuple(frac),
                    "mag": float(atom.get("mag", 0.0)),
                }
            )
        if not atoms:
            raise SweepError(f"{calc_id}: explicit geometry has no atoms")
        cell_a = None
    elif "isolated" in calc_id:
        cell_a = 12.0
        for index, element in enumerate(elements):
            atoms.append(
                {"species": element, "element": element, "frac": (0.0, 0.0, 0.0), "mag": 0.0}
            )
    elif calc_id == "t4.3-srvo3":
        # Cubic SrVO3 lattice constant in angstrom (3.84 A ~ 7.26 bohr).
        cell_a = 3.84
        positions = {
            "Sr": [(0.5, 0.5, 0.5)],
            "V": [(0.0, 0.0, 0.0)],
            "O": [(0.5, 0.0, 0.0), (0.0, 0.5, 0.0), (0.0, 0.0, 0.5)],
        }
        for element in elements:
            if element not in positions:
                raise SweepError(f"{calc_id}: no positions for {element}")
            for frac in positions[element]:
                atoms.append({"species": element, "element": element, "frac": frac, "mag": 0.0})
    else:
        cell_a = 5.43
        generic_positions = [(0.0, 0.0, 0.0), (0.5, 0.5, 0.5), (0.5, 0.0, 0.0), (0.0, 0.5, 0.0)]
        for index, element in enumerate(elements):
            frac = generic_positions[index % len(generic_positions)]
            mag = 1.0 if spin and element == "Fe" else 0.0
            atoms.append({"species": element, "element": element, "frac": frac, "mag": mag})
        if antiferromagnetic:
            fe_atoms = [atom for atom in atoms if atom["element"] == "Fe"]
            if len(fe_atoms) == 1:
                atoms.append(
                    {
                        "species": "Fe",
                        "element": "Fe",
                        "frac": (0.5, 0.5, 0.5),
                        "mag": -1.0,
                    }
                )
            else:
                for index, atom in enumerate(fe_atoms):
                    atom["mag"] = 1.0 if index % 2 == 0 else -1.0
            fe_atoms = [atom for atom in atoms if atom["element"] == "Fe"]
            if not fe_atoms:
                raise SweepError(f"{calc_id}: antiferromagnetic calculation has no Fe dataset")
            new_species = []
            for item in species:
                if item["element"] != "Fe":
                    new_species.append(item)
                    continue
                for index, atom in enumerate(fe_atoms, start=1):
                    label = f"Fe{index}"
                    new_species.append({**item, "label": label})
                    atom["species"] = label
            species = new_species

    for item in species:
        mags = [atom["mag"] for atom in atoms if atom["species"] == item["label"]]
        item["mag"] = mags[0] if mags else 0.0

    return {
        "id": calc_id,
        "functional": functional,
        "species": species,
        "atoms": atoms,
        "cell_angstrom": cell_a,
        "lattice_angstrom": lattice,
        "kgrid": kgrid,
        "use_symmetry": use_symmetry,
        "threads": threads,
        "timeout_seconds": timeout_seconds,
        "spin": spin,
        "antiferromagnetic": antiferromagnetic,
        "sirius_xc": SIRIUS_XC[functional],
        "qe_xc": QE_XC[functional],
        "smearing": dict(smearing),
    }


def generate_sirius_input(model: dict) -> dict:
    labels = [species["label"] for species in model["species"]]
    atoms_by_label: dict[str, list[list[float]]] = {label: [] for label in labels}
    for atom in model["atoms"]:
        coords = [float(value) for value in atom["frac"]]
        if model["spin"]:
            coords.extend([0.0, 0.0, float(atom["mag"])])
        atoms_by_label[atom["species"]].append(coords)
    if model.get("lattice_angstrom") is not None:
        lattice_vectors = [
            [value / BOHR_TO_ANGSTROM for value in row] for row in model["lattice_angstrom"]
        ]
        lattice_scale = 1.0
    else:
        lattice_vectors = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        lattice_scale = model["cell_angstrom"] / BOHR_TO_ANGSTROM
    return {
        "control": {
            "processing_unit": "cpu",
            "verbosity": 1,
        },
        "parameters": {
            "electronic_structure_method": "pseudopotential",
            "xc_functionals": list(model["sirius_xc"]),
            "smearing": model["smearing"]["sirius"],
            "smearing_width": model["smearing"]["width_ha"],
            "use_symmetry": model.get("use_symmetry", True),
            "gk_cutoff": GK_CUTOFF_BOHR,
            "pw_cutoff": PW_CUTOFF_BOHR,
            "energy_tol": 1e-4,
            "num_dft_iter": 2,
            "ngridk": list(model.get("kgrid", KG_RID)),
            "num_mag_dims": 1 if model["spin"] else 0,
        },
        "iterative_solver": {
            "type": "davidson",
        },
        "unit_cell": {
            "lattice_vectors": lattice_vectors,
            "lattice_vectors_scale": lattice_scale,
            "atom_types": labels,
            "atom_files": {
                species["label"]: str(species["path"]) for species in model["species"]
            },
            "atoms": atoms_by_label,
        },
        "mixer": {
            "beta": 0.7,
            "type": "anderson",
            "max_history": 8,
        },
    }


def generate_qe_input(model: dict, cache_dir: Path, fft_grid: tuple[int, int, int] | None = None) -> str:
    prefix = re.sub(r"[^A-Za-z0-9_]", "_", model["id"])[:64]
    lines = [
        "&CONTROL",
        "  calculation = 'scf'",
        f"  prefix = '{prefix}'",
        "  outdir = './tmp'",
        f"  pseudo_dir = '{cache_dir.resolve()}'",
        "  verbosity = 'low'",
        "/",
        "&SYSTEM",
        "  ibrav = 0",
        f"  nat = {len(model['atoms'])}",
        f"  ntyp = {len(model['species'])}",
        f"  ecutwfc = {ECUTWFC_RY:.6f}",
        f"  ecutrho = {ECUTRHO_RY:.6f}",
        f"  input_dft = '{model['qe_xc']}'",
        "  occupations = 'smearing'",
        f"  smearing = '{model['smearing']['qe']}'",
        f"  degauss = {model['smearing']['width_ha'] * HA_TO_RY:.6f}",
    ]
    if fft_grid is not None:
        lines.append(f"  nr1 = {fft_grid[0]}, nr2 = {fft_grid[1]}, nr3 = {fft_grid[2]}")
    if not model.get("use_symmetry", True):
        lines.append("  nosym = .true.")
    if model["spin"]:
        lines.append("  nspin = 2")
        for index, species in enumerate(model["species"], start=1):
            if abs(species["mag"]) > 1e-12:
                value = 0.5 if species["mag"] > 0 else -0.5
                lines.append(f"  starting_magnetization({index}) = {value:.1f}")
    lines += [
        "/",
        "&ELECTRONS",
        "  conv_thr = 1.0d-4",
        "  electron_maxstep = 2",
        "  mixing_beta = 0.7",
        "/",
        "ATOMIC_SPECIES",
    ]
    for species in model["species"]:
        lines.append(f"{species['label']} {species['mass']} {species['filename']}")
    lines.append("CELL_PARAMETERS angstrom")
    if model.get("lattice_angstrom") is not None:
        for row in model["lattice_angstrom"]:
            lines.append(" ".join(f"{value:.10f}" for value in row))
    else:
        lines += [
            f"{model['cell_angstrom']:.10f} 0.0 0.0",
            f"0.0 {model['cell_angstrom']:.10f} 0.0",
            f"0.0 0.0 {model['cell_angstrom']:.10f}",
        ]
    lines += [
        "ATOMIC_POSITIONS crystal",
    ]
    for atom in model["atoms"]:
        x, y, z = atom["frac"]
        lines.append(f"{atom['species']} {x:.10f} {y:.10f} {z:.10f}")
    lines += [
        "K_POINTS automatic",
        f"{model.get('kgrid', KG_RID)[0]} {model.get('kgrid', KG_RID)[1]} "
        f"{model.get('kgrid', KG_RID)[2]} 0 0 0",
    ]
    return "\n".join(lines) + "\n"


def generate_inputs(
    calculation: dict,
    datasets: dict[str, dict],
    cache_dir: Path,
    smearing: dict | None = None,
) -> tuple[dict, str]:
    model = build_model(calculation, datasets, cache_dir, smearing)
    return generate_sirius_input(model), generate_qe_input(model, cache_dir)


def write_inputs(
    workdir: Path,
    calculation: dict,
    datasets: dict[str, dict],
    cache_dir: Path,
    smearing: dict | None = None,
) -> dict[str, Path]:
    sirius_input, qe_input = generate_inputs(calculation, datasets, cache_dir, smearing)
    calc_dir = workdir / calculation["id"]
    if calc_dir.exists():
        shutil.rmtree(calc_dir)
    sirius_dir = calc_dir / "sirius"
    qe_dir = calc_dir / "qe"
    (qe_dir / "tmp").mkdir(parents=True)
    sirius_dir.mkdir(parents=True)
    sirius_path = sirius_dir / "sirius.json"
    qe_path = qe_dir / "qe.in"
    sirius_path.write_text(json.dumps(sirius_input, indent=2) + "\n", encoding="utf-8")
    qe_path.write_text(qe_input, encoding="utf-8")
    return {"sirius": sirius_dir, "qe": qe_dir, "sirius_input": sirius_path, "qe_input": qe_path}


def find_error_line(stdout: str, stderr: str) -> str:
    for text in (stderr, stdout):
        for line in text.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            lowered = stripped.lower()
            if any(keyword in lowered for keyword in ERROR_KEYWORDS):
                return stripped
    return ""


def first_error_line(stdout: str, stderr: str) -> str:
    def nonempty(text: str) -> list[str]:
        return [line.strip() for line in text.splitlines() if line.strip()]

    line = find_error_line(stdout, stderr)
    if line:
        return line
    stderr_lines = nonempty(stderr)
    if stderr_lines:
        return stderr_lines[0]
    stdout_lines = nonempty(stdout)
    if stdout_lines:
        return stdout_lines[-1]
    return ""


def run_program(command: list[str], cwd: Path, timeout: float, threads: int = 1) -> tuple[str, str, str]:
    stdout_path = cwd / "run.out"
    stderr_path = cwd / "run.err"
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(threads)
    env["OPENBLAS_NUM_THREADS"] = "1"
    try:
        with stdout_path.open("wb") as stdout_file, stderr_path.open("wb") as stderr_file:
            process = subprocess.Popen(
                command,
                cwd=cwd,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=stdout_file,
                stderr=stderr_file,
                start_new_session=True,
            )
            timed_out = False
            try:
                returncode = process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                timed_out = True
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    returncode = process.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    try:
                        returncode = process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        returncode = None
    except OSError as error:
        return "failed", "not-run", str(error)

    stdout_text = stdout_path.read_text(encoding="utf-8", errors="replace")
    stderr_text = stderr_path.read_text(encoding="utf-8", errors="replace")
    if timed_out:
        error_line = find_error_line(stdout_text, stderr_text)
        if error_line:
            return "failed", "timeout", error_line
        return "started", "timeout", ""
    if returncode == 0:
        return "started", "0", ""
    return "failed", str(returncode), first_error_line(stdout_text, stderr_text)


def command_for(program: str, executable: Path, ranks: int, mpirun: str) -> list[str]:
    if program == "sirius":
        base = [str(executable), "--input=sirius.json"]
    else:
        base = [str(executable), "-in", "qe.in"]
    if ranks > 1:
        return [mpirun, "--allow-run-as-root", "-np", str(ranks), *base]
    return base


def format_table(rows: list[dict]) -> str:
    lines = ["\t".join(TABLE_COLUMNS)]
    for row in rows:
        values = []
        for column in TABLE_COLUMNS:
            value = str(row.get(column, ""))
            value = value.replace("\t", " ").replace("\n", " ").replace("\r", " ").strip()
            values.append(value)
        lines.append("\t".join(values))
    return "\n".join(lines) + "\n"


def write_table(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(format_table(rows), encoding="utf-8")


def summarize(rows: list[dict]) -> dict:
    counts: dict[str, dict[str, int]] = {}
    for row in rows:
        program = row["program"]
        status = row["status"]
        counts.setdefault(program, {"started": 0, "failed": 0})
        counts[program][status] = counts[program].get(status, 0) + 1
    return counts


def parse_only(values: list[str], calculations: list[dict]) -> list[dict]:
    if not values:
        return calculations
    selected: list[str] = []
    for value in values:
        parts = [part.strip() for part in value.split(",")]
        if any(not part for part in parts):
            raise SweepError(f"empty calculation id in --only {value!r}")
        selected.extend(parts)
    by_id = {calculation["id"]: calculation for calculation in calculations}
    missing = [calc_id for calc_id in selected if calc_id not in by_id]
    if missing:
        raise SweepError(f"unknown calculation id(s): {', '.join(missing)}")
    selected_set = set(selected)
    return [calculation for calculation in calculations if calculation["id"] in selected_set]


def run_sweep(args: argparse.Namespace) -> int:
    workdir = outside_repo(args.workdir, "work directory")
    if args.ranks < 1 or args.ranks > MAX_MPI_RANKS:
        raise SweepError(f"--ranks must be between 1 and {MAX_MPI_RANKS}")
    if args.timeout <= 0:
        raise SweepError("--timeout must be positive")
    smearing = resolve_smearing(args.smearing, args.smearing_width)
    sirius_exe = Path(args.sirius).resolve()
    qe_exe = Path(args.qe).resolve()
    if not sirius_exe.is_file():
        raise SweepError(f"SIRIUS executable not found: {sirius_exe}")
    if not qe_exe.is_file():
        raise SweepError(f"QE executable not found: {qe_exe}")

    fetch_datasets = load_fetch_datasets()
    datasets, calculations = fetch_datasets.validate(args.manifest, args.calculations)
    calculations = parse_only(args.only, calculations)
    cache_dir = (args.cache if args.cache is not None else fetch_datasets.default_cache_dir()).resolve()
    if cache_dir.is_relative_to(REPO_ROOT):
        raise SweepError(f"dataset cache {cache_dir} is inside the repository {REPO_ROOT}")

    workdir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    for calculation in calculations:
        calc_id = calculation["id"]
        try:
            paths = write_inputs(workdir, calculation, datasets, cache_dir, smearing)
        except Exception as error:
            for program in ("sirius", "qe"):
                rows.append(
                    {
                        "combination": calc_id,
                        "program": program,
                        "status": "failed",
                        "exit_status": "not-run",
                        "first_error_line": str(error),
                    }
                )
            print(f"{calc_id}: input generation failed: {error}", flush=True)
            continue

        threads = int(calculation.get("threads", 1))
        case_timeout = max(args.timeout, float(calculation.get("timeout_seconds", 0.0)))
        for program, executable, directory in (
            ("sirius", sirius_exe, paths["sirius"]),
            ("qe", qe_exe, paths["qe"]),
        ):
            command = command_for(program, executable, args.ranks, args.mpirun)
            status, exit_status, error_line = run_program(command, directory, case_timeout, threads)
            rows.append(
                {
                    "combination": calc_id,
                    "program": program,
                    "status": status,
                    "exit_status": exit_status,
                    "first_error_line": error_line,
                }
            )
            print(
                f"{calc_id} {program}: {status} (exit {exit_status})"
                + (f" {error_line}" if error_line else ""),
                flush=True,
            )

    table_path = workdir / "sweep.tsv"
    write_table(table_path, rows)
    counts = summarize(rows)
    summary = {
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "workdir": str(workdir),
        "cache_dir": str(cache_dir),
        "sirius": str(sirius_exe),
        "qe": str(qe_exe),
        "timeout_seconds": args.timeout,
        "timeout_overrides": {
            calc["id"]: float(calc.get("timeout_seconds", 0.0))
            for calc in calculations
            if float(calc.get("timeout_seconds", 0.0)) > 0.0
        },
        "mpi_ranks": args.ranks,
        "threads_per_rank": 1,
        "threads_overrides": {
            calc["id"]: int(calc.get("threads", 1))
            for calc in calculations
            if int(calc.get("threads", 1)) != 1
        },
        "smearing": smearing,
        "counts": counts,
        "table": str(table_path),
    }
    summary_path = workdir / "sweep-summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("")
    for program in ("sirius", "qe"):
        program_counts = counts.get(program, {"started": 0, "failed": 0})
        print(
            f"{program}: started {program_counts.get('started', 0)}, "
            f"failed {program_counts.get('failed', 0)}"
        )
    total_started = sum(value.get("started", 0) for value in counts.values())
    total_failed = sum(value.get("failed", 0) for value in counts.values())
    print(f"total: started {total_started}, failed {total_failed}")
    for row in rows:
        if row["status"] == "failed":
            print(
                f"FAILED {row['combination']} {row['program']} "
                f"exit={row['exit_status']} {row['first_error_line']}"
            )
    print(f"sweep: table: {table_path}")
    print(f"sweep: summary: {summary_path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--workdir",
        type=Path,
        default=Path.home() / ".cache" / "tenro" / "reference-sweep",
        help="directory for generated inputs, logs and the table (default: %(default)s)",
    )
    parser.add_argument("--sirius", type=Path, required=True, help="path to sirius.scf")
    parser.add_argument("--qe", type=Path, required=True, help="path to pw.x")
    parser.add_argument("--cache", type=Path, help="dataset cache (default: fetch-datasets.py default)")
    parser.add_argument("--manifest", type=Path, default=REPO_ROOT / "datasets" / "manifest.toml")
    parser.add_argument(
        "--calculations", type=Path, default=REPO_ROOT / "datasets" / "calculations.toml"
    )
    parser.add_argument("--timeout", type=float, default=15.0, help="seconds per program run")
    parser.add_argument("--ranks", type=int, default=1, help=f"MPI ranks per run (1..{MAX_MPI_RANKS})")
    parser.add_argument("--mpirun", default="mpirun", help="mpirun executable when --ranks > 1")
    parser.add_argument(
        "--smearing",
        default=DEFAULT_SMEARING_MODEL,
        help=f"occupation smearing model for both programs (default: %(default)s; "
        f"choices: {', '.join(SMEARING_MODELS)})",
    )
    parser.add_argument(
        "--smearing-width",
        type=float,
        default=SIRIUS_SMEARING_HA,
        metavar="HA",
        help="smearing width in Hartree for both programs (default: %(default)s)",
    )
    parser.add_argument(
        "--only",
        action="append",
        default=[],
        metavar="ID[,ID...]",
        help="run only these calculation ids (may be repeated or comma-separated)",
    )
    args = parser.parse_args(argv)
    try:
        return run_sweep(args)
    except Exception as error:
        print(f"run-reference-sweep: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
