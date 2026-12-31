#!/usr/bin/env python3
"""Fixture-based tests for scripts/run-reference-sweep.py (no real program runs)."""

from __future__ import annotations

import contextlib
import csv
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = REPO_ROOT / "scripts"
MANIFEST = REPO_ROOT / "datasets" / "manifest.toml"
CALCULATIONS = REPO_ROOT / "datasets" / "calculations.toml"


def load_runner():
    path = SCRIPTS / "run-reference-sweep.py"
    spec = importlib.util.spec_from_file_location("run_reference_sweep", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


RUNNER = load_runner()


class InputGenerationTest(unittest.TestCase):
    def setUp(self) -> None:
        self._temp = tempfile.TemporaryDirectory()
        self.cache = Path(self._temp.name) / "cache"
        self.cache.mkdir()
        fetch_datasets = RUNNER.load_fetch_datasets()
        self.datasets, self.calculations = fetch_datasets.validate(MANIFEST, CALCULATIONS)
        for entry in self.datasets.values():
            (self.cache / entry["filename"]).write_text("fixture\n", encoding="utf-8")

    def tearDown(self) -> None:
        self._temp.cleanup()

    def test_repository_generates_inputs_for_all_69_calculations(self) -> None:
        self.assertEqual(len(self.calculations), 69)
        seen = set()
        for calculation in self.calculations:
            calc_id = calculation["id"]
            seen.add(calc_id)
            sirius, qe = RUNNER.generate_inputs(calculation, self.datasets, self.cache)

            self.assertEqual(sirius["parameters"]["xc_functionals"], RUNNER.SIRIUS_XC[calculation["functional"]])
            self.assertEqual(sirius["parameters"]["gk_cutoff"], RUNNER.GK_CUTOFF_BOHR)
            self.assertEqual(sirius["parameters"]["pw_cutoff"], RUNNER.PW_CUTOFF_BOHR)
            self.assertEqual(sirius["parameters"]["ngridk"], calculation.get("kgrid", [1, 1, 1]))
            elements = [self.datasets[ref]["element"] for ref in calculation["datasets"]]
            expected_types = (
                ["Fe1", "Fe2"]
                if calc_id == "t3.3-fe-paw-antiferromagnetic"
                else elements
            )
            self.assertEqual(sirius["unit_cell"]["atom_types"], expected_types)
            expected_paths = {
                str((self.cache / self.datasets[ref]["filename"]).resolve())
                for ref in calculation["datasets"]
            }
            self.assertEqual(set(sirius["unit_cell"]["atom_files"].values()), expected_paths)
            for ref in calculation["datasets"]:
                entry = self.datasets[ref]
                self.assertIn(entry["filename"], qe)
                self.assertIn(str(RUNNER.MASSES[entry["element"]]), qe)
                if calc_id != "t3.3-fe-paw-antiferromagnetic":
                    self.assertIn(
                        f"{entry['element']} {RUNNER.MASSES[entry['element']]} {entry['filename']}",
                        qe,
                    )

            self.assertIn("&CONTROL", qe)
            self.assertIn("&SYSTEM", qe)
            self.assertIn(f"  input_dft = '{RUNNER.QE_XC[calculation['functional']]}'", qe)
            self.assertEqual(sirius["parameters"]["smearing"], "gaussian")
            self.assertEqual(sirius["parameters"]["smearing_width"], RUNNER.SIRIUS_SMEARING_HA)
            self.assertIn("  smearing = 'gaussian'", qe)
            self.assertIn(f"  degauss = {RUNNER.QE_SMEARING_RY:.6f}", qe)
            self.assertIn(f"  ecutwfc = {RUNNER.ECUTWFC_RY:.6f}", qe)
            self.assertIn(f"  ecutrho = {RUNNER.ECUTRHO_RY:.6f}", qe)
            self.assertIn(f"  pseudo_dir = '{self.cache.resolve()}'", qe)
            total_atoms = sum(len(value) for value in sirius["unit_cell"]["atoms"].values())
            self.assertIn(f"  nat = {total_atoms}", qe)
            self.assertIn("K_POINTS automatic", qe)
            json.dumps(sirius)

        self.assertEqual(len(seen), 69)

    def test_compound_isolated_and_spin_inputs(self) -> None:
        by_id = {calculation["id"]: calculation for calculation in self.calculations}

        sirius, qe = RUNNER.generate_inputs(by_id["t4.3-srvo3"], self.datasets, self.cache)
        self.assertEqual(sirius["unit_cell"]["atom_types"], ["Sr", "V", "O"])
        self.assertEqual(sum(len(v) for v in sirius["unit_cell"]["atoms"].values()), 5)
        self.assertIn("  nat = 5", qe)
        self.assertIn("  ntyp = 3", qe)
        # Cubic SrVO3 is ~3.84 A, not the 7.26 bohr value mistakenly used as A.
        self.assertAlmostEqual(sirius["unit_cell"]["lattice_vectors_scale"], 3.84 / RUNNER.BOHR_TO_ANGSTROM)
        self.assertIn("3.8400000000 0.0 0.0", qe)

        sirius, qe = RUNNER.generate_inputs(by_id["t0.2-isolated-si-paw"], self.datasets, self.cache)
        self.assertEqual(sirius["unit_cell"]["lattice_vectors_scale"], 12.0 / RUNNER.BOHR_TO_ANGSTROM)
        self.assertEqual(sum(len(v) for v in sirius["unit_cell"]["atoms"].values()), 1)

        sirius, qe = RUNNER.generate_inputs(by_id["t3.3-fe-paw-magnetic"], self.datasets, self.cache)
        self.assertEqual(sirius["parameters"]["num_mag_dims"], 1)
        self.assertEqual(len(sirius["unit_cell"]["atoms"]["Fe"][0]), 6)
        self.assertIn("  nspin = 2", qe)
        self.assertIn("  starting_magnetization(1) = 0.5", qe)

        sirius, qe = RUNNER.generate_inputs(by_id["t3.3-fe-paw-antiferromagnetic"], self.datasets, self.cache)
        self.assertEqual(sirius["unit_cell"]["atom_types"], ["Fe1", "Fe2"])
        self.assertEqual(sirius["unit_cell"]["atoms"]["Fe1"][0][5], 1.0)
        self.assertEqual(sirius["unit_cell"]["atoms"]["Fe2"][0][5], -1.0)
        self.assertIn("  nspin = 2", qe)
        self.assertIn("  ntyp = 2", qe)
        self.assertIn("  starting_magnetization(1) = 0.5", qe)
        self.assertIn("  starting_magnetization(2) = -0.5", qe)
        self.assertIn("Fe1 55.845 Fe.pbe-spn-kjpaw_psl.1.0.0.UPF", qe)
        self.assertIn("Fe2 55.845 Fe.pbe-spn-kjpaw_psl.1.0.0.UPF", qe)

    def test_explicit_gate_geometry_inputs(self) -> None:
        by_id = {calculation["id"]: calculation for calculation in self.calculations}
        sirius, qe = RUNNER.generate_inputs(by_id["gate-tio2-rutile"], self.datasets, self.cache)
        self.assertEqual(sirius["unit_cell"]["atom_types"], ["Ti", "O"])
        self.assertEqual(sum(len(v) for v in sirius["unit_cell"]["atoms"].values()), 6)
        self.assertEqual(sirius["parameters"]["ngridk"], [3, 3, 5])
        self.assertAlmostEqual(sirius["unit_cell"]["lattice_vectors"][0][0], 4.5937 / RUNNER.BOHR_TO_ANGSTROM)
        self.assertIn("  nat = 6", qe)
        self.assertIn("3 3 5 0 0 0", qe)

        sirius, qe = RUNNER.generate_inputs(by_id["gate-al-slab"], self.datasets, self.cache)
        self.assertEqual(sum(len(v) for v in sirius["unit_cell"]["atoms"].values()), 4)
        self.assertAlmostEqual(sirius["unit_cell"]["lattice_vectors"][2][2], 16.0 / RUNNER.BOHR_TO_ANGSTROM)
        self.assertIn("8 8 1 0 0 0", qe)

        sirius, qe = RUNNER.generate_inputs(by_id["gate-si-large-gamma"], self.datasets, self.cache)
        self.assertEqual(sum(len(v) for v in sirius["unit_cell"]["atoms"].values()), 216)
        self.assertFalse(sirius["parameters"]["use_symmetry"])
        self.assertEqual(sirius["parameters"]["ngridk"], [1, 1, 1])
        self.assertIn("  nosym = .true.", qe)
        self.assertEqual(by_id["gate-si-large-gamma"]["threads"], 16)
        self.assertEqual(by_id["gate-si-large-gamma"]["timeout_seconds"], 900)

        smearing = RUNNER.resolve_smearing("fermi-dirac", 0.005)
        sirius, qe = RUNNER.generate_inputs(
            by_id["gate-al-fcc"], self.datasets, self.cache, smearing
        )
        self.assertEqual(sirius["parameters"]["smearing"], "fermi_dirac")
        self.assertIn("  smearing = 'fermi-dirac'", qe)

    def test_smearing_parameter_is_written_into_both_inputs(self) -> None:
        by_id = {calculation["id"]: calculation for calculation in self.calculations}
        smearing = RUNNER.resolve_smearing("fermi-dirac", 0.01)
        sirius, qe = RUNNER.generate_inputs(
            by_id["t4.3-srvo3"], self.datasets, self.cache, smearing
        )
        self.assertEqual(sirius["parameters"]["smearing"], "fermi_dirac")
        self.assertEqual(sirius["parameters"]["smearing_width"], 0.01)
        self.assertIn("  occupations = 'smearing'", qe)
        self.assertIn("  smearing = 'fermi-dirac'", qe)
        self.assertIn("  degauss = 0.020000", qe)

        cold = RUNNER.resolve_smearing("cold", 0.0025)
        sirius, qe = RUNNER.generate_inputs(
            by_id["t4.3-srvo3"], self.datasets, self.cache, cold
        )
        self.assertEqual(sirius["parameters"]["smearing"], "cold")
        self.assertEqual(sirius["parameters"]["smearing_width"], 0.0025)
        self.assertIn("  smearing = 'marzari-vanderbilt'", qe)
        self.assertIn("  degauss = 0.005000", qe)

    def test_explicit_fft_grid_is_optional(self) -> None:
        by_id = {calculation["id"]: calculation for calculation in self.calculations}
        model = RUNNER.build_model(by_id["t0.2-isolated-sr-paw"], self.datasets, self.cache)
        self.assertNotIn("nr1", RUNNER.generate_qe_input(model, self.cache))
        qe = RUNNER.generate_qe_input(model, self.cache, (75, 75, 75))
        self.assertIn("  nr1 = 75, nr2 = 75, nr3 = 75", qe)

    def test_invalid_smearing_is_rejected(self) -> None:
        with self.assertRaisesRegex(RUNNER.SweepError, "unsupported smearing model"):
            RUNNER.resolve_smearing("unknown", 0.005)
        for width in (0.0, -0.1, float("nan"), float("inf")):
            with self.assertRaisesRegex(RUNNER.SweepError, "smearing width"):
                RUNNER.resolve_smearing("gaussian", width)

    def test_missing_dataset_file_is_an_error(self) -> None:
        by_id = {calculation["id"]: calculation for calculation in self.calculations}
        (self.cache / self.datasets["si-nc-lda"]["filename"]).unlink()
        with self.assertRaisesRegex(RUNNER.SweepError, "missing dataset file"):
            RUNNER.generate_inputs(by_id["2a.8-si-nc-lda"], self.datasets, self.cache)


class TableTest(unittest.TestCase):
    def test_first_error_line_prefers_error_lines(self) -> None:
        self.assertEqual(
            RUNNER.first_error_line("banner\nok\n", "warning\nError in routine foo\n"),
            "Error in routine foo",
        )
        self.assertEqual(
            RUNNER.first_error_line("banner\nSIRIUS cannot read file\n", "note\n"),
            "SIRIUS cannot read file",
        )
        self.assertEqual(
            RUNNER.first_error_line("last line\n", "first stderr\n"),
            "first stderr",
        )
        self.assertEqual(RUNNER.first_error_line("", ""), "")

    def test_format_table_sanitizes_fields(self) -> None:
        rows = [
            {
                "combination": "calc-1",
                "program": "sirius",
                "status": "failed",
                "exit_status": "1",
                "first_error_line": "bad\tthing\nhappened",
            }
        ]
        text = RUNNER.format_table(rows)
        lines = text.splitlines()
        self.assertEqual(lines[0], "\t".join(RUNNER.TABLE_COLUMNS))
        self.assertEqual(lines[1], "calc-1\tsirius\tfailed\t1\tbad thing happened")


class RunnerWithFakeProgramsTest(unittest.TestCase):
    def setUp(self) -> None:
        self._temp = tempfile.TemporaryDirectory()
        self.root = Path(self._temp.name)
        self.cache = self.root / "cache"
        self.cache.mkdir()
        self.workdir = self.root / "work"
        fetch_datasets = RUNNER.load_fetch_datasets()
        datasets, _ = fetch_datasets.validate(MANIFEST, CALCULATIONS)
        for dataset_id in ("si-nc-lda", "al-paw-pbe", "fe-paw-pbe", "ti-paw-pbe"):
            (self.cache / datasets[dataset_id]["filename"]).write_text("fixture\n", encoding="utf-8")
        self.sirius = self.root / "fake_sirius"
        self.qe = self.root / "fake_qe"
        self._write_executable(
            self.sirius,
            """#!/usr/bin/env python3
import json
import pathlib
import sys
import time
inp = json.loads(pathlib.Path("sirius.json").read_text())
types = inp["unit_cell"]["atom_types"]
if "Al" in types:
    print("SIRIUS error: fake failure")
    sys.exit(3)
if "Fe" in types:
    time.sleep(5)
if "Ti" in types:
    print("SIRIUS error: fake hang", flush=True)
    time.sleep(5)
print("SIRIUS ok")
""",
        )
        self._write_executable(
            self.qe,
            """#!/usr/bin/env python3
import pathlib
import sys
text = pathlib.Path("qe.in").read_text()
if "Al " in text:
    print("Error in routine fake", file=sys.stderr)
    sys.exit(2)
print("QE ok")
""",
        )

    def tearDown(self) -> None:
        self._temp.cleanup()

    def _write_executable(self, path: Path, body: str) -> None:
        path.write_text(f"#!{sys.executable}\n" + body, encoding="utf-8")
        path.chmod(0o755)

    def _run(self, only: str, timeout: float = 1.0, extra: list[str] | None = None) -> int:
        with contextlib.redirect_stdout(io.StringIO()):
            return RUNNER.main(
                [
                    "--workdir",
                    str(self.workdir),
                    "--sirius",
                    str(self.sirius),
                    "--qe",
                    str(self.qe),
                    "--cache",
                    str(self.cache),
                    "--timeout",
                    str(timeout),
                    "--only",
                    only,
                    *(extra or []),
                ]
            )

    def test_sweep_table_records_started_failed_and_timeout(self) -> None:
        result = self._run(
            "2a.8-si-nc-lda,t0.2-al-paw-pbe,t0.2-fe-paw-pbe,t0.2-ti-paw-pbe"
        )
        self.assertEqual(result, 0)
        with (self.workdir / "sweep.tsv").open(encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle, delimiter="\t"))
        self.assertEqual(len(rows), 8)
        by_key = {(row["combination"], row["program"]): row for row in rows}

        self.assertEqual(by_key[("2a.8-si-nc-lda", "sirius")]["status"], "started")
        self.assertEqual(by_key[("2a.8-si-nc-lda", "sirius")]["exit_status"], "0")
        self.assertEqual(by_key[("2a.8-si-nc-lda", "qe")]["status"], "started")

        self.assertEqual(by_key[("t0.2-al-paw-pbe", "sirius")]["status"], "failed")
        self.assertEqual(by_key[("t0.2-al-paw-pbe", "sirius")]["exit_status"], "3")
        self.assertIn("fake failure", by_key[("t0.2-al-paw-pbe", "sirius")]["first_error_line"])
        self.assertEqual(by_key[("t0.2-al-paw-pbe", "qe")]["status"], "failed")
        self.assertEqual(by_key[("t0.2-al-paw-pbe", "qe")]["exit_status"], "2")
        self.assertIn("Error in routine fake", by_key[("t0.2-al-paw-pbe", "qe")]["first_error_line"])

        self.assertEqual(by_key[("t0.2-fe-paw-pbe", "sirius")]["status"], "started")
        self.assertEqual(by_key[("t0.2-fe-paw-pbe", "sirius")]["exit_status"], "timeout")
        self.assertEqual(by_key[("t0.2-fe-paw-pbe", "sirius")]["first_error_line"], "")
        self.assertEqual(by_key[("t0.2-fe-paw-pbe", "qe")]["status"], "started")

        self.assertEqual(by_key[("t0.2-ti-paw-pbe", "sirius")]["status"], "failed")
        self.assertEqual(by_key[("t0.2-ti-paw-pbe", "sirius")]["exit_status"], "timeout")
        self.assertIn("fake hang", by_key[("t0.2-ti-paw-pbe", "sirius")]["first_error_line"])
        self.assertEqual(by_key[("t0.2-ti-paw-pbe", "qe")]["status"], "started")

        summary = json.loads((self.workdir / "sweep-summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["counts"]["sirius"], {"started": 2, "failed": 2})
        self.assertEqual(summary["counts"]["qe"], {"started": 3, "failed": 1})
        self.assertEqual(summary["mpi_ranks"], 1)

    def test_sweep_records_smearing_in_summary_and_inputs(self) -> None:
        result = self._run(
            "2a.8-si-nc-lda",
            extra=["--smearing", "fermi-dirac", "--smearing-width", "0.01"],
        )
        self.assertEqual(result, 0)
        summary = json.loads((self.workdir / "sweep-summary.json").read_text(encoding="utf-8"))
        self.assertEqual(
            summary["smearing"],
            {
                "model": "fermi-dirac",
                "width_ha": 0.01,
                "sirius": "fermi_dirac",
                "qe": "fermi-dirac",
            },
        )
        sirius_input = json.loads(
            (self.workdir / "2a.8-si-nc-lda" / "sirius" / "sirius.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(sirius_input["parameters"]["smearing"], "fermi_dirac")
        self.assertEqual(sirius_input["parameters"]["smearing_width"], 0.01)
        qe_input = (self.workdir / "2a.8-si-nc-lda" / "qe" / "qe.in").read_text(
            encoding="utf-8"
        )
        self.assertIn("  smearing = 'fermi-dirac'", qe_input)
        self.assertIn("  degauss = 0.020000", qe_input)

    def test_missing_dataset_is_recorded_not_hidden(self) -> None:
        (self.cache / "Si.pw-mt_fhi.UPF").unlink()
        result = self._run("2a.8-si-nc-lda")
        self.assertEqual(result, 0)
        with (self.workdir / "sweep.tsv").open(encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle, delimiter="\t"))
        self.assertEqual(len(rows), 2)
        for row in rows:
            self.assertEqual(row["status"], "failed")
            self.assertEqual(row["exit_status"], "not-run")
            self.assertIn("missing dataset file", row["first_error_line"])

    def test_workdir_inside_repository_is_rejected(self) -> None:
        with self.assertRaisesRegex(RUNNER.SweepError, "inside the repository"):
            RUNNER.outside_repo(REPO_ROOT / "build" / "sweep", "work directory")

    def test_ranks_above_limit_are_rejected(self) -> None:
        args = type(
            "Args",
            (),
            {
                "workdir": self.workdir,
                "sirius": self.sirius,
                "qe": self.qe,
                "cache": self.cache,
                "manifest": MANIFEST,
                "calculations": CALCULATIONS,
                "timeout": 1.0,
                "ranks": 7,
                "mpirun": "mpirun",
                "only": [],
            },
        )()
        with self.assertRaisesRegex(RUNNER.SweepError, "between 1 and 6"):
            RUNNER.run_sweep(args)


if __name__ == "__main__":
    unittest.main()
