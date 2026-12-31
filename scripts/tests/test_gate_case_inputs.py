#!/usr/bin/env python3
"""Tests for the committed step-0.7 gate-case inputs, manifest and rerun table."""

from __future__ import annotations

import contextlib
import csv
import importlib.util
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = REPO_ROOT / "scripts"
MANIFEST = REPO_ROOT / "datasets" / "manifest.toml"
CALCULATIONS = REPO_ROOT / "datasets" / "calculations.toml"
REFERENCE = REPO_ROOT / "reference"
INPUTS = REFERENCE / "gate-cases" / "inputs"
ENERGY_MANIFEST = REFERENCE / "gate-case-manifest.tsv"
RERUN = REFERENCE / "gate-case-rerun.tsv"


def load_script(name: str, filename: str):
    path = SCRIPTS / filename
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


WRITER = load_script("write_gate_case_inputs", "write-gate-case-inputs.py")
FETCH = load_script("fetch_datasets_for_gate_tests", "fetch-datasets.py")
DATASETS, CALCULATIONS_DOC = FETCH.validate(MANIFEST, CALCULATIONS)
CALC_BY_ID = {entry["id"]: entry for entry in CALCULATIONS_DOC}
EXPECTED_INPUT_CASES = set(WRITER.GATE_CASES)
EXPECTED_MANIFEST_CASES = (
    EXPECTED_INPUT_CASES
    | {"stage2-gate-nc-lda", "stage2-gate-us-lda", "stage2-gate-paw-lda"}
) - {"gate-si-large-gamma", "t0.2-isolated-sr-paw"}


class CommittedInputsTest(unittest.TestCase):
    def test_committed_inputs_match_regenerated(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "inputs"
            with contextlib.redirect_stdout(io.StringIO()):
                result = WRITER.main(["--output-dir", str(output)])
            self.assertEqual(result, 0)
            committed = sorted(path.relative_to(INPUTS) for path in INPUTS.rglob("*") if path.is_file())
            regenerated = sorted(path.relative_to(output) for path in output.rglob("*") if path.is_file())
            self.assertEqual(committed, regenerated)
            self.assertEqual(len(committed), 2 * len(EXPECTED_INPUT_CASES))
            for relative in committed:
                self.assertEqual(
                    (INPUTS / relative).read_bytes(),
                    (output / relative).read_bytes(),
                    str(relative),
                )

    def test_check_accepts_committed_and_rejects_tampered_copy(self) -> None:
        stderr = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(stderr):
            self.assertEqual(WRITER.main(["--check"]), 0)
        self.assertEqual(stderr.getvalue(), "")

        with tempfile.TemporaryDirectory() as temporary:
            copy = Path(temporary) / "inputs"
            shutil.copytree(INPUTS, copy)
            (copy / "gate-si-diamond" / "qe.in").write_text("tampered\n", encoding="utf-8")
            stderr = io.StringIO()
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(stderr):
                self.assertEqual(WRITER.main(["--check", "--output-dir", str(copy)]), 1)
            self.assertIn("gate-si-diamond/qe.in: differs", stderr.getvalue())

            (copy / "gate-si-diamond" / "qe.in").unlink()
            stderr = io.StringIO()
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(stderr):
                self.assertEqual(WRITER.main(["--check", "--output-dir", str(copy)]), 1)
            self.assertIn("gate-si-diamond/qe.in: missing", stderr.getvalue())

    def test_committed_inputs_have_placeholders_and_expected_settings(self) -> None:
        for path in INPUTS.rglob("*"):
            if not path.is_file():
                continue
            text = path.read_text(encoding="utf-8")
            self.assertIn("<dataset-cache>", text, str(path))
            self.assertNotIn("/home/", text, str(path))
            self.assertNotIn("/tmp/", text, str(path))

        sirius = json.loads((INPUTS / "gate-si-diamond" / "sirius.json").read_text(encoding="utf-8"))
        self.assertEqual(sirius["parameters"]["ngridk"], [8, 8, 8])
        self.assertEqual(sirius["parameters"]["smearing"], "gaussian")
        self.assertEqual(sirius["unit_cell"]["atom_types"], ["Si"])
        self.assertEqual(
            sirius["unit_cell"]["atom_files"]["Si"],
            "<dataset-cache>/Si.pbe-n-kjpaw_psl.1.0.0.UPF",
        )

        qe = (INPUTS / "t4.3-srvo3" / "qe.in").read_text(encoding="utf-8")
        self.assertIn("  smearing = 'fermi-dirac'", qe)
        self.assertIn("  nat = 5", qe)
        self.assertIn("  ntyp = 3", qe)
        self.assertIn("3.8400000000 0.0 0.0", qe)
        self.assertIn("Sr 87.62 Sr.pbe-spn-kjpaw_psl.1.0.0.UPF", qe)

        large_qe = (INPUTS / "gate-si-large-gamma" / "qe.in").read_text(encoding="utf-8")
        self.assertIn("  nat = 216", large_qe)
        self.assertIn("  nosym = .true.", large_qe)
        self.assertIn("1 1 1 0 0 0", large_qe)
        large_sirius = json.loads(
            (INPUTS / "gate-si-large-gamma" / "sirius.json").read_text(encoding="utf-8")
        )
        self.assertFalse(large_sirius["parameters"]["use_symmetry"])
        self.assertEqual(sum(len(v) for v in large_sirius["unit_cell"]["atoms"].values()), 216)

    def test_no_dataset_files_are_committed(self) -> None:
        for path in REFERENCE.rglob("*"):
            if path.is_file():
                self.assertNotIn(path.suffix.lower(), (".upf", ".f90", ".f", ".c", ".cpp"))


class EnergyManifestTest(unittest.TestCase):
    def setUp(self) -> None:
        with ENERGY_MANIFEST.open(encoding="utf-8") as handle:
            self.reader = csv.DictReader(handle, delimiter="\t")
            self.columns = self.reader.fieldnames
            self.rows = list(self.reader)

    def test_columns_and_required_fields(self) -> None:
        self.assertEqual(
            self.columns,
            [
                "case",
                "quantity",
                "program",
                "version",
                "value",
                "unit",
                "input",
                "datasets",
                "command",
                "machine",
                "source",
            ],
        )
        for row in self.rows:
            for column in self.columns:
                self.assertNotEqual(row[column], "", (column, row))
            float(row["value"])
            self.assertEqual(row["program"] in ("SIRIUS", "QE", "SIRIUS-QE"), True)
            if row["program"] == "SIRIUS":
                self.assertEqual(row["version"], "035af6f177f761aa2eb9fdb94b30921f9c0a6b2e")
            elif row["program"] == "QE":
                self.assertEqual(row["version"], "7.6")

    def test_cases_inputs_and_dataset_hashes(self) -> None:
        cases = {row["case"] for row in self.rows}
        self.assertEqual(cases, EXPECTED_MANIFEST_CASES)
        self.assertNotIn("gate-si-large-gamma", cases)
        self.assertNotIn("t0.2-isolated-sr-paw", cases)
        for row in self.rows:
            input_field = row["input"]
            if input_field.startswith("gate-cases/inputs/"):
                self.assertTrue((REFERENCE / input_field).is_file(), input_field)
                expected_datasets = ";".join(
                    f"{ref}={DATASETS[ref]['sha256']}"
                    for ref in CALC_BY_ID[row["case"]]["datasets"]
                )
                self.assertEqual(row["datasets"], expected_datasets)
            elif input_field.startswith("stage2-gate-"):
                self.assertTrue(input_field.endswith("/sirius/sirius.json"))
                self.assertIn("=", row["datasets"])
            else:
                self.assertIn("issue-2-comment-eV", input_field)
                if row["case"] == "t4.3-srvo3":
                    self.assertEqual(row["datasets"], "not recorded in issue #2 comment")
                else:
                    expected_datasets = ";".join(
                        f"{ref}={DATASETS[ref]['sha256']}"
                        for ref in CALC_BY_ID[row["case"]]["datasets"]
                    )
                    self.assertEqual(row["datasets"], expected_datasets)

    def test_recorded_energies(self) -> None:
        by_key = {(row["case"], row["quantity"], row["program"], row["unit"]): row for row in self.rows}
        checks = [
            ("gate-si-diamond", "total-energy-internal", "SIRIUS", "Ha", "-46.72506636"),
            ("gate-si-diamond", "total-energy-internal", "QE", "Ha", "-46.72620282"),
            ("gate-al-fcc", "free-energy", "SIRIUS", "Ha", "-19.75110169"),
            ("gate-al-slab", "paw-one-center", "QE", "Ha", "-69.45197314"),
            ("t0.2-cu-nc-pbe", "total-energy-internal", "SIRIUS", "Ha", "-173.88416091"),
            ("t0.2-v-nc-pbe", "minus-ts", "QE", "Ha", "-0.00531185"),
            ("t0.2-isolated-fe-paw", "free-energy", "SIRIUS", "Ha", "-161.36347506"),
            ("t0.2-isolated-fe-paw", "free-energy", "QE", "Ha", "-161.18810450"),
            ("t0.2-isolated-si-paw", "paw-one-center", "QE", "Ha", "-17.79420259"),
            ("t4.3-srvo3", "ev-energy-change-per-atom-plus3-minus-minus3", "SIRIUS", "mHa/atom", "-28.117"),
            ("t4.3-srvo3", "ev-sirius-minus-qe", "SIRIUS-QE", "meV/atom", "-0.18"),
            ("stage2-gate-nc-lda", "total", "SIRIUS", "Ha", "-7.30679126672069845e+00"),
            ("stage2-gate-us-lda", "total", "SIRIUS", "Ha", "-1.07473543657223765e+01"),
            ("stage2-gate-paw-lda", "total", "SIRIUS", "Ha", "-4.40078406703181884e+01"),
        ]
        for case, quantity, program, unit, expected in checks:
            key = (case, quantity, program, unit)
            self.assertIn(key, by_key)
            self.assertEqual(by_key[key]["value"], expected)

        ev_rows = [row for row in self.rows if row["quantity"].startswith("ev-")]
        self.assertEqual(len(ev_rows), 18)
        step07_rows = [
            row for row in self.rows if row["source"].startswith("issue #2 step-0.7")
        ]
        self.assertEqual(len(step07_rows), 13 * 2 * 8)
        stage2_rows = [row for row in self.rows if row["case"].startswith("stage2-gate-")]
        self.assertEqual(len(stage2_rows), 3 * 19)


class RerunTableTest(unittest.TestCase):
    def test_rerun_table(self) -> None:
        with RERUN.open(encoding="utf-8") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            self.assertEqual(
                reader.fieldnames,
                [
                    "case",
                    "smearing",
                    "width_ha",
                    "program",
                    "version",
                    "status",
                    "exit_status",
                    "first_error_line",
                    "input",
                    "datasets",
                    "command",
                    "machine",
                    "source",
                ],
            )
            rows = list(reader)
        self.assertEqual(len(rows), 30)
        cases = {row["case"] for row in rows}
        self.assertEqual(len(cases), 15)
        self.assertIn("t0.2-isolated-sr-paw", cases)
        self.assertIn("gate-si-large-gamma", cases)
        self.assertNotIn("t4.3-srvo3", cases)
        for row in rows:
            self.assertEqual(row["status"], "started")
            self.assertEqual(row["exit_status"], "0")
            self.assertEqual(row["first_error_line"], "")
            self.assertTrue((REFERENCE / row["input"]).is_file())
            expected_smearing = (
                "fermi-dirac"
                if row["case"] in ("gate-al-fcc", "gate-al-slab")
                else "gaussian"
            )
            self.assertEqual(row["smearing"], expected_smearing)
            expected_datasets = ";".join(
                f"{ref}={DATASETS[ref]['sha256']}"
                for ref in CALC_BY_ID[row["case"]]["datasets"]
            )
            self.assertEqual(row["datasets"], expected_datasets)
        for case in cases:
            programs = {row["program"] for row in rows if row["case"] == case}
            self.assertEqual(programs, {"SIRIUS", "QE"})


if __name__ == "__main__":
    unittest.main()
