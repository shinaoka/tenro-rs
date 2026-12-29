#!/usr/bin/env python3
"""Fixture-based tests for scripts/run-sirius-reference.py and build-sirius-driver.py."""

from __future__ import annotations

import contextlib
import csv
import hashlib
import importlib.util
import io
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = REPO_ROOT / "scripts"
MANIFEST = REPO_ROOT / "datasets" / "manifest.toml"
CALCULATIONS = REPO_ROOT / "datasets" / "calculations.toml"


def load_script(name: str, filename: str):
    path = SCRIPTS / filename
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


REFERENCE_RUNNER = load_script("run_sirius_reference", "run-sirius-reference.py")
DRIVER_BUILD = load_script("build_sirius_driver", "build-sirius-driver.py")


class ReferenceRunTest(unittest.TestCase):
    def setUp(self) -> None:
        self._temp = tempfile.TemporaryDirectory()
        self.root = Path(self._temp.name)
        self.cache = self.root / "cache"
        self.cache.mkdir()
        self.workdir = self.root / "work"
        fixture_hash = hashlib.sha256(b"fixture\n").hexdigest()
        manifest_text = MANIFEST.read_text(encoding="utf-8")
        old_hash = "6af85a098ae3dbc4b76c3995bda941d2b67950df43d4a4c3dc7db41bae27e35c"
        self.manifest = self.root / "manifest.toml"
        self.manifest.write_text(manifest_text.replace(old_hash, fixture_hash), encoding="utf-8")
        fetch_datasets = REFERENCE_RUNNER.load_sweep().load_fetch_datasets()
        self.datasets, _ = fetch_datasets.validate(self.manifest, CALCULATIONS)
        for entry in self.datasets.values():
            (self.cache / entry["filename"]).write_text("fixture\n", encoding="utf-8")
        self.driver = self.root / "fake_driver"
        self.driver.write_text(
            f"""#!{sys.executable}
import pathlib
import sys

args = {{}}
for arg in sys.argv[1:]:
    key, _, value = arg.partition("=")
    args[key] = value
out = pathlib.Path(args["--output"])
datasets = [arg for arg in sys.argv[1:] if arg.startswith("--dataset=")]
kinds = [
    "projectors",
    "augmentation-q",
    "d-operator",
    "onsite",
    "energy-terms",
    "vloc",
    "potential",
    "scf-step",
]
lines = ["tenro-reference 1"]
for kind in kinds:
    lines += [
        "record " + kind,
        "meta program SIRIUS",
        "meta version 035af6f",
        "meta command " + args.get("--command", ""),
        "meta machine test-machine",
        "meta input " + args["--input"],
        "meta calculation " + args["--calculation"],
    ]
    for item in datasets:
        name, _, value = item[len("--dataset="):].partition("=")
        lines.append("meta dataset." + name + " " + value)
    if kind == "scf-step":
        lines += [
            "int num_atoms 1",
            "float total -1.0",
            "array density_input c128 1 1",
            "1.0 0.0",
        ]
    else:
        lines.append("float value 0.0")
    lines.append("end")
out.write_text("\\n".join(lines) + "\\n", encoding="utf-8")
""",
            encoding="utf-8",
        )
        self.driver.chmod(0o755)

    def tearDown(self) -> None:
        self._temp.cleanup()

    def test_run_writes_output_and_per_quantity_manifest(self) -> None:
        with contextlib.redirect_stdout(io.StringIO()):
            result = REFERENCE_RUNNER.main(
                [
                    "--workdir",
                    str(self.workdir),
                    "--driver",
                    str(self.driver),
                    "--cache",
                    str(self.cache),
                    "--manifest",
                    str(self.manifest),
                    "--only",
                    "stage2-gate-nc-lda",
                    "--machine",
                    "test-machine",
                    "--timeout",
                    "30",
                ]
            )
        self.assertEqual(result, 0)
        output = self.workdir / "stage2-gate-nc-lda" / "stage2-gate-nc-lda.ref"
        self.assertTrue(output.is_file())
        with (self.workdir / "manifest.tsv").open(encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle, delimiter="\t"))
        self.assertEqual(
            list(rows[0].keys()),
            [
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
            ],
        )
        self.assertEqual(
            {row["record"] for row in rows}, set(REFERENCE_RUNNER.EXPECTED_RECORDS)
        )
        by_quantity = {row["quantity"]: row for row in rows}
        self.assertIn("num_atoms", by_quantity)
        self.assertIn("density_input", by_quantity)
        row = by_quantity["density_input"]
        self.assertEqual(row["calculation"], "stage2-gate-nc-lda")
        self.assertEqual(row["record"], "scf-step")
        self.assertEqual(row["program"], "SIRIUS")
        self.assertEqual(row["version"], "035af6f")
        self.assertEqual(row["machine"], "test-machine")
        expected_hash = self.datasets["si-nc-lda"]["sha256"]
        self.assertEqual(row["datasets"], f"si-nc-lda={expected_hash}")
        self.assertIn("--calculation=stage2-gate-nc-lda", row["command"])
        self.assertEqual(row["file"], str(output))
        summary = (self.workdir / "run-summary.json").read_text(encoding="utf-8")
        self.assertIn('"driver_sha256"', summary)
        import json
        sirius_input = json.loads(
            (self.workdir / "stage2-gate-nc-lda" / "sirius" / "sirius.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(sirius_input["unit_cell"]["atom_types"], ["Si"])
        self.assertEqual(
            sirius_input["unit_cell"]["lattice_vectors"],
            [[0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]],
        )
        self.assertEqual(
            sirius_input["unit_cell"]["atoms"]["Si"],
            [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]],
        )
        self.assertAlmostEqual(
            sirius_input["unit_cell"]["lattice_vectors_scale"],
            5.43 / REFERENCE_RUNNER.load_sweep().BOHR_TO_ANGSTROM,
        )

    def test_calculation_id_traversal_is_rejected(self) -> None:
        for bad in ("../escape", "a/b", ".", "..", ""):
            with self.assertRaisesRegex(REFERENCE_RUNNER.ReferenceRunError, "invalid calculation id"):
                REFERENCE_RUNNER.safe_calc_dir(self.workdir, bad)

    def test_dataset_hash_mismatch_is_rejected(self) -> None:
        (self.cache / "Si.pw-mt_fhi.UPF").write_text("wrong\n", encoding="utf-8")
        stderr = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(stderr):
            result = REFERENCE_RUNNER.main(
                [
                    "--workdir",
                    str(self.workdir),
                    "--driver",
                    str(self.driver),
                    "--cache",
                    str(self.cache),
                    "--manifest",
                    str(self.manifest),
                    "--only",
                    "stage2-gate-nc-lda",
                ]
            )
        self.assertEqual(result, 1)
        self.assertIn("has sha256", stderr.getvalue())

    def test_workdir_inside_repository_is_rejected(self) -> None:
        stderr = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(stderr):
            result = REFERENCE_RUNNER.main(
                [
                    "--workdir",
                    str(REPO_ROOT / "build" / "reference"),
                    "--driver",
                    str(self.driver),
                    "--cache",
                    str(self.cache),
                    "--manifest",
                    str(self.manifest),
                    "--only",
                    "stage2-gate-nc-lda",
                ]
            )
        self.assertEqual(result, 1)
        self.assertIn("inside the repository", stderr.getvalue())

    def test_partial_driver_output_is_rejected_before_publishing(self) -> None:
        partial = self.root / "partial_driver"
        partial.write_text(
            f"""#!{sys.executable}
import pathlib
import sys

args = {{}}
for arg in sys.argv[1:]:
    key, _, value = arg.partition("=")
    args[key] = value
out = pathlib.Path(args["--output"])
lines = [
    "tenro-reference 1",
    "record scf-step",
    "meta program SIRIUS",
    "meta version 035af6f",
    "int num_atoms 1",
    "end",
]
out.write_text("\\n".join(lines) + "\\n", encoding="utf-8")
""",
            encoding="utf-8",
        )
        partial.chmod(0o755)
        stderr = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(stderr):
            result = REFERENCE_RUNNER.main(
                [
                    "--workdir",
                    str(self.workdir),
                    "--driver",
                    str(partial),
                    "--cache",
                    str(self.cache),
                    "--manifest",
                    str(self.manifest),
                    "--only",
                    "stage2-gate-nc-lda",
                ]
            )
        self.assertEqual(result, 1)
        self.assertIn("incomplete driver output", stderr.getvalue())
        self.assertIn("missing", stderr.getvalue())
        self.assertFalse((self.workdir / "manifest.tsv").exists())
        self.assertFalse((self.workdir / "run-summary.json").exists())

    def test_failed_driver_is_reported(self) -> None:
        failing = self.root / "failing_driver"
        failing.write_text(f"#!{sys.executable}\nimport sys\nprint('boom', file=sys.stderr)\nsys.exit(3)\n", encoding="utf-8")
        failing.chmod(0o755)
        stderr = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(stderr):
            result = REFERENCE_RUNNER.main(
                [
                    "--workdir",
                    str(self.workdir),
                    "--driver",
                    str(failing),
                    "--cache",
                    str(self.cache),
                    "--manifest",
                    str(self.manifest),
                    "--only",
                    "stage2-gate-nc-lda",
                ]
            )
        self.assertEqual(result, 1)
        self.assertIn("driver failed (3)", stderr.getvalue())


class DriverBuildTest(unittest.TestCase):
    def test_build_dir_inside_repository_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            prefix = Path(temp) / "sirius-install"
            config = prefix / "lib" / "cmake" / "sirius_cxx" / "sirius_cxxConfig.cmake"
            config.parent.mkdir(parents=True)
            config.write_text("# fixture\n", encoding="utf-8")
            stderr = io.StringIO()
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(stderr):
                result = DRIVER_BUILD.main(
                    [
                        "--sirius-prefix",
                        str(prefix),
                        "--build-dir",
                        str(REPO_ROOT / "build" / "driver"),
                    ]
                )
            self.assertEqual(result, 1)
            self.assertIn("inside the repository", stderr.getvalue())

    def test_missing_sirius_install_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            stderr = io.StringIO()
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(stderr):
                result = DRIVER_BUILD.main(["--sirius-prefix", str(Path(temp) / "missing")])
            self.assertEqual(result, 1)
            self.assertIn("SIRIUS C++ install not found", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
