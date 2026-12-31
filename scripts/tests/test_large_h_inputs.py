#!/usr/bin/env python3
"""Tests for scripts/write-large-h-case-inputs.py (no SIRIUS run)."""

from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = REPO_ROOT / "scripts"


def load_script():
    path = SCRIPTS / "write-large-h-case-inputs.py"
    spec = importlib.util.spec_from_file_location("write_large_h_case_inputs", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SCRIPT = load_script()


class LargeHInputTest(unittest.TestCase):
    def setUp(self) -> None:
        self._temp = tempfile.TemporaryDirectory()
        self.root = Path(self._temp.name)
        self.cache = self.root / "cache"
        self.cache.mkdir()
        self.workdir = self.root / "work"
        (self.cache / "Si.pbe-n-kjpaw_psl.1.0.0.UPF").write_text("fixture\n", encoding="utf-8")

    def tearDown(self) -> None:
        self._temp.cleanup()

    def run_script(self, *extra: str):
        import contextlib
        import io

        stdout = io.StringIO()
        stderr = io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            status = SCRIPT.main(
                [
                    "--workdir",
                    str(self.workdir),
                    "--cache",
                    str(self.cache),
                    *extra,
                ]
            )
        return status, stdout.getvalue(), stderr.getvalue()

    def test_writes_128_atom_supercell_sirius_input(self) -> None:
        status, stdout, stderr = self.run_script()
        self.assertEqual(status, 0, stderr)
        output = self.workdir / "sirius" / "sirius.json"
        self.assertTrue(output.is_file())
        self.assertIn(str(output), stdout)
        data = json.loads(output.read_text(encoding="utf-8"))
        unit_cell = data["unit_cell"]
        self.assertEqual(unit_cell["atom_types"], ["Si"])
        self.assertEqual(
            unit_cell["lattice_vectors"],
            [[0.0, 2.0, 2.0], [2.0, 0.0, 2.0], [2.0, 2.0, 0.0]],
        )
        self.assertAlmostEqual(
            unit_cell["lattice_vectors_scale"],
            SCRIPT.A_ANGSTROM / 0.529177210903,
        )
        atoms = unit_cell["atoms"]["Si"]
        self.assertEqual(len(atoms), 128)
        self.assertTrue(all(len(atom) == 3 for atom in atoms))
        coords = {tuple(round(value, 12) for value in atom) for atom in atoms}
        self.assertEqual(len(coords), 128)
        self.assertIn((0.0, 0.0, 0.0), coords)
        self.assertIn((0.0625, 0.0625, 0.0625), coords)
        self.assertTrue(all(0.0 <= value < 1.0 for atom in atoms for value in atom))
        self.assertEqual(
            Path(unit_cell["atom_files"]["Si"]),
            (self.cache / "Si.pbe-n-kjpaw_psl.1.0.0.UPF").resolve(),
        )
        params = data["parameters"]
        self.assertEqual(params["electronic_structure_method"], "pseudopotential")
        self.assertEqual(params["xc_functionals"], ["XC_GGA_X_PBE", "XC_GGA_C_PBE"])
        self.assertAlmostEqual(params["gk_cutoff"], 50.0**0.5)
        self.assertAlmostEqual(params["pw_cutoff"], 2.0 * 50.0**0.5)
        self.assertEqual(params["num_bands"], 640)
        self.assertEqual(params["ngridk"], [1, 1, 1])
        self.assertEqual(params["smearing"], "gaussian")
        self.assertEqual(params["smearing_width"], 0.005)
        self.assertFalse(params["use_symmetry"])
        self.assertFalse(params["use_ibz"])

    def test_missing_dataset_fails(self) -> None:
        (self.cache / "Si.pbe-n-kjpaw_psl.1.0.0.UPF").unlink()
        status, _, stderr = self.run_script()
        self.assertNotEqual(status, 0)
        self.assertIn("missing dataset file", stderr)

    def test_workdir_inside_repository_is_rejected(self) -> None:
        status, _, stderr = self.run_script("--workdir", str(REPO_ROOT / "target" / "x"))
        self.assertNotEqual(status, 0)
        self.assertIn("inside the repository", stderr)


if __name__ == "__main__":
    unittest.main()
