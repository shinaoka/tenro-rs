#!/usr/bin/env python3
"""Tests for scripts/check-deps.py using temporary copies of the workspace."""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "check-deps.py"


def upsert_dependency(text: str, dependency: str, value: str) -> str:
    """Insert or replace a dependency in [dependencies], creating the table if absent."""
    lines = text.splitlines(keepends=True)
    start = next(
        (index for index, line in enumerate(lines) if line.strip() == "[dependencies]"),
        None,
    )
    if start is None:
        if text and not text.endswith("\n"):
            text += "\n"
        return text + f"\n[dependencies]\n{dependency} = {value}\n"
    end = len(lines)
    for index in range(start + 1, len(lines)):
        if lines[index].lstrip().startswith("["):
            end = index
            break
    for index in range(start + 1, end):
        if re.match(rf"^{re.escape(dependency)}\s*=", lines[index].strip()):
            lines[index] = f"{dependency} = {value}\n"
            return "".join(lines)
    if end > 0 and not lines[end - 1].endswith("\n"):
        lines[end - 1] += "\n"
    lines.insert(end, f"{dependency} = {value}\n")
    return "".join(lines)


WORKSPACE_MANIFEST = """[workspace]
members = [
    "crates/tenro-atomdata",
    "crates/tenro-crystal",
    "crates/tenro-scf-tools",
    "crates/tenro-wannier",
    "crates/tenro-onsite",
    "crates/tenro-planewave",
    "crates/tenro",
]
resolver = "3"

[workspace.dependencies]
moyo = "0.23.0"
tenferro-mpi = "0.19.0"
"""

ARCHITECTURE = """# Architecture fixture

## Crates

| Crate | Contents | Depends on | MPI / GPU |
|---|---|---|---|
| `tenro-atomdata` | fixture | — | no / no |
| `tenro-crystal` | fixture | — | no / no |
| `tenro-scf-tools` | fixture | — | no / no |
| `tenro-wannier` | fixture | `crystal` | no / no |
| `tenro-onsite` | fixture | `atomdata` | no / optional |
| `tenro-planewave` | fixture | `atomdata`, `crystal` | yes / yes |
| `tenro` | fixture | all | yes / yes |

External: tenferro, pencil-rs, dlinalg-rs, rsmpi-rt, moyo, xcx, threadteam.
"""


class CheckDepsTest(unittest.TestCase):
    def setUp(self) -> None:
        self._temp = tempfile.TemporaryDirectory()
        self.root = Path(self._temp.name) / "workspace"
        self.write_synthetic_workspace()

    def tearDown(self) -> None:
        self._temp.cleanup()

    def write_synthetic_workspace(self) -> None:
        self.root.mkdir()
        (self.root / "Cargo.toml").write_text(WORKSPACE_MANIFEST, encoding="utf-8")
        docs = self.root / "docs"
        docs.mkdir()
        (docs / "architecture.md").write_text(ARCHITECTURE, encoding="utf-8")
        crates = [
            ("tenro-atomdata", []),
            ("tenro-crystal", []),
            ("tenro-scf-tools", []),
            ("tenro-wannier", [("tenro-crystal", "../tenro-crystal")]),
            ("tenro-onsite", [("tenro-atomdata", "../tenro-atomdata")]),
            (
                "tenro-planewave",
                [
                    ("tenro-atomdata", "../tenro-atomdata"),
                    ("tenro-crystal", "../tenro-crystal"),
                ],
            ),
            (
                "tenro",
                [
                    ("tenro-atomdata", "../tenro-atomdata"),
                    ("tenro-crystal", "../tenro-crystal"),
                    ("tenro-scf-tools", "../tenro-scf-tools"),
                    ("tenro-wannier", "../tenro-wannier"),
                    ("tenro-onsite", "../tenro-onsite"),
                    ("tenro-planewave", "../tenro-planewave"),
                ],
            ),
        ]
        for name, dependencies in crates:
            crate = self.root / "crates" / name
            (crate / "src").mkdir(parents=True)
            lines = [
                "[package]",
                f'name = "{name}"',
                'version = "0.1.0"',
                'edition = "2024"',
                'license = "MIT"',
                "",
                "[dependencies]",
            ]
            for dependency, path in dependencies:
                lines.append(f'{dependency} = {{ path = "{path}" }}')
            (crate / "Cargo.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
            (crate / "src" / "lib.rs").write_text("//! Fixture crate.\n", encoding="utf-8")

    def run_check(self) -> subprocess.CompletedProcess[str]:
        env = dict(os.environ)
        env["CARGO_TARGET_DIR"] = str(Path(self._temp.name) / "target")
        return subprocess.run(
            [sys.executable, str(SCRIPT), "--root", str(self.root)],
            capture_output=True,
            text=True,
            env=env,
        )

    def set_crate_dependency(self, crate: str, dependency: str, value: str) -> None:
        manifest = self.root / "crates" / crate / "Cargo.toml"
        text = manifest.read_text(encoding="utf-8")
        manifest.write_text(upsert_dependency(text, dependency, value), encoding="utf-8")

    def append_crate_dependency(self, crate: str, dependency: str, path: str) -> None:
        self.set_crate_dependency(crate, dependency, f'{{ path = "{path}" }}')

    def add_path_crate(self, name: str) -> None:
        crate = Path(self._temp.name) / name
        (crate / "src").mkdir(parents=True)
        (crate / "Cargo.toml").write_text(
            f"""[workspace]

[package]
name = "{name}"
version = "0.1.0"
edition = "2024"
license = "MIT"
""",
            encoding="utf-8",
        )
        (crate / "src" / "lib.rs").write_text("//! Fixture crate.\n", encoding="utf-8")

    def test_workspace_passes(self) -> None:
        result = self.run_check()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIsNotNone(
            re.fullmatch(
                r"check-deps: ok: 7 crates, \d+ external dependencies, 0 forbidden dependencies\n",
                result.stdout,
            ),
            result.stdout,
        )
        self.assertEqual(result.stderr, "")

    def test_forbidden_dependency_fails(self) -> None:
        self.add_path_crate("t4a-faer")
        self.append_crate_dependency("tenro-crystal", "t4a-faer", "../../../t4a-faer")
        result = self.run_check()
        self.assertEqual(result.returncode, 1)
        self.assertEqual(result.stderr, "check-deps: tenro-crystal: forbidden dependency t4a-faer\n")

    def test_missing_license_fails(self) -> None:
        manifest = self.root / "crates" / "tenro-atomdata" / "Cargo.toml"
        text = manifest.read_text(encoding="utf-8")
        stripped = re.sub(
            r"(?m)^[ \t]*license(?:-file)?(?:\.[A-Za-z0-9_-]+)?\s*=.*\n?",
            "",
            text,
        )
        self.assertNotEqual(stripped, text)
        manifest.write_text(stripped, encoding="utf-8")
        result = self.run_check()
        self.assertEqual(result.returncode, 1)
        self.assertEqual(
            result.stderr,
            "check-deps: tenro-atomdata: missing license (set license or license-file)\n",
        )

    def test_disallowed_inter_crate_dependency_fails(self) -> None:
        self.append_crate_dependency("tenro-crystal", "tenro-atomdata", "../tenro-atomdata")
        result = self.run_check()
        self.assertEqual(result.returncode, 1)
        self.assertEqual(
            result.stderr,
            "check-deps: tenro-crystal: dependency tenro-atomdata is not allowed by docs/architecture.md\n",
        )

    def test_workspace_named_dependency_must_be_local_path(self) -> None:
        self.add_path_crate("tenro-atomdata")
        manifest = self.root / "crates" / "tenro-planewave" / "Cargo.toml"
        text = manifest.read_text(encoding="utf-8")
        old = 'tenro-atomdata = { path = "../tenro-atomdata" }'
        self.assertIn(old, text)
        manifest.write_text(
            text.replace(old, 'tenro-atomdata = { path = "../../../tenro-atomdata" }'),
            encoding="utf-8",
        )
        result = self.run_check()
        self.assertEqual(result.returncode, 1)
        self.assertEqual(
            result.stderr,
            "check-deps: tenro-planewave: dependency tenro-atomdata must be a path dependency on the workspace crate\n",
        )

    def test_non_crates_io_dependency_fails(self) -> None:
        self.add_path_crate("moyo")
        self.set_crate_dependency("tenro-scf-tools", "moyo", '{ path = "../../../moyo" }')
        result = self.run_check()
        self.assertEqual(result.returncode, 1)
        self.assertEqual(
            result.stderr,
            "check-deps: tenro-scf-tools: dependency moyo must come from crates.io "
            "(recorded version 0.23.0), source is ''\n",
        )

    def test_external_dependency_version_mismatch_fails(self) -> None:
        self.set_crate_dependency("tenro-scf-tools", "moyo", '"0.22.0"')
        result = self.run_check()
        self.assertEqual(result.returncode, 1)
        self.assertEqual(
            result.stderr,
            "check-deps: tenro-scf-tools: dependency moyo requires ^0.22.0, recorded version is 0.23.0\n",
        )

    def test_mpi_dependency_in_non_mpi_crate_fails(self) -> None:
        self.set_crate_dependency("tenro-scf-tools", "tenferro-mpi", '"0.19.0"')
        result = self.run_check()
        self.assertEqual(result.returncode, 1)
        self.assertEqual(
            result.stderr,
            "check-deps: tenro-scf-tools: MPI dependency tenferro-mpi is not allowed by "
            "docs/architecture.md (MPI: no)\n",
        )

    def test_dependency_added_to_existing_table(self) -> None:
        self.set_crate_dependency("tenro-planewave", "tenro-wannier", '{ path = "../tenro-wannier" }')
        result = self.run_check()
        self.assertEqual(result.returncode, 1)
        self.assertEqual(
            result.stderr,
            "check-deps: tenro-planewave: dependency tenro-wannier is not allowed by "
            "docs/architecture.md\n",
        )

    def test_ported_code_notice_hook_fails_without_notice(self) -> None:
        source = self.root / "crates" / "tenro-atomdata" / "src" / "lib.rs"
        source.write_text(
            "// SPDX-License-Identifier: BSD-3-Clause\n//! Ported fixture.\n",
            encoding="utf-8",
        )
        result = self.run_check()
        self.assertEqual(result.returncode, 1)
        self.assertEqual(
            result.stderr,
            "check-deps: tenro-atomdata: ported code needs a NOTICE or THIRD-PARTY file\n"
            "check-deps: tenro-atomdata: ported code requires BSD-3-Clause in the crate license\n",
        )

    def test_mit_port_outside_src_needs_notice(self) -> None:
        ported = self.root / "crates" / "tenro-atomdata" / "tests" / "ported.rs"
        ported.parent.mkdir(parents=True, exist_ok=True)
        ported.write_text("// SPDX-License-Identifier: MIT\n//! Ported fixture.\n", encoding="utf-8")
        result = self.run_check()
        self.assertEqual(result.returncode, 1)
        self.assertEqual(
            result.stderr,
            "check-deps: tenro-atomdata: ported code needs a NOTICE or THIRD-PARTY file\n",
        )


if __name__ == "__main__":
    unittest.main()
