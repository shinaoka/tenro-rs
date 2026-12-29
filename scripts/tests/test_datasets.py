#!/usr/bin/env python3
"""Tests for scripts/fetch-datasets.py using temporary manifests and caches."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "fetch-datasets.py"
MANIFEST = REPO_ROOT / "datasets" / "manifest.toml"
CALCULATIONS = REPO_ROOT / "datasets" / "calculations.toml"


class DatasetsTest(unittest.TestCase):
    def setUp(self) -> None:
        self._temp = tempfile.TemporaryDirectory()
        self.root = Path(self._temp.name)
        self.manifest = self.root / "manifest.toml"
        self.calculations = self.root / "calculations.toml"
        shutil.copy(MANIFEST, self.manifest)
        shutil.copy(CALCULATIONS, self.calculations)

    def tearDown(self) -> None:
        self._temp.cleanup()

    def run_script(self, *args: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                "--manifest",
                str(self.manifest),
                "--calculations",
                str(self.calculations),
                *args,
            ],
            capture_output=True,
            text=True,
            env=env,
        )

    def replace_in_dataset(self, dataset_id: str, old: str, new: str) -> None:
        text = self.manifest.read_text(encoding="utf-8")
        pattern = re.compile(
            rf"(id = \"{re.escape(dataset_id)}\"\n(?:.*\n)*?)(?=\n\[\[dataset\]\]|\Z)"
        )
        match = pattern.search(text)
        self.assertIsNotNone(match, dataset_id)
        block = match.group(1)
        self.assertIn(old, block)
        self.manifest.write_text(
            text[: match.start(1)] + block.replace(old, new, 1) + text[match.end(1) :],
            encoding="utf-8",
        )

    def test_repository_check_passes(self) -> None:
        result = self.run_script("--check")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertRegex(
            result.stdout,
            r"^fetch-datasets: ok: 30 datasets, 64 calculations\n$",
        )
        self.assertEqual(result.stderr, "")

    def test_missing_table_entry_fails(self) -> None:
        text = self.calculations.read_text(encoding="utf-8")
        text += """
[[calculation]]
id = "fixture-missing"
description = "References an entry that is not in the manifest"
functional = "PBE"
datasets = ["does-not-exist"]
"""
        self.calculations.write_text(text, encoding="utf-8")
        result = self.run_script("--check")
        self.assertEqual(result.returncode, 1)
        self.assertIn(
            "fetch-datasets: calculation fixture-missing: missing manifest entry does-not-exist",
            result.stderr,
        )

    def test_mixed_functional_in_one_calculation_fails(self) -> None:
        text = self.calculations.read_text(encoding="utf-8")
        text += """
[[calculation]]
id = "fixture-mixed"
description = "Mixes LDA and PBE datasets"
functional = "LDA-PZ"
datasets = ["si-paw-pbe"]
"""
        self.calculations.write_text(text, encoding="utf-8")
        result = self.run_script("--check")
        self.assertEqual(result.returncode, 1)
        self.assertIn(
            "fetch-datasets: calculation fixture-mixed: dataset si-paw-pbe has functional 'PBE', expected 'LDA-PZ'",
            result.stderr,
        )

    def test_reference_must_be_scalar_and_augmented_needs_qijl(self) -> None:
        self.replace_in_dataset("si-paw-pbe", 'relativistic = "scalar"', 'relativistic = "full"')
        result = self.run_script("--check")
        self.assertEqual(result.returncode, 1)
        self.assertIn(
            "fetch-datasets: dataset si-paw-pbe: reference dataset must be scalar relativistic",
            result.stderr,
        )

        shutil.copy(MANIFEST, self.manifest)
        self.replace_in_dataset("si-paw-pbe", "has_qijl = true", "has_qijl = false")
        result = self.run_script("--check")
        self.assertEqual(result.returncode, 1)
        self.assertIn(
            "fetch-datasets: dataset si-paw-pbe: augmented reference dataset must contain PP_QIJL",
            result.stderr,
        )

    def test_required_calculation_cannot_be_dropped_or_remapped(self) -> None:
        text = self.calculations.read_text(encoding="utf-8")
        pattern = re.compile(r'\[\[calculation\]\]\nid = "t4\.3-srvo3"\n(?:.*\n)*?\n')
        self.assertRegex(text, pattern)
        self.calculations.write_text(pattern.sub("", text, count=1), encoding="utf-8")
        result = self.run_script("--check")
        self.assertEqual(result.returncode, 1)
        self.assertIn(
            "fetch-datasets: calculations: missing required calculation t4.3-srvo3",
            result.stderr,
        )

        shutil.copy(CALCULATIONS, self.calculations)
        self.calculations.write_text(
            self.calculations.read_text(encoding="utf-8").replace(
                'datasets = ["sr-paw-pbe", "v-paw-pbe", "o-paw-pbe"]',
                'datasets = ["si-paw-pbe"]',
            ),
            encoding="utf-8",
        )
        result = self.run_script("--check")
        self.assertEqual(result.returncode, 1)
        self.assertIn(
            "fetch-datasets: calculations: required calculation t4.3-srvo3 must map datasets",
            result.stderr,
        )

    def test_lda_silicon_without_core_correction_is_required(self) -> None:
        self.replace_in_dataset("si-nc-lda", "core_correction = false", "core_correction = true")
        result = self.run_script("--check")
        self.assertEqual(result.returncode, 1)
        self.assertIn(
            "fetch-datasets: manifest: missing LDA norm-conserving Si reference dataset without core correction",
            result.stderr,
        )

    def prepare_local_download(self) -> tuple[Path, Path, str]:
        source = self.root / "source.UPF"
        source.write_bytes(b"fixture dataset\n")
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        self.replace_in_dataset(
            "si-nc-lda",
            'url = "https://pseudopotentials.quantum-espresso.org/upf_files/Si.pw-mt_fhi.UPF"',
            f'url = "{source.as_uri()}"',
        )
        self.replace_in_dataset(
            "si-nc-lda",
            "sha256 = \"6af85a098ae3dbc4b76c3995bda941d2b67950df43d4a4c3dc7db41bae27e35c\"",
            f'sha256 = "{digest}"',
        )
        cache = self.root / "cache"
        return source, cache, digest

    def test_file_urls_require_the_test_only_flag(self) -> None:
        self.prepare_local_download()
        result = self.run_script("--check")
        self.assertEqual(result.returncode, 1)
        self.assertIn(
            "fetch-datasets: dataset si-nc-lda: file:// URLs are only allowed with --allow-file-urls",
            result.stderr,
        )
        result = self.run_script("--check", "--allow-file-urls")
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_cache_inside_repository_is_rejected(self) -> None:
        inside = REPO_ROOT / "target-dataset-cache-should-not-exist"
        result = self.run_script("--cache", str(inside), "--only", "si-nc-lda")
        self.assertEqual(result.returncode, 1)
        self.assertIn("resolves inside the repository", result.stderr)
        self.assertFalse(inside.exists())

        env = os.environ.copy()
        env["TENRO_DATASET_CACHE"] = str(inside)
        result = self.run_script("--only", "si-nc-lda", env=env)
        self.assertEqual(result.returncode, 1)
        self.assertIn("resolves inside the repository", result.stderr)
        self.assertFalse(inside.exists())

    def test_duplicate_filename_is_rejected(self) -> None:
        self.replace_in_dataset(
            "si-nc-lda",
            'filename = "Si.pw-mt_fhi.UPF"',
            'filename = "Si.pbe-n-kjpaw_psl.1.0.0.UPF"',
        )
        result = self.run_script("--check")
        self.assertEqual(result.returncode, 1)
        self.assertIn(
            "fetch-datasets: dataset si-nc-lda: duplicate filename Si.pbe-n-kjpaw_psl.1.0.0.UPF",
            result.stderr,
        )

    def test_reader_test_dataset_cannot_be_used_by_calculation(self) -> None:
        self.replace_in_dataset("sr-us-pbe", 'role = "reference"', 'role = "reader-test"')
        result = self.run_script("--check")
        self.assertEqual(result.returncode, 1)
        self.assertIn(
            "fetch-datasets: calculation t0.2-sr-us-pbe: dataset sr-us-pbe has role 'reader-test' and cannot be used by calculations",
            result.stderr,
        )

    def test_clean_fetch_verifies_and_caches(self) -> None:
        source, cache, _ = self.prepare_local_download()
        result = self.run_script("--allow-file-urls", "--cache", str(cache), "--only", "si-nc-lda")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("fetch-datasets: ok: 1 datasets (1 fetched, 0 cached)", result.stdout)
        destination = cache / "Si.pw-mt_fhi.UPF"
        self.assertEqual(destination.read_bytes(), source.read_bytes())
        self.assertEqual(list(cache.glob("*.tmp")), [])

        result = self.run_script("--allow-file-urls", "--cache", str(cache), "--only", "si-nc-lda")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("fetch-datasets: ok: 1 datasets (0 fetched, 1 cached)", result.stdout)

    def test_only_accepts_comma_separated_ids(self) -> None:
        import io
        from contextlib import redirect_stdout
        from unittest import mock

        module = self.load_script_module()
        cache = self.root / "cache"
        called: list[str] = []

        def fake_fetch_one(entry, _cache):
            called.append(entry["id"])
            return "fetched", entry["url"]

        stdout = io.StringIO()
        with (
            mock.patch.object(module, "fetch_one", side_effect=fake_fetch_one),
            redirect_stdout(stdout),
        ):
            result = module.main(
                [
                    "--manifest",
                    str(self.manifest),
                    "--calculations",
                    str(self.calculations),
                    "--cache",
                    str(cache),
                    "--only",
                    "si-nc-lda,si-paw-pbe",
                ]
            )

        self.assertEqual(result, 0)
        self.assertEqual(called, ["si-nc-lda", "si-paw-pbe"])
        self.assertIn("fetch-datasets: ok: 2 datasets (2 fetched, 0 cached)", stdout.getvalue())

    def test_wrong_hash_is_an_error(self) -> None:
        _, cache, digest = self.prepare_local_download()
        self.replace_in_dataset(
            "si-nc-lda",
            f'sha256 = "{digest}"',
            f'sha256 = "{"0" * 64}"',
        )
        result = self.run_script("--allow-file-urls", "--cache", str(cache), "--only", "si-nc-lda")
        self.assertEqual(result.returncode, 1)
        self.assertIn("fetch-datasets: si-nc-lda: sha256 mismatch", result.stderr)
        self.assertFalse((cache / "Si.pw-mt_fhi.UPF").exists())
        self.assertEqual(list(cache.glob("*.tmp")), [])

    def test_corrupted_cache_file_is_an_error(self) -> None:
        _, cache, _ = self.prepare_local_download()
        cache.mkdir()
        (cache / "Si.pw-mt_fhi.UPF").write_bytes(b"corrupted\n")
        result = self.run_script("--allow-file-urls", "--cache", str(cache), "--only", "si-nc-lda")
        self.assertEqual(result.returncode, 1)
        self.assertIn("fetch-datasets: si-nc-lda: cached", result.stderr)
        self.assertIn("has sha256", result.stderr)

    def load_script_module(self):
        import importlib.util

        spec = importlib.util.spec_from_file_location("fetch_datasets", SCRIPT)
        self.assertIsNotNone(spec)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_fetch_retries_timed_out_downloads(self) -> None:
        import io
        from unittest import mock

        module = self.load_script_module()
        payload = b"fixture dataset\n"
        entry = {
            "id": "si-nc-lda",
            "filename": "Si.pw-mt_fhi.UPF",
            "url": "https://example.invalid/Si.pw-mt_fhi.UPF",
            "sha256": hashlib.sha256(payload).hexdigest(),
        }
        cache = self.root / "cache"
        attempts: list[tuple[str, float]] = []
        sleeps: list[float] = []

        class FakeResponse(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *args):
                self.close()
                return False

        def fake_urlopen(request, timeout):
            attempts.append((request.full_url, timeout))
            if len(attempts) < 3:
                raise urllib.error.URLError("timed out")
            return FakeResponse(payload)

        with (
            mock.patch.object(module.urllib.request, "urlopen", side_effect=fake_urlopen),
            mock.patch.object(module.time, "sleep", side_effect=sleeps.append),
        ):
            result, source = module.fetch_one(entry, cache)

        self.assertEqual(result, "fetched")
        self.assertEqual(source, entry["url"])
        self.assertEqual(attempts, [(entry["url"], 60)] * 3)
        self.assertEqual(sleeps, [5, 15])
        self.assertEqual((cache / entry["filename"]).read_bytes(), payload)
        self.assertEqual(list(cache.glob("*.tmp")), [])

    def test_fetch_failure_after_retries_names_url(self) -> None:
        from unittest import mock

        module = self.load_script_module()
        entry = {
            "id": "si-nc-lda",
            "filename": "Si.pw-mt_fhi.UPF",
            "url": "https://example.invalid/Si.pw-mt_fhi.UPF",
            "sha256": "0" * 64,
        }
        cache = self.root / "cache"
        sleeps: list[float] = []

        with (
            mock.patch.object(
                module.urllib.request,
                "urlopen",
                side_effect=urllib.error.URLError("timed out"),
            ),
            mock.patch.object(module.time, "sleep", side_effect=sleeps.append),
        ):
            with self.assertRaises(module.DatasetError) as context:
                module.fetch_one(entry, cache)

        self.assertIn(entry["url"], str(context.exception))
        self.assertEqual(sleeps, [5, 15])
        self.assertEqual(list(cache.glob("*.tmp")), [])

    def test_fallback_url_serves_file_and_is_recorded(self) -> None:
        import io
        from contextlib import redirect_stderr, redirect_stdout
        from unittest import mock

        module = self.load_script_module()
        source, cache, _ = self.prepare_local_download()
        self.replace_in_dataset(
            "si-nc-lda",
            f'url = "{source.as_uri()}"',
            'url = "https://example.invalid/primary.UPF"\n'
            'fallback_urls = ["https://example.invalid/fallback.UPF"]',
        )
        payload = source.read_bytes()
        attempts: list[str] = []
        sleeps: list[float] = []

        def fake_urlopen(request, timeout):
            attempts.append(request.full_url)
            if request.full_url == "https://example.invalid/primary.UPF":
                raise urllib.error.URLError("connection refused")
            return io.BytesIO(payload)

        stdout = io.StringIO()
        stderr = io.StringIO()
        with (
            mock.patch.object(module.urllib.request, "urlopen", side_effect=fake_urlopen),
            mock.patch.object(module.time, "sleep", side_effect=sleeps.append),
            redirect_stdout(stdout),
            redirect_stderr(stderr),
        ):
            result = module.main(
                [
                    "--manifest",
                    str(self.manifest),
                    "--calculations",
                    str(self.calculations),
                    "--cache",
                    str(cache),
                    "--only",
                    "si-nc-lda",
                ]
            )

        self.assertEqual(result, 0, stderr.getvalue())
        self.assertEqual(
            attempts,
            ["https://example.invalid/primary.UPF"] * 3
            + ["https://example.invalid/fallback.UPF"],
        )
        self.assertEqual(sleeps, [5, 15])
        self.assertIn(
            "fetch-datasets: si-nc-lda: fetched from https://example.invalid/fallback.UPF",
            stdout.getvalue(),
        )
        self.assertIn(
            "fetch-datasets: ok: 1 datasets (1 fetched, 0 cached)", stdout.getvalue()
        )
        self.assertEqual((cache / "Si.pw-mt_fhi.UPF").read_bytes(), payload)
        state = json.loads((cache / "sources.json").read_text(encoding="utf-8"))
        self.assertEqual(
            state["si-nc-lda"],
            {
                "filename": "Si.pw-mt_fhi.UPF",
                "url": "https://example.invalid/fallback.UPF",
            },
        )

    def test_all_urls_fail_names_every_url(self) -> None:
        import io
        from unittest import mock

        module = self.load_script_module()
        urls = [
            "https://example.invalid/one.UPF",
            "https://example.invalid/two.UPF",
            "https://example.invalid/three.UPF",
        ]
        entry = {
            "id": "si-nc-lda",
            "filename": "Si.pw-mt_fhi.UPF",
            "url": urls[0],
            "fallback_urls": urls[1:],
            "sha256": "0" * 64,
        }
        cache = self.root / "cache"
        sleeps: list[float] = []

        with (
            mock.patch.object(
                module.urllib.request,
                "urlopen",
                side_effect=urllib.error.URLError("timed out"),
            ),
            mock.patch.object(module.time, "sleep", side_effect=sleeps.append),
        ):
            with self.assertRaises(module.DatasetError) as context:
                module.fetch_one(entry, cache)

        message = str(context.exception)
        self.assertIn("download failed for all 3 URLs", message)
        for url in urls:
            self.assertIn(url, message)
        self.assertEqual(sleeps, [5, 15, 5, 15, 5, 15])
        self.assertEqual(list(cache.glob("*.tmp")), [])

    def test_hash_mismatch_does_not_fall_through(self) -> None:
        import io
        from unittest import mock

        module = self.load_script_module()
        payload = b"fixture dataset\n"
        entry = {
            "id": "si-nc-lda",
            "filename": "Si.pw-mt_fhi.UPF",
            "url": "https://example.invalid/primary.UPF",
            "fallback_urls": ["https://example.invalid/fallback.UPF"],
            "sha256": hashlib.sha256(payload).hexdigest(),
        }
        cache = self.root / "cache"
        attempts: list[str] = []

        def fake_urlopen(request, timeout):
            attempts.append(request.full_url)
            return io.BytesIO(b"wrong payload\n")

        with (
            mock.patch.object(module.urllib.request, "urlopen", side_effect=fake_urlopen),
            mock.patch.object(module.time, "sleep", side_effect=lambda _delay: None),
        ):
            with self.assertRaises(module.DatasetError) as context:
                module.fetch_one(entry, cache)

        self.assertIn("sha256 mismatch for https://example.invalid/primary.UPF", str(context.exception))
        self.assertEqual(attempts, ["https://example.invalid/primary.UPF"])
        self.assertFalse((cache / "Si.pw-mt_fhi.UPF").exists())
        self.assertEqual(list(cache.glob("*.tmp")), [])

    def test_sources_state_saved_before_a_later_failure_and_kept_on_rerun(self) -> None:
        import io
        from contextlib import redirect_stderr, redirect_stdout
        from unittest import mock

        module = self.load_script_module()
        payload = b"fixture dataset\n"
        digest = hashlib.sha256(payload).hexdigest()
        self.replace_in_dataset(
            "si-nc-lda",
            'url = "https://pseudopotentials.quantum-espresso.org/upf_files/Si.pw-mt_fhi.UPF"',
            'url = "https://example.invalid/good.UPF"',
        )
        self.replace_in_dataset(
            "si-nc-lda",
            'sha256 = "6af85a098ae3dbc4b76c3995bda941d2b67950df43d4a4c3dc7db41bae27e35c"',
            f'sha256 = "{digest}"',
        )
        self.replace_in_dataset(
            "si-paw-pbe",
            'url = "https://pseudopotentials.quantum-espresso.org/upf_files/Si.pbe-n-kjpaw_psl.1.0.0.UPF"',
            'url = "https://example.invalid/bad.UPF"',
        )
        cache = self.root / "cache"

        def fake_urlopen(request, timeout):
            if request.full_url == "https://example.invalid/good.UPF":
                return io.BytesIO(payload)
            raise urllib.error.URLError("connection refused")

        args = [
            "--manifest",
            str(self.manifest),
            "--calculations",
            str(self.calculations),
            "--cache",
            str(cache),
        ]
        stdout = io.StringIO()
        stderr = io.StringIO()
        with (
            mock.patch.object(module.urllib.request, "urlopen", side_effect=fake_urlopen),
            mock.patch.object(module.time, "sleep", side_effect=lambda _delay: None),
            redirect_stdout(stdout),
            redirect_stderr(stderr),
        ):
            result = module.main([*args, "--only", "si-nc-lda,si-paw-pbe"])
        self.assertEqual(result, 1)
        self.assertIn("si-paw-pbe: download failed for", stderr.getvalue())
        state = json.loads((cache / "sources.json").read_text(encoding="utf-8"))
        self.assertEqual(
            state["si-nc-lda"],
            {"filename": "Si.pw-mt_fhi.UPF", "url": "https://example.invalid/good.UPF"},
        )
        self.assertNotIn("si-paw-pbe", state)

        stdout = io.StringIO()
        with (
            mock.patch.object(
                module.urllib.request,
                "urlopen",
                side_effect=AssertionError("cached file must not be downloaded"),
            ),
            redirect_stdout(stdout),
            redirect_stderr(io.StringIO()),
        ):
            result = module.main([*args, "--only", "si-nc-lda"])
        self.assertEqual(result, 0)
        self.assertIn(
            "fetch-datasets: si-nc-lda: cached (source https://example.invalid/good.UPF)",
            stdout.getvalue(),
        )
        state = json.loads((cache / "sources.json").read_text(encoding="utf-8"))
        self.assertEqual(
            state["si-nc-lda"],
            {"filename": "Si.pw-mt_fhi.UPF", "url": "https://example.invalid/good.UPF"},
        )

    def test_state_file_name_is_reserved(self) -> None:
        self.replace_in_dataset(
            "si-nc-lda",
            'filename = "Si.pw-mt_fhi.UPF"',
            'filename = "sources.json"',
        )
        result = self.run_script("--check")
        self.assertEqual(result.returncode, 1)
        self.assertIn(
            "fetch-datasets: dataset si-nc-lda: filename sources.json is reserved for the cache state file",
            result.stderr,
        )

    def test_fallback_urls_are_validated(self) -> None:
        self.replace_in_dataset(
            "si-nc-lda",
            'url = "https://pseudopotentials.quantum-espresso.org/upf_files/Si.pw-mt_fhi.UPF"',
            'url = "https://pseudopotentials.quantum-espresso.org/upf_files/Si.pw-mt_fhi.UPF"\n'
            'fallback_urls = ["ftp://example.invalid/Si.pw-mt_fhi.UPF"]',
        )
        result = self.run_script("--check")
        self.assertEqual(result.returncode, 1)
        self.assertIn(
            "fetch-datasets: dataset si-nc-lda: fallback_urls[0]: must use http or https",
            result.stderr,
        )

        shutil.copy(MANIFEST, self.manifest)
        self.replace_in_dataset(
            "si-nc-lda",
            'url = "https://pseudopotentials.quantum-espresso.org/upf_files/Si.pw-mt_fhi.UPF"',
            'url = "https://pseudopotentials.quantum-espresso.org/upf_files/Si.pw-mt_fhi.UPF"\n'
            'fallback_urls = ["file:///tmp/Si.pw-mt_fhi.UPF"]',
        )
        result = self.run_script("--check")
        self.assertEqual(result.returncode, 1)
        self.assertIn(
            "fetch-datasets: dataset si-nc-lda: fallback_urls[0]: file:// URLs are only allowed with --allow-file-urls",
            result.stderr,
        )

    def test_sg15_entries_have_primary_and_wayback_fallback(self) -> None:
        import tomllib

        manifest = tomllib.loads(MANIFEST.read_text(encoding="utf-8"))
        by_id = {entry["id"]: entry for entry in manifest["dataset"]}
        for dataset_id in (
            "si-nc-pbe",
            "o-nc-pbe",
            "al-nc-pbe",
            "fe-nc-pbe",
            "ti-nc-pbe",
            "cu-nc-pbe",
            "sr-nc-pbe",
            "v-nc-pbe",
        ):
            entry = by_id[dataset_id]
            self.assertEqual(
                entry["url"],
                f"http://www.quantum-simulation.org/potentials/sg15_oncv/upf/{entry['filename']}",
            )
            fallbacks = entry.get("fallback_urls", [])
            self.assertTrue(fallbacks, dataset_id)
            self.assertTrue(
                any(
                    url.startswith("https://web.archive.org/web/")
                    and "id_/http://quantum-simulation.org/potentials/sg15_oncv/upf/" in url
                    for url in fallbacks
                ),
                dataset_id,
            )


if __name__ == "__main__":
    unittest.main()
