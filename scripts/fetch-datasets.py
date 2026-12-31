#!/usr/bin/env python3
"""Validate the dataset manifest/table and fetch files into a cache outside the repository.

The cache is chosen in this order:
  * $TENRO_DATASET_CACHE
  * $XDG_CACHE_HOME/tenro/datasets
  * $HOME/.cache/tenro/datasets

A cached file is accepted only when its SHA-256 matches the manifest. A
downloaded file is written to a temporary name, verified, and then renamed
into place. Each entry's URLs are tried in order (`url`, then `fallback_urls`):
a network failure or timeout moves to the next URL after the retry/back-off
attempts, while a SHA-256 mismatch is always an error. The URL that served each
fetched file is printed and recorded in `<cache>/sources.json`.

Usage:
  python3 scripts/fetch-datasets.py --check
  python3 scripts/fetch-datasets.py [--only ID[,ID...] ...] [--cache DIR]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import time
import tomllib
import urllib.error
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST = REPO_ROOT / "datasets" / "manifest.toml"
DEFAULT_CALCULATIONS = REPO_ROOT / "datasets" / "calculations.toml"
SOURCES_FILE = "sources.json"

FIRST_SET = ("Si", "O", "Al", "Fe", "Ti")
STAGE4_ELEMENTS = ("Cu", "Sr", "V")
KINDS = ("norm-conserving", "ultrasoft", "paw")
ROLES = ("reference", "reader-test")
SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
REQUIRED_STRINGS = (
    "id",
    "element",
    "kind",
    "functional",
    "role",
    "relativistic",
    "filename",
    "url",
    "sha256",
    "license",
    "source",
)
REQUIRED_BOOLS = (
    "core_correction",
    "augmented",
    "has_qijl",
    "has_partial_waves",
)

# Explicit calculations required by the stage plan; T0.2 dataset combinations
# and isolated PAW atoms are added from the manifest below.
REQUIRED_CALCULATIONS = {
    "2a.8-si-nc-lda": ("LDA-PW", ("si-nc-lda",)),
    "stage2-gate-nc-lda": ("LDA-PW", ("si-nc-lda",)),
    "stage2-gate-us-lda": ("LDA-PZ", ("si-us-lda",)),
    "stage2-gate-paw-lda": ("LDA-PZ", ("si-paw-lda",)),
    "gate-si-diamond": ("PBE", ("si-paw-pbe",)),
    "gate-al-fcc": ("PBE", ("al-paw-pbe",)),
    "gate-tio2-rutile": ("PBE", ("ti-paw-pbe", "o-paw-pbe")),
    "gate-al-slab": ("PBE", ("al-paw-pbe",)),
    "gate-si-large-gamma": ("PBE", ("si-paw-pbe",)),
    "t3.1-si-nc": ("PBE", ("si-nc-pbe",)),
    "t3.1-al-nc": ("PBE", ("al-nc-pbe",)),
    "t3.2-si-us": ("PBE", ("si-us-pbe",)),
    "t3.2-o-us": ("PBE", ("o-us-pbe",)),
    "t3.2-al-us": ("PBE", ("al-us-pbe",)),
    "t3.3-si-paw": ("PBE", ("si-paw-pbe",)),
    "t3.3-o-paw": ("PBE", ("o-paw-pbe",)),
    "t3.3-al-paw": ("PBE", ("al-paw-pbe",)),
    "t3.3-fe-paw-magnetic": ("PBE", ("fe-paw-pbe",)),
    "t3.3-fe-paw-antiferromagnetic": ("PBE", ("fe-paw-pbe",)),
    "t3.3-ti-paw": ("PBE", ("ti-paw-pbe",)),
    "t3.4-forces-nc": ("PBE", ("si-nc-pbe",)),
    "t3.4-forces-us": ("PBE", ("si-us-pbe",)),
    "t3.4-forces-paw": ("PBE", ("si-paw-pbe",)),
    "t3.4-forces-fe-paw-unequal-spins": ("PBE", ("fe-paw-pbe",)),
    "t3.5-stress-nc": ("PBE", ("si-nc-pbe",)),
    "t3.5-stress-us": ("PBE", ("si-us-pbe",)),
    "t3.5-stress-paw": ("PBE", ("si-paw-pbe",)),
    "t3.7-relax": ("PBE", ("si-paw-pbe",)),
    "t3.7-vc-relax": ("PBE", ("si-paw-pbe",)),
    "t4.1-bands-si": ("PBE", ("si-paw-pbe",)),
    "t4.2-m-a-si-nc": ("PBE", ("si-nc-pbe",)),
    "t4.2-m-a-si-us": ("PBE", ("si-us-pbe",)),
    "t4.2-m-a-si-paw": ("PBE", ("si-paw-pbe",)),
    "t4.3-si": ("PBE", ("si-paw-pbe",)),
    "t4.3-cu": ("PBE", ("cu-paw-pbe",)),
    "t4.3-srvo3": ("PBE", ("sr-paw-pbe", "v-paw-pbe", "o-paw-pbe")),
    "t4.3-fe-two-spins": ("PBE", ("fe-paw-pbe",)),
}


class DatasetError(Exception):
    """A manifest, table, cache or download error."""


def default_cache_dir() -> Path:
    explicit = os.environ.get("TENRO_DATASET_CACHE")
    if explicit:
        return Path(explicit)
    xdg = os.environ.get("XDG_CACHE_HOME")
    if xdg:
        return Path(xdg) / "tenro" / "datasets"
    return Path.home() / ".cache" / "tenro" / "datasets"


def load_toml(path: Path) -> dict:
    try:
        with path.open("rb") as handle:
            return tomllib.load(handle)
    except OSError as error:
        raise DatasetError(f"{path}: {error}") from error
    except tomllib.TOMLDecodeError as error:
        raise DatasetError(f"{path}: invalid TOML: {error}") from error


def validate(
    manifest_path: Path, calculations_path: Path, *, allow_file_urls: bool = False
) -> tuple[dict[str, dict], list[dict]]:
    manifest = load_toml(manifest_path)
    calculations_doc = load_toml(calculations_path)
    errors: list[str] = []

    if manifest.get("version") != 1:
        errors.append(f"{manifest_path}: version must be 1")
    if calculations_doc.get("version") != 1:
        errors.append(f"{calculations_path}: version must be 1")

    raw_datasets = manifest.get("dataset")
    if not isinstance(raw_datasets, list) or not raw_datasets:
        errors.append(f"{manifest_path}: no [[dataset]] entries")
        raw_datasets = []

    datasets: dict[str, dict] = {}
    seen_filenames: set[str] = set()
    for index, entry in enumerate(raw_datasets):
        label = f"dataset[{index}]"
        if not isinstance(entry, dict):
            errors.append(f"{label}: must be a table")
            continue
        for field in REQUIRED_STRINGS:
            value = entry.get(field)
            if not isinstance(value, str) or not value.strip():
                errors.append(f"{label}: missing or empty {field}")
        for field in REQUIRED_BOOLS:
            if not isinstance(entry.get(field), bool):
                errors.append(f"{label}: {field} must be a boolean")
        dataset_id = entry.get("id")
        if not isinstance(dataset_id, str) or not dataset_id.strip():
            continue
        label = f"dataset {dataset_id}"
        if dataset_id in datasets:
            errors.append(f"{label}: duplicate id")
            continue
        datasets[dataset_id] = entry

        kind = entry.get("kind")
        role = entry.get("role")
        if isinstance(kind, str) and kind not in KINDS:
            errors.append(f"{label}: unknown kind {kind!r}")
        if isinstance(role, str) and role not in ROLES:
            errors.append(f"{label}: unknown role {role!r}")
        if isinstance(entry.get("sha256"), str) and not SHA256_RE.fullmatch(entry["sha256"]):
            errors.append(f"{label}: sha256 must be 64 lowercase hexadecimal digits")
        url = entry.get("url")
        if isinstance(url, str):
            if url.startswith("file://"):
                if not allow_file_urls:
                    errors.append(f"{label}: file:// URLs are only allowed with --allow-file-urls")
            elif not url.startswith(("http://", "https://")):
                errors.append(f"{label}: url must use http or https")
        fallback_urls = entry.get("fallback_urls")
        if fallback_urls is not None:
            if not isinstance(fallback_urls, list):
                errors.append(f"{label}: fallback_urls must be a list of URLs")
            elif not fallback_urls:
                errors.append(f"{label}: fallback_urls must not be empty")
            else:
                for fallback_index, fallback_url in enumerate(fallback_urls):
                    fallback_label = f"{label}: fallback_urls[{fallback_index}]"
                    if not isinstance(fallback_url, str) or not fallback_url.strip():
                        errors.append(f"{fallback_label}: must be a non-empty string")
                    elif fallback_url.startswith("file://"):
                        if not allow_file_urls:
                            errors.append(
                                f"{fallback_label}: file:// URLs are only allowed with --allow-file-urls"
                            )
                    elif not fallback_url.startswith(("http://", "https://")):
                        errors.append(f"{fallback_label}: must use http or https")
        filename = entry.get("filename")
        if isinstance(filename, str):
            if not filename.strip() or Path(filename).name != filename or filename in (".", ".."):
                errors.append(f"{label}: filename must be a plain file name")
            elif filename == SOURCES_FILE:
                errors.append(f"{label}: filename {filename} is reserved for the cache state file")
            elif filename in seen_filenames:
                errors.append(f"{label}: duplicate filename {filename}")
            else:
                seen_filenames.add(filename)

        augmented_kind = kind in ("paw", "ultrasoft")
        if isinstance(kind, str) and kind in KINDS:
            if entry.get("augmented") is not augmented_kind:
                errors.append(f"{label}: augmented must match kind {kind}")
        if role == "reference":
            if entry.get("relativistic") != "scalar":
                errors.append(f"{label}: reference dataset must be scalar relativistic")
            if augmented_kind and entry.get("has_qijl") is not True:
                errors.append(f"{label}: augmented reference dataset must contain PP_QIJL")

    raw_calculations = calculations_doc.get("calculation")
    if not isinstance(raw_calculations, list) or not raw_calculations:
        errors.append(f"{calculations_path}: no [[calculation]] entries")
        raw_calculations = []

    calculations: list[dict] = []
    seen_calculations: set[str] = set()
    for index, entry in enumerate(raw_calculations):
        label = f"calculation[{index}]"
        if not isinstance(entry, dict):
            errors.append(f"{label}: must be a table")
            continue
        calculation_id = entry.get("id")
        if not isinstance(calculation_id, str) or not calculation_id.strip():
            errors.append(f"{label}: missing or empty id")
            continue
        label = f"calculation {calculation_id}"
        if calculation_id in seen_calculations:
            errors.append(f"{label}: duplicate id")
            continue
        seen_calculations.add(calculation_id)

        functional = entry.get("functional")
        if not isinstance(functional, str) or not functional.strip():
            errors.append(f"{label}: missing or empty functional")
        description = entry.get("description")
        if not isinstance(description, str) or not description.strip():
            errors.append(f"{label}: missing or empty description")
        refs = entry.get("datasets")
        if not isinstance(refs, list) or not refs:
            errors.append(f"{label}: datasets must be a non-empty list")
            continue
        if len(set(refs)) != len(refs):
            errors.append(f"{label}: duplicate dataset reference")
        for ref in refs:
            if not isinstance(ref, str):
                errors.append(f"{label}: dataset reference {ref!r} is not a string")
                continue
            if ref not in datasets:
                errors.append(f"{label}: missing manifest entry {ref}")
                continue
            if datasets[ref].get("role") == "reader-test":
                errors.append(
                    f"{label}: dataset {ref} has role 'reader-test' and cannot be used by calculations"
                )
            dataset_functional = datasets[ref].get("functional")
            if dataset_functional != functional:
                errors.append(
                    f"{label}: dataset {ref} has functional {dataset_functional!r}, "
                    f"expected {functional!r}"
                )
        calculations.append(entry)

    if not errors:
        for element in FIRST_SET:
            for kind in KINDS:
                if not any(
                    d.get("element") == element
                    and d.get("kind") == kind
                    and d.get("role") == "reference"
                    for d in datasets.values()
                ):
                    errors.append(
                        f"manifest: missing reference {kind} dataset for {element}"
                    )
        for element in STAGE4_ELEMENTS:
            if not any(
                d.get("element") == element and d.get("role") == "reference"
                for d in datasets.values()
            ):
                errors.append(f"manifest: missing reference dataset for stage 4 element {element}")
        if not any(
            d.get("kind") == "norm-conserving"
            and d.get("role") == "reference"
            and d.get("has_partial_waves") is False
            for d in datasets.values()
        ):
            errors.append("manifest: no norm-conserving reference dataset without partial waves")

        lda_si = [
            dataset_id
            for dataset_id, entry in datasets.items()
            if entry.get("element") == "Si"
            and entry.get("kind") == "norm-conserving"
            and entry.get("role") == "reference"
            and entry.get("core_correction") is False
            and isinstance(entry.get("functional"), str)
            and entry["functional"].startswith("LDA")
        ]
        if not lda_si:
            errors.append(
                "manifest: missing LDA norm-conserving Si reference dataset without core correction"
            )
        else:
            mapped = any(
                calculation.get("datasets") and any(ref in lda_si for ref in calculation["datasets"])
                for calculation in calculations
            )
            if not mapped:
                errors.append(
                    "calculations: no calculation maps an LDA norm-conserving Si file without core correction"
                )

        required = dict(REQUIRED_CALCULATIONS)
        for dataset_id, entry in datasets.items():
            if entry.get("functional") == "PBE" and entry.get("role") != "reader-test":
                required[f"t0.2-{dataset_id}"] = ("PBE", (dataset_id,))
        for element in FIRST_SET + STAGE4_ELEMENTS:
            required[f"t0.2-isolated-{element.lower()}-paw"] = (
                "PBE",
                (f"{element.lower()}-paw-pbe",),
            )
        by_id = {entry["id"]: entry for entry in calculations if isinstance(entry.get("id"), str)}
        for calculation_id, (functional, expected_datasets) in required.items():
            calculation = by_id.get(calculation_id)
            if calculation is None:
                errors.append(f"calculations: missing required calculation {calculation_id}")
                continue
            if calculation.get("functional") != functional:
                errors.append(
                    f"calculations: required calculation {calculation_id} must use functional {functional!r}"
                )
            actual_datasets = calculation.get("datasets")
            if not isinstance(actual_datasets, list) or set(actual_datasets) != set(expected_datasets):
                errors.append(
                    f"calculations: required calculation {calculation_id} must map datasets "
                    f"{list(expected_datasets)!r}"
                )

    if errors:
        raise DatasetError("\n".join(errors))
    return datasets, calculations


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


DOWNLOAD_ATTEMPTS = 3
DOWNLOAD_TIMEOUT = 60
RETRY_DELAYS = (5, 15)


def entry_urls(entry: dict) -> list[str]:
    return [entry["url"], *entry.get("fallback_urls", [])]


def fetch_one(entry: dict, cache: Path) -> tuple[str, str | None]:
    destination = cache / entry["filename"]
    expected = entry["sha256"]
    if destination.is_file():
        actual = sha256_file(destination)
        if actual != expected:
            raise DatasetError(
                f"{entry['id']}: cached {destination} has sha256 {actual}, expected {expected}"
            )
        return "cached", None

    cache.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{entry['filename']}.", suffix=".tmp", dir=cache
    )
    os.close(fd)
    temporary = Path(temporary_name)
    try:
        failures: list[str] = []
        for url in entry_urls(entry):
            request = urllib.request.Request(
                url, headers={"User-Agent": "tenro-rs dataset fetcher"}
            )
            for attempt in range(DOWNLOAD_ATTEMPTS):
                try:
                    with urllib.request.urlopen(request, timeout=DOWNLOAD_TIMEOUT) as response:
                        with temporary.open("wb") as output:
                            shutil.copyfileobj(response, output)
                    break
                except (urllib.error.URLError, TimeoutError, OSError) as error:
                    if attempt == DOWNLOAD_ATTEMPTS - 1:
                        failures.append(f"{url}: {error}")
                    else:
                        time.sleep(RETRY_DELAYS[attempt])
            else:
                continue
            actual = sha256_file(temporary)
            if actual != expected:
                raise DatasetError(
                    f"{entry['id']}: sha256 mismatch for {url}: "
                    f"got {actual}, expected {expected}"
                )
            os.replace(temporary, destination)
            return "fetched", url
        if len(failures) == 1:
            raise DatasetError(f"{entry['id']}: download failed for {failures[0]}")
        raise DatasetError(
            f"{entry['id']}: download failed for all {len(failures)} URLs: "
            + "; ".join(failures)
        )
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def load_sources(path: Path) -> dict[str, dict]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise DatasetError(f"{path}: {error}") from error
    if not isinstance(data, dict):
        raise DatasetError(f"{path}: sources state must be a JSON object")
    return data


def save_sources(path: Path, sources: dict[str, dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    os.close(fd)
    temporary = Path(temporary_name)
    try:
        temporary.write_text(
            json.dumps(sources, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        os.replace(temporary, path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--calculations", type=Path, default=DEFAULT_CALCULATIONS)
    parser.add_argument("--cache", type=Path, default=None)
    parser.add_argument("--check", action="store_true", help="validate only, do not fetch")
    parser.add_argument(
        "--allow-file-urls",
        action="store_true",
        help="allow file:// URLs in the manifest (tests only)",
    )
    parser.add_argument(
        "--only",
        action="append",
        default=[],
        metavar="ID[,ID...]",
        help="fetch only these dataset ids (may be repeated or comma-separated)",
    )
    args = parser.parse_args(argv)

    try:
        datasets, calculations = validate(
            args.manifest, args.calculations, allow_file_urls=args.allow_file_urls
        )
        if args.check:
            print(
                f"fetch-datasets: ok: {len(datasets)} datasets, {len(calculations)} calculations"
            )
            return 0
        if args.only:
            selected = []
            for value in args.only:
                parts = [part.strip() for part in value.split(",")]
                if any(not part for part in parts):
                    raise DatasetError(f"empty dataset id in --only {value!r}")
                selected.extend(parts)
        else:
            selected = list(datasets)
        missing = [dataset_id for dataset_id in selected if dataset_id not in datasets]
        if missing:
            raise DatasetError(f"unknown dataset id(s): {', '.join(missing)}")
        cache = args.cache if args.cache is not None else default_cache_dir()
        if cache.resolve().is_relative_to(REPO_ROOT):
            raise DatasetError(
                f"cache directory {cache} resolves inside the repository {REPO_ROOT}"
            )
        sources_path = cache / SOURCES_FILE
        sources = load_sources(sources_path)
        fetched = 0
        cached = 0
        for dataset_id in selected:
            entry = datasets[dataset_id]
            result, url = fetch_one(entry, cache)
            if result == "fetched":
                fetched += 1
                sources[dataset_id] = {"filename": entry["filename"], "url": url}
                save_sources(sources_path, sources)
                print(f"fetch-datasets: {dataset_id}: fetched from {url}")
            else:
                cached += 1
                previous = sources.get(dataset_id)
                if isinstance(previous, dict) and isinstance(previous.get("url"), str):
                    print(f"fetch-datasets: {dataset_id}: cached (source {previous['url']})")
                else:
                    print(f"fetch-datasets: {dataset_id}: cached")
        print(
            f"fetch-datasets: ok: {len(selected)} datasets "
            f"({fetched} fetched, {cached} cached) in {cache}"
        )
        return 0
    except DatasetError as error:
        for line in str(error).splitlines():
            print(f"fetch-datasets: {line}", file=sys.stderr)
        return 1
    except OSError as error:
        print(f"fetch-datasets: {error}", file=sys.stderr)
        return 1
    except Exception as error:  # urllib errors and other unexpected failures
        print(f"fetch-datasets: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
