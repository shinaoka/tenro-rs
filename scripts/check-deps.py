#!/usr/bin/env python3
"""Check cargo metadata against the dependency table of docs/architecture.md.

Checks:
  * the workspace crates and the allowed inter-crate edges match the table;
  * every external dependency is allowed by the External list, is not on the
    forbidden list, and matches the version or git revision recorded in
    [workspace.dependencies];
  * the versions recorded in [workspace.dependencies] are the expected ones;
  * every crate states a license (license or license-file);
  * ported files (BSD-3-Clause SPDX header) have a NOTICE/THIRD-PARTY file.

Usage: python3 scripts/check-deps.py [--root PATH]
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path

FORBIDDEN_EXTERNAL = {"t4a-faer", "faer"}


def parse_architecture(text: str) -> tuple[dict[str, set[str]], list[str]]:
    """Return (allowed_edges, external_projects) from docs/architecture.md."""
    match = re.search(r"^## Crates\s*$(.*?)(?=^## |\Z)", text, re.MULTILINE | re.DOTALL)
    if not match:
        raise ValueError("docs/architecture.md has no '## Crates' section")
    section = match.group(1)

    rows: list[tuple[str, str]] = []
    for line in section.splitlines():
        line = line.strip()
        if not line.startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if len(cells) < 4:
            continue
        first = cells[0]
        if not (first.startswith("`") and first.endswith("`")):
            continue
        name = first[1:-1]
        if not (name == "tenro" or name.startswith("tenro-")):
            continue
        rows.append((name, cells[2]))

    crates = {name for name, _ in rows}
    if not crates:
        raise ValueError("docs/architecture.md has no crate rows")

    edges: dict[str, set[str]] = {}
    for name, depends in rows:
        if depends in ("", "—", "-"):
            edges[name] = set()
        elif depends == "all":
            edges[name] = crates - {name}
        else:
            deps = set()
            for token in re.findall(r"`([^`]+)`", depends):
                deps.add(token if token == "tenro" or token.startswith("tenro-") else f"tenro-{token}")
            edges[name] = deps

    external_projects: list[str] = []
    lines = section.splitlines()
    for index, line in enumerate(lines):
        if not line.startswith("External:"):
            continue
        collected = [line[len("External:") :].strip()]
        for continuation in lines[index + 1 :]:
            if not continuation.strip():
                break
            collected.append(continuation.strip())
        external_line = " ".join(collected).rstrip(".")
        # Split on commas outside parentheses: "tenferro (a, b), moyo".
        parts = re.split(r",\s*(?![^()]*\))", external_line)
        for part in parts:
            project = part.split("(", 1)[0].strip()
            if project:
                external_projects.append(project)
        break
    return edges, external_projects


def external_allowed(name: str, projects: list[str]) -> bool:
    for project in projects:
        if name == project:
            return True
        if project == "tenferro" and name.startswith("tenferro-"):
            return True
        if project == "pencil-rs" and name.startswith("pencil-"):
            return True
        if project == "dlinalg-rs" and (name == "dlinalg-rs" or name.startswith("dlinalg-")):
            return True
        if project == "rsmpi-rt" and name.startswith("rsmpi-"):
            return True
    return False


def normalize_recorded(value: object) -> tuple[str, str, str]:
    if isinstance(value, str):
        return ("version", value, "")
    if isinstance(value, dict):
        if "version" in value:
            return ("version", str(value["version"]), str(value.get("registry", "")))
        if "git" in value:
            rev = value.get("rev")
            return ("git", str(value["git"]), str(rev) if rev is not None else "")
    return ("invalid", repr(value), "")


def is_crates_io_source(source: str) -> bool:
    return source in {
        "registry+https://github.com/rust-lang/crates.io-index",
        "sparse+https://index.crates.io/",
    }


def requirement_matches(recorded: str, required: str) -> bool:
    if recorded == required:
        return True
    return required == f"^{recorded}" or recorded == f"^{required}"


def check_third_party_notice(package: dict, errors: list[str]) -> None:
    """Hook for third-party notices of ported code (none is expected yet)."""
    crate_dir = Path(package["manifest_path"]).parent
    src = crate_dir / "src"
    ported = False
    if src.is_dir():
        for path in sorted(src.rglob("*.rs")):
            try:
                if "SPDX-License-Identifier: BSD-3-Clause" in path.read_text(encoding="utf-8"):
                    ported = True
                    break
            except (OSError, UnicodeDecodeError):
                continue
    if not ported:
        return
    notices = [
        name
        for name in ("NOTICE", "THIRD-PARTY")
        if (crate_dir / name).is_file() and (crate_dir / name).read_text(encoding="utf-8").strip()
    ]
    if not notices:
        errors.append(f"{package['name']}: ported code needs a NOTICE or THIRD-PARTY file")
    license_text = package.get("license") or ""
    if "BSD-3-Clause" not in license_text and not package.get("license_file"):
        errors.append(f"{package['name']}: ported code requires BSD-3-Clause in the crate license")


def check(root: Path) -> tuple[list[str], int, int, int]:
    errors: list[str] = []
    architecture = (root / "docs" / "architecture.md").read_text(encoding="utf-8")
    edges, external_projects = parse_architecture(architecture)
    crate_names = set(edges)

    with (root / "Cargo.toml").open("rb") as handle:
        manifest = tomllib.load(handle)
    recorded_raw = manifest.get("workspace", {}).get("dependencies", {})
    recorded = {name: normalize_recorded(value) for name, value in recorded_raw.items()}

    for name in sorted(recorded):
        record = recorded[name]
        if name in FORBIDDEN_EXTERNAL:
            errors.append(f"[workspace.dependencies] forbidden dependency {name}")
            continue
        if not external_allowed(name, external_projects):
            errors.append(f"[workspace.dependencies] {name} is not allowed by docs/architecture.md External list")
        if record[0] == "invalid":
            errors.append(f"[workspace.dependencies] {name}: unsupported dependency specification {record[1]}")
        elif record[0] == "version" and record[2]:
            errors.append(f"[workspace.dependencies] {name}: non-crates.io registry {record[2]}")
        elif record[0] == "git" and not record[2]:
            errors.append(f"[workspace.dependencies] {name}: git dependency needs a rev")

    command = [
        "cargo",
        "metadata",
        "--format-version",
        "1",
        "--no-deps",
        "--manifest-path",
        str(root / "Cargo.toml"),
    ]
    result = subprocess.run(command, capture_output=True, text=True, cwd=root)
    if result.returncode != 0:
        raise RuntimeError(f"cargo metadata failed:\n{result.stderr}")
    metadata = json.loads(result.stdout)
    packages = metadata["packages"]

    package_names = {package["name"] for package in packages}
    package_dirs = {
        package["name"]: Path(package["manifest_path"]).parent.resolve() for package in packages
    }
    for name in sorted(crate_names - package_names):
        errors.append(f"workspace: crate {name} from docs/architecture.md is not a workspace package")
    for name in sorted(package_names - crate_names):
        errors.append(f"workspace: package {name} is not in docs/architecture.md")

    external_edges = 0
    forbidden_edges = 0
    for package in sorted(packages, key=lambda item: item["name"]):
        package_name = package["name"]
        if not (package.get("license") or package.get("license_file")):
            errors.append(f"{package_name}: missing license (set license or license-file)")
        check_third_party_notice(package, errors)

        for dependency in package.get("dependencies", []):
            dep_name = dependency["name"]
            if dep_name in FORBIDDEN_EXTERNAL:
                forbidden_edges += 1
                errors.append(f"{package_name}: forbidden dependency {dep_name}")
                continue
            if dep_name in crate_names:
                if dep_name not in edges.get(package_name, set()):
                    errors.append(
                        f"{package_name}: dependency {dep_name} is not allowed by docs/architecture.md"
                    )
                dep_path = dependency.get("path")
                expected_dir = package_dirs.get(dep_name)
                if (
                    dependency.get("source") is not None
                    or dep_path is None
                    or expected_dir is None
                    or Path(dep_path).resolve() != expected_dir
                ):
                    errors.append(
                        f"{package_name}: dependency {dep_name} must be a path dependency on the workspace crate"
                    )
                continue
            external_edges += 1
            if not external_allowed(dep_name, external_projects):
                errors.append(
                    f"{package_name}: external dependency {dep_name} is not allowed by docs/architecture.md"
                )
                continue
            if dep_name not in recorded:
                errors.append(
                    f"{package_name}: external dependency {dep_name} is not recorded in [workspace.dependencies]"
                )
                continue
            record = recorded[dep_name]
            source = dependency.get("source") or ""
            required = dependency.get("req") or ""
            if record[0] == "version":
                if not is_crates_io_source(source):
                    errors.append(
                        f"{package_name}: dependency {dep_name} must come from crates.io "
                        f"(recorded version {record[1]}), source is {source!r}"
                    )
                elif not requirement_matches(record[1], required):
                    errors.append(
                        f"{package_name}: dependency {dep_name} requires {required}, "
                        f"recorded version is {record[1]}"
                    )
            elif record[0] == "git":
                expected_source = f"git+{record[1]}?rev={record[2]}" if record[2] else f"git+{record[1]}"
                if source != expected_source:
                    errors.append(
                        f"{package_name}: dependency {dep_name} has source {source!r}, "
                        f"expected {expected_source!r}"
                    )

    return errors, len(packages), external_edges, forbidden_edges


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="workspace root (default: repository root)",
    )
    args = parser.parse_args(argv)
    try:
        errors, n_crates, n_external, n_forbidden = check(args.root.resolve())
    except (OSError, ValueError, RuntimeError, tomllib.TOMLDecodeError) as error:
        print(f"check-deps: {error}", file=sys.stderr)
        return 2
    if errors:
        for error in errors:
            print(f"check-deps: {error}", file=sys.stderr)
        return 1
    print(
        f"check-deps: ok: {n_crates} crates, {n_external} external dependencies, "
        f"{n_forbidden} forbidden dependencies"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
