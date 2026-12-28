#!/usr/bin/env python3
"""Install a released Quantum ESPRESSO as a binary package from conda-forge.

Only the binary package is installed; Quantum ESPRESSO source is never
downloaded or read.  The version, channel, package build and command are
written to PREFIX/qe-install-manifest.txt.

Usage:
  python3 scripts/install-qe.py --prefix DIR [--version 7.6] [--mamba EXE]
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
QE_PACKAGE = "qe"
QE_VERSION = "7.6"
QE_CHANNEL = "conda-forge"


class InstallError(Exception):
    """A package install or manifest error."""


def find_mamba(explicit: Path | None) -> Path:
    if explicit is not None:
        return explicit
    for name in ("micromamba", "mamba", "conda"):
        found = shutil.which(name)
        if found:
            return Path(found)
    raise InstallError("no micromamba, mamba or conda found on PATH; pass --mamba")


def outside_repo(path: Path, label: str) -> Path:
    resolved = path.resolve()
    if resolved.is_relative_to(REPO_ROOT):
        raise InstallError(f"{label} {resolved} is inside the repository {REPO_ROOT}")
    return resolved


def package_metadata(prefix: Path) -> dict | None:
    meta = prefix / "conda-meta"
    if not meta.is_dir():
        return None
    for path in sorted(meta.glob(f"{QE_PACKAGE}-*.json")):
        try:
            entry = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if entry.get("name") == QE_PACKAGE:
            return entry
    return None


def write_manifest(prefix: Path, version: str, command: list[str], metadata: dict | None) -> Path:
    lines = [
        "Quantum ESPRESSO install manifest",
        f"package: {QE_PACKAGE}",
        f"requested_version: {version}",
        f"channel: {QE_CHANNEL}",
        f"installed_utc: {dt.datetime.now(dt.timezone.utc).isoformat()}",
        f"host: {socket.gethostname()} ({platform.platform()})",
        f"prefix: {prefix}",
        f"command: {' '.join(command)}",
        f"pw_x: {prefix / 'bin' / 'pw.x'}",
    ]
    if metadata:
        for key in ("name", "version", "build", "channel", "url", "fn", "sha256", "md5"):
            if key in metadata:
                lines.append(f"package_{key}: {metadata[key]}")
    manifest = prefix / "qe-install-manifest.txt"
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return manifest


def install(args: argparse.Namespace) -> int:
    prefix = outside_repo(args.prefix, "install prefix")
    version = args.version
    metadata = package_metadata(prefix)
    pw_x = prefix / "bin" / "pw.x"
    if pw_x.is_file() and metadata is not None and str(metadata.get("version")) == version:
        command = ["(existing installation, no command run)"]
    else:
        mamba = find_mamba(args.mamba)
        command = [
            str(mamba),
            "create",
            "-y",
            "-p",
            str(prefix),
            "-c",
            QE_CHANNEL,
            "--override-channels",
            f"{QE_PACKAGE}={version}",
        ]
        print("+", " ".join(command), flush=True)
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode != 0:
            detail = result.stderr.strip() or result.stdout.strip()
            raise InstallError(f"command failed ({result.returncode}): {' '.join(command)}\n{detail}")
        metadata = package_metadata(prefix)
    if not pw_x.is_file():
        raise InstallError(f"pw.x was not installed at {pw_x}")
    if metadata is None:
        raise InstallError(f"no conda package metadata for {QE_PACKAGE} in {prefix / 'conda-meta'}")
    manifest = write_manifest(prefix, version, command, metadata)
    print(f"qe-install: ok: {pw_x} (version {metadata.get('version')}, build {metadata.get('build')})")
    print(f"qe-install: manifest: {manifest}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prefix",
        type=Path,
        default=Path.home() / ".cache" / "tenro" / "reference" / "qe",
        help="installation prefix (default: %(default)s)",
    )
    parser.add_argument("--version", default=QE_VERSION, help=f"conda-forge version (default: {QE_VERSION})")
    parser.add_argument("--mamba", type=Path, help="micromamba, mamba or conda executable")
    args = parser.parse_args(argv)
    try:
        return install(args)
    except (InstallError, OSError) as error:
        print(f"qe-install: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
