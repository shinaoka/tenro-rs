#!/usr/bin/env python3
"""Build the SIRIUS reference component driver out of tree.

The driver source is scripts/reference/; the build directory and all build
products live outside the repository.  SIRIUS itself is built by
scripts/build-sirius.py at the pinned commit when the install prefix is not
already present.

Usage:
  python3 scripts/build-sirius-driver.py [--root DIR] [--sirius-prefix PREFIX]
      [--deps-prefix ENV] [--build-dir DIR] [--jobs N]
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SOURCE_DIR = REPO_ROOT / "scripts" / "reference"


class DriverBuildError(Exception):
    """A configure or build error."""


def load_build_sirius():
    path = Path(__file__).with_name("build-sirius.py")
    spec = importlib.util.spec_from_file_location("tenro_build_sirius", path)
    if spec is None or spec.loader is None:
        raise DriverBuildError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def outside_repo(path: Path, label: str) -> Path:
    resolved = path.resolve()
    if resolved.is_relative_to(REPO_ROOT):
        raise DriverBuildError(f"{label} {resolved} is inside the repository {REPO_ROOT}")
    return resolved


def run(command: list[str], *, env: dict[str, str], cwd: Path | None = None) -> None:
    result = subprocess.run(command, cwd=cwd, env=env, capture_output=True, text=True)
    if result.returncode != 0:
        detail = result.stderr.strip() or result.stdout.strip()
        raise DriverBuildError(f"command failed ({result.returncode}): {' '.join(command)}\n{detail}")


def build(args: argparse.Namespace) -> int:
    build_sirius = load_build_sirius()
    root = outside_repo(args.root, "build root")
    deps_prefix = None
    if args.deps_prefix is not None:
        deps_prefix = outside_repo(args.deps_prefix, "dependency prefix")
    if args.sirius_prefix is not None:
        prefix = outside_repo(args.sirius_prefix, "SIRIUS prefix")
    else:
        prefix = outside_repo(root / "install", "SIRIUS install prefix")
        if not (prefix / "lib" / "cmake" / "sirius_cxx" / "sirius_cxxConfig.cmake").is_file():
            sirius_args = ["--root", str(root), "--jobs", str(args.jobs)]
            if deps_prefix is not None:
                sirius_args += ["--deps-prefix", str(deps_prefix)]
            if build_sirius.main(sirius_args) != 0:
                raise DriverBuildError("building SIRIUS failed")
    if not (prefix / "lib" / "cmake" / "sirius_cxx" / "sirius_cxxConfig.cmake").is_file():
        raise DriverBuildError(f"SIRIUS C++ install not found at {prefix}")

    build_dir = (
        outside_repo(args.build_dir, "driver build directory")
        if args.build_dir is not None
        else outside_repo(root / "driver-build", "driver build directory")
    )
    build_dir.mkdir(parents=True, exist_ok=True)

    env, compiler_info = build_sirius.dependency_environment(deps_prefix)
    prefix_paths = [str(prefix)]
    if deps_prefix is not None:
        prefix_paths.append(str(deps_prefix))
    elif env.get("CMAKE_PREFIX_PATH"):
        prefix_paths.extend(env["CMAKE_PREFIX_PATH"].split(os.pathsep))
    configure = [
        "cmake",
        "-S",
        str(SOURCE_DIR),
        "-B",
        str(build_dir),
        "-DCMAKE_BUILD_TYPE=Release",
        f"-DCMAKE_PREFIX_PATH={';'.join(prefix_paths)}",
    ]
    if shutil.which("ninja", path=env.get("PATH")):
        configure += ["-G", "Ninja"]
    if compiler_info.get("CXX"):
        configure.append(f"-DCMAKE_CXX_COMPILER={compiler_info['CXX']}")
    print("+", " ".join(configure), flush=True)
    run(configure, env=env)
    build_command = ["cmake", "--build", str(build_dir), "--parallel", str(args.jobs)]
    print("+", " ".join(build_command), flush=True)
    run(build_command, env=env)
    executable = build_dir / "tenro-sirius-reference"
    if not executable.is_file():
        raise DriverBuildError(f"driver executable was not created: {executable}")
    print(f"sirius-driver: ok: {executable}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path.home() / ".cache" / "tenro" / "reference" / "sirius",
        help="SIRIUS build root holding src/, build/ and install/ (default: %(default)s)",
    )
    parser.add_argument("--sirius-prefix", type=Path, help="existing SIRIUS install prefix")
    parser.add_argument(
        "--deps-prefix",
        type=Path,
        help="conda/micromamba environment with the SIRIUS dependencies",
    )
    parser.add_argument("--build-dir", type=Path, help="driver build directory outside the repository")
    parser.add_argument("--jobs", type=int, default=4, help="parallel build jobs (default: 4)")
    args = parser.parse_args(argv)
    try:
        return build(args)
    except (DriverBuildError, OSError) as error:
        print(f"sirius-driver: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
