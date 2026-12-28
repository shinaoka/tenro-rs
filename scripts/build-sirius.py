#!/usr/bin/env python3
"""Build SIRIUS at the pinned commit out of tree and record how it was built.

The source, build directory and installation prefix are outside the repository.
Dependencies can come from a conda/micromamba prefix (--deps-prefix), in which
case the compiler wrappers and CMAKE_PREFIX_PATH from that prefix are used.

Usage:
  python3 scripts/build-sirius.py --root DIR [--deps-prefix ENV] [--jobs N]

The build manifest is written to PREFIX/sirius-build-manifest.txt.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SIRIUS_REPO = "https://github.com/electronic-structure/SIRIUS.git"
SIRIUS_COMMIT = "035af6f177f761aa2eb9fdb94b30921f9c0a6b2e"

CMAKE_OPTIONS = [
    "-DCMAKE_BUILD_TYPE=Release",
    "-DSIRIUS_CREATE_FORTRAN_BINDINGS=OFF",
    "-DSIRIUS_USE_PUGIXML=ON",
    "-DSIRIUS_USE_MEMORY_POOL=OFF",
    "-DSIRIUS_USE_SCALAPACK=OFF",
    # AUTO enables the single-precision instantiation when SpFFT provides it;
    # at this commit it does not compile with GCC 15, and step 0.5 needs fp64.
    "-DSIRIUS_USE_FP32=OFF",
    "-DSIRIUS_BUILD_APPS=ON",
    "-DBUILD_TESTING=OFF",
    "-DSIRIUS_USE_OPENMP=ON",
]

CACHE_KEY_RE = re.compile(
    r"^(CMAKE_BUILD_TYPE|CMAKE_INSTALL_PREFIX|CMAKE_PREFIX_PATH|"
    r"CMAKE_C_COMPILER|CMAKE_CXX_COMPILER|MPI_|GSL_|Libxc_|Spglib_|HDF5_|"
    r"SpFFT_|SPLA_|costa_|fmt_|pugixml_|BLAS_|LAPACK_|OpenMP_|SIRIUS_)"
)


class BuildError(Exception):
    """A clone, configure, build or manifest error."""


def run(command: list[str], *, cwd: Path | None = None, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(command, cwd=cwd, env=env, capture_output=True, text=True)
    if result.returncode != 0:
        detail = result.stderr.strip() or result.stdout.strip()
        raise BuildError(f"command failed ({result.returncode}): {' '.join(command)}\n{detail}")
    return result


def outside_repo(path: Path, label: str) -> Path:
    resolved = path.resolve()
    if resolved.is_relative_to(REPO_ROOT):
        raise BuildError(f"{label} {resolved} is inside the repository {REPO_ROOT}")
    return resolved


def tool_version(command: list[str], env: dict[str, str]) -> str:
    try:
        result = subprocess.run(command, env=env, capture_output=True, text=True)
    except OSError as error:
        return f"not available ({error})"
    text = (result.stdout or result.stderr).strip()
    return text.splitlines()[0] if text else f"exit {result.returncode}"


def dependency_environment(deps_prefix: Path | None) -> tuple[dict[str, str], dict[str, str]]:
    env = os.environ.copy()
    info: dict[str, str] = {}
    if deps_prefix is None:
        cc = env.get("CC") or shutil.which("gcc") or ""
        cxx = env.get("CXX") or shutil.which("g++") or ""
        if cc:
            env["CC"] = cc
        if cxx:
            env["CXX"] = cxx
        info["CC"] = cc
        info["CXX"] = cxx
        return env, info

    prefix = outside_repo(deps_prefix, "dependency prefix")
    bin_dir = prefix / "bin"
    env["PATH"] = str(bin_dir) + os.pathsep + env.get("PATH", "")
    existing_prefix = env.get("CMAKE_PREFIX_PATH", "")
    env["CMAKE_PREFIX_PATH"] = str(prefix) + (os.pathsep + existing_prefix if existing_prefix else "")
    candidates = {
        "CC": [bin_dir / "x86_64-conda-linux-gnu-gcc", bin_dir / "gcc"],
        "CXX": [bin_dir / "x86_64-conda-linux-gnu-g++", bin_dir / "g++"],
    }
    for name, paths in candidates.items():
        found = next((path for path in paths if path.is_file()), None)
        if found is not None:
            env[name] = str(found)
        elif name not in env:
            resolved = shutil.which(name.lower(), path=env["PATH"])
            if resolved:
                env[name] = resolved
        info[name] = env.get(name, "")
    info["CMAKE_PREFIX_PATH"] = env["CMAKE_PREFIX_PATH"]
    return env, info


def ensure_source(src: Path, env: dict[str, str]) -> None:
    if not (src / ".git").is_dir():
        if src.exists() and any(src.iterdir()):
            raise BuildError(f"source directory {src} is not a SIRIUS git checkout")
        src.parent.mkdir(parents=True, exist_ok=True)
        run(["git", "clone", "--filter=blob:none", SIRIUS_REPO, str(src)], env=env)
    head = run(["git", "-C", str(src), "rev-parse", "HEAD"], env=env).stdout.strip()
    if head != SIRIUS_COMMIT:
        run(["git", "-C", str(src), "fetch", "--depth=1", "origin", SIRIUS_COMMIT], env=env)
        run(["git", "-C", str(src), "checkout", "--detach", SIRIUS_COMMIT], env=env)
        head = run(["git", "-C", str(src), "rev-parse", "HEAD"], env=env).stdout.strip()
    if head != SIRIUS_COMMIT:
        raise BuildError(f"SIRIUS checkout is at {head}, expected {SIRIUS_COMMIT}")


def conda_packages(deps_prefix: Path | None) -> list[str]:
    if deps_prefix is None:
        return []
    meta = deps_prefix / "conda-meta"
    if not meta.is_dir():
        return []
    packages: list[str] = []
    for path in sorted(meta.glob("*.json")):
        try:
            entry = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        name = entry.get("name")
        version = entry.get("version")
        build = entry.get("build")
        if name and version:
            packages.append(f"{name} {version} {build or ''}".rstrip())
    return packages


def cmake_cache_entries(build_dir: Path) -> list[str]:
    cache = build_dir / "CMakeCache.txt"
    if not cache.is_file():
        return []
    entries: list[str] = []
    for line in cache.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("#") or "=" not in line:
            continue
        key = line.split("=", 1)[0].split(":", 1)[0]
        if CACHE_KEY_RE.match(key):
            entries.append(line)
    return entries


def write_manifest(
    *,
    prefix: Path,
    src: Path,
    build_dir: Path,
    deps_prefix: Path | None,
    env: dict[str, str],
    compiler_info: dict[str, str],
    options: list[str],
) -> Path:
    cxx = compiler_info.get("CXX") or "c++"
    cc = compiler_info.get("CC") or "cc"
    lines = [
        "SIRIUS build manifest",
        f"repository: {SIRIUS_REPO}",
        f"commit: {SIRIUS_COMMIT}",
        f"built_utc: {dt.datetime.now(dt.timezone.utc).isoformat()}",
        f"host: {socket.gethostname()} ({platform.platform()})",
        f"source_dir: {src}",
        f"build_dir: {build_dir}",
        f"install_prefix: {prefix}",
        f"dependency_prefix: {deps_prefix or '(system environment)'}",
        "",
        "compilers:",
        f"  CC: {compiler_info.get('CC', '')}",
        f"  CXX: {compiler_info.get('CXX', '')}",
        f"  CC version: {tool_version([cc, '--version'], env)}",
        f"  CXX version: {tool_version([cxx, '--version'], env)}",
        f"  cmake: {tool_version(['cmake', '--version'], env)}",
        f"  ninja: {tool_version(['ninja', '--version'], env)}",
        f"  mpirun: {tool_version(['mpirun', '--version'], env)}",
        f"  mpicxx: {tool_version(['mpicxx', '--version'], env)}",
        "",
        "cmake_options:",
        *[f"  {option}" for option in options],
    ]
    packages = conda_packages(deps_prefix)
    if packages:
        lines += ["", "conda_packages:"] + [f"  {package}" for package in packages]
    cache_entries = cmake_cache_entries(build_dir)
    if cache_entries:
        lines += ["", "cmake_cache:"] + [f"  {entry}" for entry in cache_entries]
    manifest = prefix / "sirius-build-manifest.txt"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return manifest


def build(args: argparse.Namespace) -> int:
    root = outside_repo(args.root, "build root")
    deps_prefix = Path(args.deps_prefix) if args.deps_prefix else None
    if deps_prefix is not None:
        deps_prefix = outside_repo(deps_prefix, "dependency prefix")
    src = outside_repo(args.src, "source directory") if args.src else root / "src"
    build_dir = outside_repo(args.build, "build directory") if args.build else root / "build"
    prefix = outside_repo(args.prefix, "install prefix") if args.prefix else root / "install"

    env, compiler_info = dependency_environment(deps_prefix)
    ensure_source(src, env)

    build_dir.mkdir(parents=True, exist_ok=True)
    options = list(CMAKE_OPTIONS)
    if deps_prefix is not None:
        options.append(f"-DCMAKE_PREFIX_PATH={deps_prefix}")
    options.append(f"-DCMAKE_INSTALL_PREFIX={prefix}")
    generator = ["-G", "Ninja"] if shutil.which("ninja", path=env.get("PATH")) else []
    configure = ["cmake", str(src), *generator, *options]
    print("+", " ".join(configure), flush=True)
    run(configure, cwd=build_dir, env=env)
    print(f"+ cmake --build {build_dir} --parallel {args.jobs}", flush=True)
    run(["cmake", "--build", str(build_dir), "--parallel", str(args.jobs)], env=env)
    print(f"+ cmake --install {build_dir}", flush=True)
    run(["cmake", "--install", str(build_dir)], env=env)

    manifest = write_manifest(
        prefix=prefix,
        src=src,
        build_dir=build_dir,
        deps_prefix=deps_prefix,
        env=env,
        compiler_info=compiler_info,
        options=options,
    )
    print(f"sirius-build: ok: {prefix / 'bin' / 'sirius.scf'}")
    print(f"sirius-build: manifest: {manifest}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path.home() / ".cache" / "tenro" / "reference" / "sirius",
        help="directory holding src/, build/ and install/ (default: %(default)s)",
    )
    parser.add_argument("--src", type=Path, help="source checkout (default: ROOT/src)")
    parser.add_argument("--build", type=Path, help="out-of-tree build directory (default: ROOT/build)")
    parser.add_argument("--prefix", type=Path, help="install prefix (default: ROOT/install)")
    parser.add_argument(
        "--deps-prefix",
        type=Path,
        help="conda/micromamba environment with the SIRIUS dependencies",
    )
    parser.add_argument("--jobs", type=int, default=4, help="parallel build jobs (default: 4)")
    args = parser.parse_args(argv)
    try:
        return build(args)
    except (BuildError, OSError) as error:
        print(f"sirius-build: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
