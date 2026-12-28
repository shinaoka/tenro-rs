#!/usr/bin/env python3
"""Regenerate the Wannier90 3.1.0 reference runs of tenro-rs (issue #10, D5).

The script defines the two fixed tight-binding cases (isolated 2 bands / 2
Wannier functions, entangled 3 bands / 2 Wannier functions), runs
`wannier90.x -pp`, writes `.mmn`, `.amn` and `.eig` from the links of the
generated `.nnkp`, runs the serial `wannier90.x`, and stores the outputs, the
parsed spreads/centres and the manifest.

Only the documented Wannier90 file formats are used. No Wannier90 source code
was read. The binary is expected to come from the conda-forge package
`wannier90=3.1.0` (for example `micromamba create -p <prefix> -c conda-forge
wannier90=3.1.0`); pass `--wannier90 <prefix>/bin/wannier90.x`.
"""

import argparse
import cmath
import hashlib
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys

EXPECTED_VERSION = "Wannier90: 3.1.0"
A = 5.0  # lattice constant in Angstrom
N = 4  # 4x4x4 Gamma-centred mesh
TAU = 2.0 * math.pi
B_SCALE = TAU / A  # |b_i| in Angstrom^-1

TAUS = [
    (0.50, 0.50, 0.50),
    (1.50, 1.00, 2.00),
    (2.50, 2.50, 2.50),
]
SIGMAS = [0.30, 0.45, 0.90]
PROJECTIONS = ["f=0.1,0.1,0.1:s", "f=0.3,0.2,0.4:s"]


def matmul(a, b):
    return [
        [sum(a[i][k] * b[k][j] for k in range(len(b))) for j in range(len(b[0]))]
        for i in range(len(a))
    ]


def transpose(a):
    return [[a[j][i] for j in range(len(a))] for i in range(len(a[0]))]


def rot2(theta):
    c, s = math.cos(theta), math.sin(theta)
    return [[c, -s], [s, c]]


def rot3(i, j, theta):
    c, s = math.cos(theta), math.sin(theta)
    m = [[1.0 if r == col else 0.0 for col in range(3)] for r in range(3)]
    m[i][i] = c
    m[j][j] = c
    m[i][j] = -s
    m[j][i] = s
    return m


def kpoints():
    return [
        (nx / N, ny / N, nz / N)
        for nx in range(N)
        for ny in range(N)
        for nz in range(N)
    ]


def write_win(path, case):
    n_band, n_wann = (2, 2) if case == "isolated" else (3, 2)
    lines = [
        f"num_wann = {n_wann}",
        f"num_bands = {n_band}",
        "begin unit_cell_cart",
        "ang",
        f"{A} 0.0 0.0",
        f"0.0 {A} 0.0",
        f"0.0 0.0 {A}",
        "end unit_cell_cart",
        f"mp_grid = {N} {N} {N}",
        "begin kpoints",
    ]
    for nx in range(N):
        for ny in range(N):
            for nz in range(N):
                lines.append(f"{nx / N:.10f} {ny / N:.10f} {nz / N:.10f}")
    lines += ["end kpoints", "begin projections"]
    lines += PROJECTIONS
    lines += ["end projections", "fermi_energy = 0.0", "write_hr = true", "write_xyz = true"]
    if case == "isolated":
        lines += ["conv_tol = 1e-10", "conv_window = 3", "num_iter = 1000"]
    else:
        lines += [
            "dis_win_min = -3.0",
            "dis_win_max = 3.0",
            "dis_froz_min = -2.5",
            "dis_froz_max = -1.5",
            "dis_mix_ratio = 0.5",
            "dis_conv_tol = 1e-10",
            "dis_conv_window = 3",
            "dis_num_iter = 1000",
            "conv_tol = 1e-10",
            "conv_window = 3",
            "num_iter = 1000",
        ]
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def parse_nnkp(path):
    text = open(path, encoding="utf-8").read().splitlines()
    kpts = []
    links = []
    i = 0
    while i < len(text):
        line = text[i].strip()
        if line == "begin kpoints":
            count = int(text[i + 1].split()[0])
            i += 2
            for _ in range(count):
                kpts.append(tuple(float(x) for x in text[i].split()[:3]))
                i += 1
            assert text[i].strip() == "end kpoints"
        elif line == "begin nnkpts":
            i += 2
            while text[i].strip() != "end nnkpts":
                fields = text[i].split()
                links.append(
                    (
                        int(fields[0]) - 1,
                        int(fields[1]) - 1,
                        (int(fields[2]), int(fields[3]), int(fields[4])),
                    )
                )
                i += 1
        i += 1
    return kpts, links


def gauges(case, kpts):
    matrices = []
    for k in kpts:
        nx, ny, nz = (round(k[0] * N), round(k[1] * N), round(k[2] * N))
        if case == "isolated":
            theta = (
                0.35 * math.sin(TAU * nx / N)
                + 0.25 * math.cos(TAU * ny / N)
                + 0.15 * math.sin(TAU * nz / N)
            )
            matrices.append(rot2(theta))
        else:
            alpha = 0.35 * math.sin(TAU * nx / N)
            beta = 0.25 * math.cos(TAU * ny / N)
            gamma = 0.20 * math.sin(TAU * nz / N)
            # Standard real Givens rotations R_ij in the i-j plane; product
            # in the written order R_12(alpha) R_23(beta) R_13(gamma).
            matrices.append(
                matmul(matmul(rot3(0, 1, alpha), rot3(1, 2, beta)), rot3(0, 2, gamma))
            )
    return matrices


def write_mmn(path, case, kpts, links, gauges_list):
    n_band = 2 if case == "isolated" else 3
    n_tau = 2 if case == "isolated" else 3
    lines = ["Generated by tenro D5 reference script", f"{n_band} {len(kpts)} 6"]
    for k, kp, g in links:
        lines.append(f"{k + 1} {kp + 1} {g[0]} {g[1]} {g[2]}")
        kf = kpts[k]
        kpf = kpts[kp]
        b = [B_SCALE * (kpf[axis] - kf[axis] + g[axis]) for axis in range(3)]
        b_sq = sum(value * value for value in b)
        diagonal = [[0j] * n_band for _ in range(n_band)]
        for band in range(n_tau):
            dot = sum(b[axis] * TAUS[band][axis] for axis in range(3))
            magnitude = math.exp(-0.5 * SIGMAS[band] ** 2 * b_sq)
            diagonal[band][band] = magnitude * cmath.exp(-1j * dot)
        overlap = matmul(matmul(transpose(gauges_list[k]), diagonal), gauges_list[kp])
        for col in range(n_band):
            for row in range(n_band):
                value = overlap[row][col]
                lines.append(f"{value.real:.17e} {value.imag:.17e}")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def write_amn(path, case, kpts, gauges_list):
    n_band, n_wann = (2, 2) if case == "isolated" else (3, 2)
    if case == "isolated":
        c_matrix = rot2(math.pi / 7)
    else:
        c_matrix = [[1.0, 0.0], [0.0, 1.0], [0.25, -0.25]]
    lines = ["Generated by tenro D5 reference script", f"{n_band} {len(kpts)} {n_wann}"]
    for index, _ in enumerate(kpts):
        a_matrix = matmul(transpose(gauges_list[index]), c_matrix)
        for projection in range(n_wann):
            for band in range(n_band):
                value = complex(a_matrix[band][projection])
                lines.append(
                    f"{band + 1} {projection + 1} {index + 1} "
                    f"{value.real:.17e} {value.imag:.17e}"
                )
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def write_eig(path, case, kpts):
    lines = []
    for index, k in enumerate(kpts):
        nx, ny, nz = (round(k[0] * N), round(k[1] * N), round(k[2] * N))
        kxa = TAU * nx / N
        kya = TAU * ny / N
        kza = TAU * nz / N
        if case == "isolated":
            eps = [-1.0 + 0.10 * math.cos(kxa), 1.0 + 0.10 * math.cos(kya)]
        else:
            eps = [
                -2.0 + 0.10 * math.cos(kxa),
                0.0 + 0.10 * math.cos(kya),
                2.0 + 0.10 * math.cos(kza),
            ]
        for band, value in enumerate(eps):
            lines.append(f"{band + 1} {index + 1} {value:.17e}")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def parse_wout(path, case):
    text = open(path, encoding="utf-8").read()
    final = text.split("Final State", 1)[1]
    center_matches = re.findall(
        r"WF centre and spread\s+(\d+)\s+\(\s*([-0-9.]+),\s*([-0-9.]+),\s*([-0-9.]+)\s*\)",
        final,
    )
    centers = []
    for index, x, y, z in sorted(center_matches, key=lambda item: int(item[0])):
        if int(index) == len(centers) + 1:
            centers.append([float(x), float(y), float(z)])

    def omega(label):
        match = re.search(rf"Omega {label}\s*=\s*([-0-9.Ee+]+)", final)
        if not match:
            raise RuntimeError(f"cannot find Omega {label} in {path}")
        return float(match.group(1))

    dis_iterations = None
    if case == "entangled":
        dis_lines = re.findall(r"^\s*(\d+)\s+[-0-9.]+\s+[-0-9.]+\s+[-0-9.E+]+\s+[-0-9.]+\s+<-- DIS", text, re.M)
        if not dis_lines:
            raise RuntimeError(f"cannot find disentanglement iterations in {path}")
        dis_iterations = int(dis_lines[-1])
    localization_iterations = int(re.findall(r"Cycle:\s+(\d+)", text)[-1])
    wannierised = "Wannierisation convergence criteria satisfied" in text
    disentangled = "Disentanglement convergence criteria satisfied" in text
    converged = wannierised and (case == "isolated" or disentangled)
    return {
        "case": case,
        "converged": converged,
        "wannierisation_converged": wannierised,
        "disentanglement_converged": None if case == "isolated" else disentangled,
        "iterations": localization_iterations,
        "disentanglement_iterations": dis_iterations,
        "omega_i": omega("I"),
        "omega_d": omega("D"),
        "omega_od": omega("OD"),
        "omega_total": omega("Total"),
        "centers_angstrom": centers,
    }


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 16), b""):
            digest.update(block)
    return digest.hexdigest()


def run_case(case, case_dir, wannier90):
    if os.path.isdir(case_dir):
        shutil.rmtree(case_dir)
    os.makedirs(case_dir)
    seed = os.path.join(case_dir, "seed")
    write_win(seed + ".win", case)
    env = dict(os.environ)
    prefix_lib = os.path.join(os.path.dirname(os.path.dirname(wannier90)), "lib")
    if os.path.isdir(prefix_lib):
        env["LD_LIBRARY_PATH"] = prefix_lib + (
            ":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else ""
        )
    commands = [
        ["wannier90.x", "-pp", "seed"],
        ["wannier90.x", "seed"],
    ]
    executable = [[wannier90, "-pp", "seed"], [wannier90, "seed"]]
    result = subprocess.run(executable[0], cwd=case_dir, env=env, capture_output=True, text=True)
    if result.returncode != 0:
        sys.stderr.write(result.stdout + result.stderr)
        raise SystemExit(f"{case}: -pp failed with {result.returncode}")
    kpts, links = parse_nnkp(seed + ".nnkp")
    if len(kpts) != N * N * N or len(links) != N * N * N * 6:
        raise SystemExit(f"{case}: unexpected nnkp shape {len(kpts)} {len(links)}")
    gauges_list = gauges(case, kpts)
    write_mmn(seed + ".mmn", case, kpts, links, gauges_list)
    write_amn(seed + ".amn", case, kpts, gauges_list)
    write_eig(seed + ".eig", case, kpts)
    result = subprocess.run(executable[1], cwd=case_dir, env=env, capture_output=True, text=True)
    if result.returncode != 0:
        sys.stderr.write(result.stdout + result.stderr)
        raise SystemExit(f"{case}: wannier90 failed with {result.returncode}")
    spreads = parse_wout(seed + ".wout", case)
    with open(os.path.join(case_dir, "spreads.json"), "w", encoding="utf-8") as handle:
        json.dump(spreads, handle, indent=2)
        handle.write("\n")
    files = {}
    for name in sorted(os.listdir(case_dir)):
        files[name] = sha256(os.path.join(case_dir, name))
    if "seed.werr" not in files:
        note = "seed.werr is not produced by Wannier90 3.1.0 on a successful run"
    else:
        note = None
    return {
        "commands": [" ".join(command) for command in commands],
        "files": files,
        "werr_note": note,
        "spreads": spreads,
    }


def conda_package(binary):
    prefix = os.path.dirname(os.path.dirname(binary))
    meta_dir = os.path.join(prefix, "conda-meta")
    if not os.path.isdir(meta_dir):
        return None
    for name in sorted(os.listdir(meta_dir)):
        if name.startswith("wannier90-") and name.endswith(".json"):
            with open(os.path.join(meta_dir, name), encoding="utf-8") as handle:
                record = json.load(handle)
            channel = record.get("channel", "").rstrip("/")
            channel_name = channel.split("/")[-2] if "/" in channel else channel
            return (
                f"{channel_name} binary package "
                f"{record['name']}-{record['version']}-{record['build']} "
                f"(micromamba create -p <slot>/w90-3.1.0 -c {channel_name} "
                f"wannier90={record['version']})"
            )
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--wannier90",
        default=os.environ.get("WANNIER90", "wannier90.x"),
        help="path to the Wannier90 3.1.0 wannier90.x binary",
    )
    parser.add_argument(
        "--output-dir",
        default=os.path.dirname(os.path.abspath(__file__)),
        help="directory that receives isolated/, entangled/ and manifest.json",
    )
    args = parser.parse_args()
    binary = os.path.abspath(args.wannier90)
    version = subprocess.run(
        [binary, "-v"], capture_output=True, text=True, check=True
    ).stdout.strip()
    if version != EXPECTED_VERSION:
        raise SystemExit(f"expected {EXPECTED_VERSION!r}, got {version!r}")
    package = conda_package(binary)
    if package is None:
        package = "binary from an unrecorded package"
    obtained = f"{package}; no Wannier90 source was downloaded or read"
    cases = {}
    for case in ("isolated", "entangled"):
        cases[case] = run_case(case, os.path.join(args.output_dir, case), binary)
    manifest = {
        "program": "Wannier90",
        "version": version,
        "obtained": obtained,
        "binary_sha256": sha256(binary),
        "host": {
            "hostname": platform.node(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
        },
        "cases": cases,
    }
    with open(os.path.join(args.output_dir, "manifest.json"), "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
        handle.write("\n")


if __name__ == "__main__":
    main()
