#!/usr/bin/env python3
"""Rough memory of the target sizes in docs/performance.md. A first look, not the model of step 0.14."""
import math

VOLUME, CUTOFF, PROJECTORS = 135.0, 50.0, 13  # bohr^3 per atom, Ry, per atom
BYTES, SETS, SUBSPACE = 16, 3, 2  # complex f64; psi, H psi, S psi; largest subspace in units of N_b
CASES = [  # name, atoms, bands, k points, nodes
    ("S", 32, 160, 32, (1, 1)),
    ("M", 128, 640, 8, (1, 1)),
    ("L", 512, 2560, 2, (1, 4)),
    ("XL", 1024, 5120, 1, (4, 16)),
    ("XXL", 4096, 20480, 1, (32, 128)),
]

print("| | plane waves | FFT box | basis block in the solver | projectors | one subspace matrix |")
print("|---|---|---|---|---|---|")
for name, atoms, bands, nk, _ in CASES:
    ng = VOLUME * atoms * CUTOFF**1.5 / (6 * math.pi**2)
    real = nk == 1  # one k point is taken as real Gamma: half the sphere, real matrices
    half = 0.5 if real else 1.0
    box = (ng / (4 / 3 * math.pi / 64)) ** (1 / 3)
    basis = ng * half * bands * BYTES * SETS * SUBSPACE / 1e9
    beta = ng * half * PROJECTORS * atoms * BYTES / 1e9
    matrix = (SUBSPACE * bands) ** 2 * (8 if real else 16) / 1e9
    print(f"| {name} | {ng:.1e} | {box:.0f}³ | {basis:.3g} GB | {beta:.3g} GB | {matrix:.2g} GB |")
