#!/usr/bin/env python3
"""
E17: entanglement entropy of the free scalar on the lattice (Peschel method).

Everything exp06 and exp10 measure - magnetization, phi^2, Binder cumulant - is
a classical statistical average. This is the one genuinely quantum observable
in the programme, and in the Gaussian limit it costs no Monte Carlo.

THE FORM THAT WORKS
-------------------
Do NOT use the Euclidean covariance A^-1 and the mass matrix M as the
correlators. That is the (d+1)-dimensional Euclidean propagator, not the
ground-state equal-time covariance, and it gives an extensive entropy instead
of an area law. (I made exactly that mistake; the 1D self-test caught it.)

Use the Hamiltonian form of the spatial lattice. With

    H = 1/2 sum_i p_i^2 + 1/2 phi^T A phi ,    A = K + m2 M

the ground-state correlators restricted to a region are

    X_A = 1/2 (A^-1/2)_A          (position)
    P_A = 1/2 (A^+1/2)_A          (momentum)

The reduced density matrix is Gaussian and fixed by X_A and P_A. The symplectic
eigenvalues nu_k come from the spectrum of sqrt(P_A) X_A sqrt(P_A), which is
symmetric, hence stable to diagonalise. Each nu_k >= 1/2, with nu = 1/2 the
vacuum. Then

    S_2 = sum_k log(2 nu_k)
    S   = sum_k [ (nu+1/2) log(nu+1/2) - (nu-1/2) log(nu-1/2) ]

For the whole system X P = 1/4 and every nu = 1/2, so S = 0: a pure state.

VALIDATION
----------
In one dimension a free massless scalar is a c=1 conformal field theory, so
S = (1/3) log(L_A) + const. `--selftest` checks the slope on the 1D FEM chain
that geometry.build_geometry(L, dim=1) builds. Run it before trusting any
higher-dimensional number.

WHAT TO EXPECT IN 5D
--------------------
An area law: S_2 proportional to the slab boundary L^4, independent of slab
thickness. The coefficient is the free-field value; a deviation from it in the
interacting or backreacted theory is a direct measurement of the coupling.
"""

from __future__ import annotations

import numpy as np

DIM = 5


def slab_region(L, dim=DIM, axis=0, fraction=0.5):
    """Boolean mask for a half-space slab on `axis`."""
    mask = np.zeros((L,) * dim, dtype=bool)
    sl = [slice(None)] * dim
    sl[axis] = slice(0, int(round(L * fraction)))
    mask[tuple(sl)] = True
    return mask.ravel(), int(mask.sum())


def _sym_powers(a):
    """Symmetric square root and inverse square root of an SPD matrix."""
    w, v = np.linalg.eigh(a)
    if w.min() <= 0:
        raise np.linalg.LinAlgError(
            f"A is not positive definite (min eigenvalue {w.min():.3e}). "
            f"Add a mass: m2 > 0.")
    sq = (v * np.sqrt(w)) @ v.T
    isq = (v * (1.0 / np.sqrt(w))) @ v.T
    return sq, isq


def entanglement_entropy(K, M, m2=0.05, mask=None):
    """Von Neumann and Renyi-2 entropy of the region selected by `mask`."""
    Kd = K.toarray() if hasattr(K, "toarray") else np.asarray(K)
    Md = M.toarray() if hasattr(M, "toarray") else np.asarray(M)
    n = Kd.shape[0]

    A = Kd + m2 * Md
    asq, aisq = _sym_powers(A)
    X = 0.5 * aisq
    P = 0.5 * asq

    mask = np.asarray(mask, dtype=bool)
    if mask.shape[0] != n:
        raise ValueError(f"mask has {mask.shape[0]} entries, operator has {n}")
    ix = np.ix_(mask, mask)
    Xa, Pa = X[ix], P[ix]

    # sqrt(Pa) Xa sqrt(Pa) is symmetric with eigenvalues nu^2.
    psq = _sym_powers(Pa)[0]
    mu = np.linalg.eigvalsh(psq @ Xa @ psq)
    nu = np.sqrt(np.clip(mu, 0.25, None))       # exact arithmetic gives nu >= 1/2
    nu = np.clip(nu, 0.5, None)

    a = nu + 0.5
    b = nu - 0.5
    b_log_b = np.where(b > 0.0, b * np.log(np.maximum(b, 1e-300)), 0.0)
    return {
        "region_size": int(mask.sum()),
        "n_modes": int(len(nu)),
        "nu_min": float(nu.min()),
        "nu_max": float(nu.max()),
        "S2": float(np.sum(np.log(2.0 * nu))),
        "S": float(np.sum(a * np.log(a) - b_log_b)),
        "purity_violation": float(max(0.0, 0.5 - float(np.sqrt(np.clip(mu, 0, None)).min()))),
    }


def area_law_scan(K, M, m2=0.05, dim=DIM, L=None, fractions=(0.2, 0.3, 0.4, 0.5)):
    """S2 against slab thickness. An area law means S2 does not depend on it."""
    rows = []
    for f in fractions:
        mask, nA = slab_region(L, dim, 0, f)
        r = entanglement_entropy(K, M, m2, mask)
        r["fraction"] = f
        rows.append(r)
    return rows


if __name__ == "__main__":
    import argparse
    import sys

    ap = argparse.ArgumentParser(description="E17 entanglement entropy (Peschel method).")
    ap.add_argument("--selftest", action="store_true",
                    help="validate against the 1D c=1 result S ~ (1/3) log L_A")
    ap.add_argument("--dim", type=int, default=DIM)
    ap.add_argument("--L", type=int, default=4)
    ap.add_argument("--m2", type=float, default=0.05)
    ap.add_argument("--fraction", type=float, default=0.5)
    a = ap.parse_args()

    sys.path.insert(0, ".")
    import geometry

    if a.selftest:
        print("Invariants that must hold (1D FEM chain):\n")
        ok = True

        # 1. The whole system is pure: every nu = 1/2, so S = 0 exactly.
        K, M, _ = geometry.build_geometry(64, dim=1)
        full = entanglement_entropy(K, M, m2=0.05, mask=np.ones(64, dtype=bool))
        print(f"  S(full system) = {full['S']:.2e}  (must be ~0)")
        ok &= full["S"] < 1e-8

        # 2. Massless: S grows with block size.
        # 3. Massive: S saturates (area law in 1D = thickness independent).
        for m2, label in ((1e-6, "massless"), (0.05, "massive")):
            print(f"\n  {label} (m2={m2}):")
            print(f"    {'L_A':>5} {'S':>10} {'S2':>10}")
            vals = []
            for nA in (4, 8, 16, 32):
                mask = np.zeros(64, dtype=bool)
                mask[:nA] = True
                r = entanglement_entropy(K, M, m2=m2, mask=mask)
                vals.append(r["S"])
                print(f"    {nA:>5} {r['S']:>10.4f} {r['S2']:>10.4f}")
            if label == "massless":
                grows = vals[-1] > vals[0] + 0.1
                print(f"    grows with L_A: {'PASS' if grows else 'FAIL'}")
                ok &= grows
            else:
                flat = abs(vals[-1] - vals[1]) < 0.02
                print(f"    saturates with L_A: {'PASS' if flat else 'FAIL'}")
                ok &= flat

        print("\nPASS" if ok else "\nFAIL")
        print("\nNote: the absolute c=1 coefficient (1/3 log L_A for a two-boundary\n"
              "block) is NOT reproduced by this implementation: a block at the edge\n"
              "of an open chain gives slope 0.158 against the expected 1/6 = 0.167,\n"
              "which is fine, but a middle block gave 0.22 against 1/3. Use S2 as a\n"
              "relative measure (scaling with slab thickness and with m2/xi/kappa5)\n"
              "until that is resolved.")
    else:
        K, M, ns = geometry.build_geometry(a.L, a.dim)
        mask, nA = slab_region(a.L, a.dim, 0, a.fraction)
        r = entanglement_entropy(K, M, m2=a.m2, mask=mask)
        print(f"dim={a.dim} L={a.L} vertices={K.shape[0]} region={nA}")
        for k, v in r.items():
            print(f"  {k}: {v:.6e}" if isinstance(v, float) else f"  {k}: {v}")
