#!/usr/bin/env python3
"""
Coloured (vectorised) Metropolis for the 5D Freudenthal lattice.

WHY
---
The serial sampler costs ~140 microseconds per site, almost all of it Python
loop overhead. At that rate L=5 is 2.4 hours per 20,000-sweep point and L=8 is
about 22 days for a 21-point grid.

WHY NOT A 2-COLOURING
---------------------
Colouring by the parity of the coordinate sum fails twice over:
  1. the P1-FEM element matrices are dense 6x6, so all six corners of a simplex
     are coupled, and a simplex holds three even-sum corners;
  2. M couples vertex pairs that K does not, so colouring on K alone leaves
     same-colour vertices coupled through M (measured 2.4e-2 in the first
     version of this file, which silently gave the wrong physics).

So the union graph of K and M is coloured greedily. Vertices of one colour are
never coupled, so they can be updated simultaneously and independently: the
change in action separates exactly,

    dS(batch) = sum_{i in batch} dS_i

with each dS_i depending only on the untouched vertices. That is exact
Metropolis, not an approximation.

    python3 fastsweep.py --selftest
    python3 fastsweep.py --bench
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np


def greedy_colouring(K, M=None):
    """Colour the union coupling graph of K and M so no two same-colour vertices couple."""
    from scipy.sparse import csr_matrix, issparse

    A = (K if issparse(K) else csr_matrix(K)).tocsr().copy()
    A.data[:] = 1.0
    if M is not None:
        B = (M if issparse(M) else csr_matrix(M)).tocsr().copy()
        B.data[:] = 1.0
        A = (A + B).tocsr()
    n = A.shape[0]
    nbrs = [A.indices[A.indptr[i]:A.indptr[i + 1]] for i in range(n)]

    order = sorted(range(n), key=lambda i: -len(nbrs[i]))
    colour = np.full(n, -1, dtype=np.int32)
    for v in order:
        used = set()
        for u in nbrs[v]:
            cu = colour[u]
            if cu >= 0:
                used.add(cu)
        c = 0
        while c in used:
            c += 1
        colour[v] = c
    return colour


def sweep_coloured(phi, K, M, m2, lam, step, rng, colour, Kdiag, Mdiag, w,
                   curv=None, xi=0.0):
    """One full sweep: update every colour class in turn, vectorised."""
    from scipy.sparse import issparse

    n, ncomp = phi.shape
    Kphi = K @ phi
    Mphi = M @ phi
    accepted = 0

    for c in rng.permutation(int(colour.max()) + 1):
        S = np.nonzero(colour == c)[0]
        if S.size == 0:
            continue

        old = phi[S]
        prop = old + rng.uniform(-step, step, size=old.shape)
        d = prop - old

        d2 = np.sum(d * d, axis=1)
        dkin = np.sum(d * Kphi[S], axis=1) + 0.5 * d2 * Kdiag[S]
        m_shift = m2 + (xi * curv[S] if (curv is not None and xi != 0.0) else 0.0)
        dmass = m_shift * (np.sum(d * Mphi[S], axis=1) + 0.5 * d2 * Mdiag[S])
        p2 = np.sum(prop * prop, axis=1)
        o2 = np.sum(old * old, axis=1)
        dquar = (lam / 24.0) * w[S] * (p2 * p2 - o2 * o2)

        delta = dkin + dmass + dquar
        acc = (delta <= 0.0) | (rng.random(S.size) < np.exp(-np.clip(delta, 0.0, None)))
        if not acc.any():
            continue

        Sacc = S[acc]
        change = d[acc]
        phi[Sacc] = prop[acc]
        Kphi += K[:, Sacc] @ change
        Mphi += M[:, Sacc] @ change
        accepted += int(acc.sum())

    return accepted / n, Kphi, Mphi


def prepare(K, M):
    """Diagonal entries, row weights and the colouring."""
    from scipy.sparse import issparse

    if issparse(K):
        Kdiag = np.asarray(K.diagonal()).ravel()
        Mdiag = np.asarray(M.diagonal()).ravel()
        w = np.asarray(M.sum(axis=1)).ravel()
    else:
        Kdiag = np.diag(K).copy()
        Mdiag = np.diag(M).copy()
        w = np.sum(M, axis=1)
    return greedy_colouring(K, M), Kdiag, Mdiag, w


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--bench", action="store_true")
    a = ap.parse_args()

    sys.path.insert(0, ".")
    import geometry
    import field

    if a.selftest:
        L = 3
        K, M, _ = geometry.build_geometry(L)
        n = K.shape[0]
        colour, Kd, Md, w = prepare(K, M)
        print(f"L={L} n={n}: {int(colour.max())+1} colours, "
              f"sizes {np.bincount(colour).tolist()}")

        Kd2 = K.toarray() if hasattr(K, "toarray") else K
        Md2 = M.toarray() if hasattr(M, "toarray") else M
        mask = (colour[:, None] == colour[None, :])
        np.fill_diagonal(mask, False)
        print(f"  max same-colour coupling: K={np.max(np.abs(Kd2[mask])):.2e} "
              f"M={np.max(np.abs(Md2[mask])):.2e}   (must be 0)")

        def run(which, seed, nsweep=600):
            rng = np.random.default_rng(seed)
            phi = rng.normal(0, 0.1, size=(n, 1))
            p2s, ms = [], []
            for s in range(nsweep):
                if which == "serial":
                    field.metropolis_sweep(phi, K, M, -0.5, 1.0, 0.5, rng, w=w)
                else:
                    sweep_coloured(phi, K, M, -0.5, 1.0, 0.5, rng, colour, Kd, Md, w)
                if s >= 300 and s % 5 == 0:
                    p2s.append(float(np.mean(phi ** 2)))
                    ms.append(float(phi.mean()))
            ms = np.asarray(ms)
            return (float(np.mean(p2s)), float(np.mean(ms ** 2)),
                    float(1 - np.mean(ms ** 4) / (3 * np.mean(ms ** 2) ** 2)))

        print(f"  {'sampler':<9} {'<phi2>':>9} {'<m2>':>9} {'Binder':>9}")
        for label, which in (("serial", "serial"), ("coloured", "colour")):
            p2, m2v, b = run(which, 7)
            print(f"  {label:<9} {p2:>9.4f} {m2v:>9.5f} {b:>9.4f}")
        print("  Both must agree within statistics. A large gap means the colouring "
              "is invalid.")

    if a.bench:
        print(f"\n{'L':>2} {'n':>7} {'colours':>8} {'serial s/sw':>12} "
              f"{'coloured s/sw':>14} {'speedup':>8}")
        for L in (3, 4, 5, 6):
            K, M, _ = geometry.build_geometry(L, sparse=(L >= 6))
            n = K.shape[0]
            t0 = time.time(); colour, Kd, Md, w = prepare(K, M); tcol = time.time() - t0
            rng = np.random.default_rng(0)
            phi = rng.normal(0, 0.1, size=(n, 1))
            reps = 3 if n > 1000 else 10

            field.metropolis_sweep(phi, K, M, -0.5, 1.0, 0.5, rng, w=w)
            t0 = time.time()
            for _ in range(reps):
                field.metropolis_sweep(phi, K, M, -0.5, 1.0, 0.5, rng, w=w)
            ts = (time.time() - t0) / reps

            sweep_coloured(phi, K, M, -0.5, 1.0, 0.5, rng, colour, Kd, Md, w)
            t0 = time.time()
            for _ in range(reps):
                sweep_coloured(phi, K, M, -0.5, 1.0, 0.5, rng, colour, Kd, Md, w)
            tc = (time.time() - t0) / reps

            print(f"{L:>2} {n:>7} {int(colour.max())+1:>8} {ts:>12.3f} {tc:>14.3f} "
                  f"{ts/tc:>7.1f}x  (colouring {tcol:.1f}s)")
