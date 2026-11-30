#!/usr/bin/env python3
"""
Compiled (numba) Metropolis for the 5D Freudenthal lattice.

The pure-Python sweep costs ~140 microseconds per site, almost all of it
interpreter overhead on tiny numpy calls rather than arithmetic. A sweep only
touches a site and its neighbours, so it compiles to a tight loop.

WHAT IT DOES
------------
K and M are symmetric, so the column update Kphi += K[:, i] * change equals the
row update, and the sparse CSR row of site i gives exactly its neighbours. Per
accepted move the cost is O(nnz(row i)), so a full sweep is O(nnz): linear in
the number of vertices, not quadratic.

Random numbers are drawn in bulk outside the kernel (one permutation, one array
of proposal offsets, one array of acceptance uniforms per sweep), so the kernel
holds no RNG calls and the chain is reproducible from the numpy Generator seed.

    python3 fastsweep_numba.py --selftest
    python3 fastsweep_numba.py --bench
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np
from numba import njit


@njit(cache=True, fastmath=False)
def _sweep(phi, Kphi, Mphi, Kdata, Kindices, Kindptr, Mdata, Mindices, Mindptr,
           Kdiag, Mdiag, w, m2, lam, perm, offsets, uniforms,
           curv, xi, has_curv):
    """One sweep, in place. Returns the number of accepted moves."""
    n, ncomp = phi.shape
    accepted = 0
    d = np.empty(ncomp)

    for idx in range(n):
        i = perm[idx]
        d2 = 0.0
        for a in range(ncomp):
            d[a] = offsets[idx, a]
            d2 += d[a] * d[a]

        dkin = 0.5 * d2 * Kdiag[i]
        for a in range(ncomp):
            dkin += d[a] * Kphi[i, a]

        m_shift = m2
        if has_curv:
            m_shift += xi * curv[i]
        dmass = 0.5 * d2 * Mdiag[i]
        for a in range(ncomp):
            dmass += d[a] * Mphi[i, a]
        dmass *= m_shift

        p2 = 0.0
        o2 = 0.0
        for a in range(ncomp):
            pa = phi[i, a] + d[a]
            p2 += pa * pa
            o2 += phi[i, a] * phi[i, a]
        dquar = (lam / 24.0) * w[i] * (p2 * p2 - o2 * o2)

        delta = dkin + dmass + dquar

        take = False
        if delta <= 0.0:
            take = True
        elif uniforms[idx] < np.exp(-delta):
            take = True

        if take:
            for a in range(ncomp):
                phi[i, a] += d[a]
            for p in range(Kindptr[i], Kindptr[i + 1]):
                j = Kindices[p]
                kv = Kdata[p]
                for a in range(ncomp):
                    Kphi[j, a] += kv * d[a]
            for p in range(Mindptr[i], Mindptr[i + 1]):
                j = Mindices[p]
                mv = Mdata[p]
                for a in range(ncomp):
                    Mphi[j, a] += mv * d[a]
            accepted += 1

    return accepted


_CSR_CACHE = {}


def _as_csr(K, M):
    """Convert K, M to CSR once per (K, M) pair.

    Doing this inside every sweep costs O(n^2) per sweep and made the DENSE
    lattices look slower than the sparse ones -- L=5 at 0.19 s/sweep against
    L=6 at 0.008 s/sweep. That was the conversion, not the sampling.
    """
    key = (id(K), id(M))
    hit = _CSR_CACHE.get(key)
    if hit is None:
        from scipy.sparse import csr_matrix, issparse
        Kc = K.tocsr() if issparse(K) else csr_matrix(K)
        Mc = M.tocsr() if issparse(M) else csr_matrix(M)
        hit = (Kc, Mc,
               np.ascontiguousarray(np.asarray(Kc.diagonal()).ravel()),
               np.ascontiguousarray(np.asarray(Mc.diagonal()).ravel()),
               np.ascontiguousarray(np.asarray(Mc.sum(axis=1)).ravel()))
        _CSR_CACHE[key] = hit
    return hit


def sweep(phi, K, M, m2, lam, step, rng, Kdiag=None, Mdiag=None, w=None,
          curv=None, xi=0.0):
    """Drop-in for field.metropolis_sweep, compiled. Accepts dense or sparse K, M."""
    Kc, Mc, Kdiag0, Mdiag0, w0 = _as_csr(K, M)
    n, ncomp = phi.shape
    if Kdiag is None:
        Kdiag = Kdiag0
    if Mdiag is None:
        Mdiag = Mdiag0
    if w is None:
        w = w0

    Kphi = np.ascontiguousarray(Kc @ phi)
    Mphi = np.ascontiguousarray(Mc @ phi)

    perm = rng.permutation(n)
    offsets = rng.uniform(-step, step, size=(n, ncomp))
    uniforms = rng.random(n)

    if curv is None:
        curv_arr = np.zeros(1)
        has_curv = False
        xi_use = 0.0
    else:
        curv_arr = np.ascontiguousarray(curv)
        has_curv = True
        xi_use = float(xi)

    acc = _sweep(phi, Kphi, Mphi,
                 Kc.data, Kc.indices, Kc.indptr,
                 Mc.data, Mc.indices, Mc.indptr,
                 Kdiag, Mdiag, w,
                 float(m2), float(lam), perm, offsets, uniforms,
                 curv_arr, xi_use, has_curv)
    return acc / n, Kphi, Mphi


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
        w = np.sum(M, axis=1)

        def run(which, seed, nsweep=4000, burn=1000, every=5):
            rng = np.random.default_rng(seed)
            phi = rng.normal(0, 0.1, size=(n, 1))
            p2s, ms = [], []
            for s in range(nsweep):
                if which == "python":
                    field.metropolis_sweep(phi, K, M, -0.5, 1.0, 0.5, rng, w=w)
                else:
                    sweep(phi, K, M, -0.5, 1.0, 0.5, rng, w=w)
                if s >= burn and s % every == 0:
                    p2s.append(float(np.mean(phi ** 2)))
                    ms.append(float(phi.mean()))
            return np.array(p2s), np.array(ms)

        def stat(x):
            b = max(1, len(x) // 10)
            blocks = x[:b * 10].reshape(10, b).mean(axis=1)
            return x.mean(), blocks.std(ddof=1) / np.sqrt(10)

        print(f"L={L} n={n}")
        print(f"  {'sampler':<10} {'<phi2>':>17} {'<m2>':>17} {'time':>8}")
        for label, which in (("python", "python"), ("numba", "numba")):
            t0 = time.time()
            p2, m = run(which, 11)
            dt = time.time() - t0
            a1, e1 = stat(p2)
            a2, e2 = stat(m ** 2)
            print(f"  {label:<10} {a1:>10.3f}+-{e1:<6.3f} {a2:>10.3f}+-{e2:<6.3f} {dt:>7.1f}s")
        print("  Must agree within the error bars.")

    if a.bench:
        print(f"\n{'L':>2} {'n':>7} {'nnz':>9} {'python s/sw':>12} {'numba s/sw':>11} "
              f"{'speedup':>8} {'h/20k point':>12}")
        for L in (3, 4, 5, 6, 8):
            K, M, _ = geometry.build_geometry(L, sparse=(L >= 6))
            n = K.shape[0]
            nnz = K.nnz if hasattr(K, "nnz") else int(np.count_nonzero(K))
            rng = np.random.default_rng(0)
            phi = rng.normal(0, 0.1, size=(n, 1))
            w = np.asarray(M.sum(axis=1)).ravel()

            sweep(phi, K, M, -0.5, 1.0, 0.5, rng, w=w)          # warm / compile
            reps = 5 if n > 1000 else 20
            t0 = time.time()
            for _ in range(reps):
                sweep(phi, K, M, -0.5, 1.0, 0.5, rng, w=w)
            tn = (time.time() - t0) / reps

            if L <= 5:
                field.metropolis_sweep(phi, K, M, -0.5, 1.0, 0.5, rng, w=w)
                t0 = time.time()
                for _ in range(min(reps, 3)):
                    field.metropolis_sweep(phi, K, M, -0.5, 1.0, 0.5, rng, w=w)
                tp = (time.time() - t0) / min(reps, 3)
                sp = f"{tp/tn:>7.1f}x"
            else:
                tp, sp = float("nan"), "n/a (python crashes)"

            print(f"{L:>2} {n:>7} {nnz:>9} {tp:>12.3f} {tn:>11.4f} {sp:>8} "
                  f"{tn*20000/3600:>12.2f}")
