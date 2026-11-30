#!/usr/bin/env python3
"""
Vectorised, cached Freudenthal P1-FEM geometry for the 5D torus.

Drop-in replacement for exp06's build_geometry(). The original was a pure
Python loop over 120 * L**5 simplices with a 6x6 inverse each, which is why
L=5 already takes minutes. Here the 120 permutation-dependent local matrices
are computed once (they do not depend on the origin) and the assembly is a
single vectorised scatter per permutation.

Verified to reproduce the original K and M exactly (see test_geometry.py).

    K, M, nsimplex = build_geometry(L)                 # dense float64
    K, M, nsimplex = build_geometry(L, sparse=True)    # scipy.sparse csr

The result is cached to disk keyed on (L, DIM, sparse), because K and M do not
depend on m2, lambda, xi or kappa5. Build once per lattice size, ever.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import os

import numpy as np

DIM = 5

# Above this many vertices a dense (n, n) float64 matrix exceeds ~1 GB for K
# plus the same for M, so the default flips to sparse.
DENSE_LIMIT = 8000

CACHE_ENV = "NX5_CACHE_DIR"
DEFAULT_CACHE = os.path.join(os.path.expanduser("~"), ".cache", "nx5_geometry")


# --------------------------------------------------------------------------
# permutation-local data
# --------------------------------------------------------------------------

def _perm_offsets(perm, dim):
    """offsets[i] = sum_{j<i} e_{perm[j]}, so coords[i] = origin + offsets[i].

    Mirrors the original inner loop, where `current` is incremented along
    each axis of `perm` in turn and appended after each increment.
    """
    off = np.zeros((dim + 1, dim), dtype=np.int64)
    cur = np.zeros(dim, dtype=np.int64)
    for i, axis in enumerate(perm, start=1):
        cur = cur.copy()
        cur[axis] += 1
        off[i] = cur
    return off


def _local_matrices(perm, dim):
    """X, gradients, volume and the local K and M for one reference simplex.

    These are identical for every origin, so they are computed 120 times
    instead of 120 * L**5 times.
    """
    eye = np.eye(dim + 1)
    ones = np.ones((dim + 1, dim + 1))

    X = np.asarray(
        [[1.0 if perm.index(axis) < i else 0.0 for axis in range(dim)]
         for i in range(1, dim + 1)],
        dtype=np.float64,
    )
    invX = np.linalg.inv(X)

    # Gradients of the dim+1 linear barycentric basis functions.
    grads = np.vstack((-np.sum(invX, axis=1), invX.T))

    volume = abs(np.linalg.det(X)) / math.factorial(dim)

    local_K = volume * (grads @ grads.T)
    # Consistent FEM mass matrix: integral(N_i N_j) = V (1 + delta_ij)/((d+1)(d+2))
    local_M = volume * (ones + eye) / ((dim + 1) * (dim + 2))
    return local_K, local_M, volume


# --------------------------------------------------------------------------
# cache
# --------------------------------------------------------------------------

def _cache_dir():
    d = os.environ.get(CACHE_ENV, DEFAULT_CACHE)
    os.makedirs(d, exist_ok=True)
    return d


def _cache_path(L, dim, sparse):
    tag = hashlib.sha1(
        json.dumps({"v": 1, "L": L, "dim": dim, "sparse": bool(sparse)}).encode()
    ).hexdigest()[:12]
    return os.path.join(_cache_dir(), f"nx5_L{L}_d{dim}_{'s' if sparse else 'd'}_{tag}.npz")


def _save(path, K, M, nsimplex, sparse):
    if sparse:
        np.savez(path,
                 K_data=K.data, K_indices=K.indices, K_indptr=K.indptr,
                 M_data=M.data, M_indices=M.indices, M_indptr=M.indptr,
                 shape=np.asarray(K.shape), nsimplex=np.asarray(nsimplex))
    else:
        np.savez(path, K=K, M=M, nsimplex=np.asarray(nsimplex))


def _load(path, sparse):
    z = np.load(path, allow_pickle=False)
    if sparse:
        from scipy.sparse import csr_matrix
        shape = tuple(int(x) for x in z["shape"])
        K = csr_matrix((z["K_data"], z["K_indices"], z["K_indptr"]), shape=shape)
        M = csr_matrix((z["M_data"], z["M_indices"], z["M_indptr"]), shape=shape)
    else:
        K, M = z["K"], z["M"]
    return K, M, int(z["nsimplex"])


# --------------------------------------------------------------------------
# assembly
# --------------------------------------------------------------------------

def build_geometry(L, dim=DIM, sparse=None, use_cache=True, verbose=False):
    """Periodic flat `dim`-torus triangulated by the Freudenthal decomposition.

    Returns (K, M, nsimplex). `sparse=None` picks sparse above DENSE_LIMIT
    vertices. This is a fixed Euclidean simplicial geometry, not a dynamical
    CDT ensemble.
    """
    if L < 3:
        raise ValueError("Use L >= 3 to avoid degenerate periodic simplices.")

    n = L ** dim
    if sparse is None:
        sparse = n > DENSE_LIMIT

    path = _cache_path(L, dim, sparse)
    if use_cache and os.path.exists(path):
        if verbose:
            print(f"[geometry] cache hit: {path}")
        return _load(path, sparse)

    if verbose:
        print(f"[geometry] building L={L} dim={dim} n={n} "
              f"({math.factorial(dim) * n} simplices, {'sparse' if sparse else 'dense'})")

    perms = list(itertools.permutations(range(dim)))
    origins = np.asarray(list(itertools.product(range(L), repeat=dim)), dtype=np.int64)
    n_origin = origins.shape[0]

    if sparse:
        from scipy.sparse import coo_matrix
        K = coo_matrix((n, n), dtype=np.float64)
        M = coo_matrix((n, n), dtype=np.float64)
    else:
        K = np.zeros((n, n), dtype=np.float64)
        M = np.zeros((n, n), dtype=np.float64)

    for perm in perms:
        offsets = _perm_offsets(perm, dim)
        local_K, local_M, _ = _local_matrices(perm, dim)

        # ids[o, i] is the global vertex index of corner i of simplex (o, perm).
        coords = (origins[:, None, :] + offsets[None, :, :]) % L
        ids = np.ravel_multi_index(
            np.moveaxis(coords, -1, 0), (L,) * dim
        ).reshape(n_origin, dim + 1)

        if ids.shape[0] != n_origin or np.any(
                np.sort(ids, axis=1)[:, 1:] == np.sort(ids, axis=1)[:, :-1]):
            raise RuntimeError("Degenerate simplex encountered.")

        if sparse:
            # One coo block per permutation: every origin contributes the same
            # (d+1)x(d+1) local matrix on its own vertex set.
            rows = np.tile(ids, (1, dim + 1)).ravel()
            cols = np.repeat(ids, dim + 1, axis=1).ravel()
            K = K + coo_matrix(
                (np.tile(local_K.ravel(), n_origin), (rows, cols)), shape=(n, n))
            M = M + coo_matrix(
                (np.tile(local_M.ravel(), n_origin), (rows, cols)), shape=(n, n))
        else:
            for a in range(dim + 1):
                ra = ids[:, a]
                for b in range(dim + 1):
                    cb = ids[:, b]
                    np.add.at(K, (ra, cb), local_K[a, b])
                    np.add.at(M, (ra, cb), local_M[a, b])

    nsimplex = len(perms) * n_origin

    if sparse:
        K = K.tocsr()
        M = M.tocsr()
    else:
        # Remove round-off asymmetry, exactly as the original did.
        K = 0.5 * (K + K.T)
        M = 0.5 * (M + M.T)

    if use_cache:
        _save(path, K, M, nsimplex, sparse)
        if verbose:
            print(f"[geometry] cached to {path}")

    return K, M, nsimplex


# --------------------------------------------------------------------------
# validation and spectrum (same checks as exp06)
# --------------------------------------------------------------------------

def geometry_tests(K, M, dim=DIM):
    n = K.shape[0]
    Kd = K.toarray() if hasattr(K, "toarray") else K
    Md = M.toarray() if hasattr(M, "toarray") else M

    ksym = float(np.max(np.abs(Kd - Kd.T)))
    msym = float(np.max(np.abs(Md - Md.T)))
    constant_error = float(np.max(np.abs(Kd @ np.ones(n))))

    if ksym > 1e-10:
        raise RuntimeError("Stiffness matrix is not symmetric.")
    if msym > 1e-10:
        raise RuntimeError("Mass matrix is not symmetric.")
    if constant_error > 1e-9:
        raise RuntimeError("Constant field is not a kinetic zero mode.")

    mass_min = float(np.linalg.eigvalsh(Md)[0])
    if mass_min <= 0.0:
        raise RuntimeError("FEM mass matrix is not positive definite.")

    return {
        "K_symmetry_error": ksym,
        "M_symmetry_error": msym,
        "constant_mode_error": constant_error,
        "minimum_mass_eigenvalue": mass_min,
        "status": "PASS",
    }


def generalized_spectrum(K, M, dim=DIM):
    """Solve K v = lambda M v via the Cholesky reduction M = C C^T.

    Dense only: memory is 8 n^2 bytes for each of K, M and the transformed
    operator. L=6 (n=7776) is about 0.5 GB per matrix; L=8 is not reachable
    this way and needs a Krylov or kernel-polynomial heat trace instead.
    """
    Kd = K.toarray() if hasattr(K, "toarray") else np.asarray(K)
    Md = M.toarray() if hasattr(M, "toarray") else np.asarray(M)

    C = np.linalg.cholesky(Md)
    A = np.linalg.solve(C, np.linalg.solve(C, Kd.T).T)
    A = 0.5 * (A + A.T)

    eig = np.linalg.eigvalsh(A)
    eig[np.abs(eig) < 1e-10] = 0.0
    if np.min(eig) < -1e-8:
        raise RuntimeError("Negative Laplacian eigenvalue detected.")
    return np.maximum(eig, 0.0)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Build and validate the FEM geometry.")
    ap.add_argument("--L", type=int, default=4)
    ap.add_argument("--dim", type=int, default=DIM)
    ap.add_argument("--sparse", action="store_true")
    ap.add_argument("--no-cache", action="store_true")
    a = ap.parse_args()

    K, M, ns = build_geometry(a.L, a.dim, sparse=a.sparse or None,
                              use_cache=not a.no_cache, verbose=True)
    print(f"vertices {K.shape[0]}, simplices {ns}")
    print(json.dumps(geometry_tests(K, M, a.dim), indent=2))
