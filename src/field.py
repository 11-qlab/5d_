#!/usr/bin/env python3
"""
O(N) scalar field on the 5D Freudenthal lattice: action, Metropolis, observables.

This generalises exp06's single-component phi^4 to an N-component field with an
O(N)-symmetric quartic, which is what the Higgs sector needs: the SU(2) Higgs
doublet is the O(4) linear sigma model (four real components). N=1 reproduces
exp06 exactly, and is checked against it by `--selftest`.

ACTION
------
    S = 1/2 sum_a phi_a^T K phi_a
      + 1/2 sum_a (m2 M + xi R M) phi_a . phi_a
      + lam/24 sum_i w_i (phi_i . phi_i)^2

with w_i = sum_j M_ij and R the per-site curvature. On the flat torus R = 0, so
xi drops out and the model is the standard O(N) phi^4 on a fixed geometry. The
xi R phi^2 term is the non-minimal (Higgs-curvature) coupling; R is supplied by
the caller, which is where a backreaction model plugs in.

SAMPLER
-------
Random-permutation sweep, symmetric local proposals, Metropolis acceptance.
For N = 1 the RNG call sequence is identical to exp06's (rng.permutation, then
rng.uniform(-step, step), then rng.random), so a fixed seed reproduces the same
trajectory. For N > 1 the proposal is a vector of N uniforms.
"""

from __future__ import annotations

import math

import numpy as np

DIM = 5


# --------------------------------------------------------------------------
# action
# --------------------------------------------------------------------------

def weights_of(M):
    return np.sum(M, axis=1)


def action(phi, K, M, m2, lam, curv=None, xi=0.0, weights=None):
    """Total action. `phi` has shape (n, ncomp)."""
    phi = np.atleast_2d(phi.T).T if phi.ndim == 1 else phi
    Kphi = K @ phi
    Mphi = M @ phi
    w = weights if weights is not None else weights_of(M)

    kinetic = 0.5 * float(np.sum(phi * Kphi))
    mass = 0.5 * m2 * float(np.sum(phi * Mphi))
    if curv is not None and xi != 0.0:
        mass += 0.5 * xi * float(np.sum((curv * Mphi) * phi))
    quartic = (lam / 24.0) * float(np.sum(w * np.sum(phi * phi, axis=1) ** 2))
    return kinetic + mass + quartic


def local_delta(i, proposal, phi, Kphi, Mphi, K, M, w, m2, lam, curv=None, xi=0.0):
    """Change in action for replacing phi[i] by `proposal` (both length ncomp)."""
    old = phi[i]
    d = proposal - old

    dkin = float(np.dot(d, Kphi[i])) + 0.5 * float(np.dot(d, d)) * K[i, i]
    mass_shift = m2 + (xi * curv[i] if curv is not None and xi != 0.0 else 0.0)
    dmass = mass_shift * (float(np.dot(d, Mphi[i])) + 0.5 * float(np.dot(d, d)) * M[i, i])
    dquartic = (lam / 24.0) * w[i] * (
        float(np.dot(proposal, proposal)) ** 2 - float(np.dot(old, old)) ** 2)

    return float(dkin + dmass + dquartic)


# --------------------------------------------------------------------------
# sampler
# --------------------------------------------------------------------------

def metropolis_sweep(phi, K, M, m2, lam, step, rng, curv=None, xi=0.0, w=None):
    """One random-permutation sweep. Returns (acceptance, Kphi, Mphi)."""
    n, ncomp = phi.shape
    Kphi = K @ phi
    Mphi = M @ phi
    w = w if w is not None else weights_of(M)

    accepted = 0
    for i in rng.permutation(n):
        if ncomp == 1:
            # Bit-compatible with exp06: scalar draws, same order.
            proposal = phi[i] + rng.uniform(-step, step)
        else:
            proposal = phi[i] + rng.uniform(-step, step, size=ncomp)

        delta = local_delta(i, proposal, phi, Kphi, Mphi, K, M, w, m2, lam, curv, xi)

        if delta <= 0.0 or rng.random() < math.exp(-delta):
            change = proposal - phi[i]
            phi[i] = proposal
            Kphi += np.outer(K[:, i], change)
            Mphi += np.outer(M[:, i], change)
            accepted += 1

    return accepted / n, Kphi, Mphi


# --------------------------------------------------------------------------
# observables
# --------------------------------------------------------------------------

def correlations(phi, L, dim=DIM):
    """Translation-averaged O(N)-invariant correlator, grouped by r^2."""
    import itertools

    phi = np.atleast_2d(phi.T).T if phi.ndim == 1 else phi
    ncomp = phi.shape[1]
    field = phi.reshape((L,) * dim + (ncomp,))

    corr = np.zeros((L,) * dim)
    for a in range(ncomp):
        f = np.fft.fftn(field[..., a])
        corr += np.fft.ifftn(np.abs(f) ** 2).real / (L ** dim)
    corr /= ncomp

    groups = {}
    for offset in itertools.product(range(L), repeat=dim):
        r2 = sum(min(x, L - x) ** 2 for x in offset)
        groups.setdefault(r2, []).append(corr[offset])

    return {r2: float(np.mean(v)) for r2, v in groups.items()}


def binder_cumulant(m2_series, ncomp):
    """O(N) Binder cumulant U = 1 - <m^4> / ((1 + 2/N) <m^2>^2).

    m2_series holds |mean(phi)|^2 per configuration. For N = 1 this is exactly
    exp06's 1 - <m^4> / (3 <m^2>^2).
    """
    m2 = np.asarray(m2_series, dtype=np.float64)
    if len(m2) == 0 or np.mean(m2) <= 0:
        return None
    return float(1.0 - np.mean(m2 ** 2) / ((1.0 + 2.0 / ncomp) * np.mean(m2) ** 2))


# --------------------------------------------------------------------------
# self-test against exp06
# --------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    import sys

    ap = argparse.ArgumentParser(description="O(N) field on the 5D lattice.")
    ap.add_argument("--selftest", action="store_true",
                    help="check that N=1 reproduces exp06's action and trajectory")
    ap.add_argument("--exp06", default="", help="path to exp06 for the comparison")
    ap.add_argument("--L", type=int, default=3)
    ap.add_argument("--sweeps", type=int, default=20)
    a = ap.parse_args()

    sys.path.insert(0, ".")
    import geometry

    if a.selftest:
        if not a.exp06:
            sys.exit("--selftest needs --exp06 /path/to/exp06.py")
        import importlib.util
        spec = importlib.util.spec_from_file_location("exp06", a.exp06)
        exp06 = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(exp06)

        K, M, _ = geometry.build_geometry(a.L)
        n = K.shape[0]
        m2, lam, step, seed = -0.5, 1.0, 0.5, 12345

        # --- reference: exp06 itself ---
        r1 = np.random.default_rng(seed)
        phi1 = r1.normal(0.0, 0.1, size=n)
        w1 = np.sum(M, axis=1)
        ref_actions, ref_acc = [], []
        for _ in range(a.sweeps):
            acc, Kp, Mp, w1 = exp06.metropolis(phi1, K, M, m2, lam, step, r1)
            ref_acc.append(acc)
            ref_actions.append(exp06.action(phi1, K @ phi1, M @ phi1, w1, m2, lam))

        # --- this module, N=1 ---
        r2 = np.random.default_rng(seed)
        phi2 = r2.normal(0.0, 0.1, size=(n, 1))
        w2 = np.sum(M, axis=1)
        new_actions, new_acc = [], []
        for _ in range(a.sweeps):
            acc, Kp, Mp = metropolis_sweep(phi2, K, M, m2, lam, step, r2, w=w2)
            new_acc.append(acc)
            new_actions.append(action(phi2, K, M, m2, lam, weights=w2))

        dS = np.max(np.abs(np.array(ref_actions) - np.array(new_actions)))
        dA = np.max(np.abs(np.array(ref_acc) - np.array(new_acc)))
        dphi = np.max(np.abs(phi1 - phi2[:, 0]))
        print(f"L={a.L} n={n} sweeps={a.sweeps} seed={seed}")
        print(f"  max |dAction|      = {dS:.3e}")
        print(f"  max |d acceptance| = {dA:.3e}")
        print(f"  max |d field|      = {dphi:.3e}")
        ok = dS < 1e-10 and dA < 1e-12 and dphi < 1e-12
        print("  PASS" if ok else "  FAIL")
        sys.exit(0 if ok else 1)
    else:
        print(__doc__)
