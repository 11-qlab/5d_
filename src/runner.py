#!/usr/bin/env python3
"""
Experiment runner for the 5D project.

Runs one parameter point (or a named grid) and writes the output layout that
analyze_ensembles.py already understands, so the ensemble report works without
changes:

    results/<run_name>/observables.csv      sweep,action,magnetization,phi2,phi4,acceptance
    results/<run_name>/correlator.csv       distance_squared,distance,correlation
    results/<run_name>/summary.json         exp10 schema plus extras
    results/<run_name>/geometry_tests.json

USAGE
    python3 runner.py --L 3 --N 1 --m2 -0.5 --lam 1.0 --sweeps 2000
    python3 runner.py --grid e13_phase --L 3 --N 1
    python3 runner.py --list-grids

WHAT IS RIGOROUS AND WHAT IS A PLACEHOLDER
------------------------------------------
Rigorous: the flat-geometry O(N) field theory, every observable, the analysis.
Placeholder: the kappa5 backreaction. `toy_curvature()` below is a stand-in so
the pipeline runs end to end; it is NOT exp10's model. Replace it with yours by
assigning `curv` from your own backreaction and leaving the rest untouched.
"""

from __future__ import annotations

import argparse
import json
import math
import os

import numpy as np

import field
import geometry

try:
    import fastsweep_numba as _SAMPLER      # compiled sweep, ~250x faster
except Exception:                           # numba missing or module absent
    _SAMPLER = None

DIM = 5

GRIDS = {
    # E14: the conformal coupling in D=5 is xi_c = (D-2)/(4(D-1)) = 3/16 = 0.1875.
    # exp10 sampled {-0.5, 0, 0.5}, which cannot resolve a feature at 0.1875.
    # NOTE kappa5 = 1.0 is mandatory: xi enters only through xi R phi^2, and on a
    # flat lattice R = 0, so a xi scan at kappa5 = 0 returns eight identical runs.
    "e14_xi": [{"xi": x, "m2": -0.5, "lam": 1.0, "kappa5": 1.0}
               for x in (0.10, 0.15, 0.175, 0.1875, 0.20, 0.225, 0.25, 0.30)],
    # E13 coarse scan. 15 points over [-1.5, 0.5] is an even interval count,
    # so m2 = 0 is skipped exactly and 9 of 15 points are trivially ordered.
    # Kept unchanged so the first run stays reproducible.
    "e13_phase": [{"m2": m, "lam": 1.0, "xi": 0.0, "kappa5": 0.0}
                  for m in np.linspace(-1.5, 0.5, 15)],
    # E13 Binder crossing. The critical point is where the U(m2, L) curves for
    # different L intersect, so this spans m2 near the transition AND three
    # lattice sizes. 21 points -> odd interval count -> m2 = 0 is sampled.
    "e13_cross": [{"L": L, "m2": m, "lam": 1.0, "xi": 0.0, "kappa5": 0.0}
                  for L in (3, 4, 5)
                  for m in np.linspace(-0.25, 0.25, 21)],
    # E13 wide. The scaling variable is (m2-m2c)*L^(1/nu); with L = 3,4,5 it
    # moves by 25/9 = 2.8 between extremes, which is too little to separate the
    # curves. L = 3,5,8 gives 64/9 = 7.1. m2 is concentrated near the
    # transition measured at L=3 (m2_c ~ -0.08).
    "e13_wide": [{"L": L, "m2": m, "lam": 1.0, "xi": 0.0, "kappa5": 0.0}
                 for L in (3, 5, 8)
                 for m in np.linspace(-0.20, 0.05, 17)],
    # O(4) Higgs sector: N=4 is the SU(2) doublet as a linear sigma model.
    "higgs_o4": [{"m2": m, "lam": lam, "xi": 0.0, "kappa5": 0.0}
                 for lam in (0.5, 1.0, 2.0) for m in (-1.0, -0.5, 0.0, 0.5)],
}


def toy_curvature(phi, L, dim, kappa5, curv0=None):
    """PLACEHOLDER backreaction model - replace with exp10's.

    Returns a per-site curvature proxy proportional to kappa5 times the local
    excess of phi^2 over its mean. This exists only so the pipeline runs end to
    end with a non-zero xi R phi^2 term; it is not derived from any action and
    must not be reported as a physical result.
    """
    if kappa5 == 0.0:
        return None
    n = phi.shape[0]
    phi2 = np.sum(phi * phi, axis=1)
    mean_phi2 = float(np.mean(phi2))
    if curv0 is not None:
        return kappa5 * (phi2 - mean_phi2) + curv0
    return kappa5 * (phi2 - mean_phi2)


def run_point(K, M, nsimplex, cfg, sweeps, burnin, measure_every, step, seed,
              ncomp, out_root, name=None, verbose=True, force=False):
    L = cfg["L"]
    dim = cfg.get("dim", DIM)
    m2 = cfg["m2"]
    lam = cfg["lam"]
    xi = cfg.get("xi", 0.0)
    kappa5 = cfg.get("kappa5", 0.0)

    name = name or f"L{L}_N{ncomp}_m2_{m2:+.3f}_lam{lam:g}_xi{xi:+.4f}_k5_{kappa5:+.3f}"
    out = os.path.join(out_root, name)

    # summary.json is written last, so its presence means the run completed.
    # Re-running a grid therefore resumes instead of starting over.
    done = os.path.join(out, "summary.json")
    if not force and os.path.exists(done):
        # Existence is not enough: an interrupted write leaves a truncated file.
        # Validate it before trusting it as a completion marker.
        try:
            with open(done) as f:
                prev = json.load(f)
            ok = prev.get("samples") is not None and prev.get("L") == L
        except Exception:
            ok = False
        if ok:
            if verbose:
                print(f"[SKIP] {name} already complete")
            return None
        if verbose:
            print(f"[REDO] {name}: corrupt or incomplete summary.json")

    os.makedirs(out, exist_ok=True)

    n = K.shape[0]
    rng = np.random.default_rng(seed)
    if ncomp == 1:
        phi = rng.normal(0.0, 0.1, size=(n, 1))
    else:
        phi = rng.normal(0.0, 0.1, size=(n, ncomp))

    w = field.weights_of(M)
    records, corr_sum = [], {}
    mag2_series, mag_series, acc_series, curv_cov = [], [], [], []
    total = burnin + sweeps

    for sweep in range(total):
        curv = toy_curvature(phi, L, dim, kappa5) if xi != 0.0 else None
        if _SAMPLER is not None:
            acc, _, _ = _SAMPLER.sweep(phi, K, M, m2, lam, step, rng,
                                       curv=curv, xi=xi, w=w)
        else:
            acc, _, _ = field.metropolis_sweep(phi, K, M, m2, lam, step, rng,
                                               curv=curv, xi=xi, w=w)
        if sweep < burnin:
            continue
        step_idx = sweep - burnin
        if step_idx % measure_every != 0:
            continue

        curv = toy_curvature(phi, L, dim, kappa5) if xi != 0.0 else None
        S = field.action(phi, K, M, m2, lam, curv=curv, xi=xi, weights=w)

        m_vec = np.mean(phi, axis=0)
        m_abs = float(np.linalg.norm(m_vec))
        phi2_site = np.sum(phi * phi, axis=1)
        phi2 = float(np.mean(phi2_site))
        phi4 = float(np.mean(phi2_site ** 2))

        records.append([step_idx, S, m_abs, phi2, phi4, acc])
        mag2_series.append(m_abs ** 2)
        mag_series.append(m_abs)
        acc_series.append(acc)
        if curv is not None:
            curv_cov.append(float(np.cov(curv, phi2_site)[0, 1]))

        for r2, v in field.correlations(phi, L, dim).items():
            corr_sum[r2] = corr_sum.get(r2, 0.0) + v

    nmeas = max(1, len(records))

    with open(os.path.join(out, "observables.csv"), "w") as f:
        f.write("sweep,action,magnetization,phi2,phi4,acceptance\n")
        for r in records:
            f.write(",".join(str(x) for x in r) + "\n")

    with open(os.path.join(out, "correlator.csv"), "w") as f:
        f.write("distance_squared,distance,correlation\n")
        for r2 in sorted(corr_sum):
            f.write(f"{r2},{math.sqrt(r2)},{corr_sum[r2] / nmeas}\n")

    mags = np.asarray(mag_series)
    phi2s = np.asarray([r[3] for r in records])
    summary = {
        "run": name,
        "dim": dim, "L": L, "N": ncomp,
        "vertices": n, "simplices": nsimplex,
        # --- exp10-compatible schema, so analyze_ensembles.py works unchanged ---
        "m2": m2, "lambda": lam, "xi": xi, "kappa5": kappa5,
        "gamma_vol": cfg.get("gamma_vol", 1.0),
        "samples": len(records),
        "mean_n5": None, "std_n5": None,
        "mean_phi2": float(np.mean(phi2s)) if len(phi2s) else None,
        "abs_magnetization": float(np.mean(mags)) if len(mags) else None,
        "binder_cumulant": field.binder_cumulant(mag2_series, ncomp),
        "susceptibility_proxy": (
            float(n * (np.mean(np.asarray(mag2_series)) - np.mean(mags) ** 2))
            if len(mags) else None),
        "mean_curv_phi2_cov": float(np.mean(curv_cov)) if curv_cov else None,
        "mean_acc_25": None, "mean_acc_52": None,
        # --- extras ---
        "mean_phi4": float(np.mean([r[4] for r in records])) if records else None,
        "mean_acceptance": float(np.mean(acc_series)) if acc_series else None,
        "burnin": burnin, "sweeps": sweeps, "measure_every": measure_every,
        "step": step, "seed": seed,
        "xi_conformal_D5": 3.0 / 16.0,
        "topology_n5": "not defined for O(N) on this lattice; see README",
        "backreaction": "toy_curvature placeholder" if kappa5 != 0 else "none",
    }
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    if verbose:
        print(f"[{name}] S={records[-1][1]:.4f} <phi2>={summary['mean_phi2']:.4f} "
              f"Binder={summary['binder_cumulant']} acc={summary['mean_acceptance']:.3f}")
    return summary


def main():
    ap = argparse.ArgumentParser(description="5D O(N) experiment runner.")
    ap.add_argument("--L", type=int, default=3)
    ap.add_argument("--dim", type=int, default=DIM)
    ap.add_argument("--N", dest="ncomp", type=int, default=1,
                    help="field components: 1 = exp06 phi^4, 4 = SU(2) Higgs sector")
    ap.add_argument("--m2", type=float, default=-0.5)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--xi", type=float, default=0.0)
    ap.add_argument("--kappa5", type=float, default=0.0)
    ap.add_argument("--sweeps", type=int, default=2000)
    ap.add_argument("--burnin", type=int, default=200)
    ap.add_argument("--measure-every", type=int, default=5)
    ap.add_argument("--step", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="results")
    ap.add_argument("--grid", default="", help="run a named grid; see --list-grids")
    ap.add_argument("--list-grids", action="store_true")
    ap.add_argument("--force", action="store_true",
                    help="recompute runs that already have a summary.json")
    a = ap.parse_args()

    if a.list_grids:
        for k, v in GRIDS.items():
            print(f"{k}: {len(v)} points")
        return

    geoms = {}

    def geometry_for(L, dim):
        key = (L, dim)
        if key not in geoms:
            Kg, Mg, ns = geometry.build_geometry(L, dim)
            print(f"L={L} dim={dim} vertices={Kg.shape[0]} simplices={ns} N={a.ncomp}")
            geoms[key] = (Kg, Mg, ns)
        return geoms[key]

    geometry_for(a.L, a.dim)

    if a.grid:
        if a.grid not in GRIDS:
            raise SystemExit(f"unknown grid {a.grid!r}; see --list-grids")
        pts = GRIDS[a.grid]
        xis = {c.get("xi", 0.0) for c in pts}
        k5s = {c.get("kappa5", 0.0) for c in pts}
        if len(xis) > 1 and k5s == {0.0}:
            raise SystemExit(
                f"grid {a.grid!r} varies xi over {len(xis)} values but kappa5 = 0 "
                f"everywhere.\nxi enters only through xi*R*phi^2 and R = 0 on the "
                f"flat lattice, so every run would be identical and the scan "
                f"could not detect a feature at xi_c = 3/16 even if one existed.\n"
                f"Set kappa5 != 0 in the grid, or scan kappa5 instead.")
        for cfg in pts:
            cfg = dict({"L": a.L, "dim": a.dim}, **cfg)
            Kg, Mg, ns = geometry_for(cfg["L"], cfg["dim"])
            run_point(Kg, Mg, ns, cfg, a.sweeps, a.burnin, a.measure_every,
                      a.step, a.seed, a.ncomp, a.out, force=a.force)
    else:
        cfg = {"L": a.L, "dim": a.dim, "m2": a.m2, "lam": a.lam,
               "xi": a.xi, "kappa5": a.kappa5}
        Kg, Mg, ns = geometry_for(cfg["L"], cfg["dim"])
        run_point(Kg, Mg, ns, cfg, a.sweeps, a.burnin, a.measure_every,
                  a.step, a.seed, a.ncomp, a.out, force=a.force)


if __name__ == "__main__":
    main()
