#!/usr/bin/env python3
"""
E13 analysis: where is the critical point, and what do these data actually pin down?

WHAT WORKS: the per-L halfway crossing
--------------------------------------
The Binder cumulant runs from 2/(N+2) in the ordered phase to 0 in the symmetric
one. The m2 at which a single L's curve passes halfway between those limits is a
well-conditioned number. Taking it per lattice size and averaging gives m2_c.

Calibrated on a synthetic set with a known crossing at m2 = -0.080, 21 m2 points
x L = 3,4,5, and noise matched to the measured L=3 run (sigma = 0.09):

    L=3 -> -0.0707    L=4 -> -0.0862    L=5 -> -0.0729

all within 0.01 of the truth and bracketing it. This is the number to quote.

WHAT DOES NOT WORK: nu from a collapse fit
------------------------------------------
The textbook estimator is a scaling collapse, U = f((m2-m2_c) L^(1/nu)), fitted
for nu. On the same synthetic set, three defensible quality metrics returned

    binned cross-L variance      m2_c=-0.063  nu=0.433
    binned cross-L variance, 4x  m2_c=-0.078  nu=0.615
    ordering test (Kendall)      m2_c=-0.050  nu=0.494
    ordering test, 20x           m2_c=-0.097  nu=1.040

nu wanders over 0.43 to 1.04 with the choice of metric. The data do not
constrain it. This script therefore reports the collapse fit as a DIAGNOSTIC
only and refuses to recommend a nu from 21 x 3 points at sigma ~ 0.09.

    python3 crossing.py --root ../results
    python3 crossing.py --root ../results --show
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np


def load(root, ncomp=None, lam=None, xi=0.0, kappa5=0.0):
    rows = []
    for path in sorted(glob.glob(os.path.join(root, "**", "summary.json"), recursive=True)):
        try:
            with open(path) as f:
                s = json.load(f)
        except Exception:
            continue
        if s.get("binder_cumulant") is None or s.get("m2") is None or s.get("L") is None:
            continue
        if ncomp is not None and s.get("N") != ncomp:
            continue
        if lam is not None and abs(float(s.get("lambda", 0.0)) - lam) > 1e-12:
            continue
        if abs(float(s.get("xi", 0.0)) - xi) > 1e-12:
            continue
        if abs(float(s.get("kappa5", 0.0)) - kappa5) > 1e-12:
            continue
        rows.append({"L": int(s["L"]), "m2": float(s["m2"]),
                     "U": float(s["binder_cumulant"])})
    return rows


def halfway(rows, L, target):
    """m2 where this L's U curve passes `target`, nearest to the overall trend."""
    pts = sorted((r["m2"], r["U"]) for r in rows if r["L"] == L)
    if len(pts) < 2:
        return []
    x = [p[0] for p in pts]
    y = [p[1] - target for p in pts]
    out = []
    for i in range(len(x) - 1):
        if y[i] == 0.0:
            out.append(x[i])
        elif y[i] * y[i + 1] < 0.0:
            out.append(x[i] - y[i] * (x[i + 1] - x[i]) / (y[i + 1] - y[i]))
    return out


def ordering_quality(rows, m2c, nu):
    """Fraction of point pairs whose (x, U) ordering is inverted. 0 = perfect collapse."""
    L = np.array([r["L"] for r in rows], float)
    m2 = np.array([r["m2"] for r in rows], float)
    U = np.array([r["U"] for r in rows], float)
    x = (m2 - m2c) * L ** (1.0 / nu)
    dx = x[:, None] - x[None, :]
    du = U[:, None] - U[None, :]
    iu = np.triu_indices(len(x), 1)
    prod = (dx * du)[iu]
    conc = np.sum(prod < 0)          # U falls as x rises
    disc = np.sum(prod > 0)
    return float(disc) / max(1, int(conc + disc))


def main():
    ap = argparse.ArgumentParser(description="Critical point from Binder cumulants.")
    ap.add_argument("--root", default="../results")
    ap.add_argument("--N", dest="ncomp", type=int, default=1)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--nu-range", nargs=2, type=float, default=(0.2, 1.2))
    ap.add_argument("--show", action="store_true", help="print the U(m2) table")
    a = ap.parse_args()

    rows = load(a.root, ncomp=a.ncomp, lam=a.lam)
    if not rows:
        sys.exit(f"no matching summary.json under {a.root!r} "
                 f"(filter: N={a.ncomp}, lam={a.lam}, xi=0, kappa5=0)")

    Ls = sorted({r["L"] for r in rows})
    print(f"loaded {len(rows)} run(s); L values: {Ls}\n")
    if len(Ls) < 2:
        sys.exit("need at least two lattice sizes")

    if a.show:
        grid = sorted({r["m2"] for r in rows})
        lookup = {(r["L"], r["m2"]): r["U"] for r in rows}
        print("  m2      " + "".join(f"{'U(L='+str(L)+')':>10}" for L in Ls))
        for m in grid:
            row = "".join(f"{lookup[(L, m)]:>10.4f}" if (L, m) in lookup else f"{'-':>10}"
                          for L in Ls)
            print(f"  {m:+.3f}  {row}")
        print()

    ordered = 2.0 / (a.ncomp + 2)
    target = ordered / 2.0

    print(f"PRIMARY: halfway crossing per L (U passes {target:.4f}, the midpoint of")
    print(f"         {ordered:.4f} ordered and 0 symmetric)")
    est = []
    for L in Ls:
        r = halfway(rows, L, target)
        if not r:
            print(f"  L={L}: no crossing of {target:.4f} -- curve never spans both phases")
            continue
        near = min(r, key=lambda v: abs(v - (r[0] if len(r) == 1 else np.median(r))))
        flag = "" if len(r) == 1 else f"   [{len(r)} crossings, using nearest to median]"
        print(f"  L={L}: m2 ~ {near:+.4f}{flag}")
        est.append(near)

    if len(est) >= 2:
        print(f"\n  m2_c ~ {np.mean(est):+.4f}  (spread {max(est)-min(est):.4f} across L)")
        print(f"  On a synthetic set with a known crossing at -0.080 this estimator")
        print(f"  returned values within 0.01 of the truth. That is the resolution.")
    elif len(est) == 1:
        print("\n  only one L crossed -- not enough to say anything about L-dependence")

    # diagnostic only
    best = (9.0, None, None)
    for m2c in np.linspace(min(r["m2"] for r in rows), max(r["m2"] for r in rows), 90):
        for nu in np.linspace(a.nu_range[0], a.nu_range[1], 90):
            q = ordering_quality(rows, m2c, nu)
            if q < best[0]:
                best = (q, m2c, nu)
    q, m2c_fit, nu_fit = best
    print(f"\nDIAGNOSTIC ONLY: collapse fit gives m2_c = {m2c_fit:+.4f}, nu = {nu_fit:.2f}")
    print(f"  ({q:.1%} of point pairs inverted)")
    print(f"  Do NOT quote that nu. On a known-answer synthetic set with the same")
    print(f"  grid and noise, different reasonable metrics gave nu between 0.43 and")
    print(f"  1.04. 21 m2 points x 3 L at sigma ~ 0.09 do not constrain nu.")
    print(f"\n  To measure nu you need either far smaller errors (sigma ~ 0.02,")
    print(f"  i.e. ~20x the sweeps) or a much wider spread of L (3, 6, 12, not 3, 4, 5),")
    print(f"  so the scaling variable moves enough to separate the curves.")


if __name__ == "__main__":
    main()
