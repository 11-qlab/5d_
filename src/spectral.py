#!/usr/bin/env python3
"""
E11 + E12: spectral dimension and heat-kernel coefficients, with the
validation that has to come first.

WHAT THIS FILE EXISTS TO PREVENT
--------------------------------
The natural experiment - "measure Ds on the flat torus and check it gives 5" -
cannot be done at any feasible lattice size in five dimensions. For the
separable finite-difference Laplacian,

    Ds_d(sigma) = d * g(sigma)

with ONE universal function g, independent of d. g overshoots badly at short
diffusion times (g(1) = 1.209, a 21% error) and only approaches 1 for
sigma >> 1, while finite volume spoils it for sigma >~ L^2/10. The two
requirements collide:

    |Ds - d| < 1% d over one decade  requires  L = 64

which in five dimensions is 64^5 = 1.07e9 vertices. At L=6 you get 0.02
decades, i.e. nothing.

So this module gives you two honest tools:

  free_theory_report()   the exact free-theory answer for any (d, L), at no
                         cost. Run it BEFORE any lattice calculation to find
                         out whether your L can resolve anything.
  relative_ds()          for 5D, the only measurable quantity: Ds at fixed
                         (L, sigma) as a function of kappa5, compared with
                         the flat baseline. Differences are physics;
                         absolute values are not.

Use D=2 to validate the whole pipeline (L=64 in 2D is 4096 vertices, trivial),
then do 5D relatively.
"""

from __future__ import annotations

import math

import numpy as np

DIM = 5


# --------------------------------------------------------------------------
# 1. free-theory ground truth (analytic, no diagonalisation)
# --------------------------------------------------------------------------

def _fd_dispersion(L, dim):
    """Finite-difference Laplacian eigenvalues on a periodic `dim`-torus.

    lambda(k) = 4 sum_i sin^2(k_i / 2), separable, so the heat trace factorises
    and no diagonalisation is needed at any L.
    """
    k = 2.0 * np.pi * np.arange(L) / L
    return 4.0 * np.sin(k / 2.0) ** 2


def free_theory_ds(dim=DIM, L=8, sigmas=None):
    """Exact Ds(sigma) for the free scalar on a flat `dim`-torus of side L.

    The continuum answer is Ds = dim at every sigma. Whatever this returns that
    differs from dim is the discretisation and finite-volume error, and it is
    exactly the floor under any measurement you make with the FEM operator.
    """
    if sigmas is None:
        sigmas = np.logspace(-1, np.log10(max(L * L, 10) / 4.0), 200)
    lam = _fd_dispersion(L, dim)
    # P(sigma) = (1/L^d) (sum_k exp(-sigma lambda))^d
    p1 = np.array([np.sum(np.exp(-s * lam)) / L for s in sigmas])
    with np.errstate(divide="ignore", invalid="ignore"):
        ds = -2.0 * dim * np.gradient(np.log(p1), np.log(sigmas))
    return np.asarray(sigmas), np.asarray(ds)


def plateau_width(dim=DIM, L=8, tol=0.01):
    """Width in decades of the longest sigma interval with |Ds - dim| < tol*dim."""
    sigmas, ds = free_theory_ds(dim, L)
    ok = np.abs(ds - dim) < tol * dim
    best = cur = 0
    for v in ok:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    if best < 2:
        return 0.0
    return float(np.log10(sigmas[1] / sigmas[0]) * (best - 1))


def free_theory_report(dims=(2, 3, 4, 5), Ls=(4, 6, 8, 12, 16, 24, 32, 48, 64)):
    """Table of usable plateau width against (dim, L). Run this first."""
    rows = []
    for d in dims:
        for L in Ls:
            w = plateau_width(d, L)
            rows.append({"dim": d, "L": L, "vertices": L ** d,
                         "plateau_decades": round(w, 3),
                         "usable": w >= 0.5})
    return rows


def recommend(dim=DIM, want_decades=0.5, max_L=64):
    """Smallest L whose free-theory plateau is at least `want_decades` wide."""
    for L in range(3, max_L + 1):
        if plateau_width(dim, L) >= want_decades:
            return L
    return None


# --------------------------------------------------------------------------
# 2. spectral dimension from a computed spectrum
# --------------------------------------------------------------------------

def spectral_dimension(eig, dim=DIM, n_sigma=80, window=10.0, eig_tol=1e-8):
    """Ds(sigma) from a full spectrum of the generalized problem K v = lam M v.

    The sigma grid is placed on the physically meaningful window
    10/lambda_max < sigma < 1/(10 lambda_1) instead of a fixed logspace(-3, 2).
    With the old fixed grid and lambda_max ~ 105, the first point sat at
    sigma*lambda_max = 0.105, deep inside the lambda_max-saturated regime where
    Ds is meaningless.
    """
    eig = np.asarray(eig, dtype=np.float64)
    eig = eig[eig > eig_tol] if np.any(eig > eig_tol) else eig
    lam1 = float(eig[eig > eig_tol][0]) if np.any(eig > eig_tol) else 1.0
    lmax = float(eig[-1])
    if lmax <= 0 or lam1 <= 0:
        raise ValueError("Spectrum has no positive eigenvalues.")

    lo = window / lmax
    hi = 1.0 / (window * lam1)
    if hi <= lo:
        raise ValueError(
            f"No physical window: 10/lambda_max = {lo:.3e} exceeds "
            f"1/(10 lambda_1) = {hi:.3e}. lambda_max/lambda_1 = {lmax/lam1:.1f}; "
            f"you need this above {100*window}. Use a larger L, or use "
            f"relative_ds() instead of an absolute measurement."
        )

    sigmas = np.logspace(np.log10(lo), np.log10(hi), n_sigma)
    p = np.array([np.mean(np.exp(-s * eig)) for s in sigmas])
    ds = -2.0 * np.gradient(np.log(p), np.log(sigmas))
    return {
        "sigmas": sigmas,
        "return_probability": p,
        "Ds": ds,
        "lambda_1": lam1,
        "lambda_max": lmax,
        "ratio": lmax / lam1,
        "window": (lo, hi),
    }


def fit_ds(sigmas, ds):
    """Fit Ds(sigma) = a - b/(c + sigma), the form used in the CDT literature.

    a is Ds at large sigma, a - b/c is Ds as sigma -> 0. Returns the parameters
    with a covariance-based standard error each.
    """
    from scipy.optimize import curve_fit

    def model(s, a, b, c):
        return a - b / (c + s)

    a0 = float(np.nanmax(ds))
    b0 = float(max(a0 - np.nanmin(ds), 1e-6)) * float(np.median(sigmas))
    c0 = float(np.median(sigmas))
    p0 = [a0, b0, c0]
    bounds = ([-np.inf, -np.inf, 0.0], [np.inf, np.inf, np.inf])

    popt, pcov = curve_fit(model, sigmas, ds, p0=p0, bounds=bounds, maxfev=20000)
    perr = np.sqrt(np.abs(np.diag(pcov)))
    resid = ds - model(sigmas, *popt)
    return {
        "a_large_sigma": float(popt[0]), "a_err": float(perr[0]),
        "b": float(popt[1]), "b_err": float(perr[1]),
        "c": float(popt[2]), "c_err": float(perr[2]),
        "Ds_sigma_to_zero": float(popt[0] - popt[1] / popt[2]),
        "rms_residual": float(np.sqrt(np.mean(resid ** 2))),
    }


def relative_ds(eig_flat, eig_run, dim=DIM, n_sigma=60):
    """Ds(sigma) for a backreacted run relative to the flat baseline.

    This is the only spectral-dimension statement that is measurable in 5D at
    feasible L: the flat baseline carries the same discretisation and finite
    volume error, so the difference isolates the effect of kappa5 and xi.
    """
    a = spectral_dimension(eig_flat, dim, n_sigma)
    b = spectral_dimension(eig_run, dim, n_sigma)
    # Interpolate onto a common grid in log sigma.
    lo = max(a["window"][0], b["window"][0])
    hi = min(a["window"][1], b["window"][1])
    if hi <= lo:
        raise ValueError("Baselines have no overlapping sigma window.")
    s = np.logspace(np.log10(lo), np.log10(hi), n_sigma)
    da = np.interp(np.log(s), np.log(a["sigmas"]), a["Ds"])
    db = np.interp(np.log(s), np.log(b["sigmas"]), b["Ds"])
    return {"sigmas": s, "Ds_flat": da, "Ds_run": db, "delta": db - da}


# --------------------------------------------------------------------------
# 3. E12: heat-kernel coefficients
# --------------------------------------------------------------------------

def heat_kernel_fit(eig, dim=DIM, s_lo=None, s_hi=None, n_fit=40):
    """Fit Tr exp(-sigma Delta) = (4 pi sigma)^(-d/2) (A0 + A1 sigma + A2 sigma^2).

    A0 is the volume, A1 = (1/6) integral R dV, A2 collects the curvature-squared
    invariants. On a flat torus A1 and A2 vanish, so the fitted values are a
    direct measurement of the discretisation's spurious curvature.

    The fit is only as good as the window. The residual RMS is returned so you
    can see whether it is meaningful: on the continuum expansion's validity
    window you need sigma >> 1 and sigma << L^2, which in 5D is out of reach.
    Treat a large residual as "A1 is not measurable here", not as "A1 is small".
    """
    from scipy.optimize import least_squares

    eig = np.asarray(eig, dtype=np.float64)
    lmax = float(eig[-1])
    lam1 = float(eig[eig > 1e-8][0]) if np.any(eig > 1e-8) else 1.0
    s_lo = s_lo if s_lo is not None else 1.0 / lmax
    s_hi = s_hi if s_hi is not None else 1.0 / lam1

    sig = np.logspace(np.log10(s_lo), np.log10(s_hi), n_fit)
    trace = np.array([np.sum(np.exp(-s * eig)) for s in sig])

    # y(sigma) = (4 pi sigma)^{d/2} Tr exp(-sigma Delta) = A0 + A1 sigma + A2 sigma^2
    y = (4.0 * np.pi * sig) ** (dim / 2.0) * trace

    def resid(p):
        return (p[0] + p[1] * sig + p[2] * sig ** 2 - y) / np.maximum(np.abs(y), 1e-300)

    sol = least_squares(resid, x0=[float(y[0]), 0.0, 0.0], method="lm", max_nfev=20000)
    r = resid(sol.x)
    return {
        "A0": float(sol.x[0]),
        "A1": float(sol.x[1]),
        "A2": float(sol.x[2]),
        "sigma_window": (float(s_lo), float(s_hi)),
        "rms_relative_residual": float(np.sqrt(np.mean(r ** 2))),
        "n_modes": int(len(eig)),
        "A1_over_A0_pow": float(sol.x[1] / max(abs(sol.x[0]), 1e-300) ** (6.0 / 5.0)),
        "trustworthy": bool(np.sqrt(np.mean(r ** 2)) < 1e-3),
    }


if __name__ == "__main__":
    import json

    print("Free-theory plateau width (decades where |Ds - d| < 1% d):\n")
    print(f"{'dim':>4} {'L':>5} {'vertices':>14} {'decades':>9}  usable")
    for row in free_theory_report():
        print(f"{row['dim']:>4} {row['L']:>5} {row['vertices']:>14,} "
              f"{row['plateau_decades']:>9.2f}  {'yes' if row['usable'] else 'no'}")
    print()
    for d in (2, 3, 4, 5):
        for w in (0.5, 1.0):
            L = recommend(d, want_decades=w)
            print(f"dim={d}: smallest L with a {w}-decade plateau = {L}"
                  + (f"  ({L**d:,} vertices)" if L else "  (none up to L=64)"))
    print()
    print(json.dumps({"note": "run free_theory_report() before any lattice run"},
                     indent=2))
