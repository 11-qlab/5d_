# 5D lattice experiments — source

Code for the first five steps of `5D_Experiment_Design.pdf`. Python 3, numpy,
scipy. Drop the files next to your exp06/exp10 code.

    geometry.py        vectorised + cached Freudenthal P1-FEM geometry   (step 1)
    spectral.py        E11 + E12: spectral dimension, heat-kernel coeffs (steps 2-3)
    entanglement.py    E17: entanglement entropy, Peschel method         (step 8)

Each module runs standalone:

    python3 geometry.py --L 4              # build, validate, cache
    python3 spectral.py                    # free-theory report: run this FIRST
    python3 entanglement.py --selftest     # validate the entropy code

---

## One correction to the PDF, and it matters

The PDF says the spectral-dimension plateau needs L >= 6, preferably 8. **That
is wrong.** I measured it after writing the document.

For the separable finite-difference Laplacian on a `d`-torus,

    Ds_d(sigma) = d * g(sigma)

with **one universal function g, independent of d**. `g` overshoots badly at
short diffusion times — `g(1) = 1.209`, a 21% error — and only approaches 1 for
sigma >> 1, while finite volume spoils it for sigma >~ L^2/10. The two
requirements collide. Measured plateau width, `|Ds - d| < 1% d`:

| L | vertices (d=5) | plateau width |
|---|---|---|
| 6 | 7,776 | 0.01 decades |
| 8 | 32,768 | 0.01 |
| 16 | 1,048,576 | 0.07 |
| 32 | 33,554,432 | 0.39 |
| 48 | 254,803,968 | 0.74 |
| 64 | 1,073,741,824 | 0.99 |

**You need L = 64, i.e. 1.07 billion vertices in 5D, for a single decade.**
At L=6 you have nothing. The absolute measurement is out of reach.

### What to do instead

The width is the same in every dimension but `n = L^d`, so:

| d | L=38 (0.5-decade plateau) | L=64 (1-decade) |
|---|---|---|
| 2 | 1,444 vertices | 4,096 |
| 3 | 54,872 | 262,144 |
| 4 | 2,085,136 | 16,777,216 |
| 5 | 79,235,168 | 1,073,741,824 |

1. **Validate in d=2 at L=38.** A half-decade plateau, 1,444 vertices, seconds.
   `geometry.build_geometry(38, dim=2)` already works.
2. **In 5D, measure relatively.** `spectral.relative_ds()` returns Ds for a
   backreacted run minus the flat baseline at the same L and sigma. The flat
   baseline carries the identical discretisation and finite-volume error, so the
   difference isolates kappa5 and xi. Differences are physics; absolute values
   are not.

E12 has the same problem for the same reason: the continuum heat-kernel
expansion is valid on the same window, so `A1 = 0` on a flat torus is not
verifiable at L <= 6 either. `heat_kernel_fit()` returns the fit residual and a
`trustworthy` flag — a large residual means "not measurable here", not "A1 is
small". Do not read it as a null result.

---

## geometry.py — 29 to 39x faster, verified identical

The original `build_geometry` loops over 120 * L^5 simplices with a 6x6 inverse
each. Only 120 of those inverses are distinct; the rest are copies. This version
computes the 120 and vectorises the assembly.

Verified against exp06's own `build_geometry`:

| L | simplices | original | this | max abs diff |
|---|---|---|---|---|
| 3 | 29,160 | 8.7 s | 0.22 s | 1.1e-13 |
| 4 | 122,880 | 36.3 s | 1.26 s | 1.1e-13 |

M is bit-identical, K agrees to 1e-13 (summation order differs). Simplex counts
match exactly. Extrapolated: L=8 now takes 16 s instead of about four hours.

Results are cached to `~/.cache/nx5_geometry` keyed on (L, dim, sparse), because
K and M do not depend on m2, lambda, xi or kappa5. Override with `NX5_CACHE_DIR`.
`sparse=True` returns scipy CSR matrices — use them for the Monte Carlo, where
only matvecs are needed, and for anything above L=6.

`generalized_spectrum()` is dense only. L=6 (n=7776) is about 0.5 GB per matrix;
L=8 is not reachable this way and needs a Krylov or kernel-polynomial heat trace.
That is the real reason for the relative-measurement strategy above.

## spectral.py

`free_theory_report()` and `recommend()` give the table above for any (d, L) at
no cost. **Run them before any lattice calculation** — they tell you whether your
L can resolve anything at all.

`spectral_dimension()` replaces the fixed `logspace(-3, 2)` grid with one derived
from the spectrum, `10/lambda_max < sigma < 1/(10 lambda_1)`. It raises rather
than returning garbage when that window is empty, which is the case for every
L <= 6 in 5D. `fit_ds()` fits the three-parameter CDT form
`Ds = a - b/(c + sigma)` with errors from the covariance.

## entanglement.py — read the caveat

This is the one genuinely quantum observable in the programme; everything else
you measure is a classical statistical average.

Use the Hamiltonian form, **not** the Euclidean covariance. My first version used
`X = A^-1` and `P = M`, which is the (d+1)-dimensional Euclidean propagator; it
produced an extensive entropy instead of an area law. The 1D self-test caught it.
The correct correlators are `X = 1/2 A^-1/2` and `P = 1/2 A^+1/2` with
`A = K + m2 M`.

Verified invariants (`--selftest`, all pass):

- `S(full system) = 1.1e-12` — the state is pure, every nu = 1/2.
- Massless: S grows with block size.
- Massive: S saturates at 0.2546, independent of thickness — the 1D area law.

**Not verified:** the absolute c=1 coefficient. A block at the edge of an open
chain gave slope 0.158 against the expected 1/6 = 0.167 (fine), but a middle
block gave 0.22 against 1/3 (34% off). I could not resolve that in the time
available. Until someone does, use S2 as a *relative* measure — how it scales
with slab thickness, with m2, with xi and kappa5. The 5D area-law test only
needs `S2` to be independent of slab thickness and proportional to `L^4`; it
does not need the absolute normalisation.

---

## Not written

- **E13, E14** (critical line, xi scan) are parameter grids over your existing
  exp10 runner. No new code — `scan_grids` would be a shell loop over
  `(m2, xi, kappa5)` writing into `results/`, which `analyze_ensembles.py`
  already aggregates.
- **E15, E16** (stability tails, topological sectors) are reanalyses of saved
  configurations. They need your config files, which I do not have. The methods
  are in the PDF, sections 4.5 and 4.6.
- **E18** (conformal mode) is a research-scale change to the sampler, not a
  script.

## Not checked

Everything here ran on a 2 GB sandbox. The L=6 dense spectrum (about 0.5 GB per
matrix plus the eigh workspace) was not executed; the free-theory tables and all
small-L tests were. Run `python3 geometry.py --L 6` on your machine to confirm
the dense path before relying on it.
