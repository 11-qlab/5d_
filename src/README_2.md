# 5D lattice project — complete source

A runnable O(N) lattice field theory on the 5D Freudenthal P1-FEM torus, plus the
analysis that turns it into the experiments in `5D_Experiment_Design.pdf`.

    geometry.py       vectorised + cached FEM geometry, spectrum        (29-39x faster)
    field.py          O(N) action, Metropolis, observables              (N=1 == exp06)
    runner.py         experiment runner, grids, exp10-compatible output
    spectral.py       E11 + E12: spectral dimension, heat-kernel coeffs
    entanglement.py   E17: entanglement entropy (Peschel method)

Python 3, numpy, scipy. `analyze_ensembles.py` (delivered separately) reads the
runner's output unchanged.

## Quick start

    python3 geometry.py --L 4                  # build + validate + cache
    python3 spectral.py                        # free-theory report: run FIRST
    python3 field.py --selftest --exp06 ./exp06.py   # N=1 reproduces exp06
    python3 entanglement.py --selftest         # entropy invariants

    python3 runner.py --L 3 --N 1 --m2 -0.5 --lam 1.0 --sweeps 2000
    python3 runner.py --L 3 --N 4 --m2 -0.5 --lam 1.0 --sweeps 2000   # O(4) Higgs sector
    python3 runner.py --grid e14_xi --L 3 --N 1 --sweeps 100000 --out results
    python3 analyze_ensembles.py --root results

---

## 1. The O(4) Higgs sector

`--N 4` runs four real components with an O(4)-symmetric quartic, which is the
SU(2) Higgs doublet written as a linear sigma model:

    S = 1/2 sum_a phi_a^T K phi_a + 1/2 sum_a (m2 M + xi R M) phi_a.phi_a
      + lam/24 sum_i w_i (phi_i.phi_i)^2

N=1 is exp06's phi^4. Verified: with the same seed, N=1 reproduces exp06's
trajectory **bit for bit** — identical field, identical acceptance, action to
5.7e-14.

What this can and cannot tell you:

| | |
|---|---|
| Can | order of the transition, critical m2, the O(N) Binder cumulant, xi dependence |
| Cannot | W/Z masses, the top Yukawa, the physical 125 GeV Higgs mass, neutrino anything |

Gauge fields and fermions are absent, so this is the scalar sector only. And the
lattice is 5D; the world is 4D. Treat it as a model.

**The one real result this could reproduce.** The Standard Model electroweak
transition is first order only below m_H ≈ 72.4 ± 1.7 GeV and a crossover above
it — which is why the observed 125 GeV Higgs rules out standard electroweak
baryogenesis. That number came from 4D lattice simulations *with gauge fields*.
You cannot reach it here; you can reach the analogous endpoint in the pure O(4)
scalar sector.

## 2. Two corrections you need before running anything

**(a) The spectral-dimension plateau needs L = 64, not L = 6.** The PDF said 6.
It is wrong by an order of magnitude. For the separable lattice Laplacian
`Ds_d(sigma) = d * g(sigma)` with one universal `g`, independent of d. `g(1) =
1.209` — a 21% error — and it only approaches 1 for sigma >> 1, while finite
volume spoils sigma >~ L^2/10:

| L | vertices (d=5) | plateau width |
|---|---|---|
| 6 | 7,776 | 0.01 decades |
| 16 | 1,048,576 | 0.07 |
| 32 | 33,554,432 | 0.39 |
| 64 | 1,073,741,824 | 0.99 |

So: validate in **d=2 at L=38** (1,444 vertices, half-decade plateau, seconds —
`geometry.build_geometry(38, dim=2)` works today), then in 5D use
`spectral.relative_ds()`, which differences against the flat baseline at the
same L and sigma so the discretisation error cancels. E12's `A1 = 0` null test
has the same limitation; `heat_kernel_fit()` returns a `trustworthy` flag — a
large residual means "not measurable here", not "A1 is small".

**(b) xi does nothing on a flat lattice.** xi enters only through `xi R phi^2`,
and R = 0 on a flat torus, so a xi scan at kappa5 = 0 returns N identical runs.
My first version of the `e14_xi` grid did exactly that and produced eight
identical points. The runner now refuses to start a xi grid with kappa5 = 0
everywhere. This is the trap: you would have concluded "no feature at xi_c =
3/16" from a scan that could not possibly see one.

## 3. What is rigorous and what is a placeholder

| | |
|---|---|
| **Rigorous** | flat geometry, O(N) action and sampler, every observable, all analysis |
| **Placeholder** | `runner.toy_curvature()` — the kappa5 backreaction |

`toy_curvature()` returns `kappa5 * (phi^2 - <phi^2>)` per site. It is not
derived from any action and **must not be reported as a physical result**. It
exists so the pipeline runs end to end with a non-zero `xi R phi^2`. Replace it
with exp10's model by assigning `curv` from your own backreaction; nothing else
changes.

Two practical notes on it:

- **kappa5 = 1.0 nearly freezes the field.** At L=3, kappa5=1.0 gives n_eff = 3.2
  out of 80 measurements, so `sem_phi2` is 32% of `mean_phi2`. The scale is
  arbitrary; start at kappa5 ≈ 0.1 and calibrate.
- **Negative xi with this term is unbounded.** `xi kappa5 (phi^2 - <phi^2>)
  phi^2` is stabilising for xi > 0 and destabilising for xi < 0. That is E15
  (section 4.5 of the PDF) in miniature: find the kappa5 where the tail exponent
  crosses 2 and discard everything above it.

## 4. Output layout

`runner.py` writes what `analyze_ensembles.py` already reads:

    results/<run>/observables.csv    sweep,action,magnetization,phi2,phi4,acceptance
    results/<run>/correlator.csv     distance_squared,distance,correlation
    results/<run>/summary.json       exp10 schema + extras
    results/<run>/geometry_tests.json

Verified: `python3 analyze_ensembles.py --root results` aggregates a runner grid
and reports `mean_phi2`, `sem_phi2`, `n_eff_phi2`, `binder_cumulant`,
`mean_curv_phi2_cov`, `tau_converged`.

`mean_n5` and `std_n5` are `None` and there is no `n5` column: an O(N) scalar on
a fixed 5D lattice has no topological charge, and I would not invent one. If your
exp10 defined n5, put that definition back and the analyzer picks it up.
`mean_acc_25` / `mean_acc_52` are `None` — exp10's two-acceptance diagnostic is
not reproduced here.

## 5. Geometry: 29 to 39x faster, verified identical

Only 120 of the 120*L^5 local matrix inverses are distinct; the original looped
over all of them. Verified against exp06's own `build_geometry`:

| L | simplices | original | this | max abs diff |
|---|---|---|---|---|
| 3 | 29,160 | 8.7 s | 0.22 s | 1.1e-13 |
| 4 | 122,880 | 36.3 s | 1.26 s | 1.1e-13 |

M is bit-identical, K agrees to 1e-13 (summation order). L=8 goes from about
four hours to 16 s. Cached to `~/.cache/nx5_geometry` keyed on (L, dim, sparse) —
K and M do not depend on m2, lam, xi or kappa5. `NX5_CACHE_DIR` overrides.
`sparse=True` gives scipy CSR matrices for the Monte Carlo.

`generalized_spectrum()` is dense only: L=6 is ~0.5 GB per matrix, L=8 is out of
reach and needs a Krylov or kernel-polynomial heat trace.

## 6. Entanglement entropy — read the caveat

`X = 1/2 A^-1/2`, `P = 1/2 A^+1/2` with `A = K + m2 M`. **Not** `X = A^-1` and
`P = M` — that is the Euclidean propagator and gives extensive entropy instead
of an area law. My first version made that mistake; the 1D self-test caught it.

Verified: `S(full) = 1.1e-12` (pure state), S grows with block size when
massless, saturates at 0.2546 when massive.

**Not verified:** the absolute c=1 coefficient. An edge block gives slope 0.158
against 1/6 = 0.167 (fine); a middle block gives 0.22 against 1/3 (34% off). Use
S2 as a relative measure — the 5D area-law test only needs thickness
independence and L^4 scaling.

## 7. Not built

- **E15** stability tails and **E16** topological sectors: reanalyses of saved
  configurations, which I do not have. Methods in PDF sections 4.5 and 4.6.
  The toy backreaction note above is the cheap version of E15.
- **E18** conformal mode: a research-scale change to the sampler.
- **Gauge fields, fermions, 4D**: the things that would make this the Standard
  Model. Not started, and not small.

## 8. Not checked

Everything ran on a 2 GB sandbox. The L=6 dense spectrum (~0.5 GB per matrix
plus the eigh workspace) was not executed; the free-theory tables and all small-L
tests were. Run `python3 geometry.py --L 6` on your machine to confirm that path.
The E13 and O(4) grids were generated but only smoke-tested at 300-400 sweeps —
not at production length, so none of the numbers above are physics results.
