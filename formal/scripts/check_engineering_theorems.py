"""Numerical cross-check of the engineering theorems formalised in Lean.

One check per Lean file, against the library where the library implements the
formula. Every check prints one line; the exit code is 0 when all pass. Runs in
a few seconds on an idle machine. From the repository root:
``PYTHONPATH=src python formal/scripts/check_engineering_theorems.py``.

1. ``KalmanUpdate``:
   ``uncertis.inverse.filtering.kalman.linear_gaussian_update`` returns the short
   form ``P - P H' S^-1 H P`` (``joseph_gain``). For random gains the Joseph form
   minus the Kalman one is PSD (``gain_optimal``), and so is ``P - P+``
   (``update_decreases``).
2. ``KalmanScalarRiccati``: the iterates reach ``steady`` with the error ratio
   bounded by ``(R / (Q + R))^2``.
3. ``SamplingTrig``: ``2d + 1`` uniform samples recover the coefficients; with
   ``2d`` samples the witness ``exp(i d t) - exp(-i d t)`` vanishes at every
   sample.
4. ``SparseRecovery``: a Dirac comb attains Donoho-Stark (product ``= N``), and
   random sparse vectors satisfy it.
5. ``MaterialsBounds``: Reuss <= Voigt, the two-phase gap identity, and the
   Weibull size-effect ratio.
6. ``ReliabilityCantelli``: a two-point distribution attains Cantelli's bound,
   and ``beta = 3`` gives ``0.1`` against ``Phi(-3)``.
7. ``OrbitMeanMotion``: ``n'(a)`` against finite differences, the Jensen bias,
   and the Kepler bracket and Lipschitz bound.
8. ``EntryBallistic``: ``uncertis.engineering.aerospace.entry.AllenEggersEntry``
   gives the same peak deceleration for every ballistic coefficient. Its peak
   altitude moves by ``H log(beta_1 / beta_2)``, its heat-flux peak lies ``H log 3``
   higher and scales as ``sqrt(beta)``. A grid search over altitude finds the
   same maximum.
"""

from __future__ import annotations

import math
import sys

import numpy as np

from uncertis.engineering.aerospace.entry import AllenEggersEntry
from uncertis.inverse.filtering.kalman import GaussianState, linear_gaussian_update

FAILED: list[str] = []


def report(name: str, ok: bool, detail: str) -> None:
    """Print one result line and record a failure."""
    print(f"{'PASS' if ok else 'FAIL'} {name}: {detail}")
    if not ok:
        FAILED.append(name)


def check_kalman(rng: np.random.Generator) -> None:
    """Joseph form, gain optimality and covariance decrease."""
    n, m = 4, 2
    a = rng.normal(size=(n, n))
    p = a @ a.T + 0.1 * np.eye(n)
    h = rng.normal(size=(m, n))
    b = rng.normal(size=(m, m))
    r = b @ b.T + 0.1 * np.eye(m)
    upd = linear_gaussian_update(
        GaussianState(tuple([0.0] * n), tuple(map(tuple, p))),
        [0.0] * m,
        tuple([0.0] * m),
        tuple(map(tuple, h)),
        tuple(map(tuple, r)),
    )
    p_lib = np.array(upd.state.covariance)
    s = h @ p @ h.T + r
    k_star = p @ h.T @ np.linalg.inv(s)
    short = p - p @ h.T @ np.linalg.inv(s) @ h @ p
    report(
        "joseph_gain (library)",
        np.max(np.abs(p_lib - short)) < 1e-12,
        f"max |P+_lib - short form| = {np.max(np.abs(p_lib - short)):.1e}",
    )

    def joseph(k: np.ndarray) -> np.ndarray:
        e = np.eye(n) - k @ h
        return e @ p @ e.T + k @ r @ k.T

    worst = min(
        np.linalg.eigvalsh(joseph(k) - joseph(k_star)).min()
        for k in (k_star + rng.normal(size=(n, m)) for _ in range(200))
    )
    report(
        "gain_optimal",
        worst > -1e-10,
        f"min eigenvalue of joseph(K) - joseph(K*) over 200 gains = {worst:.2e}",
    )
    dec = np.linalg.eigvalsh(p - p_lib).min()
    report("update_decreases", dec > -1e-12, f"min eigenvalue of P - P+ = {dec:.2e}")


def check_riccati() -> None:
    """Geometric convergence of the scalar Riccati recursion."""
    q, r = 0.1, 1.0
    steady = (q + math.sqrt(q * q + 4 * q * r)) / 2
    rate = (r / (q + r)) ** 2
    ok, worst = True, 0.0
    for p0 in (0.0, 100.0):
        p = p0 * r / (p0 + r) + q
        for _ in range(60):
            nxt = p * r / (p + r) + q
            if abs(p - steady) > 1e-14:
                ratio = abs(nxt - steady) / abs(p - steady)
                worst = max(worst, ratio)
                ok &= ratio <= rate + 1e-12
            p = nxt
        ok &= abs(p - steady) < 1e-10
    report(
        "riccati_iterate_dist",
        ok,
        f"steady {steady:.6f}, worst error ratio {worst:.4f} <= {rate:.4f}",
    )


def check_sampling(rng: np.random.Generator) -> None:
    """Uniqueness from 2d+1 samples and the 2d-sample witness."""
    d = 3
    ks = np.arange(-d, d + 1)
    c = rng.normal(size=2 * d + 1) + 1j * rng.normal(size=2 * d + 1)
    n_samp = 2 * d + 1
    t = 2 * np.pi * np.arange(n_samp) / n_samp
    a = np.exp(1j * np.outer(t, ks))
    rec = np.linalg.solve(a, a @ c)
    report(
        "trigPoly_eq_of_uniform",
        np.max(np.abs(rec - c)) < 1e-12,
        f"N = {n_samp}: max coefficient error {np.max(np.abs(rec - c)):.1e}",
    )
    t2 = 2 * np.pi * np.arange(2 * d) / (2 * d)
    w = np.exp(1j * d * t2) - np.exp(-1j * d * t2)
    report(
        "trigPoly_uniform_sharp",
        np.max(np.abs(w)) < 1e-12,
        f"N = {2 * d}: max |witness sample| {np.max(np.abs(w)):.1e}",
    )


def check_donoho_stark(rng: np.random.Generator) -> None:
    """Dirac comb attains the bound; random sparse vectors obey it."""
    n = 36
    comb = np.zeros(n)
    comb[::6] = 1.0
    spec = np.fft.fft(comb) / math.sqrt(n)
    supp = int(np.sum(np.abs(comb) > 1e-9)) * int(np.sum(np.abs(spec) > 1e-9))
    report("donoho_stark (comb)", supp == n, f"|supp x| |supp x^| = {supp}, N = {n}")
    worst = n * n
    for _ in range(500):
        x = np.zeros(n, complex)
        idx = rng.choice(n, size=int(rng.integers(1, 6)), replace=False)
        x[idx] = rng.normal(size=idx.size)
        prod = int(np.sum(np.abs(x) > 0)) * int(np.sum(np.abs(np.fft.fft(x)) > 1e-9))
        worst = min(worst, prod)
    report("donoho_stark (random)", worst >= n, f"smallest product {worst} >= {n}")


def check_materials(rng: np.random.Generator) -> None:
    """Voigt-Reuss, the gap identity and the Weibull size effect."""
    worst = math.inf
    for _ in range(1000):
        f = rng.dirichlet(np.ones(4))
        e = rng.uniform(1.0, 400.0, size=4)
        worst = min(worst, float(f @ e - 1.0 / np.sum(f / e)))
    report("reuss_le_voigt", worst >= -1e-12, f"min (Voigt - Reuss) = {worst:.2e}")
    f, e1, e2 = 0.3, 70.0, 400.0
    lhs = f * e1 + (1 - f) * e2 - 1 / (f / e1 + (1 - f) / e2)
    rhs = f * (1 - f) * (e1 - e2) ** 2 / (f * e2 + (1 - f) * e1)
    report("two_phase_gap", abs(lhs - rhs) < 1e-10, f"{lhs:.6f} = {rhs:.6f}")
    v0, s0, m, p = 1.0, 300.0, 10.0, 0.9

    def strength(v: float) -> float:
        return s0 * (v0 / v * -math.log(p)) ** (1 / m)

    ratio = strength(1.0) / strength(10.0)
    surv = math.exp(-(10.0 / v0) * (strength(10.0) / s0) ** m)
    report(
        "strengthQuantile_ratio",
        abs(ratio - 10 ** (1 / m)) < 1e-12 and abs(surv - p) < 1e-12,
        f"strength(1)/strength(10) = {ratio:.4f} = 10^(1/m); survival {surv:.3f}",
    )


def check_cantelli() -> None:
    """Sharpness of Cantelli and the reliability-index bound."""
    v, t = 2.0, 1.5
    q = v / (v + t * t)
    a = t * q / (1 - q)
    mean = q * -t + (1 - q) * a
    var = q * t * t + (1 - q) * a * a
    report(
        "cantelli (sharp)",
        abs(mean) < 1e-12 and abs(var - v) < 1e-12,
        f"two-point law: P(X <= -t) = {q:.4f} = V/(V+t^2), mean {mean:.0e}",
    )
    beta = 3.0
    gauss = 0.5 * math.erfc(beta / math.sqrt(2))
    report(
        "failure_le_of_reliability_index",
        gauss <= 1 / (1 + beta**2),
        f"beta = 3: bound {1 / (1 + beta**2):.3f}, Gaussian Phi(-3) = {gauss:.2e}",
    )


def check_orbit() -> None:
    """Mean motion derivative, Jensen bias and Kepler's equation."""
    mu, a = 398600.4418, 7000.0

    def nmot(x: float) -> float:
        return math.sqrt(mu / x**3)

    hstep = 1e-3
    fd = (nmot(a + hstep) - nmot(a - hstep)) / (2 * hstep)
    exact = -1.5 * nmot(a) / a
    report(
        "hasDerivAt_meanMotion",
        abs(fd - exact) < 1e-9 * abs(exact),
        f"rel. error {abs(fd - exact) / abs(exact):.1e}",
    )
    gh = np.polynomial.hermite_e.hermegauss(15)
    w = gh[1] / gh[1].sum()
    ens = float(np.sum(w * np.array([nmot(a + 10.0 * z) for z in gh[0]])))
    second = 15.0 / 8.0 * nmot(a) / a**2 * 10.0**2
    bias = ens - nmot(a)
    report(
        "meanMotion_jensen",
        bias > 0 and abs(bias - second) < 1e-2 * second,
        f"E n(a) - n(E a) = {bias:.3e} rad/s > 0; (15/8)(n/a^2) Var a = {second:.3e}"
        " (sigma_a = 10 km)",
    )
    ok = True
    for e in (0.1, 0.5, 0.9):
        for mean_anom in np.linspace(-7, 7, 29):
            lo, hi = mean_anom - 1, mean_anom + 1
            for _ in range(200):
                mid = 0.5 * (lo + hi)
                lo, hi = (mid, hi) if mid - e * math.sin(mid) < mean_anom else (lo, mid)
            ok &= abs(lo - mean_anom) <= e + 1e-12
        e1, e2 = 0.3, 0.31
        k1, k2 = e1 - e * math.sin(e1), e2 - e * math.sin(e2)
        ok &= abs(e1 - e2) <= abs(k1 - k2) / (1 - e) + 1e-15
    report("kepler_abs_sub_le, kepler_inverse_lipschitz", ok, "e in {0.1, 0.5, 0.9}")


def check_entry() -> None:
    """Peak deceleration independent of beta; heat-flux peak H log 3 higher."""
    vehicles = [
        AllenEggersEntry(
            ballistic_coefficient=beta,
            flight_path_angle=-math.radians(20.0),
            entry_speed=7500.0,
            nose_radius=0.5,
        )
        for beta in (50.0, 200.0, 800.0)
    ]
    hscale = vehicles[0].atmosphere.scale_height
    peaks = [v.peak_deceleration for v in vehicles]
    bound = 7500.0**2 * math.sin(math.radians(20.0)) / (2 * math.e * hscale)
    report(
        "decel_le (library, independent of beta)",
        max(abs(p - bound) for p in peaks) < 1e-9 * bound,
        f"peak {peaks[0]:.3f} m/s^2 for beta = 50, 200, 800",
    )
    alt = [v.peak_deceleration_altitude for v in vehicles]
    shift = alt[1] - alt[0]
    report(
        "peakAltitude_sub (library)",
        abs(shift - hscale * math.log(50.0 / 200.0)) < 1e-6,
        f"beta 50 -> 200 moves the peak by {shift:.1f} m",
    )
    gap = vehicles[0].peak_heat_flux_altitude - vehicles[0].peak_deceleration_altitude
    qratio = vehicles[1].peak_heat_flux / vehicles[0].peak_heat_flux
    report(
        "heatFlux_peak (library)",
        abs(gap - hscale * math.log(3.0)) < 1e-6 and abs(qratio - 2.0) < 1e-12,
        f"heat-flux peak {gap:.1f} m above (H log 3); q ratio {qratio:.6f} = sqrt(4)",
    )
    v = vehicles[1]
    grid = np.linspace(0.0, 120000.0, 24001)
    best = max(v.deceleration(float(hh)) for hh in grid)
    report(
        "decel_le (grid search)",
        best <= v.peak_deceleration * (1 + 1e-12)
        and best >= v.peak_deceleration * (1 - 1e-6),
        f"max over a 5 m grid {best:.4f} vs {v.peak_deceleration:.4f}",
    )


def main() -> int:
    """Run every check."""
    rng = np.random.default_rng(20261205)
    check_kalman(rng)
    check_riccati()
    check_sampling(rng)
    check_donoho_stark(rng)
    check_materials(rng)
    check_cantelli()
    check_orbit()
    check_entry()
    print(f"{'all checks passed' if not FAILED else 'FAILED: ' + ', '.join(FAILED)}")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
