"""Numerical cross-check of the orbital-mechanics and rocket Lean theorems.

One block per Lean file. Every check prints one line; the exit code is 0 when all
pass. From the repository root:
``PYTHONPATH=src python formal/scripts/check_orbital_mechanics.py``.

1. ``RocketEquation``: ``rocket_equation_delta_v`` equals ``v_e ln(m0/mf)``
   (``tsiolkovsky``); ``vertical_burn_closed_form`` satisfies the thrust equation
   ``v' = v_e mdot/(m0 - mdot t) - g`` and ``h' = v`` by central differences
   (``hasDerivAt_burnSpeed``, ``hasDerivAt_burnAltitude``) and its burnout speed is
   ``Delta v - g t_b`` (``burnSpeed_burnout``); equal staging increases with the
   number of stages towards ``-(1 - eps) v_e ln P`` (``equalStaging_mono``,
   ``tendsto_equalStaging``).
2. ``TwoBodyConservation`` (planar part): for ``orbital_elements`` the radicand
   ``1 + 2 E H^2/mu^2`` equals the sum of squares ``(1 - k cos^2 g)^2 +
   (k cos g sin g)^2`` with ``k = r v^2/mu`` (``radicand_eq``),
   ``r_p <= r <= r_a`` (``periapsis_le``, ``le_apoapsis``) and ``r_p + r_a = 2a``
   (``periapsis_add_apoapsis``, ``sma_eq``), ``bound`` agrees with a finite
   apogee near the escape speed (``ecc_lt_one_iff``). On near-circular orbits, where
   ``sqrt(1 + 2 E H^2/mu^2)`` cancels, the library's eccentricity must be as
   accurate against 60-digit arithmetic as the sum-of-squares form (the library
   evaluates that form since ADR-0476).
3. ``SmaGradient``: ``semi_major_axis_gradient`` agrees with central differences of
   ``a = 1/(2/r - v.v/mu)`` (``hasDerivAt_sma_position``, ``hasDerivAt_sma_velocity``).
4. ``KeplerIteration``: on a grid, one Newton step obeys
   ``|N(E) - E*| <= e/(2(1-e)) |E - E*|^2`` (``newton_error_sharp``) and the iterates
   from ``E0 = M`` obey ``newton_error_from_M`` and converge for ``e < sqrt 3 - 1``
   (``newton_tendsto_from_M``); the fixed-point iterates obey ``iterate_error_from_M``.
5. ``TwoBodyConservation`` / ``VirialKepler``: an accurate integration of the Kepler
   problem keeps ``h``, ``E`` and the Laplace-Runge-Lenz vector ``A``
   (``lrl_conserved``),
   ``|A|^2 = mu^2 + 2 E |h|^2`` (``lrl_sq``), and over one period
   ``int |v|^2 dt = int mu/r dt`` (``virial_periodic``).
6. ``RigidBodyEuler``: ``simulate_rates`` with zero torque keeps ``rotational_energy``,
   ``|angular_momentum|^2`` and the transverse invariant (``energy_conserved``,
   ``momentum_conserved``, ``transverse_conserved``), and follows the closed-form
   separatrix (``separatrix_solution``, ``separatrix_constants``).
"""

from __future__ import annotations

import math
import sys

import numpy as np
from scipy.integrate import solve_ivp

from uncertis.engineering.aerospace.ascent import (
    EARTH_MU,
    EARTH_RADIUS,
    STANDARD_GRAVITY,
    orbital_elements,
    rocket_equation_delta_v,
    vertical_burn_closed_form,
)
from uncertis.engineering.aerospace.orbit_uncertainty import semi_major_axis_gradient
from uncertis.inverse.identification.inertia import (
    angular_momentum,
    rotational_energy,
    simulate_rates,
)

FAILURES: list[str] = []


def check(name: str, ok: bool, detail: str) -> None:
    """Print one result line and record a failure."""
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")
    if not ok:
        FAILURES.append(name)


def rocket() -> None:
    """Block 1."""
    worst = 0.0
    for isp in (250.0, 311.0, 450.0):
        for ratio in (1.1, 2.0, 5.0, 12.0):
            dv = rocket_equation_delta_v(isp, 1000.0 * ratio, 1000.0)
            closed = isp * STANDARD_GRAVITY * math.log(ratio)
            worst = max(worst, abs(dv - closed) / closed)
    check("tsiolkovsky", worst < 1e-14, f"max relative difference {worst:.1e}")

    isp, m0, mdot, g = 300.0, 5.0e4, 200.0, STANDARD_GRAVITY
    ve = isp * STANDARD_GRAVITY
    worst_v = worst_h = 0.0
    for t in (1.0, 30.0, 100.0, 200.0):
        step = 1e-3
        v_p, h_p = vertical_burn_closed_form(isp, m0, mdot, t + step, gravity=g)
        v_m, h_m = vertical_burn_closed_form(isp, m0, mdot, t - step, gravity=g)
        v_0, _ = vertical_burn_closed_form(isp, m0, mdot, t, gravity=g)
        dv = (v_p - v_m) / (2 * step)
        dh = (h_p - h_m) / (2 * step)
        worst_v = max(worst_v, abs(dv - (ve * mdot / (m0 - mdot * t) - g)) / abs(dv))
        worst_h = max(worst_h, abs(dh - v_0) / max(abs(v_0), 1.0))
    check(
        "burnSpeed/burnAltitude ODE",
        worst_v < 1e-6 and worst_h < 1e-6,
        f"relative residuals v' {worst_v:.1e}, h' {worst_h:.1e}",
    )

    t_b = 200.0
    v_b, _ = vertical_burn_closed_form(isp, m0, mdot, t_b, gravity=g)
    dv_ideal = rocket_equation_delta_v(isp, m0, m0 - mdot * t_b)
    gap = abs(v_b - (dv_ideal - g * t_b))
    check(
        "burnSpeed_burnout",
        gap < 1e-9 * dv_ideal,
        f"|v(t_b) - (dv - g t_b)| = {gap:.1e}",
    )

    eps, ratio = 0.1, 20.0

    def staged(n: int) -> float:
        p = ratio ** (1.0 / n)
        return -n * ve * math.log(eps + (1.0 - eps) / p)

    values = [staged(n) for n in range(1, 41)]
    limit = (1.0 - eps) * ve * math.log(ratio)
    increasing = all(b > a for a, b in zip(values, values[1:], strict=False))
    check(
        "equalStaging_mono/tendsto",
        increasing and values[-1] < limit and limit - staged(10**6) < 1e-2,
        f"n = 1, 2, 40: {values[0]:.1f}, {values[1]:.1f}, {values[-1]:.1f} m/s;"
        f" limit {limit:.1f} m/s",
    )


def elements() -> None:
    """Block 2."""
    rng = np.random.default_rng(20261206)
    worst_rad = 0.0
    order_ok = True
    worst_sum = 0.0
    for _ in range(400):
        h = rng.uniform(150e3, 2.0e6)
        r = EARTH_RADIUS + h
        v_circ = math.sqrt(EARTH_MU / r)
        v = rng.uniform(0.75, 1.35) * v_circ
        gamma = rng.uniform(-1.2, 1.2)
        el = orbital_elements(h, v, gamma)
        k = r * v * v / EARTH_MU
        squares = (1 - k * math.cos(gamma) ** 2) ** 2 + (
            k * math.cos(gamma) * math.sin(gamma)
        ) ** 2
        radicand = 1 + 2 * el.specific_energy * el.angular_momentum**2 / EARTH_MU**2
        worst_rad = max(worst_rad, abs(radicand - squares))
        order_ok &= el.perigee_radius <= r * (1 + 1e-12)
        if el.bound:
            order_ok &= r <= el.apogee_radius * (1 + 1e-12)
            worst_sum = max(
                worst_sum,
                abs(el.perigee_radius + el.apogee_radius - 2 * el.semi_major_axis)
                / el.semi_major_axis,
            )
    check(
        "radicand_eq",
        worst_rad < 1e-12,
        f"max |radicand - sum of squares| {worst_rad:.1e}",
    )
    check("periapsis_le/le_apoapsis", order_ok, "r_p <= r <= r_a on 400 random states")
    check(
        "periapsis_add_apoapsis",
        worst_sum < 1e-12,
        f"max |r_p + r_a - 2a|/a {worst_sum:.1e}",
    )

    escape_bad = 0
    for _ in range(20000):
        h = rng.uniform(1e5, 5e6)
        r = EARTH_RADIUS + h
        v = math.sqrt(2.0 * EARTH_MU / r) * (
            1.0 + rng.choice((-1.0, 1.0)) * 10.0 ** rng.uniform(-16.0, -9.0)
        )
        el = orbital_elements(h, v, rng.uniform(-1.2, 1.2))
        escape_bad += el.bound != math.isfinite(el.apogee_radius)
    check(
        "ecc_lt_one_iff (bound flag vs finite apogee)",
        escape_bad == 0,
        f"{escape_bad} of 20000 states within 1e-9 of the escape speed disagree",
    )

    try:
        import mpmath
    except ImportError:
        print("INFO  near-circular accuracy skipped: mpmath not installed")
        return
    mpmath.mp.dps = 60
    for delta in (1e-4, 1e-6, 1e-8):
        worst_lib = worst_hyp = 0.0
        for h in (200e3, 800e3, 3.0e6, 2.0e7):
            r = EARTH_RADIUS + h
            v = math.sqrt(EARTH_MU / r) * (1 + delta)
            gamma = 1e-3 * delta
            el = orbital_elements(h, v, gamma)
            k_mp = (
                (mpmath.mpf(EARTH_RADIUS) + mpmath.mpf(h))
                * mpmath.mpf(v) ** 2
                / mpmath.mpf(EARTH_MU)
            )
            c_mp, s_mp = mpmath.cos(mpmath.mpf(gamma)), mpmath.sin(mpmath.mpf(gamma))
            exact = mpmath.sqrt((1 - k_mp * c_mp**2) ** 2 + (k_mp * c_mp * s_mp) ** 2)
            k = r * v * v / EARTH_MU
            hyp = math.hypot(
                1 - k * math.cos(gamma) ** 2, k * math.cos(gamma) * math.sin(gamma)
            )
            worst_lib = max(worst_lib, float(abs(el.eccentricity - exact) / exact))
            worst_hyp = max(worst_hyp, float(abs(hyp - exact) / exact))
        check(
            f"orbital_elements near-circular (e near {2 * delta:.0e})",
            worst_lib <= 4.0 * worst_hyp + 1e-15,
            f"relative error of the library {worst_lib:.1e},"
            f" of the sum-of-squares form {worst_hyp:.1e}",
        )


def sma_gradient() -> None:
    """Block 3."""
    mu = 398600.4418

    def sma(state: np.ndarray) -> float:
        r = math.sqrt(float(state[:3] @ state[:3]))
        return 1.0 / (2.0 / r - float(state[3:] @ state[3:]) / mu)

    worst = 0.0
    rng = np.random.default_rng(7)
    for _ in range(50):
        pos = rng.normal(size=3)
        pos *= rng.uniform(6800.0, 20000.0) / np.linalg.norm(pos)
        vel = rng.normal(size=3)
        vel *= (
            rng.uniform(0.6, 1.25)
            * math.sqrt(mu / np.linalg.norm(pos))
            / np.linalg.norm(vel)
        )
        state = np.concatenate([pos, vel])
        grad = np.array(semi_major_axis_gradient(pos, vel, mu))
        fd = np.empty(6)
        for i in range(6):
            step = 1e-6 * max(abs(state[i]), 1.0)
            up, dn = state.copy(), state.copy()
            up[i] += step
            dn[i] -= step
            fd[i] = (sma(up) - sma(dn)) / (2 * step)
        worst = max(worst, float(np.max(np.abs(grad - fd) / np.max(np.abs(fd)))))
    check(
        "hasDerivAt_sma_position/velocity",
        worst < 1e-6,
        f"max relative difference {worst:.1e}",
    )


def solve_kepler(e: float, m: float) -> float:
    """Solve ``E - e sin E = M`` by bisection on ``[M - e, M + e]``."""
    lo, hi = m - e, m + e
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if mid - e * math.sin(mid) - m < 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def newton(e: float, m: float, x: float) -> float:
    """One Newton step of the Lean definition."""
    return x - (x - e * math.sin(x) - m) / (1 - e * math.cos(x))


def kepler() -> None:
    """Block 4."""
    worst_ratio = 0.0
    for e in np.linspace(0.0, 0.95, 20):
        c = e / (2 * (1 - e))
        for m in np.linspace(-3.0, 3.0, 25):
            es = solve_kepler(e, m)
            for x in np.linspace(es - 2.0, es + 2.0, 41):
                err0 = abs(x - es)
                if err0 < 1e-6:
                    continue
                err1 = abs(newton(e, m, x) - es)
                if c > 0:
                    worst_ratio = max(worst_ratio, err1 / (c * err0**2))
    check(
        "newton_error_sharp",
        worst_ratio <= 1 + 1e-9,
        f"max err1/(c err0^2) {worst_ratio:.3f}",
    )

    threshold = math.sqrt(3) - 1
    ok = True
    worst_iter = 0
    for e in np.linspace(0.05, threshold - 1e-3, 12):
        c = e / (2 * (1 - e))
        q = e * e / (2 * (1 - e))
        for m in np.linspace(-math.pi, math.pi, 61):
            es = solve_kepler(e, m)
            x = m
            for k in range(6):
                ok &= c * abs(x - es) <= q ** (2**k) + 1e-15
                x = newton(e, m, x)
            worst_iter = max(worst_iter, abs(x - es))
    check(
        "newton_error_from_M/newton_tendsto_from_M",
        ok and worst_iter < 1e-12,
        f"bound holds for k < 6; error after 6 steps {worst_iter:.1e} (e < sqrt 3 - 1)",
    )

    ok_fp = True
    for e in (0.1, 0.5, 0.9):
        for m in np.linspace(-3.0, 3.0, 13):
            es = solve_kepler(e, m)
            x = m
            for k in range(30):
                ok_fp &= abs(x - es) <= e ** (k + 1) + 1e-15
                x = m + e * math.sin(x)
    check("iterate_error_from_M", ok_fp, "|g^k(M) - E*| <= e^(k+1) for k < 30")


def two_body() -> None:
    """Block 5."""
    mu = 1.0
    r0 = np.array([1.0, 0.0, 0.1])
    v0 = np.array([0.0, 1.15, 0.2])

    def rhs(_t: float, y: np.ndarray) -> np.ndarray:
        r = y[:3]
        return np.concatenate([y[3:], -mu * r / np.linalg.norm(r) ** 3])

    energy0 = 0.5 * v0 @ v0 - mu / np.linalg.norm(r0)
    period = 2 * math.pi * (-mu / (2 * energy0)) ** 1.5 / math.sqrt(mu)
    sol = solve_ivp(
        rhs,
        (0.0, period),
        np.concatenate([r0, v0]),
        rtol=1e-12,
        atol=1e-13,
        dense_output=True,
    )

    def invariants(y: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
        r, v = y[:3], y[3:]
        h = np.cross(r, v)
        e = 0.5 * v @ v - mu / np.linalg.norm(r)
        a = np.cross(v, h) - mu * r / np.linalg.norm(r)
        return h, e, a

    h0, e0, a0 = invariants(sol.y[:, 0])
    drift = 0.0
    for j in range(sol.y.shape[1]):
        h, e, a = invariants(sol.y[:, j])
        drift = max(
            drift,
            float(np.max(np.abs(h - h0))),
            abs(e - e0),
            float(np.max(np.abs(a - a0))),
        )
    check(
        "angMom/energy/lrl_conserved",
        drift < 1e-9,
        f"max drift over one period {drift:.1e}",
    )
    gap = abs(a0 @ a0 - (mu**2 + 2 * e0 * (h0 @ h0)))
    check("lrl_sq", gap < 1e-14, f"| |A|^2 - mu^2 - 2E|h|^2 | = {gap:.1e}")

    ts = np.linspace(0.0, period, 20001)
    ys = sol.sol(ts)
    speed2 = np.sum(ys[3:] ** 2, axis=0)
    inv_r = mu / np.linalg.norm(ys[:3], axis=0)
    integral = np.trapezoid(speed2 - inv_r, ts)
    scale = np.trapezoid(inv_r, ts)
    check(
        "virial_periodic",
        abs(integral) < 1e-7 * scale,
        f"int (|v|^2 - mu/r) dt = {integral:.1e} (int mu/r = {scale:.3f})",
    )


def rigid_body() -> None:
    """Block 6."""
    i1, i2, i3 = 3.0, 2.0, 1.0
    inertia = [[i1, 0.0, 0.0], [0.0, i2, 0.0], [0.0, 0.0, i3]]
    w0 = (0.3, -1.0, 0.2)
    dt, n = 0.01, 2000
    rates = simulate_rates(
        inertia, [(0.0, 0.0, 0.0)] * n, dt, initial_rate=w0, substeps=4
    )

    def transverse(w: tuple[float, ...]) -> float:
        return i2 * (i1 - i2) * w[1] ** 2 + i3 * (i1 - i3) * w[2] ** 2

    t0 = rotational_energy(inertia, w0)
    l0 = sum(c * c for c in angular_momentum(inertia, w0))
    v0 = transverse(w0)
    drift = max(
        max(
            abs(rotational_energy(inertia, w) - t0) / t0,
            abs(sum(c * c for c in angular_momentum(inertia, w)) - l0) / l0,
            abs(transverse(w) - v0) / v0,
        )
        for w in rates
    )
    check(
        "energy/momentum/transverse_conserved",
        drift < 1e-8,
        f"max relative drift over {n * dt:.0f} s {drift:.1e}",
    )

    r = math.sqrt((i1 - i2) * (i2 - i3) * i1 * i3)
    q = math.sqrt((i1 - i3) * (i1 - i2) * i2 * i3)
    f = 0.1
    omega, kappa = i1 * i3 * q * f, r * q * f
    a, b = r * i2 * i3 * f, -(i1 - i2) * i1 * i2 * i3 * f

    def closed(t: float) -> tuple[float, float, float]:
        s = math.exp(kappa * t)
        d = s * s + 1
        return 2 * a * s / d, omega * (s * s - 1) / d, 2 * b * s / d

    start = -8.0 / kappa
    steps = 1600
    sim = simulate_rates(
        inertia, [(0.0, 0.0, 0.0)] * steps, dt, initial_rate=closed(start), substeps=4
    )
    worst = max(
        max(abs(x - y) for x, y in zip(sim[k], closed(start + k * dt), strict=True))
        for k in range(steps + 1)
    )
    check(
        "separatrix_solution",
        worst < 1e-6 * omega,
        f"max |simulated - closed form| {worst:.1e}"
        f" (Omega = {omega:.3f}, kappa = {kappa:.3f})",
    )


def main() -> int:
    """Run all blocks."""
    rocket()
    elements()
    sma_gradient()
    kepler()
    two_body()
    rigid_body()
    print(f"{'ALL PASS' if not FAILURES else 'FAILED: ' + ', '.join(FAILURES)}")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
