"""Check the best correction interval on the full three-body equations.

Usage (from the repository root; NumPy and SciPy required, under a minute)::

    PYTHONPATH=src python benchmarks/halo_correction_interval.py [--output PATH]

A Sun-Earth L2 halo orbit is found by differential correction. A set of 1500
spacecraft follows the nonlinear equations of the circular restricted
three-body problem for three years (RK4). At a fixed interval each one cancels
the measured component along the unstable Floquet mode, with errors of 1 km
and 1 mm/s per axis in the measured state. The mean correction per year is
compared with :func:`uncertis.engineering.aerospace.correction_rate`. The two
are proportional; the one common factor, set by the geometry of the mode and
by the mean of an absolute value, is removed.

References:
    [EQ-AERO-CORR-001], [EQ-AERO-CORR-002].

"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import fsolve

from uncertis.engineering.aerospace import (
    CorrectionNoise,
    correction_rate,
    optimal_correction_interval,
)

MASS_RATIO = 3.040423398444176e-6
DAYS = 365.25636 / (2.0 * np.pi)
KM = 149597870.7
AMPLITUDE_Z = 0.0027
EFOLDS = (0.5, 0.7, 0.9, 1.1, 1.3, 1.6, 2.0, 2.5)


def field(s: np.ndarray) -> np.ndarray:
    """Return the rate of the rotating-frame state."""
    x, y, z, u, v, w = s
    m = MASS_RATIO
    r1 = ((x + m) ** 2 + y * y + z * z) ** 1.5
    r2 = ((x - 1 + m) ** 2 + y * y + z * z) ** 1.5
    return np.array(
        [
            u,
            v,
            w,
            2 * v + x - (1 - m) * (x + m) / r1 - m * (x - 1 + m) / r2,
            -2 * u + y - (1 - m) * y / r1 - m * y / r2,
            -(1 - m) * z / r1 - m * z / r2,
        ]
    )


def jacobian(s: np.ndarray) -> np.ndarray:
    """Return the Jacobian of :func:`field`."""
    h = np.diag([1.0, 1.0, 0.0])
    for mass, place in ((1 - MASS_RATIO, -MASS_RATIO), (MASS_RATIO, 1 - MASS_RATIO)):
        d = s[:3] - [place, 0.0, 0.0]
        n = np.linalg.norm(d)
        h += mass * (3 * np.outer(d, d) / n**5 - np.eye(3) / n**3)
    a = np.zeros((6, 6))
    a[:3, 3:] = np.eye(3)
    a[3:, :3] = h
    a[3, 4], a[4, 3] = 2.0, -2.0
    return a


def variational(_: float, y: np.ndarray) -> np.ndarray:
    """Return the rate of the state and its transition matrix."""
    phi = y[6:].reshape(6, 6)
    return np.r_[field(y[:6]), (jacobian(y[:6]) @ phi).ravel()]


def half_period(q: np.ndarray) -> tuple[list[float], float]:
    """Return the velocity defects and the time at the next plane crossing."""

    def crossing(t: float, s: np.ndarray) -> float:
        return s[1] if t > 0.3 else 1.0

    crossing.terminal = True  # type: ignore[attr-defined]
    start = [q[0], 0.0, AMPLITUDE_Z, 0.0, q[1], 0.0]
    run = solve_ivp(
        lambda _, s: field(s),
        (0, 4),
        start,
        rtol=1e-12,
        atol=1e-13,
        events=crossing,
    )
    end = run.y_events[0][0]
    return [end[3], end[5]], run.t[-1]


def main() -> None:
    """Run the experiment and print, or store, the comparison."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path)
    output = parser.parse_args().output
    q = fsolve(lambda v: half_period(v)[0], [1.00756, 0.01253], xtol=1e-12)
    period = 2.0 * half_period(q)[1]
    start = np.array([q[0], 0.0, AMPLITUDE_Z, 0.0, q[1], 0.0])
    orbit = solve_ivp(
        variational,
        (0, period),
        np.r_[start, np.eye(6).ravel()],
        rtol=1e-12,
        atol=1e-13,
        dense_output=True,
    )
    closure = float(np.abs(orbit.y[:6, -1] - start).max())
    values, vectors = np.linalg.eig(orbit.y[6:, -1].reshape(6, 6).T)
    k = int(np.argmax(np.abs(values)))
    growth = float(np.log(values[k].real) / period)
    left = vectors[:, k].real

    def mode(t: float) -> tuple[np.ndarray, np.ndarray]:
        """Return the reference state and the unstable left direction."""
        t %= period
        y = orbit.sol(t)
        return y[:6], np.linalg.solve(y[6:].reshape(6, 6).T, left) * np.exp(growth * t)

    rng = np.random.default_rng(5)
    speed = KM * 1e5 / (DAYS * 86400.0)  # cm/s
    sizes = np.array([1.0 / KM] * 3 + [0.1 / speed] * 3)[:, None]

    def cost(u: float, error: float) -> float:
        """Return the mean correction in cm/s per year."""
        days = u * DAYS / growth
        tau = days / DAYS
        steps = max(2, int(np.ceil(days / 3.0)))
        h = tau / steps
        s = np.tile(start[:, None], (1, 1500))
        t, total, count = 0.0, 0.0, 0
        for j in range(round(3.0 * 365.25 / days)):
            for _ in range(steps):
                a = field(s)
                b = field(s + h / 2 * a)
                c = field(s + h / 2 * b)
                d = field(s + h * c)
                s = s + h / 6 * (a + 2 * b + 2 * c + d)
                t += h
            reference, direction = mode(t)
            measured = s - reference[:, None] + sizes * rng.normal(size=s.shape)
            axis = direction[3:] / np.linalg.norm(direction[3:])
            size = -(direction @ measured) / (direction[3:] @ axis)
            s[3:] += axis[:, None] * size * (1 + error * rng.normal(size=size.size))
            if j * days > 180:
                total += float(np.abs(size).mean())
                count += 1
        return total / count * 365.25 / days * speed

    report: dict[str, object] = {
        "period_days": period * DAYS,
        "efolding_days": DAYS / growth,
        "closure": closure,
        "efolds": EFOLDS,
        "cases": [],
    }
    for error in (0.0, 0.05):
        noise = CorrectionNoise(1.0, execution_error=error)
        simulated = np.array([cost(u, error) for u in EFOLDS])
        predicted = np.array([correction_rate(u, 1.0, noise) for u in EFOLDS])
        ratio = simulated / predicted
        report["cases"].append(  # type: ignore[attr-defined]
            {
                "execution_error": error,
                "simulated_cm_s_per_year": simulated.round(3).tolist(),
                "ratio_to_formula": (ratio / ratio.mean()).round(4).tolist(),
                "best_efolds_formula": optimal_correction_interval(1.0, noise).efolds,
                "best_efolds_simulated_grid": EFOLDS[int(simulated.argmin())],
            }
        )
    text = json.dumps(report, indent=2) + "\n"
    print(text)
    if output is not None:
        output.write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
