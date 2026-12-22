r"""One burn chance every ``x`` e-folds: the shortened burn and its yearly fuel.

The deviation ``M`` that grows by ``lambda = e^x`` between two chances obeys
``M -> lambda M + sqrt(lambda^2 - 1) sigma Z`` with ``Z`` standard normal, where
``sigma`` is the forecast error left after a fix. The rule burns ``|M| - t sigma`` when
this is positive and nothing otherwise. The least fuel of this rule, per chance and in
units of ``sigma``, is ``C(lambda)``. It is computed with the constant
``K = sqrt(2) b`` of the rule with chances at all times, ``b`` being the place of the
maximum of the Dawson function, as ``C = K x F(x)``.

Four parts:

1. ``best_cut``: the stationary law of the deviation after the burn (a density inside
   the cut and two equal atoms on it) by the Nystrom method, and the best cut.
2. Short fits of ``F`` and of the cut, with their largest relative error.
3. Simulated fuel of other rules, with the same noise: burn to zero, burn to zero only
   above a tuned threshold, burn a tuned fraction; and the cost of a wrong cut.
4. The spread of the fuel of ``N`` chances, and its 95 and 99 percent factors.

The numbers of parts 3 and 4 are simulations with fixed seeds. The thresholds of the
other rules are tuned on the same noise that judges them, which favours those rules.

Usage::

    python benchmarks/station_keeping_one_line.py --output FILE

"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares, minimize_scalar
from scipy.special import erf

# The place of the maximum of the Dawson function.
EDGE = 0.9241388730045916
K = 2.0**0.5 * EDGE
# The known shift of a boundary watched only at discrete times, -zeta(1/2)/sqrt(2 pi).
SHIFT = 0.5825971579390106
POINTS = 160

FACTORS = (0.1, 0.2, 0.4, 0.6, 0.7834, 0.9, 1.2, 2.0)
FIT_GRID = (0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5)
FIT_GRID += (0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.5, 2.0)
# e-folds between chances and number of chances of the yearly cases.
YEARS = ((0.4, 90), (0.7834, 56), (0.897, 17), (1.2, 30))


def density(u: np.ndarray) -> np.ndarray:
    """Return the standard normal density."""
    return np.exp(-u * u / 2) / np.sqrt(2 * np.pi)


def below(u: np.ndarray) -> np.ndarray:
    """Return the standard normal distribution function."""
    return 0.5 * (1 + erf(u / 2**0.5))


def rate(x: float, cut: float) -> float:
    """Return the fuel per e-fold of the cut to ``|y| <= cut``.

    Here ``y`` follows ``dy = y dt + dW`` and is cut every ``x`` units of time, so
    ``t = sqrt(2) cut`` in units of ``sigma``.
    """
    a = np.exp(x)
    s = np.sqrt((a * a - 1) / 2)
    # Panels of Gauss points, several of them when the kernel is narrower than the cut.
    panels = max(4, int(np.ceil(2 * cut / (4 * s)))) if s < cut / 8 else 1
    ends = np.linspace(-cut, cut, panels + 1)
    nodes, weights = np.polynomial.legendre.leggauss(24 if panels > 1 else POINTS)
    width = ends[1:] - ends[:-1]
    y = (ends[:-1, None] + width[:, None] * (nodes + 1) / 2).ravel()
    w = (width[:, None] * weights / 2).ravel()
    n = y.size
    # Unknowns: the density at the nodes and the weight of the two atoms together.
    move = np.zeros((n + 1, n + 1))
    move[:n, :n] = density((y[:, None] - a * y[None]) / s) / s * w[None]
    atoms = density((y - a * cut) / s) + density((y + a * cut) / s)
    move[:n, n] = 0.5 * atoms / s
    up = 1 - below((cut - a * y) / s)
    down = below((-cut - a * y) / s)
    move[n, :n] = (up + down) * w
    move[n, n] = (1 - below((cut - a * cut) / s)) + (1 - below((cut + a * cut) / s))
    system = move - np.eye(n + 1)
    system[-1] = np.r_[w, 1.0]
    law = np.linalg.solve(system, np.r_[np.zeros(n), 1.0])

    def excess(mean: float | np.ndarray) -> float | np.ndarray:
        """Return the mean of ``(mean + e - cut)+``."""
        u = (cut - mean) / s
        return s * density(u) - (cut - mean) * (1 - below(u))

    inner = 2 * np.sum(w * law[:n] * excess(a * y))
    outer = law[n] * (excess(a * cut) + excess(-a * cut))
    return float((inner + outer) / x)


def best_cut(x: float) -> tuple[float, float]:
    """Return ``C`` and the best cut ``t``, both in units of ``sigma``.

    One burn chance comes every ``x`` e-folds, and ``C`` is the mean fuel per chance.
    """
    s = np.sqrt(np.expm1(2 * x) / 2)
    start = max(EDGE - SHIFT * s, 0.02)
    found = minimize_scalar(
        lambda cut: rate(x, cut),
        bounds=(max(0.002, start - 0.35 * s - 0.02), start + 0.5 * s + 0.05),
        method="bounded",
        options={"xatol": 1e-9},
    )
    return float(K * (found.fun / EDGE) * x), float(2**0.5 * found.x)


def fits() -> dict:
    """Fit ``F = exp(p x + q x^2)`` and ``t = p lambda^-q``."""
    x = np.array(FIT_GRID)
    found = [best_cut(v) for v in x]
    factor = np.array([c for c, _ in found]) / (K * x)
    cut = np.array([t for _, t in found])
    first = least_squares(
        lambda p: np.exp(p[0] * x + p[1] * x * x) / factor - 1, [0.26, 0.06]
    )
    middle = (x >= 0.1) & (x <= 1.5)
    second = least_squares(
        lambda p: (p[0] * np.exp(-p[1] * x) / cut - 1)[middle], [1.06, 0.85]
    )
    return {
        "F = exp(p x + q x^2)": {
            "p": float(first.x[0]),
            "q": float(first.x[1]),
            "x_range": [float(x[0]), float(x[-1])],
            "largest_relative_error": float(np.abs(first.fun).max()),
        },
        "t = p lambda^-q": {
            "p": float(second.x[0]),
            "q": float(second.x[1]),
            "x_range": [0.1, 1.5],
            "largest_relative_error": float(np.abs(second.fun).max()),
        },
        "grid": [
            {"x": float(v), "C": float(c), "t": float(t)}
            for v, (c, t) in zip(x, found, strict=True)
        ],
    }


def simulate(
    x: float, rule: str, p: float, ships: int = 3000, seed: int = 5
) -> tuple[float, float, float, float]:
    """Return fuel per chance, share of chances used, rms after and spread.

    ``rule`` is ``short`` (cut to ``p``), ``skip`` (burn to zero above ``p``) or
    ``part`` (burn the fraction ``p``). The spread is the standard deviation of the
    fuel over ships, divided by the mean and multiplied by the root of the number of
    chances counted.
    """
    rng = np.random.default_rng(seed)
    a = np.exp(x)
    noise = np.sqrt(a * a - 1)
    turns = int(max(260, 200 / x))
    warm = turns // 5
    m, fuel = np.zeros(ships), np.zeros(ships)
    used = square = 0.0
    for turn in range(turns):
        m = a * m + noise * rng.standard_normal(ships)
        size = np.abs(m)
        if rule == "short":
            u = np.maximum(size - p, 0)
        elif rule == "skip":
            u = np.where(size > p, size, 0)
        else:
            u = p * size
        m = m - np.sign(m) * u
        if turn >= warm:
            fuel += u
            used += (u > 0).mean()
            square += (m * m).mean()
    count = turns - warm
    return (
        float(fuel.mean() / count),
        float(used / count),
        float(np.sqrt(square / count)),
        float(fuel.std() / fuel.mean() * np.sqrt(count)),
    )


def compare(x: float) -> dict:
    """Return the table row of one ``x``: the best cut against the other rules."""
    c, t = best_cut(x)
    zero = simulate(x, "short", 0.0)[0]
    short = simulate(x, "short", t)
    skip = min((simulate(x, "skip", p)[0], float(p)) for p in np.arange(0.2, 2.6, 0.2))
    a = np.exp(x)
    parts = np.linspace(1 - 1 / a + 0.05 * (1 / a), 1, 9)
    part = min((simulate(x, "part", p)[0], float(p)) for p in parts)
    wrong = {
        str(g): simulate(x, "short", t * g)[0] / short[0]
        for g in (0.5, 0.75, 1.25, 1.5, 2)
    }
    return {
        "x": x,
        "lambda": float(a),
        "C": c,
        "F": c / (K * x),
        "t": t,
        "simulated_C": short[0],
        "share_of_chances_used": short[1],
        "rms_after": short[2],
        "spread": short[3],
        "fuel_to_zero_over_best": zero / short[0],
        "tuned_skip": {"threshold": skip[1], "fuel_over_best": skip[0] / short[0]},
        "tuned_part": {"fraction": part[1], "fuel_over_best": part[0] / short[0]},
        "cut_times_factor_fuel_over_best": wrong,
    }


def yearly(ships: int = 100_000, seed: int = 1) -> list[dict]:
    """Return mean, spread and upper quantiles of the fuel of ``N`` chances.

    The quantiles are factors of the mean ``C N``, next to those of the normal law
    with the same spread.
    """
    rng = np.random.default_rng(seed)
    out = []
    for x, chances in YEARS:
        a = np.exp(x)
        c, t = best_cut(x)
        m, fuel = np.zeros(ships), np.zeros(ships)
        for k in range(20 + chances):
            m = a * m + np.sqrt(a * a - 1) * rng.standard_normal(ships)
            u = np.sign(m) * np.maximum(np.abs(m) - t, 0)
            m -= u
            fuel += np.abs(u) * (k >= 20)
        mean = c * chances
        spread = fuel.std() / mean * np.sqrt(chances)
        q95, q99 = np.quantile(fuel, [0.95, 0.99]) / mean
        skew = ((fuel - fuel.mean()) ** 3).mean() / fuel.std() ** 3
        normal99 = 1 + 2.326 * spread / chances**0.5
        out.append(
            {
                "x": x,
                "chances": chances,
                "mean_over_C_N": float(fuel.mean() / mean),
                "spread": float(spread),
                "factor_95": float(q95),
                "normal_95": float(1 + 1.645 * spread / chances**0.5),
                "factor_99": float(q99),
                "normal_99": float(normal99),
                "skew_corrected_99": float(
                    normal99 + (2.326**2 - 1) / 6 * skew * spread / chances**0.5
                ),
            }
        )
    return out


def main() -> None:
    """Compute the table, the fits and the yearly factors and store them."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        table = list(pool.map(compare, FACTORS))
    result = {"K": K, "table": table, "fits": fits(), "yearly": yearly()}
    print(json.dumps(result, indent=1))
    if args.output:
        args.output.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
