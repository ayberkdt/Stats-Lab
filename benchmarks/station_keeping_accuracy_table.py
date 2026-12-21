"""Join the trained floors and rules to bounds of the least fuel at a given accuracy.

Floor at the RMS error ``eps``: the largest ``g - z s - a (eps^2 - nav)`` over the
prices ``a``, with the simulated mean ``g`` and its standard error ``s``. ``nav`` is the
mean square of the error of the navigation, which no rule can change. ``z`` covers all
prices at once with 99 % confidence. The least fuel without a demand on the accuracy is
a floor as well.

Ceiling: a rule may be drawn at random at the start, so each mixture of two flown rules
is a rule, and fuel and mean square mix alike. The ceiling is the lower convex hull.

Usage::

    python benchmarks/station_keeping_accuracy_table.py --floor F... --rule R...
    --scalar 0.7469

"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import NormalDist

LEVELS = (0.5, 1.0, 2.0, 3.0, 5.0, 10.0)


def floor(row: dict, level: float, scalar: float) -> tuple[float, float | None]:
    """Return the floor and the price that gives it."""
    z = NormalDist().inv_cdf(1.0 - 0.01 / len(row["prices"]))
    square = level**2 - row["navigation_error_km2"]
    best = (scalar, None)
    values = zip(
        row["prices"], row["mean_m_s_year"], row["error_m_s_year"], strict=True
    )
    for a, g, s in values:
        if a > 0.0 and (value := g - z * s - a * square) > best[0]:
            best = (value, a)
    return best


def ceiling(row: dict, level: float) -> float | None:
    """Return the least fuel of a mixture of two rules with the wanted mean square."""
    square = level**2 - row["navigation_error_km2"]
    points = sorted(zip(row["square_km2"], row["fuel_m_s_year"], strict=True))
    if points[0][0] > square:
        return None
    best = min(f for q, f in points if q <= square)
    for qa, fa in points:
        for qb, fb in points:
            if qa <= square < qb:
                share = (qb - square) / (qb - qa)
                best = min(best, share * fa + (1.0 - share) * fb)
    return best


def joined(paths: list[Path]) -> dict:
    """Return the records of several runs as one with more prices."""
    out, *rest = (json.loads(p.read_text(encoding="utf-8")) for p in paths)
    for row in rest:
        if (row["orbit"], row["side"], row["every"]) != (
            out["orbit"],
            out["side"],
            out["every"],
        ):
            raise ValueError("the runs do not belong together")
        for key, value in row.items():
            if isinstance(value, list):
                out[key] = out[key] + value
    return out


def main() -> None:
    """Print and store the table."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--floor", type=Path, nargs="+", required=True)
    parser.add_argument("--rule", type=Path, nargs="+", required=True)
    parser.add_argument("--scalar", type=float, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    low, high = joined(args.floor), joined(args.rule)
    rows = []
    for level in LEVELS:
        value, price = floor(low, level, args.scalar)
        rows.append(
            {
                "rms_km": level,
                "floor": value,
                "price": price,
                "ceiling": ceiling(high, level),
            }
        )
        print(rows[-1])
    out = {
        "orbit": low["orbit"],
        "scalar_floor": args.scalar,
        "table": rows,
        "floor_run": low,
        "rule_run": high,
    }
    if args.output:
        args.output.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
