"""Number of points, weight signs and node radii of degree-9 rules for N(0, I_d).

Rows per dimension ``d = 1..10``:

* ``bound``: ``C(d + 4, 4)``, the dimension of the polynomials of degree <= 4 (the
  classical lower bound for any rule of degree 9);
* ``sym_bound``: ``min_{4 <= k <= d} 2^k C(d, k)`` for ``d >= 4``: a fully symmetric
  rule
  of degree >= 8 needs a node with at least four non-zero coordinates
  (``StatsLab.Cubature.no_degree_eight_of_small_support``), and the orbit of such a node
  has at least this many points;
* ``stored``: ``uncertis.measurement.ninth_degree_rule(d)`` (d <= 6);
* ``smolyak``: ``uncertis.uq.sparse_grid_rule`` with level 4 (exact to total degree 9),
  normal inputs, after merging coincident nodes;
* ``lp``: the certified positive rules of ``positive_cubature_lp.py`` (read from the
  JSON
  files given with ``--rules``, if present);
* ``tensor``: ``5^d`` (Gauss-Hermite 5-point product, positive weights).

For each rule: points ``N``, number and mass of negative weights, largest node norm, and
the largest relative error over every monomial of degree <= 9 (double precision; all
monomials for d <= 6, else the 715 monomials in the first four coordinates plus the
pure even powers in every coordinate).
Run: ``PYTHONPATH=src python formal/scripts/compare_cubature_growth.py [--rules DIR]``.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
from fractions import Fraction

import numpy as np

from uncertis.measurement.estimation.cubature_ninth_degree import ninth_degree_rule
from uncertis.uq import sparse_grid_rule
from uncertis.uq.sparse_grid.posteriors import NormalPosterior


def moment(exps) -> float:
    """Return the standard normal moment of a monomial."""
    return math.prod(0 if e % 2 else math.prod(range(e - 1, 0, -2)) for e in exps)


def monomials(d: int):
    """Yield the monomials that are checked."""
    if d <= 6:
        for total in range(10):
            for e in itertools.product(range(total + 1), repeat=d):
                if sum(e) == total:
                    yield e
        return
    for total in range(10):
        for e in itertools.product(range(total + 1), repeat=4):
            if sum(e) == total:
                yield (*e, *([0] * (d - 4)))
    for i in range(d):
        for p in (2, 4, 6, 8):
            e = [0] * d
            e[i] = p
            yield tuple(e)


def stats(points: np.ndarray, weights: np.ndarray) -> dict:
    """Return size, weight signs, radius and moment error of a rule."""
    d = points.shape[1]
    worst = 0.0
    for e in monomials(d):
        val = float(np.sum(weights * np.prod(points ** np.array(e), axis=1)))
        target = moment(e)
        worst = max(worst, abs(val - target) / max(1.0, abs(target)))
    neg = weights < 0
    return dict(
        N=len(weights),
        neg=int(neg.sum()),
        neg_mass=float(-weights[neg].sum()),
        abs_sum=float(np.abs(weights).sum()),
        max_norm=float(np.sqrt((points**2).sum(axis=1)).max()),
        err=worst,
    )


def lp_rule(path: str, d: int):
    """Load an LP rule from JSON and expand its orbits."""
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    pts, wts = [], []
    for orbit in data["orbits"]:
        g = [float(Fraction(x)) for x in orbit["generator"]]
        w = float(Fraction(orbit["weight"]))
        base = g + [0.0] * (d - len(g))
        for arr in set(itertools.permutations(base)):
            idx = [i for i, x in enumerate(arr) if x != 0]
            for signs in itertools.product((1, -1), repeat=len(idx)):
                p = list(arr)
                for i, s in zip(idx, signs, strict=True):
                    p[i] *= s
                pts.append(p)
                wts.append(w)
    return np.array(pts), np.array(wts), data["info"]


def main() -> None:
    """Print one JSON row per dimension."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--rules", default=None)
    ap.add_argument("--dmax", type=int, default=10)
    args = ap.parse_args()
    for d in range(1, args.dmax + 1):
        row = dict(
            d=d,
            bound=math.comb(d + 4, 4),
            tensor=5**d,
            sym_bound=min(2**k * math.comb(d, k) for k in range(4, d + 1))
            if d >= 4
            else None,
        )
        if d <= 6:
            r = ninth_degree_rule(d)
            row["stored"] = stats(np.array(r.points), np.array(r.weights))
        sg = sparse_grid_rule([NormalPosterior(0.0, 1.0)] * d, 4)
        row["smolyak"] = stats(np.array(sg.nodes), np.array(sg.weights))
        if args.rules:
            for key, name in (
                ("lp", f"d{d}_m9.json"),
                ("lp_full", f"d{d}_m9_full.json"),
            ):
                path = os.path.join(args.rules, name)
                if os.path.exists(path):
                    p, w, info = lp_rule(path, d)
                    row[key] = stats(p, w)
                    row[key]["total_s"] = info.get("total_s")
                    row[key]["peak_mb"] = info.get("peak_mb")
        print(json.dumps(row))


if __name__ == "__main__":
    main()
