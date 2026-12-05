"""Integration error of Gaussian rules for non-polynomial integrands.

``E f(X)``, ``X ~ N(0, I_d)``, for integrands with exact references:

* ``exp``   ``exp(a.x)``, ``|a| = 1``: ``e^{1/2}``;
* ``cos``   ``cos(a.x)``, ``|a| = 1.5``: ``e^{-1.125}``;
* ``bump1`` ``exp(-|x|^2)``: ``3^{-d/2}`` (peaked at the mean);
* ``cauchy`` ``prod 1/(1 + x_i^2)``: ``kappa^d``, ``kappa = sqrt(pi/2) e^{1/2}
  erfc(1/sqrt 2)``;
* ``kink``  ``max(0, a.x)``, ``|a| = 1``: ``1/sqrt(2 pi)`` (not differentiable);
* ``sqrt``  ``sqrt(1 + |x|^2)`` and ``log`` ``log(1 + |x|^2)``: radial, references by
  mpmath quadrature against the chi-square law with ``d`` degrees of freedom (50
  digits).

``a = (1, ..., 1)/sqrt(d)`` times the stated length. Rules: the stored degree-9 rule
(``ninth_degree_rule``), the library's degree-7 rule (``seventh_degree_rule``), the
library Smolyak grid (``sparse_grid_rule``, levels given), the certified positive LP
rules
(JSON files of ``positive_cubature_lp.py``), and the 5-point Gauss-Hermite product
(degree
9 per coordinate, positive). Prints one JSON line per (d, rule) with the relative error
of
each integrand and the number of points.
Run: ``PYTHONPATH=src python formal/scripts/nonpolynomial_accuracy.py --rules DIR
--dims 2 3 4 5``.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
from fractions import Fraction

import mpmath as mp
import numpy as np

from uncertis.measurement.estimation.cubature_ninth_degree import ninth_degree_rule
from uncertis.measurement.estimation.cubature_seventh_degree import seventh_degree_rule
from uncertis.uq import sparse_grid_rule
from uncertis.uq.sparse_grid.posteriors import NormalPosterior

mp.mp.dps = 50


def radial_reference(f, d: int) -> float:
    """Return E f(|X|^2) by quadrature against the chi-square law."""
    k = mp.mpf(d) / 2
    dens = lambda r: r ** (k - 1) * mp.e ** (-r / 2) / (2**k * mp.gamma(k))  # noqa: E731
    return float(mp.quad(lambda r: f(r) * dens(r), [0, 1, 10, 50, mp.inf]))


def integrands(d: int):
    """Return the integrands with their reference values."""
    a = np.ones(d) / math.sqrt(d)
    kappa = math.sqrt(math.pi / 2) * math.exp(0.5) * math.erfc(1 / math.sqrt(2))
    return {
        "exp": (lambda x: np.exp(x @ a), math.exp(0.5)),
        "cos": (lambda x: np.cos(1.5 * (x @ a)), math.exp(-1.125)),
        "bump1": (lambda x: np.exp(-(x**2).sum(axis=1)), 3 ** (-d / 2)),
        "cauchy": (lambda x: np.prod(1 / (1 + x**2), axis=1), kappa**d),
        "kink": (lambda x: np.maximum(0.0, x @ a), 1 / math.sqrt(2 * math.pi)),
        "sqrt": (
            lambda x: np.sqrt(1 + (x**2).sum(axis=1)),
            radial_reference(lambda r: mp.sqrt(1 + r), d),
        ),
        "log": (
            lambda x: np.log1p((x**2).sum(axis=1)),
            radial_reference(lambda r: mp.log(1 + r), d),
        ),
    }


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
    return np.array(pts), np.array(wts), data["info"]["degree"]


def tensor_gh5(d: int):
    """Return the 5-point Gauss-Hermite product rule."""
    x, w = np.polynomial.hermite_e.hermegauss(5)
    w = w / math.sqrt(2 * math.pi)
    pts = np.array(list(itertools.product(x, repeat=d)))
    wts = np.array([math.prod(c) for c in itertools.product(w, repeat=d)])
    return pts, wts


def evaluate(name, d, pts, wts, funcs, degree=None):
    """Print the relative errors of one rule."""
    row = dict(d=d, rule=name, degree=degree, N=len(wts), neg=int((wts < 0).sum()))
    for key, (f, ref) in funcs.items():
        row[key] = float(abs(float(np.sum(wts * f(pts))) - ref) / abs(ref))
    print(json.dumps(row))


def main() -> None:
    """Evaluate every rule for every dimension."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--rules", default=None)
    ap.add_argument("--dims", type=int, nargs="+", default=[2, 3, 4, 5])
    ap.add_argument("--levels", type=int, nargs="+", default=[4])
    ap.add_argument("--lp-degrees", type=int, nargs="+", default=[9])
    args = ap.parse_args()
    for d in args.dims:
        funcs = integrands(d)
        if d <= 6:
            r = ninth_degree_rule(d)
            evaluate("stored9", d, np.array(r.points), np.array(r.weights), funcs, 9)
            r7 = seventh_degree_rule(d)
            evaluate("library7", d, np.array(r7.points), np.array(r7.weights), funcs, 7)
        for level in args.levels:
            sg = sparse_grid_rule([NormalPosterior(0.0, 1.0)] * d, level)
            evaluate(
                f"smolyak_L{level}",
                d,
                np.array(sg.nodes),
                np.array(sg.weights),
                funcs,
                2 * level + 1,
            )
        if args.rules:
            for m in args.lp_degrees:
                for suffix in ("", "_full"):
                    path = os.path.join(args.rules, f"d{d}_m{m}{suffix}.json")
                    if os.path.exists(path):
                        p, w, deg = lp_rule(path, d)
                        evaluate(f"lp{suffix}", d, p, w, funcs, deg)
        if d <= 6:
            p, w = tensor_gh5(d)
            evaluate("gh5_tensor", d, p, w, funcs, 9)


if __name__ == "__main__":
    main()
