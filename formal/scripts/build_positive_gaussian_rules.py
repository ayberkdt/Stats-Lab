"""Search the stored tables of ``uncertis.measurement.estimation.positive_cubature``.

Degree five: for each dimension ``n`` the smallest ``r`` for which a seeded greedy
search finds ``n`` vectors of ``F_2^r`` with all pairwise sums distinct (a Sidon set).
The code with generator columns ``(1, v_i)`` then has dual distance at least 6, so its
``2^(r+1)`` sign rows form an orthogonal array of strength 5 closed under negation.

Degree seven: the sign code needs no even number ``<= 6`` of the ``v_i`` summing to
zero (strength 6, hence 7 with the negation symmetry). The orbits (origin, axis, all
pairs, all triples, a Hadamard 3-design, a Steiner quadruple system, the cube) are
combined; for each combination, in order of increasing number of points, bounded least
squares solves the seven symmetric moment equations for the orbit weights and
magnitudes with every node within radius ``R_MAX = 6``; the first combination with a
positive solution (every orbit weight above 1e-9) is kept. A combination may have fewer
unknowns than equations: a zero-cost solution of the overdetermined system is still a
rule. (An earlier version skipped such combinations and reported 52 129 points at
``n = 20``, where cube + Steiner quadruple system + cube gives 12 752.) The library
stores a dimension's own rule only where no larger stored rule has fewer distinct points
after its extra coordinates are dropped (``_PROJECT7``).

Expected output (2026-12-04, numpy 2.2.6, scipy 1.14.1): 27, 49, 83, 137, 310, 352, 947,
1013, 2565, 2697, 6410, 7008, 6368 and 12 752 points for ``n = 3 .. 14, 16, 20``; no
positive rule in these families for ``n = 15, 17, 18, 19``.

The script needs numpy and scipy (not dependencies of the library) and prints the
tables as Python literals. Run: ``python
formal/scripts/build_positive_gaussian_rules.py [--degree 7] [--dims 3-20]``. Degree
seven takes several minutes per dimension above ten.
"""

from __future__ import annotations

import argparse
import itertools
import math
import random

import numpy as np
from scipy.optimize import least_squares

R_MAX = 6.0
CLASSES = ((0, 0), (1, 1), (2, 1), (2, 2), (3, 1), (3, 2), (3, 3))
TARGETS = np.array([1.0, 1.0, 3.0, 1.0, 15.0, 3.0, 1.0])


def search_columns(
    d: int, r: int, forbid: tuple[int, ...], seeds: int
) -> list[int] | None:
    """Return ``d`` vectors of ``F_2^r`` with no zero sum of a size in ``forbid``."""
    top = max(forbid) - 1
    for seed in range(seeds):
        rnd = random.Random(seed)
        order = list(range(1 << r))
        rnd.shuffle(order)
        chosen: list[int] = []
        sums: dict[int, set[int]] = {0: {0}}
        bad: set[int] = set()
        for v in order:
            if v in bad:
                continue
            chosen.append(v)
            if len(chosen) == d:
                return chosen
            new: dict[int, set[int]] = {}
            for size, values in sums.items():
                if size + 1 <= top:
                    new.setdefault(size + 1, set()).update(x ^ v for x in values)
            for size, values in new.items():
                sums.setdefault(size, set()).update(values)
            bad = set()
            for j in forbid:
                bad |= sums.get(j - 1, set())
    return None


def sign_code(d: int, strength: int, seeds: int = 400) -> tuple[int, list[int]] | None:
    """Return ``(r, columns)`` of the smallest code found (None: the whole cube)."""
    forbid = tuple(range(2, strength + 1, 2))
    for r in range(1, 24):
        if (1 << r) < d:
            continue
        if r + 1 >= d:
            return None
        cols = search_columns(d, r, forbid, seeds)
        if cols is not None:
            return r, cols
    return None


def code_rows(d: int, code: tuple[int, list[int]] | None) -> np.ndarray:
    """Return the distinct sign rows of the code (or the whole cube)."""
    if code is None:
        return 1.0 - 2.0 * np.array(list(itertools.product((0, 1), repeat=d)), float)
    r, cols = code
    rows = {
        tuple(1.0 - 2.0 * ((c0 + bin(cr & v).count("1")) % 2) for v in cols)
        for c0 in (0, 1)
        for cr in range(1 << r)
    }
    return np.array(sorted(rows))


def sqs10() -> list[tuple[int, ...]]:
    """Return a Steiner quadruple system on ten points by backtracking."""
    count = dict.fromkeys(itertools.combinations(range(10), 3), 0)
    blocks: list[tuple[int, ...]] = []
    candidates = list(itertools.combinations(range(10), 4))

    def extend() -> bool:
        free = next((t for t, c in count.items() if c == 0), None)
        if free is None:
            return True
        for b in candidates:
            if set(free) <= set(b) and all(
                count[t] == 0 for t in itertools.combinations(b, 3)
            ):
                for t in itertools.combinations(b, 3):
                    count[t] = 1
                blocks.append(b)
                if extend():
                    return True
                blocks.pop()
                for t in itertools.combinations(b, 3):
                    count[t] = 0
        return False

    assert extend()
    return blocks


def designs(d: int) -> dict[str, list[tuple[int, ...]]]:
    """Return the 3-designs used by the library in dimension ``d``."""
    import sys

    sys.path.insert(0, "src")
    from uncertis.measurement.estimation import positive_cubature as pc

    out: dict[str, list[tuple[int, ...]]] = {}
    if d - 1 in (7, 11, 19):
        out["hadamard"] = pc._paley_blocks(d)
    if d == 8:
        out["sqs"] = pc._sqs8()
    elif d == 10:
        out["sqs"] = sqs10()
    elif d == 16:
        out["sqs"] = pc._double(pc._sqs8(), 8)
    elif d == 20:
        out["sqs"] = pc._double(sqs10(), 10)
    for name, blocks in out.items():
        cover: dict[tuple[int, ...], int] = {}
        for b in blocks:
            for t in itertools.combinations(sorted(b), 3):
                cover[t] = cover.get(t, 0) + 1
        values = {cover.get(t, 0) for t in itertools.combinations(range(d), 3)}
        assert len(values) == 1 and 0 not in values, (name, d)
    return out


def orbit_sizes(d: int, rows: np.ndarray) -> dict[str, tuple[int, int]]:
    """Return ``kind -> (support size, number of points)``."""

    def restricted(blocks):
        return sum(len({tuple(s[list(b)]) for s in rows}) for b in blocks)

    sizes = {
        "origin": (0, 1),
        "axis": (1, 2 * d),
        "pair": (2, 2 * d * (d - 1)),
        "triple": (3, 8 * math.comb(d, 3)),
        "cube": (d, len(rows)),
    }
    for name, blocks in designs(d).items():
        sizes[name] = (len(blocks[0]), restricted(blocks))
    return sizes


def solve(d: int, combo: list[str], sizes, starts: int = 25, seed: int = 0):
    """Bounded least squares on the seven equations; return (cost, x)."""
    rng = np.random.default_rng(seed)
    supp = [sizes[k][0] for k in combo]

    def residual(z):
        out = np.zeros(len(CLASSES))
        i = 0
        for k in supp:
            if k == 0:
                out[0] += z[i]
                i += 1
                continue
            w, u = z[i], z[i + 1]
            i += 2
            for c, (j, m) in enumerate(CLASSES):
                if m <= k:
                    out[c] += w * u ** (2 * j) * math.perm(k, m) / math.perm(d, m)
        return (out - TARGETS) / TARGETS

    lo, hi = [], []
    for k in supp:
        lo += [0.0] if k == 0 else [0.0, 0.0]
        hi += [np.inf] if k == 0 else [np.inf, R_MAX / math.sqrt(k)]
    best = None
    for _ in range(starts):
        z0 = []
        for k in supp:
            z0 += (
                [rng.uniform(0.01, 0.5)]
                if k == 0
                else [
                    rng.uniform(0.01, 0.5),
                    rng.uniform(0.1, 0.9) * R_MAX / math.sqrt(k),
                ]
            )
        res = least_squares(
            residual,
            np.array(z0),
            bounds=(lo, hi),
            xtol=1e-15,
            ftol=1e-15,
            gtol=1e-15,
            max_nfev=4000,
        )
        if best is None or res.cost < best.cost:
            best = res
        if res.cost < 1e-28:
            break
    return best


def best_rule7(d: int):
    """Return (points, code, design, orbits) of the cheapest positive rule found."""
    code = sign_code(d, 6)
    rows = code_rows(d, code)
    sizes = orbit_sizes(d, rows)
    names = [k for k in sizes if k != "origin"]
    combos = []
    for r in range(2, 6):
        for c in itertools.combinations(names, r):
            for extra in ((), ("origin",)):
                combo = list(extra) + list(c)
                combos.append(combo)
                combos += [combo + [k] for k in c]
    combos = sorted(
        {tuple(c) for c in combos}, key=lambda c: (sum(sizes[k][1] for k in c), c)
    )
    for combo in combos:
        dens = [k for k in combo if sizes[k][0] >= 3]
        if len(dens) == 0:
            continue
        if (
            sum(
                1
                for k in combo
                if k not in ("origin", "axis", "pair", "triple", "cube")
            )
            > 1
        ):
            continue
        res = solve(d, list(combo), sizes)
        if res.cost > 1e-26:
            continue
        z = res.x
        orbits, i = [], 0
        for k in combo:
            if k == "origin":
                orbits.append((k, float(z[i]), 0.0))
                i += 1
            else:
                orbits.append((k, float(z[i]), float(z[i + 1])))
                i += 2
        if min(w for _, w, _ in orbits) <= 1e-9:
            continue
        design = next((k for k in combo if k in ("hadamard", "sqs")), None)
        return sum(sizes[k][1] for k in combo), code, design, orbits
    return None


def main() -> None:
    """Print the tables."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--degree", type=int, default=5, choices=(5, 7))
    parser.add_argument("--dims", default="3-31")
    args = parser.parse_args()
    lo, hi = (int(x) for x in args.dims.split("-"))
    if args.degree == 5:
        for d in range(max(lo, 6), hi + 1):
            r, cols = sign_code(d, 4)
            print(f"    {d}: ({r}, {tuple(cols)}),  # {2 ** (r + 1) + 2 * d} points")
        return
    print("_SQS10 =", tuple(sqs10()))
    for d in range(lo, hi + 1):
        found = best_rule7(d)
        if found is None:
            print(f"    # {d}: no positive rule among these orbit families")
            continue
        count, code, design, orbits = found
        code_txt = "None" if code is None else f"({code[0]}, {tuple(code[1])})"
        orb_txt = ", ".join(f"({k!r}, {w!r}, {u!r})" for k, w, u in orbits)
        print(
            f"    {d}: ({code_txt}, {design!r}, ({orb_txt},)),  # {count} points",
            flush=True,
        )


if __name__ == "__main__":
    main()
