r"""Bound the fuel of one halo orbit from the equations of motion on, without gaps.

Every number of the chain is a ball (midpoint and radius) of the Arb library, which
holds the exact value. No rounding error, truncation error or tolerance is ignored:

   1. Orbit. The interval Newton operator proves that the restricted three-body problem
   has an orbit that crosses the plane y = 0 twice at a right angle, near a computed
   one. By the mirror theorem it is periodic. 2. Transition matrices of all steps, by
   Taylor series with a bound of the remainder from an enclosure of the solution over
   the whole step. 3. Multipliers from the traces of the monodromy matrix and its
   square. One is larger than one, so the growing mode is unique. 4. Its left vector, by
   a linear system with balls as coefficients. 5. The effect of a correction at all
   times, not only on a grid. 6. The covariance of the filter. The Riccati map keeps the
   order of matrices, so two matrices that it maps inwards enclose a periodic solution.
   7. A floor for every rule and a ceiling from one rule. Both come from functions
   ``F_k`` of the estimate between two fixes. Floor: the slope of ``F_k`` is at most the
   price of a unit of the estimate, and the mean of ``F_{k+1}`` after the next fix is at
   least ``F_k + r_k`` everywhere. Ceiling: the reversed signs inside a band, with the
   slope equal to the price outside. The fuel per period lies between the sums of
   ``r_k``.

The noise enters at the fixes, in Gaussian jumps. So step 7 needs no stochastic
calculus, only means of piecewise quadratic functions, which are closed forms with
``erf``.

Usage (python-flint is needed here only)::

    uv run --with python-flint --with numpy --with scipy env PYTHONPATH=src;benchmarks \
        python benchmarks/station_keeping_verified_orbit.py --output FILE

"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from flint import arb, arb_mat, arb_series, ctx

BITS, ORDER = 256, 36
# The Earth-Moon L2 halo orbit of ``station_keeping_bounds``. The decimal numbers define
# the model; they are exact.
RATIO, LENGTH, SPEED, DAY = "0.012150584269940356", "384400", "1024.5", "4.342479844"
HEIGHT = "0.0140"
GUESS = ("1.18070636683794496", "-0.15698346626544584", "1.70696408372938604")
FIXES = 355
# Errors of one fix in km and m/s, and a random velocity change per fix: the
# acceleration of 1e-7 m/s^2 over one hour.
POSITION, VELOCITY, PUSH = "1", "0.01", "0.00036"
# Newton stops at SETTLED; the box of the orbit has the half width RADIUS; the enclosure
# of the covariance starts with the relative half width GAP.
SETTLED, RADIUS, GAP = 1e-55, "1e-45", "1e-25"

ctx.prec = BITS


def ball(low: arb, high: arb) -> arb:
    """Return a ball that holds everything between two balls."""
    return low.union(high)


def mid(a: arb) -> arb:
    """Return the midpoint as an exact number."""
    return a.mid()


def entries(v: arb_series, n: int) -> list[arb]:
    """Return the first ``n`` coefficients; the library drops zeros at the end."""
    c = list(v)[:n]
    return c + [arb(0)] * (n - len(c))


def near(x: list[arb], ratio: arb, n: int) -> tuple[list, list]:
    """Return Taylor coefficients of the state and of the gradient of the force.

    ``x`` holds the six coordinates at the start of the step. Entry ``k`` of the first
    list is the coefficient of ``t^k``, a list of six balls. The second list holds the
    six different entries of the gradient of the force in the turning frame.
    """
    ctx.cap = n + 1
    s = [arb_series([v]) for v in x]
    one = arb(1)
    for k in range(n):
        ctx.cap = k + 1
        w = [arb_series(entries(v, k + 1)) for v in s]
        force, _ = pull(w, ratio)
        rate = [
            w[3],
            w[4],
            w[5],
            force[0] + 2 * w[4],
            force[1] - 2 * w[3],
            force[2],
        ]
        ctx.cap = k + 2
        for i in range(6):
            c = entries(rate[i], k + 1)
            s[i] = arb_series([*entries(s[i], k + 1), c[k] * one / (k + 1)])
    ctx.cap = n + 1
    _, grad = pull(s, ratio)
    pad = [entries(v, n + 1) for v in s]
    gpad = [entries(v, n + 1) for v in grad]
    return (
        [[pad[i][k] for i in range(6)] for k in range(n + 1)],
        [[gpad[i][k] for i in range(6)] for k in range(n + 1)],
    )


def pull(w: list, ratio: arb) -> tuple[list, list]:
    """Return the force in the turning frame and its gradient (xx xy xz yy yz zz)."""
    x, y, z = w[0], w[1], w[2]
    one = arb(1)
    f = [x, y, arb(0) * z]
    g = [arb_series([one]), arb(0) * x, arb(0) * x, arb_series([one]), arb(0) * x]
    g.append(arb(0) * x)
    for mass, place in ((one - ratio, -ratio), (ratio, one - ratio)):
        d = x - arb_series([place])
        q = (d * d + y * y + z * z).rsqrt()
        q3 = q * q * q
        m3, m5 = mass * q3, 3 * mass * q3 * q * q
        f = [f[0] - m3 * d, f[1] - m3 * y, f[2] - m3 * z]
        g[0] = g[0] + m5 * d * d - m3
        g[1] = g[1] + m5 * d * y
        g[2] = g[2] + m5 * d * z
        g[3] = g[3] + m5 * y * y - m3
        g[4] = g[4] + m5 * y * z
        g[5] = g[5] + m5 * z * z - m3
    return f, g


def system(g: list[arb], first: bool) -> arb_mat:
    """Return the matrix of the linear equations; the constant part if ``first``."""
    c, two = arb(int(first)), arb(2 * int(first))
    o = arb(0)
    return arb_mat(
        [
            [o, o, o, c, o, o],
            [o, o, o, o, c, o],
            [o, o, o, o, o, c],
            [g[0], g[1], g[2], o, two, o],
            [g[1], g[3], g[4], -two, o, o],
            [g[2], g[4], g[5], o, o, o],
        ]
    )


def flow_series(grad: list, start: arb_mat, n: int) -> list[arb_mat]:
    """Return Taylor coefficients of the transition matrix from ``start``."""
    a = [system(g, k == 0) for k, g in enumerate(grad)]
    out = [start]
    for k in range(n):
        total = arb_mat(6, 6)
        for i in range(k + 1):
            total += a[i] * out[k - i]
        out.append(total * (arb(1) / (k + 1)))
    return out


def norm(a: arb_mat) -> arb:
    """Return a bound of the largest row sum."""
    rows = []
    for i in range(a.nrows()):
        total = arb(0)
        for j in range(a.ncols()):
            total += abs(a[i, j]).upper()
        rows.append(total.upper())
    best = rows[0]
    for r in rows:
        best = best.max(r)
    return best.upper()


class Step:
    """Solution over one step, valid at all times in it."""

    def __init__(self, x: list[arb], h: arb, ratio: arb) -> None:
        """Enclose the solution from ``x`` over the time ``h``, itself a ball."""
        span = ball(arb(0), h.upper())
        # An enclosure over the step: x + [0, h] f(box) must lie in the box.
        width = arb(0)
        ctx.cap = 1
        for _ in range(60):
            box = [v + arb(0, width) for v in x]
            force, _ = pull([arb_series([v]) for v in box], ratio)
            f0 = [entries(v, 1)[0] for v in force]
            rate = [box[3], box[4], box[5], f0[0] + 2 * box[4], f0[1] - 2 * box[3]]
            rate.append(f0[2])
            image = [v + span * r for v, r in zip(x, rate, strict=True)]
            if all(b.contains_interior(i) for b, i in zip(box, image, strict=True)):
                break
            reach = max(
                float(abs(i - v).upper()) for v, i in zip(x, image, strict=True)
            )
            width = arb(reach * 1.1 + 1e-60)
        else:
            raise RuntimeError("no enclosure of the step")
        self.box = image
        self.state, grad = near(x, ratio, ORDER - 1)
        rough, rough_grad = near(image, ratio, ORDER)
        self.state.append(rough[ORDER])
        unit = arb_mat(6, 6, [int(i == j) for i in range(6) for j in range(6)])
        size = norm(system(rough_grad[0], True)) * h.upper()
        spread = (size.exp() - 1).upper()
        about = arb_mat(
            6, 6, [unit[i, j] + arb(0, spread) for i in range(6) for j in range(6)]
        )
        self.flow = flow_series(grad, unit, ORDER - 1)
        self.flow.append(flow_series(rough_grad, about, ORDER)[ORDER])

    def at(self, t: arb) -> list[arb]:
        """Return the state at ``t``, which may be a ball within the step."""
        out = [arb(0)] * 6
        for c in reversed(self.state):
            out = [a * t + b for a, b in zip(out, c, strict=True)]
        return out

    def matrix(self, t: arb) -> arb_mat:
        """Return the transition matrix from the start of the step to ``t``."""
        out = arb_mat(6, 6)
        for c in reversed(self.flow):
            out = out * t + c
        return out


def travel(x: list[arb], total: arb, count: int, ratio: arb) -> list[Step]:
    """Return the steps of a solution."""
    h = total / count
    out = []
    for _ in range(count):
        s = Step(x, h, ratio)
        out.append(s)
        x = s.at(h)
    return out


def product(steps: list[Step], h: arb) -> arb_mat:
    """Return the transition matrix over all steps."""
    out = arb_mat(6, 6, [int(i == j) for i in range(6) for j in range(6)])
    for s in steps:
        out = s.matrix(h) * out
    return out


def end_and_slope(u: list[arb], ratio: arb, count: int) -> tuple[arb_mat, arb_mat]:
    """Return (y, vx, vz) after half a period and its slope in (x, vy, half period)."""
    x = [u[0], arb(0), arb(HEIGHT), arb(0), u[1], arb(0)]
    steps = travel(x, u[2], count, ratio)
    h = u[2] / count
    last = steps[-1].at(h)
    phi = product(steps, h)
    ctx.cap = 1
    force, _ = pull([arb_series([v]) for v in last], ratio)
    f0 = [entries(v, 1)[0] for v in force]
    rate = [last[3], last[4], last[5], f0[0] + 2 * last[4], f0[1] - 2 * last[3], f0[2]]
    rows = [[phi[i, 0], phi[i, 4], rate[i]] for i in (1, 3, 5)]
    return arb_mat([[last[i]] for i in (1, 3, 5)]), arb_mat(rows)


def prove_orbit(ratio: arb, count: int) -> tuple[list[arb], dict]:
    """Return a ball for (x, vy, half period) that holds exactly one solution."""
    u = [arb(v) for v in GUESS]
    for turn in range(12):
        f, slope = end_and_slope(u, ratio, count)
        step = arb_mat([[mid(slope[i, j]) for j in range(3)] for i in range(3)]).inv()
        step = step * arb_mat([[mid(f[i, 0])] for i in range(3)])
        u = [mid(a - step[i, 0]) for i, a in enumerate(u)]
        size = max(float(abs(step[i, 0]).upper()) for i in range(3))
        print("newton", turn, size, flush=True)
        if size < SETTLED:
            break
    radius = arb(RADIUS)
    wide = [a + arb(0, radius) for a in u]
    f, _ = end_and_slope(u, ratio, count)
    _, slope = end_and_slope(wide, ratio, count)
    c = arb_mat([[mid(slope[i, j]) for j in range(3)] for i in range(3)]).inv()
    c = arb_mat([[mid(c[i, j]) for j in range(3)] for i in range(3)])
    unit = arb_mat(3, 3, [int(i == j) for i in range(3) for j in range(3)])
    rest = (unit - c * slope) * arb_mat([[arb(0, radius)] for _ in range(3)])
    shift = c * f
    image = [u[i] - shift[i, 0] + rest[i, 0] for i in range(3)]
    inside = all(w.contains_interior(i) for w, i in zip(wide, image, strict=True))
    if not inside:
        raise RuntimeError("the orbit is not proved")
    return image, {
        "x": image[0].str(25),
        "vy": image[1].str(25),
        "half_period": image[2].str(25),
        "largest_radius": max(float(v.rad()) for v in image),
    }


def multipliers(m: arb_mat) -> dict[str, arb]:
    """Return the growing multiplier; two multipliers are one, the others pairs."""
    t1 = sum((m[i, i] for i in range(6)), arb(0))
    m2 = m * m
    t2 = sum((m2[i, i] for i in range(6)), arb(0))
    # s = l + 1/l of the two pairs: s1 + s2 = a, s1^2 + s2^2 = b.
    a, b = t1 - 2, t2 + 2
    root = (2 * b - a * a).sqrt()
    s1, s2 = (a + root) / 2, (a - root) / 2
    if not (s1 > 2 and abs(s2) < 2):
        raise RuntimeError("not one growing mode and one turning pair")
    return {"grow": (s1 + (s1 * s1 - 4).sqrt()) / 2, "turn": (s2 / 2).acos()}


def left_vector(m: arb_mat, value: arb) -> list[arb]:
    """Return ``p`` with ``p m = value p`` and one in the entry of largest size."""
    guess = np.array([[float(m[i, j].mid()) for j in range(6)] for i in range(6)])
    w, v = np.linalg.eig(guess.T)
    k = int(np.argmax(np.abs(w)))
    k = int(np.argmax(np.abs(v[:, k].real)))
    others = [i for i in range(6) if i != k]
    best, err = None, None
    for skip in range(6):
        rows = [i for i in range(6) if i != skip]
        a = arb_mat(
            [[m[j, i] - (value if i == j else 0) for j in others] for i in rows]
        )
        b = arb_mat([[-(m[k, i] - (value if i == k else 0))] for i in rows])
        try:
            s = a.solve(b)
        except ZeroDivisionError:
            continue
        size = max(float(s[i, 0].rad()) for i in range(5))
        if err is None or size < err:
            best, err = s, size
    if best is None:
        raise RuntimeError("the left vector is not enclosed")
    out = [arb(0)] * 6
    out[k] = arb(1)
    for i, j in enumerate(others):
        out[j] = best[i, 0]
    return out


def positive(a: arb_mat) -> bool:
    """Return whether a symmetric matrix is proved positive by its Cholesky factor."""
    n = a.nrows()
    f = [[arb(0)] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            v = a[i, j] - sum((f[i][k] * f[j][k] for k in range(j)), arb(0))
            if i == j:
                if not v > 0:
                    return False
                f[i][i] = v.sqrt()
            else:
                f[i][j] = v / f[j][j]
    return True


def riccati(p: arb_mat, maps: list, noise: arb_mat, kick: arb_mat) -> tuple:
    """Return the covariance after all fixes and the ones before and after each."""
    seen = []
    for a in maps:
        prior = a * p * a.transpose() + kick
        prior = (prior + prior.transpose()) * arb("0.5")
        after = noise * (prior + noise).inv() * prior
        p = (after + after.transpose()) * arb("0.5")
        seen.append((prior, p))
    return p, seen


def covariances(maps: list, noise: arb_mat, kick: arb_mat) -> tuple[list, float]:
    """Return enclosures of the covariance before and after each fix."""
    p = noise
    for _ in range(12):
        p, _ = riccati(p, maps, noise, kick)
        p = arb_mat([[mid(p[i, j]) for j in range(6)] for i in range(6)])
    tiny = arb(GAP)
    high, low = p * (1 + tiny), p * (1 - tiny)
    up, above = riccati(high, maps, noise, kick)
    down, below = riccati(low, maps, noise, kick)
    if not (positive(high - up) and positive(down - low) and positive(low)):
        raise RuntimeError("the covariance is not enclosed")
    out, widest = [], 0.0
    for (a, b), (c, d) in zip(above, below, strict=True):
        pair = []
        for x, y in ((a, c), (b, d)):
            # An entry differs from that of the upper matrix by at most the trace of
            # the difference of the two ends.
            gap = sum((x[i, i] - y[i, i] for i in range(6)), arb(0)).upper()
            widest = max(widest, float(gap))
            pair.append(
                arb_mat(
                    [[x[i, j] + arb(0, abs(gap)) for j in range(6)] for i in range(6)]
                )
            )
        out.append(pair)
    return out, widest


def chain(fixes: int = FIXES, parts: int = 16) -> dict:
    """Run steps 1 to 6 and return balls for the scalar problem.

    ``jumps[k]`` is the variance that fix ``k`` adds to the growing coordinate, which is
    constant between fixes; ``effects[k]`` holds a lower and an upper bound of the
    largest effect of a correction between fix ``k - 1`` and fix ``k``.
    """
    clock = time.perf_counter()
    ratio = arb(RATIO)
    u, proof = prove_orbit(ratio, fixes // 2)
    period = 2 * u[2]
    h = period / fixes
    steps = travel(
        [u[0], arb(0), arb(HEIGHT), arb(0), u[1], arb(0)], period, fixes, ratio
    )
    maps = [s.matrix(h) for s in steps]
    mono = maps[0]
    for a in maps[1:]:
        mono = a * mono
    values = multipliers(mono)
    p = left_vector(mono, values["grow"])
    print("orbit and mode", round(time.perf_counter() - clock, 1), flush=True)
    length, speed = arb(LENGTH), arb(SPEED)
    noise = arb_mat(6, 6)
    kick = arb_mat(6, 6)
    for i in range(3):
        noise[i, i] = (arb(POSITION) / length) ** 2
        noise[i + 3, i + 3] = (arb(VELOCITY) / speed) ** 2
        kick[i + 3, i + 3] = (arb(PUSH) / speed) ** 2
    seen, widest = covariances(maps, noise, kick)
    # Fix k comes at the end of step k. The mode is constant between fixes.
    row = arb_mat([p])
    jumps, effects, vectors = [], [], []
    for k, s in enumerate(steps):
        high = low = None
        for i in range(parts):
            # The mean value form has an error of second order in the width.
            t = ball(h.lower() * i / parts, h.upper() * (i + 1) / parts)
            q = row * s.matrix(t).inv()
            q = [q[0, j] for j in range(6)]
            slope = -2 * (
                q[3] * (q[0] - 2 * q[4]) + q[4] * (q[1] + 2 * q[3]) + q[5] * q[2]
            )
            m = row * s.matrix(mid(t)).inv()
            here = m[0, 3] ** 2 + m[0, 4] ** 2 + m[0, 5] ** 2
            top = (here + abs(slope) * (t - mid(t))).upper().sqrt().upper()
            end = row * s.matrix(h * i / parts).inv()
            sure = (end[0, 3] ** 2 + end[0, 4] ** 2 + end[0, 5] ** 2).sqrt().lower()
            sure = sure.max(here.sqrt().lower())
            high = top if high is None else high.max(top)
            low = sure if low is None else low.max(sure)
        effects.append((low, high))
        row = row * maps[k].inv()
        vectors.append([row[0, i] for i in range(6)])
        prior, after = seen[k]
        jump = (row * (prior - after) * row.transpose())[0, 0]
        if not jump > 0:
            raise RuntimeError("a fix without information")
        jumps.append(jump)
    print("scalar problem", round(time.perf_counter() - clock, 1), flush=True)
    return {
        "proof": proof,
        "period": period,
        "grow": values["grow"],
        "turn": values["turn"],
        "vector": p,
        "jumps": jumps,
        "effects": effects,
        "covariance_gap": widest,
        "mirror_check": float(abs(steps[-1].at(h)[0] - u[0]).upper()),
        "seconds": time.perf_counter() - clock,
    }


# 7. Floor and ceiling -----------------------------------------------------------------


def mean_parts(u, var, lib):
    """Return the means of ``|u + e|`` and ``(u + e)|u + e|`` for a Gaussian ``e``."""
    s = var.sqrt() if lib is None else np.sqrt(var)
    if lib is None:
        bell = (-(u * u) / (2 * var)).exp() * s * (2 / arb.pi()).sqrt()
        turn = (u / (s * arb(2).sqrt())).erf()
    else:
        bell = np.exp(-(u * u) / (2 * var)) * s * np.sqrt(2 / np.pi)
        turn = lib(u / (s * np.sqrt(2.0)))
    return u * turn + bell, (u * u + var) * turn + u * bell


def propose(law: dict, knots: int, above: bool, turns: int = 3) -> tuple:
    """Return slopes of ``F_k`` from the recursion of the least cost, in floats.

    ``slopes[k][i]`` belongs to the place ``i / knots * reach[k]``. The recursion runs
    on a finer grid. The slope between the knots is straight; a shift of its knots by a
    twelfth of the second difference makes the mean error of a piece vanish.
    """
    from scipy.special import erf

    n = len(law["jumps"])
    grow = float(law["grow"])
    var = np.array([float(v) for v in law["jumps"]])
    left = np.cumsum(var[::-1])[::-1] + var.sum() / (grow**2 - 1.0)
    reach = [float(v) for v in 1.8 * np.sqrt(2.0 * left)]
    # Prices a little too high for the ceiling and too low for the floor.
    price = [
        float((1 / low).upper()) * (1 + 1e-13)
        if above
        else float((1 / high).lower()) * (1 - 1e-13)
        for low, high in law["best"]
    ]
    more = 288 // knots
    place = np.arange(knots * more + 1) / (knots * more)
    slopes = [np.minimum(place * 1.8, 1.0) * p for p in price]
    for _ in range(turns):
        for k in range(n - 1, -1, -1):
            j = (k + 1) % n
            scale = grow if j == 0 else 1.0
            nodes, bend = kinks(place * reach[j] / scale, slopes[j] * scale)
            u = (place * reach[k])[:, None] - nodes[None]
            q = 0.5 * mean_parts(u, var[k], erf)[0] @ bend
            q[0] = 0.0
            q = np.maximum.accumulate(np.minimum(q, price[k]))
            if above:
                q[-1] = price[k]
            slopes[k] = q
    out = []
    for p, q in zip(price, slopes, strict=True):
        r = q[::more].copy()
        bend = np.r_[0.0, np.diff(r, 2), 0.0] / 12.0
        inside = np.r_[r[1:] < p, False]
        r[inside] -= bend[inside]
        r = np.maximum.accumulate(np.clip(r, 0.0, p))
        r[0] = 0.0
        out.append(r)
    return reach, out


def kinks(x: np.ndarray, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the places and the sizes of the jumps of ``F''`` on the whole line."""
    rise = np.r_[np.diff(q) / np.diff(x), 0.0]
    size = np.diff(rise)
    return np.r_[-x[:0:-1], x[1:]], np.r_[-size[::-1], size]


def exact_kinks(x: list[arb], q: list[arb]) -> tuple[list[arb], list[arb]]:
    """Return the same as ``kinks`` with balls."""
    rise = [(q[i + 1] - q[i]) / (x[i + 1] - x[i]) for i in range(len(x) - 1)] + [arb(0)]
    size = [b - a for a, b in zip(rise, rise[1:], strict=False)]
    return [-v for v in x[:0:-1]] + x[1:], [-v for v in size[::-1]] + size


def cost(x: arb, places: list[arb], slopes: list[arb], i: int, sums: list[arb]) -> arb:
    """Return ``F(x)`` for ``x`` between the places ``i`` and ``i + 1``."""
    if i >= len(places) - 1:
        return sums[-1] + slopes[-1] * (x - places[-1])
    d = x - places[i]
    rise = (slopes[i + 1] - slopes[i]) / (places[i + 1] - places[i])
    return sums[i] + slopes[i] * d + rise * d * d / 2


def check(job: tuple) -> tuple[str, int]:
    """Return a proved ``r_k`` for one fix and the knot of the band.

    ``F_k`` and the mean of ``F_{k+1}`` are convex. A convex function lies below its
    chord, and above it less the square of the width times the largest bend over eight.
    """
    ctx.prec = 128
    above, x, q, y, w, var, price, fine, scale = job
    var, price, scale = arb(var), arb(price), arb(scale)
    n = len(q) - 1
    xs = [arb(x) * i / n for i in range(n + 1)]
    qs = [arb(v) for v in q]
    ys = [arb(y) / scale * i / n for i in range(n + 1)]
    ws = [arb(v) * scale for v in w]
    for f in (qs, ws):
        if not (f[0] == 0 and all(not b < a for a, b in zip(f, f[1:], strict=False))):
            raise RuntimeError("the slope is not monotone")
    if above:
        band = next(i for i, v in enumerate(q) if v == q[-1])
        if not qs[-1] >= price:
            raise RuntimeError("a correction costs more than it saves")
    else:
        band = n
        if not (qs[-1] <= price and ws[-1] >= qs[-1]):
            raise RuntimeError("a slope is above the price")
    sums, other = [arb(0)], [arb(0)]
    for i in range(n):
        sums.append(sums[-1] + (qs[i] + qs[i + 1]) / 2 * (xs[i + 1] - xs[i]))
        other.append(other[-1] + (ws[i] + ws[i + 1]) / 2 * (ys[i + 1] - ys[i]))
    nodes, bend = exact_kinks(ys, ws)
    # The mean at the place v, less that of the formula without its constant.
    base = sum((-b * a * abs(a) / 4 for a, b in zip(nodes, bend, strict=True)), arb(0))
    step = xs[1] / fine
    count = band * fine
    if not above:
        while not step * count >= ys[-1]:
            count += 1
    gaps = []
    for i in range(count + 1):
        v = step * i
        total = sum(
            (
                b * mean_parts(v - a, var, None)[1]
                for a, b in zip(nodes, bend, strict=True)
            ),
            arb(0),
        )
        gaps.append(total / 4 - base - cost(v, xs, qs, i // fine, sums))
    rises = [(qs[i + 1] - qs[i]) / xs[1] for i in range(n)]
    if above:
        # The mean lies below its chord, F_k above its chord less the bend.
        out = None
        for i in range(count):
            top = gaps[i].max(gaps[i + 1]) + rises[i // fine] * step**2 / 8
            out = top if out is None else out.max(top)
        return digits(out.upper()), band
    most = max(((ws[i + 1] - ws[i]) / ys[1] for i in range(n)), key=float).upper()
    for i in range(n):
        most = most.max(((ws[i + 1] - ws[i]) / ys[1]).upper())
    out = None
    for i in range(count):
        low = gaps[i].min(gaps[i + 1]) - most * step**2 / 8
        out = low if out is None else out.min(low)
    # Beyond the last place the mean of F_{k+1} is at least F_{k+1}, both are straight.
    v = step * count
    end = other[-1] + ws[-1] * (v - ys[-1]) - cost(v, xs, qs, n, sums)
    return digits(out.min(end).lower()), band


def digits(a: arb) -> str:
    """Return a decimal string that contains the ball."""
    return a.str(60, more=True)


def bounds(
    law: dict, knots: int, fine: int, workers: int = 10, sides: tuple = (False, True)
) -> dict:
    """Return the proved floor and ceiling of the fuel in m/s per year.

    ``sides`` picks the floor (``False``), the ceiling (``True``) or both.
    """
    n = len(law["jumps"])
    best = [None] * n
    # The reach at the end of a period is that of the start in the smaller scale.
    low = high = None
    for _ in range(2):
        for k in range(n - 1, -1, -1):
            a, b = law["effects"][k]
            low = a if low is None else low.max(a)
            high = b if high is None else high.max(b)
            best[k] = (low, high)
        low, high = (low / law["grow"]).lower(), (high / law["grow"]).upper()
    law = {**law, "best": best}
    unit = arb(SPEED) * arb("365.25") / (law["period"] * arb(DAY))
    out = {"knots": knots, "fine": fine}
    with ProcessPoolExecutor(workers) as pool:
        for above in sides:
            reach, slopes = propose(law, knots, above)
            jobs = []
            for k in range(n):
                j = (k + 1) % n
                price = 1 / best[k][0] if above else 1 / best[k][1]
                price = price.upper() if above else price.lower()
                jobs.append(
                    (
                        above,
                        reach[k],
                        slopes[k].tolist(),
                        reach[j],
                        slopes[j].tolist(),
                        digits(law["jumps"][k]),
                        digits(price),
                        fine,
                        digits(law["grow"]) if j == 0 else "1",
                    )
                )
            parts = list(pool.map(check, jobs, chunksize=6))
            total = sum((arb(v) for v, _ in parts), arb(0)) * unit
            name = "ceiling_m_s_year" if above else "floor_m_s_year"
            out[name] = str((total.upper() if above else total.lower()).str(12))
    return out


def main() -> None:
    """Run the chain and print or store the results."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--fixes", type=int, default=FIXES)
    parser.add_argument("--save", type=Path, help="keep the scalar problem")
    parser.add_argument("--load", type=Path, help="use a kept scalar problem")
    args = parser.parse_args()
    if args.load:
        kept = json.loads(args.load.read_text(encoding="utf-8"))
        law = {
            **kept,
            "period": arb(kept["period"]),
            "grow": arb(kept["grow"]),
            "jumps": [arb(v) for v in kept["jumps"]],
            "effects": [(arb(a), arb(b)) for a, b in kept["effects"]],
        }
    else:
        law = chain(args.fixes)
        kept = {k: v for k, v in law.items() if k in ("proof", "covariance_gap")}
        kept |= {k: digits(law[k]) for k in ("period", "grow", "turn")}
        kept["mirror_check"], kept["seconds"] = law["mirror_check"], law["seconds"]
        kept["jumps"] = [digits(v) for v in law["jumps"]]
        kept["effects"] = [[digits(a), digits(b)] for a, b in law["effects"]]
        if args.save:
            args.save.write_text(json.dumps(kept), encoding="utf-8")
    rows = []
    for knots, fine in ((24, 4), (36, 6), (48, 8)):
        clock = time.perf_counter()
        rows.append(bounds(law, knots, fine))
        rows[-1]["seconds"] = round(time.perf_counter() - clock, 1)
        print(rows[-1], flush=True)
    result = {k: v for k, v in kept.items() if k not in ("jumps", "effects")}
    result["widest_jump"] = max(float(v.rad() / v.mid()) for v in law["jumps"])
    result["widest_effect"] = max(float((b - a) / a) for a, b in law["effects"])
    result["bounds"] = rows
    if args.output:
        args.output.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
