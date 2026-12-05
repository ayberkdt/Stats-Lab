"""Cross-check the cubature statements of the formal-verification note.

The checks run against the library.

1. The rule that ``ninth_degree_rule(2)`` stores equals, point by point, the closed form
   ``S20`` of ``StatsLabFormal/CubaturePlane.lean``.
2. The one-parameter family of 21-point solutions of the reduced equations (Section C2
   of the note): for each ``t`` the squared radii and weights in closed form; the
   script reports the range of ``t`` on which every squared radius is real and positive
   and every weight positive, and checks that ``t = 6`` gives ``T6`` and
   ``t* = 6 + 2 sqrt 3`` gives ``S20`` (origin weight zero).
3. The exactness of every family member at a few values of ``t`` by brute force on the
   points (all monomials of degree at most nine, double precision).

The range of ``t`` comes from a scan, not a proof; the scan step is printed.
Run from the repository root: ``PYTHONPATH=src python
formal/scripts/check_cubature_family.py``.
"""

from __future__ import annotations

import math
import sys

from uncertis.measurement.estimation.cubature_ninth_degree import ninth_degree_rule

S3 = math.sqrt(3.0)


def gm(i: int) -> float:
    """Return E X^i for X ~ N(0, 1)."""
    if i % 2:
        return 0.0
    out = 1.0
    for k in range(i - 1, 0, -2):
        out *= k
    return out


def orbit_points(w0, wa, a, wb, b, wc, c, wm, r, s):
    """Points of the plane rule from weights and squared radii (as in plane21)."""
    pts = [((0.0, 0.0), w0)]
    for w, sq in ((wa, a), (wb, b)):
        x = math.sqrt(sq)
        pts += [((x, 0.0), w), ((-x, 0.0), w), ((0.0, x), w), ((0.0, -x), w)]
    x = math.sqrt(c)
    pts += [((sx * x, sy * x), wc) for sx in (1, -1) for sy in (1, -1)]
    u, v = math.sqrt(r), math.sqrt(s)
    for p, q in ((u, v), (v, u)):
        pts += [((sx * p, sy * q), wm) for sx in (1, -1) for sy in (1, -1)]
    return pts


def s20():
    """Return the points of the closed form S20."""
    a = 6.0
    b = 4 * S3 - 6
    c = (3 + S3) / 2
    e = math.sqrt(60 + 24 * S3)
    r, s = (12 + 2 * S3 + e) / 2, (12 + 2 * S3 - e) / 2
    return orbit_points(
        0.0,
        1 / 48,
        a,
        59 / 624 + 17 * S3 / 312,
        b,
        5 / 39 - 2 * S3 / 39,
        c,
        1 / 312 - S3 / 624,
        r,
        s,
    )


def t6():
    """Return the points of the 21-point rule T6."""
    s33 = math.sqrt(33.0)
    return orbit_points(
        1 / 4,
        53 / 768 - 29 * s33 / 2816,
        (9 + s33) / 2,
        53 / 768 + 29 * s33 / 2816,
        (9 - s33) / 2,
        3 / 64,
        2.0,
        1 / 768,
        6 + 2 * S3,
        6 - 2 * S3,
    )


def family(t: float):
    """Return the family member ``t`` (None when a radius is not real)."""
    q = 6 / (12 + t * t)
    sig = 6 + t
    c = (3 - q * sig) / (1 - 2 * q)
    p = (9 - (1 - 2 * q) * c * c) / (2 * q)
    w3 = (1 - 2 * q) / (c * c)  # 4 wc
    w4 = q / p  # 4 wm
    ps = [2.0, sig]
    for _ in range(2, 5):
        ps.append(sig * ps[-1] - p * ps[-2])
    m = [None, 1, 3, 15, 105]
    mu = {k: m[k] - w3 * c**k - w4 * ps[k] for k in range(1, 5)}
    det = mu[1] * mu[3] - mu[2] ** 2
    ssum = (mu[1] * mu[4] - mu[2] * mu[3]) / det
    sprod = (mu[2] * mu[4] - mu[3] ** 2) / det
    disc = ssum * ssum - 4 * sprod
    dd = sig * sig - 4 * p
    if disc < 0 or dd < 0:
        return None
    a, b = (ssum + math.sqrt(disc)) / 2, (ssum - math.sqrt(disc)) / 2
    a1 = (mu[2] - b * mu[1]) / (a - b)
    a2 = mu[1] - a1
    w1, w2 = a1 / a, a2 / b  # 2 wa, 2 wb
    w0 = 1 - (2 * w1 + 2 * w2 + w3 + 2 * w4)
    r, s = (sig + math.sqrt(dd)) / 2, (sig - math.sqrt(dd)) / 2
    return dict(
        w0=w0, wa=w1 / 2, a=a, wb=w2 / 2, b=b, wc=w3 / 4, c=c, wm=w4 / 4, r=r, s=s
    )


def max_moment_error(pts) -> float:
    """Return the largest relative moment error up to degree 9."""
    worst = 0.0
    for i in range(10):
        for j in range(10 - i):
            val = math.fsum(w * x**i * y**j for (x, y), w in pts)
            worst = max(worst, abs(val - gm(i) * gm(j)) / max(1.0, gm(i) * gm(j)))
    return worst


def main() -> int:
    """Run the checks; return the exit code."""
    failures = 0
    rule = ninth_degree_rule(2)
    lib = sorted(
        (round(x, 12), round(y, 12), round(w, 14))
        for (x, y), w in zip(rule.points, rule.weights, strict=True)
    )
    ref = sorted(
        (round(x, 12), round(y, 12), round(w, 14)) for (x, y), w in s20() if w != 0.0
    )
    if len(lib) != len(ref):
        print(f"1. point counts differ: library {len(lib)}, closed form {len(ref)}")
        failures += 1
    else:
        diff = max(
            max(abs(u - v) for u, v in zip(p, q, strict=True))
            for p, q in zip(lib, ref, strict=True)
        )
        print(
            f"1. stored 2-D rule vs closed form S20: {len(lib)} points,"
            f" max difference {diff:.2e}"
        )
        failures += diff > 1e-9

    tstar = 6 + 2 * S3
    for name, pts, t in (("T6", t6(), 6.0), ("S20", s20(), tstar)):
        fam = family(t)
        famp = orbit_points(
            *(fam[k] for k in ("w0", "wa", "a", "wb", "b", "wc", "c", "wm", "r", "s"))
        )
        d = max(
            abs(w1 - w2) + abs(p1[0] - p2[0]) + abs(p1[1] - p2[1])
            for (p1, w1), (p2, w2) in zip(sorted(pts), sorted(famp), strict=True)
        )
        print(
            f"2. family at t = {t:.6f} vs {name}: max difference {d:.2e};"
            f" exactness error {max_moment_error(pts):.2e}"
        )
        failures += d > 1e-9

    step = 1e-4
    good = []
    t = 0.0
    while t < 20.0:
        t += step
        f = family(t)
        if f is None:
            continue
        radii_ok = min(f["a"], f["b"], f["c"], f["r"], f["s"]) > 0
        weights_ok = min(f["wa"], f["wb"], f["wc"], f["wm"]) > 0
        if radii_ok and weights_ok and f["w0"] > 0:
            good.append(t)
    lo, hi = min(good), max(good)
    contiguous = all(b - a < 1.5 * step for a, b in zip(good, good[1:], strict=False))
    print(
        f"3. all weights (origin included) positive for t in about"
        f" ({lo:.4f}, {hi:.4f}),"
        f" step {step}, contiguous: {contiguous}; t* = {tstar:.6f}"
    )
    failures += not contiguous or abs(hi - tstar) > 2 * step
    for t in (3.0, 4.5, 6.0, 8.0, 9.0):
        f = family(t)
        pts = orbit_points(
            *(f[k] for k in ("w0", "wa", "a", "wb", "b", "wc", "c", "wm", "r", "s"))
        )
        err = max_moment_error(pts)
        print(f"4. family t = {t}: exactness error {err:.2e}")
        failures += err > 1e-9
    print("FAILED" if failures else "all checks passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
