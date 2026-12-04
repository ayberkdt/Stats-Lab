"""Generate 40-digit references for dithered Gaussian bin masses in the far tails.

Run offline from the repository root::

    python tools/oracles/generate_dithered_tail_oracles.py

The script writes ``tests/data/dithered_tail_oracles.json``. A reading
``Y ~ N(mu, sigma^2)`` plus an independent uniform dither ``U`` on
``(-w/2, w/2)`` is reported as the bin of ``Y + U``. For every case ``(lo,
hi, w, mu, sigma)`` (binary doubles, the edges of one bin) it stores, as
decimal strings with 40 significant digits,

* ``mass`` = ``P(lo <= Y + U < hi)``,
* ``log_mass``, the logarithm of that mass, and
* ``d_mu`` and ``d_sigma``, the derivatives of the log mass with respect to
  ``mu`` and ``sigma``.

The route is the closed form of the box-smoothed normal law,
``mass = sigma/w * [Psi(x1) - Psi(x2) - Psi(x3) + Psi(x4)]`` with ``Psi(x) =
x Phi(x) + phi(x)`` and the four corners ``(hi + w/2 - mu)/sigma``, ``(hi -
w/2 - mu)/sigma``, ``(lo + w/2 - mu)/sigma`` and ``(lo - w/2 - mu)/sigma``
formed exactly from the doubles, with ``d mass / d mu = -sum s_i Phi(x_i)/w``
and ``d mass / d sigma = sum s_i phi(x_i)/w``. A bin above the mean is
reflected (``Y -> -Y`` keeps the mass and ``d/d sigma`` and changes the sign of
``d/d mu``, because the dither is symmetric) so that every argument of ``Psi``
is negative and no digits are lost to the large positive part; the working
precision is doubled until two precisions agree to 50 digits (the four terms
cancel like ``x^2`` and the second difference like the square of the box
size). A record is kept only if

* the mass agrees to 20 digits with a quadrature of the density of ``Y + U``
  over the bin (checked for every fourth record whose box is small enough), and
* the analytic derivatives of the log mass agree to 25 digits with a numerical
  derivative at 80 more digits (``mpmath.diff``).

That is precision stability plus two independent checks, not a proof of
accuracy. The module imports nothing from ``probstat``; the closed form and
the reflection are classical and were derived here, not read from a source.
``--output PATH`` writes elsewhere than the fixture.

References:
    [REF-NIST-DLMF]. The formulas are classical closed forms, not read from
    this source.

"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import mpmath
from mpmath import mp, mpf

GENERATOR_VERSION = "1"
STORED_DIGITS = 40
OUTPUT = Path(__file__).resolve().parents[2] / "tests" / "data"
FAR = 4.0


def _psi(x: mpf) -> mpf:
    """Return ``x Phi(x) + phi(x)``."""
    return x * mp.ncdf(x) + mp.npdf(x)


def _closed_form(
    lo: float, hi: float, w: float, mu: float, sigma: float, dps: int
) -> tuple[mpf, mpf, mpf]:
    """Return ``(mass, d mass/d mu, d mass/d sigma)`` at ``dps`` digits."""
    mp.dps = dps
    a, b, width, mean, scale = (mpf(v) for v in (lo, hi, w, mu, sigma))
    flip = (a + b) / 2 > mean
    if flip:
        a, b, mean = -b, -a, -mean
    half = width / 2
    xs = [(c - mean) / scale for c in (b + half, b - half, a + half, a - half)]
    signs = (1, -1, -1, 1)
    mass = scale / width * sum(s * _psi(x) for s, x in zip(signs, xs, strict=True))
    d_mu = -sum(s * mp.ncdf(x) for s, x in zip(signs, xs, strict=True)) / width
    d_sigma = sum(s * mp.npdf(x) for s, x in zip(signs, xs, strict=True)) / width
    return mass, (-d_mu if flip else d_mu), d_sigma


def _stable(
    lo: float, hi: float, w: float, mu: float, sigma: float
) -> tuple[mpf, mpf, mpf, int]:
    """Return the three values at a precision where two precisions agree."""
    dps = 100
    while dps <= 3200:
        first = _closed_form(lo, hi, w, mu, sigma, dps)
        second = _closed_form(lo, hi, w, mu, sigma, dps + 60)
        mp.dps = dps + 60
        # A slope may be zero (a bin symmetric about the mean), so the two
        # precisions are compared against the natural scale ``mass / sigma``.
        scale = abs(second[0]) / mpf(sigma)
        if second[0] != 0 and all(
            abs(x - y) <= max(abs(y), scale) * mpf(10) ** -50
            for x, y in zip(first, second, strict=True)
        ):
            return second[0], second[1], second[2], dps + 60
        dps *= 2
    raise RuntimeError(f"no stable precision for {(lo, hi, w, mu, sigma)}")


def _quadrature_check(
    lo: float, hi: float, w: float, mu: float, sigma: float, mass: mpf
) -> bool:
    """Return whether a quadrature of the density of ``Y + U`` agrees."""
    mp.dps = 50
    a, b, width, mean, scale = (mpf(v) for v in (lo, hi, w, mu, sigma))
    half = width / 2

    def density(t: mpf) -> mpf:
        upper = (t - mean + half) / scale
        lower = (t - mean - half) / scale
        if lower > 0:
            # Survival form: no difference of two values near one.
            return (mp.ncdf(-lower) - mp.ncdf(-upper)) / width
        return (mp.ncdf(upper) - mp.ncdf(lower)) / width

    # The density of a bin on the far side is a thin exponential: cut the bin
    # into pieces shorter than the length scale sigma^2/|distance|.
    near = min(abs(a - mean), abs(b - mean))
    pieces = int(2 + 6 * (b - a) * (near + width) / scale**2)
    edges = [a + (b - a) * i / pieces for i in range(pieces + 1)]
    value = mp.quad(density, edges, method="gauss-legendre")
    return bool(abs(value - mass) <= abs(mass) * mpf(10) ** -20)


def _derivative_check(
    lo: float,
    hi: float,
    w: float,
    mu: float,
    sigma: float,
    d_mu: mpf,
    d_sigma: mpf,
    dps: int,
) -> bool:
    """Return whether ``mpmath.diff`` of the log mass agrees with the formula."""
    mp.dps = dps + 80
    step = mpf(sigma) * mpf(10) ** -25

    def log_mass(mean: mpf, scale: mpf) -> mpf:
        a, b, width = mpf(lo), mpf(hi), mpf(w)
        flip = (a + b) / 2 > mean
        c, d, m = (-b, -a, -mean) if flip else (a, b, mean)
        half = width / 2
        xs = [(e - m) / scale for e in (d + half, d - half, c + half, c - half)]
        signs = (1, -1, -1, 1)
        total = scale / width * sum(s * _psi(x) for s, x in zip(signs, xs, strict=True))
        return mp.log(total)

    num_mu = mpmath.diff(lambda m: log_mass(m, mpf(sigma)), mpf(mu), h=step)
    num_sigma = mpmath.diff(lambda s: log_mass(mpf(mu), s), mpf(sigma), h=step)
    ok = True
    for exact, numeric in ((d_mu, num_mu), (d_sigma, num_sigma)):
        ok = ok and abs(numeric - exact) <= abs(exact) * mpf(10) ** -25
    return ok


def _text(value: mpf) -> str:
    """Return ``value`` with 40 significant digits."""
    return mpmath.nstr(value, STORED_DIGITS, min_fixed=1, max_fixed=0)


def _record(
    lo: float,
    hi: float,
    w: float,
    mu: float,
    sigma: float,
    k: int | None,
    step: float | None,
    check_quadrature: bool,
) -> dict[str, Any]:
    """Return one verified reference record."""
    mass, d_mass_mu, d_mass_sigma, dps = _stable(lo, hi, w, mu, sigma)
    mp.dps = dps
    log_mass = mp.log(mass)
    d_mu = d_mass_mu / mass
    d_sigma = d_mass_sigma / mass
    if check_quadrature and not _quadrature_check(lo, hi, w, mu, sigma, mass):
        raise RuntimeError(f"quadrature check failed for {(lo, hi, w, mu, sigma)}")
    mp.dps = dps
    if not _derivative_check(lo, hi, w, mu, sigma, d_mu, d_sigma, dps):
        raise RuntimeError(f"derivative check failed for {(lo, hi, w, mu, sigma)}")
    mp.dps = dps
    return {
        "k": k,
        "step": None if step is None else repr(step),
        "lo": repr(lo),
        "hi": repr(hi),
        "w": repr(w),
        "mu": repr(mu),
        "sigma": repr(sigma),
        "mass": _text(mass),
        "log_mass": _text(log_mass),
        "d_mu": _text(d_mu),
        "d_sigma": _text(d_sigma),
    }


def _corner(lo: float, hi: float, w: float, mu: float, sigma: float) -> mpf:
    """Return the standardized corner nearest to the mean (after reflection)."""
    mp.dps = 60
    a, b = mpf(lo), mpf(hi)
    mean = mpf(mu)
    if (a + b) / 2 > mean:
        a, b, mean = -b, -a, -mean
    return (b + mpf(w) / 2 - mean) / mpf(sigma)


STEP_WIDTHS = (
    (1.0, 1.0),
    (1.0, 0.5),
    (0.5, 2.0),
    (1.0, 0.01),
    (0.01, 1.0),
    (1e-3, 1e-3),
    (10.0, 10.0),
    (0.25, 0.25),
)
DISTANCES = (5.0, 7.0, 10.0, 12.0, 20.0, 38.0, 40.0, 100.0, 1000.0)
LOCATIONS = ((0.0, 1.0), (0.7, 0.3), (-12.5, 4.0))
LAW_QUANTIZERS = (
    (0.0, 1.0, 12.0, 12.0),
    (0.3, 1.0, 20.0, 20.0),
    (-0.4, 0.7, 25.0, 10.0),
    (0.0, 1.0, 30.0, 30.0),
    (0.3, 1.0, 16.0, 4.0),
    (0.0, 1.0, 40.0, 40.0),
)


NEAR_BOXES = (
    (1e-3, 1e-3),
    (1e-6, 1e-6),
    (1e-2, 1e-2),
    (1e-4, 1.0),
    (0.05, 0.05),
    (1e-3, 10.0),
    (1e-9, 1e-9),
    (1.0, 1.0),
    (0.5, 3.0),
)
NEAR_ALPHAS = (3.9, 3.0, 1.5, 0.5, 0.0, -0.7, -2.0)


def _cases() -> list[
    tuple[float, float, float, float, float, int | None, float | None]
]:
    """Return the ``(lo, hi, w, mu, sigma, k, step)`` cases."""
    out: list[tuple[float, float, float, float, float, int | None, float | None]] = []
    for mu, sigma in LOCATIONS:
        for step, w in STEP_WIDTHS:
            for z in DISTANCES:
                for side in (-1.0, 1.0):
                    k = round((mu + side * z * sigma) / step)
                    lo, hi = (k - 0.5) * step, (k + 0.5) * step
                    if _corner(lo, hi, w, mu, sigma) <= -FAR:
                        out.append((lo, hi, w, mu, sigma, k, step))
    # Kernel-only cases: huge distances and widths, tiny and huge scales, a
    # box much narrower than the dither and the reverse.
    extra = [
        (-1e5 - 0.5, -1e5 + 0.5, 1.0, 0.0, 1.0),
        (-1e10 - 0.5, -1e10 + 0.5, 1.0, 0.0, 1.0),
        (1e10 - 0.5, 1e10 + 0.5, 1.0, 0.0, 1.0),
        (-1.0000000000000002e20, -1e20, 1e10, 0.0, 1.0),
        (-1e100 * (1 + 2.0**-40), -1e100, 1e90, 0.0, 1.0),
        (-2.5e-4, -2.4e-4, 1e-5, 0.0, 1e-5),
        (-1e10 - 5e8, -1e10 + 5e8, 2e8, 0.0, 1e8),
        (-30.5, -29.5, 1e-9, 0.0, 1.0),
        (-30.0000000005, -29.9999999995, 1e-9, 0.0, 1.0),
        (-30.0000000005, -29.9999999995, 1.0, 0.0, 1.0),
        (-3e-3 - 5e-4, -3e-3 + 5e-4, 1e-3, 0.0, 1e-4),
        (29.5, 30.5, 1e-9, 0.0, 1.0),
        (-1000.5, -999.5, 1e-9, 0.0, 1.0),
        (-60.0, -20.0, 5.0, 0.0, 1.0),
        (-1e6, -1e3, 1e2, 0.0, 1.0),
    ]
    for lo, hi, w, mu, sigma in extra:
        assert _corner(lo, hi, w, mu, sigma) <= -FAR, (lo, hi, w, mu, sigma)
        out.append((lo, hi, w, mu, sigma, None, None))
    # Every bin of the bin law of a coarse quantizer (the law keeps the bins
    # within nine standard deviations plus the box) whose nearer corner is
    # ten or more standard deviations from the mean and whose mass is not
    # far below the double range.
    for mu, sigma, step, w in LAW_QUANTIZERS:
        reach = 9.0 * sigma + w + step
        for k in range(
            math.floor((mu - reach) / step), math.ceil((mu + reach) / step) + 1
        ):
            lo, hi = (k - 0.5) * step, (k + 0.5) * step
            if -37.0 <= _corner(lo, hi, w, mu, sigma) <= -10.0:
                out.append((lo, hi, w, mu, sigma, k, step))
    # Boxes of tiny standardized sides far out (the box integrals would
    # underflow without a scale) and narrow boxes nearer than ten standard
    # deviations, in front of the mean and beyond it, with the two sides of
    # the box in every ratio.
    for scale in (1e150, 1e160, 1e162, 1e170):
        out.append((-0.5, 0.5, 1.0, 5.0 * scale, scale, 0, 1.0))
    for q, w in NEAR_BOXES:
        for alpha in NEAR_ALPHAS:
            hi = -alpha - 0.5 * w
            lo = hi - q
            assert _corner(lo, hi, w, 0.0, 1.0) > -FAR
            out.append((lo, hi, w, 0.0, 1.0, None, None))
            out.append((-hi, -lo, w, 0.0, 1.0, None, None))
    unique: dict[tuple[float, float, float, float, float], Any] = {}
    for case in out:
        unique.setdefault(case[:5], case)
    return list(unique.values())


def _information(mu: float, sigma: float, step: float, w: float) -> dict[str, Any]:
    """Return the three sums ``sum_k grad p_k grad p_k' / p_k`` over all codes.

    Codes beyond 40 standard deviations plus the box are neglected (their
    mass is below ``1e-340``).
    """
    reach = 40.0 * sigma + step + w
    k_lo = math.floor((mu - reach) / step)
    k_hi = math.ceil((mu + reach) / step)
    total_mass = mpf(0)
    a_sum = b_sum = c_sum = mpf(0)
    for k in range(k_lo, k_hi + 1):
        lo, hi = (k - 0.5) * step, (k + 0.5) * step
        mass, d_m, d_s, dps = _stable(lo, hi, w, mu, sigma)
        mp.dps = 100
        total_mass += mass
        a_sum += d_m * d_m / mass
        b_sum += d_m * d_s / mass
        c_sum += d_s * d_s / mass
    mp.dps = 100
    return {
        "mu": repr(mu),
        "sigma": repr(sigma),
        "step": repr(step),
        "w": repr(w),
        "total_mass": _text(total_mass),
        "i_mm": _text(a_sum),
        "i_ms": _text(b_sum),
        "i_ss": _text(c_sum),
    }


def _information_cases() -> list[tuple[float, float, float, float]]:
    """Return the ``(mu, sigma, step, w)`` information cases."""
    return [
        (0.3, 1.0, 0.25, 0.25),
        (0.3, 1.0, 1.0, 1.0),
        (-0.4, 0.7, 0.5, 2.0),
        (0.3, 1.0, 12.0, 12.0),
        (0.0, 1.0, 3.0, 0.5),
        (0.3, 1.0, 0.2, 0.1),
    ]


def main() -> None:
    """Write the fixture."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    records = []
    for index, case in enumerate(_cases()):
        lo, hi, w, mu, sigma, k, step = case
        near = min(abs(lo - mu), abs(hi - mu))
        small = 2 + 6 * (hi - lo) * (near + w) / sigma**2 <= 400.0
        records.append(_record(lo, hi, w, mu, sigma, k, step, index % 4 == 0 and small))
    payload = {
        "generator": "generate_dithered_tail_oracles.py",
        "version": GENERATOR_VERSION,
        "mpmath": mpmath.__version__,
        "digits": STORED_DIGITS,
        "records": records,
        "information": [_information(*case) for case in _information_cases()],
    }
    path = args.output or OUTPUT / "dithered_tail_oracles.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {len(records)} records to {path}")


if __name__ == "__main__":
    main()
