"""Generate 50-digit references for Gaussian bin masses far in the tails.

Run offline from the repository root::

    python tools/oracles/generate_quantized_tail_oracles.py

The script writes ``tests/data/quantized_tail_oracles.json``. For every case
``(a, b, mu, sigma)`` (binary doubles, the edges of one reading bin, a
censoring interval or a selection window) it stores, as decimal strings with
40 significant digits,

* ``log_mass`` = ``log(Phi(b') - Phi(a'))``,
* ``d_mu`` and ``d_sigma``, the derivatives of that logarithm with respect to
  ``mu`` and ``sigma`` (derivatives of the mass, not of an integer code),

with ``a' = (a - mu)/sigma`` and ``b' = (b - mu)/sigma`` formed exactly from
the doubles. A record is kept only if the evaluations at 80 and at 110
decimal digits agree to 60 digits and the analytic derivatives agree with a
numerical derivative of the log mass at 80 digits (``mpmath.diff``) to 30
digits. That is precision stability plus an independent derivative check, not
a proof of accuracy.

The module imports nothing from ``uncertis``. The formulas are the classical
ones: ``d mass / d mu = -(phi(b') - phi(a')) / sigma`` and ``d mass / d sigma
= -(b' phi(b') - a' phi(a')) / sigma``, written out below and not read from a
source. ``--output PATH`` writes elsewhere than the fixture.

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


def _std(edge: float, mu: float, sigma: float) -> mpf:
    """Return the exact standardized edge, infinities kept."""
    if math.isinf(edge):
        return mpf("inf") if edge > 0 else mpf("-inf")
    return (mpf(edge) - mpf(mu)) / mpf(sigma)


def _mass_derivatives(
    a: float, b: float, mu: float, sigma: float
) -> tuple[mpf, mpf, mpf]:
    """Return ``(log mass, d_mu, d_sigma)`` at the current precision."""
    x_lo, x_hi = _std(a, mu, sigma), _std(b, mu, sigma)
    s = mpf(sigma)

    def pdf(x: mpf) -> mpf:
        return mpf(0) if mpmath.isinf(x) else mp.npdf(x)

    def xpdf(x: mpf) -> mpf:
        return mpf(0) if mpmath.isinf(x) else x * mp.npdf(x)

    log_mass, mass = _log_and_mass(x_lo, x_hi)
    d_mu = -(pdf(x_hi) - pdf(x_lo)) / (s * mass)
    d_sigma = -(xpdf(x_hi) - xpdf(x_lo)) / (s * mass)
    return log_mass, d_mu, d_sigma


def _sf(x: mpf) -> mpf:
    """Return ``1 - Phi(x)`` through ``erfc`` (zero at plus infinity)."""
    if x == mpf("inf"):
        return mpf(0)
    if x > 10**6:
        # Asymptotic series phi(x)/x * sum (-1)^n (2n-1)!!/x^(2n); the term
        # ratio is below 1e-11 here, so the series is cut at 1e-100.
        total, term, n = mpf(1), mpf(1), 0
        while abs(term) > mpf(10) ** -100:
            n += 1
            term = -term * (2 * n - 1) / (x * x)
            total += term
        return mp.npdf(x) / x * total
    return mp.erfc(x / mp.sqrt(2)) / 2


def _record(a: float, b: float, mu: float, sigma: float) -> dict[str, Any]:
    """Return one verified reference record."""
    mp.dps = 80
    lo = _mass_derivatives(a, b, mu, sigma)
    mp.dps = 110
    hi = _mass_derivatives(a, b, mu, sigma)
    mp.dps = 80
    for first, second in zip(lo, hi, strict=True):
        scale = max(abs(first), mpf(10) ** -30)
        if abs(first - second) > scale * mpf(10) ** -60:
            raise RuntimeError(f"precision disagreement for {(a, b, mu, sigma)}")
    # Independent numerical derivatives of the log mass at 80 digits.
    # The step is a tiny fraction of sigma so that very small scales work, and
    # the precision grows with the size of the log mass being differenced.
    mp.dps = 80 + int(mp.log10(abs(lo[0]) + 1)) + 1
    step = mpf(sigma) * mpf(10) ** -25
    num_mu = mpmath.diff(
        lambda m: mp.log(_mass_at(a, b, m, mpf(sigma))), mpf(mu), h=step
    )
    num_sigma = mpmath.diff(
        lambda t: mp.log(_mass_at(a, b, mpf(mu), t)), mpf(sigma), h=step
    )
    mp.dps = 80
    for exact, numeric in ((lo[1], num_mu), (lo[2], num_sigma)):
        if abs(numeric - exact) > max(abs(exact), mpf(10) ** -25) * mpf(10) ** -25:
            raise RuntimeError(f"derivative check failed for {(a, b, mu, sigma)}")
    mp.dps = 80
    return {
        "a": _edge_text(a),
        "b": _edge_text(b),
        "mu": repr(mu),
        "sigma": repr(sigma),
        "log_mass": mpmath.nstr(lo[0], STORED_DIGITS, min_fixed=1, max_fixed=0),
        "d_mu": mpmath.nstr(lo[1], STORED_DIGITS, min_fixed=1, max_fixed=0),
        "d_sigma": mpmath.nstr(lo[2], STORED_DIGITS, min_fixed=1, max_fixed=0),
    }


def _mass_at(a: float, b: float, mu: mpf, sigma: mpf) -> mpf:
    """Return the mass for a real ``mu`` (used by the numerical derivative)."""
    x_lo = mpf("-inf") if a == -math.inf else (mpf(a) - mu) / sigma
    x_hi = mpf("inf") if b == math.inf else (mpf(b) - mu) / sigma
    return _log_and_mass(x_lo, x_hi)[1]


def _log_and_mass(x_lo: mpf, x_hi: mpf) -> tuple[mpf, mpf]:
    """Return ``(log mass, mass)`` of ``[x_lo, x_hi]`` for a standard normal.

    Half-line intervals subtract two survival values; an interval that
    contains the centre is one minus the two outer tails, so a mass that is
    one to the working precision still has the right logarithm.
    """
    if x_lo > 0:
        mass = _sf(x_lo) - _sf(x_hi)
        return mp.log(mass), mass
    if x_hi < 0:
        mass = _sf(-x_hi) - _sf(-x_lo)
        return mp.log(mass), mass
    tails = _sf(-x_lo if x_lo != mpf("-inf") else mpf("inf")) + _sf(x_hi)
    return mp.log1p(-tails), 1 - tails


def _edge_text(edge: float) -> str:
    """Return a JSON-safe text of an edge."""
    return repr(edge)


def _cases() -> list[tuple[float, float, float, float]]:
    """Return the ``(a, b, mu, sigma)`` cases."""
    out: list[tuple[float, float, float, float]] = []
    inf = math.inf
    for mu, sigma in ((0.0, 1.0), (0.7, 0.3), (-12.5, 4.0)):
        for d in (0.0, 5.0, 20.0, 40.0, 1000.0):
            for h in (1.0, 0.01, 1e-6):
                lo = mu + d * sigma
                out.append((lo, lo + h * sigma, mu, sigma))  # upper side
                hi = mu - d * sigma
                out.append((hi - h * sigma, hi, mu, sigma))  # lower side
            # Saturation bins: half-lines starting at the offset.
            out.append((mu + d * sigma, inf, mu, sigma))
            out.append((-inf, mu - d * sigma, mu, sigma))
            if d > 0:
                out.append((-inf, mu + d * sigma, mu, sigma))
                out.append((mu - d * sigma, inf, mu, sigma))
        # Straddling the centre, from very narrow to very wide.
        for lo_s, hi_s in (
            (-1.0, 1.0),
            (-1e-9, 2e-9),
            (-0.5, 0.5),
            (-3.0, 1000.0),
            (-40.0, 40.0),
            (-1e-3, 1e-3),
        ):
            out.append((mu + lo_s * sigma, mu + hi_s * sigma, mu, sigma))
        out.append((-inf, mu + 0.25 * sigma, mu, sigma))
        out.append((mu - 0.25 * sigma, inf, mu, sigma))
        out.append((-inf, inf, mu, sigma))
    # A very wide reading law over unit bins (resolution far below sigma).
    out.append((0.0, 1.0, 3.0, 1e8))
    out.append((5e8, 5e8 + 1.0, 0.0, 1e8))
    out.append((1e9, 1e9 + 1.0, 0.0, 1e8))
    # Unit-step converter codes ``k`` (edges ``k -+ 1/2``) near and far from the
    # mean 0.3, and narrow converter steps around the same mean.
    for sigma in (1.0, 0.5):
        for k in (0, 5, 20, 24, 26, 30, 36, 38, 40, 1000):
            out.append((k - 0.5, k + 0.5, 0.3, sigma))
            if k:
                out.append((-k - 0.5, -k + 0.5, 0.3, sigma))
    for step, k in ((1e-2, 31), (1e-3, 302), (1e-6, 300007), (1e-6, 5000000)):
        out.append(((k - 0.5) * step, (k + 0.5) * step, 0.3, 1.0))
    # Very wide bins and very small or very large scales: the standardized
    # edge or the standardized width overflows a double.
    out.append((0.0, 1.0, 0.0, 1e-300))
    out.append((5.0, 1e308, 0.0, 1.0))
    out.append((0.0, 1e300, 0.0, 1.0))
    out.append((0.0, 1e308, 0.0, 1e-10))
    out.append((-1e308, 1e308, 0.0, 0.5))
    out.append((-1e308, 1e308, 0.0, 1.0))
    out.append((1.0, 2.0, 0.0, 1e-300))
    out.append((0.5, 1.5, math.nextafter(0.5, 0.0), 1e-160))
    out.append((-1e300, 2.0, 0.0, 1e-5))
    out.append((-6.82e-149, math.inf, 5.08e-150, 1.85e-150))  # A = -40
    out.append((-5.5e-149, math.inf, 5.08e-150, 1.85e-150))  # A = -32.7
    # Bins whose nearer edge is below 25 sigma and whose farther edge is above
    # it (the old instrument route evaluated its series at the far edge).
    for step, code in ((1e-3, 25000), (5e-4, 50000), (1e-3, -25000)):
        out.append(((code - 0.5) * step, (code + 0.5) * step, 0.0, 1.0))
    out.append((math.nextafter(25.0, 0.0), 25.0004, 0.0, 1.0))
    out.append((24.9, 25.2, 0.0, 1.0))
    # Centre bins whose outer edge is near 35 sigma.
    out.append((-math.inf, 34.99, 0.0, 1.0))
    out.append((-2.0, 34.99, 0.0, 1.0))
    # The same bin placed with bin edges that are not multiples of sigma.
    out.append((12345.5, 12346.5, 3.0, 1.7))
    out.append((-12346.5, -12345.5, 3.0, 1.7))
    return out


def _information(
    mu: float,
    sigma: float,
    step: float,
    code_min: int | None,
    code_max: int | None,
) -> mpf:
    """Return ``sum_k (d p_k / d mu)^2 / p_k`` over all codes (40 digits).

    Code ``k`` covers ``[(k - 1/2) step, (k + 1/2) step)``; the end codes
    extend to infinity. Codes beyond 45 standard deviations are neglected
    (their mass is below ``1e-430``).
    """
    mp.dps = 40
    k_lo = math.floor((mu - 45.0 * sigma) / step)
    k_hi = math.ceil((mu + 45.0 * sigma) / step)
    if code_min is not None:
        k_lo = max(k_lo, code_min)
    if code_max is not None:
        k_hi = min(k_hi, code_max)
    total = mpf(0)
    for k in range(k_lo, k_hi + 1):
        lo = -math.inf if k == code_min else (k - 0.5) * step
        hi = math.inf if k == code_max else (k + 0.5) * step
        log_mass, d_mu, _ = _mass_derivatives(lo, hi, mu, sigma)
        total += mp.exp(log_mass) * d_mu * d_mu
    mp.dps = 80
    return total


def _information_cases() -> list[tuple[float, float, float, int | None, int | None]]:
    """Return the ``(mu, sigma, step, code_min, code_max)`` information cases."""
    return [
        (0.0, 1.0, 0.01, None, None),
        (0.3, 1.0, 0.25, None, None),
        (0.3, 1.0, 0.005, None, None),
        (2.7, 0.5, 1.0, -3, 3),
        (0.2, 0.3, 1.0, None, None),
        (1.9, 0.4, 0.5, -2, 4),
    ]


def main() -> None:
    """Write the fixture."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    seen: set[tuple[float, float, float, float]] = set()
    records = []
    for case in _cases():
        if case in seen:
            continue
        seen.add(case)
        records.append(_record(*case))
    payload = {
        "generator": "generate_quantized_tail_oracles.py",
        "version": GENERATOR_VERSION,
        "mpmath": mpmath.__version__,
        "digits": STORED_DIGITS,
        "records": records,
        "information": [
            {
                "mu": repr(mu),
                "sigma": repr(sigma),
                "step": repr(step),
                "code_min": code_min,
                "code_max": code_max,
                "information": mpmath.nstr(
                    _information(mu, sigma, step, code_min, code_max),
                    STORED_DIGITS,
                    min_fixed=1,
                    max_fixed=0,
                ),
            }
            for mu, sigma, step, code_min, code_max in _information_cases()
        ],
    }
    path = args.output or OUTPUT / "quantized_tail_oracles.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {len(records)} records to {path}")


if __name__ == "__main__":
    main()
