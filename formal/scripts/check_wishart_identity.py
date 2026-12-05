"""Cross-check the Wishart statements of the formal-verification note.

The checks run against the library.

Checks, with the library's own private helpers (the code that
``wishart_noise_information_gain`` runs):

1. ``theta - known_noise = covariance(nu) - covariance(nu + p)`` (Lean:
   ``StatsLab.Wishart.thetaExcess_eq``) on a grid, in double precision;
2. the symmetry ``excess(n, p) = excess(p, n)`` that Theorem W1 of the note predicts
   (the excess is the mutual information of two blocks of rows), in double precision
   and with mpmath at 50 digits;
3. positivity of the excess on the grid;
4. the two-term expansion of Theorem W2 at large ``nu`` with mpmath.

Exit code 0 when every check passes. Run from the repository root:
``PYTHONPATH=src python formal/scripts/check_wishart_identity.py``.
"""

from __future__ import annotations

import itertools
import math
import sys

import mpmath as mp

from uncertis.measurement.design.metrology.unknown_covariance import (
    _LOG_2PI,
    _digamma_sum,
    _matrix_t_entropy_core,
)
from uncertis.numerics.special.polygamma import digamma


def cov_gain(nu: float, n: int, d: int) -> float:
    """Return the field ``covariance`` of ``wishart_noise_information_gain``."""
    return (
        _matrix_t_entropy_core(nu, n, d)
        - 0.5 * n * d * (_LOG_2PI + 1.0)
        + 0.5
        * n
        * (d * math.log(2.0) + math.fsum(digamma(0.5 * (nu - i)) for i in range(d)))
    )


def excess(nu: float, n: int, p: int, d: int) -> float:
    """``theta - known_noise`` as the library computes it."""
    return (
        _matrix_t_entropy_core(nu, n, d)
        - _matrix_t_entropy_core(nu + p, n, d)
        - 0.5 * n * _digamma_sum(nu, d, p)
    )


mp.mp.dps = 50


def mp_cov_gain(nu, n, d):
    """Return the covariance gain in 50-digit arithmetic."""
    nu = mp.mpf(nu)

    def lgd(a):
        return mp.mpf(d) * (d - 1) / 4 * mp.log(mp.pi) + mp.fsum(
            mp.loggamma(a - mp.mpf(i) / 2) for i in range(d)
        )

    dsum = mp.fsum(
        mp.digamma((nu - i + n) / 2) - mp.digamma((nu - i) / 2) for i in range(d)
    )
    log_k = -mp.mpf(n) * d / 2 * mp.log(mp.pi) + lgd((nu + n) / 2) - lgd(nu / 2)
    core = -log_k + (nu + n) / 2 * dsum
    return (
        core
        - mp.mpf(n) * d / 2 * (mp.log(2 * mp.pi) + 1)
        + mp.mpf(n)
        / 2
        * (d * mp.log(2) + mp.fsum(mp.digamma((nu - i) / 2) for i in range(d)))
    )


def mp_excess(nu, n, p, d):
    """Return the excess in 50-digit arithmetic."""
    return mp_cov_gain(nu, n, d) - mp_cov_gain(mp.mpf(nu) + p, n, d)


def main() -> int:
    """Run the checks; return the exit code."""
    failures = 0
    worst_identity = 0.0
    worst_symmetry = 0.0
    smallest = math.inf
    for d, n, p in itertools.product((1, 2, 3, 5), (1, 2, 3, 7), (1, 2, 4, 6)):
        for offset in (0.05, 0.5, 1.0, 3.0, 10.0, 100.0):
            nu = d - 1 + offset
            e = excess(nu, n, p, d)
            rhs = cov_gain(nu, n, d) - cov_gain(nu + p, n, d)
            scale = max(1.0, abs(e), abs(cov_gain(nu, n, d)))
            worst_identity = max(worst_identity, abs(e - rhs) / scale)
            worst_symmetry = max(worst_symmetry, abs(e - excess(nu, p, n, d)) / scale)
            smallest = min(smallest, e)
            if e <= 0:
                failures += 1
                print(f"non-positive excess {e} at d={d} n={n} p={p} nu={nu}")
    print(f"1. identity, worst relative difference: {worst_identity:.2e}")
    print(
        f"2. symmetry n<->p (double), worst relative difference: {worst_symmetry:.2e}"
    )
    print(f"3. smallest excess on the grid: {smallest:.3e}")
    if worst_identity > 1e-10:
        failures += 1
    if worst_symmetry > 1e-9:
        failures += 1

    worst_mp = mp.mpf(0)
    for d, n, p, nu in (
        (2, 3, 2, "1.3"),
        (3, 1, 5, "2.01"),
        (4, 2, 7, "9.5"),
        (1, 4, 1, "0.2"),
    ):
        diff = abs(mp_excess(nu, n, p, d) - mp_excess(nu, p, n, d))
        worst_mp = max(worst_mp, diff)
    print(
        f"2'. symmetry n<->p (50 digits), worst absolute difference:"
        f" {mp.nstr(worst_mp, 3)}"
    )
    if worst_mp > mp.mpf("1e-40"):
        failures += 1

    for d, n, p in ((2, 3, 2), (3, 2, 5), (1, 1, 1), (4, 6, 3)):
        nu = mp.mpf(10) ** 7
        a = mp.mpf(n * p * d * (d + 1)) / 4
        b = (
            -mp.mpf(d * n * p)
            * (-4 * d * d + 3 * d * (n + p) - 6 * d + 3 * (n + p) + 2)
            / 12
        )
        e = mp_excess(nu, n, p, d)
        lead = e * nu**2
        second = (e - a / nu**2) * nu**3
        print(
            f"4. (d,n,p)=({d},{n},{p}): nu^2 excess = {mp.nstr(lead, 12)} (A = {a}),"
            f" nu^3 remainder = {mp.nstr(second, 8)} (B = {mp.nstr(b, 8)})"
        )
        if abs(lead - a) > mp.mpf("1e-5") * abs(a) or abs(second - b) > mp.mpf(
            "1e-4"
        ) * max(1, abs(b)):
            failures += 1
    print("FAILED" if failures else "all checks passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
