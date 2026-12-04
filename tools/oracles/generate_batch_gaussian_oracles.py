"""Generate high-precision references for the batch Gaussian log density.

Run offline from the repository root::

    python tools/oracles/generate_batch_gaussian_oracles.py

The script writes ``tests/data/batch_gaussian_oracles.json`` (``--output PATH``
writes elsewhere). The covariance is ``Sigma = 1 1' + 2^-40 I`` in dimension
3, a matrix with exactly representable entries whose condition number is
about ``3 * 2^40``, close to ``3.3e12``. For every test point the log density
is evaluated with mpmath at 60 and at 90 decimal digits from the exact binary
inputs, with an explicit determinant and an explicit inverse. A record is kept
only if the two precisions agree to 45 significant digits; that checks the
working precision, not the formula. The formula is the classical Gaussian
log density, not read from a source here.

The module imports nothing from ``probstat``.

References:
    [EQ-DIST-MVN-001]. No source was read for the formula.

"""

from __future__ import annotations

import argparse
import json
from fractions import Fraction
from pathlib import Path
from typing import Any

import mpmath

EPSILON = Fraction(1, 2**40)
POINTS = (
    (Fraction(1), Fraction(1), Fraction(1)),
    (Fraction(1), Fraction(0), Fraction(-1)),
    (Fraction(1, 2), Fraction(1, 4), Fraction(1, 8)),
    (Fraction(1), Fraction(1), Fraction(1) + Fraction(1, 2**30)),
)


def covariance_rows() -> list[list[Fraction]]:
    """Return ``1 1' + 2^-40 I`` as exact rationals.

    Returns:
        Three rows of three fractions.

    References:
        No mathematical equation is evaluated.

    """
    return [
        [Fraction(1) + (EPSILON if i == j else Fraction(0)) for j in range(3)]
        for i in range(3)
    ]


def log_density(point: tuple[Fraction, ...], digits: int) -> mpmath.mpf:
    """Return ``log N(point; 0, Sigma)`` at the given working precision.

    Args:
        point: Exact point (the mean is zero).
        digits: Decimal working precision.

    Returns:
        The log density with an explicit determinant and explicit inverse.

    References:
        [EQ-DIST-MVN-001].

    """
    mpmath.mp.dps = digits
    sigma = mpmath.matrix(
        [
            [mpmath.mpf(v.numerator) / v.denominator for v in row]
            for row in covariance_rows()
        ]
    )
    vector = mpmath.matrix([mpmath.mpf(v.numerator) / v.denominator for v in point])
    quadratic = (vector.T * mpmath.inverse(sigma) * vector)[0]
    return (
        -(3 * mpmath.log(2 * mpmath.pi) + mpmath.log(mpmath.det(sigma)) + quadratic) / 2
    )


def build() -> dict[str, Any]:
    """Return the JSON-ready record set.

    Returns:
        A dict with the exact inputs and one 40-digit string per point.

    Raises:
        RuntimeError: If the 60 and 90 digit evaluations disagree.

    References:
        [EQ-DIST-MVN-001].

    """
    records = []
    for point in POINTS:
        low = log_density(point, 60)
        high = log_density(point, 90)
        mpmath.mp.dps = 90
        if abs(low - high) > abs(high) * mpmath.mpf(10) ** -45:
            raise RuntimeError("precisions disagree")
        records.append(
            {
                "point": [f"{v.numerator}/{v.denominator}" for v in point],
                "log_density": mpmath.nstr(high, 40),
            }
        )
    return {
        "epsilon": f"{EPSILON.numerator}/{EPSILON.denominator}",
        "dimension": 3,
        "records": records,
    }


def main() -> None:
    """Write the reference file.

    References:
        No mathematical equation is evaluated.

    """
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[2]
        / "tests"
        / "data"
        / "batch_gaussian_oracles.json",
    )
    arguments = parser.parse_args()
    arguments.output.write_text(json.dumps(build(), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
