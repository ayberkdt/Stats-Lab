"""Print high-precision references for ``Beta(a, 1)`` and ``Beta(1, b)`` tails.

Run offline from the repository root::

    python tools/oracles/generate_beta_shape_one_oracles.py

With a shape equal to one the regularized incomplete beta function has a
closed form: ``I_x(a, 1) = x^a`` and ``I_x(1, b) = 1 - (1 - x)^b``. The script
evaluates, at the exact value of the double nearest to each decimal text,
the two tails that are small for a small shape,
``1 - x^a`` (the survival function of ``Beta(a, 1)``) and
``1 - (1 - x)^b`` (the CDF of ``Beta(1, b)``), with mpmath at 50 decimal digits
and prints each as a ``repr`` of the correctly rounded double, together with a
second evaluation at 80 digits that must give the same double. The script
imports nothing from ``uncertis``; the numbers pasted into
``tests/test_recorded_defect_repairs.py`` come from its output.

References:
    [REF-NIST-DLMF-BETA]. The two closed forms are classical, not read from
    that source; the printed doubles agree between two precisions.

"""

from __future__ import annotations

import mpmath
from mpmath import mp, mpf

SHAPES = ("1e-20", "1e-15", "1e-12", "1e-9", "1e-8", "1e-6", "1e-4", "5e-4")
POINTS = ("0.01", "0.1", "0.2", "0.3", "0.5", "0.7", "0.8", "0.9", "0.95", "0.999")


def upper_tail_of_power(shape: str, point: str, digits: int) -> float:
    """Return ``1 - x^a`` rounded to a double at ``digits`` working digits.

    Args:
        shape: Text of the shape ``a``; the double nearest to it is used.
        point: Text of the point ``x``; the double nearest to it is used.
        digits: Working precision in decimal digits.

    Returns:
        The correctly rounded double of ``-expm1(a log x)``.

    References:
        [REF-NIST-DLMF-BETA]; the closed form is classical, not read.

    """
    mp.dps = digits
    return float(-mpmath.expm1(mpf(float(shape)) * mpmath.log(mpf(float(point)))))


def cdf_with_first_shape_one(shape: str, point: str, digits: int) -> float:
    """Return ``1 - (1 - x)^b`` rounded to a double at ``digits`` digits.

    Args:
        shape: Text of the second shape ``b``; the nearest double is used.
        point: Text of the point ``x``; the nearest double is used, and
            ``1 - x`` is formed exactly in mpmath.
        digits: Working precision in decimal digits.

    Returns:
        The correctly rounded double of ``-expm1(b log(1 - x))``.

    References:
        [REF-NIST-DLMF-BETA]; the closed form is classical, not read.

    """
    mp.dps = digits
    other = mpf(1) - mpf(float(point))
    return float(-mpmath.expm1(mpf(float(shape)) * mpmath.log(other)))


def main() -> None:
    """Print the reference table.

    References:
        No mathematical equation is evaluated beyond the closed forms above.

    """
    for shape in SHAPES:
        for point in POINTS:
            low = upper_tail_of_power(shape, point, 50)
            high = upper_tail_of_power(shape, point, 80)
            if low != high:
                raise RuntimeError(f"precision disagreement at {shape}, {point}")
            print(f"1 - {point}^{shape} = {low!r}")
    for shape in SHAPES:
        for point in POINTS:
            low = cdf_with_first_shape_one(shape, point, 50)
            high = cdf_with_first_shape_one(shape, point, 80)
            if low != high:
                raise RuntimeError(f"precision disagreement at {shape}, {point}")
            print(f"1 - (1 - {point})^{shape} = {low!r}")


if __name__ == "__main__":
    main()
