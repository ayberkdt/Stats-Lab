"""Exact-arithmetic reference for discrete Fourier sums (standard library only).

This module does not import the library under test. It evaluates the
definition ``X_k = sum_n x_n exp(-/+ 2 pi i k n / N)`` with

- the samples taken exactly: a binary64 number is a dyadic rational and is
  converted to an integer multiple of a common power of two;
- the roots of unity as fixed-point integers with ``BITS`` fractional bits,
  obtained by a route unrelated to the one the library uses: ``pi`` from
  Machin's formula in integer arithmetic, ``exp(-2 pi i / N)`` from its
  Taylor series in integer arithmetic, and the other roots by repeated
  multiplication, whose rounding error grows linearly and stays far below
  the last bit kept;
- the sums as exact integer sums.

The only error of a reference coefficient is that of the roots: at most
``ROOT_ERROR`` in each component, hence at most ``2 ROOT_ERROR sum |x_n|``
in a coefficient, which is some sixty decimal orders below binary64
rounding. No library sine or cosine and no floating-point addition is
involved.

References:
    [REF-COOLEY-TUKEY-1965] (the transform being referenced),
    [REF-HIGHAM-2002] (error of a sum of products). The Machin and Taylor
    series are textbook identities.

"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from fractions import Fraction
from functools import lru_cache
from operator import mul

BITS = 256
"""Fractional bits of the roots handed out."""

_GUARD = 96
_WORK = BITS + _GUARD

ROOT_ERROR = Fraction(1, 2 ** (BITS - 8))
"""Bound of the absolute error of each component of a root, for ``N <= 2^24``."""


def _arctan_inverse(x: int, bits: int) -> int:
    """Return ``arctan(1 / x) 2^bits`` for an integer ``x > 1``, truncated.

    Args:
        x: Integer larger than one.
        bits: Fractional bits.

    Returns:
        The fixed-point value; the alternating series is summed until a term
        vanishes.

    References:
        [REF-HIGHAM-2002]. Gregory's series.

    """
    power = (1 << bits) // x
    total = power
    square = x * x
    k = 1
    while power:
        power //= square
        term = power // (2 * k + 1)
        total += -term if k % 2 else term
        k += 1
    return total


@lru_cache(maxsize=4)
def _pi(bits: int) -> int:
    """Return ``pi 2^bits`` from Machin's formula, with spare bits dropped.

    Args:
        bits: Fractional bits.

    Returns:
        The fixed-point value, in error by less than one unit.

    References:
        [REF-HIGHAM-2002]. Machin: ``pi = 16 arctan(1/5) - 4 arctan(1/239)``.

    """
    extra = 32
    wide = bits + extra
    value = 16 * _arctan_inverse(5, wide) - 4 * _arctan_inverse(239, wide)
    return value >> extra


def _first_root(order: int, bits: int) -> tuple[int, int]:
    """Return ``exp(-2 pi i / order) 2^bits`` as a pair of integers.

    Args:
        order: Positive integer ``N``.
        bits: Fractional bits.

    Returns:
        ``(cos, -sin)`` of ``2 pi / N`` in fixed point, from the Taylor
        series of the exponential summed until a term vanishes.

    References:
        [REF-HIGHAM-2002]. Taylor series of ``exp``.

    """
    one = 1 << bits
    angle = 2 * _pi(bits) // order
    # exp(-i a) = sum_k (-i a)^k / k!; carry the term as (real, imag).
    real, imag = one, 0
    term_real, term_imag = one, 0
    k = 1
    while abs(term_real) > 1 or abs(term_imag) > 1:
        # term *= (-i a) / k; floor division leaves a term at -1 or 0.
        term_real, term_imag = (
            (term_imag * angle >> bits) // k,
            -((term_real * angle >> bits) // k),
        )
        real += term_real
        imag += term_imag
        k += 1
    return real, imag


@lru_cache(maxsize=8)
def root_table(order: int) -> tuple[tuple[int, int], ...]:
    """Return ``exp(-2 pi i j / N) 2^BITS`` for ``j = 0 .. N - 1``.

    Args:
        order: Positive integer ``N``, at most ``2^24``.

    Returns:
        Pairs ``(real, imag)`` of integers; each component is within
        ``ROOT_ERROR`` of the exact value.

    Raises:
        ValueError: If ``order`` is not in ``1 .. 2^24``.

    References:
        [REF-COOLEY-TUKEY-1965]. Roots by repeated multiplication with
        ``_GUARD`` spare bits.

    """
    if not 1 <= order <= 1 << 24:
        raise ValueError("order must be in 1 .. 2^24")
    step_real, step_imag = _first_root(order, _WORK)
    real, imag = 1 << _WORK, 0
    table = []
    for _ in range(order):
        table.append((real >> _GUARD, imag >> _GUARD))
        real, imag = (
            (real * step_real - imag * step_imag) >> _WORK,
            (real * step_imag + imag * step_real) >> _WORK,
        )
    return tuple(table)


def exact_root(index: int, order: int) -> tuple[Fraction, Fraction]:
    """Return ``exp(-2 pi i index / order)`` as a pair of rationals.

    Args:
        index: Any integer.
        order: Positive integer.

    Returns:
        ``(real, imag)``, each within ``ROOT_ERROR`` of the exact value.

    References:
        [REF-COOLEY-TUKEY-1965].

    """
    real, imag = root_table(order)[index % order]
    return Fraction(real, 1 << BITS), Fraction(imag, 1 << BITS)


def _dyadic(values: Sequence[complex]) -> tuple[list[int], list[int], int]:
    """Return the samples as integers over a common power of two.

    Args:
        values: Finite real or complex binary64 samples.

    Returns:
        ``(real, imag, shift)`` with ``x_n = (real_n + i imag_n) / 2^shift``
        exactly.

    References:
        [REF-HIGHAM-2002]. A binary64 number is a dyadic rational.

    """
    parts = [(Fraction(complex(v).real), Fraction(complex(v).imag)) for v in values]
    shift = max(
        max(re.denominator.bit_length(), im.denominator.bit_length())
        for re, im in parts
    )
    scale = 1 << shift
    return (
        [int(re * scale) for re, _ in parts],
        [int(im * scale) for _, im in parts],
        shift,
    )


def exact_dft(
    values: Sequence[complex],
    *,
    inverse: bool = False,
    bins: Iterable[int] | None = None,
) -> list[tuple[Fraction, Fraction]]:
    """Return coefficients of the discrete Fourier sum as rationals.

    Args:
        values: Finite real or complex binary64 samples, non-empty.
        inverse: ``False`` for ``sum_n x_n exp(-2 pi i k n / N)``; ``True``
            for ``sum_n x_n exp(+2 pi i k n / N)``. No scale factor either
            way.
        bins: The indices ``k`` wanted; all ``N`` when ``None``.

    Returns:
        One ``(real, imag)`` pair per requested bin; each is within
        ``2 ROOT_ERROR sum_n (|Re x_n| + |Im x_n|)`` of the exact sum.

    References:
        [REF-COOLEY-TUKEY-1965] (definition of the sum).

    """
    n = len(values)
    real, imag, shift = _dyadic(values)
    table = root_table(n)
    cosines = [entry[0] for entry in table]
    # entry[1] is -sin for the forward sign.
    sines = [entry[1] if not inverse else -entry[1] for entry in table]
    denominator = 1 << (shift + BITS)
    has_imag = any(imag)
    out = []
    for k in range(n) if bins is None else bins:
        index = [(k * j) % n for j in range(n)]
        cos_row = [cosines[i] for i in index]
        sin_row = [sines[i] for i in index]
        total_real = sum(map(mul, real, cos_row))
        total_imag = sum(map(mul, real, sin_row))
        if has_imag:
            total_real -= sum(map(mul, imag, sin_row))
            total_imag += sum(map(mul, imag, cos_row))
        out.append(
            (Fraction(total_real, denominator), Fraction(total_imag, denominator))
        )
    return out


def absolute_sum(values: Sequence[complex]) -> Fraction:
    """Return ``sum_n (|Re x_n| + |Im x_n|)`` exactly.

    Args:
        values: Finite real or complex binary64 samples.

    Returns:
        The sum as a rational; it bounds every coefficient of the transform.

    References:
        [REF-HIGHAM-2002].

    """
    return sum(
        (
            abs(Fraction(complex(v).real)) + abs(Fraction(complex(v).imag))
            for v in values
        ),
        Fraction(0),
    )


def deviation(got: complex, exact: tuple[Fraction, Fraction]) -> Fraction:
    """Return the larger component difference between a value and a reference.

    Args:
        got: A computed coefficient with finite components.
        exact: The reference pair.

    Returns:
        ``max(|Re got - Re exact|, |Im got - Im exact|)`` exactly.

    References:
        [REF-HIGHAM-2002].

    """
    value = complex(got)
    return max(
        abs(Fraction(value.real) - exact[0]), abs(Fraction(value.imag) - exact[1])
    )


UNIT_ROUNDOFF = Fraction(1, 2**53)
"""Unit roundoff of binary64."""


def fast_budget_squared(samples: Sequence[complex], factor: int = 4) -> Fraction:
    """Return the square of the rounding budget of a fast transform.

    Args:
        samples: The input of the transform.
        factor: The constant in front; 4 unless a test states another.

    Returns:
        ``(factor u (ceil(log2 N) + 3))^2 N sum |x_n|^2`` exactly; a
        coefficient of a fast transform may deviate by its square root.

    References:
        [REF-HIGHAM-2002]. The shape (normwise, growing with ``log2 N``)
        is that of the bound known for the radix-2 transform; the constant
        is chosen here and is not a proved one, so the budget is a test
        threshold and not a theorem.

    """
    n = len(samples)
    levels = max(n - 1, 1).bit_length() + 3
    energy = sum(
        (
            Fraction(complex(v).real) ** 2 + Fraction(complex(v).imag) ** 2
            for v in samples
        ),
        Fraction(0),
    )
    return (factor * UNIT_ROUNDOFF * levels) ** 2 * n * energy


def direct_budget(samples: Sequence[complex]) -> Fraction:
    """Return the rounding budget of a direct sum taken with ``math.fsum``.

    Args:
        samples: The input of the transform.

    Returns:
        ``4 u sum_n (|Re x_n| + |Im x_n|)`` exactly, independent of ``N``.

    References:
        [REF-HIGHAM-2002], [REF-PYTHON-MATH]. Rounded products and rounded
        roots, then a sum that does not accumulate rounding; the constant
        leaves room for the last-bit caveat of ``math.fsum``.

    """
    return 4 * UNIT_ROUNDOFF * absolute_sum(samples)
