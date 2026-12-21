"""Convolution of finite sequences: the direct sum, one transform, or blocks.

The linear convolution of ``a`` (length ``M``) and ``b`` (length ``N``) is
``c_k = sum_j a_j b_(k-j)`` for ``k = 0 .. M + N - 2`` [EQ-NUM-CONV-001]. It
is computed in one of four ways, and the result says nothing about which one
ran, so :func:`plan_convolution` reports the choice before anything is
computed:

- ``"direct"``: every output is the ``math.fsum`` of its products. The error
  of an output is bounded by the rounding of its own products
  [EQ-NUM-CONV-004], so an output that is small because few or small terms
  enter it is as accurate, relatively, as a large one. ``M N`` products.
- ``"fft"``: one circular convolution of a padded length, by three
  transforms [EQ-NUM-CONV-002]. The error of every output is of the order
  of the unit roundoff times ``||a||_2 ||b||_2``, whatever the size of that
  output: outputs far below that level are not resolved, and integer input
  does not give integer output.
- ``"overlap_add"`` and ``"overlap_save"``: the longer sequence is cut into
  blocks, each convolved with the shorter one by transforms of one moderate
  length [EQ-NUM-CONV-003]. The same accuracy statement as ``"fft"``.
- ``"auto"``: the cheapest of ``"direct"``, ``"fft"`` and ``"overlap_add"``
  by a work model [EQ-NUM-CONV-005] whose units were fitted to timings.

Real input gives real output through real-input transforms; one complex item
makes the whole computation complex.

Scale safety: a product or a partial sum that leaves the binary64 range does
not produce ``inf`` or ``nan``. The direct sum is then repeated on mantissas
and exponents, and the transform routes work on inputs whose largest
component was brought into ``[1/2, 1)`` by an exact power of two. A result
that is itself not representable raises ``OverflowError``.

References:
    [EQ-NUM-CONV-001] to [EQ-NUM-CONV-005], [REF-STOCKHAM-1966] (convolution
    by transforms and in sections), [REF-HIGHAM-2002] (error of a sum of
    products).

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import chain
from numbers import Real
from operator import add, mul
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core.validation import require_finite_complex, require_finite_real
from uncertis.numerics.transforms.planning import (
    _POINTWISE_UNIT,
    BACKENDS,
    _bluestein_work,
    _check_choice,
    _convolution_length,
    _mixed_work,
    _stage_radices,
    cached_plan,
    cached_real_plan,
)

CONVOLUTION_METHODS = ("auto", "direct", "fft", "overlap_add", "overlap_save")
"""Algorithm selectors of :func:`convolve`."""

CONVOLUTION_MODES = ("full", "same", "valid")
"""Which part of the full convolution is returned [EQ-NUM-CONV-001]."""

CIRCULAR_METHODS = ("auto", "direct", "fft")
"""Algorithm selectors of :func:`circular_convolve`."""

# Units of the work model [EQ-NUM-CONV-005], relative to one radix-2
# butterfly of the transform kernels (the unit of [EQ-NUM-FFT-009]). They were
# fitted to timings of the two routes and decide only which correct route
# runs; they are not run times.
_DIRECT_PRODUCT_UNIT = 0.2
_DIRECT_OUTPUT_UNIT = 2.5
_COMPLEX_DIRECT_FACTOR = 5.0
_TRANSFORM_CALL_UNIT = 50.0
_CIRCULAR_SAMPLE_UNIT = 1.0
_BLOCK_SAMPLE_UNIT = 1.3

# An input whose largest component has a binary exponent outside this window
# is rescaled before a transform route [EQ-NUM-CONV-004].
_SAFE_EXPONENT = 256

_Samples = list[Any]


# ------------------------------------------------------------- validation


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _samples(values: object, name: str) -> tuple[_Samples, bool]:
    """Return a non-empty finite sequence as a list, and whether it is real.

    Args:
        values: Candidate sequence of real or complex numbers.
        name: Argument name for the message.

    Returns:
        ``(data, real)``: ``float`` items and ``True`` when every item is a
        real number, built-in ``complex`` items and ``False`` otherwise.

    Raises:
        TypeError: If the argument is not a sequence of numbers.
        ValueError: If it is empty or an item is not finite.

    References:
        [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

    """
    if isinstance(values, (str, bytes, bytearray)):
        raise TypeError(f"{name} must be a sequence of numbers")
    try:
        items = list(values)  # type: ignore[call-overload]
    except TypeError:
        raise TypeError(f"{name} must be a sequence of numbers") from None
    if not items:
        raise ValueError(f"{name} must be non-empty")
    if all(isinstance(item, Real) for item in items):
        return [require_finite_real(item, name=name) for item in items], True
    return [require_finite_complex(item, name=name) for item in items], False


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _as_complex(data: _Samples, real: bool) -> _Samples:
    """Return the samples as built-in ``complex`` numbers.

    Args:
        data: Validated samples.
        real: Whether they are ``float``.

    Returns:
        The same values as ``complex``.

    References:
        [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

    """
    return list(map(complex, data)) if real else data


# ---------------------------------------------------------------- scaling


@_equation("EQ-NUM-CONV-004")
def _peak_exponent(data: _Samples, real: bool) -> int | None:
    """Return the binary exponent of the largest component, if there is one.

    Args:
        data: Validated samples.
        real: Whether they are ``float``.

    Returns:
        ``e`` with ``max |component| 2^-e`` in ``[1/2, 1)``; ``None`` when
        every sample is zero.

    References:
        [EQ-NUM-CONV-004]. No equation is evaluated.

    """
    if real:
        peak = max(map(abs, data))
    else:
        peak = max(
            max(abs(value.real) for value in data),
            max(abs(value.imag) for value in data),
        )
    return math.frexp(peak)[1] if peak > 0.0 else None


@_equation("EQ-NUM-CONV-004")
@_equation("EQ-NUM-FFT-007")
def _rescaled(data: _Samples, real: bool, exponent: int) -> tuple[_Samples, int]:
    """Bring the samples into a safe range by an exact power of two.

    Args:
        data: Validated samples, not all zero.
        real: Whether they are ``float``.
        exponent: Binary exponent of the largest component.

    Returns:
        ``(data 2^-shift, shift)``; ``shift`` is the exponent when it is
        outside the safe window and ``0`` otherwise, and then the list is
        returned as it is.

    Equation:
        [EQ-NUM-CONV-004].

    References:
        [EQ-NUM-CONV-004], [EQ-NUM-FFT-007].

    """
    if abs(exponent) <= _SAFE_EXPONENT:
        return data, 0
    if real:
        return [math.ldexp(value, -exponent) for value in data], exponent
    return [
        complex(math.ldexp(value.real, -exponent), math.ldexp(value.imag, -exponent))
        for value in data
    ], exponent


@_equation("EQ-NUM-CONV-004")
@_source(
    "REF-PYTHON-MATH",
    where="Python 3.12 math: math.ldexp",
    review="locator_checked",
    relation="background",
    note="Documented behavior of directly called math primitives.",
)
def _restore(value: float, shift: int) -> float:
    """Return ``value 2^shift``, refusing a result outside binary64.

    Args:
        value: A finite number.
        shift: Binary exponent to restore.

    Returns:
        The rescaled number, rounded as ``math.ldexp`` rounds a subnormal.

    Raises:
        OverflowError: If the result is not representable.

    Equation:
        [EQ-NUM-CONV-004].

    References:
        [EQ-NUM-CONV-004], [REF-PYTHON-MATH].

    """
    try:
        return math.ldexp(value, shift)
    except OverflowError:
        raise OverflowError(
            "a value of the result exceeds the largest binary64 number"
        ) from None


@_equation("EQ-NUM-CONV-004")
def _restore_all(values: _Samples, real: bool, shift: int) -> _Samples:
    """Restore the binary exponent of every value.

    Args:
        values: Results computed on rescaled input.
        real: Whether they are ``float``.
        shift: Sum of the exponents removed from the two inputs.

    Returns:
        The results at the scale of the input.

    Raises:
        OverflowError: If a result is not representable.

    Equation:
        [EQ-NUM-CONV-004].

    References:
        [EQ-NUM-CONV-004].

    """
    if not shift:
        return values
    if real:
        return [_restore(value, shift) for value in values]
    return [
        complex(_restore(value.real, shift), _restore(value.imag, shift))
        for value in values
    ]


# ------------------------------------------------------------- direct sum


@_equation("EQ-NUM-CONV-004")
def _wide_dot(left: Sequence[float], right: Sequence[float]) -> float:
    """Return ``sum_i left_i right_i`` when the plain sum left the range.

    Every product is formed from mantissas, so it cannot overflow; the terms
    are summed relative to the largest exponent present, and the exponent is
    restored once at the end.

    Args:
        left: Finite numbers.
        right: Finite numbers, as many.

    Returns:
        The sum, with the rounding of the products only.

    Raises:
        OverflowError: If the sum is not representable.

    Equation:
        [EQ-NUM-CONV-004].

    References:
        [EQ-NUM-CONV-004].

    """
    terms: list[tuple[float, int]] = []
    for x, y in zip(left, right, strict=True):
        if x != 0.0 and y != 0.0:
            mantissa_x, exponent_x = math.frexp(x)
            mantissa_y, exponent_y = math.frexp(y)
            terms.append((mantissa_x * mantissa_y, exponent_x + exponent_y))
    if not terms:
        return 0.0
    top = max(exponent for _, exponent in terms)
    total = math.fsum(math.ldexp(value, exponent - top) for value, exponent in terms)
    return _restore(total, top)


@_equation("EQ-NUM-CONV-004")
@_source(
    "REF-PYTHON-MATH",
    where="Python 3.12 math: math.fsum, math.isinf",
    review="locator_checked",
    relation="background",
    note="Documented behavior of directly called math primitives.",
)
def _dot(left: Sequence[float], right: Sequence[float]) -> float:
    """Return ``sum_i left_i right_i`` summed by ``math.fsum``.

    Args:
        left: Finite numbers.
        right: Finite numbers, as many.

    Returns:
        The sum of the rounded products; when a product or a partial sum
        leaves the binary64 range the sum is repeated by :func:`_wide_dot`.

    Raises:
        OverflowError: If the sum is not representable.

    Equation:
        [EQ-NUM-CONV-004].

    References:
        [EQ-NUM-CONV-004], [REF-PYTHON-MATH].

    """
    try:
        total = math.fsum(map(mul, left, right))
    except (OverflowError, ValueError):
        return _wide_dot(left, right)
    if math.isinf(total):
        return _wide_dot(left, right)
    return total


@_equation("EQ-NUM-CONV-004")
@_source(
    "REF-PYTHON-MATH",
    where="Python 3.12 math: math.fsum, math.isinf",
    review="locator_checked",
    relation="background",
    note="Documented behavior of directly called math primitives.",
)
def _dot_pair(
    left: Sequence[float],
    right: Sequence[float],
    other_left: Sequence[float],
    other_right: Sequence[float],
) -> float:
    """Return ``sum_i left_i right_i + sum_i other_left_i other_right_i``.

    One component of a complex product sum is two real product sums; they
    are summed by one ``math.fsum`` so that cancellation between them costs
    no accuracy.

    Args:
        left: Finite numbers.
        right: Finite numbers, as many.
        other_left: Finite numbers.
        other_right: Finite numbers, as many as ``other_left``.

    Returns:
        The sum of the rounded products; repeated by :func:`_wide_dot` when
        a product or a partial sum leaves the binary64 range.

    Raises:
        OverflowError: If the sum is not representable.

    Equation:
        [EQ-NUM-CONV-004].

    References:
        [EQ-NUM-CONV-004], [REF-PYTHON-MATH].

    """
    try:
        total = math.fsum(
            chain(map(mul, left, right), map(mul, other_left, other_right))
        )
    except (OverflowError, ValueError):
        total = math.inf
    if math.isinf(total):
        return _wide_dot(list(left) + list(other_left), list(right) + list(other_right))
    return total


@_equation("EQ-NUM-CONV-001")
@_equation("EQ-NUM-CONV-004")
def _direct_range(
    a: _Samples, b: _Samples, real: bool, start: int, stop: int
) -> _Samples:
    """Return outputs ``start .. stop - 1`` of the full convolution, directly.

    Args:
        a: First sequence, validated.
        b: Second sequence, validated, of the same kind.
        real: Whether both are ``float``.
        start: First output index, at least 0.
        stop: One past the last output index, at most ``M + N - 1``.

    Returns:
        ``c_k = sum_j a_j b_(k-j)``, each component one ``math.fsum``.

    Raises:
        OverflowError: If an output is not representable.

    Equation:
        [EQ-NUM-CONV-001].

    References:
        [EQ-NUM-CONV-001], [EQ-NUM-CONV-004].

    """
    m, n = len(a), len(b)
    if real:
        reversed_b = b[::-1]
        out: _Samples = []
        for k in range(start, stop):
            low = max(0, k - n + 1)
            high = min(k, m - 1) + 1
            offset = n - 1 - k
            out.append(_dot(a[low:high], reversed_b[offset + low : offset + high]))
        return out
    a_real = [value.real for value in a]
    a_imag = [value.imag for value in a]
    a_minus = [-value for value in a_imag]
    b_real = [value.real for value in reversed(b)]
    b_imag = [value.imag for value in reversed(b)]
    out = []
    for k in range(start, stop):
        low = max(0, k - n + 1)
        high = min(k, m - 1) + 1
        first = n - 1 - k + low
        last = n - 1 - k + high
        right_real = b_real[first:last]
        right_imag = b_imag[first:last]
        left_real = a_real[low:high]
        out.append(
            complex(
                _dot_pair(left_real, right_real, a_minus[low:high], right_imag),
                _dot_pair(left_real, right_imag, a_imag[low:high], right_real),
            )
        )
    return out


@_equation("EQ-NUM-CONV-002")
@_equation("EQ-NUM-CONV-004")
def _direct_circular(a: _Samples, b: _Samples, real: bool) -> _Samples:
    """Return the circular convolution of two sequences of one length, directly.

    Args:
        a: First sequence, validated.
        b: Second sequence of the same length and kind.
        real: Whether both are ``float``.

    Returns:
        ``c_k = sum_j a_j b_((k-j) mod N)``, each component one ``math.fsum``.

    Raises:
        OverflowError: If an output is not representable.

    Equation:
        [EQ-NUM-CONV-002].

    References:
        [EQ-NUM-CONV-002], [EQ-NUM-CONV-004].

    """
    n = len(a)
    if real:
        doubled = b[::-1] * 2
        return [_dot(a, doubled[n - 1 - k : 2 * n - 1 - k]) for k in range(n)]
    a_real = [value.real for value in a]
    a_imag = [value.imag for value in a]
    a_minus = [-value for value in a_imag]
    b_real = [value.real for value in reversed(b)] * 2
    b_imag = [value.imag for value in reversed(b)] * 2
    out: _Samples = []
    for k in range(n):
        right_real = b_real[n - 1 - k : 2 * n - 1 - k]
        right_imag = b_imag[n - 1 - k : 2 * n - 1 - k]
        out.append(
            complex(
                _dot_pair(a_real, right_real, a_minus, right_imag),
                _dot_pair(a_real, right_imag, a_imag, right_real),
            )
        )
    return out


# -------------------------------------------------------- transform routes


@_equation("EQ-NUM-CONV-002")
@_source("REF-POCKETFFT", where=None, relation="background")
def _even_smooth_lengths(minimum: int, maximum: int) -> list[int]:
    """Return the even integers ``2^a 3^b 5^c`` between two bounds.

    Args:
        minimum: Lower bound, at least 1.
        maximum: Upper bound, at least ``minimum``.

    Returns:
        The lengths in ``[minimum, maximum]`` with ``a >= 1``, ascending.

    References:
        [EQ-NUM-CONV-002], [REF-POCKETFFT].

    """
    found = []
    five = 1
    while 2 * five <= maximum:
        three = five
        while 2 * three <= maximum:
            candidate = 2 * three
            while candidate < minimum:
                candidate *= 2
            while candidate <= maximum:
                found.append(candidate)
                candidate *= 2
            three *= 3
        five *= 5
    return sorted(found)


@_equation("EQ-NUM-CONV-005")
@_equation("EQ-NUM-FFT-009")
def _transform_work(size: int, real: bool) -> float:
    """Return the modelled work of one transform of a padded length.

    Args:
        size: Transform length.
        real: Whether the real-input transform is meant.

    Returns:
        Work in the units of [EQ-NUM-FFT-009]: for an even real length the
        complex transform of half the length and two passes over the data,
        otherwise the cheaper of the mixed-radix and the chirp kernel.

    Equation:
        [EQ-NUM-CONV-005].

    References:
        [EQ-NUM-CONV-005], [EQ-NUM-FFT-009].

    """
    extra = 0.0
    if real and size % 2 == 0:
        extra = _POINTWISE_UNIT * size
        size //= 2
    mixed = _mixed_work(size, _stage_radices(size))
    chirp = _bluestein_work(size, _convolution_length(size))[0]
    return extra + min(mixed, chirp)


@_equation("EQ-NUM-CONV-002")
@_equation("EQ-NUM-CONV-005")
def _padded_length(minimum: int, real: bool) -> int:
    """Return the transform length used for a circular convolution.

    Args:
        minimum: Smallest length that keeps the wanted outputs free of
            wrap-around [EQ-NUM-CONV-002].
        real: Whether the real-input transform is used.

    Returns:
        The even length ``2^a 3^b 5^c`` with the least modelled work among
        those from ``minimum`` to the next power of two; the smallest of
        them when several tie.

    Equation:
        [EQ-NUM-CONV-002].

    References:
        [EQ-NUM-CONV-002], [EQ-NUM-CONV-005].

    """
    power = max(2, 1 << (minimum - 1).bit_length())
    return min(
        _even_smooth_lengths(minimum, power),
        key=lambda size: (_transform_work(size, real), size),
    )


@_equation("EQ-NUM-FFT-001")
@_equation("EQ-NUM-FFT-006")
def _engine(
    size: int, real: bool, backend: str
) -> tuple[Callable[[_Samples], _Samples], Callable[[_Samples], _Samples]]:
    """Return the forward transform and the unscaled inverse of a length.

    Args:
        size: Transform length.
        real: Whether real-input transforms are wanted.
        backend: ``"python"`` or ``"numpy"``.

    Returns:
        ``(forward, inverse_sum)``; ``inverse_sum`` returns ``size`` times
        the inverse transform. For real transforms the spectrum is the half
        spectrum.

    Raises:
        ImportError: If the NumPy backend is requested and NumPy is absent.

    Equation:
        [EQ-NUM-FFT-001].

    References:
        [EQ-NUM-FFT-001], [EQ-NUM-FFT-006].

    """
    if real:
        real_kernel = cached_real_plan(size, "auto", backend)._kernel
        return real_kernel.forward, real_kernel.inverse_sum
    kernel = cached_plan(size, "auto", backend)._kernel

    def inverse_sum(spectrum: _Samples) -> _Samples:
        """Return the conjugate of the forward sum of the conjugate.

        Args:
            spectrum: Complex coefficients.

        Returns:
            ``sum_k X_k exp(+2 pi i k n / N)``.

        References:
            [EQ-NUM-FFT-001].

        """
        summed = kernel.run([value.conjugate() for value in spectrum])
        return [value.conjugate() for value in summed]

    return kernel.run, inverse_sum


@_equation("EQ-NUM-CONV-002")
def _zeros(count: int, real: bool) -> _Samples:
    """Return ``count`` zeros of the working kind.

    Args:
        count: Number of zeros, not negative.
        real: Whether ``float`` zeros are wanted.

    Returns:
        The list.

    References:
        [EQ-NUM-CONV-002]. No equation is evaluated.

    """
    return [0.0] * count if real else [0j] * count


@_equation("EQ-NUM-CONV-002")
def _circular(
    a: _Samples, b: _Samples, real: bool, size: int, backend: str
) -> _Samples:
    """Return the circular convolution of two zero-padded sequences.

    Args:
        a: First sequence, at most ``size`` long, in a safe range.
        b: Second sequence of the same kind, at most ``size`` long.
        real: Whether both are ``float``.
        size: Transform length.
        backend: ``"python"`` or ``"numpy"``.

    Returns:
        ``c_k = sum_j a_j b_((k-j) mod size)`` for ``k = 0 .. size - 1``.

    Equation:
        [EQ-NUM-CONV-002].

    References:
        [EQ-NUM-CONV-002].

    """
    forward, inverse_sum = _engine(size, real, backend)
    left = forward(a + _zeros(size - len(a), real))
    right = left if b is a else forward(b + _zeros(size - len(b), real))
    summed = inverse_sum(list(map(mul, left, right)))
    return [value / size for value in summed]


@_equation("EQ-NUM-CONV-002")
def _wrap_free_length(m: int, n: int, start: int, stop: int) -> int:
    """Return the smallest circular length that leaves a range of outputs intact.

    A circular convolution of length ``L`` returns ``c_k + c_(k+L)``. Output
    ``k`` is therefore free of a wrapped term when ``k + L > M + N - 2``.

    Args:
        m: Length of the first sequence.
        n: Length of the second sequence.
        start: First wanted output index.
        stop: One past the last wanted output index.

    Returns:
        ``max(M, N, stop, M + N - 1 - start)``.

    Equation:
        [EQ-NUM-CONV-002].

    References:
        [EQ-NUM-CONV-002].

    """
    return max(m, n, stop, m + n - 1 - start)


@_equation("EQ-NUM-CONV-003")
@_source("REF-STOCKHAM-1966", where=None, relation="background")
def _overlap_add(
    a: _Samples, b: _Samples, real: bool, size: int, backend: str
) -> _Samples:
    """Return the full convolution by adding the convolutions of blocks.

    Args:
        a: The longer sequence, in a safe range.
        b: The shorter sequence of the same kind, at most ``size`` long.
        real: Whether both are ``float``.
        size: Transform length, at least ``len(b)``.
        backend: ``"python"`` or ``"numpy"``.

    Returns:
        ``c_k`` for ``k = 0 .. M + N - 2``.

    Equation:
        [EQ-NUM-CONV-003].

    References:
        [EQ-NUM-CONV-003], [REF-STOCKHAM-1966].

    """
    m, n = len(a), len(b)
    step = size - n + 1
    forward, inverse_sum = _engine(size, real, backend)
    kernel = forward(b + _zeros(size - n, real))
    out = _zeros(m + n - 1, real)
    for begin in range(0, m, step):
        block = a[begin : begin + step]
        length = len(block) + n - 1
        spectrum = forward(block + _zeros(size - len(block), real))
        summed = inverse_sum(list(map(mul, spectrum, kernel)))
        out[begin : begin + length] = map(
            add,
            out[begin : begin + length],
            [value / size for value in summed[:length]],
        )
    return out


@_equation("EQ-NUM-CONV-003")
@_source("REF-STOCKHAM-1966", where=None, relation="background")
def _overlap_save(
    a: _Samples, b: _Samples, real: bool, size: int, backend: str
) -> _Samples:
    """Return the full convolution by keeping the unwrapped part of blocks.

    Args:
        a: The longer sequence, in a safe range.
        b: The shorter sequence of the same kind, at most ``size`` long.
        real: Whether both are ``float``.
        size: Transform length, at least ``len(b)``.
        backend: ``"python"`` or ``"numpy"``.

    Returns:
        ``c_k`` for ``k = 0 .. M + N - 2``.

    Equation:
        [EQ-NUM-CONV-003].

    References:
        [EQ-NUM-CONV-003], [REF-STOCKHAM-1966].

    """
    m, n = len(a), len(b)
    step = size - n + 1
    total = m + n - 1
    forward, inverse_sum = _engine(size, real, backend)
    kernel = forward(b + _zeros(size - n, real))
    padded = _zeros(n - 1, real) + a
    out: _Samples = []
    for begin in range(0, total, step):
        block = padded[begin : begin + size]
        spectrum = forward(block + _zeros(size - len(block), real))
        summed = inverse_sum(list(map(mul, spectrum, kernel)))
        out.extend(value / size for value in summed[n - 1 :])
    return out[:total]


# -------------------------------------------------------------- planning


@_equation("EQ-NUM-CONV-005")
def _products_before(k: int, m: int, n: int) -> int:
    """Return the number of products in outputs ``0 .. k - 1`` of a convolution.

    Args:
        k: Number of leading outputs, from 0 to ``M + N - 1``.
        m: Length of the first sequence.
        n: Length of the second sequence.

    Returns:
        ``sum_(i < k) (min(i, M - 1) - max(0, i - N + 1) + 1)``.

    Equation:
        [EQ-NUM-CONV-005].

    References:
        [EQ-NUM-CONV-005].

    """
    short, long = min(m, n), max(m, n)
    rising = min(k, short - 1)
    count = rising * (rising + 1) // 2
    flat = min(k, long) - (short - 1)
    if flat > 0:
        count += flat * short
    falling = k - long
    if falling > 0:
        count += falling * (short - 1) - falling * (falling - 1) // 2
    return count


@_equation("EQ-NUM-CONV-005")
def _direct_work(m: int, n: int, start: int, stop: int, real: bool) -> float:
    """Return the modelled work of the direct sum over a range of outputs.

    Args:
        m: Length of the first sequence.
        n: Length of the second sequence.
        start: First output index.
        stop: One past the last output index.
        real: Whether the input is real.

    Returns:
        A unit per product and a unit per output; more for complex input.

    Equation:
        [EQ-NUM-CONV-005].

    References:
        [EQ-NUM-CONV-005].

    """
    products = _products_before(stop, m, n) - _products_before(start, m, n)
    work = _DIRECT_PRODUCT_UNIT * products + _DIRECT_OUTPUT_UNIT * (stop - start)
    return work if real else _COMPLEX_DIRECT_FACTOR * work


@_equation("EQ-NUM-CONV-005")
def _single_work(size: int, real: bool, transforms: int = 3) -> float:
    """Return the modelled work of one circular convolution.

    Args:
        size: Transform length.
        real: Whether the input is real.
        transforms: Number of transforms (two when both inputs are the same).

    Returns:
        The transforms, a fixed cost per transform call, and the passes that
        pad, multiply and scale.

    Equation:
        [EQ-NUM-CONV-005].

    References:
        [EQ-NUM-CONV-005].

    """
    each = _transform_work(size, real) + _TRANSFORM_CALL_UNIT
    return transforms * each + _CIRCULAR_SAMPLE_UNIT * size


@_equation("EQ-NUM-CONV-005")
def _block_work(long: int, short: int, size: int, real: bool) -> float:
    """Return the modelled work of a block convolution with one block length.

    Args:
        long: Length of the longer sequence.
        short: Length of the shorter sequence.
        size: Transform length, at least ``short``.
        real: Whether the input is real.

    Returns:
        One transform of the short sequence and, per block, two transforms
        and the passes that cut, multiply and add.

    Equation:
        [EQ-NUM-CONV-005].

    References:
        [EQ-NUM-CONV-005].

    """
    step = size - short + 1
    blocks = -(-long // step)
    transform = _transform_work(size, real) + _TRANSFORM_CALL_UNIT
    each = 2.0 * transform + _BLOCK_SAMPLE_UNIT * size
    return transform + blocks * each


@_equation("EQ-NUM-CONV-005")
def _block_length(long: int, short: int, real: bool) -> int:
    """Return the transform length of a block convolution with the least work.

    Args:
        long: Length of the longer sequence.
        short: Length of the shorter sequence.
        real: Whether the input is real.

    Returns:
        The best of the lengths ``2^k``, ``3 2^k`` and ``5 2^k`` between
        ``2 short`` and the length that takes the whole input in one block.

    Equation:
        [EQ-NUM-CONV-005].

    References:
        [EQ-NUM-CONV-005].

    """
    ceiling = _padded_length(long + short - 1, real)
    best = ceiling
    best_work = _block_work(long, short, ceiling, real)
    power = 2
    while power < ceiling:
        for size in (power, 3 * power, 5 * power):
            if 2 * short <= size < ceiling:
                work = _block_work(long, short, size, real)
                if work < best_work:
                    best, best_work = size, work
        power *= 2
    return best


@dataclass(frozen=True)
class ConvolutionPlan:
    """How a linear convolution of two given lengths is computed.

    Attributes:
        first_length: Length ``M`` of the first sequence.
        second_length: Length ``N`` of the second sequence.
        mode: ``"full"``, ``"same"`` or ``"valid"``.
        real: Whether the plan is for real input.
        method: The algorithm that runs: ``"direct"``, ``"fft"``,
            ``"overlap_add"`` or ``"overlap_save"``; never ``"auto"``.
        start: Index, in the full convolution, of the first output returned.
        stop: One past the index of the last output returned.
        transform_length: Length of the transforms; ``None`` for the direct
            sum.
        block: New samples of the longer sequence taken per block; ``None``
            unless the method works in blocks.
        work: Modelled work in the units of [EQ-NUM-CONV-005]. It is not a
            time.

    References:
        [EQ-NUM-CONV-001], [EQ-NUM-CONV-005].

    """

    first_length: int
    second_length: int
    mode: str
    real: bool
    method: str
    start: int
    stop: int
    transform_length: int | None
    block: int | None
    work: float

    @property
    @_equation("EQ-NUM-CONV-001")
    def output_length(self) -> int:
        """Return the number of outputs.

        Returns:
            ``stop - start``.

        References:
            [EQ-NUM-CONV-001]. No equation is evaluated.

        """
        return self.stop - self.start


@_equation("EQ-NUM-CONV-001")
def _mode_range(m: int, n: int, mode: str) -> tuple[int, int]:
    """Return the range of the full convolution that a mode keeps.

    Args:
        m: Length of the first sequence.
        n: Length of the second sequence.
        mode: ``"full"``, ``"same"`` or ``"valid"``.

    Returns:
        ``(start, stop)``: everything for ``"full"``; ``M`` outputs starting
        at ``(N - 1) // 2`` for ``"same"``; the ``|M - N| + 1`` outputs in
        which the shorter sequence lies wholly inside the longer one for
        ``"valid"``.

    Equation:
        [EQ-NUM-CONV-001].

    References:
        [EQ-NUM-CONV-001].

    """
    if mode == "full":
        return 0, m + n - 1
    if mode == "same":
        start = (n - 1) // 2
        return start, start + m
    return min(m, n) - 1, max(m, n)


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _check_size(value: object, name: str) -> int:
    """Validate a positive integer length.

    Args:
        value: Candidate length.
        name: Argument name for the message.

    Returns:
        The length as an ``int``.

    Raises:
        TypeError: If it is not an integer.
        ValueError: If it is smaller than 1.

    References:
        [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < 1:
        raise ValueError(f"{name} must be at least 1")
    return value


@_equation("EQ-NUM-CONV-005")
def _plan_range(
    m: int,
    n: int,
    start: int,
    stop: int,
    real: bool,
    method: str,
    block: int | None,
    mode: str,
) -> ConvolutionPlan:
    """Choose the algorithm for a range of outputs of a convolution.

    Args:
        m: Length of the first sequence.
        n: Length of the second sequence.
        start: First output index wanted.
        stop: One past the last output index wanted.
        real: Whether the input is real.
        method: One of :data:`CONVOLUTION_METHODS`.
        block: Block length for the block methods, or ``None``.
        mode: Mode recorded in the plan.

    Returns:
        The plan.

    Raises:
        ValueError: If ``block`` is given with a method that has no blocks.

    Equation:
        [EQ-NUM-CONV-005].

    References:
        [EQ-NUM-CONV-005].

    """
    short, long = min(m, n), max(m, n)
    blocked = method in ("overlap_add", "overlap_save")
    if block is not None and not blocked:
        raise ValueError("block is used only by 'overlap_add' and 'overlap_save'")
    direct = _direct_work(m, n, start, stop, real)
    single_size = _padded_length(_wrap_free_length(m, n, start, stop), real)
    single = _single_work(single_size, real)
    if block is None:
        block_size = _block_length(long, short, real)
    else:
        block_size = _padded_length(block + short - 1, real)
    blocks = _block_work(long, short, block_size, real)
    if method == "auto":
        method = "direct"
        if single < direct and single <= blocks:
            method = "fft"
        elif blocks < direct and blocks < single:
            method = "overlap_add"
    if method == "direct":
        return ConvolutionPlan(
            m, n, mode, real, "direct", start, stop, None, None, direct
        )
    if method == "fft":
        return ConvolutionPlan(
            m, n, mode, real, "fft", start, stop, single_size, None, single
        )
    return ConvolutionPlan(
        m,
        n,
        mode,
        real,
        method,
        start,
        stop,
        block_size,
        block_size - short + 1,
        blocks,
    )


@_equation("EQ-NUM-CONV-001")
@_equation("EQ-NUM-CONV-005")
@_scientific_method(
    "uncertis.plan_convolution", operation="numerics.transforms.convolution_planning"
)
def plan_convolution(
    first_length: int,
    second_length: int,
    *,
    mode: str = "full",
    method: str = "auto",
    real: bool = True,
    block: int | None = None,
) -> ConvolutionPlan:
    """Return how :func:`convolve` computes a convolution of two lengths.

    Nothing is computed. The plan names the algorithm that ``method`` resolves
    to, the transform length it pads to and the range of the full convolution
    that ``mode`` keeps.

    Args:
        first_length: Length ``M`` of the first sequence, at least 1.
        second_length: Length ``N`` of the second sequence, at least 1.
        mode: ``"full"``, ``"same"`` or ``"valid"``.
        method: ``"auto"``, ``"direct"``, ``"fft"``, ``"overlap_add"`` or
            ``"overlap_save"``.
        real: Whether both sequences are real.
        block: For the two block methods, the number of new samples of the
            longer sequence per block; chosen by the work model when
            ``None``.

    Returns:
        The :class:`ConvolutionPlan`.

    Raises:
        TypeError: If a length or ``block`` is not an integer or ``real`` is
            not a bool.
        ValueError: If a length or ``block`` is smaller than 1, an option is
            unknown, or ``block`` is given with a method that has no blocks.

    Equation:
        [EQ-NUM-CONV-005].

    References:
        [EQ-NUM-CONV-001], [EQ-NUM-CONV-005].

    """
    m = _check_size(first_length, "first_length")
    n = _check_size(second_length, "second_length")
    _check_choice(mode, CONVOLUTION_MODES, "mode")
    _check_choice(method, CONVOLUTION_METHODS, "method")
    if not isinstance(real, bool):
        raise TypeError("real must be a bool")
    if block is not None:
        _check_size(block, "block")
    start, stop = _mode_range(m, n, mode)
    return _plan_range(m, n, start, stop, real, method, block, mode)


# ------------------------------------------------------------- execution


@_equation("EQ-NUM-CONV-001")
@_equation("EQ-NUM-CONV-004")
def _run_plan(
    a: _Samples, b: _Samples, plan: ConvolutionPlan, backend: str
) -> _Samples:
    """Run a plan on validated sequences of one kind.

    Args:
        a: First sequence.
        b: Second sequence, of the kind the plan was made for.
        plan: The plan for these lengths.
        backend: ``"python"`` or ``"numpy"``.

    Returns:
        Outputs ``plan.start .. plan.stop - 1`` of the full convolution.

    Raises:
        OverflowError: If an output is not representable in binary64.
        ImportError: If the NumPy backend is requested and NumPy is absent.

    Equation:
        [EQ-NUM-CONV-001].

    References:
        [EQ-NUM-CONV-001] to [EQ-NUM-CONV-004].

    """
    real = plan.real
    start, stop = plan.start, plan.stop
    if plan.method == "direct":
        return _direct_range(a, b, real, start, stop)
    exponent_a = _peak_exponent(a, real)
    exponent_b = _peak_exponent(b, real)
    if exponent_a is None or exponent_b is None:
        return _zeros(stop - start, real)
    a, shift_a = _rescaled(a, real, exponent_a)
    b, shift_b = _rescaled(b, real, exponent_b)
    size = plan.transform_length
    assert size is not None  # a transform method always has a length
    if plan.method == "fft":
        values = _circular(a, b, real, size, backend)[start:stop]
    else:
        long, short = (a, b) if len(a) >= len(b) else (b, a)
        runner = _overlap_add if plan.method == "overlap_add" else _overlap_save
        values = runner(long, short, real, size, backend)[start:stop]
    return _restore_all(values, real, shift_a + shift_b)


@_equation("EQ-NUM-CONV-001")
@_equation("EQ-NUM-CONV-005")
@_source("REF-STOCKHAM-1966", where=None, relation="background")
@_scientific_method(
    "uncertis.convolve", operation="numerics.transforms.linear_convolution"
)
def convolve(
    a: Sequence[complex],
    b: Sequence[complex],
    *,
    mode: str = "full",
    method: str = "auto",
    block: int | None = None,
    backend: str = "python",
) -> tuple[Any, ...]:
    """Return the linear convolution ``c_k = sum_j a_j b_(k-j)``.

    Args:
        a: First sequence, finite, non-empty; real or complex.
        b: Second sequence, finite, non-empty; real or complex.
        mode: ``"full"`` returns ``c_0 .. c_(M+N-2)``. ``"same"`` returns
            ``M = len(a)`` outputs starting at ``c_((N-1)//2)``, so the
            output is aligned with ``a`` when ``b`` is a kernel centred at
            index ``(N - 1) // 2``. ``"valid"`` returns the
            ``|M - N| + 1`` outputs in which the shorter sequence overlaps
            the longer one completely.
        method: ``"auto"``, ``"direct"``, ``"fft"``, ``"overlap_add"`` or
            ``"overlap_save"``; see the module documentation for what each
            one guarantees. :func:`plan_convolution` reports what ``"auto"``
            resolves to.
        block: For the two block methods, the number of new samples of the
            longer sequence per block.
        backend: ``"python"`` or ``"numpy"``, for the transforms.

    Returns:
        A tuple of ``float`` when both sequences are real, of ``complex``
        otherwise.

    Raises:
        TypeError: If an argument is not a sequence of numbers, or ``block``
            is not an integer.
        ValueError: If a sequence is empty or not finite, an option is
            unknown, or ``block`` is given with a method that has no blocks.
        OverflowError: If an output is not representable in binary64.
        ImportError: If the NumPy backend is requested and NumPy is absent.

    Equation:
        [EQ-NUM-CONV-001].

    References:
        [EQ-NUM-CONV-001] to [EQ-NUM-CONV-005], [REF-STOCKHAM-1966].

    """
    _check_choice(mode, CONVOLUTION_MODES, "mode")
    _check_choice(method, CONVOLUTION_METHODS, "method")
    _check_choice(backend, BACKENDS, "backend")
    if block is not None:
        _check_size(block, "block")
    first, first_real = _samples(a, "a")
    second, second_real = _samples(b, "b")
    real = first_real and second_real
    if not real:
        first = _as_complex(first, first_real)
        second = _as_complex(second, second_real)
    m, n = len(first), len(second)
    start, stop = _mode_range(m, n, mode)
    plan = _plan_range(m, n, start, stop, real, method, block, mode)
    return tuple(_run_plan(first, second, plan, backend))


@_equation("EQ-NUM-CONV-002")
@_equation("EQ-NUM-CONV-005")
@_scientific_method(
    "uncertis.circular_method",
    operation="numerics.convolution.circular_algorithm_choice",
)
def circular_method(length: int, *, real: bool = True, method: str = "auto") -> str:
    """Return the algorithm :func:`circular_convolve` uses for a length.

    Args:
        length: Common length ``N`` of the two sequences, at least 1.
        real: Whether both sequences are real.
        method: ``"auto"``, ``"direct"`` or ``"fft"``.

    Returns:
        ``"direct"`` or ``"fft"``; for ``"auto"`` the cheaper one by the work
        model.

    Raises:
        TypeError: If ``length`` is not an integer or ``real`` is not a bool.
        ValueError: If ``length < 1`` or ``method`` is unknown.

    Equation:
        [EQ-NUM-CONV-005].

    References:
        [EQ-NUM-CONV-002], [EQ-NUM-CONV-005].

    """
    n = _check_size(length, "length")
    _check_choice(method, CIRCULAR_METHODS, "method")
    if not isinstance(real, bool):
        raise TypeError("real must be a bool")
    if method != "auto":
        return method
    direct = _DIRECT_PRODUCT_UNIT * n * n + _DIRECT_OUTPUT_UNIT * n
    if not real:
        direct *= _COMPLEX_DIRECT_FACTOR
    return "fft" if _single_work(n, real) < direct else "direct"


@_equation("EQ-NUM-CONV-002")
@_equation("EQ-NUM-CONV-004")
@_scientific_method(
    "uncertis.circular_convolve", operation="numerics.transforms.circular_convolution"
)
def circular_convolve(
    a: Sequence[complex],
    b: Sequence[complex],
    *,
    method: str = "auto",
    backend: str = "python",
) -> tuple[Any, ...]:
    """Return the circular convolution ``c_k = sum_j a_j b_((k-j) mod N)``.

    The two sequences have the same length ``N``, which is the period: no
    padding is applied, and the transform route uses transforms of exactly
    that length, whatever its factors.

    Args:
        a: First sequence, finite, non-empty; real or complex.
        b: Second sequence of the same length.
        method: ``"auto"``, ``"direct"`` or ``"fft"``;
            :func:`circular_method` reports what ``"auto"`` resolves to.
        backend: ``"python"`` or ``"numpy"``, for the transforms.

    Returns:
        A tuple of ``N`` ``float`` when both sequences are real, of
        ``complex`` otherwise.

    Raises:
        TypeError: If an argument is not a sequence of numbers.
        ValueError: If a sequence is empty or not finite, the lengths
            differ, or an option is unknown.
        OverflowError: If an output is not representable in binary64.
        ImportError: If the NumPy backend is requested and NumPy is absent.

    Equation:
        [EQ-NUM-CONV-002].

    References:
        [EQ-NUM-CONV-002], [EQ-NUM-CONV-004].

    """
    _check_choice(method, CIRCULAR_METHODS, "method")
    _check_choice(backend, BACKENDS, "backend")
    first, first_real = _samples(a, "a")
    second, second_real = _samples(b, "b")
    if len(first) != len(second):
        raise ValueError(
            f"a and b must have the same length; got {len(first)} and {len(second)}"
        )
    real = first_real and second_real
    if not real:
        first = _as_complex(first, first_real)
        second = _as_complex(second, second_real)
    n = len(first)
    if circular_method(n, real=real, method=method) == "direct":
        return tuple(_direct_circular(first, second, real))
    exponent_a = _peak_exponent(first, real)
    exponent_b = _peak_exponent(second, real)
    if exponent_a is None or exponent_b is None:
        return tuple(_zeros(n, real))
    first, shift_a = _rescaled(first, real, exponent_a)
    second, shift_b = _rescaled(second, real, exponent_b)
    values = _circular(first, second, real, n, backend)
    return tuple(_restore_all(values, real, shift_a + shift_b))
