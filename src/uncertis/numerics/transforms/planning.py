"""Transform plans: which algorithm runs for a length, and running it safely.

A plan is built once for a length and can be applied to any number of
signals of that length; it holds the tables of its algorithm (digit-reversal
order, roots of unity, chirp) so that a repeated transform recomputes none of
them. :func:`plan_fft` plans a complex transform and :func:`plan_rfft` a
real-input one.

Selection (``method="auto"``, [EQ-NUM-FFT-009]):

- a length whose prime factors are all small is transformed by the
  mixed-radix kernel, with radix-4 stages for pairs of factors 2;
- a length with a large prime factor is transformed by Bluestein's
  convolution when the work model says it is cheaper than the mixed-radix
  kernel, which needs ``O(p^2)`` operations per column for a prime ``p``;
- nothing is zero-padded to a nicer length: the result is always the
  transform of exactly the samples given.

The work model counts interpreter-level operations in arbitrary units. It is
an arithmetic model used to choose between two algorithms; it is not a
measurement of run time and is not reported as one.

Scale safety [EQ-NUM-FFT-007]: when the largest component of the input is so
large that an intermediate sum could overflow, or so small that products
would lose bits to underflow, the input is multiplied by an exact power of
two that brings the largest component into ``[1/2, 1)``, transformed, and
multiplied back. A coefficient that is not representable in binary64 raises
``OverflowError``; ``inf`` and ``nan`` are never returned.

The NumPy backend (``backend="numpy"``) delegates the sums to ``numpy.fft``
and keeps validation, scaling and the scale factor here, so the two backends
differ only by rounding. NumPy is imported when such a plan is built.

References:
    [EQ-NUM-FFT-001], [EQ-NUM-FFT-007], [EQ-NUM-FFT-009],
    [REF-FRIGO-JOHNSON-2005], [REF-POCKETFFT], [REF-NUMPY-FFT].

"""

from __future__ import annotations

import math
import threading
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, field

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core.validation import require_finite_complex, require_finite_real
from uncertis.numerics.transforms._kernels import (
    BluesteinKernel,
    ComplexKernel,
    DirectKernel,
    MixedRadixKernel,
    RealEvenKernel,
    RealFullKernel,
    RealKernel,
)
from uncertis.numerics.transforms._numpy_backend import (
    NumpyComplexKernel,
    NumpyRealKernel,
)

METHODS = ("auto", "direct", "radix2", "mixed_radix", "bluestein")
"""Algorithm selectors accepted by the planners."""

NORMS = ("backward", "ortho", "forward")
"""Scale conventions: where the factor ``1/N`` (or ``1/sqrt(N)``) is applied."""

BACKENDS = ("python", "numpy")
"""Backends: the dependency-free kernels, or ``numpy.fft``."""

ACCURACIES = ("standard", "reference")
"""Accuracy requests: a fast kernel, or the compensated direct sum."""

# Units of the work model [EQ-NUM-FFT-009], relative to one radix-2
# butterfly. They are ratios of interpreter-level costs and decide only which
# of two kernels a plan uses; they are not run times.
_RADIX_TWO_UNIT = 1.0
_RADIX_FOUR_UNIT = 2.9
_ODD_COLUMN_UNIT = 2.0
_ODD_TERM_UNIT = 0.285
_POINTWISE_UNIT = 0.19
_ORDER_UNIT = 0.12
_DIRECT_TERM_UNIT = 1.2

_MAX_CACHED_PLANS = 16
_MAX_CACHED_ENTRIES = 1 << 20


# ---------------------------------------------------------- factorization


@_equation("EQ-NUM-FFT-003")
@_scientific_method(
    "uncertis.prime_factors", operation="numerics.transform.prime_factorization"
)
def prime_factors(n: int) -> tuple[int, ...]:
    """Return the prime factors of ``n`` in ascending order with multiplicity.

    Args:
        n: Positive integer.

    Returns:
        The factors; empty for ``n = 1``.

    References:
        [EQ-NUM-FFT-003]. Trial division; no equation of its own.

    """
    factors: list[int] = []
    rest = n
    divisor = 2
    while divisor * divisor <= rest:
        while rest % divisor == 0:
            factors.append(divisor)
            rest //= divisor
        divisor += 1 if divisor == 2 else 2
    if rest > 1:
        factors.append(rest)
    return tuple(factors)


@_equation("EQ-NUM-FFT-003")
@_source("REF-SINGLETON-1969", where=None, relation="background")
def _stage_radices(n: int) -> tuple[int, ...]:
    """Return the stage radices of the mixed-radix kernel for length ``n``.

    Pairs of factors 2 become radix-4 stages, a remaining factor 2 a radix-2
    stage, and the odd prime factors follow in ascending order.

    Args:
        n: Positive integer.

    Returns:
        Radices whose product is ``n``.

    References:
        [EQ-NUM-FFT-003], [REF-SINGLETON-1969].

    """
    factors = prime_factors(n)
    twos = sum(1 for p in factors if p == 2)
    radices = [4] * (twos // 2) + [2] * (twos % 2)
    radices.extend(p for p in factors if p != 2)
    return tuple(radices)


@_equation("EQ-NUM-FFT-009")
def _mixed_work(n: int, radices: Sequence[int]) -> float:
    """Return the modelled work of one mixed-radix transform.

    Args:
        n: Transform length.
        radices: Stage radices.

    Returns:
        Work in model units: the reordering pass, and per stage the number
        of butterflies times a unit that grows with the radix; an odd prime
        ``p`` costs a column term and ``(p - 1)^2 / 2`` products per
        butterfly.

    Equation:
        [EQ-NUM-FFT-009].

    References:
        [EQ-NUM-FFT-009].

    """
    work = _ORDER_UNIT * n
    for p in radices:
        butterflies = n // p
        if p == 2:
            work += butterflies * _RADIX_TWO_UNIT
        elif p == 4:
            work += butterflies * _RADIX_FOUR_UNIT
        else:
            work += butterflies * (
                _ODD_COLUMN_UNIT * p + _ODD_TERM_UNIT * (p - 1) ** 2 / 2
            )
    return work


@_equation("EQ-NUM-FFT-005")
@_source("REF-POCKETFFT", where=None, relation="background")
def _smooth_length(minimum: int) -> int:
    """Return the smallest ``2^a 3^b 5^c`` that is at least ``minimum``.

    Args:
        minimum: Positive integer.

    Returns:
        The smallest 5-smooth integer ``>= minimum``.

    References:
        [EQ-NUM-FFT-005], [REF-POCKETFFT].

    """
    best = 1 << (minimum - 1).bit_length()
    five = 1
    while five < best:
        three = five
        while three < best:
            candidate = three
            while candidate < minimum:
                candidate *= 2
            best = min(best, candidate)
            three *= 3
        five *= 5
    return best


@_equation("EQ-NUM-FFT-005")
@_equation("EQ-NUM-FFT-009")
def _convolution_length(n: int) -> int:
    """Return the convolution length Bluestein's kernel uses for length ``n``.

    Args:
        n: Transform length.

    Returns:
        The cheaper, by the work model, of the smallest power of two and the
        smallest 5-smooth integer that are at least ``2 n - 1``.

    Equation:
        [EQ-NUM-FFT-009].

    References:
        [EQ-NUM-FFT-005], [EQ-NUM-FFT-009].

    """
    minimum = max(2 * n - 1, 1)
    power = 1 << (minimum - 1).bit_length()
    smooth = _smooth_length(minimum)
    if _mixed_work(smooth, _stage_radices(smooth)) < _mixed_work(
        power, _stage_radices(power)
    ):
        return smooth
    return power


@_equation("EQ-NUM-FFT-009")
def _bluestein_work(n: int, size: int) -> tuple[float, float]:
    """Return the modelled work of Bluestein's kernel.

    Args:
        n: Transform length.
        size: Convolution length.

    Returns:
        ``(per_transform, once)``: two inner transforms and the pointwise
        products for every transform, and one inner transform when the plan
        is built.

    Equation:
        [EQ-NUM-FFT-009].

    References:
        [EQ-NUM-FFT-009].

    """
    inner = _mixed_work(size, _stage_radices(size))
    return 2.0 * inner + _POINTWISE_UNIT * (2 * n + size), inner


@_equation("EQ-NUM-FFT-003")
def _is_power_of_two(n: int) -> bool:
    """Return whether ``n`` is a power of two.

    Args:
        n: Positive integer.

    Returns:
        ``True`` for 1, 2, 4, 8, ...

    References:
        [EQ-NUM-FFT-003]. No equation is evaluated.

    """
    return n & (n - 1) == 0


@_equation("EQ-NUM-FFT-009")
@_source("REF-FRIGO-JOHNSON-2005", where=None, relation="background")
def _build_kernel(
    n: int, method: str, repeats: int, accuracy: str
) -> tuple[str, ComplexKernel, float]:
    """Choose and build the complex kernel of a plan.

    Args:
        n: Transform length.
        method: One of :data:`METHODS`.
        repeats: Number of transforms the plan is expected to run.
        accuracy: One of :data:`ACCURACIES`.

    Returns:
        ``(method, kernel, work)`` with the resolved method name and the
        modelled work of one transform.

    Raises:
        ValueError: If ``"radix2"`` is requested for a length that is not a
            power of two, or ``accuracy="reference"`` with a fast method.

    Equation:
        [EQ-NUM-FFT-009].

    References:
        [EQ-NUM-FFT-009], [REF-FRIGO-JOHNSON-2005].

    """
    if accuracy == "reference":
        if method not in ("auto", "direct"):
            raise ValueError(
                "accuracy='reference' is the direct sum; use method 'auto' or 'direct'"
            )
        method = "direct"
    if method == "direct":
        return "direct", DirectKernel(n), _DIRECT_TERM_UNIT * n * n
    if method == "radix2":
        if not _is_power_of_two(n):
            raise ValueError("the radix-2 transform needs a power-of-two length")
        twos = (2,) * (n.bit_length() - 1)
        return "radix2", MixedRadixKernel(n, twos), _mixed_work(n, twos)
    radices = _stage_radices(n)
    mixed = _mixed_work(n, radices)
    if method == "mixed_radix":
        return "mixed_radix", MixedRadixKernel(n, radices), mixed
    size = _convolution_length(n)
    each, once = _bluestein_work(n, size)
    if method == "auto" and mixed <= each + once / repeats:
        return "mixed_radix", MixedRadixKernel(n, radices), mixed
    inner = MixedRadixKernel(size, _stage_radices(size))
    return "bluestein", BluesteinKernel(n, inner), each


# ------------------------------------------------------- argument checks


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _check_length(n: object) -> int:
    """Validate a transform length.

    Args:
        n: Candidate length.

    Returns:
        The length as an ``int``.

    Raises:
        TypeError: If ``n`` is not an integer.
        ValueError: If ``n < 1``.

    References:
        [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

    """
    if isinstance(n, bool) or not isinstance(n, int):
        raise TypeError("the transform length must be an integer")
    if n < 1:
        raise ValueError("the transform length must be at least 1")
    return n


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _check_choice(value: object, choices: tuple[str, ...], name: str) -> str:
    """Validate a string option.

    Args:
        value: Candidate value.
        choices: Accepted values.
        name: Argument name for the message.

    Returns:
        The value.

    Raises:
        ValueError: If the value is not one of the choices.

    References:
        [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

    """
    if not isinstance(value, str) or value not in choices:
        raise ValueError(f"{name} must be one of {choices}")
    return value


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _check_repeats(repeats: object) -> int:
    """Validate an expected number of transforms.

    Args:
        repeats: Candidate count.

    Returns:
        The count as an ``int``.

    Raises:
        TypeError: If it is not an integer.
        ValueError: If it is smaller than 1.

    References:
        [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

    """
    if isinstance(repeats, bool) or not isinstance(repeats, int):
        raise TypeError("repeats must be an integer")
    if repeats < 1:
        raise ValueError("repeats must be at least 1")
    return repeats


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _complex_samples(values: Sequence[complex], n: int, name: str) -> list[complex]:
    """Return ``n`` finite complex samples as a list.

    Args:
        values: Input samples.
        n: Required length.
        name: Argument name for the message.

    Returns:
        The samples as built-in ``complex``.

    Raises:
        TypeError: If an item is not a number.
        ValueError: If the length is not ``n`` or an item is not finite.

    References:
        [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

    """
    data = [
        value
        if type(value) is complex
        else complex(value)
        if type(value) is float
        else require_finite_complex(value, name=name)
        for value in values
    ]
    if len(data) != n:
        raise ValueError(f"{name} must have length {n}, got {len(data)}")
    if not all(map(math.isfinite, (value.real for value in data))) or not all(
        map(math.isfinite, (value.imag for value in data))
    ):
        raise ValueError(f"{name} must have finite real and imaginary parts")
    return data


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _real_samples(values: Sequence[float], n: int, name: str) -> list[float]:
    """Return ``n`` finite real samples as a list.

    Args:
        values: Input samples.
        n: Required length.
        name: Argument name for the message.

    Returns:
        The samples as ``float``.

    Raises:
        TypeError: If an item is not a real number.
        ValueError: If the length is not ``n`` or an item is not finite.

    References:
        [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

    """
    data = [require_finite_real(value, name=name) for value in values]
    if len(data) != n:
        raise ValueError(f"{name} must have length {n}, got {len(data)}")
    return data


# ---------------------------------------------------------------- scaling


@_equation("EQ-NUM-FFT-007")
@_source("REF-HIGHAM-2002", where=None, relation="background")
def _shift(peak: float, n: int) -> int:
    """Return the binary exponent to remove from the input, or zero.

    Args:
        peak: Largest absolute component of the input, finite.
        n: Transform length.

    Returns:
        ``e`` with ``peak 2^-e`` in ``[1/2, 1)`` when the input is so large
        that an intermediate of magnitude up to ``16 N^2 peak`` could
        overflow, or so small that a product could lose bits to underflow;
        ``0`` otherwise, and then the kernels are exact with respect to the
        scaling and no pass over the data is spent on it.

    Equation:
        [EQ-NUM-FFT-007].

    References:
        [EQ-NUM-FFT-007], [REF-HIGHAM-2002].

    """
    exponent = math.frexp(peak)[1]
    if peak > 0.0 and (exponent + 2 * n.bit_length() + 4 > 1024 or exponent < -900):
        return exponent
    return 0


@_equation("EQ-NUM-FFT-007")
@_source(
    "REF-PYTHON-MATH",
    where="Python 3.12 math: math.ldexp",
    review="locator_checked",
    relation="background",
    note="Documented behavior of directly called math primitives.",
)
def _unscale(value: float, shift: int) -> float:
    """Return ``value 2^shift``, refusing a result outside binary64.

    Args:
        value: A finite number.
        shift: Binary exponent to restore.

    Returns:
        The rescaled number; a result below the smallest subnormal is
        rounded as ``math.ldexp`` rounds it.

    Raises:
        OverflowError: If the result is not representable.

    Equation:
        [EQ-NUM-FFT-007].

    References:
        [EQ-NUM-FFT-007], [REF-PYTHON-MATH].

    """
    try:
        return math.ldexp(value, shift)
    except OverflowError:
        raise OverflowError(
            "a value of the transform exceeds the largest binary64 number"
        ) from None


@_equation("EQ-NUM-FFT-001")
@_source(
    "REF-NUMPY-FFT",
    where='Section "Normalization"',
    review="locator_checked",
    relation="background",
    note="Locator read in the archived open-access copy (numpy.org).",
)
def _divisor(norm: str, n: int, *, inverse: bool) -> float | None:
    """Return the scale divisor of a direction and convention.

    Args:
        norm: One of :data:`NORMS`.
        n: Transform length.
        inverse: Whether the direction is the inverse one.

    Returns:
        ``N`` when this direction carries the whole factor, ``sqrt(N)`` for
        ``"ortho"``, ``None`` when it carries none.

    Equation:
        [EQ-NUM-FFT-001].

    References:
        [EQ-NUM-FFT-001], [REF-NUMPY-FFT, Section "Normalization"].

    """
    if norm == "ortho":
        return math.sqrt(n)
    if (norm == "backward") == inverse:
        return float(n)
    return None


@_equation("EQ-NUM-FFT-001")
@_equation("EQ-NUM-FFT-007")
def _finish_complex(
    values: list[complex], divisor: float | None, shift: int
) -> tuple[complex, ...]:
    """Apply the scale divisor and restore the binary exponent.

    Args:
        values: Kernel output.
        divisor: Scale divisor or ``None``.
        shift: Binary exponent removed from the input.

    Returns:
        The coefficients.

    Raises:
        OverflowError: If a component is not representable.

    Equation:
        [EQ-NUM-FFT-007].

    References:
        [EQ-NUM-FFT-001], [EQ-NUM-FFT-007].

    """
    if divisor is not None:
        values = [value / divisor for value in values]
    if shift:
        return tuple(
            complex(_unscale(value.real, shift), _unscale(value.imag, shift))
            for value in values
        )
    return tuple(values)


@_equation("EQ-NUM-FFT-001")
@_equation("EQ-NUM-FFT-007")
def _finish_real(
    values: list[float], divisor: float | None, shift: int
) -> tuple[float, ...]:
    """Apply the scale divisor and restore the binary exponent of reals.

    Args:
        values: Kernel output.
        divisor: Scale divisor or ``None``.
        shift: Binary exponent removed from the input.

    Returns:
        The samples.

    Raises:
        OverflowError: If a sample is not representable.

    Equation:
        [EQ-NUM-FFT-007].

    References:
        [EQ-NUM-FFT-001], [EQ-NUM-FFT-007].

    """
    if divisor is not None:
        values = [value / divisor for value in values]
    if shift:
        return tuple(_unscale(value, shift) for value in values)
    return tuple(values)


@_equation("EQ-NUM-FFT-007")
def _scaled_complex(data: list[complex], n: int) -> tuple[list[complex], int]:
    """Return the samples with a safe binary exponent and that exponent.

    Args:
        data: Finite complex samples.
        n: Transform length.

    Returns:
        ``(scaled, shift)`` with ``scaled = data 2^-shift`` exactly.

    Equation:
        [EQ-NUM-FFT-007].

    References:
        [EQ-NUM-FFT-007].

    """
    peak = max(
        max(map(abs, (value.real for value in data))),
        max(map(abs, (value.imag for value in data))),
    )
    shift = _shift(peak, n)
    if shift:
        data = [
            complex(math.ldexp(value.real, -shift), math.ldexp(value.imag, -shift))
            for value in data
        ]
    return data, shift


# ------------------------------------------------------------------ plans


@dataclass(frozen=True)
class TransformPlan:
    """A complex transform of one length, ready to run [EQ-NUM-FFT-001].

    Attributes:
        length: Transform length ``N``.
        method: The algorithm that runs: ``"direct"``, ``"radix2"``,
            ``"mixed_radix"`` or ``"bluestein"``; ``"auto"`` for the NumPy
            backend, which chooses its own.
        backend: ``"python"`` or ``"numpy"``.
        radices: Stage radices of the mixed-radix kernel, in execution
            order; empty for the other kernels.
        convolution_length: Convolution length of Bluestein's kernel, else
            ``None``.
        work: Modelled work of one transform in the units of
            [EQ-NUM-FFT-009]; ``None`` for the NumPy backend. It is not a
            time.
        table_entries: Numbers held in the plan's tables.

    References:
        [EQ-NUM-FFT-001], [EQ-NUM-FFT-009].

    """

    length: int
    method: str
    backend: str
    radices: tuple[int, ...]
    convolution_length: int | None
    work: float | None
    table_entries: int
    _kernel: ComplexKernel = field(repr=False, compare=False)

    @_equation("EQ-NUM-FFT-001")
    @_equation("EQ-NUM-FFT-007")
    def fft(
        self, x: Sequence[complex], *, norm: str = "backward"
    ) -> tuple[complex, ...]:
        """Return ``X_k = s sum_n x_n exp(-2 pi i k n / N)``.

        Args:
            x: ``N`` finite real or complex samples.
            norm: ``"backward"`` (``s = 1``), ``"ortho"``
                (``s = 1 / sqrt(N)``) or ``"forward"`` (``s = 1 / N``).

        Returns:
            The ``N`` coefficients; bin ``k`` is at ``k / N`` cycles per
            sample.

        Raises:
            TypeError: If an item of ``x`` is not a number.
            ValueError: If ``x`` has another length, is not finite, or
                ``norm`` is unknown.
            OverflowError: If a coefficient is not representable in
                binary64.

        Equation:
            [EQ-NUM-FFT-001].

        References:
            [EQ-NUM-FFT-001], [EQ-NUM-FFT-007].

        """
        _check_choice(norm, NORMS, "norm")
        n = self.length
        data, shift = _scaled_complex(_complex_samples(x, n, "x"), n)
        return _finish_complex(
            self._kernel.run(data), _divisor(norm, n, inverse=False), shift
        )

    @_equation("EQ-NUM-FFT-001")
    @_equation("EQ-NUM-FFT-007")
    def ifft(
        self, spectrum: Sequence[complex], *, norm: str = "backward"
    ) -> tuple[complex, ...]:
        """Return ``x_n = s sum_k X_k exp(+2 pi i k n / N)``.

        The sum is the conjugate of the forward transform of the conjugated
        spectrum; conjugation is exact.

        Args:
            spectrum: ``N`` finite coefficients.
            norm: ``"backward"`` (``s = 1 / N``), ``"ortho"``
                (``s = 1 / sqrt(N)``) or ``"forward"`` (``s = 1``); the
                convention the forward transform was computed with.

        Returns:
            The ``N`` samples.

        Raises:
            TypeError: If an item of ``spectrum`` is not a number.
            ValueError: If ``spectrum`` has another length, is not finite,
                or ``norm`` is unknown.
            OverflowError: If a sample is not representable in binary64.

        Equation:
            [EQ-NUM-FFT-001].

        References:
            [EQ-NUM-FFT-001], [EQ-NUM-FFT-007].

        """
        _check_choice(norm, NORMS, "norm")
        n = self.length
        data, shift = _scaled_complex(_complex_samples(spectrum, n, "spectrum"), n)
        summed = self._kernel.run([value.conjugate() for value in data])
        return _finish_complex(
            [value.conjugate() for value in summed],
            _divisor(norm, n, inverse=True),
            shift,
        )


@dataclass(frozen=True)
class RealTransformPlan:
    """A real-input transform of one length, ready to run [EQ-NUM-FFT-006].

    Attributes:
        length: Signal length ``N``.
        method: The algorithm of the complex transform underneath, as in
            :class:`TransformPlan`.
        backend: ``"python"`` or ``"numpy"``.
        complex_length: Length of the complex transform that is computed:
            ``N / 2`` for an even ``N`` with the Python backend, ``N`` for an
            odd ``N``; ``None`` for the NumPy backend.
        work: Modelled work of one transform, or ``None`` for the NumPy
            backend. It is not a time.
        table_entries: Numbers held in the plan's tables.

    References:
        [EQ-NUM-FFT-006], [EQ-NUM-FFT-009].

    """

    length: int
    method: str
    backend: str
    complex_length: int | None
    work: float | None
    table_entries: int
    _kernel: RealKernel = field(repr=False, compare=False)

    @_equation("EQ-NUM-FFT-001")
    @_equation("EQ-NUM-FFT-006")
    @_equation("EQ-NUM-FFT-007")
    def rfft(
        self, x: Sequence[float], *, norm: str = "backward"
    ) -> tuple[complex, ...]:
        """Return bins ``0 .. N // 2`` of the transform of a real signal.

        The remaining bins are the conjugates ``X_(N-k) = conj X_k`` and are
        not computed. Bin 0 and, for even ``N``, bin ``N / 2`` have a zero
        imaginary part.

        Args:
            x: ``N`` finite real samples.
            norm: As for :meth:`TransformPlan.fft`.

        Returns:
            The ``N // 2 + 1`` coefficients.

        Raises:
            TypeError: If an item of ``x`` is not a real number.
            ValueError: If ``x`` has another length, is not finite, or
                ``norm`` is unknown.
            OverflowError: If a coefficient is not representable in
                binary64.

        Equation:
            [EQ-NUM-FFT-006].

        References:
            [EQ-NUM-FFT-001], [EQ-NUM-FFT-006], [EQ-NUM-FFT-007].

        """
        _check_choice(norm, NORMS, "norm")
        n = self.length
        data = _real_samples(x, n, "x")
        shift = _shift(max(map(abs, data)), n)
        if shift:
            data = [math.ldexp(value, -shift) for value in data]
        return _finish_complex(
            self._kernel.forward(data), _divisor(norm, n, inverse=False), shift
        )

    @_equation("EQ-NUM-FFT-001")
    @_equation("EQ-NUM-FFT-006")
    @_equation("EQ-NUM-FFT-007")
    def irfft(
        self, spectrum: Sequence[complex], *, norm: str = "backward"
    ) -> tuple[float, ...]:
        """Return the real signal of length ``N`` whose half spectrum is given.

        The spectrum is extended by ``X_(N-k) = conj X_k``. That extension
        describes a real signal only if bin 0 and, for even ``N``, bin
        ``N / 2`` are real; a spectrum that violates this is refused and its
        imaginary parts are not discarded silently.

        Args:
            spectrum: Bins ``0 .. N // 2``, finite.
            norm: As for :meth:`TransformPlan.ifft`.

        Returns:
            The ``N`` real samples.

        Raises:
            TypeError: If an item of ``spectrum`` is not a number.
            ValueError: If ``spectrum`` does not have ``N // 2 + 1`` items,
                is not finite, has a bin 0 or a bin ``N / 2`` with a
                non-zero imaginary part, or ``norm`` is unknown.
            OverflowError: If a sample is not representable in binary64.

        Equation:
            [EQ-NUM-FFT-006].

        References:
            [EQ-NUM-FFT-001], [EQ-NUM-FFT-006], [EQ-NUM-FFT-007].

        """
        _check_choice(norm, NORMS, "norm")
        n = self.length
        data = _complex_samples(spectrum, n // 2 + 1, "spectrum")
        if data[0].imag != 0.0:
            raise ValueError("bin 0 of the spectrum of a real signal must be real")
        if n % 2 == 0 and data[-1].imag != 0.0:
            raise ValueError("bin N/2 of the spectrum of a real signal must be real")
        data, shift = _scaled_complex(data, n)
        return _finish_real(
            self._kernel.inverse_sum(data), _divisor(norm, n, inverse=True), shift
        )


@_source("REF-NUMPY-FFT", where=None, relation="background")
def _numpy_only_auto(method: str, accuracy: str) -> None:
    """Refuse an algorithm request that the NumPy backend cannot honour.

    Args:
        method: Requested method.
        accuracy: Requested accuracy.

    Raises:
        ValueError: If a method other than ``"auto"`` or the reference
            accuracy is combined with the NumPy backend.

    References:
        [REF-NUMPY-FFT]. No equation is evaluated.

    """
    if method != "auto" or accuracy != "standard":
        raise ValueError(
            "the 'numpy' backend chooses its own algorithm; use method='auto' "
            "and accuracy='standard', or the 'python' backend"
        )


@_equation("EQ-NUM-FFT-001")
@_equation("EQ-NUM-FFT-009")
@_source("REF-FRIGO-JOHNSON-2005", where=None, relation="background")
@_scientific_method("uncertis.plan_fft", operation="numerics.transform.fft_planning")
def plan_fft(
    n: int,
    *,
    method: str = "auto",
    backend: str = "python",
    repeats: int = 1,
    accuracy: str = "standard",
) -> TransformPlan:
    """Return a plan for complex transforms of length ``n``.

    Args:
        n: Transform length, at least 1; any integer, prime or composite.
        method: ``"auto"`` (the cheaper of the mixed-radix and Bluestein
            kernels by the work model), ``"direct"`` (the ``O(N^2)``
            reference summed by ``math.fsum``), ``"radix2"`` (powers of
            two only), ``"mixed_radix"`` or ``"bluestein"``.
        backend: ``"python"`` or ``"numpy"``.
        repeats: How many transforms the plan is expected to run; the work
            of building Bluestein's kernel is spread over them when
            ``method="auto"`` chooses.
        accuracy: ``"standard"``, or ``"reference"`` for the direct sum.

    Returns:
        The :class:`TransformPlan`.

    Raises:
        TypeError: If ``n`` or ``repeats`` is not an integer.
        ValueError: If ``n < 1``, ``repeats < 1``, an option is unknown,
            ``"radix2"`` is requested for a length that is not a power of
            two, or a method is forced on the NumPy backend.
        ImportError: If the NumPy backend is requested and NumPy is absent.

    Equation:
        [EQ-NUM-FFT-009].

    References:
        [EQ-NUM-FFT-001], [EQ-NUM-FFT-009], [REF-FRIGO-JOHNSON-2005].

    """
    length = _check_length(n)
    _check_choice(method, METHODS, "method")
    _check_choice(backend, BACKENDS, "backend")
    _check_choice(accuracy, ACCURACIES, "accuracy")
    count = _check_repeats(repeats)
    if backend == "numpy":
        _numpy_only_auto(method, accuracy)
        return TransformPlan(
            length, "auto", "numpy", (), None, None, 0, NumpyComplexKernel(length)
        )
    resolved, kernel, work = _build_kernel(length, method, count, accuracy)
    return TransformPlan(
        length,
        resolved,
        "python",
        kernel.radices if isinstance(kernel, MixedRadixKernel) else (),
        kernel.convolution_length if isinstance(kernel, BluesteinKernel) else None,
        work,
        kernel.table_entries(),
        kernel,
    )


@_equation("EQ-NUM-FFT-006")
@_equation("EQ-NUM-FFT-009")
@_scientific_method("uncertis.plan_rfft", operation="numerics.transform.fft_planning")
def plan_rfft(
    n: int,
    *,
    method: str = "auto",
    backend: str = "python",
    repeats: int = 1,
    accuracy: str = "standard",
) -> RealTransformPlan:
    """Return a plan for real-input transforms of length ``n``.

    For an even ``n`` the plan computes one complex transform of length
    ``n / 2`` [EQ-NUM-FFT-006], which is where the saving over a complex
    transform of the real signal comes from. For an odd ``n`` it computes the
    complex transform of length ``n`` and returns half of it: odd lengths are
    supported, not accelerated.

    Args:
        n: Signal length, at least 1.
        method: As for :func:`plan_fft`; it selects the algorithm of the
            complex transform underneath, so ``"radix2"`` needs ``n / 2``
            (even ``n``) or ``n`` (odd ``n``) to be a power of two.
        backend: ``"python"`` or ``"numpy"``.
        repeats: As for :func:`plan_fft`.
        accuracy: As for :func:`plan_fft`.

    Returns:
        The :class:`RealTransformPlan`.

    Raises:
        TypeError: If ``n`` or ``repeats`` is not an integer.
        ValueError: As for :func:`plan_fft`.
        ImportError: If the NumPy backend is requested and NumPy is absent.

    Equation:
        [EQ-NUM-FFT-006].

    References:
        [EQ-NUM-FFT-006], [EQ-NUM-FFT-009].

    """
    length = _check_length(n)
    _check_choice(method, METHODS, "method")
    _check_choice(backend, BACKENDS, "backend")
    _check_choice(accuracy, ACCURACIES, "accuracy")
    count = _check_repeats(repeats)
    if backend == "numpy":
        _numpy_only_auto(method, accuracy)
        return RealTransformPlan(
            length, "auto", "numpy", None, None, 0, NumpyRealKernel(length)
        )
    inner_length = length // 2 if length % 2 == 0 else length
    resolved, inner, work = _build_kernel(inner_length, method, count, accuracy)
    kernel: RealKernel
    if length % 2 == 0:
        kernel = RealEvenKernel(length, inner)
        work += _POINTWISE_UNIT * length
    else:
        kernel = RealFullKernel(inner)
    return RealTransformPlan(
        length, resolved, "python", inner_length, work, kernel.table_entries(), kernel
    )


# ------------------------------------------------------------------ cache


@dataclass(frozen=True)
class PlanCacheInfo:
    """The state of the plan cache.

    Attributes:
        plans: Number of plans held.
        table_entries: Sum of their table sizes.
        max_plans: Largest number of plans the cache holds.
        max_table_entries: Largest sum of table sizes it holds; a plan with
            larger tables is built for the call and not kept.

    References:
        [EQ-NUM-FFT-009]. No equation is evaluated.

    """

    plans: int
    table_entries: int
    max_plans: int
    max_table_entries: int


class _PlanCache:
    """A least-recently-used cache of plans, bounded in count and in size.

    References:
        [EQ-NUM-FFT-009]. No equation is evaluated.

    """

    @_equation("EQ-NUM-FFT-009")
    def __init__(self, max_plans: int, max_entries: int) -> None:
        """Create an empty cache.

        Args:
            max_plans: Largest number of plans kept.
            max_entries: Largest sum of table sizes kept.

        References:
            [EQ-NUM-FFT-009]. No equation is evaluated.

        """
        self._max_plans = max_plans
        self._max_entries = max_entries
        self._plans: OrderedDict[
            tuple[str, int, str, str], TransformPlan | RealTransformPlan
        ] = OrderedDict()
        self._entries = 0
        self._lock = threading.Lock()

    @_equation("EQ-NUM-FFT-009")
    def get(
        self, key: tuple[str, int, str, str]
    ) -> TransformPlan | RealTransformPlan | None:
        """Return a cached plan and mark it as recently used.

        Args:
            key: ``(kind, length, method, backend)``.

        Returns:
            The plan, or ``None``.

        References:
            [EQ-NUM-FFT-009]. No equation is evaluated.

        """
        with self._lock:
            plan = self._plans.get(key)
            if plan is not None:
                self._plans.move_to_end(key)
            return plan

    @_equation("EQ-NUM-FFT-009")
    def put(
        self, key: tuple[str, int, str, str], plan: TransformPlan | RealTransformPlan
    ) -> None:
        """Keep a plan, evicting the least recently used ones if needed.

        A plan whose tables alone exceed the size bound is not kept.

        Args:
            key: ``(kind, length, method, backend)``.
            plan: The plan.

        References:
            [EQ-NUM-FFT-009]. No equation is evaluated.

        """
        if plan.table_entries > self._max_entries:
            return
        with self._lock:
            if key in self._plans:
                return
            self._plans[key] = plan
            self._entries += plan.table_entries
            while (
                len(self._plans) > self._max_plans or self._entries > self._max_entries
            ):
                _, evicted = self._plans.popitem(last=False)
                self._entries -= evicted.table_entries

    @_equation("EQ-NUM-FFT-009")
    def clear(self) -> None:
        """Drop every cached plan.

        References:
            [EQ-NUM-FFT-009]. No equation is evaluated.

        """
        with self._lock:
            self._plans.clear()
            self._entries = 0

    @_equation("EQ-NUM-FFT-009")
    def info(self) -> PlanCacheInfo:
        """Return the current state.

        Returns:
            The :class:`PlanCacheInfo`.

        References:
            [EQ-NUM-FFT-009]. No equation is evaluated.

        """
        with self._lock:
            return PlanCacheInfo(
                len(self._plans), self._entries, self._max_plans, self._max_entries
            )


_CACHE = _PlanCache(_MAX_CACHED_PLANS, _MAX_CACHED_ENTRIES)


@_equation("EQ-NUM-FFT-009")
@_scientific_method(
    "uncertis.cached_plan", operation="numerics.transforms.cached_complex_plan"
)
def cached_plan(n: int, method: str, backend: str) -> TransformPlan:
    """Return the complex plan for a length, from the cache when it is there.

    Args:
        n: Transform length.
        method: One of :data:`METHODS`.
        backend: One of :data:`BACKENDS`.

    Returns:
        The plan.

    Raises:
        TypeError: As for :func:`plan_fft`.
        ValueError: As for :func:`plan_fft`.
        ImportError: As for :func:`plan_fft`.

    References:
        [EQ-NUM-FFT-009]. No equation is evaluated.

    """
    key = ("complex", _check_length(n), method, backend)
    plan = _CACHE.get(key)
    if isinstance(plan, TransformPlan):
        return plan
    built = plan_fft(n, method=method, backend=backend)
    _CACHE.put(key, built)
    return built


@_equation("EQ-NUM-FFT-009")
@_scientific_method(
    "uncertis.cached_real_plan",
    operation="numerics.transforms.cached_real_transform_plan",
)
def cached_real_plan(n: int, method: str, backend: str) -> RealTransformPlan:
    """Return the real plan for a length, from the cache when it is there.

    Args:
        n: Signal length.
        method: One of :data:`METHODS`.
        backend: One of :data:`BACKENDS`.

    Returns:
        The plan.

    Raises:
        TypeError: As for :func:`plan_rfft`.
        ValueError: As for :func:`plan_rfft`.
        ImportError: As for :func:`plan_rfft`.

    References:
        [EQ-NUM-FFT-009]. No equation is evaluated.

    """
    key = ("real", _check_length(n), method, backend)
    plan = _CACHE.get(key)
    if isinstance(plan, RealTransformPlan):
        return plan
    built = plan_rfft(n, method=method, backend=backend)
    _CACHE.put(key, built)
    return built


@_equation("EQ-NUM-FFT-009")
def clear_plan_cache() -> None:
    """Drop the plans kept by :func:`fft`, :func:`ifft`, :func:`rfft`, :func:`irfft`.

    Plans returned by :func:`plan_fft` and :func:`plan_rfft` belong to the
    caller and are not affected.

    References:
        [EQ-NUM-FFT-009]. No equation is evaluated.

    """
    _CACHE.clear()


@_equation("EQ-NUM-FFT-009")
@_scientific_method(
    "uncertis.plan_cache_info", operation="numerics.transform.plan_cache"
)
def plan_cache_info() -> PlanCacheInfo:
    """Return the number and total table size of the cached plans.

    Returns:
        The :class:`PlanCacheInfo`; its two bounds are fixed, so the cache
        cannot grow without limit.

    References:
        [EQ-NUM-FFT-009]. No equation is evaluated.

    """
    return _CACHE.info()
