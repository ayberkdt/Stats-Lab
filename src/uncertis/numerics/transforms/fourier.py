"""Discrete Fourier transforms of any length, as plain function calls.

The four functions build (or take from a small bounded cache) the plan for
the length of their argument and run it. Use :func:`plan_fft` or
:func:`plan_rfft` directly to keep a plan, to state how many transforms it
will run, or to ask for the reference accuracy.

Convention [EQ-NUM-FFT-001], the same as [EQ-MEAS-SIG-001]:
``X_k = sum_n x_n exp(-2 pi i k n / N)`` with no scale factor in the forward
direction and ``1 / N`` in the inverse (``norm="backward"``). ``"ortho"``
puts ``1 / sqrt(N)`` on both and ``"forward"`` puts ``1 / N`` on the forward
direction. A pair is consistent only when both calls use the same ``norm``.

References:
    [EQ-NUM-FFT-001], [EQ-NUM-FFT-006], [REF-COOLEY-TUKEY-1965],
    [REF-BLUESTEIN-1970].

"""

from __future__ import annotations

from collections.abc import Sequence

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.numerics.transforms.planning import (
    BACKENDS,
    METHODS,
    _check_choice,
    _check_length,
    cached_plan,
    cached_real_plan,
)


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _length_of(values: object, name: str) -> int:
    """Return the length of a non-empty sequence argument.

    Args:
        values: Candidate sequence.
        name: Argument name for the message.

    Returns:
        The length.

    Raises:
        TypeError: If the argument has no length.
        ValueError: If it is empty.

    References:
        [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

    """
    try:
        size = len(values)  # type: ignore[arg-type]
    except TypeError:
        raise TypeError(f"{name} must be a sequence of numbers") from None
    if size == 0:
        raise ValueError(f"{name} must be non-empty")
    return size


@_equation("EQ-NUM-FFT-001")
@_source("REF-BLUESTEIN-1970", where=None, relation="background")
@_source("REF-COOLEY-TUKEY-1965", where=None, relation="background")
@_scientific_method(
    "uncertis.fft", operation="numerics.transforms.discrete_fourier_transform"
)
def fft(
    x: Sequence[complex],
    *,
    method: str = "auto",
    norm: str = "backward",
    backend: str = "python",
) -> tuple[complex, ...]:
    """Return the discrete Fourier transform of a signal of any length.

    Args:
        x: Finite real or complex samples, non-empty.
        method: ``"auto"``, ``"direct"``, ``"radix2"``, ``"mixed_radix"``
            or ``"bluestein"``; see :func:`plan_fft`.
        norm: ``"backward"``, ``"ortho"`` or ``"forward"``.
        backend: ``"python"`` or ``"numpy"``.

    Returns:
        ``X_k = s sum_n x_n exp(-2 pi i k n / N)`` for ``k = 0 .. N - 1``.

    Raises:
        TypeError: If ``x`` is not a sequence of numbers.
        ValueError: If ``x`` is empty or not finite, an option is unknown,
            or ``"radix2"`` is requested for a length that is not a power of
            two.
        OverflowError: If a coefficient is not representable in binary64.
        ImportError: If the NumPy backend is requested and NumPy is absent.

    Equation:
        [EQ-NUM-FFT-001].

    References:
        [EQ-NUM-FFT-001], [REF-COOLEY-TUKEY-1965], [REF-BLUESTEIN-1970].

    """
    _check_choice(method, METHODS, "method")
    _check_choice(backend, BACKENDS, "backend")
    return cached_plan(_length_of(x, "x"), method, backend).fft(x, norm=norm)


@_equation("EQ-NUM-FFT-001")
@_scientific_method(
    "uncertis.ifft", operation="numerics.transforms.inverse_discrete_fourier_transform"
)
def ifft(
    spectrum: Sequence[complex],
    *,
    method: str = "auto",
    norm: str = "backward",
    backend: str = "python",
) -> tuple[complex, ...]:
    """Return the inverse discrete Fourier transform of a spectrum.

    Args:
        spectrum: Finite coefficients ``X_k``, non-empty.
        method: As for :func:`fft`.
        norm: The convention the spectrum was computed with.
        backend: ``"python"`` or ``"numpy"``.

    Returns:
        ``x_n = s sum_k X_k exp(+2 pi i k n / N)`` for ``n = 0 .. N - 1``.

    Raises:
        TypeError: If ``spectrum`` is not a sequence of numbers.
        ValueError: As for :func:`fft`.
        OverflowError: If a sample is not representable in binary64.
        ImportError: If the NumPy backend is requested and NumPy is absent.

    Equation:
        [EQ-NUM-FFT-001].

    References:
        [EQ-NUM-FFT-001].

    """
    _check_choice(method, METHODS, "method")
    _check_choice(backend, BACKENDS, "backend")
    plan = cached_plan(_length_of(spectrum, "spectrum"), method, backend)
    return plan.ifft(spectrum, norm=norm)


@_equation("EQ-NUM-FFT-001")
@_equation("EQ-NUM-FFT-006")
@_scientific_method(
    "uncertis.fourier.rfft",
    operation="numerics.transforms.real_discrete_fourier_transform",
)
def rfft(
    x: Sequence[float],
    *,
    method: str = "auto",
    norm: str = "backward",
    backend: str = "python",
) -> tuple[complex, ...]:
    """Return bins ``0 .. N // 2`` of the transform of a real signal.

    For an even length one complex transform of half the length is computed
    [EQ-NUM-FFT-006]; for an odd length the complex transform of the full
    length is computed and half of it returned.

    Args:
        x: Finite real samples, non-empty.
        method: As for :func:`fft`, for the complex transform underneath.
        norm: ``"backward"``, ``"ortho"`` or ``"forward"``.
        backend: ``"python"`` or ``"numpy"``.

    Returns:
        The ``N // 2 + 1`` coefficients; bin 0 and, for even ``N``, bin
        ``N / 2`` have a zero imaginary part.

    Raises:
        TypeError: If ``x`` is not a sequence of real numbers.
        ValueError: As for :func:`fft`.
        OverflowError: If a coefficient is not representable in binary64.
        ImportError: If the NumPy backend is requested and NumPy is absent.

    Equation:
        [EQ-NUM-FFT-006].

    References:
        [EQ-NUM-FFT-001], [EQ-NUM-FFT-006].

    """
    _check_choice(method, METHODS, "method")
    _check_choice(backend, BACKENDS, "backend")
    return cached_real_plan(_length_of(x, "x"), method, backend).rfft(x, norm=norm)


@_equation("EQ-NUM-FFT-001")
@_equation("EQ-NUM-FFT-006")
@_scientific_method(
    "uncertis.irfft", operation="numerics.transforms.real_inverse_transform"
)
def irfft(
    spectrum: Sequence[complex],
    n: int,
    *,
    method: str = "auto",
    norm: str = "backward",
    backend: str = "python",
) -> tuple[float, ...]:
    """Return the real signal of length ``n`` whose half spectrum is given.

    The length is an argument because a half spectrum of ``m`` bins belongs
    to a signal of length ``2 m - 2`` or ``2 m - 1``; it is never guessed.

    Args:
        spectrum: Bins ``0 .. n // 2``, finite.
        n: Signal length; ``len(spectrum)`` must equal ``n // 2 + 1``.
        method: As for :func:`rfft`.
        norm: The convention the spectrum was computed with.
        backend: ``"python"`` or ``"numpy"``.

    Returns:
        The ``n`` real samples.

    Raises:
        TypeError: If ``n`` is not an integer or ``spectrum`` is not a
            sequence of numbers.
        ValueError: If ``n < 1``, the number of bins is not ``n // 2 + 1``,
            the spectrum is not finite, bin 0 or (even ``n``) bin ``n / 2``
            has a non-zero imaginary part, or an option is unknown.
        OverflowError: If a sample is not representable in binary64.
        ImportError: If the NumPy backend is requested and NumPy is absent.

    Equation:
        [EQ-NUM-FFT-006].

    References:
        [EQ-NUM-FFT-001], [EQ-NUM-FFT-006].

    """
    _check_choice(method, METHODS, "method")
    _check_choice(backend, BACKENDS, "backend")
    _length_of(spectrum, "spectrum")
    plan = cached_real_plan(_check_length(n), method, backend)
    return plan.irfft(spectrum, norm=norm)
