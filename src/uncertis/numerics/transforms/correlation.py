"""Correlation and covariance sequences of finite records, with stated lags.

The cross-correlation of ``x`` (length ``M``) and ``y`` (length ``N``) is

``r_xy[k] = sum_n x[n + k] conj(y[n])``, ``k = -(N - 1) .. M - 1``

[EQ-NUM-CORR-001]. A positive lag means that ``x`` lags ``y``: if
``x[n] = y[n - d]`` the largest value is at ``k = d``. The sequence returned
by :func:`cross_correlation` starts at the most negative lag;
:func:`correlation_lags` returns the lag of every item, so no caller has to
recompute an offset. The autocorrelation is ``r_xx`` on the lags
``0 .. max_lag`` (the negative lags are its conjugates).

The covariance functions subtract the sample mean of each record first. The
names follow signal processing: "correlation" is the raw lagged product sum
and is not divided by anything unless a normalization is requested.
``normalization="coefficient"`` divides by the zero-lag values, which for a
covariance gives the autocorrelation function of statistics, with value 1
at lag 0.

Normalizations [EQ-NUM-CORR-002], for records of one length ``n``:

- ``"none"``: the sum.
- ``"biased"``: the sum divided by ``n`` at every lag. The sequence is then
  positive semidefinite, which the next one is not.
- ``"unbiased"``: the sum divided by the number of its terms, ``n - |k|``.
- ``"coefficient"``: the sum divided by ``sqrt(r_xx[0] r_yy[0])``.

Two routes compute the sums. ``"direct"`` forms every lag by ``math.fsum``
and costs one product per term. ``"fft"`` pads the records with zeros to a
length for which the wanted lags receive no wrapped term and uses the
correlation theorem; for an autocorrelation one forward transform and the
squared moduli are enough [EQ-NUM-CORR-003]. The transform route has an
error of the order of the unit roundoff times ``||x||_2 ||y||_2`` at every
lag, so a lag whose correlation is far below that level is not resolved by
it. ``"auto"`` takes the cheaper route by the work model of
[EQ-NUM-CONV-005]; :func:`correlation_method` reports which.

References:
    [EQ-NUM-CORR-001] to [EQ-NUM-CORR-003], [REF-STOCKHAM-1966],
    [REF-PERCIVAL-WALDEN-1993] (biased and unbiased estimators),
    [REF-BROCKWELL-DAVIS-2016] (sample autocovariance).

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.numerics.transforms.convolution import (
    _as_complex,
    _check_size,
    _circular,
    _direct_range,
    _direct_work,
    _engine,
    _padded_length,
    _peak_exponent,
    _rescaled,
    _restore_all,
    _samples,
    _single_work,
    _wrap_free_length,
    _zeros,
)
from uncertis.numerics.transforms.planning import BACKENDS, _check_choice

CORRELATION_METHODS = ("auto", "direct", "fft")
"""Algorithm selectors of the correlation and covariance functions."""

CORRELATION_NORMALIZATIONS = ("none", "biased", "unbiased", "coefficient")
"""Scale conventions of a correlation or covariance sequence."""

_Samples = list[Any]


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _check_max_lag(max_lag: object, limit: int) -> int:
    """Validate a largest lag against the lags that exist.

    Args:
        max_lag: Candidate, or ``None`` for the largest lag there is.
        limit: Largest admissible lag.

    Returns:
        The lag as an ``int``.

    Raises:
        TypeError: If it is not an integer.
        ValueError: If it is negative or larger than ``limit``.

    References:
        [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

    """
    if max_lag is None:
        return limit
    if isinstance(max_lag, bool) or not isinstance(max_lag, int):
        raise TypeError("max_lag must be an integer")
    if not 0 <= max_lag <= limit:
        raise ValueError(f"max_lag must be between 0 and {limit}")
    return max_lag


@_equation("EQ-NUM-CORR-001")
@_scientific_method(
    "uncertis.correlation_lags", operation="numerics.transforms.correlation_lag_range"
)
def correlation_lags(
    first_length: int, second_length: int | None = None, *, max_lag: int | None = None
) -> range:
    """Return the lags of the items of a correlation sequence.

    Args:
        first_length: Length ``M`` of the first record.
        second_length: Length ``N`` of the second record. ``None`` asks for
            the lags of an autocorrelation or autocovariance, which start at
            zero.
        max_lag: The ``max_lag`` passed to the correlation function.

    Returns:
        For two records, ``-(N - 1) .. M - 1``, or ``-max_lag .. max_lag``
        when ``max_lag`` is given; for one record ``0 .. M - 1`` or
        ``0 .. max_lag``.

    Raises:
        TypeError: If a length or ``max_lag`` is not an integer.
        ValueError: If a length is smaller than 1 or ``max_lag`` is negative
            or exceeds the largest lag, ``min(M, N) - 1``.

    Equation:
        [EQ-NUM-CORR-001].

    References:
        [EQ-NUM-CORR-001]. No equation is evaluated.

    """
    m = _check_size(first_length, "first_length")
    if second_length is None:
        return range(_check_max_lag(max_lag, m - 1) + 1)
    n = _check_size(second_length, "second_length")
    if max_lag is None:
        return range(-(n - 1), m)
    lag = _check_max_lag(max_lag, min(m, n) - 1)
    return range(-lag, lag + 1)


@_equation("EQ-NUM-CONV-005")
@_equation("EQ-NUM-CORR-003")
def _choose(
    m: int, n: int, start: int, stop: int, real: bool, method: str, same: bool
) -> tuple[str, int]:
    """Choose the route for a range of lags and the padded length it needs.

    Args:
        m: Length of the first record.
        n: Length of the second record.
        start: First wanted index of the convolution that holds the lags.
        stop: One past the last wanted index.
        real: Whether the records are real.
        method: ``"auto"``, ``"direct"`` or ``"fft"``.
        same: Whether the two records are one record (two transforms
            instead of three).

    Returns:
        ``(method, size)`` with the resolved method and the transform length
        of the transform route.

    Equation:
        [EQ-NUM-CONV-005].

    References:
        [EQ-NUM-CONV-005], [EQ-NUM-CORR-003].

    """
    size = _padded_length(_wrap_free_length(m, n, start, stop), real)
    if method == "auto":
        direct = _direct_work(m, n, start, stop, real)
        single = _single_work(size, real, transforms=2 if same else 3)
        method = "fft" if single < direct else "direct"
    return method, size


@_equation("EQ-NUM-CONV-005")
@_equation("EQ-NUM-CORR-003")
@_scientific_method(
    "uncertis.correlation_method", operation="numerics.transforms.correlation_route"
)
def correlation_method(
    first_length: int,
    second_length: int | None = None,
    *,
    max_lag: int | None = None,
    real: bool = True,
    method: str = "auto",
) -> str:
    """Return the route the correlation functions take for given lengths.

    Args:
        first_length: Length ``M`` of the first record.
        second_length: Length ``N`` of the second record; ``None`` for an
            autocorrelation or autocovariance.
        max_lag: Largest lag wanted, or ``None`` for all.
        real: Whether the records are real.
        method: ``"auto"``, ``"direct"`` or ``"fft"``.

    Returns:
        ``"direct"`` or ``"fft"``; for ``"auto"`` the cheaper by the work
        model.

    Raises:
        TypeError: If a length or ``max_lag`` is not an integer or ``real``
            is not a bool.
        ValueError: If a length is smaller than 1, ``max_lag`` is out of
            range or ``method`` is unknown.

    Equation:
        [EQ-NUM-CONV-005].

    References:
        [EQ-NUM-CONV-005], [EQ-NUM-CORR-003].

    """
    _check_choice(method, CORRELATION_METHODS, "method")
    if not isinstance(real, bool):
        raise TypeError("real must be a bool")
    lags = correlation_lags(first_length, second_length, max_lag=max_lag)
    m = first_length
    n = m if second_length is None else second_length
    start = n - 1 + lags[0]
    stop = n + lags[-1]
    return _choose(m, n, start, stop, real, method, second_length is None)[0]


@_equation("EQ-NUM-CORR-002")
def _centred(data: _Samples, real: bool) -> _Samples:
    """Return a record with its sample mean subtracted.

    Args:
        data: Validated samples in a safe range.
        real: Whether they are ``float``.

    Returns:
        ``x_n - mean(x)``, the mean summed by ``math.fsum``.

    Equation:
        [EQ-NUM-CORR-002].

    References:
        [EQ-NUM-CORR-002].

    """
    count = len(data)
    if real:
        mean = math.fsum(data) / count
        return [value - mean for value in data]
    centre = complex(
        math.fsum(value.real for value in data) / count,
        math.fsum(value.imag for value in data) / count,
    )
    return [value - centre for value in data]


@_equation("EQ-NUM-CORR-002")
def _energy(data: _Samples, real: bool) -> float:
    """Return ``sum_n |x_n|^2`` of a record in a safe range.

    Args:
        data: Validated samples.
        real: Whether they are ``float``.

    Returns:
        The sum of squares, by ``math.fsum``.

    Equation:
        [EQ-NUM-CORR-002].

    References:
        [EQ-NUM-CORR-002].

    """
    if real:
        return math.fsum(value * value for value in data)
    return math.fsum(part * part for value in data for part in (value.real, value.imag))


@_equation("EQ-NUM-CORR-003")
def _auto_transform(
    data: _Samples, real: bool, lag: int, size: int, backend: str
) -> _Samples:
    """Return lags ``0 .. lag`` of an autocorrelation by one forward transform.

    Args:
        data: The record, in a safe range.
        real: Whether it is ``float``.
        lag: Largest lag wanted.
        size: Transform length, at least ``len(data) + lag``.
        backend: ``"python"`` or ``"numpy"``.

    Returns:
        ``r_xx[k] = sum_n x[n + k] conj(x[n])`` from the inverse transform of
        the squared moduli of the transform of the padded record.

    Equation:
        [EQ-NUM-CORR-003].

    References:
        [EQ-NUM-CORR-003].

    """
    forward, inverse_sum = _engine(size, real, backend)
    spectrum = forward(data + _zeros(size - len(data), real))
    power = [
        complex(value.real * value.real + value.imag * value.imag, 0.0)
        for value in spectrum
    ]
    summed = inverse_sum(power)
    return [value / size for value in summed[: lag + 1]]


@_equation("EQ-NUM-CORR-001")
@_equation("EQ-NUM-CORR-003")
def _sums(
    first: _Samples,
    second: _Samples | None,
    real: bool,
    lag: int | None,
    method: str,
    backend: str,
) -> _Samples:
    """Return the lagged product sums of records in a safe range.

    Args:
        first: The record ``x``.
        second: The record ``y``, or ``None`` for an autocorrelation.
        real: Whether the records are ``float``.
        lag: Largest lag, or ``None`` for every lag of two records.
        method: ``"auto"``, ``"direct"`` or ``"fft"``.
        backend: ``"python"`` or ``"numpy"``.

    Returns:
        ``r_xx[0 .. lag]`` for one record; ``r_xy`` on ``-lag .. lag``, or on
        every lag, for two.

    Equation:
        [EQ-NUM-CORR-001].

    References:
        [EQ-NUM-CORR-001], [EQ-NUM-CORR-003].

    """
    same = second is None
    other = first if second is None else second
    m, n = len(first), len(other)
    if same:
        assert lag is not None  # an autocorrelation always has a largest lag
        start, stop = n - 1, n + lag
    elif lag is None:
        start, stop = 0, m + n - 1
    else:
        start, stop = n - 1 - lag, n + lag
    method, size = _choose(m, n, start, stop, real, method, same)
    if same and method == "fft":
        assert lag is not None
        return _auto_transform(first, real, lag, size, backend)
    flipped = other[::-1] if real else [value.conjugate() for value in reversed(other)]
    if method == "direct":
        return _direct_range(first, flipped, real, start, stop)
    return _circular(first, flipped, real, size, backend)[start:stop]


@_equation("EQ-NUM-CORR-001")
@_equation("EQ-NUM-CORR-003")
def _correlate(
    x: Sequence[complex],
    y: Sequence[complex] | None,
    max_lag: int | None,
    normalization: str,
    method: str,
    backend: str,
    centre: bool,
    single: bool,
) -> tuple[Any, ...]:
    """Validate, rescale, sum and normalize: the body of the four functions.

    Args:
        x: First record.
        y: Second record; not read when ``single`` is true.
        max_lag: Largest lag, or ``None``.
        normalization: One of :data:`CORRELATION_NORMALIZATIONS`.
        method: One of :data:`CORRELATION_METHODS`.
        backend: ``"python"`` or ``"numpy"``.
        centre: Whether the sample means are subtracted.
        single: ``True`` for the sequence of one record with itself, on the
            lags ``0 .. max_lag``. It is a flag of its own, not ``y is
            None``, so that a missing second record is refused instead of
            being answered on another lag axis.

    Returns:
        The sequence on the lags of :func:`correlation_lags`.

    Raises:
        TypeError: If an argument has the wrong type.
        ValueError: If an argument is out of its domain; see the public
            functions.
        OverflowError: If a value is not representable in binary64.
        ImportError: If the NumPy backend is requested and NumPy is absent.

    Equation:
        [EQ-NUM-CORR-001].

    References:
        [EQ-NUM-CORR-001] to [EQ-NUM-CORR-003].

    """
    _check_choice(normalization, CORRELATION_NORMALIZATIONS, "normalization")
    _check_choice(method, CORRELATION_METHODS, "method")
    _check_choice(backend, BACKENDS, "backend")
    first, first_real = _samples(x, "x")
    m = len(first)
    if single:
        second: _Samples | None = None
        real = first_real
        n = m
        own = _check_max_lag(max_lag, m - 1)
        lag: int | None = own
        lags = range(own + 1)
    else:
        second, second_real = _samples(y, "y")
        real = first_real and second_real
        n = len(second)
        if not real:
            first = _as_complex(first, first_real)
            second = _as_complex(second, second_real)
        if normalization in ("biased", "unbiased") and m != n:
            raise ValueError(
                f"normalization {normalization!r} needs records of one length; "
                f"got {m} and {n}"
            )
        if centre and m != n:
            raise ValueError(
                f"a cross-covariance needs records of one length; got {m} and {n}"
            )
        lag = None if max_lag is None else _check_max_lag(max_lag, min(m, n) - 1)
        lags = range(-(n - 1), m) if lag is None else range(-lag, lag + 1)
    coefficient = normalization == "coefficient"
    shifts = 0
    scaled: list[_Samples] = []
    for record in (first,) if second is None else (first, second):
        exponent = _peak_exponent(record, real)
        if exponent is None:
            scaled.append(record)
            continue
        record, shift = _rescaled(record, real, exponent)
        shifts += shift * (2 if second is None else 1)
        scaled.append(record)
    if centre:
        scaled = [_centred(record, real) for record in scaled]
    first = scaled[0]
    second = None if second is None else scaled[1]
    if any(_peak_exponent(record, real) is None for record in scaled):
        values = _zeros(len(lags), real)
    else:
        values = _sums(first, second, real, lag, method, backend)
    if normalization == "biased":
        values = [value / m for value in values]
    elif normalization == "unbiased":
        values = [value / (m - abs(k)) for value, k in zip(values, lags, strict=True)]
    elif coefficient:
        # One record: the value at lag 0, so that the first item is exactly 1.
        energy = _energy(first, real)
        other = energy if second is None else _energy(second, real)
        scale = math.sqrt(energy) * math.sqrt(other)
        if second is None:
            scale = values[0].real if energy > 0.0 else 0.0
        if not scale > 0.0:
            raise ValueError(
                "normalization 'coefficient' needs records that are not "
                + ("constant" if centre else "identically zero")
            )
        return tuple(value / scale for value in values)
    return tuple(_restore_all(values, real, shifts))


@_equation("EQ-NUM-CORR-001")
@_equation("EQ-NUM-CORR-002")
@_source("REF-STOCKHAM-1966", where=None, relation="background")
@_scientific_method(
    "uncertis.cross_correlation",
    operation="numerics.transforms.sample_cross_correlation",
)
def cross_correlation(
    x: Sequence[complex],
    y: Sequence[complex],
    *,
    max_lag: int | None = None,
    normalization: str = "none",
    method: str = "auto",
    backend: str = "python",
) -> tuple[Any, ...]:
    """Return ``r_xy[k] = sum_n x[n + k] conj(y[n])`` on a range of lags.

    Args:
        x: First record, finite, non-empty; real or complex.
        y: Second record, finite, non-empty.
        max_lag: ``None`` returns every lag, ``-(N - 1) .. M - 1``. An
            integer ``L`` returns the lags ``-L .. L``; it may not exceed
            ``min(M, N) - 1``.
        normalization: ``"none"``, ``"biased"``, ``"unbiased"`` or
            ``"coefficient"``. The two middle ones need ``M = N``.
        method: ``"auto"``, ``"direct"`` or ``"fft"``.
        backend: ``"python"`` or ``"numpy"``, for the transforms.

    Returns:
        A tuple, ``float`` for real records and ``complex`` otherwise, whose
        item ``i`` belongs to the lag ``correlation_lags(M, N,
        max_lag=max_lag)[i]``. With ``"coefficient"`` every modulus is at
        most 1 up to rounding.

    Raises:
        TypeError: If a record is not a sequence of numbers or ``max_lag``
            is not an integer.
        ValueError: If a record is empty or not finite, ``max_lag`` is out
            of range, an option is unknown, the lengths differ where one
            length is needed, or a record is identically zero and
            ``"coefficient"`` is asked for.
        OverflowError: If a value is not representable in binary64.
        ImportError: If the NumPy backend is requested and NumPy is absent.

    Equation:
        [EQ-NUM-CORR-001].

    References:
        [EQ-NUM-CORR-001], [EQ-NUM-CORR-002], [REF-STOCKHAM-1966].

    """
    return _correlate(x, y, max_lag, normalization, method, backend, False, False)


@_equation("EQ-NUM-CORR-001")
@_equation("EQ-NUM-CORR-003")
@_scientific_method(
    "uncertis.autocorrelation", operation="numerics.transforms.sample_correlation"
)
def autocorrelation(
    x: Sequence[complex],
    *,
    max_lag: int | None = None,
    normalization: str = "none",
    method: str = "auto",
    backend: str = "python",
) -> tuple[Any, ...]:
    """Return ``r_xx[k] = sum_n x[n + k] conj(x[n])`` for ``k = 0 .. max_lag``.

    The mean is not subtracted; :func:`autocovariance` does that. The value
    at lag ``-k`` is the conjugate of the value at ``k``.

    Args:
        x: The record, finite, non-empty; real or complex.
        max_lag: Largest lag, at most ``n - 1`` (the default).
        normalization: ``"none"``, ``"biased"`` (divide by ``n``),
            ``"unbiased"`` (divide by ``n - k``) or ``"coefficient"``
            (divide by ``r_xx[0]``).
        method: ``"auto"``, ``"direct"`` or ``"fft"``.
        backend: ``"python"`` or ``"numpy"``, for the transforms.

    Returns:
        A tuple of ``max_lag + 1`` values, ``float`` for a real record.

    Raises:
        TypeError: If the record is not a sequence of numbers or ``max_lag``
            is not an integer.
        ValueError: If the record is empty or not finite, ``max_lag`` is out
            of range, an option is unknown, or the record is identically
            zero and ``"coefficient"`` is asked for.
        OverflowError: If a value is not representable in binary64.
        ImportError: If the NumPy backend is requested and NumPy is absent.

    Equation:
        [EQ-NUM-CORR-001].

    References:
        [EQ-NUM-CORR-001] to [EQ-NUM-CORR-003].

    """
    return _correlate(x, None, max_lag, normalization, method, backend, False, True)


@_equation("EQ-NUM-CORR-001")
@_equation("EQ-NUM-CORR-002")
@_source("REF-BROCKWELL-DAVIS-2016", where=None, relation="background")
@_scientific_method(
    "uncertis.cross_covariance", operation="numerics.transforms.sample_cross_covariance"
)
def cross_covariance(
    x: Sequence[complex],
    y: Sequence[complex],
    *,
    max_lag: int | None = None,
    normalization: str = "biased",
    method: str = "auto",
    backend: str = "python",
) -> tuple[Any, ...]:
    """Return the cross-covariance sequence of two records of one length.

    ``c_xy[k] = s_k sum_n (x[n + k] - mean(x)) conj(y[n] - mean(y))``; each
    record has its own sample mean subtracted.

    Args:
        x: First record, finite, non-empty; real or complex.
        y: Second record of the same length.
        max_lag: ``None`` returns the lags ``-(n - 1) .. n - 1``, an integer
            ``L`` the lags ``-L .. L``.
        normalization: ``"biased"`` (``s_k = 1 / n``, the default),
            ``"unbiased"`` (``1 / (n - |k|)``), ``"none"`` or
            ``"coefficient"`` (division by the two standard deviations, so
            that the result is the cross-correlation function).
        method: ``"auto"``, ``"direct"`` or ``"fft"``.
        backend: ``"python"`` or ``"numpy"``, for the transforms.

    Returns:
        A tuple on the lags ``correlation_lags(n, n, max_lag=max_lag)``.

    Raises:
        TypeError: If a record is not a sequence of numbers or ``max_lag``
            is not an integer.
        ValueError: If a record is empty or not finite, the lengths differ,
            ``max_lag`` is out of range, an option is unknown, or a record
            is constant and ``"coefficient"`` is asked for.
        OverflowError: If a value is not representable in binary64.
        ImportError: If the NumPy backend is requested and NumPy is absent.

    Equation:
        [EQ-NUM-CORR-002].

    References:
        [EQ-NUM-CORR-001], [EQ-NUM-CORR-002], [REF-BROCKWELL-DAVIS-2016].

    """
    return _correlate(x, y, max_lag, normalization, method, backend, True, False)


@_equation("EQ-NUM-CORR-002")
@_equation("EQ-NUM-CORR-003")
@_source("REF-BROCKWELL-DAVIS-2016", where=None, relation="background")
@_source("REF-PERCIVAL-WALDEN-1993", where=None, relation="background")
@_scientific_method(
    "uncertis.autocovariance", operation="numerics.transforms.sample_autocovariance"
)
def autocovariance(
    x: Sequence[complex],
    *,
    max_lag: int | None = None,
    normalization: str = "biased",
    method: str = "auto",
    backend: str = "python",
) -> tuple[Any, ...]:
    """Return the sample autocovariances for the lags ``0 .. max_lag``.

    ``c[k] = s_k sum_n (x[n + k] - mean(x)) conj(x[n] - mean(x))``. With the
    default ``"biased"`` scale ``s_k = 1 / n`` this is the usual sample
    autocovariance, whose sequence is positive semidefinite.

    Args:
        x: The record, finite, non-empty; real or complex.
        max_lag: Largest lag, at most ``n - 1`` (the default).
        normalization: ``"biased"``, ``"unbiased"`` (``s_k = 1 / (n - k)``),
            ``"none"`` or ``"coefficient"`` (division by ``c[0]``: the
            sample autocorrelation function, 1 at lag 0).
        method: ``"auto"``, ``"direct"`` or ``"fft"``.
        backend: ``"python"`` or ``"numpy"``, for the transforms.

    Returns:
        A tuple of ``max_lag + 1`` values, ``float`` for a real record.

    Raises:
        TypeError: If the record is not a sequence of numbers or ``max_lag``
            is not an integer.
        ValueError: If the record is empty or not finite, ``max_lag`` is out
            of range, an option is unknown, or the record is constant and
            ``"coefficient"`` is asked for.
        OverflowError: If a value is not representable in binary64.
        ImportError: If the NumPy backend is requested and NumPy is absent.

    Equation:
        [EQ-NUM-CORR-002].

    References:
        [EQ-NUM-CORR-002], [EQ-NUM-CORR-003], [REF-BROCKWELL-DAVIS-2016],
        [REF-PERCIVAL-WALDEN-1993].

    """
    return _correlate(x, None, max_lag, normalization, method, backend, True, True)
