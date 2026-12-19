"""Transform kernels: the sums themselves, without validation or scaling.

Every kernel computes the forward sum ``X_k = sum_n x_n exp(-2 pi i k n / N)``
of [EQ-NUM-FFT-001] with no scale factor, for a list of ``complex`` of the
length it was built for. Validation, the exact power-of-two scaling of the
input, the inverse direction and the scale factor are applied by
:mod:`uncertis.numerics.transforms.planning`; a kernel is never called on raw
user input.

Kernels:

- :class:`DirectKernel`: the definition, ``O(N^2)``, with each real and
  imaginary sum formed by ``math.fsum`` [EQ-NUM-FFT-008]. The reference.
- :class:`MixedRadixKernel`: iterative decimation-in-time Cooley-Tukey
  transform for ``N = p_1 p_2 ... p_t`` with butterflies of radix 2, radix 4
  and any odd prime [EQ-NUM-FFT-003], [EQ-NUM-FFT-004]. With every radix
  equal to 2 it is the radix-2 transform.
- :class:`BluesteinKernel`: the chirp identity that turns a transform of any
  length into one cyclic convolution of a longer, smooth length
  [EQ-NUM-FFT-005].
- :class:`RealEvenKernel`: a real signal of even length through one complex
  transform of half the length [EQ-NUM-FFT-006].
- :class:`RealFullKernel`: a real signal of odd length through the complex
  transform of the same length; it saves nothing and exists so that odd
  lengths are supported.

A kernel holds its tables (permutation, roots of unity, chirp) and nothing
else; it is immutable after construction and may be shared between threads.

References:
    [REF-COOLEY-TUKEY-1965], [REF-SINGLETON-1969], [REF-BLUESTEIN-1970],
    [REF-FRIGO-JOHNSON-2005], [REF-HIGHAM-2002].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from itertools import chain
from operator import mul
from typing import Protocol

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.numerics.transforms._roots import unit_root, unit_roots

_MINUS_I = complex(0.0, -1.0)
_ROW_TABLE_LIMIT = 128


class ComplexKernel(Protocol):
    """A forward complex transform of one fixed length.

    References:
        [EQ-NUM-FFT-001].

    """

    length: int

    @_equation("EQ-NUM-FFT-001")
    def run(self, data: list[complex]) -> list[complex]:
        """Return the forward sums of ``data``.

        Args:
            data: ``length`` complex samples.

        Returns:
            The ``length`` coefficients, unscaled.

        References:
            [EQ-NUM-FFT-001].

        """
        ...

    @_equation("EQ-NUM-FFT-009")
    def table_entries(self) -> int:
        """Return the number of table entries the kernel holds.

        Returns:
            A count of stored numbers.

        References:
            [EQ-NUM-FFT-009].

        """
        ...


class RealKernel(Protocol):
    """A forward and an unscaled inverse transform of one real length.

    References:
        [EQ-NUM-FFT-006].

    """

    length: int

    @_equation("EQ-NUM-FFT-006")
    def forward(self, data: list[float]) -> list[complex]:
        """Return bins ``0 .. length // 2`` of a real signal.

        Args:
            data: ``length`` real samples.

        Returns:
            The ``length // 2 + 1`` coefficients, unscaled.

        References:
            [EQ-NUM-FFT-006].

        """
        ...

    @_equation("EQ-NUM-FFT-006")
    def inverse_sum(self, spectrum: list[complex]) -> list[float]:
        """Return ``length`` times the real signal of a half spectrum.

        Args:
            spectrum: Bins ``0 .. length // 2``.

        Returns:
            ``sum_k X_k exp(+2 pi i k n / N)`` over the Hermitian extension.

        References:
            [EQ-NUM-FFT-006].

        """
        ...

    @_equation("EQ-NUM-FFT-009")
    def table_entries(self) -> int:
        """Return the number of table entries the kernel holds.

        Returns:
            A count of stored numbers.

        References:
            [EQ-NUM-FFT-009].

        """
        ...


# ------------------------------------------------------------- reference


class DirectKernel:
    """The defining sum with ``math.fsum`` summation [EQ-NUM-FFT-008].

    Each coefficient costs ``N`` table lookups with an exactly reduced
    index ``k n mod N`` and two ``math.fsum`` calls. The rounding error of
    a coefficient is that of the ``2 N`` (real input: ``N``) products and of
    the roots of unity; the additions contribute one final rounding.

    References:
        [EQ-NUM-FFT-001], [EQ-NUM-FFT-008], [REF-HIGHAM-2002],
        [REF-PYTHON-MATH].

    """

    __slots__ = ("_cosines", "_sines", "length")

    @_equation("EQ-NUM-FFT-002")
    def __init__(self, length: int) -> None:
        """Tabulate the ``N`` roots of unity.

        Args:
            length: Transform length ``N >= 1``.

        References:
            [EQ-NUM-FFT-002].

        """
        self.length = length
        roots = unit_roots(length, length)
        self._cosines = [root.real for root in roots]
        self._sines = [-root.imag for root in roots]

    @_equation("EQ-NUM-FFT-009")
    def table_entries(self) -> int:
        """Return the number of stored table entries.

        Returns:
            ``2 N``.

        References:
            [EQ-NUM-FFT-009].

        """
        return 2 * self.length

    @_equation("EQ-NUM-FFT-001")
    @_equation("EQ-NUM-FFT-008")
    def run(self, data: list[complex]) -> list[complex]:
        """Return the forward sums of ``data``.

        Args:
            data: ``N`` complex samples.

        Returns:
            ``X_k = sum_n x_n (cos t - i sin t)`` with ``t = 2 pi k n / N``,
            each component the ``math.fsum`` of rounded products.

        Equation:
            [EQ-NUM-FFT-008].

        References:
            [EQ-NUM-FFT-001], [EQ-NUM-FFT-008].

        """
        n = self.length
        real = [value.real for value in data]
        imag = [value.imag for value in data]
        is_real = not any(imag)
        minus_real = [-value for value in real]
        cosines, sines = self._cosines, self._sines
        out: list[complex] = []
        for k in range(n):
            if k == 0:
                out.append(complex(math.fsum(real), math.fsum(imag)))
                continue
            index = [i % n for i in range(0, k * n, k)]
            cos_row = [cosines[i] for i in index]
            sin_row = [sines[i] for i in index]
            if is_real:
                out.append(
                    complex(
                        math.fsum(map(mul, real, cos_row)),
                        math.fsum(map(mul, minus_real, sin_row)),
                    )
                )
                continue
            out.append(
                complex(
                    math.fsum(chain(map(mul, real, cos_row), map(mul, imag, sin_row))),
                    math.fsum(
                        chain(map(mul, imag, cos_row), map(mul, minus_real, sin_row))
                    ),
                )
            )
        return out


# ----------------------------------------------------------- butterflies


@_equation("EQ-NUM-FFT-004")
@_source("REF-COOLEY-TUKEY-1965", where=None, relation="background")
def _butterfly_two(parts: Sequence[list[complex]]) -> list[list[complex]]:
    """Return the radix-2 butterfly ``(a + b, a - b)`` of two lists.

    Args:
        parts: The two twisted sub-transforms.

    Returns:
        The two output lists.

    Equation:
        [EQ-NUM-FFT-004].

    References:
        [EQ-NUM-FFT-004], [REF-COOLEY-TUKEY-1965].

    """
    first, second = parts
    return [
        [a + b for a, b in zip(first, second, strict=True)],
        [a - b for a, b in zip(first, second, strict=True)],
    ]


@_equation("EQ-NUM-FFT-004")
@_source("REF-SINGLETON-1969", where=None, relation="background")
def _butterfly_four(parts: Sequence[list[complex]]) -> list[list[complex]]:
    """Return the radix-4 butterfly of four lists.

    With ``w = exp(-2 pi i / 4) = -i`` the outputs are
    ``(a + c) + (b + d)``, ``(a - c) - i (b - d)``, ``(a + c) - (b + d)``
    and ``(a - c) + i (b - d)``. The product by ``-i`` is exact.

    Args:
        parts: The four twisted sub-transforms.

    Returns:
        The four output lists.

    Equation:
        [EQ-NUM-FFT-004].

    References:
        [EQ-NUM-FFT-004], [REF-SINGLETON-1969].

    """
    first, second, third, fourth = parts
    even_sum = [a + c for a, c in zip(first, third, strict=True)]
    even_diff = [a - c for a, c in zip(first, third, strict=True)]
    odd_sum = [b + d for b, d in zip(second, fourth, strict=True)]
    odd_diff = [(b - d) * _MINUS_I for b, d in zip(second, fourth, strict=True)]
    return [
        [u + v for u, v in zip(even_sum, odd_sum, strict=True)],
        [u + v for u, v in zip(even_diff, odd_diff, strict=True)],
        [u - v for u, v in zip(even_sum, odd_sum, strict=True)],
        [u - v for u, v in zip(even_diff, odd_diff, strict=True)],
    ]


@_equation("EQ-NUM-FFT-004")
def _odd_rows(
    radix: int, output: int, roots: Sequence[complex]
) -> tuple[list[float], list[complex]]:
    """Return the cosine and sine rows of one output of an odd butterfly.

    Args:
        radix: Odd prime ``p``.
        output: Output index ``q`` with ``1 <= q <= (p - 1) / 2``.
        roots: The ``p`` roots ``exp(-2 pi i j / p)``.

    Returns:
        ``(c, s)`` with ``c_j = Re w^(q j)`` and ``s_j = i Im w^(q j)`` for
        ``j = 1 .. (p - 1) / 2``; the index ``q j`` is reduced modulo ``p``
        exactly.

    Equation:
        [EQ-NUM-FFT-004].

    References:
        [EQ-NUM-FFT-004].

    """
    picked = [roots[(output * j) % radix] for j in range(1, radix // 2 + 1)]
    return [root.real for root in picked], [complex(0.0, root.imag) for root in picked]


@_equation("EQ-NUM-FFT-004")
@_source("REF-SINGLETON-1969", where=None, relation="background")
@_source("REF-TEMPERTON-1983", where=None, relation="background")
def _butterfly_odd(
    parts: Sequence[list[complex]],
    roots: Sequence[complex],
    rows: Sequence[tuple[list[float], list[complex]]] | None,
) -> list[list[complex]]:
    """Return the butterfly of an odd prime radix in its symmetric form.

    With ``S_j = t_j + t_(p-j)`` and ``D_j = t_j - t_(p-j)`` the outputs are
    ``X_0 = t_0 + sum_j S_j`` and, for ``q = 1 .. (p - 1) / 2``,
    ``X_q = R_q + I_q`` and ``X_(p-q) = R_q - I_q`` with
    ``R_q = t_0 + sum_j Re(w^(q j)) S_j`` and
    ``I_q = sum_j i Im(w^(q j)) D_j``.

    Args:
        parts: The ``p`` twisted sub-transforms.
        roots: The ``p`` roots ``exp(-2 pi i j / p)``.
        rows: The tabulated rows of :func:`_odd_rows` for every ``q``, or
            ``None`` to form each row when it is needed.

    Returns:
        The ``p`` output lists.

    Equation:
        [EQ-NUM-FFT-004].

    References:
        [EQ-NUM-FFT-004], [REF-SINGLETON-1969], [REF-TEMPERTON-1983].

    """
    radix = len(parts)
    half = radix // 2
    first = parts[0]
    sums = [
        [a + b for a, b in zip(parts[j], parts[radix - j], strict=True)]
        for j in range(1, half + 1)
    ]
    diffs = [
        [a - b for a, b in zip(parts[j], parts[radix - j], strict=True)]
        for j in range(1, half + 1)
    ]
    sum_rows = list(zip(*sums, strict=True))
    diff_rows = list(zip(*diffs, strict=True))
    out: list[list[complex]] = [[] for _ in range(radix)]
    out[0] = [a + sum(row) for a, row in zip(first, sum_rows, strict=True)]
    for q in range(1, half + 1):
        cos_row, sin_row = (
            rows[q - 1] if rows is not None else _odd_rows(radix, q, roots)
        )
        even = [
            a + sum(map(mul, cos_row, row))
            for a, row in zip(first, sum_rows, strict=True)
        ]
        odd = [sum(map(mul, sin_row, row)) for row in diff_rows]
        out[q] = [u + v for u, v in zip(even, odd, strict=True)]
        out[radix - q] = [u - v for u, v in zip(even, odd, strict=True)]
    return out


# ------------------------------------------------------------ mixed radix


class _Stage:
    """One decimation-in-time stage: radix, block geometry and its tables.

    References:
        [EQ-NUM-FFT-003].

    """

    __slots__ = ("radix", "roots", "rows", "span", "twiddles")

    @_equation("EQ-NUM-FFT-003")
    @_equation("EQ-NUM-FFT-002")
    def __init__(self, radix: int, span: int) -> None:
        """Tabulate the twiddle factors and butterfly constants of a stage.

        Args:
            radix: The radix ``p`` of the stage (2, 4 or an odd prime).
            span: Length ``h`` of the sub-transforms the stage combines.

        References:
            [EQ-NUM-FFT-003], [EQ-NUM-FFT-002].

        """
        self.radix = radix
        self.span = span
        block = radix * span
        self.twiddles = [unit_roots(block, span, step=r) for r in range(1, radix)]
        self.roots: list[complex] = []
        self.rows: list[tuple[list[float], list[complex]]] | None = None
        if radix not in (2, 4):
            self.roots = unit_roots(radix, radix)
            if radix <= _ROW_TABLE_LIMIT:
                self.rows = [
                    _odd_rows(radix, q, self.roots) for q in range(1, radix // 2 + 1)
                ]

    @_equation("EQ-NUM-FFT-004")
    def butterfly(self, parts: Sequence[list[complex]]) -> list[list[complex]]:
        """Apply the butterfly of this stage's radix.

        Args:
            parts: The ``p`` twisted sub-transforms.

        Returns:
            The ``p`` output lists.

        References:
            [EQ-NUM-FFT-004].

        """
        if self.radix == 2:
            return _butterfly_two(parts)
        if self.radix == 4:
            return _butterfly_four(parts)
        return _butterfly_odd(parts, self.roots, self.rows)

    @_equation("EQ-NUM-FFT-009")
    def entries(self) -> int:
        """Return the number of stored table entries.

        Returns:
            Twiddle factors, roots and tabulated rows.

        References:
            [EQ-NUM-FFT-009].

        """
        rows = 0 if self.rows is None else 2 * len(self.rows) * (self.radix // 2)
        return (self.radix - 1) * self.span + len(self.roots) + rows


class MixedRadixKernel:
    """Iterative decimation-in-time transform for ``N = p_1 p_2 ... p_t``.

    The input is first placed in digit-reversed order, so that stage ``s``
    finds the ``p_s`` sub-transforms of length ``h = p_1 ... p_(s-1)`` it
    combines next to each other [EQ-NUM-FFT-003]. A stage multiplies
    sub-transform ``r`` by ``exp(-2 pi i r k / (p_s h))`` and applies the
    radix-``p_s`` butterfly [EQ-NUM-FFT-004].

    Each stage is carried out by whole-list operations, either across the
    blocks (one pass per position ``k`` while there are more blocks than
    positions) or within each block (one pass per block afterwards), so the
    interpreter executes ``O(sqrt(N))`` statements per stage instead of
    ``O(N)``. The two orders perform the same arithmetic on the same
    operands; the result does not depend on which is used.

    References:
        [EQ-NUM-FFT-003], [EQ-NUM-FFT-004], [REF-COOLEY-TUKEY-1965],
        [REF-SINGLETON-1969], [REF-TEMPERTON-1983].

    """

    __slots__ = ("_order", "_stages", "length", "radices")

    @_equation("EQ-NUM-FFT-003")
    def __init__(self, length: int, radices: Sequence[int]) -> None:
        """Build the digit-reversal order and the stage tables.

        Args:
            length: Transform length ``N >= 1``.
            radices: Stage radices in execution order; each is 2, 4 or an
                odd prime and their product is ``N``.

        Raises:
            ValueError: If the product of the radices is not ``length`` or a
                radix is not 2, 4 or odd and at least 3.

        References:
            [EQ-NUM-FFT-003].

        """
        if math.prod(radices) != length:
            raise ValueError("the product of the radices must equal the length")
        if any(p not in (2, 4) and (p < 3 or p % 2 == 0) for p in radices):
            raise ValueError("a radix must be 2, 4 or an odd number of at least 3")
        self.length = length
        self.radices = tuple(radices)
        order = [0]
        stages: list[_Stage] = []
        span = 1
        for radix in self.radices:
            order = [radix * i + r for r in range(radix) for i in order]
            stages.append(_Stage(radix, span))
            span *= radix
        self._order = order
        self._stages = stages

    @_equation("EQ-NUM-FFT-009")
    def table_entries(self) -> int:
        """Return the number of stored table entries.

        Returns:
            The permutation plus the tables of every stage.

        References:
            [EQ-NUM-FFT-009].

        """
        return self.length + sum(stage.entries() for stage in self._stages)

    @_equation("EQ-NUM-FFT-001")
    @_equation("EQ-NUM-FFT-003")
    def run(self, data: list[complex]) -> list[complex]:
        """Return the forward sums of ``data``.

        Args:
            data: ``N`` complex samples.

        Returns:
            The ``N`` coefficients, unscaled.

        Equation:
            [EQ-NUM-FFT-003].

        References:
            [EQ-NUM-FFT-001], [EQ-NUM-FFT-003].

        """
        n = self.length
        out = [data[i] for i in self._order]
        for stage in self._stages:
            radix, span = stage.radix, stage.span
            block = radix * span
            twiddles = stage.twiddles
            if span <= n // block:
                for k in range(span):
                    parts = [out[k + r * span :: block] for r in range(radix)]
                    if k:
                        for r in range(1, radix):
                            factor = twiddles[r - 1][k]
                            parts[r] = [factor * value for value in parts[r]]
                    for r, values in enumerate(stage.butterfly(parts)):
                        out[k + r * span :: block] = values
                continue
            for start in range(0, n, block):
                parts = [out[start : start + span]]
                for r in range(1, radix):
                    low = start + r * span
                    parts.append(
                        [
                            factor * value
                            for factor, value in zip(
                                twiddles[r - 1], out[low : low + span], strict=True
                            )
                        ]
                    )
                out[start : start + block] = list(
                    chain.from_iterable(stage.butterfly(parts))
                )
        return out


# -------------------------------------------------------------- Bluestein


class BluesteinKernel:
    """A transform of any length as one cyclic convolution [EQ-NUM-FFT-005].

    With the chirp ``c_n = exp(-pi i n^2 / N)`` the identity
    ``k n = (k^2 + n^2 - (k - n)^2) / 2`` gives
    ``X_k = c_k sum_n (x_n c_n) conj(c_(k-n))``. The sum is a convolution of
    two sequences of length ``N`` and ``2 N - 1``; it is evaluated as a
    cyclic convolution of a length ``M >= 2 N - 1`` chosen for the inner
    transform. The zero padding belongs to the convolution, not to the
    signal: the result is the transform of the ``N`` given samples.

    The chirp index ``n^2`` is reduced modulo ``2 N`` in integer arithmetic,
    so its phase is as accurate at ``n = N - 1`` as at ``n = 1``.

    References:
        [EQ-NUM-FFT-005], [REF-BLUESTEIN-1970],
        [REF-RABINER-SCHAFER-RADER-1969].

    """

    __slots__ = ("_chirp", "_inner", "_kernel", "convolution_length", "length")

    @_equation("EQ-NUM-FFT-005")
    def __init__(self, length: int, inner: ComplexKernel) -> None:
        """Tabulate the chirp and the transform of its conjugate.

        Args:
            length: Transform length ``N >= 1``.
            inner: A kernel of length ``M >= 2 N - 1``.

        Raises:
            ValueError: If the inner length is smaller than ``2 N - 1``.

        References:
            [EQ-NUM-FFT-005].

        """
        size = inner.length
        if size < 2 * length - 1:
            raise ValueError("the convolution length must be at least 2 N - 1")
        self.length = length
        self.convolution_length = size
        self._inner = inner
        chirp = [unit_root((j * j) % (2 * length), 2 * length) for j in range(length)]
        wrapped = [0j] * size
        for j, value in enumerate(chirp):
            wrapped[j] = value.conjugate()
            wrapped[(size - j) % size] = value.conjugate()
        self._chirp = chirp
        self._kernel = [value / size for value in inner.run(wrapped)]

    @_equation("EQ-NUM-FFT-009")
    def table_entries(self) -> int:
        """Return the number of stored table entries.

        Returns:
            The chirp, the transformed kernel and the inner tables.

        References:
            [EQ-NUM-FFT-009].

        """
        return self.length + self.convolution_length + self._inner.table_entries()

    @_equation("EQ-NUM-FFT-001")
    @_equation("EQ-NUM-FFT-005")
    def run(self, data: list[complex]) -> list[complex]:
        """Return the forward sums of ``data``.

        Args:
            data: ``N`` complex samples.

        Returns:
            The ``N`` coefficients, unscaled.

        Equation:
            [EQ-NUM-FFT-005].

        References:
            [EQ-NUM-FFT-001], [EQ-NUM-FFT-005].

        """
        n, size = self.length, self.convolution_length
        chirp, inner = self._chirp, self._inner
        padded = [x * c for x, c in zip(data, chirp, strict=True)] + [0j] * (size - n)
        product = [a * b for a, b in zip(inner.run(padded), self._kernel, strict=True)]
        # The inverse transform of length M is the forward one read backwards.
        back = inner.run(product)
        convolution = [back[0]] + back[: size - n : -1]
        return [c * v for c, v in zip(chirp, convolution, strict=True)]


# ------------------------------------------------------------ real input


class RealEvenKernel:
    """A real signal of even length ``N`` by a complex transform of ``N / 2``.

    The samples are packed as ``z_n = x_(2n) + i x_(2n+1)``. With ``Z`` the
    transform of ``z`` and ``H = N / 2``, the transforms ``E`` and ``O`` of
    the even and odd samples are ``(Z_k + conj Z_(H-k)) / 2`` and
    ``(Z_k - conj Z_(H-k)) / (2 i)``, and ``X_k = E_k + w^k O_k`` with
    ``w = exp(-2 pi i / N)`` [EQ-NUM-FFT-006]. Bins ``0`` and ``N / 2`` are
    formed from the real and imaginary parts of ``Z_0`` and are exactly real.

    References:
        [EQ-NUM-FFT-006]. The packing is derived there.

    """

    __slots__ = ("_inner", "_post", "_pre", "length")

    @_equation("EQ-NUM-FFT-006")
    def __init__(self, length: int, inner: ComplexKernel) -> None:
        """Tabulate the half-turn roots used before and after the transform.

        Args:
            length: Even transform length ``N >= 2``.
            inner: A complex kernel of length ``N / 2``.

        Raises:
            ValueError: If ``length`` is odd or the inner length is not
                ``length / 2``.

        References:
            [EQ-NUM-FFT-006].

        """
        if length % 2 or inner.length != length // 2:
            raise ValueError("the inner kernel must have half of an even length")
        self.length = length
        self._inner = inner
        roots = unit_roots(length, length // 2)
        self._post = [complex(0.0, -0.5) * root for root in roots]
        self._pre = [_MINUS_I * root for root in roots]

    @_equation("EQ-NUM-FFT-009")
    def table_entries(self) -> int:
        """Return the number of stored table entries.

        Returns:
            The two root tables and the inner tables.

        References:
            [EQ-NUM-FFT-009].

        """
        return self.length + self._inner.table_entries()

    @_equation("EQ-NUM-FFT-006")
    def forward(self, data: list[float]) -> list[complex]:
        """Return bins ``0 .. N / 2`` of a real signal.

        Args:
            data: ``N`` real samples.

        Returns:
            The ``N / 2 + 1`` coefficients, unscaled; the first and the last
            have a zero imaginary part.

        Equation:
            [EQ-NUM-FFT-006].

        References:
            [EQ-NUM-FFT-006].

        """
        packed = list(map(complex, data[0::2], data[1::2]))
        spectrum = self._inner.run(packed)
        mirrored = [spectrum[0]] + spectrum[:0:-1]
        out = [
            0.5 * (a + b.conjugate()) + v * (a - b.conjugate())
            for a, b, v in zip(spectrum, mirrored, self._post, strict=True)
        ]
        zero = spectrum[0]
        out[0] = complex(zero.real + zero.imag, 0.0)
        out.append(complex(zero.real - zero.imag, 0.0))
        return out

    @_equation("EQ-NUM-FFT-006")
    def inverse_sum(self, spectrum: list[complex]) -> list[float]:
        """Return ``N`` times the real signal whose half spectrum is given.

        With ``a_k = conj X_k`` and ``b_k = X_(H-k)`` the conjugate of twice
        the packed spectrum is ``(a_k + b_k) - i w^k (a_k - b_k)``; its
        forward transform has real part ``N x_(2n)`` and imaginary part
        ``-N x_(2n+1)``.

        Args:
            spectrum: Bins ``0 .. N / 2``; the first and the last must be
                real, which the caller has checked.

        Returns:
            ``N x_n`` for ``n = 0 .. N - 1``.

        Equation:
            [EQ-NUM-FFT-006].

        References:
            [EQ-NUM-FFT-006].

        """
        half = self.length // 2
        conjugated = [value.conjugate() for value in spectrum[:half]]
        mirrored = spectrum[half:0:-1]
        packed = [
            (a + b) + v * (a - b)
            for a, b, v in zip(conjugated, mirrored, self._pre, strict=True)
        ]
        transformed = self._inner.run(packed)
        out = [0.0] * self.length
        out[0::2] = [value.real for value in transformed]
        out[1::2] = [-value.imag for value in transformed]
        return out


class RealFullKernel:
    """A real signal of odd length by the complex transform of that length.

    No arithmetic is saved: the full complex transform is computed and the
    bins ``0 .. (N - 1) / 2`` are returned; the inverse extends the half
    spectrum by Hermitian symmetry ``X_(N-k) = conj X_k``.

    References:
        [EQ-NUM-FFT-006].

    """

    __slots__ = ("_inner", "length")

    @_equation("EQ-NUM-FFT-006")
    def __init__(self, inner: ComplexKernel) -> None:
        """Store the complex kernel of the same length.

        Args:
            inner: A complex kernel of the odd transform length.

        Raises:
            ValueError: If the length is even.

        References:
            [EQ-NUM-FFT-006].

        """
        if inner.length % 2 == 0:
            raise ValueError("the full-length real kernel is for odd lengths")
        self.length = inner.length
        self._inner = inner

    @_equation("EQ-NUM-FFT-009")
    def table_entries(self) -> int:
        """Return the number of stored table entries.

        Returns:
            The inner tables.

        References:
            [EQ-NUM-FFT-009].

        """
        return self._inner.table_entries()

    @_equation("EQ-NUM-FFT-006")
    def forward(self, data: list[float]) -> list[complex]:
        """Return bins ``0 .. (N - 1) / 2`` of a real signal.

        Args:
            data: ``N`` real samples.

        Returns:
            The ``(N + 1) / 2`` coefficients, unscaled. Bin 0 is the sum of
            real numbers; its imaginary part is set to zero.

        Equation:
            [EQ-NUM-FFT-006].

        References:
            [EQ-NUM-FFT-006].

        """
        out = self._inner.run(list(map(complex, data)))[: self.length // 2 + 1]
        out[0] = complex(out[0].real, 0.0)
        return out

    @_equation("EQ-NUM-FFT-006")
    def inverse_sum(self, spectrum: list[complex]) -> list[float]:
        """Return ``N`` times the real signal whose half spectrum is given.

        The sum ``sum_k F_k exp(+2 pi i k n / N)`` over the Hermitian
        extension ``F`` is the conjugate of the forward transform of
        ``conj F``, and its real part is that of the forward transform.

        Args:
            spectrum: Bins ``0 .. (N - 1) / 2``.

        Returns:
            ``N x_n`` for ``n = 0 .. N - 1``.

        Equation:
            [EQ-NUM-FFT-006].

        References:
            [EQ-NUM-FFT-006].

        """
        full = [value.conjugate() for value in spectrum] + spectrum[:0:-1]
        return [value.real for value in self._inner.run(full)]
