"""Optional NumPy kernels: the same sums, computed by ``numpy.fft``.

NumPy is imported when a kernel is constructed, never when this module is
imported, so the package works without it. The kernels take and return
built-in lists; arrays do not cross the boundary. Validation, scaling and
the scale factor stay in :mod:`uncertis.numerics.transforms.planning`.

References:
    [REF-NUMPY-FFT], [REF-HARRIS-ETAL-2020], [REF-POCKETFFT].

"""

from __future__ import annotations

import importlib
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source

_NUMPY_HINT = (
    "the 'numpy' transform backend requires NumPy; install it with "
    "'pip install uncertis[numerics]' or keep the default 'python' backend"
)


@_source("REF-HARRIS-ETAL-2020", where=None, relation="background")
def _numpy() -> Any:
    """Import NumPy or explain how to get it.

    Returns:
        The ``numpy`` module.

    Raises:
        ImportError: If NumPy is not installed.

    References:
        [REF-HARRIS-ETAL-2020]. No equation is evaluated.

    """
    try:
        return importlib.import_module("numpy")
    except ImportError as error:
        raise ImportError(_NUMPY_HINT) from error


class NumpyComplexKernel:
    """The forward complex sum by ``numpy.fft.fft``.

    References:
        [EQ-NUM-FFT-001], [REF-NUMPY-FFT].

    """

    __slots__ = ("_numpy", "length")

    @_source("REF-NUMPY-FFT", where=None, relation="background")
    def __init__(self, length: int) -> None:
        """Import NumPy and store the length.

        Args:
            length: Transform length ``N >= 1``.

        Raises:
            ImportError: If NumPy is not installed.

        References:
            [REF-NUMPY-FFT]. No equation is evaluated.

        """
        self._numpy = _numpy()
        self.length = length

    @_equation("EQ-NUM-FFT-009")
    def table_entries(self) -> int:
        """Return the number of table entries held here.

        Returns:
            Zero; NumPy keeps its own tables.

        References:
            [EQ-NUM-FFT-009]. No equation is evaluated.

        """
        return 0

    @_equation("EQ-NUM-FFT-001")
    @_source(
        "REF-NUMPY-FFT",
        where='Section "Implementation details"',
        review="locator_checked",
        relation="background",
        note="Locator read in the archived open-access copy (numpy.org).",
    )
    def run(self, data: list[complex]) -> list[complex]:
        """Return the forward sums of ``data``.

        Args:
            data: ``N`` complex samples.

        Returns:
            The ``N`` coefficients, unscaled.

        Equation:
            [EQ-NUM-FFT-001].

        References:
            [EQ-NUM-FFT-001], [REF-NUMPY-FFT, Section "Implementation details"].

        """
        numpy = self._numpy
        array = numpy.asarray(data, dtype=numpy.complex128)
        result: list[complex] = numpy.fft.fft(array).tolist()
        return result


class NumpyRealKernel:
    """The real-input sums by ``numpy.fft.rfft`` and ``numpy.fft.irfft``.

    References:
        [EQ-NUM-FFT-006], [REF-NUMPY-FFT].

    """

    __slots__ = ("_numpy", "length")

    @_source("REF-NUMPY-FFT", where=None, relation="background")
    def __init__(self, length: int) -> None:
        """Import NumPy and store the length.

        Args:
            length: Signal length ``N >= 1``.

        Raises:
            ImportError: If NumPy is not installed.

        References:
            [REF-NUMPY-FFT]. No equation is evaluated.

        """
        self._numpy = _numpy()
        self.length = length

    @_equation("EQ-NUM-FFT-009")
    def table_entries(self) -> int:
        """Return the number of table entries held here.

        Returns:
            Zero; NumPy keeps its own tables.

        References:
            [EQ-NUM-FFT-009]. No equation is evaluated.

        """
        return 0

    @_equation("EQ-NUM-FFT-006")
    @_source(
        "REF-NUMPY-FFT",
        where='Section "Real and Hermitian transforms"',
        review="locator_checked",
        relation="background",
        note="Locator read in the archived open-access copy (numpy.org).",
    )
    def forward(self, data: list[float]) -> list[complex]:
        """Return bins ``0 .. N // 2`` of a real signal.

        Args:
            data: ``N`` real samples.

        Returns:
            The ``N // 2 + 1`` coefficients, unscaled; the imaginary parts
            of bin 0 and, for even ``N``, of bin ``N / 2`` are set to zero.

        Equation:
            [EQ-NUM-FFT-006].

        References:
            [EQ-NUM-FFT-006], [REF-NUMPY-FFT, Section "Real and Hermitian transforms"].

        """
        numpy = self._numpy
        array = numpy.asarray(data, dtype=numpy.float64)
        out: list[complex] = numpy.fft.rfft(array).tolist()
        out[0] = complex(out[0].real, 0.0)
        if self.length % 2 == 0:
            out[-1] = complex(out[-1].real, 0.0)
        return out

    @_equation("EQ-NUM-FFT-006")
    @_source(
        "REF-NUMPY-FFT",
        where='Section "Normalization"',
        review="locator_checked",
        relation="background",
        note="Locator read in the archived open-access copy (numpy.org).",
    )
    def inverse_sum(self, spectrum: list[complex]) -> list[float]:
        """Return ``N`` times the real signal whose half spectrum is given.

        Args:
            spectrum: Bins ``0 .. N // 2``.

        Returns:
            ``N x_n`` for ``n = 0 .. N - 1``.

        Equation:
            [EQ-NUM-FFT-006].

        References:
            [EQ-NUM-FFT-006], [REF-NUMPY-FFT, Section "Normalization"].

        """
        numpy = self._numpy
        array = numpy.asarray(spectrum, dtype=numpy.complex128)
        result: list[float] = numpy.fft.irfft(
            array, n=self.length, norm="forward"
        ).tolist()
        return result
