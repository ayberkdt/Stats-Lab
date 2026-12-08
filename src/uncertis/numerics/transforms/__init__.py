"""Discrete Fourier transforms, convolutions and structured operators (experimental).

A fast transform for every length, prime lengths included, with a stated
convention, a direct reference, a real-input transform and plans that keep
their tables; on top of it, convolutions and correlations of finite
sequences and the matrices that a transform multiplies fast: circulant and
Toeplitz. Standard library only; ``numpy.fft`` is an optional backend.

Main entry points:
    ``fft``, ``ifft``: complex transform and its inverse for a signal of any
        length, ``O(N log N)`` whatever the factors of ``N``.
    ``rfft``, ``irfft``: the non-negative-frequency half of the transform of
        a real signal and its inverse; ``irfft`` takes the signal length.
    ``plan_fft``, ``plan_rfft``: build a ``TransformPlan`` or a
        ``RealTransformPlan`` once and run it on many signals of one length;
        the plan reports the algorithm that runs.
    ``plan_cache_info``, ``clear_plan_cache``: the bounded cache behind the
        four function-style calls.
    ``convolve``, ``circular_convolve``: linear convolution (``"full"``,
        ``"same"``, ``"valid"``) and circular convolution, by the direct sum,
        one transform or blocks; ``plan_convolution`` and
        ``circular_method`` report the route before anything is computed.
    ``cross_correlation``, ``autocorrelation``, ``cross_covariance``,
        ``autocovariance``: lagged product sums with a stated lag
        convention and four normalizations; ``correlation_lags`` returns the
        lag of every item and ``correlation_method`` the route.
    ``CirculantOperator``, ``ToeplitzOperator``: matrix-free operators of
        :mod:`uncertis.numerics.linalg` with ``O(n)`` storage; the circulant
        one also has eigenvalues, a solve and an inverse.
    ``strang_circulant``, ``chan_circulant``: circulant approximations of a
        square Toeplitz operator, whose inverses are preconditioners.
    ``CirculantCovariance``: a covariance factor for a stationary process
        on a ring (whitening, sampling, quadratic form, log-determinant).

Assumptions:
    Samples are finite binary64 numbers at a uniform interval. The transform
    is the finite sum of [EQ-NUM-FFT-001] over exactly the samples given: no
    window, no detrending and no zero padding are applied. Bin ``k`` of a
    length-``N`` transform is at ``k / N`` cycles per sample.

Common pitfalls:
    - ``norm`` must be the same in a forward call and in the inverse call
      that undoes it; ``fft(x, norm="ortho")`` followed by a default ``ifft``
      returns ``x / sqrt(N)``.
    - A round trip ``ifft(fft(x)) == x`` and Parseval's identity both hold for
      a transform with a wrong sign or a permuted frequency axis; neither
      shows that a coefficient is right. Compare with ``method="direct"``.
    - ``irfft`` needs the signal length: 5 bins belong to a signal of length
      8 or 9. It refuses a bin 0 (and, for an even length, a last bin) with a
      non-zero imaginary part instead of dropping it.
    - ``rfft`` saves about half of the work only for even lengths; an odd
      length costs a full complex transform.
    - ``method="direct"`` costs ``N^2`` operations; it is the reference, not
      the default.
    - A coefficient larger than the largest binary64 number raises
      ``OverflowError``; ``inf`` is never returned.
    - The transform of irregularly sampled data is not this transform.
    - A convolution by transforms carries an error of the order of the unit
      roundoff times the product of the two Euclidean norms in every output,
      whatever the size of that output; ``method="direct"`` bounds each
      output by its own products. Integer input does not give integer output
      by a transform route.
    - ``cross_correlation(x, y)`` puts the lag on ``x``: when ``x`` is ``y``
      delayed by ``d`` samples the peak is at lag ``+d``. Read the lag of an
      item from ``correlation_lags`` instead of counting positions.
    - An autocorrelation by a transform needs a padded length of at least
      ``n + max_lag``; the functions here choose it, a hand-written
      ``ifft(abs(fft(x))**2)`` of length ``n`` returns the circular sequence.
    - The transform diagonalizes circulant matrices only. A Toeplitz matrix
      has no eigenvalues by a transform; ``ToeplitzOperator`` offers
      products, and a solve is an iteration whose cost is the number of
      products it needs, to be read from the solver's report.
    - ``CirculantCovariance`` refuses a matrix that is not positive definite
      to working precision and adds nothing to its diagonal. The covariance
      of a process on an interval is Toeplitz, not circulant.

Guide: docs/prerequisites/fourier-transforms.md

References:
    [REF-COOLEY-TUKEY-1965] (the fast transform for composite lengths),
    [REF-BLUESTEIN-1970] (any length by a convolution),
    [REF-SINGLETON-1969] and [REF-TEMPERTON-1983] (mixed radices),
    [REF-FRIGO-JOHNSON-2005] (planning), [REF-SCHATZMAN-1996] (accuracy and
    the roots of unity), [REF-HIGHAM-2002] (rounding error analysis),
    [REF-STOCKHAM-1966] (convolution and correlation by transforms),
    [REF-STRANG-1986], [REF-CHAN-1988] and [REF-CHAN-NG-1996] (circulant
    approximations of Toeplitz matrices).

"""

from __future__ import annotations

from uncertis.numerics.transforms.circulant import (
    CirculantCovariance,
    CirculantOperator,
)
from uncertis.numerics.transforms.convolution import (
    CIRCULAR_METHODS,
    CONVOLUTION_METHODS,
    CONVOLUTION_MODES,
    ConvolutionPlan,
    circular_convolve,
    circular_method,
    convolve,
    plan_convolution,
)
from uncertis.numerics.transforms.correlation import (
    CORRELATION_METHODS,
    CORRELATION_NORMALIZATIONS,
    autocorrelation,
    autocovariance,
    correlation_lags,
    correlation_method,
    cross_correlation,
    cross_covariance,
)
from uncertis.numerics.transforms.fourier import fft, ifft, irfft, rfft
from uncertis.numerics.transforms.planning import (
    ACCURACIES,
    BACKENDS,
    METHODS,
    NORMS,
    PlanCacheInfo,
    RealTransformPlan,
    TransformPlan,
    clear_plan_cache,
    plan_cache_info,
    plan_fft,
    plan_rfft,
)
from uncertis.numerics.transforms.toeplitz import (
    ToeplitzOperator,
    chan_circulant,
    strang_circulant,
)

__all__ = [
    "ACCURACIES",
    "BACKENDS",
    "CIRCULAR_METHODS",
    "CONVOLUTION_METHODS",
    "CONVOLUTION_MODES",
    "CORRELATION_METHODS",
    "CORRELATION_NORMALIZATIONS",
    "METHODS",
    "NORMS",
    "CirculantCovariance",
    "CirculantOperator",
    "ConvolutionPlan",
    "PlanCacheInfo",
    "RealTransformPlan",
    "ToeplitzOperator",
    "TransformPlan",
    "autocorrelation",
    "autocovariance",
    "chan_circulant",
    "circular_convolve",
    "circular_method",
    "clear_plan_cache",
    "convolve",
    "correlation_lags",
    "correlation_method",
    "cross_correlation",
    "cross_covariance",
    "fft",
    "ifft",
    "irfft",
    "plan_cache_info",
    "plan_convolution",
    "plan_fft",
    "plan_rfft",
    "rfft",
    "strang_circulant",
]
