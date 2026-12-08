"""Discrete Fourier transforms of any length (experimental).

A fast transform for every length, prime lengths included, with a stated
convention, a direct reference, a real-input transform and plans that keep
their tables. Standard library only; ``numpy.fft`` is an optional backend.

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

Guide: docs/prerequisites/fourier-transforms.md

References:
    [REF-COOLEY-TUKEY-1965] (the fast transform for composite lengths),
    [REF-BLUESTEIN-1970] (any length by a convolution),
    [REF-SINGLETON-1969] and [REF-TEMPERTON-1983] (mixed radices),
    [REF-FRIGO-JOHNSON-2005] (planning), [REF-SCHATZMAN-1996] (accuracy and
    the roots of unity), [REF-HIGHAM-2002] (rounding error analysis).

"""

from __future__ import annotations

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

__all__ = [
    "ACCURACIES",
    "BACKENDS",
    "METHODS",
    "NORMS",
    "PlanCacheInfo",
    "RealTransformPlan",
    "TransformPlan",
    "clear_plan_cache",
    "fft",
    "ifft",
    "irfft",
    "plan_cache_info",
    "plan_fft",
    "plan_rfft",
    "rfft",
]
