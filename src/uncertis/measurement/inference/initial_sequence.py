"""Initial sequence estimators of the asymptotic variance and thinning by them.

For a stationary reversible Markov chain with lag-``k`` autocovariances
``gamma_k`` the asymptotic variance of the sample mean is
``sigma^2 = gamma_0 + 2 sum_(k >= 1) gamma_k`` (Geyer, Section 1.8.2,
Equation 1.9). The pair sums ``Gamma_k = gamma_(2k) + gamma_(2k+1)``
(Equation 1.18) are positive, decreasing and convex in ``k`` for a reversible
chain (Geyer 1992, Theorem 3.1, as quoted in Section 1.10.2), and the three
initial sequence estimators use these properties on the empirical pair sums
``Gamma^_k`` built from the autocovariances ``gamma^_k`` of Equation 1.10
(divisor ``n``) [EQ-MEAS-FUS-050].

What the chapter prints and what is derived here.

* The convex estimator is printed in Section 1.10.2, page 16: ``Gamma^_k``,
  the largest index ``m`` with ``Gamma^_k > 0`` for ``k = 0 .. m``,
  ``Gamma^_(m+1) = 0``, ``Gamma~`` the greatest convex minorant of
  ``Gamma^`` on ``0 .. m + 1``, and
  ``sigma^2_conv = -gamma^_0 + 2 sum_(k=0..m) Gamma~_k`` (Equation 1.19).
* The chapter names the initial positive and the initial monotone sequence
  estimators and does not print them. They are defined here by the same
  recipe with the stated property: positive keeps ``Gamma^_k`` itself over
  ``0 .. m``, monotone replaces it by the running minimum
  ``min(Gamma^_0 .. Gamma^_k)``, and both use the same formula
  ``-gamma^_0 + 2 sum Gamma_k`` (derived here; the sum of the pair sums over
  all ``k`` is ``gamma_0 + 2 sum gamma_k``, so the formula is Equation 1.9).
* Ordering (derived here). ``Gamma~`` is a convex minorant of ``Gamma^`` on
  ``0 .. m + 1`` with end value 0; the constant 0 is also a convex minorant,
  so ``Gamma~ >= 0``, hence ``Gamma~_(m+1) = 0`` is its minimum, a convex
  function with its minimum at the right end is non-increasing, so
  ``Gamma~_k <= Gamma~_j <= Gamma^_j`` for ``j <= k`` and
  ``Gamma~_k <= min(Gamma^_0 .. Gamma^_k)``. Therefore
  ``sigma_conv <= sigma_mono <= sigma_pos`` on every chain.
* The pair sums need lags up to ``2 k + 1 <= n - 1``; when the lags run out
  before a non-positive pair sum, the sequence ends there and ``m`` is the
  last available index.
* The effective sample size is ``N_eff = n gamma^_0 / sigma^2`` (the ratio of
  the variance of one draw to the asymptotic variance per draw; a standard
  definition used here).

Thinning. :func:`initial_sequence_thinning_rule` is the thinning step of the
existing rule of Talts et al. (``stride = max(1, round(N / N_eff))`` with the
smallest ``N_eff`` over 19 quantile indicators) with the ``N_eff`` taken from
one of the three estimators above, so the truncation of the autocovariance
sum is Geyer's; :func:`initial_sequence_thinned_sampler` wraps a chain
sampler in the same way as
:func:`uncertis.measurement.inference.sbc_thinning.thinned_posterior_sampler`, which is
not changed. Because the estimators are overestimates, ``N_eff`` is
underestimated and the step is on the safe side. An antithetic chain
(``N_eff > N``) gets step 1 here, without the first thinning by 2.

Not provided: batch-means preprocessing (Section 1.10.3), the estimators for
non-reversible chains (the properties are not guaranteed), and an estimator
for several chains at once.

References:
    [EQ-MEAS-FUS-050], [EQ-MEAS-FUS-051], [REF-GEYER-2011-MCMC-HANDBOOK-CH1].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core.random_streams import RandomStream
from uncertis.measurement.inference.sbc_thinning import ThinningRule, thin_chain

__all__ = [
    "InitialSequence",
    "greatest_convex_minorant",
    "initial_sequence_estimates",
    "initial_sequence_thinned_sampler",
    "initial_sequence_thinning_rule",
]

_METHODS = ("positive", "monotone", "convex")


@dataclass(frozen=True)
class InitialSequence:
    """The three initial sequence estimates for one scalar chain.

    Attributes:
        length: Chain length ``n``.
        gamma0: Empirical variance ``gamma^_0`` (divisor ``n``).
        pair_sums: ``Gamma^_0 .. Gamma^_m``, all positive.
        monotone_sums: Running minimum of ``pair_sums``.
        convex_sums: ``Gamma~_0 .. Gamma~_m``, the greatest convex minorant
            of ``Gamma^`` on ``0 .. m + 1`` with end value 0.
        variance_positive: ``-gamma^_0 + 2 sum pair_sums``.
        variance_monotone: ``-gamma^_0 + 2 sum monotone_sums``.
        variance_convex: ``-gamma^_0 + 2 sum convex_sums`` (Equation 1.19).

    References:
        [EQ-MEAS-FUS-050].

    """

    length: int
    gamma0: float
    pair_sums: tuple[float, ...]
    monotone_sums: tuple[float, ...]
    convex_sums: tuple[float, ...]
    variance_positive: float
    variance_monotone: float
    variance_convex: float

    @_equation("EQ-MEAS-FUS-050")
    def variance(self, method: str) -> float:
        """Return the asymptotic variance estimate of one method.

        Args:
            method: ``"positive"``, ``"monotone"`` or ``"convex"``.

        Returns:
            The estimate.

        Raises:
            ValueError: If ``method`` is not one of the three names.

        References:
            [EQ-MEAS-FUS-050]. No mathematical equation is evaluated.

        """
        if method not in _METHODS:
            raise ValueError(f"method must be one of {_METHODS}")
        return {
            "positive": self.variance_positive,
            "monotone": self.variance_monotone,
            "convex": self.variance_convex,
        }[method]

    @_equation("EQ-MEAS-FUS-050")
    @_source(
        "REF-GEYER-2011-MCMC-HANDBOOK-CH1",
        where="Section 1.8.2",
        relation="background",
    )
    def effective_size(self, method: str = "convex") -> float:
        """Return ``n gamma^_0 / sigma^2`` for one method.

        Args:
            method: ``"positive"``, ``"monotone"`` or ``"convex"``.

        Returns:
            The effective sample size.

        Raises:
            ValueError: If ``method`` is not one of the three names.

        Equation:
            [EQ-MEAS-FUS-050].

        References:
            [REF-GEYER-2011-MCMC-HANDBOOK-CH1, Section 1.8.2].

        """
        return self.length * self.gamma0 / self.variance(method)


@_equation("EQ-MEAS-FUS-050")
@_source(
    "REF-GEYER-2011-MCMC-HANDBOOK-CH1",
    where="Section 1.10.2, p. 16",
    relation="background",
)
@_scientific_method(
    "uncertis.greatest_convex_minorant",
    operation="numerics.convex.lower_convex_envelope",
)
def greatest_convex_minorant(values: Sequence[float]) -> list[float]:
    """Return the greatest convex minorant of a sequence on its indices.

    The result is the pointwise largest convex function of the index that
    lies below ``values``, i.e. the lower convex hull of the points
    ``(k, values[k])`` evaluated at the integers (lower hull by the monotone
    chain scan).

    Args:
        values: At least one finite value.

    Returns:
        The minorant at ``0 .. len(values) - 1``.

    Raises:
        ValueError: If ``values`` is empty or not finite.

    Equation:
        [EQ-MEAS-FUS-050].

    References:
        [REF-GEYER-2011-MCMC-HANDBOOK-CH1, Section 1.10.2, p. 16].

    """
    y = [float(v) for v in values]
    if not y:
        raise ValueError("values must be non-empty")
    if any(not math.isfinite(v) for v in y):
        raise ValueError("values must be finite")
    hull: list[int] = []
    for i, yi in enumerate(y):
        while len(hull) >= 2:
            a, b = hull[-2], hull[-1]
            # b lies on or above the chord a -> i exactly when this holds.
            if (y[b] - y[a]) * (i - a) >= (yi - y[a]) * (b - a):
                hull.pop()
            else:
                break
        hull.append(i)
    out = [0.0] * len(y)
    for a, b in zip(hull, hull[1:], strict=False):
        for k in range(a, b + 1):
            out[k] = y[a] + (y[b] - y[a]) * (k - a) / (b - a)
    if len(hull) == 1:
        out[0] = y[0]
    return out


@_equation("EQ-MEAS-FUS-050")
@_source(
    "REF-GEYER-2011-MCMC-HANDBOOK-CH1",
    where=(
        "Section 1.8.2, Equation (1.10); Section 1.10.2, Equations (1.18)"
        " and (1.19), p. 16"
    ),
    relation="background",
)
@_scientific_method(
    "uncertis.initial_sequence_estimates", operation="stats.mcmc.asymptotic_variance"
)
def initial_sequence_estimates(chain: Sequence[float]) -> InitialSequence:
    """Return the positive, monotone and convex sequence variance estimates.

    The autocovariances of Equation 1.10 are computed lag by lag and only as
    far as the pair sums stay positive, so the cost is ``O(n m)`` for the
    truncation index ``m``.

    Args:
        chain: Scalar chain of at least 4 finite draws, not constant.

    Returns:
        The pair sums, their monotone and convex versions and the three
        variance estimates.

    Raises:
        ValueError: If the chain is too short, not finite or constant. (For a
            non-constant chain ``gamma^_0 + gamma^_1 > 0`` always, since
            ``|gamma^_1| <= (n - 1) gamma^_0 / n``, so ``m >= 0``.)

    Equation:
        [EQ-MEAS-FUS-050].

    References:
        [REF-GEYER-2011-MCMC-HANDBOOK-CH1, Section 1.8.2, Equation (1.10); Section
        1.10.2, Equations (1.18) and (1.19), p. 16].

    """
    x = [float(v) for v in chain]
    n = len(x)
    if n < 4:
        raise ValueError("chain must have at least 4 draws")
    if any(not math.isfinite(v) for v in x):
        raise ValueError("chain must be finite")
    mean = math.fsum(x) / n
    d = [v - mean for v in x]

    def gamma(lag: int) -> float:
        """Return the empirical autocovariance of Equation 1.10 at a lag.

        Args:
            lag: Lag ``k`` with ``0 <= k <= n - 1``.

        Returns:
            ``(1 / n) sum_i (x_i - mean)(x_(i+k) - mean)``.

        References:
            [REF-GEYER-2011-MCMC-HANDBOOK-CH1, Section 1.8.2, Equation (1.10)].

        """
        return math.fsum(d[i] * d[i + lag] for i in range(n - lag)) / n

    g0 = gamma(0)
    if not g0 > 0.0:
        raise ValueError("chain is constant")
    pairs: list[float] = []
    k = 0
    while 2 * k + 1 <= n - 1:
        value = gamma(2 * k) if k else g0
        value += gamma(2 * k + 1)
        if not value > 0.0:
            break
        pairs.append(value)
        k += 1
    mono: list[float] = []
    low = math.inf
    for v in pairs:
        low = min(low, v)
        mono.append(low)
    convex = greatest_convex_minorant([*pairs, 0.0])[:-1]
    return InitialSequence(
        length=n,
        gamma0=g0,
        pair_sums=tuple(pairs),
        monotone_sums=tuple(mono),
        convex_sums=tuple(convex),
        variance_positive=-g0 + 2.0 * math.fsum(pairs),
        variance_monotone=-g0 + 2.0 * math.fsum(mono),
        variance_convex=-g0 + 2.0 * math.fsum(convex),
    )


@_equation("EQ-MEAS-FUS-051")
@_source(
    "REF-TALTS-ETAL-2018",
    where="Section 5.1",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived arXiv copy.",
)
def _min_indicator_ess(chain: Sequence[float], quantiles: int, method: str) -> float:
    """Return the smallest effective size over the quantile indicators.

    Args:
        chain: Scalar chain.
        quantiles: Number ``K`` of equispaced levels ``k / (K + 1)``.
        method: Initial sequence method.

    Returns:
        The minimum over the levels whose indicator gives an estimate, or the
        chain length when no level does.

    References:
        [REF-TALTS-ETAL-2018, Section 5.1]; [EQ-MEAS-FUS-051].

    """
    ordered = sorted(chain)
    n = len(chain)
    values: list[float] = []
    for k in range(1, quantiles + 1):
        p = k / (quantiles + 1)
        cut = ordered[min(n - 1, max(0, math.ceil(p * n) - 1))]
        indicator = [1.0 if v <= cut else 0.0 for v in chain]
        try:
            est = initial_sequence_estimates(indicator)
        except ValueError:
            continue
        values.append(est.effective_size(method))
    return min(values) if values else float(n)


@_equation("EQ-MEAS-FUS-051")
@_source(
    "REF-GEYER-2011-MCMC-HANDBOOK-CH1",
    where="Section 1.10.2, p. 16",
    relation="background",
)
@_source(
    "REF-TALTS-ETAL-2018",
    where="Section 5.1, Autocorrelation in MCMC algorithms",
    review="locator_checked",
    relation="background",
    note=(
        "Recommends quantile-indicator ESS for rank calibration and a ceiling "
        "stride. The implementation instead rounds and estimates ESS with a "
        "separate Geyer rule."
    ),
)
@_scientific_method(
    "uncertis.initial_sequence_thinning_rule",
    operation="measurement.inference.autocorrelation_thinning_rule",
)
def initial_sequence_thinning_rule(
    chain: Sequence[float], *, method: str = "convex", quantiles: int = 19
) -> ThinningRule:
    """Return the thinning step with Geyer's truncation of the variance sum.

    ``stride = max(1, round(N / N_eff))`` where ``N_eff`` is the smallest
    effective size ``N gamma^_0 / sigma^2_method`` of the indicators
    ``I(f <= q_p)`` at ``quantiles`` equispaced empirical quantiles.

    Args:
        chain: Scalar chain of at least 8 finite draws.
        method: ``"positive"``, ``"monotone"`` or ``"convex"``.
        quantiles: Number of quantile levels, at least one.

    Returns:
        The effective size, the step and ``antithetic`` (true when
        ``N_eff > N``; the step is then 1).

    Raises:
        ValueError: If the chain is too short or not finite, ``method`` is
            unknown, or ``quantiles`` is below one.

    Equation:
        [EQ-MEAS-FUS-051].

    References:
        [REF-GEYER-2011-MCMC-HANDBOOK-CH1, Section 1.10.2, p. 16];
        [REF-TALTS-ETAL-2018, Section 5.1].

    """
    if method not in _METHODS:
        raise ValueError(f"method must be one of {_METHODS}")
    if quantiles < 1:
        raise ValueError("quantiles must be at least one")
    values = [float(v) for v in chain]
    if len(values) < 8:
        raise ValueError("chain must have at least 8 draws")
    if any(not math.isfinite(v) for v in values):
        raise ValueError("chain must be finite")
    neff = _min_indicator_ess(values, quantiles, method)
    n = len(values)
    return ThinningRule(neff, max(1, round(n / neff)), neff > n)


@_equation("EQ-MEAS-FUS-051")
@_source(
    "REF-GEYER-2011-MCMC-HANDBOOK-CH1",
    where="Section 1.10.2",
    relation="background",
)
@_source(
    "REF-TALTS-ETAL-2018",
    where="Section 5.1, Algorithm 2",
    review="equation_read",
    relation="background",
    note=(
        "Gives the repeated-chain, ESS-based thinning and truncation workflow. "
        "The Geyer initial sequence estimator and cap on stride are separate."
    ),
)
def initial_sequence_thinned_sampler(
    chain_sampler: Callable[[object, RandomStream, int], Sequence[Sequence[float]]],
    draws: int,
    *,
    method: str = "convex",
    quantiles: int = 19,
    max_stride: int = 1000,
    on_stride: Callable[[int], None] | None = None,
) -> Callable[[object, RandomStream], list[tuple[float, ...]]]:
    """Wrap a Markov chain as a sampler of ``L`` draws thinned by Geyer's rule.

    Run the chain for ``L`` iterations, take the largest step of
    :func:`initial_sequence_thinning_rule` over the coordinates and, if it
    exceeds one, rerun a fresh chain for ``L x step`` iterations and keep
    every step-th state.

    Args:
        chain_sampler: ``(data, stream, iterations) -> states``.
        draws: ``L``, at least 8.
        method: ``"positive"``, ``"monotone"`` or ``"convex"``.
        quantiles: Quantile levels of the effective-size estimate.
        max_stride: Largest step accepted.
        on_stride: Optional callback called with the step of each run.

    Returns:
        A function ``(data, stream) -> draws`` with ``L`` states.

    Raises:
        ValueError: If ``draws`` is below 8, ``max_stride`` is below one,
            ``method`` is unknown, a chain is malformed or a step exceeds
            ``max_stride`` (raised when the returned function is called).

    Equation:
        [EQ-MEAS-FUS-051].

    References:
        [REF-TALTS-ETAL-2018, Algorithm 2];
        [REF-GEYER-2011-MCMC-HANDBOOK-CH1, Section 1.10.2].

    """
    if draws < 8:
        raise ValueError("draws must be at least 8")
    if max_stride < 1:
        raise ValueError("max_stride must be at least one")
    if method not in _METHODS:
        raise ValueError(f"method must be one of {_METHODS}")

    def sampler(data: object, stream: RandomStream) -> list[tuple[float, ...]]:
        """Return ``L`` thinned states of the chain for one data set.

        Args:
            data: Simulated data set.
            stream: Random stream of the replicate.

        Returns:
            ``L`` states.

        Raises:
            ValueError: If a chain is malformed or the step is too large.

        References:
            [REF-TALTS-ETAL-2018, Algorithm 2]; [EQ-MEAS-FUS-051].

        """
        first = [
            tuple(float(v) for v in s)
            for s in chain_sampler(data, stream.child("chain"), draws)
        ]
        if len(first) != draws:
            raise ValueError("chain_sampler must return exactly the iterations asked")
        dimension = len(first[0])
        if dimension == 0 or any(len(s) != dimension for s in first):
            raise ValueError("chain states must share one non-zero dimension")
        stride = max(
            initial_sequence_thinning_rule(
                [s[k] for s in first], method=method, quantiles=quantiles
            ).stride
            for k in range(dimension)
        )
        if stride > max_stride:
            raise ValueError(f"thinning step {stride} exceeds max_stride {max_stride}")
        if on_stride is not None:
            on_stride(stride)
        if stride == 1:
            return first
        rerun = [
            tuple(float(v) for v in s)
            for s in chain_sampler(data, stream.child("rerun"), draws * stride)
        ]
        if len(rerun) != draws * stride:
            raise ValueError("chain_sampler must return exactly the iterations asked")
        return thin_chain(rerun, stride, draws)

    return sampler
