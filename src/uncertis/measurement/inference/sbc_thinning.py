"""Thinning of autocorrelated posterior draws for simulation-based calibration.

Simulation-based calibration needs posterior draws that are nearly
independent; the draws of a Markov chain are not, and the rank histogram of a
correct but autocorrelated sampler looks over-dispersed. Talts, Betancourt,
Simpson, Vehtari and Gelman (2018), Section 5.1, thin the chain by its
effective sample size (Algorithm 2): estimate ``N_eff`` of the chain, and if
``N_eff < L`` rerun the chain for ``L x L / N_eff`` iterations, thin it
uniformly to ``L`` states and truncate what is left over [EQ-MEAS-FUS-042].

Reading of the rule used here.

* ``N_eff`` is taken for the indicators ``I(f <= q_p)`` at the 19 equispaced
  empirical quantiles ``p = 1/20 .. 19/20``, as Section 5.1 suggests for the
  rank statistic, and the smallest value is used. The estimator of the
  effective sample size is the existing
  :func:`uncertis.stats.inference.mcmc.core.quantile_effective_sample_size` on the chain
  split in halves (an initial-positive-sequence estimate); the paper only
  says that the autocorrelations are estimated from the realised chain.
* The thinning step is the integer nearest to ``N / N_eff`` (at least one)
  and the rerun length is ``L`` times that step, so exactly ``L`` states remain.
* An antithetic chain (``N_eff > N``) is first thinned by 2 and the rule is
  applied to the thinned chain; the step is then twice the new step.
* For several coordinates the chain is thinned once, with the largest step.
* A step above ``max_stride`` is refused: the chain is not exploring the
  posterior and no thinning of reasonable cost repairs that.

Not provided: a choice of ``L`` from a budget. The more conservative
truncation rules of Geyer (1992), which the paper mentions and does not use,
are in :mod:`uncertis.measurement.inference.initial_sequence`.

References:
    [EQ-MEAS-FUS-042], [REF-TALTS-ETAL-2018].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._checks import finite_entries
from uncertis.core.random_streams import RandomStream
from uncertis.stats.inference.mcmc.core import quantile_effective_sample_size

__all__ = [
    "ThinningRule",
    "thin_chain",
    "thinned_posterior_sampler",
    "thinning_rule",
]


@dataclass(frozen=True)
class ThinningRule:
    """Effective sample size and thinning step of one chain.

    Attributes:
        effective_size: Smallest effective sample size of the quantile
            indicators, of the chain after the first thinning by 2 when
            ``antithetic`` is true.
        stride: Number of iterations per kept state, at least one.
        antithetic: Whether the chain had ``N_eff > N`` and was first thinned
            by 2.

    References:
        [EQ-MEAS-FUS-042].

    """

    effective_size: float
    stride: int
    antithetic: bool


@_equation("EQ-MEAS-FUS-042")
@_source(
    "REF-TALTS-ETAL-2018",
    where="Section 5.1",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived arXiv copy.",
)
def _min_quantile_ess(chain: Sequence[float], quantiles: int) -> float:
    """Return the smallest effective sample size of the quantile indicators.

    Args:
        chain: Scalar chain of at least 8 draws.
        quantiles: Number ``K`` of equispaced levels ``k / (K + 1)``.

    Returns:
        The minimum over the levels whose indicator is not constant, or the
        chain length when every indicator is constant.

    References:
        [REF-TALTS-ETAL-2018, Section 5.1]; [EQ-MEAS-FUS-042].

    """
    values: list[float] = []
    for k in range(1, quantiles + 1):
        ess = quantile_effective_sample_size([chain], k / (quantiles + 1))
        if not math.isnan(ess):
            values.append(ess)
    return min(values) if values else float(len(chain))


@_equation("EQ-MEAS-FUS-042")
@_source(
    "REF-TALTS-ETAL-2018",
    where="Section 5.1, Autocorrelation in MCMC algorithms",
    review="locator_checked",
    relation="background",
    note=(
        "Describes minimum indicator ESS across quantiles and an initial stride "
        "of two for antithetic draws. The paper uses a ceiling where the code "
        "rounds."
    ),
)
@_scientific_method(
    "uncertis.thinning_rule", operation="stats.sampling.chain_thinning_rule"
)
def thinning_rule(chain: Sequence[float], *, quantiles: int = 19) -> ThinningRule:
    """Return the thinning step of Section 5.1 for one scalar chain.

    ``stride = max(1, round(N / N_eff))`` with ``N_eff`` the smallest effective
    sample size of the indicators at ``quantiles`` equispaced empirical
    quantiles.
    When ``N_eff > N`` the chain is first thinned by 2 and the step is twice
    that of the thinned chain.

    Args:
        chain: Scalar chain of at least 8 finite draws.
        quantiles: Number of quantile levels, at least one (default 19).

    Returns:
        The effective size, the step and the antithetic flag.

    Raises:
        ValueError: If the chain is too short or a draw is not finite, or
            ``quantiles`` is below one.

    Equation:
        [EQ-MEAS-FUS-042].

    References:
        [REF-TALTS-ETAL-2018, Section 5.1 and Algorithm 2].

    """
    if quantiles < 1:
        raise ValueError("quantiles must be at least one")
    values = [float(v) for v in chain]
    if len(values) < 8:
        raise ValueError("chain must have at least 8 draws")
    if any(not math.isfinite(v) for v in values):
        raise ValueError("chain must be finite")
    neff = _min_quantile_ess(values, quantiles)
    if neff > len(values):
        half = values[::2]
        if len(half) < 8:
            return ThinningRule(neff, 2, True)
        neff = _min_quantile_ess(half, quantiles)
        return ThinningRule(neff, 2 * max(1, round(len(half) / neff)), True)
    return ThinningRule(neff, max(1, round(len(values) / neff)), False)


@_equation("EQ-MEAS-FUS-042")
@_source(
    "REF-TALTS-ETAL-2018",
    where="Section 5.1, Algorithm 2",
    review="equation_read",
    relation="background",
    note=(
        "Specifies uniformly thinning correlated states and truncating their "
        "ordered sequence to the target length."
    ),
)
@_scientific_method("uncertis.thin_chain", operation="stats.sampling.chain_thinning")
def thin_chain(
    chain: Sequence[Sequence[float]], stride: int, length: int
) -> list[tuple[float, ...]]:
    """Keep every ``stride``-th state of a chain, ``length`` states in all.

    The kept states are ``chain[stride - 1], chain[2 stride - 1], ...``;
    leftover states after ``length`` kept ones are dropped.

    Args:
        chain: States, each a vector.
        stride: Iterations per kept state, at least one.
        length: Number of states to keep.

    Returns:
        The kept states.

    Raises:
        ValueError: If ``stride`` or ``length`` is below one or the chain has
            fewer than ``length * stride`` states.

    Equation:
        [EQ-MEAS-FUS-042].

    References:
        [REF-TALTS-ETAL-2018, Algorithm 2].

    """
    finite_entries(chain, "chain")
    if stride < 1 or length < 1:
        raise ValueError("stride and length must be at least one")
    if len(chain) < stride * length:
        raise ValueError("chain is shorter than stride * length")
    return [tuple(chain[stride * (i + 1) - 1]) for i in range(length)]


@_equation("EQ-MEAS-FUS-042")
@_source(
    "REF-TALTS-ETAL-2018",
    where="Section 5.1, Algorithm 2",
    review="equation_read",
    relation="background",
    note=(
        "Gives generation, thinning and truncation by ESS. Deterministic "
        "restart and the library's stride selection are implementation choices."
    ),
)
@_scientific_method(
    "uncertis.thinned_posterior_sampler", operation="stats.sampling.thinned_draws"
)
def thinned_posterior_sampler(
    chain_sampler: Callable[[object, RandomStream, int], Sequence[Sequence[float]]],
    draws: int,
    *,
    quantiles: int = 19,
    max_stride: int = 1000,
    on_stride: Callable[[int], None] | None = None,
) -> Callable[[object, RandomStream], list[tuple[float, ...]]]:
    """Wrap a Markov chain as a posterior sampler of ``L`` thinned draws.

    Algorithm 2 of Talts et al.: run the chain for ``L`` iterations, find the
    step by :func:`thinning_rule` for every coordinate and take the largest;
    if it exceeds one, rerun a fresh chain for ``L x step`` iterations and
    keep every step-th state. The result can be passed as
    ``posterior_sampler`` to
    :func:`uncertis.stats.inference.bayesian.sbc.simulation_based_calibration`.

    Args:
        chain_sampler: ``(data, stream, iterations) -> states``, a chain of
            exactly ``iterations`` vectors targeting the posterior.
        draws: ``L``, the number of draws wanted, at least 8.
        quantiles: Quantile levels of the effective-size estimate.
        max_stride: Largest step accepted.
        on_stride: Optional callback called with the step of each run.

    Returns:
        A function ``(data, stream) -> draws`` with ``L`` states.

    Raises:
        ValueError: If ``draws`` is below 8, ``max_stride`` is below one, a
            chain has the wrong length or dimension, or a step exceeds
            ``max_stride`` (raised when the returned function is called).

    Equation:
        [EQ-MEAS-FUS-042].

    References:
        [REF-TALTS-ETAL-2018, Section 5.1 and Algorithm 2].

    """
    if draws < 8:
        raise ValueError("draws must be at least 8")
    if max_stride < 1:
        raise ValueError("max_stride must be at least one")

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
            [REF-TALTS-ETAL-2018, Algorithm 2]; [EQ-MEAS-FUS-042].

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
            thinning_rule([s[k] for s in first], quantiles=quantiles).stride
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
