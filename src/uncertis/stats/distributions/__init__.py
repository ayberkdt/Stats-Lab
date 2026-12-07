"""Validated probability-distribution objects and support descriptors.

Each family is a frozen dataclass with validated parameters, a ``support``
descriptor, ``pdf``/``pmf`` and their logarithms, ``cdf``, a directly
computed ``sf``, ``quantile``, ``isf``, moment properties, and
``sample(size, *, seed)``. ``Affine``, ``Mixture``, and ``Truncated`` build
new laws from existing ones; ``Empirical`` wraps observed data.

Automatic differentiation (ADR-0090): the parameters of every family with
real parameters may be :class:`~uncertis.numerics.Dual` numbers or
reverse-mode :class:`~uncertis.numerics.ReverseVariable` values. They are
validated on their primal (innermost float) value and kept, and ``log_pdf``
(continuous laws, whose evaluation point may also be a variable) and
``log_pmf`` (discrete laws, integer points) return a variable that carries
exact derivatives; the probabilistic programs of
:mod:`uncertis.stats.inference.ppl` use this for their reverse-mode gradients.
Float results are bit-identical to the float-only implementation. Every
other method (``pdf`` and ``pmf`` unless they are formed from the
log-density with operators, ``cdf``, ``sf``, ``log_cdf``, ``log_sf``,
``quantile``, ``isf``, ``hazard``, moments, ``entropy``, ``support`` and
``sample``) keeps requiring floats: with a variable it raises a
``TypeError`` (usually :class:`~uncertis.numerics.AutodiffUnsupportedError`)
or returns a variable computed with operators, never a value whose
derivative was silently dropped. Integer parameters (counts, trials,
``DiscreteUniform``, ``Hypergeometric``), ``Empirical`` and the composite
``Affine``, ``Mixture`` and ``Truncated`` laws take floats only.

Main entry points:
    ``Normal``: Gaussian law with location ``mu`` and standard deviation
        ``sigma``.
    ``LogNormal``: law of ``exp(Y)`` with ``Y ~ Normal(mu, sigma)``.
    ``Gamma``: shape-rate gamma law (``Gamma.from_scale`` for shape-scale).
    ``Weibull``: shape-scale Weibull law for lifetimes and strengths.
    ``Binomial``: number of successes in ``n`` independent trials.
    ``Poisson``: count with mean and variance ``lam``.
    ``Truncated``: restriction of any continuous law to an interval.
    ``Mixture``: finite weighted mixture of continuous component laws.
    ``maximum_entropy``: least-informative law on an interval under moment
        or expectation constraints (Newton on the convex dual).

Assumptions:
    Parameters are finite and inside the documented domain (invalid values
    raise rather than being clipped). Each family's parameterization is the
    one in its class docstring; ``sample`` draws independent observations
    from one call-local generator per call.

Common pitfalls:
    - The second parameter of ``Normal`` and ``LogNormal`` is a standard
      deviation, not a variance, and ``LogNormal(mu, sigma)`` describes
      ``log X``: its mean is ``exp(mu + sigma^2 / 2)``, not ``mu``.
    - ``Exponential`` and ``Gamma`` take a rate (``Gamma(2.0, 3.0).mean``
      is ``2/3``); use ``Gamma.from_scale(shape, scale)`` for a scale.
      ``Geometric`` and ``NegativeBinomial`` count failures, with support
      starting at 0.
    - Keyword names differ between families: ``Triangular(lower, mode,
      upper)`` but ``PERT(low, mode, high)``, ``Normal(mu, sigma)`` but
      ``Laplace(loc, scale)``; check the class before passing keywords.
    - ``mean``, ``variance``, ``std``, ``skewness``, and ``kurtosis`` are
      properties; ``kurtosis`` is the excess kurtosis, and an undefined
      moment is ``nan`` (``Cauchy().mean``, ``StudentT(1.0).variance``)
      while a divergent one is ``inf`` (``StudentT(2.0).variance``).
    - ``sample(seed=None)`` draws fresh entropy. The same integer seed
      reused for two laws replays the same generator stream, so the draws
      are dependent (``Uniform().sample(n, seed=5)`` and
      ``Exponential().sample(n, seed=5)`` are monotone transforms of each
      other); give each input its own ``RandomStream`` child.

Guide: docs/foundations/continuous-distribution-catalog.md

References:
    [REF-JKB-1994] and [REF-JKB-1995] (continuous families),
    [REF-ROSS-2019] (discrete families), [REF-NIST-DISTRIBUTIONS]
    (parameterizations), [REF-DEVROYE-1986] (variate generation).

"""

from uncertis.stats.distributions._base import (
    ContinuousDistribution,
    DiscreteDistribution,
)
from uncertis.stats.distributions.bounded.beta import Beta
from uncertis.stats.distributions.bounded.pert import PERT
from uncertis.stats.distributions.bounded.triangular import Triangular
from uncertis.stats.distributions.bounded.truncated_normal import TruncatedNormal
from uncertis.stats.distributions.bounded.uniform import Uniform
from uncertis.stats.distributions.derived.affine import Affine
from uncertis.stats.distributions.derived.empirical import Empirical
from uncertis.stats.distributions.derived.maximum_entropy import (
    MaximumEntropy,
    MaximumEntropyDiagnostics,
    maximum_entropy,
)
from uncertis.stats.distributions.derived.mixture import Mixture
from uncertis.stats.distributions.derived.truncated import Truncated
from uncertis.stats.distributions.discrete.bernoulli import Bernoulli
from uncertis.stats.distributions.discrete.binomial import Binomial
from uncertis.stats.distributions.discrete.categorical import Categorical
from uncertis.stats.distributions.discrete.discrete_uniform import DiscreteUniform
from uncertis.stats.distributions.discrete.geometric import Geometric
from uncertis.stats.distributions.discrete.hypergeometric import Hypergeometric
from uncertis.stats.distributions.discrete.negative_binomial import NegativeBinomial
from uncertis.stats.distributions.discrete.poisson import Poisson
from uncertis.stats.distributions.extreme.gev import GeneralizedExtremeValue
from uncertis.stats.distributions.extreme.gpd import GeneralizedPareto
from uncertis.stats.distributions.extreme.gumbel import Gumbel
from uncertis.stats.distributions.location_scale._checked_tail import (
    CheckedTail,
    normal_upper_tail_checked,
)
from uncertis.stats.distributions.location_scale.cauchy import Cauchy
from uncertis.stats.distributions.location_scale.laplace import Laplace
from uncertis.stats.distributions.location_scale.logistic import Logistic
from uncertis.stats.distributions.location_scale.normal import Normal
from uncertis.stats.distributions.location_scale.student_t import StudentT
from uncertis.stats.distributions.positive.chi_square import ChiSquare
from uncertis.stats.distributions.positive.exponential import Exponential
from uncertis.stats.distributions.positive.fisher_f import FisherF
from uncertis.stats.distributions.positive.gamma import Gamma
from uncertis.stats.distributions.positive.lognormal import LogNormal
from uncertis.stats.distributions.positive.pareto import Pareto
from uncertis.stats.distributions.positive.rayleigh import Rayleigh
from uncertis.stats.distributions.positive.weibull import Weibull
from uncertis.stats.distributions.support import (
    FiniteSupport,
    IntegerSupport,
    RealSupport,
)

__all__ = [
    "Affine",
    "Bernoulli",
    "Beta",
    "Binomial",
    "Categorical",
    "Cauchy",
    "ChiSquare",
    "ContinuousDistribution",
    "DiscreteDistribution",
    "DiscreteUniform",
    "Empirical",
    "Exponential",
    "FiniteSupport",
    "FisherF",
    "Gamma",
    "GeneralizedExtremeValue",
    "GeneralizedPareto",
    "Geometric",
    "Gumbel",
    "Hypergeometric",
    "IntegerSupport",
    "Laplace",
    "Logistic",
    "LogNormal",
    "Mixture",
    "NegativeBinomial",
    "Normal",
    "normal_upper_tail_checked",
    "CheckedTail",
    "Pareto",
    "PERT",
    "Poisson",
    "Rayleigh",
    "RealSupport",
    "StudentT",
    "Triangular",
    "Truncated",
    "TruncatedNormal",
    "Uniform",
    "Weibull",
    "MaximumEntropy",
    "MaximumEntropyDiagnostics",
    "maximum_entropy",
]
