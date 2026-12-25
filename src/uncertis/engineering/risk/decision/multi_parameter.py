"""Multi-parameter partial EVPI, regression EVSI and a discrete conformity link.

This module extends :mod:`uncertis.engineering.risk.decision.partial_evpi`:

- :func:`multi_parameter_partial_evpi` estimates the partial expected value
  of perfect information for several parameters at once by regressing the
  net benefit of every decision on a polynomial basis of all of them (a full
  quadratic basis has the constant, every parameter, every square and every
  product), with a leave-one-out choice of the degree and a bootstrap
  standard error [EQ-MEAS-VOI-010];
- :func:`regression_evsi` estimates the expected value of sample information
  from simulated parameter, data and net-benefit draws by regressing the net
  benefit on a summary statistic of the simulated data; the fitted values
  estimate the conditional expectation given the summary [EQ-MEAS-VOI-011];
- :func:`linear_gaussian_partial_evpi` and :func:`linear_gaussian_evsi` are
  the closed forms of a linear net benefit with independent normal
  parameters, the exact reference for both estimators [EQ-MEAS-VOI-012];
- :func:`conformity_decision_problem` and :func:`conformity_retest_value`
  state a conformity decision as a :class:`~uncertis.engineering.risk.DecisionProblem`
  with two states (conforming, nonconforming) and a loss matrix, and value a
  retest whose reading is recorded in classes by preposterior analysis
  [EQ-MEAS-VOI-013].

A negative regression estimate is never clipped silently; the estimators
report standard errors so that an apparent value can be read against them.

References:
    [REF-HOWARD-1966], [REF-ADES-LU-CLAXTON-2004],
    [REF-STRONG-OAKLEY-BRENNAN-2014], [REF-JCGM-106-2012],
    [REF-RAIFFA-SCHLAIFER-1961].

"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import NormalDist

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import require_finite_real
from uncertis.core._checks import integer_seed, seeded_generator
from uncertis.engineering.reliability import bivariate_normal_cdf
from uncertis.engineering.risk.conformity.scalar import _expected_positive_part
from uncertis.engineering.risk.decision.analysis import (
    DecisionProblem,
    PreposteriorAnalysis,
)
from uncertis.engineering.risk.decision.partial_evpi import (
    ThreeActionSpec,
    _mean_sd,
    _nonconformity,
    _partial_evpi,
    three_action_decision,
)

__all__ = [
    "ConformityRetestValue",
    "RegressionValue",
    "conformity_decision_problem",
    "conformity_retest_value",
    "linear_gaussian_evsi",
    "linear_gaussian_partial_evpi",
    "multi_parameter_partial_evpi",
    "regression_evsi",
]

_STANDARD = NormalDist()


# ------------------------------------------------------ regression basis


@_equation("EQ-MEAS-VOI-010")
def _exponents(k: int, degree: int, interactions: bool) -> list[tuple[int, ...]]:
    """Return the exponent vectors of the polynomial basis, by total degree.

    Args:
        k: Number of regressors.
        degree: Highest total degree.
        interactions: Whether products of different regressors are
            included; without them only the constant and the pure powers.

    Returns:
        Exponent tuples ordered by total degree, the constant first.

    References:
        [EQ-MEAS-VOI-010].

    """
    out: list[tuple[int, ...]] = [(0,) * k]
    for d in range(1, degree + 1):
        if interactions:
            for combo in itertools.combinations_with_replacement(range(k), d):
                e = [0] * k
                for j in combo:
                    e[j] += 1
                out.append(tuple(e))
        else:
            for j in range(k):
                e = [0] * k
                e[j] = d
                out.append(tuple(e))
    return out


@_equation("EQ-MEAS-VOI-010")
def _standardize(columns: Sequence[Sequence[float]]) -> list[list[float]]:
    """Return the columns centred and scaled to unit sample variance.

    Args:
        columns: Regressor columns of equal length.

    Returns:
        Standardized columns.

    Raises:
        ValueError: If a column has no spread.

    References:
        [EQ-MEAS-VOI-010].

    """
    out: list[list[float]] = []
    for column in columns:
        mean, sd = _mean_sd(column)
        if sd <= 0.0:
            raise ValueError("a regressor has no spread")
        out.append([(v - mean) / sd for v in column])
    return out


@_equation("EQ-MEAS-VOI-010")
def _design(z: list[list[float]], exps: list[tuple[int, ...]]) -> list[list[float]]:
    """Return the monomial columns of standardized regressors.

    Args:
        z: Standardized regressor columns.
        exps: Exponent vectors.

    Returns:
        One column per exponent vector.

    References:
        [EQ-MEAS-VOI-010].

    """
    n = len(z[0])
    powers: list[dict[int, list[float]]] = [
        {0: [1.0] * n, 1: z[j]} for j in range(len(z))
    ]
    columns: list[list[float]] = []
    for e in exps:
        col = [1.0] * n
        for j, power in enumerate(e):
            if power == 0:
                continue
            if power not in powers[j]:
                top = max(powers[j])
                while top < power:
                    powers[j][top + 1] = [
                        a * b for a, b in zip(powers[j][top], z[j], strict=True)
                    ]
                    top += 1
            col = [a * b for a, b in zip(col, powers[j][power], strict=True)]
        columns.append(col)
    return columns


@_equation("EQ-MEAS-VOI-010")
def _orthonormal_ranked(columns: list[list[float]]) -> list[tuple[int, list[float]]]:
    """Orthonormalize columns in order, skipping dependent ones.

    Args:
        columns: Basis columns in order of increasing degree.

    Returns:
        ``(index, vector)`` pairs of the kept columns; a column that is
        numerically dependent on the earlier ones (relative norm below
        ``1e-10``) is dropped.

    References:
        [EQ-MEAS-VOI-010].

    """
    kept: list[tuple[int, list[float]]] = []
    for index, column in enumerate(columns):
        v = list(column)
        first = math.sqrt(math.fsum(x * x for x in v))
        for _ in range(2):
            for _, q in kept:
                dot = math.fsum(a * b for a, b in zip(v, q, strict=True))
                v = [a - dot * b for a, b in zip(v, q, strict=True)]
            norm = math.sqrt(math.fsum(x * x for x in v))
            if norm > 0.7 * first:
                break
        if norm <= 1e-10 * first:
            continue
        kept.append((index, [x / norm for x in v]))
    return kept


@_equation("EQ-MEAS-VOI-010")
def _basis(
    x: Sequence[Sequence[float]], degree: int, interactions: bool
) -> tuple[list[list[float]], list[int]]:
    """Return the orthonormal polynomial basis and the degree of each vector.

    Args:
        x: Regressor columns.
        degree: Highest total degree.
        interactions: Whether cross products are included.

    Returns:
        ``(vectors, degrees)`` of the kept columns.

    References:
        [EQ-MEAS-VOI-010].

    """
    exps = _exponents(len(x), degree, interactions)
    kept = _orthonormal_ranked(_design(_standardize(x), exps))
    return [q for _, q in kept], [sum(exps[i]) for i, _ in kept]


@_equation("EQ-MEAS-VOI-010")
def _project(q: list[list[float]], y: Sequence[float]) -> list[float]:
    """Return the fitted values of ``y`` on orthonormal columns.

    Args:
        q: Orthonormal columns.
        y: Response.

    Returns:
        ``sum_j (q_j . y) q_j``.

    References:
        [EQ-MEAS-VOI-010].

    """
    fit = [0.0] * len(y)
    for column in q:
        coefficient = math.fsum(a * b for a, b in zip(column, y, strict=True))
        fit = [f + coefficient * c for f, c in zip(fit, column, strict=True)]
    return fit


# ------------------------------------------------------- result and core


@dataclass(frozen=True)
class RegressionValue:
    """Regression estimate of a partial EVPI or an EVSI with its error.

    Args:
        value: Estimated expected value of (partial) perfect or sample
            information.
        standard_error: Bootstrap standard error (resampling the draws,
            refitting the chosen basis); ``nan`` without bootstrap.
        mc_standard_error: ``sd(q) / sqrt(n)`` of the per-draw gains; it
            reflects the sampling of the regressors only and ignores the
            regression error, so it is a lower guide.
        degree: Total polynomial degree used.
        degree_selected: Whether the degree was chosen by leave-one-out
            cross-validation.
        n_terms: Number of basis functions kept (the numerical rank).
        n_regressors: Number of parameters or summary statistics.
        interactions: Whether cross products were in the basis.
        press_by_degree: ``(degree, PRESS)`` pairs, the leave-one-out sum of
            squared residuals over all decisions; empty for a fixed degree.
        r_squared: Coefficient of determination of the fit per decision.
        n_samples: Number of draws.
        n_bootstrap: Bootstrap replications requested.
        prior_value: ``max_d mean(NB_d)``, the value of the best decision
            now.
        best_decision_now: Index of that decision.
        kind: ``"partial-evpi"`` or ``"evsi"``.
        method: Description for the record.

    References:
        [EQ-MEAS-VOI-010], [EQ-MEAS-VOI-011],
        [REF-STRONG-OAKLEY-BRENNAN-2014].

    """

    value: float
    standard_error: float
    mc_standard_error: float
    degree: int
    degree_selected: bool
    n_terms: int
    n_regressors: int
    interactions: bool
    press_by_degree: tuple[tuple[int, float], ...]
    r_squared: tuple[float, ...]
    n_samples: int
    n_bootstrap: int
    prior_value: float
    best_decision_now: int
    kind: str
    method: str


@_equation("EQ-MEAS-VOI-010")
def _columns(values: Sequence[Sequence[float]], name: str) -> list[list[float]]:
    """Validate regressor columns.

    Args:
        values: ``values[j][s]`` for ``j`` regressors and ``s`` draws.
        name: Argument name for messages.

    Returns:
        Finite float columns of equal length.

    Raises:
        ValueError: If there is no column, a column is not a sequence, or
            the lengths differ.

    References:
        [EQ-MEAS-VOI-010]. No mathematical equation is evaluated.

    """
    if isinstance(values, (str, bytes)) or len(values) == 0:
        raise ValueError(f"{name} must hold at least one column")
    out: list[list[float]] = []
    for column in values:
        if isinstance(column, (int, float, str, bytes)):
            raise ValueError(f"{name} must be a sequence of columns")
        out.append([require_finite_real(v, name=name) for v in column])
    if any(len(c) != len(out[0]) for c in out):
        raise ValueError(f"all columns of {name} need the same length")
    return out


@_equation("EQ-MEAS-VOI-010")
@_equation("EQ-MEAS-VOI-011")
@_source("REF-STRONG-OAKLEY-BRENNAN-2014", where=None, relation="background")
def _regression_value(
    x: list[list[float]],
    net_benefit: Sequence[Sequence[float]],
    *,
    kind: str,
    degree: int | None,
    max_degree: int,
    interactions: bool,
    press_tolerance: float,
    bootstrap: int,
    seed: int,
) -> RegressionValue:
    """Estimate ``mean max_d g_d - max_d mean g_d`` by polynomial regression.

    Args:
        x: Regressor columns (parameters or summary statistics).
        net_benefit: ``net_benefit[d][s]`` for at least two decisions.
        kind: ``"partial-evpi"`` or ``"evsi"``.
        degree: Fixed total degree or ``None`` to select it.
        max_degree: Largest degree considered when selecting.
        interactions: Whether cross products are in the basis.
        press_tolerance: Relative margin of the smallest leave-one-out sum
            within which the smallest degree is taken.
        bootstrap: Bootstrap replications; zero skips the standard error.
        seed: Seed of the bootstrap generator.

    Returns:
        The estimate with its errors and diagnostics.

    Raises:
        ValueError: If the data or a setting is invalid.
        ArithmeticError: If the estimate is below ``-1e-10``.

    References:
        [EQ-MEAS-VOI-010], [EQ-MEAS-VOI-011],
        [REF-STRONG-OAKLEY-BRENNAN-2014].

    """
    n = len(x[0])
    k = len(x)
    rows = [
        [require_finite_real(v, name="net_benefit") for v in r] for r in net_benefit
    ]
    if len(rows) < 2:
        raise ValueError("at least two decisions are required")
    if any(len(r) != n for r in rows):
        raise ValueError("each decision needs one net benefit per draw")
    for name, value in (("max_degree", max_degree), ("bootstrap", bootstrap)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} must be a non-negative integer")
    if degree is not None and (
        isinstance(degree, bool) or not isinstance(degree, int) or degree < 0
    ):
        raise ValueError("degree must be a non-negative integer")
    tolerance = require_finite_real(press_tolerance, name="press_tolerance")
    if tolerance < 0.0:
        raise ValueError("press_tolerance must be non-negative")
    top = max_degree if degree is None else degree
    if n < len(_exponents(k, top, interactions)) + 2:
        raise ValueError("too few draws for this basis")
    full, degrees = _basis(x, top, interactions)
    if degree is not None and max(degrees) < degree:
        raise ValueError("the polynomial basis is numerically dependent at this degree")
    press: list[tuple[int, float]] = []
    chosen = top
    if degree is None:
        for p in range(top + 1):
            use = [q for q, d in zip(full, degrees, strict=True) if d <= p]
            if not use or n - len(use) < 2:
                break
            leverage = [math.fsum(q[i] ** 2 for q in use) for i in range(n)]
            if max(leverage) >= 1.0 - 1e-9:
                break
            total = math.fsum(
                math.fsum(((y[i] - f[i]) / (1.0 - leverage[i])) ** 2 for i in range(n))
                for y in rows
                for f in [_project(use, y)]
            )
            press.append((p, total))
        if not press:
            raise ValueError("no degree could be cross-validated")
        best_press = min(value for _, value in press)
        chosen = min(p for p, value in press if value <= best_press * (1.0 + tolerance))
    q_used = [q for q, d in zip(full, degrees, strict=True) if d <= chosen]
    fitted = [_project(q_used, y) for y in rows]
    estimate, gains = _partial_evpi(fitted)
    if estimate < -1e-10:
        raise ArithmeticError(f"negative estimate {estimate:.3e}: numerical error")
    means = [math.fsum(y) / n for y in rows]
    r2: list[float] = []
    for y, f in zip(rows, fitted, strict=True):
        total_ss = math.fsum((v - math.fsum(y) / n) ** 2 for v in y)
        resid = math.fsum((a - b) ** 2 for a, b in zip(y, f, strict=True))
        r2.append(1.0 - resid / total_ss if total_ss > 0.0 else 1.0)
    se = math.nan
    if bootstrap > 0:
        rng = seeded_generator(seed)
        replicates: list[float] = []
        for _ in range(bootstrap):
            idx = [rng.randrange(n) for _ in range(n)]
            xb = [[c[i] for i in idx] for c in x]
            if any(_mean_sd(c)[1] <= 0.0 for c in xb):
                continue
            qb, db = _basis(xb, chosen, interactions)
            qb = [q for q, d in zip(qb, db, strict=True) if d <= chosen]
            fb = [_project(qb, [y[i] for i in idx]) for y in rows]
            replicates.append(_partial_evpi(fb)[0])
        if len(replicates) >= 2:
            se = _mean_sd(replicates)[1]
    best = max(range(len(rows)), key=lambda d: means[d])
    return RegressionValue(
        estimate,
        se,
        _mean_sd(gains)[1] / math.sqrt(n),
        chosen,
        degree is None,
        len(q_used),
        k,
        interactions,
        tuple(press),
        tuple(r2),
        n,
        bootstrap,
        means[best],
        best,
        kind,
        "polynomial-regression",
    )


@_equation("EQ-MEAS-VOI-010")
@_source("REF-STRONG-OAKLEY-BRENNAN-2014", where=None, relation="background")
@_scientific_method(
    "uncertis.multi_parameter_partial_evpi",
    operation="engineering.decision.value_of_information",
)
def multi_parameter_partial_evpi(
    parameters: Sequence[Sequence[float]],
    net_benefit: Sequence[Sequence[float]],
    *,
    degree: int | None = None,
    max_degree: int = 3,
    interactions: bool = True,
    press_tolerance: float = 1e-3,
    bootstrap: int = 50,
    seed: int = 0,
) -> RegressionValue:
    """Estimate a partial EVPI for several parameters by polynomial regression.

    For joint draws of the parameters of interest ``phi = (phi_1, ...,
    phi_k)`` and the net benefit of every decision (the other uncertain
    inputs are integrated out by the draw itself), ``E[NB_d | phi]`` is
    estimated by least squares on all monomials of the standardized
    parameters up to a total degree ``p``; ``degree=2`` is the full
    quadratic basis with the constant, the parameters, their squares and all
    pairwise products. The partial EVPI is
    ``mean_s max_d g_d(phi_s) - max_d mean_s g_d(phi_s)``. When ``degree``
    is not given, ``p`` is chosen by the leave-one-out residual sum
    (``e_i / (1 - h_ii)``): the smallest degree within ``press_tolerance``
    of the best, so that a higher degree must pay for itself. The standard
    error is a bootstrap of the draws with the basis held fixed
    [EQ-MEAS-VOI-010]. The estimate is not smaller than zero because the
    basis contains the constant; a smoother that does not could return a
    negative value, which is reported as an error and not clipped.

    Args:
        parameters: ``parameters[j][s]``, one column per parameter of
            interest, each with positive spread.
        net_benefit: ``net_benefit[d][s]`` for at least two decisions.
        degree: Fixed total degree, or ``None`` to select it.
        max_degree: Largest degree considered when selecting.
        interactions: Include products of different parameters; ``False``
            gives an additive basis of pure powers, which cannot represent
            an interaction.
        press_tolerance: Relative margin for the degree choice.
        bootstrap: Bootstrap replications; zero skips the standard error.
        seed: Seed of the bootstrap generator.

    Returns:
        The estimate, its standard errors, the basis and the diagnostics.

    Raises:
        ValueError: If the data are inconsistent or too few for the basis.
        ArithmeticError: If the estimate is below ``-1e-10``.

    References:
        [EQ-MEAS-VOI-010], [REF-STRONG-OAKLEY-BRENNAN-2014].

    """
    integer_seed(seed)
    return _regression_value(
        _columns(parameters, "parameters"),
        net_benefit,
        kind="partial-evpi",
        degree=degree,
        max_degree=max_degree,
        interactions=interactions,
        press_tolerance=press_tolerance,
        bootstrap=bootstrap,
        seed=seed,
    )


@_equation("EQ-MEAS-VOI-011")
@_source("REF-ADES-LU-CLAXTON-2004", where=None, relation="background")
@_source("REF-STRONG-OAKLEY-BRENNAN-2014", where=None, relation="background")
@_scientific_method(
    "uncertis.regression_evsi", operation="engineering.decision.value_of_information"
)
def regression_evsi(
    summaries: Sequence[Sequence[float]],
    net_benefit: Sequence[Sequence[float]],
    *,
    degree: int | None = None,
    max_degree: int = 3,
    interactions: bool = True,
    press_tolerance: float = 1e-3,
    bootstrap: int = 50,
    seed: int = 0,
) -> RegressionValue:
    """Estimate EVSI by regressing net benefit on summaries of simulated data.

    For each draw ``s`` a parameter vector is sampled from the prior, a data
    set from its likelihood, and a summary statistic ``T_s`` of the data is
    computed (a sample mean, say, or several statistics); ``net_benefit``
    holds the net benefit of every decision at the sampled parameter. The
    regression of ``NB_d`` on a polynomial basis of ``T`` estimates
    ``g_d(T) = E[NB_d | T]`` and
    ``EVSI = mean_s max_d g_d(T_s) - max_d mean_s g_d(T_s)``
    [EQ-MEAS-VOI-011]. The value equals the EVSI of the full data only when
    the summary is sufficient for the decision, and otherwise it is a lower
    bound in expectation (a coarser summary cannot be worth more); the
    regression bias of too low a degree is not part of the standard error.
    Degree choice, bootstrap and the refusal of a negative estimate are as
    in :func:`multi_parameter_partial_evpi`.

    Args:
        summaries: ``summaries[j][s]``, one column per summary statistic,
            each with positive spread.
        net_benefit: ``net_benefit[d][s]`` for at least two decisions.
        degree: Fixed total degree, or ``None`` to select it.
        max_degree: Largest degree considered when selecting.
        interactions: Include products of different summaries.
        press_tolerance: Relative margin for the degree choice.
        bootstrap: Bootstrap replications; zero skips the standard error.
        seed: Seed of the bootstrap generator.

    Returns:
        The estimate, its standard errors, the basis and the diagnostics.

    Raises:
        ValueError: If the data are inconsistent or too few for the basis.
        ArithmeticError: If the estimate is below ``-1e-10``.

    References:
        [EQ-MEAS-VOI-011], [REF-STRONG-OAKLEY-BRENNAN-2014],
        [REF-ADES-LU-CLAXTON-2004].

    """
    return _regression_value(
        _columns(summaries, "summaries"),
        net_benefit,
        kind="evsi",
        degree=degree,
        max_degree=max_degree,
        interactions=interactions,
        press_tolerance=press_tolerance,
        bootstrap=bootstrap,
        seed=seed,
    )


# ---------------------------------------------- linear-Gaussian closed form


@_equation("EQ-MEAS-VOI-012")
def _gaussian_inputs(
    means: Sequence[float], variances: Sequence[float], coefficients: Sequence[float]
) -> tuple[list[float], list[float], list[float]]:
    """Validate the means, variances and coefficients of a linear model.

    Args:
        means: Prior means.
        variances: Non-negative prior variances.
        coefficients: Coefficients of the linear accept value.

    Returns:
        The three lists as floats.

    Raises:
        ValueError: If the lengths differ, the list is empty or a variance
            is negative.

    References:
        [EQ-MEAS-VOI-012]. No mathematical equation is evaluated.

    """
    mu = [require_finite_real(v, name="means") for v in means]
    var = [require_finite_real(v, name="variances") for v in variances]
    a = [require_finite_real(v, name="coefficients") for v in coefficients]
    if not mu or len(var) != len(mu) or len(a) != len(mu):
        raise ValueError("means, variances and coefficients need the same length")
    if any(v < 0.0 for v in var):
        raise ValueError("variances must be non-negative")
    return mu, var, a


@_equation("EQ-MEAS-VOI-001")
@_equation("EQ-MEAS-VOI-012")
@_source("REF-HOWARD-1966", where=None, relation="background")
@_scientific_method(
    "uncertis.linear_gaussian_partial_evpi",
    operation="engineering.risk.linear_gaussian_value_of_information",
)
def linear_gaussian_partial_evpi(
    means: Sequence[float],
    variances: Sequence[float],
    coefficients: Sequence[float],
    subset: Sequence[int],
    *,
    offset: float = 0.0,
) -> float:
    """Return the partial EVPI of a linear accept value, independent normals.

    Accepting is worth ``u = offset + sum_i a_i theta_i`` with independent
    ``theta_i ~ N(mu_i, v_i)``; rejecting is worth zero. Learning the
    parameters in ``subset`` makes the conditional value
    ``g = E[u | theta_subset]`` normal with mean ``M = offset + sum_i a_i
    mu_i`` and variance ``sum_{i in subset} a_i^2 v_i``, so
    ``EVPPI = E max(g, 0) - max(M, 0)`` with the normal formula of
    [EQ-MEAS-VOI-001] [EQ-MEAS-VOI-012].

    Args:
        means: Prior means ``mu_i``.
        variances: Prior variances ``v_i >= 0``.
        coefficients: Coefficients ``a_i``.
        subset: Distinct indices of the parameters learned.
        offset: Constant of the accept value.

    Returns:
        The partial EVPI; zero for an empty subset.

    Raises:
        ValueError: If an input is invalid or an index is repeated or out
            of range.

    References:
        [EQ-MEAS-VOI-012], [EQ-MEAS-VOI-001], [REF-HOWARD-1966].

    """
    mu, var, a = _gaussian_inputs(means, variances, coefficients)
    chosen = list(subset)
    if len(set(chosen)) != len(chosen) or any(
        isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < len(mu)
        for i in chosen
    ):
        raise ValueError("subset must hold distinct valid indices")
    centre = require_finite_real(offset, name="offset") + math.fsum(
        ai * mi for ai, mi in zip(a, mu, strict=True)
    )
    spread = math.sqrt(math.fsum(a[i] ** 2 * var[i] for i in chosen))
    return _expected_positive_part(centre, spread) - max(centre, 0.0)


@_equation("EQ-MEAS-VOI-001")
@_equation("EQ-MEAS-VOI-012")
@_source("REF-ADES-LU-CLAXTON-2004", where=None, relation="background")
@_scientific_method(
    "uncertis.linear_gaussian_evsi",
    operation="engineering.risk.linear_gaussian_value_of_information",
)
def linear_gaussian_evsi(
    means: Sequence[float],
    variances: Sequence[float],
    coefficients: Sequence[float],
    observation_coefficients: Sequence[float],
    noise_variance: float,
    *,
    offset: float = 0.0,
) -> float:
    """Return the EVSI of one linear observation, independent normal prior.

    With the accept value of :func:`linear_gaussian_partial_evpi` and one
    observation ``y = sum_i h_i theta_i + e``, ``e ~ N(0, r)``, the
    posterior mean of the accept value is normal before the observation
    with variance ``(sum_i a_i h_i v_i)^2 / (sum_i h_i^2 v_i + r)``, so
    ``EVSI = E max(g, 0) - max(M, 0)`` [EQ-MEAS-VOI-012]. For one parameter
    with ``a = h = 1`` it is the EVSI of [EQ-MEAS-VOI-001]; with ``r = 0``
    and ``h = a`` it is the EVPI of the sum.

    Args:
        means: Prior means.
        variances: Prior variances ``v_i >= 0``.
        coefficients: Accept-value coefficients ``a_i``.
        observation_coefficients: Observation coefficients ``h_i``.
        noise_variance: ``r >= 0`` (``math.inf`` for a useless observation).
        offset: Constant of the accept value.

    Returns:
        The EVSI.

    Raises:
        ValueError: If an input is invalid, or the observation has no
            variance and no noise (a degenerate, uninformative record).

    References:
        [EQ-MEAS-VOI-012], [EQ-MEAS-VOI-001], [REF-ADES-LU-CLAXTON-2004].

    """
    mu, var, a = _gaussian_inputs(means, variances, coefficients)
    h = [
        require_finite_real(v, name="observation_coefficients")
        for v in observation_coefficients
    ]
    if len(h) != len(mu):
        raise ValueError("observation_coefficients need one entry per parameter")
    r = float(noise_variance)
    if math.isnan(r) or r < 0.0:
        raise ValueError("noise_variance must be non-negative")
    centre = require_finite_real(offset, name="offset") + math.fsum(
        ai * mi for ai, mi in zip(a, mu, strict=True)
    )
    cross = math.fsum(ai * hi * vi for ai, hi, vi in zip(a, h, var, strict=True))
    precision = math.fsum(hi * hi * vi for hi, vi in zip(h, var, strict=True))
    if math.isinf(r):
        spread = 0.0
    else:
        if precision + r <= 0.0:
            raise ValueError("the observation has no variance and no noise")
        spread = abs(cross) / math.sqrt(precision + r)
    return _expected_positive_part(centre, spread) - max(centre, 0.0)


# ------------------------------------------- link to the decision problem


@_equation("EQ-MEAS-VOI-009")
@_equation("EQ-MEAS-VOI-013")
@_source(
    "REF-JCGM-106-2012",
    where=None,
    review="pending",
    relation="background",
    note=(
        "The four conformity outcomes are defined in Section 9.3.2; the "
        "decision-problem loss representation was not located."
    ),
)
@_source("REF-RAIFFA-SCHLAIFER-1961", where=None, relation="background")
@_scientific_method(
    "uncertis.conformity_decision_problem",
    operation="engineering.risk.conformity_decision_states",
)
def conformity_decision_problem(
    posterior_mean: float, posterior_sd: float, spec: ThreeActionSpec
) -> DecisionProblem:
    """State an accept-or-reject conformity decision as a decision problem.

    The two states are ``conforming`` and ``nonconforming`` with the
    posterior probabilities of a normal posterior ``q ~ N(m, s^2)`` against
    the one specification limit of ``spec``; the decisions are ``accept``
    and ``reject``; the payoffs are the losses of [EQ-MEAS-VOI-009]
    (accepting a nonconforming item costs ``false_accept_loss``, rejecting
    a conforming one ``false_reject_loss``, a correct decision nothing) and
    the problem minimizes. Its expected losses are those of
    :func:`three_action_decision` for accept and reject, and its EVPI is
    ``min(L_accept, L_reject)`` [EQ-MEAS-VOI-013]. The retest of ``spec`` is
    not an action here; see :func:`conformity_retest_value`.

    Args:
        posterior_mean: Posterior mean of the quantity.
        posterior_sd: Non-negative posterior standard deviation; zero is
            deterministic and a value at the limit conforms.
        spec: Limit, side and losses.

    Returns:
        The finite decision problem, with ``maximize=False``.

    Raises:
        ValueError: If the posterior standard deviation is negative.

    References:
        [EQ-MEAS-VOI-013], [EQ-MEAS-VOI-009], [REF-JCGM-106-2012],
        [REF-RAIFFA-SCHLAIFER-1961].

    """
    m = require_finite_real(posterior_mean, name="posterior_mean")
    s = require_finite_real(posterior_sd, name="posterior_sd")
    if s < 0.0:
        raise ValueError("posterior_sd must be non-negative")
    p = _nonconformity(m, s, spec)
    return DecisionProblem(
        ("accept", "reject"),
        ("conforming", "nonconforming"),
        (1.0 - p, p),
        (
            (0.0, spec.false_accept_loss),
            (spec.false_reject_loss, 0.0),
        ),
        maximize=False,
    )


@dataclass(frozen=True)
class ConformityRetestValue:
    """Value of a retest recorded in classes, by preposterior analysis.

    Args:
        problem: The conformity decision problem at the current posterior.
        analysis: Its preposterior analysis of the classified retest.
        cuts: Increasing class boundaries of the retest reading.
        likelihoods: ``likelihoods[state][class] = P(class | state)`` for the
            states ``conforming`` and ``nonconforming``.
        action_now: Best terminal action without a retest.
        evpi: Expected value of perfect information, in loss units.
        evsi: Expected value of the classified retest, in loss units.
        continuous_evsi: Value of the retest read as a continuous number
            (from :func:`three_action_decision`), the upper bound of
            ``evsi``.
        net_value: ``evsi`` minus the retest cost of the specification.
        retest_cost: The cost used.

    References:
        [EQ-MEAS-VOI-013].

    """

    problem: DecisionProblem
    analysis: PreposteriorAnalysis
    cuts: tuple[float, ...]
    likelihoods: tuple[tuple[float, ...], tuple[float, ...]]
    action_now: str
    evpi: float
    evsi: float
    continuous_evsi: float
    net_value: float
    retest_cost: float


@_equation("EQ-MEAS-VOI-009")
@_equation("EQ-MEAS-VOI-013")
@_source("REF-HOWARD-1966", where=None, relation="background")
@_source(
    "REF-JCGM-106-2012",
    where=None,
    review="pending",
    relation="background",
    note=(
        "The guide's binary decision analysis does not supply the discretized "
        "retest value computation used here."
    ),
)
@_scientific_method(
    "uncertis.conformity_retest_value", operation="engineering.risk.retest_value"
)
def conformity_retest_value(
    posterior_mean: float,
    posterior_sd: float,
    spec: ThreeActionSpec,
    cuts: Sequence[float],
) -> ConformityRetestValue:
    """Value a retest whose reading is recorded in classes.

    The retest reads ``y = q + e`` with ``e ~ N(0, r)``, ``r`` the
    ``retest_noise_variance`` of ``spec``, and only the class of ``y``
    between the increasing boundaries ``cuts`` is kept (``len(cuts) + 1``
    classes). The joint law of the state and the class is exact through the
    bivariate normal distribution function with correlation
    ``s / sqrt(s^2 + r)``, and the value comes from
    :meth:`~uncertis.engineering.risk.DecisionProblem.preposterior` of
    :func:`conformity_decision_problem` [EQ-MEAS-VOI-013]. Refining the
    classes increases the value towards the continuous retest of
    [EQ-MEAS-VOI-009]; a coarser record is never worth more.

    Args:
        posterior_mean: Posterior mean of the quantity.
        posterior_sd: Positive posterior standard deviation.
        spec: Limit, side, losses, retest cost and retest noise; the noise
            variance must be positive and finite.
        cuts: Strictly increasing finite class boundaries, at least one.

    Returns:
        The decision problem, its preposterior analysis and the values.

    Raises:
        ValueError: If the posterior is deterministic or effectively
            certain, the retest is perfect or useless, or the cuts are
            invalid.
        ArithmeticError: If a joint probability is clearly negative.

    References:
        [EQ-MEAS-VOI-013], [EQ-MEAS-VOI-009], [REF-HOWARD-1966],
        [REF-JCGM-106-2012].

    """
    m = require_finite_real(posterior_mean, name="posterior_mean")
    s = require_finite_real(posterior_sd, name="posterior_sd")
    if s <= 0.0:
        raise ValueError("posterior_sd must be positive for a retest value")
    r = float(spec.retest_noise_variance)
    if not 0.0 < r < math.inf:
        raise ValueError(
            "retest_noise_variance must be positive and finite for classes"
        )
    edges = [require_finite_real(c, name="cuts") for c in cuts]
    if not edges or any(b <= a for a, b in zip(edges, edges[1:], strict=False)):
        raise ValueError("cuts must be strictly increasing and non-empty")
    p_non = _nonconformity(m, s, spec)
    if not 0.0 < p_non < 1.0:
        raise ValueError("the posterior is effectively certain; nothing to learn")
    sdy = math.sqrt(s * s + r)
    rho = s / sdy
    h = (spec.specification_limit - m) / s
    bounds = [-math.inf, *edges, math.inf]
    below = [
        bivariate_normal_cdf(h, (c - m) / sdy, rho, relative_tail=False) for c in bounds
    ]
    mass = [_STANDARD.cdf((c - m) / sdy) for c in bounds]
    p_low = [b - a for a, b in zip(below[:-1], below[1:], strict=True)]
    p_all = [b - a for a, b in zip(mass[:-1], mass[1:], strict=True)]
    if spec.side == "upper":
        joint_conf = p_low
        joint_non = [t - c for t, c in zip(p_all, p_low, strict=True)]
    else:
        joint_non = p_low
        joint_conf = [t - c for t, c in zip(p_all, p_low, strict=True)]
    if min(joint_conf + joint_non) < -1e-12:
        raise ArithmeticError("a joint class probability is clearly negative")
    conf = [max(v, 0.0) / (1.0 - p_non) for v in joint_conf]
    non = [max(v, 0.0) / p_non for v in joint_non]
    conf = [v / math.fsum(conf) for v in conf]
    non = [v / math.fsum(non) for v in non]
    problem = conformity_decision_problem(m, s, spec)
    labels = tuple(f"class{j}" for j in range(len(bounds) - 1))
    analysis = problem.preposterior(labels, (tuple(conf), tuple(non)))
    continuous = three_action_decision(m, s, spec).retest_information_value
    return ConformityRetestValue(
        problem,
        analysis,
        tuple(edges),
        (tuple(conf), tuple(non)),
        problem.optimal_decision(),
        analysis.evpi,
        analysis.evsi,
        continuous,
        analysis.evsi - spec.retest_cost,
        spec.retest_cost,
    )
