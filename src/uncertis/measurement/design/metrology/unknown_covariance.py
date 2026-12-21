"""Gain with an unknown noise covariance matrix under an inverse-Wishart prior.

:mod:`uncertis.measurement.design.metrology.unknown_scale` treats a noise covariance
known up to one scale ``s`` with an inverse-gamma prior. This module treats ``d``
responses per run whose ``d`` by ``d`` covariance matrix ``Sigma`` is unknown
(EQ-MEAS-DES-110, EQ-MEAS-DES-111, EQ-MEAS-DES-112).

The readings are the rows of ``Y = F B + E`` (``n`` runs, ``d`` responses,
``p`` coefficients per response). The row ``i`` of ``E`` has covariance
``r_i Sigma`` for the known relative variances ``r_i`` of the problem, so the
known part of the noise is ``R = diag(r)`` and the unknown part is ``Sigma``.
The conjugate matrix-normal inverse-Wishart prior is ``Sigma ~
InverseWishart_d(Psi, nu)`` and ``B | Sigma ~ MN(M, V, Sigma)`` (the columns
of ``B - M`` have covariance ``V`` across the coefficients and ``Sigma``
across the responses). Integrating ``Sigma`` out gives matrix-t laws: the data
are ``MT(F M, R + F V F', Psi, nu)`` and, given ``B`` alone, the data are
``MT(F B, R, Psi + Q, nu + p)`` with ``Q = (B - M)' V^-1 (B - M)``. The
expected information gain about ``B`` (``Sigma`` is a nuisance) is the entropy
of the first law minus the average entropy of the second. The logarithm of the
determinant of a matrix-t variable has an expectation that is a sum of
digamma differences (a product of independent beta variables), so the
averages are closed forms. The gains about ``Sigma`` and about ``(B, Sigma)``
follow in the same way. For ``d = 1`` the prior is the inverse gamma
distribution with shape ``a = nu / 2`` and the gains equal those of
:func:`~uncertis.measurement.design.metrology.unknown_scale.unknown_scale_information_gain`
(``Psi = 2 b``); as ``nu`` grows the gain about ``B`` tends to ``d`` times the
known-covariance gain ``1/2 ln det(I + V F' R^-1 F)`` from above, with the
difference ``n p d (d + 1) / (4 nu^2)`` to leading order. All of this is derived
here; the matrix-t density is checked against the multivariate t density for
one run and the entropies against simulation.

A nested Monte Carlo estimate (EQ-MEAS-DES-113) uses only the Gaussian density
given ``(B, Sigma)`` and the conjugate law of ``Sigma`` given ``B``. When the
prior of ``B`` is independent of ``Sigma`` (``B ~ MN(M, V, Omega)`` for a
known ``d`` by ``d`` matrix ``Omega``) the law of the data given ``B`` is still
the matrix-t law ``MT(F B, R, Psi, nu)`` with a constant entropy, but the
marginal law of the data is not a matrix-t law and has no closed form; the
gain is then estimated by simulation of the outer pair and an inner average
of the matrix-t density over prior draws of ``B`` (EQ-MEAS-DES-114).

Main entry points:
    ``wishart_noise_information_gain``: closed-form gains about ``B``, about
        ``Sigma`` and about ``(B, Sigma)``.
    ``wishart_excess_leading_term``: the leading term of the gain about ``B``
        minus the known-covariance gain for a large number of degrees of
        freedom.
    ``matrix_t_log_density``: the log density of a matrix-t law.
    ``nested_wishart_noise_gain``: nested Monte Carlo estimate of the gain
        about ``B`` in the conjugate model.
    ``independent_prior_noise_gain``: simulated gain about ``B`` when the
        prior of ``B`` is independent of ``Sigma``.

Assumptions:
    Linear-Gaussian readings with known relative variances per run, an
    inverse-Wishart prior with ``nu > d - 1``, and (for the closed forms) the
    conjugate matrix-normal prior of the coefficients.

Common pitfalls:
    - ``V`` is relative to the noise covariance: given ``Sigma`` the
      covariance of one response column of ``B`` is ``V`` times the matching
      diagonal entry of ``Sigma``.
    - The gain about ``B`` depends on ``Psi`` and on the prior mean ``M``
      through nothing but the dimension ``d``; they matter for the estimators
      and not for the closed form.
    - The degrees of freedom must exceed ``d - 1`` for the prior to be
      proper; the gains are large and the mean of ``Sigma`` does not exist for
      ``nu <= d + 1``.
    - The nested estimate has an inner-sample bias of order ``1 / M`` of
      undetermined sign that the reported standard error omits.

References:
    [REF-ANDERSON-2003], [REF-SMITH-HOCKING-1972], [REF-LINDLEY-1956],
    [REF-CHALONER-VERDINELLI-1995], [REF-RYAN-2003].

"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core.random_streams import RandomStream, resolve_stream
from uncertis.core.validation import (
    require_finite_real,
    require_non_negative_integer,
)
from uncertis.measurement.design._shared import log_mean_exp as _log_mean_exp
from uncertis.measurement.design.bayesian.expected_gain import (
    linear_gaussian_information_gain,
)
from uncertis.measurement.design.metrology.gain import MeasurementAwareDesignProblem
from uncertis.measurement.design.optimal.classical import ExactDesign
from uncertis.numerics.linalg import (
    Matrix,
    Vector,
    as_matrix,
    as_vector,
    cholesky,
    inverse_spd,
    log_det_spd,
)
from uncertis.numerics.special.polygamma import digamma
from uncertis.stats.multivariate.wishart import multivariate_log_gamma

__all__ = [
    "WishartGainEstimate",
    "WishartNoiseGain",
    "independent_prior_noise_gain",
    "matrix_t_log_density",
    "nested_wishart_noise_gain",
    "wishart_excess_leading_term",
    "wishart_noise_information_gain",
]

_LOG_2PI = math.log(2.0 * math.pi)


# ---------------------------------------------------------------------------
# Validation and small dense helpers
# ---------------------------------------------------------------------------


@_equation("EQ-MEAS-DES-110")
def _run_points(design: Sequence[object] | ExactDesign) -> tuple[Vector, ...]:
    """Return the run points of a design as tuples of floats.

    References:
        [EQ-MEAS-DES-110]. No equation is evaluated.

    """
    if isinstance(design, ExactDesign):
        return design.runs()
    points = []
    for value in design:
        if isinstance(value, Sequence) and not isinstance(value, str):
            points.append(tuple(float(x) for x in value))
        else:
            points.append((float(value),))  # type: ignore[arg-type]
    return tuple(points)


@_equation("EQ-MEAS-DES-110")
def _spd(values: Sequence[Sequence[float]], name: str) -> Matrix:
    """Return a symmetric positive-definite square matrix.

    References:
        [EQ-MEAS-DES-110]. No equation is evaluated.

    """
    matrix = as_matrix(values, name=name)
    size = len(matrix)
    if any(len(row) != size for row in matrix):
        raise ValueError(f"{name} must be square")
    for i in range(size):
        for j in range(i):
            tolerance = 1e-12 * (1.0 + abs(matrix[i][j]) + abs(matrix[j][i]))
            if abs(matrix[i][j] - matrix[j][i]) > tolerance:
                raise ValueError(f"{name} must be symmetric")
    cholesky(matrix)
    return matrix


@dataclass(frozen=True, slots=True)
class _Setup:
    """Validated inputs of the gain functions.

    References:
        [EQ-MEAS-DES-110]. No equation is evaluated.

    """

    rows: Matrix
    variances: Vector
    prior: Matrix
    scale: Matrix
    dof: float


@_equation("EQ-MEAS-DES-110")
def _setup(
    problem: MeasurementAwareDesignProblem,
    design: Sequence[object] | ExactDesign,
    prior_covariance: Sequence[Sequence[float]],
    scale: Sequence[Sequence[float]],
    dof: float,
) -> _Setup:
    """Validate the problem, the design, the prior and the degrees of freedom.

    References:
        [EQ-MEAS-DES-110]. No equation is evaluated beyond validation.

    """
    if not isinstance(problem, MeasurementAwareDesignProblem):
        raise TypeError("problem must be a MeasurementAwareDesignProblem")
    points = _run_points(design)
    if not points:
        raise ValueError("design must contain at least one run")
    rows = tuple(as_vector(problem.basis(p), name="basis value") for p in points)
    width = len(rows[0])
    if width == 0 or any(len(r) != width for r in rows):
        raise ValueError("the basis must return the same positive length everywhere")
    variances = tuple(problem.variance_at(p) for p in points)
    prior = _spd(prior_covariance, "prior_covariance")
    if len(prior) != width:
        raise ValueError("prior_covariance must match the basis length")
    psi = _spd(scale, "scale")
    nu = require_finite_real(dof, name="dof")
    if not nu > len(psi) - 1:
        raise ValueError("dof must exceed the number of responses minus one")
    return _Setup(rows, variances, prior, psi, nu)


@_equation("EQ-MEAS-DES-110")
def _lgamma_d(value: float, responses: int) -> float:
    """Return the multivariate log-gamma function ``ln Gamma_d(value)``.

    References:
        [EQ-MEAS-DES-110]. Evaluates ``ln Gamma_d``.

    """
    return multivariate_log_gamma(value, responses)


@_equation("EQ-MEAS-DES-111")
def _digamma_sum(dof: float, responses: int, extra: float) -> float:
    """Return ``D(nu; m) = sum_i [psi((nu - i + m) / 2) - psi((nu - i) / 2)]``.

    The sum runs over ``i = 0, ..., d - 1`` and ``m = extra``; it is the
    expectation of ``ln det(I + W^-1 T)`` for an inverse-Wishart ``S`` and
    ``T | S`` Wishart with ``m`` degrees of freedom.

    References:
        [EQ-MEAS-DES-111].

    """
    return math.fsum(
        digamma(0.5 * (dof - i + extra)) - digamma(0.5 * (dof - i))
        for i in range(responses)
    )


@_equation("EQ-MEAS-DES-111")
def _matrix_t_entropy_core(dof: float, runs: int, responses: int) -> float:
    """Return the entropy of ``MT(0, I, I, nu)`` without its scale terms.

    This is ``-ln K + (nu + n) / 2 D(nu; n)`` with
    ``K = pi^(-n d / 2) Gamma_d((nu + n) / 2) / Gamma_d(nu / 2)``; the entropy
    of ``MT(M, A, W, nu)`` is this plus ``d / 2 ln det A + n / 2 ln det W``.

    References:
        [EQ-MEAS-DES-111]. Evaluates the matrix-t entropy.

    """
    log_k = (
        -0.5 * runs * responses * math.log(math.pi)
        + _lgamma_d(0.5 * (dof + runs), responses)
        - _lgamma_d(0.5 * dof, responses)
    )
    return -log_k + 0.5 * (dof + runs) * _digamma_sum(dof, responses, runs)


# ---------------------------------------------------------------------------
# Closed forms
# ---------------------------------------------------------------------------


@_equation("EQ-MEAS-DES-110")
@_source("REF-ANDERSON-2003", where=None, relation="background")
@_source("REF-SMITH-HOCKING-1972", where=None, relation="background")
@_scientific_method(
    "uncertis.matrix_t_log_density", operation="stats.distribution.log_density"
)
def matrix_t_log_density(
    value: Sequence[Sequence[float]],
    mean: Sequence[Sequence[float]],
    row_scale: Sequence[Sequence[float]],
    column_scale: Sequence[Sequence[float]],
    dof: float,
) -> float:
    """Return the log density of the matrix-t law ``MT(M, A, W, nu)``.

    The law of ``Y | S ~ MN(M, A, S)`` with ``S ~ InverseWishart_d(W, nu)``
    has the density ``pi^(-n d / 2) Gamma_d((nu + n) / 2) / Gamma_d(nu / 2)
    |A|^(-d / 2) |W|^(nu / 2) |W + (Y - M)' A^-1 (Y - M)|^(-(nu + n) / 2)``
    (derived here by integrating ``S`` out). For ``n = 1`` it is the density of
    a multivariate t law with ``nu - d + 1`` degrees of freedom.

    Args:
        value: The ``n`` by ``d`` point ``Y``.
        mean: The ``n`` by ``d`` mean ``M``.
        row_scale: The ``n`` by ``n`` positive-definite matrix ``A``.
        column_scale: The ``d`` by ``d`` positive-definite matrix ``W``.
        dof: Degrees of freedom ``nu > d - 1``.

    Returns:
        The log density.

    Raises:
        ValueError: If the shapes disagree or a matrix is not positive
            definite.

    Equation:
        [EQ-MEAS-DES-110].

    References:
        [REF-ANDERSON-2003], [REF-SMITH-HOCKING-1972].

    """
    y = as_matrix(value, name="value")
    m = as_matrix(mean, name="mean")
    a = _spd(row_scale, "row_scale")
    w = _spd(column_scale, "column_scale")
    n, d = len(y), len(y[0])
    if len(m) != n or any(len(row) != d for row in m) or len(a) != n or len(w) != d:
        raise ValueError("value, mean, row_scale and column_scale must agree")
    nu = require_finite_real(dof, name="dof")
    if not nu > d - 1:
        raise ValueError("dof must exceed the number of responses minus one")
    lower = cholesky(a)
    white = _forward_columns(
        lower, tuple(tuple(y[i][j] - m[i][j] for j in range(d)) for i in range(n))
    )
    total = tuple(
        tuple(
            w[j][k] + math.fsum(white[i][j] * white[i][k] for i in range(n))
            for k in range(d)
        )
        for j in range(d)
    )
    log_k = (
        -0.5 * n * d * math.log(math.pi)
        + _lgamma_d(0.5 * (nu + n), d)
        - _lgamma_d(0.5 * nu, d)
    )
    return (
        log_k
        - 0.5 * d * log_det_spd(a)
        + 0.5 * nu * log_det_spd(w)
        - 0.5 * (nu + n) * log_det_spd(total)
    )


@_equation("EQ-MEAS-DES-110")
def _forward_columns(lower: Matrix, rhs: Matrix) -> Matrix:
    """Return ``L^-1 Z`` for a lower-triangular ``L`` by forward substitution.

    References:
        [EQ-MEAS-DES-110]. Solves the triangular system.

    """
    n = len(lower)
    d = len(rhs[0])
    out = [[0.0] * d for _ in range(n)]
    for j in range(d):
        for i in range(n):
            acc = rhs[i][j] - math.fsum(lower[i][k] * out[k][j] for k in range(i))
            out[i][j] = acc / lower[i][i]
    return tuple(tuple(row) for row in out)


@dataclass(frozen=True, slots=True)
class WishartNoiseGain:
    """Expected information gains of a design with an unknown noise covariance.

    Args:
        theta: Gain about the coefficient matrix ``B`` with ``Sigma`` a
            nuisance (nats).
        covariance: Gain about ``Sigma`` (nats); it does not depend on the
            design points, only on ``runs``, ``responses`` and ``dof``.
        joint: Gain about ``(B, Sigma)`` jointly (nats).
        known_noise: Gain about ``B`` when ``Sigma`` is known,
            ``d / 2 ln det(I + V F' R^-1 F)`` (nats).
        penalty: ``known_noise - theta`` (it can be negative); it depends only
            on ``runs``, ``parameters``, ``responses`` and ``dof``.
        runs: Number of runs ``n``.
        parameters: Number of coefficients ``p`` per response.
        responses: Number of responses ``d``.
        dof: Degrees of freedom ``nu`` of the inverse-Wishart prior.

    Equation:
        [EQ-MEAS-DES-111].

    References:
        [REF-LINDLEY-1956], [REF-CHALONER-VERDINELLI-1995].

    """

    theta: float
    covariance: float
    joint: float
    known_noise: float
    penalty: float
    runs: int
    parameters: int
    responses: int
    dof: float


@_equation("EQ-MEAS-DES-111")
@_source("REF-ANDERSON-2003", where=None, relation="background")
@_source(
    "REF-CHALONER-VERDINELLI-1995",
    where="Section 2.2, Eq. (3), p. 277",
    review="locator_checked",
    relation="background",
    note=(
        "Gives the information objective. The log determinant and digamma "
        "identities for an unknown noise covariance are not established by this "
        "passage."
    ),
)
@_source(
    "REF-LINDLEY-1956",
    where=(
        "Section 3, Definition 2 and Eq. (11); Section 6, p. 100 (1959 Russian "
        "translation)"
    ),
    review="locator_checked",
    relation="background",
    note=(
        "Gives the entropy identity and the known-covariance Gaussian "
        "comparison. Unknown Wishart covariance, its integrated gains and "
        "excess are derived separately."
    ),
)
@_scientific_method(
    "uncertis.wishart_noise_information_gain",
    operation="measurement.design.noise_information_gain",
)
def wishart_noise_information_gain(
    problem: MeasurementAwareDesignProblem,
    design: Sequence[object] | ExactDesign,
    prior_covariance: Sequence[Sequence[float]],
    scale: Sequence[Sequence[float]],
    dof: float,
) -> WishartNoiseGain:
    """Return the closed-form gains with an unknown noise covariance matrix.

    With ``G = 1/2 ln det(I + V F' R^-1 F)``, ``h(nu) = -ln K(nu) + (nu + n) / 2
    D(nu; n)`` (the entropy of a standard matrix-t law of ``n`` by ``d``
    points), the gain about ``B`` is ``d G + h(nu) - h(nu + p) - n / 2 D(nu;
    p)``, the gain about ``Sigma`` is ``h(nu) - n d / 2 ln(2 pi e) + n / 2 (d
    ln 2 + sum_i psi((nu - i) / 2))`` and the gain about ``(B, Sigma)`` is
    their sum with ``d G`` (derived here). None depends on ``scale`` beyond its
    size ``d``, or on the prior mean.

    Args:
        problem: Candidates, basis and noise variance (``R``).
        design: Run points (repeats allowed) or an exact design.
        prior_covariance: Relative prior covariance ``V`` of the coefficients.
        scale: Scale matrix ``Psi`` of the inverse-Wishart prior (``d`` by
            ``d``).
        dof: Degrees of freedom ``nu > d - 1``.

    Returns:
        The gains and the penalty against the known-covariance gain.

    Raises:
        ValueError: If the design is empty or a matrix or value is invalid.

    Equation:
        [EQ-MEAS-DES-111].

    References:
        [REF-LINDLEY-1956], [REF-CHALONER-VERDINELLI-1995],
        [REF-ANDERSON-2003].

    """
    s = _setup(problem, design, prior_covariance, scale, dof)
    n, p, d = len(s.rows), len(s.rows[0]), len(s.scale)
    nu = s.dof
    base = linear_gaussian_information_gain(
        s.rows, s.prior, noise_variances=s.variances
    )
    known = d * base
    core = _matrix_t_entropy_core(nu, n, d)
    theta = (
        known
        + core
        - _matrix_t_entropy_core(nu + p, n, d)
        - 0.5 * n * _digamma_sum(nu, d, p)
    )
    covariance = (
        core
        - 0.5 * n * d * (_LOG_2PI + 1.0)
        + 0.5
        * n
        * (d * math.log(2.0) + math.fsum(digamma(0.5 * (nu - i)) for i in range(d)))
    )
    return WishartNoiseGain(
        theta=theta,
        covariance=covariance,
        joint=covariance + known,
        known_noise=known,
        penalty=known - theta,
        runs=n,
        parameters=p,
        responses=d,
        dof=nu,
    )


@_equation("EQ-MEAS-DES-112")
@_source(
    "REF-LINDLEY-1956",
    where=None,
    review="pending",
    relation="background",
    note=(
        "The Gaussian example assumes known noise covariance and supplies no "
        "Wishart mixing, large-degrees-of-freedom expansion, or leading "
        "coefficient."
    ),
)
@_scientific_method(
    "uncertis.wishart_excess_leading_term",
    operation="measurement.design.unknown_covariance_gain",
)
def wishart_excess_leading_term(
    runs: int, parameters: int, responses: int, dof: float
) -> float:
    """Return ``n p d (d + 1) / (4 nu^2)``, the large-``nu`` excess of the gain.

    The gain about ``B`` with an inverse-Wishart prior exceeds the
    known-covariance gain ``d G`` by this amount to leading order in
    ``1 / nu``; the relative error of the leading term is of order ``1 / nu``
    (derived here; the coefficient was found by a 40-digit evaluation of the
    closed form of :func:`wishart_noise_information_gain` for several
    ``(n, p, d)`` and is checked in the tests).

    Args:
        runs: Number of runs ``n``.
        parameters: Number of coefficients ``p``.
        responses: Number of responses ``d``.
        dof: Degrees of freedom ``nu > 0``.

    Returns:
        The leading term in nats.

    Raises:
        ValueError: If a count is not positive or ``dof`` is not positive.

    Equation:
        [EQ-MEAS-DES-112].

    References:
        [REF-LINDLEY-1956].

    """
    n = require_non_negative_integer(runs, name="runs")
    p = require_non_negative_integer(parameters, name="parameters")
    d = require_non_negative_integer(responses, name="responses")
    nu = require_finite_real(dof, name="dof")
    if n < 1 or p < 1 or d < 1 or not nu > 0.0:
        raise ValueError("counts and dof must be positive")
    return n * p * d * (d + 1) / (4.0 * nu * nu)


# ---------------------------------------------------------------------------
# Simulation helpers
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class WishartGainEstimate:
    """Monte Carlo estimate of a gain with an unknown noise covariance.

    Args:
        value: Mean over the outer draws.
        standard_error: Monte Carlo standard error over the outer draws.
        outer: Number of outer draws.
        inner: Number of inner draws for each density.
        conditional_mean: Mean over the outer draws of the log density of the
            data given ``B`` (the negative average conditional entropy).
        conditional_standard_error: Monte Carlo standard error of
            ``conditional_mean``.

    Equation:
        [EQ-MEAS-DES-113].

    References:
        [REF-RYAN-2003], [REF-CHALONER-VERDINELLI-1995].

    """

    value: float
    standard_error: float
    outer: int
    inner: int
    conditional_mean: float
    conditional_standard_error: float


@_source("REF-SMITH-HOCKING-1972", where=None, relation="background")
def _bartlett(generator: random.Random, size: int, dof: float) -> Matrix:
    """Return the lower Bartlett factor ``A`` of ``Wishart_size(I, dof)``.

    References:
        [REF-SMITH-HOCKING-1972]. No equation of the registry is evaluated.

    """
    rows = []
    for i in range(size):
        row = [generator.gauss(0.0, 1.0) for _ in range(i)]
        row.append(math.sqrt(2.0 * generator.gammavariate(0.5 * (dof - i), 1.0)))
        row.extend(0.0 for _ in range(size - i - 1))
        rows.append(tuple(row))
    return tuple(rows)


@_source("REF-SMITH-HOCKING-1972", where=None, relation="background")
def _lower_product(left: Matrix, right: Matrix) -> Matrix:
    """Return the product of two lower-triangular matrices.

    References:
        [REF-SMITH-HOCKING-1972]. No equation of the registry is evaluated.

    """
    size = len(left)
    return tuple(
        tuple(
            math.fsum(left[i][k] * right[k][j] for k in range(j, i + 1))
            if j <= i
            else 0.0
            for j in range(size)
        )
        for i in range(size)
    )


@_equation("EQ-MEAS-DES-113")
def _precision_factor(generator: random.Random, base: Matrix, dof: float) -> Matrix:
    """Return the lower factor ``G`` of a precision ``G G' = Sigma^-1``.

    ``base`` is the lower Cholesky factor of the Wishart scale matrix
    ``Psi^-1`` and ``G G' ~ Wishart(Psi^-1, dof)``, so ``Sigma`` is
    inverse-Wishart with scale ``Psi`` and ``dof`` degrees of freedom.

    References:
        [EQ-MEAS-DES-113]. Draws the precision of the inverse-Wishart law.

    """
    return _lower_product(base, _bartlett(generator, len(base), dof))


@_equation("EQ-MEAS-DES-113")
def _row_solve(gm: Matrix, row: Sequence[float]) -> Vector:
    """Return ``x`` with ``x G = row`` for a lower-triangular ``G``.

    References:
        [EQ-MEAS-DES-113]. Solves the triangular system.

    """
    size = len(gm)
    x = [0.0] * size
    for j in range(size - 1, -1, -1):
        acc = row[j] - math.fsum(x[k] * gm[k][j] for k in range(j + 1, size))
        x[j] = acc / gm[j][j]
    return tuple(x)


@_equation("EQ-MEAS-DES-113")
def _gaussian_log_density(
    white: Matrix, gm: Matrix, half_log_r: float, runs: int
) -> float:
    """Return ``ln N(Y; F B, R (x) Sigma)`` from the whitened residual.

    ``white = R^-1/2 (Y - F B)`` (``n`` by ``d``), ``gm`` the lower factor of
    ``Sigma^-1`` and ``half_log_r = sum_i ln r_i / 2``.

    References:
        [EQ-MEAS-DES-113]. Evaluates the Gaussian log density.

    """
    d = len(gm)
    quad = 0.0
    for row in white:
        quad += math.fsum(
            math.fsum(row[k] * gm[k][j] for k in range(j, d)) ** 2 for j in range(d)
        )
    return (
        -0.5 * runs * d * _LOG_2PI
        - half_log_r * d
        + runs * math.fsum(math.log(gm[k][k]) for k in range(d))
        - 0.5 * quad
    )


@_equation("EQ-MEAS-DES-113")
def _sizes(outer: int, inner: int) -> tuple[int, int]:
    """Validate the numbers of outer and inner draws.

    References:
        [EQ-MEAS-DES-113]. No equation is evaluated.

    """
    n_out = require_non_negative_integer(outer, name="outer")
    n_in = require_non_negative_integer(inner, name="inner")
    if n_out < 2 or n_in < 1:
        raise ValueError("outer must be at least two and inner at least one")
    return n_out, n_in


@_equation("EQ-MEAS-DES-113")
def _summary(
    terms: Sequence[float], conditional: Sequence[float], n_in: int
) -> WishartGainEstimate:
    """Return the mean and standard error of per-draw gain terms.

    References:
        [EQ-MEAS-DES-113]. Evaluates a sample mean and standard error.

    """
    count = len(terms)
    mean = math.fsum(terms) / count
    variance = math.fsum((t - mean) ** 2 for t in terms) / (count - 1)
    cond_mean = math.fsum(conditional) / count
    cond_variance = math.fsum((t - cond_mean) ** 2 for t in conditional) / (count - 1)
    return WishartGainEstimate(
        value=mean,
        standard_error=math.sqrt(variance / count),
        outer=count,
        inner=n_in,
        conditional_mean=cond_mean,
        conditional_standard_error=math.sqrt(cond_variance / count),
    )


@_equation("EQ-MEAS-DES-113")
def _mean_rows(factors: Matrix, x: Matrix) -> Matrix:
    """Return ``F L X`` for the rows ``F L`` and the ``p`` by ``d`` matrix ``X``.

    References:
        [EQ-MEAS-DES-113]. Evaluates the mean of the data.

    """
    p = len(x)
    d = len(x[0])
    return tuple(
        tuple(math.fsum(row[k] * x[k][j] for k in range(p)) for j in range(d))
        for row in factors
    )


@_equation("EQ-MEAS-DES-113")
@_source(
    "REF-CHALONER-VERDINELLI-1995",
    where="Section 2.2, Eq. (3), p. 277",
    review="locator_checked",
    relation="background",
    note=(
        "Gives the underlying expected posterior-to-prior relative entropy. "
        "Wishart conditioning and the nested estimator are outside this "
        "equation."
    ),
)
@_source("REF-RYAN-2003", where=None, relation="background")
@_source("REF-SMITH-HOCKING-1972", where=None, relation="background")
@_scientific_method(
    "uncertis.nested_wishart_noise_gain",
    operation="measurement.design.noise_information_gain",
)
def nested_wishart_noise_gain(
    problem: MeasurementAwareDesignProblem,
    design: Sequence[object] | ExactDesign,
    prior_covariance: Sequence[Sequence[float]],
    scale: Sequence[Sequence[float]],
    dof: float,
    *,
    outer: int = 1000,
    inner: int = 100,
    seed: int | RandomStream | None = 0,
) -> WishartGainEstimate:
    """Estimate the gain about ``B`` by nested Monte Carlo (conjugate prior).

    Each outer draw simulates ``Sigma``, ``B`` and ``Y`` from the prior. The
    density of the data given ``B`` is estimated by averaging the Gaussian
    density ``N(Y; F B, R (x) Sigma')`` over inner draws ``Sigma' ~
    InverseWishart(Psi + Q, nu + p)`` (the conditional law of ``Sigma`` given
    ``B``), and the marginal density by averaging it over inner draws of
    ``(B', Sigma')`` from the prior. No matrix-t density is used. Both log
    estimates are biased by an amount of order ``1 / inner`` of undetermined
    sign; the standard error omits that bias. The prior mean is zero (the
    gain does not depend on it).

    Args:
        problem: Candidates, basis and noise variance.
        design: Run points or an exact design.
        prior_covariance: Relative prior covariance ``V``.
        scale: Scale matrix ``Psi`` of the inverse-Wishart prior.
        dof: Degrees of freedom ``nu > d - 1``.
        outer: Number of outer draws, at least two.
        inner: Number of inner draws, at least one.
        seed: Integer seed or stream.

    Returns:
        The estimate, its standard error and the mean log conditional density.

    Raises:
        ValueError: If a size or a value is invalid.

    Equation:
        [EQ-MEAS-DES-113].

    References:
        [REF-RYAN-2003], [REF-CHALONER-VERDINELLI-1995],
        [REF-SMITH-HOCKING-1972].

    """
    s = _setup(problem, design, prior_covariance, scale, dof)
    n_out, n_in = _sizes(outer, inner)
    n, p, d = len(s.rows), len(s.rows[0]), len(s.scale)
    generator = resolve_stream(seed).child("nested-wishart").generator()
    lower_v = cholesky(s.prior)
    factors = tuple(
        tuple(math.fsum(row[k] * lower_v[k][j] for k in range(j, p)) for j in range(p))
        for row in s.rows
    )
    root_r = tuple(math.sqrt(v) for v in s.variances)
    half_log_r = 0.5 * math.fsum(math.log(v) for v in s.variances)
    base = cholesky(inverse_spd(s.scale))
    terms: list[float] = []
    conditional_terms: list[float] = []
    for _ in range(n_out):
        gm = _precision_factor(generator, base, s.dof)
        x = tuple(
            _row_solve(gm, [generator.gauss(0.0, 1.0) for _ in range(d)])
            for _ in range(p)
        )
        xy = tuple(
            _row_solve(gm, [generator.gauss(0.0, 1.0) for _ in range(d)])
            for _ in range(n)
        )
        mean = _mean_rows(factors, x)
        y = tuple(
            tuple(mean[i][j] + root_r[i] * xy[i][j] for j in range(d)) for i in range(n)
        )
        q = tuple(
            tuple(math.fsum(x[k][a] * x[k][b] for k in range(p)) for b in range(d))
            for a in range(d)
        )
        post = tuple(tuple(s.scale[a][b] + q[a][b] for b in range(d)) for a in range(d))
        post_base = cholesky(inverse_spd(post))
        conditional = []
        for _ in range(n_in):
            gc = _precision_factor(generator, post_base, s.dof + p)
            conditional.append(_gaussian_log_density(xy, gc, half_log_r, n))
        marginal = []
        for _ in range(n_in):
            gi = _precision_factor(generator, base, s.dof)
            xi = tuple(
                _row_solve(gi, [generator.gauss(0.0, 1.0) for _ in range(d)])
                for _ in range(p)
            )
            fitted = _mean_rows(factors, xi)
            white = tuple(
                tuple((y[i][j] - fitted[i][j]) / root_r[i] for j in range(d))
                for i in range(n)
            )
            marginal.append(_gaussian_log_density(white, gi, half_log_r, n))
        terms.append(_log_mean_exp(conditional) - _log_mean_exp(marginal))
        conditional_terms.append(_conditional_log_density(xy, s, post))
    return _summary(terms, conditional_terms, n_in)


@_equation("EQ-MEAS-DES-110")
def _conditional_log_density(white: Matrix, s: _Setup, post: Matrix) -> float:
    """Return ``ln p(Y | B)``, the matrix-t log density of the data given ``B``.

    The law of the data given ``B`` is ``MT(F B, R, Psi + Q, nu + p)``; with
    ``white = R^-1/2 (Y - F B)`` the log density is evaluated at that point.

    References:
        [EQ-MEAS-DES-110].

    """
    n, d = len(white), len(post)
    p = len(s.rows[0])
    half_log_r = 0.5 * math.fsum(math.log(v) for v in s.variances)
    total = tuple(
        tuple(
            post[j][k] + math.fsum(white[i][j] * white[i][k] for i in range(n))
            for k in range(d)
        )
        for j in range(d)
    )
    nu = s.dof + p
    log_k = (
        -0.5 * n * d * math.log(math.pi)
        + _lgamma_d(0.5 * (nu + n), d)
        - _lgamma_d(0.5 * nu, d)
    )
    return (
        log_k
        - d * half_log_r
        + 0.5 * nu * log_det_spd(post)
        - 0.5 * (nu + n) * log_det_spd(total)
    )


@_equation("EQ-MEAS-DES-114")
@_source(
    "REF-CHALONER-VERDINELLI-1995",
    where="Section 2.2, Eq. (3), p. 277",
    review="locator_checked",
    relation="background",
    note=(
        "Gives the underlying expected information objective. The independent "
        "prior for regression coefficients and noise covariance needs a "
        "separate source."
    ),
)
@_source("REF-RYAN-2003", where=None, relation="background")
@_scientific_method(
    "uncertis.independent_prior_noise_gain",
    operation="measurement.design.noise_information_gain",
)
def independent_prior_noise_gain(
    problem: MeasurementAwareDesignProblem,
    design: Sequence[object] | ExactDesign,
    prior_covariance: Sequence[Sequence[float]],
    response_covariance: Sequence[Sequence[float]],
    scale: Sequence[Sequence[float]],
    dof: float,
    *,
    outer: int = 1000,
    inner: int = 200,
    seed: int | RandomStream | None = 0,
) -> WishartGainEstimate:
    """Estimate the gain about ``B`` when the prior of ``B`` ignores ``Sigma``.

    Here ``B ~ MN(0, V, Omega)`` is independent of ``Sigma ~
    InverseWishart_d(Psi, nu)``. Given ``B`` the data follow the matrix-t law
    ``MT(F B, R, Psi, nu)`` whose entropy does not depend on ``B``, but the
    marginal density of the data, the average of that law over ``B``, has no
    closed form. Each outer draw simulates ``(B, Sigma, Y)``; the log density
    given ``B`` is exact and the marginal density is the average of the
    matrix-t density over ``inner`` fresh draws of ``B'`` (derived here). The
    log of the average is biased by order ``1 / inner``; the standard error
    omits that bias.

    Args:
        problem: Candidates, basis and noise variance.
        design: Run points or an exact design.
        prior_covariance: Prior covariance ``V`` of the coefficients.
        response_covariance: Prior covariance ``Omega`` across the responses
            (``d`` by ``d``).
        scale: Scale matrix ``Psi`` of the inverse-Wishart prior.
        dof: Degrees of freedom ``nu > d - 1``.
        outer: Number of outer draws, at least two.
        inner: Number of inner draws, at least one.
        seed: Integer seed or stream.

    Returns:
        The estimate, its standard error and the mean log conditional density.

    Raises:
        ValueError: If a size or a value is invalid.

    Equation:
        [EQ-MEAS-DES-114].

    References:
        [REF-RYAN-2003], [REF-CHALONER-VERDINELLI-1995].

    """
    s = _setup(problem, design, prior_covariance, scale, dof)
    omega = _spd(response_covariance, "response_covariance")
    n_out, n_in = _sizes(outer, inner)
    n, p, d = len(s.rows), len(s.rows[0]), len(s.scale)
    if len(omega) != d:
        raise ValueError("response_covariance must match the size of scale")
    generator = resolve_stream(seed).child("independent-wishart").generator()
    lower_v = cholesky(s.prior)
    lower_o = cholesky(omega)
    root_r = tuple(math.sqrt(v) for v in s.variances)
    factors = tuple(
        tuple(math.fsum(row[k] * lower_v[k][j] for k in range(j, p)) for j in range(p))
        for row in s.rows
    )
    base = cholesky(inverse_spd(s.scale))
    log_k = (
        -0.5 * n * d * math.log(math.pi)
        + _lgamma_d(0.5 * (s.dof + n), d)
        - _lgamma_d(0.5 * s.dof, d)
    )
    half_log_r = 0.5 * math.fsum(math.log(v) for v in s.variances)
    log_psi = log_det_spd(s.scale)

    def matrix_t(white: Matrix) -> float:
        """Return ``ln MT(Y; F B, R, Psi, nu)`` from ``R^-1/2 (Y - F B)``.

        References:
            [EQ-MEAS-DES-114].

        """
        total = tuple(
            tuple(
                s.scale[j][k] + math.fsum(white[i][j] * white[i][k] for i in range(n))
                for k in range(d)
            )
            for j in range(d)
        )
        return (
            log_k
            - d * half_log_r
            + 0.5 * s.dof * log_psi
            - 0.5 * (s.dof + n) * log_det_spd(total)
        )

    def draw_mean() -> Matrix:
        """Return ``F B`` for ``B ~ MN(0, V, Omega)``.

        References:
            [EQ-MEAS-DES-114].

        """
        raw = tuple(
            tuple(generator.gauss(0.0, 1.0) for _ in range(d)) for _ in range(p)
        )
        x = tuple(
            tuple(
                math.fsum(raw[k][a] * lower_o[b][a] for a in range(d)) for b in range(d)
            )
            for k in range(p)
        )
        return _mean_rows(factors, x)

    terms: list[float] = []
    conditional_terms: list[float] = []
    for _ in range(n_out):
        gm = _precision_factor(generator, base, s.dof)
        xy = tuple(
            _row_solve(gm, [generator.gauss(0.0, 1.0) for _ in range(d)])
            for _ in range(n)
        )
        mean = draw_mean()
        y = tuple(
            tuple(mean[i][j] + root_r[i] * xy[i][j] for j in range(d)) for i in range(n)
        )
        given = matrix_t(xy)
        marginal = []
        for _ in range(n_in):
            fitted = draw_mean()
            white = tuple(
                tuple((y[i][j] - fitted[i][j]) / root_r[i] for j in range(d))
                for i in range(n)
            )
            marginal.append(matrix_t(white))
        terms.append(given - _log_mean_exp(marginal))
        conditional_terms.append(given)
    return _summary(terms, conditional_terms, n_in)
