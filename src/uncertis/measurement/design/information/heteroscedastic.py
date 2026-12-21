"""Fisher information of a heteroscedastic Gaussian measurement model.

Experimental.

The classical linear-Gaussian design criteria assume a noise standard
deviation that does not depend on the parameters. Many instruments have a
noise that grows with the reading (a constant relative error, a Poisson-like
spread, a floor plus a proportional part), so the standard deviation is a
function of the mean, and then the spread of a reading carries information
about the parameters too. This module gives the exact Fisher information of

``y_j ~ N(mu(theta; d_j), sigma(theta; d_j)^2)``, independent over ``j``,

with the parameter vector ``theta`` of length ``p`` (the mean parameters and,
if wanted, noise parameters), and a design that picks the points ``d_j``.
Every formula is derived here and checked by an independent route in the
tests (the dense information of the joint Gaussian density, the score
against finite differences of the log density and by simulation); no source
was read for it. The Gaussian score and information identities are classical
and were not read.

Information (EQ-MEAS-DES-104). Reading ``j`` contributes

``I_j = (grad mu)(grad mu)' / sigma^2 + 2 (grad sigma)(grad sigma)' /
sigma^2``,

the *mean part* and the *variance part*; the information of a design is the
sum over its readings. When ``sigma`` does not depend on ``theta`` the
variance part is zero and the total is ``J' R^-1 J``, the homoscedastic
result.

Noise as a function of the mean (EQ-MEAS-DES-105). If ``sigma = s(mu; phi,
d)`` with the mean ``mu(theta_1; d)`` and noise parameters ``phi``, the chain
rule gives, for the mean parameters, the factor ``(1 + 2 s_mu^2)`` on the
mean part (a noise that grows with the mean *adds* information about the
mean), and for the noise parameters ``2 s_phi s_phi' / sigma^2``;
:func:`noise_of_mean` builds such a model.

Score (EQ-MEAS-DES-106). The score of one record is

``sum_j [ (y_j - mu_j) grad mu_j / sigma_j^2 + ((y_j - mu_j)^2 / sigma_j^3 -
1 / sigma_j) grad sigma_j ]``,

with mean zero and covariance equal to the information at the true
parameter.

Design (EQ-MEAS-DES-107). :func:`best_heteroscedastic_design` picks, among
all multisets of ``n`` candidate points, the one that maximises
``ln det I`` (D) or minimises ``tr I^-1`` (A), by exhaustive enumeration.

Main entry points:
    ``HeteroscedasticModel``: mean and noise functions of ``(theta, d)``.
    ``noise_of_mean``: a model whose noise is a function of the mean.
    ``heteroscedastic_information``: the information split into its parts.
    ``heteroscedastic_score``: the score of one record.
    ``best_heteroscedastic_design``: exhaustive D or A design.

Assumptions:
    Independent Gaussian readings with a positive standard deviation; the
    derivatives are analytic when given and four-point central differences
    otherwise.

Common pitfalls:
    - The variance part is not a refinement of the noise level: a noise that
      depends on the parameters changes which design points are informative,
      so a design chosen for constant noise is not optimal here.
    - The Fisher information of a model with the standard deviation as a free
      parameter has the entry ``2 n / sigma^2`` for it, not ``n / sigma^2``.
    - A design whose information is singular has criterion value
      ``-inf`` (D) or ``inf`` (A) and is never selected unless every
      candidate is singular.

Layer: ``design`` (5).

Guide: docs/foundations/measurement-and-calibration.md

References:
    [REF-CHALONER-VERDINELLI-1995]. This general reference was not read for
    this module; every formula above is derived here and checked by an
    independent route in the tests.

"""

from __future__ import annotations

import itertools
import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.core.validation import (
    require_finite_real,
    require_non_negative_integer,
)
from uncertis.measurement._shared import add as _add
from uncertis.numerics.linalg import (
    Matrix,
    Vector,
    as_vector,
    cholesky,
    inverse_spd,
    log_det_spd,
)

__all__ = [
    "HeteroscedasticDesign",
    "HeteroscedasticInformation",
    "HeteroscedasticModel",
    "best_heteroscedastic_design",
    "heteroscedastic_information",
    "heteroscedastic_log_density",
    "heteroscedastic_score",
    "noise_of_mean",
    "point_information",
    "simulate_readings",
]

GradientFunction = Callable[[Vector, float], Sequence[float]]
_MAX_DESIGNS = 200_000
_CRITERIA = ("D", "A")


@dataclass(frozen=True, slots=True)
class HeteroscedasticModel:
    """A Gaussian measurement model with a parameter-dependent spread.

    Reading ``j`` at design point ``d`` is ``N(mean(theta, d), noise_sd(theta,
    d)^2)``.

    Attributes:
        mean: ``(theta, d) -> mu``.
        noise_sd: ``(theta, d) -> sigma``, positive.
        dimension: Length ``p`` of ``theta``.
        mean_gradient: Optional exact ``(theta, d) -> grad mu``.
        noise_gradient: Optional exact ``(theta, d) -> grad sigma``.
        step: Relative step of the four-point central differences used for a
            missing gradient.

    References:
        [EQ-MEAS-DES-104]. No mathematical equation is evaluated.

    """

    mean: Callable[[Vector, float], float]
    noise_sd: Callable[[Vector, float], float]
    dimension: int
    mean_gradient: GradientFunction | None = None
    noise_gradient: GradientFunction | None = None
    step: float = 1e-3

    @_equation("EQ-MEAS-DES-104")
    def __post_init__(self) -> None:
        """Validate the callables, the dimension and the step.

        Raises:
            TypeError: If ``mean`` or ``noise_sd`` is not callable.
            ValueError: For a non-positive dimension or step.

        References:
            [EQ-MEAS-DES-104]. No mathematical equation is evaluated.

        """
        if not callable(self.mean) or not callable(self.noise_sd):
            raise TypeError("mean and noise_sd must be callable")
        if require_non_negative_integer(self.dimension, name="dimension") < 1:
            raise ValueError("dimension must be at least 1")
        if require_finite_real(self.step, name="step") <= 0.0:
            raise ValueError("step must be positive")

    @_equation("EQ-MEAS-DES-104")
    def _theta(self, theta: Sequence[float]) -> Vector:
        """Validate a parameter vector.

        Args:
            theta: Parameter vector.

        Returns:
            The vector as a tuple.

        Raises:
            ValueError: If its length is not ``dimension``.

        References:
            [EQ-MEAS-DES-104]. No mathematical equation is evaluated.

        """
        vector = as_vector(theta, name="theta")
        if len(vector) != self.dimension:
            raise ValueError("theta must have length dimension")
        return vector

    @_equation("EQ-MEAS-DES-104")
    def moments(self, theta: Sequence[float], d: float) -> tuple[float, float]:
        """Return the mean and the standard deviation of a reading.

        Args:
            theta: Parameter vector.
            d: Design point.

        Returns:
            ``(mu, sigma)``.

        Raises:
            ValueError: If ``sigma`` is not positive and finite.

        References:
            [EQ-MEAS-DES-104]. No mathematical equation is evaluated.

        """
        point = self._theta(theta)
        mu = require_finite_real(self.mean(point, d), name="mean")
        sigma = require_finite_real(self.noise_sd(point, d), name="noise_sd")
        if sigma <= 0.0:
            raise ValueError("noise_sd must be positive")
        return mu, sigma

    @_equation("EQ-MEAS-DES-104")
    def _derivative(
        self,
        function: Callable[[Vector, float], float],
        exact: GradientFunction | None,
        theta: Vector,
        d: float,
    ) -> Vector:
        """Return the gradient of a function of ``theta``.

        Args:
            function: Scalar function ``(theta, d) -> value``.
            exact: Optional exact gradient.
            theta: Parameter vector.
            d: Design point.

        Returns:
            Exact values, or the four-point central differences
            ``[8 (f(x + h) - f(x - h)) - (f(x + 2h) - f(x - 2h))] / (12 h)``
            with ``h = step max(1, |x_i|)``.

        Raises:
            ValueError: If an exact gradient has the wrong length.

        References:
            [EQ-MEAS-DES-104]. The four-point stencil is classical, not read.

        """
        if exact is not None:
            out = tuple(
                require_finite_real(v, name="gradient") for v in exact(theta, d)
            )
            if len(out) != self.dimension:
                raise ValueError("gradient must have length dimension")
            return out
        values = []
        for i in range(self.dimension):
            h = self.step * max(1.0, abs(theta[i]))

            def at(shift: float, index: int = i) -> float:
                """Return the function with coordinate ``index`` shifted.

                References:
                    [EQ-MEAS-DES-104]. No mathematical equation is evaluated.

                """
                moved = (*theta[:index], theta[index] + shift, *theta[index + 1 :])
                return float(function(moved, d))

            values.append(
                (8.0 * (at(h) - at(-h)) - (at(2.0 * h) - at(-2.0 * h))) / (12.0 * h)
            )
        return tuple(values)

    @_equation("EQ-MEAS-DES-104")
    def gradients(self, theta: Sequence[float], d: float) -> tuple[Vector, Vector]:
        """Return the gradients of the mean and of the standard deviation.

        Args:
            theta: Parameter vector.
            d: Design point.

        Returns:
            ``(grad mu, grad sigma)``.

        References:
            [EQ-MEAS-DES-104]. No mathematical equation is evaluated.

        """
        point = self._theta(theta)
        return (
            self._derivative(self.mean, self.mean_gradient, point, d),
            self._derivative(self.noise_sd, self.noise_gradient, point, d),
        )


@dataclass(frozen=True, slots=True)
class HeteroscedasticInformation:
    """The Fisher information of a design, split into its two parts.

    Attributes:
        mean_part: ``sum_j grad mu grad mu' / sigma^2``.
        variance_part: ``sum_j 2 grad sigma grad sigma' / sigma^2``.
        total: ``mean_part + variance_part``.

    References:
        [EQ-MEAS-DES-104]. No mathematical equation is evaluated.

    """

    mean_part: Matrix
    variance_part: Matrix
    total: Matrix


@dataclass(frozen=True, slots=True)
class HeteroscedasticDesign:
    """The best design of an exhaustive search.

    Attributes:
        points: Chosen design points (sorted by candidate order).
        criterion: ``"D"`` or ``"A"``.
        value: ``ln det I`` for D (larger is better) or ``tr I^-1`` for A
            (smaller is better).
        information: Total information of the chosen design.
        evaluated: Number of multisets enumerated.

    References:
        [EQ-MEAS-DES-107]. No mathematical equation is evaluated.

    """

    points: tuple[float, ...]
    criterion: str
    value: float
    information: Matrix
    evaluated: int


@_equation("EQ-MEAS-DES-105")
@_scientific_method(
    "uncertis.noise_of_mean",
    operation="measurement.design.heteroscedastic_model_construction",
)
def noise_of_mean(
    mean: Callable[[Vector, float], float],
    noise: Callable[[float, Vector, float], float],
    *,
    mean_parameters: int,
    noise_parameters: int = 0,
    mean_gradient: GradientFunction | None = None,
    step: float = 1e-3,
) -> HeteroscedasticModel:
    """Build a model whose noise is a function of the mean.

    The parameter vector is ``(theta_1, phi)`` with ``theta_1`` of length
    ``mean_parameters`` (the mean function's argument) and ``phi`` of length
    ``noise_parameters``; ``sigma = noise(mu, phi, d)``.

    Args:
        mean: ``(theta_1, d) -> mu``.
        noise: ``(mu, phi, d) -> sigma``.
        mean_parameters: Length of ``theta_1`` (at least 1).
        noise_parameters: Length of ``phi``.
        mean_gradient: Optional exact ``(theta_1, d) -> grad mu`` (length
            ``mean_parameters``).
        step: Relative central-difference step.

    Returns:
        :class:`HeteroscedasticModel` of dimension ``mean_parameters +
        noise_parameters``.

    Raises:
        ValueError: For invalid parameter counts.

    Equation:
        [EQ-MEAS-DES-105].

    References:
        [EQ-MEAS-DES-105].

    """
    k = require_non_negative_integer(mean_parameters, name="mean_parameters")
    q = require_non_negative_integer(noise_parameters, name="noise_parameters")
    if k < 1:
        raise ValueError("mean_parameters must be at least 1")

    def full_mean(theta: Vector, d: float) -> float:
        """Return the mean at the first ``k`` parameters.

        References:
            [EQ-MEAS-DES-105]. No mathematical equation is evaluated.

        """
        return mean(theta[:k], d)

    def full_noise(theta: Vector, d: float) -> float:
        """Return the noise as a function of the mean and ``phi``.

        References:
            [EQ-MEAS-DES-105]. No mathematical equation is evaluated.

        """
        return noise(mean(theta[:k], d), theta[k:], d)

    exact: GradientFunction | None = None
    if mean_gradient is not None:

        def padded(theta: Vector, d: float) -> Sequence[float]:
            """Return the gradient of the mean padded with zeros for ``phi``.

            References:
                [EQ-MEAS-DES-105]. No mathematical equation is evaluated.

            """
            return (*mean_gradient(theta[:k], d), *([0.0] * q))

        exact = padded

    return HeteroscedasticModel(
        full_mean, full_noise, k + q, mean_gradient=exact, step=step
    )


@_equation("EQ-MEAS-DES-104")
@_scientific_method(
    "uncertis.point_information",
    operation="measurement.design.heteroscedastic_point_information",
)
def point_information(
    model: HeteroscedasticModel, theta: Sequence[float], d: float
) -> tuple[Matrix, Matrix]:
    """Return the mean and variance parts of one reading's information.

    Args:
        model: Heteroscedastic model.
        theta: Parameter vector.
        d: Design point.

    Returns:
        ``(g_mu g_mu' / sigma^2, 2 g_sigma g_sigma' / sigma^2)``.

    Raises:
        TypeError: If ``model`` has the wrong type.

    Equation:
        [EQ-MEAS-DES-104].

    References:
        [EQ-MEAS-DES-104].

    """
    if not isinstance(model, HeteroscedasticModel):
        raise TypeError("model must be a HeteroscedasticModel")
    _, sigma = model.moments(theta, d)
    g_mu, g_sigma = model.gradients(theta, d)
    p = model.dimension
    mean_part = tuple(
        tuple(g_mu[a] * g_mu[b] / (sigma * sigma) for b in range(p)) for a in range(p)
    )
    variance_part = tuple(
        tuple(2.0 * g_sigma[a] * g_sigma[b] / (sigma * sigma) for b in range(p))
        for a in range(p)
    )
    return mean_part, variance_part


@_equation("EQ-MEAS-DES-104")
@_scientific_method(
    "uncertis.heteroscedastic_information",
    operation="measurement.design.gaussian_fisher_information",
)
def heteroscedastic_information(
    model: HeteroscedasticModel, theta: Sequence[float], design: Sequence[float]
) -> HeteroscedasticInformation:
    """Return the Fisher information of a design, in its two parts.

    Args:
        model: Heteroscedastic model.
        theta: Parameter vector.
        design: Design points (repeats are independent readings).

    Returns:
        :class:`HeteroscedasticInformation`; the entries are the sums of
        :func:`point_information` over the design.

    Raises:
        TypeError: If ``model`` has the wrong type.
        ValueError: For an empty design.

    Equation:
        [EQ-MEAS-DES-104].

    References:
        [EQ-MEAS-DES-104].

    """
    points = as_vector(design, name="design")
    if not points:
        raise ValueError("design must contain at least one point")
    if not isinstance(model, HeteroscedasticModel):
        raise TypeError("model must be a HeteroscedasticModel")
    p = model.dimension
    zero: Matrix = tuple((0.0,) * p for _ in range(p))
    mean_part, variance_part = zero, zero
    for d in points:
        m_j, v_j = point_information(model, theta, d)
        mean_part = _add(mean_part, m_j)
        variance_part = _add(variance_part, v_j)
    return HeteroscedasticInformation(
        mean_part, variance_part, _add(mean_part, variance_part)
    )


@_equation("EQ-MEAS-DES-106")
@_scientific_method(
    "uncertis.heteroscedastic_log_density",
    operation="measurement.design.heteroscedastic_record_log_likelihood",
)
def heteroscedastic_log_density(
    model: HeteroscedasticModel,
    theta: Sequence[float],
    design: Sequence[float],
    y: Sequence[float],
) -> float:
    """Return the log density of a record.

    Args:
        model: Heteroscedastic model.
        theta: Parameter vector.
        design: Design points.
        y: Readings, one per design point.

    Returns:
        ``sum_j [-ln(2 pi) / 2 - ln sigma_j - (y_j - mu_j)^2 / (2
        sigma_j^2)]``.

    Raises:
        ValueError: If ``y`` and ``design`` differ in length.

    Equation:
        [EQ-MEAS-DES-106].

    References:
        [EQ-MEAS-DES-106].

    """
    points = as_vector(design, name="design")
    data = as_vector(y, name="y")
    if len(points) != len(data):
        raise ValueError("y must have one value per design point")
    total = 0.0
    for d, value in zip(points, data, strict=True):
        mu, sigma = model.moments(theta, d)
        total += -0.5 * math.log(2.0 * math.pi) - math.log(sigma)
        total -= 0.5 * ((value - mu) / sigma) ** 2
    return total


@_equation("EQ-MEAS-DES-106")
@_scientific_method(
    "uncertis.heteroscedastic_score",
    operation="measurement.design.heteroscedastic_record_score",
)
def heteroscedastic_score(
    model: HeteroscedasticModel,
    theta: Sequence[float],
    design: Sequence[float],
    y: Sequence[float],
) -> Vector:
    """Return the score (gradient of the log density) of a record.

    Args:
        model: Heteroscedastic model.
        theta: Parameter vector.
        design: Design points.
        y: Readings, one per design point.

    Returns:
        ``sum_j [(y_j - mu_j) g_mu / sigma_j^2 + ((y_j - mu_j)^2 / sigma_j^3
        - 1 / sigma_j) g_sigma]``.

    Raises:
        ValueError: If ``y`` and ``design`` differ in length.

    Equation:
        [EQ-MEAS-DES-106].

    References:
        [EQ-MEAS-DES-106].

    """
    points = as_vector(design, name="design")
    data = as_vector(y, name="y")
    if len(points) != len(data):
        raise ValueError("y must have one value per design point")
    total = [0.0] * model.dimension
    for d, value in zip(points, data, strict=True):
        mu, sigma = model.moments(theta, d)
        g_mu, g_sigma = model.gradients(theta, d)
        r = value - mu
        for a in range(model.dimension):
            total[a] += r * g_mu[a] / (sigma * sigma)
            total[a] += (r * r / sigma**3 - 1.0 / sigma) * g_sigma[a]
    return tuple(total)


@_equation("EQ-MEAS-DES-106")
def simulate_readings(
    model: HeteroscedasticModel,
    theta: Sequence[float],
    design: Sequence[float],
    generator: random.Random,
) -> Vector:
    """Draw one record.

    Args:
        model: Heteroscedastic model.
        theta: Parameter vector.
        design: Design points.
        generator: A ``random.Random``.

    Returns:
        ``mu_j + sigma_j z_j`` with ``z_j`` standard normal.

    References:
        [EQ-MEAS-DES-106].

    """
    out = []
    for d in as_vector(design, name="design"):
        mu, sigma = model.moments(theta, d)
        out.append(mu + sigma * generator.gauss(0.0, 1.0))
    return tuple(out)


@_equation("EQ-MEAS-DES-107")
def _criterion_value(information: Matrix, criterion: str) -> float:
    """Return the criterion of an information matrix.

    Args:
        information: Symmetric information matrix.
        criterion: ``"D"`` or ``"A"``.

    Returns:
        ``ln det`` for D and ``trace(inverse)`` for A, or ``-inf`` and
        ``inf`` when the matrix is not positive definite.

    References:
        [EQ-MEAS-DES-107].

    """
    try:
        cholesky(information)
    except ValueError:
        return -math.inf if criterion == "D" else math.inf
    if criterion == "D":
        return log_det_spd(information)
    inverse = inverse_spd(information)
    return math.fsum(inverse[i][i] for i in range(len(inverse)))


@_equation("EQ-MEAS-DES-107")
@_scientific_method(
    "uncertis.best_heteroscedastic_design",
    operation="measurement.design.optimal_design_selection",
)
def best_heteroscedastic_design(
    model: HeteroscedasticModel,
    theta: Sequence[float],
    candidates: Sequence[float],
    runs: int,
    *,
    criterion: str = "D",
) -> HeteroscedasticDesign:
    """Choose the best multiset of candidate points by exhaustive search.

    Args:
        model: Heteroscedastic model.
        theta: Parameter vector at which the information is evaluated.
        candidates: Candidate design points (at least one, finite).
        runs: Number of readings ``n`` (at least 1); points may repeat.
        criterion: ``"D"`` (maximise ``ln det I``) or ``"A"`` (minimise
            ``tr I^-1``).

    Returns:
        :class:`HeteroscedasticDesign`; the first multiset in
        lexicographic order of candidate indices wins ties.

    Raises:
        ValueError: For an unknown criterion, empty candidates, ``runs < 1``
            or more than 200000 multisets.

    Equation:
        [EQ-MEAS-DES-107].

    References:
        [EQ-MEAS-DES-107].

    """
    if criterion not in _CRITERIA:
        raise ValueError(f"criterion must be one of {_CRITERIA}")
    points = as_vector(candidates, name="candidates")
    n = require_non_negative_integer(runs, name="runs")
    if not points or n < 1:
        raise ValueError("candidates must be non-empty and runs at least 1")
    if math.comb(len(points) + n - 1, n) > _MAX_DESIGNS:
        raise ValueError("too many multisets to enumerate")
    per_point = []
    for d in points:
        mean_part, variance_part = point_information(model, theta, d)
        per_point.append(_add(mean_part, variance_part))
    p = model.dimension
    best: tuple[float, tuple[int, ...], Matrix] | None = None
    count = 0
    for picks in itertools.combinations_with_replacement(range(len(points)), n):
        total: Matrix = tuple(
            tuple(math.fsum(per_point[k][a][b] for k in picks) for b in range(p))
            for a in range(p)
        )
        value = _criterion_value(total, criterion)
        count += 1
        better = best is None or (
            value > best[0] if criterion == "D" else value < best[0]
        )
        if better:
            best = (value, picks, total)
    if best is None:
        raise ValueError("no design was enumerated")
    return HeteroscedasticDesign(
        tuple(points[k] for k in best[1]), criterion, best[0], best[2], count
    )
