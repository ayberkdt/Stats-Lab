"""Design criteria for a Gaussian model whose covariance depends on the parameters.

Experimental.

:func:`~uncertis.measurement.design.gaussian_fisher_information` returns the Fisher
information of ``y ~ N(mu(theta), R(theta))`` from the derivatives of the
mean and of the covariance at one parameter value [EQ-MEAS-DES-002]. This
module puts that formula behind functions of ``theta`` and uses it to
compare candidate designs [EQ-MEAS-SRC-020], [EQ-MEAS-SRC-021]:

- :class:`ParameterGaussianModel` holds ``mu(theta)`` and ``R(theta)`` as
  callables, with exact derivatives when the caller has them and central
  differences otherwise, and gives the information
  ``I_ij = mu_i' R^-1 mu_j + 1/2 tr(R^-1 R_i R^-1 R_j)``, the
  log-likelihood and the score, so that the same object is the observation
  model of a design and of a check by simulation;
- :func:`fixed_covariance_model` builds the model of a
  :class:`~uncertis.uq.SourceLikelihood`, whose covariance does not depend on
  the parameters; its information equals ``SourceLikelihood.information``;
- :func:`rank_designs` scores candidate designs by the D criterion
  ``ln det I`` (larger is better) and the A criterion ``tr(I^-1)`` (smaller is
  better), the sum of the variances of the asymptotic estimators, and returns
  them in order [EQ-MEAS-SRC-021].

The score is derived here: with ``r = y - mu`` and ``S = R^-1``,
``d log L / d theta_i = mu_i' S r + 1/2 (r' S R_i S r - tr(S R_i))``. It has
mean zero and covariance ``I(theta)`` at the true parameter, which the tests
check by finite differences of the log-likelihood and by seeded simulation.

Common pitfalls:
    - The information is local: a design that is best at ``theta0`` need not
      be best elsewhere, and a covariance that depends on ``theta`` makes the
      information of a design depend on the parameter even for a mean that is
      linear in it.
    - Central differences use the step ``step * (1 + |theta_i|)``; pass exact
      derivatives when the model has them, the default step is accurate to
      about 1e-8 relative for smooth functions.
    - The A criterion is ``inf`` for a singular information matrix, and the D
      criterion is ``-inf``: a design that cannot identify every parameter
      never wins.
    - Two designs with equal criteria keep their input order.

Layer: ``design`` (5); the bridge to ``uq.SourceLikelihood`` uses only the
public methods of that class.

Guide: docs/foundations/measurement-and-calibration.md

References:
    [REF-KAIPIO-SOMERSALO-2007], [REF-PUKELSHEIM-2006],
    [REF-ATKINSON-DONEV-TOBIAS-2007].

"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.measurement.design.metrology.gain import (
    GaussianFisherInformation,
    gaussian_fisher_information,
)
from uncertis.numerics.linalg import (
    Matrix,
    Vector,
    as_matrix,
    as_vector,
    cholesky,
    cholesky_solve,
    inverse_spd,
)
from uncertis.uq import SourceLikelihood

__all__ = [
    "DesignScore",
    "ParameterGaussianModel",
    "fixed_covariance_model",
    "rank_designs",
]

_LOG_TWO_PI = math.log(2.0 * math.pi)
_SINGULAR_RELATIVE = 1e-12

MeanFunction = Callable[[Sequence[float]], Sequence[float]]
CovarianceFunction = Callable[[Sequence[float]], Sequence[Sequence[float]]]
MeanJacobian = Callable[[Sequence[float]], Sequence[Sequence[float]]]
CovarianceDerivatives = Callable[[Sequence[float]], Sequence[Sequence[Sequence[float]]]]


class ParameterGaussianModel:
    """Gaussian model ``y ~ N(mu(theta), R(theta))`` with both parts functions.

    Args:
        mean: Function from ``theta`` to the mean vector (length ``m``).
        covariance: Function from ``theta`` to the ``m`` by ``m`` symmetric
            positive definite covariance.
        n_parameters: Length ``p`` of ``theta``.
        mean_jacobian: Optional function returning ``d mu / d theta`` as
            ``m`` rows of length ``p``; central differences when omitted.
        covariance_derivatives: Optional function returning the ``p``
            matrices ``R_i = d R / d theta_i``; central differences when
            omitted.
        step: Relative step of the central differences, positive.

    Raises:
        ValueError: If ``n_parameters`` or ``step`` is invalid.

    References:
        [EQ-MEAS-SRC-020], [EQ-MEAS-DES-002]. No mathematical equation is
        evaluated here.

    """

    @_equation("EQ-MEAS-SRC-020")
    def __init__(
        self,
        mean: MeanFunction,
        covariance: CovarianceFunction,
        n_parameters: int,
        *,
        mean_jacobian: MeanJacobian | None = None,
        covariance_derivatives: CovarianceDerivatives | None = None,
        step: float = 1e-6,
    ) -> None:
        """Store the functions.

        Args:
            mean: Mean function.
            covariance: Covariance function.
            n_parameters: Number of parameters.
            mean_jacobian: Optional exact Jacobian of the mean.
            covariance_derivatives: Optional exact covariance derivatives.
            step: Relative central-difference step.

        Raises:
            ValueError: If ``n_parameters`` or ``step`` is invalid.

        References:
            [EQ-MEAS-SRC-020]. No mathematical equation is evaluated.

        """
        if isinstance(n_parameters, bool) or n_parameters < 1:
            raise ValueError("n_parameters must be a positive integer")
        if not step > 0.0 or not math.isfinite(step):
            raise ValueError("step must be positive and finite")
        self._mean = mean
        self._covariance = covariance
        self._p = int(n_parameters)
        self._mean_jacobian = mean_jacobian
        self._covariance_derivatives = covariance_derivatives
        self._step = step

    @property
    @_equation("EQ-MEAS-SRC-020")
    def n_parameters(self) -> int:
        """Return the number of parameters.

        Returns:
            ``p``.

        References:
            [EQ-MEAS-SRC-020]. No mathematical equation is evaluated.

        """
        return self._p

    @_equation("EQ-MEAS-SRC-020")
    def _theta(self, theta: Sequence[float]) -> Vector:
        """Return ``theta`` as a finite vector of the right length.

        Args:
            theta: Parameter vector.

        Returns:
            The vector.

        Raises:
            ValueError: If the length is not ``p``.

        References:
            [EQ-MEAS-SRC-020]. No mathematical equation is evaluated.

        """
        point = as_vector(theta, name="theta")
        if len(point) != self._p:
            raise ValueError(f"theta needs {self._p} values, got {len(point)}")
        return point

    @_equation("EQ-MEAS-SRC-020")
    def mean(self, theta: Sequence[float]) -> Vector:
        """Return ``mu(theta)``.

        Args:
            theta: Parameter vector.

        Returns:
            The mean vector.

        References:
            [EQ-MEAS-SRC-020]. No mathematical equation is evaluated.

        """
        return as_vector(self._mean(self._theta(theta)), name="mean")

    @_equation("EQ-MEAS-SRC-020")
    def covariance(self, theta: Sequence[float]) -> Matrix:
        """Return ``R(theta)``.

        Args:
            theta: Parameter vector.

        Returns:
            The covariance matrix.

        References:
            [EQ-MEAS-SRC-020]. No mathematical equation is evaluated.

        """
        return as_matrix(self._covariance(self._theta(theta)), name="covariance")

    @_equation("EQ-MEAS-SRC-020")
    def _shifted(self, point: Vector, i: int, sign: float) -> tuple[Vector, float]:
        """Return ``theta`` moved by ``sign * h`` in coordinate ``i`` and ``h``.

        Args:
            point: Parameter vector.
            i: Coordinate.
            sign: ``+1`` or ``-1``.

        Returns:
            The shifted vector and the step ``h``.

        References:
            [EQ-MEAS-SRC-020]. No mathematical equation is evaluated.

        """
        h = self._step * (1.0 + abs(point[i]))
        moved = list(point)
        moved[i] += sign * h
        return tuple(moved), h

    @_equation("EQ-MEAS-SRC-020")
    def mean_derivatives(self, theta: Sequence[float]) -> tuple[Vector, ...]:
        """Return the ``p`` vectors ``mu_i = d mu / d theta_i``.

        Args:
            theta: Parameter vector.

        Returns:
            One vector of length ``m`` per parameter.

        Raises:
            ValueError: If an exact Jacobian has the wrong shape.

        References:
            [EQ-MEAS-SRC-020]. Central differences when no exact Jacobian is
            given.

        """
        point = self._theta(theta)
        if self._mean_jacobian is not None:
            rows = as_matrix(self._mean_jacobian(point), name="mean_jacobian")
            if any(len(r) != self._p for r in rows):
                raise ValueError("the mean Jacobian needs one column per parameter")
            return tuple(tuple(r[i] for r in rows) for i in range(self._p))
        columns: list[Vector] = []
        for i in range(self._p):
            up, h = self._shifted(point, i, 1.0)
            dn, _ = self._shifted(point, i, -1.0)
            gu = self.mean(up)
            gd = self.mean(dn)
            columns.append(
                tuple((a - b) / (2.0 * h) for a, b in zip(gu, gd, strict=True))
            )
        return tuple(columns)

    @_equation("EQ-MEAS-SRC-020")
    def covariance_derivative_matrices(
        self, theta: Sequence[float]
    ) -> tuple[Matrix, ...]:
        """Return the ``p`` matrices ``R_i = d R / d theta_i``.

        Args:
            theta: Parameter vector.

        Returns:
            One ``m`` by ``m`` matrix per parameter.

        Raises:
            ValueError: If the exact derivatives have the wrong count.

        References:
            [EQ-MEAS-SRC-020]. Central differences when no exact derivatives
            are given.

        """
        point = self._theta(theta)
        if self._covariance_derivatives is not None:
            given = tuple(
                as_matrix(d, name="covariance_derivative")
                for d in self._covariance_derivatives(point)
            )
            if len(given) != self._p:
                raise ValueError("one covariance derivative per parameter is needed")
            return given
        out: list[Matrix] = []
        for i in range(self._p):
            up, h = self._shifted(point, i, 1.0)
            dn, _ = self._shifted(point, i, -1.0)
            ru = self.covariance(up)
            rd = self.covariance(dn)
            out.append(
                tuple(
                    tuple((a - b) / (2.0 * h) for a, b in zip(ra, rb, strict=True))
                    for ra, rb in zip(ru, rd, strict=True)
                )
            )
        return tuple(out)

    @_equation("EQ-MEAS-SRC-020")
    def depends_on_parameters(self, theta: Sequence[float]) -> bool:
        """Return whether some covariance derivative is nonzero at ``theta``.

        Args:
            theta: Parameter vector.

        Returns:
            ``True`` if ``R`` varies with ``theta`` at this point.

        References:
            [EQ-MEAS-SRC-020]. No mathematical equation is evaluated.

        """
        return any(
            value != 0.0
            for matrix in self.covariance_derivative_matrices(theta)
            for row in matrix
            for value in row
        )

    @_equation("EQ-MEAS-DES-002")
    @_equation("EQ-MEAS-SRC-020")
    def fisher(self, theta: Sequence[float]) -> GaussianFisherInformation:
        """Return the mean term, the covariance term and their sum.

        Args:
            theta: Parameter vector.

        Returns:
            The :class:`~uncertis.measurement.design.GaussianFisherInformation` at
            ``theta``.

        References:
            [EQ-MEAS-SRC-020], [EQ-MEAS-DES-002].

        """
        return gaussian_fisher_information(
            self.mean_derivatives(theta),
            self.covariance(theta),
            self.covariance_derivative_matrices(theta),
        )

    @_equation("EQ-MEAS-DES-002")
    @_equation("EQ-MEAS-SRC-020")
    def information(self, theta: Sequence[float]) -> Matrix:
        """Return the Fisher information ``I(theta)``.

        Args:
            theta: Parameter vector.

        Returns:
            The symmetric ``p`` by ``p`` matrix, mean term plus one half the
            trace term.

        References:
            [EQ-MEAS-SRC-020], [EQ-MEAS-DES-002].

        """
        return self.fisher(theta).total

    @_equation("EQ-MEAS-SRC-020")
    @_source("REF-KAIPIO-SOMERSALO-2007", where=None, relation="background")
    @_scientific_method(
        "uncertis.parameter_gaussian_model.log_likelihood",
        operation="measurement.design.gaussian_log_likelihood",
    )
    def log_likelihood(self, theta: Sequence[float], data: Sequence[float]) -> float:
        """Return the log-density of ``data`` at ``theta``.

        Args:
            theta: Parameter vector.
            data: Observed vector of length ``m``.

        Returns:
            ``-m/2 ln(2 pi) - 1/2 ln det R - 1/2 r' R^-1 r``.

        Raises:
            ValueError: If the length of ``data`` is wrong or ``R`` is not
                positive definite.

        References:
            [EQ-MEAS-SRC-020], [REF-KAIPIO-SOMERSALO-2007].

        """
        y = as_vector(data, name="data")
        mu = self.mean(theta)
        if len(y) != len(mu):
            raise ValueError(f"data needs {len(mu)} values, got {len(y)}")
        lower = cholesky(self.covariance(theta))
        r = tuple(a - b for a, b in zip(y, mu, strict=True))
        w = cholesky_solve(lower, r)
        quad = math.fsum(a * b for a, b in zip(r, w, strict=True))
        log_det = 2.0 * math.fsum(math.log(lower[i][i]) for i in range(len(r)))
        return -0.5 * (len(r) * _LOG_TWO_PI + log_det + quad)

    @_equation("EQ-MEAS-SRC-020")
    def score(self, theta: Sequence[float], data: Sequence[float]) -> Vector:
        """Return ``d log L / d theta`` (derived here).

        Args:
            theta: Parameter vector.
            data: Observed vector.

        Returns:
            ``mu_i' S r + 1/2 (r' S R_i S r - tr(S R_i))`` for every
            parameter ``i``, with ``S = R^-1`` and ``r = y - mu``.

        Raises:
            ValueError: As :meth:`log_likelihood`.

        References:
            [EQ-MEAS-SRC-020]. Derived here from the Gaussian log-density
            and checked by finite differences in the tests.

        """
        y = as_vector(data, name="data")
        mu = self.mean(theta)
        if len(y) != len(mu):
            raise ValueError(f"data needs {len(mu)} values, got {len(y)}")
        r_matrix = self.covariance(theta)
        lower = cholesky(r_matrix)
        inverse = inverse_spd(r_matrix)
        r = tuple(a - b for a, b in zip(y, mu, strict=True))
        sr = cholesky_solve(lower, r)
        mus = self.mean_derivatives(theta)
        derivs = self.covariance_derivative_matrices(theta)
        m = len(r)
        out: list[float] = []
        for i in range(self._p):
            mean_part = math.fsum(a * b for a, b in zip(mus[i], sr, strict=True))
            d = derivs[i]
            quad = math.fsum(
                sr[a] * d[a][b] * sr[b] for a in range(m) for b in range(m)
            )
            trace = math.fsum(
                inverse[a][b] * d[b][a] for a in range(m) for b in range(m)
            )
            out.append(mean_part + 0.5 * (quad - trace))
        return tuple(out)

    @_equation("EQ-MEAS-SRC-020")
    def simulate(self, theta: Sequence[float], rng: random.Random) -> Vector:
        """Draw one data vector from ``N(mu(theta), R(theta))``.

        Args:
            theta: Parameter vector.
            rng: Seeded generator.

        Returns:
            ``mu + L z`` with ``R = L L'`` and ``z`` standard normal.

        References:
            [EQ-MEAS-SRC-020]. The Cholesky construction of a normal vector.

        """
        mu = self.mean(theta)
        lower = cholesky(self.covariance(theta))
        z = [rng.gauss(0.0, 1.0) for _ in mu]
        return tuple(
            mu[i] + math.fsum(lower[i][j] * z[j] for j in range(i + 1))
            for i in range(len(mu))
        )


@_equation("EQ-MEAS-SRC-012")
@_equation("EQ-MEAS-SRC-020")
@_scientific_method(
    "uncertis.fixed_covariance_model",
    operation="measurement.design.parameter_model_from_likelihood",
)
def fixed_covariance_model(
    likelihood: SourceLikelihood, n_parameters: int
) -> ParameterGaussianModel:
    """Return the parameter model of a source likelihood.

    The covariance is the constant ``Sigma`` of the source graph, so every
    covariance derivative is zero and the information is
    ``J' Sigma^-1 J``, the information of the likelihood itself.

    Args:
        likelihood: The source likelihood. A data transformation does not
            change the information (the Jacobian term does not depend on
            ``theta``) and is not part of this model.
        n_parameters: Length of the parameter vector of its mean model.

    Returns:
        The model with the likelihood's mean, Jacobian and covariance.

    References:
        [EQ-MEAS-SRC-020], [EQ-MEAS-SRC-012].

    """
    sigma = likelihood.noise_matrix()
    zero = tuple((0.0,) * likelihood.size for _ in range(likelihood.size))

    def covariance(theta: Sequence[float]) -> Matrix:
        """Return the constant covariance.

        Args:
            theta: Parameter vector, not used.

        Returns:
            ``Sigma``.

        References:
            [EQ-MEAS-SRC-012]. No mathematical equation is evaluated.

        """
        return sigma

    def derivatives(theta: Sequence[float]) -> tuple[Matrix, ...]:
        """Return zero covariance derivatives.

        Args:
            theta: Parameter vector.

        Returns:
            One zero matrix per parameter.

        References:
            [EQ-MEAS-SRC-020]. No mathematical equation is evaluated.

        """
        return tuple(zero for _ in theta)

    return ParameterGaussianModel(
        likelihood.mean,
        covariance,
        n_parameters,
        mean_jacobian=likelihood.jacobian,
        covariance_derivatives=derivatives,
    )


@dataclass(frozen=True)
class DesignScore:
    """The criteria of one candidate design at a parameter value.

    Attributes:
        name: Candidate label.
        information: The Fisher information matrix.
        d_value: ``ln det I`` (``-inf`` for a singular matrix).
        a_value: ``tr(I^-1)`` (``inf`` for a singular matrix).

    References:
        [EQ-MEAS-SRC-021]. No mathematical equation is evaluated.

    """

    name: str
    information: Matrix
    d_value: float
    a_value: float


@_equation("EQ-MEAS-SRC-021")
def _score(name: str, information: Matrix) -> DesignScore:
    """Return the D and A values of an information matrix.

    Args:
        name: Candidate label.
        information: Symmetric information matrix.

    Returns:
        The score record; ``(-inf, inf)`` when the matrix is not positive
        definite or a squared Cholesky pivot is below ``1e-12`` of its
        diagonal entry (numerically singular, where round-off would
        otherwise give a finite value).

    References:
        [EQ-MEAS-SRC-021]. ``ln det I`` from the Cholesky factor and
        ``tr(I^-1)`` from the explicit inverse.

    """
    try:
        lower = cholesky(information)
        inverse = inverse_spd(information)
    except ValueError:
        return DesignScore(name, information, -math.inf, math.inf)
    if any(
        lower[i][i] ** 2 <= _SINGULAR_RELATIVE * information[i][i]
        for i in range(len(lower))
    ):
        return DesignScore(name, information, -math.inf, math.inf)
    d_value = 2.0 * math.fsum(math.log(lower[i][i]) for i in range(len(lower)))
    a_value = math.fsum(inverse[i][i] for i in range(len(inverse)))
    return DesignScore(name, information, d_value, a_value)


@_equation("EQ-MEAS-SRC-021")
@_source("REF-ATKINSON-DONEV-TOBIAS-2007", where=None, relation="background")
@_source("REF-PUKELSHEIM-2006", where=None, relation="background")
@_scientific_method(
    "uncertis.rank_designs", operation="measurement.design.design_ranking"
)
def rank_designs(
    candidates: dict[str, ParameterGaussianModel],
    theta: Sequence[float],
    *,
    criterion: str = "D",
) -> tuple[DesignScore, ...]:
    """Order candidate designs by the D or the A criterion at ``theta``.

    Args:
        candidates: Label mapped to the model of that design (its mean,
            covariance and therefore its information).
        theta: Parameter value at which the information is evaluated.
        criterion: ``"D"`` (largest ``ln det I`` first) or ``"A"`` (smallest
            ``tr(I^-1)`` first).

    Returns:
        One :class:`DesignScore` per candidate, best first; ties keep the
        input order.

    Raises:
        ValueError: If there is no candidate or the criterion is unknown.

    References:
        [EQ-MEAS-SRC-021], [REF-PUKELSHEIM-2006],
        [REF-ATKINSON-DONEV-TOBIAS-2007].

    """
    if not candidates:
        raise ValueError("at least one candidate design is needed")
    if criterion not in ("D", "A"):
        raise ValueError("criterion must be 'D' or 'A'")
    scores = [
        _score(name, model.information(theta)) for name, model in candidates.items()
    ]
    if criterion == "D":
        scores.sort(key=lambda s: -s.d_value)
    else:
        scores.sort(key=lambda s: s.a_value)
    return tuple(scores)
