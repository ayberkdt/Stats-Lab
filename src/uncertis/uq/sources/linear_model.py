"""A linear Gaussian model whose errors come from a source graph.

The observation model is

``y = H theta + e``, ``e ~ N(0, R)``, ``theta ~ N(m0, S0)``,

with ``R = D + F W F^T`` the structured covariance of a
:class:`~uncertis.uq.SourceGraph` (:class:`~uncertis.uq.SourceGraphCovariance`,
[EQ-MEAS-OBS-001]) and ``H`` an ``n x p`` design matrix with one row per
observation of the graph. :class:`LinearSourceModel` never forms ``R`` as a
dense matrix: every use of ``R^-1`` is a Woodbury solve of cost ``O(n r^2)``
and ``ln det R`` is the determinant lemma [EQ-MEAS-OBS-002],
[EQ-MEAS-OBS-003]. The only dense matrices are the ``p x p`` ones of the
parameter space. It provides

- the exact log-likelihood, score ``H^T R^-1 (y - H theta)`` and Fisher
  information ``H^T R^-1 H`` [EQ-MEAS-SRC-024];
- the exact posterior mean and covariance, from the parameter-space
  precision ``S0^-1 + H^T R^-1 H``, and the log evidence [EQ-MEAS-SRC-025];
- the expected information gain about ``theta`` or about a goal
  ``g = C theta`` [EQ-MEAS-SRC-026];
- the maximum a posteriori point by one Newton step or by gradient
  iterations, the gradient coming from the analytic score, from central
  differences of the log posterior or from reverse-mode differentiation of
  it, the result stating which was used [EQ-MEAS-SRC-027];
- an exhaustive search of the split of a budget between readings and
  calibration readings using the covariance of this model [EQ-MEAS-SRC-028].

Data are given with their observation identifiers (:class:`SourceData`) and
are matched to the graph by identifier and order: shuffled or mismatched
identifiers are refused, never reordered. A covariance with a zero
independent variance is refused, because the structured solve would fall
back to the dense matrix, and one whose independent variance is below 1e-8
of the total variance of its observation is refused, because the Woodbury
solve cancels terms of size 1/d. Above that ratio every solve is refined
once with the stable product ``R x`` and the results are exact up to
rounding, except the log-determinant (and so the log likelihood and the
evidence), whose absolute error is about 1e-16 divided by the ratio, at most
about 1e-8. The limit is conservative: noise below 1e-4 of the offset
uncertainty in :func:`shared_offset_model` is refused although the closed
form of ``design`` answers it. Data that are not real numbers (complex,
text, booleans) or not finite are refused.

Layer: ``uq`` (2). Experimental (unreleased; ADR-0347).

References:
    [EQ-MEAS-SRC-012], [EQ-MEAS-OBS-001], [EQ-INV-LG-001].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from numbers import Real
from typing import Literal, cast

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.core._dense import dot as _dot
from uncertis.numerics.autodiff.reverse import ReverseVariable, reverse_gradient
from uncertis.numerics.linalg import (
    Matrix,
    Vector,
    cholesky,
    cholesky_solve,
    inverse_spd,
    log_det_spd,
)
from uncertis.uq.sources.covariance import (
    SourceGraphCovariance,
    source_graph_covariance,
)
from uncertis.uq.sources.graph import (
    MeasurementSource,
    SourceGraph,
    SourceLaw,
    SourceObservation,
    SourceScope,
)

__all__ = [
    "GoalInformation",
    "LinearSourceModel",
    "LinearSourcePosterior",
    "MapEstimate",
    "SourceAllocation",
    "SourceAllocationSearch",
    "SourceData",
    "search_source_allocation",
    "shared_offset_model",
]

_LOG_TWO_PI = math.log(2.0 * math.pi)
_FD_STEP = 1e-5
_SYMMETRY_TOLERANCE = 1e-12
# Smallest accepted ratio of an independent variance d_i to the total variance
# R_ii. The Woodbury solve loses about eps / ratio of relative accuracy; one
# refinement step with the stable product R x restores the solves (posterior
# mean error 3.9e-6 without it and 9.9e-14 with it at ratio 1.15e-8), while the
# log-determinant keeps an absolute error of about eps / ratio (7e-9 measured).
_MIN_INDEPENDENT_FRACTION = 1e-8

GradientSource = Literal["analytic", "finite_difference", "reverse_ad"]
MapMethod = Literal["newton", "gradient"]


@_equation("EQ-MEAS-SRC-024")
def _real(value: object, name: str) -> float:
    """Return a finite real number as a float or refuse it.

    Args:
        value: Candidate number.
        name: Name used in the message.

    Returns:
        The value as a float.

    Raises:
        TypeError: If the value is not a real number (complex, text,
            boolean, ``None`` and arrays of such are refused).
        ValueError: If the value is not finite.

    References:
        [EQ-MEAS-SRC-024]. No mathematical equation is evaluated.

    """
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


@_equation("EQ-MEAS-SRC-024")
def _vector(values: Sequence[float], name: str) -> Vector:
    """Return a tuple of finite floats.

    Args:
        values: Candidate numbers.
        name: Name used in the message.

    Returns:
        The entries as floats.

    Raises:
        TypeError: If an entry is not a real number.
        ValueError: If an entry is not finite.

    References:
        [EQ-MEAS-SRC-024]. No mathematical equation is evaluated.

    """
    return tuple(_real(v, f"{name}[{i}]") for i, v in enumerate(values))


@_equation("EQ-MEAS-SRC-027")
def _norm(a: Sequence[float]) -> float:
    """Return the Euclidean norm of a vector.

    Args:
        a: A vector.

    Returns:
        ``sqrt(sum a_i^2)``.

    References:
        [EQ-MEAS-SRC-027].

    """
    return math.sqrt(_dot(a, a))


@dataclass(frozen=True, slots=True)
class SourceData:
    """Measured values together with their observation identifiers.

    Args:
        observation_ids: Unique identifiers, in the order of the values.
        values: Finite real numbers (``float`` or ``int``; complex, text and
            booleans are refused).

    Raises:
        TypeError: If a value is not a real number.
        ValueError: If the lengths differ, an identifier repeats or a value
            is not finite.

    References:
        [EQ-MEAS-SRC-024]. No mathematical equation is evaluated.

    """

    observation_ids: tuple[str, ...]
    values: tuple[float, ...]

    @_equation("EQ-MEAS-SRC-024")
    def __post_init__(self) -> None:
        """Validate the identifiers and the values.

        Raises:
            TypeError: If a value is not a real number.
            ValueError: If the data are inconsistent.

        References:
            [EQ-MEAS-SRC-024]. No mathematical equation is evaluated.

        """
        ids = tuple(str(x) for x in self.observation_ids)
        values = _vector(self.values, "data")
        if len(ids) != len(values):
            raise ValueError("observation_ids and values must have equal length")
        if len(set(ids)) != len(ids):
            raise ValueError("observation IDs must be unique")
        object.__setattr__(self, "observation_ids", ids)
        object.__setattr__(self, "values", values)

    @classmethod
    @_equation("EQ-MEAS-SRC-024")
    def from_mapping(cls, readings: Mapping[str, float]) -> SourceData:
        """Build the data from a mapping, keeping its insertion order.

        Args:
            readings: Observation identifier mapped to its value.

        Returns:
            The data in the mapping's order.

        References:
            [EQ-MEAS-SRC-024]. No mathematical equation is evaluated.

        """
        return cls(tuple(readings), tuple(readings.values()))


@dataclass(frozen=True, slots=True)
class LinearSourcePosterior:
    """The exact Gaussian posterior of the parameters.

    Args:
        mean: Posterior mean ``(S0^-1 + H^T R^-1 H)^-1 (S0^-1 m0 + H^T R^-1 y)``.
        covariance: Posterior covariance ``(S0^-1 + H^T R^-1 H)^-1``.
        precision: Posterior precision ``S0^-1 + H^T R^-1 H``.
        log_evidence: ``ln p(y)``, the log density of the data under
            ``N(H m0, R + H S0 H^T)``.

    References:
        [EQ-MEAS-SRC-025].

    """

    mean: Vector
    covariance: Matrix
    precision: Matrix
    log_evidence: float


@dataclass(frozen=True, slots=True)
class MapEstimate:
    """A maximum a posteriori point and how it was found.

    Args:
        theta: The point.
        method: ``"newton"`` or ``"gradient"``.
        gradient_source: ``"analytic"``, ``"finite_difference"`` or
            ``"reverse_ad"``: where the gradient of the log posterior came
            from (the Hessian of a Newton step is always the exact one).
        iterations: Number of updates made.
        gradient_evaluations: Number of gradient evaluations.
        gradient_norm: Euclidean norm of the gradient at ``theta``.
        converged: Whether ``gradient_norm`` met the stopping rule; a point
            with ``converged = False`` must not be used as a MAP.
        log_posterior: ``ln p(y | theta) + ln p(theta)`` at ``theta``.

    References:
        [EQ-MEAS-SRC-027].

    """

    theta: Vector
    method: str
    gradient_source: str
    iterations: int
    gradient_evaluations: int
    gradient_norm: float
    converged: bool
    log_posterior: float


@dataclass(frozen=True, slots=True)
class GoalInformation:
    """Prior and posterior covariance of ``g = C theta`` and the gain.

    Args:
        goal: The rows of ``C``.
        prior_covariance: ``C S0 C^T``.
        posterior_covariance: ``C S C^T``.
        expected_information_gain: ``1/2 (ln det C S0 C^T - ln det C S C^T)``
            in nats; independent of the data for a linear Gaussian model.

    References:
        [EQ-MEAS-SRC-026].

    """

    goal: Matrix
    prior_covariance: Matrix
    posterior_covariance: Matrix
    expected_information_gain: float

    @property
    @_equation("EQ-MEAS-SRC-026")
    def posterior_variances(self) -> Vector:
        """Return the diagonal of the posterior covariance of the goal.

        References:
            [EQ-MEAS-SRC-026]. No mathematical equation is evaluated.

        """
        return tuple(
            self.posterior_covariance[i][i]
            for i in range(len(self.posterior_covariance))
        )


class LinearSourceModel:
    """``y = H theta + e`` with source-graph errors and a Gaussian prior.

    Args:
        covariance: The structured error covariance ``R``, or a
            :class:`~uncertis.uq.SourceGraph` whose structured covariance is
            taken (never its dense matrix).
        design: ``H`` as ``n`` rows of ``p`` finite numbers, in the order of
            the covariance's observation identifiers.
        prior_mean: ``m0`` (length ``p``).
        prior_covariance: ``S0`` (``p x p``, symmetric positive definite).
        allow_non_normal: With a graph, accept rectangular sources as their
            moment-matched Gaussian; refused by default.

    Raises:
        TypeError: If an entry is not a real number or the covariance has
            the wrong type.
        ValueError: If the shapes disagree, ``S0`` is not symmetric positive
            definite, a source is not normal, or an observation has an
            independent variance below 1e-8 of its total variance (zero: the
            covariance may be singular and the solve would leave the
            structured route, no dense fallback is made; tiny: the Woodbury
            solve loses all accuracy).

    References:
        [EQ-MEAS-SRC-024], [EQ-MEAS-SRC-025].

    """

    @_equation("EQ-MEAS-SRC-024")
    def __init__(
        self,
        covariance: SourceGraphCovariance | SourceGraph,
        design: Sequence[Sequence[float]],
        *,
        prior_mean: Sequence[float],
        prior_covariance: Sequence[Sequence[float]],
        allow_non_normal: bool = False,
    ) -> None:
        """Validate the model and factor the prior.

        Args:
            covariance: Structured error covariance or source graph.
            design: The design matrix ``H``.
            prior_mean: ``m0``.
            prior_covariance: ``S0``.
            allow_non_normal: Accept rectangular sources of a graph.

        Raises:
            TypeError: If an entry is not a real number or the covariance has
                the wrong type.
            ValueError: As the class.

        References:
            [EQ-MEAS-SRC-024]. No mathematical equation is evaluated.

        """
        if isinstance(covariance, SourceGraph):
            if not allow_non_normal:
                rect = [
                    s.source_id
                    for s in covariance.sources
                    if s.law is not SourceLaw.NORMAL
                ]
                if rect:
                    raise ValueError(
                        f"sources {rect} are not normal; pass "
                        "allow_non_normal=True to use their moment-matched Gaussian"
                    )
            covariance = source_graph_covariance(covariance)
        if not isinstance(covariance, SourceGraphCovariance):
            raise TypeError(
                "covariance must be a SourceGraphCovariance or a SourceGraph"
            )
        n = covariance.dimension
        if n == 0:
            raise ValueError("the covariance has no observations")
        if not all(v > 0.0 for v in covariance.independent_variances):
            raise ValueError(
                "the structured covariance has an observation without an "
                "independent error and may be singular; the structured solve "
                "would fall back to the dense matrix, which is refused"
            )
        total_variances = covariance.diagonal()
        for d_i, total_i in zip(
            covariance.independent_variances, total_variances, strict=True
        ):
            if d_i < _MIN_INDEPENDENT_FRACTION * total_i:
                raise ValueError(
                    "an observation has an independent variance below "
                    f"{_MIN_INDEPENDENT_FRACTION:g} of its total variance: the "
                    "Woodbury solve cancels terms of size 1/d and loses all "
                    "accuracy (relative error about 1e-16 / fraction); add "
                    "independent noise or drop the observation"
                )
        m0 = _vector(prior_mean, "prior_mean")
        p = len(m0)
        if p == 0:
            raise ValueError("the model needs at least one parameter")
        rows = tuple(_vector(row, "design row") for row in design)
        if len(rows) != n:
            raise ValueError(f"the design has {len(rows)} rows for {n} observations")
        if any(len(row) != p for row in rows):
            raise ValueError(f"every design row needs {p} entries")
        s0 = tuple(_vector(row, "prior_covariance row") for row in prior_covariance)
        if len(s0) != p or any(len(row) != p for row in s0):
            raise ValueError(f"prior_covariance must be {p} x {p}")
        for i in range(p):
            for j in range(i):
                scale = max(1.0, abs(s0[i][j]), abs(s0[j][i]))
                if abs(s0[i][j] - s0[j][i]) > _SYMMETRY_TOLERANCE * scale:
                    raise ValueError("prior_covariance must be symmetric")
        s0 = tuple(
            tuple(0.5 * (s0[i][j] + s0[j][i]) for j in range(p)) for i in range(p)
        )
        try:
            prior_precision = inverse_spd(s0)
            prior_log_det = log_det_spd(s0)
        except ValueError as exc:
            raise ValueError(
                "prior_covariance must be symmetric positive definite"
            ) from exc
        self._cov = covariance
        self._n = n
        self._p = p
        self._h = rows
        self._ht: Matrix = tuple(tuple(rows[i][j] for i in range(n)) for j in range(p))
        self._m0 = m0
        self._s0: Matrix = s0
        self._prior_precision: Matrix = prior_precision
        self._prior_log_det = prior_log_det
        self._log_det_r: float | None = None
        self._columns: tuple[Vector, ...] | None = None
        self._fisher: Matrix | None = None
        self._posterior_cache: tuple[Matrix, Matrix] | None = None

    @property
    @_equation("EQ-MEAS-SRC-024")
    def observation_ids(self) -> tuple[str, ...]:
        """Return the observation identifiers in model order.

        References:
            [EQ-MEAS-SRC-024]. No mathematical equation is evaluated.

        """
        return self._cov.observation_ids

    @property
    @_equation("EQ-MEAS-SRC-024")
    def parameter_dimension(self) -> int:
        """Return the number ``p`` of parameters.

        References:
            [EQ-MEAS-SRC-024]. No mathematical equation is evaluated.

        """
        return self._p

    @property
    @_equation("EQ-MEAS-OBS-001")
    def covariance(self) -> SourceGraphCovariance:
        """Return the structured error covariance ``R``.

        References:
            [EQ-MEAS-OBS-001]. No mathematical equation is evaluated.

        """
        return self._cov

    @property
    @_equation("EQ-MEAS-SRC-025")
    def prior_mean(self) -> Vector:
        """Return the prior mean ``m0``.

        References:
            [EQ-MEAS-SRC-025]. No mathematical equation is evaluated.

        """
        return self._m0

    @property
    @_equation("EQ-MEAS-SRC-025")
    def prior_covariance(self) -> Matrix:
        """Return the prior covariance ``S0``.

        References:
            [EQ-MEAS-SRC-025]. No mathematical equation is evaluated.

        """
        return self._s0

    @_equation("EQ-MEAS-SRC-024")
    def _data(self, data: SourceData) -> Vector:
        """Return the data values after matching them to the graph by ID.

        Args:
            data: The measured values with identifiers.

        Returns:
            The values, in model order.

        Raises:
            TypeError: If ``data`` is not a :class:`SourceData`.
            ValueError: If the identifiers differ from the graph's, in
                content or in order.

        References:
            [EQ-MEAS-SRC-024]. No mathematical equation is evaluated.

        """
        if not isinstance(data, SourceData):
            raise TypeError("data must be a SourceData with observation IDs")
        expected = self._cov.observation_ids
        if data.observation_ids != expected:
            if set(data.observation_ids) == set(expected):
                raise ValueError(
                    "the data are in a different order than the graph's "
                    "observations (shuffled IDs); reorder them explicitly"
                )
            raise ValueError(
                "the data IDs do not match the graph's observation IDs: "
                f"missing {sorted(set(expected) - set(data.observation_ids))}, "
                f"unexpected {sorted(set(data.observation_ids) - set(expected))}"
            )
        return data.values

    @_equation("EQ-MEAS-SRC-024")
    def _theta(self, theta: Sequence[float]) -> Vector:
        """Validate a parameter vector.

        Args:
            theta: Candidate parameters.

        Returns:
            The vector of ``p`` floats.

        Raises:
            ValueError: If the length is not ``p``.

        References:
            [EQ-MEAS-SRC-024]. No mathematical equation is evaluated.

        """
        t = _vector(theta, "theta")
        if len(t) != self._p:
            raise ValueError(f"theta needs {self._p} entries, got {len(t)}")
        return t

    @_equation("EQ-MEAS-SRC-024")
    def _mean(self, theta: Vector) -> Vector:
        """Return ``H theta``.

        Args:
            theta: Parameters.

        Returns:
            The predicted observations.

        References:
            [EQ-MEAS-SRC-024].

        """
        return tuple(_dot(row, theta) for row in self._h)

    @_equation("EQ-MEAS-OBS-003")
    def _log_det(self) -> float:
        """Return ``ln det R`` by the determinant lemma, once.

        Returns:
            The cached value.

        References:
            [EQ-MEAS-OBS-003].

        """
        if self._log_det_r is None:
            self._log_det_r = self._cov.log_det()
        return self._log_det_r

    @_equation("EQ-MEAS-OBS-002")
    @_equation("EQ-MEAS-SRC-024")
    def _solve(self, v: Vector) -> Vector:
        """Return ``R^-1 v`` by a structured solve and one refinement step.

        The Woodbury solve loses about ``1e-16 / ratio`` of relative accuracy
        when an independent variance is a small fraction ``ratio`` of the
        total variance; ``R x`` is applied stably in ``O(n r)`` by the
        low-rank form, so one correction ``x + R^-1 (v - R x)`` removes most
        of that error.

        Args:
            v: Vector of length ``n``.

        Returns:
            The refined solution.

        References:
            [EQ-MEAS-OBS-002], [EQ-MEAS-SRC-024].

        """
        x = self._cov.solve(v)
        residual = tuple(a - b for a, b in zip(v, self._cov.apply(x), strict=True))
        step = self._cov.solve(residual)
        return tuple(a + b for a, b in zip(x, step, strict=True))

    @_equation("EQ-MEAS-OBS-002")
    def _solved_columns(self) -> tuple[Vector, ...]:
        """Return the columns ``R^-1 H_j`` by ``p`` structured solves, once.

        Returns:
            One ``n``-vector per parameter.

        References:
            [EQ-MEAS-OBS-002].

        """
        if self._columns is None:
            self._columns = tuple(self._solve(col) for col in self._ht)
        return self._columns

    @_equation("EQ-MEAS-OBS-002")
    @_equation("EQ-MEAS-SRC-024")
    def _residual_solve(self, y: Vector, theta: Vector) -> tuple[Vector, Vector]:
        """Return ``r = y - H theta`` and ``R^-1 r``.

        Args:
            y: Data values in model order.
            theta: Parameters.

        Returns:
            The residual and its structured solve.

        References:
            [EQ-MEAS-OBS-002], [EQ-MEAS-SRC-024].

        """
        mean = self._mean(theta)
        r = tuple(a - b for a, b in zip(y, mean, strict=True))
        return r, self._solve(r)

    @_equation("EQ-MEAS-SRC-012")
    @_equation("EQ-MEAS-SRC-024")
    def log_likelihood(self, data: SourceData, theta: Sequence[float]) -> float:
        """Return ``ln p(y | theta)``, constants included.

        Args:
            data: Data with identifiers matching the graph.
            theta: Parameter vector.

        Returns:
            ``-1/2 (n ln 2 pi + ln det R + r^T R^-1 r)``.

        Raises:
            TypeError: If the data are not real numbers.
            ValueError: If the identifiers or the lengths do not match.

        References:
            [EQ-MEAS-SRC-024], [EQ-MEAS-SRC-012].

        """
        y = self._data(data)
        t = self._theta(theta)
        r, z = self._residual_solve(y, t)
        return -0.5 * (self._n * _LOG_TWO_PI + self._log_det() + _dot(r, z))

    @_equation("EQ-MEAS-SRC-024")
    def score(self, data: SourceData, theta: Sequence[float]) -> Vector:
        """Return ``H^T R^-1 (y - H theta)``, the gradient of ``ln p(y|theta)``.

        Args:
            data: Data with identifiers matching the graph.
            theta: Parameter vector.

        Returns:
            The score, one entry per parameter.

        Raises:
            TypeError: If the data are not real numbers.
            ValueError: If the identifiers or the lengths do not match.

        References:
            [EQ-MEAS-SRC-024].

        """
        y = self._data(data)
        t = self._theta(theta)
        _, z = self._residual_solve(y, t)
        return tuple(_dot(col, z) for col in self._ht)

    @_equation("EQ-MEAS-SRC-024")
    @_scientific_method(
        "uncertis.linear_source_model.fisher_information",
        operation="uq.likelihood.information_matrix",
    )
    def fisher_information(self) -> Matrix:
        """Return ``H^T R^-1 H``, the Fisher information of the data.

        Returns:
            The symmetric ``p x p`` matrix, from ``p`` structured solves.

        References:
            [EQ-MEAS-SRC-024].

        """
        if self._fisher is None:
            cols = self._solved_columns()
            raw = [
                [_dot(self._ht[i], cols[j]) for j in range(self._p)]
                for i in range(self._p)
            ]
            self._fisher = tuple(
                tuple(0.5 * (raw[i][j] + raw[j][i]) for j in range(self._p))
                for i in range(self._p)
            )
        return self._fisher

    @_equation("EQ-MEAS-SRC-025")
    def _precision(self) -> tuple[Matrix, Matrix]:
        """Return the posterior precision and its Cholesky factor, once.

        Returns:
            ``Q = S0^-1 + H^T R^-1 H`` and its lower factor.

        References:
            [EQ-MEAS-SRC-025].

        """
        if self._posterior_cache is None:
            f = self.fisher_information()
            q = tuple(
                tuple(self._prior_precision[i][j] + f[i][j] for j in range(self._p))
                for i in range(self._p)
            )
            self._posterior_cache = (q, cholesky(q))
        return self._posterior_cache

    @_equation("EQ-MEAS-SRC-025")
    def posterior_precision(self) -> Matrix:
        """Return the posterior precision ``S0^-1 + H^T R^-1 H``.

        Returns:
            The ``p x p`` matrix, formed in the parameter dimension only.

        References:
            [EQ-MEAS-SRC-025].

        """
        return self._precision()[0]

    @_equation("EQ-MEAS-SRC-025")
    def log_prior(self, theta: Sequence[float]) -> float:
        """Return ``ln N(theta; m0, S0)``, constants included.

        Args:
            theta: Parameter vector.

        Returns:
            ``-1/2 (p ln 2 pi + ln det S0 + (theta - m0)^T S0^-1 (theta - m0))``.

        References:
            [EQ-MEAS-SRC-025].

        """
        t = self._theta(theta)
        d = tuple(a - b for a, b in zip(t, self._m0, strict=True))
        quad = _dot(d, tuple(_dot(row, d) for row in self._prior_precision))
        return -0.5 * (self._p * _LOG_TWO_PI + self._prior_log_det + quad)

    @_equation("EQ-MEAS-SRC-024")
    @_equation("EQ-MEAS-SRC-025")
    def log_posterior(self, data: SourceData, theta: Sequence[float]) -> float:
        """Return ``ln p(y | theta) + ln p(theta)``.

        Args:
            data: Data with identifiers matching the graph.
            theta: Parameter vector.

        Returns:
            The log of the unnormalized posterior density (both densities
            normalized, so the value is the log joint density).

        References:
            [EQ-MEAS-SRC-025], [EQ-MEAS-SRC-024].

        """
        return self.log_likelihood(data, theta) + self.log_prior(theta)

    @_equation("EQ-INV-LG-001")
    @_equation("EQ-MEAS-SRC-025")
    def posterior(self, data: SourceData) -> LinearSourcePosterior:
        """Return the exact posterior and the log evidence.

        Args:
            data: Data with identifiers matching the graph.

        Returns:
            The posterior mean, covariance and precision, and ``ln p(y)``
            computed as ``ln p(y|m) + ln p(m) - ln N(m; m, S)`` at the
            posterior mean ``m``.

        Raises:
            TypeError: If the data are not real numbers.
            ValueError: If the identifiers or the lengths do not match.

        References:
            [EQ-MEAS-SRC-025], [EQ-INV-LG-001].

        """
        y = self._data(data)
        q, lower = self._precision()
        cols = self._solved_columns()
        g = tuple(_dot(col, y) for col in cols)
        rhs = tuple(
            _dot(self._prior_precision[i], self._m0) + g[i] for i in range(self._p)
        )
        mean = cholesky_solve(lower, rhs)
        covariance = inverse_spd(q)
        log_det_q = 2.0 * math.fsum(math.log(lower[i][i]) for i in range(self._p))
        evidence = (
            self.log_likelihood(data, mean)
            + self.log_prior(mean)
            + 0.5 * (self._p * _LOG_TWO_PI - log_det_q)
        )
        return LinearSourcePosterior(mean, covariance, q, evidence)

    @_equation("EQ-MEAS-SRC-026")
    def expected_information_gain(
        self, goal: Sequence[float] | Sequence[Sequence[float]] | None = None
    ) -> GoalInformation:
        """Return the expected information gain about ``theta`` or ``C theta``.

        Args:
            goal: ``None`` for ``theta`` itself, a vector ``c`` for the scalar
                goal ``c^T theta``, or the rows of a matrix ``C``.

        Returns:
            The goal covariances before and after the data and the gain
            ``1/2 (ln det C S0 C^T - ln det C S C^T)``.

        Raises:
            ValueError: If the goal has the wrong width or ``C S0 C^T`` is
                singular (the goal has a redundant or zero direction).

        References:
            [EQ-MEAS-SRC-026].

        """
        if goal is None:
            rows: Matrix = tuple(
                tuple(1.0 if i == j else 0.0 for j in range(self._p))
                for i in range(self._p)
            )
        else:
            items = tuple(goal)
            if items and isinstance(items[0], Real):
                rows = (_vector(cast("Sequence[float]", items), "goal"),)
            else:
                rows = tuple(
                    _vector(cast("Sequence[float]", r), "goal row") for r in items
                )
        if not rows or any(len(r) != self._p for r in rows):
            raise ValueError(f"the goal needs rows of {self._p} entries")
        s_post = inverse_spd(self.posterior_precision())
        prior_goal = _congruence(rows, self._s0)
        post_goal = _congruence(rows, s_post)
        try:
            gain = 0.5 * (log_det_spd(prior_goal) - log_det_spd(post_goal))
        except ValueError as exc:
            raise ValueError(
                "C S0 C^T is singular: the goal has a zero or redundant direction"
            ) from exc
        return GoalInformation(rows, prior_goal, post_goal, gain)

    @_equation("EQ-MEAS-SRC-024")
    @_equation("EQ-MEAS-SRC-027")
    def _gradient_analytic(self, y: Vector, theta: Vector) -> Vector:
        """Return the gradient of ``ln p(y|theta) + ln p(theta)``.

        Args:
            y: Data values.
            theta: Parameters.

        Returns:
            ``H^T R^-1 (y - H theta) - S0^-1 (theta - m0)``.

        References:
            [EQ-MEAS-SRC-027], [EQ-MEAS-SRC-024].

        """
        _, z = self._residual_solve(y, theta)
        d = tuple(a - b for a, b in zip(theta, self._m0, strict=True))
        return tuple(
            _dot(self._ht[j], z) - _dot(self._prior_precision[j], d)
            for j in range(self._p)
        )

    @_equation("EQ-MEAS-SRC-027")
    def _gradient_finite_difference(self, y: Vector, theta: Vector) -> Vector:
        """Return central differences of the log posterior.

        Args:
            y: Data values.
            theta: Parameters.

        Returns:
            ``(f(theta + h e_j) - f(theta - h e_j)) / (2 h)`` with
            ``h = 1e-5 max(1, |theta_j|)``; exact for a quadratic up to the
            rounding of ``f``.

        References:
            [EQ-MEAS-SRC-027].

        """
        data = SourceData(self._cov.observation_ids, y)
        out: list[float] = []
        for j in range(self._p):
            h = _FD_STEP * max(1.0, abs(theta[j]))
            up = list(theta)
            down = list(theta)
            up[j] += h
            down[j] -= h
            out.append(
                (self.log_posterior(data, up) - self.log_posterior(data, down))
                / (2.0 * h)
            )
        return tuple(out)

    @_equation("EQ-AD-REVERSE-001")
    @_equation("EQ-MEAS-SRC-027")
    def _gradient_reverse_ad(self, y: Vector, theta: Vector) -> Vector:
        """Return the reverse-mode gradient of the log posterior.

        The function recorded on the tape is the theta-dependent part of the
        log posterior, ``-1/2 r(theta)^T z(theta) - 1/2 (theta - m0)^T
        S0^-1 (theta - m0)``, with ``r = y - H theta`` and
        ``z = R^-1 y - (R^-1 H) theta`` assembled from structured solves done
        before recording (``R^-1`` is linear); the tape has ``O(n p)``
        operations and no solve is differentiated.

        Args:
            y: Data values.
            theta: Parameters.

        Returns:
            The gradient from one recording and one backward sweep.

        References:
            [EQ-AD-REVERSE-001], [EQ-MEAS-SRC-027].

        """
        zy = self._solve(y)
        cols = self._solved_columns()
        h = self._h
        n = self._n
        p = self._p
        m0 = self._m0
        prior_precision = self._prior_precision

        def objective(x: tuple[ReverseVariable, ...]) -> object:
            """Return the theta-dependent part of the log posterior.

            Args:
                x: Parameters as tape variables.

            Returns:
                A tape variable.

            References:
                [EQ-AD-REVERSE-001]. Evaluates the expression of the
                enclosing method.

            """
            total = None
            for i in range(n):
                r = y[i] - h[i][0] * x[0]
                z = zy[i] - cols[0][i] * x[0]
                for j in range(1, p):
                    r = r - h[i][j] * x[j]
                    z = z - cols[j][i] * x[j]
                term = r * z
                total = term if total is None else total + term
            assert total is not None
            quad = None
            for a in range(p):
                da = x[a] - m0[a]
                for b in range(p):
                    t = da * (x[b] - m0[b]) * prior_precision[a][b]
                    quad = t if quad is None else quad + t
            assert quad is not None
            return -0.5 * total - 0.5 * quad

        return reverse_gradient(objective, theta)

    @_equation("EQ-MEAS-SRC-027")
    def _gradient(self, source: GradientSource, y: Vector, theta: Vector) -> Vector:
        """Dispatch to the gradient named by ``source``.

        Args:
            source: ``"analytic"``, ``"finite_difference"`` or ``"reverse_ad"``.
            y: Data values.
            theta: Parameters.

        Returns:
            The gradient of the log posterior.

        Raises:
            ValueError: If ``source`` is unknown.

        References:
            [EQ-MEAS-SRC-027].

        """
        if source == "analytic":
            return self._gradient_analytic(y, theta)
        if source == "finite_difference":
            return self._gradient_finite_difference(y, theta)
        if source == "reverse_ad":
            return self._gradient_reverse_ad(y, theta)
        raise ValueError(
            "gradient must be 'analytic', 'finite_difference' or 'reverse_ad'"
        )

    @_equation("EQ-AD-REVERSE-001")
    @_equation("EQ-MEAS-SRC-027")
    def gradient(
        self,
        data: SourceData,
        theta: Sequence[float],
        *,
        source: GradientSource = "analytic",
    ) -> Vector:
        """Return the gradient of the log posterior by the chosen route.

        Args:
            data: Data with identifiers matching the graph.
            theta: Parameter vector.
            source: ``"analytic"``, ``"finite_difference"`` or
                ``"reverse_ad"``.

        Returns:
            ``grad_theta (ln p(y | theta) + ln p(theta))``.

        Raises:
            ValueError: If ``source`` is unknown or the data do not match.

        References:
            [EQ-MEAS-SRC-027], [EQ-AD-REVERSE-001].

        """
        return self._gradient(source, self._data(data), self._theta(theta))

    @_equation("EQ-MEAS-SRC-025")
    @_equation("EQ-MEAS-SRC-027")
    def map_estimate(
        self,
        data: SourceData,
        *,
        method: MapMethod = "newton",
        gradient: GradientSource = "analytic",
        start: Sequence[float] | None = None,
        tolerance: float = 1e-8,
        max_iterations: int = 10_000,
    ) -> MapEstimate:
        """Return the maximum a posteriori point.

        ``"newton"`` updates ``theta <- theta + Q^-1 grad`` with the exact
        precision ``Q``; for a linear Gaussian model one update lands on the
        maximum. ``"gradient"`` updates ``theta <- theta + grad / L`` with
        ``L`` the largest absolute row sum of ``Q``, an upper bound of its
        largest eigenvalue (fixed step, no line search). Iteration stops when
        the Euclidean norm of the gradient is at most ``tolerance`` times
        ``max(1, norm at the start)``.

        Args:
            data: Data with identifiers matching the graph.
            method: ``"newton"`` or ``"gradient"``.
            gradient: Where the gradient of the log posterior comes from.
            start: Starting point; the prior mean by default.
            tolerance: Relative gradient tolerance, positive.
            max_iterations: Largest number of updates, positive.

        Returns:
            The point with the method and gradient source recorded, the
            iteration and gradient counts and ``converged``. A result with
            ``converged = False`` is returned as such, never as a MAP.

        Raises:
            ValueError: If an option is unknown or out of range, or the data
                do not match.

        References:
            [EQ-MEAS-SRC-027], [EQ-MEAS-SRC-025].

        """
        if method not in ("newton", "gradient"):
            raise ValueError("method must be 'newton' or 'gradient'")
        if gradient not in ("analytic", "finite_difference", "reverse_ad"):
            raise ValueError(
                "gradient must be 'analytic', 'finite_difference' or 'reverse_ad'"
            )
        tol = _real(tolerance, "tolerance")
        if tol <= 0.0:
            raise ValueError("tolerance must be positive")
        if isinstance(max_iterations, bool) or not isinstance(max_iterations, int):
            raise TypeError("max_iterations must be an integer")
        if max_iterations < 1:
            raise ValueError("max_iterations must be at least 1")
        y = self._data(data)
        theta = self._m0 if start is None else self._theta(start)
        q, lower = self._precision()
        step = 1.0 / max(math.fsum(abs(v) for v in row) for row in q)
        g = self._gradient(gradient, y, theta)
        evaluations = 1
        threshold = tol * max(1.0, _norm(g))
        iterations = 0
        while _norm(g) > threshold and iterations < max_iterations:
            if method == "newton":
                move = cholesky_solve(lower, g)
            else:
                move = tuple(step * v for v in g)
            theta = tuple(a + b for a, b in zip(theta, move, strict=True))
            g = self._gradient(gradient, y, theta)
            evaluations += 1
            iterations += 1
        return MapEstimate(
            theta=theta,
            method=method,
            gradient_source=gradient,
            iterations=iterations,
            gradient_evaluations=evaluations,
            gradient_norm=_norm(g),
            converged=_norm(g) <= threshold,
            log_posterior=self.log_posterior(data, theta),
        )


@_equation("EQ-MEAS-SRC-026")
def _congruence(rows: Matrix, matrix: Matrix) -> Matrix:
    """Return ``C M C^T`` for a ``q x p`` matrix ``C`` and a ``p x p`` matrix.

    Args:
        rows: The rows of ``C``.
        matrix: The matrix ``M``.

    Returns:
        The symmetrized ``q x q`` product.

    References:
        [EQ-MEAS-SRC-026].

    """
    cm = tuple(
        tuple(
            _dot(row, tuple(matrix[k][j] for k in range(len(row))))
            for j in range(len(row))
        )
        for row in rows
    )
    full = tuple(
        tuple(_dot(cm[i], rows[j]) for j in range(len(rows))) for i in range(len(rows))
    )
    return tuple(
        tuple(0.5 * (full[i][j] + full[j][i]) for j in range(len(rows)))
        for i in range(len(rows))
    )


@_equation("EQ-MEAS-DES-006")
@_equation("EQ-MEAS-SRC-028")
@_scientific_method(
    "uncertis.shared_offset_model", operation="measurement.design.allocation_model"
)
def shared_offset_model(
    readings: int,
    calibrations: int,
    *,
    prior_variance: float,
    offset_uncertainty: float,
    noise_uncertainty: float,
    calibration_uncertainty: float,
) -> LinearSourceModel:
    """Return the model of ``n`` readings and ``k`` calibration readings.

    The readings are ``y_i = theta + b + e_i`` and the calibration readings
    are ``c_k = b + d_k``. The offset ``b`` is one source of campaign scope
    shared by every reading, ``e_i`` and ``d_k`` are sources of observation
    scope, and ``theta ~ N(0, prior_variance)`` is the only parameter, so
    that the design column is one for a reading and zero for a calibration
    reading.

    Args:
        readings: Number ``n >= 1`` of readings.
        calibrations: Number ``k >= 0`` of calibration readings.
        prior_variance: Prior variance of ``theta``, positive.
        offset_uncertainty: Standard uncertainty ``u(b)``, positive.
        noise_uncertainty: Standard uncertainty of ``e_i``, positive.
        calibration_uncertainty: Standard uncertainty of ``d_k``, positive.

    Returns:
        The model, with observation identifiers ``reading-i`` and
        ``calibration-k``.

    Raises:
        ValueError: If a count or an uncertainty is out of range.

    References:
        [EQ-MEAS-SRC-028], [EQ-MEAS-DES-006].

    """
    for name, count, low in (
        ("readings", readings, 1),
        ("calibrations", calibrations, 0),
    ):
        if isinstance(count, bool) or not isinstance(count, int) or count < low:
            raise ValueError(f"{name} must be an integer of at least {low}")
    for name, value in (
        ("prior_variance", prior_variance),
        ("offset_uncertainty", offset_uncertainty),
        ("noise_uncertainty", noise_uncertainty),
        ("calibration_uncertainty", calibration_uncertainty),
    ):
        if _real(value, name) <= 0.0:
            raise ValueError(f"{name} must be positive")
    sources = (
        MeasurementSource("offset", offset_uncertainty, scope=SourceScope.CAMPAIGN),
        MeasurementSource(
            "reading-noise", noise_uncertainty, scope=SourceScope.OBSERVATION
        ),
        MeasurementSource(
            "calibration-noise",
            calibration_uncertainty,
            scope=SourceScope.OBSERVATION,
        ),
    )
    observations = tuple(
        SourceObservation(f"reading-{i}", {"offset": 1.0, "reading-noise": 1.0})
        for i in range(readings)
    ) + tuple(
        SourceObservation(f"calibration-{k}", {"offset": 1.0, "calibration-noise": 1.0})
        for k in range(calibrations)
    )
    design = ((1.0,),) * readings + ((0.0,),) * calibrations
    return LinearSourceModel(
        SourceGraph(sources, observations),
        design,
        prior_mean=(0.0,),
        prior_covariance=((prior_variance,),),
    )


@dataclass(frozen=True, slots=True)
class SourceAllocation:
    """One scored split of a budget between readings and calibration.

    Args:
        readings: Number of readings ``n``.
        calibrations: Number of calibration readings ``k``.
        cost: ``n * reading_cost + k * calibration_cost``.
        information_gain: Expected information gain in nats from the model's
            own covariance.

    References:
        [EQ-MEAS-SRC-028].

    """

    readings: int
    calibrations: int
    cost: float
    information_gain: float


@dataclass(frozen=True, slots=True)
class SourceAllocationSearch:
    """Exhaustive search of allocations within a budget.

    Args:
        best: The best feasible allocation: highest gain, then lower cost,
            then fewer calibrations, among those within ``tie_tolerance``.
        scored: Every feasible allocation, best first.
        rejected: Number of allocations over the budget, never scored.
        ties: Allocations within ``tie_tolerance`` of the highest gain.
        budget: The budget.

    References:
        [EQ-MEAS-SRC-028].

    """

    best: SourceAllocation
    scored: tuple[SourceAllocation, ...]
    rejected: int
    ties: tuple[SourceAllocation, ...]
    budget: float


@_equation("EQ-MEAS-DES-006")
@_equation("EQ-MEAS-SRC-028")
@_scientific_method(
    "uncertis.search_source_allocation",
    operation="measurement.design.budget_allocation",
)
def search_source_allocation(
    budget: float,
    reading_cost: float,
    calibration_cost: float,
    model_factory: Callable[[int, int], LinearSourceModel],
    *,
    goal: Sequence[float] | Sequence[Sequence[float]] | None = None,
    max_calibrations: int | None = None,
    tie_tolerance: float = 1e-9,
) -> SourceAllocationSearch:
    """Search the split of a budget by the gain of each model.

    Every pair ``(n, k)`` with ``n >= 1`` is enumerated. A pair whose cost
    exceeds the budget (relative slack ``1e-12``) is counted as rejected and
    its model is never built. The gain of an allocation is
    :meth:`LinearSourceModel.expected_information_gain` of
    ``model_factory(n, k)``, so that the covariance used for the search is
    the covariance of the likelihood. The gain is not submodular in the
    calibration readings, hence no greedy rule is used.

    Args:
        budget: Positive budget.
        reading_cost: Positive cost of one reading.
        calibration_cost: Positive cost of one calibration reading.
        model_factory: Maps ``(n, k)`` to the model of that allocation, for
            example :func:`shared_offset_model` with the uncertainties fixed.
        goal: Goal passed to ``expected_information_gain``.
        max_calibrations: Optional cap on ``k``.
        tie_tolerance: Absolute gain difference regarded as a tie.

    Returns:
        The best allocation, all scored allocations, the rejected count and
        the ties.

    Raises:
        ValueError: If an argument is out of range or no allocation with
            ``n >= 1`` fits the budget (an infeasible budget).

    References:
        [EQ-MEAS-SRC-028], [EQ-MEAS-DES-006].

    """
    total = _real(budget, "budget")
    cr = _real(reading_cost, "reading_cost")
    cc = _real(calibration_cost, "calibration_cost")
    tie = _real(tie_tolerance, "tie_tolerance")
    if total <= 0.0 or cr <= 0.0 or cc <= 0.0:
        raise ValueError("budget and costs must be positive")
    if tie < 0.0:
        raise ValueError("tie_tolerance must be non-negative")
    slack = total * (1.0 + 1e-12)
    n_max = math.floor(slack / cr)
    k_cap = math.floor(slack / cc)
    # floor() of a quotient can stop one short of a count that the product
    # test below still accepts (budget 4.299999999995699, cost 0.1).
    if (n_max + 1) * cr <= slack:
        n_max += 1
    if (k_cap + 1) * cc <= slack:
        k_cap += 1
    if max_calibrations is not None:
        if isinstance(max_calibrations, bool) or not isinstance(max_calibrations, int):
            raise TypeError("max_calibrations must be an integer")
        if max_calibrations < 0:
            raise ValueError("max_calibrations must be non-negative")
        k_cap = min(k_cap, max_calibrations)
    if n_max < 1:
        raise ValueError("the budget does not cover one reading: infeasible")
    scored: list[SourceAllocation] = []
    rejected = 0
    for n in range(1, n_max + 1):
        for k in range(k_cap + 1):
            cost = n * cr + k * cc
            if cost > slack:
                rejected += 1
                continue
            gain = model_factory(n, k).expected_information_gain(goal)
            scored.append(SourceAllocation(n, k, cost, gain.expected_information_gain))
    ordered = sorted(
        scored, key=lambda s: (-s.information_gain, s.cost, s.calibrations)
    )
    top = ordered[0].information_gain
    ties = tuple(s for s in ordered if top - s.information_gain <= tie)
    best = min(ties, key=lambda s: (s.cost, s.calibrations))
    return SourceAllocationSearch(best, tuple(ordered), rejected, ties, total)
