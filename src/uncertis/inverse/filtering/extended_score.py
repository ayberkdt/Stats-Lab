"""Exact score of the extended Kalman filter objective by dual numbers.

Experimental.

The extended Kalman filter (EKF) of
:func:`uncertis.inverse.filtering.extended_kalman_filter` returns the Gaussian
quasi-log-likelihood ``ell(theta) = sum_t log N(nu_t; 0, S_t)`` of the innovations
``nu_t = y_t - h(m_t^-)`` and ``S_t = H_t P_t^- H_t' + R`` that the recursion produces,
with the Jacobians ``F_t = df/dx(m_(t-1))`` and ``H_t = dh/dx(m_t^-)`` evaluated at the
filtered and predicted means. This module differentiates that objective with respect to
parameters ``theta`` that enter the dynamics ``f``, the measurement map ``h``, their
Jacobians and the four covariance and prior objects. The recursion is written once for a
scalar that is either a ``float`` or a forward-mode :class:`~uncertis.numerics.Dual`
carrying one seed direction per parameter; a single pass with dual parameters returns
the value of the objective and its whole gradient, exact for the program that was run up
to rounding ([EQ-FILT-EKF-002], derived here).

What is differentiated. It is the objective of the EKF, a function of
``theta`` defined by the recursion with the supplied Jacobian functions. It is
not the derivative of the log-likelihood of the nonlinear model: the filtered
mean and covariance are Gaussian approximations, the Jacobians are evaluated
at estimates that depend on ``theta``, and the maximiser of this objective is
a quasi-likelihood estimate whose bias is not removed here. The Jacobian of a
step is differentiated as a function of the estimate it is evaluated at, so
the score contains the second derivatives of ``f`` and ``h`` that the
linearization leaves out of the filter itself.

Linear models. A model with ``f(x, theta) = F(theta) x`` and
``h(x, theta) = H(theta) x`` has the Kalman innovation likelihood, and its
score equals
:meth:`uncertis.inverse.filtering.StateSpaceObservationModel.score` to rounding (the
two code paths differ in the order of the arithmetic, not in the formulas).

Not covered:

- An expected information of the EKF objective. The model fixes a data law at
  ``theta``, so the expected outer product of the scores is well defined, but
  it has no closed form and would have to be estimated by simulation. More
  importantly the EKF objective is not the likelihood of that model, so its
  score need not have mean zero under the model, the information identity
  fails, and an outer product of scores is then neither the Fisher information
  nor the inverse of an asymptotic variance (a sandwich with the Hessian would
  be needed; it is not implemented). The score of every step is returned so
  that a user can study the outer product; no claim is made about it.
- The unscented filter, iterated or ensemble variants, smoothers, controls
  and step-dependent model objects.
- Jacobians by central differences: the Jacobian functions are required,
  because a finite-difference Jacobian would make the derivative a mixture of
  exact and approximate parts.

Common pitfalls:
    - Every function the model calls (``f``, ``h``, both Jacobians and the
      four parameter objects) must be written with arithmetic operators and
      :data:`uncertis.numerics.admath`; a call to a ``math`` function or to
      ``float()`` on a dual raises
      :class:`~uncertis.numerics.AutodiffUnsupportedError` naming the
      function.
    - The Jacobian functions are taken as given. A Jacobian that is not the
      derivative of its map defines a different objective, and that objective
      is what the score differentiates.
    - The covariances are checked as ``NonlinearStateSpace`` checks them:
      ``R`` positive definite, ``Q`` and ``P_0`` positive semidefinite, all
      symmetric to ``1e-12`` (on the value parts, at the parameter given).
    - A step without a reading (``None``) contributes zero to the objective
      and its score; the filtered state still moves by the prediction.

Layer: ``filtering`` (6); it uses the public dual numbers of
:mod:`uncertis.numerics` and the plain matrix containers of
:mod:`uncertis.numerics.linalg`.

Guide: docs/foundations/engineering-infrastructure.md

References:
    [REF-SARKKA-2013, Chapter 5], [REF-GRIEWANK-WALTHER-2008, Chapter 3].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import cast

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.inverse.filtering.kalman import Observation
from uncertis.inverse.filtering.state_space import NonlinearStateSpace, _covariance
from uncertis.inverse.filtering.state_space_dual_derivatives import _seeds
from uncertis.numerics import AutodiffUnsupportedError, Dual, admath
from uncertis.numerics.linalg import as_vector

__all__ = [
    "ExtendedKalmanObjective",
    "ExtendedKalmanScoreResult",
]

Scalar = float | Dual
Rows = tuple[tuple[Scalar, ...], ...]
Column = tuple[Scalar, ...]
StateMap = Callable[[Sequence[float], Sequence[float]], Sequence[float]]
JacobianMap = Callable[[Sequence[float], Sequence[float]], Sequence[Sequence[float]]]
MatrixSpec = (
    Callable[[Sequence[float]], Sequence[Sequence[float]]] | Sequence[Sequence[float]]
)
VectorSpec = Callable[[Sequence[float]], Sequence[float]] | Sequence[float]

_LOG_TWO_PI = math.log(2.0 * math.pi)


@_equation("EQ-FILT-EKF-002")
def _value(entry: Scalar) -> float:
    """Return the real value of a scalar that may be a dual number.

    Args:
        entry: A float or a first-order dual.

    Returns:
        The value part as a float.

    References:
        [EQ-FILT-EKF-002]. No mathematical equation is evaluated.

    """
    return float(entry.value) if isinstance(entry, Dual) else float(entry)


@_equation("EQ-FILT-EKF-002")
def _scalar(entry: object, name: str) -> Scalar:
    """Validate one entry returned by a model function.

    Args:
        entry: Returned entry.
        name: Name of the function, for messages.

    Returns:
        The entry unchanged.

    Raises:
        TypeError: If the entry is neither a real number nor a dual.
        ValueError: If it is a nested dual or its value is not finite.

    References:
        [EQ-FILT-EKF-002]. No mathematical equation is evaluated.

    """
    if isinstance(entry, Dual):
        if entry.order != 1:
            raise ValueError(f"{name} must not return nested dual numbers")
        if not math.isfinite(float(entry.value)):
            raise ValueError(f"{name} returned a non-finite value")
        return entry
    if isinstance(entry, bool) or not isinstance(entry, int | float):
        raise TypeError(f"{name} must return real numbers or Dual entries")
    if not math.isfinite(entry):
        raise ValueError(f"{name} returned a non-finite value")
    return float(entry)


@_equation("EQ-FILT-EKF-002")
def _rows(raw: object, rows: int, cols: int, name: str) -> Rows:
    """Validate a matrix returned by a model function.

    Args:
        raw: Returned rows.
        rows: Required number of rows.
        cols: Required number of columns.
        name: Name of the function, for messages.

    Returns:
        The matrix as nested tuples of scalars.

    Raises:
        ValueError: If the shape is not ``rows`` by ``cols``.

    References:
        [EQ-FILT-EKF-002]. No mathematical equation is evaluated.

    """
    matrix = tuple(
        tuple(_scalar(v, name) for v in cast("Sequence[object]", row))
        for row in cast("Sequence[object]", raw)
    )
    if len(matrix) != rows or any(len(row) != cols for row in matrix):
        raise ValueError(f"{name} must return a {rows} by {cols} matrix")
    return matrix


@_equation("EQ-FILT-EKF-002")
def _column(raw: object, size: int, name: str) -> Column:
    """Validate a vector returned by a model function.

    Args:
        raw: Returned entries.
        size: Required length.
        name: Name of the function, for messages.

    Returns:
        The vector as a tuple of scalars.

    Raises:
        ValueError: If the length differs from ``size``.

    References:
        [EQ-FILT-EKF-002]. No mathematical equation is evaluated.

    """
    vector = tuple(_scalar(v, name) for v in cast("Sequence[object]", raw))
    if len(vector) != size:
        raise ValueError(f"{name} must return a vector of length {size}")
    return vector


@_source("REF-GOLUB-VANLOAN-2013", where="Section 1.1", relation="background")
def _times(a: Rows, b: Rows) -> Rows:
    """Return the matrix product ``A B``.

    References:
        [REF-GOLUB-VANLOAN-2013, Section 1.1]. Plain matrix product.

    """
    columns = list(zip(*b, strict=True))
    return tuple(
        tuple(sum(x * y for x, y in zip(row, col, strict=True)) for col in columns)
        for row in a
    )


@_source("REF-GOLUB-VANLOAN-2013", where="Section 1.1", relation="background")
def _flip(a: Rows) -> Rows:
    """Return the transpose.

    References:
        [REF-GOLUB-VANLOAN-2013, Section 1.1]. Plain transpose.

    """
    return tuple(tuple(col) for col in zip(*a, strict=True))


@_source("REF-GOLUB-VANLOAN-2013", where="Section 1.1", relation="background")
def _plus(a: Rows, b: Rows, scale: float = 1.0) -> Rows:
    """Return ``A + scale B``.

    References:
        [REF-GOLUB-VANLOAN-2013, Section 1.1]. Plain matrix sum.

    """
    return tuple(
        tuple(x + scale * y for x, y in zip(ra, rb, strict=True))
        for ra, rb in zip(a, b, strict=True)
    )


@_source("REF-GOLUB-VANLOAN-2013", where="Section 1.1", relation="background")
def _sandwich(a: Rows, p: Rows) -> Rows:
    """Return ``A P A'``.

    References:
        [REF-GOLUB-VANLOAN-2013, Section 1.1]. Plain matrix product.

    """
    return _times(_times(a, p), _flip(a))


@_source("REF-GOLUB-VANLOAN-2013", where="Section 1.1", relation="background")
def _apply(a: Rows, v: Column) -> Column:
    """Return ``A v``.

    References:
        [REF-GOLUB-VANLOAN-2013, Section 1.1]. Plain matrix-vector product.

    """
    return tuple(sum(x * y for x, y in zip(row, v, strict=True)) for row in a)


@_source("REF-GOLUB-VANLOAN-2013", where="Section 1.1", relation="background")
def _identity(size: int) -> Rows:
    """Return the identity matrix.

    References:
        [REF-GOLUB-VANLOAN-2013, Section 1.1]. Plain identity.

    """
    return tuple(
        tuple(1.0 if i == j else 0.0 for j in range(size)) for i in range(size)
    )


@_source("REF-GOLUB-VANLOAN-2013", where="Section 4.2", relation="background")
def _factor(a: Rows, step: int) -> Rows:
    """Return the lower Cholesky factor of the innovation covariance.

    Only the lower triangle is read, as in :func:`uncertis.numerics.linalg.cholesky`.

    Args:
        a: Square matrix of scalars.
        step: One-based filter step, named in the error.

    Returns:
        Lower triangular factor.

    Raises:
        ValueError: If a pivot is not positive and finite; the message names
            the step.

    References:
        [REF-GOLUB-VANLOAN-2013, Section 4.2]. No named equation is needed.

    """
    size = len(a)
    lower: list[list[Scalar]] = [[0.0] * size for _ in range(size)]
    for i in range(size):
        for j in range(i):
            rest = a[i][j] - sum(lower[i][k] * lower[j][k] for k in range(j))
            lower[i][j] = rest / lower[j][j]
        pivot = a[i][i] - sum(lower[i][k] * lower[i][k] for k in range(i))
        if not _value(pivot) > 0.0 or not math.isfinite(_value(pivot)):
            raise ValueError(
                f"innovation covariance is not positive definite at step {step}"
            )
        lower[i][i] = admath.sqrt(pivot)
    return tuple(tuple(row) for row in lower)


@_source("REF-GOLUB-VANLOAN-2013", where="Section 3.1", relation="background")
def _forward(lower: Rows, b: Column) -> Column:
    """Solve ``L x = b`` by forward substitution.

    References:
        [REF-GOLUB-VANLOAN-2013, Section 3.1]. No named equation is needed.

    """
    x: list[Scalar] = []
    for i, row in enumerate(lower):
        rest = b[i] - sum(row[k] * x[k] for k in range(i))
        x.append(rest / row[i])
    return tuple(x)


@_source("REF-GOLUB-VANLOAN-2013", where="Section 3.1", relation="background")
def _backward(lower: Rows, b: Column) -> Column:
    """Solve ``L' x = b`` by back substitution.

    References:
        [REF-GOLUB-VANLOAN-2013, Section 3.1]. No named equation is needed.

    """
    size = len(lower)
    x: list[Scalar] = [0.0] * size
    for i in reversed(range(size)):
        rest = b[i] - sum(lower[k][i] * x[k] for k in range(i + 1, size))
        x[i] = rest / lower[i][i]
    return tuple(x)


@dataclass(frozen=True, slots=True)
class ExtendedKalmanScoreResult:
    """Objective, score and per-step terms of the extended Kalman filter.

    Args:
        log_likelihood: ``ell(theta)``, the sum of the innovation terms (the
            linearized quasi-log-likelihood, not the log-likelihood of the
            nonlinear model).
        score: ``d ell / d theta`` of that objective, length ``p``.
        step_log_likelihoods: The innovation term of each step (``0.0`` for a
            missing reading).
        step_scores: The gradient of each term, one length-``p`` tuple per
            step (zeros for a missing reading); they sum to ``score``.
        filtered_means: The filtered means ``m_0, ..., m_T``.
        method: ``"dual-forward"``: forward-mode dual numbers through the
            whole recursion, exact for the program up to rounding.

    References:
        [EQ-FILT-EKF-002].

    """

    log_likelihood: float
    score: tuple[float, ...]
    step_log_likelihoods: tuple[float, ...]
    step_scores: tuple[tuple[float, ...], ...]
    filtered_means: tuple[tuple[float, ...], ...]
    method: str = "dual-forward"


@dataclass(frozen=True)
class ExtendedKalmanObjective:
    """An additive-Gaussian nonlinear model whose EKF objective has a score.

    ``x_t = f(x_(t-1), theta) + w_t``, ``w_t ~ N(0, Q(theta))``;
    ``y_t = h(x_t, theta) + v_t``, ``v_t ~ N(0, R(theta))``;
    ``x_0 ~ N(m_0(theta), P_0(theta))``. The EKF linearizes with the
    supplied Jacobians ``f_x(x, theta)`` and ``h_x(x, theta)``.

    Args:
        transition: ``f(x, theta)``, length ``n``.
        observation: ``h(x, theta)``, length ``m``.
        transition_jacobian: ``df/dx(x, theta)``, ``n`` by ``n``.
        observation_jacobian: ``dh/dx(x, theta)``, ``m`` by ``n``.
        process_covariance: ``Q(theta)`` (``n`` by ``n``), a function of
            ``theta`` or a constant matrix.
        observation_covariance: ``R(theta)`` (``m`` by ``m``, positive
            definite), a function or a constant.
        initial_mean: ``m_0(theta)`` (length ``n``), a function or a constant.
        initial_covariance: ``P_0(theta)`` (``n`` by ``n``), a function or a
            constant.
        n_parameters: Length ``p`` of ``theta``.
        state_dimension: ``n``.
        observation_dimension: ``m``.

    Raises:
        ValueError: If a dimension or ``n_parameters`` is not a positive
            integer.
        TypeError: If a function argument is not callable.

    Equation:
        [EQ-FILT-EKF-002].

    References:
        [REF-SARKKA-2013, Chapter 5].

    """

    transition: StateMap
    observation: StateMap
    transition_jacobian: JacobianMap
    observation_jacobian: JacobianMap
    process_covariance: MatrixSpec
    observation_covariance: MatrixSpec
    initial_mean: VectorSpec
    initial_covariance: MatrixSpec
    n_parameters: int
    state_dimension: int
    observation_dimension: int

    @_equation("EQ-FILT-EKF-002")
    @_source(
        "REF-SARKKA-2013",
        where="Chapter 5",
        review="locator_checked",
        relation="background",
        note="Locator read in the archived open-access copy (users.aalto.fi).",
    )
    def __post_init__(self) -> None:
        """Validate the dimensions and the callables.

        Raises:
            ValueError: If a dimension is not a positive integer.
            TypeError: If one of the four maps is not callable.

        Equation:
            [EQ-FILT-EKF-002].

        References:
            [REF-SARKKA-2013, Chapter 5].

        """
        for value, name in (
            (self.n_parameters, "n_parameters"),
            (self.state_dimension, "state_dimension"),
            (self.observation_dimension, "observation_dimension"),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for function, name in (
            (self.transition, "transition"),
            (self.observation, "observation"),
            (self.transition_jacobian, "transition_jacobian"),
            (self.observation_jacobian, "observation_jacobian"),
        ):
            if not callable(function):
                raise TypeError(f"{name} must be callable")

    @_equation("EQ-FILT-EKF-002")
    def _call(
        self, name: str, function: Callable[..., object], *args: object
    ) -> object:
        """Call a model function, naming it if it rejects a dual number.

        Args:
            name: Name of the function, for messages.
            function: The model function.
            *args: Its arguments.

        Returns:
            Whatever the function returns.

        Raises:
            AutodiffUnsupportedError: If the function used an operation that
                cannot take a dual number; the message names the function and
                repeats the reason.

        References:
            [EQ-FILT-EKF-002]. No mathematical equation is evaluated.

        """
        try:
            return function(*args)
        except AutodiffUnsupportedError as error:
            raise AutodiffUnsupportedError(
                f"{name} rejected a dual number, so its derivative cannot be "
                "taken: it must use arithmetic operators and "
                "uncertis.numerics.admath instead of math.* or float() "
                f"({type(error).__name__}). There is no finite-difference "
                "fallback in this class."
            ) from error

    @_equation("EQ-FILT-EKF-002")
    def _object(self, spec: object, name: str, theta: Sequence[Scalar]) -> object:
        """Evaluate a parameter object that is a function or a constant.

        References:
            [EQ-FILT-EKF-002]. No mathematical equation is evaluated.

        """
        if callable(spec):
            return self._call(name, spec, theta)
        return spec

    @_equation("EQ-FILT-EKF-002")
    @_source("REF-GOLUB-VANLOAN-2013", where="Section 4.2", relation="background")
    def _covariance(
        self,
        name: str,
        spec: object,
        size: int,
        theta: Sequence[Scalar],
        *,
        definite: bool,
    ) -> Rows:
        """Evaluate and validate one covariance object.

        The value parts are validated by the routine that
        :class:`~uncertis.inverse.filtering.NonlinearStateSpace` uses (symmetric to
        ``1e-12``, positive definite or semidefinite, same messages); the
        dual parts are averaged with their mirror entries.

        Args:
            name: Name of the object, for messages.
            spec: A function of ``theta`` or a constant matrix.
            size: Required dimension.
            theta: Parameters as floats or duals.
            definite: Require positive definiteness instead of
                semidefiniteness.

        Returns:
            The symmetric square matrix.

        Raises:
            ValueError: If the shape is wrong, the matrix is asymmetric or it
                is not positive (semi)definite.

        References:
            [EQ-FILT-EKF-002], [REF-GOLUB-VANLOAN-2013, Section 4.2]. No
            mathematical equation is evaluated.

        """
        raw = _rows(self._object(spec, name, theta), size, size, name)
        _covariance(
            [[_value(v) for v in row] for row in raw],
            name=name,
            size=size,
            definite=definite,
        )
        return tuple(
            tuple(0.5 * (raw[i][j] + raw[j][i]) for j in range(size))
            for i in range(size)
        )

    @_equation("EQ-FILT-EKF-001")
    @_equation("EQ-FILT-EKF-002")
    @_source(
        "REF-SARKKA-2013",
        where="Section 5.2",
        review="locator_checked",
        relation="background",
        note=(
            "Locator read in the archived open-access copy (users.aalto.fi). Earlier "
            "locator: Chapter 5."
        ),
    )
    def _recursion(
        self, theta: Sequence[Scalar], data: tuple[Observation, ...]
    ) -> tuple[Scalar, list[Scalar], list[Column]]:
        """Run the EKF recursion on floats or duals.

        Args:
            theta: Parameters as floats or as seeded duals.
            data: Observations, ``None`` for a missing reading.

        Returns:
            The objective, the step terms and the filtered means
            ``m_0, ..., m_T``.

        Raises:
            ValueError: If a shape is wrong or an innovation covariance is not
                positive definite (the one-based step is named).

        Equation:
            [EQ-FILT-EKF-002], [EQ-FILT-EKF-001].

        References:
            [REF-SARKKA-2013, Section 5.2].

        """
        n = self.state_dimension
        m = self.observation_dimension
        q = self._covariance(
            "process_covariance", self.process_covariance, n, theta, definite=False
        )
        r = self._covariance(
            "observation_covariance",
            self.observation_covariance,
            m,
            theta,
            definite=True,
        )
        p = self._covariance(
            "initial_covariance", self.initial_covariance, n, theta, definite=False
        )
        mean = _column(
            self._object(self.initial_mean, "initial_mean", theta), n, "initial_mean"
        )
        eye = _identity(n)
        means: list[Column] = [mean]
        terms: list[Scalar] = []
        total: Scalar = 0.0
        for step, y in enumerate(data, start=1):
            jac_f = _rows(
                self._call(
                    "transition_jacobian", self.transition_jacobian, mean, theta
                ),
                n,
                n,
                "transition_jacobian",
            )
            mean = _column(
                self._call("transition", self.transition, mean, theta), n, "transition"
            )
            p = _plus(_sandwich(jac_f, p), q)
            if y is None:
                terms.append(0.0)
                means.append(mean)
                continue
            jac_h = _rows(
                self._call(
                    "observation_jacobian", self.observation_jacobian, mean, theta
                ),
                m,
                n,
                "observation_jacobian",
            )
            predicted = _column(
                self._call("observation", self.observation, mean, theta),
                m,
                "observation",
            )
            innovation = tuple(a - b for a, b in zip(y, predicted, strict=True))
            s = _plus(_sandwich(jac_h, p), r)
            lower = _factor(s, step)
            cross = _times(p, _flip(jac_h))
            gain = tuple(_backward(lower, _forward(lower, row)) for row in cross)
            mean = tuple(
                a + b for a, b in zip(mean, _apply(gain, innovation), strict=True)
            )
            residual = _plus(eye, _times(gain, jac_h), -1.0)
            p = _plus(_sandwich(residual, p), _sandwich(gain, r))
            white = _forward(lower, innovation)
            log_det = 2.0 * sum(admath.log(lower[i][i]) for i in range(m))
            term = -0.5 * (m * _LOG_TWO_PI + log_det + sum(w * w for w in white))
            terms.append(term)
            total = total + term
            means.append(mean)
        return total, terms, means

    @_equation("EQ-FILT-EKF-002")
    def _data(self, observations: Sequence[Observation]) -> tuple[Observation, ...]:
        """Validate a record of observations.

        Args:
            observations: One vector or ``None`` per step.

        Returns:
            The record with every present reading a finite float tuple.

        Raises:
            ValueError: If the record is empty or a reading has the wrong
                length or is not finite.

        References:
            [EQ-FILT-EKF-002]. No mathematical equation is evaluated.

        """
        data = tuple(observations)
        if not data:
            raise ValueError("observations must be non-empty")
        checked: list[Observation] = []
        for y in data:
            if y is None:
                checked.append(None)
                continue
            vector = as_vector(y, name="observation")
            if len(vector) != self.observation_dimension:
                raise ValueError(
                    f"observation must have length {self.observation_dimension}"
                )
            checked.append(vector)
        return tuple(checked)

    @_equation("EQ-FILT-EKF-001")
    @_equation("EQ-FILT-EKF-002")
    @_source(
        "REF-SARKKA-2013",
        where="Chapter 5",
        review="locator_checked",
        relation="background",
        note="Locator read in the archived open-access copy (users.aalto.fi).",
    )
    def log_likelihood(
        self, theta: Sequence[float], observations: Sequence[Observation]
    ) -> float:
        """Return the EKF innovation objective ``ell(theta)``.

        Plain floats are used, so this is the value of the same program whose
        derivative :meth:`score` returns.

        Args:
            theta: Parameter vector of length ``p``.
            observations: One observation vector or ``None`` per step.

        Returns:
            The linearized quasi-log-likelihood.

        Raises:
            ValueError: If ``theta`` or the record has the wrong shape or an
                innovation covariance is not positive definite (the step is
                named).

        Equation:
            [EQ-FILT-EKF-002], [EQ-FILT-EKF-001].

        References:
            [REF-SARKKA-2013, Chapter 5].

        """
        point = self._theta(theta)
        total, _, _ = self._recursion(point, self._data(observations))
        return _value(total)

    @_equation("EQ-FILT-EKF-002")
    def _theta(self, theta: Sequence[float]) -> tuple[float, ...]:
        """Validate the parameter vector.

        References:
            [EQ-FILT-EKF-002]. No mathematical equation is evaluated.

        """
        values = as_vector(theta, name="theta")
        if len(values) != self.n_parameters:
            raise ValueError(f"theta must have length {self.n_parameters}")
        return values

    @_equation("EQ-FILT-EKF-002")
    @_equation("EQ-FILT-KF-006")
    @_source(
        "REF-GRIEWANK-WALTHER-2008",
        where="Section 3.1",
        review="locator_checked",
        relation="background",
        note=(
            "Locator read in the archived copy saved by hand. Earlier locator: "
            "Chapter 3."
        ),
    )
    @_source(
        "REF-SARKKA-2013",
        where="Section 12.3.3",
        review="locator_checked",
        relation="background",
        note=(
            "Locator read in the archived open-access copy (users.aalto.fi). Earlier "
            "locator: Chapter 5."
        ),
    )
    def evaluate(
        self, theta: Sequence[float], observations: Sequence[Observation]
    ) -> ExtendedKalmanScoreResult:
        """Return the objective, its score and the per-step terms.

        One pass of the recursion with ``p`` dual seed directions gives the
        value and the gradient together.

        Args:
            theta: Parameter vector of length ``p``.
            observations: One observation vector or ``None`` per step.

        Returns:
            The objective, the score, the step terms and scores, and the
            filtered means.

        Raises:
            ValueError: If ``theta`` or the record has the wrong shape or an
                innovation covariance is not positive definite (the step is
                named).
            AutodiffUnsupportedError: If a model function rejects a dual
                number; the message names the function and the reason.

        Equation:
            [EQ-FILT-EKF-002], [EQ-FILT-KF-006].

        References:
            [REF-SARKKA-2013, Section 12.3.3], [REF-GRIEWANK-WALTHER-2008, Chapter 3].

        """
        point = self._theta(theta)
        data = self._data(observations)
        seeds = _seeds(point, self.n_parameters)
        try:
            total, terms, means = self._recursion(seeds, data)
        except ValueError as error:
            if "different lengths" not in str(error):
                raise
            raise ValueError(
                "a model function returned a dual number with a number of seed "
                "directions different from n_parameters; build every entry from "
                "the theta that is passed in"
            ) from error
        count = self.n_parameters

        def tangent(entry: Scalar) -> tuple[float, ...]:
            """Return the ``p`` partial derivatives of one scalar.

            References:
                [EQ-FILT-KF-006]. No mathematical equation is evaluated.

            """
            if isinstance(entry, Dual):
                return tuple(float(t) for t in entry.tangent) or (0.0,) * count
            return (0.0,) * count

        return ExtendedKalmanScoreResult(
            _value(total),
            tangent(total),
            tuple(_value(t) for t in terms),
            tuple(tangent(t) for t in terms),
            tuple(tuple(_value(v) for v in mean) for mean in means),
        )

    @_equation("EQ-FILT-EKF-002")
    @_source(
        "REF-GRIEWANK-WALTHER-2008",
        where="Chapter 3",
        review="locator_checked",
        relation="background",
        note="Locator read in the archived copy saved by hand.",
    )
    @_source(
        "REF-SARKKA-2013",
        where="Section 12.3.3",
        review="locator_checked",
        relation="background",
        note=(
            "Locator read in the archived open-access copy (users.aalto.fi). Earlier "
            "locator: Chapter 5."
        ),
    )
    def score(
        self, theta: Sequence[float], observations: Sequence[Observation]
    ) -> tuple[float, ...]:
        """Return the gradient of the EKF objective.

        Args:
            theta: Parameter vector of length ``p``.
            observations: One observation vector or ``None`` per step.

        Returns:
            ``d ell / d theta`` of the EKF objective (not of the likelihood of
            the nonlinear model).

        Raises:
            ValueError: As :meth:`evaluate`.
            AutodiffUnsupportedError: As :meth:`evaluate`.

        Equation:
            [EQ-FILT-EKF-002].

        References:
            [REF-SARKKA-2013, Section 12.3.3], [REF-GRIEWANK-WALTHER-2008, Chapter 3].

        """
        return self.evaluate(theta, observations).score

    @_equation("EQ-FILT-EKF-001")
    @_source("REF-SARKKA-2013", where="Chapter 5", relation="background")
    def at(self, theta: Sequence[float]) -> NonlinearStateSpace:
        """Return the model at one parameter value for the existing EKF.

        The returned :class:`~uncertis.inverse.filtering.NonlinearStateSpace` carries
        the same maps and Jacobians with ``theta`` fixed, so
        :func:`uncertis.inverse.filtering.extended_kalman_filter` computes the same
        objective by its own code.

        Args:
            theta: Parameter vector of length ``p``.

        Returns:
            Model with plain-float covariances and prior.

        Raises:
            ValueError: If ``theta`` has the wrong length or a covariance is
                invalid.

        Equation:
            [EQ-FILT-EKF-001].

        References:
            [REF-SARKKA-2013, Chapter 5].

        """
        point = self._theta(theta)

        def evaluated(spec: object) -> object:
            """Evaluate a function-or-constant at ``point``.

            References:
                [EQ-FILT-EKF-002]. No mathematical equation is evaluated.

            """
            return spec(point) if callable(spec) else spec

        def transition(x: Sequence[float]) -> Sequence[float]:
            """Apply ``f(x, theta)``.

            References:
                [EQ-FILT-SSM-002]. No mathematical equation is evaluated.

            """
            return self.transition(x, point)

        def observation(x: Sequence[float]) -> Sequence[float]:
            """Apply ``h(x, theta)``.

            References:
                [EQ-FILT-SSM-002]. No mathematical equation is evaluated.

            """
            return self.observation(x, point)

        def transition_jacobian(x: Sequence[float]) -> Sequence[Sequence[float]]:
            """Apply ``df/dx(x, theta)``.

            References:
                [EQ-FILT-EKF-001]. No mathematical equation is evaluated.

            """
            return self.transition_jacobian(x, point)

        def observation_jacobian(x: Sequence[float]) -> Sequence[Sequence[float]]:
            """Apply ``dh/dx(x, theta)``.

            References:
                [EQ-FILT-EKF-001]. No mathematical equation is evaluated.

            """
            return self.observation_jacobian(x, point)

        return NonlinearStateSpace(
            transition,
            observation,
            cast("Sequence[Sequence[float]]", evaluated(self.process_covariance)),  # type: ignore[arg-type]
            cast("Sequence[Sequence[float]]", evaluated(self.observation_covariance)),  # type: ignore[arg-type]
            cast("Sequence[float]", evaluated(self.initial_mean)),  # type: ignore[arg-type]
            cast("Sequence[Sequence[float]]", evaluated(self.initial_covariance)),  # type: ignore[arg-type]
            state_dimension=self.state_dimension,
            observation_dimension=self.observation_dimension,
            transition_jacobian_function=transition_jacobian,
            observation_jacobian_function=observation_jacobian,
        )
