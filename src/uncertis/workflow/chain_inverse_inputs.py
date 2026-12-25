"""Uncertain input quantities propagated through the inverse study of a chain.

Experimental.

:mod:`uncertis.workflow.chain_inverse` takes the influence inputs of a chain
(temperature, pressure, loading) as known. Here they are named inputs
``w_j`` with a nominal value, a standard uncertainty ``u_j`` and a
sensitivity, and the inverse study of the parameters ``theta`` of the chain
carries them through [EQ-MEAS-INST-040]:

- the record is ``y = G(theta, w) + e`` with ``e ~ N(0, R)``, independent
  inputs ``w_j ~ N(w0_j, u_j^2)`` that are one unknown value for the whole
  record, and the Gaussian prior of the plain study;
- the plain study is the study of :func:`chain_inverse_problem` at the
  nominal inputs. Its MAP ``theta_hat`` and covariance ``C0`` are the
  stage results; the first-order derivative of the MAP in the inputs is
  ``A = dtheta_hat / dw = -C0 J_theta' R^-1 J_w`` and the propagated
  covariance is ``C0 + A diag(u^2) A'``;
- the second view treats the inputs as nuisance quantities and moves them
  into the noise: a study with the covariance ``R + J_w diag(u^2) J_w'``
  (a record covariance in which the shared input correlates the readings)
  has the marginal covariance
  ``(J_theta' (R + J_w diag(u^2) J_w')^-1 J_theta + P^-1)^-1``;
- a seeded Monte Carlo over the inputs that solves the MAP again for every
  draw, and a seeded replication study of the three intervals.

With every ``u_j = 0`` all three covariances equal ``C0`` and the marginal
study is the plain study.

Common pitfalls:
    - The propagated covariance is the law of propagation applied to the
      MAP: it ignores that the data may say something about an input. The
      marginal covariance uses it, and is never larger in the trace; the two
      are equal when an input is confounded with a parameter (a shared
      offset), which the data cannot separate.
    - ``A`` is the Gauss-Newton derivative of the MAP: it drops the term of
      the residual times the second derivative of ``G``. It is exact for the
      derivative at a point of zero residual and approximate otherwise; the
      Monte Carlo and the finite-difference derivative of the re-solved MAP
      measure the gap.
    - The first-order result needs small relative uncertainties of the
      inputs (products ``u_i u_j`` are dropped). The marginal covariance is
      exact only for a model linear in ``w``.
    - A given sensitivity is taken as it is: a callable receives ``theta``
      and may depend on it, a vector does not.

Guide: docs/foundations/measurement-and-calibration.md

References:
    [REF-JCGM-100-2008], [REF-KAIPIO-SOMERSALO-2007].

"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from statistics import NormalDist

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import require_finite_real
from uncertis.core._checks import finite_entries, known_number, seeded_generator
from uncertis.inverse import NonlinearBayesProblem
from uncertis.measurement import MeasurementChain
from uncertis.numerics.linalg import (
    DenseCovariance,
    DenseOperator,
    Matrix,
    Vector,
    as_vector,
    inverse_spd,
)
from uncertis.workflow.chain_inverse import (
    ChainForwardModel,
    ChainInverseProblem,
    chain_inverse_problem,
)
from uncertis.workflow.inverse_study import InverseStudy

__all__ = [
    "ChainInputInverse",
    "InputMonteCarlo",
    "InputPropagation",
    "InputReplicationStudy",
    "UncertainInput",
    "chain_input_inverse",
    "input_noise_covariance",
    "input_sensitivities",
]

InputBuilder = Callable[[Sequence[float], Sequence[float]], MeasurementChain]
Sensitivity = Callable[[Sequence[float]], Sequence[float]] | Sequence[float]


# ------------------------------------------------------- small dense helpers


@_equation("EQ-MEAS-INST-040")
def _matmul(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> Matrix:
    """Return the product of two dense matrices.

    Args:
        a: Matrix with ``r`` rows and ``k`` columns.
        b: Matrix with ``k`` rows and ``c`` columns.

    Returns:
        ``a b``.

    References:
        [EQ-MEAS-INST-040]. No mathematical equation is evaluated.

    """
    cols = list(zip(*b, strict=True))
    return tuple(
        tuple(math.fsum(x * y for x, y in zip(row, col, strict=True)) for col in cols)
        for row in a
    )


@_equation("EQ-MEAS-INST-040")
def _transpose(a: Sequence[Sequence[float]]) -> Matrix:
    """Return the transpose of a dense matrix.

    Args:
        a: Matrix.

    Returns:
        ``a'``.

    References:
        [EQ-MEAS-INST-040]. No mathematical equation is evaluated.

    """
    return tuple(tuple(c) for c in zip(*a, strict=True))


@_equation("EQ-MEAS-INST-040")
def _spd_inverse(a: Sequence[Sequence[float]]) -> Matrix:
    """Return the inverse of a symmetric positive definite matrix.

    Args:
        a: Matrix that is symmetric up to rounding.

    Returns:
        The inverse of ``(a + a') / 2``.

    References:
        [EQ-MEAS-INST-040]. No mathematical equation is evaluated.

    """
    n = len(a)
    sym = tuple(tuple(0.5 * (a[i][j] + a[j][i]) for j in range(n)) for i in range(n))
    return inverse_spd(sym)


@_equation("EQ-MEAS-INST-040")
def _matvec(a: Sequence[Sequence[float]], v: Sequence[float]) -> Vector:
    """Return the product of a matrix and a vector.

    Args:
        a: Matrix.
        v: Vector.

    Returns:
        ``a v``.

    References:
        [EQ-MEAS-INST-040]. No mathematical equation is evaluated.

    """
    return tuple(math.fsum(x * y for x, y in zip(row, v, strict=True)) for row in a)


# ---------------------------------------------------------- the named inputs


@dataclass(frozen=True)
class UncertainInput:
    """An influence input of the chain with its standard uncertainty.

    Attributes:
        name: Label (temperature, pressure, loading, ...).
        nominal: Nominal value ``w0``.
        sd: Standard uncertainty ``u >= 0``.
        sensitivity: ``dy / dw`` per reading, either a vector of the record
            length, or a function of ``theta`` that returns one, or ``None``
            to take it by central differences of the chain.

    References:
        [EQ-MEAS-INST-040].

    """

    name: str
    nominal: float
    sd: float
    sensitivity: Sensitivity | None = None

    @_equation("EQ-MEAS-INST-040")
    def __post_init__(self) -> None:
        """Validate the fields.

        Raises:
            ValueError: If the name is empty, a number is not finite or the
                standard uncertainty is negative.

        References:
            [EQ-MEAS-INST-040]. No mathematical equation is evaluated.

        """
        if not self.name.strip():
            raise ValueError("name must not be empty")
        require_finite_real(self.nominal, name="nominal")
        if require_finite_real(self.sd, name="sd") < 0.0:
            raise ValueError("sd must not be negative")


@_equation("EQ-MEAS-INST-040")
@_scientific_method(
    "uncertis.input_sensitivities",
    operation="measurement.instrument.input_sensitivity_matrix",
)
def input_sensitivities(
    build: InputBuilder,
    inputs: Sequence[UncertainInput],
    theta: Sequence[float],
    q: Sequence[float],
    dt: float = 1.0,
    *,
    step: float = 1e-4,
) -> Matrix:
    """Return ``dy_k / dw_j`` as a matrix with one column per input.

    A sensitivity that is given is used as it is; the others are central
    differences of the latent prediction of ``build(theta, w)`` with step
    ``step (1 + |w_j|)``.

    Args:
        build: Function ``(theta, w) -> chain``.
        inputs: The named inputs.
        theta: Parameters at which the sensitivities are taken.
        q: Quantity values of the record.
        dt: Sampling interval.
        step: Relative finite-difference step, positive.

    Returns:
        ``m`` rows of length ``p``.

    Raises:
        ValueError: If the step is not positive or a given sensitivity has
            not the record length.

    References:
        [EQ-MEAS-INST-040].

    """
    known_number(dt, "dt")
    finite_entries((theta, q), "theta and q")
    if not step > 0.0 or not math.isfinite(step):
        raise ValueError("step must be positive and finite")
    m = len(q)
    nominal = [u.nominal for u in inputs]
    columns: list[Vector] = []
    for j, item in enumerate(inputs):
        given = item.sensitivity
        if given is not None:
            vec = as_vector(given(tuple(theta)) if callable(given) else given)
            if len(vec) != m:
                raise ValueError(f"the sensitivity of {item.name!r} needs {m} values")
            columns.append(vec)
            continue
        h = step * (1.0 + abs(nominal[j]))
        up, dn = list(nominal), list(nominal)
        up[j] += h
        dn[j] -= h
        gu = build(tuple(theta), tuple(up)).predict_latent(q, dt)
        gd = build(tuple(theta), tuple(dn)).predict_latent(q, dt)
        columns.append(tuple((a - b) / (2.0 * h) for a, b in zip(gu, gd, strict=True)))
    return tuple(zip(*columns, strict=True)) if columns else tuple(() for _ in q)


@_equation("EQ-MEAS-INST-040")
@_scientific_method(
    "uncertis.input_noise_covariance",
    operation="measurement.instrument.input_uncertainty_covariance",
)
def input_noise_covariance(
    inputs: Sequence[UncertainInput], sensitivities: Sequence[Sequence[float]]
) -> Matrix:
    """Return the record covariance ``J_w diag(u^2) J_w'`` of the inputs.

    Args:
        inputs: The named inputs.
        sensitivities: The matrix of :func:`input_sensitivities`.

    Returns:
        The ``m x m`` covariance that the shared inputs induce in the readings.

    References:
        [EQ-MEAS-INST-040].

    """
    m = len(sensitivities)
    return tuple(
        tuple(
            math.fsum(
                sensitivities[k][j] * sensitivities[ell][j] * u.sd**2
                for j, u in enumerate(inputs)
            )
            for ell in range(m)
        )
        for k in range(m)
    )


# ------------------------------------------------------------ result records


@dataclass(frozen=True)
class InputPropagation:
    """The estimate with its first-order input uncertainty.

    Attributes:
        names: Names of the inputs.
        theta_hat: MAP of the plain study (nominal inputs).
        plain_covariance: ``C0``, the covariance of the plain study.
        theta_jacobian: ``J_theta`` at ``theta_hat``.
        input_jacobian: ``J_w`` at ``theta_hat``.
        noise_covariance: ``R``.
        map_sensitivity: ``A = dtheta_hat / dw`` (``n x p``).
        input_covariance: ``A diag(u^2) A'``.
        propagated_covariance: ``C0 + A diag(u^2) A'``.
        marginal_mean: MAP of the study with the covariance
            ``R + J_w diag(u^2) J_w'``.
        marginal_covariance: Covariance of that study.
        contributions: Variance of each parameter from each input,
            ``(A_ij u_j)^2``, by input name.
        plain_study: The plain :class:`InverseStudy` (map and Laplace run).
        marginal_study: The study with the input covariance in the noise.

    References:
        [EQ-MEAS-INST-040].

    """

    names: tuple[str, ...]
    theta_hat: Vector
    plain_covariance: Matrix
    theta_jacobian: Matrix
    input_jacobian: Matrix
    noise_covariance: Matrix
    map_sensitivity: Matrix
    input_covariance: Matrix
    propagated_covariance: Matrix
    marginal_mean: Vector
    marginal_covariance: Matrix
    contributions: Mapping[str, Vector]
    plain_study: InverseStudy
    marginal_study: InverseStudy


@dataclass(frozen=True)
class InputMonteCarlo:
    """Monte Carlo over the inputs with the MAP solved again for each draw.

    Attributes:
        draws: Number of draws ``N``.
        mean: Mean of ``theta_hat(w_r)``.
        mean_se: Standard error of each mean component.
        covariance: Sample covariance of ``theta_hat(w_r)``.
        variance_se: Approximate standard error of each variance,
            ``var sqrt(2 / (N - 1))`` (normal draws).

    References:
        [EQ-MEAS-INST-041].

    """

    draws: int
    mean: Vector
    mean_se: Vector
    covariance: Matrix
    variance_se: Vector


@dataclass(frozen=True)
class InputReplicationStudy:
    """Seeded replications with an input drawn for every record.

    Attributes:
        replications: Number of records.
        level: Nominal level of the intervals.
        estimators: Names of the three interval constructions.
        mean_error: Mean of ``theta_hat - theta`` per estimator and parameter
            (the two plain constructions share the plain estimate).
        variance: Sample variance of the error per estimator and parameter.
        coverage: Coverage per estimator and parameter.
        coverage_se: ``sqrt(c (1 - c) / R)`` of each coverage.
        mean_sd: Mean reported standard deviation per estimator and
            parameter.

    References:
        [EQ-MEAS-INST-041].

    """

    replications: int
    level: float
    estimators: tuple[str, ...]
    mean_error: tuple[Vector, ...]
    variance: tuple[Vector, ...]
    coverage: tuple[Vector, ...]
    coverage_se: tuple[Vector, ...]
    mean_sd: tuple[Vector, ...]


# --------------------------------------------------------------- the solver


@_equation("EQ-MEAS-INST-040")
def _gauss_newton(
    value: Callable[[Sequence[float]], Vector],
    jacobian: Callable[[Sequence[float]], Matrix],
    data: Sequence[float],
    noise_inverse: Matrix,
    prior_mean: Sequence[float],
    prior_precision: Sequence[float],
    start: Sequence[float],
    *,
    max_iterations: int = 80,
    tolerance: float = 1e-13,
) -> Vector:
    """Return the MAP by Gauss-Newton steps with backtracking.

    Minimizes ``1/2 (y - G)' R^-1 (y - G) + 1/2 (t - m)' P^-1 (t - m)``.

    Args:
        value: ``theta -> G(theta)``.
        jacobian: ``theta -> J(theta)`` as rows.
        data: Record ``y``.
        noise_inverse: ``R^-1``.
        prior_mean: ``m``.
        prior_precision: Diagonal of ``P^-1``.
        start: Starting parameters.
        max_iterations: Iteration cap.
        tolerance: Relative step size at which the iteration stops.

    Returns:
        The parameters of the last iteration.

    References:
        [EQ-MEAS-INST-040].

    """
    n = len(start)

    def objective(theta: Sequence[float]) -> float:
        """Return the penalized misfit at ``theta``.

        Args:
            theta: Parameters.

        Returns:
            ``1/2 r' R^-1 r + 1/2 d' P^-1 d``.

        References:
            [EQ-MEAS-INST-040].

        """
        g = value(theta)
        r = [y - v for y, v in zip(data, g, strict=True)]
        rr = _matvec(noise_inverse, r)
        misfit = 0.5 * math.fsum(a * b for a, b in zip(r, rr, strict=True))
        pen = 0.5 * math.fsum(
            p * (t - c) ** 2
            for p, t, c in zip(prior_precision, theta, prior_mean, strict=True)
        )
        return misfit + pen

    theta = list(start)
    current = objective(theta)
    for _ in range(max_iterations):
        jac = jacobian(theta)
        g = value(theta)
        r = [y - v for y, v in zip(data, g, strict=True)]
        jt = _transpose(jac)
        jr = _matmul(jt, noise_inverse)
        hess = [list(row) for row in _matmul(jr, jac)]
        grad = list(_matvec(jr, r))
        for i in range(n):
            hess[i][i] += prior_precision[i]
            grad[i] -= prior_precision[i] * (theta[i] - prior_mean[i])
        delta = _matvec(_spd_inverse(hess), grad)
        scale = 1.0
        for _ in range(40):
            trial = [t + scale * d for t, d in zip(theta, delta, strict=True)]
            value_trial = objective(trial)
            if value_trial <= current:
                break
            scale *= 0.5
        else:
            return tuple(theta)
        size = max(
            abs(scale * d) / (1.0 + abs(t)) for d, t in zip(delta, theta, strict=True)
        )
        theta, current = trial, value_trial
        if size < tolerance:
            break
    return tuple(theta)


# ----------------------------------------------------------- the main object


class ChainInputInverse:
    """The inverse study of a chain whose influence inputs are uncertain.

    References:
        [EQ-MEAS-INST-040], [EQ-MEAS-INST-041].

    """

    @_equation("EQ-MEAS-INST-040")
    def __init__(
        self,
        build: InputBuilder,
        inputs: Sequence[UncertainInput],
        q: Sequence[float],
        data: Sequence[float],
        *,
        prior_mean: Sequence[float],
        prior_sd: Sequence[float],
        dt: float = 1.0,
        step: float = 1e-6,
        input_step: float = 1e-4,
    ) -> None:
        """Build the plain problem at the nominal inputs.

        Args:
            build: Function ``(theta, w) -> chain``; deterministic stages
                first and a white or cross-channel Gaussian noise stage last
                (see :func:`chain_inverse_problem`).
            inputs: The named inputs (at least one).
            q: Quantity values of the record.
            data: Recorded values.
            prior_mean: Prior mean of ``theta``.
            prior_sd: Prior standard deviations, positive.
            dt: Sampling interval.
            step: Relative finite-difference step of the Jacobian in
                ``theta``.
            input_step: Relative finite-difference step of the inputs.

        Raises:
            ValueError: If there is no input, names repeat, or the plain
                problem is refused.

        References:
            [EQ-MEAS-INST-040]. No mathematical equation is evaluated.

        """
        if not inputs:
            raise ValueError("at least one input is needed")
        names = [u.name for u in inputs]
        if len(set(names)) != len(names):
            raise ValueError("input names must be distinct")
        self._build = build
        self.inputs = tuple(inputs)
        self._dt = dt
        self._step = step
        self._input_step = input_step
        self.q = as_vector(q, name="q")
        self.data = as_vector(data, name="data")
        self.prior_mean = as_vector(prior_mean, name="prior_mean")
        self.prior_sd = as_vector(prior_sd, name="prior_sd")
        self._nominal = tuple(u.nominal for u in self.inputs)
        self.plain: ChainInverseProblem = chain_inverse_problem(
            lambda theta: build(tuple(theta), self._nominal),
            q,
            data,
            prior_mean=prior_mean,
            prior_sd=prior_sd,
            dt=dt,
            step=step,
        )

    @property
    @_equation("EQ-MEAS-INST-040")
    def nominal(self) -> tuple[float, ...]:
        """Return the nominal input values.

        Returns:
            ``w0``.

        References:
            [EQ-MEAS-INST-040]. No mathematical equation is evaluated.

        """
        return self._nominal

    @_equation("EQ-MEAS-INST-040")
    def sensitivities(self, theta: Sequence[float]) -> Matrix:
        """Return ``J_w`` at ``theta`` and the nominal inputs.

        Args:
            theta: Parameters.

        Returns:
            The matrix of :func:`input_sensitivities`.

        References:
            [EQ-MEAS-INST-040].

        """
        return input_sensitivities(
            self._build,
            self.inputs,
            theta,
            self.q,
            self._dt,
            step=self._input_step,
        )

    @_equation("EQ-MEAS-INST-040")
    @_equation("EQ-WF-CHAININV-001")
    def noise_matrix(self) -> Matrix:
        """Return the dense noise covariance ``R`` of the chain.

        Returns:
            ``R`` from the covariance factor of the plain problem.

        References:
            [EQ-MEAS-INST-040], [EQ-WF-CHAININV-001].

        """
        m = len(self.q)
        noise = self.plain.noise
        cols = []
        for k in range(m):
            e = [0.0] * m
            e[k] = 1.0
            cols.append(noise.apply(e))  # type: ignore[attr-defined]
        return tuple(zip(*cols, strict=True))

    @_equation("EQ-MEAS-INST-040")
    def effective_noise(self, theta: Sequence[float]) -> Matrix:
        """Return ``R + J_w diag(u^2) J_w'`` at ``theta``.

        Args:
            theta: Parameters at which the sensitivities are taken.

        Returns:
            The record covariance of the marginal view.

        Raises:
            ValueError: If a number is missing or infinite.

        References:
            [EQ-MEAS-INST-040].

        """
        finite_entries(theta, "theta")
        extra = input_noise_covariance(self.inputs, self.sensitivities(theta))
        r = self.noise_matrix()
        return tuple(
            tuple(r[k][ell] + extra[k][ell] for ell in range(len(r)))
            for k in range(len(r))
        )

    @_equation("EQ-MEAS-INST-040")
    def marginal_study(self, theta: Sequence[float], *, seed: int = 0) -> InverseStudy:
        """Return the study with the input covariance moved into the noise.

        Args:
            theta: Parameters at which the sensitivities are linearized
                (the MAP of the plain study).
            seed: Root seed.

        Returns:
            An :class:`InverseStudy` of the forward model at the nominal
            inputs with the noise ``R + J_w diag(u^2) J_w'``.

        References:
            [EQ-MEAS-INST-040].

        """
        n = len(self.prior_mean)
        factor = DenseOperator(
            tuple(
                tuple(self.prior_sd[i] if i == j else 0.0 for j in range(n))
                for i in range(n)
            )
        )
        problem = NonlinearBayesProblem(
            self.plain.forward,
            self.data,
            noise=DenseCovariance(self.effective_noise(theta)),
            prior_factor=factor,
            prior_mean=self.prior_mean,
        )
        return InverseStudy(
            problem, seed=seed, label="Inverse study with uncertain inputs"
        )

    @_equation("EQ-INV-LAPX-003")
    @_equation("EQ-MEAS-INST-040")
    def _gauss_newton_covariance(self, j_theta: Matrix, noise: Matrix) -> Matrix:
        """Return the Gauss-Newton posterior covariance at a Jacobian.

        Args:
            j_theta: ``J_theta`` at the MAP.
            noise: Record covariance of the study.

        Returns:
            ``(J' noise^-1 J + P^-1)^-1``, the covariance of the Laplace
            approximation without its eigenvalue truncation.

        References:
            [EQ-MEAS-INST-040], [EQ-INV-LAPX-003].

        """
        jr = _matmul(_transpose(j_theta), _spd_inverse(noise))
        h = [list(row) for row in _matmul(jr, j_theta)]
        for i, s in enumerate(self.prior_sd):
            h[i][i] += 1.0 / s**2
        return _spd_inverse(h)

    @_equation("EQ-MEAS-INST-040")
    @_source("REF-JCGM-100-2008", where=None, relation="background")
    def propagate(self, *, seed: int = 0) -> InputPropagation:
        """Run the plain study and propagate the inputs through it.

        Args:
            seed: Root seed of the two studies.

        Returns:
            The :class:`InputPropagation`.

        References:
            [EQ-MEAS-INST-040], [REF-JCGM-100-2008].

        """
        plain = self.plain.study(seed=seed)
        plain.map()
        plain.laplace(threshold=1e-12)
        theta_hat = tuple(plain.latest("map").result.physical)
        j_theta = self.plain.forward.jacobian(theta_hat)
        j_w = self.sensitivities(theta_hat)
        r = self.noise_matrix()
        c0 = self._gauss_newton_covariance(j_theta, r)
        r_inv = _spd_inverse(r)
        b = _matmul(_matmul(_transpose(j_theta), r_inv), j_w)
        a = tuple(tuple(-x for x in row) for row in _matmul(c0, b))
        n, p = len(self.prior_mean), len(self.inputs)
        u2 = [u.sd**2 for u in self.inputs]
        cin = tuple(
            tuple(
                math.fsum(a[i][j] * a[k][j] * u2[j] for j in range(p)) for k in range(n)
            )
            for i in range(n)
        )
        total = tuple(tuple(c0[i][k] + cin[i][k] for k in range(n)) for i in range(n))
        marginal = self.marginal_study(theta_hat, seed=seed)
        marginal.map()
        marginal.laplace(threshold=1e-12)
        contrib = {
            u.name: tuple((a[i][j]) ** 2 * u2[j] for i in range(n))
            for j, u in enumerate(self.inputs)
        }
        return InputPropagation(
            tuple(u.name for u in self.inputs),
            theta_hat,
            c0,
            j_theta,
            j_w,
            r,
            a,
            cin,
            total,
            tuple(marginal.latest("map").result.physical),
            self._gauss_newton_covariance(j_theta, self.effective_noise(theta_hat)),
            contrib,
            plain,
            marginal,
        )

    # ----- seeded studies --------------------------------------------------
    @_equation("EQ-MEAS-INST-041")
    def _solver(
        self,
        inputs_value: Sequence[float],
        noise_inverse: Matrix,
    ) -> Callable[[Sequence[float], Sequence[float]], Vector]:
        """Return a MAP solver for the chain at given input values.

        Args:
            inputs_value: Input values ``w`` of the chain.
            noise_inverse: ``R^-1`` of the solver.

        Returns:
            A function ``(data, start) -> theta_hat``.

        References:
            [EQ-MEAS-INST-041].

        """
        w = tuple(inputs_value)
        forward = ChainForwardModel(
            lambda theta: self._build(tuple(theta), w),
            len(self.prior_mean),
            self.q,
            self._dt,
            step=self._step,
            check_at=self.prior_mean,
        )
        precision = [1.0 / s**2 for s in self.prior_sd]

        def solve(data: Sequence[float], start: Sequence[float]) -> Vector:
            """Return the MAP of ``data`` from ``start``.

            Args:
                data: Record.
                start: Starting parameters.

            Returns:
                The MAP.

            References:
                [EQ-MEAS-INST-041].

            """
            return _gauss_newton(
                forward.value,
                forward.jacobian,
                data,
                noise_inverse,
                self.prior_mean,
                precision,
                start,
            )

        return solve

    @_equation("EQ-MEAS-INST-041")
    def _draw_inputs(self, rng: random.Random) -> tuple[float, ...]:
        """Draw the input values from ``N(w0, diag(u^2))``.

        Args:
            rng: Random generator.

        Returns:
            One value per input.

        References:
            [EQ-MEAS-INST-041].

        """
        return tuple(rng.gauss(u.nominal, u.sd) for u in self.inputs)

    @_equation("EQ-MEAS-INST-041")
    def monte_carlo(
        self, draws: int, *, seed: int = 0, start: Sequence[float] | None = None
    ) -> InputMonteCarlo:
        """Draw the inputs and solve the MAP of the same data for each draw.

        Args:
            draws: Number of draws, at least 2.
            seed: Seed of the generator.
            start: Starting parameters (default the prior mean).

        Returns:
            The :class:`InputMonteCarlo`.

        Raises:
            ValueError: If ``draws < 2``.

        References:
            [EQ-MEAS-INST-041].

        """
        if draws < 2:
            raise ValueError("draws must be at least 2")
        rng = seeded_generator(seed)
        r_inv = _spd_inverse(self.noise_matrix())
        begin = tuple(self.prior_mean if start is None else start)
        sample: list[Vector] = []
        for _ in range(draws):
            w = self._draw_inputs(rng)
            sample.append(self._solver(w, r_inv)(self.data, begin))
        n = len(begin)
        mean = tuple(math.fsum(s[i] for s in sample) / draws for i in range(n))
        cov = tuple(
            tuple(
                math.fsum((s[i] - mean[i]) * (s[k] - mean[k]) for s in sample)
                / (draws - 1)
                for k in range(n)
            )
            for i in range(n)
        )
        return InputMonteCarlo(
            draws,
            mean,
            tuple(math.sqrt(cov[i][i] / draws) for i in range(n)),
            cov,
            tuple(cov[i][i] * math.sqrt(2.0 / (draws - 1)) for i in range(n)),
        )

    @_equation("EQ-MEAS-INST-041")
    def replication_study(
        self,
        truth: Sequence[float],
        replications: int,
        *,
        seed: int = 0,
        level: float = 0.9,
    ) -> InputReplicationStudy:
        """Simulate records with a drawn input and compare three intervals.

        For each record the true inputs are drawn from ``N(w0, diag(u^2))``,
        the data come from the chain at ``(truth, w)``, and the plain MAP
        (nominal inputs) and the marginal MAP (noise with the input
        covariance, linearized at the plain MAP) are computed. The three
        intervals are the plain MAP with ``C0``, the plain MAP with the
        propagated covariance (both with the covariances of this object's
        data) and the marginal MAP with the marginal covariance.

        Args:
            truth: True parameters.
            replications: Number of records, at least 2.
            seed: Seed of the generator.
            level: Nominal two-sided level in ``(0, 1)``.

        Returns:
            The :class:`InputReplicationStudy`.

        Raises:
            ValueError: If an argument is out of range.

        References:
            [EQ-MEAS-INST-041].

        """
        if replications < 2:
            raise ValueError("replications must be at least 2")
        if not 0.0 < level < 1.0:
            raise ValueError("level must lie in (0, 1)")
        theta_true = as_vector(truth, name="truth")
        n = len(theta_true)
        prop = self.propagate(seed=seed)
        z = NormalDist().inv_cdf(0.5 + level / 2.0)
        sds = (
            tuple(math.sqrt(prop.plain_covariance[i][i]) for i in range(n)),
            tuple(math.sqrt(prop.propagated_covariance[i][i]) for i in range(n)),
            tuple(math.sqrt(prop.marginal_covariance[i][i]) for i in range(n)),
        )
        r = prop.noise_covariance
        r_inv = _spd_inverse(r)
        plain_solver = self._solver(self._nominal, r_inv)
        rng = seeded_generator(seed)
        errors: list[list[Vector]] = [[], [], []]
        for _ in range(replications):
            w = self._draw_inputs(rng)
            chain = self._build(theta_true, w)
            y = tuple(chain.simulate(self.q, self._dt, rng).output)
            plain_hat = plain_solver(y, self.prior_mean)
            eff = self.effective_noise(plain_hat)
            marginal_hat = self._solver(self._nominal, _spd_inverse(eff))(y, plain_hat)
            e_plain = tuple(a - b for a, b in zip(plain_hat, theta_true, strict=True))
            e_marg = tuple(a - b for a, b in zip(marginal_hat, theta_true, strict=True))
            errors[0].append(e_plain)
            errors[1].append(e_plain)
            errors[2].append(e_marg)
        names = ("plain", "propagated", "marginal")
        mean_err, var, cov_rate, cov_se = [], [], [], []
        for idx in range(3):
            sample = errors[idx]
            mu = tuple(math.fsum(s[i] for s in sample) / replications for i in range(n))
            mean_err.append(mu)
            var.append(
                tuple(
                    math.fsum((s[i] - mu[i]) ** 2 for s in sample) / (replications - 1)
                    for i in range(n)
                )
            )
            rate = tuple(
                sum(abs(s[i]) <= z * sds[idx][i] for s in sample) / replications
                for i in range(n)
            )
            cov_rate.append(rate)
            cov_se.append(tuple(math.sqrt(c * (1.0 - c) / replications) for c in rate))
        return InputReplicationStudy(
            replications,
            level,
            names,
            tuple(mean_err),
            tuple(var),
            tuple(cov_rate),
            tuple(cov_se),
            sds,
        )


@_equation("EQ-MEAS-INST-040")
@_scientific_method(
    "uncertis.chain_input_inverse", operation="inverse.chain.input_uncertainty"
)
def chain_input_inverse(
    build: InputBuilder,
    inputs: Sequence[UncertainInput],
    q: Sequence[float],
    data: Sequence[float],
    *,
    prior_mean: Sequence[float],
    prior_sd: Sequence[float],
    dt: float = 1.0,
    step: float = 1e-6,
    input_step: float = 1e-4,
) -> ChainInputInverse:
    """Return the inverse study of a chain with uncertain named inputs.

    Args:
        build: Function ``(theta, w) -> chain``.
        inputs: The named inputs with nominal values, standard
            uncertainties and optional sensitivities.
        q: Quantity values of the record.
        data: Recorded values.
        prior_mean: Prior mean of ``theta``.
        prior_sd: Prior standard deviations, positive.
        dt: Sampling interval.
        step: Relative finite-difference step in ``theta``.
        input_step: Relative finite-difference step in the inputs.

    Returns:
        The :class:`ChainInputInverse`.

    References:
        [EQ-MEAS-INST-040].

    """
    return ChainInputInverse(
        build,
        inputs,
        q,
        data,
        prior_mean=prior_mean,
        prior_sd=prior_sd,
        dt=dt,
        step=step,
        input_step=input_step,
    )
