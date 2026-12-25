"""Randomized quasi-Monte Carlo and a linearized control for the nested gain.

Experimental.

:func:`uncertis.measurement.design.nested_monte_carlo_eig` estimates the expected
information gain of a design ``d`` for ``y_j = g(theta; d_j) + e_j``,
``e_j ~ N(0, s_j^2)``, ``theta ~ N(m, S)``, by drawing outer pairs
``(theta_n, y_n)`` and, for each, ``M`` fresh inner draws of ``theta`` for the
evidence. This module keeps that estimator and reduces its variance in two
ways, both derived here and measured against closed forms and brute-force
quadrature in the tests (no source was read for them):

Randomized quasi-Monte Carlo (EQ-MEAS-DES-094). The outer vector
``(z_theta, z_e)`` of standard normal coordinates and the inner vector
``z_theta`` of each outer point are mapped from a randomized rule on the unit
cube (a randomly shifted rank-1 lattice or scrambled Halton points) through
the standard normal inverse distribution function. Every randomized point is
uniform on the cube, so the inner mean is unbiased for the evidence of the
outer point it belongs to, and the replicate means over independent
randomizations are unbiased for the expectation of the nested estimator that
uses independent draws. The inner randomization is independent for every
outer point. The inner log of a mean keeps the upward bias of the nested
estimator, whose size now depends on the variance of the inner mean, which
the rule lowers.

Linearized control variate (EQ-MEAS-DES-093, EQ-MEAS-DES-095). The forward
model is linearized at the prior mean, ``g_lin(theta) = g(m) + J (theta -
m)``. The linearized model is a linear-Gaussian experiment, so its gain
``G_lin = 1/2 (ln det C - ln det R)`` with ``C = R + J S J'`` is known
exactly, and the log density ratio of the linearized model at the same
random numbers,

``h = ln p_lin(y_lin | theta) - ln p_lin(y_lin)``, ``y_lin = g_lin(theta) +
s z_e``,

has mean exactly ``G_lin``. The adjusted term ``T - b (h - G_lin)`` has the
same expectation as ``T``, the term of the nested estimator, for every fixed
``b``, so the control variate adds no bias and removes the part of the outer
variance that the linearization explains; the coefficient ``b`` is fixed, or
estimated on an independent pilot sample so that it stays fixed for the main
sample. A second, *matched*, control replaces ``h`` by the nested statistic
of the linearized model computed with the same inner draws: it also cancels
the inner bias to the extent that the two models agree, and in a linear
model it reproduces ``G_lin`` exactly, but its expectation is
``G_lin`` only as ``M`` grows, so for a nonlinear model it is a
bias-cancelling approximation and not an unbiased control. With the
coefficient zero both controls leave the estimate bit-for-bit equal to the
plain estimator.

Studies (EQ-MEAS-DES-096). :func:`variance_reduction_study` repeats named
configurations over independent seeded streams and reports the mean, the
variance of the estimate with the standard error of its logarithm (from the
fourth central moment) and the variance ratio to a baseline with the
standard error of its logarithm.

Main entry points:
    ``linearize_experiment``: the exact gain and the control of the
        linearized model.
    ``nested_eig_with_control``: the nested estimate with a chosen outer and
        inner rule and a chosen control.
    ``variance_reduction_study``: variance of the estimate over seeds for
        named configurations, with ratios to a baseline and their standard
        errors.

Assumptions:
    Scalar observations with independent Gaussian noise, a Gaussian prior and
    a forward model that is finite on the prior's support, as in
    :class:`~uncertis.measurement.design.NonlinearExperimentModel`.

Common pitfalls:
    - The outer control and the replicate mean leave the upward bias of the
      nested estimator unchanged; only the matched control and a larger
      inner size change it.
    - A randomized rule needs at least two replicates for an error estimate;
      a lattice needs a prime number of points per replicate.
    - A variance ratio holds for the model, budget and rule measured, not as
      a rate.

Layer: ``design`` (5).

Guide: docs/foundations/measurement-and-calibration.md

References:
    [REF-OWEN-2013], [REF-GLASSERMAN-2003], [REF-RAINFORTH-ETAL-2018],
    [REF-HUAN-MARZOUK-2013]. These general references were not read for this
    module; every formula above is derived here and checked by an independent
    route in the tests.

"""

from __future__ import annotations

import functools
import math
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from statistics import NormalDist
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._checks import integer_at_least
from uncertis.core.random_streams import RandomStream, resolve_stream
from uncertis.core.validation import require_non_negative_integer
from uncertis.measurement.design._shared import log_mean_exp as _log_mean_exp
from uncertis.measurement.design.bayesian._shared import plain_normals as _plain_normals
from uncertis.measurement.design.bayesian.nonlinear import (
    NonlinearExperimentModel,
    _check_design,
    _log_kernel,
)
from uncertis.numerics.linalg import Matrix, Vector, cholesky, log_det_spd, solve_lower
from uncertis.uq.sampling import halton, rank1_lattice
from uncertis.uq.sampling.lattice import cbc_generating_vector

__all__ = [
    "LinearizedExperiment",
    "ReducedEigEstimate",
    "VarianceReductionRow",
    "VarianceReductionStudy",
    "linearize_experiment",
    "nested_eig_with_control",
    "variance_reduction_study",
]

_NORMAL = NormalDist()
_RULES = ("mc", "lattice", "halton")
_CONTROLS = ("none", "outer", "matched")


@dataclass(frozen=True, slots=True)
class LinearizedExperiment:
    """The linear-Gaussian experiment that linearizes a nonlinear model.

    Attributes:
        point: Expansion point ``theta_0`` (the prior mean by default).
        center: Prediction ``g(theta_0; d)`` of every design point.
        jacobian: ``m`` by ``p`` matrix ``J`` of derivatives of the
            prediction.
        scales: Noise standard deviations ``s_j``.
        gain: The exact gain ``1/2 (ln det C - ln det R)`` of the linearized
            experiment, with ``C = R + J S J'``.
        evidence_factor: Lower Cholesky factor of ``C``.
        log_det_ratio: ``ln det C - ln det R``, equal to ``2 * gain``.
        model_evaluations: Forward-model calls spent on the Jacobian.

    References:
        [EQ-MEAS-DES-093]. No mathematical equation is evaluated.

    """

    point: Vector
    center: Vector
    jacobian: Matrix
    scales: Vector
    gain: float
    evidence_factor: Matrix
    log_det_ratio: float
    model_evaluations: int

    @_equation("EQ-MEAS-DES-093")
    def predict(self, theta: Sequence[float]) -> Vector:
        """Return the linearized prediction at ``theta``.

        Args:
            theta: Parameter vector.

        Returns:
            ``g(theta_0) + J (theta - theta_0)``.

        References:
            [EQ-MEAS-DES-093]. The first-order expansion of the forward
            model.

        """
        shift = [t - a for t, a in zip(theta, self.point, strict=True)]
        return tuple(
            c + math.fsum(a * b for a, b in zip(row, shift, strict=True))
            for c, row in zip(self.center, self.jacobian, strict=True)
        )

    @_equation("EQ-MEAS-DES-093")
    def log_density_ratio(
        self, theta: Sequence[float], z_noise: Sequence[float]
    ) -> float:
        """Return ``h``, the linearized log density ratio at one outer point.

        Args:
            theta: Parameter draw of the outer point.
            z_noise: Standard normal noise coordinates of the outer point.

        Returns:
            ``-|z|^2 / 2 + |L_C^-1 d|^2 / 2 + gain`` with
            ``d = J (theta - theta_0) + s z``, whose mean is ``gain``.

        References:
            [EQ-MEAS-DES-093].

        """
        shift = [t - a for t, a in zip(theta, self.point, strict=True)]
        deviation = [
            math.fsum(a * b for a, b in zip(row, shift, strict=True)) + s * z
            for row, s, z in zip(self.jacobian, self.scales, z_noise, strict=True)
        ]
        whitened = solve_lower(self.evidence_factor, tuple(deviation))
        return (
            -0.5 * math.fsum(z * z for z in z_noise)
            + 0.5 * math.fsum(w * w for w in whitened)
            + self.gain
        )


@dataclass(frozen=True, slots=True)
class ReducedEigEstimate:
    """A nested gain estimate with a rule, a control and an error estimate.

    Attributes:
        value: The estimate in nats.
        standard_error: Standard error from the replicate means (at least two
            replicates) or from the terms (one replicate of plain draws).
        replicate_values: The replicate means.
        outer_rule: ``"mc"``, ``"lattice"`` or ``"halton"``.
        inner_rule: ``"mc"``, ``"lattice"`` or ``"halton"``.
        control: ``"none"``, ``"outer"`` or ``"matched"``.
        coefficient: The control coefficient ``b`` that was used.
        linear_gain: The exact gain of the linearized model, or ``None``
            without a control.
        outer_samples: Outer points per replicate.
        replicates: Number of replicates.
        inner_samples: Inner points per outer point.
        model_evaluations: Forward-model calls of the main sample, the pilot
            and the linearization.
        bias: ``"upward"``, the direction of the nested estimator's bias.

    References:
        [EQ-MEAS-DES-094], [EQ-MEAS-DES-095].

    """

    value: float
    standard_error: float
    replicate_values: tuple[float, ...]
    outer_rule: str
    inner_rule: str
    control: str
    coefficient: float
    linear_gain: float | None
    outer_samples: int
    replicates: int
    inner_samples: int
    model_evaluations: int
    bias: str


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _positive_int(value: object, name: str, *, minimum: int) -> int:
    """Validate an integer count.

    Args:
        value: Candidate count.
        name: Name used in error messages.
        minimum: Smallest admissible value.

    Returns:
        The count.

    Raises:
        ValueError: If the count is below ``minimum``.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION]. No equation is
        evaluated.

    """
    count = require_non_negative_integer(value, name=name)
    if count < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return count


@_equation("EQ-MEAS-DES-093")
@_scientific_method(
    "uncertis.linearize_experiment",
    operation="measurement.design.linearized_gain_control",
)
def linearize_experiment(
    model: NonlinearExperimentModel,
    design: Sequence[float],
    *,
    point: Sequence[float] | None = None,
    jacobian: Sequence[Sequence[float]] | None = None,
    step: float = 1e-6,
) -> LinearizedExperiment:
    """Linearize the forward model and return the exact gain of the result.

    The Jacobian ``J`` of ``theta -> g(theta; d_j)`` at ``point`` comes from
    central differences with step ``step * (1 + |theta_k|)`` unless given.
    The linearized experiment ``y = g(theta_0) + J (theta - theta_0) + e`` has
    ``C = R + J S J'`` and the closed-form gain
    ``1/2 (ln det C - ln det R)``, equal by the determinant lemma to
    ``1/2 ln det(I + S J' R^-1 J)`` (derived here).

    Args:
        model: Experiment model.
        design: Design points.
        point: Expansion point; the prior mean when omitted.
        jacobian: Exact ``m`` by ``p`` Jacobian; central differences when
            omitted.
        step: Relative step of the central differences, positive.

    Returns:
        The :class:`LinearizedExperiment`.

    Raises:
        TypeError: If ``model`` has the wrong type.
        ValueError: If a shape or the step is invalid.

    References:
        [EQ-MEAS-DES-093].

    """
    points = _check_design(model, design)
    if not (math.isfinite(step) and step > 0.0):
        raise ValueError("step must be positive and finite")
    p = model.dimension
    theta0 = tuple(float(v) for v in (point if point is not None else model.prior_mean))
    if len(theta0) != p:
        raise ValueError("point must have the length of the prior mean")
    scales = model._scales(points)
    center = model._predict(theta0, points)
    evaluations = 1
    if jacobian is None:
        columns: list[Vector] = []
        for k in range(p):
            h = step * (1.0 + abs(theta0[k]))
            up = list(theta0)
            down = list(theta0)
            up[k] += h
            down[k] -= h
            plus = model._predict(tuple(up), points)
            minus = model._predict(tuple(down), points)
            columns.append(
                tuple((a - b) / (2.0 * h) for a, b in zip(plus, minus, strict=True))
            )
            evaluations += 2
        jac: Matrix = tuple(
            tuple(columns[k][j] for k in range(p)) for j in range(len(points))
        )
    else:
        jac = tuple(tuple(float(v) for v in row) for row in jacobian)
        if len(jac) != len(points) or any(len(row) != p for row in jac):
            raise ValueError("jacobian must be len(design) by the prior dimension")
    prior = model.prior_covariance
    evidence = [
        [
            (scales[a] ** 2 if a == b else 0.0)
            + math.fsum(
                jac[a][i] * prior[i][k] * jac[b][k] for i in range(p) for k in range(p)
            )
            for b in range(len(points))
        ]
        for a in range(len(points))
    ]
    evidence_matrix = tuple(tuple(row) for row in evidence)
    factor = cholesky(evidence_matrix)
    log_ratio = log_det_spd(evidence_matrix) - math.fsum(
        2.0 * math.log(s) for s in scales
    )
    return LinearizedExperiment(
        point=theta0,
        center=center,
        jacobian=jac,
        scales=scales,
        gain=0.5 * log_ratio,
        evidence_factor=factor,
        log_det_ratio=log_ratio,
        model_evaluations=evaluations * len(points),
    )


@functools.lru_cache(maxsize=32)
@_equation("EQ-MEAS-DES-094")
def _lattice_vector(size: int, dimension: int) -> tuple[int, ...]:
    """Return a cached constructed generating vector.

    Args:
        size: Prime number of points.
        dimension: Dimension.

    Returns:
        The generating vector of :func:`~uncertis.uq.sampling.cbc_generating_vector`.

    References:
        [EQ-MEAS-DES-094]. No mathematical equation is evaluated.

    """
    return cbc_generating_vector(size, dimension).generating_vector


@_equation("EQ-MEAS-DES-094")
def _normal_points(
    rule: str, size: int, dimension: int, stream: RandomStream
) -> list[tuple[float, ...]]:
    """Return ``size`` standard normal points of a randomized rule.

    Args:
        rule: ``"lattice"`` (random shift) or ``"halton"`` (random digit
            permutations).
        size: Number of points.
        dimension: Dimension.
        stream: Stream of the randomization.

    Returns:
        The unit-cube points mapped coordinate by coordinate through the
        standard normal inverse distribution function.

    References:
        [EQ-MEAS-DES-094].

    """
    if rule == "lattice":
        design = rank1_lattice(
            size, _lattice_vector(size, dimension), shift=True, seed=stream
        )
    else:
        design = halton(size, dimension, scramble=True, seed=stream)
    return [tuple(_NORMAL.inv_cdf(u) for u in point) for point in design.points]


@dataclass(frozen=True)
class _Setup:
    """Quantities shared by every outer point of a run.

    Attributes:
        model: Experiment model.
        points: Design points.
        factor: Cholesky factor of the prior covariance.
        scales: Noise standard deviations.
        inverse: Reciprocal noise standard deviations.
        outer_rule: Outer rule.
        inner_rule: Inner rule.
        inner: Inner points per outer point.
        linear: Linearized experiment, or ``None``.
        control: Control kind.

    References:
        [EQ-MEAS-DES-094]. No mathematical equation is evaluated.

    """

    model: NonlinearExperimentModel
    points: Vector
    factor: Matrix
    scales: Vector
    inverse: Vector
    outer_rule: str
    inner_rule: str
    inner: int
    linear: LinearizedExperiment | None
    control: str


@_equation("EQ-DES-NOED-001")
@_equation("EQ-MEAS-DES-094")
def _theta(setup: _Setup, z: Sequence[float]) -> Vector:
    """Map standard normal coordinates to a prior draw.

    Args:
        setup: Shared quantities.
        z: Standard normal coordinates of length ``p``.

    Returns:
        ``mean + L z``, evaluated exactly as
        :meth:`~uncertis.measurement.design.NonlinearExperimentModel` draws it.

    References:
        [EQ-DES-NOED-001], [EQ-MEAS-DES-094].

    """
    mean = setup.model.prior_mean
    factor = setup.factor
    return tuple(
        mean[i] + sum(factor[i][j] * z[j] for j in range(i + 1))
        for i in range(len(factor))
    )


@_equation("EQ-DES-NOED-001")
def _nested_term(
    contrast: Sequence[float], y: Vector, center: Vector, setup: _Setup
) -> float:
    """Return one outer term ``ln p(y | theta) - ln mean_m p(y | theta_m)``.

    Args:
        contrast: ``ln p(y | theta_m)`` of the inner draws.
        y: Outer reading.
        center: Prediction at the outer parameter.
        setup: Shared quantities.

    Returns:
        The outer term of the nested estimator.

    References:
        [EQ-DES-NOED-001].

    """
    return _log_kernel(y, center, setup.inverse) - _log_mean_exp(contrast)


@_equation("EQ-DES-NOED-001")
@_equation("EQ-MEAS-DES-093")
@_equation("EQ-MEAS-DES-095")
def _terms(
    setup: _Setup,
    outer_draws: Sequence[tuple[Sequence[float], Sequence[float]]],
    inner_draws: Sequence[Sequence[Sequence[float]]],
) -> list[tuple[float, float]]:
    """Return the outer terms and control values of one replicate.

    Args:
        setup: Shared quantities.
        outer_draws: ``(z_theta, z_e)`` per outer point.
        inner_draws: ``z_theta`` of the ``M`` inner points per outer point.

    Returns:
        ``(T, c)`` per outer point, with ``T`` the nested term and ``c`` the
        centered control value (``0`` without a control).

    References:
        [EQ-DES-NOED-001], [EQ-MEAS-DES-093], [EQ-MEAS-DES-095].

    """
    out: list[tuple[float, float]] = []
    model, points, scales, inverse = (
        setup.model,
        setup.points,
        setup.scales,
        setup.inverse,
    )
    linear = setup.linear
    for (z_theta, z_noise), inner_z in zip(outer_draws, inner_draws, strict=True):
        theta = _theta(setup, z_theta)
        inner_thetas = [_theta(setup, z) for z in inner_z]
        center = model._predict(theta, points)
        y = tuple(c + s * z for c, s, z in zip(center, scales, z_noise, strict=True))
        contrast = [
            _log_kernel(y, model._predict(t, points), inverse) for t in inner_thetas
        ]
        term = _nested_term(contrast, y, center, setup)
        control = 0.0
        if linear is not None and setup.control == "outer":
            control = linear.log_density_ratio(theta, z_noise) - linear.gain
        elif linear is not None and setup.control == "matched":
            c_lin = linear.predict(theta)
            y_lin = tuple(
                c + s * z for c, s, z in zip(c_lin, scales, z_noise, strict=True)
            )
            contrast_lin = [
                _log_kernel(y_lin, linear.predict(t), inverse) for t in inner_thetas
            ]
            control = _nested_term(contrast_lin, y_lin, c_lin, setup) - linear.gain
        out.append((term, control))
    return out


@_equation("EQ-MEAS-DES-094")
def _draws(
    setup: _Setup, n: int, stream: RandomStream
) -> tuple[list[tuple[Sequence[float], Sequence[float]]], list[list[Sequence[float]]]]:
    """Return the outer and inner standard normal draws of one replicate.

    Args:
        setup: Shared quantities.
        n: Outer points.
        stream: Stream of the replicate.

    Returns:
        The ``(z_theta, z_e)`` pairs and the inner ``z_theta`` lists. The
        plain rule uses the child streams ``"theta"``, ``"noise"`` and
        ``("inner", k)`` exactly as
        :func:`~uncertis.measurement.design.nested_monte_carlo_eig` does.

    References:
        [EQ-MEAS-DES-094].

    """
    p = setup.model.dimension
    m = len(setup.points)
    outer: list[tuple[Sequence[float], Sequence[float]]]
    if setup.outer_rule == "mc":
        theta_rng = stream.child("theta").generator()
        noise_rng = stream.child("noise").generator()
        # The library draws the parameter first and the noise second at every
        # outer point, from two separate streams, so the order here is free.
        z_theta = [_plain_normals(theta_rng, p) for _ in range(n)]
        z_noise = [_plain_normals(noise_rng, m) for _ in range(n)]
        outer = list(zip(z_theta, z_noise, strict=True))
    else:
        cube = _normal_points(setup.outer_rule, n, p + m, stream.child("outer"))
        outer = [(z[:p], z[p:]) for z in cube]
    inner: list[list[Sequence[float]]] = []
    for k in range(n):
        if setup.inner_rule == "mc":
            rng = stream.child("inner", k).generator()
            inner.append([_plain_normals(rng, p) for _ in range(setup.inner)])
        else:
            cube_k: list[Sequence[float]] = list(
                _normal_points(
                    setup.inner_rule,
                    setup.inner,
                    p,
                    stream.child("inner", k, "points"),
                )
            )
            inner.append(cube_k)
    return outer, inner


@_equation("EQ-MEAS-DES-095")
def _pilot_coefficient(setup: _Setup, pilot: int, stream: RandomStream) -> float:
    """Estimate the control coefficient on an independent plain sample.

    Args:
        setup: Shared quantities.
        pilot: Number of pilot outer points.
        stream: Stream of the pilot sample.

    Returns:
        ``cov(T, c) / var(c)``, or ``0`` when the control is constant.

    References:
        [EQ-MEAS-DES-095]. The coefficient minimizing the variance of
        ``T - b c`` is ``cov(T, c) / var(c)``.

    """
    plain = _Setup(
        setup.model,
        setup.points,
        setup.factor,
        setup.scales,
        setup.inverse,
        "mc",
        setup.inner_rule,
        setup.inner,
        setup.linear,
        setup.control,
    )
    outer, inner = _draws(plain, pilot, stream)
    pairs = _terms(plain, outer, inner)
    t_values = [a for a, _ in pairs]
    c_values = [c for _, c in pairs]
    var_c = statistics.variance(c_values)
    if var_c <= 0.0:
        return 0.0
    mean_t = math.fsum(t_values) / pilot
    mean_c = math.fsum(c_values) / pilot
    cov = math.fsum(
        (a - mean_t) * (c - mean_c) for a, c in zip(t_values, c_values, strict=True)
    ) / (pilot - 1)
    return cov / var_c


@_equation("EQ-DES-NOED-001")
@_equation("EQ-MEAS-DES-094")
@_equation("EQ-MEAS-DES-095")
@_scientific_method(
    "uncertis.nested_eig_with_control", operation="measurement.design.information_gain"
)
def nested_eig_with_control(
    model: NonlinearExperimentModel,
    design: Sequence[float],
    *,
    outer: int = 64,
    inner: int = 16,
    replicates: int = 1,
    outer_rule: str = "mc",
    inner_rule: str = "mc",
    control: str = "none",
    coefficient: float | str = 0.0,
    pilot: int = 64,
    linearization: LinearizedExperiment | None = None,
    seed: int | RandomStream | None = None,
) -> ReducedEigEstimate:
    """Estimate the expected information gain by a reduced nested estimator.

    Each of ``R`` replicates has ``n`` outer points with ``M`` inner points
    each, and the estimate is the mean of the replicate means of
    ``T - b c``, with ``T`` the nested term of
    :func:`~uncertis.measurement.design.nested_monte_carlo_eig` and ``c`` the centered
    control. With ``outer_rule = inner_rule = "mc"``, ``R = 1`` and
    ``b = 0`` the stream use is that of
    :func:`~uncertis.measurement.design.nested_monte_carlo_eig` and the value is equal
    to its value for the same seed. For ``R > 1`` replicate ``r`` uses the
    child stream ``("replicate", r)``. The cost is ``R n (1 + M)`` forward
    evaluations plus those of the pilot and the linearization.

    Args:
        model: Experiment model.
        design: Design points.
        outer: Outer points ``n`` per replicate (at least 2); a prime for the
            lattice rule.
        inner: Inner points ``M`` per outer point (at least 1); a prime for
            the lattice rule.
        replicates: Number of replicates ``R``; a randomized rule needs at
            least 2.
        outer_rule: ``"mc"``, ``"lattice"`` or ``"halton"``.
        inner_rule: ``"mc"``, ``"lattice"`` or ``"halton"``.
        control: ``"none"``, ``"outer"`` (the unbiased linearized control) or
            ``"matched"`` (the bias-cancelling nested statistic of the
            linearized model).
        coefficient: Fixed coefficient ``b``, or ``"pilot"`` to estimate it
            on ``pilot`` independent plain outer points.
        pilot: Pilot sample size for ``"pilot"`` (at least 3).
        linearization: A precomputed :class:`LinearizedExperiment`; computed
            at the prior mean when omitted and a control is requested.
        seed: Integer seed or stream.

    Returns:
        The :class:`ReducedEigEstimate`.

    Raises:
        TypeError: If ``model`` has the wrong type.
        ValueError: For an unknown rule or control, invalid sizes, a
            randomized rule with one replicate, or a non-finite prediction.

    References:
        [EQ-MEAS-DES-094], [EQ-MEAS-DES-095], [EQ-DES-NOED-001].

    """
    integer_at_least(pilot, "pilot", 0)
    points = _check_design(model, design)
    n_outer = _positive_int(outer, "outer", minimum=2)
    n_inner = _positive_int(inner, "inner", minimum=1)
    n_rep = _positive_int(replicates, "replicates", minimum=1)
    if outer_rule not in _RULES or inner_rule not in _RULES:
        raise ValueError(f"rules must be among {_RULES}")
    if control not in _CONTROLS:
        raise ValueError(f"control must be among {_CONTROLS}")
    if n_rep == 1 and outer_rule != "mc":
        raise ValueError("a randomized outer rule needs at least 2 replicates")
    if isinstance(coefficient, str):
        if coefficient != "pilot":
            raise ValueError("coefficient must be a number or 'pilot'")
    elif not math.isfinite(coefficient):
        raise ValueError("coefficient must be finite")
    stream = resolve_stream(seed)
    evaluations = 0
    linear: LinearizedExperiment | None = None
    if control != "none":
        linear = linearization or linearize_experiment(model, design)
        evaluations += linear.model_evaluations if linearization is None else 0
    setup = _Setup(
        model,
        points,
        model._factor(),
        model._scales(points),
        tuple(1.0 / s for s in model._scales(points)),
        outer_rule,
        inner_rule,
        n_inner,
        linear,
        control,
    )
    if coefficient == "pilot":
        if control == "none":
            raise ValueError("a pilot coefficient needs a control")
        count = _positive_int(pilot, "pilot", minimum=3)
        b = _pilot_coefficient(setup, count, stream.child("pilot"))
        evaluations += count * (1 + n_inner) * len(points)
    else:
        assert not isinstance(coefficient, str)
        b = float(coefficient)
    replicate_values: list[float] = []
    adjusted_terms: list[float] = []
    for r in range(n_rep):
        child = stream if n_rep == 1 else stream.child("replicate", r)
        outer_draws, inner_draws = _draws(setup, n_outer, child)
        adjusted = [t - b * c for t, c in _terms(setup, outer_draws, inner_draws)]
        replicate_values.append(math.fsum(adjusted) / n_outer)
        adjusted_terms = adjusted
        evaluations += n_outer * (1 + n_inner) * len(points)
    value = math.fsum(replicate_values) / n_rep
    if n_rep >= 2:
        error = statistics.stdev(replicate_values) / math.sqrt(n_rep)
    else:
        error = statistics.stdev(adjusted_terms) / math.sqrt(n_outer)
    return ReducedEigEstimate(
        value=value,
        standard_error=error,
        replicate_values=tuple(replicate_values),
        outer_rule=outer_rule,
        inner_rule=inner_rule,
        control=control,
        coefficient=b,
        linear_gain=None if linear is None else linear.gain,
        outer_samples=n_outer,
        replicates=n_rep,
        inner_samples=n_inner,
        model_evaluations=evaluations,
        bias="upward",
    )


@dataclass(frozen=True, slots=True)
class VarianceReductionRow:
    """Measured behavior of one configuration over seeded repetitions.

    Attributes:
        name: Configuration label.
        repetitions: Number of independent repetitions.
        mean: Mean of the estimates.
        mean_mcse: Standard error of that mean.
        variance: Sample variance of the estimates.
        log_variance_se: Standard error of ``ln variance`` from the fourth
            central moment, ``sqrt((kurtosis - 1) / repetitions)``.
        variance_ratio: ``variance`` over the baseline's, ``1`` for the
            baseline.
        log_ratio_se: Standard error of ``ln variance_ratio``, the root of
            the two squared standard errors (independent streams).
        bias: ``mean - exact``, or ``None`` when no exact value was given.
        mse: Mean squared error about the exact value, or ``None``.
        model_evaluations: Forward-model calls of one repetition.

    References:
        [EQ-MEAS-DES-096].

    """

    name: str
    repetitions: int
    mean: float
    mean_mcse: float
    variance: float
    log_variance_se: float
    variance_ratio: float
    log_ratio_se: float
    bias: float | None
    mse: float | None
    model_evaluations: int


@dataclass(frozen=True, slots=True)
class VarianceReductionStudy:
    """Rows of a variance-reduction study.

    Attributes:
        rows: One row per configuration, in the order given.
        baseline: Label of the baseline row.
        exact: The exact gain used for the bias, or ``None``.

    References:
        [EQ-MEAS-DES-096].

    """

    rows: tuple[VarianceReductionRow, ...]
    baseline: str
    exact: float | None

    @_equation("EQ-MEAS-DES-096")
    def row(self, name: str) -> VarianceReductionRow:
        """Return the row of one configuration.

        Args:
            name: Configuration label.

        Returns:
            The row.

        Raises:
            KeyError: If no configuration has that label.

        References:
            [EQ-MEAS-DES-096]. No mathematical equation is evaluated.

        """
        for row in self.rows:
            if row.name == name:
                return row
        raise KeyError(name)


@_equation("EQ-MEAS-DES-096")
def _log_variance_se(values: Sequence[float]) -> float:
    """Return the standard error of the log of a sample variance.

    Args:
        values: Independent estimates, at least four.

    Returns:
        ``sqrt((m4 / m2^2 - 1) / R)`` with ``m2``, ``m4`` the second and
        fourth central sample moments (delta method on
        ``Var(s^2) ~ (mu4 - sigma^4) / R``).

    References:
        [EQ-MEAS-DES-096]. Derived here.

    """
    count = len(values)
    mean = math.fsum(values) / count
    m2 = math.fsum((v - mean) ** 2 for v in values) / count
    m4 = math.fsum((v - mean) ** 4 for v in values) / count
    return math.sqrt(max(m4 / (m2 * m2) - 1.0, 0.0) / count)


@_equation("EQ-MEAS-DES-096")
@_scientific_method(
    "uncertis.variance_reduction_study",
    operation="measurement.design.estimator_variance_study",
)
def variance_reduction_study(
    model: NonlinearExperimentModel,
    design: Sequence[float],
    configurations: Mapping[str, Mapping[str, Any]],
    *,
    baseline: str,
    repetitions: int = 30,
    exact: float | None = None,
    seed: int | RandomStream | None = 0,
) -> VarianceReductionStudy:
    """Measure the variance of reduced nested estimators over seeded runs.

    Every configuration (keyword arguments of
    :func:`nested_eig_with_control`) is run ``repetitions`` times on the
    stream ``seed / "configuration" / name / "repetition" / r``, independent
    across configurations and repetitions. The row holds the mean, the
    variance, the variance ratio to the baseline and the standard errors of
    the logarithms of the variance and of the ratio. The numbers are
    measurements at the stated model, budget and seed, not rates.

    Args:
        model: Experiment model.
        design: Design points.
        configurations: Label mapped to the keyword arguments of
            :func:`nested_eig_with_control` (without ``seed``).
        baseline: Label of the configuration the ratios are taken against.
        repetitions: Repetitions per configuration (at least 4).
        exact: Exact gain for the bias and the mean squared error.
        seed: Integer seed or stream.

    Returns:
        The :class:`VarianceReductionStudy`.

    Raises:
        ValueError: If there is no configuration, the baseline is missing or
            the repetitions are too few.

    References:
        [EQ-MEAS-DES-096].

    """
    if not configurations or baseline not in configurations:
        raise ValueError("configurations must contain the baseline")
    reps = _positive_int(repetitions, "repetitions", minimum=4)
    root = resolve_stream(seed)
    measured: dict[str, tuple[list[float], int]] = {}
    for name, options in configurations.items():
        values: list[float] = []
        evaluations = 0
        for r in range(reps):
            estimate = nested_eig_with_control(
                model,
                design,
                seed=root.child("configuration", name, "repetition", r),
                **options,
            )
            values.append(estimate.value)
            evaluations = estimate.model_evaluations
        measured[name] = (values, evaluations)
    base_values = measured[baseline][0]
    base_variance = statistics.variance(base_values)
    base_se = _log_variance_se(base_values)
    rows: list[VarianceReductionRow] = []
    for name, (values, evaluations) in measured.items():
        variance = statistics.variance(values)
        se = _log_variance_se(values)
        mean = math.fsum(values) / reps
        rows.append(
            VarianceReductionRow(
                name=name,
                repetitions=reps,
                mean=mean,
                mean_mcse=math.sqrt(variance / reps),
                variance=variance,
                log_variance_se=se,
                variance_ratio=variance / base_variance,
                log_ratio_se=0.0 if name == baseline else math.hypot(se, base_se),
                bias=None if exact is None else mean - exact,
                mse=None
                if exact is None
                else math.fsum((v - exact) ** 2 for v in values) / reps,
                model_evaluations=evaluations,
            )
        )
    return VarianceReductionStudy(tuple(rows), baseline, exact)
