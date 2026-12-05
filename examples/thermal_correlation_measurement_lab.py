"""Thermal model correlation with thermocouple physics: a measurement laboratory.

A synthetic two-node thermal network (an electronics box and a panel that
radiates to a cold sink held at a known temperature) is heated by a power
step. Two thermocouples read the nodes. The laboratory asks one question the
bare correlation of a thermal model skips: what do the *readings* say about
the conductances once the thermocouple is part of the model?

The thermocouples have a first-order lag (time constant ``tau_s``), an
offset per channel and per session, a cold-junction (reference) error shared
by every channel of a session, white noise, and an irregular acquisition
schedule. The heater power has a relative error shared by every reading of a
run. These are declared once in a source graph, so the covariance of the data
keeps the shared terms as single sources instead of averaging them away.

The laboratory has eight steps.

1. Baselines. The single node of fixture FX-16-LAB25-BASELINES (heated by
   50 W, ``G = 5 W/K``, ``C = 500 J/K``, sensor ``tau_s = 10 s``) against its
   closed form and a fixed-step Runge-Kutta solver at three step sizes; the
   zero-order-hold sensor of FX-10-ZOH-FIRST-ORDER against the continuous
   response.
2. The two-node closed form against the library backward Euler transient at
   three step sizes (numerical error, kept apart from every statistical
   error) and against the energy balance.
3. Steady-state confounding: the conductances in series cannot be separated
   from steady box readings alone; transient readings of both nodes, or an
   independent calibration of the panel link, restore estimability.
4. Correlation of the box-to-panel conductance ``G_bp`` and the
   panel-to-sink conductance ``G_ps`` by generalized least squares with the
   source-graph covariance, with and without the sensor model.
5. Negative cases: a model that ignores the sensor lag biases the
   conductances; a covariance that treats the shared reference as
   independent claims the wrong uncertainty.
6. A held-out transient (a different power pulse and schedule) and the
   coverage of its predictive bands across seeds.
7. Propagation to the maximum flight temperature, the numerical error of the
   integrator kept separate, and a conformity probability against a
   synthetic limit.
8. Design: Fisher and goal-oriented criteria of three sensor plans on the
   flight temperature.

Definitions:
    rise: node temperature above the sink, ``x = T - T_sink`` (K).
    network: ``C x' = -K x + (Q, 0)`` with ``K = [[g, -g], [-g, g + s]]``,
        ``g = G_bp``, ``s = G_ps``, ``C = diag(150, 300) J/K``.
    reading: ``y = T_sink + z(t) + b + r + e`` where ``z`` is the first-order
        lagged rise of the node, ``b`` the channel offset, ``r`` the
        reference error of the session and ``e`` white noise; the heater
        error scales the whole rise by ``1 + epsilon``.
    source graph: the covariance ``A Sigma_s A^T`` of those latent errors,
        with one latent instance per channel and session (``b``), per
        session (``r``), per run (``epsilon``) and per reading (``e``).
    pseudo-true value: the parameter a misspecified model converges to, here
        the conductances that best match lagged data with an unlagged model.

Assumptions:
    - Every case is synthetic. No claim is made about real flight hardware or
      about a real thermocouple type.
    - The network is linear (conduction only); the heat capacities, the sink
      temperature, the sensor time constant and the standard uncertainties of
      the sources are known to the analyst.
    - The offsets and the reference error are redrawn for each session (a
      zero-reading check precedes every session); the heater error is shared
      by every reading of one run.
    - The covariance is built at a nominal (pilot) parameter and held fixed;
      the heater sensitivity is the pilot rise per unit power error.
    - No model-form discrepancy is fitted, and no prior sensitivity study is
      made (see ``examples/discrepancy_calibration_lab.py`` and
      ``examples/bayesian_calibration_lab.py``).

Equations:
    EQ-MEAS-LAB-101: closed-form two-node step response read by a first-order
        sensor.
    EQ-MEAS-LAB-102: first-order bias of a conductance fit that omits the
        sensor lag.
    EQ-MEAS-LAB-003: single-node heater step, sensor lag and energy balance.
    EQ-MEAS-SIG-004: exact zero-order-hold first-order sensor.
    EQ-MEAS-SRC-001: covariance of a source graph with shared sources.
    EQ-MEAS-FUS-007: generalized least squares and the covariance claimed
        when the correlation is ignored.
    EQ-INV-THERM-003: backward Euler transient of the network.
    EQ-INV-THERM-004: energy conservation of the transient.

Diagnostics:
    - the closed form agrees with the baselines of FX-16-LAB25-BASELINES, and
      the Runge-Kutta error falls with the step size;
    - the backward Euler error falls linearly with the step; the energy
      balance of the closed form closes to rounding;
    - the eigenvalue ratio of the information matrix, per plan, and the
      correlation of the two estimates;
    - the chi-square statistic and the Birge ratio of each fit;
    - bias in standard errors, claimed against observed spread, and the
      coverage of 95 % intervals across seeds, each with its Monte Carlo
      standard error;
    - the Mahalanobis statistic of the held-out readings against its
      chi-square quantile.

Cost and error:
    One closed-form evaluation of a reading costs a handful of exponentials;
    a Gauss-Newton fit costs about ten evaluations of the readings and a
    ``32 x 32`` whitening per iteration. The Monte Carlo studies use 150
    replicated sessions; coverage and bias carry the standard error of that
    sample, ``sqrt(p (1 - p) / 150) = 0.018`` at ``p = 0.95``. The finite
    difference Jacobian is accurate to about 1e-9 relative. The whole
    laboratory runs in well under a minute.

References:
    [REF-JCGM-100-2008], [REF-BERGMAN-2011], [REF-BECK-BLACKWELL-STCLAIR-1985],
    [REF-BAR-SHALOM-LI-KIRUBARAJAN-2001], [REF-MITTAZ-2019], [REF-MATPLOTLIB].

"""

from __future__ import annotations

import math
import random
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist
from typing import Any

from uncertis.core import RandomStream
from uncertis.inverse.identification.thermal_network import (
    ThermalLink,
    ThermalNetwork,
    TransientTest,
    simulate_transient,
    step_power,
)
from uncertis.measurement import (
    FirstOrderSensor,
    chi_square_quantile,
    gls_fusion,
    heater_step_response,
    lag_peak,
    node_energy_balance,
    zoh_first_order,
)
from uncertis.numerics import integrate_fixed_step
from uncertis.numerics.linalg import (
    Matrix,
    Vector,
    cholesky,
    inverse_spd,
    matvec,
    solve_lower,
    symmetric_eigen,
    transpose,
)
from uncertis.uq import (
    EvaluationType,
    MeasurementSource,
    SourceGraph,
    SourceObservation,
    SourceScope,
)
from uncertis.visualization import save_figure, theme

# Seed of every random stream in the laboratory.
SEED = 2058

C_BOX = 150.0  # J/K
C_PANEL = 300.0  # J/K
G_BP_TRUE = 2.0  # W/K, box to panel
G_PS_TRUE = 1.0  # W/K, panel to sink
THETA_TRUE: tuple[float, float] = (G_BP_TRUE, G_PS_TRUE)
THETA_PILOT: tuple[float, float] = (1.8, 1.25)  # the analyst's starting values
T_SINK = 250.0  # K, chamber sink
TAU_SENSOR = 20.0  # s, thermocouple time constant

U_NOISE = 0.05  # K, white reading noise
U_OFFSET = 0.10  # K, offset per channel and session
U_REFERENCE = 0.30  # K, cold-junction error per session
U_HEATER = 0.015  # relative error of the heater power per run

TRAIN_POWER: tuple[tuple[float, float], ...] = ((0.0, 20.0),)  # (start s, +W)
HOLDOUT_POWER: tuple[tuple[float, float], ...] = ((0.0, 30.0), (500.0, -30.0))
TRAIN_END = 1500.0  # s
HOLDOUT_END = 1200.0  # s
READINGS_TRAIN = 16  # per sensor
READINGS_HOLDOUT = 12  # per sensor

FLIGHT_POWER = 35.0  # W
FLIGHT_SINK = 200.0  # K
FLIGHT_END = 1500.0  # s
FLIGHT_LIMIT = 250.8  # K, synthetic upper limit of the box
CONFORMITY_LEVEL = 0.95

REPLICATES = 150
LEVEL = 0.95
STEP_SIZES = (4.0, 2.0, 1.0)  # s, backward Euler


# ------------------------------------------------------------------ model


@dataclass(frozen=True)
class Modal:
    """Modal form of the unit-power step response of the two-node network.

    Attributes:
        steady: Steady rise of the box and the panel per watt (K/W).
        rates: The two decay rates ``lambda_k`` (1/s, negative).
        weights: ``weights[k][n]`` is the coefficient of ``exp(lambda_k t)`` in
            the rise of node ``n`` (K/W).

    References:
        [EQ-MEAS-LAB-101].

    """

    steady: tuple[float, float]
    rates: tuple[float, float]
    weights: tuple[tuple[float, float], tuple[float, float]]


def modal_response(g: float, s: float) -> Modal:
    """Return the modal step response of the network from rest.

    With ``A = C^-1 (-K)`` the rise obeys ``x' = A x + C^-1 (1, 0)`` for a
    unit power; ``A`` is similar to a symmetric matrix, so its eigenvalues are
    real and negative. The steady rise is ``(1/g + 1/s, 1/s)`` and the
    coefficients solve ``V c = -x_ss`` for the eigenvector matrix ``V``.

    Args:
        g: Box-to-panel conductance (W/K), positive.
        s: Panel-to-sink conductance (W/K), positive.

    Returns:
        The modal form.

    Raises:
        ValueError: If a conductance is not positive.

    References:
        [EQ-MEAS-LAB-101].

    """
    if not (g > 0.0 and s > 0.0):
        raise ValueError("conductances must be positive")
    a11, a12 = -g / C_BOX, g / C_BOX
    a21, a22 = g / C_PANEL, -(g + s) / C_PANEL
    half_trace = 0.5 * (a11 + a22)
    root = math.sqrt(half_trace**2 - (a11 * a22 - a12 * a21))
    rates = (half_trace + root, half_trace - root)
    steady = (1.0 / g + 1.0 / s, 1.0 / s)
    vectors = [(a12, lam - a11) for lam in rates]
    det = vectors[0][0] * vectors[1][1] - vectors[1][0] * vectors[0][1]
    c0 = (-steady[0] * vectors[1][1] + steady[1] * vectors[1][0]) / det
    c1 = (-vectors[0][0] * steady[1] + vectors[0][1] * steady[0]) / det
    weights = (
        (c0 * vectors[0][0], c0 * vectors[0][1]),
        (c1 * vectors[1][0], c1 * vectors[1][1]),
    )
    return Modal(steady, rates, weights)


def unit_response(modal: Modal, node: int, t: float, tau: float) -> float:
    """Return the sensor rise of one node per watt at time ``t``.

    A node rise ``a + sum_k w_k e^(lambda_k t)`` read by ``tau z' + z = x``
    from rest gives ``a (1 - e^(-t/tau)) + sum_k w_k (e^(lambda_k t) -
    e^(-t/tau)) / (1 + lambda_k tau)``; ``tau = 0`` returns the node rise
    itself (an instantaneous sensor).

    Args:
        modal: Modal form of the network.
        node: ``0`` for the box, ``1`` for the panel.
        t: Time since the power step (s); zero before the step.
        tau: Sensor time constant (s), non-negative.

    Returns:
        The rise per watt (K/W).

    References:
        [EQ-MEAS-LAB-101], [EQ-MEAS-SIG-004].

    """
    if t <= 0.0:
        return 0.0
    if tau == 0.0:
        return modal.steady[node] + math.fsum(
            modal.weights[k][node] * math.exp(modal.rates[k] * t) for k in (0, 1)
        )
    lag = math.exp(-t / tau)
    total = modal.steady[node] * (1.0 - lag)
    for k in (0, 1):
        denominator = 1.0 + modal.rates[k] * tau
        if abs(denominator) < 1e-9:
            term = t / tau * lag
        else:
            term = (math.exp(modal.rates[k] * t) - lag) / denominator
        total += modal.weights[k][node] * term
    return total


@dataclass(frozen=True)
class Plan:
    """A test: which node each reading comes from, when, and the heater power.

    Attributes:
        nodes: Node index (0 box, 1 panel) of each reading.
        times: Acquisition time of each reading (s), irregular.
        power: Heater power steps ``(start time, power change)``.

    References:
        [EQ-MEAS-LAB-101].

    """

    nodes: tuple[int, ...]
    times: tuple[float, ...]
    power: tuple[tuple[float, float], ...]


def predict(theta: Sequence[float], plan: Plan, tau: float) -> Vector:
    """Return the modelled rise of every reading of a plan.

    Args:
        theta: ``(G_bp, G_ps)`` in W/K.
        plan: The test.
        tau: Sensor time constant of the model (s); ``0`` omits the sensor.

    Returns:
        The rises (K), by superposition of the unit step responses.

    References:
        [EQ-MEAS-LAB-101].

    """
    modal = modal_response(theta[0], theta[1])
    return tuple(
        math.fsum(dq * unit_response(modal, node, t - t0, tau) for t0, dq in plan.power)
        for node, t in zip(plan.nodes, plan.times, strict=True)
    )


def irregular_times(
    rng: random.Random, count: int, start: float, end: float
) -> tuple[float, ...]:
    """Return sorted irregular acquisition times, denser early.

    Args:
        rng: Seeded generator.
        count: Number of readings.
        start: First possible time (s).
        end: Last possible time (s).

    Returns:
        Times ``start + (end - start) u^1.5`` with ``u`` jittered inside each
        of ``count`` equal slots.

    References:
        [EQ-MEAS-LAB-101]. No mathematical equation is evaluated.

    """
    slots = [(k + rng.uniform(0.1, 0.9)) / count for k in range(count)]
    return tuple(start + (end - start) * u**1.5 for u in slots)


def make_plan(
    rng: random.Random,
    power: tuple[tuple[float, float], ...],
    count: int,
    end: float,
    nodes: Sequence[int] = (0, 1),
) -> Plan:
    """Return a plan with an irregular schedule for each sensor.

    Args:
        rng: Seeded generator.
        power: Heater power steps.
        count: Readings per sensor.
        end: Last time (s).
        nodes: Nodes that carry a thermocouple.

    Returns:
        The plan; readings are ordered by sensor, then by time.

    References:
        [EQ-MEAS-LAB-101]. No mathematical equation is evaluated.

    """
    ordered_nodes: list[int] = []
    ordered_times: list[float] = []
    for node in nodes:
        times = irregular_times(rng, count, 5.0, end)
        ordered_nodes.extend([node] * len(times))
        ordered_times.extend(times)
    return Plan(tuple(ordered_nodes), tuple(ordered_times), power)


# ---------------------------------------------------------------- sources


def build_graph(
    plan: Plan,
    session: str,
    theta: Sequence[float],
    tau: float,
    *,
    heater: float = U_HEATER,
) -> SourceGraph:
    """Return the source graph of the readings of one session.

    Every reading carries white noise (one latent error per reading), the
    offset of its channel, the cold-junction error of the session (one latent
    error shared by all readings), and the heater power error of the run
    (shared, with the sensitivity ``rise``).

    Args:
        plan: The test.
        session: Session name; it keys the shared sources.
        theta: Parameters at which the heater sensitivity is evaluated.
        tau: Sensor time constant (s) used for the sensitivity.
        heater: Relative standard uncertainty of the heater power.

    Returns:
        The source graph.

    References:
        [EQ-MEAS-SRC-001], [REF-JCGM-100-2008].

    """
    sources = (
        MeasurementSource(
            "noise", U_NOISE, EvaluationType.TYPE_A, SourceScope.OBSERVATION, unit="K"
        ),
        MeasurementSource(
            "offset", U_OFFSET, EvaluationType.TYPE_B, SourceScope.CHANNEL, unit="K"
        ),
        MeasurementSource(
            "reference",
            U_REFERENCE,
            EvaluationType.TYPE_B,
            SourceScope.REFERENCE,
            unit="K",
        ),
        MeasurementSource(
            "heater", heater, EvaluationType.TYPE_B, SourceScope.RUN, unit="1"
        ),
    )
    rises = predict(theta, plan, tau)
    observations = tuple(
        SourceObservation(
            f"{session}:{node}:{index}",
            {"noise": 1.0, "offset": 1.0, "reference": 1.0, "heater": rises[index]},
            {
                "channel": f"{session}-{node}",
                "reference": session,
                "run": session,
            },
        )
        for index, node in enumerate(plan.nodes)
    )
    return SourceGraph(sources, observations)


def independent_covariance(covariance: Matrix) -> Matrix:
    """Return the covariance that keeps only the variances.

    Treating the shared reference, offsets and heater error as independent
    errors of each reading is this matrix.

    Args:
        covariance: A full covariance.

    Returns:
        The diagonal matrix of its variances.

    References:
        [EQ-MEAS-FUS-007].

    """
    size = len(covariance)
    return tuple(
        tuple(covariance[i][i] if i == j else 0.0 for j in range(size))
        for i in range(size)
    )


# ------------------------------------------------------------- estimation


def covariance_at(
    base: Matrix, plan: Plan, theta: Sequence[float], tau: float
) -> Matrix:
    """Return the covariance of the readings with the heater error at ``theta``.

    The heater error scales the whole rise by ``1 + epsilon``; its latent
    column is the rise itself, so the covariance is the graph covariance
    without the heater plus ``u_h^2 z z^T`` (the same matrix the source graph
    gives when it is built at ``theta``).

    Args:
        base: Covariance of the other sources.
        plan: The test.
        theta: Parameters at which the rise ``z`` is evaluated.
        tau: Sensor time constant of the model (s).

    Returns:
        The covariance.

    References:
        [EQ-MEAS-SRC-001].

    """
    rise = predict(theta, plan, tau)
    size = len(base)
    return tuple(
        tuple(base[i][j] + U_HEATER**2 * rise[i] * rise[j] for j in range(size))
        for i in range(size)
    )


@dataclass(frozen=True)
class Whitener:
    """Multiplication by ``L^-1`` for ``Sigma = L L^T``.

    Attributes:
        inverse_factor: The matrix ``L^-1``.

    References:
        [EQ-MEAS-FUS-007].

    """

    inverse_factor: Matrix

    def apply(self, vector: Sequence[float]) -> Vector:
        """Return ``L^-1 v``.

        Args:
            vector: A vector of the covariance dimension.

        Returns:
            The whitened vector.

        References:
            [EQ-MEAS-FUS-007].

        """
        return matvec(self.inverse_factor, tuple(vector))


def make_whitener(covariance: Matrix) -> Whitener:
    """Return the whitening of a covariance by its Cholesky factor.

    Args:
        covariance: Symmetric positive-definite covariance.

    Returns:
        The whitener.

    References:
        [EQ-MEAS-FUS-007].

    """
    lower = cholesky(covariance)
    size = len(covariance)
    columns = [
        solve_lower(lower, tuple(1.0 if i == j else 0.0 for i in range(size)))
        for j in range(size)
    ]
    return Whitener(transpose(tuple(columns)))


@dataclass(frozen=True)
class Fit:
    """A generalized least squares fit of the conductances.

    Attributes:
        theta: ``(G_bp, G_ps)`` (W/K).
        covariance: ``(J^T S^-1 J)^-1``, the covariance the model claims.
        chi_square: Sum of squared whitened residuals.
        degrees_of_freedom: Readings minus parameters.
        iterations: Gauss-Newton iterations.
        converged: Whether the relative step fell below ``1e-9``.

    References:
        [EQ-MEAS-FUS-007].

    """

    theta: tuple[float, float]
    covariance: Matrix
    chi_square: float
    degrees_of_freedom: int
    iterations: int
    converged: bool

    @property
    def sd(self) -> tuple[float, float]:
        """Return the claimed standard deviations.

        References:
            [EQ-MEAS-FUS-007].

        """
        return (math.sqrt(self.covariance[0][0]), math.sqrt(self.covariance[1][1]))

    @property
    def birge(self) -> float:
        """Return ``sqrt(chi^2 / dof)``.

        References:
            [EQ-MEAS-FUS-007].

        """
        return math.sqrt(self.chi_square / self.degrees_of_freedom)


def jacobian(theta: Sequence[float], plan: Plan, tau: float) -> list[Vector]:
    """Return the columns of the Jacobian of the readings by central differences.

    Args:
        theta: Parameters.
        plan: The test.
        tau: Sensor time constant of the model (s).

    Returns:
        One column per parameter.

    References:
        [EQ-MEAS-LAB-101].

    """
    columns = []
    for j in range(len(theta)):
        h = 1e-6 * theta[j]
        up = list(theta)
        down = list(theta)
        up[j] += h
        down[j] -= h
        fu = predict(up, plan, tau)
        fd = predict(down, plan, tau)
        columns.append(tuple((a - b) / (2.0 * h) for a, b in zip(fu, fd, strict=True)))
    return columns


def fit_conductances(
    readings: Sequence[float],
    plan: Plan,
    whitener: Whitener,
    tau: float,
    start: Sequence[float] = THETA_PILOT,
    *,
    prior: tuple[float, float, float] | None = None,
) -> Fit:
    """Fit ``(G_bp, G_ps)`` by Gauss-Newton on the whitened residuals.

    The residual is ``y - T_sink - predict(theta)``; each step solves the
    generalized least squares problem of [EQ-MEAS-FUS-007] on the Jacobian
    of the model, with step halving that keeps the conductances positive.

    Args:
        readings: Absolute temperatures (K) of the plan.
        plan: The test.
        whitener: Whitening of the covariance of the readings.
        tau: Sensor time constant of the model (s); ``0`` omits the sensor.
        start: Starting values.
        prior: Optional independent calibration ``(index, value, sd)`` of one
            parameter, added as one more reading with its own variance.

    Returns:
        The fit.

    References:
        [EQ-MEAS-FUS-007], [EQ-MEAS-LAB-101].

    """
    theta = [float(v) for v in start]
    data = tuple(y - T_SINK for y in readings)
    converged = False
    iterations = 0
    for iterations in range(1, 31):  # noqa: B007
        model = predict(theta, plan, tau)
        columns = jacobian(theta, plan, tau)
        residual = whitener.apply([d - m for d, m in zip(data, model, strict=True)])
        design = [whitener.apply(c) for c in columns]
        info = [
            [
                math.fsum(a * b for a, b in zip(design[i], design[j], strict=True))
                for j in range(2)
            ]
            for i in range(2)
        ]
        rhs = [
            math.fsum(a * b for a, b in zip(design[i], residual, strict=True))
            for i in range(2)
        ]
        if prior is not None:
            index, value, sd = prior
            k = int(index)
            info[k][k] += 1.0 / sd**2
            rhs[k] += (value - theta[k]) / sd**2
        inverse = inverse_spd(tuple(tuple(row) for row in info))
        delta = [math.fsum(inverse[i][j] * rhs[j] for j in range(2)) for i in range(2)]
        scale = 1.0
        while any(theta[i] + scale * delta[i] <= 0.0 for i in range(2)):
            scale *= 0.5
        theta = [theta[i] + scale * delta[i] for i in range(2)]
        if max(abs(scale * delta[i]) / theta[i] for i in range(2)) < 1e-9:
            converged = True
            break
    model = predict(theta, plan, tau)
    columns = jacobian(theta, plan, tau)
    residual = whitener.apply([d - m for d, m in zip(data, model, strict=True)])
    design = [whitener.apply(c) for c in columns]
    info = [
        [
            math.fsum(a * b for a, b in zip(design[i], design[j], strict=True))
            for j in range(2)
        ]
        for i in range(2)
    ]
    if prior is not None:
        index, _, sd = prior
        info[int(index)][int(index)] += 1.0 / sd**2
    covariance = inverse_spd(tuple(tuple(row) for row in info))
    chi_square = math.fsum(r * r for r in residual)
    return Fit(
        (theta[0], theta[1]),
        covariance,
        chi_square,
        len(data) - 2,
        iterations,
        converged,
    )


def fit_two_pass(
    readings: Sequence[float],
    plan: Plan,
    base: Matrix,
    tau: float,
    *,
    independent: bool = False,
    prior: tuple[float, float, float] | None = None,
) -> tuple[Fit, Matrix]:
    """Fit the conductances with a covariance rebuilt at the first estimate.

    The heater column of the covariance is the rise itself, which depends on
    the parameters. The first pass uses the pilot values; the second rebuilds
    the covariance at the first estimate and fits again.

    Args:
        readings: Absolute temperatures (K).
        plan: The test.
        base: Covariance of the sources other than the heater.
        tau: Sensor time constant of the model (s).
        independent: Keep only the variances of the covariance, which treats
            the shared sources as independent errors of each reading.
        prior: Optional independent calibration of one parameter.

    Returns:
        The second-pass fit and the covariance it used.

    References:
        [EQ-MEAS-FUS-007], [EQ-MEAS-SRC-001].

    """
    first_cov = covariance_at(base, plan, THETA_PILOT, tau)
    if independent:
        first_cov = independent_covariance(first_cov)
    first = fit_conductances(readings, plan, make_whitener(first_cov), tau, prior=prior)
    second_cov = covariance_at(base, plan, first.theta, tau)
    if independent:
        second_cov = independent_covariance(second_cov)
    return (
        fit_conductances(
            readings, plan, make_whitener(second_cov), tau, first.theta, prior=prior
        ),
        second_cov,
    )


def lag_bias_first_order(
    theta: Sequence[float], plan: Plan, covariance: Matrix, tau: float
) -> Vector:
    """Return the first-order bias of a fit that omits the sensor lag.

    With ``D = z(theta; tau) - z(theta; 0)`` the reading error of ignoring the
    lag and ``J`` the Jacobian of the unlagged model, the generalized least
    squares estimate moves by ``(J^T S^-1 J)^-1 J^T S^-1 D``.

    Args:
        theta: True conductances.
        plan: The test.
        covariance: Covariance of the readings.
        tau: True sensor time constant (s).

    Returns:
        The bias of ``(G_bp, G_ps)`` (W/K).

    References:
        [EQ-MEAS-LAB-102], [EQ-MEAS-FUS-007].

    """
    whitener = make_whitener(covariance)
    lagged = predict(theta, plan, tau)
    plain = predict(theta, plan, 0.0)
    shift = whitener.apply([a - b for a, b in zip(lagged, plain, strict=True)])
    design = [whitener.apply(c) for c in jacobian(theta, plan, 0.0)]
    info = tuple(
        tuple(
            math.fsum(a * b for a, b in zip(design[i], design[j], strict=True))
            for j in range(2)
        )
        for i in range(2)
    )
    rhs = [
        math.fsum(a * b for a, b in zip(design[i], shift, strict=True))
        for i in range(2)
    ]
    inverse = inverse_spd(info)
    return tuple(math.fsum(inverse[i][j] * rhs[j] for j in range(2)) for i in range(2))


# --------------------------------------------------------- numerical checks


@dataclass(frozen=True)
class BaselineChecks:
    """The single-node baselines of FX-16-LAB25-BASELINES.

    Attributes:
        lags: Sensor lag (K) at 10, 50, 100 and 300 s.
        peak_time: Time of the largest lag (s).
        peak_lag: The largest lag (K).
        rk4_errors: Largest error of the fixed-step Runge-Kutta sensor reading
            against the closed form, for steps of 10, 5 and 2.5 s.
        energy: Stored and dissipated energy at 300 s (J).
        zoh_pole: ``exp(-dt / tau)`` of FX-10-ZOH-FIRST-ORDER.
        zoh_step: The zero-order-hold sensor after ten steps of a unit step.
        zoh_exact: The continuous response at the same time.

    References:
        [EQ-MEAS-LAB-003], [EQ-MEAS-SIG-004].

    """

    lags: tuple[float, float, float, float]
    peak_time: float
    peak_lag: float
    rk4_errors: tuple[float, float, float]
    energy: tuple[float, float]
    zoh_pole: float
    zoh_step: float
    zoh_exact: float


def baseline_checks() -> BaselineChecks:
    """Evaluate the single-node baselines, the ODE check and the ZOH check.

    The node ``C T' = Q - G T`` and the sensor ``tau_s z' = T - z`` are
    integrated together by classical Runge-Kutta at three fixed steps and
    compared with the closed form of [EQ-MEAS-LAB-003].

    Returns:
        The checks.

    References:
        [EQ-MEAS-LAB-003], [EQ-MEAS-SIG-004].

    """
    heat, g, c, tau = 50.0, 5.0, 500.0, 10.0
    times = (10.0, 50.0, 100.0, 300.0)
    lags = tuple(heater_step_response(t, heat, g, c, tau).lag for t in times)
    peak_time, peak_lag = lag_peak(heat, g, c, tau)

    def rhs(_: float, y: Sequence[float]) -> list[float]:
        """Return the node and sensor slopes.

        References:
            [EQ-MEAS-LAB-003].

        """
        return [(heat - g * y[0]) / c, (y[0] - y[1]) / tau]

    errors = []
    for step in (10.0, 5.0, 2.5):
        count = round(300.0 / step)
        path = integrate_fixed_step(rhs, 0.0, [0.0, 0.0], step=step, steps=count)
        errors.append(
            max(
                abs(state[1] - heater_step_response(t, heat, g, c, tau).sensor_rise)
                for t, state in zip(path.times, path.states, strict=True)
            )
        )
    sensor = zoh_first_order(0.5, 0.1)
    held = FirstOrderSensor(0.5, 0.1).run([1.0] * 11)
    return BaselineChecks(
        (lags[0], lags[1], lags[2], lags[3]),
        peak_time,
        peak_lag,
        (errors[0], errors[1], errors[2]),
        node_energy_balance(300.0, heat, g, c),
        sensor.a,
        held[10],
        -math.expm1(-1.0 / 0.5),
    )


def network_energy_error(theta: Sequence[float], power: float, t: float) -> float:
    """Return the relative energy-balance residual of the closed form.

    Stored energy ``C_box x_box + C_panel x_panel`` plus the energy sent to
    the sink ``G_ps int x_panel dt`` must equal ``Q t``.

    Args:
        theta: ``(G_bp, G_ps)``.
        power: Heater power (W).
        t: Time since the step (s).

    Returns:
        ``(stored + dissipated - Q t) / (Q t)``.

    References:
        [EQ-MEAS-LAB-101], [EQ-INV-THERM-004].

    """
    modal = modal_response(theta[0], theta[1])
    rise = [unit_response(modal, n, t, 0.0) * power for n in (0, 1)]
    integral = power * (
        modal.steady[1] * t
        + math.fsum(
            modal.weights[k][1] * math.expm1(modal.rates[k] * t) / modal.rates[k]
            for k in (0, 1)
        )
    )
    total = C_BOX * rise[0] + C_PANEL * rise[1] + theta[1] * integral
    return (total - power * t) / (power * t)


def library_transient_errors(
    theta: Sequence[float], tau: float, times: Sequence[float]
) -> tuple[list[float], float]:
    """Return the backward Euler errors against the closed form.

    The library network is integrated at each step in ``STEP_SIZES``; the
    sensor is the exact zero-order-hold first-order recursion fed with the
    node rises. The error is the largest difference to the closed form at the
    grid times in ``times`` (which must be grid points of every step size).

    Args:
        theta: ``(G_bp, G_ps)``.
        tau: Sensor time constant (s).
        times: Comparison times (s).

    Returns:
        The largest box-sensor error (K) for each step size, and the largest
        discrete energy residual (J) over the finest run.

    References:
        [EQ-INV-THERM-003], [EQ-INV-THERM-004], [EQ-MEAS-SIG-004].

    """
    network = ThermalNetwork(
        ("box", "panel", "sink"),
        (C_BOX, C_PANEL),
        (ThermalLink(0, 1, theta[0]), ThermalLink(1, 2, theta[1])),
        (),
    )
    modal = modal_response(theta[0], theta[1])
    worst: list[float] = []
    energy = 0.0
    for step in STEP_SIZES:
        count = round(max(times) / step)
        test = TransientTest(
            step_power((0.0, 0.0), (TRAIN_POWER[0][1], 0.0), 0.0),
            (T_SINK,),
            step,
            count,
            tuple(range(1, count + 1)),
        )
        response = simulate_transient(network, test, initial=(T_SINK, T_SINK))
        inputs = [state[0] - T_SINK for state in response.temperatures]
        lagged = FirstOrderSensor(tau, step).run(inputs)
        energy = response.max_energy_residual
        errors = []
        for t in times:
            k = round(t / step)
            exact = TRAIN_POWER[0][1] * unit_response(modal, 0, t, tau)
            errors.append(abs(lagged[k] - exact))
        worst.append(max(errors))
    return worst, energy


# ------------------------------------------------------------- estimability


@dataclass(frozen=True)
class Estimability:
    """Information of one plan about the conductances and the flight rise.

    Attributes:
        label: Name of the plan.
        eigenvalue_ratio: Smallest over largest eigenvalue of the information
            matrix of the whitened sensitivities.
        correlation: Correlation of the two estimates (``nan`` if singular).
        u_g_bp: Standard uncertainty of ``G_bp`` (W/K), ``inf`` if singular.
        u_g_ps: Standard uncertainty of ``G_ps`` (W/K), ``inf`` if singular.
        u_flight: Standard uncertainty of the flight temperature (K).
        log_det: Log determinant of the information matrix.

    References:
        [EQ-MEAS-FUS-007].

    """

    label: str
    eigenvalue_ratio: float
    correlation: float
    u_g_bp: float
    u_g_ps: float
    u_flight: float
    log_det: float


def flight_gradient(theta: Sequence[float]) -> Vector:
    """Return ``d T_flight / d theta`` by central differences.

    Args:
        theta: ``(G_bp, G_ps)``.

    Returns:
        The two partial derivatives (K per W/K).

    References:
        [EQ-MEAS-LAB-101].

    """
    out = []
    for j in range(2):
        h = 1e-6 * theta[j]
        up = list(theta)
        down = list(theta)
        up[j] += h
        down[j] -= h
        out.append((flight_temperature(up) - flight_temperature(down)) / (2.0 * h))
    return tuple(out)


def flight_temperature(theta: Sequence[float]) -> float:
    """Return the box temperature at the end of the flight hot case.

    Args:
        theta: ``(G_bp, G_ps)``.

    Returns:
        ``T_sink + Q_f x_box(t_f)`` with the closed form (K).

    References:
        [EQ-MEAS-LAB-101].

    """
    modal = modal_response(theta[0], theta[1])
    return FLIGHT_SINK + FLIGHT_POWER * unit_response(modal, 0, FLIGHT_END, 0.0)


def information_summary(
    label: str,
    design: Sequence[Vector],
    covariance: Matrix,
    theta: Sequence[float],
    prior_sd: float | None = None,
) -> Estimability:
    """Summarize what a design says about the conductances.

    The information matrix is ``J^T S^-1 J`` (plus ``1 / prior_sd^2`` on
    ``G_ps`` for an independent calibration); the flight uncertainty is
    ``sqrt(g^T I^-1 g)`` for the gradient ``g`` of the flight temperature.

    Args:
        label: Name of the plan.
        design: Columns of the Jacobian.
        covariance: Covariance of the readings.
        theta: Parameters of the linearization.
        prior_sd: Standard uncertainty of an independent calibration of
            ``G_ps`` (W/K), or ``None``.

    Returns:
        The summary.

    References:
        [EQ-MEAS-FUS-007].

    """
    whitener = make_whitener(covariance)
    white = [whitener.apply(c) for c in design]
    info = [
        [
            math.fsum(a * b for a, b in zip(white[i], white[j], strict=True))
            for j in range(2)
        ]
        for i in range(2)
    ]
    if prior_sd is not None:
        info[1][1] += 1.0 / prior_sd**2
    values, _ = symmetric_eigen(tuple(tuple(row) for row in info))
    ratio = values[0] / values[1]
    if values[0] <= 1e-12 * values[1]:
        return Estimability(
            label, ratio, math.nan, math.inf, math.inf, math.inf, -math.inf
        )
    inverse = inverse_spd(tuple(tuple(row) for row in info))
    gradient = flight_gradient(theta)
    variance = math.fsum(
        gradient[i] * inverse[i][j] * gradient[j] for i in range(2) for j in range(2)
    )
    return Estimability(
        label,
        ratio,
        inverse[0][1] / math.sqrt(inverse[0][0] * inverse[1][1]),
        math.sqrt(inverse[0][0]),
        math.sqrt(inverse[1][1]),
        math.sqrt(variance),
        math.log(info[0][0] * info[1][1] - info[0][1] ** 2),
    )


def steady_design(
    theta: Sequence[float], levels: Sequence[float], nodes: Sequence[int]
) -> tuple[list[Vector], Matrix]:
    """Return the sensitivities and covariance of steady readings.

    Steady readings at the powers ``levels`` of the nodes ``nodes`` have the
    rise ``Q (1/g + 1/s)`` (box) or ``Q / s`` (panel); the covariance has the
    white, offset, reference and heater sources of the laboratory.

    Args:
        theta: ``(G_bp, G_ps)``.
        levels: Heater powers (W).
        nodes: Instrumented nodes.

    Returns:
        The Jacobian columns and the covariance.

    References:
        [EQ-MEAS-SRC-001].

    """
    g, s = theta
    rows = [(q, n) for q in levels for n in nodes]
    col_g = tuple(-q / g**2 if n == 0 else 0.0 for q, n in rows)
    col_s = tuple(-q / s**2 for q, _ in rows)
    rise = [q * (1.0 / g + 1.0 / s) if n == 0 else q / s for q, n in rows]
    size = len(rows)
    cov = tuple(
        tuple(
            U_REFERENCE**2
            + (U_OFFSET**2 if rows[i][1] == rows[j][1] else 0.0)
            + (U_NOISE**2 if i == j else 0.0)
            + U_HEATER**2 * rise[i] * rise[j]
            for j in range(size)
        )
        for i in range(size)
    )
    return [col_g, col_s], cov


# ---------------------------------------------------------- Monte Carlo


@dataclass(frozen=True)
class ReplicateSummary:
    """Monte Carlo summary of the correlation across sessions.

    Attributes:
        replicates: Number of simulated sessions.
        mean_with: Mean of ``(G_bp, G_ps)`` fitted with the sensor model.
        sd_with: Observed standard deviation of those fits.
        claimed_with: Mean claimed standard deviation, sensor model and full
            covariance.
        coverage_with: Fraction of 95 % intervals that cover each truth.
        mean_without: Mean of the fits that omit the sensor lag.
        sd_without: Observed standard deviation of those fits.
        claimed_without: Mean claimed standard deviation of those fits.
        coverage_without: Coverage of their 95 % intervals.
        sd_independent: Observed standard deviation of the fits that treat the
            shared sources as independent.
        claimed_independent: Mean standard deviation that fit claims.
        holdout_pass: Fraction of sessions whose held-out Mahalanobis
            statistic is below its 95 % chi-square quantile.
        holdout_point_coverage: Fraction of held-out readings inside their 95 %
            predictive interval.
        flight_coverage: Coverage of the 95 % interval of the flight
            temperature.
        flight_mean: Mean predicted flight temperature (K).
        flight_sd: Observed standard deviation of the prediction (K).
        flight_claimed: Mean claimed standard deviation (K).
        first_order_bias: Predicted first-order bias of the unlagged fit.

    References:
        [EQ-MEAS-FUS-007], [EQ-MEAS-LAB-102].

    """

    replicates: int
    mean_with: tuple[float, float]
    sd_with: tuple[float, float]
    claimed_with: tuple[float, float]
    coverage_with: tuple[float, float]
    mean_without: tuple[float, float]
    sd_without: tuple[float, float]
    claimed_without: tuple[float, float]
    coverage_without: tuple[float, float]
    sd_independent: tuple[float, float]
    claimed_independent: tuple[float, float]
    holdout_pass: float
    holdout_point_coverage: float
    flight_coverage: float
    flight_mean: float
    flight_sd: float
    flight_claimed: float
    first_order_bias: tuple[float, float]


def _mean_sd(values: Sequence[float]) -> tuple[float, float]:
    """Return the sample mean and standard deviation.

    References:
        [REF-JCGM-100-2008]. No new equation is evaluated.

    """
    n = len(values)
    mean = math.fsum(values) / n
    return mean, math.sqrt(math.fsum((v - mean) ** 2 for v in values) / (n - 1))


def predictive_covariance(
    fit: Fit, plan: Plan, tau: float, covariance: Matrix
) -> Matrix:
    """Return the covariance of the readings of a new session.

    ``S_h + J_h Cov(theta) J_h^T``: the sources of the new session plus the
    parameter uncertainty carried through the held-out test.

    Args:
        fit: Fit of the training session.
        plan: Held-out test.
        tau: Sensor time constant of the model (s).
        covariance: Covariance of the readings of the held-out session.

    Returns:
        The predictive covariance.

    References:
        [EQ-MEAS-FUS-007], [EQ-MEAS-LAB-101].

    """
    columns = jacobian(fit.theta, plan, tau)
    size = len(covariance)
    return tuple(
        tuple(
            covariance[i][j]
            + math.fsum(
                columns[a][i] * fit.covariance[a][b] * columns[b][j]
                for a in range(2)
                for b in range(2)
            )
            for j in range(size)
        )
        for i in range(size)
    )


def run_replicates(
    train: Plan,
    holdout: Plan,
    replicates: int,
    stream: RandomStream,
) -> ReplicateSummary:
    """Simulate sessions, fit them three ways and test the held-out transient.

    Each replicate draws the readings of a training session and of an
    independent held-out session from the source graph at the true
    parameters. The training data are fitted with (a) the sensor model and
    the full covariance, (b) no sensor model, and (c) the sensor model with a
    covariance that treats the shared sources as independent.

    Args:
        train: Training test.
        holdout: Held-out test.
        replicates: Number of sessions.
        stream: Random stream.

    Returns:
        The summary.

    References:
        [EQ-MEAS-FUS-007], [EQ-MEAS-LAB-102], [EQ-MEAS-SRC-001].

    """
    base_train = build_graph(train, "train", THETA_TRUE, TAU_SENSOR, heater=0.0)
    base_hold = build_graph(holdout, "hold", THETA_TRUE, TAU_SENSOR, heater=0.0)
    base_train_cov = base_train.covariance()
    base_hold_cov = base_hold.covariance()
    truth_train = build_graph(train, "train", THETA_TRUE, TAU_SENSOR)
    truth_hold = build_graph(holdout, "hold", THETA_TRUE, TAU_SENSOR)
    errors_train = truth_train.sample(replicates, stream.child("train"))
    errors_hold = truth_hold.sample(replicates, stream.child("hold"))
    mean_train = predict(THETA_TRUE, train, TAU_SENSOR)
    mean_hold = predict(THETA_TRUE, holdout, TAU_SENSOR)
    flight_true = flight_temperature(THETA_TRUE)
    gradient = flight_gradient(THETA_TRUE)
    z95 = NormalDist().inv_cdf(0.5 + LEVEL / 2.0)
    threshold = chi_square_quantile(LEVEL, len(mean_hold))
    fits_with: list[Fit] = []
    fits_without: list[Fit] = []
    fits_indep: list[Fit] = []
    passes = 0
    inside = 0
    flights: list[float] = []
    claimed_flights: list[float] = []
    covered_flight = 0
    for e_train, e_hold in zip(errors_train, errors_hold, strict=True):
        y_train = [T_SINK + m + e for m, e in zip(mean_train, e_train, strict=True)]
        y_hold = [T_SINK + m + e for m, e in zip(mean_hold, e_hold, strict=True)]
        with_model, _ = fit_two_pass(y_train, train, base_train_cov, TAU_SENSOR)
        fits_with.append(with_model)
        fits_without.append(fit_two_pass(y_train, train, base_train_cov, 0.0)[0])
        fits_indep.append(
            fit_two_pass(y_train, train, base_train_cov, TAU_SENSOR, independent=True)[
                0
            ]
        )
        predicted = predict(with_model.theta, holdout, TAU_SENSOR)
        session = covariance_at(base_hold_cov, holdout, with_model.theta, TAU_SENSOR)
        full = predictive_covariance(with_model, holdout, TAU_SENSOR, session)
        residual = [y - T_SINK - p for y, p in zip(y_hold, predicted, strict=True)]
        white = make_whitener(full).apply(residual)
        passes += math.fsum(w * w for w in white) <= threshold
        inside += sum(
            abs(residual[i]) <= z95 * math.sqrt(full[i][i])
            for i in range(len(residual))
        )
        t_flight = flight_temperature(with_model.theta)
        gradient_hat = flight_gradient(with_model.theta)
        u_flight = math.sqrt(
            math.fsum(
                gradient_hat[i] * with_model.covariance[i][j] * gradient_hat[j]
                for i in range(2)
                for j in range(2)
            )
        )
        flights.append(t_flight)
        claimed_flights.append(u_flight)
        covered_flight += abs(t_flight - flight_true) <= z95 * u_flight

    def stats(fits: Sequence[Fit], index: int) -> tuple[float, float, float, float]:
        """Return mean, observed sd, mean claimed sd and coverage of one parameter.

        References:
            [REF-JCGM-100-2008]. No new equation is evaluated.

        """
        values = [f.theta[index] for f in fits]
        mean, sd = _mean_sd(values)
        claimed = math.fsum(f.sd[index] for f in fits) / len(fits)
        hits = sum(
            abs(f.theta[index] - THETA_TRUE[index]) <= z95 * f.sd[index] for f in fits
        )
        return mean, sd, claimed, hits / len(fits)

    a = [stats(fits_with, i) for i in range(2)]
    b = [stats(fits_without, i) for i in range(2)]
    c = [stats(fits_indep, i) for i in range(2)]
    flight_mean, flight_sd = _mean_sd(flights)
    claimed_flight = math.fsum(claimed_flights) / len(claimed_flights)
    del gradient
    cov_train = covariance_at(base_train_cov, train, THETA_TRUE, TAU_SENSOR)
    bias = lag_bias_first_order(THETA_TRUE, train, cov_train, TAU_SENSOR)
    n_points = replicates * len(mean_hold)
    return ReplicateSummary(
        replicates,
        (a[0][0], a[1][0]),
        (a[0][1], a[1][1]),
        (a[0][2], a[1][2]),
        (a[0][3], a[1][3]),
        (b[0][0], b[1][0]),
        (b[0][1], b[1][1]),
        (b[0][2], b[1][2]),
        (b[0][3], b[1][3]),
        (c[0][1], c[1][1]),
        (c[0][2], c[1][2]),
        passes / replicates,
        inside / n_points,
        covered_flight / replicates,
        flight_mean,
        flight_sd,
        claimed_flight,
        (bias[0], bias[1]),
    )


# ------------------------------------------------------------------ report


@dataclass(frozen=True)
class LabResults:
    """Everything the report and the figure need.

    References:
        [EQ-MEAS-FUS-007].

    """

    baselines: BaselineChecks
    be_errors: list[float]
    be_energy: float
    energy_error: float
    plans: list[Estimability]
    train: Plan
    readings: Vector
    fit_with: Fit
    fit_without: Fit
    fit_independent: Fit
    reference_effect: tuple[float, float, float]
    summary: ReplicateSummary
    flight: tuple[float, float, float, float]
    conformity: float
    naive_flight: tuple[float, float, float]


def run_analysis(replicates: int = REPLICATES) -> LabResults:
    """Run every step of the laboratory.

    Args:
        replicates: Number of simulated sessions for the Monte Carlo studies.

    Returns:
        The results.

    References:
        [EQ-MEAS-FUS-007], [EQ-MEAS-LAB-101], [EQ-MEAS-LAB-102].

    """
    stream = RandomStream(SEED)
    rng = stream.child("plans").generator()
    train = make_plan(rng, TRAIN_POWER, READINGS_TRAIN, TRAIN_END)
    holdout = make_plan(rng, HOLDOUT_POWER, READINGS_HOLDOUT, HOLDOUT_END)
    baselines = baseline_checks()
    be_errors, be_energy = library_transient_errors(
        THETA_TRUE, TAU_SENSOR, (60.0, 120.0, 300.0, 600.0, 1200.0)
    )
    energy_error = max(
        abs(network_energy_error(THETA_TRUE, 20.0, t)) for t in (50.0, 500.0, 1500.0)
    )
    # Estimability of plans.
    plans: list[Estimability] = []
    cols, cov = steady_design(THETA_TRUE, (10.0, 20.0, 30.0), (0,))
    plans.append(information_summary("steady, box only", cols, cov, THETA_TRUE))
    cols, cov = steady_design(THETA_TRUE, (10.0, 20.0, 30.0), (0, 1))
    plans.append(information_summary("steady, box and panel", cols, cov, THETA_TRUE))
    cols, cov = steady_design(THETA_TRUE, (10.0, 20.0, 30.0), (0,))
    plans.append(
        information_summary(
            "steady, box only, G_ps calibrated to 1 %",
            cols,
            cov,
            THETA_TRUE,
            prior_sd=0.01 * G_PS_TRUE,
        )
    )
    plan_box = make_plan(rng, TRAIN_POWER, READINGS_TRAIN, TRAIN_END, nodes=(0,))
    cov_box = build_graph(plan_box, "box", THETA_TRUE, TAU_SENSOR).covariance()
    cols_box = jacobian(THETA_TRUE, plan_box, TAU_SENSOR)
    plans.append(
        information_summary("transient, box only", cols_box, cov_box, THETA_TRUE)
    )
    base_train = build_graph(train, "train", THETA_TRUE, TAU_SENSOR, heater=0.0)
    base_cov = base_train.covariance()
    cov_train = covariance_at(base_cov, train, THETA_TRUE, TAU_SENSOR)
    cols_both = jacobian(THETA_TRUE, train, TAU_SENSOR)
    plans.append(
        information_summary(
            "transient, box and panel", cols_both, cov_train, THETA_TRUE
        )
    )
    # One session of data and its three fits.
    truth = build_graph(train, "train", THETA_TRUE, TAU_SENSOR)
    draw = truth.sample(1, stream.child("demo"))[0]
    readings = tuple(
        T_SINK + m + e
        for m, e in zip(predict(THETA_TRUE, train, TAU_SENSOR), draw, strict=True)
    )
    fit_with, cov_used = fit_two_pass(readings, train, base_cov, TAU_SENSOR)
    fit_without, _ = fit_two_pass(readings, train, base_cov, 0.0)
    fit_independent, _ = fit_two_pass(
        readings, train, base_cov, TAU_SENSOR, independent=True
    )
    solution = gls_fusion(
        [
            y - T_SINK - m
            for y, m in zip(
                readings, predict(fit_with.theta, train, TAU_SENSOR), strict=True
            )
        ],
        cov_used,
        list(zip(*jacobian(fit_with.theta, train, TAU_SENSOR), strict=True)),
    )
    claimed = solution.diagonal_claimed_covariance
    true_cov = solution.diagonal_true_covariance
    reference_effect = (
        math.sqrt(solution.covariance[1][1]),
        math.sqrt(claimed[1][1]),
        math.sqrt(true_cov[1][1]),
    )
    summary = run_replicates(train, holdout, replicates, stream.child("monte-carlo"))
    t_flight, u_flight = flight_prediction(fit_with)
    t_naive, u_naive = flight_prediction(fit_without)
    exact_rise = FLIGHT_POWER * unit_response(
        modal_response(*fit_with.theta), 0, FLIGHT_END, 0.0
    )
    flight_errors, _ = _flight_integration_error(fit_with.theta)
    conformity = NormalDist(t_flight, u_flight).cdf(FLIGHT_LIMIT)
    naive_conformity = NormalDist(t_naive, u_naive).cdf(FLIGHT_LIMIT)
    return LabResults(
        baselines,
        be_errors,
        be_energy,
        energy_error,
        plans,
        train,
        readings,
        fit_with,
        fit_without,
        fit_independent,
        reference_effect,
        summary,
        (t_flight, u_flight, flight_errors[-1], FLIGHT_SINK + exact_rise),
        conformity,
        (t_naive, u_naive, naive_conformity),
    )


def flight_prediction(fit: Fit) -> tuple[float, float]:
    """Return the flight temperature of a fit and its standard uncertainty.

    Args:
        fit: A fit of the conductances.

    Returns:
        The temperature (K) and ``sqrt(g^T Cov g)`` by the delta method.

    References:
        [EQ-MEAS-FUS-007], [REF-JCGM-100-2008].

    """
    gradient = flight_gradient(fit.theta)
    variance = math.fsum(
        gradient[i] * fit.covariance[i][j] * gradient[j]
        for i in range(2)
        for j in range(2)
    )
    return flight_temperature(fit.theta), math.sqrt(variance)


def _flight_integration_error(theta: Sequence[float]) -> tuple[list[float], float]:
    """Return the backward Euler error of the flight temperature per step size.

    Args:
        theta: ``(G_bp, G_ps)``.

    Returns:
        The absolute error (K) of the box temperature at the end of the flight
        case for each step in ``STEP_SIZES``, and the last energy residual (J).

    References:
        [EQ-INV-THERM-003], [EQ-INV-THERM-004].

    """
    network = ThermalNetwork(
        ("box", "panel", "sink"),
        (C_BOX, C_PANEL),
        (ThermalLink(0, 1, theta[0]), ThermalLink(1, 2, theta[1])),
        (),
    )
    exact = flight_temperature(theta)
    errors = []
    energy = 0.0
    for step in STEP_SIZES:
        count = round(FLIGHT_END / step)
        test = TransientTest(
            step_power((0.0, 0.0), (FLIGHT_POWER, 0.0), 0.0),
            (FLIGHT_SINK,),
            step,
            count,
            (count,),
        )
        response = simulate_transient(network, test, initial=(FLIGHT_SINK, FLIGHT_SINK))
        errors.append(abs(response.temperatures[-1][0] - exact))
        energy = response.max_energy_residual
    return errors, energy


def bias_se(summary: ReplicateSummary, index: int) -> float:
    """Return the bias of the unlagged fit in Monte Carlo standard errors.

    Args:
        summary: The replicate summary.
        index: Parameter index.

    Returns:
        ``(mean - truth) / (sd / sqrt(n))``.

    References:
        [REF-JCGM-100-2008]. No new equation is evaluated.

    """
    return (
        (summary.mean_without[index] - THETA_TRUE[index])
        / summary.sd_without[index]
        * math.sqrt(summary.replicates)
    )


def print_report(results: LabResults) -> None:
    """Print the numbers behind each step of the laboratory.

    Args:
        results: Output of :func:`run_analysis`.

    References:
        [EQ-MEAS-FUS-007].

    """
    b = results.baselines
    print("1. Baselines (FX-16-LAB25-BASELINES, FX-10-ZOH-FIRST-ORDER)")
    print(
        "   sensor lag at 10, 50, 100, 300 s: "
        + ", ".join(f"{v:.4f}" for v in b.lags)
        + f" K; peak {b.peak_lag:.4f} K at {b.peak_time:.2f} s"
    )
    print(
        "   Runge-Kutta error at steps 10, 5, 2.5 s: "
        + ", ".join(f"{v:.2e}" for v in b.rk4_errors)
        + " K"
    )
    print(
        f"   energy at 300 s: stored {b.energy[0]:.1f} J + dissipated "
        f"{b.energy[1]:.1f} J = {sum(b.energy):.1f} J (= 50 W x 300 s)"
    )
    print(
        f"   zero-order hold: a = {b.zoh_pole:.10f}, z_10 = {b.zoh_step:.10f}, "
        f"continuous {b.zoh_exact:.10f}"
    )
    print("2. Two-node closed form")
    print(
        "   backward Euler error at steps "
        + ", ".join(f"{s:g}" for s in STEP_SIZES)
        + " s: "
        + ", ".join(f"{v:.3e}" for v in results.be_errors)
        + f" K (ratio {results.be_errors[0] / results.be_errors[1]:.2f}, "
        f"{results.be_errors[1] / results.be_errors[2]:.2f}); "
        f"discrete energy residual {results.be_energy:.1e} J"
    )
    print(f"   energy balance of the closed form: {results.energy_error:.1e} relative")
    print("3. Estimability of (G_bp, G_ps)")
    for plan in results.plans:
        print(
            f"   {plan.label:46s} eigenvalue ratio {plan.eigenvalue_ratio:9.2e}  "
            f"u(G_bp) {plan.u_g_bp:8.4f}  u(G_ps) {plan.u_g_ps:8.4f}  "
            f"u(T_flight) {plan.u_flight:7.3f} K"
        )
    fw = results.fit_with
    print("4. One session, with the sensor model and the full covariance")
    print(
        f"   G_bp = {fw.theta[0]:.4f} +/- {fw.sd[0]:.4f}, G_ps = "
        f"{fw.theta[1]:.4f} +/- {fw.sd[1]:.4f} W/K (truth {G_BP_TRUE:g}, "
        f"{G_PS_TRUE:g}); chi2 = {fw.chi_square:.1f} on {fw.degrees_of_freedom}, "
        f"Birge {fw.birge:.2f}"
    )
    fo = results.fit_without
    print(
        f"   without the sensor model: G_bp = {fo.theta[0]:.4f}, G_ps = "
        f"{fo.theta[1]:.4f}; chi2 = {fo.chi_square:.1f}, Birge {fo.birge:.2f}"
    )
    s = results.summary
    coverage_se = math.sqrt(LEVEL * (1.0 - LEVEL) / s.replicates)
    print(f"5. {s.replicates} sessions (coverage s.e. {coverage_se:.3f})")
    names = ("G_bp", "G_ps")
    for i in range(2):
        print(
            f"   {names[i]}: with model mean {s.mean_with[i]:.4f}, sd "
            f"{s.sd_with[i]:.4f} (claimed {s.claimed_with[i]:.4f}), coverage "
            f"{s.coverage_with[i]:.3f}"
        )
        print(
            f"        without model mean {s.mean_without[i]:.4f} (bias "
            f"{bias_se(s, i):+.1f} "
            f"s.e.), coverage {s.coverage_without[i]:.3f}; first-order bias "
            f"{s.first_order_bias[i]:+.4f}"
        )
        print(
            f"        reference as independent: observed sd {s.sd_independent[i]:.4f}"
            f", claimed {s.claimed_independent[i]:.4f}"
        )
    u_ref, u_claimed, u_true = results.reference_effect
    print(
        f"   one session, u(G_ps): one shared reference {u_ref:.4f}; independent "
        f"readings claim {u_claimed:.4f} (true {u_true:.4f})"
    )
    print(
        f"6. Held-out pulse: Mahalanobis within the 95 % quantile in "
        f"{s.holdout_pass:.3f} of sessions; {s.holdout_point_coverage:.3f} of "
        "readings inside their 95 % bands"
    )
    t_flight, u_flight, be_error, exact = results.flight
    t_naive, u_naive, p_naive = results.naive_flight
    print(
        f"7. Flight temperature {t_flight:.2f} K +/- {u_flight:.2f} K (closed "
        f"form {exact:.2f}); backward Euler error {be_error:.3f} K at "
        f"{STEP_SIZES[-1]:g} s; P(T <= {FLIGHT_LIMIT:g} K) = {results.conformity:.3f}"
    )
    print(
        f"   without the sensor model: {t_naive:.2f} K +/- {u_naive:.2f} K, "
        f"P(T <= {FLIGHT_LIMIT:g} K) = {p_naive:.3f}"
    )
    print(
        f"   across sessions: mean {s.flight_mean:.2f} K, sd {s.flight_sd:.2f} K "
        f"(claimed {s.flight_claimed:.2f}), coverage {s.flight_coverage:.3f}"
    )


# ------------------------------------------------------------------ figure


def _label(ax: Any, x: float, y: float, text: str, colour: str, **kwargs: Any) -> None:
    """Write a direct label next to a point.

    References:
        [REF-MATPLOTLIB]. No equation is evaluated.

    """
    options: dict[str, Any] = {
        "xytext": (6.0, 0.0),
        "textcoords": "offset points",
        "ha": "left",
        "va": "center",
        "fontsize": theme.ANNOTATION_SIZE,
        "fontweight": "bold",
        "color": colour,
    }
    options.update(kwargs)
    ax.annotate(text, (x, y), **options)


def figure_sensor_model(results: LabResults) -> Any:
    """Draw the box thermocouple against the node and the two fits.

    Args:
        results: Output of :func:`run_analysis`.

    Returns:
        The Matplotlib figure.

    References:
        [REF-MATPLOTLIB], [EQ-MEAS-LAB-101].

    """
    plt = theme.pyplot()
    palette = theme.active_palette()
    figure, ax = plt.subplots(figsize=(7.2, 4.4))
    theme.style_axes(ax)
    grid = [TRAIN_END * i / 300 for i in range(301)]
    box_plan = Plan((0,) * len(grid), tuple(grid), TRAIN_POWER)
    node = predict(THETA_TRUE, box_plan, 0.0)
    lagged = predict(results.fit_with.theta, box_plan, TAU_SENSOR)
    plain = predict(results.fit_without.theta, box_plan, 0.0)
    ax.plot(
        grid, node, color=palette.muted, linewidth=theme.REFERENCE_WIDTH, linestyle="--"
    )
    ax.plot(grid, lagged, color=palette.model, linewidth=theme.LINE_WIDTH)
    ax.plot(grid, plain, color=palette.series[2], linewidth=theme.LINE_WIDTH)
    xs = [
        t
        for n, t in zip(results.train.nodes, results.train.times, strict=True)
        if n == 0
    ]
    ys = [
        y - T_SINK
        for n, y in zip(results.train.nodes, results.readings, strict=True)
        if n == 0
    ]
    ax.plot(xs, ys, "o", color=palette.observed, markersize=4.5)
    top = max(plain)
    right = {"ha": "right", "xytext": (0.0, 0.0)}
    _label(
        ax, grid[-1], top + 1.4, "fit without sensor model", palette.series[2], **right
    )
    _label(
        ax, grid[-1] - 20.0, 9.0, "box thermocouple readings", palette.observed, **right
    )
    _label(ax, grid[-1] - 20.0, 6.5, "fit with sensor model", palette.model, **right)
    _label(ax, grid[-1] - 20.0, 4.0, "true node (dashed)", palette.muted, **right)
    ax.set_xlim(0.0, TRAIN_END)
    ax.set_ylim(0.0, top * 1.14)
    theme.axis_labels(
        ax,
        "Time since the power step",
        "Box rise above the sink",
        x_unit="s",
        y_unit="K",
    )
    fw, fo = results.fit_with, results.fit_without
    theme.title_block(
        ax,
        "Ignoring the thermocouple lag moves the conductances",
        f"G_bp {fw.theta[0]:.2f} vs {fo.theta[0]:.2f}, G_ps {fw.theta[1]:.2f} vs "
        f"{fo.theta[1]:.2f} W/K (truth {G_BP_TRUE:g}, {G_PS_TRUE:g}); "
        "one simulated session",
    )
    return figure


def write_figures(results: LabResults, output: Path) -> list[Path]:
    """Draw and save the figure of the laboratory.

    Args:
        results: Output of :func:`run_analysis`.
        output: Destination folder.

    Returns:
        The written path.

    References:
        [REF-MATPLOTLIB].

    """
    plt = theme.pyplot()
    with theme.chart_theme(theme.active_palette()):
        figure = figure_sensor_model(results)
        path = save_figure(figure, output / "thermal_correlation_sensor_model.png")
        plt.close(figure)
    return [path]


def main() -> None:
    """Run the laboratory, print its report, and save its figure.

    References:
        [REF-JCGM-100-2008], [REF-MATPLOTLIB].

    """
    started = time.perf_counter()
    print("Correlating a two-node thermal model with thermocouple physics...")
    results = run_analysis()
    print_report(results)
    output = Path(__file__).parent / "generated"
    written = write_figures(results, output)
    fw, fo = results.fit_with, results.fit_without
    print(
        f"\nResult: with the sensor model G_bp = {fw.theta[0]:.3f} W/K "
        f"(truth {G_BP_TRUE:g}); without it {fo.theta[0]:.3f}. The flight "
        f"temperature is {results.flight[0]:.1f} +/- {results.flight[1]:.1f} K."
    )
    folder = output.relative_to(Path(__file__).parent.parent)
    print(
        f"Wrote {len(written)} figure in {time.perf_counter() - started:.0f} s. "
        f"Next: open {folder / written[0].name}"
    )


if __name__ == "__main__":
    main()
