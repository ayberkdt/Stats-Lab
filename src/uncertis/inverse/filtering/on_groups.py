"""Filters and a smoother for states that are rotations, poses or their products.

The state is an element of a Lie group. Its uncertainty is a normal law of a small
motion, which can be written in the body frame, ``X = m exp(e)``, or in the base frame,
``X = exp(e) m``. The two vectors differ by a known matrix, so both describe the same
law, and the prediction does not depend on the choice ([EQ-FILT-GROUP-001]).

After a correction the choice matters. The mean moves, and the covariance has to be
carried to the new mean. It is kept constant in one of the two frames, and each sensor
names the frame. If a sensor cannot see some motions of the base frame, for example a
common turn of the vehicle and of all landmarks, then the base frame is right:
directions about which the sensor says nothing stay the same directions, and the filter
does not invent information about them ([EQ-FILT-GROUP-002]). This is the invariant
extended Kalman filter.

All derivatives come from dual numbers. The functions of the model only have to be
written with the operations of the group and with ``admath``.

Main entry points:
    ``GroupModel``, ``GroupSensor``: transition, sensors and noise.
    ``group_kalman_filter``: extended filter, with repeated linearization if wanted.
    ``group_unscented_filter``: sigma points instead of derivatives.
    ``group_smoother``: laws of all states given all observations.
    ``group_particle_filter``: weighted elements, for laws with several modes.
    ``GroupFilterResult``: laws, innovations, likelihood and normalized errors.

Assumptions:
    Noise of the transition is a small motion in the body frame after the step. Noise of
    a sensor is added to its numbers. Both are independent from step to step.

Common pitfalls:
    - The wrong frame of a sensor gives covariances that are too small. A position in
      the base frame needs ``"body"``, directions and distances seen from the body need
      ``"base"``.
    - A measured direction has two degrees of freedom but three coordinates. A
      covariance that is a multiple of the unit matrix is right for small errors.
    - The normalized error uses the shortest motion to the truth. For errors near a half
      turn it says little.

References:
    [EQ-FILT-GROUP-001], [EQ-FILT-GROUP-002], [EQ-FILT-GROUP-003], [EQ-FILT-GROUP-004],
    [EQ-FILT-GROUP-005], [REF-BARRAU-BONNABEL-2017], [REF-BARRAU-BONNABEL-2018],
    [REF-BROSSARD-ETAL-2020].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import finite_entries
from uncertis.core.random_streams import RandomStream, resolve_stream
from uncertis.inverse.filtering.kalman import gaussian_log_density
from uncertis.inverse.filtering.particle import systematic_resample
from uncertis.numerics import Dual
from uncertis.numerics.lie import GroupElement, LieGroup, intrinsic_mean
from uncertis.numerics.linalg import (
    Matrix,
    Vector,
    add,
    as_matrix,
    cholesky_semidefinite,
    identity,
    inverse_spd,
    matmul,
    matvec,
    quadratic_form,
    scale_matrix,
    symmetrize,
    transpose,
)
from uncertis.stats.directional import GroupNormal

__all__ = [
    "GroupFilterResult",
    "GroupModel",
    "GroupSensor",
    "group_kalman_filter",
    "group_particle_filter",
    "group_smoother",
    "group_unscented_filter",
]

_FRAMES = ("base", "body")

Observations = Sequence[Mapping[str, Sequence[float]]]


@dataclass(frozen=True)
class GroupSensor:
    """What a sensor reads for a state, and how exact it is.

    Args:
        reading: The numbers that the sensor shows for a state without noise.
        covariance: Covariance of its noise.
        frame: ``"base"`` if the reading does not change when some motions of the base
            frame are applied to the state, ``h(g X) = h(X)``; ``"body"`` if it does not
            change with some motions of the body, ``h(X g) = h(X)``.
        log_density: Logarithm of the density of a reading for a state. Only the
            particle filter uses it, for noise that is not normal.

    References:
        [EQ-FILT-GROUP-002], [REF-BARRAU-BONNABEL-2018].

    """

    reading: Callable[[GroupElement], Sequence[Any]]
    covariance: Matrix
    frame: str = "base"
    log_density: Callable[[Sequence[float], GroupElement], float] | None = None

    @_equation("EQ-FILT-GROUP-002")
    def __post_init__(self) -> None:
        """Check the arguments.

        References:
            [EQ-FILT-GROUP-002]. No other equation is evaluated.

        """
        if self.frame not in _FRAMES:
            raise ValueError(f"frame must be one of {_FRAMES}")
        noise = as_matrix(self.covariance, name="noise", square=True)
        object.__setattr__(self, "covariance", noise)


@dataclass(frozen=True)
class GroupModel:
    """A system whose state is an element of a Lie group.

    Args:
        initial: Law of the state before the first step.
        transition: ``f(x, u)``, the state after a step with the control ``u``.
        process_covariance: Covariance of the small motion ``w`` in ``f(x, u) exp(w)``,
            a matrix or a function of the state and the control.
        sensors: The sensors by their names. If several of them are read in one step,
            they are used in this order.

    References:
        [EQ-FILT-GROUP-001], [REF-BARRAU-BONNABEL-2018].

    """

    initial: GroupNormal
    transition: Callable[[GroupElement, Any], GroupElement]
    process_covariance: Matrix | Callable[[GroupElement, Any], Matrix]
    sensors: Mapping[str, GroupSensor]

    @_equation("EQ-FILT-GROUP-001")
    def __post_init__(self) -> None:
        """Check the arguments.

        References:
            [EQ-FILT-GROUP-001]. No other equation is evaluated.

        """
        if not callable(self.process_covariance):
            q = as_matrix(self.process_covariance, name="noise", square=True)
            if len(q) != self.group.dimension:
                raise ValueError("the noise of the transition has another dimension")
            object.__setattr__(self, "process_covariance", q)

    @property
    @_equation("EQ-FILT-GROUP-001")
    def group(self) -> LieGroup:
        """Return the group of the state.

        References:
            [EQ-FILT-GROUP-001]. No other equation is evaluated.

        """
        return self.initial.group

    @_equation("EQ-FILT-GROUP-001")
    def noise(self, state: GroupElement, control: Any) -> Matrix:
        """Return the covariance of the transition for one step.

        References:
            [EQ-FILT-GROUP-001]. No other equation is evaluated.

        """
        given = self.process_covariance
        if callable(given):
            return as_matrix(given(state, control), name="noise", square=True)
        return given


@dataclass(frozen=True)
class GroupFilterResult:
    """What a filter on a group returns.

    Args:
        filtered: Laws after each step; the first one is the initial law.
        predicted: Laws before the observations of each step.
        innovations: Reading minus its prediction for each sensor that was used.
        innovation_covariances: Their covariances.
        log_likelihood_terms: Logarithms of the densities of the observations of a step
            given the earlier ones.
        transitions: Derivatives of the errors in the body frame; empty for filters
            without derivatives.
        method: Name of the filter.

    References:
        [EQ-FILT-GROUP-001], [REF-BARRAU-BONNABEL-2018].

    """

    filtered: tuple[GroupNormal, ...]
    predicted: tuple[GroupNormal, ...]
    innovations: tuple[Mapping[str, Vector], ...]
    innovation_covariances: tuple[Mapping[str, Matrix], ...]
    log_likelihood_terms: tuple[float, ...]
    transitions: tuple[Matrix, ...]
    method: str

    @property
    @_equation("EQ-FILT-GROUP-001")
    def log_likelihood(self) -> float:
        """Return the logarithm of the density of all observations.

        References:
            [EQ-FILT-GROUP-001]. No other equation is evaluated.

        """
        return math.fsum(self.log_likelihood_terms)

    @_equation("EQ-FILT-GROUP-004")
    @_source("REF-BARRAU-BONNABEL-2018", where=None, relation="background")
    def normalized_errors(self, truth: Sequence[GroupElement]) -> tuple[float, ...]:
        """Return ``e' P^(-1) e`` for ``e = log(m^(-1) x)`` at every step.

        For a consistent filter the mean of these numbers is the dimension of the group.
        ``nees_test`` decides whether that is the case.

        Args:
            truth: The true states after each step, without the initial one.

        References:
            [EQ-FILT-GROUP-004], [REF-BARRAU-BONNABEL-2018].

        """
        if len(truth) != len(self.predicted):
            raise ValueError("one true state is needed for each step")
        found = []
        for law, x in zip(self.filtered[1:], truth, strict=True):
            error = tuple(x.minus(law.mean))
            found.append(quadratic_form(inverse_spd(law.covariance), error))
        return tuple(found)


@_equation("EQ-FILT-GROUP-001")
@_equation("EQ-FILT-GROUP-002")
@_source("REF-BARRAU-BONNABEL-2017", where=None, relation="background")
def group_kalman_filter(
    model: GroupModel,
    observations: Observations,
    controls: Sequence[Any] | None = None,
    *,
    iterations: int = 5,
) -> GroupFilterResult:
    """Run the extended Kalman filter.

    Args:
        model: The system.
        observations: For each step the readings by the names of the sensors. A sensor
            without a reading is left out.
        controls: One control for each step.
        iterations: Largest number of linearizations of a reading. With one this is the
            usual extended filter. With more the new mean is the most likely state given
            this reading; the repetition ends when nothing changes.

    Raises:
        ValueError: If an argument does not fit.

    References:
        [EQ-FILT-GROUP-001], [EQ-FILT-GROUP-002], [REF-BARRAU-BONNABEL-2017].

    """
    if iterations < 1:
        raise ValueError("iterations must be positive")

    @_equation("EQ-FILT-GROUP-001")
    def predict(law: GroupNormal, control: Any) -> tuple[GroupNormal, Matrix]:
        """Return the law after a transition and the derivative of the error.

        References:
            [EQ-FILT-GROUP-001]. No other equation is evaluated.

        """
        mean = model.transition(law.mean, control)
        moved = model.transition(_shifted(law.mean, "body"), control)
        slope = _slopes(mean.between(moved).log(), model.group.dimension)
        noise = model.noise(law.mean, control)
        return GroupNormal(mean, add(_turned(slope, law.covariance), noise)), slope

    @_equation("EQ-FILT-GROUP-002")
    def correct(law: GroupNormal, sensor: GroupSensor, seen: Vector) -> _Correction:
        """Return the law after a reading.

        References:
            [EQ-FILT-GROUP-002]. No other equation is evaluated.

        """
        return _linear_correction(law, sensor, seen, iterations)

    return _run(model, observations, controls, predict, correct, "extended")


@_equation("EQ-FILT-GROUP-003")
@_source("REF-BROSSARD-ETAL-2020", where=None, relation="background")
@_source("REF-CRASSIDIS-MARKLEY-2003", where=None, relation="background")
def group_unscented_filter(
    model: GroupModel,
    observations: Observations,
    controls: Sequence[Any] | None = None,
    *,
    spread: float = 1.0,
) -> GroupFilterResult:
    """Run an unscented Kalman filter whose sigma points are small motions.

    Args:
        model: The system.
        observations: For each step the readings by the names of the sensors.
        controls: One control for each step.
        spread: Distance of the sigma points in units of ``n^(1/2)`` standard
            deviations.

    References:
        [EQ-FILT-GROUP-003], [REF-BROSSARD-ETAL-2020], [REF-CRASSIDIS-MARKLEY-2003].

    """
    if not 0.0 < spread < math.inf:
        raise ValueError("spread must be positive")
    points = _SigmaPoints(model.group.dimension, spread)

    @_equation("EQ-FILT-GROUP-003")
    def predict(law: GroupNormal, control: Any) -> tuple[GroupNormal, None]:
        """Return the law after a transition.

        References:
            [EQ-FILT-GROUP-003]. No other equation is evaluated.

        """
        middle = model.transition(law.mean, control)
        errors = [
            tuple(model.transition(law.mean.plus(v), control).minus(middle))
            for v in points.motions(law.covariance)
        ]
        shift, covariance = points.moments(errors)
        noise = model.noise(law.mean, control)
        return GroupNormal(middle.plus(shift), add(covariance, noise)), None

    @_equation("EQ-FILT-GROUP-003")
    def correct(law: GroupNormal, sensor: GroupSensor, seen: Vector) -> _Correction:
        """Return the law after a reading.

        References:
            [EQ-FILT-GROUP-003]. No other equation is evaluated.

        """
        covariance = _in_frame(law, sensor.frame)
        steps = points.motions(covariance)
        middle = _numbers(sensor.reading(law.mean))
        _same_length(middle, seen)
        images = []
        for v in steps:
            values = _numbers(sensor.reading(_moved(law.mean, v, sensor.frame)))
            images.append(tuple(a - b for a, b in zip(values, middle, strict=True)))
        shift, scatter = points.moments(images)
        total = symmetrize(add(scatter, sensor.covariance))
        cross = points.products(steps, images)
        gap = tuple(y - m - s for y, m, s in zip(seen, middle, shift, strict=True))
        gain = matmul(cross, inverse_spd(total))
        move = matvec(gain, gap)
        rest = add(covariance, scale_matrix(_turned(gain, total), -1.0))
        law_after = _carried(law.mean, move, _cleaned(rest), sensor.frame)
        return law_after, gap, total, gaussian_log_density(gap, total)

    return _run(model, observations, controls, predict, correct, "unscented")


@_equation("EQ-FILT-GROUP-006")
@_source("REF-RAUCH-TUNG-STRIEBEL-1965", where=None, relation="background")
def group_smoother(
    result: GroupFilterResult, *, frame: str = "base"
) -> tuple[GroupNormal, ...]:
    """Return the laws of all states given all observations.

    Args:
        result: What ``group_kalman_filter`` returned.
        frame: Frame in which the covariance is carried to the new mean.

    Returns:
        One law for the initial state and one for each step.

    Raises:
        ValueError: If the filter kept no derivatives, or if a predicted covariance is
            singular.

    References:
        [EQ-FILT-GROUP-006], [REF-RAUCH-TUNG-STRIEBEL-1965].

    """
    if frame not in _FRAMES:
        raise ValueError(f"frame must be one of {_FRAMES}")
    if len(result.transitions) != len(result.predicted):
        raise ValueError("this filter kept no derivatives of the transitions")
    found = [result.filtered[-1]]
    for k in range(len(result.predicted) - 1, -1, -1):
        law, ahead, later = result.filtered[k], result.predicted[k], found[-1]
        slope = result.transitions[k]
        own, before, after = (_in_frame(x, frame) for x in (law, ahead, later))
        if frame == "base":
            error = (later.mean @ ahead.mean.inverse()).log()
            slope = matmul(
                matmul(ahead.mean.adjoint(), slope), law.mean.inverse().adjoint()
            )
        else:
            error = later.mean.minus(ahead.mean)
        # gain = P A' (P_ahead)^(-1).
        gain = matmul(matmul(own, transpose(slope)), inverse_spd(before))
        change = add(after, scale_matrix(before, -1.0))
        covariance = symmetrize(add(own, _turned(gain, change)))
        move = matvec(gain, tuple(error))
        found.append(_carried(law.mean, move, _cleaned(covariance), frame))
    return tuple(reversed(found))


@_equation("EQ-FILT-GROUP-005")
@_source("REF-CHIRIKJIAN-2012", where=None, relation="background")
def group_particle_filter(
    model: GroupModel,
    observations: Observations,
    controls: Sequence[Any] | None = None,
    *,
    particles: int = 1000,
    seed: int | RandomStream,
    threshold: float = 0.5,
) -> GroupFilterResult:
    """Run a particle filter whose particles move with the transition and its noise.

    Args:
        model: The system.
        observations: For each step the readings by the names of the sensors.
        controls: One control for each step.
        particles: Number of particles.
        seed: Seed or stream.
        threshold: Share of effective particles below which they are drawn again.

    Returns:
        Laws with the intrinsic mean and covariance of the particles, without
        innovations. The terms of the likelihood are estimates with random errors.

    Raises:
        ArithmeticError: If no particle explains a reading.

    References:
        [EQ-FILT-GROUP-005], [REF-CHIRIKJIAN-2012].

    """
    if particles < 2:
        raise ValueError("at least two particles are needed")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be in [0, 1]")
    seen_all, plan = _plan(model, observations, controls)
    generator = resolve_stream(seed).generator()
    n = model.group.dimension

    @_equation("EQ-FILT-GROUP-005")
    def motion(root: Matrix) -> Vector:
        """Return a normal vector with a given root of the covariance.

        References:
            [EQ-FILT-GROUP-005]. No other equation is evaluated.

        """
        return matvec(root, tuple(generator.gauss(0.0, 1.0) for _ in range(n)))

    start = cholesky_semidefinite(model.initial.covariance)
    cloud = [model.initial.mean.plus(motion(start)) for _ in range(particles)]
    weights = [1.0 / particles] * particles
    filtered, predicted, terms = [model.initial], [], []
    for seen, control in zip(seen_all, plan, strict=True):
        root = None
        moved = []
        for x in cloud:
            if root is None or callable(model.process_covariance):
                root = cholesky_semidefinite(model.noise(x, control))
            moved.append(model.transition(x, control).plus(motion(root)))
        cloud = moved
        predicted.append(_summary(cloud, weights, filtered[-1]))
        if seen:
            logs = []
            for w, x in zip(weights, cloud, strict=True):
                value = math.log(w) if w > 0.0 else -math.inf
                for name, numbers in seen.items():
                    value += _score(model.sensors[name], numbers, x)
                logs.append(value)
            top = max(logs)
            if not math.isfinite(top):
                raise ArithmeticError("no particle explains the reading")
            raw = [math.exp(v - top) for v in logs]
            size = math.fsum(raw)
            terms.append(top + math.log(size))
            weights = [v / size for v in raw]
        else:
            terms.append(0.0)
        filtered.append(_summary(cloud, weights, predicted[-1]))
        effective = 1.0 / math.fsum(w * w for w in weights)
        if effective < threshold * particles:
            chosen = systematic_resample(weights, generator.random())
            cloud = [cloud[i] for i in chosen]
            weights = [1.0 / particles] * particles
    nothing: tuple[Mapping[str, Any], ...] = ({},) * len(terms)
    return GroupFilterResult(
        tuple(filtered),
        tuple(predicted),
        nothing,
        nothing,
        tuple(terms),
        (),
        "particle",
    )


# --------------------------------------------------------------------------

_Correction = tuple[GroupNormal, Vector, Matrix, float]


@_equation("EQ-FILT-GROUP-001")
def _plan(
    model: GroupModel, observations: Observations, controls: Sequence[Any] | None
) -> tuple[list[dict[str, Vector]], list[Any]]:
    """Return the readings in the order of the sensors and one control for each step.

    References:
        [EQ-FILT-GROUP-001]. No other equation is evaluated.

    """
    if not observations:
        raise ValueError("at least one step is needed")
    seen = []
    for step in observations:
        unknown = set(step) - set(model.sensors)
        if unknown:
            raise ValueError(f"unknown sensors: {sorted(unknown)}")
        numbers = {}
        for name, sensor in model.sensors.items():
            if name in step:
                numbers[name] = tuple(map(float, step[name]))
                if len(numbers[name]) != len(sensor.covariance):
                    raise ValueError(f"the reading of {name!r} has another length")
                finite_entries(numbers[name], f"the reading of {name!r}")
        seen.append(numbers)
    plan = [None] * len(seen) if controls is None else list(controls)
    if len(plan) != len(seen):
        raise ValueError("one control is needed for each step")
    return seen, plan


@_equation("EQ-FILT-GROUP-001")
def _run(
    model: GroupModel,
    observations: Observations,
    controls: Sequence[Any] | None,
    predict: Callable[[GroupNormal, Any], tuple[GroupNormal, Matrix | None]],
    correct: Callable[[GroupNormal, GroupSensor, Vector], _Correction],
    method: str,
) -> GroupFilterResult:
    """Alternate between predictions and corrections.

    References:
        [EQ-FILT-GROUP-001]. No other equation is evaluated.

    """
    seen_all, plan = _plan(model, observations, controls)
    law = model.initial
    filtered, predicted, slopes = [law], [], []
    gaps: list[Mapping[str, Vector]] = []
    spreads: list[Mapping[str, Matrix]] = []
    terms = []
    for seen, control in zip(seen_all, plan, strict=True):
        law, slope = predict(law, control)
        predicted.append(law)
        if slope is not None:
            slopes.append(slope)
        gap: dict[str, Vector] = {}
        spread: dict[str, Matrix] = {}
        total = 0.0
        for name, numbers in seen.items():
            law, gap[name], spread[name], term = correct(
                law, model.sensors[name], numbers
            )
            total += term
        gaps.append(gap)
        spreads.append(spread)
        terms.append(total)
        filtered.append(law)
    return GroupFilterResult(
        tuple(filtered),
        tuple(predicted),
        tuple(gaps),
        tuple(spreads),
        tuple(terms),
        tuple(slopes),
        method,
    )


@_equation("EQ-FILT-GROUP-001")
def _moved(mean: GroupElement, motion: Sequence[Any], frame: str) -> GroupElement:
    """Return the element that a small motion in a frame leads to.

    References:
        [EQ-FILT-GROUP-001]. No other equation is evaluated.

    """
    if frame == "body":
        return mean.plus(motion)
    return mean.group.exp(motion) @ mean


@_equation("EQ-FILT-GROUP-001")
def _shifted(
    mean: GroupElement, frame: str, motion: Vector | None = None
) -> GroupElement:
    """Return an element with dual numbers for the coordinates of the motion.

    References:
        [EQ-FILT-GROUP-001]. No other equation is evaluated.

    """
    units = identity(mean.group.dimension)
    start = motion or (0.0,) * len(units)
    return _moved(
        mean, [Dual(v, row) for v, row in zip(start, units, strict=True)], frame
    )


@_equation("EQ-FILT-GROUP-001")
def _slopes(values: Sequence[Any], count: int) -> Matrix:
    """Return the tangents of dual numbers as rows of a matrix.

    References:
        [EQ-FILT-GROUP-001]. No other equation is evaluated.

    """
    return tuple(
        tuple(float(t) for t in v.tangent)
        if isinstance(v, Dual) and v.tangent
        else (0.0,) * count
        for v in values
    )


@_equation("EQ-FILT-GROUP-001")
def _in_frame(law: GroupNormal, frame: str) -> Matrix:
    """Return the covariance of a law in a frame.

    References:
        [EQ-FILT-GROUP-001]. No other equation is evaluated.

    """
    return law.covariance if frame == "body" else law.base_covariance()


@_equation("EQ-FILT-GROUP-002")
def _carried(
    mean: GroupElement, motion: Vector, covariance: Matrix, frame: str
) -> GroupNormal:
    """Return the law at the new mean whose covariance in the frame is given.

    References:
        [EQ-FILT-GROUP-002]. No other equation is evaluated.

    """
    place = _moved(mean, motion, frame)
    if frame == "base":
        covariance = _turned(place.inverse().adjoint(), covariance)
    return GroupNormal(place, covariance)


@_equation("EQ-FILT-GROUP-002")
def _linear_correction(
    law: GroupNormal, sensor: GroupSensor, seen: Vector, iterations: int
) -> _Correction:
    """Return the law after a reading from one or several linearizations.

    The most likely motion minimizes ``e' P^(-1) e + (y - h)' R^(-1) (y - h)``. With
    ``e = P a`` no inverse of ``P`` is needed. A step that makes the sum larger is
    halved.

    References:
        [EQ-FILT-GROUP-002]. No other equation is evaluated.

    """
    n = law.group.dimension
    covariance = _in_frame(law, sensor.frame)
    noise = sensor.covariance
    weight = inverse_spd(noise) if iterations > 1 else noise
    move: Vector = (0.0,) * n
    force: Vector = (0.0,) * n
    first: tuple[Vector, Matrix] | None = None
    best = math.inf
    for _ in range(iterations):
        values = sensor.reading(_shifted(law.mean, sensor.frame, move))
        slope = _slopes(values, n)
        expected = _numbers(values)
        _same_length(expected, seen)
        gap = tuple(a - b for a, b in zip(seen, expected, strict=True))
        cross = matmul(covariance, transpose(slope))
        total = symmetrize(add(matmul(slope, cross), noise))
        inverse = inverse_spd(total)
        if first is None:
            first = gap, total
            best = quadratic_form(weight, gap)
        whole = tuple(g + s for g, s in zip(gap, matvec(slope, move), strict=True))
        target = matvec(transpose(slope), matvec(inverse, whole))
        if iterations == 1:
            move = matvec(covariance, target)
            break
        share, found = 1.0, False
        while share > 1e-3:
            trial = tuple(
                a + share * (b - a) for a, b in zip(force, target, strict=True)
            )
            motion = matvec(covariance, trial)
            place = _moved(law.mean, motion, sensor.frame)
            numbers = _numbers(sensor.reading(place))
            rest = tuple(a - b for a, b in zip(seen, numbers, strict=True))
            cost = quadratic_form(weight, rest)
            cost += math.fsum(a * b for a, b in zip(trial, motion, strict=True))
            if cost <= best:
                found = True
                break
            share *= 0.5
        if not found:
            break
        small = best - cost <= 1e-14 * (1.0 + best)
        best, force, move = cost, trial, motion
        if small:
            break
    if iterations > 1:
        # The derivative at the new mean, with errors in the frame of the sensor.
        place = _moved(law.mean, move, sensor.frame)
        slope = _slopes(sensor.reading(_shifted(place, sensor.frame)), n)
        cross = matmul(covariance, transpose(slope))
        inverse = inverse_spd(symmetrize(add(matmul(slope, cross), noise)))
    gain = matmul(cross, inverse)
    # Joseph's form keeps the covariance without negative eigenvalues.
    keep = add(identity(n), scale_matrix(matmul(gain, slope), -1.0))
    after = add(_turned(keep, covariance), _turned(gain, noise))
    assert first is not None
    return (
        _carried(law.mean, move, after, sensor.frame),
        *first,
        gaussian_log_density(*first),
    )


@dataclass(frozen=True)
class _SigmaPoints:
    """Points with the mean and the covariance of a normal vector.

    References:
        [EQ-FILT-GROUP-003]. No other equation is evaluated.

    """

    dimension: int
    spread: float
    scale: float = field(init=False)
    outer: float = field(init=False)
    center: float = field(init=False)

    @_equation("EQ-FILT-GROUP-003")
    def __post_init__(self) -> None:
        """Check the arguments.

        References:
            [EQ-FILT-GROUP-003]. No other equation is evaluated.

        """
        object.__setattr__(self, "scale", self.spread * math.sqrt(self.dimension))
        object.__setattr__(self, "outer", 0.5 / self.scale**2)
        # Weight of the center in the covariance, with the usual correction for the
        # fourth moment of a normal law.
        object.__setattr__(self, "center", 4.0 - 1.0 / self.spread**2 - self.spread**2)

    @_equation("EQ-FILT-GROUP-003")
    def motions(self, covariance: Matrix) -> list[Vector]:
        """Return the vectors in opposite pairs, without the center zero.

        References:
            [EQ-FILT-GROUP-003]. No other equation is evaluated.

        """
        root = transpose(cholesky_semidefinite(covariance))
        steps = [tuple(self.scale * v for v in column) for column in root]
        return [s for v in steps for s in (v, tuple(-c for c in v))]

    @_equation("EQ-FILT-GROUP-003")
    def moments(self, values: Sequence[Vector]) -> tuple[Vector, Matrix]:
        """Return mean and covariance; the value of the center is zero.

        References:
            [EQ-FILT-GROUP-003]. No other equation is evaluated.

        """
        shift = tuple(
            self.outer * math.fsum(column) for column in zip(*values, strict=True)
        )
        moved = [tuple(a - b for a, b in zip(v, shift, strict=True)) for v in values]
        return shift, tuple(
            tuple(
                self.outer * math.fsum(v[i] * v[j] for v in moved)
                + self.center * shift[i] * shift[j]
                for j in range(len(shift))
            )
            for i in range(len(shift))
        )

    @_equation("EQ-FILT-GROUP-003")
    def products(self, first: Sequence[Vector], second: Sequence[Vector]) -> Matrix:
        """Return the mean of the products of vectors that sum to zero with others.

        References:
            [EQ-FILT-GROUP-003]. No other equation is evaluated.

        """
        return tuple(
            tuple(
                self.outer
                * math.fsum(a[i] * b[j] for a, b in zip(first, second, strict=True))
                for j in range(len(second[0]))
            )
            for i in range(self.dimension)
        )


@_equation("EQ-FILT-GROUP-005")
def _score(sensor: GroupSensor, seen: Vector, state: GroupElement) -> float:
    """Return the log-density of a reading for a state.

    References:
        [EQ-FILT-GROUP-005]. No other equation is evaluated.

    """
    if sensor.log_density is not None:
        return sensor.log_density(seen, state)
    expected = _numbers(sensor.reading(state))
    gap = tuple(a - b for a, b in zip(seen, expected, strict=True))
    return gaussian_log_density(gap, sensor.covariance)


@_equation("EQ-FILT-GROUP-001")
def _numbers(values: Sequence[Any]) -> Vector:
    """Return the numbers of a sensor as floats.

    References:
        [EQ-FILT-GROUP-001]. No other equation is evaluated.

    """
    return tuple(float(v.value if isinstance(v, Dual) else v) for v in values)


@_equation("EQ-FILT-GROUP-001")
def _same_length(expected: Sequence[Any], seen: Sequence[Any]) -> None:
    """Refuse a reading whose length differs from that of the model.

    References:
        [EQ-FILT-GROUP-001]. No other equation is evaluated.

    """
    if len(expected) != len(seen):
        raise ValueError("the reading of the model has another length")


@_equation("EQ-FILT-GROUP-001")
def _turned(matrix: Matrix, covariance: Matrix) -> Matrix:
    """Return ``A C A'``.

    References:
        [EQ-FILT-GROUP-001]. No other equation is evaluated.

    """
    return symmetrize(matmul(matmul(matrix, covariance), transpose(matrix)))


@_equation("EQ-FILT-GROUP-002")
def _cleaned(covariance: Matrix) -> Matrix:
    """Return a covariance without the negative eigenvalues that rounding can leave.

    References:
        [EQ-FILT-GROUP-002]. No other equation is evaluated.

    """
    n = len(covariance)
    try:
        cholesky_semidefinite(covariance)
    except ValueError:
        size = max(abs(covariance[i][i]) for i in range(n))
        return add(covariance, scale_matrix(identity(n), 1e-14 * size))
    return covariance


@_equation("EQ-FILT-GROUP-005")
def _summary(
    cloud: Sequence[GroupElement], weights: Sequence[float], near: GroupNormal
) -> GroupNormal:
    """Return the law with the intrinsic mean and covariance of weighted elements.

    References:
        [EQ-FILT-GROUP-005]. No other equation is evaluated.

    """
    found = intrinsic_mean(cloud, weights, start=near.mean, tolerance=1e-10)
    return GroupNormal(found.element, found.covariance)
