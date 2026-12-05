"""Benchmark problem registry with known reference answers.

Each :class:`Problem` builds a *fresh* instance per run (so the model's
evaluation counter starts at zero) and supplies reference values from
:mod:`benchmarks.references`, which never imports uncertis. The calibration
problem regenerates its data from the seed, so its references depend on the
seed; so do the inverse-problem noise and the tracking data of the
assimilation category. Problems without a probabilistic model (inverse and
assimilation) count their cost on a :class:`CostCounter` instead.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from benchmarks import references as ref
from uncertis.engineering.reliability import ModelLimitState
from uncertis.inverse import (
    CalibrationProblem,
    Experiment,
    NoiseModel,
    backward_heat_problem,
    correlated_gaussian_benchmark,
    deconvolution_benchmark,
    elliptic_benchmark,
    exponential_decay_benchmark,
    heat_initial_condition_benchmark,
    masked_tomography_benchmark,
    second_derivative_problem,
    squared_map_benchmark,
)
from uncertis.inverse.filtering import (
    LinearGaussianStateSpace,
    lorenz96,
    lorenz96_rhs,
    simulate,
)
from uncertis.numerics import integrate_fixed_step
from uncertis.stats.distributions import LogNormal, Normal, Uniform
from uncertis.uq import QuantityOfInterest
from uncertis.uq.modeling import (
    JointInput,
    ProbabilisticModel,
    RandomInput,
    oscillator_model,
)

CATEGORIES = (
    "reliability",
    "sensitivity",
    "propagation",
    "calibration",
    "inverse",
    "assimilation",
)

#: Large seeded Monte Carlo run of the four-branch system, executed once with
#: ``references.four_branch_monte_carlo(10_000_000, 20261012)`` (20.9 s). It is
#: an independent check of the quadrature reference, not the reference itself.
FOUR_BRANCH_MC = {
    "samples": 10_000_000,
    "seed": 20261012,
    "probability": 0.0044378,
    "standard_error": 2.101929097557765e-05,
}

#: Load of the rare oscillator variant, ``F1 ~ N(0.6, 0.2)``.
OSCILLATOR_RARE_LOAD = (0.6, 0.2)
#: FORM design point of that variant in standard-normal space (order m, c1,
#: c2, r, F1, t1; ``beta = 3.234``, 182 calls of ``uncertis.engineering.reliability.
#: form_hlrf``), used only as the centre of the reference importance density.
OSCILLATOR_RARE_CENTER = (-0.2631, -0.6894, -0.0689, -1.4358, 2.3139, 1.5787)
#: Importance-sampling reference of the rare oscillator, executed once with
#: ``references.oscillator_importance_sampling(5_000_000, 20261119, 0.6, 0.2,
#: OSCILLATOR_RARE_CENTER)``. The estimator is unbiased for any centre, so the
#: design point found by uncertis cannot bias it.
OSCILLATOR_RARE_IS = {
    "samples": 5_000_000,
    "seed": 20261119,
    "probability": 0.0005455360314258797,
    "standard_error": 4.832765009525669e-07,
}


@dataclass(frozen=True)
class Reference:
    """Known answer for one quantity.

    Args:
        value: Reference value.
        scale: Optional error scale; the report divides the absolute error by
            it (the exact posterior standard deviation for calibration means).

    """

    value: float
    scale: float | None = None


@dataclass
class CostCounter:
    """Evaluation counter of a problem without a probabilistic model.

    The adapter adds what its method spent: candidate regularization
    parameters for the inverse problems, member forecasts (members times
    cycles) for the ensemble filters.

    Args:
        evaluations: Count so far.

    """

    evaluations: int = 0


@dataclass(frozen=True)
class Instance:
    """One freshly built problem instance.

    Args:
        model: Probabilistic model (or :class:`CostCounter`) whose counter
            measures evaluations.
        payload: Category-specific objects (limit state, calibration problem,
            quantity names, ...).

    """

    model: ProbabilisticModel | CostCounter
    payload: Mapping[str, Any] = field(default_factory=dict)

    def __getitem__(self, key: str) -> Any:
        """Return one payload entry."""
        return self.payload[key]


@dataclass(frozen=True)
class Problem:
    """A benchmark problem.

    Args:
        key: Short identifier used on the command line and in results.
        category: One of :data:`CATEGORIES`.
        title: Human-readable name.
        description: One-sentence statement of the problem.
        reference_note: How the reference values were obtained.
        build: ``seed -> Instance`` with a fresh model.
        references: ``seed -> {quantity: Reference}``.
        error_kinds: Per quantity group, ``"relative"``, ``"absolute"``, or
            ``"scaled"`` (absolute error divided by :attr:`Reference.scale`).
        tags: Free labels used by method applicability rules.
        dimension: Number of random inputs.
        full_only: Run only in full mode; quick mode omits the problem (and
            says so) because even one seed of it costs too much for CI.

    """

    key: str
    category: str
    title: str
    description: str
    reference_note: str
    build: Callable[[int], Instance]
    references: Callable[[int], Mapping[str, Reference]]
    error_kinds: Mapping[str, str]
    tags: frozenset[str] = frozenset()
    dimension: int = 0
    full_only: bool = False


def quantity_group(quantity: str) -> str:
    """Return the group of a quantity name, the part before ``[``."""
    return quantity.split("[", 1)[0]


def _constant(values: Mapping[str, float]) -> Callable[[int], Mapping[str, Reference]]:
    """Return a seed-independent reference function."""
    frozen = {name: Reference(value) for name, value in values.items()}

    def lookup(seed: int) -> Mapping[str, Reference]:
        """Return the constant references (the seed is ignored)."""
        del seed
        return frozen

    return lookup


def _standard_inputs(dimension: int) -> JointInput:
    """Return independent standard normal inputs ``u1..ud``."""
    return JointInput.independent(
        *(RandomInput(f"u{i + 1}", Normal(0.0, 1.0)) for i in range(dimension))
    )


def _standard_state(
    function: Callable[[Sequence[float]], float], dimension: int, label: str
) -> Instance:
    """Wrap ``G(u)`` on standard normal inputs as a ``G <= 0`` limit state."""
    names = tuple(f"u{i + 1}" for i in range(dimension))

    def response(p: Mapping[str, float]) -> dict[str, float]:
        """Evaluate the limit-state function from named inputs."""
        return {"g": function(tuple(p[name] for name in names))}

    model = ProbabilisticModel(
        _standard_inputs(dimension),
        response,
        (QuantityOfInterest("g", "limit-state margin"),),
        name=label,
    )
    return Instance(model, {"limit_state": ModelLimitState(model, "g", 0.0, "below")})


# ---------------------------------------------------------------------------
# Reliability
# ---------------------------------------------------------------------------


def _linear(beta: float, dimension: int) -> Callable[[int], Instance]:
    """Return a builder of ``G = beta - sum(u) / sqrt(d)``."""
    root = math.sqrt(dimension)

    def build(seed: int) -> Instance:
        """Build the hyperplane limit state."""
        del seed
        return _standard_state(
            lambda u: beta - math.fsum(u) / root, dimension, f"linear-{dimension}d"
        )

    return build


PARABOLIC_BETA, PARABOLIC_CURVATURE = 3.0, 0.5


def _build_parabolic(seed: int) -> Instance:
    """Build ``G = beta + kappa u1^2 / 2 - u2``."""
    del seed
    return _standard_state(
        lambda u: PARABOLIC_BETA + 0.5 * PARABOLIC_CURVATURE * u[0] ** 2 - u[1],
        2,
        "parabolic",
    )


def _four_branch(k: float) -> Callable[[int], Instance]:
    """Return a builder of the four-branch system with outer offset ``k``."""
    offset = k / ref.SQRT2

    def build(seed: int) -> Instance:
        """Build the system with the minimum and each branch as QoIs."""
        del seed

        def response(p: Mapping[str, float]) -> dict[str, float]:
            """Evaluate the system margin and the four branch margins."""
            x1, x2 = p["u1"], p["u2"]
            s = 0.1 * (x1 - x2) ** 2
            branches = (
                3.0 + s - (x1 + x2) / ref.SQRT2,
                3.0 + s + (x1 + x2) / ref.SQRT2,
                (x1 - x2) + offset,
                (x2 - x1) + offset,
            )
            out = {"g": min(branches)}
            out.update({f"g{i + 1}": value for i, value in enumerate(branches)})
            return out

        quantities = (QuantityOfInterest("g", "system margin"),) + tuple(
            QuantityOfInterest(f"g{i}", f"branch {i} margin") for i in range(1, 5)
        )
        model = ProbabilisticModel(
            _standard_inputs(2), response, quantities, "four-branch"
        )
        components = tuple(
            ModelLimitState(model, f"g{i}", 0.0, "below") for i in range(1, 5)
        )
        return Instance(
            model,
            {
                "limit_state": ModelLimitState(model, "g", 0.0, "below"),
                "components": components,
            },
        )

    return build


_build_four_branch = _four_branch(6.0)


def _build_oscillator(seed: int) -> Instance:
    """Build the six-input oscillator with the rare load ``F1 ~ N(0.6, 0.2)``."""
    del seed
    model = oscillator_model(*OSCILLATOR_RARE_LOAD)
    return Instance(model, {"limit_state": ModelLimitState(model, "g", 0.0, "below")})


LN_CAPACITY = (math.log(15.0), 0.15)
LN_DEMAND = (math.log(6.0), 0.25)


def _build_lognormal(seed: int) -> Instance:
    """Build ``g = R - S`` with independent lognormal capacity and demand."""
    del seed
    inputs = JointInput.independent(
        RandomInput("R", LogNormal(*LN_CAPACITY), "capacity"),
        RandomInput("S", LogNormal(*LN_DEMAND), "demand"),
    )
    model = ProbabilisticModel(
        inputs,
        lambda p: {"margin": p["R"] - p["S"]},
        (QuantityOfInterest("margin", "capacity minus demand"),),
        name="lognormal-rs",
    )
    return Instance(
        model, {"limit_state": ModelLimitState(model, "margin", 0.0, "below")}
    )


# ---------------------------------------------------------------------------
# Sensitivity and propagation
# ---------------------------------------------------------------------------

ISHIGAMI_A, ISHIGAMI_B = 7.0, 0.1
G_COEFFICIENTS = (0.0, 1.0, 4.5, 9.0, 99.0, 99.0)
EXPONENTIAL_RATES = (0.2, 0.4, 0.6, 0.8, 1.0)
SHAPLEY_COEFFICIENTS = (1.0, 1.0, 1.0)
SHAPLEY_SDS = (1.0, 1.0, 2.0)
SHAPLEY_CORRELATION = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.9), (0.0, 0.9, 1.0))


def _build_ishigami(seed: int) -> Instance:
    """Build the Ishigami model on ``U(-pi, pi)^3``."""
    del seed
    inputs = JointInput.independent(
        *(RandomInput(f"x{i}", Uniform(-math.pi, math.pi)) for i in (1, 2, 3))
    )
    model = ProbabilisticModel(
        inputs,
        lambda p: {"y": ref.ishigami((p["x1"], p["x2"], p["x3"]))},
        (QuantityOfInterest("y", "Ishigami output"),),
        name="ishigami",
    )
    return Instance(model, {"quantity": "y", "names": ("x1", "x2", "x3")})


def _build_g_function(seed: int) -> Instance:
    """Build the Sobol G-function on ``U(0, 1)^6``."""
    del seed
    names = tuple(f"x{i + 1}" for i in range(len(G_COEFFICIENTS)))
    inputs = JointInput.independent(
        *(RandomInput(name, Uniform(0.0, 1.0)) for name in names)
    )
    model = ProbabilisticModel(
        inputs,
        lambda p: {"y": ref.g_function([p[n] for n in names], G_COEFFICIENTS)},
        (QuantityOfInterest("y", "G-function output"),),
        name="g-function",
    )
    return Instance(model, {"quantity": "y", "names": names})


def _build_correlated_linear(seed: int) -> Instance:
    """Build ``Y = X1 + X2 + X3`` with Gaussian inputs, corr(X2, X3) = 0.9."""
    del seed
    names = ("x1", "x2", "x3")
    inputs = JointInput(
        tuple(
            RandomInput(name, Normal(0.0, sd))
            for name, sd in zip(names, SHAPLEY_SDS, strict=True)
        ),
        SHAPLEY_CORRELATION,
    )
    model = ProbabilisticModel(
        inputs,
        lambda p: {
            "y": math.fsum(
                b * p[n] for b, n in zip(SHAPLEY_COEFFICIENTS, names, strict=True)
            )
        },
        (QuantityOfInterest("y", "linear output"),),
        name="correlated-linear",
    )
    return Instance(model, {"quantity": "y", "names": names})


def _build_exponential(seed: int) -> Instance:
    """Build ``f(x) = exp(sum c_i x_i)`` on ``U(0, 1)^5``."""
    del seed
    names = tuple(f"x{i + 1}" for i in range(len(EXPONENTIAL_RATES)))
    inputs = JointInput.independent(
        *(RandomInput(name, Uniform(0.0, 1.0)) for name in names)
    )
    model = ProbabilisticModel(
        inputs,
        lambda p: {
            "f": math.exp(
                math.fsum(
                    c * p[n] for c, n in zip(EXPONENTIAL_RATES, names, strict=True)
                )
            )
        },
        (QuantityOfInterest("f", "smooth integrand"),),
        name="exponential-5d",
    )
    return Instance(model, {"quantity": "f", "names": names})


def shapley_covariance() -> tuple[tuple[float, ...], ...]:
    """Return the covariance of the correlated linear model's inputs."""
    return tuple(
        tuple(
            SHAPLEY_CORRELATION[i][j] * SHAPLEY_SDS[i] * SHAPLEY_SDS[j]
            for j in range(3)
        )
        for i in range(3)
    )


def ishigami_shapley() -> tuple[float, float, float]:
    """Return exact Shapley effects of Ishigami (independent inputs).

    For independent inputs ``Sh_i = sum_{u containing i} V_u / (|u| V)``; the
    only interaction is ``V13``, shared equally by ``x1`` and ``x3``.
    """
    first, total = ref.ishigami_indices(ISHIGAMI_A, ISHIGAMI_B)
    interaction = total[2]
    return first[0] + 0.5 * interaction, first[1], 0.5 * interaction


def _index_references(
    names: Sequence[str],
    first: Sequence[float],
    total: Sequence[float],
    shapley: Sequence[float] | None = None,
) -> dict[str, float]:
    """Return ``S1[x]``, ``ST[x]`` (and ``Sh[x]``) reference entries."""
    values: dict[str, float] = {}
    for name, s1, st in zip(names, first, total, strict=True):
        values[f"S1[{name}]"] = s1
        values[f"ST[{name}]"] = st
    if shapley is not None:
        for name, sh in zip(names, shapley, strict=True):
            values[f"Sh[{name}]"] = sh
    return values


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------

CAL_CONDITIONS = tuple(2.0 * i / 7.0 for i in range(8))
CAL_NOISE_SD = 0.5
CAL_PRIOR_SD = 1.0


def calibration_data(seed: int) -> tuple[tuple[float, float], tuple[float, ...]]:
    """Return the true ``(a, b)`` drawn from the prior and noisy observations."""
    generator = random.Random(1_000_003 * seed + 17)
    truth = (generator.gauss(0.0, CAL_PRIOR_SD), generator.gauss(0.0, CAL_PRIOR_SD))
    observations = tuple(
        truth[0] + truth[1] * t + generator.gauss(0.0, CAL_NOISE_SD)
        for t in CAL_CONDITIONS
    )
    return truth, observations


def _build_calibration(seed: int) -> Instance:
    """Build the linear-Gaussian calibration problem for one data set."""
    truth, observations = calibration_data(seed)
    inputs = JointInput.independent(
        RandomInput("a", Normal(0.0, CAL_PRIOR_SD), "intercept"),
        RandomInput("b", Normal(0.0, CAL_PRIOR_SD), "slope"),
    )
    model = ProbabilisticModel(
        inputs,
        lambda p: {"y": p["a"] + p["b"] * p["t"]},
        (QuantityOfInterest("y", "observed response"),),
        name="linear-calibration",
        fixed={"t": 0.0},
    )
    problem = CalibrationProblem(
        model,
        tuple(
            Experiment({"y": y}, {"t": t})
            for y, t in zip(observations, CAL_CONDITIONS, strict=True)
        ),
        (NoiseModel("y", standard_deviation=CAL_NOISE_SD),),
    )
    return Instance(model, {"problem": problem, "truth": truth, "names": ("a", "b")})


def _calibration_references(seed: int) -> Mapping[str, Reference]:
    """Return exact posterior means and sds and the true parameters."""
    truth, observations = calibration_data(seed)
    mean, cov = ref.linear_gaussian_posterior(
        CAL_CONDITIONS, observations, CAL_NOISE_SD, CAL_PRIOR_SD
    )
    sds = (math.sqrt(cov[0][0]), math.sqrt(cov[1][1]))
    values: dict[str, Reference] = {}
    for i, name in enumerate(("a", "b")):
        values[f"mean[{name}]"] = Reference(mean[i], sds[i])
        values[f"sd[{name}]"] = Reference(sds[i])
        values[f"theta[{name}]"] = Reference(truth[i], sds[i])
    return values


# ---------------------------------------------------------------------------
# Inverse problems
# ---------------------------------------------------------------------------

INV_SIZE = 32
INV_NOISE_FRACTION = 0.01
_INV_BUILDERS = {
    "heat": (lambda: backward_heat_problem(INV_SIZE, time=0.005), 11),
    "deriv2": (lambda: second_derivative_problem(INV_SIZE), 13),
}


def inverse_data(name: str, seed: int) -> tuple[Any, tuple[float, ...], float]:
    """Return a test problem, its noisy data, and the realized noise norm.

    White noise with standard deviation 1 % of the root-mean-square of the
    exact data, drawn from ``random.Random`` seeded by ``seed`` and the
    problem.
    """
    build, offset = _INV_BUILDERS[name]
    problem = build()
    exact = problem.exact_data
    scale = INV_NOISE_FRACTION * math.sqrt(math.fsum(b * b for b in exact) / len(exact))
    generator = random.Random(3_000_017 * seed + offset)
    noise = [generator.gauss(0.0, scale) for _ in exact]
    data = tuple(b + e for b, e in zip(exact, noise, strict=True))
    return problem, data, math.sqrt(math.fsum(e * e for e in noise))


def _inverse(
    name: str, exact: Callable[[int], tuple[float, ...]]
) -> Callable[[int], Instance]:
    """Return the builder of one Tikhonov benchmark instance."""

    def build(seed: int) -> Instance:
        """Build the problem, its noisy data, and the independent exact solution."""
        problem, data, noise_norm = inverse_data(name, seed)
        return Instance(
            CostCounter(),
            {
                "problem": problem,
                "data": data,
                "noise_norm": noise_norm,
                "exact": exact(INV_SIZE),
            },
        )

    return build


#: Matrix-free deblurring (catalog case L04): coarse size and refinement of
#: the independent fine grid that generates the data (no inverse crime).
DEBLUR_SIZE = 64
DEBLUR_REFINEMENT = 2
#: Correlated-Gaussian posterior (catalog case L06): unknowns, observations,
#: and the prior and noise parameters, passed explicitly so the independent
#: reference in :mod:`benchmarks.references` uses the same model.
GAUSSIAN_SIZE = 16
GAUSSIAN_OBSERVATIONS = 8
GAUSSIAN_LENGTH_SCALE = 0.2
GAUSSIAN_PRIOR_VARIANCE = 1.0
GAUSSIAN_NOISE_LEVEL = 0.05

#: Tomography prototype (catalog case L07b): pixels per side, angles and rays
#: per angle; data are analytic line integrals of the discs (no inverse crime).
#: At 1 % noise the pixel-model error is about 10 times the noise norm and no
#: discrepancy target is attainable (measured with seed 1: LSQR ran to its cap,
#: relative error 6.4); at 5 % it is about 2 times the noise norm.
TOMOGRAPHY_SIZE = 12
TOMOGRAPHY_ANGLES = 12
TOMOGRAPHY_NOISE = 0.05
#: Exponential decay (catalog case N01): observation count and true values.
DECAY_COUNT = 12
DECAY_AMPLITUDE = 2.0
DECAY_RATE = 1.0


def _build_tomography(seed: int) -> Instance:
    """Build the tomography case; its exact pixel averages come from references."""
    case = masked_tomography_benchmark(
        TOMOGRAPHY_SIZE,
        TOMOGRAPHY_ANGLES,
        rays_per_angle=TOMOGRAPHY_SIZE,
        analytic=True,
        relative_noise=TOMOGRAPHY_NOISE,
        seed=seed,
    )
    return Instance(
        CostCounter(),
        {
            "case": case,
            "data": case.data,
            "noise_norm": math.sqrt(len(case.data)),
            "exact": ref.disc_phantom_cell_averages(TOMOGRAPHY_SIZE),
        },
    )


def _build_decay(seed: int) -> Instance:
    """Build the decay case; the reference is the independent least-squares fit."""
    case = exponential_decay_benchmark(
        amplitude=DECAY_AMPLITUDE, rate=DECAY_RATE, count=DECAY_COUNT, seed=seed
    )
    times = [3.0 / DECAY_RATE * i / (DECAY_COUNT - 1) for i in range(DECAY_COUNT)]
    exact = ref.exponential_decay_least_squares(times, case.data)
    return Instance(
        CostCounter(),
        {"case": case, "data": case.data, "truth": case.truth, "exact": exact},
    )


#: Squared map (catalog N02), elliptic log-conductivity (P01) and heat initial
#: condition (P02): sizes and data refinements (P01 and P02 generate their
#: data on a finer mesh or with finer time steps: no inverse crime).
SQUARED_DIMENSION = 4
ELLIPTIC_CELLS = 16
ELLIPTIC_SENSORS = 8
ELLIPTIC_REFINEMENT = 2
HEAT_CELLS = 24
HEAT_STEP_REFINEMENT = 4


def _build_squared(seed: int) -> Instance:
    """Build the squared-map case; the reference is the magnitude fit."""
    case = squared_map_benchmark(SQUARED_DIMENSION, seed=seed)
    return Instance(
        CostCounter(),
        {
            "case": case,
            "data": case.data,
            "exact": ref.squared_map_least_squares(case.data),
        },
    )


def _build_elliptic(seed: int) -> Instance:
    """Build the elliptic case; the reference is the exact cell average."""
    case = elliptic_benchmark(
        ELLIPTIC_CELLS, ELLIPTIC_SENSORS, refinement=ELLIPTIC_REFINEMENT, seed=seed
    )
    return Instance(
        CostCounter(),
        {
            "case": case,
            "data": case.data,
            "exact": ref.log_conductivity_cell_averages(ELLIPTIC_CELLS),
        },
    )


def _build_heat_initial(seed: int) -> Instance:
    """Build the heat initial-condition case; the reference is the profile."""
    case = heat_initial_condition_benchmark(
        HEAT_CELLS, step_refinement=HEAT_STEP_REFINEMENT, seed=seed
    )
    return Instance(
        CostCounter(),
        {
            "case": case,
            "data": case.data,
            "noise_norm": math.sqrt(len(case.data)),
            "exact": ref.heat_initial_profile(HEAT_CELLS),
        },
    )


def _build_deblur(seed: int) -> Instance:
    """Build the deblurring case; the truth comes from :mod:`benchmarks.references`."""
    case = deconvolution_benchmark(DEBLUR_SIZE, refinement=DEBLUR_REFINEMENT, seed=seed)
    return Instance(
        CostCounter(),
        {
            "case": case,
            "data": case.data,
            "noise_norm": case.realized_noise_norm / case.noise_level,
            "exact": ref.deblur_truth(DEBLUR_SIZE, DEBLUR_REFINEMENT),
        },
    )


def _build_gaussian(seed: int) -> Instance:
    """Build the Gaussian case; its exact mean comes from ``benchmarks.references``."""
    case = correlated_gaussian_benchmark(
        GAUSSIAN_SIZE,
        GAUSSIAN_OBSERVATIONS,
        length_scale=GAUSSIAN_LENGTH_SCALE,
        prior_variance=GAUSSIAN_PRIOR_VARIANCE,
        noise_level=GAUSSIAN_NOISE_LEVEL,
        seed=seed,
    )
    exact = ref.correlated_gaussian_posterior_mean(
        case.data,
        GAUSSIAN_SIZE,
        GAUSSIAN_OBSERVATIONS,
        GAUSSIAN_LENGTH_SCALE,
        GAUSSIAN_PRIOR_VARIANCE,
        GAUSSIAN_NOISE_LEVEL,
    )
    return Instance(
        CostCounter(),
        {"case": case, "data": case.data, "truth": case.truth, "exact": exact},
    )


# ---------------------------------------------------------------------------
# Data assimilation
# ---------------------------------------------------------------------------

TRACK_STEPS = 20
TRACK_Q = 0.05
TRACK_R = 1.0
TRACK_F = ((1.0, 1.0), (0.0, 1.0))
TRACK_Q_MATRIX = ((TRACK_Q / 3.0, TRACK_Q / 2.0), (TRACK_Q / 2.0, TRACK_Q))
TRACK_M0 = (0.0, 1.0)
TRACK_P0 = ((1.0, 0.0), (0.0, 0.5))


def tracking_model() -> LinearGaussianStateSpace:
    """Return the constant-velocity model observed through its position."""
    return LinearGaussianStateSpace(
        TRACK_F, TRACK_Q_MATRIX, ((1.0, 0.0),), ((TRACK_R,),), TRACK_M0, TRACK_P0
    )


def tracking_data(seed: int) -> tuple[float, ...]:
    """Simulate the tracking observations with ``random.Random`` (no uncertis)."""
    generator = random.Random(2_000_003 * seed + 29)
    x0 = TRACK_M0[0] + math.sqrt(TRACK_P0[0][0]) * generator.gauss(0.0, 1.0)
    x1 = TRACK_M0[1] + math.sqrt(TRACK_P0[1][1]) * generator.gauss(0.0, 1.0)
    # Cholesky factor of Q = q [[1/3, 1/2], [1/2, 1]].
    l00 = math.sqrt(TRACK_Q_MATRIX[0][0])
    l10 = TRACK_Q_MATRIX[1][0] / l00
    l11 = math.sqrt(TRACK_Q_MATRIX[1][1] - l10 * l10)
    observations = []
    for _ in range(TRACK_STEPS):
        z0, z1 = generator.gauss(0.0, 1.0), generator.gauss(0.0, 1.0)
        x0, x1 = x0 + x1 + l00 * z0, x1 + l10 * z0 + l11 * z1
        observations.append(x0 + math.sqrt(TRACK_R) * generator.gauss(0.0, 1.0))
    return tuple(observations)


def _build_tracking(seed: int) -> Instance:
    """Build the tracking problem for one data set."""
    return Instance(
        CostCounter(),
        {"state_space": tracking_model(), "observations": tracking_data(seed)},
    )


def _tracking_references(seed: int) -> Mapping[str, Reference]:
    """Return the exact final Kalman mean and standard deviations."""
    mean, covariance = ref.kalman_filter_2d(
        TRACK_F, TRACK_Q_MATRIX, TRACK_R, TRACK_M0, TRACK_P0, tracking_data(seed)
    )
    values: dict[str, Reference] = {}
    for i, name in enumerate(("pos", "vel")):
        sd = math.sqrt(covariance[i][i])
        values[f"mean[{name}]"] = Reference(mean[i], sd)
        values[f"sd[{name}]"] = Reference(sd)
    return values


L96_DIMENSION = 40
L96_CYCLES = 40
L96_BURN = 15


def _lorenz96_spun_up() -> tuple[float, ...]:
    """Return the Lorenz-96 state after 400 steps from ``x_i = 8, x_0 = 8.01``."""
    start = tuple(8.0 + (0.01 if i == 0 else 0.0) for i in range(L96_DIMENSION))
    return integrate_fixed_step(
        lorenz96_rhs, 0.0, start, step=0.05, steps=400
    ).final_state


def _build_lorenz96(seed: int) -> Instance:
    """Build one Lorenz-96 twin experiment (truth simulated from ``seed``)."""
    model = lorenz96(initial_mean=_lorenz96_spun_up())
    truth = simulate(model, L96_CYCLES, seed=seed)
    return Instance(CostCounter(), {"state_space": model, "truth": truth})


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


def registry() -> tuple[Problem, ...]:
    """Return every benchmark problem in report order."""
    ishigami_mean, ishigami_variance = ref.ishigami_moments(ISHIGAMI_A, ISHIGAMI_B)
    ishigami_first, ishigami_total = ref.ishigami_indices(ISHIGAMI_A, ISHIGAMI_B)
    g_first, g_total = ref.g_function_indices(G_COEFFICIENTS)
    exp_mean, exp_variance = ref.exponential_integral(EXPONENTIAL_RATES)
    shapley = ref.linear_gaussian_shapley_reference(
        SHAPLEY_COEFFICIENTS, shapley_covariance()
    )
    pf = {"Pf": "relative"}
    return (
        Problem(
            "linear-2d",
            "reliability",
            "Linear limit state, d = 2",
            "G = 3 - (u1 + u2)/sqrt 2 in standard normal space.",
            "Exact: P_f = Phi(-3).",
            _linear(3.0, 2),
            _constant({"Pf": ref.linear_failure_probability(3.0)}),
            pf,
            frozenset({"linear"}),
            2,
        ),
        Problem(
            "linear-10d",
            "reliability",
            "Linear limit state, d = 10",
            "G = 3.5 - sum(u)/sqrt 10 in standard normal space.",
            "Exact: P_f = Phi(-3.5).",
            _linear(3.5, 10),
            _constant({"Pf": ref.linear_failure_probability(3.5)}),
            pf,
            frozenset({"linear", "high-dimensional"}),
            10,
        ),
        Problem(
            "linear-100d",
            "reliability",
            "Linear limit state, d = 100",
            "G = 3.5 - sum(u)/sqrt 100 in standard normal space (full mode only).",
            "Exact: P_f = Phi(-3.5).",
            _linear(3.5, 100),
            _constant({"Pf": ref.linear_failure_probability(3.5)}),
            pf,
            frozenset({"linear", "high-dimensional"}),
            100,
            full_only=True,
        ),
        Problem(
            "parabolic",
            "reliability",
            "Parabolic limit state",
            "G = 3 + 0.25 u1^2 - u2 (beta = 3, curvature 0.5).",
            "1-D quadrature E[Phi(-(3 + 0.25 Z^2))], Simpson, 4000 panels on "
            "[-12, 12]; identical to 16 digits with 8000 panels.",
            _build_parabolic,
            _constant(
                {
                    "Pf": ref.parabolic_failure_probability(
                        PARABOLIC_BETA, PARABOLIC_CURVATURE
                    )
                }
            ),
            pf,
            frozenset({"curved"}),
            2,
        ),
        Problem(
            "four-branch",
            "reliability",
            "Four-branch series system",
            "min of four branches (Echard et al. 2011, k = 6); two design "
            "points on each axis pair.",
            "1-D quadrature in rotated coordinates (Simpson, 4000 panels); "
            "confirmed by a seeded crude Monte Carlo run of 10^7 samples: "
            f"{FOUR_BRANCH_MC['probability']:.5e} +/- "
            f"{FOUR_BRANCH_MC['standard_error']:.2e} (z = -0.93).",
            _build_four_branch,
            _constant({"Pf": ref.four_branch_failure_probability()}),
            pf,
            frozenset({"system", "multimodal"}),
            2,
        ),
        Problem(
            "four-branch-k7",
            "reliability",
            "Four-branch system, k = 7",
            "min of four branches with the outer offset k = 7 (Waarts 2000); "
            "design points at distance 3 (two) and 3.5 (two).",
            "1-D quadrature in rotated coordinates (Simpson, 4000 panels); "
            "crude Monte Carlo with 2 x 10^8 draws gives 2.2245e-3 +/- 3.3e-6 "
            "(uncertis.uq.modeling.FOUR_BRANCH_REFERENCE_PROBABILITY).",
            _four_branch(7.0),
            _constant({"Pf": ref.four_branch_failure_probability(7.0)}),
            pf,
            frozenset({"multimodal"}),
            2,
        ),
        Problem(
            "lognormal-rs",
            "reliability",
            "Lognormal capacity-demand",
            "g = R - S, ln R ~ N(ln 15, 0.15^2), ln S ~ N(ln 6, 0.25^2).",
            "Exact: P_f = Phi(-ln(15/6) / sqrt(0.15^2 + 0.25^2)).",
            _build_lognormal,
            _constant(
                {"Pf": ref.lognormal_failure_probability(*LN_CAPACITY, *LN_DEMAND)}
            ),
            pf,
            frozenset({"non-normal"}),
            2,
        ),
        Problem(
            "oscillator-rare",
            "reliability",
            "Non-linear oscillator, F1 ~ N(0.6, 0.2)",
            "g = 3 r - |2 F1 / (m w0^2) sin(w0 t1 / 2)|, six independent normal "
            "inputs, rare load variant (Echard et al. 2013).",
            "Design-point importance sampling with "
            f"{OSCILLATOR_RARE_IS['samples']:,} samples (seed "
            f"{OSCILLATOR_RARE_IS['seed']}, standard-library code): "
            f"{OSCILLATOR_RARE_IS['probability']:.4e} +/- "
            f"{OSCILLATOR_RARE_IS['standard_error']:.1e}.",
            _build_oscillator,
            _constant({"Pf": OSCILLATOR_RARE_IS["probability"]}),
            pf,
            frozenset({"rare"}),
            6,
        ),
        Problem(
            "ishigami-indices",
            "sensitivity",
            "Ishigami Sobol and Shapley indices",
            "Ishigami function (a = 7, b = 0.1) on U(-pi, pi)^3.",
            "Analytic variance decomposition (V1, V2, V13); Shapley effects "
            "split V13 equally between x1 and x3.",
            _build_ishigami,
            _constant(
                _index_references(
                    ("x1", "x2", "x3"),
                    ishigami_first,
                    ishigami_total,
                    ishigami_shapley(),
                )
            ),
            {"S1": "absolute", "ST": "absolute", "Sh": "absolute"},
            frozenset({"independent", "smooth", "uniform"}),
            3,
        ),
        Problem(
            "g-function",
            "sensitivity",
            "Sobol G-function, d = 6",
            "prod (|4 x_i - 2| + a_i)/(1 + a_i), a = (0, 1, 4.5, 9, 99, 99).",
            "Analytic: V_i = 1/(3 (1 + a_i)^2).",
            _build_g_function,
            _constant(
                _index_references(
                    tuple(f"x{i + 1}" for i in range(6)), g_first, g_total
                )
            ),
            {"S1": "absolute", "ST": "absolute"},
            frozenset({"independent", "non-smooth", "uniform"}),
            6,
        ),
        Problem(
            "correlated-linear",
            "sensitivity",
            "Linear model, correlated Gaussian inputs",
            "Y = X1 + X2 + X3, sd = (1, 1, 2), corr(X2, X3) = 0.9.",
            "Closed-form Shapley effects s_J' Sigma_JJ^-1 s_J (independent "
            "implementation; equals uncertis's linear_gaussian_shapley).",
            _build_correlated_linear,
            _constant({f"Sh[x{i + 1}]": value for i, value in enumerate(shapley)}),
            {"Sh": "absolute"},
            frozenset({"correlated"}),
            3,
        ),
        Problem(
            "ishigami-moments",
            "propagation",
            "Ishigami mean and variance",
            "Mean and variance of the Ishigami output on U(-pi, pi)^3.",
            "Analytic: mean a/2, variance a^2/8 + b pi^4/5 + b^2 pi^8/18 + 1/2.",
            _build_ishigami,
            _constant({"mean": ishigami_mean, "variance": ishigami_variance}),
            {"mean": "relative", "variance": "relative"},
            frozenset({"uniform"}),
            3,
        ),
        Problem(
            "exponential-5d",
            "propagation",
            "Smooth 5-D integrand",
            "E[exp(sum c_i X_i)], X ~ U(0, 1)^5, c = (0.2, 0.4, 0.6, 0.8, 1.0).",
            "Analytic: prod (e^c - 1)/c; variance from prod (e^2c - 1)/(2c).",
            _build_exponential,
            _constant({"mean": exp_mean, "variance": exp_variance}),
            {"mean": "relative", "variance": "relative"},
            frozenset({"uniform"}),
            5,
        ),
        Problem(
            "linear-calibration",
            "calibration",
            "Linear-Gaussian calibration",
            "y = a + b t + eps, 8 points on t in [0, 2], sigma = 0.5 known, "
            "prior N(0, I); true (a, b) drawn from the prior per seed.",
            "Exact conjugate posterior (2 x 2 algebra).",
            _build_calibration,
            _calibration_references,
            {"mean": "scaled", "sd": "relative", "theta": "scaled"},
            frozenset({"calibration"}),
            2,
        ),
        Problem(
            "heat-tikhonov",
            "inverse",
            "Backward heat problem, n = 32",
            "Recover the initial temperature (27/4) s (1 - s)^2 from its state "
            "after diffusion time 0.005 (singular values exp(-T mu_k), condition "
            "number 2.6e9), 1 % white noise drawn per seed; the error is "
            "||x - x_exact|| / ||x_exact||.",
            "Exact solution in closed form (benchmarks.references); the error-"
            "optimal Tikhonov row scans 121 log-spaced lambda in [1e-6, 1] against "
            "it. Cost: candidate lambda values evaluated (grid points of the "
            "rule, plus one solve).",
            _inverse("heat", ref.backward_heat_solution),
            _constant({"relerr": 0.0}),
            {"relerr": "absolute"},
            frozenset({"severely-ill-posed"}),
            INV_SIZE,
        ),
        Problem(
            "deriv2-tikhonov",
            "inverse",
            "deriv2 (second-derivative kernel), n = 32",
            "Recover f(t) = t from the midpoint discretization of the Green's "
            "function of the second derivative (singular values ~ k^-2), 1 % "
            "white noise drawn per seed; the error is ||x - x_exact|| / "
            "||x_exact||.",
            "Exact solution f(t_i) = t_i (benchmarks.references); same oracle "
            "scan and cost as the heat problem.",
            _inverse("deriv2", ref.deriv2_solution),
            _constant({"relerr": 0.0}),
            {"relerr": "absolute"},
            frozenset({"mildly-ill-posed"}),
            INV_SIZE,
        ),
        Problem(
            "deblur-l04",
            "inverse",
            "1-D deblurring (matrix-free), n = 64",
            "Gaussian blur (sd 0.03) of a piecewise-constant profile with three "
            "jumps, applied through a matrix-free convolution operator; the data "
            "are blurred on a 2 x finer grid and cell-averaged (no inverse "
            "crime), 1 % white noise per seed; the error is ||x - x_exact|| / "
            "||x_exact||.",
            "Exact coarse-grid truth: the cell average of the profile "
            "(benchmarks.references.deblur_truth, equal to the withheld truth of "
            "uncertis.inverse.deconvolution_benchmark). Cost: applications of "
            "the forward operator and of its transpose, counted by a wrapper.",
            _build_deblur,
            _constant({"relerr": 0.0}),
            {"relerr": "absolute"},
            frozenset({"matrix-free", "deblur", "edges"}),
            DEBLUR_SIZE,
        ),
        Problem(
            "gaussian-l06",
            "inverse",
            "Correlated Gaussian prior, n = 16, m = 8",
            "Exponential-kernel prior (l = 0.2, variance 1) on 16 points, 8 "
            "three-point local averages observed with noise sd 0.05, truth drawn "
            "from the prior per seed; the error is the relative distance of the "
            "returned mean to the exact posterior mean, ||x - x_post|| / "
            "||x_post||.",
            "Exact posterior mean from the normal equations (A'A / s^2 + "
            "C0^-1) x = A'y / s^2, solved by a pure-Python Cholesky "
            "factorization of the given data (benchmarks.references."
            "correlated_gaussian_posterior_mean); the data come from uncertis's "
            "seeded stream, the solve does not. Cost: forward and transpose "
            "applications of the operator.",
            _build_gaussian,
            _constant({"relerr": 0.0}),
            {"relerr": "absolute"},
            frozenset({"matrix-free", "gaussian-posterior"}),
            GAUSSIAN_SIZE,
        ),
        Problem(
            "tomography-l07b",
            "inverse",
            "Parallel-beam tomography prototype, 12 x 12 pixels, 144 rays",
            "Three additive discs; 12 angles over [0, pi) x 12 parallel rays with "
            "exact ray-pixel intersection lengths; the data are the ANALYTIC line "
            "integrals of the discs (no inverse crime: the pixel model has a "
            "discretization error of about twice the noise norm), 5 % white "
            "noise per seed; the error is ||x - x_exact|| / ||x_exact||.",
            "Exact pixel averages of the disc phantom from disc-rectangle areas "
            "(benchmarks.references.disc_phantom_cell_averages), independent of "
            "uncertis's 4 x 4 sampled truth. Cost: forward and transpose "
            "applications of the ray transform.",
            _build_tomography,
            _constant({"relerr": 0.0}),
            {"relerr": "absolute"},
            frozenset({"matrix-free", "tomography"}),
            TOMOGRAPHY_SIZE * TOMOGRAPHY_SIZE,
        ),
        Problem(
            "decay-n01",
            "inverse",
            "Exponential decay y = a exp(-r t), 12 times",
            "a = 2, r = 1, times evenly spaced in [0, 3], 1 % white noise per "
            "seed; the error is the relative distance of the returned (a, r) to "
            "the exact least-squares fit of the given data.",
            "Least-squares fit by profiling the amplitude and golden-section "
            "search in r (benchmarks.references.exponential_decay_least_squares). "
            "Cost: forward-model, Jacobian-vector and transposed products.",
            _build_decay,
            _constant({"relerr": 0.0}),
            {"relerr": "absolute"},
            frozenset({"nonlinear-least-squares"}),
            2,
        ),
        Problem(
            "squared-n02",
            "inverse",
            "Squared map y = x o x, 4 unknowns",
            "Elementwise squares observed with 1 % white noise; every sign "
            "pattern fits equally well, so the error is the relative distance "
            "of |x| to the magnitudes of the exact least-squares fit; a solver "
            "started at the origin would sit at a vanishing Jacobian.",
            "Closed-form least-squares magnitudes sqrt(max(y_i, 0)) "
            "(benchmarks.references.squared_map_least_squares). Cost: model, "
            "Jacobian-vector and transposed products.",
            _build_squared,
            _constant({"relerr": 0.0}),
            {"relerr": "absolute"},
            frozenset({"squared-map"}),
            SQUARED_DIMENSION,
        ),
        Problem(
            "elliptic-p01",
            "inverse",
            "Elliptic log-conductivity, 16 cells, 8 sensors",
            "-(k u')' = 1 + s on [0, 1] with zero boundary values, x = log k "
            "per cell, 8 interior sensors; data from a 2 x finer mesh (no "
            "inverse crime), 1 % white noise; the error is ||x - x_exact|| / "
            "||x_exact|| against the exact cell averages of the true "
            "log-conductivity. Underdetermined: regularization decides the "
            "answer.",
            "Exact cell averages of 0.5 sin(2 pi s) + 0.3 s "
            "(benchmarks.references.log_conductivity_cell_averages). Cost: model, "
            "Jacobian-vector and transposed products (one adjoint solve each).",
            _build_elliptic,
            _constant({"relerr": 0.0}),
            {"relerr": "absolute"},
            frozenset({"elliptic-pde"}),
            ELLIPTIC_CELLS,
        ),
        Problem(
            "heat-p02",
            "inverse",
            "Heat equation initial condition, 24 nodes",
            "Recover the initial temperature from the profile at T = 0.05 "
            "(implicit Euler, 10 steps); data generated with 4 x finer time "
            "steps (no inverse crime), 1 % white noise; the error is "
            "||x - x_exact|| / ||x_exact||.",
            "Closed-form initial profile exp(-60 (s - 0.4)^2) + 0.5 s (1 - s) "
            "at the nodes (benchmarks.references.heat_initial_profile). Cost: "
            "forward and transpose applications of the heat operator.",
            _build_heat_initial,
            _constant({"relerr": 0.0}),
            {"relerr": "absolute"},
            frozenset({"heat-initial"}),
            HEAT_CELLS,
        ),
        Problem(
            "linear-tracking",
            "assimilation",
            "Constant-velocity tracking, 20 steps",
            "x_k = F x_(k-1) + w_k with F = [[1, 1], [0, 1]], white-acceleration "
            f"Q (q = {TRACK_Q}), position observed with r = {TRACK_R}; data "
            "simulated per seed with the standard library. Quantities: final "
            "analysis mean (error in exact posterior sd) and sd.",
            "Exact Kalman filter written with plain 2 x 2 algebra "
            "(benchmarks.references.kalman_filter_2d). Cost: member forecasts.",
            _build_tracking,
            _tracking_references,
            {"mean": "scaled", "sd": "relative"},
            frozenset({"linear-tracking"}),
            2,
        ),
        Problem(
            "lorenz96-twin",
            "assimilation",
            "Lorenz-96 twin experiment, J = 40",
            "F = 8, every component observed with R = I each 0.05 time units, "
            "truth simulated from a spun-up state per seed. Quantities: analysis "
            "RMSE against the truth (observation error 1) and spread / RMSE "
            "(1 for a calibrated ensemble), averaged over cycles 16-40 of 40.",
            "The simulated truth itself (RMSE reference 0, spread ratio 1); "
            "no threshold applies, so the findings skip this problem.",
            _build_lorenz96,
            _constant({"rmse": 0.0, "spread_ratio": 1.0}),
            {"rmse": "absolute", "spread_ratio": "relative"},
            frozenset({"lorenz96", "unscored"}),
            L96_DIMENSION,
            full_only=True,
        ),
    )
