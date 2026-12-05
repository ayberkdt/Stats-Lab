"""Integrated case B4: uncertainty-aware design under a computational budget.

A civilian thermal-control example. One decision ``x`` (a cooling resource)
lowers a component's temperature excess over its limit; a random heat load
raises it. The study compares five separately defined objectives on the same
scenario batches and asks what each costs in model calls and wall time, how
much the decision varies from batch to batch, and how reliable the decision
is on scenarios that were not used to choose it. It is a study, not a library
API: it imports only public ``uncertis`` names, and the fast regression test
``tests/test_case_b4_budgeted_design.py`` checks closed forms, the exact
reductions and the stored result file.

Problems (units in brackets; every number is a modelling input, not data)
-------------------------------------------------------------------------
``A`` (analytic). Temperature margin ``Y(x, xi) = delta + xi - kappa x``
[K above the limit], load disturbance ``xi ~ N(0, sigma^2)`` [K], cooling
power ``x`` in ``[0, x_max]`` [W], loss ``L = c x + w max(Y, 0)`` [cost units]
with ``c`` per watt and ``w`` per kelvin. Every objective has a closed-form
optimum (derived in ADR-0436), so the first rows of the report are checks of
the machinery against exact values before any scenario is drawn.

``S`` (simulator-like). The steady state of ``(h0 + x) theta + beta theta^2
= Q`` for the temperature excess ``theta`` [K] with heat load
``Q ~ lognormal`` [W] and added conductance ``x`` [W/K]; the model is solved
by a counted Newton iteration, so a "model call" has a visible cost
(iterations). ``Y = theta - theta_limit``. There is no closed-form optimum;
the reference is deterministic quadrature in the standard normal variable
(no scenarios), labelled "numerical reference".

Objectives (each one a separate problem, not a variant of another)
------------------------------------------------------------------
``deterministic``  ``min c x + w max(Y(x, nominal), 0)`` at the nominal load.
``saa_mean``       sample-average approximation of ``E L`` on a fixed batch.
``cvar``           ``CVaR_alpha`` of ``L`` on a fixed batch (alpha = 0.9),
                   by ``risk.conditional_value_at_risk``.
``chance``         ``min c x`` subject to the empirical failure fraction
                   ``P(Y > 0) <= eps`` on a fixed batch (eps = 0.02).
Only in ``A``: ``robust_box`` (``min c x`` such that ``Y <= 0`` on the box
``|xi| <= rho sigma``, evaluated with ``reliability.robust_affine_support``;
this is a set, not a probability, and carries no reliability statement) and
``gauss_plugin`` (Gaussian chance constraint with moments estimated from the
batch, ``reliability.normal_linear_chance_margin``).

Seeds, partitions, common random numbers
----------------------------------------
Scenarios come from ``optimization.ScenarioProvider``. Each problem has its
own root seed, ``derive_seed(ROOT_SEED, case name)``, so problems A and S are
independent experiments (an earlier version shared one stream, which made the
deterministic and empirical-chance rows of S exact transforms of those of A).
The design batch of replicate ``r`` is partition ``optimization``, replicate
``r``; the independent test batch is partition ``holdout`` (replicate 0);
partition ``tuning`` is never used (nothing is tuned: every constant above is
fixed in the source and no run changes them). Replicates of one size are
independent. Within a replicate the batches of different sizes are nested
(the scenario seed depends on the root, partition, replicate, block and
scenario number only), so the 50-scenario batch is the first 50 scenarios of
the 200- and 800-scenario batches: comparisons across sizes are positively
correlated, not independent. All objectives of one replicate use the same
batch, and two designs are compared on the same holdout scenarios, where the
paired standard error of the difference of their losses is reported next to
the unpaired one; that pairing is the one deliberate use of common random
numbers. Adaptive
sampling draws come from streams derived from a separate seed block.

Adaptive effort
---------------
To verify the failure probability of a design to a half-width ``h`` the
study compares a fixed-sample Hoeffding plan ``n = ceil(log(2/alpha) /
(2 h^2))`` (valid for every probability, chosen before the data) with
``design.sequential_bounded_mean`` (a predictable plug-in empirical-Bernstein
confidence sequence for draws in ``[0, 1]``, valid at the data-dependent
stopping time). A nominal Wilson interval that is re-examined after every
batch is run as a contrast only: it is not a valid procedure after adaptive
stopping and its coverage is measured, not assumed. The confidence sequence
needs independent draws with a common mean in ``[0, 1]``; here the draws are
indicators of failure at one fixed design, which satisfy that.

Not done (stated, not hidden): two-phase importance sampling with a
surrogate, because there is no second model of different fidelity in this
case; the nonlinear case has no confidence-sequence study.

References:
    [EQ-OPT-SAA-001], [EQ-RISK-CVAR-001], [EQ-RISK-DRO-001],
    [EQ-RISK-DRO-002], [EQ-REL-ROBUST-002], [EQ-REL-CHANCE-NORMAL-001],
    [EQ-MEAS-PLAN-031], [REF-WAUDBY-SMITH-RAMDAS-2024],
    [REF-ROCKAFELLAR-URYASEV-2000].

Usage (repository root)::

    python benchmarks/case_b4_budgeted_design.py
    python benchmarks/case_b4_budgeted_design.py --quick --out <file>

"""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from uncertis.core import RandomStream, derive_seed  # noqa: E402
from uncertis.engineering.reliability import (  # noqa: E402
    BoxUncertainty,
    normal_linear_chance_margin,
    robust_affine_support,
)
from uncertis.engineering.risk import (  # noqa: E402
    conditional_value_at_risk,
    worst_case_expectation_kl,
    worst_case_expectation_tv,
)
from uncertis.measurement.design import sequential_bounded_mean  # noqa: E402
from uncertis.numerics.optimize import (  # noqa: E402
    SampleAverageObjective,
    ScenarioProvider,
)
from uncertis.stats.inference import (  # noqa: E402
    clopper_pearson_bound,
    wilson_score_interval,
    zero_failure_sample_size,
)

SCHEMA_VERSION = 1
ROOT_SEED = 28_000_361
ADAPTIVE_SEED = 28_900_361
ALPHA_CVAR = 0.9
EPS_CHANCE = 0.02
ROBUST_RHO = 2.0
CONFIDENCE = 0.95
DEFAULT_OUT = ROOT / "benchmarks" / "results" / "case_b4_budgeted_design.json"

_PHI = NormalDist()
_SQRT_2PI = math.sqrt(2.0 * math.pi)
_GL_NODES = (
    (0.0, 0.5688888888888889),
    (-0.5384693101056831, 0.4786286704993665),
    (0.5384693101056831, 0.4786286704993665),
    (-0.9061798459386640, 0.2369268850561891),
    (0.9061798459386640, 0.2369268850561891),
)
Z_MAX = 10.0


def phi_pdf(z: float) -> float:
    """Return the standard normal density.

    References:
        No mathematical equation is evaluated.

    """
    return math.exp(-0.5 * z * z) / _SQRT_2PI


def integrate(
    f: Callable[[float], float], a: float, b: float, panels: int = 200
) -> float:
    """Return a composite five-point Gauss-Legendre integral of a smooth ``f``.

    References:
        No mathematical equation is evaluated.

    """
    if not b > a:
        return 0.0
    h = (b - a) / panels
    total = 0.0
    for k in range(panels):
        mid = a + (k + 0.5) * h
        total += sum(w * f(mid + 0.5 * h * t) for t, w in _GL_NODES)
    return 0.5 * h * total


def golden_minimize(
    f: Callable[[float], float],
    lo: float,
    hi: float,
    tol: float,
    trace: list[tuple[float, float]] | None = None,
) -> tuple[float, float, int]:
    """Minimize a unimodal ``f`` on ``[lo, hi]`` by golden-section search.

    Returns the midpoint of the final bracket, its width and the number of
    evaluations. The ends ``lo`` and ``hi`` are never evaluated, so a boundary
    optimum is reached only within ``tol``.

    References:
        No mathematical equation is evaluated.

    """
    ratio = (math.sqrt(5.0) - 1.0) / 2.0
    a, b = lo, hi
    c = b - ratio * (b - a)
    d = a + ratio * (b - a)
    fc, fd = f(c), f(d)
    if trace is not None:
        trace.extend([(c, fc), (d, fd)])
    count = 2
    while b - a > tol:
        if fc <= fd:
            b, d, fd = d, c, fc
            c = b - ratio * (b - a)
            fc = f(c)
            if trace is not None:
                trace.append((c, fc))
        else:
            a, c, fc = c, d, fd
            d = a + ratio * (b - a)
            fd = f(d)
            if trace is not None:
                trace.append((d, fd))
        count += 1
    return 0.5 * (a + b), b - a, count


def bisect_feasible(
    feasible: Callable[[float], bool], lo: float, hi: float, tol: float
) -> tuple[float, float, int]:
    """Return the smallest ``x`` in ``[lo, hi]`` with ``feasible(x)`` (monotone).

    The returned point is the feasible end of the final bracket. If ``hi`` is
    infeasible the result is ``hi`` and the caller must check.

    References:
        No mathematical equation is evaluated.

    """
    a, b = lo, hi
    count = 0
    while b - a > tol:
        mid = 0.5 * (a + b)
        count += 1
        if feasible(mid):
            b = mid
        else:
            a = mid
    return b, b - a, count


# ----------------------------------------------------------------------------
# The two thermal problems
# ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Law:
    """An alternative distribution of the uncertain input.

    Attributes:
        name: Short label.
        sf: Survival function ``P(input > t)``.
        pdf: Density.
        support: ``(low, high)`` interval holding all but a negligible mass.
        note: What it models.

    """

    name: str
    sf: Callable[[float], float]
    pdf: Callable[[float], float]
    support: tuple[float, float]
    note: str


def _student5_sf(t: float) -> float:
    """Return ``P(T > t)`` for Student's t with five degrees of freedom.

    Closed form (classical, not read): with ``theta = atan(t / sqrt 5)``,
    ``P(T <= t) = 1/2 + (theta + sin theta cos theta (1 + 2 cos^2 theta / 3)) / pi``.
    The test integrates the density to check it.

    References:
        No mathematical equation is evaluated.

    """
    theta = math.atan(t / math.sqrt(5.0))
    s, c = math.sin(theta), math.cos(theta)
    return 0.5 - (theta + s * c * (1.0 + 2.0 * c * c / 3.0)) / math.pi


def _student5_pdf(t: float) -> float:
    """Return the density of Student's t with five degrees of freedom.

    References:
        No mathematical equation is evaluated.

    """
    const = math.gamma(3.0) / (math.sqrt(5.0 * math.pi) * math.gamma(2.5))
    return float(const * (1.0 + t * t / 5.0) ** -3.0)


@dataclass
class ModelCounter:
    """Counts the evaluations of a thermal model."""

    calls: int = 0
    iterations: int = 0

    def reset(self) -> None:
        """Set both counters to zero.

        References:
            No mathematical equation is evaluated.

        """
        self.calls = 0
        self.iterations = 0


@dataclass(frozen=True)
class LinearGaussianCase:
    """Problem A: affine margin, Gaussian disturbance, hinge loss.

    ``Y(x, xi) = delta + xi - kappa x`` and ``L = c x + w max(Y, 0)``.
    """

    name: str = "A"
    delta: float = 6.0
    kappa: float = 1.5
    sigma: float = 3.0
    cost: float = 0.5
    penalty: float = 2.0
    x_max: float = 20.0
    input_units: str = "K (disturbance of the temperature excess)"
    x_units: str = "W (cooling power)"
    loss_units: str = "cost units"

    # --- geometry in the standard normal variable ---
    def xi_of_z(self, z: float) -> float:
        """Return the input for a standard normal ``z``."""
        return self.sigma * z

    def margin_exact(self, x: float, xi: float) -> float:
        """Return ``Y`` (no counting)."""
        return self.delta + xi - self.kappa * x

    def kink_xi(self, x: float) -> float:
        """Return the input at which ``Y = 0``."""
        return self.kappa * x - self.delta

    def kink_z(self, x: float) -> float:
        """Return the standard normal value at which ``Y = 0``."""
        return self.kink_xi(x) / self.sigma

    def nominal_xi(self) -> float:
        """Return the nominal input (the mean)."""
        return 0.0

    def sample(self, stream: RandomStream) -> float:
        """Draw one input from its own stream."""
        return self.sigma * stream.generator().gauss(0.0, 1.0)

    # --- the counted model ---
    def model(self, counter: ModelCounter) -> Callable[[float, float], float]:
        """Return the counted margin ``Y(x, xi)``."""

        def call(x: float, xi: float) -> float:
            counter.calls += 1
            counter.iterations += 1
            return self.delta + xi - self.kappa * x

        return call

    # --- alternative laws ---
    def laws(self) -> list[Law]:
        """Return the assumed law first, then the alternatives."""
        s = self.sigma

        def normal(
            scale: float,
        ) -> tuple[Callable[[float], float], Callable[[float], float]]:
            return (
                lambda t: 1.0 - _PHI.cdf(t / scale),
                lambda t: phi_pdf(t / scale) / scale,
            )

        sf0, pdf0 = normal(s)
        sf1, pdf1 = normal(1.25 * s)
        factor = s * math.sqrt(3.0 / 5.0)
        return [
            Law("assumed", sf0, pdf0, (-10 * s, 10 * s), "N(0, sigma^2)"),
            Law(
                "scale_x1.25",
                sf1,
                pdf1,
                (-12.5 * s, 12.5 * s),
                "normal, standard deviation 25 percent larger",
            ),
            Law(
                "heavy_tail_t5",
                lambda t: _student5_sf(t / factor),
                lambda t: _student5_pdf(t / factor) / factor,
                (-40 * s, 40 * s),
                "Student t with 5 degrees of freedom, same standard deviation",
            ),
        ]

    # --- closed forms (derived in ADR-0436) ---
    def r(self) -> float:
        """Return ``c / (w kappa)``, the cost ratio of the newsvendor form."""
        return self.cost / (self.penalty * self.kappa)

    def closed_form_optima(self) -> dict[str, float]:
        """Return the exact optimum of each objective of problem A."""
        z = _PHI.inv_cdf
        r = self.r()
        d, k, s = self.delta, self.kappa, self.sigma
        return {
            "deterministic": d / k,
            "saa_mean": (d + s * z(1.0 - r)) / k,
            "cvar": (d + s * z(1.0 - r * (1.0 - ALPHA_CVAR))) / k,
            "chance": (d + s * z(1.0 - EPS_CHANCE)) / k,
            "robust_box": (d + ROBUST_RHO * s) / k,
            "gauss_plugin": (d + s * z(1.0 - EPS_CHANCE)) / k,
        }

    def closed_form_mean(self, x: float) -> float:
        """Return ``E L(x, xi)`` in closed form."""
        zk = self.kink_z(x)
        tail = phi_pdf(zk) - zk * (1.0 - _PHI.cdf(zk))
        return self.cost * x + self.penalty * self.sigma * tail

    def closed_form_cvar(self, x: float, alpha: float) -> float:
        """Return ``CVaR_alpha L(x, xi)`` in closed form."""
        zk = self.kink_z(x)
        m = max(zk, _PHI.inv_cdf(alpha))
        tail = phi_pdf(m) - zk * (1.0 - _PHI.cdf(m))
        return self.cost * x + self.penalty * self.sigma * tail / (1.0 - alpha)


@dataclass(frozen=True)
class QuadraticLoadCase:
    """Problem S: ``(h0 + x) theta + beta theta^2 = Q``, lognormal heat load."""

    name: str = "S"
    h0: float = 0.8
    beta: float = 0.01
    theta_limit: float = 25.0
    q_log_median: float = 40.0
    q_log_sigma: float = 0.25
    cost: float = 2.0
    penalty: float = 1.0
    x_max: float = 6.0
    input_units: str = "W (heat load)"
    x_units: str = "W/K (added conductance)"
    loss_units: str = "cost units"

    def _m(self) -> float:
        return math.log(self.q_log_median)

    def xi_of_z(self, z: float) -> float:
        """Return the heat load for a standard normal ``z``."""
        return math.exp(self._m() + self.q_log_sigma * z)

    def theta_exact(self, x: float, q: float) -> float:
        """Return the temperature excess by the closed form of the quadratic."""
        a = self.h0 + x
        return 2.0 * q / (a + math.sqrt(a * a + 4.0 * self.beta * q))

    def margin_exact(self, x: float, xi: float) -> float:
        """Return ``theta - theta_limit`` (no counting)."""
        return self.theta_exact(x, xi) - self.theta_limit

    def kink_xi(self, x: float) -> float:
        """Return the heat load at which the margin is zero."""
        t = self.theta_limit
        return (self.h0 + x) * t + self.beta * t * t

    def kink_z(self, x: float) -> float:
        """Return the standard normal value at which the margin is zero."""
        return (math.log(self.kink_xi(x)) - self._m()) / self.q_log_sigma

    def nominal_xi(self) -> float:
        """Return the median load, the nominal input."""
        return self.q_log_median

    def sample(self, stream: RandomStream) -> float:
        """Draw one heat load from its own stream."""
        return self.xi_of_z(stream.generator().gauss(0.0, 1.0))

    def model(self, counter: ModelCounter) -> Callable[[float, float], float]:
        """Return the counted Newton solve of the margin."""

        def call(x: float, xi: float) -> float:
            counter.calls += 1
            a = self.h0 + x
            theta = xi / a
            for _ in range(60):
                counter.iterations += 1
                step = (a * theta + self.beta * theta * theta - xi) / (
                    a + 2.0 * self.beta * theta
                )
                theta -= step
                if abs(step) <= 1e-13 * (1.0 + abs(theta)):
                    break
            return theta - self.theta_limit

        return call

    def laws(self) -> list[Law]:
        """Return the assumed law first, then the alternatives."""
        m, s = self._m(), self.q_log_sigma

        def lognormal(
            mu: float, sg: float
        ) -> tuple[Callable[[float], float], Callable[[float], float]]:
            return (
                lambda q: 1.0 - _PHI.cdf((math.log(q) - mu) / sg) if q > 0 else 1.0,
                lambda q: phi_pdf((math.log(q) - mu) / sg) / (q * sg) if q > 0 else 0.0,
            )

        sf0, pdf0 = lognormal(m, s)
        sf1, pdf1 = lognormal(m, 1.4 * s)
        sf2, pdf2 = lognormal(m + math.log(1.1), s)
        hi = math.exp(m + 8.0 * 1.4 * s)
        return [
            Law("assumed", sf0, pdf0, (1e-3, math.exp(m + 9 * s)), "lognormal"),
            Law(
                "log_scale_x1.4",
                sf1,
                pdf1,
                (1e-3, hi),
                "log-standard deviation 40% larger",
            ),
            Law(
                "median_x1.10",
                sf2,
                pdf2,
                (1e-3, hi),
                "median heat load 10 percent higher",
            ),
        ]


Case = LinearGaussianCase | QuadraticLoadCase

OBJECTIVE_LABELS = {
    "deterministic": "baseline at the nominal input; no uncertainty model",
    "saa_mean": "risk-neutral; conditional on one batch; no reliability target",
    "cvar": "risk-averse; reliability only implied, not a chance statement",
    "chance": "heuristic: empirical scenario feasibility, no population guarantee",
    "robust_box": "set-based worst case; carries no probability",
    "gauss_plugin": "heuristic: Gaussian plug-in, valid only for a Gaussian input",
}


# ----------------------------------------------------------------------------
# Population quantities by deterministic quadrature (no scenarios, no counters)
# ----------------------------------------------------------------------------


def _hinge_tail(case: Case, x: float, z_from: float) -> float:
    """Return ``int_{max(z_from, z_k)}^Z Y(x, z) phi(z) dz``."""
    lo = max(z_from, case.kink_z(x))

    def f(z: float) -> float:
        return case.margin_exact(x, case.xi_of_z(z)) * phi_pdf(z)

    return integrate(f, lo, Z_MAX, panels=400)


def population_mean(case: Case, x: float) -> float:
    """Return ``E L(x, xi)`` by quadrature in the standard normal variable.

    References:
        [EQ-OPT-SAA-001].

    """
    return case.cost * x + case.penalty * _hinge_tail(case, x, -Z_MAX)


def population_cvar(case: Case, x: float, alpha: float) -> float:
    """Return ``CVaR_alpha L(x, xi)``: the loss is nondecreasing in ``z``.

    For a loss that is a nondecreasing function of one continuous variable the
    upper ``1 - alpha`` tail is ``z > Phi^-1(alpha)``, so the value is the
    tail mean of ``L`` (derived in ADR-0436; compare EQ-RISK-CVAR-001).

    References:
        [EQ-RISK-CVAR-001].

    """
    z_alpha = _PHI.inv_cdf(alpha)
    return case.cost * x + case.penalty * _hinge_tail(case, x, z_alpha) / (1.0 - alpha)


def failure_probability(case: Case, x: float, law: Law | None = None) -> float:
    """Return ``P(Y(x, xi) > 0)`` exactly, for the assumed or another law.

    References:
        No mathematical equation is evaluated.

    """
    if law is None:
        return 1.0 - _PHI.cdf(case.kink_z(x))
    return law.sf(case.kink_xi(x))


def reference_optimum(case: Case, objective: str) -> float:
    """Return the population optimum of one objective.

    ``deterministic``, ``saa_mean``, ``cvar`` or ``chance``, by quadrature and
    golden-section search or the exact quantile.

    ``deterministic`` and ``chance`` have exact solutions through the kink of
    the margin (the model is increasing in the input and decreasing in ``x``),
    ``saa_mean`` and ``cvar`` are minimized numerically (convex in ``x``).

    References:
        No mathematical equation is evaluated.

    """
    if objective == "deterministic":
        return _kink_root(case, case.nominal_xi())
    if objective == "chance":
        return _kink_root(case, case.xi_of_z(_PHI.inv_cdf(1.0 - EPS_CHANCE)))
    if objective == "saa_mean":
        x, _, _ = golden_minimize(
            lambda x: population_mean(case, x), 0.0, case.x_max, 1e-9
        )
        return x
    if objective == "cvar":
        x, _, _ = golden_minimize(
            lambda x: population_cvar(case, x, ALPHA_CVAR), 0.0, case.x_max, 1e-9
        )
        return x
    raise ValueError(f"no population reference for {objective!r}")


def _kink_root(case: Case, xi: float) -> float:
    """Return the ``x`` with ``Y(x, xi) = 0`` by bisection (``Y`` falls in ``x``)."""
    lo, hi = 0.0, case.x_max
    if case.margin_exact(lo, xi) <= 0.0:
        return lo
    if case.margin_exact(hi, xi) > 0.0:
        return hi
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if case.margin_exact(mid, xi) > 0.0:
            lo = mid
        else:
            hi = mid
    return hi


def total_variation(case: Case, law: Law) -> float:
    """Return ``(1/2) int |f_assumed - f_law|`` by quadrature (approximate).

    The integrand has kinks where the densities cross, so the result carries an
    error of about 1e-6 and is rounded when reported.

    References:
        No mathematical equation is evaluated.

    """
    base = case.laws()[0]
    lo = min(base.support[0], law.support[0])
    hi = max(base.support[1], law.support[1])
    return 0.5 * integrate(lambda t: abs(base.pdf(t) - law.pdf(t)), lo, hi, panels=6000)


# ----------------------------------------------------------------------------
# Scenario-based solves
# ----------------------------------------------------------------------------


@dataclass
class Solve:
    """One design computed on one batch."""

    objective: str
    x: float
    model_calls: int
    iterations: int
    wall_s: float
    bracket: float
    evaluations: int


def make_provider(case: Case) -> ScenarioProvider:
    """Return the scenario provider of a case (fixed root seed, block size 64).

    References:
        [EQ-OPT-SAA-002].

    """
    return ScenarioProvider(
        case.sample,
        derive_seed(ROOT_SEED, case.name),
        64,
        units=case.input_units,
        fidelity=f"case-{case.name}",
    )


def solve_objective(
    case: Case,
    objective: str,
    batch: Any,
    *,
    tol: float = 1e-6,
    trace: list[tuple[float, float]] | None = None,
    dro: tuple[str, float] | None = None,
) -> Solve:
    """Solve one objective on one fixed batch and count its model calls.

    Args:
        case: The thermal problem.
        objective: ``deterministic``, ``saa_mean``, ``cvar``, ``chance``,
            ``robust_box``, ``gauss_plugin`` or ``dro`` (with ``dro``).
        batch: A ``ScenarioSet``.
        tol: Final bracket width for the search in ``x``.
        trace: Optional list receiving ``(x, objective value)`` pairs.
        dro: ``("tv", rho_l1)`` or ``("kl", rho)`` for ``objective == "dro"``.

    Returns:
        The decision with its cost.

    References:
        [EQ-OPT-SAA-001], [EQ-RISK-CVAR-001], [EQ-RISK-DRO-001],
        [EQ-RISK-DRO-002], [EQ-REL-ROBUST-002], [EQ-REL-CHANCE-NORMAL-001].

    """
    counter = ModelCounter()
    margin = case.model(counter)
    cost, penalty = case.cost, case.penalty

    def loss(x: tuple[float, ...], xi: Any) -> float:
        return cost * x[0] + penalty * max(margin(x[0], xi), 0.0)

    def margin_loss(x: tuple[float, ...], xi: Any) -> float:
        return margin(x[0], xi)

    start = time.perf_counter()
    evaluations = 0
    bracket = 0.0
    if objective == "deterministic":
        xi0 = case.nominal_xi()

        def det(x: float) -> float:
            return cost * x + penalty * max(margin(x, xi0), 0.0)

        x, bracket, evaluations = golden_minimize(det, 0.0, case.x_max, tol, trace)
    elif objective == "saa_mean":
        sao = SampleAverageObjective(batch, loss)
        x, bracket, evaluations = golden_minimize(
            lambda x: sao.value((x,)), 0.0, case.x_max, tol, trace
        )
    elif objective == "cvar":
        sao = SampleAverageObjective(batch, loss)
        x, bracket, evaluations = golden_minimize(
            lambda x: conditional_value_at_risk(sao.losses((x,)), ALPHA_CVAR),
            0.0,
            case.x_max,
            tol,
            trace,
        )
    elif objective == "chance":
        margins = SampleAverageObjective(batch, margin_loss)
        allowed = math.floor(EPS_CHANCE * batch.n)

        def ok(x: float) -> bool:
            failed = sum(1 for m in margins.losses((x,)) if m > 0.0)
            return bool(failed <= allowed)

        x, bracket, evaluations = bisect_feasible(ok, 0.0, case.x_max, tol)
    elif objective == "robust_box":
        if not isinstance(case, LinearGaussianCase):
            raise ValueError("robust_box is defined for problem A only")
        box = BoxUncertainty((0.0,), (ROBUST_RHO * case.sigma,))

        def safe(x: float) -> bool:
            a = case.delta - case.kappa * x
            return robust_affine_support(a, (1.0,), box).worst_value <= 0.0

        x, bracket, evaluations = bisect_feasible(safe, 0.0, case.x_max, tol)
    elif objective == "gauss_plugin":
        if not isinstance(case, LinearGaussianCase):
            raise ValueError("gauss_plugin is defined for problem A only")
        # The input at x = 0 is recovered from the counted model: xi = Y(0, xi) - delta.
        values = [margin(0.0, xi) - case.delta for xi in batch.values]
        n = len(values)
        mean = math.fsum(values) / n
        var = math.fsum((v - mean) ** 2 for v in values) / (n - 1)

        def gauss_ok(x: float) -> bool:
            bound = case.kappa * x - case.delta
            return (
                normal_linear_chance_margin(
                    (1.0,), (mean,), ((var,),), bound, EPS_CHANCE
                )
                >= 0.0
            )

        x, bracket, evaluations = bisect_feasible(gauss_ok, 0.0, case.x_max, tol)
    elif objective == "dro":
        if dro is None:
            raise ValueError("dro needs (kind, radius)")
        sao = SampleAverageObjective(batch, loss)
        kind, rho = dro

        def worst(x: float) -> float:
            values = sao.losses((x,))
            if kind == "tv":
                return worst_case_expectation_tv(values, None, rho).value
            return worst_case_expectation_kl(values, None, rho).value

        x, bracket, evaluations = golden_minimize(worst, 0.0, case.x_max, tol, trace)
    else:
        raise ValueError(f"unknown objective {objective!r}")
    wall = time.perf_counter() - start
    return Solve(
        objective, x, counter.calls, counter.iterations, wall, bracket, evaluations
    )


# ----------------------------------------------------------------------------
# Study 1: the exact checks of problem A (before any scenario)
# ----------------------------------------------------------------------------


def exact_checks(case: LinearGaussianCase) -> dict[str, Any]:
    """Compare the closed forms of problem A with the quadrature references.

    References:
        [EQ-RISK-CVAR-001].

    """
    exact = case.closed_form_optima()
    rows: dict[str, Any] = {"closed_form": exact, "quadrature": {}, "difference": {}}
    for objective in ("deterministic", "saa_mean", "cvar", "chance"):
        ref = reference_optimum(case, objective)
        rows["quadrature"][objective] = ref
        rows["difference"][objective] = ref - exact[objective]
    probe = [0.0, 3.0, exact["saa_mean"], exact["cvar"], 12.0]
    rows["mean_formula_gap"] = max(
        abs(population_mean(case, x) - case.closed_form_mean(x)) for x in probe
    )
    rows["cvar_formula_gap"] = max(
        abs(population_cvar(case, x, ALPHA_CVAR) - case.closed_form_cvar(x, ALPHA_CVAR))
        for x in probe
    )
    rows["failure_probability_at_optimum"] = {
        k: failure_probability(case, v) for k, v in exact.items()
    }
    rows["cvar_equals_chance_at_eps"] = case.r() * (1.0 - ALPHA_CVAR)
    return rows


def residual_evidence(case: Case, references: dict[str, float]) -> dict[str, Any]:
    """Return one-sided slopes of the population objectives at the references.

    For the mean and CVaR objectives the left and right difference quotients of
    the population objective at the reference decision (step 1e-3) must satisfy
    ``left <= 0 <= right`` at a minimum of a convex function (up to the rounding
    of the flat bottom); for the chance and deterministic objectives the
    failure probability and the margin at the reference are reported.

    References:
        [EQ-RISK-CVAR-001].

    """
    h = 1e-3
    out: dict[str, Any] = {"step": h}
    objectives: dict[str, Callable[[float], float]] = {
        "saa_mean": lambda x: population_mean(case, x),
        "cvar": lambda x: population_cvar(case, x, ALPHA_CVAR),
    }
    for name, fn in objectives.items():
        x = references[name]
        out[name] = {
            "x": x,
            "left_slope": (fn(x) - fn(x - h)) / h,
            "right_slope": (fn(x + h) - fn(x)) / h,
        }
    xc = references["chance"]
    out["chance"] = {
        "x": xc,
        "failure_probability": failure_probability(case, xc),
        "eps": EPS_CHANCE,
    }
    xd = references["deterministic"]
    out["deterministic"] = {
        "x": xd,
        "margin_at_nominal": case.margin_exact(xd, case.nominal_xi()),
    }
    return out


# ----------------------------------------------------------------------------
# Study 2: replicated design solves
# ----------------------------------------------------------------------------


def _summarize(values: Sequence[float]) -> dict[str, float]:
    n = len(values)
    mean = math.fsum(values) / n
    var = math.fsum((v - mean) ** 2 for v in values) / (n - 1) if n > 1 else 0.0
    return {"mean": mean, "sd": math.sqrt(var), "min": min(values), "max": max(values)}


def replicated_designs(
    case: Case,
    objectives: Sequence[str],
    sizes: Sequence[int],
    replicates: int,
    references: dict[str, float],
) -> list[dict[str, Any]]:
    """Solve every objective on ``replicates`` independent batches per size.

    Each decision is scored exactly (quadrature and the survival function),
    never on the batch that chose it.

    References:
        [EQ-OPT-SAA-003].

    """
    provider = make_provider(case)
    rows: list[dict[str, Any]] = []
    for n in sizes:
        batches = [
            provider.draw(n, partition="optimization", replicate=r)
            for r in range(replicates)
        ]
        for objective in objectives:
            solves = [solve_objective(case, objective, b) for b in batches]
            xs = [s.x for s in solves]
            fail = [failure_probability(case, x) for x in xs]
            row: dict[str, Any] = {
                "case": case.name,
                "n_scenarios": n,
                "objective": objective,
                "replicates": replicates,
                "decision": _summarize(xs),
                "reference_decision": references.get(objective),
                "failure_probability": _summarize(fail),
                "share_above_eps": sum(1 for f in fail if f > EPS_CHANCE) / replicates,
                "population_mean_loss": _summarize(
                    [population_mean(case, x) for x in xs]
                ),
                "population_cvar_loss": _summarize(
                    [population_cvar(case, x, ALPHA_CVAR) for x in xs]
                ),
                "cost_term": _summarize([case.cost * x for x in xs]),
                "model_calls_per_solve": _summarize(
                    [float(s.model_calls) for s in solves]
                ),
                "newton_iterations_per_solve": _summarize(
                    [float(s.iterations) for s in solves]
                ),
                "wall_s_per_solve": _summarize([s.wall_s for s in solves]),
                "max_bracket": max(s.bracket for s in solves),
                "decisions": xs,
            }
            rows.append(row)
    return rows


# ----------------------------------------------------------------------------
# Study 3: independent holdout, paired and unpaired errors
# ----------------------------------------------------------------------------


def holdout_check(
    case: Case,
    designs: dict[str, float],
    n_holdout: int,
) -> dict[str, Any]:
    """Evaluate fixed designs on one independent holdout batch.

    Reports the failure count with the one-sided Clopper-Pearson upper bound
    (valid because the holdout scenarios did not choose the designs), the mean
    loss with its standard error, and, for two designs, the paired and unpaired
    standard errors of the difference of their mean losses. Common random
    numbers are justified here: both designs are evaluated on the same
    scenarios, the quantity of interest is their difference, and no
    independence between the two evaluations is needed.

    References:
        [EQ-INF-CI-CP-002].

    """
    provider = make_provider(case)
    holdout = provider.draw(n_holdout, partition="holdout", replicate=0)
    counter = ModelCounter()
    margin = case.model(counter)
    out: dict[str, Any] = {"n_holdout": n_holdout, "designs": {}}
    losses: dict[str, list[float]] = {}
    for name, x in designs.items():
        margins = [margin(x, xi) for xi in holdout.values]
        failures = sum(1 for m in margins if m > 0.0)
        ls = [case.cost * x + case.penalty * max(m, 0.0) for m in margins]
        losses[name] = ls
        s = _summarize(ls)
        out["designs"][name] = {
            "x": x,
            "failures": failures,
            "failure_rate": failures / n_holdout,
            "cp_upper_95": clopper_pearson_bound(
                failures, n_holdout, confidence=CONFIDENCE, side="upper"
            ),
            "exact_failure_probability": failure_probability(case, x),
            "mean_loss": s["mean"],
            "mean_loss_se": s["sd"] / math.sqrt(n_holdout),
        }
    out["model_calls"] = counter.calls
    names = list(designs)
    pairs = []
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            diff = [u - v for u, v in zip(losses[a], losses[b], strict=True)]
            sd_paired = _summarize(diff)["sd"] / math.sqrt(n_holdout)
            sd_a = _summarize(losses[a])["sd"] / math.sqrt(n_holdout)
            sd_b = _summarize(losses[b])["sd"] / math.sqrt(n_holdout)
            pairs.append(
                {
                    "a": a,
                    "b": b,
                    "mean_difference": math.fsum(diff) / n_holdout,
                    "se_paired": sd_paired,
                    "se_unpaired": math.hypot(sd_a, sd_b),
                }
            )
    out["pairs"] = pairs
    out["zero_failure_sample_size_eps"] = zero_failure_sample_size(
        CONFIDENCE, EPS_CHANCE
    )
    return out


# ----------------------------------------------------------------------------
# Study 4: sensitivity to the distribution assumption and the ambiguity radius
# ----------------------------------------------------------------------------


def law_sensitivity(case: Case, designs: dict[str, float]) -> dict[str, Any]:
    """Return the exact failure probability of each design under each law.

    The total-variation distance of every alternative from the assumed law is
    reported next to it (an L1 radius is twice that distance).

    References:
        [EQ-RISK-DRO-001].

    """
    laws = case.laws()
    table = {
        law.name: {
            "note": law.note,
            "tv_distance_from_assumed": (
                0.0 if law.name == "assumed" else round(total_variation(case, law), 4)
            ),
            "failure_probability": {
                name: failure_probability(
                    case, x, None if law.name == "assumed" else law
                )
                for name, x in designs.items()
            },
        }
        for law in laws
    }
    return {"designs": designs, "laws": table}


def ambiguity_sweep(
    case: Case,
    n: int,
    replicate: int,
    tv_radii: Sequence[float],
    kl_radii: Sequence[float],
) -> dict[str, Any]:
    """Solve the worst-case-mean design on one batch for a range of radii.

    The L1 radius ``rho`` bounds ``||q - p||_1`` (total variation ``rho / 2``).
    Nothing here calibrates the radius or gives it a confidence level; the
    sweep shows how the decision and its reliability depend on it.

    References:
        [EQ-RISK-DRO-001], [EQ-RISK-DRO-002].

    """
    provider = make_provider(case)
    batch = provider.draw(n, partition="optimization", replicate=replicate)
    laws = case.laws()
    rows = []
    for kind, radii in (("tv", tv_radii), ("kl", kl_radii)):
        for rho in radii:
            s = solve_objective(case, "dro", batch, dro=(kind, rho))
            rows.append(
                {
                    "kind": kind,
                    "radius": rho,
                    "x": s.x,
                    "model_calls": s.model_calls,
                    "wall_s": s.wall_s,
                    "cost_term": case.cost * s.x,
                    "population_mean_loss": population_mean(case, s.x),
                    "failure_probability": {
                        law.name: failure_probability(
                            case, s.x, None if law.name == "assumed" else law
                        )
                        for law in laws
                    },
                }
            )
    return {"n_scenarios": n, "replicate": replicate, "rows": rows}


# ----------------------------------------------------------------------------
# Study 5: adaptive effort in verifying a failure probability
# ----------------------------------------------------------------------------


def hoeffding_plan(half_width: float, confidence: float = CONFIDENCE) -> int:
    """Return the fixed sample size ``ceil(log(2 / alpha) / (2 h^2))``.

    For draws in ``[0, 1]`` Hoeffding's inequality gives a two-sided interval
    of half-width ``h`` for every probability (classical, not read).

    References:
        No mathematical equation is evaluated.

    """
    alpha = 1.0 - confidence
    return math.ceil(math.log(2.0 / alpha) / (2.0 * half_width * half_width))


def _failure_sampler(
    case: LinearGaussianCase, x: float, seed: int
) -> Callable[[], float]:
    """Return a draw of the failure indicator of the design ``x``.

    Each draw costs one model call: the scenario is a fresh Gaussian input.
    """
    gen = RandomStream(seed).generator()
    counter = ModelCounter()
    margin = case.model(counter)

    def draw() -> float:
        xi = case.sigma * gen.gauss(0.0, 1.0)
        return 1.0 if margin(x, xi) > 0.0 else 0.0

    return draw


def adaptive_study(
    case: LinearGaussianCase,
    designs: dict[str, float],
    half_widths: Sequence[float],
    replicates: int,
    batch_size: int,
    max_samples: int,
    naive_replicates: int | None = None,
) -> list[dict[str, Any]]:
    """Compare a fixed plan, a confidence sequence and a naive Wilson rule.

    For every design the true failure probability is known exactly, so
    coverage is measured. The confidence sequence and the naive rule look
    after every ``batch_size`` draws; the naive Wilson interval is recomputed
    at each look and the run stops at the first one narrow enough. The naive
    rule is a contrast and has no validity guarantee after stopping.

    References:
        [EQ-MEAS-PLAN-031], [REF-WAUDBY-SMITH-RAMDAS-2024].

    """
    rows = []
    naive_total = replicates if naive_replicates is None else naive_replicates
    for d_index, (name, x) in enumerate(designs.items()):
        p = failure_probability(case, x)
        for h_index, h in enumerate(half_widths):
            fixed_n = hoeffding_plan(h)
            cs_n: list[int] = []
            cs_cover = 0
            cs_met = 0
            cs_wall = 0.0
            for r in range(replicates):
                seed = derive_seed(ADAPTIVE_SEED, "cs", d_index, h_index, r)
                draw = _failure_sampler(case, x, seed)
                t0 = time.perf_counter()
                res = sequential_bounded_mean(
                    draw,
                    bounds=(0.0, 1.0),
                    target_half_width=h,
                    max_samples=max_samples,
                    batch_size=batch_size,
                )
                cs_wall += time.perf_counter() - t0
                cs_n.append(res.n)
                cs_cover += res.lower <= p <= res.upper
                cs_met += res.target_met
            naive_n: list[int] = []
            naive_cover = 0
            naive_wall = 0.0
            for r in range(naive_total):
                seed = derive_seed(ADAPTIVE_SEED, "naive", d_index, h_index, r)
                draw = _failure_sampler(case, x, seed)
                t0 = time.perf_counter()
                hits = 0
                count = 0
                low, high = 0.0, 1.0
                while count < max_samples:
                    for _ in range(min(batch_size, max_samples - count)):
                        hits += int(draw())
                        count += 1
                    interval = wilson_score_interval(hits, count, confidence=CONFIDENCE)
                    low, high = interval.lower, interval.upper
                    if 0.5 * (high - low) <= h:
                        break
                naive_wall += time.perf_counter() - t0
                naive_n.append(count)
                naive_cover += low <= p <= high
            ratio = (math.fsum(cs_n) / replicates) / fixed_n
            rows.append(
                {
                    "design": name,
                    "x": x,
                    "true_failure_probability": p,
                    "half_width_target": h,
                    "replicates": replicates,
                    "fixed_hoeffding_n": fixed_n,
                    "cs_mean_n": math.fsum(cs_n) / replicates,
                    "cs_max_n": max(cs_n),
                    "cs_target_met_share": cs_met / replicates,
                    "cs_coverage": cs_cover / replicates,
                    "cs_cost_ratio_vs_fixed": ratio,
                    "cost_advantage": (
                        "sequential cheaper than the fixed plan"
                        if ratio < 1.0
                        else "advantage disappears: sequential needs more draws"
                    ),
                    "cs_wall_s_per_run": cs_wall / replicates,
                    "naive_replicates": naive_total,
                    "naive_wilson_mean_n": math.fsum(naive_n) / naive_total,
                    "naive_wilson_coverage": naive_cover / naive_total,
                    "naive_wall_s_per_run": naive_wall / naive_total,
                    "note": "naive_wilson is not valid after adaptive stopping",
                }
            )
    return rows


# ----------------------------------------------------------------------------
# The whole study
# ----------------------------------------------------------------------------


def _case_definition(case: Case) -> dict[str, Any]:
    d = {k: getattr(case, k) for k in case.__dataclass_fields__}
    d["laws"] = [{"name": law.name, "note": law.note} for law in case.laws()]
    return d


def run_study(
    *,
    sizes: Sequence[int] = (50, 200, 800),
    replicates: int = 30,
    n_holdout: int = 4000,
    adaptive_replicates: int = 20,
    naive_replicates: int = 400,
    adaptive_half_widths: Sequence[float] = (0.03, 0.02),
    adaptive_batch: int = 200,
    adaptive_max: int = 40000,
    include_case_s: bool = True,
    command: str = "python benchmarks/case_b4_budgeted_design.py",
    profile: str = "full",
) -> dict[str, Any]:
    """Run every study and return the report dictionary.

    References:
        [EQ-OPT-SAA-001], [EQ-RISK-CVAR-001].

    """
    started = time.perf_counter()
    case_a = LinearGaussianCase()
    case_s = QuadraticLoadCase()
    objectives_a = (
        "deterministic",
        "saa_mean",
        "cvar",
        "chance",
        "robust_box",
        "gauss_plugin",
    )
    objectives_s = ("deterministic", "saa_mean", "cvar", "chance")
    exact = exact_checks(case_a)
    refs_a = dict(exact["closed_form"])
    refs_s = {o: reference_optimum(case_s, o) for o in objectives_s}

    rows = replicated_designs(case_a, objectives_a, sizes, replicates, refs_a)
    if include_case_s:
        rows += replicated_designs(case_s, objectives_s, sizes, replicates, refs_s)

    largest = max(sizes)
    reports: dict[str, Any] = {}
    cases = [(case_a, objectives_a)] + (
        [(case_s, objectives_s)] if include_case_s else []
    )
    traces: dict[str, Any] = {}
    digests: dict[str, str] = {}
    for case, objectives in cases:
        provider = make_provider(case)
        batch = provider.draw(largest, partition="optimization", replicate=0)
        digests[f"{case.name}:optimization:0:{largest}"] = batch.digest()
        digests[f"{case.name}:holdout:0:{n_holdout}"] = provider.draw(
            n_holdout, partition="holdout", replicate=0
        ).digest()
        designs: dict[str, float] = {}
        for objective in objectives:
            trace: list[tuple[float, float]] = []
            sv = solve_objective(case, objective, batch, trace=trace)
            designs[objective] = sv.x
            if objective in ("saa_mean", "cvar"):
                traces[f"{case.name}:{objective}"] = trace
        reports[case.name] = {
            "holdout": holdout_check(case, designs, n_holdout),
            "law_sensitivity": law_sensitivity(case, designs),
            "ambiguity": ambiguity_sweep(
                case,
                200,
                0,
                (0.0, 0.1, 0.2, 0.4, 0.8),
                (0.0, 0.02, 0.1, 0.3),
            ),
        }
    adaptive = adaptive_study(
        case_a,
        {
            k: exact["closed_form"][k]
            for k in ("deterministic", "saa_mean", "chance", "cvar")
        },
        adaptive_half_widths,
        adaptive_replicates,
        adaptive_batch,
        adaptive_max,
        naive_replicates,
    )
    populations = {
        "A": {
            "reference_decisions": refs_a,
            "population_mean_at_reference": {
                k: case_a.closed_form_mean(v) for k, v in refs_a.items()
            },
            "population_cvar_at_reference": {
                k: case_a.closed_form_cvar(v, ALPHA_CVAR) for k, v in refs_a.items()
            },
        },
        "S": {
            "reference_decisions": refs_s,
            "kind": "numerical reference (quadrature)",
        },
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "case": "B4-budgeted-design",
        "profile": profile,
        "title": "Case B4: uncertainty-aware design under a computational budget",
        "problem_definition": {
            "decision": "cooling resource x in [0, x_max], one dimension",
            "loss": "L = cost * x + penalty * max(Y, 0)",
            "feasible_set": "0 <= x <= x_max",
            "failure_threshold": "Y > 0 (temperature above the limit)",
            "alpha_cvar": ALPHA_CVAR,
            "eps_chance": EPS_CHANCE,
            "robust_rho": ROBUST_RHO,
            "cases": {c.name: _case_definition(c) for c, _ in cases},
        },
        "units": {
            "A": {"xi": "K", "x": "W", "Y": "K", "loss": "cost units"},
            "S": {"xi": "W (heat load)", "x": "W/K", "Y": "K", "loss": "cost units"},
        },
        "assumptions": [
            "scenarios are independent draws of the stated law",
            "the stated law is an assumption; other laws are shown, not believed",
            "the model is exact up to the Newton tolerance 1e-13 relative",
            "no physical validation is claimed: synthetic inputs, generic model",
        ],
        "derivative_provider": "none: one-dimensional derivative-free searches",
        "backend": "pure Python standard library (no numpy or scipy)",
        "optimizer_settings": {
            "search": "golden section (convex) or bisection (monotone constraint)",
            "x_tolerance": 1e-6,
        },
        "linear_solver_settings": "none: no linear system is solved",
        "model_and_mesh_version": (
            "analytic A; Newton quadratic S (tolerance 1e-13); no mesh"
        ),
        "seed_lineage": {
            "root_seed": ROOT_SEED,
            "case_root_seeds": {
                "A": derive_seed(ROOT_SEED, "A"),
                "S": derive_seed(ROOT_SEED, "S"),
            },
            "derivation": "derive_seed(ROOT_SEED, case name); then the provider rule",
            "nesting": "within a replicate the batch of 50 is a prefix of 200 and 800",
            "scenario_digests": digests,
            "design_batches": "partition optimization, replicate r",
            "test_batch": "partition holdout, replicate 0",
            "adaptive_seed": ADAPTIVE_SEED,
            "tuning_partition": "unused",
        },
        "budgets": {
            "sizes": list(sizes),
            "replicates": replicates,
            "n_holdout": n_holdout,
            "adaptive_replicates": adaptive_replicates,
            "naive_replicates": naive_replicates,
            "adaptive_max_samples": adaptive_max,
            "adaptive_batch": adaptive_batch,
        },
        "failure_handling": (
            "the models are total on the feasible set; any nonfinite value would raise "
            "(policy refuse); no scenario is dropped"
        ),
        "objective_history": {
            k: [{"x": a, "f": b} for a, b in v] for k, v in traces.items()
        },
        "kkt_or_residual_evidence": {
            "meaning": (
                "one-dimensional convex problems: slopes of the population objective "
                "on both sides of each reference, the failure probability at the "
                "chance reference, and the final bracket width of every solve "
                "(studies.design_replicates.max_bracket)"
            ),
            "A": residual_evidence(case_a, refs_a),
            "S": residual_evidence(case_s, refs_s) if include_case_s else None,
            "closed_form_vs_quadrature_A": exact["difference"],
        },
        "studies": {
            "objective_labels": OBJECTIVE_LABELS,
            "exact_checks_A": exact,
            "populations": populations,
            "design_replicates": rows,
            "cases": reports,
            "adaptive_effort": adaptive,
        },
        "validation_plan": (
            "exact scoring of every decision (quadrature or survival function); one "
            "independent holdout batch with a Clopper-Pearson bound; the confidence "
            "sequence is used only for draws in [0, 1] with a common mean"
        ),
        "unresolved_findings": [
            "two-phase importance sampling with a surrogate is not studied",
            "the nonlinear case has no confidence-sequence study",
            "the ambiguity radius is not calibrated; only a sweep is shown",
        ],
        "command": command,
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
        },
        "timing_seconds": {"total": time.perf_counter() - started},
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Run the study from the command line and write the JSON report.

    References:
        No mathematical equation is evaluated.

    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    if args.quick:
        report = run_study(
            sizes=(50, 200),
            replicates=4,
            n_holdout=500,
            adaptive_replicates=2,
            naive_replicates=20,
            adaptive_half_widths=(0.03,),
            adaptive_max=6000,
            command="python benchmarks/case_b4_budgeted_design.py --quick",
            profile="quick",
        )
    else:
        report = run_study()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
