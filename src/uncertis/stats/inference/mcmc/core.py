"""Generic Markov chain Monte Carlo, convergence diagnostics, and Laplace.

Everything here needs only a log-density callable ``log p(x)`` known up to an
additive constant, so the module is reusable by any higher layer (nonlinear
calibration, hierarchical models, or plain teaching examples).

Samplers
    :func:`random_walk_metropolis` uses a fixed Gaussian proposal covariance.
    :func:`adaptive_metropolis` learns that covariance from the chain history
    (Haario, Saksman, and Tamminen, 2001) **only during warm-up**. The proposal
    is frozen when warm-up ends, so every kept draw comes from one
    time-homogeneous Metropolis kernel whose stationary law is the target. The
    kept chain is therefore an ordinary Markov chain and the standard
    diagnostics below apply without the extra ergodicity theory that perpetual
    adaptation would require.

Diagnostics
    Split ``R-hat`` (Gelman and Rubin, 1992; BDA3 Section 11.4), the
    rank-normalized and folded ``R-hat`` of Vehtari et al. (2021), the effective
    sample size from Geyer's initial monotone sequence computed on *split*
    chains, the bulk and tail effective sample sizes of Vehtari et al. (2021),
    the Monte Carlo standard errors of the mean and of quantiles, and
    posterior summaries. The samplers check the recommendations of Vehtari et
    al. (2021) after every run (rank-normalized ``R-hat <= 1.01``, bulk-ESS
    and tail-ESS of at least 100 per chain) and report violations through
    :class:`ConvergenceWarning` and the result's ``warnings`` tuple.

Approximation
    :func:`laplace_approximation` finds the mode by BFGS and uses the inverse
    Hessian of ``-log p`` as a Gaussian covariance; gradient and Hessian come
    from forward-mode automatic differentiation when the log-density accepts
    :class:`~uncertis.numerics.Dual` numbers (or from reverse mode and the
    forward-over-reverse Hessian with ``gradient="reverse"`` or
    ``"auto-reverse"``), and from finite differences otherwise (recorded in
    ``gradient_method`` and ``hessian_method``).
"""

from __future__ import annotations

import math
import operator
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from statistics import NormalDist

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._checks import known_number
from uncertis.core._dense import symmetric_part as _average_transpose
from uncertis.core.random_streams import RandomStream, resolve_stream
from uncertis.core.validation import (
    require_finite_real,
    require_non_negative_integer,
)
from uncertis.numerics import (
    GRADIENT_OPTIONS,
    AutodiffUnsupportedError,
    Dual,
    ReverseVariable,
    reverse_value_and_gradient,
    reverse_value_gradient_and_hessian,
    value_and_gradient,
    value_gradient_and_hessian,
)
from uncertis.numerics.linalg import (
    Matrix,
    Vector,
    as_vector,
    cholesky,
    inverse_spd,
    log_det_spd,
    matvec,
    solve_lower,
    symmetrize,
)
from uncertis.numerics.optimize import (
    OptimizationResult,
    central_gradient,
    central_hessian,
    minimize_bfgs,
)
from uncertis.stats.descriptive import median, quantile, ranks
from uncertis.stats.distributions import Beta

LogDensity = Callable[[Vector], float]

_STANDARD_NORMAL = NormalDist()
_LOG_TWO_PI = math.log(2.0 * math.pi)
DEFAULT_PROBABILITIES = (0.05, 0.5, 0.95)
RHAT_THRESHOLD = 1.01
ESS_PER_CHAIN_THRESHOLD = 100.0
# Largest Newton decrement g' H^-1 g at a point accepted as the mode: the
# log-density there is within half of it of its maximum, and the point is
# within its square root, in units of the standard deviations.
_MODE_DECREMENT = 1e-10
_MODE_NEWTON_STEPS = 50
# Phi(-1) and Phi(1): the +-1 standard-deviation levels used by the quantile
# MCSE of Vehtari et al. (2021, Section 4.4).
_ONE_SIGMA_LEVELS = (_STANDARD_NORMAL.cdf(-1.0), _STANDARD_NORMAL.cdf(1.0))


class ConvergenceWarning(UserWarning):
    """A Markov chain Monte Carlo run failed a convergence diagnostic.

    Emitted by the samplers (and listed in the result's ``warnings`` tuple)
    when the rank-normalized ``R-hat`` exceeds 1.01, the bulk or tail
    effective sample size is below 100 per chain, or, for Hamiltonian
    samplers, when trajectories diverged, the energy Bayesian fraction of
    missing information is below 0.3, or the tree depth saturated.

    References:
        [REF-VEHTARI-ETAL-2021], [REF-BETANCOURT-2017].

    """


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class MarkovChain:
    """Kept draws of one Markov chain after warm-up and thinning.

    Args:
        samples: Kept state vectors in iteration order.
        log_density: Target log-density at each kept state.
        acceptance_rate: Fraction of accepted proposals after warm-up.
        warmup_acceptance_rate: Fraction accepted during warm-up (``nan`` when
            there was no warm-up).
        proposal_covariance: Proposal covariance used for every kept draw.
        evaluations: Log-density evaluations spent by this chain.
        seed: Seed of the random stream that drove the chain.

    References:
        [REF-ROBERT-CASELLA-2004, Chapter 7], [REF-GELMAN-ETAL-2013, Ch. 11].

    """

    samples: tuple[Vector, ...]
    log_density: tuple[float, ...]
    acceptance_rate: float
    warmup_acceptance_rate: float
    proposal_covariance: Matrix
    evaluations: int
    seed: int

    @_source(
        "REF-GELMAN-ETAL-2013",
        where="Section 11.4",
        review="locator_checked",
        relation="background",
        note="Locator read in the archived open-access copy (sites.stat.columbia.edu).",
    )
    def column(self, index: int) -> tuple[float, ...]:
        """Return the draws of one coordinate.

        Args:
            index: Zero-based coordinate index.

        Returns:
            Scalar draws in iteration order.

        Raises:
            IndexError: If ``index`` is out of range.

        References:
            [REF-GELMAN-ETAL-2013, Section 11.4]. No equation is evaluated.

        """
        if not self.samples or not 0 <= index < len(self.samples[0]):
            raise IndexError("coordinate index out of range")
        return tuple(sample[index] for sample in self.samples)


@dataclass(frozen=True, slots=True)
class ParameterSummary:
    """Posterior summary and convergence evidence for one scalar quantity.

    Args:
        name: Quantity label.
        mean: Pooled posterior mean estimate.
        standard_deviation: Pooled sample standard deviation.
        quantiles: ``(probability, value)`` pairs (type-7 quantiles).
        mcse_mean: Monte Carlo standard error of the mean.
        effective_sample_size: Multi-chain effective sample size.
        split_rhat: Classical split potential scale reduction factor.
        rank_normalized_rhat: Maximum of the bulk and folded (tail)
            rank-normalized split ``R-hat``.
        bulk_effective_sample_size: ESS of the rank-normalized split chains
            (``None`` when not computed).
        tail_effective_sample_size: Minimum ESS of the 5 % and 95 % quantile
            indicators (``None`` when not computed).
        mcse_quantiles: ``(probability, MCSE)`` pairs for the summarized
            quantiles.

    References:
        [REF-VEHTARI-ETAL-2021], [REF-GELMAN-ETAL-2013, Section 11.5].

    """

    name: str
    mean: float
    standard_deviation: float
    quantiles: tuple[tuple[float, float], ...]
    mcse_mean: float
    effective_sample_size: float
    split_rhat: float
    rank_normalized_rhat: float
    bulk_effective_sample_size: float | None = None
    tail_effective_sample_size: float | None = None
    mcse_quantiles: tuple[tuple[float, float], ...] = ()

    @_equation("EQ-STAT-QUANT-001")
    @_source("REF-HYNDMAN-FAN-1996", where=None, relation="background")
    def quantile(self, probability: float) -> float:
        """Return a stored quantile.

        Args:
            probability: One of the summarized probability levels.

        Returns:
            Quantile value.

        Raises:
            KeyError: If the level was not summarized.

        References:
            [EQ-STAT-QUANT-001], [REF-HYNDMAN-FAN-1996].

        """
        for level, value in self.quantiles:
            if abs(level - probability) <= 1e-12:
                return value
        raise KeyError(f"quantile {probability} was not summarized")


@dataclass(frozen=True, slots=True)
class MCMCResult:
    """Several Markov chains targeting the same distribution.

    Args:
        chains: Chains with equal length and dimension.
        names: Distinct coordinate names.
        algorithm: Sampler label.
        warmup: Discarded warm-up iterations per chain.
        thin: Thinning interval applied after warm-up.
        warnings: Convergence-diagnostic messages recorded by the sampler
            (empty when every check passed or none was run).

    Raises:
        ValueError: If chains are empty or have inconsistent shapes, or names
            are repeated or of the wrong length.

    References:
        [REF-GELMAN-ETAL-2013, Chapter 11], [REF-ROBERT-CASELLA-2004, Ch. 7].

    """

    chains: tuple[MarkovChain, ...]
    names: tuple[str, ...]
    algorithm: str
    warmup: int
    thin: int
    warnings: tuple[str, ...] = ()

    @_source(
        "REF-GELMAN-ETAL-2013",
        where="Section 11.4",
        review="locator_checked",
        relation="background",
        note="Locator read in the archived open-access copy (sites.stat.columbia.edu).",
    )
    def __post_init__(self) -> None:
        """Validate chain shapes and coordinate names.

        References:
            [REF-GELMAN-ETAL-2013, Section 11.4]. No equation is evaluated.

        """
        chains = tuple(self.chains)
        if not chains:
            raise ValueError("at least one chain is required")
        length = len(chains[0].samples)
        if length == 0:
            raise ValueError("chains must contain at least one kept draw")
        dimension = len(chains[0].samples[0])
        for chain in chains:
            if len(chain.samples) != length:
                raise ValueError("all chains must have the same number of draws")
            if any(len(sample) != dimension for sample in chain.samples):
                raise ValueError("all draws must have the same dimension")
        names = tuple(self.names)
        if len(names) != dimension:
            raise ValueError("names must match the chain dimension")
        if len(set(names)) != len(names):
            raise ValueError("names must be distinct")
        object.__setattr__(self, "chains", chains)
        object.__setattr__(self, "names", names)
        object.__setattr__(self, "warnings", tuple(self.warnings))

    @property
    @_source("REF-ROBERT-CASELLA-2004", where="Chapter 7", relation="background")
    def dimension(self) -> int:
        """Return the state dimension.

        References:
            [REF-ROBERT-CASELLA-2004, Chapter 7]. No equation is evaluated.

        """
        return len(self.names)

    @property
    @_source(
        "REF-GELMAN-ETAL-2013",
        where="Section 11.4",
        review="locator_checked",
        relation="background",
        note="Locator read in the archived open-access copy (sites.stat.columbia.edu).",
    )
    def draws_per_chain(self) -> int:
        """Return the number of kept draws in each chain.

        References:
            [REF-GELMAN-ETAL-2013, Section 11.4]. No equation is evaluated.

        """
        return len(self.chains[0].samples)

    @property
    @_source("REF-ROBERTS-ROSENTHAL-2001", where=None, relation="background")
    def acceptance_rate(self) -> float:
        """Return the mean post-warm-up acceptance rate across chains.

        References:
            [REF-ROBERTS-ROSENTHAL-2001]. No equation is evaluated.

        """
        return math.fsum(c.acceptance_rate for c in self.chains) / len(self.chains)

    @property
    @_source("REF-ROBERT-CASELLA-2004", where="Chapter 7", relation="background")
    def evaluations(self) -> int:
        """Return the total number of log-density evaluations.

        References:
            [REF-ROBERT-CASELLA-2004, Chapter 7]. No equation is evaluated.

        """
        return sum(chain.evaluations for chain in self.chains)

    @_source(
        "REF-UNCERTIS-API",
        where="docs/references.md#ref-uncertis-api",
        relation="background",
    )
    def index(self, parameter: int | str) -> int:
        """Resolve a coordinate name or index.

        Args:
            parameter: Coordinate name or zero-based index.

        Returns:
            Zero-based index.

        Raises:
            KeyError: If the name is unknown.
            IndexError: If the index is out of range.

        References:
            Project API policy [REF-UNCERTIS-API]. No equation is evaluated.

        """
        if isinstance(parameter, str):
            if parameter not in self.names:
                raise KeyError(f"unknown parameter {parameter!r}")
            return self.names.index(parameter)
        if not 0 <= parameter < self.dimension:
            raise IndexError("parameter index out of range")
        return parameter

    @_source(
        "REF-GELMAN-ETAL-2013",
        where="Section 11.4",
        review="locator_checked",
        relation="background",
        note="Locator read in the archived open-access copy (sites.stat.columbia.edu).",
    )
    def chain_columns(self, parameter: int | str) -> tuple[tuple[float, ...], ...]:
        """Return one coordinate as a tuple of per-chain draw sequences.

        Args:
            parameter: Coordinate name or index.

        Returns:
            Per-chain scalar draws, suitable for the diagnostics functions.

        References:
            [REF-GELMAN-ETAL-2013, Section 11.4]. No equation is evaluated.

        """
        index = self.index(parameter)
        return tuple(chain.column(index) for chain in self.chains)

    @_source(
        "REF-GELMAN-ETAL-2013",
        where="Section 11.4",
        review="locator_checked",
        relation="background",
        note="Locator read in the archived open-access copy (sites.stat.columbia.edu).",
    )
    def pooled(self) -> tuple[Vector, ...]:
        """Return all kept draws of all chains, chain after chain.

        References:
            [REF-GELMAN-ETAL-2013, Section 11.4]. No equation is evaluated.

        """
        return tuple(sample for chain in self.chains for sample in chain.samples)

    @_equation("EQ-MC-MEAN-001")
    @_source("REF-ROBERT-CASELLA-2004", where="Chapter 7", relation="background")
    def mean(self) -> Vector:
        """Return the pooled posterior mean vector.

        Equation:
            [EQ-MC-MEAN-001].

        References:
            [REF-ROBERT-CASELLA-2004, Chapter 7].

        """
        pooled = self.pooled()
        return tuple(
            _pooled_mean([sample[i] for sample in pooled])
            for i in range(self.dimension)
        )

    @_equation("EQ-MC-VAR-001")
    @_source("REF-ROBERT-CASELLA-2004", where="Chapter 7", relation="background")
    def covariance(self) -> Matrix:
        """Return the pooled unbiased sample covariance matrix.

        Each entry is formed on draws divided by a power of two per
        coordinate, so draws of any magnitude whose covariance is
        representable give it.

        Raises:
            ValueError: If fewer than two draws are available, or a variance
                or covariance is outside the double range (a variance that
                underflows to zero is refused rather than reported as zero).

        Equation:
            [EQ-MC-VAR-001].

        References:
            [REF-ROBERT-CASELLA-2004, Chapter 7].

        """
        pooled = self.pooled()
        if len(pooled) < 2:
            raise ValueError("covariance requires at least two draws")
        center = self.mean()
        return _sample_covariance(pooled, center)

    @_equation("EQ-MCMC-ESS-001")
    @_equation("EQ-MCMC-MCSE-001")
    @_equation("EQ-MCMC-RHAT-001")
    @_equation("EQ-MCMC-RHAT-002")
    @_source(
        "REF-GELMAN-ETAL-2013",
        where="Section 11.5",
        review="locator_checked",
        relation="background",
        note="Locator read in the archived open-access copy (sites.stat.columbia.edu).",
    )
    @_source(
        "REF-VEHTARI-ETAL-2021",
        where="Sections 4.1–4.3 (author manuscript)",
        review="locator_checked",
        relation="background",
    )
    def summary(
        self, probabilities: Sequence[float] = DEFAULT_PROBABILITIES
    ) -> tuple[ParameterSummary, ...]:
        """Summarize every coordinate with moments, quantiles, and diagnostics.

        Args:
            probabilities: Quantile levels in ``[0, 1]``.

        Returns:
            One :class:`ParameterSummary` per coordinate.

        Raises:
            ValueError: If chains have fewer than four draws.

        Equation:
            [EQ-MCMC-RHAT-001], [EQ-MCMC-RHAT-002], [EQ-MCMC-ESS-001],
            [EQ-MCMC-MCSE-001].

        References:
            [REF-VEHTARI-ETAL-2021], [REF-GELMAN-ETAL-2013, Section 11.5].

        """
        return tuple(
            summarize_draws(
                self.chain_columns(index), name=name, probabilities=probabilities
            )
            for index, name in enumerate(self.names)
        )

    @_source("REF-ROBERT-CASELLA-2004", where="Chapter 7", relation="background")
    def transformed(
        self,
        function: Callable[[Vector], Sequence[float]],
        names: Sequence[str],
        *,
        algorithm: str | None = None,
    ) -> MCMCResult:
        """Map every draw through a deterministic function.

        A deterministic function of a Markov chain is a valid sample of the
        push-forward law, so diagnostics can be recomputed on the new scale.
        The stored log-density trace is left on the original sampling scale.

        Args:
            function: Map from a state vector to a new vector.
            names: Names of the output coordinates.
            algorithm: Optional replacement label.

        Returns:
            New result with transformed draws.

        References:
            [REF-ROBERT-CASELLA-2004, Chapter 7]. No new equation is introduced.

        """
        chains = tuple(
            MarkovChain(
                tuple(
                    as_vector(function(sample), name="transformed sample")
                    for sample in chain.samples
                ),
                chain.log_density,
                chain.acceptance_rate,
                chain.warmup_acceptance_rate,
                chain.proposal_covariance,
                chain.evaluations,
                chain.seed,
            )
            for chain in self.chains
        )
        return MCMCResult(
            chains,
            tuple(names),
            self.algorithm if algorithm is None else algorithm,
            self.warmup,
            self.thin,
            self.warnings,
        )


@dataclass(frozen=True, slots=True)
class LaplaceApproximation:
    """Gaussian approximation ``N(mode, H^-1)`` of a log-density.

    Args:
        mode: Located maximizer of the log-density.
        covariance: Inverse of the Hessian of ``-log p`` at ``mode``.
        log_density_at_mode: ``log p(mode)``.
        log_normalizer: Laplace estimate of ``log integral exp(log p)``.
        converged: Whether the mode search met its tolerance and the Newton
            decrement ``g' H^-1 g`` at ``mode`` is at most ``1e-10``, so the
            mode is within ``1e-5`` standard deviations of a stationary
            point whatever the scale of the parameters.
        evaluations: Log-density evaluations (search, gradients, Hessian);
            one dual-number or reverse-mode evaluation counts as one.
        optimization: Raw BFGS result (``mode`` differs from its ``x`` when
            Newton steps finished the search).
        gradient_method: ``"autodiff"`` (forward mode), ``"reverse"``,
            ``"analytic"``, or ``"finite-difference"`` (gradient used by the
            mode search).
        hessian_method: ``"autodiff"`` (forward over forward), ``"reverse"``
            (forward over reverse), or ``"finite-difference"``.
        fallback_reason: Why automatic differentiation was not used, if it
            was requested and failed (``None`` otherwise).

    References:
        [REF-TIERNEY-KADANE-1986], [REF-GELMAN-ETAL-2013, Section 4.1].

    """

    mode: Vector
    covariance: Matrix
    log_density_at_mode: float
    log_normalizer: float
    converged: bool
    evaluations: int
    optimization: OptimizationResult
    gradient_method: str = "finite-difference"
    hessian_method: str = "finite-difference"
    fallback_reason: str | None = None

    @property
    @_source("REF-TIERNEY-KADANE-1986", where=None, relation="background")
    def dimension(self) -> int:
        """Return the parameter dimension.

        References:
            [REF-TIERNEY-KADANE-1986]. No equation is evaluated.

        """
        return len(self.mode)

    @property
    @_equation("EQ-LAPLACE-001")
    @_source("REF-TIERNEY-KADANE-1986", where=None, relation="background")
    def standard_deviations(self) -> Vector:
        """Return marginal approximate posterior standard deviations.

        Equation:
            [EQ-LAPLACE-001].

        References:
            [REF-TIERNEY-KADANE-1986].

        """
        return tuple(math.sqrt(self.covariance[i][i]) for i in range(self.dimension))

    @_equation("EQ-DIST-MVN-001")
    @_equation("EQ-LAPLACE-001")
    @_source("REF-TIERNEY-KADANE-1986", where=None, relation="background")
    def log_pdf(self, x: Sequence[float]) -> float:
        """Return the normalized Gaussian log-density of the approximation.

        Args:
            x: Finite vector.

        Returns:
            ``log N(x; mode, covariance)``.

        Equation:
            [EQ-LAPLACE-001], [EQ-DIST-MVN-001].

        References:
            [REF-TIERNEY-KADANE-1986].

        """
        point = as_vector(x, name="x")
        if len(point) != self.dimension:
            raise ValueError("x must match the approximation dimension")
        lower = cholesky(self.covariance)
        white = solve_lower(
            lower, tuple(a - b for a, b in zip(point, self.mode, strict=True))
        )
        return -0.5 * (
            math.fsum(w * w for w in white)
            + self.dimension * _LOG_TWO_PI
            + log_det_spd(self.covariance)
        )

    @_equation("EQ-BAYES-POST-SAMPLE-001")
    @_equation("EQ-LAPLACE-001")
    @_source("REF-DEVROYE-1986", where="Chapter XI", relation="background")
    def sample(
        self, size: int, *, seed: int | RandomStream | None = None
    ) -> tuple[Vector, ...]:
        """Draw independent vectors from the Gaussian approximation.

        Args:
            size: Non-negative number of draws.
            seed: Integer seed or stream.

        Returns:
            Draws ``mode + L z`` with ``L L' = covariance``.

        Equation:
            [EQ-LAPLACE-001], [EQ-BAYES-POST-SAMPLE-001].

        References:
            [REF-DEVROYE-1986, Chapter XI].

        """
        count = require_non_negative_integer(size, name="size")
        generator = resolve_stream(seed).generator()
        lower = cholesky(self.covariance)
        draws: list[Vector] = []
        for _ in range(count):
            z = tuple(generator.gauss(0.0, 1.0) for _ in range(self.dimension))
            step = matvec(lower, z)
            draws.append(tuple(m + s for m, s in zip(self.mode, step, strict=True)))
        return tuple(draws)


# ---------------------------------------------------------------------------
# Samplers
# ---------------------------------------------------------------------------


@_source("REF-ROBERT-CASELLA-2004", where="Section 7.3", relation="background")
def _checked_log_density(function: LogDensity) -> LogDensity:
    """Wrap a log-density so NaN and ``+inf`` raise instead of misleading.

    References:
        [REF-ROBERT-CASELLA-2004, Section 7.3]. No equation is evaluated.

    """
    if not callable(function):
        raise TypeError("log_density must be callable")

    def checked(point: Vector) -> float:
        """Evaluate and validate one log-density value.

        References:
            [REF-ROBERT-CASELLA-2004, Section 7.3]. No equation is evaluated.

        """
        value = float(function(point))
        if math.isnan(value):
            raise ValueError("log_density returned NaN")
        if value == math.inf:
            raise ValueError("log_density returned +inf")
        return value

    return checked


@_source("REF-GELMAN-RUBIN-1992", where=None, relation="background")
def _initial_points(
    initial: Sequence[float] | Sequence[Sequence[float]], chains: int
) -> tuple[Vector, ...]:
    """Normalize one shared start or one start per chain.

    References:
        [REF-GELMAN-RUBIN-1992]. No equation is evaluated.

    """
    items: list[object] = list(initial)
    if not items:
        raise ValueError("initial must be non-empty")
    nested = [
        item
        for item in items
        if isinstance(item, Sequence) and not isinstance(item, str)
    ]
    if len(nested) == len(items):
        points = tuple(as_vector(item, name="initial point") for item in nested)
        if len(points) != chains:
            raise ValueError("provide one initial point per chain")
        dimension = len(points[0])
        if dimension == 0 or any(len(point) != dimension for point in points):
            raise ValueError("initial points must share a positive dimension")
        return points
    point = as_vector(items, name="initial")
    return tuple(point for _ in range(chains))


@_source("REF-GOLUB-VANLOAN-2013", where="Section 4.2", relation="background")
def _checked_covariance(
    covariance: Sequence[Sequence[float]], dimension: int
) -> Matrix:
    """Validate a symmetric positive-definite proposal covariance.

    References:
        [REF-GOLUB-VANLOAN-2013, Section 4.2]. No equation is evaluated.

    """
    matrix = symmetrize(covariance, name="proposal_covariance")
    if len(matrix) != dimension:
        raise ValueError("proposal_covariance must match the state dimension")
    try:
        cholesky(matrix)
    except ValueError as error:
        raise ValueError("proposal_covariance must be positive definite") from error
    return matrix


@_equation("EQ-MC-VAR-001")
@_source("REF-ROBERT-CASELLA-2004", where="Chapter 3", relation="background")
def _sample_covariance(points: Sequence[Vector], center: Vector) -> Matrix:
    """Return the unbiased sample covariance about a given center.

    References:
        [EQ-MC-VAR-001], [REF-ROBERT-CASELLA-2004, Chapter 3].

    """
    dimension = len(center)
    count = len(points)
    columns: list[list[float]] = []
    exponents: list[int] = []
    for i in range(dimension):
        shift = _binary_exponent(max(abs(point[i]) for point in points))
        mid = math.ldexp(center[i], -shift)
        columns.append([math.ldexp(point[i], -shift) - mid for point in points])
        exponents.append(shift)
    entries = [[0.0] * dimension for _ in range(dimension)]
    for i in range(dimension):
        for j in range(i, dimension):
            raw = math.fsum(map(operator.mul, columns[i], columns[j])) / (count - 1)
            entries[i][j] = entries[j][i] = _restore_scale(
                raw, exponents[i] + exponents[j], allow_underflow=i != j
            )
    return tuple(tuple(row) for row in entries)


@_equation("EQ-MCMC-AM-001")
@_equation("EQ-MCMC-MH-001")
@_source("REF-HAARIO-SAKSMAN-TAMMINEN-2001", where=None, relation="background")
@_source(
    "REF-METROPOLIS-ETAL-1953",
    where="Eq. (6)",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived open-access copy (www.osti.gov).",
)
def _run_chain(
    log_density: LogDensity,
    start: Vector,
    *,
    draws: int,
    warmup: int,
    thin: int,
    covariance: Matrix,
    adapt: bool,
    scale: float,
    regularization: float,
    adaptation_start: int,
    adaptation_interval: int,
    stream: RandomStream,
) -> MarkovChain:
    """Run one random-walk Metropolis chain, optionally adapting in warm-up.

    The proposal is ``x' = x + L z`` with ``z ~ N(0, I)`` and ``L L' = C``. The
    move is accepted when ``log U < log p(x') - log p(x)``. With ``adapt``, the
    covariance becomes ``s_d (Cov(history) + eps I)`` during warm-up only.

    References:
        [EQ-MCMC-MH-001], [EQ-MCMC-AM-001], [REF-METROPOLIS-ETAL-1953, Eq. (6)],
        [REF-HAARIO-SAKSMAN-TAMMINEN-2001].

    """
    generator = stream.generator()
    dimension = len(start)
    gauss = generator.gauss
    uniform = generator.random
    log = math.log
    fsum = math.fsum
    mul = operator.mul
    add = operator.add
    axes = range(dimension)

    state = start
    evaluations = 1
    current = log_density(state)
    if not math.isfinite(current):
        raise ValueError("initial point must have a finite log-density")
    lower = cholesky(covariance)
    proposal_covariance = covariance
    running_mean = list(state)
    scatter = [[0.0] * dimension for _ in range(dimension)]
    history = 1
    warm_accepted = 0
    kept_accepted = 0
    samples: list[Vector] = []
    trace: list[float] = []
    total = warmup + draws * thin
    for iteration in range(total):
        z = [gauss(0.0, 1.0) for _ in axes]
        # ``lower`` is dimension x dimension and ``z`` has ``dimension``
        # entries, so ``matvec``'s length check cannot fire; the rows are the
        # same exactly rounded ``fsum`` of products ``matvec`` takes.
        proposal = tuple(map(add, state, [fsum(map(mul, row, z)) for row in lower]))
        evaluations += 1
        proposed = log_density(proposal)
        accepted = log(1.0 - uniform()) < proposed - current
        if accepted:
            state, current = proposal, proposed
        if iteration < warmup:
            warm_accepted += accepted
            if adapt:
                history += 1
                delta = [state[i] - running_mean[i] for i in range(dimension)]
                for i in range(dimension):
                    running_mean[i] += delta[i] / history
                after = [state[i] - running_mean[i] for i in range(dimension)]
                for i in range(dimension):
                    for j in range(dimension):
                        scatter[i][j] += delta[i] * after[j]
                if (
                    history >= adaptation_start
                    and (iteration + 1) % adaptation_interval == 0
                ):
                    candidate = tuple(
                        tuple(
                            scale
                            * (
                                0.5 * (scatter[i][j] + scatter[j][i]) / (history - 1)
                                + (regularization if i == j else 0.0)
                            )
                            for j in range(dimension)
                        )
                        for i in range(dimension)
                    )
                    try:
                        lower = cholesky(candidate)
                        proposal_covariance = candidate
                    except ValueError:
                        pass
        else:
            kept_accepted += accepted
            if (iteration - warmup + 1) % thin == 0:
                samples.append(state)
                trace.append(current)
    kept_iterations = draws * thin
    return MarkovChain(
        tuple(samples),
        tuple(trace),
        kept_accepted / kept_iterations,
        warm_accepted / warmup if warmup else math.nan,
        proposal_covariance,
        evaluations,
        stream.seed,
    )


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _validate_run(
    draws: int, warmup: int, chains: int, thin: int
) -> tuple[int, int, int, int]:
    """Validate run-length arguments.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

    """
    checked_draws = require_non_negative_integer(draws, name="draws")
    checked_warmup = require_non_negative_integer(warmup, name="warmup")
    checked_chains = require_non_negative_integer(chains, name="chains")
    checked_thin = require_non_negative_integer(thin, name="thin")
    if checked_draws == 0:
        raise ValueError("draws must be positive")
    if checked_chains == 0:
        raise ValueError("chains must be positive")
    if checked_thin == 0:
        raise ValueError("thin must be positive")
    return checked_draws, checked_warmup, checked_chains, checked_thin


@_source(
    "REF-UNCERTIS-API",
    where="docs/references.md#ref-uncertis-api",
    relation="background",
)
def _names(names: Sequence[str] | None, dimension: int) -> tuple[str, ...]:
    """Return coordinate names, defaulting to ``x0, x1, ...``.

    References:
        Project API policy [REF-UNCERTIS-API]. No equation is evaluated.

    """
    if names is None:
        return tuple(f"x{i}" for i in range(dimension))
    return tuple(names)


@_equation("EQ-MCMC-MH-001")
@_source("REF-HASTINGS-1970", where=None, relation="background")
@_source(
    "REF-METROPOLIS-ETAL-1953",
    where="Eq. (6)",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived open-access copy (www.osti.gov).",
)
@_source("REF-ROBERT-CASELLA-2004", where="Section 7.5", relation="background")
@_scientific_method(
    "uncertis.random_walk_metropolis", operation="stats.mcmc.posterior_sampling"
)
def random_walk_metropolis(
    log_density: LogDensity,
    initial: Sequence[float] | Sequence[Sequence[float]],
    *,
    proposal_covariance: Sequence[Sequence[float]],
    draws: int,
    warmup: int = 0,
    chains: int = 1,
    thin: int = 1,
    seed: int | RandomStream | None = None,
    names: Sequence[str] | None = None,
    check_convergence: bool = True,
) -> MCMCResult:
    """Sample a log-density by random-walk Metropolis with a Gaussian proposal.

    Args:
        log_density: Target ``log p(x)`` up to a constant; ``-inf`` marks
            states outside the support (always rejected).
        initial: One start shared by all chains, or one start per chain.
        proposal_covariance: Symmetric positive-definite proposal covariance.
        draws: Kept draws per chain.
        warmup: Discarded initial iterations per chain.
        chains: Number of independent chains, seeded by ``RandomStream.spawn``.
        thin: Keep every ``thin``-th post-warm-up state.
        seed: Integer seed or stream; ``None`` is not reproducible.
        names: Optional coordinate names.
        check_convergence: Run :func:`convergence_warnings` on the draws and
            emit each finding as a :class:`ConvergenceWarning`.

    Returns:
        Multi-chain result with acceptance rates, evaluation counts, and the
        convergence ``warnings``.

    Raises:
        TypeError: If ``log_density`` is not callable.
        ValueError: For invalid run lengths, covariance, or a start with
            non-finite log-density, or if the target returns NaN/``+inf``.

    Equation:
        [EQ-MCMC-MH-001].

    References:
        [REF-METROPOLIS-ETAL-1953, Eq. (6)], [REF-HASTINGS-1970],
        [REF-ROBERT-CASELLA-2004, Section 7.5].

    """
    checked = _checked_log_density(log_density)
    draws, warmup, chains, thin = _validate_run(draws, warmup, chains, thin)
    starts = _initial_points(initial, chains)
    dimension = len(starts[0])
    covariance = _checked_covariance(proposal_covariance, dimension)
    streams = resolve_stream(seed).spawn(chains, label="mcmc-chain")
    results = tuple(
        _run_chain(
            checked,
            start,
            draws=draws,
            warmup=warmup,
            thin=thin,
            covariance=covariance,
            adapt=False,
            scale=1.0,
            regularization=0.0,
            adaptation_start=0,
            adaptation_interval=1,
            stream=stream,
        )
        for start, stream in zip(starts, streams, strict=True)
    )
    result = MCMCResult(
        results, _names(names, dimension), "random-walk Metropolis", warmup, thin
    )
    return _with_convergence_check(result, check_convergence)


@_equation("EQ-MCMC-AM-001")
@_equation("EQ-MCMC-MH-001")
@_source("REF-HAARIO-SAKSMAN-TAMMINEN-2001", where=None, relation="background")
@_source("REF-METROPOLIS-ETAL-1953", where=None, relation="background")
@_source("REF-ROBERTS-ROSENTHAL-2001", where=None, relation="background")
@_scientific_method(
    "uncertis.adaptive_metropolis", operation="stats.inference.mcmc_sampling"
)
def adaptive_metropolis(
    log_density: LogDensity,
    initial: Sequence[float] | Sequence[Sequence[float]],
    *,
    draws: int,
    warmup: int,
    chains: int = 4,
    thin: int = 1,
    initial_covariance: Sequence[Sequence[float]] | None = None,
    scale: float | None = None,
    regularization: float = 1e-10,
    adaptation_start: int | None = None,
    adaptation_interval: int = 10,
    seed: int | RandomStream | None = None,
    names: Sequence[str] | None = None,
    check_convergence: bool = True,
) -> MCMCResult:
    """Sample by adaptive Metropolis with adaptation confined to warm-up.

    During warm-up the Gaussian proposal covariance is periodically reset to
    ``s_d (C_t + eps I)``, where ``C_t`` is the running covariance of the
    chain history (Welford update) and ``s_d = 2.38^2 / d`` by default. At the
    end of warm-up the covariance is frozen; kept draws therefore come from a
    fixed Metropolis kernel that leaves the target invariant, which is what
    makes the usual Markov-chain diagnostics valid. Each chain adapts from its
    own history only, so chains remain independent.

    Args:
        log_density: Target ``log p(x)`` up to a constant.
        initial: One start shared by all chains, or one start per chain.
        draws: Kept draws per chain.
        warmup: Adaptation-and-burn-in iterations per chain (positive).
        chains: Number of independent chains.
        thin: Keep every ``thin``-th post-warm-up state.
        initial_covariance: Proposal covariance before adaptation starts;
            defaults to ``0.01 I``.
        scale: Adaptation factor ``s_d``; defaults to ``2.38^2 / d``.
        regularization: ``eps > 0`` keeping the adapted covariance definite.
        adaptation_start: History length before adaptation starts; defaults to
            ``max(20, 10 d)``.
        adaptation_interval: Recompute the covariance every this many steps.
        seed: Integer seed or stream.
        names: Optional coordinate names.
        check_convergence: Run :func:`convergence_warnings` on the draws and
            emit each finding as a :class:`ConvergenceWarning`.

    Returns:
        Multi-chain result; each chain records its frozen proposal covariance.

    Raises:
        ValueError: For invalid arguments or a non-finite starting density.

    Equation:
        [EQ-MCMC-MH-001], [EQ-MCMC-AM-001].

    References:
        [REF-HAARIO-SAKSMAN-TAMMINEN-2001], [REF-ROBERTS-ROSENTHAL-2001],
        [REF-METROPOLIS-ETAL-1953].

    """
    checked = _checked_log_density(log_density)
    draws, warmup, chains, thin = _validate_run(draws, warmup, chains, thin)
    if warmup == 0:
        raise ValueError("adaptive_metropolis needs a positive warmup")
    starts = _initial_points(initial, chains)
    dimension = len(starts[0])
    if initial_covariance is None:
        covariance = tuple(
            tuple(0.01 if i == j else 0.0 for j in range(dimension))
            for i in range(dimension)
        )
    else:
        covariance = _checked_covariance(initial_covariance, dimension)
    factor = 2.38**2 / dimension if scale is None else scale
    factor = require_finite_real(factor, name="scale")
    if factor <= 0.0:
        raise ValueError("scale must be positive")
    epsilon = require_finite_real(regularization, name="regularization")
    if epsilon <= 0.0:
        raise ValueError("regularization must be positive")
    start_at = (
        max(20, 10 * dimension)
        if adaptation_start is None
        else require_non_negative_integer(adaptation_start, name="adaptation_start")
    )
    start_at = max(start_at, 2)
    interval = require_non_negative_integer(
        adaptation_interval, name="adaptation_interval"
    )
    if interval == 0:
        raise ValueError("adaptation_interval must be positive")
    streams = resolve_stream(seed).spawn(chains, label="mcmc-chain")
    results = tuple(
        _run_chain(
            checked,
            start,
            draws=draws,
            warmup=warmup,
            thin=thin,
            covariance=covariance,
            adapt=True,
            scale=factor,
            regularization=epsilon,
            adaptation_start=start_at,
            adaptation_interval=interval,
            stream=stream,
        )
        for start, stream in zip(starts, streams, strict=True)
    )
    result = MCMCResult(
        results, _names(names, dimension), "adaptive Metropolis", warmup, thin
    )
    return _with_convergence_check(result, check_convergence)


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------


@_source(
    "REF-GELMAN-ETAL-2013",
    where="Section 11.4",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived open-access copy (sites.stat.columbia.edu).",
)
def _validated_chains(
    chains: Sequence[Sequence[float]], *, minimum: int
) -> tuple[tuple[float, ...], ...]:
    """Materialize equal-length finite scalar chains.

    References:
        [REF-GELMAN-ETAL-2013, Section 11.4]. No equation is evaluated.

    """
    materialized = tuple(
        tuple(require_finite_real(value, name="draw") for value in chain)
        for chain in chains
    )
    if not materialized:
        raise ValueError("at least one chain is required")
    length = len(materialized[0])
    if any(len(chain) != length for chain in materialized):
        raise ValueError("all chains must have the same length")
    if length < minimum:
        raise ValueError(f"each chain needs at least {minimum} draws")
    return materialized


@_source(
    "REF-GELMAN-ETAL-2013",
    where="Section 11.4",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived open-access copy (sites.stat.columbia.edu).",
)
def _split_chains(
    chains: tuple[tuple[float, ...], ...],
) -> tuple[tuple[float, ...], ...]:
    """Split each chain into first and second halves (middle draw dropped).

    References:
        [REF-GELMAN-ETAL-2013, Section 11.4]. No equation is evaluated.

    """
    halves: list[tuple[float, ...]] = []
    for chain in chains:
        half = len(chain) // 2
        halves.append(chain[:half])
        halves.append(chain[len(chain) - half :])
    return tuple(halves)


@_source(
    "REF-UNCERTIS-API",
    where="docs/references.md#ref-uncertis-api",
    relation="background",
)
def _binary_exponent(magnitude: float) -> int:
    """Return ``e`` with ``magnitude = f 2**e`` and ``0.5 <= f < 1`` (0 for 0).

    References:
        Project API policy [REF-UNCERTIS-API]. No equation is evaluated.

    """
    return math.frexp(magnitude)[1] if magnitude > 0.0 else 0


@_source(
    "REF-UNCERTIS-API",
    where="docs/references.md#ref-uncertis-api",
    relation="background",
)
def _restore_scale(
    value: float, exponent: int, *, allow_underflow: bool = False
) -> float:
    """Return ``value * 2**exponent``, refusing a result outside the doubles.

    Statistics of draws are evaluated on draws divided by a power of two, so
    that no square leaves the double range; this restores the unit.

    Args:
        value: Finite number computed on the scaled draws.
        exponent: Binary exponent of the scale.
        allow_underflow: Return ``0.0`` instead of raising when a nonzero
            result is smaller than the smallest double.

    Returns:
        ``value * 2**exponent``, exact unless the result is subnormal.

    Raises:
        ValueError: If the result overflows the double range, or (unless
            ``allow_underflow``) is nonzero but underflows to zero.

    References:
        Project API policy [REF-UNCERTIS-API]. No equation is evaluated.

    """
    try:
        result = math.ldexp(value, exponent)
    except OverflowError as error:
        raise ValueError(
            "the result overflows the double range: it is "
            f"{value!r} * 2**{exponent} in the unit of the draws"
        ) from error
    if result == 0.0 and value != 0.0 and not allow_underflow:
        raise ValueError(
            "the result underflows the double range: it is "
            f"{value!r} * 2**{exponent} in the unit of the draws"
        )
    return result


@_equation("EQ-MCMC-RHAT-001")
@_source("REF-GELMAN-RUBIN-1992", where=None, relation="background")
def _standardized(
    chains: Sequence[Sequence[float]],
) -> tuple[list[list[float]], list[float], int]:
    """Return centered chains, chain-mean offsets, and the binary exponent.

    The draws are divided by a power of two near their largest magnitude
    (exact) and centered by their chain means, so that every square and
    product of the returned numbers is in range whatever the unit of the
    draws. The power of two makes the scaling exact: the deviations equal
    those of the unscaled draws times ``2**-exponent``.

    Args:
        chains: Equal-length finite chains with at least one draw.

    Returns:
        ``(deviations, offsets, exponent)``: each draw minus its chain mean,
        each chain mean minus the mean of the chain means, both divided by
        ``2**exponent`` (so of magnitude at most 2).

    References:
        [EQ-MCMC-RHAT-001], [REF-GELMAN-RUBIN-1992]. No new equation.

    """
    count = len(chains[0])
    shift = _binary_exponent(max(abs(v) for chain in chains for v in chain))
    unit = [[math.ldexp(v, -shift) for v in chain] for chain in chains]
    means = [math.fsum(chain) / count for chain in unit]
    grand = math.fsum(means) / len(means)
    deviations = [
        [v - mu for v in chain] for chain, mu in zip(unit, means, strict=True)
    ]
    offsets = [mu - grand for mu in means]
    return deviations, offsets, shift


@_equation("EQ-MC-MEAN-001")
def _pooled_mean(values: Sequence[float]) -> float:
    """Return the mean of finite draws without overflow in the sum.

    References:
        [EQ-MC-MEAN-001]. The arithmetic mean.

    """
    shift = _binary_exponent(max(abs(v) for v in values))
    total = math.fsum(math.ldexp(v, -shift) for v in values)
    return math.ldexp(total / len(values), shift)


@_equation("EQ-MC-VAR-001")
@_equation("EQ-MCMC-MCSE-001")
def _pooled_variance(values: Sequence[float]) -> tuple[float, int]:
    """Return the unbiased sample variance in scaled units and the exponent.

    Args:
        values: At least two finite draws.

    Returns:
        ``(variance, exponent)`` with the sample variance of ``values``
        equal to ``variance * 4**exponent``; ``variance`` is never subject
        to overflow or underflow of the squares.

    References:
        [EQ-MC-VAR-001], [EQ-MCMC-MCSE-001].

    """
    deviations, _, exponent = _standardized((values,))
    variance = math.fsum(d**2 for d in deviations[0]) / (len(values) - 1)
    return variance, exponent


@_equation("EQ-MCMC-RHAT-001")
@_source("REF-GELMAN-RUBIN-1992", where=None, relation="background")
def _potential_scale_reduction(chains: tuple[tuple[float, ...], ...]) -> float:
    """Return ``sqrt(var+ / W)`` for already split chains.

    The result does not depend on a positive factor or a shift of the draws;
    the variances are formed on deviations divided by a power of two.

    References:
        [EQ-MCMC-RHAT-001], [REF-GELMAN-RUBIN-1992].

    """
    m = len(chains)
    n = len(chains[0])
    deviations, offsets, _ = _standardized(chains)
    variances = [math.fsum(v**2 for v in chain) / (n - 1) for chain in deviations]
    within = math.fsum(variances) / m
    between = n * math.fsum(o**2 for o in offsets) / (m - 1)
    if within == 0.0:
        return math.nan if between == 0.0 else math.inf
    pooled = (n - 1) / n * within + between / n
    return math.sqrt(pooled / within)


@_equation("EQ-MCMC-RHAT-001")
@_source(
    "REF-GELMAN-ETAL-2013",
    where="Section 11.4, Eqs. (11.3)-(11.4)",
    review="equation_read",
    relation="background",
    note=(
        "Gives within- and between-chain scale estimates after splitting and "
        "their potential-scale-reduction ratio."
    ),
)
@_source("REF-GELMAN-RUBIN-1992", where=None, relation="background")
@_scientific_method(
    "uncertis.split_rhat", operation="stats.mcmc.convergence_diagnostics"
)
def split_rhat(chains: Sequence[Sequence[float]]) -> float:
    """Return the split potential scale reduction factor ``R-hat``.

    Each chain is split in half so that within-chain drift also inflates the
    statistic. Values near 1 are necessary (not sufficient) for convergence;
    a common rule is ``R-hat < 1.01`` (Vehtari et al.) or ``< 1.1`` (BDA3).

    Args:
        chains: One or more equal-length scalar chains, at least 4 draws each.

    Returns:
        ``sqrt(var+ / W)``; ``nan`` if every draw is identical.

    Raises:
        ValueError: If chains are empty, unequal, too short, or non-finite.

    Equation:
        [EQ-MCMC-RHAT-001].

    References:
        [REF-GELMAN-RUBIN-1992], [REF-GELMAN-ETAL-2013, Section 11.4].

    """
    checked = _validated_chains(chains, minimum=4)
    return _potential_scale_reduction(_split_chains(checked))


@_equation("EQ-MCMC-RHAT-002")
@_source(
    "REF-VEHTARI-ETAL-2021",
    where="Section 4.1 (author manuscript)",
    review="locator_checked",
    relation="background",
)
def _rank_normalize(
    chains: tuple[tuple[float, ...], ...],
) -> tuple[tuple[float, ...], ...]:
    """Replace pooled draws by normal scores of their average ranks.

    References:
        [EQ-MCMC-RHAT-002], [REF-VEHTARI-ETAL-2021].

    """
    pooled = [value for chain in chains for value in chain]
    size = len(pooled)
    scores = [
        _STANDARD_NORMAL.inv_cdf((rank - 0.375) / (size + 0.25))
        for rank in ranks(pooled)
    ]
    length = len(chains[0])
    return tuple(
        tuple(scores[k * length : (k + 1) * length]) for k in range(len(chains))
    )


@_equation("EQ-MCMC-RHAT-002")
@_source(
    "REF-VEHTARI-ETAL-2021",
    where="Sections 4.1–4.2 (author manuscript)",
    review="locator_checked",
    relation="background",
)
@_scientific_method(
    "uncertis.rank_normalized_rhat", operation="stats.inference.convergence_rhat"
)
def rank_normalized_rhat(chains: Sequence[Sequence[float]]) -> float:
    """Return the rank-normalized, folded split ``R-hat`` of Vehtari et al.

    Draws are split, pooled, replaced by normal scores
    ``Phi^-1((r - 3/8) / (S + 1/4))`` of their average ranks ``r``, and split
    ``R-hat`` is computed (bulk). The same is done for the folded draws
    ``|x - median(x)|`` (tail). The larger of the two is returned, which is
    robust to heavy tails and detects chains that differ only in scale.

    Args:
        chains: One or more equal-length scalar chains, at least 4 draws each.

    Returns:
        ``max(R-hat_bulk, R-hat_tail)``.

    Raises:
        ValueError: If chains are empty, unequal, too short, or non-finite.

    Equation:
        [EQ-MCMC-RHAT-002].

    References:
        [REF-VEHTARI-ETAL-2021].

    """
    checked = _split_chains(_validated_chains(chains, minimum=4))
    bulk = _potential_scale_reduction(_rank_normalize(checked))
    center = median([value for chain in checked for value in chain])
    folded = tuple(tuple(abs(value - center) for value in chain) for chain in checked)
    tail = _potential_scale_reduction(_rank_normalize(folded))
    if math.isnan(bulk) or math.isnan(tail):
        return math.nan
    return max(bulk, tail)


@_equation("EQ-MCMC-ESS-001")
@_equation("EQ-MCMC-ESS-002")
@_source(
    "REF-BURKNER-ETAL-POSTERIOR",
    where="functions ``.ess`` and ``ess_basic``",
    relation="background",
)
@_source("REF-GEYER-1992", where=None, relation="background")
@_source(
    "REF-VEHTARI-ETAL-2021",
    where="Section 3.2 (author manuscript)",
    review="locator_checked",
    relation="background",
)
@_scientific_method(
    "uncertis.core.effective_sample_size", operation="stats.mcmc.effective_sample_size"
)
def effective_sample_size(
    chains: Sequence[Sequence[float]], *, split: bool = True
) -> float:
    """Return the multi-chain effective sample size of a scalar quantity.

    By default every chain is first split into halves (the middle draw of an
    odd-length chain is dropped), as in ``ess_basic`` of stan-dev/posterior
    and Vehtari et al. (2021, Section 3.2): a chain whose first and second
    halves differ (drift, slow mixing) then gets a smaller ESS. ``split=False``
    reproduces the whole-chain estimate (``.ess`` applied to the raw chains).

    Args:
        chains: One or more equal-length scalar chains, at least 4 draws each.
        split: Split each chain in half before estimating (default).

    Returns:
        Effective sample size; ``nan`` if every draw is identical.

    Raises:
        ValueError: If chains are empty, unequal, too short, or non-finite.

    Equation:
        [EQ-MCMC-ESS-001], [EQ-MCMC-ESS-002].

    References:
        [REF-GEYER-1992], [REF-VEHTARI-ETAL-2021],
        [REF-BURKNER-ETAL-POSTERIOR, functions ``.ess`` and ``ess_basic``].

    """
    checked = _validated_chains(chains, minimum=4)
    return _ess(_split_chains(checked) if split else checked)


@_equation("EQ-MCMC-ESS-001")
@_source(
    "REF-BURKNER-ETAL-POSTERIOR",
    where="function ``.ess`` in R/convergence.R",
    relation="background",
)
@_source(
    "REF-GELMAN-ETAL-2013",
    where="Section 11.5",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived open-access copy (sites.stat.columbia.edu).",
)
@_source("REF-GEYER-1992", where=None, relation="background")
@_source(
    "REF-VEHTARI-ETAL-2021",
    where="Section 3.2 (author manuscript)",
    review="locator_checked",
    relation="background",
)
def _ess(checked: tuple[tuple[float, ...], ...]) -> float:
    """Return the Geyer effective sample size of already validated chains.

    With within-chain autocovariances ``c_{t,m}`` (divisor ``n``), ``W`` the
    mean within-chain variance and ``var+ = (n-1)/n W + B/n``, the combined
    autocorrelation is ``rho_t = 1 - (W - mean_m c_{t,m}) / var+`` and
    ``rho_0 = 1``. Geyer's initial positive sequence adds the pairs
    ``(rho_t, rho_{t+1})``, ``t`` even, while their sum is positive (lags
    ``t < n - 5``), the initial monotone sequence makes the pair sums
    non-increasing, and with the stopping lag ``T``
    ``tau = -1 + 2 sum_{t < T} rho_t + rho_T`` (``rho_T`` only when
    positive: the improved estimate of the reference code, which reduces
    the variance for antithetic chains) and ``ESS = M n / tau``. This is the
    algorithm of the ``.ess`` function of the stan-dev ``posterior``
    package, step for step; for ``n <= 5`` it gives ``tau = 2``.

    The autocovariances are formed on deviations divided by a power of two,
    so the result does not depend on a positive factor or a shift of the
    draws, however large or small. Chains are used as given (callers split
    them). Antithetic chains can
    give ``ESS > M n``; ``tau`` is bounded below by ``1 / log10(M n)`` (the
    safety bound of the reference code), so the ESS is always positive and
    at most ``M n log10(M n)``.

    Args:
        checked: Validated equal-length chains (at least two draws each).

    Returns:
        Effective sample size; ``nan`` if every draw is identical.

    Equation:
        [EQ-MCMC-ESS-001].

    References:
        [REF-GEYER-1992], [REF-VEHTARI-ETAL-2021],
        [REF-BURKNER-ETAL-POSTERIOR, function ``.ess`` in R/convergence.R],
        [REF-GELMAN-ETAL-2013, Section 11.5].

    """
    m = len(checked)
    n = len(checked[0])
    centered, offsets, _ = _standardized(checked)

    def mean_autocovariance(lag: int) -> float:
        """Return the chain-averaged biased autocovariance at one lag.

        References:
            [EQ-MCMC-ESS-001], [REF-GEYER-1992].

        """
        sums = (sum(map(operator.mul, c[: n - lag], c[lag:])) for c in centered)
        return math.fsum(sums) / (n * m)

    within = mean_autocovariance(0) * n / (n - 1)
    pooled = within * (n - 1) / n
    if m > 1:
        pooled += math.fsum(o**2 for o in offsets) / (m - 1)
    if pooled <= 0.0:
        return math.nan

    def rho(lag: int) -> float:
        """Return the combined autocorrelation estimate at one lag.

        References:
            [EQ-MCMC-ESS-001], [REF-VEHTARI-ETAL-2021].

        """
        if lag == 0:
            return 1.0
        return 1.0 - (within - mean_autocovariance(lag)) / pooled

    # Geyer's initial positive sequence, exactly as stan-dev/posterior's
    # .ess (R/convergence.R): pairs (rho_t, rho_{t+1}), t even, are added
    # while their sum is positive, scanning t < n - 5; a pair with a
    # negative sum is not stored.
    rho_hat = [0.0] * n
    rho_even = 1.0
    rho_odd = rho(1)
    rho_hat[0] = rho_even
    rho_hat[1] = rho_odd
    t = 0
    while t < n - 5 and rho_even + rho_odd > 0.0:
        t += 2
        rho_even = rho(t)
        rho_odd = rho(t + 1)
        if rho_even + rho_odd >= 0.0:
            rho_hat[t] = rho_even
            rho_hat[t + 1] = rho_odd
    max_t = t
    # The improved estimate uses the even autocorrelation at the stopping
    # lag when it is positive.
    if rho_even > 0.0:
        rho_hat[max_t] = rho_even
    # Geyer's initial monotone sequence: a pair larger than its predecessor
    # is replaced by the predecessor's mean.
    t = 0
    while t <= max_t - 4:
        t += 2
        if rho_hat[t] + rho_hat[t + 1] > rho_hat[t - 2] + rho_hat[t - 1]:
            rho_hat[t] = (rho_hat[t - 2] + rho_hat[t - 1]) / 2.0
            rho_hat[t + 1] = rho_hat[t]
    # tau = -1 + 2 sum_{t < max_t} rho_t + rho_{max_t}: Geyer's truncated sum
    # plus the improved-estimate term, which reduces the variance in the
    # antithetic case. The R code sums rho_hat_t[1:max_t]; for max_t = 0
    # (always when n <= 5) that range is c(1, 0), i.e. rho_0 alone, so
    # tau = -1 + 2 + 1 = 2 then.
    truncated = math.fsum(rho_hat[:max_t]) if max_t > 0 else rho_hat[0]
    tau = -1.0 + 2.0 * truncated + rho_hat[max_t]
    # Safety bound of the reference code: tau >= 1 / log10(M n), so the ESS
    # is positive and at most M n log10(M n) even for strongly antithetic
    # chains (lag-one autocorrelation near -1, as static HMC can produce).
    tau = max(tau, 1.0 / math.log10(m * n))
    return m * n / tau


@_equation("EQ-MCMC-MCSE-001")
@_source("REF-GEYER-1992", where=None, relation="background")
@_source(
    "REF-VEHTARI-ETAL-2021",
    where="Sections 3.2 and 4.4 (author manuscript)",
    review="locator_checked",
    relation="background",
)
@_scientific_method(
    "uncertis.monte_carlo_standard_error", operation="stats.mcmc.monte_carlo_error"
)
def monte_carlo_standard_error(chains: Sequence[Sequence[float]]) -> float:
    """Return the Monte Carlo standard error of the posterior-mean estimate.

    Args:
        chains: One or more equal-length scalar chains, at least 4 draws each.

    Returns:
        ``sd / sqrt(ESS)`` using the pooled sample standard deviation, in
        the unit of the draws (it is ``s`` times the value for draws divided
        by ``s``). The result is NaN when the effective sample size is
        undefined, as for chains whose draws are all equal.

    Raises:
        ValueError: If chains are empty, unequal, too short, or non-finite,
            or if the error itself is outside the double range (it overflows,
            or it is positive but smaller than the smallest double).

    Equation:
        [EQ-MCMC-MCSE-001].

    References:
        [REF-GEYER-1992], [REF-VEHTARI-ETAL-2021].

    """
    checked = _validated_chains(chains, minimum=4)
    pooled = [value for chain in checked for value in chain]
    variance, exponent = _pooled_variance(pooled)
    ess = effective_sample_size(checked)
    if math.isnan(ess):
        return math.nan
    return _restore_scale(math.sqrt(variance / ess), exponent)


@_equation("EQ-MCMC-RHAT-002")
@_source(
    "REF-VEHTARI-ETAL-2021",
    where="Section 4.1 (author manuscript)",
    review="locator_checked",
    relation="background",
)
def _z_scale(
    chains: tuple[tuple[float, ...], ...],
) -> tuple[tuple[float, ...], ...]:
    """Return rank-normalized chains (alias of the R-hat normal scores).

    References:
        [EQ-MCMC-RHAT-002], [REF-VEHTARI-ETAL-2021].

    """
    return _rank_normalize(chains)


@_equation("EQ-MCMC-ESS-002")
@_source("REF-BURKNER-ETAL-POSTERIOR", where="``ess_bulk``", relation="background")
@_source(
    "REF-VEHTARI-ETAL-2021",
    where="Section 4.1 (author manuscript)",
    review="locator_checked",
    relation="background",
)
@_scientific_method(
    "uncertis.bulk_effective_sample_size", operation="stats.mcmc.effective_sample_size"
)
def bulk_effective_sample_size(chains: Sequence[Sequence[float]]) -> float:
    """Return the bulk effective sample size of Vehtari et al. (2021).

    The chains are split in half, the pooled split draws are replaced by
    the normal scores ``Phi^-1((r - 3/8) / (S + 1/4))`` of their average
    ranks, and the Geyer ESS of the result is returned. Rank normalization
    makes the estimate well defined for heavy-tailed draws (no finite
    variance needed) and sensitive to location differences between chains.

    Args:
        chains: One or more equal-length scalar chains, at least 4 draws each.

    Returns:
        Bulk-ESS; ``nan`` if every draw is identical.

    Raises:
        ValueError: If chains are empty, unequal, too short, or non-finite.

    Equation:
        [EQ-MCMC-ESS-002].

    References:
        [REF-VEHTARI-ETAL-2021], [REF-BURKNER-ETAL-POSTERIOR, ``ess_bulk``].

    """
    checked = _split_chains(_validated_chains(chains, minimum=4))
    pooled = [value for chain in checked for value in chain]
    if min(pooled) == max(pooled):
        return math.nan
    return _ess(_z_scale(checked))


@_equation("EQ-STAT-QUANT-001")
@_source(
    "REF-HYNDMAN-FAN-1996",
    where="Section 3, Definition 7, p. 363",
    review="locator_checked",
    relation="background",
)
def _sample_quantile(values: Sequence[float], probability: float) -> float:
    """Return the type-7 quantile used by the quantile ESS and MCSE.

    References:
        [EQ-STAT-QUANT-001], [REF-HYNDMAN-FAN-1996].

    """
    return quantile(values, probability)


@_equation("EQ-MCMC-ESS-002")
@_source("REF-BURKNER-ETAL-POSTERIOR", where="``ess_quantile``", relation="background")
@_source(
    "REF-VEHTARI-ETAL-2021",
    where="Section 4.3 (author manuscript)",
    review="locator_checked",
    relation="background",
)
@_scientific_method(
    "uncertis.quantile_effective_sample_size",
    operation="stats.inference.mcmc_quantile_diagnostic",
)
def quantile_effective_sample_size(
    chains: Sequence[Sequence[float]], probability: float
) -> float:
    """Return the ESS of the indicator ``I(x <= q_p)`` on split chains.

    ``q_p`` is the type-7 sample quantile of all draws (a level of exactly
    1 is replaced by ``(S - 1/2) / S`` as in the reference code). The ESS of
    the indicator chain measures how precisely the quantile is estimated.

    Args:
        chains: One or more equal-length scalar chains, at least 4 draws each.
        probability: Quantile level in ``[0, 1]``.

    Returns:
        ESS of the indicator; ``nan`` when the indicator is constant.

    Raises:
        ValueError: For invalid chains or a level outside ``[0, 1]``.

    Equation:
        [EQ-MCMC-ESS-002].

    References:
        [REF-VEHTARI-ETAL-2021], [REF-BURKNER-ETAL-POSTERIOR, ``ess_quantile``].

    """
    checked = _validated_chains(chains, minimum=4)
    level = require_finite_real(probability, name="probability")
    if not 0.0 <= level <= 1.0:
        raise ValueError("probability must lie in [0, 1]")
    pooled = [value for chain in checked for value in chain]
    if level == 1.0:
        level = (len(pooled) - 0.5) / len(pooled)
    threshold = _sample_quantile(pooled, level)
    indicators = tuple(
        tuple(1.0 if value <= threshold else 0.0 for value in chain)
        for chain in checked
    )
    split = _split_chains(indicators)
    flat = [value for chain in split for value in chain]
    if min(flat) == max(flat):
        return math.nan
    return _ess(split)


@_equation("EQ-MCMC-ESS-002")
@_source("REF-BURKNER-ETAL-POSTERIOR", where="``ess_tail``", relation="background")
@_source(
    "REF-VEHTARI-ETAL-2021",
    where="Section 4.3 (author manuscript)",
    review="locator_checked",
    relation="background",
)
@_scientific_method(
    "uncertis.tail_effective_sample_size", operation="stats.mcmc.effective_sample_size"
)
def tail_effective_sample_size(chains: Sequence[Sequence[float]]) -> float:
    """Return the tail effective sample size of Vehtari et al. (2021).

    The minimum of the quantile ESS at the 5 % and 95 % levels, a measure of
    how well the chains explore the tails (the precision of central 90 %
    intervals).

    Args:
        chains: One or more equal-length scalar chains, at least 4 draws each.

    Returns:
        Tail-ESS; ``nan`` when undefined (constant draws).

    Raises:
        ValueError: If chains are empty, unequal, too short, or non-finite.

    Equation:
        [EQ-MCMC-ESS-002].

    References:
        [REF-VEHTARI-ETAL-2021], [REF-BURKNER-ETAL-POSTERIOR, ``ess_tail``].

    """
    lower = quantile_effective_sample_size(chains, 0.05)
    upper = quantile_effective_sample_size(chains, 0.95)
    if math.isnan(lower) or math.isnan(upper):
        return math.nan
    return min(lower, upper)


@_equation("EQ-MCMC-MCSE-002")
@_source("REF-BURKNER-ETAL-POSTERIOR", where="``mcse_quantile``", relation="background")
@_source(
    "REF-VEHTARI-ETAL-2021",
    where="Section 4.4",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived arXiv copy.",
)
@_scientific_method("uncertis.mcse_quantile", operation="stats.inference.quantile_mcse")
def mcse_quantile(chains: Sequence[Sequence[float]], probability: float) -> float:
    """Return the Monte Carlo standard error of a posterior quantile.

    With ``S_eff`` the quantile ESS (:func:`quantile_effective_sample_size`),
    ``a_1, a_2`` the ``Phi(-1)`` and ``Phi(1)`` quantiles of
    ``Beta(S_eff p + 1, S_eff (1 - p) + 1)``, and ``x_(1) <= ... <= x_(S)``
    the sorted draws, ``MCSE = (x_(ceil(a_2 S)) - x_(max(floor(a_1 S), 1))) / 2``
    (Vehtari et al. 2021, Section 4.4): the half-width of a +-1 sd interval
    for the quantile, mapped through the empirical distribution.

    Args:
        chains: One or more equal-length scalar chains, at least 4 draws each.
        probability: Quantile level in ``[0, 1]``.

    Returns:
        Quantile MCSE; ``nan`` when the quantile ESS is undefined.

    Raises:
        ValueError: For invalid chains or a level outside ``[0, 1]``.

    Equation:
        [EQ-MCMC-MCSE-002].

    References:
        [REF-VEHTARI-ETAL-2021], [REF-BURKNER-ETAL-POSTERIOR, ``mcse_quantile``].

    """
    ess = quantile_effective_sample_size(chains, probability)
    if math.isnan(ess):
        return math.nan
    level = float(probability)
    law = Beta(ess * level + 1.0, ess * (1.0 - level) + 1.0)
    lower_level = law.quantile(_ONE_SIGMA_LEVELS[0])
    upper_level = law.quantile(_ONE_SIGMA_LEVELS[1])
    ordered = sorted(value for chain in chains for value in chain)
    size = len(ordered)
    low_index = max(math.floor(lower_level * size), 1)
    high_index = min(math.ceil(upper_level * size), size)
    return (ordered[high_index - 1] - ordered[low_index - 1]) / 2.0


@_equation("EQ-MCMC-ESS-001")
@_equation("EQ-MCMC-ESS-002")
@_equation("EQ-MCMC-MCSE-001")
@_equation("EQ-MCMC-MCSE-002")
@_equation("EQ-MCMC-RHAT-001")
@_equation("EQ-MCMC-RHAT-002")
@_equation("EQ-STAT-QUANT-001")
@_source(
    "REF-GELMAN-ETAL-2013",
    where="Sections 11.4-11.5, Eqs. (11.3)-(11.8)",
    review="locator_checked",
    relation="background",
    note=(
        "Gives classical split scale reduction and effective sample size. Rank, "
        "fold, tail and quantile diagnostics in the combined return have "
        "separate definitions."
    ),
)
@_source("REF-VEHTARI-ETAL-2021", where="Section 4.4", relation="background")
@_scientific_method(
    "uncertis.summarize_draws", operation="stats.mcmc.posterior_summary"
)
def summarize_draws(
    chains: Sequence[Sequence[float]],
    *,
    name: str = "x",
    probabilities: Sequence[float] = DEFAULT_PROBABILITIES,
) -> ParameterSummary:
    """Summarize one scalar quantity from one or more chains.

    Args:
        chains: Equal-length scalar chains, at least 4 draws each.
        name: Quantity label.
        probabilities: Quantile levels in ``[0, 1]``.

    Returns:
        Mean, standard deviation, quantiles with their MCSE, mean MCSE,
        split ESS, bulk- and tail-ESS, and both ``R-hat``s.

    Raises:
        ValueError: If chains are invalid, a probability is outside
            ``[0, 1]``, or the pooled standard deviation is outside the
            double range (it overflows, or it is positive but smaller than
            the smallest double).

    Equation:
        [EQ-MCMC-RHAT-001], [EQ-MCMC-RHAT-002], [EQ-MCMC-ESS-001],
        [EQ-MCMC-ESS-002], [EQ-MCMC-MCSE-001], [EQ-MCMC-MCSE-002],
        [EQ-STAT-QUANT-001].

    References:
        [REF-VEHTARI-ETAL-2021], [REF-GELMAN-ETAL-2013, Section 11.5].

    """
    checked = _validated_chains(chains, minimum=4)
    pooled = sorted(value for chain in checked for value in chain)
    center = _pooled_mean(pooled)
    variance, exponent = _pooled_variance(pooled)
    deviation = _restore_scale(math.sqrt(variance), exponent)
    levels = tuple(require_finite_real(p, name="probability") for p in probabilities)
    quantile_pairs = tuple((p, quantile(pooled, p)) for p in levels)
    ess = effective_sample_size(checked)
    mcse = math.nan if math.isnan(ess) else deviation / math.sqrt(ess)
    return ParameterSummary(
        name,
        center,
        deviation,
        quantile_pairs,
        mcse,
        ess,
        split_rhat(checked),
        rank_normalized_rhat(checked),
        bulk_effective_sample_size(checked),
        tail_effective_sample_size(checked),
        tuple((p, mcse_quantile(checked, p)) for p in levels),
    )


# ---------------------------------------------------------------------------
# Automatic convergence checks
# ---------------------------------------------------------------------------


@_source(
    "REF-UNCERTIS-API",
    where="docs/references.md#ref-uncertis-api",
    relation="background",
)
def _format_items(items: Sequence[tuple[str, float]], digits: int) -> str:
    """Format ``name (value)`` pairs, listing at most five.

    References:
        Project API policy [REF-UNCERTIS-API]. No equation is evaluated.

    """
    shown = ", ".join(f"{name} ({value:.{digits}f})" for name, value in items[:5])
    if len(items) > 5:
        shown += f", and {len(items) - 5} more"
    return shown


@_equation("EQ-MCMC-ESS-002")
@_equation("EQ-MCMC-RHAT-002")
@_source(
    "REF-VEHTARI-ETAL-2021",
    where="Sections 4.1–4.3 (author manuscript)",
    review="locator_checked",
    relation="background",
)
@_scientific_method(
    "uncertis.convergence_warnings", operation="stats.mcmc.convergence_diagnostics"
)
def convergence_warnings(result: MCMCResult) -> tuple[str, ...]:
    """Check multi-chain draws against the recommendations of Vehtari et al.

    For every coordinate the rank-normalized split ``R-hat`` must not exceed
    1.01, and the bulk-ESS and the tail-ESS must reach ``100 M`` for ``M``
    chains (100 per chain; Vehtari et al. 2021, Section 4). A coordinate whose
    draws never change has undefined diagnostics and is reported as stuck.

    Args:
        result: Multi-chain draws.

    Returns:
        One message per failed check (empty when everything passed). With
        fewer than four draws per chain a single message says that the
        diagnostics could not be computed.

    Equation:
        [EQ-MCMC-RHAT-002], [EQ-MCMC-ESS-002].

    References:
        [REF-VEHTARI-ETAL-2021].

    """
    if result.draws_per_chain < 4:
        return (
            "fewer than 4 draws per chain: convergence diagnostics were not computed",
        )
    chain_count = len(result.chains)
    threshold = ESS_PER_CHAIN_THRESHOLD * chain_count
    high_rhat: list[tuple[str, float]] = []
    stuck: list[str] = []
    low_bulk: list[tuple[str, float]] = []
    low_tail: list[tuple[str, float]] = []
    for name in result.names:
        columns = result.chain_columns(name)
        rhat = rank_normalized_rhat(columns)
        if math.isnan(rhat):
            stuck.append(name)
            continue
        if rhat > RHAT_THRESHOLD:
            high_rhat.append((name, rhat))
        bulk = bulk_effective_sample_size(columns)
        if not bulk >= threshold:
            low_bulk.append((name, bulk))
        tail = tail_effective_sample_size(columns)
        if not tail >= threshold:
            low_tail.append((name, tail))
    messages: list[str] = []
    if stuck:
        messages.append(
            "draws never changed for "
            + ", ".join(stuck[:5])
            + ("" if len(stuck) <= 5 else f", and {len(stuck) - 5} more")
            + ": R-hat and ESS are undefined and the chains did not move"
        )
    if high_rhat:
        messages.append(
            f"rank-normalized R-hat > {RHAT_THRESHOLD} for "
            + _format_items(high_rhat, 3)
            + ": the chains have not mixed; run longer or reparameterize"
        )
    if low_bulk:
        messages.append(
            f"bulk-ESS below {threshold:.0f} (100 per chain) for "
            + _format_items(low_bulk, 0)
            + ": posterior means and medians are unreliable"
        )
    if low_tail:
        messages.append(
            f"tail-ESS below {threshold:.0f} (100 per chain) for "
            + _format_items(low_tail, 0)
            + ": 5 % and 95 % quantiles are unreliable"
        )
    return tuple(messages)


@_source(
    "REF-VEHTARI-ETAL-2021",
    where="Sections 4.1–4.3 (author manuscript)",
    review="locator_checked",
    relation="background",
)
def emit_convergence_warnings(messages: Sequence[str], *, stacklevel: int = 3) -> None:
    """Emit each message as a :class:`ConvergenceWarning`.

    Args:
        messages: Messages returned by a convergence check.
        stacklevel: ``warnings.warn`` stack level (3 points at the caller of
            the sampler that calls this function).

    References:
        [REF-VEHTARI-ETAL-2021]. No equation is evaluated.

    """
    for message in messages:
        warnings.warn(message, ConvergenceWarning, stacklevel=stacklevel)


@_source("REF-VEHTARI-ETAL-2021", where=None, relation="background")
def _with_convergence_check(result: MCMCResult, enabled: bool) -> MCMCResult:
    """Attach (and emit) the convergence messages of a sampler result.

    References:
        [REF-VEHTARI-ETAL-2021]. No equation is evaluated.

    """
    if not enabled:
        return result
    messages = convergence_warnings(result)
    emit_convergence_warnings(messages, stacklevel=4)
    return replace(result, warnings=messages)


# ---------------------------------------------------------------------------
# Laplace approximation
# ---------------------------------------------------------------------------


@_equation("EQ-LAPLACE-001")
@_source("REF-NOCEDAL-WRIGHT-2006", where="Section 3.3", relation="background")
def _stationary_by_gradient_norm(gradient_norm: float, covariance: Matrix) -> bool:
    """Return whether the gradient norm alone certifies a stationary point.

    The Newton decrement is ``g' H^-1 g <= |g|^2 tr(H^-1)``, so
    ``|g| sqrt(tr(H^-1))`` at most ``sqrt`` of the allowed decrement certifies
    it. A missing (NaN) norm certifies nothing.

    References:
        [EQ-LAPLACE-001], [REF-NOCEDAL-WRIGHT-2006, Section 3.3].

    """
    trace = math.fsum(covariance[i][i] for i in range(len(covariance)))
    return gradient_norm * math.sqrt(trace) <= math.sqrt(_MODE_DECREMENT)


@_source("REF-NOCEDAL-WRIGHT-2006", where="Section 3.1", relation="background")
def _damped_step(
    objective: Callable[[Vector], float],
    point: Vector,
    step: Vector,
    value: float,
) -> tuple[Vector | None, float, int]:
    """Return the Newton point ``point - t step`` that does not raise ``objective``.

    ``t`` is halved from 1 up to 40 times; a trial where the objective raises
    ``ValueError`` or is not finite counts as a failed trial.

    Returns:
        ``(point, value, evaluations)``; the point is ``None`` when no trial
        gave a finite value not above ``value``.

    References:
        [REF-NOCEDAL-WRIGHT-2006, Section 3.1]. No new equation.

    """
    evaluations = 0
    factor = 1.0
    for _ in range(41):
        trial = tuple(x - factor * s for x, s in zip(point, step, strict=True))
        evaluations += 1
        try:
            trial_value = objective(trial)
        except ValueError:
            trial_value = math.inf
        if math.isfinite(trial_value) and trial_value <= value:
            return trial, trial_value, evaluations
        factor *= 0.5
    return None, value, evaluations


@_equation("EQ-AD-DUAL-001")
@_equation("EQ-AD-FOR-001")
@_equation("EQ-AD-HESSIAN-001")
@_equation("EQ-AD-REVERSE-001")
@_equation("EQ-LAPLACE-001")
@_equation("EQ-OPT-BFGS-001")
@_equation("EQ-OPT-FD-002")
@_source(
    "REF-GELMAN-ETAL-2013",
    where="Section 4.1, Eqs. (4.1)-(4.2)",
    review="equation_read",
    relation="background",
    note=(
        "A quadratic log-density expansion at its mode gives the normal "
        "approximation with inverse negative Hessian covariance. "
        "Differentiation and fallback internals are local."
    ),
)
@_source(
    "REF-GRIEWANK-WALTHER-2008",
    where="Section 5.3, Table 5.6",
    review="locator_checked",
    relation="background",
    note=(
        "Gives second-order differentiation background for curvature. The "
        "Laplace approximation, normalization and mode fitting are separate."
    ),
)
@_source(
    "REF-NOCEDAL-WRIGHT-2006",
    where="Section 2.1, Theorem 2.1",
    review="locator_checked",
    relation="background",
    note=(
        "Gives the second-order Taylor expression around a stationary point. "
        "The probability-density normalization and approximation require "
        "separate support."
    ),
)
@_source("REF-TIERNEY-KADANE-1986", where=None, relation="background")
@_scientific_method(
    "uncertis.core.laplace_approximation",
    operation="stats.inference.gaussian_mode_approximation",
)
def laplace_approximation(
    log_density: LogDensity,
    initial: Sequence[float],
    *,
    gradient: Callable[[Vector], Sequence[float]] | str | None = "auto",
    relative_step: float = 1e-4,
    max_iterations: int = 500,
) -> LaplaceApproximation:
    """Approximate a log-density by a Gaussian at its mode.

    The mode ``x*`` minimizes ``-log p`` by BFGS; ``H`` is the Hessian of
    ``-log p`` at ``x*``; the approximation is ``N(x*, H^-1)`` and
    ``log Z ~= log p(x*) + (d/2) log(2 pi) - (1/2) log det H``.
    It is exact (up to rounding) for Gaussian targets.

    Mode check. BFGS stops when the gradient norm is below an absolute
    tolerance, which is a statement about the unit of the parameters: for a
    posterior of standard deviation ``1e8`` a gradient norm of ``1e-9``
    is half a standard deviation away from the mode. When BFGS reports
    convergence, the Newton decrement ``g' H^-1 g`` at its point is therefore
    checked; if it exceeds ``1e-10``, damped Newton steps (at most 50,
    each with a Hessian) finish the search, and ``converged`` is ``True``
    only if the decrement at the final point is at most ``1e-10``.

    Derivatives. With ``gradient="auto"`` (default) the log-density is first
    evaluated on :class:`~uncertis.numerics.Dual` numbers: if that works, BFGS
    receives the exact forward-mode gradient and ``H`` is the exact
    forward-over-forward Hessian (one call). If the log-density does not
    accept duals (it calls ``math.*`` or validates with ``float``), BFGS uses
    its own finite differences and ``H`` is the central finite-difference
    Hessian; the result records the methods and the reason. ``"autodiff"``
    raises instead of falling back, ``"finite-difference"`` never tries
    duals, and a callable is used as the analytic gradient of ``log p`` (the
    Hessian is then still taken by autodiff when possible). ``"reverse"`` and
    ``"auto-reverse"`` (with fallback) use the reverse-mode gradient
    ([EQ-AD-REVERSE-001]) and the forward-over-reverse Hessian
    ([EQ-AD-FOR-001]), whose cost is about ``d`` gradients instead of the
    ``d^2`` float evaluations of forward over forward.

    Args:
        log_density: Target ``log p(x)`` up to a constant.
        initial: Starting point with finite log-density.
        gradient: ``"auto"``, ``"auto-reverse"``, ``"autodiff"``/``"forward"``,
            ``"reverse"``, ``"finite-difference"``/``"finite"``, an analytic
            gradient of ``log p``, or ``None`` (same as ``"auto"``).
        relative_step: Finite-difference Hessian step relative to
            ``max(1, |x_i|)``.
        max_iterations: BFGS iteration limit.

    Returns:
        Laplace approximation with mode, covariance, log normalizer,
        convergence flag, and the derivative methods used.

    Raises:
        TypeError: If ``log_density`` is not callable.
        ValueError: If the start has non-finite density, the option is
            unknown, or the Hessian at the located point is not positive
            definite (no strict local maximum).
        AutodiffUnsupportedError: With ``gradient="autodiff"`` (or
            ``"reverse"``) for a log-density that does not accept duals (or
            reverse-mode variables).

    Equation:
        [EQ-LAPLACE-001], [EQ-OPT-BFGS-001], [EQ-OPT-FD-002], [EQ-AD-DUAL-001],
        [EQ-AD-HESSIAN-001], [EQ-AD-REVERSE-001], [EQ-AD-FOR-001].

    References:
        [REF-TIERNEY-KADANE-1986], [REF-GELMAN-ETAL-2013, Section 4.1],
        [REF-NOCEDAL-WRIGHT-2006, Section 2.1, Theorem 2.1; Chapter 6],
        [REF-GRIEWANK-WALTHER-2008, Section 5.3, Table 5.6].

    """
    known_number(relative_step, "relative_step")
    checked = _checked_log_density(log_density)
    start = as_vector(initial, name="initial")
    if not start:
        raise ValueError("initial must be non-empty")
    if not math.isfinite(checked(start)):
        raise ValueError("initial point must have a finite log-density")
    option: Callable[[Vector], Sequence[float]] | str = (
        "auto" if gradient is None else gradient
    )
    if not callable(option) and option not in GRADIENT_OPTIONS:
        raise ValueError(
            "gradient must be one of "
            + ", ".join(map(repr, GRADIENT_OPTIONS))
            + ", a callable, or None"
        )
    if option == "forward":
        option = "autodiff"
    elif option == "finite":
        option = "finite-difference"
    reverse = option in ("reverse", "auto-reverse")
    strict = option in ("autodiff", "reverse")
    automatic_label = "reverse" if reverse else "autodiff"
    dual_calls = 0

    def negative(point: Vector) -> float:
        """Return ``-log p``; ``+inf`` outside the support raises in BFGS.

        References:
            [EQ-LAPLACE-001]. No new equation is introduced.

        """
        return -checked(point)

    def negative_dual(point: tuple[Dual, ...]) -> float | Dual:
        """Return ``-log p`` on dual numbers (counted).

        References:
            [EQ-LAPLACE-001], [EQ-AD-DUAL-001]. No new equation is introduced.

        """
        nonlocal dual_calls
        dual_calls += 1
        return -log_density(point)  # type: ignore[arg-type]

    def negative_tape(point: tuple[ReverseVariable, ...]) -> object:
        """Return ``-log p`` on reverse-mode variables (counted).

        References:
            [EQ-LAPLACE-001], [EQ-AD-REVERSE-001]. No new equation is
            introduced.

        """
        nonlocal dual_calls
        dual_calls += 1
        return -log_density(point)  # type: ignore[arg-type]

    gradient_method = "finite-difference"
    fallback: str | None = None
    automatic = option in ("auto", "autodiff", "auto-reverse", "reverse")
    try_duals = automatic or callable(option)
    if automatic:
        try:
            if reverse:
                reverse_value_and_gradient(negative_tape, start)
            else:
                value_and_gradient(negative_dual, start)
        except TypeError as error:
            if strict:
                kind = "reverse-mode variables" if reverse else "Dual numbers"
                raise AutodiffUnsupportedError(
                    f"log_density does not support {kind}: {error}"
                ) from error
            fallback = f"{type(error).__name__}: {error}"
            try_duals = False
        else:
            gradient_method = automatic_label
    negative_gradient: Callable[[Vector], Sequence[float]] | None = None
    if callable(option):
        supplied = option
        gradient_method = "analytic"

        def negative_gradient(point: Vector) -> Sequence[float]:
            """Return the gradient of ``-log p`` from the analytic gradient.

            References:
                [EQ-LAPLACE-001]. No new equation is introduced.

            """
            return tuple(-value for value in supplied(point))

    elif gradient_method == "autodiff":

        def negative_gradient(point: Vector) -> Sequence[float]:
            """Return the forward-mode gradient of ``-log p``.

            References:
                [EQ-LAPLACE-001], [EQ-AD-DUAL-001].

            """
            return value_and_gradient(negative_dual, point)[1]

    elif gradient_method == "reverse":

        def negative_gradient(point: Vector) -> Sequence[float]:
            """Return the reverse-mode gradient of ``-log p``.

            References:
                [EQ-LAPLACE-001], [EQ-AD-REVERSE-001].

            """
            return reverse_value_and_gradient(negative_tape, point)[1]

    optimization = minimize_bfgs(
        negative, start, gradient=negative_gradient, max_iterations=max_iterations
    )
    extra_calls = 0

    def curvature(point: Vector) -> tuple[Vector | None, Matrix, str]:
        """Return the gradient of ``-log p`` (when free), its Hessian, and the method.

        References:
            [EQ-LAPLACE-001], [EQ-AD-HESSIAN-001], [EQ-OPT-FD-002].

        """
        nonlocal fallback, extra_calls
        if try_duals:
            try:
                if reverse:
                    value, slope, exact = reverse_value_gradient_and_hessian(
                        negative_tape, point
                    )
                else:
                    value, slope, exact = value_gradient_and_hessian(
                        negative_dual, point
                    )
            except (TypeError, ValueError, ArithmeticError) as error:
                if fallback is None:
                    fallback = f"Hessian: {type(error).__name__}: {error}"
            else:
                if math.isfinite(value) and all(
                    math.isfinite(entry) for row in exact for entry in row
                ):
                    return tuple(slope), exact, automatic_label
        matrix, count = central_hessian(negative, point, relative_step=relative_step)
        extra_calls += count
        return None, matrix, "finite-difference"

    def inverse_of(hessian: Matrix) -> tuple[Matrix, float]:
        """Return the covariance and ``log det H`` of a Hessian of ``-log p``.

        References:
            [EQ-LAPLACE-001], [REF-GOLUB-VANLOAN-2013, Section 4.2].

        """
        try:
            return _average_transpose(inverse_spd(hessian)), log_det_spd(hessian)
        except ValueError as error:
            raise ValueError(
                "Hessian of -log p is not positive definite at the located point"
            ) from error

    mode = optimization.x
    slope, hessian, hessian_method = curvature(mode)
    covariance, log_det_hessian = inverse_of(hessian)
    objective = optimization.value
    converged = optimization.converged
    if converged and not _stationary_by_gradient_norm(
        optimization.gradient_norm, covariance
    ):
        converged = False
        for _ in range(_MODE_NEWTON_STEPS + 1):
            if slope is None:
                if negative_gradient is not None:
                    slope = tuple(negative_gradient(mode))
                    extra_calls += 1
                else:
                    slope, count = central_gradient(
                        negative,
                        mode,
                        typical_scale=tuple(
                            math.sqrt(covariance[i][i]) for i in range(len(mode))
                        ),
                    )
                    extra_calls += count
            step = matvec(covariance, slope)
            if math.fsum(a * b for a, b in zip(slope, step, strict=True)) <= (
                _MODE_DECREMENT
            ):
                converged = True
                break
            trial, trial_value, count = _damped_step(negative, mode, step, objective)
            extra_calls += count
            if trial is None:
                break
            mode, objective = trial, trial_value
            slope, hessian, hessian_method = curvature(mode)
            covariance, log_det_hessian = inverse_of(hessian)
    value = -objective
    dimension = len(mode)
    log_normalizer = value + 0.5 * dimension * _LOG_TWO_PI - 0.5 * log_det_hessian
    return LaplaceApproximation(
        mode,
        covariance,
        value,
        log_normalizer,
        converged,
        optimization.evaluations + extra_calls + dual_calls + 1,
        optimization,
        gradient_method,
        hessian_method,
        fallback,
    )
