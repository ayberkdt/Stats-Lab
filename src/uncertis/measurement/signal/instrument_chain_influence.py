"""Quantized chains with heteroscedastic noise, hysteresis and influence quantities.

Three additions to the measurement chain of
:mod:`uncertis.measurement.signal.instrument_chain` and
:mod:`uncertis.measurement.signal.chain_stages`:

- the exact law of a quantized reading when the analog noise before the
  quantizer has a standard deviation that is affine in the level, or is a
  mixture of normal components: code probabilities, mean and variance of the
  reading, the exact log-likelihood of codes and a simulator
  [EQ-MEAS-INST-010]. The chain functions accept a chain that ends in a
  heteroscedastic or outlier-mixture noise stage followed by a quantizer, a
  case the base chain refuses;
- the play (backlash) operator of half-width ``h`` along a scan, with the
  state carried from one reading to the next, the up-scan and down-scan
  branches and a refusal of a scan that is not ordered in time
  [EQ-MEAS-INST-011], and a chain stage that declares the input path
  (:class:`KnownPathPlayStage`);
- a linear influence model ``y = g (1 + a (T - T0)) (1 + r t) x + c z + b``
  with a temperature coefficient, a cross-sensitivity, a linear aging of
  the gain and their first-order propagation, with the record covariance
  that the shared parameters induce [EQ-MEAS-INST-012].

Common pitfalls:
    - The standard deviation ``a + b |level|`` is evaluated at the noise-free
      level of the sample, as :class:`HeteroscedasticNoiseStage` does. It is
      not the standard deviation of the quantized reading.
    - A quantizer with noise of a fraction of one step reports a mean that
      differs from the level: the bias is part of the law, not an error of
      the formula.
    - The exact likelihood of a hysteretic chain is conditional on the input
      path and the declared initial memory (``path_known=True``).
    - The first-order variance of the influence model ignores the products
      of uncertainties (for example ``u_a u_T``); it needs small relative
      uncertainties, which the Monte Carlo check of the tests measures.

References:
    [REF-JCGM-100-2008], [REF-JCGM-GUM-6-2020], [REF-JCGM-200-2012].

"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import require_finite_real
from uncertis.measurement.signal.chain_stages import (
    CrossChannelNoiseStage,
    HeteroscedasticNoiseStage,
    OutlierMixtureNoiseStage,
)
from uncertis.measurement.signal.instrument_chain import (
    ChainStage,
    MeasurementChain,
    NoiseStage,
)
from uncertis.measurement.signal.instruments import Quantizer
from uncertis.measurement.signal.noise_models import WhiteNoise

__all__ = [
    "INFLUENCE_INPUTS",
    "HysteresisLoop",
    "InfluenceLinearization",
    "InfluencePropagation",
    "InfluenceResponseStage",
    "KnownPathPlayStage",
    "NoiseComponent",
    "PlayScan",
    "QuantizedLawMoments",
    "chain_quantized_code_laws",
    "chain_quantized_log_likelihood",
    "hysteresis_loop",
    "noise_components",
    "quantized_code_law",
    "quantized_law_moments",
    "quantized_log_likelihood",
    "simulate_quantized_codes",
]

INFLUENCE_INPUTS = ("x", "T", "z", "gain", "a", "c", "offset", "rate")
"""Names of the inputs of the influence model, in the order of the report."""

_NAN = math.nan


# ----------------------------------------------- quantizer with mixed noise


@dataclass(frozen=True)
class NoiseComponent:
    """One normal component of the analog noise before a quantizer.

    The noise is ``e ~ sum_j w_j N(m_j, s_j(mu)^2)`` with the standard
    deviation affine in the noise-free level ``mu``:
    ``s_j(mu) = a_j + b_j |mu|``.

    Attributes:
        weight: Probability ``w_j`` of the component, in ``(0, 1]``.
        offset_sd: ``a_j >= 0``, the standard deviation at level zero.
        slope_sd: ``b_j >= 0``, the growth per unit of ``|mu|``.
        shift: ``m_j``, the mean of the component.

    References:
        [EQ-MEAS-INST-010].

    """

    weight: float
    offset_sd: float
    slope_sd: float = 0.0
    shift: float = 0.0

    @_equation("EQ-MEAS-INST-010")
    def __post_init__(self) -> None:
        """Validate the component.

        Raises:
            ValueError: If a number is not finite, the weight is outside
                ``(0, 1]`` or a standard deviation parameter is negative.

        References:
            [EQ-MEAS-INST-010]. No mathematical equation is evaluated.

        """
        w = require_finite_real(self.weight, name="weight")
        a = require_finite_real(self.offset_sd, name="offset_sd")
        b = require_finite_real(self.slope_sd, name="slope_sd")
        require_finite_real(self.shift, name="shift")
        if not 0.0 < w <= 1.0:
            raise ValueError("weight must lie in (0, 1]")
        if a < 0.0 or b < 0.0:
            raise ValueError("offset_sd and slope_sd must not be negative")

    @_equation("EQ-MEAS-INST-010")
    def sd(self, level: float) -> float:
        """Return the standard deviation at the noise-free level.

        Args:
            level: Noise-free analog value ``mu``.

        Returns:
            ``a + b |mu|``.

        References:
            [EQ-MEAS-INST-010].

        """
        return self.offset_sd + self.slope_sd * abs(level)


@_equation("EQ-MEAS-INST-010")
def _check_components(
    components: Sequence[NoiseComponent],
) -> tuple[NoiseComponent, ...]:
    """Return the components after checking that the weights sum to one.

    Args:
        components: At least one component.

    Returns:
        The components as a tuple.

    Raises:
        ValueError: If there is none or the weights do not sum to one.

    References:
        [EQ-MEAS-INST-010]. No mathematical equation is evaluated.

    """
    comps = tuple(components)
    if not comps:
        raise ValueError("at least one noise component is needed")
    if abs(math.fsum(c.weight for c in comps) - 1.0) > 1e-12:
        raise ValueError("the component weights must sum to one")
    return comps


@_equation("EQ-MEAS-INST-001")
@_equation("EQ-MEAS-INST-010")
@_scientific_method(
    "uncertis.quantized_code_law", operation="measurement.signal.quantized_reading_law"
)
def quantized_code_law(
    quantizer: Quantizer, level: float, components: Sequence[NoiseComponent]
) -> dict[int, float]:
    """Return ``P(code = k)`` of a level read through mixed analog noise.

    Args:
        quantizer: The quantizer.
        level: Noise-free analog value ``mu``.
        components: Weights, shifts and standard-deviation laws of the noise.

    Returns:
        ``sum_j w_j [Phi((u_k - mu - m_j) / s_j) - Phi((l_k - mu - m_j) / s_j)]``
        per code, saturated tails included.

    References:
        [EQ-MEAS-INST-010], [EQ-MEAS-INST-001].

    """
    comps = _check_components(components)
    mu = require_finite_real(level, name="level")
    total: dict[int, float] = {}
    for c in comps:
        for k, p in quantizer.code_probabilities(mu + c.shift, c.sd(mu)).items():
            total[k] = total.get(k, 0.0) + c.weight * p
    return dict(sorted(total.items()))


@dataclass(frozen=True)
class QuantizedLawMoments:
    """Mean and variance of one quantized reading through mixed noise.

    Attributes:
        mean: ``E[Q]``.
        variance: ``Var[Q]``.
        bias: ``E[Q] - mu``.
        analog_mean: Mean of the analog noise, ``sum_j w_j m_j``.
        analog_variance: Variance of the analog noise,
            ``sum_j w_j (s_j^2 + m_j^2) - (sum_j w_j m_j)^2``.

    References:
        [EQ-MEAS-INST-010].

    """

    mean: float
    variance: float
    bias: float
    analog_mean: float
    analog_variance: float


@_equation("EQ-MEAS-INST-002")
@_equation("EQ-MEAS-INST-010")
@_scientific_method(
    "uncertis.quantized_law_moments",
    operation="measurement.instrument_chain.quantized_reading_statistics",
)
def quantized_law_moments(
    quantizer: Quantizer, level: float, components: Sequence[NoiseComponent]
) -> QuantizedLawMoments:
    """Return the exact moments of one quantized reading.

    Args:
        quantizer: The quantizer.
        level: Noise-free analog value ``mu``.
        components: The noise components.

    Returns:
        The moments, summed over the codes of :func:`quantized_code_law`.

    References:
        [EQ-MEAS-INST-010], [EQ-MEAS-INST-002].

    """
    comps = _check_components(components)
    mu = require_finite_real(level, name="level")
    law = quantized_code_law(quantizer, mu, comps)
    centre = quantizer.quantize(mu).value
    mean_dev = math.fsum((quantizer.value(k) - centre) * p for k, p in law.items())
    var = math.fsum(
        (quantizer.value(k) - centre - mean_dev) ** 2 * p for k, p in law.items()
    )
    shift = math.fsum(c.weight * c.shift for c in comps)
    second = math.fsum(c.weight * (c.sd(mu) ** 2 + c.shift**2) for c in comps)
    return QuantizedLawMoments(
        centre + mean_dev, var, (centre - mu) + mean_dev, shift, second - shift**2
    )


@_equation("EQ-MEAS-INST-001")
@_equation("EQ-MEAS-INST-010")
@_scientific_method(
    "uncertis.quantized_log_likelihood",
    operation="measurement.signal.quantized_observation_likelihood",
)
def quantized_log_likelihood(
    quantizer: Quantizer,
    codes: Sequence[int],
    levels: Sequence[float],
    components: Sequence[NoiseComponent],
) -> float:
    """Return the exact log-likelihood of codes read through mixed noise.

    Args:
        quantizer: The quantizer.
        codes: Observed codes inside the range.
        levels: Noise-free analog value of each sample, same length.
        components: The noise components.

    Returns:
        ``sum_i log sum_j w_j P_j(code_i)``, the inner sum evaluated with the
        log-difference of tails of the quantizer; ``-inf`` for an impossible
        code.

    Raises:
        ValueError: If the lengths differ or a code lies outside the range.

    References:
        [EQ-MEAS-INST-010], [EQ-MEAS-INST-001].

    """
    comps = _check_components(components)
    if len(codes) != len(levels):
        raise ValueError("codes and levels must have the same length")
    total = 0.0
    for code, level in zip(codes, levels, strict=True):
        mu = require_finite_real(level, name="level")
        terms = []
        for c in comps:
            s = c.sd(mu)
            if s > 0.0:
                inner = quantizer.log_likelihood([code], mu + c.shift, s)
            else:
                inner = (
                    0.0 if quantizer.quantize(mu + c.shift).code == code else -math.inf
                )
            terms.append(math.log(c.weight) + inner)
        top = max(terms)
        if top == -math.inf:
            return -math.inf
        total += top + math.log(math.fsum(math.exp(t - top) for t in terms))
    return total


@_equation("EQ-MEAS-INST-010")
@_scientific_method(
    "uncertis.simulate_quantized_codes",
    operation="measurement.signal.quantized_observation_simulation",
)
def simulate_quantized_codes(
    quantizer: Quantizer,
    levels: Sequence[float],
    components: Sequence[NoiseComponent],
    rng: random.Random,
) -> tuple[int, ...]:
    """Return simulated codes of levels read through mixed noise.

    Args:
        quantizer: The quantizer.
        levels: Noise-free analog values.
        components: The noise components.
        rng: Seeded generator owned by the caller.

    Returns:
        One code per level: a component is drawn with its weight, then the
        analog value ``mu + m_j + N(0, s_j(mu)^2)`` is quantized.

    References:
        [EQ-MEAS-INST-010].

    """
    comps = _check_components(components)
    out = []
    for level in levels:
        mu = require_finite_real(level, name="level")
        u = rng.random()
        chosen = comps[-1]
        acc = 0.0
        for c in comps:
            acc += c.weight
            if u < acc:
                chosen = c
                break
        out.append(
            quantizer.quantize(mu + chosen.shift + rng.gauss(0.0, chosen.sd(mu))).code
        )
    return tuple(out)


@_equation("EQ-MEAS-INST-010")
@_equation("EQ-MEAS-NOISE-007")
@_equation("EQ-MEAS-NOISE-008")
@_scientific_method(
    "uncertis.noise_components", operation="measurement.signal.noise_mixture_components"
)
def noise_components(stage: ChainStage) -> tuple[NoiseComponent, ...]:
    """Return the normal components of a chain noise stage.

    Args:
        stage: A white Gaussian :class:`NoiseStage`, an affine
            :class:`HeteroscedasticNoiseStage` or an
            :class:`OutlierMixtureNoiseStage`.

    Returns:
        ``N(0, s^2)``, ``N(0, (a + b |mu|)^2)`` or
        ``(1 - p) N(0, s^2) + p N(0, (k s)^2)`` as components; a component of
        weight zero is dropped.

    Raises:
        ValueError: If the stage has no normal-mixture form (coloured noise,
            a user function for the standard deviation, a cross-channel
            covariance, a non-noise stage).

    References:
        [EQ-MEAS-INST-010], [EQ-MEAS-NOISE-007], [EQ-MEAS-NOISE-008].

    """
    if isinstance(stage, NoiseStage) and isinstance(stage.model, WhiteNoise):
        return (NoiseComponent(1.0, stage.model.sigma),)
    if isinstance(stage, HeteroscedasticNoiseStage):
        if stage.function is not None:
            raise ValueError("a user function for the standard deviation is not affine")
        return (NoiseComponent(1.0, stage.offset_sd, stage.slope_sd),)
    if isinstance(stage, OutlierMixtureNoiseStage):
        p = stage.fraction
        out = []
        if p < 1.0:
            out.append(NoiseComponent(1.0 - p, stage.sigma))
        if p > 0.0:
            out.append(NoiseComponent(p, stage.scale_ratio * stage.sigma))
        return tuple(out)
    raise ValueError(
        "the stage has no normal-mixture form: "
        f"{type(stage).__name__} (a cross-channel or coloured stage is not "
        "a per-sample mixture)"
    )


@_equation("EQ-MEAS-INST-010")
def _mixed_chain_parts(
    chain: MeasurementChain, path_known: bool
) -> tuple[Quantizer, tuple[NoiseComponent, ...]]:
    """Check a chain of deterministic stages, one noise stage and a quantizer.

    Args:
        chain: The chain.
        path_known: Whether the caller asserts the input path of a
            path-dependent stage.

    Returns:
        The quantizer and the components of the noise stage.

    Raises:
        ValueError: If the chain is not of that form, has a dither, has a
            noise stage anywhere else or has a path-dependent stage without
            ``path_known``.

    References:
        [EQ-MEAS-INST-010]. No mathematical equation is evaluated.

    """
    quant = chain.quantize_stage
    if quant is None or len(chain.stages) < 2:
        raise ValueError("the chain needs a noise stage and a quantizer")
    if quant.dither is not None:
        raise ValueError("a dithered quantizer has no per-sample mixture law")
    noise_types = (NoiseStage, HeteroscedasticNoiseStage, OutlierMixtureNoiseStage)
    others = (CrossChannelNoiseStage,)
    for stage in chain.stages[:-2]:
        if isinstance(stage, (*noise_types, *others)):
            raise ValueError("noise before the last noise stage has no closed form")
    if not path_known and any(
        getattr(stage, "path_dependent", False) for stage in chain.stages
    ):
        raise ValueError(
            "a path-dependent stage makes the law conditional on the input "
            "path; pass path_known=True to state that q is the actual path"
        )
    return quant.quantizer, noise_components(chain.stages[-2])


@_equation("EQ-MEAS-INST-010")
@_scientific_method(
    "uncertis.chain_quantized_code_laws",
    operation="measurement.instrument_chain.quantized_code_distribution",
)
def chain_quantized_code_laws(
    chain: MeasurementChain,
    q: Sequence[float],
    dt: float = 1.0,
    *,
    path_known: bool = False,
) -> tuple[dict[int, float], ...]:
    """Return the exact code law of every sample of a chain.

    Args:
        chain: Deterministic stages, one noise stage (white, affine
            heteroscedastic or outlier mixture) and a quantizer last.
        q: Quantity values.
        dt: Sampling interval.
        path_known: Assert the input path for a path-dependent stage.

    Returns:
        :func:`quantized_code_law` at the latent value of each sample.

    References:
        [EQ-MEAS-INST-010].

    """
    quantizer, comps = _mixed_chain_parts(chain, path_known)
    latent = chain.predict_latent(q, dt)
    return tuple(quantized_code_law(quantizer, mu, comps) for mu in latent)


@_equation("EQ-MEAS-INST-009")
@_equation("EQ-MEAS-INST-010")
@_scientific_method(
    "uncertis.chain_quantized_log_likelihood",
    operation="measurement.instrument_chain.quantized_likelihood",
)
def chain_quantized_log_likelihood(
    chain: MeasurementChain,
    codes: Sequence[int],
    q: Sequence[float],
    dt: float = 1.0,
    *,
    path_known: bool = False,
) -> float:
    """Return the exact log-likelihood of codes recorded through a chain.

    Args:
        chain: As in :func:`chain_quantized_code_laws`.
        codes: Observed codes, one per sample.
        q: Quantity values.
        dt: Sampling interval.
        path_known: Assert the input path for a path-dependent stage.

    Returns:
        The log-likelihood of :func:`quantized_log_likelihood` at the latent
        values; for white noise it equals the base chain's.

    References:
        [EQ-MEAS-INST-010], [EQ-MEAS-INST-009].

    """
    quantizer, comps = _mixed_chain_parts(chain, path_known)
    if len(codes) != len(q):
        raise ValueError("codes and q must have the same length")
    latent = chain.predict_latent(q, dt)
    return quantized_log_likelihood(quantizer, codes, latent, comps)


# ------------------------------------------------------------------ play


class PlayScan:
    """The play operator of half-width ``h`` with its state along a scan.

    ``y_k = max(x_k - h, min(x_k + h, y_(k-1)))``: the output stays while the
    input moves inside the band ``[y - h, y + h]`` and follows the input at
    distance ``h`` when it leaves the band. The state ``y`` and the time of
    the last reading are carried from one :meth:`update` to the next.

    References:
        [EQ-MEAS-INST-011], [EQ-MEAS-INST-003].

    """

    @_equation("EQ-MEAS-INST-011")
    def __init__(self, half_width: float, initial_output: float) -> None:
        """Store the half-width and the initial memory.

        Args:
            half_width: ``h >= 0``.
            initial_output: ``y_0``, the memory before the first reading.

        Raises:
            ValueError: If an argument is not finite or ``h`` is negative.

        References:
            [EQ-MEAS-INST-011]. No mathematical equation is evaluated.

        """
        h = require_finite_real(half_width, name="half_width")
        if h < 0.0:
            raise ValueError("half_width must not be negative")
        self.half_width = h
        self.initial_output = require_finite_real(initial_output, name="initial_output")
        self.output = self.initial_output
        self.time: float | None = None

    @_equation("EQ-MEAS-INST-011")
    def reset(self) -> None:
        """Return to the initial memory and forget the scan time.

        References:
            [EQ-MEAS-INST-011]. No mathematical equation is evaluated.

        """
        self.output = self.initial_output
        self.time = None

    @_equation("EQ-MEAS-INST-011")
    def update(self, time: float, x: float) -> float:
        """Apply one reading of the input at ``time``.

        Args:
            time: Time of the reading; must exceed that of the last reading.
            x: Input value.

        Returns:
            The new output ``max(x - h, min(x + h, y))``.

        Raises:
            ValueError: If the time does not increase: a scan is a path in
                time, and reordering it changes the output.

        References:
            [EQ-MEAS-INST-011].

        """
        t = require_finite_real(time, name="time")
        v = require_finite_real(x, name="x")
        if self.time is not None and not t > self.time:
            raise ValueError(
                f"the scan is not ordered in time: t = {t:g} does not follow "
                f"t = {self.time:g}"
            )
        self.output = max(v - self.half_width, min(v + self.half_width, self.output))
        self.time = t
        return self.output

    @_equation("EQ-MEAS-INST-011")
    def run(self, times: Sequence[float], inputs: Sequence[float]) -> tuple[float, ...]:
        """Return the outputs of a whole scan, continuing from the state.

        Args:
            times: Strictly increasing reading times.
            inputs: Input values, one per time.

        Returns:
            One output per reading.

        Raises:
            ValueError: If the lengths differ or the times are not ordered.

        References:
            [EQ-MEAS-INST-011].

        """
        if len(times) != len(inputs):
            raise ValueError("times and inputs must have the same length")
        return tuple(self.update(t, x) for t, x in zip(times, inputs, strict=True))


@dataclass(frozen=True)
class HysteresisLoop:
    """The up-scan and the down-scan of the same inputs.

    Attributes:
        inputs: The ascending inputs.
        up: Outputs of the ascending scan.
        down: Outputs of the descending scan at the same inputs.
        gap: ``down - up`` at each input.
        half_width: The half-width ``h`` of the play.

    References:
        [EQ-MEAS-INST-011].

    """

    inputs: tuple[float, ...]
    up: tuple[float, ...]
    down: tuple[float, ...]
    gap: tuple[float, ...]
    half_width: float


@_equation("EQ-MEAS-INST-011")
@_scientific_method(
    "uncertis.hysteresis_loop", operation="measurement.instrument_chain.play_hysteresis"
)
def hysteresis_loop(half_width: float, inputs: Sequence[float]) -> HysteresisLoop:
    """Return the up-scan and down-scan of a play over ascending inputs.

    The ascending scan starts locked on its branch (``y_0 = x_0 - h``); the
    descending scan starts from the output at the top.

    Args:
        half_width: ``h >= 0``.
        inputs: Strictly ascending inputs, at least two.

    Returns:
        The :class:`HysteresisLoop`. Its gap is ``min(2 h, x_max - x)``: the
        full loop width ``2 h`` wherever the descending branch has locked
        (``x <= x_max - 2 h``), and the remaining distance to the top inside
        the last ``2 h``.

    Raises:
        ValueError: If the inputs are not strictly ascending or fewer than
            two.

    References:
        [EQ-MEAS-INST-011].

    """
    xs = tuple(require_finite_real(v, name="inputs") for v in inputs)
    if len(xs) < 2 or any(not b > a for a, b in zip(xs[:-1], xs[1:], strict=True)):
        raise ValueError("inputs must be at least two strictly ascending values")
    h = require_finite_real(half_width, name="half_width")
    up_scan = PlayScan(h, xs[0] - h)
    up = up_scan.run(list(range(len(xs))), xs)
    down_scan = PlayScan(h, up[-1])
    order = list(range(len(xs) - 1, -1, -1))
    down_rev = down_scan.run(list(range(len(xs))), [xs[i] for i in order])
    down = tuple(reversed(down_rev))
    gap = tuple(d - u for d, u in zip(down, up, strict=True))
    return HysteresisLoop(xs, up, down, gap, h)


class KnownPathPlayStage(ChainStage):
    """A play operator of half-width ``h`` for a path the caller declares.

    Unlike :class:`~uncertis.measurement.HysteresisStage` (total width
    ``2 h``) it carries its declaration with it: the quantities are the
    actual path from the initial memory, optionally with their reading
    times, which must increase. A chain that holds it is accepted by the
    inverse adapters, because for a fixed path and a fixed half-width the
    latent map is smooth in the parameters of the stages after it.

    References:
        [EQ-MEAS-INST-011].

    """

    name = "known_path_play"
    path_dependent = True

    @_equation("EQ-MEAS-INST-011")
    def __init__(
        self,
        half_width: float,
        initial_output: float,
        times: Sequence[float] | None = None,
    ) -> None:
        """Store the play and the optional reading times.

        Args:
            half_width: ``h >= 0``.
            initial_output: ``y_0``.
            times: Optional reading times of the record; otherwise ``k dt``.

        Raises:
            ValueError: If an argument is invalid or the times are not
                strictly increasing.

        References:
            [EQ-MEAS-INST-011]. No mathematical equation is evaluated.

        """
        PlayScan(half_width, initial_output)
        self.half_width = float(half_width)
        self.initial_output = float(initial_output)
        self.times: tuple[float, ...] | None = None
        if times is not None:
            ts = tuple(require_finite_real(t, name="times") for t in times)
            if any(not b > a for a, b in zip(ts[:-1], ts[1:], strict=True)):
                raise ValueError("the scan is not ordered in time")
            self.times = ts

    @_equation("EQ-MEAS-INST-011")
    def apply(self, values: list[float], dt: float, rng: random.Random) -> list[float]:
        """Return the play output along the path ``values``.

        Args:
            values: Input path.
            dt: Sampling interval.
            rng: Generator (unused).

        Returns:
            The outputs.

        References:
            [EQ-MEAS-INST-011].

        """
        del rng
        return self.apply_latent(values, dt)

    @_equation("EQ-MEAS-INST-011")
    def apply_latent(self, values: list[float], dt: float) -> list[float]:
        """Return the play output along the path; it is deterministic.

        Args:
            values: Input path.
            dt: Sampling interval, used when no times were declared.

        Returns:
            The outputs.

        Raises:
            ValueError: If declared times do not match the record length.

        References:
            [EQ-MEAS-INST-011].

        """
        if self.times is None:
            times: Sequence[float] = [k * dt for k in range(len(values))]
        elif len(self.times) != len(values):
            raise ValueError("times needs one value per sample")
        else:
            times = self.times
        scan = PlayScan(self.half_width, self.initial_output)
        return list(scan.run(times, values))

    @_equation("EQ-MEAS-INST-011")
    def derivative(self, value: float) -> tuple[float, str | None]:
        """Return ``nan``: the slope is 1 or 0 depending on the path.

        Args:
            value: Input value (unused).

        Returns:
            ``nan`` and a warning.

        References:
            [EQ-MEAS-INST-011].

        """
        del value
        return _NAN, "the play operator has no derivative from the value alone"


# ------------------------------------------------------------- influence


@dataclass(frozen=True)
class InfluenceLinearization:
    """Sensitivities of the influence model, per sample.

    Attributes:
        values: The noise-free output ``y_k``.
        sensitivities: For each name of :data:`INFLUENCE_INPUTS` the
            derivative ``dy_k / d name`` per sample.

    References:
        [EQ-MEAS-INST-012]. No mathematical equation is evaluated.

    """

    values: tuple[float, ...]
    sensitivities: Mapping[str, tuple[float, ...]]


@dataclass(frozen=True)
class InfluencePropagation:
    """First-order propagation of the influence model through a chain.

    Attributes:
        values: Noise-free output of the chain after the stage.
        variance: ``Var(y_k)`` per sample.
        covariance: Record covariance ``Cov(y_k, y_l)``.
        contributions: Variance share of each input per sample,
            ``(s_k u)^2``; the shared parameters appear on the diagonal
            here and in the off-diagonal of ``covariance``.

    References:
        [EQ-MEAS-INST-012]. No mathematical equation is evaluated.

    """

    values: tuple[float, ...]
    variance: tuple[float, ...]
    covariance: tuple[tuple[float, ...], ...]
    contributions: Mapping[str, tuple[float, ...]]


class InfluenceResponseStage(ChainStage):
    """``y = g (1 + a (T - T0)) (1 + r t) x + c z + b``.

    ``T`` is the temperature and ``z`` a cross-sensitive input, each one value
    for the record or one per sample; ``t = start + k dt`` is the age at
    sample ``k`` and ``r`` the relative aging rate of the gain.

    References:
        [EQ-MEAS-INST-012], [EQ-MEAS-INST-007].

    """

    name = "influence_response"

    @_equation("EQ-MEAS-INST-012")
    def __init__(
        self,
        gain: float,
        offset: float = 0.0,
        *,
        temperature_coefficient: float = 0.0,
        reference_temperature: float = 0.0,
        temperature: float | Sequence[float] = 0.0,
        cross_coefficient: float = 0.0,
        cross_input: float | Sequence[float] = 0.0,
        aging_rate: float = 0.0,
        start_time: float = 0.0,
    ) -> None:
        """Store the response and its influence inputs.

        Args:
            gain: ``g``, the gain at ``T0`` and age zero.
            offset: ``b``.
            temperature_coefficient: ``a``, relative gain change per unit
                temperature.
            reference_temperature: ``T0``.
            temperature: ``T``, a number or one per sample.
            cross_coefficient: ``c``.
            cross_input: ``z``, a number or one per sample.
            aging_rate: ``r``, relative gain change per unit time.
            start_time: Age of the first sample.

        Raises:
            ValueError: If a value is not finite.

        References:
            [EQ-MEAS-INST-012]. No mathematical equation is evaluated.

        """
        self.gain = require_finite_real(gain, name="gain")
        self.offset = require_finite_real(offset, name="offset")
        self.temperature_coefficient = require_finite_real(
            temperature_coefficient, name="temperature_coefficient"
        )
        self.reference_temperature = require_finite_real(
            reference_temperature, name="reference_temperature"
        )
        self.cross_coefficient = require_finite_real(
            cross_coefficient, name="cross_coefficient"
        )
        self.aging_rate = require_finite_real(aging_rate, name="aging_rate")
        self.start_time = require_finite_real(start_time, name="start_time")
        self.temperature = self._declared(temperature, "temperature")
        self.cross_input = self._declared(cross_input, "cross_input")

    @staticmethod
    @_equation("EQ-MEAS-INST-012")
    def _declared(
        value: float | Sequence[float], name: str
    ) -> float | tuple[float, ...]:
        """Return a declared input as a float or a tuple of floats.

        Args:
            value: A number or a sequence.
            name: Name used in error messages.

        Returns:
            The checked value.

        References:
            [EQ-MEAS-INST-012]. No mathematical equation is evaluated.

        """
        if isinstance(value, (int, float)):
            return require_finite_real(value, name=name)
        return tuple(require_finite_real(v, name=name) for v in value)

    @staticmethod
    @_equation("EQ-MEAS-INST-012")
    def _per_sample(value: float | tuple[float, ...], n: int, name: str) -> list[float]:
        """Return one value per sample.

        Args:
            value: Declared input.
            n: Number of samples.
            name: Name used in error messages.

        Returns:
            The values.

        Raises:
            ValueError: If a per-sample input has the wrong length.

        References:
            [EQ-MEAS-INST-012]. No mathematical equation is evaluated.

        """
        if isinstance(value, float):
            return [value] * n
        if len(value) != n:
            raise ValueError(f"{name} needs one value per sample")
        return list(value)

    @_equation("EQ-MEAS-INST-012")
    def apply(self, values: list[float], dt: float, rng: random.Random) -> list[float]:
        """Return ``y_k`` for the quantities ``values``.

        Args:
            values: Quantity values.
            dt: Sampling interval.
            rng: Generator (unused).

        Returns:
            The indications.

        References:
            [EQ-MEAS-INST-012].

        """
        del rng
        return self.apply_latent(values, dt)

    @_equation("EQ-MEAS-INST-012")
    def apply_latent(self, values: list[float], dt: float) -> list[float]:
        """Return ``g (1 + a (T - T0)) (1 + r t) x + c z + b``; deterministic.

        Args:
            values: Quantity values.
            dt: Sampling interval.

        Returns:
            The indications.

        References:
            [EQ-MEAS-INST-012].

        """
        n = len(values)
        temps = self._per_sample(self.temperature, n, "temperature")
        cross = self._per_sample(self.cross_input, n, "cross_input")
        return [
            self.gain
            * (
                1.0
                + self.temperature_coefficient * (temps[k] - self.reference_temperature)
            )
            * (1.0 + self.aging_rate * (self.start_time + k * dt))
            * v
            + self.cross_coefficient * cross[k]
            + self.offset
            for k, v in enumerate(values)
        ]

    @_equation("EQ-MEAS-INST-012")
    def derivative(self, value: float) -> tuple[float, str | None]:
        """Return ``dy/dx`` when it does not depend on the sample.

        Args:
            value: Quantity value (unused: the response is linear in x).

        Returns:
            ``g (1 + a (T - T0))`` for a record with one temperature and no
            aging, otherwise ``nan`` with a warning (use :meth:`linearize`).

        References:
            [EQ-MEAS-INST-012].

        """
        del value
        if not isinstance(self.temperature, float) or self.aging_rate != 0.0:
            return _NAN, "the slope varies by sample: use linearize()"
        f_t = 1.0 + self.temperature_coefficient * (
            self.temperature - self.reference_temperature
        )
        return self.gain * f_t, None

    @_equation("EQ-MEAS-INST-012")
    def linearize(self, q: Sequence[float], dt: float = 1.0) -> InfluenceLinearization:
        """Return the derivatives of the output in every input.

        Args:
            q: Quantity values.
            dt: Sampling interval.

        Returns:
            ``dy/dx = g f_T f_t``, ``dy/dT = g a f_t x``, ``dy/dz = c``,
            ``dy/dg = f_T f_t x``, ``dy/da = g (T - T0) f_t x``,
            ``dy/dc = z``, ``dy/db = 1`` and ``dy/dr = g f_T t x`` with
            ``f_T = 1 + a (T - T0)`` and ``f_t = 1 + r t``.

        References:
            [EQ-MEAS-INST-012].

        """
        xs = [require_finite_real(v, name="q") for v in q]
        n = len(xs)
        temps = self._per_sample(self.temperature, n, "temperature")
        cross = self._per_sample(self.cross_input, n, "cross_input")
        g, a, c = self.gain, self.temperature_coefficient, self.cross_coefficient
        rows: dict[str, list[float]] = {name: [] for name in INFLUENCE_INPUTS}
        out = []
        for k, x in enumerate(xs):
            dtemp = temps[k] - self.reference_temperature
            age = self.start_time + k * dt
            f_temp = 1.0 + a * dtemp
            f_age = 1.0 + self.aging_rate * age
            out.append(g * f_temp * f_age * x + c * cross[k] + self.offset)
            rows["x"].append(g * f_temp * f_age)
            rows["T"].append(g * a * f_age * x)
            rows["z"].append(c)
            rows["gain"].append(f_temp * f_age * x)
            rows["a"].append(g * dtemp * f_age * x)
            rows["c"].append(cross[k])
            rows["offset"].append(1.0)
            rows["rate"].append(g * f_temp * age * x)
        return InfluenceLinearization(
            tuple(out), {name: tuple(v) for name, v in rows.items()}
        )

    @_equation("EQ-MEAS-INST-012")
    @_source(
        "REF-JCGM-100-2008",
        where="Section 5.2.2, Eq. (16); Annex H.2.3, Eq. (H.9)",
        review="equation_read",
        relation="background",
    )
    def propagate(
        self,
        q: Sequence[float],
        dt: float,
        uncertainties: Mapping[str, float],
        *,
        shared_temperature: bool = False,
        shared_cross_input: bool = False,
        downstream: Sequence[ChainStage] = (),
    ) -> InfluencePropagation:
        """Return the first-order variance and covariance of the record.

        The inputs are independent. The parameters ``gain``, ``a``, ``c``,
        ``offset`` and ``rate`` are one unknown for the whole record, so they
        correlate the samples; ``x`` is independent from sample to sample, and
        ``T`` and ``z`` are independent per sample unless declared shared
        (one unknown temperature or cross input for the record).

        Args:
            q: Quantity values.
            dt: Sampling interval.
            uncertainties: Standard uncertainty by input name (any of
                :data:`INFLUENCE_INPUTS`; missing names are zero).
            shared_temperature: ``T`` is one common unknown value.
            shared_cross_input: ``z`` is one common unknown value.
            downstream: Deterministic stages after this one; the first-order
                result is scaled by the product of their derivatives.

        Returns:
            The :class:`InfluencePropagation`.

        Raises:
            ValueError: If a name is unknown, an uncertainty is negative or a
                downstream derivative does not exist.

        References:
            [EQ-MEAS-INST-012], [REF-JCGM-100-2008].

        """
        for name, u in uncertainties.items():
            if name not in INFLUENCE_INPUTS:
                raise ValueError(f"unknown input {name!r}")
            if require_finite_real(u, name=name) < 0.0:
                raise ValueError("uncertainties must not be negative")
        u_of = {name: float(uncertainties.get(name, 0.0)) for name in INFLUENCE_INPUTS}
        lin = self.linearize(q, dt)
        n = len(lin.values)
        scale = [1.0] * n
        values = list(lin.values)
        for stage in downstream:
            for k, v in enumerate(values):
                d, _warning = stage.derivative(v)
                if not math.isfinite(d):
                    raise ValueError(f"{stage.name} has no derivative at sample {k}")
                scale[k] *= d
            values = stage.apply_latent(values, dt)
        shared = {"gain", "a", "c", "offset", "rate"}
        if shared_temperature:
            shared.add("T")
        if shared_cross_input:
            shared.add("z")
        sens = {
            name: [scale[k] * s for k, s in enumerate(lin.sensitivities[name])]
            for name in INFLUENCE_INPUTS
        }
        cov = [[0.0] * n for _ in range(n)]
        contributions: dict[str, tuple[float, ...]] = {}
        for name in INFLUENCE_INPUTS:
            u = u_of[name]
            contributions[name] = tuple((s * u) ** 2 for s in sens[name])
            if name in shared:
                for k in range(n):
                    for ell in range(n):
                        cov[k][ell] += sens[name][k] * sens[name][ell] * u * u
            else:
                for k in range(n):
                    cov[k][k] += (sens[name][k] * u) ** 2
        variance = tuple(cov[k][k] for k in range(n))
        return InfluencePropagation(
            tuple(values),
            variance,
            tuple(tuple(row) for row in cov),
            contributions,
        )
