"""Instrument record and a composable operator chain.

An observation is a sequence of declared stages: response, drift, noise,
clipping and quantization, in the order the hardware applies them. There is
no universal order (quantization after clipping differs from clipping after
quantization), so the chain exposes the order it was given and refuses an
order that cannot be simulated. This module gives:

- :class:`InstrumentSpec`, the identity, range, resolution, response,
  environmental validity, calibration link and limitations of an
  instrument, with an :class:`AccuracyStatement` that becomes a standard
  uncertainty only when it states a distribution and its provenance
  [EQ-MEAS-NOISE-006];
- stage operators (:class:`ResponseStage`, :class:`DriftStage`,
  :class:`NoiseStage`, :class:`ClipStage`, :class:`QuantizeStage`) and
  :class:`MeasurementChain`, which composes them and exposes ``simulate``,
  ``predict_latent``, ``log_likelihood``, ``linearize`` and capability flags
  [EQ-MEAS-NOISE-006].

The log-likelihood is exact only for a deterministic map to the analog
mean, one white Gaussian noise stage and a quantizer directly after it
(the case of :class:`uncertis.measurement.signal.instruments.GaussianQuantizedChain`).
For any other chain it is refused instead of being approximated silently.

The adapter to ``workflow.InverseStudy`` is in ``workflow.chain_inverse``:
``workflow`` is layer 7 and ``measurement`` is layer 5. Further stages are in
:mod:`uncertis.measurement.signal.chain_stages`.

These are analytical instrument surrogates, not instrument drivers.

References:
    [REF-JCGM-100-2008], [REF-JCGM-GUM-6-2020], [REF-JCGM-200-2012].

"""

from __future__ import annotations

import math
import random
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from uncertis._scimeta import equation as _equation
from uncertis.core import require_finite_real
from uncertis.core._checks import finite_real, positive_real
from uncertis.measurement.signal.instruments import (
    AffineResponse,
    PolynomialResponse,
    QuantizedReading,
    Quantizer,
)
from uncertis.measurement.signal.noise_models import (
    Dither,
    DitheredReading,
    LinearDrift,
    NoiseModel,
    WhiteNoise,
    dithered_reading,
)

__all__ = [
    "AccuracyStatement",
    "ChainResult",
    "ChainStage",
    "ClipStage",
    "DriftStage",
    "InstrumentSpec",
    "Linearization",
    "MeasurementChain",
    "NoiseStage",
    "QuantizeStage",
    "ResponseStage",
]

_DISTRIBUTIONS = ("uniform", "triangular", "normal")


@dataclass(frozen=True)
class AccuracyStatement:
    """A stated accuracy ``+/- a`` with the evidence needed to use it.

    Attributes:
        half_width: The half-width ``a``, positive.
        distribution: ``"uniform"``, ``"triangular"`` or ``"normal"``.
        coverage_factor: ``k`` with ``a = k u`` for a normal distribution
            (required there, for example 2 for roughly 95 percent).
        provenance: Where the statement comes from (certificate, data
            sheet, calibration report); required.

    References:
        [EQ-MEAS-NOISE-006], [REF-JCGM-100-2008].

    """

    half_width: float
    distribution: str
    provenance: str
    coverage_factor: float | None = None

    @_equation("EQ-MEAS-NOISE-006")
    def __post_init__(self) -> None:
        """Validate the statement.

        Raises:
            ValueError: If the half-width is not positive, the distribution
                is unknown, a normal statement has no coverage factor above
                zero, or no provenance is given.

        References:
            [EQ-MEAS-NOISE-006]. No mathematical equation is evaluated.

        """
        a = require_finite_real(self.half_width, name="half_width")
        if a <= 0.0:
            raise ValueError("half_width must be positive")
        if self.distribution not in _DISTRIBUTIONS:
            raise ValueError(f"distribution must be one of {_DISTRIBUTIONS}")
        if not self.provenance.strip():
            raise ValueError("an accuracy statement needs its provenance")
        if self.distribution == "normal":
            if self.coverage_factor is None or not self.coverage_factor > 0.0:
                raise ValueError("a normal statement needs a positive coverage factor")

    @_equation("EQ-MEAS-NOISE-006")
    def standard_uncertainty(self) -> float:
        """Return the standard uncertainty implied by the statement.

        Returns:
            ``a / sqrt(3)`` (uniform), ``a / sqrt(6)`` (triangular) or
            ``a / k`` (normal).

        References:
            [EQ-MEAS-NOISE-006].

        """
        if self.distribution == "uniform":
            return self.half_width / math.sqrt(3.0)
        if self.distribution == "triangular":
            return self.half_width / math.sqrt(6.0)
        assert self.coverage_factor is not None
        return self.half_width / self.coverage_factor


@dataclass(frozen=True)
class InstrumentSpec:
    """Identity and declared properties of an instrument.

    Attributes:
        instrument_id: Identifier.
        serial_number: Serial number, or ``None`` if not recorded.
        measurement_range: ``(low, high)`` of the indication or quantity the
            instrument is specified for.
        resolution: Smallest distinguishable change, positive, or ``None``.
        response: Static response, or ``None`` if not declared.
        environment: Validity limits per influence quantity, each a
            ``(low, high)`` pair (for example ``{"temperature_C": (15, 30)}``).
        calibration_link: Identifier of the calibration it traces to, or
            ``None``.
        accuracy: A stated accuracy, or ``None``.
        limitations: Free-text limitations that travel with the record.

    References:
        [EQ-MEAS-NOISE-006], [REF-JCGM-200-2012].

    """

    instrument_id: str
    measurement_range: tuple[float, float]
    serial_number: str | None = None
    resolution: float | None = None
    response: AffineResponse | PolynomialResponse | None = None
    environment: Mapping[str, tuple[float, float]] = field(default_factory=dict)
    calibration_link: str | None = None
    accuracy: AccuracyStatement | None = None
    limitations: tuple[str, ...] = ()

    @_equation("EQ-MEAS-NOISE-006")
    def __post_init__(self) -> None:
        """Validate the record.

        References:
            [EQ-MEAS-NOISE-006]. No mathematical equation is evaluated.

        """
        if not self.instrument_id.strip():
            raise ValueError("instrument_id must not be empty")
        lo, hi = self.measurement_range
        if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
            raise ValueError("measurement_range must be finite with low < high")
        if self.resolution is not None and not (
            math.isfinite(self.resolution) and self.resolution > 0.0
        ):
            raise ValueError("resolution must be positive and finite")
        for name, (a, b) in self.environment.items():
            if not (math.isfinite(a) and math.isfinite(b) and a <= b):
                raise ValueError(f"environment limits of {name!r} are invalid")

    @_equation("EQ-MEAS-NOISE-006")
    def in_range(self, value: float) -> bool:
        """Return whether ``value`` lies inside the specified range.

        Args:
            value: Indication or quantity value.

        Returns:
            ``True`` for ``low <= value <= high``.

        References:
            [EQ-MEAS-NOISE-006]. No mathematical equation is evaluated.

        """
        lo, hi = self.measurement_range
        return lo <= require_finite_real(value, name="value") <= hi

    @_equation("EQ-MEAS-NOISE-006")
    def environment_violations(
        self, conditions: Mapping[str, float]
    ) -> tuple[str, ...]:
        """Return the influence quantities outside their validity limits.

        Args:
            conditions: Current values by name. A declared quantity that is
                missing counts as a violation (unknown is not valid).

        Returns:
            Sorted names that are missing or outside their limits.

        References:
            [EQ-MEAS-NOISE-006]. No mathematical equation is evaluated.

        """
        bad: list[str] = []
        for name, (lo, hi) in self.environment.items():
            if name not in conditions or not lo <= conditions[name] <= hi:
                bad.append(name)
        return tuple(sorted(bad))

    @property
    @_equation("EQ-MEAS-INST-002")
    @_equation("EQ-MEAS-NOISE-006")
    def resolution_standard_uncertainty(self) -> float | None:
        """Return the standard uncertainty of the resolution, if declared.

        Returns:
            ``resolution / sqrt(12)``, the half-step rectangular model of
            [EQ-MEAS-INST-002], or ``None``.

        References:
            [EQ-MEAS-NOISE-006], [EQ-MEAS-INST-002].

        """
        if self.resolution is None:
            return None
        return self.resolution / math.sqrt(12.0)

    @property
    @_equation("EQ-MEAS-NOISE-006")
    def accuracy_standard_uncertainty(self) -> float | None:
        """Return the standard uncertainty of the stated accuracy.

        Returns:
            The value of :meth:`AccuracyStatement.standard_uncertainty`, or
            ``None`` when no accuracy statement with provenance is given.
            A bare number is never converted.

        References:
            [EQ-MEAS-NOISE-006].

        """
        if self.accuracy is None:
            return None
        return self.accuracy.standard_uncertainty()


# ----------------------------------------------------------------- stages


class ChainStage(ABC):
    """One operator of a measurement chain acting on a whole record.

    References:
        [EQ-MEAS-NOISE-006]. No mathematical equation is evaluated.

    """

    name: str = "stage"

    @abstractmethod
    @_equation("EQ-MEAS-NOISE-006")
    def apply(self, values: list[float], dt: float, rng: random.Random) -> list[float]:
        """Return the stage output for ``values`` sampled at interval ``dt``.

        Args:
            values: Stage input, one value per sample.
            dt: Sampling interval, positive.
            rng: Generator private to this stage.

        Returns:
            The stage output.

        References:
            [EQ-MEAS-NOISE-006]. No mathematical equation is evaluated.

        """

    @_equation("EQ-MEAS-NOISE-006")
    def apply_latent(self, values: list[float], dt: float) -> list[float]:
        """Return the noise-free output (default: the input unchanged).

        Args:
            values: Stage input.
            dt: Sampling interval.

        Returns:
            The noise-free output; stages that add noise or quantize leave
            the values unchanged.

        References:
            [EQ-MEAS-NOISE-006]. No mathematical equation is evaluated.

        """
        positive_real(dt, "dt")
        return list(values)

    @_equation("EQ-MEAS-NOISE-006")
    def derivative(self, value: float) -> tuple[float, str | None]:
        """Return ``d output / d input`` at ``value`` and a warning, if any.

        Args:
            value: Stage input value.

        Returns:
            The derivative (``nan`` where it does not exist) and a warning
            text or ``None``. The default is the identity, 1.

        References:
            [EQ-MEAS-NOISE-006]. No mathematical equation is evaluated.

        """
        del value
        return 1.0, None


class ResponseStage(ChainStage):
    """Static response ``r = h(q)``.

    References:
        [EQ-MEAS-NOISE-006], [EQ-MEAS-INST-003].

    """

    name = "response"

    @_equation("EQ-MEAS-NOISE-006")
    def __init__(self, response: AffineResponse | PolynomialResponse) -> None:
        """Store the response.

        Args:
            response: Affine or polynomial response.

        References:
            [EQ-MEAS-NOISE-006]. No mathematical equation is evaluated.

        """
        self.response = response

    @_equation("EQ-MEAS-INST-003")
    def apply(self, values: list[float], dt: float, rng: random.Random) -> list[float]:
        """Return ``h(q)`` for every sample.

        Args:
            values: Quantity values.
            dt: Sampling interval (unused).
            rng: Generator (unused).

        Returns:
            The indications.

        References:
            [EQ-MEAS-INST-003].

        """
        del rng
        positive_real(dt, "dt")
        return [float(self.response.forward(v)) for v in values]

    @_equation("EQ-MEAS-INST-003")
    def apply_latent(self, values: list[float], dt: float) -> list[float]:
        """Return the same as :meth:`apply`; the response is deterministic.

        Args:
            values: Quantity values.
            dt: Sampling interval (unused).

        Returns:
            The indications.

        References:
            [EQ-MEAS-INST-003].

        """
        positive_real(dt, "dt")
        return [float(self.response.forward(v)) for v in values]

    @_equation("EQ-MEAS-INST-003")
    def derivative(self, value: float) -> tuple[float, str | None]:
        """Return ``h'(q)``.

        Args:
            value: Quantity value.

        Returns:
            The slope and, outside the calibrated range, an extrapolation
            warning.

        Raises:
            ValueError: If a number is missing or infinite.

        References:
            [EQ-MEAS-INST-003].

        """
        finite_real(value, "value")
        resp = self.response
        if isinstance(resp, AffineResponse):
            slope = resp.gain
            lo_hi = resp.valid_range
        else:
            slope = math.fsum(
                j * c * value ** (j - 1)
                for j, c in enumerate(resp.coefficients)
                if j >= 1
            )
            lo_hi = resp.valid_range
        warning = None
        if lo_hi is not None and not lo_hi[0] <= value <= lo_hi[1]:
            warning = f"q = {value:g} lies outside the calibrated range"
        return slope, warning


class DriftStage(ChainStage):
    """Deterministic additive drift (the campaign starts at ``t = 0``).

    References:
        [EQ-MEAS-NOISE-006], [EQ-MEAS-NOISE-002].

    """

    name = "drift"

    @_equation("EQ-MEAS-NOISE-006")
    def __init__(self, drift: LinearDrift) -> None:
        """Store the drift.

        Args:
            drift: The linear drift.

        References:
            [EQ-MEAS-NOISE-006]. No mathematical equation is evaluated.

        """
        self.drift = drift

    @_equation("EQ-MEAS-NOISE-002")
    def apply(self, values: list[float], dt: float, rng: random.Random) -> list[float]:
        """Return ``values + d(k dt)``.

        Args:
            values: Stage input.
            dt: Sampling interval.
            rng: Generator (unused).

        Returns:
            The drifted values.

        References:
            [EQ-MEAS-NOISE-002].

        """
        del rng
        return self.apply_latent(values, dt)

    @_equation("EQ-MEAS-NOISE-002")
    def apply_latent(self, values: list[float], dt: float) -> list[float]:
        """Return ``values + d(k dt)``; the drift is deterministic.

        Args:
            values: Stage input.
            dt: Sampling interval.

        Returns:
            The drifted values.

        References:
            [EQ-MEAS-NOISE-002].

        """
        d = self.drift.series(len(values), dt)
        return [v + x for v, x in zip(values, d, strict=True)]


class NoiseStage(ChainStage):
    """Additive zero-mean noise from a :class:`NoiseModel`.

    References:
        [EQ-MEAS-NOISE-006], [EQ-MEAS-NOISE-001].

    """

    name = "noise"

    @_equation("EQ-MEAS-NOISE-006")
    def __init__(self, model: NoiseModel) -> None:
        """Store the noise model.

        Args:
            model: White, Gauss-Markov, random-walk or flicker noise.

        References:
            [EQ-MEAS-NOISE-006]. No mathematical equation is evaluated.

        """
        self.model = model

    @_equation("EQ-MEAS-NOISE-001")
    def apply(self, values: list[float], dt: float, rng: random.Random) -> list[float]:
        """Return ``values + noise``.

        Args:
            values: Stage input.
            dt: Sampling interval.
            rng: Generator private to this stage.

        Returns:
            The noisy values.

        References:
            [EQ-MEAS-NOISE-001].

        """
        e = self.model.simulate(len(values), dt, rng)
        return [v + x for v, x in zip(values, e, strict=True)]


class ClipStage(ChainStage):
    """Clipping to ``[lower, upper]`` (analog saturation).

    References:
        [EQ-MEAS-NOISE-006].

    """

    name = "clip"

    @_equation("EQ-MEAS-NOISE-006")
    def __init__(self, lower: float, upper: float) -> None:
        """Store the bounds.

        Args:
            lower: Lower bound.
            upper: Upper bound, above ``lower``.

        Raises:
            ValueError: If the bounds are not ordered.

        References:
            [EQ-MEAS-NOISE-006]. No mathematical equation is evaluated.

        """
        lo = require_finite_real(lower, name="lower")
        hi = require_finite_real(upper, name="upper")
        if lo >= hi:
            raise ValueError("lower must be below upper")
        self.lower, self.upper = lo, hi

    @_equation("EQ-MEAS-NOISE-006")
    def apply(self, values: list[float], dt: float, rng: random.Random) -> list[float]:
        """Return the values clipped to the bounds.

        Args:
            values: Stage input.
            dt: Sampling interval (unused).
            rng: Generator (unused).

        Returns:
            The clipped values.

        References:
            [EQ-MEAS-NOISE-006]. No mathematical equation is evaluated.

        """
        del rng
        positive_real(dt, "dt")
        return [min(max(v, self.lower), self.upper) for v in values]

    @_equation("EQ-MEAS-NOISE-006")
    def apply_latent(self, values: list[float], dt: float) -> list[float]:
        """Return the same as :meth:`apply`; clipping is deterministic.

        Args:
            values: Stage input.
            dt: Sampling interval (unused).

        Returns:
            The clipped values.

        References:
            [EQ-MEAS-NOISE-006]. No mathematical equation is evaluated.

        """
        positive_real(dt, "dt")
        return [min(max(v, self.lower), self.upper) for v in values]

    @_equation("EQ-MEAS-NOISE-006")
    def derivative(self, value: float) -> tuple[float, str | None]:
        """Return 1 inside the bounds, 0 outside, ``nan`` at a bound.

        Args:
            value: Stage input value.

        Returns:
            The derivative and a warning at a bound, where it is undefined.

        References:
            [EQ-MEAS-NOISE-006]. No mathematical equation is evaluated.

        """
        if value in (self.lower, self.upper):
            return math.nan, f"clip is not differentiable at {value:g}"
        inside = self.lower < value < self.upper
        return (1.0 if inside else 0.0), None


class QuantizeStage(ChainStage):
    """Quantization with an optional dither; always the last stage.

    References:
        [EQ-MEAS-NOISE-006], [EQ-MEAS-INST-001], [EQ-MEAS-NOISE-005].

    """

    name = "quantize"

    @_equation("EQ-MEAS-NOISE-006")
    def __init__(self, quantizer: Quantizer, dither: Dither | None = None) -> None:
        """Store the quantizer and the dither.

        Args:
            quantizer: The quantizer.
            dither: Optional dither added before quantization.

        References:
            [EQ-MEAS-NOISE-006]. No mathematical equation is evaluated.

        """
        self.quantizer = quantizer
        self.dither = dither

    @_equation("EQ-MEAS-INST-001")
    @_equation("EQ-MEAS-NOISE-005")
    def readings(
        self, values: Sequence[float], rng: random.Random
    ) -> tuple[DitheredReading, ...]:
        """Return the raw readings with their dither.

        Args:
            values: Analog values.
            rng: Generator private to this stage.

        Returns:
            One :class:`DitheredReading` per value; the raw code and its
            saturation status are preserved.

        References:
            [EQ-MEAS-NOISE-005], [EQ-MEAS-INST-001].

        """
        out: list[DitheredReading] = []
        for v in values:
            if self.dither is None:
                r = self.quantizer.quantize(v)
                out.append(DitheredReading(r, 0.0, r.value))
            else:
                out.append(dithered_reading(self.quantizer, v, self.dither, rng))
        return tuple(out)

    @_equation("EQ-MEAS-NOISE-005")
    def apply(self, values: list[float], dt: float, rng: random.Random) -> list[float]:
        """Return the value estimates of the readings.

        Args:
            values: Analog values.
            dt: Sampling interval (unused).
            rng: Generator private to this stage.

        Returns:
            Quantized values, minus the dither for subtractive dither.

        References:
            [EQ-MEAS-NOISE-005].

        """
        positive_real(dt, "dt")
        return [r.estimate for r in self.readings(values, rng)]

    @_equation("EQ-MEAS-NOISE-006")
    def derivative(self, value: float) -> tuple[float, str | None]:
        """Return 0 with a warning: the code is a step function.

        Args:
            value: Stage input value.

        Returns:
            ``nan`` and a warning.

        References:
            [EQ-MEAS-NOISE-006]. No mathematical equation is evaluated.

        """
        del value
        return math.nan, "a quantizer is not differentiable"


# ----------------------------------------------------------------- chain


@dataclass(frozen=True)
class ChainResult:
    """Output of :meth:`MeasurementChain.simulate`.

    Attributes:
        stage_names: The declared order of the stages.
        latent: The noise-free prediction.
        analog: The values entering the quantizer (or the final values when
            the chain has none).
        readings: Raw readings with codes, status and dither; ``None``
            without a quantizer.
        output: The final values (estimates of the readings, or ``analog``).

    References:
        [EQ-MEAS-NOISE-006]. No mathematical equation is evaluated.

    """

    stage_names: tuple[str, ...]
    latent: tuple[float, ...]
    analog: tuple[float, ...]
    readings: tuple[DitheredReading, ...] | None
    output: tuple[float, ...]

    @property
    @_equation("EQ-MEAS-NOISE-006")
    def codes(self) -> tuple[int, ...]:
        """Return the raw integer codes.

        Returns:
            The codes of the readings.

        Raises:
            ValueError: If the chain has no quantizer.

        References:
            [EQ-MEAS-NOISE-006]. No mathematical equation is evaluated.

        """
        if self.readings is None:
            raise ValueError("the chain has no quantizer")
        return tuple(r.reading.code for r in self.readings)

    @property
    @_equation("EQ-MEAS-NOISE-006")
    def raw(self) -> tuple[QuantizedReading, ...]:
        """Return the quantized readings (code, value, status).

        Returns:
            The readings.

        Raises:
            ValueError: If the chain has no quantizer.

        References:
            [EQ-MEAS-NOISE-006]. No mathematical equation is evaluated.

        """
        if self.readings is None:
            raise ValueError("the chain has no quantizer")
        return tuple(r.reading for r in self.readings)


@dataclass(frozen=True)
class Linearization:
    """Diagonal Jacobian of the latent map with warnings.

    Attributes:
        derivative: ``d latent_k / d q_k`` per sample (the map acts
            sample by sample).
        warnings: Messages for extrapolation and non-differentiable points.

    References:
        [EQ-MEAS-NOISE-006]. No mathematical equation is evaluated.

    """

    derivative: tuple[float, ...]
    warnings: tuple[str, ...]


class MeasurementChain:
    """Ordered stages from the quantity to the recorded data.

    The stages are applied in the declared order. A quantizer, if present,
    must be last, and at most one is allowed. Every stage receives its own
    generator drawn in stage order from the caller's generator, so a run is
    reproducible from one seed and a stage keeps its draws when a
    deterministic stage is added elsewhere in the chain.

    The latent prediction applies every deterministic stage (response,
    drift, clipping) in order and leaves out the noise and the quantizer.

    References:
        [EQ-MEAS-NOISE-006].

    """

    @_equation("EQ-MEAS-NOISE-006")
    def __init__(
        self, stages: Sequence[ChainStage], spec: InstrumentSpec | None = None
    ) -> None:
        """Validate and store the stages.

        Args:
            stages: Stages in application order, at least one.
            spec: Optional instrument record the chain belongs to.

        Raises:
            ValueError: If there is no stage, or a quantizer is not the only
                one and the last.

        References:
            [EQ-MEAS-NOISE-006]. No mathematical equation is evaluated.

        """
        stage_list = tuple(stages)
        if not stage_list:
            raise ValueError("a chain needs at least one stage")
        quant = [i for i, s in enumerate(stage_list) if isinstance(s, QuantizeStage)]
        if quant and (len(quant) > 1 or quant[0] != len(stage_list) - 1):
            raise ValueError("a quantizer must be the single, last stage")
        self.stages = stage_list
        self.spec = spec

    @property
    @_equation("EQ-MEAS-NOISE-006")
    def stage_names(self) -> tuple[str, ...]:
        """Return the declared order of the stages.

        Returns:
            The stage names.

        References:
            [EQ-MEAS-NOISE-006]. No mathematical equation is evaluated.

        """
        return tuple(s.name for s in self.stages)

    @property
    @_equation("EQ-MEAS-NOISE-006")
    def quantize_stage(self) -> QuantizeStage | None:
        """Return the quantizer stage, if any.

        Returns:
            The last stage when it quantizes, else ``None``.

        References:
            [EQ-MEAS-NOISE-006]. No mathematical equation is evaluated.

        """
        last = self.stages[-1]
        return last if isinstance(last, QuantizeStage) else None

    @_equation("EQ-MEAS-NOISE-006")
    def _exact_noise_sd(self) -> float | None:
        """Return the white-noise sigma when the likelihood is exact.

        The conditions are: one noise stage holding :class:`WhiteNoise`,
        only deterministic stages before it, the quantizer directly after
        it, and no dither.

        Returns:
            The standard deviation, or ``None``.

        References:
            [EQ-MEAS-NOISE-006]. No mathematical equation is evaluated.

        """
        quant = self.quantize_stage
        if quant is None or quant.dither is not None or len(self.stages) < 2:
            return None
        noise = self.stages[-2]
        if not (isinstance(noise, NoiseStage) and isinstance(noise.model, WhiteNoise)):
            return None
        before = self.stages[:-2]
        if any(isinstance(s, NoiseStage) for s in before):
            return None
        return noise.model.sigma

    @property
    @_equation("EQ-MEAS-NOISE-006")
    def capabilities(self) -> dict[str, bool]:
        """Return what the chain supports.

        Returns:
            ``exact_likelihood`` (see the class conditions), ``invertible``
            (no noise, clipping or quantization: the latent map can be
            inverted stage by stage), ``differentiable`` (no quantizer and
            no clipping) and ``stochastic`` (any noise or dither).

        References:
            [EQ-MEAS-NOISE-006]. No mathematical equation is evaluated.

        """
        kinds = {type(s) for s in self.stages}
        quant = self.quantize_stage
        return {
            "exact_likelihood": self._exact_noise_sd() is not None,
            "invertible": not kinds & {NoiseStage, ClipStage, QuantizeStage},
            "differentiable": not kinds & {ClipStage, QuantizeStage},
            "stochastic": NoiseStage in kinds
            or (quant is not None and quant.dither is not None),
        }

    @_equation("EQ-MEAS-NOISE-006")
    def predict_latent(self, q: Sequence[float], dt: float = 1.0) -> tuple[float, ...]:
        """Return the noise-free prediction for the quantities ``q``.

        Args:
            q: Quantity values at ``t = 0, dt, 2 dt, ...``.
            dt: Sampling interval, positive.

        Returns:
            The deterministic stages applied in order; noise and the
            quantizer are omitted.

        References:
            [EQ-MEAS-NOISE-006].

        """
        if not dt > 0.0 or not math.isfinite(dt):
            raise ValueError("dt must be positive and finite")
        values = [require_finite_real(v, name="q") for v in q]
        for stage in self.stages:
            values = stage.apply_latent(values, dt)
        return tuple(values)

    @_equation("EQ-MEAS-NOISE-006")
    def simulate(
        self, q: Sequence[float], dt: float, rng: random.Random
    ) -> ChainResult:
        """Return a simulated record for the quantities ``q``.

        Args:
            q: Quantity values at ``t = 0, dt, 2 dt, ...``.
            dt: Sampling interval, positive.
            rng: Seeded generator; the caller owns the seed. Stateful noise
                starts at its stationary or zero state (a reset boundary at
                the first sample).

        Returns:
            The :class:`ChainResult` with the latent prediction, the analog
            values, and the raw readings if there is a quantizer.

        References:
            [EQ-MEAS-NOISE-006].

        """
        latent = self.predict_latent(q, dt)
        values = [float(v) for v in q]
        readings: tuple[DitheredReading, ...] | None = None
        analog = tuple(values)
        for stage in self.stages:
            child = random.Random(rng.getrandbits(64))
            if isinstance(stage, QuantizeStage):
                analog = tuple(values)
                readings = stage.readings(values, child)
                values = [r.estimate for r in readings]
            else:
                values = stage.apply(values, dt, child)
        if readings is None:
            analog = tuple(values)
        return ChainResult(self.stage_names, latent, analog, readings, tuple(values))

    @_equation("EQ-MEAS-INST-001")
    @_equation("EQ-MEAS-NOISE-006")
    def log_likelihood(
        self,
        codes: Sequence[int],
        q: Sequence[float],
        dt: float = 1.0,
        *,
        path_known: bool = False,
    ) -> float:
        """Return the exact log-likelihood of ``codes`` given the quantities ``q``.

        Args:
            codes: Observed raw codes, one per sample.
            q: Quantity values, same length.
            dt: Sampling interval, positive.
            path_known: The caller asserts that ``q`` is the actual input
                path. Required when a stage declares ``path_dependent``
                (a hysteresis), whose output depends on the whole path.

        Returns:
            ``sum_k log P(code_k | mu_k, sigma)`` with ``mu_k`` the latent
            analog mean and the bin probabilities of the quantizer.

        Raises:
            ValueError: If the lengths differ or the chain does not satisfy
                the conditions of an exact likelihood (see
                :attr:`capabilities`): coloured or random-walk noise,
                dither, or a stage between the noise and the quantizer
                would make a product of bin probabilities wrong; or a
                path-dependent stage is present and ``path_known`` is not set.

        References:
            [EQ-MEAS-NOISE-006], [EQ-MEAS-INST-001].

        """
        if not path_known and any(
            getattr(stage, "path_dependent", False) for stage in self.stages
        ):
            raise ValueError(
                "no exact likelihood: a path-dependent stage makes the "
                "likelihood conditional on the input path; pass "
                "path_known=True to state that q is the actual path"
            )
        sd = self._exact_noise_sd()
        quant = self.quantize_stage
        if sd is None or quant is None:
            raise ValueError(
                "no exact likelihood: needs deterministic stages, one white "
                "Gaussian noise stage and a quantizer directly after it"
            )
        if len(codes) != len(q):
            raise ValueError("codes and q must have the same length")
        mu = self.predict_latent(q, dt)
        return math.fsum(
            quant.quantizer.log_likelihood([c], m, sd)
            for c, m in zip(codes, mu, strict=True)
        )

    @_equation("EQ-MEAS-NOISE-006")
    def linearize(self, q: Sequence[float], dt: float = 1.0) -> Linearization:
        """Return the diagonal derivative of the latent map at ``q``.

        Args:
            q: Quantity values.
            dt: Sampling interval, positive.

        Returns:
            ``d latent_k / d q_k`` by the chain rule over the deterministic
            stages, with a warning for each extrapolated response and each
            clip bound; the result is ``nan`` where the derivative does not
            exist. Noise stages do not enter; a quantizer is not part of
            the latent map.

        References:
            [EQ-MEAS-NOISE-006].

        """
        if not dt > 0.0 or not math.isfinite(dt):
            raise ValueError("dt must be positive and finite")
        values = [require_finite_real(v, name="q") for v in q]
        slopes = [1.0] * len(values)
        notes: list[str] = []
        for stage in self.stages:
            if isinstance(stage, (NoiseStage, QuantizeStage)):
                continue
            for k, v in enumerate(values):
                d, warn = stage.derivative(v)
                slopes[k] *= d
                if warn is not None:
                    notes.append(f"sample {k}, {stage.name}: {warn}")
            values = stage.apply_latent(values, dt)
        return Linearization(tuple(slopes), tuple(notes))
