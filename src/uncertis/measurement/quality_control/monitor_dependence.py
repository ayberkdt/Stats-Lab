"""False-alarm rate of CUSUM and EWMA monitors under AR(1) in-control data.

The Brook-Evans average run length of
:mod:`uncertis.measurement.quality_control.monitors` assumes independent standardized
observations [EQ-MEAS-QC-012]. Telemetry is usually autocorrelated, and positive
autocorrelation makes the monitors signal sooner than the independent theory says.
:func:`false_alarm_study` simulates in-control observations from a stationary Gaussian
AR(1) process with unit marginal variance, ``z_t = phi z_{t-1} + sqrt(1 - phi^2) e_t``,
runs a monitor over each replication for a fixed horizon, and reports the probability of
a signal within the horizon and the restricted mean run length, each with its Monte
Carlo standard error [EQ-MEAS-QC-018]. With ``phi = 0`` the study checks the simulator
against the independent theory; a comparison with the Brook-Evans value is only
meaningful when few runs are censored at the horizon, which the study reports.

Experimental (unreleased; ADR-0170).

References:
    [REF-BROOK-EVANS-1972], [REF-STEELE-LEA-FLOOD-2014]. Equation
    [EQ-MEAS-QC-018].

"""

from __future__ import annotations

import math
import random
from collections.abc import Callable
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.core import require_finite_real
from uncertis.core.random_streams import derive_seed
from uncertis.measurement.quality_control.monitors import CusumMonitor, EwmaMonitor

__all__ = ["FalseAlarmStudy", "false_alarm_study"]


@dataclass(frozen=True)
class FalseAlarmStudy:
    """Simulated false-alarm behaviour of one monitor under AR(1) data.

    Attributes:
        phi: Lag-one autocorrelation of the in-control data.
        replications: Number of simulated in-control streams.
        horizon: Observations per stream.
        signals: Streams that signalled within the horizon.
        signal_probability: ``signals / replications``.
        signal_probability_mcse: ``sqrt(p (1 - p) / R)``.
        restricted_mean_run_length: Mean of ``min(run length, horizon)``,
            which equals the average run length up to the part beyond the
            horizon.
        restricted_mean_mcse: Standard error of that mean.
        censored_fraction: Fraction of streams without a signal.
        independent_arl: Reference average run length for independent data
            (for example from ``cusum_arl``), or ``None``.

    References:
        [EQ-MEAS-QC-018]. No mathematical equation is evaluated.

    """

    phi: float
    replications: int
    horizon: int
    signals: int
    signal_probability: float
    signal_probability_mcse: float
    restricted_mean_run_length: float
    restricted_mean_mcse: float
    censored_fraction: float
    independent_arl: float | None = None

    @property
    @_equation("EQ-MEAS-QC-018")
    def arl_ratio(self) -> float | None:
        """Return restricted mean run length over the independent ARL.

        A value below one means more false alarms than the independent
        theory predicts. ``None`` if no independent ARL was given.

        References:
            [EQ-MEAS-QC-018]. Evaluates the ratio of the two run lengths.

        """
        if self.independent_arl is None:
            return None
        return self.restricted_mean_run_length / self.independent_arl


@_equation("EQ-MEAS-QC-018")
@_scientific_method(
    "uncertis.false_alarm_study", operation="measurement.monitoring.false_alarm_rate"
)
def false_alarm_study(
    monitor_factory: Callable[[], CusumMonitor | EwmaMonitor],
    *,
    phi: float,
    horizon: int,
    replications: int,
    seed: int,
    independent_arl: float | None = None,
) -> FalseAlarmStudy:
    """Simulate in-control AR(1) streams through a monitor.

    Args:
        monitor_factory: Function returning a fresh monitor; its ``target``
            and ``scale`` define the in-control mean and standard deviation.
        phi: AR(1) coefficient in ``(-1, 1)``; zero gives independent data.
        horizon: Observations per stream.
        replications: Number of streams, at least 2.
        seed: Non-negative root seed; replication ``i`` uses
            ``derive_seed(seed, "false-alarm", i)``.
        independent_arl: Optional Brook-Evans reference value.

    Returns:
        The study, with the Monte Carlo standard errors.

    Raises:
        ValueError: If ``phi`` is outside ``(-1, 1)``, the horizon or the
            replication count is too small, or ``independent_arl`` is not
            positive.

    References:
        [EQ-MEAS-QC-018].

    """
    phi = require_finite_real(phi, name="phi")
    if not -1.0 < phi < 1.0:
        raise ValueError("phi must lie strictly between -1 and 1")
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
        raise ValueError("horizon must be a positive integer")
    if (
        isinstance(replications, bool)
        or not isinstance(replications, int)
        or replications < 2
    ):
        raise ValueError("replications must be an integer of at least 2")
    if independent_arl is not None and independent_arl <= 0.0:
        raise ValueError("independent_arl must be positive")
    innovation = math.sqrt(1.0 - phi * phi)
    lengths: list[int] = []
    signals = 0
    for i in range(replications):
        rng = random.Random(derive_seed(seed, "false-alarm", i))
        monitor = monitor_factory()
        z = rng.gauss(0.0, 1.0)
        run: int | None = None
        for t in range(1, horizon + 1):
            if t > 1:
                z = phi * z + innovation * rng.gauss(0.0, 1.0)
            if monitor.update(monitor.target + monitor.scale * z):
                run = t
                break
        if run is None:
            lengths.append(horizon)
        else:
            lengths.append(run)
            signals += 1
    p_hat = signals / replications
    mean = math.fsum(lengths) / replications
    var = math.fsum((x - mean) ** 2 for x in lengths) / (replications - 1)
    return FalseAlarmStudy(
        phi,
        replications,
        horizon,
        signals,
        p_hat,
        math.sqrt(p_hat * (1.0 - p_hat) / replications),
        mean,
        math.sqrt(var / replications),
        1.0 - p_hat,
        independent_arl,
    )
