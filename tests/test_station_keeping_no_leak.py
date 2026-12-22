"""The burns of the radio flight depend on the data alone, not on the true state.

In the job used here the last pass ends 24 hours before the burn. If the true ships are
moved in between, no measurement can tell, so the asked burn must stay the same to the
last bit. As a control the same move of the estimate must change it.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import ModuleType

import pytest

# CI collects with unittest, which reports the skip of pytest.importorskip as an error.
try:
    import numpy as np
    import scipy  # noqa: F401
except ImportError as error:
    raise unittest.SkipTest(f"needs NumPy and SciPy: {error}") from error

BENCHMARKS = Path(__file__).resolve().parents[1] / "benchmarks"
JOB = ("cov", 104, 72, 1, 0, 3, 1)  # burn at step 104, pass from 72 to 79
QUIET = 90  # a step without data


@pytest.fixture
def flight(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """Return the module of the flight."""
    monkeypatch.setattr(sys, "path", [str(BENCHMARKS), *sys.path])
    import station_keeping_true_filter

    return station_keeping_true_filter


def asked_states(
    monkeypatch: pytest.MonkeyPatch, flight: ModuleType, moved: int | None
) -> tuple:
    """Fly one turn, move truth (0) or estimate (1), return states and result."""
    seen: list[np.ndarray] = []
    calls = [0]
    carry, target = flight.carry, flight.target

    def moving(*args: object) -> tuple:
        out = list(carry(*args))
        if calls[0] == QUIET and moved is not None:
            out[moved] = out[moved] + 1e-6
        calls[0] += 1
        return tuple(out)

    def watched(state: np.ndarray, *args: object) -> tuple:
        seen.append(state.copy())
        return target(state, *args)

    with monkeypatch.context() as patch:
        patch.setattr(flight, "carry", moving)
        patch.setattr(flight, "target", watched)
        result = flight.fly(JOB)
    return seen, result


def test_the_burn_cannot_see_the_true_state(
    monkeypatch: pytest.MonkeyPatch, flight: ModuleType
) -> None:
    """Moving the truth after the last data leaves state and burn unchanged."""
    plain, first = asked_states(monkeypatch, flight, None)
    truth, second = asked_states(monkeypatch, flight, 0)
    estimate, _ = asked_states(monkeypatch, flight, 1)
    assert len(plain) == 1
    np.testing.assert_array_equal(plain[0], truth[0])
    assert first["fuel_m_s_year"] == second["fuel_m_s_year"]
    # The move is real: it shows in the error of the estimate at the burn.
    assert np.abs(estimate[0] - plain[0]).max() > 1e-7


def test_the_forecast_error_has_the_disturbances_to_come(flight: ModuleType) -> None:
    """The forecast error is larger than the error of the estimate at the burn."""
    when = tuple(flight.orbit()["perilune"] + h for h in (-3, 0, 3)) + (148,)
    sigma, _ = flight.forecast(0, 149, when)
    quiet, _ = flight.forecast(0, 149, ())
    assert sigma.min() > 1.5 * quiet.max()
