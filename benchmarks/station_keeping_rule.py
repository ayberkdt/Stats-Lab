r"""The station-keeping rule of this study as small functions, without fitted places.

A targeter asks for the burn ``M``; ``sigma`` is its forecast error (one standard
deviation, after the last fix, with all disturbances still to come) and ``growth`` the
growth of a deviation from one chance to the next. Burns to the dear side cost ``r``
times their size. Then burn down to

* ``R - d`` on the cheap side and ``R / r - d`` on the dear side, in units of ``sigma``,
* ``d = -zeta(1/2) / sqrt(pi) * sqrt(ln growth) = 0.824 sqrt(ln growth)``.

``R`` belongs to many chances: with ``g(y) = exp(y^2) / y - sqrt(pi) erfi(y)`` it solves
``g(R / sqrt(2)) + g(R / (r sqrt(2))) = 0``; for ``r = 1`` it is 1.3069. ``d`` is the
mean overshoot of a random walk with normal steps, since between two chances the ship
passes the place without a burn. Both are derived for a growth near one; how good they
are for large growths is tested in ``station_keeping_dear_side``.

The fuel is ``R sigma ln(growth)`` times a factor that is ``1 + ln(growth) / 4`` for a
growth near one; ``yearly_fuel`` has a fit of it for growths up to 8. Ranges, the rule
for a smallest burn and limits are in ``docs/research/price-of-uncertainty/README.md``.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.optimize import brentq
from scipy.special import erfi

OVERSHOOT = 1.4603545088095868 / np.pi**0.5  # -zeta(1/2) / sqrt(pi)


@lru_cache(maxsize=64)
def reach(dear: float = 1.0) -> float:
    """Return ``R``, the place of the cheap burns and the least fuel per e-fold."""

    def g(y: float) -> float:
        return float(np.exp(y * y) / y - np.pi**0.5 * erfi(y))

    # g falls; the root lies between that of r = 1 and that of one very dear side.
    return 2**0.5 * brentq(lambda y: g(y) + g(y / dear), 0.9, 4.0, xtol=1e-14)


def places(growth: float, dear: float = 1.0) -> tuple[float, float]:
    """Return in ``sigma`` how far from the target burns to either side stop.

    The first is for the cheap side, the second for the dear one. A negative second
    place means that burns to the dear side go beyond the target. ``growth`` is that
    up to the next chance: before a planned gap of ``k`` chances take
    ``growth ** (k + 1)``. If that is above 8 and both sides cost the same, burn all.
    """
    if not 1 < growth <= 8:
        raise ValueError("growth must lie above 1 and not above 8")
    if not 1 <= dear <= 10:
        raise ValueError("dear must lie between 1 and 10")
    d = OVERSHOOT * np.log(growth) ** 0.5
    return float(reach(dear) - d), float(reach(dear) / dear - d)


def burn(
    asked: np.ndarray | float,
    sigma: float,
    growth: float,
    smallest: float = 0.0,
    dear: float = 1.0,
) -> np.ndarray:
    """Return the burn to make, with the sign of the asked burn.

    A positive burn is one to the cheap side; one to the other side costs ``dear``
    times its size. ``growth`` is the size of the multiplier. If it is negative, use
    ``dear = 1`` or, for a dear side, ``station_keeping_wait_a_turn``.
    """
    asked = np.asarray(asked, float)
    cheap, other = places(growth, dear)
    down, up = asked - cheap * sigma, -asked - other * sigma
    # Large growths and equal prices bring the places close; only one side can burn.
    return np.where(
        down > 0.6 * smallest,
        np.maximum(down, smallest),
        np.where(up > 0.6 * smallest, -np.maximum(up, smallest), 0.0),
    )


def yearly_fuel(
    sigma: float, growth: float, chances: float, dear: float = 1.0
) -> float:
    """Return the mean fuel of all chances of a year without a smallest burn."""
    x = np.log(growth)
    factor = np.exp(0.2586 * x + 0.0673 * x * x)
    return float(reach(dear) * x * factor * sigma * chances)


def observed_sigma(asked: np.ndarray, made: np.ndarray, growth: float) -> float:
    """Return the forecast error from the asked and the made burns of past chances.

    Signs are along the burn direction; ``made`` is positive if it lowers a positive
    asked burn. The last made burn is not used. ``growth`` has its sign here: it is
    negative on orbits where a deviation changes sides every turn.
    """
    asked, made = np.asarray(asked, float), np.asarray(made, float)
    change = asked[1:] - growth * (asked[:-1] - made[:-1])
    return float(np.sqrt(np.mean(change**2) / (growth**2 - 1)))


def setting(allowed: float, sigma_p: float, burning: float = 1.0) -> float:
    """Return the number of turns ``N`` for an allowed phase error (rms, same unit).

    ``sigma_p`` is the unforeseen change of the period in a turn (rms), ``burning`` the
    share of the turns that have a burn. Ask each turn for the change of the period
    ``-(sqrt(2) / N) p - phi / N^2``; see ``station_keeping_phase_setting``.
    """
    return float((8**0.25 * burning * allowed / sigma_p) ** (2 / 3))
