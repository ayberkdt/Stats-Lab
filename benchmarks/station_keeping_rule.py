r"""The station-keeping rule of this study as two small functions.

``burn`` turns the burn that a targeter asks for into the burn to make, and
``yearly_fuel`` gives the mean fuel. Inputs are the growth of a deviation from one
burn chance to the next, the forecast error ``sigma`` of the asked burn (one standard
deviation, after the last fix, with all disturbances still to come), and if needed the
smallest burn and the price of the dear side. Without a covariance ``sigma`` follows
from the changes of the asked burn, ``observed_sigma``.

The numbers come from ``station_keeping_one_line``, ``station_keeping_smallest_burn``
and ``station_keeping_dear_side``; ranges and limits are in
``docs/research/price-of-uncertainty/README.md``.
"""

from __future__ import annotations

import numpy as np

# Price of the dear side: shift of the aim in sigma, fuel against equal prices.
PRICES = (1.0, 1.2, 1.5, 2.0, 3.0, 4.0, 6.0, 10.0)
SHIFTS = (0.0, 0.119, 0.263, 0.443, 0.681, 0.835, 1.030, 1.239)
FUELS = (1.0, 1.092, 1.207, 1.356, 1.563, 1.704, 1.891, 2.107)


def observed_sigma(asked: np.ndarray, made: np.ndarray, growth: float) -> float:
    """Return the forecast error from the asked and the made burns of past chances.

    Signs are along the burn direction; ``made`` is positive if it lowers a positive
    asked burn. The last made burn is not used. ``growth`` has its sign here: it is
    negative on orbits where a deviation changes sides every turn.
    """
    asked, made = np.asarray(asked, float), np.asarray(made, float)
    change = asked[1:] - growth * (asked[:-1] - made[:-1])
    return float(np.sqrt(np.mean(change**2) / (growth**2 - 1)))


def burn(
    asked: np.ndarray | float,
    sigma: float,
    growth: float,
    smallest: float = 0.0,
    dear: float = 1.0,
) -> np.ndarray:
    """Return the burn to make, with the sign of the asked burn.

    A positive burn is one to the cheap side; one to the other side costs ``dear``
    times its size. ``growth`` is the size of the multiplier.
    """
    if not 1 < growth <= 8:
        raise ValueError("growth must lie above 1 and not above 8")
    if not 1 <= dear <= PRICES[-1]:
        raise ValueError("dear must lie between 1 and 10")
    left = np.asarray(asked, float) - np.interp(dear, PRICES, SHIFTS) * sigma
    cut = 1.134 * growth**-0.935 * sigma
    size = np.maximum(np.abs(left) - cut, smallest)
    return np.where(np.abs(left) > cut + 0.6 * smallest, np.sign(left) * size, 0.0)


def yearly_fuel(
    sigma: float, growth: float, chances: float, dear: float = 1.0
) -> float:
    """Return the mean fuel of all chances of a year without a smallest burn."""
    x = np.log(growth)
    one = 1.3069 * x * np.exp(0.2586 * x + 0.0673 * x * x)
    return float(one * np.interp(dear, PRICES, FUELS) * sigma * chances)
