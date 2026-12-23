"""Call one function of every domain of an installed ``uncertis`` distribution.

``tools/smoke_test_wheel.py`` checks where the package comes from, imports
every module and runs one analysis in two domains. This script adds one call
in each of the other domains, so that a wheel that imports but lacks a
working part of a domain is seen. Run it with the interpreter of an
environment into which the wheel was installed, in isolated mode::

    python -I tools/smoke_test_domains.py

Each call has a result that follows from a short derivation, written next to
the call; a tolerance covers rounding only. The exit status is non-zero when
any call fails. The visualization domain computes a contrast ratio without
Matplotlib; when Matplotlib is installed it also draws a density with the
``Agg`` backend (no window) and checks the plotted values.

References:
    The equations and sources named at each call.

"""

from __future__ import annotations

import math
import sys
from collections.abc import Callable


def close(value: float, expected: float, tol: float = 1e-9) -> bool:
    """Return whether ``value`` equals ``expected`` within ``tol`` (relative).

    Args:
        value: Computed value.
        expected: Value derived by hand.
        tol: Relative tolerance; absolute near zero.

    Returns:
        ``True`` when they agree.

    References:
        No mathematical equation is evaluated.

    """
    return abs(value - expected) <= tol * max(1.0, abs(expected))


def core() -> str:
    """Convert values between units through ``core``.

    Returns:
        Failure text, empty when the call passes.

    References:
        ``1 km = 1000 m``, so 2.5 km is 2500 m; ``T/K = T/degC + 273.15``,
        so 25 degC is 298.15 K [EQ-MEAS-UNIT-001], [REF-BIPM-SI-2019].

    """
    from uncertis.core.units import convert_value

    metres = convert_value(2.5, "km", "m")
    kelvin = convert_value(25.0, "degC", "K")
    if not close(metres, 2500.0):
        return f"convert_value(2.5, 'km', 'm') gave {metres}"
    if not close(kelvin, 298.15):
        return f"convert_value(25, 'degC', 'K') gave {kelvin}"
    return ""


def numerics() -> str:
    """Integrate ``x^2`` on [0, 1] and apply a dense operator.

    Returns:
        Failure text, empty when the call passes.

    References:
        ``integral_0^1 x^2 dx = 1/3`` (calculus); the product of
        ``[[1, 2], [3, 4]]`` with ``(1, 1)`` is ``(3, 7)``.

    """
    from uncertis.numerics import integrate
    from uncertis.numerics.linalg import DenseOperator

    result = integrate(lambda x: x * x, 0.0, 1.0)
    if not (result.converged and close(result.value, 1.0 / 3.0, 1e-8)):
        return f"integrate gave {result.value}"
    product = DenseOperator([[1.0, 2.0], [3.0, 4.0]]).matvec([1.0, 1.0])
    if [float(x) for x in product] != [3.0, 7.0]:
        return f"DenseOperator.matvec gave {list(product)}"
    return ""


def optimize() -> str:
    """Project ``(2, -3)`` onto the box [0, 1]^2.

    Returns:
        Failure text, empty when the call passes.

    References:
        The projection onto a box clips each coordinate: ``(1, 0)``.

    """
    from uncertis.numerics.optimize import project_box

    point = [float(x) for x in project_box([2.0, -3.0], 0.0, 1.0)]
    return "" if point == [1.0, 0.0] else f"project_box gave {point}"


def stats() -> str:
    """Evaluate the standard normal distribution function at zero and a mean.

    Returns:
        Failure text, empty when the call passes.

    References:
        ``Phi(0) = 1/2`` by symmetry; ``mean(1, 2, 6) = 3``.

    """
    from uncertis.stats.descriptive import mean
    from uncertis.stats.distributions import Normal

    if not close(Normal(0.0, 1.0).cdf(0.0), 0.5):
        return "Normal(0, 1).cdf(0) is not 1/2"
    average = mean([1.0, 2.0, 6.0])
    return "" if close(average, 3.0) else f"mean gave {average}"


def uq() -> str:
    """Propagate a normal input through the identity and check the mean.

    Returns:
        Failure text, empty when the call passes.

    References:
        The sample mean of ``size`` draws of ``N(5, 0.5)`` is within four
        standard errors of 5 with probability above 0.9999.

    """
    from uncertis.stats.distributions import Normal
    from uncertis.uq import QuantityOfInterest
    from uncertis.uq.modeling import JointInput, ProbabilisticModel, RandomInput
    from uncertis.uq.propagation import propagate

    model = ProbabilisticModel(
        JointInput.independent(RandomInput("x", Normal(5.0, 0.5))),
        lambda p: {"y": p["x"]},
        (QuantityOfInterest("y", "identity", "1"),),
    )
    size = 2000
    mean = propagate(model, size, seed=7)["y"].mean
    if abs(mean - 5.0) > 4.0 * 0.5 / math.sqrt(size):
        return f"propagated mean {mean} is not within 4 s.e. of 5"
    return ""


def inverse() -> str:
    """Solve a Tikhonov problem with the identity as the forward operator.

    Returns:
        Failure text, empty when the call passes.

    References:
        For ``A = I`` and penalty ``I`` the minimizer of
        ``|x - b|^2 + lambda^2 |x|^2`` is ``b / (1 + lambda^2)``: with
        ``b = (2, 4)`` and ``lambda = 1`` it is ``(1, 2)``.

    """
    from uncertis.inverse import tikhonov

    solution = tikhonov([[1.0, 0.0], [0.0, 1.0]], [2.0, 4.0], 1.0).solution
    if close(solution[0], 1.0, 1e-9) and close(solution[1], 2.0, 1e-9):
        return ""
    return f"tikhonov gave {solution}"


def measurement() -> str:
    """Count the days of leap and century years.

    Returns:
        Failure text, empty when the call passes.

    References:
        Gregorian rule: 2024 is a leap year, 1900 is not.

    """
    from uncertis.measurement import days_in_year

    days = (days_in_year(2024), days_in_year(1900))
    return "" if days == (366, 365) else f"days_in_year gave {days}"


def engineering() -> str:
    """Evaluate the annuity factor of the cost area.

    Returns:
        Failure text, empty when the call passes.

    References:
        ``(1 - (1 + r)^-n) / r`` with ``r = 0.05`` and ``n = 10``.

    """
    from uncertis.engineering.cost import annuity_factor

    expected = (1.0 - 1.05**-10) / 0.05
    value = annuity_factor(0.05, 10)
    return "" if close(value, expected, 1e-12) else f"annuity_factor gave {value}"


def dynamics() -> str:
    """Find an equilibrium and the best feedback for an integrator.

    Returns:
        Failure text, empty when the call passes.

    References:
        ``2 x - x^3`` is zero at ``sqrt(2)`` with the slope ``2 - 3 x^2 = -4``
        [EQ-DYN-EQ-001]. For ``x' = u`` with the cost ``x^2 + u^2`` the equation
        ``1 - p^2 = 0`` has the solution ``p = 1`` [EQ-CTL-LQR-002].

    """
    from uncertis.dynamics import find_equilibrium
    from uncertis.dynamics.control import solve_continuous_riccati

    point = find_equilibrium(lambda x, p: [p * x[0] - x[0] ** 3], [1.0], 2.0)
    slope = point.eigenvalues[0]
    if not (close(point.state[0], math.sqrt(2.0)) and close(slope.real, -4.0)):
        return f"find_equilibrium gave {point.state} with the slope {slope}"
    cost = solve_continuous_riccati([[0.0]], [[1.0]], [[1.0]], [[1.0]]).cost[0][0]
    return "" if close(cost, 1.0) else f"solve_continuous_riccati gave {cost}"


def workflow() -> str:
    """Round a value and its uncertainty together.

    Returns:
        Failure text, empty when the call passes.

    References:
        ``1.23456 +- 0.0123`` keeps the uncertainty to two significant
        digits: ``('1.235', '0.012')``.

    """
    from uncertis.workflow import round_to_uncertainty

    text = round_to_uncertainty(1.23456, 0.0123)
    return "" if text == ("1.235", "0.012") else f"round_to_uncertainty gave {text}"


def methodlab() -> str:
    """Combine two unbiased estimators with the minimum-variance weights.

    Returns:
        Failure text, empty when the call passes.

    References:
        For ``Sigma = diag(1, 3)`` the weights are ``Sigma^-1 1 / (1' Sigma^-1
        1) = (3/4, 1/4)`` and the variance is ``3/4``.

    """
    from uncertis.methodlab import best_linear_unbiased_weights

    combination = best_linear_unbiased_weights([[1.0, 0.0], [0.0, 3.0]])
    weights = combination.weights
    ok = (
        close(weights[0], 0.75)
        and close(weights[1], 0.25)
        and close(combination.variance, 0.75)
    )
    return "" if ok else f"best_linear_unbiased_weights gave {combination}"


def visualization() -> str:
    """Compute a contrast ratio and, with Matplotlib, draw a normal density.

    Returns:
        Failure text, empty when the call passes.

    References:
        Contrast ratio ``(L1 + 0.05) / (L2 + 0.05)``: black on white is 21
        and a colour on itself is 1 [EQ-VIZ-WCAG-002]. The standard normal
        density at zero is ``1 / sqrt(2 pi)``, a grid point of the plot.

    """
    from uncertis.visualization.accessibility import contrast_ratio

    best = contrast_ratio("#000000", "#FFFFFF")
    same = contrast_ratio("#FFFFFF", "#FFFFFF")
    if not (close(best, 21.0) and close(same, 1.0)):
        return f"contrast_ratio gave {best} and {same}"
    try:
        import matplotlib
    except ImportError:
        return ""  # the optional extra is not installed: no figure is drawn
    matplotlib.use("Agg")
    from uncertis.stats.distributions import Normal
    from uncertis.visualization import plot_normal_pdf

    axes = plot_normal_pdf(Normal(0.0, 1.0))
    try:
        peak = max(float(y) for y in axes.lines[0].get_ydata())
    finally:
        matplotlib.pyplot.close(axes.figure)
    expected = 1.0 / math.sqrt(2.0 * math.pi)
    return "" if close(peak, expected, 1e-9) else f"density peak {peak} is wrong"


CHECKS: tuple[Callable[[], str], ...] = (
    core,
    numerics,
    optimize,
    stats,
    uq,
    inverse,
    measurement,
    engineering,
    dynamics,
    workflow,
    methodlab,
    visualization,
)


def main() -> int:
    """Run every call and print one line per domain.

    Returns:
        Process exit status: 0 when every call passes, 1 otherwise.

    References:
        No mathematical equation is evaluated.

    """
    failures = 0
    for check in CHECKS:
        try:
            problem = check()
        except Exception as error:  # noqa: BLE001 - report every failure
            problem = f"raised {error!r}"
        print(f"{check.__name__}: {'ok' if not problem else 'FAIL ' + problem}")
        failures += bool(problem)
    print("domain smoke test passed" if not failures else f"{failures} failures")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
