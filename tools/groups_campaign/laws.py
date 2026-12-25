"""Laws of directions and rotations, products of uncertain rotations, and filters.

References:
    [EQ-DIR-VMF-001], [EQ-DIR-BINGHAM-001], [EQ-DIR-NORMAL-002], [EQ-FILT-GROUP-001].

"""

from __future__ import annotations

import math
import random
from typing import Any

import mpmath
import numpy as np
import scipy.stats

from tests.test_pose_graphs import (
    attitude,
    chordal_cost,
    one_node_at_a_time,
    random_network,
)
from tools.groups_campaign._tally import Tally
from uncertis.inverse.filtering import (
    GroupModel,
    GroupSensor,
    group_kalman_filter,
    inertial_step,
)
from uncertis.inverse.pose_graphs import synchronize
from uncertis.numerics.lie import SE3, SE23, SO3, GroupElement, RotationFunction
from uncertis.numerics.linalg import inverse_spd, quadratic_form
from uncertis.stats.directional import (
    Bingham,
    GroupNormal,
    MatrixFisher,
    VonMisesFisher,
)

Array = Any
HAAR = 8.0 * math.pi**2
POINTS = ((1.0, 0.0, 0.0), (0.0, 0.6, 0.8), (0.0, 1.0, -0.5))


def _pieces(size: float) -> list[Any]:
    """Return points that divide the interval from zero to one towards both ends.

    References:
        [REF-UNCERTIS-REPORTING].

    """
    steps = [mpmath.mpf(10) ** -k for k in range(1, 3 + int(math.log10(1.0 + size)))]
    middle = mpmath.mpf(1) / 2
    return [0, *reversed(steps), middle, *(1 - v for v in steps), 1]


def _bingham(values: list[Any]) -> tuple[Any, list[Any]]:
    """Return a normalizing constant and the mean squares, with 30 digits.

    For two or three dimensions one coordinate, and for four dimensions the length of
    two coordinates, is left as the variable of an integral; the rest is a Bessel
    function.

    References:
        [EQ-DIR-BINGHAM-001].

    """
    top = max(values)
    a = [mpmath.mpf(v) - top for v in values]
    bessel = mpmath.besseli
    size = float(-min(a))
    grid = _pieces(size)

    def circle(p: Any, q: Any, r: Any) -> tuple[Any, Any, Any]:
        """Return the integral over a circle of the radius ``r^(1/2)``, and moments.

        References:
            [EQ-DIR-BINGHAM-001].

        """
        half, middle = (p - q) / 2 * r, (p + q) / 2 * r
        # ``exp(|x|)`` is taken out of both functions.
        scale = mpmath.exp(middle + abs(half))
        zero = bessel(0, abs(half)) * mpmath.exp(-abs(half))
        one = bessel(1, abs(half)) * mpmath.exp(-abs(half)) * mpmath.sign(half)
        return scale * zero, scale * r * (zero + one) / 2, scale * r * (zero - one) / 2

    if len(a) == 2:
        whole, first, second = circle(*a, mpmath.mpf(1))
        return top + mpmath.log(whole), [first / whole, second / whole]
    if len(a) == 3:

        def parts(u: Any) -> list[Any]:
            """Return the integrand and the squares for a third coordinate.

            References:
                [EQ-DIR-BINGHAM-001].

            """
            whole, first, second = circle(a[0], a[1], 1 - u * u)
            scale = mpmath.exp(a[2] * u * u)
            return [scale * whole, scale * first, scale * second, scale * whole * u * u]

    else:

        def parts(u: Any) -> list[Any]:
            """Return the integrand and the squares for the size of two coordinates.

            References:
                [EQ-DIR-BINGHAM-001].

            """
            p, q = circle(a[0], a[1], u), circle(a[2], a[3], 1 - u)
            return [p[0] * q[0], p[1] * q[0], p[2] * q[0], p[0] * q[1], p[0] * q[2]]

    count = len(a) + 1
    sums = [mpmath.quad(lambda u, k=k: parts(u)[k], grid) for k in range(count)]
    return top + mpmath.log(sums[0]), [v / sums[0] for v in sums[1:]]


def directions(rng: random.Random, count: int) -> Tally:
    """Compare constants and moments of laws of directions with 30 digits.

    References:
        [EQ-DIR-VMF-001], [EQ-DIR-BINGHAM-001], [EQ-DIR-FISHER-001].

    """
    tally = Tally()
    mpmath.mp.dps = 30
    sizes = [0.0, 1e-8, 1e6, *(10.0 ** rng.uniform(-4.0, 6.0) for _ in range(count))]
    for trial, size in enumerate(sizes):
        n = 2 + trial % 5
        axis = [rng.gauss(0.0, 1.0) for _ in range(n)]
        axis = [v / math.hypot(*axis) for v in axis]
        law = VonMisesFisher(tuple(axis), size)
        order, k = mpmath.mpf(n) / 2 - 1, mpmath.mpf(size)
        if size:
            low, high = (mpmath.besseli(order + j, k, maxterms=10**7) for j in (0, 1))
            exact = mpmath.log(mpmath.gamma(order + 1) * (2 / k) ** order * low)
            length = high / low
        else:
            exact, length = mpmath.mpf(0), mpmath.mpf(0)
        where = f"direction {trial} n={n} k={size:.3g}"
        error = abs(float(law.log_constant - exact)) / max(1.0, abs(float(exact)))
        tally.expect(error <= 1e-11, f"{where} constant {error:.1e}")
        tally.note("constant of von Mises and Fisher", max(error, 1e-18))
        error = abs(float(law.mean_length - length))
        tally.expect(error <= 1e-9, f"{where} length {error:.1e}")
    for trial, size in enumerate(sizes):
        n = 2 + trial % 3
        values = [size * rng.uniform(-1.0, 1.0) for _ in range(n)]
        raw = np.array([[rng.gauss(0.0, 1.0) for _ in range(n)] for _ in range(n)])
        q, _ = np.linalg.qr(raw)
        matrix = (q * np.array(values)) @ q.T
        matrix = 0.5 * (matrix + matrix.T)
        law = Bingham(tuple(map(tuple, matrix.tolist())))
        values = [mpmath.mpf(float(v)) for v in np.linalg.eigvalsh(matrix)]
        exact, squares = _bingham(values)
        where = f"axis {trial} n={n} size={size:.3g}"
        error = abs(float(law.log_constant - exact)) / max(1.0, size)
        tally.expect(error <= 1e-11, f"{where} constant {error:.1e}")
        tally.note("constant of Bingham", max(error, 1e-18))
        found = np.sort(np.linalg.eigvalsh(np.array(law.second_moment())))
        error = float(np.abs(found - np.sort([float(v) for v in squares])).max())
        tally.expect(error <= 1e-9, f"{where} moments {error:.1e}")
        tally.note("second moment of Bingham", max(error, 1e-18))
    for trial, size in enumerate(sizes):
        raw = np.array([[rng.gauss(0.0, 1.0) for _ in range(3)] for _ in range(3)])
        raw *= size / np.linalg.norm(raw)
        law = MatrixFisher(tuple(map(tuple, raw.tolist())))
        u, s, v = np.linalg.svd(raw)
        s[2] *= np.sign(np.linalg.det(u) * np.linalg.det(v))
        one, two, three = (mpmath.mpf(float(x)) for x in s)
        exact, _ = _bingham(
            [one + two + three, one - two - three, two - one - three, three - one - two]
        )
        error = abs(float(law.log_constant - exact)) / max(1.0, size)
        tally.expect(error <= 1e-11, f"rotation {trial} constant {error:.1e}")
        tally.note("constant of the law of rotations", max(error, 1e-18))
    return tally


def _covariance(rng: random.Random, n: int, scale: float) -> Any:
    """Return a covariance matrix with entries of the size of a squared scale.

    References:
        [REF-UNCERTIS-REPORTING].

    """
    a = np.array([[rng.gauss(0.0, 1.0) for _ in range(n)] for _ in range(n)])
    whole = scale**2 * (a @ a.T / n + 0.3 * np.eye(n))
    return tuple(map(tuple, whole.tolist()))


def products(rng: random.Random, count: int) -> Tally:
    """Measure how the error of a product of uncertain rotations falls with the angle.

    The exact law is the product of two Fourier series.

    References:
        [EQ-DIR-NORMAL-002], [EQ-LIE-HARM-002].

    """
    tally = Tally()
    scales = (0.2, 0.14)
    for trial in range(count):
        seed = rng.getrandbits(32)
        errors: dict[int, list[float]] = {2: [], 4: []}
        for scale, degree in zip(scales, (44, 60), strict=True):
            draw = random.Random(seed)
            first, second = (
                GroupNormal(SO3.exp(v), _covariance(draw, 3, scale))
                for v in ((0.3, 0.2, -0.4), (0.1, -1.0, 0.5))
            )
            one, two = (
                RotationFunction.from_function(
                    lambda g, law=law: HAAR * math.exp(law.log_density(g)), degree
                )
                for law in (first, second)
            )
            exact = one.convolve(two)
            for order, found in errors.items():
                law = first.product(second, order=order)

                def moments(g: GroupElement, mean: Any = law.mean) -> list[float]:
                    """Return the vector from the mean and its products.

                    References:
                        [EQ-DIR-NORMAL-002].

                    """
                    v = mean.between(g).logs(0)[0]
                    return [*v, *(p * q for p in v for q in v)]

                values = exact.expectation(moments, points=degree + 4)
                shift = values[:3]
                found.append(
                    max(
                        abs(
                            values[3 + 3 * i + j]
                            - shift[i] * shift[j]
                            - law.covariance[i][j]
                        )
                        for i in range(3)
                        for j in range(3)
                    )
                )
        for order, (large, small) in errors.items():
            exponent = math.log(large / small) / math.log(scales[0] / scales[1])
            tally.expect(
                abs(exponent - order - 2) <= 0.3, f"product {trial} {order}: {exponent}"
            )
            tally.note(f"exponent of the formula of order {order}", exponent)
    return tally


def _diagonal(*values: float) -> tuple[tuple[float, ...], ...]:
    """Return a diagonal matrix.

    References:
        [REF-UNCERTIS-REPORTING].

    """
    n = len(values)
    return tuple(
        tuple(v if i == j else 0.0 for j in range(n)) for i, v in enumerate(values)
    )


def filters(rng: random.Random, count: int) -> Tally:
    """Test the mean normalized error of filters, and the equation of the error.

    References:
        [EQ-FILT-GROUP-001], [EQ-FILT-INS-001].

    """
    tally = Tally()
    for name, group in (("attitude", SO3), ("pose", SE3)):
        n, steps = group.dimension, 25
        spread = (0.2,) * n
        noise = (0.02,) * n
        near = 0.05

        def look(x: GroupElement) -> list[Any]:
            """Return known points in the frame of the body.

            References:
                [EQ-FILT-GROUP-001].

            """
            back = x.inverse()
            return [v for p in POINTS for v in back.act(p)]

        errors = []
        for _ in range(count):
            prior = GroupNormal(
                group.random(rng.getrandbits(32)), _diagonal(*(v * v for v in spread))
            )
            model = GroupModel(
                prior,
                lambda x, u: x @ u,
                _diagonal(*(v * v for v in noise)),
                {"camera": GroupSensor(look, _diagonal(*(near**2,) * 9))},
            )
            x = prior.sample(1, rng.getrandbits(32))[0]
            inputs, seen, states = [], [], []
            for _ in range(steps):
                u = group.exp([rng.gauss(0.0, 0.2) for _ in range(n)])
                x = (x @ u).plus([rng.gauss(0.0, v) for v in noise])
                inputs.append(u)
                states.append(x)
                seen.append({"camera": [v + rng.gauss(0.0, near) for v in look(x)]})
            result = group_kalman_filter(model, seen, inputs, iterations=3)
            law, truth = result.filtered[-1], states[-1]
            gap = truth.minus(law.mean)
            errors.append(quadratic_form(inverse_spd(law.covariance), gap))
        low, high = scipy.stats.chi2.ppf([0.005, 0.995], n * count) / count
        mean = math.fsum(errors) / count
        tally.expect(low <= mean <= high, f"{name} {mean:.3f} not in {low}, {high}")
        tally.note(f"normalized error of the {name} per coordinate", mean / n)
    # Errors of any size obey a linear equation without the state and the readings.
    gravity, span = (0.3, -0.2, -9.7), 0.3
    turn = np.array(
        [
            [0.0, -gravity[2], gravity[1]],
            [gravity[2], 0.0, -gravity[0]],
            [-gravity[1], gravity[0], 0.0],
        ]
    )
    matrix = np.eye(9)
    matrix[3:6, :3] = span * turn
    matrix[6:, :3] = 0.5 * span**2 * turn
    matrix[6:, 3:6] = span * np.eye(3)
    for trial in range(count):
        x = SE23.random(rng.getrandbits(32))
        rate = [rng.gauss(0.0, 2.0) for _ in range(3)]
        force = [rng.gauss(0.0, 10.0) for _ in range(3)]
        e = [rng.gauss(0.0, 0.7) for _ in range(9)]
        if math.hypot(*e[:3]) > 3.0:
            continue
        first = inertial_step(SE23.exp(e) @ x, rate, force, span, gravity)
        second = inertial_step(x, rate, force, span, gravity)
        error = np.abs(np.array((first @ second.inverse()).log()) - matrix @ e).max()
        tally.expect(error <= 1e-12, f"flight {trial}: {error:.1e}")
        tally.note("rest of the linear equation of the error", max(error, 1e-18))
    return tally


def networks(rng: random.Random, count: int) -> Tally:
    """Look for better networks of rotations than those with a proof.

    References:
        [EQ-POSE-SYNC-002].

    """
    tally = Tally()
    for trial in range(count):
        angle = (0.1, 0.4, 0.9, 1.6)[trial % 4]
        _, links = random_network(rng, 4 + trial % 4, 3, angle)
        found = synchronize(links)
        turns = [attitude(x) for x in found.elements]
        where = f"network {trial}"
        again = chordal_cost(turns, links)
        tally.expect(abs(found.cost - again) <= 1e-7 * (1.0 + again), f"{where} cost")
        proved = found.is_optimal()
        tally.outcomes["best solution proved" if proved else "gap reported"] += 1
        for _ in range(4):
            other = [SO3.random(rng.getrandbits(40)) for _ in turns]
            value = one_node_at_a_time(other, links)
            tally.expect(value > found.lower_bound - 1e-7, f"{where} below the bound")
            if proved:
                tally.expect(value > found.cost - 0.01, f"{where} is not the best")
    return tally
