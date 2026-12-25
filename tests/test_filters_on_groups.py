"""Tests of filters whose states are rotations, poses and their products."""

from __future__ import annotations

import math
import random
import unittest
from collections.abc import Sequence
from typing import Any

from uncertis.inverse.filtering import (
    GroupModel,
    GroupSensor,
    group_kalman_filter,
    group_particle_filter,
    group_smoother,
    group_unscented_filter,
    nees_test,
)
from uncertis.numerics import Dual
from uncertis.numerics.lie import (
    SE2,
    SE3,
    SO3,
    DirectProduct,
    GroupElement,
    PlanarMotions,
    Translations,
)
from uncertis.numerics.linalg import (
    Matrix,
    add,
    cholesky,
    identity,
    inverse_spd,
    matmul,
    matvec,
    quadratic_form,
    scale_matrix,
    solve_spd,
    symmetrize,
    transpose,
)
from uncertis.stats.directional import GroupNormal


def diagonal(*values: float) -> Matrix:
    """Return a diagonal matrix."""
    n = len(values)
    return tuple(
        tuple(v if i == j else 0.0 for j in range(n)) for i, v in enumerate(values)
    )


def turned(a: Matrix, c: Matrix) -> Matrix:
    """Return ``A C A'``."""
    return symmetrize(matmul(matmul(a, c), transpose(a)))


def largest(a: Matrix, b: Matrix) -> float:
    """Return the largest difference of two matrices."""
    return max(
        abs(x - y) for r, s in zip(a, b, strict=True) for x, y in zip(r, s, strict=True)
    )


class LinearTests(unittest.TestCase):
    """For vectors all filters are the filter of Kalman."""

    def test_filters_and_smoother_against_matrix_formulas(self) -> None:
        """Means, covariances, likelihood and smoothed laws."""
        rng = random.Random(1)
        space = Translations(3)
        step = [[1.0, 0.3, 0.0], [0.0, 1.0, 0.2], [0.1, 0.0, 0.9]]
        seen = [[1.0, 0.0, 0.5], [0.0, 1.0, -1.0]]
        q, r = diagonal(0.1, 0.2, 0.05), diagonal(0.4, 0.3)
        p, m = diagonal(1.0, 2.0, 0.5), (0.3, -0.2, 0.1)

        def linear(rows: Sequence[Sequence[float]], v: Sequence[Any]) -> list[Any]:
            """Return a product that keeps dual numbers."""
            return [sum(a * b for a, b in zip(row, v, strict=True)) for row in rows]

        model = GroupModel(
            GroupNormal(space.exp(m), p),
            lambda x, u: space.exp([a + u for a in linear(step, x.data)]),
            q,
            {"both": GroupSensor(lambda x: linear(seen, x.data), r)},
        )
        controls = [rng.gauss(0.0, 1.0) for _ in range(6)]
        data: list[dict[str, tuple[float, ...]]] = [
            {"both": (rng.gauss(0.0, 2.0), rng.gauss(0.0, 2.0))} if k != 3 else {}
            for k in range(6)
        ]
        a = tuple(map(tuple, step))
        h = tuple(map(tuple, seen))
        means, covariances, ahead, terms = [m], [p], [], []
        for u, y in zip(controls, data, strict=True):
            m = tuple(v + u for v in matvec(a, m))
            p = add(turned(a, p), q)
            ahead.append((m, p))
            term = 0.0
            if y:
                s = add(turned(h, p), r)
                k = matmul(matmul(p, transpose(h)), inverse_spd(s))
                gap = tuple(v - w for v, w in zip(y["both"], matvec(h, m), strict=True))
                m = tuple(v + w for v, w in zip(m, matvec(k, gap), strict=True))
                p = add(p, scale_matrix(turned(k, s), -1.0))
                term = -0.5 * quadratic_form(inverse_spd(s), gap)
                term -= math.log(2.0 * math.pi) + math.log(
                    cholesky(s)[0][0] * cholesky(s)[1][1]
                )
            means.append(m)
            covariances.append(p)
            terms.append(term)
        for run in (group_kalman_filter, group_unscented_filter):
            found = run(model, data, controls)
            for law, mean, covariance in zip(
                found.filtered, means, covariances, strict=True
            ):
                self.assertLess(
                    max(abs(v - w) for v, w in zip(law.mean.data, mean, strict=True)),
                    1e-12,
                )
                self.assertLess(largest(law.covariance, covariance), 1e-12)
            for one, other in zip(found.log_likelihood_terms, terms, strict=True):
                self.assertAlmostEqual(one, other, delta=1e-11)
            self.assertAlmostEqual(found.log_likelihood, math.fsum(terms), delta=1e-10)
            self.assertEqual(found.innovations[3], {})
        found = group_kalman_filter(model, data, controls)
        for frame in ("base", "body"):
            laws = group_smoother(found, frame=frame)
            m, p = means[-1], covariances[-1]
            for k in range(5, -1, -1):
                before = inverse_spd(ahead[k][1])
                g = matmul(matmul(covariances[k], transpose(a)), before)
                gap = tuple(v - w for v, w in zip(m, ahead[k][0], strict=True))
                m = tuple(v + w for v, w in zip(means[k], matvec(g, gap), strict=True))
                p = add(
                    covariances[k],
                    turned(g, add(p, scale_matrix(ahead[k][1], -1.0))),
                )
                self.assertLess(
                    max(abs(v - w) for v, w in zip(laws[k].mean.data, m, strict=True)),
                    1e-11,
                )
                self.assertLess(largest(laws[k].covariance, p), 1e-11)

    def test_sigma_points_are_exact_for_a_square(self) -> None:
        """Mean and variance of the square of a normal number."""
        space = Translations(1)
        mean, variance = 0.7, 0.3
        model = GroupModel(
            GroupNormal(space.exp((mean,)), ((variance,),)),
            lambda x, _: space.exp((x.data[0] * x.data[0],)),
            ((0.0,),),
            {},
        )
        law = group_unscented_filter(model, [{}]).filtered[-1]
        self.assertAlmostEqual(law.mean.data[0], mean**2 + variance, delta=1e-14)
        exact = 4.0 * mean**2 * variance + 2.0 * variance**2
        self.assertAlmostEqual(law.covariance[0][0], exact, delta=1e-14)

    def test_two_sensors_are_the_same_as_one(self) -> None:
        """Two readings one after the other equal one joint reading."""
        space = Translations(2)
        prior = GroupNormal(space.identity(), diagonal(1.0, 4.0))

        def model(sensors: dict[str, GroupSensor]) -> GroupModel:
            """Return a model that stands still."""
            return GroupModel(prior, lambda x, _: x, diagonal(0.1, 0.1), sensors)

        first = GroupSensor(lambda x: [x.data[0]], ((0.5,),))
        second = GroupSensor(lambda x: [x.data[0] + x.data[1]], ((0.2,),), "body")
        both = GroupSensor(
            lambda x: [x.data[0], x.data[0] + x.data[1]], diagonal(0.5, 0.2)
        )
        one = group_kalman_filter(
            model({"a": first, "b": second}), [{"b": (0.7,), "a": (1.0,)}]
        )
        other = group_kalman_filter(model({"c": both}), [{"c": (1.0, 0.7)}])
        self.assertLess(
            largest(one.filtered[1].covariance, other.filtered[1].covariance), 1e-14
        )
        self.assertAlmostEqual(one.log_likelihood, other.log_likelihood, delta=1e-13)


class CorrectionTests(unittest.TestCase):
    """Corrections against the exact law, computed by integration."""

    @staticmethod
    def _exact(
        prior: GroupNormal, score: Any, near: GroupNormal
    ) -> tuple[GroupElement, Matrix]:
        """Return mean and covariance of a density on the rotations.

        The rule of trapezoids is used in the coordinates of a law that is near.
        """
        root = cholesky(near.covariance)
        count, width = 17, 5.5
        step = 2.0 * width / (count - 1)
        grid = [-width + step * i for i in range(count)]
        points = []
        for a in grid:
            for b in grid:
                for c in grid:
                    v = matvec(root, (a, b, c))
                    x = near.mean.plus(v)
                    volume = SO3.jacobian_determinant(v)
                    if volume > 0.0:
                        value = prior.log_density(x) + math.log(volume) + score(x)
                        points.append((value, x))
        top = max(p for p, _ in points)
        kept = [(math.exp(p - top), x) for p, x in points if p > top - 45.0]
        whole = math.fsum(w for w, _ in kept)
        mean = near.mean
        for _ in range(5):
            shift = [0.0] * 3
            for w, x in kept:
                for i, v in enumerate(x.minus(mean)):
                    shift[i] += w * v / whole
            mean = mean.plus(shift)
        total = [[0.0] * 3 for _ in range(3)]
        for w, x in kept:
            v = x.minus(mean)
            for i in range(3):
                for j in range(3):
                    total[i][j] += w * v[i] * v[j] / whole
        return mean, tuple(map(tuple, total))

    @staticmethod
    def _divergence(mean: GroupElement, exact: Matrix, law: GroupNormal) -> float:
        """Return the divergence from a normal law with the exact moments."""
        inverse = inverse_spd(law.covariance)
        product = matmul(inverse, exact)
        logs = 0.0
        low, high = cholesky(exact), cholesky(law.covariance)
        for i in range(3):
            logs += 2.0 * math.log(high[i][i] / low[i][i])
        gap = tuple(law.mean.minus(mean))
        trace = sum(product[i][i] for i in range(3))
        return 0.5 * (trace - 3.0 + logs + quadratic_form(inverse, gap))

    def test_the_right_frame_and_repeated_linearization(self) -> None:
        """The frame of the sensor and the iteration each bring a large gain."""
        direction = (0.0, 0.6, 0.8)
        noise = 0.1
        for kind, right, wrong in (
            ("inside", "base", "body"),
            ("outside", "body", "base"),
        ):
            totals = {"right": 0.0, "wrong": 0.0, "once": 0.0, "points": 0.0}
            for seed in range(4):
                rng = random.Random(seed)

                def reading(x: GroupElement) -> list[Any]:
                    """Return a direction seen from the body or from the base."""
                    place = x.inverse() if kind == "inside" else x  # noqa: B023
                    return list(place.act(direction))

                prior = GroupNormal(SO3.random(seed), diagonal(0.09, 0.09, 0.15))
                truth = prior.sample(1, seed)[0]
                seen = [
                    tuple(v + rng.gauss(0.0, noise) for v in reading(truth))
                    for _ in range(3)
                ]

                def model(frame: str) -> GroupModel:
                    """Return the problem with a frame for the sensor."""
                    sensor = GroupSensor(
                        reading,
                        diagonal(*(noise**2,) * 3),
                        frame,  # noqa: B023
                    )
                    return GroupModel(
                        prior,  # noqa: B023
                        lambda x, _: x,
                        diagonal(0.0, 0.0, 0.0),
                        {"star": sensor},
                    )

                def score(x: GroupElement) -> float:
                    """Return the logarithm of the likelihood."""
                    return -math.fsum(
                        (a - b) ** 2
                        for y in seen  # noqa: B023
                        for a, b in zip(y, reading(x), strict=True)  # noqa: B023
                    ) / (2.0 * noise**2)  # noqa: B023

                steps = [{"star": y} for y in seen]
                best = group_kalman_filter(model(right), steps).filtered[-1]
                mean, covariance = self._exact(prior, score, best)
                mean, covariance = self._exact(
                    prior, score, GroupNormal(mean, covariance)
                )
                others = {
                    "right": best,
                    "wrong": group_kalman_filter(model(wrong), steps).filtered[-1],
                    "once": group_kalman_filter(
                        model(right), steps, iterations=1
                    ).filtered[-1],
                    "points": group_unscented_filter(model(right), steps).filtered[-1],
                }
                for name, law in others.items():
                    totals[name] += self._divergence(mean, covariance, law) / 4.0
            self.assertLess(totals["right"], 0.04)
            self.assertGreater(totals["wrong"], 2.5 * totals["right"])
            self.assertGreater(totals["once"], 2.0 * totals["right"])
            self.assertLess(totals["points"], 0.15)

    def test_iteration_finds_the_most_likely_state(self) -> None:
        """The slope of the exponent vanishes at the new mean."""
        rng = random.Random(4)
        prior = GroupNormal(SE2.exp((0.7, 1.0, -2.0)), diagonal(0.3, 1.0, 1.0))
        marks = ((2.0, 0.0), (0.0, 3.0))

        def reading(x: GroupElement) -> list[Any]:
            """Return the positions of two marks in the body."""
            back = x.inverse()
            return [c for mark in marks for c in back.act(mark)]

        noise = diagonal(*(0.01,) * 4)
        truth = prior.sample(1, 5)[0]
        seen = tuple(v + rng.gauss(0.0, 0.1) for v in reading(truth))
        for frame in ("base", "body"):
            model = GroupModel(
                prior,
                lambda x, _: x,
                diagonal(0.0, 0.0, 0.0),
                {"marks": GroupSensor(reading, noise, frame)},
            )
            found = group_kalman_filter(model, [{"marks": seen}], iterations=60)
            place = found.filtered[-1].mean
            weight = inverse_spd(prior.covariance)

            def total(x: GroupElement) -> float:
                """Return the exponent of the density of the state."""
                gap = (a - b for a, b in zip(seen, reading(x), strict=True))
                rest = tuple(x.minus(prior.mean))
                value = quadratic_form(weight, rest)  # noqa: B023
                return value + 100.0 * math.fsum(g * g for g in gap)

            for i in range(3):
                move = tuple(1e-5 if i == j else 0.0 for j in range(3))
                back = tuple(-v for v in move)
                slope = (total(place.plus(move)) - total(place.plus(back))) / 2e-5
                self.assertLess(abs(slope), 1e-3)

    def test_missing_direction_stays_unknown(self) -> None:
        """One direction says nothing about the turn about it."""
        axis = (0.0, 0.0, 1.0)
        prior = GroupNormal(SO3.exp((0.2, -0.3, 0.0)), diagonal(0.05, 0.05, 0.3)).moved(
            SO3.exp((0.0, 0.0, 0.4))
        )
        model = GroupModel(
            prior,
            lambda x, _: x,
            diagonal(0.0, 0.0, 0.0),
            {
                "star": GroupSensor(
                    lambda x: x.inverse().act(axis), diagonal(*(1e-4,) * 3)
                )
            },
        )
        rng = random.Random(8)
        truth = prior.sample(1, 2)[0]
        steps = [
            {"star": tuple(v + rng.gauss(0.0, 0.01) for v in truth.inverse().act(axis))}
            for _ in range(10)
        ]
        before = inverse_spd(prior.base_covariance())[2][2]
        found = group_kalman_filter(model, steps)
        for law in found.filtered:
            # The information about a turn of the base frame about this axis.
            self.assertAlmostEqual(
                inverse_spd(law.base_covariance())[2][2] / before, 1.0, delta=1e-7
            )


class MappingTests(unittest.TestCase):
    """A vehicle that maps landmarks never learns where north is."""

    marks = ((3.0, 6.0), (-3.0, 6.0), (-3.0, 0.0))
    global_errors = (math.radians(5.0), 0.3, 0.3)
    step_errors = (math.radians(1.0), 0.03, 0.03)
    noise = 0.1

    def _problem(self) -> tuple[GroupModel, GroupModel, GroupElement, GroupElement]:
        """Return the model on the group and the model with ordinary coordinates."""
        count = len(self.marks)
        size = 3 + 2 * count
        group = PlanarMotions(1 + count)
        plain = DirectProduct(SE2, Translations(2 * count))
        start = (1.0, 0.0, 0.0, 0.0, *(c for mark in self.marks for c in mark))

        def reading(x: GroupElement) -> list[Any]:
            """Return the positions of the marks as seen from the vehicle."""
            c, s, *places = x.data
            seen: list[Any] = []
            for k in range(count):
                a = places[2 + 2 * k] - places[0]
                b = places[3 + 2 * k] - places[1]
                seen += [c * a + s * b, c * b - s * a]
            return seen

        spread = diagonal(*(v * v for v in self.global_errors))
        own = diagonal(0.0, 0.0, 0.0, *(self.noise**2,) * (2 * count))
        common = [[0.0] * 3 for _ in range(size)]
        moved = [[0.0] * 3 for _ in range(size)]
        for rows in (common, moved):
            rows[0][0] = 1.0
            for k in range(1 + count):
                rows[1 + 2 * k][1] = rows[2 + 2 * k][2] = 1.0
        for k, (a, b) in enumerate(self.marks):
            moved[3 + 2 * k][0], moved[4 + 2 * k][0] = -b, a
        first = add(turned(tuple(map(tuple, common)), spread), own)
        second = add(turned(tuple(map(tuple, moved)), spread), own)
        mean = GroupElement(group, start)
        process = diagonal(*(v * v for v in self.step_errors), *(0.0,) * (2 * count))
        noise = diagonal(*(self.noise**2,) * (2 * count))
        prior = GroupNormal(mean, turned(mean.inverse().adjoint(), first))
        right = GroupModel(
            prior,
            lambda x, u: x @ u,
            process,
            {"camera": GroupSensor(reading, noise, "base")},
        )
        usual = GroupModel(
            GroupNormal(GroupElement(plain, start), second),
            lambda x, u: x @ u,
            process,
            {"camera": GroupSensor(reading, noise, "body")},
        )
        move = (*SE2.exp((math.radians(12.0), 0.6, 0.0)).data, *(0.0,) * (2 * count))
        return right, usual, GroupElement(group, move), GroupElement(plain, move)

    def test_heading(self) -> None:
        """The usual filter claims to know the heading, the invariant one does not."""
        right, usual, move, plain = self._problem()
        errors = {"right": 0.0, "usual": 0.0}
        size = right.group.dimension
        for seed in range(12):
            rng = random.Random(seed)
            truth = right.initial.sample(1, seed)[0]
            steps = []
            for _ in range(30):
                error = (
                    *(rng.gauss(0.0, s) for s in self.step_errors),
                    *(0.0,) * (size - 3),
                )
                truth = (truth @ move).plus(error)
                seen = right.sensors["camera"].reading(truth)
                steps.append(
                    {"camera": tuple(v + rng.gauss(0.0, self.noise) for v in seen)}
                )
            good = group_kalman_filter(right, steps, [move] * 30).filtered
            poor = group_kalman_filter(usual, steps, [plain] * 30).filtered
            start = good[0].covariance[0][0]
            for law in good:
                self.assertGreater(law.covariance[0][0], (1.0 - 1e-9) * start)
            self.assertLess(poor[-1].covariance[0][0], 0.8 * start)
            for name, law in (("right", good[-1]), ("usual", poor[-1])):
                rest = tuple(GroupElement(law.group, truth.data).minus(law.mean))
                value = quadratic_form(inverse_spd(law.covariance), rest)
                errors[name] += value / (12.0 * size)
        self.assertLess(errors["right"], 1.4)
        self.assertGreater(errors["usual"], 1.5)


class ConsistencyTests(unittest.TestCase):
    """Normalized errors of 200 runs."""

    def _runs(
        self,
        model: GroupModel,
        control: Sequence[float],
        steps: int,
        run: Any,
    ) -> list[tuple[float, ...]]:
        """Return the normalized errors of 200 simulated runs."""
        runs = []
        root = cholesky(model.noise(model.initial.mean, control))
        n = model.group.dimension
        for seed in range(200):
            rng = random.Random(seed)
            x = model.initial.sample(1, seed)[0]
            truth, data = [], []
            for _ in range(steps):
                error = matvec(root, tuple(rng.gauss(0.0, 1.0) for _ in range(n)))
                x = model.transition(x, control).plus(error)
                truth.append(x)
                data.append(
                    {
                        name: tuple(
                            v + rng.gauss(0.0, math.sqrt(sensor.covariance[i][i]))
                            for i, v in enumerate(sensor.reading(x))
                        )
                        for name, sensor in model.sensors.items()
                    }
                )
            found = run(model, data, [control] * steps)
            runs.append(found.normalized_errors(truth))
        return runs

    def test_attitude(self) -> None:
        """Two star directions and a gyroscope."""
        stars = ((1.0, 0.0, 0.0), (0.0, 0.6, 0.8))
        model = GroupModel(
            GroupNormal(SO3.random(1), diagonal(0.01, 0.01, 0.01)),
            lambda x, u: x.plus(u),
            diagonal(1e-4, 1e-4, 2e-4),
            {
                "stars": GroupSensor(
                    lambda x: [c for s in stars for c in x.inverse().act(s)],
                    diagonal(*(4e-4,) * 6),
                )
            },
        )
        for run in (group_kalman_filter, group_unscented_filter):
            runs = self._runs(model, (0.3, -0.1, 0.2), 5, run)
            verdict = nees_test(runs, dimension=3, confidence=0.99)
            self.assertEqual(verdict.verdict, "consistent")

    def test_pose(self) -> None:
        """An odometer with positions in the base frame."""
        model = GroupModel(
            GroupNormal(SE2.exp((-1.2, 3.0, 1.0)), diagonal(0.01, 0.04, 0.04)),
            lambda x, u: x.plus(u),
            diagonal(1e-4, 4e-4, 4e-4),
            {
                "position": GroupSensor(
                    lambda x: x.act((0.0, 0.0)), diagonal(0.01, 0.01), "body"
                )
            },
        )
        runs = self._runs(model, (0.1, 0.5, 0.0), 6, group_kalman_filter)
        verdict = nees_test(runs, dimension=3, confidence=0.99)
        self.assertEqual(verdict.verdict, "consistent")


class SmootherTests(unittest.TestCase):
    """Smoothed laws against the solution for all states at once."""

    def test_against_all_states_at_once(self) -> None:
        """Means and covariances of a small problem on poses."""
        rng = random.Random(3)
        marks = ((1.0, 0.0, 2.0), (-1.0, 1.0, 0.5), (0.0, 2.0, 1.0))
        prior = GroupNormal(SE3.random(6), scale_matrix(identity(6), 1e-3))
        process = scale_matrix(identity(6), 1e-4)
        noise = 0.02
        control = (0.2, 0.0, 0.3, 0.1, 0.2, 0.0)

        def reading(x: GroupElement) -> list[Any]:
            """Return three points as seen from the body."""
            back = x.inverse()
            return [c for mark in marks for c in back.act(mark)]

        steps = 3
        x = prior.sample(1, 9)[0]
        data = []
        for _ in range(steps):
            x = x.plus(control).plus([rng.gauss(0.0, 0.01) for _ in range(6)])
            data.append(tuple(v + rng.gauss(0.0, noise) for v in reading(x)))
        model = GroupModel(
            prior,
            lambda x, u: x.plus(u),
            process,
            {"points": GroupSensor(reading, diagonal(*(noise**2,) * 9))},
        )
        run = group_kalman_filter(
            model, [{"points": y} for y in data], [control] * steps
        )
        laws = group_smoother(run)
        # Gauss and Newton for all states with dual numbers of 24 tangents.
        size = 6 * (steps + 1)
        units = identity(size)
        places = [law.mean for law in laws]
        matrix: Matrix = ()
        for _ in range(6):
            states = [
                place.plus([Dual(0.0, units[6 * k + i]) for i in range(6)])
                for k, place in enumerate(places)
            ]
            rests = [v * (1e-3**-0.5) for v in states[0].minus(prior.mean)]
            for a, b in zip(states[:-1], states[1:], strict=True):
                rests += [100.0 * v for v in b.minus(a.plus(control))]
            for state, y in zip(states[1:], data, strict=True):
                rests += [
                    (v - w) / noise for v, w in zip(reading(state), y, strict=True)
                ]
            slope = tuple(tuple(v.tangent) for v in rests)
            matrix = symmetrize(matmul(transpose(slope), slope))
            force = matvec(transpose(slope), tuple(-v.value for v in rests))
            move = solve_spd(matrix, force)
            places = [
                place.plus(move[6 * k : 6 * k + 6]) for k, place in enumerate(places)
            ]
        self.assertLess(max(map(abs, move)), 1e-9)
        whole = inverse_spd(matrix)
        for k, (law, place) in enumerate(zip(laws, places, strict=True)):
            block = tuple(row[6 * k : 6 * k + 6] for row in whole[6 * k : 6 * k + 6])
            gap = tuple(law.mean.minus(place))
            self.assertLess(quadratic_form(inverse_spd(block), gap), 1e-3)
            scale = max(block[i][i] for i in range(6))
            self.assertLess(largest(law.covariance, block), 0.03 * scale)

    def test_filters_without_derivatives_are_refused(self) -> None:
        """The unscented filter keeps no derivatives."""
        space = Translations(1)
        model = GroupModel(
            GroupNormal(space.identity(), ((1.0,),)),
            lambda x, _: x,
            ((1.0,),),
            {"x": GroupSensor(lambda x: x.data, ((1.0,),))},
        )
        found = group_unscented_filter(model, [{"x": (0.0,)}])
        with self.assertRaises(ValueError):
            group_smoother(found)
        with self.assertRaises(ValueError):
            group_smoother(group_kalman_filter(model, [{}]), frame="north")


class ParticleTests(unittest.TestCase):
    """The particle filter."""

    def test_against_the_extended_filter(self) -> None:
        """Mean, covariance and likelihood of a problem with small errors."""
        star = (0.0, 0.6, 0.8)
        model = GroupModel(
            GroupNormal(SO3.random(1), diagonal(0.01, 0.01, 0.01)),
            lambda x, u: x.plus(u),
            diagonal(1e-3, 1e-3, 1e-3),
            {
                "star": GroupSensor(
                    lambda x: x.inverse().act(star), diagonal(*(0.01,) * 3)
                )
            },
        )
        turn = (0.1, 0.2, 0.0)
        truth = model.initial.mean
        data = []
        for _ in range(3):
            truth = truth.plus(turn)
            data.append({"star": tuple(truth.inverse().act(star))})
        exact = group_kalman_filter(model, data, [turn] * 3)
        found = group_particle_filter(model, data, [turn] * 3, particles=3000, seed=2)
        last, other = exact.filtered[-1], found.filtered[-1]
        self.assertLess(SO3.angle(last.mean, other.mean), 0.02)
        for i in range(3):
            ratio = other.covariance[i][i] / last.covariance[i][i]
            self.assertAlmostEqual(ratio, 1.0, delta=0.15)
        self.assertAlmostEqual(found.log_likelihood, exact.log_likelihood, delta=0.1)

    def test_noise_that_is_not_normal(self) -> None:
        """A sensor with outliers uses its own density."""

        def heavy(seen: Sequence[float], x: GroupElement) -> float:
            """Return the log-density of Cauchy's law."""
            gap = seen[0] - x.data[0]
            return -math.log(math.pi * (1.0 + gap * gap))

        space = Translations(1)
        model = GroupModel(
            GroupNormal(space.identity(), ((1.0,),)),
            lambda x, _: x,
            ((0.0,),),
            {"x": GroupSensor(lambda x: x.data, ((1.0,),), log_density=heavy)},
        )
        found = group_particle_filter(model, [{"x": (4.0,)}], particles=20000, seed=1)
        # E x and the density of the reading by integration.
        grid = [-9.0 + 0.001 * i for i in range(18001)]
        weights = [
            math.exp(-0.5 * x * x) / (math.pi * (1.0 + (4.0 - x) ** 2)) for x in grid
        ]
        size = 0.001 * math.fsum(weights) / math.sqrt(2.0 * math.pi)
        mean = math.fsum(w * x for w, x in zip(weights, grid, strict=True)) / math.fsum(
            weights
        )
        self.assertAlmostEqual(found.filtered[-1].mean.data[0], mean, delta=0.04)
        self.assertAlmostEqual(found.log_likelihood, math.log(size), delta=0.04)


class InputTests(unittest.TestCase):
    """Wrong input is refused."""

    def test_wrong_input(self) -> None:
        """Sensors, frames, lengths and numbers of steps."""
        space = Translations(1)
        sensor = GroupSensor(lambda x: x.data, ((1.0,),))
        prior = GroupNormal(space.identity(), ((1.0,),))

        def model(**changes: Any) -> GroupModel:
            """Return a model with changes."""
            given: dict[str, Any] = {
                "initial": prior,
                "transition": lambda x, _: x,
                "process_covariance": ((1.0,),),
                "sensors": {"x": sensor},
            }
            return GroupModel(**{**given, **changes})

        with self.assertRaises(ValueError):
            GroupSensor(lambda x: x.data, ((1.0,),), "north")
        with self.assertRaises(ValueError):
            model(process_covariance=diagonal(1.0, 1.0))
        good = model()
        for data, controls in (
            ([], None),
            ([{"y": (0.0,)}], None),
            ([{"x": (0.0, 1.0)}], None),
            ([{"x": (0.0,)}], [0, 1]),
        ):
            with self.assertRaises(ValueError):
                group_kalman_filter(good, data, controls)
        with self.assertRaises(ValueError):
            group_kalman_filter(good, [{}], iterations=0)
        with self.assertRaises(ValueError):
            group_unscented_filter(good, [{}], spread=0.0)
        with self.assertRaises(ValueError):
            group_particle_filter(good, [{}], particles=1, seed=1)
        with self.assertRaises(ValueError):
            group_particle_filter(good, [{}], threshold=2.0, seed=1)
        longer = model(sensors={"x": GroupSensor(lambda x: (*x.data, 1.0), ((1.0,),))})
        for run in (group_kalman_filter, group_unscented_filter):
            with self.assertRaises(ValueError):
                run(longer, [{"x": (0.0,)}])
        found = group_kalman_filter(good, [{"x": (1.0,)}])
        with self.assertRaises(ValueError):
            found.normalized_errors([])
        far = model(
            sensors={
                "x": GroupSensor(
                    lambda x: x.data, ((1.0,),), log_density=lambda *_: -math.inf
                )
            }
        )
        with self.assertRaises(ArithmeticError):
            group_particle_filter(far, [{"x": (0.0,)}], particles=10, seed=1)


if __name__ == "__main__":
    unittest.main()
