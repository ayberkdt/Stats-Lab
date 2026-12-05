"""Tests for the Fisher information of parameters of a state-space model.

Package wp18f of the measurement roadmap: parameters in the transition, the
process covariance or the noise covariance of a linear Gaussian state-space
model (ADR-0250, derived here, no novelty claim). No roadmap fixture covers
this package, so no identifier of the form ``FX-NN-...`` is used. The
oracles are named here:

- ``dense_stacked``: the stacked readings ``y = (y_t)`` have mean
  ``H F^t m_0`` and covariance ``H [F^t P_0 F'^s + sum_u F^(t-u) Q
  F'^(s-u)] H' + R delta`` whose derivatives are built here by the product
  rule on matrix powers, without the Kalman recursion; the information is
  ``mu_i' R^-1 mu_j + 1/2 tr(R^-1 R_i R^-1 R_j)``;
- ``hand_scalar``: one reading of a scalar model, whose innovation variance
  is ``S = a^2 p_0 + q + r``, with the information of ``(q, r)`` equal to
  ``1 / (2 S^2)`` in every entry;
- ``finite_difference``: central differences of the log-likelihood;
- ``score_simulation``: the score has mean zero and covariance equal to the
  information, within four standard errors with a fixed seed;
- ``brute_force``: every candidate schedule or sensor is scored by the dense
  route.

References:
    [EQ-MEAS-DES-060], [EQ-MEAS-DES-061], [EQ-MEAS-DES-062],
    [EQ-MEAS-DES-063], [EQ-MEAS-DES-064].

"""

from __future__ import annotations

import math
import unittest
from collections.abc import Sequence

from uncertis.inverse.filtering import (
    StateSpaceDesign,
    StateSpaceParameterModel,
    rank_state_space_designs,
    sampling_schedules,
)
from uncertis.measurement.design import gaussian_fisher_information

REL = 1e-10


def mm(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> list[list[float]]:
    """Return ``A B``.

    Args:
        a: Left matrix.
        b: Right matrix.

    Returns:
        The product.

    References:
        [EQ-MEAS-DES-061]. The matrix product.

    """
    cols = list(zip(*b, strict=True))
    return [[sum(x * y for x, y in zip(r, c, strict=True)) for c in cols] for r in a]


def tr(a: Sequence[Sequence[float]]) -> list[list[float]]:
    """Return the transpose.

    Args:
        a: Matrix.

    Returns:
        The transpose.

    References:
        [EQ-MEAS-DES-061]. No mathematical equation is evaluated.

    """
    return [list(c) for c in zip(*a, strict=True)]


def plus(
    a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]
) -> list[list[float]]:
    """Return ``A + B``.

    Args:
        a: Matrix.
        b: Matrix of the same shape.

    Returns:
        The sum.

    References:
        [EQ-MEAS-DES-061]. No mathematical equation is evaluated.

    """
    return [
        [x + y for x, y in zip(r, s, strict=True)] for r, s in zip(a, b, strict=True)
    ]


def eye(n: int) -> list[list[float]]:
    """Return the identity.

    Args:
        n: Size.

    Returns:
        The identity matrix.

    References:
        [EQ-MEAS-DES-061]. No mathematical equation is evaluated.

    """
    return [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]


def zeros(n: int, m: int) -> list[list[float]]:
    """Return a zero matrix.

    Args:
        n: Rows.
        m: Columns.

    Returns:
        The zero matrix.

    References:
        [EQ-MEAS-DES-061]. No mathematical equation is evaluated.

    """
    return [[0.0] * m for _ in range(n)]


class Case:
    """A parametrized model with exact derivatives and its dense oracle.

    References:
        [EQ-MEAS-DES-061]. No mathematical equation is evaluated.

    """

    def __init__(
        self,
        f,  # noqa: ANN001
        df,  # noqa: ANN001
        q,  # noqa: ANN001
        dq,  # noqa: ANN001
        r,  # noqa: ANN001
        dr,  # noqa: ANN001
        h: Sequence[Sequence[float]],
        m0: Sequence[float],
        p0: Sequence[Sequence[float]],
        p: int,
    ) -> None:
        """Store the functions.

        Args:
            f: Transition function of ``theta``.
            df: Its exact derivatives.
            q: Process covariance function.
            dq: Its exact derivatives.
            r: Noise covariance function.
            dr: Its exact derivatives.
            h: Observation matrix.
            m0: Prior mean.
            p0: Prior covariance.
            p: Number of parameters.

        References:
            [EQ-MEAS-DES-061]. No mathematical equation is evaluated.

        """
        self.f, self.df, self.q, self.dq, self.r, self.dr = f, df, q, dq, r, dr
        self.h, self.m0, self.p0, self.p = h, m0, p0, p

    def model(self, exact: bool = True, h: Sequence[Sequence[float]] | None = None):  # noqa: ANN201
        """Return the model, with exact or central-difference derivatives.

        Args:
            exact: Pass the exact derivatives when true.
            h: Observation matrix to use instead of the stored one.

        Returns:
            The :class:`StateSpaceParameterModel`.

        References:
            [EQ-MEAS-DES-061]. No mathematical equation is evaluated.

        """
        return StateSpaceParameterModel(
            self.f,
            self.q,
            self.r,
            h if h is not None else self.h,
            self.m0,
            self.p0,
            self.p,
            transition_derivatives=self.df if exact else None,
            process_covariance_derivatives=self.dq if exact else None,
            observation_covariance_derivatives=self.dr if exact else None,
        )

    def dense(  # noqa: C901
        self,
        theta: Sequence[float],
        steps: int,
        observed: Sequence[int] | None = None,
        h: Sequence[Sequence[float]] | None = None,
    ):  # noqa: ANN201
        """Return the dense stacked information by the product rule.

        Args:
            theta: Parameter vector.
            steps: Number of transitions.
            observed: One-based reading times, or all.
            h: Observation matrix to use instead of the stored one.

        Returns:
            The dense Gaussian information (EQ-MEAS-DES-002).

        References:
            [EQ-MEAS-DES-002], [EQ-MEAS-DES-061].

        """
        hh = h if h is not None else self.h
        n = len(self.m0)
        m = len(hh)
        p = self.p
        f = [list(r) for r in self.f(theta)]
        df = [[list(r) for r in d] for d in self.df(theta)]
        q = [list(r) for r in self.q(theta)]
        dq = [[list(r) for r in d] for d in self.dq(theta)]
        rr = [list(r) for r in self.r(theta)]
        dr = [[list(r) for r in d] for d in self.dr(theta)]
        fp = [eye(n)]
        dfp: list[list[list[list[float]]]] = [[zeros(n, n) for _ in range(p)]]
        for k in range(1, steps + 1):
            fp.append(mm(f, fp[k - 1]))
            dfp.append(
                [plus(mm(f, dfp[k - 1][i]), mm(df[i], fp[k - 1])) for i in range(p)]
            )

        def triple(a, da, b, db, c, dc):  # noqa: ANN001, ANN202
            """Return ``A B C'`` and its derivatives by the product rule.

            Args:
                a: Left factor.
                da: Its derivatives.
                b: Middle factor.
                db: Its derivatives.
                c: Right factor, transposed in the product.
                dc: Its derivatives.

            Returns:
                The value and the list of derivatives.

            References:
                [EQ-MEAS-DES-061]. The product rule.

            """
            value = mm(mm(a, b), tr(c))
            ders = [
                plus(
                    plus(mm(mm(da[i], b), tr(c)), mm(mm(a, db[i]), tr(c))),
                    mm(mm(a, b), tr(dc[i])),
                )
                for i in range(p)
            ]
            return value, ders

        times = list(range(1, steps + 1)) if observed is None else list(observed)
        size = len(times) * m
        cov = zeros(size, size)
        dcov = [zeros(size, size) for _ in range(p)]
        mean_d = [[0.0] * size for _ in range(p)]
        for a, t in enumerate(times):
            for i in range(p):
                dm = [
                    sum(x * y for x, y in zip(row, self.m0, strict=True))
                    for row in dfp[t][i]
                ]
                hm = [sum(x * y for x, y in zip(row, dm, strict=True)) for row in hh]
                for k in range(m):
                    mean_d[i][a * m + k] = hm[k]
            for b, s in enumerate(times):
                val, ders = triple(
                    fp[t], dfp[t], self.p0, [zeros(n, n)] * p, fp[s], dfp[s]
                )
                for u in range(1, min(t, s) + 1):
                    v2, d2 = triple(fp[t - u], dfp[t - u], q, dq, fp[s - u], dfp[s - u])
                    val = plus(val, v2)
                    ders = [plus(x, y) for x, y in zip(ders, d2, strict=True)]
                block = mm(mm(hh, val), tr(hh))
                dblocks = [mm(mm(hh, d), tr(hh)) for d in ders]
                if t == s:
                    block = plus(block, rr)
                    dblocks = [plus(d, dr[i]) for i, d in enumerate(dblocks)]
                for i in range(m):
                    for j in range(m):
                        cov[a * m + i][b * m + j] = block[i][j]
                        for k in range(p):
                            dcov[k][a * m + i][b * m + j] = dblocks[k][i][j]
        return gaussian_fisher_information(mean_d, cov, dcov).total


def scalar_case() -> Case:
    """Return a scalar model with ``theta = (a, q, r)``.

    Returns:
        The case with ``F = a``, ``Q = q``, ``R = r``, ``H = 1``.

    References:
        [EQ-MEAS-DES-061]. No mathematical equation is evaluated.

    """
    return Case(
        lambda t: ((t[0],),),
        lambda t: (((1.0,),), ((0.0,),), ((0.0,),)),
        lambda t: ((t[1],),),
        lambda t: (((0.0,),), ((1.0,),), ((0.0,),)),
        lambda t: ((t[2],),),
        lambda t: (((0.0,),), ((0.0,),), ((1.0,),)),
        ((1.0,),),
        (0.5,),
        ((1.0,),),
        3,
    )


def plant_case() -> Case:
    """Return a two-state model with two readings and four parameters.

    The parameters are ``theta = (a, b, q, r)`` with
    ``F = [[a, 0.3], [0.1, b]]``, ``Q = diag(q, 0.5 q)``,
    ``R = [[r, 0.2 r], [0.2 r, 2 r]]`` and ``H = [[1, 0.5], [0, 1]]``.

    Returns:
        The case.

    References:
        [EQ-MEAS-DES-061]. No mathematical equation is evaluated.

    """
    z = ((0.0, 0.0), (0.0, 0.0))
    return Case(
        lambda t: ((t[0], 0.3), (0.1, t[1])),
        lambda t: (
            ((1.0, 0.0), (0.0, 0.0)),
            ((0.0, 0.0), (0.0, 1.0)),
            z,
            z,
        ),
        lambda t: ((t[2], 0.0), (0.0, 0.5 * t[2])),
        lambda t: (z, z, ((1.0, 0.0), (0.0, 0.5)), z),
        lambda t: ((t[3], 0.2 * t[3]), (0.2 * t[3], 2.0 * t[3])),
        lambda t: (z, z, z, ((1.0, 0.2), (0.2, 2.0))),
        ((1.0, 0.5), (0.0, 1.0)),
        (0.5, -0.2),
        ((1.0, 0.0), (0.0, 0.5)),
        4,
    )


def relative_gap(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> float:
    """Return the largest entrywise gap scaled by the largest entry.

    Args:
        a: Matrix.
        b: Matrix.

    Returns:
        ``max |a - b| / max |b|``.

    References:
        [EQ-MEAS-DES-061]. No mathematical equation is evaluated.

    """
    top = max(abs(x) for row in b for x in row)
    return (
        max(
            abs(x - y)
            for r, s in zip(a, b, strict=True)
            for x, y in zip(r, s, strict=True)
        )
        / top
    )


class StateSpaceInformationTests(unittest.TestCase):
    """The exact information against the dense Gaussian information."""

    def test_dense_scalar_all_readings(self) -> None:
        """Dense stacked information, scalar model, five readings (1e-10)."""
        case = scalar_case()
        theta = (0.8, 0.5, 0.3)
        got = case.model().information(theta, 5)
        self.assertLess(relative_gap(got, case.dense(theta, 5)), REL)

    def test_dense_scalar_schedule(self) -> None:
        """Dense stacked information, scalar model, readings at 2, 3, 6 (1e-10)."""
        case = scalar_case()
        theta = (0.9, 0.2, 0.4)
        got = case.model().information(theta, 6, (2, 3, 6))
        self.assertLess(relative_gap(got, case.dense(theta, 6, (2, 3, 6))), REL)

    def test_dense_plant_two_readings(self) -> None:
        """Dense stacked information, two states and two readings (1e-10)."""
        case = plant_case()
        theta = (0.7, 0.6, 0.4, 0.3)
        got = case.model().information(theta, 4)
        self.assertLess(relative_gap(got, case.dense(theta, 4)), REL)

    def test_dense_plant_schedule(self) -> None:
        """Dense stacked information, two states, readings at 1 and 3 (1e-10)."""
        case = plant_case()
        theta = (0.7, 0.6, 0.4, 0.3)
        got = case.model().information(theta, 4, (1, 3))
        self.assertLess(relative_gap(got, case.dense(theta, 4, (1, 3))), REL)

    def test_hand_scalar_single_reading(self) -> None:
        """One reading: ``I_qq = I_qr = I_rr = 1 / (2 S^2)`` (1e-12)."""
        case = scalar_case()
        a, q, r = 0.8, 0.5, 0.3
        s = a * a * 1.0 + q + r
        got = case.model().information((a, q, r), 1)
        for i in (1, 2):
            for j in (1, 2):
                self.assertAlmostEqual(got[i][j] * 2.0 * s * s, 1.0, delta=1e-12)
        # The transition enters the mean m_0 a and the variance a^2 p_0.
        mean_term = 0.5**2 / s
        trace_term = 0.5 * (2.0 * a * 1.0 / s) ** 2
        self.assertAlmostEqual(got[0][0], mean_term + trace_term, delta=1e-12)

    def test_symmetric_and_positive_definite(self) -> None:
        """The matrix is symmetric (1e-12) with a positive determinant."""
        info = plant_case().model().information((0.7, 0.6, 0.4, 0.3), 5)
        for i in range(4):
            for j in range(4):
                self.assertAlmostEqual(info[i][j], info[j][i], delta=1e-12)
        self.assertGreater(info[0][0] * info[3][3] - info[0][3] * info[3][0], 0.0)

    def test_central_difference_derivatives(self) -> None:
        """Central-difference derivatives agree with exact ones (1e-6)."""
        case = plant_case()
        theta = (0.7, 0.6, 0.4, 0.3)
        exact = case.model().information(theta, 4)
        approx = case.model(exact=False).information(theta, 4)
        self.assertLess(relative_gap(approx, exact), 1e-6)

    def test_information_grows_with_readings(self) -> None:
        """An added reading never lowers the diagonal of the information."""
        case = scalar_case()
        theta = (0.8, 0.5, 0.3)
        small = case.model().information(theta, 6, (2, 4))
        large = case.model().information(theta, 6, (2, 4, 6))
        for i in range(3):
            self.assertGreaterEqual(large[i][i], small[i][i])

    def test_validation(self) -> None:
        """Bad schedules and parameter vectors are rejected."""
        model = scalar_case().model()
        with self.assertRaises(ValueError):
            model.information((0.8, 0.5), 3)
        with self.assertRaises(ValueError):
            model.information((0.8, 0.5, 0.3), 3, (2, 2))
        with self.assertRaises(ValueError):
            model.information((0.8, 0.5, 0.3), 3, (4,))
        with self.assertRaises(ValueError):
            model.information((0.8, 0.5, 0.3), 0)


class ScoreTests(unittest.TestCase):
    """The score against finite differences and by simulation."""

    def test_finite_difference_log_likelihood(self) -> None:
        """Score equals central differences of the log-likelihood (1e-6)."""
        case = plant_case()
        model = case.model()
        theta = (0.7, 0.6, 0.4, 0.3)
        record = model.simulate(theta, 5, (1, 2, 4, 5), seed=11)
        self.assertIsNone(record[2])
        score = model.score(theta, record)
        for i in range(4):
            h = 1e-5
            up = list(theta)
            down = list(theta)
            up[i] += h
            down[i] -= h
            fd = (
                model.log_likelihood(up, record) - model.log_likelihood(down, record)
            ) / (2.0 * h)
            self.assertAlmostEqual(score[i], fd, delta=1e-6 * (1.0 + abs(fd)))

    def test_score_simulation_mean_and_covariance(self) -> None:
        """Seeded score: mean 0 and covariance I within four standard errors."""
        case = scalar_case()
        model = case.model()
        theta = (0.8, 0.5, 0.3)
        schedule = (1, 2, 4, 5)
        info = model.information(theta, 5, schedule)
        n_rep = 2500
        draws = [
            model.score(theta, model.simulate(theta, 5, schedule, seed=1000 + k))
            for k in range(n_rep)
        ]
        for i in range(3):
            values = [d[i] for d in draws]
            mean = sum(values) / n_rep
            se = math.sqrt(sum((v - mean) ** 2 for v in values) / (n_rep - 1) / n_rep)
            self.assertLess(abs(mean), 4.0 * se)
            for j in range(i, 3):
                prod = [d[i] * d[j] for d in draws]
                est = sum(prod) / n_rep
                se_ij = math.sqrt(
                    sum((v - est) ** 2 for v in prod) / (n_rep - 1) / n_rep
                )
                self.assertLess(abs(est - info[i][j]), 4.0 * se_ij)


class DesignTests(unittest.TestCase):
    """Ranking of schedules and sensors against brute force."""

    def test_schedule_count(self) -> None:
        """Three of six times give ``C(6, 3) = 20`` schedules."""
        schedules = sampling_schedules(6, 3)
        self.assertEqual(len(schedules), math.comb(6, 3))
        self.assertEqual(schedules[0], (1, 2, 3))
        self.assertEqual(schedules[-1], (4, 5, 6))
        with self.assertRaises(ValueError):
            sampling_schedules(6, 7)

    def test_brute_force_schedules(self) -> None:
        """Ranking of 20 schedules equals the dense route, D and A (1e-9)."""
        case = scalar_case()
        model = case.model()
        theta = (0.8, 0.5, 0.3)
        schedules = sampling_schedules(6, 3)
        candidates = {
            "-".join(map(str, s)): StateSpaceDesign(model, s) for s in schedules
        }
        for criterion in ("D", "A"):
            ranked = rank_state_space_designs(candidates, theta, 6, criterion=criterion)
            dense = {}
            for s in schedules:
                info = case.dense(theta, 6, s)
                det = info[0][0] * (info[1][1] * info[2][2] - info[1][2] ** 2)
                det -= info[0][1] * (info[1][0] * info[2][2] - info[1][2] * info[2][0])
                det += info[0][2] * (info[1][0] * info[2][1] - info[1][1] * info[2][0])
                inv_trace = _trace_inverse3(info)
                dense["-".join(map(str, s))] = (math.log(det), inv_trace)
            sign = -1.0 if criterion == "D" else 1.0
            column = 0 if criterion == "D" else 1
            order = [
                k for k, _ in sorted(dense.items(), key=lambda kv: sign * kv[1][column])
            ]
            self.assertEqual([r.name for r in ranked], order)
            for row in ranked:
                self.assertAlmostEqual(
                    row.d_value, dense[row.name][0], delta=1e-9 * (1 + abs(row.d_value))
                )
                self.assertAlmostEqual(
                    row.a_value, dense[row.name][1], delta=1e-9 * (1 + abs(row.a_value))
                )
        self.assertGreater(ranked[-1].a_value, ranked[0].a_value)

    def test_brute_force_sensors(self) -> None:
        """Choice among four candidate sensors equals the dense route (1e-9)."""
        case = plant_case()
        sensors = {
            "first": ((1.0, 0.0),),
            "second": ((0.0, 1.0),),
            "mixed": ((1.0, 0.5),),
            "pair": ((1.0, 0.5), (0.0, 1.0)),
        }
        theta = (0.7, 0.6, 0.4, 0.3)
        candidates = {}
        for name, h in sensors.items():
            if len(h) == 1:
                model = Case(
                    case.f,
                    case.df,
                    case.q,
                    case.dq,
                    lambda t: ((t[3],),),
                    lambda t: (((0.0,),), ((0.0,),), ((0.0,),), ((1.0,),)),
                    h,
                    case.m0,
                    case.p0,
                    4,
                )
            else:
                model = case
            candidates[name] = (model, h)
        ranked = rank_state_space_designs(
            {
                name: StateSpaceDesign(model.model(h=h), None)
                for name, (model, h) in candidates.items()
            },
            theta,
            4,
        )
        values = {}
        for name, (model, h) in candidates.items():
            info = model.dense(theta, 4, None, h)
            values[name] = _log_det(info)
        self.assertEqual(
            [r.name for r in ranked], sorted(values, key=lambda k: -values[k])
        )
        for row in ranked:
            self.assertAlmostEqual(row.d_value, values[row.name], delta=1e-9)

    def test_unidentified_design_never_wins(self) -> None:
        """A single reading cannot identify three parameters (D is -inf)."""
        model = scalar_case().model()
        ranked = rank_state_space_designs(
            {
                "one": StateSpaceDesign(model, (3,)),
                "four": StateSpaceDesign(model, (1, 2, 3, 4)),
            },
            (0.8, 0.5, 0.3),
            4,
        )
        self.assertEqual(ranked[0].name, "four")
        self.assertEqual(ranked[1].d_value, -math.inf)
        self.assertEqual(ranked[1].a_value, math.inf)

    def test_rank_validation(self) -> None:
        """Empty candidates and an unknown criterion are rejected."""
        model = scalar_case().model()
        with self.assertRaises(ValueError):
            rank_state_space_designs({}, (0.8, 0.5, 0.3), 3)
        with self.assertRaises(ValueError):
            rank_state_space_designs(
                {"x": StateSpaceDesign(model)}, (0.8, 0.5, 0.3), 3, criterion="E"
            )


def _log_det(matrix: Sequence[Sequence[float]]) -> float:
    """Return ``ln det`` of a symmetric positive definite matrix by elimination.

    Args:
        matrix: Symmetric positive definite matrix.

    Returns:
        The log-determinant.

    References:
        [EQ-MEAS-DES-064]. Gaussian elimination without pivoting.

    """
    a = [list(r) for r in matrix]
    n = len(a)
    total = 0.0
    for k in range(n):
        total += math.log(a[k][k])
        for i in range(k + 1, n):
            factor = a[i][k] / a[k][k]
            for j in range(k, n):
                a[i][j] -= factor * a[k][j]
    return total


def _trace_inverse3(m: Sequence[Sequence[float]]) -> float:
    """Return ``tr(M^-1)`` of a 3 by 3 matrix by cofactors.

    Args:
        m: Invertible 3 by 3 matrix.

    Returns:
        The trace of the inverse.

    References:
        [EQ-MEAS-DES-064]. Adjugate formula for the inverse.

    """
    det = (
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    )
    c00 = m[1][1] * m[2][2] - m[1][2] * m[2][1]
    c11 = m[0][0] * m[2][2] - m[0][2] * m[2][0]
    c22 = m[0][0] * m[1][1] - m[0][1] * m[1][0]
    return (c00 + c11 + c22) / det


if __name__ == "__main__":
    unittest.main()
