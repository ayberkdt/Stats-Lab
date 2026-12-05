"""Tests for prediction-error identification of innovations-form state spaces.

No roadmap fixture prints a number for this model class, so every expected
value is one of four things: a hand-written layout or recursion, an analytic
identity recomputed here by an independent route (the impulse responses of
the ARMAX transfer functions, a dense determinant, the Faddeev-LeVerrier
characteristic polynomial and Markov parameters of a random system, the ARMAX
recursions of ``box_jenkins`` and of this file, a state-space filter for the
sensitivities, central finite differences, a dense inverse), an independent
minimization of the ARMAX(1, 1, 1) criterion with finite-difference Jacobians,
or a seeded simulation within Monte Carlo standard errors. Every simulator is
written here, independently of the module under test. Nothing claims
consistency or a rate of convergence.

Oracle names (no roadmap fixture exists, so none carries the ``FX-`` prefix):
``layout`` (canonical matrices), ``armax-map`` (impulse responses),
``identifiability`` (random system), ``armax-recursion`` (prediction errors),
``innovations`` (exact recovery), ``sensitivities`` (state filter and central
differences), ``n1-armax`` (check 1), ``stationarity`` (dense covariance),
``wald-study`` (check 2), ``selection-study`` (check 3) and ``refusals``
(check 4 and integer validation).
"""

from __future__ import annotations

import cmath
import math
import random
import unittest
from collections.abc import Sequence

from uncertis.measurement import (
    StateSpaceFit,
    armax_to_state_space,
    box_jenkins_prediction_errors,
    canonical_state_space,
    select_state_space_order,
    state_space_fit,
    state_space_prediction_errors,
    state_space_predictor_stable,
    state_space_sensitivities,
    state_space_to_armax,
)
from uncertis.numerics.linalg import determinant, inverse_spd, solve_spd

# True second-order model of the studies: a, B, polynomial c = a + K.
A2 = [-1.2, 0.52]
B2 = [1.0, 0.5]
C2 = [-0.5, 0.2]
K2 = [c - a for a, c in zip(A2, C2, strict=True)]
NOISE = 0.5


def simulate_ss(
    a: Sequence[float],
    b: Sequence[float],
    k: Sequence[float],
    d: float,
    u: Sequence[float],
    e: Sequence[float],
) -> list[float]:
    """Return ``y`` from ``x+ = A x + B u + K e``, ``y = x_1 + D u + e``.

    The dense matrices are written out here, independently of the module
    under test.

    Args:
        a: ``a_1 .. a_n``.
        b: ``B_1 .. B_n``.
        k: ``K_1 .. K_n``.
        d: Feedthrough.
        u: Input samples.
        e: Innovations.

    Returns:
        The output samples from the zero state.

    References:
        [EQ-MEAS-SIG-150]. No mathematical equation is evaluated.

    """
    n = len(a)
    amat = [
        [-a[i] if j == 0 else (1.0 if j == i + 1 else 0.0) for j in range(n)]
        for i in range(n)
    ]
    x = [0.0] * n
    y = []
    for uk, ek in zip(u, e, strict=True):
        y.append(x[0] + d * uk + ek)
        x = [
            math.fsum(amat[i][j] * x[j] for j in range(n)) + b[i] * uk + k[i] * ek
            for i in range(n)
        ]
    return y


def draw(seed: int, n: int, noise: float) -> tuple[list[float], list[float]]:
    """Return a seeded Gaussian input and innovation sequence.

    Args:
        seed: Seed of the generator.
        n: Number of samples.
        noise: Standard deviation of the innovations.

    Returns:
        ``(u, e)``.

    References:
        [EQ-MEAS-SIG-151]. No mathematical equation is evaluated.

    """
    rng = random.Random(seed)
    u = [rng.gauss(0.0, 1.0) for _ in range(n)]
    e = [rng.gauss(0.0, noise) for _ in range(n)]
    return u, e


def record(seed: int, n: int = 400) -> tuple[list[float], list[float], list[float]]:
    """Return ``(y, u, e)`` of the second-order study model.

    Args:
        seed: Seed of the generator.
        n: Number of samples.

    Returns:
        The output, the input and the innovations.

    References:
        [EQ-MEAS-SIG-151]. No mathematical equation is evaluated.

    """
    u, e = draw(seed, n, NOISE)
    return simulate_ss(A2, B2, K2, 0.0, u, e), u, e


def armax_errors(
    y: Sequence[float],
    u: Sequence[float],
    a: Sequence[float],
    b: Sequence[float],
    c: Sequence[float],
    delay: int,
) -> list[float]:
    """Return ARMAX prediction errors with every earlier sample zero.

    ``e_t = y_t + sum a_i y_(t-i) - sum b_j u_(t-delay-j) - sum c_i e_(t-i)``
    with ``b_1`` at ``q^-delay``.

    Args:
        y: Output samples.
        u: Input samples.
        a: ``a_1 .. a_na``.
        b: ``b_1 .. b_nb``.
        c: ``c_1 .. c_nc``.
        delay: Input delay.

    Returns:
        The prediction errors.

    References:
        [EQ-MEAS-SIG-050]. No mathematical equation is evaluated.

    """
    errors: list[float] = []
    for t in range(len(y)):
        value = y[t]
        for i, ai in enumerate(a, start=1):
            if t - i >= 0:
                value += ai * y[t - i]
        for j, bj in enumerate(b):
            if t - delay - j >= 0:
                value -= bj * u[t - delay - j]
        for i, ci in enumerate(c, start=1):
            if t - i >= 0:
                value -= ci * errors[t - i]
        errors.append(value)
    return errors


def state_filter_rows(
    y: Sequence[float],
    u: Sequence[float],
    a: Sequence[float],
    b: Sequence[float],
    k: Sequence[float],
    d: float,
) -> list[list[float]]:
    """Return ``d e_t / d (a, B, K, D)`` by differentiating the state predictor.

    A first derivation, independent of the scalar filters of the module:
    ``s_(t+1) = F s_t + r`` with ``F = A - K C``, the source ``r`` equal to
    ``-x_1 e_j`` for ``a_j``, ``u e_j`` for ``B_j``, ``e_t e_j`` for ``K_j``
    and ``-u K`` for ``D``, and ``d e / d theta = -s_1`` (``-u`` more for
    ``D``).

    Args:
        y: Output samples.
        u: Input samples.
        a: ``a_1 .. a_n``.
        b: ``B_1 .. B_n``.
        k: ``K_1 .. K_n``.
        d: Feedthrough.

    Returns:
        One row per sample, ``3 n + 1`` columns.

    References:
        [EQ-MEAS-SIG-152]. No mathematical equation is evaluated.

    """
    n = len(a)
    p = 3 * n + 1
    x = [0.0] * n
    s = [[0.0] * n for _ in range(p)]
    rows = []
    for yk, uk in zip(y, u, strict=True):
        e = yk - x[0] - d * uk
        rows.append([-s[j][0] - (uk if j == 3 * n else 0.0) for j in range(p)])
        news = []
        for j in range(p):
            v = [
                -(a[i] + k[i]) * s[j][0] + (s[j][i + 1] if i + 1 < n else 0.0)
                for i in range(n)
            ]
            if j < n:
                v[j] -= x[0]
            elif j < 2 * n:
                v[j - n] += uk
            elif j < 3 * n:
                v[j - 2 * n] += e
            else:
                for i in range(n):
                    v[i] -= k[i] * uk
            news.append(v)
        s = news
        x = [
            -a[i] * x[0] + (x[i + 1] if i + 1 < n else 0.0) + b[i] * uk + k[i] * e
            for i in range(n)
        ]
    return rows


def sse(errors: Sequence[float], discard: int = 0) -> float:
    """Return ``sum e_t^2`` over ``t >= discard``.

    Args:
        errors: Prediction errors.
        discard: Leading samples left out.

    Returns:
        The sum of squares.

    References:
        [EQ-MEAS-SIG-153]. No mathematical equation is evaluated.

    """
    return math.fsum(v * v for v in errors[discard:])


def relative_score(y: Sequence[float], u: Sequence[float], fit: StateSpaceFit) -> float:
    """Return ``||J^T e|| / (||J|| ||e||)`` of a fit with ``D = 0``.

    ``J`` and ``e`` come from the public sensitivities and prediction errors at
    the fitted parameters over all samples.

    Args:
        y: Output samples.
        u: Input samples.
        fit: A fit without feedthrough.

    Returns:
        The relative score.

    References:
        [EQ-MEAS-SIG-153]. No mathematical equation is evaluated.

    """
    p = 3 * fit.order
    jac = [r[:p] for r in state_space_sensitivities(y, u, fit.a, fit.b, fit.k, 0.0)]
    err = state_space_prediction_errors(y, u, fit.a, fit.b, fit.k, 0.0)
    score = [
        math.fsum(r[j] * v for r, v in zip(jac, err, strict=True)) for j in range(p)
    ]
    jn = math.sqrt(math.fsum(v * v for r in jac for v in r))
    return math.sqrt(math.fsum(v * v for v in score)) / (
        jn * math.sqrt(math.fsum(v * v for v in err))
    )


def matmul(left: list[list[float]], right: list[list[float]]) -> list[list[float]]:
    """Return a dense matrix product.

    Args:
        left: Left factor.
        right: Right factor.

    Returns:
        ``left @ right``.

    References:
        [EQ-MEAS-SIG-150]. No mathematical equation is evaluated.

    """
    return [
        [
            math.fsum(row[m] * right[m][j] for m in range(len(right)))
            for j in range(len(right[0]))
        ]
        for row in left
    ]


def series_ratio(num: Sequence[float], a: Sequence[float], count: int) -> list[float]:
    """Return the first ``count`` coefficients of ``num(q) / A(q)``.

    Args:
        num: Coefficients of ``q^0 .. q^-m``.
        a: ``a_1 .. a_n`` of ``A = 1 + sum a_i q^-i``.
        count: Number of coefficients.

    Returns:
        The power series in ``q^-1``.

    References:
        [EQ-MEAS-SIG-150]. No mathematical equation is evaluated.

    """
    out: list[float] = []
    for t in range(count):
        value = num[t] if t < len(num) else 0.0
        for i, ai in enumerate(a, start=1):
            if t - i >= 0:
                value -= ai * out[t - i]
        out.append(value)
    return out


class CanonicalFormTests(unittest.TestCase):
    """The layout, the ARMAX map and the identifiability construction."""

    def test_layout_and_predictor_polynomial(self) -> None:
        """Oracle ``layout``: hand matrices and ``det(zI - (A - K C))``.

        For ``n = 3`` the matrices equal the hand-written ones exactly, and the
        determinant of ``z I - (A - K C)``, from the dense LU of the library,
        equals ``z^3 + c_1 z^2 + c_2 z + c_3`` with ``c = a + K`` at relative
        ``1e-12`` for six values of ``z``. For ``n = 2`` the stability decision
        equals the one from the roots of the quadratic (``cmath``) on 400
        seeded coefficient pairs, none of them closer than ``1e-6`` to the
        boundary.

        References:
            [EQ-MEAS-SIG-150]. No mathematical equation is evaluated.

        """
        a, b, k = [0.3, -0.2, 0.1], [1.0, 2.0, 3.0], [0.5, 0.4, -0.3]
        amat, bvec, kvec, cvec, feed = canonical_state_space(a, b, k, 0.25)
        self.assertEqual(amat, ((-0.3, 1.0, 0.0), (0.2, 0.0, 1.0), (-0.1, 0.0, 0.0)))
        self.assertEqual(
            (bvec, kvec, cvec, feed),
            ((1.0, 2.0, 3.0), (0.5, 0.4, -0.3), (1.0, 0.0, 0.0), 0.25),
        )
        c = [x + y for x, y in zip(a, k, strict=True)]
        for z in (-1.7, -0.4, 0.3, 0.9, 1.5, 2.2):
            f = [
                [
                    (z if i == j else 0.0) - (amat[i][j] - kvec[i] * cvec[j])
                    for j in range(3)
                ]
                for i in range(3)
            ]
            want = z**3 + c[0] * z**2 + c[1] * z + c[2]
            self.assertLessEqual(
                abs(determinant(f) - want), 1e-12 * max(1.0, abs(want))
            )
        rng = random.Random(5)
        checked = 0
        while checked < 400:
            c1, c2 = rng.uniform(-2.5, 2.5), rng.uniform(-1.5, 1.5)
            roots = [(-c1 + s * cmath.sqrt(c1 * c1 - 4.0 * c2)) / 2.0 for s in (1, -1)]
            radius = max(abs(r) for r in roots)
            if abs(radius - 1.0) < 1e-6:
                continue
            self.assertEqual(
                state_space_predictor_stable([0.0, 0.0], [c1, c2]), radius < 1.0
            )
            checked += 1

    def test_armax_map_impulse_responses(self) -> None:
        """Oracle ``armax-map``: ``C A^(i-1) B`` against ``b(q) / a(q)``.

        For ``n = 2`` and ``n = 3``, with ``D = 0`` and ``D != 0``, the impulse
        response of the state space (``D``, then ``C A^(i-1) B``) equals the
        power series of ``Bn(q) / A(q)`` from ``state_space_to_armax``, and the
        noise response (1, then ``C A^(i-1) K``) equals the series of ``Cn / A``,
        both at absolute ``1e-12`` for 14 lags; ``armax_to_state_space`` is the
        inverse to ``1e-14``.

        References:
            [EQ-MEAS-SIG-150]. No mathematical equation is evaluated.

        """
        cases = [
            ([-1.2, 0.52], [1.0, 0.5], [0.7, -0.32], 0.0),
            ([-1.2, 0.52], [1.0, 0.5], [0.7, -0.32], 0.7),
            ([-0.5, 0.3, -0.1], [0.4, -1.0, 0.8], [0.2, 0.1, -0.05], 0.0),
            ([-0.5, 0.3, -0.1], [0.4, -1.0, 0.8], [0.2, 0.1, -0.05], -1.3),
        ]
        for a, b, k, d in cases:
            n = len(a)
            amat, bvec, kvec, cvec, feed = canonical_state_space(a, b, k, d)
            am = [list(r) for r in amat]
            state_b = [[v] for v in bvec]
            state_k = [[v] for v in kvec]
            h = [feed]
            m = [1.0]
            power = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
            for _ in range(13):
                h.append(matmul([list(cvec)], matmul(power, state_b))[0][0])
                m.append(matmul([list(cvec)], matmul(power, state_k))[0][0])
                power = matmul(am, power)
            av, numerator, cv, delay = state_space_to_armax(a, b, k, d)
            num = ([0.0] if delay == 1 else []) + list(numerator)
            hh = series_ratio(num, av, 14)
            mm = series_ratio([1.0, *cv], av, 14)
            for got, want in zip(h, hh, strict=True):
                self.assertLessEqual(abs(got - want), 1e-12)
            for got, want in zip(m, mm, strict=True):
                self.assertLessEqual(abs(got - want), 1e-12)
            back = armax_to_state_space(av, numerator, cv, delay)
            for got, want in zip(
                (*back[0], *back[1], *back[2], back[3]), (*a, *b, *k, d), strict=True
            ):
                self.assertLessEqual(abs(got - want), 1e-14)

    def test_identifiability_random_system(self) -> None:
        """Oracle ``identifiability``: any observable system has a canonical form.

        A seeded random 3 x 3 system ``(A', B', K', C')`` (observability
        determinant checked to be non-zero) has the characteristic polynomial
        ``a`` by the Faddeev-LeVerrier recursion; the canonical ``B_i =
        sum_(j < i) a_j h_(i-j)`` from its Markov parameters ``h_i = C' A'^(i-1)
        B'`` makes the convolution ``a * h`` vanish for ``i = 4 .. 8`` (1e-10),
        and the canonical model has the same Markov parameters for 10 lags
        (relative 1e-9); likewise for ``K``. This checks one random system, it
        is not a proof.

        References:
            [EQ-MEAS-SIG-150]. No mathematical equation is evaluated.

        """
        rng = random.Random(21)
        n = 3
        amat = [[rng.uniform(-0.5, 0.5) for _ in range(n)] for _ in range(n)]
        cvec = [[rng.uniform(-1, 1) for _ in range(n)]]
        bvec = [[rng.uniform(-1, 1)] for _ in range(n)]
        kvec = [[rng.uniform(-1, 1)] for _ in range(n)]
        obs = []
        row = cvec
        for _ in range(n):
            obs.append(row[0])
            row = matmul(row, amat)
        self.assertGreater(abs(determinant(obs)), 1e-3)
        # Faddeev-LeVerrier: p_0 = 1, p_k = -tr(A M_k) / k, M_(k+1) = A M_k + p_k I.
        coef = [1.0]
        mk = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
        for step in range(1, n + 1):
            am = matmul(amat, mk)
            pk = -math.fsum(am[i][i] for i in range(n)) / step
            coef.append(pk)
            mk = [
                [am[i][j] + (pk if i == j else 0.0) for j in range(n)] for i in range(n)
            ]
        a = coef[1:]

        def markov(vec: list[list[float]], count: int) -> list[float]:
            """Return ``C' A'^(i-1) vec`` for ``i = 1 .. count``.

            Args:
                vec: A column vector.
                count: Number of Markov parameters.

            Returns:
                The parameters.

            References:
                [EQ-MEAS-SIG-150]. No mathematical equation is evaluated.

            """
            out, power = (
                [],
                [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)],
            )
            for _ in range(count):
                out.append(matmul(cvec, matmul(power, vec))[0][0])
                power = matmul(amat, power)
            return out

        canonical = []
        for vec in (bvec, kvec):
            h = markov(vec, 2 * n + 4)
            conv = [
                h[i - 1]
                + math.fsum(a[j - 1] * h[i - j - 1] for j in range(1, i) if j <= n)
                for i in range(1, len(h) + 1)
            ]
            for beyond in conv[n:]:
                self.assertLessEqual(abs(beyond), 1e-10)
            canonical.append(conv[:n])
        am, ak = canonical
        amat_c, bvec_c, kvec_c, cvec_c, _ = canonical_state_space(a, am, ak)
        for vec_c, vec in ((bvec_c, bvec), (kvec_c, kvec)):
            want = markov(vec, 10)
            power = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
            ac = [list(r) for r in amat_c]
            for i in range(10):
                got = matmul([list(cvec_c)], matmul(power, [[v] for v in vec_c]))[0][0]
                self.assertLessEqual(abs(got - want[i]), 1e-9 * max(1.0, abs(want[i])))
                power = matmul(ac, power)


class PredictionErrorTests(unittest.TestCase):
    """Prediction errors and sensitivities against independent routes."""

    def test_errors_equal_armax_recursions(self) -> None:
        """Oracle ``armax-recursion``: errors equal two ARMAX recursions.

        For ``n = 1, 2, 3`` with ``D = 0`` and ``D != 0`` and arbitrary stable
        parameters on 150 seeded samples (an arbitrary ``y``, not generated by
        the model), the prediction errors equal the ARMAX recursion written in
        this file, ``box_jenkins_prediction_errors`` with ``F = D = A`` and
        the ARMAX parameters of the map, and a dense-matrix predictor
        ``x+ = (A - K C) x + (B - K D) u + K y`` built from
        ``canonical_state_space``, all at relative ``1e-12``.

        References:
            [EQ-MEAS-SIG-151]. No mathematical equation is evaluated.

        """
        rng = random.Random(31)
        y = [rng.gauss(0.0, 1.0) for _ in range(150)]
        u = [rng.gauss(0.0, 1.0) for _ in range(150)]
        cases = [
            ([-0.7], [1.0], [0.3], 0.0),
            ([-0.7], [1.0], [0.3], 0.5),
            ([-1.2, 0.52], [1.0, 0.5], [0.7, -0.32], 0.0),
            ([-1.2, 0.52], [1.0, 0.5], [0.7, -0.32], -0.4),
            ([-0.5, 0.3, -0.1], [0.4, -1.0, 0.8], [0.2, 0.1, -0.05], 0.0),
            ([-0.5, 0.3, -0.1], [0.4, -1.0, 0.8], [0.2, 0.1, -0.05], 1.1),
        ]
        for a, b, k, d in cases:
            n = len(a)
            got = state_space_prediction_errors(y, u, a, b, k, d)
            av, numerator, cv, delay = state_space_to_armax(a, b, k, d)
            want1 = armax_errors(y, u, av, numerator, cv, delay)
            want2 = box_jenkins_prediction_errors(y, u, numerator, av, cv, av, delay)
            amat, bvec, kvec, cvec, feed = canonical_state_space(a, b, k, d)
            f = [[amat[i][j] - kvec[i] * cvec[j] for j in range(n)] for i in range(n)]
            g = [bvec[i] - kvec[i] * feed for i in range(n)]
            x = [0.0] * n
            want3 = []
            for yk, uk in zip(y, u, strict=True):
                want3.append(yk - x[0] - feed * uk)
                x = [
                    math.fsum(f[i][j] * x[j] for j in range(n))
                    + g[i] * uk
                    + kvec[i] * yk
                    for i in range(n)
                ]
            for want in (want1, want2, want3):
                scale = max(abs(v) for v in want)
                for g1, w1 in zip(got, want, strict=True):
                    self.assertLessEqual(abs(g1 - w1), 1e-12 * scale)

    def test_true_parameters_return_the_innovations(self) -> None:
        """Oracle ``innovations``: the generating innovations are recovered.

        300 samples generated from rest by the dense simulator of this file
        for ``n = 2`` with ``D = 0.7``: the errors at the true parameters
        equal the generating innovations at absolute ``1e-12``.

        References:
            [EQ-MEAS-SIG-151]. No mathematical equation is evaluated.

        """
        u, e = draw(7, 300, 0.5)
        y = simulate_ss(A2, B2, K2, 0.7, u, e)
        got = state_space_prediction_errors(y, u, A2, B2, K2, 0.7)
        self.assertLessEqual(
            max(abs(g - w) for g, w in zip(got, e, strict=True)), 1e-12
        )

    def test_sensitivities_state_filter_and_central_differences(self) -> None:
        """Oracle ``sensitivities``: scalar filters equal the state derivation.

        At a point away from the truth, ``n = 2`` (7 columns with ``D``) and
        ``n = 3`` (10 columns) on 120 samples of an arbitrary record: the
        Jacobian of the module equals (i) the state-space derivation of this
        file at relative ``1e-11`` of the largest entry and (ii) central
        differences of the prediction errors of step ``1e-6`` at relative
        ``1e-7`` of the largest entry.

        References:
            [EQ-MEAS-SIG-152]. No mathematical equation is evaluated.

        """
        rng = random.Random(33)
        y = [rng.gauss(0.0, 1.0) for _ in range(120)]
        u = [rng.gauss(0.0, 1.0) for _ in range(120)]
        cases = [
            ([-0.9, 0.3], [0.8, -0.4], [0.5, 0.1], 0.35),
            ([-0.5, 0.3, -0.1], [0.4, -1.0, 0.8], [0.2, 0.1, -0.05], -0.6),
        ]
        for a, b, k, d in cases:
            n = len(a)
            jac = state_space_sensitivities(y, u, a, b, k, d)
            self.assertEqual(len(jac), 120)
            self.assertEqual(len(jac[0]), 3 * n + 1)
            theta = [*a, *b, *k, d]
            scale = max(abs(v) for row in jac for v in row)
            ref = state_filter_rows(y, u, a, b, k, d)
            for r1, r2 in zip(jac, ref, strict=True):
                for v1, v2 in zip(r1, r2, strict=True):
                    self.assertLessEqual(abs(v1 - v2), 1e-11 * scale)
            h = 1e-6
            for j in range(3 * n + 1):
                up, down = list(theta), list(theta)
                up[j] += h
                down[j] -= h
                eu = state_space_prediction_errors(
                    y, u, up[:n], up[n : 2 * n], up[2 * n : 3 * n], up[3 * n]
                )
                ed = state_space_prediction_errors(
                    y, u, down[:n], down[n : 2 * n], down[2 * n : 3 * n], down[3 * n]
                )
                for t in range(120):
                    fd = (eu[t] - ed[t]) / (2.0 * h)
                    self.assertLessEqual(abs(fd - jac[t][j]), 1e-7 * scale)


class FitTests(unittest.TestCase):
    """The Gauss-Newton fit against independent routes."""

    def test_n1_equals_armax_minimization(self) -> None:
        """Oracle ``n1-armax`` (check 1): ``n = 1``, ``D = 0`` is ARMAX(1, 1, 1).

        On a record of 300 samples generated with ``a = -0.7``, ``B = 1``,
        ``K = 0.4`` (so ``c = -0.3``) the state-space fit is compared with an
        independent minimization of the ARMAX(1, 1, 1) criterion over
        ``(a, b, c)`` (the map ``b = B``, ``c = a + K``, delay 1): plain
        Gauss-Newton written here with central-difference Jacobians of the
        ARMAX recursion of this file and the normal equations solved by
        ``solve_spd``, started elsewhere. Required: the mapped estimates agree
        within ``1e-6``, the sums of squares within relative ``1e-9``, the
        fitted one-step predictions ``y - e`` within ``1e-6``, the errors of the
        state-space fit equal ``box_jenkins_prediction_errors`` with ``F = D =
        A`` at the fitted parameters to ``1e-12``, and the mapped covariance
        ``M Cov M^T`` equals ``s^2 (J^T J)^-1`` of the ARMAX Jacobian by central
        differences to relative ``1e-5``. The extended-least-squares
        ``armax_fit`` is a different estimator and is not compared.

        References:
            [EQ-MEAS-SIG-150], [EQ-MEAS-SIG-153]. No mathematical equation is
            evaluated.

        """
        u, e = draw(11, 300, 0.5)
        y = simulate_ss([-0.7], [1.0], [0.4], 0.0, u, e)
        fit = state_space_fit(y, u, 1)
        self.assertTrue(fit.predictor_stable)
        self.assertLessEqual(fit.last_change, 1e-10)

        def crit(theta: Sequence[float]) -> list[float]:
            """Return the ARMAX(1, 1, 1) prediction errors at ``(a, b, c)``.

            Args:
                theta: ``(a, b, c)``.

            Returns:
                The errors.

            References:
                [EQ-MEAS-SIG-050]. No mathematical equation is evaluated.

            """
            return armax_errors(y, u, [theta[0]], [theta[1]], [theta[2]], 1)

        def jac(theta: Sequence[float]) -> list[list[float]]:
            """Return the central-difference Jacobian of ``crit``.

            Args:
                theta: ``(a, b, c)``.

            Returns:
                One row per sample.

            References:
                [EQ-MEAS-SIG-050]. No mathematical equation is evaluated.

            """
            cols = []
            for j in range(3):
                up, down = list(theta), list(theta)
                up[j] += 1e-6
                down[j] -= 1e-6
                cols.append(
                    [(p - q) / 2e-6 for p, q in zip(crit(up), crit(down), strict=True)]
                )
            return [[col[t] for col in cols] for t in range(len(y))]

        theta = [-0.2, 0.5, 0.0]
        for _ in range(60):
            rows = jac(theta)
            err = crit(theta)
            gram = [
                [math.fsum(r[i] * r[j] for r in rows) for j in range(3)]
                for i in range(3)
            ]
            rhs = [
                -math.fsum(r[i] * v for r, v in zip(rows, err, strict=True))
                for i in range(3)
            ]
            step = solve_spd(tuple(tuple(r) for r in gram), tuple(rhs))
            theta = [x + dx for x, dx in zip(theta, step, strict=True)]
            if max(abs(dx) for dx in step) < 1e-11:
                break
        else:
            self.fail("the independent minimization did not converge")
        a_ss, b_ss, c_ss, delay = state_space_to_armax(fit.a, fit.b, fit.k, fit.d)
        self.assertEqual(delay, 1)
        mapped = [a_ss[0], b_ss[0], c_ss[0]]
        for got, want in zip(mapped, theta, strict=True):
            self.assertLessEqual(abs(got - want), 1e-6)
        want_err = crit(theta)
        self.assertLessEqual(
            abs(sse(fit.residuals) - sse(want_err)), 1e-9 * sse(want_err)
        )
        for got, want in zip(fit.residuals, want_err, strict=True):
            self.assertLessEqual(abs(got - want), 1e-6)
        bj = box_jenkins_prediction_errors(
            y, u, [b_ss[0]], [a_ss[0]], [c_ss[0]], [a_ss[0]], 1
        )
        for got, want in zip(fit.residuals, bj, strict=True):
            self.assertLessEqual(abs(got - want), 1e-12)
        # mapped covariance: phi = (a, b, c) = M theta, theta = (a, B, K).
        m = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 1.0]]
        cov = [list(r) for r in fit.covariance]
        mapped_cov = matmul(
            matmul(m, cov), [[m[j][i] for j in range(3)] for i in range(3)]
        )
        rows = jac(mapped)
        s2 = sse(crit(mapped)) / (len(y) - 3)
        dense = inverse_spd(
            tuple(
                tuple(math.fsum(r[i] * r[j] for r in rows) for j in range(3))
                for i in range(3)
            )
        )
        for i in range(3):
            for j in range(3):
                want_c = s2 * dense[i][j]
                self.assertLessEqual(
                    abs(mapped_cov[i][j] - want_c), 1e-5 * abs(want_c) + 1e-12
                )

    def test_stationarity_and_dense_covariance(self) -> None:
        """Oracle ``stationarity``: score, local minimum, dense covariance.

        ``n = 2`` on one record of 400 samples: ``J^T e`` at the estimate is
        below ``1e-8`` of ``||J|| ||e||`` (``J`` from
        ``state_space_sensitivities`` at the fitted parameters), the criterion
        is larger at every one of the 12 coordinate displacements of ``1e-3``,
        the covariance equals ``s^2`` times a dense inverse of ``J^T J`` at
        relative ``1e-12`` and ``s^2 = SSE / (400 - 6)``, and the default start
        has ``K = -a`` (``c = 0``, a nilpotent predictor).

        References:
            [EQ-MEAS-SIG-153]. No mathematical equation is evaluated.

        """
        y, u, _ = record(101)
        fit = state_space_fit(y, u, 2)
        self.assertEqual(fit.n_rows, 400)
        self.assertEqual(fit.dof, 394)
        self.assertEqual(len(fit.residuals), 400)
        self.assertEqual(fit.names, ("a1", "a2", "B1", "B2", "K1", "K2"))
        self.assertEqual(fit.start[4:6], tuple(-v for v in fit.start[0:2]))
        self.assertTrue(fit.a_stable)
        jac = [
            row[:6] for row in state_space_sensitivities(y, u, fit.a, fit.b, fit.k, 0.0)
        ]
        err = state_space_prediction_errors(y, u, fit.a, fit.b, fit.k, 0.0)
        for got, want in zip(err, fit.residuals, strict=True):
            self.assertEqual(got, want)
        score = [
            math.fsum(r[j] * v for r, v in zip(jac, err, strict=True)) for j in range(6)
        ]
        jn = math.sqrt(math.fsum(v * v for r in jac for v in r))
        en = math.sqrt(math.fsum(v * v for v in err))
        self.assertLessEqual(max(abs(s) for s in score), 1e-8 * jn * en)
        base = sse(err)
        theta = list(fit.theta)
        for j in range(6):
            for sign in (1.0, -1.0):
                moved = list(theta)
                moved[j] += sign * 1e-3
                cand = state_space_prediction_errors(
                    y, u, moved[:2], moved[2:4], moved[4:6], 0.0
                )
                self.assertGreater(sse(cand), base)
        gram = tuple(
            tuple(math.fsum(r[i] * r[j] for r in jac) for j in range(6))
            for i in range(6)
        )
        dense = inverse_spd(gram)
        s2 = base / 394.0
        self.assertLessEqual(abs(fit.residual_variance - s2), 1e-14 * s2)
        for i in range(6):
            for j in range(6):
                want = s2 * dense[i][j]
                self.assertLessEqual(
                    abs(fit.covariance[i][j] - want), 1e-12 * abs(want) + 1e-15
                )

    def test_feedthrough_and_discard(self) -> None:
        """Oracle ``stationarity`` with ``D``: seven parameters, a discard.

        ``n = 2`` with ``D = 0.7`` on 400 samples: the seven estimates lie
        within 4 reported standard errors of the truth; with ``discard = 10``
        the criterion uses 390 samples, ``J^T e`` over those samples is below
        ``1e-8`` of ``||J|| ||e||`` and the covariance has the 390 - 7 degrees of
        freedom.

        References:
            [EQ-MEAS-SIG-153]. No mathematical equation is evaluated.

        """
        u, e = draw(13, 400, NOISE)
        y = simulate_ss(A2, B2, K2, 0.7, u, e)
        fit = state_space_fit(y, u, 2, feedthrough=True, discard=10)
        truth = [*A2, *B2, *K2, 0.7]
        self.assertEqual(len(fit.theta), 7)
        self.assertEqual(fit.names[-1], "D")
        self.assertEqual((fit.n_rows, fit.dof, len(fit.residuals)), (390, 383, 390))
        for got, want, se in zip(fit.theta, truth, fit.standard_errors, strict=True):
            self.assertLessEqual(abs(got - want), 4.0 * se)
        jac = state_space_sensitivities(y, u, fit.a, fit.b, fit.k, fit.d)[10:]
        err = state_space_prediction_errors(y, u, fit.a, fit.b, fit.k, fit.d)[10:]
        score = [
            math.fsum(r[j] * v for r, v in zip(jac, err, strict=True)) for j in range(7)
        ]
        jn = math.sqrt(math.fsum(v * v for r in jac for v in r))
        en = math.sqrt(math.fsum(v * v for v in err))
        self.assertLessEqual(max(abs(s) for s in score), 1e-8 * jn * en)
        self.assertEqual(len(fit.intervals(0.9)), 7)
        mats = fit.matrices()
        self.assertEqual(mats[4], fit.d)

    def test_refusals(self) -> None:
        """Oracle ``refusals`` (check 4 and integer validation).

        An unstable predictor (``c = a + K`` with a root of modulus 1.5, found
        independently as ``z = 1.5`` for ``z + c_1 = 0``) is refused by the
        prediction errors, the sensitivities and a fit started from it, and a
        marginal root of modulus one is refused too; the orders, ``discard``,
        ``max_iter`` and the tolerance are refused when a bool, a non-integer,
        negative or not finite; the lengths and a short record are refused; a
        zero input (rank deficient ARX start) is refused; one iteration does
        not converge and is refused.

        References:
            [EQ-MEAS-SIG-151], [EQ-MEAS-SIG-153]. No mathematical equation is
            evaluated.

        """
        y, u, _ = record(5, 120)
        # n = 1, c_1 = a_1 + K_1 = -1.5: the predictor pole is z = 1.5.
        a1, k_unstable = [-0.7], [-0.8]
        self.assertFalse(state_space_predictor_stable(a1, k_unstable))
        self.assertAlmostEqual(a1[0] + k_unstable[0], -1.5)
        with self.assertRaises(ValueError):
            state_space_prediction_errors(y, u, a1, [1.0], k_unstable)
        with self.assertRaises(ValueError):
            state_space_sensitivities(y, u, a1, [1.0], k_unstable)
        with self.assertRaises(ValueError):
            state_space_fit(y, u, 1, initial=[-0.7, 1.0, -0.8])
        # marginal: c_1 = -1 puts the pole on the unit circle.
        self.assertFalse(state_space_predictor_stable([-0.5], [-0.5]))
        with self.assertRaises(ValueError):
            state_space_fit(y, u, 1, initial=[-0.5, 1.0, -0.5])
        # the same start made stable is accepted and the fit returns a stable predictor.
        ok = state_space_fit(y, u, 1, initial=[-0.7, 1.0, 0.4])
        self.assertTrue(ok.predictor_stable)
        self.assertTrue(state_space_predictor_stable(ok.a, ok.k))
        bad_counts: list[object] = [True, 1.5, -1, "2", None]
        for bad in bad_counts:
            with self.assertRaises(ValueError):
                state_space_fit(y, u, bad)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                state_space_fit(y, u, 1, discard=bad if bad is not None else -1)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                state_space_fit(y, u, 1, max_iter=bad if bad is not None else 0)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                select_state_space_order(y, u, bad)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                select_state_space_order(y, u, 2, n_min=bad)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                select_state_space_order(
                    y, u, 2, discard=bad if bad is not None else -1
                )  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            state_space_fit(y, u, 0)
        with self.assertRaises(ValueError):
            state_space_fit(y, u, 1, max_iter=0)
        for tol in (0.0, -1e-3, math.inf, math.nan):
            with self.assertRaises(ValueError):
                state_space_fit(y, u, 1, tolerance=tol)
        with self.assertRaises(ValueError):
            state_space_fit(y, u, 1, feedthrough=1)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            state_space_fit(y, u[:-1], 1)
        with self.assertRaises(ValueError):
            state_space_fit([*y[:5], math.nan, *y[6:]], u, 1)
        with self.assertRaises(ValueError):
            state_space_fit(y[:6], u[:6], 2)
        with self.assertRaises(ValueError):
            state_space_fit(y, u, 1, initial=[0.0, 0.0])
        with self.assertRaises(ValueError):
            state_space_fit(y, [0.0] * len(y), 1)
        with self.assertRaises(ValueError):
            state_space_fit(y, u, 2, max_iter=1)
        with self.assertRaises(ValueError):
            state_space_prediction_errors(y, u, [-0.7], [1.0, 2.0], [0.4])
        with self.assertRaises(ValueError):
            state_space_prediction_errors(y, u, [], [], [])
        with self.assertRaises(ValueError):
            canonical_state_space([0.1], [0.1, 0.2], [0.1])
        with self.assertRaises(ValueError):
            armax_to_state_space([0.1], [0.1], [0.1], 2)
        with self.assertRaises(ValueError):
            armax_to_state_space([0.1], [0.1, 0.2], [0.1], 1)
        with self.assertRaises(ValueError):
            armax_to_state_space([0.1], [0.1], [0.1], 0)
        with self.assertRaises(ValueError):
            state_space_predictor_stable([0.1], [0.1, 0.2])


class StudyTests(unittest.TestCase):
    """Seeded studies of the second-order model (``D = 0``, 400 samples)."""

    def test_wald_study_second_order(self) -> None:
        """Oracle ``wald-study`` (check 2): 40 records of 400 samples.

        Truth ``a = (-1.2, 0.52)``, ``B = (1, 0.5)``, ``K = (0.7, -0.32)``
        (``c = (-0.5, 0.2)``), white input of variance 1, innovation standard
        deviation 0.5, seeds ``100 .. 139``, ``tolerance = 1e-7``. Required: no
        fit refused; at least 38 of the 40 records have all six estimates
        within 4 reported standard errors of the truth; the 95 % Student-t
        intervals of each parameter cover at least ``0.95`` minus four Monte
        Carlo errors ``sqrt(0.95 * 0.05 / 40)`` (a lower check only: the upper
        side ``0.95 + 0.138`` exceeds 1 and cannot fail, so over-coverage is
        caught by the spread ratio below, not here); and the standard
        deviation of the 40 estimates of each parameter divided by the root
        mean square of its 40 reported standard errors lies in ``[0.6, 1.4]``
        (a standard deviation of 40 Gaussian estimates has a relative error
        of about ``1 / sqrt(2 * 39) = 0.11``, so the band is about 3.6 such
        errors wide on each side of 1; it rejects, in expectation, a reported
        standard error that is too
        small by a factor above about 1.4 (ratio above 1.4) or too large by a
        factor above about 1.67 (ratio below 0.6); with the ratios of these
        seeds a factor of 1.5 too large is caught only through one parameter
        whose ratio 0.888 becomes 0.592, so it is not a guaranteed detection.
        The ``within 4`` criterion is loose and adds little).

        References:
            [EQ-MEAS-SIG-153]. No mathematical equation is evaluated.

        """
        truth = [*A2, *B2, *K2]
        records = 40
        estimates: list[list[float]] = [[] for _ in range(6)]
        errors: list[list[float]] = [[] for _ in range(6)]
        hits = [0] * 6
        within = 0
        for r in range(records):
            y, u, _ = record(100 + r)
            fit = state_space_fit(y, u, 2, tolerance=1e-7)
            ses = fit.standard_errors
            within += all(
                abs(est - tr) <= 4.0 * se
                for est, tr, se in zip(fit.theta, truth, ses, strict=True)
            )
            for j, (low, high) in enumerate(fit.intervals(0.95)):
                hits[j] += low <= truth[j] <= high
                estimates[j].append(fit.theta[j])
                errors[j].append(ses[j])
        self.assertGreaterEqual(within, 38)
        mcse = math.sqrt(0.95 * 0.05 / records)
        for count in hits:
            self.assertGreater(count / records, 0.95 - 4.0 * mcse)
        for est, err in zip(estimates, errors, strict=True):
            mean = math.fsum(est) / records
            spread = math.sqrt(math.fsum((x - mean) ** 2 for x in est) / (records - 1))
            rms = math.sqrt(math.fsum(x * x for x in err) / records)
            self.assertGreater(spread / rms, 0.6)
            self.assertLess(spread / rms, 1.4)

    def test_order_selection_study(self) -> None:
        """Oracle ``selection-study`` (check 3): grid ``n = 1 .. 3``, 12 records.

        The grid has a candidate above the true order 2. On the first 12 of the
        records of the Wald study (seeds ``100 .. 111``, ``tolerance = 1e-4``,
        ``max_iter = 150``): the order-3 candidate is fitted (not refused) on
        at least 10 records (it is refused on the stability boundary on seed
        106), every fitted candidate has a relative score ``||J^T e|| / (||J||
        ||e||)`` below ``1e-3`` (the boundary points of the old stopping rule
        had ``2e-2``), BIC selects ``n = 2`` on at least 10 of the 12,
        and no criterion selects ``n = 1``; where both ``n = 2`` and ``n = 3``
        are fitted the order-3 sum of squares is at most that of order 2 times
        ``1 + 1e-3`` (the order-2 model is a limit of the order-3 family, so a
        smaller sum of squares for ``n = 3`` is expected and a larger one
        would show a failed minimization); and for one record the three
        criteria equal ``n ln(RSS / n) + 2 p`` (AIC), the AICc with the extra
        ``2 k (k + 1) / (n - k - 1)`` and ``k = p + 1``, and the BIC with
        ``p ln n``, recomputed here from the residuals (``p = 3 n_order``) at
        relative ``1e-12``.

        References:
            [EQ-MEAS-SIG-154]. No mathematical equation is evaluated.

        """
        records = 12
        bic_two = 0
        with_three = 0
        for r in range(records):
            y, u, _ = record(100 + r)
            sel = select_state_space_order(y, u, 3, tolerance=1e-4, max_iter=150)
            self.assertEqual(sel.n_rows, 400)
            for name in ("aic", "aicc", "bic"):
                self.assertNotEqual(sel.selected(name), 1)
            bic_two += sel.selected("bic") == 2
            for cand in sel.candidates:
                self.assertLess(relative_score(y, u, cand.fit), 1e-3)
            by_order = {c.order: c for c in sel.candidates}
            with_three += 3 in by_order
            if 2 in by_order and 3 in by_order:
                rss2, rss3 = by_order[2].criteria.rss, by_order[3].criteria.rss
                self.assertLessEqual(rss3, rss2 * (1.0 + 1e-3))
            if r == 0:
                for cand in sel.candidates:
                    n_obs, p = 400, 3 * cand.order
                    rss = math.fsum(v * v for v in cand.fit.residuals)
                    base = n_obs * math.log(rss / n_obs)
                    k = p + 1
                    want = {
                        "aic": base + 2.0 * p,
                        "aicc": base
                        + 2.0 * p
                        + 2.0 * k * (k + 1.0) / (n_obs - k - 1.0),
                        "bic": base + p * math.log(n_obs),
                    }
                    for name, value in want.items():
                        got = getattr(cand.criteria, name)
                        self.assertLessEqual(abs(got - value), 1e-12 * abs(value))
        self.assertGreaterEqual(with_three, 10)
        self.assertGreaterEqual(bic_two, 10)

    def test_stability_boundary_is_not_a_converged_fit(self) -> None:
        """Oracle ``boundary``: a step cut by the stability test is refused.

        Seed 106 (order-2 truth, 400 samples) fitted with ``n = 3``: the full
        Gauss-Newton step leaves the stable region and the halved step falls to
        about ``1e-11``, which a stopping rule on the halved step reports as
        convergence (relative score ``2e-2``, a root of ``Cn`` at modulus
        ``1 - 1e-12``, a Wald covariance returned). The fit must be refused with
        a message that names the stability boundary, the same record in the
        order selection must list order 3 in ``failures`` with that message and
        not among the candidates, and starting from a stationary order-2
        estimate with the same stopping rule still converges. The order-2 fit
        stops on a full step below ``1e-10`` on Windows and, through the
        stationary-to-rounding case, on a full step of 8.2e-10 on Linux, so its
        ``last_change`` is checked against ``1e-8``.

        References:
            [EQ-MEAS-SIG-153]. No mathematical equation is evaluated.

        """
        y, u, _ = record(106)
        with self.assertRaises(ValueError) as caught:
            state_space_fit(y, u, 3)
        self.assertIn("stability boundary", str(caught.exception))
        sel = select_state_space_order(y, u, 3, tolerance=1e-4, max_iter=150)
        self.assertEqual([c.order for c in sel.candidates], [1, 2])
        self.assertEqual([o for o, _ in sel.failures], [3])
        self.assertIn("stability boundary", sel.failures[0][1])
        good = state_space_fit(y, u, 2)
        self.assertLessEqual(good.last_change, 1e-8)
        self.assertLess(relative_score(y, u, good), 1e-9)

    def test_arx_start_refusal_is_named(self) -> None:
        """Oracle ``refusals``: a refused ARX start says so.

        A single-sinusoid input cannot excite an order-3 ARX regression; the
        error names the ARX fit that provides the start and asks for ``initial``.

        References:
            [EQ-MEAS-SIG-153]. No mathematical equation is evaluated.

        """
        u = [math.sin(0.3 * t) for t in range(300)]
        e = [0.1 * math.sin(1.7 * t * t) for t in range(300)]
        y = simulate_ss(A2, B2, K2, 0.0, u, e)
        with self.assertRaises(ValueError) as caught:
            state_space_fit(y, u, 3)
        self.assertIn("ARX fit that provides the start", str(caught.exception))
        self.assertIn("initial", str(caught.exception))

    def test_selection_validation(self) -> None:
        """Bad bounds, resolution and discard are refused by the selection.

        References:
            [EQ-MEAS-SIG-154]. No mathematical equation is evaluated.

        """
        y, u, _ = record(9, 100)
        with self.assertRaises(ValueError):
            select_state_space_order(y, u, 0)
        with self.assertRaises(ValueError):
            select_state_space_order(y, u, 1, n_min=2)
        with self.assertRaises(ValueError):
            select_state_space_order(y, u, 2, resolution=-1.0)
        with self.assertRaises(ValueError):
            select_state_space_order(y, u, 2, discard=100)
        with self.assertRaises(ValueError):
            select_state_space_order(y, u, 2, feedthrough=0)  # type: ignore[arg-type]
        sel = select_state_space_order(y, u, 2, tolerance=1e-6)
        with self.assertRaises(ValueError):
            sel.selected("hqic")
        self.assertEqual(sel.selected("bic"), sel.best_bic.order)


if __name__ == "__main__":
    unittest.main()
