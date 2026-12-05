"""Tests for the initial sequence estimators and the fifth-degree cubature rule.

Work package 11 of the measurement roadmap has no stored fixture for these
additions. Every expected number is a closed form recomputed in the test or an
independent route: the exact asymptotic variance ``1 / (1 - phi)^2`` of a
standard-innovation AR(1) chain (also as a sum of its exact autocovariances),
a direct computation of the empirical pair sums and of the lower convex hull
as the minimum over all chords, the exact Gaussian moments of every monomial of
total degree up to five computed by polynomial expansion, the third-degree
cubature filter and the linear Kalman and Rauch-Tung-Striebel smoother on
linear models, and seeded simulation within a few Monte Carlo standard errors.
Test names start with ``wp11h``.

References:
    [EQ-MEAS-FUS-050], [EQ-MEAS-FUS-051], [EQ-MEAS-FUS-052],
    [EQ-MEAS-FUS-053], [REF-GEYER-2011-MCMC-HANDBOOK-CH1],
    [REF-SARKKA-2012-BOOKLET].

"""

from __future__ import annotations

import itertools
import math
import random
import unittest

from uncertis.core.random_streams import RandomStream
from uncertis.measurement import (
    cubature5_expectation,
    cubature5_kalman_filter,
    cubature5_rts_smoother,
    cubature_expectation,
    cubature_kalman_filter,
    cubature_rts_smoother,
    fifth_degree_rule,
    greatest_convex_minorant,
    initial_sequence_estimates,
    initial_sequence_thinned_sampler,
    initial_sequence_thinning_rule,
    linear_kalman_filter,
    rts_smoother,
    thinning_rule,
)
from uncertis.stats.inference.bayesian.sbc import simulation_based_calibration

REL = 1e-12


def close(
    actual: float, expected: float, rel: float = REL, tiny: float = 1e-15
) -> bool:
    """Return whether two numbers agree to a relative tolerance.

    Args:
        actual: Computed value.
        expected: Reference value.
        rel: Relative tolerance.
        tiny: Absolute floor for references near zero.

    Returns:
        ``True`` if ``|actual - expected| <= rel |expected| + tiny``.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    return abs(actual - expected) <= rel * abs(expected) + tiny


def ar1_unit_innovation(phi: float, n: int, seed: int) -> list[float]:
    """Return a stationary AR(1) series with unit innovation variance.

    Args:
        phi: Coefficient, ``|phi| < 1``.
        n: Length.
        seed: Seed of the generator.

    Returns:
        The series; its asymptotic variance is ``1 / (1 - phi)^2``.

    References:
        [EQ-MEAS-FUS-050]. Test series.

    """
    gen = random.Random(seed)
    x = gen.gauss(0.0, 1.0 / math.sqrt(1.0 - phi * phi))
    out = []
    for _ in range(n):
        x = phi * x + gen.gauss(0.0, 1.0)
        out.append(x)
    return out


def direct_pair_sums(chain: list[float]) -> list[float]:
    """Return the positive empirical pair sums, computed directly.

    Args:
        chain: Scalar series.

    Returns:
        ``Gamma^_0 .. Gamma^_m`` with ``Gamma^_k = gamma^_(2k) + gamma^_(2k+1)``
        and the divisor ``n`` of Equation 1.10, cut at the first
        non-positive value.

    References:
        [REF-GEYER-2011-MCMC-HANDBOOK-CH1, Equations (1.10), (1.18)].

    """
    n = len(chain)
    mean = sum(chain) / n

    def cov(k: int) -> float:
        """Return the lag-``k`` empirical autocovariance.

        References:
            [REF-GEYER-2011-MCMC-HANDBOOK-CH1, Equation (1.10)].

        """
        return sum((chain[i] - mean) * (chain[i + k] - mean) for i in range(n - k)) / n

    pairs = []
    k = 0
    while 2 * k + 1 < n:
        value = cov(2 * k) + cov(2 * k + 1)
        if value <= 0.0:
            break
        pairs.append(value)
        k += 1
    return pairs


def brute_lower_hull(values: list[float]) -> list[float]:
    """Return the greatest convex minorant as a minimum over all chords.

    Args:
        values: Sequence.

    Returns:
        At index ``k`` the minimum over ``i <= k <= j`` of the chord from
        ``(i, v_i)`` to ``(j, v_j)`` evaluated at ``k`` (a point is its own
        chord when ``i = j = k``).

    References:
        [EQ-MEAS-FUS-050]. A brute-force oracle for the lower convex hull.

    """
    m = len(values)
    out = []
    for k in range(m):
        best = values[k]
        for i in range(k + 1):
            for j in range(k, m):
                if i == j:
                    continue
                chord = values[i] + (values[j] - values[i]) * (k - i) / (j - i)
                best = min(best, chord)
        out.append(best)
    return out


class InitialSequenceTests(unittest.TestCase):
    """Initial positive, monotone and convex sequence estimators."""

    def test_wp11h_exact_asymptotic_variance_of_ar1(self) -> None:
        """The oracle ``1 / (1 - phi)^2`` equals the autocovariance sum."""
        for phi in (0.5, 0.9, -0.4):
            g0 = 1.0 / (1.0 - phi * phi)
            total = g0 + 2.0 * sum(g0 * phi**k for k in range(1, 4000))
            self.assertTrue(close(total, 1.0 / (1.0 - phi) ** 2))

    def test_wp11h_estimates_equal_direct_computation(self) -> None:
        """Equation 1.19 recomputed from the pair sums and a brute-force hull."""
        for seed, phi in ((1, 0.8), (2, 0.3), (3, -0.5), (4, 0.95)):
            chain = ar1_unit_innovation(phi, 600, seed)
            est = initial_sequence_estimates(chain)
            pairs = direct_pair_sums(chain)
            n = len(chain)
            mean = sum(chain) / n
            g0 = sum((v - mean) ** 2 for v in chain) / n
            self.assertEqual(len(est.pair_sums), len(pairs))
            for a, b in zip(est.pair_sums, pairs, strict=True):
                self.assertTrue(close(a, b))
            self.assertTrue(close(est.gamma0, g0))
            mono = list(itertools.accumulate(pairs, min))
            hull = brute_lower_hull([*pairs, 0.0])[:-1]
            self.assertTrue(close(est.variance_positive, -g0 + 2 * sum(pairs)))
            self.assertTrue(close(est.variance_monotone, -g0 + 2 * sum(mono)))
            self.assertTrue(close(est.variance_convex, -g0 + 2 * sum(hull)))
            self.assertTrue(
                close(est.effective_size("convex"), n * g0 / est.variance_convex)
            )
            self.assertEqual(est.variance("positive"), est.variance_positive)

    def test_wp11h_greatest_convex_minorant_against_brute_force_hull(self) -> None:
        """The scan equals the minimum over chords on random sequences."""
        gen = random.Random(7)
        worst = 0.0
        for trial in range(300):
            m = 1 + trial % 14
            values = [gen.uniform(-2.0, 5.0) for _ in range(m)]
            got = greatest_convex_minorant(values)
            want = brute_lower_hull(values)
            for a, b in zip(got, want, strict=True):
                worst = max(worst, abs(a - b))
                self.assertTrue(close(a, b, tiny=1e-13), (values, got, want))
            # convex: second differences non-negative, and below the data
            for k in range(1, m - 1):
                self.assertGreaterEqual(got[k - 1] - 2 * got[k] + got[k + 1], -1e-12)
            for a, v in zip(got, values, strict=True):
                self.assertLessEqual(a, v + 1e-12)
        print(f"wp11h convex minorant vs brute-force hull: worst {worst:.2e}")
        with self.assertRaises(ValueError):
            greatest_convex_minorant([])
        with self.assertRaises(ValueError):
            greatest_convex_minorant([1.0, math.inf])
        self.assertEqual(greatest_convex_minorant([3.0]), [3.0])

    def test_wp11h_ordering_on_every_run(self) -> None:
        """Convex <= monotone <= positive on AR(1), iid and antithetic chains."""
        count = 0
        for phi in (0.95, 0.7, 0.3, 0.0, -0.3, -0.7):
            for n in (50, 400, 3000):
                for seed in range(8):
                    est = initial_sequence_estimates(ar1_unit_innovation(phi, n, seed))
                    self.assertLessEqual(est.variance_convex, est.variance_monotone)
                    self.assertLessEqual(est.variance_monotone, est.variance_positive)
                    for c, mo, p in zip(
                        est.convex_sums, est.monotone_sums, est.pair_sums, strict=True
                    ):
                        self.assertLessEqual(c, mo + 1e-12)
                        self.assertLessEqual(mo, p)
                    self.assertTrue(
                        all(
                            a >= b
                            for a, b in zip(
                                est.monotone_sums, est.monotone_sums[1:], strict=False
                            )
                        )
                    )
                    count += 1
        print(f"wp11h ordering verified on {count} chains")

    def test_wp11h_ar1_estimates_against_exact_variance_across_seeds(self) -> None:
        """Mean over seeds within a few MCSE of ``1 / (1 - phi)^2``.

        The estimators are overestimates (the chapter says so); the finite-n
        upward bias is visible at phi = 0.5 and is reported, not hidden.
        """
        runs = 100
        for phi, n in ((0.5, 3000), (0.9, 3000)):
            truth = 1.0 / (1.0 - phi) ** 2
            columns: dict[str, list[float]] = {
                "positive": [],
                "monotone": [],
                "convex": [],
            }
            for seed in range(runs):
                est = initial_sequence_estimates(
                    ar1_unit_innovation(phi, n, 1000 + seed)
                )
                for name in columns:
                    columns[name].append(est.variance(name))
            line = [f"wp11h ar1 phi={phi} truth {truth:.4f}"]
            for name, vals in columns.items():
                mean = sum(vals) / runs
                sd = math.sqrt(sum((v - mean) ** 2 for v in vals) / (runs - 1))
                mcse = sd / math.sqrt(runs)
                z = (mean - truth) / mcse
                line.append(f"{name} {mean:.4f} (MCSE {mcse:.4f}, z {z:+.2f})")
                self.assertLess(abs(z), 5.0, (phi, name, z))
                self.assertGreater(z, -3.0, (phi, name, z))
            print("; ".join(line))

    def test_wp11h_refusals(self) -> None:
        """Short, constant and non-finite chains are refused."""
        with self.assertRaises(ValueError):
            initial_sequence_estimates([1.0, 2.0, 3.0])
        with self.assertRaises(ValueError):
            initial_sequence_estimates([2.0] * 10)
        with self.assertRaises(ValueError):
            initial_sequence_estimates([1.0, math.nan, 3.0, 4.0])
        est = initial_sequence_estimates(ar1_unit_innovation(0.5, 100, 1))
        with self.assertRaises(ValueError):
            est.variance("bogus")
        with self.assertRaises(ValueError):
            initial_sequence_thinning_rule([float(i) for i in range(20)], method="x")
        with self.assertRaises(ValueError):
            initial_sequence_thinning_rule([1.0, 2.0, 3.0])
        with self.assertRaises(ValueError):
            initial_sequence_thinning_rule([float(i) for i in range(20)], quantiles=0)
        with self.assertRaises(ValueError):
            initial_sequence_thinned_sampler(make_chain(0.5), 4)
        with self.assertRaises(ValueError):
            initial_sequence_thinned_sampler(make_chain(0.5), 16, method="x")


PHI = 0.9


def sbc_prior(gen: random.Random) -> tuple[float]:
    """Draw ``theta ~ N(0, 1)``.

    Args:
        gen: Random generator.

    Returns:
        The parameter.

    References:
        [EQ-MEAS-FUS-051]. Conjugate normal test model.

    """
    return (gen.gauss(0.0, 1.0),)


def sbc_simulator(theta: tuple[float, ...], gen: random.Random) -> float:
    """Draw ``y ~ N(theta, 1)``.

    Args:
        theta: The parameter.
        gen: Random generator.

    Returns:
        The datum.

    References:
        [EQ-MEAS-FUS-051]. Conjugate normal test model.

    """
    return theta[0] + gen.gauss(0.0, 1.0)


def make_chain(phi: float, shift: float = 0.0):  # noqa: ANN201
    """Return an AR(1) chain sampler for the posterior ``N(y / 2, 1 / 2)``.

    Args:
        phi: Autoregression coefficient.
        shift: Bias added to the target mean.

    Returns:
        A function ``(data, stream, iterations) -> states``.

    References:
        [EQ-MEAS-FUS-051]. The posterior of the conjugate normal model.

    """

    def chain(data: object, stream: RandomStream, iterations: int):  # noqa: ANN202
        """Run the chain for ``iterations`` states.

        References:
            [EQ-MEAS-FUS-051].

        """
        gen = stream.generator()
        y = float(data)  # type: ignore[arg-type]
        mu, sd = 0.5 * y + shift, math.sqrt(0.5)
        innovation = math.sqrt(1.0 - phi * phi) * sd
        x = mu + sd * gen.gauss(0.0, 1.0)
        out = []
        for _ in range(iterations):
            out.append((x,))
            x = mu + phi * (x - mu) + innovation * gen.gauss(0.0, 1.0)
        return out

    return chain


class InitialSequenceThinningTests(unittest.TestCase):
    """Thinning with the initial sequence truncation."""

    def test_wp11h_rule_on_ar1_chains(self) -> None:
        """The step is near ``(1 + phi) / (1 - phi)`` and ordered by method."""
        chain = ar1_unit_innovation(0.9, 3000, 3)
        steps = {
            m: initial_sequence_thinning_rule(chain, method=m)
            for m in ("positive", "monotone", "convex")
        }
        for rule in steps.values():
            self.assertFalse(rule.antithetic)
            self.assertGreater(rule.stride, 10)
            self.assertLess(rule.stride, 30)
        # smaller variance estimate -> larger effective size -> smaller step
        self.assertLessEqual(steps["convex"].stride, steps["monotone"].stride)
        self.assertLessEqual(steps["monotone"].stride, steps["positive"].stride)
        self.assertGreaterEqual(
            steps["convex"].effective_size, steps["positive"].effective_size
        )
        old = thinning_rule(chain)
        weak = initial_sequence_thinning_rule(ar1_unit_innovation(0.3, 3000, 4))
        self.assertLessEqual(weak.stride, 3)
        print(
            "wp11h thinning phi=0.9 n=3000: "
            + ", ".join(
                f"{m} neff {r.effective_size:.1f} stride {r.stride}"
                for m, r in steps.items()
            )
            + f"; existing rule stride {old.stride}; phi=0.3 stride {weak.stride}"
        )

    def test_wp11h_iid_chain_has_stride_one(self) -> None:
        """An independent chain gets step one."""
        gen = random.Random(5)
        rule = initial_sequence_thinning_rule(
            [gen.gauss(0.0, 1.0) for _ in range(4000)]
        )
        self.assertEqual(rule.stride, 1)

    def test_wp11h_sbc_ar1_not_rejected_with_geyer_thinning(self) -> None:
        """Seeded SBC on an exact AR(1) sampler: rejected raw, not thinned."""
        chain = make_chain(PHI)
        raw = simulation_based_calibration(
            sbc_prior,
            sbc_simulator,
            lambda y, stream: chain(y, stream, 64),
            replicates=300,
            seed=1,
        )
        strides: list[int] = []
        thinned = simulation_based_calibration(
            sbc_prior,
            sbc_simulator,
            initial_sequence_thinned_sampler(chain, 64, on_stride=strides.append),
            replicates=300,
            seed=1,
        )
        self.assertLess(raw.p_values[0], 1e-4)
        self.assertGreater(thinned.p_values[0], 0.01)
        self.assertEqual(len(strides), 300)
        self.assertEqual(thinned.draws, 64)
        print(
            f"wp11h sbc ar1 phi={PHI}: p raw {raw.p_values[0]:.3e}, thinned "
            f"{thinned.p_values[0]:.4f}, mean stride {sum(strides) / len(strides):.2f}"
        )

    def test_wp11h_sampler_keeps_power_and_refuses_large_step(self) -> None:
        """A shifted target is still rejected; a sticky chain is refused."""
        biased = initial_sequence_thinned_sampler(make_chain(PHI, shift=0.5), 64)
        result = simulation_based_calibration(
            sbc_prior, sbc_simulator, biased, replicates=300, seed=1
        )
        self.assertLess(result.p_values[0], 1e-4)
        sampler = initial_sequence_thinned_sampler(make_chain(0.9999), 64, max_stride=5)
        with self.assertRaises(ValueError):
            sampler(0.3, RandomStream(1))


# ----------------------------------------------------- fifth-degree cubature


def double_factorial_odd(k: int) -> int:
    """Return ``(k - 1)!!`` for even ``k``: the moment ``E z^k`` of ``N(0, 1)``.

    Args:
        k: Even non-negative integer.

    Returns:
        ``1 * 3 * ... * (k - 1)``, 1 for ``k = 0``.

    References:
        [EQ-MEAS-FUS-052]. Gaussian moments, a classical identity checked by
        the rule itself for ``k <= 4``.

    """
    out = 1
    for j in range(1, k, 2):
        out *= j
    return out


def unit_moment(alpha: tuple[int, ...]) -> float:
    """Return ``E prod z_i^alpha_i`` for standard normal ``z``.

    Args:
        alpha: Exponents.

    Returns:
        Zero when an exponent is odd, else the product of ``(a - 1)!!``.

    References:
        [EQ-MEAS-FUS-052].

    """
    if any(a % 2 for a in alpha):
        return 0.0
    out = 1.0
    for a in alpha:
        out *= double_factorial_odd(a)
    return out


def exponents(n: int, degree: int) -> list[tuple[int, ...]]:
    """Return all exponent vectors of total degree exactly ``degree``.

    Args:
        n: Number of variables.
        degree: Total degree.

    Returns:
        The vectors.

    References:
        [EQ-MEAS-FUS-052]. No mathematical equation is evaluated.

    """
    return [
        a for a in itertools.product(range(degree + 1), repeat=n) if sum(a) == degree
    ]


def poly_mul(
    p: dict[tuple[int, ...], float], q: dict[tuple[int, ...], float]
) -> dict[tuple[int, ...], float]:
    """Multiply two polynomials stored as exponent-vector dictionaries.

    Args:
        p: First polynomial.
        q: Second polynomial.

    Returns:
        The product.

    References:
        [EQ-MEAS-FUS-052]. No mathematical equation is evaluated.

    """
    out: dict[tuple[int, ...], float] = {}
    for a, ca in p.items():
        for b, cb in q.items():
            key = tuple(x + y for x, y in zip(a, b, strict=True))
            out[key] = out.get(key, 0.0) + ca * cb
    return out


def exact_gaussian_monomial(
    alpha: tuple[int, ...],
    mean: tuple[float, ...],
    factor: tuple[tuple[float, ...], ...],
) -> float:
    """Return ``E prod x_i^alpha_i`` for ``x = mean + factor z``, ``z ~ N(0, I)``.

    The product of the affine forms is expanded as a polynomial in ``z`` and
    integrated term by term with the standard normal moments.

    Args:
        alpha: Exponents of the monomial in ``x``.
        mean: Mean of ``x``.
        factor: Matrix ``L`` with ``P = L L'``.

    Returns:
        The exact moment.

    References:
        [EQ-MEAS-FUS-052]. Independent exact route by polynomial expansion.

    """
    n = len(mean)
    poly: dict[tuple[int, ...], float] = {(0,) * n: 1.0}
    for i, a in enumerate(alpha):
        linear: dict[tuple[int, ...], float] = {(0,) * n: mean[i]}
        for j in range(n):
            key = tuple(1 if t == j else 0 for t in range(n))
            linear[key] = linear.get(key, 0.0) + factor[i][j]
        for _ in range(a):
            poly = poly_mul(poly, linear)
    return sum(c * unit_moment(k) for k, c in poly.items())


class FifthDegreeRuleTests(unittest.TestCase):
    """The fifth-degree rule and its exactness."""

    def test_wp11h_rule_structure(self) -> None:
        """Point counts, weights, and the derivation formulas."""
        for n in (1, 2, 3, 4, 5, 7):
            rule = fifth_degree_rule(n)
            self.assertEqual(len(rule.points), 2 * n * n + 1)
            self.assertEqual(len(rule.weights), 2 * n * n + 1)
            self.assertTrue(close(math.fsum(rule.weights), 1.0))
            self.assertEqual(rule.points[0], (0.0,) * n)
            self.assertTrue(close(rule.weights[0], 2.0 / (n + 2)))
            self.assertTrue(close(rule.weights[1], (4.0 - n) / (2.0 * (n + 2) ** 2)))
            self.assertTrue(close(rule.points[1][0], math.sqrt(n + 2.0)))
        self.assertEqual(fifth_degree_rule(4).weights[1], 0.0)
        self.assertLess(fifth_degree_rule(5).weights[1], 0.0)
        with self.assertRaises(ValueError):
            fifth_degree_rule(0)

    def test_wp11h_one_dimension_is_three_point_gauss_hermite(self) -> None:
        """For n = 1 the nodes are 0, +-sqrt(3) with weights 2/3, 1/6."""
        rule = fifth_degree_rule(1)
        self.assertEqual(len(rule.points), 3)
        self.assertTrue(close(rule.points[1][0], math.sqrt(3.0)))
        self.assertTrue(close(rule.weights[0], 2.0 / 3.0))
        self.assertTrue(close(rule.weights[1], 1.0 / 6.0))
        # independent route: the three-point Gauss-Hermite rule integrates
        # z^4 to 3 and z^6 to 9 (not 15).
        self.assertTrue(
            close(
                sum(
                    w * p[0] ** 4
                    for p, w in zip(rule.points, rule.weights, strict=True)
                ),
                3.0,
            )
        )
        self.assertTrue(
            close(
                sum(
                    w * p[0] ** 6
                    for p, w in zip(rule.points, rule.weights, strict=True)
                ),
                9.0,
            )
        )

    def test_wp11h_every_monomial_to_degree_five_is_exact(self) -> None:
        """Exact for all monomials of degree <= 5 in n = 1 .. 4 (unit rule)."""
        checked = 0
        worst = 0.0
        for n in (1, 2, 3, 4):
            rule = fifth_degree_rule(n)
            for degree in range(0, 6):
                for alpha in exponents(n, degree):
                    got = math.fsum(
                        w * math.prod(p[i] ** a for i, a in enumerate(alpha))
                        for p, w in zip(rule.points, rule.weights, strict=True)
                    )
                    want = unit_moment(alpha)
                    worst = max(worst, abs(got - want))
                    self.assertTrue(close(got, want, tiny=1e-13), (n, alpha, got, want))
                    checked += 1
        print(
            f"wp11h unit rule: {checked} monomials of degree <= 5, "
            f"worst abs error {worst:.2e}"
        )

    def test_wp11h_degree_six_fails(self) -> None:
        """Degree six: ``E z_1^6`` is 15 and the rule gives ``(n+2)(7-n)/2``."""
        lines = []
        for n in (1, 2, 3, 4, 5):
            rule = fifth_degree_rule(n)
            got = math.fsum(
                w * p[0] ** 6 for p, w in zip(rule.points, rule.weights, strict=True)
            )
            self.assertTrue(close(got, (n + 2) * (7 - n) / 2.0))
            self.assertGreater(abs(got - 15.0), 1.0)
            lines.append(f"n={n} {got:.4f}")
        # a mixed degree-six monomial z1^2 z2^2 z3^2 (moment 1), n = 3
        rule = fifth_degree_rule(3)
        mixed = math.fsum(
            w * (p[0] * p[1] * p[2]) ** 2
            for p, w in zip(rule.points, rule.weights, strict=True)
        )
        self.assertGreater(abs(mixed - 1.0), 0.5)
        print(
            "wp11h degree six E z1^6 (exact 15): "
            + ", ".join(lines)
            + f"; z1^2 z2^2 z3^2 (exact 1) n=3: {mixed:.4f}"
        )

    def test_wp11h_general_mean_and_covariance(self) -> None:
        """All monomials of degree <= 5 for a correlated normal in 3 dimensions."""
        mean = (0.7, -1.3, 0.4)
        cov = ((2.0, 0.6, -0.3), (0.6, 1.5, 0.4), (-0.3, 0.4, 0.9))
        # lower Cholesky factor computed here by hand
        l11 = math.sqrt(cov[0][0])
        l21 = cov[1][0] / l11
        l31 = cov[2][0] / l11
        l22 = math.sqrt(cov[1][1] - l21**2)
        l32 = (cov[2][1] - l31 * l21) / l22
        l33 = math.sqrt(cov[2][2] - l31**2 - l32**2)
        factor = ((l11, 0.0, 0.0), (l21, l22, 0.0), (l31, l32, l33))
        alphas = [a for d in range(0, 6) for a in exponents(3, d)]

        def monomials(x: tuple[float, ...]) -> tuple[float, ...]:
            """Return every monomial of total degree at most five.

            References:
                [EQ-MEAS-FUS-052]. A test function.

            """
            return tuple(
                math.prod(x[i] ** a for i, a in enumerate(al)) for al in alphas
            )

        got = cubature5_expectation(monomials, mean, cov)
        third = cubature_expectation(monomials, mean, cov)
        worst = 0.0
        third_fail = 0
        for al, g, t in zip(alphas, got, third, strict=True):
            want = exact_gaussian_monomial(al, mean, factor)
            worst = max(worst, abs(g - want) / max(1.0, abs(want)))
            self.assertTrue(close(g, want, tiny=1e-12), (al, g, want))
            if sum(al) > 3 and not close(t, want, rel=1e-6, tiny=1e-9):
                third_fail += 1
        self.assertGreater(third_fail, 5)
        print(
            f"wp11h {len(alphas)} monomials degree <= 5, correlated 3-d normal: "
            "worst relative error "
            f"{worst:.2e}; third-degree rule misses {third_fail} of the degree 4-5 ones"
        )

    def test_wp11h_exponential_error_smaller_than_third_degree(self) -> None:
        """``E exp(a'x) = exp(a'm + a'Pa/2)``: the fifth-degree error is smaller."""
        mean = (0.2, -0.1)
        cov = ((0.5, 0.2), (0.2, 0.4))
        a = (0.8, -0.6)
        am = sum(x * y for x, y in zip(a, mean, strict=True))
        apa = sum(a[i] * cov[i][j] * a[j] for i in range(2) for j in range(2))
        exact = math.exp(am + apa / 2.0)

        def g(x: tuple[float, ...]) -> tuple[float]:
            """Return ``exp(a'x)``.

            References:
                [EQ-MEAS-FUS-052]. A test function.

            """
            return (math.exp(a[0] * x[0] + a[1] * x[1]),)

        e5 = abs(cubature5_expectation(g, mean, cov)[0] - exact)
        e3 = abs(cubature_expectation(g, mean, cov)[0] - exact)
        self.assertLess(e5, e3 / 5.0)
        print(
            f"wp11h E exp(a'x): exact {exact:.8f}, error third {e3:.3e}, fifth {e5:.3e}"
        )

    def test_wp11h_expectation_refusals(self) -> None:
        """Shape mismatches are refused."""
        with self.assertRaises(ValueError):
            cubature5_expectation(lambda x: x, (0.0, 0.0), ((1.0,),))


# ------------------------------------------------------------ filter/smoother

F_LIN = ((1.0, 0.1), (0.0, 1.0))
H_LIN = ((1.0, 0.0),)
Q_LIN = ((1e-3, 5e-4), (5e-4, 2e-2))
R_LIN = ((0.04,),)
M_LIN = (0.5, -0.2)
P_LIN = ((0.5, 0.1), (0.1, 0.3))


def lin_f(x: tuple[float, ...]) -> tuple[float, float]:
    """Return ``F x``.

    Args:
        x: State.

    Returns:
        The next state without noise.

    References:
        [EQ-MEAS-FUS-053]. A linear test map.

    """
    return (F_LIN[0][0] * x[0] + F_LIN[0][1] * x[1], F_LIN[1][1] * x[1])


def lin_h(x: tuple[float, ...]) -> tuple[float]:
    """Return ``H x``.

    Args:
        x: State.

    Returns:
        The observation without noise.

    References:
        [EQ-MEAS-FUS-053]. A linear test map.

    """
    return (x[0],)


def pendulum(x: tuple[float, ...]) -> tuple[float, float]:
    """Return one Euler step of a pendulum.

    Args:
        x: ``(angle, angular velocity)``.

    Returns:
        The next state without noise.

    References:
        [EQ-MEAS-FUS-053]. A test model.

    """
    return (x[0] + 0.1 * x[1], x[1] - 0.981 * math.sin(x[0]))


def sine_observation(x: tuple[float, ...]) -> tuple[float]:
    """Return ``sin(angle)``.

    Args:
        x: State.

    Returns:
        A one-element tuple.

    References:
        [EQ-MEAS-FUS-053]. A test model.

    """
    return (math.sin(x[0]),)


def central_moment(order: int, variance: float) -> float:
    """Return the central moment of ``N(0, variance)``.

    Args:
        order: Non-negative integer.
        variance: Variance.

    Returns:
        ``0`` for odd order, ``(order - 1)!! variance^(order/2)`` otherwise.

    References:
        [EQ-MEAS-FUS-053]. Classical Gaussian moments (checked by the rule
        itself in the monomial test).

    """
    if order % 2:
        return 0.0
    return double_factorial_odd(order) * variance ** (order // 2)


class FifthDegreeFilterTests(unittest.TestCase):
    """The filter and the smoother with the fifth-degree rule."""

    def test_wp11h_linear_model_equals_third_degree_and_kalman(self) -> None:
        """Linear model: fifth equals third-degree, Kalman and RTS at 1e-10."""
        gen = random.Random(11)
        ys = [(0.1 * k + gen.gauss(0.0, 0.2),) for k in range(1, 26)]
        kal = linear_kalman_filter(F_LIN, H_LIN, Q_LIN, R_LIN, M_LIN, P_LIN, ys)
        ref = rts_smoother(F_LIN, kal, M_LIN, P_LIN)
        c5 = cubature5_rts_smoother(lin_f, lin_h, Q_LIN, R_LIN, M_LIN, P_LIN, ys)
        c3 = cubature_rts_smoother(lin_f, lin_h, Q_LIN, R_LIN, M_LIN, P_LIN, ys)
        f5 = cubature5_kalman_filter(lin_f, lin_h, Q_LIN, R_LIN, M_LIN, P_LIN, ys)
        f3 = cubature_kalman_filter(lin_f, lin_h, Q_LIN, R_LIN, M_LIN, P_LIN, ys)
        worst_third = 0.0
        worst_rts = 0.0
        for k in range(26):
            for i in range(2):
                worst_third = max(
                    worst_third,
                    abs(c5.smoothed_means[k][i] - c3.smoothed_means[k][i]),
                    abs(f5.filtered_means[k][i] - f3.filtered_means[k][i]),
                )
                worst_rts = max(
                    worst_rts,
                    abs(c5.smoothed_means[k][i] - ref.means[k][i]),
                )
                for j in range(2):
                    worst_third = max(
                        worst_third,
                        abs(
                            c5.smoothed_covariances[k][i][j]
                            - c3.smoothed_covariances[k][i][j]
                        ),
                    )
                    worst_rts = max(
                        worst_rts,
                        abs(
                            c5.smoothed_covariances[k][i][j] - ref.covariances[k][i][j]
                        ),
                    )
        self.assertLess(worst_third, 1e-10)
        self.assertLess(worst_rts, 1e-10)
        self.assertAlmostEqual(c5.log_likelihood, c3.log_likelihood, places=9)
        loglik = sum(
            -0.5 * (math.log(2.0 * math.pi * c[0][0]) + v[0] ** 2 / c[0][0])
            for v, c in zip(kal.innovations, kal.innovation_covariances, strict=True)
        )
        self.assertAlmostEqual(f5.log_likelihood, loglik, places=9)
        for a, b in zip(f5.filtered_means[-1], kal.filtered_means[-1], strict=True):
            self.assertAlmostEqual(a, b, places=10)
        print(
            f"wp11h linear model: max |fifth - third| {worst_third:.2e}, "
            f"max |fifth - linear RTS| {worst_rts:.2e}"
        )

    def test_wp11h_quadratic_prediction_is_exact_third_is_not(self) -> None:
        """``f(x) = x + x^2/2``: the predicted variance needs ``E x^4``.

        The exact mean and variance come from Gaussian moments written out
        in the test; the third-degree filter is off by a visible amount.
        """
        m, p, q = 0.4, 0.7, 0.05

        def moment(order: int) -> float:
            """Return ``E x^order`` for ``x ~ N(m, p)`` by the binomial sum.

            References:
                [EQ-MEAS-FUS-053]. Independent moment route.

            """
            return sum(
                math.comb(order, j) * m ** (order - j) * central_moment(j, p)
                for j in range(order + 1)
            )

        # f = x + x^2/2:  E f = E x + E x^2 / 2
        mean_f = moment(1) + 0.5 * moment(2)
        e_f2 = moment(2) + moment(3) + 0.25 * moment(4)
        var_f = e_f2 - mean_f**2 + q

        def f(x: tuple[float, ...]) -> tuple[float]:
            """Return ``x + x^2 / 2``.

            References:
                [EQ-MEAS-FUS-053]. A test map.

            """
            return (x[0] + 0.5 * x[0] ** 2,)

        f5 = cubature5_kalman_filter(
            f, lambda x: x, ((q,),), ((1.0,),), (m,), ((p,),), [None]
        )
        f3 = cubature_kalman_filter(
            f, lambda x: x, ((q,),), ((1.0,),), (m,), ((p,),), [None]
        )
        self.assertTrue(close(f5.predicted_means[0][0], mean_f))
        self.assertTrue(close(f5.predicted_covariances[0][0][0], var_f))
        self.assertGreater(abs(f3.predicted_covariances[0][0][0] - var_f), 0.01)
        print(
            f"wp11h quadratic prediction: exact var {var_f:.10f}, fifth "
            f"{f5.predicted_covariances[0][0][0]:.10f}, third "
            f"{f3.predicted_covariances[0][0][0]:.10f}"
        )

    def test_wp11h_pendulum_runs_and_differs_little_from_third_degree(self) -> None:
        """Nonlinear model: both rules finish; the smoothed means are close."""
        gen = random.Random(2)
        x = (1.0, 0.0)
        ys = []
        for _ in range(30):
            nxt = pendulum(x)
            x = (nxt[0] + gen.gauss(0.0, 0.003), nxt[1] + gen.gauss(0.0, 0.02))
            ys.append((math.sin(x[0]) + gen.gauss(0.0, 0.1),))
        q = ((1e-5, 0.0), (0.0, 4e-4))
        r = ((0.01,),)
        m0 = (1.0, 0.0)
        p0 = ((0.01, 0.0), (0.0, 0.01))
        s5 = cubature5_rts_smoother(pendulum, sine_observation, q, r, m0, p0, ys)
        s3 = cubature_rts_smoother(pendulum, sine_observation, q, r, m0, p0, ys)
        diff = max(
            abs(a[i] - b[i])
            for a, b in zip(s5.smoothed_means, s3.smoothed_means, strict=True)
            for i in range(2)
        )
        self.assertLess(diff, 0.05)
        self.assertTrue(all(math.isfinite(v) for m in s5.smoothed_means for v in m))
        print(
            f"wp11h pendulum 30 steps: max |smoothed fifth - third| {diff:.3e}; "
            f"loglik fifth {s5.log_likelihood:.6f}, third {s3.log_likelihood:.6f}"
        )

    def test_wp11h_filter_refusals(self) -> None:
        """Empty observations and bad shapes are refused."""
        with self.assertRaises(ValueError):
            cubature5_kalman_filter(lin_f, lin_h, Q_LIN, R_LIN, M_LIN, P_LIN, [])
        with self.assertRaises(ValueError):
            cubature5_rts_smoother(
                lin_f, lin_h, ((1.0,),), R_LIN, M_LIN, P_LIN, [(0.0,)]
            )
        with self.assertRaises(ValueError):
            cubature5_kalman_filter(
                lambda x: (x[0],), lin_h, Q_LIN, R_LIN, M_LIN, P_LIN, [(0.0,)]
            )


if __name__ == "__main__":
    unittest.main()
