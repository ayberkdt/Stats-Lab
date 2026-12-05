"""Tests for the parametric bootstrap test between the two frailty laws.

The roadmap catalogue has no fixture for this test, so no test carries an
``FX-`` identifier. The fits are slow (about 0.2 s for the pair of fits to a
data set of 6 groups of 3 records), so the data are small and the bootstrap
size ``B`` is 19 (the smallest accepted) in the one run of the public
function, 2 in the runs of the private helper and of the level study (where
the minimum is lowered for the test by a patch), and the large level study of
the guide and the ADR is a separate scratch run that calls the same function.
What each group of tests checks, and by which independent route:

- the p-value ``(1 + #{D_b >= D}) / (B + 1)`` on constructed statistics (a
  hand count, with ties and failed replicates), its bounds, and its law for
  exchangeable statistics (mean and the rate ``p <= 0.1`` against their exact
  values for ``B = 19`` within Monte Carlo standard errors, which an off-by-one
  in the formula would break);
- the frailty sampler by its first two moments (within five Monte Carlo
  standard errors) and by a chi-square test against the closed-form
  distribution functions (the inverse Gaussian one written out in the test
  with the normal distribution function, the gamma one through the public
  chi-square survival function), and the interval records by the cell
  probabilities written with the Laplace transforms of the two laws, and the
  sharing of the frailty within a group by the joint probability of two
  records in the first cell, ``1 - 2 phi(H) + phi(2 H)``;
- determinism with a seed and independence from the order of the groups and
  records, by exact equality of the simulated data and of the replicate
  statistics;
- the failure rule, by replacing the refit with a function that fails on
  chosen replicates and returns chosen log-likelihoods, so that the p-value
  of each direction (including its sign convention) is a hand count;
- the structure of one run of the public function (B = 19), its consistency
  with the two public fits, and the refusals;
- the level-study code: its rates, means and counts against stubbed
  p-values exactly, and one small real run for the consistency of its counts;
  and an orientation check of the statistic (the mean of ``D`` on data from
  the two laws with a large variance, without a bootstrap). The size and
  power of the procedure are those of the scratch study, not of these tests.

References:
    [EQ-MEAS-TRC-120], [EQ-MEAS-TRC-123], [EQ-MEAS-TRC-140],
    [EQ-MEAS-TRC-141], [EQ-MEAS-TRC-142], [EQ-MEAS-TRC-143].

"""

from __future__ import annotations

import math
import random
import statistics
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest import mock

from uncertis.measurement import (
    IntervalOotRecord,
    bootstrap_p_value,
    compare_frailty_laws,
    draw_frailty,
    frailty_law_bootstrap_test,
    frailty_law_level_study,
    simulate_frailty_groups,
)
from uncertis.measurement.traceability import oot_frailty_law_bootstrap as module
from uncertis.stats.inference import chi_square_sf

R = IntervalOotRecord
CHECKS = [1.0, 2.0, 3.0, 4.0]
COARSE = [2.0, 4.0]


def template(
    n_groups: int, size: int, grid: list[float] | None = None
) -> list[list[IntervalOotRecord]]:
    """Return groups of records observed at every check of the grid.

    Args:
        n_groups: Number of groups.
        size: Records per group.
        grid: The check grid (default ``CHECKS``).

    Returns:
        The template groups: the last cell of the grid, which carries the
        horizon of the simulation.

    References:
        [EQ-MEAS-TRC-142]. No mathematical equation is evaluated.

    """
    checks = CHECKS if grid is None else grid
    first = checks[-2] if len(checks) > 1 else 0.0
    return [[R(first, checks[-1])] * size for _ in range(n_groups)]


def laplace(law: str, theta: float, s: float) -> float:
    """Return ``E exp(-s Z)`` of a frailty of mean one and variance ``theta``.

    Args:
        law: ``"gamma"`` or ``"inverse_gaussian"``.
        theta: Variance.
        s: Argument, non-negative.

    Returns:
        ``(1 + theta s)^(-1/theta)`` or ``exp((1 - sqrt(1 + 2 theta s)) /
        theta)`` (classical forms, recomputed here).

    References:
        [EQ-MEAS-TRC-120]. Closed forms written in the test.

    """
    if law == "gamma":
        return (1.0 + theta * s) ** (-1.0 / theta)
    return math.exp((1.0 - math.sqrt(1.0 + 2.0 * theta * s)) / theta)


def hazard(t: float, eta: float, beta: float) -> float:
    """Return the Weibull cumulative hazard ``(t / eta)^beta``.

    Args:
        t: Time.
        eta: Scale.
        beta: Shape.

    Returns:
        The cumulative hazard.

    References:
        [EQ-MEAS-TRC-142]. Closed form written in the test.

    """
    return (t / eta) ** beta


def normal_cdf(x: float) -> float:
    """Return the standard normal distribution function.

    Args:
        x: Argument.

    Returns:
        ``erfc(-x / sqrt 2) / 2``.

    References:
        [EQ-MEAS-TRC-142]. Closed form written in the test.

    """
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def frailty_cdf(law: str, theta: float, z: float) -> float:
    """Return the distribution function of the frailty law.

    Args:
        law: ``"gamma"`` or ``"inverse_gaussian"``.
        theta: Variance.
        z: Positive argument.

    Returns:
        The inverse Gaussian function ``Phi(sqrt(l / z)(z - 1)) + exp(2 l)
        Phi(-sqrt(l / z)(z + 1))`` with ``l = 1 / theta`` (classical, written
        here), or the gamma function through the chi-square survival function
        (``2 z / theta`` is chi-square with ``2 / theta`` degrees of freedom).

    References:
        [EQ-MEAS-TRC-120]. Closed forms written in the test.

    """
    if law == "gamma":
        return 1.0 - chi_square_sf(2.0 * z / theta, 2.0 / theta)
    lam = 1.0 / theta
    root = math.sqrt(lam / z)
    return normal_cdf(root * (z - 1.0)) + math.exp(2.0 * lam) * normal_cdf(
        -root * (z + 1.0)
    )


class PValueTests(unittest.TestCase):
    """The formula, its bounds and its law for exchangeable statistics."""

    def test_hand_count_with_ties_and_failures(self) -> None:
        """Counts at least the observed value, ties included, failures too.

        References:
            [EQ-MEAS-TRC-141].

        """
        values = [1.0, 2.0, 5.0, 7.0, 3.0]
        # 5.0 (a tie) and 7.0 are at least 5.0
        self.assertEqual(bootstrap_p_value(5.0, values), 3.0 / 6.0)
        # two failed replicates enter as exceedances, B = 7
        self.assertEqual(bootstrap_p_value(5.0, values, 2), 5.0 / 8.0)

    def test_bounds(self) -> None:
        """The p-value is ``1 / (B + 1)`` at the least and ``1`` at the most.

        References:
            [EQ-MEAS-TRC-141].

        """
        self.assertEqual(bootstrap_p_value(10.0, [1.0] * 19), 1.0 / 20.0)
        self.assertEqual(bootstrap_p_value(0.0, [1.0] * 19), 1.0)
        self.assertEqual(bootstrap_p_value(10.0, [], 19), 1.0)
        self.assertEqual(bootstrap_p_value(-1.0, [-1.0] * 4), 1.0)

    def test_refusals(self) -> None:
        """NaN, infinity, a bad failure count and no replicate are refused.

        References:
            [EQ-MEAS-TRC-141].

        """
        for bad in (math.nan, math.inf, -math.inf):
            with self.assertRaises(ValueError):
                bootstrap_p_value(bad, [1.0])
            with self.assertRaises(ValueError):
                bootstrap_p_value(1.0, [0.5, bad])
        for failed in (-1, 1.5, True):
            with self.assertRaises(ValueError):
                bootstrap_p_value(1.0, [0.5], failed)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            bootstrap_p_value(1.0, [])

    def test_law_for_exchangeable_statistics(self) -> None:
        """For ``B = 19`` the p-value is uniform on ``k / 20``.

        The observed statistic and the 19 replicates are iid, so the rank of
        the observed one is uniform on ``0..19`` and the p-value ``(1 + r) /
        20`` has mean ``0.525`` and ``P(p <= 0.1) = 2 / 20``; the window is
        four Monte Carlo standard errors. A formula without the ``+ 1`` in the
        numerator moves the second value to ``3 / 20``, a shift of about ten
        standard errors.

        References:
            [EQ-MEAS-TRC-141].

        """
        rng = random.Random(2468)
        n = 4000
        ps = [
            bootstrap_p_value(
                rng.gauss(0.0, 1.0), [rng.gauss(0.0, 1.0) for _ in range(19)]
            )
            for _ in range(n)
        ]
        sd = math.sqrt((20.0**2 - 1.0) / 12.0) / 20.0
        self.assertLess(abs(statistics.fmean(ps) - 0.525), 4.0 * sd / math.sqrt(n))
        rate = sum(p <= 0.1 for p in ps) / n
        self.assertLess(abs(rate - 0.1), 4.0 * math.sqrt(0.1 * 0.9 / n))


class SamplerTests(unittest.TestCase):
    """The frailty sampler and the interval records."""

    def test_moments(self) -> None:
        """Mean one and variance ``theta`` within five standard errors.

        References:
            [EQ-MEAS-TRC-142].

        """
        n = 30000
        for law in ("gamma", "inverse_gaussian"):
            for theta in (0.3, 2.0):
                rng = random.Random(97)
                x = [draw_frailty(rng, law, theta) for _ in range(n)]
                m = statistics.fmean(x)
                dev2 = [(v - m) ** 2 for v in x]
                var = statistics.fmean(dev2)
                se_mean = math.sqrt(theta / n)
                se_var = math.sqrt(statistics.pvariance(dev2) / n)
                self.assertLess(abs(m - 1.0), 5.0 * se_mean, (law, theta))
                self.assertLess(abs(var - theta), 5.0 * se_var, (law, theta))

    def test_chi_square_against_the_distribution_function(self) -> None:
        """Twenty equiprobable cells; the statistic is not extreme either way.

        With 19 degrees of freedom the survival probability of the statistic
        must lie in ``(1e-4, 1 - 1e-4)`` (a bound in the spirit of a few
        Monte Carlo standard errors; the seed is fixed).

        References:
            [EQ-MEAS-TRC-142].

        """
        n = 6000
        for law in ("gamma", "inverse_gaussian"):
            for theta in (0.3, 2.0):
                rng = random.Random(11)
                counts = [0] * 20
                for _ in range(n):
                    u = frailty_cdf(law, theta, draw_frailty(rng, law, theta))
                    counts[min(int(u * 20.0), 19)] += 1
                stat = sum((c - n / 20.0) ** 2 / (n / 20.0) for c in counts)
                sf = chi_square_sf(stat, 19.0)
                self.assertTrue(1e-4 < sf < 1.0 - 1e-4, (law, theta, stat, sf))

    def test_tiny_variance_gives_no_zero_draw(self) -> None:
        """At ``theta = 1e-307`` every inverse Gaussian draw is positive.

        The form ``(theta / 2) sqrt(nu^2 + 4 nu / theta)`` overflowed to a
        zero frailty in 60 of 2000 draws; the product form does not.

        References:
            [EQ-MEAS-TRC-142].

        """
        rng = random.Random(8)
        x = [draw_frailty(rng, "inverse_gaussian", 1e-307) for _ in range(2000)]
        self.assertTrue(all(v > 0.0 and abs(v - 1.0) < 1e-100 for v in x))

    def test_degenerate_variance_and_refusals(self) -> None:
        """A zero variance gives the frailty one; bad arguments are refused.

        References:
            [EQ-MEAS-TRC-142].

        """
        rng = random.Random(1)
        for law in ("gamma", "inverse_gaussian"):
            self.assertEqual(draw_frailty(rng, law, 0.0), 1.0)
        for bad in (math.nan, math.inf, -0.1, 1e3 * 1.0001):
            with self.assertRaises(ValueError):
                draw_frailty(rng, "gamma", bad)
        with self.assertRaises(ValueError):
            draw_frailty(rng, "lognormal", 1.0)

    def test_record_cells_and_sharing(self) -> None:
        """Marginal cells and the pair probability follow the Laplace transform.

        Groups of two records on the grid 1 to 4 with ``eta = 2``, ``beta =
        1.8`` and ``theta = 1.5``: the first record is in the cell ``(c_(k-1),
        c_k]`` with probability ``phi(H(c_(k-1))) - phi(H(c_k))``, beyond the
        grid with ``phi(H(4))``, and both records are in ``(0, 1]`` with
        probability ``1 - 2 phi(H(1)) + phi(2 H(1))``, which differs from the
        independent value by more than 10 standard errors. The windows are
        five binomial standard errors (groups are independent).

        References:
            [EQ-MEAS-TRC-142].

        """
        eta, beta, theta, n = 2.0, 1.8, 1.5, 12000
        edges = [0.0, *CHECKS]
        for law in ("gamma", "inverse_gaussian"):
            rng = random.Random(5)
            data = simulate_frailty_groups(
                rng, template(n, 2), CHECKS, law, eta, beta, theta
            )
            first = [g[0] for g in data]
            probs = [
                laplace(law, theta, hazard(a, eta, beta))
                - laplace(law, theta, hazard(b, eta, beta))
                for a, b in zip(edges, edges[1:], strict=False)
            ]
            probs.append(laplace(law, theta, hazard(4.0, eta, beta)))
            for k, p in enumerate(probs):
                if k < 4:
                    hit = sum(
                        r.upper == CHECKS[k] and r.lower == edges[k] for r in first
                    )
                else:
                    hit = sum(math.isinf(r.upper) and r.lower == 4.0 for r in first)
                se = math.sqrt(p * (1.0 - p) / n)
                self.assertLess(abs(hit / n - p), 5.0 * se, (law, k))
            h1 = hazard(1.0, eta, beta)
            shared = 1.0 - 2.0 * laplace(law, theta, h1) + laplace(law, theta, 2.0 * h1)
            both = sum(g[0].upper == 1.0 and g[1].upper == 1.0 for g in data) / n
            se = math.sqrt(shared * (1.0 - shared) / n)
            independent = (1.0 - laplace(law, theta, h1)) ** 2
            self.assertLess(abs(both - shared), 5.0 * se, law)
            self.assertGreater(abs(independent - shared), 10.0 * se, law)

    def test_censored_records_keep_their_horizon(self) -> None:
        """A record censored at 2 is simulated on the checks 1 and 2 only.

        Its probability of being beyond the horizon is ``phi(H(2))``, within
        five binomial standard errors, and no bound beyond 2 occurs.

        References:
            [EQ-MEAS-TRC-142].

        """
        eta, beta, theta, n = 2.0, 1.8, 0.8, 12000
        tpl = [[R(3.0, 4.0), R(2.0, math.inf)] for _ in range(n)]
        data = simulate_frailty_groups(
            random.Random(3), tpl, CHECKS, "inverse_gaussian", eta, beta, theta
        )
        # canonical order puts (2, inf) before (3, 4]
        censored = [g[0] for g in data]
        for r in censored:
            self.assertLessEqual(r.lower, 2.0)
            self.assertTrue(math.isinf(r.upper) or r.upper <= 2.0)
        beyond = sum(math.isinf(r.upper) for r in censored) / n
        p = laplace("inverse_gaussian", theta, hazard(2.0, eta, beta))
        self.assertLess(abs(beyond - p), 5.0 * math.sqrt(p * (1.0 - p) / n))
        self.assertTrue(all(r.lower == 2.0 for r in censored if math.isinf(r.upper)))

    def test_refusals(self) -> None:
        """Invalid grids, parameters and records are refused.

        References:
            [EQ-MEAS-TRC-142].

        """
        rng = random.Random(0)
        tpl = template(2, 2)
        for checks in (
            [],
            [0.0, 1.0],
            [2.0, 1.0],
            [1.0, 1.0],
            [1.0, math.nan],
            [1.0, math.inf],
        ):
            with self.assertRaises(ValueError, msg=str(checks)):
                simulate_frailty_groups(rng, tpl, checks, "gamma", 2.0, 1.8, 0.5)
        for eta, beta, theta in (
            (math.nan, 1.8, 0.5),
            (2.0, math.inf, 0.5),
            (0.0, 1.8, 0.5),
            (2.0, -1.0, 0.5),
            (2.0, 1.8, math.nan),
            (2.0, 1.8, -0.1),
            (2.0, 1.8, math.inf),
        ):
            with self.assertRaises(ValueError, msg=str((eta, beta, theta))):
                simulate_frailty_groups(rng, tpl, CHECKS, "gamma", eta, beta, theta)
        with self.assertRaises(ValueError):
            simulate_frailty_groups(rng, tpl, CHECKS, "weibull", 2.0, 1.8, 0.5)
        for bad_tpl in (
            [],
            [[R(3.0, 4.0)], []],
            [[R(0.0, 3.5)]],
            [[R(0.0, 4.0)]],
            [[R(1.0, 3.0)]],
            [[R(1.5, 4.0)]],
            [[R(2.0, 2.0)]],
            [[R(3.0, 4.0), "x"]],  # type: ignore[list-item]
        ):
            with self.assertRaises(ValueError):
                simulate_frailty_groups(rng, bad_tpl, CHECKS, "gamma", 2.0, 1.8, 0.5)

    def test_order_of_groups_and_records_does_not_matter(self) -> None:
        """The same seed gives identical data for permuted groups and records.

        References:
            [EQ-MEAS-TRC-142].

        """
        tpl = [
            [R(3.0, 4.0), R(2.0, math.inf), R(1.0, 2.0)],
            [R(3.0, 4.0), R(0.0, 1.0)],
            [R(1.0, math.inf), R(1.0, 2.0), R(2.0, 3.0), R(0.0, 1.0)],
        ]
        permuted = [list(reversed(tpl[2])), list(reversed(tpl[0])), tpl[1][::-1]]
        a = simulate_frailty_groups(
            random.Random(9), tpl, CHECKS, "inverse_gaussian", 2.0, 1.8, 0.7
        )
        b = simulate_frailty_groups(
            random.Random(9), permuted, CHECKS, "inverse_gaussian", 2.0, 1.8, 0.7
        )
        self.assertEqual(a, b)
        self.assertEqual(
            module._canonical(tpl, tuple(CHECKS)),
            module._canonical(permuted, tuple(CHECKS)),
        )
        c = simulate_frailty_groups(
            random.Random(10), tpl, CHECKS, "inverse_gaussian", 2.0, 1.8, 0.7
        )
        self.assertNotEqual(a, c)


class BootstrapDirectionTests(unittest.TestCase):
    """One direction of the bootstrap: determinism and the failure rule."""

    def setUp(self) -> None:
        """Build a small canonical data set.

        References:
            [EQ-MEAS-TRC-140]. No mathematical equation is evaluated.

        """
        data = simulate_frailty_groups(
            random.Random(21), template(5, 2), CHECKS, "gamma", 2.0, 1.8, 0.8
        )
        self.grid = tuple(CHECKS)
        self.groups = module._canonical(data, self.grid)

    def test_same_seed_same_replicates(self) -> None:
        """A seed fixes the replicates; another seed changes them.

        References:
            [EQ-MEAS-TRC-140].

        """
        args = (self.groups, self.grid, 0.5, 2.0, 1.8, 0.8, True, 2)
        a = module._direction("gamma", *args, 5)
        b = module._direction("gamma", *args, 5)
        c = module._direction("gamma", *args, 6)
        self.assertEqual(a, b)
        self.assertEqual(a.n_failed + len(a.replicates), 2)
        self.assertNotEqual(a.replicates, c.replicates)
        # the two directions use independent streams for the same seed
        d = module._direction("inverse_gaussian", *args, 5)
        self.assertNotEqual(a.replicates, d.replicates)

    def test_failed_replicates_enter_as_exceedances(self) -> None:
        """Hand counts of both directions with two failures and one tie.

        Replicates 2 and 11 fail; of the 17 others, 3 have ``D_b = 2``, one
        has ``D_b = 1`` (a tie) and 13 have ``D_b = 0.5``. For the gamma null
        (observed 1) the exceedances are 4, so ``p = (1 + 4 + 2) / 20`` and
        without the failed ones ``5 / 18``. For the inverse Gaussian null the
        statistic is ``-D_b`` against the observed ``-1``: 14 replicates are at
        least ``-1`` (the 13 and the tie), so ``p = (1 + 14 + 2) / 20`` and
        ``15 / 18``. A swapped sign gives other counts.

        References:
            [EQ-MEAS-TRC-141].

        """
        diffs = [2.0] * 3 + [1.0] + [0.5] * 13
        script: list[object] = []
        it = iter(diffs)
        for i in range(19):
            if i in (2, 11):
                script.append(None)
            else:
                v = next(it)
                script.append(
                    (SimpleNamespace(loglik=-10.0), SimpleNamespace(loglik=-10.0 + v))
                )
        with mock.patch.object(module, "_fit_pair", side_effect=script):
            g = module._direction(
                "gamma", self.groups, self.grid, 1.0, 2.0, 1.8, 0.8, True, 19, 1
            )
        self.assertEqual((g.n_failed, g.n_exceed, g.n_boot), (2, 4, 19))
        self.assertEqual(len(g.replicates), 17)
        self.assertEqual(g.p_value, 7.0 / 20.0)
        self.assertEqual(g.p_value_excluding_failed, 5.0 / 18.0)
        self.assertEqual(g.statistic, 1.0)
        self.assertEqual(g.min_p_from_failures, 3.0 / 20.0)
        self.assertTrue(g.computed)
        script2 = list(script)
        with mock.patch.object(module, "_fit_pair", side_effect=script2):
            i = module._direction(
                "inverse_gaussian",
                self.groups,
                self.grid,
                -1.0,
                2.0,
                1.8,
                0.8,
                True,
                19,
                1,
            )
        self.assertEqual((i.n_failed, i.n_exceed), (2, 14))
        self.assertEqual(i.p_value, 17.0 / 20.0)
        self.assertEqual(i.p_value_excluding_failed, 15.0 / 18.0)
        self.assertTrue(all(v <= 0.0 for v in i.replicates))

    def test_real_failure_is_counted(self) -> None:
        """Data that no fit can use fail the replicate, with no exception.

        Right-censored records only carry no information about the shape, so
        the fit without frailty raises and ``_fit_pair`` returns ``None``.

        References:
            [EQ-MEAS-TRC-141].

        """
        censored = [[R(4.0, math.inf)] * 3 for _ in range(3)]
        self.assertIsNone(module._fit_pair(censored))
        out = module._direction(
            "gamma",
            module._canonical(censored, self.grid),
            self.grid,
            0.0,
            2.0,
            1.8,
            0.5,
            True,
            2,
            1,
        )
        # the template is all censored at 4, simulated records are not, so
        # only the counting is checked here
        self.assertEqual(out.n_failed + len(out.replicates), 2)


class PublicTestTests(unittest.TestCase):
    """The public test: one run with ``B = 19`` and the refusals."""

    @classmethod
    def setUpClass(cls) -> None:
        """Run the test once on 6 groups of 3 records (checks at 2 and 4).

        References:
            [EQ-MEAS-TRC-140].

        """
        cls.data = simulate_frailty_groups(
            random.Random(21), template(6, 3, COARSE), COARSE, "gamma", 2.0, 1.8, 0.8
        )
        cls.result = frailty_law_bootstrap_test(cls.data, COARSE, n_boot=19, seed=4)

    def test_difference_is_that_of_the_two_public_fits(self) -> None:
        """``D`` equals the difference of the log-likelihoods of the fits.

        ``compare_frailty_laws`` fits the groups in the order given and the
        test in canonical order, so the agreement is to the stopping rule of
        the fits (the scores are below 1e-6), taken as 1e-8 here.

        References:
            [EQ-MEAS-TRC-123], [EQ-MEAS-TRC-140].

        """
        res = self.result
        cmp = compare_frailty_laws(self.data)
        self.assertLess(abs(res.difference - cmp.loglik_difference), 1e-8)
        self.assertEqual(res.difference, res.loglik_inverse_gaussian - res.loglik_gamma)
        self.assertEqual(res.gamma_null.statistic, res.difference)
        self.assertEqual(res.inverse_gaussian_null.statistic, -res.difference)
        self.assertEqual((res.n_groups, res.n_records), (6, 18))

    def test_p_values_follow_the_counts(self) -> None:
        """Each p-value is the formula applied to its stored replicates.

        References:
            [EQ-MEAS-TRC-141].

        """
        for d in (self.result.gamma_null, self.result.inverse_gaussian_null):
            self.assertEqual(d.n_boot, 19)
            self.assertEqual(len(d.replicates) + d.n_failed, 19)
            self.assertEqual(d.n_exceed, sum(v >= d.statistic for v in d.replicates))
            self.assertEqual(d.p_value, (1.0 + d.n_exceed + d.n_failed) / 20.0)
            self.assertEqual(
                d.p_value_excluding_failed,
                (1.0 + d.n_exceed) / (len(d.replicates) + 1.0),
            )
            self.assertGreaterEqual(d.p_value, 1.0 / 20.0)
            self.assertLessEqual(d.p_value, 1.0)
            self.assertGreaterEqual(d.p_value, d.p_value_excluding_failed - 1e-15)
            self.assertTrue(all(math.isfinite(v) for v in d.replicates))
        gamma_fit = self.result.gamma_fit
        self.assertEqual(self.result.gamma_null.null_theta, gamma_fit.theta)
        self.assertEqual(
            self.result.inverse_gaussian_null.null_theta,
            self.result.inverse_gaussian_fit.theta,
        )

    def test_outcome_and_notes(self) -> None:
        """The outcome names the nulls rejected; the notes say what is true.

        References:
            [EQ-MEAS-TRC-140].

        """
        res = self.result
        for pg, pi, want in (
            (0.05, 0.05, "both rejected"),
            (0.05, 0.5, "only the gamma null rejected"),
            (0.5, 0.05, "only the inverse Gaussian null rejected"),
            (0.5, 0.5, "neither rejected"),
            (0.1, 0.1, "both rejected"),
        ):
            fake = replace(
                res,
                gamma_null=replace(res.gamma_null, p_value=pg),
                inverse_gaussian_null=replace(res.inverse_gaussian_null, p_value=pi),
            )
            self.assertEqual(fake.outcome(0.1), want)
        self.assertIn("both can reject", res.notes[0])
        failed = res.gamma_null.n_failed
        self.assertEqual(any("gamma null failed" in n for n in res.notes), failed > 0)
        for bad in (0.0, 1.0, math.nan):
            with self.assertRaises(ValueError):
                res.outcome(bad)

    def test_observed_edge_fit_is_not_simulated(self) -> None:
        """An inverse Gaussian fit at the edge 1e3 gives no p-value.

        The first data set of 10 groups of 3 records from a gamma frailty with
        ``theta = 3`` (``random.Random(555)``) has an inverse Gaussian maximum
        at the edge ``theta = 1e3`` with ``converged = False``. Nothing is
        simulated (``_direction`` is patched to fail if called), both
        p-values are NaN, the outcome says so and a note names the edge.

        References:
            [EQ-MEAS-TRC-140].

        """
        data = simulate_frailty_groups(
            random.Random(555), template(10, 3), CHECKS, "gamma", 2.0, 1.8, 3.0
        )
        with mock.patch.object(module, "_direction", side_effect=AssertionError):
            res = frailty_law_bootstrap_test(data, CHECKS, n_boot=19, seed=1)
        self.assertFalse(res.inverse_gaussian_fit.converged)
        self.assertGreater(res.inverse_gaussian_fit.theta, 990.0)
        for d in (res.gamma_null, res.inverse_gaussian_null):
            self.assertFalse(d.computed)
            self.assertTrue(math.isnan(d.p_value))
            self.assertEqual((d.n_failed, len(d.replicates)), (0, 0))
        self.assertEqual(res.outcome(0.1), "not computed for at least one null")
        self.assertTrue(any("upper edge 1e3" in n for n in res.notes))
        self.assertFalse(any("not its maximum" in n for n in res.notes))
        self.assertTrue(res.gamma_null.null_converged)
        self.assertFalse(res.inverse_gaussian_null.null_converged)

    def test_note_when_failures_forbid_a_rejection(self) -> None:
        """A note says that the failures allow no p-value below 0.1.

        ``_direction`` is replaced by a stub that reports 5 failed replicates
        of 19 (smallest p-value 6 / 20 = 0.3); the observed fits are real.

        References:
            [EQ-MEAS-TRC-141].

        """
        real = module._direction

        def stub(null_law: str, *args: object) -> module.FrailtyLawDirection:
            """Return a direction with 5 failures.

            Args:
                null_law: The null law.
                *args: The other arguments of ``_direction``.

            Returns:
                The direction.

            References:
                [EQ-MEAS-TRC-141]. No mathematical equation is evaluated.

            """
            return replace(
                real(null_law, *args[:-2], 2, 1),  # type: ignore[arg-type]
                n_failed=5,
                min_p_from_failures=6.0 / 20.0,
            )

        with mock.patch.object(module, "_direction", side_effect=stub):
            res = frailty_law_bootstrap_test(self.data, COARSE, n_boot=19, seed=4)
        self.assertEqual(res.gamma_null.min_p_from_failures, 0.3)
        text = " ".join(res.notes)
        self.assertIn("no p-value below 0.300", text)
        self.assertIn("no rejection at the level 0.1", text)

    def test_refusals(self) -> None:
        """A small ``B``, bad types, NaN or infinity and bad groups are refused.

        References:
            [EQ-MEAS-TRC-140], [EQ-MEAS-TRC-142].

        """
        data = template(2, 2)
        for n_boot in (18, 0, -5, True, 20.0, 100_001):
            with self.assertRaises(ValueError, msg=str(n_boot)):
                frailty_law_bootstrap_test(
                    data,
                    CHECKS,
                    n_boot=n_boot,  # type: ignore[arg-type]
                )
        for seed in (1.5, True):
            with self.assertRaises(ValueError):
                frailty_law_bootstrap_test(
                    data,
                    CHECKS,
                    n_boot=19,
                    seed=seed,  # type: ignore[arg-type]
                )
        for checks in ([], [1.0, math.nan], [1.0, math.inf], [2.0, 1.0], [-1.0, 1.0]):
            with self.assertRaises(ValueError, msg=str(checks)):
                frailty_law_bootstrap_test(data, checks, n_boot=19)
        for bad in (
            [],
            [[R(3.0, 4.0)], []],
            [[R(0.0, 3.0), R(0.5, 4.0)]],
            [[R(0.0, 4.0)]],
        ):
            with self.assertRaises(ValueError):
                frailty_law_bootstrap_test(bad, CHECKS, n_boot=19)
        with self.assertRaises(ValueError):
            frailty_law_bootstrap_test([[R(1.0, 1.0)]], CHECKS, n_boot=19)
        with self.assertRaises(ValueError):
            frailty_law_bootstrap_test([[R(0.0, math.inf)]], CHECKS, n_boot=19)


class StudyTests(unittest.TestCase):
    """The level-study code and a small separation check of the statistic."""

    def test_level_study_runs_and_is_consistent(self) -> None:
        """One small real run: the bookkeeping is consistent (no size claim).

        The study runs on two data sets with ``B = 3`` (the minimum is
        lowered by a patch, the code path being the same) at the level
        ``0.25``. The counts, rates and standard errors must agree with each
        other; nothing is asserted about the size, which is measured in the
        scratch study, and with two data sets no window could fail.

        References:
            [EQ-MEAS-TRC-143].

        """
        with mock.patch.object(module, "_MIN_BOOTSTRAP", 3):
            s = frailty_law_level_study(
                "gamma",
                n_groups=5,
                group_size=3,
                checks=CHECKS,
                eta=2.0,
                beta=1.8,
                theta=0.8,
                n_data=2,
                n_boot=3,
                alpha=0.25,
                seed=12,
            )
        n = s.n_used
        self.assertEqual(s.n_used + s.n_observed_failed, 2)
        self.assertGreaterEqual(n, 1)
        self.assertEqual(s.n_replicates, 3 * (2 * n - s.n_not_computed))
        self.assertLessEqual(s.n_failed_replicates, s.n_replicates)
        for rate, mcse in (
            (s.rate_gamma_null, s.mcse_gamma_null),
            (s.rate_inverse_gaussian_null, s.mcse_inverse_gaussian_null),
        ):
            self.assertAlmostEqual(rate * n, round(rate * n), places=9)
            self.assertAlmostEqual(mcse, math.sqrt(rate * (1.0 - rate) / n))
        self.assertLessEqual(
            s.rate_both, min(s.rate_gamma_null, s.rate_inverse_gaussian_null)
        )
        self.assertAlmostEqual(s.mcse_nominal, math.sqrt(0.25 * 0.75 / n))
        self.assertEqual((s.truth_law, s.n_boot, s.alpha), ("gamma", 3, 0.25))

    def test_level_study_bookkeeping_with_stubbed_tests(self) -> None:
        """Rates, means and counts follow chosen p-values exactly.

        Five data sets with p-values (gamma null, inverse Gaussian null) of
        (0.05, 0.5), (0.05, 0.05), (0.5, 0.5), (not computed, 0.05) and a
        data set whose fit raises. At the level 0.1 each null is rejected in
        2 of 4 used data sets, both in 1, the mean p-values are 0.2 over the
        three computed gamma values and 0.275 over four, and one direction
        was not computed. An always-rejecting or never-rejecting study fails.

        References:
            [EQ-MEAS-TRC-143].

        """

        def result(pg: float, pi: float, fg: int, fi: int) -> SimpleNamespace:
            """Return a stub of a test result.

            Args:
                pg: p-value of the gamma null (NaN: not computed).
                pi: p-value of the inverse Gaussian null.
                fg: Failed replicates of the gamma null.
                fi: Failed replicates of the inverse Gaussian null.

            Returns:
                The stub.

            References:
                [EQ-MEAS-TRC-143]. No mathematical equation is evaluated.

            """
            return SimpleNamespace(
                gamma_null=SimpleNamespace(
                    p_value=pg, n_failed=fg, computed=not math.isnan(pg)
                ),
                inverse_gaussian_null=SimpleNamespace(
                    p_value=pi, n_failed=fi, computed=True
                ),
            )

        script = [
            result(0.05, 0.5, 1, 2),
            result(0.05, 0.05, 0, 0),
            result(0.5, 0.5, 3, 4),
            result(math.nan, 0.05, 0, 1),
            ValueError("fit failed"),
        ]
        kwargs = {
            "n_groups": 2,
            "group_size": 2,
            "checks": CHECKS,
            "eta": 2.0,
            "beta": 1.8,
            "theta": 0.5,
            "n_boot": 19,
            "alpha": 0.1,
            "seed": 3,
        }
        with mock.patch.object(
            module, "frailty_law_bootstrap_test", side_effect=script
        ):
            s = frailty_law_level_study("gamma", n_data=5, **kwargs)  # type: ignore[arg-type]
        self.assertEqual((s.n_used, s.n_observed_failed), (4, 1))
        self.assertEqual(s.rate_gamma_null, 0.5)
        self.assertEqual(s.rate_inverse_gaussian_null, 0.5)
        self.assertEqual(s.rate_both, 0.25)
        self.assertAlmostEqual(s.mean_p_gamma_null, 0.2)
        self.assertAlmostEqual(s.mean_p_inverse_gaussian_null, 0.275)
        self.assertEqual(s.n_not_computed, 1)
        self.assertEqual(s.n_failed_replicates, 1 + 2 + 3 + 4 + 1)
        self.assertEqual(s.n_replicates, 7 * 19)
        self.assertAlmostEqual(s.mcse_nominal, math.sqrt(0.1 * 0.9 / 4))
        # a study in which every data set fails is refused, not rates of zero
        with mock.patch.object(
            module, "frailty_law_bootstrap_test", side_effect=ValueError("x")
        ):
            with self.assertRaises(ValueError):
                frailty_law_level_study("gamma", n_data=2, **kwargs)  # type: ignore[arg-type]

    def test_study_refusals(self) -> None:
        """Bad arguments of the study are refused before any fit.

        References:
            [EQ-MEAS-TRC-143].

        """
        base: dict[str, object] = {
            "n_groups": 3,
            "group_size": 2,
            "checks": CHECKS,
            "eta": 2.0,
            "beta": 1.8,
            "theta": 0.5,
            "n_data": 2,
            "n_boot": 19,
        }
        for key, value in (
            ("n_boot", 18),
            ("n_data", 0),
            ("n_groups", 0),
            ("group_size", 17),
            ("eta", math.nan),
            ("beta", math.inf),
            ("theta", math.nan),
            ("theta", -1.0),
            ("alpha", 0.0),
            ("alpha", math.nan),
            ("checks", [1.0, math.nan]),
        ):
            args = dict(base)
            args[key] = value
            with self.assertRaises(ValueError, msg=f"{key}={value}"):
                frailty_law_level_study("gamma", **args)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            frailty_law_level_study("normal", **base)  # type: ignore[arg-type]

    def test_statistic_separates_the_two_laws(self) -> None:
        """``D`` is larger on average for inverse Gaussian data than for gamma.

        Four data sets of 10 groups of 3 records from each law with ``theta =
        3`` (seeded); the difference of the mean ``D`` is compared with its
        standard error. This is a small guard on the orientation of the
        statistic and on the sampler, not an estimate of power.

        References:
            [EQ-MEAS-TRC-140].

        """
        means = {}
        ses = {}
        for law in ("gamma", "inverse_gaussian"):
            rng = random.Random(5)
            ds = []
            for _ in range(4):
                data = simulate_frailty_groups(
                    rng, template(10, 3), CHECKS, law, 2.0, 1.8, 3.0
                )
                pair = module._fit_pair(data)
                if pair is not None:
                    ds.append(pair[1].loglik - pair[0].loglik)
            self.assertGreaterEqual(len(ds), 3)
            means[law] = statistics.fmean(ds)
            ses[law] = statistics.stdev(ds) / math.sqrt(len(ds))
        gap = means["inverse_gaussian"] - means["gamma"]
        se = math.hypot(ses["gamma"], ses["inverse_gaussian"])
        self.assertGreater(gap, 0.0)
        self.assertGreater(gap, 1.0 * se)


if __name__ == "__main__":
    unittest.main()
