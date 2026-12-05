"""Tests for lot risks when the measurement error is not normal.

The stored values come from the fixture ``FX-14-GLOBAL-RISK`` of the measurement roadmap
(``docs/research/measurement-roadmap/20_ORACLE_FIXTURES.md``: process N(10, 1),
tolerance [8, 12], measurement standard uncertainty 0.25, acceptance [8.5, 11.5]) and
are compared within half a unit of the last stored digit. The lot risks for a Student-t
or rectangular error have no stored value: each is checked against a formula recomputed
here by another route (the single-item risks of
``uncertis.engineering.risk.global_risks_nonnormal`` and their powers, the normal-error
lot and pair risks of ``uncertis.engineering.risk.lot_global_risks`` and
``uncertis.engineering.risk.pair_global_risks``, a closed form for a rectangular error
(a normal density against a piecewise linear function), the limit of large degrees of
freedom and a seeded simulation within four standard errors), never used as an expected
value.

References:
    [EQ-MEAS-CONF-072], [EQ-MEAS-CONF-073], [REF-JCGM-106-2012].

"""

from __future__ import annotations

import math
import random
import unittest
from statistics import NormalDist

from uncertis.engineering.risk import (
    LotModel,
    NonNormalLotRisks,
    PairModel,
    global_risks_nonnormal,
    lot_global_risks,
    lot_risks_nonnormal,
    normal_error,
    pair_global_risks,
    student_t_error,
    uniform_error,
)
from uncertis.engineering.risk.conformity.scalar import _legendre_rule
from uncertis.numerics import integrate

_STANDARD = NormalDist()
LIMITS = {"lower": 8.0, "upper": 12.0, "accept_lower": 8.5, "accept_upper": 11.5}


def half_unit(text: str) -> float:
    """Return half a unit of the last digit of a stored decimal.

    Args:
        text: The decimal as written.

    Returns:
        ``0.5 * 10^-decimals``.

    References:
        [REF-JCGM-106-2012]. No mathematical equation is evaluated.

    """
    decimals = len(text.split(".")[1]) if "." in text else 0
    return 0.5 * 10.0 ** (-decimals)


def ramp_mean(c: float, m: float, s: float) -> float:
    """Return ``E[(c - Q)^+]`` for ``Q ~ N(m, s^2)``.

    Args:
        c: Threshold.
        m: Mean.
        s: Standard deviation.

    Returns:
        ``(c - m) Phi(d) + s phi(d)`` with ``d = (c - m) / s``.

    References:
        [EQ-MEAS-CONF-072]. The expected positive part of a normal variable,
        recomputed here.

    """
    d = (c - m) / s
    return (c - m) * _STANDARD.cdf(d) + s * _STANDARD.pdf(d)


def uniform_accept(m: float, s: float, half: float, lo: float, hi: float) -> float:
    """Return ``P(accept)`` of one item with a rectangular error in closed form.

    ``P(accept | q) = G((hi - q + half) / (2 half)) - G((lo - q + half) /
    (2 half))`` with ``G`` the clip to ``[0, 1]``, a difference of two ramps,
    so its mean under ``q ~ N(m, s^2)`` is a difference of expected positive
    parts (derived here).

    Args:
        m: Mean of the true value.
        s: Standard deviation of the true value.
        half: Half-width of the rectangular error.
        lo: Lower acceptance limit.
        hi: Upper acceptance limit.

    Returns:
        The probability that the reading lies in ``[lo, hi]``.

    References:
        [EQ-MEAS-CONF-072].

    """

    def ramp(x0: float) -> float:
        """Return ``E[G((x0 + half - Q) / (2 half))]``.

        References:
            [EQ-MEAS-CONF-072].

        """
        return (ramp_mean(x0 + half, m, s) - ramp_mean(x0 - half, m, s)) / (2.0 * half)

    return ramp(hi) - ramp(lo)


def uniform_lot_accept(
    items: int,
    mu: float,
    sd: float,
    rho: float,
    half: float,
    lo: float,
    hi: float,
) -> float:
    """Return ``P(accept lot)`` for a rectangular error by a dense rule.

    Args:
        items: Lot size.
        mu: Process mean.
        sd: Process standard deviation.
        rho: Common correlation of the true values.
        half: Half-width of the rectangular error.
        lo: Lower acceptance limit.
        hi: Upper acceptance limit.

    Returns:
        ``E[a(c)^k]`` over the common factor with the closed-form ``a(c)``,
        integrated by a 160-node Gauss-Legendre rule on each of 18 panels.

    References:
        [EQ-MEAS-CONF-072].

    """
    if rho == 0.0:
        return uniform_accept(mu, sd, half, lo, hi) ** items
    nodes, weights = _legendre_rule(160)
    total = 0.0
    for p in range(18):
        a = -9.0 + p
        for x, w in zip(nodes, weights, strict=True):
            c = a + 0.5 * (x + 1.0)
            m = mu + sd * math.sqrt(rho) * c
            s = sd * math.sqrt(1.0 - rho)
            total += (
                0.5
                * w
                * _STANDARD.pdf(c)
                * (uniform_accept(m, s, half, lo, hi) ** items)
            )
    return total


def simulate(
    items: int,
    mu: float,
    sd: float,
    rho: float,
    draw_error: str,
    scale: float,
    dof: float,
    draws: int,
    seed: int,
) -> dict[str, tuple[float, float]]:
    """Simulate lots and return estimates with their standard errors.

    Args:
        items: Lot size.
        mu: Process mean.
        sd: Process standard deviation.
        rho: Common correlation of the true values.
        draw_error: ``"t"`` or ``"uniform"``.
        scale: Standard deviation of the error.
        dof: Degrees of freedom of the Student-t error.
        draws: Number of lots.
        seed: Seed of the generator.

    Returns:
        ``(estimate, standard error)`` of ``accept``, ``conform``, ``joint``,
        ``consumer`` and ``producer`` for the limits of ``LIMITS``.

    References:
        [EQ-MEAS-CONF-072]. Direct simulation of the model, used only as an
        independent check.

    """
    rng = random.Random(seed)
    counts = {key: 0 for key in ("accept", "conform", "joint", "consumer", "producer")}
    t_scale = scale * math.sqrt((dof - 2.0) / dof)
    half = scale * math.sqrt(3.0)
    for _ in range(draws):
        common = rng.gauss(0.0, 1.0)
        acc = con = True
        for _ in range(items):
            q = mu + sd * (
                math.sqrt(rho) * common + math.sqrt(1.0 - rho) * rng.gauss(0.0, 1.0)
            )
            if draw_error == "t":
                e = (
                    t_scale
                    * rng.gauss(0.0, 1.0)
                    / math.sqrt(rng.gammavariate(dof / 2.0, 2.0) / dof)
                )
            else:
                e = rng.uniform(-half, half)
            acc = acc and LIMITS["accept_lower"] <= q + e <= LIMITS["accept_upper"]
            con = con and LIMITS["lower"] <= q <= LIMITS["upper"]
        counts["accept"] += acc
        counts["conform"] += con
        counts["joint"] += acc and con
        counts["consumer"] += acc and not con
        counts["producer"] += con and not acc
    out = {}
    for key, c in counts.items():
        p = c / draws
        out[key] = (p, math.sqrt(p * (1.0 - p) / draws))
    return out


class SingleItem(unittest.TestCase):
    """One item: the stored fixture and the single-item risks."""

    def test_fx_14_global_risk_stored_values(self) -> None:
        """FX-14-GLOBAL-RISK: normal error, risks without and with a guard band."""
        wide = lot_risks_nonnormal(
            1, 10.0, 1.0, normal_error(0.25), lower=8.0, upper=12.0
        )
        guarded = lot_risks_nonnormal(1, 10.0, 1.0, normal_error(0.25), **LIMITS)
        stored = (
            (wide.consumer_risk, "0.008006084834"),
            (wide.producer_risk, "0.01485088421"),
            (wide.conditional_consumer_risk, "0.008448312275"),
            (guarded.consumer_risk, "0.0001946147747"),
            (guarded.producer_risk, "0.1003044463"),
        )
        for value, text in stored:
            with self.subTest(text=text):
                self.assertAlmostEqual(value, float(text), delta=half_unit(text))

    def test_k1_equals_single_item_risks_for_every_law_and_correlation(self) -> None:
        """One item: equal to global_risks_nonnormal at 1e-10, whatever rho."""
        laws = (
            student_t_error(0.25, 5.0),
            student_t_error(0.4, 3.2),
            uniform_error(0.3),
        )
        for law in laws:
            ref = global_risks_nonnormal(10.0, 1.0, law, **LIMITS)
            for rho in (0.0, 0.35, 0.8):
                got = lot_risks_nonnormal(
                    1, 10.0, 1.0, law, process_correlation=rho, **LIMITS
                )
                with self.subTest(kind=law.kind, sd=law.sd, rho=rho):
                    self.assertAlmostEqual(
                        got.consumer_risk, ref.consumer_risk, delta=1e-10
                    )
                    self.assertAlmostEqual(
                        got.producer_risk, ref.producer_risk, delta=1e-10
                    )
                    self.assertAlmostEqual(
                        got.probability_accept, ref.probability_accept, delta=1e-10
                    )
                    self.assertAlmostEqual(
                        got.probability_all_conforming,
                        ref.probability_conforming,
                        delta=1e-10,
                    )

    def test_independent_items_are_powers_of_the_single_item_results(self) -> None:
        """With rho = 0 the lot probabilities are k-th powers of the item ones."""
        for law in (student_t_error(0.3, 4.5), uniform_error(0.35)):
            ref = global_risks_nonnormal(10.0, 1.0, law, **LIMITS)
            both = ref.probability_accept - ref.consumer_risk
            for k in (2, 4):
                got = lot_risks_nonnormal(k, 10.0, 1.0, law, **LIMITS)
                with self.subTest(kind=law.kind, k=k):
                    self.assertAlmostEqual(
                        got.probability_accept, ref.probability_accept**k, delta=1e-12
                    )
                    self.assertAlmostEqual(
                        got.probability_all_conforming,
                        ref.probability_conforming**k,
                        delta=1e-12,
                    )
                    self.assertAlmostEqual(
                        got.accept_and_all_conforming, both**k, delta=1e-12
                    )
                    self.assertAlmostEqual(
                        got.consumer_risk,
                        ref.probability_accept**k - both**k,
                        delta=1e-12,
                    )
                    self.assertAlmostEqual(
                        got.producer_risk,
                        ref.probability_conforming**k - both**k,
                        delta=1e-12,
                    )

    def test_rectangular_acceptance_against_the_closed_form(self) -> None:
        """A rectangular error: P(accept) of the lot by the closed ramp formula."""
        half = 0.4 * math.sqrt(3.0)
        for k, rho in ((1, 0.0), (3, 0.0), (1, 0.5), (3, 0.5), (4, 0.85)):
            ref = uniform_lot_accept(k, 10.0, 1.0, rho, half, 8.5, 11.5)
            got = lot_risks_nonnormal(
                k,
                10.0,
                1.0,
                uniform_error(0.4),
                process_correlation=rho,
                order=16,
                **LIMITS,
            )
            with self.subTest(k=k, rho=rho):
                self.assertAlmostEqual(got.probability_accept, ref, delta=1e-11)


def adaptive_lot_probabilities(
    items: int, rho: float, error_sd: float
) -> tuple[float, float]:
    """Return ``(P(accept), P(accept and conform))`` of a lot, normal error.

    Each single-item integral over the true value uses the adaptive rule of
    ``uncertis.numerics.integrate`` and the common factor a 16-node
    Gauss-Legendre rule on 8 panels of width 2, an assembly that shares no
    code with the grid of ``lot_risks_nonnormal`` (derived here).

    Args:
        items: Lot size.
        rho: Common correlation of the true values.
        error_sd: Standard deviation of the normal error.

    Returns:
        The two probabilities for the process N(10, 1) and the limits of
        ``LIMITS``.

    References:
        [EQ-MEAS-CONF-072].

    """
    s_w = math.sqrt(1.0 - rho)
    nodes, weights = _legendre_rule(16)
    p_acc = p_joint = 0.0
    for panel in range(8):
        for x, w in zip(nodes, weights, strict=True):
            c = -8.0 + 2.0 * panel + (x + 1.0)
            m = 10.0 + math.sqrt(rho) * c

            def f(q: float, m: float = m) -> float:
                """Return the density of the true value times P(accept | q).

                References:
                    [EQ-MEAS-CONF-072].

                """
                accept = _STANDARD.cdf((11.5 - q) / error_sd) - _STANDARD.cdf(
                    (8.5 - q) / error_sd
                )
                return _STANDARD.pdf((q - m) / s_w) / s_w * accept

            a = integrate(f, m - 12 * s_w, m + 12 * s_w, abs_tol=1e-16, rel_tol=1e-13)
            lo, hi = max(8.0, m - 12 * s_w), min(12.0, m + 12 * s_w)
            b = (
                integrate(f, lo, hi, abs_tol=1e-16, rel_tol=1e-13).value
                if lo < hi
                else 0.0
            )
            weight = w * _STANDARD.pdf(c)
            p_acc += weight * a.value**items
            p_joint += weight * b**items
    return p_acc, p_joint


class NormalLimit(unittest.TestCase):
    """The normal error and the limit of large degrees of freedom."""

    def test_correlated_lot_against_adaptive_integration(self) -> None:
        """Three items with rho = 0.5: equal to a code-independent assembly."""
        p_acc, p_joint = adaptive_lot_probabilities(3, 0.5, 0.25)
        got = lot_risks_nonnormal(
            3, 10.0, 1.0, normal_error(0.25), process_correlation=0.5, **LIMITS
        )
        self.assertAlmostEqual(got.probability_accept, p_acc, delta=1e-12)
        self.assertAlmostEqual(got.accept_and_all_conforming, p_joint, delta=1e-12)
        self.assertAlmostEqual(got.consumer_risk, p_acc - p_joint, delta=1e-12)

    def test_normal_error_equals_the_normal_lot_and_pair_results(self) -> None:
        """A normal error: equal to lot_global_risks and pair_global_risks."""
        for k, rho in ((3, 0.0), (5, 0.0)):
            model = LotModel.exchangeable(
                k,
                process_mean=10.0,
                process_sd=1.0,
                process_correlation=rho,
                error_sd=0.25,
                error_correlation=0.0,
            )
            ref = lot_global_risks(model, **LIMITS)
            got = lot_risks_nonnormal(k, 10.0, 1.0, normal_error(0.25), **LIMITS)
            with self.subTest(k=k):
                self.assertAlmostEqual(
                    got.consumer_risk, ref.consumer_risk, delta=1e-10
                )
                self.assertAlmostEqual(
                    got.producer_risk, ref.producer_risk, delta=1e-10
                )
                self.assertAlmostEqual(
                    got.probability_accept, ref.probability_accept, delta=1e-10
                )
        pair = pair_global_risks(
            PairModel((10.0, 10.0), (1.0, 1.0), 0.5, (0.25, 0.25), 0.0), **LIMITS
        )
        got2 = lot_risks_nonnormal(
            2, 10.0, 1.0, normal_error(0.25), process_correlation=0.5, **LIMITS
        )
        self.assertAlmostEqual(got2.consumer_risk, pair.consumer_risk, delta=1e-9)
        self.assertAlmostEqual(got2.producer_risk, pair.producer_risk, delta=1e-9)
        self.assertAlmostEqual(
            got2.accept_and_all_conforming, pair.accept_and_both_conforming, delta=1e-9
        )
        # a correlated lot of three: the lattice rule of lot_global_risks is only
        # accurate to its own error estimate, which brackets the difference
        model = LotModel.exchangeable(
            3,
            process_mean=10.0,
            process_sd=1.0,
            process_correlation=0.5,
            error_sd=0.25,
            error_correlation=0.0,
        )
        lattice = lot_global_risks(model, **LIMITS)
        got3 = lot_risks_nonnormal(
            3, 10.0, 1.0, normal_error(0.25), process_correlation=0.5, **LIMITS
        )
        self.assertLess(
            abs(got3.consumer_risk - lattice.consumer_risk), lattice.error_estimate
        )

    def test_student_t_tends_to_the_normal_error_at_rate_one_over_dof(self) -> None:
        """Large degrees of freedom: the risks tend to the normal ones as 1 / dof."""
        k, rho = 3, 0.5
        ref = lot_risks_nonnormal(
            k, 10.0, 1.0, normal_error(0.25), process_correlation=rho, **LIMITS
        )
        previous: tuple[float, float, float] | None = None
        for dof in (100.0, 1000.0, 10000.0, 100000.0):
            got = lot_risks_nonnormal(
                k,
                10.0,
                1.0,
                student_t_error(0.25, dof),
                process_correlation=rho,
                **LIMITS,
            )
            diffs = (
                got.consumer_risk - ref.consumer_risk,
                got.producer_risk - ref.producer_risk,
                got.probability_accept - ref.probability_accept,
            )
            with self.subTest(dof=dof):
                for d in diffs:
                    self.assertLess(abs(d), 2e-3 / dof)
                if previous is not None:
                    for d, d_prev in zip(diffs, previous, strict=True):
                        if abs(d_prev) > 1e-9:
                            self.assertGreater(d_prev / d, 9.0)
                            self.assertLess(d_prev / d, 11.0)
            previous = diffs
        last = lot_risks_nonnormal(
            k, 10.0, 1.0, student_t_error(0.25, 1e8), process_correlation=rho, **LIMITS
        )
        self.assertAlmostEqual(last.consumer_risk, ref.consumer_risk, delta=1e-10)
        self.assertAlmostEqual(last.producer_risk, ref.producer_risk, delta=1e-10)

    def test_heavy_tails_change_the_risks_visibly(self) -> None:
        """Three degrees of freedom: a visible change from the normal error."""
        normal = lot_risks_nonnormal(
            3, 10.0, 1.0, normal_error(0.4), process_correlation=0.3, **LIMITS
        )
        heavy = lot_risks_nonnormal(
            3, 10.0, 1.0, student_t_error(0.4, 3.0), process_correlation=0.3, **LIMITS
        )
        self.assertGreater(abs(heavy.consumer_risk - normal.consumer_risk), 1e-4)
        self.assertGreater(abs(heavy.producer_risk - normal.producer_risk), 1e-3)


class Simulation(unittest.TestCase):
    """Seeded simulation of lots."""

    def check(
        self, got: NonNormalLotRisks, sim: dict[str, tuple[float, float]]
    ) -> None:
        """Compare the five probabilities with a simulation within 4 SE.

        Args:
            got: The result of lot_risks_nonnormal.
            sim: The simulated estimates and standard errors.

        References:
            [EQ-MEAS-CONF-073].

        """
        exact = {
            "accept": got.probability_accept,
            "conform": got.probability_all_conforming,
            "joint": got.accept_and_all_conforming,
            "consumer": got.consumer_risk,
            "producer": got.producer_risk,
        }
        for key, value in exact.items():
            est, se = sim[key]
            with self.subTest(key=key):
                self.assertLess(abs(est - value), 4.0 * se)

    def test_student_t_lot_against_simulation(self) -> None:
        """Student-t error with 4 degrees of freedom, 3 correlated items."""
        got = lot_risks_nonnormal(
            3,
            10.0,
            1.0,
            student_t_error(0.5, 4.0),
            process_correlation=0.4,
            **LIMITS,
        )
        self.check(got, simulate(3, 10.0, 1.0, 0.4, "t", 0.5, 4.0, 40_000, 20261203))

    def test_rectangular_lot_against_simulation(self) -> None:
        """Rectangular error, 4 independent items."""
        got = lot_risks_nonnormal(4, 10.0, 1.0, uniform_error(0.6), **LIMITS)
        self.check(got, simulate(4, 10.0, 1.0, 0.0, "uniform", 0.6, 3.0, 40_000, 77))

    def test_risks_grow_with_the_lot_size_and_conditional_risk_is_a_ratio(self) -> None:
        """Larger lots are accepted less often and the conditional risk divides."""
        law = student_t_error(0.4, 6.0)
        accepted = []
        for k in (1, 2, 4, 8):
            got = lot_risks_nonnormal(
                k, 10.0, 1.0, law, process_correlation=0.2, **LIMITS
            )
            accepted.append(got.probability_accept)
            self.assertAlmostEqual(
                got.conditional_consumer_risk,
                got.consumer_risk / got.probability_accept,
                delta=1e-15,
            )
            self.assertAlmostEqual(
                got.consumer_risk,
                got.probability_accept - got.accept_and_all_conforming,
                delta=1e-15,
            )
            self.assertEqual(got.items, k)
        for a, b in zip(accepted[:-1], accepted[1:], strict=True):
            self.assertGreater(a, b)


class Validation(unittest.TestCase):
    """Inputs that must be refused."""

    def test_invalid_inputs(self) -> None:
        """Out-of-range values raise ValueError."""
        law = student_t_error(0.25, 5.0)
        bad = (
            {"items": 0},
            {"items": 2.5},
            {"process_sd": 0.0},
            {"process_correlation": 1.0},
            {"process_correlation": -0.1},
            {"order": 1},
            {"lower": None, "upper": None, "accept_lower": None, "accept_upper": None},
            {"lower": 12.0, "upper": 8.0},
            {"max_nodes": 10},
            {"accept_lower": float("nan")},
            {"accept_upper": float("nan")},
        )
        for change in bad:
            args = {
                "items": 2,
                "process_mean": 10.0,
                "process_sd": 1.0,
                "error": law,
                **LIMITS,
            }
            args.update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                lot_risks_nonnormal(**args)  # type: ignore[arg-type]

    def test_one_sided_limits(self) -> None:
        """An upper limit only: the lot risks stay probabilities."""
        got = lot_risks_nonnormal(
            3, 10.0, 1.0, student_t_error(0.5, 5.0), upper=11.5, accept_upper=11.0
        )
        self.assertTrue(0.0 < got.probability_accept < 1.0)
        self.assertGreater(got.consumer_risk, 0.0)
        self.assertGreater(got.producer_risk, 0.0)


if __name__ == "__main__":
    unittest.main()
