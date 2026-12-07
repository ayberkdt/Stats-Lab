"""Refusals and degenerate cases of the epistemic common-cause analysis.

Expected values are independent of the routine under test: the exact moments
for an uncertain total failure probability are compared with the adaptive
quadrature of the system reliability over the law of that total (the system is
rebuilt at every value of the total, so no code of the epistemic analysis is
involved); a system whose components cannot fail has reliability 1 for every
parameter, hence variance 0 and zero variance shares; a system whose
components always fail has reliability 0. The remaining cases are refusals,
checked by exception type and a fragment of the message that names the reason.
"""

from __future__ import annotations

import math
import unittest

from uncertis.engineering.systems import (
    AlphaFactorGroup,
    BetaFactorGroup,
    FixedProbability,
    MultipleGreekLetterGroup,
    SystemModel,
    ccf_interval_bounds,
    ccf_parameter_uncertainty,
    k_out_of_n,
    series,
)
from uncertis.engineering.systems.epistemic_ccf import _direction
from uncertis.numerics import integrate
from uncertis.stats.distributions import Beta, Uniform

NAMES = ("A", "B", "C")


def _system(group: object, p: float = 0.99, basis: str = "probability") -> SystemModel:
    """Return a 2-of-3 system whose members form ``group``."""
    return SystemModel(
        k_out_of_n(2, *NAMES),
        {name: FixedProbability(p) for name in NAMES},
        [group],  # type: ignore[list-item]
        ccf_basis=basis,  # type: ignore[arg-type]
    )


class _NoDensity:
    """A uniform law on [0, 1] that offers no ``pdf``."""

    mean = 0.5
    variance = 1.0 / 12.0

    def cdf(self, x: float) -> float:
        """Return the distribution function."""
        return min(max(x, 0.0), 1.0)

    def quantile(self, u: float) -> float:
        """Return the quantile function."""
        return u


class ArgumentTests(unittest.TestCase):
    """Argument checks that precede any computation."""

    def setUp(self) -> None:
        """Build the nominal system and a law."""
        self.system = _system(BetaFactorGroup(NAMES, 0.1))
        self.law = Beta(2.0, 18.0)

    def test_measure_and_time(self) -> None:
        """Unknown measure, a bool time, a negative time and an infinite time."""
        with self.assertRaisesRegex(ValueError, "measure must be"):
            ccf_parameter_uncertainty(
                self.system, 1.0, {(0, "beta"): self.law}, measure="mean"
            )
        with self.assertRaisesRegex(TypeError, "real number"):
            ccf_parameter_uncertainty(self.system, True, {(0, "beta"): self.law})
        for bad in (-1.0, math.inf):
            with self.subTest(t=bad):
                with self.assertRaisesRegex(ValueError, "finite and non-negative"):
                    ccf_parameter_uncertainty(self.system, bad, {(0, "beta"): self.law})

    def test_system_type(self) -> None:
        """A plain structure is not a system model."""
        with self.assertRaisesRegex(TypeError, "SystemModel"):
            ccf_parameter_uncertainty(
                series("A", "B"),
                1.0,
                {(0, "beta"): self.law},  # type: ignore[arg-type]
            )

    def test_group_members_need_equal_failure_probabilities(self) -> None:
        """Members of one group that fail with different probabilities are refused."""
        system = SystemModel(
            k_out_of_n(2, *NAMES),
            {
                "A": FixedProbability(0.99),
                "B": FixedProbability(0.98),
                "C": FixedProbability(0.99),
            },
            [BetaFactorGroup(NAMES, 0.1)],
            ccf_basis="probability",
        )
        with self.assertRaisesRegex(ValueError, "equal failure probabilities"):
            ccf_parameter_uncertainty(system, 1.0, {(0, "beta"): self.law})

    def test_sample_size(self) -> None:
        """Fewer than ten Monte Carlo base samples are refused."""
        with self.assertRaisesRegex(ValueError, "at least 10"):
            ccf_parameter_uncertainty(
                self.system, 1.0, {(0, "beta"): self.law}, samples=9
            )

    def test_law_without_a_required_method(self) -> None:
        """A law must offer ``cdf``, ``quantile``, ``mean`` and ``variance``."""
        with self.assertRaisesRegex(TypeError, "lacks 'cdf'"):
            ccf_parameter_uncertainty(self.system, 1.0, {(0, "beta"): object()})

    def test_interval_arguments(self) -> None:
        """Grid, sample count and the number of interval parameters."""
        box = {(0, "beta"): (0.0, 0.2)}
        with self.assertRaisesRegex(ValueError, "grid must be"):
            ccf_interval_bounds(self.system, 1.0, box, grid=2)
        with self.assertRaisesRegex(ValueError, "samples must be a positive"):
            ccf_interval_bounds(self.system, 1.0, box, samples=0)
        with self.assertRaisesRegex(ValueError, "measure must be"):
            ccf_interval_bounds(self.system, 1.0, box, measure="mean")

    def test_more_than_ten_interval_parameters(self) -> None:
        """Six two-member groups have twelve parameters; eleven intervals fail."""
        names = [f"X{i}" for i in range(12)]
        groups = [
            BetaFactorGroup((names[2 * i], names[2 * i + 1]), 0.1) for i in range(6)
        ]
        system = SystemModel(
            series(*names),
            {n: FixedProbability(0.99) for n in names},
            groups,
            ccf_basis="probability",
        )
        intervals = {(i, "beta"): (0.0, 0.2) for i in range(6)}
        intervals.update({(i, "total"): (0.0, 0.1) for i in range(5)})
        self.assertEqual(len(intervals), 11)
        with self.assertRaisesRegex(ValueError, "at most 10"):
            ccf_interval_bounds(system, 1.0, intervals)

    def test_alpha_factors_must_sum_to_at_most_one(self) -> None:
        """Intervals that allow ``alpha_2 + alpha_3 > 1`` fail at the offending point.

        The scan puts ``alpha_3`` at its midpoint 0.4 while ``alpha_2`` runs
        up to 0.9, so ``0.9 + 0.4 = 1.3`` leaves no room for ``alpha_1``.
        """
        system = _system(AlphaFactorGroup(NAMES, (0.9, 0.06, 0.04)))
        with self.assertRaisesRegex(ValueError, "at most one"):
            ccf_interval_bounds(
                system,
                1.0,
                {(0, "alpha_2"): (0.6, 0.9), (0, "alpha_3"): (0.3, 0.5)},
            )


class ExactTotalTests(unittest.TestCase):
    """Exact moments with an uncertain total failure probability."""

    law = Beta(2.0, 30.0)

    def _quadrature_mean(self, group: object) -> float:
        """Return ``int R(total) f(total) d total``, rebuilding the system."""

        def reliability(total: float) -> float:
            """Return the reliability when the members fail with ``total``."""
            system = SystemModel(
                k_out_of_n(2, *NAMES),
                {name: FixedProbability(1.0 - total) for name in NAMES},
                [group],  # type: ignore[list-item]
                ccf_basis="probability",
            )
            return system.reliability(1.0)

        return integrate(
            lambda x: reliability(x) * self.law.pdf(x), 0.0, 1.0, rel_tol=1e-12
        ).value

    def test_total_alone_for_each_group_type(self) -> None:
        """Beta-factor, MGL and alpha-factor groups with only the total uncertain.

        The exact mean equals the quadrature of the reliability over the law
        of the total to 1e-9; the total is then the only parameter, so it
        carries the whole variance (share 1) but no CCF-parameter variance
        beyond it.
        """
        groups = (
            BetaFactorGroup(NAMES, 0.1),
            MultipleGreekLetterGroup(NAMES, (0.1, 0.3)),
            AlphaFactorGroup(NAMES, (0.9, 0.06, 0.04)),
        )
        for group in groups:
            with self.subTest(group=type(group).__name__):
                result = ccf_parameter_uncertainty(
                    _system(group), 1.0, {(0, "total"): self.law}
                )
                self.assertEqual(result.method, "exact")
                self.assertAlmostEqual(
                    result.mean, self._quadrature_mean(group), delta=1e-9
                )
                self.assertEqual(result.first_order["0:total"], 1.0)
                self.assertEqual(result.ccf_contribution, 0.0)
                self.assertGreater(result.variance, 0.0)

    def test_mgl_partial_parameters(self) -> None:
        """Only gamma uncertain: the beta factor and the total stay nominal.

        The exact path needs polynomial moments; with gamma ~ Beta the mean
        of the reliability equals the quadrature over gamma, rebuilding the
        MGL group at each value.
        """
        law = Beta(3.0, 7.0)

        def reliability(gamma: float) -> float:
            """Return the reliability at gamma."""
            return _system(MultipleGreekLetterGroup(NAMES, (0.1, gamma))).reliability(
                1.0
            )

        expected = integrate(
            lambda g: reliability(g) * law.pdf(g), 0.0, 1.0, rel_tol=1e-12
        ).value
        group = MultipleGreekLetterGroup(NAMES, (0.1, 0.3))
        result = ccf_parameter_uncertainty(_system(group), 1.0, {(0, "gamma"): law})
        self.assertEqual(result.method, "exact")
        self.assertAlmostEqual(result.mean, expected, delta=1e-9)


class DegenerateSystemTests(unittest.TestCase):
    """Systems whose reliability does not depend on the parameters."""

    def test_components_that_cannot_fail_have_no_variance(self) -> None:
        """Reliability is 1 for every beta: variance 0, every share 0.

        The exact path and, for the hazard split, the simulated path both
        report it.
        """
        law = Beta(2.0, 18.0)
        for basis in ("probability", "hazard"):
            with self.subTest(basis=basis):
                system = _system(BetaFactorGroup(NAMES, 0.1), p=1.0, basis=basis)
                result = ccf_parameter_uncertainty(
                    system, 1.0, {(0, "beta"): law}, samples=20
                )
                self.assertEqual(
                    result.method, "exact" if basis == "probability" else "monte-carlo"
                )
                self.assertEqual(result.mean, 1.0)
                self.assertEqual(result.variance, 0.0)
                self.assertEqual(result.first_order["0:beta"], 0.0)
                self.assertEqual(result.ccf_contribution, 0.0)

    def test_components_that_always_fail_in_the_hazard_split(self) -> None:
        """With total 1 the hazard split has no finite rate.

        Every member fails with probability one, so the system fails and the
        reliability is 0 whatever beta is; the same holds for the mean of
        the complement.
        """
        system = _system(BetaFactorGroup(NAMES, 0.1), p=0.0, basis="hazard")
        result = ccf_parameter_uncertainty(
            system, 1.0, {(0, "beta"): Beta(2.0, 18.0)}, samples=20
        )
        self.assertEqual(result.mean, 0.0)
        self.assertEqual(result.unreliability_mean, 1.0)
        self.assertEqual(result.variance, 0.0)


class SupportAndDirectionTests(unittest.TestCase):
    """Laws without a density and the response classifier."""

    def test_simulation_accepts_a_law_without_density(self) -> None:
        """Quantile inversion needs no ``pdf``: the result equals the built-in uniform.

        Both laws have the quantile ``u`` and are drawn from the same seeded
        stream, so the results coincide exactly.
        """
        system = _system(BetaFactorGroup(NAMES, 0.1))
        ours = ccf_parameter_uncertainty(
            system, 1.0, {(0, "beta"): _NoDensity()}, method="monte-carlo", samples=50
        )
        reference = ccf_parameter_uncertainty(
            system,
            1.0,
            {(0, "beta"): Uniform(0.0, 1.0)},
            method="monte-carlo",
            samples=50,
        )
        self.assertEqual(ours.mean, reference.mean)
        self.assertEqual(ours.variance, reference.variance)

    def test_exact_moments_need_a_density(self) -> None:
        """A law with only ``cdf`` and ``quantile`` cannot give exact moments."""
        system = _system(BetaFactorGroup(NAMES, 0.1))
        with self.assertRaisesRegex(TypeError, "pdf"):
            ccf_parameter_uncertainty(
                system, 1.0, {(0, "beta"): _NoDensity()}, method="exact"
            )

    def test_interval_response_to_an_inert_parameter_is_constant(self) -> None:
        """Components that cannot fail give unreliability 0 on the interval."""
        system = _system(BetaFactorGroup(NAMES, 0.1), p=1.0)
        result = ccf_interval_bounds(system, 1.0, {(0, "beta"): (0.0, 0.5)})
        self.assertEqual(result.monotonicity["0:beta"], "constant")
        self.assertEqual(result.unreliability_lower, 0.0)
        self.assertEqual(result.unreliability_upper, 0.0)

    def test_direction_classifier(self) -> None:
        """Rising, falling, flat and up-then-down sequences, and rounding noise."""
        self.assertEqual(_direction([1.0, 2.0, 3.0]), "increasing")
        self.assertEqual(_direction([3.0, 2.0, 2.0]), "decreasing")
        self.assertEqual(_direction([2.0, 2.0, 2.0]), "constant")
        self.assertEqual(_direction([0.0, 1.0, 0.0]), "non-monotone")
        self.assertEqual(_direction([1.0, 1.0 + 1e-14, 1.0]), "constant")


if __name__ == "__main__":
    unittest.main()
