"""Boundary tests for the guard branches of ``InverseStudy``.

The stage recorder is covered by ``test_inverse_study.py`` on its main path.
These tests drive the exits that path leaves out: refused options, a rank
deficient forward map, regularization rules that find no value, solvers that
stop before converging, a sampler that is fed a forward map failing in part
of its domain, caveats of particle and RTO samplers, and a comparison made
without a Laplace stage.

Expected values come from closed forms stated in each docstring: the
conjugate Gaussian posterior of the identity forward map, the singular value
of a rank-one matrix, the limit of a heavily regularized misfit and the
log-evidence of independent normal observations.
"""

from __future__ import annotations

import math
import unittest

from uncertis.inverse import LinearInverseProblem
from uncertis.numerics.linalg import DenseOperator, DiagonalCovariance
from uncertis.workflow.inverse_study import InverseStudy

SIGMA2 = 0.25
DATA = (0.5, -1.0)


def identity_study(seed: int = 3) -> InverseStudy:
    """Return the study ``y = x + e`` with ``x ~ N(0, I)`` and noise variance 1/4.

    For this problem the posterior is ``N(y / 1.25, 0.2 I)`` and the evidence
    is a product of ``N(y_i; 0, 1.25)`` densities.
    """
    problem = LinearInverseProblem.create(
        ((1.0, 0.0), (0.0, 1.0)), DATA, noise=DiagonalCovariance([SIGMA2] * 2)
    )
    return InverseStudy(problem, seed=seed)


def identity_log_evidence() -> float:
    """Return ``sum_i log N(y_i; 0, 1 + sigma^2)`` for the identity study."""
    total = 1.0 + SIGMA2
    return math.fsum(
        -0.5 * math.log(2.0 * math.pi * total) - y * y / (2.0 * total) for y in DATA
    )


class TwoParameterModel:
    """Mildly nonlinear map ``R^2 -> R^3`` with analytic derivatives."""

    input_dimension = 2
    output_dimension = 3

    def value(self, x: object) -> tuple[float, ...]:
        """Return ``G(x)``."""
        a, b = tuple(x)  # type: ignore[call-overload]
        return (a + 0.5 * b * b, b + 0.3 * a * a, a - b + 0.2 * a * b)

    def _jacobian(self, x: object) -> tuple[tuple[float, ...], ...]:
        """Return the Jacobian of ``G``."""
        a, b = tuple(x)  # type: ignore[call-overload]
        return ((1.0, b), (0.6 * a, 1.0), (1.0 + 0.2 * b, -1.0 + 0.2 * a))

    def jvp(self, x: object, v: object) -> tuple[float, ...]:
        """Return ``J v``."""
        return tuple(
            math.fsum(j * t for j, t in zip(row, tuple(v), strict=True))  # type: ignore[call-overload]
            for row in self._jacobian(x)
        )

    def vjp(self, x: object, w: object) -> tuple[float, ...]:
        """Return ``J' w``."""
        rows = self._jacobian(x)
        return tuple(
            math.fsum(rows[i][j] * tuple(w)[i] for i in range(3))  # type: ignore[call-overload]
            for j in range(2)
        )


def two_parameter_study(seed: int = 5) -> InverseStudy:
    """Return a study of the two-parameter map (noise variance 1/4, unit prior)."""
    return InverseStudy(
        TwoParameterModel(),
        seed=seed,
        data=(1.1, -0.8, 1.45),
        noise=DiagonalCovariance([SIGMA2] * 3),
        prior_factor=DenseOperator(((1.0, 0.0), (0.0, 1.0))),
    )


class ClippedForward:
    """Scalar identity map that fails (``nan``) for inputs of 1 and above."""

    input_dimension = 1
    output_dimension = 1

    def value(self, x: object) -> tuple[float, ...]:
        """Return ``x`` below 1 and ``nan`` otherwise."""
        v = tuple(x)[0]  # type: ignore[call-overload]
        return (v if v < 1.0 else math.nan,)

    def jvp(self, x: object, v: object) -> tuple[float, ...]:
        """Return ``v``."""
        return tuple(v)  # type: ignore[call-overload]

    def vjp(self, x: object, w: object) -> tuple[float, ...]:
        """Return ``w``."""
        return tuple(w)  # type: ignore[call-overload]


def clipped_study() -> InverseStudy:
    """Return a one-parameter study whose forward map fails for ``x >= 1``."""
    return InverseStudy(
        ClippedForward(),
        seed=3,
        data=(0.3,),
        noise=DiagonalCovariance([SIGMA2]),
        prior_factor=DenseOperator(((1.0,),)),
    )


def rank_one_study() -> InverseStudy:
    """Return a study whose map ``A = (1, 2, 3)' (1, 1)`` has rank one."""
    problem = LinearInverseProblem.create(
        ((1.0, 1.0), (2.0, 2.0), (3.0, 3.0)),
        (1.0, 2.1, 2.9),
        noise=DiagonalCovariance([0.01] * 3),
    )
    return InverseStudy(problem)


class ConstructionTests(unittest.TestCase):
    """Constructor defaults and refusals."""

    def test_blank_label_is_refused(self) -> None:
        """A label that is empty after stripping raises ``ValueError``."""
        problem = LinearInverseProblem.create(((1.0,),), (1.0,))
        with self.assertRaisesRegex(ValueError, "label must be a non-empty string"):
            InverseStudy(problem, label="   ")
        with self.assertRaises(ValueError):
            InverseStudy(problem, label="")  # type: ignore[arg-type]

    def test_identity_penalty_means_a_unit_gaussian_prior(self) -> None:
        """Without ``prior_factor`` and noise the prior is ``N(0, I)``, ``Gamma = I``.

        With ``A = [[1,0],[0,1],[1,1]]`` and ``y = (1, 2, 3)`` the posterior mean is
        ``(A'A + I)^-1 A'y``. ``A'A + I = [[3,1],[1,3]]`` has determinant 8, its
        inverse is ``[[3,-1],[-1,3]] / 8`` and ``A'y = (4, 5)``, so the mean is
        ``(7/8, 11/8)``. The MAP solver stops at a relative gradient of 1e-9, so
        the mean is checked to 1e-6.
        """
        problem = LinearInverseProblem.create(
            ((1.0, 0.0), (0.0, 1.0), (1.0, 1.0)), (1.0, 2.0, 3.0)
        )
        study = InverseStudy(problem)
        self.assertEqual(study.kind, "linear")
        record = study.laplace(threshold=1e-10)
        for got, want in zip(record.result.mean, (7.0 / 8.0, 11.0 / 8.0), strict=True):
            self.assertAlmostEqual(got, want, delta=1e-6)


class SpectrumTests(unittest.TestCase):
    """Spectrum of a rank-deficient linear map."""

    def test_rank_one_map_is_flagged_and_prints_an_infinite_condition(self) -> None:
        """``W A`` of rank one has ``sigma_1 = 10 sqrt(28)`` and an infinite condition.

        ``A = (1, 2, 3)' (1, 1)`` has the single singular value
        ``|(1,2,3)| |(1,1)| = sqrt(14) sqrt(2)``; the noise sd 0.1 scales it by 10.
        The report prints the infinite condition number as ``inf``.
        """
        study = rank_one_study()
        record = study.spectrum()
        self.assertEqual(record.result.rank, 1)
        self.assertAlmostEqual(
            record.result.singular_values[0], 10.0 * math.sqrt(28.0), delta=1e-9
        )
        self.assertEqual(record.result.noise_whitened_rank, 1)
        self.assertTrue(math.isinf(record.result.noise_whitened_condition))
        self.assertTrue(
            any("numerical rank 1 below min(m, r) = 2" in w for w in record.warnings)
        )
        self.assertIn("| condition of W A | inf |", study.report())


class RegularizeTests(unittest.TestCase):
    """Rules that are unavailable, undecided or at the edge of the grid."""

    def test_evidence_rule_needs_the_exact_trace(self) -> None:
        """The evidence rule on a Hutchinson path is reported as unavailable."""
        record = rank_one_study().regularize(rules=("evidence",), trace="hutchinson")
        self.assertEqual(record.summary["lambda (evidence)"], "unavailable")
        self.assertTrue(
            any("rule 'evidence' unavailable" in w for w in record.warnings)
        )
        self.assertEqual(record.tables[0].rows[0][2], "unavailable")

    def test_discrepancy_rule_is_unattainable_for_a_heavy_penalty(self) -> None:
        """No grid value meets ``||W r|| <= sqrt(m)`` when all are huge.

        For ``lambda`` far above ``sigma_1 = 10 sqrt(28)`` the solution is the
        prior mean 0, so the whitened misfit is ``10 |y|`` with
        ``|y|^2 = 1 + 2.1^2 + 2.9^2 = 13.82``; that is about 37.2, above the
        noise norm ``sqrt(3)``. The correction to the limit is of relative size
        ``(sigma_1 / lambda)^2``, below 1e-6 at the last grid value.
        """
        grid = (1e3, 1e4, 1e5)
        record = rank_one_study().regularize(rules=("discrepancy",), grid=grid)
        self.assertEqual(record.summary["lambda (discrepancy)"], "unattainable")
        self.assertEqual(record.settings["grid"], "user")
        self.assertTrue(any("no valid lambda" in w for w in record.warnings))
        misfit = record.result.misfits[-1]
        self.assertAlmostEqual(misfit / (10.0 * math.sqrt(13.82)), 1.0, delta=1e-5)
        self.assertGreater(min(record.result.misfits), math.sqrt(3.0))

    def test_rule_at_the_edge_of_the_grid_is_warned_about(self) -> None:
        """A minimum at the end of the grid has status ``boundary`` and a warning."""
        grid = (1e-3, 1e-2, 1e-1)
        record = rank_one_study().regularize(rules=("gcv",), grid=grid)
        self.assertEqual(record.summary["lambda (gcv)"], 0.1)
        self.assertTrue(any("status 'boundary'" in w for w in record.warnings))
        self.assertTrue(any("not interior" in w for w in record.warnings))

    def test_default_grid_reuses_the_largest_singular_value(self) -> None:
        """Two default-grid runs span ``1e-5 sigma_1 .. 2 sigma_1`` of ``W A``."""
        study = rank_one_study()
        sigma1 = 10.0 * math.sqrt(28.0)
        for _ in range(2):
            record = study.regularize(rules=("gcv",))
            low, high = (float(t) for t in record.summary["lambda range"].split(" .. "))
            self.assertAlmostEqual(low / (1e-5 * sigma1), 1.0, delta=1e-5)
            self.assertAlmostEqual(high / (2.0 * sigma1), 1.0, delta=1e-5)


class MapAndLaplaceTests(unittest.TestCase):
    """Solvers that stop early and the options of the Laplace stage."""

    def test_unconverged_map_is_flagged_and_taints_the_laplace_stage(self) -> None:
        """One Gauss-Newton iteration does not converge; the Laplace stage says so."""
        study = two_parameter_study()
        record = study.map(max_iterations=1)
        self.assertFalse(record.result.converged)
        self.assertEqual(record.summary["converged"], "False")
        self.assertEqual(record.summary["stop reason"], "max_iterations")
        self.assertTrue(any("did not converge" in w for w in record.warnings))
        laplace = study.laplace()
        self.assertFalse(laplace.result.converged)
        self.assertEqual(laplace.summary["converged"], "False")
        self.assertTrue(
            any("Laplace approximation not converged" in w for w in laplace.warnings)
        )

    def test_unknown_eigensolver_is_refused_before_a_stage_starts(self) -> None:
        """An unknown ``lis_method`` raises and leaves no record."""
        study = two_parameter_study()
        with self.assertRaisesRegex(ValueError, "lis_method must be"):
            study.laplace(lis_method="power")
        self.assertEqual(study.records, ())

    def test_marginal_probes_switch_to_probing_with_an_error_column(self) -> None:
        """A probe count gives probed variances with a standard-error column."""
        record = two_parameter_study().laplace(marginal_probes=8)
        self.assertEqual(record.summary["marginal variances"], "probing")
        self.assertEqual(record.settings["marginal_probes"], 8)
        header = record.tables[0].header
        self.assertIn("sd of variance", header)
        self.assertEqual(len(record.tables[0].rows), 2)


class SampleTests(unittest.TestCase):
    """Sampler exits: failed forward evaluations, short chains, unfinished SMC."""

    def test_failed_forward_evaluations_are_counted_and_never_stored(self) -> None:
        """PCN proposals in the ``nan`` region are rejected and reported.

        The forward map is ``nan`` for ``x >= 1``; the prior puts about 16 per cent of
        its mass there, so some proposals land in it. A rejected proposal cannot be a
        stored draw, so every stored sample is below 1.
        """
        study = clipped_study()
        record = study.sample("pcn", draws=200, burn_in=20)
        rejected = record.result.details.nonfinite_rejections
        self.assertGreater(rejected, 0)
        self.assertTrue(
            any(
                f"{rejected} proposals were rejected for a failed forward" in w
                for w in record.warnings
            )
        )
        self.assertTrue(all(draw[0] < 1.0 for draw in record.result.samples))

    def test_chains_that_keep_fewer_than_two_draws_are_refused(self) -> None:
        """One retained draw cannot give a variance; the stage raises."""
        study = identity_study()
        with self.assertRaisesRegex(ValueError, "fewer than two samples"):
            study.sample("pcn", draws=1, burn_in=5)
        with self.assertRaisesRegex(ValueError, "fewer than two samples"):
            study.sample("rto", draws=5, burn_in=5)
        self.assertEqual(study.records, ())

    def test_short_chain_has_no_effective_sample_size(self) -> None:
        """Fewer than eight draws give ``nan`` ESS and MCSE, not a made-up number."""
        record = identity_study().sample("pcn", draws=5, burn_in=5)
        self.assertEqual(len(record.result.samples), 5)
        self.assertTrue(all(math.isnan(v) for v in record.result.ess))
        self.assertTrue(all(math.isnan(v) for v in record.result.mcse))
        self.assertTrue(math.isnan(record.summary["min ESS"]))

    def test_unfinished_tmcmc_is_flagged_and_stores_nothing(self) -> None:
        """TMCMC stopped after one stage stores no draws and warns."""
        study = identity_study()
        record = study.sample("tmcmc", particles=40, options={"max_stages": 1})
        self.assertFalse(record.result.converged)
        self.assertEqual(record.result.samples, ())
        self.assertTrue(all(math.isnan(v) for v in record.result.mean))
        self.assertTrue(any("did not finish" in w for w in record.warnings))
        with self.assertRaisesRegex(ValueError, "converged"):
            study.compare()


class ResolutionTests(unittest.TestCase):
    """Index validation, a single parameter and unconverged solves."""

    def test_invalid_indices_are_refused(self) -> None:
        """Empty, out-of-range, boolean and float indices all raise ``ValueError``."""
        study = identity_study()
        for bad in ([], [2], [-1], [True], [0.5]):
            with self.assertRaisesRegex(ValueError, r"indices must be integers"):
                study.resolution(indices=bad)
        self.assertEqual(study.records, ())

    def test_single_parameter_probes_the_only_index(self) -> None:
        """With one parameter the default probe set is ``(0,)``.

        The averaging-kernel value at the only node is
        ``R = sigma_1^2 / (1 + sigma_1^2)`` with ``sigma_1^2 = 1 / 0.25 = 4``, that is
        4/5.
        """
        record = clipped_study().resolution(trace_probes=0)
        self.assertEqual(record.result.indices, (0,))
        self.assertAlmostEqual(record.result.diagonal[0], 0.8, delta=1e-8)

    def test_unreachable_cg_tolerance_is_reported(self) -> None:
        """A relative CG tolerance of 1e-300 cannot be met; the stage warns."""
        record = identity_study().resolution(cg_tolerance=1e-300)
        self.assertFalse(record.result.all_converged)
        self.assertTrue(
            any("conjugate-gradient solves did not reach" in w for w in record.warnings)
        )
        self.assertEqual(record.summary["all solves converged"], "False")


class CompareTests(unittest.TestCase):
    """Option checks, a comparison without a Laplace stage, cached quadrature."""

    def test_option_types_and_ranges_are_checked_first(self) -> None:
        """Bad tolerances raise before the samples are even looked at."""
        study = identity_study()
        with self.assertRaisesRegex(TypeError, "mean_tolerance_sd must be a real"):
            study.compare(mean_tolerance_sd="0.25")  # type: ignore[arg-type]
        with self.assertRaisesRegex(TypeError, "variance_tolerance must be a real"):
            study.compare(variance_tolerance=True)  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "mcse_multiplier must be non-neg"):
            study.compare(mcse_multiplier=-1.0)
        with self.assertRaisesRegex(ValueError, "method must be one of"):
            study.compare(method="hmc")
        self.assertEqual(study.records, ())

    def test_comparison_without_a_laplace_stage_has_no_laplace_columns(self) -> None:
        """The exact reference holds the closed-form moments and evidence.

        Posterior mean ``y / 1.25 = (0.4, -0.8)``, variance ``0.25 / 1.25 = 0.2`` and
        the evidence of the identity study; none of the Laplace columns appear
        when the Laplace stage never ran.
        """
        study = identity_study()
        study.sample("pcn", draws=60, burn_in=10)
        record = study.compare()
        result = record.result
        self.assertEqual(result.reference_kind, "exact")
        for got, want in zip(result.reference_mean, (0.4, -0.8), strict=True):
            self.assertAlmostEqual(got, want, delta=1e-12)
        for got in result.reference_variance:
            self.assertAlmostEqual(got, 0.2, delta=1e-12)
        self.assertAlmostEqual(
            record.summary["reference log evidence"],
            identity_log_evidence(),
            delta=1e-12,
        )
        self.assertIsNone(result.laplace_mean_error_sd)
        self.assertIsNone(result.laplace_variance_ratio)
        self.assertNotIn("Laplace log evidence error", record.summary)
        self.assertNotIn("Laplace error (sd)", record.tables[0].header)

    def test_quadrature_reference_is_cached_and_warns_about_a_small_box(self) -> None:
        """A tiny box keeps most of the posterior mass outside; a repeat costs nothing.

        With the whitened box ``[-0.3, 0.3]^2`` the prior alone leaves more than 80 per
        cent of its mass outside, so the quadrature reports a truncation warning.
        The second comparison with the same box reuses the stored reference and
        evaluates nothing.
        """
        study = two_parameter_study()
        study.sample("pcn", draws=60, burn_in=10)
        box = ((-0.3, 0.3), (-0.3, 0.3))
        first = study.compare("quadrature", bounds=box)
        second = study.compare("quadrature", bounds=box)
        self.assertTrue(any("WARNINGS" in w and "box" in w for w in first.warnings))
        self.assertGreater(first.evaluations.value, 0)
        self.assertEqual(second.evaluations.value, 0)
        self.assertEqual(first.result.reference_mean, second.result.reference_mean)


class ReportCaveatTests(unittest.TestCase):
    """Caveat lines of the RTO and particle samplers."""

    def test_rto_and_smc_caveats_appear_in_the_report(self) -> None:
        """Each sampler used adds its own caveat; the report prints both."""
        study = identity_study()
        study.sample("rto", draws=40, burn_in=5)
        study.sample("smc", particles=40)
        lines = study.report().split("\n")
        self.assertTrue(
            any(
                line.startswith("- rto: independence Metropolis-Hastings")
                for line in lines
            )
        )
        self.assertTrue(
            any(
                line.startswith("- smc: a finite-particle approximation")
                for line in lines
            )
        )


if __name__ == "__main__":
    unittest.main()
