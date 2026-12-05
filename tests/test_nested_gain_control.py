"""Tests for randomized and controlled nested gain estimators.

Package wp18h of the measurement roadmap: randomized quasi-Monte Carlo in the
outer and inner loops of the nested expected-information-gain estimator and a
control variate from the exact gain of the linearized model (ADR-0278, derived
here, no novelty claim). No roadmap fixture covers this package, so no
identifier of the form ``FX-NN-...`` is used. The oracles are named here:

- ``closed_gain``: the gain of a linear-Gaussian experiment,
  ``1/2 ln det(I + S J' R^-1 J)``, recomputed in the test and given by
  ``design.linear_gaussian_information_gain``;
- ``hermite_control_mean``: the log density ratio ``h`` of the linearized
  model is a quadratic polynomial in the standard normal coordinates, so a
  tensor Gauss-Hermite rule of order four integrates it exactly and its mean
  must equal the gain;
- ``hermite_gain``: the exact gain of a nonlinear model with one parameter
  and two readings, by a tensor Gauss-Hermite rule over the outer
  ``(z_theta, z_e)`` and a Gauss-Hermite rule for the evidence, itself
  checked against ``closed_gain`` on a linear model;
- ``closed_evidence``: the evidence of a reading of a linear model,
  ``N(y; g_0, C)``, against the mean of randomized inner points;
- ``library_nested``: ``design.nested_monte_carlo_eig`` with the same seed.

References:
    [EQ-MEAS-DES-093], [EQ-MEAS-DES-094], [EQ-MEAS-DES-095],
    [EQ-MEAS-DES-096], [EQ-OED-EIG-LIN-001], [EQ-DES-NOED-001].

"""

from __future__ import annotations

import itertools
import math
import random
import statistics
import unittest
from collections.abc import Sequence

from uncertis.core.random_streams import RandomStream
from uncertis.measurement.design import (
    NonlinearExperimentModel,
    linear_gaussian_information_gain,
    linearize_experiment,
    nested_eig_with_control,
    nested_monte_carlo_eig,
    variance_reduction_study,
)
from uncertis.measurement.design.bayesian.nested_control import _normal_points
from uncertis.uq.modeling.inputs import gauss_hermite

PRIOR = ((1.0, 0.3), (0.3, 0.5))
DESIGN = (0.0, 1.0, 2.0)
NOISE = 0.5


def linear_model() -> NonlinearExperimentModel:
    """Return the linear experiment ``y = theta_0 + theta_1 d + e``.

    Returns:
        The model with prior mean zero, covariance ``PRIOR`` and noise 0.5.

    References:
        [EQ-OED-EIG-LIN-001]. No mathematical equation is evaluated.

    """
    return NonlinearExperimentModel(
        lambda th, d: th[0] + d * th[1], (0.0, 0.0), PRIOR, NOISE
    )


def decay_model(noise: float = 0.3) -> NonlinearExperimentModel:
    """Return the nonlinear model ``y = theta_0 exp(-theta_1 d) + e``.

    Args:
        noise: Noise standard deviation.

    Returns:
        The model with a diagonal prior around ``(1.5, 0.5)``.

    References:
        [EQ-DES-NOED-001]. No mathematical equation is evaluated.

    """
    return NonlinearExperimentModel(
        lambda th, d: th[0] * math.exp(-th[1] * d),
        (1.5, 0.5),
        ((0.09, 0.0), (0.0, 0.0225)),
        noise,
    )


def hermite_gain(
    forward,  # noqa: ANN001
    mean: float,
    sd: float,
    design: Sequence[float],
    noise: float,
    outer: int,
    inner: int,
) -> float:
    """Return the exact gain of a one-parameter model by Gauss-Hermite rules.

    Args:
        forward: ``(theta, d) -> prediction``.
        mean: Prior mean.
        sd: Prior standard deviation.
        design: Design points.
        noise: Noise standard deviation.
        outer: Nodes per outer coordinate.
        inner: Nodes of the evidence rule.

    Returns:
        ``E[-|z_e|^2 / 2 - ln sum_k w_k exp(-|(y - g_k) / s|^2 / 2)]``, which
        is the gain because the Gaussian constants cancel.

    References:
        [EQ-OED-EIG-001]. The definition of the gain.

    """
    x_out, w_out = gauss_hermite(outer)
    x_in, w_in = gauss_hermite(inner)
    inner_rows = [[forward(mean + sd * x, d) for d in design] for x in x_in]
    total = 0.0
    for a, za in enumerate(x_out):
        center = [forward(mean + sd * za, d) for d in design]
        for picks in itertools.product(range(outer), repeat=len(design)):
            weight = w_out[a]
            for k in picks:
                weight *= w_out[k]
            z = [x_out[k] for k in picks]
            y = [c + noise * v for c, v in zip(center, z, strict=True)]
            logs = [
                math.log(w)
                - 0.5 * sum(((u - g) / noise) ** 2 for u, g in zip(y, row, strict=True))
                for w, row in zip(w_in, inner_rows, strict=True)
            ]
            top = max(logs)
            evidence = top + math.log(sum(math.exp(v - top) for v in logs))
            total += weight * (-0.5 * sum(v * v for v in z) - evidence)
    return total


def closed_gain() -> float:
    """Return ``1/2 ln det(I + S J' R^-1 J)`` of the linear experiment.

    Returns:
        The gain, from a hand-written two-by-two determinant.

    References:
        [EQ-OED-EIG-LIN-001].

    """
    jac = [[1.0, d] for d in DESIGN]
    inv_r = 1.0 / NOISE**2
    info = [
        [inv_r * sum(row[a] * row[b] for row in jac) for b in range(2)]
        for a in range(2)
    ]
    mat = [
        [
            (1.0 if a == b else 0.0) + sum(PRIOR[a][k] * info[k][b] for k in range(2))
            for b in range(2)
        ]
        for a in range(2)
    ]
    return 0.5 * math.log(mat[0][0] * mat[1][1] - mat[0][1] * mat[1][0])


class LinearizedGainTests(unittest.TestCase):
    """The exact gain and the control of the linearized model."""

    def test_gain_equals_closed_form_for_a_linear_model(self) -> None:
        """Linear model: ``G_lin`` equals the closed gain at 1e-12."""
        lin = linearize_experiment(linear_model(), DESIGN)
        expected = closed_gain()
        self.assertAlmostEqual(lin.gain, expected, delta=1e-12 * expected)
        library = linear_gaussian_information_gain(
            [[1.0, d] for d in DESIGN], PRIOR, noise_variances=[NOISE**2] * 3
        )
        self.assertAlmostEqual(lin.gain, library, delta=1e-12 * library)
        self.assertAlmostEqual(lin.log_det_ratio, 2.0 * lin.gain, delta=1e-12)

    def test_exact_jacobian_agrees_with_central_differences(self) -> None:
        """Given and differenced Jacobians of a linear model agree (1e-8)."""
        model = linear_model()
        exact = linearize_experiment(model, DESIGN, jacobian=[[1.0, d] for d in DESIGN])
        approx = linearize_experiment(model, DESIGN)
        self.assertEqual(exact.model_evaluations, 3)
        self.assertEqual(approx.model_evaluations, 5 * 3)
        for row_a, row_b in zip(exact.jacobian, approx.jacobian, strict=True):
            for a, b in zip(row_a, row_b, strict=True):
                self.assertAlmostEqual(a, b, delta=1e-8)
        self.assertAlmostEqual(exact.gain, approx.gain, delta=1e-8)

    def test_nonlinear_gain_uses_the_analytic_jacobian(self) -> None:
        """Decay model: ``G_lin`` from the analytic Jacobian at the prior mean."""
        model = decay_model()
        lin = linearize_experiment(model, DESIGN)
        a, b = 1.5, 0.5
        jac = [[math.exp(-b * d), -a * d * math.exp(-b * d)] for d in DESIGN]
        for row, expected in zip(lin.jacobian, jac, strict=True):
            for x, y in zip(row, expected, strict=True):
                self.assertAlmostEqual(x, y, delta=1e-7)
        expected_gain = linear_gaussian_information_gain(
            jac, ((0.09, 0.0), (0.0, 0.0225)), noise_variances=[0.09] * 3
        )
        self.assertAlmostEqual(lin.gain, expected_gain, delta=1e-7)

    def test_hermite_control_mean_equals_the_gain(self) -> None:
        """``E[h]`` over a Gauss-Hermite rule of order four equals ``G_lin``."""
        for model in (linear_model(), decay_model()):
            lin = linearize_experiment(model, DESIGN)
            nodes, weights = gauss_hermite(4)
            factor = model._factor()
            total = 0.0
            for picks in itertools.product(range(4), repeat=2 + 3):
                weight = 1.0
                for k in picks:
                    weight *= weights[k]
                z = [nodes[k] for k in picks]
                theta = tuple(
                    model.prior_mean[i] + sum(factor[i][j] * z[j] for j in range(i + 1))
                    for i in range(2)
                )
                total += weight * lin.log_density_ratio(theta, z[2:])
            self.assertAlmostEqual(total, lin.gain, delta=1e-11 * (1 + lin.gain))


class EstimatorTests(unittest.TestCase):
    """Equality with the plain estimator, exactness and unbiasedness."""

    def test_plain_rule_equals_the_library_estimator(self) -> None:
        """One replicate of plain draws reproduces ``nested_monte_carlo_eig``."""
        model = decay_model()
        library = nested_monte_carlo_eig(model, DESIGN, outer=40, inner=8, seed=5)
        ours = nested_eig_with_control(model, DESIGN, outer=40, inner=8, seed=5)
        self.assertEqual(ours.value, library.value)
        self.assertAlmostEqual(ours.standard_error, library.standard_error, delta=1e-12)
        self.assertEqual(ours.model_evaluations, library.model_evaluations)
        self.assertEqual(ours.bias, library.bias)

    def test_zero_coefficient_equals_the_plain_estimator(self) -> None:
        """Coefficient zero: both controls leave every estimate unchanged."""
        model = decay_model()
        for rules in (("mc", "mc", 1), ("halton", "halton", 3)):
            plain = nested_eig_with_control(
                model,
                DESIGN,
                outer=11,
                inner=8,
                replicates=rules[2],
                outer_rule=rules[0],
                inner_rule=rules[1],
                seed=9,
            )
            for control in ("outer", "matched"):
                other = nested_eig_with_control(
                    model,
                    DESIGN,
                    outer=11,
                    inner=8,
                    replicates=rules[2],
                    outer_rule=rules[0],
                    inner_rule=rules[1],
                    control=control,
                    coefficient=0.0,
                    seed=9,
                )
                self.assertEqual(other.value, plain.value)
                self.assertEqual(other.replicate_values, plain.replicate_values)

    def test_matched_control_is_exact_in_a_linear_model(self) -> None:
        """Linear model: the matched control returns ``G_lin`` at 1e-12."""
        model = linear_model()
        expected = closed_gain()
        for seed in range(5):
            for rule in ("mc", "halton"):
                estimate = nested_eig_with_control(
                    model,
                    DESIGN,
                    outer=10,
                    inner=6,
                    replicates=1 if rule == "mc" else 2,
                    outer_rule=rule,
                    inner_rule=rule,
                    control="matched",
                    coefficient=1.0,
                    seed=seed,
                )
                self.assertAlmostEqual(estimate.value, expected, delta=1e-12 * expected)
                self.assertIsNotNone(estimate.linear_gain)

    def test_outer_control_adds_no_bias_in_a_linear_model(self) -> None:
        """Paired runs differ by ``-b mean(c)``, whose mean is zero (4 SE)."""
        model = linear_model()
        diffs = []
        for seed in range(300):
            base = nested_eig_with_control(model, DESIGN, outer=12, inner=4, seed=seed)
            adjusted = nested_eig_with_control(
                model,
                DESIGN,
                outer=12,
                inner=4,
                control="outer",
                coefficient=1.3,
                seed=seed,
            )
            diffs.append(adjusted.value - base.value)
        mean = statistics.fmean(diffs)
        se = statistics.stdev(diffs) / math.sqrt(len(diffs))
        self.assertLess(abs(mean), 4.0 * se)
        self.assertGreater(statistics.stdev(diffs), 0.0)

    def test_outer_control_adds_no_bias_in_a_nonlinear_model(self) -> None:
        """Nonlinear model, pilot coefficient: paired mean difference is zero."""
        model = decay_model()
        diffs = []
        for seed in range(150):
            base = nested_eig_with_control(model, DESIGN, outer=12, inner=4, seed=seed)
            adjusted = nested_eig_with_control(
                model,
                DESIGN,
                outer=12,
                inner=4,
                control="outer",
                coefficient=1.0,
                seed=seed,
            )
            diffs.append(adjusted.value - base.value)
        se = statistics.stdev(diffs) / math.sqrt(len(diffs))
        self.assertLess(abs(statistics.fmean(diffs)), 4.0 * se)

    def test_inner_randomized_points_are_unbiased_for_the_evidence(self) -> None:
        """Mean of randomized inner points equals the closed evidence (4 SE)."""
        model = linear_model()
        lin = linearize_experiment(model, DESIGN)
        y = (0.7, -0.4, 1.9)
        center = lin.center
        deviation = [a - b for a, b in zip(y, center, strict=True)]
        whitened = _solve(lin.evidence_factor, deviation)
        # kernel mean: E exp(-|(y - g(theta)) / s|^2 / 2) = N(y; g0, C) / N(y; g0, R)
        # up to the constants, sqrt(det R / det C) exp(-d' C^-1 d / 2).
        expected = math.exp(-0.5 * sum(w * w for w in whitened)) / math.sqrt(
            math.exp(lin.log_det_ratio)
        )
        factor = model._factor()
        for rule, size in (("halton", 16), ("lattice", 13)):
            values = []
            for r in range(400):
                points = _normal_points(rule, size, 2, RandomStream(r))
                total = 0.0
                for z in points:
                    theta = tuple(
                        sum(factor[i][j] * z[j] for j in range(i + 1)) for i in range(2)
                    )
                    g = lin.predict(theta)
                    total += math.exp(
                        -0.5
                        * sum(((a - b) / NOISE) ** 2 for a, b in zip(y, g, strict=True))
                    )
                values.append(total / size)
            se = statistics.stdev(values) / math.sqrt(len(values))
            self.assertLess(abs(statistics.fmean(values) - expected), 4.0 * se)

    def test_randomized_outer_rules_are_unbiased(self) -> None:
        """Halton and lattice outer rules match plain draws in mean (4 SE)."""
        model = decay_model()
        plain = [
            nested_eig_with_control(model, DESIGN, outer=12, inner=4, seed=k).value
            for k in range(100)
        ]
        for rule, size in (("halton", 12), ("lattice", 13)):
            values = [
                nested_eig_with_control(
                    model,
                    DESIGN,
                    outer=size,
                    inner=4,
                    replicates=4,
                    outer_rule=rule,
                    seed=1000 + k,
                ).value
                for k in range(100)
            ]
            diff = statistics.fmean(values) - statistics.fmean(plain)
            se = math.sqrt(
                statistics.variance(values) / 100 + statistics.variance(plain) / 100
            )
            self.assertLess(abs(diff), 4.0 * se)

    def test_validation(self) -> None:
        """Bad rules, controls, sizes and coefficients are rejected."""
        model = linear_model()
        bad = (
            {"outer_rule": "sobol"},
            {"inner_rule": "sobol"},
            {"control": "inner"},
            {"outer": 1},
            {"inner": 0},
            {"replicates": 0},
            {"outer_rule": "halton"},
            {"coefficient": "fit", "control": "outer"},
            {"coefficient": "pilot"},
            {"coefficient": math.inf},
        )
        for options in bad:
            with self.assertRaises(ValueError, msg=str(options)):
                nested_eig_with_control(model, DESIGN, seed=1, **options)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            linearize_experiment(model, DESIGN, step=0.0)
        with self.assertRaises(ValueError):
            linearize_experiment(model, DESIGN, jacobian=[[1.0]])
        with self.assertRaises(TypeError):
            nested_eig_with_control(object(), DESIGN)  # type: ignore[arg-type]


class StudyTests(unittest.TestCase):
    """Variance and bias measured over seeded repetitions."""

    def test_variance_reduction_decay_model(self) -> None:
        """Measured variance ratios to the plain estimator at equal evaluations."""
        configurations = {
            "plain": {"outer": 48, "inner": 16},
            "pilot-control": {
                "outer": 48,
                "inner": 16,
                "control": "outer",
                "coefficient": "pilot",
                "pilot": 60,
            },
            "matched-control": {
                "outer": 48,
                "inner": 16,
                "control": "matched",
                "coefficient": 1.0,
            },
            "halton-matched": {
                "outer": 12,
                "replicates": 4,
                "inner": 16,
                "outer_rule": "halton",
                "inner_rule": "halton",
                "control": "matched",
                "coefficient": 1.0,
            },
        }
        study = variance_reduction_study(
            decay_model(),
            DESIGN,
            configurations,
            baseline="plain",
            repetitions=36,
            seed=2,
        )
        self.assertEqual(study.row("plain").variance_ratio, 1.0)
        self.assertEqual(study.row("plain").log_ratio_se, 0.0)
        for row in study.rows:
            self.assertEqual(row.repetitions, 36)
            self.assertGreater(row.log_variance_se, 0.0)
        # The matched control and its combination with the Halton rule reduce
        # the variance by more than two standard errors of the log ratio.
        for name in ("matched-control", "halton-matched"):
            row = study.row(name)
            self.assertLess(math.log(row.variance_ratio) + 2.0 * row.log_ratio_se, 0.0)
        self.assertLess(study.row("pilot-control").variance_ratio, 1.0)
        with self.assertRaises(KeyError):
            study.row("missing")

    def test_inner_bias_against_the_exact_gain(self) -> None:
        """Plain bias is upward and falls with ``M``, the matched one is smaller."""
        model = NonlinearExperimentModel(
            lambda th, d: th[0] * math.exp(-0.4 * th[0] * d), (1.0,), ((0.09,),), 0.25
        )
        design = (0.5, 1.5)
        exact = hermite_gain(
            lambda t, d: t * math.exp(-0.4 * t * d), 1.0, 0.3, design, 0.25, 8, 64
        )
        configurations = {
            "plain-4": {"outer": 40, "inner": 4},
            "plain-32": {"outer": 40, "inner": 32},
            "matched-4": {
                "outer": 40,
                "inner": 4,
                "control": "matched",
                "coefficient": 1.0,
            },
        }
        study = variance_reduction_study(
            model,
            design,
            configurations,
            baseline="plain-4",
            repetitions=40,
            exact=exact,
            seed=3,
        )
        small, large, matched = (
            study.row("plain-4"),
            study.row("plain-32"),
            study.row("matched-4"),
        )
        assert small.bias is not None
        assert large.bias is not None
        assert matched.bias is not None
        self.assertGreater(small.bias, 4.0 * small.mean_mcse)
        self.assertLess(abs(large.bias), abs(small.bias))
        self.assertLess(abs(matched.bias), abs(small.bias))

    def test_hermite_gain_oracle_matches_the_closed_form(self) -> None:
        """The quadrature oracle reproduces the closed gain of a linear model."""
        value = hermite_gain(
            lambda t, d: 2.0 * t + d, 1.0, 0.3, (0.5, 1.5), 0.25, 8, 64
        )
        variance = 0.25**2 + 4.0 * 0.09
        covariance = 4.0 * 0.09
        det = variance * variance - covariance * covariance
        expected = 0.5 * math.log(det / 0.25**4)
        self.assertAlmostEqual(value, expected, delta=1e-8)

    def test_log_variance_standard_error_for_normal_samples(self) -> None:
        """For normal data ``se(ln s^2)`` is about ``sqrt(2 / n)``."""
        from uncertis.measurement.design.bayesian.nested_control import _log_variance_se

        rng = random.Random(4)
        values = [rng.gauss(0.0, 1.0) for _ in range(4000)]
        self.assertAlmostEqual(
            _log_variance_se(values),
            math.sqrt(2.0 / 4000),
            delta=0.2 * math.sqrt(2 / 4000),
        )


def _solve(lower: Sequence[Sequence[float]], rhs: Sequence[float]) -> list[float]:
    """Solve ``L x = b`` by forward substitution.

    Args:
        lower: Lower triangular matrix.
        rhs: Right-hand side.

    Returns:
        The solution.

    References:
        [EQ-MEAS-DES-093]. No mathematical equation is evaluated.

    """
    out: list[float] = []
    for i, row in enumerate(lower):
        out.append((rhs[i] - sum(row[j] * out[j] for j in range(i))) / row[i])
    return out


if __name__ == "__main__":
    unittest.main()
