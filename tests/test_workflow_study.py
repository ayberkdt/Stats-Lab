"""Tests for the integrated UQStudy workflow."""

from __future__ import annotations

import importlib.util
import math
import tempfile
import unittest

from uncertis.engineering.risk import step_loss
from uncertis.stats.distributions import LogNormal, Normal
from uncertis.uq import QuantityOfInterest
from uncertis.uq.modeling import JointInput, ProbabilisticModel, RandomInput
from uncertis.workflow import UQStudy


def capacity_model() -> ProbabilisticModel:
    """Return R - S with lognormal resistance and normal load."""
    inputs = JointInput.independent(
        RandomInput("R", LogNormal(math.log(5.0), 0.1)),
        RandomInput("S", Normal(3.0, 0.8)),
    )

    def model(p):
        """Return the safety margin."""
        return {"g": p["R"] - p["S"]}

    return ProbabilisticModel(
        inputs, model, (QuantityOfInterest("g", "margin"),), name="capacity"
    )


class StudyTests(unittest.TestCase):
    """End-to-end behaviour of the study object."""

    def test_stages_share_one_model_and_report(self) -> None:
        """Every stage is recorded with its cost and appears in the report."""
        study = UQStudy(capacity_model(), seed=11)
        propagation = study.propagate(1024, design="sobol")
        sobol = study.sensitivity("g", 256, bootstrap=40)
        comparison = study.reliability(
            "g", 0.0, methods=("form", "mc"), monte_carlo_samples=4000
        )
        risk = study.risk("g", step_loss(-0.0, 100.0), 4000)
        self.assertGreater(propagation["g"].mean, 1.5)
        self.assertEqual(sobol.ranking()[0], "S")
        form_pf = comparison.row("FORM").probability
        mc_pf = comparison.row("MC").probability
        self.assertLess(abs(form_pf - mc_pf), 0.01)
        self.assertGreaterEqual(risk.expected_loss.estimate, 0.0)
        stages = [record.stage for record in study.records]
        self.assertEqual(stages, ["propagation", "sensitivity", "reliability", "risk"])
        self.assertEqual(
            study.total_evaluations, sum(r.evaluations for r in study.records)
        )
        report = study.report()
        for stage in stages:
            self.assertIn(stage, report)
        self.assertIn("Forward-model evaluations", report)

    def test_same_seed_reproduces_study(self) -> None:
        """Two studies with the same root seed give identical results."""
        first = UQStudy(capacity_model(), seed=5).propagate(128, design="lhs")
        second = UQStudy(capacity_model(), seed=5).propagate(128, design="lhs")
        self.assertEqual(first["g"].values, second["g"].values)

    def test_repeated_stage_uses_new_stream(self) -> None:
        """Running a stage twice draws from distinct child streams."""
        study = UQStudy(capacity_model(), seed=3)
        study.propagate(64, design="mc")
        study.propagate(64, design="mc")
        seeds = {record.seed for record in study.records}
        self.assertEqual(len(seeds), 2)
        with self.assertRaises(KeyError):
            study.latest("risk")

    @unittest.skipUnless(
        importlib.util.find_spec("matplotlib") is not None, "matplotlib is optional"
    )
    def test_study_figures_are_written(self) -> None:
        """Each supported stage produces a saved figure."""
        import matplotlib

        matplotlib.use("Agg")
        from uncertis.visualization.study import save_study_figures

        study = UQStudy(capacity_model(), seed=2)
        study.propagate(256)
        study.screening("g", 6)
        with tempfile.TemporaryDirectory() as directory:
            paths = save_study_figures(study, directory)
            self.assertEqual(len(paths), 2)
            self.assertTrue(all(path.stat().st_size > 1000 for path in paths))

    @unittest.skipUnless(
        importlib.util.find_spec("matplotlib") is not None, "matplotlib is optional"
    )
    def test_study_html_is_self_contained(self) -> None:
        """The HTML report embeds light and dark figures and every stage."""
        import matplotlib

        matplotlib.use("Agg")
        from uncertis.visualization.study import study_html

        study = UQStudy(capacity_model(), seed=2)
        study.propagate(256)
        study.screening("g", 6)
        page = study_html(study)
        self.assertIn("<!doctype html>", page)
        self.assertEqual(page.count("<section"), 2)
        self.assertEqual(page.count("data:image/png;base64,"), 4)
        self.assertIn("prefers-color-scheme: dark", page)
        self.assertNotIn("http://", page.replace("http://www.w3.org", ""))

    def test_from_data_fits_inputs_and_runs(self) -> None:
        """A study built from data picks plausible families and propagates."""
        draws = JointInput.independent(
            RandomInput("R", LogNormal(math.log(5.0), 0.1)),
            RandomInput("S", Normal(3.0, 0.8)),
        ).sample(400, seed=12)
        data = {"R": [d[0] for d in draws], "S": [d[1] for d in draws]}

        def margin(p):
            """Return the safety margin."""
            return {"g": p["R"] - p["S"]}

        study = UQStudy.from_data(
            data,
            margin,
            (QuantityOfInterest("g", "margin"),),
            candidates=("Normal", "LogNormal", "Gamma"),
            dependence="independent",
            seed=3,
        )
        record = study.latest("fitting")
        self.assertIn(record.summary["family[S]"], ("Normal",))
        self.assertIn(record.summary["family[R]"], ("LogNormal", "Gamma", "Normal"))
        self.assertAlmostEqual(study.propagate(512)["g"].mean, 2.0, delta=0.15)

    def test_shapley_stage_handles_dependent_inputs(self) -> None:
        """Shapley effects sum to one for correlated inputs and are recorded."""
        base = capacity_model()
        dependent = ProbabilisticModel(
            JointInput(base.inputs.inputs, ((1.0, 0.5), (0.5, 1.0))),
            base.model,
            base.quantities,
            name="dependent",
        )
        study = UQStudy(dependent, seed=1)
        result = study.shapley("g", variance_samples=1000)
        self.assertAlmostEqual(sum(result.effects), 1.0, places=12)
        self.assertEqual(result.ranking()[0], "S")
        self.assertEqual(study.latest("shapley").evaluations, result.evaluations)

    @unittest.skipUnless(
        importlib.util.find_spec("matplotlib") is not None, "matplotlib is optional"
    )
    def test_figure_paths_stay_inside_directory(self) -> None:
        """A study name with path separators cannot escape the output folder."""
        import matplotlib

        matplotlib.use("Agg")
        from pathlib import Path

        from uncertis.visualization.study import save_study_figures

        study = UQStudy(capacity_model(), seed=2, name="../../evil/name")
        study.propagate(128)
        with tempfile.TemporaryDirectory() as directory:
            paths = save_study_figures(study, directory)
            root = Path(directory).resolve()
            for path in paths:
                self.assertEqual(path.resolve().parent, root)


class CalibrationAndEmulationTests(unittest.TestCase):
    """Backward modeling and surrogates inside the same study."""

    def test_calibrate_then_predict_closes_the_loop(self) -> None:
        """Calibration recovers a decay rate and prediction uses the posterior."""
        from uncertis.inverse import Experiment, NoiseModel
        from uncertis.stats.distributions import Uniform

        inputs = JointInput.independent(
            RandomInput("A", Uniform(2.0, 8.0)), RandomInput("k", Uniform(0.05, 1.0))
        )

        def decay(p):
            """Return the decayed amplitude at time t."""
            return {"y": p["A"] * math.exp(-p["k"] * p["t"])}

        model = ProbabilisticModel(
            inputs, decay, (QuantityOfInterest("y", "amplitude"),), fixed={"t": 0.0}
        )
        times = (0.0, 1.0, 2.0, 4.0, 6.0, 8.0)
        noise_free = (5.0 * math.exp(-0.3 * t) for t in times)
        offsets = (0.04, -0.03, 0.05, -0.02, 0.01, -0.04)
        experiments = tuple(
            Experiment({"y": value + offset}, {"t": t})
            for value, offset, t in zip(noise_free, offsets, times, strict=True)
        )
        study = UQStudy(model, seed=4)
        posterior = study.calibrate(
            experiments,
            (NoiseModel("y", standard_deviation=0.05),),
            draws=600,
            warmup=600,
            chains=2,
        )
        means = posterior.mean()
        self.assertAlmostEqual(means["k"], 0.3, delta=0.03)
        self.assertAlmostEqual(means["A"], 5.0, delta=0.2)
        prediction = study.predict(conditions=({"t": 10.0},), max_draws=200)
        expected = 5.0 * math.exp(-3.0)
        self.assertAlmostEqual(prediction.predictions[0].mean, expected, delta=0.06)
        self.assertEqual(
            [record.stage for record in study.records], ["calibration", "prediction"]
        )

    def test_emulated_study_matches_original_reliability(self) -> None:
        """A PCE emulator reproduces the failure probability far more cheaply."""
        original = UQStudy(capacity_model(), seed=8)
        emulated = original.emulate("g", method="pce", degree=3)
        emulator_record = original.latest("emulation")
        self.assertLess(emulator_record.summary["loo_error"], 1e-3)
        reference = original.reliability(
            "g", 0.0, methods=("mc",), monte_carlo_samples=20_000
        )
        cheap = emulated.reliability(
            "g", 0.0, methods=("mc",), monte_carlo_samples=20_000
        )
        self.assertAlmostEqual(
            cheap.row("MC").probability, reference.row("MC").probability, delta=0.004
        )
        self.assertLess(emulator_record.evaluations, 200)

    def test_emulator_on_bounded_inputs_survives_large_designs(self) -> None:
        """Uniform inputs get a Legendre basis, so far-tail design points stay sane."""
        from uncertis.stats.distributions import Uniform

        inputs = JointInput.independent(
            RandomInput("a", Uniform(-1.0, 1.0)), RandomInput("b", Uniform(-1.0, 1.0))
        )

        def model(p):
            """Return a smooth bounded response."""
            return {"y": math.sin(3.0 * p["a"]) + p["b"] ** 2}

        study = UQStudy(
            ProbabilisticModel(inputs, model, (QuantityOfInterest("y", "y"),)), seed=1
        )
        emulated = study.emulate("y", method="pce", degree=7, size=120)
        self.assertEqual(study.latest("emulation").summary["basis"], "legendre")
        mean = emulated.propagate(8192, design="sobol")["y"].mean
        self.assertAlmostEqual(mean, 1.0 / 3.0, delta=0.01)

    def test_validate_stage_gives_scoped_verdicts(self) -> None:
        """Unbiased data are consistent; biased data are not."""
        import random

        from uncertis.uq.validation import ValidationExperiment

        inputs = JointInput.independent(RandomInput("k", Normal(2.0, 0.1)))

        def spring(p):
            """Return the extension of a spring under a load."""
            return {"x": p["k"] * p["load"]}

        model = ProbabilisticModel(
            inputs, spring, (QuantityOfInterest("x", "extension"),), fixed={"load": 1.0}
        )
        rng = random.Random(3)

        def campaign(bias):
            """Return three experiments drawn from the model plus a bias."""
            return [
                ValidationExperiment(
                    f"load-{load}",
                    [
                        rng.gauss(2.0, 0.1) * load + rng.gauss(0.0, 0.05) + bias
                        for _ in range(8)
                    ],
                    {"load": load},
                    measurement_uncertainty=0.05,
                    provenance="synthetic",
                )
                for load in (1.0, 2.0, 3.0)
            ]

        study = UQStudy(model, seed=6)
        good = study.validate("x", campaign(0.0), tolerance=0.3, sample_size=800)
        bad = study.validate("x", campaign(1.0), tolerance=0.3, sample_size=800)
        self.assertTrue(good.consistent)
        self.assertFalse(bad.consistent)
        self.assertNotIn("validated", good.summary().lower())
        self.assertEqual(study.latest("validation").summary["consistent"], "False")

    def test_emulator_conformal_error_bars_cover_new_runs(self) -> None:
        """The conformal half-width covers about 1 - alpha of fresh outputs."""
        study = UQStudy(capacity_model(), seed=9)
        emulated = study.emulate(
            "g", method="pce", degree=2, conformal_alpha=0.1, conformal_size=200
        )
        record = study.latest("emulation")
        half_width = record.summary["conformal_half_width"]
        self.assertGreaterEqual(record.summary["conformal_coverage"], 0.9)
        fresh = study.model.inputs.sample(1000, seed=77)
        inside = sum(
            abs(study.model.evaluate(x)["g"] - emulated.model.evaluate(x)["g"])
            <= half_width
            for x in fresh
        )
        self.assertGreater(inside / 1000, 0.85)


if __name__ == "__main__":
    unittest.main()
