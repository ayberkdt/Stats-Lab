"""Guard branches of the probabilistic-programming front end (``ppl`` API).

The models are small and every sampler run uses a fixed seed. Refusals are
checked for the exception type and a fragment of the message. Value-returning
branches are checked against facts that do not depend on the sampled values:

* the posterior mean of a marginalized discrete site is
  ``sum_v v P(z = v) / sum_v P(z = v)`` over its reported conditional
  probabilities, the expectation of ``z`` given that the site is declared;
* a site that every traced configuration declares is present in every draw
  and has presence probability one;
* a site that the model declares only in one configuration is present in
  exactly the draws whose recovered configuration declares it;
* the Laplace approximation of a conjugate normal model is exact, so its mode
  is ``y / (1 + 1/25)`` for the prior ``N(0, 5^2)`` and one unit-variance
  observation ``y``.
"""

from __future__ import annotations

import dataclasses
import math
import unittest
import warnings

from uncertis.stats.distributions import Categorical, Normal
from uncertis.stats.inference import ppl
from uncertis.stats.inference.ppl import ModelSpecificationError

_OBSERVATION = 0.5


def _conjugate(m) -> None:
    """One latent mean with a normal prior and one unit-variance observation."""
    mu = m.sample("mu", Normal(0.0, 5.0))
    m.observe("y", Normal(mu, 1.0), _OBSERVATION)


def _mixture(m) -> None:
    """Declare a marginalized binary label ``z`` that shifts the mean by two."""
    z = m.sample("z", Categorical({0: 0.7, 1: 0.3}), marginalize=True)
    mu = m.sample("mu", Normal(0.0, 2.0))
    m.observe("y", Normal(mu + 2.0 * z, 1.0), 1.5)


def _dynamic(m) -> None:
    """Declare a second mean and a label that exist only when ``k = 2``."""
    k = m.sample("k", Categorical({1: 0.5, 2: 0.5}), marginalize=True)
    mu0 = m.sample("mu0", Normal(0.0, 2.0))
    shift = 0.0
    if k == 2:
        z = m.sample("z", Categorical({0: 0.5, 1: 0.5}), marginalize=True)
        mu1 = m.sample("mu1", Normal(3.0, 1.0))
        shift = mu1 if z == 1 else 0.0
    m.observe("y", Normal(mu0 + shift, 1.0), 1.0)


def _rare_second_component(m) -> None:
    """Like ``_dynamic`` but ``k = 2`` has prior mass ``1e-12``."""
    k = m.sample("k", Categorical({1: 1.0 - 1e-12, 2: 1e-12}), marginalize=True)
    mu0 = m.sample("mu0", Normal(0.0, 2.0))
    shift = m.sample("mu1", Normal(3.0, 1.0)) if k == 2 else 0.0
    m.observe("y", Normal(mu0 + shift, 1.0), 1.0)


def _sample(model, **options):
    """Run a short seeded NUTS chain pair, hiding the convergence warnings."""
    settings = {"draws": 30, "warmup": 30, "chains": 2, "seed": 5}
    settings.update(options)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ppl.sample(model, **settings)


class SamplerArgumentTest(unittest.TestCase):
    """Argument checks of the inference entry points."""

    def test_zero_chains_are_refused(self) -> None:
        """Sampling needs at least one chain."""
        with self.assertRaisesRegex(ValueError, "chains must be positive"):
            ppl.sample(_conjugate, chains=0, draws=5, warmup=5)

    def test_laplace_with_zero_draws_is_refused(self) -> None:
        """A Laplace approximation with no draws has nothing to return."""
        with self.assertRaisesRegex(ValueError, "draws must be positive"):
            ppl.laplace(_conjugate, draws=0)

    def test_laplace_mode_of_a_conjugate_model_is_exact(self) -> None:
        """Mode ``y / (1 + 1/25)``: the posterior precision is ``1 + 1/25``.

        The tolerance of ``1e-6`` relative covers the finite stopping rule of
        the mode search; the true mode is a closed form.
        """
        posterior = ppl.laplace(_conjugate, draws=20, seed=1)
        expected = _OBSERVATION / (1.0 + 1.0 / 25.0)
        assert posterior.point is not None
        self.assertAlmostEqual(posterior.point["mu"] / expected, 1.0, delta=1e-6)
        self.assertEqual(posterior.warnings, ())
        self.assertIsNone(posterior.gradient_fallback_reason)
        self.assertEqual(posterior.names, ("mu",))

    def test_unknown_site_is_a_key_error(self) -> None:
        """Indexing by a name that is no latent or deterministic site fails."""
        posterior = ppl.laplace(_conjugate, draws=5, seed=1)
        with self.assertRaisesRegex(KeyError, "not a latent or deterministic site"):
            posterior["nope"]

    def test_discrete_probabilities_need_a_discrete_site(self) -> None:
        """A continuous site, or a model with no discrete site, is refused."""
        posterior = ppl.laplace(_conjugate, draws=5, seed=1)
        with self.assertRaisesRegex(KeyError, "not a marginalized discrete site"):
            posterior.discrete_probabilities("mu")
        mixed = _sample(_mixture)
        with self.assertRaisesRegex(KeyError, "not a marginalized discrete site"):
            mixed.discrete_probabilities("mu")


class GradientAndWarningTest(unittest.TestCase):
    """Gradient fallback and convergence warnings reported on the result."""

    def test_non_traceable_model_reports_why_it_fell_back(self) -> None:
        """``math.exp`` on a latent value cannot be differentiated by tape.

        With ``gradient="auto"`` the sampler falls back to central
        differences and the result must say that and why.
        """

        def opaque(m) -> None:
            """Use ``math.exp`` on a latent value, which the tape cannot follow."""
            mu = m.sample("mu", Normal(0.0, 2.0))
            scale = math.exp(0.1 * float(mu))
            m.observe("y", Normal(mu * 0 + scale, 1.0), 1.5)

        posterior = _sample(opaque, chains=1, draws=10, warmup=10)
        self.assertEqual(posterior.gradient_method, "finite-difference")
        reason = posterior.gradient_fallback_reason
        assert reason is not None
        self.assertIn("Dual", reason)

    def test_short_chains_record_convergence_warnings(self) -> None:
        """Ten warm-up and ten kept draws cannot pass the ESS check."""
        posterior = _sample(_mixture, chains=1, draws=10, warmup=10)
        self.assertGreater(len(posterior.warnings), 0)
        self.assertTrue(all(isinstance(text, str) for text in posterior.warnings))
        self.assertTrue(any("ESS" in text for text in posterior.warnings))


class DiscreteSiteTest(unittest.TestCase):
    """Names, presence and means of a marginalized discrete site."""

    @classmethod
    def setUpClass(cls) -> None:
        """Sample the mixture once."""
        cls.posterior = _sample(_mixture)

    def test_names_list_continuous_sites_then_discrete_sites(self) -> None:
        """The discrete label follows the continuous sites."""
        self.assertEqual(self.posterior.names, ("mu", "z"))

    def test_static_site_is_present_in_every_draw(self) -> None:
        """A model with a static continuous site declares it everywhere."""
        present = self.posterior.present("mu")
        self.assertEqual(present, (True,) * self.posterior.draw_count)
        self.assertEqual(self.posterior.presence_probability("mu"), 1.0)

    def test_discrete_mean_is_the_probability_weighted_support(self) -> None:
        """``E[z] = sum_v v P(z = v)`` with the probabilities summing to one."""
        probabilities = self.posterior.discrete_probabilities("z")
        self.assertAlmostEqual(math.fsum(probabilities.values()), 1.0, places=12)
        expected = math.fsum(v * p for v, p in probabilities.items())
        self.assertAlmostEqual(self.posterior.mean("z"), expected, places=12)


class DynamicStructureTest(unittest.TestCase):
    """A site that exists in one configuration only."""

    @classmethod
    def setUpClass(cls) -> None:
        """Sample the dynamic model once."""
        cls.posterior = _sample(_dynamic)

    def test_always_declared_site_is_present_everywhere(self) -> None:
        """``mu0`` is declared by both configurations."""
        draws = self.posterior.draw_count
        self.assertEqual(self.posterior.present("mu0"), (True,) * draws)
        self.assertEqual(self.posterior.presence_probability("mu0"), 1.0)

    def test_conditional_site_is_present_exactly_when_its_branch_is_drawn(self) -> None:
        """``mu1`` exists in a draw iff the drawn configuration has ``k = 2``."""
        present = self.posterior.present("mu1")
        self.assertEqual(present, tuple(k == 2 for k in self.posterior["k"]))
        probability = self.posterior.discrete_probabilities("k")[2]
        self.assertAlmostEqual(
            self.posterior.presence_probability("mu1"), probability, places=12
        )

    def test_mean_of_a_conditionally_declared_discrete_site_is_conditional(
        self,
    ) -> None:
        """``E[z | z declared] = sum_v v P(z = v) / sum_v P(z = v)``."""
        probabilities = self.posterior.discrete_probabilities("z")
        mass = math.fsum(probabilities.values())
        self.assertLess(mass, 1.0)
        expected = math.fsum(v * p for v, p in probabilities.items()) / mass
        self.assertAlmostEqual(self.posterior.mean("z"), expected, places=12)

    def test_unknown_site_presence_is_a_key_error(self) -> None:
        """A name no configuration declares has no presence probability."""
        with self.assertRaisesRegex(KeyError, "unknown site"):
            self.posterior.presence_probability("nowhere")

    def test_mean_of_a_site_no_draw_declares_is_refused(self) -> None:
        """With ``P(k = 2) = 1e-12`` no draw has ``mu1``, so it has no mean."""
        posterior = _sample(_rare_second_component)
        self.assertEqual(sum(posterior.present("mu1")), 0)
        with self.assertRaisesRegex(ValueError, "no draw declares the site 'mu1'"):
            posterior.mean("mu1")


class PseudoPriorTuningTest(unittest.TestCase):
    """Argument checks of ``tune_pseudo_priors``."""

    def test_named_sites_must_be_continuous_latent_sites(self) -> None:
        """An unknown name is refused; a known one is tuned."""
        posterior = ppl.laplace(_conjugate, draws=40, seed=1)
        with self.assertRaisesRegex(KeyError, "not a continuous latent site"):
            ppl.tune_pseudo_priors(posterior, names=["nowhere"])
        tuned = ppl.tune_pseudo_priors(posterior, names=["mu"])
        self.assertEqual(set(tuned), {"mu"})
        self.assertEqual(len(tuned["mu"].mean), 1)
        self.assertGreater(tuned["mu"].scale[0], 0.0)

    def test_pilot_with_one_draw_is_refused(self) -> None:
        """Two effective draws are the least that define a spread."""
        posterior = ppl.laplace(_conjugate, draws=1, seed=1)
        with self.assertRaisesRegex(ValueError, "fewer than two effective pilot"):
            ppl.tune_pseudo_priors(posterior, names=["mu"])

    def test_constant_pilot_coordinate_is_refused(self) -> None:
        """Identical pilot draws have zero variance and cannot set a scale."""
        posterior = ppl.laplace(_conjugate, draws=6, seed=1)
        chains = tuple(
            dataclasses.replace(
                chain,
                samples=(chain.samples[0],) * len(chain.samples),
            )
            for chain in posterior.unconstrained.chains
        )
        constant = dataclasses.replace(
            posterior,
            unconstrained=dataclasses.replace(posterior.unconstrained, chains=chains),
        )
        with self.assertRaisesRegex(ValueError, "does not vary in the pilot draws"):
            ppl.tune_pseudo_priors(constant, names=["mu"])


class PredictiveGuardTest(unittest.TestCase):
    """Argument checks of the predictive simulators."""

    def setUp(self) -> None:
        """Fit the conjugate model once per test."""
        self.posterior = ppl.laplace(_conjugate, draws=10, seed=1)

    def test_prior_predictive_needs_positive_draws(self) -> None:
        """Zero simulated datasets are refused."""
        with self.assertRaisesRegex(ValueError, "draws must be positive"):
            ppl.prior_predictive(_conjugate, draws=0)

    def test_model_must_be_callable(self) -> None:
        """A non-callable model is a type error, not a silent no-op."""
        with self.assertRaisesRegex(TypeError, "model must be callable"):
            ppl.prior_predictive(5, draws=2)

    def test_unknown_predictive_site_is_a_key_error(self) -> None:
        """Indexing a simulation by an unknown name fails."""
        simulated = ppl.prior_predictive(_conjugate, draws=3, seed=1)
        self.assertEqual(simulated.names, ("mu", "y"))
        with self.assertRaisesRegex(KeyError, "unknown site 'zz'"):
            simulated["zz"]

    def test_site_that_changes_kind_between_draws_is_refused(self) -> None:
        """A name that is latent in one run and deterministic in the next."""
        calls = [0]

        def unstable(m) -> None:
            """Declare ``a`` as latent on odd calls and deterministic on even."""
            calls[0] += 1
            if calls[0] % 2:
                m.sample("a", Normal(0.0, 1.0))
            else:
                m.deterministic("a", 1.0)

        with self.assertRaisesRegex(
            ModelSpecificationError, "changed kind between predictive draws"
        ):
            ppl.prior_predictive(unstable, draws=3, seed=1)

    def test_posterior_predictive_needs_draws(self) -> None:
        """An empty posterior, and a zero cap, are refused."""
        with self.assertRaisesRegex(ValueError, "at least one draw"):
            ppl.posterior_predictive(_conjugate, [])
        with self.assertRaisesRegex(ValueError, "max_draws must be positive"):
            ppl.posterior_predictive(_conjugate, self.posterior, max_draws=0)

    def test_predictive_mean_of_a_site_with_no_values_is_refused(self) -> None:
        """A simulation in which every draw lacks the site has no mean."""
        empty = ppl.PredictiveSamples(
            sites={"a": (None, None)}, kinds={"a": "latent"}, draws=2
        )
        with self.assertRaisesRegex(ValueError, "no draw declares the site 'a'"):
            empty.mean("a")

    def test_pvalues_need_an_observed_site(self) -> None:
        """A latent site is no observed site."""
        with self.assertRaisesRegex(KeyError, "not an observed site"):
            ppl.predictive_pvalues(
                _conjugate, self.posterior, "mu", statistics={"mean": lambda y: y[0]}
            )

    def test_pvalues_need_the_model_to_simulate_the_site(self) -> None:
        """A model that no longer simulates the observed site is refused."""

        def silent(m) -> None:
            """Declare the latent mean but no observation."""
            m.sample("mu", Normal(0.0, 5.0))

        with self.assertRaisesRegex(ModelSpecificationError, "was not simulated"):
            ppl.predictive_pvalues(
                silent,
                self.posterior,
                "y",
                statistics={"mean": lambda y: y[0]},
                max_draws=3,
            )


if __name__ == "__main__":
    unittest.main()
