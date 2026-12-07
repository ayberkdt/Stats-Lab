"""Guard branches of the probabilistic-program tracer and its density.

Refusals are checked for the exception type and a fragment of the message.
Value-returning branches use closed forms written in the docstrings:

* a custom law that raises ``ValueError`` for an invalid parameter makes the
  joint density ``-inf`` there (the documented mapping of numerical failures),
  and under dynamic site structure the configuration that failed gets zero
  weight while the others keep their closed-form value;
* with the marginalized label ``z in {0, 1}`` of probability ``1/2`` each, one
  unit-variance observation ``y`` and a standard normal ``mu``, the log
  weights of the two configurations are
  ``log(1/2) + log N(mu; 0, 1) + log N(y; mu + z, 1)``;
* a tuned pseudo-prior replaces the prior of an absent site by its own normal
  density, so for one plate iteration with an optional offset ``w`` the sum
  over the label is ``(1/2) N(y; mu, 1) (q(w) + p(w))``.
"""

from __future__ import annotations

import math
import unittest

from uncertis.core.random_streams import resolve_stream
from uncertis.stats.distributions import (
    Categorical,
    Normal,
    RealSupport,
)
from uncertis.stats.inference import ppl
from uncertis.stats.inference.ppl import (
    Bijection,
    ModelHandle,
    ModelIR,
    ModelSpecificationError,
    PseudoPrior,
    bijection_for,
)
from uncertis.stats.inference.ppl._program import _nan_value
from uncertis.stats.multivariate import Dirichlet, Multinomial, MultivariateNormal

_LOG_SQRT_TWO_PI = 0.5 * math.log(2.0 * math.pi)


def _log_phi(x: float, mu: float = 0.0, sigma: float = 1.0) -> float:
    """Return the normal log-density, the reference for every closed form."""
    z = (x - mu) / sigma
    return -0.5 * z * z - math.log(sigma) - _LOG_SQRT_TWO_PI


class _Law:
    """A normal law that fails numerically on request, with no parameter checks."""

    support = RealSupport(None, None)

    def __init__(self, mu: float, sigma: float = 1.0, *, fragile: bool = False) -> None:
        """Store the parameters; ``fragile`` makes ``mu < 0`` an invalid parameter."""
        self.mu = mu
        self.sigma = sigma
        self.fragile = fragile

    def log_pdf(self, x: float) -> float:
        """Return the normal log-density, raising ``ValueError`` when fragile."""
        if self.fragile and self.mu < 0.0:
            raise ValueError("invalid parameter")
        return _log_phi(x, self.mu, self.sigma)

    def sample(self, size: int = 1, *, seed: int | None = None) -> tuple[float, ...]:
        """Return deterministic draws; not used for any statistical claim."""
        return (float(self.mu),) * size


class _Constant:
    """A law whose log-density is a fixed number, to probe non-finite results."""

    support = RealSupport(None, None)

    def __init__(self, value: float) -> None:
        """Store the value returned as the log-density."""
        self.value = value

    def log_pdf(self, x: float) -> float:
        """Return the stored value."""
        return self.value


class _NoDensity:
    """A law with a support but neither ``log_pdf`` nor ``log_pmf``."""

    support = RealSupport(None, None)


class _NoSampler:
    """A law with a density but no ``sample`` method."""

    support = RealSupport(None, None)

    def log_pdf(self, x: float) -> float:
        """Return an unnormalised standard normal log-density."""
        return -0.5 * x * x


def _trace_error(model, fragment: str) -> None:
    """Assert that tracing ``model`` raises a specification error with ``fragment``."""
    with unittest.TestCase().assertRaisesRegex(ModelSpecificationError, fragment):
        ppl.trace(model)


class BijectionGuardTest(unittest.TestCase):
    """Validation and inversion of the bijections to unconstrained space."""

    def test_unknown_kind_is_refused(self) -> None:
        """Only identity, lower, upper and interval exist."""
        with self.assertRaisesRegex(ValueError, "unknown bijection kind"):
            Bijection("weird")  # type: ignore[arg-type]

    def test_bounds_must_match_the_kind(self) -> None:
        """A bound that the kind does not use, or a missing one, is refused."""
        with self.assertRaisesRegex(ValueError, "wrong lower bound"):
            Bijection("lower", None, None)
        with self.assertRaisesRegex(ValueError, "wrong lower bound"):
            Bijection("identity", 1.0, None)
        with self.assertRaisesRegex(ValueError, "wrong upper bound"):
            Bijection("lower", 0.0, 1.0)
        with self.assertRaisesRegex(ValueError, "wrong upper bound"):
            Bijection("upper", None, None)
        with self.assertRaisesRegex(ValueError, "wrong lower bound"):
            Bijection("upper", 0.0, 1.0)

    def test_interval_needs_ordered_bounds(self) -> None:
        """An interval with equal bounds has no interior."""
        with self.assertRaisesRegex(ValueError, "lower < upper"):
            Bijection("interval", 1.0, 1.0)

    def test_inverse_refuses_values_outside_the_support(self) -> None:
        """The boundary itself is outside every open support."""
        with self.assertRaisesRegex(ValueError, "exceed the lower bound"):
            Bijection("lower", 2.0).inverse(2.0)
        with self.assertRaisesRegex(ValueError, "below the upper bound"):
            Bijection("upper", None, 2.0).inverse(2.0)
        with self.assertRaisesRegex(ValueError, "strictly inside"):
            Bijection("interval", 0.0, 1.0).inverse(1.0)

    def test_label_of_a_shifted_lower_bound(self) -> None:
        """The coordinate of ``x > 2`` is ``log(x - 2)``; at zero, ``log(x)``."""
        self.assertEqual(Bijection("lower", 2.0).label("x"), "log(x - 2)")
        self.assertEqual(Bijection("lower", 0.0).label("x"), "log(x)")

    def test_closed_single_point_support_is_refused(self) -> None:
        """A support ``[1, 1]`` has no free coordinate."""
        support = RealSupport(1.0, 1.0, lower_closed=True, upper_closed=True)
        with self.assertRaisesRegex(ModelSpecificationError, "degenerate support"):
            bijection_for(support)


class PseudoPriorGuardTest(unittest.TestCase):
    """Validation of the tuned pseudo-prior moments."""

    def test_moments_are_validated(self) -> None:
        """Empty, unequal, non-finite or non-positive moments are refused."""
        with self.assertRaisesRegex(ValueError, "non-empty and of one length"):
            PseudoPrior((), ())
        with self.assertRaisesRegex(ValueError, "non-empty and of one length"):
            PseudoPrior((1.0,), (1.0, 2.0))
        with self.assertRaisesRegex(ValueError, "means must be finite"):
            PseudoPrior((math.inf,), (1.0,))
        with self.assertRaisesRegex(ValueError, "scales must be finite and positive"):
            PseudoPrior((0.0,), (0.0,))


class SiteDeclarationTest(unittest.TestCase):
    """Refusals of malformed site declarations at trace time."""

    def test_site_names_must_be_non_empty_strings(self) -> None:
        """Integers and the empty string are not names."""
        for name in ("", 3):

            def model(m, name=name) -> None:
                """Declare one site with an invalid name."""
                m.sample(name, Normal(0.0, 1.0))

            with self.subTest(name=name):
                _trace_error(model, "non-empty strings")

    def test_empty_distribution_list_is_refused(self) -> None:
        """A site of an empty list of laws has no elements."""

        def model(m) -> None:
            """Declare a site of no laws."""
            m.sample("x", [])

        _trace_error(model, "empty distribution list")

    def test_shape_must_be_a_positive_integer(self) -> None:
        """Shape ``(2,)`` is accepted as ``2``; zero and booleans are refused."""

        def accepted(m) -> None:
            """Declare a vector site by a one-tuple shape."""
            m.sample("x", Normal(0.0, 1.0), shape=(2,))

        self.assertEqual(ppl.trace(accepted).site("x").size, 2)
        for shape in (0, True):

            def refused(m, shape=shape) -> None:
                """Declare a vector site by an invalid shape."""
                m.sample("x", Normal(0.0, 1.0), shape=shape)

            with self.subTest(shape=shape):
                _trace_error(refused, "shape must be None or a positive integer")

    def test_unknown_reparameterisation_is_refused(self) -> None:
        """Only ``'noncentered'`` is a reparameterisation."""

        def model(m) -> None:
            """Declare a latent site with an unknown reparameterisation."""
            m.sample("x", Normal(0.0, 1.0), reparam="centered")

        _trace_error(model, "unknown reparam")

    def test_discrete_site_refusals(self) -> None:
        """Reparameterisation, shape of a joint law and infinite support."""

        def reparam(m) -> None:
            """Reparameterise a discrete site."""
            m.sample(
                "z",
                Categorical({0: 0.5, 1: 0.5}),
                marginalize=True,
                reparam="noncentered",
            )

        def joint(m) -> None:
            """Give a shape to a multinomial site."""
            m.sample("z", Multinomial(3, [0.5, 0.5]), shape=2, marginalize=True)

        def infinite(m) -> None:
            """Marginalize a continuous law."""
            m.sample("z", Normal(0.0, 1.0), marginalize=True)

        def infinite_list(m) -> None:
            """Marginalize a vector of continuous laws."""
            m.sample("z", [Normal(0.0, 1.0), Normal(0.0, 1.0)], marginalize=True)

        _trace_error(reparam, "reparam does not apply")
        _trace_error(joint, "shape does not apply to a joint law")
        _trace_error(infinite, "needs a finite discrete support")
        _trace_error(infinite_list, "needs a finite discrete support")

    def test_scope_names_and_sizes_are_checked(self) -> None:
        """Plates and chains need a name and a positive integer size."""

        def empty_name(m) -> None:
            """Open a plate with an empty name."""
            for _ in m.plate("", 3):
                pass

        def zero_size(m) -> None:
            """Open a plate of size zero."""
            for _ in m.plate("p", 0):
                pass

        def nested(m) -> None:
            """Open a plate inside a plate of the same name."""
            for _ in m.plate("p", 2):
                for _ in m.plate("p", 2):
                    pass

        def chain(m) -> None:
            """Open a Markov chain of length zero."""
            for _ in m.markov("c", 0):
                pass

        _trace_error(empty_name, "names must be non-empty strings")
        _trace_error(zero_size, "size must be a positive integer")
        _trace_error(nested, "nested in a plate of the same name")
        _trace_error(chain, "size must be a positive integer")

    def test_a_site_that_changes_its_discrete_count_between_branches(self) -> None:
        """One enumerated branch declares fewer discrete sites than the first."""

        def model(m) -> None:
            """Declare ``u`` only when ``z = 0``, the first enumerated branch."""
            for i in m.plate("d", 2):
                z = m.sample(f"z[{i}]", Categorical({0: 0.5, 1: 0.5}), marginalize=True)
                if z == 0:
                    m.sample(f"u[{i}]", Categorical({0: 0.5, 1: 0.5}), marginalize=True)

        _trace_error(model, "different number of discrete sites")

    def test_a_branch_that_enumerates_more_than_the_first_is_refused(self) -> None:
        """The reverse layout fails at the extra site."""

        def model(m) -> None:
            """Declare ``u`` only when ``z = 1``, a later enumerated branch."""
            for i in m.plate("d", 2):
                z = m.sample(f"z[{i}]", Categorical({0: 0.5, 1: 0.5}), marginalize=True)
                if z == 1:
                    m.sample(f"u[{i}]", Categorical({0: 0.5, 1: 0.5}), marginalize=True)

        _trace_error(model, "differs between enumerated branches")


class ObservationGuardTest(unittest.TestCase):
    """Validation of observed data and of deterministic values."""

    def test_scalar_data_must_be_finite_reals(self) -> None:
        """NaN, booleans and strings inside the data are refused."""
        cases = {
            "finite": math.nan,
            "real numbers": True,
            "a number or a sequence": "abc",
        }
        for fragment, data in cases.items():

            def model(m, data=data) -> None:
                """Observe one value that is not a finite real."""
                m.observe("y", Normal(0.0, 1.0), data)

            with self.subTest(data=data):
                _trace_error(model, fragment)

    def test_sequence_data_checks(self) -> None:
        """Empty data, a wrong shape and a mixed-type element are refused."""

        def empty(m) -> None:
            """Observe an empty sequence."""
            m.observe("y", Normal(0.0, 1.0), [])

        def mismatched(m) -> None:
            """Declare shape three for two values."""
            m.observe("y", Normal(0.0, 1.0), [1.0, 2.0], shape=3)

        def scalar_with_shape(m) -> None:
            """Declare a vector shape for a scalar."""
            m.observe("y", Normal(0.0, 1.0), 1.0, shape=3)

        def two_laws_one_value(m) -> None:
            """Give two laws to a scalar datum."""
            m.observe("y", [Normal(0.0, 1.0), Normal(0.0, 1.0)], 1.0)

        def text_element(m) -> None:
            """Observe a sequence with a string element."""
            m.observe("y", Normal(0.0, 1.0), [1.0, "a"])

        _trace_error(empty, "must be non-empty")
        _trace_error(mismatched, "shape does not match the data")
        _trace_error(scalar_with_shape, "scalar data with a vector shape")
        _trace_error(two_laws_one_value, "do not match the data")
        _trace_error(text_element, "must be real numbers")

    def test_observed_site_without_data_has_no_density(self) -> None:
        """Tracing allows missing data, evaluating the density does not."""

        def model(m) -> None:
            """Observe with no value."""
            m.observe("y", Normal(0.0, 1.0))

        program = ppl.trace(model)
        self.assertIsNone(program.sites[0].value)
        with self.assertRaisesRegex(ModelSpecificationError, "has no data"):
            program.log_density(())
        with self.assertRaisesRegex(ModelSpecificationError, "has no data"):
            program.observed_data("y")

    def test_joint_law_data_checks(self) -> None:
        """Vector data of a joint law: shape, type, emptiness and finiteness."""
        law = MultivariateNormal([0.0, 0.0], [[1.0, 0.0], [0.0, 1.0]])

        def with_shape(m) -> None:
            """Give a shape to a joint law."""
            m.observe("y", law, [1.0, 2.0], shape=2)

        def scalar(m) -> None:
            """Observe a scalar under a joint law."""
            m.observe("y", law, 5.0)

        def text(m) -> None:
            """Observe a string under a joint law."""
            m.observe("y", law, "ab")

        def empty(m) -> None:
            """Observe an empty vector."""
            m.observe("y", law, [])

        def not_finite(m) -> None:
            """Observe a vector with a NaN."""
            m.observe("y", law, [1.0, math.nan])

        def missing(m) -> None:
            """Observe a joint law without data."""
            m.observe("y", law)

        _trace_error(with_shape, "shape does not apply to a joint law")
        _trace_error(scalar, "must be a vector or a matrix")
        _trace_error(text, "must be a vector or a matrix")
        _trace_error(empty, "must be non-empty")
        _trace_error(not_finite, "must be finite")
        self.assertIsNone(ppl.trace(missing).sites[0].value)
        with self.assertRaisesRegex(ModelSpecificationError, "has no data"):
            ppl.trace(missing).log_density(())

    def test_joint_matrix_data_is_flattened(self) -> None:
        """A 2 x 2 matrix observation has four elements."""
        law = MultivariateNormal([0.0, 0.0], [[1.0, 0.0], [0.0, 1.0]])

        def model(m) -> None:
            """Observe a matrix under a joint law."""
            m.observe("y", law, [[1.0, 2.0], [3.0, 4.0]])

        self.assertEqual(ppl.trace(model).site("y").size, 4)

    def test_deterministic_values_must_be_non_empty_real_numbers(self) -> None:
        """Strings, ``None``, empty sequences and mixed sequences are refused."""
        cases = {
            "must hold real numbers": [[1.0, "a"], "abc", None],
            "must be non-empty": [[]],
        }
        for fragment, values in cases.items():
            for value in values:

                def model(m, value=value) -> None:
                    """Declare one deterministic site with an invalid value."""
                    m.deterministic("d", value)

                with self.subTest(value=value):
                    _trace_error(model, fragment)


class TraceEntryTest(unittest.TestCase):
    """Argument checks of ``trace`` and ``condition``."""

    def test_model_must_be_callable(self) -> None:
        """A non-callable is a type error for both entry points."""
        with self.assertRaisesRegex(TypeError, "model must be callable"):
            ppl.trace(5)  # type: ignore[arg-type]
        with self.assertRaisesRegex(TypeError, "model must be callable"):
            ppl.condition(5, {})  # type: ignore[arg-type]

    def test_condition_on_an_undeclared_site_is_refused(self) -> None:
        """A condition naming a site the model never declares is a typo."""

        def model(m) -> None:
            """Declare one latent mean and one observation."""
            mu = m.sample("mu", Normal(0.0, 1.0))
            m.observe("y", Normal(mu, 1.0), 1.0)

        with self.assertRaisesRegex(ModelSpecificationError, "never declares"):
            ppl.trace(ppl.condition(model, {"nowhere": 1.0}))


def _conjugate(m) -> None:
    """One latent mean, one vector latent and one scalar observation."""
    mu = m.sample("mu", Normal(0.0, 1.0))
    m.sample("th", Normal(0.0, 1.0), shape=3)
    m.observe("y", Normal(mu, 1.0), 1.0)


def _stable_discrete(m) -> None:
    """Declare a marginalized label that shifts the mean of one observation."""
    z = m.sample("z", Categorical({0: 0.5, 1: 0.5}), marginalize=True)
    mu = m.sample("mu", Normal(0.0, 1.0))
    m.observe("y", Normal(mu + z, 1.0), 0.5)


class ModelIRGuardTest(unittest.TestCase):
    """Lookups and conversions of the traced program."""

    @classmethod
    def setUpClass(cls) -> None:
        """Trace the shared models once."""
        cls.program = ppl.trace(_conjugate)
        cls.discrete = ppl.trace(_stable_discrete)

    def test_unknown_names_are_key_errors(self) -> None:
        """Site and presence lookups fail loudly for an unknown name."""
        with self.assertRaisesRegex(KeyError, "unknown site 'q'"):
            self.program.site("q")
        with self.assertRaisesRegex(KeyError, "unknown site 'q'"):
            self.program.presence("q")

    def test_observed_data_of_a_latent_site_is_refused(self) -> None:
        """Only observed sites carry data; a scalar datum comes back as a float."""
        with self.assertRaisesRegex(KeyError, "not an observed site"):
            self.program.observed_data("mu")
        self.assertEqual(self.program.observed_data("y"), 1.0)

    def test_no_deterministic_sites(self) -> None:
        """A model without ``m.deterministic`` has an empty tuple of them."""
        self.assertEqual(self.program.deterministic_sites, ())

    def test_vector_of_the_wrong_length_is_refused(self) -> None:
        """The model has four free coordinates, ``mu`` and three of ``th``."""
        with self.assertRaisesRegex(ModelSpecificationError, "length 2, expected 4"):
            self.program.log_density((0.0, 0.0))

    def test_unflatten_splits_scalars_and_vectors(self) -> None:
        """``(1, 2, 3, 4)`` is ``mu = 1`` and ``th = (2, 3, 4)``."""
        self.assertEqual(
            self.program.unflatten((1.0, 2.0, 3.0, 4.0)),
            {"mu": 1.0, "th": (2.0, 3.0, 4.0)},
        )
        with self.assertRaisesRegex(ValueError, "does not match the constrained"):
            self.program.unflatten((1.0, 2.0))

    def test_discrete_site_has_no_free_coordinates(self) -> None:
        """A marginalized label is summed out, so it has zero free length."""
        (label,) = self.discrete.discrete_sites
        self.assertEqual(label.free_length, 0)

    def test_recovery_record_of_a_static_discrete_model(self) -> None:
        """Weights ``log(1/2) + log N(mu) + log N(0.5; mu + z, 1)`` at ``mu = 0.3``."""
        conditional, values = self.discrete.recovery_record((0.3,))
        self.assertEqual(conditional.names, ("z",))
        for z, weight in enumerate(conditional.log_weights):
            expected = math.log(0.5) + _log_phi(0.3) + _log_phi(0.5, 0.3 + z)
            self.assertAlmostEqual(weight, expected, delta=1e-12)
        self.assertEqual(values, [{"mu": 0.3}, {"mu": 0.3}])
        self.assertEqual(self.discrete.most_probable_discrete((0.3,)), {"z": 0})

    def test_recovery_record_needs_a_discrete_site(self) -> None:
        """A model without discrete sites has nothing to recover."""
        with self.assertRaisesRegex(ModelSpecificationError, "no discrete sites"):
            self.program.recovery_record((0.0,) * 4)

    def test_structures_default_to_the_global_configurations(self) -> None:
        """A program rebuilt without structures enumerates ``z = 0`` and ``z = 1``."""
        rebuilt = ModelIR(self.discrete.model, self.discrete.sites)
        self.assertEqual([s.assignment for s in rebuilt.structures], [(0,), (1,)])
        self.assertEqual(
            [s.choices for s in rebuilt.structures], [(("z", 0),), (("z", 1),)]
        )

    def test_not_a_number_value_has_the_shape_of_the_site(self) -> None:
        """Scalars, vectors and simplices have a not-a-number value of their shape."""

        def model(m) -> None:
            """Declare a scalar, a vector and a three-simplex."""
            m.sample("a", Normal(0.0, 1.0))
            m.sample("b", Normal(0.0, 1.0), shape=2)
            m.sample("c", Dirichlet([1.0, 1.0, 1.0]))

        program = ppl.trace(model)
        scalar, vector, simplex = (program.site(n) for n in ("a", "b", "c"))
        self.assertTrue(math.isnan(_nan_value(scalar)))  # type: ignore[arg-type]
        self.assertEqual(len(_nan_value(vector)), 2)  # type: ignore[arg-type]
        self.assertTrue(all(math.isnan(v) for v in _nan_value(vector)))  # type: ignore[union-attr]
        nan_simplex = _nan_value(simplex)
        self.assertEqual(len(nan_simplex), 3)  # type: ignore[arg-type]
        self.assertTrue(all(math.isnan(v) for v in nan_simplex))  # type: ignore[union-attr]


class DensityGuardTest(unittest.TestCase):
    """Non-finite densities, missing densities and starting points."""

    def test_law_without_a_density_method_is_refused(self) -> None:
        """A site whose law has neither ``log_pdf`` nor ``log_pmf`` cannot be scored."""

        def model(m) -> None:
            """Observe through a law with no density."""
            m.observe("y", _NoDensity(), 1.0)

        with self.assertRaisesRegex(ModelSpecificationError, "neither log_pdf"):
            ppl.trace(model).log_density(())

    def test_law_without_a_sampler_cannot_be_simulated(self) -> None:
        """Simulation needs ``sample``; a density alone is not enough."""

        def model(m) -> None:
            """Declare a latent site through a law with no sampler."""
            m.sample("x", _NoSampler())

        with self.assertRaisesRegex(ModelSpecificationError, "no sample method"):
            ppl.prior_predictive(model, draws=2)

    def test_non_finite_log_density_is_minus_infinity(self) -> None:
        """NaN and ``+inf`` are mapped to ``-inf``, as the docstring states."""
        for value in (math.nan, math.inf):

            def model(m, value=value) -> None:
                """Observe through a law with a fixed log-density."""
                m.observe("y", _Constant(value), 1.0)

            with self.subTest(value=value):
                self.assertEqual(ppl.trace(model).log_density(()), -math.inf)

    def test_starting_point_search_gives_up_on_a_zero_density(self) -> None:
        """No finite density anywhere: radius zero and positive both fail."""

        def model(m) -> None:
            """Declare a latent site with an everywhere non-finite likelihood."""
            m.sample("mu", Normal(0.0, 1.0))
            m.observe("y", _Constant(math.nan), 1.0)

        program = ppl.trace(model)
        stream = resolve_stream(1)
        with self.assertRaisesRegex(ValueError, "could not find a starting point"):
            program.initial_point(stream)
        with self.assertRaisesRegex(ValueError, "could not find a starting point"):
            program.initial_point(stream, radius=0.0)
        with self.assertRaisesRegex(ValueError, "init_radius must be finite"):
            program.initial_point(stream, radius=-1.0)

    def test_structure_that_depends_on_a_continuous_value_is_refused(self) -> None:
        """Three ways to change the site structure with the value of ``mu``."""

        def appears(m) -> None:
            """Declare ``extra`` only when ``mu > 0`` (not at the trace point)."""
            if m.sample("mu", Normal(0.0, 1.0)) > 0:
                m.sample("extra", Normal(0.0, 1.0))

        def disappears(m) -> None:
            """Declare ``extra`` only when ``mu <= 0`` (at the trace point)."""
            if m.sample("mu", Normal(0.0, 1.0)) <= 0:
                m.sample("extra", Normal(0.0, 1.0))

        def renamed(m) -> None:
            """Rename the second site according to the sign of ``mu``."""
            mu = m.sample("mu", Normal(0.0, 1.0))
            m.sample("a" if mu <= 0 else "b", Normal(0.0, 1.0))

        with self.assertRaisesRegex(ModelSpecificationError, "was not present"):
            ppl.trace(appears).log_density((1.0,))
        with self.assertRaisesRegex(ModelSpecificationError, "was not visited"):
            ppl.trace(disappears).log_density((1.0, 0.0))
        with self.assertRaisesRegex(ModelSpecificationError, "expected latent site"):
            ppl.trace(renamed).log_density((1.0, 0.0))

    def test_unconstrained_vector_shorter_than_the_model_is_refused(self) -> None:
        """A handle in density mode checks the length of its vector."""
        handle = ModelHandle("density", unconstrained=())
        with self.assertRaisesRegex(ModelSpecificationError, "shorter than the model"):
            handle.sample("x", Normal(0.0, 1.0))
        simplex = ModelHandle("density", unconstrained=(0.0,))
        with self.assertRaisesRegex(ModelSpecificationError, "shorter than the model"):
            simplex.sample("p", Dirichlet([1.0, 1.0, 1.0]))


def _dynamic_with_fragile_first_branch(m) -> None:
    """Two configurations; the first fails numerically when ``mu0 < 0``."""
    k = m.sample("k", Categorical({1: 0.5, 2: 0.5}), marginalize=True)
    mu0 = m.sample("mu0", Normal(0.0, 1.0))
    if k == 1:
        m.observe("y", _Law(mu0, 1.0, fragile=True), 1.0)
    else:
        s = m.sample("s", Normal(0.0, 1.0))
        m.observe("y", _Law(mu0 + s, 1.0), 1.0)


class DynamicFailureTest(unittest.TestCase):
    """A configuration that fails numerically gets zero weight."""

    def test_failed_first_configuration_leaves_the_second_one(self) -> None:
        """At ``mu0 = -0.4`` configuration 1 raises; configuration 2 stays.

        Configuration 2 declares every site, so its total is
        ``log(1/2) + log N(mu0) + log N(s) + log N(1; mu0 + s, 1)``, and it is
        the whole density. Where configuration 1 does not fail the density is
        the sum of both totals, the second padded with nothing and the first
        with the prior of ``s``.
        """
        program = ppl.trace(_dynamic_with_fragile_first_branch)
        mu0, s = -0.4, 0.7
        only_second = (
            math.log(0.5) + _log_phi(mu0) + _log_phi(s) + _log_phi(1.0, mu0 + s)
        )
        self.assertAlmostEqual(program.log_density((mu0, s)), only_second, delta=1e-12)
        mu0 = 0.4
        first = math.log(0.5) + _log_phi(mu0) + _log_phi(1.0, mu0) + _log_phi(s)
        second = math.log(0.5) + _log_phi(mu0) + _log_phi(s) + _log_phi(1.0, mu0 + s)
        both = max(first, second) + math.log(
            math.exp(first - max(first, second)) + math.exp(second - max(first, second))
        )
        self.assertAlmostEqual(program.log_density((mu0, s)), both, delta=1e-12)

    def test_failed_configuration_with_a_tuned_pseudo_prior_has_zero_weight(
        self,
    ) -> None:
        """With a tuned pseudo-prior for ``s`` the failed one is still dropped."""
        program = ppl.trace(_dynamic_with_fragile_first_branch).with_pseudo_priors(
            {"s": PseudoPrior((0.0,), (2.0,))}
        )
        mu0, s = -0.4, 0.7
        only_second = (
            math.log(0.5) + _log_phi(mu0) + _log_phi(s) + _log_phi(1.0, mu0 + s)
        )
        self.assertAlmostEqual(program.log_density((mu0, s)), only_second, delta=1e-12)


def _local_offsets(m) -> None:
    """Each of two iterations has an optional offset ``w`` chosen by a label."""
    mu = m.sample("mu", Normal(0.0, 1.0))
    for i in m.plate("d", 2):
        z = m.sample(f"z[{i}]", Categorical({0: 0.5, 1: 0.5}), marginalize=True)
        if z == 1:
            m.sample(f"w[{i}]", Normal(0.0, 1.0))
        m.observe(f"y[{i}]", Normal(mu, 1.0), 0.5)


class PseudoPriorLocalTest(unittest.TestCase):
    """Tuned pseudo-priors inside plate iterations."""

    def test_tuned_pseudo_prior_enters_the_per_iteration_sum(self) -> None:
        """``log N(mu) + sum_i log[(1/2) N(0.5; mu, 1) (q(w_i) + p(w_i))]``."""
        base = ppl.trace(_local_offsets)
        self.assertEqual(base.unconstrained_names, ("mu", "w[0]", "w[1]"))
        tuned = base.with_pseudo_priors(
            {"w[0]": PseudoPrior((1.0,), (2.0,)), "w[1]": PseudoPrior((1.0,), (2.0,))}
        )
        mu, w = 0.1, (0.2, 0.3)
        expected = _log_phi(mu)
        for value in w:
            q = math.exp(_log_phi(value, 1.0, 2.0))
            p = math.exp(_log_phi(value))
            expected += math.log(0.5 * math.exp(_log_phi(0.5, mu)) * (q + p))
        self.assertAlmostEqual(tuned.log_density((mu, *w)), expected, delta=1e-12)
        untuned = _log_phi(mu)
        for value in w:
            p = math.exp(_log_phi(value))
            untuned += math.log(0.5 * math.exp(_log_phi(0.5, mu)) * 2.0 * p)
        self.assertAlmostEqual(base.log_density((mu, *w)), untuned, delta=1e-12)


class GenerateModeTest(unittest.TestCase):
    """Replaying a model with fixed latent values."""

    def test_scalar_site_refuses_a_sequence(self) -> None:
        """A scalar latent site cannot be fixed to a pair."""
        with self.assertRaisesRegex(ModelSpecificationError, "must be a scalar"):
            ppl.posterior_predictive(
                _conjugate, [{"mu": (1.0, 2.0), "th": (0.0, 0.0, 0.0)}]
            )

    def test_vector_site_needs_a_sequence_of_the_right_length(self) -> None:
        """A pair or a scalar cannot fix a site of three elements."""
        for fixed in ((0.0, 0.0), 1.0):
            with self.subTest(fixed=fixed):
                with self.assertRaisesRegex(
                    ModelSpecificationError, "sequence of length 3"
                ):
                    ppl.posterior_predictive(_conjugate, [{"mu": 1.0, "th": fixed}])

    def test_vector_site_accepts_a_list(self) -> None:
        """A list fixes a vector site exactly."""
        replicated = ppl.posterior_predictive(
            _conjugate, [{"mu": 1.0, "th": [0.0, 1.0, 2.0]}]
        )
        self.assertEqual(replicated.sites["th"], ((0.0, 1.0, 2.0),))

    def test_latent_site_without_a_posterior_value_is_refused(self) -> None:
        """A draw that lacks a latent site cannot be replayed."""
        with self.assertRaisesRegex(ModelSpecificationError, "no posterior value"):
            ppl.posterior_predictive(_conjugate, [{"mu": 1.0}])

    def test_structured_site_without_a_posterior_value_is_refused(self) -> None:
        """The same check for a simplex-valued site."""

        def model(m) -> None:
            """Declare a simplex and an observation."""
            m.sample("p", Dirichlet([1.0, 1.0, 1.0]))
            m.observe("y", Normal(0.0, 1.0), 0.0)

        with self.assertRaisesRegex(ModelSpecificationError, "no posterior value"):
            ppl.posterior_predictive(model, [{}])

    def test_fixed_discrete_value_must_lie_in_the_support(self) -> None:
        """Label ``5`` is outside ``{0, 1}``; label ``1`` is replayed as given."""
        with self.assertRaisesRegex(ModelSpecificationError, "not in the support"):
            ppl.posterior_predictive(_stable_discrete, [{"mu": 1.0, "z": 5}])
        replicated = ppl.posterior_predictive(_stable_discrete, [{"mu": 1.0, "z": 1}])
        self.assertEqual(replicated.sites["z"], (1,))

    def test_vector_discrete_site_is_drawn_and_replayed_as_tuples(self) -> None:
        """Independent labels are drawn as pairs and a list fixes a pair."""

        def model(m) -> None:
            """Two independent binary labels and one latent mean."""
            m.sample(
                "z",
                [Categorical({0: 0.5, 1: 0.5}), Categorical({0: 0.5, 1: 0.5})],
                marginalize=True,
            )
            mu = m.sample("mu", Normal(0.0, 1.0))
            m.observe("y", Normal(mu, 1.0), 1.0)

        drawn = ppl.prior_predictive(model, draws=4, seed=1)
        for value in drawn.sites["z"]:
            self.assertIsInstance(value, tuple)
            self.assertEqual(len(value), 2)
            self.assertTrue(set(value) <= {0, 1})
        fixed = ppl.posterior_predictive(model, [{"mu": 1.0, "z": [0, 1]}])
        self.assertEqual(fixed.sites["z"], ((0, 1),))


class CustomObservationTest(unittest.TestCase):
    """Behaviour around hand-written laws."""

    def test_fragile_law_maps_a_value_error_to_minus_infinity(self) -> None:
        """A law that raises ``ValueError`` makes the density ``-inf`` there."""

        def model(m) -> None:
            """Observe through a law that is invalid for a negative location."""
            mu = m.sample("mu", Normal(0.0, 1.0))
            m.observe("y", _Law(mu, 1.0, fragile=True), 1.0)

        program = ppl.trace(model)
        self.assertEqual(program.log_density((-0.5,)), -math.inf)
        self.assertAlmostEqual(
            program.log_density((0.5,)),
            _log_phi(0.5) + _log_phi(1.0, 0.5),
            delta=1e-12,
        )


def _dynamic_noncentered(m) -> None:
    """Two configurations; only the second declares a noncentered offset ``s``."""
    k = m.sample("k", Categorical({1: 0.5, 2: 0.5}), marginalize=True)
    mu0 = m.sample("mu0", Normal(0.0, 1.0))
    if k == 2:
        s = m.sample("s", Normal(0.0, 1.0), reparam="noncentered")
        m.observe("y", Normal(mu0 + s, 1.0), 1.0)
    else:
        m.observe("y", Normal(mu0, 1.0), 1.0)


def _dynamic_infinite_second_branch(m) -> None:
    """Two configurations; the second scores the datum with ``+inf``."""
    k = m.sample("k", Categorical({1: 0.5, 2: 0.5}), marginalize=True)
    mu0 = m.sample("mu0", Normal(0.0, 1.0))
    if k == 2:
        m.observe("y", _Constant(math.inf), 1.0)
    else:
        m.observe("y", Normal(mu0, 1.0), 1.0)


def _plate_labels(m) -> None:
    """One label per observation inside a plate, with no structural branching."""
    mu = m.sample("mu", Normal(0.0, 1.0))
    for i in m.plate("d", 2):
        z = m.sample(f"z[{i}]", Categorical({0: 0.5, 1: 0.5}), marginalize=True)
        m.observe(f"y[{i}]", Normal(mu + z, 1.0), (0.5, 1.5)[i])


def _local_noncentered(m) -> None:
    """Like ``_local_offsets`` with the offset written in noncentered form."""
    mu = m.sample("mu", Normal(0.0, 1.0))
    for i in m.plate("d", 2):
        z = m.sample(f"z[{i}]", Categorical({0: 0.5, 1: 0.5}), marginalize=True)
        if z == 1:
            m.sample(f"w[{i}]", Normal(0.0, 1.0), reparam="noncentered")
        m.observe(f"y[{i}]", Normal(mu, 1.0), 0.5)


class EvaluationBranchTest(unittest.TestCase):
    """Evaluation paths that only dynamic or plate-local models reach."""

    def test_elementwise_argument_checks(self) -> None:
        """Sequence arguments must share one length, and at least one is needed."""
        with self.assertRaisesRegex(ValueError, "share one length"):
            ppl.elementwise(Normal, [1.0, 2.0], [1.0, 2.0, 3.0])
        with self.assertRaisesRegex(ValueError, "at least one sequence"):
            ppl.elementwise(Normal, 1.0, 2.0)

    def test_pseudo_prior_density_and_length_check(self) -> None:
        """``q`` is the normal density with the given moments on each coordinate."""
        prior = PseudoPrior((1.0,), (2.0,))
        self.assertAlmostEqual(
            prior.log_density([0.5]), _log_phi(0.5, 1.0, 2.0), delta=1e-14
        )
        with self.assertRaisesRegex(ValueError, "wrong length"):
            prior.log_density([0.5, 0.5])

    def test_deterministic_sequence_is_recorded_with_its_size(self) -> None:
        """A pair of values is a deterministic site of size two."""

        def model(m) -> None:
            """Record ``(mu, 2)`` as a deterministic pair."""
            mu = m.sample("mu", Normal(0.0, 1.0))
            m.deterministic("d", (mu, 2.0))

        program = ppl.trace(model)
        self.assertEqual(program.site("d").size, 2)
        self.assertEqual(program.constrain((0.5,)), {"mu": 0.5, "d": (0.5, 2.0)})

    def test_joint_observation_is_simulated_as_a_vector(self) -> None:
        """Simulating a joint observed law gives a pair per draw."""
        law = MultivariateNormal([0.0, 0.0], [[1.0, 0.0], [0.0, 1.0]])

        def model(m) -> None:
            """Observe a pair under a joint law."""
            m.observe("y", law, [1.0, 2.0])

        simulated = ppl.prior_predictive(model, draws=3, seed=1)
        self.assertEqual(len(simulated.sites["y"]), 3)
        self.assertTrue(all(len(draw) == 2 for draw in simulated.sites["y"]))

    def test_multinomial_label_is_simulated_with_the_right_total(self) -> None:
        """Every simulated count vector sums to the number of trials."""

        def model(m) -> None:
            """Declare a multinomial label and one continuous mean."""
            m.sample("z", Multinomial(3, [0.5, 0.5]), marginalize=True)
            mu = m.sample("mu", Normal(0.0, 1.0))
            m.observe("y", Normal(mu, 1.0), 1.0)

        drawn = ppl.prior_predictive(model, draws=4, seed=1)
        for counts in drawn.sites["z"]:
            self.assertEqual(sum(counts), 3)
        fixed = ppl.posterior_predictive(model, [{"mu": 0.0, "z": [1, 2]}])
        self.assertEqual(fixed.sites["z"], ((1, 2),))

    def test_support_that_changes_with_a_continuous_value_is_refused(self) -> None:
        """A label whose support depends on ``mu`` breaks the traced layout."""

        def model(m) -> None:
            """Give ``z`` two values for ``mu <= 0`` and three otherwise."""
            mu = m.sample("mu", Normal(0.0, 1.0))
            law = (
                Categorical({0: 0.5, 1: 0.5})
                if mu <= 0
                else Categorical({0: 0.4, 1: 0.3, 2: 0.3})
            )
            m.sample("z", law, marginalize=True)

        with self.assertRaisesRegex(ModelSpecificationError, "differs from the traced"):
            ppl.trace(model).log_density((1.0,))

    def test_noncentered_site_in_a_dynamic_model(self) -> None:
        """The padded density is the sum of the two configuration totals.

        With ``u`` the noncentered coordinate of ``s``, configuration 1 pads it
        with a standard normal density and configuration 2 uses it as the
        offset: ``log(1/2) + log N(mu0) + log N(u)`` plus the likelihood of
        ``y = 1`` at ``mu0`` or at ``mu0 + u``.
        """
        program = ppl.trace(_dynamic_noncentered)
        mu0, u = 0.3, 0.4
        first = math.log(0.5) + _log_phi(mu0) + _log_phi(1.0, mu0) + _log_phi(u)
        second = math.log(0.5) + _log_phi(mu0) + _log_phi(u) + _log_phi(1.0, mu0 + u)
        expected = math.log(math.exp(first) + math.exp(second))
        self.assertAlmostEqual(program.log_density((mu0, u)), expected, delta=1e-12)

    def test_noncentered_site_in_a_plate_branch_matches_the_centered_one(self) -> None:
        """``N(0, 1)`` centered and noncentered share one density in ``u``."""
        centered = ppl.trace(_local_offsets)
        noncentered = ppl.trace(_local_noncentered)
        point = (0.1, 0.2, 0.3)
        self.assertAlmostEqual(
            noncentered.log_density(point), centered.log_density(point), delta=1e-12
        )

    def test_general_program_constrains_to_the_best_configuration(self) -> None:
        """At ``mu0 = -0.4`` only configuration 2 survives and declares ``s``."""
        program = ppl.trace(_dynamic_with_fragile_first_branch)
        self.assertEqual(program.constrain((-0.4, 0.7)), {"mu0": -0.4, "s": 0.7})

    def test_infinite_configuration_total_gives_minus_infinity(self) -> None:
        """A ``+inf`` configuration total is not a density; the result is ``-inf``."""
        program = ppl.trace(_dynamic_infinite_second_branch)
        self.assertEqual(program.log_density((0.3,)), -math.inf)

    def test_plate_labels_are_recovered_per_iteration(self) -> None:
        """Without structural branching the conditional is one group per plate.

        For iteration ``i`` the log-weights of ``z_i = 0, 1`` are
        ``log(1/2) + log N(y_i; mu + z_i, 1)``; the global log-weight is zero
        and the constrained values are those of the single structure.
        """
        program = ppl.trace(_plate_labels)
        conditional, values = program.recovery_record((0.3,))
        self.assertEqual(conditional.log_weights, (0.0,))
        for group, datum in zip(conditional.groups[0], (0.5, 1.5), strict=True):
            for z, weight in enumerate(group.log_weights):
                expected = math.log(0.5) + _log_phi(datum, 0.3 + z)
                self.assertAlmostEqual(weight, expected, delta=1e-12)
        self.assertEqual(values, [{"mu": 0.3}])


if __name__ == "__main__":
    unittest.main()
