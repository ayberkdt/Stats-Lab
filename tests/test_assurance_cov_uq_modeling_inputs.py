"""Guard branches of the random-input and joint-input model.

The cases cover the refusals of the input records, the integer-coded
categorical wrapper, the correlation checks of ``JointInput``, the support
checks of the latent maps and the length checks of the density functions.
Closed forms: the standard-normal log density ``-|u|^2 / 2 - d log sqrt(2 pi)``,
the quantile of a normal law ``mu + sigma z`` and the cumulative masses of a
categorical law with masses (0.2, 0.3, 0.5).

References:
    [REF-LIU-DERKIUREGHIAN-1986] for the Nataf map,
    [REF-NELSEN-2006, Chapter 2] for the copulas.

"""

from __future__ import annotations

import math
import unittest

from uncertis.stats.distributions import Categorical, Normal, Poisson, Uniform
from uncertis.uq.modeling.copulas import ClaytonCopula
from uncertis.uq.modeling.inputs import (
    IntegerCodedCategorical,
    IntervalInput,
    JointInput,
    RandomInput,
    _marginal_from_latent,
    nataf_correlation,
    standard_normal_quantile,
)
from uncertis.uq.sampling import monte_carlo_design


class Tent:
    """A triangular law on ``[-1, 1]`` without a ``log_pdf`` method."""

    mean = 0.0
    variance = 1.0 / 6.0

    def pdf(self, x: float) -> float:
        """Return ``1 - |x|`` on ``[-1, 1]`` and zero outside."""
        return max(0.0, 1.0 - abs(x))

    def cdf(self, x: float) -> float:
        """Return the distribution function of the triangular law."""
        if x <= -1.0:
            return 0.0
        if x >= 1.0:
            return 1.0
        return 0.5 * (1.0 + x) ** 2 if x < 0.0 else 1.0 - 0.5 * (1.0 - x) ** 2

    def quantile(self, probability: float) -> float:
        """Return the inverse distribution function."""
        if probability < 0.5:
            return math.sqrt(2.0 * probability) - 1.0
        return 1.0 - math.sqrt(2.0 * (1.0 - probability))


def unit_pair() -> tuple[RandomInput, RandomInput]:
    """Return two independent-looking uniform inputs ``a`` and ``b`` on (0, 1)."""
    return RandomInput("a", Uniform(0.0, 1.0)), RandomInput("b", Uniform(0.0, 1.0))


class CategoricalCodingTests(unittest.TestCase):
    """Integer coding of a categorical law with masses 0.2, 0.3, 0.5."""

    def setUp(self) -> None:
        """Build the coded law."""
        self.coded = IntegerCodedCategorical(
            Categorical({"a": 0.2, "b": 0.3, "c": 0.5})
        )

    def test_construction_refuses_other_laws(self) -> None:
        """Only a categorical law can be coded."""
        with self.assertRaisesRegex(TypeError, "Categorical"):
            IntegerCodedCategorical(Poisson(2.0))  # type: ignore[arg-type]

    def test_lookup_refuses_an_unknown_label(self) -> None:
        """A label outside the support has no code."""
        self.assertEqual(self.coded.code("c"), 2)
        with self.assertRaisesRegex(KeyError, "unsupported label"):
            self.coded.code("z")

    def test_mass_is_zero_off_the_codes(self) -> None:
        """Non-integers and out-of-range codes have mass zero and log-mass -inf."""
        self.assertEqual(self.coded.pmf(1), 0.3)
        for code in (0.5, -1, 3):
            with self.subTest(code=code):
                self.assertEqual(self.coded.pmf(code), 0.0)
                self.assertEqual(self.coded.log_pmf(code), -math.inf)
        self.assertAlmostEqual(self.coded.log_pmf(2), math.log(0.5), delta=1e-15)

    def test_distribution_function_and_quantile(self) -> None:
        """``F`` is 0 below zero, 0.5 on ``[1, 2)``; the 0.6 quantile is code 2."""
        self.assertEqual(self.coded.cdf(-0.5), 0.0)
        self.assertAlmostEqual(self.coded.cdf(1.5), 0.5, delta=1e-15)
        self.assertEqual(self.coded.quantile(0.6), 2.0)
        with self.assertRaisesRegex(ValueError, r"\[0, 1\]"):
            self.coded.quantile(1.5)


class LatentHelperTests(unittest.TestCase):
    """The normal-score helpers."""

    def test_standard_normal_quantile_is_open(self) -> None:
        """Probabilities 0 and 1 have no finite score."""
        for p in (0.0, 1.0):
            with self.subTest(p=p):
                with self.assertRaisesRegex(
                    ValueError, "strictly between zero and one"
                ):
                    standard_normal_quantile(p)

    def test_marginal_from_latent_inverts_the_normal_map(self) -> None:
        """For ``Normal(2, 3)`` the value at latent ``z`` is ``2 + 3 z``.

        The relative error of the round trip through ``erfc`` and the quantile
        is a few units of 1e-16 times the condition of the quantile; 1e-9 is
        far above it, also in the upper tail (``z = 5``) taken through the
        inverse survival function.

        """
        law = Normal(2.0, 3.0)
        for z in (-3.0, 0.0, 1.5, 5.0):
            with self.subTest(z=z):
                self.assertAlmostEqual(
                    _marginal_from_latent(law, z), 2.0 + 3.0 * z, delta=1e-9
                )

    def test_nataf_correlation_must_lie_inside_the_open_interval(self) -> None:
        """A target Pearson correlation of one cannot be matched."""
        with self.assertRaisesRegex(ValueError, r"strictly inside \(-1, 1\)"):
            nataf_correlation(Normal(0.0, 1.0), Normal(0.0, 1.0), 1.0)


class InputRecordGuardTests(unittest.TestCase):
    """Names and bounds of the input records."""

    def test_random_input_name(self) -> None:
        """The name must be non-empty text."""
        with self.assertRaisesRegex(TypeError, "name must be a string"):
            RandomInput(5, Uniform(0.0, 1.0))  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "name must not be empty"):
            RandomInput("  ", Uniform(0.0, 1.0))

    def test_interval_input_name(self) -> None:
        """The same rule holds for interval inputs."""
        with self.assertRaisesRegex(TypeError, "name must be a string"):
            IntervalInput(5, 0.0, 1.0)  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "name must not be empty"):
            IntervalInput("", 0.0, 1.0)

    def test_joint_input_name_checks(self) -> None:
        """No inputs, a foreign object and repeated names are refused."""
        a, _ = unit_pair()
        with self.assertRaisesRegex(ValueError, "at least one input"):
            JointInput(())
        with self.assertRaisesRegex(TypeError, r"inputs\[1\] must be a RandomInput"):
            JointInput((a, "b"))  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "names must be distinct"):
            JointInput((a, a))


class MarginalLogDensityTests(unittest.TestCase):
    """The marginal log density falls back to ``log pdf`` and to minus infinity."""

    def test_law_without_log_pdf_uses_the_density(self) -> None:
        """``f(0.5) = 0.5`` for the triangular law; zero density gives -inf."""
        item = RandomInput("t", Tent())
        self.assertAlmostEqual(item.log_pdf(0.5), math.log(0.5), delta=1e-15)
        self.assertEqual(item.log_pdf(2.0), -math.inf)

    def test_discrete_input_off_the_support(self) -> None:
        """A Poisson(2) count has mass ``2 exp(-2)`` at 1 and none at -1 or 1.5."""
        item = RandomInput("k", Poisson(2.0))
        self.assertAlmostEqual(item.log_pdf(1.0), math.log(2.0) - 2.0, delta=1e-14)
        self.assertEqual(item.log_pdf(-1.0), -math.inf)
        self.assertEqual(item.log_pdf(1.5), -math.inf)


class CorrelationGuardTests(unittest.TestCase):
    """The latent correlation of the Gaussian copula is checked entry by entry."""

    def test_matrix_shape_and_entries(self) -> None:
        """Size, unit diagonal, entry range and positive definiteness."""
        a, b = unit_pair()
        c = RandomInput("c", Uniform(0.0, 1.0))
        with self.assertRaisesRegex(ValueError, "correlation dimension"):
            JointInput((a, b), [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        with self.assertRaisesRegex(ValueError, "unit diagonal"):
            JointInput((a, b), [[1.0, 0.5], [0.5, 1.5]])
        with self.assertRaisesRegex(ValueError, r"entries must lie in \[-1, 1\]"):
            JointInput((a, b), [[1.0, 2.0], [2.0, 1.0]])
        with self.assertRaisesRegex(ValueError, "positive definite"):
            JointInput(
                (a, b, c),
                [[1.0, 0.9, 0.9], [0.9, 1.0, -0.9], [0.9, -0.9, 1.0]],
            )

    def test_target_matrices_must_match_the_inputs(self) -> None:
        """Pearson, Spearman and Kendall targets are checked for size and diagonal."""
        a, b = unit_pair()
        three = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        with self.assertRaisesRegex(ValueError, "pearson dimension"):
            JointInput.from_pearson((a, b), three)
        with self.assertRaisesRegex(ValueError, "Spearman matrix dimension"):
            JointInput.from_spearman((a, b), three)
        with self.assertRaisesRegex(ValueError, "Kendall matrix must have a unit"):
            JointInput.from_kendall((a, b), [[2.0, 0.5], [0.5, 1.0]])

    def test_subset_needs_names(self) -> None:
        """An empty or repeated selection is refused."""
        a, b = unit_pair()
        joint = JointInput((a, b), [[1.0, 0.5], [0.5, 1.0]])
        for names in ((), ("a", "a")):
            with self.subTest(names=names):
                with self.assertRaisesRegex(ValueError, "non-empty set of distinct"):
                    joint.subset(names)


class SupportAndLengthTests(unittest.TestCase):
    """Support and length checks of the maps and densities."""

    def setUp(self) -> None:
        """Build a Gaussian-copula and a Clayton-copula pair on the unit square."""
        a, b = unit_pair()
        self.gaussian = JointInput((a, b), [[1.0, 0.5], [0.5, 1.0]])
        self.clayton = JointInput((a, b), copula=ClaytonCopula(2.0, 2))

    def test_latent_map_refuses_points_outside_the_support(self) -> None:
        """Above the support the survival value is 0, below it the cdf is 0."""
        for value in (2.0, -1.0):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "outside the open support"):
                    self.gaussian.to_latent([value, 0.5])

    def test_rosenblatt_map_refuses_points_outside_the_support(self) -> None:
        """The copula-space map uses the same support rule."""
        with self.assertRaisesRegex(ValueError, "outside the open support"):
            self.clayton.to_standard_normal([2.0, 0.5])

    def test_vector_length_is_checked(self) -> None:
        """Every map and density wants one value per input."""
        with self.assertRaisesRegex(ValueError, "length must equal the dimension"):
            self.gaussian.to_latent([0.5])
        with self.assertRaisesRegex(ValueError, "length must equal the dimension"):
            self.clayton.to_standard_normal([0.5])
        with self.assertRaisesRegex(ValueError, "length must equal the dimension"):
            self.gaussian.log_pdf([0.5])

    def test_design_dimension_is_checked(self) -> None:
        """A three-dimensional design does not fit two inputs."""
        design = monte_carlo_design(4, 3, seed=1)
        with self.assertRaisesRegex(ValueError, "design dimension"):
            self.gaussian.sample_design(design)

    def test_density_on_the_boundary_vanishes_under_dependence(self) -> None:
        """At ``a = 0`` the copula density is zero, so the log density is -inf.

        For the Clayton copula with parameter 2, ``c(u, v) ~ u^2`` as
        ``u -> 0``; for a Gaussian copula with correlation 1/2 the density
        also tends to zero at the edge of the square.

        """
        self.assertEqual(self.clayton.log_pdf([0.0, 0.5]), -math.inf)
        self.assertEqual(self.gaussian.log_pdf([0.0, 0.5]), -math.inf)

    def test_standard_normal_log_density(self) -> None:
        """``log phi_2(1, 2) = -(1 + 4) / 2 - 2 log sqrt(2 pi)``."""
        expected = -2.5 - 2.0 * 0.5 * math.log(2.0 * math.pi)
        self.assertAlmostEqual(
            self.gaussian.standard_normal_log_pdf([1.0, 2.0]), expected, delta=1e-14
        )

    def test_many_discrete_inputs_under_a_dependent_copula_are_refused(self) -> None:
        """Inclusion-exclusion over 17 discrete inputs is not implemented."""
        count = 17
        inputs = tuple(RandomInput(f"p{i}", Poisson(2.0)) for i in range(count))
        identity = [
            [1.0 if i == j else 0.0 for j in range(count)] for i in range(count)
        ]
        joint = JointInput(inputs, identity)
        with self.assertRaisesRegex(NotImplementedError, "limited to 16"):
            joint.log_pdf([1.0] * count)


if __name__ == "__main__":
    unittest.main()
