"""Guard branches of the modal-updating routines.

Expected values are closed forms. A chain of two unit masses on springs
``k_0, k_1`` has the stiffness matrix ``[[k_0 + k_1, -k_1], [-k_1, k_1]]`` and,
for ``k_0 = k_1 = k``, the eigenvalues ``k (3 -+ sqrt 5) / 2``. A diagonal
stiffness has the unit vectors as modes, which makes a shape vanish at chosen
degrees of freedom exactly. Refusals are asserted by exception type and a
fragment of the message that names the reason.
"""

from __future__ import annotations

import math
import unittest

from uncertis.inverse.identification.modal import (
    ModalData,
    ModalSolution,
    ModalStructure,
    ModalTMCMC,
    ModalUpdatingProblem,
    damage_class_selection,
    match_modes,
    modal_laplace,
    modal_tmcmc,
    simulate_modal_data,
)

_K = 1000.0
_TWO_DOF = ((2.0 * _K, -_K), (-_K, _K))


def _chain() -> ModalStructure:
    """Return two unit masses on two springs of stiffness 1000."""
    return ModalStructure.spring_mass_chain([1.0, 1.0], [_K, _K])


def _diagonal_structure() -> ModalStructure:
    """Return three uncoupled unit masses with stiffnesses 1, 4, 9."""
    unit = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    parts = [
        ((1.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
        ((0.0, 0.0, 0.0), (0.0, 4.0, 0.0), (0.0, 0.0, 0.0)),
        ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 9.0)),
    ]
    return ModalStructure(unit, parts)


class MatchAndSolutionGuardTests(unittest.TestCase):
    """Argument guards of match_modes and ModalSolution."""

    def test_match_modes_dofs_must_be_valid_indices(self) -> None:
        """A dof beyond the number of model degrees of freedom is refused."""
        shapes = ((1.0, 0.0), (0.0, 1.0))
        with self.assertRaisesRegex(ValueError, "valid degree-of-freedom"):
            match_modes(shapes, [(1.0, 0.0)], [0, 2])

    def test_match_modes_shape_length(self) -> None:
        """Each data shape needs one entry per measured dof."""
        shapes = ((1.0, 0.0), (0.0, 1.0))
        with self.assertRaisesRegex(ValueError, "one entry per measured dof"):
            match_modes(shapes, [(1.0, 0.0, 0.0)], [0, 1])

    def test_frequencies_need_positive_eigenvalues(self) -> None:
        """A non-positive eigenvalue has no frequency."""
        solution = ModalSolution((-1.0, 4.0), ((1.0, 0.0), (0.0, 1.0)))
        with self.assertRaisesRegex(ValueError, "non-positive eigenvalue"):
            solution.frequencies_hz  # noqa: B018

    def test_shape_index_out_of_range(self) -> None:
        """Mode indices outside ``0 .. n-1`` and non-integers are refused."""
        solution = ModalSolution((1.0, 4.0), ((1.0, 0.0), (0.0, 1.0)))
        for bad in (2, -1, 0.5):
            with self.subTest(index=bad):
                with self.assertRaisesRegex(ValueError, "mode index out of range"):
                    solution.shape(bad)


class StructureConstructionTests(unittest.TestCase):
    """ModalStructure and spring_mass_chain construction."""

    def test_at_least_one_parameter_matrix(self) -> None:
        """An empty list of parameter matrices is refused."""
        with self.assertRaisesRegex(ValueError, "at least one parameter matrix"):
            ModalStructure(((1.0,),), [])

    def test_matrix_sizes_must_match_the_mass(self) -> None:
        """A parameter or fixed matrix of the wrong size is refused."""
        mass = ((1.0, 0.0), (0.0, 1.0))
        with self.assertRaisesRegex(
            ValueError, "stiffness_matrices.0. must have the size"
        ):
            ModalStructure(mass, [((1.0,),)])
        with self.assertRaisesRegex(ValueError, "fixed_stiffness must have the size"):
            ModalStructure(mass, [mass], fixed_stiffness=((1.0,),))

    def test_chain_stiffness_matches_hand_assembly(self) -> None:
        """Springs ``k_0, k_1`` on unit masses give ``[[k0+k1, -k1], [-k1, k1]]``.

        With ``theta = (2, 3)`` the scaled springs are ``2 k_0`` and ``3 k_1``;
        integer arithmetic, so the match is exact.
        """
        chain = ModalStructure.spring_mass_chain([1.0, 1.0], [10.0, 20.0])
        self.assertEqual(chain.size, 2)
        self.assertEqual(chain.parameter_count, 2)
        self.assertEqual(chain.stiffness([2.0, 3.0]), ((80.0, -60.0), (-60.0, 60.0)))

    def test_chain_with_both_ends_grounded(self) -> None:
        """A third spring joins the last mass to the ground.

        ``K = [[k0 + k1, -k1], [-k1, k1 + k2]]``.
        """
        chain = ModalStructure.spring_mass_chain(
            [1.0, 1.0], [10.0, 20.0, 30.0], grounded="both"
        )
        self.assertEqual(chain.parameter_count, 3)
        self.assertEqual(
            chain.stiffness([1.0, 1.0, 1.0]), ((30.0, -20.0), (-20.0, 50.0))
        )

    def test_chain_updated_subset_holds_the_rest_nominal(self) -> None:
        """Only the springs in ``updated`` scale; the others stay at nominal.

        Updating spring 1 alone with ``theta = 2`` gives
        ``diag(k0, 0) + 2 [[k1, -k1], [-k1, k1]]``.
        """
        chain = ModalStructure.spring_mass_chain([1.0, 1.0], [10.0, 20.0], updated=[1])
        self.assertEqual(chain.parameter_count, 1)
        self.assertEqual(chain.stiffness([2.0]), ((50.0, -40.0), (-40.0, 40.0)))

    def test_chain_eigenvalues_match_closed_form(self) -> None:
        """Equal springs ``k`` on unit masses: ``lambda = k (3 -+ sqrt 5) / 2``."""
        values = _chain().modes([1.0, 1.0]).eigenvalues
        expected = (
            _K * (3.0 - math.sqrt(5.0)) / 2.0,
            _K * (3.0 + math.sqrt(5.0)) / 2.0,
        )
        for got, want in zip(values, expected, strict=True):
            self.assertAlmostEqual(got / want, 1.0, delta=1e-12)

    def test_chain_argument_guards(self) -> None:
        """Counts, ``grounded`` and ``updated`` are validated."""
        with self.assertRaisesRegex(ValueError, "at least one mass"):
            ModalStructure.spring_mass_chain([], [])
        with self.assertRaisesRegex(ValueError, "grounded must be"):
            ModalStructure.spring_mass_chain([1.0], [1.0], grounded="top")  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "expected 2 stiffnesses"):
            ModalStructure.spring_mass_chain([1.0], [1.0], grounded="both")
        for bad in ([0, 0], [2], [-1], [0.5]):
            with self.subTest(updated=bad):
                with self.assertRaisesRegex(
                    ValueError, "distinct valid spring indices"
                ):
                    ModalStructure.spring_mass_chain(
                        [1.0, 1.0], [1.0, 1.0], updated=bad
                    )


class StructureEvaluationGuardTests(unittest.TestCase):
    """theta and mode-index validation of ModalStructure."""

    def test_theta_length_and_sign(self) -> None:
        """``theta`` needs one positive entry per parameter."""
        chain = _chain()
        with self.assertRaisesRegex(ValueError, "theta needs 2 entries"):
            chain.stiffness([1.0])
        with self.assertRaisesRegex(ValueError, "theta must be positive"):
            chain.stiffness([1.0, 0.0])

    def test_eigenvalue_sensitivity_mode_indices(self) -> None:
        """Mode indices beyond the structure are refused."""
        with self.assertRaisesRegex(ValueError, "valid mode indices"):
            _chain().eigenvalue_sensitivities([1.0, 1.0], mode_indices=[2])
        with self.assertRaisesRegex(ValueError, "valid mode indices"):
            _chain().eigenvalue_sensitivities([1.0, 1.0], mode_indices=[0.5])


class ModalDataGuardTests(unittest.TestCase):
    """Shape consistency of ModalData and simulate_modal_data."""

    def test_one_shape_per_frequency(self) -> None:
        """The number of shapes must equal the number of frequencies."""
        with self.assertRaisesRegex(ValueError, "one shape per data mode"):
            ModalData(
                [5.0, 13.0],
                (0, 1),
                0.01,
                dofs=(0, 1),
                shapes=((1.0, 0.0),),
                shape_std=0.1,
            )

    def test_shape_length_matches_dofs(self) -> None:
        """Each shape needs one entry per measured dof."""
        with self.assertRaisesRegex(ValueError, "one entry per measured dof"):
            ModalData(
                [5.0],
                (0,),
                0.01,
                dofs=(0, 1),
                shapes=((1.0, 0.0, 0.0),),
                shape_std=0.1,
            )

    def test_simulate_mode_indices(self) -> None:
        """Mode indices beyond the structure are refused."""
        with self.assertRaisesRegex(ValueError, "valid mode indices"):
            simulate_modal_data(
                _chain(), [1.0, 1.0], mode_indices=[2], frequency_std=0.01
            )


class UpdatingProblemTests(unittest.TestCase):
    """Constructor and evaluation guards of ModalUpdatingProblem."""

    def setUp(self) -> None:
        """Build a two-parameter problem with two identified frequencies."""
        self.structure = _chain()
        self.data = ModalData([5.0, 13.0], (0, 1), 0.01)
        self.problem = ModalUpdatingProblem(self.structure, self.data)

    def test_data_must_be_modal_data(self) -> None:
        """Anything but ModalData is a TypeError."""
        with self.assertRaisesRegex(TypeError, "ModalData"):
            ModalUpdatingProblem(self.structure, "data")  # type: ignore[arg-type]

    def test_measured_dof_beyond_the_structure(self) -> None:
        """A measured dof index at or beyond the structure size is refused."""
        data = ModalData(
            [5.0], (0,), 0.01, dofs=(0, 2), shapes=((1.0, 0.0),), shape_std=0.1
        )
        with self.assertRaisesRegex(ValueError, "measured dof exceeds"):
            ModalUpdatingProblem(self.structure, data)

    def test_per_parameter_sequence_length(self) -> None:
        """A per-parameter prior sequence of the wrong length is refused."""
        with self.assertRaisesRegex(ValueError, "prior_median needs 2 entries"):
            ModalUpdatingProblem(self.structure, self.data, prior_median=[1.0])

    def test_per_parameter_prior_median(self) -> None:
        """A per-parameter median ``(1, 2)`` gives log medians ``(0, log 2)``."""
        problem = ModalUpdatingProblem(
            self.structure, self.data, prior_median=[1.0, 2.0]
        )
        self.assertEqual(problem.prior_log_median, (0.0, math.log(2.0)))

    def test_data_property_returns_the_data(self) -> None:
        """The ``data`` property returns the object passed in."""
        self.assertIs(self.problem.data, self.data)

    def test_theta_guards(self) -> None:
        """``u`` needs one entry per active parameter and ``exp`` must not overflow."""
        with self.assertRaisesRegex(ValueError, "u needs 2 entries"):
            self.problem.theta([0.0])
        with self.assertRaisesRegex(ValueError, "u is too large"):
            self.problem.theta([0.0, 701.0])

    def test_log_likelihood_is_minus_infinity_when_theta_overflows(self) -> None:
        """A ``u`` for which ``theta`` cannot be formed has likelihood zero."""
        self.assertEqual(self.problem.log_likelihood([800.0, 0.0]), -math.inf)

    def test_vanishing_shape_at_the_measured_dofs(self) -> None:
        """With uncoupled masses mode 0 is ``e_0``, zero at dofs 1 and 2.

        The shape comparison cannot be formed (division by a zero norm) and
        the documented refusal is a ValueError.
        """
        data = ModalData(
            [0.1], (0,), 0.01, dofs=(1, 2), shapes=((1.0, 0.0),), shape_std=0.1
        )
        problem = ModalUpdatingProblem(_diagonal_structure(), data)
        with self.assertRaisesRegex(ValueError, "shape vanishes"):
            problem.log_likelihood([0.0, 0.0, 0.0])

    def test_log_prior_length(self) -> None:
        """``u`` needs one entry per active parameter."""
        with self.assertRaisesRegex(ValueError, "u needs 2 entries"):
            self.problem.log_prior([0.0])

    def test_posterior_is_zero_outside_the_prior_support(self) -> None:
        """With ``theta <= 1`` the prior vanishes above 1, and so does the posterior."""
        bounded = ModalUpdatingProblem(self.structure, self.data, upper=1.0)
        self.assertEqual(bounded.log_posterior([0.5, 0.0]), -math.inf)


class LaplaceAndTmcmcGuardTests(unittest.TestCase):
    """Laplace and TMCMC wrappers: indices, fractions, degenerate problems."""

    def setUp(self) -> None:
        """Build the chain problem and the data of two frequencies."""
        self.structure = _chain()
        self.data = ModalData([5.0, 13.0], (0, 1), 0.01)

    def test_laplace_of_a_fixed_parameter_is_an_indicator(self) -> None:
        """A parameter that is not active has probability 0 or 1 below a level.

        Parameter 1 is held at its nominal value ``theta = 1``, so
        ``P(theta_1 < 1.5) = 1`` and ``P(theta_1 < 0.5) = 0``.
        """
        problem = ModalUpdatingProblem(self.structure, self.data, active=(0,))
        result = modal_laplace(problem)
        self.assertEqual(result.probability_below(1, 1.5), 1.0)
        self.assertEqual(result.probability_below(1, 0.5), 0.0)

    def test_laplace_without_covariance_refuses_probabilities(self) -> None:
        """A singular Gauss-Newton Hessian leaves no covariance.

        One frequency cannot determine two parameters; with a prior of
        ``1e9`` in ``log theta`` the prior rows add only ``1e-18`` to the
        diagonal and ``J'J`` is numerically singular. The result must say so:
        no covariance, a nan evidence, ``converged`` False, and a
        probability query is refused.
        """
        problem = ModalUpdatingProblem(
            self.structure, ModalData([5.0], (0,), 0.01), prior_log_std=1e9
        )
        result = modal_laplace(problem)
        self.assertIsNone(result.covariance_u)
        self.assertTrue(math.isnan(result.log_evidence))
        self.assertFalse(result.converged)
        with self.assertRaisesRegex(ValueError, "covariance is unavailable"):
            result.probability_below(0, 1.0)

    def test_laplace_iteration_count_must_be_positive(self) -> None:
        """Zero iterations are refused."""
        problem = ModalUpdatingProblem(self.structure, self.data)
        with self.assertRaisesRegex(ValueError, "max_iterations must be positive"):
            modal_laplace(problem, max_iterations=0)

    def test_tmcmc_needs_an_active_parameter(self) -> None:
        """A problem without active parameters has nothing to sample."""
        problem = ModalUpdatingProblem(self.structure, self.data, active=())
        with self.assertRaisesRegex(ValueError, "at least one active parameter"):
            modal_tmcmc(problem)

    def test_tmcmc_probability_arguments(self) -> None:
        """Parameter index and damage fraction are validated.

        The damage probability of fraction ``x`` is ``P(theta < 1 - x)``.
        """
        problem = ModalUpdatingProblem(self.structure, self.data, active=(0,))
        run = modal_tmcmc(problem, particles=30, seed=1)
        self.assertIsInstance(run, ModalTMCMC)
        with self.assertRaisesRegex(ValueError, "parameter index out of range"):
            run.probability_below(2, 1.0)
        with self.assertRaisesRegex(ValueError, "parameter index out of range"):
            run.probability_below(0.5, 1.0)  # type: ignore[arg-type]
        for bad in (0.0, 1.0, -0.1):
            with self.subTest(fraction=bad):
                with self.assertRaisesRegex(ValueError, "fraction must lie in"):
                    run.damage_probability(0, bad)
        self.assertEqual(
            run.damage_probability(0, 0.25), run.probability_below(0, 0.75)
        )

    def test_damage_class_selection_guards(self) -> None:
        """No segments is refused and an unknown class name has no probability."""
        with self.assertRaisesRegex(ValueError, "at least one segment"):
            damage_class_selection(self.structure, self.data, segments=[])
        result = damage_class_selection(self.structure, self.data, particles=40)
        with self.assertRaisesRegex(ValueError, "unknown class"):
            result.probability("damage_9")
        total = math.fsum(result.probability(name) for name in result.names)
        self.assertAlmostEqual(total, 1.0, delta=1e-12)


if __name__ == "__main__":
    unittest.main()
