"""Hand-written metadata of the oracle registry.

``tools/generate_oracle_registry.py`` joins this table with facts it reads from
the repository (file digests, record counts, import scans, discovered
consumer tests) and writes ``docs/oracle-registry.json``. Only statements that
the code or the stored files show are made here; where a field cannot be
read, the value is the text ``"not recorded"``.

An oracle type tag has the form ``{"type": ..., "optional": ..., "evidence":
...}``:

* ``type`` is one of the six types of the oracle taxonomy (``OracleType``);
* ``optional`` is true when the check is skipped if a third-party library is
  absent;
* ``replicated`` (statistical tags only) is true when the check uses
  independent seed replicates with a stated interval, false for a window
  around one fixed seed;
* ``evidence`` is checked by the registry test for every tag after the first:
  ``{"kind": "producer_uses_decimal"}`` (the producer function reaches the
  ``decimal`` module) or ``{"kind": "token", "file": ..., "token": ...}``
  (the text occurs in that file).

Tolerance records are ``{"kind", "value", "file", "token"}`` with an optional
``class``; the test checks that ``token`` occurs in the named file or class,
so a tolerance that is changed in the consumer without the registry is seen.

References:
    No mathematical equation is evaluated.

"""

from __future__ import annotations

from typing import Any

NOT_RECORDED = "not recorded"
RESULTS = "benchmarks/results/"

ACCEPTANCE_CONSUMER = "tests/test_engineering_acceptance_fixtures.py"
ACCEPTANCE_PRODUCER = "tests/engineering_oracles.py"
RARE_CONSUMER = "tests/test_rare_event_bounds_two_phase.py"

#: Stored JSON files that are intentionally not oracles, with the reason.
UNREGISTERED_DATA_FILES: dict[str, str] = {
    "benchmarks/results/case_b2_elastic_bar.json": (
        "study record; the test recomputes it from its own rows and uses exact "
        "rational oracles, not this file, as expected values"
    ),
    "benchmarks/results/batch_gaussian.json": (
        "performance record; no test uses it as an expected value"
    ),
    "benchmarks/results/case_b1_inverse_diffusion.json": (
        "benchmark record (ADR-0433); the test checks its structure and internal "
        "consistency, not values as expected results"
    ),
    "benchmarks/results/dense_perf.json": (
        "performance record; no test uses it as an expected value"
    ),
    "benchmarks/results/fourier_structured.json": (
        "performance record (ADR-0511 to ADR-0513); no test uses it as an "
        "expected value"
    ),
    "benchmarks/results/fourier_structured_crossovers.json": (
        "performance record (ADR-0511 to ADR-0513); no test uses it as an "
        "expected value"
    ),
    "benchmarks/results/groups_and_operators.json": (
        "benchmark record (ADR-0637 to ADR-0669); a test compares the report with it"
    ),
    "benchmarks/results/measurement-full-newer.json": (
        "benchmark record; no test uses it as an expected value"
    ),
    "benchmarks/results/measurement-full.json": (
        "benchmark record; no test uses it as an expected value"
    ),
    "benchmarks/results/tensor_control.json": (
        "benchmark record (ADR-0633); a test compares the report with it"
    ),
    "benchmarks/results/tensor_evidence.json": (
        "record of an experiment (ADR-0634); no test uses it as an expected value"
    ),
    "benchmarks/results/tensor_inverse.json": (
        "benchmark record (ADR-0632); a test compares the report with it"
    ),
    "benchmarks/results/tensor_orbit.json": (
        "benchmark record (ADR-0624); a test compares the report with it"
    ),
    "benchmarks/results/tensor_targets.json": (
        "acceptance record (ADR-0629); a test compares the report with it"
    ),
    "benchmarks/results/tensor_uncertainty.json": (
        "benchmark record (ADR-0634); a test compares the report with it"
    ),
    "benchmarks/results/positive_cubature.json": (
        "benchmark record (ADR-0394); no test uses it as an expected value"
    ),
    "benchmarks/results/real_conjunction_timing.json": (
        "study record; no test uses it as an expected value"
    ),
    "benchmarks/results/station_keeping_adaptive_tracking.json": (
        "study record; no test uses it as an expected value"
    ),
    "benchmarks/results/station_keeping_verified_orbit.json": (
        "study record; no test uses it as an expected value"
    ),
    "benchmarks/results/station_keeping_verified_family.json": (
        "study record; no test uses it as an expected value"
    ),
    "benchmarks/results/station_keeping_family_existence.json": (
        "study record; no test uses it as an expected value"
    ),
    "benchmarks/results/station_keeping_periodic_impulses.json": (
        "study record; no test uses it as an expected value"
    ),
    "benchmarks/results/station_keeping_accuracy_L1.json": (
        "study record; no test uses it as an expected value"
    ),
    "benchmarks/results/station_keeping_accuracy_L2.json": (
        "study record; no test uses it as an expected value"
    ),
    "benchmarks/results/station_keeping_accuracy_near.json": (
        "study record; no test uses it as an expected value"
    ),
    "benchmarks/results/station_keeping_fair.json": (
        "study record; no test uses it as an expected value"
    ),
    "benchmarks/results/station_keeping_family.json": (
        "study record; no test uses it as an expected value"
    ),
    "benchmarks/results/station_keeping_family_line.json": (
        "study record; no test uses it as an expected value"
    ),
    "benchmarks/results/station_keeping_ephemeris.json": (
        "study record; no test uses it as an expected value"
    ),
    "benchmarks/results/station_keeping_ephemeris_epochs.json": (
        "study record; no test uses it as an expected value"
    ),
    "benchmarks/results/station_keeping_convergence.json": (
        "study record; no test uses it as an expected value"
    ),
    "benchmarks/results/station_keeping_baselines.json": (
        "study record; no test uses it as an expected value"
    ),
    "benchmarks/results/station_keeping_certificates.json": (
        "study record; no test uses it as an expected value"
    ),
    "benchmarks/results/station_keeping_impulses.json": (
        "study record; no test uses it as an expected value"
    ),
    "benchmarks/results/station_keeping_bounds.json": (
        "study record; no test uses it as an expected value"
    ),
    "benchmarks/results/station_keeping_floor.json": (
        "study record; no test uses it as an expected value"
    ),
    "benchmarks/results/station_keeping_error_budget.json": (
        "study record; no test uses it as an expected value"
    ),
    "benchmarks/results/station_keeping_joint_floor.json": (
        "study record; no test uses it as an expected value"
    ),
    "benchmarks/results/station_keeping_near_moon_ephemeris.json": (
        "study record; no test uses it as an expected value"
    ),
    "benchmarks/results/station_keeping_one_line.json": (
        "study record; no test uses it as an expected value"
    ),
    "benchmarks/results/station_keeping_one_line_ephemeris.json": (
        "study record; no test uses it as an expected value"
    ),
    "benchmarks/results/station_keeping_orbit_table.json": (
        "study record; no test uses it as an expected value"
    ),
    "benchmarks/results/station_keeping_changing_growth.json": (
        "study record; no test uses it as an expected value"
    ),
    "benchmarks/results/station_keeping_coloured_noise.json": (
        "study record; no test uses it as an expected value"
    ),
    "benchmarks/results/station_keeping_missed_burn.json": (
        "study record; no test uses it as an expected value"
    ),
    "benchmarks/results/station_keeping_phase.json": (
        "study record; no test uses it as an expected value"
    ),
    "benchmarks/results/station_keeping_phase_setting.json": (
        "study record; no test uses it as an expected value"
    ),
    "benchmarks/results/station_keeping_rule_checks.json": (
        "study record; no test uses it as an expected value"
    ),
    "benchmarks/results/station_keeping_literature_checks.json": (
        "study record; no test uses it as an expected value"
    ),
    "benchmarks/results/station_keeping_published_checks.json": (
        "study record; no test uses it as an expected value"
    ),
    "benchmarks/results/station_keeping_published_replay.json": (
        "study record; no test uses it as an expected value"
    ),
    "benchmarks/results/station_keeping_radio_year.json": (
        "study record; no test uses it as an expected value"
    ),
    "benchmarks/results/station_keeping_shortened_flight.json": (
        "study record; no test uses it as an expected value"
    ),
    "benchmarks/results/station_keeping_true_filter.json": (
        "study record; no test uses it as an expected value"
    ),
    "benchmarks/results/station_keeping_dear_side.json": (
        "study record; no test uses it as an expected value"
    ),
    "benchmarks/results/station_keeping_dear_side_flight.json": (
        "study record; no test uses it as an expected value"
    ),
    "benchmarks/results/station_keeping_smallest_burn.json": (
        "study record; no test uses it as an expected value"
    ),
    "benchmarks/results/station_keeping_smallest_burn_flight.json": (
        "study record; no test uses it as an expected value"
    ),
    "benchmarks/results/station_keeping_trigger.json": (
        "study record; no test uses it as an expected value"
    ),
    "benchmarks/results/station_keeping_two_burn_flight.json": (
        "study record; no test uses it as an expected value"
    ),
    "benchmarks/results/station_keeping_vertical.json": (
        "study record; no test uses it as an expected value"
    ),
    "benchmarks/results/station_keeping_vertical_ephemeris.json": (
        "study record; no test uses it as an expected value"
    ),
    "benchmarks/results/station_keeping_vertical_reason.json": (
        "study record; no test uses it as an expected value"
    ),
    "benchmarks/results/station_keeping_wait_a_turn.json": (
        "study record; no test uses it as an expected value"
    ),
    "benchmarks/results/station_keeping_without_covariance.json": (
        "study record; no test uses it as an expected value"
    ),
    "benchmarks/results/velocity_targeting.json": (
        "study record; no test uses it as an expected value"
    ),
    "benchmarks/results/velocity_hold.json": (
        "study record; no test uses it as an expected value"
    ),
    "benchmarks/results/avoidance_policies.json": (
        "study record; no test uses it as an expected value"
    ),
    "benchmarks/results/halo_correction_interval.json": (
        "study record; no test uses it as an expected value"
    ),
    "benchmarks/results/orbital_directional_cubature.json": (
        "benchmark record (ADR-0395); no test uses it as an expected value"
    ),
    "benchmarks/results/case_b3_dynamic_calibration.json": (
        "integrated case record (ADR-0435); the test checks its format and gates, "
        "not its numbers as expected values"
    ),
    "benchmarks/results/case_b4_budgeted_design.json": (
        "study record (ADR-0436); its test recomputes the closed forms and the "
        "scenario digests and checks quoted findings against the file; only one "
        "stored decision is compared as an expected value (a rerun of one "
        "replicate), so the file is not an oracle"
    ),
    "benchmarks/results/measurement-quick.json": (
        "benchmark record; no test uses it as an expected value"
    ),
    "benchmarks/results/qoi_covariance.json": (
        "performance record (times, operator applications and traced memory); "
        "no test uses it as an expected value"
    ),
    "benchmarks/results/quick.json": (
        "benchmark record read by tools/build_presentation_data.py for the "
        "presentation, not as an expected value of a test"
    ),
    "benchmarks/results/streaming_memory.json": (
        "performance record; no test uses it as an expected value"
    ),
}


def _acceptance(class_name: str, kind: str, value: str, token: str) -> dict[str, Any]:
    """Return a tolerance record located in one class of the acceptance tests.

    Args:
        class_name: Consumer class that contains the token.
        kind: Tolerance kind.
        value: The value as written.
        token: Source text that must occur in the class.

    Returns:
        The record.

    References:
        No mathematical equation is evaluated.

    """
    return {
        "kind": kind,
        "value": value,
        "file": ACCEPTANCE_CONSUMER,
        "class": class_name,
        "token": token,
    }


DEFAULT_RELATIVE = {
    "kind": "relative",
    "value": "1e-12 of the target (a stated scale replaces |target| near zero)",
    "file": ACCEPTANCE_CONSUMER,
    "token": "RTOL = 1e-12",
}

_AF_INDEPENDENCE = (
    "Producer tests/engineering_oracles.py: standard library only (exact "
    "fractions, closed forms, enumeration, 60-digit decimal); imports no "
    "uncertis, numpy or scipy."
)
_IN_TEST_INDEPENDENCE = (
    "The expected values are written in the consumer test module itself "
    "(exact fractions or closed forms, see the module docstring). That module "
    "also imports uncertis, so independence rests on the route of the "
    "computation, not on a separate producer file."
)


def _af(
    identifier: str,
    estimand: str,
    types: list[dict[str, Any]],
    function: str | None,
    packages: list[str],
    adr: str,
    tolerances: list[dict[str, Any]],
) -> dict[str, Any]:
    """Return the entry of an acceptance fixture.

    Args:
        identifier: Fixture ID.
        estimand: What is estimated or checked.
        types: Oracle type tags.
        function: Producer function in ``tests/engineering_oracles.py``, or
            ``None`` when the producer is the consumer test module.
        packages: ``uncertis`` packages the fixture exercises.
        adr: ADR that introduced the fixture.
        tolerances: Tolerance records.

    Returns:
        The entry.

    References:
        No mathematical equation is evaluated.

    """
    in_file = function is not None
    return {
        "id": identifier,
        "kind": "acceptance-fixture",
        "estimand": estimand,
        "oracle_types": types,
        "producer": {
            "file": ACCEPTANCE_PRODUCER if in_file else None,
            "function": function,
            "language": "python",
            "imports_uncertis": False if in_file else True,
            "allowed_third_party": [] if in_file else None,
            "independence": _AF_INDEPENDENCE if in_file else _IN_TEST_INDEPENDENCE,
        },
        "consumers": "discovered",
        "data_files": [],
        "tolerances": tolerances,
        "packages": packages,
        "adr": adr,
        "regenerate": (
            "none: values are computed when the producer is imported"
            if in_file
            else "none: values are written in the consumer test module"
        ),
        "source_read_level": NOT_RECORDED,
    }


def _exact(**extra: Any) -> dict[str, Any]:
    """Return the tag of an exact rational or closed-form oracle.

    Args:
        **extra: Optional further fields.

    Returns:
        The tag.

    References:
        No mathematical equation is evaluated.

    """
    return {"type": "exact_rational", "optional": False, **extra}


def _decimal() -> dict[str, Any]:
    """Return the tag of a decimal arbitrary-precision oracle.

    Returns:
        The tag, with the evidence that the producer reaches ``decimal``.

    References:
        No mathematical equation is evaluated.

    """
    return {
        "type": "arbitrary_precision",
        "optional": False,
        "evidence": {"kind": "producer_uses_decimal"},
    }


def _token_tag(
    kind: str,
    file: str,
    function: str,
    token: str,
    *,
    optional: bool = False,
    **extra: Any,
) -> dict[str, Any]:
    """Return a tag whose evidence is a text token inside one test function.

    Args:
        kind: Oracle type.
        file: Repository path of the consumer.
        function: Name of the test function that must contain the token.
        token: Text that must occur inside that function.
        optional: Whether the check is skipped without a third-party library.
        **extra: Further fields such as ``replicated``.

    Returns:
        The tag.

    References:
        No mathematical equation is evaluated.

    """
    return {
        "type": kind,
        "optional": optional,
        "evidence": {
            "kind": "token",
            "file": file,
            "function": function,
            "token": token,
        },
        **extra,
    }


ACCEPTANCE_ENTRIES: list[dict[str, Any]] = [
    _af(
        "AF-01",
        "Cholesky factor, solve, log-determinant and inverse of the SPD matrix "
        "[[4,1],[1,3]], and refusal of asymmetric, indefinite and singular input",
        [
            _exact(),
            _decimal(),
            _token_tag(
                "external_library",
                ACCEPTANCE_CONSUMER,
                "test_af_01_scipy_comparator",
                "cho_factor",
                optional=True,
            ),
        ],
        "af_01",
        ["numerics.linalg", "stats.multivariate"],
        "ADR-0342",
        [
            DEFAULT_RELATIVE,
            _acceptance(
                "Af01SpdFactorisationTest",
                "absolute",
                "1e-15 on the exact residual",
                "assertLess(max(residual), 1e-15)",
            ),
        ],
    ),
    _af(
        "AF-02",
        "Covariance of four readings that share one campaign offset: "
        "determinant, solve, variance of the mean, subset order, sessions",
        [
            _exact(),
            _decimal(),
            _token_tag(
                "statistical",
                ACCEPTANCE_CONSUMER,
                "test_af_02_sampling_shares_the_latent_across_rows",
                "4.0 * mcse",
                replicated=False,
            ),
        ],
        "af_02",
        ["uq", "numerics.linalg"],
        "ADR-0342",
        [
            DEFAULT_RELATIVE,
            _acceptance(
                "Af02SharedCalibrationCovarianceTest",
                "statistical window",
                "4 Monte Carlo standard errors, one fixed seed",
                "4.0 * mcse",
            ),
        ],
    ),
    _af(
        "AF-03",
        "Information floor of repeated readings with a shared offset, with and "
        "without a calibration reading",
        [_exact(), _decimal()],
        "af_03",
        ["measurement.design", "uq"],
        "ADR-0342",
        [
            DEFAULT_RELATIVE,
            _acceptance(
                "Af03RepeatedMeasurementFloorTest", "relative", "1e-8", "rtol=1e-8"
            ),
            _acceptance(
                "Af03RepeatedMeasurementFloorTest", "absolute", "1e-14", "1e-14"
            ),
        ],
    ),
    _af(
        "AF-04",
        "Jacobian-vector, vector-Jacobian and Hessian-vector products of a "
        "two-output function",
        [
            _exact(),
            _token_tag(
                "metamorphic",
                "tests/test_derivative_products.py",
                "test_af_04_dot_identity_is_minus_28",
                "-28.0",
            ),
        ],
        None,
        ["numerics"],
        "ADR-0343",
        [
            {
                "kind": "absolute",
                "value": "assertAlmostEqual delta 1e-13 and 1e-12",
                "file": "tests/test_derivative_products.py",
                "token": "delta=1e-13",
            }
        ],
    ),
    _af(
        "AF-05",
        "Exact linear Gaussian posterior with a shared source: mean, "
        "covariance, evidence, goal variances, score",
        [
            _exact(),
            _decimal(),
            _token_tag(
                "external_library",
                "tests/test_linear_source_model.py",
                "test_af_05_against_scipy",
                "multivariate_normal",
                optional=True,
            ),
        ],
        "af_05",
        ["inverse", "stats.multivariate", "uq", "numerics.linalg"],
        "ADR-0342",
        [
            DEFAULT_RELATIVE,
            _acceptance(
                "Af05LinearGaussianPosteriorTest",
                "relative",
                "1e-8 (scale 1) for scores by differences",
                "rtol=1e-8",
            ),
        ],
    ),
    _af(
        "AF-06",
        "Streaming moments of data near 1e12: all partitions, merge orders, "
        "empty blocks and frequency weights",
        [
            _exact(),
            _token_tag(
                "metamorphic",
                ACCEPTANCE_CONSUMER,
                "test_af_06_integer_weights_equal_replication",
                "replicated_x",
            ),
        ],
        "af_06",
        ["stats.descriptive"],
        "ADR-0342",
        [
            {
                "kind": "absolute",
                "value": "one unit in the last place of the mean (mean)",
                "file": ACCEPTANCE_CONSUMER,
                "class": "Af06StreamingMomentsTest",
                "token": "math.ulp(1.0e12 + 2.5)",
            },
            DEFAULT_RELATIVE,
        ],
    ),
    _af(
        "AF-07",
        "Tangent and adjoint derivatives of an implicit solve, with a "
        "backward-error certificate",
        [
            _exact(),
        ],
        None,
        ["numerics"],
        "ADR-0344",
        [
            {
                "kind": "absolute",
                "value": "assertAlmostEqual places 14 and delta 1e-13",
                "file": "tests/test_implicit_derivatives.py",
                "token": "places=14",
            }
        ],
    ),
    _af(
        "AF-08",
        "State and event-time sensitivities of fixed-step RK4",
        [_exact()],
        None,
        ["numerics"],
        "ADR-0345",
        [
            {
                "kind": "absolute",
                "value": "assertAlmostEqual delta 1e-14 and 1e-13 for closed forms",
                "file": "tests/test_ode_event_sensitivity.py",
                "token": "delta=1e-14",
            }
        ],
    ),
    _af(
        "AF-09",
        "Exact moments of Gaussian quadratic quantities of interest and the "
        "first-order bias",
        [_exact()],
        "af_09",
        ["uq"],
        "ADR-0342",
        [DEFAULT_RELATIVE],
    ),
    _af(
        "AF-10",
        "Exhaustive allocation of a budget of 4 between readings and "
        "calibration, with an exact utility tie",
        [_exact(), _decimal()],
        "af_10",
        ["measurement.design"],
        "ADR-0342",
        [
            DEFAULT_RELATIVE,
            _acceptance(
                "Af10CostAwareAllocationTest",
                "exact equality",
                "counts, costs and chosen designs",
                "assertEqual(best.cost, 4.0)",
            ),
        ],
    ),
    _af(
        "AF-11",
        "Probability that a centred isotropic Gaussian lies in a disc, with "
        "rotation and joint-scaling invariance",
        [
            _decimal(),
            _token_tag(
                "metamorphic",
                ACCEPTANCE_CONSUMER,
                "test_af_11_rotation_leaves_the_probability_unchanged",
                "rotate_covariance",
            ),
        ],
        "af_11",
        ["engineering.aerospace"],
        "ADR-0342",
        [
            _acceptance(
                "Af11CentredIsotropicCollisionTest",
                "relative",
                "1e-15, 1e-12 and 1e-10 by case",
                "rtol=1e-15",
            ),
            _acceptance(
                "Af11CentredIsotropicCollisionTest",
                "relative",
                "1e-10 against a quadrature value",
                "rtol=1e-10",
            ),
        ],
    ),
    _af(
        "AF-12",
        "One-sided exact binomial bound after zero observed events",
        [_exact()],
        None,
        ["stats.inference"],
        "ADR-0346",
        [
            {
                "kind": "absolute",
                "value": "assertAlmostEqual delta 1e-12 and 1e-15",
                "file": RARE_CONSUMER,
                "token": "delta=1e-12",
            }
        ],
    ),
    _af(
        "AF-13",
        "Two-phase importance sampling correction: exact moments by enumeration",
        [
            _exact(),
            _token_tag(
                "statistical",
                RARE_CONSUMER,
                "test_af_13_reported_standard_error_is_calibrated",
                "4.0 * math.sqrt(2.0 / (self.REPLICATES - 1))",
                replicated=True,
            ),
        ],
        None,
        ["uq.monte_carlo"],
        "ADR-0346",
        [
            {
                "kind": "absolute",
                "value": "assertAlmostEqual delta 1e-12 and 1e-15",
                "file": RARE_CONSUMER,
                "token": "delta=1e-15",
            }
        ],
    ),
    _af(
        "AF-14",
        "Gaussian with parameter-dependent variance: Fisher information and score",
        [
            _exact(),
            _token_tag(
                "statistical",
                ACCEPTANCE_CONSUMER,
                "test_af_14_simulated_scores_have_mean_zero_and_second_moment_I",
                "4.0 * se_mean",
                replicated=False,
            ),
        ],
        "af_14",
        ["measurement.design"],
        "ADR-0342",
        [
            DEFAULT_RELATIVE,
            _acceptance(
                "Af14ParameterDependentGaussianTest",
                "relative",
                "1e-8 for scores against differences",
                "rtol=1e-8",
            ),
            _acceptance(
                "Af14ParameterDependentGaussianTest",
                "statistical window",
                "4 Monte Carlo standard errors, one fixed seed",
                "4.0 * se_mean",
            ),
        ],
    ),
    _af(
        "AF-15",
        "Covariance of the valid outputs of a two-tap FIR map, with and "
        "without a shared input offset",
        [_exact()],
        "af_15",
        ["numerics.linalg", "measurement"],
        "ADR-0342",
        [DEFAULT_RELATIVE],
    ),
]


def _data_entry(
    identifier: str,
    estimand: str,
    types: list[dict[str, Any]],
    producer: dict[str, Any],
    consumers: list[dict[str, str]],
    data_files: list[dict[str, Any]],
    tolerances: list[dict[str, Any]],
    packages: list[str],
    adr: str,
    regenerate: str,
    read_level: str,
) -> dict[str, Any]:
    """Return the entry of a fixture that has stored data files.

    Args:
        identifier: Fixture ID.
        estimand: What the data estimate.
        types: Oracle type tags.
        producer: Producer description.
        consumers: Consumer files with the text that shows each reads the data.
        data_files: Data file descriptions.
        tolerances: Tolerance records.
        packages: ``uncertis`` packages the consumer exercises.
        adr: Introducing ADR or ``"not recorded"``.
        regenerate: Command that regenerates the data.
        read_level: Statement about the source reading, from the producer.

    Returns:
        The entry.

    References:
        No mathematical equation is evaluated.

    """
    return {
        "id": identifier,
        "kind": "stored-data",
        "estimand": estimand,
        "oracle_types": types,
        "producer": producer,
        "consumers": consumers,
        "data_files": data_files,
        "tolerances": tolerances,
        "packages": packages,
        "adr": adr,
        "regenerate": regenerate,
        "source_read_level": read_level,
    }


DATA_ENTRIES: list[dict[str, Any]] = [
    _data_entry(
        "TAIL-DIST-01",
        "Density, distribution, survival, log forms and inverses of nineteen "
        "families, in the bulk and in both tails",
        [{"type": "arbitrary_precision", "optional": False}],
        {
            "file": "tools/oracles/generate_distribution_tail_oracles.py",
            "function": None,
            "language": "python",
            "imports_uncertis": False,
            "allowed_third_party": ["mpmath", "numpy", "scipy"],
            "independence": (
                "Imports mpmath, numpy and scipy and no uncertis. Primary values "
                "are mpmath at two precisions; SciPy values are stored beside "
                "them and the consumer only checks that the key is present, so "
                "no external-library comparison is claimed."
            ),
        },
        [
            {
                "file": "tests/test_distribution_tail_parity.py",
                "token": "distribution_tail_oracles.json",
            }
        ],
        [
            {
                "path": "tests/data/distribution_tail_oracles.json",
                "role": "records",
                "counts": {"records": ["records"]},
                "environment": {
                    "generator_version": ["meta", "generator_version"],
                    "mpmath": ["meta", "mpmath"],
                    "scipy": ["meta", "scipy"],
                    "numpy": ["meta", "numpy"],
                    "python": ["meta", "python"],
                },
            }
        ],
        [
            {
                "kind": "log relative error",
                "value": "minimum LRE per function and region (table "
                "MINIMUM_LRE), capped at 15.95; known shortfalls listed",
                "file": "tests/test_distribution_tail_parity.py",
                "token": "MINIMUM_LRE",
            }
        ],
        ["stats.distributions"],
        "ADR-0349",
        "python tools/oracles/generate_distribution_tail_oracles.py",
        "classical closed forms, not read from a source (producer docstring)",
    ),
    _data_entry(
        "TAIL-QUANT-01",
        "Log mass and derivatives with respect to mean and scale of Gaussian "
        "bin masses far in the tails",
        [{"type": "arbitrary_precision", "optional": False}],
        {
            "file": "tools/oracles/generate_quantized_tail_oracles.py",
            "function": None,
            "language": "python",
            "imports_uncertis": False,
            "allowed_third_party": ["mpmath"],
            "independence": (
                "Imports mpmath and no uncertis. Values at two precisions plus "
                "an independent numerical derivative check (producer docstring)."
            ),
        },
        [
            {
                "file": "tests/test_quantized_tails.py",
                "token": "quantized_tail_oracles.json",
            }
        ],
        [
            {
                "path": "tests/data/quantized_tail_oracles.json",
                "role": "records",
                "counts": {"records": ["records"]},
                "environment": {
                    "generator_version": ["version"],
                    "mpmath": ["mpmath"],
                    "digits": ["digits"],
                },
            }
        ],
        [
            {
                "kind": "relative",
                "value": "3e-14 (3e-13 for centre bins beyond 35 sigma)",
                "file": "tests/test_quantized_tails.py",
                "token": "3e-13 if a == -6.82e-149 else 3e-14",
            }
        ],
        ["measurement.design", "stats.distributions", "measurement"],
        "ADR-0357",
        "python tools/oracles/generate_quantized_tail_oracles.py",
        "classical closed forms, not read from a source (producer docstring)",
    ),
    _data_entry(
        "TAIL-DITHER-01",
        "Mass, log mass and derivatives of the log mass with respect to mean "
        "and scale of a Gaussian bin seen through a uniform dither, far in "
        "the tails, and the information sums of dithered quantizers",
        [{"type": "arbitrary_precision", "optional": False}],
        {
            "file": "tools/oracles/generate_dithered_tail_oracles.py",
            "function": None,
            "language": "python",
            "imports_uncertis": False,
            "allowed_third_party": ["mpmath"],
            "independence": (
                "Imports mpmath and no uncertis. Closed form of the "
                "box-smoothed normal law at two precisions, a quadrature of its "
                "density and an independent numerical derivative check "
                "(producer docstring)."
            ),
        },
        [
            {
                "file": "tests/test_dithered_tails.py",
                "token": "dithered_tail_oracles.json",
            }
        ],
        [
            {
                "path": "tests/data/dithered_tail_oracles.json",
                "role": "records",
                "counts": {
                    "records": ["records"],
                    "information": ["information"],
                },
                "environment": {
                    "generator_version": ["version"],
                    "mpmath": ["mpmath"],
                    "digits": ["digits"],
                },
            }
        ],
        [
            {
                "kind": "relative",
                "value": "1e-15 (log mass), 3e-15 (slopes), 1e-12 (near sigma slope)",
                "file": "tests/test_dithered_tails.py",
                "token": "self.assertLess(far[0], 1e-15)",
            }
        ],
        ["measurement.design", "stats.distributions"],
        "ADR-0375",
        "python tools/oracles/generate_dithered_tail_oracles.py",
        "classical closed forms, not read from a source (producer docstring)",
    ),
    _data_entry(
        "BATCH-GAUSS-01",
        "Log density of a trivariate Gaussian with covariance 1 1' + 2^-40 I "
        "(condition number about 3.3e12)",
        [{"type": "arbitrary_precision", "optional": False}],
        {
            "file": "tools/oracles/generate_batch_gaussian_oracles.py",
            "function": None,
            "language": "python",
            "imports_uncertis": False,
            "allowed_third_party": ["mpmath"],
            "independence": (
                "Imports mpmath and no uncertis. Exact binary inputs, explicit "
                "determinant and inverse at 60 and 90 digits (producer "
                "docstring)."
            ),
        },
        [
            {
                "file": "tests/test_batch_gaussian.py",
                "token": "batch_gaussian_oracles.json",
            }
        ],
        [
            {
                "path": "tests/data/batch_gaussian_oracles.json",
                "role": "records",
                "counts": {"records": ["records"]},
                "environment": {},
            }
        ],
        [
            {
                "kind": "conditioning bound",
                "value": "20 * d * u * kappa * max(1, |reference|)",
                "file": "tests/test_batch_gaussian.py",
                "token": "20.0 * 3 * UNIT_ROUNDOFF * condition",
            }
        ],
        ["stats.multivariate", "numerics.linalg"],
        "ADR-0358",
        "python tools/oracles/generate_batch_gaussian_oracles.py",
        "classical Gaussian log density, not read from a source (producer docstring)",
    ),
    _data_entry(
        "RPARITY-01",
        "Values of R functions on literal copies of classic R datasets, "
        "compared with the uncertis counterparts",
        [{"type": "external_library", "optional": False}],
        {
            "file": "tools/r_oracles/parity.R",
            "function": None,
            "language": "R",
            "imports_uncertis": "not applicable",
            "independence": (
                "R code evaluated by R and its packages (versions recorded in "
                "the data file). The script names uncertis targets as text "
                "labels and does not call uncertis. Shared dependencies "
                "between R and uncertis are not recorded."
            ),
        },
        [{"file": "tests/test_r_parity.py", "token": "r_parity.json"}],
        [
            {
                "path": "tests/data/r_parity.json",
                "role": "cases",
                "counts": {"cases": ["cases"], "case_count": ["case_count"]},
                "environment": {
                    "r_version": ["r_version"],
                    "packages": ["packages"],
                },
            }
        ],
        [
            {
                "kind": "absolute plus relative, per case",
                "value": "stored per case in the data file with a reason",
                "file": "tests/test_r_parity.py",
                "token": 'case["tolerance"]["relative"]',
            }
        ],
        ["stats.descriptive", "stats.inference", "stats.distributions"],
        NOT_RECORDED,
        "Rscript tools/r_oracles/parity.R",
        "not recorded (R documentation reading is not shown by the code)",
    ),
    _data_entry(
        "CALIB-SC-01",
        "Coverage and bias of interval estimators of the stochastic "
        "calibration suite against known truths",
        [
            {
                "type": "statistical",
                "optional": False,
                "replicated": True,
            }
        ],
        {
            "file": "benchmarks/stochastic_calibration.py",
            "function": None,
            "language": "python",
            "imports_uncertis": True,
            "independence": (
                "The benchmark runs uncertis estimators on simulated data from "
                "known generative models with preregistered seeds; it is not "
                "independent of uncertis code and does not claim to be. Truth "
                "comes from the generative model."
            ),
        },
        [
            {
                "file": "tests/test_stochastic_calibration.py",
                "token": "stochastic-calibration-",
            }
        ],
        [
            {
                "path": RESULTS + "stochastic-calibration-validation-summary.json",
                "role": "validation summary",
                "counts": {"cases": ["cases"], "replicates": ["replicates"]},
                "environment": {
                    "protocol_sha256": ["protocol_sha256"],
                    "python": ["environment", "python"],
                    "platform": ["environment", "platform"],
                },
            },
            {
                "path": RESULTS + "stochastic-calibration-validation-replicates.json",
                "role": "validation replicates",
                "counts": {},
                "environment": {"protocol_sha256": ["protocol_sha256"]},
            },
            {
                "path": RESULTS + "stochastic-calibration-development-summary.json",
                "role": "development summary",
                "counts": {"cases": ["cases"], "replicates": ["replicates"]},
                "environment": {"protocol_sha256": ["protocol_sha256"]},
            },
        ],
        [
            {
                "kind": "statistical verdict",
                "value": "Wilson 95% interval of the coverage against the "
                "nominal 0.95 (methodlab interval verdict)",
                "file": "benchmarks/stochastic_calibration.py",
                "token": "interval_verdict(",
            }
        ],
        ["methodlab", "stats.inference", "uq.monte_carlo"],
        "ADR-0351",
        "validation files: python benchmarks/stochastic_calibration.py "
        "--partition validation; development summary: python "
        "benchmarks/stochastic_calibration.py --partition development "
        "--replicates 200",
        NOT_RECORDED,
    ),
    _data_entry(
        "CALIB-SEQ-01",
        "Coverage of confidence-sequence and naive stopping rules under "
        "optional stopping",
        [
            {
                "type": "statistical",
                "optional": False,
                "replicated": True,
            }
        ],
        {
            "file": "benchmarks/sequential_stopping.py",
            "function": None,
            "language": "python",
            "imports_uncertis": True,
            "independence": (
                "The benchmark runs uncertis rules on simulated bounded data "
                "with known means and preregistered seeds; it is not "
                "independent of uncertis code. The consumer recomputes hits, "
                "means and verdicts from the stored columns."
            ),
        },
        [
            {
                "file": "tests/test_sequential_stopping.py",
                "token": "sequential-stopping-validation-summary.json",
            }
        ],
        [
            {
                "path": RESULTS + "sequential-stopping-validation-summary.json",
                "role": "validation summary",
                "counts": {"cases": ["cases"]},
                "environment": {
                    "protocol_sha256": ["protocol_sha256"],
                    "python": ["environment", "python"],
                    "platform": ["environment", "platform"],
                },
            },
            {
                "path": RESULTS + "sequential-stopping-validation-replicates.json",
                "role": "validation replicates",
                "counts": {},
                "environment": {"protocol_sha256": ["protocol_sha256"]},
            },
        ],
        [
            {
                "kind": "statistical verdict",
                "value": "upper Wilson 95% limit of the coverage below 0.95 "
                "refutes (recomputed from the stored columns)",
                "file": "tests/test_sequential_stopping.py",
                "token": "_wilson_upper(hits, m) < 0.95",
            }
        ],
        ["measurement.design", "stats.inference"],
        "ADR-0360",
        "python benchmarks/sequential_stopping.py --partition validation",
        NOT_RECORDED,
    ),
    _data_entry(
        "CALIB-TL-01",
        "Coverage of estimate +/- 2 SE and error against the number of probes "
        "of the Hutchinson trace and the stochastic Lanczos log-determinant",
        [
            {
                "type": "statistical",
                "optional": False,
                "replicated": True,
            }
        ],
        {
            "file": "benchmarks/trace_logdet.py",
            "function": None,
            "language": "python",
            "imports_uncertis": True,
            "independence": (
                "The benchmark runs uncertis estimators on operators with "
                "closed-form traces and log-determinants and preregistered "
                "seeds; it is not independent of uncertis code. The consumer "
                "recomputes the exact values from the eigenvalues, the hits, "
                "the Wilson limits, the verdicts and the error from the stored "
                "columns, and reruns replicates of the smallest cases."
            ),
        },
        [
            {
                "file": "tests/test_trace_logdet.py",
                "token": "trace-logdet-validation-summary.json",
            }
        ],
        [
            {
                "path": RESULTS + "trace-logdet-validation-summary.json",
                "role": "validation summary",
                "counts": {"cases": ["cases"]},
                "environment": {
                    "protocol_sha256": ["protocol_sha256"],
                    "python": ["environment", "python"],
                    "platform": ["environment", "platform"],
                },
            },
            {
                "path": RESULTS + "trace-logdet-validation-replicates.json",
                "role": "validation replicates",
                "counts": {},
                "environment": {"protocol_sha256": ["protocol_sha256"]},
            },
        ],
        [
            {
                "kind": "statistical verdict",
                "value": "upper Wilson 95% limit of the coverage below 0.95 "
                "gives the verdict 'below 0.95' (recomputed from the stored "
                "columns)",
                "file": "tests/test_trace_logdet.py",
                "token": "if upper < 0.95 else",
            }
        ],
        ["numerics.linalg"],
        "ADR-0363",
        "python benchmarks/trace_logdet.py --partition validation",
        NOT_RECORDED,
    ),
    _data_entry(
        "CALIB-MM-01",
        "Coverage of mean +/- 2 SE for the MCMC posterior mean and the "
        "multilevel Monte Carlo estimate, simulation-based calibration of the "
        "library sampler, and negative controls",
        [
            {
                "type": "statistical",
                "optional": False,
                "replicated": True,
            }
        ],
        {
            "file": "benchmarks/mcmc_mlmc_calibration.py",
            "function": None,
            "language": "python",
            "imports_uncertis": True,
            "independence": (
                "The benchmark runs uncertis samplers and estimators on "
                "targets with closed-form means (normal, gamma, Euler "
                "payoffs of geometric Brownian motion) and preregistered "
                "seeds; it is not independent of uncertis code. The consumer "
                "recomputes the exact values with fractions, the hits, the "
                "Wilson limits, the verdicts, the ratios and the pooled "
                "chi-square tests from the stored columns, and reruns "
                "replicates from their seeds."
            ),
        },
        [
            {
                "file": "tests/test_mcmc_mlmc_calibration.py",
                "token": "mcmc-mlmc-calibration-validation",
            }
        ],
        [
            {
                "path": RESULTS + "mcmc-mlmc-calibration-validation-summary.json",
                "role": "validation summary",
                "counts": {"rows": ["rows"]},
                "environment": {
                    "protocol_sha256": ["protocol_sha256"],
                    "python": ["environment", "python"],
                    "platform": ["environment", "platform"],
                },
            },
            {
                "path": RESULTS + "mcmc-mlmc-calibration-validation-replicates.json",
                "role": "validation replicates",
                "counts": {},
                "environment": {"protocol_sha256": ["protocol_sha256"]},
            },
            {
                "path": RESULTS + "mcmc-mlmc-calibration-development-summary.json",
                "role": "development summary",
                "counts": {"rows": ["rows"]},
                "environment": {"protocol_sha256": ["protocol_sha256"]},
            },
        ],
        [
            {
                "kind": "statistical verdict",
                "value": "upper Wilson 95% limit of the coverage below 0.9545 "
                "gives the verdict 'below 0.9545' (recomputed from the stored "
                "columns)",
                "file": "tests/test_mcmc_mlmc_calibration.py",
                "token": "if upper < 0.9545 else",
            }
        ],
        ["stats.inference", "uq.monte_carlo"],
        "ADR-0368",
        "python benchmarks/mcmc_mlmc_calibration.py --partition validation; "
        "development summary: python benchmarks/mcmc_mlmc_calibration.py "
        "--partition development --scale 0.25",
        NOT_RECORDED,
    ),
    _data_entry(
        "CALIB-AI-01",
        "Coverage of estimate +/- 2 SE for adaptive importance sampling "
        "(cross-entropy, improved cross-entropy, sequential) of failure "
        "probabilities with closed forms, the effective sample sizes and flags "
        "they report, and negative controls",
        [
            {
                "type": "statistical",
                "optional": False,
                "replicated": True,
            }
        ],
        {
            "file": "benchmarks/adaptive_importance_calibration.py",
            "function": None,
            "language": "python",
            "imports_uncertis": True,
            "independence": (
                "The benchmark runs uncertis estimators on two-dimensional "
                "limit states with closed-form failure probabilities (normal "
                "tails, a corner, two opposite half-lines) and preregistered "
                "seeds; it is not independent of uncertis code. The consumer "
                "recomputes the closed forms by quadrature of the normal "
                "density, the hits, the Wilson limits, the verdicts, the "
                "ratios, the quantiles and the effective-size splits from the "
                "stored columns, replays the fixed-proposal estimate by hand "
                "and reruns replicates from their seeds."
            ),
        },
        [
            {
                "file": "tests/test_adaptive_importance_calibration.py",
                "token": "adaptive-importance-calibration",
            }
        ],
        [
            {
                "path": RESULTS
                + "adaptive-importance-calibration-validation-summary.json",
                "role": "validation summary",
                "counts": {"rows": ["rows"]},
                "environment": {
                    "protocol_sha256": ["protocol_sha256"],
                    "python": ["environment", "python"],
                    "platform": ["environment", "platform"],
                },
            },
            {
                "path": RESULTS
                + "adaptive-importance-calibration-validation-replicates.json",
                "role": "validation replicates",
                "counts": {},
                "environment": {"protocol_sha256": ["protocol_sha256"]},
            },
            {
                "path": RESULTS
                + "adaptive-importance-calibration-development-summary.json",
                "role": "development summary",
                "counts": {"rows": ["rows"]},
                "environment": {"protocol_sha256": ["protocol_sha256"]},
            },
        ],
        [
            {
                "kind": "statistical verdict",
                "value": "upper Wilson 95% limit of the coverage below 0.9545 "
                "gives the verdict 'below 0.9545' (recomputed from the stored "
                "columns)",
                "file": "tests/test_adaptive_importance_calibration.py",
                "token": "if upper < 0.9545 else",
            }
        ],
        ["engineering.reliability", "uq.monte_carlo"],
        "ADR-0380",
        "python benchmarks/adaptive_importance_calibration.py --partition "
        "validation --workers 8; development summary: python "
        "benchmarks/adaptive_importance_calibration.py --partition development "
        "--scale 0.25 --workers 8",
        NOT_RECORDED,
    ),
    _data_entry(
        "QUAD-REF-01",
        "Definite integrals over finite, half-infinite and infinite ranges "
        "(smooth, oscillatory, endpoint-singular, peaked, kinked, wide, tiny, "
        "huge and shifted cases) with closed-form values, by each integration "
        "method",
        [{"type": "arbitrary_precision", "optional": False}],
        {
            "file": "tools/oracles/generate_quadrature_oracles.py",
            "function": None,
            "language": "python",
            "imports_uncertis": False,
            "allowed_third_party": ["mpmath"],
            "independence": (
                "Imports mpmath and no uncertis. Values are antiderivatives "
                "evaluated at two precisions, each cross-checked by mpmath's "
                "own quadrature at 60 digits (at least 30 digits agree); the "
                "integrand identifiers are mapped to functions separately in "
                "the producer and in the consumer."
            ),
        },
        [
            {
                "file": "tests/test_quadrature_reference_parity.py",
                "token": "quadrature_oracles.json",
            }
        ],
        [
            {
                "path": "tests/data/quadrature_oracles.json",
                "role": "records",
                "counts": {"records": ["records"]},
                "environment": {
                    "generator_version": ["meta", "generator_version"],
                    "mpmath": ["meta", "mpmath"],
                    "python": ["meta", "python"],
                },
            }
        ],
        [
            {
                "kind": "error bound",
                "value": "a converged result is within 10 times the largest of "
                "its error estimate, the relative tolerance and 8 eps of the "
                "reference (ERROR_FACTOR); known shortfalls listed",
                "file": "tests/test_quadrature_reference_parity.py",
                "token": "ERROR_FACTOR",
            }
        ],
        ["numerics"],
        "ADR-0483",
        "python tools/oracles/generate_quadrature_oracles.py",
        "classical closed forms, not read from a source (producer docstring)",
    ),
    _data_entry(
        "OPT-REF-01",
        "Minimisers and standard errors of six nonlinear regressions with a "
        "non-zero residual, closed-form minimisers of four smooth problems and "
        "six scalar roots, by least squares, BFGS, L-BFGS, Nelder-Mead and "
        "Brent's method",
        [{"type": "arbitrary_precision", "optional": False}],
        {
            "file": "tools/oracles/generate_optimization_oracles.py",
            "function": None,
            "language": "python",
            "imports_uncertis": False,
            "allowed_third_party": ["mpmath"],
            "independence": (
                "Imports mpmath and no uncertis. Regression minimisers are "
                "Newton solutions of the gradient at 60 and 90 digits for the "
                "problem defined by the stored doubles, with a gradient-norm "
                "and positive-definite Hessian check; minimisers and roots are "
                "closed forms or bracketing solves checked at two precisions. "
                "The models are written separately in the producer and in the "
                "consumer."
            ),
        },
        [
            {
                "file": "tests/test_optimization_reference_parity.py",
                "token": "optimization_oracles.json",
            }
        ],
        [
            {
                "path": "tests/data/optimization_oracles.json",
                "role": "records",
                "counts": {"records": ["records"]},
                "environment": {
                    "generator_version": ["meta", "generator_version"],
                    "mpmath": ["meta", "mpmath"],
                    "python": ["meta", "python"],
                },
            }
        ],
        [
            {
                "kind": "log relative error",
                "value": "minimum LRE per method (table MINIMUM_LRE; least "
                "squares 8 on parameters and 6 on standard errors, roots 12), "
                "capped at 15.95; known shortfalls listed",
                "file": "tests/test_optimization_reference_parity.py",
                "token": "MINIMUM_LRE",
            }
        ],
        ["numerics.optimize"],
        "ADR-0483",
        "python tools/oracles/generate_optimization_oracles.py",
        "classical formulas, not read from a source (producer docstring)",
    ),
]

ENTRIES: list[dict[str, Any]] = [*ACCEPTANCE_ENTRIES, *DATA_ENTRIES]


#: The measurement fixtures ``FX-`` of the roadmap catalogue (ADR-0376). The
#: catalogue file is the list of identifiers; this table holds what the
#: catalogue does not say: which kind of reference each evidence class is, the
#: source key and location of every published example, and the stored data
#: files. ``None`` as the third element of a source means that the reference
#: entry in ``docs/references.md`` does not name that location; otherwise it
#: is a text that the entry must contain.
MEASUREMENT_PUBLISHED: dict[str, tuple[str, str, str | None]] = {
    "FX-03-TN1900-E2": (
        "REF-POSSOLO-2015",
        "Example E2",
        None,
    ),
    "FX-03-TN1900-E3": (
        "REF-POSSOLO-2015",
        "Example E3",
        None,
    ),
    "FX-03-GUM-H1": (
        "REF-JCGM-100-2008",
        "H.1",
        None,
    ),
    "FX-03-JCGM101-GAUGE": (
        "REF-JCGM-101-2008",
        "9.5",
        None,
    ),
    "FX-03-JCGM101-TOL": (
        "REF-JCGM-101-2008",
        "7.9.2",
        "7.9.2-7.9.4",
    ),
    "FX-03-GUM-ROUNDING": (
        "REF-JCGM-100-2008",
        "7.2.6",
        None,
    ),
    "FX-03-GUM5-EX7": (
        "REF-JCGM-GUM-5-2026",
        "Example 7",
        "Examples 7 (weight",
    ),
    "FX-03-JCGM102-POLAR": (
        "REF-JCGM-102-2011",
        "9.3",
        None,
    ),
    "FX-03-GUM5-EX6": (
        "REF-JCGM-GUM-5-2026",
        "Example 6",
        None,
    ),
    "FX-03-GUM5-EX3": (
        "REF-JCGM-GUM-5-2026",
        "Example 3",
        None,
    ),
    "FX-03-GUM5-EX14": (
        "REF-JCGM-GUM-5-2026",
        "Example 14",
        None,
    ),
    "FX-03-GUM5-EX15": (
        "REF-JCGM-GUM-5-2026",
        "Example 15",
        None,
    ),
    "FX-03-GUM-H2": (
        "REF-JCGM-100-2008",
        "H.2",
        None,
    ),
    "FX-03-GUM5-EX4": (
        "REF-JCGM-GUM-5-2026",
        "Example 4",
        None,
    ),
    "FX-03-GUM5-EX16": (
        "REF-JCGM-GUM-5-2026",
        "Example 16",
        "16 (comparison",
    ),
    "FX-03-GUM5-EX8": (
        "REF-JCGM-GUM-5-2026",
        "Example 8",
        None,
    ),
    "FX-03-GUM5-EX2": (
        "REF-JCGM-GUM-5-2026",
        "Example 2",
        None,
    ),
    "FX-03-GUM5-EX5": (
        "REF-JCGM-GUM-5-2026",
        "Example 5",
        None,
    ),
    "FX-05-GUM5-EX11": (
        "REF-JCGM-GUM-5-2026",
        "Example 11",
        None,
    ),
    "FX-03-JCGM101-MASS": (
        "REF-JCGM-101-2008",
        "9.3",
        None,
    ),
    "FX-03-GUM-H4": (
        "REF-JCGM-100-2008",
        "H.4",
        None,
    ),
    "FX-02-GUM-H6": (
        "REF-JCGM-100-2008",
        "H.6",
        None,
    ),
    "FX-10-TN1900-E20": (
        "REF-POSSOLO-2015",
        "Example E20",
        None,
    ),
    "FX-06-TN1900-E21": (
        "REF-POSSOLO-2015",
        "Example E21",
        "E21 (Newtonian",
    ),
    "FX-05-TN1900-E17": (
        "REF-POSSOLO-2015",
        "Example E17",
        None,
    ),
    "FX-05-TN1900-E7": (
        "REF-POSSOLO-2015",
        "Example E7",
        None,
    ),
    "FX-16-TN1900-E14": (
        "REF-POSSOLO-2015",
        "Example E14",
        None,
    ),
    "FX-09-TN1900-E22": (
        "REF-POSSOLO-2015",
        "Example E22",
        "E22 (copper",
    ),
    "FX-13-TN1900-E19": (
        "REF-POSSOLO-2015",
        "Example E19",
        None,
    ),
    "FX-06-TN1900-E23": (
        "REF-POSSOLO-2015",
        "Example E23",
        "E23 (tritium",
    ),
    "FX-06-TN1900-E24": (
        "REF-POSSOLO-2015",
        "Example E24",
        "E24 (leukocyte",
    ),
    "FX-05-TN1900-E25": (
        "REF-POSSOLO-2015",
        "Example E25",
        None,
    ),
    "FX-05-TN1900-E27": (
        "REF-POSSOLO-2015",
        "Example E27",
        None,
    ),
    "FX-06-TN1900-E12": (
        "REF-POSSOLO-2015",
        "Example E12",
        "E12 (tin",
    ),
    "FX-03-TN1900-E11": (
        "REF-POSSOLO-2015",
        "Example E11",
        None,
    ),
    "FX-06-TN1900-E10": (
        "REF-POSSOLO-2015",
        "Example E10",
        "E10 (PCB",
    ),
    "FX-03-TN1900-E4": (
        "REF-POSSOLO-2015",
        "Example E4",
        None,
    ),
    "FX-03-TN1900-E26": (
        "REF-POSSOLO-2015",
        "Example E26",
        None,
    ),
    "FX-02-TN1900-E1": (
        "REF-POSSOLO-2015",
        "Example E1",
        "E1 (weighing",
    ),
    "FX-03-TN1900-E13": (
        "REF-POSSOLO-2015",
        "Example E13",
        None,
    ),
    "FX-03-TN1900-E8-E9": (
        "REF-POSSOLO-2015",
        "Examples E8 and E9",
        None,
    ),
    "FX-03-TN1900-E15": (
        "REF-POSSOLO-2015",
        "Example E15",
        None,
    ),
    "FX-05-TN1900-E16": (
        "REF-POSSOLO-2015",
        "Example E16",
        None,
    ),
    "FX-06-TN1900-E30": (
        "REF-POSSOLO-2015",
        "Example E30",
        "E30 (W boson",
    ),
    "FX-06-TN1900-E31": (
        "REF-POSSOLO-2015",
        "Example E31",
        "E31 (milk",
    ),
    "FX-06-TN1900-E28": (
        "REF-POSSOLO-2015",
        "Example E28",
        "E28 (ionization",
    ),
    "FX-03-JCGM102-ADDITIVE": (
        "REF-JCGM-102-2011",
        "9.2",
        None,
    ),
    "FX-03-JCGM102-RX": (
        "REF-JCGM-102-2011",
        "9.4",
        None,
    ),
    "FX-05-TN1900-E18": (
        "REF-POSSOLO-2015",
        "Example E18",
        None,
    ),
    "FX-05-YORK-PEARSON": (
        "REF-CANTRELL-2008",
        "Tables 2 and 3",
        "Tables 2 and 3",
    ),
    "FX-05-GUM5-EX9": (
        "REF-JCGM-GUM-5-2026",
        "Example 9",
        None,
    ),
    "FX-05-GUM5-EX1": (
        "REF-JCGM-GUM-5-2026",
        "Example 1",
        None,
    ),
    "FX-05-GUM5-EX13": (
        "REF-JCGM-GUM-5-2026",
        "Example 13",
        "13 (platinum",
    ),
    "FX-05-GUM-H3": (
        "REF-JCGM-100-2008",
        "H.3",
        None,
    ),
    "FX-07-NIST-EDDY": (
        "REF-NIST-SEMATECH-DOE",
        "case study 5.6.1",
        "Case study 5.6.1",
    ),
    "FX-08-NIST-SAMPLESIZE": (
        "REF-NIST-SEMATECH-SAMPLE-SIZE",
        "sections 7.2.2.2 and 7.2.4.2",
        "7.2.2.2",
    ),
    "FX-10-SP1065-SUITES": (
        "REF-RILEY-2008",
        "software-validation suites",
        "software-validation suites",
    ),
    "FX-14-JCGM106": (
        "REF-JCGM-106-2012",
        "worked examples",
        None,
    ),
    "FX-14-GUM5-EX10": (
        "REF-JCGM-GUM-5-2026",
        "Example 10",
        None,
    ),
    "FX-05-STRD-NORRIS": (
        "REF-NIST-STRD-LLS",
        "Norris.dat",
        "Norris.dat",
    ),
    "FX-05-STRD-PONTIUS": (
        "REF-NIST-STRD-LLS",
        "Pontius.dat",
        "Pontius.dat",
    ),
    "FX-13-STRD-LONGLEY": (
        "REF-NIST-STRD-LLS",
        "Longley.dat",
        None,
    ),
    "FX-06-NIST-NESTED": (
        "REF-NIST-SEMATECH-MPC",
        "section 2.6.1.2 (MPC61.DAT)",
        "2.6.1.2",
    ),
    "FX-06-GUM5-EX12": (
        "REF-JCGM-GUM-5-2026",
        "Example 12",
        "Example 12 (bottle",
    ),
    "FX-06-GUM-H5": (
        "REF-JCGM-100-2008",
        "H.5",
        None,
    ),
}

MEASUREMENT: dict[str, Any] = {
    "catalogue": {
        "path": "docs/research/measurement-roadmap/data/fixtures.json",
        "role": "stored catalogue of the measurement fixtures",
        "counts": {"fixtures": ["fixtures"]},
        "environment": {
            "generator": ["generator"],
            "seed": ["seed"],
            "numpy": ["numpy"],
            "scipy": ["scipy"],
        },
    },
    "table": "docs/research/measurement-roadmap/20_ORACLE_FIXTURES.md",
    "producer": {
        "file": "docs/research/measurement-roadmap/tools/compute_fixtures.py",
        "function": None,
        "language": "python",
        "imports_uncertis": False,
        "allowed_third_party": ["mpmath", "numpy", "scipy"],
        "independence": (
            "Imports mpmath, numpy and scipy and no uncertis. The script is run "
            "from the roadmap folder and writes the catalogue file; it is not "
            "run by the tests."
        ),
    },
    "regenerate": (
        "cd docs/research/measurement-roadmap && python -I tools/compute_fixtures.py ."
    ),
    "reference_kinds": {
        "published_value_reproduced": "published_example",
        "analytic": "closed_form",
        "independent_numeric": "cross_route",
        "secondary_example": "secondary_example",
        "convention": "convention",
    },
    "published": MEASUREMENT_PUBLISHED,
    "external_files": [
        {
            "path": "docs/research/measurement-roadmap/data/external/strd/Norris.dat",
            "role": "NIST StRD data block and certified values",
        },
        {
            "path": "docs/research/measurement-roadmap/data/external/strd/Pontius.dat",
            "role": "NIST StRD data block and certified values",
        },
        {
            "path": "docs/research/measurement-roadmap/data/external/strd/Longley.dat",
            "role": "NIST StRD data block and certified values",
        },
        {
            "path": "docs/research/measurement-roadmap/data/external/nist/MPC61.DAT",
            "role": "NIST/SEMATECH resistivity gauge study data",
        },
    ],
    "external_users": {
        "docs/research/measurement-roadmap/data/external/strd/Norris.dat": [
            "FX-05-STRD-NORRIS"
        ],
        "docs/research/measurement-roadmap/data/external/strd/Pontius.dat": [
            "FX-05-STRD-PONTIUS"
        ],
        "docs/research/measurement-roadmap/data/external/strd/Longley.dat": [
            "FX-13-STRD-LONGLEY"
        ],
        "docs/research/measurement-roadmap/data/external/nist/MPC61.DAT": [
            "FX-06-NIST-NESTED"
        ],
    },
    "external_directory": "docs/research/measurement-roadmap/data/external",
    "other_reference_files": ["benchmarks/measurement.py"],
}
