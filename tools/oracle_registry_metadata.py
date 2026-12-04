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
    "benchmarks/results/batch_gaussian.json": (
        "performance record; no test uses it as an expected value"
    ),
    "benchmarks/results/dense_perf.json": (
        "performance record; no test uses it as an expected value"
    ),
    "benchmarks/results/measurement-full-newer.json": (
        "benchmark record; no test uses it as an expected value"
    ),
    "benchmarks/results/measurement-full.json": (
        "benchmark record; no test uses it as an expected value"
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
    "probstat, numpy or scipy."
)
_IN_TEST_INDEPENDENCE = (
    "The expected values are written in the consumer test module itself "
    "(exact fractions or closed forms, see the module docstring). That module "
    "also imports probstat, so independence rests on the route of the "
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
        packages: ``probstat`` packages the fixture exercises.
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
            "imports_probstat": False if in_file else True,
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
        ["linalg", "multivariate"],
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
        ["uq", "linalg"],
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
        ["design", "uq"],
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
        ["inverse", "multivariate", "uq", "linalg"],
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
        ["statistics"],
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
        ["design"],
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
        ["aerospace"],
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
        ["inference"],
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
        ["monte_carlo"],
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
        ["design"],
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
        ["linalg", "measurement"],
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
        packages: ``probstat`` packages the consumer exercises.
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
            "imports_probstat": False,
            "allowed_third_party": ["mpmath", "numpy", "scipy"],
            "independence": (
                "Imports mpmath, numpy and scipy and no probstat. Primary values "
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
        ["distributions"],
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
            "imports_probstat": False,
            "allowed_third_party": ["mpmath"],
            "independence": (
                "Imports mpmath and no probstat. Values at two precisions plus "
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
        ["design", "distributions", "measurement"],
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
            "imports_probstat": False,
            "allowed_third_party": ["mpmath"],
            "independence": (
                "Imports mpmath and no probstat. Closed form of the "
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
        ["design", "distributions"],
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
            "imports_probstat": False,
            "allowed_third_party": ["mpmath"],
            "independence": (
                "Imports mpmath and no probstat. Exact binary inputs, explicit "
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
        ["multivariate", "linalg"],
        "ADR-0358",
        "python tools/oracles/generate_batch_gaussian_oracles.py",
        "classical Gaussian log density, not read from a source (producer docstring)",
    ),
    _data_entry(
        "RPARITY-01",
        "Values of R functions on literal copies of classic R datasets, "
        "compared with the probstat counterparts",
        [{"type": "external_library", "optional": False}],
        {
            "file": "tools/r_oracles/parity.R",
            "function": None,
            "language": "R",
            "imports_probstat": "not applicable",
            "independence": (
                "R code evaluated by R and its packages (versions recorded in "
                "the data file). The script names probstat targets as text "
                "labels and does not call probstat. Shared dependencies "
                "between R and probstat are not recorded."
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
        ["statistics", "inference", "distributions"],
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
            "imports_probstat": True,
            "independence": (
                "The benchmark runs probstat estimators on simulated data from "
                "known generative models with preregistered seeds; it is not "
                "independent of probstat code and does not claim to be. Truth "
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
        ["methodlab", "inference", "monte_carlo"],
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
            "imports_probstat": True,
            "independence": (
                "The benchmark runs probstat rules on simulated bounded data "
                "with known means and preregistered seeds; it is not "
                "independent of probstat code. The consumer recomputes hits, "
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
        ["design", "inference"],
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
            "imports_probstat": True,
            "independence": (
                "The benchmark runs probstat estimators on operators with "
                "closed-form traces and log-determinants and preregistered "
                "seeds; it is not independent of probstat code. The consumer "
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
        ["linalg"],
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
            "imports_probstat": True,
            "independence": (
                "The benchmark runs probstat samplers and estimators on "
                "targets with closed-form means (normal, gamma, Euler "
                "payoffs of geometric Brownian motion) and preregistered "
                "seeds; it is not independent of probstat code. The consumer "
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
        ["inference", "monte_carlo"],
        "ADR-0368",
        "python benchmarks/mcmc_mlmc_calibration.py --partition validation; "
        "development summary: python benchmarks/mcmc_mlmc_calibration.py "
        "--partition development --scale 0.25",
        NOT_RECORDED,
    ),
]

ENTRIES: list[dict[str, Any]] = [*ACCEPTANCE_ENTRIES, *DATA_ENTRIES]
