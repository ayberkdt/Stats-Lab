"""Mutation checks: known scientific defects that the oracle tests must catch.

Each mutation is a context manager that replaces library behaviour in memory
(``unittest.mock``), so the source tree is never edited. A mutation is
*caught* when the existing oracle tests it is matched with report at least one
failure or error while they pass without it. The module is a helper (its name
does not start with ``test``) used by ``tests/test_oracle_registry.py`` and by
``tools/generate_oracle_registry.py``.

The three defects come from the list of known scientific defects of the
oracle specification: omitting the log-determinant, flipping the sign of an
adjoint, and diagonalizing a shared covariance. The adjoint defect has two
variants (the adjoint of an implicit solve and the vector-Jacobian product of
reverse mode). The covariance defect has two variants (the dense covariance
of a source graph and its structured covariance).

References:
    [REF-GOLUB-VANLOAN-2013, Section 4.2]. No mathematical equation is
    evaluated.

"""

from __future__ import annotations

import contextlib
import dataclasses
import io
import sys
import unittest
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any
from unittest import mock

import uncertis.numerics.linalg.backend as backend_module
import uncertis.numerics.linalg.covariance_like as covariance_like_module
import uncertis.numerics.linalg.covariance_operators as covariance_operators_module
from uncertis.measurement.comparison import reliability
from uncertis.numerics.autodiff import products as derivative_products
from uncertis.numerics.implicit import tangent_adjoint as implicit_derivatives
from uncertis.numerics.linalg import dense as dense_module
from uncertis.uq.gum import propagation as gum
from uncertis.uq.sources import covariance as source_covariance
from uncertis.uq.sources import graph as measurement_sources


def _bindings(original: object) -> list[tuple[Any, str]]:
    """Return every loaded module attribute that is the object ``original``.

    Args:
        original: The function or class to find.

    Returns:
        Pairs ``(module, attribute name)`` for ``uncertis`` modules and test
        modules, so that a replacement reaches the names imported by value.

    References:
        No mathematical equation is evaluated.

    """
    found: list[tuple[Any, str]] = []
    for name, module in list(sys.modules.items()):
        if module is None or not (
            name.split(".")[0] == "uncertis" or name.startswith("test_")
        ):
            continue
        for attribute, value in list(vars(module).items()):
            if value is original:
                found.append((module, attribute))
    return found


@contextlib.contextmanager
def _replace_everywhere(
    stack: contextlib.ExitStack, original: object, replacement: object
) -> Iterator[None]:
    """Replace ``original`` by ``replacement`` in every module that holds it.

    Args:
        stack: Stack that owns the patches.
        original: Object to replace.
        replacement: Object put in its place.

    Yields:
        Nothing; the patches are undone when the stack closes.

    References:
        No mathematical equation is evaluated.

    """
    for module, attribute in _bindings(original):
        stack.enter_context(mock.patch.object(module, attribute, replacement))
    yield


@contextlib.contextmanager
def omit_log_determinant() -> Iterator[None]:
    """Make every log-determinant in the linear algebra layer return zero.

    Yields:
        Nothing; ``log_det_spd`` and every ``log_det`` method of the backend
        and covariance classes return ``0.0`` while the context is open.

    References:
        [REF-GOLUB-VANLOAN-2013, Section 4.2]. No mathematical equation is
        evaluated.

    """

    def zero(*_args: object, **_kwargs: object) -> float:
        """Return zero in place of a log-determinant.

        References:
            No mathematical equation is evaluated.

        """
        return 0.0

    with contextlib.ExitStack() as stack:
        with _replace_everywhere(stack, dense_module.log_det_spd, zero):
            for module in (
                backend_module,
                covariance_like_module,
                covariance_operators_module,
            ):
                for value in list(vars(module).values()):
                    if isinstance(value, type) and "log_det" in vars(value):
                        stack.enter_context(mock.patch.object(value, "log_det", zero))
            yield


@contextlib.contextmanager
def flip_implicit_adjoint_sign() -> Iterator[None]:
    """Return the negative of the adjoint of an implicit solve.

    Yields:
        Nothing; ``linear_implicit_adjoint`` and ``residual_implicit_adjoint``
        return results whose ``adjoint`` field has the opposite sign.

    References:
        No mathematical equation is evaluated.

    """

    def flipped(function: Callable[..., Any]) -> Callable[..., Any]:
        """Wrap an adjoint routine so that its adjoint changes sign.

        Args:
            function: The original routine.

        Returns:
            The wrapped routine.

        References:
            No mathematical equation is evaluated.

        """

        def wrapper(*args: Any, **kwargs: Any) -> Any:
            """Call the routine and negate the adjoint of its result.

            References:
                No mathematical equation is evaluated.

            """
            result = function(*args, **kwargs)
            return dataclasses.replace(
                result, adjoint=tuple(-value for value in result.adjoint)
            )

        return wrapper

    with contextlib.ExitStack() as stack:
        for name in ("linear_implicit_adjoint", "residual_implicit_adjoint"):
            original = getattr(implicit_derivatives, name)
            with _replace_everywhere(stack, original, flipped(original)):
                pass
        yield


@contextlib.contextmanager
def flip_vjp_sign() -> Iterator[None]:
    """Return the negative of a vector-Jacobian product.

    Yields:
        Nothing; ``value_and_vjp`` returns a product of the opposite sign.

    References:
        No mathematical equation is evaluated.

    """
    original = derivative_products.value_and_vjp

    def wrapper(*args: Any, **kwargs: Any) -> Any:
        """Call ``value_and_vjp`` and negate the product.

        References:
            No mathematical equation is evaluated.

        """
        result = original(*args, **kwargs)
        return dataclasses.replace(
            result, product=tuple(-value for value in result.product)
        )

    with contextlib.ExitStack() as stack:
        with _replace_everywhere(stack, original, wrapper):
            yield


@contextlib.contextmanager
def diagonalize_dense_source_covariance() -> Iterator[None]:
    """Drop the off-diagonal entries of ``SourceGraph.covariance``.

    Yields:
        Nothing; the dense covariance of a source graph keeps only its
        diagonal while the context is open.

    References:
        No mathematical equation is evaluated.

    """
    original = measurement_sources.SourceGraph.covariance

    def diagonal_only(self: Any) -> tuple[tuple[float, ...], ...]:
        """Return the covariance with every off-diagonal entry set to zero.

        References:
            No mathematical equation is evaluated.

        """
        full = original(self)
        return tuple(
            tuple(value if i == j else 0.0 for j, value in enumerate(row))
            for i, row in enumerate(full)
        )

    with mock.patch.object(
        measurement_sources.SourceGraph, "covariance", diagonal_only
    ):
        yield


@contextlib.contextmanager
def diagonalize_structured_source_covariance() -> Iterator[None]:
    """Fold the shared low-rank part of the structured covariance into the diagonal.

    Yields:
        Nothing; ``source_graph_covariance`` returns a covariance with the
        same diagonal as the true one and no shared (off-diagonal) part.

    References:
        No mathematical equation is evaluated.

    """
    original = source_covariance.source_graph_covariance

    def diagonal_only(graph: Any) -> Any:
        """Return the structured covariance with the shared factor zeroed.

        References:
            No mathematical equation is evaluated.

        """
        true = original(graph)
        diagonal = list(true._d)
        for i, row in enumerate(true._f):
            diagonal[i] += sum(w * c * c for w, c in zip(true._w, row, strict=True))
        zero_rows = tuple(tuple(0.0 for _ in row) for row in true._f)
        return source_covariance.SourceGraphCovariance(
            true._ids, diagonal, zero_rows, list(true._w)
        )

    with contextlib.ExitStack() as stack:
        with _replace_everywhere(stack, original, diagonal_only):
            yield


@contextlib.contextmanager
def double_welch_satterthwaite_dof() -> Iterator[None]:
    """Return twice the effective degrees of freedom of Welch-Satterthwaite.

    Yields:
        Nothing; ``welch_satterthwaite`` returns its result with
        ``effective_dof`` doubled while the context is open.

    References:
        [REF-JCGM-100-2008, Annex G.4]. No mathematical equation is evaluated.

    """
    original = gum.welch_satterthwaite

    def doubled(*args: Any, **kwargs: Any) -> Any:
        """Call the original and double the degrees of freedom.

        References:
            No mathematical equation is evaluated.

        """
        result = original(*args, **kwargs)
        return dataclasses.replace(result, effective_dof=result.effective_dof * 2.0)

    with contextlib.ExitStack() as stack:
        with _replace_everywhere(stack, original, doubled):
            yield


@contextlib.contextmanager
def type_a_uncertainty_without_square_root() -> Iterator[None]:
    """Divide the experimental standard deviation by ``n`` instead of ``sqrt(n)``.

    Yields:
        Nothing; ``type_a_evaluation`` returns ``u_mean = s / n`` while the
        context is open.

    References:
        [REF-JCGM-100-2008, Section 4.2]. No mathematical equation is
        evaluated.

    """
    original = gum.type_a_evaluation

    def wrong(*args: Any, **kwargs: Any) -> Any:
        """Call the original and replace ``s / sqrt(n)`` by ``s / n``.

        References:
            No mathematical equation is evaluated.

        """
        result = original(*args, **kwargs)
        return dataclasses.replace(result, u_mean=result.s / result.n)

    with contextlib.ExitStack() as stack:
        with _replace_everywhere(stack, original, wrong):
            yield


@contextlib.contextmanager
def swap_weighted_kappa_scheme() -> Iterator[None]:
    """Compute linear-weighted kappa with quadratic weights and the reverse.

    Yields:
        Nothing; ``cohen_kappa`` exchanges ``"linear"`` and ``"quadratic"``
        while the context is open.

    References:
        [REF-COHEN-1968]. No mathematical equation is evaluated.

    """
    original = reliability.cohen_kappa
    swap = {"linear": "quadratic", "quadratic": "linear"}

    def swapped(table: Any, *, weights: Any = "none", level: float = 0.95) -> Any:
        """Call the original with the other weighting scheme.

        References:
            No mathematical equation is evaluated.

        """
        return original(table, weights=swap.get(weights, weights), level=level)

    with contextlib.ExitStack() as stack:
        with _replace_everywhere(stack, original, swapped):
            yield


@dataclass(frozen=True)
class Mutation:
    """One known defect with the existing tests that must catch it.

    Attributes:
        key: Short identifier.
        defect: The defect in words (the specification's wording).
        patched: What is replaced, in words.
        apply: Context manager factory that installs the defect.
        suites: Test case names (``module`` or ``module.Class``) that must
            fail while the defect is installed.
        fixture: ``FX-`` fixture the defect is matched with (empty for the
            acceptance-fixture mutations).
        reference_kind: Kind of reference of that fixture (empty when none).

    References:
        No mathematical equation is evaluated.

    """

    key: str
    defect: str
    patched: str
    apply: Callable[[], contextlib.AbstractContextManager[None]]
    suites: tuple[str, ...]
    fixture: str = ""
    reference_kind: str = ""


ACCEPTANCE = "test_engineering_acceptance_fixtures"

MUTATIONS: tuple[Mutation, ...] = (
    Mutation(
        "omit-logdet",
        "omit the log-determinant",
        "linalg.log_det_spd and every log_det method of the backend and "
        "covariance classes return 0.0",
        omit_log_determinant,
        (
            f"{ACCEPTANCE}.Af01SpdFactorisationTest",
            f"{ACCEPTANCE}.Af02SharedCalibrationCovarianceTest",
            f"{ACCEPTANCE}.Af05LinearGaussianPosteriorTest",
        ),
    ),
    Mutation(
        "flip-implicit-adjoint",
        "flip the sign of an adjoint (implicit solve)",
        "linear_implicit_adjoint and residual_implicit_adjoint return -adjoint",
        flip_implicit_adjoint_sign,
        ("test_implicit_derivatives",),
    ),
    Mutation(
        "flip-vjp",
        "flip the sign of an adjoint (reverse-mode vector-Jacobian product)",
        "numerics.value_and_vjp returns -product",
        flip_vjp_sign,
        ("test_derivative_products",),
    ),
    Mutation(
        "diagonalize-dense-shared-covariance",
        "diagonalize a shared covariance (dense)",
        "SourceGraph.covariance keeps only its diagonal",
        diagonalize_dense_source_covariance,
        (
            f"{ACCEPTANCE}.Af02SharedCalibrationCovarianceTest",
            f"{ACCEPTANCE}.Af05LinearGaussianPosteriorTest",
        ),
    ),
    Mutation(
        "diagonalize-structured-shared-covariance",
        "diagonalize a shared covariance (structured)",
        "source_graph_covariance folds the shared factor into the diagonal",
        diagonalize_structured_source_covariance,
        (
            f"{ACCEPTANCE}.Af02SharedCalibrationCovarianceTest",
            f"{ACCEPTANCE}.Af05LinearGaussianPosteriorTest",
        ),
    ),
    Mutation(
        "double-welch-satterthwaite-dof",
        "double the Welch-Satterthwaite effective degrees of freedom",
        "welch_satterthwaite returns effective_dof * 2",
        double_welch_satterthwaite_dof,
        (
            "test_uq_gum.InputEvaluationTests."
            "test_fx_03_ws_effective_degrees_of_freedom",
        ),
        "FX-03-WS",
        "closed_form",
    ),
    Mutation(
        "type-a-without-square-root",
        "divide the experimental standard deviation by n instead of sqrt(n)",
        "type_a_evaluation returns u_mean = s / n",
        type_a_uncertainty_without_square_root,
        (
            "test_uq_gum_examples.BudgetExampleTests."
            "test_fx_03_tn1900_e2_type_a_and_walsh_interval",
        ),
        "FX-03-TN1900-E2",
        "published_example",
    ),
    Mutation(
        "swap-weighted-kappa-scheme",
        "exchange linear and quadratic weights in weighted kappa",
        "cohen_kappa swaps weights 'linear' and 'quadratic'",
        swap_weighted_kappa_scheme,
        ("test_measurement_reliability.KappaTests",),
        "FX-06-KAPPA",
        "cross_route",
    ),
)


def run_suites(names: Sequence[str]) -> dict[str, list[str]]:
    """Run test cases quietly and return the failing and skipped identifiers.

    Args:
        names: Dotted test names (module or module.Class).

    Returns:
        A mapping with the keys ``ran`` (count as a one-item list of text),
        ``failed`` and ``skipped`` holding sorted test identifiers.

    References:
        No mathematical equation is evaluated.

    """
    suite = unittest.TestLoader().loadTestsFromNames(list(names))
    result = unittest.TextTestRunner(
        stream=io.StringIO(), verbosity=0, buffer=True
    ).run(suite)
    failed = sorted(
        {test.id() for test, _ in [*result.failures, *result.errors]},
    )
    skipped = sorted({test.id() for test, _ in result.skipped})
    return {"ran": [str(result.testsRun)], "failed": failed, "skipped": skipped}


def run_mutation(mutation: Mutation) -> dict[str, list[str]]:
    """Run the matched suites with the defect installed.

    Args:
        mutation: The defect.

    Returns:
        The outcome of :func:`run_suites`.

    References:
        No mathematical equation is evaluated.

    """
    with mutation.apply():
        return run_suites(mutation.suites)
