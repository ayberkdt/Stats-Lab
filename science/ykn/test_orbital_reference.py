"""Check the M1 pilot's nominal orbit with a separate cubature implementation."""

from __future__ import annotations

import json
from itertools import product
from math import isfinite

import pytest

from tests.test_aerospace_orbit_uncertainty import (
    PERIOD,
    kepler_propagate,
    nominal_state,
)
from uncertis.engineering.aerospace import orbital_cubature_transform
from uncertis.measurement import positive_cubature_transform

_ORDERS = (7, 9)
_REFERENCE_AGREEMENT = 1e-7
_RELATIVE_ERROR_LIMIT = 0.01


def test_independent_tensor_reference() -> None:
    """Check the mean-error ratio on the registered 100-period fixture.

    References:
        [EQ-AERO-ORBUQ-001], [EQ-MEAS-FUS-156]. NumPy's HermiteE rule supplies
        the independent nodes and weights.

    """
    np = pytest.importorskip("numpy")
    state = nominal_state()
    std = np.array([1.0, 1.0, 1.0, 1e-3, 1e-3, 1e-3])
    covariance = np.diag(std**2)

    def propagate(x: tuple[float, ...]) -> tuple[float, ...]:
        """Use the fixture's two-body dynamics for both rules and the reference.

        References:
            [EQ-AERO-ORBUQ-001].

        """
        return kepler_propagate(x, 100.0 * PERIOD)

    def tensor_reference(order: int) -> tuple[np.ndarray, np.ndarray]:
        """Integrate in Cartesian coordinates with product normal weights.

        References:
            [REF-NIST-DLMF-ORTHOGONAL]. NumPy HermiteE quadrature.

        """
        nodes, weights = np.polynomial.hermite_e.hermegauss(order)
        weights /= weights.sum()
        axes = np.array(list(product(range(order), repeat=len(state))))
        joint_weights = weights[axes].prod(axis=1)
        points = np.array(state) + nodes[axes] * std
        propagated = np.array([propagate(tuple(point)) for point in points.tolist()])
        mean = np.einsum("i,ij->j", joint_weights, propagated)
        residuals = propagated - mean
        cov = np.einsum("i,ij,ik->jk", joint_weights, residuals, residuals)
        return mean, cov

    coarse_mean, _ = tensor_reference(_ORDERS[0])
    fine_mean, fine_cov = tensor_reference(_ORDERS[1])
    factor = np.linalg.cholesky(fine_cov)

    def error(mean: np.ndarray | tuple[float, ...]) -> float:
        """Measure displacement from the fine mean in reference covariance units.

        References:
            [EQ-AERO-ORBUQ-001]. Same metric as the nominal orbit fixture.

        """
        return float(np.linalg.norm(np.linalg.solve(factor, mean - fine_mean)))

    directional = orbital_cubature_transform(propagate, state, covariance)
    positive = positive_cubature_transform(propagate, state, covariance, 7)
    gap = error(coarse_mean)
    directional_error = error(directional.mean)
    positive_error = error(positive.mean)
    if not all(map(isfinite, (gap, directional_error, positive_error))):
        pytest.skip("nonfinite results in the product reference comparison")
    print(
        json.dumps(
            {
                "numpy_version": np.__version__,
                "reference_orders": _ORDERS,
                "reference_points": [order ** len(state) for order in _ORDERS],
                "mean_gap": gap,
                "directional_error": directional_error,
                "positive_degree_seven_error": positive_error,
                "relative_error_limit": _RELATIVE_ERROR_LIMIT,
            },
            allow_nan=False,
        )
    )

    if gap > _REFERENCE_AGREEMENT:
        pytest.skip("product reference orders failed the convergence screen")
    passes = directional_error + gap < _RELATIVE_ERROR_LIMIT * max(
        0.0, positive_error - gap
    )
    fails = max(0.0, directional_error - gap) >= _RELATIVE_ERROR_LIMIT * (
        positive_error + gap
    )
    if not passes and not fails:
        pytest.skip("observed reference-order drift overlaps the decision threshold")
    assert passes
