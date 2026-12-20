"""Gaussian likelihood of a measured vector from a source graph.

A :class:`~uncertis.uq.SourceGraph` states which latent errors each
observation shares: ``y = m(theta) + A s`` with ``s ~ N(0, Sigma_s)`` and
``Sigma_s`` diagonal over the latent instances [EQ-MEAS-SRC-001]. Marginally
``y ~ N(m(theta), Sigma)`` with the shared-reference covariance
``Sigma = A Sigma_s A^T``. :class:`SourceLikelihood` is the observation
model of that statement [EQ-MEAS-SRC-012]:

- the log-likelihood
  ``-n/2 ln(2 pi) - 1/2 ln det Sigma - 1/2 r^T Sigma^-1 r``,
  ``r = y - m(theta)``, from one Cholesky factor of ``Sigma``;
- its gradient ``J^T Sigma^-1 r`` and the Fisher information
  ``J^T Sigma^-1 J`` with ``J = dm/dtheta``;
- an optional registered change of variables of the data, ``z = T(y)``,
  which adds ``ln |det dT/dy|`` so that the density is of ``y``.

The mean model ``m`` and the data change of variables are
:class:`~uncertis.uq.Transformation` objects named in a
:class:`~uncertis.uq.TransformationRegistry`, so a record can state them by
identifier.

Refusals: a graph whose covariance is singular (more observations than
independent latent instances, for example two readings of one shared
reference with no repeatability source) has no Gaussian density; a
rectangular source is not Gaussian and is refused unless the caller accepts
the moment-matched Gaussian; the degrees of freedom of a source are not
used, its uncertainty is taken as known.

Layer: ``uq`` (2), so that ``inverse``, ``design`` and ``workflow`` can use
the model. The Gaussian formulas are derived here from [EQ-MEAS-SRC-001].

References:
    [REF-JCGM-100-2008], [REF-JCGM-GUM-6-2020], [REF-KAIPIO-SOMERSALO-2007].

"""

from __future__ import annotations

import math
from collections.abc import Sequence

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.numerics.linalg import (
    Matrix,
    Vector,
    as_vector,
    cholesky,
    cholesky_solve,
    log_abs_determinant,
    matvec,
    transpose,
)
from uncertis.uq.sources.graph import SourceGraph, SourceLaw
from uncertis.uq.sources.transformations import Transformation

__all__ = ["SourceLikelihood"]

_LOG_TWO_PI = math.log(2.0 * math.pi)


class SourceLikelihood:
    """Gaussian observation model ``y ~ N(m(theta), Sigma)`` of a source graph.

    Args:
        graph: Source graph; its observations, in order, are the entries of
            the data vector.
        mean_model: Transformation from the parameter vector to the mean of
            the (transformed) data, with ``output_dim`` equal to the number
            of observations.
        data_transformation: Optional square transformation ``z = T(y)``
            applied to the data before the Gaussian is evaluated; its
            Jacobian determinant is added to the log-density.
        allow_non_normal: Accept sources with a rectangular law as their
            moment-matched Gaussian (same variance). Refused by default.

    Raises:
        ValueError: If the dimensions disagree, a rectangular source is
            present without ``allow_non_normal``, or the covariance is not
            positive definite.

    References:
        [EQ-MEAS-SRC-012], [EQ-MEAS-SRC-001]. No mathematical equation is
        evaluated here.

    """

    @_equation("EQ-MEAS-SRC-012")
    def __init__(
        self,
        graph: SourceGraph,
        mean_model: Transformation,
        *,
        data_transformation: Transformation | None = None,
        allow_non_normal: bool = False,
    ) -> None:
        """Factor the covariance and check the dimensions.

        Args:
            graph: Source graph.
            mean_model: Parameter to mean map.
            data_transformation: Optional change of variables of the data.
            allow_non_normal: Accept rectangular sources as Gaussian.

        Raises:
            ValueError: As the class.

        References:
            [EQ-MEAS-SRC-012]. No mathematical equation is evaluated.

        """
        n = len(graph.observations)
        if n == 0:
            raise ValueError("the graph has no observations")
        if not allow_non_normal:
            rect = [s.source_id for s in graph.sources if s.law is not SourceLaw.NORMAL]
            if rect:
                raise ValueError(
                    f"sources {rect} are not normal; the Gaussian likelihood is "
                    "their moment-matched approximation, pass allow_non_normal=True"
                )
        out = mean_model.output_dim
        if out is not None and out != n:
            raise ValueError(
                f"the mean model returns {out} values for {n} observations"
            )
        if data_transformation is not None and data_transformation.input_dim not in (
            None,
            n,
        ):
            raise ValueError("the data transformation must accept one value per entry")
        if data_transformation is not None and (
            data_transformation.output_dim not in (None, n)
        ):
            raise ValueError("the data transformation must be square")
        self._graph = graph
        self._mean_model = mean_model
        self._data_transformation = data_transformation
        self._n = n
        self._sigma: Matrix = graph.covariance()
        try:
            self._lower = cholesky(self._sigma)
        except ValueError as exc:
            raise ValueError(
                "the source covariance is singular or not positive definite: "
                "the observations are not a full-rank Gaussian vector (add an "
                "independent source per observation or drop observations)"
            ) from exc
        self._log_det = 2.0 * math.fsum(math.log(self._lower[i][i]) for i in range(n))

    @property
    @_equation("EQ-MEAS-SRC-012")
    def size(self) -> int:
        """Return the number of observations.

        Returns:
            The data length.

        References:
            [EQ-MEAS-SRC-012]. No mathematical equation is evaluated.

        """
        return self._n

    @_equation("EQ-MEAS-SRC-001")
    def noise_matrix(self) -> Matrix:
        """Return the covariance ``Sigma = A Sigma_s A^T``.

        Returns:
            The shared-reference covariance in observation order.

        References:
            [EQ-MEAS-SRC-001]. No mathematical equation is evaluated here;
            the matrix is computed by the graph.

        """
        return self._sigma

    @_equation("EQ-MEAS-SRC-001")
    def noise_variances(self) -> Vector | None:
        """Return the diagonal of ``Sigma`` if the matrix is diagonal.

        Returns:
            The variances, or ``None`` if any off-diagonal entry is nonzero
            (a shared source), which design functions with independent
            variances must then refuse.

        References:
            [EQ-MEAS-SRC-001]. No mathematical equation is evaluated.

        """
        for i in range(self._n):
            for j in range(self._n):
                if i != j and self._sigma[i][j] != 0.0:
                    return None
        return tuple(self._sigma[i][i] for i in range(self._n))

    @_equation("EQ-MEAS-SRC-012")
    def log_det_covariance(self) -> float:
        """Return ``ln det Sigma`` from the Cholesky factor.

        Returns:
            The log-determinant.

        References:
            [EQ-MEAS-SRC-012]. No mathematical equation is evaluated.

        """
        return self._log_det

    @_equation("EQ-MEAS-SRC-012")
    def mean(self, theta: Sequence[float]) -> Vector:
        """Return the mean ``m(theta)``.

        Args:
            theta: Parameter vector.

        Returns:
            The mean vector, one entry per observation.

        References:
            [EQ-MEAS-SRC-012]. No mathematical equation is evaluated.

        """
        return self._mean_model(theta)

    @_equation("EQ-MEAS-SRC-012")
    def jacobian(self, theta: Sequence[float]) -> Matrix:
        """Return ``J = dm/dtheta`` (observations by parameters).

        Args:
            theta: Parameter vector.

        Returns:
            The registered Jacobian of the mean model at ``theta``.

        References:
            [EQ-MEAS-SRC-012]. No mathematical equation is evaluated.

        """
        return self._mean_model.jacobian_at(theta)

    @_equation("EQ-MEAS-SRC-012")
    def _transformed(self, data: Sequence[float]) -> tuple[Vector, float]:
        """Return the data in the Gaussian scale and the log Jacobian term.

        Args:
            data: Observed vector ``y``.

        Returns:
            ``(T(y), ln |det dT/dy|)``; ``(y, 0)`` without a transformation.

        Raises:
            ValueError: If the length is wrong.

        References:
            [EQ-MEAS-SRC-012]. No mathematical equation is evaluated.

        """
        y = as_vector(data, name="data")
        if len(y) != self._n:
            raise ValueError(f"data needs {self._n} values, got {len(y)}")
        if self._data_transformation is None:
            return y, 0.0
        z = self._data_transformation(y)
        jac = self._data_transformation.jacobian_at(y)
        return z, log_abs_determinant(jac)

    @_equation("EQ-MEAS-SRC-012")
    def residual(self, theta: Sequence[float], data: Sequence[float]) -> Vector:
        """Return ``r = T(y) - m(theta)``.

        Args:
            theta: Parameter vector.
            data: Observed vector.

        Returns:
            The residual in the Gaussian scale.

        References:
            [EQ-MEAS-SRC-012]. No mathematical equation is evaluated.

        """
        z, _ = self._transformed(data)
        m = self.mean(theta)
        return tuple(a - b for a, b in zip(z, m, strict=True))

    @_equation("EQ-MEAS-SRC-012")
    @_source("REF-KAIPIO-SOMERSALO-2007", where=None, relation="background")
    @_scientific_method(
        "uncertis.source_likelihood.log_likelihood",
        operation="uq.likelihood.gaussian_log_density",
    )
    def log_likelihood(self, theta: Sequence[float], data: Sequence[float]) -> float:
        """Return the log-density of the data at ``theta``.

        Args:
            theta: Parameter vector.
            data: Observed vector.

        Returns:
            ``-n/2 ln(2 pi) - 1/2 ln det Sigma - 1/2 r^T Sigma^-1 r`` plus
            ``ln |det dT/dy|`` when a data transformation is set.

        References:
            [EQ-MEAS-SRC-012], [REF-KAIPIO-SOMERSALO-2007].

        """
        z, log_jac = self._transformed(data)
        m = self.mean(theta)
        r = tuple(a - b for a, b in zip(z, m, strict=True))
        w = cholesky_solve(self._lower, r)
        quad = math.fsum(a * b for a, b in zip(r, w, strict=True))
        return -0.5 * (self._n * _LOG_TWO_PI + self._log_det + quad) + log_jac

    @_equation("EQ-MEAS-SRC-012")
    def gradient(self, theta: Sequence[float], data: Sequence[float]) -> Vector:
        """Return ``d log L / d theta = J^T Sigma^-1 r``.

        Args:
            theta: Parameter vector.
            data: Observed vector.

        Returns:
            The gradient, one entry per parameter.

        References:
            [EQ-MEAS-SRC-012].

        """
        r = self.residual(theta, data)
        w = cholesky_solve(self._lower, r)
        return matvec(transpose(self.jacobian(theta)), w)

    @_equation("EQ-MEAS-SRC-012")
    @_scientific_method(
        "uncertis.source_likelihood.information",
        operation="uq.likelihood.fisher_information",
    )
    def information(self, theta: Sequence[float]) -> Matrix:
        """Return the Fisher information ``J^T Sigma^-1 J``.

        Args:
            theta: Parameter vector.

        Returns:
            The symmetric parameter-by-parameter matrix.

        References:
            [EQ-MEAS-SRC-012].

        """
        jac = self.jacobian(theta)
        p = len(jac[0])
        columns = [tuple(row[j] for row in jac) for j in range(p)]
        solved = [cholesky_solve(self._lower, c) for c in columns]
        return tuple(
            tuple(
                math.fsum(a * b for a, b in zip(columns[i], solved[j], strict=True))
                for j in range(p)
            )
            for i in range(p)
        )
