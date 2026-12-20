"""Workflow wrapper from a source-graph likelihood to an inverse study.

Experimental.

:class:`~uncertis.uq.SourceLikelihood` is the Gaussian observation model of a
:class:`~uncertis.uq.SourceGraph`: ``y ~ N(m(theta), Sigma)`` with the
shared-reference covariance ``Sigma``. :class:`~uncertis.workflow.InverseStudy`
works on a :class:`~uncertis.inverse.NonlinearBayesProblem` ``y = G(x) + eps``
with a covariance factor and a Gaussian prior, which is what
:func:`~uncertis.workflow.chain_inverse_problem` builds from a measurement
chain. :func:`source_inverse_problem` builds the same pieces from a source
likelihood [EQ-MEAS-SRC-022]:

- the forward model ``G = m``, with the registered Jacobian of the mean model
  (:class:`SourceForwardModel`);
- the noise covariance ``Sigma`` as a dense covariance factor, so that two
  readings that share a reference are correlated in the study as they are in
  the likelihood;
- the data ``T(y)`` in the Gaussian scale when the likelihood has a registered
  change of variables, and the constant ``ln |det dT/dy|`` that restores the
  density of ``y``;
- an independent Gaussian prior ``theta_i ~ N(mean_i, sd_i^2)``.

The study's likelihood has no normalizing constant; :meth:`~SourceInverseProblem.
log_likelihood` returns the normalized density, equal to
``SourceLikelihood.log_likelihood`` at every ``theta`` (the round trip checked
by the tests), so that the maximiser of the likelihood is the same function in
both. :meth:`SourceInverseProblem.run` runs the maximum a posteriori stage and
returns a :class:`SourceInverseRun`, a record that states the SHA-256 digest of
the source graph (:class:`~uncertis.uq.SourceGraphRecord`, [EQ-MEAS-SRC-014]),
the digest of the data, the prior, the seed and the result, and its own digest
[EQ-MEAS-SRC-023].

Common pitfalls:
    - The wrapper takes the graph next to the likelihood, because the
      likelihood does not expose its graph; the graph's covariance must be
      the likelihood's covariance, and the wrapper refuses a pair that
      differs.
    - The identifiers of the mean model and of the data transformation are
      text the caller states; the digests cover the graph, the data, the
      prior and the result, not the callables.
    - The study's MAP maximises likelihood times prior, not the likelihood:
      a weak prior brings it close to the maximum-likelihood point, never
      onto it.
    - The Gaussian scale of the data is ``T(y)``; the stored data digest is of
      the data as recorded, ``y``.

Guide: docs/foundations/measurement-and-calibration.md

References:
    [REF-KAIPIO-SOMERSALO-2007], [REF-JCGM-100-2008],
    [REF-NIST-FIPS-180-4].

"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import (
    RECORD_SCHEMA_VERSION,
    canonical_json,
    sha256_digest,
)
from uncertis.inverse import NonlinearBayesProblem
from uncertis.numerics.linalg import (
    DenseCovariance,
    DenseOperator,
    Matrix,
    Vector,
    as_vector,
)
from uncertis.uq import SourceGraph, SourceGraphRecord, SourceLikelihood
from uncertis.workflow.inverse_study import InverseStudy

__all__ = [
    "SourceForwardModel",
    "SourceInverseProblem",
    "SourceInverseRun",
    "source_inverse_problem",
]

_KIND = "SourceInverseRun"
_FIELDS = frozenset(
    {
        "kind",
        "schema_version",
        "label",
        "seed",
        "graph_digest",
        "data_digest",
        "mean_model",
        "data_transformation",
        "prior_mean",
        "prior_sd",
        "map",
        "log_likelihood_at_map",
        "converged",
        "run_digest",
    }
)


class SourceForwardModel:
    """The mean model of a source likelihood as a differentiable forward map.

    Implements the ``DifferentiableForward`` protocol of
    :mod:`uncertis.inverse`; the Jacobian is the registered one of the mean
    model, not a finite difference.

    Args:
        likelihood: The source likelihood.
        n_parameters: Length of ``theta``.

    Raises:
        ValueError: If ``n_parameters`` is not positive.

    References:
        [EQ-MEAS-SRC-022]. No mathematical equation is evaluated here.

    """

    @_equation("EQ-MEAS-SRC-022")
    def __init__(self, likelihood: SourceLikelihood, n_parameters: int) -> None:
        """Store the likelihood.

        Args:
            likelihood: The source likelihood.
            n_parameters: Length of ``theta``.

        Raises:
            ValueError: If ``n_parameters`` is not positive.

        References:
            [EQ-MEAS-SRC-022]. No mathematical equation is evaluated.

        """
        if isinstance(n_parameters, bool) or n_parameters < 1:
            raise ValueError("n_parameters must be a positive integer")
        self._likelihood = likelihood
        self._n = int(n_parameters)

    @property
    @_equation("EQ-MEAS-SRC-022")
    def input_dimension(self) -> int:
        """Return the number of parameters.

        Returns:
            ``n``.

        References:
            [EQ-MEAS-SRC-022]. No mathematical equation is evaluated.

        """
        return self._n

    @property
    @_equation("EQ-MEAS-SRC-022")
    def output_dimension(self) -> int:
        """Return the number of observations.

        Returns:
            ``m``.

        References:
            [EQ-MEAS-SRC-022]. No mathematical equation is evaluated.

        """
        return self._likelihood.size

    @_equation("EQ-MEAS-SRC-022")
    def value(self, x: Sequence[float]) -> Vector:
        """Return ``m(x)``.

        Args:
            x: Parameters.

        Returns:
            The mean vector.

        References:
            [EQ-MEAS-SRC-022]. No mathematical equation is evaluated.

        """
        return self._likelihood.mean(x)

    @_equation("EQ-MEAS-SRC-022")
    def jacobian(self, x: Sequence[float]) -> Matrix:
        """Return ``J(x) = dm/dtheta``.

        Args:
            x: Parameters.

        Returns:
            The registered Jacobian, ``m`` rows of length ``n``.

        References:
            [EQ-MEAS-SRC-022]. No mathematical equation is evaluated.

        """
        return self._likelihood.jacobian(x)

    @_equation("EQ-MEAS-SRC-022")
    def jvp(self, x: Sequence[float], v: Sequence[float]) -> Vector:
        """Return ``J(x) v``.

        Args:
            x: Parameters.
            v: Direction of length ``n``.

        Returns:
            The Jacobian action.

        References:
            [EQ-MEAS-SRC-022]. The matrix-vector product of the registered
            Jacobian.

        """
        return tuple(
            math.fsum(a * b for a, b in zip(row, v, strict=True))
            for row in self.jacobian(x)
        )

    @_equation("EQ-MEAS-SRC-022")
    def vjp(self, x: Sequence[float], w: Sequence[float]) -> Vector:
        """Return ``J(x)' w``.

        Args:
            x: Parameters.
            w: Vector of length ``m``.

        Returns:
            The adjoint action.

        References:
            [EQ-MEAS-SRC-022]. The transposed product of the registered
            Jacobian.

        """
        rows = self.jacobian(x)
        return tuple(
            math.fsum(rows[k][i] * w[k] for k in range(len(rows)))
            for i in range(self._n)
        )


@_equation("EQ-MEAS-OBS-005")
@_equation("EQ-MEAS-SRC-023")
def _data_digest(data: Sequence[float]) -> str:
    """Return the digest of a data vector.

    Args:
        data: The recorded values.

    Returns:
        ``"sha256:<hex>"`` of the canonical JSON of the list.

    References:
        [EQ-MEAS-SRC-023], [EQ-MEAS-OBS-005]. No mathematical equation is
        evaluated.

    """
    return sha256_digest(canonical_json({"data": [float(v) for v in data]}))


@dataclass(frozen=True)
class SourceInverseRun:
    """The recorded maximum a posteriori run of a source-likelihood problem.

    Attributes:
        label: Report label.
        seed: Root seed of the study.
        graph_digest: Digest of the :class:`~uncertis.uq.SourceGraphRecord`.
        data_digest: Digest of the recorded data.
        mean_model: Identifier text of the mean model, or ``None``.
        data_transformation: Identifier text of the data change of
            variables, or ``None``.
        prior_mean: Prior mean.
        prior_sd: Prior standard deviations.
        map_point: The MAP in physical coordinates.
        log_likelihood_at_map: Normalized log-density of the data at it.
        converged: Whether the solver reached its criterion.
        run_digest: Digest of the canonical text of all the fields above.

    References:
        [EQ-MEAS-SRC-023]. No mathematical equation is evaluated.

    """

    label: str
    seed: int
    graph_digest: str
    data_digest: str
    mean_model: str | None
    data_transformation: str | None
    prior_mean: tuple[float, ...]
    prior_sd: tuple[float, ...]
    map_point: tuple[float, ...]
    log_likelihood_at_map: float
    converged: bool
    run_digest: str

    @staticmethod
    @_equation("EQ-MEAS-SRC-023")
    def _body(
        label: str,
        seed: int,
        graph_digest: str,
        data_digest: str,
        mean_model: str | None,
        data_transformation: str | None,
        prior_mean: Sequence[float],
        prior_sd: Sequence[float],
        map_point: Sequence[float],
        log_likelihood_at_map: float,
        converged: bool,
    ) -> dict[str, object]:
        """Return the plain fields that the run digest covers.

        Args:
            label: Report label.
            seed: Root seed.
            graph_digest: Digest of the graph record.
            data_digest: Digest of the data.
            mean_model: Mean model identifier or ``None``.
            data_transformation: Transformation identifier or ``None``.
            prior_mean: Prior mean.
            prior_sd: Prior standard deviations.
            map_point: MAP.
            log_likelihood_at_map: Log-density at the MAP.
            converged: Solver flag.

        Returns:
            The mapping without header and digest.

        References:
            [EQ-MEAS-SRC-023]. No mathematical equation is evaluated.

        """
        return {
            "label": label,
            "seed": seed,
            "graph_digest": graph_digest,
            "data_digest": data_digest,
            "mean_model": mean_model,
            "data_transformation": data_transformation,
            "prior_mean": [float(v) for v in prior_mean],
            "prior_sd": [float(v) for v in prior_sd],
            "map": [float(v) for v in map_point],
            "log_likelihood_at_map": float(log_likelihood_at_map),
            "converged": bool(converged),
        }

    @staticmethod
    @_equation("EQ-MEAS-OBS-005")
    @_equation("EQ-MEAS-SRC-023")
    def _digest(body: Mapping[str, object]) -> str:
        """Return the digest of the headed body.

        Args:
            body: Output of :meth:`_body`.

        Returns:
            ``"sha256:<hex>"`` of the canonical JSON with kind and version.

        References:
            [EQ-MEAS-SRC-023], [EQ-MEAS-OBS-005]. No mathematical equation is
            evaluated.

        """
        return sha256_digest(
            canonical_json(
                {"kind": _KIND, "schema_version": RECORD_SCHEMA_VERSION, **body}
            )
        )

    @classmethod
    @_equation("EQ-MEAS-SRC-023")
    def create(
        cls,
        *,
        label: str,
        seed: int,
        graph_digest: str,
        data_digest: str,
        mean_model: str | None,
        data_transformation: str | None,
        prior_mean: Sequence[float],
        prior_sd: Sequence[float],
        map_point: Sequence[float],
        log_likelihood_at_map: float,
        converged: bool,
    ) -> SourceInverseRun:
        """Build the record and its digest.

        Args:
            label: Report label.
            seed: Root seed.
            graph_digest: Digest of the graph record.
            data_digest: Digest of the data.
            mean_model: Mean model identifier or ``None``.
            data_transformation: Transformation identifier or ``None``.
            prior_mean: Prior mean.
            prior_sd: Prior standard deviations.
            map_point: MAP.
            log_likelihood_at_map: Log-density at the MAP.
            converged: Solver flag.

        Returns:
            The record.

        References:
            [EQ-MEAS-SRC-023]. No mathematical equation is evaluated.

        """
        body = cls._body(
            label,
            seed,
            graph_digest,
            data_digest,
            mean_model,
            data_transformation,
            prior_mean,
            prior_sd,
            map_point,
            log_likelihood_at_map,
            converged,
        )
        return cls(
            label,
            seed,
            graph_digest,
            data_digest,
            mean_model,
            data_transformation,
            tuple(float(v) for v in prior_mean),
            tuple(float(v) for v in prior_sd),
            tuple(float(v) for v in map_point),
            float(log_likelihood_at_map),
            bool(converged),
            cls._digest(body),
        )

    @_equation("EQ-MEAS-SRC-023")
    def to_dict(self) -> dict[str, object]:
        """Return the JSON-compatible record with its header.

        Returns:
            Kind, schema version, the fields and the run digest.

        References:
            [EQ-MEAS-SRC-023]. No mathematical equation is evaluated.

        """
        body = self._body(
            self.label,
            self.seed,
            self.graph_digest,
            self.data_digest,
            self.mean_model,
            self.data_transformation,
            self.prior_mean,
            self.prior_sd,
            self.map_point,
            self.log_likelihood_at_map,
            self.converged,
        )
        return {
            "kind": _KIND,
            "schema_version": RECORD_SCHEMA_VERSION,
            **body,
            "run_digest": self.run_digest,
        }

    @_equation("EQ-MEAS-OBS-005")
    @_equation("EQ-MEAS-SRC-023")
    def canonical_json(self) -> str:
        """Return the canonical JSON text of the record.

        Returns:
            Text with sorted keys and no whitespace.

        References:
            [EQ-MEAS-SRC-023], [EQ-MEAS-OBS-005]. No mathematical equation is
            evaluated.

        """
        return canonical_json(self.to_dict())

    @classmethod
    @_equation("EQ-MEAS-SRC-023")
    def from_dict(cls, data: Mapping[str, object]) -> SourceInverseRun:
        """Read a record and verify its digest against the content.

        Args:
            data: Mapping as produced by :meth:`to_dict`.

        Returns:
            The record.

        Raises:
            ValueError: If the kind or the schema version is not the one
                this version writes, a field is unknown or missing, or the
                stored digest differs from the digest recomputed from the
                content.

        References:
            [EQ-MEAS-SRC-023]. No mathematical equation is evaluated.

        """
        if data.get("kind") != _KIND:
            raise ValueError("document is not a SourceInverseRun")
        version = data.get("schema_version")
        if version != RECORD_SCHEMA_VERSION:
            raise ValueError(
                f"unknown SourceInverseRun schema version {version!r}; "
                "no migration is defined"
            )
        extra = set(data) - _FIELDS
        if extra:
            raise ValueError(f"unknown record fields: {sorted(extra)}")
        missing = _FIELDS - set(data)
        if missing:
            raise ValueError(f"missing record fields: {sorted(missing)}")
        run = cls.create(
            label=str(data["label"]),
            seed=int(data["seed"]),  # type: ignore[call-overload]
            graph_digest=str(data["graph_digest"]),
            data_digest=str(data["data_digest"]),
            mean_model=None if data["mean_model"] is None else str(data["mean_model"]),
            data_transformation=(
                None
                if data["data_transformation"] is None
                else str(data["data_transformation"])
            ),
            prior_mean=data["prior_mean"],  # type: ignore[arg-type]
            prior_sd=data["prior_sd"],  # type: ignore[arg-type]
            map_point=data["map"],  # type: ignore[arg-type]
            log_likelihood_at_map=float(data["log_likelihood_at_map"]),  # type: ignore[arg-type]
            converged=bool(data["converged"]),
        )
        if run.run_digest != data["run_digest"]:
            raise ValueError("run digest does not match the content")
        return run

    @classmethod
    @_equation("EQ-MEAS-SRC-023")
    def from_json(cls, text: str) -> SourceInverseRun:
        """Read a record from :meth:`canonical_json` text.

        Args:
            text: JSON text.

        Returns:
            The record.

        Raises:
            ValueError: As :meth:`from_dict`, and if the text is not a JSON
                object.

        References:
            [EQ-MEAS-SRC-023]. No mathematical equation is evaluated.

        """
        document = json.loads(text)
        if not isinstance(document, dict):
            raise ValueError("document is not a SourceInverseRun")
        return cls.from_dict(document)

    @_equation("EQ-MEAS-SRC-014")
    @_equation("EQ-MEAS-SRC-023")
    def matches(self, graph: SourceGraph, data: Sequence[float]) -> bool:
        """Return whether a graph and a data vector are the recorded ones.

        Args:
            graph: Candidate source graph.
            data: Candidate recorded values.

        Returns:
            ``True`` if both digests equal the stored ones.

        References:
            [EQ-MEAS-SRC-023], [EQ-MEAS-SRC-014]. No mathematical equation is
            evaluated.

        """
        return (
            SourceGraphRecord.from_graph(graph).graph_digest == self.graph_digest
            and _data_digest(data) == self.data_digest
        )


@dataclass(frozen=True)
class SourceInverseProblem:
    """The pieces of an inverse study built from a source likelihood.

    Attributes:
        likelihood: The source likelihood.
        graph: Its source graph.
        forward: The forward model ``G = m``.
        noise: The dense covariance factor of ``Sigma``.
        problem: The :class:`~uncertis.inverse.NonlinearBayesProblem`.
        data: The recorded data ``y``.
        gaussian_data: The data in the Gaussian scale, ``T(y)``.
        log_jacobian: The constant ``ln |det dT/dy|`` (zero without ``T``).
        prior_mean: Prior mean.
        prior_sd: Prior standard deviations.
        mean_model_id: Identifier text of the mean model, or ``None``.
        data_transformation_id: Identifier text of ``T``, or ``None``.

    References:
        [EQ-MEAS-SRC-022]. No mathematical equation is evaluated.

    """

    likelihood: SourceLikelihood
    graph: SourceGraph
    forward: SourceForwardModel
    noise: DenseCovariance
    problem: NonlinearBayesProblem
    data: tuple[float, ...]
    gaussian_data: tuple[float, ...]
    log_jacobian: float
    prior_mean: tuple[float, ...]
    prior_sd: tuple[float, ...]
    mean_model_id: str | None
    data_transformation_id: str | None

    @_equation("EQ-MEAS-SRC-022")
    def study(
        self, *, seed: int = 0, label: str = "Source graph inverse study"
    ) -> InverseStudy:
        """Return an :class:`InverseStudy` of the problem.

        Args:
            seed: Root seed of the study.
            label: Report label.

        Returns:
            The study.

        References:
            [EQ-MEAS-SRC-022]. No mathematical equation is evaluated.

        """
        return InverseStudy(self.problem, seed=seed, label=label)

    @_equation("EQ-MEAS-SRC-022")
    def whitened(self, theta: Sequence[float]) -> Vector:
        """Return the prior-whitened coordinates ``z = (theta - mean) / sd``.

        Args:
            theta: Parameters.

        Returns:
            ``z``.

        References:
            [EQ-MEAS-SRC-022]. The inverse of ``x = mu + P z`` with ``P``
            diagonal.

        """
        return tuple(
            (t - m) / s
            for t, m, s in zip(theta, self.prior_mean, self.prior_sd, strict=True)
        )

    @_equation("EQ-MEAS-SRC-012")
    @_equation("EQ-MEAS-SRC-022")
    def log_likelihood(self, theta: Sequence[float]) -> float:
        """Return the normalized log-density of the data at ``theta``.

        Args:
            theta: Parameters.

        Returns:
            The study's whitened half misfit plus its normalizing constant
            plus ``ln |det dT/dy|``; equal to
            :meth:`~uncertis.uq.SourceLikelihood.log_likelihood`.

        References:
            [EQ-MEAS-SRC-022], [EQ-MEAS-SRC-012].

        """
        z = self.whitened(theta)
        return (
            self.problem.log_likelihood(z)
            + self.problem.log_likelihood_constant
            + self.log_jacobian
        )

    @_equation("EQ-MEAS-SRC-014")
    @_equation("EQ-MEAS-SRC-023")
    def run(
        self, *, seed: int = 0, label: str = "Source graph inverse study"
    ) -> SourceInverseRun:
        """Run the maximum a posteriori stage and record it.

        Args:
            seed: Root seed of the study.
            label: Report label.

        Returns:
            The :class:`SourceInverseRun` with the graph digest, the data
            digest, the prior, the MAP and its own digest.

        References:
            [EQ-MEAS-SRC-023], [EQ-MEAS-SRC-014].

        """
        study = self.study(seed=seed, label=label)
        estimate = study.map().result
        point = tuple(float(v) for v in estimate.physical)
        return SourceInverseRun.create(
            label=label,
            seed=seed,
            graph_digest=SourceGraphRecord.from_graph(self.graph).graph_digest,
            data_digest=_data_digest(self.data),
            mean_model=self.mean_model_id,
            data_transformation=self.data_transformation_id,
            prior_mean=self.prior_mean,
            prior_sd=self.prior_sd,
            map_point=point,
            log_likelihood_at_map=self.log_likelihood(point),
            converged=bool(estimate.converged),
        )


@_equation("EQ-MEAS-SRC-012")
@_equation("EQ-MEAS-SRC-022")
@_source("REF-KAIPIO-SOMERSALO-2007", where=None, relation="background")
@_scientific_method(
    "uncertis.source_inverse_problem", operation="inverse.source.build_inverse_problem"
)
def source_inverse_problem(
    likelihood: SourceLikelihood,
    graph: SourceGraph,
    data: Sequence[float],
    *,
    prior_mean: Sequence[float],
    prior_sd: Sequence[float],
    mean_model_id: str | None = None,
    data_transformation_id: str | None = None,
) -> SourceInverseProblem:
    """Turn a source likelihood into the problem ``InverseStudy`` expects.

    The prior is independent Gaussian, ``theta_i ~ N(mean_i, sd_i^2)``.

    Args:
        likelihood: The source likelihood (mean model, optional change of
            variables of the data).
        graph: The graph the likelihood was built from; its covariance must
            be the likelihood's covariance and its digest is recorded.
        data: Recorded values ``y``, one per observation.
        prior_mean: Prior mean of ``theta``.
        prior_sd: Prior standard deviations, positive.
        mean_model_id: Optional identifier text of the mean model.
        data_transformation_id: Optional identifier text of the data change
            of variables.

    Returns:
        The :class:`SourceInverseProblem`.

    Raises:
        ValueError: If the graph is not the likelihood's graph, a length
            disagrees or the prior is invalid.

    References:
        [EQ-MEAS-SRC-022], [EQ-MEAS-SRC-012], [REF-KAIPIO-SOMERSALO-2007].

    """
    if graph.covariance() != likelihood.noise_matrix():
        raise ValueError("the graph's covariance is not the likelihood's covariance")
    mean = as_vector(prior_mean, name="prior_mean")
    sd = as_vector(prior_sd, name="prior_sd")
    n = len(mean)
    if n < 1 or len(sd) != n or any(s <= 0.0 for s in sd):
        raise ValueError("prior_sd must be positive with the length of prior_mean")
    y = as_vector(data, name="data")
    if len(y) != likelihood.size:
        raise ValueError(f"data needs {likelihood.size} values, got {len(y)}")
    forward = SourceForwardModel(likelihood, n)
    # T(y) = residual + mean at any parameter value; the Jacobian term of T is
    # independent of theta, so it is the gap between the full log-density and
    # the Gaussian part at one parameter value, here the prior mean.
    resid = likelihood.residual(mean, y)
    gaussian = tuple(r + m for r, m in zip(resid, likelihood.mean(mean), strict=True))
    noise = DenseCovariance(likelihood.noise_matrix())
    prior_factor = DenseOperator(
        tuple(tuple(sd[i] if i == j else 0.0 for j in range(n)) for i in range(n))
    )
    problem = NonlinearBayesProblem(
        forward, gaussian, noise=noise, prior_factor=prior_factor, prior_mean=mean
    )
    gaussian_part = problem.log_likelihood(tuple(0.0 for _ in range(n))) + (
        problem.log_likelihood_constant
    )
    log_jacobian = likelihood.log_likelihood(mean, y) - gaussian_part
    return SourceInverseProblem(
        likelihood,
        graph,
        forward,
        noise,
        problem,
        y,
        gaussian,
        log_jacobian,
        mean,
        sd,
        mean_model_id,
        data_transformation_id,
    )
