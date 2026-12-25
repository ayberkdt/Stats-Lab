"""Hold-out prediction and noise-parameter coverage through the chain adapter.

Experimental.

Two checks of an observation chain that reuse the adapters of
:mod:`uncertis.workflow.likelihood_adapter`:

- :func:`chain_holdout` fits the parameters of a chain on one run (the MAP and
  the Laplace covariance of :class:`~uncertis.workflow.InverseStudy`) and
  predicts a second run, reporting the standardized prediction errors
  ``z_k = (y_k - yhat_k) / sqrt(S_kk)`` with the predictive covariance
  ``S = Gamma + J C J'`` and the Mahalanobis statistic of the whole run
  [EQ-MEAS-INST-013];
- :func:`noise_parameter_coverage` repeats the fit of the parameters together
  with the noise parameters (:class:`~uncertis.workflow.NoiseInferenceProblem`)
  on seeded synthetic records and reports the share of intervals that hold
  the true value with its Monte Carlo standard error [EQ-MEAS-INST-014].

A chain with a play operator of declared path
(:class:`~uncertis.measurement.KnownPathPlayStage`) passes through the adapter
because, for a fixed path and a fixed half-width, the latent map is smooth in
the parameters of the stages after it.

Common pitfalls:
    - The standardized errors of one run are marginally standard normal but
      correlated through the shared parameters, so their number does not
      measure independent evidence; use the Mahalanobis statistic for the
      run as a whole.
    - The hold-out run needs its own builder when a stage carries per-sample
      inputs (a temperature series): pass ``build_holdout``.
    - Wald intervals of a standard deviation have a coverage below nominal
      for short records; the study reports the share, it does not correct it.

Guide: docs/foundations/measurement-and-calibration.md

References:
    [REF-KAIPIO-SOMERSALO-2007], [REF-JCGM-GUM-6-2020].

"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.core._checks import seeded_generator
from uncertis.numerics.linalg import Matrix, Vector, as_vector, cholesky, cholesky_solve
from uncertis.stats.inference.testing.sampling_distributions import chi_square_sf
from uncertis.workflow.chain_inverse import ChainBuilder
from uncertis.workflow.likelihood_adapter import (
    LikelihoodAdapter,
    NoiseInferenceProblem,
)

__all__ = [
    "ChainHoldout",
    "NoiseParameterCoverage",
    "chain_holdout",
    "noise_parameter_coverage",
]


@dataclass(frozen=True)
class ChainHoldout:
    """Prediction of a second run from parameters fitted on a first run.

    Attributes:
        theta: MAP of the parameters on the fitting run.
        theta_covariance: Laplace covariance ``C`` of the fit.
        prediction: ``yhat = G2(theta)``, the latent prediction of run two.
        residuals: ``y - yhat``.
        predictive_sd: ``sqrt(S_kk)`` with ``S = Gamma + J C J'``.
        standardized: ``(y_k - yhat_k) / sqrt(S_kk)``.
        mahalanobis: ``r' S^-1 r`` of the whole run.
        degrees_of_freedom: The record length ``m``.
        p_value: Upper tail of the chi-square law with ``m`` degrees of freedom
            at the Mahalanobis statistic.
        converged: Whether the MAP of the fit converged.

    References:
        [EQ-MEAS-INST-013].

    """

    theta: Vector
    theta_covariance: Matrix
    prediction: Vector
    residuals: Vector
    predictive_sd: Vector
    standardized: Vector
    mahalanobis: float
    degrees_of_freedom: int
    p_value: float
    converged: bool


@_equation("EQ-INV-LAPX-003")
@_equation("EQ-MEAS-INST-013")
@_equation("EQ-WF-CHAININV-002")
@_scientific_method(
    "uncertis.chain_holdout", operation="measurement.instrument.holdout_validation"
)
def chain_holdout(
    build: ChainBuilder,
    q_fit: Sequence[float],
    data_fit: Sequence[float],
    q_holdout: Sequence[float],
    data_holdout: Sequence[float],
    *,
    prior_mean: Sequence[float],
    prior_sd: Sequence[float],
    dt: float = 1.0,
    step: float = 1e-6,
    seed: int = 0,
    build_holdout: ChainBuilder | None = None,
) -> ChainHoldout:
    """Fit a chain on one run and report the prediction errors of another.

    Args:
        build: Function from ``theta`` to the chain of the fitting run:
            smooth deterministic stages (a play of declared path is allowed)
            and a white or cross-channel Gaussian noise stage last.
        q_fit: Quantities of the fitting run.
        data_fit: Recorded values of the fitting run.
        q_holdout: Quantities of the hold-out run.
        data_holdout: Recorded values of the hold-out run.
        prior_mean: Prior mean of ``theta``.
        prior_sd: Positive prior standard deviations.
        dt: Sampling interval of both runs.
        step: Relative finite-difference step of the Jacobians.
        seed: Seed of the study.
        build_holdout: Builder of the hold-out run when it differs from
            ``build`` (per-sample inputs); defaults to ``build``.

    Returns:
        The :class:`ChainHoldout`.

    Raises:
        ValueError: If a length disagrees or the chain is refused by the
            adapter.

    References:
        [EQ-MEAS-INST-013], [EQ-WF-CHAININV-002], [EQ-INV-LAPX-003].

    """
    fit = LikelihoodAdapter(
        build, q_fit, prior_mean=prior_mean, prior_sd=prior_sd, dt=dt, step=step
    )
    builder2 = build if build_holdout is None else build_holdout
    hold = LikelihoodAdapter(
        builder2, q_holdout, prior_mean=prior_mean, prior_sd=prior_sd, dt=dt, step=step
    )
    y2 = as_vector(data_holdout, name="data_holdout")
    if len(y2) != len(as_vector(q_holdout, name="q_holdout")):
        raise ValueError("data_holdout and q_holdout must have the same length")
    study = fit.inverse_problem(data_fit).study(seed=seed)
    study.map()
    study.laplace(threshold=1e-10)
    estimate = study.latest("map").result
    theta = tuple(estimate.physical)
    cov = fit.laplace_covariance(study)
    jac = hold.jacobian(theta)
    gamma = hold.noise_matrix
    m, n = len(y2), len(theta)
    pred = tuple(builder2(theta).predict_latent(q_holdout, dt))
    s = [
        [
            gamma[k][ell]
            + math.fsum(
                jac[k][i] * cov[i][j] * jac[ell][j] for i in range(n) for j in range(n)
            )
            for ell in range(m)
        ]
        for k in range(m)
    ]
    resid = tuple(a - b for a, b in zip(y2, pred, strict=True))
    sd = tuple(math.sqrt(s[k][k]) for k in range(m))
    factor = cholesky(tuple(tuple(r) for r in s))
    solved = cholesky_solve(factor, resid)
    stat = math.fsum(a * b for a, b in zip(resid, solved, strict=True))
    return ChainHoldout(
        theta,
        cov,
        pred,
        resid,
        sd,
        tuple(r / d for r, d in zip(resid, sd, strict=True)),
        stat,
        m,
        chi_square_sf(stat, m),
        bool(estimate.converged),
    )


@dataclass(frozen=True)
class NoiseParameterCoverage:
    """Coverage of the Laplace intervals of parameters and noise parameters.

    Attributes:
        level: Nominal content.
        replications: Number of synthetic records ``R``.
        seed: Root seed.
        truth: The true parameters.
        coverage: Share of intervals that hold the truth, per parameter.
        mcse: ``sqrt(c (1 - c) / R)`` per parameter.
        nominal_mcse: ``sqrt(level (1 - level) / R)``.
        mean_width: Mean interval width per parameter.
        unconverged: Replications whose MAP did not converge.

    References:
        [EQ-MEAS-INST-014].

    """

    level: float
    replications: int
    seed: int
    truth: Vector
    coverage: Vector
    mcse: Vector
    nominal_mcse: float
    mean_width: Vector
    unconverged: int


@_equation("EQ-MEAS-INST-014")
@_equation("EQ-WF-CHAININV-003")
@_equation("EQ-WF-CHAININV-004")
@_scientific_method(
    "uncertis.noise_parameter_coverage",
    operation="measurement.instrument.interval_coverage_check",
)
def noise_parameter_coverage(
    build: ChainBuilder,
    q: Sequence[float],
    *,
    truth: Sequence[float],
    prior_mean: Sequence[float],
    prior_sd: Sequence[float],
    replications: int,
    level: float = 0.9,
    seed: int = 0,
    dt: float = 1.0,
    step: float = 1e-6,
) -> NoiseParameterCoverage:
    """Measure the coverage of Laplace intervals of the noise parameters.

    Each replication simulates a record with the chain built at ``truth`` and
    a private generator, finds the MAP of the parameters and the noise
    parameters together (:class:`NoiseInferenceProblem`) and checks whether
    each true value lies in ``MAP +- z sd``.

    Args:
        build: Function from ``theta`` (physical and noise parameters) to a
            chain with a white or cross-channel Gaussian noise stage last.
        q: Quantities of the record.
        truth: True parameters.
        prior_mean: Prior mean (also the start of the MAP).
        prior_sd: Positive prior standard deviations.
        replications: Number of records, at least 2.
        level: Nominal content in ``(0, 1)``.
        seed: Root seed.
        dt: Sampling interval.
        step: Relative step of the Jacobian.

    Returns:
        The :class:`NoiseParameterCoverage`.

    Raises:
        ValueError: If a count, a level or a length is invalid.

    References:
        [EQ-MEAS-INST-014], [EQ-WF-CHAININV-003], [EQ-WF-CHAININV-004].

    """
    if replications < 2:
        raise ValueError("replications must be at least 2")
    if not 0.0 < level < 1.0:
        raise ValueError("level must be in (0, 1)")
    theta_true = as_vector(truth, name="truth")
    n = len(theta_true)
    if len(as_vector(prior_mean, name="prior_mean")) != n:
        raise ValueError("truth and prior_mean must have the same length")
    master = seeded_generator(seed)
    hits = [0] * n
    widths = [0.0] * n
    unconverged = 0
    for _ in range(replications):
        draw = random.Random(master.getrandbits(64))
        data = tuple(build(theta_true).simulate(q, dt, draw).output)
        problem = NoiseInferenceProblem(
            build, q, data, prior_mean=prior_mean, prior_sd=prior_sd, dt=dt, step=step
        )
        estimate = problem.map()
        if not estimate.converged:
            unconverged += 1
        for i, (lo, hi) in enumerate(estimate.intervals(level)):
            widths[i] += hi - lo
            if lo <= theta_true[i] <= hi:
                hits[i] += 1
    coverage = tuple(h / replications for h in hits)
    return NoiseParameterCoverage(
        level,
        replications,
        seed,
        theta_true,
        coverage,
        tuple(math.sqrt(c * (1.0 - c) / replications) for c in coverage),
        math.sqrt(level * (1.0 - level) / replications),
        tuple(w / replications for w in widths),
        unconverged,
    )
