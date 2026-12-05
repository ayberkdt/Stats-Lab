# ADR-0213: Likelihood from a source graph, transformation registry and graph records

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`uq.SourceGraph` gives the covariance of observations that share scoped
sources, and `workflow.LikelihoodAdapter` gives one Jacobian and one
covariance to the inverse study and the measurement-aware design, but only
for a `MeasurementChain`. Work package 01 of the measurement roadmap still
lacked a likelihood built from the source graph, a registry of named
transformations that a stored record can refer to without executable text,
and a verified, hashed record of a source graph.

## Decision

1. **Three modules in `uq` (layer 2)**, standard library only, so that
   `inverse`, `measurement.design`, `measurement` and `workflow` can import them without
   breaking the layer map of `tests/test_architecture.py`:
   - `uq.sources.likelihood.SourceLikelihood`: `y ~ N(m(theta), Sigma)` with
     `Sigma = A Sigma_s A^T` of the graph, log-likelihood, gradient
     `J^T Sigma^-1 r`, information `J^T Sigma^-1 J`, and an optional square
     change of variables of the data with its `ln |det dT/dy|`
     [EQ-MEAS-SRC-012]. A singular covariance and a non-normal source are
     refused.
   - `uq.sources.transformations`: `Transformation`, `TransformationRegistry`
     and `default_transformations` (identity, log, exp, sqrt, reciprocal,
     logit, decibel power, polar to Cartesian), each with its Jacobian;
     duplicate and unknown identifiers are refused and a version is never
     replaced [EQ-MEAS-SRC-013].
   - `uq.sources.records.SourceGraphRecord`: canonical JSON, one SHA-256
     digest per node and one for the graph, digests verified on reading
     [EQ-MEAS-SRC-014].
2. **Derived here.** The Gaussian formulas follow from [EQ-MEAS-SRC-001] and
   the textbook density; the built-in derivatives are textbook calculus. No
   external source was read for them; each is checked by an independent
   route in the tests.
3. **No executable deserialization.** A record names transformation
   identifiers; the registry that reads it must already hold them.

## Consequences

- `workflow.LikelihoodAdapter` is not changed. A wrapper that turns a
  `SourceLikelihood` into a `ChainInverseProblem`, a design side for a
  covariance that depends on the parameters, and the optional-dependency
  paths remain open in work package 01.
- The degrees of freedom of a source are not used and no Student-t marginal
  is provided.
- The registry is an instance, not global state; the built-in catalogue is
  rebuilt by `default_transformations`.

## Verification evidence

`tests/test_uq_source_likelihood.py`; no roadmap fixture states a number for
these objects, so no `FX-` identifier is used:

- Log-likelihood of a four-observation graph (two references, two runs,
  campaign and repeatability sources) at `theta = (2, 0.7)`:
  1.1186034394721456, equal to the dense Gauss-Jordan evaluation of the
  hand-assembled covariance (relative difference 0, tolerance 1e-12);
  `ln det Sigma` = -9.693398846095718 equal to the elimination value at 1e-12.
- Gradient (-0.7001753921, 0.3689978902) against central differences,
  absolute differences 4.0e-11 and 1.1e-10; information
  `[[5.1826, -2.6981], [-2.6981, 19.6617]]` equal to a dense product at 1e-12,
  and the negative Hessian of a linear mean equal to it.
- Lognormal density with the `log` change of variables equal to the dense
  normal density minus `sum ln y` at 1e-12; the polar change adds `ln r`.
- Score over 6000 seeded draws: means 0.0366 and -0.0729 (1.2 and 1.3
  standard errors from zero), variances 4.993 and 19.720 against the
  information 5.183 and 19.662 (2.0 and 0.16 Monte Carlo standard errors).
- Registry: every built-in Jacobian within 2e-10 (relative) of central
  differences; the polar determinant equals `r`; duplicate, unknown and
  out-of-domain inputs are refused; the fingerprint changes with the
  catalogue.
- Record: dictionary and JSON round trips exact (equal description,
  covariance and content hash); the graph digest changes for an edit of each
  of the four sources and four observations, a scope key and the observation
  order, and exactly one node digest changes per node edit; a stale digest, an
  unknown version, kind or field is refused.
