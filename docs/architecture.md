# Architecture

## Domain layout

The packages are grouped by domain (ADR-0452). A domain is a top-level
package; the areas inside it are its subpackages, and each area carries one
stability label in `core.stability.PACKAGE_STABILITY`:

| Domain | Areas |
|---|---|
| `core` | validation, protocols, random streams, records, stability labels |
| `numerics` | special functions and quadrature (root); `numerics.linalg`, `numerics.optimize` with `numerics.optimize.polynomial`, `numerics.transforms`, `numerics.verified`, `numerics.tensor`, `numerics.approximation`, `numerics.pde`, `numerics.geometry`, `numerics.lie`, `numerics.spectral`, `numerics.matrix_equations`, `numerics.integral_equations`, `numerics.sets`, `numerics.topology`, `numerics.fractional` |
| `dynamics` | long-time behaviour, orbits, bifurcations, manifolds, stability proofs (root); `dynamics.geometric`, `dynamics.control`, `dynamics.stochastic`, `dynamics.operators`, `dynamics.reduction`, `dynamics.reachability`, `dynamics.symmetry` |
| `stats` | `probability`, `distributions`, `descriptive`, `multivariate`, `processes`, `information`, `directional`, `inference`, `timeseries`, `causal`, `conformal`, `generative` |
| `uq` | vocabulary, budgets and verification (root); `modeling`, `sampling`, `monte_carlo`, `propagation`, `sensitivity`, `surrogates`, `validation` |
| `inverse` | calibration and identification (root); `inverse.filtering`, `inverse.assimilation` |
| `measurement` | physical measurement (root); `measurement.design` |
| `engineering` | `reliability`, `systems`, `risk`, `cost`, `aerospace` |
| `workflow`, `methodlab`, `visualization` | orchestration, method development, figures |

`stats` and `engineering` are namespaces: their `__init__` holds a docstring
and no names. Large areas are split further by topic (for example
`measurement.signal`, `stats.inference.mcmc`, `numerics.optimize.manifold`);
those subpackages share the label and layer of their area, and the area
package still re-exports every public name: `hamiltonian_monte_carlo` lives in
`stats.inference.mcmc.hamiltonian` and is imported as
`from uncertis.stats.inference import hamiltonian_monte_carlo`. The old flat module
paths of 0.27 no longer resolve (ADR-0464).

## Dependency direction

The repository is a directed acyclic package graph organized in numbered
layers. A module may import modules in its own or a lower layer, never a
higher one; `tests/test_architecture.py` enforces the map below and rejects
cycles.

| Layer | Packages | Role |
|---|---|---|
| 0 | `core`, `numerics`, `numerics.linalg`, `numerics.transforms`, `numerics.verified`, `numerics.tensor`, `numerics.approximation`, `numerics.pde`, `numerics.geometry`, `numerics.lie`, `numerics.spectral`, `numerics.matrix_equations`, `numerics.integral_equations`, `numerics.sets`, `numerics.topology`, `numerics.fractional` | validation, protocols, random streams, quadrature, dense linear algebra, discrete Fourier transforms, results with proved error bounds, tensor trains, functions as series and boundary value problems, goal-oriented finite elements, tensor calculus on manifolds, Lie algebras and groups, matrix and integral equations, convex sets with proved bounds, parts and holes of sets, equations with memory |
| 1 | `stats.probability`, `stats.descriptive`, `stats.distributions`, `numerics.optimize`, `numerics.optimize.polynomial`, `dynamics`, `dynamics.geometric`, `uq.sampling` | probability rules, descriptive and order statistics, distribution families, solvers, polynomial programs with certificates, nonlinear dynamics, structure-preserving integration, space-filling designs |
| 2 | `stats.inference`, `stats.multivariate`, `uq`, `stats.processes`, `stats.information`, `stats.directional`, `dynamics.control`, `dynamics.stochastic`, `dynamics.operators`, `dynamics.reduction`, `dynamics.reachability`, `dynamics.symmetry` | optimal control; systems driven by noise; linear operators of nonlinear systems; models with few states; states that a system can reach; what a system conserves; laws of directions, rotations and poses; estimation, regression, survival, Bayesian computation, multivariate laws, stochastic processes, information measures, UQ vocabulary and verification |
| 3 | `uq.monte_carlo`, `uq.modeling`, `stats.causal`, `stats.generative` | estimators and work accounting; **the central `ProbabilisticModel`**; causal graphs and effect estimation; normalizing flows and energy-based models |
| 4 | `uq.propagation`, `inverse` | forward propagation; calibration (with model discrepancy) and posterior prediction |
| 5 | `engineering.reliability`, `uq.sensitivity`, `uq.surrogates`, `uq.validation`, `measurement`, `measurement.design` | failure probability, sensitivity indices, emulators, validation evidence, physical measurement, experimental design |
| 6 | `engineering.risk`, `engineering.systems`, `engineering.cost`, `inverse.filtering`, `inverse.assimilation`, `stats.conformal` | risk measures, extremes, and decision analysis; exact system reliability on BDDs; life-cycle cost, cost-risk and schedule-risk analysis; sequential state estimation; conformal prediction |
| 7 | `workflow`, `stats.timeseries`, `methodlab`, `engineering.aerospace` | `UQStudy`: every analysis on one model, one seed tree, one report; ARIMA models on the Kalman filter; estimator combinators, certification checks, and pre-specified simulation studies; propulsion and mission models with uncertainty |
| 9 | `visualization` | optional themed figures (Matplotlib) |

```text
   (9)  visualization
         |
   (7)  workflow · stats.timeseries · methodlab · engineering.aerospace
         |
   (6)  engineering.risk · engineering.systems · engineering.cost
        inverse.filtering · inverse.assimilation · stats.conformal
         |
   (5)  engineering.reliability · uq.sensitivity · uq.surrogates
        uq.validation · measurement · measurement.design
         |
   (4)  uq.propagation · inverse
         |
   (3)  uq.modeling (the central model) · uq.monte_carlo · stats.causal
        stats.generative
         |
   (2)  stats.inference · stats.multivariate · uq · stats.processes
        stats.information · stats.directional · dynamics.control
        dynamics.stochastic · dynamics.operators · dynamics.reduction
        dynamics.reachability · dynamics.symmetry
         |
   (1)  stats.probability · stats.descriptive · stats.distributions
        numerics.optimize · numerics.optimize.polynomial · uq.sampling
        dynamics · dynamics.geometric
         |
   (0)  core · numerics · numerics.linalg · numerics.transforms
        numerics.verified · numerics.tensor · numerics.approximation
        numerics.pde · numerics.geometry · numerics.lie · numerics.spectral
        numerics.matrix_equations · numerics.integral_equations
        numerics.sets · numerics.topology · numerics.fractional
```

The diagram lists every package once, on its layer; the arrows mean "may
import from", not "imports from". Layer 8 is unused.

`uncertis.__init__` exposes version metadata only. This keeps domain ownership
visible and avoids a root import hub that could become a cycle.

## The central model

`uq.modeling.ProbabilisticModel` binds three things: a `JointInput` (named
marginals plus a Gaussian copula), a `ForwardModel` mapping named inputs to
named outputs, and the quantities of interest. Every workflow from layer 4
upward accepts it:

| Question | Call |
|---|---|
| What does the output look like? | `uq.propagation.propagate(model, n, design=...)` |
| Which inputs matter? | `uq.sensitivity.sobol_analysis`, `uq.sensitivity.morris_screening` |
| How likely is failure? | `engineering.reliability.form_hlrf`, `sorm`, `subset_simulation`, `compare_reliability_methods` |
| What is the loss at risk? | `engineering.risk.assess_risk` |
| What do the data say about the inputs? | `inverse.CalibrationProblem(model, experiments, noise)` |
| What will we observe next? | `inverse.predict(problem, posterior, ...)` |
| Can a cheap emulator stand in? | `uq.surrogates.fit_polynomial_chaos`, `fit_gaussian_process_to_model` |
| All of the above, reproducibly? | `workflow.UQStudy(model, seed=...)` |

The Nataf transformation inside `JointInput` is the single bridge between
physical inputs, latent normals, independent standard normals (used by FORM,
SORM, subset simulation, MCMC), and unit-hypercube designs (used by Monte
Carlo, LHS, Halton, Sobol). See ADR-0014 and
[the central-model guide](foundations/probabilistic-modeling.md).

## Layer responsibilities

| Layer | Owns | Must not own |
|---|---|---|
| `core` | Validation, structural protocols, SplitMix64 random streams | Domain distributions or estimators |
| `numerics` | Deterministic quadrature and numerical diagnostics | Probability models |
| `numerics.linalg` | Dense Cholesky, triangular, LU, Jacobi eigen, log-determinants; the dense-backend boundary | Statistical meaning |
| `numerics.optimize` | BFGS, Nelder-Mead, Levenberg-Marquardt, Brent, finite differences | Likelihoods or limit states |
| `numerics.transforms` | Discrete Fourier transforms of any length, the real transform, plans and the optional NumPy backend; convolution and correlation of finite sequences; circulant and Toeplitz operators and a circulant covariance | Windows, spectral densities, units of frequency, Toeplitz solves, state-space covariances |
| `uq.sampling` | MC, Latin hypercube, Halton, Sobol designs on the unit cube | Marginal transformations |
| `stats.probability` | Sets, counting, probability rules, random-variable algebra | Inference or plotting |
| `stats.descriptive` | Descriptive, order, and rank statistics | Distribution implementations |
| `stats.distributions` | Distribution objects, special functions, sampling | Rendering |
| `stats.inference` | Estimation, tests, regression and GLMs, smoothing and additive models, multivariate analysis and clustering, survival, EM and mixtures, hierarchical models, MCMC/HMC/NUTS, ADVI, Laplace | Forward-model semantics |
| `stats.multivariate` | Vector-valued distributions | Inference workflows |
| `uq` | QoI and forward-model contracts, numerical verification, uncertainty budgets (including the Monte Carlo budgets `monte_carlo_budget` and `adaptive_monte_carlo_budget`, ADR-0133) | The general estimators and variance reduction of `uq.monte_carlo`, reliability, inference |
| `stats.processes` | Markov chains, Poisson processes, SDEs, random fields | Filtering or inference |
| `stats.information` | Entropy, divergences, mutual information and their estimators, optimal transport, Fisher information geometry | Hypothesis tests |
| `stats.directional` | Laws of directions, rotations and poses with their reference measures, products of uncertain poses, fusion | The groups themselves (`numerics.lie`), filters (`inverse.filtering`) |
| `uq.monte_carlo` | Sample estimators, variance reduction, work accounting | Forward-model semantics |
| `uq.modeling` | Joint input laws, Nataf, `ProbabilisticModel`, evaluation counting | Analysis methods |
| `stats.causal` | Causal graphs, identification, discrete interventions, IPW/AIPW, E-values | Simulator-based analyses |
| `numerics.verified` | Outward rounded intervals with proved elementary functions, affine forms, zonotopes and Taylor models; linear systems, zeros, minima, integrals, flows and Poincare maps with proved bounds; existence proofs | Estimated errors, probability |
| `numerics.tensor` | Tensor trains, interpolation of tables and functions from few entries, other decompositions, linear systems and differential equations with solutions in train form, densities, models of functions with a proved error | Probability models (`uq.surrogates` and `uq.modeling` hold the adapters), geometric tensors (`numerics.geometry`) |
| `numerics.approximation` | Chebyshev series of functions of one variable, all roots and extrema, boundary value problems | Fits to noisy data (`stats.inference`) |
| `numerics.geometry` | Charts, tensors with upper and lower indices, forms, metrics, connections, curvature, geodesics and transport | Tables with small ranks (`numerics.tensor`), optimization on manifolds (`numerics.optimize`), the geometry of statistical models (`stats.information`) |
| `numerics.lie` | Lie algebras with exact brackets, products of exponentials, rotations and poses, curves, means and Fourier series on rotations | Vector fields and curvature (`numerics.geometry`), integrators on groups (`dynamics.geometric`), laws and filters on groups (`stats`, `inverse`) |
| `numerics.matrix_equations` | Equations of Sylvester, Stein, Lyapunov and Riccati, full and of low rank, with bounds; proved rates of decay | Sums of squares and conic programs (`numerics.optimize`), feedback for small systems with weights (`dynamics.control`) |
| `numerics.spectral` | Triangular form, functions of matrices with their conditions, exponentials of large matrices with a bound, pseudospectra, growth and gains with two bounds | Eigenvalues of data matrices and factorizations (`numerics.linalg`), operators of dynamical systems (`dynamics`) |
| `numerics.integral_equations` | Equations of Fredholm and Volterra, determinants and eigenvalues of kernels, with a proof for smooth kernels | Equations of the first kind (`inverse.linear`), expansions of random fields (`stats.processes`) |
| `numerics.sets` | Polyhedra, ellipsoids and sums of sets with labels, support functions with proof, intersections, simpler sets around a set | Boxes, affine forms and Taylor models (`numerics.verified`), general linear programs (`numerics.optimize`) |
| `numerics.topology` | Numbers of parts, tunnels and cavities of `{f <= 0}` with proof, features of all level sets, features of points, distance of diagrams | Probabilities of the parts (`uq.propagation`), modes of a sample (`stats.descriptive`), clusters of data |
| `numerics.fractional` | Integrals and derivatives of fractional order, also of samples; the function of Mittag-Leffler; nonlinear systems with memory | Memory as ordinary states (`dynamics.reduction`), general kernels (`numerics.integral_equations`), random processes with memory (`stats.processes`) |
| `numerics.pde` | Meshes with bisection, weak forms, goals with error estimates and adjoint gradients, elliptic equations on boxes with many variables | Flow simulation, time stepping, priors for unknown fields (`inverse`) |
| `numerics.optimize.polynomial` | Sums of squares, moment relaxations, certificates in rational arithmetic, bounds of probabilities from moments | Numerical local optimization |
| `dynamics` | Lyapunov exponents, equilibria, periodic orbits, bifurcations, manifolds, transport, Lyapunov and barrier functions | Particular physical systems (`engineering`), filters (`inverse`) |
| `dynamics.geometric` | Symplectic, variational and Lie group integrators, backward error analysis, normal forms | General integrators (`numerics`) |
| `dynamics.control` | Riccati equations, direct and indirect trajectory optimization, dynamic programming, steering of distributions, structure of nonlinear systems, inputs that keep limits | Missions and vehicles (`engineering.aerospace`) |
| `dynamics.reduction` | Models with few states for large linear systems, with a bound at every frequency and under noise | Models from data (`uq.surrogates`), nonlinear systems |
| `dynamics.reachability` | Reachable, controllable and invariant sets of linear systems, proofs that nonlinear systems avoid a region, states from which a controller can keep limits, least times, tubes for unknown forces | Functions that separate (`dynamics`), feedback (`dynamics.control`) |
| `dynamics.symmetry` | Conserved quantities, symmetries, exact finite models and Hamiltonian brackets of systems with an exact polynomial form | Integration that keeps such quantities (`dynamics.geometric`), models with residuals (`dynamics.operators`), Lie algebras themselves (`numerics.lie`) |
| `dynamics.operators` | Operators of Koopman and generators on chosen functions with residuals, proved relaxation rates and invariant densities, sets that are left rarely, Carleman linearization with a bound | Fits of matrices and sparse models to data (`uq.surrogates`), Markov chains (`stats.processes`) |
| `dynamics.stochastic` | Systems of SDEs, generators on grids, exit times and rates, stability under noise, gradient flows of densities, diffusion equations with noise in space and time | Scalar processes with known laws (`stats.processes`), estimation from data |
| `stats.generative` | Normalizing flows, energy-based models, score matching, Langevin sampling, normalizing-constant diagnostics | Shared networks, derivatives, and optimizers (`numerics`, `numerics.optimize`) |
| `uq.propagation` | Design-based propagation, output distributions, proved bounds of probabilities, quantiles and means | Distribution implementations |
| `inverse` | Observation/noise models, calibration problems, Kennedy-O'Hagan discrepancy, posterior prediction, networks of poses (`inverse.pose_graphs`) | Validation claims |
| `engineering.reliability` | Limit states, FORM/SORM, multiple design points, IS, subset and line sampling, AK-MCS, AK-SS, systems | Generic probability foundations |
| `uq.sensitivity` | Local derivatives, Sobol, Morris, ranking and screening | Input-distribution implementations |
| `uq.surrogates` | PCE and GP emulators and the surrogate forward-model adapter | Analyses on the emulator |
| `uq.validation` | Discrepancy and validation evidence, proper scoring rules, forecast calibration, distribution-shift tests | Parameter inference |
| `measurement.design` | Optimal and Bayesian experimental design | Calibration itself |
| `engineering.risk` | Risk measures, losses, fault/event trees, fragility, extremes, decisions | Reliability algorithms |
| `engineering.systems` | Structure functions on BDDs, cut sets, importance, CCF, component time models, MTTF, phased missions | Sampling-based reliability; nothing in `engineering.risk` imports it |
| `engineering.cost` | Discounting, life-cycle cost models, cost-risk S-curves, schedule-risk networks, joint cost-schedule confidence | Risk measures and decision analysis (`engineering.risk`) |
| `stats.conformal` | Distribution-free prediction intervals and coverage reports | Model fitting |
| `inverse.filtering`, `inverse.assimilation` | State-space models, Kalman/EKF/UKF, particle filter, filters for rotations and poses, inertial navigation, EnKF, 3D-Var | Plotting |
| `workflow` | Orchestration, stage records, reports | New numerical methods |
| `methodlab` | The estimator contract and lineage, construction principles as combinators, certification checks with scoped verdicts, ADEMP simulation studies, candidate selection | Finished domain methods (they live in their domain package); claims of validity beyond the tested scope |
| `stats.timeseries` | ACF/PACF, ARIMA likelihood and forecasts, smoothing | Generic filtering |
| `visualization` | Themed figures and annotations | Mathematical truth or validation rules |

Structural interfaces such as `ContinuousProbabilityLaw` live in
`core.protocols`. Analytic distributions and induced finite laws conform
by structure; neither domain package imports the other. Density, log-density,
survival, quantile, inverse-survival, and hazard are narrow capabilities that a
type implements only when they are mathematically defined and numerically
supported.

The architecture test enforces two things: no import points to a higher
layer, and the module graph has no cycle. It reads absolute `uncertis`
imports. It has no allow-list, so a sibling import inside one layer passes as
long as it stays acyclic; the default is still that siblings do not import
each other, and a decision record should say why when they do.

A scan of the import statements finds these same-layer imports between
packages (importer to imported):

- layer 0: `numerics.verified` imports `numerics` (recorded programs, series,
  Taylor integrator) and `numerics.linalg` (approximate eigenpairs);
- layer 0: `numerics.linalg`, `numerics.transforms` and `numerics` import the
  validation helpers of `core`; `numerics.transforms` imports the operator and
  covariance-factor base classes of `numerics.linalg`, and nothing of
  `numerics.linalg` imports `numerics.transforms`;
- layer 0: `numerics.tensor`, `numerics.approximation`, `numerics.pde`,
  `numerics.geometry`, `numerics.lie`, `numerics.spectral`, `numerics.matrix_equations`,
  `numerics.integral_equations` and `numerics.sets` import `core`, `numerics` (recorded programs, power series) and
  `numerics.linalg`. `numerics.tensor` also imports `numerics.verified` (intervals for proved errors),
  `numerics.pde` imports `numerics.tensor` (equations with many variables), `numerics.matrix_equations`
  imports `numerics.spectral` (triangular forms), `numerics.integral_equations` imports
  `numerics.tensor` (short sums of products) and `numerics.verified`, and `numerics.sets` imports
  `numerics.verified`;
- layer 1: `dynamics` to `numerics.optimize` and `numerics.optimize.polynomial` (Lyapunov
  functions), `dynamics.geometric` to `dynamics`, `numerics.optimize.polynomial` to
  `numerics.optimize` (conic programs);
- layer 2: `dynamics.stochastic` to `dynamics.control` (matrix helpers of the Riccati solver),
  `dynamics.operators` to `dynamics.stochastic` (diffusions);
- layer 1: `stats.distributions` to `numerics.optimize`, `stats.probability` to
  `stats.distributions`, `uq.sampling` to `stats.distributions`, `stats.descriptive` to
  `stats.distributions` and to `numerics.optimize`;
- layer 2: `stats.inference` to `stats.information` and to `stats.multivariate`;
- layer 5: `engineering.reliability` to `uq.surrogates` (the Gaussian-process limit state of
  `active_learning`, `ak_subset` and `population_posterior`, ADR-0041) and
  `measurement.design` to `uq.surrogates` (`measurement.design.bayesian_optimization`, ADR-0125 item 8);
  `uq.surrogates` must therefore never import `engineering.reliability` or `measurement.design`;
- layer 6: `engineering.cost` to `engineering.risk` (listed among the imports of ADR-0143) and
  `engineering.systems` to `engineering.risk` (`from_fault_tree`, ADR-0060; `engineering.risk` never imports
  `engineering.systems`).

ADR-0127 records the `stats.descriptive` to `numerics.optimize` import. The others have no
dedicated record. In particular ADR-0020 states the intent that
`stats.distributions` should not couple to `numerics.optimize`, while
`stats.distributions.maximum_entropy` imports it today.
Cross-cutting code moves down only when it is truly domain-independent.

## Module layout

Within a package, one module holds one coherent concept, and its name says
which (ADR-0073). Modules whose name starts with an underscore are private;
the public names are the ones a package re-exports.

- `stats.distributions` has one module per family, grouped by support in
  subpackages (ADR-0452): `discrete` (`bernoulli`, `binomial`, `categorical`,
  `discrete_uniform`, `geometric`, `hypergeometric`, `negative_binomial`,
  `poisson`), `location_scale` (`cauchy`, `laplace`, `logistic`, `normal`,
  `student_t`), `positive` (`chi_square`, `exponential`, `fisher_f`, `gamma`,
  `lognormal`, `pareto`, `rayleigh`, `weibull`), `bounded` (`beta`, `pert`,
  `triangular`, `truncated_normal`, `uniform`) and `extreme` (`gev`, `gpd`,
  `gumbel`). The composite constructions live one per module in `derived`:
  `Affine` in `affine`, `Mixture` in `mixture`, `Truncated` in `truncated`,
  `empirical` and `maximum_entropy`, with their shared dispatch helpers in the
  private `derived._wrapped` (ADR-0090); supports and parameter constraints in
  `support` and `constraints`; shared numerical kernels in the private
  `_base`, `_continuous`, and `_special`; the automatic-differentiation
  helpers of the log-densities in the private `_autodiff` (ADR-0090).
- `workflow.study` is a subpackage that composes `UQStudy` from one mixin
  per stage domain:

  | Module | Contents |
  |---|---|
  | `_records` | `STAGE_STATUSES`, `StageRecord`, and the stage result records |
  | `_context` | `_StageContext`, `_Accumulators`, shared formatting and validation helpers |
  | `_base` | `_StudyBase` (declared state, streams, budget, stage records) and the `_stage` decorator |
  | `_propagation` | `propagate`, `propagate_until` |
  | `_sensitivity` | `sensitivity`, `shapley`, `screening`, `information_sensitivity` |
  | `_reliability` | `limit_state`, `reliability`, `design_points`, `active_reliability`, `form`, `risk`, `extremes` |
  | `_calibration` | `calibrate`, `calibrate_with_discrepancy`, `predict`, `emulate`, `adopt_posterior` |
  | `_validation` | `verify`, `numerical_uncertainty`, `validate` |
  | `_design` | `design` |
  | `_reporting` | `provenance`, `to_dict`, `to_json`, `save_json`, `report` |
  | `_core` | `UQStudy`: constructor, `from_data`, properties, `latest`, `with_inputs` |

  Every mixin derives from `_StudyBase`, so each one type-checks on its own;
  no mixin imports `_core`.
- `numerics.optimize` has one module per solver family (ADR-0096), grouped
  by problem class (ADR-0452): `unconstrained` (`bfgs` with the strong-Wolfe
  line search, `nelder_mead`, `multistart`, `bounds` with `BoxTransform`,
  `lbfgs`, `trust_region`), `least_squares` (Levenberg-Marquardt and the
  Gauss-Newton covariance, matrix-free variants), `stochastic` (`adam`, `sgd`,
  `variance_reduced`, `sample_average`), `constrained`, `convex` and
  `manifold`; `finite_differences` (gradients, Jacobians, Hessians),
  `root_finding` (Brent) and `results` (the result records) stay at the root,
  with the private `_common` for the callable aliases and value validation
  they share.
- `visualization` names each module after the figures it draws:
  `foundation_plots` (PMFs, CDFs, characteristic functions, finite measures,
  Monte Carlo convergence), `fit_plots`, `reliability_plots`, and so on;
  `theme` holds the shared visual language.

## Dense backend boundary

The `n^3` consumers reach their dense kernels through
`numerics.linalg.DenseBackend` (ADR-0081). The protocol covers Cholesky with an
explicit jitter argument, triangular and SPD solves, log-determinants, SPD
inverses, matrix products, and symmetric eigendecomposition; `factorize`
returns a `CholeskyFactorization` that keeps the backend's native factor for
repeated solves. Every method takes and returns tuples.

| Backend | Selection | Implementation |
|---|---|---|
| `PythonBackend` (`"python"`) | default | the `numerics.linalg.dense` routines; bit-identical results |
| `NumPyBackend` (`"numpy"`) | `set_backend("numpy")` or `with use_backend("numpy"):` | LAPACK Cholesky and `eigh`, BLAS products; NumPy imported on selection only (optional extra `numerics`) |

`stats.multivariate.MultivariateNormal` and `uq.surrogates.gaussian_process` use the
active backend; an object built under a backend keeps that backend's
factorization. The Gaussian-process module keeps its specialized
pure-Python kernels under the reference backend. Other packages call
`numerics.linalg.dense` directly. Selection is process-wide state owned by
`numerics.linalg`; no other package stores or switches it.

## Magnitude of the data

A statistic has a definite behaviour when the unit of its data changes and
when a constant is added to them. The library is held to that behaviour
within stated limits (ADR-0502).

- **Unit.** A routine that forms a sum of squares of its data as given is
  exact in magnitude while the squares are normal doubles, that is for data
  between about `1.5e-154` and `1.3e154`. Outside that range it may raise,
  return `inf`, `nan` or zero, or lose digits. The routines of ADR-0479,
  ADR-0494, ADR-0499 and ADR-0501 scale their data by a power of two first
  and work wherever the result is a double; where it is not, they raise an
  error that names the quantity. `core._dense.euclidean_norm` is the scaled
  norm for new code. A few routines multiply two sums of squares and have a
  narrower range; `docs/research/metamorphic-screen-expected.txt` names
  them.
- **Origin.** A quantity that does not depend on the origin of the data is
  computed from centred data. A loss in proportion to the square of the
  offset over the spread is a defect. A loss in proportion to the offset
  itself, which is the rounding of a mean of the data to a double, is
  accepted and listed in the same file.
- **Check.** `tools/metamorphic_screen.py` calls every public function whose
  arguments it can supply, with the data multiplied and moved by powers of
  two, and with `--expect` compares the functions it reports with that
  file. It is run by hand when a statistic is added or changed; it is not
  part of the test suite.

## Missing and infinite numbers

A number that is missing (`nan`) must not lead to an ordinary answer (ADR-0671, ADR-0673).

- **Data and parameters.** A function refuses them with an error that names the
  argument, also if the call would not use the number. `core._checks` has the shared
  checks: `finite_entries` for nested lists, `known_number` where infinity has a meaning,
  `known_labels` for groups and categories, `integer_at_least` for budgets and
  `seeded_generator` for seeds.
- **Comparisons.** A comparison with `nan` is false. `if not x > 0: raise` refuses it,
  `if x <= 0: raise` does not. `max` and `min` pass over it; `largest_error` does not.
- **Given functions.** Values that decide something are checked. Optimizers and samplers
  report a failure in their status. The derivatives of a value that is not finite are
  `nan`, never zero.
- **Evaluation at a point** may pass the number on. The result then shows it.
- **Check.** `tools/missing_number_screen.py` repeats the calls of the test suite with a
  missing number and compares the calls that still answer with
  `docs/research/missing-number-screen-expected.txt`. It is run by hand before a release
  and when a package is added; it is not part of the test suite.

## Enforcement

`tests/test_architecture.py` builds the module import graph from Python's AST
and rejects both upward imports and cycles. `tests/test_documentation_contract.py`
requires docstrings with references on every definition and resolves every
`EQ-*` and `REF-*` identifier against the registry and bibliography.
`tests/test_athens_coverage.py` keeps the 110-topic curriculum ledger honest.
CI (`.github/workflows/ci.yml`) runs ruff, strict mypy, the test suite, and
every example lab on Python 3.11-3.13. The test step runs
`tools/ci_test_report.py`, which uses the same `unittest` discovery as
`python -m unittest discover -s tests` [REF-PYTHON-UNITTEST] and reports each
failing test as a run annotation, so a failure is readable without the full
log.
