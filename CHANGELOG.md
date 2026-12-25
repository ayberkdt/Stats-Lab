# Changelog

All notable changes are recorded here. Versions follow semantic versioning
while the public API remains pre-1.0 and experimental.

## [Unreleased]

Uncertainty analysis for system design. The methods of earlier releases
answer "what is the distribution of the output"; a design review asks
"which error sources make up the budget, what is the margin and with what
confidence, and how far can the model be trusted". Eight additions state
the results in those terms, and a ninth defines how an algorithm asks for
evaluations of a model it does not own. Each records in its decision record which
sources were opened and which were confirmed bibliographically only, with
the mathematics re-derived.

### Fixed (missing numbers in the older packages, ADR-0673)

- Functions of all packages refuse a number that is missing (`nan`), also as a label of a group,
  as a seed, as a budget, in an option that the call does not use, and as a value of a given
  function. Before, 352 names gave an ordinary answer for it at least once, and 278 functions
  did so for an option that no test sets. The cases that remain are listed with a reason in
  `docs/research/missing-number-screen-expected.txt`.
- The derivatives of a value that is infinite or missing are `nan`. `gradient`, `hessian`,
  `jacobian` and their reverse forms gave zeros for a function that failed, which looks like a
  stationary point.
- Seeds must be integers. `random.Random` also takes a float, and `seed=nan` gave other numbers
  in every run. The random numbers of integer seeds are the same as before.
- `abc_tolerance_study` did not end for a seed that is no integer, and could not be interrupted.
- An infinite number is refused where it made a result look better than it is.
  `TensorSolution.error_bound`, `AdjointSolution.value_error` and `certify_solution` gave an
  error of zero for an infinite smallest singular value, and some searches ended at their start
  as "converged" for an infinite tolerance.
- `metropolis_adjusted_langevin` and `sample_langevin` end with an error if the log-density or its
  gradient is `nan` at a finite point. They rejected the step without a word.
- `minimize_nelder_mead` stops when the simplex shrank beside points without a value.
- `deming_slope` keeps its accuracy for a large ratio of the variances; for `1e300` it gave zero.
- `solve_linear_program`, `NonlinearProblem` and `box_constraint_rows` refuse a lower bound of
  `inf` and an upper bound of `-inf`; they were read as no bound.
- `Polynomial.variable`, `FunctionTrain.total_index`, `Program.jacobian` and `LieAlgebra.constant`
  refuse an index outside of the range; they returned a constant, zero or a column of zeros.
  `PairCopula` refuses arguments outside of `[0, 1]`; it moved them to the ends.
- `tools/missing_number_screen.py` repeats the calls of the test suite with a missing number and
  lists the calls that answer.

### Changed (clean-up)

- Links and names follow the repository, now `ayberkdt/uncertis`.
- 129 private functions that repeated another one are replaced by it, most of them checks of
  arguments, and the three cubature smoothers share their recursion: 3,100 lines less. 23 private
  definitions without a use are removed. No public name changed. A few messages now say "zero and
  one" instead of "0 and 1".

### Changed (bibliography, ADR-0672)

- 1,465 of 1,542 references are confirmed against an external record, before 1,209 of 1,544:
  109 entries got their DOI, 12 their arXiv identifier, and 127 works without either are
  compared with library and index catalogues (`literature/catalogue.json`). The other 77 are
  documentation pages, standards, data sets and a few reports, and stay marked `unchecked`.
- `tools/literature.py refresh` rereads the bibliography after an edit without a network. The
  year of an entry is the year that closes the citation, not that of a reissue or a note.
- Two works had two keys. `REF-RAINFORTH-2018` is now `REF-RAINFORTH-ETAL-2018`, and
  `REF-JOHNSON-KOTZ-BALAKRISHNAN-1995` is `REF-JKB-1995`.

### Added (Lie groups, operators and sets, ADR-0637 to ADR-0671, experimental)

Rotations and poses, linear operators for nonlinear systems, large linear systems, sets with
proofs, and what follows from them. Targets were fixed before the code. Every result says
which kind of statement it is; calls refuse where an assumption is violated. Standard library
only; NumPy is optional. The reports are in `docs/research/groups-and-operators/`, among them
a comparison with simpler methods, also where those are as good.

- `numerics.lie`: Lie algebras with exact structure, the series of Baker, Campbell and
  Hausdorff with a proved rest, `SO3`, `SE3` and further groups, means, curves and Fourier
  series on rotations (ADR-0637, ADR-0638). `stats.directional`: laws of directions, attitudes
  and poses (ADR-0639).
- `inverse.filtering.group_kalman_filter`, particle, unscented and smoothing variants, and
  inertial navigation (ADR-0640). `inverse.pose_graphs`: networks of poses with a proof of
  the best solution (ADR-0641).
- `dynamics.control`: what a nonlinear system can reach and what its outputs show, with exact
  ranks (ADR-0642); `steer` finds inputs that reach a goal along directions that no input has
  (ADR-0666).
- `numerics.spectral`: functions of matrices with their condition (ADR-0643), exponentials of
  large matrices with a bound (ADR-0644), pseudospectra and growth between two bounds
  (ADR-0645).
- `dynamics.operators`: Koopman and transfer operators with residuals (ADR-0646), proved rates
  and densities (ADR-0647, ADR-0648), Carleman linearization with a bound (ADR-0649), lifted
  models with inputs, tubes and plans that keep limits (ADR-0662).
- `numerics.matrix_equations`: Lyapunov, Sylvester, Stein and Riccati equations, also for
  thousands of states (ADR-0650, ADR-0651).
- `dynamics.reduction`: models with few states and a bound at all frequencies (ADR-0652), models
  for all values of parameters (ADR-0667, ADR-0669), and memory as ordinary states (ADR-0668).
- `numerics.integral_equations`: Fredholm and Volterra equations with proved errors (ADR-0653),
  first passage times (ADR-0654), laws of random matrices and of the energy of random signals
  (ADR-0655).
- `numerics.sets`, `dynamics.reachability`, `dynamics.find_barrier`,
  `dynamics.control.SafetyFilter`: sets that say what they prove, boxes around all solutions,
  invariant sets, barrier functions in rational arithmetic, and filters that keep limits
  (ADR-0656 to ADR-0659).
- `dynamics.reachability.safe_region`: the states of a nonlinear system from which a controller
  can keep its limits for ever, between two proofs, and a guard for any other controller;
  `arrival_times`: two bounds of the least time to a target (ADR-0670).
- Numbers that are infinite or missing are refused in all these packages, also when a given
  function returns them (ADR-0671).
- `dynamics.stochastic.StochasticField`: diffusion equations with noise in space and time, apart
  from equations with random coefficients (ADR-0660).
- `dynamics.symmetry`: conserved quantities, symmetries and closed sets of observables, exact
  with fractions (ADR-0661).
- `numerics.topology`: numbers of parts, tunnels and cavities with proof;
  `uq.propagation.certify_regions`: all separate regions of an event;
  `stats.descriptive.count_modes`: modes with a confidence (ADR-0663).
- `numerics.pde.effective_property`: conductivity and diffusion of mixtures between two bounds
  (ADR-0664).
- `numerics.verified.compiled_enclosure`: enclosures of recorded formulas as straight code with the
  same bounds, used by the search for zeros and minima (ADR-0665).
- `numerics.fractional`: derivatives of any order, the function of Mittag-Leffler and systems with
  memory (ADR-0668).
- Thirteen guides, the laboratory `two_wheel_satellite_lab`, and 18 statements that are proved in
  Lean (`formal/StatsLabFormal/SetsAndGroups.lean`).
- `python -m tools.groups_campaign` attacks the bounds with random problems and independent
  references. `benchmarks/groups_and_operators.py` runs the comparisons.

### Changed (verified numerics, stability and geometric integration, ADR-0659, ADR-0665, ADR-0671)

- `certify_minimum` and the search for zeros of systems use straight code for the enclosures. A
  proved minimum among 760 local ones takes 0.3 seconds instead of 1.5; easy functions take the
  same time. The bounds are the same numbers.
- `find_lyapunov_function` uses the solver of the barrier functions. Its certificates are checked
  in rational arithmetic as before.
- `rotation_logarithm` refuses matrices that are no rotations. `rotation_exponential`,
  `integrate_gauss`, `integrate_on_group` and `smallest_value` refuse numbers that are infinite
  or missing (ADR-0671).

### Added (tensor mathematics, ADR-0629 to ADR-0636, experimental)

Tables, equations and laws with many variables, stored as products of small matrices. Every
result says how large its error is and of which kind this statement is. Standard library only;
NumPy is optional and faster. The reports are in `docs/research/tensor-mathematics/`.

- `numerics.tensor.TensorMatrix`: matrices whose rows are numbered by many indices.
  `solve_tensor_system` with three alternating methods, conjugate gradients and GMRES;
  `converged` rests on the residual of the returned train. `invert_kronecker_sum` has a bound
  of its error, `certify_solution` a proof with all rounding errors (ADR-0629).
- Decompositions with random vectors, nonnegative parts and trees; functions and operators
  on grids with `2^L` points; `complete_train` for scattered, inaccurate or wrong entries
  (ADR-0630).
- The tangent space of trains with fixed ranks, optimization on it, evolution of tables with
  `evolve_linear_train`, `evolve_train`, `evolve_projected` and `evolve_split`, derivatives of
  contractions, solutions and truncations; `numerics.optimize.FixedRankMatrices` (ADR-0631).
- `TensorDensity`: a density as the square of a train, with exact margins, conditional laws,
  quantiles and samples. `inverse.tensor_posterior` for Bayesian inversion,
  `uq.modeling.joint_input_from_density` for uncertain inputs (ADR-0632).
- `numerics.pde.solve_box_problem`: elliptic equations with ten variables or uncertain
  parameters and a bound of the error. `dynamics.stochastic.TensorDiffusionGrid`: densities,
  exit times and committors for several states. `dynamics.control.solve_tensor_feedback`:
  optimal feedback for up to six states (ADR-0633).
- `numerics.tensor.train_model`: functions of ten and more variables with a proved error.
  `uq.propagation.certify_response` gives proved bounds of mean value, deviation, moments,
  Sobol indices and probabilities, with a budget of the errors.
  `numerics.optimize.polynomial.bound_exceedance` and `numerics.verified.verified_series`
  (ADR-0634).
- `numerics.geometry`: tensors with charts, connection, curvature, differential forms,
  geodesics; exact with fractions as coordinates (ADR-0635).
- `numerics.tensor.solve_parametric_system`: linear systems with many uncertain parameters,
  solved for all values at once with a bound of the error (ADR-0636).
- Two guides, "Computing with Tensor Trains" and "Tensor Calculus", and the laboratory
  `tensor_mathematics_lab`. Ten statements about errors are proved in Lean
  (`formal/StatsLabFormal/TensorErrors.lean`).
- `tools/tensor_campaign.py` attacks the bounds with random problems and independent
  references. `benchmarks/tensor_*.py` measure targets that were fixed before the work and
  compare the methods with others, also where the others are better.

### Changed (tensor trains, ADR-0629, ADR-0630)

- `TensorTrain.round` and `from_array` warn with `TensorRankWarning` if a rank limit breaks the
  tolerance. `tolerance=None` states that only the rank matters. `max_rank` is `None` by default.
- `canonical_decomposition` computes its error from a difference. Errors below `1e-8` are now
  visible.
- `interpolate_tensor` makes its pivots smaller when the test at random entries fails.
- The singular value decomposition in plain Python sets columns below their rounding errors
  to zero in late sweeps instead of giving up.

### Fixed (tensor trains, ADR-0629)

- Tables with entries below about `1e-154` or above `1e154` were cut to rank one, because
  squares left the range of the floats.

### Added (applied mathematics, ADR-0619 to ADR-0628, experimental)

A programme with one idea: a function is written once, with operators and
`numerics.admath`, and runs in many arithmetics. Everything is standard library only;
NumPy is optional for many paths at once.

- `numerics.verified`: outward rounded intervals, affine forms, Taylor models; linear
  systems, eigenpairs, zeros, global minima, integrals and differential equations with
  proved bounds; existence proofs for shooting problems and periodic orbits (ADR-0619).
- `numerics.TaylorFlow`: integration by Taylor series of high order with exact variational
  equations; `numerics.integrate_ensemble` runs it for many trajectories at once with NumPy.
  `dynamics`: Lyapunov spectra with standard errors, continuation of equilibria
  and periodic orbits with folds, Hopf points, period doublings and branch points, invariant
  manifolds, transport barriers. `engineering.aerospace.ThreeBodyProblem`: Lagrange points,
  Lyapunov and halo families, tubes (ADR-0620).
- `dynamics.geometric`: symplectic, variational and Lie group integrators, Taylor maps that
  keep the symplectic form, the modified Hamiltonian, Birkhoff normal forms (ADR-0621).
- `dynamics.control`: Riccati equations, collocation, Pontryagin's conditions, differential
  dynamic programming, the equation of Hamilton, Jacobi and Bellman, covariance steering with
  chance constraints (ADR-0622).
- `numerics.optimize`: `solve_conic` for linear, second-order and semidefinite cones.
  `numerics.optimize.polynomial`: global minima and nonnegativity with certificates that are
  verified in rational arithmetic, bounds of probabilities from moments. `dynamics`:
  `find_lyapunov_function` and `region_of_attraction` (ADR-0623).
- `numerics.tensor`: tensor trains, interpolation from few entries, Sobol indices of any
  group; `uq.surrogates.fit_tensor_train` (ADR-0624).
- `dynamics.stochastic`: systems of SDEs with schemes for paths and for mean values, exit
  times, committors and transition rates on a grid, stability under noise, gradient flows of
  densities. `numerics.linalg.DominantFactor` (ADR-0625).
- `numerics.approximation`: Chebyshev series with all roots and extrema, boundary value
  problems with unknown parameters. `numerics.pde`: goal-oriented adaptive finite elements
  with error estimates and adjoint gradients (ADR-0626).
- `uq.propagation`: `certify_probability`, `certify_quantile` and `certify_mean` return proved
  bounds, also for models with a differential equation and for inputs that are only known as
  intervals (ADR-0627).
- `minimize_interior_point_sparse` accepts a factorization of the user for its linear systems
  (`kkt_factorization`, ADR-0622).
- `numerics.uniform_gauss_rule` and `numerics.normal_gauss_rule` are public (ADR-0624).
- Three laboratories: `certified_uncertainty_lab`, `three_body_dynamics_lab`,
  `goal_oriented_pde_lab`.
- Nine guides with one figure each. `tools/build_guide_figures.py --without-audit` draws
  figures where the audit toolkit is not installed and marks them in the manifest.
- `tools/verified_campaign.py` attacks the proofs with random problems and compares them with
  independent references (ADR-0619).
- All methods of these areas give the same result in all units, for example in metres and
  seconds; `numerics.linalg.balance` returns the scaling of a matrix that makes this possible
  (ADR-0628).

### Changed (eigenvalues of a general matrix, ADR-0628)

- `uq.surrogates.eigen_general` balances the matrix first and works in real arithmetic. Real
  eigenvalues have the imaginary part zero, and complex ones are exact conjugate pairs.
  Matrices with entries of very different size keep all digits. The last digits of other
  results can differ from before.

### Fixed (convergence that was not one, ADR-0615, behaviour change)

- Thirteen optimizers no longer report convergence at the start when the objective is small.
  An objective of size below one is measured in its own unit; larger ones are unchanged. Code
  that relied on an absolute gradient tolerance for a small objective does more iterations.
- `minimize_bfgs` without a gradient refuses a point whose difference gradient is zero only
  because the difference step is too small.
- `SQPResult` and `NLPResult` report the factor in `objective_scale`.
- `ista` and `fista` start with a step of one in the unit of the objective when `initial_step` is
  not given. A given one is still the largest step.

### Fixed (convex quadratic programs, ADR-0616)

- `solve_convex_qp` no longer accepts an error in a small component next to a very large one.
  Problems of up to 40 unknowns plus working rows are finished in rational arithmetic; a larger
  one that is badly scaled ends in `stagnation`.

### Fixed (nested derivatives, ADR-0617)

- `derivative`, `gradient`, `jacobian` and `hessian` can be used inside a function that is
  itself differentiated in forward mode. Before, the two levels were confused and the result was
  wrong. `Dual` has a new argument `order` for primitives written by hand inside a nested
  derivative.

### Fixed (gain calibration away from zero, ADR-0618)

- `cubic_gain_fit` accepts references that lie far from zero, and `predict` and `jacobian` of the
  cubic and the quadratic fit keep their accuracy there. When a reading has several roots, the
  default start, and with it the returned root, can differ from before.

### Fixed (reliability comparisons, ADR-0613)

- `compare_reliability_methods` and `UQStudy.reliability` keep the methods that need no
  design point when the FORM search fails. Before, the four-branch benchmark, whose gradient
  is zero at the origin, raised an error and gave no estimate. The lost rows are listed with
  the reason in the new field `MethodComparison.failures`.
- `compare_reliability_methods`, `UQStudy.reliability` and `UQStudy.form` accept `start`, the
  starting point of the FORM search.

### Fixed (citations and the YKN integration, ADR-0614)

- 74 locators that a review had corrected in the `@source` declaration but not in the
  docstring now agree. One declaration was the wrong one and is open for review again. Ten
  registry entries had the same slips. A test keeps docstrings and checked locators in step.
- YKN receives the bibliography (1,271 works) and the source links of every method.
  `ykn check --offline` goes from 3,955 errors to none, and `ykn export` writes BibTeX.
- The review queue no longer reports every contract as changed on Python 3.13.
- `equation_links.py --audit` works with the published YKN.
- 15 articles got their DOI. Renault and Scheeres (2002) had the DOI of another paper.

### Added (reading queue, ADR-0614)

- `science/ykn/reading_queue.py` ranks the cited works by the number of equations that
  reading them would settle.

### Changed (continuous integration)

- The Python 3.13 leg installs the new `compare` extra (NumPy, SciPy), so the comparisons with
  SciPy run in CI. Before, they were skipped on every version.
- A new job installs the pinned YKN, builds the catalog and runs `ykn check --offline`. It fails
  when `docs/equation-dependencies.json` is out of date.
- The manual assurance workflow can run the test files that have a slow tier.

### Added (fuel bounds for eight halo orbits)

- `benchmarks/station_keeping_verified_family.py` repeats the bounds of the station-keeping fuel
  for eight orbits of the L2 halo family, from the equations of motion on. They run from
  0.746938 to 0.749340 down to 0.410733 to 0.413989 m/s per year.
- `benchmarks/station_keeping_family_existence.py` proves that the family has an orbit at every
  height from 0.002 to 0.196. It does not prove that the orbit of a height is the only one.
- `docs/research/price-of-uncertainty/JOINT_FLOOR_LITERATURE.md`: fourteen works compared with
  the joint floor of tracking and fuel. The same bound was not found in them.

### Added (fuel bounds with fixes and all coordinates, ADR-0612)

- `benchmarks/station_keeping_verified_orbit.py`: bounds of the station-keeping fuel of one
  Earth-Moon halo orbit from the equations of motion on, in ball arithmetic: 0.746938 to
  0.749340 m/s per year.
- `benchmarks/station_keeping_periodic_impulses.py`: the periodic problem with a smallest
  impulse, a fixed cost and given times, with a checked lower bound.
- `benchmarks/station_keeping_frontier.py`: a lower bound of the fuel at a given accuracy of
  all six coordinates, and a rule close to it.
- A comparison of nine rules under equal conditions, a study of the L2 family down to the
  near-rectilinear orbits, and flights in an ephemeris model.
- Lean proofs of the stochastic argument (`StationKeepingFixes.lean`).

### Fixed (station-keeping study)

- The written proof of the fuel ceiling lacked the signs of the slope at the edges of the band.
- The earlier comparison called corrections at every 1/300 of a revolution hourly.
- The floors with a smallest impulse limited the part along the growing mode; the engine limits
  the size of the vector. With tilted impulses the floors at 10 and 30 mm/s fall by up to 7 %.
- The check of those floors allowed two corrections at one fix; it was weak on the L1 halo.

### Added (checked certificates and large impulses, ADR-0611)

- `engineering.aerospace.station_keeping_certificate` (experimental): checks proposed lower
  and upper bounds of the fuel along a periodic orbit in rational arithmetic
  (`enclose_scaled_orbit`, `certified_fuel_floor`, `certified_fuel_ceiling`) and gives the
  bound for a finite mission (`finite_time_fuel_floor`). For twelve cases on six orbits the
  bounds differ by 0.5 to 4.1 %.
- `engineering.aerospace.station_keeping_impulses.limited_correction_rate` (experimental):
  the best rule with a smallest impulse or a fixed cost of each correction.
- Lean proofs of the algebra (`StationKeepingCertificate.lean`, `StationKeepingImpulse.lean`).
- `docs/research/certified-fuel-floor/`: proofs, audits of assumptions and literature, a
  comparison with regulators and target points, and a report on what a journal paper still
  lacks.

### Added (bounds of station-keeping fuel, ADR-0609 and ADR-0610)

- `engineering.aerospace.station_keeping_bounds` (experimental): a lower and an upper
  bound of the mean velocity change that holds a periodic orbit, with the rule of the upper
  one (`orbit_correction_bounds`); the least fuel for a given accuracy
  (`accurate_correction_rate`) and for a deviation that turns while it grows
  (`spiral_correction_rate`). The inequalities are proved in Lean
  (`formal/StatsLabFormal/StationKeepingOrbit.lean`, `StationKeepingPareto.lean`,
  `StationKeepingSpiral.lean`).
- `benchmarks/station_keeping_bounds.py` compares the bounds with an obstacle problem, a
  linear programme and flights along halo orbits in the three-body problem.
- `docs/research/certified-fuel-floor/README.md` holds the proofs, the failures and the open
  questions.

### Added (least fuel that holds an unstable point, ADR-0608)

- `engineering.aerospace.station_keeping_floor` (experimental): the steady error with
  which the growing part of a deviation can be known (`unstable_deviation_error`), the
  least mean velocity change of any rule that holds it and the band that attains it
  (`least_correction_rate`), and the cost of corrections to zero on a schedule
  (`scheduled_correction_rate`). The calculus is proved in Lean
  (`formal/StatsLabFormal/StationKeepingFloor.lean`).
- `benchmarks/station_keeping_floor.py` compares three rules with the bound at the
  Earth-Moon points L1 and L2.

### Added (return with velocity measurements alone, ADR-0607)

- `engineering.aerospace.velocity_targeting` (experimental): the impulse between two
  coasts that removes a position deviation seen only in the velocity
  (`velocity_only_correction`), and the least position error of the rule with equal
  coasts along one unstable axis (`velocity_only_hold_error`). It holds points that no
  constant velocity gain can hold. Proved in Lean
  (`formal/StatsLabFormal/VelocityTargeting.lean`).
- `benchmarks/velocity_targeting.py` holds the Earth-Moon libration points and a
  halo orbit with velocity measurements alone.

### Added (velocity feedback and real conjunction messages, ADR-0605, ADR-0606)

- `engineering.aerospace.velocity_hold` (experimental): the fastest decay rate that
  velocity feedback can give near a rotating body, `det(K - H)^(1/6)`
  (`velocity_hold_limit`), gains for a slower rate (`velocity_hold_feedback`) and
  a position gain along one axis where velocity feedback alone cannot work
  (`one_axis_position_gain`). Proved in Lean (`formal/StatsLabFormal/VelocityHold.lean`).
- `engineering.aerospace.avoidance_residual_risk` (experimental): the fraction of the
  collision probability left by one avoidance decision, for normal or Student t
  errors.
- `benchmarks/velocity_hold.py` holds the Earth-Moon libration points in the full
  three-body problem and reports the velocity change, the sensitivity and the
  effect of the Sun.
- `benchmarks/real_conjunction_timing.py` tests the timing results on 5374 events
  of the ESA conjunction messages. The reported errors have heavy tails: a single
  decision needs 5 to 6 reported deviations to leave 2 % of the risk, where the
  normal law says 3.1.
- `benchmarks/avoidance_policies.py` also reports geometric means and the paired
  effect of the execution error.

### Added (avoidance timing and hovering gain, ADR-0603, ADR-0604)

- `engineering.aerospace.avoidance_timing` (experimental): the expected
  collision-avoidance manoeuvre of one decision (`avoidance_correction`), the
  time left at which it is smallest (`avoidance_decision_time`) and the cheapest
  rule for decisions repeated after each prediction (`avoidance_policy`). The
  best single time is where the required miss distance grows like the square
  root of the time left. `benchmarks/avoidance_policies.py` compares four
  policies at equal residual risk on 1000 synthetic close approaches.
- `engineering.aerospace.hover_gain` (experimental): the smallest trace of the
  position gain that holds a point fixed to a rotating body with a given decay
  rate (`hover_gain_budget`), `2 w^2 + 3 s^2` outside the body whatever its
  shape, and gains that attain it (`hover_feedback`).
- Both results are proved in Lean (`formal/StatsLabFormal/AvoidanceTiming.lean`,
  `HoverGain.lean`).

### Fixed (frequency sum rule, ADR-0600)

- The documentation now states that the rule is for angular frequencies, and
  that its axisymmetric case is known.

### Added (measurement updates with a nonlinear remainder, ADR-0602)

- `inverse.filtering.remainder_robust` (experimental): `remainder_robust_gain`
  gives the gain of smallest guaranteed error when only the mean square of the
  neglected nonlinear part of a scalar measurement is bounded. The measurement
  can be guaranteed to help if and only if that bound is below the prior
  variance of the measured quantity, whatever the noise.
  `remainder_robust_update` applies split covariance intersection to a state
  and returns a covariance bound, or refuses the measurement; `gaussian_remainder_bound` computes the
  bound from the curvature. The scalar statements are proved in Lean
  (`formal/StatsLabFormal/NonlinearMeasurement.lean`).

### Added (rotating equilibria and correction timing, ADR-0600, ADR-0601)

- `engineering.aerospace.relative_equilibria` (experimental): linear modes at
  an equilibrium of a uniformly rotating gravity field
  (`rotating_equilibrium_modes`), and the rule that the three squared
  frequencies add up to twice the squared spin rate plus `4 pi G rho`
  (`frequency_square_sum`), used for the third frequency from two others
  (`remaining_frequency`) and for the local density
  (`density_from_frequencies`).
- `engineering.aerospace.correction_timing` (experimental): the steady cost
  of cancelling an unstable direction (`correction_rate`), the interval of
  least cost (`optimal_correction_interval`) and the cost with a filter that
  combines all fixes (`filtered_correction_rate`). Without proportional
  execution error the best interval is between 0.79 and 1.11 e-folding times
  for every noise mixture, and one manoeuvre per e-folding time costs at most
  2 % more than the best. With a growth rate that varies along the orbit, the
  cheapest schedule spaces manoeuvres by equal accumulated growth.
- Both sets of statements are proved in Lean
  (`formal/StatsLabFormal/EquilibriumFrequencySum.lean`,
  `StationKeeping.lean`). `benchmarks/halo_correction_interval.py` checks the
  cost on the full three-body equations about a Sun-Earth L2 halo orbit.

### Added (polynomial flow maps and moments of polynomial maps, ADR-0561)

- `numerics.differential_algebra` (experimental): `flow_expansion` runs
  explicit Euler, Heun's method or the classical Runge-Kutta method on
  truncated series and returns, as a `FlowExpansion`, the Taylor map of the
  discrete flow in the initial state and, optionally, in parameters, on a
  uniform or supplied mesh (forward or backward). `state_transition_matrix`,
  `parameter_sensitivity`, `state_transition_tensor` of any order up to the
  truncation order, and `propagate` for a displacement. What is expanded is
  the map the integrator computes; the coefficients carry the discretization
  error of the method, which is not bounded. `flow_step_halving` reports the
  change of the coefficients of each degree when every step is halved, with
  the Richardson estimate for the order of the method, labelled an estimate.
  An arithmetic failure inside a step is raised with the step named.
  `flow_expansion`, `FlowExpansion` and `gaussian_moments_of_map` are
  also exported from `uncertis.numerics`.
- `gaussian_monomial_moments` and `gaussian_moments_of_map`: moments of a
  centred Gaussian under a polynomial by the recursion Stein's identity
  gives on monomials, exact in rational arithmetic and without sampling;
  mean and covariance of the image under a `TaylorMap`, with the same two
  quantities for every lower truncation order. The moments are exact for the
  polynomial and say nothing about the function it approximates.

### Added (semiseparable operators and state-space Gaussian processes, ADR-0562)

- `numerics.linalg` (experimental): `SymmetricSemiseparable`, a symmetric
  semiseparable-plus-diagonal matrix in generator form with optional
  transitions, with `matvec`, `entry`, `to_dense` and `factor`;
  `SemiseparableLDL` with `solve`, `solve_lower`, `determinant`,
  `log_determinant`, `inertia` and `condition_lower_bound`. Every operation
  costs `O(n r^2)` and none forms the matrix; `exact=True` runs them in
  rational arithmetic. The factorization takes no pivots and adds nothing to
  the diagonal: a zero pivot, a pivot not above the rounding error of its
  own evaluation, and (unless indefinite matrices are admitted) a
  nonpositive pivot are refused with the pivot named.
- `matrix_exponential`, `discretize_linear_sde`,
  `solve_continuous_lyapunov`, `stationary_covariance` and
  `lyapunov_residual` for linear time-invariant stochastic systems of small
  state dimension. The exponential returns no error bound.
  `stationary_covariance` refuses a solution that is not positive
  semidefinite.
- `uq.surrogates` (experimental): Gaussian process regression on a line in
  a number of operations proportional to the number of observations.
  `matern_kernel` (smoothness `1/2` to `13/2`), `sum_kernel` and
  `product_kernel` build kernels in state-space form;
  `state_space_gp_log_likelihood` and
  `state_space_gp_log_likelihood_gradient` use a Kalman filter,
  `state_space_gp_posterior` a Rauch-Tung-Striebel smoother, and
  `semiseparable_gp_covariance` with `semiseparable_gp_log_likelihood` a
  second route through the semiseparable factorization. The routes are
  exact reformulations of the dense computation. Times may be unsorted and
  repeated and values missing. Two observations at one time with a zero
  noise variance, and an innovation variance of rounding size, are refused
  and not regularized.

### Added (sparse derivatives as providers of the solvers, ADR-0563)

- `numerics.optimize` (experimental): `SparseJacobianProvider`,
  `SparseHessianProvider` and `SparseWeightedHessianProvider` detect a
  sparsity pattern once and return compressed sparse Jacobians and Hessians
  at successive points in as many derivative sweeps as the coloring has
  colors; a function with data-dependent branches is detected again at every
  point. `sparse_least_squares` runs the matrix-free Levenberg-Marquardt
  solver with products of the assembled sparse Jacobian, and
  `sparse_derivative_problem` declares a `SparseNonlinearProblem` for the
  sparse interior-point method from the objective and constraint functions
  alone. The providers count assembled matrices, sweeps, detections and
  products. No solver was changed.

### Added (truncated power series and sparse derivatives, ADR-0560)

- `numerics.differential_algebra` (experimental): `TruncatedSeries`, a
  truncated multivariate power series holding the Taylor coefficients of a
  function near a point, on a `MonomialBasis` of total degree at most `p`
  with an optional largest exponent per variable. Sums, products, quotients,
  powers, the elementary functions of `admath` (`lgamma`, `digamma` and
  `trigamma` are refused), termwise derivative and antiderivative,
  gradient, Hessian and derivative tensors of any order within the
  truncation, evaluation and substitution. A program written for dual
  numbers runs on series unchanged and returns every mixed partial
  derivative up to the order from one evaluation. Rational
  (`fractions.Fraction`) and floating coefficients are separate kinds.
  `taylor_coefficient` returns `d^alpha f / alpha!` and
  `partial_derivative` returns `d^alpha f`. A basis above
  `DEFAULT_MAX_COEFFICIENTS` is refused before allocation. The truncation
  error is not estimated.
- `numerics.differential_algebra.TaylorMap` and `taylor_expand`: a vector
  function near a point as one series per component, with `jacobian`,
  `derivative_tensor`, `evaluate`, `truncate` and `compose`. A composition is
  refused unless the centre of the outer map is the image point of the inner
  one.
- `numerics.autodiff.sparse` (experimental): `SparsityPattern` with its
  column intersection, row intersection and adjacency graphs;
  `jacobian_sparsity` (forward or reverse dependency propagation) and
  `hessian_sparsity` (second-order coupling), which keep an entry whose
  derivative vanishes at the point, mark a pattern that followed a branch as
  `value_dependent` and refuse a conversion that would hide a dependency.
- Colorings `greedy_coloring`, `column_coloring`, `row_coloring`,
  `star_coloring` and `acyclic_coloring` with five vertex orders, and the
  validators `is_proper_coloring`, `is_column_partition`, `is_star_coloring`
  and `is_acyclic_coloring`. The routines are greedy and claim no optimality.
- `sparse_jacobian` and `sparse_hessian`: derivatives of a sparse pattern
  from a number of sweeps that depends on the pattern, not on the size (3
  tangents for a tridiagonal Jacobian; 3 sweeps for an arrowhead by a row
  and column split; 3 tangents, or 2 by substitution, for the Hessian of a
  chained function). The result is a `CSRMatrix` with every structural entry
  stored and carries the plan, the counts of sweeps and evaluations and the
  source of the pattern. A supplied pattern is checked against a detection
  unless `check` says otherwise. Recovery by substitution loses small
  entries next to large ones; direct recovery does not (measured in the
  tests and stated in the docstrings).
- `uncertis.numerics` re-exports the entry points (`TruncatedSeries`,
  `MonomialBasis`, `monomial_basis`, `series_variables`, `TaylorMap`,
  `taylor_expand`, `SparsityPattern`, `jacobian_sparsity`,
  `hessian_sparsity`, `column_coloring`, `star_coloring`,
  `acyclic_coloring`, `sparse_jacobian`, `sparse_hessian`), labelled
  experimental; the rest of the vocabulary is in the two subpackages.
- No wall-clock or memory measurement was made. Bounded remainders, star
  bicoloring and consumers of the two packages are not part of this entry.

### Added (convolution, correlation, circulant and Toeplitz operators, ADR-0511, ADR-0512)

- `numerics.transforms.convolve` and `circular_convolve` (experimental, as
  the package is): the linear convolution of two finite sequences with the
  modes `"full"`, `"same"` and `"valid"`, and the circular one. Four routes:
  the defining sum with `math.fsum`, one transform of a padded length, and
  overlap-add and overlap-save for a short sequence against a long one.
  `"auto"` takes the cheapest by a work model, and `plan_convolution`
  reports the route, the transform length and the block before anything is
  computed; a forced route is used or refused, never replaced. The padded
  length is derived from the outputs wanted, so nothing wraps around, and
  is not always a power of two: 600 by 600 samples use 1280.
- The two routes do not promise the same accuracy, and the documentation
  says so: the sum bounds the error of an output by the rounding of that
  output's own products; a transform leaves an error of the order of the
  unit roundoff times the two norms in every output, does not resolve an
  output far below that, and does not return integers for integer input.
- `cross_correlation`, `autocorrelation`, `cross_covariance`,
  `autocovariance` with the normalizations `"none"`, `"biased"`,
  `"unbiased"` and `"coefficient"`, and `correlation_lags`. The lag is on
  the first record: a first record that is the second one delayed by `d`
  samples peaks at lag `+d`. An autocorrelation by a transform pads to at
  least `n + max_lag`.
- `CirculantOperator` and `ToeplitzOperator`, operators of
  `numerics.linalg` with `O(n)` storage. The circulant one has eigenvalues,
  a solve, a Tikhonov-filtered solve and an inverse; a singular matrix is
  refused. The Toeplitz one, rectangular or square, has products only: a
  transform does not diagonalize it, and a solve is
  `numerics.linalg.conjugate_gradient` on the operator.
- `strang_circulant` and `chan_circulant`: two circulant approximations of
  a square Toeplitz operator, whose inverses are preconditioners. Whether
  one helps is read from the iteration counts of the solver; Strang's can
  be singular for a positive definite matrix and is then refused.
- `CirculantCovariance`: the covariance of a stationary process on a ring
  as a covariance factor (whitening, sampling, quadratic form,
  log-determinant), each operation by two transforms. A matrix that is not
  positive definite to working precision is refused; nothing is added to
  its diagonal.
- Finite input gives a finite result or `OverflowError` in all of them.
- Guide `docs/prerequisites/fourier-transforms.md`, sections 8 to 11;
  equations `EQ-NUM-CONV-001` to `EQ-NUM-CONV-005`, `EQ-NUM-CORR-001` to
  `EQ-NUM-CORR-003`, `EQ-NUM-CIRC-001`, `EQ-NUM-CIRC-002`, `EQ-NUM-TOEP-001`
  and `EQ-NUM-TOEP-002`; benchmark `benchmarks/fourier_structured.py` with
  its results in `benchmarks/results/fourier_structured.json`.

### Changed (transforms of `measurement.signal` at lengths that are not a power of two, ADR-0513)

- `method="auto"` of `measurement.dft`, `idft` and `rfft` runs the planned
  kernel of `numerics.transforms` at every length that is not a power of
  two, where it ran the defining sum, `N^2` operations. The estimators
  built on them follow without a change of their own: `welch_psd`,
  `cross_spectrum`, `stft` and its inverse, the multitaper estimators,
  `wiener_deconvolution`, `spectral_derivative`, `periodic_shift`. A power
  of two keeps the radix-2 kernel and its results bit for bit; `"fft"` and
  `"direct"` mean what they meant.
- Results at the other lengths change in their last digits: by at most
  `9e-16` of the largest value of an output in the calls measured
  (ADR-0513 has the table). The spectrum of a real record is still
  Hermitian exactly and the inverse of such a spectrum still real exactly.
  The error of a bin is now bounded relative to the whole record and not to
  that bin's own terms; `method="direct"` keeps the former.
- `SymmetricToeplitz.apply` is the product of
  `numerics.transforms.ToeplitzOperator`: the defining sum at small orders,
  bit for bit as before, and two transforms above. `solve` and `log_det`
  are unchanged.
- Measured on one machine under load (58 to 97 per cent of twelve logical processors busy with other work; Python 3.12.1, standard
  library backend), medians: `welch_psd` of 1000 samples about 95 times
  faster than by the previous route, `wiener_deconvolution` of 1000 samples
  about 53 times, `SymmetricToeplitz.apply` at order 2000 about 65 times.
  The numbers belong to that run; `docs/research/fourier-stage-b-report.md`
  has the conditions and the quartiles.

### Fixed (`SymmetricToeplitz.apply` at the edge of the range, ADR-0513)

- `SymmetricToeplitz.apply` returned `inf` entries without an error when a
  product left the binary64 range
  (`SymmetricToeplitz([1e200, 1e200]).apply([1e200, 1e200])`). It now
  raises `OverflowError`.

### Added (discrete Fourier transforms of any length, ADR-0510)

- `numerics.transforms`, a new experimental package of the numerical
  core: `fft`, `ifft`, `rfft` and `irfft` for a sequence of any length,
  with the scale conventions `norm="backward"`, `"ortho"` and `"forward"`.
  A length that factors into small primes runs a mixed-radix transform; a
  length with a large prime factor runs as a convolution with a chirp.
  Both cost `O(N log N)`; the transform returned is always the one of the
  samples given, never of a padded signal. `method="direct"` evaluates the
  defining sum with `math.fsum` and is the reference to compare with.
- `plan_fft` and `plan_rfft` return a plan that names the method, the
  radices and the convolution length it chose and transforms any number of
  signals of its length; a forced method is used or refused, never
  replaced. The function-style calls keep a bounded cache of plans
  (`plan_cache_info`, `clear_plan_cache`).
- Finite input gives a finite result or `OverflowError`: a coefficient that
  is not a binary64 number is refused, and one that is representable is
  returned even when a partial sum on the way is not.
- `backend="numpy"` hands a transform to `numpy.fft` when NumPy is
  installed and is never chosen silently. The default needs only the
  standard library.
- Guide `docs/prerequisites/fourier-transforms.md`; equations
  `EQ-NUM-FFT-001` to `EQ-NUM-FFT-009`; an inventory of the functions of
  the library that compute or could use a transform
  (`docs/research/fourier-infrastructure-ledger.md`) and the literature read
  for the algorithms (`docs/research/fourier-literature-review.md`).
- No function of the library was moved to the new transforms beyond the
  three below, and no timing is claimed: benchmarks were not run.

### Fixed (transforms of `measurement.signal` at the edge of the range, ADR-0510)

- `measurement.dft` returned `inf` and `nan` without an error when a
  coefficient or a partial sum left the binary64 range
  (`dft([1e308] * 4)`). It now raises `OverflowError` when a coefficient is
  not representable and returns the spectrum otherwise.
- `measurement.idft` returned `inf` and `nan` for a spectrum whose inverse
  is representable (`idft([max, max])` is `(max, 0)`). It now returns the
  inverse.
- `measurement.rfft` returned a last bin with an imaginary part of the size
  of rounding for an even length that is not a power of two, against its
  documentation. The bin is now real.
- The three functions call `numerics.transforms`. `method="auto"`,
  `"direct"` and `"fft"` mean what they meant: a power of two runs the
  radix-2 transform, any other length the defining sum, and `"fft"` refuses
  a length that is not a power of two with the same message. Results of the
  defining sum differ from the previous ones in the last digits.
  ADR-0513 (above) then moves `"auto"` to the fast kernels at the other
  lengths.

### Added (numerical evidence record, ADR-0493)

- `numerics.NumericalEvidence` and `PrecisionStep`: an immutable record of
  what a numerical result supports (method, arithmetic, requested tolerance,
  checked assumptions, status, error kind and value, residual, condition
  estimate, rank, precision history, fallback). The error kinds are
  `rigorous_bound`, `estimated`, `empirical` and `not_available`; the
  statuses are `bounded`, `checked`, `estimated` and `limit_reached`. A
  record that contradicts itself (a `bounded` status without a rigorous
  bound, a bound above the tolerance) cannot be constructed.
- `numerics.solve_linear_checked`,
  `numerics.optimize.least_squares_checked` and
  `stats.distributions.normal_upper_tail_checked`, with the modes
  `standard`, `checked` and `reference`. The linear solve gives a proved
  bound of the error for the binary64 system as given (exact residual,
  `||I - R A||_inf < 1`) or says
  that it has none; the least-squares check reports the first-order
  conditions, the rank and whether the covariance is usable, and never
  claims a bound; the normal tail is enclosed in decimal interval
  arithmetic. The interface is provisional, and no existing function or
  default changes.

### Added (stored reference values, ADR-0483)

- Two fixtures of stored reference values with their generators:
  `QUAD-REF-01` (52 integrals, computed with mpmath at 50 digits) and
  `OPT-REF-01` (16 optimization problems with published or closed-form
  minimisers). Neither generator imports the library. The parity tests
  compare every public quadrature rule and optimizer with them, report a
  shortfall as a named, counted list, and include a negative control: a
  reference changed by `1e-5` (quadrature) or one per cent (optimization)
  must be rejected.

### Documentation (gate status of the numerical assurance programme)

- `docs/research/numerical-assurance-progress.md` has a gate status
  section: what was measured for each gate, on which commit and by which
  command, and what is not met. Branch coverage is 98.10 per cent for
  `numerics` and `core` and 88.58 per cent for the whole package, below the
  target of 90; of 287 listed mutants 286 are killed and 1 survives,
  not classified by a reviewer; one P0 and two P1 findings stay open.
  `docs/research/evidence-dossier.md` gives the same coverage and mutant
  counts in place of "not measured".

### Fixed (reference precision of nine test modules)

- Nine test modules set the working precision of `mpmath` once, at
  import. The precision is one setting of the process, so a module that
  ran earlier and changed it inside a test lowered the precision of their
  references: `tests/test_assurance_discrete_pmf.py` failed
  `test_deviance_term` after `tests/test_assurance_box_tails.py` in one
  process, with a correct library value. Each of the nine modules sets its
  precision again in `setUpModule`, and
  `tests/test_assurance_reference_precision.py` requires that of every
  test module that sets it at import. No library code changes.

### Fixed (routines whose answer changed with the unit or the origin of the data, ADR-0501)

- `stats.distributions`: `Triangular` no longer forms the product of two
  widths (`Triangular(w, 2w, 4w).cdf(3w)` raised at `w = 1e-200` and
  `1e200`; it is `5/6`). Every family with a location, a scale or a rate
  has a closed form of `std`, so that `Normal(0, 1e160).std` is `1e160`
  where it raised `OverflowError`. A finite variance beyond the largest
  double raises `OverflowError` with "<Family> variance exceeds float
  range"; `inf` means that the variance does not exist.
  `Uniform(1e308, 1.5e308).mean` is `1.25e308` (was `inf`).
- `stats.descriptive`: quantile types 2 and 4 to 9 are finite for finite
  data. The reliability variance of `WeightedRunningMoments` no longer
  cancels when one weight dominates (`0.49999996` for `0.5`). `skewness`
  and `excess_kurtosis` do not depend on the unit and keep their digits at
  an offset (`1.34243` for `1.34259` at `2^40`). `distance_correlation`
  returned `0.0` for dependent samples multiplied by `1e-200`. The
  bandwidth rules returned `0.0` or raised at `1e-200` and `1e200`, and
  `gaussian_kde_multivariate` refused points at extreme units as
  degenerate. `variance` and `covariance` name the quantity when the
  result is out of range.
- `stats.descriptive.catoni_mean` returned a wrong estimate for data
  smaller than its absolute tolerance (`0.156e-20` for `1.156e-20`).
  **Changed:** the default of `tolerance` is `None`, which means `1e-12`
  times the sample range; a number is used as before.
- `stats.inference.mcmc`: `split_rhat`, the effective sample sizes and
  `monte_carlo_standard_error` were `nan` or raised for draws multiplied
  by `1e-170` or `1e160`. `laplace_approximation` reported
  `converged=True` at a point that was not the mode (for a Gaussian of
  standard deviation `1e8`, `0.6` deviations away); it now finishes with
  damped Newton steps and reports convergence by the Newton decrement.
- `stats.inference` regression and smoothing:
  `variance_inflation_factors` was `inf` and `fit_linear_model` refused a
  design as rank deficient when two independent columns were moved by
  `2^40`, and both lost digits before that. `kernel_regression`, `loess`,
  `fit_pspline`, `fit_smoothing_spline`,
  `fit_incomplete_multivariate_normal`, the effect sizes and
  `durbin_watson` no longer depend on the origin or the unit of the data.
- `measurement`: `matrix_gain_fit` returned a gain of `0.75` and then
  `0.0` for a gain of `0.7510` as both variables were moved by `2^26` and
  `2^30`. `polygon_area` returned `0.0` for a rectangle moved by `2^30`.
  `gaussian_t_confidence_sequence` returned an interval of zero width at
  the wrong place for readings moved by `2^30`.
  `matrix_gain_inverse_prediction` returned a variance of `225` for
  `0.0357` when the reference values of the fit were moved by `2^30`;
  `MatrixGainFit` has four new fields with defaults that hold the fit
  relative to the centre of the references. `fit_ar1`,
  `pearson_correlation`, `pairwise_correlation`,
  `concordance_correlation`, `bland_altman` and `huber_location` no longer
  depend on the origin or the unit. `concordance_interval` raised for
  readings multiplied by `2^332` or `2^-332`, and `fit_common_mean`
  refused such data as not positive definite and lost six digits of a
  covariance at an offset of `2^40`.
  `ols_line` followed by `inverse_prediction` returned a standard
  uncertainty of `0.1018` for `0.1457` when the references were moved by
  `2^30`: `StraightLineFit` has three new fields with defaults that hold
  the line about a centre, `inverse_prediction` has the keyword `centre`
  and refuses coefficients at zero whose terms cancel beyond forty bits,
  and `StraightLineFit.inverse_prediction`, which `holdout_check` now
  calls, is new. `quadratic_gain_inverse_prediction` returned a root of
  the fitted parabola outside the range of the references, with
  `converged=True`, for twelve references moved by `32` or more; it
  starts at the centre of the references, and `QuadraticGainFit` has
  three new fields with defaults that hold the model about that
  centre. `ExperimentCampaign.infer` returned a standard uncertainty
  of zero for reference levels moved by `2^30`; the calibrate event
  stores the centre of its line, and the inference and the
  validation of a campaign use it.
- `uq`: the variance of the slope of `straight_line_posterior` was wrong
  in the fourth digit at an offset of `2^40`. `kendall_tau` was `0.0` for data multiplied
  by `2^-600`. `observed_order_of_accuracy` is finite when a difference
  overflows. `distill_sparse_regression`, `fit_gaussian_process` and
  `fit_warped_gp` follow the unit of the outputs;
  `predict_with_standard_deviation` is new, and `predict_with_variance`
  returns `inf` where the variance is not a double. `fit_bayesian_gp` and
  `fit_gaussian_process` name the input and the supported interval when
  the spread of an input is outside it. `EDMDResult.eigenfunction` refuses
  a negative index.
- `engineering`: `mean_residual_life` returned a confidence limit of
  `5.03e-200` for `3.95e-200` when the data were multiplied by `2^-664`
  and raised at `2^531`. `sample_l_moments` lost four digits at an
  offset of `2^40`. `dispersion_ellipse` raised or reported a singular
  covariance from `2^332` and `2^-332`.
- `stats.inference.regression.robust_location` reported
  `converged=False` after 500 iterations for data moved by `2^20`, with
  a correct estimate, and stopped early at larger offsets; it iterates on
  the data relative to one observation.
- `inverse`: the Euclidean norms of `assimilation.fourdvar`,
  `gaussian.goal_oriented` and `linear.regularization` are finite for
  finite vectors. `identification.modal.mac` returned `0.6667` for a
  criterion of `0.6173` when both shapes were multiplied by `2^-270`, and
  `1.0` at `2^531`; at `2^256` and at `2^-332` it raised. It no longer
  depends on the unit of a shape.

### Added (metamorphic screen for the unit and the origin of data, ADR-0502)

- `tools/metamorphic_screen.py` calls every public function whose
  arguments are samples with the data multiplied and moved by powers of
  two and reports each number of the result that does not follow. A flag
  is a lead: the record lists the kinds of lead that were not defects.
  `docs/research/metamorphic-screen-expected.txt` holds the functions
  that are flagged on the present code, each with its reason.
- `docs/architecture.md` states the range of magnitudes in which a sum of
  squares of the data as given is exact, and which loss at an offset is a
  defect.

### Fixed (surrogate and statistics routines whose answer changed with the unit of the data, ADR-0499)

- `uq.surrogates.gp_bayes`: the predictive quantile of `fit_bayesian_gp`
  stopped its bisection at an absolute width of `1e-13`, so for outputs
  of order `1e-12` the median came back at a predictive probability of
  `0.75`; the width is now relative to the spread of the mixture.
  `student_t_process_log_marginal_likelihood` lost its normalizer to
  cancellation for many degrees of freedom (`-149.46` at `nu = 1e18`
  where the Gaussian limit is `-6.82045`). `predict_proba` keeps its
  documented error of `1e-9` at a large latent variance.
  `validate_emulator_moments` accepts infinite degrees of freedom and
  refuses an asymmetric covariance. Outputs whose standard deviation is
  outside `[1e-140, 1e140]` are refused by name by `fit_bayesian_gp` and
  `fit_student_t_process`.
- `uq.surrogates.reduced_order`: `fit_pod` gave NaN energy fractions and
  rank 1 for snapshots of order `1e160`; `fit_sindy` returned the zero
  model, reported as converged, for states of order `1e-170`. Both work
  in scaled units now. `ReducedModel.simulate` reports a run that leaves
  the double range instead of raising, `eigen_general` scales its matrix
  by a power of two, and `select_operator_inference_regularization` names
  a shape error as such.
- `uq.surrogates.physics_informed`: `fit_pinn_1d` reported
  `converged=True` with a loss of zero when no term of the loss was
  active; it now refuses, as documented. Malformed domains, empty
  DeepONet inputs, targets of order `1e-170` and a physics model that
  returns NaN get messages that name the argument.
- `stats.descriptive.streaming`: `RunningCovariance.correlation` of
  perfectly correlated readings of order `1e160` returned `-1.0`; an
  overflowed co-moment is now refused by name. The mean of subnormal
  readings stays inside their range, the weighted mean of `1.7e308` and
  `-1.7e308` is `0` (it was `-inf`), `from_state` reads every state that
  `to_state` writes, and `wilson_interval` accepts a confidence one
  rounding below one.
- `stats.distributions.derived.truncated`: windows of positive mass in a
  deep tail or of tiny width (`Truncated(Normal(0, 1), 40, 41)`, a width
  of `1e-17`) were refused as having zero probability; they are built
  from the logarithmic mass. On the window `(0, 1e-15)` the median was
  `5.57e-16` and the variance `1.02e-31`; they are `5e-16` and `8.33e-32`.
- `stats.inference.bayesian.elicitation`: the variance of a narrow
  log-uniform background bin was negative (`-4.99e-9` for `(1, 1 + 1e-8)`).
  A fitted uniform law that does not contain a stated value is refused.
  Fits, pools and Cooke weights work at magnitudes of `1e-200` and
  `1e200`, and the pool of normal laws checks `tail` and `panels_per_law`.
- `stats.causal.discrete`: a model whose rows are inside the documented
  tolerance of one is usable (its rows are normalised); the
  Simpson-reversal flag reads signs, not a product that underflows;
  `JointTable.from_counts` takes counts of `1e308`; an unknown outcome
  variable raises `KeyError`.
- `log` and `log1p` of a jet at the edge of the domain raise `ValueError`.
  The Hamiltonian sampler reports why a gradient callback failed and
  refuses `metric="unit"` with an `initial_inverse_metric`.

### Fixed (calibration, design, instrument and figure routines that were wrong away from the origin, ADR-0500)

- `measurement.design.optimal.classical`: values and certificates were
  wrong for points away from zero. The D criterion of a cubic on
  `1000, ..., 1010` was `13.1208` (exact `12.9901`), and
  `d_optimal_design` returned `converged=True` after one iteration with a
  satisfied equivalence check whose maximum, `3.80`, is below the number
  of parameters. The designs are now factorised by QR in a scaled basis.
  A design too ill-conditioned to certify is refused: a condition number
  above `1e14` for the log determinant, above `1e10` for variances, the
  A, E and I criteria and certificates. `ExactDesign` refuses repeated
  points, `condensed` keeps a weight equal to the threshold, and
  `exchange_exact_design` is about three times slower.
- `measurement.design.factorial.two_level`: `two_level_effects` divided by
  the run count for rows with zeros (a coefficient of `2.4` for a true
  `3.0` with a centre run); rows with entries other than `-1` and `+1`
  are refused. Duplicate terms are refused. `lenth_test` refuses a pseudo
  standard error of zero, which it returned with every large contrast
  marked active. `foldover` checks its columns, the resolution of a full
  factorial is `None`, `check_estimability` and `Factor.decode` work at
  extreme scales, and the randomization test has no absolute tie floor.
- `measurement.calibration.calibration_gain_quadratic`:
  `quadratic_gain_fit` was wrong away from zero without a warning (a
  quadratic coefficient of `0.011231` for `0.01` at an offset of `1e4`,
  `1.53e-5` at `1e5`); it fits in centred and scaled references and
  refuses a condition number above `1e10`.
  `quadratic_gain_inverse_prediction` reported `converged=True` for a
  reading that no reference gives, and stopped after one step for
  references of order `1e-12`; it converges only when the reading is
  reproduced, measures its step in the unit of the references and
  explains a failure in the new field `QuadraticGainInverse.reason`.
  `joint_eiv_gain_fit` measures its step against the standard errors of
  the coefficients. Term indices must be integers.
- `measurement.calibration.calibration_models`: `origin_line_posterior`
  returned a wrong interval for a prior narrower than the likelihood
  (`(0.99802, 1.51998)` where the interval is `(0.99802, 1.00194)`); the
  posterior is located before it is integrated. `real_polynomial_roots`
  reports a multiple root once. Counts that are not integers are refused
  where they were truncated. The variance prior is validated. Logistic,
  errors-in-variables and origin-line fits work on rescaled data.
  `GuentherPossoloMonteCarlo` has the new field `unconverged_refits`.
- `measurement.signal.instruments`: `resolution_assessment` counted
  `[0.5, 1.5, 2.5]` with a step of one as two codes; `quantize` put a
  reading one rounding below a bin edge into the next bin;
  `rotation_matrix` returned `cos(angle)` times the identity for an axis
  of magnitude `1e200`. A clipped quantizer saturates for a reading of
  `1e300`, a probability support of more than one million codes is
  refused, and `fit_latent`, `PolynomialResponse.inverse`,
  `ExposureOperator`, `affine_observation_covariance`, `Backlash` and
  `simulate` check their arguments.
- `inverse.sampling.local_approximation`: an invalid `step` is named as
  `step`; `local_weighted_fit` forms distances without squaring unscaled
  differences, so length scales from `1e-300` to `1e300` give the same
  fit.
- `visualization.foundation_plots`: `plot_refinement_convergence` claimed
  an observed order for an oscillating triple and now refuses it;
  `plot_continuous_functions` draws a density that is infinite at a
  bound; the title of `plot_monte_carlo_convergence` says whether the
  interval narrows, widens or has zero width; `plot_fitted_cdf` refuses
  model values outside `[0, 1]`; `plot_efficiency_comparison` refuses a
  gain of zero; `plot_integer_pmf` admits negative integers, claims no
  peak in a window without representable mass and names a peak only when
  one count has the largest mass (`Poisson(1.0)` on `0, ..., 3` was
  titled with a peak at `k = 1`, although the masses at 0 and 1 are
  equal).

### Fixed (results that claim more than was computed in the consumer packages, ADR-0498)

- `uq.gum.propagation.implicit_propagation` reported a Newton iterate
  that had run away as converged, with a covariance: the residual test
  scales with the iterate, so a diverging sequence passed it (`atan(y) =
  0` from `y0 = 2`, `1 / y = 0.1` from `y0 = 100`). An iterate is now
  accepted only when the last Newton step is also small against it. An
  overflow inside a step ends with `converged=False` instead of an
  exception, and the new field `ImplicitPropagation.diagnostic` names why
  the iteration gave up.
- `uq.bayesian.nonnormal.location_posterior` and `rectangular_posterior`
  refused a scale prior whose support is narrower than the scan step
  (`uniform_prior(1.0, 1.3)`); the scan now has interior points.
  `location_posterior` returned `total = inf` and `cdf(0) = 0` for a scale
  of `1e-305` and raised `OverflowError` for a reading of `1e260`; it now
  works in units of the scale of the location, refuses a scale it cannot
  tabulate with a message that names it, and stops the grid below the
  largest double.
- The Laplace stage of an inverse study with a rank cap reported a
  truncation bound of zero while it dropped directions above the
  threshold; `matrix_free_lis` now reports `rank_cap` and the bound holds
  the dropped terms. A Lanczos breakdown on a repeated eigenvalue was
  read as a finished spectrum (`4 I` of dimension 40 gave rank 1 and a
  bound of zero); the search now restarts with a deflated start vector.
- `maximum_likelihood_linear` reported a step that increases the
  objective as converged (reachable with an observation law supplied by
  the caller); such a step now ends with `ascent_direction`.
  `bounded_gauss_newton` and `robust_gauss_newton` end with the documented
  stop reason when the forward derivative is not finite.
  `simulate_summary` converts a `ValueError` of the simulator to
  `SimulationFailure`, as documented, so `draw_dataset` counts it.
- A traced probabilistic program dropped every configuration that pads a
  site when a later statement of the configuration that declares the site
  failed, and returned a density of `-inf`; the padding configurations now
  keep their totals.
- `maximum_entropy` names the start multipliers or the magnitude of the
  argument where it refused with "a constraint function is constant on
  the support" or with a message of the quadrature;
  `MaximumEntropyLaw.expect` of a non-finite function raises `ValueError`.
- `engineering.aerospace.nozzle_cooling.local_mach` returned its bracket
  floor `1e-9` as the subsonic Mach number of an area ratio of `1e9` and
  beyond; the bracket now starts at the small-Mach asymptote.
- `profile_return_level` of a GEV fit without a likelihood maximum raises
  `ArithmeticError` with a reason of its own. `vector_best_retest` and
  `two_sided_retest_gain` no longer raise for a retest noise of `1e-170`
  and below or `1e200` and above.
- `fit_latent_force_model(fixed=("basals",))` holds the basal rates; it
  held the equilibrium levels, so the rates moved with the decay rates.
- `richardson_extrapolation` raises the documented `OverflowError` where
  the refinement factor underflows, not `ZeroDivisionError`. The
  design-point figure checks the dimension of the samples before it reads
  a coordinate, `plot_ak_mcs_classification(lowest=0)` draws no ring, and
  the tail figure no longer announces dots that are not drawn.
- The Returns section of `monte_carlo_standard_error` says that constant
  chains give NaN.

### Fixed (guard branches of the numerical core at the edge of the double range, ADR-0497)

- `numerics.linalg.dense.dot` raised `OverflowError` when a partial sum
  of the products left the double range, also where the inner product is
  a double (`(1e154, 1e154, -1e154) . (1e154, 1e154, 1e154)` is `1e308`),
  raised `ValueError` when two products overflowed with opposite signs,
  and returned an infinity when one product overflowed although the sum
  is representable. Such a sum is now evaluated again on terms scaled by
  a power of two; a result beyond the range is an infinity of its sign.
  Every input whose first sum is finite returns the same double as
  before.
- `solve_lower`, `solve_upper` and the solves built on them: a component
  of the solution beyond the range no longer turns the others into `nan`
  through a zero coefficient (`lu_solve(((1e-310, 0), (0, 1e-310)),
  (0, 1))` returned `(nan, inf)` and now returns `(0.0, inf)`), and a row
  whose products or partial sums leave the range no longer raises.
  `solve_linear_checked` of a subnormal diagonal matrix returns its
  result (`limit_reached`, no error bound) where it stopped with
  "condition_estimate must not be NaN".
- `minimize_bfgs` with a difference gradient raised `OverflowError` for
  an objective of scale `1e170` and above. A slope or a rounding error of
  the difference gradient that is not representable now ends the run
  with `converged=False` and a message that names it; an infinite
  rounding error is no longer accepted as a met gradient test.
- `riemannian_lbfgs` stored a pair whose curvature `<s, y>` is subnormal
  when the threshold is zero and then raised "z[0] must be finite". The
  pair is skipped, and a two-loop direction that is not finite resets the
  memory.
- `restore_feasibility` reported "the damping grew beyond 1e12" or a
  stationary violation for constraint values or a Jacobian that are not
  finite. The reason now says that they are not finite.
- A Newton or quadratic-programming step that overflows for finite data
  (gradient `1e200`, Hessian `1e-250`) raised `ValueError` with a message
  about an argument. `minimize_interior_point`,
  `minimize_interior_point_sparse` and `minimize_sqp` now end with the
  status `"nonfinite"` and the last finite iterate, `solve_equality_qp`
  returns `"nonfinite"`, `solve_convex_qp` returns `"breakdown"` with the
  reason `"solution_not_finite"`, and `solve_symmetric_indefinite` raises
  the new `SolutionOverflowError`, a subclass of `ValueError`. On the
  matrix-free route an overflow inside the MINRES iteration is still
  raised by the operator layer.
- `ProductProvider` and `finite_difference_provider` accepted text and
  truth values inside the sequence a callback returns (`["1.5"]`,
  `[True]`). Such an entry is now reported as `"invalid_structure"`.
- `minres_qlp` with a preconditioner reported an exactly solved system as
  a breakdown (`2 I x = (1, 0)` with an identity preconditioner), because
  the preconditioned norm of the zero residual was `nan`. It converges.
- The docstring of the reference-digit helper `_magnitude_digits` states
  what the code computes.
- Boundary tests for the guard branches of `numerics` and `core` that the
  suite did not execute (`tests/test_assurance_cov_*.py`, 37 files). The
  branch coverage of the two packages is 98.12 per cent against 89.45.

### Fixed (lot risks of correlated items and rectangle probabilities in the tail, ADR-0496)

- `engineering.risk.lot_global_risks` lost the producer's risk of a block
  of two or more items far in the tail: for two items with error standard
  deviation `0.1` and limits at `8` process standard deviations it
  returned `6.02e-21` for `1.469e-15` with an error estimate of `2.4e-27`.
  The reading of the item that leaves its interval is now integrated
  first.
- A block of correlated items with limits beyond `7.5` process standard
  deviations lost part of both risks (correlation `0.9`, error standard
  deviation `0.3`, limits at `9`: `46 %` and `75 %` low). The item that
  leaves is integrated before the other items, and a coordinate without a
  limit is left out. Over 31 pairs with independent references the
  largest relative error fell from `0.98` to `4.6e-9`.
- A block risk between `1e-8` and `1e-4` of its minuend was a difference
  of rectangle probabilities with an absolute error of about `1.3e-13`
  (relative `2.9e-4` at a risk of `9.7e-12`). Below `1e-4` of the minuend
  the difference and the sum of positive terms are both computed and the
  one with the smaller stated error is returned. Such a call takes about
  three times as long.
- `error_estimate` of a lot risk now contains the mass outside the windows
  of the nested rule (`6.4e-14` per outer level of a difference). It
  covered the true error in 14 of 54 reference pairs and covers it in all
  of them now; for risks of ordinary size it grows from about `2e-15` to
  about `5e-13`.
- `engineering.risk.normal_box_probability` returned `0.0` with an error
  estimate of `0.0` for a rectangle beyond `7.5` standard deviations
  (`P(X_1 >= 8)` of a correlated pair, `6.22e-16`), and lost mass when a
  wide interval preceded a correlated coordinate in a tail (`3.7e-5` to
  all of the value, depending on the order of the coordinates). A
  coordinate without a limit is now left out, the coordinates whose
  interval excludes the mean are integrated first, the deepest in its tail
  first, and each level covers `7.5` standard deviations beyond the limit
  nearer to its mean. The mass outside the windows is bounded level by
  level and added to `error_estimate` (a square of half width `9`:
  `6.4e-14` instead of `6.7e-16`). Rectangles around the mean keep their
  values.
- A lot risk of three or more correlated items that was not above its own
  stated error was returned all the same: with guard bands and a shared
  calibration error the consumer's risk `3.688e-4` came out as `2.780e-4`
  (error estimate `7.4e-3`), and a producer's risk of `5.99e-3` as
  `3.56e-4`. Such a risk is now the sum of positive terms (`3.6887e-4` and
  `5.9966e-3`); the call takes about eight times as long. A difference
  above its stated error is still limited by the nodes per level (13 for
  three items at the default size).

### Fixed (conformity risks of polyhedra and ellipsoids in the tail, ADR-0495)

- `polyhedron_specific_risk` took the risk of a general polyhedron as
  `1 - P` of a lattice estimate and lost it in the tail: of 39 test regions
  with a risk below `1e-6`, 26 returned `0.0` (a polygon with the risk
  `1.865e-13` among them), and the stated `risk_resolution` was below the
  error in 11 of 64 cases. In two and three dimensions the complement is
  now integrated face by face from positive terms when the difference does
  not resolve the risk; the largest relative error over the same regions
  is `3.4e-13`. In four and more dimensions a small risk is reported as
  the upper bound `sum_i Q(c_i)` of the normal tails of the faces, with
  the distance to the lower bound `max_i Q(c_i)` as its resolution.
- `polyhedron_global_risks` returned negative risks and wrong risks with a
  standard error of zero where the lattice has no point (tolerance 6,
  acceptance 6.5, error standard deviation 0.1: consumer `8.29e-14` for
  `1.874e-9`, producer `-1.874e-9`). Each risk is now held between
  `max(0, own - other)` and `own`, the two probabilities of leaving the
  regions; no risk is negative, the error field is the distance of the
  bounds where the lattice is blind, and in at most three dimensions the
  larger risk is computed. The smaller of two risks far in the tail is
  bounded, not computed.
- `ellipsoid_global_risks` with an acceptance region five times the
  tolerance region, three components: the default call stopped on its node
  budget with `converged=False` and a producer's risk of `3.9e-7` (the
  value computed now is `2.07e-21`), and a radial order of 6 returned
  `-0.0458` with `converged=True`. Only the smaller risk is now
  integrated; the larger is the smaller plus the exact difference
  `P(accept) - P(conform)`; a difference that the plain rule makes
  negative is zero with `converged=False`. Six discs with producer's risks
  from `3.1e-8` to `1.27e-59` agree with an independent series to
  `1.2e-14` relative. `converged` still does not cover the angular rule.
- `region_global_risks` documents that a risk below about `5e-15` is not
  resolved (each normal variable is truncated at eight standard
  deviations) and returns zero where rounding made a difference negative.
- Ordinary specific risks of polygons and of polyhedra in three dimensions
  move by the old lattice error, toward the exact value (largest absolute
  error `9.7e-6` before, `1.6e-15` after, on the polygons of the review).
  A call in three dimensions that needs the face-wise integral takes about
  twice as long.

### Fixed (core tails, scales, streaming moments and exact fits, ADR-0494)

- `core._scalar.normal_cdf` lost three digits in the lower tail (relative
  error `1.9e-13`, `1.17e-13` at `z = -30`) because the argument of `erfc`
  was rounded once. The product `-z / sqrt 2` is now formed with its
  rounding error and the first-order term is subtracted; the largest
  relative error over `[-37.5, 8]` is `5.2e-16`.
- `core.scales.is_admissible` compared with an absolute floor of `rtol` and
  accepted wrong maps of small values (`(1e-20, 2e-20, 3e-20)` onto
  `(2e-20, 5e-20, 6e-20)` as a similarity). The comparison is relative, so
  the answer does not depend on the unit. Values that are zero up to noise
  (`0` against `1e-12`) are no longer accepted on the absolute and ratio
  scales.
- `stats.descriptive.RunningMoments` keeps its central sums in a
  power-of-two unit. Values near `1e160` gave a variance and a standard
  deviation of `inf`, values near `1e-160` a standard deviation wrong by
  `5.6e-6` relative and a `ZeroDivisionError` in the skewness, and `+-max`
  a mean of `-inf`. The standard deviation, skewness and excess kurtosis
  are now correct to rounding at these scales. `variance` and
  `sum_of_squared_deviations` raise `ValueError` when the value exceeds the
  largest double, where they returned `inf`. The saved state has an
  optional field `scale_exponent`; earlier states load unchanged. Results
  on ordinary data are bit-identical.
- `stats.descriptive.WeightedRunningMoments.to_state` writes four optional
  fields with the sums as they are kept, so that a state with weights near
  `1e-170` or `1e170` restores exactly. The restored effective sample size
  used to raise `ZeroDivisionError` or be `0.0`.
- `stats.inference.fit_linear_model` on exactly consistent data
  (`y = 1 + 2 x`) reported `t` values of `4.4e15`, an `F` statistic of
  `7.1e32` and Cook's distances of `2.31` and `0.59`, all computed from
  residuals of `4.4e-16`. When the residual sum of squares is at most
  `(16 eps)^2 sum w y^2`, the residual variance, standard errors and
  covariance are zero, `t` and `F` are infinite with p-values of zero (a
  coefficient that is zero to the resolution of the data has `t = 0`,
  `p = 1`), the standardized and studentized residuals and Cook's
  distances are `nan`, and the log-likelihood is `inf`.
- The docstring of `core._dense.dot_unchecked` no longer claims a correctly
  rounded inner product: the products are rounded, their sum is exact.
- Recorded and not changed: `lsqr` stopping at `condition_limit` keeps
  `converged=True` with `status="singular"` and `succeeded=False`;
  `minimize_lbfgs`, `minimize_bfgs`, `minimize_sqp` and
  `minimize_interior_point` use absolute stopping tests and report an
  objective multiplied by `1e-12` as converged at the start.

### Fixed (Nelder-Mead restart test, ADR-0491)

- `numerics.optimize.minimize_nelder_mead` returned `converged=True` on a
  valley with no minimiser (Beale's function from `(-2, 3)`: `x = -1.65e6`,
  `f = 0.452`, minimum 0 at `(3, 0.5)`). A met simplex tolerance is now
  confirmed by restarting from a fresh axis-aligned simplex around the best
  point; `converged=True` requires that the restart reproduces the objective
  (within `tolerance`) and the point (within `sqrt(tolerance)`, relative to
  `max(|x_i|, max(1, |x0_i|))`). At most three restarts are made and all
  count against `max_evaluations`. A restart that moves the point reports
  `converged=False` with the displacement; the message states the number of
  restarts of a confirmed run.
- A confirmed run costs one extra run per restart (65 to 68 more evaluations
  on Rosenbrock and Beale, 269 to 522 more on the six-variable convex
  record, 660 more on the condition-1e8 quadratic from `(0, 0)`). The
  condition-1e8 quadratic from `(1, -1)` used to return `converged=True`
  after 258 evaluations and now ends at the 20000-evaluation limit with
  `converged=False`. The accuracy of a converged result is still of the
  order of `sqrt(tolerance)`.

### Fixed (aerospace model checks, ADR-0490)

- `engineering.aerospace.collision_probability` and `foster_probability`
  returned `0` with `converged=True` (`"foster"`, variances above `1e156`),
  raised `OverflowError` (`"exact"`, `"small-object"`) or raised
  `ZeroDivisionError` (`"foster"`, `"small-object"`, variances below
  `1e-200`) at extreme length scale, although the probability does not
  depend on it. Covariances with a largest variance outside about
  `1e-60 .. 1e60` m^2 are rescaled with the miss vector and the radius by an
  exact power of two; every method returns the value of the unit problem
  (`0.0818923036305940` for miss `2 s`, radius `s`, covariance `s^2 I`).
  A miss vector or radius that cannot be represented against the covariance
  scale is a `ValueError`.
- `collision_probability(method="exact")` reported an `error_estimate` 377
  times smaller than the true error for a disc of `1e-6` standard
  deviations. The estimate now also includes the rounding of the chord
  probabilities.
- `engineering.aerospace.coast_arc` accepted any step; a 500 s step on an
  `e = 0.99` orbit lost 18 % of the specific energy without a message. The
  new keyword-only `max_energy_drift=1e-6` raises `ValueError` when the
  relative energy drift exceeds it; `None` disables the check.
- `simulate_solid_motor` returned a negative thrust, impulse and specific
  impulse with `converged=True` for an over-expanded nozzle. The result has
  the new field `flow_warnings`, evaluated at the peak chamber pressure
  (exit pressure below `0.4` of the ambient pressure; negative thrust), and
  a `NozzleFlowWarning` (defined in `engineering.aerospace.solid_motor`) is
  issued. The values are not changed and separation is not modelled.
- `exit_mach_from_area_ratio`, `rocket_equation_delta_v` and
  `vertical_burn_closed_form` lost relative accuracy near their degenerate
  points (the Mach excess at an area ratio of `1 + 1e-14` was wrong by up
  to 180 %). They are evaluated without cancellation, and
  `AreaMachSolution` has the new field `mach_excess` holding `M - 1`.
- `simulate_entry(atmosphere="us76")` used the isothermal extension above
  86 km without saying so. `EntryResult` has the new field
  `atmosphere_extended`; no value changes.

### Fixed (measurement utilities at extreme scale, ADR-0489)

- `measurement.quality_control.degrees_of_equivalence` formed the variance
  of each deviation as `v_i - 2 w_i v_i + u(mu)^2`, which cancels when one
  laboratory dominates: with `u = [u1, 1, 1, 1]` the variance was off by
  `0.64` at `u1 = 1e-8` and the call raised `ZeroDivisionError` at
  `u1 = 1e-50`. It now uses `v_i (1 - w_i)` with `1 - w_i` a sum of
  positive terms (relative error `1.4e-16` or less from `u1 = 1` to
  `1e-150`). `consensus_value` no longer raises `ZeroDivisionError` when all
  results are identical (it returns `I^2 = 0`). The maximum-likelihood
  branch of the new formula has no exact reference of its own.
- `measurement.frames.Quaternion.normalized`, `inverse`, `norm`,
  `from_axis_angle` and `from_rotation_vector` returned a direction off by
  `4.5e-6` at scale `1e-160`, "the zero quaternion" at `1e-200` and
  `OverflowError` at `1e155`. They now give the correctly rounded
  `(0.2, 0.4, 0.4, 0.8)` for `(s, 2s, 2s, 4s)` from `s = 1e-320` to
  `1e300`; ordinary quaternions are bit for bit unchanged. A result outside
  the double range is a `ValueError`.
- `measurement.design.optimal.linear_design_criteria` decided its rank
  against the largest eigenvalue of the information matrix, so a column
  scale of `1e-6` gave rank 1, `rank_deficient=True` and an infinite
  A-optimal value for a well posed design, and rows scaled by `1e-150`
  gave an A-optimal value of `1.59e299` for `4.82e299` with no flag. The
  rank is now decided on the unit-diagonal information matrix and the
  criteria come from one-sided Jacobi rotations of the whitened columns,
  with the rows rescaled by an exact power of two; relative error against
  exact arithmetic is `2.5e-14` on 160 seeded designs (`8.8e-12` before).
  The smallest information eigenvalue of a rank-deficient design is now
  exactly `0.0`.
- `measurement.signal.welch_psd` raised `OverflowError` for amplitudes of
  `1e154` and above and returned a bin off by `1.2e-2` at `1e-160`. Samples
  outside `1e-100` to `1e100` are rescaled by a power of two; a bin or
  spectrum that is not representable is a `ValueError`, so an amplitude of
  `1e-160` is now refused. With `detrend="none"` a large offset still
  costs digits in the non-DC bins; `detrend="mean"` removes it.

### Fixed (calibration lines, ADR-0489)

- `measurement.calibration.calibration_inverse_interval` returned a
  zero-width interval with `bounded=True` at response scales of `1e-100`
  and `1e-150`, and `nan` with `bounded=True` at `1e100` and `1e150`. The
  indications are rescaled by an exact power of two and the references are
  centred; the interval equals the unit-scale one to `1e-12`. Where the
  leading coefficient of the Fieller set is not representable (scales of
  `1e200`, `1e300`, `1e-300` in the cases run) the call raises
  `ValueError`.
- `measurement.calibration.york_line` stopped on a test that is absolute in
  the slope: at response scale `1e-15` it reported `converged=True` after
  one iteration with a slope off by `1.35e-7`. The test is now relative to
  `max(|a|, 1e-8 sd(z) / sd(x))`; the slope error is `6.4e-18` at that
  scale. On ordinary data the iteration count changes (up to 11 more in
  240 fits) and the intercept by up to `1.3e-5` relative.
- `ols_line`, `deming_line`, `york_line`, `gls_line` and
  `calibration_inverse_interval` lost digits when the references carried a
  common offset (residual sum of squares off by `3.8e-4` at `1e12`,
  `gls_line` refusing distinct references at `1e9`, `york_line` not
  converging at `1e12`). They work from deviations of the exact means; the
  errors are at the level of `1e-15` at offsets of `1e6`, `1e9` and `1e12`.
- `measurement.calibration.gls_line` with a reference covariance depended
  on the units of the data: 75 of 240 seeded problems ended with
  `converged=False` and a slope error up to `7e-2`. The iteration now runs
  on data divided by exact powers of two; all 240 converge, worst error
  `1.9e-7` against the exact minimiser.
- `measurement.calibration.polynomial_calibration` keeps the default
  `center=0`. When the fit about zero is rank deficient and a fit about the
  mean of `x` is not, the error names `center` and the mean. The fit about
  zero still loses digits with the offset (slope off by `1.1e-8` at `1e8`).

### Fixed (conformity risks in the far tail, ADR-0489)

- `engineering.risk.conformance_probability`, `decide_conformity`,
  `capability_conformance_probability` and `inspection_outcomes` took risks
  as `1 - p`: `conformance_probability(0, 1, lower=10, upper=10.5)` was
  `0.0` for `7.58e-24` and an accepting decision reported specific risk
  `0.0` for `1.52e-23`. Every risk now comes from the complement taken as
  tail probabilities and is accurate to about `1e-14` relative.
- `region_specific_risk` (axis-parallel rectangle, uncorrelated posterior),
  `polyhedron_specific_risk` (box, uncorrelated posterior) and
  `ellipsoid_specific_risk` return the consumer's risk without cancellation
  (`3.05e-23` at `L = 10` instead of `1.33e-15`; `1.93e-22` instead of
  `0.0` for the disc). Risks above `1e-6` of these routines move
  by the error they carried (up to 2,171,308 units in the last place for
  box risks); the ellipsoid specific risk of ordinary cases is bit for bit
  unchanged.
- Not repaired: a general polyhedron (a face that is not parallel to an
  axis, or a correlated posterior) and a rectangle under a correlated law
  still take `1 - P` from an estimate and are wrong in the far tail
  (a tilted half-plane at `x + y <= 10` gives `6.8e-14` for `7.7e-13`). The
  new field `risk_resolution` reports the absolute resolution, which is an
  estimate and was smaller than the true error in three of eight cases run.

### Fixed (global consumer and producer risks, ADR-0489)

- `engineering.risk.lot_global_risks` formed `P(accept) - P(accept and
  conform)` and returned `1.25e-13` for `5.25e-16` with an `error_estimate`
  of `2.66e-15` (true error `1.2e-13`). Independent items are now
  integrated over their own regions with positive terms (relative error
  `2.1e-15` on that case); the previous path is kept, bit for bit, when
  both risks are at least `1e-5` and every error standard deviation is at
  least `0.1` of the process's.
- `engineering.risk.global_conformity_risks` had an absolute tolerance of
  `1e-15` and returned a producer's risk of `6.35e-97` for `2.51e-23`. Both
  risks are integrated from their own peak as log-concave integrands; the
  previous result is kept, bit for bit, when both risks are at least
  `1e-7`. An integral that does not reach a relative `1e-9` is a
  `ValueError`; a risk below the smallest double is returned as `0.0`.
- `engineering.risk.ellipsoid_global_risks` returned a consumer's risk of
  `3.743e-12` for `7.612e-12` (disc, `R = 7`) with `converged=True`, and a
  negative one at `R = 9`. The two risks are integrated over their own
  regions with upper-tail mixtures; the fixed-node rule is kept, with its
  values, when `radial_order < 16` or when its integral moves by at most
  `1e-9` of the smaller risk if the radial nodes are cut by an eighth.
  The relative error on eight discs down to `9e-19` is `1.7e-12` at most.
  The angular error is reported but not part of `converged`.

### Added (ADR-0489)

- Field `risk_resolution` on `RegionSpecificRisk`, `PolyhedronSpecificRisk`
  and `EllipsoidSpecificRisk`; field `radial_error_estimate` on
  `EllipsoidGlobalRisks`; keyword `max_evaluations` (default 20,000) of
  `ellipsoid_global_risks`. A call that exceeds it returns the fixed-node
  values with `converged=False`.

### Changed (ADR-0489)

- The direct integrals cost time: 500 seeded `global_conformity_risks` calls
  take `27.1 s` for `3.95 s`, 240 seeded `lot_global_risks` calls `225.0 s`
  for `60.4 s`, and ellipsoid discs that took `0.1` to `2.2 s` take `0.2`
  to `15.2 s`. A three-component case with one negligible risk (acceptance
  ellipsoid scaled by five) went from `1.3 s` to `79 s` and returns
  `converged=False` with the fixed-node values, including a negative
  producer's risk; before it returned the same value with
  `converged=True`.
- `LotGlobalRisks.methods` can contain `"adaptive"` for a single-item block.

### Fixed (study workflow integrity, ADR-0488)

- `uq.EvaluationCache` keyed values by Python equality, so `0.0` and `-0.0`,
  and `True`, `1` and `1.0`, shared an entry (a model returning `copysign(1,
  x)` was served `1.0` for `-0.0`). Keys now carry the exact type and the
  bit pattern of a float; equal values of different types miss. A NaN is
  never cached.
- Models with different forward callables that shared one cache served each
  other's values (`f(x) = x` and `f(x) = -x` both returned `0.7`). The key
  now carries the forward callable (`EvaluationCache.key(parameters,
  owner=None)`); a callable that cannot be hashed is not cached. A callable
  whose captured state changes between calls is still not detected: call
  `EvaluationCache.clear()` after such a change.
- `core.derive_seed`, `RandomStream` and `plan_unit_split` reduced seeds and
  integer keys modulo `2^64`, so `derive_seed(5)` equalled
  `derive_seed(5 + 2**64)`. Integers of 64 bits or more are now folded limb
  by limb; every value below `2^64` is unchanged (2778 stored entries
  identical), and a seed of `2^64` or more gives a different stream than
  before.
- `ObservationBatch`, `ResultEvidence`, `DesignCandidate` and
  `ExperimentCampaign` loaded records with unknown fields, which no digest
  covers, and raised a bare `KeyError` for a missing field. Unknown and
  missing fields are now a `ValueError` naming them (a
  `CampaignIntegrityError` for the campaign and its events).
- `ObservationBatch` rounded an integer such as `2**53 + 1` to a double
  silently; an integer that a double cannot hold exactly is now a
  `ValueError` naming the observation.

### Added (ADR-0488)

- `PrecisionComparison.repetitions`, `method_failures` and
  `reference_failures` (required fields after `pairs`), and
  `methodlab.PairedComparisonWarning`, issued by
  `SimulationStudyResult.compare_precision` when failed repetitions reduce
  the pairs (the comparison is conditional on both methods succeeding).
  `render()` adds a note under the performance table when a method has
  failures. No measure changes.

### Changed (ADR-0488)

- Not changed: `json_safe` writes a NaN as the text `"nan"`; the dictionary
  form of a stage record has no schema version; the model contract has no
  channel for non-convergence; `ResultEvidence.status` defaults to
  `"converged"`.

### Fixed (reliability checks, ADR-0487)

- `engineering.reliability.form_hlrf` reported `converged` at a stationary
  point of the distance that is not a minimum (`G = 5 - u1 - 0.3 u2^2` from
  the origin: `beta = 5`, probability `2.87e-7`; the exact probability is
  `2.21e-4`). With the new default `check_minimum=True` a converged point is
  tested along an orthonormal basis of the tangent space: a central second
  difference gives the normal curvature `kappa` (the sign convention of
  `sorm`), and `1 + beta kappa <= 0` for some direction makes the result
  `converged=False` with `FORMResult.minimum_check = "refuted"`. The values
  are `"not_checked"`, `"not_refuted"` and `"refuted"`; `"not_refuted"` does
  not prove a local minimum, since only diagonal entries are examined. The
  check costs `2 (n - 1)` evaluations, counted in `evaluations`;
  `check_minimum=False` restores the previous behaviour.
- `engineering.reliability.bivariate_normal_cdf` (and
  `series_system_bounds`, which uses it) had an absolute error of about
  `1e-15` and, for `|rho| >= 0.925`, dropped terms by an absolute cutoff:
  `bivariate_normal_cdf(-15, -15, 0.99)` returned `3.67e-51` for
  `1.048e-51`, and the Ditlevsen bounds of two components with `beta = 15`
  and correlation 0.99 did not contain the exact union probability. When the
  scheme value is below `1e-4` (or not finite) the upper tail is now
  recomputed as `int_h^inf phi(x) Q((k - rho x) / sqrt(1 - rho^2)) dx` by
  adaptive Gauss-Legendre quadrature of a positive, log-concave integrand;
  the value is returned as `0.0` where it is below the smallest double.
  Values at or above `1e-4` are unchanged. The tail path takes about
  `1e-3` s per call, some fifty times the scheme. The keyword
  `relative_tail=False` returns the scheme value in every case; the
  two-sided and non-normal conformity risks and the multi-parameter
  decision, which add and subtract these values, pass it and keep their
  earlier results and cost.
- `engineering.reliability.line_sampling` and
  `design_point_importance_sampling` with no observed failure returned a
  standard error of 0 (and, for importance sampling, the interval `[0, 0]`).
  They now return `standard_error = nan`, the importance-sampling interval
  `(0, 1)` with a method text that says no failure was observed, and issue
  the new `NoFailureObservedWarning` (defined in
  `engineering.reliability.adaptive`). Runs with a failure are unchanged.

### Fixed (filtering and Bayesian updates, ADR-0486)

- `inverse.filtering.kalman_filter` lost the small noise variance when
  `R_ii / S_ii` was below `2^-53` (`R = 1e-30`: filtered covariance `1.4e-2`
  off, smoothed `6.3e-2`). The step is now recomputed in information form
  (`4.7e-16` and `2.1e-15`) and listed in
  `KalmanFilterResult.information_form_steps`.
- `inverse.filtering.rts_smoother` refused a valid problem whose predicted
  covariance is singular (`P_0 = diag(1, 0)`, `Q = 0`). It now solves on the
  range of the prediction through an eigendecomposition; a negative
  eigenvalue beyond rounding, or a cross-covariance outside the range, is
  still a `ValueError`. After a forward pass with degraded steps it does
  not take that solve: a numerically singular prediction is refused, as
  before this change, and a backward pass that does run issues one
  `KalmanConditioningWarning` (for `P_0 = 1e12 I` the smoothed covariance
  is off by `8.2e-4`, the filtered one by `1.4e-7`).
- `inverse.linear.truncated_svd` returned solutions for ranks beyond the
  numerical rank (relative errors of `3.08` and `1.04` for `k = 7, 8` of a
  condition-`1e20` matrix). A retained singular value at or below
  `max(m, n) eps sigma_1` is now a `ValueError` stating the numerical rank,
  as in `tikhonov`.
- `uq.bayesian.normal_inverse_gamma_update` took the sum of squares about a
  rounded mean (posterior scale off by up to `2.4e-2` for readings near
  `1e12` to `1e15`). The deviations are now taken from one centre and agree
  with exact arithmetic to `1e-16`.
- The beta-binomial log mass used by the lot-inspection model, and
  `engineering.risk.decision.beta_binomial_pmf`, cancelled for large counts
  (absolute error `1.79e-3` at `(1e11, 1e12, 1, 1)`; 204 of 590 evaluated
  seeded cases outside `max(1e-10, 1e-12 |log mass|)`). It is now formed
  from four terms of one sign and agrees with 80-digit values on 600 of 600
  cases (worst `0.026` of the bound). `beta_binomial_pmf` now refuses a
  count that is not an integer, is a `bool` or is not finite, where it
  returned a value (`nan` for an infinite `sample_size`).

### Added (ADR-0486)

- `KalmanFilterResult.min_noise_ratio`, `information_form_steps` and
  `degraded_steps`, and `KalmanConditioningWarning`, issued when a step is
  estimated to have lost digits (a very diffuse prior followed by a precise
  sensor). The loss is reported, not removed.
- `ParticleFilterResult.degenerate_steps` and `ParticleDegeneracyWarning`,
  issued by `bootstrap_particle_filter` when the effective sample size
  before resampling is below two (`R = 1e-8`: five of six steps; the
  log-likelihood is unchanged and meaningless there).

### Changed (ADR-0486)

- Kalman steps with `R_ii / S_ii < 2^-53` return the information-form
  state and gain; other steps are bit-identical (64 of 65 ordinary runs).
- The docstring of `linear_gaussian_posterior` states that the
  `"parameter_space"` method squares the condition number (mean `1.8e-9` and
  covariance `1.4e-10` off at condition `1e12`, against `2.1e-12` for
  `"data_space"`).
- Not changed: the loss from a very diffuse prior (`P_0 = 1e30 I` still has
  a covariance error of `1.3e-2`; only a warning is added), and the
  extended and unscented filters have no conditioning record.

### Fixed (regression scale, t tests and sampling tails, ADR-0485)

- `stats.inference.regression.fit_linear_model`,
  `fit_simple_linear_regression` and `fit_glm` returned zero standard
  errors, a `R^2` of `nan` or `1.0` and (for `fit_glm`) `converged` true
  when the response was scaled by `1e-170` or less, were off by up to
  `2.0e-2` at `1e-160`, and raised `OverflowError` at `1e160` or more. A
  response outside `1e-100` to `1e100` is now rescaled by a power of two and
  the results are scaled back, so scales from `1e-150` to `1e150` are
  correct. Outside that range the fits raise `ValueError` ("not
  representable in double precision at this response scale"): the refusal is
  partial coverage, not a result. A response with a large offset
  (`1e12 + 2 x + e`) is fitted from its deviations; the relative error of
  the standard errors falls from `9.0e-5` to `4.4e-16` at most, and that of
  the residual sum of squares from `1.8e-4` to `1.1e-15`. The step-halving
  failure of `fit_glm` names a rank deficient or very ill conditioned design
  when the smallest `|R_jj| / ||x_j||` is below `1e-6`.
- `stats.inference.testing.one_sample_t_test` formed `mean(x) - mu0` after
  rounding the mean: with an offset of `1e15` the statistic was
  `0.6367598303280598` for `0.127351966065612` (p value `0.5318789211` for
  `0.9000000131`). The null now enters the exact sum. The t tests
  (`one_sample_t_test`, `two_sample_t_test`, `paired_t_test`,
  `tost_equivalence_test`) rescale their data by a power of two and give the
  same statistic for data scales from `1e-300` to `1e300`, where they raised
  "zero variance", `ZeroDivisionError` or `OverflowError`. A sample and a
  null that differ by more than the double range raise `ValueError`.
- `normal_mean_confidence_interval`, `wilson_score_interval`,
  `student_t_mean_confidence_interval` and the intervals of the t tests take
  the critical value from `(1 - c) / 2`, not from `0.5 + 0.5 c`. For
  `wilson_score_interval(3, 10)` the lower bound has a relative error of
  `1.1e-15` at `c = 1 - 1e-6` (`7.4e-12` before) and `1.5e-15` at
  `c = 1 - 1e-12` (`3.9e-6` before). p values and interval bounds of the t
  tests change in the last digits (at most `2.1e-13` relative for the p
  values, `7.6e-13` for the bounds on the seeded data measured).
- `stats.inference.testing.student_t_sf`, `student_t_two_sided_p` and `f_sf`
  returned `0.0` where `t^2` overflows or the tail is below the normal range
  (Cauchy tail at `t = 1e155`; `f_sf(1e307, 100, 0.5)`) and lost the
  argument at small `t` (relative error `5.4e-2` at `(1e-4, 1e8)`). They now
  use the complementary pair of the incomplete beta function and the tail
  series in `log x`: the Cauchy tail has a relative error of `4.6e-14` at
  `t = 1e300`, and the worst error on a grid of 12 by 9 and 9 by 7 points
  falls from `4.3e-6` to `6.4e-13` (t) and from `1.6e-7` to `4.1e-15` (F).

### Changed (regression scale, t tests and sampling tails, ADR-0485)

- `engineering.risk.decision.value_of_information.beta_binomial_pmf` raises
  `ValueError` for a non-integral or boolean `x` or `sample_size`. Its log
  mass is now formed from four same-sign deviance terms: on 600 seeded
  cases, 204 of 590 evaluated cases were off by more than `1e-10` absolute
  (largest `1.9`) and 10 raised; none are now.

### Fixed (uncertainty propagation, ADR-0484)

- `uq.gum.welch_satterthwaite` and
  `UncertaintyBudget.effective_degrees_of_freedom` returned `inf` (with a
  coverage factor of `1.96`) for contributions of about `1e-100` and below,
  a slightly wrong value at `1e-80`, and raised `OverflowError` at `1e100`
  and above, although the result does not depend on the unit. The
  contributions are now rescaled by an exact power of two taken from the
  largest one before any power is formed; ordinary scales are
  bit-identical. A combined uncertainty that is not a representable double
  is a `ValueError`.
- `uq.gum.propagate_gum` accepted a covariance that is not symmetric, not
  positive semidefinite, or has a non-zero entry in the row of a zero
  variance, and returned `0.0` for `x0 - x1`. The three cases, and an
  output variance that is negative beyond rounding, are now a
  `ValueError`. The test is made on the correlation matrix with a relative
  tolerance of `1e-12`; perfectly correlated inputs are still accepted.
- `uq.gum.monte_carlo_budget` raised `OverflowError` at an output scale of
  `1e77` and above and `ZeroDivisionError` at `1e-100` and below. The
  deviations are rescaled by an exact power of two outside `2^-200` to
  `2^200`, so `u(y)` scales and skewness and kurtosis do not change with
  the unit.
- `uq.sensitivity.estimate_sobol_indices` with `estimator="saltelli2002"` or
  `"sobol2007"` returned indices that depend on the output mean (a first
  index of `1.75e19` for `x0 + 2 x1 + 1e12`, exact `0.2`), and the
  default and `"martinez"` lost digits or failed at extreme offset or
  scale (`"martinez"`: `ZeroDivisionError` at an output scale of `1e-150`,
  zeros at `1e150`). The sums are now formed from outputs centred on the
  pooled mean, and outputs outside `2^-200` to `2^200` are rescaled by an
  exact power of two.

### Added (ADR-0484)

- `SobolResult.first_order_standard_errors` and
  `total_effect_standard_errors`: one delta-method standard error per
  input for every estimator except `"martinez"` (empty tuples). The errors
  cover the sampling noise of the design only and omit the `O(1/N)` bias of
  a ratio; on the Ishigami function (`N = 2000`, 100 seeds) the mean error
  was within `0.912` to `1.137` of the spread of the index.

### Changed (ADR-0484)

- `"saltelli2002"` and `"sobol2007"` return different values than before for
  every model, because their sums are centred (on the Ishigami function with
  500 rows the largest change of an index was `7.1e-2`). The default
  `"saltelli2010"`, `"jansen"`, `"martinez"` and `"janon"` are bit-identical
  for outputs within `2^-200` to `2^200` (the default also needs an offset
  below `2^20` times the spread); the default is more accurate beyond that.
- `propagate_gum` documents that `derivatives="symmetric"` and `"kragten"`
  step one whole standard uncertainty and return a secant slope (for `exp`
  at 0 with `u = 2`: `3.63` and `6.39` for an exact `2.0`); use
  `"autodiff"`, `order=2` or `monte_carlo_budget` for a non-linear model.
- Not changed: `welch_satterthwaite_correlated` still forms fourth powers
  (`inf` at `1e-100`, `OverflowError` at `1e100`);
  `UncertaintyBudget.combined_variance` overflows above about `1e154`;
  `"martinez"` and the second-order indices have no standard error.

### Fixed (special functions, discrete laws and log tails, ADR-0482)

- `stats.distributions._special.regularized_gamma_q` lost its relative
  accuracy for a shape `a <= 0.05` because it formed `1 - P(a, x)`: on 77
  points the worst relative error was `1.99e5` (`Q(1e-300, 0.5)` returned
  `0.0` for `5.6e-301`), and `Gamma(1e-300, 1).log_sf(1e-5)` returned `-inf`
  for `-688.38349`. For `a <= 0.05` and `x < a + 1` the value is now formed
  without the subtraction; the worst relative error on the same points is
  `6.2e-14`, outside the changed branch.
- `regularized_beta_pair` returned the small member of the pair as
  `1 - reflected` and lost up to all of its digits for a shape near zero (on
  2,838 values the worst relative error was `5.1e-7`, 208 values were off by
  more than `1e-12`). It now forms that member directly (a power series for
  a small second shape): worst `2.3e-13`, no value above `1e-12`. The
  distribution functions of `Beta` and `FisherF` inherit this. For two large
  shapes the continued fraction no longer ends in `ArithmeticError`:
  `Beta(1e10, 1e10).cdf(0.5)`, `Beta(1e11, 5e10).cdf(2/3)`,
  `FisherF(1e11, 1e11).cdf(1.0)`, `Binomial(10**11, 0.5).cdf(5 * 10**10)`
  and `NegativeBinomial(10**12, 0.5).cdf(10**12)` return values (a Gauss
  Legendre integral of the density is the fallback; if it does not settle,
  `ArithmeticError` is raised as before). A shape sum beyond the float range
  raises `ValueError` with a message that names the overflow.
- `Poisson`, `Binomial`, `NegativeBinomial` and `Hypergeometric` `log_pmf`
  subtracted `lgamma` values of the size of the count, so the absolute error
  grew with it (Poisson at `k = lambda`: `6.8e-10` at `1e6`, `1.8` at
  `1e15`). They now use the saddle-point form and keep about `1e-15`
  absolute error at every count. `NegativeBinomial.sf` no longer passes
  `1 - p` to the incomplete beta function (relative error `2.2e-5` at
  `p = 1e-12`, now `7.7e-16`), and `Hypergeometric.cdf` takes its terms from
  `pmf` and a ratio recurrence (relative error `2.2e-3` at population
  `1e12`, now `1.6e-16`). Values of `log_pmf` change in the last digits at
  ordinary counts: on 1,302 values 1,131 changed, by at most `1.8e-10`
  (hypergeometric at population `1e5`, where the old value was off by
  `1.8e-10`).
- `GeneralizedExtremeValue.log_sf` and `log_cdf`, `TruncatedNormal.log_sf`
  and `log_cdf`, and `Mixture.log_sf` returned `-inf` where the probability
  underflows but its logarithm does not
  (`GeneralizedExtremeValue(0, 1, 0.2)` at `1e100`: `-1143.2454`). They
  return the logarithm, with an error of at most `2.8e-15` on the measured
  points.
- `Truncated` on a narrow window far in the tail (standard normal on
  `[37, 38]`: relative error `7.1e-5` of `sf(37.999999)`) now forms the
  retained mass in log space; the relative error is `1.6e-14` on the cases
  measured. `Pareto.cdf` and `sf` just above the scale lost the logarithm
  (relative error `6.0e-4` at `3.7 (1 + 1e-13)`); they now use `log1p`
  (`1.8e-17`).
- `Beta.quantile`, `Beta.isf`, `FisherF.quantile` and `FisherF.isf` at the
  ends of the double grid returned a double that did not reach the target
  (`Beta(5, 0.001).quantile(0.1)` gave `0.9999999999999998` where `F` is
  `0.0334`). They now return the smallest double `x` with `F(x) >= p`. A
  result can be `1.0` for `Beta` where no double below one reaches the
  probability, `5e-324` where they returned `0.0`, and `inf` for
  `FisherF.isf` where no finite double reaches a positive `q`.
- `FisherF.log_pdf` raised `ValueError`, returned `-inf` for a finite value
  or a wrong finite value at 32 of 351 grid points between `5e-324` and
  `1.7e308`. It is correct at all 351 points (worst `5.0e-15`).

### Fixed (quadrature, eigenvalues and ODE steps, ADR-0481)

- `numerics.quadrature`: a run whose samples were all exactly zero was
  reported as converged with `abs_tol = 0` (a narrow peak between the
  nodes). `converged` now needs a strictly positive error target, and
  `IntegrationResult.nonzero_samples` says how many evaluations saw the
  integrand. No rule can detect a peak narrower than its node spacing; the
  docstrings say so.
- `uq.modeling.gauss_hermite` weights had absolute accuracy only (largest
  relative error `1.1e-5` at order 30 and `0.144` at order 40). The nodes
  are now polished by Newton's iteration on the orthonormal recurrence and
  the weights are the Christoffel numbers at the polished nodes.
- `numerics.linalg.symmetric_eigen` returned `[2, 2] s` for the eigenvalues
  `[1, 3] s` at `s <= 1e-170` and raised `OverflowError` at `s >= 1e154`;
  `parseval_residual` overflowed or returned a residual of zero from
  underflowed energies. Both rescale by an exact power of two. Ordinary
  matrices are bit-identical.
- The smoothing spline returns the straight line for data that a line fits
  to rounding (two effective degrees of freedom, infinite smoothing
  parameter) and rescales data outside `[2^-100, 2^100]`.
- `numerics.ode.integrate_to_event` missed an event that began and ended
  inside one step. The new argument `event_samples` (default 3) evaluates
  the event function on the step's interpolant and raises
  `UnresolvedEventError`; `event_samples=0` restores the previous
  behaviour. `integrate_fixed_step`, `integrate_to_event` and
  `adaptive_integrate` refuse a step that does not advance the time.
- `adaptive_integrate` refuses `rtol >= 1`, lists the components that
  never exceeded `atol` in `AdaptiveSolution.unresolved_components`, and
  treats an `ArithmeticError` or `ValueError` of the right-hand side in a
  trial stage as a rejected trial.

### Added (numerical assurance, ADR-0480)

- `numerics.optimize.checked_central_jacobian` returns a central-difference
  Jacobian with an error estimate and a status (`plateau`, `no_plateau`,
  `nonsmooth`) for every entry, as a `CheckedJacobian`. It halves the step,
  extrapolates, discards levels that sampled across a kink or an
  oscillation, and confirms the value with one quotient at a step that is
  not a power of two times the others. `central_jacobian` and its defaults
  are unchanged; the new routine costs at least eight evaluations per
  coordinate. The estimate is an indicator, not a bound.

### Fixed (follow-up of the core audit, ADR-0492)

- `numerics.optimize.solve_convex_qp` took an inequality row into the
  working set when the start was only near it (within the feasibility
  tolerance times the largest right-hand side). The row kept that slack, so
  the answer was off by it: on a bound `4e-10` from the start the step was
  wrong by up to `6e-10`, reported as `stagnation` since ADR-0479. Only a
  slack at the rounding of the row's own terms now counts as zero; any
  other row is reached by a step. A start that violates a row within the
  tolerance is treated as before.
- `uq.surrogates.fit_gaussian_process` with regularization reported
  `converged=False` on Linux for a fit whose three starts agreed: the
  optimizer stopped at a point where the objective's rounding noise
  (`1e-8`) exceeds the decrease still available (`6e-12`). The fit now
  states that noise to the optimizer.
- The constrained Bayesian optimization example in the experimental-design
  guide quoted four decimals of a point that the budget resolves to three;
  two evaluations with values equal to `3e-10` decide it differently on
  different platforms. The example shows `0.143` and says why.

### Added (ADR-0492)

- `numerics.optimize.minimize_bfgs(objective_noise=...)`: an absolute
  rounding error of the objective, stated by the caller as a number or a
  function of the point and its value. It changes no iterate. A run that
  can take no further step is `converged` when the decrease predicted by
  the quasi-Newton model is below the stated error; an objective unbounded
  below is still refused. The statement is not checked.

### Fixed (core numerical audit, ADR-0479)

- `numerics.optimize.solve_convex_qp` returned `converged` with a wrong
  point when the linear term was large (`x = 0` for `min x^2/2 - 2e9 x`,
  `x <= 1`) or when variables of very different size shared a problem. The
  start band no longer contains the minimiser length, and the acceptance
  test takes each row against the size of its own terms. A point it cannot
  certify is returned as `stagnation`. An error of a component below about
  `8 eps max(||x||, ||q|| / ||H||)` is not resolved.
- `numerics.linalg.solve_saddle_point_minres` reported `converged` when one
  residual block hid the other (a constraint row of size `1e12`). Each
  block is now checked against its own scale; a failing block gives
  `stagnation` with stop reason `stationarity_residual` or
  `feasibility_residual`. `SaddleSolveResult` reports both residuals.
- `numerics.optimize.minimize_bfgs` and `minimize_nelder_mead` reported
  convergence on an objective with no minimum (`f(x) = x`). BFGS accepts
  the relative-step stop only with a relative gradient of at most
  `eps^(1/3)`; Nelder-Mead stops with `converged=False` when the simplex
  leaves `max(1, |x0|) / eps`.
- `numerics.linalg.cholesky_semidefinite` and `symmetrize` used floors with
  an absolute part of one. A matrix of small scale lost its off-diagonal
  factor entries, and an indefinite or asymmetric one was accepted (so was
  `DenseMatrixCovariance([[1e-12, 0], [0, -1e-12]])`). The floors are now
  relative to the largest entry, and a non-finite entry is refused.
- `core._scalar.log_beta` cancelled for a large argument (`-32.0` for
  `(1e15, 1)`, exact `-34.5388`; `0.0` for `(1e300, 1)`). It now combines
  the Stirling forms analytically: worst error `1.6e-15` on 4,907 pairs
  from `1e-300` to `1e300`.
- `stats.descriptive`: `variance`, `covariance`, `z_scores` and
  `pearson_correlation` subtracted a rounded mean (`variance` of `1e15 + i`
  gave `8.265625` for `8.25`); `standard_deviation` returned `0.0` for data
  of size `1e-170` and raised at `1e160`; `median([-1e308, 1e308])` was
  `inf`; `mean([1e308, 1e308])` raised; `WeightedRunningMoments` depended
  on the scale of the weights. All are corrected. `variance` still
  underflows or raises when the variance itself is not representable.
- `inverse.forward.non_gaussian_laws`: `log(exp(a) - exp(b))` raised for
  nearly equal arguments and lost digits near them.
- `numerics.linalg.singular_value_decomposition` returned zero or infinite
  singular values for matrices below `1e-154` or above `1e154`. The matrix
  is scaled by a power of two first.
- The derivative of `admath.tanh` lost all digits by `x = 20` and the
  gradient of `admath.atan2` failed below `1e-154`, in forward and reverse
  mode.
- `numerics.residual_implicit_tangent` and `residual_implicit_adjoint`
  certified a state whose small component was far from its root beside a
  large one. The Newton correction is now tested component by component;
  a residual at its rounding level keeps the former test, so a root with a
  zero component is accepted.
- `cholesky`, `cholesky_semidefinite` and `symmetric_eigen` refuse a
  non-square argument; `solve_lower` and `solve_upper` refuse a right-hand
  side of the wrong length (a short one was solved as a smaller system).

### Changed (least-squares trial budget, ADR-0478 addendum)

- `numerics.optimize.least_squares` now defaults to `max_iterations=1000`.
  The limit counts trial steps since ADR-0478, so 200 was a smaller budget
  than the 200 accepted steps before it. On the 54 NIST nonlinear solves the
  new default passes 53 with 6,132 residual and Jacobian evaluations in
  total; the previous solver passed 46 with 8,288. A solve that never
  converges runs up to five times longer before it stops.
- At the limit the message reads `iteration limit reached after N trial
  steps` and gives the largest cosine between `r` and a Jacobian column
  with the level a minimum needs.
- Routines that pass their own `max_iterations` to `least_squares` keep
  their defaults.

### Added (NIST reference check, ADR-0478)

- `tools/nist_strd_check.py` checks the library against the NIST
  Statistical Reference Datasets in a directory you supply (linear, nonlinear,
  ANOVA and univariate sets). Every case gets a status (`PASS`, `FAIL` with
  its kind, `NOT_RUN`). The exit code is 1 on a silent nonlinear failure or a
  crash. The data are public and are not stored in the repository. The
  solver settings default to the library's; `--start-scale` passes the
  starting values as `typical_scale` to the central differences.

### Fixed (certified-reference defects, ADR-0478)

- `numerics.optimize.least_squares` is now Moré's trust-region
  Levenberg-Marquardt. The step is solved through the QR factorization of
  `J`. The damping scale is the running maximum of the column norms.
  - A residual that overflows at a trial point is a rejected step. Before,
    the solve crashed, as on NIST BoxBOD and MGH17.
  - `converged=True` requires the largest cosine between `r` and a Jacobian
    column to be at most `10 sqrt(tol)`, or within ten times the rounding
    noise of `r`, which is measured with two extra residual evaluations. A
    stall, which used to pass as convergence (NIST ENSO with 3.9 digits), is
    now a declared failure.
  - The gradient stopping test asks for exact orthogonality. A cosine below
    `tol` could come from one heavily weighted row away from the minimum.
  - A parameter that no longer affects the residual is reported with
    `converged=False`, as a plateau or a degenerate minimum.
  - Without `jacobian`, a claimed convergence is checked against a
    Richardson-extrapolated difference Jacobian. When the two Gauss-Newton
    steps differ by more than `sqrt(tol)` of `x` (scaled), the solve is
    reported as not converged. NIST Kirby2 used to "converge" here with 2.6
    correct digits.
  - A new keyword, `typical_scale`, sets the finite-difference scale of
    parameters far below one.
  - On the 27 NIST nonlinear problems from both starts, with defaults: 48 of
    54 solves are correct and 6 are declared failures. Before: 46 correct,
    one silent failure and two crashes. With `tol 1e-15` and 1000 trials,
    53 of 54 are correct.
  - `tolerance` must lie in `(0, 1)`. `iterations` counts trial steps, and
    `max_iterations` bounds them, rejected ones included.
- `numerics.optimize.gauss_newton_covariance` forms `R^-1 R^-T` from a QR
  factor of `J` instead of inverting `J'J`. At the certified Bennett5
  solution the standard errors go from 7.4 to about 10.3 correct digits; on
  the other NIST problems the change is below the effect of evaluating the
  residuals. A numerically rank-deficient `J`, fewer residuals than
  parameters, a non-finite `J` and a variance outside binary64 are refused,
  each with its own reason.
- `stats.inference.one_way_anova` accepts `Decimal` (and `Fraction`) data and
  subtracts the centre exactly before rounding to float.
  - Wide integers stay exact on this path.
  - Decimal exponents beyond binary64 are refused, and so are exact data
    whose centred values leave the normal binary64 range.
  - Decimal data with 13 constant leading digits (NIST SmLs09) reach 15
    digits.
  - Float input gives the same results. Its limit, about four digits there,
    comes from binary64 rounding of the data. A new `InputRoundingWarning`
    says so when half a unit in the last place of the observations could
    change the sums of squares by more than `1e-6` relative, and states the
    digits that are then guaranteed. Integer-valued data never warn.
- `engineering.aerospace.entry_reconstruction.EntryReconstructionSetup` gains
  `planet_radius` and `gravitational_parameter`, with Earth defaults. The
  truth, the filter and the batch inversion all use them. Before, the
  equations of motion always used Earth's constants.
- `measurement.estimation.directional_cubature_transform` refuses
  `line_points=1`. One point carries no variance along the direction, so the
  covariance was wrong even for a linear map.
- The `central_jacobian` docstring states the failure mode of its default
  step on coordinates much smaller than one.

### Fixed (near-circular eccentricity, ADR-0476)

- `engineering.aerospace.ascent.orbital_elements` computes the eccentricity
  as the length of the eccentricity vector,
  `hypot(1 - q cos^2 gamma, q cos gamma sin gamma)` with `q = r v^2/mu`,
  instead of `sqrt(1 + 2 E H^2/mu^2)`. The old form cancelled on
  near-circular orbits; its relative error reached 1 at `e = 2e-8`. The new
  error is about `1e-16 / e` (5.0e-9 at `e = 2e-8`). The identity is proved
  in Lean (ADR-0475). The unreachable "negative radicand" `ValueError` is
  gone. The bound flag is the sign of `E` and `apogee_radius` follows it
  (`inf` unless bound), so the two agree within rounding of the escape speed,
  where the eccentricity can round to 1.

### Removed (the probstat name, ADR-0464)

- The deprecated `probstat` import alias (`src/probstat`) and its path table
  `uncertis._moved` are deleted. `import probstat` fails, and the old flat
  module paths of 0.27 no longer resolve; use the paths of ADR-0452.
- The file-format identifiers of saved records now start with `uncertis`:
  `uncertis.campaign/1`, `uncertis.campaign_data_report/1`,
  `uncertis.laboratory-run/1`, `uncertis.UQStudy/1`, the dataset parser names
  `uncertis.measurement.dataset_csv`, `_tsv` and `_jsonl`, and the header
  `uncertis requirement report v1`. Files that carry the old identifier are
  no longer read; write them again with this version.
- `tools/build_presentation_data.py` no longer reads the `probstat_version`
  key. The stored benchmark records under `benchmarks/results` carry the
  current names (labels only; every number is unchanged).

### Changed (banner and README)

- New banner: an icon tile with a fan chart, the name and the line
  "Propagate uncertainty. Infer from data. Certify reliability.", in a light
  and a dark variant. `tools/build_banner.py --fonts DIR` converts the text
  to outlines from the SIL OFL fonts Montserrat and Source Sans 3, so the
  banner looks the same on every machine and no font file is embedded.
- The README opens with centred badges, a navigation line and six
  highlights. The block diagram of the `UQStudy` workflow is removed (the
  quick start shows the same flow in code), and the package-layer map colours
  each block by its domain. Release-specific phrasing ("Release 0.27
  adds") is gone from the tour.
- The citation title and the package description name what the library
  does: uncertainty quantification, inverse problems and reliability.

### Changed (library renamed to uncertis, ADR-0451)

- The import package `probstat` is now `uncertis` and the distribution
  `probstat-library` is now `uncertis`. Subpackage and module names are
  unchanged. Citation keys `REF-PROBSTAT-*` are now `REF-UNCERTIS-*` and the
  environment variables `PROBSTAT_*` are now `UNCERTIS_*`.
- `probstat` remains importable as a deprecated alias until 0.30: every
  `probstat.<rest>` name returns the module `uncertis.<rest>` itself, and the
  first import warns with `DeprecationWarning`.
- The file-format identifiers of saved records keep their old text: the
  schema names `probstat.campaign/1`, `probstat.campaign_data_report/1`,
  `probstat.laboratory-run/1` and `probstat.UQStudy/1`, the dataset parser
  names `probstat.measurement.dataset_csv`, `_tsv` and `_jsonl`, and the
  header `probstat requirement report v1`. Records saved before the rename
  still load and the digests that include an identifier are unchanged.

### Changed (shared private helpers, ADR-0453)

- 320 copies of 80 small helper functions (argument checks, vector kernels,
  scalar functions such as the logistic and the normal distribution
  function) are replaced by one definition each: helpers used across domains
  live in the private modules `core._checks`, `core._dense` and
  `core._scalar`, helpers used inside one package in its private `_shared`
  module. The public API is unchanged.

### Changed (domain subpackages, ADR-0452)

- The 36 packages are grouped into seven domains: `core` (was `foundations`),
  `numerics` (with `numerics.linalg` and `numerics.optimize`), `stats`
  (`probability`, `distributions`, `descriptive` (was `statistics`),
  `multivariate`, `processes`, `information`, `inference`, `timeseries`,
  `causal`, `conformal`, `generative`), `uq` (with `modeling`, `sampling`,
  `monte_carlo`, `propagation`, `sensitivity`, `surrogates`, `validation`),
  `inverse` (with `inverse.filtering` and `inverse.assimilation`, was
  `data_assimilation`), `measurement` (with `measurement.design`) and
  `engineering` (`reliability`, `systems`, `risk`, `cost`, `aerospace`).
  `workflow`, `methodlab` and `visualization` stay at the top level.
- The nine largest packages are split by topic into subpackages, and 219
  modules have a new name there (for example
  `numerics.optimize.manifold.lbfgs`). Every package still re-exports the same
  public names with the same signatures; only the import path changes.
- Old module paths resolve through the `probstat` alias until 0.30
  (`uncertis._moved.MOVED` holds the 946 old paths and their new ones).
- `input_law_hash` describes a type by its qualified name without the module,
  so the hash shown for an input law changes once and no longer depends on
  where a class lives.
- The method names listed in a requirement report keep their 0.27 text, so
  a report and its digest do not change with the layout.
- Stability labels are kept per area; `package_stability` returns the label of
  the longest area that contains a name. The API reference, the signature
  snapshot, the mathematical reference (now one page per area), the oracle
  registry and the README layer diagram are grouped by area.

### Added

- **Physical measurement, first slice** (experimental, ADR-0146). Units and
  dimensions as metadata with explicit affine conversion and kind checks
  (`core.units`), scale types with a meaningfulness diagnostic
  (`core.scales`), scoped measurement sources whose shared instances
  give the observation covariance (`uq.MeasurementSource`, `uq.SourceGraph`),
  and the new package `uncertis.measurement` (layer 5): OLS, Deming and York
  calibration lines with both York standard-error conventions, inverse
  prediction with a covariance-aware budget and a Monte Carlo check of the
  first-order gap, CSV indication records that keep missing and flagged rows,
  and held-out reference checks. `measurement.design.randomized_run_order` gives seeded
  replicated run plans; `engineering.risk.decide_conformity` needs explicit thresholds and
  returns an inconclusive state; `engineering.risk.normal_value_of_information` and
  `engineering.risk.effective_noise_variance` compare a calibration with repeats;
  `workflow.calibration_report` writes the campaign to JSON and Markdown with
  failed checks first. Every test number comes from a fixture of the
  measurement roadmap.
- **Fusion, covariance intersection and identifiability** (experimental,
  ADR-0156). `uncertis.measurement.estimation.fusion`: independent fusion in information form,
  covariance intersection with the trace or log-determinant weight and the
  variance independent fusion would wrongly claim, the closed-form, Riccati
  and simulated steady state of a random walk in white noise, and a
  whitened, scaled Jacobian rank and null-space report with the
  offset-versus-intercept design and its calibration anchor (ADR-0156).
- **Measurement-aware information and optimal designs** (experimental,
  ADR-0157). `measurement.design.metrology.gain` (experimental, ADR-0157): information gain with
  a shared offset and its saturation limit, Fisher information with
  parameter-dependent covariance, D- and c-optimal approximate designs with
  condition-dependent noise and their equivalence-theorem certificates,
  rounding with the efficiency loss reported, and an exhaustive split of a
  budget between calibration and repeated readings (EQ-MEAS-DES-001 to 006).
- **Scientific interpretation checks** (experimental, ADR-0158). `measurement.data.interpretation` (experimental, ADR-0158): regression dilution
  and SIMEX extrapolation with their sensitivity, equivalence versus
  non-significance from a difference and its standard error, pointwise versus
  max-statistic simultaneous bands, Gaussian shrinkage of an odds ratio with
  the prior weight, difference of two measured values with its significance,
  and linear least squares by scaled QR or SVD with the log relative error
  against the NIST Longley certified values (EQ-MEAS-INT-001 to 006).
- **Traceability chains, drift risk and laboratory baselines**
  (experimental, ADR-0160, ADR-0161). `uncertis.measurement.traceability.traceability` (`TraceabilityGraph`,
  `TraceabilityNode`, `CalibrationCertificate`, `LinearDriftModel`,
  `recalibration_interval`: a calibration chain whose shared standards are
  one latent source, certificate selection by date, metadata states that
  never claim physical traceability, and the out-of-tolerance risk of a
  linear drift against a policy maximum; ADR-0160) and
  `uncertis.measurement.data.laboratories` (`tilt_uncertainty`, `TwoDofChain`,
  `heater_step_response`, `pixel_mean_uncertainty` and
  `weibull_strength_summary`: analytic baselines for tilt from gravity, a
  two-mass chain, sensor lag after a heater step, a pixel average with
  common and structured errors, and the TN 1900 E14 Weibull strength;
  ADR-0161).
- **Spectra, Allan-family stability and dynamic uncertainty** (experimental,
  ADR-0155). `measurement.signal.signal`: `dft`, `idft`, `rfft` and
  `parseval_residual` with a stated convention; `hann_window` and
  `window_constants`; `welch_psd` (one-sided density in units squared per
  hertz); the exact zero-order-hold first-order sensor (`zoh_first_order`,
  `first_order_step_response`); the seven NIST SP 1065 stability deviations
  (`stability_estimate`, `stability_suite`); and `arma_mean_fit`, the exact
  Gaussian ARMA likelihood with the standard uncertainty of the mean of an
  autocorrelated record (ADR-0155).
- **GUM worked examples, Monte Carlo validation and complex outputs**
  (experimental, ADR-0148 amendment). New module `uncertis.uq.gum.monte_carlo`:
  arcsine, curvilinear trapezoidal and rescaled t input laws, multivariate
  normal and t draws, `monte_carlo_vector` and `propagate_samples` with exact
  accounting of rejected and failed draws and no mean or standard deviation
  when an input t law has two or fewer degrees of freedom, highest-density
  regions with several intervals, joint coverage factors, Bonferroni and
  bivariate-normal box factors, a Gaussian summary check, the exact
  distribution of a sum of rectangles, Rice moments, `compare_intervals` and
  the signed-rank (Walsh average) interval. In `uncertis.uq.gum.propagation`:
  `welch_satterthwaite_correlated`, `type_a_vector_evaluation` with the
  multivariate t of JCGM 102, `matrix_definiteness`, `linearization_table`,
  `flag_repeated_inputs` and polar complex arithmetic. Every test number comes
  from a fixture of the measurement roadmap; printed values that the
  equations do not reproduce are tested as such.
- **Reliability coefficients and interlaboratory consensus** (experimental,
  ADR-0151 amendment). In `uncertis.measurement`: the six Shrout-Fleiss
  intraclass correlations with F intervals, Cohen's (weighted) kappa,
  Fleiss' kappa, Krippendorff's alpha, Cronbach's alpha, a one-facet
  generalizability and decision study, constrained count uncertainty, the
  random-effects consensus by DerSimonian-Laird, Paule-Mandel, ML and REML
  with correlated laboratory effects, Knapp-Hartung intervals, a parametric
  Monte Carlo with finite degrees of freedom, and the scores `z`, `zeta` and
  `E_n` with the own-result covariance
  (`uncertis.measurement.comparison.reliability`, `uncertis.measurement.quality_control.interlaboratory`,
  EQ-MEAS-REL-001 to 008, EQ-MEAS-ILC-001 to 006).
- **Worked calibration and conformity examples** (experimental, ADR-0150).
  `measurement.calibration.calibration_models` adds information criteria and closed-curve
  areas that keep the orientation, the profiled errors-in-variables slope
  through the origin, nested F tests and root-selected inversion of a
  calibration polynomial, the exact gamma posterior of a Poisson mean, a
  logistic regression whose ratio is the measurand (delta method, Fieller set,
  profile likelihood and an exact bootstrap over all outcome patterns), the
  Guenther-Possolo calibration with Student-t ratio terms, the line through the
  origin by ordinary and inverse-variance weights with its Bayesian marginal
  posterior, and a seeded pairs bootstrap. `engineering.risk.global_conformity_risks_relative_noise`,
  `specific_conformity_risks_relative_noise` and
  `acceptance_limit_for_producer_risk` give conformity risks for a population
  prior with a standard deviation proportional to the measured value. Nine
  fixtures of the measurement roadmap are reproduced from their printed data.
- **Measurands, unit expressions and time scales** (experimental, ADR-0147).
  `core.parse_unit` reads a restricted unit grammar with SI prefixes,
  products, integer powers and one quotient, refuses ambiguous, logarithmic
  and affine compounds, and requires a kind for a compound;
  `power_level_db` and `amplitude_level_db` compute levels from ratios.
  `core.TimeStamp` carries its time scale and epoch and refuses
  subtraction across them and every conversion between scales.
  `measurement.Measurand` refuses an undefined measurand, requires a
  procedure and version for a method-defined quantity, and
  `variance_shares` reports which component dominates, including the
  definitional one (GUM H.6 hardness: 81 %). NIST TN 1900 Example 1 is
  reproduced through the source graph.
- **Data quality and processing lineage** (experimental, ADR-0154).
  `measurement.data.quality`: interpolation with the full covariance and a shared
  calibration term, clock offset and drift with their correlation, scaled
  MAD, Qn and Sn with a defined degenerate case, the Huber location estimate
  with its standard error, a refusal of pairwise correlation matrices that
  are not positive semidefinite, quality flags that never delete, and a
  lineage of processing steps with a canonical JSON digest. The measurement
  guide gains a figure of the quantization bias that averaging cannot remove.
- **Instrument response and quantization** (experimental, ADR-0149).
  `measurement.signal.instruments`: a saturating quantizer with exact code
  probabilities, the likelihood of codes and the Fisher information it
  keeps; the bias that averaging cannot remove from a steady quantized input
  and a resolution assessment that reports it; affine and polynomial
  responses with guarded inverses, dead band, backlash, exact rotation, a
  first-order sensor with resets, an exposure operator with its adjoint and
  a Gaussian-quantized observation chain with an exact likelihood.
- **GUM evaluation** (experimental, ADR-0148). `uq.gum.propagation`: Type A and Type B
  standard uncertainties, Welch-Satterthwaite degrees of freedom,
  `propagate_gum` for vector models with the full output covariance and the
  derivative method named (exact, symmetric or one-sided steps), the GUM
  second-order terms for uncorrelated normal inputs, implicit models solved by
  Newton's method, joint coverage of marginal intervals and exact moments of
  Gaussian quadratic forms. Reproduces GUM H.2, JCGM 101 9.3, JCGM 102 9.5.2
  and GUM-5 Examples 7, 13 and 16.
- **Prospective planning** (experimental, ADR-0153). `measurement.design.power.sample_size`:
  exact one-way ANOVA power from the noncentral F distribution, the
  precision floor of a shared calibration bias, design effects, TOST power,
  Pocock and O'Brien-Fleming boundaries by recursive integration of the
  crossing probability, mean-shift and proportion sample sizes reported
  with their exact power, and normal assurance.
- **Measurement system analysis and method agreement** (experimental,
  ADR-0151). `measurement.crossed_gauge_study` gives the ANOVA table, raw
  variance components and the gauge ratios with the truncation stated;
  `one_way_from_summaries` and `one_way_components` report the uncertainty
  of the mean with and without a group effect and the F test between them;
  `two_way_components` and `nested_levels` cover unreplicated and run / item
  / day layouts; `bland_altman` and `concordance_correlation` assess method
  agreement, including a proportional bias.
- **Calibration functions, detection and global risks** (experimental;
  ADR-0150, global risks from work package 14).
  `measurement.polynomial_calibration` fits weighted polynomial calibration
  functions by scaled QR and flags extrapolated predictions;
  `measurement.normal_detection_limits` and `poisson_critical_count` give
  decision levels and detection limits with the achieved false-positive
  rate; `measurement.fieller_set` returns the exact shape of Fieller's set
  for a ratio. `engineering.risk.global_conformity_risks` gives the joint consumer's and
  producer's risks of an acceptance rule, with or without a guard band, and
  `workflow.round_to_uncertainty` gains a round-up mode.
- **Classical design of experiments** (experimental, ADR-0152). The module
  `measurement.design.factorial.two_level`: two-level full and fractional factorials by GF(2) word
  algebra with defining relation, resolution, word-length pattern and alias
  sets; foldover; coefficients and high-minus-low effects named apart;
  Lenth's pseudo standard error; the 12-run Plackett-Burman design;
  definitive screening designs from Paley conference matrices; central
  composite and Box-Behnken designs; coded-to-physical factor mapping, seeded
  randomization and an estimability check that reports confounded columns.
- **Observation and covariance contracts** (experimental, ADR-0146).
  Structural protocols `CovarianceOperator`, `CovarianceLike`,
  `SolvableCovariance`, `SubsettableCovariance`, `ObservationLikelihood`,
  `ObservationSimulator`, `ObservationModel`, `ScoredObservationModel`,
  `RestrictableObservation`, `ObservationIdentifiers` and
  `CapabilityDeclaring` with `covariance_capabilities` and
  `observation_capabilities` in `core`; `numerics.linalg.DenseMatrixCovariance`,
  `numerics.linalg.LowRankPlusDiagonalCovariance` (Woodbury solve and determinant-lemma
  log-determinant, refusing singular inputs), `numerics.linalg.CovarianceFactorView`
  and `numerics.linalg.as_covariance_like`; `uq.source_graph_covariance` and
  `uq.SourceGraphCovariance` (exact subsetting by observation identifier);
  and a generated `docs/research/measurement-feature-matrix.md`
  (`tools/build_measurement_feature_matrix.py`) kept current by a test.
- **Instrument noise, drift, jitter, dither and the instrument chain**
  (experimental, ADR-0149). `measurement.signal.noise_models`: `WhiteNoise`,
  `GaussMarkov`, `RandomWalk`, `LinearDrift`, `FlickerApproximation` (a sum of
  Gauss-Markov terms with a computed band accuracy), `sinusoid_jitter_mse`,
  `sample_with_jitter` and `Dither` with `dither_moments` (exact error
  moments, conditions declared). `measurement.signal.instrument_chain`:
  `InstrumentSpec`, `AccuracyStatement` and a composable `MeasurementChain`
  (response, drift, noise, clipping, quantizer) with `simulate`,
  `predict_latent`, an exact-or-refused `log_likelihood`, `linearize` and
  capability flags.
- **Split plots, mixtures, minimum aberration and randomization tests**
  (experimental, ADR-0152). `measurement.design.split_plot.layout`: restricted randomization of
  whole plots and sub-plot runs, the two-stratum analysis with whole-plot and
  sub-plot standard errors next to the pooled one, REML through the
  mixed-model code, and a randomization test that follows the whole-plot
  restriction. `measurement.design.factorial.mixtures`: simplex-lattice and simplex-centroid
  designs, pseudo-components and Scheffe models up to the full cubic.
  `measurement.design.factorial.two_level` gains `minimum_aberration`, `aberration_vector`,
  `foldover_design` with the surviving defining words, and exact or sampled
  `randomization_test` of a factorial effect, within blocks if given.
- **Alpha spending, simulated power, cost curves and planning reports**
  (experimental, ADR-0153). `measurement.design.alpha_spending_boundaries` solves
  two-sided boundaries for Lan-DeMets O'Brien-Fleming-type and Pocock-type
  spending functions, or any increasing callable, at arbitrary information
  fractions, with the recomputed cumulative alpha; `cluster_treatment_power`
  and `variance_component_power` give exact power for balanced
  random-intercept designs and their `simulate_` counterparts report the
  binomial MCSE, a Wilson interval and fit failures counted apart;
  `optimal_cost_allocation`, `cost_by_replicates` and
  `cost_precision_frontier` give the closed-form and integer cost-optimal runs
  per setup with the shared-bias floor; `build_planning_report` renders
  assumptions, results and Monte Carlo error as JSON or Markdown.
- **Measurement datasets, untrusted files, imputation and monitors**
  (experimental, ADR-0154). `MeasurementDataset` and `ChannelSpec` (unit,
  scale type, time scale, epoch and source IDs; canonical JSON with a schema
  version and digest), `CovarianceSidecar` (dense or low-rank plus diagonal,
  validated and exactly restrictable), `ResourceLimits` and
  `ResourceLimitError` for untrusted CSV, JSON and JSON Lines, `rubin_pool`
  (Rubin's rules with the Barnard-Rubin degrees of freedom), and
  `CusumMonitor`, `EwmaMonitor`, `cusum_arl` and `ewma_arl` (average run
  length by the Brook-Evans Markov chain).
- **Proficiency scores, Algorithm A and agreement coefficients**
  (experimental, ADR-0151). `measurement.comparison.proficiency`: ISO 13528 Algorithm A
  (`robust_algorithm_a`, constants as arguments and not verified against the
  text of the standard), the scores `z`, `z'` and `zeta` with decision bands,
  Lin's concordance correlation with a Fisher-z interval, Gwet's `AC1` with a
  linearization standard error, McDonald's omega with optional error
  covariances, and limits of agreement with repeated readings and a constant
  true value (`repeated_bland_altman`).
- **Uneven sampling, coherence, STFT, Allan intervals and second-order
  sensors** (experimental, ADR-0155). `measurement.signal.spectral`: `lomb_scargle`
  (classical or floating-mean), `cross_spectrum` (cross-PSD, coherence and
  phase), `stft` with overlap-add reconstruction, `multitaper_psd` with sine
  tapers, chi-square intervals for the overlapping Allan deviation with the
  NIST SP 1065 degrees of freedom and lag-1 noise identification, and
  `SecondOrderSensor` (step and frequency response, dynamic error of a
  sinusoid, exact zero-order-hold discretization).
- **Correlated fusion and consistency checks** (experimental, ADR-0156).
  `measurement.estimation.consistency`: `gls_fusion` and `gls_fusion_from_source_graph`
  (best linear unbiased estimate from a dense or `CovarianceLike` covariance
  or a source graph, with the chi-square statistic, the Birge ratio and the
  covariance a diagonal-only estimator would claim), `screen_inconsistent`
  with an explicit threshold, a local `linear_kalman_filter` with `nis_test`
  and `nees_test`, and `eliminate_nuisance` (Schur complement checked against
  the inverse block).
- **Nonlinear calibration, correlated standards and multiple-use intervals**
  (experimental, ADR-0150). `measurement.calibration.calibration_nonlinear`: logistic,
  exponential and user response curves fitted by Levenberg-Marquardt and
  inverted by the implicit-function delta method with a Monte Carlo gap,
  `gls_line` and `correlated_standards_study` for a full covariance of the
  standards, `calibration_inverse_interval` for the exact single-use set and a
  conservative multiple-use interval that states its guarantee, and
  `line_calibration_design` for the placement of calibration levels.
- **Quantized information, nuisance elimination, budgets and sequential
  design** (experimental, ADR-0157). `measurement.design.metrology.budgeted_sequential`: exact
  Fisher information of a quantized Gaussian reading, the Schur complement
  with an estimability check, joint and physics-only information gain with a
  nuisance offset, `budgeted_exchange_design` with a cost record and the
  D-efficiency, and one-step-ahead sequential design with a seeded simulation.
- Added `uncertis.workflow.campaign` (`ExperimentCampaign`, `CampaignState`,
  `TRANSITIONS`, `ModelRegistry`, `QCPolicy`, `CampaignBudget`: a staged
  measurement campaign from feasibility to the next-measurement choice, as an
  append-only hash-chained record with the failed, incomplete, aborted and
  amendment transitions; a stage is refused only for invalid inputs, held-out
  runs are never used for calibration unless reclassified, a plan counts as
  performed only for ingested runs, and the record saves as deterministic JSON
  and Markdown that resume with their configuration, evidence and chain hashes
  checked; models are stored by identifier and version) and the laboratory
  `examples/measurement_reference_calibration_lab.py` (a synthetic thermistor
  calibration with randomized and confounded plans, raw records with a
  saturated indication, an expired certificate, ordinary and York fits,
  inverse prediction, held-out validation with an extrapolation warning, an
  inconclusive tolerance decision, and the ranking of one calibration plus two
  repeats against ten repeats; ADR-0161).
- Added two measurement laboratories, `examples/thermal_correlation_measurement_lab.py`
  and `examples/imu_attitude_measurement_lab.py`. The thermal laboratory
  correlates the conductances of a two-node spacecraft network to thermocouple
  readings (first-order lag, offsets, a shared cold-junction reference kept as
  one source in a source graph, irregular acquisition), with and without the
  sensor model, shows steady-state confounding and its remedies, tests a
  held-out pulse and its coverage across seeds, propagates to the flight
  temperature with the backward Euler error kept apart, and compares sensor
  plans by Fisher and flight-temperature criteria. The IMU laboratory validates
  the Allan-family estimators on the SP 1065 suites and on white noise,
  characterizes a quantized gyro by its Allan deviation with intervals and noise
  identification, checks the static tilt geometry, shows that a common
  accelerometer scale error cancels from tilt, and tests a two-state attitude
  filter by NEES on held-out trajectories, with a white-noise-only model as the
  negative case. Equations EQ-MEAS-LAB-101 to 105; ADR-0161 amendment.
- `uncertis.uq.bayesian.type_a` (ADR-0148): the Bayesian reading of Type A
  evaluation of JCGM 101 clause 6.4.9 as `bayesian_type_a`,
  `reference_prior`, `credible_interval` and `bayesian_standard_uncertainty`
  (the `t` posterior with `n - 1` degrees of freedom, `None` or a refusal where
  the variance does not exist), the conjugate `NormalInverseGamma` update with
  an informative prior (`normal_inverse_gamma_prior`,
  `normal_inverse_gamma_update`, `mean_posterior`) and
  `type_a_comparison_table` of `u_GUM` against `u_Bayes` for small `n`
  (EQ-MEAS-GUM-020 to EQ-MEAS-GUM-022).
- `uncertis.engineering.risk.decision.value_of_information` (ADR-0150): EVPI and EVSI beyond the
  normal closed form: `normal_prior_value_of_information` (any accept value,
  quadrature with located kinks), `lognormal_value_of_information` (closed form
  or quadrature), `beta_binomial_value_of_information` (exact enumeration of a
  defect rate with a binomial sample), and `optimal_sample_size` with its
  beta-binomial and lognormal wrappers, which maximize EVSI minus cost over the
  sample size (EQ-MEAS-VOI-003 to EQ-MEAS-VOI-006). The quadrature reproduces
  `normal_value_of_information` and the FX-14 values to 1e-8 or better.
- **Model discrimination and tests of quantitative structure** (experimental,
  ADR-0163). `measurement.design.metrology.model_discrimination` scores a design by the expected KL
  divergence between the predictive laws of two linear-Gaussian models, with
  the sensor noise and a shared offset in the covariance, the T-optimality
  criterion in closed form, the exact best design on a candidate grid, the
  Bayes probability of correct selection (`Phi(d / 2)` for equal covariances,
  a seeded simulation with its Monte Carlo standard error otherwise), and the
  saturation of the divergence by a shared offset and its reduction by a
  quantizer. `measurement.comparison.quantitative_structure` counts the violations of
  independence, monotonicity, double cancellation and the Thomsen condition
  on a two-factor table of ordinal responses and reports how many violations
  a declared Gaussian noise model produces from an additive table, always
  with the statement that passing is evidence and not proof of interval
  structure. Formulas EQ-MEAS-DISC-001 to 005 and EQ-MEAS-QS-001 to 004. The
  decision record sets the policy that no novelty claim is made without a
  literature review; the other roadmap directions (R-A, R-B, R-C, R-E) are not
  started.
- Added `tests/test_measurement_fixture_coverage.py`, a contract test that
  every fixture of the measurement oracle catalogue appears in a repository
  test, that no test names an unknown fixture, and that the five trap
  fixtures are exercised on the trap; and `benchmarks/measurement.py`
  (`python benchmarks/run.py --suite measurement`), a quick and full
  benchmark of rows M01, M04, M08, M10, M14 and M18 of the validation matrix
  with predeclared budgets, errors against the oracle, Monte Carlo standard
  errors, wall times and evaluation counts, with `ADR-0162` recording the
  test tiers, fixture discipline, tolerance policy and release-gate results.
- `uncertis.measurement.calibration.calibration_eiv`: `orthogonal_distance_regression` for a
  general model with errors in both variables (per-point standard deviations and
  correlation or 2 by 2 covariances, coefficient covariance from the reduced
  normal equations in the York and scaled conventions, equal to `york_line` for a
  straight line), `multichannel_line_fit` for several channels calibrated against
  shared standards in one joint fit with `multichannel_inverse_prediction` and
  `joint_inverse_prediction`, and `calibrate_chain_response`, which returns a new
  `MeasurementChain` whose response stage carries the fitted coefficients and
  their covariance (ADR-0164).
- Added `uncertis.measurement.quality_control.unbalanced_studies` (ADR-0165): REML variance components of
  unbalanced crossed gauge studies with Satterthwaite-type intervals and a
  check against the ANOVA estimates in balanced designs; Shewhart X-bar/R,
  X-bar/S and individuals/moving-range charts whose constants `c4`, `d2` and
  `d3` are computed (log-gamma, quadrature of the range distribution) with
  Western Electric type run rules; limits of agreement with repeated pairs
  when the true value varies within an individual; a one-sided noninferiority
  test with a confidence bound and a random-effects meta-analysis report with
  `tau^2`, `I^2` and the prediction interval (EQ-MEAS-MSA-006 to
  EQ-MEAS-MSA-010, EQ-MEAS-INT-007 and EQ-MEAS-INT-008).
- **Futility, confidence sequences, dropout power and decision value**
  (experimental, ADR-0166). `measurement.design.sequential.futility`: group-sequential
  boundaries with a beta-spending futility boundary, binding or
  non-binding and one- or two-sided, with power, type I error with and
  without obeying futility and expected information by the recursive
  integration of the alpha-spending code (without a futility look the
  boundaries are the existing ones); a normal-mixture confidence sequence for
  a mean with known variance with its exact finite-horizon miscoverage and a
  seeded coverage simulation; and expected power and information of the
  balanced ANOVA and cluster designs after a declared dropout rate.
  `engineering.risk.decision.partial_evpi`: regression-based partial EVPI with a
  leave-one-out degree and a bootstrap standard error, nested Monte Carlo
  EVSI with a policy-evaluation companion and the closed-form bias study as
  the inner sample grows, and an accept, reject or retest decision with the
  expected loss of each action and the optimal regions. Every test number
  comes from a fixture of the measurement roadmap or a formula recomputed in
  the test.
- Slepian multitaper and moment-matched deviation intervals
  (`measurement.signal.multitaper`: `slepian_tapers`, `slepian_concentration`,
  `slepian_multitaper_psd`, `deviation_edf`, `deviation_interval`, ADR-0167,
  EQ-MEAS-SIG-018 to EQ-MEAS-SIG-020): the Percival-Walden tridiagonal tapers
  by Sturm bisection and inverse iteration with concentration eigenvalues, a
  multitaper density with the FX-10-PSD-WHITE normalization, and chi-square
  intervals of the modified, Hadamard and total deviations with degrees of
  freedom matched to the exact quadratic form of the estimator (not the
  SP 1065 formulae). Rauch-Tung-Striebel smoothing, a batch least-squares
  check, exact constant-velocity and first-order discretization and
  asynchronous multi-rate fusion (`measurement.estimation.multirate_fusion`: `rts_smoother`,
  `batch_gls_smoother`, `async_fusion`, `SensorMeasurement`,
  EQ-MEAS-FUS-011 to EQ-MEAS-FUS-014).
- Added `measurement.design.blocking.protocols`: seeded randomized complete block plans and
  Latin squares (cyclic square permuted in rows, columns and symbols, checked to
  be Latin), the Latin-square analysis of variance, and `ExperimentProtocol` and
  `RandomizationRecord` with SHA-256 fingerprints, reproduction from the seed and
  an audit (EQ-MEAS-DOE-011 to 014). Added `measurement.inference.missing_sensitivity`:
  delta-adjusted pooled means under MNAR with Rubin pooling, a tipping-point
  search for a declared conclusion and a reference normal imputer
  (EQ-MEAS-QC-013 and 014). Added `measurement.traceability.multi_parent_chains`:
  multi-parent calibration chains as a DAG with shared ancestors counted once
  and optional correlated own errors, and maximum-likelihood linear drift from
  a history with interval-censored out-of-tolerance entries (EQ-MEAS-TRC-004 and
  005; ADR-0168).
- Added `measurement.design.metrology.gain_estimators` (experimental): nested Monte Carlo,
  contrastive and Laplace estimates of the joint and offset-marginalized
  expected information gain of a measurement-aware design with the standard
  error, the declared bias direction and the closed form, and a seeded
  inner-budget bias study (`estimate_design_information_gain`,
  `exact_design_information_gain`, `inner_budget_study`); goal-oriented
  design that minimizes the posterior variance of a linear quantity of
  interest with the exact criterion and an exchange search, compared with the
  D-optimal design (`goal_oriented_variance`, `goal_oriented_exchange_design`);
  and exact designs with setup and changeover costs, the run order and total
  cost reported, an exact shortest run order and a full-enumeration check
  (`ChangeoverCosts`, `run_order_cost`, `best_run_order`,
  `changeover_exchange_design`, `enumerate_changeover_design`)
  (EQ-MEAS-DES-012 to EQ-MEAS-DES-017, ADR-0169).
- Observation records and provenance (ADR-0170): `core.ObservationBatch`,
  `DesignCandidate` and `ResultEvidence` with canonical JSON, SHA-256 digests
  and exact restriction of aligned fields and covariance;
  `core.SeedLineage` and `run_named_tasks` for deterministic seeds of
  named parallel tasks; `measurement.ExperimentRun`, `ProvenanceNode` and
  `ProvenanceGraph` whose digests change downstream with any input;
  `check_run_leakage` for calibration and validation splits by run;
  `rubin_pool_vector` for vector-valued multiple imputation;
  `false_alarm_study` for the false-alarm rate of the CUSUM and EWMA monitors
  under AR(1) data with Monte Carlo errors; and `read_indications_csv` now
  takes `limits=ResourceLimits(...)` (default limits apply: 16 MB, 200 000
  rows, 1 000 columns).
- Added: `measurement.signal.chain_stages` with `HeteroscedasticNoiseStage`, `OutlierMixtureNoiseStage` (closed-form moments and kurtosis, stable log density), `CrossChannelNoiseStage` (Cholesky covariance), `TemperatureResponseStage` (linearization in the quantity and the temperature), `HysteresisStage` (play operator with a declared initial memory) and `ExtendedMeasurementChain`, which reports the new capabilities and refuses a likelihood without a closed form (hysteresis with noise needs `path_known=True`, noise before a hysteresis is always refused); `workflow.chain_inverse` with `ChainForwardModel` and `chain_inverse_problem`, which turn a parameterized chain into the forward model, Gaussian noise covariance and prior of `InverseStudy`, checked against the closed-form linear-Gaussian posterior (ADR-0171).
- `uq.gum.functional` adds first-order and Monte Carlo propagation of a curve
  `y(t; x)` on a grid with its full covariance, sup-t simultaneous bands with
  their Monte Carlo standard error, and a first-order versus Monte Carlo
  comparison; `uq.bayesian.output` adds the predictive Student-t law of a
  linear output for common-variance normal-inverse-gamma inputs and the
  moments and seeded draws of independent t inputs; `measurement.inference.profile_likelihood_sbc`
  adds `profile_adapter` (likelihood-ratio and Wald intervals, flatness
  classification), `robust_fusion` (Student-t and two-component mixture
  by EM, with the generalized-least-squares result alongside) and
  `simulation_based_calibration` / `conjugate_normal_sbc` (rank statistics,
  chi-square uniformity test, tie handling). Equations
  `EQ-MEAS-GUM-023` to `EQ-MEAS-GUM-026` and `EQ-MEAS-FUS-015` to
  `EQ-MEAS-FUS-017` (ADR-0172).
- Dynamic calibration, filter covariance and deconvolution
  (`uncertis.measurement.dynamics.dynamic_calibration`, ADR-0173): the exact output
  covariance of an FIR filter and of a first- or second-order IIR filter in
  state-space form, with a full signal covariance, uncertain coefficients to
  first order and an uncertain initial state; the natural frequency, damping
  ratio and gain of a second-order sensor with their covariance from a step
  response or from sinusoidal gain and phase; and Tikhonov deconvolution of a
  known sensor with the discrepancy principle or generalized cross-validation,
  reporting the sampling covariance, resolution matrix and regularization bias
  separately, with the exact first-order inverse as the closed-form check.
- Added `workflow.studies` with `MeasurementStudy` (levels measured in the
  stated order, no design stage) and `ExperimentalStudy` (`design` checks a
  candidate against the constraints and the budget, `randomize` issues it with
  a randomized run order): facades over `ExperimentCampaign` that share its
  record and JSON round trip (ADR-0174). Added laboratory 4,
  `examples/structural_modal_measurement_lab.py`: periodic random excitation
  of a synthetic two-mass chain, H1 estimates by Welch and cross spectra, a
  two-mode modal fit weighted by the H1 random error, variance components of
  the mounting effect, stiffness updating with and without mode shapes, a
  held-out added-mass condition, and the negative cases of a model without the
  accelerometer mass and of the mirror-symmetric chain; equations
  EQ-MEAS-LAB-106 to EQ-MEAS-LAB-110 (ADR-0161 amendment).
- Added benchmark rows M02, M03, M05, M07, M09, M11, M12, M17, M19, M20, M21,
  M22 and M23 to `benchmarks/measurement.py` (multivariate and implicit GUM,
  gauge R&R, power and group-sequential boundaries, DFT and spectral density,
  covariance intersection and shared references, conformity risks, detection
  limits with simulated alpha and beta, ICC and kappa, scale
  meaningfulness and unit covariance, interpolation covariance and non-PSD
  pairwise matrices, attenuation and equivalence, calibration value and drift
  recalibration), each with predeclared budgets and wall-time ceilings, the
  error against the stored oracle with its resolution, Monte Carlo standard
  errors for the stochastic cases and evaluation counts; every new row runs
  in quick mode in `tests/test_measurement_benchmark.py`, and `ADR-0162`
  records the quick-run results in an amendment.
- `uncertis.measurement.calibration.calibration_bayes`: `structural_line_fit` (structural
  errors-in-variables line with normal true reference values, by maximum
  likelihood for a known variance ratio or known error variances, with the
  functional Deming slope and the factor-two variance relation), the classical
  and inverse estimators of an unknown reference value (`compare_inverse_estimators`,
  `estimator_error_study`), `bayesian_inverse_prediction` with a declared
  `InversePrior` (posterior mean, sd and interval on a grid),
  `dark_uncertainty_fit` (ML or REML extra between-standard variance reported
  beside the stated-only covariance) with `dark_uncertainty_posterior` and
  `dark_uncertainty_prior_sensitivity`, and `calibration_coverage_study` (seeded
  coverage of the inverse-prediction interval with its binomial Monte Carlo
  standard error) (ADR-0175).
- Added `measurement.quality_control.msa_intervals` (ADR-0176): the Q-profile confidence
  interval of the between-laboratory variance `tau^2` and a hierarchical
  Bayes consensus with a declared half-Cauchy, half-normal or uniform prior on
  `tau`; modified large-sample (Graybill-Wang type) intervals for the
  repeatability, gauge and total variance and percentile parametric bootstrap
  intervals for all components and gauge ratios of the balanced crossed gauge
  study, with simulated coverage reported in the tests; the nested gauge
  layout (parts nested in operators) with ANOVA components; and Phase I
  limits of a check-standard chart fixed for Phase II, with EWMA and CUSUM
  monitors started from the Phase I baseline.
- `uncertis.measurement.design.blocking.incomplete_blocks` (experimental) adds balanced incomplete block
  designs (all `k`-subsets, cyclic difference sets, affine planes of prime
  order, the BIBD check, a seeded randomization with a record, and the
  intrablock analysis with adjusted means and the efficiency factor),
  Graeco-Latin squares of prime order and order 4 (orders 2 and 6 refused)
  with a randomization and the four-way analysis of variance, extreme
  vertices and centroids of mixtures with lower and upper bounds in exact
  arithmetic, and CSV and Markdown run sheets carrying the protocol
  fingerprint. New equations EQ-MEAS-DOE-015 to EQ-MEAS-DOE-022, ADR-0177.
- Added `measurement.design.sequential.confidence_sequences`: the normal-mixture e-process for a mean with known variance with Ville stopping, an anytime-valid p-value and a seeded type I error check (EQ-MEAS-PLAN-015), Monte Carlo assurance for normal-mixture and Student t design priors with MCSE and the exact mixture closed form (EQ-MEAS-PLAN-016), and a sequential plan (alpha-spending or constant Pocock and O'Brien-Fleming boundaries) written into the `ExperimentProtocol` analysis text so the fingerprint fixes it before data (EQ-MEAS-PLAN-017) (ADR-0178).
- Added `measurement.data.interpretation_reports` (experimental, unreleased; ADR-0179): `ScientificObjective` and `InterpretationRecord` (canonical JSON, SHA-256 digest, a `ResultEvidence` for assumptions, scope, warnings and provenance, a validation label gated by `check_run_leakage`), `interpretation_from_equivalence` and `interpretation_from_noninferiority` (decision derived from the TOST or noninferiority result) and `interpretation_report` (Markdown); [EQ-MEAS-INT-009]. FX-13-NOT-EQUIVALENT carried through the record. Noninferiority and equivalence for a ratio of means or a difference of proportions, meta-regression and a leakage test beyond the run-level check are not started.
- Multi-parameter value of information and recalibration intervals from a
  fitted drift (`uncertis.engineering.risk.decision.multi_parameter`,
  `uncertis.measurement.traceability.drift_models`, ADR-0180): partial EVPI by regression on
  several parameters (a full quadratic or higher basis with a leave-one-out
  degree choice and a bootstrap error), EVSI by regression of the net benefit
  on summaries of simulated data, closed forms of both for a linear net benefit
  of independent normal inputs, a conformity decision as a
  `engineering.risk.DecisionProblem` with the value of a retest recorded in classes; and
  the longest recalibration interval from the predictive law of a fitted
  censored linear drift with its covariance, with a held-out check of the fit.
- Added laboratory 5, `examples/remote_sensing_measurement_lab.py`: a synthetic two-channel radiance grid with common calibration, spatially and channel-correlated structured and independent detector errors, propagated by the vector GUM and by correlated Monte Carlo draws to the area mean of a split-window quantity (inverse Planck law), with the independent-pixel answer beside the covariance answer (effective pixels, coverage over simulated realizations), the mean over valid pixels after saturation and masks, and gap filling and half-pixel resampling through a processing operator `P Sigma P^T` built on `interpolate_with_covariance`; reproduces FX-16-LAB25-BASELINES (u = 0.1795 against 0.11832 for independent pixels) and FX-09-INTERP-COV (0.158125); equations EQ-MEAS-LAB-111 to EQ-MEAS-LAB-115 (ADR-0161 amendment).
- NIST SP 1065 equivalent degrees of freedom as a named option next to the
  moment-matched value: `sp1065_edf`, `total_variance_edf` (Table 7 or the
  three-decimal coefficients, Allan value plus 2 for white and flicker PM) and
  `modified_total_variance_edf` (Table 8) in `measurement.allan_edf`; Greenhall's
  algorithm and the Hadamard limiting form are refused with `ValueError`
  (ADR-0182).
- **Time scales, reference frames and source records** (experimental,
  ADR-0183). `uncertis.measurement.convert_scale` converts between TAI, GPS and
  TT by documented fixed offsets (`ScaleOffsets`) and between UTC and the
  atomic scales only through a caller-supplied `LeapSecondTable`; a missing
  table, another epoch, a reading outside the table or inside an inserted
  second and any conversion from or to a relative experiment clock raise
  `ValueError` [EQ-MEAS-TIME-002], [EQ-MEAS-TIME-003]; `elapsed_converted`
  subtracts on a named scale. `FramedVector` carries a frame label and
  covariance, `add_framed` and `subtract_framed` refuse mixed frames, and
  `FrameRotation` (orthonormality and determinant checked) is the only frame
  change, with covariance `R S R^T` [EQ-MEAS-TIME-004].
  `MeasurementSource.canonical_json`, `digest` and `from_json` give a versioned
  canonical record that refuses unknown versions and fields [EQ-MEAS-SRC-002].
- Added benchmark rows M06, M15 and M16 to `benchmarks/measurement.py`
  (design of experiments: the NIST eddy-current factorial, the 2^(4-1)
  aliases, the 12-run Plackett-Burman and six-factor definitive screening
  designs, central composite and Box-Behnken counts and Lenth's margins;
  observed data: the StRD Norris and Pontius files and the NIST resistivity
  nested study, each refused unless its SHA-256 matches the fixture, with the
  printed level-1 discrepancy kept; end-to-end laboratories: the IMU Allan and
  SP 1065 checks and a held-out attitude filter, the thermal shared-reference
  graph, sensor-lag baselines and held-out sessions, and the structural
  baseline, stiffness update and held-out added mass), each with predeclared
  budgets (new entries `samples`, `filter_runs`, `replicates`, `lab_seeds` and
  `modal_seeds`) and wall-time ceilings, the error against the stored oracle
  with its resolution, Monte Carlo standard errors and evaluation counts, and
  thirteen negative cases (names ending in `-negative`) that must miss the
  oracle; `Case` gained `seed_key`. Quick mode runs them in
  `tests/test_measurement_benchmark.py`; M13 stays not run for want of a pinned
  public certificate sample, and the full run of the new rows has not been made
  (ADR-0162 amendment).
- Added `measurement.design.metrology.joint_calibration` (experimental, research directions R-A
  and R-B, linear-Gaussian case, no novelty claim): the effective variance,
  information gain and posterior variance of repeats and calibration readings
  of a shared offset or gain, the saturation of repeats, the crossover at which
  a calibration beats one more repeat, the optimal split of a budget under a
  linear cost with the critical budget and the integer optimum, and the net
  value of a design (FX-12-EIG-SHARED-OFFSET, FX-14-CAL-VS-REPEATS); the exact
  stacked Fisher information of a linear Gaussian state-space model with a
  shared offset and a first-order sensor lag, a time-domain sampling design by
  exhaustive search, a likelihood for the profile-likelihood adapter, and the
  infinite-horizon modal information in the time and the frequency domain
  (EQ-MEAS-DES-018 to EQ-MEAS-DES-023, ADR-0184).
- **Likelihood adapter, noise parameters and calibration coverage**
  (experimental, ADR-0185). `workflow.LikelihoodAdapter` builds the inverse
  problem and a `measurement.design.MeasurementAwareDesignProblem` from one measurement
  chain, so both read the same Jacobian and covariance and the design's
  expected information gain equals the information of the Laplace posterior in
  the linear-Gaussian case [EQ-WF-CHAININV-002];
  `workflow.NoiseInferenceProblem` takes noise parameters as inference
  variables with the log-determinant of `Gamma(theta)`, a Newton MAP and the
  Laplace covariance [EQ-WF-CHAININV-003]; `workflow.coverage_study` measures
  the coverage of the Laplace intervals on seeded synthetic records with its
  Monte Carlo standard error [EQ-WF-CHAININV-004]. Hysteresis and
  heteroscedastic stages stay refused. `ChainForwardModel` gains `jacobian`
  and `check_at`.
- Integrated quantities and the peak of a sampled curve in `uq.gum.curve_functionals` (ADR-0186): trapezoid and Simpson integrals as linear functionals `w^T y` with variance `w^T S w` for a full sample covariance, cross-covariance of two functionals and of a functional with the samples (`integral_of_curve`, `trapezoid_weights`, `simpson_weights`, `functional_cross_covariance`, `functional_sample_covariance`); sample maximum and three-point parabolic peak (time and value) with first-order covariance from derived vertex sensitivities, flags and stated reasons for ties, boundary peaks and non-concave triplets, and the covariance of the peak with an integral (`peak_of_curve`, `peak_functional_covariance`); a seeded Monte Carlo that re-selects the maximum (`peak_monte_carlo`) and coverage studies on a known curve (`peak_coverage_study`, `integral_coverage_study`); EQ-MEAS-GUM-027 to EQ-MEAS-GUM-029.
- Added `measurement.signal.theo1` (Theo1 deviation of NIST SP 1065 Section 5.2.15 from phase or frequency data, with the effective averaging time `0.75 m tau0`, the Table 12 bias factor and the Table 3 degrees of freedom of SP 1065) and `measurement.dynamics.arx` (ARX(na, nb) identification by Householder QR with residual variance, parameter covariance, Student-t intervals, a refusal of a rank-deficient regressor and a Schur-Cohn stability verdict of the estimated denominator) (ADR-0187, EQ-MEAS-SIG-028 to EQ-MEAS-SIG-033).
- Vector simulation-based calibration and prior power scaling: `measurement.inference.sbc_vector` ranks each component of a vector parameter and a scalar test quantity (the joint log density) with a stated Bonferroni family (`vector_sbc`, `conjugate_mvn_sbc`; a posterior with the right marginals and no correlation passes every component test and fails the joint density), and gives the closed-form power-scaled normal posterior with its derivatives and an importance-sampling estimate with Monte Carlo standard errors (`power_scaled_normal_posterior`, `power_scaling_importance`); `inference_ext.sbc_from_ranks` is the shared rank summary (ADR-0188, EQ-MEAS-FUS-018 and EQ-MEAS-FUS-019).
- Added `ExperimentCampaign.infer_bayesian` and `ExperimentCampaign.search_design`
  (experimental, ADR-0189). The first stores the normal-inverse-gamma posterior
  of the calibration line with an explicit prior in the event, the posterior
  covariance, credible intervals and the difference from the least-squares line
  as the prior goes flat; the second ranks candidate next calibration levels by
  information gain or by the posterior variance of a goal, records the ranking
  and the chosen level, and recommends to stop when none is affordable. Invalid
  inputs are recorded refusals; an unfavourable result is not. A resumed record
  recomputes both stages and refuses an edited number even when the event hashes
  are repaired (EQ-WF-CAMPAIGN-001 to 003).
- Experimental estimator studies and structured covariance for correlated
  functional measurements (ADR-0190): `measurement.design.metrology.joint_calibration` gains
  `eig_budget_study` (bias, variance, mean squared error and cost-normalized
  error of the nested and Laplace gain estimates over seeded replications),
  `design_ranking_probability` (how often an estimate orders two designs as the
  closed forms do) and `log_log_slope` (a measured slope, not a rate); and the
  new `measurement.inference.structured_covariance` offers diagonal-plus-low-rank (Woodbury
  and determinant lemma), block-diagonal and symmetric Toeplitz (Levinson)
  covariance with log-determinants checked against a dense Cholesky at 1e-10,
  `goal_variance` for a linear goal and a Hutchinson trace estimate with its
  sample standard error. The R-C study is set beside the orders of Theorems 1
  and 3 of Rainforth et al. (2018) as a measurement, not a proof. No novelty
  is claimed.
- Added `measurement.design.power.assurance`: assurance under a posterior-probability criterion (`P(theta > theta_0 | data) > gamma`, closed form from the normal law of the posterior mean), a width criterion (deterministic for known variance, chi-square law for an unknown variance) and a decision-loss criterion (two-action linear loss, closed form up to two bisection roots), each with a seeded simulation and Monte Carlo standard error, `NormalMeanPriors` for separate design and analysis priors, and a sample-size scan returning the smallest `n` with monotonicity flags (EQ-MEAS-PLAN-018 to EQ-MEAS-PLAN-021, ADR-0191).
- Betting and empirical-Bernstein confidence sequences and a t e-process
  (ADR-0192): `measurement.design.sequential.betting` adds the predictable plug-in
  Hoeffding and empirical-Bernstein confidence sequences and the fixed-time
  empirical-Bernstein interval for readings in `[0, 1]`
  (`hoeffding_confidence_sequence`, `empirical_bernstein_confidence_sequence`),
  the hedged capital (betting) confidence sequence on a grid of candidate
  means (`hedged_capital_confidence_sequence`, `hedged_capital_log_process`),
  and the scale-invariant t-test martingale and its closed-form confidence
  sequence for a Gaussian mean with unknown variance
  (`gaussian_t_log_e_process`, `gaussian_t_confidence_sequence`) with the
  paper's tuning scale for a planned sample size (`gaussian_t_tuning_scale`,
  `gaussian_t_tuned_radius_factor`) [EQ-MEAS-PLAN-030 to EQ-MEAS-PLAN-035].
- Added `multivariate_wald_d1`, `d1_degrees_of_freedom`, `MultivariateWaldTest`,
  `pool_chi_square_d2` and `PooledStatisticTest` to
  `uncertis.measurement.inference.imputation_vector`: the pooled multivariate Wald test
  `D_1` with the Li-Raghunathan-Rubin total variance `(1 + r_1) U_bar` and its
  `F` reference law with `nu_1` of equation (5.4), testable on a subset of the
  components, and the pooling `D_2` of `m` chi-square statistics with `r_2` and
  `nu_2` of equations (5.6) to (5.9), as printed in section 5.3 of van Buuren
  (2018); registry records `EQ-MEAS-QC-030` to `EQ-MEAS-QC-032` (ADR-0193).
  Reiter's small-sample degrees of freedom and the likelihood-ratio `D_3` are
  not implemented.
- `measurement.signal.greenhall_edf`: the Greenhall-Riley algorithm for the equivalent
  degrees of freedom of the first-difference, Allan, Hadamard, modified Allan,
  time and modified Hadamard variances (overlapped and nonoverlapped, white PM
  to random-walk FM), as the simplified truncated sum and as the full version
  with Tables 1 to 3 and the white-PM closed form (`greenhall_riley_edf`,
  `stability_variance_edf`, `greenhall_sw`, `greenhall_sx`, `greenhall_sz`,
  `GreenhallEdf`), checked against the printed example of the paper and the 45
  white-PM rows of NIST 1436 Table 4 (ADR-0194).
- `measurement.comparison.noninferiority` and `measurement.meta_regression`
  (ADR-0195, [EQ-MEAS-INT-019] to [EQ-MEAS-INT-021]): the constrained
  maximum-likelihood proportions and the Farrington-Manning score test of a
  difference of proportions against a margin with its inverted interval,
  the Wald, Agresti-Caffo, Hauck-Anderson and Newcombe intervals, the exact
  likelihood-score test and interval (the three examples of arXiv:2207.04372
  and the corner tables of arXiv:2205.03460 reproduced), and a
  mixed-effects meta-regression with DerSimonian-Laird type, ML and REML
  estimates of `tau^2`, `QE`, `QM`, the Knapp-Hartung adjustment and
  predictions (the BCG results of Viechtbauer 2010 reproduced).
- Kenward-Roger adjusted covariance, scaled F statistic and denominator
  degrees of freedom for REML linear mixed models (`stats.inference.kenward_roger_covariance`,
  `stats.inference.kenward_roger_test`, `stats.inference.KenwardRogerTest`, EQ-LMM-009,
  ADR-0196): covariance written as a sum of known matrices, restriction
  matrices of any rank, exact on the balanced split plot, balanced one-way
  and balanced random-coefficient (Hotelling) layouts; ML fits and boundary
  fits are refused.
- Digital calibration certificate reader and writer and the calibration-interval rules of ILAC-G24:2007 / OIML D 10:2007 (ADR-0197): `measurement.read_dcc`, `read_dcc_file` and `write_dcc` read and write the numerical results (`si:real` value, unit text, expanded uncertainty, coverage factor and probability) of `dcc:measurementResults`, refuse a DOCTYPE or entity declaration and an oversize document, and round-trip exactly [EQ-MEAS-TRC-008]; `staircase_step`, `staircase_history`, `usage_status` and `check_trigger` apply the staircase (Method 1), in-use time (Method 3) and in-service check (Method 4) rules with caller-supplied factors and bounds [EQ-MEAS-TRC-009], [EQ-MEAS-TRC-010]; the control-chart and statistical methods state no rule in the text and are listed as not implemented in `OIML_D10_METHODS`; benchmark row M13 reads the public PTB mass-set example when `UNCERTIS_DCC_SAMPLE` names a copy with the pinned SHA-256 and otherwise reports "not run: sample not supplied".
- `measurement.frames.leap_seconds` ships the IANA leap-second list (28 rows, the
  printed expiry 2027-06-28 and hash line; dates outside the validity are
  refused), parses ISO 8601 UTC strings with `23:59:60` only on leap-second
  days and explicit errors for local times and non-zero offsets, and
  `LeapSecondTable` accepts negative leap seconds with `allow_negative`;
  `measurement.frames.rotations` adds unit quaternions with Z-Y-X Euler angles and a
  gimbal-lock refusal, a `FrameGraph` that composes labelled links and
  refuses loops that do not close, and first-order covariance propagation of
  a small-angle attitude error to a rotated vector (ADR-0198).
- Standard errors and a Bayesian errors-in-variables line for the structural
  calibration model in `measurement.calibration.calibration_structural` (work package 05,
  ADR-0199): `structural_standard_errors` (delta method on the moment
  equations, matched to the inverse Fisher information to 6e-9 on FX-05-DEMING),
  `structural_bootstrap` and `structural_se_study` (seeded coverage of the
  delta, bootstrap-normal and bootstrap-percentile intervals with Monte Carlo
  standard errors), and `bayesian_eiv_line` (Gibbs sampler with latent
  reference values and conjugate full conditionals, each checked against grid
  normalisation of `eiv_log_joint`, with `effective_sample_size` and
  `bayesian_eiv_coverage_study`); EQ-MEAS-CAL-030 to EQ-MEAS-CAL-033.
- `measurement.design.blocking.crossover` (experimental): Williams crossover designs balanced for
  first-order carryover with a pair-count check, least-squares direct and
  carryover effects with exact variance factors, finite fields GF(q) for
  q = 2 to 9 and complete sets of mutually orthogonal Latin squares (so
  Graeco-Latin squares of orders 3, 4, 5, 7, 8 and 9; orders 6 and 10 refused
  with reasons), affine planes from them, and an exact resolvability search
  for block designs (ADR-0200).
- Added `measurement.dynamics.armax`: ARMAX(na, nb, nc) by extended least squares with the sandwich covariance of the final regressors and Jacobian, refusals for non-convergence, a `C` polynomial that is not minimum phase, noise-free data and rank deficiency; output-error OE(nb, nf) by Gauss-Newton on the simulation error with `s^2 (J^T J)^-1`; cascades of second-order sections built from zeros, poles and a gain, with the frequency response and the first-order covariance of magnitude and phase from a coefficient covariance, checked against Monte Carlo (ADR-0201, EQ-MEAS-SIG-050 to EQ-MEAS-SIG-055).
- Added `measurement.estimation.unscented_smoother` (`unscented_rts_smoother`,
  `unscented_weights`, `UnscentedSmoothed`: the additive unscented Kalman
  filter and the unscented Rauch-Tung-Striebel smoother as printed in
  Algorithm 4.3 of the Särkkä course booklet, equal to the linear
  smoother on a linear model and to the `inverse.filtering` implementation on a
  nonlinear one) and `measurement.estimation.fusion_student_t` (`student_t_fusion`,
  `student_t_log_likelihood`, `independent_blocks`, `solve_dof_equation`,
  `StudentTFusion`: robust fusion of blocks of correlated readings with
  Student-t errors, degrees of freedom estimated by expectation-maximization
  with a one-dimensional root, checked against a brute-force likelihood
  grid), EQ-MEAS-FUS-030 to 033 and ADR-0202.
- **Two-sided conformity, an optional retest and correlated items**
  (experimental, ADR-0203). `engineering.risk.conformity.two_sided` adds the measurement
  capability index with the conformance probability in `y` and `C_m` and its
  central band, the four joint outcomes of an inspection with the shares
  among accepted and rejected items, global risks for any prior density with
  the acceptance limit for a target consumer's risk (the printed
  ball-bearing example), the Bayes decision and the value of an optional
  second reading for a two-sided specification (exact expected loss by the
  bivariate normal distribution, retest region as intervals) and the
  Gaussian posterior, joint conformance probability and lot risks for two
  items with correlated errors. Checks: FX-14-JCGM106 resistors, bearings and
  the capability figures, FX-14-GLOBAL-RISK; the retest against quadrature
  and simulation, the pair against grid normalisation, quadrature and a
  simulation of lots.
- `measurement.signal.instrument_chain_influence` (the exact code law, moments and
  log-likelihood of a quantized reading through noise with a standard deviation
  `a + b |level|` or a mixture of shifted normal components, for the chains that
  end in a heteroscedastic or contaminated-normal stage and a quantizer; the
  play operator of half-width `h` with its state and time carried along a
  scan, the up and down branches `2 h` apart and a stage that declares the path
  so that the inverse adapters accept it; `y = g (1 + a (T - T0)) (1 + r t) x +
  c z + b` with its sensitivities and first-order variance and record
  covariance) and `workflow.chain_holdout` (`chain_holdout`: standardized
  prediction errors and the Mahalanobis statistic of a second run after a fit
  through the adapter; `noise_parameter_coverage`: seeded coverage of the
  Laplace intervals of chain and noise parameters), with EQ-MEAS-INST-010 to
  EQ-MEAS-INST-014 and ADR-0204.
- **Sonoluminescent parity, fold-over aliasing and inter-block information**
  (experimental, ADR-0205). `measurement.design.blocking.alias_tables`: the handbook
  numbering of effects (`nist_label`, `word_from_nist_label`), an alias-effect
  table with the effect of every confounded word, the ranking and the
  cumulative residual standard deviation (`alias_effect_table`), the
  reproduction of NIST/SEMATECH section 5.6.2 (mean 110.60625, `X1*X3` 70.0125,
  residual standard deviation 94.9 to 16.8, with the printed `X2` effect
  -78.6126, `X3` = 63.5 and the `X1 X5` coefficient of the prediction equation
  reported as not following from the data), the surviving and block-confounded
  defining words of a fold-over checked against a column comparison
  (`foldover_aliasing`, `empirical_alias_sets`; a full fold-over of the
  sonoluminescent fraction repeats its 16 runs), and intra-block, inter-block
  and weighted estimates of the treatment effects of a balanced incomplete
  block design with estimated or supplied variances (`interblock_analysis`,
  `interblock_weights`, `combined_contrast_variance`), equal to exact
  generalized least squares at the true weights and checked by seeded
  simulation.
- `measurement.dynamics.deconvolution_regularized`: Tikhonov deconvolution built from an impulse response with the regularization bias and the exact mean-squared-error decomposition for a known signal (`regularized_deconvolution`, `RegularizedDeconvolution`), the frequency-domain Wiener filter of stated signal and noise spectra for a circular convolution, equal to the Tikhonov estimate for white priors (`wiener_deconvolution`, `WienerDeconvolution`, `circulant_matrix`), and the first-order propagation of the impulse-response covariance into the deconvolved signal with the cross-covariance between the estimate and the coefficients (`uncertain_operator_deconvolution`, `UncertainOperatorDeconvolution`), checked against exact rational arithmetic, a dense Bayesian posterior, central differences and seeded Monte Carlo (ADR-0206, EQ-MEAS-SIG-060 to -063).
- `measurement.design.sequential.wald`: the item-by-item binomial sequential sampling plan of the NIST/SEMATECH handbook with its printed example and table for `n = 1` to `26` (`binomial_sequential_plan`, `sequential_plan_table`, `binomial_sequential_decide`), Wald's sequential test for a binomial proportion and for a normal mean with known variance with the approximate operating characteristic and average sample number from `E[exp(h Z)] = 1` (`binomial_wald_approximation`, `normal_wald_approximation`) and the exact outcome law and average sample number of the truncated test by enumeration and by recursive integration (`binomial_sequential_exact`, `normal_sequential_exact`, `normal_sequential_plan`, `normal_sequential_decide`), and a one-sided group-sequential plan with a conditional-power futility boundary and exact stopping probabilities (`conditional_power`, `conditional_power_futility_boundaries`, `one_sided_futility_plan`); the approximations are checked against the exact values and seeded simulation (ADR-0207).
- Added `measurement.estimation.cubature_smoother` (`cubature_rts_smoother`,
  `cubature_kalman_filter`, `cubature_expectation`, `cubature_unit_points`,
  `CubatureSmoothed`, `CubatureFiltered`: the third-order spherical
  cubature rule, the additive cubature Kalman filter and the cubature
  Rauch-Tung-Striebel smoother as printed in Algorithms 3.26, 3.27 and 4.8
  of the Särkkä course booklet, equal to the linear smoother at 1e-10 on a
  linear model and to the unscented smoother with `alpha = 1`, `beta = 0`,
  `kappa = 0` on a pendulum), `measurement.inference.sbc_thinning` (`thinning_rule`,
  `thin_chain`, `thinned_posterior_sampler`, `ThinningRule`: thinning of
  autocorrelated posterior draws by effective sample size for
  `stats.inference.simulation_based_calibration`, Algorithm 2 of Talts et al.
  Section 5.1; an AR(1) chain targeting a known posterior is rejected by the
  rank test without thinning, p = 1.3e-12, and not with it, p = 0.25) and
  `measurement.estimation.fusion_correlated` (`common_mode_covariance`,
  `assemble_block_covariance`, `correlated_gls_fusion`, `cholesky_t_fusion`,
  `cholesky_t_log_likelihood`: generalized least squares with correlation
  across sensors, and Student-t scale-mixture weights per whitened reading
  inside a correlated block, checked against brute-force maximisation and
  simulation), EQ-MEAS-FUS-040 to 045 and ADR-0208.
- `measurement.comparison.meta_heterogeneity` and `measurement.calibration.dark_uncertainty_tests`
  (experimental, ADR-0209, [EQ-MEAS-INT-030] to [EQ-MEAS-INT-032],
  [EQ-MEAS-CAL-040], [EQ-MEAS-CAL-041]): the Hedges, DerSimonian-Laird,
  Sidik-Jonkman, Paule-Mandel, ML and REML estimators of `tau^2` for the
  random-effects model (the REML results, the Q-profile interval, the 13-row
  leave-one-out table and the exact permutation `p = 0.0015` of the metafor BCG
  example reproduced), the Q-profile interval linked to the model with the
  limits of `I^2` and `H^2`, exact and sampled permutation tests of the mean
  and of moderators, the reference law `(1/2) chi^2_0 + (1/2) chi^2_1` of the
  likelihood-ratio statistic of a variance component on the boundary with a
  test of dark uncertainty for a consensus of laboratories and for a
  calibration line and a seeded null study, and dark uncertainty with
  uncertain reference values (the reference variance added to each laboratory,
  equal to the existing fit at zero).
- TDB, UT1, the Earth rotation angle and Greenwich mean sidereal time in
  `measurement.frames.earth_time` (work package 02, ADR-0210): `tdb_minus_tt` (the
  seven-term series of eq. 2.6 of USNO Circular 179, EQ-MEAS-TIME-020),
  `Ut1UtcTable` (linear interpolation of caller-supplied daily `UT1 - UTC`
  values, refusing readings outside the table, across a leap second and past
  the expiry of the leap-second list) with `ut1_epoch` and `delta_t_seconds`
  (eqs. 2.7 to 2.9, EQ-MEAS-TIME-021), `bulletin_a_ut1_minus_utc` (the
  prediction formula printed in IERS Bulletin A of 26 November 2026, which the
  bulletin says does not reproduce its predictions, EQ-MEAS-TIME-022),
  `earth_rotation_angle` (eqs. 2.10 and 2.11, with the printed rotation period
  86164.0989036903511 s and angular velocity 7.292115e-5 rad/s reproduced,
  EQ-MEAS-TIME-023), `greenwich_mean_sidereal_time` (eq. 2.12,
  EQ-MEAS-TIME-024), the interpolation variance (EQ-MEAS-TIME-025) and
  `utc_to_earth_time` with `u(theta) = omega u(UT1 - UTC)` checked against
  central differences and a seeded simulation (EQ-MEAS-TIME-026).
- Added `measurement.inference.imputation_lr`: `reiter_df` and
  `multivariate_wald_d1_reiter` (Reiter's small-sample denominator degrees of
  freedom of the pooled Wald test `D_1`, written from the expression of the R
  package `mitml`), `observed_data_df` and `barnard_rubin_df` (the observed-data
  and Barnard-Rubin degrees of freedom in the `mitml` form), and
  `likelihood_ratio_d3` with `LikelihoodRatioTest` (the Meng-Rubin `D_3` of
  equations (5.10) to (5.14) of van Buuren from caller-supplied
  log-likelihoods, with the warnings for `r_3 > 10` and a negative `D_3`);
  registry records `EQ-MEAS-QC-040` to `EQ-MEAS-QC-043` (ADR-0211). `D_3` equals
  `D_1` for a normal linear model with known variance (derived here); a seeded
  small-sample simulation rejects a true null at nominal 0.05 in 0.084 of the
  replicates with `nu_1` and 0.049 with Reiter's value. The printed `df2 =
  14.4` of the book's `D1()` output is not reproduced (the expression gives
  11.84).
- Added `workflow.LaboratoryWorkflow` and the registry `workflow.LABORATORIES`:
  laboratories 2 to 5 (thermal sensor lag, IMU tilt, two-mass chain, pixel-row
  area mean) run under the campaign states with an append-only hash-chained
  record, refusal of out-of-order stages, blocked events for invalid inputs,
  named-person approvals, JSON resume by replay, a Markdown report and a
  reproducibility fingerprint; every stage calls the existing laboratory
  functions, EQ-WF-LAB-010 to 014, ADR-0212.
- Added `uq.SourceLikelihood`, the Gaussian log-likelihood, gradient and
  information of a measured vector whose covariance is the shared-reference
  covariance of a `uq.SourceGraph` (with an optional registered change of
  variables of the data and its log-Jacobian), `uq.TransformationRegistry`
  with `uq.Transformation` and `uq.default_transformations` (named, versioned
  maps with Jacobians that refuse duplicate and unknown identifiers), and
  `uq.SourceGraphRecord` (canonical JSON of a source graph with per-node and
  graph SHA-256 digests that are verified on reading), EQ-MEAS-SRC-012 to 014,
  ADR-0213.
- **Conformity with non-normal errors, many correlated items, a vector retest
  and a stopping rule** (experimental, ADR-0214).
  `engineering.risk.conformity.nonnormal` adds specific and global consumer's and
  producer's risks when the measurement error is Student-t, rectangular or a
  scale mixture of normals (a normal prior, one-dimensional integrals; the
  normal error gives the existing results and a Student-t error with many
  degrees of freedom approaches them like `1 / nu`), the joint posterior of
  `k` items with correlated errors and the probability that all conform (one
  integral for an exchangeable correlation, seeded simulation with a standard
  error otherwise, equal to the bivariate result at `k = 2`), the retest value
  for a box specification with independent components (exact expected loss
  for one or two components read again, the component near a limit chosen,
  expected cost of the policy) and a one-step look-ahead stopping rule for a
  scalar two-sided decision with exhaustive backward induction on a grid as its
  comparison. Checks: FX-14-SPECIFIC-RISK and FX-14-GLOBAL-RISK with a normal
  error; closed forms for the rectangular and mixture errors, Simpson sums for
  the Student-t error and seeded simulation within four standard errors for
  every derived result; the retest against the scalar retest at one component
  and against simulation of the second readings and of the policy; look-ahead
  against backward induction at horizons one to six.
- `uq.pbox.intervals`: non-normal input laws for the curve Monte Carlo
  (rectangular, triangular, Student-t and the existing arcsine law,
  `propagate_functional_laws`, with the closed-form mean and covariance of a
  linear curve, `linear_curve_moments`, and a standardized comparison,
  `check_against_moments`), interval arithmetic with outward rounding
  (`Interval`, `natural_extension`, exact `monotone_range`, branch-and-bound
  `refine_range` and a seeded `monotonicity_violations` search), and
  discretised probability boxes (`PBox`, `pbox_from_law`, `pbox_envelope`,
  `pbox_from_interval`, `pbox_condense`) with sums and products of
  independent inputs (`pbox_sum`, `pbox_product`) and the Frechet bounds for
  any dependence (`frechet_cdf_bounds`), checked against FX-03-TYPEB, the
  exact sum and product of two uniform variables, closed-form Makarov bounds
  and seeded simulations; equations `EQ-MEAS-GUM-040` to `EQ-MEAS-GUM-045`
  (ADR-0215).
- `measurement.comparison.meta_heterogeneity_eb` (experimental, ADR-0216,
  [EQ-MEAS-INT-040], [EQ-MEAS-INT-041]): the Hunter-Schmidt estimators `HS`
  and `HSk` and the empirical-Bayes estimator `EB` of `tau^2` with the standard
  errors of the metafor 5.2-1 R source (EB equals the Paule-Mandel root; the
  exact bias and variance of `HS` checked by a trace identity and simulation),
  and a profile-likelihood confidence interval of `tau^2` under ML and REML
  with the boundary handled and every piece of a non-unimodal profile
  reported (dense-grid hull, closed-form equal-variance profile and seeded
  coverage with Monte Carlo standard errors).
- `measurement.quality_control.msa_bayes_arl` (experimental, ADR-0217, [EQ-MEAS-MSA-024],
  [EQ-MEAS-MSA-025], [EQ-MEAS-MSA-026]): a Gibbs sampler with inverse-gamma
  priors for the variance components of the balanced one-way and two-way
  crossed gauge models, with credible intervals for the components and the
  gauge ratios (every full conditional checked by grid normalisation, the
  one-way posterior against its exact marginal, and seeded coverage with
  Monte Carlo standard errors); a bootstrap of the gauge ratios that resamples
  parts as units, with the resampling of readings as the anti-conservative
  comparison; and the average run length of Shewhart and EWMA charts whose
  centre and standard deviation are estimated from `m` reference samples
  (conditional run length in closed form or by a Nystrom solution, averaged
  numerically, checked against seeded simulation and the known-parameter
  value as `m` grows).
- **Split-plot analysis with Kenward-Roger and second-order carryover designs**
  (experimental, ADR-0218). `measurement.design.blocking.kenward_roger`: a split-plot analysis of
  unbalanced layouts by REML with the whole plot as a random intercept and
  Kenward-Roger F tests of the whole-plot factor, the split-plot factor and
  their interaction on unweighted-mean contrasts, beside the naive test on the
  residual degrees of freedom (`analyze_split_plot_kr`, `SplitPlotKRFit`,
  `SplitPlotEffectTest`), equal to the classical split-plot analysis of
  variance in a balanced layout to 1.3e-10 (`classical_split_plot_anova`,
  `ClassicalSplitPlotTest`), with a seeded type I error of the whole-plot test
  of 6 of 120 for Kenward-Roger against 14 of 120 for the residual degrees of
  freedom; least squares for direct, first- and second-order carryover effects
  in exact rational arithmetic with variance factors equal to a dense
  generalized inverse (`analyze_crossover_carryover`, `CrossoverCarryoverFit`),
  extra-period and complete crossover designs and the counts of treatment pairs
  at lag 1 and 2 (`extra_period_design`, `complete_permutation_design`,
  `lag_balance`, `LagBalance`) (EQ-MEAS-DOE-050 to -053, ADR-0218).
- Bayesian errors-in-variables line with unknown error variances and replicate
  readings (`measurement.calibration.calibration_eiv_variances`): inverse-gamma priors on
  the variance of a reference and of an indication reading, conjugate Gibbs
  conditionals checked by grid normalisation, a coverage study of the slope and
  both variances, and equality with the known-variance sampler for a
  concentrated prior; a calibration line with uncertain reference values whose
  variance enters the indication as `b^2 r^2` and a single reference value
  shared by all standards or laboratories as a rank-one covariance term, with a
  consensus function that leaves the estimate and the between-laboratory
  variance unchanged and adds `s^2`, equal to the weighted line and to
  `consensus_with_reference_uncertainty` at zero reference uncertainty, and
  seeded studies of bias and coverage (ADR-0219).
- **Exponential-approach and hierarchical drift, Weibull time to
  out-of-tolerance and a cost-based recalibration interval** (experimental,
  ADR-0220). `measurement.traceability.drift_nonlinear`: the curve
  `a + b (1 - exp(-k t))` fitted by Gauss-Newton with delta-method intervals
  of the curve and of a new reading (`fit_exponential_drift`), and a
  random-intercept and random-slope model across instruments of one type with
  moment estimates of the variance components, the generalized
  least-squares type line, shrunk lines and their predictive variances
  (`fit_hierarchical_drift`, `DriftHistory`), equal to the dense mixed-model
  solution at 1e-10. `measurement.traceability.oot_survival`: a Weibull time to
  out-of-tolerance with right-censored calibration records by maximum
  likelihood (`fit_weibull_oot`, `fit_exponential_oot`,
  `weibull_loglikelihood`), the interval that keeps the in-tolerance
  probability above a target with an optional lower confidence limit and a
  policy maximum (`weibull_interval`), and the interval that minimizes the
  long-run cost rate of a stated renewal-reward cost model, exact through a
  gamma quantile with the case of no finite minimizer reported
  (`cost_optimal_interval`, `weibull_cost_rate`, `CostModel`), each checked
  against a dense solution, a likelihood grid, a numerical quadrature or a
  seeded simulation.
- `measurement.design.sequential.betting_without_replacement` and `measurement.design.sequential.betting_protocol` (experimental, ADR-0221,
  [EQ-MEAS-PLAN-050] to [EQ-MEAS-PLAN-053]): the without-replacement capital
  process, confidence sequence and hedged Theorem 4 sequence of Waudby-Smith
  and Ramdas (Section 5), the GRAPA and approximate GRAPA bets of Appendix B.2
  and B.3 against the conditional mean `m_t`, and a `BettingPlan` that records
  the inputs, the one-sided plan's efficacy and futility boundaries from
  `measurement.design.sequential.wald` and the seed of the sampling order in the
  `ExperimentProtocol` fingerprint (martingale property and coverage by exact
  enumeration of all orders of small populations, exact rational arithmetic,
  the Newton-step identity between the two bets, the large-population limit
  against the with-replacement code and a seeded coverage simulation).
- Added pure-error cases to benchmark row M06 (`pure-error-replicated-eddy`,
  `pure-error-ccd-centre-points`, the seeded `pure-error-simulation` and the
  `pure-error-unreplicated-negative` trap), a `tracemalloc` peak per row
  reported beside the wall time (`rows` in the JSON, `peak KiB` in the
  printed table, `--no-memory` to skip it) and `--newer` to run the rows added
  after the first full run at full size; the whole set runs in the test suite
  only with `UNCERTIS_SLOW=1` (ADR-0222).
- The equation of the equinoxes, apparent and local sidereal time and polar
  motion in longitude in `measurement.frames.sidereal_time` (work package 02,
  ADR-0223): `lunisolar_arguments` and `mean_obliquity_arcsec` (eqs. 5.19 and
  5.12 of USNO Circular 179, EQ-MEAS-TIME-030), `nutation_in_longitude_arcsec`
  with the first 30 of the 1365 printed IAU 2000A terms, reproducing the
  circular's worked term 6 (eqs. 5.15 and 5.16, EQ-MEAS-TIME-031),
  `equation_of_equinoxes_arcsec` with the nine printed complementary terms
  (eq. 2.14, EQ-MEAS-TIME-032, checked against an independent evaluation and
  against the equation of the origins of eq. 6.2),
  `greenwich_apparent_sidereal_time`, `local_sidereal_time` and
  `sidereal_times` (eqs. 2.13 and 2.15, EQ-MEAS-TIME-033),
  `polar_motion_longitude_degrees` and `polar_motion_latitude_degrees` (eqs.
  2.16, 6.20, 6.21, checked against the full rotation matrices,
  EQ-MEAS-TIME-034) and `wobble_matrix` with `tio_locator_arcsec` (eqs. 6.12 to
  6.15, EQ-MEAS-TIME-035).
- `measurement.tv_reconstruction` and `measurement.dynamics.model_order`: total-variation regularized reconstruction of a sampled signal, denoising or deconvolution with an impulse response or a matrix, by an alternating-direction iteration with an exact solve on the found sign pattern, with its subgradient certificate computed from the estimate alone, the closed form for noiseless piecewise-constant data and the stated difference from the Tikhonov path (`tv_reconstruction`, `tv_certificate`, `tv_piecewise_constant_solution`, `tv_objective`, `TvReconstruction`, `TvCertificate`), and order selection of ARX and ARMAX models by AIC, BIC and the final prediction error on a common set of residuals, with refused candidates listed (`select_arx_order`, `select_armax_order`, `order_criteria`, `OrderSelection`, `OrderCandidate`, `OrderCriteria`), checked against the exhaustive rational optimum, the optimality conditions, an exact normal-equation solve and seeded selection rates against the asymptotic overfit probability (ADR-0224, EQ-MEAS-SIG-070 to -074).
- Initial positive, monotone and convex sequence estimators of the asymptotic
  variance of a Markov chain (the convex one is Equation 1.19 of Geyer's
  chapter in the Handbook of Markov Chain Monte Carlo, the other two defined
  by the same recipe), with the greatest convex minorant, the ordering convex
  <= monotone <= positive, the effective sample size and the thinning step and
  thinned sampler for simulation-based calibration that use them
  (`measurement.inference.initial_sequence`, EQ-MEAS-FUS-050 and 051), and a fifth-degree
  fully symmetric cubature rule for Gaussian integrals with `2 n^2 + 1` points,
  derived by moment matching and exact for every monomial of degree five, with
  the additive cubature Kalman filter and Rauch-Tung-Striebel smoother built on
  it (`measurement.estimation.cubature_fifth_degree`, EQ-MEAS-FUS-052 and 053, ADR-0225).
- `measurement.comparison.meta_multilevel` (experimental, ADR-0226,
  [EQ-MEAS-INT-050], [EQ-MEAS-INT-051], [EQ-MEAS-INT-052]): a three-level
  random-effects model (estimates nested in studies, two variance components,
  closed-form `O(n)` likelihood, analytic scores, ML and REML, derived here,
  checked against the dense `n x n` likelihood, finite differences, grids, the
  two-level reduction at a zero within-study component and seeded bias and
  coverage with Monte Carlo standard errors) and a multivariate random-effects
  meta-analysis with known within-study covariance matrices and an
  unstructured or diagonal between-study matrix (generalized least squares and
  likelihood checked against the dense `kp x kp` solution at 1e-10, an
  unbiased linear moment estimator and ML and REML fits, equal to the separate
  univariate analyses when all correlations are zero, with seeded
  simulation).
- Conformity decisions with a finite budget of readings, an unknown noise
  variance and skewed errors (`engineering.risk.conformity.stopping`, ADR-0227): the
  cost-optimal stopping policy of a finite problem by backward induction with
  its policy table, exact policy evaluation and seeded simulation, checked
  against every action table and every policy tree of small problems; a
  normal-inverse-gamma state with conjugate updates, the Student-t conformity
  probability and optimal stopping on its two-dimensional state, approaching the
  known-variance results as the prior concentrates; and a skew-normal reading
  error with closed-form specific risks for a normal prior and global risks by
  quadrature, equal to the normal results at zero shape (FX-14-SPECIFIC-RISK,
  FX-14-GLOBAL-RISK).
- Intervals for nested and destructive gauge layouts and a consensus value with
  correlated laboratory effects (ADR-0228): `satterthwaite_interval`,
  `share_interval`, `nested_gauge_intervals` (Satterthwaite intervals for the
  repeatability, part, operator, gauge and total variances and Wald-inversion
  intervals for their shares), `destructive_gauge_study` and
  `destructive_gauge_intervals` (exact chi-square and `F` intervals for the
  within-batch variance and the batch share, the repeatability declared not
  identified and bounded unless a repeated study is given) in
  `measurement.quality_control.msa_nested_destructive`, and `correlated_consensus` and
  `group_effect_covariance` (generalized least squares for grouped laboratory
  effects, equal to `consensus_value` at zero correlation, with the coverage of
  the analysis that ignores the correlation) in `measurement.comparison.consensus_correlated`
  (EQ-MEAS-MSA-030 to 034), checked against dense projection matrices, exact
  rational algebra and seeded coverage.
- Quasi-Monte Carlo, control-variate and importance-sampling estimators for the
  measurement gain study (`uncertis.measurement.design.metrology.variance_reduction`,
  experimental, ADR-0229): randomized Halton or shifted-lattice estimates over a
  standard normal vector with an error estimate from independent replicates, a
  multi-control estimator with fitted coefficients and the closed-form residual
  variance, plain and self-normalised importance sampling with the effective
  sample size, the exact-inner outer integrand of a linear-Gaussian design's
  gain with two control variates, and an error study over seeds with error
  ratios; formulas derived here and checked against closed forms, brute force
  and seeded simulation, no novelty claim and no rate claim (EQ-MEAS-DES-036 to
  EQ-MEAS-DES-040).
- **Bounded mixtures, a Graeco-Latin square of order 12 and crossover trials
  with random subjects** (experimental, ADR-0230).
  `measurement.design.blocking.mixture_crossover`: lower pseudo-components and Scheffe fits
  on a mixture region with lower and upper bounds, equal to the fit in the
  original components through an exact rational map of the coefficients
  (`to_pseudo_components`, `from_pseudo_components`, `pseudo_coefficient_map`,
  `fit_scheffe_bounded`, `BoundedScheffeFit`), a candidate set of extreme
  vertices, facet centroids and the overall centroid checked against a
  brute-force enumeration of every vertex from every choice of active bounds
  (`enumerate_vertices_bruteforce`, `bounded_mixture_candidates`,
  `BoundedMixtureCandidates`); Graeco-Latin squares of composite order by the
  direct product of orthogonal pairs, order 12 as 3 x 4 with every one of the
  144 symbol pairs counted once, and orders that are 2 modulo 4 (6, 10, 14)
  refused with the reason (`graeco_latin_square`,
  `graeco_latin_direct_product`, `prime_power_factors`,
  `count_graeco_latin_pairs`, `GraecoLatinCount`); a crossover analysis with
  random subject effects by REML, equal to the fixed-subject least squares of
  the direct and period effects to 2.2e-16 when every subject has the same mean
  of every coded effect column (a Williams design without carryover) and
  different, with the exact spread reported, when carryover is modelled, with a
  seeded type I error of 7 of 160 (`analyze_crossover_random_subjects`,
  `RandomSubjectCrossoverFit`, `compare_with_fixed_subject_ls`,
  `FixedSubjectComparison`, `subject_mean_spread`) (EQ-MEAS-DOE-060 to -064,
  ADR-0230).
- `uq.pbox.operations`: probability boxes of a function that is monotone in
  each argument for independent inputs (`pbox_monotone`, with the named cases
  `pbox_quotient`, `pbox_minimum` and `pbox_maximum`), distribution-function
  bounds under any dependence from the Frechet inequalities with only
  evaluations of the function (`dependency_bounds`, `quotient_dependency_bounds`,
  `product_dependency_bounds`; equal to `frechet_cdf_bounds` for the sum and
  the product), closed-form bounds of the minimum and the maximum
  (`minmax_cdf_bounds`), and tighter bounds of a product under positive and of
  a quotient under negative quadrant dependence; checked against the extremes
  over every permutation and every joint table of a grid on discrete laws
  (equal to 1e-12), the exact laws of the quotient, product (independent,
  comonotone, Farlie-Gumbel-Morgenstern), minimum and maximum of uniform
  variables, and ten seeded copulas; equations `EQ-MEAS-GUM-050` to
  `EQ-MEAS-GUM-053` (ADR-0231).
- Interval-censored calibration records and a Brownian drift of the error
  (`measurement.traceability.oot_interval_brownian`, ADR-0232): a Weibull fit of the time to
  out-of-tolerance from records that say the crossing lies between two checks
  (`IntervalOotRecord`, `interval_record_from_checks`, `fit_interval_weibull`;
  equal to `fit_weibull_oot` for exact and right-censored records, with a
  covariance and a hand-off to `weibull_interval`), maximum-likelihood drift
  and diffusion of an instrument error from calibration histories
  (`fit_brownian_drift`), the probability of staying inside two tolerance
  limits up to a time by the two-barrier first-passage law
  (`brownian_stay_probability`, image and eigenfunction series) and the
  interval that keeps it above a target with a delta-method lower limit
  (`brownian_interval`), with EQ-MEAS-TRC-030 to EQ-MEAS-TRC-033.
- **Detection delay of control charts under serial dependence** (experimental,
  ADR-0233). New module `measurement.quality_control.monitor_delay_ar1`:
  `ewma_arl_ar1` and `cusum_arl_ar1` give the average run length of the
  two-sided EWMA and the upper one-sided CUSUM when the readings are a
  stationary Gaussian AR(1) process, `ewma_delay_ar1` and `cusum_delay_ar1` the
  conditional expected delay `E[T - tau | T > tau]` of a sustained mean shift
  that starts after `tau` in-control readings, and `ewma_residual_delay` and
  `cusum_residual_delay` the same for a chart of the one-step prediction errors
  for a known autocorrelation, whose in-control run length is the independent
  one and which sees a persistent shift `delta` as `delta (1 - phi) /
  sqrt(1 - phi^2)` after the first changed reading. The integral equation of the
  pair (statistic, last noise value) is solved by a Nystroem method with
  Chebyshev interpolation and Gauss-Legendre quadrature (derived here,
  EQ-MEAS-QC-050 to 053); it equals the extrapolated Brook-Evans chain at zero
  autocorrelation, a Simpson solution at `lambda = 1` and seeded simulations of
  `EwmaMonitor` and `CusumMonitor` within the Monte Carlo error at positive and
  negative autocorrelation. The two-sided CUSUM, an estimated autocorrelation
  and a steady-state delay are not implemented.
- Noise parameters as inference variables and a stochastic aging rate
  (`measurement.signal.instrument_chain_inference`, ADR-0234): `level_statistics` and
  `fit_variance_function` maximize the likelihood of a variance function
  `a + b x^2` from repeated readings at several levels (Fisher scoring in the
  interior, closed-form boundary maxima for `a = 0` and `b = 0`, the boundary
  reported), `wald_interval`, `profile_slope_interval` and
  `slope_interval_coverage` give the Wald and profile-likelihood intervals of
  the slope and a seeded coverage study; `StateProcess`, `AgingModel`,
  `aging_filter`, `predict_aging` and `simulate_aging_record` filter a
  sensitivity and aging rate that are random walks or mean-reverting processes
  with a Kalman filter in Joseph form (the dense Gaussian conditioning to 1e-10
  and, at zero process variance, the deterministic linear aging model to 1e-12)
  and predict the sensitivity to a later date. EQ-MEAS-INST-020 to
  EQ-MEAS-INST-023.
- Lot-level conformity risks of several items and a requirement report
  (`engineering.risk.lot.correlated`, `engineering.risk.lot.report`, ADR-0235): the consumer's
  and producer's risks of a lot of `k` items with correlated true values and
  correlated measurement errors, from rectangle probabilities of normal vectors
  by separation of variables along the Cholesky factor (a tensor
  Gauss-Legendre rule with an error estimate while the dimension allows it, a
  fixed Korobov lattice beyond), with independent items factorised into blocks;
  equal to the two-item results at `k = 2` (differences below 3e-14), to the
  single-item stored values at `k = 1` (FX-14-GLOBAL-RISK) and to the product of
  single-item risks at zero correlation, checked at `k = 3` and `k = 5` against
  a two-factor integral and by seeded simulation within four standard errors; and
  a `RequirementReport` that records the specification, rule, guard band,
  measured value, uncertainty, decision, specific, global and lot risks and
  method names with a stable text and a SHA-256 digest, checked for determinism
  and for sensitivity to every field (FX-14-SPECIFIC-RISK, FX-14-GLOBAL-RISK).
- Added `measurement.design.ParameterGaussianModel` (the Fisher information, log-likelihood
  and score of a Gaussian model whose covariance depends on the parameters, as
  functions of the parameter), `measurement.design.fixed_covariance_model` (the model of a
  `uq.SourceLikelihood`, equal to its information) and `measurement.design.rank_designs`
  (D and A ranking of candidate designs), and `workflow.source_inverse_problem`
  with `workflow.SourceInverseProblem`, `workflow.SourceForwardModel` and
  `workflow.SourceInverseRun` (a source likelihood as the problem of an
  `InverseStudy`, with a normalized log-likelihood equal to the source one and
  a recorded MAP run that hashes the source graph record and the data),
  EQ-MEAS-SRC-020 to 023, ADR-0236.
- The other bets of Appendix B of Waudby-Smith and Ramdas in `uncertis.measurement.design.sequential.betting_variants` (ADR-0237): the lower bound on the wealth (`lbow_bet`, `lbow_hindsight_bet`, `lbow_log_lower_bound`), the online Newton step as printed and with the ascent sign (`BetSpec`, `appendix_b_bets`, `appendix_b_log_capital`), diversified, grid and hedged grid Kelly capitals (`dkelly_log_capital`, `gkelly_log_capital`, `hgkelly_log_capital`), the confidence-boundary bets (`conbo_log_capital`, `conbo_confidence_sequence`) and their confidence sequences by grid inversion (`appendix_b_confidence_sequence`), each with or without replacement (EQ-MEAS-PLAN-060 to EQ-MEAS-PLAN-064). Every capital is a martingale by exact enumeration at 1e-14, the sets cover over all 720 orders of a six-point population, and the printed ONS-m update is reported as moving against the data.
- **Time-domain covariance of an IIR cascade and timing uncertainty**
  (experimental, ADR-0238). `measurement.dynamics.iir_cascade_covariance`: the
  sensitivity recursion of the output of a cascade of second-order sections to
  the coefficients of every section (derived here), the time-domain output
  covariance `J U J'` with an optional independent input covariance, the
  cross-covariance with the coefficients and the joint covariance
  (`cascade_sensitivity`, `cascade_covariance`, `CascadeCovariance`), checked
  against central differences of a direct-form recursion, the response
  covariance of `cascade_frequency_response`, dense products and a seeded
  simulation. `measurement.dynamics.timing_uncertainty`: first- and second-order bias
  and covariance of a delay or of independent jitter from the signal
  derivatives, the exact Gaussian-error moments of a sum of sinusoids with the
  attenuation factor and the delay phase uncertainty, and the exact spectral
  derivative and fractional shift of a periodic band-limited record
  (`timing_error_moments`, `sinusoid_timing_moments`, `sinusoid_samples`,
  `jitter_amplitude_factor`, `delay_phase_uncertainty`, `spectral_derivative`,
  `periodic_shift`, `Sinusoid`, `TimingMoments`), checked against quadrature,
  exact shifting and simulation.
- Added `measurement.non_additive_kalman_filter` and
  `measurement.non_additive_rts_smoother` (Gaussian filters and smoothers for
  noise inside the transition and observation maps by state augmentation, with
  the third-degree cubature, unscented or fifth-degree rule, as a product rule
  that equals the additive smoothers when the noise is additive or the booklet's
  joint rule), `measurement.augmented_transform`, `measurement.gaussian_rule`
  with `measurement.GaussianRule`, and `measurement.exponential_decay_covariance`,
  `measurement.exponential_correlation`, `measurement.ar1_index_covariance` and
  `measurement.ar1_correlation` (exponential distance-decay and AR(1)-in-index
  covariance across readings, checked to be positive definite and ready for
  `correlated_gls_fusion`), EQ-MEAS-FUS-060 to 063, ADR-0239.
- Added `measurement.design.metrology.nonlinear_gain` (experimental): the expected
  information gain of a linear model with a general noise covariance, a
  covariance builder from standard deviations, a correlation matrix and a
  shared offset, and the adapter for a measurement-aware problem
  (`gaussian_information_gain_general_noise`, `correlated_noise_covariance`,
  `exact_correlated_design_gain`); linearized, Gauss-Newton Laplace and nested
  Monte Carlo gain of a nonlinear forward model with correlated noise, with
  the standard error and the declared bias (`linearized_correlated_gain`,
  `laplace_correlated_gain`, `nested_correlated_gain`,
  `NonlinearGainEstimate`); and the exact cheapest run order under
  level-dependent changeover costs by dynamic programming over the counts of
  the distinct runs (`LevelChangeoverCosts`, `RampCost`,
  `level_run_order_cost`, `best_level_run_order`) (EQ-MEAS-DES-050 to
  EQ-MEAS-DES-055, ADR-0240).
- `measurement.comparison.noninferiority_ratio` and `measurement.data.leakage_permutation`
  (experimental, ADR-0241, [EQ-MEAS-INT-060], [EQ-MEAS-INT-061],
  [EQ-MEAS-INT-062], [EQ-MEAS-INT-063], [EQ-MEAS-INT-064]): a score test of a
  ratio of two proportions against a margin ratio (higher or lower is better)
  with the null-restricted maximum-likelihood proportions from a quadratic
  equation, equal to the Rao score statistic and, at a margin of 1, to the
  pooled test of equal proportions, and the exact size of the test by
  enumeration over a grid of null proportions (0.0290 at 12 and 12 subjects
  with a margin ratio of 0.8, 1/8 for the 1 x 1 table by hand); and a
  permutation test of the mean error of groups seen in training against groups
  never seen, exact by full enumeration or seeded, to detect information
  shared between training and test folds, with exact size and power by
  enumeration of a small discrete design and seeded power on a leaky and a
  clean design (all derived here and checked by independent routes).
- ISO 8601 week dates, the basic format and time stamps with a UTC offset
  (`measurement.frames.time_calendar`, ADR-0242): `iso_week_date`, `date_from_week` and
  `weeks_in_iso_year` equal `date.isocalendar` and `date.fromisocalendar` for
  all 73414 days of 1900 to 2100; `parse_iso8601_date`, `format_iso8601_date`
  and `parse_iso8601` read and write the extended and the basic layout (never
  mixed) of calendar dates, week dates and times with an offset `Z`, `+hh`,
  `+hh:mm` or `+hhmm`; an `OffsetReading` converts to UTC by shifting the
  minute so that the second 60 of the 27 leap-second days of the shipped IANA
  table is read and written in other zones (2016-12-31T23:59:60Z is
  2017-01-01T05:29:60+05:30), with `offset_text_to_tai` and
  `tai_to_offset_text` for round trips through TAI; the calendar rules are
  classical and were not read, and layouts that were not read are refused.
  And a clock model between a relative clock and an absolute scale
  (`measurement.frames.clock_model`, ADR-0242): `fit_clock_model` fits offset, rate
  and drift by weighted or generalised least squares (equal to an exact
  rational solution at 1e-12), `ClockModel.to_absolute` converts a reading
  with the propagated uncertainty and an extrapolation flag, `to_relative`
  inverts it and `elapsed_absolute` gives the time between two readings with
  the shared parameters, checked by finite differences and a seeded coverage
  simulation of 4000 refits. EQ-MEAS-TIME-040 to EQ-MEAS-TIME-045.
- A smoother, estimated variances of the aging model and a variance fit from
  rounded readings (`measurement.signal.instrument_chain_estimation`, ADR-0243):
  `aging_smoother` is the Rauch-Tung-Striebel recursion on the output of
  `aging_filter` (the dense Gaussian conditioning to 1e-10, a pseudo-inverse
  for a singular predicted covariance); `fit_aging_variances` maximizes the
  innovations likelihood over the process variances of the sensitivity and the
  rate and the noise variance (any subset, zero process variances reported as
  boundary estimates) and `aging_variance_intervals` and
  `aging_variance_study` give Wald intervals on the log scale and a seeded
  study of bias and coverage; `quantize_readings`, `code_log_likelihood` and
  `fit_variance_from_codes` fit the variance function `a + b x^2` from codes
  with the interval probabilities of the rounding (the continuous fit as the
  step goes to zero, a grid with golden-section level means) and
  `quantization_bias_study` compares it with fitting the rounded values as
  readings. EQ-MEAS-INST-030 to EQ-MEAS-INST-034. The aging model with
  rounded readings is not implemented.
- Scale priors other than the conjugate one and nonlinear Bayesian propagation
  of an output posterior (ADR-0244): `scale_prior_posterior`,
  `power_prior_posterior`, `ScalePrior`, `half_normal_prior`,
  `half_cauchy_prior`, `uniform_prior`, `log_uniform_prior`,
  `ScaleMixturePosterior` and `gauss_legendre_rule` in
  `uq.bayesian.scale_priors` (the posterior of the mean of normal readings
  under a flat prior on the mean and a half-normal, half-Cauchy, uniform or
  log-uniform prior of the standard deviation as a scale mixture integrated
  over `log sigma`, with distribution function, quantiles, interval, sampling,
  moments reported as `None` when they do not exist, and the log-uniform limit
  equal to the reference `t` law) and `propagate_quadrature`,
  `propagate_sampling`, `coverage_study`, `shortest_interval`,
  `PiecewiseLinearCdf`, `OutputPosterior`, `SampledOutput` and `CoverageStudy`
  in `uq.bayesian.nonlinear` (quadrature moments and shortest coverage interval
  of a nonlinear function of one or two input posteriors, sampling for any
  number of inputs, and a seeded frequentist coverage study)
  (EQ-MEAS-GUM-060 to 065), checked against closed `t` and Cauchy laws, a
  dense two-dimensional grid, the linear propagation of the posterior moments,
  an exhaustive interval scan, importance and direct sampling within Monte
  Carlo standard errors.
- Variance components of unbalanced nested studies and operators in a
  destructive layout (ADR-0245): `fit_nested_reml`, `nested_restricted_loglik`,
  `nested_score_information`, `nested_reml_study`, `NestedRemlFit` and
  `NestedRemlStudy` in `measurement.quality_control.msa_unbalanced_nested` (restricted maximum
  likelihood of two-stage and three-stage layouts with any numbers of readings
  and cells, by Fisher scoring on the log variances with the expected REML
  information, boundary estimates reported without interval, Wald intervals on
  the log scale, equal to the ANOVA estimates and their exact variances for a
  balanced layout) and `destructive_operator_study`,
  `simulate_destructive_operator_study`, `DestructiveOperatorStudy` and
  `DestructiveOperatorSimulation` in `measurement.quality_control.msa_destructive_operators`
  (expected mean squares and moment estimators for operators crossed with
  batches and parts nested in batches, the part and repeatability components
  separated only by a repeated study) (EQ-MEAS-MSA-040 to 044), checked
  against the dense restricted likelihood in exact rational arithmetic, dense
  projection matrices and seeded simulation.
- Partially balanced incomplete blocks and inter-block recovery in
  `measurement.design.blocking.partially_balanced_blocks`: group divisible designs with two
  associate classes (transversal and cyclic constructions verified by counting
  concurrences, the information matrix and its two efficiency factors, equal to
  the balanced results when the two concurrences are equal), the intra-block
  analysis of any connected incomplete block design with blocks of unequal
  size, and the combined estimate that recovers inter-block information with
  the block variance ratio estimated by REML, equal to the dense generalized
  least-squares solution at the estimated ratio to 1.3e-14, with a seeded
  comparison of the variances (ADR-0246, EQ-MEAS-DOE-070 to -076).
- **Steady-state delay and estimated autocorrelation for charts under AR(1)
  readings** (experimental, ADR-0247). New module
  `measurement.quality_control.monitor_steady_ar1`: `ewma_steady_delay_ar1` and
  `cusum_steady_delay_ar1` give the limit of the conditional expected delay for
  a change after a very long in-control run, as the mean delay under the
  quasi-stationary law of the in-control chain (left Perron vector by power
  iteration, derived here), and `ewma_residual_steady_delay` and
  `cusum_residual_steady_delay` the same for a chart of one-step prediction
  errors, which at zero autocorrelation is the steady-state delay of independent
  readings. `lag_one_estimate_law`, `ewma_limit_for_arl_ar1`,
  `cusum_limit_for_arl_ar1`, `ewma_estimated_phi_study` and
  `cusum_estimated_phi_study` give the distribution of the in-control run length
  when the limit is designed with an autocorrelation estimated from a Phase I
  record (mean, standard deviation, quantiles and false-alarm rate by
  Gauss-Hermite quadrature over the sampling law of the estimate), and
  `ewma_limit_correction` and `cusum_limit_correction` the additive correction
  of the limit that makes the mean run length or the mean false-alarm rate equal
  the target (EQ-MEAS-QC-060 to 063). The results equal the extrapolated
  Brook-Evans chain at zero autocorrelation, the conditional delay after 150
  readings, a Simpson solution for the Shewhart chart and seeded simulations
  within the Monte Carlo error. The two-sided CUSUM, a joint estimate of the
  baseline with the autocorrelation and a correction that depends on the
  estimate are not implemented.
- Conformity of a bivariate measurand with an elliptical or polygonal tolerance
  and acceptance region in `uncertis.engineering.risk.regions.bivariate`:
  `ConvexPolygon`, `Ellipse`, `region_probability` (a one-dimensional integral
  of conditional normal probabilities, equal to the box rule for a rectangle at
  1e-10), `region_specific_risk`, `region_global_risks` (nested integral over
  the acceptance region) and `guard_banded_region` (the tolerance region
  shrunk about its centre until the largest specific consumer's risk on the
  boundary meets a target), checked against a closed form for a circle, fan
  and polar quadratures, the lot risks at `k = 2`, FX-14-GLOBAL-RISK and
  FX-14-SPECIFIC-RISK and seeded simulation (ADR-0248).
- A Brownian drift read with noise and replacement at an age
  (`measurement.traceability.oot_noisy_replacement`, ADR-0249): the log-likelihood of noisy
  readings from the innovations of a Kalman filter (equal to the dense Gaussian
  likelihood and, at zero noise, to `brownian_loglikelihood`), maximum-likelihood
  drift, variance rate and noise variance with boundary labels
  (`fit_noisy_brownian`, `noisy_brownian_filter`), the probability of staying
  inside the tolerance for a horizon given the filtered state
  (`filtered_stay_probability`), and the long-run cost rate and optimal age of
  age replacement of a Weibull time to out-of-tolerance with downtime and
  failure-consequence costs (`AgeReplacementCosts`, `age_replacement_cost_rate`,
  `optimal_replacement_age`, `simulate_age_replacement`), with EQ-MEAS-TRC-040
  to EQ-MEAS-TRC-044.
- Fisher information of parameters in the transition, the process covariance
  or the noise covariance of a linear Gaussian state-space model in
  `inverse.filtering.state_space_information` (`StateSpaceParameterModel`): the exact
  information from the differentiated Kalman recursion and the second moment of
  the derivative of the filter mean, equal to the dense stacked Gaussian
  information at 1e-15 relative on four cases, with the score and
  log-likelihood of a record, and D- and A-optimal choice of reading times or
  sensor (`sampling_schedules`, `rank_state_space_designs`) checked against
  brute force over all 20 schedules of three readings among six steps
  (ADR-0250).
- Added `measurement.frames.rotation_uncertainty` with
  `rotate_with_attitude_uncertainty_second_order`, which gives the mean shift
  `(S - tr(S) I) y / 2` and the covariance of a rotated vector with Gaussian
  angle errors to second order (the terms of degree four from the Gaussian
  fourth moments, in the target or source frame, with an optional vector
  covariance) together with the first-order covariance and the size of its
  error; `UncertainLink` and `propagate_through_links`, which carry a point
  through a chain of frame links, each a rotation and a translation with
  uncertain parts, independent or correlated between links, to first and to
  second order by truncated polynomials and exact Gaussian moments; and
  `PropagatedPoint`. Checked against nine- and seven-node Gauss-Hermite
  quadrature of the exact rotation (second-order covariance error 9.2e-5
  against 2.9e-3 at first order, ratios 62.9 and 15.6 when the angles are
  halved), a seeded simulation and the first-order function (ADR-0251,
  EQ-MEAS-TIME-050 to 053).
- Matrix-gain multichannel calibration in `measurement.calibration.calibration_matrix_gain`
  (`matrix_gain_fit`, `matrix_gain_inverse_prediction`,
  `matrix_gain_coverage_study`): least-squares gain matrix and offset with the
  Kronecker covariance, the weighted inverse prediction of several quantities
  with first-order uncertainty including that of the gain and offset and a joint
  ellipsoidal region, equal to the scalar calibration for one channel at 1e-13,
  checked against a dense central-difference Jacobian (5.9e-9) and a seeded
  coverage study (0.948 with MCSE 0.0070), and a functional prior for the
  calibration line in `measurement.calibration.calibration_functional_prior`
  (`functional_calibration_posterior`, `functional_prior_study`): the line plus a
  squared-exponential Gaussian-process deviation integrated out, with the
  posterior of the curve and the inverse prediction, equal to the Bayesian line
  at zero deviation variance (1e-14), checked against dense Gaussian
  conditioning (2.6e-11) and by draws from the prior (ADR-0252).
- Split-plot optimal design in `measurement.design.split_plot.d_optimal` (the
  generalized-least-squares information with a known whole-plot variance ratio,
  equal to the dense computation to 6.4e-15 and to the completely randomized
  criterion at ratio zero, and a coordinate exchange over hard-to-change and
  easy-to-change factors that reached the enumerated optimum of all 19683 and
  4096 designs of two small cases) and the generalized word-length pattern,
  generalized resolution and minimum aberration of nonregular two-level designs
  in `measurement.design.factorial.word_length_pattern` (equal to the ordinary word-length vector
  of regular fractions, and to direct enumeration of column products for the
  12-run Plackett-Burman design, resolution 11/3, and its projections)
  (ADR-0253, EQ-MEAS-DOE-080 to -085).
- `measurement.signal.spectral_adaptive` and `measurement.dynamics.timing_calibration`: the Thomson adaptive weighting of the multitaper estimate with its fixed-point iteration and effective degrees of freedom (classical form, not read from the paper), the exact expected eigenspectrum of a stationary process with the autocovariance and spectrum of an autoregression, and a sine fit with known frequencies with the first- and second-order bias and covariance of its coefficients, amplitudes and phases under a delay or jitter, carried to the gain, phase, static gain and time constant of a first-order system from an input and an output record (`adaptive_combine`, `adaptive_multitaper_psd`, `adaptive_weight_squares`, `eigenspectrum_expectation`, `ar_autocovariance`, `ar_spectrum`, `sine_fit`, `sine_fit_timing_effect`, `dynamic_calibration_timing_effect`, `AdaptiveSpectrum`, `SineFitTimingEffect`, `DynamicCalibrationTimingEffect`), checked against FX-10-PSD-WHITE, the existing multitaper, `stats.timeseries.arma_autocovariance`, exact shifting, quadrature over the delay and seeded simulation (ADR-0254, EQ-MEAS-SIG-090 to -094).
- `measurement.inference.likelihood_subspace` and `measurement.estimation.bias_drift`: the
  likelihood-informed subspace of a linear-Gaussian problem (the generalized
  eigenproblem of the data-misfit Hessian against the prior by a Jacobi
  eigensolver, the low-rank posterior covariance equal to the dense posterior
  at 1e-10 when every direction is kept, the trace, relative Loewner and
  Foerstner error of the truncated covariance as a function of the rank checked
  against dense pencils, the averaging kernel and resolution of each
  parameter) and a fast sensor with a random-walk bias fused with a slow
  reference by an augmented-state Kalman filter (equal to the dense Gaussian
  conditioning of all states at 1e-10, seeded coverage 0.963 of the bias
  interval and 0.313 when the drift is ignored) (ADR-0255).
- Score confidence interval for a ratio of two proportions in
  `measurement.comparison.ratio_interval` (`ratio_score_interval`): the set of ratios not
  rejected by the constrained-estimate score test, with the zero-count tables
  in closed form and the statistic at both ends equal to the critical value at
  1e-9, and exact coverage over a grid of proportions by enumeration
  (`ratio_interval_coverage`, minimum 0.9275 and mean 0.9528 at 12 per group);
  and a simultaneous band for the mean of curves on a common grid in
  `measurement.inference.functional_band` (`simultaneous_mean_band`) with the critical
  value from a seeded studentized wild bootstrap or the Gaussian maximum, whole
  curve coverage 0.956 against 0.95 and the pointwise band 0.769 over 160
  seeded data sets (ADR-0256).
- Covariates and several failure modes for interval-censored out-of-tolerance
  records (`measurement.traceability.oot_covariates_modes`, ADR-0257): an
  accelerated-failure-time Weibull fit with a log-linear covariate effect on
  the scale, held coefficients and a covariance
  (`fit_covariate_weibull`, `covariate_weibull_loglikelihood`; equal to
  `fit_interval_weibull` when every coefficient is held at zero), and
  independent latent Weibull failure modes from cause-specific interval
  likelihoods with the mode known or not (`ModeRecord`,
  `fit_competing_weibull`, `competing_loglikelihood`) with the cumulative
  incidence of each mode (`mode_cumulative_incidence`), with EQ-MEAS-TRC-050
  to EQ-MEAS-TRC-052.
- Added `measurement.frames.date_forms` with `parse_ordinal_date`,
  `format_ordinal_date`, `ordinal_date`, `date_from_ordinal_date`,
  `days_in_year` and `OrdinalDate` for ISO 8601 ordinal dates (`YYYY-DDD` and
  `YYYYDDD`), and `parse_reduced_date`, `format_reduced_date`,
  `month_interval`, `year_interval` and `DayInterval` for the reduced
  precisions `YYYY-MM`, `YYYY` and the century `YY` as closed intervals of
  days, checked against `datetime` and `calendar` over every day of 1900 to
  2100; and `measurement.frames.clock_steps` with `fit_stepped_clock_model`,
  `SteppedClockModel` and `ExtrapolatedTime`, a clock model with a separate
  offset after each known step and a shared rate and drift, with the size of
  each step and a prediction error that adds `q h^3 / 3` of a random-walk
  frequency to the parameter uncertainty beyond the comparisons. The fit
  equals an exact rational GLS solution to 6.9e-15 in the parameters and
  5.6e-14 in chi-squared, equals `fit_clock_model` without steps, and in 3000
  seeded refits the extrapolation interval covers 0.9453 against 0.598 for
  the parameter uncertainty alone (ADR-0258, EQ-MEAS-TIME-060 to 063).
- Non-normal readings in the Bayesian evaluation and correlated input
  posteriors (ADR-0259): `location_posterior`, `LocationPosterior`,
  `rectangular_posterior`, `RectangularPosterior`, `ErrorLaw`,
  `student_t_errors`, `laplace_errors`, `LocationPrior`, `flat_location_prior`
  and `normal_location_prior` in `uq.bayesian.nonnormal` (the posterior of a
  location from Student `t`, Laplace and rectangular readings with a known
  scale or a scale prior and a flat or normal prior of the location, as a
  mixture over quadrature nodes of `log sigma` with distribution function,
  quantiles, shortest interval and sampling, moments reported as `None` when
  they do not exist, the exact rectangular posterior with the closed form for
  power priors of the half-width, and the normal limit of the `t` posterior)
  and `gaussian_joint_posterior`, `joint_posterior_from_samples`,
  `straight_line_posterior`, `GaussianJointPosterior`, `gauss_hermite_rule`,
  `propagate_correlated_quadrature`, `CorrelatedOutput`,
  `propagate_correlated_sampling` and `propagate_joint_samples` in
  `uq.bayesian.correlated` (a Gaussian joint posterior from a covariance,
  uncertainties with a correlation matrix, joint draws or a straight-line
  calibration, propagated through a model by tensor Gauss-Hermite quadrature
  for one to three inputs and by sampling) (EQ-MEAS-GUM-070 to 076), checked
  against closed forms for one reading, an independent dense grid, the normal
  limit, the lognormal and Isserlis moments, the law of propagation with
  correlation and seeded samplers within Monte Carlo standard errors.
- Estimated within-group correlation and intervals for the destructive layout with operators (`measurement.comparison.consensus_group_reml`, `measurement.quality_control.msa_destructive_intervals`, ADR-0260): `fit_group_correlation_consensus` and `group_restricted_loglikelihood` estimate the between-laboratory variance and the within-group correlation of laboratories in groups by restricted maximum likelihood with the Sherman-Morrison block form (the restricted likelihood equal to the dense formula within 1.8e-15 and to the likelihood of explicit contrasts within 2.0e-15, the consensus equal to `correlated_consensus` at the estimated pair) and `destructive_operator_intervals` gives Satterthwaite and modified large-sample intervals for the components, the variance of a reading and the non-batch sum of operators crossed with batches (the within interval equal to the exact chi-square interval, seeded coverage 0.948 to 0.963 for the single components and 0.883 for the Satterthwaite interval of the non-batch sum).
- **Rebalanced betting portfolio and power of unbalanced designs**
  (experimental, ADR-0261). `measurement.design.sequential.betting_rebalanced`: the sequentially
  rebalanced portfolio of Appendix B.8 of Waudby-Smith and Ramdas, equation
  (48), with portions given by bet strategies (`srp_log_capital`), by the
  constant-bet grid of gKelly (`srp_grid_log_capital`) or by a rule that
  returns the weights and bets of every step (`srp_log_capital_from_rule`), a
  tilt between full and no rebalancing, the predictable weights
  (`srp_weights`) and its grid confidence sequence
  (`srp_confidence_sequence`), with and without replacement
  [EQ-MEAS-PLAN-070, EQ-MEAS-PLAN-071]. `measurement.design.power.mixed_unbalanced`: the
  generalized least squares variance and exact known-variance power of the
  treatment contrast of a two-arm random-intercept design with unequal
  cluster sizes (`unbalanced_contrast_variance`,
  `unbalanced_known_variance_power`) and its simulated power under a
  missing-at-random dropout analysed by the REML fit, with the Monte Carlo
  standard error, the mean estimate and the retained sample size
  (`MarDropout`, `simulate_unbalanced_mixed_power`) [EQ-MEAS-PLAN-072,
  EQ-MEAS-PLAN-073].
- `measurement.signal.multitaper_line_jackknife`: the harmonic F-test of a sinusoid in coloured noise from the Slepian eigencoefficients (statistic, `F(2, 2K - 2)` p-value in closed form, critical value, estimated amplitude, phase and noise level, `harmonic_f_test`, `harmonic_f_pvalue`, `harmonic_f_critical`, `HarmonicFTest`), the noncentral power with its noncentrality (`harmonic_f_power`, `harmonic_noncentrality`) and the delete-one-taper jackknife of the log multitaper estimate with Student-t intervals (`jackknife_log_estimate`, `jackknife_multitaper_psd`, `JackknifeEstimate`, `JackknifeSpectrum`), derived here as classical forms not read and checked by exact regression identities, closed forms, seeded size and power and seeded coverage of AR spectra (ADR-0262, EQ-MEAS-SIG-100 to -102).
- Conformity risks of a measurand in three or more components with ellipsoidal
  regions in `uncertis.engineering.risk.regions.ellipsoid` (`Ellipsoid`,
  `ellipsoid_probability` by the map of the ellipsoid to a ball and the bounded
  chi-square series of `stats.multivariate.gaussian_ball_probability`, equal to the
  ellipse integral at `k = 2` and to the chi-square law for a sphere and a
  centred isotropic law, and `ellipsoid_specific_risk` for a flat or normal
  prior) and the value of a retest of a scalar decision in
  `uncertis.engineering.risk.conformity.retest` (`RetestProblem`, `retest_costs`,
  `retest_region`, `retest_value`: the expected cost of deciding now against
  deciding on the posterior after one more reading, one integral over the
  predictive law of the second reading, with the region of first readings where
  it pays and the value of the option), checked against a section integral of
  one dimension less at `k = 3` to `6`, the bivariate normal closed form of
  `two_sided_retest_value`, nested integration and seeded simulation,
  FX-14-SPECIFIC-RISK and FX-14-JCGM106 (ADR-0263, EQ-MEAS-CONF-060 to
  EQ-MEAS-CONF-063). Global risks of an ellipsoidal acceptance region are not
  provided.
- `measurement.design.information.frequency` (experimental): the exact finite-horizon
  Fisher information of the coefficients of an ARX or output-error transfer
  function with stationary ARMA noise and a zero-mean stationary random input
  (`TransferFunctionModel.information`, with `ArmaNoise`, `arma_input` and
  `multisine_input`), the frequency-domain information per sample and the gap
  of the scaled exact information to it (`asymptotic_information`,
  `convergence_gaps`), the score and log-likelihood of one record, and the D
  and A ranking of candidate input spectra with every frequency set of a
  multisine (`rank_input_spectra`, `multisine_frequency_sets`); the exact
  information equals the dense joint Gaussian information to 5.2e-15 on four
  cases, and the best input at six samples (a three-line multisine) differs from
  the best in the limit (low-pass filtered noise) in the example (ADR-0264,
  derived here, no novelty claim).
- Uncertain influence inputs through the inverse study of a chain and an aging
  model fitted from rounded readings (`workflow.chain_inverse_inputs`,
  `measurement.signal.instrument_chain_rounded_aging`, ADR-0265): `UncertainInput`,
  `input_sensitivities` and `input_noise_covariance` name temperature,
  pressure or loading with a standard uncertainty and a given or differenced
  sensitivity; `chain_input_inverse` returns the plain `InverseStudy`, the
  derivative of its MAP in the inputs, the propagated covariance
  `C0 + A U A'`, a second study with the input covariance in the noise (the
  marginal covariance, equal to the closed-form Gaussian posterior for a
  linear response) and the variance share of each input, with a seeded Monte
  Carlo that re-solves the MAP for every draw and a seeded replication study
  of the plain, propagated and marginal intervals;
  `rounded_aging_log_likelihood` and `rounded_aging_derivatives` give the
  interval likelihood of codes of a step under the linear aging model with its
  analytic score and Hessian, `fit_rounded_aging` its maximum with standard
  errors (or with a given noise), `least_squares_aging` the unrounded and the
  naive fit, and `rounded_aging_study` a seeded comparison of bias and
  coverage. EQ-MEAS-INST-040 to EQ-MEAS-INST-044. Inputs that vary from
  reading to reading, correlated inputs and a stochastic aging state with
  rounded readings are not implemented.
- Errors in the reference vectors of the multichannel gain model and estimated
  scales of the functional calibration prior (ADR-0266, experimental):
  `measurement.calibration.calibration_gain_eiv` (`eiv_gain_fit`, `EivGainFit`,
  `eiv_gain_negative_log_likelihood`, `eiv_gain_gradient`,
  `eiv_gain_expected_information`, `eiv_gain_observed_information`,
  `eiv_gain_inverse_prediction`, `eiv_gain_coverage_study`,
  `EivGainCoverageStudy`) fits `y = G xi + b + e` with measured reference
  vectors `x = xi + d` of known covariance by the joint likelihood of the
  gain, the offset and the true vectors (`(1/2) sum r' S^-1 r` with `S =
  Sigma_e + G Sx G'`, Newton solver, closed-form gradient and observed and
  expected information, inverse prediction with the errors-in-variables
  covariance); it equals `matrix_gain_fit` at zero reference covariance
  (7.5e-16) and the York and Deming lines for one channel, reproduces
  FX-05-DEMING (within 2.5e-11) and matches a dense joint Hessian (2.5e-10);
  `measurement.calibration.calibration_functional_scales`
  (`functional_log_marginal_likelihood`, `functional_log_marginal_gradient`,
  `estimate_functional_scales`, `FunctionalScaleFit`,
  `functional_inverse_with_estimated_scales`, `ScalePlugInInverse`,
  `functional_scale_study`, `FunctionalScaleStudy`) estimates the variance and
  length scale of the squared-exponential deviation by the marginal likelihood
  (Gaussian or restricted, gradient checked by finite differences at 4.8e-7,
  optimum checked against a grid) and measures by seeded simulation the
  coverage lost by plugging them in (curve interval 0.920 against 0.980 in 250
  draws); [EQ-MEAS-CAL-070] to [EQ-MEAS-CAL-077].
- `measurement.design.split_plot.ai_criteria` (experimental): the A criterion and the I
  criterion (the exact average prediction variance over a box region, from the
  moment matrix of the polynomial model terms) of a split-plot design with a
  known whole-plot variance ratio, equal to a dense generalized-least-squares
  computation to 1.5e-13 and to the completely randomized values at ratio zero,
  a coordinate exchange for A, I or D checked against the enumerated optima of
  two small cases, split-split-plot layouts with three variance strata (closed
  form information, D criterion and generalized-least-squares fit equal to the
  dense matrices to 1e-15, with the split-plot results as the reductions), the
  expected mean squares of the balanced three-way layout checked against dense
  quadratic-form expectations, and a seeded simulation of the variance of the
  fixed-effect estimates (ADR-0267, EQ-MEAS-DOE-090 to -095).
- **Two-sided CUSUM run lengths and a joint AR(1) baseline with an estimation-aware limit** (experimental, ADR-0268). New module `measurement.quality_control.monitor_two_sided`: `cusum_two_sided_arl` and `cusum_signal_probabilities` follow the pair of one-sided statistics jointly for independent readings with separate allowances and thresholds, or one side alone, and give the run length and `P(RL <= t)`; `combine_one_sided_arls` and `cusum_two_sided_arl_combined` check the classical combination of the two one-sided run lengths (not read), which equals the joint chain to rounding in most cases tried and is off by up to 6.7 percent in a seeded sweep of lattice charts with a small threshold; `cusum_lattice_arl` and `cusum_lattice_signal_probabilities` solve integer-reading charts exactly in rational arithmetic and equal an exhaustive walk over every path (`3^9` and `5^7` paths). The joint chain equals the library's symmetric chain and one-sided chains to 1e-12 and agrees with seeded runs of `CusumMonitor` within the Monte Carlo error. New module `measurement.quality_control.monitor_baseline_ar1`: `fit_ar1` estimates the mean, marginal variance and coefficient of a stationary AR(1) record jointly by the exact Gaussian likelihood (closed-form profile, analytic score, standard errors from the observed information), equal to the dense Cholesky likelihood to 1.4e-15 and to a likelihood grid, and `known_parameter_cusum_limit`, `bootstrap_limit_multiplier`, `cusum_limit_curve` and `estimated_baseline_chart` design the Phase II limit for a false-alarm probability within a horizon, with a bootstrap multiplier that allows for the estimated baseline, and `estimated_baseline_false_alarm_study` gives the seeded unconditional rate (at 40 baseline readings 0.4205 for the plug-in limit and 0.1365 for the corrected limit against 0.1; at 200 readings 0.1967 and 0.0927). The two-sided CUSUM under AR(1) readings and an EWMA limit that depends on the estimated baseline are not implemented (derived here, no novelty claim; EQ-MEAS-QC-070 to 076).
- `measurement.inference.posterior_sensitivity` and `measurement.estimation.bias_dynamics`: the local
  sensitivity of the posterior mean and covariance of a vector parameter to a power
  on the prior or the likelihood and to an epsilon contamination (the derivatives
  `Cov(f, u)` and `E[(f - m)(g - m)(u - ubar)]` from weighted draws or quadrature
  nodes with influence-function standard errors, equal to the closed-form
  derivatives of a conjugate normal model at 1e-12 and to differences of directly
  evaluated Student t posteriors, equal to the existing scalar results in one
  dimension, with finite reweighting checked against the exact mixture posterior)
  and a mean-reverting (Ornstein-Uhlenbeck) or linearly trending sensor bias in the
  multi-rate fusion by an augmented-state filter with the exact discretization
  (equal to the dense Gaussian conditioning of all readings at 1e-12, to the
  random-walk bias model when the reversion time is infinite, with a seeded study of
  the cost of a misspecified bias model, coverage 0.915 against 0.305 for a constant
  bias) (ADR-0269).
- Gain with an unknown noise scale and whole-plot changeover costs
  (`measurement.design.metrology.unknown_scale`, ADR-0270, experimental): the expected
  information gain of a linear-Gaussian measurement whose noise covariance is
  known up to a scale with an inverse-gamma prior, in closed form from the
  multivariate t predictive law, by one-dimensional quadrature and by nested
  Monte Carlo, with the ranking of designs by gain minus a cost per run, and
  an exchange and an exhaustive search for D- and A-optimal designs whose
  run order pays a cost when a hard-to-change factor changes, under a budget
  on the cost and on the number of whole-plot transitions.
- Time-varying covariates and a cure fraction for interval-censored
  out-of-tolerance records and age replacement when a failure is found at a
  periodic check (`measurement.traceability.oot_cure_checked`, ADR-0271): a Weibull
  proportional-hazards fit with a covariate that is constant between known
  change times, interval, exact and right-censored records and an optional
  constant or logistic cure fraction (`CovariatePath`,
  `covariate_path_hazard`, `tv_cure_weibull_loglikelihood`,
  `tv_cure_weibull_scores`, `fit_tv_cure_weibull`; equal to
  `fit_interval_weibull` with the coefficients held at zero and to
  `fit_covariate_weibull` for covariates that do not change in time), and
  the expected cycle, the cost rate and the optimal age of replacement at an
  age or at the first check after a failure (`CheckedReplacementCosts`,
  `checked_expected_cycle`, `checked_age_replacement_cost_rate`,
  `optimal_checked_age`, `simulate_checked_age_replacement`; equal to the
  classical age replacement for continuous checks), with EQ-MEAS-TRC-060 to
  EQ-MEAS-TRC-063.
- `measurement.frames.attitude_trajectory` and `measurement.frames.posix_time_zone`
  (experimental): a frame whose Z-Y-X attitude angles are polynomials in time
  with uncertain coefficients (`AttitudePolynomial`), the rotated vector with
  its first-order covariance at a time, the equivalent small-angle covariance
  and the angular velocity in the target or the source frame with its
  covariance (`rotate_at_time`, `attitude_error_covariance`,
  `angular_velocity_at`), equal to the static first-order function at 6.7e-16
  and with a covariance error that falls by 4.00 per halving of the coefficient
  scale against exact quadrature; and daylight-saving rules from POSIX
  time-zone strings with the `Mm.w.d`, `Jn` and `n` date forms
  (`parse_posix_tz`, `PosixTimeZone`, `TransitionRule`), the offset in force at
  an instant, the transitions of a year and the conversion of a local reading to
  UTC with ambiguous and nonexistent readings flagged (`local_to_utc`,
  `LocalResolution`), equal to the standard library `zoneinfo` at 1852592 hourly
  comparisons for Berlin, Dublin, London, Athens, New York, Sydney, Auckland and
  Nuuk over the years their rule holds and to a day-by-day evaluation of every
  date form (ADR-0272, derived here with the grammar and date forms classical
  and not read, no novelty claim).
- **Unbalanced operator layouts of a destructive study and nested layouts of any depth** (experimental, ADR-0273). `measurement.quality_control.msa_operator_layouts`: operators crossed with batches and parts nested in batches with any counts per operator and batch (empty cells allowed) fitted by restricted maximum likelihood on the cell means and the within-cell sum of squares, with the score, expected information, Fisher scoring, boundary estimates and log-scale Wald intervals (`fit_unbalanced_operator_reml`), an ANOVA-type estimator from reductions in sums of squares with exact expected values (`unbalanced_operator_anova`), a seeded bias and coverage study (`simulate_unbalanced_operator_layout`), and the expected mean squares, moment components, exact variances, Satterthwaite degrees of freedom and intervals of a balanced nested layout with any number of stages (`multistage_nested_study`, `multistage_expected_mean_squares`), equal to the three-stage ANOVA at three stages (EQ-MEAS-MSA-060 to 065).
- **Informative dropout in the unbalanced power simulation and a
  universal-inference e-process** (experimental, ADR-0274).
  `measurement.design.power.mixed_informative_dropout`: a selection model whose loss probability
  depends on the unobserved current response (`InformativeDropout`), the
  exact probability that a visit is observed and the exact mean and variance
  of the retained size (`observation_probabilities`,
  `expected_retained_size`), and the simulated power and bias of the arm
  contrast under the REML or GLS analysis that assumes missingness at random,
  with Monte Carlo standard errors and exact equality with the
  missing-at-random simulation when the dependence is zero
  (`simulate_informative_dropout_power`) [EQ-MEAS-PLAN-080,
  EQ-MEAS-PLAN-081]. `measurement.design.universal_inference.normal_mean`: the running
  likelihood-ratio e-process of universal inference for a normal mean with
  unknown variance with its anytime-valid test and p-value
  (`universal_t_log_e_process`, `universal_t_e_process`), the closed-form
  confidence sequence (`universal_t_confidence_sequence`) and a seeded
  comparison with the scale-invariant t sequence
  (`simulate_universal_t_study`) [EQ-MEAS-PLAN-082, EQ-MEAS-PLAN-083,
  EQ-MEAS-PLAN-084].
- `measurement.dynamics.timing_transient`: the effect of a delay common to all samples and of white jitter on the parameters fitted from a sampled step response of a first-order system or an underdamped second-order system (Gauss-Newton fit, first-order covariance and order-two bias through the timing sensitivities, `step_response`, `step_response_sensitivities`, `fit_step_response`, `step_timing_effect`, `StepTimingEffect`), and the delay between a reference record and a delayed noisy copy by maximizing the band-limited cross-correlation with its Fisher and curvature standard uncertainties and the effect of the estimated delay on a fitted gain (`estimate_delay`, `band_limited_correlation`, `fitted_gain`, `delay_gain_effect`, `DelayEstimate`, `DelayGainEffect`), checked by exact shifting, dense finite-difference Jacobians, Gauss-Hermite quadrature, an independent Runge-Kutta integration and seeded simulation (ADR-0275, EQ-MEAS-SIG-110 to -114).
- Global consumer's and producer's risks of an ellipsoidal acceptance region
  in three or more components, by a polar cubature over the acceptance
  ellipsoid with the conformance probability of each reading from a shared
  chi-square mixture, and the guard band (a scaling of the acceptance
  ellipsoid) that meets a target consumer's risk, with the cubature error
  reported and not bounded, equal to the scalar global risks and the stored
  values of FX-14-GLOBAL-RISK at one component and checked against the ellipse
  integral at two, a noncentral chi-square integral for concentric spheres and
  a seeded simulation (`engineering.risk.regions.ellipsoid_global`, ADR-0276), and the
  probability that a lot is accepted and the consumer's and producer's lot
  risks when the measurement error is Student-t, rectangular or a scale
  mixture, for an exchangeable normal process, by one-dimensional quadratures
  over the item and the common factor, equal to the single-item and
  normal-error results and to the normal limit as the degrees of freedom grow
  (`engineering.risk.lot.nonnormal`, ADR-0276).
- `measurement.estimation.cubature_seventh_degree` and `measurement.inference.nonstationary_correlation`: a
  fully symmetric cubature rule for Gaussian integrals that is exact for every monomial
  of total degree at most seven in one to six dimensions (all 1716 monomials at six
  dimensions, largest relative error 2.4e-15, not exact at degree eight), equal to the
  four-point Gauss-Hermite rule in one dimension, with the mean, covariance and
  cross-covariance of a nonlinear map checked against closed forms, dense tensor
  Gauss-Hermite quadrature and seeded Monte Carlo, and a squared-exponential correlation
  with an input-dependent length scale (the Gibbs form, equal to the stationary builder
  at a constant length to 1e-12 and a Gram matrix of normal densities checked by
  numerical integration) and a stationary correlation of warped inputs, both positive
  semidefinite on random point sets, with the posterior of a field under each builder
  equal to dense Gaussian conditioning to 1e-14 and seeded coverage 0.953 and 0.947
  (ADR-0277).
- `inverse.filtering.state_space_observation_information` and
  `measurement.design.bayesian.nested_control` (experimental): the exact Fisher information,
  score and log-likelihood of parameters in the observation matrix and the
  prior mean and covariance of a linear Gaussian state-space model, together
  with the transition and the covariances (`StateSpaceObservationModel`,
  `ModelDerivatives`), equal to the dense stacked Gaussian information to
  3.2e-16 on four cases and to the transition-and-noise result for constant
  `H`, `m_0` and `P_0`; and the nested expected-information-gain estimator with
  randomized lattice or Halton points in the outer and the inner loop and an
  outer or matched control variate from the exact gain of the linearized model
  (`linearize_experiment`, `nested_eig_with_control`,
  `variance_reduction_study`), equal to `nested_monte_carlo_eig` with plain
  draws and zero coefficient, exact in a linear model with the matched control,
  and with measured variance ratios of 0.215 and 0.053 on a decay model
  (ADR-0278, derived here, no novelty claim).
- `uq.pbox.infinite` and `uq.sparse_grid.posteriors` (experimental): independent p-boxes
  whose cells have infinite ends through a monotone map of one or two arguments, a quotient
  with a divisor away from zero (a divisor that reaches zero is refused with the reason), a
  minimum and a maximum, and the dependence-free Williamson-Downs style bounds of a
  monotone map with infinite ends as distribution-function bounds or a p-box
  (`pbox_monotone_unary`, `pbox_monotone_infinite`, `pbox_quotient_infinite`,
  `pbox_extremum`, `dependency_free_cdf_bounds`, `dependency_free_pbox`,
  `quotient_dependency_free_bounds`), equal to `uq.pbox.operations` when every end is finite,
  to enumeration of every cell pair and every pair of ends (1.7e-16) and with the exact laws
  of an exponential over a uniform variable and of the extremes of exponential variables
  and seeded laws and couplings inside; and a Smolyak sparse-grid rule of independent normal
  and uniform input posteriors (`sparse_grid_rule`, `propagate_sparse_grid`) exact for every
  one of 2137 monomials of total degree `2 L + 1` (largest relative error 6.1e-15), equal to
  the Gauss rule in one input, to closed forms for linear models and products, to tensor
  quadrature for three inputs (2.4e-11 at level 7) and to seeded sampling for six inputs
  (0.73 and -0.34 standard errors), with the finding that it has more nodes than the tensor
  rule for three inputs from level 3 and fewer for four to six (ADR-0279, derived here, the
  Smolyak and Williamson-Downs constructions classical and not read).
- **Correlated reference errors and a quadratic term in the multichannel gain
  model** (experimental, ADR-0280). The errors-in-variables matrix-gain fit
  takes a joint covariance of the reference errors of all standards, with a
  different block for each standard and correlation between standards
  (`measurement.calibration.calibration_gain_quadratic.joint_reference_covariance`,
  `measurement.calibration.calibration_gain_quadratic.joint_eiv_gain_fit`), with the
  profile likelihood, score, expected and observed information, the inverse
  prediction and a seeded coverage study; a quadratic term per channel is
  fitted by least squares and inverted by Newton iteration with its first-order
  covariance (`measurement.calibration.calibration_gain_quadratic.quadratic_gain_fit`,
  `measurement.calibration.calibration_gain_quadratic.quadratic_gain_inverse_prediction`).
  Equal to `eiv_gain_fit` for block-diagonal covariances and to the linear
  matrix-gain result without quadratic terms (EQ-MEAS-CAL-080 to
  EQ-MEAS-CAL-085).
- Mixed-level generalized aberration and a search for nonregular minimum-aberration designs (`measurement.design.factorial.mixed_aberration`, ADR-0281): the generalized word-length pattern of designs with two, three or more levels per factor from orthonormal contrasts and in exact form from the coincidence of runs (invariant to the contrasts and to level labels, equal to `measurement.design.factorial.word_length_pattern` for two levels and to the word counts of regular prime-level fractions), Sylvester and Paley Hadamard matrices, and an exhaustive and a swap search for the columns of a Hadamard matrix with the smallest pattern (`EQ-MEAS-DOE-100` to `-104`).
- `measurement.dynamics.sine_fit_frequency`: the four-parameter sine fit with an
  unknown frequency by Gauss-Newton from the three-parameter fit, its Fisher
  information and covariance with the inflation caused by the unknown
  frequency and the covariance of amplitude, phase and frequency, and the
  covariance of the three- and four-parameter fits when the sampling instants
  carry a stationary AR(1) error, equal to the white-jitter and common-delay
  results at `rho = 0` and `rho = 1`, with the exact limits of a constant delay
  and a linear drift (`fit_sine_unknown_frequency`, `sine_fit_frequency_jacobian`,
  `sine_fit_frequency_covariance`, `sine_fit_ar1_clock_effect`,
  `ar1_covariance`, `FourParameterFit`, `FourParameterUncertainty`,
  `ClockErrorEffect`), checked against exact recovery, a dense Gauss-Jordan
  inverse, dense finite differences of the fit of exactly shifted samples and
  seeded simulation (ADR-0282, EQ-MEAS-SIG-120 to -123).
- `measurement.inference.functional_two_sample` (experimental): a simultaneous band for the difference of the mean curves of two groups of curves on a common grid with unequal sizes and unequal covariances (`mean_difference_band`, `DifferenceBand`, Welch standard error and a seeded two-group multiplier-bootstrap or Gaussian-maximum constant, equal to the one-sample `simultaneous_mean_band` shifted by a known constant curve to 1e-12, whole-curve coverage 0.975 against 0.735 for the pointwise band on 200 data sets), and a global test of equal mean curves with the maximum and the integrated squared Welch `t` and permutation p-values, exact by enumeration for small groups and seeded Monte Carlo otherwise (`functional_permutation_test`, `PermutationTestResult`, equal to a second enumeration and to rational arithmetic with ties, size 0.070 and 0.0675 and power 0.947 and 0.960 against a local shift) (ADR-0283, derived here, no novelty claim).
- A shared gamma frailty for interval-censored out-of-tolerance records and
  age replacement with an imperfect check and downtime
  (`measurement.traceability.oot_frailty_imperfect`, ADR-0284): the marginal interval
  likelihood of a Weibull group with a frailty of mean one and variance
  `theta` by the Laplace transform of the gamma law, its scores and the
  maximum likelihood fit with the variance at the boundary when the data show
  no shared frailty (`frailty_weibull_loglikelihood`,
  `frailty_weibull_scores`, `fit_frailty_weibull`, `FrailtyWeibullFit`; equal
  to `interval_weibull_loglikelihood` at `theta = 0` and tending to it as the
  variance goes to zero), and the expected cycle, the cost rate and the
  optimal age of replacement at an age or at a check that finds a failure with
  probability `p`, with a downtime after a detected failure and after the
  replacement at the age (`ImperfectCheckCosts`, `imperfect_checked_cycle`,
  `imperfect_checked_cost_rate`, `optimal_imperfect_checked_age`,
  `simulate_imperfect_checked_replacement`; equal to the perfect-check policy
  at `p = 1` and no downtime), with EQ-MEAS-TRC-070 to EQ-MEAS-TRC-073.
- `measurement.design.bayesian.nested_importance` and `measurement.design.heteroscedastic_information`
  (experimental): a Laplace (Gaussian) proposal fitted to the posterior of each
  outer reading as the inner sampling law of the nested expected-information-gain
  estimator, with the importance estimate of the evidence and its effective
  sample size (`laplace_proposal`, `importance_evidence`,
  `nested_eig_importance`, `importance_reduction_study`), exact in a
  linear-Gaussian model, unbiased for the evidence of nonlinear models within
  four standard errors and equal to `nested_monte_carlo_eig` for the prior
  proposal, with a measured bias reduction from 1.19 to 0.046 and a variance
  ratio of 0.061 on a decay model; and the exact Fisher information of a
  Gaussian measurement model whose standard deviation depends on the
  parameters or on the mean, split into its mean and variance parts, with the
  score and an exhaustive D or A design (`HeteroscedasticModel`,
  `noise_of_mean`, `heteroscedastic_information`, `heteroscedastic_score`,
  `best_heteroscedastic_design`), equal to the dense joint-Gaussian information
  to 5e-10 and to `J' R^-1 J` when the noise does not depend on the parameters
  (ADR-0285, derived here, no novelty claim).
- **Attitude between sampled quaternions and the second order for errors that
  are not small** (experimental, ADR-0286). `measurement.frames.attitude_interpolation`
  adds `SampledAttitude` (unit quaternions at increasing times with a joint
  covariance of the small-angle errors, in the target or the source frame),
  `slerp` and `rotation_vector_of`, `interpolate_attitude` and `rotate_interpolated`
  with the first-order covariance of the interpolated attitude (equal to the
  sample covariance at a sample time and to the polynomial result for a
  constant-rate rotation), `rotate_at_time_second_order` with the mean and the
  covariance of a rotated vector to second order in the errors of a polynomial
  attitude, and `compose_attitude_uncertainty` with those of two composed
  uncertain rotations, correlated or not.
- `measurement.comparison.proficiency_correlated` and `measurement.quality_control.nested_reml_depth`
  (experimental): the generalized-least-squares consensus of results with a joint
  covariance of the stated uncertainties, built from stated correlations or from
  reference standards shared by groups of laboratories, whose covariance with
  every result equals its variance, and `z`, `zeta` and `E_n` of every laboratory
  with the covariance with the consensus, a linear consensus or an external value
  (`stated_covariance`, `shared_standard_covariance`, `joint_consensus`,
  `joint_scores`, `joint_score_study`), equal to `proficiency_scores` with
  `participant_covariance` for a diagonal covariance (2.2e-16), to the exact
  rational solution (8.3e-17) and with a seeded coverage of `zeta` from 0.9492 to
  0.9516 over 20000 sets; and the restricted likelihood, score, expected
  information and REML fit with Wald intervals and covariance of an unbalanced
  nested layout of any depth (`nested_depth_restricted_loglik`,
  `nested_depth_score_information`, `fit_nested_depth_reml`,
  `nested_depth_reml_study`), equal to the dense likelihood and `P`-matrix
  expressions (5.7e-15), to `fit_nested_reml` at three stages (2.0e-12), to the
  moment estimators of balanced layouts (3.1e-13) and to a separate maximisation
  of the dense likelihood (7e-13), reproducing the FX-06-NIST-NESTED level-2
  standard deviation 0.03617 (ADR-0287, derived here, no novelty claim).
- One-sided and Bernoulli universal-inference e-processes and random slopes in the unbalanced power simulation: `measurement.design.one_sided_t_e_process`, `measurement.design.bernoulli_e_process` and `measurement.design.bernoulli_exact_crossing` (module `measurement.design.universal_inference.one_sided`) give the normal e-process for the null `mu <= mu_0` or `mu >= mu_0` with the likelihood maximised over the whole null, the Bernoulli process with a Beta plug-in (one- and two-sided), their exact time-uniform crossing probability by a recursion over the successes, and seeded rejection rates against a shifted law; `measurement.design.ArmVariance`, `measurement.design.random_slope_contrast_variance`, `measurement.design.random_slope_known_variance_power` and `measurement.design.simulate_random_slope_power` (module `measurement.design.power.mixed_random_slope`) give the generalised least squares Wald test of the arm contrast with a random intercept and slope and unequal arm variances, equal to the random-intercept result when the slope variance is zero (ADR-0288).
- `measurement.quality_control.monitor_two_sided_ar1` and `measurement.quality_control.monitor_ewma_baseline`
  (experimental): the two-sided CUSUM under autocorrelated readings, as an exact
  rational chain on `(C+, C-, last reading)` for integer readings that are a
  finite Markov chain, with the repeat-or-redraw lattice AR(1) and an integer
  threshold search (`cusum_markov_lattice_arl`, `cusum_lattice_dar1_arl`,
  `cusum_lattice_dar1_signal_probabilities`, `cusum_lattice_dar1_limit`,
  `dar1_chain`), a joint grid of both statistics and the last reading for
  Gaussian AR(1) readings that equals the independent chain at `phi = 0` and
  converges to the one-sided Nystroem solution and to seeded runs
  (`cusum_two_sided_arl_ar1`, `cusum_two_sided_signal_probabilities_ar1`), the
  chart of prediction errors with a known coefficient
  (`cusum_two_sided_residual_arl`), and seeded run lengths on readings or
  residuals with a wrong filter coefficient with a threshold search
  (`cusum_two_sided_run_length_study`, `cusum_two_sided_limit_ar1`); and an
  EWMA whose run length is averaged over a baseline estimated from `m` readings
  and a width that makes the conditional run length reach a target with a
  stated probability, with the rates `1 / m` and `m^-1/2` at which they tend to
  the known-baseline values (`ewma_baseline_conditional_arl`,
  `ewma_arl_estimated_baseline`, `ewma_exceedance_probability`,
  `ewma_limit_estimated_baseline`, `ewma_width_for_arl`,
  `ewma_estimated_baseline_study`), EQ-MEAS-QC-080 to 086 (ADR-0289, derived
  here, no novelty claim).
- `measurement.estimation.cubature_seventh_filter` and `measurement.estimation.bias_reversion_estimate`: the additive-noise cubature Kalman filter and Rauch-Tung-Striebel smoother on the degree-seven rule (equal to the linear Kalman filter and smoother to 1e-15 on a linear model with three states and to the filter with six states, and to the Gaussian filter with dense trapezoidal quadrature to 3e-16 on cubic scalar maps where the third-degree smoother is off by 0.082, error 9.5e-5 against 1.5e-2 on non-polynomial maps), and the maximum-likelihood level, reversion time and stationary standard deviation of a mean-reverting sensor bias read against a known reference, with the log density of an irregular record equal to the dense Gaussian density to 9e-16 and to `MeanRevertingBiasModel` to 1e-10, an exact score by forward-mode differentiation (8e-11 against central differences), the observed information, Wald intervals on the log scale, a held reversion time that reproduces the fixed-reversion fit, and a seeded study of 80 records (coverage 0.938, 0.950 and 0.887, ADR-0290).
- Gain with an unknown noise covariance matrix and goal-oriented gain for a
  nonlinear target (`measurement.design.metrology.unknown_covariance`,
  `measurement.design.metrology.goal_gain`, ADR-0291, experimental): the expected
  information gain of a linear-Gaussian measurement with several responses
  whose noise covariance has an inverse-Wishart prior, in closed form from the
  matrix-t laws (`wishart_noise_information_gain` with the gains about the
  coefficients, the covariance and both, `matrix_t_log_density`), equal to the
  unknown-scale gain for one response and tending to the known-covariance gain
  with the excess `n p d (d + 1) / (4 nu^2)` (`wishart_excess_leading_term`),
  a nested Monte Carlo estimate (`nested_wishart_noise_gain`) and a simulated
  gain for a prior of the coefficients independent of the covariance
  (`independent_prior_noise_gain`); and the gain about a linear or nonlinear
  target of a linear Gaussian model, exact for a linear target and linearised
  at the prior mean otherwise (`linear_target_information_gain`,
  `linearized_goal_gain`, `numerical_target_jacobian`), a nested estimate for
  the smoothed target (`nested_goal_gain`), and the exhaustive choice or
  ranking of designs (`best_goal_design`, `rank_goal_designs`).
- `engineering.risk.regions.polyhedron` and `engineering.risk.lot.sequential` (ADR-0292): the probability, the specific risks of a reading and the global consumer's and producer's risks of a polyhedral tolerance and acceptance region in any number of components for a Gaussian process and error (`polyhedron_probability`, `polyhedron_specific_risk`, `polyhedron_global_risks`, `Polyhedron` with `box` and `scaled`), by separation of variables along the Cholesky factor with truncated sampling of each level, a shifted Korobov lattice over the first `k - 1` levels and the last level exact, equal to the box rule for a box, to the polygon integrals for two components and to the scalar risks and the stored values of FX-14-GLOBAL-RISK at one component, and checked against exact products for oblique cubes, the trivariate orthant formula and seeded simulation; and a sequential stopping rule for a lot with a beta prior on the nonconforming fraction and flags with detection and false alarm probabilities (`LotInspectionModel`, `lot_conformance_probability`, `LotStoppingPlan`, `lot_stopping_analysis`, `lot_stopping_operating_characteristic`, `lot_stopping_table`) with the exact acceptance and rejection probabilities, expected sample size, consumer's and producer's risks and operating characteristic by a forward recursion, equal to the fixed-sample rule when no bound is crossed early and checked against exact enumeration of every status vector and flag path, quadrature over the prior and seeded simulation.
- Sparse-grid propagation of correlated Gaussian posteriors of four to eight inputs (and up to ten) in `uncertis.uq.sparse_grid.correlated`: `correlated_sparse_grid_rule` and `propagate_correlated_sparse_grid` build the Smolyak rule in the whitened variables and map it by the Cholesky factor or the symmetric square root of the covariance, exact for every polynomial of total degree `2 L + 1` in the original variables [EQ-MEAS-GUM-090]. `gauss_laguerre_rule` and `GammaPosterior` add the generalized Gauss-Laguerre rule of the gamma law by the Golub-Welsch eigenvalue route [EQ-MEAS-GUM-091], `StudentTPosterior` the Student t law as a normal scale mixture over a gamma rule [EQ-MEAS-GUM-092], and `mixed_sparse_grid_rule` and `propagate_mixed_sparse_grid` the sparse grid of independent normal, uniform, gamma and Student t posteriors [EQ-MEAS-GUM-093] (ADR-0293).
- **An estimated reading covariance and a reading covariance per standard in the
  multichannel gain model** (experimental, ADR-0294). The matrix-gain fit takes
  replicate readings of each standard with the reading covariance estimated by
  iterated generalised least squares (maximum likelihood, unbiased or pooled
  within-standard) and a stated covariance held fixed
  (`measurement.calibration.calibration_gain_readings.replicate_gain_fit`,
  `measurement.calibration.calibration_gain_readings.replicate_gain_log_likelihood`), an
  inverse prediction with the first-order term of the estimated weights and a
  Hotelling region
  (`measurement.calibration.calibration_gain_readings.replicate_gain_inverse_prediction`), a
  generalised least-squares gain for a different known reading covariance at
  each standard (`measurement.calibration.calibration_gain_readings.per_standard_gain_fit`)
  and seeded coverage studies of both
  (`measurement.calibration.calibration_gain_readings.replicate_gain_coverage_study`,
  `measurement.calibration.calibration_gain_readings.per_standard_coverage_study`). Equal to
  the known-covariance matrix-gain fit at a held covariance and at equal
  covariances (EQ-MEAS-CAL-090 to EQ-MEAS-CAL-093).
- `measurement.design.split_plot.egc_criteria` (experimental): the E criterion (smallest
  eigenvalue of the generalized-least-squares information), the G criterion
  (largest prediction variance over a candidate set, with the point that
  attains it) and the c criterion (variance of a stated linear combination of
  the effects) of a split-plot design at a known variance ratio
  (`split_plot_e_criterion`, `split_plot_g_criterion`, `SplitPlotGResult`,
  `split_plot_c_criterion`, `region_grid`), equal to the completely randomised
  criteria at ratio zero and to an exact rational dense route to 2.4e-15, and a
  coordinate exchange for the D criterion of layouts with whole-plot, sub-plot
  and run factors (`split_split_plot_exchange`,
  `SplitSplitPlotExchangeResult`), equal to the best layout of an exhaustive
  enumeration in four small cases and to the split-plot search when every
  sub-plot has one run (ADR-0295, derived here, no novelty claim).
- `measurement.reference_response`: the frequency response of a device against
  an uncertain reference sensor from the sine fits of both records, the ratio
  of complex amplitudes with the correlated amplitude errors of the two
  channels and the calibrated gain and phase of the reference, its analytic
  Jacobian, first-order covariance of magnitude and phase split into the fit
  and calibration parts and the second-order bias of both (derived here), equal
  to the known-reference division result when the reference uncertainty is
  zero (`reference_response`, `sine_reference_response`,
  `known_reference_response`, `ReferenceResponse`, `SineReferenceResponse`,
  `KnownReferenceResponse`); `measurement.dynamics.output_error_order`: order selection
  for output-error models over a grid of numerator and denominator orders by
  AIC, AICc and BIC on a common sample with a floor for noise-free records,
  the asymptotic overfit probabilities of AIC and BIC and the reported
  selection frequencies with their Monte Carlo standard errors
  (`select_output_error_order`, `output_error_criteria`,
  `asymptotic_overfit_probability`, `selection_frequencies`,
  `OutputErrorCriteria`, `OutputErrorCandidate`, `OutputErrorOrderSelection`,
  `SelectionFrequency`), checked against dense finite differences, closed hand
  cases, an independent known-reference route, exact recovery of the orders of
  noise-free records and seeded simulation within Monte Carlo standard errors
  (ADR-0296, EQ-MEAS-SIG-130 to -134).
- `measurement.inference.functional_regression` (experimental): functional principal components of curves on a common grid (`functional_pca`, `FunctionalPCA`, trapezoid-weighted eigenfunctions with a stated sign convention, fractions of variance explained, scores, reconstruction from the first components with a mean squared error equal to the discarded eigenvalues, eigen equation, dual Gram matrix and known-rank curves checked against dense computations, seeded convergence for a cosine process with first-eigenfunction error 0.1026 for 50 curves and 0.01832 for 1600), and a simultaneous band for the coefficient curves of a concurrent functional linear model (`concurrent_functional_band`, `ConcurrentBand`, least squares at each grid point equal to the exact rational solution at 1e-11, a seeded multiplier-bootstrap constant per coefficient and a joint constant, equal to the one-sample `simultaneous_mean_band` for a column of ones to 1e-12, replayed with dense refits at 1e-8, whole-curve coverage 0.947 and 0.967 for two coefficients against 0.900 and 0.907 for the pointwise bands on 150 data sets) (ADR-0297, derived here, no novelty claim).
- A covariate effect on the Weibull shape and age replacement for each
  covariate profile (`measurement.traceability.oot_shape_replacement`, ADR-0298): the
  interval-censored Weibull model with `log eta_i = mu + z_i' gamma` and
  `log beta_i = rho + w_i' delta`, its exact scores, the observed information
  assembled from the second derivatives of each record in the log scale and
  log shape and the maximum likelihood fit with coefficients of either set held
  at given values (`shape_covariate_weibull_loglikelihood`,
  `shape_covariate_weibull_scores`, `shape_covariate_weibull_information`,
  `fit_shape_covariate_weibull`, `ShapeCovariateWeibullFit`; equal to
  `fit_covariate_weibull` with the shape coefficients at zero and to
  `fit_interval_weibull` without covariates), and the optimal age and cost rate
  of age replacement for each covariate profile of a fitted model with the
  first-order standard errors of the optimal age and of the cost rate from the
  parameter covariance (`covariate_replacement_age`,
  `covariate_replacement_ages`, `CovariateReplacementAge`; equal to
  `optimal_replacement_age` for the profile scale and shape), with
  EQ-MEAS-TRC-080 to EQ-MEAS-TRC-083.
- `measurement.data.structural_chain` (ADR-0299): a fixed-free chain of three masses (`ThreeDofChain`) with natural frequencies and mass-normalized shapes from the generalized symmetric eigenproblem (equal to the closed form of the uniform chain at 3e-16 and to the stored two-mass eigenvalues, frequencies and first-order uncertainties of FX-16-LAB-BASELINES in both rigid limits, with errors that fall by a factor 10 per decade of the third mass or of the inverse third stiffness), eigenvalue gradients with respect to the three stiffnesses and the three masses (1.7e-9 against central differences) and the first-order covariance of the frequencies (seeded simulation of 6000 draws within 1 %); Rayleigh modal damping (`rayleigh_damping_ratios`, `rayleigh_coefficients`) checked against the dense projection of `alpha M + beta K`; and `calibrate_chain_modal`, the calibration of the stiffness scalings and optionally the Rayleigh coefficients from measured frequencies and damping ratios with an additive Gaussian discrepancy of stated scale per datum, marginalized and linearized, equal to the dense joint Gaussian posterior of parameters and discrepancies (3e-9), to the fit without a discrepancy as the scales go to zero (change falling by 100 per decade) and covering the true scalings at 0.960, 0.950 and 0.967 in a seeded study of 300 replicates. The laboratory 4 script and its outputs are unchanged.
- Posterior of a location from triangular and arcsine readings of known half-width in `uncertis.uq.bayesian.reading_laws`: `triangular_posterior` and `arcsine_posterior` give the posterior on the intersection of the supports with its mean, standard deviation, distribution function, quantiles and shortest credible interval [EQ-MEAS-GUM-100], [EQ-MEAS-GUM-101], and `reading_posterior` with `student_t_location_prior` gives a Student t prior of the location for Student t, Laplace, rectangular, triangular and arcsine readings by adaptive quadrature [EQ-MEAS-GUM-102], with the limits to the flat and normal priors and their rates [EQ-MEAS-GUM-103] and the quadrature and interval search of [EQ-MEAS-GUM-104] (ADR-0300).
- `measurement.design.cluster_summary_moments` and `measurement.design.simulate_cluster_response_power`:
  the power of cluster-level t and Wald tests for binary readings with a
  logit-normal cluster effect and count readings with a log-normal Poisson
  cluster effect, with the marginal mean and variance of a cluster
  proportion or rate by Gauss-Hermite quadrature (log-normal closed forms for
  counts) checked against a fine trapezoid sum and exact enumeration of small
  clusters, exact inversion samplers, the size and power within Monte Carlo
  error of the seeded simulation, the normal-theory power, and the limit in
  the Gaussian random-intercept power of `measurement.design.cluster_treatment_power`
  with a gap that falls like the square of the cluster standard deviation
  (ADR-0301, experimental, derived here).
- `measurement.estimation.reverting_trend_bias` and `measurement.inference.gibbs_matern`: a sensor bias that reverts to a linear trend with an uncertain rate (an Ornstein-Uhlenbeck deviation around `mu + c (t - t0)` as a three-state linear Gaussian model with the exact discretization, its Kalman filter, smoother and log-likelihood equal to the dense Gaussian density to 6e-16 relative, equal to `MeanRevertingBiasModel` when the rate is held at zero and to `TrendingBiasModel` when there is no reversion, seeded coverage of the rate 0.953 and of the bias 0.980 over 150 records against 0.713 for the model that ignores the rate), and the Matern correlation of smoothness 1/2, 3/2 and 5/2 with an input-dependent length scale of Gibbs type (equal to the stationary Matern correlation to 2.8e-16 for a constant length, smallest eigenvalue positive on 54 random layouts, ADR-0302).
- Gain about a tail event and exchange search for a nonlinear forward model
  (`measurement.design.metrology.tail_gain`, ADR-0303, experimental): the expected
  information gain about the event that a linear quantity exceeds a threshold,
  as a one-dimensional quadrature for any number of parameters
  (`tail_event_information_gain`), equal to a joint dense quadrature of the
  data and the event in one parameter (6.5e-9) and two (2.5e-4) and to an
  independent posterior algebra with a trapezoid sum over all 125 ordered
  three-run designs (1.9e-15), a nested Monte Carlo estimate for a target of
  any shape (`nested_tail_event_gain`, z = 0.67 against the exact gain), the
  exhaustive best design (`best_tail_event_design`, the c-optimal design of
  FX-12-COPT-CALIBRATION with `n` times the variance 0.999999998 and 1.36); the
  locally optimal and pseudo-Bayesian criteria and the exchange search of a
  nonlinear forward model (`NonlinearForwardProblem`, `local_design_criterion`,
  `pseudo_bayesian_design_criterion`, `nonlinear_exchange_design`,
  `enumerate_nonlinear_design`), equal to the D-criterion exchange search of a
  linear model (same design, criterion within 1e-12), 0.8047189562 from the
  criterion for FX-12-EIG-SCALAR, and equal to a scan of all ordered designs of
  an exponential-decay model (EQ-MEAS-DES-120 to 123, derived here, no novelty
  claim).
- `engineering.risk.regions.retest_stopping`: a retest rule for an elliptical or
  polygonal acceptance region with a shrunk and an enlarged copy as the doubt
  zone (`region_retest_risks`, global risks and expected readings by a nested
  rule over the mean reading, equal to `region_global_risks` for an empty doubt
  zone, with `simulate_region_retest`), and a stopping rule on the posterior
  probability of conformity for a scalar reading with a Student-t or Laplace
  error (`stopping_rule_risks`, `stopping_operating_characteristic`,
  `simulate_stopping_rule`, the error laws `student_t_reading_error`,
  `laplace_reading_error` and `normal_reading_error`), tending to the
  normal-error rule as the degrees of freedom grow (ADR-0304).
- `measurement.traceability.oot_age_detection_piecewise` (experimental): age replacement
  with periodic checks whose detection probability rises with the time since the
  failure (`AgeDetection`, `aged_checked_cycle`, `aged_checked_cost_rate`,
  `optimal_aged_checked_age`, `simulate_aged_checked_replacement`), equal to the
  constant-probability policy of `oot_frailty_imperfect` for a constant function
  at 1.6e-14 and checked against a double sum, an exhaustive scan and seeded
  renewal simulations, and a Brownian drift and diffusion that change at known
  times (`piecewise_brownian_loglikelihood`, `fit_piecewise_brownian`,
  `piecewise_brownian_stay_probability`), equal to the dense Gaussian likelihood
  of the readings at 2.2e-16, to the constant-drift fit for one piece at 1e-16
  and to the one-piece stay probability for equal pieces at 6e-16, with seeded
  coverage and bridge simulations (ADR-0305, derived here, no novelty claim).
- `measurement.design.quantized_information` and `measurement.design.ar1_information`: the Fisher
  information of Gaussian readings seen through a uniform quantizer with no
  dither, a non-subtractive dither in closed form and a subtractive dither by
  quadrature, equal to the dense differences of the multinomial
  log-likelihood, tending to the unquantized information with a measured loss
  of order `q^2`, with the score checked against differences and by seeded
  simulation and exhaustive D and A choices of design points and of the
  dither width; the information of a linear Gaussian model with AR(1)
  readings through the exact tridiagonal inverse, equal to a dense inverse
  and to the independent result at a zero coefficient, with exhaustive D and A
  orderings and spacings (ADR-0306, experimental, derived here).
- `measurement.frames.attitude_squad`: spherical quadrangle interpolation (squad) of
  sampled attitudes with the classical control point from the two neighbours
  and the end samples as their own control points, equal to the nested sine
  formula and, for equally spaced samples of a constant-rate rotation, to the
  spherical linear curve, with an angular velocity that is continuous across
  interior samples (checked by one-sided differences, where the spherical
  linear rule jumps) and a first-order covariance with a four-block Jacobian
  equal to central differences of the exact curve and to a seeded simulation of
  correlated sample errors (ADR-0307, experimental, curve classical and not
  read, Jacobian derived here).
- A search for an orthogonal mate of a Latin square and Graeco-Latin squares of
  orders 2 modulo 4: `measurement.design.blocking.orthogonal_mate_search` lists the transversals of
  a Latin square by backtracking and chooses `n` disjoint ones by an
  exact-cover search with a node budget (`found`, `no_mate` when exhaustive, or
  `not_found_within_budget`, never an exception that looks like
  non-existence), starts from a seeded walk of cycle switches, stores a
  Graeco-Latin square of order 10 found from seed 0 and reports no mate for
  every square of order 6 tried, while order 14 is not found within the budget
  (ADR-0308, experimental, derived here).
- **Universal-inference e-processes for Poisson and exponential rates**
  (experimental, ADR-0309). In `uncertis.measurement.design.universal_inference.rates`:
  `poisson_log_e_process`, `poisson_e_process`, `exponential_log_e_process`
  and `exponential_e_process` with a simple or one-sided null, a plug-in or a
  Gamma-mixture numerator and given exposures; `poisson_exact_crossing`, the
  exact crossing probability over a horizon by a recursion over the running sum
  with the omitted tail mass reported and a work limit; `rate_confidence_sequence` and
  `rate_log_grid`, the confidence sequence by inverting the e-process over a
  grid; `simulate_rate_study` and `simulate_rate_coverage`, seeded type I error,
  power and coverage. Not provided: an exact recursion for the plug-in
  numerator or non-unit exposures, and a projection of the plug-in rate.
- `measurement.quality_control.monitor_ewma_baseline_ar1`: the variance of the EWMA statistic
  of a stationary AR(1) process in closed form (equal to the double sum and a
  state-covariance recursion at 1e-12 and to seeded simulation), the
  peak rule, the known-parameter limit, false-alarm probability within a
  horizon and run length by seeded simulation (equal to a Brook-Evans chain
  iterated over the horizon, `ewma_arl` and `ewma_arl_ar1` within their
  standard errors), and the limit for readings standardized by a mean,
  variance and coefficient estimated from a Phase I record, by a
  parametric-bootstrap multiplier of the known-parameter limit with a seeded
  study of its averaged false-alarm rate and a direct-calibration benchmark
  whose limit falls with the record length towards the known limit (ADR-0310,
  experimental, derived here).
- `measurement.dynamics.box_jenkins`: Box-Jenkins identification `y = q^-k B / F u + C / D e` by minimizing the squared one-step prediction error with Gauss-Newton and step halving, the sensitivities of the prediction error by filtering through `1 / C`, the covariance `s^2 (J^T J)^-1` with Student-t intervals, a start from the output-error fit and an AR fit of its residual, refusals for an unstable `F` or `D`, a non-minimum-phase `C`, a rank-deficient sensitivity matrix and non-convergence, and AIC, AICc and BIC order selection over `(nb, nc, nd, nf)` on a common sample (`box_jenkins_fit`, `box_jenkins_prediction_errors`, `box_jenkins_sensitivities`, `select_box_jenkins_order`, `BoxJenkinsFit`, `BoxJenkinsCandidate`, `BoxJenkinsOrderSelection`), checked against a hand recursion, the exact recovery of the innovations, central differences, the output-error fit for `nc = nd = 0`, a scalar profile minimization, a dense covariance and seeded coverage (ADR-0311)
- `measurement.estimation.bias_reversion_profile`: a profile-likelihood interval of the reversion time of a mean-reverting bias (the level maximized in closed form by the linearity of the Kalman innovations in the level, the spread by a one-dimensional search, the profile maximum equal to `fit_bias_reversion` to 1.8e-14 and to a brute-force dense maximization to 1.1e-14 including records where the likelihood in the spread has two maxima, likelihood-ratio ends by bracketed root search with the deviance at the closed ends equal to the chi-square threshold by brute force, open ends reported as such, seeded coverage 0.9167 against 0.8333 for the Wald interval over 24 records), and an unknown noise variance as a fourth parameter (the likelihood for any `R >= 0` equal to the existing one at 2.2e-16 relative, the identification rule that `R` and `sigma` separate only through the correlation, the boundary estimate `R = 0` reported as such, the covariance equal to the block of the inverse dense Hessian, `identified` also requiring a condition number of the information of at most 1e3, ADR-0312).
- `engineering.risk.regions.polyhedron_guard`: the acceptance polyhedron as the
  tolerance polyhedron moved inward by a common distance (`inset_polyhedron`)
  or shrunk by a factor, the factor or distance at which the global consumer's
  risk of the lattice rule equals a target with the producer's risk, the
  standard error and the parameter error at the root (`polyhedron_guard_band`,
  `PolyhedronGuardBand`), and the same for a target on the largest specific
  consumer's risk, attained at a vertex of a bounded region
  (`polyhedron_specific_guard_band`, `PolyhedronSpecificGuardBand`,
  `polyhedron_vertices`), equal to the box results of `engineering.risk.lot_global_risks`
  and to the plane results of `engineering.risk.region_global_risks` and
  `engineering.risk.guard_banded_region` (ADR-0313).
- `measurement.traceability.oot_stay_uncertainty_break`: the first-order standard error of
  the filtered stay probability from the observed information of the
  noisy-Brownian fit, equal to closed forms for zero noise, to dense Gaussian
  second differences and to a chain rule through the state density, with the
  probability averaged over the asymptotic normal law of the parameters by a
  Gauss-Hermite rule checked against normal moments, a higher order and a
  seeded antithetic sample, and seeded simulated futures for short histories;
  one break time of a two-piece Brownian drift estimated by a scan over the
  reading times and golden-section searches with a multistart inner fit,
  checked against a test-local simplex maximization, a fine and a dense grid
  and the held-break fit, with a likelihood-ratio test of no break by a seeded
  parametric bootstrap whose statistic is pivotal under the null (ADR-0314,
  experimental, derived here).
- `measurement.frames.attitude_second_order`: the error of a slerp or squad attitude as
  a Taylor polynomial of degree three in the Gaussian sample errors (both error
  frames), with the mean shift and the covariance to second order and the
  Hessians of the error, derived here by truncated series of the quaternion
  exponential and logarithm and equal to the first-order Jacobian, to central
  differences of the exact error map, to a tensor Gauss-Hermite rule on its
  parts, and, for error scales 0.01, 0.1 and 0.3, closer than the first order to
  a quadrature and to seeded simulations of the exact map, with a measured range
  (the 20 percent point between 0.56 and 0.67 rad rms error for one record) beyond which it is not used, and a documented blind spot near a relative angle of pi
  (ADR-0315, experimental, series and Jacobian classical and not read).
- Dependence-free bounds of a quotient whose numerator changes sign in `uncertis.uq.pbox.signed_quotient`: `signed_quotient_cdf_bounds` bounds `P(X / Y <= z)` for any joint law with given p-box marginals, a divisor above zero and infinite cell ends allowed, through `X - z Y <= 0` and the Frechet bounds of a sum with every comparison decided exactly on the float values [EQ-MEAS-GUM-120], and `signed_quotient_extremal_coupling` constructs a coupling of two equal-weight discrete laws that attains each bound, with a proof in the record [EQ-MEAS-GUM-121].
- Added `measurement.design.split_plot.egc_exchange`: a coordinate exchange for the E, G and c criteria of a split-plot design (random restarts from a seed, criterion values compared with no gradient, a design never worse than its start, singular designs ranked by rank) and the largest prediction variance over a box or a ball by a multistart compass search, checked against the dense covariance, an enumeration of 5985 designs of a small case and dense grids (ADR-0317, EQ-MEAS-DOE-130 and -131).
- `measurement.dynamics.state_space_id`: prediction-error identification of a scalar-input scalar-output linear state-space model in innovations form in the observer canonical form (`x+ = A x + B u + K e`, `y = x_1 + D u + e`, parameters `(a, B, K)` and optionally `D`), with its ARMAX map, the one-step prediction error of the steady-state predictor with a refusal of an unstable `A - K C` (up to rounding) and of an iteration that stops on its stability boundary, the Jacobian by three scalar filters, Gauss-Newton with step halving from an ARX start, the covariance `s^2 (J^T J)^-1` with Student-t intervals, and AIC, AICc and BIC order selection over the state dimension on a common sample (`state_space_fit`, `state_space_prediction_errors`, `state_space_sensitivities`, `select_state_space_order`, `canonical_state_space`, `state_space_to_armax`, `armax_to_state_space`, `state_space_predictor_stable`, `StateSpaceFit`, `StateSpaceCandidate`, `StateSpaceOrderSelection`), checked against ARMAX recursions, a state-space derivative recursion, central differences, an independent ARMAX(1, 1, 1) minimization, a dense covariance and seeded studies; `measurement.dynamics.box_jenkins` now tests convergence on the full Gauss-Newton step and refuses an iterate whose step the admissibility test cuts to nothing (ADR-0318)
- `measurement.estimation.cubature_ninth_degree`: fully symmetric cubature rules of degree nine for the standard Gaussian weight in one to six dimensions (5, 20, 57, 137, 253 and 429 points) from orbits of the signed permutations, with the moment equations derived and solved by a seeded multistart of Newton steps and the residual of every equation stored (exact for all 10, 55, 220, 715, 2002 and 5005 monomials of degree at most nine to 1e-12 and not at degree ten, invariant under permutations and sign changes, equal to five-point Gauss-Hermite in one dimension, mean and covariance of one smooth test map at two to four dimensions closer to tensor Gauss-Hermite quadrature than the degree-seven rule, error 8.9e-6 against 2.1e-4 for an exponential map at three dimensions, and not closer for positive bump maps), with negative weights reported from three dimensions on (negative mass 2.3e-4, 9.9e-4, 0.059 and 0.145), the origin weight negative from five dimensions so that a bump at the mean can get a negative variance (flag `covariance_psd`), and dimensions above six refused.
- `measurement.inference.functional_mean_curves`: a permutation test of the equality of two mean curves on a common grid with the unstudentized sup-norm and integrated square statistics (trapezoid weights, groups of at least two curves, exact enumeration of all relabellings when `C(N, n1)` is at most `max_exact` and seeded random relabellings with the p-value `(1 + count) / (1 + B)` otherwise, equal to a second enumeration in exact fractions including ties and to a replay of the seeded draws, the reported statistics the ones the counts were made against, the sampled p-value within 4 Monte Carlo standard errors of the exact one while a sampler that ignores the group sizes is rejected at 11.8 and 8.6 standard errors, a rejection rate at 0.05 of 0.041 and 0.044 over 1000 equal-law records), and `measurement.inference.functional_regression.functional_pca` with a `weights` argument (an inner product with arbitrary positive weights, default the trapezoid weights so earlier results are unchanged, the symmetric form `W^(1/2) S W^(1/2)` equal to power iteration on the nonsymmetric `S W` to relative 1.2e-15, exact recovery of known orthonormal functions and score variances) and `FunctionalPCA` with `cumulative_fractions`, `rank`, `truncation_error` and `components_for` (reconstruction from all components to 4.9e-15, truncation error equal to the discarded variance), experimental, derived here, no novelty claim (ADR-0320).
- `engineering.risk.regions.ellipsoid_lot`: consumer's and producer's risks of a lot of items with elliptical or ellipsoidal tolerance and acceptance regions in `k` components as products of the single-item probabilities of independent items (groups of identical items with a count, unlike items allowed, a correlation between items not supported and said so, a series bound `sum n b` and a cubature indicator), and the common scale of the acceptance ellipsoids that meets a target lot consumer's risk by bracketing and Brent's method with a refusal of a target at or above `1 - P(conform)` before any search (a refusal of a target near the ceiling or of a cubature indicator above 10 % of the target's distance to 0 and to the ceiling, a bracket whose tolerance is relative after halvings too, lot probabilities of balls equal to powers of a noncentral chi-square law summed as a Poisson mixture to 6.6e-14, a lot of one item equal to `ellipsoid_global_risks`, seeded simulation of 4000 lots for three configurations within 1.4 standard errors, guard-band scales checked by recomputing the risk at finer orders (7.9e-7 and 4.3e-7 from the targets), for two groups and under a change of unit (relative 3.3e-14), circles and spheres between inscribed and circumscribed boxes of `engineering.risk.lot_global_risks`, risks unchanged by a change of unit of length to 6e-14, ADR-0321).
- A detection probability that depends on the number of checks a failure has
  passed undetected, and its estimation from check histories
  (`measurement.traceability.oot_check_count_detection`, ADR-0322): `CheckCountDetection`
  (a table with the last value held, the constant table and the families
  `1 - (1 - p_1) rho^(n-1)` and `p_1 rho^(n-1)`), `check_count_cycle`,
  `check_count_cost_rate`, `optimal_check_count_age` and
  `simulate_check_count_replacement` (the expected cycle by a recursion over
  the number of checks passed, equal to `imperfect_checked_cycle` for equal
  probabilities at 1.2e-15 and to a double sum, an exhaustive scan and seeded
  renewal simulations), and `CheckHistory`, `simulate_check_histories`,
  `check_history_loglikelihood`, `fit_check_count_detection`,
  `fit_fading_detection` and `detection_trend_test` (the likelihood of the
  number of checks and the find, equal to a brute-force sum over the failure
  interval and the detection index, refusal of unidentified parameters, a
  projected Newton maximum with covariance and a likelihood-ratio test with a
  boundary null; 3 of 50 seeded records reject at 0.05, weak evidence of the
  level) (derived here, no novelty claim). A parameter at the edge of its search
  box is reported with `at_boundary` and no covariance.
- Sparse-grid propagation of independent beta and lognormal posteriors in
  `uncertis.uq.sparse_grid.beta_lognormal`: `BetaPosterior` (shapes and end
  points) with the Gauss rule of the beta law as the eigenvalues of the Jacobi
  matrix of its recurrence (`beta_gauss_rule`, `beta_recurrence`, with a
  diagnostic `beta_rule_moment_error`), `LognormalPosterior` as the
  Gauss-Hermite rule in the log, and `beta_lognormal_sparse_grid_rule` and
  `propagate_beta_lognormal_sparse_grid` that mix them with the normal,
  uniform, gamma and Student t inputs; the beta rule equals the Stieltjes
  recurrence of the exact moments and integrates every monomial up to degree
  `2 n - 1` against the exact moments, beta `(1, 1)` equals the uniform sparse
  grid, polynomial models equal closed forms where they must be exact, the
  lognormal error by level is measured, and a four-input model agrees with
  a factorised quadrature to 1e-6 (mean) and 3e-5 (variance) at level 8 and with
  200 000 seeded draws within four standard errors (ADR-0323, experimental,
  derived here, EQ-MEAS-GUM-130 to -132).
- Generalized pivotal intervals for the single components (operator,
  interaction and part, which are differences of mean squares), the gauge
  variance and the ratios `GRR / total`, `sigma_P^2 / GRR` and
  `sigma_P^2 / total` of the balanced crossed gauge study, and for any linear
  combination of independent mean squares with coefficients of any sign
  (`measurement.quality_control.msa_pivotal.crossed_pivotal_intervals`,
  `measurement.quality_control.msa_pivotal.pivotal_combination_interval`), with a stated
  number of seeded draws, the Monte Carlo standard error of each end, the
  fraction of negative component pivots and a note when an end is cut at zero;
  the one-term interval agrees with the exact chi-square interval within four
  Monte Carlo errors, a difference of two mean squares has the distribution
  function of a numerical quadrature at its ends, and simulated coverage of
  1500 whole studies per cell was 0.92 to 0.97 with a shortfall of the gauge
  variance for a small operator variance (ADR-0324).
- Partially balanced designs with three associate classes:
  `measurement.design.blocking.three_class_blocks` stores the rectangular scheme of an `m x n` grid
  and the cubic scheme of `s^3` treatments, decides the scheme axioms from the
  association matrices and returns the intersection numbers, checks by counting
  that blocks are partially balanced on a scheme (a pair that deviates from the
  most common concurrence of its class is named), gives the three eigenvalues and efficiency factors of the information
  matrix and the variance of an elementary contrast of each class in exact
  rational arithmetic, builds rectangular and cubic designs from products of
  block designs, and passes the blocks to the existing intrablock analysis
  (ADR-0325, experimental, derived here).
- The stacked likelihood-ratio test of multiple imputations in
  `uncertis.measurement.inference.imputation_stacked_lr` (Algorithm 1 of Chan and
  Meng): `stacked_lr_test` and `stacked_lr_test_from_data` combine the
  maximised log-likelihoods of the `m` completed data sets, of their stack and
  of the null on the stack into a non-negative statistic that does not depend
  on the parametrisation, the odds of missing information from all parameters
  and an `F` reference law with the chi-square limit, and `fit_common_mean`,
  `multivariate_normal_loglik`, `common_mean_dimensions` and
  `impute_normal_rows` give a worked model (a normal mean with wholly missing
  rows imputed under the Jeffreys prior) whose closed-form maxima equal a
  golden-section search and a Nelder-Mead maximisation in a precision
  parametrisation; on that model the statistic stays non-negative where `D_3`
  is negative, `D_3` changes with the parametrisation where the stacked
  statistic does not, the two agree to 2 percent at 4 percent missing, and
  seeded simulations measure the null rejection rate at two missing fractions
  and the power against one alternative with Monte Carlo errors (ADR-0326,
  experimental, EQ-MEAS-QC-100 to -104).
- Least-squares design of a digital deconvolution filter:
  `measurement.dynamics.deconvolution_filter_design` fits real FIR taps to the delayed,
  low-passed inverse of a sensor response on a stated weighted frequency grid
  from the normal equations (weighted residual computed directly and read off
  the normal equations, one pivot rule for a singular normal matrix, a refused
  target where the sensor response vanishes), from numerator and denominator
  coefficients, a second-order sensor at a sampling rate or a sampled response,
  propagates the covariance of the sensor parameters to the taps to first order
  with derivatives derived here, and splits the error of the estimated input
  through the existing FIR covariance routine into bias, data noise and
  coefficients; checked by exact recovery of an FIR inverse, an exact rational
  solve of the normal equations, central differences of the redesign, the
  frequency-domain bias of exact steady-state sinusoids and seeded redesigns
  within Monte Carlo standard errors (ADR-0327, experimental, derived here; the
  filter-design procedure of Eichstaedt and others was not read and is not
  implemented).
- Optimal low-rank approximations of the posterior mean of a linear-Gaussian problem in `uncertis.measurement` (ADR-0328): `posterior_mean_low_rank` returns a `LowRankMeanBasis` with the best map of rank at most `r` and the best low-rank update of the prior covariance applied to the data term (Theorems 4.1 and 4.2 of Spantini et al., 2015), their closed Bayes risks and a table of the risks against the order, the Bayes risk of any matrix (`risk_of_matrix`) and the exact posterior-mean map, with the triplets taken from the singular value decomposition of the whitened forward map on its smaller side; a nonlinear forward map and a matrix-free operator are not provided and the routines are dense (at most 200 parameters and 200 readings).
- Lot risks when the readings of a lot share an error, in
  `uncertis.engineering.risk.lot.common_error`: `lot_risks_common_error` and
  `CommonErrorLotRisks` give the probability that a lot is accepted, that all
  items conform and both, and the consumer's and producer's risks, for readings
  `y_i = q_i + u + w_i` with a common error `u` and independent item errors
  `w_i` of any `MeasurementErrorLaw` (normal, Student-t, rectangular or scale
  mixture) and an exchangeable normal process, as a double expectation over the
  common factor and `u` of `k`-th powers, with the mass of `u` left out of the
  grid and a halving estimate of the discretisation error reported; it equals
  `lot_risks_nonnormal` without a common error, the stored single-item risks of
  FX-14-GLOBAL-RISK, `pair_global_risks` for correlated normal errors and an
  assembly over the offset for three items, a closed form for a rectangular
  item error and a seeded simulation of whole lots (ADR-0329, experimental,
  EQ-MEAS-CONF-120 to -122).
- An inverse Gaussian shared frailty for interval-censored out-of-tolerance records, a comparison with the gamma frailty and a gamma frailty with a covariate-dependent variance (`measurement.traceability.oot_frailty_inverse_gaussian`, ADR-0330): the moments `E[Z^k exp(-s Z)]` of the inverse Gaussian law of mean one by a polynomial of positive coefficients evaluated in logarithms (`inverse_gaussian_frailty_moment`, `inverse_gaussian_frailty_density`), the marginal interval likelihood of a Weibull group, its scores and the maximum likelihood fit from three starts with the variance at the boundary when the data show no shared frailty, convergence decided from the scores, the information and the edges of the search range, and a boundary confirmed by the slope at zero variance (`inverse_gaussian_frailty_loglikelihood`, `inverse_gaussian_frailty_scores`, `fit_inverse_gaussian_frailty`, `InverseGaussianFrailtyFit`; equal to the integral over the frailty to 2e-15 and tending to `interval_weibull_loglikelihood` as the variance goes to zero), the gamma and the inverse Gaussian law fitted to the same records with their log-likelihoods and marginal survival and no test between them (`compare_frailty_laws`, `FrailtyLawComparison`), and a gamma frailty with `log theta_g = a + b x_g` (`gamma_frailty_covariate_loglikelihood`, `gamma_frailty_covariate_scores`, `fit_gamma_frailty_covariate`, `GammaFrailtyCovariateFit`; equal to the sum of the gamma group likelihoods and to the common-variance fit for `b = 0`), with EQ-MEAS-TRC-120 to EQ-MEAS-TRC-124.
- Sparse-grid propagation of correlated non-Gaussian input posteriors in
  `uncertis.uq.sparse_grid.copula`: `propagate_copula_sparse_grid` and
  `copula_sparse_grid_rule` take inputs with normal, uniform, gamma, Student t,
  beta and lognormal marginal posteriors and a Gaussian copula with a
  correlation matrix of the normal scores, not the Pearson correlation of the
  inputs (0.585 for gamma `(3, 0.5)` and beta `(2, 5)` on `[0, 4]` at `r = 0.6`)
  (`x_i = F_i^-1(Phi(z_i))` with `z` the Cholesky map of
  independent standard normal variables, the inverse distribution functions
  from the existing distribution classes, `copula_input_value`), with
  `correlation_cholesky_factor` refusing a matrix that is not square of the
  size of the inputs, not symmetric, not of unit diagonal, not finite or not
  positive definite, and `copula_spearman_rho` and
  `copula_correlation_from_spearman` for `rho_S = (6 / pi) asin(r / 2)` (the
  same relation as `uq.modeling.spearman_to_latent_correlation`, kept equal by a
  test, because `uq` cannot import `uq.modeling`); the
  rule is exact for polynomials of the normal scores up to degree `2 L + 1`, so
  a polynomial model of normal inputs reproduces
  `propagate_correlated_sparse_grid` and `R = I` with normal and lognormal inputs
  reproduces the independent rules, while for every other marginal it is an
  approximation (the independent rules are exact for polynomial models of
  uniform, gamma and beta inputs, not for a Student t input) whose error falls with the level (measured by level in
  ADR-0331); only the Gaussian copula is provided (EQ-MEAS-GUM-140 to -142,
  ADR-0331).
- **A cubic term per channel in the multichannel gain model** (experimental, ADR-0332). `y = G x + Q(x) + C(x) + b` with a stated list of index triples for the cubic monomials (`measurement.calibration.calibration_gain_cubic.cubic_gain_fit`, with `full_cubic_terms` and `cube_terms`) is fitted by least squares with the covariance `Se kron (X'X)^-1` and a refusal of a design whose smallest Cholesky pivot is not above a stated threshold, and inverted by Newton iteration with the implicit-function covariance (`measurement.calibration.calibration_gain_cubic.cubic_gain_inverse_prediction`); a grid scan over the calibrated range reports the roots of equal fit, the root returned and whether the scan found no other (EQ-MEAS-CAL-100 to EQ-MEAS-CAL-102). Equal to `quadratic_gain_fit` and its inverse without cubic terms.
- **Universal-inference e-processes for a gamma rate and a negative binomial mean** (experimental, ADR-0333). In `uncertis.measurement.design.universal_inference.gamma_negative_binomial`: `gamma_rate_log_e_process`, `gamma_rate_e_process` and `gamma_rate_log_numerator` for a gamma reading with known shape (the kernel routine of the Poisson and exponential module with a real event count, so shape 1 is the exponential process) and `negative_binomial_log_e_process`, `negative_binomial_e_process` and `negative_binomial_log_numerator` for a count with known size and a mean null, each with a simple or one-sided null, a plug-in (conjugate posterior mean) or mixture numerator and the null maximiser in closed form; `simulate_gamma_nb_study`, seeded type I error, power and the stopping-time distribution. Not provided: an exact crossing recursion, a confidence sequence by inversion and an unknown shape or size.
- **Posterior sensitivity of quantiles** (experimental, ADR-0334).
  `measurement.inference.posterior_quantile_sensitivity` gives the first-order derivative
  of a posterior quantile along a perturbation direction from weighted draws,
  `d q_p / d e = -Cov(1{theta <= q_p}, u) / f(q_p)` with a Gaussian kernel
  density at the quantile (`quantile_sensitivity`,
  `power_scaling_quantile_sensitivity`), the weighted quantile and its exact
  reweighting (`weighted_quantile`, `perturbed_quantile`) and the default
  bandwidth (`quantile_bandwidth`). The delta-method standard error is an
  approximation for independent draws that ignores the kernel bias; its
  95% interval covers about 0.93 in the measured cases, and autocorrelated
  draws are not covered.
- Lot risks for polytope regions: `engineering.risk.polytope_lot_risks`, `engineering.risk.PolytopeLotItem` and
  `engineering.risk.PolytopeLotRisks`: the consumer's and producer's risks of a lot of
  independent items whose tolerance and acceptance regions are convex polytopes
  in any number of components, as products of the single-item probabilities of
  `engineering.risk.polyhedron_global_risks` over the groups of identical items, with the
  lattice standard errors propagated to first order and a refusal, by a
  linear program for the inscribed ball, of a region without an interior (ADR-0335, experimental, EQ-MEAS-CONF-130 and -131).
- A gamma shared frailty for groups of narrow interval-censored out-of-tolerance records, by quadrature over the frailty (`measurement.traceability.oot_frailty_quadrature`, ADR-0336): the Gauss rule of a gamma frailty of mean one from the eigenvalues of a shifted Jacobi matrix, checked against the raw moments and the Laplace transform of the gamma law; the marginal log-likelihood of groups as the mean of the interval factors `1 - exp(-z delta)` (written with `expm1`) over the gamma law that the exact and censored records leave, with an error estimate from the rules of `m` and `2m` nodes and a refusal when it stays above the tolerance, equal to the closed form of the shared gamma frailty where that accepts the group and to an adaptive integral over the frailty for groups of 8 to 20 narrow intervals that it refuses; the scores in `(log eta, log beta, log theta)` against the analytic scores and central differences, the slope of the log-likelihood at zero variance from the second-order expansion about the mean, and a maximum-likelihood fit from three starts with the boundary `theta = 0`, an order that doubles when the estimate at the solution is above the tolerance and a convergence report decided from the scores, the information, the edges of the search range and the estimate, recovering the truth within its standard errors on seeded groups of 12 records (experimental, derived here).
- A covariance estimated separately for each standard in the matrix-gain calibration (`measurement.calibration.calibration_separate_covariance`, ADR-0337): `separate_covariance_fit` fits the gain and offset by generalized least squares on the standard means with weights `r_j S_j^-1` from the sample covariance of each standard's replicates, with stated covariances and pooling as options and refusal of a singular `S_j` (fewer than `p + 1` replicates, a pivot rule of 1e-12), returning the coefficient covariance that treats the weights as known [EQ-MEAS-CAL-110, EQ-MEAS-CAL-111]; `separate_gain_inverse_prediction` for one reading or the mean of several with a stated or estimated covariance [EQ-MEAS-CAL-112]; `equal_covariance_test`, the likelihood-ratio form with the divisors `r_j - 1` for equal covariances with a Monte Carlo null law, whose level is exactly `k / (B + 1)` (measured 0.042 to 0.070 at four sizes and 0.0508 over 6000 data sets in an independent review run, for a nominal 0.05) [EQ-MEAS-CAL-113]; and `separate_covariance_coverage_study`, which measured the understatement (joint coverage 0.532, 0.7465, 0.871 and 0.930 at 3, 5, 10 and 30 replicates against 0.95 with known weights, seed 11, 2000 replications) [EQ-MEAS-CAL-114]. A correction of the coefficient covariance for the estimated weights is not provided.
- `engineering.risk.regions.polytope_lot_shared` (ADR-0338): consumer's and producer's risks of a lot of items with polytope tolerance and acceptance regions whose readings share one normal error vector, `polytope_lot_risks_shared_error` and `SharedErrorPolytopeLotRisks` (`P(accept) = E_u[prod pa_i(u)]` and the same for the joint probability by a tensor Gauss-Hermite rule in the whitened shared error, each node by `polyhedron_global_risks` with the acceptance polytope moved by `-u`, rank of the shared covariance at most 3, a quadrature error from two orders reported next to the averaged lattice error, equal to `polytope_lot_risks` for a zero covariance, checked against `lot_risks_common_error`, exact products of normal terms for rotated boxes, a seeded simulation of whole lots and a higher order) with new records `EQ-MEAS-CONF-140` to `EQ-MEAS-CONF-141`.
- A parametric bootstrap test between the gamma and the inverse Gaussian shared frailty of interval-censored out-of-tolerance records (`measurement.traceability.oot_frailty_law_bootstrap`): `frailty_law_bootstrap_test` takes the log-likelihood difference of the two fits, simulates data sets with the groups, check grid and censoring of the data from the fitted null model of each direction, refits both laws and reports the two p-values with the replicates whose refit failed counted as exceedances (and the value without them); `draw_frailty` and `simulate_frailty_groups` simulate records with either frailty law, `bootstrap_p_value` is the p-value rule and `frailty_law_level_study` repeats the procedure on data from one law with Monte Carlo standard errors (measured rejection rates of the own null 0.133 and 0.050 for gamma data and 0.033 and 0.017 for inverse Gaussian data at level 0.1 with 60 data sets, and power at most 0.15 under the rule below (as run before it: 0.20, the study was not re-run, and 0, 15, 2 and 6 of 60 data sets are now not computed); a direction is not computed when a fit to the observed records does not converge; ADR-0339, experimental, EQ-MEAS-TRC-140 to -143).
- A bootstrap covariance for the coefficients fitted with a covariance estimated for each standard (`measurement.calibration.calibration_separate_bootstrap`, ADR-0340): `separate_covariance_bootstrap` redraws the replicates of every standard from the fitted line with its sample covariance, re-estimates each covariance and refits `n_boot` times (at least 50), reporting the covariance of the refitted coefficients beside the one that treats the weights as known, with the Monte Carlo error of each variance and the bias [EQ-MEAS-CAL-115]; `separate_bootstrap_coverage_study` measures the coverage of the Wald region with the bootstrap and with the known-weights covariance [EQ-MEAS-CAL-116]. Seeded study (seed 11, 500 replications, `n_boot` = 100): the bootstrap region covers 0.696, 0.834, 0.892 and 0.942 against 0.526, 0.772, 0.872 and 0.942 for 3, 5, 10 and 30 replicates per standard, so it does not restore the nominal level at small replicate counts; no published small-sample correction is implemented.
- Lot risks for polytope regions when the true values of the items share one
  normal lot effect: `engineering.risk.polytope_lot_risks_exchangeable` and
  `engineering.risk.ExchangeablePolytopeLotRisks` give the consumer's and producer's risks
  as expectations over the lot effect of products of single-item probabilities
  with the item law shifted by the lot effect (tensor Gauss-Hermite rule, two
  orders, lattice and quadrature errors reported separately), equal to
  `engineering.risk.polytope_lot_risks` for a zero covariance (ADR-0341, EQ-MEAS-CONF-142).
- **Aerospace propulsion and space operations** (experimental, ADR-0145).
  The new package `uncertis.engineering.aerospace` (layer 7): liquid-engine
  performance (`ideal_rocket_performance`, the area-Mach inversion, nozzle
  divergence, the Summerfield separation flag, mixture-ratio tables, the
  turbine-pump balance, `liquid_engine_model`); solid-motor ballistics
  (Vieille burn rate, tubular, end-burning and BATES grains, MEOP and burst
  margin, `solid_motor_model`); linear thermoacoustic stability (`n`-`tau`
  modes, Marble-Candel nozzle, Rayleigh index, eigenvalue sensitivities,
  `instability_probability` by Monte Carlo, polynomial chaos and FORM);
  planar ascent through the 1976 standard atmosphere with staging,
  insertion windows, dispersion intervals and ellipses and an RSS budget
  checked against Monte Carlo (`ascent_model`, `simulate_ascent`); engine
  and vehicle reliability (classical and Bayesian demonstration plans,
  heritage priors, Weibull test-time equivalence, growth, clusters with
  common cause, launch event trees); conjunction probability (exact,
  Foster, Chan, small-object, dilution, scale uncertainty, Monte Carlo);
  atmospheric entry (planar entry with optional lift, the Allen-Eggers
  closed-form checks, Sutton-Graves heating with the air coefficient of
  NASA TR R-376, ablative heat-shield sizing, entry corridors,
  `entry_model`); regenerative nozzle cooling (Bartz gas-side heat transfer,
  the wall resistance network, Dittus-Boelter coolant convection, an exact
  coolant energy balance, `nozzle_cooling_model`); micrometeoroid and
  debris penetration risk (Poisson risk algebra, parameterized single- and
  dual-wall ballistic limits, epistemic factors, shield thickness for a
  requirement, Gamma-Poisson flux updating, `mmod_risk_model`); thin-walled
  shell buckling (classical buckling, the NASA SP-8007 knockdown, Koiter's
  imperfection law with the constant of SP-8007 revision 2, a probabilistic
  knockdown, `shell_buckling_model`, thickness for a target reliability);
  engine health monitoring (a chamber-pressure digital twin with joint
  efficiency estimation by EKF and UKF, CUSUM and GLR fault detection,
  inverse-Gaussian remaining-useful-life prognostics with calibration);
  turbopump cavitation (suction head budget, suction specific speed and
  Thoma number, pump operating point, `turbopump_cavitation_model`, the
  minimum tank pressure for a target probability); post-flight entry
  reconstruction (density profile and ballistic coefficient from
  accelerometer data by filtering and by a batch Laplace fit); orbital
  lifetime and disposal compliance (`orbital_lifetime_model`, closed-form
  lifetime bounds, the highest compliant altitude with a drag sail); ascent
  wind loads (q-alpha through a synthetic wind field, exceedance by
  reliability methods and tail fits, `wind_loads_model`); attitude
  estimation and pointing (gyro and star-tracker filter with a closed-form
  steady state, Allan-variance noise identification, pointing budget);
  spacecraft power budgets (eclipse fraction, array and battery
  degradation, end-of-life energy balance, `power_budget_model`); reentry
  casualty risk (fragment demise, casualty area and expectation,
  `reentry_casualty_model`).
- **Two aerospace laboratories.** `examples/spacecraft_mission_risk_lab.py`
  follows one synthetic mission (ascent dispersion, tank buckling, debris
  risk, engine health, entry) and prints a risk summary;
  `examples/hotfire_test_campaign_lab.py` calibrates an engine model to
  synthetic hot-fire data with an emulator and a discrepancy, calibrates a
  nozzle-wall field, and chooses the next test by expected information
  gain.
- **Sensor placement for heat-flux reconstruction.**
  `measurement.design.optimal.heat_flux_sensors`: A-, D- and goal-oriented choice of
  thermocouple depths on the exact Gaussian posterior of the inverse heat
  conduction problem, with greedy and exhaustive selection.
  The guide `docs/foundations/aerospace-propulsion-uq.md`, the lab
  `examples/rocket_propulsion_uq_lab.py` and learning-path step U19. All
  example vehicles are synthetic.
- **Reliability and Bayesian updating for engineering models.**
  `stats.inference.transitional_mcmc` (TMCMC with the log evidence, model-class
  selection, model-averaged predictions, hierarchical calibration),
  `engineering.reliability.time_variant` (Rice and PHI2 outcrossing, first passage by
  Monte Carlo and subset simulation), `engineering.reliability.reliability_sensitivity`
  (FORM and score-function sensitivities, failure-indicator Sobol indices).
- **Gaussian processes.** `uq.surrogates.gp_advanced` (kernel algebra,
  derivative observations and gradient prediction, sparse DTC/FITC/VFE,
  heteroscedastic, multi-output and operator-constrained GPs) and
  `uq.surrogates.gp_bayes` (fully Bayesian hyperparameters, Bastos-O'Hagan
  emulator diagnostics, nonlinear autoregressive multi-fidelity GPs, GP
  telemetry anomaly detection with calibrated thresholds,
  GP Sobol indices with posterior uncertainty,
  Laplace GP classification, Student-t and warped processes);
  `uq.validation.KOHEmulatorCalibration` (Kennedy-O'Hagan calibration of an
  expensive simulator through a GP emulator, with the predictive variance
  split into emulator, discrepancy, parameter and noise parts);
  `uq.validation.FunctionalCalibration` (calibration of field-valued
  simulators through a principal-component basis and GP emulators of its
  weights, after Higdon et al. 2008).
- **Hybrid physics-ML models.** `uq.surrogates.reduced_order` (POD, operator
  inference, DMD, EDMD, SINDy, ensemble SINDy) and
  `uq.surrogates.physics_informed` (PINNs with exact jet derivatives, hybrid
  ODEs, residual hybrids with split-conformal intervals, DeepONet) and
  `uq.surrogates.latent_force` (latent force models: first-order channels in
  closed form, second-order and Matern forces as an exact Kalman smoother,
  inference of the unknown input).
- **Research inverse layer.** `inverse.sampling.laplace` (Gauss-Newton
  Laplace with a low-rank Hessian, RTO, RML, pCN, gpCN, DILI),
  `inverse.sampling.transport_maps` (triangular transport maps, SVGD),
  `inverse.identification.inertia` (inertia tensor from gyro data with a
  realizable parameterization and excitation design),
  `inverse.identification.thermal_network` (correlation of a lumped spacecraft thermal
  network to test data, with identifiability and flight predictions),
  `inverse.identification.modal` (Bayesian structural model updating from modal
  data with damage probabilities and damage-class selection),
  `inverse.sampling.local_approximation` (asymptotically exact Metropolis-
  Hastings with a refined local-regression surrogate, and delayed
  acceptance with it), `inverse.identification.heat_flux` (the inverse heat conduction problem
  of a slab with embedded thermocouples: Beck's sequential function
  specification, Tikhonov, CGLS and a Gaussian-process posterior, with an
  exact discrete adjoint and resolution against sensor depth),
  `inverse.benchmarks.aristoff_bangerth` (the 64-parameter elliptic
  benchmark of Aristoff and Bangerth, 2023, with an exact discrete
  adjoint), `measurement.design.bayesian.nonlinear` (nested Monte Carlo, contrastive and
  Laplace expected information gain) and `workflow.InverseStudy` (one
  seeded, counted Markdown report from spectrum to posterior comparison).

### Added (formal verification, ADR-0119, ADR-0140, ADR-0291, ADR-0319, ADR-0334)

- **Lean 4 proofs of decision-record claims** (`formal/`, Lean and Mathlib
  v4.33.1). `formal/README.md` lists the files.
  `docs/research/formal-verification/README.md` states for every claim
  whether it is proved in Lean, on paper or only numerically, and records a
  literature check of 2026-12-04. The proofs cover:
  - the reduction theorem and the 20- and 21-point degree-9 rules of the
    plane (ADR-0319);
  - the excess of the inverse-Wishart gain (ADR-0291);
  - the order-theoretic core of the unique maximum disc probability
    (ADR-0140);
  - the betting confidence sequence, e-BH and the PPI weight (ADR-0119);
  - the derivative of a quantile (ADR-0334).

  `formal/AxiomAudit.lean` prints the axioms of every main theorem: only
  `propext`, `Classical.choice` and `Quot.sound`.
- **Minimum size of fully symmetric positive Gaussian rules of degree 4
  and 5** (`formal/StatsLabFormal/PositiveRuleSymmetric.lean`, `card_ge`).
  - *Theorem.* Let `d ≥ 3`. A rule with non-negative weights that is exact
    for the fourth moments of `N(0, I_d)`, and whose node set is closed under
    sign changes and permutations of coordinates, has at least `2^d + 2d`
    nodes. The weights need not be invariant.
  - *The bound is attained.* Stroud's `E_n^{r²}: 5-3` rule, which is also the
    fourth-order conjugate unscented transform CUT4-G, has exactly `2^d + 2d`
    nodes. It is therefore the smallest such rule.
  - *For sigma-point filters.* A fully symmetric set of degree 4 or 5 with
    fewer than `2^d + 2d` points must have a negative weight. The
    `2d² + 1`-point rule, for example, has one for every `d > 4`.
  - *Checks.* `formal/scripts/check_symmetric_minimal.py` checks the
    attaining rule symbolically, and numerically to `1.3e−15` for
    `d = 3..10`.
  - *Novelty.* The bound was not found in the literature read. The research
    note (§C3b) lists the sources it did not read, so the bound is not
    claimed as new.

### Added (positive Gaussian cubature, ADR-0394)

- **Positive Gaussian cubature rules for degrees 3, 5 and 7** (experimental,
  `uncertis.measurement.positive_gaussian_rule`). The rules are also exposed
  through `positive_cubature_expectation`, `positive_cubature_transform` and
  `positive_rule_min_support`.
  - *Rules.* Every weight is positive. Degree 5 is available for `n <= 31`
    ([EQ-MEAS-FUS-152]); degree 7 for `n <= 20` ([EQ-MEAS-FUS-153]), with
    every node within radius 6.
  - *Construction.* Degree 5 keeps Stroud's orbits and thins the `2^n` cube to
    the rows of a binary code built from a Sidon set. Degree 7 combines
    equal-magnitude orbits on 3-designs (Hadamard designs and Steiner
    quadruple systems) with strength-6 sign arrays. Some dimensions use the
    rule of a larger dimension with coordinates dropped.
  - *Why.* The library's fifth- and seventh-degree rules and the Smolyak grid
    have negative weights in these dimensions. A support bound explains this:
    a positive rule needs a node with many non-zero coordinates
    ([EQ-MEAS-FUS-154]). Full sign and permutation symmetry costs `2^n + 2n`
    points (Lean), so the sign orbit has to be thinned.
  - *Benchmark* (`benchmarks/positive_cubature.py`; one machine, 2026-12-04).
    Against Smolyak at the same degree:
    - noise gain `sqrt(sum w^2)` of 0.22 or less, against 17 to 1 360;
    - no indefinite propagated covariance, where Smolyak's degree-5 covariance
      failed for 84 to 100 of 200 random maps;
    - fewer points at degree 5 for `n = 6, 9, 12` (44, 146, 280 against 85,
      181, 313) and at degree 7 for `n = 6, 9` (137, 915 against 389, 1 177).
  - *Losses.* At `n = 20` the rules need more points than Smolyak: 1 064
    against 841 at degree 5, and 12 752 against 11 561 at degree 7. Scrambled
    Sobol points at the same budget are more accurate on most test integrands
    there.
  - *Not provided.* Degree nine is refused: no positive rule was found in the
    orbit families tried.
  - *Documentation.* The research note
    `docs/research/positive-gaussian-cubature/README.md` has the results
    register, the literature register and the failed experiments.
- **Lean: Stroud 5-3 is exact to degree five for every `d >= 3`**
  (`formal/StatsLabFormal/PositiveRuleSymmetricOptimal.lean`, `min_card_eq`).
  So `2^d + 2d` is the exact minimum for sign- and permutation-closed positive
  Gaussian rules of degree four or five.

### Added (directional positive cubature for orbits, ADR-0395)

- **Directional positive Gaussian cubature** (experimental,
  `uncertis.measurement.directional_gaussian_rule`,
  `directional_cubature_transform`, `DirectionalRule`; [EQ-MEAS-FUS-156]).
  `m` Gauss-Hermite points along one whitened direction times a positive
  degree-3, 5 or 7 rule on the orthogonal complement; every weight positive;
  exact for `p(u'z) q(B'z)` with `deg p <= 2m - 1` and `deg q` up to the
  complement degree.
- **Orbit uncertainty propagation along the semi-major-axis direction**
  (experimental, `uncertis.engineering.aerospace.semi_major_axis_gradient`,
  `orbital_cubature_transform`; [EQ-AERO-ORBUQ-001]).
  - *Gain.* In the benchmark (LEO, two-body and J2), once the along-track
    drift exceeds about 0.3 rad the mean error is 3 to 5 orders of magnitude
    below the best isotropic rule with fewer points (J2, 100 periods: 1.7e-8
    with 150 points against 7.0e-5 with 429).
  - *Loss.* At small drift the classical degree-7 and degree-9 rules are more
    accurate; a degree-3 complement caps the accuracy near 1e-8 to 1e-6.
  - *Warning.* The propagated moments must not be fed into a Gaussian 2-D
    collision-probability formula: that underestimated Pc by factors of 3.4
    to 370, while the linearized covariance agreed with Monte Carlo within
    3.1%.
- `benchmarks/orbital_directional_cubature.py` with
  `benchmarks/results/orbital_directional_cubature.json`, and the note
  `docs/research/orbital-directional-cubature/README.md` (measurements,
  literature register, failed experiments).

### Added (Lean proofs of engineering uncertainty theorems, ADR-0396)

- Eight Lean files in `formal/StatsLabFormal/` prove known results with an
  engineering reading:
  - the Kalman gain minimises the Joseph-form covariance in the Loewner
    order, and a measurement update never increases the covariance;
  - the scalar Riccati recursion converges geometrically to its unique
    positive fixed point;
  - `2d + 1` samples determine harmonics `-d..d`, and `2d` samples do not;
  - aliasing;
  - the coherence uncertainty principle and Donoho-Stark;
  - uniqueness of sparse solutions from the spark and from the coherence;
  - Reuss <= Voigt, and the Weibull weakest-link size effect;
  - Cantelli's inequality, and `P_f <= 1/(1 + beta^2)` for any distribution
    of the safety margin;
  - the mean-motion derivative and the Jensen along-track bias;
  - the vis-viva partial derivatives;
  - Kepler's equation: existence and uniqueness, the bracket `|E - M| <= e`,
    and error amplification at most `1/(1 - e)`;
  - the Allen-Eggers peak deceleration is independent of the ballistic
    coefficient, the peak altitude shifts by `H log(beta_1/beta_2)`, and the
    heat-flux peak lies `H log 3` higher.
- `formal/scripts/check_engineering_theorems.py` checks the statements
  numerically, calling `linear_gaussian_update` and `AllenEggersEntry`
  where the library implements the formula.
- The note `docs/research/formal-engineering-theorems/README.md` covers
  hypotheses, literature and earlier formalisations. Cantelli's inequality is
  already in the Isabelle AFP.

### Added (Lean proofs of Chebotarev's theorem and Tao's uncertainty principle, ADR-0397)

- `formal/StatsLabFormal/ChebotarevUncertainty.lean` proves, with no `sorry`:
  - Chebotarev's theorem: for `p` prime and any primitive `p`-th root of unity
    `omega`, every square minor of the Fourier matrix `(omega^(j k))` is
    non-zero;
  - Tao's uncertainty principle for `Z/p`: `|supp f| + |supp f^| >= p + 1` for
    `f != 0`, and every pair of supports with `|A| + |B| = p + 1` occurs;
  - the same bound for the unitary DFT of `SparseRecovery.lean`, next to
    Donoho-Stark;
  - the bound and its sharpness for any matrix whose square minors are all
    non-zero.
- The proof follows Frenkel's descent modulo `zeta - 1` in `Z[X]/(Phi_p)`,
  with Tao's operator `x d/dx` and a Vandermonde system in place of
  Frenkel's degree induction. It does not depend on the open Mathlib PR
  #41258 (Donoho-Stark on finite abelian groups).
- Section 8 of `docs/research/formal-engineering-theorems/README.md` records
  the statements, the route and the literature. No formalisation of either
  result was found in a limited search; no novelty is claimed.

### Added (Lean proofs of engineering derivations, ADR-0474)

- Five Lean files in `formal/StatsLabFormal/` prove, with no `sorry`, the
  derivations behind library formulas (no library API change):
  - `SuccessRun`: the success-run size `ceil(ln(1 - C)/ln R)` is the least
    sufficient `n` and grows with `C` and `R`; it solves the same inequality
    as the zero-failure Clopper-Pearson bound; the binomial distribution
    function falls with `n`, so the bisection of `success_run_sample_size`
    with `allowed_failures` returns the least `n`;
  - `GumPropagation`: the GUM law of propagation for a linear model with
    correlated inputs, the contribution and cross-term split of
    `propagate_gum`, the uncorrelated case, `u_c <= sum |c_i| u_i`, the fully
    correlated case, and the `sigma^2 / n` Monte Carlo variance;
  - `GaussianLimitState`: `P_f = Phi(-beta)` for a linear limit state with
    `N(m, S)` inputs, the Gaussian chance constraint, the Hasofer-Lind index
    as a distance and its independence of the covariance factor, and
    `P(||u|| <= rho) <= 1 - 2 eps` for the ellipsoid of the robust counterpart;
  - `RobustAffineSupport`: the exact worst cases returned by
    `robust_affine_support` for an ellipsoid and a box;
  - `ImportanceSampling`: the log-weight of the normal proposal of
    `importance_sampling_normal_mean`, unbiasedness, the variance formula,
    the Kahn-Marshall lower bound and the zero-variance proposal.
- `formal/scripts/check_engineering_foundations.py` checks the statements
  against the library functions (16 checks).
- Every result is classical; no formalisation of GUM propagation, FORM or
  importance sampling was found in a limited search, and no novelty is
  claimed.

### Added (Lean proofs for orbital mechanics, rocketry and rigid bodies, ADR-0475)

- Six Lean files in `formal/StatsLabFormal/` prove, with no `sorry`
  (no library API change):
  - `RocketEquation`: the Tsiolkovsky equation; the closed-form speed and
    altitude of `vertical_burn_closed_form` as the unique solution of the
    thrust equation, with burnout speed `Delta v - g t_b`; the per-stage bound
    `-(1 - eps) v_e ln p`, optimality of the equal split, and the increase of
    `n` equal stages to the infinite-stage limit; the Oberth effect;
  - `TwoBodyConservation`: conservation of angular momentum, energy and the
    Laplace-Runge-Lenz vector, `|A|^2 = mu^2 + 2 E |h|^2`, and for
    `orbital_elements` the radicand as a sum of squares, `r_p <= r <= r_a`,
    `r_p + r_a = 2a` and `e < 1` exactly when `E < 0`;
  - `SmaGradient`: the Cartesian gradient returned by
    `semi_major_axis_gradient` (left open by ADR-0396);
  - `KeplerIteration`: error bounds for the fixed-point iteration and for
    Newton's method on Kepler's equation, with the constant `e/(2(1 - e))`,
    and convergence of Newton's method from `E0 = M` for `e < sqrt 3 - 1`;
  - `VirialKepler`: the virial identity and its time average;
  - `RigidBodyEuler`: the three invariants of the torque-free Euler equations,
    stability about the extreme axes, and an exact separatrix solution showing
    that rotation about the intermediate axis is unstable.
- `formal/scripts/check_orbital_mechanics.py` checks the statements against
  the library functions (16 checks). It also shows that `orbital_elements`
  loses accuracy for near-circular orbits (relative error 5.3e-5 at
  `e = 2e-6`, 1.0 at `e = 2e-8`), where the sum-of-squares form keeps 6e-11
  and 5e-9. This is recorded as a follow-up and not changed.
- Conservation in the two-body problem is already formalised elsewhere in
  Lean; no formalisation of the other results was found in a limited search.
  The `sqrt 3 - 1` threshold was not found in the sources read, and no
  novelty is claimed.

### Added (attribution of the J2 excess in directional orbit cubature, ADR-0399)

- §6.1 of `docs/research/orbital-cubature-error-bounds/README.md` explains
  why the J2 errors of the directional rule were 2 to 17 times the two-body
  model of ADR-0398. No library API change.
  - *Normaliser.* The J2 rows were measured in the J2 reference covariance
    and modelled in the two-body one; this alone accounts for a factor 1.0
    to 3.6 (3.1 in the 17 times row).
  - *J2 harmonics.* In the same covariance J2 dynamics raise the line error
    by 2.5 to 16 for 11 to 23 points (5.5 in the 17 times row): the J2 orbit
    harmonics fall by 21 to 45 per order instead of about 74. With these
    amplitudes the harmonic model matches as well as in two-body motion,
    and the line bound lies above every J2 row above the floating-point
    floor.
  - *No effect.* Secular J2 rates, the mean semi-major-axis direction and
    the RK4 step.
- `tools/check_j2.py` (NumPy, two to four minutes) and `check_j2.json`;
  Tables 7 to 10 from `tools/build_tables.py`.

### Added (a-priori error bound for directional orbit cubature, ADR-0398)

- The note `docs/research/orbital-cubature-error-bounds/README.md` gives an
  a-priori error bound for the line part of the directional rule of
  ADR-0395, explains its measured behaviour and recommends `line_points`.
  No library API change.
  - *Theorem.* A Gauss–Hermite error bound on harmonics
    `exp(ik(alpha + beta s))`, from classical ingredients. In two-body motion
    the line integrand is a sum of orbit harmonics at frequencies `kD` (drift
    standard deviation `D`), with amplitudes decaying as `exp(-rho(e) k)`
    and `rho(e) = arccosh(1/e) - sqrt(1 - e^2)`.
  - *The 15-point failure at 1.12 rad.* The harmonic model gives 8.45e-7
    against the stored 8.34e-7. For 1e-8 it asks for 23 points, the rigorous
    bound for 35. The requirement grows like `D^2`, about 900 points at one
    revolution.
  - *Complement floor.* A closed-form estimate,
    `(sqrt 2/8) |(Q_3 - E)[(y'Hy)^2]| / sigma_a^2`, gives 1.09e-8 against
    1.40e-8 measured. It scales as `(sigma/a)^2` and does not depend on the
    drift.
  - *Limits.* With J2 the errors are 2 to 17 times the two-body model.
- `tools/check_bound.py` (NumPy, about ten seconds) checks the lemmas and
  compares the bound with the stored benchmark and with direct line
  quadrature; `tools/build_tables.py` writes the tables.

### Added (engineering infrastructure, ADR-0342 to ADR-0382)

- **Independent acceptance fixtures** (ADR-0342).
  `tests/engineering_oracles.py` computes the targets AF-01, AF-02, AF-03,
  AF-05, AF-06, AF-09, AF-10, AF-11, AF-14 and AF-15 from exact fractions and
  closed forms, without importing `uncertis`.
  `tests/test_engineering_acceptance_fixtures.py` compares the existing
  linear algebra, source-graph, design, streaming, propagation, conjunction
  and FIR APIs with them. `docs/research/engineering-acceptance-fixtures.md`
  lists the status of AF-01 to AF-15.
- **Derivative products and a strict policy at kinks** (experimental,
  ADR-0343).
  - `numerics.jacobian_vector_product` is one forward pass with a single dual
    tangent.
  - `numerics.value_and_vjp` and `numerics.value_and_hvp` return the existing
    reverse products together with the value and the work done.
  - `numerics.DerivativeProduct` is the result record.
  - Inside the context manager `numerics.strict_kinks`, `abs` at 0 and
    `hypot` at the origin raise `NonDifferentiableError` in forward and
    reverse mode instead of returning the derivative 0. The default is
    unchanged.
- **Derivatives of an implicit solve** (experimental, ADR-0344).
  - `numerics.linear_implicit_tangent`, `linear_implicit_adjoint`,
    `residual_implicit_tangent` and `residual_implicit_adjoint` give the
    tangent along a direction, and the adjoint gradient of a scalar goal,
    through `A(theta) u = b(theta)` or `F(u, theta) = 0`. The adjoint takes
    one transposed solve.
  - Each result carries an `ImplicitCertificate` of scaled residuals and solve
    counts.
  - These cases are refused: a singular system, an unconverged primal point
    (unless `allow_uncertified=True` flags it), and shape, finiteness, goal or
    missing-derivative errors.
  - `core.MODULE_STABILITY` labels single modules inside an older
    package as experimental, and `package_stability` reads it.
- **Exact sensitivities of fixed-step RK4 and of an event time**
  (experimental, ADR-0345).
  - `numerics.rk4_state_sensitivity` carries the exact derivative of the RK4
    step map.
  - `numerics.rk4_event_sensitivity` returns the event time, the event state
    and their derivatives `dt*/dtheta = -(g_x S + g_theta)/(g_t + g_x v)`.
    The sensitivity is interpolated on the Hermite step. By default the result
    is the derivative of the located time; `event_derivative="flow"` gives the
    continuous-event form.
  - Touches and non-transversal crossings raise `NonTransversalEventError`.
    A dip inside one step raises `UnresolvedEventError`.
- **One-sided exact binomial bound** (experimental, ADR-0346).
  - `stats.inference.clopper_pearson_bound` returns the exact one-sided
    Clopper-Pearson limit.
  - With no successes the upper limit is `1 - (1 - confidence)^(1/n)`, given
    in closed form and accurate at `n = 1e12`.
  - It equals the endpoint of `clopper_pearson_interval` at the level
    `2 * confidence - 1`, for `confidence > 1/2`.
  - It is for independent identically distributed draws only.
- **Two-phase importance sampling** (experimental, ADR-0346).
  - `uq.monte_carlo.estimate_two_phase_importance` runs a cheap model on every
    importance draw. It runs the expensive model on a subset chosen with a
    known probability `s(z)` and uses the unbiased term
    `w (L + B (H - L) / s)`.
  - `s = 0` is refused wherever `H` may differ from `L`.
  - `result.cost(c_L, c_H)` gives the weighted cost.
  - `uq.monte_carlo.defensive_mixture` builds `q = alpha p + (1 - alpha) r`,
    whose weights are bounded by `1/alpha`.
- **Linear Gaussian model with source-graph errors** (experimental, ADR-0347).
  - `uq.LinearSourceModel` and `uq.SourceData` use only the structured
    (Woodbury) covariance. They give the exact log likelihood, score, Fisher
    information, posterior and log evidence; the expected information gain of
    the parameters or of a linear goal; and the MAP point by a Newton step or
    by gradient iterations with an analytic, central-difference or reverse-mode
    gradient.
  - `uq.search_source_allocation` and `uq.shared_offset_model` score every
    integer split of a budget between readings and calibration readings with
    the model's own covariance. They agree with
    `measurement.design.search_calibration_allocation` wherever both accept the input.
  - At n = 1000 the dense `SourceLikelihood` setup took 260 s, against
    0.034 s for the structured path (measured before the solve refinement was
    added).
- **Factor reuse, backward error and an opt-in symmetry check** (ADR-0348).
  `solve_many` on both retained Cholesky factorizations (the new
  `numerics.linalg.ReusableCholeskyFactorization` protocol; the older protocol is
  unchanged), `numerics.linalg.scaled_residual` and `numerics.linalg.ScaledResidual` (normwise
  backward error in a declared norm, also as `factorization.scaled_residual`),
  and an opt-in `symmetry_tolerance` on `numerics.linalg.cholesky`, `numerics.linalg.solve_spd`
  and the `PythonBackend` and `NumPyBackend` methods `cholesky`, `factorize`
  and `solve_spd`, declared on the new `numerics.linalg.SymmetryGuardedBackend`, with
  `numerics.linalg.check_symmetric`. By default the lower triangle is still read
  without a check. The fixed-accuracy benchmark `benchmarks/dense_perf.py`
  stores its raw timings ([EQ-LINALG-FACT-001], [EQ-LINALG-FACT-002]).
- **Tail parity of nine distribution families** (verification only,
  ADR-0349). `tools/oracles/generate_distribution_tail_oracles.py` stores 1943
  mpmath references (60 and 90 digits, a residual check on every continuous
  inverse, SciPy beside them) for the density, distribution, survival,
  logarithmic and inverse functions in the bulk and at tail masses down to
  1e-1000. `tests/test_distribution_tail_parity.py` requires declared minimum
  log relative errors. It found 103 `log_cdf` and `log_sf` values that fall
  short (67 return `-inf` where the exact value is finite, 36 in the subnormal
  band keep 5 to 9 digits); they are recorded as known shortfalls in
  `docs/research/distribution-tail-parity.md`.
- **Indexed block streams and a block executor** (ADR-0350).
  `core.run_blocks` gives block `i` the stream
  `derive_seed(root, "block", i)`, runs the blocks serially, on threads or in a
  spawn-context process pool, returns the results in block order with a fixed
  pairwise merge tree (`merge_tree`), and writes atomic JSON checkpoints that
  are validated on resume (schema, seed, sizes, config digest, block digests),
  so only missing blocks are rerun. Failures raise `BlockExecutionError` with
  the block index ([EQ-RNG-BLOCK-001]).
- **Stochastic calibration suite** (ADR-0351).
  `benchmarks/stochastic_calibration.py` and
  `docs/research/stochastic-calibration.md` check the coverage of the normal
  mean interval, the Wilson and Wald intervals at `p = 1e-3`, importance
  sampling of a normal tail and randomized QMC against analytic targets, with
  a protocol whose numbers were fixed before the validation run (disjoint
  development and validation seeds, a Wilson-interval acceptance rule, a bias
  check in Monte Carlo standard errors) and two negative controls. The
  recorded run (1000 replicates per case) reports two failed calibration cases
  and keeps every replicate's output; `tests/test_stochastic_calibration.py` is
  the fast regression test ([EQ-MLAB-MCSE-003] to [EQ-MLAB-MCSE-005]).
- **A reverse sweep through the fixed-step RK4 flow** (experimental,
  ADR-0353). `numerics.rk4_adjoint_gradient` and `numerics.AdjointGradient`
  give the exact gradient of a scalar objective of the RK4 flow by one forward
  and one backward sweep through the stages of every step. The objective may
  combine a terminal cost, a running cost, weighted least-squares observations
  and an initial state that depends on the parameters. Uniform checkpointing
  (`checkpoint_interval`) is deterministic and gives bit-identical gradients;
  the result reports the states stored, the steps recomputed and the
  evaluations. Vector-Jacobian products come from the reverse-mode tape or
  from user callables ([EQ-NUM-ODE-007], [EQ-NUM-ODE-008]).
- **Log-space importance weights and a counted non-finite policy**
  (experimental, ADR-0354). `stats.descriptive.LogWeightAccumulator` is a mergeable
  accumulator of log-weights, zero weights included. It reports the log total
  weight, the Kish effective sample size and the largest normalized weight
  without overflow for weights such as `exp(+-800)`. `RunningMoments`,
  `WeightedRunningMoments` and the new accumulator take an optional
  `nonfinite="count"` policy that excludes and counts NaN and infinite values
  instead of raising, reported through `stats.descriptive.NonFiniteCounts`, the
  representation and `observed_count`. The default stays `"raise"`, and
  existing outputs are bit-identical. `benchmarks/streaming_memory.py` streams
  1e5, 1e6 and 1e7 scalar samples in chunks and records a `tracemalloc` peak
  of 4.07 to 4.08 MiB at every size ([EQ-STAT-STREAM-008], [EQ-STAT-STREAM-009]).
- **Dataset manifests and offline CSV ingestion** (ADR-0355).
  - `measurement.DatasetManifest` is immutable canonical JSON with a digest.
    It records the raw-file size and SHA-256, source, licence note, parser
    and schema versions, typed columns with units and missing tokens,
    quality-flag and uncertainty-field meanings, transformation history and
    pre-registered splits. `verify` refuses a changed, missing or out-of-root
    file, unsafe paths, and schema or unit drift.
  - `measurement.read_dataset_csv` takes an explicit delimiter and decimal
    mark. It keeps missing cells distinct from zero, reports invalid cells
    and duplicate ids or keys, and converts to `ObservationBatch`.
  - `measurement.plan_unit_split` and `assign_rows` make a reproducible split
    by an independent unit through the seed lineage, never by rows.
  - `measurement.derived_cache_key` combines the raw hashes, column
    definitions, splits, parser version and configuration.
  - `read_csv_rows_limited` gained an optional `delimiter` keyword.
- **Log bin masses of Gaussian readings in the far tails** (experimental,
  ADR-0357).
  - `measurement.design.log_bin_mass` and `measurement.design.code_log_bin_mass` give the log of
    `Phi(b') - Phi(a')` and its derivatives in `mu` and `sigma`, for bins at
    any distance, with infinite saturation edges, straddling the mean or very
    narrow. Zero-width bins and log masses below the smallest double are
    reported as `"empty"` and `"unrepresentable"`.
  - `measurement.design.censored_log_likelihood` and `measurement.design.truncated_log_likelihood`
    give the interval likelihood, and the same renormalised by the selection
    probability ([EQ-MEAS-DES-137] to [EQ-MEAS-DES-139]).
  - Reference bins at 0, 5, 20, 40 and 1000 standard deviations, and at
    extreme widths and scales, are computed to 40 digits by
    `tools/oracles/generate_quantized_tail_oracles.py`.
- **Batch Gaussian log densities** (experimental, ADR-0358).
  - `stats.multivariate.batch_log_pdf` and `stats.multivariate.BatchLogDensity` give the
    log density of one `MultivariateNormal` at `n` points.
  - The factor the law already holds is reused, the constant is formed once,
    and the points are whitened in blocks of at most `max_block`. No
    `(n, d, d)` array is formed, and generators are accepted.
  - Squared norms are added with `math.fsum`; row order and optional labels
    are kept.
  - The values are bit-identical to `log_pdf` under the Python backend and
    equal to it to rounding under NumPy.
  - The new protocol `numerics.linalg.WhiteningCholeskyFactorization` adds a block
    whitening method to both factorizations.
  - The benchmark is `benchmarks/batch_gaussian.py` ([EQ-DIST-MVN-008]).
- **Exact derivatives of state-space model objects** (experimental,
  ADR-0356).
  - `inverse.filtering.dual_matrix_derivatives` and `inverse.filtering.dual_vector_derivatives`
    give exact derivatives of the six objects of a
    `StateSpaceObservationModel` from dual numbers, one call of the model
    function per evaluation, for its `*_derivatives` arguments
    ([EQ-FILT-KF-006]).
  - The tests check the existing exact score against the stacked Gaussian with
    exact derivatives, closed forms, a step study with its Taylor slope, score
    moments with missing readings and `measurement.design.state_space_fisher_information`.
- **Stopping a Monte Carlo mean on a confidence sequence** (experimental,
  ADR-0360).
  - `measurement.design.sequential_bounded_mean` and `measurement.design.SequentialStoppingResult`
    stop a Monte Carlo mean at a target half-width, absolute or relative, on
    the existing predictable plug-in confidence sequences of
    `measurement.design.sequential.betting`, for independent draws in declared bounds. The
    coverage of the interval at stopping holds under optional stopping
    ([EQ-MLAB-MCSE-006]).
  - `benchmarks/sequential_stopping.py` compares it with nominal normal and
    Student intervals that stop at the first narrow one. In the recorded run
    (1000 and 10000 replicates) the sequence covered 0.986 to 1.000 with 3.2 to
    3.8 times the draws. The nominal rules covered 0.924 to 0.949, with a
    shortfall detected in three of four cases.
- **Retry and cancellation for the block executor** (experimental,
  ADR-0359).
  - `core.run_blocks` takes opt-in `retries=` and `retry_on=`: a failed
    block is rerun from its original stream, and the attempts are recorded in
    the result and in the checkpoint.
  - `cancel=` (a `CancelToken` or a callable) stops a run between blocks with
    `BlockRunCancelled`, which lists finished and unfinished blocks and never
    carries a total.
  - `checkpoint_status` reports finished blocks, gaps, attempts and leftover
    temporary files; `recover_temp=True` adopts a complete temporary file
    when the manifest is missing.
  - `BlockRun.thread_caps` records the BLAS thread-cap variables that were
    set. The library sets none.
- **Public signature snapshot and release evidence manifest** (ADR-0361).
  - `docs/api-signatures.json` and `tools/generate_api_signatures.py` record
    the kind, stability label and call signature of every public name, written
    so that the file is identical on Windows and Linux and on Python 3.11 to
    3.13 (annotations omitted, float defaults to ten digits, object defaults by
    type name, cached functions by the signature of the wrapped function).
  - `tests/test_release_evidence.py` fails when a stable or provisional
    signature changes, a name is removed or renamed (the message points to the
    deprecation rule) or a name is added, until the file is regenerated.
    Experimental names may be added, changed or removed.
  - `tools/release_evidence.py` writes a release evidence manifest (JSON and
    Markdown): commit and diff against a baseline, versions, counts, the
    stability matrix, the SHA-256 and recorded environment of every stored
    benchmark result, the status of every queue item of the progress ledger
    and optional test-log summaries. It does not run tests, does not use the
    network and states that it is evidence, not a certification.
  - `tools/build_presentation_data.py` gained `exact_counts`, which the deck
    floors and the manifest both read; its output is unchanged.
- **Posterior covariance of a few quantities of interest** (experimental,
  ADR-0362).
  - `inverse.qoi_posterior_covariance` solves `(I + K'K) w_i = P' g_i` with one
    conjugate-gradient run per quantity in the prior-whitened coordinates. It
    returns `G C_post G'` with its cross covariances, the iterations and the
    recomputed true relative residual of every solve, and the applications of
    `A`, `P` and `G`. It raises on a non-positive curvature, an exhausted
    budget or a failed true-residual check, and reports the predicted
    measurement covariance `G C_post G' + R_new` separately.
  - `inverse.qoi_low_rank_covariance` takes a `LowRankGaussianPosterior` or a
    converged `MatrixFreeLIS` and returns the truncated matrix with a derived
    bound of its excess over the exact one, valid when the retained pairs are
    the leading eigenpairs ([EQ-INV-LG-010], [EQ-INV-LG-011]).
  - The benchmark is `benchmarks/qoi_covariance.py`.
- **Stochastic Lanczos log-determinant and a trace-estimator audit**
  (experimental, ADR-0363).
  - `numerics.linalg.stochastic_lanczos_logdet` and `numerics.linalg.LogDetEstimate` (module
    `numerics.linalg.stochastic_quadrature`): the log-determinant of an SPD operator
    from Rademacher probes and Lanczos quadrature, with the standard error over
    probes, the number of probes and steps, the operator applications and a
    separately reported truncation indicator (the change between `m` and
    `m // 2` steps on the same probes; a diagnostic, not a bound). A
    non-positive or numerically zero Ritz value or a non-finite coefficient
    raises. EQ-LINALG-KRY-010 records the method as classical and not read.
  - `numerics.linalg.conjugate_gradient` gained two keyword-only options, both off by
    default so that every existing result is bit identical:
    `verify_residual` confirms the stopping test against the true residual
    `b - M x` and restarts from it when the recursive residual had drifted
    (new stop reason `"stagnation"`, a heuristic signal that returns the best
    checked iterate), and `raise_on_breakdown` raises at a non-positive
    curvature.
  - `benchmarks/trace_logdet.py` with stored results measures the coverage of
    `estimate +/- 2 SE` and the error against the number of probes of
    `hutchinson_trace` and the new estimator on a diagonal, a Dirichlet
    Laplacian and a low-rank-plus-identity operator at `n = 10, 100, 1000`.
    The new estimator covers 0.08 on the Laplacian at `n = 1000` with 20 steps
    and 64 probes, because of the quadrature truncation; the 4-probe intervals
    of both estimators cover 68 to 90 percent.
- **Oracle registry with consumer, digest and producer-import checks**
  (ADR-0364).
  - `docs/oracle-registry.json` and `docs/oracle-coverage.md`, generated by
    `tools/generate_oracle_registry.py` from `tools/oracle_registry_metadata.py`:
    25 oracle fixtures (the acceptance fixtures `AF-01` to `AF-15` and ten
    stored-data fixtures, among them `CALIB-MM-01` of ADR-0368,
    `TAIL-DITHER-01` of ADR-0375 and `CALIB-AI-01` of ADR-0380, plus the 128 `FX-` measurement fixtures under
    `measurement_fixtures`, ADR-0376) with oracle type, producer, consumers, the
    CRLF-normalised SHA-256 of the stored files, the tolerance as the consumer
    states it and the import status of each producer, and a coverage matrix of
    oracle types against packages with evidence axes E1 to E4.
  - Mutation checks (`tests/oracle_mutations.py`) install an omitted
    log-determinant, a flipped adjoint sign and a diagonalized shared
    covariance in memory; the matched existing tests fail in all five
    variants.
  - `tests/test_oracle_registry.py` fails on an unknown or duplicate fixture
    ID, a fixture without a consumer, a changed data file, an unaccounted
    stored file, and a producer that imports `uncertis` (followed through
    repository modules) or an unlisted third-party module against its
    registration.
- **Persisted, mergeable streaming state** (experimental, ADR-0366).
  - `stats.descriptive.RunningMoments.minimum`, `maximum` and `extremes_known`, and
    the coordinatewise `RunningCovariance.minimum` and `maximum`: exact
    extremes, merged by `min` and `max`. A pickle written by an earlier
    version loads with unknown extremes; a pickle written by this version
    cannot be read by an earlier one.
  - `stats.descriptive.ModelCallCounter`, a mergeable counter of calls, successes,
    failures by declared class and non-finite results, with `evaluate` and
    `require_all_succeeded`.
  - `to_state()` and `from_state(state)` on `RunningMoments`,
    `WeightedRunningMoments`, `RunningCovariance`, `ExceedanceCounter`,
    `LogWeightAccumulator` and `ModelCallCounter`: a versioned JSON state with
    floats written as exact `float.hex` text and no pickle. A state of the
    wrong type, version, shape or internal consistency is refused through
    `stats.descriptive.AccumulatorStateError` (EQ-STAT-STREAM-010 to
    EQ-STAT-STREAM-012). Existing outputs are bit-identical to the base
    commit.
- **Preconditioned conjugate gradients, MINRES and the matrix-free trace term
  of the Gaussian Fisher information** (experimental, ADR-0367).
  - `numerics.linalg.conjugate_gradient` takes an optional `preconditioner`, an SPD
    operator applied to the residual. The stopping test stays on the
    unpreconditioned residual and `verify_residual` keeps its meaning; a
    non-positive `r'P r` ends with `"preconditioner_breakdown"` or raises. The
    result is a `PreconditionedKrylovResult` with the count of preconditioner
    applications; without a preconditioner the call and its result are
    unchanged bit for bit.
  - `numerics.linalg.jacobi_preconditioner` and `numerics.linalg.block_jacobi_preconditioner`
    refuse a non-positive diagonal entry or a block that is not SPD, and carry
    a counted `setup_cost`.
  - `numerics.linalg.minres` returns the minimum-residual iterate for symmetric
    indefinite systems (derived here; a recursive stop is confirmed against
    the true residual), with a symmetry probe `numerics.linalg.check_operator_symmetry`.
  - `measurement.design.gaussian_fisher_trace_term` and
    `measurement.design.matrix_free_gaussian_fisher_information` give the trace term
    `tr(R^-1 R_i R^-1 R_j)` of the Gaussian Fisher information from operators,
    by Rademacher probes and CG solves, with standard errors and solve counts
    (EQ-LINALG-KRY-011, EQ-LINALG-KRY-012, EQ-MEAS-DES-140).
- **Calibration of MCMC and multilevel Monte Carlo uncertainty** (ADR-0368).
  - `benchmarks/mcmc_mlmc_calibration.py` with a protocol written before the
    recorded run, stored results in
    `benchmarks/results/mcmc-mlmc-calibration-*.json` and the test
    `tests/test_mcmc_mlmc_calibration.py`.
  - Coverage of `mean +/- 2 MCSE` for the posterior mean of
    `adaptive_metropolis` on a normal, a correlated bivariate normal and a
    gamma target at three chain lengths (400 replicates each): 0.927 to 0.968,
    one of 12 rows below the nominal level by the Wilson rule.
  - Two negative controls that the coverage rule flags; simulation-based
    calibration of the library sampler on a conjugate normal model (thinned
    chain not flagged, unthinned chain and both controls flagged).
  - Coverage of `multilevel_monte_carlo` against the exact finest-level mean
    of Euler paths of geometric Brownian motion (0.948 to 0.963), with the
    reported bias estimate about twice the exact bias.
  - Registered as `CALIB-MM-01` in the oracle registry.
- **Reverse-mode gradient through a terminal event of the fixed-step RK4
  flow** (experimental, ADR-0369). `numerics.rk4_event_adjoint_gradient` and
  `numerics.EventAdjointGradient` give the gradient of a cost
  `phi(t*, x(t*), theta)` at the terminal event by one forward search and one
  reverse sweep, whatever the number of parameters. The derivative is that of
  the located event of the discrete flow (the object of `rk4_event_sensitivity`
  with `event_derivative="locator"`), with the jump term of the event time
  derived in EQ-NUM-ODE-009; the smooth part reuses the checkpointed sweep of
  `rk4_adjoint_gradient`. A non-transversal crossing, a touch, an unresolved
  pair of crossings and no event within the horizon are refused.
- **Time-varying models and known controls in the Kalman score and
  information** (experimental, ADR-0370). `inverse.filtering.PerStep`, the arguments
  `control_matrix` and `control_matrix_derivatives` of
  `StateSpaceObservationModel`, the keyword `controls` of its
  `log_likelihood`, `score`, `information` and `simulate`, the argument `step`
  of `at` and `derivatives` and the field `ModelDerivatives.control_matrix`
  give step-dependent `F`, `Q`, `H`, `R` and `B` and known control inputs in
  the exact Kalman score and expected Fisher information (EQ-MEAS-DES-141). A
  model without a `PerStep` and without controls gives its previous results bit
  for bit; the results agree with the exact dense stacked Gaussian to below
  1e-15 (scaled, with exact derivatives).
- **Goal-oriented sensor selection with matrix-free QoI covariance**
  (experimental, ADR-0371). `measurement.design.greedy_goal_sensor_design` and
  `measurement.design.GoalSensorDesignResult` select sensors (rows of a forward operator
  given by actions) greedily for the weighted trace of the posterior
  covariance of a few linear quantities of interest, through
  `inverse.qoi_posterior_covariance`, so that no `n x n` posterior is formed.
  One call per round returns the rank-one update of every candidate in
  `q + |R|` solves instead of `q |R|`. The result reports the criterion path,
  the margins, a posteriori and a priori error bounds, and the solve and
  application counts. The routine refuses an empty candidate set, a budget
  above the number of eligible candidates and a zero goal. It selects the same
  sensors as `greedy_linear_design(criterion="goal")` on the tested problems
  when every round is resolved and each gain exceeds its error bound, and it
  stops early (`no_resolved_gain`) where the dense route would take a positive
  gain below that bound. Greedy is not optimal; the tests exhibit the gap to
  `exhaustive_linear_design` (EQ-DES-GSEL-001).
- **Manifest-checked campaign data and a data report** (experimental,
  ADR-0372).
  - `ExperimentCampaign.ingest_manifest` verifies a `DatasetManifest` (label,
    optional pinned digest, columns and units against the campaign, size and
    SHA-256 of every raw file, a second hashed read at read time, the declared
    splits). It records the manifest, its digest, the label, the file hash,
    the transformation steps, the rows per split part and a derived-cache key
    in the `ingest` event, which a resumed record checks again.
  - `workflow.campaign_data_report`, `campaign_data_report_json` and
    `campaign_data_report_markdown` build a JSON document and a short Markdown
    text from the record (provenance, label, splits, cache keys, analysis
    steps). `claim="real_data"` raises `DataClaimError` unless every batch is
    labelled `real_data`.
  - `ExperimentCampaign.ingest` is unchanged.
- **One gradient-provider protocol** (experimental, ADR-0373, guide section
  32). `uncertis.numerics.GradientProvider`, a `runtime_checkable` protocol
  whose `value_and_grad(x)` returns a `GradientResult` (value, gradient, the
  method that ran, `exact`, the declared step of an approximation, calls of the
  function and reverse sweeps, and the fallback reason), with adapters that
  leave the wrapped routes unchanged: `EvaluatorGradientProvider`
  (`GradientEvaluator`), `ProductGradientProvider` (`value_and_vjp` and
  `jacobian_vector_product`), `Rk4AdjointProvider` and
  `Rk4EventAdjointProvider`. `exact_only=True`, or the wrapper
  `ExactOnlyProvider`, refuses an approximation with an
  `ApproximateGradientError` that names the route and the reason, and
  `compare_gradients` reports the largest relative difference per coordinate of
  two providers at given points. An analytic gradient and a user-supplied
  `vjp_y`, `vjp_theta` or `event_gradient` are the caller's claim: the first is
  accepted as exact, the others are reported as not exact. Second derivatives,
  vector-valued functions, the implicit adjoints and accepting a provider in
  the engines are not covered.
- **Block timeouts that stop a stuck process worker** (ADR-0374, guide section
  33). `core.run_blocks(..., timeout=seconds)` stops a block that runs
  too long in process mode by terminating its worker process and starting a
  fresh one for the next block. The attempt is recorded as
  `BlockAttempt(outcome="timeout", error_type="BlockTimeout")` and counts as one
  attempt under `retries`/`retry_on`; a final timeout raises
  `BlockExecutionError` with a `BlockTimeout` cause (new class, a
  `TimeoutError`). The limit is a minimum, not a precise limit. Finished blocks
  and the checkpoint stay valid, a resumed call recomputes only the unfinished
  blocks, and a run whose timed-out blocks succeed on retry has the results and
  reduced total of a run without timeouts. Thread and serial runs refuse
  `timeout` with `ValueError`. Without `timeout` every call, result and
  manifest is unchanged (pinned digests); a timed run that succeeds with no
  thread-cap variable set writes the same manifest bytes, while a cap variable
  adds `thread_caps` and a failed block adds attempt records, also with
  `retries=0`. In timed mode a worker that dies is attributed to its block
  (`WorkerDied`, not retried). Cluster templates and remote schedulers are not
  provided.
- **The dithered quantizer in the far tails** (experimental, ADR-0375,
  EQ-MEAS-DES-142, guide section 34). `measurement.design.quantizer_log_bin_mass(code, mu,
  sigma, quantizer)` returns the log mass of a code and its slopes in `mu` and
  `sigma` for the undithered and the non-subtractive dithered quantizer. For
  the dithered one it is accurate to a few `1e-16` in the regime of the box
  integrals (a nearer corner at least ten standard deviations out, or a narrow
  box at any distance) out to `1e100` standard deviations; outside it the
  closed form is used, with an error up to `9.3e-13`. `quantized_score`
  and `bin_probabilities` use the same kernel in the regime. The reference records are registered as `TAIL-DITHER-01`.
- **The measurement fixtures in the oracle registry** (ADR-0376, guide section
  35). The registry now lists the 128 `FX-` measurement fixtures (65 published
  examples, 52 closed forms, 5 cross-route checks, 4 secondary examples, 2
  conventions) under `measurement_fixtures`, with their consumer tests,
  tolerances as written in them, value links and the same producer-import
  check, plus three fixture-level mutation checks. The producer import scan
  reads a dynamic import with a literal name as that import, and the
  command-line check accepts the `history` that a reasoned refresh keeps on the
  catalogue records. The registry records what is written in the repository; it
  does not check a catalogue class against its cited source.
- **Deflated trace estimator** (experimental, ADR-0377, guide section 36).
  `uncertis.numerics.linalg.deflated_hutchinson_trace` estimates `tr(A)` from operator
  products only: a Gaussian sketch and its orthonormal basis `Q` (`k`
  applications), the exact trace `tr(Q'AQ)` on that subspace (`k` more), and
  Rademacher probes of `(I - QQ') A (I - QQ')` for the rest of the budget
  (`EQ-LINALG-KRY-013`, derived here; the deflation idea is that of Hutch++,
  `REF-MEYER-MUSCO-MUSCO-WOODRUFF-2021`, of which only the arXiv abstract page
  was read, so its split and guarantees are not claimed). The estimate is
  unbiased for every subspace, the result reports the split, the rank, the exact
  and stochastic parts, the counted applications and a variance estimate of the
  estimate, a budget that covers the dimension reads the exact diagonal, and the
  refusals are a non-square operator and a budget or rank that leaves no probe.
  On a 40-dimensional matrix with 30 applications the variance ratio against
  `hutchinson_trace` was 578 and 66 for two decaying spectra and 0.036 (worse)
  for a flat one (200 seeds). `hutchinson_trace` and
  `stochastic_lanczos_logdet` are unchanged.
- **A reset at an event, forward and reverse** (experimental, ADR-0378,
  EQ-NUM-ODE-010, guide section 37). `numerics.rk4_event_reset_sensitivity` and
  `numerics.rk4_event_reset_adjoint_gradient` apply a state reset
  `y+ = R(t*, x-, theta)` at the located event of the fixed-step RK4 flow, run
  on to a final time and return the derivative of the discrete object
  (including the dependence of the post-reset step on the event time) in forward
  and in reverse mode, with the sensitivity jump at the reset; the two agree to
  rounding on the bouncing-ball example and equal a complex-step derivative of
  an independent implementation. The error against the exact hybrid flow is
  fourth order for the objective and third order for the gradient (measured on
  one ball with linear drag). A second event before the final time, an event at
  the final time, no event before it, a search cut by `max_steps` and a reset
  that re-crosses at once are refused with `numerics.EventResetError` and a
  reason; `numerics.Rk4EventResetAdjointProvider` adapts the reverse route to
  the gradient-provider protocol. Not covered: several resets, a change of mode,
  adaptive steps, other methods, user derivatives for the reset route.
- **Exact score of the extended Kalman filter objective** (experimental,
  ADR-0379, `EQ-FILT-EKF-002`, guide section 38).
  `uncertis.inverse.filtering.ExtendedKalmanObjective` differentiates the innovation
  quasi-log-likelihood of the extended Kalman filter with respect to parameters
  in the dynamics, the measurement map, their Jacobians and the covariance and
  prior objects: the recursion is run once on forward-mode dual numbers, so one
  pass returns the value and the whole gradient, exact for the program up to
  rounding (derived here); the Jacobian is differentiated as a function of the
  estimate, so second derivatives of `f` and `h` enter. It is the derivative of
  the EKF objective, not of the likelihood of the nonlinear model. `evaluate`
  returns the value, the score, the per-step terms and scores and the filtered
  means; `at(theta)` returns the matching `NonlinearStateSpace` for
  `extended_kalman_filter`. A linear model reproduces
  `StateSpaceObservationModel.score` to rounding, two nonlinear models agree
  with central differences of the existing filter to below 1e-9 and a
  polynomial model with exact rational arithmetic to below 1e-10 (tested
  bounds). Refusals: covariances that are not valid (as `NonlinearStateSpace`),
  an innovation covariance that is not positive definite (the step is named), a
  function that rejects dual numbers (named, with the reason), shape and value
  errors. Not covered: an expected information for the nonlinear model, the
  unscented filter, controls, step-dependent objects, central-difference
  Jacobians. `extended_kalman_filter` and `StateSpaceObservationModel` are
  unchanged.
- **Calibration of adaptive importance sampling uncertainty** (ADR-0380, guide
  section 39). `benchmarks/adaptive_importance_calibration.py` is a
  preregistered calibration study of the uncertainty reported by
  `cross_entropy_importance_sampling`, `improved_cross_entropy` and
  `sequential_importance_sampling` (29 units, 400 replicates each, closed-form
  failure probabilities from 2.3e-2 to 2.9e-7, a corner and a two-branch
  problem, four negative controls, development and validation seeds, Wilson
  limits, the power of the refutation rule, effective sample size splits), with
  stored results registered as `CALIB-AI-01` in the oracle registry and
  `tests/test_adaptive_importance_calibration.py`. Findings: no shortfall is
  detected for the default cross-entropy and the improved cross-entropy on the
  linear tails (coverage 0.93 to 0.97; `ce-n200-b3` is refuted at the boundary,
  pooled 560 of 600 post hoc); sequential importance sampling undercovers (0.93
  to 0.81) and reports no warning; the improved method is 7 percent high on the
  corner problem; a fixed proposal with infinite-variance weights was not
  detected, and the power of the rule against it was not measured. No library
  code changed.
- **Tab-separated and JSON Lines files under the dataset manifest** (experimental,
  ADR-0381, guide section 40). `read_dataset_table(manifest, root)` reads a
  manifest's file with the reader its `parser` field declares (`PARSER_CSV`,
  `PARSER_TSV`, `PARSER_JSONL`) and returns the same `IngestTable`, with the
  same file hash, column types and units, missing tokens, identifier and
  duplicate rules, splits and derived-cache keys as the CSV route;
  `DatasetFormatError` refuses a format the manifest does not declare.
  `CsvFormat.tsv()` is the CSV reader with a tab delimiter (no second parser).
  `read_dataset_jsonl` and `JsonlFormat` read one JSON object per line with
  checked JSON types (a number, an integer literal, a string, `null` as
  missing), numbers read from their literal text, `NaN` and infinity refused,
  malformed lines, repeated keys, absent keys and undeclared keys refused or
  recorded by line number, and an optional units line.
  `ExperimentCampaign.ingest_manifest` accepts both formats through the
  manifest (the stored text is the file as received; `indication_csv_text`
  hands the indication reader the same cells as comma text and replays on
  resume). `load_json_limited(..., numbers_as_text=True)` returns number
  literals as `JsonNumberText`. The comma route is unchanged (stored literals of
  digests, cache key and campaign record). Not covered: binary formats,
  compressed files, downloads, a units row or units line in a campaign, nested
  JSON values.
- **An offline software bill of materials in the release evidence** (ADR-0382,
  `REF-CYCLONEDX-BOM-1-6`, guide section 41). `tools/generate_sbom.py` writes a
  deterministic software bill of materials in the CycloneDX 1.6 JSON field
  names (package, runtime dependencies, optional extras with their version
  constraints, and the SHA-256 of a built wheel and sdist when given their
  paths; no time stamp unless supplied). The committed `docs/sbom.cdx.json` is
  checked against a fresh build, the release evidence manifest has a new `sbom`
  key and its command line takes `--wheel` and `--sdist`, and the CI `package`
  job prints the record of the built files. Not covered: vulnerability
  scanning, lock files, signing, provenance attestations, validation against
  the full CycloneDX schema.
- `docs/foundations/engineering-infrastructure.md` (learning-path step C7), the
  progress ledger `docs/research/engineering-infrastructure-progress.md` and
  the baseline record `docs/research/engineering-baseline.json`.

### Added (mathematical infrastructure, ADR-0383 to ADR-0393)

- **Sparse storage** (`uncertis.numerics.linalg.sparse`, experimental, ADR-0383):
  immutable `CSRMatrix` and `CSCMatrix` that are `LinearOperator` objects
  accepted by the existing solvers, a `COOBuilder` and `from_triplets` (stable
  counting sort, duplicates summed in input order, explicit-zero policy,
  nonfinite refusal), an `O(nnz + m + n)` transpose, `diagonal`, row and column
  norms, scaling, explicit `shift_diagonal`, `submatrix`, a symmetry report
  without a dense matrix, a size-limited `to_dense`, `sparse_add` and
  `sparse_kron`, and the assemblies `sparse_poisson_1d`, `sparse_poisson_2d` and
  `assemble_bar_stiffness` (a free-free bar reports its rigid modes instead of
  being shifted). Equation records EQ-LINALG-SPARSE-001 to 004.
- **Restarted GMRES** (`numerics.linalg.gmres` and `GMRESResult`, experimental,
  ADR-0384): GMRES(m) for general square systems by Arnoldi with modified
  Gram-Schmidt (optional second pass) and Givens rotations, right
  preconditioning, an optional flexible variant, a true residual recomputed at
  every restart and at termination, a happy breakdown counted as success only
  when the true residual meets the criterion, separate counts of restart cycles
  and inner steps, and a `status` from the shared vocabulary. Fixtures MI-09 and
  the nonsymmetric parts of MI-11 are tested against exact rational routes
  (EQ-LINALG-GMRES-001).
- **Preconditioned MINRES and backward error** (ADR-0385):
  `numerics.linalg.minres(..., preconditioner=P)` runs MINRES in the `P`-inner product
  for a symmetric positive-definite `P = M^-1` (stop reason
  `preconditioner_breakdown` for a non-positive product, success only on the
  true Euclidean residual); `numerics.linalg.normwise_backward_error` with
  `BackwardErrorEstimate` (`||b - A x|| / (||A|| ||x|| + ||b||)`, norm given or
  estimated and labelled); `KrylovResult.status` and
  `KrylovResult.stopped_by_callback`. The unpreconditioned `minres` is unchanged
  bit for bit. `conjugate_gradient` was audited against fixtures MI-07 and MI-08
  and not edited.
- **KKT linear algebra and the equality-constrained QP** (ADR-0386):
  `numerics.linalg.kkt` (experimental) with `symmetric_indefinite_factorization`
  (`P A P' = L D L'` with 1x1 and 2x2 pivots of the Bunch-Kaufman type, with the
  inertia), `solve_symmetric_indefinite` (refinement and normwise backward
  error), `SaddlePointOperator` and `SchurComplementOperator`,
  `analyze_equality_constraints` (rank, redundant consistent rows, a checked
  certificate of inconsistency `A'y = 0`, `b'y != 0`) and
  `solve_saddle_point_minres` (MINRES with an optional split preconditioner,
  accepted by the unscaled residual); `numerics.optimize.convex.equality_qp` (experimental) with
  `solve_equality_qp` (direct KKT, Schur-complement and null-space routes, the
  second-order test with a certified descent direction, explicit reported
  regularization, row scaling with the multipliers mapped back) and
  `KKTResidual` / `kkt_residual`. Inequality QP and sparse factorizations are
  not included.
- **Limited-memory BFGS and a projected-gradient box method** (experimental,
  ADR-0387): `numerics.optimize.minimize_lbfgs` (two-loop recursion, memory cap,
  curvature skip or damping, the strong-Wolfe search of `minimize_bfgs`,
  evaluation budget, `LBFGSResult`), `numerics.optimize.two_loop_direction`,
  `numerics.optimize.minimize_box_projected` (projected Cauchy step, active/free
  partition, feasible backtracking; not L-BFGS-B),
  `numerics.optimize.projected_gradient_residual` and `numerics.optimize.box_kkt_report`
  (bound sign conditions and signed multipliers). Equations EQ-OPT-LBFGS-001,
  EQ-OPT-LBFGS-002 and EQ-OPT-BOX-002.
- **Matrix-free Levenberg-Marquardt** (`numerics.optimize.operator_least_squares`,
  experimental, ADR-0388): Levenberg-Marquardt for `1/2 ||r(x)||^2` from `jvp`
  and `vjp` callbacks (or from one function through
  `derivative_product_callbacks`), with the damped step solved by LSQR or LSMR
  on `J D^-1`, gain-ratio damping updates, a per-attempt history and separate
  counts of residual evaluations, JVP and VJP products; `jacobian_operator`
  exposes the Jacobian as a `LinearOperator` for `adjoint_test`. Equation
  records EQ-OPT-OLM-001 and EQ-OPT-OLM-002. Tests also pin the MI-14
  trust-region subproblem (step +0.5, predicted reduction 5/8) with no change to
  `steihaug_cg`.
- **Manifolds and Riemannian first-order methods** (experimental, ADR-0389):
  `uncertis.numerics.optimize.manifold.embedded` with the `Manifold`, `TransportManifold` and
  `HessianManifold` protocols, `EuclideanSpace`, `Sphere`, `Stiefel` (embedded
  metric, QR retraction with a positive `R` diagonal, rank loss refused),
  `SpecialOrthogonal3` (Rodrigues exponential retraction), `ProductManifold`
  (sum metric) and `check_retraction`; `uncertis.numerics.optimize.manifold.first_order` with
  `riemannian_steepest_descent` and `riemannian_conjugate_gradient`
  (Polak-Ribiere plus or Fletcher-Reeves, projection transport, descent reset,
  Armijo backtracking along the retraction), `RiemannianResult`,
  `check_gradient` and `riemannian_hessian_eigenvalues` for the second-order
  check. Equation records EQ-OPT-RIEM-001 to EQ-OPT-RIEM-008.
- **Stochastic gradient and sample-average approximation** (experimental,
  ADR-0390): `numerics.optimize.sgd_minimize`, `PowerDecayStep`, `SGDResult` and
  `box_gradient_mapping` (plain, momentum, projected and Polyak-Ruppert-averaged
  SGD, an explicit status and no convergence claim); `ScenarioProvider`,
  `ScenarioSet`, `Scenario`, `SampleAverageObjective`, `SampleFailureError`,
  `solve_saa`, `replicated_saa`, `SAAResult`, `SAAValidationReport`,
  `finite_sum_objective` and `streaming_objective` (scenario batches with
  identifiers and seeds that do not depend on the worker count, a counted and
  declared treatment of failed scenarios, fixed-batch SAA over `minimize_bfgs`
  or `minimize_nelder_mead`, and replicated SAA with a holdout report). Equation
  records EQ-OPT-SGD-001, EQ-OPT-SGD-002 and EQ-OPT-SAA-001 to EQ-OPT-SAA-003.
- **CVaR optimization forms and finite-scenario ambiguity sets** (experimental,
  ADR-0391): `uncertis.engineering.risk.measures.cvar_optimization` with the Rockafellar-Uryasev
  representation of the discrete CVaR (interval of minimizers, fractional tail
  masses, a subgradient with respect to the scenario losses, checked against
  `conditional_value_at_risk`), a softplus-smoothed CVaR with its one-sided bias
  bound `tau log 2 / (1 - alpha)`, and a mean-variance objective with its loss
  gradient; `uncertis.engineering.risk.measures.dro` with the worst-case expectation over an L1
  (total-variation) ball by greedy mass transfer and over a Kullback-Leibler
  ball through the scalar dual, with the worst weights, a feasible primal value,
  a dual bound and the limits. Equation records EQ-RISK-CVAROPT-001 to 003 and
  EQ-RISK-DRO-001 and 002.
- **Robust counterparts, scenario minimax and the zero-failure sample size**
  (experimental, ADR-0392): `engineering.reliability.robust_affine_support`,
  `robust_affine_constraint`, `EllipsoidalUncertainty`, `BoxUncertainty`,
  `sampled_worst_case` and `minimize_scenario_maximum` (exact worst case of an
  affine constraint over an ellipsoid or a box with the maximizing point, a
  heuristic sampled search, and an epigraph finite-scenario minimax that is
  local and never certified); `stats.inference.zero_failure_sample_size(confidence,
  violation_level)` through `log1p` (`n = 2995` for 0.95 and 1e-3);
  `engineering.reliability.minimize_constrained(..., typical_scale=None)`, an optional
  finite-difference scale for the inner solver (default unchanged).
- **Variable scaling and the mathematical-infrastructure fixtures**
  (ADR-0393): `numerics.VariableScaling` and `numerics.ConstraintScaling`
  (experimental; conversion of points, gradients, Hessians, Jacobians,
  constraint values and multipliers between physical and scaled variables,
  [EQ-NUM-SCALE-001], [EQ-NUM-SCALE-002]); the standard-library oracle module
  `tests/math_infra_oracles.py` with independent expected values for the
  fixtures MI-01 to MI-58; contract tests of the existing operator and
  derivative interfaces, with the helpers in `tests/linalg_helpers.py` (adjoint
  probe, Taylor remainder scan, call counters, a guard against dense
  materialization).
- `docs/foundations/mathematical-infrastructure.md` (learning-path step C8)
  with the figure `math-infrastructure-gmres-restart` (operator products of
  restarted GMRES against the restart length), and the progress ledger
  `docs/research/math-infrastructure-progress.md` with the requirement table,
  the fixture table (58 fixtures: 35 `pass`, 2 `partial`, 21 `not implemented`),
  a section per package and the findings in existing code.

### Added (mathematical infrastructure, wave 2, ADR-0420 to ADR-0427)

- **Inequality-constrained convex QP** (`uncertis.numerics.optimize.convex.inequality_qp`,
  experimental, ADR-0420): `solve_convex_qp`, a primal active-set method for
  `min 1/2 x'Hx + q'x` with equality and inequality rows and a positive
  semidefinite `H`. It has a phase I, row scaling with the multipliers mapped
  back, Bland's rule on a repeated working set, exact Farkas and recession
  certificates (`infeasible_certified` with a `QPInfeasibilityCertificate`,
  `unbounded_certified` with a `RecessionCertificate`), KKT residuals in scaled
  and unscaled form, a dual lower bound under a stated condition and detection
  of a nonunique solution. Also `box_constraint_rows`,
  `verify_infeasibility_certificate` and `verify_recession_direction`; equation
  record EQ-OPT-QP-002.
- **Nonlinear problem model and interior-point reference solver**
  (`numerics.optimize.constrained.nlp` and `numerics.optimize.constrained.interior_point`, experimental,
  ADR-0421): `NonlinearProblem` and `ConstraintBlock` (equality and inequality
  blocks with dense Jacobians or Jacobian products, weighted Hessians, scales
  and a `linear` declaration) with one Lagrangian sign convention
  `L = f + lambda'c + nu'g`, `CountedProblem` (callback counts, a budget on the
  total, domain failures as `NLPEvaluationError`), `nlp_kkt_residual`,
  `check_problem_derivatives` and the result records `NLPResult`,
  `NLPKKTResidual`, `NLPDiagnostics`, `BarrierRecord`, `EvaluationCounts` and
  `InfeasibilityCertificate`. `minimize_interior_point` is a dense primal-dual
  barrier Newton method with slacks, an inertia check of the reduced system with
  recorded shifts, a fraction to the boundary, an l1 merit line search that
  rejects trials outside the domain and an infeasible start. It has optional row
  scaling and objective scaling, convergence decided on the original KKT
  residual, a Farkas certificate for affine constraints verified in exact
  rational arithmetic (`infeasible_certified`; a vector that passes only
  compensated sums and a nonlinear system give `suspected_infeasible`), and
  degeneracy diagnostics (weakly active rows, rank and an LICQ flag). Fixtures
  MI-23 to MI-30. SQP, a restoration phase and a filter are not included.
- **Derivatives of a solution map** (`numerics.implicit.kkt`,
  experimental, ADR-0422): `kkt_solution_map` differentiates a KKT point of a
  parametric constrained problem with respect to its parameters from a
  caller-supplied record and callables (`KKTSolutionMap.jvp`, `vjp`,
  `dot_test`). It classifies the active set by scaled margins, refuses weakly
  active constraints as `nondifferentiable` and singular KKT systems as
  `singular`, and reports inertia and second-order evidence, independent tangent
  and adjoint residuals and a condition estimate labelled a lower bound.
  `ImplicitSolutionMap` handles a nonsymmetric residual map with a
  tangent-adjoint dot test, `finite_difference_study` re-solves on a step grid
  with a plateau and a one-sided gap, and `BilevelObjective` gives an outer value
  and gradient that refuses an unconverged inner solve. Fixtures MI-31 to MI-36.
- **Reduced functional with adjoint gradients**
  (`inverse.adjoint.reduced`, experimental, ADR-0423): `ResidualModel`,
  `StateObjective`, `StateSolveResult`, `ReducedFunctional`, `ReducedGradient`,
  `ReducedFunctionalCounts`, `StateSolveError`, `SingularStateError`,
  `affine_residual_model`, `misfit_objective`, `ForwardMapFunctional`,
  `Rk4ReducedFunctional`, `DirectionalDerivative`, `taylor_test` and
  `TaylorTestResult`. The functional gives adjoint gradients of a goal
  constrained by a state equation, with separate state and adjoint counts,
  verified state and adjoint residuals (a state is accepted by a backward-error
  scale), a cache keyed on the type and value of the parameters, and a Taylor
  test that reports its window and an `unresolved` outcome. Adapters cover
  `EllipticDiffusion1D` and `rk4_adjoint_gradient`. Fixtures MI-37 to MI-40.
- **Goal-oriented posterior variance** (`inverse.gaussian.goal_oriented`, experimental,
  ADR-0424): `GaussNewtonOperator`, the Gauss-Newton Hessian
  `J' Gamma^-1 J + C0^-1` as a symmetric operator from Jacobian products and
  covariance solves, and `goal_posterior_covariance` with `GoalPosteriorResult`,
  the posterior variance `c' H^-1 c` of a linear goal. It uses CG or MINRES with
  an exact one-sided interval from the recomputed residual (`c'x + x'r` and
  `r'H^-1 r <= min(r'C0 r, ||r||^2/ell)`), or a low-rank eigenpair route with its
  truncation bound. Products with `J` and `J'` are counted, and a result is
  labelled exact (linear) or Laplace approximation. Fixture MI-41.
- **SPD manifold and Riemannian trust region**
  (`numerics.optimize.manifold.spd` and `numerics.optimize.riemannian_trust_region`,
  experimental, ADR-0425): `SymmetricPositiveDefinite`, the manifold of
  symmetric positive-definite matrices with the affine-invariant metric
  (gradient `P sym(G) P`, exponential and quadratic retractions, logarithm,
  distance, Hessian action, orthonormal frame). Points are checked by an
  eigenvalue decomposition, and a matrix that is not positive definite is
  refused, never clipped. `riemannian_trust_region` is a Riemannian trust-region
  Newton-CG method (Steihaug tangent subproblem, ratio test, optional
  negative-curvature escape from stationary saddles) for every manifold with a
  Hessian action. `check_second_order` is a Taylor test of the gradient and the
  Hessian along the retraction. The result carries `second_order_checked` and
  `minimum_curvature`. Fixture MI-45; equation records EQ-OPT-RIEM-009 and
  EQ-OPT-RIEM-010.
- **Incomplete factorization and SSOR preconditioners**
  (`numerics.linalg.incomplete_factorization`, experimental, ADR-0426): `ilu0`, `ic0`
  and `ssor` on `CSRMatrix`, each a solve operator with a transpose solve, a
  declared property (`"spd"` or `"general"`), application counters and a
  setup-cost count. IC(0) applies a reported Manteuffel-type diagonal shift, with
  a `RuntimeWarning`, or refuses. Also `preconditioned_cg` and
  `preconditioned_minres` (refuse a preconditioner not declared SPD, with
  `assume_spd=True` for an operator without a declaration),
  `preconditioned_gmres`, `preconditioner_study` with `PreconditionerStudyRow`,
  `IncompleteFactorizationError`, `IncompleteSetupCost` and
  `sparse_convection_diffusion_2d`. `declared_property` reads a
  `declared_property` attribute, also through `CountingOperator`.
- **Sparse direct factorization** (`numerics.linalg.sparse_factorization`, experimental,
  ADR-0427): `sparse_cholesky` of a symmetric positive definite `CSRMatrix` or
  `CSCMatrix` with a reverse Cuthill-McKee, minimum-degree, natural or given
  ordering. The elimination tree and the fill pattern are computed before any
  value (`symbolic_cholesky`, `elimination_tree`, reusable for the same
  pattern), and the nonzero count, the fill-in and the flop count are reported.
  A pivot that is not positive is refused with status `singular` instead of
  being shifted. `sparse_ldl_quasidefinite` factors `[H A'; A -D2]` with a
  static ordering, reports the inertia `(n, m, 0)` and refuses a matrix that is
  not quasi-definite. No `n x n` storage is used.
- Guide sections 12 to 19 of `docs/foundations/mathematical-infrastructure.md`
  (learning-path step C8) and the progress ledger
  `docs/research/math-infrastructure-progress.md`, with the fixture table (58
  fixtures: 57 `pass`, 1 `partial` (MI-17) and 0 `not implemented`), a section per package of the wave and the findings
  in existing code.

### Added (mathematical infrastructure, wave 3, ADR-0428 to ADR-0439)

- **Sequential quadratic programming** (`uncertis.numerics.optimize.constrained.sqp`,
  experimental, ADR-0428): `minimize_sqp` for a `NonlinearProblem` (`f`, `c = 0`,
  `g <= 0`, bounds; one Lagrangian sign convention), built on `solve_convex_qp`.
  Damped BFGS of the Lagrangian Hessian by default, or the exact Hessian
  convexified by a recorded shift; an l1 merit function with an adaptive penalty
  and an Armijo line search on the slope model; an elastic subproblem when the
  linearization is inconsistent (never a certificate of infeasibility: only the
  exact Farkas vector of linear constraints certifies); an optional second-order
  correction; rejection of trials outside the domain with the last valid state
  kept; termination only on the KKT residual. `SQPResult` carries the KKT
  record, accepted and rejected iterations, QP statuses and counts, elastic
  phases, Hessian shifts and the penalty history. Equation records
  EQ-OPT-SQP-001 to EQ-OPT-SQP-003.
- **Adapter from a nonlinear-program result to the solution map**
  (`uncertis.numerics.implicit.nlp_adapter`, experimental, ADR-0429):
  `nlp_solution_map` builds the solution derivative of a nonlinear program from a
  `ParametricNLP` and an `NLPResult`, refusing unconverged, mis-signed, weakly
  active (also unresolved), non-finite and Hessian-less results with named
  reasons. It takes one `margin_tolerance` for both margins. `jvp_many`,
  `vjp_many` and `primal_jacobian` reuse one factorization, with solve counts
  apart from evaluations. `check_parameter_derivatives` and `resolve_check`
  (cold-start re-solves with an active-set check) validate the callbacks and the
  derivative. Equation records EQ-IMPL-NLP-001 to EQ-IMPL-NLP-003.
- **MINRES-QLP** (`uncertis.numerics.linalg.minres_qlp`, experimental, ADR-0430):
  `minres_qlp` and `MinresQlpResult` for symmetric, possibly singular or
  indefinite systems (Choi, Paige and Saunders). It returns the minimum-length
  solution of a compatible system and the minimum-length least-squares solution
  of an incompatible one, with `||A r||`, norm and condition estimates, an
  optional SPD preconditioner, and every success re-checked against the true
  residual. The Lanczos process is not reorthogonalized. Equation record
  EQ-LINALG-QLP-001; bibliography key REF-CHOI-PAIGE-SAUNDERS-2011.
- **Nonsymmetric sparse LU** (`uncertis.numerics.linalg.sparse_lu`, experimental,
  ADR-0431): `sparse_lu_factor` computes a left-looking sparse LU `P A Q = L U` of
  a nonsymmetric `CSRMatrix` or `CSCMatrix` with threshold partial pivoting and a
  column ordering (natural, reverse Cuthill-McKee or minimum degree on the pattern
  of `A'A` or `A + A'`). `solve`, `solve_transpose` and `solve_many` reuse one
  factorization. Fill, operation counts, pivot growth and the smallest pivot ratio
  are reported. A singular matrix is refused with the failing column and its kind
  (structural or numerical), never shifted. `structural_rank` gives the size of a
  maximum matching of the pattern. The optional, lazily imported SciPy functions
  `to_scipy_csr`, `from_scipy_sparse`, `scipy_splu_solve` and `scipy_available`
  document their copy, dtype and duplicate policies; SciPy is a comparator, never
  the oracle. Equation records EQ-LINALG-SPLU-001 to EQ-LINALG-SPLU-003.
- **Status vocabulary, evaluation cache and derivative capabilities**
  (`uncertis.core.solver_status`, `uncertis.numerics.autodiff.cache`,
  `uncertis.numerics.autodiff.capabilities`, experimental, ADR-0432): the
  fourteen common solver statuses as constants with `is_success`,
  `is_certified`, `map_external_status` (an unlisted external name maps to
  `unsupported`, never to success) and `audit_status_strings`, a read-only scan of
  the source for the status literals that result classes use.
  `EvaluationContext` caches values and products at exact points under a key of
  model version, draw, fidelity, mesh, units and backend. It counts lookups,
  hits, misses and actual calls apart, a key change invalidates, stale use
  raises, a non-finite result is never stored, and a context refuses use from
  another thread. `ProductProvider` declares value, gradient, JVP, VJP and HVP
  capabilities and an `exact`, `approximated` or `unavailable` second-derivative
  label, with named refusals, `dot_test`, `symmetry_test`, `autodiff_provider` and
  `finite_difference_provider`. Equation records EQ-STATUS-001, EQ-EVALCACHE-001
  and EQ-DERIVCAP-001.
- **Integrated cases B1 to B4** (`benchmarks/case_b1_inverse_diffusion.py`,
  `case_b2_elastic_bar.py`, `case_b3_dynamic_calibration.py` and
  `case_b4_budgeted_design.py`, with stored reports under `benchmarks/results/`,
  fast tests and notes under `docs/research/integrated-cases/`, ADR-0433 to
  ADR-0436). They are studies, not library APIs. B1: inverse estimation of a
  distributed diffusion coefficient with a fine-mesh truth, three MAP routes, a
  Taylor test, prior selection on validation data, goal posterior variances,
  sensor layouts and memory. B2: constrained design of a serial elastic bar with
  an exact rational KKT solution, interior-point and QP-model checks,
  sparse-assembled gradient and Hessian products up to `n = 10^4`, and a
  deterministic, mean and CVaR comparison on an independent test sample with a
  weak-duality bound. B3: calibration of a damped oscillator with an exact Kalman
  score against the RK4 adjoint, a Laplace approximation checked against an exact
  Gaussian posterior and a grid quadrature, and D, A and goal-oriented sensor
  design judged on held-out data. B4: uncertainty-aware thermal design with
  deterministic, sample-average mean, CVaR and chance objectives against closed
  forms, an independent holdout, sensitivity to the distribution and the
  ambiguity radius, and a confidence-sequence study of verification effort.
- **Variance-reduced stochastic gradient** (`uncertis.numerics.optimize.stochastic.variance_reduced`,
  experimental, ADR-0437): `svrg_minimize` (snapshot option I or option II of
  Johnson and Zhang), `saga_minimize` (Defazio, Bach and Lacoste-Julien) with an
  optional box projection, exact cost accounting, `O(d)` memory for the full pass
  of SVRG and `(n + 1) d` floats for SAGA. A non-finite component is counted and
  never skipped, and the last iterate with a finite evaluation is returned. Sample
  identifiers are addressable by `sample_ids`. `uniform_component_objective`
  adapts a finite sum to `sgd_minimize` at an equal evaluation budget. No
  convergence theorem is asserted. Equation records EQ-OPT-VR-001 and
  EQ-OPT-VR-002; bibliography keys REF-JOHNSON-ZHANG-2013 and
  REF-DEFAZIO-BACH-LACOSTE-JULIEN-2014.
- **Prior preconditioners and attached backward error**
  (`uncertis.numerics.linalg.covariance_preconditioner`, experimental, ADR-0438): prior
  preconditioning of a Gauss-Newton Hessian `J'R^-1 J + C^-1` from the library's
  covariance objects, as the left preconditioner `P = C` (`prior_preconditioner`)
  or the symmetric split `L' H L` (`split_prior_preconditioning`;
  `prior_preconditioned_misfit` is `I + L'J'R^-1 J L` without `C^-1`), with
  `solve_prior_preconditioned`. A prior that is only positive semidefinite is
  refused. `attach_backward_error` returns a Krylov result unchanged together with
  the normwise backward error of its solution on the original system; the solvers
  are not modified. Equation records EQ-LINALG-COVPRE-001 and
  EQ-LINALG-COVPRE-002.
- **Interior point on sparse and matrix-free linear algebra**
  (`uncertis.numerics.optimize.constrained.interior_point_sparse`, experimental, ADR-0439):
  `minimize_interior_point_sparse` on `SparseNonlinearProblem` (CSR Jacobians,
  sparse or operator Hessians). Route `"sparse_ldl"` solves the reduced KKT system
  by the quasi-definite sparse `LDL'` of ADR-0427 with proved inertia, a recorded
  primal shift and a refined static dual regularization. Route `"matrix_free"`
  uses `solve_saddle_point_minres` with a block preconditioner, for problems
  declared convex. It has the same KKT record and status rules as
  `minimize_interior_point`, and `SparseInteriorPointResult` extends `NLPResult`.
  Equation record EQ-OPT-IPSPARSE-001.
- Guide sections 20 to 28 of `docs/foundations/mathematical-infrastructure.md`
  (learning-path step C8) and the progress ledger
  `docs/research/math-infrastructure-progress.md`, with a section per package of
  the wave, the requirement rows and the findings in existing code.

### Added (mathematical infrastructure, wave 4, ADR-0440 to ADR-0450)

- **Wasserstein distributionally robust expectation**
  (`uncertis.engineering.risk.measures.wasserstein_dro`, experimental, ADR-0441):
  `worst_case_expectation_wasserstein` (and the points form
  `worst_case_expectation_wasserstein_points`, `ground_distance_matrix`,
  `wasserstein_dual_bound`) solves the worst-case expectation over a type-`p`
  Wasserstein ball around an empirical distribution, with the worst-case mass
  restricted to a finite candidate set, as an exact linear program over transport
  plans (rational simplex method with Bland's rule, no first phase). The result
  `WassersteinWorstCase` carries the worst-case distribution, the plan, the attained
  cost, the budget multiplier and an exact dual gap, labels an infeasible radius
  `infeasible_certified` and reports `min_radius`, `max_loss_radius` and
  `plan_radius` as the smallest floats that reach the threshold. The radius is never
  calibrated; no closed form for unbounded supports is implemented. Equation
  record EQ-RISK-DRO-003.
- **Polar retraction and Riemannian L-BFGS**
  (`uncertis.numerics.optimize.manifold.embedded` and `uncertis.numerics.optimize.manifold.lbfgs`,
  experimental, ADR-0442): `Stiefel.polar_retract` and `PolarStiefel` (Stiefel
  manifold with the polar retraction `A (A'A)^(-1/2)`, labelled a retraction, rank
  loss refused). `riemannian_lbfgs` is limited-memory BFGS with the memory pairs
  moved by the manifold's vector transport, the curvature condition tested per pair
  with skipped and dropped pairs counted, an Armijo search and a `max_evaluations`
  budget; `RiemannianLBFGSResult` extends `RiemannianResult`.
  `check_vector_transport` and `VectorTransportCheck` test a transport. No
  convergence theorem is claimed. Equation records EQ-OPT-RIEM-011 and
  EQ-OPT-RIEM-012.
- **Adaptive-step ODE adjoint on a frozen mesh**
  (`uncertis.inverse.adjoint.adaptive`, experimental, ADR-0443): embedded
  Runge-Kutta pairs (Bogacki-Shampine 3(2), Dormand-Prince 5(4), coefficients
  checked by the exact order conditions in `Fraction`), `adaptive_integrate` with a
  step-size controller and a rejected-step account, `frozen_mesh_adjoint` (the exact
  discrete adjoint of the accepted mesh with uniform checkpointing and counts,
  labelled as the derivative of the frozen-mesh map and not of the adaptive
  algorithm), `frozen_vs_adaptive_gap` and `AdaptiveAdjointProvider` on the
  gradient-provider protocol (`exact=False`). Events and resets are out of scope.
- **Laplace posterior** (`uncertis.inverse.gaussian.laplace`, experimental,
  ADR-0444): `posterior_covariance_action` (conjugate gradients on the Gauss-Newton
  operator, success on the recomputed residual, optional prior preconditioner),
  `low_rank_laplace_posterior` (dense, randomized or Lanczos eigenpairs of the
  prior-whitened misfit Hessian, built on `low_rank_posterior`; covariance action,
  square-root action, samples and information gain with an exact or lower-bound
  status) and `laplace_importance_correction` (self-normalized importance sampling
  around the Laplace Gaussian with effective sample size, failed-evaluation count and
  evidence estimate, labelled an estimate). Equation records EQ-INV-LAPPOST-001 to
  EQ-INV-LAPPOST-003.
- **Filter line search for the interior-point method**
  (`uncertis.numerics.optimize.constrained.filter_line_search`, experimental, ADR-0445):
  `FilterOptions`, `FeasibilityFilter`, `restore_feasibility`, `RestorationOutcome`,
  `FilterStatistics` and `FilterNLPResult`. `minimize_interior_point` accepts
  `globalization="filter"` (a filter line search with a feasibility restoration
  phase, counts in `filter_stats`) and `filter_options`; the default `"merit"` is
  unchanged. The rules are written in EQ-OPT-FILTER-001 and EQ-OPT-FILTER-002 and are
  not a reproduction of a published algorithm.
- **Smoothed-aggregation algebraic multigrid** (`uncertis.numerics.linalg.amg`, experimental,
  ADR-0446): `smoothed_aggregation_amg` builds a smoothed-aggregation hierarchy
  (strength of connection, greedy aggregation, a damped-Jacobi smoothed prolongator
  with a Gershgorin-bounded damping, Galerkin coarse operators, dense Cholesky only on
  the coarsest level) and returns `AMGPreconditioner`, a symmetric V-cycle declared
  SPD with application counters and an `AMGSetupCost` record, for
  `preconditioned_cg`, `preconditioned_minres` and `preconditioned_gmres`.
  `amg_strength_of_connection` and `amg_aggregate` expose the first two steps.
  Equation records EQ-LINALG-AMG-001 to EQ-LINALG-AMG-003.
- **Campaign report and release documents**
  (`uncertis.core.campaign_report`, experimental, ADR-0450): `CampaignReport`
  (the common report of an integrated study: fixed sections, canonical JSON, SHA-256
  digest, Markdown rendering, `validate_campaign_report`), `Preregistration`
  (hypothesis, estimator, sample size, stopping and decision rules, digested) with
  `check_preregistration` (refuses a missing, unsupplied, changed or late
  preregistration) and `load_stored_campaign_report` (adapter for the stored results
  of cases B1 to B4). Documents under `docs/research/math-infrastructure-release/`:
  integration contracts for external projects (every named API resolved by a test),
  a staged release checklist G0 to G5 and a handoff report template with the matrix
  of the fixtures MI-01 to MI-58.
- **Verification helpers** (ADR-0447): `tools/mutation_check.py`, a textual mutation
  runner that applies one replacement to a temporary copy of `src/`, runs named
  unittest ids against the copy after a baseline run, and reports `killed`,
  `survived`, `invalid` or `error` with a digest that shows the source and test trees
  unchanged (eight mutants from earlier reviews are listed);
  `stale_cache_check` and `assert_cache_invalidated` in `tests/linalg_helpers.py`
  (test helpers that compare a mutated cached object with a fresh one); and
  `uncertis.core.resource_records` (experimental): `measure_resources`,
  `ResourceRecord`, `rss_snapshot` and `RssSnapshot` record every wall time, the
  `tracemalloc` peak and the process RSS (Windows `ctypes`, Linux
  `/proc/self/status`), each with its measuring method, a canonical JSON form and a
  SHA-256 digest.
- Tests of seven existing routes (ADR-0448),
  `tests/test_math_infra_existing_routes.py`: the Laplace fit and Laplace information
  gain on linear Gaussian problems, the structured source model and linear 4D-Var
  covariances in `Fraction`, Adam replayed exactly, the time-uniform coverage of the
  betting confidence sequences inside an exact binomial band, the scenario-approach
  bounds against exact binomial tails, the Dolan-More profile with the benchmark
  harness records, and the campaign hash chain, the dataset manifest digests and the
  checkpoint executor. No source change.
- **Regularized bilevel approximation** (`uncertis.numerics.implicit.kkt`,
  experimental, ADR-0449): `BilevelObjective.approximate`,
  `regularized_kkt_solution_map`, `RegularizedKKTMap`, `RegularizedTangent`,
  `RegularizedAdjoint`, `RegularizedDerivativeCertificate` and
  `ApproximateBilevelResult`. An opt-in Tikhonov tangent and adjoint, solved by
  stacked QR, never certified: the objects carry `solve_status` and
  `certified=False` and no `status`, record the regularization, the weak-row policy
  and the label `uncertified_regularized_approximation`, and report the difference
  to the certified gradient where it exists. A record that is not a KKT point is
  refused. The result can be wrong where the certified route refuses (MI-34: 0
  against 1). `BilevelObjective.__call__` is unchanged. Equation record
  EQ-IMPL-KKT-008.
- **Operator route for the solution-derivative certificate** (ADR-0449):
  `operator_kkt_solution_map`, `OperatorKKTProblem`, `operator_problem_from_dense`,
  `OperatorSolutionMap` and `OperatorDerivativeCertificate`. MINRES on a
  matrix-free KKT operator, acceptance by a blockwise backward-error test, a
  Lanczos probe on `K^2` that gives a lower bound of the condition number and a
  witness of singularity, no dense matrix and no inertia. The certificate field
  `nonsingularity` is `"not established"` or `"witness of singularity"`; the default
  probe depth misses a duplicated active row at order 332. Equation record
  EQ-IMPL-KKT-009.
- Guide sections 29 to 38 of `docs/foundations/mathematical-infrastructure.md`
  (learning-path step C8) and the progress ledger
  `docs/research/math-infrastructure-progress.md`, with a section per package of the
  wave, the requirement rows and the findings in existing code.

### Added (mathematical infrastructure, wave 5, ADR-0454 to ADR-0463)

- **Scaled residuals and counts of the Krylov results** (`uncertis.numerics.linalg.krylov`,
  ADR-0454): `KrylovResult` reports `relative_residual_norm`, `relative_normal_residual_norm`,
  `operator_products` and `succeeded` as derived properties, so the stored result, its counts
  and the golden digests are unchanged. `succeeded` is `False` for the stop `"condition_limit"`,
  whose `converged` value stays `True`. `gmres` and `minres_qlp` were not edited and inherit the
  properties (`relative_normal_residual_norm` is `nan` for both). The binary64 rule of the
  operators is declared in the module text of `uncertis.numerics.linalg.operators`.
- **Preconditioner counters and sparse blocks** (ADR-0455): `IdentityPreconditioner` and
  `identity_preconditioner(size)`; `applications`, `transpose_applications`, `setup_cost` and
  `declared_property` on `JacobiPreconditioner` and `BlockJacobiPreconditioner`, counted by the
  Krylov solvers without changing a solution, an iteration count or a stop reason. Tests of
  `HStackOperator` and `ComposedOperator` with CSR and CSC blocks against exact `Fraction`
  products, and of the sine modes of `sparse_poisson_2d` at `128^2` and `256^2`.
- **Streaming sample means and checked theorem hypotheses** (`uncertis.numerics.optimize.stochastic`,
  experimental, ADR-0456): `SAAResult` and `SAAValidationReport` report sample means, variances and
  standard errors from the streaming accumulators of `stats.descriptive` (`value_streaming`,
  `loss_variance`, `value_standard_error`, `lower_bound_streaming`, `holdout_values_streaming`
  and the standard errors beside them); the earlier fields keep their exactly rounded `math.fsum`
  values. `svrg_theorem_check`, `saga_theorem_check`, `saga_initial_quantity`,
  `ConvergenceTheoremCheck` and `TheoremHypothesis` (also exported from
  `uncertis.numerics.optimize`) check the hypotheses of the SVRG (option II) and SAGA theorems for a
  finite-sum problem described by its constants and return the contraction factor, or the reasons
  the theorem does not apply.
- **Simplex projection and the Lipschitz form of Wasserstein DRO** (`uncertis.engineering.risk`,
  experimental, ADR-0457): `project_onto_simplex`, the exact Euclidean projection onto the
  probability simplex or a scaled simplex with an exact optimality certificate (EQ-RISK-DRO-004),
  and `worst_case_expectation_wasserstein_lipschitz`, the closed form `mean + radius * K` of the
  type-1 Wasserstein worst case for a Lipschitz loss on an unbounded support, evaluated only when
  the support, the norm, the constant and the growth rate are declared and consistent
  (EQ-RISK-DRO-005; derived in the decision record, the published theorem not read).
- **Product manifolds with an SPD factor** (`uncertis.numerics.optimize.manifold`, ADR-0458):
  `ProductManifold` accepts a `SymmetricPositiveDefinite` factor with the affine-invariant metric
  on that block. New methods `riemannian_gradient`, `to_orthonormal_frame`,
  `from_orthonormal_frame` and `tangent_basis` act factor by factor, so `riemannian_trust_region`,
  `riemannian_steepest_descent`, `check_gradient` and `riemannian_hessian_eigenvalues` run on
  such a product. The conjugate gradient and L-BFGS still refuse it (no transport on the SPD
  factor).
- **Verification helpers applied** (ADR-0459): `tools/mutation_check.py` has 30 more mutants over
  19 modules of the first three waves, each killed by a named test, and `Mutant.registry_key`,
  `catalogue()` and `--catalogue` link the text mutants to the in-memory defects of
  `tests/oracle_mutations.py`. `tools/benchmark_hot_paths.py --records FILE` and `--trace-memory`
  emit one `core.ResourceRecord` per workload.
- **Computable sample size rules for a preregistration** (`uncertis.core`, ADR-0460):
  `evaluate_sample_size_rule`, `SAMPLE_SIZE_RULE_KEY` and `Preregistration.computed_sample_size`:
  a normal-theory half-width rule for a mean, an exact Clopper-Pearson rule for a proportion
  (worst case or planned count, one or two sides) and the zero-failure rule. The rule is inside
  the digest, `check_preregistration` recomputes it and refuses a declared size it does not give,
  and `PreregistrationCheck` gains `sample_size`.
- **Variable scaling and a second-order correction in the interior-point method**
  (`uncertis.numerics.optimize.constrained.interior_point`, ADR-0461):
  `minimize_interior_point(variable_scaling=VariableScaling(...))` runs the iteration in
  `z = S^-1 x` and maps the point, the multipliers, the slacks and the residuals back;
  `minimize_interior_point(second_order_correction=True)` adds a second-order correction against
  the Maratos effect to the merit line search and counts the corrections tried and accepted. Both
  are opt-in and the default path is unchanged; with either, the result is an `InteriorPointResult`
  carrying a `VariableScalingReport` and `SecondOrderStatistics` (the three classes are exported
  from `uncertis.numerics.optimize`). The correction is for the merit route only and is not
  combined with the filter route.
- **Event sensitivity acceptance** (`uncertis.numerics.ode`, ADR-0462): tests of the event
  sensitivity, adjoint and reset routes against hand-derived closed forms (falling body with
  restitution, decay with a threshold, the transversality threshold, grazing). No source change
  beyond the export of `EventNotFoundError` from `uncertis.numerics`, next to
  `NonTransversalEventError` and `UnresolvedEventError`; the `Raises:` sections of
  `rk4_event_sensitivity` and `rk4_event_adjoint_gradient` name it instead of a bare
  `RuntimeError` (it is a `RuntimeError`, so existing handlers are unaffected).
- **Release evidence** (ADR-0463): `tests/test_release_evidence_m5.py` runs the staged release
  checklist (G0 to G5). By default it checks every named test module and file and runs the two
  cheap commands; with `UNCERTIS_SLOW=1` it also runs the evidence manifest, `ruff`, `mypy`, the
  quick benchmarks into a temporary directory and the wheel pipeline (sdist and wheel built from
  `git archive HEAD`, member and metadata checks, install into a clean environment). New
  `tools/smoke_test_domains.py` calls one checked function in each domain. A completed handoff
  report, `docs/research/math-infrastructure-release/handoff-report.md`, records one run at commit
  `25052f56`; it marks G0 `open` because the listed whole-suite command was not run to completion.
  No library behaviour changes.
- Guide sections 39 to 47 of `docs/foundations/mathematical-infrastructure.md` and the packages,
  requirement rows and findings of wave 5 in the progress ledger
  `docs/research/math-infrastructure-progress.md`.

### Fixed (engineering infrastructure)

- `measurement.design.search_calibration_allocation` enumerated `floor(budget / cost)`
  readings, while its cost test allows a relative slack of 1e-12. A budget
  that is not an exact multiple of the costs (0.3 with costs 0.1) therefore
  lost the allocation that fits within rounding, and could return a worse one.
  The ranges now use the same slack and reach the last count the cost test
  accepts (ADR-0347).
- `numerics.linalg.lu_solve`: the singular-pivot threshold had an absolute floor
  (`1e-14 * max(1, max|A|)`), so a well-conditioned system with small entries
  such as `lu_solve(((1e-20,),), (1.0,))` was refused. The threshold is now
  `1e-14 * max|A|`, as [EQ-LINALG-004] states. Systems built from
  probabilities (Markov absorption and first passage, discounted policy
  evaluation, the run-length chains of the monitors) keep the old floor, so
  they refuse exactly what they refused before (ADR-0348).

- **`log_cdf` and `log_sf` in the far tails** (ADR-0352). Where the
  probability underflows (below about 1e-308) or is subnormal while its
  logarithm is an ordinary double, `log_cdf` and `log_sf` of the exponential,
  Weibull, Rayleigh, Pareto, generalized Pareto, Gumbel, logistic, geometric,
  Cauchy, lognormal, gamma, chi-square, beta, F, Student t, Poisson, binomial
  and negative binomial laws returned `-inf` or kept a few digits
  (`Exponential(1.0).log_sf(1000.0)` was `-inf`, exact -1000;
  `Poisson(1000.0).log_cdf(0)` was `-inf`). Below a probability of 1e-314 they
  now evaluate the logarithm directly: cumulative-hazard forms, closed forms,
  and the series and continued fractions of the incomplete gamma and beta
  functions with the prefactor in log space, which also serve the count laws.
  At or above that probability the values are unchanged bit for bit; the
  threshold lies in the subnormal range because the old value was measured
  more accurate between the smallest normal double and 1e-314 at some points.
  Where a routine fails, or is not used, the old value is returned. Student t
  with `nu > 1e8` near the centre keeps the old route. `Exponential.isf(1.0)` and
  `Rayleigh.isf(1.0)` return `0.0` instead of `-0.0`. The tail-parity data
  covers ten more families (3278 records in 19 families).
- The protocol digest of the stochastic calibration suite hashed
  `0.5 * math.erfc(4 / sqrt 2)`, which is one ulp higher on the CI runner than
  on the platform of the recorded run, so the committed summaries failed their
  digest check there. The two analytic targets that enter the digest are now
  written out as the doubles of the recorded run (the digest is unchanged).
- The documentation checker skipped a quoted `inf` or `-inf`, because
  `ast.literal_eval` reads `inf` as a name, so a stale claim such as
  `# -inf` passed unchecked. Such values are now compared like other numbers.

- `StateSpaceObservationModel`: a derivative function that returns a matrix
  or vector of the wrong shape raised an internal `zip` error; it now raises
  `ValueError` naming the object and the parameter. A refused innovation
  covariance, and an overflow in the log-density, now name the step
  (ADR-0356). No value changes.

- `core.run_blocks` resumed from a manifest that lists the same block
  id twice without a word (the last entry won). It now raises
  `CheckpointError` naming the ids (ADR-0359).

- `measurement.design.quantized_score` raised `ValueError` ("zero probability") for an
  observed undithered bin beyond about 38 standard deviations, although its log
  mass is an ordinary double. It also lost digits from 20 standard deviations
  on (4.5e-14) and in bins narrower than 1e-2 standard deviations (the score of
  a 1e-6 sigma step was off by 1.3e-6).
- `measurement.signal.instruments.Quantizer.log_likelihood` and `code_probabilities`
  were off by up to 9.8e-12 beyond 25 standard deviations (the five-term
  asymptotic series), by up to 7.8e-10 in a bin whose nearer edge is below 25
  and whose farther edge is above it (code 25000 at step 0.001: 3.8e-10), and
  by 5e-12 to 3e-6 for steps of 1e-6 to 1e-12 sigma.
- Both now use the new log bin mass in those regimes (ADR-0357). Every other
  value is unchanged bit for bit. Inside the regimes, `fisher_information` and
  the functions built on `code_probabilities` move in their last bits (by one
  ulp at most in the cases checked). The non-subtractive dither still loses
  five digits from 15 standard deviations on and is not repaired.

- `tools/generate_api_reference.py` labelled the names of an experimental
  module inside a stable or provisional package with the package's label when
  the module defines no `__all__` (`uq.monte_carlo.two_phase_importance`,
  `numerics.ode.adjoint`, `numerics.ode.event_sensitivity`,
  `stats.descriptive.log_weights`). Fifteen names such as `AdjointGradient` and
  `LogWeightAccumulator` were listed without the experimental marker in
  `docs/api-reference.md`. Their label now comes from the module that defines
  them (ADR-0361).

- `numerics.linalg.conjugate_gradient` declared convergence from the recursive
  residual alone: for `diag((i + 1)^5)`, `i < 40`, `b = 1`, tolerance `1e-13`
  it stopped with `"residual_tolerance"` while the true residual was `1.3e-13`
  relative to `||b||`, above the tolerance. The default is unchanged so that
  no result moves; the check is `verify_residual=True` (ADR-0363).

- `Beta(a, 1).sf` and `Beta(1, b).cdf` lose no digits for a shape below about
  1e-8 and tail values below 1e-3: `Beta(1e-20, 1).sf(0.1)` is 2.30259e-20
  (it was 1.1e-16), from the closed form `-expm1(s log b)` where the reflected
  fraction would cancel. `Beta(1, 1e-20).quantile` no longer raises a math
  domain error; a pair with a tiny shape and no unit shape still raises, with a
  clearer message (ADR-0365).
- The CUSUM and EWMA delay, steady-state, limit-design, estimated-lag and
  limit-correction functions under AR(1) readings raise `ValueError` when the
  discretised system has a node value of the run length below one; the
  recorded call returned -57.73. This is wider than negative results:
  default-grid calls with strong autocorrelation or large limits that returned
  an unconverged value now raise (`ewma_arl_ar1(0.2, 3.0, phi=0.9)` returned
  44.757, a finer grid gives 33.088). A grid that passes the check is not
  certified converged (ADR-0365).
- `standardized_double_double` returns `(+-inf, 0.0)` instead of NaN when
  `(x - mu) / sigma` overflows (also in `log_gaussian_density`), so `Normal`
  with scale 1e-300 gives 1 and 0 at 1e300 instead of NaN (ADR-0365).
- The docstring of `numerics/linalg/krylov.py` says "Stable". The zero-reading
  difference between `design_information` and `calibration_information_gain`
  is documented, not changed (ADR-0365).
- `RunningCovariance.correlation` and `correlation_matrix` raised
  `ZeroDivisionError` when both variances were so small that their product
  underflowed, and returned 0 when it overflowed; the roots are now multiplied
  in that case. Other results are unchanged (ADR-0366).
- The non-subtractive dithered quantizer lost about two and a half digits in
  the mass and the slopes of a bin 15 standard deviations from the mean and five
  digits from about 20 (relative error `1.6e-11` at 20, `1.6e-10` at 36 for
  step and width one), and `quantized_score` raised "the observed bin has zero
  probability" from about 38 standard deviations. The far bins now use positive
  box integrals, and the score has a relative error below `8.5e-16` out to 1000
  standard deviations. The score of a narrow dithered bin nearer than ten
  standard deviations is accurate too, with no switch in the distance. A wide
  bin between four and ten standard deviations keeps the closed form, with an
  error up to `9.3e-13`. Bins outside the repaired regime are bit-identical
  (ADR-0375).
- `measurement.load_jsonl_limited` ended a line at U+0085, U+2028 and U+2029
  (the other characters `str.splitlines` splits on), so a valid JSON Lines line
  whose string contained one was refused as an unterminated string; lines now
  end at a line feed, a carriage return (with or without a line feed), a
  vertical tab, a form feed and U+001C to U+001E, which JSON does not allow
  unescaped inside a string (ADR-0381).

### Fixed (mathematical infrastructure)

- `inverse.benchmarks.orbit.TwoBodyRangeModel` cached its linearization on the
  point only, so after a change of `mu`, `stations`, `times` or
  `steps_per_interval` at the same point, `jvp` and `vjp` returned the old
  sensitivities while `value` followed the change. The cache key now holds the
  point, `mu`, the stations, the times and the steps per interval; results for
  unchanged inputs are bit-identical (ADR-0393).
- `engineering.reliability.normal_linear_chance_margin` took `Phi^-1(1 - eps)`: for
  `eps <= 2^-54` the call raised, up to about 1.7e-16 it returned
  `Phi^-1(2^-53)`, and at `eps = 1e-15` the margin was off by about 1.25e-5
  relative. It now uses `-Phi^-1(eps)` (ADR-0392).
- `engineering.reliability.minimize_constrained` scaled the finite-difference steps of each
  inner BFGS solve by the size of that solve's start, so an outer iterate near
  zero collapsed the step, the inner solver stopped at once and the penalty grew
  without bound. The new optional `typical_scale` is forwarded to the inner
  solver; the default is unchanged, so a call without it can still collapse
  (ADR-0392).
- `numerics.optimize.unconstrained.trust_region._boundary_tau` overflowed in `b*b - 4*a*c` once the
  product of the direction norm and the radius exceeded about 1e154, and the
  next `steihaug_cg` call raised `radius must be finite`. A common power-of-two
  rescaling above 1e50 repairs it; results below that are bit-identical
  (ADR-0388).

### Fixed (mathematical infrastructure, wave 2)

- `numerics.optimize.solve_equality_qp` with `method="auto"` took the Schur route
  whenever a Cholesky factor of `H` existed, also for a numerically singular
  `H`. For `H = [[2,-2,0],[-2,4,2],[0,2,2]]`, `A = [[0,3,-2],[2,-3,3],[0,0,-2]]`
  and `b = 0` it returned a point with equality violation 0.24 (the only
  feasible point is `x = 0`). The Schur route is now used only when the smallest
  squared Cholesky pivot exceeds `sqrt(eps)` times the largest; otherwise the
  KKT route solves the case. An explicit `method="schur"` is unchanged
  (ADR-0420).
- `numerics.optimize.kkt_residual` scaled the equality residual by quantities that
  are rounding noise when `b = 0`, so a correct solution was `stagnation`
  (`H = I`, `q = (1, 3)`, `A = [[1,-1],[0,-1]]`, `b = 0`). A unit-consistent
  reference length `||q|| / ||H||` times `||A||` now enters the scale, and that
  solution is `converged` (ADR-0420).
- `riemannian_steepest_descent`, `riemannian_conjugate_gradient` and
  `check_gradient` took `project_tangent` as the Riemannian gradient. On a
  manifold whose metric is not the ambient dot product
  (`SymmetricPositiveDefinite`) they reported the stationarity norm in the wrong
  metric: a run reported `converged` at a true gradient norm 58 times the
  tolerance, and `check_gradient` flagged a correct gradient with a relative
  error of 8. They now use the manifold's `riemannian_gradient` when it has one.
  Sphere, Stiefel, SO(3), Euclidean space and their products are unchanged (the
  full results are `repr`-identical) (ADR-0425).
- The tangent basis of `riemannian_hessian_eigenvalues` and of the dense escape
  test (`riemannian._tangent_basis`) is now the manifold's own `tangent_basis`
  when it has one. The generic Gram-Schmidt path, whose absolute threshold of
  `1e-8` found no direction at `P = 1e9 I` of the SPD manifold, is unchanged
  (ADR-0425).
- A product manifold with a component that has its own Riemannian gradient or
  frame maps (the SPD manifold) is refused by the first-order methods and, at
  entry, by `riemannian_trust_region`, instead of being run with the ambient
  gradient (ADR-0425).
- The test helper `RemainderTable.window_slope` dropped `nan` slopes silently,
  and a window that is half exact zeros reported the slope of the other half. It
  now warns with the dropped indices, `strict=True` refuses, and `window_report`
  returns the used and dropped indices; the value on a window without `nan` is
  unchanged (ADR-0426).

### Fixed (mathematical infrastructure, wave 3)

- `numerics.implicit.kkt.kkt_solution_map` refused a regular point whose
  multipliers and gradient are at the level of rounding noise. The relative
  stationarity ratio `|r|_inf / max(|terms|, |grad|)` was a ratio of two noise
  quantities: it refused a tiny inactive inequality multiplier (`min (x - p)^2`,
  `x <= 1`, `p = 0.4`, multiplier `1.7e-12`) and a tiny equality multiplier of a
  regular point (`lambda = 2 (p - 0.4)` at `p = 0.4` and `0.4 + 1e-9`). The ratio
  is now evaluated only when its scale exceeds `1e-8`; below that the field is
  `None` and the Newton-correction test decides. The existing tests pass
  unchanged (ADR-0429, section 6).

### Changed (engineering infrastructure)

- `uq.source_graph_covariance` builds the factor in one pass over the
  sensitivities instead of through the dense `n x (n + s)` design matrix. The
  covariance is bit-identical on 3000 random graphs.
  `SourceGraphCovariance.independent_variances` returns the diagonal `D`.
- `numerics.ode.event_sensitivity`: the dip and touch screening, the locator
  and the transversality rule of `rk4_event_sensitivity` moved into private
  helpers shared with `rk4_event_adjoint_gradient`. Results, messages and
  counts are unchanged (tested against the base commit; ADR-0369).
- `core.run_blocks`: the final raise of `BlockExecutionError` in the pool
  branch moved into a local function that the pool and the timed branches
  share. Results, messages and manifests are unchanged without `timeout`
  (pinned digests; ADR-0374). A manifest may now hold a third attempt outcome,
  `"timeout"`, which an older reader would call malformed.
- The producer import scan of the oracle registry reads a dynamic import with a
  literal name (`__import__("scipy")`) as an import of that module; before, it
  counted as a possible `uncertis` import. The 23 earlier entries are
  unchanged (ADR-0376).
- `numerics.ode.event_adjoint`: the body of `rk4_event_adjoint_gradient` moved
  into the private `_run_event_adjoint`, which takes the cost as a callable, so
  that the reset route can reuse the reverse event sweep. Results, counts and
  messages of the existing routes are unchanged (hexadecimal dumps compared
  with the base commit; ADR-0378).
- The campaign data report's not-covered text now names the three text formats,
  so `campaign_data_report(...)["report_sha256"]` changes for every campaign,
  comma campaigns included. A digest pinned from an earlier report must be
  re-pinned; the ingest event, the dataset record and the campaign record are
  unchanged (ADR-0381).
- `tools/release_evidence.py`: the manifest has a new key `sbom`, and the
  command line takes `--wheel` and `--sdist`. `schema` stays 1; a consumer that
  rejects unknown keys needs an update (ADR-0382).

### Fixed (mathematical infrastructure, wave 4)

- `inverse.EllipticDiffusion1D` returned wrong values after `boundary` was assigned.
  The cached evaluation was keyed on `x` alone, and the boundary term of the sensor
  readings (non-zero for a sensor in the first or last half-cell, for example 0.05 on
  four cells) was computed once at construction, so `value`, `system` and `state`
  could disagree with a freshly built model. The cache is now keyed on `(x, boundary)`
  and the term is computed at each call (ADR-0447).
- `inverse.EllipticDiffusion2D` served a stale cached evaluation after an attribute
  was assigned: after a warm call, changing `solver` made `jvp` fail, changing
  `tolerance` returned the old state, and assigning `sensors`, `lengths` or
  `average_radius` gave wrong readings even before the first call. The seven
  attributes are now read-only (see Changed) (ADR-0447).

- `numerics.optimize.minimize_interior_point` relabelled a run that ended in
  `max_iterations`, `stagnation`, `singular` or `nonfinite` as
  `suspected_infeasible` whenever the violation was stationary after a few
  Levenberg-Marquardt steps, without evidence: `min x^2` subject to `1 - x^2 = 0`
  from `x = 0`, which is feasible, was called suspected infeasible. The label now
  needs a violation that is stationary at a positive value and that no probed
  direction decreases, probed at the stationary point and not at the last iterate.
  That run now ends `max_iterations` (`stagnation` on the filter route). Over 90
  runs the iterates, step counts and multipliers are unchanged; 28 runs differ in
  evaluation counts and message, and one in status (that circle) (ADR-0445).
- `numerics.optimize.minimize_sqp` probed the last iterate instead of the end point of the
  Levenberg-Marquardt steps, so genuine evidence of infeasibility was discarded and
  the message said the opposite of the truth. It uses the shared helper of
  `minimize_interior_point`: runs that ended `stagnation` or `breakdown` with such
  evidence are now `suspected_infeasible`, and iterates, values and multipliers are
  unchanged (ADR-0445).
- `numerics.linalg.lsqr` and `numerics.linalg.lsmr` stopped with `converged=True` and a wrong solution
  when the data were scaled by `1e-200` (the squares underflow), `lsqr` did the same at
  `1e+160` (overflow of the operator-norm estimate), and `lsmr` raised `OverflowError`
  there. They now end with `breakdown` (ADR-0440).

### Fixed (mathematical infrastructure, wave 5)

- `inverse.adjoint.ode.SimulatorAdapter`: the cache key now uses the exact bit pattern of each
  input entry, so a request at `-0.0` is no longer answered with the result stored for `0.0`
  (a simulator that can tell them apart, for example with `copysign`, returned the wrong sign);
  `jvp` and `vjp` count executions of the user callable, so a cache hit is no longer counted as
  one. Counts without a cache are unchanged (ADR-0459).
- `inverse.linear.proximal`: the one-entry cache of the linear misfit was keyed on the point only,
  so assigning `data` or `operator` after a call returned the old residual. It is keyed on the
  identity of both as well as the point (latent: nothing in the repository assigns them;
  ADR-0459).
- `cgls`, `lsqr` and `lsmr` with `verify_normal_residual=True` refused a true stop whose recursive
  normal residual was exactly zero under `normal_tolerance=0` (the recomputed value is rounding
  noise); the check now has the rounding floor of the residual gate (ADR-0454).
- `DenseOperator`, `DiagonalOperator` and `Convolution1DOperator` parsed numeric text
  (`DiagonalOperator(["1", "2"])` was accepted) and truncated a NumPy complex array to its real
  part with a warning. They raise `TypeError` for both, and `_vector` refuses complex numbers
  (ADR-0454).
- The zero-failure sample size of the new preregistration rule was first written as a copy that
  lacked the `n >= 2**53` early return of `stats.inference.zero_failure_sample_size`, so it differed
  at violation levels `1e-17` and `1e-18`. Both now call one shared `core._scalar.zero_failure_size`;
  the signature, the messages and the results of `stats.inference.zero_failure_sample_size` are
  unchanged (ADR-0460).
- `ProductManifold.riemannian_gradient` refused nothing for a factor that has frame maps but no
  `riemannian_gradient` and a metric that is not the dot product, and returned the plain tangent
  projection (a wrong-metric gradient). Such a factor is refused with `ValueError`, as before
  products had a gradient map (ADR-0458).
- The interior-point result mapped back from a scaled run reported `converged` when the residual of
  the original problem could not be evaluated, did not count the first trial replaced by a
  corrected step as rejected, and kept the scaled run's "Farkas evidence only" message after the
  certificate was verified on the original rows. All three are corrected before release
  (ADR-0461).

### Changed (mathematical infrastructure)

- `engineering.reliability.normal_linear_chance_margin` computes the margin as
  `-Phi^-1(eps)` instead of `Phi^-1(1 - eps)`. The value is the same
  mathematically, and for ordinary `eps` the output changes by at most about
  9e-14 absolute, in the last digits (ADR-0392).

### Changed (mathematical infrastructure, wave 2)

- `conjugate_gradient`, `cgls`, `lsqr`, `lsmr` and `minres` now report
  `converged=False` after a stop by the caller's callback; it was `True`
  (`gmres` already returned `False`). `stop_reason` (`"callback"`), `status`
  (`"cancelled"`) and `stopped_by_callback` are unchanged. The change is made
  centrally in `krylov._CONVERGED_REASONS`. It also changes
  `IterativeRegularizationResult.krylov.converged` for a run stopped by a
  callback, and the golden digests of the callback cases of the hot-path
  equivalence tests are re-recorded (the digests differ in the field `converged`
  only). No code in `src` reads `.converged` of such a result: the two callers
  that pass a callback branch on `stop_reason`. A caller that treated a callback
  stop as success must test the residual it cares about (ADR-0426).

### Changed (mathematical infrastructure, wave 4)

- `inverse.EllipticDiffusion1D`: assigning `boundary` now works and is validated
  (a wrong length, a NaN, a string or a bool is refused and the old value is kept).
  `cells`, `length` and `sensors` are read-only; assigning them raises
  `AttributeError`. No code in `src` or `tests` assigned any of the four. Results for
  an unchanged boundary are bitwise unchanged (ADR-0447).
- `inverse.EllipticDiffusion2D`: `nx`, `ny`, `lengths`, `sensors`, `average_radius`,
  `solver` and `tolerance` are read-only; assigning them raises `AttributeError`. No
  code in `src` or `tests` assigned any of them. Results for unchanged attributes are
  bitwise unchanged on 57 cases (ADR-0447).

- `uncertis.numerics.linalg.krylov` (stable, ADR-0440): audit of the Krylov layer. The
  observable changes are limited to results that overstated success, exceptions
  turned into `breakdown`, and inputs that were read wrongly.
  - A `"residual_tolerance"` stop of `conjugate_gradient`, `cgls`, `lsqr` and `lsmr`
    is kept only when the residual recomputed from the returned iterate is within
    ten times the threshold, with a rounding floor of `4 eps (||b|| + ||A x||)` so
    that a zero threshold does not demote rounding noise. Otherwise the stop reason
    is `"true_residual_check"` (`converged=False`, `status="breakdown"`, the label of
    `minres`). The default run of `conjugate_gradient` on `diag(i^5)`, `n = 40`,
    `tolerance = 1e-15` changes from `residual_tolerance` to `true_residual_check`;
    its counts are unchanged. In a differential run of 360 solves, 357 were identical
    in every recorded field and 3 conjugate gradient runs were demoted. `cgls`, `lsqr`
    and `lsmr` take the new keyword-only option `verify_normal_residual=False`; with
    `True` a `"normal_tolerance"` stop is recomputed (one forward and one transpose
    product).
  - Text (`"1.5"`, a bare string, bytes) and complex input, including NumPy complex
    arrays, raise `TypeError` in all seven solvers that share the input helper:
    `conjugate_gradient`, `cgls`, `lsqr`, `lsmr`, `gmres`, `minres` and `minres_qlp`.
    Before, strings were read as numbers and the imaginary part of NumPy complex
    values was dropped.
  - A `ZeroDivisionError` or `OverflowError` of the recurrence's own arithmetic ends
    `conjugate_gradient`, `cgls`, `lsqr` and `lsmr` with `"breakdown"` instead of
    raising (`conjugate_gradient(raise_on_breakdown=True)` raises `ValueError`). The
    same errors raised by a callback, an operator or a preconditioner still
    propagate. `lsqr` and `lsmr` stop with `"breakdown"` on non-finite recurrence
    values, and `cgls` no longer reports `"exact"` when `A'r_0` underflowed to zero
    for a nonzero residual.
  - `lanczos_eigenpairs` and `randomized_svd` give right values for operators with
    entries outside `[1e-100, 1e100]`, where they were wrong or raised. The binary64
    scope is stated in the module text.
- `inverse.maximum_likelihood_linear` (and
  `poisson_image_benchmark(...).reference`) accepts the Newton solve of `lsqr` on its
  recomputed residual (`1e-8` of the right-hand side) when `lsqr` reports
  `true_residual_check`. The accepted iterate is the one the base used, so the results
  are bit-identical to those before the audit. Without the rule 4 of the 7 benchmark
  cases that were run would have reported `linear_solve_failed` (ADR-0440).

### Changed (mathematical infrastructure, wave 5)

- `riemannian_trust_region`, `riemannian_steepest_descent`, `check_gradient` and
  `riemannian_hessian_eigenvalues` no longer raise `ValueError` for a `ProductManifold` with a
  `SymmetricPositiveDefinite` factor (ADR-0458). `_has_hidden_metric` of the first-order methods
  is `False` for any manifold that has its own `riemannian_gradient`.
- The default `normal_tolerance` stops of `cgls`, `lsqr` and `lsmr` stay recursive and
  `"condition_limit"` keeps `converged=True` (a frozen golden digest contains it); the opt-in
  `verify_normal_residual=True` is the verified stop and `succeeded` the flag that maps a failed
  state to `False` (ADR-0454).
- `stats.inference.zero_failure_sample_size` delegates to `core._scalar.zero_failure_size` after
  its own argument checks (ADR-0453, ADR-0460); its results are unchanged.

### Changed

- Hot paths of dense linear algebra, the GP likelihood, input transforms,
  normal, lognormal and uniform quantiles, input validation, Sobol-index
  estimation, Gaussian-process prediction with variance, LSQR, CGLS, LSMR,
  conjugate gradients, counted operators,
  convolution, difference and gradient operators,
  tridiagonal heat and elliptic solves, subset simulation, crude Monte
  Carlo, random-walk Metropolis and the Sobol and Latin-hypercube
  generators run 1.2-2.9x faster (measured against 0.27 on 2026-11-27,
  `tools/benchmark_hot_paths.py`) and reproduce the previous results bit
  for bit, which `tests/test_hot_path_equivalence*.py` checks with
  `float.hex`.

### Added (inverse problems, ADR-0144)

- **Matrix-free inverse-problem layer** (experimental, ADR-0144). In
  `uncertis.numerics.linalg`: the `LinearOperator` protocol with validated operators
  (dense, diagonal, callback, selection, permutation, first differences and
  the image gradient with explicit boundaries, 1D convolution) and their
  algebra, `CountingOperator`, `adjoint_test`, `weighted_adjoint`;
  covariance factors with whitening and log-determinants; CGLS, LSQR, LSMR
  and CG with explicit stop reasons; power iteration, Lanczos, Hutchinson
  traces and the randomized SVD. In `uncertis.inverse`:
  `LinearInverseProblem` and `solve_regularized` (weighted, affine Tikhonov
  by QR, SVD or Krylov; the legacy `tikhonov` is reproduced exactly),
  `linear_estimator_analysis`, equality-constrained, non-negative,
  box-constrained and total least squares, `spectral_diagnostics` with
  complete nullspaces, `generalized_svd` (wide operators, and a common
  nullspace on request with minimum-norm Tikhonov solutions), `landweber`,
  `krylov_regularization`, `hybrid_lsqr`, `regularization_path` with
  `select_regularization` (GCV, UPRE, discrepancy, L-curve, evidence) and
  `grouped_cross_validation`, `l1_regularized_least_squares` and
  `total_variation_regularized_least_squares`, `gauss_newton_krylov` and
  `iteratively_regularized_gauss_newton` with `check_derivatives`,
  `linear_gaussian_posterior` and `low_rank_posterior`,
  `EllipticDiffusion1D` with tangent and adjoint actions, `HeatEquation1D`
  and `HeatSource1D` with exact discrete transposes,
  `newton_trust_region_inversion`, function-space bases (`SineBasis`,
  `HatBasis`, `PiecewiseConstantBasis`) with the truncation-consistent
  `SpectralGaussianPrior` and `credible_bands`,
  observation laws (`PoissonLaw`, `BinomialLaw`, `StudentTLaw`,
  `CensoredGaussianLaw`, `GaussianLaw`, `MissingMask`) with Fisher-scoring
  `maximum_likelihood_linear`, `ensemble_kalman_update` (stochastic or
  square-root, observation or ensemble space) and
  `tikhonov_ensemble_kalman_inversion`, `WhitenedGaussianPriorTarget` with
  adapters to the existing pCN and NUTS samplers and
  `simulation_based_calibration_linear_gaussian`,
  `estimate_approximation_error` (Bayesian approximation-error model from
  paired fine and coarse runs), the extended benchmark catalog (2D
  deblurring, ray-transform tomography with exact intersection lengths,
  exponential decay, squared and product maps, elliptic and heat cases),
  two synthetic application cases (two-body range-only orbit
  determination with exact RK4 sensitivities, and a dark-energy
  expansion-history model with exact derivatives of the distance
  modulus),
  `profile_likelihood` and `efficient_information`, and the benchmark
  catalog L01-L06 that withholds the truth and flags inverse crimes. In
  `uncertis.numerics.optimize`: proximal maps, ISTA/FISTA, PDHG, ADMM, Steihaug CG
  and trust-region Newton-CG. In
  `uncertis.stats.inference`: `delayed_acceptance_metropolis`. In
  `uncertis.measurement.design`: A-, D-, E- and goal-oriented linear design with greedy
  and exhaustive selection. Guide:
  `docs/foundations/large-scale-inverse-problems.md`; laboratory:
  `examples/large_scale_inverse_lab.py`; benchmark cases `deblur-l04` and
  `gaussian-l06` in `benchmarks/run.py`; status of every
  roadmap task: `docs/research/inverse-expansion-progress.md`. No existing
  default or seeded result changes.
- **Inverse-problem extensions** (experimental, ADR-0144), closing the
  open items of the research roadmap. `regularized_factorization` (one QR
  for many data vectors), `selection_rule_study` (predeclared comparison
  of parameter-choice rules against the grid oracle), weighted projected
  GCV in `hybrid_lsqr` (`rule="wgcv"`, fixed or adaptive weight after
  Chung, Nagy and O'Leary). Sparse and edge-preserving: IRLS for `l1`
  and TV, Huber-TV, second-order TGV in 1D, MCP and SCAD prox maps.
  Nonlinear: bound-constrained and robust (Huber, Cauchy) Gauss-Newton,
  variable projection, a discrepancy stop in
  `newton_trust_region_inversion`. Likelihoods: negative binomial,
  interval censoring, contaminated-normal outliers, a normalized Huber
  density, multivariate t, prediction-dependent covariances and an
  unknown noise scale (profiled or integrated out). Identifiability: 2D
  profiles, bootstrap calibration of the likelihood-ratio threshold, ODE
  sensitivity rank. Bayesian: likelihood-informed subspaces, resolution
  operators and averaging kernels with mass matrices, a Whittle-Matern
  SPDE prior, cosine and Legendre bases, a tempered-SMC adapter with the
  log evidence, a pCN dimension study and quadrature references for 1D
  and 2D posteriors. Ensembles: localization, adaptive inflation and the
  ensemble transform particle filter. Time-dependent models: an RK4 ODE
  model with exact discrete adjoint and checkpointing, a simulator
  adapter with recorded failures, heat-equation coefficient inversion.
  Multifidelity: fine-equivalent cost accounting, actively refined
  surrogates, multilevel MCMC. A simulation-based-inference comparison
  (ABC, synthetic likelihood, the library's NPE and NRE, an exact
  reference, a plug-and-play iteration and a Gaussian score test). In
  `uncertis.measurement.design`: operator-path A and D criteria, stochastic greedy,
  sequential and robust linear design. Benchmarks: N03 damped
  oscillator, S01 Poisson imaging, M01 GP discrepancy with correlated
  noise, F01 functional inversion, a 2D gravity case, correlated
  calibration noise, a BAO observable and information gain in the
  expansion-history case, station biases and correlated noise in the
  orbit case; `benchmarks/run.py` cases `tomography-l07b`, `decay-n01`,
  `squared-n02`, `elliptic-p01` and `heat-p02`. Two guide figures
  (posterior bands, design gains). Further: flexible Golub-Kahan hybrid
  regularization, TGV and isotropic IRLS on 2D grids with a noise
  covariance in the sparse solvers, matrix-free likelihood-informed
  subspaces and resolution probes, a 2D elliptic model with exact
  adjoint and an explicit-Euler stability guard, coarse-to-fine warm
  starts and sensitivity-error validation, diffusion posterior sampling
  with exact scores and flow matching in the SBI comparison, Laplace,
  pCN and SMC comparisons with Bayes factors for expansion histories, and
  a spherical-harmonic gravity benchmark. `generalized_svd` now accepts
  `m < n` instead of raising; every other default is unchanged.
- **Batch evaluation contract** (`uncertis.core`, ADR-0132): an
  algorithm written as a procedure yields an `EvaluationRequest` (many points
  and the label of the model that must evaluate them) and receives the
  outputs in the same order. `run_procedure` drives it with one batch
  callable per label, `AskTellSession` drives it by hand when the batch is
  evaluated outside the Python process, and `batch_from_pointwise` wraps an
  ordinary function of one point; `scalar_outputs` and `vector_outputs` check
  duck-typed outputs, so a NumPy array is accepted without importing NumPy.
  The three routes give identical results. Two procedures use it so far,
  `adaptive_monte_carlo_budget_procedure` and
  `propagate_gaussian_mixture_procedure`; there is no batch form of the
  rare-event estimators or the pick-freeze designs.
- **Uncertainty budgets** (`uncertis.uq`, ADR-0133): `BudgetEntry` with
  Type A and Type B evaluations, `UncertaintyBudget` with the law of
  propagation including correlation, Welch-Satterthwaite degrees of freedom
  and expanded uncertainty, a contribution table, and three combination
  rules (root-sum-square, worst-case sum, biases linear plus random terms
  in root-sum-square) whose results carry their kind so a standard
  uncertainty and a bound cannot be combined silently; `budget_from_model`
  with a second-order check of the linearisation; `monte_carlo_budget` with
  symmetric and shortest coverage intervals and
  `compare_with_law_of_propagation` (JCGM 100 and JCGM 101, both read);
  `adaptive_monte_carlo_budget` implements the adaptive procedure of JCGM 101
  clause 7.9.4 and reports `stabilized=False` when the batch limit is reached.
- **Tolerance factors, margins, performance measures**
  (`uncertis.uq.propagation`, ADR-0135): exact one- and two-sided normal
  tolerance factors with Howe's approximation as a named alternative,
  `normality_price` against the Wilks bound, `quantify_margin` (margin,
  uncertainty and their ratio, distribution-free or under normality),
  `compliance_probability` with an exact interval, contingency arithmetic
  with `contingency_for_confidence` and `confidence_of_contingency`, and
  `TechnicalPerformanceMeasure` for a requirement followed across
  milestones. No agency percentages are built in.
- **Expert elicitation** (`uncertis.stats.inference`, ADR-0136):
  `fit_from_quantiles` for nine families with feedback quantiles,
  three-point PERT and triangular laws from bounds or from stated
  quantiles, linear and logarithmic opinion pools, quantile averaging, and
  Cooke's classical model (calibration, information, global weights, the
  decision maker, cut-off optimisation). The scoring conventions agree with
  the open description of EXCALIBUR in Hanea and Nane (2021), whose worked
  values are pinned in the tests; Cooke's book was not opened.
- **Credibility assessment scales** (`uncertis.uq.validation`, ADR-0139):
  a data-driven `CredibilityScale` with constructors for NASA-STD-7009B
  (read; factors are not rolled up, as the standard asks), the predictive
  capability maturity model, and the 2008 NASA scale; assessments, target
  profiles, gaps, an improvement list, the criticality matrix of the
  standard, and text and Markdown rendering.
- **Filter consistency and non-Gaussian propagation**
  (`uncertis.inverse.filtering`, `uncertis.stats.multivariate`, ADR-0140): NEES and NIS
  tests with chi-square bounds, an innovation whiteness test,
  `covariance_realism` (also with the Cramer-von Mises test, new
  `uncertis.stats.inference.cramer_von_mises_test`); a splitting library computed by L2 minimisation,
  `split_gaussian`, and `propagate_gaussian_mixture` (also as a batch
  procedure); `gaussian_disc_probability`, `gaussian_ball_probability`
  (Ruben's series with a truncation bound), and
  `maximum_disc_probability`.
- **Tornado and FAST** (`uncertis.uq.sensitivity`, `uncertis.visualization`,
  ADR-0141): `tornado_analysis` with a non-monotonicity flag,
  `plot_tornado`, extended FAST for first-order and total indices, and
  random balance design with the Tissot-Prieur bias correction.
- **Chance constraints and reliability-based design**
  (`uncertis.engineering.reliability`, ADR-0142): scenario sample sizes and a-priori
  and a-posteriori violation bounds, `certify_design`,
  `solve_chance_constrained`, closed-form equivalents for the
  linear-normal and distribution-free cases, an augmented-Lagrangian
  `minimize_constrained`, `rbdo_sora`, and `rbdo_double_loop`.
- **Schedule risk** (`uncertis.engineering.cost`, ADR-0143): an activity network with
  three relation kinds and lags, the critical path method, the PERT
  estimate with its merge bias shown, `simulate_schedule` with correlated
  durations, risk events, criticality and cruciality, and
  `joint_cost_schedule_confidence` with the iso-confidence frontier.

### Changed

- The guide-figure audit is complete: all 108 figures have passed through the
  datawiz audit. `methodlab-thinning-efficiency`, built in 0.27.0 where
  datawiz was not installed, was rebuilt and audited; the README no longer
  states an open item.

### Fixed

Found by audits of comments, docstrings, documents and code, before any
release contained them.

- `uq.propagation.normality_price(..., sided="lower")` compared a normal bound
  of the `(1 - coverage)`-quantile with a Wilks bound of the
  `coverage`-quantile and reported a required size of 1; both sides now
  bound the same quantile, and the required size is 59 for 95 %/95 % on
  either side.
- `stats.multivariate.isotropic_gaussian_ball_probability` and
  `noncentral_chi_square_cdf` reported a truncation bound as a rigorous
  error bound; at a noncentrality of `1e5` the true error (2.6e-12)
  exceeded it by a factor of about 270. The Poisson weights are now built
  outward from the mode, the reported estimate includes a rounding
  allowance and covers the error in every pinned case, and the result is no
  longer marked rigorous.
- Statements that did not match the code: the curve length in the
  `fast_sample_size` docstring, the advice in `fast_analysis` to lengthen
  the curve, the 95 % point and the tail accuracy quoted for the
  Cramér-von Mises limit law, a clause number of the GUM, the direction of
  the error of Howe's tolerance factor, an unreachable `Raises` clause of
  `solve_chance_constrained`, and the methods left out of
  `engineering.reliability.METHODS`.
- The measurement behind the extended-FAST spacing rule is now stated with
  the same numbers in the module, the decision record, the equation
  registry and the test that runs it.
- Citations that the reference entries themselves did not support were
  removed or redirected (a book and a section number that were not opened).
- `lot_risks_nonnormal` (and the new `lot_risks_common_error`) returned
  NaN risks without an error when an acceptance limit was NaN; a NaN
  `accept_lower` or `accept_upper` now raises `ValueError` (infinite limits stay
  allowed as open ends).
- The damped Newton iteration shared by the interval-censored Weibull fits of `measurement.traceability.oot_covariates_modes`, `oot_cure_checked`, `oot_frailty_imperfect` and `oot_shape_replacement` reported `converged = True` when a step vanished against a region where the likelihood is refused, whatever the score (a gamma frailty fit on six groups of three identical exact times reported convergence at `theta = 69.9` with a largest score of 8.08); a vanishing step now counts as convergence only if the largest score is below 1e-6, the frailty fit decides its early exit from the score too, and `compare_frailty_laws` flags a gamma fit whose score is not small (ADR-0330).
- `measurement.state_space_fit` and `measurement.box_jenkins_fit` repeated the
  same Gauss-Newton step until `max_iter` on Linux when the criterion could
  no longer resolve it (full steps of 8.2e-10 and 4.7e-9 against a tolerance
  of `1e-10`); a line search that ends on a step too small to change the
  parameters, or finds no decrease, now stops the iteration as stationary to
  rounding when the decrease predicted by the linearization is at most
  `16 eps` times the criterion (ADR-0318). The documented refusal of
  `detection_trend_test` covers a constant fit that is not identified.

### Known limitations

- The extended-FAST spacing rule (neighbouring low frequencies two apart) is
  backed by a measurement on the Ishigami function, pinned as a test, not by
  a derivation; it removes the pair (1, 2) and not every pair in the ratio
  2 : 1, so a response with strong even harmonics should be cross-checked
  with the Sobol estimator (ADR-0141).
- `maximum_disc_probability` does not prove the maximum unique for
  strongly anisotropic covariances (ADR-0140).
- The exact two-sided tolerance factor costs about half a second per
  evaluation (ADR-0135).

## [0.27.0] — 2026-11-21

A frontier release in two parts. First, methods published or consolidated in
the last decade enter every layer of the library, each re-derived and tested
against an independent oracle (the sources could be confirmed
bibliographically but not opened, so no formula was copied; see
`docs/research/literature-gaps-2026.md`). Second, a new package,
`uncertis.methodlab`, supplies the tools for deriving an estimator the
library does not contain and for certifying what is claimed about it.

### Added

- **Method laboratory** (`uncertis.methodlab`, ADR-0131): an `Estimator`
  contract (a seeded draw with a cost and a lineage of derivation steps);
  combinators for randomized truncation (`single_term_estimator`,
  `coupled_sum_estimator`, which is Rhee and Glynn's independent-sum
  variant), `thinned_estimator`, `sum_of_estimators`,
  Richardson extrapolation, best linear unbiased combination, control
  variates with frozen pilot coefficients, antithetic pairs, jackknife and
  bootstrap bias correction, numerical influence functions, and the one-step
  correction; certification checks (`check_unbiasedness`, `check_variance`,
  `check_coverage`, `check_convergence_rate`, `check_efficiency_gain`,
  `check_invariance`) with four verdicts (refuted, supported, not refuted,
  inconclusive) and a `MethodCard`; pre-specified simulation studies in the
  ADEMP structure with Monte Carlo standard errors and a protocol
  fingerprint; `rank_by_efficiency`, `sequential_halving`, and the
  anytime-valid `compare_sequentially`. On the guide's example a biased
  rule passes 40 000 replicates "not refuted" and is refuted once a control
  variate sharpens the check; the derived unbiased estimator is 14 times
  (99% interval 10.3 to 20.2) more efficient than its predecessor.
- **Multifidelity estimation** (`uncertis.uq.monte_carlo`, ADR-0117):
  `pilot_statistics`; multifidelity Monte Carlo with the closed-form
  allocation, admissibility check, and exhaustive model selection;
  approximate control variates (ACV-IS, ACV-MF); multilevel best linear
  unbiased estimators with `mlblue_allocation` (a smooth program on the
  budget simplex with a certified lower bound, no SDP solver); and
  `compare_multifidelity_estimators`. Every predicted variance equals an
  exact index-set calculation to 11-12 digits.
- **Anytime-valid inference** (`uncertis.stats.inference`, ADR-0119):
  `calibrate_p_value`, `e_to_p_value`, `merge_e_values`,
  `e_benjamini_hochberg`; `betting_mean_test`, `paired_betting_test`, and
  `betting_confidence_sequence` for bounded means; and
  `split_likelihood_ratio_test` (universal inference). A 95% Wilson
  interval rechecked at every observation excluded the truth in 45% of runs
  of 1000 observations; the betting test at level 5% did so in 3-4%.
- **Prediction-powered inference**: `prediction_powered_mean` with the
  power-tuned weight, `prediction_powered_variance`,
  `prediction_powered_weight` (ADR-0119).
- **Conformal prediction** (`uncertis.stats.conformal`, ADR-0120): weighted split
  conformal under covariate shift, fixed-weight nonexchangeable conformal,
  `conformal_risk_control`, `conformal_p_values` and
  `conformal_outlier_detection`, Mondrian (group-conditional) intervals,
  CV+, and online quantile tracking with a derived long-run bound.
- **Causal inference** (`uncertis.stats.causal`, ADR-0121): omitted-variable-bias
  sensitivity (`partial_r2`, `robustness_value`, `adjust_for_confounder`;
  the identities hold to 1e-12 when a simulated confounder is actually
  omitted); `dml_partially_linear` and `dml_average_treatment_effect` with
  cross-fitting; `did_two_by_two` and `group_time_effects` for staggered
  adoption with event-study and overall aggregation; synthetic control with
  a duality-gap certificate and placebo ranks; `two_stage_least_squares`.
- **Bayesian computation** (`uncertis.stats.inference`, ADR-0122):
  `pareto_smooth`, `psis_expectation`, and `psis_loo` with the
  sample-size-dependent k-hat threshold; `nested_rhat`; `slice_sampler` and
  `elliptical_slice_sampler`; `metropolis_adjusted_langevin`;
  `stretch_move_sampler`; `parallel_tempering` with even-odd swaps and a
  stepping-stone evidence; `stein_variational_gradient_descent`.
- **Sensitivity analysis** (`uncertis.uq.sensitivity`, ADR-0123):
  `rank_sobol_indices` (all first-order indices from one sample),
  `chatterjee_indices`, `borgonovo_delta`, `pawn_indices`,
  `kernel_sobol_indices`, and `active_subspace`.
- **Rare events** (`uncertis.engineering.reliability`, ADR-0124):
  `improved_cross_entropy` with a Gaussian or Gaussian-mixture family,
  `sequential_importance_sampling`, and Bayesian updating as a rare event
  (`bus_limit_state`, `bus_subset_simulation`). On the four-branch function
  the four-component mixture reaches a coefficient of variation of 0.065
  with 4000 calls; sequential importance sampling is comparable to subset
  simulation, not better, and the record says so.
- **Surrogates and optimization** (ADR-0125): `fit_recursive_cokriging`
  (equal to the joint block-covariance Gaussian process to 1.5e-13 for
  fixed hyperparameters), `fit_stochastic_kriging`, `bayesian_quadrature`
  (`uncertis.uq.surrogates`); `bayesian_optimization` with
  `log_expected_improvement` (finite where expected improvement
  underflows), confidence bounds, constraints, knowledge gradient, and
  Thompson sampling (`uncertis.measurement.design`).
- **Sequential decisions** (`uncertis.engineering.risk`, ADR-0126): `LinUCB`,
  `LinearThompsonSampling`; off-policy evaluation (`inverse_propensity_score`,
  `self_normalized_ips`, `direct_method`, `doubly_robust`); `FiniteMDP` with
  `value_iteration`, `policy_iteration`, `backward_induction`; and
  `sequential_halving`. This closes the roadmap item on contextual bandits
  and Markov decision processes.
- **Robust statistics, dependence, transport** (ADR-0127): `median_of_means`,
  `catoni_mean`, `ledoit_wolf_covariance`, `chatterjee_correlation`,
  `distance_correlation` (`uncertis.stats.descriptive`); `sliced_wasserstein`,
  `empirical_wasserstein_1d`, `unbalanced_sinkhorn` (`uncertis.stats.information`).
- **Survival and time series** (ADR-0128): Aalen-Johansen
  `cumulative_incidence` with a delta-method variance and
  `compare_restricted_means` (`uncertis.stats.inference.survival`);
  `bayesian_online_changepoint` (evidence equal to enumeration over all
  segmentations) and `reconcile_forecasts` with OLS, WLS, MinT, and
  bottom-up (`uncertis.stats.timeseries`).
- **Quasi-Monte Carlo** (`uncertis.uq.sampling`, ADR-0118): `rank1_lattice`
  with random shifts, `lattice_squared_error`, component-by-component and
  Korobov generating vectors; `rqmc_mean` with an approximate Student-t
  interval (measured coverage 0.93 to 0.96 at nominal 0.95 for smooth
  integrands with at least five replicates, 0.80 to 0.88 for an integrable
  singularity), `rqmc_median`
  (deliberately without an interval), and the construction-free
  `median_random_lattice`.
- **Simulation-based inference** (`uncertis.stats.generative`, ADR-0129):
  conditional flow matching (`fit_flow_matching`) with ODE sampling and
  log-densities, the closed-form `GaussianMarginalVelocity` as a
  training-free oracle, `fit_flow_matching_posterior` (recovers a bimodal
  posterior where the Gaussian amortized estimator cannot), and
  `fit_ratio_estimator`. Validated in one dimension with small networks;
  the flow-matching posterior is mildly overconfident on the linear-Gaussian
  test problem (intervals about 6 % too narrow on average; ADR-0129).
- **Interacting-particle inversion** (`uncertis.inverse`, ADR-0130):
  `interacting_langevin_sampler` with the finite-ensemble correction (the
  covariance deficit `(J - d - 1)/J` of the uncorrected sampler is derived
  and measured), `unscented_kalman_inversion` (exact posterior mean and
  covariance for linear problems with `2 d + 1` runs per iteration), and
  `consensus_based_sampling`.
- **Research ledger:** `docs/research/literature-gaps-2026.md` records what
  was missing, what changed in 2023-2026, eleven open questions with the
  experiment the library supports for each, and the verified sources not
  yet implemented.
- **Guide:** `docs/foundations/method-development.md` with one figure, and
  new sections in seventeen existing guides.

### Fixed

- `tests/test_ensemble_inversion.py`: the reproducibility test compared two
  results holding NaN with `==`, which fails under the field-by-field
  dataclass equality of Python 3.13; it now compares their representations.

### Independent audit

After integration every work package was audited by a reviewer who had not
written it: the code was re-derived, attacked with new experiments (larger
replicate counts, other seeds, edge cases, exact enumeration), and compared
with reference software where its source could be opened (`confseq`,
`ppi_py`, `posterior`, `loo`, `emcee`, `sensemakr`, `did`, `XICOR`, and the
ERA rare-event codes). The audit found eleven defects in code, all fixed
with regression tests that fail on the earlier code:

- `betting_confidence_sequence(bet="agrapa")` lost the true mean on a grid
  (in 68% of runs in one setting); the sequence is now enclosed by
  neighbouring grid cells and documented as having no unconditional
  guarantee. `calibrate_p_value` and `split_likelihood_ratio_test` no
  longer overflow.
- `robustness_value(alpha=...)` overstated the value in part of its domain
  (0.9831 for a true 0.9639 in one case); `group_time_effects` reported a
  standard error of zero for one-unit groups (now `nan`);
  `synthetic_control_weights` did not converge for predictors at a large
  level (now solved in centred predictors).
- `bayesian_quadrature` ignored `noise_variance` when it fitted the kernel
  and could report a standard deviation of zero.
- `mlblue_allocation` rounded small budgets to allocations worse than plain
  Monte Carlo, or refused feasible budgets.
- `methodlab.check_unbiasedness` used a normal quantile (false refutations
  7.1% at five replicates for a nominal 1%; now Student-t, 1.25%);
  `check_efficiency_gain` and `rank_by_efficiency` ignored the randomness
  of the cost (false verdicts 23% and 21% for a nominal 0.5% each; now 2%
  and 2%); `check_convergence_rate` accepted repeated sizes.

It also replaced claims by measurements. A user should know these:

- The flow-matching posterior is overconfident at the tested training
  sizes: central intervals are 6% too narrow on average, up to 13%.
- Tuned prediction-powered intervals undercover below about 30 labels
  (0.84 at 10 labels for a nominal 0.90).
- Co-kriging intervals cover 69-82% at a nominal 95% with four or five
  expensive runs; the Bayesian-quadrature standard deviation is not an
  error bar (errors of 4 to 250 reported standard deviations were
  measured); stochastic-kriging error estimates need about ten replications
  per point.
- Multifidelity standard errors from a pilot of 30 understate the realised
  variance by factors of 1.6 to 2.9.
- Double machine learning with nearest-neighbour learners covers 0.90-0.93
  at a nominal 0.95, and 0.41 with four covariates; group-time standard
  errors are too small when a comparison group has fewer than about ten
  units; the weak-instrument flag is unreliable with several endogenous
  regressors.
- Improved cross-entropy standard errors are meaningless when the run did
  not converge (high dimension with too few samples); the heuristic
  coefficient of variation of sequential importance sampling is about 1.4
  times too small.
- The Student-t interval of randomized quasi-Monte Carlo covers 0.80-0.88
  for discontinuous or singular integrands.
- `methodlab.coupled_sum_estimator` draws its levels independently and is
  the independent-sum estimator of the source, not the coupled sum; the
  stated error probabilities of `check_variance` and
  `check_convergence_rate` do not hold for skewed or heavy-tailed
  replicates; `check_variance_stability` misses most infinite-variance
  estimators.
- One earlier caution was withdrawn: the restricted-mean variance is not
  10% low (ratio 0.998 over 8000 replicates).

The audit could not open the papers either. Agreement was established with
derivations, experiments, and the reference software named above, not with
the published text.

### Known limitations

- The sources of this release were confirmed by title, authors, venue, and
  identifier, not read. Constants and bounds that could not be derived are
  not printed; the docstrings refer to the source.
- The new guide figure was rendered without the datawiz audit, which was
  not available in the build environment.
- Not implemented: tabular Q-learning, the von Mises-Fisher-Nakagami
  mixture, prediction-powered regression coefficients, covariates in
  difference-in-differences, grouped approximate control variates.

## [0.26.0] — 2026-11-19

Inverse problems and data assimilation grow from a teaching core into a
working toolkit: classical regularization with its parameter-choice rules,
dimension-robust and tempered samplers with evidence estimates,
likelihood-free inference, correlated measurement errors and reverse-mode
gradients for calibration, ensemble Kalman inversion, square-root and
localized ensemble filters, ensemble smoothing, 4D-Var, particle-filter
extensions, and parameter estimation in state-space models.

### Added

- **Singular value decomposition:** `numerics.linalg.singular_value_decomposition`
  (one-sided Jacobi after a Householder QR, thin factors, exact zero
  singular values kept), `pseudo_inverse`, and `numerical_rank`, checked
  against R `svd()` (ADR-0110).
- **Classical regularization** (`uncertis.inverse`): `tikhonov` by QR of the
  stacked matrix `[A; lambda L]` with filter factors, `truncated_svd`,
  `picard_coefficients`, the parameter-choice rules `l_curve` (maximum
  curvature), `generalized_cross_validation`, and `discrepancy_principle`,
  `nonlinear_tikhonov` by Levenberg-Marquardt, and two test problems with
  exact solutions (`backward_heat_problem`, `second_derivative_problem`).
  Tikhonov with `L = I` equals the Gaussian posterior mean, and a test
  checks it. New guide: regularization and ill-posed problems (ADR-0110).
- **Dimension-robust, tempered, and likelihood-free sampling**
  (`uncertis.stats.inference`): `preconditioned_crank_nicolson` (acceptance
  0.204, 0.187, 0.186 at dimensions 10, 50, 200 where a fixed random walk
  falls from 0.245 to 0.060), `sequential_monte_carlo` with adaptive
  likelihood tempering and a log-evidence estimate with the Lee-Whiteley
  error estimate, `abc_rejection`, and `abc_smc` (ABC population Monte
  Carlo). `CalibrationProblem.sample_posterior` accepts `method="pcn"` and
  `"smc"`, and `CalibrationProblem.log_evidence` returns the evidence for
  model comparison; unknown noise scales are mapped through their prior
  quantile so that both methods see an `N(0, I)` prior (ADR-0111).
- **Correlated measurement errors and reverse-mode gradients for
  calibration:** `NoiseModel(correlation=ErrorCorrelation(...))` declares a
  known correlation matrix or an exponential or Matern kernel over an
  experimental condition with a known or uncertain length; likelihood,
  generalized least squares, the Fisher diagnostic, the Laplace
  approximation, every sampler, and prediction follow it.
  `laplace_posterior` and `sample_posterior(method="hmc"|"nuts")` accept
  `gradient="reverse"` (reverse-mode autodiff through the model and the
  prior's Nataf map); on the guide's NUTS example it needs 105,861
  forward-model runs instead of 542,850 (ADR-0114).
- **Ensemble Kalman inversion and ES-MDA:** `ensemble_kalman_inversion` with
  discrepancy-principle stopping and `ensemble_smoother_mda` work on a
  `CalibrationProblem` in the prior's standard-normal space without model
  derivatives. ES-MDA reproduces the conjugate posterior of a
  linear-Gaussian problem as the ensemble grows; EKI is documented as a
  regularizing optimizer whose ensemble collapses (ADR-0115).
- **Square-root and localized ensemble filters:** `ensemble_kalman_filter`
  gains `analysis="etkf" | "eakf" | "letkf"` next to the default stochastic
  filter (its seeded results are unchanged), Gaspari-Cohn `Localization`
  for Schur-product and LETKF observation localization, and RTPP/RTPS
  `Relaxation`; `ensemble_kalman_smoother` is a fixed-lag EnKS for every
  variant. On Lorenz-96 (40 variables, 20 members, observation error 1) the
  LETKF with RTPS reaches an analysis RMSE of 0.31-0.36 where the
  unlocalized stochastic EnKF stays at 2.0-2.4 (ADR-0112).
- **Lorenz test systems and fixed-step trajectories:**
  `inverse.filtering.lorenz63` and `inverse.filtering.lorenz96` as `NonlinearStateSpace`
  models with an RK4 transition and an exact Jacobian, and
  `numerics.integrate_fixed_step`, which reverse-mode autodiff can
  differentiate (ADR-0112).
- **4D-Var:** `four_dimensional_variational` (strong constraint, adjoint by
  reverse-mode autodiff over the whole window),
  `incremental_four_dimensional_variational` (Gauss-Newton outer loops with
  an exact inner solve), and `weak_constraint_four_dimensional_variational`
  (model error `Q`), with Gauss-Newton analysis covariances. On a linear
  model the strong form equals the RTS smoother with `Q = 0` and the weak
  form equals it with `Q > 0`, both to rounding error (ADR-0116).
- **Particle-filter extensions:** `auxiliary_particle_filter`,
  `optimal_proposal_particle_filter` (linear observation operator; one
  tenth of the bootstrap filter's log-likelihood variance on informative
  data), `ffbs_particle_smoother`, and an opt-in `store_history` flag on
  `bootstrap_particle_filter` (ADR-0113).
- **Parameter estimation in state-space models:** `fit_state_space_mle`
  (Kalman, EKF, or UKF likelihood with an observed-information covariance;
  matches R `StructTS` on the Nile series), `linear_gaussian_em`
  (Shumway-Stoffer EM with a non-decreasing likelihood trace),
  `smoothed_lag_one_covariances`, and
  `particle_marginal_metropolis_hastings`, which stores and reuses the
  current likelihood estimate (ADR-0113).
- **Laboratories:** `examples/regularization_lab.py` (backward heat
  equation, the three parameter-choice rules against the error-optimal
  `lambda`, the Bayesian reading) and `examples/state_space_learning_lab.py`
  (MLE and EM, PMMH against the exact posterior, particle-filter likelihood
  variance, FFBS against RTS).
- **Field inversion laboratory** (`examples/field_inversion_lab.py`): a
  Karhunen-Loeve log-permeability field of 1-D Darcy flow inverted from seven
  pressure readings by pCN, adaptive Metropolis, ES-MDA (1000 forward runs),
  and EKI with discrepancy stopping (150 runs), with the inverse crime
  measured and pCN acceptance shown to stay flat as the truncation grows.
- **Lorenz assimilation laboratory** (`examples/lorenz_assimilation_lab.py`):
  stochastic, localized, ETKF, and LETKF filters and the EnKS on Lorenz-96,
  and strong-constraint and incremental 4D-Var on Lorenz-63 with a measured
  long-window local minimum.
- **Benchmarks:** new `inverse` (Tikhonov with each parameter-choice rule and
  truncated SVD against exact solutions) and `assimilation` (Kalman-filter
  reference for EnKF, ETKF, and LETKF; a full-mode Lorenz-96 twin
  experiment) categories.
- **Guide figures:** Tikhonov error against `lambda` with the three rules,
  the Picard plot, pCN against random-walk acceptance over dimension, the
  SMC tempering schedule, Lorenz-96 RMSE against ensemble size, ES-MDA
  against the exact posterior, and the 4D-Var window length against the rate
  of local minima.

## [0.25.0] — 2026-11-19

AK-SS brings active learning to very small failure probabilities, a
laboratory and a benchmark compare the modern rare-event methods on equal
terms, two new laboratories work the parachute V&V-UQ and GPS positioning
examples end to end, and the R parity suite grows to 155 cases with all nine
quantile definitions, the r x c Fisher test, Fligner-Killeen, and Welch's
ANOVA.

### Added

- **ODE integration to an event:** `numerics.integrate_to_event` advances
  `y' = f(t, y)` with a fixed step by explicit Euler, Heun, or classical
  fourth-order Runge-Kutta until an event function changes sign, and locates
  the crossing at the first grid point, by linear interpolation, or on the
  cubic Hermite interpolant of the last step (Illinois root finding). Only
  the Hermite location keeps the order of every method; the other two are
  offered so that a verification study can expose them. Returns an
  `EventSolution` with the event time and state, work counts, and
  optionally the path (ADR-0109).
- **Parachuted-package laboratory** (`examples/parachute_vvuq_lab.py`): the
  example of the ATHENS course "Introduction to V&V-UQ" worked end to end.
  Code verification against the closed-form landing under linear drag
  (Lambert W; observed orders 1.0, 2.0, and 4.3 for Euler, Heun, and RK4),
  the drag-free parabola, and the terminal speed; solution verification of
  the quadratic-drag Euler simulator with the GCI, least squares, and
  Richardson extrapolation; choice of the step from a verified error bound
  and the Euler stability limit; randomized Sobol propagation and Sobol
  indices; validation against a synthetic truth with a power-law wind
  profile, with three model-error structures fitted on one campaign and
  judged on another. The interval from the parametric uncertainty alone
  covers 75% of the true landings; a bias proportional to the wind restores
  90%.
- **GPS positioning laboratory:** `examples/gps_positioning_lab.py` locates a
  receiver from five simulated pseudoranges. Part 1 follows the classical
  uncertainty-quantification example with a small clock shift, satellite
  positions known to 2 m, and 10 m range errors: the posterior of the
  receiver position by importance sampling, with the inner expectation over
  the satellite offsets in closed form and over the clock shift by exact
  piecewise Gauss-Legendre quadrature, so only the outer sampling is random
  (90% radius 12.36 m, batch standard error 0.03 m); the least-squares fix
  propagated by Monte Carlo, split by source (the range reading carries 98%
  of the mean squared error), and checked against its linearized covariance
  and the library Gauss-Newton covariance. Part 2 is the standard receiver
  with a 0.25 ms clock offset estimated as a fourth unknown: the
  dilution-of-precision family (GDOP 3.04, PDOP 2.62 for the well-spread
  sky against a known-clock PDOP of 1.44), ordinary against weighted least
  squares under elevation-dependent errors, and residual-based fault
  detection with its closed-form detection probability; a fault on the
  28-degree satellite must reach 104 m to be detected nine times in ten.
  Checked by `tests/test_gps_positioning_lab.py`.
- **Quantile definitions:** `stats.descriptive.quantile` and `stats.descriptive.quantiles`
  accept all nine Hyndman-Fan types (`method=1` to `method=9`, numbered as
  R's `quantile(type = )`). Type 7 remains the default and types 1 and 7
  are unchanged.
- **Shape conventions:** `stats.descriptive.skewness` and
  `stats.descriptive.excess_kurtosis` take `type=1` (`g1`, `g2`, the default and
  the previous behaviour), `type=2` (`G1`, `G2`, the ratios of k-statistics
  used by SAS and SPSS), or `type=3` (`b1`, `b2`, standardized by the
  sample standard deviation; e1071's default), as in R's e1071.
- **`stats.inference.fisher_exact_rxc_test`:** the Fisher-Freeman-Halton exact
  test of independence for r x c tables, summed exactly with Mehta and
  Patel's network algorithm under a `max_evaluations` work limit, with a
  seeded Monte Carlo alternative (`simulate=True`).
- **`stats.inference.fligner_killeen_test`:** the median-centred Fligner-Killeen
  test of equal variances (R's `fligner.test`).
- **`stats.inference.welch_anova`:** Welch's one-way ANOVA for unequal variances
  (R's `oneway.test` default).
- **R parity:** 19 new cases (155 in total) cover the nine quantile types,
  e1071 skewness and kurtosis types 2 and 3, `fisher.test` on three r x c
  tables (up to `N = 2757`), `fligner.test`, and `oneway.test`.
- **AK-SS:** `engineering.reliability.ak_ss` combines Gaussian-process active learning
  with subset simulation run on the surrogate (Huang, Chen and Zhu 2016):
  the distinct samples of all subset levels are the candidates of the `U`
  (or `EFF`, `H`) learning function, and the iteration stops when the
  relative bounds of the last level's failure count from
  `mu -/+ 1.96 sigma` are within `bounds_tolerance` (ADR-0108). Every subset
  kernel of `SUBSET_SAMPLERS` and any `SurrogateFactory` can be used;
  `check_population` and `check_levels` count sign errors against the true
  model. On the four-branch function (`k = 7`) five seeds used 53-76 model
  calls and averaged `2.25e-3` (reference `2.2245e-3`); a linear limit
  state with `P_f = Phi(-4.5) = 3.40e-6` took 12-18 calls, and the
  oscillator with `F1 ~ N(0.6, 0.1)` 85-114 calls.
- `AKSSResult`, `AKSSRound`, and `AKSS_GP_REGULARIZATION` (the ADR-0054
  bounds plus a log-normal length-scale prior).
- `GaussianProcessPopulationPosterior.replace_population(points,
  reuse=True)` keeps the posterior state of candidates that stay in the
  pool; the default is unchanged.
- **Modern reliability laboratory** (`examples/modern_reliability_lab.py`):
  a seeded cost-against-accuracy study of FORM, subset simulation with the
  MMA, aCS, and HMC kernels, moving particles, directional simulation,
  AK-MCS, and AK-SS on three problems, reporting mean relative error,
  observed and reported c.o.v., and mean model calls. On the four-branch
  system (`k = 7`) AK-MCS used 50 calls (12% mean error) and AK-SS 52 (28%),
  against 1,338-2,256 calls (13-36%) for the samplers. In `d = 100`
  directional simulation returned 0 on two of three seeds and `7.5e-9` on
  the third (reference `2.3e-4`), while the subset kernels kept acceptance
  rates of 0.32-0.41. At `P_f = 3.4e-6`
  AK-MCS on a `10^4` population found no failure and AK-SS needed 13 calls.
  The lab also compares GP, PC-Kriging, and a deep ensemble inside AK-MCS
  (the ensemble's uncalibrated spread never satisfies the `U` rule and
  leaves 11 points misclassified) and shows a central initial design that
  misses all four failure regions of the four-branch system. Seed counts
  (3 to 10 per method) are set by the lab's runtime of about 2.5 minutes.
- **Guide figure** `adaptive-reliability-cost-accuracy` (model calls against
  mean relative error on log axes, one labelled marker per method) in the
  AK-SS section of the adaptive-reliability guide.
- **Benchmarks:** three reliability problems, the four-branch system with
  `k = 7`, the oscillator with the rare load `F1 ~ N(0.6, 0.2)`, and the
  hyperplane in `d = 100` (`P_f = Phi(-3.5)`, full mode only; quick mode
  omits it and says so), and five methods: subset simulation with aCS and
  with HMC, moving particles, directional simulation, and AK-SS (full mode
  only). The oscillator reference, `5.4554e-4 +/- 4.8e-7`, comes from
  design-point importance sampling with `5 x 10^6` samples in
  standard-library code (`benchmarks.references.oscillator_importance_sampling`).
  Crude MC, multi-point FORM, and mixture IS skip problems above `d = 10`
  (recorded as budget skips), and FORM-based methods on the `k = 7`
  system are listed as expected failures (the kink at the origin).

## [0.24.0] — 2026-11-18

Risk analysis and sensitivity analysis gain the methods of the ATHENS
third-day courses, and the rare-event and surrogate toolset gains the
modern adaptive samplers and sparse expansions used in current
structural-reliability practice.

### Added

- **Benchmark models** in `uncertis.uq.modeling`: the flood (dike overflow and
  maintenance cost) model with its truncated Gumbel, truncated normal,
  triangular, and uniform inputs (quantiles checked against R's `evd`), the
  four-branch series limit state (`P_f = 2.2245e-3` for `k = 7` from
  `2 x 10^8` draws), the Ishigami function with its analytic Sobol indices,
  the non-linear oscillator (`P_f = 2.8555e-2`), and the modified Rastrigin
  limit state (`P_f = 7.2983e-2`).
- **Rare events:** `moving_particles` (last-particle multilevel splitting,
  estimator `(1 - 1/N)^M` with an exact Poisson interval),
  `directional_simulation` (model-based, several roots per ray), and the
  ideal-splitting theory `optimal_splitting` /
  `splitting_coefficient_of_variation` (optimal conditional level
  probability 0.2032, about `-0.63 ln p` levels).
- **Subset-simulation kernels:** `subset_simulation(sampler=...)` adds
  conditional sampling, adaptive conditional sampling (aCS, Papaioannou et
  al. 2015), and rejection-sampling Hamiltonian Monte Carlo (Wang,
  Broccardo and Song 2019) beside the default modified Metropolis, whose
  seeded results are unchanged (ADR-0106). On a 100-dimensional linear limit
  state with `beta = 5`, the observed coefficient of variation over 50 runs
  falls from 0.70 (modified Metropolis) to 0.44 (aCS) and 0.45 (HMC).
- **Active learning:** AK-MCS gains the EFF and H learning functions, a
  bound-based stopping rule, a maximin Latin-hypercube initial design, seed
  points, and a surrogate protocol (`ProbabilisticSurrogate`,
  `SurrogateFactory`) so that any model with a predictive variance can drive
  the learning loop (ADR-0107). Default AK-MCS runs are bit-identical.
- **Guarantee by simulation:** Wilks order-statistic bounds
  (`wilks_rank`, `wilks_sample_size`, `wilks_bound`,
  `wilks_tolerance_interval`; 59, 93, 124, 153 runs at 95 %/95 % for orders
  1-4) and Monte Carlo certification of a failure probability
  (`certification_probability`, `certification_sample_size`,
  `moving_particles_certification_probability`), exact for samples up to
  `10^10`, with a Clopper-Pearson rule that bounds the false-certification
  probability at every sample size. All values checked against base R.
- **Sensitivity analysis:** a choice of Sobol estimators
  (`saltelli2010`, `saltelli2002`, `sobol2007`, `jansen`, `martinez`,
  `janon`, with asymptotic intervals for the last two), quadratic-sum
  Taylor importance factors, the signed Morris mean, regression measures
  (SRC, PCC, SRRC, PRCC with Student and Fisher tests), and HSIC dependence
  indices with permutation and Gamma tests and a target (failure-region)
  variant.
- **Sparse polynomial chaos:** hybrid least-angle regression and orthogonal
  matching pursuit with the corrected leave-one-out error and degree and
  q-norm adaptivity (`fit_sparse_polynomial_chaos`); on the Ishigami
  function 100 runs give an error about four orders of magnitude below the
  full 288-run least-squares expansion.
- **Plots:** `plot_cobweb` and `plot_input_scatter` (lowess smoother).
- **Universal kriging and PC-Kriging:** `fit_universal_kriging` (GLS trend,
  concentrated likelihood with an analytic gradient, trend-aware predictive
  variance, closed-form leave-one-out) and `fit_pc_kriging`, whose trend is
  a LAR-selected sparse PCE (sequential and optimal variants), plus a
  Matern 3/2 kernel. On the Branin function with 30 runs optimal PC-Kriging is
  about 18 times more accurate than a plain Gaussian process and 600 times
  more accurate than the sparse PCE.
- **Deep ensembles:** `fit_deep_ensemble` trains small Gaussian
  mean-variance networks in pure Python and splits the predictive variance
  into aleatoric and epistemic parts; it plugs into AK-MCS through the
  surrogate protocol. Measured costs and the supported range (about 50
  inputs and 500 runs) are in the surrogate guide.
- **Laboratories:** `examples/risk_analysis_lab.py` (four-branch limit
  state: FORM missing half of the probability, four-point FORM, directional
  simulation, subset simulation, moving particles, Wilks bounds, and
  certification) and `examples/flood_sensitivity_lab.py` (Taylor factors,
  Morris, regression, Sobol estimators, HSIC on the flood model, where the
  regression coefficient of the dike height on the cost is 0.006 while its
  Sobol index is 0.12). Six new guide figures (99 in two palettes).

### Changed

- `AKMCSResult.surrogate` is typed as a `ProbabilisticSurrogate` and
  `initial_size` counts design and seed points.

## [0.23.0] — 2026-11-16

uncertis is checked case by case against R, gains an end-to-end
input-modeling laboratory, and the guides, README, and overview
presentation show the input-modeling constructions.

### Added

- Guide figures for the input-modeling constructions: maximum-entropy laws
  losing entropy as moment constraints are added (2.30 nats for the support
  alone, 1.04 with four moments), and Silverman's bandwidth against the
  leave-one-out choice on a two-mode sample (integrated squared error 0.050
  against 0.0076). The README maps the input-modeling methods and shows two
  of these figures.
- **Input-modeling laboratory:** `examples/input_modeling_lab.py` walks the
  ATHENS input-modeling decision on simulated wind maxima and block means:
  description (both e1071 skewness conventions), maximum-entropy laws from
  expert statements (whose 0.99 quantile moves with the arbitrary upper
  end of the range once a skewness is imposed), likelihood and moment fits
  with naive and bootstrap-calibrated KS/AD p-values, parameter bands, and
  kernel estimates scored against the exact law `F(x)^144`. Only the GEV
  fits contain the exact 1-in-100 block maximum, 24.75 m/s; the block
  means are fitted best by the normal law. Checked against R (e1071,
  fitdistrplus, evd, stats) by `tests/test_input_modeling_lab.py`.
- **Parity with R:** `tools/r_oracles/parity.R` writes `tests/data/r_parity.json`
  (136 cases on R's own datasets, with R and package versions, the exact R
  call, and a justified tolerance each), and `tests/test_r_parity.py` checks
  uncertis against it without R: distribution functions of 17 families plus
  the noncentral t and studentized range, descriptive statistics and KDE
  bandwidths, classical tests, lm, glm, glm.nb, rlm, nls, lme, Kaplan-Meier,
  log-rank, Cox, acf/pacf/arima, and fitdistrplus and ismev fits. No
  uncertis defect was found; definitional differences (the mad constant,
  rlm's MAD constant, Kaplan-Meier interval type, arima's approximate diffuse
  prior, glm `vcov` weights, the Fisher odds ratio) are recorded per case.
- Overview presentation: an evidence slide on input laws built from data
  (19 slides). On 400 simulated wind maxima a naive Anderson-Darling test
  accepts a normal fit (p = 0.192); calibrated by the parametric bootstrap
  with 199 refits it rejects it (p = 0.005, the smallest value 199 refits
  can give), while the GEV fit passes (0.720) and wins the AIC by 19.3.

### Counts

- 3 equation records, 1 reference, one new laboratory (35 in total), 136
  cases checked against R, and 1,717 public names in 33 packages.

## [0.22.0] — 2026-11-16

The input-modeling toolkit of the ATHENS uncertainty-quantification course
is complete: maximum-entropy laws, method-of-moments fits next to maximum
likelihood, parameter-uncertainty bands, Anderson-Darling p-values, and
cross-validated kernel bandwidths, checked against R (fitdistrplus and
stats) for the moment fits and bandwidths, and against published values and
closed forms for the rest. ANOVA tables, marginal means, and bias-corrected impulse-response
bands extend the statistical core.

### Added

- **Maximum-entropy input laws:** `stats.distributions.maximum_entropy` builds the
  least-committal law on a bounded, half-line, or real support from mean,
  variance, skewness, kurtosis, raw-moment, or general `E[g(X)] = h`
  constraints (Newton or BFGS on the convex dual), reports the Lagrange
  multipliers and constraint residuals, and rejects infeasible moments
  (Pearson's inequality, the Bhatia-Davis bound, Hankel matrices) and
  maxima that are not attained on unbounded supports.
- **Kernel-density bandwidths:** `stats.descriptive.select_kde_bandwidth` with
  leave-one-out likelihood, unbiased (least-squares), and biased
  cross-validation (scores match R's `bw.ucv` and `bw.bcv`), `rule="nrd"`
  for R's `bw.nrd`, and `gaussian_kde_multivariate` with kernel covariance
  `h^2 R` and leave-one-out factor selection.
- **Method of moments:** `fit_distribution_moments` fits ten families by
  moment matching with the fitdistrplus `method = "mme"` conventions
  (population variance; Weibull and GEV shapes by root finding, the GEV
  skewness equation evaluated without cancellation near the Gumbel limit),
  with delta-method standard errors (model-based or empirical sandwich) and
  no information criteria; agreement with fitdistrplus 1.2.6 to 4e-15 for
  the closed forms. fitdistrplus 1.2.6 reports wrong `mme` covariances for
  the beta, uniform, and logistic families (its moment functions return the
  second moment for orders 3 and 4); the guide records this.
- **Parameter-uncertainty bands:** `parameter_uncertainty_band` draws
  parameters from the asymptotic normal law of a fit and returns pointwise
  CDF and quantile bands, the delta-method band, the min/max envelope (which
  widens with the number of draws and is not a confidence band), and the
  share of rejected draws. A new guide figure shows the bands of a normal and
  a GEV fit to 400 simulated wind maxima: the normal band misses the upper
  tail that the GEV band holds.
- **Anderson-Darling p-values:** `anderson_darling_test` reports `p_value`
  for a fully specified null (Marsaglia and Marsaglia 2004 finite-n law for
  n >= 2, the exact law for n = 1); `anderson_darling_asymptotic_cdf` and
  `anderson_darling_cdf` expose the limiting and finite-n null laws,
  checked against the paper's 30-digit values and seeded simulations.
- `VARFit.impulse_response_bands(..., interval="bias-corrected")`: Kilian's
  bootstrap-after-bootstrap, which restores near-nominal coverage of the
  bands of persistent systems (27 of 60 against 48 of 60 at the nominal 90%
  in a simulated near-unit-root VAR).
- `marginal_means`: estimated marginal means of a factorial linear model,
  optionally at fixed levels of other factors, with Tukey-Kramer pairwise
  contrasts; checked against Montgomery's comparison of the battery
  materials at 70 degrees F.

### Counts

- 18 equation records, 15 references, 101 new tests (2,645 in total), and
  1,717 public names in 33 packages.

## [0.21.0] — 2026-11-12

Every guide now shows checked figures, the statistical core gains ANOVA
tables and model comparison, VAR impulse responses get bootstrap bands, the
overview presentation tells the applied-statistics story, and an audit
brings every result number quoted in the guides' prose in line with the
code.

### Added

- **A figure in every guide** (ADR-0105): all 53 guides in
  `docs/foundations/` show 90 figures between them, each computed by the
  library from a fixed seed, titled with its finding, and drawn in a light
  and a dark palette that GitHub selects for the reader.
  `tools/build_guide_figures.py` audits every figure with datawiz before it
  is written; `tests/test_guide_figures.py` checks that each caption quotes
  the numbers the build recorded.
- **Model comparison for linear models:** `linear_model_anova` (type I, II,
  and III tables), `factorial_design` (effect or treatment coding with
  interaction columns), `nested_f_test`, `breusch_pagan_test` (Koenker's
  studentized and the original form), and `durbin_watson`; checked against
  Montgomery's battery-life ANOVA table.
- `VARFit.impulse_response_bands`: pointwise residual-bootstrap bands
  (percentile or Hall) with bootstrap standard errors for VAR impulse
  responses.
- **Overview presentation:** two slides on the applied-statistics core (18
  slides in English and Turkish): the questions the statistical methods
  answer, and an evidence slide on partial pooling in a linear mixed model
  (a 2-test batch keeps 12% of its raw deviation as its BLUP, a 30-test
  batch 66%), computed by `tools/build_presentation_data.py`.
- `theme.retitle` and `theme.title_artists` restate or lay out a plot's
  title block through public Matplotlib API.
- README: an applied-statistics section with a checked mixed-model example
  and a map of the statistical methods.

### Fixed

- `plot_shrinkage` drew the raw estimates as `y +- 1 s.e.` next to 95%
  posterior intervals, so pooling looked as if it widened them; both now
  use the requested level.
- Guide values that had drifted from the code: an audit of every result
  number quoted outside the executable blocks of the 53 guides (about 1,000
  table rows and sentences) corrected 139, stated missing seeds and
  settings, turned 15 into test-checked code, and rewrote the arguments
  that no longer held (among them the NUTS default, now the multinomial
  variant, and GP fits that no longer reach a white-noise optimum).
- Two lab messages: the missing-data lab computes the EM and MI distances
  from the truth instead of printing a fixed 1.2 SE, and the hierarchical
  lab names the seed of the replicate data correctly.
- The light theme of the presentation showed both the light and the dark
  chart on evidence slides, pushing the footer off the slide.
- Two tests that failed only on Linux compared ill-conditioned values
  with a fixed tolerance (the deck's SORM relative error and a planar-flow
  inverse log-determinant near its boundary).

### Counts

- 5 equation records, 8 references, 1 decision record, 33 new tests (2,544
  in total), 90 guide figures in two palettes, and 1,693 public names in 33
  packages.

## [0.20.0] — 2026-11-12

The applied-statistics core: mixed models, robust and quantile regression,
the classical tests, smoothing and additive models, multivariate analysis,
count and categorical regression, and volatility, VAR, unit-root and
change-point methods. Fifteen defects found by independent reviews are
fixed, the numerical kernels reach a few ulp, every documented example runs,
every figure follows one visual contract, and the README and an overview
presentation explain the library with checked numbers.

### Added

- **Mixed models** (ADR-0100): `fit_linear_mixed_model` (random intercepts,
  correlated slopes, nested and crossed factors; ML and REML through the
  profiled deviance; BLUPs; Satterthwaite t tests and contrasts),
  `mixed_model_likelihood_ratio_test` (chi-square, boundary mixture,
  parametric bootstrap), and `fit_generalized_linear_mixed_model` for
  binomial and Poisson responses by Laplace or adaptive Gauss-Hermite
  quadrature.
- **Robust estimation, quantile regression, classical tests** (ADR-0101):
  Huber and biweight M-estimation of location and regression, Theil-Sen,
  exact linear quantile regression, the studentized range distribution and
  Tukey HSD, Kruskal-Wallis (exact for small designs), Friedman, sign,
  Levene, Brown-Forsythe, Bartlett, Shapiro-Wilk (AS R94), Cochran's Q, and
  Dunn's test.
- **Smoothing and multivariate analysis** (ADR-0102): B-splines, P-splines
  and cubic smoothing splines with REML or GCV, LOESS, isotonic and kernel
  regression, additive models and partial dependence; PCA, maximum-likelihood
  factor analysis with varimax, LDA and QDA, k-means with silhouettes.
- **Count and categorical regression** (ADR-0103): Poisson regression with
  exposures and sandwich errors, the overdispersion test, NB2 regression,
  zero-inflated and hurdle models, the Vuong statistic (with its caveat),
  proportional-odds and multinomial logit models, average marginal effects.
- **Time-series extensions** (ADR-0104): GARCH with normal or Student-t
  innovations, VAR with order selection, impulse responses, FEVD and Granger
  tests, ADF (MacKinnon 2010 critical values, simulated p-values) and KPSS
  (exact asymptotic p-values), CUSUM and PELT change points.
- **Differentiable distributions** (ADR-0090): log-densities accept dual and
  reverse-mode parameters, so probabilistic programs written with library
  laws get exact reverse-mode gradients.
- **Overview presentation** (ADR-0097): `docs/presentation/`, 16 slides in
  English and Turkish built with sunumatik, every number computed from a
  seeded library run and every chart audited with datawiz.
- **README** (ADR-0099): a reader-oriented narrative, a "why trust it" table
  re-checked by tests, generated workflow and package-layer diagrams, and
  absolute links for PyPI.
- **Figure-set contract** (ADR-0098): one colour, marker, line style, axis
  title and unit spelling per recurring entity and quantity across all lab
  figures, in both palettes.
- **Executable documentation** (ADR-0095): every Python example in the
  README and guides runs in the test suite with its quoted values checked;
  every package docstring and guide lists common pitfalls.
- **Packaging** (ADR-0096): complete metadata, a curated sdist, and a CI job
  that builds, checks and smoke-tests the wheel.

### Fixed

- Reviews of four package groups (ADR-0091 to ADR-0094) and follow-ups:
  type-1 quantiles one order statistic too high; trimmed means trimming one
  value too few; the exact Kolmogorov tail wrong for large samples;
  adaptive conformal ranks differing from split conformal; entropy of a
  point mass returning -0.0; Shapley standard errors up to 30% too small;
  given-data indices biased for discrete inputs; DGSM applied to discrete
  inputs; the steady-state Kalman filter stopping early for small
  covariances; shared CCF moments documented for the wrong variable;
  UQStudy lower-tail thresholds mislabelled; planar and radial flow
  determinants failing near the boundary; constant ActNorm data accepted;
  return-level titles wrong for open intervals; a Sobol analysis repeated
  under an evaluation cache rejected.
- Numerical accuracy (ADR-0089): normal cdf, sf and log tails within a few
  ulp (were up to 1228 ulp, and 1.26e6 ulp for `log_cdf(5)`); incomplete
  gamma and beta within 10 ulp for large shapes; Dirichlet normalizer and
  entropy at huge concentrations; one Euler-Mascheroni constant.
- Figures: titles keep the spelling of identifiers; subtitles are full
  sentences.

### Changed

- `UQStudy.sensitivity` estimates every QoI's Sobol indices from one shared
  design, so further QoIs cost no model runs.
- `uncertis.numerics.optimize.solvers`, `uncertis.visualization.foundations` and
  `uncertis.stats.distributions.wrappers` are split into content-named modules;
  public names are unchanged, old module paths are removed.
- Development status is 3 - Alpha.
- 92 equation records, 93 references, 16 decision records, 360 new tests
  (2,511 in total), and 1,683 public names in 33 packages.

## [0.19.0] — 2026-11-12

Completes the probabilistic-programming layer, adds offline interactive
explanations and a Turkish message catalogue, orders the documentation into
learning paths with a generated mathematical reference, and checks the whole
distribution catalogue with property-based and metamorphic tests.

### Added

- **Dynamic structure in probabilistic programs** (ADR-0084, ADR-0088): the
  sites that follow a discrete site may depend on its value (padded
  product-space density with priors or pilot-tuned pseudo-priors,
  `tune_pseudo_priors`), nested `plate`s, vector-valued discrete sites,
  `markov` chains of discrete sites summed out by the forward algorithm in
  log space with forward-filtering backward-sampling recovery and Viterbi
  paths (`ModelIR.most_probable_discrete`), and branch-dependent sites inside
  plate iterations; `TracedStructure` and `presence_probability` report the
  structure posterior.
- **Interactive explanations and localization** (ADR-0085):
  `visualization.interactive` writes offline HTML explainers for the central
  limit theorem, Beta-Binomial updating and Monte Carlo error, with numbers
  computed in Python and embedded as JSON, labelled native controls, an
  `aria-live` readout and light and dark palettes;
  `core.messages` is an English and Turkish catalogue with CLDR number
  symbols and plural categories, and `UQStudy.report`, `study_html` and
  `write_study_html` take `locale=` (English output unchanged byte for byte).
- **Learning paths and mathematical reference** (ADR-0086): six ordered
  tracks covering all guides with prerequisites, laboratories and decision
  records; `tools/generate_math_reference.py` writes `docs/math-reference/`,
  every registry equation by package and module with its resolved source.
- **Property-based and metamorphic testing** (ADR-0087): a standard-library
  harness checks every exported distribution (347 property × family pairs,
  about 10,900 deterministic cases) and 20 metamorphic relations across
  fitting, inference, uncertainty quantification and systems.
- 12 equation records, 14 references, 140 new tests (2,151 in total), one new
  laboratory, and 1,554 public names in 33 packages.

### Fixed

- Fourteen defects found by the property harness (ADR-0087): `pdf` no longer
  overflows where `log_pdf` is finite; GEV, GPD, affine, uniform and truncated
  laws return exact probabilities and quantiles at their support ends;
  `Binomial` and `Hypergeometric` distribution functions are fast for large
  populations, `quantile(1)` and `isf(0)` return the largest mass point, and
  the binomial survival function stays in [0, 1]; beta, empirical and mixture
  entropies and mixture skewness and kurtosis are finite closed forms or
  x-space quadratures.
- Thirty-five equation records name importable code targets.

### Changed

- `Binomial` values for n > 256 come from the regularized incomplete beta
  function and differ from exact rational sums by less than 1e-12 relative.
- Continuous sites may follow a discrete site outside plates, and inside plate
  iterations branches may declare different continuous and observed sites.
- The CI test step runs `tools/ci_test_report.py`, which reports each failing
  test as a run annotation; a pseudo-prior test no longer pins the digits of a
  seeded NUTS estimate, which depend on the platform's floating-point library.

## [0.18.0] — 2026-11-11

Generative models and neural SDEs, semi-Markov reliability, performance
profiles and a multiple-precision reference, real-data case studies, an
optional dense backend, structured and discrete latent sites, and a tested
contract for every laboratory and figure.

### Added

- **Normalizing flows and energy-based models** (new package
  `stats.generative`, ADR-0074): planar, radial, affine-coupling, actnorm and
  permutation layers composed by `NormalizingFlow` with exact
  change-of-variables densities and maximum-likelihood fitting
  (`fit_flow`, `real_nvp_flow`); `EnergyModel` fitted by implicit or
  denoising score matching; `sample_langevin` (ULA and MALA); quadrature and
  importance-sampling normalizing constants and KL estimates.
- **Score-based diffusion and neural SDEs** (`stats.processes`, ADR-0075):
  variance-preserving and variance-exploding forward SDEs with closed-form
  perturbation kernels, denoising score matching of a time-conditioned
  network, reverse-SDE, predictor-corrector and probability-flow ODE
  samplers, and `NeuralSDE` fitted by Euler-Maruyama pseudo-likelihood.
- **Semi-Markov reliability and epistemic common-cause parameters**
  (`stats.processes`, `engineering.systems`, ADR-0076): `SemiMarkovProcess` with any sojourn
  law (Markov renewal equation with Richardson-extrapolated error estimate,
  exact absorption times and limiting law), `SemiMarkovComponent` for
  `SystemModel`, and `ccf_parameter_uncertainty` / `ccf_interval_bounds`
  for beta-factor, MGL and alpha-factor parameters as epistemic inputs.
- **Performance profiles and a reference backend** (`numerics`,
  ADR-0077): Dolan-Moré performance profiles and Moré-Wild data profiles in
  every benchmark category; a `decimal`-based reference for erf, the normal
  CDF and quantile, log-gamma and the incomplete gamma and beta functions,
  with ULP budgets enforced on the double-precision implementations.
- **Laboratory contract and accessibility** (ADR-0078): every lab documents
  definitions, assumptions, reachable registered equations, diagnostics,
  cost and error, and references, exposes a `SEED`, saves themed figures,
  and maps to a regression test; saved figures embed a text alternative;
  the study report has alt text, landmarks and a skip link; palette
  contrast is tested against WCAG 2.1.
- **Roadmap gap closure** (ADR-0079): fitted-normal Lilliefors, Cramér-von
  Mises and Anderson-Darling calibration; adaptive conformal inference under
  distribution shift; a Beta-Bernoulli Thompson-sampling bandit; Sobol
  indices for stochastic simulators; stacking and pseudo-BMA model weights;
  amortized Gaussian posterior estimation; structural protocols for
  multivariate laws.
- **Real-data case studies** (`stats.descriptive.datasets`, ADR-0080): Bortkiewicz
  horse kicks, Rutherford-Geiger alpha counts, Newcomb light passage times,
  Lieblein-Zelen ball bearings and Student's sleep data with page-level
  provenance; Poisson and negative-binomial count fits, Garwood intervals,
  bootstrap-calibrated count goodness of fit, rootograms, and
  `examples/real_data_fitting_lab.py`.
- **Dense backend boundary** (`numerics.linalg`, ADR-0081): `DenseBackend` with a
  bit-identical default and an optional `NumPyBackend` (`numerics` extra)
  used by Gaussian processes and the multivariate normal; a 400-point
  Cholesky solve runs about 70 times faster under NumPy.
- **Structured and discrete latent sites** (`stats.inference.ppl`, ADR-0082):
  simplex, ordered, correlation-Cholesky, correlation and covariance
  supports through the Stan constraint transforms; `LKJCholesky` and
  `LKJCorrelation`; finite discrete sites summed out by enumeration (per
  iteration inside `plate`) and recovered from their exact conditional law.
- `numerics.MLP` and `numerics.optimize.adam_minimize`, the shared building
  blocks of the generative and neural-SDE models.
- 88 equation records, 61 references, 241 new tests (2,011 in total), and
  1,551 public names in 33 packages.

### Changed

- Figures (ADR-0083): direct labels and source notes are 9 pt, and
  `save_figure` wraps titles wider than the figure and grows the canvas
  until every artist fits; all lab figures pass the figure audit with no
  error, in the light and the dark theme.
- The Q-Q plot accepts a unit-bearing axis title and headline unit.
- `docs/benchmarks.md` was regenerated with the profile tables (Windows,
  Python 3.12); a few last-digit values of the MCMC rows differ from the
  0.17 report for that reason.

### Fixed

- Continuous integration type-checks against Matplotlib 3.10 and later,
  whose typed `rc_context` keys had failed strict mypy before any test ran;
  the workflow actions run on Node 24.

## [0.17.0] — 2026-11-11

Closes the open distribution, dependence, differentiation, Monte Carlo,
systems, and measure-theory items of the roadmap, splits the two largest
catch-all modules, and makes every citation traceable to a registered key.

### Added

- **Multivariate laws and conjugacy** (`stats.multivariate`, ADR-0067):
  `Dirichlet`, `Multinomial`, `DirichletMultinomial`,
  `MultivariateStudentT`, `Wishart`, `InverseWishart` and
  `multivariate_log_gamma`, with densities, moments, marginals and
  reproducible sampling (Bartlett decomposition for the Wishart family);
  `dirichlet_posterior` and `normal_inverse_wishart_posterior` return frozen
  records with the log marginal likelihood and the posterior predictive law.
- **Vine copulas** (`uq.modeling`, ADR-0068): `CVineCopula` and `DVineCopula`
  built from `PairCopula` blocks (independence, Gaussian, Student-t, Frank,
  and rotated Clayton and Gumbel) with h-functions and their inverses; both
  satisfy the `Copula` interface and serve as the dependence law of
  `JointInput`. `fit_vine_copula` fits tree by tree on rank
  pseudo-observations with per-edge AIC family selection and Dissmann
  structure selection.
- **Reverse-mode automatic differentiation** (`numerics`, ADR-0069):
  `reverse_gradient`, `reverse_value_and_gradient`,
  `vector_jacobian_product`, `reverse_jacobian`, and forward-over-reverse
  `reverse_hessian` and `hessian_vector_product`, with an iterative backward
  sweep and `NonDifferentiableError` at points with unbounded derivatives.
  HMC, NUTS, ADVI and the Laplace approximation accept
  `gradient="reverse"`.
- **Dynamic fault trees** (`engineering.systems`, ADR-0070): `DynamicFaultTree` with
  PAND, SPARE (cold, warm, hot; shared pools), FDEP and SEQ gates, solved
  exactly through `ContinuousTimeMarkovChain` with a state-count guard and
  cross-checked by `monte_carlo_unreliability`. `BDD.sift` and
  `BDD.reorder` implement Rudell's sifting; probabilities are preserved
  exactly and the diagram never grows.
- **Measure-theoretic bridge** (`stats.probability`, ADR-0071):
  `FiniteMeasurableSpace` and `FiniteMeasure` with generated
  sigma-algebras, measurable maps and pushforward, Lebesgue integrals,
  product measures with a Fubini check, Radon-Nikodym derivatives,
  conditional expectation given a sub-sigma-algebra, and total variation;
  `check_completeness` decides completeness of a statistic on a finite
  family exactly.
- **Stein control variates** (`uq.monte_carlo`, ADR-0072):
  `estimate_zero_variance` (degree 1 and 2, same-sample or cross-fitted),
  `estimate_control_functional` and `estimate_control_functional_weights`
  with Gaussian or IMQ Stein kernels, and `kernel_stein_discrepancy` as a
  sample-quality diagnostic.
- Guides: measure-theoretic probability, frequentist versus Bayesian
  interpretation (every quoted number is reproduced by the tests),
  multivariate laws, and new sections on vines, dynamic fault trees, Stein
  control variates and reverse-mode gradients.
- 62 equation records, 29 references, and 189 new tests (1,770 in total).

### Changed

- **Module layout** (ADR-0073): `workflow/study.py` is now the
  `workflow.study` subpackage (records, context, and one mixin per stage
  domain composed into `UQStudy`); `distributions/simple_families.py` and
  `more_families.py` are split into one module per family. Every public
  import path through `uncertis.workflow` and `uncertis.stats.distributions` is
  unchanged.
- The probabilistic-programming layer differentiates traceable programs in
  reverse mode by default and records `gradient_method="reverse"` (it read
  `"autodiff"`); untraceable programs fall back to finite differences with
  the reason recorded. The HMC/NUTS default stays forward mode.
- `GradientEvaluator` moved to `numerics.autodiff.oracle`;
  `uncertis.numerics.GradientEvaluator` still resolves.
- Decision records moved to `docs/adr/` and the roadmap to
  `docs/roadmap.md`.
- Every `References:` section must name a `REF-*` or `EQ-*` key; policy-only
  helpers cite `REF-UNCERTIS-VALIDATION`, `REF-UNCERTIS-API` or
  `REF-UNCERTIS-REPORTING`. The bibliography is checked for duplicate and
  uncited keys.

### Removed

- The module paths `uncertis.stats.distributions.simple_families` and
  `uncertis.stats.distributions.more_families` (their classes are still exported
  from `uncertis.stats.distributions`). Objects of those seven families pickled by
  0.16 do not unpickle.

### Fixed

- The Joe-Kuo Sobol direction-number licence is reproduced verbatim (the
  embedded notice was a paraphrase) and ships as
  `LICENSES/JOE-KUO-SOBOL.txt`.

## [0.16.0] — 2026-10-16

Systems engineering joins the central model. Mission reliability is exact
(binary decision diagrams, continuous-time Markov chains); cost and risk
analysis build on it; and the defects found by a review of the core numerical
mechanics are fixed with oracle-backed regression tests.

### Added

- **Exact system reliability** (`engineering.systems`, ADR-0060):
  - a reduced ordered BDD engine;
  - series, parallel, k-out-of-n and bridge structures, and conversion from
    fault trees;
  - minimal cut and path sets (Rauzy), Esary–Proschan and min-cut/min-path
    bounds;
  - Birnbaum, criticality, Fussell–Vesely, RAW, RRW, improvement-potential
    and structural importance;
  - exact epistemic mean and variance of `R`, including shared
    (state-of-knowledge) groups;
  - component time models: exponential, Weibull, any life law, demand,
    repairable, and periodically tested;
  - beta-factor, MGL and alpha-factor common-cause groups;
  - MTTF with quadrature error;
  - phased missions with non-repairable components (Zang–Sun–Trivedi).
- **Markov reliability** (`stats.processes.ContinuousTimeMarkovChain`,
  `engineering.systems.markov`, ADR-0061):
  - transient solution by uniformization with rigorous truncation bounds,
    plus scaling and squaring for very stiff missions;
  - GTH steady state, absorption analysis, accumulated rewards and
    expected time in states;
  - availability, reliability, MTTF, MTBF/MUT/MDT, failure frequency and
    expected failures;
  - builders for repairable k-out-of-n systems, redundant pairs,
    cold/warm/hot standby with imperfect switching, and load sharing;
  - `MarkovPhasedMission`, and discrete-time `MissionStageModel` with
    absorbing success, abort and loss outcomes.
- **Cost analysis** (`engineering.cost`, ADR-0062):
  - discounting and NPV;
  - life-cycle cost models convertible to a `ProbabilisticModel`;
  - cost-risk S-curves by method of moments and by correlated Monte
    Carlo, with contingency and joint cost–schedule confidence;
  - learning curves;
  - age, block and minimal-repair maintenance optimisation;
  - spares provisioning;
  - cost of unreliability, and design alternatives with EVPI.
- **Risk and reliability data** (`engineering.risk`, `engineering.reliability`, ADR-0063):
  - a quantitative risk register with exact totals and a mitigation
    waterfall;
  - MIL-STD-1629A FMECA criticality (RPN with its documented flaws), the
    MIL-STD-882E matrix, and F–N curves;
  - Beta/Gamma posteriors, Clopper–Pearson and chi-square bounds,
    demonstration-test sizing, and Crow–AMSAA growth;
  - equal, ARINC, AGREE and cost-optimal reliability allocation.
- **Input laws** (`uq.modeling`, `uq.propagation`, ADR-0064):
  - copulas: Student-t, Clayton, Gumbel and Frank, with Rosenblatt maps for
    FORM, and copula fitting;
  - Gaussian copulas built from Spearman or Kendall correlations, with a
    nearest-correlation repair;
  - discrete and categorical inputs, and an uncertainty nature on inputs;
  - `IntervalInput`, and nested aleatory–epistemic propagation with
    p-boxes.
- **Automatic differentiation** (`numerics.autodiff.forward`, ADR-0065): forward-mode
  duals with exact gradients, Jacobians and Hessians.
  - It is wired into HMC/NUTS, ADVI, Laplace and the PPL, with recorded
    finite-difference fallback.
  - NUTS now uses multinomial sampling by default.
  - New MCMC diagnostics: split, bulk and tail ESS, quantile MCSE,
    automatic convergence warnings, and simulation-based calibration.
  - New sensitivity measures: DGSM and a given-data first-order index;
    `sobol_analysis_all` serves every QoI from one design.
- **Distributions** (ADR-0059):
  - new families: Cauchy, Laplace, Rayleigh, Pareto, PERT, discrete
    uniform, hypergeometric;
  - wrappers: Affine, Truncated (one-sided), Mixture, Empirical; KDE
    quantile;
  - a common distribution contract (`log_cdf`, `log_sf`, `isf`, `median`,
    `entropy`, `skewness`, `kurtosis`; undefined moments are NaN, divergent
    ones inf).
- **Sampling**:
  - Joe–Kuo Sobol directions up to 1,024 dimensions, Owen scrambling and a
    power-of-two warning;
  - unbiased Halton scrambling;
  - maximin LHS and Iman–Conover rank correlation.
- **Optimization**: strong-Wolfe BFGS, box bounds, `multi_start`, and
  relative finite-difference steps with a one-sided fallback.
- **Model contract and workflow** (ADR-0058):
  - simulator failure policies (`raise`/`skip`/`record`) and evaluation
    budgets;
  - parallel executors, batch hooks and an evaluation cache;
  - picklable models and results;
  - randomized-QMC replicate, quantile and variance intervals;
  - `UQStudy.adopt_posterior` / `with_inputs` chaining;
  - JSON export with provenance (versions, timestamp, root seed, input-law
    hash).
- **Integration** (ADR-0066):
  - `MarkovComponent` and `SubsystemComponent` for hierarchical systems;
  - `workflow.MissionAssessment` for exact mission reliability, importance,
    epistemic uncertainty with Sobol ranking, life-cycle and mission-loss
    cost, and the risk register in one seeded report;
  - `examples/mission_systems_lab.py` and
    `docs/foundations/systems-engineering-guide.md`.

### Fixed

- **Simulator failures:** one NaN or exception aborted a whole stage. Failed
  calls were counted as completed evaluations, and the evaluations of an
  aborted stage vanished from the study accounts.
- **`calibrate()` had no effect on later stages.** They silently used the
  prior.
- **More than 16 inputs:** `UQStudy.propagate()` failed with its default
  Sobol design.
- **BFGS stopped too early:** its stopping rule scaled with |f| and could
  return the start point marked converged. Finite-difference steps were
  floored at 1e-6.
- **`propagate_until` bias:** its stopping rule was biased by optional
  stopping, and its exceedance event disagreed with `propagate`.
- **Error bars under quasi-random designs:** Sobol-index bootstrap intervals
  were invalid, and second-order indices were reported as 0.0 when not
  computed.
- **Reused quasi-random samples:** `information_sensitivity` and `extremes`
  reused them and depended on stage order.
- **The incomplete beta lost accuracy for a large first shape:**
  `StudentT(1e14).sf(3)` had an error of 4.6e-4, now 3e-15.
- **Interface faults:**
  - Cauchy could not be a model input.
  - Discrete `pmf` rejected the value its own `quantile` returned.
  - Samplers rejected `RandomStream` seeds.
- **PCE solved the normal equations.** It now uses QR. GP fits factorised
  twice per point and are now about 7× faster.
- **Sobol first-order estimates:** the raw Saltelli product made them depend
  on the output mean, giving values near 5 for a reliability near 0.92. It
  is now centred.
- **Autodiff FORM** applied the Nataf Jacobian under non-Gaussian copulas.
- **Python 3.13** equality failure caused by NaN sentinels; ruff UP042, a
  mypy error, and the unguarded Matplotlib import.

### Changed

- **Outputs that differ from 0.15:**
  - `extremes` and `information_sensitivity` draw a fresh Monte Carlo sample
    by default (`reuse=True` reuses a plain Monte Carlo propagation).
  - `propagate_until` reports a fresh final sample.
  - `evaluate(mapping)` rejects unknown names.
  - Default NUTS is multinomial and samplers emit convergence warnings.
  - Unscrambled Sobol points are cell-centred.
  - `cdf(±inf)` returns the limits.
- **Tooling:** dev tools are pinned below the next major versions (ruff
  < 0.17, mypy < 3).

## [0.15.0] — 2026-10-12

Classical statistical modelling, causal questions, experiment planning, and
tail risk join the central model; three independent numerical reviews found
defects that are now fixed with oracle-backed regression tests.

### Added

- **API stability**: every package is labelled stable, provisional, or
  experimental (ADR-0048); `core.deprecated` manages deprecations.

- **Regression** (`stats.inference`): treatment-coded design matrices; OLS/WLS by
  Householder QR with t/F inference, intervals, leverage, studentized
  residuals, Cook's distance, HC0-HC3, VIF; GLMs by IRLS (Gaussian,
  binomial logit/probit, Poisson, Gamma) with deviance, dispersion, offsets,
  and a separation certificate; ridge, lasso, and elastic net with
  warm-started paths and K-fold cross-validation.
- **Time series** (`stats.timeseries`): ACF/PACF, Ljung-Box, differencing and
  decomposition, stationarity checks, exact Kalman-likelihood ARIMA MLE with
  exact forecast intervals, residual diagnostics, exponential smoothing.
- **Survival** (`stats.inference.survival`): Kaplan-Meier with Greenwood variance
  and log-log intervals, Nelson-Aalen, RMST, log-rank test, censored
  exponential/Weibull/lognormal AFT MLE, Cox proportional hazards with
  Breslow or Efron ties.
- **Conformal prediction** (`stats.conformal`): split conformal, conformalized
  quantile regression, jackknife+, coverage reports, conformal error bars
  for surrogates; `UQStudy.emulate(conformal_alpha=...)`.
- **Hamiltonian and variational inference**: static HMC and NUTS with
  dual-averaging step size and windowed metric adaptation; mean-field and
  full-rank Gaussian ADVI; `CalibrationProblem.sample_posterior(method="nuts")`.
- **Causal inference** (`stats.causal`): DAGs with d-separation, back-door and
  front-door criteria and minimal adjustment sets; back-door and front-door
  adjustment on discrete structural causal models; propensity scores,
  regression adjustment, IPW and AIPW estimators with bootstrap intervals
  and balance diagnostics; E-values and confounding bias factors.
- **Experimental design** (`measurement.design`): approximate and exact D-optimal designs
  with equivalence-theorem certificates, efficient rounding and exchange,
  local designs for nonlinear models; Bayesian design by closed-form,
  linearized, Laplace, and nested Monte Carlo expected information gain, and
  greedy sequential design from a `CalibrationProblem`.
- **Extremes** (`engineering.risk.hazard.extremes`, `stats.distributions.GeneralizedPareto`): block
  maxima and GEV fits with delta-method and profile-likelihood return-level
  intervals, GPD by MLE or probability-weighted moments, mean residual life,
  threshold stability, runs declustering, peaks-over-threshold return levels.
- **Information theory** (`stats.information`): entropy, mutual information, KL,
  cross-entropy, Jensen-Shannon for finite laws; closed-form differential
  entropies and Gaussian KL; Kozachenko-Leonenko entropy and KSG mutual
  information estimators.
- **Adaptive reliability** (`engineering.reliability`): sequential search for multiple
  design points (bulging plus multi-start HL-RF), multi-point FORM for series
  systems (closed form for two points, Genz separation of variables beyond,
  Ditlevsen bounds), mixture importance sampling over all design points, and
  AK-MCS active learning with a Gaussian-process limit state (U-function,
  population enlargement, comparison with Monte Carlo on the same population).
- **Model discrepancy** (`inverse`): Kennedy-O'Hagan calibration with a
  Gaussian-process discrepancy (squared-exponential or Matern-5/2 kernel,
  priors on hyperparameters), MAP fits and MCMC/NUTS posteriors, predictions
  of the simulator alone and of the bias-corrected process, heteroscedastic
  log-linear noise, and an identifiability report for theta-discrepancy
  confounding.
- **Study stages**: `UQStudy.extremes` (peaks-over-threshold tail of a QoI
  reusing the propagation sample), `UQStudy.information_sensitivity`
  (KSG mutual information per input), and `UQStudy.design` (greedy Bayesian
  design for the study's calibration, re-estimated on an independent stream),
  `UQStudy.design_points` (multiple design points with multi-point FORM and
  mixture importance sampling), `UQStudy.active_reliability` (AK-MCS), and
  `UQStudy.verify` (solution verification of grid solutions; its numerical
  uncertainty feeds `validate(numerical_uncertainty="verified")`),
  `UQStudy.propagate_until` (constant-memory Monte Carlo that stops at a
  target relative error of the mean or of an exceedance probability),
  `UQStudy.calibrate_with_discrepancy` (Kennedy-O'Hagan; `predict` then
  reports simulator-only and bias-corrected intervals); `validate` adds CRPS,
  PIT, and interval coverage. The HTML report draws figures for every stage
  except validation.
- **Hierarchical models and EM** (`stats.inference`): generic EM driver with a
  monotonicity check, Gaussian mixtures (full/diagonal covariance, k-means++
  starts, BIC/AIC selection), EM for censored normal data; exact gridded
  posterior of the hierarchical normal (eight-schools) model checked against
  NUTS on the non-centred parameterization, shrinkage factors, beta-binomial
  empirical Bayes; posterior predictive p-values with Monte Carlo errors and
  PIT uniformity checks.
- **Forecast evaluation** (`uq.validation`): CRPS (ensemble, fair ensemble,
  closed forms for normal, lognormal, logistic, exponential, uniform, and
  quadrature for any law), log, Dawid-Sebastiani, energy, and variogram
  scores; pinball, interval, and weighted interval scores; Brier score with
  the Murphy decomposition; PIT values and histograms, interval coverage,
  reliability diagrams with consistency bands; energy-distance and MMD
  permutation tests, sample and quantile Wasserstein distances; exact
  two-sample Kolmogorov-Smirnov test (`stats.inference`).
- **Optimal transport and information geometry** (`stats.information`): exact
  transportation simplex with an optimality certificate, log-domain Sinkhorn
  and the debiased Sinkhorn divergence, Gaussian (Bures) and quantile
  Wasserstein distances and barycenters; closed-form and numerical Fisher
  information, Fisher-Rao distances, Hellinger, Bhattacharyya, total
  variation, Renyi, and alpha divergences.
- **Probabilistic programming** (`stats.inference.ppl`): models written as plain
  Python functions with `sample`, `observe`, and `deterministic` sites;
  automatic bijections to unconstrained space with Jacobians, non-centred
  reparameterization, conditioning by name; NUTS, HMC, Metropolis, ADVI, and
  Laplace back ends; prior and posterior predictive sampling and predictive
  p-values. Eight schools written as a model matches the exact grid
  posterior within Monte Carlo error.
- **Benchmark suite** (`benchmarks/`): 11 problems with independently
  verified references (reliability, sensitivity, propagation, calibration)
  and 34 method adapters; per-method error, error in units of the method's
  own standard error, interval coverage, model evaluations, and wall time;
  `python benchmarks/run.py --quick` runs in CI and writes
  `docs/benchmarks.md`.
- **Numerical integration** (`numerics`): adaptive Gauss-Kronrod G7-K15
  (QUADPACK QAG/QAGI style) with error estimates, tanh-sinh, exp-sinh, and
  sinh-sinh rules for finite, half-infinite, and infinite ranges, an
  `integrate` dispatcher; tanh-sinh reports convergence and skipped nodes.
- **Limit theorems and estimator theory**: Berry-Esseen bounds against exact
  Kolmogorov distances, one-term Edgeworth expansions, Chebyshev, Hoeffding,
  and Bernstein bounds against exact tails, delta-method accuracy
  (`stats.probability`); LLN/CLT simulations (`uq.monte_carlo`); `evaluate_estimator`
  with Monte Carlo errors for bias, variance, MSE, efficiency, and coverage,
  Cramer-Rao bounds and MLE efficiency, Rao-Blackwellization and
  minimum-MSE examples (`stats.inference`).
- **Missing data** (`stats.inference`): missingness patterns and Little's MCAR
  test; EM for the multivariate normal under MAR with observed-information
  standard errors; proper multiple imputation by data augmentation with a
  normal-inverse-Wishart posterior (Bartlett sampler); Rubin's rules with
  Barnard-Rubin degrees of freedom; complete-case and mean-imputation
  baselines labelled as biased.
- **Contingency tables** (`stats.inference`): risk difference (Newcombe hybrid
  score interval), risk ratio (Katz), and odds ratio (Woolf, with the
  Haldane-Anscombe correction); exact and asymptotic McNemar tests; Pearson
  and Haberman adjusted residuals.
- **Streaming statistics** (`stats.descriptive`): mergeable one-pass moments up to
  kurtosis (weighted and multivariate), covariance and correlation, P2
  quantiles, reservoir sampling, exceedance counters with Wilson intervals,
  and `run_until` stopping on a target relative error;
  `uq.monte_carlo.estimate_mean_streaming`.
- **Kernel density** (`stats.descriptive.gaussian_kde`) with Silverman and
  normal-reference bandwidths.
- **Figures**: validation predictions with coverage (now in the study
  report), missingness patterns, imputation diagnostics, Rubin's-rules
  summaries, adjusted-residual heatmaps, two-by-two effect forests; PIT
  histograms use a simultaneous (Bonferroni) band by default, so a
  calibrated forecast is no longer called miscalibrated for one or two
  bins outside pointwise limits; design-point maps, AK-MCS classification and convergence;
  reliability diagrams, CRPS comparison, coverage, and distribution-shift
  ECDFs; transport plans, Sinkhorn convergence, quantile W1 areas, and
  displacement interpolation; discrepancy-corrected predictions and estimated
  discrepancy; eight-schools shrinkage, tau posterior, mixture fit and BIC
  selection, predictive-check and PIT histograms; return-level,
  mean-residual-life, and tail Q-Q plots;
  D-optimal design with its variance function and greedy EIG paths; causal
  effect forest, covariate balance (Love plot), and E-value contour; entropy
  decomposition and estimator checks; violin/box distribution comparison,
  correlogram, forecast fan, Kaplan-Meier, and regression diagnostics. Labs
  for extremes, experimental design, causal inference, information theory,
  hierarchical models, discrepancy calibration, and the new study stages.
- **API reference**: `docs/api-reference.md` generated from every package's
  `__all__` by `tools/generate_api_reference.py`, guarded by a staleness test.

### Changed

- Figures follow the sunumatik chart-aesthetics rules more closely: every
  uncertainty band (including nested inner bands, previously 0.28) is capped
  at 0.18 opacity; Fritsch-Carlson monotone smoothing for continuous curves
  and their bands; a fading gradient area for the primary observed series
  (used in the forecast figure).
- The graphite (dark) accent is indigo `#9BA9F0` instead of orange
  `#E8804A`, which sat below the normal-vision separation floor from the
  amber model hue.

### Fixed

- Cross-entropy importance sampling with covariance adaptation collapsed the
  proposal (eigenvalues near 5e-4, estimates biased low by up to 100% with
  small reported c.o.v.); adapted eigenvalues are now floored at 0.55 and a
  warning flags degenerate weights.
- Gaussian-process fits can be regularized (bounded length scales and
  signal variance, relative nugget, optional log-normal prior; reported when
  an optimum sits on a bound); AK-MCS uses this by default and no longer
  stops at its initial design on smooth limit states or misclassifies on
  white-noise fits (four-branch: 19 misclassified points over 10 seeds
  before, 0 after). Cross-entropy IS warns when its proposal locks onto one
  of several failure regions (all 7 locked four-branch runs warn; 0 of 40
  single-region runs do).
- Found by the benchmark suite: `effective_sample_size` could be negative on
  antithetic chains (now bounded below as in stan-dev/posterior), and AK-MCS
  reported nonsense (Pf 0.641 vs 8.2e-4) on near-singular GP fits because its
  incremental posterior did not repeat the fit's arithmetic.
- Eleventh review round: `integrate(auto)` reports `converged=False` whenever
  its two rules disagree or Gauss-Kronrod is blind; `propagate_until` waits
  for `min_samples` draws before declaring its target met.
- Tenth review round: `integrate(auto)` reported convergence when
  Gauss-Kronrod missed all of the mass; quantile Wasserstein distances hit
  `Q(1) = inf` for discrete laws without `isf`; `run_until` could report
  convergence before `min_samples` or for an all-zero stream.
- Ninth review round: PPL coordinate names stated the wrong transform for
  shifted bounds and mixed list supports; CE-IS left its multi-region flag
  unset on stalled symmetric runs.
- Eighth review round: `integrate(auto)` could return 3e-198 for an
  integral of 1.77 (now chooses by relative miss and keeps the
  double-exponential result when Gauss-Kronrod misses the mass);
  Gauss-Kronrod reported an overflowing width as converged infinity;
  double-exponential rules ignored truncation at their outermost nodes;
  `kolmogorov_distance_to_normal` was 55% low at n = 1e8; binomial masses
  lost about n eps (now Loader's saddle-point form); `effective_sample_size`
  now matches stan-dev/posterior including the improved-estimate term
  (antithetic chains were overstated by up to 19%).
- Seventh review round: validation coverage keys rounded 0.975 to 98% (and
  could collide); the deprecation note broke docstring dedenting; contingency
  counts above 2^53 were rounded and huge tables lost residual accuracy
  (now exact rational arithmetic); Wasserstein integrals are split at
  quantile crossings (W1 error 3.9e-5 to 8e-13) and unconverged quadrature
  now warns instead of returning silently.
- Sixth review round: tanh-sinh quadrature truncated 1e-15 from the ends,
  losing up to 3.7% of heavy-tailed quantile Wasserstein distances with a
  far too small error estimate (nodes now reach 1e-300; the routine moved to
  `numerics`); Renyi and alpha divergences overflowed at large orders;
  1-D energy distance lost digits under a large common offset; Fisher-Rao
  categorical distance cancelled for nearby laws.
- Fifth review round: censored-normal EM cancelled catastrophically far
  from zero (now centred moments, matching scipy at locations up to 1e8);
  hierarchical posteriors report infinite moments as `inf` instead of
  grid-dependent values; AK-MCS reports a probability consistent with the
  returned surrogate when stopped by `max_added`; predictive-check thinning
  respects its draw cap; the KDE cdf keeps lower-tail accuracy.
- Fourth review round: GEV profile-likelihood return-level intervals crashed
  on heavy-tailed samples (now level-adapted starts and finite brackets);
  gamma and beta differential entropies lost all accuracy at large shapes
  (Stirling-remainder forms, exact to rounding against mpmath); discrete
  mutual information, KL, and Jensen-Shannon divergences failed at extreme
  probabilities; Gaussian KL lost relative accuracy for nearly equal laws;
  greedy Bayesian design increments could be negative (one common stream for
  the whole run); non-symmetric covariances were silently accepted; GPD MLE
  rejects zero excesses and flags shape estimates below -1.
- E-values and confounding bias factors overflowed for extreme ratios;
  treatment vectors accept booleans as documented.
- Cox model: the Breslow baseline overflowed (or divided by zero) when
  `|x' beta|` exceeded about 709, e.g. with uncentred covariates; it is now
  stored at a reference linear predictor and predictions are shift-invariant.
- Linear models detect an intercept carried by a constant column other than
  ones or by full dummy coding, so R^2 and the F test are centred.
- Kaplan-Meier quantiles take the midpoint of a flat segment at exactly
  `1 - p` (R's `quantile.survfit` convention); the uncensored median is now
  the ordinary sample median.
- `UQWorkflowRecord.record_stages` rejected the `fitting` and `shapley`
  stages recorded by `UQStudy`; a test now keeps the guide in sync.
- Gaussian-copula fitting returned a numerically singular latent correlation
  for perfectly monotone columns (u-space coordinates of order 1e6); repair
  now triggers on the smallest eigenvalue, not on Cholesky failure.
- ADVI reported convergence while still climbing a flat ridge (mean one
  q-standard-deviation off); convergence now also requires no net ELBO rise
  over the buffer.
- Second review round: exact small-sample Kolmogorov-Smirnov p-values,
  Temme expansion for the incomplete gamma at very large shapes,
  cancellation-free density prefactors, narrow truncated-normal moments,
  noncentral t, studentized bootstrap with zero-SE resamples, permutation
  ties, Student-t tail overflow, Markov absorbing states, ANOVA/Welch
  centring.
- First review round: fault-tree rare-event cancellation and MOCUS
  absorption, Normal-inverse-gamma small shapes, calibration overflow at
  large log-noise, fragility tail continuity.

## [0.14.0] — 2026-10-12

One model for every question: forward, backward, and risk analyses now share
a single `ProbabilisticModel`, and `UQStudy` runs them with one seed tree and
one report.

### Added

- **Central model** (`uq.modeling`): `RandomInput`, `JointInput` with a Gaussian
  copula and Nataf transformation (Pearson-to-latent correlation solver,
  tail-accurate upper-tail maps), `ProbabilisticModel` with evaluation
  counting, Karhunen-Loeve random-field inputs.
- **Shared numerics**: `numerics.linalg` (Cholesky, triangular, LU, Jacobi eigen,
  log-determinant; `stats.multivariate` and `stats.inference` now use it), `numerics.optimize`
  (BFGS, Nelder-Mead, Levenberg-Marquardt, Gauss-Newton covariance, Brent,
  finite differences), `uq.sampling` (Latin hypercube, scrambled Halton, Sobol),
  SplitMix64 `RandomStream` seed trees.
- **Forward**: design-based `uq.propagation.propagate` with quantiles, exceedance
  curves, rank correlations, and design comparison.
- **Sensitivity**: Sobol indices on the model with bootstrap intervals at no
  extra model cost; Morris screening.
- **Reliability**: HL-RF FORM for correlated non-normal inputs, SORM
  (Breitung, Hohenbichler-Rackwitz), design-point importance sampling, subset
  simulation, series/parallel systems with Ditlevsen bounds, bivariate normal
  CDF, inverse FORM, design for a target reliability, method comparison.
- **Risk**: VaR/CVaR (weighted, tie-exact), loss functions, model risk
  assessment, fault trees (MOCUS, exact with repeated events, importance
  measures), event trees, lognormal fragility MLE and hazard convolution,
  EVPI/EVSI, risk matrices with documented caveats.
- **Backward**: adaptive Metropolis with split and rank-normalized R-hat, ESS,
  MCSE; Laplace approximation; Normal-inverse-gamma regression;
  `CalibrationProblem` for nonlinear models with known, unknown, or Student-t
  noise; posterior push-forward `predict`; Fisher identifiability.
- **Validation**: area metric, u-pooling, Mahalanobis and reliability metrics,
  ASME V&V 20 comparison, Bayes factor, applicability domain, scoped verdicts
  and credibility records.
- **Dynamics**: Kalman filter with Joseph update, RTS smoother, EKF, UKF,
  bootstrap particle filter, EnKF, 3D-Var; Markov chains, Poisson and compound
  Poisson processes, Brownian/GBM/OU, Euler-Maruyama and Milstein, KL
  expansions.
- **Surrogates**: polynomial chaos (Hermite/Legendre, LOO error, Sobol from
  coefficients) and Gaussian-process regression; surrogate forward-model
  adapter.
- **Statistics**: Hyndman-Fan quantiles, MAD, skewness, kurtosis, ranks,
  Spearman; t, chi-square, Fisher, binomial, rank, permutation, ANOVA and TOST
  tests; bootstrap (percentile, basic, normal, studentized, BCa), jackknife,
  power and sample size, multiple-testing adjustments.
- **Distributions**: Gamma, Beta, Student-t, Chi-square, F, Logistic, Gumbel,
  Triangular, truncated Normal, GEV; inverse survival functions; Gamma and
  Weibull MLE; digamma/trigamma.
- **Workflow**: `UQStudy` stages `propagate`, `sensitivity`, `screening`,
  `reliability`, `form`, `risk`, `calibrate`, `predict`, `validate`,
  `emulate`, plus Markdown reports and per-stage figures.
- **Visualization**: semantic chart theme (light porcelain and dark graphite
  palettes, validated for colour-vision deficiency), assertion titles, direct
  labels, uncertainty bands, and new plots for designs, output distributions,
  FORM geometry, method comparisons, loss exceedance, MCMC, filtering,
  surrogates, and random fields; `UNCERTIS_CHART_THEME` selects the theme.
- Labs: central model, UQ study, nonlinear calibration, filtering, surrogate,
  random field, model selection, UQ workflow, uncertainty visualization;
  CI on Python 3.11-3.13; `py.typed`.
- Solution verification (GCI, least-squares order), uncertainty components in
  predictions, workflow records; generic MLE, bootstrap-calibrated
  goodness of fit, AIC/BIC model selection, joint-input fitting; multilevel
  Monte Carlo, cross-entropy IS, line sampling, Shapley effects; Gaussian
  conditioning, change of variables, delta method, prerequisite guides and an
  R bridge; `UQStudy.from_data`, `shapley`, and a self-contained HTML report.

### Changed

- `Normal.cdf` evaluates the lower tail through `erfc` (relative error below
  1e-13 down to 1e-300).
- All foundation plots were rebuilt on the theme; the PDF/CDF twin-axis plot is
  now two panels.
- ATHENS ledger: all 110 rows implemented (was 74 implemented, 17 partial,
  19 planned).

### Fixed

- Nataf maps saturated near latent values of 8, stalling FORM at high
  reliability; upper tails now use inverse survival functions.
- `UQStudy.emulate` chooses a Legendre basis for independent uniform inputs; a
  Hermite basis extrapolated badly at far-tail design points.
- Method comparison omits SORM rows when the FORM index is not positive
  instead of failing.
- Independent numerical review fixes: rare-event OR gates and min-cut bounds
  (exact to p = 1e-17), fault-tree cut sets by expansion with absorption,
  series-system uni-modal upper bound at very high reliability, Student-t
  tails and large-nu centre, Normal-inverse-gamma intervals for vague
  priors, calibration log-densities at extreme log-sigma, and a seamless
  log-normal-CDF tail in the fragility likelihood.

## [0.13.0] — 2026-10-09

### Added

- Independent Gaussian observation models with separately retained measurement
  and model-discrepancy variance components.
- Simple linear least squares, residual diagnostics, rank/condition-based
  identifiability evidence, and a combined calibration result.
- General multivariate linear-Gaussian conditioning, seeded posterior sampling,
  predictive covariance decomposition, and posterior-predictive checks.
- An applicability-scoped discrepancy record, cited calibration guide, seeded
  practical lab, explanatory uncertainty-band plot, regression tests, and
  ADR-0013.

### Changed

- All fifteen ATHENS inverse/calibration topics and the Bayesian calibration lab
  now have implemented evidence; the ledger advances to 74 implemented, 17
  partial, and 19 planned rows.
- Architecture adds explicit inverse and validation layers while preserving the
  acyclic dependency direction and standard-library-first runtime policy.

## [0.12.0] — 2026-10-09

### Added

- Coordinatewise central finite-difference local sensitivity with explicit
  perturbations and exact model-evaluation cost.
- Independent-input functional-ANOVA foundations and pick-freeze Monte Carlo
  estimators for first-, second-, and total-effect Sobol indices.
- Unclipped finite-sample diagnostics, total-effect ranking, threshold-based
  dimension-reduction candidates, and uncertainty-reduction priorities.
- A seeded Ishigami interaction laboratory and first-versus-total sensitivity
  visualization demonstrating why main-effect-only ranking can fail.
- Six equation records, four primary references, UQ-5 guide, regression tests,
  and ADR-0012.

### Changed

- All eleven ATHENS sensitivity topics now have implemented evidence; the
  canonical ledger advances to 58 implemented, 18 partial, and 34 planned rows.
- Architecture adds a dedicated sensitivity layer while preserving dependency
  direction and standard-library-first runtime policy.

## [0.11.0] — 2026-10-09

### Added

- An explicit `g(x) <= 0` limit-state contract, direct failure-probability
  estimation, complement reliability, Wilson intervals, and work counts.
- Ordinary importance-weighted rare-event estimation with proposal failure,
  weight ESS, and maximum normalized-weight diagnostics.
- Exact affine standard-normal FORM with signed reliability index, constrained
  nearest-boundary/design point, unit normal, residual, and `Phi(-beta)`.
- Standard-normal directional sampling using analytic chi radial tails.
- A cited reliability guide, seeded method-comparison lab, five equation
  records, regression tests, and a generated comparison chart.

### Changed

- All eleven ATHENS reliability topics and the reliability lab now have
  implemented evidence; the ledger advances to 47 implemented, 18 partial,
  and 45 planned rows.
- Architecture adds a dedicated reliability layer above propagation and Monte
  Carlo without introducing cycles.

## [0.10.0] — 2026-10-09

### Added

- Antithetic variates, control variates, conditional Monte Carlo, equal-width
  stratified sampling, and ordinary importance sampling with explicit
  assumptions, confidence intervals, seeded streams, and work accounting.
- Weight effective-sample-size and maximum-normalized-weight diagnostics that
  remain explicitly separate from estimator standard error.
- Lower-bounded Neyman allocation with exact integer-budget preservation and a
  cost-normalized estimator-efficiency comparison contract.
- An efficiency-gain visualization and a reproducible advanced Monte Carlo lab
  comparing five estimators under one evaluation budget.
- Eight equation records, an advanced Monte Carlo guide, ADR-0010, regression
  tests, and primary references.

### Changed

- All twelve ATHENS advanced Monte Carlo topics and the advanced practical lab
  now have implemented evidence; the canonical ledger advances to 35
  implemented, 18 partial, and 57 planned rows.
- Project memory advances the next safe delivery slice to reliability and rare
  events while preserving remaining general Monte Carlo frontier work.

## [0.9.0] — 2026-10-09

### Added

- Composite trapezoid and Simpson quadrature with finite-value validation and
  exact evaluation counts.
- Monte Carlo mean, event-probability, and uniform-integration estimators with
  sample variance, estimator standard error, confidence intervals, sample
  sizes, and charged work.
- Nested convergence traces and a confidence-band convergence visualization.
- Named forward propagation over explicit parameter samples, retaining raw QoI
  outputs, output moments, strict exceedance probabilities, Wilson intervals,
  and complete model-call counts.
- A reproducible laboratory for pi estimation, deterministic versus stochastic
  integration, and uncertain projectile-range propagation.
- UQ-2 guide, equation records, tests, and ADR-0009 separating output
  variability, sampling error, numerical error, and computational cost.

### Changed

- ATHENS UQ-2 rows advance from planned to implemented with direct code and lab
  evidence; advanced budget allocation remains partial.
- Architecture adds domain-neutral `numerics`, estimator-only `uq.monte_carlo`,
  and higher-level `uq.propagation` packages while preserving dependency direction.

## [0.8.0] — 2026-10-09

### Added

- Lognormal and shape-scale Weibull laws with explicit parameterizations,
  stable direct tails, generalized quantiles, moments, hazards where defined,
  and call-local seeded sampling.
- A positive-definite multivariate Normal implementation with Cholesky
  validation/sampling, log-density, Mahalanobis distance, marginals, and
  correlations, without adding a numerical runtime dependency.
- Closed-form Normal and Lognormal maximum-likelihood estimators.
- One-sample Kolmogorov-Smirnov statistic with an explicitly limited
  asymptotic p-value and a tail-stable Anderson-Darling statistic without an
  invented universal calibration.
- Known-scale/large-sample mean intervals and Wilson score intervals.
- A fitted-CDF diagnostic, reproducible statistical-fitting lab, UQ-1 guide,
  equation records, tests, and primary references.

### Changed

- ATHENS coverage evidence advances required families and multivariate Normal
  to implemented; broader estimation, GOF calibration, confidence intervals,
  and labs remain honestly partial.
- Architecture now reserves separate layer-2 ownership for `stats.multivariate` and
  `stats.inference`, avoiding a monolithic UQ package.

## [0.7.0] — 2026-10-09

### Added

- A canonical, test-enforced ATHENS 2026 VV-UQ coverage matrix containing all
  110 supplied topics with status, target phase, owner, and evidence.
- A narrow `uncertis.uq` package with independent uncertainty-nature and
  uncertainty-source classifications, immutable quantities of interest, and a
  validated named forward-model contract.
- Conservative numerical-error budgets, observed convergence order, and
  Richardson extrapolation with documented assumptions and failure modes.
- Four equation records and primary VV-UQ references.
- A VV-UQ foundation guide, the UQ-0 through UQ-7 delivery track, and ADR-0007
  governing package growth and honest completion semantics.

### Changed

- Visualization is now layer 3 and may consume the layer-2 UQ contract; the
  architecture test still rejects upward imports and cycles.
- Project memory now points to ATHENS UQ-1 as the next safe delivery slice.

## [0.6.0] — 2026-10-09

### Added

- Zero-based Geometric and Negative Binomial distributions with explicit
  failures-before-success parameterization.
- Continuous Uniform and rate-parameterized Exponential distributions.
- Symmetry-aware regularized incomplete-beta continued fraction for stable
  Negative Binomial CDF and survival evaluation.
- Runtime-checkable density, log-density, survival, quantile, and hazard
  protocols.
- Direct survival and generalized quantile methods for earlier ordered analytic
  distributions where mathematically appropriate.
- Waiting-count comparison and coordinated PDF/CDF/survival visualizations.
- Twenty-eight equation records covering the new numerical and distribution
  functions, plus primary references and boundary conventions.
- Conceptual documentation, numerical identity tests, and ADR-0006.

### Changed

- The distribution roadmap now separates completed deterministic sampling from
  planned stream splitting and goodness-of-fit work.

## [0.5.0] — 2026-10-09

### Added

- Immutable parameter constraints and finite, integer, and real support objects.
- Stable Binomial, Categorical, and Poisson distributions with explicit
  degenerate cases, log-PMFs, and reproducible sampling.
- Regularized incomplete-gamma series and continued fractions for direct
  Poisson CDF and survival-tail evaluation.
- Narrow runtime-checkable PMF and log-PMF protocols.
- Categorical entropy and event probabilities without invented numeric order.
- Count-window and categorical PMF visualizations plus generated teaching
  figures.
- Equation records `EQ-DIST-BIN-001` through `004`, `EQ-DIST-CAT-001` through
  `002`, `EQ-DIST-POIS-001` through `004`, and `EQ-NUM-GAMMA-001`.
- A discrete-distribution guide, numerical boundary tests, and ADR-0005.

### Changed

- Bernoulli and Normal now expose explicit support and stable log-probability
  evaluation through the shared distribution infrastructure.

## [0.4.0] — 2026-10-09

### Added

- Finite probability-generating functions over complex arguments.
- Finite moment-generating and characteristic functions with explicit overflow
  behavior and transform identities.
- Runtime-checkable `CumulativeDistribution`, `HasMeanAndVariance`,
  `DiscreteProbabilityLaw`, and `ContinuousProbabilityLaw` protocols.
- Cross-domain conformance tests for Bernoulli, Normal, and induced finite laws.
- Characteristic-function visualization with generated teaching figure.
- Equation records `EQ-GF-001` through `EQ-GF-003`.
- ADR-0004 documenting dependency-neutral structural interfaces.

### Changed

- Packaging now uses current SPDX license metadata and declares all wheel build
  requirements explicitly.

## [0.3.0] — 2026-10-09

### Added

- Immutable finite random variables with generic hashable codomains.
- Structural and positive support, preimages, predicate events, PMFs, and CDFs.
- Exact finite transformations, expectations, raw/central moments, variance,
  and standard deviation.
- Joint PMFs, marginalization, conditional PMFs, variable-independence tests,
  covariance, and correlation.
- PMF and joint-mass visualizations plus two generated teaching figures.
- Equation records `EQ-RV-001` through `EQ-RV-013` and a full conceptual guide.
- ADR-0003 documenting codomain and shared-measure ownership rules.
- Offline-verifiable setuptools packaging in place of an unavailable build
  backend.

## [0.2.0] — 2026-10-09

### Added

- Immutable, identity-owned finite sample spaces and events.
- Complement, union, intersection, difference, symmetric difference,
  disjointness, and subset operations.
- Weighted and uniform finite probability measures.
- Conditional probability, independence testing, total probability, Bayes'
  rule, and finite expectation.
- Finite-measure educational visualization and a diagnostic-test example.
- Equation records `EQ-PROB-002` through `EQ-PROB-009`.
- Stronger documentation test requiring references in every callable docstring.

## [0.1.0] — 2026-10-09

### Added

- Layered package constitution and architecture checks.
- Counting, descriptive-statistics, Bernoulli, and normal foundations.
- Equation registry, bibliography, roadmap, memory, and first ADR.
- Optional foundation plots and the initial verification suite.

