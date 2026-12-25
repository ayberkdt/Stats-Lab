# Lie groups and operators: capabilities

What exists after this step (ADR-0637 to ADR-0671), what each part promises, and what stands behind the promise. The words exact, proved, bounded, statistical and
estimated are defined in the [capability matrix](../tensor-mathematics/APPLIED_MATHEMATICS_CAPABILITY_MATRIX.md) of the step before. The numbers of the checks are in
[verification.md](verification.md), the limits in [LIMITATIONS.md](LIMITATIONS.md).

"Before" uses the classes of the [audit](README.md): 1 there, 2 partly, 3 mathematics there but not usable, 4 missing.

## 1. Groups

| Capability | Interface | Before | Statement |
|---|---|---|---|
| Structure of Lie algebras: ideals, radical, semisimple part, roots, names | `numerics.lie.LieAlgebra`, `classify`, `root_system` | 4 | exact with fractions |
| Series of Baker, Campbell and Hausdorff, splittings | `baker_campbell_hausdorff`, `logarithm_of_product`, `splitting_error` | 4 | exact coefficients, proved rest |
| Rotations and poses in two and three dimensions, with velocities, landmarks and products | `SO2`, `SO3`, `SE2`, `SE3`, `SE23`, `PlanarMotions`, `SpatialMotions`, `DirectProduct` | 2 | rounding errors only; a logarithm that is not unique is reported |
| Means, curves, Fourier series on rotations | `intrinsic_mean`, `interpolating_spline`, `RotationFunction` | 4 | the best mean is proved for most sets, else not claimed |
| Laws of directions, attitudes and poses | `stats.directional` | 3 | bounded constants; covariances of products are estimated |
| Filters and smoothers on groups | `inverse.filtering.group_kalman_filter`, `group_unscented_filter`, `group_particle_filter`, `group_smoother` | 3 | estimated, statistical |
| Networks of attitudes and poses | `inverse.pose_graphs.synchronize`, `adjust_poses` | 4 | the best solution is proved or a gap is given |
| What inputs reach and outputs show | `dynamics.control.accessibility`, `small_time_controllability`, `observability`, `feedback_linearizability` | 4 | exact ranks with fractions |
| Inputs that reach a goal | `dynamics.control.steer` | 4 | the end is checked, and a miss is reported |
| Conserved quantities, symmetries, closed sets of observables | `dynamics.symmetry` | 4 | exact with fractions |

## 2. Matrices and operators

| Capability | Interface | Before | Statement |
|---|---|---|---|
| Functions of matrices with their condition | `numerics.spectral.matrix_function`, `matrix_logarithm`, `function_condition` | 2 | estimated error |
| Exponentials of large matrices times a vector | `exponential_action`, `phi_action`, `exponential_rosenbrock` | 4 | bounded |
| Growth, distance to instability, pseudospectra | `transient_growth`, `kreiss_constant`, `h_infinity_norm`, `distance_to_instability` | 4 | two bounds |
| Koopman and transfer operators | `dynamics.operators.koopman_operator`, `generator_operator`, `box_transitions` | 4 | residuals: what leaves the span of the functions |
| Rates of diffusions, densities of chaotic maps | `relaxation_rate`, `rate_bounds`, `invariant_density` | 4 | proved |
| Polynomial systems as linear ones | `carleman_system` | 4 | bounded, refused outside of its condition |
| Predictions and control with lifted models | `lifted_predictor`, `LiftedController` | 4 | bounded tubes; plans keep limits or say that they cannot |
| Equations for matrices, also for thousands of states | `numerics.matrix_equations` | 2 | residuals with a bound |
| Feedback for thousands of states | `low_rank_riccati` | 4 | bounded cost |
| Small models | `dynamics.reduction.balanced_truncation`, `project` | 4 | bounded at all frequencies |
| Models for all parameters | `reduce_family` with `SystemFamily`; `SpaceFamily` | 4 | bounded; the second one estimated |
| Memory and derivatives of any order | `numerics.fractional`, `dynamics.reduction.memory_states` | 4 | the memory is bounded, solutions are estimated |

## 3. Integral equations, fields and media

| Capability | Interface | Before | Statement |
|---|---|---|---|
| Equations with smooth kernels, their determinants and eigenvalues | `numerics.integral_equations.SmoothKernel`, `MemoryKernel` | 4 | proved |
| Kernels with a kink or a power of the distance | `SampledKernel`, `solve_volterra` | 4 | estimated |
| First passage times, laws of random matrices, energy of random signals | `stats.processes.first_passage`, `stats.multivariate.TracyWidom` | 3 | estimated with twelve and more digits |
| Diffusion equations with noise | `dynamics.stochastic.StochasticField`, `simulate_reaction` | 4 | exact laws for linear equations, orders for others |
| Effective properties of mixtures | `numerics.pde.effective_property` | 4 | bounded from both sides |

## 4. Sets and safety

| Capability | Interface | Before | Statement |
|---|---|---|---|
| Polyhedra, ellipsoids, sums of sets | `numerics.sets` | 3 | every result carries its relation: exact, inner, outer, heuristic |
| Boxes around all solutions, proofs of safety, worst forces | `dynamics.reachability` | 3 | proved |
| Invariant and controllable sets | `smallest_invariant_set`, `largest_invariant_region`, `controllable_sets` | 4 | proved |
| Barrier functions, also with noise | `dynamics.find_barrier`, `bound_reach_probability` | 4 | proved with fractions |
| States from which a controller can keep limits, and a guard for any controller | `dynamics.reachability.safe_region` | 4 | proved from both sides, with undecided cells between |
| Least time to a target | `dynamics.reachability.arrival_times` | 4 | two proved bounds, wide |
| Safety filter for inputs | `dynamics.control.SafetyFilter` | 4 | exact solution of its condition at an instant |
| Parts, tunnels and cavities of a set | `numerics.topology.set_parts`, `set_shape` | 4 | proved, or reported as undecided |
| Separate regions that lead to an event | `uq.propagation.certify_regions` | 4 | proved probabilities |
| Number of modes of a sample | `stats.descriptive.count_modes` | 4 | statistical, a lower bound |

## 5. How the parts depend on each other

```text
lie ──► directional ──► filters on groups ──► pose graphs
 │  └─► control structure ──► steering
 └────► symmetry ──► closed observables
spectral ──► matrix equations ──► reduction ──► families, memory as states ◄── fractional
   └────► operators ──► lifted models ──► control with tubes ◄── reachability
verified ──► integral equations ──► passage times, laws
   ├──► reachability ──► invariant sets        sets ◄──► reachability
   ├──► topology ──► regions of events
   └──► operators with proof        polynomials with fractions ──► barriers, symmetry
```

Every arrow is an import that the test of the architecture allows. Nothing in this step needs NumPy; where it is installed, larger matrices are faster.
