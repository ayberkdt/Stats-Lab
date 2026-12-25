# Research opportunities

Which ideas of this branch could become a contribution, what is known already, where the
advantage would come from, and where it does not exist. Combining two known methods is not
called new here. The searches of the literature were short: a few queries for every topic, and
abstracts only. Finding nothing is weak evidence. **No entry of this page claims novelty.** Works
that are not in the bibliography are listed at the end.

## 1. Claims and their evidence

| Claim | Evidence | Known limits | Nearest known work | Status |
|---|---|---|---|---|
| A. A tensor train can carry a proved bound of its largest error through a formula with ten inputs in about a second | 26,000 random expressions without a violation, 3,000 of them in `tools/tensor_campaign.py`; weight of a wing with an error of `7e-6` | differences of large terms; ranks above about 100 | bounds for full Chebyshev polynomials; estimates for matrix product states | measured, novelty open |
| B. Mean value, deviation and Sobol indices of such a function follow with proof | quadrature for random models, no violation | as A | certified propagation by boxes for few inputs | measured, novelty open |
| C. Probabilities follow from moments of the values with proof | closed forms, linear programs | wide for rare events; few moments for functions with many ranks | bounds of probabilities from moments | measured; the bounds are known, their input is not standard |
| D. The mean value of a linear system with 24 uncertain parameters has an error of at most `5e-6` without a single run, up to an allowance for rounding errors | 460 random systems; a network against four million random runs | uniform parameters, symmetric matrices, moderate ranges | reliable estimators for stochastic Galerkin methods in tensor formats | measured; the parts are known |
| E. A second fit from disturbed cores separates completed tables from tables that only fit the data | 100 of 100 tables found, no false claim in 300 cases | costs a second fit; most entries, not all | held-out entries are common | measured, novelty open |

## 2. Certified propagation of uncertainty with low ranks

**Question.** Can statements about the output of a formula with ten or more uncertain inputs be
proved, with all rounding errors, without a grid and without samples?

**Nearest known work.** Polynomials in the Chebyshev basis with a bound of the rest exist for
several variables with all coefficients [REF-RAJYAGURU-ETAL-2017] and for one variable with a
check afterwards [REF-BRISEBARRE-JOLDES-2010]. Chebyshev polynomials with remainders as sets for
reachability are the subject of a recent preprint (Xie and Alanwar), without trains. Functions
as matrix product states of Chebyshev coefficients are known with estimated errors
(Rodríguez-Aldavero and others). Bounds of the error of trains in the maximum norm exist as
statements about best approximations (Osinsky 2019). Solutions of elliptic equations with low
ranks have guaranteed bounds in the energy norm (Dolgov and Vejchodský).

**What is different.** The compression of a train has a computed bound of the largest
difference on the box, including the rounding errors, whose factor does not grow with the
number of variables if the high degrees are small (derivations, sections 22 and 23).

**Why it should help.** The number of coefficients of a full polynomial grows exponentially with
the number of inputs, that of a train with the square of its ranks.

**Counterexamples.** Sums of waves: the ranks of the function grow slowly and those of its
polynomials fast, so that means are proved and probabilities are not. The cycle time of a
piston: no useful bound at all, while sampling has no difficulty.

**Next experiment.** Subdivision of one or two inputs, with trains for the others. It should
repair the piston. A comparison with Taylor models on problems with four inputs, at equal
time, would show from which number of inputs on trains are better.

## 3. Bounds for probabilities that use more than moments

**Question.** The bounds from moments are the best ones that use these moments only. The train
knows much more. Can the bound use it?

**Idea.** An event `f > t` can be bounded with a polynomial in the inputs instead of one in the
value `f`. For a train this is a linear functional of a second train. The two problems are
dual, and the best second train belongs to a function near the indicator.

**Why it could fail.** Indicators have large ranks and no smooth approximation with a small
error. For the wing, the statistical bound from 20,000 points is already ten times narrower.

**Status.** Not tried.

## 4. Goal-oriented choice of ranks

**Question.** Ranks are chosen for the error of the whole table. Often one number is wanted.

**Nearest known work.** Estimators with adjoint solutions are standard for finite elements
[REF-BECKER-RANNACHER-2001]. Adaptive methods in tensor formats use reliable estimators of the
whole solution (Eigel, Marschall, Pfeffer and Schneider 2020; Bachmayr and Dahmen).

**What exists here.** `solve_parametric_system` and `BoxSolution.goal` correct a quantity with
an adjoint solution. Its bound is a product of two errors. For the network of 24 conductors
the mean value is known a thousand times better than the solution itself.

**Next step.** Use the product of both residuals to decide which rank grows. The advantage must
be measured against the simple rule of equal tolerances, and it vanishes if the quantity
depends on all parts of the solution.

## 5. Bayesian inversion that knows its errors

**Question.** The evidence and posterior means are integrals of a likelihood. If the likelihood
has a train with a proved error, they have proved bounds.

**Nearest known work.** Guaranteed bounds for posterior laws by splitting the range of the
parameters into boxes (Beutner, Ong and Zaiser), for few parameters.

**First experiment.** A decay with three parameters and twelve measurements
(`benchmarks/tensor_evidence.py`). For a noise of 0.4 the evidence is proved to a relative error
of `1.2e-6` and the posterior mean of the rate to `2e-6`, in 20 s. For a noise of 0.2 the bounds
are `4e-4` and `1e-3`, in 157 s. For a noise of 0.1 the interval of the evidence contains zero and
says nothing, and for 0.05 there is no train with a bound, because the ranks become too large.
The likelihood has to be written as a product of factors between zero and one; for the
exponential of a sum there is no useful bound.

**Why it could fail.** With accurate data the likelihood is tiny in most of the box, and an
error that is uniform over the box is large compared to the evidence. Layers, as in
`tensor_posterior`, would have to be proved too.

## 6. Structure that a truncation should keep

`conserving_truncation` keeps linear functions such as a mass exactly, and `TensorDensity` is
positive because it is a square. Both together are not available: the evolution of a density
is conservative and can have small negative values. A square root that evolves would be
positive, but its equation is not linear, and its ranks are other ones. Known methods for
conservation laws in trains [REF-DOLGOV-2019] are the start. Not tried.

## 7. Topics of the programme without work in this branch

The next step works on the first two; see its [open questions](../groups-and-operators/OPPORTUNITIES.md).

| Topic | What is there to build on | First question to answer |
|---|---|---|
| Koopman operators with uncertainty | trains for functions, linear systems | does the dictionary error have a bound that is not an estimate? |
| Uncertainty on curved spaces | `numerics.geometry` with geodesics and curvature | which statements about a mean on a manifold need no conjugate points? |
| Compression of reachable sets | `TrainModel` as a set of functions, Taylor integration with proofs | is a train smaller than a Taylor model for the flows of interest? |
| Stochastic control of orbits | `solve_tensor_feedback`, benchmark C | do value functions of orbital problems have small ranks? For coupled masses they do not |

## 8. How a result would be judged

1. The problem and the measure of success are fixed before the first run.
2. The comparison includes the simplest method that could work, at equal cost.
3. Cases without an advantage are part of the paper.
4. Every number can be recomputed from this repository.

## 9. Works that are named here and are not in the bibliography

Only the abstracts of these works were read, and nothing in the library rests on them.

- M. Bachmayr and W. Dahmen, "Adaptive Low-Rank Approximations for Operator Equations:
  Accuracy Control and Computational Complexity", arXiv 1910.07052.
- R. Beutner, C.-H. L. Ong and F. Zaiser, "Guaranteed Bounds for Posterior Inference in
  Universal Probabilistic Programming", arXiv 2204.02948.
- S. Dolgov and T. Vejchodský, arXiv 1905.08572.
- M. Eigel, M. Marschall, M. Pfeffer and R. Schneider, "Adaptive stochastic Galerkin FEM for
  lognormal coefficients in hierarchical tensor representations", *Numerische Mathematik*,
  2020, DOI 10.1007/s00211-020-01123-1.
- A. I. Osinsky, "Tensor Trains Approximation Estimates in the Chebyshev Norm",
  *Computational Mathematics and Mathematical Physics* 59(2), 201-206, 2019, DOI
  10.1134/S096554251902012X.
- J. J. Rodríguez-Aldavero and others, arXiv 2407.09609.
- P. Xie and A. Alanwar, "Chebyshev Polynomial Zonotope Abstractions for Certified Reachability
  of Learning-Enabled Systems", arXiv 2611.23246.
