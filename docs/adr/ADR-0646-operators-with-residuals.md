# ADR-0646: Operators of dynamics on chosen functions, with what leaves the span

- Status: Accepted
- Date: 2026-12-24
- Builds on: ADR-0643, ADR-0645

## Context

`uq.surrogates.fit_edmd` fits a matrix to the action of a system on some functions and returns its
eigenvalues. A matrix always has eigenvalues, also when the system has none. Nothing in the result told
the two apart. The programme asks for diagnostics of spectral pollution and for error components that are
kept apart.

## Decision

1. `koopman_operator` and `generator_operator` return a `CompressedOperator`: the matrix `M` in an
   orthonormal basis of the span and a triangular matrix `S` for the part that leaves the span. For every number
   and every function of the span the residual is `(|(M - z) v|^2 + |S v|^2)^(1/2)`.
2. `modes` returns the eigenvalues of `M` with their residuals. `best_mode`, `residual_floor` and
   `least_residual` bound the smallest residual at a number and over the unit circle or the imaginary axis.
3. Three errors are separate: the finite span is the residual; the data are the standard error of the
   residual on **new** data (`check_mode`); rounding is `2^-53` times the reported dependence of the functions.
4. Forecasts and spectral densities come with bounds that use `|K| <= 1`. The assumption is stated, and
   `conservation_defect` measures it on the points.
5. `rate_bounds` turns the generator of a reversible process into bounds of the rates from both sides. It refuses
   matrices that are not symmetric, and lower bounds need a known number.
6. `metastable_sets` and `coherent_sets` return a division from a heuristic together with a bound for all
   divisions.
7. `fit_edmd` keeps its interface and gets a field `residuals`. The new package does not replace it: it has the
   dictionaries, the regularization and the prediction of states.

Functions are real. Sines and cosines span the same space as complex exponentials.

## Measurements

`python -m tools.groups_campaign --part koopman`, 200 systems (rational rotations, linear maps, pairs of oscillators,
mixing maps), each with a function that does not belong to the eigenfunctions:

- 1,198 eigenvalues had a residual below `1e-6`. All of them were eigenvalues of the system.
- 150 were held back; 148 of them were false.
- In 50 mixing maps nothing but the constant had a residual below 0.1. The smallest residual of all other
  functions was proved to be above 0.59 in every case.

`--part rates`: the bounds of `rate_bounds` contained the exact rate in all closed-form cases.

## Consequences

- A small residual is evidence for an eigenvalue. A large one is not evidence against it.
- For operators that are not normal a small residual gives a point of the pseudospectrum only. In the guide a
  false eigenvalue 0.8050 stands next to the true one 0.81.
- Data from a system with noise leave the variance of the noise in the residual. Pairs of independent
  successors would separate it; that is not done.
