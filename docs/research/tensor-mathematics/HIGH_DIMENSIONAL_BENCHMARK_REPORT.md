# Benchmark report: problems with many uncertain inputs

Four comparisons, and the targets that were fixed before the work began. The problems were
chosen so that some of them suit low ranks and others do not. The tables are written by
`benchmarks/tensor_report.py` from the stored results, so that no number is copied by hand.

One computer with two cores, one thread per run, Python 3.13 and NumPy 2.5. Times are
indicative; the number of runs of a model does not depend on the computer.

## 1. Targets

The targets are in the [audit](README.md), section 4. `benchmarks/tensor_targets.py` measures
them.

<!-- table: targets -->
| Class of problem | Target | Measured |
|---|---|---|
| Truncation | met | 2,000 tables: reported and true error differ by 1e-14 at most; 681 tolerances broken by a rank limit, 0 of them without a report |
| Operator algebra | met | 1,000 cases: largest difference 1e-14, 0 broken bounds of the norm |
| Solvers: honesty | met | 1,000 systems, 0 false claims |
| Solvers: accuracy | met | 3 to 20 indices: error at most 7e-15 |
| Solvers: time | met | 0.5 s with NumPy, 7 s in plain Python |
| Inverse of Kronecker sums | met | 400 cases, 0 broken bounds; 52 terms |
| Completion | met | 100 of 100 tables found, 0 false claims; with too few entries 0 false claims in 200 cases |
| Low-rank dynamics | **missed** | orders 1.00 to 1.00 and 2.00 to 2.02; the error changes by a factor of three or more in 10 of 24 cases, by 5.1 at most |
| Derivatives | met | 200 cases: largest difference 7e-11 |
| Densities | met | evidence within 6e-5, quantiles within 2e-5 deviations; intervals cover 95.8 % and 95.2 % |
| Elliptic equations | met | 20 cases, the bound is 3 to 13 times the error where this is known |
| Fokker-Planck | met | densities within 9e-9 of `DiffusionGrid`; moments within 0.7 %; mass within 7e-16 |
| Hamilton-Jacobi-Bellman | met | one to six states: value within 5e-14 |
| Tensor calculus | met | curvatures within 3e-15; 0 broken identities in fractions |
<!-- end -->

**The missed target.** The error of the method with fixed ranks should change by less than a
factor of three when the smallest singular value falls from `1e-2` to `1e-12`. The orders of
convergence are as expected. In eight of 24 cases the error falls by a factor of three to five,
because a problem with a smaller last singular value is easier to describe with fixed ranks.
In two cases it grows, from `5e-10` to `2e-9`. Small singular values do not harm the method,
which was the reason for the target; but the target says "changes", and so it is missed.

In the first run completion missed its target as well: 89 of 100 tables were found, and one
of the claims was false. The method was corrected (ADR-0630), and the table shows the second
run.

## 2. Benchmark A: propagation of uncertainty

`benchmarks/tensor_uncertainty.py`. Errors of mean, standard deviation and quantile are in
units of the exact standard deviation. The event has a probability near 0.01; its error is
relative. The column of the first indices of Sobol shows the largest error over all inputs.
Random methods were repeated, and the table shows the root of the mean square of the errors.
References come from closed forms or from ten million points (four million for the network)
and are not perfect: the reference of the mean of the network is known to 8e-3 % of the
standard deviation, which is the error that the table shows for the best methods.

### Weight of a wing, ten inputs

A sum of two products. Its rank is two.

<!-- table: wing -->
| Method | Runs | Mean | Deviation | 99 % quantile | Event | First indices | Time [s] | Memory [MB] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Monte Carlo | 256 | 4.2 % | 5.6 % | 25 % | 66 % | 23 % | < 0.1 | – |
| Monte Carlo | 4,096 | 1.1 % | 1.3 % | 6.2 % | 15 % | 5.8 % | < 0.1 | 6 |
| Monte Carlo | 65,536 | 0.3 % | 0.2 % | 1.6 % | 3.5 % | 1.3 % | 1.3 | – |
| Scrambled Sobol points | 256 | 0.3 % | 1.0 % | 14 % | 43 % | 32 % | < 0.1 | – |
| Scrambled Sobol points | 4,096 | 0.02 % | 0.01 % | 4.4 % | 14 % | 2.2 % | < 0.1 | 6 |
| Scrambled Sobol points | 65,536 | 6e-4 % | 8e-4 % | 1.0 % | 3.0 % | 0.06 % | 1.5 | – |
| Sparse polynomial chaos | 100 | 0.1 % | 0.3 % | 1.3 % | 3.1 % | 0.3 % | 0.6 | – |
| Sparse polynomial chaos | 200 | 8e-3 % | 0.1 % | 1.3 % | 3.0 % | 0.09 % | 2.8 | – |
| Sparse polynomial chaos | 400 | 0.01 % | 0.03 % | 0.2 % | 0.5 % | 0.03 % | 13 | 94 |
| Sparse polynomial chaos | 800 | 2e-3 % | 3e-3 % | 0.04 % | 0.1 % | 4e-3 % | 55 | – |
| Smolyak grid | 21 | 0.03 % | 1.6 % | – | – | – | < 0.1 | – |
| Smolyak grid | 221 | 9e-4 % | 0.05 % | – | – | – | < 0.1 | – |
| Smolyak grid | 1,581 | 3e-5 % | 2e-3 % | – | – | – | < 0.1 | < 1 |
| Smolyak grid | 8,761 | 1e-6 % | 7e-5 % | – | – | – | < 0.1 | – |
| Gaussian process | 60 | 0.2 % | 0.6 % | 2.3 % | 5.6 % | – | 0.8 | – |
| Gaussian process | 120 | 0.06 % | 0.1 % | 0.3 % | 0.7 % | – | 1.8 | 5 |
| Gaussian process | 240 | 0.02 % | 7e-3 % | 0.2 % | 0.7 % | – | 12 | – |
| Function train, tolerance 0.1 | 567 | 1.3 % | 0.5 % | 0.3 % | 0.9 % | 0.3 % | < 0.1 | – |
| Function train, tolerance 0.01 | 1,038 | 1.0 % | 0.3 % | 0.3 % | 0.8 % | 0.2 % | < 0.1 | – |
| Function train, tolerance 0.001 | 6,248 | 4e-7 % | 9e-8 % | 3e-4 % | 0 % | 4e-8 % | 0.1 | 1 |
| Function train, tolerance 0.0001 | 6,120 | 4e-7 % | 9e-8 % | 3e-4 % | 0 % | 4e-8 % | < 0.1 | – |
| Function train, tolerance 1e-06 | 1,359 | 4e-7 % | 9e-8 % | 3e-4 % | 0 % | 4e-8 % | < 0.1 | – |
| Proved bounds of a formula, tolerance 0.01 | 0 | 7e-4 % | 4e-4 % | – | – | 8e-4 % | 0.6 | – |
| Proved bounds of a formula, tolerance 0.0001 | 0 | 5e-6 % | 3e-6 % | – | – | 2e-6 % | 0.6 | < 1 |
| Proved bounds of a formula, tolerance 1e-06 | 0 | 4e-7 % | 8e-8 % | – | – | 5e-8 % | 0.8 | – |
<!-- end -->

### Heat through a wall of ten layers, twenty inputs

The inverse of a sum. The ranks are small, because the sum of the resistances is all that
one half of the variables has to know about the other half.

<!-- table: wall -->
| Method | Runs | Mean | Deviation | 99 % quantile | Event | First indices | Time [s] | Memory [MB] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Monte Carlo | 256 | 4.5 % | 5.0 % | 23 % | 84 % | – | < 0.1 | – |
| Monte Carlo | 4,096 | 1.6 % | 0.7 % | 5.5 % | 12 % | 6.6 % | 0.1 | 9 |
| Monte Carlo | 65,536 | 0.3 % | 0.2 % | 1.2 % | 3.3 % | 1.4 % | 2.5 | – |
| Scrambled Sobol points | 256 | 0.3 % | 1.5 % | 19 % | 61 % | – | < 0.1 | – |
| Scrambled Sobol points | 4,096 | 0.03 % | 0.03 % | 2.7 % | 8.3 % | 3.1 % | 0.1 | 9 |
| Scrambled Sobol points | 65,536 | 8e-4 % | 2e-3 % | 1.3 % | 3.4 % | 0.3 % | 1.9 | – |
| Sparse polynomial chaos | 150 | 0.6 % | 2.8 % | 28 % | 66 % | 0.7 % | 0.6 | – |
| Sparse polynomial chaos | 300 | 0.1 % | 0.3 % | 5.4 % | 15 % | 0.3 % | 1.7 | 9 |
| Sparse polynomial chaos | 600 | 0.08 % | 0.1 % | 0.8 % | 2.3 % | 0.1 % | 6.0 | – |
| Gaussian process | 60 | 0.3 % | 1.2 % | 3.9 % | 11 % | – | 1.2 | – |
| Gaussian process | 120 | 0.6 % | 0.4 % | 3.9 % | 11 % | – | 7.0 | 7 |
| Gaussian process | 240 | 0.4 % | 0.5 % | 2.3 % | 6.3 % | – | 63 | – |
| Function train, tolerance 0.1 | 644 | 17 % | 8.8 % | 6.8 % | 20 % | 4.5 % | 0.2 | – |
| Function train, tolerance 0.01 | 7,056 | 0.05 % | 0.07 % | 0.1 % | 0.3 % | 0.06 % | 0.5 | – |
| Function train, tolerance 0.001 | 11,151 | 0.2 % | 0.2 % | 0.09 % | 0.2 % | 0.07 % | 0.7 | 3 |
| Function train, tolerance 0.0001 | 15,538 | 3e-3 % | 1e-3 % | 2e-3 % | 0.02 % | 5e-4 % | 0.4 | – |
| Function train, tolerance 1e-06 | 29,145 | 4e-5 % | 7e-5 % | 8e-4 % | 0.02 % | 2e-5 % | 0.8 | – |
| Proved bounds of a formula, tolerance 0.01 | 0 | 2e-3 % | 2e-3 % | – | – | 0.04 % | 2.0 | – |
| Proved bounds of a formula, tolerance 0.0001 | 0 | 6e-6 % | 5e-5 % | – | – | 1e-5 % | 6.4 | 195 |
| Proved bounds of a formula, tolerance 1e-06 | 0 | 1e-6 % | 2e-7 % | – | – | 2e-7 % | 73 | – |
<!-- end -->

### Resistance of a network, 24 inputs

Every conductor interacts with every other one. The formula is a linear system.

<!-- table: network -->
| Method | Runs | Mean | Deviation | 99 % quantile | Event | First indices | Time [s] | Memory [MB] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Monte Carlo | 256 | 3.8 % | 4.4 % | 26 % | 59 % | – | < 0.1 | – |
| Monte Carlo | 4,096 | 1.6 % | 0.9 % | 6.0 % | 15 % | 7.3 % | 1.3 | 12 |
| Monte Carlo | 65,536 | 0.4 % | 0.3 % | 1.8 % | 3.5 % | 1.7 % | 21 | – |
| Scrambled Sobol points | 256 | 0.4 % | 1.0 % | 22 % | 50 % | – | < 0.1 | – |
| Scrambled Sobol points | 4,096 | 0.02 % | 0.1 % | 3.7 % | 7.7 % | 5.2 % | 1.3 | 12 |
| Scrambled Sobol points | 65,536 | 7e-3 % | 4e-3 % | 0.6 % | 1.3 % | 0.4 % | 35 | – |
| Sparse polynomial chaos | 150 | 1.1 % | 3.7 % | 16 % | 32 % | 3.4 % | 0.2 | – |
| Sparse polynomial chaos | 300 | 0.09 % | 1.5 % | 10 % | 21 % | 0.9 % | 0.7 | 12 |
| Sparse polynomial chaos | 600 | 0.2 % | 1.2 % | 10 % | 22 % | 0.5 % | 2.4 | – |
| Gaussian process | 60 | 4.5 % | 2.8 % | 15 % | 30 % | – | 2.1 | – |
| Gaussian process | 120 | 2.1 % | 2.0 % | 18 % | 36 % | – | 8.3 | 8 |
| Gaussian process | 240 | 0.6 % | 1.2 % | 11 % | 21 % | – | 30 | – |
| Function train, tolerance 0.1 | 768 | 2.1 % | 11 % | 22 % | 38 % | 11 % | 0.3 | – |
| Function train, tolerance 0.01 | 324,563 | 0.4 % | 0.1 % | 0.2 % | 0.5 % | 0.2 % | 50 | 121 |
| Function train, tolerance 0.001 | 890,183 | 0.07 % | 0.03 % | 0.05 % | 0.1 % | 0.2 % | 135 | – |
| Bounds from an equation, tolerance 0.1 | 0 | 9e-3 % | 0.02 % | 0.6 % | 1.8 % | 0.2 % | 14 | – |
| Bounds from an equation, tolerance 0.03 | 0 | 9e-3 % | 0.02 % | 0.7 % | 1.7 % | 0.5 % | 16 | 351 |
| Bounds from an equation, tolerance 0.01 | 0 | 8e-3 % | 0.01 % | 0.5 % | 1.2 % | 0.1 % | 64 | – |
<!-- end -->

### What the rank alone does

A family of functions that are equally smooth and differ in the rank only: sums of waves in
random directions of twelve variables. The first table shows the smallest number of runs with
an error of the standard deviation below 1 %, and the time that they take. Points were tried
in powers of two from 128 to 65,536, the other methods with the budgets of the tables above.
For the proofs the bound of the error counts.

<!-- table: runs-for-the-deviation -->
| Method | rank 2 | rank 4 | rank 8 | rank 16 | rank 32 |
|---|---:|---:|---:|---:|---:|
| Monte Carlo | 4,096 (0.1 s) | 8,192 (0.2 s) | 8,192 (0.4 s) | 8,192 (0.4 s) | 4,096 (0.3 s) |
| Scrambled Sobol points | 1,024 (< 0.1 s) | 2,048 (0.1 s) | 2,048 (0.1 s) | 2,048 (< 0.1 s) | 1,024 (0.1 s) |
| Sparse polynomial chaos | not reached: 4.7 % | not reached: 1.2 % | not reached: 3.8 % | not reached: 1.7 % | not reached: 3.8 % |
| Gaussian process | 240 (6.9 s) | not reached: 3.2 % | not reached: 3.1 % | not reached: 5.5 % | not reached: 2.4 % |
| Function train | 1,550 (0.1 s) | 3,522 (0.2 s) | 9,562 (0.4 s) | 30,696 (2.3 s) | 130,206 (5.8 s) |
| Proved bounds of a formula | 0 (1.2 s) | 0 (2.0 s) | 0 (3.1 s) | 0 (4.3 s) | 0 (23 s) |
<!-- end -->

The same for an error below 10 % of a probability near 0.01:

<!-- table: runs-for-the-event -->
| Method | rank 2 | rank 4 | rank 8 | rank 16 | rank 32 |
|---|---:|---:|---:|---:|---:|
| Monte Carlo | 8,192 (0.2 s) | 8,192 (0.2 s) | 8,192 (0.4 s) | 8,192 (0.4 s) | 16,384 (1.4 s) |
| Scrambled Sobol points | 8,192 (0.3 s) | 16,384 (0.9 s) | 4,096 (0.3 s) | 4,096 (0.2 s) | 4,096 (0.4 s) |
| Sparse polynomial chaos | not reached: 68 % | not reached: 23 % | not reached: 28 % | not reached: 16 % | 800 (53 s) |
| Gaussian process | not reached: 109 % | not reached: 18 % | 240 (7.2 s) | 120 (1.0 s) | 240 (8.4 s) |
| Function train | 1,550 (0.1 s) | 3,522 (0.2 s) | 9,562 (0.4 s) | 30,696 (2.3 s) | 130,206 (5.8 s) |
<!-- end -->

The runs of a function train grow with the square of the rank, from 1,550 at the rank 2 to
130,000 at the rank 32. The other methods do not notice the rank. For one per cent Sobol points
are cheaper at every rank: one or two thousand runs are enough. For the event, which needs more
points, the train is cheaper up to the rank 4.

A train has to find the whole function before it can say anything about it. After that it is
right to eight digits or more, while the error of 65,536 Sobol points is between `4e-4` and
`9e-4`. So a train pays if many digits are wanted, if many statistics are derived from one fit,
or if the function itself is needed at many points, and only as long as the rank is small.

Sparse chaos and Gaussian processes do badly on this family. A wave in a random direction has
many terms of high degree, and 800 or 240 runs are not enough to find them.

### Bounds of the error instead of estimates

The columns "Mean" and "Deviation" show the bounds of the error in units of the standard
deviation, for the tolerance with the smallest ones. "Event" is the interval for a probability of
0.01. "Moments" is the number of moments of the values that the limits of ranks and memory
allowed. The bounds for formulas are proved with all rounding errors; those for the network
follow from the residual of its equation, with an allowance for rounding errors.

<!-- table: proofs -->
| Problem | Rank | Mean | Deviation | Event, 0.01 | Moments | Time [s] | Time of the event [s] |
|---|---:|---:|---:|---:|---:|---:|---:|
| Weight of a wing, 10 inputs | 10 | 2e-5 % | 2e-5 % | 2e-3 to 0.03 | 16 | 0.8 | 0.9 |
| Heat flow through ten layers, 20 inputs | 96 | 6e-4 % | 1e-3 % | 3e-4 to 0.03 | 16 | 73 | 7.2 |
| Grid of conductors, 24 inputs | 47 | 3e-3 % | 3.2 % | 0 to 0.17 | 2 | 64 | 33 |
| 1 waves in 12 variables | 32 | 1e-5 % | 2e-5 % | 0 to 0.02 | 16 | 4.9 | 0.9 |
| 2 waves in 12 variables | 55 | 2e-5 % | 3e-5 % | 0 to 0.03 | 14 | 6.8 | 10 |
| 4 waves in 12 variables | 96 | 3e-5 % | 5e-5 % | 0 to 0.07 | 6 | 12 | 32 |
| 8 waves in 12 variables | 96 | 0.03 % | 0.04 % | 0 to 0.09 | 4 | 11 | 3.3 |
| 16 waves in 12 variables | 96 | 0.6 % | 0.7 % | 0 to 0.15 | 2 | 23 | 1.0 |
<!-- end -->

Mean value and deviation are proved to many digits for the wing, the wall and the waves up to
the rank 8, without a single run of a model. For the ranks 16 and 32 the limit of 96 ranks was
reached. The results say that they have not converged, and their bounds of 0.03 % and 0.6 % hold
all the same. For the network the mean is known to 3e-3 % and the deviation to 3 %.

The intervals for the event are wide. With sixteen moments a probability of 0.01 cannot be told
from 0.002 or from 0.027 for the wing. Functions with many ranks leave a few moments only, and
the interval goes from zero to 0.07 or more. 20,000 random points say much more, with a
confidence instead of a proof. Whoever needs a sharp proof for a rare event finds it here only
for functions with very small ranks.

## 3. Benchmark B: errors of a flight to the Moon

`benchmarks/tensor_orbit.py`. A spacecraft leaves the region of the libration point L1 in the
circular restricted three-body problem. Nine numbers are uncertain: position, velocity, size
and direction of a manoeuvre. The quantity is the radius of the periselene; below 1,937 km the
flight is lost. The reference are four million flights with the same integrator. Errors as in
section 2; "Single points" is the root of the mean square of the error at random points.

### Small errors

<!-- table: flight-mild -->
| Method | Runs | Mean | Deviation | 1 % quantile | Probability of loss | Single points | Time [s] |
|---|---:|---:|---:|---:|---:|---:|---:|
| Linear covariance | 1 | 4.5 % | 0.03 % | 26 % | 104 % | 8.0 % | 0.5 |
| Flow of second degree | 1 | 0.03 % | 0.3 % | 0.7 % | 2.7 % | 0.3 % | 1.5 |
| Sparse polynomial chaos | 200 | 5e-3 % | 0.02 % | 0.08 % | 0.06 % | 0.1 % | 2.1 |
| Sparse polynomial chaos | 400 | 1e-3 % | 9e-4 % | 0.02 % | 0.08 % | 0.03 % | 9.9 |
| Sparse polynomial chaos | 800 | 1e-4 % | 3e-4 % | 3e-3 % | 0.04 % | 3e-3 % | 55 |
| Function train, tolerance 0.1 | 506 | 38 % | 13 % | 66 % | 96 % | 41 % | 0.9 |
| Function train, tolerance 0.03 | 4,476 | 1.4 % | 0.04 % | 0.9 % | 3.1 % | 1.4 % | 7.5 |
| Function train, tolerance 0.01 | 1,857 | 0.7 % | 0.2 % | 0.2 % | 0.8 % | 1.2 % | 3.1 |
| Function train, tolerance 0.003 | 8,467 | 0.05 % | 0.03 % | 0.1 % | 0.4 % | 0.06 % | 15 |
| Monte Carlo | 1,000 | 3.1 % | 1.1 % | 5.2 % | 22 % | – | 2.0 |
| Monte Carlo | 4,000 | 1.4 % | 1.3 % | 4.5 % | 15 % | – | 7.9 |
| Monte Carlo | 16,000 | 0.8 % | 0.4 % | 1.6 % | 7.1 % | – | 36 |
| Scrambled Sobol points | 1,024 | 0.2 % | 0.2 % | 4.9 % | 23 % | – | 2.6 |
| Scrambled Sobol points | 4,096 | 0.08 % | 0.03 % | 2.3 % | 7.0 % | – | 9.9 |
| Scrambled Sobol points | 16,384 | 0.1 % | 7e-3 % | 1.3 % | 6.1 % | – | 32 |
<!-- end -->

### Large errors on a sensitive flight

<!-- table: flight-strong -->
| Method | Runs | Mean | Deviation | 1 % quantile | Probability of loss | Single points | Time [s] |
|---|---:|---:|---:|---:|---:|---:|---:|
| Linear covariance | 1 | 19 % | 19 % | 160 % | 128 % | 38 % | 0.5 |
| Flow of second degree | 1 | 13 % | 28 % | 6.0 % | 3.9 % | 38 % | 1.6 |
| Sparse polynomial chaos | 200 | 0.5 % | 0.6 % | 21 % | 18 % | 10 % | 1.7 |
| Sparse polynomial chaos | 400 | 0.2 % | 0.4 % | 4.0 % | 16 % | 7.1 % | 6.0 |
| Sparse polynomial chaos | 800 | 0.1 % | 0.5 % | 1.1 % | 8.6 % | 5.8 % | 17 |
| Function train, tolerance 0.1 | 12,964 | 0.8 % | 0.8 % | 1.2 % | 2.4 % | 2.7 % | 25 |
| Function train, tolerance 0.03 | 22,548 | 0.02 % | 0.1 % | 0.1 % | 1.7 % | 0.8 % | 40 |
| Function train, tolerance 0.01 | 34,230 | 0.02 % | 0.04 % | 0.2 % | 1.0 % | 0.8 % | 64 |
| Function train, tolerance 0.003 | 23,524 | 0.02 % | 0.04 % | 0.2 % | 1.5 % | 0.8 % | 41 |
| Monte Carlo | 1,000 | 1.8 % | 2.3 % | 0.2 % | 9.0 % | – | 1.9 |
| Monte Carlo | 4,000 | 2.0 % | 1.3 % | 0.2 % | 4.4 % | – | 7.2 |
| Monte Carlo | 16,000 | 0.7 % | 0.5 % | 0.08 % | 1.4 % | – | 36 |
| Scrambled Sobol points | 1,024 | 0.2 % | 0.2 % | 0.3 % | 4.2 % | – | 2.2 |
| Scrambled Sobol points | 4,096 | 0.09 % | 0.06 % | 0.1 % | 1.5 % | – | 9.1 |
| Scrambled Sobol points | 16,384 | 0.07 % | 0.04 % | 0.08 % | 0.6 % | – | 43 |
<!-- end -->

- The linear covariance doubles the probability of the loss in the first case, and in the
  second it is 0.20 instead of 0.087.
- The flow of second degree, from one evaluation with truncated series, is a good method for
  small errors: 3 % of the probability in 1.5 s. For large errors its deviation is 28 % wrong.
- For small errors sparse chaos is the best method by far. 200 flights give every number within
  0.1 %.
- For the sensitive flight quasi-random points are the best choice: 4,096 flights give the
  probability within 1.5 %. Chaos with 800 flights misses it by 9 %.
- Function trains win in neither case. The radius has ranks of 7 to 26, and thousands of flights
  are needed to find them. With the tolerance 0.1 the first fit reported convergence with an error
  of 41 % of the deviation. The tolerance refers to the largest value, not to the deviation, and
  the test at random entries was passed.
- The steps of the integration cause an error of 6 km at most in the first case and of 0.1 km in
  the second, for deviations of 572 and 3,379 km. All methods share it.

Not compared here are verified reachable sets and invariant manifolds. Both exist in the
library (ADR-0619, ADR-0620), and neither uses trains.

## 4. Benchmark C: optimal feedback

`benchmarks/tensor_control.py`. All methods have the same dynamics, the same cost, the same
starts and no limits of the control. Costs of closed loops are compared with optimized
trajectories, which are computed apart from the methods, or with the best closed loop if there
is noise. The linear regulator uses the equations at rest.

<!-- table: feedback -->
| System, method | Mean cost above the best | Largest | Rank | Residual | Starts that left the box | Converged | Time [s] |
|---|---:|---:|---:|---:|---:|---:|---:|
| Oscillator of van der Pol, linear | 3.75 % | 12.56 % | – | – | 0 | yes | < 0.1 |
| Oscillator of van der Pol, grid 41 | 38.50 % | 237.52 % | – | – | 0 | yes | 13 |
| Oscillator of van der Pol, grid 61 | 21.10 % | 138.96 % | – | – | 0 | yes | 51 |
| Oscillator of van der Pol, train 2 | 0.67 % | 2.86 % | 3 | 0.73 | 0 | yes | < 0.1 |
| Oscillator of van der Pol, train 4 | 0.00 % | 0.01 % | 5 | 0.16 | 0 | yes | 0.1 |
| Oscillator of van der Pol, train 8 | 0.00 % | 0.00 % | 9 | 2e-3 | 0 | yes | 0.2 |
| Oscillator of van der Pol, train 12 | 0.00 % | 0.00 % | 13 | 2e-4 | 0 | yes | 0.6 |
| Oscillator of van der Pol with noise, linear | 3.62 % | 8.54 % | – | – | 0 | yes | < 0.1 |
| Oscillator of van der Pol with noise, grid 41 | 0.56 % | 1.36 % | – | – | 2 | yes | 9.9 |
| Oscillator of van der Pol with noise, grid 61 | 0.27 % | 0.74 % | – | – | 1 | yes | 35 |
| Oscillator of van der Pol with noise, train 4 | 0.04 % | 0.30 % | 5 | 0.17 | 2 | yes | 0.1 |
| Oscillator of van der Pol with noise, train 8 | 0.00 % | 0.00 % | 9 | 3e-3 | 1 | yes | 0.3 |
| Two masses in double wells, linear | 1.52 % | 4.75 % | – | – | 0 | yes | < 0.1 |
| Two masses in double wells, train 2 | 3.62 % | 9.27 % | 4 | 0.23 | 0 | yes | 0.3 |
| Two masses in double wells, train 4 | 0.02 % | 0.04 % | 25 | 0.02 | 0 | yes | 1.4 |
| Two masses in double wells, train 6 | 0.00 % | 0.00 % | 47 | 1e-3 | 0 | yes | 18 |
| Two masses in double wells, train 4, larger box | 33,887 times | 163,742 times | 25 | 58,972 | 12 | **no** | 8.4 |
| Three masses in double wells, linear | 2.16 % | 6.21 % | – | – | 0 | yes | < 0.1 |
| Three masses in double wells, train 2 | 2.95 % | 8.34 % | 5 | 0.18 | 0 | yes | 0.6 |
| Three masses in double wells, train 3 | 0.92 % | 1.84 % | 63 | 0.09 | 0 | yes | 46 |
<!-- end -->

- Two states: the polynomial of degree four is as good as the optimized trajectories and takes a
  tenth of a second. The linear regulator costs 4 % more.
- The solution on a grid is much worse without noise. It chooses among 81 values of the control,
  its equation needs a little noise, and it ends in the cell at the origin. Its closed loop
  does not settle at rest. In exchange it needs neither a smooth value function nor a start that
  stabilizes, and with noise it is within 0.6 %.
- Four states: the degree four is 0.02 % above the best cost, the linear regulator 1.5 %. **The
  degree two is worse than the linear regulator**, although both are polynomials of degree two:
  one is right at rest, the other one is a compromise over the whole box.
- Six states: the degree three saves one percentage point against the linear regulator and
  takes 46 s. The degree four has 15,625 unknowns with full ranks and was not tried.
- The ranks are the largest ones that the tables allow. Nothing is gained by the train format in
  these examples; it is the policy iteration with polynomials that works.
- **In a box that is 1.5 times larger the iteration for four states fails.** The values do not
  settle, `converged` is false, and the law of the last step is useless. The polynomial cannot
  follow the value function there, and policy iteration has no guarantee then.

Limits of the control, constraints on the states and barrier functions are not part of the
comparison, because the method with trains does not have them. Covariance steering solves
another problem: a given covariance at a given time.

## 5. Benchmark D: an inverse problem

`benchmarks/tensor_inverse.py`. A wall with four layers of unknown conductivity and a few noisy
temperatures. Twenty cases are compared with a grid of 57 points per parameter. Errors of means
and quantiles are in posterior standard deviations, that of the covariance is relative. The
coverage of 90 % intervals comes from 100 repetitions with random truths, once with the right
model and once with one that ignores a contact resistance.

<!-- table: posteriors -->
| Method | Runs | Means | Covariance | Quantiles | Log evidence | Coverage | Coverage, wrong model | Time [s] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Normal approximation | 9 | 0.12 | 0.04 | 0.20 | 0.02 | 88 % | 72 % | < 0.1 |
| Adaptive Metropolis | 20,004 | 0.05 | 0.07 | 0.12 | – | 89 % | 72 % | 0.2 |
| Tempered sequential Monte Carlo | 29,750 | 0.19 | 0.23 | 0.35 | 0.32 | 89 % | 72 % | 0.5 |
| Tensor train with weights | 86,270 | 0.03 | 0.06 | 0.09 | 4e-4 | 89 % | 73 % | 5.9 |
<!-- end -->

The train is the most accurate method for means and quantiles, and the logarithm of its evidence
is right to `4e-4`. It pays with 86,000 runs of the model. For a model that takes a second the normal
approximation with nine runs is the sensible choice, and its means are within an eighth of a
deviation. Four chains with 20,000 runs are in between and give no evidence.

All methods are calibrated: 88 % to 89 % of the intervals contain the truth, and with 400
intervals the difference to 90 % is chance. With a wrong model all of them fall to 72 or 73 %.
**No accuracy of the posterior repairs a wrong model.**

## 6. When is a tensor train worth it?

| Question | Answer from these comparisons |
|---|---|
| Few runs, a smooth model, some inputs dominate | sparse chaos or a Gaussian process; 200 runs were often enough |
| A mean value and a deviation of a very smooth model | a Smolyak grid with some hundred runs |
| One per cent accuracy, large or unknown ranks | scrambled Sobol points |
| Many digits, small ranks, thousands of runs possible | a function train |
| A formula, and mean values with a proof | `certify_response` |
| A linear system with many uncertain parts | `solve_parametric_system` |
| A sharp probability with a proof | open; the bounds from moments are wide |

A train is a tool for special structure. Where the structure is there it reaches an accuracy that
no other method in this comparison has. Where it is not there it is the most expensive one. The
ranks say which case it is, and they are known only after a fit.

## 7. How to repeat the runs

```text
python benchmarks/tensor_targets.py
python benchmarks/tensor_uncertainty.py
python benchmarks/tensor_uncertainty.py --memory
python benchmarks/tensor_orbit.py
python benchmarks/tensor_control.py
python benchmarks/tensor_inverse.py
python benchmarks/tensor_evidence.py
python benchmarks/tensor_report.py
```

The runs take some hours. `tensor_evidence.py` belongs to the
[research opportunities](RESEARCH_OPPORTUNITIES.md), section 5. The results are in `benchmarks/results/tensor_*.json`. Peak memory
was measured in a run of its own with `tracemalloc`, for the middle budget of every method.
