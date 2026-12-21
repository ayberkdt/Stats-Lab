# Monte Carlo runs

| Run | Ships | Seeds | Purpose |
| --- | --- | --- | --- |
| Linear model, all rules | 200 each | 1 for the sweep, 2 for the tables | Comparison |
| Look-ahead rule | 20 each | 2 | Comparison with the same rules on the same numbers |
| Full equations | 40 each | 7, errors of execution 11 | Check of the linear model |

- *Common random numbers.* All rules at one orbit and seed use the same draws.
- *Precision.* The standard error of the mean fuel is 0.3 to 0.7 % for 200 ships and about 1.3 % for
  40. The differences of 6 to 16 % in the comparison are far above it.
- *Holdout.* Of 7452 pairs of settings at one orbit, compared by fuel and by position error, 20 changed
  their order between the two seeds. In all but one the difference was below 8 %; the exception is a
  position error near the Moon (17 % and -1 %). No pair of the summary is among them.
- *Failures.* No run was dropped. A target-point setting that diverges near the Moon is kept in the
  result file.
- *Reproduction.* The earlier flights of ADR-0609 for "free" corrections were flown again through the
  changed program and gave the same numbers (0.757 and 1.124 m/s per year).

## Agreement with theory

The certified ceiling for the Earth-Moon L2 halo, free corrections, is 0.753. The linear model gave
0.749 ± 0.004 and the full equations 0.757 ± 0.010. A mean below the certified floor would be an
error. The lowest mean of the comparison near the Moon is 0.123 ± 0.001 against a floor of 0.117.

## Not done

Refinement of the time step (300 steps per revolution throughout), confidence intervals for the
percentiles, runs large enough for small probabilities of escape, and the distribution of the sizes
of the corrections. P99 of 200 ships rests on two ships and is a rough number.
