# Lie groups and operators: claims and open questions

Joining two known methods is no scientific contribution. This page says what is claimed, what is not, and which questions look open. **No systematic search of the
literature was made for these questions.** The nearest methods are named from the sources in the bibliography and from general knowledge; whoever wants to
publish has to start with that search.

## 1. Claims and their evidence

| Statement | Evidence | Not claimed |
|---|---|---|
| The methods meet the targets that were fixed before the code, except for those that are named as missed | [verification.md](verification.md), reproducible with one command | that the targets were hard |
| Bounds that are called proved contain all rounding errors | derivations, comparison with 40 and more digits, negative controls | a formal verification of the program |
| Bounds and refusals hold for the random problems that were drawn | no violation in the campaigns | that no counterexample exists |
| Simpler methods are as good in many cases | [COMPARISONS.md](COMPARISONS.md) | a ranking of programs |
| New mathematics | none | the parts below are combinations whose novelty was not examined |

## 2. A fractional memory with a proved error on the imaginary axis

`memory_states` replaces `s^(-b)` by a sum of simple fractions and a constant. The error on the imaginary axis has a closed form that does not depend on the frequency, and the ends
are closed with Gauss rules for geometric series.

- **Nearest methods.** Rational approximations of fractional integrals that are fitted in a band, sums of exponentials for power laws in time, and best rational approximation.
- **Difference.** The bound is explicit before any number is fitted, and it holds in relative size at every frequency of the band. A best approximation needs fewer states;
  balanced truncation of the result reduces their number as well, with a second bound.
- **Counterexamples to look for.** Orders close to zero and one, where one end dominates; bands of less than a decade, where a fit needs three states.
- **Test.** Number of states against the best rational approximation for the same error; error of closed loops near a resonance.

## 3. How many separate failure regions are there?

`certify_regions` proves the number of regions of an event and bounds the probability of each. Methods with design points assume that they have found all of them.

- **Nearest methods.** Several design points, clustering of failed samples, interval methods for connected sets.
- **Difference.** The number is a theorem for the given formula and the given laws.
- **Limits.** Three variables. The question is whether a low-rank model with a proved error can carry the proof to ten inputs. If `|f - g| <= e`, the regions of `f <= 0` lie between those of
  `g <= -e` and `g <= e`, and equal numbers of parts at both levels settle the question.
- **Test.** Problems from the literature with a known second region that design points miss.

## 4. Tubes of lifted models as a certificate for control

The tube of `lifted_predictor` holds for all inputs within limits, and `LiftedController` plans with it. Radii are 7 to 43 times the real errors.

- **Nearest methods.** Predictive control with lifted models and robust predictive control with tubes for linear models.
- **Difference.** The error comes from the equations by verified arithmetic and not from data or an assumed constant.
- **Open.** The growth of the radius with the degree. Bounds that depend on the place, instead of one number for the whole region, could reduce it.

## 5. When does a filter on a group pay?

The comparison shows one case with a difference by a factor of two and one without any. The mechanism is known: a direction that nothing measures must not get information.

- **Open.** A number that can be computed before the filter runs and predicts the difference, for example from the brackets of the model with its outputs
  (`dynamics.control.observability`) and the covariance.
- **Test.** The campaign has 200 runs per model; the prediction would have to order twenty models correctly.

## 6. Topology of a sample with a confidence

`count_modes` gives a lower bound for the number of modes that holds for every law. It is careful: for normal samples it finds a false second mode in no case out of 200 at the level 5 %.

- **Open.** The loss of power. Two groups four deviations apart are found in 40 of 50 samples of 100 values by the test and in none by the band.
- **Nearest methods.** The dip statistic, bands from the inequality of Dvoretzky, Kiefer and Wolfowitz, strings within a band.

## 7. How a result would be judged

1. The question and the nearest methods are fixed before a new experiment, after a search of the literature.
2. The problems include some on which the nearest method is expected to win.
3. Failures are counted and shown.
4. A second person can repeat the numbers with one command.
