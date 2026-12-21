# Least fuel for a given accuracy of all six coordinates

Programs `benchmarks/station_keeping_frontier.py` (floor and rule) and
`benchmarks/station_keeping_accuracy_table.py` (tables). Records `benchmarks/results/station_keeping_accuracy_L2.json`,
`..._L1.json` and `..._near.json`. Linear motion about the orbit, restricted three-body problem, fixes every hour (1 km, 1 cm/s per axis), random
acceleration 1e-7 m/s², exact engine, no smallest impulse, one possible correction at each fix.

## Result

![Bounds of the fuel against the accuracy](figures/accuracy_bounds.png)

*Fuel against the RMS position error, with the error of the navigation included. Grey: below the lower bound for
corrections at any fix. Black: a trained rule under the same conditions. The other two lines have one chance per day, 1 mm/s smallest
impulse and errors of the engine, so the same bound holds for them but is not meant to be tight.*

Fuel in m/s per year.

**Earth-Moon L2 halo**

| RMS, km | Lower bound | from the price `α` | Trained rule | LQ | Gap |
| --- | --- | --- | --- | --- | --- |
| 0.5 | 1.513 | 5.0 | 1.684 | 1.965 | 11 % |
| 1 | 0.870 | 0.15 | 0.968 | 1.160 | 11 % |
| 2 | 0.747 | growing mode | 0.814 | 0.988 | 9 % |
| 3 | 0.747 | growing mode | 0.786 | below 3 km only | 5 % |
| 5 | 0.747 | growing mode | 0.770 | below 3 km only | 3 % |
| 10 | 0.747 | growing mode | 0.769 | below 3 km only | 3 % |

**Earth-Moon L1 halo**

| RMS, km | Lower bound | from the price `α` | Trained rule | LQ | Gap |
| --- | --- | --- | --- | --- | --- |
| 0.5 | 1.637 | 5.0 | 1.827 | 2.170 | 12 % |
| 1 | 1.113 | 0.1 | 1.226 | 1.492 | 10 % |
| 2 | 1.101 | growing mode | 1.145 | 1.383 | 4 % |
| 3 | 1.101 | growing mode | 1.131 | below 3 km only | 3 % |
| 5 | 1.101 | growing mode | 1.121 | below 3 km only | 2 % |
| 10 | 1.101 | growing mode | 1.121 | below 3 km only | 2 % |

The lower bound uses 99 % confidence for all prices together. "Trained rule" is the lower convex hull of the flown rules
(standard error below 0.002). "LQ" is the best linear quadratic rule with corrections at every fix, from exact covariances. The table of
target point and predictive rules, with one chance per day, is in
[FAIR_BASELINE_COMPARISON.md](FAIR_BASELINE_COMPARISON.md).

The gap is 3 % (L2) and 2 % (L1) at 10 km, 5 % (L2) and 3 % (L1) at 3 km, 11 % (L2) and 10 % (L1) at 1 km and 11 % (L2) and 12 % (L1) at 0.5 km.

## The theorem

After fix `k` the estimate is `x_k`. The rule makes `u_k`, `y_k = x_k + (0, u_k)`, and `x_(k+1) = A_k y_k + e_k`. The innovation `e_k`
has mean zero and is independent of the past. `r_k` is the position part of `y_k`. The error of the estimate has the mean square
`ν` per hour, independent of the rule, so the RMS error `ε` of the true position satisfies `ε² = ν + mean of E|r_k|²`.

**Theorem 11 (dual floor).** Let `p_k` be any process that knows only the past, with a velocity part of size at most one,
and let `p_k = A_k' b_k + (q_k, 0)`, where `b_k` is the conditional mean of `p_(k+1)`. Let `α > 0`. Then for *every* rule

    Σ (E|u_k| + α E|r_k|²) >= Σ (E<p_(k+1), e_k> - E|q_k|² / (4α)) + E<p_0, x_0> - E<p_n, x_n>.

*Proof.* `<p_k, y_k> - <p_k, x_k> = <p_k, (0, u_k)> >= -|u_k|`, and `<q, r> <= α|r|² + |q|²/(4α)`. Take the mean, use that `e_k` is
independent of the past and that `b_k` is the conditional mean, and sum. ∎ Lean: `dual_step` and `dual_floor`, with the conditional mean as a hypothesis.

**What follows for a mission.** Let `ρ(α)` be the long-run mean of the bracket. If `E|p_n|²` stays bounded and `E|x_n|² / n² -> 0`, the last term
divided by `n` vanishes by the Cauchy-Schwarz inequality, so every rule with the RMS error `ε` or less needs at least

    J >= ρ(α) - α (ε² - ν)     for every α > 0.

- *Class.* A rule that keeps the RMS error over a long time has `E|r|²` bounded in the mean. A rule with `E|x_n|²` growing as fast as `n²` or faster is
  excluded. It is no station keeping, but the exclusion is an assumption.
- *Averages.* `J` and `ε²` are means over time *and* ships. A bound for each ship is not claimed.
- *Limits of the engine.* Rarer chances, a smallest impulse and errors of the engine with mean zero only restrict or hurt the rule. The floor stays valid.
- **No sums.** The floor of the growing mode is not added to a floor of the other coordinates. The two enter as a maximum. A sum would count the same correction twice.

## How the floor is made

`p` is a Markov process. Its start is the gradient of the value function of a quadratic problem; its coefficients, two
tables per hour and a small network, are trained by gradient ascent on `ρ(α)`. Whatever the training
returns, the conditions hold **on every path by construction**: `q` brings the velocity part of `b` back to a ball of radius
0.995, and an innovation of `p` is shortened by a factor that is the same for `e` and `-e`, so its conditional mean stays zero. The
largest velocity part seen in the final runs was 0.9995.

Only `ρ(α)` itself comes from simulation: 4000 processes with new random numbers, the first quarter of 24
revolutions not counted. So this is a **statistical** floor. It is wrong with a probability of at most 1 % if the means are normal, and it is
exposed to single precision (float32) and to the finite number of revolutions. It is not a machine-checked bound like the one of the growing mode. That
`E|p_n|²` stays bounded was seen, not proved.

For large `ε` the trained floor falls below the bound of the growing mode, which then counts: 0.746938 on the L2 halo, proved
([VERIFIED_ORBIT_CERTIFICATION.md](VERIFIED_ORBIT_CERTIFICATION.md)), and 1.1007 on the L1 halo, **from ordinary floating point**. The error of that
number on the L2 halo is 0.1 %, and the same grid was used.

**Near the Moon the method failed.** Record `station_keeping_accuracy_near.json`. The trained floor functions gave useful means only at prices from 0.2 on; below, the trained function was so far from a solution that the mean was negative, down to −2e7. The floor is 1.01 m/s per year at 0.5 km, which no trained rule reached, and 0.58 at 1 km, where the trained rule needs 1.00. From 2 km on the floor with accuracy is not above the floor of the growing mode, 0.125, from ordinary floating point, while the best rules need 0.63 at 2 km and 0.39 at 10 km. So near the Moon the bounds differ by a factor of 1.7 at 1 km and of 3 to 5 from 2 km on. The trained rule may be far from the best one as well; which side is weak is not known. Two runs at the same prices differ by up to 0.22 m/s per year, several times their errors: the training does not find the best floor function.

## Do the other coordinates stay bounded?

A linear regulator keeps all of them bounded, because its closed loop is contracting. For rules built around the growing mode
the question is open: the correction has a random size and time, and so has the part across.

**Theorem 12.** Let `z_n` be the part of the deviation at the start of revolution `n` that neither grows nor fades, in a norm that the free motion
keeps. Suppose the corrections across in a revolution give a step `s_n` with `<z_n, s_n> <= -η f_n |z_n|`, where `f_n` is the fuel, that the
conditional mean of `f_n` is at least `m` whatever the past, and that `E|w_n + s_n|² <= C` with the noise `w_n`. Then

    E|z_(n+1)|² <= E|z_n|² - 2 η m E|z_n| + C,    so    (1/n) Σ E|z_k| <= C / (2 η m) + E|z_0|² / (2 η m n).

This is a Foster-Lyapunov argument with the square as the function. Lean: `centre_step`, `mean_size`. That bounded corrections can hold a marginally stable
linear system is known (Ramponi, Chatterjee and others, arXiv 0907.1436). New here is at most the form with the fuel.

*When it applies.* The rule must make corrections often: `m > 0` whatever the other coordinates are. The band and impulse rules have this property, because their
trigger looks at the growing mode only, and this mode is pushed out by independent noise. For the effect the program
`station_keeping_convergence.py` gives, with one chance a day:

| Orbit | Least effect at the best chance | Least effect in the mean of the chances |
| --- | --- | --- |
| Earth-Moon L2 halo | 139 | 106 |
| Earth-Moon L1 halo | 162 | 125 |
| Earth-Moon L2, near the Moon | 154 | 106 |

The unit is the noise of one revolution per m/s across. All values are far from zero, so a part across reaches all four neutral directions: 1 cm/s
in a revolution moves any of them by at least the noise of that revolution.

**What is not proved.** Two of the four neutral coordinates are the shift along the orbit and the energy, with one Jordan block for
the multiplier one. No norm is kept by the free motion there: the shift grows linearly with the energy. The theorem covers the
other two only. For the pair there is no proof. What the flights show, on the L2 halo with one chance per day (60 ships, two years):

| Weight of the direction | Share across | Fuel | RMS, km | RMS in the last eighth, km |
| --- | --- | --- | --- | --- |
| 1 | 0 | 0.876 | 46.3 | 72.6 |
| 1 | 0.2 | 0.894 | 61.8 | 109.4 |
| 1 | 0.4 | 0.943 | 49.2 | 92.2 |
| 1 | 0.8 | 1.115 | 6.7 | 10.0 |
| 100 | 0.2 | 0.894 | 33.0 | 56.8 |
| 100 | 0.4 | 0.942 | 7.7 | 12.5 |
| 100 | 0.8 | 1.100 | 1.9 | 2.0 |
| 10000 | 0.2 | 0.894 | 13.3 | 19.9 |
| 10000 | 0.4 | 0.942 | 3.7 | 4.1 |
| 10000 | 0.8 | 1.097 | 1.8 | 1.8 |
| 1e+06 | 0.2 | 0.893 | 9.3 | 11.8 |
| 1e+06 | 0.4 | 0.942 | 3.6 | 3.7 |
| 1e+06 | 0.8 | 1.099 | 2.0 | 1.9 |

- **Without a part across the error grows without end**: 46 km in the mean and 73 km at the end.
- **The direction matters more than the size.** Taken from a quadratic cost with a small weight, a share of 0.4 still drifts to 92 km. With the
  weight 1e4 the same share and the same fuel give 3.7 km.
- With a share of 0.8, or 0.4 at the largest weight, no growth is seen in two years. This is evidence and no proof.

## Four ways to make the part across

From [FAIR_BASELINE_COMPARISON.md](FAIR_BASELINE_COMPARISON.md), L2 halo, 1 mm/s, fuel at about 3 km RMS: at set times 1.28 at 4.4 km and 1.60 at 1.5 km; as
a fixed share of each correction 0.953; with a price, as a joint trigger, 0.922; in the trained rule 0.921. So the joint trigger is the best simple form.

## What was not reached

- The gap between the bounds at 1 km. It is not known which side is loose.
- A deterministic certificate of the dual floor. It would need a proof of the mean of `<p, e>` for a process with a network in it, or a
  simpler `p` for which the mean is a closed form.
- A floor for this orbit near the Moon, a proof for the Jordan pair, and a floor that uses the smallest impulse and the accuracy together.

## Status

**Gate C: partially passed.** The theorem is in Lean and the bounds exist from both sides for the L1 and the L2 halo at all six accuracies.
The gate asks for certified bounds. The floor with accuracy is statistical, so the word "certified" is not used for it.
