# Review of the theorems

State of 21 December 2026. Every statement of [PERIODIC_CONTROL_PROOFS.md](PERIODIC_CONTROL_PROOFS.md)
was derived again, and its written proof, the Lean file and the program were compared. The reviewer
is the author of the proofs, helped by a separate program run (see INDEPENDENT_REPRODUCIBILITY_AUDIT.md);
**a specialist in singular stochastic control has not read them.**

## Errors that were found

1. **Theorem 2, sign at the edges.** The text asked for `|F_x| >= 1 / G` at the edges of the band. A
   slope of the wrong sign satisfies this and makes the statement false. Now: `F_x >= 1 / G` at
   `+β`, `F_x <= -1 / G` at `-β`, and the same on the whole stretch that a shrinking band
   leaves. Lean has the two correct forms (`rise_right`, `rise_left`) and the counterexample
   (`size_is_not_enough`). The program compares the signed slope as a function of `|x|`, at the edge
   and on the stretch (`certified_fuel_ceiling`). No published number changes.
2. **Theorem 7, beyond the trigger.** The step was given in words only. Now in Lean (`beyond`).
3. **Deferral under other limits.** The earlier text treated limits of the deviation only. With a
   smallest impulse `m` the floor without it stays true, but `J*(G, m)` is no floor for `J*(g, m)`:
   the replaced correction `v g / G` can be too small. No number used such a floor. The table in
   section 4 of the proofs lists all cases.
4. **Theorem 10, one correction per fix.** The check of the impulse floor compared the value before a
   correction with the same function after it. That is right when any number of corrections may follow each other, but
   the rules with a smallest impulse correct once per fix. The floor stayed valid and became weak where a second correction
   would help: 2.10 against 3.53 flown on the L1 halo with a chance every 95 h and 10 mm/s. The second reader found it
   (INDEPENDENT_REPRODUCIBILITY_AUDIT.md). `floor_with_cost` now has a function `F k` before and `G k` after the
   correction, the program checks `F_k <= G_k` and `F_k(x) <= |x - z| / c + K + G_k(z)`, and the floor is 3.54.
   No other published number fell; the largest rise was this one.

## Checklist

"Written" is an argument on paper. "Lean" is checked by the kernel.

| Point | Continuous problem, Theorems 1 to 5 and 9 | Fixes at given times, StationKeepingFixes |
| --- | --- | --- |
| Filtration | That of the innovations; `W` is a Brownian motion in it. Separation of filter and control holds because the commands are known (written, standard) | The innovation `ξ k` is independent of the state after correction `k` (hypothesis `indep`). So the rule may use the whole past and a randomisation |
| Adapted rules | Right-continuous, finite variation, jumps allowed. Late corrections stay adapted (Theorem 3, step 1) | Any function of the past |
| Integrability | Localisation at the exit from `[-n, n]`; the bound that dominates has a finite mean if the fuel has (written) | Hypotheses `ix`, `iy`, `iu`; no localisation is needed |
| Class of rules | `E|x_T| / T -> 0` along a sequence. Rules outside have an infinite deviation in the mean and are no station keeping | The final term of the inequality, to be bounded by the reader of the theorem: `E|x_n| / n -> 0` for the scalar floor; bounded `E|p_n|²` and `E|x_n|² / n² -> 0` for the dual floor |
| Jumps | Mean value theorem on the path of the jump, any size (Lean: `push_le`) | All corrections are jumps |
| Regularity | `F_x` Lipschitz in `x`, `F` absolutely continuous in the clock: Itô-Krylov (written) | `F k` continuous |
| Edges of the band | Signs as above | Hypothesis `price`: the fuel is at most the fall of `F`. It contains the sign |
| Final terms | `F <= |x| / min G` (Lean: `final_price`, `long_run`) | Explicit in `floor`, `ceiling`, `dual_floor` |
| Stochastic calculus | **Not in Lean.** Itô's formula and the localisation are written | None is needed. **The whole proof is in Lean**, from independence to the sum over fixes |

What Lean does not contain for the discrete floor: that the innovations of the Kalman filter are
independent and normal, that the coordinate `m = p x` splits off, and that the numbers `r_k`
satisfy the inequality on the real line. The last is checked by ball arithmetic
([VERIFIED_ORBIT_CERTIFICATION.md](VERIFIED_ORBIT_CERTIFICATION.md)), the first two are written.
`dual_floor` takes the property of the conditional mean, `E⟨p_(k+1), A y⟩ = E⟨b_k, A y⟩`, as a
hypothesis.

## Theorem by theorem

| Theorem | Statement | Verdict |
| --- | --- | --- |
| 1 | Floor by a certificate | Holds. Written proof, algebra in Lean |
| 2 | Ceiling by a certificate | Holds after the correction of the signs |
| 3 | Deferral, `J*(g) = J*(G)` | Holds. Step 4 was checked again: from `x_t = e^(-(T-t)) x_T - ∫_t^T e^(-(s-t)) (g dU + dW)` the sum over the last `√T` ends of periods of `E|x|` is at most `√T E|x_T| + C E|U|_T + C √T`, so one of them has both a small deviation and little fuel in the period before |
| 4 | Mission of finite length | Holds |
| 5 | Errors of execution | Holds for finitely many corrections with a convex `F` |
| 6 | Smallest impulse, constant coefficients | Holds for the given `a`, `J`; the rule needs `a >= 0`, which follows from `a <= b <= a + m` and `D(a) = D(a + m)` |
| 7 | Fixed cost, constant coefficients | Holds |
| 8 | Part across | Holds for the fuel. It says **nothing** about the other coordinates; see Theorem 12 |
| 9 | Two growing modes | Holds |
| 10 | Floor and ceiling with fixes (`floor`, `ceiling`) | Lean |
| 11 | Dual floor for all coordinates (`dual_floor`) | Lean, up to the conditional mean |
| 12 | Bounded mean size of the neutral coordinates (`centre_step`, `mean_size`) | Lean; the conditions of use are written in FULL_STATE_FUEL_ACCURACY_FRONTIER.md |

## Which parts of the deferral survive

| Limit | Floor from `G` | Rule with late corrections is as good |
| --- | --- | --- |
| Hard limit of the deviation | yes | no (counterexample) |
| Limit of the mean square | yes | no (counterexample) |
| Fixed cost | yes | yes |
| Smallest impulse | only the floor without it | no |
| Given times | yes | yes |

## Gate A, mathematical part

**Partially passed.** All known gaps are closed, and the version of the theory that carries the
verified orbit bound has its stochastic part in Lean. The theorems in continuous time rest on
written uses of Itô's formula, and no outside expert has reviewed them.
