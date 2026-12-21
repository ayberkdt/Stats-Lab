# Proofs for the periodic fuel problem

Each statement says what is assumed, what is proved, and which part is in Lean. "Traditional"
means a written argument that no program has checked.

## 1. The problem

The estimate of the growing coordinate follows

    dz = l(t) z dt + s(t) dW + c(t) dU,

with `l, s, c` of period `P`, `s >= 0`, `c >= 0`, all piecewise continuous, `A = ∫_0^P l > 0`, and
`s`, `c` not identically zero. `W` is the innovation process of the filter. A rule is a process
`U` of finite variation that is adapted to the observations; jumps are allowed. Its fuel up to
`T` is the variation `|U|_T`, in units of velocity.

`h' = 2 l h - s²` has exactly one solution of period `P`, and it is positive wherever a later
`s` is positive, hence everywhere (Lean: `size_period`, `size_pos`, the latter for `s > 0`). Put
`x = z / √(2h)`, `dτ = s² / (2h) dt`, `g = c / √(2h)`. Then

    dx = x dτ + dW + g(τ) dU.                                              (1)

**Class of rules.** `J(U)` is the least limit of `E|U|_{T_n} / T_n` over all sequences
`T_n -> ∞` along which `E|x_{T_n}| / T_n -> 0`, and infinite if no such sequence exists. This is
weaker than a bounded mean, so the lower bounds hold for more rules. `J*` is the infimum.

**Intervals with `s = 0`.** There the clock stops and `x` is constant without a correction. The
interval becomes one point of the clock at which the rule may choose any of the responses in
the interval. All statements below hold with `g` at this point replaced by the largest one,
and direct proofs in physical time with `F(t, z) = f(t, z/√(2h))` need no inverse of the clock.

## 2. Lower bound by a certificate

**Theorem 1.** Let `F(τ, x)` be periodic in `τ`, even in `x`, with `F(τ, 0) = 0`, absolutely
continuous in `τ`, `F_x` Lipschitz, both with at most linear growth, such that

    |F_x| <= 1 / G(τ),    F_τ + F_xx / 2 + x F_x >= ρ(τ) almost everywhere.

`G >= g` is any upper bound of the response. Then every rule satisfies

    E|U|_T >= ∫_0^T ρ + F(0, x_0) - E F(T, x_T),

and `J* >= mean of ρ`.

*Proof.* Stop at the exit from `|x| <= n`. Itô's formula for a function with a Lipschitz slope
(Itô–Krylov; the noise is not degenerate on this clock) gives the change of `F` as the
integral of the gain, a martingale of mean zero, and the changes by corrections. A continuous
part `dU^c` changes `F` by at least `-|F_x| g d|U^c| >= -d|U^c|`; a jump by `v` moves `x` by
`g v` and lowers `F` by at most `g |v| / G <= |v|` by the mean value theorem (Lean: `push_le`).
So `E|U|` up to the stopping time is at least the mean gain plus `F(0, x_0)` minus the mean of
`F` at the stopping time (Lean: `floor_of_balance`).
If `E|U|_T` is infinite there is nothing to show. Otherwise `x` up to `T` is bounded by
`e^T (|x_0| + sup|W| (1 + T) + max g |U|_T)`, which has a finite mean and dominates `F` at the
stopping times; `n -> ∞` gives the statement. Divide by `T_n`; `F <= |x| / min G` (Lean:
`final_price`, `long_run`). ∎

Itô's formula is not in Lean. The status of Theorem 1 is therefore: traditional proof, algebra in
Lean.

**Piecewise coefficients in `x`.** The checked proposals have a slope that is continuous and
piecewise quadratic in `x` and in `τ`. So `F_x` is Lipschitz and Theorem 1 applies as it stands.
Beyond the last knot `X` the slope is constant, `q(τ)`, and the gain is
`x q + F_τ(X) + (x - X) q'`. It is linear in `x`, so it suffices that it is at least `ρ` at `X`
and does not fall.

## 3. Upper bound by a certificate

**Theorem 2.** Let `F` be as above, `β(τ)` piecewise constant with only finitely many jumps per
period. Assume

- on `|x| <= β`: `F_τ + F_xx / 2 + x F_x <= ρ(τ)`;
- at `x = β`: `F_x >= 1 / G`, and at `x = -β`: `F_x <= -1 / G`;
- where `β` jumps from `β₋` to a smaller `β₊`: `F_x >= 1 / G` for all `x` in `[β₊, β₋]` and
  `F_x <= -1 / G` for all `x` in `[-β₋, -β₊]`.

Then
reflection of the process with the response `G` at `±β`, with a correction to the new edge at
such a jump, costs at most the mean of `ρ`.

*Proof.* The same formula with the reversed inequalities (Lean: `ceiling_of_balance`). At `β` the
rule moves `x` down: `dx = -G d|U|`, so `F` changes by `-F_x G d|U| <= -d|U|`. At `-β` it moves `x`
up, and `F` changes by `F_x G d|U| <= -d|U|`. A jump from `x > β₊` to `β₊` lowers `F` by
`∫ F_x >= (x - β₊) / G`, the fuel (Lean: `rise_right`, `rise_left`). `x` is bounded, so
`F(T, x_T) / T -> 0`. ∎

An earlier version asked for `|F_x| >= 1 / G` only. **That is not enough**: with the wrong sign a
correction raises `F` instead of paying for itself (Lean: `size_is_not_enough`, `F = -x`). For `F`
even, as in every certificate of this study, both signs follow from `F_x >= 1 / G` at `β`. The
program always checked the slope with its sign as a function of `|x|`, so no number changes.

The response `G` is the best one within reach, not `g`. The next section shows that the fuel is
the same.

## 4. Deferral

`G(τ) = sup_{u >= 0} g(τ + u) e^{-u}`.

**Theorem 3.** `J*(g) = J*(G)`.

*Proof.* `g <= G` gives `J*(G) <= J*(g)`: a correction by `v` with the response `g` can be made
as one by `v g / G` with `G`. For the other direction take a rule `V` for `G` with
`J(V) < ∞`, and its deviation `X`. If the supremum is reached, let `u*(τ)` be the least place
at which it is; it is measurable and at most `P'`, the period on the clock, since `g(τ + u) e^{-u}`
falls by the factor `e^{-P'}` per period. (If it is not reached, take a place with the value
`(1 - ε) G` and the correction `1 / (1 - ε)` times as large; let `ε -> 0` at the end.)
Let `σ(τ) = τ + u*(τ)`. Carry out each increment `dV_τ` at the time `σ(τ)` with the same size:

    Ũ_t = ∫_{σ(τ) <= t} dV_τ.

1. *Adapted.* `σ` is a fixed function with `σ(τ) >= τ`, so `Ũ_t` depends only on `V` up to `t`.
   The rule needs the coefficients of the orbit in advance, not the future of the noise.
2. *Finite variation, fuel.* `|Ũ|_t <= |V|_t`. Corrections that are due at the same time add up;
   opposite ones cancel, which can only save fuel. No condition on the sum of pending
   corrections is needed: it is of bounded mean variation because `V` is.
3. *Deviation.* After `σ(τ)` the effect of the late increment is that of the early one:
   `g(σ) e^{t - σ} dV = G(τ) e^{t - τ} dV` (Lean: `wait_same`). Before that the real deviation
   lacks `G(τ) e^{t - τ} dV`, at most `max g |dV|` (Lean: `wait_error`). So at each time

       |x̃_t - X_t| <= max g · |V| on (t - P', t].                          (2)

4. *Class of rules.* Let `T_n` be a sequence for `V` with `E|V|_{T_n} / T_n -> J(V)`. Among the
   last `√T_n` periods before `T_n` there is one, ending at `T'_n`, in which `V` spends at most
   `E|V|_{T_n} / √T_n` on average, and for which `E|X_{T'_n}| / T'_n -> 0`: by the formula
   for `X`, its mean size at an earlier time is at most
   `E|X_{T_n}| e^{-(T_n - T')}` plus a discounted sum of the later spending and noise, and the
   discounted sums over disjoint choices add up to at most a constant times `E|V|_{T_n}`.
   `T'_n / T_n -> 1`, so `E|Ũ|_{T'_n} / T'_n <= E|V|_{T_n} / T'_n -> J(V)`, and by (2)
   `E|x̃_{T'_n}| / T'_n -> 0`. Hence `J(Ũ) <= J(V)`. ∎

**Finite horizon.** With `G_T(τ) = sup_{0 <= u <= T - τ} g(τ + u) e^{-u}` nothing is pending at
`T`, and real and virtual deviation agree there. So for every final cost `φ`

    inf E[|U|_T + φ(x_T)]  is the same for g and for G_T.

**Where it fails.** The deviation in between is not the same, by (2). With a limit on the
deviation only `J*_limit(G) <= J*_limit(g)` remains.

*Counterexample.* Let `g = 0` on a stretch of length `L` of the clock and `g = 1` elsewhere. Then
`G >= e^{-L} > 0` everywhere. For the condition `|x| <= r` at all times the problem with `G` has
rules of finite cost, reflection at `r`. With `g` no rule meets the condition: during the stretch
the deviation is free noise and leaves `[-r, r]` with positive probability. So
`J*_limit(g) = ∞ > J*_limit(G)`. For a limit of the mean square, take the limit below the mean
over the period of the free growth `(e^{2u} - 1) / 2` on the stretch; the same follows.
Lower bounds computed with `G` therefore stay true with every constraint on the deviation. The
ceilings and the equality do not.

**Under other limits.** What is left of `J*(g) = J*(G)`:

| Limit | `J*(G) <= J*(g)` | Equality | Reason |
| --- | --- | --- | --- |
| None | yes | yes | Theorem 3 |
| Largest deviation at each time, or mean square of the deviation | yes | no | Counterexample above |
| Fixed cost per correction | yes | yes | A correction `v` with `g` becomes `v g / G`, one for one; late corrections at the same time merge, so their number does not grow |
| Smallest impulse `m` | **no** | no | `v g / G` may be smaller than `m`; two late corrections of opposite sign may leave a rest smaller than `m`. The floor *without* the smallest impulse stays valid, `J*(g, m) >= J*(g) = J*(G)`. A floor that uses `m` has to use the true response at each chance |
| Given times of correction | yes | yes | Theorem 3 with `g = 0` between the times; `G` is then the best response at a later time |
| Finite horizon | yes | yes | With `G_T` |

## 5. A mission of finite length

**Theorem 4.** For a certificate `F` with the mean `ρ` per revolution and a mission of `N` whole
revolutions of duration `P`, from a zero deviation,

    E|U| >= N P ρ - E|x_end| / G(0).

*Proof.* Theorem 1 with `F <= |x| / G`. ∎ In particular a rule may save at most the price of the
deviation it leaves behind.

## 6. Errors of execution

**Theorem 5.** Let each commanded correction `v` act as `v + e`, where `e` has mean zero given the
past, and is independent of the later noise. The rule makes finitely many corrections in a finite time,
and the errors have a finite mean square in total. Every certificate `F` with `F(τ, ·)` convex still
bounds the commanded fuel. In particular `V` of ADR-0608 is convex.

*Proof.* The mean of `F` after the error is at least its value without it (Lean:
`noise_convex`), so the errors only add to the right-hand side of Theorem 1. ∎

The condition excludes continuous corrections: infinitely many small ones with an error of fixed size
each would add up to an infinite error. Not covered: a bias of the gain. If each
correction acts with the factor `1 + β`, the bound is to be divided by `1 + β`. The convexity of a numerical certificate must be checked; the program
does not do this. An error that the navigation does not see also enters the noise `s`, which
has to be computed with it.

## 7. Limits of the impulse

Constant coefficients, scaled units, `D` the Dawson function, `b` the edge of least fuel. The
trial function has the slope `F' = 2 J D(x)`, for which `F''/2 + x F' = J` everywhere
(Lean: `trial_gain`).

**Theorem 6 (smallest impulse `m`).** Let `a <= b <= a + m` with `D(a) = D(a + m)` and
`J = m / (2 ∫_a^{a+m} D)`. No rule whose corrections all have at least the size `m` costs less than
`J`, and correcting from `±(a + m)` to `±a` costs `J`.

*Proof.* A correction by `n >= m` lowers `F` by at most `n` (Lean: `window_least`); it is
irrelevant where it starts and whether it passes zero. So Theorem 1 applies to impulses. For the
rule itself equality holds at each correction. Existence of `a`: `D` rises on `[0, b]` and falls
beyond, so `D(a + m) - D(a)` is positive at `a = 0` and not positive at `a = b`. ∎

**Theorem 7 (fixed cost `κ`).** Let `a < b < B`, `D(a) = D(B)`, `J = 1 / (2 D(a))` and
`∫_a^B (2 J D - 1) = κ`. With the slope `2 J D` up to `B` and one beyond, no correction lowers `F`
by more than its size plus `κ`, and the gain is at least `J` (Lean: `fixed_least`, `outer_gain`).
So correcting from `±B` to `±a` is the best rule.

*Proof.* `fixed_least` treats the slope `2 J D` on the whole line. Beyond `B` the slope one is at
least `2 J D`, but a stretch beyond `B` adds its own length and no more, so the bound stays (Lean:
`beyond`). The gain there is `x >= B >= J`, since `D(B) >= 1 / (2 B)` for `B >= b`. ∎

For small limits the expansion of `D` about `b`, `D ≈ D(b) (1 - (x - b)²)`, gives
`J / b = 1 + m² / 12` and `J / b = 1 + (3 κ / 4)^(2/3)` to leading order.
Both at once: the larger of the two windows; if the window for `κ` is at least `m` wide it is
admissible, otherwise the window of width `m` with `J = (m + κ) / (2 ∫ D)` is best by the same
argument, since then `2 J D(a) <= 1`.

## 8. A part of the correction that is free for the growing mode

**Theorem 8.** Let `p` be the vector by which a velocity change acts on the growing mode. Add to
each correction `u`, parallel to `p`, a part `w` with `p · w = 0` and `|w| <= θ |u|`. The growing
coordinate does not change, and the fuel is at most `√(1 + θ²)` times as large (Lean: `share`).

So every ceiling `U` of the rule gives the ceiling `√(1 + θ²) U` for the rule with the additional
part, whatever the part is used for. It costs in second order and can be chosen to damp the
other five coordinates in first order.

## 9. Two growing modes

**Theorem 9.** Let two real growing modes be separated by their Floquet vectors `p_1(t)`, `p_2(t)`,
let `L_1`, `L_2` be floors of the two modes from certificates in the same physical time, and `γ`
the largest `|cos|` of the angle between the vectors over a period. Then for all `a, b >= 0` with
`a² + b² + 2 γ a b <= 1` the fuel is at least `a L_1 + b L_2`. For right angles this is
`√(L_1² + L_2²)`; for `γ >= min(L_1, L_2) / max(L_1, L_2)` it is the larger floor.

*Proof.* `F = a F_1 + b F_2` separates, so correlated noise adds no mixed term. The effect of a
correction is `|a F_1' p_1 + b F_2' p_2| <= 1` (Lean: `two_modes`, `two_modes_across`). ∎

The sum `L_1 + L_2` is not a bound: one correction can serve both modes.
