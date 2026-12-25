# Derivations

The formulas of the branch on groups and operators that are not copied from a book, each
with the steps that lead to it. Keys of the form `EQ-...` point to the
[equation registry](../../equation-registry.md).

## 1. Which algebras have an invariant metric (EQ-LIE-ALG-005)

Let `B` be positive definite with `B([x, y], z) = B(x, [y, z])`. Then every `ad y` is
skew for `B`. If `a` is an ideal, its orthogonal space is one too: for `z` with
`B(z, a) = 0` we have `B([y, z], a) = -B(z, [y, a]) = 0`. So the algebra is a sum of
ideals without smaller ideals, that is `center + [g, g]` with a semisimple second part. In a
basis that is orthonormal for `B` the matrix `A = ad x` is skew, and
`K(x, x) = trace(A A) = -sum A_ij^2 <= 0`, with equality only for `A = 0`, that is for `x` in
the center. Hence the Killing form is negative definite on `[g, g]`.

Conversely, if `g = center + [g, g]` and `K` is negative definite on the second part, then
`-K` there and any positive definite form on the center give an invariant positive definite
form, because the center has no brackets.

For the motions of a rigid body the center is zero and `[g, g] = g`, but `K` vanishes on the
translations. There is no invariant metric.

## 2. The rest of the series of Baker, Campbell and Hausdorff (EQ-LIE-BCH-002)

With `Z = sum_n Z_n`, `Z_1 = X + Y`, the recursion of Varadarajan is

`(n + 1) Z_(n+1) = [X - Y, Z_n]/2 + sum_(p >= 1) K_(2p) sum [Z_(k_1), [..., [Z_(k_2p), X + Y]]]`

with `K_(2p) = B_(2p) / (2 p)!` and the inner sum over `k_1 + ... + k_2p = n`. Let first
`|[x, y]| <= |x| |y|` and `s = |X| + |Y|`. Define `y_1 = 1` and

`(n + 1) y_(n+1) = y_n / 2 + sum_p |K_(2p)| sum y_(k_1) ... y_(k_2p)`.

By induction `|Z_n| <= y_n s^n`. The function `y(t) = sum_n y_n t^n` satisfies
`y' = 1 + y/2 + sum_p |K_(2p)| y^(2p)`, and `(u/2) cot(u/2) = 1 - sum_p |B_(2p)| u^(2p)/(2p)!`
turns this into `y' = 2 + y/2 - (y/2) cot(y/2)`. The solution reaches `2 pi`, where the right
side becomes infinite, at `t = integral_0^(2 pi) du / (2 + u/2 - (u/2) cot(u/2)) = 2.1737...`,
so the series converges for `s` below this number. All `y_n` are positive, hence
`y_n r^n <= y(r)` for every `r` below it, and the tail beyond the term `M` is at most
`y(r) sum_(n > M) (s/r)^n`.

If `|[x, y]| <= m |x| |y|`, the norm `m |.|` satisfies the first assumption, which gives the
factors `m` in the registry. To prove `y(r) <= v` it is enough to show
`r <= integral_0^v du / (2 + u/2 - (u/2) cot(u/2))`; a test does this with interval
arithmetic for all pairs that the code uses.

For Euclidean coordinates `|[x, y]|^2 = sum_k (sum_(i<j) c_ij^k (x_i y_j - x_j y_i))^2` is a
quadratic form of the vector with the entries `x_i y_j - x_j y_i`, whose square length is
`|x|^2 |y|^2 - (x . y)^2`. The largest eigenvalue of the form is that of the smaller matrix
`G_kl = sum_(i<j) c_ij^k c_ij^l`. For the rotations `G = I`, so `m = 1`.

## 3. Functions of the adjoint matrix of a motion (EQ-LIE-GROUP-002)

`ad(w, v) = [[W, 0], [V, W]]`. For a power series `f`,
`f([[W, 0], [V, W]]) = [[f(W), 0], [D, f(W)]]` with the derivative `D` of `f` at `W` in the
direction `V`, because the block matrix is the one that belongs to `W + e V` with `e^2 = 0`.
For the Jacobian `f(W) = I + c_2(s) W + c_3(s) W^2` with `s = |w|^2`. In the direction `v`
the number `s` changes by `2 w . v`, and `dc_k/ds = (k c_(k+2) - c_(k+1))/2`. Therefore

`D = c_2 V + c_3 (W V + V W) + (w . v) ((2 c_4 - c_3) W + (3 c_5 - c_4) W^2)`.

This has the five terms that are needed for every analytic function of `ad`, whose minimal
polynomial is `x (x^2 + s)^2`. The derivative of the inverse is `-J^(-1) D J^(-1)`.

## 4. The smooth curve through group elements (EQ-LIE-CURVE-003)

Let `X(t) = X_i exp(p(t))` on `[0, h]`. The body velocity is `u = J_r(p) p'` and the
acceleration `u' = J_r(p) p'' + (dJ_r(p)[p']) p'`. With `d = log(X_i^(-1) X_(i+1))` the cubic
has the four conditions of the registry, so `p''(0) = 6 d/h^2 - 4 v_i/h - 2 w/h` and
`p''(h) = -6 d/h^2 + 2 v_i/h + 4 w/h`, where `w = p'(h) = J_r(d)^(-1) v_(i+1)`.

At the start `p = 0`, `J_r = I` and `dJ_r(0)[v] v = -[v, v]/2 = 0`, so the acceleration is
`p''(0)`: it is linear. At the end `J_r(d) d = d`, because `ad d` sends `d` to zero, and
`J_r(d) w = v_(i+1)`. The acceleration is
`-6 d/h^2 + 2 J_r(d) v_i/h + 4 v_(i+1)/h + (dJ_r(d)[w]) w`. Only the last term is not linear,
and it contains `v_(i+1)` alone. So the equations at the inner elements are

`2 J_r(d_(i-1)) v_(i-1)/h_(i-1) + 4 (1/h_(i-1) + 1/h_i) v_i + 2 J_r(d_i)^(-1) v_(i+1)/h_i`
`+ q_(i-1)(v_i) = 6 (d_(i-1)/h_(i-1)^2 + d_i/h_i^2)`,

with `q(v) = (dJ_r(d)[w]) w`, `w = J_r(d)^(-1) v`. The derivative of `J_r` in the directions
of the coordinates comes from dual numbers.

## 5. Means (EQ-LIE-MEAN-002, EQ-LIE-MEAN-003)

**Motions.** Let the rotations have the unique mean `R`, and let `r_i = log(R' R_i)` with
`|r_i| < pi`. The second part of the equation of the mean is
`sum_i w_i J(r_i)^(-1) R' (x_i - x) = 0`. The symmetric part of
`J(r)^(-1) = I - W/2 + d W^2` is `I + d W^2` with the eigenvalues one and
`1 - d |r|^2 = (|r|/2) cot(|r|/2) > 0` for `|r| < pi`. So the matrix of the linear equation for
`x` has a positive definite symmetric part, and there is exactly one solution.

**The bound of the search.** On the rotations, with the angle as distance, the second
derivative of `d(x, x_i)^2 / 2` along a geodesic is between `(d/2) cot(d/2)` and one, as long as
`d < pi`. It is positive, so `d_i^2` is convex along every geodesic that does not reach the half
turn from `x_i`. From the center `c` of a cell in the direction `u` with `|u| <= r` this gives
`d_i(c exp u)^2 >= d_i(c)^2 - 2 u . log(c^(-1) x_i)` for all `i` with `d_i(c) + r < pi`. The sum
over these `i` and the inequality of Cauchy and Schwarz give the second bound of the
registry. For the other elements `d_i(c exp u) >= d_i(c) - r` is used. The gradient at a mean
is zero, so near the mean the linear term is small and the cells can be excluded early.
Inside the ball around the mean in which all `d_i` stay below `pi` the sum is convex along the
geodesics from the mean, so no point there is better.

## 6. The diffused rotation as a sum of normal laws (EQ-DIR-DIFFUSED-001)

Let `n = 2 l + 1`, so `l (l + 1) = (n^2 - 1)/4`, and let `h = t/2`. The Fourier series becomes
`exp(v/8)/sin h * sum_(n odd, n > 0) n exp(-n^2 v/8) sin(n h)`. The terms are even in `n`, so the sum is
half the sum over all odd numbers, which is `-S'(h)/2` with `S(h) = sum_(n odd) exp(-n^2 v/8) cos(n h)`.
Poisson's sum formula for the odd numbers gives

`S(h) = (2 pi/v)^(1/2) sum_k (-1)^k exp(-2 (h - pi k)^2/v)`,

and the derivative is the formula of the registry, because `2 (h - pi k)^2/v = (t - 2 pi k)^2/(2 v)`. The
terms of `k` and `-k` together are
`2 exp(-((2 pi k)^2 + t^2)/(2 v)) (t cosh(a) - 2 pi k sinh(a))` with `a = 2 pi k t/v`, which has no
cancellation for small `t`.

## 7. Moments of a product of normal elements (EQ-DIR-NORMAL-002)

`m_1 exp(v_1) m_2 exp(v_2) = m_1 m_2 exp(Ad(m_2^(-1)) v_1) exp(v_2)`. Let `x ~ N(0, P)` and
`y ~ N(0, Q)` be the two vectors. Up to four letters

`z = x + y + [x, y]/2 + [x, [x, y]]/12 + [y, [y, x]]/12 - [y, [x, [x, y]]]/24`.

**Mean.** Terms with an odd number of `x` or of `y` have the mean zero. Only the last term has two of
each: `E [y, [x, [x, y]]] = E [y, A y]` with `A = E ad(x) ad(x)`, since `x` and `y` are independent. In
coordinates `E [y, A y]_k = sum_ij c_ij^k (Q A')_ij`. For the rotations with `P` a multiple of the unit
matrix it is zero, because `A` is then a multiple of the unit matrix as well.

**Covariance.** The products of the fourth order are

- `E [x, y][x, y]'/4`, where `[x, y] = ad(x) y` gives `sum_ab P_ab ad(e_a) Q ad(e_b)'`;
- `E [x, [x, y]] y'/12 = A(P) Q/12` and its transpose, and the same with `x` and `y` exchanged. The
  products `[x, [x, y]] x'` contain `y` once and vanish.

The products of the term with four letters and `x + y` have five letters and vanish. The next order is
the sixth.


## 8. Filters on groups (EQ-FILT-GROUP-001, EQ-FILT-GROUP-002)

**Two frames, one law.** `exp(u) m = m exp(Ad(m^(-1)) u)`. The error `u` in the base frame and the
error `v` in the body frame differ by a matrix that depends on the mean only. So the linearized
prediction and the gain are the same in both frames.

**Systems whose error is linear.** Let `f(X) = G F(X) B` with fixed elements `G` and `B` and an
automorphism `F` of the group. Then

- `f(exp(u) m) f(m)^(-1) = G F(exp(u)) G^(-1) = exp(Ad(G) F_* u)`,
- `f(m)^(-1) f(m exp(v)) = B^(-1) F(exp(v)) B = exp(Ad(B^(-1)) F_* v)`

for errors of any size. The matrix contains neither the state nor its estimate. This is the
property that Barrau and Bonnabel call group affine. Without noise a normal law of the error stays
exactly normal.

**After a correction.** The filter moves the mean to `exp(d) m`. An old error `u` and a new error `w`
describe the same element if `exp(u) = exp(w) exp(d)`, so `u = d + J_l(d)^(-1) w + O(w^2)`. The usual
rule of differentials gives the new covariance `J_l(d) P J_l(d)'`. With the body frame it is
`J_r(d) P J_r(d)'`, and because of `Ad(exp d) J_r(d) = J_l(d)` this is the same law. With this rule the
frame would not matter at all.

**Why the rule is not used.** Suppose that the reading does not change when a motion of the base frame
is applied, `h(exp(s n) X) = h(X)` for all `X` and `s`. Then `H n = 0` at every estimate, if `H` is the
derivative with respect to errors in the base frame, and the information matrix satisfies

`(P^(-1) + H' R^(-1) H) n = P^(-1) n`.

The reading adds nothing about `n`. This is right: the exact density after the reading is the old
density times a function that is constant along `exp(s n) X`. If `P` is kept as the covariance in the
base frame at the new mean, this statement is true for the whole run, because `n` is the same vector
at every estimate. With the rule of differentials the information about `n` becomes
`n' J_l(d)^(-T) P^(-1) J_l(d)^(-1) n`, and `J_l(d)^(-1) n` differs from `n` whenever `[d, n]` is not zero.
Then every correction turns the unknown direction by a random small angle into directions that are
known, and after many steps the filter believes that it knows `n`. For readings with
`h(X exp(s n)) = h(X)` the same holds in the body frame.

For directions that the sensor sees, the two rules differ by terms of the order of `d`, which are as
large as the skewness of the exact density that no normal law has. Which rule is better there has to be
measured. Divergences of Kullback and Leibler from the exact posterior after three readings, computed by
integration, are in ADR-0640. The frame of the sensor without the rule was the best choice in every
case.

**Smoother (EQ-FILT-GROUP-006).** In a frame let `e_(k+1) = A_k e_k + w` be the linear equation of the
filter, with `e_k` measured from the filtered mean and `e_(k+1)` from the predicted mean. The smoothed
mean at `k + 1` has the coordinates `d` with respect to the predicted mean. The linear recursion of
Rauch, Tung and Striebel gives the move `G d`, `G = P_k A_k' (P_(k+1)^-)^(-1)`, and the covariance
`P_k + G (P_(k+1)^s - P_(k+1)^-) G'`. The covariances are carried in the frame as above.

## 9. Inertial navigation (EQ-FILT-INS-001, EQ-FILT-INS-002)

`R' = R [w]`, `v' = R f + g`, `p' = v` with constant `w`, `f` and `g` has the solution

- `R(t) = R_0 exp(w t)`,
- `v(t) = v_0 + g t + R_0 J f t` with `J = integral_0^1 exp(s w t) ds`, the left Jacobian,
- `p(t) = p_0 + v_0 t + g t^2/2 + R_0 K f t^2` with `K = integral_0^1 (1 - s) exp(s w t) ds`.

With `W = [w t]` and `a = |w t|`: `K = I/2 + W (a - sin a)/a^3 + W^2 (cos a - 1 + a^2/2)/a^4`.

As a product: `X(t) = G F(X_0) B`. `G = (I, g t, g t^2/2)`, `B = (exp(w t), J f t, K f t^2)`, and
`F(R, v, p) = (R, v, p + t v)`. `F` is an automorphism of the group of extended poses:
`F(X Y) = F(X) F(Y)`, since the position of `X Y` is `R_X p_Y + p_X` and its velocity `R_X v_Y + v_X`. So
section 8 applies.

Two steps give `G_2 F_2(G_1) . F_2 F_1(X) . F_2(B_1) B_2`. The body parts therefore combine as
`B_12 = F_2(B_1) B_2`, without the state and without gravity. If `B_1` has the error `exp(e_1)` on its
right, then `F_2(B_1 exp(e_1)) B_2 = F_2(B_1) B_2 exp(Ad(B_2^(-1)) F_2* e_1)`. This is the recursion of
the covariance, and with the errors replaced by the change of the biases it is the recursion of the
derivative with respect to them.

## 10. Best poses with a proof (EQ-POSE-SYNC-001, EQ-POSE-SYNC-002)

**The quadratic form.** Let `Z = [t_1 ... t_(n-1) R_0 ... R_(n-1)]` with three rows and `t_0 = 0`. For a
link from `i` to `j` with the measured rotation `Q` and position `s`,

- `k |R_j - R_i Q|^2 = k (|R_i|^2 + |R_j|^2 - 2 tr(R_i Q R_j'))`, because `Q Q' = I`;
- `w |t_j - t_i - R_i s|^2 = w |Z c|^2` with a vector `c` that has the entries `1`, `-1` and `-s`.

So the cost is `F = tr(Z M Z')` with a positive semidefinite matrix `M`. With `k = 1/(2 a^2)` and
`w = 1/p^2`, where `a` and `p` are standard deviations, `F` is minus two times the logarithm of the
likelihood up to a constant: `|R_j - R_i Q|^2 = 4 (1 - cos t)`, which is `2 t^2` for small angles.

**The lower bound.** Let `L = diag(L_0, ..., L_(n-1))` with symmetric blocks of size three. For orthogonal
`R_i`: `tr(R_i L_i R_i') = tr(L_i)` and `sum_i |R_i|^2 = 3 n`. If `S + e diag(0, I)` has no negative
eigenvalue, where `S = M - diag(0, L)`, then

`F = tr(Z S Z') + sum_i tr(L_i) >= -3 n e + sum_i tr(L_i)`

for every choice of rotations and positions. Any `L` gives a valid bound. The best choice at a minimum
is `L_i = sym(R_i' (Z M)_i)`: then `Z S = 0`, so `F(Z) = sum_i tr(L_i)`, and the bound meets the cost if
`S` has no negative eigenvalue. In the program `M` is a matrix of intervals that contain the exact
numbers, `L` consists of floats, and the absence of negative eigenvalues is proved with the
factorization of `EQ-VER-LIN-002`. The result is a theorem about the given floats.

**More rows.** The bound is the dual of the problem in which `Z` may have more than three rows, with
orthonormal columns in each block. That problem has far fewer wrong minima. If the first bound does
not meet the cost, the program solves it with four and five rows. The multipliers from there give a
better bound, and the projection on three rows gives a new start.

**Uniqueness.** Let `V` be the three rows of the rotations that were found, `V V' = n I`. If
`S + (w/n) diag(0, V'V) - r diag(0, I)` has no negative eigenvalue and `U` is another solution with
`F(U) <= F(V)`, then

`3 n r <= tr(U S U') + (w/n) |U_R V'|^2 <= d + (w/n) |U_R V'|^2`, `d = F(V) - sum_i tr(L_i)`.

The singular values `s_1, s_2, s_3` of `U_R V'` are at most `n`. With `s_1^2 + s_2^2 + s_3^2 >= 3 n^2 (1 - q)`,
`q = 1 - r/w + d/(3 n w)`, each of them is at least `n (1 - 3 q)^(1/2)`. For the best common motion `G`,
`sum_i |U_i - G V_i|^2 = 6 n - 2 (s_1 + s_2 + s_3) <= 6 n (1 - (1 - 3 q)^(1/2))`. If the best orthogonal `G` were a
reflection, one of the summands would be at least four, which the bound excludes. Each summand is
`8 sin^2(t_i/2)`, which gives the angle.

**Newton's method.** With `R_i -> R_i exp(w_i)`, `B_i = R_i' (Z M)_i` and `tr(K [w]) = -w . v(K)`,
`v(K) = (K_32 - K_23, K_13 - K_31, K_21 - K_12)`, the gradient is `2 v(B_i)`. The second derivatives need
`tr(E [a] C [b])`. The product of two totally antisymmetric symbols is a determinant of Kronecker
symbols; its six terms give

`tr(E [a] C [b]) = a' W b`, `W = (<E, C> - tr E tr C) I - E C' + tr(E) C' + tr(C) E - C' E`.

## 11. Networks with full covariances (EQ-POSE-ADJ-001)

The error of a link is `r = log(m^(-1) X_i^(-1) X_j)`. With `X_j exp(b)` it becomes `r + J_r(r)^(-1) b`. With
`X_i exp(a)` the product is `exp(-a) X_i^(-1) X_j = X_i^(-1) X_j exp(-Ad(X_j^(-1) X_i) a)`, so the derivative is
`-J_r(r)^(-1) Ad(X_j^(-1) X_i)`. The normal equations have a block for every link, and the inverse of their
matrix is the covariance of all errors in the body frames. For `Y = X_i^(-1) X_j` the error is
`b - Ad(Y^(-1)) a`, which gives the covariance of a relative pose from the joint covariance of `a` and `b`.

## 12. Structure of control systems (EQ-CTRL-LIE-001 to EQ-CTRL-LIE-005)

**Order of the power series.** `[a, b]` at a point needs the first derivatives of `a` and `b`. A bracket of
`k` fields needs derivatives up to the order `k - 1`. If all fields are expanded up to this order, each
bracket lowers the order that is right by one, and the value at the point is right at the end.

**Finite check of the condition of Sussmann.** There are infinitely many bad brackets. Let `W` be the
smallest weight for which the brackets of weight at most `W` span all directions. A bad bracket that is
heavier than `W` is always a combination of lighter ones. So only bad brackets of weight at most `W` have
to be checked. With the weight `a` of a drift, `0 < a <= 1`, a bracket of `k` fields weighs at least `a k`.
All brackets of weight at most `a D` have at most `D` fields, so a search up to the depth `D` is complete
if `W <= a D`; otherwise the program does not decide with this `a`. Brackets with the same numbers of
drifts and of each input have the same weight and are all bad or all good. So it is enough to check a
basis, because the sum over exchanges is linear.

**Weight zero.** If the brackets with one input, `ad_f^k g_i`, span all directions, every bad bracket is
heavier for `a = 0`: it contains at least two inputs or none. A bracket of drifts alone vanishes. At an
equilibrium `ad_f^k g_i = (-A)^k g_i` with the matrix `A` of the linear part, so this is the condition of
Kalman, and the theorem of Cayley and Hamilton limits `k` to `n - 1`.

**Identities between fields.** Let `X_1, ..., X_r` be independent at the point. There are `r` rows in which
their matrix is invertible at the point, so also as a matrix of power series. If a field `Y` is a
combination with functions as factors, these rows determine the factors, and the other rows must agree.
A difference in any coefficient is a proof that `Y` is not such a combination. Agreement up to an order
is agreement up to this order, no more.

## 13. Which eigenvalues belong into one block (EQ-SPEC-FUN-001)

The blocks of a function of a triangular matrix can go wrong in two ways. If two eigenvalues in
different blocks are close, the equation `T_ii X - X T_jj = C` divides by a small number, and errors of
`C` grow. If eigenvalues that are far apart are put into one block, the power series needs many terms,
and large terms cancel. The usual choice is a fixed distance of 0.1. For functions that vary slowly,
such as `1/(x - 7)` with eigenvalues of size one, this makes blocks that are too small: in matrices far
from normal the errors of ten recursions multiply.

The program follows the errors instead. Let `E` be a matrix of bounds for the moduli of the errors
of `F` to first order.

- One block: `E_ii = m u sum_k |c_k| |N|^k`, with moduli for all entries.
- The right-hand side `C = F T - T F` of the known blocks has at most the error
  `E |T| + |T| E + m u (|F| |T| + |T| |F|)`.
- The solution of the triangular equation has at most the error `G` that solves the same recursion with
  moduli, `|t_ii - t_jj| G_ij = (error of C)_ij + sum |t_ik| G_kj + sum G_ik |t_kj|`.

These numbers are too large, because errors do not all have the same sign. But they are too large in the
same way for all choices of the blocks, so they are fit for a comparison. Four choices are tried: a tenth
of the reach of the power series, with and without the limit one for the reach, forty percent of it, and
two percent. The reach is `1/max_k |c_k|^(1/k)` for `k` from 20 to 24. The smallest `|E|` wins. In 400
random matrices the largest error in units of `n` times the condition times the rounding unit was
2.8. With the first choice alone it was 7,800.

## 14. The growth of the larger matrix (EQ-SPEC-ACT-002)

With `z_j = c_j s^(j-1)/(j-1)!` one has `z_1' = 0` and `z_j' = (c_j/c_(j-1)) z_(j-1)`. The equation of `y` contains
`t^j b_j/c_j`. For `c_j = c_1/2^(j-1)` the matrix of the `z_j` is one half of a shift, whose symmetric part
has eigenvalues below `1/2`. The coupling has at most the norm `sum_j 2^(j-1) |t^j b_j|/c_1`, which is `1/2`
for `c_1 = 2 sum_j 2^(j-1) |t^j b_j|`. The symmetric part of a block matrix with diagonal blocks `A` and
`B` and a coupling `W` has at most the eigenvalue `max(m(A), m(B)) + |W|/2`. Together:
`max(t m, 1/2) + 1/4`.

## 15. A line that is covered by discs (EQ-SPEC-PSEUDO-002)

Let `R = R(z)`. From `R(z + d) - R(z) = -d R(z) R(z + d)` one gets by insertion

`R(z + d) = sum_(k=0)^(p-1) (-d)^k R^(k+1) + (-d)^p R^p R(z + d)`.

Norms give `x <= sum_(k<p) |d|^k r_(k+1) + |d|^p r_p x` for `x = |R(z + d)|`, `r_k = |R^k|`, so

`x <= sum_(k<p) |d|^k r_(k+1)/(1 - |d|^p r_p)` if `|d|^p r_p < 1`.

This is an increasing function of `|d|`, so the largest `|d|` for which it stays below `1/e` is found by
halving. With `p = 1` this is `|d| <= 1/r_1 - e`, the statement that a singular value changes at most by
the distance. For a matrix far from normal `r_k` is much smaller than `r_1^k`, and the discs with `p = 6`
are larger. For a chain of eight states 115 discs replaced 9,151.

**Why the line is enough.** Every connected part of the set `{|R(z)| >= 1/e}` contains an eigenvalue,
because `|R|` is subharmonic away from the eigenvalues and tends to zero far away. If the set does not
meet the line and all eigenvalues are to its left, no part of the set is to its right.

**Transfer functions.** With `C` on the left and `B` on the right:
`C R(z + d) B = sum_(k<p) (-d)^k C R^(k+1) B + (-d)^p C R^p R(z + d) B`, and `|R(z + d) B|` is bounded by
the first formula with `B`.

**Growth in time.** For `a <= t <= b` both `|exp(t A)| <= |exp(a A)| exp(m (t - a))` and
`|exp(t A)| <= |exp(b A)| exp(m' (b - t))` hold, with the growth rates of `A` and `-A`. The smaller one is
largest where they are equal, at `s = (log(q/p) + m' h)/(m + m')` after `a`. If `|exp(T A)| < 1`, then
`|exp((T + s) A)| < |exp(s A)|`, so the supremum is not beyond `T`.

## 16. An operator on a few functions (EQ-OPER-GAL-001, EQ-OPER-RES-001)

Let `V` be the span of `N` functions, `q_1, ..., q_n` an orthonormal basis of `V` in `L^2(mu)` and `K` a
linear operator. Write `K q_j = sum_i q_i M_ij + e_j` with `e_j` orthogonal to `V`, and factor
`<e_i, e_j> = (S^T S)_ij`. For `g = sum_j v_j q_j`

`(K - z) g = sum_i q_i ((M - z) v)_i + sum_j v_j e_j`, so `|(K - z) g|^2 = |(M - z) v|^2 + |S v|^2`.

The matrix of extended dynamic mode decomposition is `M`. An eigenvector of `M` makes the first term
zero; the residual is `|S v|/|v|`. The smallest residual at `z` is the smallest singular value of `M - z`
stacked on `S`. Two numbers `z, w` differ in it by at most `|z - w|`, so values on a grid bound it on a line.

**What a small residual means.** If `K` is normal, `|(K - z)^(-1)|` is one over the distance of `z` to the
spectrum, so there is a point of the spectrum within the residual. If `K` is not normal, `z` is in the
pseudospectrum of this size and nothing more.

**Data.** For fixed `z` and `g` the square of the residual is a quotient of two means. The mean of
`d_k = |g(y_k) - z g(x_k)|^2 - R^2 |g(x_k)|^2` is zero at the true `R^2`, so its standard error divided by the mean
of `|g|^2` is that of `R^2` to first order. The sums of `d_k` over consecutive batches allow for dependence
that is short compared with a batch (EQ-OPER-RES-002).

**Forecasts (EQ-OPER-PRED-001).** With `P` the projection on `V`: `K^n g - (P K)^n g` is the sum over
`k < n` of `K^(n-1-k) (1 - P) K (P K)^k g`. If `|K| <= 1`, its norm is at most `sum_k |S M^k v|`. For a
semigroup the sum becomes `integral_0^t |S exp(s M) v| ds`. The integrand changes at most with the rate
`|S M| |v|`, because `<v, M v> <= 0`; the trapezoidal rule with this rate gives an upper bound.

**Densities (EQ-OPER-DENS-001).** For a map that conserves `mu` let `a_n = <K^n g, g>`, `a_(-n) = a_n`, and
`rho_s(t) = (1/2 pi) sum_n exp(-s |n|) exp(-i n t) a_n = (1/2 pi) (2 Re <(1 - z K)^(-1) g, g> - |g|^2)` with
`z = exp(-s - i t)`. This is the spectral density smoothed with the kernel of Poisson. Since
`exp(-s |n|)` is a power series in `s`, the sum `sum_(k=1)^m (-1)^(k-1) C(m, k) rho_(k s)` has an error of
order `s^m` for smooth densities. For any `u` in `V` with `r = g - (1 - z K) u`,
`|<(1 - z K)^(-1) g - u, g>| <= |r| |g|/(1 - |z|)`. If `K` is unitary, take also `w` with
`r' = g - (1 - conj(z) K*) w`; then `<(1 - z K)^(-1) r, g> = <r, w> + <r, (1 - conj(z) K*)^(-1) r'>`. The first
term is computed, the second is at most `|r| |r'|/(1 - |z|)`, and `|r'| = |K g - (K - conj(z)) w|` is known from
`M` and `S`.

**Rates (EQ-OPER-RATE-001).** Let `H = -L` be symmetric with the rates `l_0 <= l_1 <= ...`. The eigenvalues
of `A = <q, H q>` are upper bounds in the same order. Suppose `l_k >= nu`. The operator `(H - nu)^(-1)` has at
most `k` negative eigenvalues, the most negative one being `1/(l_(k-1) - nu)`. Its Ritz values on the
functions `(H - nu) q` solve `(A - nu) x = t B x` with `B = <(H - nu) q, (H - nu) q>`, and Ritz values are upper
bounds: `1/(l_(k-i) - nu) <= t_i`, so `l_(k-i) >= nu + 1/t_i` for the negative `t_1 <= t_2 <= ...`.

**Divisions (EQ-OPER-SET-001, EQ-OPER-SET-002).** The indicator functions of the sets of a division, divided by
the roots of their masses, are orthonormal in `L^2(pi)`. The probability to stay in a set is the quadratic
form of `P` there, and only the symmetric part of `P` counts. The sum over `m` orthonormal functions is at
most the sum of the `m` largest eigenvalues. For two divisions of the masses `p` and `q = p P`, the numbers
`mass(A_k to B_k)/(p(A_k) q(B_k))^(1/2)` are entries of `D_p^(1/2) P D_q^(-1/2)` for two orthonormal families, and
their sum is at most the sum of the `m` largest singular values.

## 17. The slowest rate on a line (EQ-OPER-GAP-001, EQ-OPER-GAP-002)

`L f = D f'' + b f'` with the stationary density `pi`, `(D pi)' = b pi`. Write `N = D pi`.

**An identity.** Let `g > 0` and `l = D g' + b g = (N g)'/pi`. For a smooth `f` whose slope has compact
support put `f' = g p`. Then `L f = (N g p)'/pi = l p + D g p'` and

`integral (L f)^2 pi = integral (l^2 p^2 + 2 l D g p p' + D^2 g^2 p'^2) pi`.

The middle term is `integral l N g (p^2)' = -integral (l' N g + l^2 pi) p^2`. The squares of `l` cancel:

`integral (L f)^2 pi = integral (-l'/g) D f'^2 pi + integral D^2 g^2 p'^2 pi`.

If `-l'/g >= l_*` everywhere, then `|L f|^2 >= l_* <-L f, f>` for these `f`. They form a core if the ends
are not reached, so the spectrum of `-L` is `{0}` and a part of `[l_*, infinity)`. At a reflecting end `f' = 0`
and the boundary term vanishes too. A downward jump of `l/g` adds a positive multiple of a point mass to
`-l'/g`; so jumps down are allowed and jumps up are not. This is a formula of Chen and Wang; the proof
here is elementary.

**Inside.** Take an increasing `f` and `Q' = -f pi`, `g = Q/N`. Then `l = Q'/pi = -f` and `-l'/g = f' N/Q`. All
quantities are sums of positive terms, so the relative error stays near the rounding error also for
`l_* = 1e-100`. With `f` the slowest function the quotient is constant and equal to the rate.

**Outside.** For `g' = h g` with a constant `h` one gets `-l'/g = -b' - (b + D') h - D h^2`. With `h = 0` this is
the criterion of Bakry and Emery, `-b' >= l_*`. If `b'` tends to zero, `h = -b/(2 D)` gives nearly
`b^2/(4 D)`.

**Joints.** `l/g = -f N/Q` inside and `D h + b` outside. At the left end `D h + b >= -f N/Q` holds if
`Q >= -f N/(D h + b)`; the free constant of `Q` is chosen so, and on the right in the same way. Where the
parts from the left and from the right meet, `f_1/Q_1 <= f_2/Q_2` is needed. It holds if the number used
for the solution is slightly below the rate; the program tries losses from `1e-10` upward.

**From above.** For every `f` the rate is at most `integral D f'^2 pi / Var(f)`. With `f` constant outside of the
interval the numerator lives inside. The denominator is not smaller than the variance inside alone:
`integral (f - c)^2 pi` over the line is at least that over the interval for every `c`.

## 18. Invariant densities with proof (EQ-OPER-ULAM-001 to EQ-OPER-ULAM-006)

**Variation.** `L f = sum_i (f/|T'|) o T_i^(-1)` on the images of the branches. On branch `i` the variation of
`u = f/|T'|` is at most `s_i Var_i(f) + d_i integral_i |f|` with `s = sup 1/|T'|`, `d = sup |T''|/T'^2`. If `e` ends of
the image lie inside of the interval, the values of `u` there are jumps of the sum. For some `c` in the
branch `|u(c)|` is at most its mean, and `|u(end)| <= |u(end) - u(c)| + |u(c)|`. Together the jumps add at
most `Var_i(u) + (e/|I_i|) integral_i |u|`. So `kappa = max s_i (1 + [e > 0])` and
`B = max((1 + [e > 0]) d_i + e s_i/|I_i|)`. If `kappa` is not below one, the same constants of an iterated map are
used. Two ends that agree up to rounding leave a piece that may not exist. It has no length, and its
values at the ends are at most `s sup|f| <= s (Var f + |f|_1/|I|)`; it adds `2 s` to `kappa`.

**Coarse grid.** Let `p` replace a function by its means on cells of length `c`, and `L_c = p L p`. Then
`|u - p u|_1 <= (c/2) Var(u)`, so `|(L - L_c) u|_1 <= (c/2) (Var(L u) + Var(u))`, and

`|L^N h|_1 <= |L_c^N h|_1 + (c/2) sum_(j<N) (Var(L^(j+1) h) + Var(L^j h))`.

For `h` with mean zero `|L_c^N h|_1 <= a_N |h|_1`, where `a_N` is the largest distance of a row of the matrix
power to a fixed vector. With `Var(L^j h) <= A_j Var(h) + B_j |h|_1` one gets a matrix `M_N` of order two with
`(|L^N h|_1, Var(L^N h)) <= M_N (|h|_1, Var(h))`.

**Inverse.** `h = r + L h` gives `h = sum_(j<N) L^j r + L^N h`, so
`(|h|_1, Var h) <= (1 - M_N)^(-1) (N |r|_1, sum_j (A_j Var(r) + B_j |r|_1))` if the spectral radius of `M_N` is below
one. Better: `h = sum_(j<W) L^j r + L^W h`, and `L^W h` obeys the same equation with `L^W r`, whose variation is
at most `A_W Var(r) + B_W |r|_1`. After some steps only `|r|_1` counts. So `r` may have spikes and jumps of
order one, as long as its mean size is small.

**What is left over.** `h = f - g` with `r = L g - g`.

- Step functions: `r = (1 - p) L g + (p L g - g)`; the first part has at most the size `(c/2) Var(L g)`.
- One polynomial: `r` and `r'` are bounded on cells with Taylor models. The inverse branch is a
  polynomial `q` with `|T(q(y)) - y| <= e`; the exact point is within `e sup 1/|T'|`.
- Pieces: the density jumps at the images of the ends of the branches, at the images of these points,
  and so on; each step divides the jump by the slope. The pieces of `g` end at the computed points. Between
  two neighbouring points where `r` may jump it is smooth and is bounded as before. Next to them there are
  strips as narrow as the rounding errors, and there `r` is bounded by its supremum. The strips cost
  nothing in the mean, and their variation is forgotten.

**Mean values.** `integral phi (f - g)` with `integral (f - g) = 0` is at most half of the spread of `phi` times
`|f - g|_1`.

**Time averages.** With `phi` of mean zero under `f` the variance is `sum_(k in Z) Cov(phi, phi o T^|k|)`, and
`Cov(phi, phi o T^k) = integral phi L^k(phi f)`. With `w = phi f + L w` this is `2 integral phi w - integral phi^2 f`. The
computed `w` satisfies its equation up to what is left over and up to the errors of `f` and of the mean
value; the difference has mean zero after a multiple of `f` is added, which does not change the result.

## 19. Carleman linearization with a sharp bound (EQ-CARL-001 to EQ-CARL-003)

`z' = sum_m F_m z^(m)`, where `z^(m)` is the product `z x ... x z`. The products `z^(j)` obey
`(z^(j))' = sum_m A_(j,m) z^(j+m-1)`, where `A_(j,m)` is the sum over the `j` places of `F_m` at one place. In an
orthonormal basis of the symmetric products the norm of `z^(j)` is `|z|^j`, the norm of `A_(j,m)` is at most
`j |F_m|`, and the logarithmic norm of `A_(j,1)` is at most `j mu`, `mu = mu(F_1)`. The monomials with the
weights `(j!/a!)^(1/2)` are such a basis.

Let `y_j` solve the system cut after `N` and `e_j = z^(j) - y_j`. Then `e_j(0) = 0` and

`|e_j|' <= j mu |e_j| + sum_(m, j+m-1 <= N) j |F_m| |e_(j+m-1)| + sum_(m, j+m-1 > N) j |F_m| |z|^(j+m-1)`.

The scalar equation `r' = mu r + sum_(m != 1) |F_m| r^m`, `r(0) = |z(0)|`, has `|z| <= r`. Cut it in the same way, and
let `E_j` be the error for the power `j`. `E` satisfies the system above with equality and `r` in place of
`|z|`. All couplings are positive, so `|e_j| <= E_j` for all times: **the error is at most that of the same
cut for the scalar equation.** For one state with a positive nonlinear part this is an equality.

For squares only the scalar solution is `exp(mu t) r_0/(1 - q)` with `q = |F_2| r_0 (exp(mu t) - 1)/mu`. The cut
system is triangular, so `y_1` is a polynomial in `|F_2|` of degree `N - 1`, and it agrees with the expansion of
the exact solution up to there. Hence `E_1 = exp(mu t) r_0 q^N/(1 - q)`. With `mu = |F_1|` this is the bound of
Forets and Pouly; for `mu < 0` and `t -> infinity` the condition `q < 1` is `|F_2| r_0 < |mu|`, the condition of Liu
and others for dissipative systems.

In general `E` is computed from above. On a short step `r` is monotone, so it is at most the larger of its
ends; the coupled system with constant coefficients has a matrix exponential with positive entries after
a shift, and its series is summed from above.

**Coordinates.** The bound depends on the norm. Coordinates of eigenvectors, and of the equation of
Lyapunov, may give `mu < 0` where the given ones do not. The program computes the bound in all of them and
takes the smallest.

**Mean values.** The cut system is linear in the products of the start, so it carries their mean values.
The bound increases with `r_0`; for a law inside of a ball the bound at the radius holds for every start and
for the mean. For the covariance `|z^(2) - y_2| <= E_2`, and
`|C - C'| <= E_2 + 2 |m| E_1 + E_1^2` with the computed mean `m`.

## 20. Equations of low rank with a known residual (EQ-MATEQ-ADI-001 to EQ-MATEQ-ADI-003)

`F X M + M X F' - M X G G' X M + R R' = 0`. With `F = A`, `G = 0`, `R = B` this is the equation of a covariance, with
`F = A'`, `G = B`, `R = C'` that of the best feedback. Let `X_0` be symmetric with the residual `W W'`, that is,
`F X_0 M + M X_0 F' - M X_0 G G' X_0 M + R R' = W W'`, and `K = M X_0 G`, `F_K = F - K G'`.

**One step.** Take `N` with `F_K N = W E' - M N Gamma` for a small matrix `Gamma` whose eigenvalues have negative
real parts, and `X_1 = X_0 + N S N'`. The residual changes by

`F_K N S N' M + M N S N' F_K' - M N S (N'G)(N'G)' S N' M`
`= W E' S N' M + M N S E W' - M N (Gamma S + S Gamma' + S (N'G)(N'G)' S) N' M`.

If `T = S^(-1)` solves the small equation `Gamma' T + T Gamma + E E' + (N'G)(N'G)' = 0`, the last bracket is
`-S E E' S`, and the residual is `W_1 W_1'` with `W_1 = W + M N S E`. `T` is positive definite, so `X_1 >= X_0`.
Starting at `X_0 = 0` with `W = R`, the approximations grow and stay below the solution.

- Real shift `p < 0`: `N = (F_K + p M)^(-1) W`, `Gamma = p`, `E = 1`.
- Pair `p = a + i b`: `N = [Re V, Im V]` for `V = (F_K + p M)^(-1) W`, `Gamma = [[a, b], [-b, a]]`, `E = [1; 0]`. A
  small `b` makes the second block small; it is multiplied by `|a/b|`.

For `G = 0` this is the iteration of Li and White with the real form of Benner, Kürschner and Saak, for
`G != 0` that of Benner, Bujanović, Kürschner and Saak. The form with the small equation covers all of them.

**Inexact solutions.** If the computed `N` satisfies `F_K N = W E' - M N Gamma - D`, the residual gets the
additional part `-(D S N' M + M N S D')`, of norm at most `2 |D| |M N S|`. `D` is computed in every step. In the same
way the defect of the small equation enters with `|M N|^2`, and the errors of the sums with their usual
bounds. The total is `doubt`. So the reported residual `|W|^2 + doubt` is a bound for the factor that is returned,
not for an ideal one.

**Shifts.** After a round of shifts without control the remainder is `W = prod_i (A - conj(p_i) M)(A + p_i M)^(-1) R`.
For real eigenvalues in an interval the best numbers are known; for a power of two they follow from
arithmetic and geometric means (Wachspress). Otherwise the next shift is the approximate eigenvalue where the
product so far is largest (Penzl). A factorization costs about as much as ten solutions, and shifts are
added while the total cost falls.

**Error for a covariance.** Let `x' A x <= -a x' M x`. With `y = M^(1/2) x` the matrix `M^(-1/2) A M^(-1/2)` has the
logarithmic norm `-a` at most. The error `E = X - Z Z'` solves the equation with the residual as its source, so
`M^(1/2) E M^(1/2) = integral exp(A_y t) M^(-1/2)(W W' + rest) M^(-1/2) exp(A_y' t) dt`, and

`-|rest|/(2 a) <= M^(1/2) E M^(1/2) <= (|W|^2 + |rest|)/(2 a)`, norms in the coordinates `y`.

**Error for a feedback.** `D = X - Z Z'` satisfies `F_K D M + M D F_K' - M D G G' D M + W W' + rest = 0`, so it is at
most the solution `L` without the quadratic term, and `x' L x = integral |W' x(t)|^2 dt` along the motion with the
computed feedback. That motion need not lose energy at every time. Take
`V = |x|^2 + h x' X_0 x` (in the coordinates `y`). From `d/dt x' X_0 x <= -|K' x|^2 + r |x|^2` with
`r = |W|^2 + |rest|` and `d/dt |x|^2 <= -2 a |x|^2 + 2 |G| |x| |K' x|`, with `h = |G|^2/a`:

`dV/dt <= -(a - h r) |x|^2`, hence `integral |x|^2 dt <= (1 + h |X_0|) |x_0|^2/(a - h r)`,

and `X - Z Z' <= r (1 + h |X_0|)/(a - h r)`. **For every system whose energy falls without control the cost of the
computed feedback is known to be close to the best one.** The number is large if `|G|^2 |X_0|/a` is large; it is
multiplied by the residual, which can be made small.

**Rate of decay.** If the elimination of Cholesky for a symmetric matrix `S` ends with positive pivots,
then `S + dS = L L'` exactly with `|dS| <= g/(1 - g) tr(S)`, `g = (k + 1) u`, for at most `k` entries in a row of `L`
(Rump). So a successful factorization of `H - a M - c` with `c` above this bound proves `H >= a M`.

**Full matrices.** With `M^(-1) A = Q T Q*` the shifts are the eigenvalues, from the last one to the first.
After the step with `t_kk` the row `k` of `W` is zero, because `T - t_kk` maps into the span of the first `k - 1`
coordinates. A reflection of the columns of `W` leaves one column with an entry in the current row, and the
equation is linear in `W W'`, so only this column takes the step. After `n` steps `W = 0`: the factor is
exact up to rounding, and no square of a small number is formed. This is the method of Hammarling.

## 21. A large system in a small space (EQ-REDUCE-PROJ-001, EQ-REDUCE-PROJ-002)

`G(s) = C (s M - A)^(-1) B`. `V` has the columns of an orthonormal basis, `V' M V = 1`, and
`a = V' A V`, `b = V' B`, `c = C V`. Let `x(s) = (s - a)^(-1) b` and `z(s)' = c (s - a)^(-1)`. The residuals are

`R(s) = B - (s M - A) V x(s) = (B - M V b) + (A V - M V a) x(s)`,
`S(s)' = C - z(s)' V' (s M - A) = (C - c V' M) + z(s)' (V' A - a V' M)`,

because `s x = a x + b`. `V' R = 0`, and therefore

`G(s) - c (s - a)^(-1) b = C (s M - A)^(-1) R(s) = S(s)' (s M - A)^(-1) R(s)`.

Let `H = -(A + A')/2` be positive definite and `f = (i w M - A) x`. Then `x* H x = Re x* f`, so
`|x|_H^2 <= |x|_H |f|_(H^-1)`, and for every frequency

`|G(i w) - G_V(i w)| <= |S(i w)|_(H^-1) |R(i w)|_(H^-1)`.

Nothing has to be known about eigenvalues, and no constant enters. If `M^(-1) B` and `M^(-1) C'` belong to the
space, the constant parts of `R` and `S` vanish; otherwise the product would not go to zero for high
frequencies, while the error does. The gain of `F' (i w - a)^(-1) b` with `F F' = (A V - M V a)' H^(-1) (A V - M V a)` is at
most twice the sum of its singular values of Hankel (section 22 with no state left). Rough as this is, it
costs one triangular form, and the product of two small numbers is far below what is needed.

**Which space.** The bound is a product of one residual for the inputs and one for the outputs. A space
that reproduces the outputs well but not the states has large residuals: for a plate with 256 temperatures
the balanced space of eight states has an error of `7e-11` and a bound of `3e-4`. The space of both factors of
the Gramians has a bound of the same size as its error. The reduction therefore takes two steps: first
this space, with the bound above; then balanced truncation of the small system, with its own bound.

**Noise.** `M dx = A x dt + B dW` and the small system with the same `W`. The mean square of the difference is
`1/(2 pi) integral |G - G_V|^2 dw <= sup_w |S(i w)|^2 1/(2 pi) integral |R(i w)|^2 dw`, and the last factor is
`tr(F' P F)` with the covariance `P` of the small system.

**Rounding.** `V' R` is not exactly zero, and `A V - M V a` is not exact. The products `V' R` are computed with
correctly rounded sums; what is left enters with `|x| <= |b|/a_0` and `|z| <= |c|/a_0` for the decay rate `a_0`.
Errors in the matrix `(A V - M V a)' H^(-1) (A V - M V a)` are bounded entry by entry, and a diagonal matrix that
is larger than every matrix with such entries is added.

## 22. Balanced truncation (EQ-REDUCE-BT-001, EQ-REDUCE-BT-002)

`P = L L'` and `Q = N N'` solve the equations for inputs and for outputs. With `N' M L = U S V'` the matrices
`T = L V S^(-1/2)` and `W = N U S^(-1/2)` satisfy `W' M T = 1` and turn both Gramians into `S`. Leaving out the last
states gives a stable system with

`sup_w |G(i w) - G_r(i w)| <= 2 (s_(r+1) + ... + s_n)`

(Enns, Glover). With no state left the bound is twice the sum of all `s_i`, which was used in section 21. If
the states that are left out follow at once, `0 = A_21 x + A_22 z + B_2 u`, the error is zero for constant inputs
and the bound is the same (Liu and Anderson).

The values `s_i` come from factors and not from `P Q`, so they are accurate down to about `1e-15 s_1`. What
rounding adds to the bound is `64 n u s_1`.

## 23. A kernel as a short sum of products (EQ-INTEQ-DEG-001, EQ-INTEQ-DEG-002)

`K = A + E` with `A(x, t) = sum_k a_k(x) b_k(t)` and `|E| <= e` on the square; the expansion and `e` come from
EQ-TEN-ENC-001. In the maximum norm the operators obey `|E g| <= L e |g|`.

**The equation for the sum.** `v = f + c A v` has the form `v = f + c sum_k w_k a_k` with `w_k = integral b_k v`.
Inserting gives `w = g + c M w` with `M_km = integral b_k a_m` and `g_k = integral b_k f`. If `N = (1 - c M)^(-1)` exists,

`(1 - c A)^(-1) g = g + c integral sum_km a_k(x) N_km b_m(t) g(t) dt`,

which is checked by insertion. Its norm is at most `R = 1 + |c| L sum_km |a_k| |N_km| |b_m|`.

**The error.** Let `u` solve `u = F + c K u`, where the expansion `f` of `F` has the error `r`. Subtracting the
equation of `v` gives `(1 - c A - c E)(u - v) = (F - f) + c E v`. Since
`(1 - c A - c E)^(-1) = (1 - (1 - c A)^(-1) c E)^(-1) (1 - c A)^(-1)`, its norm is at most `R/(1 - R |c| L e)` if the
divisor is positive, and the inverse exists by the series of Neumann. This is EQ-INTEQ-DEG-002.

**Rounding.** `M`, `g` and all series have intervals as coefficients. `N` and `w` come from a verified linear
solver, so they hold for every matrix in the intervals.

## 24. Determinants and eigenvalues (EQ-INTEQ-DET-001, EQ-INTEQ-EIG-001)

`1 - c K = (1 - c A)(1 - T)` with `T = c (1 - c A)^(-1) E`, and the determinant of a product is the product of the
determinants. For the sum of products `det(1 - c A) = det(1 - c M)`.

The kernel of `T` is `c E(x, t) + c^2 integral sum_km a_k(x) N_km b_m(s) E(s, t) ds`, so it is at most `q/L` with
`q = |c| L e (1 + |c| L sum_km |a_k| |N_km| |b_m|)`. Therefore `|tr T| <= q`, the norm of Hilbert and Schmidt is at
most `q`, and `|tr T^j| <= q^j` for `j >= 2`. For `q < 1`

`|log det(1 - T)| = |sum_j tr T^j/j| <= q + sum_(j >= 2) q^j/j <= q + q^2/(2 (1 - q))`.

The matrix `1 - c M` is known in intervals. For its midpoint `D` and any matrix `D + G` in the intervals
`det(D + G) = det(D) det(1 + D^(-1) G)`, and `|det(1 + X) - 1| <= (1 + |X|)^n - 1`, because every eigenvalue of `X` is at
most `|X|`. The norm is the sum of the absolute values of all entries. `det(D)` is computed with fractions.

**Eigenvalues.** In polynomials of Legendre with the norm one, `A` is a finite matrix. If `K` is symmetric,
`K = (A + A')/2 + (E + E')/2`, and the second part has a norm of at most `L e`. By the theorem of Weyl the
eigenvalues of `K` and of the first part differ by at most this number. The computed eigenvectors `V` of the
symmetric matrix `S` are not exactly orthogonal. With `t = |V' V - 1|_F` the polar factor `Q` of `V` obeys `|V - Q| <= t`,
so `|S Q - Q diag(s)| <= |S V - V diag(s)|_F + t (|S|_F + max |s|)`, and the theorem of Weyl applies to `Q diag(s) Q'`.

## 25. Equations with a memory (EQ-INTEQ-VOLT-001 to EQ-INTEQ-VOLT-003)

**The bound.** Let `d = f + c integral_a^x K p - p` for a polynomial `p`. The error `z = u - p` obeys
`z = d + c integral_a^x K z`, so `|z(x)| <= |d| + |c| integral_a^x |K(x, t)| |z(t)| dt`. The function `|d| v` with
`v = 1 + |c| integral_a^x |K| v` satisfies this with equality, and the iteration of both inequalities shows
`|z| <= |d| v`.

`v` may fall again when `K` becomes small, so it is not replaced by its value at the end. On pieces
`I_1, ..., I_m` of equal length `h` let `k_ij` bound `|K|` on `I_i x I_j` and `V_i` bound `v` on `I_1, ..., I_i`. Then

`V_i <= max(V_(i-1), (1 + |c| h sum_(j<i) k_ij V_j)/(1 - |c| h k_ii))`.

`k_ij` comes from the kernel with intervals for `x` and `t`. For `K = 40 (1 - x)^4` on `[0, 1]` this gives `378`;
`exp(max K)` is `2e17`.

**The residual.** `d` contains the integral of `K p` over the past. With `t = a + (x - a) r` the kernel becomes a
function on a square, `K(x, a + (x - a) r) = sum_k a_k(x) b_k(r) + e`, and `s = (x - a)/L` turns the integral into
`L s sum_k a_k(x) q_k(s)` with `q_k(s) = integral_0^1 b_k(r) p(s r) dr`. If `p = sum_m p_m s^m`, then
`q_k = sum_m p_m s^m integral_0^1 b_k(r) r^m dr`. The coefficients `p_m` of a polynomial of the degree 40 are of the
order `1e29` and cancel, so these sums are taken with fractions. The way back to Chebyshev polynomials uses
`s = cos^2(y/2)` for `2 s - 1 = cos y` and

`cos^(2 m)(y/2) = 2^(1 - 2 m) (C(2 m, m)/2 + sum_(j=1)^m C(2 m, m - j) cos(j y))`.

A first version expanded the kernel on the square of `x` and `t`. For `2 exp(-9 (x - t))` on an interval of the
length three it had to represent numbers up to `1e12` that are never used, and the bound of the error was
useless. With the triangle it is `1.5e-10`.

**A power of the distance.** With `x = a + L z^q` and `t = a + L (z r)^q`

`(x - t)^p dt = L^(1+p) z^(q p) (1 - r^q)^p z^q q r^(q-1) dr`, and `(1 - r^q)^p = (1 - r)^p (1 + r + ... + r^(q-1))^p`.

The last factor is smooth on `[0, 1]`, so a Gauss rule with the weight `(1 - r)^p` converges fast. The solution
near `x = a` is a series in powers of `x - a` and of `(x - a)^(1+p)`. In `z` these are powers of `z^q` and
`z^(q (1+p))`. For `p = -1/2` and `q = 2` both are whole numbers.

**Derivatives of fractional order.** The derivative of Caputo of the order `0 < s < 1` is
`integral_0^x (x - t)^(-s) u'(t) dt/Gamma(1 - s)`. Integrating the equation `D^s u = g(x, u)` with the order `s` gives
`u(x) = u(0) + integral_0^x (x - t)^(s-1) g dt/Gamma(s)`: the initial condition is the ordinary value `u(0)`. The
derivative of Riemann and Liouville is the derivative of the integral of the order `1 - s`. Its equation gives
`u(x) = w x^(s-1)/Gamma(s) + integral_0^x (x - t)^(s-1) g dt/Gamma(s)`, where `w` is the limit of the integral of the
order `1 - s` at zero. The solution is infinite at zero unless `w = 0`. Both equations are equations of
Volterra with `p = s - 1`; only the right-hand side differs.

## 26. The largest eigenvalue (EQ-MVA-TW-001)

`F_2(x) = det(1 - K_x)` with the kernel of Airy `K_x(u, v) = integral_0^inf Ai(u + x + w) Ai(w + v + x) dw = (B^2)(u, v)`
[REF-TRACY-WIDOM-1994], and `F_1 = det(1 - B)` [REF-FERRARI-SPOHN-2005]. These statements are taken from the
literature.

**Slope.** With `u -> u - x/2` the kernel `B` becomes the fixed kernel `Ai(u + v)` on `(x/2, inf)`. For a fixed kernel
`G` on `(s, inf)` the derivative of `log det(1 - G)` with respect to `s` is `R(s, s)` with `R = (1 - G)^(-1) G`: moving
the lower end by `ds` removes the part `G(s, s) ds` of the trace, and in general the resolvent takes the place of
`G`. With `ds = dx/2` and `R = G + G (1 - G)^(-1) G`

`(log det(1 - B))' = (Ai(x) + <b, (1 - B)^(-1) b>)/2`, `(log det(1 + B))' = (-Ai(x) + <b, (1 + B)^(-1) b>)/2`,

`b(u) = Ai(u + x)`. The sum of both is `<b, (1 - B^2)^(-1) b>`.

**Digits in the tail.** For large `x` both `1 - F_1` and the entries of `B` are tiny. Elimination of `1 - B` step by
step only needs `B`: with the pivot `1 - b_kk` the entries become `b_ij + b_ik b_kj/(1 - b_kk)`, and
`log det(1 - B) = sum log(1 - b_kk)`. Nothing is subtracted from one, so `1 - F_1 = -expm1(log det(1 - B))` keeps its
relative accuracy. `1 - B` and `1 - B^2` are positive definite, so no exchange of rows is needed.

## 27. The energy of a process (EQ-PROC-ENERGY-001, EQ-PROC-ENERGY-002)

`X = sum_k m_k^(1/2) Z_k g_k` with the eigenvalues `m_k` and eigenfunctions `g_k` of the covariance, so
`Q = sum_k m_k Z_k^2` and `E exp(-s Q) = prod_k (1 + 2 s m_k)^(-1/2)`.

**Contour.** For `Re s < 0` inside the region of convergence `P(Q > x) = E 1(Q > x)` and
`1(y > x) = -1/(2 pi i) integral exp(s (x - y))/s ds` along a line left of zero, for `y != x`. Taking the mean gives
EQ-PROC-ENERGY-002; right of zero the same integral is `P(Q <= x)`. The function `s x + log E exp(-s Q)` is convex on the
real line and has one minimum. A path through this point in the imaginary direction has the largest modulus
there. The path may be bent to the left, because all singularities lie on the real line at or below
`-1/(2 m_1)`, and the parabola goes around them. The integrand then falls like a normal density, and the
trapezoidal rule converges like `exp(-c/h)`.

**The rest.** For `m_k = A k^(-v)`, `k > n`, a sum `sum g(m_k)` is close to `integral_n^inf g(A k^(-v)) dk`. With
`y = (n/k)^(v-1)` this is `S integral_0^1 g(m(y))/m(y) dy`, where `S = A n^(1-v)/(v - 1)` is the sum of the weights and
`m(y) = S (v - 1)/n y^(v/(v-1))`. The sum of the squares is `S^2 (v - 1)^2/(n (2 v - 1))`, which fixes `v`. A Gauss rule
with 12 nodes gives 12 weights with multiplicities. This model is an assumption about the spectrum. The
sum and the sum of the squares are right in any case.

## 28. First passage through a moving limit (EQ-PROC-PASSAGE-001)

Let `x_0 < S(0)` and let `g` be the density of the first passage. A path that is above `S(t)` at the time `t` has
crossed before: `1 - F(S(t), t | x_0, 0) = integral_0^t g(s) (1 - F(S(t), t | S(s), s)) ds`. For `s -> t` the function `F`
tends to `1/2`. Differentiating with respect to `t` gives

`g(t) = -2 d/dt F(S(t), t | x_0, 0) + 2 integral_0^t g(s) d/dt F(S(t), t | S(s), s) ds`.

Also `f(S(t), t | x_0, 0) = integral_0^t g(s) f(S(t), t | S(s), s) ds`. Any multiple `2 k(t)` of this equation may be added.

**Choice of `k`.** With the equation of Kolmogorov `d/dt F(S(t), t | y, s) = (S' - m) f + v^2/2 f'` for the drift `m` at
`S(t)` and the volatility `v`. For `y = S(s)` and `s -> t` the density has the variance `v^2 (t - s)` and
`f' = -(S' - m)/v^2 f` up to smaller terms. So `d/dt F = (S' - m)/2 f + ...`, and `k = (m - S')/2` removes the part
that grows like `(t - s)^(-1/2)`. What is left is of the order `(t - s)^(1/2)`, and the equation has one solution.

**Short times.** `g` contains the factor `exp(-c/t)`, whose derivatives are large near zero. The code writes
`g = h exp(-z^2/2)/((2 pi)^(1/2) d t)` with the distance `z` between mean and limit in units of the deviation `d`, and
solves for `h`. All exponents are combined before the exponential function is taken, so a density of
`1e-200` keeps its digits.

For a start above the limit all signs change.

## 29. Sets with proved bounds (EQ-SETS-SUPPORT-001 to EQ-SETS-CZ-002)

**Bounds from multipliers.** For `A z = b` and `|z_j| <= w_j`

`r'z = r'z - y'(A z - b) = b'y + sum_j (r_j - (A'y)_j) z_j <= b'y + sum_j w_j |r_j - (A'y)_j|`

for every `y`. The best `y` gives equality. So an approximate `y` from any solver gives a bound that is valid and
close, and only this one sum has to be evaluated with care. If the sum is negative for `r = 0`, there is no `z`.

The products are rounded, and `math.fsum` rounds once more. A scalar product of `n` terms with the computed
terms `t_i` differs from the computed sum by at most `2 u sum |t_i|` with `u = 2^(-53)`, plus `n` times the smallest
positive number. These bounds are added to the terms.

**Existence.** Let `e` be an approximate solution with room to all bounds. The equations that fail are solved
exactly by changing as many variables: `A_B d = b - A e` is a square system, and the verified solver encloses its
exact solution. If `e_B + d` stays in the box and the other conditions hold for all `d` in the enclosure, an exact
solution exists.

**Padding.** Rounding a linear image leaves an error `|dG| e + |dc|` in every coordinate, which is at most the sum
of the errors of all entries. It is added to `p`. Errors in the conditions are added to `s`. Under a further map `M` the
box `p` becomes `|M| p`. For a turn this grows by up to `n^(1/2)` in every step, without need. As soon as `p` is not
negligible, it is written as `n` generators, whose image is exact.

**Reduction.** Forgetting the bound of one variable, and replacing columns by boxes, only adds points. The
variable is chosen by how far the other conditions let it leave the interval from -1 to 1, times the length of its
column.

## 30. Invariant sets (EQ-REACH-INV-001, EQ-REACH-INV-002)

**The smallest set.** Every closed invariant set contains all sums `w_0 + A w_1 + A^2 w_2 + ...`, and these sums form
an invariant set. Let `|x|_L = |L'x|` be a norm with `|A x|_L <= q |x|_L`, `q < 1`; `P = L L'` from the equation of Stein for
`A/q_0` with a number `q_0` between the largest modulus of an eigenvalue and one gives such a norm. For
`F = W + ... + A^(s-1) W + B_r`

`A F + W = W + A W + ... + A^(s-1) W + A^s W + A B_r`, and `A^s W + A B_r` lies in `B_(m + q r)`.

So `F` is invariant if `m + q r <= r`. The sum of all terms from `s` on lies in the same ball, because
`sum_(k >= s) |A^k w|_L <= m/(1 - q) = r`. Therefore `F` contains the smallest set. In a direction `d` both differ by the ball
and by the omitted rest, each at most `h_(B_r)(d)`.

The computed matrices `M_k` replace `A^k`. With `|A M_k w - M_(k+1) w|_L <= e_k` for all `w` in `W` the same proof works for
`m + sum_k e_k` in place of `m`. The ball is stored as an ellipsoid with a rounded matrix; its size in the norm is
bounded again, and `r` gets the room for it.

**The largest region.** `h'(A x + w) <= k` for all `w` is `(A'h)'x <= k - h_W(h)`. If this inequality is added to the
region, or if it follows from the inequalities that are there, then `h'x <= k` holds one step later for every
state of the region. When this is true for every inequality of the region, the region is invariant. An
inequality follows from the others if the support function of the region in its direction is at most its
level, and an upper bound of the support function proves it. The level of every new inequality is reduced by
the rounding error of `A'h` over the box and by `1e-12` of its size, so the comparison has room.

## 31. Unknown forces (EQ-REACH-WORST-001, EQ-REACH-TUBE-001)

**Linear systems.** With `p' = A'p`, `p(0) = c` the solution of `x' = A x + B w + d` satisfies

`c'x(T) = p(T)'x(0) + integral_0^T p(t)'(B w(T - t) + d) dt`,

because the derivative of `p(T - s)'x(s)` with respect to `s` is `p(T - s)'(B w(s) + d)`. The largest value takes the
support function of the initial set for the first term, and `|b_i'p(t)|` times the size of the force for every force
under the integral. The maximum over all forces is attained, so the formula is no estimate.

On a step the series `p(t_0 + s h) = sum_j s^j v_j`, `v_j = (h/j) A'v_(j-1)` is a polynomial. The integral of the size of a
polynomial is exact where its sign does not change; the interval is divided until the parts that are left are
negligible. After the last term the terms fall faster than a geometric series, which bounds the rest.

All errors of `p` obey the same linear system. In the norm `|L'e|` with `L L' = P`, `(A - q)P + P(A - q)' = -1`, they grow at
most like `exp(m t)`, where `m` is the largest eigenvalue of the even part of `L'A'L'^(-1)` and is computed with a proof. For a
stable system `m` is negative, so the errors do not pile up, and the same number bounds everything that comes
after the last step of a time span without end.

The largest value over all times is found by dividing the time span: on a part the first sum is at most its value
at the end, and `h_X(p + e) <= h_X(p) + h_X(e)`.

**Nonlinear systems.**

Let `x' = f(x) + w`, `y' = f(y)`, `x(0) = y(0)` and `z = x - y`. Then `z' = J z + w` with `J = integral_0^1 f'(y + t z) dt`. For the
norm `|z|_L = |L'z|`

`d/dt |z|_L <= m |z|_L + |w|_L`, `m = max eig (S + S')/2`, `S = L'J L'^(-1)`,

because `d/dt |L'z|^2 = 2 (L'z)'S (L'z) + 2 (L'z)'L'w`. On a step of length `h` with constant `m` the right-hand side is
linear, and its solution `r` with `r' = m r + |w|` is monotone, so the largest value is taken at an end.

`J` is needed on the segment between `y` and `x`. The code guesses a radius `g` for the step, encloses `f'` on the
boxes of `y` widened by `g`, and computes the radius that follows. If it is not larger than `g`, the guess was
right: if `|z|` left `g` for the first time during the step, the bound would hold until then and exclude it.

## 32. Barrier functions (EQ-DYN-BARRIER-001 to EQ-DYN-BARRIER-003)

Let `B' + k B <= 0` along a solution while it is in the region. Then `exp(k t) B` does not rise, so `B(x(t))` is not
positive if `B(x(0))` is not. Unsafe states have `B >= m > 0`. If the border of the region has `B >= m` as well and the
start lies in the region, the solution cannot reach the border.

`k = 0` is the usual condition. At an equilibrium in the region it forces `B' = 0`, so the matrices of the sums of
squares are singular there and no proof with rational numbers survives rounding. With `k > 0` and `B < 0` at
the equilibrium there is room. The search tries a few values of both signs in units of the fastest rate.

**Noise.** For `dx = f dt + S dW` let `L B = grad B f + tr(S S'B'')/2 <= c` in the region, and let `t_0` be the first time at
which an unsafe state or the border of the region is reached, or `T`. By the formula of Dynkin
`E B(x(t_0)) <= B(x(0)) + c E t_0 <= g + c T`. `B` is never negative, and at least one if the unsafe states were reached, so
the probability of this is at most `E B(x(t_0))`.

**Numbers with a proof.** The smallest `g + c T` belongs to singular matrices. Let `y*` be the numbers of the
minimum and `y_0` numbers for which all matrices are regular. For `0 < a <= 1` the matrices of `(1 - a) y* + a y_0` are
regular, because the conditions are linear. The code takes the smallest `a` from a list for which the rounded
numbers can be proved. The proof is made again from the polynomials of the user, in rational arithmetic, for
each condition on its own.

## 33. Fields with noise (EQ-SPDE-TAIL-001, EQ-SPDE-REG-001)

**The rest.** `(1 + l^2 m)^(-s) <= (l^2 m)^(-r)` for `0 <= r <= s`, because `(1 + x)^(-s) <= (1 + x)^(-r) <= x^(-r)`. So a term is at
most `C |w|^(-2 (r + 1))` with `C = strength^2/(2 kappa l^(2 r))`, where `w` is the vector of wave numbers `w_i = h_i n_i` with `h_i = pi/L_i`, or
`2 pi/L_i` with two functions per number for periodic fields.

A function that is left out has more waves than `n_i` in at least one direction `i`. In this direction the sum over
`n > n_i` is at most the integral from `n_i` on, because the terms fall. In every other direction the number of waves is
either zero, or the sum over all positive numbers is at most the integral from zero on. So for a set `S` of directions
with waves

`sum <= C 2^(1 + |S|)_periodic/(h_i prod h_j) integral_(E_i)^inf integral_((0, inf)^S) (y^2 + |z|^2)^(-(r + 1)) dz dy`.

With `n = |S|` the inner integral is `y^(n - 2 r - 2) (pi^(1/2)/2)^n Gamma(r + 1 - n/2)/Gamma(r + 1)`, and the outer one gives
`E_i^(n - 2 r - 1)/(2 r + 1 - n)`. Both are finite for all `S` exactly if `2 r + 2 > d`.

**Values at points.** `|e_k(x)|^2 <= prod 2/L_i`, so the variance at a point is finite if `sum q_k/a_k` is. For white noise in
the plane the sum grows like the logarithm of the number of functions. For the differences,
`|e_k(x) - e_k(y)| <= C min(1, |w| |x - y|)`, and `min(1, x)^2 <= x^(2 a)` for `0 <= a <= 1`: the variance of `u(x) - u(y)` is at most
`C |x - y|^(2 a) sum |w|^(2 a - 2 s - 2)`, which is finite for `a < s + 1 - d/2`. In time `1 - exp(-a_k t) <= (a_k t)^b` for `0 <= b <= 1`
gives in the same way `t^b` for the variance with `b < s + 1 - d/2`, so half of the exponent for the size. Normal variables
have all moments, so the theorem of Kolmogorov turns this into the size of single paths.

## 34. Exact models, conserved quantities and symmetries (EQ-SYM-OBS-001 to EQ-SYM-FIELD-002)

**The largest closed set.** Let `W` be a space of functions of finite dimension. If `U` in `W` has `L U` in `U`, then `U` lies in
`V_0 = W`, and if it lies in `V_k`, it lies in `V_(k+1) = {p in V_k : L p in V_k}`. So `U` lies in all `V_k`. The dimensions fall, and
as soon as two of them agree, `V_(k+1) = V_k` is closed itself. It contains every closed `U`, so it is the largest one, and
it is found after at most `dim W` steps.

The step from `V_k` to `V_(k+1)`: for a basis `v_i` of `V_k` take the remainder `R_i` of `L v_i` modulo `V_k`. The combinations
`sum c_i v_i` with `sum c_i R_i = 0` form `V_(k+1)`. With the reduced echelon form of `V_k` the remainder is unique, and the
equations for `c` are linear with fractions.

**Mean values.** For `p` in `V` Ito's formula gives `d p(x) = L p dt + (grad p)'s dW`. If the last term is a martingale,
`E p(x(t)) = p(x(0)) + integral_0^t E L p(x(u)) du`, a linear equation of finite size for `E v`. If `|f| <= C (1 + |x|)` and
`|a| <= C (1 + |x|^2)`, all moments are bounded on finite time spans, and the last term is a martingale.

**The exponential.** Let `N` be the largest sum of absolute values of a row of `B`. In the norm of the largest entry
`|B c| <= N |c|`. The computed term is `T_k = B T_(k-1)/k + r_k` with `|r_k| <= 2^(-p)/2`, so its error obeys `e_k <= N e_(k-1)/k + 2^(-p)/2`. After
the term `K` the exact terms fall at least by the factors `N/(K + 1), N/(K + 2), ...`, all below `q = N/(K + 1) <= 1/2`. The weights `c` of
the observables are used and not the start: `c . exp(t A) v = (exp(t A') c) . v`. So an error of a component of `v(0)`
enters with the weight that it has in the result, and not with a norm.

For a square `(E + D)^2 = E^2 + E D + D E + D^2`, so the error of a computed `E` turns into at most `2 |E| |D| + |D|^2` with the
computed `|E|`, plus one half unit for each entry of a row.

**Factors and logarithms.** `L log|p| = L p/p`. If `L p = k p` with a polynomial `k`, this is a polynomial, and it joins the linear
equations as one more column. For populations `x_i' = x_i g_i(x)` every variable is such a factor, which gives the
conserved quantity of Lotka and Volterra.

**Symmetries.** Let `F_s` be the flow of `v` and `y(t) = F_s(x(t e^(-c s)))`. That `y` solves `y' = f(y)` for all `s` means
`F_s' f = e^(c s) f` along the flow. The derivative by `s` at zero is `(grad v) f - (grad f) v = c f`, and the equation for all `s` follows from
it, because both sides obey the same linear differential equation in `s`.

For `[f, v] = c f` and `[f, w] = d f` the identity of Jacobi gives
`[f, [v, w]] = [[f, v], w] + [v, [f, w]] = c [f, w] + d [v, f] = c d f - d c f = 0`. Brackets of fields of degree one have degree one, so
these symmetries form a Lie algebra.

**What is complete and what is not.** The searches are complete for the stated spaces of functions, because null
spaces of rational matrices are computed exactly. They are not complete for functions with a higher degree, and
for systems with additional variables they use the relations that are listed. If a relation were missing, a
quantity could be missed, but none could be found that is not conserved: `L p = 0` is checked as an identity
between polynomials.

## 35. Lifted models with inputs (EQ-OPER-LIFT-001 to EQ-OPER-LIFT-003)

**The error.** Along a solution `v = v(x(t))` satisfies `v' = Dv(x) (f + sum u_j g_j) = M v + r` with `M = A + sum u_j N_j` and
`r = r_0 + sum u_j r_j`. This is an identity for any matrices. The prediction has `z' = M z`, so `e = v - z` obeys `e' = M e + r`, and
over a step with constant `M`

`e(t + h) = exp(h M) e(t) + integral_0^h exp((h - s) M) r(x(t + s)) ds`.

While `x` stays in the region, `|r| <= rho` entry by entry. The series of the exponential gives `|exp(s M)| <= exp(s |M|)`, so the
integral is at most `D = integral_0^h exp(s |M|) ds rho = sum_(k >= 1) h^k |M|^(k-1) rho/k!`. Its terms are computed until the rest, a
geometric series, is negligible. Unrolling the steps gives `x - C z = C e` as a sum of products `C P_(k,j+1)` with vectors
that are at most `D_j`, and the largest value of such a scalar product is `|C P_(k,j+1)| D_j`.

**Leaving the region.** Suppose the state is in the tube at `t_k` and the tube, widened by `h F` with the largest rate `F` on the region,
lies inside of the region. If the state left the region during the step, take the first time at which this happens. Before
it the rate was at most `F`, so the state moved by less than `h F` and cannot have reached the border. So it stays inside, the
bound of the residual holds during the whole step, and the tube contains the state at `t_(k+1)`. During the step the
state is at most `s F` from its place at the beginning and at most `(h - s) F` from that at the end, so it is at most `h F/2` from one
of them.

**Dropped products.** For a function `v_i` that contains a state with an input, `Dv_i g_j` is a polynomial in `x`, not a constant. The
model without products puts all but its mean value into the residual. This part has the size of the input and does not
become small with more functions. With products it is a combination of the functions as long as its degree is below that
of the dictionary, and only the functions of the highest degree keep a residual.

## 36. Shape of sets and modes of a sample (EQ-TOP-CELL-001 to EQ-STAT-MODES-002)

**One piece per cell.** Let `S = {f <= 0}` and `df/dx_j >= 0` on a box `B`. For `x` in `S` and `B` and `0 <= s <= 1` the point with
`x_j` replaced by `x_j - s (x_j - a_j)` lies in `B`, and `f` is not larger there. So `(x, s)` runs through `S` in `B`: this is a deformation
of `S` in `B` onto `S` in the side `x_j = a_j`, and it leaves the side fixed. The side is a box with one dimension less, and the
argument is repeated. It ends in a box `B*` on which the sign of `f` is known. If `f <= 0`, the set in `B*` is all of `B*`, which
can be shrunk to a point; if `f > 0`, it is empty, and then so was `S` in `B`. A single step may use any direction whose slope
keeps its sign on the current side, also one whose slope changes sign on the whole cell. For `{f < 0}` the same steps apply,
because they do not raise `f`.

**Parts.** The sets `S_i = S in B_i` are closed, finitely many, connected or empty, and cover `S`. If `S_i` and `S_k` have a common point,
their union is connected. Conversely the unions over the groups of touching cells are closed and disjoint, so no two groups
belong to the same part. Cells that share only an edge or a corner need no test: around a point that belongs to both,
the cells that contain it are connected by sides, and each of these sides contains the point. For a cell that lies
inside of `S` the whole side belongs to `S`. If some contacts are not decided, joining all of them gives groups that are certainly separate, and
every group with a proved point contains at least one part: a lower bound.

**Counting.** For closed sets `X`, `Y` the Mayer-Vietoris sequence gives `chi(X or Y) = chi(X) + chi(Y) - chi(X and Y)`. With `X`, `Y` the
set in the two halves of a box, `X and Y` is the set in their common side, a box again, so `chi` follows by recursion down to
the pieces above. The numbers are those of Cech cohomology, which needs no assumption on the border of `S`; for a set with a
regular border they are the usual ones. By Alexander duality the highest number `b_(d-1)` of a compact set in `R^d` is the
number of bounded parts of its complement. A part of the box without `S` belongs to the unbounded one exactly when it meets
the border of the box. In space this leaves one unknown number, `b_1 = b_0 + b_2 - chi`. In the plane nothing is left, and
`b_0 - b_1 = chi` compares three calculations on different divisions.

**What is proved.** Values and slopes are enclosed with outward rounding, comparisons of coordinates are exact because
neighbouring cells share the same numbers, and all other steps are counting. If `f` has a zero with a zero slope inside of the
box, no cell around it is ever decided; the search then stops at the limit of cells or of their size and says so.

**Levels.** Let `K_t` be the union of the closed cells whose corners have values `<= t`, and let `f` change by at most `e` on every cell.
A point `x` in `K_t` lies in a cell with a corner `c`, `f(c) <= t`, so `f(x) <= t + e`. A point with `f(x) <= t` lies in a cell all of whose
corners have values `<= t + e`. The two families contain each other after a shift by `e`, and the stability theorem bounds the
distance of the diagrams by `e`. A pair that is matched with nothing has a length of at most `2 e`. Replacing `f` by `min(f, c)` does
not increase differences, so the change matters only where values below the last level of interest occur.

**Pairs on a grid.** Parts are joined along edges by rising level, and the younger one ends. In the highest dimension the same is
done with the rest for falling levels, with one additional cell for the outside. In space the loops remain: columns of
squares that close no cavity are eliminated modulo two. For points the columns are treated from the last to the first, so
that a set of points that already ends a feature is never reduced; and at the distance `min_i max_k d(i, k)` one point is joined with all
others, the whole is a cone, and nothing is left to compute.

**Modes.** Inside of the band of radius `r` around `F_n` lies `F` with probability at least `1 - a`, for every law and every `n`. On this event the
number of modes of `F` is at least the smallest number of any distribution function in the band. A continuous `G` lies in
the band exactly when `i/n - r <= G(x_i) <= (i - 1)/n + r` for all `i`. Among all lines through these gates the shortest one has the
smallest number of changes between convex and concave. The two points far outside with the values 0 and 1 add the slope
zero of the tails. `D_k` is the radius at which the number falls to `k`; it was compared with the solution of linear programs over all
positions of the changes.

The number of values that show a second mode follows: if the distance of `F` to the laws with one mode is `D`, a radius below `D/2` is
sufficient, `n >= 2 log(2/a)/D^2`. The test of [EQ-STAT-MODES-002] needs about an eighth of that, because it uses that the distance
of a sample with one mode is much smaller than the radius of the band.

## 37. Effective properties (EQ-PDE-PERIOD-001 to EQ-PDE-PERIOD-004)

**Two principles.** The effective matrix `A` of `-div(a grad u) = f` with a rapidly repeating coefficient is defined by the potentials that solve
`div(a (e + grad p)) = 0` on one period: `A e = <a (e + grad p)>`. For any periodic `w`

`<a |e + grad w|^2> = <a |e + grad p|^2> + <a |grad(w - p)|^2>`,

because the mixed term `<a (e + grad p) . grad(w - p)>` vanishes after an integration by parts. The first term is `e . A e`. For a flux `q` with
`div q = 0` and `<q> = A e` the difference `q - a (e + grad p)` has the mean value zero and no loss, so its product with `e + grad p` has the mean
value zero, and `<|q|^2/a> = e . A e + <|q - a (e + grad p)|^2/a>`. With `j = A e` the first term is `j . A^(-1) j`.

**Matrices.** For a direction `x` insert `w = sum x_i p_i` into the first principle: `x . A x <= x . U x`. For the second take `q = sum c_i q_i`, which has
the mean value `J c`: `(J c) . A^(-1) (J c) <= c . V c`. With `c = J^(-1) y` this is `A^(-1) <= J^(-T) V J^(-1)`, and taking inverses turns the order around:
`A >= J V^(-1) J'`.

**Errors of the solver.** Nothing was assumed about `p_i` and `q_i` except that the first are periodic and the second have no loss. Potentials
that are continuous on a grid always qualify. The fluxes come from an iteration and lose the residual `s`, which has the mean value zero.
`s = div_h grad_h g` is solved exactly with Fourier transforms, and `F - grad_h g` has no loss up to rounding. The energies differ from the
smallest ones by the square of the error of the solver, so an accuracy of `1e-5` is enough.

**The coefficient between the points.** On a cell Taylor's formula gives `|a(x) - a(c) - grad a(c) . (x - c)| <= r`. For the upper bound `a` is
replaced by the plane plus `r`. For a function with kinks the plane has the middle of the range of the slopes, and the mean value theorem gives
half of the width of the range times half of the cell for `r`. Since `|e + grad w|^2 >= 0`, the integral does not become smaller. This is true for every
direction at the same time, so the matrices keep their order. For the lower bound the same is done with `1/a` as a function of its own.

**Integrals.** In direction `j` the slope of a potential that is linear in every variable does not depend on `x_j` and is linear in each
other variable. Write it as a sum of products of centred variables `t_k` in `[-1/2, 1/2]`. These products are orthogonal,
`<t_k^2> = 1/12`, and a factor `t_k` from the plane couples the terms that differ by `t_k`. A flux in direction `j` is linear in `x_j` only.

**Checks.** Layers in any direction, two materials in a checkerboard (`sqrt(a_1 a_2)`), products `f(x) g(y)`, media that are equal to their own
reciprocal after a shift (effective value one), and in the plane the relation `A(1/a) = R A(a)^(-1) R'` with a quarter turn `R`, which
holds for every medium.

**Diffusion.** The generator of `dX = -D grad V dt + sqrt(2 D) dW` is `D exp(V) div(exp(-V) grad .)`. The spreading over long times follows from the
same equation on the period with `a = exp(-V)`, and the density of the position within the period is `exp(-V)/<exp(-V)>`, which gives the
division by the mean value. In one variable the harmonic mean `1/<exp(V)>` is the effective value of `exp(-V)`.

## 38. Enclosures as straight code (EQ-VER-COMP-001)

Nothing new is proved here; the point is that nothing changes. The recorded program is a list of operations in an order in which every
operand comes first. For a sum the class computes `s = a + b` and its rounding error `e` with six operations and moves `s` by one step
if `e` has the wrong sign or is not finite. For a product it selects the two corner products from the signs of the ends, moves both by one
step, and treats zeros and infinite ends separately. The translation writes the same statements with local names. Divisions, powers
and functions are still calls of the class with the same arguments. So both ways perform the same floating-point operations in
the same order, and the test compares the results bit by bit, together with the errors that are raised.

The names in the text are numbers of operations and names of functions from a fixed list. Constants and exponents are passed as
objects and never become text, so no data can change the code.

On the cells of one division the functions `exp`, `sin` and so on meet the same end points many times, because dividing a cell in one
direction keeps the ends in all others. Their bounds depend on one double only and are remembered, at most 16384 for each function.

## 39. Inputs that reach a goal (EQ-CTRL-STEER-001, EQ-CTRL-STEER-002)

**What the derivative sees.** Let `Phi(T, t)` be the derivative of the flow of the system with the inputs `u`. A small change `v` of the inputs moves the
end point by `integral_0^T Phi(T, t) sum_i g_i(x(t)) v_i(t) dt`. Without drift and at `u = 0` the state does not move, `Phi` is the unit
matrix, and the integral stays in the span of the fields `g_i(x_0)`. Brackets do not appear, although they allow every direction. Along a
loop the fields are carried back by `Phi`, which turns them: `Phi(T, t) g_i(x(t))` contains the brackets of the fields that were used
with `g_i`. The loops for which the derivative does not have full rank are the singular ones. For systems whose brackets span
all directions they are exceptional, but they exist, and a search can come near them. `authority` is the smallest singular value; the
change of the inputs for a change `r` of the goal has at most the size `|r|/authority`.

**Steps.** `J' (J J')^(-1) r` is the shortest solution of `J s = r`. The step is shortened until the distance falls by a share of what
the linear model promises. A trial that leads through a pole of the fields counts as a failed one. If a start cannot be
integrated, its loops are made smaller.

**Effort.** The waves are divided by their mean square, so the integral of the squared inputs is `T |c|^2`. Lagrange's condition for the smallest
`|c|^2` with `F(c) = x*` is `c = J' y`. The vector `J' (J J')^(-1) (J c + r)` is the shortest one with `J c_new = J c + r`; at a point that
reaches the goal it equals `c` exactly when `c` lies in the range of `J'`. Its direction is one of descent: `c_new - c` is minus the part of `c`
in the null space of `J`. The curvature of `F` is not used, so the convergence is linear, and the search stops after a fixed number of
steps with whatever it has.

**A known case.** For `x' = u_1`, `y' = u_2`, `z' = x u_2 - y u_1` the coordinate `z` is twice the area that the path encloses. From zero to
`(0, 0, z)` the shortest closed path around the area `|z|/2` is a circle with the length `sqrt(2 pi |z|)`, and with constant speed the effort is
`2 pi |z|/T`. The circle is a single wave, so it belongs to the inputs that are searched.

**A proof.** The plan is a formula for the inputs. `verified_flow` applied to `rates` encloses the end point for the inputs as they are
stored, and the distance to the goal is then proved and not measured.

## 40. Subspaces and models for all parameters (EQ-OPT-GRASS-001 to EQ-REDUCE-PARAM-002)

**Angles.** The singular value decomposition `X'Y = P C Q'` turns both bases so that corresponding columns `x_k`, `y_k` have the products
`x_i . y_k = c_k` for `i = k` and zero otherwise. Then `y_k - c_k x_k` is orthogonal to the first space and has the length `s_k = sqrt(1 - c_k^2)`, and the shortest
way turns every `x_k` into `y_k` in the plane of both. The logarithm is the sum of the unit vectors in these directions times
the angles. If several cosines agree to all digits, for example for small angles, the turned columns are not unique and the
directions are not orthogonal to each other. The formula divides by the lengths only in the ratio `t/sin t`, which is then one up to
rounding, so the result keeps an absolute error of the size of rounding. The difference `Y Q - X P C` is formed twice, because the first one
loses digits.

**Mean value.** The derivative of `sum w_k d(M, X_k)^2/2` is `-sum w_k log_M(X_k)`. The iteration is a step of descent with the length one. For
spaces within 45 degrees of one space the minimum is unique.

**Interpolation.** The logarithms of all given spaces at one of them are vectors in one linear space, and a weighted sum of them is again a
tangent vector. If the weights depend linearly on the values that are interpolated and reproduce them at the nodes, the
family passes through all given spaces. The weights come from cubes of distances and a linear function. For one parameter this is
the natural cubic spline. Nothing bounds the error of the space.

**Two spaces.** A balanced model has one space for its states and another one that weighs the equations. For the rods of the campaign the
smallest cosine of the angles between both is only 0.02 to 0.05. A projection that uses the first space for both purposes loses a
factor of ten in accuracy, so both spaces are interpolated. The price is that the pair can stop to fit: the inverse of `W' M V` grows,
and the model can be unstable although the large system is not. This is a question of finitely many eigenvalues and is checked.

**One space for all.** For a space `S` that contains the inputs and outputs the error of the projected system is at most a product of two
residuals ([EQ-REDUCE-PROJ-001]). It vanishes for a system whose balanced states of all orders belong to `S`, and it changes
continuously with the parameters. Collecting the space where the bound is largest is a greedy search. It can stop at the limit of the
number of systems, and `converged` says so. The projected system is small, its balanced truncation has the bound of
[EQ-REDUCE-BT-001], and the errors add up by the triangle inequality for transfer functions.

**Fixed parts (EQ-REDUCE-PARAM-003).** The bound of a projection consists of norms of residuals in the energy norm, norms of rounding errors, and
numbers of the small system. If the matrix is a sum of fixed parts with shares, the residual is linear in the shares and its products are
quadratic. Only the norm depends on the parameters in another way. For symmetric positive semidefinite `E_q` and `t = min_q t_q(p)/t_q(p_0)`
the difference `E(p) - t E(p_0)` is a sum of `E_q` with weights that are not negative. So `E(p) >= t E(p_0)`, and the inverse matrices have the opposite order.
A part whose share is zero at the reference only adds energy. Whether a part is semidefinite is proved by the discs of Gershgorin with
a small number `d_q` for rounding, or by a factorization of `E_q + d_q`. What the numbers `d_q` hide is at most
`sum_q |t_q(p) - t t_q(p_0)| d_q |x|^2`, and `|x|^2` is at most the energy of the reference divided by its rate and by the least eigenvalue of `M`.
Several references are stored, and the one with the most even ratios is used.

**What was measured.** For a woven plate with 900 temperatures the bound of a projection on the interpolated space was a hundred times
larger than its error, because the residuals of four functions are large. For the union of three spaces with 48 functions the bound was `5e-6`, and models with three or
four states had bounds that were 1.2 to 2 times their error.

## 41. Derivatives of fractional order (EQ-FRAC-DEF-001 to EQ-FRAC-ML-001)

**Differences in place of the derivative.** Write `f'(s) = -d/ds (f(t) - f(s))` in `J^(1-a) f'` and integrate by parts. The end `s = t` gives nothing,
because `f(t) - f(s)` falls like `t - s` and `(t - s)^(-a)` grows more slowly. The start gives `t^(-a) (f(t) - f(0))`, and the
derivative of the weight gives `a (t - s)^(-a-1)`. The quotient `(f(t) - f(s))/(t - s)` is smooth, so a Gauss rule with the
weight `(t - s)^(-a)` converges fast.

**The term between both derivatives.** `J^(1-a) f = J^(1-a) (f(0) + J f') = f(0) t^(1-a)/Gamma(2-a) + J J^(1-a) f'`. The ordinary derivative of this
is `f(0) t^(-a)/Gamma(1-a) + D_C^a f`. For an equation `D^a x = l x` the transform is `s^a X - s^(a-1) x(0) = l X` with Caputo and
`s^a X - c = l X` with the other derivative, where `c` is the limit of `J^(1-a) x`. So `X` is `s^(a-1)/(s^a - l)` times `x(0)`, or
`1/(s^a - l)` times `c`. The first is finite at `t = 0`, the second one behaves like `c t^(a-1)/Gamma(a)`.

**Noise of a sum of Grunwald.** For Caputo the sample `x_0` enters as the oldest sample with the weight `g_n` and as the base of all differences with
`-sum g_k`; all others enter once. Independent errors add their squares. Without the base the sum of all squares is
`sum_k g_k^2 = Gamma(1+2a)/Gamma(1+a)^2`, the coefficient of `z^0` in `(1-z)^a (1-1/z)^a`.

**Contour.** On the parabola `s = m (1 + i u)^2` a singularity `p` lies on the line with the imaginary part `1 - (phi(p)/m)^(1/2)`, where
`phi(p) = (|p| + Re p)/2` is the crossing of the parabola through `p`. This is why the code sorts the roots by `phi`: between two
neighbours the integrand is analytic in a strip, and the sum over even steps converges like `exp(-2 pi c/h)`. The integrand is
large if `m` is large, and then rounding errors are large, too. The contour with the smallest integrand at the crossing is close to
the saddle point and gives a result without cancellation. If `1/Gamma(b-a)` is zero, the leading part of the integrand,
`-exp(s) s^(a-b)/z`, has no singularity and its integral vanishes; this is a cancellation, and `E_(a,b)(z) = E_(a,b-a)(z)/z` avoids it.

## 42. Equations with memory (EQ-FRAC-IVP-001, EQ-FRAC-IVP-002)

Applying `J^a` to `D_C^a x = f` gives the integral equation, because `J^a J^(1-a) x' = J x' = x - x(0)`. For `x' = v` and `w = J^(1-a) v` the
second relation is the integral equation of `D_C^(1-a) w = v` with `w(0) = 0`. So a term `D^a x` of any order below one needs one component.

If `f` is analytic, the solution near the start is a double series in `t` and the powers `t^(a_i)`. In `z = (t/L)^(1/q)` with whole `q a_i` it is
an ordinary power series, and polynomials in `z` converge exponentially. With other `a_i` the smallest power that is not whole is at
least `z^3`, and the products of such powers are smoother. On later pieces the distance to the start is at least the length of the
piece, so the solution is analytic in an ellipse with the sum of half axes `3 + 8^(1/2) = 5.8`, and `n` nodes give an error like
`5.8^(-n)`.

An integral over the piece itself has the kernel `(t - s)^(a-1)`. With `s = L (z r)^q` the kernel is `(1 - r)^(a-1)` times a smooth
function of `r`. The integrals over earlier pieces depend only on the difference of the numbers of the pieces, except for the first
one, so they are computed once for each difference.

If `f` jumps at `t_1`, the solution behaves behind `t_1` as it does behind the start, with powers of `t - t_1`. The interval is divided there, and
the integral over everything before `t_1` is added to the known part. Close to `t_1` the distance of a node from the earlier piece
can be as small as `10^(-100)`. It is computed from the time since the switch and not from the difference of two times, because
a difference in double precision would be zero, and an integral of a small order still feels that distance.

## 43. Memory as states (EQ-REDUCE-MEM-001, EQ-REDUCE-MEM-002)

**Mixture.** `integral_0^inf r^(-b)/(s + r) dr = pi s^(-b)/sin(pi b)` for `|arg s| < pi`. With `r = exp(y)` the integrand is
`F(y) = exp((1-b) y)/(s + exp(y))`.

**Even sums.** By the formula of Poisson `h sum_j F(y_0 + j h)` is the sum of `exp(i x_k y_0)` times the integrals of `F(y) exp(i x_k y)` over all whole `k`,
with `x_k = 2 pi k/h`. The integral is the one above with `1 - b + i x_k` in place of `1 - b`: `pi s^(-b + i x_k)/sin(pi (1 - b + i x_k))`.
The term `k = 0` is the wanted value. On the imaginary axis `|s^(i x)| = exp(-x arg s) = exp(-+ pi x/2)`. Relative to the wanted
value the terms `k` and `-k` together have at most the size `sin(pi b) 2 cosh(pi x_k/2)/|sin(pi (1-b+i x_k))|`, which is close to
`2 sin(pi b) exp(-pi x_k/2) = 2 sin(pi b) exp(-pi^2 k/h)`. It does not depend on the frequency.

**Slow and fast rates.** For `r` far below `|s|`, `1/(s + r) = 1/s - r/s^2 + r^2/s^3 - r^3/s^4 + r^4/(s^4 (s + r))`. For `r` far above, with `q = 1/r`,
`1/(s + r) = q - s q^2 + s^2 q^3 - s^3 q^4 + s^4 q^5 - s^5 q^5/(s + r)`. On the imaginary axis `|s + r|` is at least `|s|` and at least `r`. The
terms that are left out of the grid are geometric series, so their moments are known exactly. A Gauss rule with two nodes has the same
first four moments, and with it only the last terms of both formulas are left. For the fast rates the rule belongs to the measure
`w q^2` in `q`, and a constant repairs the moment `m_(-1)`; it is not negative, because a Gauss rule for `1/q` is too small. The nodes lie
between the rates that they replace, so all states are stable, and all weights are positive.

**Rounding.** All terms `w/(i w' + r)` lie in one quarter of the plane, so the size of the sum is at least the sum of the sizes divided by the
root of two, and rounding errors are not amplified.

**A closed loop.** With the memory `K (1 + d)`, `|d| <= e`, in place of `K`, a loop with the gain `L` has `1/(1 + L + L d)` in place of `1/(1 + L)`. The
relative change is `L d/(1 + L + L d)`, at most `e |L|/(|1 + L| - e |L|)` as long as the denominator is positive. Close to a sharp resonance
`|1 + L|` is small, and the same memory gives a larger error.

## 44. Boxes for the states of a cell (EQ-REACH-CELL-001, EQ-REACH-CELL-002)

**Ends.** On a part of the box of states with the middle `c` and half widths `r`, let `x = c + r s`, `s` in `[-1, 1]^n`. The verified flow gives polynomials with
`|x(t_k; s) - p_k(s)| <= R_k` for all `s` of the part ([EQ-VER-ODE-005]). A cell is `|s - m| <= h`. Taylor's formula at `m` has the first term `p_k(m)`, the second
`sum_j d_j p_k(m) (s_j - m_j)`, and a rest with the second derivatives between `m` and `s`. As `|s_i| <= 1`, a term `c_a s^a` has second derivatives of at most
`|c_a| a_i (a_j - [i = j])`, and their sum over all terms is the matrix `H`. So the end lies in the box of the record. The part is chosen as large as
possible. It is accepted for cells whose width is at least five times the rest `R_k`; this choice changes the width of the boxes and not their truth.

**Rounding.** A value is a naive sum of `T` products of a coefficient and a monomial of degree up to `d`. Each monomial has a relative error of at most `d u`, and the sum of `T`
products adds `T u`, with `u = 2^(-53)`. With all `|s_i| <= 1` the error is at most `(T + d + 2) u sum |c_a|`, and for the `n` slopes with factors up to `d`
altogether `n d` times this. The margin is `2 u (T + d + 4)(1 + n d) sum |c_a|`, twice this number. The lines of the grid are `a + w k` with an
error of at most `4 u max(|a|, |b|)`. Every cell is widened by `10^(-9)` of its width and `16 u max(|a|, |b|)`. If this is more than a thousandth
of the width, the call refuses.

**On the way.** For a function with two derivatives on `[0, h]`, the distance from the chord is at most `t (h - t)/2` times the largest second derivative, so at most `h^2/8` times it. Here
`x'' = J(x) f(x)`, enclosed in the box around the whole step. A state with a rate of change that has one sign during a step is smallest at the start or at the
end. Without this remark a cell at a limit could never be shown to move inward, because the bend would seem to carry it across.

**Additions.** Let `x' = f(x) + w(t)` and `y' = f(y)` with the same start, and `z_i = |x_i - y_i|`. By the mean value theorem `f(x) - f(y) = M (x - y)` with a matrix `M` in the
hull of all Jacobi matrices between `y` and `x`. Where `z_i` has a derivative, `z_i' <= M_ii z_i + sum_(j != i) |M_ij| z_j + |w_i|`. With `A_ii = sup J_ii` and
`A_ij = sup |J_ij|` the right side is `A z + W`. `A` has no negative entries beside the diagonal, so the solutions of `v' = A v + W` with `v(0) >= z(0)` stay above `z`
(the comparison theorem for such systems). `v(h) = exp(A h) v(0) + integral_0^h exp(A s) ds W`. With `A = P - c`, `c = max(0, -min A_ii)`,
`exp(A h) = exp(-c h) exp(P h)` and all terms of the series of `exp(P h)` are positive. For `h |P| <= 4` forty terms leave out less than `10^(-20)` of the
sum. In the integral `exp(-c s)` is replaced by one.

The suprema belong to the box in which `x` and `y` are, and this box follows from `z`. If a guess for `z` leads to a bound that is not larger than
the guess, the guess is right: the first time at which `z` would pass it cannot exist.

**Mixtures of inputs.** A controller that switches fast between the inputs `u_1, ..., u_m` has a field in the convex hull of `f(x, u_j)`. Its distance from a field `f` in the middle is at most
`max_j |f(x, u_j) - f(x)|` in every component. If the inputs are numbers, `f(x) = f(x, v)` with the middle `v` of the inputs, and
`f_i(x, u_j) - f_i(x, v)` is a slope in the input times `u_j - v`. In this form a component without the input has the distance zero. The difference of two enclosures would
give the width of the box instead, and the bounds became five times as wide in the example of a car.

## 45. Which cells are safe, which are lost, and how long it takes (EQ-REACH-KEEP-001, EQ-REACH-TIME-001)

Let `K` be the set of all states from which some controller keeps the limits for ever against all forces.

**Safe cells.** Let `S` be a set of cells such that every cell of `S` has an input `u` and a time `T` for which all paths from the cell keep the limits until `T` and end in cells of `S`, for all
forces. From a state in `S` apply this input for this time. The state is then in `S` again, and so on. So `S` lies in `K`. The union of two such sets is one as well, so
there is a largest one. The search starts with all cells without an answer and removes a cell when all its moves lead out. A move that has failed never becomes
good again, because the set only shrinks, so every cell passes through its list of moves once.

**Lost cells.** Let `L` be a set of cells with numbers `k(C)` such that for every cell of `L` there is a force for which, whatever mixture of inputs is used, all paths break a limit before some time,
or are at one time in cells of `L` with smaller numbers. From a state of `L` this force leads after at most `k` decisions out of the limits. So `L` and `K` have no common
state. The search adds a cell when all cells that its box touches are in `L`. The force may depend on the state, as in a game in which the other side moves last.

A closed cell contains its sides. A state on the line between a safe and an undecided cell is safe. No line belongs to a safe and to a lost cell, since both
answers are true.

**Finer grids.** An answer for a cell is an answer for all its parts. When the cells are halved, only those without an answer are examined again. All statements above
hold for sets of cells of different sizes.

**How fast the strip gets thin.** A move adds up to one cell on each side, because the box is rounded to whole cells. Along a border that is followed by a solution for the time
`T_b` with moves of the length `T` there are `T_b/T` such errors. So the width of the strip is proportional to the width of a cell. With shorter moves the number
of errors grows. This is why inputs may be held for several periods.

**Upper bounds of the time.** `T+` is defined from the target outward. A move from `C` with the duration `t` gives `t + max T+` over all cells at its end. By induction over the order of the values, the controller
that takes the best move arrives within `T+(C)`. Cells get their values in increasing order, as in the algorithm of Dijkstra, except that a move is ready only
when all its cells have a value.

**Lower bounds.** Let some controller reach the target from a state of `C` in the time `T` against the force that belongs to the best option of `C`. This option has a time `t`, cells `B` in
which the state can be at `t`, and a time `e` before which the target cannot be touched. If the target is reached until `t`, then `T >= e`. Otherwise the state is at the time `t`
in a cell of `B`, and `T - t` is left. By induction over the whole part of `T/t_0`, where `t_0` is the shortest time of all options, `T - t` is at least `min T-` over `B`. In both cases
`T >= min(e, t + min_B T-) = T-(C)`. A cell gets its value when all its options have one, and an option has one as soon as the first of its cells has, because the
values are found in increasing order.

**Known answers.** They were used as references. A cart with the acceleration `b` and an unknown push up to `w` stops within `v^2/(2 (b - w))`. A car with the speed `s` and the turning rate `r` needs
the distance `(s/r)(1 - |cos a|)` from the heading `a`, because it can turn back or turn on. A pendulum at the top, `x'' = k^2 x + u`, has `e = k x + v` with `e' = k e + u + w`, which can be held
only for `|e| <= (U - w)/k`. A stock with interest, `x' = g x - y`, `y' = u`, `|u| <= c`, has the borders `g x = y - q + q exp(-y/q)` and
`g x = y + q - q exp((y - g b)/q)` with `q = c/g`: the solutions with full change that end in the corners `(0, 0)` and `(b, g b)`.
