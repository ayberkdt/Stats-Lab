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

