# Derivations

The records of the [equation registry](../../equation-registry.md) state formulas. This
file shows why they hold where the argument is not in a textbook, or where the library
relies on a detail. `|.|` is the Euclidean (Frobenius) norm, `|.|_2` the spectral norm.

## 1. The error of a truncation is a sum of squares

Let `T` be a table and `M` its unfolding with the first index as row. With an orthonormal
basis `U` of some columns, the first step replaces `M` by `U U'M`. The rest of the
algorithm works on `U'M`, a table with one index less, and ends with some `N` instead of
`U'M`. The result is `U N`, and

`M - U N = (1 - U U') M + U (U'M - N)`.

The columns of the first part are orthogonal to the range of `U`, those of the second lie
in it. So `|M - U N|^2 = |(1 - U U')M|^2 + |U'M - N|^2`, because `U` preserves norms.
The first term is the sum of the squared singular values that were dropped. The second
is the squared error of the same algorithm for a smaller table. By induction the squared
error is the sum of all squared singular values that were dropped at all bonds.

Two consequences are used. The error is known without a comparison with `T`. And the
allowed square `e^2 |T|^2` can be spent like a budget: a bond may take the remaining
budget divided by the number of remaining bonds, and what it does not use is left to the
others. The sum never exceeds the budget.

For a given train the same holds if the cores behind the current bond have orthonormal
rows: then the singular values of the current core are those of the unfolding of the
whole table.

## 2. A bound of a norm from the blocks of the cores

Let `N(.)` be a norm of matrices with `N(A x B) <= N(A) N(B)` for Kronecker products; the
spectral norm and the largest sums of absolute values in rows or columns have this
property with equality. A matrix in train form is

`A = sum over a_1, ..., a_(d-1) of A_1[., .][1, a_1] x A_2[., .][a_1, a_2] x ... x A_d[., .][a_(d-1), 1]`,

so by the triangle inequality `N(A) <= sum prod_k N_k[a_(k-1), a_k]` with
`N_k[a, b] = N(A_k[., .][a, b])`. The right side is the product of the small matrices
`N_k`. For a Kronecker sum with cores `[[1, 0], [A_k, 1]]` it is `sum_k N(A_k)`, which is
the spectral norm itself if all `A_k` are positive semidefinite.

`|A|_2 <= |A'A|_F^(1/2)` holds because the squared singular values of `A` are the
singular values of `A'A`, and the largest one is at most the root of the sum of squares.
`|A|_2^2 <= |A|_1 |A|_inf` is the bound of the spectral radius of `A'A` by its largest row
sum.

## 3. What the small systems inherit

With `P` the matrix that maps the entries of one core to the table, `P'P = 1`. For a
symmetric matrix the values `v'P'A P v = (P v)'A (P v)` with `|v| = 1` are values of the
same form for `A`, so all eigenvalues of `P'A P` lie between the smallest and the largest
one of `A`. For a matrix with `x'A x > 0` the small matrix has the same property and is
regular: `P'A P v = 0` would give `v'P'A P v = 0`. For a matrix that is only regular it
can be singular; an example is `A = [[0, 1], [1, 0]]` with `P = [1, 0]'`, where
`P'A P = 0`. This is why `structure="general"` solves the normal equations.

## 4. Partial traces find the axes of a sum and of a product

Let `B = B_1 x 1 x 1 + 1 x B_2 x 1 + 1 x 1 x B_3` with symmetric parts of the sizes `p`,
`q`, `r`. The partial trace over the last two indices is
`q r B_1 + (r tr B_2 + q tr B_3) 1`, which has the eigenvectors of `B_1`; likewise for the
others. In the basis of all three `B` is diagonal, so that its diagonal is all of it. For
`B = B_1 x B_2 x B_3` the partial trace is `tr(B_2) tr(B_3) B_1`, with the same
conclusion, unless a trace is zero. For a positive definite `B` every diagonal entry in
any orthonormal basis is `u'B u > 0`.

## 5. The error of an exponential sum for `1/x`

For `x > 0` the substitution `t = e^s` in `1/x = integral_0^inf e^(-x t) dt` gives
`1/x = integral f(s) ds` with `f(s) = exp(s - x e^s)`.

*Trapezoidal rule.* By Poisson's formula `h sum_k f(k h) = sum_m F(m/h)` with
`F(y) = integral f(s) e^(-2 pi i y s) ds`. With `u = x e^s`,
`F(y) = x^(-1) x^(2 pi i y) Gamma(1 - 2 pi i y)`. The term `m = 0` is `1/x`. The others have
the absolute value `x^(-1) |Gamma(1 + 2 pi i m/h)|`, and
`|Gamma(1 + i z)|^2 = pi z / sinh(pi z)`. So the error relative to `1/x` is at most
`a(h) = 2 sum_(m >= 1) (y_m / sinh y_m)^(1/2)`, `y_m = 2 pi^2 m/h`, for every `x`.

*Large nodes.* For `s >= s_1 >= 0` and `x >= 1` the function `f` decreases, because
`f'/f = 1 - x e^s <= 0`. So the sum over the nodes above `s_1` is at most
`integral_(s_1)^inf f ds = exp(-x e^(s_1)) / x`. Relative to `1/x` this is at most
`exp(-e^(s_1))`.

*Small nodes.* They have the weights `w_i = h t_i` and the exponents `t_i = e^(s_i)`,
which form geometric series below `t_0 = e^(s_0)`:
`sum w_i t_i^(j-1) = h t_0^j / (e^(j h) - 1)`. They are replaced by one term with the same
total weight `W` and the mean exponent `b`. Taylor's formula at `b` for `g(t) = e^(-x t)`
with `0 <= g'' <= x^2` gives
`0 <= sum w_i g(t_i) - W g(b) <= (x^2 / 2) sum w_i (t_i - b)^2 = (x^2/2) v`,
`v = sum w_i t_i^2 - (sum w_i t_i)^2 / W`. Relative to `1/x` this is `x^3 v / 2`, which is
largest at `x = q`.

The three parts are added. The step, the first and the last node are chosen so that they
take one half and twice one quarter of the tolerance.

## 6. From the scalar to the matrix, without the condition number

In the eigenbasis `V` of a Kronecker sum `A` is diagonal with the entries `l`, and the sum
of exponentials `B` has the entries `S(l / c) / c` with the smallest eigenvalue `c`. For
`A x = b` the coefficients of `x - B b = (1 - B A) x` are those of `x` times
`1 - (l / c) S(l / c)`, which section 5 bounds by `e`. With mass matrices `V'M V = 1`, so
that the Euclidean norm of the coefficients is `(x'M x)^(1/2)`.

The bound does not contain the condition number because it compares with `x`, not with
`b`. A residual gives less: a small residual allows an error that is larger by the
condition number.

## 7. Exact scalar products

A float is `m 2^e` with an integer `m`. For a core with the smallest exponent `e_k` all
entries are integers times `2^(e_k)`. The recursion of the scalar product,
`S_k = sum_i G_k[i]' S_(k-1) H_k[i]`, uses products and sums of integers only, so that
`<a, b> = n 2^(sum of all e_k)` with an exact integer `n`. The three products in
`|a - b|^2 = <a, a> - 2 <a, b> + <b, b>` are brought to one exponent; their cancellation
costs nothing. For `n 2^E` with even `E` and `n` shifted to at least 130 bits, the integer
root `ceil(sqrt n)` rounded up to 53 bits is at least the root and at most `1 + 2^(-51)`
times as large.

## 8. The error of a tree is a sum of squares as well

In the hierarchical form every node `t` projects the table onto a subspace `R_t` of the
products of its indices, `T_(j+1) = P_(j+1) T_j` with `P_(j+1)` acting on the indices of
the node of step `j + 1` only. The error is the sum of the parts `(1 - P_(j+1)) T_j`.
They are orthogonal to each other: the part of step `i + 1` is orthogonal to the range of
`P_(i+1)`, and all later tables stay in this range. On the same level this holds because
projections that act on different indices commute. For a parent it holds because its
subspace is chosen inside the product of the subspaces of its children. So the squared
error is the sum of the squared singular values that were dropped at all nodes. The usual
statement, an error of at most `(2d - 3)^(1/2)` times the best one, follows from it: the
part of every node is at most the error of the best form.

## 9. Why adding one has rank two

Let `S_m` be the matrix `(S_m u)_i = u_(i+1)` for `m` digits, with ones at the places
`(i, i + 1)`. If the first digit does not change, the others are raised by one. If it
changes from zero to one, all others were ones and become zeros. So
`S_m = I x S_(m-1) + J x C_(m-1)`, `C_m = J' x C_(m-1)`, `S_1 = J`, `C_1 = J'`, where `J` has
its one at the place `(0, 1)`. The pair `(S_m, C_m)` is a linear function of
`(S_(m-1), C_(m-1))` with the matrix `[[I, J], [0, J']]`; this is the core. For
`2 - S - S'` the same is done with the triple of the matrix, the shift down and the shift
up, whose last members are `2 I - J - J'`, `-J` and `-J'`.

## 10. What entries that were kept back can tell

Entries at random places that were not used for a fit measure its error at places of the
same kind. They do not show that the table is known. For the value `v` of the index `k`
the given entries with `i_k = v` are linear equations for the `r_(k-1) r_k` numbers of the
matrix `G_k[v]`. If there are fewer, a part of this matrix is arbitrary, and the entries
of the table with `i_k = v` with it. The error at entries that were kept back can still
be small, if few of them have `i_k = v`.

`CompletedTrain.undetermined` lists these values. The condition is necessary and not
sufficient: the equations can depend on each other. The second condition, twice as many
entries as unknowns, is a margin and not a theorem. Without it a table with an error of
5 % passed the test with an error of `1e-7` at 28 entries that were kept back.

## 11. Small pivots for many indices

Let the interpolation at the bond `k` have an error of `e_k` in every entry. The errors
of `d - 1` bonds are multiplied by the interpolation matrices of the other bonds and
added. For rook pivots the entries of these matrices are small, but nothing bounds the sum
by `max e_k`. So the size of the pivots cannot be chosen from the tolerance alone. The
algorithm measures: when the test at random entries fails although no pivot above its
threshold is left, the threshold is divided by five.

## 12. Orthogonal parts of a direction

In a train with orthonormal columns in front of every bond, `T = G_1 ... G_d` with the
size in the last core. A direction is `sum_k T_k` with
`T_k = G_1 ... G_(k-1) dG_k G_(k+1) ... G_d`. The change `dG_k = G_k H` gives the same
direction as `H G_(k+1)` in the next core, so `dG_k` can be made orthogonal to the columns
of `G_k` for `k < d`. Then for `j < k` the product of `T_j` and `T_k` over the first `j`
indices contains `dG_j'G_j = 0`. So `|sum T_k|^2 = sum |T_k|^2`, and `|T_k| = |dG_k|` if
the rows behind the core are written in an orthonormal basis. This is the form in which
`TangentVector` stores a direction. The number of free entries is
`sum r_(k-1) n_k r_k - sum r_k^2`.

## 13. The error of a step from its defect

Let `X' = A X + B` and `p' = A p + B + r` on `[0, h]`. The difference `e = p - X` solves
`e' = A e + r`. With `<e, A e> <= g |e|^2`:
`|e| d|e|/dt = <e, A e> + <e, r> <= g |e|^2 + |e| |r|`, so
`|e(h)| <= e^(g h) |e(0)| + integral_0^h e^(g (h - t)) |r(t)| dt`. By the inequality of
Cauchy and Schwarz the integral is at most
`(integral e^(2 g (h - t)) dt)^(1/2) (integral |r|^2 dt)^(1/2)`, and the first factor is
`((e^(2 g h) - 1) / (2 g))^(1/2)`.

`p` is the polynomial through the computed values, whatever errors the linear solver and
the truncations left in them. Its defect is a polynomial of degree `s` in time with
trains as coefficients, and `|r|^2` has the degree `2 s`, for which `s + 1` Gauss points
are exact. The square root of the weights is multiplied into the index of time, so that
the root of the integral is the norm of one train. This norm is computed from orthogonal
factors and not from the square of the train, because the defect is a small difference
of large terms.

The allowed error is shared out like a budget. A step may use the larger one of its
share of the remaining time and 3 % of what is left. The sum cannot exceed the whole, and
very small steps at the start are not asked for an error below the rounding.

## 14. Splitting the projection

With `P_k`, `Q_k` as in EQ-TEN-MAN-001 the terms of the projection are
`P_(k-1) x 1 x Q_k` with the sign plus and `P_k x Q_k` with the sign minus. In the flow of
the first kind only the core `k` changes, because the bases on both sides are constant:
`T = L_(k-1) K R_k` gives `K' = L_(k-1)' F R_k'`. In the flow of the second kind only the
matrix between two cores changes.

Exactness: let `F = X'(t)` for a given `X(t)` with these ranks. The flows are integrals.
For two indices with `X_0 = U_0 S_0 V_0'`: the first flow gives
`K = U_0 S_0 + (X_1 - X_0) V_0 = X_1 V_0`, so the new basis `U_1` spans the columns of
`X_1`. The second flow gives `S = U_1' X_1 V_0 - U_1' (X_1 - X_0) V_0 = U_1' X_0 V_0`, and
the third one `L' = U_1' X_0 V_0 V_0' + U_1' (X_1 - X_0) = U_1' X_1`, because
`X_0 V_0 V_0' = X_0`. The result `U_1 U_1' X_1` is `X_1`. The argument is repeated for more
indices. No singular value was divided by.

If `F` has a part outside of the tangent space, of the relative size `e`, the result
differs from the exact flow on the surface. The bound of [REF-KIERI-LUBICH-WALACH-2016]
is `c_1 e + c_2 h` with constants that do not contain the singular values. It has the
order one, and the measurements show that this is not a weakness of the proof. For a
start with a singular value of `1e-12` and `e = 0.05` the error of the symmetric version
against the flow on the surface was between 70 and 4,800 times as large as for a singular
value of `1e-2`, and of the size `e h`. The error against the full solution did
not grow, because the part `e` dominates it.

## 15. The derivative of the leading part of a matrix

`X_r = P X` with the projector `P` on the leading left singular vectors, so
`dX_r = dP X + P E`. For the eigenvectors of `X X'` with the eigenvalues `s_i^2` first-order
perturbation gives `dP = U_2 K U_1' + U_1 K' U_2'` with
`K_ji = u_j' (E X' + X E') u_i / (s_i^2 - s_j^2)`, where `X' u_i = s_i v_i`. This is the
formula of EQ-TEN-DIFF-004. For a pair `(i, j)` the numbers `a = u_j'E v_i` and
`b = u_i'E v_j` are mapped by the matrix
`[[s_i^2, s_i s_j], [s_i s_j, s_i^2]] / (s_i^2 - s_j^2)`, whose larger eigenvalue is
`s_i / (s_i - s_j)`. The largest one over all pairs is `s_r / (s_r - s_(r+1))`.

## 16. Margins without quadrature

Let `g(x) = G_1(x_1) ... G_d(x_d)` with cores that are polynomials on the parts of the
intervals, and `H_k[i] = w_i^(1/2) G_k(x_(k,i))` the values at the Gauss points with the
roots of the weights. If the rows of `H_d`, written as one matrix with the indices
`(point, right)` as columns, are orthonormal, then
`integral G_d(x) G_d(x)' dx = sum_i H_d[i] H_d[i]' = 1`, exactly, because the products of
two polynomials of the degree `q - 1` are integrated exactly by `q` Gauss points. So
`integral g^2 dx_d = |G_1 ... G_(d-1)|^2`, and by induction the integral over all
variables behind `k` is `|G_1(x_1) ... G_k(x_k)|^2`, a sum of `r_k` squares.

For a variable `k` in the middle the integral over `x_k` is
`sum_i |v H_k[i] M|^2` with the vector `v` of the variables in front and the product `M`
of those behind. The sum over `i` stays a sum of squares; it becomes a second part of the
index of the next core. A set of matrices `A_s` can be replaced by
`B_t = sum_s Q_ts A_s` with an orthogonal `Q` without a change of `sum_s |v A_s M|^2`.
This is how the set is kept small: at most as many matrices as they have entries.

## 17. What the distance bounds

Let `f` and `h` be roots of two densities with the norm one in the mean square and
`B = <f, h>`. For an event `A`:
`|integral_A (f^2 - h^2)| = |integral_A (f - h)(f + h)|`. The total variation distance is
`(1/2) integral |f - h| (f + h) <= (1/2) |f - h| |f + h|
= (1/2) (2 - 2 B)^(1/2) (2 + 2 B)^(1/2) = (1 - B^2)^(1/2)`.

`1 - B^2` is the square of the sine of the angle between `f` and `h`, so it is at most
`|c f - h|^2` for every number `c`. An error of the root in the mean square therefore
bounds the error of every probability, and the error of every mean value of a bounded
function `a` by `(sup a - inf a) (1 - B^2)^(1/2)`. The same is not true for the error of
the density itself in the mean square: on a box of the volume `V` it only gives
`integral |p - t| <= V^(1/2) |p - t|`, and `V` grows exponentially with the number of
variables. For a table on a grid the norm says nothing about places between the points.

With samples `x_i` of `h^2` and `w = t / h^2` for an unnormalized target `t = Z f^2`:
`E w = Z`, `E w^(1/2) = Z^(1/2) B`. So `1 - (E w^(1/2))^2 / E w = 1 - B^2`, and the left
side is the variance of `w^(1/2)` divided by the mean of `w`.

## 18. A bounded copula density has no tail dependence

`P(U_1 <= q, U_2 <= q) = integral over [0, q]^2 of c <= q^2 sup c`, so
`P(U_2 <= q | U_1 <= q) <= q sup c -> 0`. With a constant part `e > 0` the margins of
EQ-TEN-PDF-003 are at least `e` relative to the uniform law, and the joint density is a
bounded polynomial on every part, so `sup c < infinity`.

## 19. The error of an elliptic equation from what is left over

Let `B(u, w) = integral a grad u . grad w + c u w` and `B(u, w) = integral f w` for all `w`
with `w = 0` on the surface. For a polynomial `v` with this property the flux `a grad v`
is smooth, and partial integration gives for `e = u - v`:
`B(e, w) = integral f w - B(v, w) = integral (f + div(a grad v) - c v) w = integral R w`.
With `w = e`: `B(e, e) <= |R| |e|`. On a box the smallest eigenvalue of `-div grad` is
`pi^2 sum_i 1 / L_i^2 = 1 / C^2`, so `|e| <= C |grad e| <= C (B(e, e) / smallest)^(1/2)`.
Both together are the bounds of EQ-PDE-SEP-002.

If `a`, `f` and `v` depend on parameters `y` with a law, the inequalities hold for every
`y`. Their squares are integrated over the law. For the mean over the parameters
`v(x, y)` need not solve anything for a single `y`; the error of the polynomials in `y` is
part of `R`.

For a second problem with the solution `z` and the approximation `w`:
`J(e) = B(z, e) = B(e, z) = integral R z = integral R w + B(e, z - w)`, and
`|B(e, z - w)| <= B(e, e)^(1/2) B(z - w, z - w)^(1/2)`.

For the quantity `Q(y)` with the error `q(y) = integral g e dx`:
`|q(y)| <= |g| |e(., y)|`, so the mean square of `q` is at most `|g|^2 |e|^2 = b^2`. Then
`|E Q - E Q_h| <= E |q| <= b`, and the standard deviation is the distance to the constants
in the mean square, which changes by at most `b`.

## 20. The growth of a density on a grid

Let `A` be the matrix of `p' = A p` for jumps between cells: `A_ij >= 0` for `i != j`, and
the columns add to zero or less. For a symmetric matrix `S` with `S_ij >= 0` off the
diagonal the largest eigenvalue is at most the largest sum of a row, because
`x'S x = sum_i S_ii x_i^2 + sum_(i != j) S_ij x_i x_j <= sum_i (sum_j S_ij) x_i^2` with
`2 x_i x_j <= x_i^2 + x_j^2`. With `S = (A + A') / 2` the sum of the row `i` is half of the
sum of the row and of the column of `A`. The column gives nothing positive. The row of
`A` is what flows into the cell `i` for a density one in all cells, minus what flows out:
`sum_j A_ij = sum_(j != i) (rate(j -> i) - rate(i -> j)) - loss(i)`. This difference is a
sum over the axes. The largest value of every part is found in its table, which has few
indices, and the sum of these values bounds the sum. So
`<p, A p> <= g |p|^2` with half of this number. If the tables are truncated with the
error `e` in the Euclidean norm, every entry changes by at most `e`, and at most four
entries enter a row and a column; `2 e` is added.

For the continuous equation with a constant noise the corresponding statement is
`d|p|^2/dt <= - integral (div f) p^2`, with the drift `f`.

## 21. Totals that are kept before any table is known

The part of the generator for a jump in one direction is `diag(u) (S - 1)`. In the core of
the axis the entry `(i, i + 1)` is the matrix `U[i]` of the table `u`, and the entry
`(i, i)` is `-U[i]`. Their sum is zero for every `i`, whatever the numbers in `U` are. So
`L 1 = 0` holds for any approximation of the rates, and `sum p` is constant for the
transposed equation. The truncation of a density changes the sum by its error; this is
repaired by the shortest way (section on `conserving_truncation` in EQ-TEN-DYN-004), which
moves the density towards the exact one.

## 22. The largest value of a function from a Euclidean norm

Let `p(s) = sum_a C[a] T_a1(s_1) ... T_ad(s_d)` with `|T_j| <= 1`, and let `w_k[j] >= 1` be
weights. With the inequality of Cauchy and Schwarz for the products `(w C)[a]` and
`T_a(s) / w[a]`:

`|p(s)|^2 <= |w o C|^2 prod_k sum_j T_j(s_k)^2 / w_k[j]^2 <= |w o C|^2 prod_k M_k`

with `M_k = sum_j m_k[j]` and the shares `m = 1 / w^2`. A truncation controls `|w o C|`,
because a train with the weights in its cores has the same ranks.

How good is it? The bound is the smallest value of `(sum_a m[a]) (sum_a C[a]^2 / m[a])` over
products `m`. For any `m`, and with equality for `m` proportional to `|C|`, this is at least
`(sum_a |C[a]|)^2`. So:

- For a product `C = c_1 x ... x c_d` the best shares are `|c_k|`, and the bound is
  `sum_a |C[a]|`, the best one that uses the sizes of the coefficients only.
- For a sum of functions of one variable with the coefficients `c_k[j]`, `j >= 1`, and
  `S = sum |c_k[j]|` take `m_k[0] = 1` and `m_k[j] = |c_k[j]| / S`. Then
  `prod_k (1 + sum_j |c_k[j]| / S) <= e` and `sum C^2 / m = S^2`. The bound is at most
  `e^(1/2) S`, whatever the number of variables is.
- With all weights equal to one the factor is `(n_1 ... n_d)^(1/2)`. With 10 coefficients
  for each of ten variables this is `10^5`.

For the shares of one variable the others are fixed. The product is
`(sum_j m_j M_j) (sum_j E_j / m_j)` with positive numbers `M_j` and `E_j`, and is smallest for
`m_j` proportional to `(E_j / M_j)^(1/2)`. As a function of all `log m_k[j]` the logarithm of
the bound is a sum of two functions of the form `log sum exp (linear)`, so it is convex, and
going through the variables one after the other makes it smaller in every step. If all
variables are changed at once, the sequence can oscillate; this was observed.

## 23. Truncation with a bound that needs no correct factorization

Let the weights be part of the cores. A train with the cores `C_1, ..., C_d` is changed in
the core `k` by `D`. The coefficients change by `L_k D R_k`, where `L_k` contains the products
of the cores in front of `k` as rows and `R_k` those behind it as columns, so that
`|L_k D R_k| <= |L_k|_2 |D| |R_k|_2`.

`|L_k|_2`: if `L_k' L_k <= S_k` in the order of symmetric matrices, then
`L_(k+1)' L_(k+1) = sum_j C_k[j]' L_k' L_k C_k[j] <= sum_j C_k[j]' S_k C_k[j]`. The computed
matrix differs from this sum by a matrix with a norm of at most `h`; adding `h` to the
diagonal gives a valid `S_(k+1)`. The spectral norm of a symmetric matrix is at most its
largest sum of absolute values in a row. If the core is known up to `D_k`, then
`(C + D)' S (C + D) <= (1 + u) C' S C + (1 + 1/u) D' S D` for every `u > 0`.

For a matrix `R` with rows that should be orthonormal: `|R|_2^2 = |R R'|_2 <= 1 + |R R' - 1|`.

Each step replaces a matrix `M` by a product `A B` that has been computed somehow. The norm
of `M - A B` is computed from the numbers themselves. With numbers rounded to the nearest a
product of matrices with the inner size `n` has an error of at most
`g_n |A| |B|` with `g_n = n u / (1 - n u)` and `u = 2^(-53)`, in any order of the additions
[REF-HIGHAM-2002]; `1.01 (n + 2) u` is used. So the bound is valid for every
factorization, and it is small if the factorization is good.

If the degrees `j > n` of the variable `k` are left out, this part of the function is bounded
with `|T_j| <= 1` and without the weights of this variable; the parts of the single degrees
are added. With the weights they would count too much, since the weights of high degrees are
large.

The sum of two trains is exact. The product of two cores has at most three additions per
number after the products; the error of the slice `t` is bounded with the norms of the slices
`i` and `j` that contribute to it. A bound for the whole core would not be good enough,
because the slices are multiplied by different weights afterwards.

## 24. Errors in the recurrence of Clenshaw add up

`b_k = a_k + 2 y b_(k+1) - b_(k+2) + d_k` for `k = n, ..., 1` and
`p = a_0 + y b_1 - b_2 + d_0`, where `d_k` is a function of `x`. The recurrence is linear, and
`d_k` stands where `a_k` stands. Without the errors `p = sum_k a_k T_k(y)`, so with them
`p = sum_k (a_k + d_k) T_k(y)`. For `|y| <= 1`: `|p - sum a_k T_k(y)| <= sum_k sup |d_k|`.

The errors of the functions `b_k` themselves are larger: `d_m` reaches `b_k` with the factor
`U_(m-k)(y)`, which is `m - k + 1` at the ends. The last step cancels it:
`y U_(m-1) - U_(m-2) = T_m`.

The argument is `y = (f - c) / r`. The polynomial of the model must not leave the interval
from -1 to 1; `r` has room for the error that the scaled train may have. If the polynomial
`h` of the model has the distance `e` to `f`, then `|g(h) - g(f)| <= e sup |g'|` over an
interval that contains the values of both.

Any larger `r` is allowed too. The rounding errors of `f` are about `1e-16 |f|`, and for `y` they
are divided by `r`. If `f` hardly varies this could be more than what the calculation tolerates,
so `r` is at least `2^-22 (|f| + |c|)`.

## 25. The range of a function from its coefficients

`p = C[0] + sum_k g_k(s_k) + h(s)` where `g_k` has the coefficients with `a_k >= 1` and
`a_i = 0` for all other variables, and `h` has the coefficients with two indices or more
above zero. The range of a sum of functions of different variables is the sum of the ranges.

For a polynomial `q` of the degree `n` and the points `cos(pi i / N)`, `i = 0, ..., N`, with
`N > n`: `sup |q| <= max_i |q(cos(pi i / N))| / cos(pi n / (2 N))` [REF-EHLICH-ZELLER-1964].
The reason: let `|q(cos x)|` have its largest value `M` at `x_0`. By a theorem of Riesz a
trigonometric polynomial of the degree `n` stays above `M cos(n (x - x_0))` for
`|x - x_0| <= pi / (2 n)`, and one of the angles `pi i / N` is within `pi / (2 N)` of `x_0`.
The bound is used for `q` minus the middle of the values at the points, with `N = 8 n`.

For `h` the bound of section 22 needs the sums over all index sets with two and more indices
above zero. Let `S_0`, `S_1` and `S_2` be the Gram matrices of the coefficients in front of a
bond that have none, one, and two or more such indices, and let `Z` be the slice of degree
zero of the next core and `W` the other slices. The index sets are disjoint, so

`S_0 <- Z' S_0 Z`, `S_1 <- Z' S_1 Z + sum W' S_0 W`,
`S_2 <- Z' S_2 Z + sum W' S_2 W + sum W' S_1 W`,

and the same recurrence with the shares gives the sums of the shares. At the end
`sup |h| <= (mass_2 S_2)^(1/2)`. The best shares follow as in section 22, with different
factors `M_j` for the degree zero and the others.

## 26. Functions that are proved by their inverse

For `f` and any `g`, `|g - 1/f| = |g f - 1| / |f|`.

For `f > 0` and any `g`, with `q = f e^(-g) - 1` and `|q| < 1`:
`g - log f = -log(1 + q)`, and `|log(1 + q)| <= |q| / (1 - |q|)`.

For `f > 0` and `w > 0`, with `q = w^2 f - 1`:
`f w - f^(1/2) = f^(1/2) (f^(1/2) w - 1) = f^(1/2) q / (f^(1/2) w + 1)`, which is at most
`f^(1/2) |q|`. If `|q| < 1` everywhere then `w` has no zero on the box, and as `w` is
continuous one point shows its sign.

The residual is a model with a bound of its own. Newton's steps are
`g <- g - g (g f - 1)`, `w <- w - w (w^2 f - 1) / 2` and `g <- g + (f e^(-g) - 1)`; each of them
squares the residual, up to the truncation. They change trains with small ranks, while the
recurrence of section 24 has to pass through the functions `b_k`, whose ranks are large if the
argument comes close to a singularity.

If `f` is known up to `e` then `1/f`, `log f` and `f^(1/2)` change by at most
`e / m^2`, `e / m` and `e / (2 m^(1/2))` with the smallest value `m` of `|f|`.

## 27. Polynomials of the values in the mean square

`t_(k+1) = 2 y t_k - t_(k-1) + d_(k+1)` with `t_0 = 1` and `t_1 = y`. The difference
`t_k - T_k(y)` solves the same recurrence with zeros at the start, so it is
`sum_(i=2)^k U_(k-i)(y) d_i`. With `|U_m| <= m + 1` the norm in the mean square is at most
`sum_i (k - i + 1) |d_i|`.

From `t = T + z`: `E T^2 = E t^2 - 2 E t z + E z^2`, so `|E T^2 - E t^2| <= 2 |t| |z| + |z|^2`. In
the same way `|E T S - E t s| <= |z| |s| + |z| |v| + |v| |t|` with `s = S + v`.

Let `G_ij = E T_i T_j` for the law of one variable and `G = L L'`. The functions with the
coefficients `L^(-T)` are orthonormal, and a function with the Chebyshev coefficients `c` has
the mean square `|L' c|^2`. For a law with thin tails on a long interval `G` is nearly singular.
`P <= (1 / 0.99) (0.99 P + 0.01 R)` with the uniform law `R`, so the mean square for the mixed
law, times `1 / 0.99` per variable, is an upper bound; its matrix `G` is well conditioned
enough. If the computed `L` satisfies `|G - L L'| <= r`, then
`c' G c <= (1 + r |L^(-1)|^2) |L' c|^2`.

The mean value of a product of two trains is a product of matrices from the left:
`S_k = sum_ij M_ij A_i' S_(k-1) B_j` with `M_ij = E q_i q_j` for the law `P` and the orthonormal
functions `q` of the mixture. Let `A` and `B` be the cores as matrices with the columns of the
right ranks. The sum is `A' (S_(k-1) x M) B` with a Kronecker product up to the order of the
rows, so an error `D` of `S_(k-1)` in the spectral norm becomes `|A| |M| |B| |D|` at most. After a
truncation from the left `|A|` and `|B|` are one up to rounding errors, and `|M| <= 1.01`. In
Chebyshev coefficients the same product has a factor per variable that is larger than one
by the sum over the degrees, and for twelve variables the bound of the rounding errors was
larger than the mean values.

A train that is good at every point can have many more ranks than one that is good in the
mean square. Let `g` be a shorter train with `E (f - g)^2 <= s^2`. The recurrence needs an interval
with all values of `g`. The bound of `g` from its own norm can be a poor one, since it does not
know the cancellations between the terms; `g = f - (f - g)` also lies in the range of `f`,
enlarged by a bound of `|f - g|`. The intersection of both intervals is used. The mean square has
no weights for the degrees, so the shares of section 22 are determined for `g` first; with equal
shares the bound would grow with every variable. What the moments say about `g` is carried over
to `f` with section 28: the event moves by `s_0`, which costs `s^2 / s_0^2`.

## 28. What an error at every point means for statistics

`|Q - H| <= e`. `|E Q - E H| <= e`. The standard deviation is the distance to the constants in
the mean square, so `|sd Q - sd H| <= |Q - H| <= e`. Let `h = H - E H`, `s = sd H`,
`m_4 = E h^4` and `g = (Q - E Q) - h`. Then `|g| <= 2 e` at every point and `E g^2 <= e^2`.

`E (h + g)^3 - E h^3 = 3 E h^2 g + 3 E h g^2 + E g^3`, at most
`3 (2 e) s^2 + 3 (2 e) (s e) + (2 e) e^2`.

`E (h + g)^4 - E h^4 = 4 E h^3 g + 6 E h^2 g^2 + 4 E h g^3 + E g^4`, at most
`4 (2 e) (s m_4^(1/2)) + 6 (2 e)^2 s^2 + 4 (2 e)^2 (s e) + (2 e)^2 e^2`, with
`E |h|^3 <= (E h^2 E h^4)^(1/2)`.

The powers of `H` are not formed from `H` itself, whose ranks they would square, but from a
shorter train `G` with `E (H - G)^2 <= d^2`. Let `h = H - E H`, `k = G - E G`, and let `b` bound
`|h| + |k|` at every point. Then `|h^3 - k^3| = |h - k| |h^2 + h k + k^2| <= |h - k| b (|h| + |k|)`
and `|h^4 - k^4| = |h - k| |h + k| (h^2 + k^2) <= |h - k| b^2 (|h| + |k|)`. The mean square of
`h - k` is at most `d^2`, and the root of that of `h` is at most `sd G + d`. With the inequality of
Cauchy and Schwarz the third central moments differ by at most `d b (2 sd G + d)` and the
fourth ones by at most `d b^2 (2 sd G + d)`. If the powers need more ranks or degrees than are
allowed, the range and the deviation are left: `|E h^3| <= w E h^2` and
`(E h^2)^2 <= E h^4 <= w^2 E h^2` for `|h| <= w`.

A partial variance is `|A Q|^2` for an orthogonal projection `A`: onto the functions of some
variables with the mean zero, or onto what is orthogonal to the functions of the others. So
its root changes by at most `|A (Q - H)| <= e`.

For an event: if `Q > t` then `H > t - e`. The indicator of an event is not a continuous
function of `Q`; a bound of `|Q - H|` in the mean square alone gives nothing for the
probability without either an assumption about the density near `t` or a second term:
`P(Q > t) <= P(H > t - s) + P(|Q - H| >= s) <= P(H > t - s) + d^2 / s^2`.

## 29. How many orders a derivative costs

Let `f` be known near a point as a polynomial of the degree `k` in the displacement, with
the error `O(|d|^(k+1))`. Its derivative is known up to the degree `k - 1`. So the metric up
to the order `k + 1` gives the Christoffel symbols up to `k`, these give the curvature up to
`k - 1`, and its covariant derivative needs one more. Sums and products of polynomials that
are known to different orders are known to the smaller one. Every field asks its arguments
for the order that it needs; the value at the point itself needs the order zero. For the
derivative of the curvature the metric is expanded to the third order.

The chain rule for a map `f` with `f(p) = q`: if `T` is known near `q` up to the order `k`,
then `T(f(p + d))` is known up to `k`, because `f(p + d) - q` has no term of the order zero.
The derivatives of `f` that a pullback multiplies need `f` to the order `k + 1`.

## 30. The rule for Christoffel symbols

Let a curve `x(t)` be a geodesic. In other coordinates `y^c(x)`:
`y'^c = d_k y^c x'^k` and `y''^c = d_k y^c x''^k + d_i d_j y^c x'^i x'^j`. With
`x''^k = -G^k_ij x'^i x'^j` this is `-(d_k y^c G^k_ij - d_i d_j y^c) x'^i x'^j`, and with
`x'^i = (d x^i / d y^a) y'^a` it has the form `-G'^c_ab y'^a y'^b` with the symbols of
EQ-GEO-METRIC-002. As this holds for all directions and the symbols are symmetric, the rule
follows. The second derivatives of the map do not depend on `G`: from symbols that are zero
come others that are not.

## 31. The sign of the codifferential

For forms with compact support and `<a, b> *1 = a ^ *b`:
`integral d a ^ *b = (-1)^k integral a ^ d *b` for the degree `k - 1` of `a`, by the theorem
of Stokes. With `** = (-1)^(j (n - j)) sign(det g)` on forms of the degree `j = n - k + 1`,
`d * b = (-1)^((k - 1)(n - k + 1)) sign(det g) * (* d * b)`. The sum of the exponents
`k + (k - 1)(n - k + 1)` is even or odd together with `n (k + 1) + 1`, because
`(k - 1)(1 - k) + k` is even or odd together with `1`. This gives EQ-GEO-FORM-003.

## 32. The length of a geodesic and the error of the end

`logarithm` stops when the end `x(1)` is within `r` of `q` relative to the size of the step.
The derivative of the length of a geodesic with respect to its end is the unit vector of its
direction there. So the length has an error of about the component of the gap in this
direction, at most `r |v|`. It is not squared, as it is for the value of a function near a
minimum: the ends differ.

## 33. The best polynomial for an event

Let `P` be a law on the interval from -1 to 1 whose moments up to the degree `n = 2 M - 2` are
known, and `u` a level. Let `p_k` be its orthogonal polynomials and
`K(y, u) = sum_(k < M) p_k(y) p_k(u)`. For every polynomial `r` of the degree `M - 2` at most
`E (y - u) K(y, u) r(y) = 0`, since `K` picks out the value at `u` of a polynomial of the
degree `M - 1`. So `(y - u) K(y, u)` is orthogonal to all polynomials of the degree `M - 2`,
and as for Gauss rules its `M` zeros `x_i` are the nodes of a discrete law with positive
weights `w_i = 1 / K(x_i, x_i)` that has the same moments up to `2 M - 2`. One node is `u`.

Let `q` have the degree `2 M - 2` with `q = 1` and `q' = 0` at the nodes above `u`, `q = 0` and
`q' = 0` at those below, and `q(u) = 1`. These are `2 M - 1` conditions. If `q` is not below the
indicator of `y >= u`, then for every law with these moments
`P(y >= u) <= E q = sum_i w_i q(x_i) = sum_(x_i >= u) w_i`. For the discrete law itself this
is an equality. So no better bound follows from these moments, if all nodes lie in the
interval.

If a node lies outside, the law must have masses at the ends. The interior nodes then belong
to the measure `(1 - y^2) dP`, whose moments are known up to `n - 2`; at the ends only the
value of `q` is prescribed. For odd `n` one end has a mass, with the factor `1 + y` or `1 - y`.
In coefficients of Chebyshev polynomials `K(y, u) = T(y)' G^(-1) T(u)` with
`G_ij = E T_i T_j`, because the coefficients of the `p_k` are the columns of `L^(-T)` for
`G = L L'`.

Moments with errors `r_k` are a different matter: the coefficients `c_k` of `q` grow with the
degree, and `sum_k |c_k| r_k` is added to the bound. The best `q` then belongs to a law whose
moments differ from the given ones by at most `r_k`. The calculation looks for it along one
line only: the moments `(1 - s) t_k` for `k >= 1` belong to the mixture of the law with a
share `s` of the law with the density `1 / (pi (1 - y^2)^(1/2))`, for which `E T_k = 0`. Its
nodes keep away from each other and from the ends, and the coefficients fall. The same helps
for a law with fewer than `M` values, whose matrix `G` is singular. Shares from the largest
error upwards are tried, each four times the one before, until the bound grows. Against the
linear program for all coefficients the result was at most 2 % larger in the cases of the
test and up to 21 % larger for errors of `1e-2` and an event of the probability 0.02.

That `q` is not below the indicator is not assumed in the calculation. Its smallest value is
bounded on both parts of the interval, and what is missing is added to the bound.

## 34. Linear systems with uncertain parameters

**The lower bound.** Let `A(p) = A_0 + sum_m p_m A_m`, `p_m = c_m + w_m y_m`, `|y_m| <= 1`, and
`H_m >= A_m`, `H_m >= -A_m` in the order of symmetric matrices. Then `y_m A_m >= -|y_m| H_m >= -H_m`,
as `y A = |y| (sign(y) A)`. So `A(p) >= A(c) - sum_m w_m H_m =: C` for all parameters, and with
any invertible `W` in place of `L^(-1)` it follows that `W A(p) W' >= lambda_min(W C W')`. If
`A_m >= 0`, then `H_m = A_m` and `C = A(c - w)`: the bound is attained at a corner. In the calculation
`A_m >= -e_m P_m` holds with a very small `e_m` and the projection `P_m` on the rows that `A_m`
uses. Then `H_m + 2 e_m P_m` has the property, and `W P_m W' <= |W P_m|^2 I` in the Frobenius
norm. Rounding errors of `C` and of the product enter with their usual bounds.

**The residual.** Insert `v_h = sum_k V_k phi_k` into the scaled equation. `y_m phi_(k_m)` is a
combination of the degrees `k_m + 1` and `k_m - 1`. All terms with degrees below `n` belong to
`G - A V`. A term with the degree `n_m` in the variable `m` comes only from the parameter `m` and
only from `k_m = n_m - 1`; its coefficients are `b_(n_m) B_m V_(k_m = n_m - 1)`. For two different
parameters these terms have different degrees, so everything is orthogonal, and by Parseval's
equation the squares add up.

**The error.** `r = M(y) (v - v_h)` with `M(y) >= a`, so `|v - v_h| <= |r| / a` at every point and
in the mean square. For `q = d' v`:
`d' (v - v_h) - z_h' r = d' (v - v_h) - z_h' M (v - v_h) = s' (v - v_h) = s' M^(-1) r`,
whose mean value is at most `E |s| |r| / a`. The term `E z_h' r` contains only the coefficients
that `z_h` has, hence `<Z, G - A V>`. For `d = g` without parameters and `z_h = v_h` the
remaining term is `r' M^(-1) r >= 0`. The first-order bound `|d| |r| / a` is all that is known
for the values of `q` at single parameters, and with it for the standard deviation.

**What this buys.** For a linear quantity a Monte Carlo estimate with `N` solutions has the error
`sd / N^(1/2)`. Here the error of the mean value falls with the square of the residual, and
the residual falls with the ranks and degrees. The price is one large linear system in
train form, whose ranks depend on how strongly the parameters interact.
