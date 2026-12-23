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
