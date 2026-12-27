# Derivations

The formulas of the branch on information theory and geometry that are not copied from a
book, each with the steps that lead to it. Keys of the form `EQ-...` point to the
[equation registry](../../equation-registry.md). Logarithms are natural.

## 1. Bounds of the capacity (EQ-INFO-CAP-001)

For any law `q` of the outputs `sum_x p(x) D(W_x || q) = I(p, W) + D(pW || q)`. So
`I(p, W) <= sum_x p(x) D(W_x || q) <= max_x D(W_x || q)`. The right side does not contain `p`,
therefore `C <= max_x D(W_x || q)`. With a budget every allowed `p` satisfies
`sum_x p(x) s (B - c(x)) >= 0` for `s >= 0`; adding this to the middle term gives the bound
with a price. At the optimum both sides agree, because the conditions of Karush, Kuhn and
Tucker say `D(W_x || q) + s (B - c(x)) = C` for all `x` that are used and `<= C` for the
others. In the code `p` and `s` come from floating-point iterations. The two sides are then
computed with intervals, and the row sums are divided out as intervals too. The result is a
proof for the channel whose rows are the given numbers divided by their sums.

Costs are counted from the cheapest input and in units of the rest of the budget. The
statement `E c <= B` is checked with these differences, so that no digits are lost for budgets
that are only a little larger than the smallest cost.

## 2. Codes of finite length (EQ-INFO-CAP-002)

Draw `M` words independently from `p^n` and decide for the word with the largest likelihood.
For a sent word `x` and a received `y` an error needs another word `x'` with
`W(y|x') >= W(y|x)`. For `0 <= rho <= 1` and `a = 1 / (1 + rho)`:

`P(error | x, y) <= [(M - 1) sum_(x') p(x') (W(y|x') / W(y|x))^a]^rho`.

The mean over `x` and `y` is `(M - 1)^rho sum_y [sum_x p(x) W(y|x)^a]^(1 + rho)`. For
independent uses the sum is a power, which gives `(M - 1)^rho exp(-n E_0(rho, p))`. At least
one code is not worse than the mean. The bound holds for every `rho`, so the code searches the
best one in floating point and evaluates the bound once with intervals.

For the other direction let `V` be the message and `V'` the decision, with the error `e`. The
inequality of Fano gives `H(V | V') <= h(e) + e log M`. So
`log M = H(V) <= I(V; V') + h(e) + e log M <= n C + h(e) + e log M`, and
`log M <= (n C + h(e)) / (1 - e)` with the proved upper bound of `C`.

## 3. Best levels for two inputs (EQ-INFO-CAP-003)

Let `r(y) = P(1|y)`. The information that is lost by a map to levels is
`sum_y P(y) D(P(.|y) || P(.|level of y))`. For a fixed set of level laws every `y` is best sent
to the level with the smallest divergence. For two inputs `D(r || c) - D(r || c')` is a linear
function of `r`, so the values of `r` that prefer `c` to `c'` are a half line. Each level
therefore takes an interval of `r`, that is neighbours in the sorted order. The best cut into
intervals follows from dynamic programming. Values with equal `r` lose nothing when they are
put together, so their order does not matter.

## 4. Bounds of the rate for a given error (EQ-INFO-RD-001)

Let `K(y|x)` have the mean error `D' <= D`, the output law `q` and `I = I(p, K)`. Let `u`, `s`
satisfy `sum_x p(x) exp(u_x - s d(x, y)) <= 1` for all `y`. Then

`sum_x p(x) u_x - s D' - I = sum_(x, y) p(x) K(y|x) log[exp(u_x - s d(x, y)) q(y) / K(y|x)]`
`<= log sum_(x, y) p(x) q(y) exp(u_x - s d(x, y)) <= log sum_y q(y) = 0`

by the inequality of Jensen. So `I >= sum p u - s D' >= sum p u - s D`. In the code every `u`
is lowered by the logarithm of the largest sum over `x`, computed with intervals, which makes
the condition true for the numbers that are used.

A pair with an infinite error has `exp(-s d) = 0` for every `s`. The upper bound is evaluated
for a law `K` that has no weight on such pairs and whose mean error is not above `D`.

## 5. Histogram with the shortest description (EQ-INFO-NML-002)

A histogram with `K` bins on `E` cells is described in two steps. First its inner edges: there
are `binom(E - 1, K - 1)` choices, all with the same length. Then the cell of every value: a
cell in a bin with `n_k` of `n` values and `e_k` cells has the probability `n_k / (n e_k)`. The
shortest code that is fair to all data adds `log C(n, K)`. The sum is `L`. The data part is a sum over
the bins, and the other parts depend on `K` only. So for every `K` the best edges follow from
dynamic programming, and the best `K` from a comparison of the sums.

Edges that are not at a cell with data on one side can be moved without a change of the
counts. The cost of a bin with fixed counts is monotone in its width, so only edges next to
occupied cells can be best. The program uses this to skip the others.

## 6. Evidence against independence (EQ-INFO-CTW-003)

Let the symbols be independent with the law `p`. `P_w` is the law of a sequence: the sum of
`P_w(x, j)` over `j` is `P_w(x)`, because this holds for every tree and every law in the mean.
So `M_n = P_w(x_1 ... x_n) / prod_t p(x_t)` is a nonnegative martingale with the mean one, and
`P(sup_n M_n >= 1 / a) <= a` by the inequality of Ville. The largest likelihood is at least
`prod_t p(x_t)`, hence `E_n <= M_n` for all `n`. The first `D` symbols are given in both parts.

## 7. Least information with given pairs (EQ-INFO-MULTI-003)

Let `Q` be a law with the pairs `P(s, y)` and `P(s, z)`, and let `l`, `m` satisfy
`sum_s exp(l(s, y) + m(s, z)) <= 1`. Then

`sum P(s, y) l + sum P(s, z) m + H_Q(S | Y, Z) = sum Q(s, y, z) log[exp(l + m) / Q(s | y, z)]`
`<= sum_(y, z) Q(y, z) log sum_s exp(l(s, y) + m(s, z)) <= 0`.

So `I_Q(S; Y, Z) = H(S) - H_Q(S | Y, Z) >= H(S) + sum P l + sum P m`. This proves the lower
bound for all `Q` at once. The best `l`, `m` solve a geometric program with one limit for each
pair `(y, z)`. Its multipliers are `Q(y, z)`, and the shares of the terms are `Q(s | y, z)`.

The numbers of a target can be shifted, `l(s, .) + a` and `m(s, .) - a`, without a change of
the limits or the value. One number for each target is therefore set to zero. Pairs with a
probability below `1e-15` are left out of the program. Afterwards they get such a low number
that their terms add at most `1e-15` to a sum. The largest sum is computed and all `l` are
lowered by its logarithm, so the bound does not depend on the accuracy of the program.

For the upper bound the law from the multipliers must have the pairs exactly. A few rounds of
scaling bring the sums close. Then the law is multiplied by the largest number `<= 1` for which
no sum is too large, and the missing amounts `a_y`, `b_z` of a target, which have the same
total `r`, are added as `a_y b_z / r`.

## 8. Entropy from counts (EQ-INFO-SAMPLE-004)

`-log p = sum_(v >= 1) (1 - p)^v / v`, so `H = sum_(v >= 1) 1/v sum_k p_k (1 - p_k)^v`. For
`v <= n - 1` the number

`Z_v = sum_k n_k / n prod_(j = 1 ... v) (1 - (n_k - 1) / (n - j))`

is the probability that a random observation of the sample differs from `v` other ones drawn
without replacement. Its mean is `sum_k p_k (1 - p_k)^v`. The sum over `v` of
`1/v prod_j (n - n_k + 1 - j) / (n - j)` from `1` to `n - n_k` is `psi(n) - psi(n_k)`. (For
`n_k = n` both are zero. The step from `n_k` to `n_k - 1` adds `1 / (n_k - 1)` on both sides.)
So `H_1 = sum_(v = 1 ... n - 1) Z_v / v`, and its mean is `H` without the terms from `v = n` on.

For the shares `H_0 = log n - 1/n sum_k f(n_k)` with `f(m) = m log m`. If one observation is
changed, one count goes from `a` to `a - 1` and another one from `b` to `b + 1`. The changes
of `f` lie between zero and `f(n) - f(n - 1)`, because `f` is convex. So `H_0` changes by at
most `c = [f(n) - f(n - 1)] / n`, and the inequality of McDiarmid gives the statement about
the deviation from the mean. The mean itself lies between `H - log(1 + (K - 1) / n)` and `H`:
`E D(shares || p) <= log(1 + E chi^2) = log(1 + (K - 1) / n)` by the inequality of Jensen.

## 9. Two laws that look alike (EQ-INFO-LIMIT-001, EQ-INFO-LIMIT-003)

The best test decides for the larger of `a p` and `b q`, so `P_e = integral min(a p, b q)`.
From `min(x, y) <= x^s y^(1 - s)` follow the upper bounds. For the lower one let
`m = min(a p, b q)` and `M = max(a p, b q)`, with `integral M = 1 - P_e`. By the inequality of
Cauchy and Schwarz `(sqrt(a b) r)^2 = (integral sqrt(m M))^2 <= P_e (1 - P_e)`. Solving for the
smaller root gives the bound. For `n` observations `r` becomes `r^n`.

For an estimator `T` and two laws `p_0`, `p_1` of the data the mean of both squared errors is
at least the smallest value of `1/2 [p_0 (T - g_0)^2 + p_1 (T - g_1)^2]` at every point, that is
`(g_1 - g_0)^2 / 2 integral p_0 p_1 / (p_0 + p_1)`. Again by Cauchy and Schwarz
`r^2 <= integral p_0 p_1 / (p_0 + p_1) integral (p_0 + p_1)`, so the integral is at least
`r^2 / 2`. The larger of both errors is at least their mean, `(g_1 - g_0)^2 r^2 / 4`.

## 10. Conditions that contradict each other (EQ-INFO-PROJECT-003)

If a law `q` on the states has the means `t`, then `sum_x q(x) sum_i l_i (f_i(x) - t_i) = 0` for
every `l`. This is impossible if the inner sum is negative for all states. Conversely, if `t`
is not in the convex hull of the points `f(x)`, a separating plane gives such an `l`. The
largest value of `sum_i l_i t_i - log Z(l)` is then infinite, and the search for the
multipliers runs along such a direction until the check succeeds.

If `t` lies on the boundary of the hull, the inner sum is at most zero for some `l`, and only
the states with the value zero can have a positive probability. A linear program finds the
largest set of states that can be excluded in this way: maximize `sum_x s_x` with
`sum_i l_i (f_i(x) - t_i) <= -s_x`, `0 <= s_x <= 1`. The problem on the other states has a
solution with positive probabilities, and Newton's method finds it.

A linear program finds such an `l` in floating point, so what follows from it must not rest on the
program. For a law whose means are at most `e` away from `t`, in units of the ranges,
`sum_i l_i E_q (f_i - t_i) >= -e sum_i |l_i|`. So the conditions are out of reach by more than `e` if the
inner sum stays below `-e sum_i |l_i|` for all states. In the same way
`D(q || p) >= sum_i l_i t_i - log Z(l) - e sum_i |l_i|` for every `l`, computed with all states. Far along
the direction the states that should vanish count for nothing in `Z`, so the bound of the smaller problem
is reached without assuming that they vanish.

## 11. Least information for control (EQ-CTL-INFO-002, EQ-CTL-INFO-003)

Let `P` be the covariance of the state given all readings up to now, for the stationary loop. Before the next reading the covariance
is `A P A' + W`, whatever the input was. A reading can only lower it: `P <= A P A' + W`. Its information is
`1/2 log det(A P A' + W) - 1/2 log det P`. The cost of any controller that acts on the readings is at least that of `u = -K z` with
the conditional mean `z`, and this is `trace(S W) + trace(T P)`. The first part is paid even with exact knowledge, because the noise acts
before anybody can react.

With `det(A P A' + W) = det W det P det(P^-1 + A'W^-1 A)` the information is
`f(P) = 1/2 log det W + 1/2 log det(P^-1 + A'W^-1 A)`. The map `P -> (P^-1 + G)^-1` is concave for positive matrices, and
`-log det` is convex and falls, so `f` is convex. Both limits are linear in `P`. So the problem is convex, and

`f(P) >= f(P_0) + <grad f(P_0), P - P_0>`.

For allowed `P` the numbers `<L, A P A' + W - P>` and `s (D - <T, P>)` are nonnegative, with `D = J - trace(S W)`. Subtract them on the
right side. The terms with `P` add up to `<grad f(P_0) - A'L A + L + s T, P>`, which is nonnegative by assumption. What remains is
the bound.

The multipliers come from the central path. At a point of the path with the sharpness `t` they are `L = M^-1 / t` and
`s = 1 / (t r)`, where `M` and `r` are what is left in the two limits. Then the matrix in the assumption is zero, and the bound is `(n + 1) / t`
below the value. `M` is nearly singular in every direction that is not measured. It is therefore carried along with its own steps
and not computed as a difference, and `L` is corrected with the next Newton step. The sign of the matrix is made safe by
taking the tangent at `(1 + e) P_0` with the smallest `e` from a short list that works.

The last formula of the registry: by the inequality of Minkowski
`det(A P A' + W)^(1/n) >= |det A|^(2/n) det(P)^(1/n) + det(W)^(1/n)`, and `det(P)^(1/n) <= trace(T P) / (n det(T)^(1/n)) <= D / (n det(T)^(1/n))` by the
inequality between the two means.

A design that reaches `P`: a reading with `C'C = P^-1 - (A P A' + W)^-1` changes the inverse of the covariance from the
second matrix to the first one.

## 12. Curves (EQ-GEO-CURVE-001, EQ-GEO-CURVE-003)

Let `V_i` be the span of the first `i` derivatives and `E_i` the part of `c^(i)` that is orthogonal to `V_(i-1)`. The derivative of `e_i` lies
in `V_(i+1)`, and its product with `e_(i+1)` is `<c^(i+1), e_(i+1)> / |E_i| = |E_(i+1)| / |E_i|`, because
`e_i = (c^(i) + lower derivatives) / |E_i|`. Since the matrix of the products `<e_i', e_j>` is skew, only neighbours are left. Division by
the speed gives the rate per length.

A frame without unnecessary turns has `u' = f T` for every vector `u` across the curve. From `<u, T> = 0` follows `f = -<u, T'>`. This
equation keeps all products of such vectors. A reflection keeps products too, so the double reflection gives an orthonormal frame at every
step. It is symmetric under an exchange of both ends, so its error contains only even powers of the step: of order five in one
step and four in total. Two step lengths remove the leading term.

## 13. Level sets (EQ-GEO-SHAPE-004)

Let `x(s)` run inside of `f(x) = c`. Two derivatives give `<g, x'> = 0` and `<g, x''> + <x', H x'> = 0`. So the acceleration along
`n = g / |g|` is `-<x', H x'> / |g|`. Polarization gives the form for two tangents.

## 14. Conjugate points (EQ-GEO-JACOBI-003)

In a parallel orthonormal frame the fields obey `A'' = -R A` with a symmetric matrix `R`. So `A^T A'` is symmetric: its derivative is, and it is
zero at the start. With `B = A'` the matrix `U = (B + i A)(A^T A + B^T B)^(-1/2)` is unitary. Write `B A^-1 = O diag(l_k) O^T` where `A`
is regular, and `l_k = cot(f_k)` with `0 < f_k < pi`. Then `det(B + i A) = det A prod_k (l_k + i) = det A prod_k exp(i f_k) / sin(f_k)`,
so `arg det(B + i A) = sum f_k` up to a multiple of `pi`. Each `f_k` starts at zero. It leaves the interval at `pi` exactly where a vector `v` has
`A v = 0`. There it moves upwards, because the derivative of `<v, A^T B v>` is `|B v|^2 > 0` up to a term with `A v`. So the continuous angle
minus the sum of the `f_k` in `(0, pi)` counts the half turns, that is the conjugate points with their multiplicities.

The angles depend on the unit of time but the points do not. An orthonormal frame that is not parallel changes `A` and `B` by the same
orthogonal matrix, if `B` is the covariant derivative. The count does not change. So no frame is carried along: the factor of
Cholesky of the metric at each point is enough.

## 15. Turns without a torque (EQ-GEO-TURN-001 to EQ-GEO-TURN-003)

Let the part `i` have the center `r_i(q)` and the attitude `R_i(q)` in the axes of the base, and let `s_i` be the center relative to the center of
mass. With the angular velocity `w` of the base in its own axes, the angular momentum about the center of mass is

`sum_i [m_i s_i x (w x s_i + s_i') + R_i J_i R_i^T (w + W_i)]`, `[W_i] = R_i' R_i^T`.

The terms with `w` give `I(q) w`, the others `h`. Zero momentum gives `w = -I^-1 h`, linear in `q'`: `w = sum_j A_j(q) q_j'`.

For a small loop expand `Q(T) = I + integral [w] dt + integral over s < t of [w(s)] [w(t)]`. The first integral is
`sum_(i<j) (d_i A_j - d_j A_i) a_ij` by the theorem of Stokes. In the second one the symmetric part vanishes for a closed loop, and the rest is
`sum_(i<j) [A_i x A_j] a_ij`, because `[[A_i], [A_j]] = [A_i x A_j]`. Together this is `F_ij a_ij`.

For a loop of any size let `Q' = Q [w]` and let the joints change by `d(t)`, zero at both ends. The matrix `X = (change of Q) Q^-1` obeys
`X' = Q [change of w] Q^-1` with the change `sum_ij d_i A_j d_i q_j' + sum_j A_j d_j'` (`d_i A_j` is a derivative, `d_i` a change). Integration by
parts of the last term and `Q' = Q [w]` give `X(T) = integral Q [sum_ij F_ij d_i q_j'] Q^-1 dt`. So the curvature along the way is the derivative of a round trip, and small loops
are the special case above.

The first guess uses the smallest areas in the sense of least squares. For up to three joints every set of areas belongs to one
ellipse: the skew matrix with the entries `a_ij / pi` has rank two and is `a b' - b a'`. For more joints the nearest such matrix is taken. The turn is approached in parts, because
the area of a loop grows with the square of its size.

Then the part of `(a, b)` that is orthogonal to the three gradients is removed step by step, and every step is followed by the smallest correction of the turn. A step
is taken only if the size after the correction falls. At the end `(a, b)` is a combination of the gradients, which is the condition for a minimum.

## 16. Bands (EQ-LM-BAND-001)

`(fit - truth)(x) = <L' b(x), Z> s / sigma` with a standard normal vector `Z`, so `T(x) = <g(x), Z> / S` with the unit vector `g` and
`S^2 = chi^2_v / v`. If `T` exceeds `c` anywhere, then it does so at the start, or it crosses `c` upwards later. The probability is at most the sum of
the probability at the start and the mean number of upward crossings.

Let `s` be the length along the path and `S` be given. `<g, Z>` and its derivative `<g', Z>` are independent standard normal numbers, because `g` and
`g'` are orthogonal unit vectors. The mean number of upward crossings of `c S` per length is the density of the first one at `c S` times the
mean of the positive part of the second one: `exp(-c^2 S^2 / 2) / sqrt(2 pi) * 1 / sqrt(2 pi)`. The mean over `S` is
`(1 + c^2/v)^(-v/2) / (2 pi)`, by the moment generating function of `chi^2_v`. The number of dimensions does not appear.

A longer path has a larger maximum, so the path may be closed by the shortest way between its ends. On a closed path `T` returns to its value. If it exceeds `c` but
never crosses it, it exceeds `c` everywhere, so also at two points `g_1` and `g_2` with the angle `a` between them. Then the unit vector `m` in the
middle has `<m, Z> / S = (T_1 + T_2) / (2 cos(a/2)) > c / cos(a/2)`. It is not correct to leave this term out: for a very small circle the length is
nearly zero, but the probability is that of a single point.

For limits on both sides the same holds for `-T`. If the path is closed at `-g(start)`, then it is one half of a closed path of twice the length on
which `T` changes its sign, so `T` cannot exceed `c` everywhere, and the second term is zero.

For two coefficients the path is an arc of the circle. Write `Z = R U` with `U` uniform on the circle and `w = c S / R`. The band fails if `U` lies
in an arc of the length `k + 2 arccos w` or in the opposite one. The probability is `min(1, (k + 2 arccos w) / pi)`, and the sum above counts more than
one where the arcs meet, that is for `R / S > c / sin(k/2)`. This part is subtracted. For a straight line the path does not turn back, and the
result is exact. For `k -> pi` it becomes the band for all combinations.

## 17. Exponential families (EQ-INFO-FAMILY-001, EQ-INFO-FAMILY-002)

Derivatives of `integral exp(t . s - F) h = 1` give the moments. For `q` near `p` the divergence is `(t_q - t_p)' [integral over r of (1 - r) d^2 F] (t_q - t_p)`,
the remainder of the expansion of `F`. The code uses this form if the difference of the potentials would lose digits.

The function `c -> F(o + c B) - c . b` is convex, and its derivative is `B means - b`. For the nearest member: `D(p || o + c B) = F(o + c B) - c . B means(p) + constant`. For
the smallest change: among all laws with `B means = b` the law `m` with `t_m = t_p + c B` has
`D(q || p) - D(q || m) = F(t_p) - F(t_m) + (t_m - t_p) . means(q) = F(t_p) - F(t_m) + c . b`, which is the same for all `q` with the conditions. With `q = m` it is `D(m || p)`, so
`D(q || p) = D(q || m) + D(m || p)`, and `m` is the nearest one.

## 18. Normal laws (EQ-INFO-NORMAL-001, EQ-INFO-NORMAL-002)

With `A = M^-1 dM` the blocks below the diagonal are `dm'`, `-dm` and `w = dK + (m dm' - dm m') / 2`, a skew matrix. The metric `trace((G^-1 dG)^2) / 4` of the space
of positive definite matrices becomes

`dm' S^-1 dm + trace((S^-1 dS)^2) / 2 + trace(S^-1 w S^-1 w') / 2`.

The first two terms are the information metric of the normal laws. The third one is not negative. So a way of matrices is never shorter than its way of normal
laws, and both have the same length if `w = 0` along the way. Adding a constant skew matrix to `K` is a multiplication `N G N'` with a fixed `N`, which does not change the
metric. So the scalar product of the velocity with this motion is constant along a geodesic. If it is zero at the start, `w` is zero everywhere, and the geodesic of
matrices gives a geodesic of normal laws.

At `G = I` the velocity is `X = log G`, and `w` is its block in the last rows and first columns. It is skew: the exchange `J` of the first and the last block has
`J G J = G^-1`, so `J X J = -X`. The derivative of `|log G|^2 / 4` with respect to `K` is the trace of `X G^-1 dG / 2`, which is the product of the same block with `dK`. So the minimum
over `K` is a geodesic between the two laws.

With `K = 0` one gets the length of another way. In the campaign it was up to 7 % too long.

The lower bound: the matrices with the blocks `S + m m'`, `m`, `1` contain the normal laws with their metric, and the distance in the larger space is not
longer.

## 19. Nonlinear models (EQ-LM-NONLIN-001, EQ-LM-NONLIN-002)

Along `t(r) = t_0 + r d` the predictions are `y_0 + r V d + r^2 W(d, d) / 2`. Relative to the length `r |V d|` of the step the quadratic term is `r |W(d, d)| / (2 |V d|)`; at the border of the
region `r |V d|` is the radius. The part along the tangent plane can be changed by other parameters, the part across it cannot.

For the mean over directions let `u` be uniform on the sphere: the mean of `u_i u_j u_k u_l` is `(d_ij d_kl + d_ik d_jl + d_il d_jk) / (p (p + 2))`. For the upper limit write the bending vector as a linear function
of the matrix `u u'`, whose norm is one.

The estimate solves `V' (y - f(t)) = 0`. With errors `e` of unit variance and `h = R (t - t_0)` the first order is `h_1 = Q' e`. The second order gives
`h_2 = -Q' A(h_1, h_1) / 2 + (terms with e across the plane)`, and the last terms have the mean zero, because the parts of `e` along and across the plane are independent. The mean
of `A(h_1, h_1)` is `sum_i A_ii`.

## 20. Edges (EQ-LM-LIMIT-001)

If the predictions approach their limit like `exp(-k x)` along the path `x`, the length that is left is `c exp(-k x)`, so the speed is `dx/ds = 1 / (k c exp(-k x))`, and the length is
`1 / (k u)` with `k = d(log u)/dx`. At a fold the predictions depend on the square of the distance `x* - x`. The length that is left is `c (x* - x)^2`, the speed `1 / (2 c (x* - x))`, `k = 1 / (x* - x)`, and
the length is `1 / (2 k u)`. The code tells both cases apart by looking behind the edge: after a fold the predictions move away again.

## 21. Triangles as a surface (EQ-NUM-SURFACE-001, EQ-NUM-SURFACE-002)

If every directed side occurs once, two triangles at an edge run through it in opposite directions, so the orientation is consistent. The triangles at a point with the map
`j -> k` form paths and cycles. One cycle is a disk around an inner point, one path a half disk at a border; anything else is no surface.

The angles of all `F` triangles add up to `pi F`. With `V_b` border points the sum of the missing angles is `2 pi (V - V_b) + pi V_b - pi F`. Every triangle has three sides, inner edges count twice and border
edges once, and there are as many border edges as border points: `3 F = 2 E - V_b`. So the sum is `2 pi V - pi V_b - pi F = 2 pi V - 2 pi E + 2 pi F`.

## 22. Bundles of rays (EQ-NUM-SURFDIST-001)

A shortest way does not pass through a point with less than a full angle, because it could be shortened on one side. In the plane of two unfolded triangles a way that is not straight could be
shortened. So the ways are straight between sources, saddle points and borders.

Let `x` be a place in `[p, q]` on the side and let a way of the bundle go on from there. If `D(a) + |a q| < d + |I q|`, consider the triangle `a`, `q`, `I`: the ray from `I` through `x` and beyond is
crossed or replaced by the way over `a`: `D(a) + |a x| <= D(a) + |a q| - |x q| < d + |I q| - |x q| <= d + |I x|`. So every place in the interval is reached earlier over `a`. The other side is the same.

Two bundles enter a triangle through the same side at `x_1` and `x_2 < x_1` on their ways to the upper corner `c`, and the first way is shorter. A ray of the second bundle between `x_2` and `x_1` that leaves on the side beyond
`c` crosses the segment from `x_1` to `c` at a place `r`. If the second way to `r` were shorter, then the second way over `r` to `c` would be shorter than the first one. So these rays are not needed. For rays that enter beyond `x_1` this argument
does not hold, and they are kept.

## 23. Parts of a flow (EQ-NUM-SURFHODGE-001, EQ-NUM-SURFHODGE-002)

With `g_ij = grad l_i . grad l_j` in a triangle of the area `A`: `g_ij = -cot(c) / (2 A)` for the angle `c` opposite to the side, `g_ii = (cot b + cot c) / (2 A)`, and the integrals of `l_i l_j` are `A / 12` and `A / 6`. This gives the products of the
fields of two sides: `(cot a + cot b + 3 cot c) / 12` for a side with itself, `c` opposite to it, and `(cot s - cot p - cot q) / 12` for two sides with the common corner `s`. For `f = d u` the sum is `u' S u`, because the fields
of a slope add up to the gradient.

The minimum over `u` gives `d' (f - d u) = 0` in these products: the rest has no sources. The harmonic flows have neither whirls nor sources, so they are orthogonal to all slopes. The rest minus its projection to them is the whirling part.

Count the edges of a connected surface: `V - 1` are in a tree of points. The other edges connect the triangles, and the outside as one more node if there is a border. A tree over them has `F - 1` edges without and `F` edges with a border. So
`E - V - F + 2 = 2 - X = 2 g` or `E - V - F + 1 = 1 - X = 2 g + b - 1` edges are left. Give one of them the value one, the others and the tree of points zero; then every triangle, from the last ones of the tree on, determines the value of its door by
the condition of no whirl.

## 24. Masses that cancel an error (EQ-NUM-SURFLAP-001, EQ-PROC-SURFFIELD-001)

Take equal triangles with three equal sides `h`. A point has the area `a = 3^(1/2) h^2 / 2` and six neighbours `e_j`, and every edge has the weight `1 / 3^(1/2)` in `S`. For a wave with the wave vector `k` the sum of
`(k . e_j)^2` is `3 h^2 k^2` and that of `(k . e_j)^4` is `9 h^4 k^4 / 4`. So `S` multiplies the wave by

`3^(-1/2) sum (1 - cos(k . e_j)) = a (k^2 - h^2 k^4 / 16 + O(h^4 k^6))`,

and the masses with the spread `q` multiply it by `a (1 - q + q / 2 + (q / 12) sum cos(k . e_j)) = a (1 - q h^2 k^2 / 8 + O(h^4 k^4))`. The quotient is `k^2 (1 + (2 q - 1) h^2 k^2 / 16 + ...)`. With `q = 1/2` only the fourth
order is left.

For a field let `K = c^2 M(1/2) + S`. It multiplies a wave by `a m (c^2 + k^2)` with `m = 1 - h^2 k^2 / 16`, up to the fourth order. The exact field has the density `(c^2 + k^2)^-(n+1)`, so the values at the points need the
factor `(c^2 + k^2)^-(n+1) / a`. The matrix `K^-1 N K^-1 ... N K^-1` with `n` masses `N` that multiply by `a p` has the factor `p^n / m^(n+1) (c^2 + k^2)^-(n+1) / a`. So `p = m^((n+1)/n)`, which is `1 - (n + 1) h^2 k^2 / (16 n)`, up
to the fourth order. This is the spread `q = (n + 1) / (2 n)`: the exact products for `n = 1`, and nearly the mean for large `n`.

On a mesh whose points have different numbers of neighbours the cancellation is not complete there. The campaign shows both cases.

## 25. Coefficients of the method of Radau (EQ-ODE-RADAU-001, EQ-ODE-RADAU-002)

Let `u` be the polynomial of the degree three with `u(0) = 0` and the values `z_i` at the nodes `c_i`. Its derivative at the node `c_i` is `sum_j d_ij z_j` with the derivatives `d_ij` of the polynomials of Lagrange for the nodes `0, c_1, c_2, c_3`.
The equations of the stages say that this derivative is `h f`. So `(d_ij)` is the inverse of `(a_ij)`, and no table is needed. The code computes it this way.

Multiply the equations for the stages with this inverse and divide by `h`. Let `T` contain the vectors of the eigenvalues, `D = T L T^-1`. In `W = T^-1 Z` the linear part `L / h W M - J W` falls into one real equation and one pair. With
`L = [[a, b], [-b, a]]` for the pair, `(L W)_2 + i (L W)_3 = (a - i b) (W_2 + i W_3)`, one complex equation.

The estimate compares `y + Z_3` with a formula that also uses the slope at the begin. For `J = 0` it is `h / g (f_0 + sum w_i Z_i / h)`. For the solutions `t`, `t^2` and `t^3` the sums `sum w_i c_i^k` are `-1, 0, 0`, so the estimate
vanishes up to the degree three.

## 26. Events and derivatives (EQ-ODE-RADAU-003, EQ-ODE-RADAU-004)

The end `y_s` of a step with the length `s` depends smoothly on `s` and agrees with the solution up to `O(s^6)`, the polynomial within the step only up to `O(h^4)`. So the zero of `s -> g(t + s, y_s)` is the better time. The polynomial gives the start
for a secant iteration.

Differentiate the equations of the stages by a parameter at a fixed length of the step: `M dZ_i = h sum_j a_ij (J_j (S + dZ_j) + P_j)`. This is a linear system for `dZ` with three times as many unknowns. It is solved directly, so no error of an iteration
enters. The change of the step length with the parameter is not included; it belongs to the error of the method and not to the solution.

At an event `g(t(p), y(t(p), p), p) = 0`. The derivative is `(g_t + g_y y') dt + g_y S + g_p = 0`. After a jump `y+(t(p), p) = R(t(p), y(t(p), p), p)`. The solution after the event is taken at the fixed time `t(p_0)`, that is `y+ - y+' dt`
in first order. This gives the formula of the entry.

## 27. Constraints (EQ-ODE-DAE-001, EQ-ODE-DAE-002)

`U' M = 0` gives `0 = U' f(t, y)`. Write `y = W a + V b` with a complement `W` of the null space. `M y' = M W a'` does not contain `b'`. If `U' J V` has an inverse, the constraints determine `b` as a function of `t` and `a`, by the theorem on implicit
functions, and an ordinary differential equation for `a` is left. If it has none, a solution may still exist, but the constraint has to be differentiated first; the error of the method grows then with `1 / h`.

For starting values let `d` be the step for the present values and `d'` the step that the same derivative gives at the new ones. Close to the solution `|d'| = O(|d|^2)`. If `|d'| > (1 - s / 2) |d|` for the share `s`, the step was too long. This test compares changes of the unknowns with each other: a constraint in other units gives the same steps, and an
unknown in other units the same ratios. A constraint holds as well as it can if what is left of it is below the rounding error of its terms `|J_ij y_j|`.

The derivative of the constraint by the time is `U' (f_t + J y') = 0`. Together with `M y' = f` this determines `y'`, because `M y' = 0` and `U' J y' = 0` leave only `y' = V b'` with `U' J V b' = 0`.

## 28. Life curves (EQ-FATIGUE-LIFE-001 to EQ-FATIGUE-LIFE-005)

A narrow-band normal load is a wave with a slowly changing size. Its highs `h` have the density `h / s^2 exp(-h^2 / (2 s^2))`, and every wave is a cycle with the range `2 h`. With `u = h^2 / (2 s^2)` the density is `exp(-u)` and the range is
`2 s (2 u)^(1/2)`. For one exponent `E (r / r_0)^m = q^m integral u^(m/2) exp(-u) du`. The border `r = r_0` is `u_0 = 1 / q^2`; it cuts the integral into both incomplete gamma functions.

In `g = 1 / s` and `d = b / s` the numbers `z_i = g y_i - d . x_i` are linear. `ln g`, `-z^2 / 2` and `ln P(Z > z)` are concave functions, so the sum is concave: the damped method of Newton finds the only top.

Without stopped tests `x . b` is normal around the true line with the deviation `w s`, `w^2 = x' (X'X)^-1 x`, and independent of `s'`. The bound `x . b - k s'` lies below the quantile `x . b_0 - z_p s` if `((x . b - x . b_0) / (w s) + z_p / w) / (s' / s) <= k / w`. The left side has the
noncentral law of Student with `n - 2` degrees of freedom and the shift `z_p / w`. The estimate of `ln s` has the variance `1 / (2 n)`; the code uses this relation to get the degrees of freedom for tests with stops too.

## 29. Cracks (EQ-FATIGUE-GROWTH-002, EQ-FATIGUE-INSPECT-001)

The size after one more block is `a + G(a)`. For small steps `dN / da = 1 / G(a)`; the first neglected term changes `N` by `ln(G(a_1) / G(a_0)) / 2`, half a block for every factor `e` in the growth.

Let `L(a)` be the life from `a` to the limit for the factor one. A factor `c` divides all lives by `c`. So a crack that starts at `a_0` has `L(a(t)) = L(a_0) - c t`, and it fails at `T = L(a_0) / c`. For a given `a_0` the times of the plan cut the axis of `ln c` into intervals. Within
each of them the product of the probabilities to miss the crack is smooth, so the rule of Gauss converges fast.

## 30. Bounds that rounding cannot spoil (EQ-OPT-INT-001, EQ-OPT-INT-002)

Let `x` satisfy the limits and bounds of a case. For `p <= 0` the product `p . (A x - b)` is not negative, and `q . (E x - f)` is zero. So `c . x >= c . x - p . (A x - b) - q . (E x - f) = p . b + q . f + s . x`, and every term `s_j x_j` is at least the smaller one of its values at both bounds. Nothing
was assumed about where `p` and `q` come from. For the prices of the solved linear program the bound is its value; for prices with rounding errors it is a little lower and still true. If all unknowns and costs are whole, the bound may be rounded up.

A case differs from its parent in one bound of an unknown in the basis. The signs of the costs do not depend on the values of the unknowns, so they stay right, and only this one unknown is outside. Every exchange keeps the signs because of the choice of the smallest quotient. If no unknown can move in the direction
that repairs the violation, the row itself says that the case is empty. It is the sum of the limits with the factors in the columns of the slacks, so for all points of the case `sum_j (y'A)_j x_j + y . s = y . b`. The left side lies between the sums of its smallest and largest terms. If `y . b` lies outside of this range by more than the rounding
errors, no point is left, whatever errors the factors `y` have.

If the test fails, nothing is proved, and the case is divided at any unknown with more than one value left. Every division makes both parts smaller, so it ends at single points. A single point is allowed or not; this is a sum of a few products for every limit. So the answer does not depend on the quality of the tables, only the number of cases does.
With unknowns that need not be whole, a linear program for them is left. In rational numbers the method above makes no errors: it ends with a point or with a row that is a proof.

All costs are multiples of their greatest common divisor `g`, a power of two times a whole number, because every floating-point number is one. A bound may rise to the next multiple of `g`. The products and sums are exact as long as they stay below `2^52` units in the last place of the costs.

## 31. Entropy of readings with hidden states (EQ-PROC-HMM-004)

For a process in balance `H(Y_n | Y_1..Y_(n-1))` falls with `n` to the entropy `h` of a new reading, because more knowledge does not raise an entropy. For the lower side `H(Y_n | Y_1..Y_(n-1), S_1)`: the first state contains everything that the readings before it say about the later ones. So
`H(Y_n | Y_1..Y_(n-1), S_1) = H(Y_n | S_1, Y_1..Y_(n-1), Y_0, Y_(-1), ...) <= H(Y_n | Y_(n-1), ..., Y_(-k))` for all `k`, and the right side tends to `h`.

A link that adds such readings, `Y = X + Z` modulo the number of values `q`, has `I(X_1..X_n; Y_1..Y_n) = H(Y_1..Y_n) - H(Z_1..Z_n) <= n log q - H(Z_1..Z_n)`, because `Z` does not depend on `X`. Independent inputs with equal probabilities make all outputs equally probable and reach the bound. So the capacity is `log q - h`.

## 32. Predicting every reading from its neighbours (EQ-SUR-NEAR-001, EQ-SUR-NEAR-003)

The product of the laws `q(y_i | y_N(i))` is a density, whatever sets `N(i)` of earlier points are chosen, because every factor integrates to one in the order from the last to the first. If each factor is the conditional law under the exact density `p`, the loss is
`E_p[log p(y) - log q(y)] = sum_i (h(y_i | y_N(i)) - h(y_i | y_1..y_(i-1)))`. Every term is the information that the points left out still have about `y_i`. So it is not negative, and it falls when a set grows. For normal laws it is half the logarithm of the quotient of the two variances.

The slope of each factor has the expectation zero under the exact law with the true parameters, because the factor is the exact conditional law for given `y_N(i)`. So a fit is not biased by the number of neighbours to first order; it only uses less of the information.

For the derivatives let `K` belong to the neighbours and the point together, with the point last, and `b = (-w, 1)`. Then `K b = (0, v)`, `v = b . K b` and `e = b . (y - m)`. From `dw = K_N^-1 (dk - dK_N w)` follows `dv = b . dK b`, since the terms with `dw` cancel, and `de = -dw . (y_N - m_N) = -(dK b)_N . K_N^-1 (y_N - m_N)`.
Under the law of the neighbours the expectation of `de_j de_k` is `q_j,N . K_N^-1 q_k,N`. The change by the variance of the function needs no table of its own: `(K - s I) b = (0, v) - s b` for the noise `s`.

The best trend `beta` for given parameters has a slope of zero. So the slope of the likelihood with the best trend is the partial one at this trend, and sums of products of all columns, readings and trend functions, are enough to evaluate it after the pass.

## 33. Events that trigger events (EQ-PROC-TRIGGER-003, EQ-PROC-TRIGGER-005)

**A bound for the fit.** For any `y >= 0` the logarithm is concave, so `sum_k log((y . u_k) / (x . u_k)) <= n log((1/n) sum_k (y . u_k) / (x . u_k)) = n log(y . g / n)`, and `y . g <= q (y . c)`. Hence `f(y) <= sum_k log(x . u_k) + n log(q s / n) - s` with `s = y . c`. The right side is largest at `s = n` and has the value
`sum_k log(x . u_k) + n log q - n` there. Subtracting `f(x)` gives `n log q - n + c . x`. At the best point `g_j <= c_j` for all `j`, with equality where `x_j > 0`, so the bound is zero there. The step `x_j <- x_j g_j / c_j` never lowers `f`, which is the same inequality with the parts of each logarithm as weights.

**Expected numbers.** The rise `r_i - m_i` fades with the rate `b_i` and jumps by `a_ij b_i` at an event of kind `j`, which comes with the rate `r_j`. So `d E r_i / dt = -b_i (E r_i - m_i) + b_i sum_j a_ij E r_j`. Together with the integrals and the constant one this is a linear equation, and a single matrix exponential solves it exactly.

**No event.** Without an event the rise only fades: `r_i(T + s) = m_i + (r_i(T) - m_i) exp(-b_i s)`. The probability of no event is the exponential of minus its integral.

## 34. Steps and units (EQ-OPT-FD-006 to EQ-OPT-FD-009, EQ-OPT-UNIT-002, EQ-OPT-UNIT-004, EQ-INV-UNIT-001, EQ-OPT-OLM-003)

**Two quotients.** With `D(h) = f'(x) + h^2 f'''(x) / 6 + O(h^4)` and `k = c h` the difference `D(h) - D(k)` is `(1 - c^2)` of the error of `D(h)`, 0.863 of it for `c = 0.37`. Errors of the values of size `r` add at most `r / k` to `D(k)`. So the difference plus the rounding is an estimate of the error of `D(h)`, as long as the fourth order does not count.
For a wave with the period `P` and `h = m P` the quotient is zero. `D(k)` is zero as well if `c m` is whole; for `c = 1/2` this is every second `m`, for `c = 37/100` every hundredth.

**Why the factors between the steps are irrational.** Let `h = m P + d` with a small `d`, so that the difference over `h` is that over `d`. For a whole or decimal factor `q` with `q m` whole, the difference over `q h` is that over `q d`, and both second differences divided by the squares of their steps agree. The next step then confirms the wrong one. For an irrational `q` the phase `q m P` is spread evenly over the period, and an agreement within a share `e` has a probability of about `e` at each step.

**Where good steps are.** Let the function have the size `A` and errors `R A`. Over short steps its difference is an error, about `R A`, over long ones it is about `A`, and in between it grows with the first or second power of the step. So the largest rise between two neighbouring steps encloses the steps that are of use, also if none of them was tried.

**Relative gradient.** Let `x_i = s_i z_i` with sizes `s_i >= |x_i|`. The change of `f` for a change of `x_i` by its own size is `g_i s_i = df/dz_i` to first order. It does not depend on the unit of `x_i`. If `|g_i| <= t` and all sizes are at most 1024, then `|g_i| s_i <= 1024 t`, so the test adds nothing for such unknowns.

**A slope that has settled.** Let `g(x) = g_0 + H (x - x_0)` along one unknown, with its minimum at `m = x_0 - g_0 / H`. Then `g(x) / g_0 = (m - x) / (m - x_0)`. A slope that has fallen to a thousandth shows that all but a thousandth of the way is done. If the unknown is far larger than its way so far, the slope has not changed. With other unknowns the slope is `g_0 + H (x - x_0) + sum_k H_ik (x_k - x_0k)`, and the last term can take it to zero as well. The decrease that belongs to the unknown itself is `|g_0 (x - x_0)|` to first order, half of this for a parabola. If this is below a thousandth of the whole decrease, the other unknowns have moved the slope.

**What is left.** The lowest value along one unknown is lower by `g^2 / (2 H)`. With `s = sqrt(2 F / H)` this is `F (|g| s / F)^2 / 4`. A relative gradient of `6e-6` in measured sizes therefore leaves `1e-11 F`.

**Before the rise.** Let `f` be convex and higher by `r` at the distance `d` down the slope, and `a = |g| d`. Then `f >= f(x) - a` on the way. The parabola with the same slope and rise is `f(x) - a u + (a + r) u^2` with `u = t / d`. It is lowest at `u = a / (2 (a + r))`, by `a^2 / (4 (a + r))`.

**A felt size.** For a parabola with the second derivative `H` along `e_i`, taken at its lowest place, `f(x + l e_i) - f(x) = H l^2 / 2`. The length for the change `F` is `s = sqrt(2 F / H) = l / sqrt(c)` with `c = H l^2 / (2 F)`. In the unknowns `z_i = x_i / s_i` every second derivative is `H s^2 = 2 F`. If `F` were the change since a start `n` sizes away, it would be about `n^2` for a parabola and `n^4` for a fourth power, and the length `n` times too large or more. The step from `l` to `l / sqrt(c)` is exact for a parabola, and for `f` of another power the next steps correct it.
At a place with a slope the first steps are longer than needed, since the slope adds `|g| l`; the search moves up the slope, so that both terms have the same sign and cannot cancel.

**Fits.** For `Phi(x) = ||W (G(x) - y)||^2 / 2` the value at an output of zero is `E = ||W y||^2 / 2`. If the data are multiplied by `a`, and the model with them, `Phi`, `E` and the gradient grow by `a^2`. So `g_i s_i / E` has no unit. For a robust loss whose threshold is multiplied as well the same holds with `E = sum rho((W y)_i)`. For a given threshold `rho` grows with the first power of large residuals, and `||W y||^2` would be far too large.
If one unknown alone explains the data in the linear model, `W J e_i s = W y` in the least squares sense gives `|s| <= ||W y|| / ||W J e_i||`, with equality for parallel vectors.
Along one unknown the linearized cost `||r + J e_i t||^2 / 2` is lowest at `t = -g_i / ||J e_i||^2`, by `(g_i / ||J e_i||)^2 / 2`. With `g_i = (J e_i)' r` this is `||r||^2 / 2` times the square of the cosine between `r` and the column, and has no unit.

**Errors of a matrix.** Let `A = D (S + E) D` with the measured correlation-like matrix `S + E` and `|E_ij| <= e_ij`. Then `||E||_2 <= s = sqrt(sum e_ij^2)`, and no eigenvalue moves by more than this. If the smallest one of `S + E` is above `10 s`, `(S + E)^-1` differs from `S^-1` by at most about a tenth of its norm.

## 35. Two numbers that can almost replace each other (EQ-OPT-FD-010, EQ-REG-BASIS-001, EQ-MISS-003)

**Intercept and slope.** With weights of one and a covariate with the mean `c` and the deviation `s` the information is `n [[1, c], [c, c^2 + s^2]]`, and its inverse is proportional to `[[c^2 + s^2, -c], [-c, 1]]`. The correlation of the two estimates is `-c / sqrt(c^2 + s^2)`. In units of the curvatures the smallest eigenvalue is `1 - |c| / sqrt(c^2 + s^2)`, about `s^2 / (2 c^2)`. For the years from 2010 to 2021 this is `1.5e-6`, so that errors of `1e-6` in the entries leave nothing of it.

**One look more.** Let `A = D S D`, and let `S + E = V diag(l) V'` be what was measured, with `||E|| <= s` and `l_1 <= s`. Along `b_1 = D^-1 v_1 / sqrt(s)` the curvature is `b_1' A b_1 = v_1' S v_1 / s = (l_1 - v_1' E v_1) / s`. It is at most two, and for a difference it is a number like any other. `v_1` differs from the true axis by at most about `s / l_2`, so that `v_1' S v_1` is the true eigenvalue plus at most about `s^2 / l_2`. After one round eigenvalues down to the size of `s^2` stand out, and after a second one far smaller ones. This is an estimate of the order. What counts for the result is the test of [EQ-OPT-FD-009], which is applied to the new matrix.

**Every variance.** Let `M` be a positive definite matrix and `||E|| <= d min l(M)` with `d < 1`. Then `|x' E x| <= d min l(M) ||x||^2 <= d x' M x`, so `(1 - d) M <= M + E <= (1 + d) M` in the sense of quadratic forms, and the inverses are ordered the other way. For every vector `b`, `b' (M + E)^-1 b` lies between `1 / (1 + d)` and `1 / (1 - d)` times `b' M^-1 b`. The variance of an unknown is such a form with a row of `B`, and also the variance of any combination.

**Incomplete data.** For complete data with `Sigma_hat = L L'`, `mu = mu_hat + L t` and `Sigma = L (I + U) L'` the log-likelihood is `-n/2 (log det(I + U) + tr (I + U)^-1 + t' (I + U)^-1 t)` and a constant. Up to second order `log det(I + U) = tr U - tr U^2 / 2` and `tr (I + U)^-1 = p - tr U + tr U^2`, together `p + tr U^2 / 2`. The information is therefore `n` for every `t_j`, `n / 2` for a diagonal entry of `U`, `n` for a pair of equal entries beside it, and zero between them. No correlation appears in it.
