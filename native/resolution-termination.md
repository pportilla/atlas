# Why exhaustive hypersurface resolution terminates

## Statement and scope

Let $n\geq 1$ be finite and let $0\ne f\in\mathbb Q[x_1,\ldots,x_n]$
vanish at the origin. For intrinsic resolution suppose the germ is reduced.
For embedded resolution allow arbitrary positive multiplicities.

**Theorem.** The exhaustive projective search in
[general_resolution.search](../engine/general_resolution.py) with the full
verifier reaches a certified resolution and a complete geometric exceptional
dual complex after finitely many attempts. The same holds when the verifier
requires the owned strata and the two local zeta functions. The result
applies in every finite ambient dimension. The modification it finds need
not be minimal.

This is an algorithmic termination theorem. We use the usual exact arithmetic
model, with room for every finite intermediate object, including its indices,
exponents and recursion stack. We assume correct implementations of the
elementary arithmetic, polynomial and algebraic-number primitives, and a
functioning worker system. In the timed implementation a fixed finite
verification, when repeated with unbounded allowances, must eventually get
enough execution time. For example, a uniform positive share of the CPU and
bounded startup cost suffice. Merely promising that a worker runs for *some*
time on each retry would be too weak.

This is the independent fallback for ordinary exhaustive resolution. No
decrease of the invariants of an experimental centre rule is assumed.
A caller has to reach the search or run it fairly alongside the other rules.
The theorem gives no deadline for a quick job, no claim about other input
categories or a particular saved modification, and no bound on the resources
of a machine executing the program. It concerns resolution and its strata,
independently of the subsequent search for monodromy witnesses.

The essential point is to prove that **one finite code passes all tests at
one finite effort**. Existence of a resolution alone would leave this open.

## 1. One finite description suffices

Factor $f=u\prod h_i^{m_i}$ over $\mathbb Q$, keeping the distinct
irreducible $h_i$ vanishing at zero and putting the rest into $u$. Then
$u(0)\ne0$. Resolve the global reduced hypersurface $X=V(\prod h_i)$.
Restriction to $D(u)$ gives the required germ. Multiplicities change only
the orders of the pullback. [Local support](../engine/identity_atlas.py)

Apply [Bierstone and Milman, Theorem 1.6](https://arxiv.org/pdf/alg-geom/9508005#page=5)
over $\mathbb Q$. This gives finitely many blowups of the smooth ambient
space. The final strict transform $X'$ is smooth and crosses the exceptional
divisors normally. The centres all map into $\operatorname{Sing}X$.
Indeed a centre in the current singular locus does so because the map is
unchanged outside the original singular locus. The subsequent centres used
for transversality lie over the previous exceptional locus. The accumulated
exceptional hypersurfaces are smooth with normal crossings, also after
extension to the algebraic closure.

By [Stacks, Lemma 31.33.14](https://stacks.math.columbia.edu/tag/080B),
two successive blowups give a blowup whose centre has support the union
of the first centre and the image of the second. Induct. All schemes here
are of finite type over a field and all the centres are finitely presented.
The resulting map is the blowup of a nonzero ideal
$I=(g_0,\ldots,g_r)$ of the affine base, supported inside
$\operatorname{Sing}X$. Its inverse image of $V(I)$ has precisely the
accumulated exceptional support. For zero steps take $I=(1)$.

Use the graph embedding in $\mathbb A^n\times\mathbb P^r$ determined by
these generators. Take **one boundary ideal per geometric exceptional
divisor**, with its reduced structure. Each has finitely many generators
homogeneous in the projective coordinates. The divisors, their intersections
and their intersections with $X'$ have only finitely many geometric
irreducible components. Include the coefficients of defining equations of
all of them in one number field $K$. This is possible since every coefficient
is algebraic and the list is finite. We may enlarge $K$ to be nontrivial,
so completeness can use the general marked chart path even if a packed
rational shortcut declines.

Choose an integral primitive element $\theta$ of $K$ with monic irreducible
polynomial $m$. Express the boundary coefficients in its power basis, clear
rational denominators separately in each generator and discard zero rows.
The centre remains rational. Any embedding of the whole description simply
conjugates the proof. These data have a finite
[integer code](resolution_candidate.cpp). Only the centre, field and
boundary need encoding. The remaining components will be recovered.

## 2. Finite exact ideal operations

The tests use polynomial rings over $\mathbb Q$, adjoining $m(\theta)$
as a relation for $K$. In the block orders the ordinary variables precede
$\theta$. A proper ideal then has $m$ as its only monic reduced scalar row.
The other rows have coefficients reduced modulo $m$. Equivalently one can
work over $K$ with the ordinary variables alone.

Ordered division terminates by descent of the leading monomial. Each
nonzero new remainder in Buchberger's algorithm strictly enlarges the
leading monomial ideal. The ascending chain condition gives finitely many
such enlargements, hence finitely many pairs. Elimination computes
intersection by contracting $(tA,(1-t)B)$, saturation by contracting
$(A,1-tg)$ and radical membership by testing whether this last ideal is the
unit ideal. Ideal quotients by a nonzero $g$ follow by dividing generators
of $A\cap(g)$ by $g$. These are finite operations even when an intermediate
basis is much larger than the input.
[Wide orders](field_wide.cpp) · [Ideal operations](primary_decomposition.cpp)

Pullbacks admit [finite sparse substitution](sparse_composition.hpp) by
binary powering. For a [Jacobian minor](affine.cpp) on columns $J$,
multiply each column $j$ by $x_j$. A term $c x^e$ in a source equation
now contributes $c x^e(e_j)_{j\in J}$ to the corresponding row. Expand
by multilinearity over one term per row. Every scalar determinant is an
integer determinant of exponents. Every nonzero summand contains
$\prod_{j\in J}x_j$, so removing that monomial gives the required minor.
This also works if a fast polynomial determinant algorithm declines.

For rational factorization one can clear denominators and remove content.
The [finite divisor search](rational_factor_fallback.cpp) uses mixed radices
$1+\deg_{x_i}f$. Every factor fits the same exponent box by additivity of
partial degrees. Thus substitution into one variable preserves all its
coefficients. For image degree $D$ a primitive integral divisor has
coefficients bounded by $2^D\lVert f\rVert_1$. Indeed the product of its
absolute leading coefficient and all root moduli greater than one is its
Mahler measure. This quantity is multiplicative, at least one for each
integral factor, and at most the coefficient sum for the input by the
circle mean formula. Expanding the divisor gives the bound. One factor of
a proper split has image degree at most $D/2$. Checking all such bounded
descriptions by exact division is finite, and recursion lowers degree.

## 3. Every chart passes the geometric tests

On $U_i=1$ the graph is defined by
$(g_j-g_iU_j:j\ne i):g_i^\infty$. This is the closure of the graph on
$D(g_i)$, as follows also by mapping $U_j$ to $g_j/g_i$ in the localization.
Adding the reduced equation and saturating by $g_i$ gives the strict
transform. No component of $X$ is lost since its generic point is smooth.
The chosen exceptional ideals dehomogenize to exactly the reduced boundary
of the pivot. Thus the radical cover tests and the smooth-locus check pass.
[Chart construction](../engine/blowup_ideal.py) · [Wide tests](graph_wide.cpp)

For an intersection with ideal $J$ and expected codimension $c$, the test
tries sets $F$ of $c$ generators, their Jacobian minors $M$ and generators
$q$ of $(F):J$. On $D(qM)$ the selected equations generate $J$ locally
and have full rank. Conversely, at a smooth point of that codimension,
some $c$ rows give a basis of the conormal space and have a nonzero minor.
Nakayama's lemma gives local generation. Clearing the finitely many local
denominators yields an element of $(F):J$ nonzero there, so some generator
also works. These opens cover every required smooth intersection. Empty
intersections have unit ideal. The ambient space, strict transform and
all subsets of the finitely many divisors therefore pass.

## 4. Every smooth stratum splits at finite effort

Fix a nonempty smooth equidimensional affine stratum $S\subset\mathbb A^N$
of dimension $d$ from these charts. Its geometric components are disjoint
and defined over $K$ by step 1. Solving a graph equation with constant
nonzero coefficient gives an isomorphism dropping one coordinate. The
[decomposition loop](../engine/geometric_components.py) can do this at
most $N$ times. Ambient space is immediate. A hypersurface needs only the
factor tests below. Otherwise $d<N$.

### A projection in the schedule separates the components

Choose $d$ independent linear forms $u$ giving a finite projection to
$\mathbb A^d$. To see why generic choices work, intersect the projective
closure at infinity with the $d$ hyperplanes. The set at infinity has
dimension at most $d-1$, so general hyperplanes miss it in common.
This is an open condition by projectivity. In the homogeneous ring the
quotient by the homogenizing coordinate and the $u_i$ is then finite
dimensional. Lifting a homogeneous basis and inducting on degree gives
module finiteness over these forms. Dehomogenizing proves finiteness for
$S$. Every component dominates the base by its dimension.

Over $K(u)$ the resulting algebra is finite and reduced, hence separable
in characteristic zero. A further linear form $t$ separates its finitely
many geometric points. For each pair, coincidence excludes one proper
linear hyperplane of choices. For $d=0$ this is just separation of a finite
set of points.

These choices can be made in $\mathrm{SL}_N(\mathbb Z)$. Here is a way to
avoid assuming a search bound for a generic matrix. The first $d$ rows of
such matrices are Zariski dense among independent frames. Indeed integer
elementary shears are dense in each one-parameter shear group, and these
groups generate $\mathrm{SL}_N$ by row reduction. Any independent $d<N$
rows extend to determinant one. Once the first rows are fixed, if $N-d>1$
the same argument on the remaining rows gives a last row separating the
generic points. If $N-d=1$ the remaining coordinate already separates
them. The one-coordinate case needs only the identity. Both the changes
and their inverses occur since the [projection schedule](component_geometry.cpp)
lists every finite word in elementary shears by $+1$ and $-1$.

### The lexicographic shape test succeeds

For this choice of $u,t$ the elimination ideal in $K[u,t]$ is generated
by a monic square-free $P(u,t)$. Over $K(u)$ this is the minimal polynomial
of the separating element, which generates the whole finite algebra by
interpolation. Its coefficients belong to $K[u]$ by integrality and normality.
The ring of $S$ injects into its generic localization since it is reduced
and every component dominates the base. Monic division by $P$ therefore
proves the asserted contraction. Each geometric component gives one distinct
absolutely irreducible factor of $P$ defined over $K$.

Each other coordinate $x$ is a polynomial in $t$ over $K(u)$, so there is a
row $a(u)x-b(u,t)$ with $a\ne0$ in the ideal. Order the other eliminated
variables first, then $x,t,u,\theta$. A basis head dividing the head of
this row must contain $x$, since neither a parameter relation nor a scalar
head can divide it. Thus the basis contains a row linear in $x$ whose
coefficient is independent of $t$ and of the other eliminated variables.
[The implementation](component_projection.cpp) moves each $x$ to this
position when needed. The product of the denominators is nonzero generically
on every component. On its nonvanishing open the graph equations and one
factor of $P$ describe exactly the corresponding component. Saturation
recovers its closure. Their intersection of ideals equals the original
radical ideal, so the disjointness and coverage checks pass.

### Number-field factorization terminates

The [marked factorizer](field_factorization.cpp) removes repeated factors
by gcd with the partial derivatives. Consider its square-free part $F$.
For distinct embeddings $\sigma,\tau$ of $K$, the translated conjugates

$$
\sigma F(X+\sigma(\theta)v(a)),\qquad
\tau F(X+\tau(\theta)v(a)),\qquad v(a)=(a,a^2,\ldots,a^s)
$$

are coprime for all but finitely many integers $a$. Otherwise one fixed
pair of absolute factors would agree up to scale for infinitely many $a$.
Normalize the leading coefficients, which translation preserves. Polynomial
identity gives agreement for all $a$, in particular at zero. This common
factor is invariant under translations by
$(\sigma(\theta)-\tau(\theta))v(a)$. Invariance under one vector implies
invariance under its whole line by iteration in characteristic zero.
The vectors span the space by Vandermonde, contradicting nonconstancy.
For the single-axis shortcut on a rational irreducible polynomial every
absolute factor depends on that axis by Galois conjugacy. The same argument
then gives the contradiction on that line.

Consequently some shift has square-free rational norm. Each irreducible
factor over $K$ contributes one rational irreducible norm factor. Indeed
its absolute factors form one orbit under the subgroup fixing $K$.
Taking the conjugate translates gives one orbit under the full Galois
group, without repetition. Undoing the shift and taking gcd recovers the
marked factor. Exact divisions recover its finite multiplicity.

If fast composition fails, sparse expansion is finite. If the resultant
fails, eliminate $\theta$ from $(m,s-F)$ with $\theta>s>X$. As above
the elimination ideal is generated by the monic minimal polynomial $B(s)$
over $\mathbb Q(X)$. With $b=\deg B$ and $k=\deg m$, the norm is
$(-1)^k B(0)^{k/b}$ by the tower law. The exponent is important when
$F$ lies in a proper subfield. A repeated norm sends the search on to
the next shift.

### Absolute irreducibility becomes decidable at finite effort

The [coefficient test](component_geometry.cpp) uses a graded monomial
order. In a proper factorization the leading exponents add, one factor
has degree at most half the total degree, and both factors fit the input's
partial degree box. Normalize the first leading coefficient to one and the
second to the input's leading coefficient. There are finitely many head
splits and possible lower monomials. Equating product coefficients gives
a finite polynomial system for each split, including $m(\theta)=0$ when
marked. By the Nullstellensatz the system has no geometric solution exactly
when its ideal is the unit ideal. Solvability is invariant under conjugacy.

The limits on head splits and unknowns both tend to infinity with effort.
Thus one finite effort covers every split for every factor of this fixed
good projection and reaches its index. Earlier projections at that effort
perform only finite algebra and can decline. Taking the maximum over the
finitely many charts and subsets gives a common finite effort.

## 5. Gluing and replay need no further search

For a fixed intersection of boundary divisors, any two nonempty chart
opens of the same irreducible component intersect. Different components
of a smooth intersection are disjoint. With ratio vectors $a,b$ and
right pivot $p$, the equations $a_j=a_p b_j$ force $a_p$ invertible by
the left pivot equation. Hence the [overlap test](graph_replay.cpp)
is exactly nonemptiness on the common open. Grouping by these tests gives
the global geometric components. All nonempty opens participate before
testing visibility by adding the origin equations. A visible child is in
one and only one component of each parent intersection by disjointness.
That parent is visible at the same point. Ideal membership on any child
chart finds it. This proves completeness of the face tests, including
multiple cells on the same vertices. For intrinsic resolution apply the
same argument inside $X'$ and also keep the ambient divisors for replay.

[Replay](../engine/graph_record.py) reconstructs the same saturated charts
and checks any omitted pivot has empty origin fibre. Assigning a point to
its first nonzero projective coordinate partitions this fibre. The original
divisor is recovered by the verified factors and unit. Each visible prime
divisor on the smooth ambient chart is Cartier. Its powers test vanishing
order because this can be checked locally, where a prime local equation
generates the ideal. The pullback of $f$ is nonzero and the relative
Jacobian minors generate a generically nonzero ideal by birationality and
separability. Their valuations at each divisor are finite. Increasing powers
or doubling followed by binary search therefore finishes.

For integral data there are finitely many subsets. The
[Euler kernel](euler.cpp) projects out one coordinate. Each split on
vanishing of leading coefficients fixes a degree or lowers it. On a
fixed degree branch Euclidean remainders strictly decrease degree. The
gcd and its derivative give the distinct finite fibre count, with the
all-zero equations giving a line of Euler characteristic one. Exclusions
use finite additivity. Integrating these counts lowers the number of
coordinates. Conjugate sheets of a marked field have equal counts, since
the same algebraic degree and gcd tests commute with conjugacy. Dividing by
the field degree is exact. The resulting finite sums and products give the
two zetas. The check at $s=0$ follows from the resolution formula for the
unit integrand on the smooth base, whose value at the origin is one.
[Denef and Loeser](https://webusers.imj-prg.fr/~francois.loeser/jams92.pdf)

## 6. The successful attempt must run

The [decoder](resolution_candidate.cpp) reads self-delimiting nonnegative
integers and signed coefficients. The shortest code takes the rational
field, one generator, one term of coefficient $+1$ or $-1$, zero exponents
and no boundary. The first code is the smaller of these. When a prefix
fails, either already consumed data are impossible or the remaining bit
count at that length is insufficient. Trailing bits after a complete parse
are invalid too. Skipping the remaining suffix in each case loses no valid
code of that length. The cursor increases strictly and never skips the next
length. Field irreducibility testing is finite by step 2.

After finitely many optional guesses the [scheduler](../engine/resolution_search.py)
scans a finite, frozen prefix on each pass. It advances discovery even on
invalid retries and even if no early guesses were obtained. Each pass has
finitely many finite timed attempts, so discovery eventually passes any
fixed code. On later passes all encoded candidates in the frozen prefix
are retried, independently of any rejections of early guesses.

Even passes increase effort. Odd passes run the successive lists
$1$, $1,2$, $1,2,3$, and so on. In particular the code of step 1 at the
**fixed** sufficient effort of step 4 receives arbitrarily large time
allowances. Steps 2–5 show that this particular verification is finite.
Under the execution assumption one of these attempts finishes, unless
another certificate already succeeded. Increasing effort and time together
without repeating a fixed effort would not prove this conclusion.

This proves termination of the exhaustive algorithm. It gives no useful
runtime estimate. The integer code of even a small resolution can be
enormous, which is why Atlas tries geometric proposals first.
[Regression tests](../tests/test_resolution_search.py) ·
[Component tests](../tests/test_geometric_components.py) ·
[Retry tests](../tests/test_resolution_completion.py)

## How the solver reaches this search

The [ordinary dispatcher](../engine/resolve.py) attempts specialized
constructions first. In the [parallel search](../engine/exhaustive_resolution.py)
the initial head start is finite. At its end, unless a resolution has
already been found, the certificate worker runs alongside the workers
trying Newton modifications and successive centres. A pause for a Newton
replay has a finite expiry. Only the Newton worker requests that pause,
once for its proposed model. No centre rule has to exhaust its choices
for the certificate worker to proceed.

A failure to launch that worker or its abnormal exit releases the
dispatcher to try the direct projective search. Within the latter, a
failed individual verifier is discarded and its candidate remains eligible.
An unrecoverable inability to start a verifier is an execution error.
For repeated embedded factors the full verifier can also work directly
on the original equation if lifting a fast proposal from the reduced
support fails. Intrinsic reducedness is checked at the origin before
trying these proposals.

The theorem above is about this exhaustive search. Its application to the
whole front end also assumes the preceding serial operations return or
decline. A nonterminating external call before dispatch, a bounded command,
and an interrupted job are outside the theorem.
