# Certificates for the extended tangent quotient

For a parametrized cusp $f(t)=(t^2,t^3)$, which infinitesimal changes of the map survive changes of coordinates in source and target? The function `ae_codimension` counts the independent directions that survive. It returns a certified finite dimension, a proof of infinite dimension, or a lower bound when the finite-jet calculation reaches its work limit. [Compare the cusp equation and its parametrization](../docs/tutorial/local-algebra.md#compare-the-cusp-and-its-parametrization)

For a single map germ $f:(\mathbb Q^n,0)\to(\mathbb Q^p,0)$ let
$R=\mathbb Q[[x]]$, $B=\mathbb Q[[y]]$ and regard $R$ as a $B$-module by
substitution $y\mapsto f$. The extended tangent quotient is
$N=R^p/(df\,R^n+f^*(B^p))$. Its vector-space dimension is the
$\mathcal A_e$-codimension. Constant vector fields on both spaces take part.

For the cusp, substitution from the target produces the constants and all powers of $t$ of degree at least two. Thus only $(t,0)$ and $(0,t)$ survive the target vector fields. The derivative $(2t,3t^2)$ kills the first direction modulo those fields. Its multiples by $t$ have order at least two in both entries, so the second direction survives. The quotient has dimension one. [David Mond, *Some Open Problems in the Theory of Singularities of Mappings* (2015), §1.1](https://www.journalofsingularities.com/volume12/mond.pdf)

For more complicated germs, the sections below describe how Atlas certifies that the tangent quotient has the reported dimension. [Native dispatcher and filtered jets](ae_codimension.cpp) · [Public interface cases](../tests/test_ae_codimension_interface.py) · [Timing reports](../benchmarks/map-germ-timings.md)

## Filtered jets

Set $M=R^p/df\,R^n$ and $I=(f)R$. At jet degree $D$,
sparse rational echelon bases compute the source Jacobian module and,
modulo it, the span of the target products $f^be_k$. Each product is kept as
its normal form modulo the Jacobian module, and an independent product
$f^be_k$ gives $f^{b+e_j}e_k$ as $f_j$ times that normal form. The Jacobian
module is an $R$-module and each $f_j$ vanishes at the origin, so these
products span the same jet space as all $f^be_k$. Their coefficients avoid the
growth of repeated reduction by earlier target rows. The finite-jet quotient dimension
is always a lower bound. Full contact layers from degree $k\le D$ imply
$\mathfrak m^k M\subset IM$ by Nakayama over $R$ applied modulo $IM$.
Thus $M$ is finite over $B$ by completeness. For $L_d$ the image of
$\mathfrak m^d M$ in $N$, full tangent layers from degree $d$ through $D$
give $L_d=L_{D+1}$. If $d+k\le D+1$, then
$L_d=L_{d+k}\subset (y)L_d$ and Nakayama over $B$ gives $L_d=0$.
This proves the reported dimension, even when earlier jet dimensions have
temporarily stopped growing. A positive-dimensional support for
$M/IM$, detected locally using $f$ and the maximal minors of $df$, certifies
infinity because target fields contribute at most $p$ constants modulo $I$.
[Filtered computation](ae_codimension.cpp)

Without positive weights, exact coefficients near the full tail can exceed a
thousand bits. Once the target rows exceed 32 bits, Atlas first computes
the same jets modulo the first prime above $2^{61}$ that divides no numerator
or denominator of $f$. Let $A$ be the generator matrix at degree $D$, and
suppose the screen finds every column of degree at least $d$ among its pivots,
spanning $E$. For $A'$ the generators at degree $d-1$,
$\operatorname{rank}_{\mathbb Q}A\ge\operatorname{rank}_pA=\operatorname{rank}_pA'+\dim E$.
If one exact computation at degree $d-1$ gives the screen's count, then
$\operatorname{rank}_{\mathbb Q}A'=\operatorname{rank}_pA'$. Since
$\operatorname{rank}_{\mathbb Q}A\le\operatorname{rank}_{\mathbb Q}A'+\dim E$,
the rational row space contains $E$. The exact count at $d-1$ is then the
count at $D$, with full layers from $d$ through $D$, and the certificate above
applies when $d+k\le D+1$. An unlucky prime only lowers ranks modulo $p$, so
it can delay or prevent a certificate but never changes a reported value.
After a screen finds a tail from $d$, the next jet degree is $d+k-1$, the
first that can certify. Otherwise the degree grows by a quarter. Screens have
their own work allowance. When it runs out, the result is a lower bound from
the last exact jets. [Screen and exact check](ae_codimension.cpp)

### Module standard bases in a finite jet

Only the **source** part $df\,R^n$ of the extended tangent space is closed
under arbitrary source multiplication. Atlas computes its standard basis in
$(R/\mathfrak m^{D+1})^p$ over the rationals or the screening field.
The first term has least total degree, with ties broken by monomial and then
component. A surviving monomial shift preserves this order. A shift that kills
the first term kills the whole row.

For each normalized head the [module implementation](jet_module.hpp) records
a generator and a multiplier for every as yet uncovered multiple. It builds
the corresponding row only when reduction needs it. Two heads can cancel only
in the same component. In that case the algorithm reduces their difference
at the least common multiple, processing each new head in turn. Every other
overlap is a shift of one of these pairs. If the overlap lies beyond $D$,
both rows vanish. Otherwise a resolved pair expresses the cancellation using
strictly later terms. Repeating this argument terminates in the finite order,
so the marked columns are exactly the leading columns of the whole module.
See [Greuel and Pfister, §2.3](https://link.springer.com/book/10.1007/978-3-540-73542-7)
for the module criterion. If the pair computation exceeds its work allowance,
Atlas discards the partial basis and retries by successive source multiplication.

The target span still uses only products of the $f_j$. A product with
$b_j\operatorname{ord}(f_j)>D$ vanishes. For small exponent ranges this gives
a mixed-radix index for the visited products. Larger ranges use a sparse set.
For a curve with minimum order $m>1$, $(f)=(t^m)$ gives a contact bound
immediately. When $p>1$ the degree $m-1$ layer has at most one derivative
direction and no nonconstant target terms. A full tail of length $m$ therefore
requires $D\ge 2m-1$. Atlas can skip early checkpoints without changing the
finite-length test.

### Proving infinity on a line

Restriction to a nonzero rational line $x=tv$ maps $R$ onto $\mathbb Q[[t]]$.
Suppose all nonzero powers occurring in the restricted $f_j$ have a common
divisor $d>1$. Set $u=t^d$ and $S=\mathbb Q[[u]]$. The restricted target
fields lie in $S^p$. Enlarging them to all of $S^p$ and removing residue
zero gives a quotient of $N$ presented over $S$ by the columns

$$
t^a(\partial_i f)(tv),\qquad 0\le a<d,\quad 1\le i\le n,
$$

projected onto residues $1,\ldots,d-1$ in each component. This follows from
the free basis $1,t,\ldots,t^{d-1}$ of $\mathbb Q[[t]]$ over $S$.
If the restriction is zero any $d>1$ works. Rank below $p(d-1)$ over
$\mathbb Q(u)$ leaves positive free rank in the quotient and proves
$\dim_{\mathbb Q}N=\infty$.

The [restriction test](ae_line.cpp) uses the complete input polynomials.
The sum $h$ of the largest degrees in each matrix row bounds the degree of
every maximal row minor. Rank deficiency at $h+1$ distinct rational points
proves that all these minors vanish identically. A rank drop at an isolated
point is insufficient. The search tries coordinate lines and, in two
variables, selected rational directions including zeros of homogeneous parts.
Failure to find a line, excessive work or a full-rank specialization leaves
the other certificates available.

For $f=(x^2+y^3,y^3+x^4,x^4y+xy^4+y^6)$, restrict to $y=0$. The functional
$v_2-2x^2v_1$ kills both derivative columns and sends all target fields to
even series. Its odd part therefore maps $N$ onto $x\mathbb Q[[x^2]]$.
An independent [Singular calculation](../benchmarks/ae_mixed_module.sing)
checks infinite length using the full module over $\mathbb Q[[x^2,y^3]]$.

### Reusing a jet and bounding the exact rank

Write $c_j$ for the rational jet length through degree $j$, with $c_{-1}=0$.
An earlier exact computation with first full layer $e$ has already proved
$c_{e-1}$, even if its own degree was larger. If this equals the modular
upper bound at $D$ and $e+k\le D+1$, monotonicity forces every intervening
length to agree. No rank calculation at the new prefix is needed.

The screens can also reuse rows. If $D-D'=r\operatorname{ord}(g)$ for a
component $g$, multiplication by $g^r$ kills the ambiguity of an old jet
through $D'$. It carries the old target span modulo $df$ to the span of
all current products containing at least $r$ copies of $g$. This subspace
is stable under all target multipliers. The sparse algorithm reduces its
rows against the current Jacobian and extends only the remaining products.
It retains the original column numbering and requires no dense dual.

For a new exact prefix, let $d_j=\operatorname{ord}(f_j)$ on nonzero
components. With $E$ the ordinary Euler vector field, the defect
$u=E(f)-(d_j f_j)_j$ represents $-(d_j f_j)_j$ modulo $df$. In one slot
$s$, replace all $f^b f_s e_s$ by $f^b u$. The other slots remain unrestricted,
so this operation preserves the span in both directions. The defect starts
strictly later in every nonzero slot.

Bound the list by counting monomials of weighted order at most the cutoff
using the $d_j$. Generate one sorted path per monomial, pruning only zero
Jacobian remainders. After clearing denominators the solver eliminates
higher-order rows first, cancelling common integer factors. If $r$ pivots
and $s$ unexamined rows remain, the final rank is at most $r+s$. Reaching
the modular rank bound this way suffices. Exceeding any list, storage,
coefficient or work limit discards the attempt. The original online closure
then has its full remaining allowance.

### Target-adic certificate

For a proved contact order $k$, iterating the contact inclusion gives
$\mathfrak m^{kt}M\subset I^tM$. Through degree $kt-1$ add all $f^b e_j$
with $|b|=t$ and their **source** multiples to the Jacobian before taking
the ordinary target span. The result is exactly $a_t=\dim N/(y)^t N$.
After the source-jet search exhausts its allowance the solver can compare
this rational length with a modular upper bound on $a_{t+1}$. Equality
forces $(y)^t N=(y)^{t+1}N$. Nakayama gives $(y)^t N=0$. One equal pair
of ordinary source-jet lengths would give no such conclusion.

## Weighted tangent ranks

Suppose the source variables have positive weights
$w_i$ and each component $f_j$ is homogeneous of degree $d_j>0$. In weight
$q$ the ambient vector fields have component degrees $q+d_j$. The source
tangent rows are $x^a\partial_i f$ with $|a|_w=q+w_i$. The target rows are
$f^b e_j$ with $|b|_d=q+d_j$. These span the full extended tangent space in
that weight. The matrix corank over $\mathbb Q$ is therefore $\dim N_q$.
Clearing denominators and removing the common numerator factor by invertible
target scalings makes each component primitive and integral.
Maximal rank modulo one prime proves maximal rational rank. A positive
modular corank alone does not determine the rational corank.

Euler's identity $\sum_i w_i x_i\partial_i f=(d_j f_j)_j$ removes redundant
rows. Fix a target position $s$. For each target monomial $f^b$ of weight
$q$, the row $f^b f_s e_s$ is a linear combination of source Jacobian rows
and rows in the other target positions, since $d_s$ is nonzero.

Choose a nonzero component $g$ of weight $h$ with leading monomial $m$.
Normalize it to be monic in the coefficient field. Division by $g$ gives
$R_t=gR_{t-h}\oplus\langle x^a:|a|_w=t,\ m\nmid x^a\rangle$.
At fixed weight the column $g^r x^a$ is uniquely labelled by $a$. The
power $r$ is implicit. Division rewrites $m$ as $g-(g-m)$ using strictly
smaller monomials, and memoizes the expansion. In each residue modulo $h$
the new relations need only the source multipliers outside $(m)$ and the
target products omitting the chosen variable. Euler elimination uses a
different target slot. Only the ambient embedding needs to be injective.

For the modular pass the old dual and the fresh coordinates form the
columns of the next relation matrix. Let $C_q$ be the original number of
columns and $T_q$ the original number of rows after Euler elimination.
If the resulting modular corank equals $\max(0,C_q-T_q)$ the rational
corank is proved. The size of an inherited modular dual cannot replace
this original row count. At exceptional weights the solver can reconstruct
a reduced dual on the original monomials by CRT. Its integer columns must
reduce to nonzero scalings of the independent modular columns and annihilate
every original Jacobian and target generator over $\mathbb Q$. Incompatible
primes or unsuccessful reconstruction give no answer.

When $p=n+1$, another exact check uses the signed maximal minors $\Delta_j$
of $df$. All must vanish at zero and their joint gcd must be a nonzero
constant. The determinantal height bound then gives grade two. By
[Hilbert–Burch](https://www.math.ens.psl.eu/~benoist/refs/Eisenbud.pdf#page=501),
the Jacobian cokernel identifies with $J=(\Delta_j)$ by the signed-minor
map. Its weight-$q$ dimension is $C_q-\sum_i H_R(q+w_i)$. Compute the rank
of the scalar products $\Delta_j f^b$ in degree $q+\sum_jd_j-\sum_iw_i$
and subtract it from this dimension. The scalar projection carries the
dual in the whole polynomial ring and accounts for $R/J$ at the requested
weights. This argument uses the grading throughout.

### Reusing scalar relations across weights

When a monomial component $g$ is available and the vector boundary is wide,
Atlas tries a scalar calculation from the first weight. Put
$s=\sum d_j-\sum w_i$, $D_q=C_q-\sum_i H_R(q+w_i)$ and
$V_q=\langle\Delta_j f^b:|b|_d=q+d_j\rangle\subset R_{q+s}$.
The grade-two check over $\mathbb Q$ gives $\dim N_q=D_q-\dim V_q$.
Reducing the integral scalar generators modulo a prime gives a rank $r_q$
with $\dim N_q\le D_q-r_q$. Equality with the original Euler row-count
lower bound certifies the piece. No grade assumption over the finite field
is needed. When the bounds differ, the solver computes the scalar span
over $\mathbb Q$ by integer polynomial reduction.

Write $h=\deg g$ and ignore the nonzero scalar factor of $g$. In each
weight residue, multiplication by $g$ embeds $V_{q-h}$ into $V_q$.
Labelling the ambient columns by the monomials left after stripping all
powers of $g$ makes this inclusion literal zero padding. Earlier pivots
remain valid. The solver stores the new products until an exact check
needs them and then reduces only the outstanding rows. It cancels common
factors before storing a pivot and during reductions with large coefficients.

There is a second reuse rule on the **target**. Order the terms $Y^b e_j$
of a fixed weight first by decreasing exponent of the shift variable,
then increasing exponent of a distinct Euler variable, then position and
exponent vector. Euler elimination expresses a discarded term using earlier
ones. The order is preserved by multiplication by any target monomial.
If an exact reduction is zero, its term maps into the span of earlier terms,
so every multiple in the same position also maps into the earlier span.
This proves the divisibility test even across different residues modulo $h$.
A dependence seen only modulo a prime never enters this list.
[Scalar screen and exact reductions](ae_weighted_ranks.cpp)

### Choosing the projection and certifying the tail

The integral monomial projection and full matrices remain independent
fallbacks. Narrow boundaries can use the integral projection first.
A homogeneous component
$c x_i+H$ with $H$ independent of $x_i$ can supply a monomial after the
bounded source substitution $x_i\mapsto x_i-H/c$. When several choices
are possible, the solver minimizes the sum of the expansion bounds
$\binom{a+t-1}{a}$ over the input monomials, where $a$ is the exponent
of the replaced coordinate and $t$ is the number of substitution terms.
This automorphism preserves
the grading and the contact certificate. Before exact elimination, the kernel
uses Hadamard's inequality to bound minor sizes from the heights of individual
matrix columns. When it carries the nullspace basis into the next weight, it
charges work only for the nonzero change-of-basis entries it multiplies.
[Native quotient calculation](ae_weighted_quotient.cpp)

Let $k$ be the contact order proved by the filtered jets. Since
$\mathfrak m^kM\subset(f)M$, the monomial vectors of ordinary degree less
than $k$ span $M/(f)M$. Their weights are at most
$G=(k-1)\max_i w_i-\min_j d_j$. Let $I$ be generated by just the components
of ordinary order at most $k$. The others belong to $\mathfrak m^{k+1}$.
In $M/IM$ the contact inclusion gives
$\mathfrak m^k(M/IM)=\mathfrak m^{k+1}(M/IM)$. Nakayama gives
$\mathfrak m^k M\subset IM$. Thus for $q>G$,
$N_q=\sum_{\operatorname{ord} f_j\le k} f_j N_{q-d_j}$.
A run of zeros as long as the largest retained degree, ending at or above
$G$, proves by induction that every later piece vanishes. All components
still participate in the actual tangent ranks.
For this method, `contact_order` records $k$ and `last_weight` records the
end of the full $\max_j d_j$ zero window, including zeros inferred by
induction. For Sharland's $\widehat B_7$ the contact order is three. The
degrees $1,2,2$ suffice for propagation, so weights 21 and 22 prove the
remaining zeros through weight 27 and beyond.
The sum of the computed coranks is then the dimension of the completed normal
space, since positive weights give finite pieces and tend to infinity with
ordinary degree. The kernel caches the Jacobian and the pullbacks across
weights. If the bounded rank calculation runs out of work, the graded graph
can still prove a finite or infinite answer. [Weighted rank computation](ae_weighted_ranks.cpp)

## Graded graph elimination

When the source admits positive weights making
each component homogeneous, introduce graph equations $y_j-f_j$ and square-zero
markers $z_j$ with every $z_i z_j=0$. Impose the Jacobian rows
$\sum_j (\partial_i f_j)z_j$. In the resulting ring the marker-degree-one part
is the polynomial Jacobian cokernel. Under lex order $x>y>z$, reduction of
a target vector introduces no source variable. Standard monomials linear
in the markers and divisible by some $x_i$ therefore form a basis of the
normal quotient. Partitioning by the first such $x_i$ gives monomial
colengths, including a proof of infinity when a section has infinite length.
Positive weights identify the completion with the product of the finite
weight pieces, so the finite count or infinite conclusion applies at the origin.
[Graded graph computation](ae_graded.cpp)

## Split quadratic maps

When the earlier methods are inconclusive, [the quadratic module
calculation](ae_quadratic.cpp) can certify finite length for maps
$f=(t,G(t,z))$ from $n$ to $n+1$ variables with $k$ homogeneous quadratic
components in $G$. Output permutation and nonzero rational rescaling are
allowed. Write $A=\mathbb Q[t,Y]$, $B=\mathbb Q[t,z]$, with $Y$ acting
as $G$ and having weight two. Projecting a field $(u,v)$ to $v-G_tu$
eliminates the source fields along $t$. The quotient becomes

$$
B^k/(G_zB^{k-1}+A^k+G_tA^{n+1-k}).
$$

Atlas expands the degree-$d$ products $m_j f^b$ of the source monomials
already selected with target monomials. Exact row reduction after appending
the identity selects new generators and expresses the other monomials in
this basis. A degree needing no new generators proves generation in all
later degrees by multiplication by the source variables. Dependencies give
homogeneous relations. Atlas selects relations independent at a single
specialization over a prime field. This proves independence over the
fraction field of $A$. The relations present $B$ if the generator degrees
minus relation degrees give Hilbert numerator
$H_B/H_A=(1-T)(1+T)^k$. Indeed the cokernel then surjects onto $B$ with
equal dimension in every degree. Atlas lifts each column of $G_t$ and
each column of $G_z$ times each $m_j$ through the same reductions.

The algorithm clears denominators and works modulo distinct primes greater
than $2^{30}$. It splits pieces by any additive grading modulo three found
on the input. In degree $d$ it starts with the generators in that degree and
one copy of each previous quotient piece multiplied by a target variable
of the required weight. It imposes the defining relations at $d$ and
$X_i(X_jb)=X_j(X_ib)$ on lower basis vectors $b$. These identities suffice
because they allow any last factor of a monomial to be chosen, and all
positive-degree multiples of earlier relations already vanish.

For a block of modular rank $r$, Hadamard's inequality bounds the square of
every $(r+1)$-minor by the product of the $r+1$ largest squared row norms in
the original integer presentation at that degree and residue. A monomial
multiple has the same norm as its defining relation. If ranks agree at $s$
primes and this product is below $2^{60s}$, each such minor is zero over
the integers. A nonzero minor would have to be divisible by all $s$ primes.
Full column rank at just one prime proves vanishing of the quotient piece.
Two consecutive zeros from degree two onwards suffice for the tail since
all generator degrees and target weights are at most two.

The method is recorded as `graded_quadratic_module`. In the JSON result,
`graded_dimensions` starts in polynomial degree zero, corresponding to vector
field weight $-2$. The fields `primes_checked` and `squared_minor_bits`
record the prime count and the largest binary length used in the bound.
An unsupported presentation, a disagreement between primes or a work limit
leaves the preceding jet certificate in force.

## Scalar germs and curves

For an isolated scalar germ, the Jacobian algebra
has length $\mu$. The image of $B$ is spanned by $1,[f],\dots,[f]^{e-1}$,
where $e$ is the nilpotence index of $[f]$. Its minimal polynomial is $T^e$,
so these classes are independent and the answer is $\mu-e$. For a primitive
monomial curve with numerical semigroup $S$, there are initially $p\,g(S)$
missing powers across the $p$ target positions. The disjoint source vectors
$t^j df$ eliminate $1+g(S)-\mathrm{type}(S)$ directions. The kernel counts
the gaps and pseudo-Frobenius numbers using the Apéry set. Regular maps, ramified
covers and split unfoldings admit further direct tangent-space calculations.
[Native formulas and their hypotheses](ae_special.cpp)

## Homogeneous surface maps with a finite coordinate projection

Suppose
$f=(x^a,y^b,h(x,y))$ and $h$ is a homogeneous binary form of degree $c$.
The polynomial source $R=\mathbb Q[x,y]$ is free over $S=\mathbb Q[x^a,y^b]$
with basis $x^iy^j$ for $i<a$, $j<b$. At weight $w$ the three positions of
an ambient vector field have polynomial degrees $w+a,w+b,w+c$. In the
first position, divide by $a x^{a-1}$ and carry the quotient times
$-\partial_xh$ into the third position. Use $b y^{b-1}$ and $-\partial_yh$
in the second position. These independent pivots remove precisely the source
vector fields. This leaves a finite-dimensional vector space in each weight.

Target rows are pullbacks of monomials $X^iY^jZ^k$ in each position.
Multiplication by $h$ is an endomorphism of the free $S$-module $R$ of rank
$ab$. Its homogeneous characteristic equation bounds the necessary powers by
$k<ab$. In the third position it suffices to use $k=0$, since
$df\cdot(x,y)^{\mathsf T}=(a x^a,b y^b,c h)^{\mathsf T}$ by Euler's identity.
The remaining third-position rows are distinct coordinate vectors, so remove
their rows and columns before computing rank. Whenever the Jacobian pivot
divides a whole pullback, its contribution to the third position is a
monomial shift of $-h^k\partial_x h$ or $-h^k\partial_y h$. The modular
calculation reuses these products across rows and weights. It reduces entries
as pivots are encountered and skips the zero suffix of each pivot row.
A full-rank minor modulo the prime certifies full rank over $\mathbb Q$,
so modular ranks alone prove the zero pieces of the tail below. Atlas
first tries a high window ending at $abc+\max(a,b)-a-b-c-2$, an estimate
that has no role in the proof. Every weight in it must be proved zero.
An unsuccessful probe leaves the scan through $abc+\max(a,b)$ available.
The solver tries 65521 and can retry unproved ranks with 65519. A search
limit or a modular rank drop cannot prove infinite dimension.

The remaining quotient $N$ is generated over $S$ by the residue monomials in
each position. Their maximum weight is $W=a+b-2-\min(a,b,c)$. For $w>W$,
$N_w=x^aN_{w-a}+y^bN_{w-b}$. Consequently $\max(a,b)$ consecutive zero
pieces ending at or above $W$ prove that every higher piece vanishes. The
reported dimension follows from the surface formula below, with the exact
sum through a proved tail available as a fallback. The field `last_weight`
records the end of the proved window. The positive grading gives
the same finite dimension for the completed germ at the origin. Three
powers of distinct rational linear forms can also be put into the coordinate
projection by a linear source change and independent target rescalings.
[Native rank computation](ae_graded_surface.cpp) · [Independent rational reference](../tests/test_ae_coprime_reference.py)

### Support over a finite projection

For a positively graded binary map, the [projection solver](ae_projection.cpp)
tries parameter pairs $g_a,g_b$ of degrees $d_a,d_b$. It echelonizes their
monomial multiples with a transformation block. If all layers in a window
of length $\max(w_1,w_2)$ above $d_a+d_b-w_1-w_2$ vanish in the closed
fibre, every later one vanishes by induction. The pair is a regular
sequence. The standard monomials lift to a free basis over
$S=\mathbb Q[g_a,g_b]$ of rank $d_a d_b/(w_1w_2)$, also checked directly.
The recorded reductions express all products in that basis. The solver
can also use the resulting contact bound for a weighted tail test.

The presentation over $S$ takes the Jacobian on the free basis and the
powers of the remaining components in each position. Cayley–Hamilton
bounds each extra exponent by the free rank minus one. On each chart
$g_a=1$ or $g_b=1$ the entries belong to $\mathbb Q[t]$. Euclidean row
operations test surjectivity over that ring. A nonunit pivot ideal gives a
geometric point of support away from the origin. Its weighted orbit proves
infinite length. Every nonzero orbit meets a chart, so surjectivity on
both proves finite length. Resource limits leave graph elimination available.

### Length of a finite weighted surface germ

Only after a proof of finiteness for $n=2,p=3$, use Mond's equality and
[the dimension-two image Milnor formula](https://arxiv.org/pdf/1810.09002#page=9).
Extending the rational coefficients to $\mathbb C$ preserves the finite
ranks. Set $s=w_1+w_2$, $P=w_1w_2$, $u=d_1d_2d_3/P$,
$c_1=\sum d_i-s$ and $c_2=\sum_{i<j}d_id_j-sc_1-P$. Then

$$
\dim N=\frac{3s(c_1-u)+u^2-c_1^2-c_2}{6P}.
$$

The evaluation is rational and must yield a nonnegative integer. The two
maps $(x^2,y^4,(x+y)^3)$ and $(x^2,y^4,(x+y)^3+2xy^2)$ illustrate the
need for a separate certificate. The first has infinite length and the
second has length 69.

## Filtered projection for mixed-degree surface germs

For a plane-to-space map put $R=\mathbb Q[[x,y]]$ and $A=f^*\mathbb Q[[Y_1,Y_2,Y_3]]$.
The extended tangent quotient is $N=R^3/(df R^2 + A^3)$. The
[filtered projection](ae_filtered_surface.cpp) works with the actual coefficients of
all three components. Its hypotheses are rank and divisibility tests on the input.
It runs as a fallback after the general jet tests. A successful result has method
`filtered_projection_ranks`.

For each row of $df$, take the homogeneous common divisor $D_j$ of its two
partials, allowing $D_j=1$. Compute it by taking the gcd of one nonzero lowest
form and the two full partials. It divides $f_j$ by Euler's identity in each
ordinary degree, and the solver checks all three divisions. Reducing the $j$th
slot modulo $D_j$ kills the source fields and leaves an independent quotient
$R/(D_jR+A)$ of vector spaces. The kernel of this projection consists of
vectors divisible by $D_j$ in each position, modulo the original relations
that lie there. Divide these slots by $D_j$ to obtain a new Jacobian matrix
$J$ with rows $df_j/D_j$.

**Length on a divisor.** For $m=\deg D_j>0$, write $u,v$ for the other two
target components, of orders $a,b$. If the lowest form of $u$ is coprime to
$D_j$, then $R/D_jR$ is free of rank $r=ma$ over $\mathbb Q[[u]]$. A homogeneous
basis of the complete intersection $(D_j,\operatorname{in}u)$ lifts to a
filtered free basis. Its degrees have sum $r(m+a-2)/2$, by the Hilbert series.
To test the powers $1,v,\ldots,v^{r-1}$, group their lowest forms by degree
modulo $a$ and shift each group to one weight by powers of $\operatorname{in}u$.
Independent residues modulo $D_j$ over a prime field certify independence
over the rationals. A nonsingular leading determinant gives the index of the
power basis by its $u$-valuation,
$$
L_j = \frac{r\,\big(b(r-1)-m-a+2\big)}{2a}.
$$
Indeed the determinant's weighted order is the sum of the column degrees
minus the sum of the free basis degrees. Each power of $u$ has weight $a$.
Cayley–Hamilton and Weierstrass division show that the restriction kernel in
the target is generated by $Y_j$ and the characteristic polynomial $P(u,v)$
of multiplication by $v$. The determinant of every $k$-row principal minor
has weight at least $kb$ in the filtered basis, so $P(u,v)$ has order at
least $rb$ after substitution. These facts apply in the completed ring.

**Scalar quotient.** Let $\Delta_j$ be the signed maximal minors of $J$, and
$I=(\Delta_1,\Delta_2,\Delta_3)R$. Multiplication by these minors sends the
remaining target fields to an $A$-submodule $T\subset I$. Each trivial divisor
contributes the generator $\Delta_j$. Each positive-degree divisor contributes
$(f_j/D_j)\Delta_j$ and $(P/D_j)\Delta_j$. The latter has order at least
$rb-m+\operatorname{ord}\Delta_j$ and can be omitted once that entire degree
and all later degrees are proved to vanish. A zero minor contributes nothing.
A finite length for $R/T$ forces $I$ to have finite colength. Hilbert–Burch
(or a unit minor) then identifies $\operatorname{coker}J$ with $I$. Hence
$$
\dim N=\sum_j L_j + \dim(R/T)-\dim(R/I).
$$
For the last term one may use the initial matrix of $J$ if its minors generate
a finite-colength ideal. Its two homogeneous columns generate the relations
on the initial minors and both relations lift to the full columns, so the
graded ideal has the same Hilbert series. With $t_i=\operatorname{ord}f_i-1-
\deg D_i$ and $t=\sum_i t_i$, its colength is
$(2t^2-\sum_i(t-t_i)^2)/2$. The alternatives are a unit minor or a certified
ordinary ideal jet.

**Filtered ranks.** Subtract polynomial target multiples of other generators
when their leading coefficients give an exact cancellation over $\mathbb Q$.
Carry out each subtraction on full polynomials. For trivial divisors one
can also split one slot over the other two target coordinates and replace
its multiples containing $f_j$ using the Euler sum. In degree $q$ form all
allowed target products of the leading forms and the reduced generators.
Full row rank proves that no linear combination of rows starting there can
cancel to a higher degree. Full column rank proves that the entire layer
vanishes. After encountering a row dependence the solver requires every
subsequent checked layer to have full column rank. This prevents a delayed
relation from changing a reported dimension.

Choose two target initial forms giving a regular sequence of degrees $a,b$.
Above $a+b-2$ the source is generated from earlier layers by these two
multipliers. Thus $\max(a,b)$ consecutive full layers ending at or above
that bound propagate to every higher degree. Successive elimination lifts
the vanishing to formal series since the two positive orders give a finite
projection and its submodules are complete. All deferred characteristic
relations must start inside this proved tail. Work limits, rank defects and
unproved tails leave the existing solver's lower bound available.

For $(x^5,y^6,(x+y)^{11}+(x+y)^{13})$ the recovered divisors are $x^4,y^5$
and $(x+y)^{10}$. Their contributions are 490, 640 and 1,405. The divided
Jacobian has a unit minor. The scalar calculation gives 6,318, with full
layers from 203 through 208 and every deferred relation of order at least
260. This yields **8,853**. For a different example, the three square-free
initial forms of $(x^4+2xy^3+3y^4,\,x^5+xy^4-2y^5,\,x^7+y^7+3x^6y+x^9)$
give three trivial divisors and a proper ideal of minors. The same algorithm
returns **1,619**. The [four-input comparison](../benchmarks/ae-filtered-surfaces.json)
contains individual kernel and CLI times. To reproduce it with a saved build
of `43c076d` in `$BASE`, run the following command from the repository root.

```sh
python3 benchmarks/ae_production.py atlas --baseline "$BASE" --cpu 5 --trials 5 --cases mixed-5-6 mixed-5-6-shear mixed-three-components mixed-square-free --output /tmp/ae-filtered-surfaces.json
```

## Multiplicity-two maps into a hypersurface

For $f=(u,v^2,h(u,v))$ set
$s=v^2$, $A=\mathbb Q[[u,s]]$ and $R=A\oplus vA$. The even part of $h$ can
be removed by a target coordinate change. Writing its odd part as $vP(u,s)$,
the target subalgebra is $A\oplus vP A$. Each target position therefore
contributes $v(A/P)$ before quotienting by source fields. Odd multiples of
$\partial_{u_i}f$ and even multiples of $\partial_vf$ eliminate the first
$n$ positions. The complementary multiples give the ideal
$(P,\partial_{u_1}P,\dots,\partial_{u_{n-1}}P,s\partial_sP)$ in the last
position. Atlas computes its local colength. For $h=v^3+u^k v$ this gives
$k-1$, including exponents beyond 64 bits. [Native reduction](ae_special.cpp)
