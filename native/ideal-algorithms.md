# Polynomial, ideal and quotient algorithms

How do ideal computations change when we impose equations on the coordinates? In a polynomial ring over $\mathbb Q$, a Gröbner basis gives a test for membership in an ideal. In a quotient ring we can use the same test once we include the equations of the ring among the ideal generators. This chapter follows that idea through elimination, arithmetic in a quotient, localization and decomposition. [Polynomial and ideal examples](../docs/tutorial/polynomials-and-ideals.md) · [Quotient algebra examples](../docs/tutorial/quotient-rings.md)

<a id="3-operations-on-ideals"></a>

## Operations on ideals

Many operations reduce to one membership test or one elimination. In the table $t$ is a fresh variable, eliminated before the original coordinates. The references give proofs of the formulas. [Bibliography](KERNEL.md#references)

| Operation | Method | Reference |
|---|---|---|
| $f\in I$ | normal form by a Gröbner basis is zero | [BW, §5.2] |
| $f\in\sqrt I$ | $1\in I+(tf-1)$ in $\mathbf Q[t,x]$ | [CLO, Ch. 4 §2] |
| $I\cap\mathbf Q[x]$ for $I\subset\mathbf Q[t,x]$ | the elements without $t$ of a Gröbner basis for an elimination order; they form the reduced basis of the intersection when the basis is reduced | [CLO, Ch. 3 §1] |
| $I:f^\infty$ | $(I+(tf-1))\cap\mathbf Q[x]$ | [CLO, Ch. 4 §4] |
| $A\cap B$ | $(tA+(1-t)B)\cap\mathbf Q[x]$ | [CLO, Ch. 4 §3] |
| $I:(g)$ for $g\ne0$ | divide generators of $I\cap(g)$ by $g$ | [CLO, Ch. 4 §4] |
| $I:(g_1,\dots,g_r)$ | $\bigcap_j I:(g_j)$ | [CLO, Ch. 4 §4] |

The resolution kernel uses this saturation formula to get a reduced lexicographic basis of $I:f^\infty$. It first eliminates $t$ using a graded order on the original coordinates, then computes the lexicographic basis of the resulting ideal. Uniqueness of the reduced basis gives the same answer as direct lexicographic elimination.

Over a number field $K=\mathbf Q[\theta]/(m)$ the chart kernel saturates $I+(m)$ in $\mathbf Q[x,\theta]$, with $\theta$ the last coordinate. Since $\mathbf Q[x,\theta]/(m)\cong K[x]$ and saturation commutes with this quotient, the reduced lexicographic basis contains $m$ and the remaining rows are the answer over $K$. When the ring with $t$ and $\theta$ and every exponent fit the packed representation, the kernel uses the graded elimination above. Otherwise it eliminates $t$ directly in a lexicographic order with unbounded exponents. Both routes return the same rows. [Chart saturation](graph_wide.cpp) · [Packed saturation](ideal.cpp)

For $g\ne 0$, the division in the formula for $I:(g)$ is exact because every element of $I\cap(g)$ is a multiple of $g$. For $g=0$ the defining condition $ag\in I$ holds for every $a$, so $I:(0)$ is the whole ring.

For a principal monomial divisor $d$, Atlas first attempts exact division of the input generators by $d$. If they all divide, $I=dJ$ and cancellation in the polynomial ring gives $I:(d)=J$. A single reduced basis computation on the quotients gives the result in the requested order. A nonzero remainder sends the original generators through the intersection calculation above. The coefficient of $d$ may be any nonzero rational.

<a id="saturation-of-zero-dimensional-ideals"></a>

### Saturation of zero-dimensional ideals

When $A=R/I$ is finite-dimensional, saturation is linear algebra in $A$, and Atlas avoids the auxiliary variable. Every native saturation (the kernel's `saturate` and `saturate_grevlex`, frame bases, centre closures, and the public `saturation` operation in the packed range, whose execution record then shows a `finite_saturation` stage) computes the reduced grevlex basis $G$ of $I$ first when $I$ has at least as many generators as variables. A zero-dimensional ideal of $\mathbb Q[x_1,\dots,x_n]$ has height $n$ and so needs $n$ generators. When every variable has a pure power among the heads of $G$, the standard monomials $B$ form a basis of $A$; let $D=|B|$. The answer is the same reduced basis as before, since a reduced basis is unique. [Native algorithm](finite_saturation.cpp)

Multiplication by $u$ is an $A$-linear map $M_u$ of $A$. Let $N$ be the first index with $\operatorname{rank}M_u^N=\operatorname{rank}M_u^{N+1}$; the kernels and images of the powers of $M_u$ stop changing there. Fitting's lemma for one endomorphism of a finite-dimensional space gives $A=A_0\oplus A_1$ with $A_0=\ker M_u^N$ and $A_1=\operatorname{im}M_u^N$, $u$ nilpotent on $A_0$ and bijective on $A_1$. Since $M_u$ commutes with every multiplication, both summands are ideals of $A$, and $A\cong A_0\times A_1$ as rings. A residue is killed by a power of $u$ exactly when it lies in $A_0$, so $S=I:u^\infty$ satisfies $S/I=A_0$. The ideal $T=I+(u^N)$ satisfies $T/I=u^NA=A_1$.

The heads of $G$ are border monomials $x_jb$ with $b\in B$; the normal form of such a head is its negated tail. Every other border monomial is $x_j$ times a smaller border monomial, as in FGLM, so its normal form is the product of $x_j$ with an earlier one. The entries of the multiplication matrices are therefore polynomials in the coefficients of the monic basis. For a prime $p$ that divides no head of the primitive basis, the same recursion with residues modulo $p$ produces the reductions of these matrices. Horner's rule in one variable after another gives the normal form of $u$, and the columns $u\cdot x_jb=x_j(u\cdot b)$ give $M_u$. Modulo $p$, the reduced echelon forms of $\ker M_u^N$ and $\operatorname{im}M_u^N$, with the monomials in decreasing order, give the extra leading monomials of $S$ and $T$ and the normal forms of their minimal generators. A prime can only lower a rank or move a pivot to a later column, so a prime that shows a larger rank or earlier pivots replaces the reference structure. Chinese remaindering and rational reconstruction over 62-bit primes, checked against one further prime, give candidate reduced bases $F$ of $S$ and $F_T$ of $T$.

If $M_u$ is nonsingular modulo $p$ (or $M_u^N$ is, at a later prime), its determinant is nonzero over $\mathbb Q$, $u$ is a unit of $A$ and $S=I$. If $M_u^N$ vanishes modulo $p$, Atlas reduces $u^N$ by $G$; a zero remainder proves $S=R$. Otherwise Atlas proves $(F)=S$ with three checks:

1. $F_T$ is a Gröbner basis by Buchberger's criterion, and the generators of $I$ and $u^N$ reduce to zero by it. Let $T'=(F_T)$ and $k=\dim R/T'$.
2. $F$ is a Gröbner basis, the generators of $I$ reduce to zero by it, and $\dim R/(F)+k=D$.
3. The multiplication matrix of $u$ on $R/(F)$ is nonsingular modulo a prime $q$ that divides no head of $F$.

*Proof.* From (1), $I+(u^N)\subseteq T'$, so $k\le\dim A/u^NA=\dim A_0/u^NA_0\le\dim A_0$. From (2), $X=(F)/I$ is an ideal of $A_0\times A_1$, hence $X=X_0\times X_1$ with $X_i$ an ideal of $A_i$. The multiplication matrix of $u$ on $R/(F)$ has entries that are polynomials in the coefficients of the monic Gröbner basis $F$, and (3) computes its reduction modulo $q$. Its determinant is therefore nonzero over $\mathbb Q$, and $u$ is a unit of $A/X=A_0/X_0\times A_1/X_1$. On $A_0/X_0$ the unit $u$ is nilpotent, so $A_0/X_0=0$, $X\supseteq A_0\times 0=S/I$ and $(F)\supseteq S$. Consequently $\dim R/(F)\le\dim R/S=D-\dim A_0\le D-k=\dim R/(F)$. The colengths agree, so $(F)=S$. The basis returned is the reduced basis that Buchberger's check leaves behind. $\square$

The proof does not use the modular ranks: an unlucky prime or a premature reconstruction can only make a check fail. Ideals that are not zero-dimensional, quotients with more than 768 standard monomials, and failed checks use the elimination formula above. The grevlex bases of the last few zero-dimensional ideals are kept per thread, because one resolution step saturates the same ideal by many functions. [Timing comparison with Singular](../benchmarks/finite_saturation_singular.py)

### Elimination and the result ring

Elimination preserves the relative order of surviving variables. Eliminating every variable gives an ideal of $\mathbb Q$. The zero ideal of the scalar ring has dimension 0 and the unit ideal has dimension −1 in Atlas's empty-variety convention.

For a lex result, Atlas moves all variables to eliminate ahead of the surviving variables and computes one lex basis. For a grevlex result it removes one variable per basis, comparing its exponent first and using grevlex on the rest. Intersection and saturation each remove one auxiliary variable. An intersection is returned by a lex basis, or by a grevlex basis for a caller that takes the ideal and not the basis, as the union of the parts of a blowup centre does. In a quotient by several generators, the execution record identifies each principal quotient and each subsequent intersection. For dimension, the kernel computes a grevlex basis once and applies the coordinate-cover search to its leading supports.

The execution record attributes modular trace screening and prime replays to the basis stage that requested them. Polynomial division, contraction to the surviving ring, and the dimension search run on the CPU. The physical-device regression in [the ideal operation tests](../tests/test_ideal_operations.py) exercises all five operations with Katsura-6 and an independent variable.

### Arithmetic in declared quotient rings

For $A=\mathbb Q[x_1,\ldots,x_n]/I$, the native kernel computes the reduced global Gröbner basis of $I$ in the declared order. Each residue class has a unique representative supported on monomials outside the leading ideal. Reduction after arithmetic gives that representative. For powers, reducing the intermediate products keeps nilpotents and algebraic relations available at every step. The unit ideal gives the zero ring, including $1=0$. [Quotient kernel](quotient_ring.cpp)

For an ideal $J=(\bar g_1,\ldots,\bar g_r)$ in $A$, a residue class $\bar f$ belongs to $J$ exactly when $f$ belongs to $I+(g_1,\ldots,g_r)$ in the polynomial ring. Atlas reduces $f$ against a basis of this inverse image. To compare two ideals of $A$, test each generator of either ideal for membership in the other. For instance, in $\mathbb Q[x,y]/(y^2)$ the ideals generated by $x$ and by $x(1+y)$ agree because $1+y$ has inverse $1-y$. In $\mathbb Q[x,y]$ they are distinct, as evaluation at $y=-1$ shows. [Run both membership tests](../docs/tutorial/quotient-rings.md#compare-ideals-before-and-after-quotienting) · [Quotient ideal implementation](quotient_ideal.cpp)

To invert $a$ in general, introduce $t$ and compute a lexicographic basis for $(I,ta-1)$ with $t$ first. If $a$ is a unit, this ideal contains $t-b(x)$ and its contraction is $I$. The kernel reduces a candidate $b$ in the declared order and checks $ab=1$ there. Checking the product in the original quotient rules out a candidate that works only on the components where $a$ is invertible. A univariate Bézout identity or division of a defining relation by $a$ with a nonzero scalar remainder gives an inverse directly when applicable. On small tensor products of univariate binomial quotients, solving the multiplication matrix against the vector of $1$ also decides invertibility. The kernel also uses direct inversion for rational units, suitable binomial relations, and nilpotent perturbations of units. [Univariate arithmetic](quotient_inverse.cpp) · [FLINT extended GCD](https://flintlib.org/doc/fmpq_poly.html#greatest-common-divisor)

### Ordinary and symbolic powers of rational ideals

The ordinary power $I^n$ is generated by all unordered products of $n$ generators, including repeated factors. Atlas returns the reduced Gröbner basis in the input order. For a radical ideal the symbolic power is $I^{(n)}=\bigcap_{P\in\operatorname{Min}(R/I)} (P^n R_P\cap R)$. The unit ideal has an empty family of minimal primes and gives the unit ideal for every exponent. Exponent zero gives the unit ideal for every admissible input. [User examples](../docs/tutorial/polynomials-and-ideals.md#compare-ordinary-and-symbolic-powers) · [Symbolic-power definitions](https://macaulay2.com/doc/Macaulay2/share/doc/Macaulay2/SymbolicPowers/html/index.html)

For monomial generators, divisibility removes redundant rows before the squarefreeness test. The remaining generators define a radical ideal exactly when all their exponents are at most one. Each minimal prime is generated by coordinates with support $S$. Its $n$th power consists of all $x^e$ with $\sum_{i\in S} e_i\ge n$. The kernel intersects these conditions successively. For a generator with a positive deficit, distributing the deficit among the coordinates in $S$ enumerates all its minimal multiples satisfying the new condition. A divisibility pass retains the minimal generators of the intersection. [Monomial powers](ideal_powers_monomial.cpp)

For general radical ideals, the kernel can use the equality of symbolic and ordinary powers for radical complete intersections and for finite reduced algebras. For other prime components $P$, a Jacobian minor of size $\operatorname{ht}(P)$ that is nonzero modulo $P$ selects a dense smooth open subset. Along this open subset $P$ defines a regular immersion. The successive quotients $P^i/P^{i+1}$ there are locally free over $R/P$, so $P^n$ has only the associated prime $P$ on that open subset. Saturating $P^n$ by the minor contracts this primary ideal to the polynomial ring. Intersecting the resulting ideals gives the symbolic power, including when the components have different dimensions. [Native algorithm](ideal_powers.cpp)

Some radical ideals factor as $I=hK$, where $h$ is squarefree, $K$ is radical, $h$ avoids the minimal primes of $K$, and the generators of $K$ have no further common factor. Then $I=(h)\cap K$ and $I^{(n)}=h^nK^{(n)}$. The native computation checks regularity of $h$ by saturation and verifies radicality of both factors. This avoids decomposing a large power of a union with a hypersurface component. [Common-factor computation](ideal_powers_content.cpp)

### Localization at a prime over the rationals

For a polynomial ring $R$ over $\mathbb Q$, the native operation first verifies that $P$ is a proper prime. A reduced lex basis can present a polynomial ring by eliminating coordinates, possibly with one irreducible hypersurface relation in the remaining coordinates. For other primes the kernel checks that the primary decomposition has a single component equal to its radical. The zero prime is allowed. [Public operations and examples](../docs/tutorial/quotient-rings.md#localize-at-a-prime)

The contraction $J=IR_P\cap R$ represents the extended ideal uniquely. Write $I=\bigcap_i Q_i$ with $Q_i$ primary. If $\sqrt{Q_i}\subseteq P$, every $s\notin P$ is a nonzerodivisor on $R/Q_i$, so that component contracts to $Q_i$. Otherwise some element of $\sqrt{Q_i}$ becomes a unit and the component extends to the whole ring. Intersecting the surviving components gives $J$, including any surviving embedded components. Given $s\notin P$, the fraction $f/s$ lies in $IR_P$ exactly when $f\in J$, and it is a unit of $R_P$ exactly when $f\notin P$. Both tests use exact membership over $\mathbb Q$. Binomial reductions batch repeated powers, and a certified cyclotomic relation $\Phi_m(x_i)=0$ allows reducing exponents of $x_i$ modulo $m$. [Native kernel](localization.cpp) · [Sparse membership](localization_membership.cpp)

At a height-one prime $(p)$, the contraction of a nonzero ideal is generated by $p$ raised to the minimum $p$-adic valuation of its generators. For sparse inputs with wide exponents the kernel can compute the valuation without expanding a quotient. Choose $x_j$ on which the irreducible nonmonomial $p$ depends. The derivation $x_j\partial/\partial x_j$ lowers a positive $p$-adic valuation by one because $p$ divides neither $x_j$ nor its partial derivative. For a monomial ideal the kernel removes powers of the variables outside $P$ and keeps the minimal resulting monomials. In an Artinian quotient with $I\subseteq P$, the descending chain of ideals $I+P^m$ stabilizes. Its stable value is $P$-primary, and Nakayama's lemma identifies its extension with $IR_P$. Other shortcuts cancel factors outside $P$ or isolate common factors. If $I=hK$ and $v$ is the product of the irreducible powers of $h$ lying in $P$, then $J=v(KR_P\cap R)$ because each denominator outside $P$ is coprime to $v$. [Contraction shortcuts](localization_special.cpp)

### Normalization of affine algebras over the rationals

Atlas takes an affine quotient $A=\mathbb Q[x]/I$. For each minimal prime $P$ of $I$ it computes the integral closure of $\mathbb Q[x]/P$ in its own fraction field. Their product is the normalization of the reduction of $A$. Each output component includes its relations, the images of the original coordinates, and a fraction on that component for every target generator. The source prime identifies the field in which a denominator must be nonzero. [Public operations and example](../docs/tutorial/quotient-rings.md#normalize-the-cusp)

For a domain, the Jacobian criterion detects regularity. A complete intersection is Cohen–Macaulay, so regularity in codimension one suffices for normality. In the general case, take the radical $J$ of the Jacobian test ideal and choose $0\ne g\in J$. Multiplication identifies $\mathrm{End}_A(J)$ with $(gJ:_A J)/g$ inside $\mathrm{Frac}(A)$. If its numerators all belong to $gA$, the Grauert–Remmert criterion proves normality. Otherwise the kernel adjoins one integral fraction $a/g$. Saturating the old relations and $gT-a$ by $g$ gives exactly the kernel of the fraction map. The inverse image of the original test locus contains the new nonnormal locus, so the kernel can repeat the test there. Each strict enlargement is an $A$-submodule of the finite normalization, which proves termination. [Native algorithm](normalization.cpp) · [Greuel, Laplagne and Seelisch, *Normalization of Rings*](https://arxiv.org/abs/0904.3561)

A positive rank-one monomial curve normalizes to a polynomial ring in one parameter. The primitive exponent vector gives the original coordinate images and Bézout coefficients recover the parameter as a fraction. For a cyclic hypersurface $W^m=F$ over a polynomial ring $S$, write $F=c\prod p_i^{e_i}$. The normalized $S$-module has basis $W^j/\prod p_i^{\lfloor je_i/m\rfloor}$ for $0\le j<m$. After adjoining roots of unity, projection onto each character preserves integrality. In a single character, integrality is equivalent to the $m$th power belonging to $S$, which gives precisely those denominators. Multiplying the basis elements gives defining relations. These calculations also apply after explicit invertible coordinate changes. [Specialized computations](normalization_special.cpp)

For a hypersurface $aY^m+\sum_i c_iY^{m-i}=0$, suppose a polynomial $d$ in the other coordinates satisfies $d^i\mid c_i$ for every $i$. When $a=1$, the fraction $Y/d$ satisfies a monic equation and $Y$ can be recovered by multiplication by $d$. For polynomial $a$, the fraction $V=aY/d$ satisfies $V^m+\sum_i(a^{i-1}c_i/d^i)V^{m-i}=0$. The kernel retains $Y$ and adjoins $V$ using its saturated graph. These are finite birational steps. The full normality test still runs on the resulting algebra. [Hypersurface implementation](normalization_content.cpp)

The comparison tests work inside each component’s actual fraction field. They match the minimal prime and the graph of the maps, then check both inclusions between the algebra generated by Atlas’s fractions and Singular’s normalized fractional module. This allows different numbers of variables and different presentations of the same closure. [Singular verification and timing code](../benchmarks/normalization.py)

### Primary decomposition over the rationals

`primary_decomposition(I)` returns an irredundant intersection $I=\bigcap_i Q_i$ together with the distinct primes $P_i=\sqrt{Q_i}$. All ideals are represented in the input coordinate ring over $\mathbb Q$. For a principal ideal, factoring the generator gives the pairs $((f_i^{e_i}),(f_i))$. For a monomial ideal, the maximal boxes of standard monomials give its irreducible components. Intersecting those with the same coordinate prime gives its primary components. A generator of the form $x_j-h$ allows substitution into the ring on the remaining variables and lifting each component by taking its inverse image. When the only equation involving $x_j$ is $(x_j-h)^e$, adjoining the nilpotent variable $t=x_j-h$ modulo $t^e$ preserves primaryness and retains the multiplicity in each lifted component. [Public examples](../docs/tutorial/polynomials-and-ideals.md#reconstruct-an-ideal-from-its-primary-components)

Two product rules avoid expanding a large lexicographic basis. If the generators share a factor $h$ and $h$ avoids every associated prime of their quotient ideal $J$, then $(h)\cap J=hJ$. The components of $(h)$ and $J$ give the decomposition. If a generator is a product of pairwise comaximal powers, the Chinese remainder theorem splits the computation into one quotient per power. Gröbner unit-ideal tests certify comaximality. Factors of the complementary product are units on that branch and can be cancelled from its other generators. [Special decompositions](primary_special.cpp)

For general ideals, Atlas follows the strategy of Gianni, Trager and Zacharias. Choose a maximal independent set of coordinates $U$ and compute a lexicographic Gröbner basis with the remaining coordinates first. Over the field $\mathbb Q(U)$ the quotient is finite-dimensional. When a single coordinate generates this algebra, the powers of the irreducible factors of its minimal polynomial give the primary components. Otherwise Atlas first finds a linear form separating the geometric points of the reduced quotient. Saturation by the product of the other factors isolates each component of the original finite algebra, including its nilpotents. [Gianni, Trager and Zacharias, *Gröbner bases and primary decomposition of polynomial ideals* (1988)](https://doi.org/10.1016/S0747-7171(88)80040-3) · [Native algorithm](primary_decomposition.cpp)

To contract back to $\mathbb Q[x]$, the kernel chooses one row per minimal leading monomial over the parameter field and saturates by the square-free product $h$ of their nonconstant leading coefficients. It finds a power $h^m$ satisfying $h^m(I:h^\infty)\subseteq I$. This yields the exact splitting $I=(I:h^\infty)\cap(I+(h^m))$. Recursion on the second ideal recovers components on the exceptional locus. When the input has as many generators as its height, it is a complete intersection and all associated primes have the same dimension. The kernel then discards exceptional branches whose entire support has smaller dimension. Intersections merge equal associated primes and containment tests remove redundant components. The comparison tests check the reconstructed intersection, primaryness, the reported radicals and irredundancy with Singular. [Singular tests](../tests/test_primary_decomposition_singular.py)

The kernel operation `minimal_primes` returns the minimal primes alone, which is what the components of a locus need. No primary component is built. In place of the splitting $I=(I:h^\infty)\cap(I+(h^m))$ it uses $V(I)=V(I:h^\infty)\cup V(I+(h))$, and $V(I+(h))$ is the union of the $V(I+(q))$ over the irreducible factors $q$ of $h$, so no power of $h$ and no multiplicity of its factors is needed. In the same way any factorization $f_1\cdots f_r$ of an element of $I$ splits $V(I)$ into the $V(I+(f_i))$ without a test of comaximality. The elements of the lexicographic basis free of the first coordinate supply such elements, and their factors separate the components by their images, which matters because the basis of a union of components can have far larger coefficients than the bases of the components. Every minimal prime of $I$ is minimal over one of the pieces and every prime found contains $I$, so the minimal elements of the primes found are the minimal primes of $I$. The saturation $I:h^\infty$ is taken by the distinct irreducible factors of $h$ one at a time, the monomial ones together first and the others in order of their number of terms, each through one elimination order: saturating by a high power of $h$ at once can be far harder than these steps together. The canonical blowups call it for the components of a centre and for the curve germs of the [locus of maximal order](resolution-algorithms.md#the-locus-of-maximal-order-near-the-fibre). [Native algorithm](primary_decomposition.cpp) · [Tests](../tests/test_minimal_primes.py)

### Radicals of polynomial ideals over the rationals

The radical operation returns the reduced Gröbner basis of $\sqrt I$ in the requested order. Atlas begins by replacing each generator with its squarefree part, which leaves the radical unchanged. For a principal ideal this already gives the answer. For a monomial ideal the operation keeps only the support of each generator. More generally, a squarefree leading ideal certifies that the current ideal is radical. Indeed, if a nonzero normal form had a power in the ideal, the corresponding power of its leading monomial would lie in the squarefree leading ideal. The leading monomial itself would then lie there, contradicting the defining property of a normal form.

For the general case, choose a maximal set of coordinates $U$ satisfying $I\cap\mathbb Q[U]=0$. Each remaining coordinate $x$ satisfies a nonzero relation $p_x(U,x)\in I$, obtained by lexicographic elimination. Let $J$ be the ideal obtained by adjoining the squarefree parts of these relations. Each added polynomial has a power in $I$, so $\sqrt J=\sqrt I$. Over the rational function field $K=\mathbb Q(U)$ the relation for each $x$ is separable after removing repeated factors. The quotient over $K$ is therefore reduced by Seidenberg’s criterion. [Seidenberg’s criterion, Proposition 4](https://www.math.cit.tum.de/fileadmin/w00ccg/algebra/people/kemper/kem.radical.pdf)

In a lex Gröbner basis of $J$ with the dependent variables first, let $h$ be the squarefree part of the product of the leading coefficients viewed in $\mathbb Q[U]$. Inverting $h$ makes every such coefficient a unit. Gröbner division over $K$ uses only those coefficients as denominators, so contraction of the ideal over $K$ gives $J:h^\infty$. This contraction is radical. The identity $\sqrt J=(J:h^\infty)\cap\sqrt{J+(h)}$ also recovers components lying over $h=0$. For nonconstant $h$, adjoining it strictly enlarges $J$ because $J\cap\mathbb Q[U]=0$. The ascending chain condition guarantees termination. If $h$ is constant the contraction already gives the answer. [Implementation](primary_decomposition.cpp) · [Independent Singular comparisons](../tests/test_ideal_radical.py)

### Polynomial resultants over the rationals

Choose one variable $t$ and take the remaining coordinates as coefficients. Atlas returns the Sylvester resultant in input order, including its rational content. For $m=\deg_t f$ and $n=\deg_t g$, interchanging two nonzero inputs multiplies the result by $(-1)^{mn}$. Removing $t$ from the recorded ring preserves the order of its other coordinates. [Public examples and boundary conventions](../docs/tutorial/polynomials-and-ideals.md)

For a linear input $at+b$ and $g=\sum_j c_j t^j$, the kernel computes $\sum_j c_j(-b)^j a^{n-j}$ over the occupied powers. For $ct^m$, multiplicativity gives $c^n g(0)^m$. These formulas retain polynomial leading coefficients and allow sparse exponents larger than a machine word. The general calculation uses FLINT's exact multivariate resultant over the rationals. [Kernel and Singular comparisons](../tests/test_polynomial_resultant.py)

### Absolute factorization of a rational polynomial

For a binomial, Atlas removes the common monomial and splits the remaining
two terms using the primitive exponent difference and exact algebraic roots.
For other inputs Atlas first factors $f$ over $\mathbb Q$. For a rational irreducible factor
$h$, its monic absolute factors form one Galois orbit. In particular all
have the same degree in any chosen coordinate $x_j$, and their number
divides every positive coordinate degree of $h$. For a univariate factor,
the linear factors follow directly from its exact algebraic roots.
[Native absolute factorization](absolute_factorization.cpp)

For the general case, choose a coordinate of positive degree and specialize
the remaining coordinates to integers. Retain a specialization preserving
that degree and having only simple roots. Such specializations exist in
characteristic zero, since $h$ is primitive and separable over the rational
function field in the remaining variables. Every absolute factor has
positive degree in the chosen coordinate and retains its full degree on
this line. Thus a root $\alpha$ of the specialized polynomial lies on exactly
one absolute component. Every Galois automorphism fixing $\alpha$ fixes that
component and its monic equation. Factoring $h$ over $\mathbb Q(\alpha)$
therefore produces the absolute factor through that point. Substituting the
conjugates of $\alpha$ and removing duplicates recovers the entire orbit.
[Number-field factorization](field_factorization.cpp)

The result uses one marked primitive element for the common field of all
coefficients. All factors are made monic in the requested order, so the unit
is the original leading coefficient. The multiplicity of each conjugate
comes from its rational factor. Before returning the result, Atlas multiplies
the factors and unit modulo the primitive element's minimal polynomial and
checks equality with the original input. The number of individual factors and the
degree of their common field can both grow with the input.
[Coefficient field](common_field.cpp) · [Worked example](../docs/tutorial/polynomials-and-ideals.md#factor-over-the-algebraic-closure)

### Monic polynomial GCD over the rationals

For two polynomials $a,b$ in the same ordered ring, `gcd(a,b)` returns the greatest common divisor with leading coefficient one. The result is independent of order up to a nonzero rational scalar. For example, a common factor $2x+3y^2$ becomes $x+\tfrac32y^2$ in lex order with $x>y$, and $\tfrac23x+y^2$ in grevlex. Atlas takes $\gcd(0,0)=0$ and $\gcd(a,0)$ to be the monic associate of $a$ for $a\ne0$. [CLI, HTTP, prompt and browser examples](../docs/tutorial/polynomials-and-ideals.md#find-a-common-factor)

The direct CPU path uses FLINT's rational multivariate GCD. For eligible nonzero inputs under a GPU request, Atlas can instead compute the intersection $(a)\cap(b)$ with its certified elimination basis. In a polynomial ring over a field, unique factorization gives $(a)\cap(b)=(L)$, where $L$ is a least common multiple. Its monic generator is the sole element of the reduced basis in the surviving ring. Atlas divides $L$ by $a$, divides $b$ by the resulting cofactor, and normalizes the answer in the requested order. Both divisions check exactness on the CPU. This recovers the monic GCD without constructing the product $ab$. The execution record reports any modular trace or prime replay batches that ran on the device.

The prompt and scripts pass live polynomials directly to the CPU kernel. Each operand can reuse its FLINT representation in the requested monomial order. Each call computes the GCD anew. The result owns its parent and native polynomial immediately. Printing and saved-record export render the required values on demand. Large inputs can use the isolated worker, which calls the same kernel.

For small degrees the kernel tries a leading-term cancellation. If the resulting difference divides an input, it is a common divisor and every common factor divides it. For two exact squares the kernel can square the monic GCD of their roots. For a dense box of exponents it uses mixed-radix weights to map monomials to distinct powers of one variable modulo 65537. If one primitive input retains its weighted degree, so does every factor of that input. The degree of the univariate GCD therefore bounds the weighted degree of any common factor. A lifted polynomial attaining this bound is accepted after exact division of both original inputs. On sparse inputs a total-degree-preserving specialization can also certify coprimality. When these checks do not determine the answer, FLINT computes the general GCD. [Native GCD](polynomial_gcd.cpp) · [Modular certificate](polynomial_gcd_image.cpp)

If the selected algebra backend confirms that its device index is unavailable, the GCD runs directly in FLINT and the execution record names the missing backend and index. An inconclusive device probe leaves the modular calculation eligible to try the device.
