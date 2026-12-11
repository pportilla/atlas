# Gröbner bases certified by a Chow form

Atlas uses two consequences of a projective resultant bound. The first certifies the short univariate representation from which it builds a rational lexicographic basis. The second certifies that a lifted graded reverse lexicographic basis belongs to the input ideal. The second argument can finish without constructing any univariate representation over the rationals. Both paths use the existing F4 tracing and prime replay. [Timings and reproduction](../benchmarks/groebner-chow.md)

## A finite quotient certified by modular rows

Write the primitive integral generators as homogeneous forms $F_j(X,z)$ of degrees $d_j$ by appending $z$. Compute a homogeneous graded reverse lexicographic trace with $z$ last. Each output row is a combination of the input forms modulo the trace prime. Every successful replay constructs its rows by the same polynomial row operations in its own field and enforces the recorded heads and supports. The following arguments only need this inclusion.

Require the heads to contain no $z$. After setting $z=1$, require their monomial ideal to have a finite staircase of size $D$. In particular the heads contain a pure power of each affine variable among their multiples. Setting $z=0$ preserves every head, so the top forms have no common projective zero modulo that prime. In any homogeneous degree, the quotient by the forms modulo the prime has dimension at most $D$. For each affine standard monomial there is at most one power of $z$ that gives the prescribed degree. A Macaulay matrix with integral entries has rank over $\mathbf Q$ at least its rank modulo the prime. Thus the same upper bound holds degree by degree over $\mathbf Q$. Setting $z=1$ shows that the filtered affine quotient, hence its union, has dimension at most $D$.

Suppose further that there are $n$ forms in $n$ affine variables and $D=\prod_j d_j$. Absence of a point at infinity at any accepted prime also holds over $\mathbf Q$, since the resultant of the top forms is a unit at that prime. Bézout's theorem gives length $D$ in both fibres, counting multiplicity. The affine algebra over $\mathbf Z_{(p)}$ is finite because the leading forms span all monomials of sufficiently large degree modulo $p$, and a full-rank minor in that degree is a unit locally. It is free of rank $D$, since its generic and special fibres both have dimension $D$. In particular the modular rows give a Gröbner basis at every accepted prime. Their leading ideal already accounts for the full codimension in each sufficiently large degree after dehomogenization.

## Projection and reconstruction

Let $t=X_n$ in the affine quotient over a prime field. Generate the scalar sequences $\lambda(t^k)$ and $\lambda(t^k X_i)$ with a single transposed multiplication operator. Standard columns of multiplication by $t$ copy a coordinate. The others use a block of reduced border columns and the shared modular matrix product. A general border recursion is available on the lexicographic route. Berlekamp–Massey on the first $2D$ scalar terms must return a monic polynomial $H$ of degree $D$. This certifies cyclicity. A squarefreeness test certifies separation and reducedness in the modular algebra.

The numerator $B_v$ of $\sum_{k\geq 0}\lambda(t^k v)T^{-k-1}=B_v(T)/H(T)$ is determined by the first $D$ moments. In particular $B_v=v(T)B_1\bmod H$. The program checks that $B_1$ is invertible and obtains $U_i=H'B_{X_i}/B_1\bmod H$. These are residues of the derivative-weighted coordinates in a rational univariate representation. Sparse Krylov change of ordering and this representation have established precedents. [Faugère and Mou](https://arxiv.org/abs/1304.1238), [Hyun, Neiger, Rahkooy, Schost](https://arxiv.org/abs/1712.04177), [Parisse](https://arxiv.org/abs/2106.10912)

Mantzaflaris, Schost and Tsigaridas derived resultant-based degree and height bounds for rational univariate representations, including bounds that depend on the input supports. The lex certificate below specializes to the full Bézout degree and tests the actual reconstructed tuple against the modulus. [Sparse Rational Univariate Representation, ISSAC 2017](https://cs.uwaterloo.ca/~eschost/publications/srur.pdf)

## A stopping rule for the lexicographic basis

For the full Bézout degree consider the integral polynomial
$$
 C_i(T,S)=\operatorname{Res}(F_1,\ldots,F_n,Tz-X_n-SX_i).
$$
Its coefficient $c$ of $T^D$ is the resultant with the last input $z$, up to the fixed resultant convention. It is independent of $S$ and survives at every accepted prime. The product formula gives $C_i(T,0)=cH(T)$ and $-\partial_S C_i(T,0)=cU_i(T)$. Indeed, at a simple root $t(P)$ the latter polynomial takes the value $cH'(t(P))X_i(P)$ and has degree less than $D$. One squarefree separating modular image implies that the same is true in characteristic zero, by the discriminant of the characteristic polynomial in the finite free algebra.

Sombra's specialized resultant estimate for full degree-simplex supports gives the following bound on the torus $|T|=|S|=1$.
$$
 |C_i(T,S)|\le B=3^D\prod_j\|F_j\|_1^{D/d_j}.
$$
Cauchy's coefficient bound applies to each coefficient, including those of $S^1$. Zero input coefficients are allowed by specialization of the dense resultant. [Sombra, Lemma 1.3](https://arxiv.org/pdf/math/0211449)

Let $(a,\mathbf b)$ be the common integral scale and coefficient numerators of the reconstructed tuple. The leading coefficient of its first polynomial is $a>0$. For every true integral Chow coefficient $C_k$ in the two slices, $a C_k-c b_k$ is divisible by the product $M$ of the accepted primes, with the appropriate sign for the derivative slice. Its absolute value is at most $(a+\max_k|b_k|)B$. Once $M$ exceeds that number, all the differences vanish over the integers. This proves the lift. The bound uses the input norms and the actual candidate height and requires no computation of the resultant itself.

For a finite staircase outside the full-degree case, Atlas instead substitutes the reconstructed homogeneous coordinates $(U_1,\ldots,U_{n-1},T H',H')$ into each $F_j$ and checks exact divisibility by the primitive part of $H$. Here all coordinates and $H$ are scaled consistently. The candidate defines a quotient of dimension $D$ because $H'$ is invertible modulo $H$. The dimension bound above makes the surjection from the input algebra an isomorphism.

To return the reduced lexicographic basis, solve $A_i H'+B_i H_0=U_i$, with $H_0$ the primitive part of the scaled $H$, $\deg A_i<D$ and $\deg B_i<D-1$. This Sylvester system has the same determinant up to sign for every coordinate. Modulo each good prime compute that resultant, invert $H'$ once modulo $H_0$, and multiply each solution by the resultant. Cramer's rule makes these scaled coefficients integral. Hadamard bounds every replaced-column determinant by the product of the column norms, with the replaced column's norm taken from $U_i$. A product tree recovers all entries and the common denominator once the primes exceed twice this bound. The answer consists of $X_i-A_i(t)$ and the monic eliminant, with rational coefficients.

## A membership certificate for graded reverse lexicographic order

Take a full-degree system as above and a primitive homogeneous candidate row $g$ of degree $e$. Its monic reduction is known from F4 replay at all primes used in its reconstruction. In each local free algebra, multiplication by $g(X,1)$ has entries divisible by $p$. Hence the coefficient of index $m$ in its characteristic polynomial is divisible by $p^m$ since it is a signed sum of principal minors of order $m$. The integral polynomial
$$
 P_g(S)=\operatorname{Res}(F_1,\ldots,F_n,S z^e-g)
$$
is that characteristic polynomial times a leading coefficient that is a unit at $p$. Therefore $M^m$ divides its coefficient of $S^{D-m}$.

A squarefree separating projection at one accepted prime proves the rational algebra reduced. If $g$ is nonzero on exactly $m>0$ of its geometric points, the coefficient $a_m$ of $S^{D-m}$ is nonzero, by the product formula. Apply the resultant estimate on $|S|=\|g\|_1$ and extract that coefficient by Cauchy's inequality to obtain
$$
  M^m\le |a_m|\le 2^D N^e\|g\|_1^m,
  \qquad N=\prod_j\|F_j\|_1^{D/d_j}.
$$
Atlas computes an integer threshold above which this inequality is impossible, using lower bit bounds for $M$ and upper bit bounds for the norms. It takes the largest threshold required by any row.

The support of $g$ is a Galois-stable subset of the $D$ points. At any prime with squarefree separating projection, its size must be a subset sum of the irreducible factor degrees of the modular eliminant. Indeed the monic factor belonging to the rational subset is integral over $\mathbf Z_{(p)}$ and divides the monic characteristic polynomial there. Reduction preserves its degree and the squarefree factorization splits it into whole factors. Intersect the subset sums from independent prime images. If every possible positive size exceeds the upper bound for a nonzero row, every row vanishes over $\mathbf Q$.

Small rational components can leave a few positive sizes in this intersection. Atlas groups small modular factors, tries to lift their univariate representation and checks the original forms on this proposed component by exact polynomial division. It also checks **every candidate row** there. With $b$ the leading coefficient of its eliminant of degree $s$, the variable $w=bT$ gives the monic integral polynomial $b^{s-1}H(w/b)$. Scaling all projective coordinates by $b^s$ allows these evaluations to share integral monomial normal forms. The accepted component can now be removed from the subset-sum calculation at primes where its leading coefficient survives. Heuristic factor grouping can only make this test fail to certify.

After membership is proved, the candidate heads leave $D$ affine standard monomials. The input algebra has length $D$, so the inclusion of leading ideals is equality. This proves that the lifted affine rows form a Gröbner basis of the original ideal. The normal native interreduction returns its reduced form. The older exact verifier handles an inconclusive certificate.

## Scope of the experiments

The lexicographic route tries a finite staircase up to dimension 256 after the first bounded exact attempt swells. The graded certificate currently tries systems of Bézout degree at most 1024, and uses a bounded number of modular factorizations. A positive-dimensional ideal, a nonseparating last coordinate, a nonreduced fibre or a resource bound can direct the computation to the existing algorithms. The bound and orbit arguments are the derivations tested here. Establishing priority for them would require a more extensive literature review. Height-based certification of rational univariate representations and rational components also appears in earlier work. [Ayyildiz Akoglu, Hauenstein and Szántó](https://arxiv.org/abs/1408.2721)
