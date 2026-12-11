# Local algebras and map germs

A polynomial equation may describe several points when only one is of interest. Give a local operation a rational point `point=(...)` in coordinate order, or omit it to work at the origin. A factor that is nonzero at the chosen point becomes invertible in its local ring.

## Count global and local lengths

The equations $x^2(x-1)=0$ and $y=0$ define a double point at $(0,0)$ and a simple point at $(1,0)$. The global quotient sees them both.

```atlas
x, y = coordinates("x", "y", order="lex")
I = ideal(x^2*(x-1), y)
G = quotient_basis(I)
L = local_quotient_basis(I)
print(G.basis, L.basis)                                    # (1, x, x^2) (1, x)
print(G.dimension, L.dimension)                            # 3 2
print(local_quotient_basis(I, point=(1,0)).dimension)       # 1
```

Globally $x^3=x^2$. At the origin $x-1$ is a unit, so the relation simplifies to $x^2=0$. At $(1,0)$ it is $x$ that becomes a unit, leaving $x=1$. The two local lengths add up to the global length $3$.

`quotient_basis(I).dimension` counts basis monomials. `multiplicity(I).value` returns that count without listing the monomials. `dimension(I).value` gives the Krull dimension, which is zero in this example. For a quotient of infinite vector-space dimension the basis result has `finite=False` and both `basis` and `dimension` are `None`. A zero algebra has an empty basis. [Quotient bases and lengths](../../native/local-algorithms.md#quotient-bases-and-lengths-at-the-origin)

## Compare the cusp and its parametrization

For the cusp $y^2=x^3$ at the origin, the Milnor and Tjurina numbers are both two. We can see where that answer comes from by asking for a basis of the local Jacobian algebra.

```atlas
x, y = coordinates("x", "y")
f = y^2-x^3
A = local_jacobian_algebra(f)
print(A.generators)                                        # (-3*x^2, 2*y)
print(A.basis)                                             # (1, x)
print(milnor_number(f).value, tjurina_number(f).value)      # 2 2
```

The two partial derivatives kill $x^2$ and $y$, leaving the classes of $1$ and $x$. Adding $f$ itself to this ideal leaves the same quotient, which explains why the Tjurina number agrees here.

The same curve is the image of the map germ $t\mapsto(t^2,t^3)$. To study deformations of this *map*, enter its two components as polynomials in the source coordinate $t$.

```atlas
t = coordinates("t")
r = ae_codimension(t^2, t^3)
print(r.finite, r.value)                                   # True 1
```

The extended left-right codimension is one. There is one independent infinitesimal deformation of the parametrization modulo changes of source and target coordinates. Mond discusses this quotient and works out the same example in Section 1.1. [Mond, *Some open problems in the theory of singularities of mappings*](https://www.journalofsingularities.com/volume12/mond.pdf)

A map germ is the same thing as a ring map between the coordinate rings, read backwards. You can pass that ring map instead of the components.

```atlas
S = ring("t")
R = ring("x", "y")
phi = hom(R, S, images=(t^2, t^3))
print(ae_codimension(phi).value)                           # 1
```

Here `phi` sends $x\mapsto t^2$ and $y\mapsto t^3$, so its codomain holds the source coordinate and its domain the target coordinates. Both rings must be polynomial rings over $\mathbb Q$. A list of $m$ components stands for the map from $\mathbb Q[y_1,\dots,y_m]$ to their parent ring, and declares no new ring. The comparison methods below accept a ring map in the same way. [Ring maps](rings.md#move-a-polynomial-between-rings)

Pass components in target coordinate order, separately or as a list, including any zero components. All must vanish at the origin. Read `r.finite` alongside `r.value`. A value of `True` certifies a finite codimension and `False` certifies infinity. If `r.finite` is `None`, the calculation is inconclusive. The fields `r.lower_bound`, `r.jet_degree` and `r.reason` report what was established. For larger examples, the notes describe the weighted and filtered calculations, including the corank-two germ $\widehat B_7$ of codimension $837$ at $\alpha=-1$. [Map-germ algorithms](../../native/map-germ-algorithms.md) · [Published examples and timings](../../benchmarks/map-germ-timings.md#published-map-germs)

## Compare with the ThomMather Filt method

`ae_codimension_tm_filt` computes the same number by the method Filt of the Singular library ThomMather.lib (`AeCodimFixedXFilt`, regular source), ported to Atlas's native jet linear algebra. It is meant for comparing the two algorithms on the same engine.

```atlas
x, y = coordinates("x", "y")
r = ae_codimension_tm_filt(x, y^2, y^3+x^2*y)
print(r.finite, r.value, r.status, r.jet_degree)           # True 1 finite 4
```

At each level $D$ it computes the dimension $c(D)$ of $\theta(f)/(TA_ef+\mathfrak m^D\theta(f))$ and the largest degree of a monomial basis of that quotient. When that degree is below $D-l$, where $\mathfrak m^l\theta(f)\subset TK_ef$, Lemma 6.3 of Mond and Nuño-Ballesteros proves that $c(D)$ is the codimension. `r.status` is `"finite"`, `"infinite"` (proved) or `"no_answer"` (a size guard stopped the passes; never a wrong number). `r.passes` lists each level with its dimensions and timings. [Native algorithm](../../native/map-germ-algorithms.md#thommather-filt)

## A basis of the normal space

`ae_normal_tm_filt` returns a monomial basis of the normal space $\theta(f)/TA_ef$. It is the method `AeNormalFixedXFilt` of ThomMather.lib (regular source) and runs the same native calculation as `ae_codimension_tm_filt`.

```atlas
x, y = coordinates("x", "y")
r = ae_normal_tm_filt(x, y^2, x^3*y+y^5)
print(r.value, len(r.basis))                               # 4 4
print(r.basis[0], r.basis[3])                              # (0, 0, y) (0, 0, x*y^3)
```

Each element of `r.basis` is a vector of $\theta(f)$ with one monomial in one component. The classes of these vectors are a basis, so their number is the codimension `r.value`. They are the monomial vectors outside the leading positions of $TA_ef$ in the jet space of the certificate, listed from the lowest degree. Adding them to $f$ with independent parameters gives a miniversal unfolding. `r.basis` is `None` when the codimension is infinite or the method gives no answer. [Native algorithm](../../native/map-germ-algorithms.md#thommather-filt)

## Present a finite map and compute its Fitting ideals

`pushforward_presentation` takes a polynomial map and presents its source ring as a module over the target ring. Give the map as a ring map from the target ring to the source ring.

```atlas
S = ring("x", "y")
R = ring("X", "Y", "Z")
phi = hom(R, S, images=(x, y^2, y^3+x^2*y))
r = pushforward_presentation(phi)
print(r.generators)                                        # (1, y)
print(len(r.matrix), len(r.relations))                     # 2 3
print(r.fitting_ideals[0].generators)                      # (X^4*Y+2*X^2*Y^2+Y^3-Z^2,)
print(fitting_ideal(phi, index=1).generators)              # (X^2+Y, Z)
```

`r.generators` generate $S$ as an $R$-module. `r.matrix` has one row for each generator and one column for each relation among them, with entries in $R$. `r.fitting_ideals` lists $F_0,F_1,\ldots$ as ideals of $R$, up to $F_2$ or the first unit ideal. $F_0$ defines the image of the map and $F_1$ the points with at least two preimages counted with multiplicity, each with its Fitting structure. `fitting_ideal(phi, index=j)` returns one of them. With components instead of a ring map, the target ring is `target=` or a new ring `QQ[T1, ..., Tp]`.

Atlas computes the reduced lexicographic Gröbner basis of the graph ideal $(T_i-f_i)$ with the source coordinates above the target coordinates. The source monomials outside its leading monomials free of $T$ generate the module, and the basis elements whose leading monomial involves $T$ give the relations. Constant entries of the matrix are then used as pivots to remove generators. This is the global level of the Singular library FiniteMapGlobal.lib (`GlobPushforward`, `GlobFitting`) for a regular source. The presentation holds over all of $R$, so the Fitting ideals describe every point of the target and not only the origin.

`r.finite` is `False`, with `r.reason`, when $S$ is not a finitely generated $R$-module. This happens for $(x,xy)$, and it can happen for a germ that is finite at the origin when the polynomial map has fibres escaping to infinity. Such germs need a local order on the target, which this function does not use. [Native algorithm](../../native/map-germ-algorithms.md#presentation-matrices-and-fitting-ideals)

## Compare with the ThomMather AeAlg method

`ae_codimension_tm_alg` computes the same number by the method AeAlg of the Singular library AeAlg.lib (`AeAlgCodim`, target filtration, regular source), ported to Atlas's native linear algebra. Like `ae_codimension_tm_filt`, it is meant for comparing algorithms on the same engine.

```atlas
x, y = coordinates("x", "y")
r = ae_codimension_tm_alg(x, y^2, y^3+x^2*y)
print(r.finite, r.value, r.status, r.data_degree)          # True 1 finite 2
```

The method chooses $n$ components $\hat f$ that make $f$ finite, after a permutation or a linear change of the target if needed. It describes $\mathcal O_n$ as a free module over $R=\mathbb Q[[y_1,\dots,y_n]]$ through $\hat f$, with matrices of multiplication by the source coordinates modulo $\mathfrak m_R^K$. These are improved from one data degree $K$ to the next and never recomputed. $TA_ef$ is represented in that description. With $c_k=\dim\theta(f)/(TA_ef+\mathfrak m_R^k\theta(f))$, the equality $c_{K-1}=c_K$ proves that $c_K$ is the codimension, by Nakayama over $R$. $K$ runs through $2,3,4,5,7,9,\dots$ up to the budget $40$. The whole run is done modulo the prime $536870879$ first, and the run over $\mathbb Q$ starts at the degree found there. `r.status` is `"finite"` or `"no_answer"`. AeAlg never proves infinity: a germ of infinite codimension, a non-finite $f$, or a size guard gives `"no_answer"` with `r.reason`. `r.data_degree` is the certified $K$. `r.phases_ms` gives the milliseconds of data setup, improvement, tangent generators, certificate and modular run. `r.steps` lists every $K$ tried. [Native algorithm](../../native/map-germ-algorithms.md#thommather-aealg)

## Compare with the ThomMather Global method

`ae_codimension_tm_global` computes the same number by the method Global of the Singular library ThomMather.lib (`AeCodimFixedXGlobal`, regular source): elimination with global orderings, localised at the origin. Like the two methods above, it is meant for comparing algorithms on the same engine.

```atlas
x, y = coordinates("x", "y")
r = ae_codimension_tm_global(x, y^2, y^3+x^2*y)
print(r.finite, r.value, r.status, r.exact)                # True 1 finite True
```

Let $kb$ be a monomial basis of the local algebra $\mathcal O_n/(f+C)$, where $C$ is generated by the maximal minors of $df$ when $p\le n$ and $C=0$ otherwise. Over $\mathbb Q[y]$, acting through $y\mapsto f$, the vectors $kb_i e_j$ generate a submodule $M'$ of $M=\mathbb Q[x]^p/(df\,\mathbb Q[x]^n+C\,\mathbb Q[x]^p)$. The method computes the relations $E$ of these $p\cdot|kb|$ vectors over $\mathbb Q[y]$ by eliminating the source variables. A standard basis of $E$ plus the vectors $e_j$ gives the dimension $L$ of $Q=M'/\sum\mathbb Q[y]e_j$. The answer $c$ is the length of $Q$ at $y=0$. When $f$ is quasi-homogeneous, $Q$ is graded and $c=L$. Otherwise $c=\dim Q/\mathfrak m^NQ$ for the first $N$ at which this number stops changing. If $f$ is quasi-homogeneous, or if $f$ restricted to its critical set is finite near $0$ with only the origin over $0$ (`AeSigmaFinite = 1,1`), then $c$ is the codimension and `r.exact` is `True`. In that case `"infinite"` is proved. Otherwise a finite value is only an upper bound, `r.exact` is `False`, `r.tm_code` is $-2$ as in Singular, and an infinite length proves nothing (`"no_answer"`). `r.hypotheses` records the test. `r.global_length` is $L$ and `r.positions` is $p\cdot|kb|$. `r.phases_ms` gives the milliseconds of the singularity-type test, the hypotheses, the elimination, the standard basis and the length at $0$. `r.eliminate` and `r.std` count elements, pairs and reductions of the two module Gröbner bases. [Native algorithm](../../native/map-germ-algorithms.md#thommather-global)

## Compare with the initial-part method

`ae_codimension_tm_init` computes the same number through a quasi-homogeneous initial part. For positive source weights $w$, let $f_0$ be the lowest weighted part of $f$. When Atlas proves $f_0$ finite, the method reduces the codimension of $f$ to one rank of a finite matrix. It is meant for comparing algorithms on the same engine and for germs whose initial part is well understood.

```atlas
x, y = coordinates("x", "y")
r = ae_codimension_tm_init(x, y^4, x*y+y^6+y^7)
print(r.finite, r.value, r.status, r.weights)              # True 6 exact [5, 1]
```

Here $f_0=(x,y^4,xy+y^6)$ for the weights $(5,1)$, of codimension $7$ (`r.initial_codimension`). Every vector of filtration above the last nonzero weight $Q_0$ of the normal space of $f_0$ (`r.last_weight`) lies in $TA_ef$, so the codimension is $C-\operatorname{rank}_{\mathbb Q}A$, where $C$ (`r.columns`) counts the monomial vectors of weight at most $Q_0$ and $A$ holds the generators of $TA_ef$ truncated there. The codimension of $f$ never exceeds that of $f_0$. `r.status` is `"exact"`, `"upper_bound"` (the exact rank reached its time or memory limit; $f$ is $\mathcal A$-finite, `r.upper_bound` bounds the codimension and `r.value` is `None`), `"quasi_homogeneous"` (Atlas's own answer for a quasi-homogeneous $f$) or `"not_applicable"` (no weight vector tried gives an initial part that Atlas proves finite). `r.candidates` lists the weight vectors tried. `r.modular_codimension` is $C$ minus a rank modulo a prime, which is also an upper bound. `r.form` is `"vector"`. Set `ATLAS_TM_INIT_FORM=scalar` to use the signed maximal minors when $p=n+1$, and `ATLAS_TM_INIT_SECONDS` to change the default 45-second allowance. `r.phases_ms` gives the milliseconds of the weight search, modular rank and exact rank. `r.certificate` is `"prefix"`; `ATLAS_TM_INIT_CERT=lifted` proves the value instead with lifted dual functionals checked exactly (`r.primes_used`, `r.dual_generators`), which is correct but slower. [Native algorithm](../../native/map-germ-algorithms.md#initial-part-method)

## Evaluate one curve at three points

The plane curve $y^2=(x-1/2)^3(x+1)^2$ contains two singular points. At the first, the right-hand side vanishes to order three. At the second, it vanishes to order two. Compare these points with a smooth point of the same curve.

```atlas
x, y = coordinates("x", "y")
f = y^2-(x-1/2)^3*(x+1)^2
for p in [(1/2,0), (-1,0), (3/2,5/2)]:
    print(milnor_number(f, point=p).value, tjurina_number(f, point=p).value)
```

| Point in loop order | Milnor number | Tjurina number |
| --- | ---: | ---: |
| $(1/2,0)$, cusp | 2 | 2 |
| $(-1,0)$, node | 1 | 1 |
| $(3/2,5/2)$, smooth | 0 | 0 |

At the smooth point a partial derivative is a unit, so the local Jacobian algebra is zero. At each singularity a nontrivial quotient remains. The two numbers agree at all three points in this example, but they can differ. For $x^4+y^5+x^2y^3$ at the origin they are $12$ and $11$, respectively.

Use a point on the hypersurface. The field `finite` on the corresponding local algebra distinguishes a finite-dimensional algebra from one with infinite dimension, such as the Jacobian algebra of $x^2$ in two variables. [Hypersurface invariants at rational points](../../native/local-algorithms.md#quotients-and-hypersurface-invariants-at-rational-points)

## Reduce at a rational point

For $I=((x-1/2)(x-2),y+2)$, what is $x+y$ modulo $I$ near $(1/2,-2)$? Save a local standard basis at that point if you intend to reduce several expressions there.

```atlas
x, y = coordinates("x", "y")
I = ideal((x-1/2)*(x-2), y+2)
B = local_standard_basis(I, point=(1/2,-2))
h = local_normal_form(x+y, B)
print(h.remainder, h.unit)                                 # -3/2 1
print(local_normal_form(x+y, I, point=(2,-2)).remainder)    # 0
```

At either point the local quotient is just $\mathbb Q$, so the remainder is the value of $x+y$ there. In a positive-dimensional quotient, a reduction can also produce a nonconstant unit.

```atlas
h = local_normal_form(x, ideal((1-y)*x-y^2))
print(h.remainder, h.unit)                                 # y^2 -y+1
```

The local relation is $(1-y)x=y^2$. Since $1-y$ is invertible at the origin, the pair describes $x$ by the fraction $y^2/(1-y)$. In general the fields `remainder` and `unit` give $r$ and $u$ with $uf-r$ in the localized ideal and $u(p)=1$. A zero remainder tests membership. With `reduction="weak"`, only the leading monomial of a nonzero remainder is guaranteed to be irreducible. For details on local division, see the algorithm notes and the introduction by Mora, Pfister and Traverso. [Atlas local normal forms](../../native/local-algorithms.md#local-standard-bases-and-normal-forms-at-rational-points) · [*An Introduction to the Tangent Cone Algorithm*](https://www.numdam.org/item/PSMIR_1989___4_133_0/)
