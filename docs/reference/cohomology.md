# Jacobian rings and algebraic cycles

These functions compute with the primitive middle cohomology of a smooth projective hypersurface $X = \{F = 0\} \subset \mathbb P^{n+1}$ over $\mathbb Q$ through its graded Jacobian ring, and with the classes of algebraic cycles given by explicit equations. Every calculation runs in the exact native kernel: derivatives, smoothness, graded bases, normal forms, multiplication maps, ranks and kernels with their certificates, cycle classes and intersection numbers. [Algorithms, conventions and scope](../../native/cohomology-algorithms.md)

Write $S = \mathbb Q[x_0, \ldots, x_{N-1}]$ with $N = n + 2$, $d = \deg F$, $J_F = (\partial_0 F, \ldots, \partial_{N-1} F)$ and $R_F = S/J_F$. For a smooth $X$, Griffiths' theorem identifies the piece of degree $(q+1)d - N$ of $R_F \otimes \mathbb C$ with the primitive Hodge piece $H^{n-q,q}(X)_{\mathrm{prim}}$. This identification gives complex Hodge types. It does not make a coordinate vector of $R_F$ with rational entries a rational Betti class; the classes of algebraic cycles below are rational, and they come with their own formula.

```atlas
x, y, z, w = coordinates("x", "y", "z", "w")
Q = jacobian_ring(x*y + z*w)
L1 = complete_intersection_cycle(Q, [x, z], [y, w])
L2 = complete_intersection_cycle(Q, [x, w], [y, z])
print(intersection_number(L1, L1).value, intersection_number(L1, L2).value)  # 0 1
print(class_relations([L1, L2, Q.polarization]).rank)                         # 2
```

| To obtain | Write |
| --- | --- |
| The Jacobian ring and the smoothness evidence | `J = jacobian_ring(F)`, then `J.smooth` and `J.smoothness` |
| Primitive Hodge numbers | `J.hodge_pieces` |
| A graded piece and its basis | `J.piece(k).dimension`, `J.piece(k).basis` |
| The class of a polynomial | `J.element(P)` or `J(P)` |
| Multiplication between two pieces | `multiplication_map(J, P, k)` |
| The class of a complete intersection cycle | `complete_intersection_cycle(J, equations, cofactors)` |
| The polarization $\theta^{n/2}$ | `J.polarization` |
| An intersection number | `intersection_number(A, B)` |
| Relations among classes | `class_relations([A, B, ...])` |
| An independent check of a certificate | `verify_certificate(certificate)` |

## Prepare a Jacobian ring

`jacobian_ring(F)` reads a nonzero homogeneous polynomial of degree at least two in at least two coordinates, computes its partial derivatives exactly, checks Euler's identity $dF = \sum_i x_i \partial_i F$, and computes the reduced grevlex Gröbner basis of $J_F$ once. Later calls reuse this prepared context. A diagonal equation $\sum_i c_i x_i^d$ with every $c_i \neq 0$ has the Jacobian ideal $(x_0^{d-1}, \ldots, x_{N-1}^{d-1})$ directly.

The hypersurface is smooth exactly when the partial derivatives have no common zero in projective space over $\overline{\mathbb Q}$. Atlas decides this from the basis: when its leading monomials contain a pure power of every coordinate, $R_F$ is finite and $X$ is smooth, and then

$$\operatorname{Hilb}(R_F, t) = (1 + t + \cdots + t^{d-2})^N, \qquad \dim_{\mathbb Q} R_F = (d-1)^N, \qquad \text{socle degree } N(d-2).$$

Pass `compute="gpu"` to run the ring's modular ranks, determinants and certified echelon forms on the GPU, or `compute="cpu"` to keep them on the CPU. The default `auto` uses the GPU only for very large pieces. The policy chosen when the ring is first prepared applies to all its later steps. `J.execution` records which stages ran on the GPU. [Device layers](../../native/DEVICE.md)

Atlas checks that the leading ideal has this Hilbert series. Otherwise `J.smoothness["singular_locus_dimension"]` gives the projective dimension of the singular locus, read from the same Hilbert series. Graded pieces of a singular hypersurface are still available, but Hodge types, cycle classes and intersection numbers require a smooth one.

```atlas
x, y, z, w = coordinates("x", "y", "z", "w")
J = jacobian_ring(x^4 + y^4 + z^4 + w^4)
print(J.smooth, J.dimension, J.degree)                       # True 2 4
print(J.length, J.socle_degree)                              # 81 8
print(J.hodge_pieces[1].type, J.hodge_pieces[1].dimension)   # (1, 1) 19
S = jacobian_ring(x^3 + y^3)
print(S.smooth, S.smoothness["singular_locus_dimension"])    # False 1
```

| Field | Meaning |
| --- | --- |
| `J.equation`, `J.degree`, `J.dimension` | $F$, $d$ and $n = N - 2$ |
| `J.smooth`, `J.smoothness` | The decision and its evidence, including the pure powers found |
| `J.gradient`, `J.jacobian_ideal` | The partial derivatives as polynomials and as an ideal of `F.parent` |
| `J.groebner_basis` | The reduced grevlex basis of $J_F$ |
| `J.hilbert_numerator` | The numerator of the Hilbert series of $R_F$ over $(1-t)^N$ |
| `J.length`, `J.socle_degree` | $(d-1)^N$ and $N(d-2)$; `None` for a singular hypersurface |
| `J.hodge_pieces` | One entry per $q$: the degree $(q+1)d - N$, the type $(n-q, q)$ and $h^{n-q,q}_{\mathrm{prim}}$ |
| `J.middle_degree` | $(n/2 + 1)(d - 2)$, the degree of the primitive classes of type $(n/2, n/2)$, for even $n$ |
| `J.hessian_coefficient` | $c_H$ with $\det \operatorname{Hess}(F) \equiv c_H\, m$ for the monomial $m$ spanning the socle |

The option `seconds=` bounds the native computation. Atlas reports a computation that reaches it as an error instead of returning a partial ring.

## Read graded pieces and classes

`J.piece(k)` gives the dimension of the part of degree $k$ from the Hilbert series without listing it. Its `basis` lists the standard monomials of that degree only, in decreasing grevlex order with $x_0 > x_1 > \cdots$. `J.element(P)` reduces a homogeneous polynomial modulo $J_F$ and gives its coordinates in that basis, keeping every rational coefficient: the classes of $f$ and $2f$ are different vectors even though they generate the same ideal. Products, sums and scalar multiples of classes are computed in the same native context.

```atlas
x, y, z, w = coordinates("x", "y", "z", "w")
J = jacobian_ring(x^4 + y^4 + z^4 + w^4)
P = J.piece(4)
print(P.dimension, P.hodge_type, P.basis[0])     # 19 (1, 1) x^2*y^2
a = J.element(x^2*y^2)
b = J.element(z^2*w^2 + 2/3*x*y*z*w)
print((a*b).socle_coefficient)                   # 1/20736
print(J.element(2/3*x^3*y) == 0)                 # True
print(J.element(2/3*x*y*z*w).representative)    # 2/3*w*x*y*z
```

A class of the socle degree has a `socle_coefficient`: the number $c$ with $P \equiv c \det \operatorname{Hess}(F)$ modulo $J_F$. For the Fermat quartic, $\det \operatorname{Hess}(F) = 12^4\, x^2 y^2 z^2 w^2$, so $x^2y^2z^2w^2$ has coefficient $1/20736$. This algebraic socle pairing is not the intersection pairing of cohomology classes; for cycles, [Compute intersection numbers](#compute-intersection-numbers) applies the theorem that converts it.

## Multiply between graded pieces

`multiplication_map(J, P, k)` is the matrix of $m_P\colon (R_F)_k \to (R_F)_{k + \deg P}$ in the two standard monomial bases. The multiplier can be a polynomial or a class of `J`. The products are reduced natively and the matrix stays in the native context until you read `M.matrix`.

`M.rank` is exact. Atlas proves it with two checks that `verify_certificate` repeats from the certificate alone. A nonzero $r \times r$ minor, reduced modulo a prime that divides none of its denominators, shows that the rank is at least $r$. Either $r$ already equals the number of rows, or the matrix factors as $A = A[:, J]\, B$ through $r$ of its columns, which shows that the rank is at most $r$. Agreement of ranks modulo several primes is never taken as proof. `M.kernel` gives a basis of classes of the source degree, each with coordinate 1 at one non-pivot column and 0 at the others.

```atlas
x, y, z, w = coordinates("x", "y", "z", "w")
J = jacobian_ring(x^4 - y^4 + z^4 - w^4)
L = complete_intersection_cycle(J, [x - y, z - w], [x^3 + x^2*y + x*y^2 + y^3, z^3 + z^2*w + z*w^2 + w^3])
M = multiplication_map(J, L.determinant, 4)
print(M.shape, M.rank, M.nullity)                  # (1, 19) 1 18
print(M.source_type, M.target_type)                # (1, 1) (0, 2)
print(verify_certificate(M.rank_certificate).valid)  # True
print(len(M.kernel), M.kernel[0].degree)           # 18 4
```

For a class $P$ of degree $e$ in a hypersurface of degree $d$, the map from degree $d$ to degree $d + e$ is the one that appears in first-order deformation calculations. Atlas computes the matrix; it does not draw a deformation-theoretic conclusion from it.

## Construct a complete intersection cycle

For a smooth hypersurface of even dimension $n = 2p$, write $F = f_1 g_1 + \cdots + f_{p+1} g_{p+1}$ with homogeneous $f_i$ of positive degree and $g_i$ either zero or homogeneous of degree $d - \deg f_i$. `complete_intersection_cycle(J, [f_1, ..., f_{p+1}], [g_1, ..., g_{p+1}])` checks this identity exactly and checks that $Z = V(f_1, \ldots, f_{p+1})$ is a reduced complete intersection of dimension $p$. Then Theorem 1.1 of Villaflor Loyola's *Periods of complete intersection algebraic cycles* (arXiv:1812.03964) gives

$$[Z] = \frac{\deg Z}{d}\, \theta^p - \frac{p!}{d} \operatorname{res}\!\left(\frac{D_Z\, \Omega}{F^{p+1}}\right)^{p,p}, \qquad D_Z = \det \operatorname{Jac}(f_1, g_1, \ldots, f_{p+1}, g_{p+1}),$$

with $\deg Z = \prod_i \deg f_i$. `Z.determinant` is $D_Z$ itself, `Z.ambient` is $\deg Z / d$ and `Z.primitive` is the class of $-(p!/d) D_Z$ in degree $(p+1)(d-2)$. Keep the raw determinant and the normalized class apart: an intersection number uses the former.

```atlas
x, y, z, w = coordinates("x", "y", "z", "w")
Q = jacobian_ring(x*y + z*w)
L1 = complete_intersection_cycle(Q, [x, z], [y, w])
L2 = complete_intersection_cycle(Q, [x, w], [y, z])
print(L1.determinant, L2.determinant)                                         # 1 -1
print(L1.ambient, L1.primitive.coordinates[0], L2.primitive.coordinates[0])  # 1/2 -1/2 1/2
print(L1.hypotheses[1]["claim"], L1.hypotheses[1]["value"])                  # reduced True
```

The order of the rows of the Jacobian matrix fixes the sign of $D_Z$: list each equation followed by its own cofactor. A decomposition whose product differs from $F$, a cofactor of the wrong degree, equations whose zero set has the wrong dimension, and a nonreduced complete intersection are rejected. The ambient linear section with $f_{p+1} = F$ and $g = (0, \ldots, 0, 1)$ has $D_Z = 0$ and class $\theta^p$; its zero primitive part does not erase its ambient part. Sums, differences and rational multiples of classes of one Jacobian ring are classes too, and `J.polarization` is $\theta^p$ itself.

## Compute intersection numbers

For classes $\delta$ and $\mu$ that are rational combinations of complete intersection cycles, Corollary 8.1 of the same paper gives

$$\delta \cdot \mu = \frac{\deg \delta \, \deg \mu - c\,(d-1)^{N}}{d}, \qquad D_\delta D_\mu \equiv c \det \operatorname{Hess}(F) \pmod{J_F},$$

where $D_\delta$ is the same combination of the raw determinants. Atlas computes $c$ by reducing $D_\delta D_\mu$ into the one-dimensional socle. With `certificate=True` the result also carries cofactors $a_i$ with $D_\delta D_\mu - c \det \operatorname{Hess}(F) = \sum_i a_i\, \partial_i F$.

```atlas
x, y, z, w = coordinates("x", "y", "z", "w")
Q = jacobian_ring(x*y + z*w)
L1 = complete_intersection_cycle(Q, [x, z], [y, w])
L2 = complete_intersection_cycle(Q, [x, w], [y, z])
T = Q.polarization
print(intersection_number(L1, L1).value, intersection_number(L1, L2).value, intersection_number(T, T).value)  # 0 1 2
J = jacobian_ring(x^4 - y^4 + z^4 - w^4)
L = complete_intersection_cycle(J, [x - y, z - w], [x^3 + x^2*y + x*y^2 + y^3, z^3 + z^2*w + z*w^2 + w^3])
N = intersection_number(L, L, certificate=True)
print(N.value, N.evidence)                       # -2 exact_certificate_verified
```

The quadric surface fixes the signs and normalizations: its two rulings satisfy $L_1^2 = L_2^2 = 0$, $L_1 \cdot L_2 = 1$, $[L_1] + [L_2] = \theta$ and $\theta^2 = 2$. On a quartic surface a line has self-intersection $-2$, as the adjunction formula requires.

## Find relations among classes

`class_relations(classes)` returns the rational relations $\sum_j c_j [Z_j] = 0$ in $H^{2p}(X, \mathbb Q)$ and the dimension of the span of the classes. A relation holds exactly when $\sum_j c_j \deg Z_j = 0$ and $\sum_j c_j D_{Z_j} \in J_F$. Each relation vector has coordinate 1 at one non-pivot class. The span is that of the classes you supply: it is not a claim about the whole space of algebraic or Hodge classes.

```atlas
x0, x1, x2, x3, x4, x5 = coordinates("x0", "x1", "x2", "x3", "x4", "x5")
J = jacobian_ring(x0^3 + x1^3 + x2^3 + x3^3 + x4^3 + x5^3)
P1 = complete_intersection_cycle(J, [x0 + x1, x2 + x3, x4 + x5], [x0^2 - x0*x1 + x1^2, x2^2 - x2*x3 + x3^2, x4^2 - x4*x5 + x5^2])
P2 = complete_intersection_cycle(J, [x0 + x2, x1 + x3, x4 + x5], [x0^2 - x0*x2 + x2^2, x1^2 - x1*x3 + x3^2, x4^2 - x4*x5 + x5^2])
P3 = complete_intersection_cycle(J, [x0 + x3, x1 + x2, x4 + x5], [x0^2 - x0*x3 + x3^2, x1^2 - x1*x2 + x2^2, x4^2 - x4*x5 + x5^2])
print(intersection_number(P1, P1).value, intersection_number(P1, P2).value)  # 3 -1
R = class_relations([P1, P2, P3, J.polarization], certificate=True)
print(R.rank, R.relations[0][0], R.relations[0][3])                          # 3 -1 1
print(verify_certificate(R.relation_certificates[0]).valid)                  # True
```

Three planes of the Fermat cubic fourfold that share the equation $x_4 + x_5$ add up to $\theta^2$. With `certificate=True`, each relation carries cofactors for $\sum_j c_j D_{Z_j} \in J_F$. The kernel certificate in `R.kernel_certificate` proves the rank and the relations among the coordinate vectors.

## Check a certificate

`verify_certificate(c)` checks a certificate without the context that produced it. It reads the claim and the witness and recomputes everything else from the hypersurface: the partial derivatives, the Hessian determinant, the decompositions and determinants of the cycles, and the arithmetic of the intersection formula. A changed value, cofactor, coefficient or prime makes the check fail.

| Kind | Claim | Check |
| --- | --- | --- |
| `matrix-rank` | The rank over $\mathbb Q$ is $r$ | A nonzero minor modulo a prime, and $A = A[:, J]\,B$ or $r$ equal to the number of rows |
| `matrix-kernel` | The vectors form a basis of the kernel | The rank certificate, $AK = 0$ and identity coordinates off the pivots |
| `jacobian-membership` | A polynomial lies in $J_F$ | Multiply out $\sum_i a_i \partial_i F$ |
| `intersection-number` | $\delta \cdot \mu = v$ | Recompute $D_\delta$, $D_\mu$ and $\det \operatorname{Hess}(F)$, multiply out the cofactors, then apply Corollary 8.1 |
| `class-relation` | $\sum_j c_j [Z_j] = 0$ | $\sum_j c_j \deg Z_j = 0$ and the membership of $\sum_j c_j D_{Z_j}$ |

```atlas
x, y, z, w = coordinates("x", "y", "z", "w")
Q = jacobian_ring(x*y + z*w)
L1 = complete_intersection_cycle(Q, [x, z], [y, w])
N = intersection_number(L1, Q.polarization, certificate=True)
C = verify_certificate(N.certificate)
print(C.valid, C.kind)                          # True intersection-number
print(N.certificate["hypotheses"][0]["claim"])  # complete_intersection
```

An intersection or relation certificate proves the stated identity between the classes that the formulas assign to the cycles. It records, but does not recheck, the hypotheses of the theorem: smoothness of $X$, and that each $Z$ is a reduced complete intersection. Their evidence appears in `hypotheses`, marked with the class it concerns.

## Conventions and scope

Every class records the convention identifier `villaflor-ci-v1`: rows of the Jacobian matrix in the order $(f_1, g_1, \ldots, f_{p+1}, g_{p+1})$, columns $x_0, \ldots, x_{N-1}$, $\Omega = \sum_i (-1)^i x_i\, dx_0 \wedge \cdots \widehat{dx_i} \cdots \wedge dx_{N-1}$, the residue map and polarization of the reference, and its normalization of the de Rham class of a cycle by powers of $2\pi\sqrt{-1}$. Classes with different conventions are not compared.

```atlas
x, y, z, w = coordinates("x", "y", "z", "w")
Q = jacobian_ring(x*y + z*w)
L1 = complete_intersection_cycle(Q, [x, z], [y, w])
print(L1.convention, L1.codimension, L1.middle_degree, L1.hodge_type)  # villaflor-ci-v1 1 0 (1, 1)
```

- The coefficient field of the equations and of every exact computation is $\mathbb Q$. A cycle defined over a number field is not yet accepted, although its class is rational.
- Cycles are complete intersections given by an explicit decomposition of $F$. Atlas does not search for decompositions or decide whether a given rational class is algebraic.
- The Jacobian ring describes the complex Hodge pieces of primitive cohomology. Atlas does not compute a rational Betti basis, periods or the comparison between Betti and de Rham cohomology.
- Smoothness, the complete intersection property and reducedness are decided by exact Gröbner basis computations over $\mathbb Q$. For dense equations of high degree this basis can be very large: the Jacobian ideal of a random dense sextic fourfold did not finish within two minutes.

## Replay and the command line

Each value records a request that reproduces it in a fresh session. The request names the hypersurface and a list of steps; `algebra_request` runs those steps in one new native context and returns the value of the last one.

```atlas
request = '{"operation":"jacobian-ring","ring":{"variables":["x","y","z","w"]},"operands":{"polynomial":"x*y+z*w","steps":[{"action":"intersection","left":{"cycle":{"equations":["x","z"],"cofactors":["y","w"]}},"right":{"polarization":true}}]}}'
N = algebra_request(request)
print(N.value, N.left.degree)  # 1 1
```

The same request runs from the shell, through the HTTP endpoint and in the algebra worker. At the shell, each `--step` is one action:

```text
./atlas algebra jacobian-ring --vars x,y,z,w --poly 'x*y+z*w' \
  --step '{"action":"class","spec":{"cycle":{"equations":["x","z"],"cofactors":["y","w"]}}}' \
  --step '{"action":"intersection","left":{"id":0},"right":{"id":0}}'
```

The actions are `summary`, `piece` (with `degree` and optionally `basis`), `element` (with `polynomial` or `factors`, and `degree` for zero), `multiplication` (with `polynomial` and `source_degree`), `operator_rank` and `operator_matrix` (with `operator`), `class` (with `spec`), `intersection` (with `left` and `right`), `relations` (with `classes`), `basis` and `hessian`. A class specification is `{"cycle": {"equations": [...], "cofactors": [...]}}`, `{"polarization": true}`, `{"combination": [["c", spec], ...]}` or `{"id": k}` for the class created $k$-th in the same request. Each step reports its own result or error, and the command runs every step that the time budget allows.
