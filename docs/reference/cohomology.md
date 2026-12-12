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

The ideal `J.jacobian_ideal` belongs to the ambient ring of `F`. Saved calculations preserve its monomial order and grading. Internally the cohomology calculation uses total degree and a grevlex basis even if the ambient ring uses a different order or weights.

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

The option `seconds=` bounds the preparation of the ring; later calls at the prompt run without a budget. The `seconds` of an algebra request is one allowance for the whole request: it starts when the preparation starts, and the preparation and every step share it. The shell command, the HTTP endpoint, the algebra worker and `algebra_request` give it this same meaning, and a step never starts after the deadline has passed. The record of every value keeps the `seconds` of its ring, and a replay of the record starts that allowance anew for its preparation and steps.

The deadline is cooperative. The kernel checks it at the start of each step, between rounds of the Gröbner engine, before and after each dense elimination, and periodically while it builds the cofactors of a certificate, so one library call, such as a single echelon form, runs to its end before the expiry is noticed and can overrun the budget by its own duration. A strict wall-clock bound needs a supervisor that stops the process, such as the timeout of the algebra worker. A computation that reaches the deadline is reported as an error instead of returning a partial ring, and the results already computed in the same ring stay valid. [Resource limits](#resource-limits)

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

The degree of the multiplier is fixed before it is reduced, and `M.multiplier_degree` reports it. A class keeps its degree even when it is zero: on the Fermat quartic surface, $x^3 = \partial_x F/4$ lies in $J_F$, yet `J(x^3)` is the zero class of degree 3 and `multiplication_map(J, J(x^3), 0)` maps degree 0 to degree 3. `J.element(0, degree=3)` gives the same typed zero. The kernel rejects a nonzero class whose polynomial has a different degree, and a target degree $k + e$ outside the 64-bit range. A plain zero polynomial has no degree; Atlas gives it degree 0, so its map goes from degree $k$ to degree $k$. Atlas never guesses a missing degree in Python.

```atlas
x, y, z, w = coordinates("x", "y", "z", "w")
K = jacobian_ring(x^4 + y^4 + z^4 + w^4)
print(K(x^3).is_zero, K(x^3).degree)                         # True 3
Z = multiplication_map(K, K(x^3), 0)
print(Z.target_degree, Z.shape, Z.rank, Z.multiplier_degree)  # 3 (16, 1) 0 3
print(multiplication_map(K, 0, 2).target_degree)              # 2
```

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
print(M.kernel[0].provenance["kind"])              # operator_kernel
evidence = M.record["result"]["evidence_steps"]
print(len(evidence), evidence[2]["request"]["kernel"])  # 3 True
```

One native reply carries the checked kernel and a class record for each vector, with its owner, degree, canonical representative, coordinates and `provenance`; no further request runs per vector. The option `limit` of an `operator_rank` step bounds the nonzero kernel coordinates that a reply may carry, 1,000,000 by default, and a larger kernel fails with `resource_exhausted` instead of returning part of it.

`M.record` is a fresh view each time you read it: its `evidence_steps` list every evidence request made on `M` so far, in order, with its options and result, and its replay steps repeat them after the multiplication. Reading the record computes nothing. A record you have saved is a copy, so it does not change when you later ask for more evidence; read `M.record` again to include it.

For a class $P$ of degree $e$ in a hypersurface of degree $d$, the map from degree $d$ to degree $d + e$ is the one that appears in first-order deformation calculations. Atlas computes the matrix; it does not draw a deformation-theoretic conclusion from it.

### Resource limits

A multiplication map is stored sparsely, and `M.shape` and `M.nonzeros` are read without allocating anything else. Dense matrices are allocated only inside the native kernel, for ranks, kernels and certificate checks, and two separate budgets are checked before anything is allocated:

- **Dense shape.** One dense matrix has at most $1.6 \cdot 10^7$ entries, and the dense matrices that one step keeps at once take at most an estimated $5.12 \cdot 10^8$ bytes, counted at one machine word per entry. The modular rank keeps two matrices of the shape of `M`, and the exact echelon form behind a kernel keeps four. An exact entry that outgrows a word takes more memory, so the estimate bounds the matrices themselves, not the total memory of exact arithmetic.
- **Sparse nonzeros.** A sparse export lists at most $1.6 \cdot 10^7$ nonzero entries. The `operator_matrix` step of an algebra request lists up to $10^6$ unless its `limit` asks for another number within that budget. With `"dense": true` it also applies the dense presentation limit below.

The dense budget applies to the full shape, whatever the number of nonzeros. Multiplication by 1 on the degree 24 piece of $\sum_{i=0}^{5} x_i^{10}$ is a sparse identity with 32,661 nonzeros, but a dense 32,661 by 32,661 matrix has $1.07 \cdot 10^9$ entries, so its rank is refused before any allocation. `M.matrix` presents every entry and is limited to $1.6 \cdot 10^7$ entries, checked natively before the entries are sent; the sparse `operator_matrix` step is limited only by its nonzeros. `J.element(P).coordinates` is limited to the same number of entries, while `representative` keeps any class in sparse form.

A refused request is a `resource_exhausted` error that names the operation, the shape and the limit. In an algebra request the step's `error.details` holds them: `resource` (`dense_entries`, `dense_bytes`, `dense_dimension`, `sparse_nonzeros` or `dense_export_entries`), `operation`, `rows`, `columns`, `limit`, `nonzeros` for exports, and for dense shapes the exact `entries` and `estimated_bytes` as decimal strings. An expired deadline is also `resource_exhausted`, and its `details` are `{"reason": "deadline"}`. A size limit ends only its own step, while an expired deadline ends the request. Atlas tells them apart by this `reason` field, never by the message. A request whose preparation expires fails as a whole with the code `computation_limit` and the same `details`. A refusal is never reported as a zero rank or an empty matrix, and the ring stays usable for smaller requests.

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

`verify_certificate(c)` checks a certificate without the context that produced it. It first checks the record's format, then reads the claim and the witness and recomputes everything else from the hypersurface: the partial derivatives, the Hessian determinant, the decompositions and determinants of the cycles, and the arithmetic of the intersection formula. A changed value, cofactor, coefficient or prime makes the check fail.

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
print(C.valid, C.kind, C.status, C.established)               # True intersection-number conditional False
print(C.hypotheses[0]["claim"], C.hypotheses[0]["status"])    # complete_intersection declared
print(C.hypotheses[2]["claim"], C.hypotheses[2]["status"])    # decomposition checked
G = verify_certificate(N.certificate, geometric=True, seconds=60)
print(G.status, G.established, G.hypotheses[3]["claim"])      # established True projective_hypersurface_smooth
```

A check has these fields. A rank, kernel or membership certificate has no premises, so a valid one is `established`.

| Field | Meaning |
| --- | --- |
| `valid` | The certificate is well formed and its identity holds |
| `status` | `invalid`; `conditional`, when the identity holds and some premise was not checked; `established`, when the identity holds and every premise was checked; or `premise_failed`, when a checked premise is false |
| `established` | Whether this check established the complete claim, including its geometric premises |
| `scope` | The `claim`, `field` and `convention` that were checked, the `mode`, the `checks` that passed, and the `ignored` metadata |
| `hypotheses` | One entry per premise: its `claim`, `subject`, `applies_to`, `field`, `convention`, `status` and, when it failed, `reason` |
| `reason` | Why the certificate is invalid |

An intersection or relation certificate proves an identity between the classes that Theorem 1.1 assigns to the cycles. That identity is the claim only when the theorem's premises hold: $X$ is smooth, and each cycle decomposes $F$ and is a reduced complete intersection. The check recomputes every decomposition, so `decomposition` is `checked`. Each other premise is `declared` when the certificate's `hypotheses` state it with the same `claim`, `subject`, `field` and `convention`, and `assumed` otherwise. An `evidence`, `status` or similar label is never read, so editing or removing one cannot raise a status. With `geometric=True` the verifier prepares $X$ and tests each cycle exactly as `jacobian_ring` and `complete_intersection_cycle` do, and each premise becomes `checked` or `failed`. This mode computes the same Gröbner bases as the original construction.

A `subject` is a JSON pointer (RFC 6901) into the object that lists the `hypotheses`. That object is either a certificate or the result of a class, an intersection number or a relation. The pointer is `/hypersurface`, or the class specification that holds a cycle, such as `/left`, `/right/combination/1/1` or `/classes/2`. A class names its own specification `/spec`. Each of these objects holds every definition its pointers name, under the keys of a certificate:

| Field | Content |
| --- | --- |
| `hypersurface` | The equation $F$ |
| `spec`; `left` and `right`; `classes` | The class specifications of a class, an intersection number and a relation. A reference `{"id": k}` is written out as the class it names |
| `field`, `variables` | The coefficient field `QQ` and the number of coordinates |
| `convention` | The class convention, `villaflor-ci-v1` |
| `ring` | In a value's record and in each step result: the field, the ordered coordinates and the monomial order of its expressions |
| `basis_order` | In a class or a relation: the order of the basis of the middle degree that its coordinates use |

A certificate writes each polynomial as a native row in the coordinates $x_0, \ldots, x_{N-1}$. The record of a value (`N.record["result"]`, `N.result`) and the result of each step of a request write it as an expression in the coordinates of their `ring`. A result with a certificate and one without it hold the same definitions and premises for the same classes. A record identifies its hypersurface and coordinates by these definitions, never by a session name. Records from two rings with the same coordinate names therefore remain distinct when their hypersurfaces differ.

```atlas
print(N.hypotheses[3]["subject"], N.result["hypersurface"])                # /hypersurface x*y+z*w
print(N.hypotheses[0]["subject"], N.result["left"]["cycle"]["equations"])  # /left ['x', 'z']
print(N.hypotheses[0]["status"])                                           # computed_at_creation
```

The premises of a record have the status `computed_at_creation`, because the context checked each premise exactly before it created the class. A resolvable subject shows which definition a premise concerns, but resolving it checks nothing. An independent check of a premise comes only from `verify_certificate` with `geometric=True`.

**Format.** Certificates have version 1 over the field `QQ`. The verifier first checks the `kind`, the integer `version`, the `field`, the `convention` of an intersection or relation certificate and, when present, the `claim` text, which must be the claim of its kind. It then checks the type of every field, the matrix dimensions, the sparse indices and the vector lengths. The rank certificate inside a kernel certificate is checked in the same way. A kernel certificate takes its field from that rank certificate, and its own `field` must agree when present. Every other key is required or optional for its kind. An unknown key makes the certificate invalid, except `extensions`, an object that the verifier never reads and lists in `scope["ignored"]`.

Intersection and relation certificates on an odd dimensional hypersurface are invalid, including those that name only polarizations or combinations. A class specification names exactly one of `cycle`, `polarization` with the value `true`, or `combination`. A malformed certificate gives `valid` equal to `False` with a `reason`. A matrix or polynomial beyond the native size limits gives a `resource_exhausted` error instead.

`seconds=` bounds a check in either mode, including the Gröbner bases of `geometric=True`. The deadline is cooperative, as in [Prepare a Jacobian ring](#prepare-a-jacobian-ring): the verifier checks it when the check starts, after it prepares $X$ and before the premises of each cycle, and the Gröbner engine checks it between rounds. When the budget expires, `verify_certificate` raises a resource limit error whose `details` are `{"reason": "deadline"}` and returns no check. An expired check is not a verdict: it never becomes `valid` equal to `False`, `premise_failed` or a weaker status.

## Native contexts and retained results

A Jacobian ring holds one native context: the prepared hypersurface, a bounded cache of graded pieces, and the classes and multiplication maps made from it. Every value of the ring refers to the ring, so the context stays open while any of them exists, and it closes when the ring and all its values are gone. A call that is already running when a context closes finishes normally. Elements, graded pieces, intersection numbers and relations keep no native storage of their own.

A class or a multiplication map keeps its native data while its value exists. When the value is dropped, for example with `del M`, by rebinding its name or at the end of a loop iteration, its storage is returned at the next call on the same ring. Values that are still referenced are never affected, and neither are values built from them: a combination of classes has its own copy of their data. An intersection number or a relation keeps its classes as values. When it comes from a replayed record, those classes were rebuilt from their definitions as temporaries of the step (see below): they keep their data, hold no native storage, and an operation on them sends their definitions again.

Each context has retention limits: at most 4,096 live multiplication maps, 65,536 live classes, and $2^{30}$ bytes (1 GiB) of estimated storage for both together, including the rank and kernel data that maps keep. The estimate counts the stored polynomials, matrices, rank and kernel data and the limbs of large integers. It leaves out allocator overhead and the temporary FLINT and device memory of a running call, so it bounds the retained results, not the memory of the process. A new class or map beyond a limit is refused with a resource error before it is kept. Rank and kernel data are kept on a map only when they fit: a rank, nullity, kernel or certificate whose data would take the estimate above the byte limit is refused with a resource error whose `details` name the `rank cache`, the map and the estimated growth, and the map keeps the data it had. Existing values are unchanged, and dropping values, or raising a limit, makes room again.

Graded pieces are a cache. A piece of dimension 0, as in every negative degree and every degree above the socle of a smooth hypersurface, is never kept: its dimension comes from the Hilbert function and its basis is empty. Other pieces are kept up to 1,024 pieces and $2^{28}$ estimated bytes (256 MiB). When a call ends above either limit, the pieces used least recently are evicted. An evicted piece is listed again when it is needed, with the same monomials in the same order, so no map, class, coordinate vector or basis listing changes.

```atlas
x, y, z, w = coordinates("x", "y", "z", "w")
J = jacobian_ring(x^4 + y^4 + z^4 + w^4)
M = multiplication_map(J, x, 4)
print(M.rank)                       # 13
M = multiplication_map(J, x^2, 4)   # the first map is released
print(M.rank, M.shape)              # 6 (10, 19)
```

The steps of a request ([Replay and the command line](#replay-and-the-command-line)) run in one context that closes when the request ends, so a request lists only mathematical actions. Two more actions of the native context manage retention and compute nothing. The session sends them for its values, and a program that drives the native library directly can send them too. An algebra request, the command line and HTTP refuse them before any work:

| Action | Fields | Result |
| --- | --- | --- |
| `resources` | optional `limits`: `{"classes": n, "operators": n, "bytes": n, "piece_count": n, "piece_bytes": n}` | `classes` and `operators` (`live`, `issued`, `limit`, `bytes`, and the `destroyed` objects), the `temporaries_released` of `classes`, the `rank_caches` of `operators` (`count`, `bytes`, `refused`), `retained_bytes`, `byte_limit`, `pieces` (`count`, `monomials`, `bytes`, `count_limit`, `byte_limit`, `evicted`, `empty_not_kept`), `byte_estimate` (what the byte estimates count), and `contexts` (`open`, `live` and running `calls` in the process). New limits apply first; lower piece limits evict at once. |
| `release` | `class_ids`, `operator_ids`: lists of ids | Returns one reference per listed id. Lists the ids whose objects were `destroyed`, those still `referenced`, and those already `absent`. Every id is checked before any is released. |

Ids follow creation order and are never reused. An action borrows each class that it names by `{"id": k}` and never changes its references. Every other class it builds is a temporary of the action: a literal operand of `intersection` or `relations`, each part of a combination, and anything built before the action fails. A temporary takes the next id and is released when the action ends, whether it succeeds or fails. Only the class that a `class` action returns is kept, and its reply hands the caller one reference; a `class` reply for an existing id hands out one more. Each reply that creates a map also hands out one reference. So `{"id": k}` names the $k$-th class built in the context while that class is kept. Using a released id, including the id of a temporary, is an `invalid_input` error that says the class was released; such an id never names another class. The native experiment, the command line, HTTP, the worker and `algebra_request` follow the same rule, so a request gives the same results and errors on each route.

Requests saved before this rule are read unchanged, and classes are numbered as before. Earlier, the parts of a combination and the literal operands of an intersection or relation stayed alive in a native experiment until it ended, so a later step could name them by id. Such a step now fails with "The class k was released." instead of being given another meaning. To refer to a class in a later step, create it with a `class` step. A native context handle that has been closed, or that never named a context, gives the error code `invalid_handle`. A value of the session never sees this code while it exists.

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

Each value records a request that reproduces it in a fresh session. The request names the hypersurface and a list of steps, and `algebra_request` runs every step in order in one new native context. A request that builds one value returns that value: no steps give the ring, and one step gives its value. A multiplication followed by `operator_rank` and `operator_matrix` steps on operator 0, as in the record of a multiplication map, gives the map with that evidence.

```atlas
request = '{"operation":"jacobian-ring","ring":{"variables":["x","y","z","w"]},"operands":{"polynomial":"x*y+z*w","steps":[{"action":"intersection","left":{"cycle":{"equations":["x","z"],"cofactors":["y","w"]}},"right":{"polarization":true}}]}}'
N = algebra_request(request)
print(N.value, N.left.degree)  # 1 1
```

Any other request, and any request with a failed step, returns an experiment `E`. `E.steps` has one record per step that ran, `{"result": ...}` or `{"error": {"code": ..., "message": ...}}`, exactly as the command line reports them, and `E.values` has the value that each step built or acted on, or `None`. `E.complete` is true only when every step ran and succeeded, so a failed or unfinished step stays failed after a replay. `print(E.json)` gives the same record as the command line.

```atlas
request = '{"operation":"jacobian-ring","ring":{"variables":["x","y","z","w"]},"operands":{"polynomial":"x^4+y^4+z^4+w^4","steps":[{"action":"multiplication","polynomial":"0","degree":3,"source_degree":0},{"action":"operator_rank","operator":0,"kernel":true},{"action":"hessian","polynomial":true},{"action":"piece","degree":4,"basis":true,"limit":3}]}}'
E = algebra_request(request)
print(E.complete, E.values[0].shape, E.steps[1]["result"]["nullity"])  # False (16, 1) 1
print(E.steps[2]["result"]["determinant"])                            # 20736*x^2*y^2*z^2*w^2
print(E.steps[3]["error"]["code"])                                     # resource_exhausted
```

The same request runs from the shell, through the HTTP endpoint and in the algebra worker, and each of their records carries a replay script and a shell command that run the same steps in the same order. At the shell, each `--step` is one action:

```text
./atlas algebra jacobian-ring --vars x,y,z,w --poly 'x*y+z*w' \
  --step '{"action":"class","spec":{"cycle":{"equations":["x","z"],"cofactors":["y","w"]}}}' \
  --step '{"action":"intersection","left":{"id":0},"right":{"id":0}}'
```

Each action has its own fields. Atlas checks their types before it runs anything and rejects a missing field, a field of the wrong type and a field that the action does not have; the kernel checks the mathematics. Degrees and source degrees are integers, `limit` and references are nonnegative integers, and flags are `true` or `false`.

| Action | Required fields | Optional fields |
| --- | --- | --- |
| `summary`, `basis` | | |
| `piece` | `degree` | `basis` flag, `limit` on the listed basis |
| `element` | one of `polynomial`, `factors` (polynomial strings) or `combination` (`[coefficient, polynomial]` pairs) | `degree`, needed for zero; `factor_degrees` with `factors`; `certificate` flag |
| `multiplication` | `polynomial`, `source_degree` | `degree` of the multiplier, needed to keep the degree of a zero multiplier |
| `operator_rank` | `operator` | `kernel`, `certificate` and `elements` flags; `limit` on the nonzero kernel coordinates |
| `operator_matrix` | `operator` | `limit` on the nonzero entries; `dense` flag for a dense presentation |
| `class` | `spec` | `polynomials` flag, default `true` |
| `intersection` | `left`, `right` | `certificate` flag |
| `relations` | `classes`, a nonempty array | `certificate` flag |
| `hessian` | | `polynomial` flag: also return $\det \operatorname{Hess}(F)$ |

A class specification is exactly one of `{"cycle": {"equations": [...], "cofactors": [...]}}`, `{"polarization": true}`, `{"combination": [["c", spec], ...]}` or `{"id": k}`. References count from 0 within one request: `{"id": k}` is the class that the request created $k$-th, and `"operator": k` is the map built by its $k$-th `multiplication` step. A replay resolves them to the values that its own earlier steps rebuilt, never to objects of another session. A saved value never refers to another value by number: its record writes out each class and numbers only its own operator. A reference to a class or operator that does not exist fails its step. Each step reports its own result or error, and the command runs every step that the time budget allows. The optional request field `seconds` is a positive number, the allowance of the whole request described in [Prepare a Jacobian ring](#prepare-a-jacobian-ring). The step during which it expires reports `resource_exhausted` with `details` `{"reason": "deadline"}`, and the later steps are neither run nor listed, so the experiment is not `complete`. A step refused by a size limit reports its `resource` and the next step runs. The records of a replayed request and of its values keep its `seconds`. The request field `schema` is 1, the only version this release reads; any other value is rejected.
