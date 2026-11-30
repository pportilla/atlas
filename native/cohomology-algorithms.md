# Jacobian rings and cycle classes

How can a computer find the class of an algebraic cycle in the middle cohomology of a hypersurface and decide that two such classes are related? For a smooth hypersurface $X = \{F = 0\} \subset \mathbb P^{n+1}$, Griffiths' residue theory identifies the primitive Hodge pieces of $H^n(X, \mathbb C)$ with graded pieces of the Jacobian ring $R_F = \mathbb Q[x_0, \ldots, x_{N-1}]/J_F$, $N = n + 2$. For a complete intersection cycle with an explicit decomposition of $F$, Villaflor Loyola's theorem gives its class as an element of that ring. This chapter describes how [jacobian_ring.cpp](jacobian_ring.cpp) computes these objects exactly, what each result proves and where the implementation stops. [Session functions](../docs/reference/cohomology.md)

## A prepared hypersurface

A context is prepared once per polynomial and owns every later object: graded bases, multiplication maps, classes and lifts. Preparation checks that $F$ is nonzero and homogeneous of degree $d \ge 2$ in $N \ge 2$ coordinates, computes $\partial_i F$ with exact rational coefficients, and checks Euler's identity $dF = \sum_i x_i\, \partial_i F$.

The reduced grevlex basis of $J_F$ comes from the same engine as every other basis in Atlas ([`Engine::compute`](groebner.cpp)). When $F = \sum_i c_i x_i^d$ with every $c_i \neq 0$, the ideal is $(x_0^{d-1}, \ldots, x_{N-1}^{d-1})$, whose generators form the reduced basis by the product criterion; Atlas recognizes this family by scanning the terms of $F$ and skips the engine. When every basis element is a monomial, a normal form drops the terms divisible by a leading monomial.

**Smoothness.** In characteristic zero Euler's identity puts $F$ in $J_F$, so the singular locus of $X$ is the projective zero set of $J_F$. By the Nullstellensatz this set is empty over $\overline{\mathbb Q}$ exactly when $R_F$ is finite dimensional. That happens exactly when the leading monomials of a Gröbner basis contain a pure power of every coordinate [CLO, Ch. 5 §3, Thm. 6]. Atlas decides smoothness this way and records the pure powers it found. Otherwise the Hilbert series of the leading ideal gives the Krull dimension $k$ of $R_F$, and the singular locus has projective dimension $k - 1$.

For a smooth $X$ the $N$ partial derivatives form a regular sequence of forms of degree $d - 1$. The Hilbert series is then $((1 - t^{d-1})/(1 - t))^N$ [Mac, Thm. 2.1], with socle in degree $N(d-2)$ spanned by $\det \operatorname{Hess}(F)$. Atlas checks that the leading ideal has exactly this numerator, $(1 - t^{d-1})^N$; a disagreement is reported as an internal error. A hypersurface with no pure power for some coordinate is never given these formulas.

## Graded pieces and normal forms

The dimension of $(R_F)_k$ is the coefficient of $t^k$ in the Hilbert series of the leading ideal, and Atlas computes it without listing the piece. A basis is listed only for a requested degree. The standard monomials of degree $k$ are enumerated inside the box $e_i < a_i$ given by the pure powers $x_i^{a_i}$, keeping those that no leading monomial divides. The count must equal the Hilbert function. The basis is sorted in decreasing grevlex order with $x_0 > x_1 > \cdots$; the coordinates of a class refer to this order. A listing that would visit more than $5 \cdot 10^7$ exponent vectors is refused.

A polynomial $P$ of degree $k$ is reduced by the basis with its scale kept: the engine stores $P = cP'/e$ with $P'$ primitive, and the normal form is returned as an exact rational polynomial. Its terms are standard monomials of degree $k$, and their coefficients are the coordinates of the class of $P$. The rational scalar is never dropped, so $f$ and $2f$ have different coordinates although $(f) = (2f)$.

The product of two classes is the class of the product of their normal forms. The socle coefficient of a class of degree $N(d-2)$ is $c$ with $P \equiv c \det \operatorname{Hess}(F)$. Atlas computes $\det \operatorname{Hess}(F)$ modulo $J_F$ by Laplace expansion over column subsets, reducing every partial minor, and checks that the result is a nonzero multiple of the socle monomial.

## Multiplication maps and certified ranks

The matrix of $m_P\colon (R_F)_a \to (R_F)_{a+e}$ has one column per standard monomial $m$ of degree $a$: the coordinates of $m \cdot \operatorname{NF}(P)$. With a monomial basis the product is formed and filtered by exponents directly.

A rank $r$ is accepted only with a matching lower and upper bound.

- **Lower bound.** Choose $r$ columns $J$ and $r$ rows $I$. If $\det A[I, J] \not\equiv 0 \pmod p$ for a prime $p$ dividing none of its denominators, then $\det A[I, J] \neq 0$, because reduction modulo $p$ is a ring homomorphism on the $p$-integral rationals. Hence $\operatorname{rank} A \ge r$.
- **Upper bound.** $A = A[:, J]\, B$ for an $r \times n$ matrix $B$, checked over $\mathbb Q$; when $r$ equals the number of rows, the bound is immediate and $B$ may be omitted. For full column rank, $B$ is the identity.

The search first reduces the whole matrix modulo a 62-bit prime. If that rank equals $\min(\text{rows}, \text{columns})$, its pivots give $I$ and $J$, and no exact elimination is needed. Otherwise Atlas computes the reduced row echelon form over $\mathbb Z$ after clearing row denominators ([`fmpz_mat_rref`](https://flintlib.org/doc/fmpz_mat.html)), takes $B$ from it and $I$ from the echelon form of $A[:, J]^T$, and then finds a prime for the minor. Both searches allocate only after the full shape of the matrix has passed the dense budgets of [Resource limits and deadlines](#resource-limits-and-deadlines), so the full-rank shortcut cannot bypass them.

A kernel basis is read from $B$: for each non-pivot column $f$, the vector with $1$ at $f$, $-B_{tf}$ at the pivot $J_t$, and $0$ elsewhere. The check multiplies $AK = 0$, confirms the identity on the non-pivot coordinates, which proves independence, and confirms the count $n - r$ with the rank certificate. The diagonal matrix $\operatorname{diag}(1, 2)$ has rank one modulo 2. A certificate whose prime is 2 therefore fails, while the prime $3$ certifies rank two.

## Complete intersection cycles

Let $n = 2p$ and $F = \sum_{i=1}^{p+1} f_i g_i$. Theorem 1.1 of [Vil] states that if $X$ is smooth and $Z = V(f_1, \ldots, f_{p+1})$ is a complete intersection in $\mathbb P^{n+1}$ whose ideal the $f_i$ generate, then

$$[Z] = \frac{\deg Z}{d}\, \theta^p - \frac{p!}{d}\left(\omega_{D_Z}\right)^{p,p}, \qquad \omega_P = \operatorname{res} \frac{P\, \Omega}{F^{p+1}}, \qquad D_Z = \det \operatorname{Jac}(f_1, g_1, \ldots, f_{p+1}, g_{p+1}).$$

The rows of the Jacobian matrix follow this order and its columns are $x_0, \ldots, x_{N-1}$; $\deg D_Z = (p+1)(d-2)$. Before applying the formula Atlas checks:

1. the identity $F = \sum_i f_i g_i$ over $\mathbb Q$, and that each $f_i$ is homogeneous with $1 \le \deg f_i \le d$ and each $g_i$ is zero or homogeneous of degree $d - \deg f_i$;
2. that $S/(f_1, \ldots, f_{p+1})$ has Krull dimension $p + 1$, read from the Hilbert series of a reduced basis. Then the $f_i$ form a regular sequence, $Z$ has projective dimension $p$, and its multiplicity is $\prod_i \deg f_i$, which Atlas also checks;
3. that $Z$ is reduced. The $(p+1)$-minors of $\operatorname{Jac}(f_1, \ldots, f_{p+1})$ together with the $f_i$ cut a set of dimension less than $p + 1$, so $Z$ is smooth at the generic point of each component. In characteristic zero a complete intersection with this property is reduced, since it is Cohen–Macaulay and generically reduced.

A complete intersection that fails the third check is reported as unsupported. Its reduced support has a different class, and this implementation does not apply the theorem to the fundamental cycle of a nonreduced scheme.

A class stores the raw sum $D_\delta = \sum_i n_i D_{Z_i}$ and the degree $\deg \delta = \sum_i n_i \deg Z_i$ of a rational combination $\delta = \sum_i n_i Z_i$. Its ambient coefficient is $\deg \delta / d$ and its primitive representative is $-(p!/d)\, D_\delta$. The polarization $\theta^p$ is the class of a linear section, with $D = 0$ and degree $d$.

**Intersections.** Corollary 8.1 of [Vil] gives, for combinations of complete intersection cycles, $\delta \cdot \mu = (\deg \delta \deg \mu - c\,(d-1)^N)/d$ with $D_\delta D_\mu \equiv c \det \operatorname{Hess}(F)$ modulo $J_F$. Atlas computes $c$ in the one-dimensional socle. The quadric surface $x_0x_1 + x_2x_3$ fixes the signs: with $H = (x_0, x_1, x_2, x_3)$ and $(x_0, x_1, x_3, x_2)$, the two rulings have $D = 1$ and $D = -1$, and the formula gives $L_1^2 = L_2^2 = 0$, $L_1 \cdot L_2 = 1$ and $\theta^2 = 2$. For the split diagonal hypersurface $\sum_{i=0}^{p} (x_{2i}^d - x_{2i+1}^d)$, the self-intersection of the plane $V(x_0 - x_1, \ldots, x_{2p} - x_{2p+1})$ agrees with $(1 - (1-d)^{p+1})/d$, the top Chern class of its normal bundle.

**Relations.** $\sum_j c_j [Z_j] = 0$ exactly when $\sum_j c_j \deg Z_j = 0$ and $\sum_j c_j D_{Z_j} \in J_F$. The second condition follows from the Griffiths isomorphism between $(R_F)_{(p+1)(d-2)} \otimes \mathbb C$ and $H^{p,p}(X)_{\mathrm{prim}}$. Atlas forms the matrix whose column $j$ is $\deg Z_j$ followed by the coordinates of $D_{Z_j}$, and returns its kernel with a kernel certificate. A linear dependence over $\mathbb Q$ of rational vectors is the same as over $\mathbb C$, so these relations hold in $H^{2p}(X, \mathbb Q)$.

## Certificates

| Kind | Proves | Checked by |
| --- | --- | --- |
| `matrix-rank` | $\operatorname{rank}_{\mathbb Q} A = r$ | $A = A[:, J]B$, or $r$ equal to the number of rows without $B$, and $\det A[I, J] \not\equiv 0 \bmod p$ for a prime $p$ dividing no denominator of the minor |
| `matrix-kernel` | $K$ is a basis of $\ker A$ | The rank certificate, $AK = 0$, and identity coordinates off the pivots |
| `jacobian-membership` | $T \in J_F$ | $T = \sum_i a_i \partial_i F$, with the derivatives recomputed from $F$ |
| `intersection-number` | $\delta \cdot \mu = v$ | The decompositions and determinants recomputed, $D_\delta D_\mu - c \det \operatorname{Hess}(F) = \sum_i a_i \partial_i F$, and $v = (\deg \delta \deg \mu - c(d-1)^N)/d$ |
| `class-relation` | $\sum_j c_j [Z_j] = 0$ | $\sum_j c_j \deg Z_j = 0$ and the membership of $\sum_j c_j D_{Z_j}$ |

The verifier takes the certificate alone. It never reruns a search, only exact polynomial and matrix arithmetic. Cofactors come from a homogeneous Buchberger algorithm over $\mathbb Q$ that records each basis element as a combination of the $\partial_i F$, and from division of the target by that basis with its quotients recorded. The lift is computed only when a certificate is requested. Before Atlas returns a certificate, it checks the certificate with the same verifier.

**Format.** A certificate is checked over $\mathbb Q$ against schema version 1 before any arithmetic. The verifier requires the `kind`, an integer `version` equal to 1, the `field` `QQ` and, for intersections and relations, the convention `villaflor-ci-v1`. A `claim` text is optional, but a present one must be the claim of the kind. Every key must be required or optional for its kind. An unknown key could carry a conflicting claim, so it rejects the certificate; only an `extensions` object is allowed and never read. The checker then validates every field type, the matrix dimensions, the strictly increasing sparse indices below their lengths, the rank against the matrix size, the pivot and coefficient counts, the cofactor count and a prime below $2^{64}$. The rank certificate inside a `matrix-kernel` certificate passes the same checks. Its kind, version and field define the kernel's field; an outer `field`, absent from older kernel records, must agree. A malformed record is invalid with a reason, never an internal error.

**Parity and class specifications.** Under `villaflor-ci-v1` a class of a middle dimensional cycle exists only for even $n$. An `intersection-number` or `class-relation` certificate with an odd number of coordinates is therefore invalid before its classes are read, even when they are polarizations or combinations; without this, $\theta \cdot \theta = 3$ on the cubic curve $x_0^3 + x_1^3 + x_2^3$ would verify. A membership certificate has no parity condition. A class specification names exactly one of `cycle` (exactly `equations` and `cofactors`), `polarization` (the value `true`) or `combination` (nonempty `[coefficient, class]` pairs), and a context also accepts `id`. The context and the verifier share this check (`spec_kind`).

**Scope.** An intersection or relation certificate proves the identities above for the classes that Theorem 1.1 assigns to the cycles. The theorem's premises are the smoothness of $X$ and, for each cycle, the decomposition of $F$, that $Z$ is a complete intersection, and that it is reduced. A context checks all of them before it creates a class. Its exported `hypotheses` list each premise with `field`, `convention`, the status `computed_at_creation`, and a `subject`, a JSON pointer to the definition it concerns: `/hypersurface` for smoothness, or the class specification that holds the cycle (`/left`, `/classes/2/combination/0/1`, `/spec`). The verifier derives the premises from the certificate itself. It recomputes each decomposition (`checked`). Each other premise is `declared` only when the certificate states it with the same claim, subject, field and convention, and `assumed` otherwise; labels such as `evidence` or `status` are never read. In the `geometric` mode it prepares $X$ and tests each cycle with the code a context uses, so each premise becomes `checked` or `failed`. The result separates `valid`, the structure and identity, from `established`, which also requires every premise to be checked. Its `status` is `invalid`, `conditional`, `established` or `premise_failed`. The result also gives the `scope`: claim, field, convention, mode, the checks that passed, and ignored metadata.

## Evidence and outcomes

Each result is either complete or an error with one of the codes `invalid_input`, `unsupported`, `resource_exhausted` or `internal_error`. The evidence field is `exact_computation` for a result obtained by exact arithmetic through the Gröbner engine, and `exact_certificate_verified` when an exported certificate has passed its check. For an intersection or a relation this evidence concerns the identity; the status of each geometric premise is in `hypotheses`. A time budget (`seconds`) or a size limit produces `resource_exhausted`. A refused listing or elimination is never reported as an empty piece or a zero rank.

## Resource limits and deadlines

Every dense matrix in [jacobian_ring.cpp](jacobian_ring.cpp) is created through an owner that first calls one guard, `reserve_dense`, and that releases the matrix on every exit, including an expired deadline or a refused budget. The guard computes the number of entries and the estimated bytes as exact integers, so a shape whose product wraps a 64-bit word is refused like any other. Before a step allocates anything, it checks all the matrices it keeps at once.

| Step | Dense storage | Checked before allocation |
| --- | --- | --- |
| Modular full-rank search | the residue matrix, then $A[:, J]$ and its transpose | two matrices of the shape of $A$ |
| Exact echelon form | the integer matrix, its echelon form, the transposed pivot columns and their echelon form | four matrices of the shape of $A$ |
| Minor of a rank certificate | $A[I, J]$ modulo $p$ | one $r \times r$ matrix |
| Certificate check | one dense column of length rows for each column of $A$ | the shape of $A$ |
| Dense export (`M.matrix`, `"dense": true`) | every entry, expanded by the caller | the dense presentation budget |
| Sparse export | the nonzeros | the sparse nonzero budget |

The defaults are $1.6 \cdot 10^7$ entries for one dense matrix, $5.12 \cdot 10^8$ estimated bytes for the matrices of one step, $1.6 \cdot 10^7$ nonzeros for one sparse export and $1.6 \cdot 10^7$ entries for one dense presentation. The byte estimate counts one machine word per entry. An fmpz entry larger than a word owns further limbs, and the FLINT routines and the device layer keep temporaries of their own, so the estimate bounds the matrices that Atlas allocates, not the total memory of exact arithmetic. A sparse identity of any size passes the sparse budget, but it is not permission to materialize its zero entries: its dense forms meet the shape budgets like any other matrix. A refusal is a `resource_exhausted` error whose `details` give the `resource`, the `operation`, `rows`, `columns`, the `limit` and, for dense shapes, the exact `entries` and `estimated_bytes`.

Deadlines are cooperative. The kernel checks the deadline right after each dense allocation, before and after each echelon form and determinant, at the start and the end of a lift, every 1024 steps of the lift and of the other long loops, and between the rounds of the Gröbner engine. A single FLINT or device call is not interrupted, so a request can overrun its budget by the duration of the longest such call.

**Failure recovery.** A failed request leaves no partial object in its context. Graded pieces and multiplication maps are stored only once complete. The lifting basis behind membership certificates is built in a local owner and published only when it is complete, so a request that expires while building it leaves no basis behind and the next request builds it again. No exception crosses the C interface: each one becomes a JSON error.

**Test hooks.** `atlas_jacobian_testing` lowers the budgets, arms an expiry after the $n$-th dense allocation or at the $n$-th step of a lift, asks the guard about a shape without allocating it, and reports how many dense matrices are live. It does nothing unless `ATLAS_JACOBIAN_TESTING=1` is set in the environment, and ordinary requests cannot reach it. [tests/test_jacobian_resources.py](../tests/test_jacobian_resources.py) and [test_jacobian_resources.cpp](test_jacobian_resources.cpp) use it.

## Contexts, handles and retained storage

Nothing in this section is mathematical. It describes how the C interface of [jacobian_ring.cpp](jacobian_ring.cpp) owns contexts and what a context keeps.

**Handles.** `atlas_jacobian_open` returns an opaque token, not an address ([handle_registry.hpp](handle_registry.hpp)). Its top byte names the kind of object and its low 56 bits are a serial number that is never issued twice. Calls look the token up in a registry and never dereference it. A null, foreign, wrong-kind or closed handle therefore gives the error code `invalid_handle`, and a closed handle cannot name a later context, even one that reuses an address. `atlas_jacobian_release` returns −1 for such a handle, and `atlas_jacobian_close` ignores it, so closing twice is harmless.

**Close and call.** A call is admitted when it takes a strong reference to the context under the registry lock. It then releases that lock and takes the context lock, which serializes the calls on one context. `atlas_jacobian_close` removes the registry entry: calls admitted before it finish normally, later calls get `invalid_handle`, and the context with everything it retains is destroyed when the last admitted call returns. This protection is native and does not depend on the Python GIL.

**Lock order.** The registry lock and the release queue's lock are leaves: nothing else is locked or computed while either is held. A call holds the context lock while it computes and may take a leaf lock briefly under it. The registry lock is held across `fork`, so a child process never inherits it locked.

**Errors and replies.** No exception leaves an entry point. Locking, allocation, parsing, computation and serialization errors become an error reply with one of the codes of [Evidence and outcomes](#evidence-and-outcomes), or `invalid_handle`. If a reply cannot be serialized, the entry point returns a fixed `resource_exhausted` reply. The library owns each reply string. It stays valid until the next call, experiment or verification on the same thread, and the text of `atlas_jacobian_error` stays valid until the next open on that thread. The Python binding copies both on return.

**Retained objects.** A context keeps its prepared basis, each listed graded piece and the classes and multiplication operators it created. Classes and operators are kept by id. Ids follow creation order and are never reused, and they have reference counts. A reply that creates an object hands its caller one reference, and so does a `class` reply for an existing id. The `release` action, or `atlas_jacobian_release`, returns one. An object is destroyed with its last reference or with its context. Every class stores its own raw determinant and specification, so a combination does not depend on its parts. A Python value returns its reference when it is finalized. The finalizer calls `atlas_jacobian_release`, which only queues the ids under a leaf lock and never waits for the context lock. A finalizer that runs inside a call on the same context therefore cannot deadlock. The next call on the context applies the queue and ignores ids that are no longer live.

**Accounting and limits.** Each context counts its live classes and operators and estimates their bytes. The estimate includes inline structures, arrays, polynomial terms, sparse columns, rank and kernel data and the limbs of large integers, but not allocator overhead. By default at most 4,096 live operators, 65,536 live classes and $2^{30}$ estimated bytes for the two together are retained. A `class` or `multiplication` action is checked against these limits before it builds its object, and every new object is checked again before it is published. A refusal is a `resource_exhausted` error that leaves every existing object unchanged. Rank and kernel data that an operator gains later are counted from then on and can take the total above the byte limit. New objects are then refused until enough is released. The `resources` action reports the accounting together with the open handles, live contexts and running calls of the process, and can change the limits. Graded pieces are reported but not limited: they are reused by later calls and live until the context closes.

**Exponents.** A graded piece indexes its standard monomials by keys that hold every byte of every exponent ([monomial_index.hpp](monomial_index.hpp)), and listing a piece reports a repeated monomial as an internal error. Packed routes keep their own bounds: reduction by a basis that is not monomial, and the Hilbert numerator, accept exponents and degrees up to 32,767. Beyond that bound they give `resource_exhausted` before any coordinates are returned. With a monomial basis, the coordinates of $z^{98301}$ in $\mathbb Q[x, y, z]/(x)$ are the unit vector at index 98,301 of its degree piece. Atlas checks this in [test_jacobian_lifetime.cpp](test_jacobian_lifetime.cpp) and in `tests/test_jacobian_lifetime.py`.

## Scope and limits

- **Coefficients.** The equations and every computation are over $\mathbb Q$. Modular arithmetic appears only inside the rank certificate and does not change the field of any result.
- **Hodge theory.** $R_F$ gives the complex Hodge pieces of primitive cohomology, not a rational Betti basis. A rational coordinate vector of $(R_F)_k$ is not, by itself, a rational class; cycle classes are rational because they come from cycles.
- **Cycles.** Only reduced complete intersections given by an explicit decomposition of $F$ are supported. Atlas does not search for cycles, and it does not decide whether a rational class of type $(p, p)$ is algebraic.
- **Cost.** All bases are exact over $\mathbb Q$. For a random dense quartic fourfold the reduced basis of $J_F$ has 205 elements with coefficients of up to 4,426 digits. It takes about 1.7 seconds, and a multiplication map from degree 4 to degree 10 has entries with about 4,000 digits. For a random dense sextic fourfold the basis did not finish within two minutes. Diagonal, split diagonal and Thom–Sebastiani equations, such as $\sum_i (x_{2i}^5 x_{2i+1} + x_{2i} x_{2i+1}^5)$, take milliseconds. [Measurements](../benchmarks/jacobian-ring.md)

## References

- [CLO] D. Cox, J. Little, D. O'Shea, *Ideals, Varieties, and Algorithms*, 4th ed., Springer, 2015.
- [Mac] F. S. Macaulay, *The Algebraic Theory of Modular Systems*, Cambridge, 1916; see also Theorem 2.1 of [Vil].
- [Vil] R. Villaflor Loyola, *Periods of complete intersection algebraic cycles*, Manuscripta Math. (2021), [arXiv:1812.03964](https://arxiv.org/abs/1812.03964), Theorems 1.1, 1.2 and Corollary 8.1.
- [DV] J. Duque Franco, R. Villaflor Loyola, *On fake linear cycles inside Fermat varieties*, [arXiv:2112.14818](https://arxiv.org/abs/2112.14818), §2, for the character description of Fermat varieties, which Atlas does not yet implement.
