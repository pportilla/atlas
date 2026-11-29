# Cohomology and algebraic cycles

This chapter records the state of the native cohomology work: the first release of graded Jacobian rings and complete intersection cycle classes, and the extensions that remain. It follows the phases P0–P10 of the implementation plan for Atlas cohomology and algebraic cycles, which audited revision `5aa1118`. For the functions themselves, see [Jacobian rings and algebraic cycles](../reference/cohomology.md). For their algorithms and proofs, see [the algorithm notes](../../native/cohomology-algorithms.md).

## Status

| Phase | Deliverable | State |
| --- | --- | --- |
| P0 | Baseline, contracts, benchmark manifest | Done |
| P1 | Strict native boundary, retained objects, batch execution | Done; the four older Python decisions now come from the kernel |
| P2 | Homogeneous Jacobian contexts and degree pieces | Done over $\mathbb Q$ |
| P3 | Multiplication maps, exact ranks and kernels, certificates | Done |
| P4 | Complete intersection cycles, relations and intersection numbers | Done for reduced complete intersections over $\mathbb Q$ |
| P5 | Public integration, replay and benchmarks | Done; the Singular comparison is written but has not run, because the measuring host has no Singular |
| P6 | Cyclotomic fields and Fermat characters | Not started |
| P7 | Polynomial matrices, modules and matrix factorizations | Not started |
| P8 | Deformations and families | Multiplication maps $R_d \to R_{d+e}$ only; no deformation statement |
| P9 | Periods, Betti–de Rham comparison and degenerations | Not started |
| P10 | Experiment protocol for language models | The `jacobian-ring` request already runs a list of steps in one native context; no capability manifest or discovery records |

## P0. Baseline and contracts

The plan's inventory matched the checkout at `1906fe2`. The build uses C++17 with FLINT 3.6.0 (`make check-deps`) and GCC 15.2. Before any change, `make check-native-boundary` ran its three tests and passed. The measuring host has no `Singular` executable, so comparisons with Singular are skipped and recorded as skipped, as in earlier reports.

The contracts are written down in [the algorithm notes](../../native/cohomology-algorithms.md):

- **Ownership.** Every value belongs to the polynomial ring of its hypersurface and keeps its native context alive. Values of different Jacobian rings cannot be combined.
- **Field.** $\mathbb Q$ throughout. Modular arithmetic appears only inside rank certificates.
- **Grading and basis order.** The standard monomials of each degree in decreasing grevlex order, with $x_0 > x_1 > \cdots$.
- **Outcomes.** A result is complete, or an error with the code `invalid_input`, `unsupported`, `resource_exhausted` or `internal_error`. Evidence is `exact_computation` or `exact_certificate_verified`.
- **Conventions.** Cycle classes use the identifier `villaflor-ci-v1`.
- **Certificates.** Five kinds, version 1, each checked by `verify_certificate` without the context that produced it.

## P1. Native boundary and retained computations

All mathematics of the new operations is in [jacobian_ring.cpp](../../native/jacobian_ring.cpp). The Python adapter [jacobian_ring.py](../../engine/jacobian_ring.py) contains no arithmetic except wall-clock timing. A boundary test fails if any other function of the adapter gains a binary operation, so sums, products, degrees and equality of classes all go through native requests.

A context is an RAII handle with a mutex that serializes concurrent calls. It keeps the reduced basis, the graded indices, the Hessian coefficient, the classes, the multiplication maps and the lifting basis for certificates. A whole experiment runs in one native call: an algebra request lists its steps, and the CLI, HTTP and the worker send it through one call. A `seconds` budget becomes a native deadline. A request that reaches it ends with `resource_exhausted`; an interactive interruption cannot stop a native call already running.

The plan also listed four older places where Python decided a mathematical question. Each answer now comes from the kernel:

| Place | What Python decided | Native decision |
| --- | --- | --- |
| `normal_form` in `engine/gpu_normal_form.py` | Joined the terms whose device witnesses the kernel had accepted | `atlas_monomial_remainder` reads the row itself, checks every witness, keeps the retained terms with their coefficient text and returns the membership verdict |
| `NativeBasis.contains` in `engine/groebner.py` | Treated an empty device remainder, or an empty reply from an old kernel, as membership | The device verdict above, or `atlas_groebner_contains` on the same handle; a kernel without it is unavailable |
| `WideBasis.contains` in `engine/wide_basis.py` and `WideBlockBasis.contains` in `field_wide.py` | `remainder == 0` and an empty remainder row | The `contains` operation of `atlas_wide_block` |
| `Expr.__bool__` and `Expr.__eq__` in `engine/native_polynomial.py` | Dropped zero coefficients of caller-supplied terms and constants, then compared term tuples | The affine `canonical_row` request reduces, combines and drops vanishing terms. Every value holds a kernel canonical form, so truth and equality compare kernel encodings |

The audit found one more route of the same kind: `FieldBasis.contains` in `engine/field_polynomial.py` compared a number-field remainder with zero. It now asks `atlas_groebner_contains`, and the wide `contains` operation beyond the packed range.

Every algebra entry point reaches these routes through `algebra.dispatch`: the session's `membership` and `normal_form`, `./atlas algebra`, HTTP and the worker. Number-field bases serve resolution over number fields. `NativeMembershipTests` in [the boundary tests](../../tests/test_native_math_boundary.py) send membership requests through each route, including:

- packed bases;
- exponents beyond the packed degree;
- 200-digit coefficients;
- 40 variables;
- the unit ideal;
- number fields;
- the prompt and the command line.

The remainder helpers are patched to fail, so a route that still decided from a remainder would raise. A static test bans remainder calls and comparisons with zero in the membership adapters. The device route has its own request test in [the GPU normal form tests](../../tests/test_gpu_normal_form.py).

Kernel results are decoded without another request, because they are already canonical. Terms that a caller assembles in Python cost one `canonical_row` request, and constants are cached. Measured on the host of the benchmark report:

| Caller terms | Before | After |
| --- | ---: | ---: |
| 3 terms | 4.4 µs | 15.8 µs |
| 30 terms | 18.8 µs | 86.2 µs |
| 300 terms | 174 µs | 706 µs |

The extra request does not reach resolution. Both versions ran alternately in the same checkout, in two batches of five fresh processes per equation. The table gives the median of each batch, in milliseconds, for the first call in a process and for a repeated call:

| Equation | First call, before | First call, after | Repeated, before | Repeated, after |
| --- | ---: | ---: | ---: | ---: |
| `(x+y+z)^2-z*(x-y)^2` | 26.8, 27.2 | 22.9, 26.9 | 5.3, 5.2 | 5.2, 5.2 |
| `(x+y)^2+z^3+x^3` | 58.9, 59.1 | 53.4, 59.6 | 35.8, 35.9 | 35.5, 36.1 |
| `x*y*z+x^4+y^4+z^4` | 40.7, 42.1 | 37.0, 40.8 | 18.8, 19.4 | 18.4, 19.0 |
| `x^2*y^2+z^5+x^5*y` | 199.3, 200.8 | 195.7, 198.3 | 177.0, 178.5 | 177.0, 177.3 |
| `x^2+y^3+z^7-x*y*z` | 41.4, 40.7 | 36.5, 40.9 | 17.9, 17.8 | 17.8, 17.8 |

Every case gave the same charts. Repeated calls agree within 3%. First calls differ less between versions than between batches.

The commands run for P1:

```text
make groebner                                  # no warnings
make check-native-boundary                     # the whole module now: 11 tests, OK (the number-field test skips without SymPy)
make test-gpu                                  # 39 tests, OK, 4 skipped; OpenCL on an RTX 5060 Ti
make -C native -f groebner.mk test-verify      # all native verifier tests pass
python3 -m unittest discover -s tests          # 1770 tests; see below
```

The full suite ran with SymPy 1.14.0, NumPy and jsonschema from `requirements-test.txt` in a separate virtual environment. It ran 1770 tests and skipped 102. The only failure was `test_resolve_supervisor`'s borrowed-worker test, whose five subtests fail under that environment's interpreter. The test passes under the system Python, and it copies only engine files that P1 does not change. Under the system Python, which has `markdown-it-py`, the documentation site tests pass.

## P2–P4. Graded Jacobian rings and cycle classes

| Operation | Native implementation | Supported scope |
| --- | --- | --- |
| Prepare $F$ | Exact derivatives, Euler check, reduced grevlex basis, pure-power smoothness test, Hilbert series check | Homogeneous $F$ over $\mathbb Q$, degree $\ge 2$, 2–32 coordinates; diagonal $F$ by a checked shortcut |
| Graded pieces | Dimensions from the Hilbert series; bases by bounded enumeration of one degree | Any degree; listings capped at $5\cdot10^7$ visited exponent vectors |
| Classes and products | Scale-preserving normal forms | Homogeneous polynomials of the ring |
| Multiplication maps | Normal forms of monomial times multiplier, sparse columns | Any source degree |
| Rank and kernel | Modular full-rank certificate, or exact echelon form with a minor certificate | Dense eliminations up to $1.6\cdot10^7$ entries |
| Socle pairing | $\det\operatorname{Hess}(F)$ modulo $J_F$ by reduced Laplace expansion | Smooth $F$ |
| Cycle classes | Decomposition check, complete intersection and reducedness by bases, $\det\operatorname{Jac}(H)$ | Reduced complete intersections on smooth $F$ with $n$ even |
| Intersections and relations | Corollary 8.1 and the kernel of the class matrix | Rational combinations of supported cycles and $\theta^{n/2}$ |
| Membership cofactors | Tracked homogeneous Buchberger algorithm, on request | Smooth $F$; cost grows with the basis |

The fixtures of the plan pass in [test_jacobian_ring.py](../../tests/test_jacobian_ring.py), each against an independent reference:

- the quadric rulings, with $L_1^2 = L_2^2 = 0$, $L_1\cdot L_2 = 1$, $\theta^2 = 2$ and primitive parts $\mp\frac12$;
- the Fermat quartic surface, with dimensions $1, 19, 1$ and products equal to exponent truncation;
- the Fermat sextic fourfold, with dimensions $1, 426, 1751, 426, 1$ and a degree-12 basis of 1751 bounded monomials;
- the four split diagonal planes, with ranks $1, 1, 6, 19$, kernels $18, 19, 84, 407$ and self-intersections $-2, 3, 7, 21$;
- the non-diagonal sextic fourfold with two disjoint planes, $Z^2 = W^2 = 21$ and $Z\cdot W = 0$;
- the bad-prime matrix $\operatorname{diag}(1,2)$ and rational denominators;
- the ambient linear section, with $D_Z = 0$ and class $\theta$;
- equivalent decompositions of one cycle;
- three planes of the Fermat cubic fourfold that add up to $\theta^2$;
- failure and tampering cases: a singular $F$, a nonhomogeneous $F$, wrong degrees, a false decomposition, a nonreduced complete intersection, altered cofactors, values, coefficients, primes, conventions and versions, an incompatible request schema, and budgets.

## P5. Public integration

| Entry point | Route |
| --- | --- |
| Prompt and scripts | `jacobian_ring`, `multiplication_map`, `complete_intersection_cycle`, `intersection_number`, `class_relations` and `verify_certificate`, registered in `engine/session.py`, with help cards for every value type |
| Command line | `./atlas algebra jacobian-ring --vars … --poly … --step JSON …` |
| HTTP and worker | The `jacobian-ring` operation of `/api/algebra` |
| Replay | Every value records a request with `schema: 1`; `algebra_request` replays it in a fresh context and rejects other schemas |

The commands run for this release:

```text
make groebner                         # no warnings with -Wall -Wextra -Wpedantic
make -C native -f groebner.mk test-verify   # all native verifier tests pass
make check-native-boundary            # 4 tests, OK, including the new adapter test
make test-cohomology                  # 16 Jacobian ring tests and the boundary tests, OK
python3 -m unittest tests.test_function_reference tests.test_documented_examples tests.test_docs_site
python3 benchmarks/jacobian_ring.py --trials 5 --output benchmarks/jacobian-ring-ryzen-7800x3d.json
```

The session, help, workspace, replay, command-line and HTTP suites that these changes touch also pass: 223 tests, with 2 skipped. On this host `tests.test_absolute_factorization` cannot be imported, because its independent oracle needs `sympy`, which is not installed. The full `make test` was not run.

[Benchmark report](../../benchmarks/jacobian-ring.md)

## Limits found

- **Dense equations.** For a random dense sextic fourfold, the exact reduced basis of $J_F$ did not finish within the 30-second budget. A random dense quartic fourfold takes about 1.7 seconds and its basis coefficients reach 4,426 digits. A multiplication map from degree 4 to degree 10 then has entries of about 4,000 digits and takes about 10 seconds. Structured equations, whether diagonal, split diagonal or Thom–Sebastiani, take milliseconds.
- **Fields.** A cycle whose equations need a number field is not accepted.
- **Cycles.** Nonreduced complete intersections are refused rather than counted with multiplicity.
- **Cancellation.** Only a deadline can stop a native computation.

## Next work

1. **Modular smoothness and Hilbert-driven bases.** A reduced basis of $J_F$ modulo a prime with a pure power of every coordinate shows that the Macaulay resultant of the partial derivatives is nonzero modulo that prime, and hence over $\mathbb Q$. That would certify smoothness for dense equations without the rational basis. The known Hilbert series $(1-t^{d-1})^N$ could then drive [`Engine::compute_homogeneous`](../../native/groebner.hpp).
2. **Triton runs of the device membership route.** `make test-gpu` passes on the OpenCL device of the measuring host. That host has no PyTorch or Triton, so run `make test-triton` where they are installed.
3. **P6.** Start with exact integer enumeration of Fermat characters and their unit-group orbits, following §2 of Duque Franco–Villaflor Loyola. Compare an exhaustive count with the optimized one, and the bidegree histogram with the graded dimensions computed here.
4. **P7.** Add polynomial matrices with shifts and the verifier for $AB = BA = F\cdot I$ over $S$, then the Koszul resolution of $\mathbb Q[x,y]/(x,y)$.
5. **Cycles over number fields.** Accept a cycle whose equations need a number field, keeping its rational Betti class.
