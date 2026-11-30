# Cohomology and algebraic cycles

This chapter records the state of the native cohomology work: the first release of graded Jacobian rings and complete intersection cycle classes, and the extensions that remain. It follows the phases P0–P10 of the implementation plan for Atlas cohomology and algebraic cycles, which audited revision `5aa1118`. For the functions themselves, see [Jacobian rings and algebraic cycles](../reference/cohomology.md). For their algorithms and proofs, see [the algorithm notes](../../native/cohomology-algorithms.md). A later audit of revision `e9b0f76` led to a corrective release of the P0–P5 core; see [Corrective release](#corrective-release). A review of that release led to the [follow-up release](#follow-up-release) for budgets, ownership, retention and record provenance.

## Status

| Phase | Deliverable | State |
| --- | --- | --- |
| P0 | Baseline, contracts, benchmark manifest | Done |
| P1 | Strict native boundary, retained objects, batch execution | Done; the four older Python decisions now come from the kernel. Handles are validated (F8), temporaries are scoped to their action (R2), and retained objects and caches are bounded (F8, R3) |
| P2 | Homogeneous Jacobian contexts and degree pieces | Done over $\mathbb Q$; lossless monomial indexing (F7) |
| P3 | Multiplication maps, exact ranks and kernels, certificates | Done; certificate schemas checked natively (F1), typed zero multipliers (F3), dense allocations guarded (F5) |
| P4 | Complete intersection cycles, relations and intersection numbers | Done for reduced complete intersections over $\mathbb Q$; checks report which premises they verified (F2) |
| P5 | Public integration, replay and benchmarks | Done; every action replays with its evidence (F4) under one request budget (R1), records resolve their premises (R4), and the protocol 2 benchmark agrees exactly with Singular, which is still faster on `std` for small structured inputs (F10) |
| P6 | Cyclotomic fields and Fermat characters | Not started |
| P7 | Polynomial matrices, modules and matrix factorizations | Not started |
| P8 | Deformations and families | Multiplication maps $R_d \to R_{d+e}$ only; no deformation statement |
| P9 | Periods, Betti–de Rham comparison and degenerations | Not started |
| P10 | Experiment protocol for language models | The `jacobian-ring` request already runs a list of steps in one native context; no capability manifest or discovery records |

## P0. Baseline and contracts

The plan's inventory matched the checkout at `1906fe2`. The build uses C++17 with FLINT 3.6.0 (`make check-deps`) and GCC 15.2. Before any change, `make check-native-boundary` ran its three tests and passed. The release found no `Singular` executable, so its comparisons with Singular were skipped and recorded as skipped. Singular 4.4.1 is now installed at `/usr/bin/Singular`, and the protocol 2 benchmark of the corrective release compares with it.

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

## Corrective release

An audit of `e9b0f76` found gaps in the P0–P5 core: certificate metadata, the scope of verification, grading, replay, allocation, failure recovery, indexing and native lifetimes. The release `f4a325e` repairs them as work packages F1–F10, with the same exact rational algorithms and the same ownership rules. Every repair is in [jacobian_ring.cpp](../../native/jacobian_ring.cpp), apart from structural request checks and presentation in [jacobian_ring.py](../../engine/jacobian_ring.py).

| Package | Repair | Tests |
| --- | --- | --- |
| F1 | Before any arithmetic, the verifier checks the kind, integer version, field `QQ`, claim and every key of a certificate, including the rank certificate inside a kernel certificate. Unknown keys invalidate it, except `extensions`. A `GF(2)` relabelling, a tampered nested certificate, bad indices and wrong lengths are invalid, never crashes | [test_jacobian_certificates.py](../../tests/test_jacobian_certificates.py), including 600 seeded mutations |
| F2 | Intersection and relation certificates need even dimension, even when every class is a polarization. A class specification has exactly one form. A check reports `status`, `established`, `scope` and each premise as `checked`, `declared`, `assumed` or `failed`. Values report `computed_at_creation`, and smoothness of $X$ is listed. Labels never raise a status, and `geometric=True` rechecks the premises natively | Same file; [test_jacobian_nonlinear.py](../../tests/test_jacobian_nonlinear.py) |
| F3 | A multiplier keeps its declared degree through the request, the record and replay. A nonzero polynomial of another degree is refused natively, and degree sums are checked for overflow | [test_jacobian_operators.py](../../tests/test_jacobian_operators.py) |
| F4 | Every one of the eleven actions has a structural schema and replays in order, with failed steps kept failed. Operator records list their evidence requests; a record is a fresh view and reading it computes nothing | Same file; the nonlinear fixture's script and shell replays |
| F5 | One overflow-safe guard runs before every dense allocation, with separate dense-shape and sparse-nonzero budgets. Refusals are `resource_exhausted` with `details`. Dense presentation is checked natively before any entry is sent | [test_jacobian_resources.py](../../tests/test_jacobian_resources.py), [test_jacobian_resources.cpp](../../native/test_jacobian_resources.cpp) |
| F6 | FLINT temporaries are RAII owners. The lifting basis and the cached rank are published only after they are complete, and no exception crosses the C ABI. Deterministic fault injection needs `ATLAS_JACOBIAN_TESTING=1` | Same files; valgrind found no errors |
| F7 | Graded pieces index monomials by every byte of each exponent. Duplicates raise an internal error. $J(z^{32767})^3$ over $x^2$ has its coordinate at index 98,301, where it used to land at 32,765 | [test_jacobian_lifetime.py](../../tests/test_jacobian_lifetime.py), [test_jacobian_lifetime.cpp](../../native/test_jacobian_lifetime.cpp) |
| F8 | Contexts sit behind 64-bit tokens that are never reissued. Null, stale and wrong-kind handles give `invalid_handle`, and close is idempotent. Classes and operators are reference counted, with per-context limits, the `resources` and `release` actions, and release when a session value is dropped | Same files; a ThreadSanitizer stress of the registry ran clean |
| F9 | `operator_rank` with `elements` returns checked element records, so `M.kernel` costs one native request, not one per vector | [test_jacobian_operators.py](../../tests/test_jacobian_operators.py) |
| F10 | The nonlinear fixture on $x_0^4 - x_1^4 + x_2^4 - x_3^4 + x_4^4 - x_5^4$: the cycle has degree 8 and raw determinant $512\,x_0\cdots x_5$, the map from degree 4 to 10 has rank 15 and nullity 75, $Z^2 = 32$, and the eight planes sum to $Z$. The benchmark driver records provenance and compares Singular normal forms exactly | [test_jacobian_nonlinear.py](../../tests/test_jacobian_nonlinear.py), [benchmark protocol](../../benchmarks/jacobian-ring.md#protocol) |

The commands run on the release, on the host of the benchmark report:

```text
make check-deps                              # OK
make all                                     # no warnings with -Wall -Wextra -Wpedantic
make -C native -f groebner.mk test-verify    # all native tests pass, including the two new ones
make test-cohomology                         # 96 tests, OK
make check-native-boundary                   # 11 tests, OK
python3 -m unittest tests.test_function_reference tests.test_documented_examples tests.test_docs_site   # 16 tests, OK
python3 -m unittest discover -s tests        # 1866 tests, OK, 63 skipped
python3 benchmarks/jacobian_ring.py --trials 5   # protocol 2, every case valid; see the benchmark report
```

`make test-triton` and `make test-device-parity` were not run: no device algorithm or routing changed, and the host has no Triton device. The protocol 2 benchmark ran on an Intel Core i7-1355U laptop, so its timings are not comparable with the protocol 1 run on the Ryzen 7 7800X3D. On the five cases compared with Singular, Singular's `std` stays below its one-millisecond timer resolution, while Atlas preparation takes 0.7–4.0 ms. [Benchmark report](../../benchmarks/jacobian-ring.md#protocol-2-run)

## Follow-up release

A review of `c3de522` found four remaining gaps:
- the time budget of a replayed request covered only its preparation;
- temporary classes built inside an action could outlive it or diverge between routes;
- rank caches and graded pieces could grow past the retention limits;
- some premise pointers in ordinary records had no target.

The follow-up release `5f0112a` closes them as R1–R4. The repairs are in [jacobian_ring.cpp](../../native/jacobian_ring.cpp); [jacobian_ring.py](../../engine/jacobian_ring.py) only transports and presents them.

| Package | Repair | Tests |
| --- | --- | --- |
| R1 | The `seconds` of a request is one allowance for preparation and every step, on the command line, over HTTP, in the worker and in `algebra_request`. A replayed context carries the deadline, and every step and verification checks it before it starts. Records of single values and of experiments keep their `seconds`. `verify_certificate(..., seconds=)` bounds a check, and an expired check raises a limit error rather than returning a verdict. An expiry is `resource_exhausted` with `details` `{"reason": "deadline"}`, and both routes stop on that field, not on the message | [test_jacobian_budgets.py](../../tests/test_jacobian_budgets.py) |
| R2 | A class named by `{"id": k}` is borrowed. Every other class an action builds is a temporary, owned by a native scope that releases it when the action ends, on success or failure. Only the class of a `class` action is kept. The native experiment and session replay give the same results and errors after a failed `intersection`, `relations` or nested combination, and a live class survives every failure unchanged | [test_jacobian_ownership.py](../../tests/test_jacobian_ownership.py) |
| R3 | Rank and kernel data are measured after their checks and admitted against the retained-byte limit before they replace a map's cache. A refusal keeps the earlier cache and the accounting. Empty graded pieces are never kept. Other pieces are limited to 1,024 pieces and 256 MiB, with least-recently-used eviction and identical recomputation. `resources` reports both caches and their limits | Same file |
| R4 | Class, intersection and relation results carry the `field`, `variables`, `hypersurface`, operand definitions and `basis_order` that their premise pointers name. Records add the ring's ordered coordinates. Every subject resolves in certified and uncertified records, after saving and after replay, with no exemption for smoothness | [test_jacobian_records.py](../../tests/test_jacobian_records.py) |

Before the fix, the native build reproduced the reported divergence. After a failed intersection on $xy + zw$, the batch kept class 0 and a later `{"id": 0}` succeeded, while the replay released it and the same step failed. Ten rounds of literal intersections, relations and combinations left 60 hidden classes in a live context. A map's rank cache grew past a byte limit set at its usage. 2,000 distinct empty degrees left 2,002 cached pieces. After the fix both routes agree, no hidden class remains, the cache is refused, and no empty piece is kept.

The commands run on the release:

```text
make check-deps                              # OK
make all                                     # no warnings
make -C native -f groebner.mk test-verify    # all native tests pass
make test-cohomology                         # 139 tests, OK
make check-native-boundary                   # 11 tests, OK
python3 -m unittest tests.test_function_reference tests.test_documented_examples tests.test_docs_site   # 16 tests, OK
python3 -m unittest discover -s tests        # 1909 tests, OK, 63 skipped
python3 benchmarks/jacobian_ring.py --trials 5   # every case valid; see the benchmark report
```

## Limits found

- **Dense equations.** For a random dense sextic fourfold, the exact reduced basis of $J_F$ did not finish within the 30-second budget. A random dense quartic fourfold takes about 1.7 seconds and its basis coefficients reach 4,426 digits. A multiplication map from degree 4 to degree 10 then has entries of about 4,000 digits and takes about 10 seconds. Structured equations, whether diagonal, split diagonal or Thom–Sebastiani, take milliseconds.
- **Fields.** A cycle whose equations need a number field is not accepted.
- **Cycles.** Nonreduced complete intersections are refused rather than counted with multiplicity.
- **Cancellation.** Only a deadline can stop a native computation, and it is checked between steps: a single FLINT or device call runs to its end and can overrun the budget.
- **Older certificates.** Records written before the corrective release have hypotheses without a `subject`, so a check reports their premises as `assumed` rather than `declared`.
- **Geometric verification.** `verify_certificate(c, geometric=True)` recomputes the Gröbner bases of the original construction. `seconds=` bounds it cooperatively.
- **Prompt budgets.** At the prompt, `jacobian_ring(F, seconds=s)` bounds the preparation only; later calls on the ring have no deadline. The whole-request allowance applies to algebra requests and their replays.
- **Memory estimates.** The retained-byte estimates bound kept classes, maps, rank caches and graded pieces. They leave out allocator overhead and the temporary FLINT and device memory of a running call, including the batches of the rational device route, so they are not a limit on process memory. A strict memory or wall-clock bound needs an external supervisor.
- **Hidden class ids.** A request that named a temporary class by id in a later step, which an older native experiment allowed, now fails with "The class k was released."
- **Python presentation limit.** `_dense` refuses coordinate vectors above $1.6 \cdot 10^7$ entries with a Python constant; the native side does not report this limit.

## Next work

1. **Modular smoothness and Hilbert-driven bases.** A reduced basis of $J_F$ modulo a prime with a pure power of every coordinate shows that the Macaulay resultant of the partial derivatives is nonzero modulo that prime, and hence over $\mathbb Q$. That would certify smoothness for dense equations without the rational basis. The known Hilbert series $(1-t^{d-1})^N$ could then drive [`Engine::compute_homogeneous`](../../native/groebner.hpp).
2. **Triton runs of the device membership route.** `make test-gpu` passes on the OpenCL device of the measuring host. That host has no PyTorch or Triton, so run `make test-triton` where they are installed.
3. **P6.** Start with exact integer enumeration of Fermat characters and their unit-group orbits, following §2 of Duque Franco–Villaflor Loyola. Compare an exhaustive count with the optimized one, and the bidegree histogram with the graded dimensions computed here.
4. **P7.** Add polynomial matrices with shifts and the verifier for $AB = BA = F\cdot I$ over $S$, then the Koszul resolution of $\mathbb Q[x,y]/(x,y)$.
5. **Cycles over number fields.** Accept a cycle whose equations need a number field, keeping its rational Betti class.
