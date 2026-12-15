# Device layers

Atlas computes exactly on a GPU through Triton. This page lists every device computation from the lowest layer to the highest, names the host (CPU) algorithm that each one mirrors, and states the rules that keep the two in step. Read it before changing any algorithm in the twin tables below.

## How a device computation runs

A request selects a compute policy, `cpu`, `auto` or `gpu` ([compute policies](../docs/reference/http-and-compute.md#select-a-device)). `replay_scope` in [engine/native_library.py](../engine/native_library.py) installs, for the calling thread and the duration of the request:

1. The hooks of the older device routes: modular replay, trace screening, paired CRT, chart batches and rank certificates.
2. A **device runtime** ([device_runtime.hpp](device_runtime.hpp), served by [engine/gpu_runtime.py](../engine/gpu_runtime.py)) for `auto` and `gpu` on Triton backends. It offers native code device buffers, transfers and kernel launches. The driver probes the device only when native code first allocates, so an `auto` request that keeps its work on the CPU never initializes CUDA or HIP.

Native algorithms ask `device::runtime()` and `device::worthwhile(work, minimum)` and then orchestrate their own kernels. The kernels are emitted as Triton IR by C++ ([triton_builder.hpp](triton_builder.hpp), [triton_matrix.cpp](triton_matrix.cpp) and the older emitters dispatched by `atlas_triton_ir` in [triton_kernels.cpp](triton_kernels.cpp)). [engine/triton_ir.py](../engine/triton_ir.py) compiles them for the active device. Python never decides anything mathematical: it allocates, copies and launches.

Every device step either returns an exact answer that the host certifies, or fails. A failure raises `device::Unavailable` inside C++, and the same operation is recomputed on the host. Under `gpu` the reason is recorded in `execution.fallback_reasons`. Completed device work appears in `execution.stages` with backend `triton`. Outside an algebra request, it appears in the scope report as `device_stages`.

### Policies and sizes

`device::worthwhile(work, minimum)` measures work in elementary modular products.

- `gpu` moves an operation once its work reaches the algorithm's minimum. Each minimum is the size at which the device version overtook the host on the profiled device ([benchmarks](../benchmarks/device-layers.md)).
- `auto` moves only work of at least 4·10⁹ products, enough to cover first-use initialization.
- `ATLAS_DEVICE_MIN_WORK` replaces the minimum under both policies. `make test-device-parity` sets it to 0, so every eligible operation of the parity suites runs on the device.

Algebra requests run in isolated worker processes, and a GPU context cannot survive the fork that starts them. Explicit `gpu` requests therefore go to a **warm device worker** ([engine/device_worker.py](../engine/device_worker.py)). It stays alive between requests, so only the first one in a process pays CUDA or HIP initialization, about 2 s on the profiled system. It keeps the guarantees of the fresh workers:

- It runs in its own session. A deadline, an interruption or a crash stops it and returns the same status as a fresh worker.
- It takes one request at a time. A `gpu` request that finds it busy runs in a fresh worker as before.
- It is replaced when the environment changes.
- It exits after `ATLAS_DEVICE_WORKER_IDLE` seconds without requests (600 by default), after 256 requests, or when its owner or process closes.

`cpu` and `auto` requests never use it. In-process routes (session matrices, Jacobian rings, resolution scopes) pay initialization once per process.

## Layers

Each row names the host twin. A device result must equal the twin's result exactly, including its conventions: pivot choice, normalization, row order and signs. Older routes are marked *existing*.

### L0. Runtime and IR

| Piece | Source | Notes |
|---|---|---|
| Device discovery and probe | [engine/gpu_devices.py](../engine/gpu_devices.py) (*existing*) | `trace_probe` checks 64-bit integer arithmetic |
| IR compilation and launch | [engine/triton_ir.py](../engine/triton_ir.py) (*existing*) | Cached per kernel name and parameters |
| Structured IR builder | [triton_builder.hpp](triton_builder.hpp) | Loops, branches, 2-D tiles, `Field` arithmetic |
| Native runtime ABI | [device_runtime.hpp](device_runtime.hpp), [device_runtime.cpp](device_runtime.cpp) | Buffers, launches, stages, policy |
| Runtime driver | [engine/gpu_runtime.py](../engine/gpu_runtime.py) | Installed by `_device_runtime` in `replay_scope` |

`ttir::Field` has two forms. The **narrow** form handles primes p < 2³¹: residues are stored in 32 bits and products are reduced with a Barrett reciprocal. The **wide** form handles odd primes p < 2⁶²: residues are stored in 64 bits in Montgomery form. One compiled kernel serves every prime of its width.

### L1. Scalars and residues (*existing*)

| Device kernel | Host twin | Entry |
|---|---|---|
| `residue_batch` ([triton_modular_batch.inc](triton_modular_batch.inc)) | GMP arithmetic in [modular_batch.cpp](modular_batch.cpp) | `modular_arithmetic` |
| `finite_field_batch` ([triton_finite_field.inc](triton_finite_field.inc), [triton_binary_field.inc](triton_binary_field.inc)) | `fmpz_mod_poly` in [finite_field_batch.cpp](finite_field_batch.cpp) | `modular_arithmetic(..., field_polynomial=...)` |
| `crt_pair` ([triton_kernels.cpp](triton_kernels.cpp)) | `merge_paired_images` in [modular.cpp](modular.cpp) | modular Gröbner lift |

### L2. Dense linear algebra modulo primes

| Device kernel | Host twin | Notes |
|---|---|---|
| `modmat_echelon` | `echelon_host` in [device_matrix.cpp](device_matrix.cpp); FLINT `nmod_mat_rref`, `nmod_mat_lu` | One program per matrix. In each column the pivot is the first remaining row with a nonzero entry. Also records independent rows and the determinant. |
| `modmat_product` | FLINT `nmod_mat_mul` | Tiled `C = AB`, `C + AB` or `C − AB`. Strided submatrices; one shared factor. |
| `modmat_gather` | — (data movement) | Panels and the update factor of the blocked form |
| blocked echelon (host loop over the kernels above) | FLINT `nmod_mat_rref` | For a panel with pivot rows S and columns pc, `A ← A − (A[:,pc] − I_S)·A[S,pc]⁻¹A[S,:]` clears the panel and normalizes S in one product |
| `rank_small`, `rank_pivot`, `rank_eliminate` (*existing*, [triton_rank.cpp](triton_rank.cpp)) | `spans_prime` in [ordinary.cpp](ordinary.cpp) | Jacobian rank certificates of resolution, primes 10⁹+7 and 10⁹+9 |
| `determinant_small` (*existing*) | `certified_determinant` in [point_geometry.cpp](point_geometry.cpp) | n ≤ 6, host-verified |

The C++ entry points are in [device_matrix.hpp](device_matrix.hpp): `modular::echelon_batch`, `echelon`, `rref`, `rank`, `det`, `nullspace`, `mul`, `ranks`, `dets` and `mul_batch`. Each returns exactly the value of its FLINT counterpart. Device minimums are 2²⁰ products for batches of four or more matrices and 5·10⁷ for one blocked matrix (at least 128 pivot columns). One to three smaller matrices stay on the host, where FLINT is faster than a single device program.

Call sites using L2:

- Small finite-field bases use `modular::rref` for affine-linear equations, the residual matrix of an F4 batch, and quotient-vector dependencies during conversion to lex. Scalar restriction represents each coefficient by a prime-field block. The C++ code builds the symbolic columns, applies sparse triangular reducers, and partitions quotient vectors by their support. [Basis](small_finite_basis.cpp) · [F4](finite_f4.cpp) · [Order conversion](finite_fglm.cpp) · [Shared matrix representation](small_field_matrix.hpp)
- [ae_filtered_surface.cpp](ae_filtered_surface.cpp) uses modular ranks for divisor restrictions and filtered target products. Its exact cancellations use the L3 rational echelon form.
- [ae_quadratic.cpp](ae_quadratic.cpp) uses L2 ranks, products and echelon forms to certify the graded tangent quotient. The source presentation uses L3 rational row reduction.
- [finite_saturation.cpp](finite_saturation.cpp): unit tests, ranks of powers of the multiplication matrix, kernel and image echelon forms.
- [jacobian_ring.cpp](jacobian_ring.cpp): modular full-rank certificates and minors.
- [centre_graph.hpp](centre_graph.hpp): centre ranks.
- [ae_graded_surface.cpp](ae_graded_surface.cpp), [ae_weighted_quotient.cpp](ae_weighted_quotient.cpp) and [ae_weighted_ranks.cpp](ae_weighted_ranks.cpp): AE-codimension ranks. These use `modular::offered` and otherwise keep their specialized `modular_rank_in_place`.

### L3. Exact linear algebra over Q

| Device route | Host twin | Certificate |
|---|---|---|
| `rational::multimodular_echelon` ([device_rational.cpp](device_rational.cpp)) | FLINT `fmpz_mat_rref`; mpq Gauss–Jordan in [point_geometry.cpp](point_geometry.cpp) | `d·A = A[:,pc]·N`. The rank over Q is at least the rank modulo any prime, so `N/d` is the echelon form. |
| `rational::rank` | FLINT `fmpz_mat_rank` | Rank of the certified echelon form |
| `rational::nullspace` | Same extraction from the host echelon form | Assign the common denominator to each free coordinate in turn and negate the pivot entries of its column. |
| `rational::det` | FLINT `fmpz_mat_det`, `fmpq_mat_det` | Primes until their product exceeds twice the Hadamard bound |

The echelon forms modulo one batch of 16 primes run in one device launch, one program per prime. Primes are taken downwards from 2³¹. Unlucky primes have a lower rank or later pivots, and are discarded.

Call sites using L3:

- `analyze` in [jacobian_ring.cpp](jacobian_ring.cpp): the echelon forms of graded maps and their transposes.
- [ae_graded_surface.cpp](ae_graded_surface.cpp), [ae_weighted_ranks.cpp](ae_weighted_ranks.cpp), [ae_line.cpp](ae_line.cpp) and [euler.cpp](euler.cpp) use exact ranks. The line restriction test checks polynomial minors by exact specialization.
- [ae_projection.cpp](ae_projection.cpp) uses the certified echelon form for parameter reductions. [ae_graded.cpp](ae_graded.cpp) and [ae_weighted_quotient.cpp](ae_weighted_quotient.cpp) use its rational nullspace for gradings and integral duals.
- The scalar screen in [ae_weighted_ranks.cpp](ae_weighted_ranks.cpp) uses the same L2 nullspace and multiplication calls in the weighted quotient. The integral dual remains a fallback when a sparse reduction exceeds its budget.
- `matrix_analysis` and `square_determinant` in [point_geometry.cpp](point_geometry.cpp): the public `matrix_analysis`, used when the device takes the matrix.
- `rational_echelon` in [centre_maximum.cpp](centre_maximum.cpp): the echelon forms that find the equations vanishing on a lifted curve germ, in two coordinates and in all of them by increasing degree, for the locus of maximal order near the fibre.

### L4. Polynomials

| Device route | Host twin | Notes |
|---|---|---|
| `poly_*` (*existing*, [triton_polynomial_ir.inc](triton_polynomial_ir.inc)) | FLINT `fmpq_mpoly` in [triton_polynomial.cpp](triton_polynomial.cpp) | Sums, products, powers, substitutions |
| `poly_root_screen`, `poly_binomial_steps`, `monomial_witness` (*existing*) | [triton_factor_division.cpp](triton_factor_division.cpp), [local_operations.cpp](local_operations.cpp) | Screens and witnesses, host-verified |
| resultant by evaluation ([device_resultant.cpp](device_resultant.cpp)) | `fmpq_mpoly_resultant` in `resultant` ([affine.cpp](affine.cpp)) | Sylvester determinants at grid points in one L2 batch over all primes; interpolation by inverse-Vandermonde products. Exact degree and Hadamard bounds; no unlucky points. |

### L5. Gröbner bases (*existing*)

`trace_levels`, `replay_*` and `crt_pair` run the multi-prime Buchberger replay ([modular.cpp](modular.cpp), [modular_replay.cpp](modular_replay.cpp)). The multi-prime F4 trace ([f4_trace.cpp](f4_trace.cpp)) has no device form. A `gpu` request therefore uses the Buchberger trace.

The finite rational Chow-form certificates use `modular::mul` for the dense border columns of the transposed Krylov recurrence. A standard column copies one existing coefficient. The F4 trace, univariate polynomial operations and integer bounds run on the host. [Projection](chow_projection.cpp) · [Certificates](chow-basis.md)

### L6. Ideal operations

These reach the device through the layers below:

- Elimination, saturation, radicals and local standard bases go through L5.
- Finite saturation goes through L2.
- Jacobian rings (`jacobian_ring(F, compute=...)`) go through L2 and L3.
- AE codimension goes through L2 and L3.
- Matrix analysis goes through L2 and L3.
- Resultants go through L4.
- The [Brieskorn lattice](bernstein_lattice.cpp) uses L2 for exponent congruences, batches of shifted determinants and modular ranks, and L3 for saturation and generalized eigenspaces.
- The [relative lattice](bernstein_relative.cpp) uses L3 for fibre support, leading maps, quotient relations and scalar dependencies. It shares the L2 and L3 residue calculation with the isolated lattice.

### L7. Resolution (*existing* plus L2)

Chart transforms use `ray_pairs`, `gather_charts` and `strict_charts`, and the Jacobian rank test uses the rank kernels. Centre graphs use L2.

The plane, Jung, weighted and chain resolvers run as subprocesses without a runtime. They stay on the CPU.

## Keeping the CPU and GPU in step

These rules apply to every change, by people and by agents:

1. **Change twins together.** When you change an algorithm named as a host twin above, change its device form in the same commit, and the other way round. If the change alters a convention, such as pivot choice, normalization, row order, the sign of a determinant or the choice of primes, change the kernel emitter, `echelon_host` or the C++ entry, and the parity tests together.
2. **Build on the layer functions.** New native code computes ranks, echelon forms, determinants, null spaces and products through `modular::` ([device_matrix.hpp](device_matrix.hpp)) and `rational::` ([device_rational.hpp](device_rational.hpp)), not FLINT directly. It then inherits the device route and its fallback. Keep a specialized host routine only when it is faster, and choose it with `modular::offered`.
3. **Write kernels in C++.** Emit new kernels with `ttir::Builder` in a `triton_*.cpp` file and register their names in `atlas_triton_ir`. Read a barrier comment in [triton_matrix.cpp](triton_matrix.cpp) before writing global memory from several warps. Add every new kernel and parameter set to [tests/test_triton_native_ir.py](../tests/test_triton_native_ir.py).
4. **Certify on the host.** A device answer is accepted only when its construction is exact, as for modular echelon forms, or when C++ verifies it, as for multimodular echelon forms, determinant bounds and witnesses.
5. **Test parity.** Add cases to [tests/test_gpu_matrix.py](../tests/test_gpu_matrix.py) for the layer, with an independent reference where possible. Then run `make test-triton` and `make test-device-parity`. Add the test module of any algorithm newly routed through a layer to `DEVICE_PARITY_TESTS` in the [Makefile](../Makefile).
6. **Measure before changing thresholds.** Run `benchmarks/device_layers.py`, update [benchmarks/device-layers.md](../benchmarks/device-layers.md), and only then change a minimum in `device_matrix.cpp`, `device_rational.cpp` or `device_resultant.cpp`.

## Not yet on the device

These operations have no device form. The CPU computes them under every policy:

- Multi-prime F4 trace elimination and sparse symbolic reduction of small finite-field F4 batches.
- The Buchberger engine over Q.
- Sparse polynomial reductions of signed Jacobian minors and their target multiples in [ae_weighted_ranks.cpp](ae_weighted_ranks.cpp). Each exact dependency changes which later monomials require reduction.
- The multi-prime lift and rational reconstruction of Gröbner coefficients, beyond `crt_pair`.
- Hilbert numerators and monomial staircases.
- Polynomial gcd and factorization, apart from the linear-factor screen.
- Small fan and lattice determinants (n ≤ 8).
- The filtered jets of [ae_codimension.cpp](ae_codimension.cpp) and [jet_module.hpp](jet_module.hpp), over Q and modulo the screening prime above 2^61. The sparse module basis stores monomial shifts lazily. Each independent target product generates new rows, so the calculation has no fixed dense input matrix.
- The subprocess resolvers.
