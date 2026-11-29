# Jacobian rings and cycle classes

How long do the cohomology computations take through the public entry points, and where does the time go? [jacobian_ring.py](jacobian_ring.py) runs each case as an Atlas script in the shared session, exactly as at the prompt. It first runs the case once to check its printed result, then times it. [Functions](../docs/reference/cohomology.md) · [Algorithms](../native/cohomology-algorithms.md) · [All trials](jacobian-ring-ryzen-7800x3d.json)

```text
python3 benchmarks/jacobian_ring.py --trials 5 --output benchmarks/jacobian-ring-ryzen-7800x3d.json
```

## Conditions

The run used an AMD Ryzen 7 7800X3D (8 cores, 16 threads) under Linux 7.0 with GCC 15.2 at `-O3` and FLINT 3.6.0. It was built from revision `1906fe2` plus the uncommitted changes of this release. Native calls are single threaded and no CPU affinity was set. The desktop session stayed open during the run, with a file indexer and a browser; the one-minute load average was 1.0 when it started. The tables give medians of five trials, except for the dense quartic fourfold, which ran once. Every case printed the expected result.

| Column | Boundary |
| --- | --- |
| Prepare | `jacobian_ring(F)` in a new session: derivatives, the reduced basis of $J_F$, the smoothness test and the Hilbert series check |
| Fresh | A new session prepares $F$ and runs the case's statements |
| Prepared | The same statements again on the ring prepared in that session |
| Certified | The extra cost of `certificate=True` on the prepared ring, including the cofactor lift and its exact check |
| Worker | One `jacobian-ring` algebra request through `calculate_algebra`, as the command line and HTTP send it: process start, parsing, one native call and the JSON reply |

## Results

| Case | Prepare | Fresh | Prepared | Certified | Worker |
| --- | ---: | ---: | ---: | ---: | ---: |
| Quadric surface: two rulings, $L_1 \cdot L_2$ | 0.29 ms | 0.62 ms | 0.29 ms | — | 68 ms |
| Fermat quartic surface: map $R_4 \to R_8$, rank | 0.44 ms | 0.73 ms | 0.10 ms | — | 68 ms |
| Split diagonal sextic fourfold: plane, $426 \times 426$ map, rank 19, kernel of 407 with certificate, $Z^2 = 21$ | 0.61 ms | 37.5 ms | 34.7 ms | 1.7 ms | 64 ms |
| Non-diagonal sextic fourfold: two planes, $426 \times 426$ map, $Z^2 = 21$, $Z \cdot W = 0$ | 0.93 ms | 17.6 ms | 15.1 ms | 0.17 ms | 61 ms |
| Fermat sextic fourfold: list the 1751 monomials of degree 12 | 0.59 ms | 19.0 ms | 19.8 ms | — | 62 ms |
| Fermat cubic fourfold: relation among three planes and $\theta^2$ | 0.57 ms | 2.68 ms | 0.15 ms | 0.19 ms | 59 ms |
| Quartic surface after a dense change of coordinates: line, map, $Z^2 = -2$ | 1.56 ms | 4.51 ms | 0.59 ms | 10.8 ms | 61 ms |
| Random dense quartic fourfold: $21 \times 90$ map from degree 4 to degree 10, rank 21 | 1.69 s | 13.2 s | 11.2 s | — | 1.75 s |

The worker request for the split diagonal fourfold also forms the plane and its self-intersection; the other worker requests prepare the hypersurface and return its summary. Response sizes range from 2.6 KB to 18.8 KB. The benchmark process reached a peak resident size of 72 MB through the structured cases and 280 MB after the dense quartic fourfold.

A random dense sextic fourfold, prepared through the worker with a 30-second budget, returned `computation_limit` after 32.1 seconds without a basis.

## Where the time goes

- **Structured equations.** Diagonal, split diagonal and Thom–Sebastiani equations have Jacobian bases with few elements, and preparation takes about a millisecond. For the split diagonal fourfold, the rank-deficient $426 \times 426$ map is the main cost: Atlas computes its exact echelon form over $\mathbb Z$, its kernel and their certificates. The full-rank modular path does not apply to it. Listing a graded piece costs mostly the 1751 session polynomials built from the native rows.
- **Dense equations.** For the random quartic fourfold the reduced basis of $J_F$ has 205 elements with coefficients of up to 4,426 digits. Each column of the map is the normal form of a degree-10 polynomial with coordinates of about 4,000 digits, about 0.12 seconds per column. An exact elimination of that matrix took 10.9 seconds while this release was developed; the modular full-rank certificate takes about a millisecond.
- **Certificates.** For equations whose Jacobian generators already form a basis, the lift is immediate. After a dense change of coordinates it takes 10.8 ms on the quartic surface. Its cost grows with the Gröbner basis.
- **Worker.** About 60 ms of each worker request is process start and imports. On the same host a `groebner` request for one generator takes 86 ms and a `hilbert-series` request 79 ms. A prepared session avoids this cost.

## Comparison with Singular

The driver compares `std(jacob(f))` in the ring `dp`, `vdim`, the size of `kbase` in one degree and one normal form with Atlas, for the Fermat and non-diagonal fourfolds and the quartic surface. This host has no Singular executable, so every comparison is recorded as skipped. Agreement and timings against Singular remain to be measured. The comparison code has not run on any host.

## Slower cases to investigate

1. Exact normal forms for dense equations. Coefficient growth is intrinsic to rational normal forms, but a map whose rank alone is needed could be built modulo primes.
2. The Jacobian basis of dense sextic fourfolds. Certifying smoothness by a basis modulo a prime and then using the Hilbert-driven Buchberger algorithm is the next step. [Roadmap](../docs/developer/cohomology-roadmap.md#next-work)
