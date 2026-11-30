# Jacobian rings and cycle classes

How long do the cohomology computations take through the public entry points, and where does the time go? [jacobian_ring.py](jacobian_ring.py) runs each case as an Atlas script in the shared session, exactly as at the prompt. It first runs the case once to check its printed result, then times it. [Functions](../docs/reference/cohomology.md) · [Algorithms](../native/cohomology-algorithms.md) · [All trials](jacobian-ring-ryzen-7800x3d.json)

```text
python3 benchmarks/jacobian_ring.py --trials 5 --output benchmarks/jacobian-ring-ryzen-7800x3d.json
```

The conditions, results and analysis below come from the first protocol and are kept as historical evidence. The repaired driver measures differently and writes new files; see [Protocol](#protocol).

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

## Protocol

The tables above come from the first protocol. That run did not record the exact source state. Its worker column timed a summary-only request for every case except the split diagonal fourfold, and its peak memory was cumulative for the whole process. Its Singular comparison printed normal forms but did not compare them. The repaired driver (protocol 2) corrects each of these; its runs are listed under [Protocol 2 run](#protocol-2-run).

```text
python3 benchmarks/jacobian_ring.py --trials 5
```

Each run writes `jacobian-ring-<cpu>-<date>-<revision>.json`, adding `-dirty-<patch digest>` when the tree has changes. When the tree is dirty, it also writes a `.patch` file. The driver never overwrites an existing report and refuses to write to the protocol 1 file. `--skip-expensive` omits the dense fourfolds, `--cases` selects cases by name, and `--compute` sets the compute policy, which defaults to `cpu`.

### What each column measures

| Column | Boundary |
| --- | --- |
| Startup | Once per run: `atlas run` of an empty script, and a Python process that imports the session and loads the native kernel |
| Preparation | `J = jacobian_ring(F)` alone, in a new session whose coordinates are already declared |
| Fresh | A new session prepares $F$ and runs the case's setup and work statements |
| Prepared | The same work statements again in that session, on the prepared ring and setup classes |
| Certification | The extra cost of the case's `certificate=True` statements after the prepared work |
| Verifier | `verify_certificate` on one certificate, computed beforehand, for each certificate the case produces |
| Kernel certificate | `M.kernel_certificate` on a new operator whose rank is known: the exact kernel and its certificate |
| Kernel materialization | `M.kernel` after `M.kernel_certificate`: wrapping the computed kernel vectors as session classes |
| Serialization | The first `.json` of each listed value: its saved record, replay script and JSON text |
| Script, end to end | `atlas run` of the case script in a new process, including startup |
| Worker, end to end | One `jacobian-ring` request through `calculate_algebra`, with steps that match the session work: worker start, parsing, one native experiment and the JSON reply |
| Worker, summary only | The same request without steps. It prepares $F$ and returns the summary, as the protocol 1 worker column did for most cases. It is not comparable with the session columns |

If a case does not measure a column, the report lists that column under `not_measured` with the reason. The sustained-session check runs one session that makes 5,000 multiplication maps, more than the 4,096 a context may keep live. It ranks and drops each one, while one other map stays live. It reads the native `resources` counters every 500 maps. More than two live maps, a changed rank, or a live map that loses its rank make the run invalid.

### Inputs, trials and agreement

Inputs are fixed. The dense equations use `random.Random(1)`, and the report stores every statement, worker request and their SHA-256 digests. Each case gets one untimed warm-up: one in-process trial with every check, one end-to-end script and one worker request. The dense cases warm up in process only. The report keeps every timed trial, with its median, minimum and maximum.

Agreement uses exact values: integers, rationals and native polynomial equality, never printed text. The driver checks the fresh, prepared and certified results of every trial, every verified certificate, every kernel and every worker response. A disagreement, or an error in any of these runs, makes the case invalid. Its timings then move to `invalid_timings` and get no medians. The run status becomes `invalid`, and the driver exits with status 1 after writing the report. A request that stops at its time budget, such as the dense sextic fourfold, is recorded as an outcome under `limited`, never as a timing.

### Provenance

- **Source:** the commit, the changed and untracked inputs under `native`, `engine`, `atlas`, `Makefile`, `requirements.txt` and the driver, and a digest of every such file. When the tree is dirty, the run also writes a patch and records its digest. Applying that patch to the commit reproduces the measured files.
- **Binaries:** SHA-256 digests of the built native files and of every native or arithmetic library mapped into the process. The report also records whether `make -q` finds the kernel up to date and the compiler version. Its compile and link commands are reconstructed when the report is written, with `make -n -B`. They show the flags the current makefiles would use, not a log of the build that produced the measured binaries; the binary digests and the up-to-date check tie the measurement to those binaries.
- **Dependencies:** FLINT, GMP, MPFR and jsoncpp versions from `pkg-config`, and the FLINT, GMP and MPFR versions read from the loaded libraries.
- **Machine and runtime:** the CPU, CPU affinity, frequency governor, memory and visible GPUs. It also records the compute policy, the backend that each value's native calls actually used, the FLINT thread count, the relevant environment variables and the load average at start and end.

### Memory

`process_peak_rss_kib_cumulative` is the peak resident size of the benchmark process after the case. It includes every earlier case and never decreases. `isolated_peak_rss_kib` is the peak (`VmHWM`) of a new process that runs the case once, and `isolated_baseline_rss_kib` is the same for a process that only loads the kernel. On Linux, `ru_maxrss` keeps the parent's peak across `fork` and `exec`, so the isolated processes read `VmHWM` instead.

### Comparison with Singular

The comparison is optional and needs `--singular PATH` or `Singular` on the `PATH`. Without the executable, or with `--singular none`, the comparison is recorded as skipped. Singular computes `std(jacob(f))` in `ring r = 0, (x0, ..., x{N-1}), dp` with `option(redSB)` and `option(redTail)`, which matches the Atlas `grevlex` order on the declared coordinates. The driver compares `vdim` with `J.length` and the size of `kbase` in one degree with the dimension of that piece. It parses `reduce(product, j)` into the Atlas coordinate ring and compares it with `J.element(product).representative` by exact equality. Each matched trial runs one Singular process and one fresh Atlas session. A disagreement makes the case invalid. Note that the Atlas preparation also decides smoothness and computes the Hilbert series, which `std` alone does not.

## Protocol 2 run

The first protocol 2 run measured the corrective release `f4a325e` with a clean tree: [jacobian-ring-13th-gen-intel-core-i7-1355u-20261130-f4a325e.json](jacobian-ring-13th-gen-intel-core-i7-1355u-20261130-f4a325e.json). It ran on a laptop with a 13th Gen Intel Core i7-1355U, FLINT 3.6.0 (one FLINT thread) and GCC 16.2.1, with the `cpu` compute policy. It ran 5 trials per case after one warm-up, and one trial for the dense quartic (`--expensive-trials` defaults to 1). Protocol 1 ran on a Ryzen 7 7800X3D desktop, so the two runs' timings are not comparable.

Every case is valid. Medians in milliseconds:

| Case | Preparation | Fresh | Prepared | Extra certification | `.kernel_certificate` | `.kernel` | Script, end to end | Worker, end to end |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Quadric rulings | 0.39 | 1.05 | 0.63 | — | — | — | 176.6 | 102.4 |
| Fermat quartic surface | 0.58 | 0.98 | 0.21 | — | — | — | 178.4 | 97.8 |
| Split sextic fourfold, one plane | 1.05 | 64.78 | 59.66 | 2.69 | 37.83 | 0.58 | 264.4 | 156.9 |
| Non-diagonal sextic fourfold, two planes | 1.45 | 21.40 | 17.41 | 0.36 | — | — | 208.1 | 119.4 |
| Fermat sextic fourfold, middle piece | 0.89 | 27.23 | 27.99 | — | — | — | 211.2 | 107.9 |
| Cubic fourfold, three planes | 0.85 | 4.25 | 0.27 | 0.38 | — | — | 184.7 | 100.3 |
| Transformed quartic surface, a line | 2.11 | 6.61 | 0.97 | 14.35 | — | — | 205.7 | 100.6 |
| Split quartic fourfold, eight planes | 0.94 | 2.36 | 0.58 | 0.24 | 1.78 | 0.12 | 197.9 | 99.2 |
| Dense quartic fourfold | 5,399 | 20,058 | 13,975 | — | — | — | 21,717 | 19,184 |

An empty `atlas run` script takes 181 ms, and importing Atlas and loading the kernel take 122 ms, so both end-to-end columns are dominated by startup. The kernel of the split sextic fourfold has 407 vectors. `.kernel` turns the checked records of one reply into values in 0.58 ms. `.kernel_certificate` takes 37.83 ms, because it computes the exact echelon form and checks the kernel. The dense sextic fourfold reached its 30-second budget after 34.3 s: the deadline is checked between native operations, so one Gröbner step overran it. This is recorded as a limited outcome, not a timing.

The sustained session made 5,000 maps in 1.26 s. At every sample one map was live, the one kept on purpose, with 2,328 retained bytes. All 5,001 ids were issued, and the live map kept rank 13.

### Comparison with Singular

Singular 4.4.1 agreed exactly in all five compared cases: `vdim`, the size of `kbase` and the normal form of the product. Medians over 5 matched trials, in milliseconds:

| Case | Singular process | Singular `std` | Atlas preparation | Atlas normal form |
| --- | ---: | ---: | ---: | ---: |
| Fermat quartic surface | 13.03 | < 1 | 0.74 | 0.51 |
| Split sextic fourfold, one plane | 15.18 | < 1 | 1.84 | 1.65 |
| Non-diagonal sextic fourfold, two planes | 17.58 | < 1 | 4.02 | 2.62 |
| Fermat sextic fourfold, middle piece | 18.11 | < 1 | 1.69 | 1.75 |
| Split quartic fourfold, eight planes | 15.50 | < 1 | 1.85 | 1.39 |

Singular's `rtimer` counts whole milliseconds, and `std` measured 0 ms in most trials and 1 ms at most. Atlas preparation takes 0.7–4.0 ms. That time also covers the smoothness test, the Hilbert series check and Euler's identity, but this run does not show Atlas faster than Singular's `std` on these inputs. These five cases remain the slower ones to investigate. To compare them, time `std` and `reduce` in a loop inside Singular so its time rises above the timer resolution. The whole Singular process, startup included, takes 13–18 ms, but it is not a like-for-like comparison with the in-process Atlas columns.

### Follow-up release run

The follow-up release `5f0112a` was measured with a clean tree, on the same laptop and with the same settings: [jacobian-ring-13th-gen-intel-core-i7-1355u-20261130-5f0112a.json](jacobian-ring-13th-gen-intel-core-i7-1355u-20261130-5f0112a.json). Every case is valid, and Singular agrees exactly in all five compared cases. Medians in milliseconds:

| Case | Preparation | Fresh | Prepared | Extra certification | `.kernel_certificate` | `.kernel` | Worker, end to end |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Quadric rulings | 0.38 | 1.06 | 0.65 | — | — | — | 95.9 |
| Fermat quartic surface | 0.55 | 0.96 | 0.21 | — | — | — | 105.7 |
| Split sextic fourfold, one plane | 1.22 | 74.84 | 69.27 | 3.36 | 43.78 | 0.70 | 153.7 |
| Non-diagonal sextic fourfold, two planes | 1.43 | 21.74 | 18.06 | 0.42 | — | — | 132.7 |
| Fermat sextic fourfold, middle piece | 0.93 | 27.69 | 28.55 | — | — | — | 112.2 |
| Cubic fourfold, three planes | 0.86 | 4.34 | 0.28 | 0.38 | — | — | 107.8 |
| Transformed quartic surface, a line | 2.14 | 6.63 | 0.99 | 14.41 | — | — | 107.4 |
| Split quartic fourfold, eight planes | 0.89 | 2.40 | 0.59 | 0.25 | 1.78 | 0.12 | 105.1 |
| Dense quartic fourfold | 5,653 | 20,588 | 13,994 | — | — | — | 19,270 |

The dense sextic fourfold again reached its 30-second budget, after 33.6 s, and its outcome now carries `details` `{"reason": "deadline"}`. The sustained session made 5,000 maps in 1.34 s with one live map and 2,328 retained bytes, as before.

The split sextic fourfold took about 15% longer here than in the run of `f4a325e`. An interleaved A/B on this laptop ran the `c3de522` build, which has the same code as `f4a325e`, against `5f0112a`: two alternating runs of 7 trials each on the split and Fermat sextic fourfolds. It found no consistent difference. Fresh medians of the split sextic fourfold were 76.7 and 75.4 ms for the old build and 73.0 and 88.9 ms for the new one, and runs of one build differed by up to 20%. The change since the earlier run comes from the machine's state, not from the follow-up release.

