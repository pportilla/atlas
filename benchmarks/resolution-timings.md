# Resolution and zeta timings

## Same-host resolution and zeta functions

For singular-line examples, the reports include the chosen centres, the chart
counts, and separate timings for solving and checking the saved charts.
[Sheared centres](sheared-centre-resolution.md) ·
[Inclined singular line](inclined-centre-resolution.md) ·
[Exhaustive search and Singular's two-chart resolution](exhaustive-search-resolution.md) ·
[Discovering smooth linear and curved centres](reduced-centre-resolution.md)

[The headless comparison](resolution_zeta.py) runs the public Atlas resolver and the installed Singular libraries on three isolated surface germs over the rationals. Each solver starts from the polynomial and returns the local topological zeta function and the local monodromy invariant at the origin. The inputs cover an ordinary double point, the cone over a smooth plane cubic, and the A₆ surface. The driver checks both exact rational functions on every run.

Atlas requests embedded resolution with both zeta functions, CPU computation, and quick search. This includes its Python-to-native calls, verification, atlas construction and computation of the embedded dual complex. Singular loads `reszeta.lib`, calls `resolve(ideal(f),"A")` to retain all charts, then calls `zetaDL(re,1,"local","A")`. Singular builds its own resolution and computes the characteristic polynomial on middle cohomology. If this polynomial is χ(s) of degree µ, Atlas's A'Campo convention gives 1 / ((1 − T) T^µ χ(1/T)) for these isolated surfaces. The driver checks that conversion outside the timed interval. The full chart records have different formats and neither program prints them during the benchmark.

Fresh wall time includes starting the interpreter, loading libraries, reading the input, the complete calculation, printing both expressions and exiting. Warm wall time covers sending a polynomial to an initialized interpreter through reading its expressions back. Each interpreter performs one untimed solve of each case before timing. Solvers run sequentially, the order reverses on alternating repetitions, and repeated calls can reuse their normal in-process caches. Filesystem caches are left warm. The JSON records the raw expressions, all wall times, machine and software versions, and a digest of each checkout's engine sources and installed solver binaries.

~~~sh
python3 benchmarks/resolution_zeta.py --repeats 5 --output /tmp/zeta-times.json
~~~

Use `--atlas-root /path/to/built/candidate --baseline /path/to/built/baseline` to compare two Atlas builds with the same interpreter and Singular installation. The external reference is optional and used only by this benchmark. A missing result, Singular error or algebraic disagreement fails the run.

### Measurements on the headless host

The November 21, 2026 resolution audit repeated the comparison on logical
CPU 5 of the same Ryzen 7 6800H with Python 3.14.4 and Singular 4.4.1.
Both exact zetas agreed on every trial. Median wall times in milliseconds
from three repetitions were as follows. Repeat with
`taskset -c 5 python3 benchmarks/resolution_zeta.py --repeats 3`.

| Germ | Atlas fresh | Singular fresh | Atlas warm | Singular warm |
| --- | ---: | ---: | ---: | ---: |
| Ordinary double point | 58.53 | 167.57 | 2.68 | 142.87 |
| Cubic cone | 83.24 | 171.71 | 2.96 | 135.28 |
| A₆ surface | 60.55 | 1346.40 | 5.37 | 1324.72 |

For intrinsic resolution without zetas, a separate comparison measures the
one-blowup cusp cylinders and verifies both affine charts independently.
[Intrinsic resolution timings](intrinsic-binomial.md)

Median wall times in milliseconds from five runs per case and scope on 2026-11-14. The AMD Ryzen 7 6800H ran Linux x86-64, Python 3.14.4 and Singular 4.4.1. The driver and its children were pinned to logical CPU 5 with `taskset -c 5`. Other host activity continued. The Atlas source-and-binary fingerprint prefixes were `a67f9d3d2d08` for the candidate and `694c612747fc` for the pre-migration baseline.

| Input | Candidate fresh | Baseline fresh | Singular fresh | Candidate warm | Baseline warm | Singular warm |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary double point, $x^2+y^2+z^2$ | 38.15 | 302.52 | 170.33 | 1.99 | 7.23 | 136.94 |
| Cubic cone, $x^3+y^3+z^3$ | 37.28 | 286.67 | 172.38 | 1.48 | 3.76 | 135.81 |
| A₆ surface, $x^7+y^2-z^2$ | 39.99 | 321.79 | 1351.45 | 4.34 | 22.04 | 1307.31 |

The ordinary double point and the cubic cone use the sparse point-chart verifier without importing SymPy. Their fresh baseline-to-candidate speedups were 7.93× and 7.69×. For the longer A₆ chain, fresh wall time improved 8.05× and warm wall time improved 5.07×. Across all three inputs the candidate was 2.55–5.07× faster than the warm baseline and 4.46–33.80× faster than fresh Singular. All 90 timed requests passed both exact invariant checks.

### Embedded identity charts for conjugate plane branches

The native recognizer starts over $\mathbb Q$, computes the quadratic
splitting field of the tangent lines, and returns equations and multiplicities
for the branches through the origin. For a quadratic support it constructs
the two lines directly. For curved branches it factors the reduced equation
over that field. The public solver verifies the original input on one marked
identity chart before returning it. When the equation uses two coordinates
of a larger ambient space, the recognizer factors in those two variables and
the solver verifies the chart in every original coordinate. [Native recognizer](../native/conjugate_plane_crossing.cpp)

The Singular comparison starts with $\mathbb Q(i)$, which splits the tangents
in all five positive examples. It factors the same full input, checks that
the powered factors multiply back to it, and evaluates the two-by-two gradient
minor in the active coordinates at the origin. Each trial checks agreement on whether
the identity works and the multiplicity of both branches. The controls are
an irreducible quartic node and a cusp. [Equations and driver](conjugate_plane_crossing.py)

Run `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c 5 python3 benchmarks/conjugate_plane_crossing.py --trials 9`.
The table shows median wall milliseconds for nine trials after one warm-up
per case, with alternating order on logical CPU 5 of an AMD Ryzen 7 6800H,
Python 3.14.4 and Singular 4.4.1. All columns include parsing. The two
resolution columns include complete embedded geometry with zetas disabled.
The second bypasses the conjugate identity trial and uses point blowups on
the plane or a blowup along the singular line on the cylinder. The last two columns time the recognition test alone, including
transport to the native kernel or the warm Singular process.

| Input | Atlas resolution | Atlas without identity trial | Atlas criterion | Singular criterion |
| --- | ---: | ---: | ---: | ---: |
| $x^2+y^2$ | 1.349 | 5.424 | 0.141 | 0.395 |
| Two lines with rational coefficients | 1.518 | 5.614 | 0.163 | 0.483 |
| $(y-x^2)^2+x^2$ | 2.014 | 5.384 | 0.752 | 0.751 |
| Curved branches of order three times a unit | 9.516 | 12.551 | 0.959 | 0.979 |
| Irreducible node $y^2+x^2(1+x^2)$ | 5.544 | 5.309 | 0.417 | 0.522 |
| Cusp $y^2-x^3$ | 6.126 | 6.082 | 0.089 | 0.278 |
| Cylinder $x^2+y^2$ in coordinates $(x,z,y)$ | 1.351 | 0.973 | 0.127 | 0.267 |

The identity reduced the blowup count from one to zero in all five positive
cases. The complete three-dimensional identity chart took 0.378 ms longer
than the binomial blowup. The extra trial cost 0.235 ms on the irreducible
node and 0.044 ms on the cusp. The two systems' curved-branch criteria were
within 0.020 ms of one another in this run.

### Local monodromy on nearby strata

The table gives median wall times in milliseconds on a 13th Gen Intel Core
i7-1355U with Python 3.14.7 and Singular 4.4.1. Run
`taskset -c 5 python3 benchmarks/nearby_monodromy.py --trials 9` to repeat
the comparison. Each case has one warm-up and nine measured pairs on one
logical CPU, with alternating solver order. [Benchmark driver](nearby_monodromy.py)

Both systems use the same rational polynomial. Atlas starts after the origin
resolution and times the additional call that identifies the nearby loci and
returns their factored zetas. This call includes the search for transverse
compositions, which decomposes the critical locus. Singular receives the
indicated normal coordinates, sets the remaining coordinates to one, and runs
`gmssing.lib`'s `monodromy` on the resulting isolated transverse germ. Its
timing includes the request to a warm Singular process and delivery of the
Jordan data. Outside the timed interval the driver converts that data to the
unreduced Lefschetz convention and checks the multiplicity of every root
against Atlas on the indicated locus.

The locus $x^2+y^2+z^2=x=0$ has no rational point except the origin, so no
rational slice exists. For that row Singular receives Atlas's certified
transverse germ $u_1^2+u_2^5$ in the ring `ds` and computes its monodromy.
Atlas still finds the factorization $f=G(h)$ inside the timed call.

| Polynomial | Normal coordinates | Atlas (ms) | Singular (ms) |
|---|---|---:|---:|
| $x^4y^3$ | $x$ | 0.216 | 4.057 |
| $x^3+y^4z$ | $x,y$ | 0.635 | 5.147 |
| $x^2+y^2z+y^3$ | $x,y$ | 0.831 | 3.765 |
| $xy+z^5t$ | $x,y,z$ | 0.769 | 4.985 |
| $x^2+y^2+tz^2+z^3$ | $x,y,z$ | 1.043 | 4.216 |
| $x^2+y^3+y^4$ in $x,y,z$ | $x,y$ | 0.594 | 4.125 |
| $(x+yz)^2+x^3$ | $x,y$ | 1.587 | 4.196 |
| $(x^2+y^2+z^2)^2+x^5$ | germ $u_1^2+u_2^5$ | 2.550 | 4.693 |

The first six rows took 0.12–0.16 ms on the earlier AMD Ryzen 7 6800H
measurement, before the composition search was added. Every median remains
below Singular's on this machine.

The two-smooth-branch cases were measured on an AMD Ryzen 7 6800H, Python
3.14.4 and Singular 4.4.1, with nine warm alternating pairs pinned to CPU 6.
Run `taskset -c 6 python3 benchmarks/nearby_monodromy.py --contacts-only --trials 9`.
The remaining coordinates take value one in each Singular slice. Atlas keeps
them symbolic and determines the generic transverse contact. All cyclotomic
multiplicities agreed.

| Polynomial | Normal coordinates | Contact order | Atlas (ms) | Singular (ms) |
|---|---|---:|---:|---:|
| $(xz-y^2)(xz+yz-y^2)$ | $y,z$ | 3 | 4.654 | 3.448 |
| $y(x^2+y^3+yz^3)$ in four variables | $x,y$ | 2 | 1.667 | 2.426 |
| $y(x^2+y^3+yz^3+yt^3)$ | $x,y$ | 2 | 1.596 | 2.352 |
| $y(x^2+y^3+yz^3+yzt)$ | $x,y$ | 2 | 1.926 | 2.333 |

The full Atlas search for the conics took 1.206 ms longer than Singular's
supplied slice. A separate eleven-call profile measured 0.127 ms for the contact
certificate and 4.468 ms for the search for transverse compositions.

### Topological zeta reduction from certified strata

The native reducer builds each stratum's denominator from the components that meet there. It adds the resulting rational functions in a balanced tree, cancelling common factors at each addition. The measurements below start with the same certified strata and include producing the factored expression, expanded numerator and ordered pole records. Each of the seven inputs reproduced its complete topological zeta record. [Raw samples and record hashes](topological-reduction-timings.json)

| Charts | Components | Strata | Previous median | Balanced median | Speedup |
|---:|---:|---:|---:|---:|---:|
| 598 | 170 | 604 | 37.20 ms | 7.72 ms | 4.82× |
| 3,915 | 566 | 3,860 | 2,210.52 ms | 77.17 ms | 28.64× |

The 598-chart case used seven alternating pairs and the 3,915-chart case used three. For a smooth germ, a node and a cusp the absolute change ranged from a 0.1 μs saving to a 1.7 μs increase. These CPU measurements cover reduction after resolution.

After installation, the full 3,915-chart CLI resolve with both zeta functions took **6.703 s → 4.763 s** across three alternating fresh-process pairs. The 598-chart warm API resolve took **0.398 s → 0.358 s**. Both versions returned identical charts, atlases, labelled complexes and zeta functions. [Post-install samples and checksums](topological-reduction-timings.json)

### Verifying the 3,915-chart fan

The five-variable embedded solve with both zetas took **5.535 s → 2.348 s** (2.36×) across three alternating fresh CLI pairs on one Ryzen 7 6800H core. Both builds used the balanced zeta reducer. The timed command includes startup and writing the full 19.27 MB JSON result. Repeated calls to the public solver in a warm interpreter took **4.413 s → 1.837 s**. [Command, samples and output hashes](fan-verification-3915.json)

| Phase in a separate full CLI profile | Before | After |
|---|---:|---:|
| Euler strata on the owned charts | 1.222 s | 0.083 s |
| Normal crossings | 0.977 s | 0.090 s |
| Remaining fan work, including pullbacks, chart records and incidence | 2.051 s | 1.381 s |
| Newton chart generation | 0.275 s | 0.323 s |
| Zeta reduction | 0.083 s | 0.081 s |
| Other solver work | 0.027 s | 0.028 s |
| JSON encoding, decoding and formatting | 0.284 s | 0.257 s |
| Startup, transfers and remaining CLI work | 0.253 s | 0.254 s |
| **Total** | **5.173 s** | **2.497 s** |

Chart verification accounted for 82% of the original profile. The kernel now certifies transverse coordinate divisors and one hypersurface with a single ideal test. It computes eligible Euler strata on disjoint coordinate tori. The verifier also recognizes canonical projection text and uses insertion ranks to order faces. Replaying the saved equations reproduced every attachment among the 565 vertices and 9,972 higher-dimensional cells, the 3,860 nonzero strata and both complete zeta records. [Proofs for the native chart operations](../native/resolution-algorithms.md#9-operations-for-the-blowups)

#### Pullbacks and Jacobian orders on the regular fan

The 1.381 s of remaining fan work in the preceding profile includes verifying chart maps, constructing strict equations, and assembling the labelled complex. In a fresh profile of that build, general native chart calls took 538 ms of 1.241 s. Python spent another 236 ms decoding and formatting the strict equations. Timers inside the native operation attributed 330 of 509 ms to computing polynomial Jacobian determinants.

The kernel now applies the common linear change to the original polynomial once, then processes the 3,915 verified cones in 62 blocks. Each ray gives the orders of the pulled-back equation and volume form. The kernel emits the strict polynomial in both sparse and display form. All 3,915 crossings and Euler calls still use the verified equations. [Derivation](../native/resolution-algorithms.md#95-affine-chart-maps)

| Remaining fan work in a separate matched profile | Before | After |
|---|---:|---:|
| Native chart calculation and transfer, including strict-equation text in the new build | 731 ms | 104 ms |
| Python strict-equation decoding and formatting, or reading native result headers | 319 ms | 10 ms |
| Projection formatting and verification | 134 ms | 124 ms |
| Collecting faces and assembling the labelled complex | 131 ms | 77 ms |
| Certifying the fan cover | 84 ms | 95 ms |
| Preparing owned fibres and divisor ideals | 71 ms | 78 ms |
| Other chart setup and records | 251 ms | 210 ms |
| **Total excluding crossings and Euler strata** | **1.721 s** | **0.698 s** |

Five alternating pairs with timers only at the fan, crossings and Euler boundaries gave median residual times of **1.880 s → 0.789 s** (2.38×). The final fresh CLI median was **2.889 s → 2.042 s** over five further alternating pairs on the same shared host. Each pair included the full JSON transfer and both zetas. Warm solver calls in separate paired runs fell from 2.192 s to 1.154 s. Reading the saved equations reproduced the labelled complex, every codimension-one attachment, all 3,860 nonzero strata and the complete monodromy and topological zeta records. [Raw samples, disjoint profiles and record hashes](fan-chart-pullback-3915.json)

#### Projection formatting and verification on the regular fan

On this input, 15,660 of the 19,575 projection coordinates are single monomials. The previous formatter sorted all 97,875 possible terms, including 74,385 with zero coefficients. Replaying the chart data attributed 38.2 ms to rendering powers and joining terms, 20.9 ms to sorting, and 15.7 ms to filtering and formatting coefficients. Only 81 coordinates required comparison of alternate polynomial spellings.

The native chart batch now constructs the projections from the nonzero entries of the common linear map and the ray matrix. Six alternating full solves on the same core measured **106.5 ms → 49.5 ms** for projection formatting and verification. The new estimate includes 24.1 ms of validation and setup and 25.4 ms for the additional native computation and transfer. The latter is the median difference from replaying all 62 real chart batches through both operations in 19 alternating pairs. The historical 124 ms lies within the 100–162 ms range of the six baseline solves.

The **full CLI median fell from 1.571 s to 1.494 s** across 36 alternating fresh-process pairs, including both zetas and writing the full 19.27 MB JSON result. The median paired saving was 66.8 ms. The 31 pairs that met the predeclared low-contention criterion saved 64.3 ms. An earlier 12-pair run on a saturated host had a paired interval spanning zero. Saved-chart replay recovered all 565 vertices, 9,972 higher-dimensional cells, 31,574 codimension-one attachments, 3,860 nonzero strata and both complete zeta records. [Paired measurements, command and checksums](fan-projection-3915.json)

### Regular Newton fans in five and six variables

The fan program subdivides a singular cone at a lattice point of its fundamental parallelepiped. It used to take the best of 96 sampled multiples of each coordinate residue and stopped at 16,000 rays or 120,000 cone records. It now takes the best point of the whole parallelepiped, by enumeration up to index 4,096 and from the Hilbert basis of a larger cone. From 4,096 cones on it also builds the fan of a second scoring rule and keeps the smaller one. A Hilbert basis that takes more than two seconds of processor time is dropped for the sampled point. The program has no count budget: it stops at the number of cones whose charts its caller can hold in memory.

| Germ | Previous program | Previous, count budgets lifted | Current program |
|---|---|---|---|
| `x^3*y+y^3*z+z^3*t+t^3*u+u^4` | 956 cones, 0.04 s, 15 MB | 956 cones, 0.05 s, 15 MB | 956 cones, 0.18 s, 15 MB |
| `x^3+y^5+z^8+t^9+u^9+x*y*z*t*u` | cone budget after 1.20 s | 339,349 cones, 3.40 s, 421 MB | 24,295 cones, 1.89 s, 45 MB |
| `x^3+y^6+z^7+t^7+u^8+x*y*z*t*u` | 26,045 cones, 0.24 s, 45 MB | 26,045 cones, 0.30 s, 44 MB | 7,641 cones, 0.66 s, 29 MB |
| `x^3+y^8+z^8+t^9+u^9+x*y*z*t*u` | 60,901 cones, 0.70 s, 86 MB | 60,901 cones, 0.59 s, 86 MB | 29,227 cones, 3.23 s, 89 MB |
| `x^3+y^6+z^7+t^7+u^9+v^11+x*y*z*t*u*v` | cone budget after 1.41 s | 1,769,962 cones, 22.64 s, 2,282 MB | 58,053 cones, 2.53 s, 91 MB |
| `x^3+y^5+z^7+t^9+u^10+v^10+x*y*z*t*u*v` | 41,224 cones, 0.36 s, 66 MB | 41,224 cones, 0.85 s, 66 MB | 40,145 cones, 1.24 s, 68 MB |
| `x^4*y+y^3*z+z^3*t+t^4*u+u^3*v+v^3` | cone budget after 0.80 s | 249,895 cones, 5.13 s, 330 MB | 250,208 cones, 8.07 s, 344 MB |
| `x^2*y+y^2*z+z^4*t+t^4*u+u^2*v+v^4*x` | cone budget after 0.67 s | 135,936 cones, 2.76 s, 186 MB | 108,886 cones, 3.34 s, 158 MB |
| `x^3*y+y^2*z+z^4*t+t^4*u+u^4*v+v^2*x` | cone budget after 0.68 s | 629,767 cones, 14.00 s, 802 MB | 556,356 cones, 28.13 s, 742 MB |
| `x^2*y+y^6+z^4+z^2*t^2+t^5+u^3+v^7+u*v^5` | cone budget after 0.59 s | 150,995 cones, 2.87 s, 204 MB | 80,114 cones, 2.60 s, 119 MB |
| `x*y-z*t+u^3+v^4` | 4,669 cones, 0.07 s, 19 MB | 4,669 cones, 0.16 s, 19 MB | 4,640 cones, 0.17 s, 20 MB |

Times are medians of three runs of the program on one request with no cone limit (one run with the budgets lifted), next to its largest resident memory. Every fan below 60,000 cones passed the script's independent check: determinant one on each cone, a common minimal Newton vertex, interior facets shared by two cones, and sections filling the simplex. The exact search does not win everywhere. On `x^4*y+y^3*z+z^3*t+t^4*u+u^3*v+v^3` it gives 0.1% more cones than the sampled points, and the three invertible polynomials keep fans of 10^5 cones or more. The program is slower per cone because it searches each parallelepiped and builds a second fan for comparison. That cost is small against the charts, which take half a millisecond to a millisecond each. [Script](newton_fan_subdivision.py) · [Timings of the three programs](newton-fan-subdivision-i7-1355u.json)

The topological zeta kernel adds the strata of such an atlas pairwise. It now sorts them first by their candidate poles, most negative first, so that the sums of few strata share their denominators. The reduced fraction is the same. On the strata of two of the cusps the reduction took:

| Atlas | Components | Nonzero strata | Candidate poles | Given order | Sorted by candidate poles |
|---|---:|---:|---:|---:|---:|
| `x^3+y^5+z^8+t^9+u^9+x*y*z*t*u`, 24,295 charts | 3,649 | 25,911 | 346 | 0.878 s | 0.269 s |
| `x^3+y^5+z^7+t^9+u^10+v^10+x*y*z*t*u*v`, 40,145 charts | 4,144 | 46,367 | 1,000 | 13.68 s | 1.652 s |

Each time is the median of three calls of the kernel on the saved numerical data of the atlas, on the same host. The answers of both orders have the same text. [Order invariance and direct evaluation](../tests/test_topological_reduction.py)

The Zoo record builder calls `./atlas resolve EQ --vars ... --compute cpu --quick --mode embedded --monodromy --json`. The table has one run of that call for each germ, before and after the changes above, with the largest resident memory of one process of the run. Both columns were measured in the same hour on the same host, where other jobs kept the load average near 5. The quick worker stops itself after 55 s, and the Zoo screen stops a call after 50 s.

| Germ | Before | After |
|---|---|---|
| `x^3*y+y^3*z+z^3*t+t^3*u+u^4` | resolved, 2,275 charts, 1.7 s, 108 MB | resolved, 2,275 charts, 1.8 s, 109 MB |
| `x^3+y^6+z^7+t^7+u^8+x*y*z*t*u` | inconclusive at 24.5 s, 843 MB | resolved, 7,641 charts, 5.5 s, 242 MB |
| `x^3+y^5+z^8+t^9+u^9+x*y*z*t*u` | inconclusive at 21.5 s, 273 MB | resolved, 24,295 charts, 15.7 s, 725 MB |
| `x^3+y^8+z^8+t^9+u^9+x*y*z*t*u` | inconclusive at 20.0 s, 1,098 MB | resolved, 29,227 charts, 19.8 s, 908 MB |
| `x^3+y^5+z^7+t^9+u^10+v^10+x*y*z*t*u*v` | inconclusive at 19.0 s, 168 MB | resolved, 40,145 charts, 38.7 s, 1,446 MB |
| `x^3+y^6+z^7+t^7+u^9+v^11+x*y*z*t*u*v` | inconclusive at 27.3 s, 1,144 MB | resolved, 58,053 charts, 57.3 s, 2,902 MB |
| `x^4*y+y^3*z+z^3*t+t^4*u+u^3*v+v^3` | inconclusive at 25.6 s, 461 MB | inconclusive at 53.0 s, 440 MB |
| `x^2*y+y^2*z+z^4*t+t^4*u+u^2*v+v^4*x` | inconclusive at 25.4 s, 730 MB | at work when the worker stopped at 55.4 s, 987 MB |
| `x^3*y+y^2*z+z^4*t+t^4*u+u^4*v+v^2*x` | inconclusive at 25.1 s, 715 MB | at work when the worker stopped at 55.3 s, 199 MB |
| `x^2*y+y^6+z^4+z^2*t^2+t^5+u^3+v^7+u*v^5` | inconclusive at 21.0 s, 1,146 MB | resolved, 21,390 charts, 47.4 s, 1,405 MB |
| `x*y-z*t+u^3+v^4` | resolved, 23,308 charts, 9.5 s, 895 MB | resolved, 16,369 charts, 13.3 s, 614 MB |

A single run varies with the other jobs on the host. Inside the solver the last germ took 10.9 s and 11.8 s before and 8.7 s and 9.3 s after, and an earlier pass of the table at a load average of 10 to 20 took two to three times as long on every row. Every resolved record has a complete dual complex and both zeta functions. The Euler characteristic of the Milnor fibre read from each monodromy zeta agrees with an independent count: Kouchnirenko's number for the three cusps in five variables (Milnor numbers 1,890, 2,423 and 3,248), and the Sebastiani–Thom products 7·10·12 = 840 for the join and 1·6 for the last germ.

On the three invertible polynomials the Newton method has no candidate it can use. For `x^4*y+y^3*z+z^3*t+t^4*u+u^3*v+v^3` its own fan and both convenient completions have more than 244,920 cones, the number whose charts fit in half the 24 GB then available, so it stopped with that reason and the smooth-centre rules ran next. They returned no atlas, which is what the table shows as inconclusive. For `x^2*y+y^2*z+z^4*t+t^4*u+u^2*v+v^4*x` a completion of 237,252 cones fits, is constructed in 35 s and does not resolve the germ.

### Newton coordinate choices

The native kernel returns the axial intercepts, their volume product, and the expansion budget estimates for every donor coordinate in one call. Atlas keeps this result with each coordinate trial. A shear that changes the polynomial gets fresh statistics before the trial is ranked.

| Intrinsic resolution | Terms | Native calls | Time in axial statistics | Full CLI median | Median paired saving |
|---|---:|---:|---:|---:|---:|
| Five variables, 13 charts | 3,065 | 10 → 1 | 32.6 → 3.4 ms | 472 → 448 ms | 28 ms |
| Seven variables, 13 charts | 3,010 | 14 → 1 | 56.9 → 4.0 ms | 523 → 468 ms | 53 ms |

The CLI timings include startup, both zetas and JSON output, with 15 alternating fresh-process pairs per input on the same CPU. Both labelled complexes and both zetas matched in every pair with SymPy imports blocked. A separate comparison reproduced all 651 ordered coordinate choices on 154 inputs, including trials that exhausted the eight-candidate limit and shears whose prospective axial term cancelled. [Inputs, commands, raw timings and record hashes](newton-axial-reuse.json)

#### Native chart equations and intrinsic orbit restrictions

On the two 13-chart inputs above, the largest cost after axial statistics was decoding each full strict transform and sending its exponents back to compute the orbit sections. The verifier now returns a sparse equation containing every term that survives on at least one exceptional coordinate hyperplane. The existing orbit test then restricts those terms to each individual face. Five variables require 57 of 39,845 chart terms. Seven variables require 85 of 39,130. The complete strict equations still supply the published charts and the zeta computation. The producer formats those equations directly from native chart exponents in graded lexicographic order. [Boundary restriction proof](../native/resolution-algorithms.md#95-affine-chart-maps)

| Median time | Five variables | Seven variables |
|---|---:|---:|
| Decode strict terms and request orbit restrictions | 228.7 → 1.0 ms | 266.6 → 2.1 ms |
| Format producer chart equations and adapted input | 167.1 → 28.7 ms | 163.6 → 28.8 ms |
| Full CLI, 29 paired runs per input | 863 → 478 ms | 935 → 524 ms |
| Median paired full CLI speedup | 1.81× | 1.78× |

The stage timings use worker CPU clocks across 15 separate pairs. The full CLI timings include startup, both zetas, formatting JSON and transferring the entire result. Every timed run matched the previous mathematical record. The two CLI series used the same native libraries on both sides and alternated old and new code. The first series shared a busy core. The second measured 716 → 401 ms in five variables and 591 → 355 ms in seven. The largest remaining measured worker operation is native fan verification and transfer, taking 106 and 115 ms respectively in the stage profile. Replaying the saved charts reproduced all six labelled incidences across both inputs, all ten nonzero strata and both complete zeta records per input. [Commands, individual samples, stage timings and exact output hashes](newton-chart-equations.json)

#### Formatting the independently verified fan equations

In the previous profile, fan verification and transfer took 106 ms in five variables and 115 ms in seven. Separate timings inside the kernel showed that formatting the full strict equations accounted for 54% of this stage in both cases. The verifier now sorts and formats its own verified exponents with the producer’s native formatter. It computes the exact rational coefficient strings once per block of cones. [Derivation](../native/resolution-algorithms.md#95-affine-chart-maps)

| Median time | Five variables | Seven variables |
|---|---:|---:|
| Strict equation formatting, instrumented native replay | 33.43 → 10.60 ms | 33.48 → 9.60 ms |
| Complete fan stage, measured in the resolver | 100.10 → 58.59 ms | 104.68 → 62.88 ms |
| Full CLI wall time, original → final build, 15 pairs | 210.5 → 191.4 ms | 236.2 → 217.3 ms |
| Full CLI wall time saved, median within those pairs | 19.1 ms (1.10×) | 19.8 ms (1.09×) |

The native replay alternated 17 pairs on the three actual request packets per input. Before the change, the general polynomial printer took 26.6 and 25.2 ms, and converting to graded order took 7.0 and 8.3 ms. On the optimized build, writing the complete sparse equations took 10.3 and 10.7 ms, while parsing the input took 8.2 and 7.3 ms. The resolver profile used 14 separate pairs and included packing, copying, decoding, release and the same response hash on each build. Copying and decoding the reply took about 2 ms.

The first full CLI comparison used 44 alternating fresh-process pairs per input on a shared host, from startup through both zetas and complete JSON output. The median paired savings were 36.5 ms (1.12×) and 30.8 ms (1.10×). After a change to release temporary FLINT buffers on allocation failure, 15 fresh pairs per case compared the final build directly with the original. The final build was faster in 14 of 15 pairs on each input. Every timed run matched the reference mathematical record. Independently replaying the saved equations reproduced all 13 charts per case, both labelled intrinsic complexes, every incidence and both full zeta records. All six native replies also matched byte for byte. [Commands, phase timings, raw pairs and verification records](newton-fan-verification-format.json)

### General blowups and intrinsic chains

The following measurements compare the previous native release with the sparse chart migration on the same headless CPU. Each sample used the public CPU resolver with both zeta functions enabled. Each pair ran in a fresh interpreter, then repeated the same request in that interpreter. The five pairs per input alternated the release order on CPU 4. The zeta expressions, number of cells and completion status agreed for every timed request. Cold timings include interpreter startup and worker initialization. These figures compare Atlas versions.

| Input and mode | Previous cold | Native cold | Previous warm | Native warm |
|---|---:|---:|---:|---:|
| $(x+y)^2+z^3+x^3$, embedded | 623 ms | 215 ms | 390 ms | 160 ms |
| $(xy-z^2)^2+x^5+y^5$, embedded | 718 ms | 296 ms | 479 ms | 229 ms |
| $x^7+y^2-z^2$, intrinsic with embedded companion | 244 ms | 39 ms | 15.7 ms | 7.6 ms |

The default-mode audit traces plane, chain, graph and canonical-centre examples. The current driver uses native inputs by default. The `--symbolic-inputs` option exercises the compatibility adapter for existing Python callers. [Production path inventory](symbolic-paths.md)

## Affine Euler characteristics on the double-quadric resolution

On the Ryzen 7 6800H, Atlas computed the compactly supported Euler characteristic of the affine chart $(zt-u^2)^5+1+z^5+t^5+u^5=0$ as 145 in three trials. Median calculation CPU time was 2.68 ms, and median fresh-process wall time was 61 ms. Singular 4.4.1 returned 145 in one trial with `chern.lib::EulerAff`. Its other two trials reached the 15-second wall limit.

Both systems also found $-99$ on $x^{11}+y^{11}=1$ and $16$ on $x^2y^2+x^2z^2+y^2z^2=1$. For those two controls Atlas used less calculation CPU time (1.53 and 1.76 ms versus 9 and 31 ms) and had higher fresh-process wall times (62 and 63 ms versus 29 and 51 ms). [Comparison script](euler_lattice.py) and [all trials and conditions](euler-lattice-ryzen-6800h.json).

For the contact fourfold the strict equation restricts on its most expensive chart to $A h^2-(q^3+u^3+1)h+1=0$, with $q=zt-u^2$ and $A=2q^6+3z^6+5t^6+7u^6+1$. Atlas obtained Euler characteristic $-622$ in all three trials, with median 0.463 s calculation CPU and 0.524 s fresh-process wall. Singular reached its 15-second cutoff in all three trials. For the control $xy^2+y+1=0$, both returned zero. The median process wall times were 62 ms for Atlas and 28 ms for Singular. [All contact and control trials](euler-contact-ryzen-6800h.json).

## Shared torus verification

Restricting each chart to its coordinate hyperplanes once reduced the median time for a complete warm intrinsic resolution. Seven timed runs per version and case alternated between the original and updated verifier. Every run checked the same owned atlas and labelled incidence data. Values are milliseconds on the Ryzen 7 6800H host. The OpenCL runs used its Radeon 680M. [Raw samples, input polynomials and version details](torus-section-timings.json)

| Workload | CPU before → after | OpenCL before → after |
|---|---:|---:|
| 191 charts, 409 monomials | 1298.3 → 1104.8 | 1182.8 → 1014.3 |
| 598 charts, four variables | 453.2 → 395.0 | 381.0 → 338.9 |

For the 191-chart intrinsic CPU solve, the native kernel now filters the strict transform to its value and first derivatives on the owned fibre before checking crossings. Seven alternating before-and-after pairs gave median solve times of **1.355 s → 0.568 s** in fresh processes and **0.601 s → 0.276 s** after one warm-up. Each solve returned identical chart equations and all 39 labelled edges. These solve timings exclude imports and output serialization. An independent full CLI comparison, including both, measured **1.670 s → 0.806 s** across seven pairs. After installation, seven more full CLI pairs gave **1.454 s → 0.647 s** with the same labelled complex. The live verifier checked 325 strict-transform terms across 191 charts. All timings in this comparison used the intrinsic resolution with optional zeta calculations disabled. [Samples and output hashes](fan-crossing-timings.json)

The installed verifier also reduced the median warm CPU time for the 598-chart reference from **392.10 ms to 355.45 ms** across five alternating pairs. All five runs improved and reproduced the same chart equations and labelled intrinsic complex. [Samples and geometry hash](fan-crossing-timings.json)

## Published inputs and the four-variable germ

The [comparison driver](published_comparison.py) invokes only the Atlas CLI. It checks two published reference cases and records a four-variable mixed-term germ in both modes. Times below are medians of **5 fresh CLI invocations** on the i7-1355U laptop. Each invocation includes process startup, the calculation, and writing the full JSON output. Each case/backend received one untimed warm-up. The driver alternates case order and checks the geometry checksum on every resolved run. [Per-run samples and checksums](atlas-reference-cases.json)

| Input / mode | Atlas outcome | Fresh CPU CLI | Fresh OpenCL CLI |
|---|---|---:|---:|
| `x^7+y^2-z^2`, intrinsic | 7 charts, 6 rational (−2)-curves in a path | 106.2 ms | — |
| `x*y^2*z^3-t^6`, embedded | 12 charts, 8 vertices, 15 edges, 8 triangles | 126.6 ms | — |
| Same binomial, intrinsic | 12 charts, 7 vertices, 12 edges, 6 triangles | 120.0 ms | — |
| `x^5+z*y^3+z^15+t^4*x+t^8`, intrinsic | 598 charts, 99 vertices, 251 edges, 153 two-cells | 190.8 ms | 227.2 ms |
| Same polynomial, embedded | 598 charts, 169 vertices, 593 edges, 720 two-cells, 295 three-cells | 190.5 ms | 220.4 ms |

For the 598-chart germ the GPU processed all 12,558 chart–monomial pairs. CPU and GPU produced identical chart maps, strict transforms, geometric components and cell attachments. In intrinsic mode the native chart batch took a median of 0.088 ms on CPU and 12.020 ms on OpenCL including device setup and transfers.

The intrinsic resolution of the A₆ surface produces six genus-zero curves of self-intersection −2 in a chain. The driver checks the vertices, their degrees and the connected path.

For the four-variable binomial, Atlas used eight smooth codimension-two blowups. Blanco and Frühbis-Krüger reported 9 seconds and 240 final charts for Singular’s `resbinomial` on this input. Their general `resolve` routine exceeded 7,200 seconds. The published run used a 2.13 GHz Core i3-330M with 4 GB of RAM, and its timing covered a different implementation and output. A same-machine speed ratio remains unknown. [Study, §5, Table 1](https://arxiv.org/pdf/1109.1655#page=10)

To reproduce after `make gpu`, run `python3 benchmarks/published_comparison.py --gpu-target --output /tmp/atlas-reference-cases.json`. Omit `--gpu-target` for a CPU-only machine.

## Skipping saturation during resolution

Atlas can return the original ideal when it proves the multiplier avoids every associated prime, including embedded primes. The bounded certificate uses a verified decomposition and falls back to saturation when the proof is inconclusive. On the three B9 chart inputs, nine isolated trials gave median Atlas certificate times of 12.4, 23.8 and 23.2 ms. Singular's component checks took 19.6, 77.6 and 239.4 ms with the inputs already loaded. Direct Singular saturation and ideal equality were faster than the Atlas certificate on all five small controls. [Inputs and driver](component_regularity.py) · [Individual trials and conditions](component-regularity-ryzen-6800h.json)

In the full intrinsic resolution of the benchmark surface, those three checks took 35.8, 45.7 and 73.4 ms. The previous build spent 368.6 seconds saturating chart 1 and was still saturating chart 22 after 511 seconds. All 36 chart records after B8 matched. At the 90-minute comparison limit, Atlas was reducing derivatives for maximal contact on chart 23 during B9 centre selection. The worker peaked at 1.31 GiB. [Surface equation, public command and measured stages](component-regularity-surface-ryzen-6800h.json)

## Residual order at smooth rational points

During centre selection, Atlas can compute the residual order on a smooth frame when it proves the working set is a finite set of rational points. It can also exclude a direction for maximal contact when the directional Taylor expansion vanishes through the required degree at every eligible point. Atlas still constructs the global equations for the chosen centre, which can be a curve through one of those points. [Regression tests](../tests/test_resolution_point_order.py)

The comparison covers orders on translated and implicit frames, rational point support with multiplicities and open conditions, and derivatives for maximal contact. Over nine alternating trials, Atlas had the lower median on 14 of 16 inputs. On B9 chart 23, Atlas certified order six in 11.75 ms versus 35.79 ms in Singular. Computing six successive derivatives on that chart took 13.81 s versus 22.45 s, and all seven polynomials agreed coefficient by coefficient. Singular was faster on two small derivative chains, taking 0.320 ms versus 0.361 ms on the translated frame and 0.451 ms versus 0.589 ms on the coupled frame. [Benchmark driver](resolution_point_order.py) · [Inputs, conditions and individual trials](resolution-point-order-ryzen-6800h.json)

The public CLI comparison used a frozen build that also contained concurrent resolution changes. It reproduced all 36 chart records after B8 on the hard surface and all 16 chart centres available for comparison during B9 selection. A separate comparison isolated the point-order change on five smaller canonical examples. The certificate did not fire on those examples, and Atlas with the change won 17 of 30 timing pairs, with a median speedup of 1.014×. [Full surface run and matched CLI timings](resolution-point-order-surface-ryzen-6800h.json)

On chart 23 the full run certified order six in 11.22 ms and reached coordinate division after 28 min 49 s. At the 90-minute limit, B9 selection was still open. The worker peaked at 3.81 GiB and spent its final 48 min 13 s building an elimination basis to divide by the B8 coordinate. In a separate replay, Atlas set that coordinate to zero and certified a point on the open section where the residual polynomial was nonzero. This proved nondivisibility in a median of 69.95 ms across nine trials. Singular confirmed the result with a nonzero five-term remainder. [Chart operations and section comparison](resolution-point-order-surface-ryzen-6800h.json)

## Arithmetic on chart coordinates

These runs isolate a session operation on a prepared chart. In the graph ring with relation $tx=y$, multiplication by $t$ sends $x+k$ to $y+kt$. The coefficient-division case works over $\mathbb Q(a)$ with $a^2=2$. The comparison excludes the resolution, ring declarations, operand preparation and verification of the answers. It includes the returned polynomial. Five alternating trials each measured 256 operations after an untimed warm-up on logical CPU 11 of a Ryzen 7 6800H. [Driver and exact checks](session_chart_arithmetic.py) · [Per-trial samples and conditions](session-chart-arithmetic-ryzen-6800h.json)

| Chart operation | Atlas (µs) | Singular 4.4.1 (µs) |
| --- | ---: | ---: |
| chart product | 98.30 | 3.32 |
| coefficient division | 207.59 | 9.46 |

The recorded Atlas medians are slower on both operations. To repeat with the same batch size, run `python3 benchmarks/session_chart_arithmetic.py --trials 5 --batch 256` on one logical CPU.

## Three graph branches with cuspidal contacts

For `z*(z-y^2+x^3)*(z-y^2+x^3-x^4-y^3)`, run
`python3 benchmarks/three_graph_contact.py --timeout 10 --repeats 3`.
Each trial starts a new process, includes startup and output, and checks
both returned rational functions exactly outside the timed interval. On
2026-11-19 the host ran Linux x86-64 on an AMD Ryzen 7 6800H and Singular
4.4.1. The jobs ran serially in alternating order without CPU pinning.

| Input to solver | Three wall times (ms) | Median (ms) |
|---|---|---:|
| Atlas from the polynomial, `--zetas-only --quick --compute cpu` | 67.839, 46.110, 45.996 | 46.110 |
| Singular from the polynomial, `resolve` with all charts followed by `zetaDL` | >10000, >10000, >10000 | >10000 |
| Singular supplied with the six plane charts and their incidence | 7.848, 7.715, 7.591 | 7.715 |

The direct Singular resolution also exceeded 100 seconds on a separate
attempt. With the plane charts supplied, Singular computes the exact
root differences, contact orders, discrepancies and both rational functions.
It reproduces the Atlas results and runs faster on this smaller task.
[Timing driver](three_graph_contact.py) · [Prescribed-chart calculation](three_graph_contact.sing)

## Four graph branches with cuspidal contacts

Adding the factor `z-y` gives six pairwise contact differences and eight
exceptional curves in their plane resolution. On the same host and software
versions as above, the quartic comparison used fresh processes in alternating
order, with startup and JSON output included. Both completed calculations
agreed exactly on the topological and monodromy zeta functions.

| Input to solver | Three wall times (ms) | Median (ms) |
|---|---|---:|
| Atlas from the polynomial, `--zetas-only --quick --compute cpu` | 51.390, 53.084, 52.093 | 52.093 |
| Singular from the polynomial, `resolve` followed by `zetaDL` | >5000, >5000, >5000 | >5000 |
| Singular supplied with the eight plane charts and incidence | 43.153, 43.324, 44.123 | 43.324 |

The prescribed-chart Singular calculation was faster on its smaller input
task. It computes the six root-difference orders, Jacobian discrepancies,
cluster splittings and local contributions in the supplied charts. Repeat
with `python3 benchmarks/three_graph_contact.py --four --timeout 5 --repeats 3`.
[Timing driver](three_graph_contact.py) · [Prescribed-chart calculation](four_graph_contact.sing)

## Three translates with a common quadratic radicand

The cuspidal case uses $D=y^3-x^5$ with centres $0,y^2-x^3,y^2-x^3+x^4+y^3$.
The control uses $D=xy$ with centres $0,x+2y,3x+5y$. On the same Ryzen
6800H host, both Atlas and Singular received the original polynomial over
QQ. Each trial includes fresh process startup, calculation and output. The
driver alternated solver order and checked both returned rational functions
exactly outside the timed interval. Atlas ran `--compute cpu --zetas-only
--quick --json`; Singular 4.4.1 used `resolve` and `zetaDL`.

| Case and solver | Wall times (ms) | Median (ms) |
|---|---|---:|
| Cuspidal, Atlas | 153.136, 107.517, 105.004 | 107.517 |
| Cuspidal, Singular general resolution | >5000, >5000, >5000 | >5000 |
| Conics, Atlas | 75.513, 50.113, 47.434 | 50.113 |
| Conics, Singular general resolution | >5000, >5000, >5000 | >5000 |
| Conics, Singular using one blowup | 16.777, 16.337, 16.903 | 16.777 |

The cuspidal results agree with the expected zeta functions in the [regression fixture](../tests/fixtures/quadratic-translates.json).
For the conic control, Singular's specialized calculation verifies smoothness,
transversality, absence of triple intersections, and the projective
intersection degrees before applying the resolution formula. It is faster
than Atlas on this input and agrees exactly on both functions. [Conic calculation](quadratic_contact_conics.sing)

Repeat with `python3 benchmarks/three_graph_contact.py --quadratic cuspidal --timeout 5 --repeats 3`
and then `--quadratic conics` with the same timing options.

## Exhaustive zeta calculation and weighted companions

The cusp $y^2-x^3$ and pinch point $(1+z)(x^2-y^2z)$ ran through the public
`./atlas resolve --exhaustive --compute cpu --zetas-only --json` command. For the
quadric $x^2+y^2+z^2$ and the $E_8$ surface $x^2+y^3+z^5$ the command also
specified `--method weighted`. These Atlas runs include the weighted charts,
the ordinary embedded companion, the two zetas, and the pole check.

Each solver received the same polynomial over the rationals. Three fresh
processes per method ran serially in alternating solver order on Linux x86-64
on an AMD Ryzen 7 6800H. Timings include startup and output. The driver checked
the complete topological and alternating monodromy rational functions exactly
after each completed trial, outside the timer. Repeat with
`python3 benchmarks/zeta_completion.py --repeats 3 --timeout 100`. [Driver](zeta_completion.py)

| Case | Method | Wall times (ms) | Median (ms) |
|---|---|---|---:|
| Cusp | Atlas | 66.565, 65.189, 70.314 | 66.565 |
| Cusp | Singular, supplied blowup maps | 6.361, 5.807, 6.598 | 6.361 |
| Pinch point | Atlas | 98.104, 97.323, 96.591 | 97.323 |
| Pinch point | Singular, supplied blowup maps | 5.869, 6.848, 6.233 | 6.233 |
| Weighted quadric | Atlas with companion | 68.679, 73.142, 70.962 | 70.962 |
| Quadric | Singular, general resolution | 157.080, 157.486, 159.657 | 157.486 |
| Weighted $E_8$ | Atlas with companion | 81.138, 80.511, 82.386 | 81.138 |
| $E_8$ | Singular, general resolution | 88,727.950, 86,137.737, 88,013.801 | 88,013.801 |
| $E_8$ | Singular, diagonal formula | 5.977, 6.824, 5.888 | 5.977 |

Singular 4.4.1 used its general `resolve` and `reszeta.lib::zetaDL` for
the isolated surfaces. The library documents `zetaDL` for hypersurfaces
of dimension two. Its local Euler routine reported an error on the pinch
point. The separate Singular controls for the cusp and pinch point compute
pullbacks and Jacobians on specified blowup charts, check the strict
intersections with the exceptional fibre, and sum their contributions.
Supplying the maps makes these two controls faster than Atlas. In a separate
diagnostic run the Atlas records reported 24 ms inside the cusp solver and
55 ms inside the pinch-point solver. Roughly 45 ms of each CLI call went
to startup and output. [Singular calculations](zeta_completion_charts.sing)

The diagonal Singular control for $E_8$ checks that the input is the sum of
three pure powers with pairwise coprime exponents. It uses the compact
Newton facet and the strict transform for the two simple candidate
denominators. The Sebastiani–Thom product gives the monodromy zeta.
The identity $Z(0)=1$ and the coefficient of $1/s$ at infinity determine
the linear numerator. A'Campo's signed exponents $\chi_i$ give this
coefficient as $\sum_i \chi_i/N_i$. This formula also outperformed
Atlas on its specified family. Both general Singular surface calculations
finished in all three trials and agreed with the complete Atlas outputs.

After adding native word-range checks and ordinary continuation for weighted
declines, three further Atlas CLI trials on the same cases gave medians
of 66.351 ms (cusp), 97.123 ms (pinch point), 68.278 ms (weighted quadric)
and 79.153 ms (weighted $E_8$). Both zetas matched exactly in all 12 reruns.

## Factorization and gcd before certificate search

For each exponent $e$, both public sessions factor
$(x+1)(y^e+z)$ and compute the monic gcd of $h(x+y)$ and $h(x+z)$, where
$h=x^e+xy^2+z^2$. The comparison checks the two distinct factors, their
product with multiplicities and unit, and exact equality of the gcd to $h$.
Both rings use rational coefficients and lexicographic order.

Each trial starts a fresh public process, checks the answer, and exits.
Solver order alternates across five trials. On 2026-11-19, on a Ryzen 7
6800H pinned to logical CPU 5, the following wall times included startup.
Repeat with `taskset -c 5 python3 benchmarks/resolution_preprocessing.py`.
[Comparison driver](resolution_preprocessing.py)

| Exponent | Solver | Five wall times (ms) | Median (ms) |
|---|---|---|---:|
| $47$ | Atlas | 214.256, 215.777, 217.581, 213.270, 216.604 | 215.777 |
| $47$ | Singular 4.4.1 | 6.969, 6.005, 7.182, 6.374, 7.273 | 6.969 |
| $2^{64}+1$ | Atlas | 260.648, 259.102, 259.812, 260.901, 258.577 | 259.812 |
| $2^{64}+1$ | Singular 4.4.1 | Polynomial exponent rejected in all five trials | — |

Singular was faster on the degree-47 control and agreed on all the checks.
The larger example exercises Atlas's sparse factor search and elimination
gcd following a FLINT decline. Singular rejected the exponent before
factorization.

### Powers in a marked coefficient field

For $t^2+t+1=0$, both systems computed $(1+t)^n$ and returned $-t$ at
$n=47$ and $n=2^{64}+1$. Since $1+t=-t^2$, the exact check follows from
$n\equiv5\pmod 6$. The Atlas chart parser reduces after each binary
powering step. Singular uses its algebraic number field with a `bigint`
exponent and binary powering.

Both timings include a fresh process for each trial. Atlas invokes its
Python chart-input function, and Singular reads a script. Singular was
faster at both exponents. On the same host pinned to CPU 5, five trials
gave the following measurements. Repeat with
`taskset -c 5 python3 benchmarks/resolution_preprocessing.py --workload marked-power`.
[Comparison driver](resolution_preprocessing.py)

| Exponent | Solver | Five wall times (ms) | Median (ms) |
|---|---|---|---:|
| $47$ | Atlas | 29.484, 29.320, 28.798, 30.316, 30.778 | 29.484 |
| $47$ | Singular 4.4.1 | 6.475, 6.601, 6.884, 6.144, 6.669 | 6.601 |
| $2^{64}+1$ | Atlas | 29.877, 30.185, 29.579, 31.609, 35.319 | 30.185 |
| $2^{64}+1$ | Singular 4.4.1 | 6.974, 6.954, 6.702, 6.150, 7.456 | 6.954 |

## Does the centre lie in the singular locus?

The centre is the line with ideal $I=(x-z,y)$ in rational affine three-space. Atlas fan replay uses the ray $(1,1,0)$ in the frame $(x,y,z)=(u+w,v,w)$. Graph replay accepts the two generators of $I$ directly. Singular computes the squarefree support $h$ with `sqrfree` and independently checks both $h\in I^2$ and $(h,\partial_xh,\partial_yh,\partial_zh)\subseteq I$. All four computations agreed on every call. In the second case the equation vanishes on the entire line, but its $y$-derivative there is $z$. In the third case the reduced plane is smooth.

| Source equation | Containment | Atlas fan (µs) | Singular $I^2$ (µs) | Atlas graph (µs) | Singular Jacobian (µs) |
|---|---|---:|---:|---:|---:|
| $(x-z)^2-y^2z$ | Yes | 79.72 | 247.50 | 85.10 | 244.53 |
| $(x-z)^2+yz$ | No | 74.78 | 243.23 | 107.33 | 232.91 |
| $(x-z)^7$ | No | 62.57 | 275.35 | 97.69 | 260.20 |

Each entry is the median per-check wall time over seven trials of 128 calls, following one warm-up trial. The four methods rotated order. All ran on logical CPU 13 of an AMD Ryzen 7 6800H, with Singular 4.4.1 using rational lexicographic order. Timings exclude process startup and Singular’s initial ring declaration. They include preparing the equation and centre, finding the reduced support and testing containment. Atlas also times its Python-to-native calls and their ring setup. The Atlas fan's support and frame caches were cleared before each timed call. Both Atlas paths were faster than their corresponding Singular tests in all seven trials of each case.

Reproduce the individual samples with `taskset -c 13 python3 benchmarks/resolution_centre_containment.py --trials 7 --batch 128`. [Comparison driver](resolution_centre_containment.py)

## Counting components on covers of plane curves

Run `python3 benchmarks/cyclic_curve_components.py` to time the [native curve test](../native/resolution-algorithms.md#geometric-component-counts-on-coordinate-plane-curves) on [seven pairs of equations](cyclic_curve_components.py). Every trial must return one geometric component and one rational component. The exceptional example comes from the intrinsic resolution of $(z^3+x^9+xy^4)^2+y^{10}+4x^{20}+z^7$.

| Curve | Atlas (ms) |
|---|---:|
| Monic quintic cover | 0.057 |
| Reciprocal quartic cover | 0.060 |
| Exceptional double cover | 0.108 |
| Quadratic with a linear term | 0.133 |
| Quintic with two nonconstant coefficients | 0.114 |
| Monic cubic with a linear term | 0.158 |
| Reciprocal cubic with a quadratic term | 0.103 |

These are median wall times for five trials after one warm-up per input on an AMD Ryzen 7 6800H. Timings include the Python request to the C++ component counter, with polynomials already loaded.

## Testing isolation before intrinsic resolution

Run `python3 benchmarks/intrinsic_covers.py` for the [eight inputs](intrinsic_covers.py). Add `--exhaustive` to run the same checks with the unbounded search. The driver checks isolation, the number of vertices and edges, and exact agreement of each graph with its replay from the saved resolution.

Write $G_t=z^3+tzy^3+x^9+xy^4$ and $f_t=G_t^2+y^{10}+4x^{20}+z^7$. The two mixed examples are $f_0+x^{10}G_0$ and $f_1+y^5G_1$. All six inputs after the two original examples exhausted the 20-second quick budget before the changes to isolation and curve decomposition.

| Input | Isolation (ms) | Quick solve (s) | Vertices | Edges |
|---|---:|---:|---:|---:|
| original_0 | 1.354 | 3.933 | 5 | 4 |
| original_1 | 9.604 | 4.160 | 3 | 2 |
| mixed_0 | 2.191 | 4.273 | 5 | 4 |
| mixed_1 | 13.743 | 5.597 | 3 | 2 |
| quintic | 0.016 | 0.600 | 1 | 0 |
| cubic_3 | 0.008 | 0.270 | 1 | 0 |
| cubic_4 | 0.008 | 1.180 | 1 | 0 |
| branches | 0.007 | 1.638 | 4 | 6 |

On the same host, isolation times are medians of three trials after one warm-up with the polynomial already loaded. They include the native call and any local fallback. Solve times come from one Atlas CLI record per surface and include isolation. Replay runs separately.

## Intrinsic surface regressions and larger exceptional fibres

Run `python3 benchmarks/intrinsic_covers.py --compare /path/to/old/atlas` with a separate build of the baseline. The [driver](intrinsic_covers.py) alternates which build runs first and checks the full labelled graph against the other build and each saved-record replay. It reports every case whose median increased. The table gives medians of three fresh CLI runs per build on the same CPUs, using the default 20-second quick budget. The baseline was `5b131c1`. Times are Atlas solve seconds, with replay checked separately.

| Control | Baseline | Updated |
|---|---:|---:|
| original_0 | 4.038 | 0.390 |
| mixed_0 | 4.515 | 0.919 |
| original_1 | 4.248 | 0.716 |
| mixed_1 | 6.910 | 1.812 |
| quintic | 0.664 | 0.243 |
| cubic_3 | 0.298 | 0.147 |
| cubic_4 | 1.380 | 0.343 |
| branches | 2.100 | 0.293 |
| **Sum of medians** | **24.153** | **4.863** |

Run `python3 benchmarks/intrinsic_covers.py --stress` for the six additional [surface equations](intrinsic_covers.py). The table gives one run of each in seconds. Five exhausted the quick budget when rerun individually on the baseline. The sixth, `mixed_xyz`, timed out during the parallel screen but finished in the separate baseline run.

| Case | Baseline | Updated | Vertices | Edges |
|---|---:|---:|---:|---:|
| branches_4 | timeout | 0.280 | 5 | 8 |
| branches_5 | timeout | 0.891 | 6 | 10 |
| branches_6 | timeout | 0.517 | 7 | 12 |
| orbit_27 | timeout | 0.145 | 28 | 27 |
| mixed_xy | timeout | 7.095 | 3 | 2 |
| mixed_xyz | 15.352 | 11.618 | 3 | 2 |

The branch examples have two edges per arm. The 27 arms of `orbit_27` form one rational orbit, each with a single edge to the central vertex. All six graphs agreed with replay. The [maximal order calculation](../native/resolution-algorithms.md#the-locus-of-maximal-order-near-the-fibre) and [geometric component tests](../native/resolution-algorithms.md#geometric-component-counts-on-coordinate-plane-curves) describe the certificates and their fallbacks.

Eight of the 28 exploratory inputs still reached the quick deadline in a parallel rerun. Write $H_n=x^n+y^n+z^n$ and $P_j=x^j+2y^j+3z^j$, and use $G_t$ as above. These are candidates for further profiling.

- $H_n^2+(y^{n+1}+z^{n+1})^2+P_{2n+3}$ for $n=3,4$
- $H_3^2+2x^8+P_9$ and $H_4^2+P_{11}$
- $G_t^2+y^{12}+4x^{24}+z^9$ for $t=0,1$
- $G_0^2+x^{21}+2y^{11}+z^7$ and $z^3+(y^2-x^3)^3+x^{10}$

## Intrinsic surfaces with finite centres

Run `python3 benchmarks/intrinsic_covers.py --finite --trials 3` for the
14 surfaces $H_n^2+x^m+2y^m+c z^m=0$, where $H_n=x^n+y^n+z^n$.
Each exhausted the 20-second quick search on `1486c98`. The table gives
median solve times in seconds over three fresh CLI runs per input. The
driver separately checks the labelled graph against saved-record replay.
Each graph has one central vertex and $nm$ leaves.

| $n$ | $c$ | Degrees $m$ in test order | Median seconds in the same order |
|---:|---:|---|---|
| 2 | 3 | 7, 9, 11, 13, 15, 17, 19 | 0.148, 0.163, 0.194, 0.283, 0.261, 0.391, 0.513 |
| 2 | 5 | 7 | 0.157 |
| 3 | 3 | 11 | 0.411 |
| 3 | 5 | 11, 13 | 0.437, 0.499 |
| 4 | 3 | 13 | 0.968 |
| 4 | 5 | 13 | 1.052 |
| 5 | 3 | 15 | 0.179 |

For $(n,m,c)=(2,9,3)$ the 18 leaves form two rational orbits.
For $(5,15,3)$ the 75 leaves are distinguished by a pair of coordinates.
The [projection test](../native/resolution-algorithms.md#matching-across-several-rational-orbits)
certifies which components meet. The driver accepts `--compare /path/to/old/atlas`
with `--stress` as well as with the original eight inputs.

All 14 inputs also completed with `--finite --exhaustive` and passed
saved-record replay.

## Refining the boundary before adjoining roots

Both surfaces below exhausted the 20-second quick search on `2beefad`.
Atlas constructed the smooth charts quickly, then spent the remaining
time trying to build a common splitting field for the exceptional curves.
Atlas now tries a [verified refinement](../native/resolution-algorithms.md#matching-across-several-rational-orbits)
before constructing a large field. These graphs describe the refined
intrinsic resolutions.

Run `python3 benchmarks/intrinsic_covers.py --refined --trials 5` for the
median quick times and `python3 benchmarks/intrinsic_covers.py --refined --exhaustive`
for a single exhaustive search. Both commands check the labelled graph
against saved-record replay. Times are in seconds, excluding replay.

| Equation with $H_2=x^2+y^2+z^2$ | Graph | Quick | Exhaustive |
|---|---|---:|---:|
| $H_2^3+x^8+2y^8+3z^8$ | Star with 16 leaves | 0.409 | 6.054 |
| $H_2^2+(y^3+2z^3)^2+x^7+2y^7+3z^7$ | Complete bipartite $K_{2,6}$ | 0.664 | 6.241 |

Two higher-degree variants still exceed the 20-second quick budget in
this run, $H_3^3+x^{11}+2y^{11}+3z^{11}$ and
$H_4^2+(y^5+2z^5)^2+x^{11}+2y^{11}+3z^{11}$.

## Repeated factors away from the origin

The smooth-centre solver used to decline every globally repeated factor.
For each equation $f$ below, the extra factor in $(1+x)^2f$ is a unit at
the origin. The local solver can remove it and certify the base open.
These are single quick runs in seconds on the same machine before and
after the local factor check. The four-second budget expired in all four
cases on the pre-review build.

| $f$ before multiplying by $(1+x)^2$ | Intrinsic | Embedded |
|---|---:|---:|
| $(x+y+z)^2-(x-y)^3$ | 0.104 | 0.113 |
| $(z^3+x^9+xy^4)^2+y^{10}+4x^{20}+z^7$ | 1.797 | 0.818 |

To reproduce the first pair, run the following command and repeat with
`--mode embedded`.

```sh
./atlas resolve '((x+y+z)^2-(x-y)^3)*(1+x)^2' --vars x,y,z --mode intrinsic --seconds 4 --json
```

The [replay tests](../tests/test_canonical_replay.py) compare the centres,
dual complex and both zeta functions with those of the original germ.
They also check that a changed multiplicity through the origin is detected.
