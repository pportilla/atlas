# Optimizing extended map-germ codimension

The [latest weighted comparison](#weighted-ranks-on-sharland-b7) investigates Sharland B7. The [preceding module comparison](#module-standard-bases-and-the-mixed-germ) resolves the mixed germ and revisits all six regressions from the [first production comparison](#production-results). The [algorithm notes](../native/map-germ-algorithms.md) describe the mathematical guarantees.

## Original experiments

Start with the exact check at the end of the filtered jet calculation. Atlas can often reuse an earlier proof. When it cannot, it can stop elimination as soon as the remaining rows cannot change the answer. A C++ prototype combining these changes with integer arithmetic and an Euler identity ran **1.15–8.50 times as fast** on the six mixed-degree examples in the [performance log](../docs/developer/perf-log-ae-codimension.md). All 237 inputs in a separate comparison gave identical records, including the proof fields.

For weighted maps, the next experiment was to carry the computation modulo a prime and lift only the weights whose dimensions are still uncertain. On one difficult published map, just **four of 35 weights** required further proof. The measured modular pass alone does not certify the answer.

These are research builds against Atlas revision `8a4c413`. The [runner](ae_optimization_study.py) reads that revision from Git and patches only temporary copies. The [data file](ae-optimization-study.json) contains the polynomials, results, trial times, weight profiles and Singular scripts.

## What the solver must prove

Write $R=\mathbb Q[[x_1,\ldots,x_n]]$, $B=\mathbb Q[[y_1,\ldots,y_p]]$, $\mathfrak m=(x)$ and $\mathfrak n=(y)$. The action of $B$ on $R$ substitutes $f_j$ for $y_j$. The desired dimension is

$$
\dim_{\mathbb Q}N,\qquad
M=R^p/df\,R^n,\qquad N=M/\operatorname{im}(B^p\to M).
$$

The image of the target fields is a $B$-submodule. Closing it under arbitrary source multiplications changes the answer. The distinction drives both the algorithm of [Afzal, Kanwal and Pfister, Algorithms 1–4](https://ssmr.ro/bulletin/pdf/61-2/articol_2.pdf#page=5) and the [Atlas certificates](../native/map-germ-algorithms.md).

After the [direct reductions](../native/ae_special.cpp), the [dispatcher](../native/ae_codimension.cpp) starts with low-order jets. The baseline tried the [graded solver](../native/ae_graded.cpp) once, normally after degree four. The production dispatcher can defer wide graph elimination and retry weighted ranks when contact is proved later.

## Filtered jets with a cheaper exact certificate

Let $L_d$ be the image of $\mathfrak m^d M$ in $N$ and $c_D=\dim N/L_{D+1}$. These finite counts increase weakly with $D$. A contact certificate $\mathfrak m^k M\subseteq\mathfrak n M$ makes $M$ finite over $B$ by completeness. If $L_d=L_{D+1}$ and $d+k\le D+1$, then $L_d=L_{d+k}\subseteq\mathfrak n L_d$. Nakayama gives $L_d=0$. A short plateau in the source degree alone cannot prove this.

### Reuse an earlier exact prefix

At degree $D$ the modular computation gives an upper bound $u_D$ on $c_D$, because reduction can only lower the rank of the integral generator matrix. Suppose an earlier exact jet has count $c$ and its first full layer is $e$, so $c_{e-1}=c$. Use $c_{-1}=0$ if all layers are full. Then

$$
c=c_{e-1}\le c_D\le u_D.
$$

If $c=u_D$ and $e+k\le D+1$, the two bounds prove the full tail and the answer. Only two numbers from the last exact pass are needed. The prototype retains the existing modular tail gate as well. If the test fails, continue with the normal proof.

For $(x^2,y^3,(x+y)^7+(x+y)^9)$, degree 32 already gives 158 with $e=32$. The screen at 35 gives 158 and $k=4$. The [baseline check](../native/ae_codimension.cpp) reconstructs degree 31. Reusing the prefix alone lowered the median from 42.0 to 28.5 ms.

### Replace one family of target generators

For nonzero components put $d_j=\operatorname{ord}(f_j)$ and let $E=\sum_i x_i\partial_i$. The vector $r=(E(f_j)-d_j f_j)_j$ has strictly higher order in each nonzero position. Set its zero components to zero. Since $E(f)=df\,x$, in $M$ we have

$$
d_s f_s e_s=-r-\sum_{j\ne s} d_j f_j e_j.
$$

Choose any nonzero component $s$. Keep unrestricted target monomials in every other position. In position $s$ keep only monomials omitting $y_s$, and add all target multiples of $r$. The identity proves equality of the two spans after every truncation. For weighted homogeneity with its own Euler field the defect disappears. In mixed degrees it must be retained. The prototype chooses a component of largest order. A better selection criterion would estimate the number and density of surviving products.

### Prove just the required rank bound

At the last exact prefix, let $C$ be the ambient dimension after exact Jacobian reduction and $u$ the screened count. To prove the exact prefix has corank at least $u$, it suffices to show target rank at most $C-u$. If the rows processed so far have rank $a$ and $b$ rows remain, **stop when $a+b\le C-u$**. The modular upper bound on the count supplies the opposite inequality. No assumption about a lucky prime is needed.

The [filtered experiment](../native/benchmarks/ae_filtered_experiment.patch) generates one path per target monomial in sorted variable order, pruning zero Jacobian remainders. It processes high-order rows first, preferring short rows in ties. It clears denominators once per row, cross-multiplies by coprime pivot factors and divides out common integer content after elimination. This is sparse integer elimination with content removal. The Jacobian calculation, initial rational jets and modular screen remain unchanged.

**Prototype limitation.** The baseline online algorithm prunes dependent products. The experiment materializes a complete spanning list for the final check. Many low-order target components can make that list too large. Its limits of 50,000 rows and one million stored terms can lose a certificate on untested maps. The production implementation bounds the list using the component orders, limits coefficient storage and restores the online allowance if the attempt declines. An incomplete list cannot establish the rank bound.

## What improved in the measurements

For the first six rows, $f=(x^2,y^b,(x+y)^c+(x+y)^d)$. These are medians of five fresh-process kernel calls after parsing, in milliseconds. One warmup per build was discarded. Build order rotated on logical CPU 5 of a Ryzen 7 6800H with GCC 15.2 and FLINT 3.6.0. The comparison used a 2 GiB address-space cap and a 20 s wall cutoff.

| Input | Exact dimension | Baseline ms | Prototype ms | Speedup |
| --- | ---: | ---: | ---: | ---: |
| $(b,c,d)=(3,5,7)$ | 78 | 4.54 | 3.95 | 1.15× |
| $(3,7,9)$ | 158 | 41.99 | 27.85 | 1.51× |
| $(3,7,10)$ | 164 | 29.64 | 19.16 | 1.55× |
| $(5,5,7)$ | 234 | 104.76 | 81.88 | 1.28× |
| $(5,7,10)$ | 445 | 538.15 | 222.59 | 2.42× |
| $(3,11,13)$ | 402 | 2279.63 | 268.27 | 8.50× |
| First map under $x\mapsto x+2y^2$ | 78 | 17.17 | 15.59 | 1.10× |
| $(x^2+2xy+4y^2,y^3+x^3,x^5+2y^5+xy^5)$ | 73 | 8.41 | 4.11 | 2.04× |
| $(x^3+xy^2,y^3+x^4,x^2y+y^4,xy^2+y^5)$ | 65 | 8.76 | 8.05 | 1.09× |
| Sharland $\widehat B_3$ after adding $x^2$ to the last output | 33 | 28.04 | 23.06 | 1.22× |

**What paid off.** In a separate paired test on dimension 402, retaining rational target rows with the same ordering and early stop took 795 ms versus 259 ms with integers. In the main run, removing the Euler transformation increased 268 ms to 328 ms. For dimension 234 it actually reduced 81.9 ms to 79.2 ms. Removing early stopping increased 3.95 ms to 4.37 ms on dimension 78 and 268 ms to 273 ms on dimension 402. Effects interact and should not be added.

**What remains slow.** Both builds stopped at the proved lower bound 175 at degree 32 on $(x^2+y^3,y^3+x^4,x^4y+xy^4+y^6)$, after about 3 s. Neither proved finiteness. The graded controls bypass these changes. Their prototype medians were slightly slower on $\widehat B_7$ (494.2 vs 493.7 ms), $\widehat A_4$ (17.34 vs 17.32 ms) and $(x^2,y^3,(x+y)^5)$ (0.132 vs 0.130 ms). These small differences are within the observed timing variation. The 29 measured inputs are a selected workload, not a population-wide speed estimate.

### Independent checks with Singular

Singular 4.4.1 ran three fresh processes on CPU 0 per case, including startup. Its [classifyMapGerms library](https://www.singular.uni-kl.de/web/lib/classifymapgerms.html) returned 7 for the perturbed branch, 10 for the dense plane map and 78 for the first mixed example, with medians of 30.7, 2632 and 3509 ms. The five other mixed examples and the sheared $\widehat B_3$ hit the 5 s cutoff on every attempt. These timings have different boundaries from the Atlas kernel measurements. A timeout provides no independent answer.

A second Singular check presents the mixed maps over $S=\mathbb Q[[x^2,y^b]]$. The source is free of rank $2b$ over $S$. Use the Jacobian on the residue basis and the first $2b$ powers of the last component in each position by Cayley–Hamilton. The scripts compute two consecutive quotients by powers of the maximal ideal of $S$. Equal lengths certify the full length by Nakayama. This confirmed 78 and 164 in 125 and 446 ms respectively. The 158 check hit 8 s in each trial. The scripts and all cutoffs are in the data file.

## Weighted maps with few exceptional ranks

The [original compressed solver](../native/ae_weighted_quotient.cpp) carries an exact dual basis from one weight to the next. It can discard the dual immediately for a certified zero piece. Full row rank with nonzero corank still incurs the cost of constructing the next exact basis.

Instead carry the **entire recurrence over one finite field**, including every inherited dual. In each weight it computes the quotient of the original reduced map over that field. Use primes preserving the chosen monomial shift, cleared scalings and inverted Euler coefficients. Compare against bounds on the **original** matrix. The entries of projected matrices from independent fields need not be reductions of the same rational coordinates.

For source weights $w_i$ and target degrees $d_j$, write $H_w(t)$ for the coefficient of $z^t$ in $\prod_i(1-z^{w_i})^{-1}$ and define $H_d$ analogously. Negative indices give zero. In weight $q$, count ambient columns and generating rows after the Euler relation.

$$
C_q=\sum_j H_w(q+d_j),\qquad
T_q=\sum_i H_w(q+w_i)+\sum_j H_d(q+d_j)-H_d(q).
$$

If the modular corank is $u_q$, then

$$
\max(0,C_q-T_q)\le \dim N_q\le u_q.
$$

Equality proves a piece, including pieces with positive corank. A run of modular zeros still gives the [existing tail certificate](../native/map-germ-algorithms.md#weighted-tangent-ranks) with the rational contact bound. This extends the maximal-rank idea already used for [homogeneous surfaces](../native/ae_graded_surface.cpp) to the recursive dual calculation.

### Evidence from a published corank two example

For [Sharland’s](https://arxiv.org/pdf/1202.4992#page=6) $\widehat B_7$ with the plus sign, $w=(1,1,1)$ and $d=(1,2,2,7)$. The [diagnostic](../native/benchmarks/ae_weighted_diagnostic.patch) propagated duals modulo 65521. Its profile matched the exact profile at every weight from $-7$ to 27. The bounds agree at 31 weights. The four exceptions explain the entire difference between the naive lower bound 820 and the published dimension 837.

| Weight | Lower bound | Modular upper bound | Exact dimension |
| ---: | ---: | ---: | ---: |
| 17 | 14 | 16 | 16 |
| 18 | 5 | 12 | 12 |
| 19 | 0 | 5 | 5 |
| 20 | 0 | 3 | 3 |

In a separate five-trial comparison with both builds logging each weight, the exact computation took 466.7 ms and the modular pass took 21.3 ms. For $\widehat B_5$ the corresponding times were 24.2 and 4.06 ms, for $\widehat A_4$ 17.9 and 5.06 ms, and for $\widehat A_3$ 2.03 and 1.40 ms. **The modular times exclude the missing exact proofs.** The diagnostic returns no certified dimension.

To certify an exception, normalize a modular basis of the right kernel in original ambient coordinates using an identity block on chosen free coordinates. Combine compatible primes by CRT, reconstruct rational entries and check the identity block and annihilation by every original generator over $\mathbb Q$. This proves the matching lower bound. Equivalently, lift independent left relations if fewer are needed. At weight 17, two independent row relations suffice since $C_q-T_q=14$ and the desired corank is 16. At weights 19 and 20 the right kernel is smaller. Verify against streamed generators to avoid the large dense ambient matrix. If reconstruction stalls, retain the current exact path. [Kernel certificates](https://flintlib.org/doc/algorithms/linear-algebra/multimodular.html) and [Atlas rational linear algebra](../native/device_rational.hpp) give related verification methods.

## Mathematical reductions

### Test a single target layer on any contact finite germ

The strongest general alternative to source jets needs only the existing contact certificate. Set $I=(f)R$ and $a_t=\dim N/\mathfrak n^tN$. Unlike source jets, **one equality $a_t=a_{t+1}$ certifies the answer**. Indeed it gives $\mathfrak n^tN=\mathfrak n(\mathfrak n^tN)$, and $N$ is finite over $B$. This works even when the source ring itself is infinite over $B$.

The target-adic fallback reuses the jet machinery. The contact inclusion implies $\mathfrak m^{kt}M\subseteq I^t M$. At source degree $kt-1$ first quotient by $df$ and the **source** multiples of $f^\beta e_j$ with $|\beta|=t$. Then span only the **target** products with $|\beta|<t$. These two steps compute $a_t$ exactly. A rational lower bound on $a_t$ meeting a modular upper bound on $a_{t+1}$ is already conclusive. For instance, if all components have order at least $\ell$, an existing exact $c_{\ell t-1}$ supplies a lower bound because $I^t\subseteq\mathfrak m^{\ell t}$.

The main risk is the size of the safe cutoff $kt-1$. Use a local module basis for $M/I^tM$ or generate its standard monomials incrementally. Benchmark the predicted staircase against ordinary jets before allocating the full space. The finite projection below is one way to implement this strategy when such a projection is cheap.

### Reuse quotients for any nonzero component

The [monomial shift](../native/ae_weighted_ranks.cpp) can be generalized by division by a polynomial. Choose a nonzero component $g=f_s$ of weight $h$ and leading monomial $m$. In each homogeneous component there is a direct sum

$$
R_t=gR_{t-h}\oplus\langle x^a:\ |a|_w=t,\ m\nmid x^a\rangle.
$$

This follows by division by the single polynomial $g$. Apply it to each ambient position and to the source multipliers of $df$. Target products containing $y_s$ are inherited through $g$. The remaining relations use only source multipliers from the complement and target products omitting $y_s$. Quotient first by the inherited relations and evaluate the new ones on the old dual plus the fresh columns. Multiplication need only be injective on the ambient space. It can have a kernel on $N$.

The same construction works for ordinary jets with $h=\operatorname{ord}(g)$ and a leading term of lowest total degree. Multiplication embeds jets through $D-h$ into jets through $D$ because orders add. Division in the truncated local order terminates. The new ambient columns number

$$
p\left[\binom{n+D}{n}-\binom{n+D-h}{n}\right],
$$

for $D\ge h$, plus the previous quotient coordinates. For fixed $h$ the difference grows as $D^{n-1}$ instead of $D^n$. This is a width bound only. Dense division, target rows and storage for the dual can outweigh it. The production screens reuse the sparse target pivots by shifting through the degree gap. They still construct the source Jacobian in ordinary jet coordinates. The weighted implementation uses polynomial division and the full boundary construction.

### Collapse the Jacobian cokernel to one ideal

For $p=n+1$, let $\Delta_j$ be the signed maximal minors of $df$ and $J=(\Delta_j)R$. If $J$ is proper of grade two, [Hilbert–Burch, Theorem 20.15](https://www.math.ens.psl.eu/~benoist/refs/Eisenbud.pdf#page=501) makes the kernel of $v\mapsto\sum_j\Delta_jv_j$ exactly the Jacobian image. Consequently

$$
N\cong J\big/\sum_j f^*(B)\Delta_j.
$$

This needs neither implicitization nor a prior proof of finite extended codimension. It is related to [Mond’s image Jacobian formula, Lemma 2.1](https://arxiv.org/pdf/1604.02422#page=4), which has additional hypotheses. In weighted degree $q$ all products $\Delta_j f^b$ land in the same scalar degree $q+\sum d_j-\sum w_i$. The dimension of the ambient ideal piece is $C_q-\sum_i H_w(q+w_i)$ by exactness. Only the rank of the scalar target products remains.

For mixed degrees the source truncation corresponds to $J/\mathfrak m^{D+1}J$. Simply cutting scalar polynomials at degree $D$ can give a wrong answer. Measure the cost of verifying the grade and forming minors before choosing this route. Decline when the minors have a common divisorial factor or become dense.

### Certify infinity over a finite projection

For a finite map, choose $n$ target parameters $g_i$ whose pullbacks generate an $\mathfrak m$-primary ideal. Then $R$ is finite free over $S=\mathbb Q[[g_1,\ldots,g_n]]$ by regularity and Cohen–Macaulayness. A basis of the closed fibre lifts to a basis of rank $\mu$. Express the Jacobian on that basis and generate the target algebra by multiplication by the remaining outputs. Cayley–Hamilton bounds each extra exponent by $\mu-1$. With several outputs, generate the span incrementally to avoid a product of large bounds. Compare the [pushforward presentation approach of Hernandes, Miranda and Peñafort-Sanchis](https://arxiv.org/pdf/1703.03357) and the [existing projection benchmark](ae_coprime_module.sing).

For a certified finite presentation of $N$ over $S$, the zero locus of its zeroth Fitting ideal is the support of $N$. In two positively graded parameters, test surjectivity of the presentation matrix over the algebraic closure on the charts $g_1=1$ and $g_2=1$ by univariate polynomial matrix reduction. Every nonzero orbit meets a chart. Failure of surjectivity proves a positive-dimensional cone of support. Surjectivity everywhere off the origin proves finite length. An exact polynomial presentation and the grading are essential here. A bad modular fibre alone cannot prove infinity over $\mathbb Q$.

For general local presentations use $N/\mathfrak n_S^t N$. A **single equality of successive lengths** suffices by Nakayama because the filtration uses powers of the base ideal. This was the principle behind the two Singular checks above. Truncated presentation coefficients suffice to compute those quotients if their precision is proved. They do not by themselves prove positive-dimensional support.

### When weights alone suffice

For weighted homogeneous, independently certified $\mathcal A$-finite maps from two to three dimensions, the image Milnor number equals the desired dimension. [Pallarés Torres and Peñafort Sanchis, section 3](https://arxiv.org/pdf/1810.09002#page=9) gives a formula in the weights and degrees. A fast finiteness test could therefore bypass all intermediate ranks in that range. The [existing tests](../tests/test_ae_graded.py) include maps of degrees $(2,4,3)$ with answers 69 and infinity. Degrees alone cannot decide finiteness. The [2026 corank-one preprint for three to four dimensions](https://arxiv.org/pdf/2610.03331) does not cover the corank-two Sharland examples.

## Reproducing the original experiments

Run from the checkout root with the usual native dependencies, GNU Make, `patch` and Singular. Each command accepts a subset of the case IDs in the [data file](ae-optimization-study.json). Omit the IDs to run the whole group.

```sh
python3 benchmarks/ae_optimization_study.py kernel m78 m158 m164 m234 m445 m402
python3 benchmarks/ae_optimization_study.py rational_comparison m445 m402
python3 benchmarks/ae_optimization_study.py weighted B7 B5 A4 A3
python3 benchmarks/ae_optimization_study.py singular m78 m78-module m164-module
```

The [record comparison](ae_compare_builds.py) used its default 60 additional triples with `tests.test_ae_filtered_jets` appended to the test modules. The 44 original tests passed. The two native CLIs agreed on all 237 distinct recorded inputs after excluding timings. This checks compatibility with the current solver. Independent confirmation is limited to the cases where a reference calculation completed.

## Production results

This section records the first production build, before the module improvements below. Its timings and proof statuses are historical.

The integrated implementation uses the same native entry point for every interface. Its mathematical checks are described in [filtered jets](../native/map-germ-algorithms.md#filtered-jets), [weighted ranks](../native/map-germ-algorithms.md#weighted-tangent-ranks) and [finite projections](../native/map-germ-algorithms.md#support-over-a-finite-projection).

The larger gains came from avoiding exact work. The dimension-158 example reuses an earlier exact count. The dimension-402 example uses a bounded integer rank check. On the weighted cusp of dimension 433, a parameter pair proves a contact bound, a modular tail proves finiteness and the surface formula supplies the length. The earlier solver used graph elimination.

### Comparison with the previous build

These are median kernel times in milliseconds after parsing. The baseline was the unmodified solver at `8a4c413`. Both builds ran on logical CPU 0 of a Ryzen 7 6800H with GCC 15.2 and FLINT 3.6.0. The [runner](ae_production.py) discarded a warm-up and alternated the builds for five trials in fresh processes. The limits were 30 seconds per process and 2 GiB of address space. The [Atlas records](ae-production-atlas.json) include all inputs, proof fields, binary hashes, kernel samples and separate native CLI times including startup and JSON.

| Input | Result | Previous ms | Production ms | Speedup |
| --- | ---: | ---: | ---: | ---: |
| Mixed $(b,c,d)=(3,5,7)$ | 78 | 6.925 | 5.379 | 1.29× |
| Mixed $(3,7,9)$ | 158 | 41.505 | 28.463 | 1.46× |
| Mixed $(3,7,10)$ | 164 | 29.091 | 19.847 | 1.47× |
| Mixed $(5,5,7)$ | 234 | 105.137 | 84.443 | 1.25× |
| Mixed $(5,7,10)$ | 445 | 516.580 | 162.362 | 3.18× |
| Mixed $(3,11,13)$ | 402 | 2221.146 | 257.382 | 8.63× |
| Sharland $\widehat B_5$ | 252 | 23.835 | 16.479 | 1.45× |
| Sharland $\widehat B_7$ | 837 | 465.813 | 250.403 | 1.86× |
| Sharland $\widehat A_4$ | 844 | 16.816 | 15.386 | 1.09× |
| Plane map `plane2` | 10 | 3.254 | 0.543 | 6.00× |
| $(x^2,y^4,(x+y)^3)$ | Infinite | 9.114 | 1.766 | 5.16× |
| $(x^2,y^4,(x+y)^3+2xy^2)$ | 69 | 12.152 | 0.529 | 22.96× |
| $(x^2,xy+y^3,x^6y+y^{13})$ | 433 | 307.818 | 1.648 | 186.82× |
| $(x^4,y^5,(x+y)^9)$ | 5182 | 5.636 | 1.403 | 4.02× |
| $(x^3,y^7,(x+y)^{10})$ | 7090 | 9.644 | 2.694 | 3.58× |

The production median was lower on 30 of 36 inputs. Six medians increased. The largest completed regression was `plane3` at 0.768 to 0.939 ms. The increases for `dense`, `mixed4`, `curve1` and `curve2` were at most 0.051 ms each. Both builds on `mixed2` proved only a lower bound of 175 at degree 32, taking 3276 and 3335 ms. No speedup is inferred from that incomplete computation. Individual sub-millisecond differences can be within timing noise.

During development, lifting the full dual at every exceptional weight on the larger Sharland examples cost more than the saved exact work. The integrated solver checks eligible exceptions in the scalar ideal using Hilbert–Burch and cancels common factors before composing duals. It limits CRT reconstruction to three primes and verifies the lifted vectors exactly. Narrow monomial boundaries can take the previous exact path immediately. The modular diagnostic in the original experiments omits those proofs and cannot be compared as a completed solve.

### Comparison with Singular

The [standard CLI suite](ae-production-cli.json) ran three alternating trials after a discarded warm-up on CPU 0. All 12 answers agreed with Singular 4.4.1. Atlas had the lower median in all 12, by factors of 5.41 to 458.26. Both measurements include process startup.

The additional [Singular trials](ae-production-singular.json) and [surface module trials](ae-production-modules.json) used three fresh processes on CPU 0, without a warm-up. Singular used one thread, rational coefficients and the germ at the origin. The direct calculation used `classifyMapGerms.lib` and `coDimMap(f)[2]` with a five-second limit. The alternative module presentations had eight seconds. For comparison the Atlas column uses the five-trial native CLI medians above.

| Input | Atlas CLI ms | Singular direct ms | Singular module ms |
| --- | ---: | ---: | ---: |
| Perturbed branch, 7 | 2.998 | 30.225 | — |
| Dense plane map, 10 | 4.752 | 2742.448 | — |
| Mixed, 78 | 9.338 | 3596.491 | 116.795 |
| Mixed, 164 | 22.986 | Timeout | 418.336 |
| Finite projection, 69 | 3.546 | 2814.996 | — |
| Three powers, 115 | 3.075 | — | 15.624 |
| Three powers, 5182 | 4.430 | Timeout | 1274.620 |
| Three powers, 7090 | 5.700 | Timeout | 3299.322 |

All nine completed reference comparisons agreed. Fifteen of the 24 additional solver/input combinations timed out on all three trials, including the direct Sharland runs. An em dash means the combination was not measured. Neither a timeout nor the baseline agreement is independent confirmation of a mathematical answer.

### Verification and reproduction

The 46 AE tests passed. The two native CLIs agreed on finiteness and value for all 239 distinct recorded inputs. After excluding timings, 222 records matched completely and 17 changed proof method or jet degree. The native verification suite and the Python boundary checks passed. The physical Triton and device parity targets stopped at their device availability checks on this CPU-only run.

Use a separate build directory from revision `8a4c413` for `BASE`. Build the same three native targets in both checkouts. The commands below assume a Linux host with CPU 0 available, the Atlas build dependencies and Singular.

```sh
make -C native -f groebner.mk build/bench_ae_codimension build/local_algebra build/test_ae_weighted_quotient
native/build/test_ae_weighted_quotient
python3 benchmarks/ae_compare_builds.py record --output /tmp/ae-inputs.json
python3 benchmarks/ae_compare_builds.py compare "$BASE" native/build /tmp/ae-inputs.json --jobs 3 --timeout 40
python3 benchmarks/ae_production.py atlas --baseline "$BASE" --cpu 0 --trials 5 --output /tmp/ae-atlas.json
python3 benchmarks/ae_production.py singular --cpu 0 --trials 3 --output /tmp/ae-singular.json
python3 benchmarks/ae_codimension.py --cpu 0 --trials 3 --output /tmp/ae-cli.json
```

The Singular command runs both groups together. To run just the surface modules, append `--cases s115-module surface-5182-module surface-7090-module`.

## Module standard bases and the mixed germ

**All 36 inputs now have certified answers.** The previous six regressions included one incomplete result, `mixed2`. The other five all ran faster against both the first production build and the original solver.

### Why the mixed germ has infinite codimension

On $y=0$ the map $(x^2+y^3,y^3+x^4,x^4y+xy^4+y^6)$ restricts to $(x^2,x^4,0)$. Both derivative columns lie in the kernel of $v_2-2x^2v_1$. The target fields have only even powers on the line. Taking the odd part of that functional maps the extended tangent quotient onto all odd series. This proves infinity independently of the jet limit.

The native [line test](../native/map-germ-algorithms.md#proving-infinity-on-a-line) generalizes this calculation to residue classes modulo a common divisor of the restricted exponents. It proves a polynomial rank defect using exact rational specialization with a degree bound. It can decline on other inputs. Atlas also computes a [truncated local module standard basis](../native/map-germ-algorithms.md#module-standard-bases-in-a-finite-jet) of the Jacobian for both rational and modular jets. Lazy monomial multiples save reductions, particularly on the plane maps. A compact index avoids exponent-vector allocations for small target ranges. For curves the minimum order supplies the contact bound directly.

The independent [Singular module](ae_mixed_module.sing) uses $U=x^2$ and $V=y^3$. The first two outputs $(U+V,V+U^2)$ generate the same completed base by the invertible linear part. The source ring is free of rank six over that base on $x^iy^j$ with $0\le i<2$ and $0\le j<3$. In the 18 ambient positions, use both derivative columns multiplied by these six basis elements and the powers $0$ through $5$ of the third output in each target component. Cayley–Hamilton gives all higher powers. Singular's local `vdim(std(N))` returned $-1$ on every trial. This checks the full quotient without using Atlas's restriction to a line.

### Timings after the module changes

The [full run](ae-module-atlas.json) alternated the first production build and the new solver on logical CPU 5 of the same Ryzen 7 6800H. The baseline library hash matches the production library in the [previous run](ae-production-atlas.json). Each cell below is the median of five fresh kernel calls in milliseconds after one discarded warm-up. Parsing is excluded. Each process had 30 seconds and 2 GiB of address space. A separate [comparison with the original solver](ae-module-original.json) used revision `8a4c413` on CPU 5 with the same protocol. The last column gives the ratio measured within that separate run.

| Input | Result | First production ms | New ms | Speedup | Speedup over original |
| --- | ---: | ---: | ---: | ---: | ---: |
| `mixed2` | Infinite | 3494.418, lower bound 175 | 0.137 | — | — |
| `dense` | 10 | 1.842 | 0.650 | 2.83× | 2.79× |
| `mixed4` | 10 | 0.430 | 0.359 | 1.20× | 1.18× |
| `plane3` | 12 | 0.980 | 0.374 | 2.62× | 2.16× |
| `curve1` | 33 | 0.399 | 0.259 | 1.54× | 1.49× |
| `curve2` | 18 | 0.294 | 0.205 | 1.44× | 1.43× |

Of the 35 previously completed cases, 34 had lower kernel medians. The sole increase was Sharland $\widehat B_7$ at 255.446 to 255.912 ms (+0.18%). A [seven-trial repeat on CPU 0](ae-module-focus.json) showed the same direction at 249.384 to 254.814 ms (+2.18%). It still ran 1.84× as fast as the original solver. The five finite cases above improved by 1.22× to 2.84× in the repeat. Both older builds stopped at degree 32 on `mixed2`, so a ratio would compare different outcomes.

### Singular comparisons

These are wall times in milliseconds including startup on CPU 0. Atlas uses the seven-trial repeat above with a discarded warm-up. [Singular 4.4.1](ae-module-singular.json) used three fresh single-threaded processes without warm-up. Both used rational coefficients at the origin. Singular had five seconds per direct call to `coDimMap(f)[2]` and eight seconds per module call.

| Input | Atlas CLI ms | Singular direct ms | Singular module ms |
| --- | ---: | ---: | ---: |
| `mixed2` | 3.556 | Timeout | 7.723 |
| `dense` | 4.928 | 2684.908 | — |
| `mixed4` | 4.411 | 804.955 | — |
| `plane3` | 4.440 | 464.570 | — |
| `curve1` | 4.368 | 124.621 | — |
| `curve2` | 4.214 | 65.120 | — |

An em dash means the combination was not measured. In the extended suite, all 14 completed reference comparisons agreed, and 16 of 30 combinations timed out in all three trials. Timeouts give no independent evidence for an answer. The separate [standard CLI suite](ae-module-cli.json) ran three alternating trials on CPU 0 after warm-up. All 12 answers agreed, and Atlas had the lower median on all 12 by factors of 4.97 to 616.51.

### Repeating the measurements

Set `PREVIOUS` to the saved first production build directory and `ORIGINAL` to the build directory for `8a4c413`. Each needs the three binaries listed by the [runner](ae_production.py). The JSON reports include all input expressions, trial times and build hashes for Atlas.

```sh
make -C native -f groebner.mk build/bench_ae_codimension build/local_algebra test-verify
python3 benchmarks/ae_production.py atlas --baseline "$PREVIOUS" --cpu 5 --trials 5 --output /tmp/module-atlas.json
python3 benchmarks/ae_production.py atlas --baseline "$PREVIOUS" --cpu 0 --trials 7 --cases dense mixed4 plane3 curve1 curve2 mixed2 B7 --output /tmp/module-focus.json
python3 benchmarks/ae_production.py atlas --baseline "$ORIGINAL" --cpu 5 --trials 5 --cases dense mixed4 plane3 curve1 curve2 mixed2 B7 --output /tmp/module-original.json
python3 benchmarks/ae_production.py singular --cpu 0 --trials 3 --output /tmp/module-singular.json
python3 benchmarks/ae_codimension.py --cpu 0 --trials 3 --output /tmp/module-cli.json
python3 benchmarks/ae_compare_builds.py record --output /tmp/ae-inputs.json
python3 benchmarks/ae_compare_builds.py compare "$PREVIOUS" native/build /tmp/ae-inputs.json --jobs 3 --timeout 40
```

The 52 AE tests passed. Of 250 distinct recorded inputs, 244 matched the previous records after timings were removed. The other six changed from a lower bound to proven infinity. They comprise the mixed germ, three coordinate changes and two further examples with common divisors three and four. An additional 54 generated inputs matched exactly. The [native module test](../native/test_jet_module.cpp) checked the pivot sets and containment of exhaustive multiples in 288 seeded examples over the rationals and the field with seven elements. The native verification and boundary checks passed. The two physical device targets stopped at their availability checks because no usable Triton device was present.

## Weighted ranks on Sharland B7

### Where the time went

The small increase in the preceding comparison did not reproduce consistently.
In a [15-pair repeat](ae-weighted-diagnosis.json) on CPU 4, the first production
build took 251.180 ms and the module build took 251.299 ms (+0.05%).
The module build won eight pairs. The weighted solver was unchanged between
those builds. The earlier increases are consistent with timing variability.

The expensive part was reproducible. For [Sharland’s example](https://arxiv.org/pdf/1202.4992#page=6)
only [weights 17–20](#evidence-from-a-published-corank-two-example) need
more than the modular rank and the Euler lower bound. To certify these four
pieces, the preceding scalar solver carried an exact dual through 30 layers,
with entries reaching 1,077 bits. In one instrumented run, solving for those
duals took 152 ms and composing and normalizing them took another 135 ms.
The modular quotient steps took 37 ms. These diagnostic stage times include
instrumentation and are separate from the comparison below.

The [new calculation](../native/map-germ-algorithms.md#reusing-scalar-relations-across-weights)
checks the grade of the maximal minors over the rationals, then screens the
scalar target products modulo a prime. When the bounds differ it reduces the
outstanding products exactly, retaining sparse primitive polynomials. A
proved relation eliminates all multiples of its leading target term in the
same position. Separate residue classes retain their own pivots. A failed
grade check or exhausted work budget leaves the previous solvers available.

The [contact argument](../native/map-germ-algorithms.md#choosing-the-projection-and-certifying-the-tail)
shortens the zero test. For B7, weights 21 and 22 prove that all later
pieces vanish. The certified record is unchanged at dimension 837, contact
order 3 and last weight 27. The solver also compares expansion bounds before
isolating a coordinate. On the source shear replacing x with x+y, isolating x
leaves the seventh powers intact.

### Atlas build comparison

The baseline is `e8ded9d`. Its library hash matches the production build in
the [module comparison](ae-module-atlas.json). Each run used fresh processes,
one discarded warm-up per build, alternating order, rational arithmetic at
the origin and a 2 GiB address-space limit per process. The three runs used
separate physical cores of the same Ryzen 7 6800H. Compare medians within
each run. Kernel times exclude parsing. The JSON files also give individual
CLI times including startup and JSON output, input expressions, records and
binary hashes. All comparisons in this section used Atlas alone.

The [36-case run](ae-weighted-atlas.json) used seven trials per build on CPU 5
with a 30-second limit. B7 fell from **295.907 to 115.731 ms (2.56×)**, and
its CLI median fell from 302.126 to 118.775 ms. All 36 records agreed after
removing timings. Twenty kernel medians fell. The 16 higher medians were
`m234`, `m402`, `targ78`, `W18`, `mixed1`, `plane1`, `plane2`, `plane3`,
`curve1`, `curve2`, `p4`, `wide`, `shearA2`, `A3`, `projection-infinite`
and `surface-5182`. The largest absolute increase was 1.031 ms for `m402`
(+0.44%). The largest relative increase was 4.30% for `W18` (+0.0044 ms).
Only `A3` used weighted tangent ranks, and its increase reversed in the
focused run.

The [weighted run](ae-weighted-focus.json) used nine trials per build on
CPU 8 with a 30-second limit. All nine records agreed.

| Input | Dimension | Previous kernel ms | New kernel ms | Speedup |
| --- | ---: | ---: | ---: | ---: |
| B7 | 837 | 290.873 | 114.834 | 2.53× |
| B7-minus | 837 | 290.274 | 112.852 | 2.57× |
| B7-target | 837 | 305.456 | 151.692 | 2.01× |
| B5 | 252 | 18.045 | 10.499 | 1.72× |
| B3 | 33 | 0.9456 | 0.9459 | 1.00× |
| two-residues | 799 | 175.737 | 84.862 | 2.07× |
| quintic | 252 | 22.356 | 12.010 | 1.86× |
| A3 | 186 | 1.579 | 1.556 | 1.01× |
| A4 | 844 | 16.638 | 9.492 | 1.75× |

B3 rose by 0.03%. In the separate [source shear run](ae-weighted-shear.json)
on CPU 0 the baseline exceeded 10 seconds on all three kernel trials. The
new median was 118.711 ms with dimension 837. The shear is invertible, so
the unsheared example supplies the expected answer. A timed-out baseline
has no record or speed ratio, and the runner skips its CLI call.

### Repeating the weighted runs

Set `BASE` to the saved build directory for `e8ded9d`, including
`libgroebner.so`, `bench_ae_codimension` and `local_algebra`. Adjust CPU
numbers for the host.

```sh
make -C native -f groebner.mk build/bench_ae_codimension build/local_algebra test-verify
python3 benchmarks/ae_production.py atlas --baseline "$BASE" --cpu 5 --trials 7 --output /tmp/weighted-atlas.json
python3 benchmarks/ae_production.py atlas --baseline "$BASE" --cpu 8 --trials 9 --cases B7 B7-minus B7-target B5 B3 two-residues quintic A3 A4 --output /tmp/weighted-focus.json
python3 benchmarks/ae_production.py atlas --baseline "$BASE" --cpu 0 --atlas-timeout 10 --trials 3 --cases B7-shear --output /tmp/weighted-shear.json
```

All 250 recorded inputs and 54 additional generated inputs gave identical
records across the two builds after removing timings. All 54 Atlas AE tests,
native verification and the native boundary checks passed. The physical
device targets stopped at their availability checks because no usable
Triton device was present.
