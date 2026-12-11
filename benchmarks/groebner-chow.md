# Certified finite Gröbner bases over the rationals

Four lexicographic systems that took about ten seconds in Atlas now take less than one second on the same machine. Each solve returns the complete reduced monic basis in the original coordinates. The largest gain comes from proving a small univariate representation before expanding the large rational output. A second certificate uses a norm resultant to accelerate graded reverse lexicographic bases. [Derivations and hypotheses](../native/chow-basis.md)

## Native timings

Times are medians of three fresh solves in seconds. The input field is QQ. The native timer includes parsing the input and writing the complete decimal basis in memory. MB means one million output bytes. [Individual trials, input and basis hashes](groebner-chow-ryzen-6800h.json)

| System | Order | Previous Atlas | Revised Atlas | Speedup | Basis MB | Singular over QQ |
|---|---|---:|---:|---:|---:|---:|
| Two degree-15 equations | lex | 8.609 | 0.533 | 16.2× | 2.89 | timeout |
| Three quintics | lex | 10.973 | 0.423 | 25.9× | 4.03 | timeout |
| Six quadrics | lex | 12.275 | 0.506 | 24.2× | 6.34 | timeout |
| Four cubics | lex | 6.415 | 0.273 | 23.5× | 3.35 | timeout |
| Six quadrics, held-out seed | lex | 13.118 | 0.538 | 24.4× | 6.08 | timeout |
| Mixed degrees 2, 3, 3, 4, held out | lex | 3.323 | 0.180 | 18.5× | 2.35 | timeout |
| Three cubics, held-out seed | lex | 0.00798 | 0.00373 | 2.1× | 0.05 | 0.047 |
| Katsura-4 | lex | 0.00168 | 0.00162 | 1.03× | 0.0092 | 0.00249 |
| Katsura-6 | lex | 1.284 | 0.149 | 8.6× | 1.51 | 1.249 |
| Cyclic-4, positive dimensional | grevlex | 0.0000261 | 0.0000244 | 1.07× | 0.0003 | 0.0000270 |
| Cyclic-5 | lex | 0.00124 | 0.00125 | 0.99× | 0.0016 | 0.00258 |
| Katsura-9 | grevlex | 4.813 | 0.647 | 7.4× | 10.03 | timeout |
| Eight quadrics, held-out seed | grevlex | 16.892 | 4.950 | 3.4× | 58.78 | timeout |

The baseline is revision `52384aa855146a9c592f0f55a89476aaa807b0a2`. Both native libraries used GCC with `-O3` and FLINT 3.6.0 on an AMD Ryzen 7 6800H under Linux x86-64, with all 16 logical CPUs available. The driver alternates which library goes first. Each trial starts a fresh basis computation. Python copies and compares the output after the clock stops. The earlier and revised Atlas results must agree byte for byte over QQ for every run. The data also include the solver's internal time.

Singular 4.4.1 uses `stdfglm` for lex and `std` for grevlex with `redSB` enabled and monic normalization inside the timer. The comparison uses a warmup and a timed solve, then checks every polynomial independent of row order. A timeout is a 30-second limit on the **whole Singular process**, including reading the reference basis and the warmup. There is no isolated rational solve time for those entries. On each of the thirteen inputs Singular also computed the basis independently in characteristics 65521 and 1000003. Every coefficient of each specialized rational answer matched in each of three trials per prime. These modular checks supplement the exact rational comparison between the Atlas versions. [Singular driver](groebner_singular.py)

## Public session timings

The session benchmark starts with an already declared ideal. It times the assignment `G = groebner(I)` and retrieval of all printable generators through `G.result`. Both versions return the same complete generator strings. The worker starts, solves and transports the result inside the timer. The revised session constructs live polynomial objects in their original parent on first access to `G.generators`. The last column times the assignment through that access, taking the median of the per-trial totals. [Public driver](groebner_shape_session.py) · [Public trials](groebner-chow-session-ryzen-6800h.json)

| System | Previous session | Revised session | Speedup | Revised through first `G.generators` |
|---|---:|---:|---:|---:|
| Two degree-15 equations | 9.487 s | 0.644 s | 14.7× | 0.968 s |
| Three quintics | 12.080 s | 0.539 s | 22.4× | 1.070 s |
| Six quadrics | 14.153 s | 0.646 s | 21.9× | 1.632 s |
| Held-out six quadrics | 13.197 s | 0.618 s | 21.3× | 1.532 s |

## What the two algorithms change

In lex order, sparse transposed Krylov iteration shares the multiplication sequence between the eliminant and all coordinates. Standard columns require a copy and the remaining columns use the modular matrix product. Atlas lifts the eliminant and the coordinates multiplied by its derivative. A projective resultant bound gives a deterministic stopping rule. One shared Sylvester determinant then recovers the expanded coordinates by modular cofactors and product-tree CRT. Earlier work supplies sparse FGLM, block Krylov methods and height estimates for rational univariate representations. The stopping and membership proofs used here are derived in the native note. Publication priority is open. [Sparse FGLM](https://arxiv.org/abs/1304.1238) · [Block Krylov methods](https://arxiv.org/abs/1712.04177) · [Resultant height bound](https://arxiv.org/pdf/math/0211449) · [Height bounds for sparse rational univariate representations](https://cs.uwaterloo.ca/~eschost/publications/srur.pdf) · [Rational univariate certification](https://arxiv.org/abs/2106.10912)

The initial sparse projection with exact substitution took about 3.41 s on the bivariate case, including 2.49 s testing the substituted inputs. The modular projection and lifting phase took about 24 ms. A scalar sequence reached the full quotient degree, so block Krylov offered little room to improve this particular run. The Chow bound brought that case to about 0.91 s. The modular cofactor expansion brought it to about 0.53 s. On six quadrics the corresponding first and last exploratory measurements were 0.80 and 0.53 s. These were single development runs. The table gives repeated paired measurements on the original cases.

In grevlex order, F4 still computes and lifts the rows. If a candidate row were nonzero on exactly m points, a specific integral coefficient of a norm resultant would be nonzero, divisible by the CRT modulus to the power m and bounded in size by the input and row norms. The modular factor degrees restrict the possible values of m. Excluding them all proves the row belongs to the ideal. For the graded eight-quadric development case, four factorizations left a possible support of size four. Extending the intersection to additional primes removed it. The held-out eight-quadric basis still takes several seconds to lift and write.

## Inputs and scope

The dense inputs iterate over all monomials up to the stated total degree, drawing each coefficient uniformly from the integers −4 through 4. The development seed is 1729, the held-out six- and eight-quadric seed is 8675309, the held-out mixed-degree seed is 271828, and a smaller three-cubic control uses seed 314159. The Katsura and cyclic systems come from the existing classical benchmark. The solver uses algebraic conditions on the input. It has no test for a benchmark name or seed. [Input generators and protocol](groebner_shape.py)

The lex route looks for a finite staircase with a squarefree, separating last coordinate after a bounded exact attempt swells. The largest staircase currently attempted has 256 elements. The graded certificate applies to full-degree complete intersections of degree at most 1024. Inconclusive cases go through Atlas's existing certified algorithms. Katsura-4 was already a millisecond-scale solve. The direct Cyclic-5 control took about eight microseconds longer in the revised binary. The full trial ranges are in the data. Positive-dimensional and nonreduced systems are covered by agreement and fallback tests. The speedups measured here apply to the stated families and orders.

## Reproduction

From a built Atlas checkout, create and build a second checkout at the baseline revision. Use the same compiler, dependencies and build settings in both. If your installation uses a local native configuration, copy it before the baseline build.

```sh
git worktree add --detach /tmp/atlas-chow-baseline 52384aa855146a9c592f0f55a89476aaa807b0a2
if test -f native/config.local.mk; then cp native/config.local.mk /tmp/atlas-chow-baseline/native/; fi
make -C /tmp/atlas-chow-baseline -j4 all
make -j4 all
python3 benchmarks/groebner_shape.py --baseline /tmp/atlas-chow-baseline/native/build/libgroebner.so \
    --trials 3 --singular-limit 30 --output /tmp/chow-native.json
python3 benchmarks/groebner_shape_session.py --baseline-tree /tmp/atlas-chow-baseline \
    --trials 3 --output /tmp/chow-session.json
```

The revised native driver also matched all 796 stored rational bases in the independent verification corpus, comparing every reduced coefficient and exponent. [Reference corpus](groebner-corpus.json)

The native verifier tests include an overdetermined system, nonseparating coordinates, multiplicity, a bad first prime and a deliberately corrupted row agreeing at all reconstruction primes. The public tests exercise exponent and coefficient sizes beyond packed exponent and machine-word ranges. [Native shape tests](../native/test_groebner_verify.cpp) · [Modular corruption test](../native/test_f4_trace.cpp) · [Prompt and script tests](../tests/test_groebner_chow.py)
