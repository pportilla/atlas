# Resolution at a prime and arithmetic in a stalk

The input curve has ideal $(z,xy(y-c))$ and the specified prime is $(x,y,z)$.
The benchmark uses $c=1$ over $\mathbb Q$ and $c=a$ over
$\mathbf F_4=\mathbf F_2[a]/(a^2+a+1)$. Singular independently verifies the
three origin-blowup charts. For each pivot it checks the neighborhood contains
the prime, pulls back every generator, saturates by the pivot, compares the
strict ideal by mutual membership, and checks smoothness and transversality by
Jacobian minors. It compares Atlas's exported opens, maps and strict ideals to
those descriptions. The fraction case tests that $x/y=0$ and $y$ is a unit
in $(K[x,y,z]/(xy))_{(x)}$, with Singular testing the colon ideal and residue.

| Field | Atlas construct | Atlas replay | Singular chart checks | Atlas fractions | Singular fraction checks |
| --- | ---: | ---: | ---: | ---: | ---: |
| QQ | 600.2 µs | 600.4 µs | 3889.5 µs | 77.0 µs | 50.8 µs |
| GF(4) | 789.4 µs | 764.3 µs | 696.2 µs | 89.4 µs | 42.7 µs |

Medians of seven trials of 30 iterations per operation on logical CPU 0 of
an AMD Ryzen 7 6800H with FLINT 3.6.0 and Singular 4.4.1. Process startup is
excluded. Atlas produces or replays the full structured certificate, including
primality. Singular receives the centre and explicit chart descriptions. The
fraction measurements include construction of two Atlas values or the
corresponding Singular membership checks.

```sh
taskset -c 0 python3 benchmarks/prime_local_resolution.py --trials 7 --batch 30
```

Coordinate leading terms now certify graph primes directly. Chart verification
checks for source denominators among unchanged coordinates before eliminating
the chart graph. Local fraction arithmetic reuses a validated native context
and contracts monomial relations by removing their invertible variable factors.
The original fraction timings before these changes were 309 µs over QQ and
500 µs over GF(4), in five trials of 20. The final GF(4) chart comparison and
both fraction cases remain faster in Singular. The global affine cone comparison
also passed again over both fields.

## Fraction-generated local ideals

The same runner tests the local ideal $(z/(y-c), xy(y-c)/1)$ at $(x,y,z)$.
Atlas checks its charts against those for the ambient ideal at the same prime.
On replay it checks both denominators. Singular independently checks the
denominators modulo the prime and verifies the three prescribed charts.
The times below exclude process startup and live session object construction.
They are medians in microseconds on logical CPU 0, seven trials of 30 calls.

| Field | Atlas solve | Atlas replay | Singular denominator and chart checks |
| --- | ---: | ---: | ---: |
| QQ | 592.4 | 593.4 | 2776.4 |
| GF(4) | 759.6 | 738.0 | 711.8 |

Using the constant term to test units at the coordinate origin reduced GF(4)
replay from 750.7 to 738.0 µs in the repeated run. Singular was still faster
for this GF(4) check and for the standalone fraction tests over both fields.

The direct extension-field kernel has since been compared with both Singular
field representations on this same germ. [Updated replay and basis timings](extension-basis.md#three-chart-replay-at-the-origin)
