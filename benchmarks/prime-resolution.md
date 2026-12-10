# Prime-field hypersurface resolution timings

Median microseconds per call on one logical CPU of an AMD Ryzen 7 6800H.
Atlas used Python 3.14 and FLINT 3.6.0. Singular used 4.4.1 with
`--no-rc`. Each operation had one second of untimed warmup in its
interpreter, followed by seven trials of fifty calls. The benchmark excludes
process startup, disk I/O, and ring declaration. Atlas times include native
transport, record decoding and comparison of the mathematical answers.

| Input or operation | Atlas solve | Atlas replay | Singular check |
| --- | ---: | ---: | ---: |
| Smooth $x+y^{128}$ over $\mathbf F_2$ in three variables | 138.56 | 126.55 | 24.34 |
| Quadric $xy+z^2$ over $\mathbf F_2$, three origin-blowup charts | 426.37 | 305.50 | 248.34 |
| $x(z-y^2)$ over $\mathbf F_5$, two charts over a curve centre | 972.82 | 463.70 | 341.96 |
| Read and reduce $xt+y^2$ in $\mathbf F_5[x,y,z,t]/(xt-y^2+z)$ | 71.53 | — | 10.82 |

Atlas finds the centre in the solve column. Replay starts from the saved
centre and local equations. Singular is given the same centres. It checks
the singular loci, pullbacks and smooth intersections by Jacobian ideals.
For the curve centre it also saturates both graph ideals. In the last row
both systems read the same polynomial and reduce it using an existing chart
basis. The result is $2y^2-z$.

The independent Singular checks and standalone chart reduction were faster
on all four inputs. On a rerun of the original characteristic-two cusp,
Atlas verified the four charts in 241.96 µs and Singular in 327.59 µs.
Standalone arithmetic and pullback on that suite continued to favour
Singular. [Original cusp comparison and conditions](prime-field-cusp.md)

Run on a host with logical CPU zero available. The program checks agreement
and prints all trial times.

```sh
taskset -c 0 python3 benchmarks/prime_resolution.py --trials 7 --batch 50 --warmup 1
taskset -c 0 python3 benchmarks/prime_field_cusp.py --trials 7 --batch 100
```
