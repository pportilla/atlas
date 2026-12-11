# Prime-field cusp and polynomial timings

Median microseconds per call, seven trials of 100 calls after an untimed warmup, AMD Ryzen 7 6800H, one logical CPU. Atlas used Python 3.14 and the native CPU kernel built with FLINT 3.6.0. Singular used version 4.4.1 with `--no-rc`. The interpreter startup, creation of the rings, and file I/O were outside the timed regions. Atlas timings include Python transport and decoding of native results. Singular measured elapsed time with `rtimer` at one million ticks per second.

| Operation | Atlas | Singular |
| --- | ---: | ---: |
| Construct and certify the four-chart embedded cusp over GF(2) | 225.06 | — |
| Verify the supplied cusp charts | 224.55 | 320.72 |
| Read and evaluate the wide-coefficient GF(5) expression | 60.62 | 7.18 |
| Pull the cusp equation back through the second chart | 65.23 | 5.03 |
| Find the multiplicity of $x+y$ in $x(x+y)^7$ over GF(5) | 34.88 | 41.91 |

The Singular comparison takes the same four proposed maps and pivot ideal. It checks divisibility by each pivot and generation of both parameters, recovers the orders of the two axes and the residual equation, and uses Jacobian ideals to verify crossings. Atlas additionally assembles the geometric incidences and compares them with the saved record. The construction row measures Atlas choosing the ideal and maps as well. The arithmetic comparison evaluates $(2^{128}x+y)^{25}/3$ using the full decimal coefficient in both systems.

Atlas took less time on replay in all seven trials. The individual expression and pullback remained slower in Atlas. The benchmark checks the mathematical answers and prints every trial. Reproduce on a host with logical CPU zero available by running

```sh
taskset -c 0 python3 benchmarks/prime_field_cusp.py --trials 7 --batch 100
```
