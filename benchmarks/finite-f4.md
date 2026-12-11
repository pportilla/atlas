# Finite-field F4 and conversion to lex

The benchmark times the native reduced lex basis used by Atlas affine charts,
localization and resolution replay. It uses the classical cyclic and Katsura
generators in their listed variable order. Over extension fields the first
variable is scaled by the root of the modulus, so the input includes a
coefficient outside the prime field. GF(4) uses $a^2+a+1$ and GF(25) uses
$a^2+4a+2$. [Inputs and timing driver](finite_f4.py) · [Native algorithms](../native/KERNEL.md#lex-bases-for-finite-field-resolution)

Atlas builds its field, ring and input ideal before starting the timer.
Singular 4.4.1 receives the same field presentation, ideal and lex order. The
two Singular commands are direct `std(I)` and the graded-to-lex `stdfglm(I)`,
both with `option(redSB)`. Each extension is tested as an algebraic extension
and as Singular's built-in Galois field. Outside the timer the driver checks
the defining polynomial at the coefficient generator, the basis cardinality
and equality of every monic polynomial. Atlas also reports how many matrices
and S-pairs went through F4 in the first computation. The timed calls compute
fresh bases. [Comparison code](extension_basis.py)

## Conditions

AMD Ryzen 7 6800H, one process at a time pinned to logical CPU 0, FLINT 3.6.0.
The figures are median milliseconds per basis in five trials of two calls,
following 0.25 seconds of warmup. The previous Atlas executable and its
matching library are from `6c8ad63`. A timeout means the process exceeded
12 wall seconds for the whole case, including verification and all trials.
A dash marks an inapplicable field representation or method. Cyclic-6 in
characteristic two has dimension two, so FGLM does not apply there.

## Timings

| System | Atlas | Previous Atlas | Singular std, prime/alg. | Singular std, GF | Singular stdfglm, prime/alg. | Singular stdfglm, GF | F4 batches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cyclic-6 over GF(4) | 1.350 | 2.426 | 4.157 | 2.555 | — | — | 21 |
| Cyclic-6 over GF(25) | 8.820 | 329.076 | 140.529 | 76.182 | 29.570 | 11.315 | 29 |
| Katsura-4 over GF(7) | 0.146 | 83.351 | 0.843 | — | 0.513 | — | 4 |
| Katsura-4 over GF(25) | 0.179 | timeout | 0.762 | 0.342 | 1.186 | 0.548 | 4 |
| Katsura-5 over GF(25) | 0.370 | timeout | 168.011 | 67.207 | 2.744 | 1.030 | 4 |
| Katsura-6 over GF(25) | 9.438 | timeout | timeout | timeout | 56.454 | 12.021 | 7 |
| Katsura-7 over GF(25) | 35.518 | timeout | timeout | timeout | 432.004 | 91.156 | 12 |
| Cyclic-7 over GF(4) | 375.309 | timeout | timeout | timeout | 820.941 | 389.240 | 112 |

All eight reduced bases matched Singular. Cyclic-6 over GF(4) completed directly
in lex order with 188 batched S-pairs. Over GF(25) it has quotient dimension
156 and Atlas converted the graded basis to lex. Cyclic-7 over GF(4) has
quotient dimension 728. Its 112 F4 batches accounted for 2,995 pairs,
including the bounded direct probe. The resulting 23 lex polynomials include
a univariate polynomial of degree 189. Singular's built-in field with
`stdfglm` came closest on this case, within four percent of the Atlas median.

The original 13-case suite also matched every reduced polynomial. With seven
trials of 100 calls and 0.5 seconds of warmup, Atlas had a lower median than
both Singular `std` representations on each input. For example, the GF(4)
open chart took 1.56 µs versus 7.46 µs in the built-in Galois field, cyclic-5
took 275 µs versus 338 µs, and the dense linear system took 43.4 µs versus
52.8 µs. The preceding revision's published medians on those three inputs were
1.34 µs, 255 µs and 42.8 µs, respectively, in a separate run with longer
batches. [Earlier measurements](extension-basis.md#reduced-basis-timings)

## Reproduction

```sh
make -C native -f groebner.mk build/bench_extension_basis
taskset -c 0 python3 benchmarks/finite_f4.py --trials 5 --batch 2 --warmup 0.25 --timeout 12
taskset -c 0 python3 benchmarks/extension_basis.py --trials 7 --batch 100 --warmup 0.5
```

For a before/after comparison, add `--baseline /path/to/bench_extension_basis`
with the executable and adjacent shared library built at the baseline revision.
Use `--case "cyclic-7 GF(4)"` to repeat just that example.
