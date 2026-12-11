# Resolution and replay over GF(4)

The input is $t^2+a s^3$ over $K=\\mathbf F_2[a]/(a^2+a+1)$. Both systems
check the four standard affine charts of the blowup of
$(t^4,st^3,s^4t,s^6)$. The ordered pairs of exceptional orders on those
charts are $(0,2)$, $(2,6)$, $(6,3)$ and $(3,0)$. The comparison checks the
pulled-back polynomials and the strict equations up to scalar units in $K$.

| Operation | Atlas median (µs) | Singular median (µs) |
| --- | ---: | ---: |
| Construct the resolution and its record | 1,010 | — |
| Replay the record / check the four prescribed charts | 823 | 527 |
| Evaluate $(s+at)^{128}/a$ | 138 | 106 |
| Multiplicity of $s+at$ in $s(s+at)^7$ | 100 | 144 |

Atlas discovers the centre and cover during construction. Replay receives
the saved centre and crossing witnesses, reconstructs the charts, checks the
identities and recomputes incidence. The independent Singular procedure
receives the four projections and checks the pivot ratios, total transforms,
multiplicities, and smoothness and transversality by Jacobian ideals.
The Singular chart timing measures verification of those projections.

Measured on an AMD Ryzen 7 6800H with CPU affinity fixed to core 0,
FLINT 3.6.0 and Singular 4.4.1. Seven trials each executed 30 iterations
after an untimed check in each process. Atlas timings include Python/native
transport. Singular timings use its internal timer. Process startup is
excluded. The runner prints every trial and fails on mathematical disagreement.

```sh
taskset -c 0 python3 benchmarks/finite_extension_resolution.py --trials 7 --batch 30
```

The first Atlas medians on these inputs were 1,801 µs for construction,
1,098 µs for replay, 166 µs for arithmetic and 151 µs for multiplicity.
The revised native code recognizes coordinate factors and primitive binomials,
uses ordinary polynomial division for divisibility in a free polynomial ring,
and reduces the field parameter at inversions, powers and row boundaries.
Replay and the Frobenius expression remain slower than the corresponding
Singular checks in the final run.

The original prime-field comparison suites were also rerun on core 0
with five trials of 30 iterations. The GF(2) cusp construction/replay took
321/240 µs, versus 321 µs for Singular's chart check. GF(5) arithmetic and
pullback remained slower in Atlas (64/70 µs versus 7/5 µs).
For the smooth, quadric and curve-centre examples, Atlas replay took
122/316/481 µs and Singular's chart checks took 25/249/342 µs.
[Prime-field cusp comparison](prime-field-cusp.md) · [General prime-field comparison](prime-resolution.md)
