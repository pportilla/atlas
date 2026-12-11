# Global resolution of codimension-two ideals

The input is the affine cone defined by $(xz-cy^2,xw-cyz,yw-z^2)$.
The benchmark uses $c=a$ in $\mathbf F_4=\mathbf F_2[a]/(a^2+a+1)$ and
$c=2/3$ in $\mathbb Q$. In both cases the blowup of the vertex has four charts.
The independent Singular calculation checks source and singular-locus dimensions,
pulls the ideal back on each pivot, saturates, compares the result by mutual
ideal membership against two explicit equations, and checks smoothness and
transversality by Jacobian minors. It also checks the projections and strict ideals
exported by Atlas against the same chart descriptions before timing.

| Field | Atlas construct | Atlas replay | Singular chart checks |
| --- | ---: | ---: | ---: |
| GF(4) | 1027.4 µs | 1036.1 µs | 1101.4 µs |
| QQ | 877.0 µs | 878.4 µs | 4111.4 µs |

Medians of seven trials of 30 iterations per operation with a one-second warmup.
AMD Ryzen 7 6800H, logical CPU 0, CPU backend, FLINT 3.6.0 and Singular 4.4.1.
The comparison excludes process startup. Atlas constructs or independently
verifies the entire structured record, including its centre. Singular receives
the centre and checks the four charts in one running interpreter. Both use a
lexicographic polynomial presentation. The runner prints every trial.

```sh
taskset -c 0 python3 benchmarks/affine_ideal_resolution.py --trials 7 --batch 30 --warmup 1
```

The first GF(4) implementation took 1989 µs to construct and 1965 µs to replay
in the initial comparison (Singular 1684 µs, seven trials of 20). Inverting a
monomial pivot now strips common coordinate factors and checks the resulting leading
monomials to see whether multiplication by the pivot preserves standard monomials. Source verification also tries
a monomial Jacobian minor to exhibit a dense smooth open before computing ideal
colons. The measurements above rerun the original cone with both improvements.

The existing hypersurface suites also passed their agreement checks (five trials
of 30). On the GF(4) plane cusp, Atlas construction/replay took 675/546 µs and
the Singular chart check took 348 µs. GF(4) arithmetic took 94/72 µs in
Atlas/Singular. For the existing smooth, quadric, and curve-centre prime-field
examples, Singular remained faster for all three chart checks and for the
separate residue calculation. On the original GF(2) cusp, Atlas
construction/replay took 270/263 µs, Singular took 347 µs, and Singular was
faster on the separate arithmetic and pullback operations.
