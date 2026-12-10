# The plane cusp over the field with two elements

## Resolve the cusp

Atlas resolves the embedded germ of $y^2-x^3$ over $\mathbf F_2$ at the
origin. The input may use other coordinate names and either coordinate
order. Recognition uses the polynomial in its coefficient field.

```atlas
R = ring("x", "y", coeffs=GF(2))
f = y^2-x^3
Z = resolve(f)
print(len(Z.charts), Z.branches[0].meets)  # 4 [E3]
C = Z.chart("C2")
s, t = C.coordinates
print(C.pullback(f) == s^2*t^6*(1+s))     # True
print(C.parent.coeffs == R.coeffs)         # True
```

The ordinary blowup has ideal $J=(y^4,xy^3,x^4y,x^6)$. Each generator gives one standard affine chart. The four affine planes have independent coordinate rings, each with coordinates named $s,t$.

| Pivot | Images of $(x,y)$ | Total transform |
| --- | --- | --- |
| $y^4$ | $(st,t)$ | $t^2(1+s^3t)$ |
| $xy^3$ | $(st^2,st^3)$ | $s^2t^6(1+s)$ |
| $x^4y$ | $(st^2,s^2t^3)$ | $s^3t^6(1+s)$ |
| $x^6$ | $(s,s^2t)$ | $s^3(1+st^2)$ |

## Replay the certificate

```sh
./atlas resolve 'y^2-x^3' --vars x,y --characteristic 2 --json > cusp.json
./atlas recompute-dual-complex cusp.json
```

The structured HTTP and worker request uses `{"polynomial":"y^2-x^3","variables":["x","y"],"characteristic":2}`.
The returned record includes the prime field, ordered source variables, the
centre generators in `steps[0].centre`, and the four charts. Each chart
specifies its zero-based `pivot_index` and the images of both source
coordinates. The certificate kind is `monomial-rees-plane-v1`.

For pivot $g_i$ the verifier constructs the exponent vectors of $x,y$ and
all ratios $g_j/g_i$ under the saved map. They must be nonnegative and must
include $(1,0)$ and $(0,1)$. Thus the chart ring is precisely
$\mathbf F_2[s,t]$, and the exponent map on the two lattices is invertible.
Every pivot must occur once. The centre has pure powers of both coordinates
and each generator vanishes at the origin, so the blowup is an isomorphism
on its complement.

The verifier substitutes into the original polynomial, removes the common
monomial, and tests the residual binomial on each exceptional axis. Its
restriction is either a unit or a linear polynomial with a simple root. It
misses every corner. Off the origin the partial derivative with respect to
$x$ is $x^2$, which is nonzero everywhere on the cusp there. The orders of
$x,y$ on an exceptional axis give its primitive ray in the monomial blowup.
Matching rays identify the same divisor across charts. The two corners give
the edges $E_1E_3$ and $E_2E_3$, with total-transform multiplicities
$2,3,6$ on $E_1,E_2,E_3$, respectively. On the middle two charts the
strict transform meets $E_3$ at $s=1$, $t=0$. The two $s$ coordinates
are reciprocals on the overlap, so both charts describe the same point. The
intersection is transverse since the strict equation there is $1+s$.
All of these data are defined over
$\mathbf F_2$. Replay compares the derived equations, multiplicities,
branch attachment and incidence with the archived values. Changes to
execution timing do not affect the certificate. If the cached dual complex is
absent, replay reconstructs it from the charts.

The native prime field owns reduction, inversion of scalar denominators and
Frobenius powers. The polynomial parent owns the ordered coordinates. The
native plane Rees chart verifies its monomial subalgebra independently of
the cusp producer. [Prime-field API](../../native/prime_field.hpp) ·
[Prime-field session parent](../../engine/finite_fields.py) ·
[Rees chart](../../native/monomial_rees_chart.hpp) ·
[Cusp construction and certificate](../../native/prime_cusp.cpp)

Atlas also searches for embedded and intrinsic resolutions of reduced
hypersurfaces over prime fields. [General search and certificates](prime-resolution.md) ·
[Prime fields and their polynomial rings](../reference/rings.md#prime-fields-and-their-polynomial-rings)
