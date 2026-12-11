# Resolution over finite fields and global affine ideals

## Resolve a hypersurface

Pass a reduced polynomial vanishing at the origin in a ring over `GF(q)`, where $q$ is a prime power.
Atlas searches for an embedded resolution of the affine hypersurface. Its
restriction resolves the germ at the origin. With `mode="intrinsic"`, Atlas
returns the smooth strict transform with its map to the original hypersurface.

```atlas
R = ring("x", "y", "z", coeffs=GF(2))
f = x*y + z^2
Z = resolve(f)
print(len(Z.charts), Z.steps[0].centre)       # 3 ['x', 'y', 'z']
C = Z.chart("C1")
a, b, c = C.coordinates
print(C.pullback(f) == a^2*(b+c^2))           # True
Y = resolve(f, mode="intrinsic")
print(Y.chart("C1").pullback(f) == 0)         # True
```

The example blows up the origin. On the first chart the exceptional equation
is $a=0$ and the strict equation is $b+c^2=0$. Their differentials are
independent in characteristic two. In intrinsic mode $b+c^2$ is a relation
in the chart's coordinate ring.

```sh
./atlas resolve 'x*y+z^2' --vars x,y,z --characteristic 2 --json > surface.json
./atlas recompute-dual-complex surface.json
```

Use `seconds=5` at the prompt or `--seconds 5` on the command line for a
time budget. An expired search returns `inconclusive`. The unbounded
search has no practical runtime estimate. Complicated singularities can
exhaust available time or memory. Complex Milnor-fibre zetas require
characteristic zero. [Prime fields and polynomial rings](../reference/rings.md#prime-fields-and-their-polynomial-rings)

## Resolve and replay a cusp over GF(4)

```atlas
K = GF(4)
a = K.generator
R = ring("x", "y", coeffs=K)
f = y^2 + a*x^3
Z = resolve(f)
C = Z.chart("C2")
s, t = C.coordinates
print(len(Z.charts), C.parent.coeffs == K)         # 4 True
print(C.pullback(f) == s^2*t^6*(1+a*s))           # True
print(recompute_dual_complex(Z).cells == Z.dual_complex.cells)  # True
```

The second chart has $x=st^2$ and $y=st^3$. Its total transform is
$s^2t^6(1+as)$, so the strict transform meets $t=0$ at $s=1/a=a+1$.
This point is defined over $\mathbf F_4$. The exceptional multiplicities
across the four charts are 2, 3 and 6.

```sh
./atlas resolve 'y^2+a*x^3' --vars x,y --field-order 4 --json > cusp4.json
./atlas recompute-dual-complex cusp4.json
```

The saved `coefficient_field` contains the characteristic, degree, order,
generator name and monic modulus. Replay validates this presentation,
reconstructs the blowup and verifies the strict and exceptional equations.
Both embedded and intrinsic modes use this field. [Finite extension fields and their polynomial rings](../reference/rings.md#finite-extension-fields-and-their-polynomial-rings)

## How Atlas searches

Atlas first tests smoothness. It then tries ordinary point blowups, Newton
polygon ideals for plane curves and their products with affine space,
linear coordinate changes suggested by tangent hyperplanes, and the Jacobian
ideal. The original four-chart cusp certificate remains supported.
[Worked cusp example](prime-field-cusp.md)

The general search enumerates finite lists of polynomials in the source
ring as candidate blowup ideals. It requires the common zero set of each
candidate to lie in the singular locus. For each admitted ideal it visits
every standard chart. Smoothness checks can discard an entire model.
A surviving model gets further turns to find local equations on principal
opens until those opens cover every chart. Finite lists, exponent vectors,
coefficients and multiplicities have arbitrary-precision integer encodings.
Every finite ideal and every finite local witness over the chosen finite field
occurs at a finite index. This enumeration is expensive even for small
equations.

**What termination depends on.** For a reduced affine hypersurface over a
finite field, this search eventually succeeds if an ordinary single ideal
blowup with the stated embedded resolution properties exists, assuming
unbounded resources. Each affine blowup chart is quasi-compact. At each
point of such a model, local parameters describing the exceptional and strict
divisors extend, up to units, to polynomial representatives on a principal
open. Finitely many such opens suffice. The enumeration eventually visits
their ideal and representatives. A principal centre gives the identity
blowup and is covered by the initial smoothness test.

The perfect-fields PDF on the IAS site states this existence result as
Theorem 1.5 under Theorems LU and SC. Its introduction identifies a further
input PF in the treatment of LU. Atlas verifies each successful result by
finite calculations independent of these existence hypotheses. The software
implements the search over finite fields in Atlas's hypersurface input model.
[IAS introduction and Theorem 1.5](https://www.math.ias.edu/~bhatt/resolutions/res-varieties-2026-12-07.pdf#page=3) · [Publication notes](https://www.math.ias.edu/~bhatt/resolutions/)

## Replay a blowup certificate

The certificate kind is `prime-rees-snc-v1`. Its `centre` lists polynomials
in the original source ring. Its `cover[i]` contains the principal opens
certifying the chart for generator $g_i$. An optional elementary shear
specifies an invertible change of presentation fixing the origin.

For a polynomial source algebra $A$, the chart algebra is
$A[g_j/g_i]\subset\operatorname{Frac}(A)$. Atlas computes the relations
by saturating the graph equations $g_i u_j-g_j$ by $g_i$. For a coordinate
blowup or a plane monomial ideal it can certify a polynomial presentation
directly. A patch with `open=h` is the affine scheme $D(h)$ in this
chart. Its coordinate ring includes the relation $v h-1$ when an inverse
is needed. The source and chart rings each own their ordered coordinates.

For every patch the native verifier checks the following facts.

- The ambient chart is smooth. The Jacobian ideal detects defects over
  the algebraic closure of the coefficient field.
- The union of the recorded exceptional equations has precisely the zero
  set of the pivot, by mutual radical containment.
- The pulled-back equation generates the same ideal as the strict equation
  times the listed powers of the exceptional equations. Thus a change by a
  local unit preserves the divisor and its multiplicities.
- For every subset of these equations, the locus where they vanish and the
  corresponding Jacobian rank drops is empty. This certifies a smooth strict
  transform transverse to every exceptional stratum.
- The principal opens cover their standard affine, and every generator of
  the centre has a standard affine in the certificate. The resulting
  modification is proper because it is an ordinary blowup.

Replay rebuilds all these rings and loci from the input, centre and witnesses.
It compares the result with the archived maps, equations and multiplicities.
It can reconstruct an omitted cached dual complex. In intrinsic mode the
chart ring also imposes the strict equation and empty charts are discarded.

Read `C.local_exceptional` for chart equations and multiplicities.
`Z.dual_complex.status` describes how much *global incidence* Atlas
computed. For the identity, the embedded ordinary blowup at the origin
and the split toric plane charts, Atlas identifies the exceptional components
across charts. Other models can have a certified resolution and a
`partial` dual complex. Their chart records retain the local exceptional
equations. Branch markings are available for the original cusp certificate.

The [prime-field affine algebra](../../native/prime_ideals.hpp) implements
ideal membership, saturation and quotient-ring arithmetic. The
[Rees chart](../../native/prime_rees.hpp) owns its affine presentation and
projection. The [crossing patch](../../native/prime_crossings.hpp) describes
the local witness checked on replay. The
[witness enumeration](../../native/prime_witness_enumeration.hpp) determines
how the general search visits centres and local equations.
[Timing comparisons with Singular](../../benchmarks/prime-resolution.md)

## Resolve an affine ideal

`resolve(I)` resolves the whole affine scheme defined by an ideal in a polynomial
ring over `QQ`, `GF(p)`, or a presented `GF(p^n)`. The source must be nonempty,
reduced and equidimensional. Its generators may be redundant and its codimension
may exceed one. For example, take the affine cone over a twisted cubic with a
coordinate rescaled by a generator of $\mathbb F_4$.

```atlas
K = GF(4)
a = K.generator
R = ring("x", "y", "z", "w", coeffs=K)
I = ideal(x*z+a*y^2, x*w+a*y*z, y*w+z^2)
Z = resolve(I)
print(Z.scope, Z.codimension, len(Z.charts))      # global_affine 2 4
C = Z.chart("C1")
print(Z.ideal.parent == R, C.strict_ideal.parent == C.ambient)  # True True
print(verify_resolution(Z.record).status)         # verified
```

The centre is the vertex $(x,y,z,w)$. In the $x$-chart the projection is
$(x,u,v,t)\mapsto(x,xu,xv,xt)$. The strict ideal is generated by
$v+a u^2$ and $t+a^2 u^3$. Thus $x,u$ are free coordinates on the strict
surface and $x=0$ cuts it transversely. The other three pivots complete the
projective cover. Over `QQ` the ideal $(xz-\tfrac23y^2,xw-\tfrac23yz,yw-z^2)$
gives the same four-chart construction with rational coefficients.

`I.parent` owns the ordered coordinates and `I.coeffs` owns the coefficients.
`I.generators` and `I.order` retain the input presentation. `C.pullback(I)`
extends the ideal along the chart map. `C.strict_ideal` is the saturated ideal
in the chart's polynomial presentation and includes its blowup relations.
In intrinsic mode the strict equations become relations in `C.parent`.
In embedded mode Atlas certifies a smooth strict transform transverse to every
exceptional stratum. Principalization of the input ideal is a stronger condition.

Finite-field resolution and saved-record verification compute the same reduced
lex bases in the polynomial ring of each chart. Atlas can work directly with
extension coefficients in small fields, including `GF(4)`. It rebuilds the
charts and their bases when a record is replayed.
[Native algorithms and field representations](../../native/KERNEL.md#lex-bases-for-finite-field-resolution)

### The geometric scope over QQ and finite fields

| Input | Domain certified | Saved data |
| --- | --- | --- |
| `resolve(f)` | Hypersurface germ at the origin | Source polynomial, coordinates and origin |
| `resolve(ideal(f))`, `resolve(I)` | Entire affine scheme | Coefficient field, ordered coordinates and ideal generators |
| `resolve(I, prime=P)` | Germ of the affine scheme at the prime | Prime presentation, localization and chart neighborhoods |
| `resolve(J)` for an ideal of a local ring | Germ at the prime of `J.parent` | Ordered fraction generators, quotient presentation if present, prime and chart neighborhoods |

`Z.scope` reports `"germ_at_origin"`, `"global_affine"`, or `"at_prime"`. The optional
`scope=` argument checks that the input matches the intended domain. Both forms
keep the same ambient polynomial ring. Atlas reads older polynomial records
using their origin-germ convention. For example, in $\mathbb Q[x,y,z]$ take
$I=(z,x(y-1))$. Its germ at the origin is a smooth line because $y-1$ is a
unit there. The global curve has two lines crossing at $(0,1,0)$. Over a finite
field a singular closed point can have a residue field larger than the ground
field. The global Jacobian tests include those points.

```atlas
R = ring("x", "y", "z", coeffs=QQ)
I = ideal(z, x*(y-1))
print(local_smoothness(I, point=(0,0,0)).value)    # True
print(local_smoothness(I, point=(0,1,0)).value)    # False
Z = resolve(I, scope="global_affine")
print(verify_resolution(Z).chart_count)           # 3
```

A germ of $A=K[x_1,\ldots,x_n]/I$ at a chosen point requires its prime
$\mathfrak p$, the localization $A_{\mathfrak p}$ and the map $A\to A_{\mathfrak p}$.
This determines which denominators are units and how to restrict chart maps.
A principal open $D(s)$ instead has the explicit ring $A[1/s]$. A cover by such
opens requires evidence that they cover the claimed domain. Over `QQ`,
`localize(I,P)` already computes with an ideal at a specified prime, and
`local_smoothness` accepts a rational point. For an ideal over either coefficient field, `resolve(I, prime=P)` carries this localization through every chart check. [Affine schemes and their stalks](https://stacks.math.columbia.edu/tag/01HR)
and [flat base change for blowups](https://stacks.math.columbia.edu/tag/0805).

## Verify the ideal charts

`verify_resolution(Z)` and `verify_resolution(Z.record)` return a report with
`status`, `base_field`, `mode`, `chart_count`, `scope` for ideal records, and
`incidence_status`. The latter reports the separately certified dual complex.
A complete resolution may have partial global exceptional incidence.

The native verifier reconstructs the source, tests reducedness and pure
dimension, and reads the ordered centre from the certificate. For every centre
generator $g_i$ it rebuilds the standard blowup algebra $R[g_j/g_i]$, substitutes
the projection in **all** source generators and saturates by $g_i$ to take the
scheme-theoretic closure away from the centre. It then checks smoothness and,
in embedded mode, transversality on every exceptional stratum. It compares all
saved equations and maps to the reconstruction. Empty intrinsic charts have
their pivot indices recorded and checked. Replay uses the saved centre directly
and runs independently of the search.

The search tries the identity and candidate centres supported on the singular
locus, then enumerates ideals for a single ambient blowup. The verifier currently
uses exceptional equations obtained by factoring the pivot in its polynomial
presentation. A quick search can return `inconclusive`, and exhaustive search
has no guaranteed termination for every variety with these witnesses. Set
`seconds=` for a bounded search.

```sh
./atlas resolve --field-order 4 --vars x,y,z,w \
  --gen 'x*z+a*y^2' --gen 'x*w+a*y*z' --gen 'y*w+z^2' --json > cone.json
./atlas verify-resolution cone.json
```

For HTTP, post an ordered `generators` array with `variables` and a field
declaration to `/api/resolve`. A global ideal defaults to `QQ` if no field is
given. Post the returned record itself to `/api/verify-resolution`.

## Resolve at a prime

Give `resolve` an ideal $I$ in a polynomial ring $R$ over `QQ`, `GF(p)` or
`GF(p^n)` and a prime $P$ of the **same live ring** containing $I$.
The prime can be nonmaximal, and a closed point can have a residue field larger
than the ground field. The germ must be reduced and equidimensional. Components
and embedded structure supported away from the germ do not affect that test.

```atlas
K = GF(4)
a = K.generator
R = ring("x", "y", "z", coeffs=K)
I = ideal(z, x*y*(y+a))
P = ideal(x, y, z)
L = localized_ring(P)
Z = resolve(I, prime=L)
print(Z.scope, Z.dimension, len(Z.charts))        # at_prime 1 3
print(Z.prime == P, Z.local_ring == L)             # True True
print(Z.chart("C2").source_open == y+a)           # True
print(verify_resolution(Z.record).status)         # verified
```

This curve has crossings at $(0,0,0)$ and $(0,a,0)$. On the second chart,
inverting $y+a$ removes the second crossing. Its value at the specified prime
is the nonzero scalar $a$. The example over `QQ` uses $y-1$ in place of $y+a$.
For local results `Z.dimension` is the Krull dimension of the stalk and
`Z.codimension` is the codimension inside the local ambient space. For example
the local dimension at the generic point of a reduced component is zero.

### Local rings, fractions and the canonical map

`L = localized_ring(P)` and `localize(R,P)` give the ambient local ring $R_P$.
Its canonical map `L.map` has domain `R`, codomain `L` and ordered generator
images `L.coordinates`. In `Z` these are `Z.local_ring` and `Z.localization_map`.
The variety itself has local ring `Z.stalk`, also available as
`localized_ring(P, modulo=I)`. The domain of its map is the quotient $R/I$.
Use `.fraction(f,s)` for a fraction given by ambient representatives. Its
denominator must lie outside $P$. The returned fraction remembers its parent
and exposes its numerator, denominator and unit status.

```atlas
R = ring("x", "y", coeffs=QQ)
I = ideal(x*y)
P = ideal(x)
L = localized_ring(P)
O = localized_ring(P, modulo=I)
print(L.map.domain == R, L.fraction(1,y) * L.map(y) == 1)  # True True
print(L.map(x) == 0, O.fraction(x) == 0)                   # False True
print(O.map.domain == I.quotient_ring)                     # True
```

In a quotient stalk, equality of fractions is tested after cross multiplication.
A polynomial $f$ vanishes there precisely when $(I:f)$ contains an element
outside $P$. This accounts for components removed by localization.

### Ideals in local rings

Use `J = L.map(I)` to extend an ideal along the canonical localization map.
Use `ideal(f1, f2)` to declare an ideal from fractions in the same live local
ring. `J.parent` is that ring, `J.prime` is its prime, and `J.generators` retains
the ordered local fractions. `J.order` specifies the monomial order of the
ambient presentation. An empty list gives the zero ideal with `ideal(ring=L)`.
Coordinate names retain their original parents when you call `use_ring(L)`.

```atlas
K = GF(4)
a = K.generator
R = ring("x", "y", "z", coeffs=K)
P = ideal(x, y, z)
L = localized_ring(P)
I = ideal(z, x*y*(y+a))
J = ideal(L.fraction(z, y+a), L.map(x*y*(y+a)))
Z = resolve(J)
print(J.parent == L, Z.local_ideal == J)                  # True True
print(Z.scope, verify_resolution(Z.record).chart_count)  # at_prime 3
print(Z.record.charts == resolve(L.map(I)).record.charts) # True
print(Z.record.charts == resolve(I, prime=L).record.charts) # True
```

Here $y+a$ is a unit at $P$, so $z/(y+a)$ generates the same ideal as $z$ in
$R_P$. The saved record carries the actual denominator. The same constructions
work over `QQ` and prime fields. A generator that is a unit defines the empty
germ, which `resolve` rejects.

For `O = localized_ring(P, modulo=B)`, the parent is $(R/B)_P$. For example,
`resolve(ideal(O.fraction(x*y, 1+y)))` with $B=(z)$ resolves the germ defined
in $R_P$ by $(z,xy)$. In embedded mode the ambient space for the blowup is the
localized polynomial space. `Z.local_ideal.parent` retains $O$ and `Z.ideal`
gives the ambient polynomial presentation used by the charts.

The certificate kind `local-fraction-ideal-rees-v1` extends the prime-local
chart certificate. Its `generators` list contains the quotient relations
followed by the ordered numerators. Its `local_ideal.denominators` gives one
denominator per numerator. For a quotient parent, `relation_count` and
`quotient_order` in `local_ideal` identify its presentation, including a quotient
with zero relations. Replay verifies the prime, containment of the equations,
and invertibility of each denominator. This identifies the recorded equations
with the ideal of fractions after localization. Replay then checks every
blowup chart over that prime. Two unit denominators on the same numerator
define the same local ideal.

### Replay of a local resolution

The certificate stores the prime and its reduced basis, the centre, and the
source open on which the pure, reduced presentation is certified. Each chart
specifies its own `source_open` and affine equations for that neighborhood.
`C.source_open` belongs to the original polynomial ring. `C.parent` is the
finite presentation on that open. `C.pullback_map` maps ambient polynomials
into this presentation. Restricting these charts along $R\to R_P$ gives the
charts over the germ.

Replay certifies primality and containment, reconstructs the full standard
blowup cover, saturates each strict ideal by the pivot, and checks smoothness
and embedded transversality. When a bad locus is nonempty globally, elimination
computes its contraction to the source ring. A polynomial $s$ in that
contraction and outside $P$ certifies that the bad locus disappears on $D(s)$.
The chart presentation includes the equation adjoining the inverse of the
pullback of $s$. All the opens contain the prime, so all standard pivots remain
covered after base change. Empty intrinsic pivots are checked as well.
Search has the same single-blowup witness scope as global affine ideal resolution.
[Blowups and flat base change](https://stacks.math.columbia.edu/tag/0805).

```sh
./atlas resolve --field-order 4 --vars x,y,z --gen z --gen 'x*y*(y+a)' \
  --prime-gen x --prime-gen y --prime-gen z --json > germ.json
./atlas verify-resolution germ.json
```

For HTTP and worker requests, supply `prime` as an ordered array of polynomial
strings alongside `generators`. Use an empty array for the zero prime.
