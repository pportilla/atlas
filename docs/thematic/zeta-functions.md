# Zeta functions and the monodromy conjecture

Let $f\in\mathbb Q[x_1,\dots,x_n]$ vanish at the origin. Two invariants of the germ of $f=0$ at the origin can be read from an embedded resolution.

- The **local topological zeta function** $Z_{\mathrm{top},0}(s)$ of Denef and Loeser, a rational function of $s$ built from the numerical data of the resolution.
- The **local monodromy zeta function** $\zeta_{f,0}(T)$, which records the eigenvalues of the monodromy on the cohomology of the Milnor fibre at the origin. A’Campo's formula computes it from the same resolution.

The topological monodromy conjecture of Denef and Loeser predicts that each pole $s_0$ of $Z_{\mathrm{top},0}$ gives an eigenvalue $e^{2\pi i s_0}$ of the monodromy at some point of $f=0$ near the origin. Atlas computes both zeta functions exactly and looks for such an eigenvalue for every pole.

This tutorial computes the two functions for the cusp, shows where every term comes from, and then checks the conjecture on germs whose eigenvalues appear only away from the origin. Each section is a complete script that starts from an empty session. The [cusp tutorial](../tutorial/resolving-a-cusp.md) introduces resolutions, and [Resolution objects and zeta functions](../reference/resolution-values.md) lists every field used here.

## Compute both zeta functions

Declare the coordinates, write the equation and resolve it. The zeta functions are fields of the resolution.

```atlas
R = ring("x", "y")
f = y^2 - x^3
Z = resolve(f)
print(Z.topological_zeta.expression)    # (4*s + 5)/((s + 1)*(6*s + 5))
print(Z.monodromy_zeta.expression)      # (1-T^6)/((1-T^2)*(1-T^3))
print(Z.topological_zeta.poles[1].value)    # -5/6
```

`resolve(f)` computes the geometry. The first time you read `Z.topological_zeta` or `Z.monodromy_zeta`, Atlas computes both functions from the saved charts and keeps them. To compute them during the call, write `resolve(f, monodromy=True)`. When only the zeta functions matter, `monodromy_check(f)` computes them together with the pole check described below.

Both functions are always computed on an embedded resolution. If `Z` is an intrinsic or weighted resolution, Atlas resolves the same equation in embedded mode when you first read a zeta function.

### From the shell

The command line computes the same functions and saves them with the resolution.

```sh
./atlas resolve 'y^2-x^3' --vars x,y --monodromy --json > cusp.json
./atlas monodromy cusp.json
```

The second command prints the monodromy zeta function of the saved record and the Euler characteristic of the Milnor fibre. Over HTTP, add `"zetas": ["monodromy", "topological"]` to a resolution request. [Command line](../reference/command-line.md#resolve-a-germ) · [HTTP requests](../reference/http-and-compute.md#request-a-resolution)

## The topological zeta function

Let $\pi$ be an embedded resolution and $E_i$ the components of the total transform $\pi^{-1}(f=0)$, the strict transform included. Each component has two numbers. The multiplicity $N_i$ is the order of $f\circ\pi$ along $E_i$, and $\nu_i-1$ is the order of the pulled-back volume form $\pi^*(dx_1\wedge\dots\wedge dx_n)$. For a set $I$ of components, $E_I^\circ$ denotes the points lying on exactly the components in $I$. [J. Denef and F. Loeser, *Caractéristiques d’Euler-Poincaré, fonctions zêta locales et modifications analytiques* (1992)](https://webusers.imj-prg.fr/~francois.loeser/jams92.pdf)

$$Z_{\mathrm{top},0}(s)=\sum_I \chi\big(E_I^\circ\cap\pi^{-1}(0)\big)\prod_{i\in I}\frac{1}{N_i s+\nu_i}.$$

Atlas returns the numerical data and the Euler characteristics of the strata.

```atlas
R = ring("x", "y")
T = resolve(y^2 - x^3).topological_zeta
print(T.numerical_data[0])    # {'component': 'E1', 'multiplicity': 2, 'nu': 2}
print(T.numerical_data[1])    # {'component': 'E2', 'multiplicity': 3, 'nu': 3}
print(T.numerical_data[2])    # {'component': 'E3', 'multiplicity': 6, 'nu': 5}
print(T.numerical_data[3])    # {'component': 'strict', 'multiplicity': 1, 'nu': 1}
print(len(T.strata))          # 6
print(T.strata[2])            # {'components': ['E3'], 'euler_characteristic': -1}
print(T.strata[5])            # {'components': ['E3', 'strict'], 'euler_characteristic': 1}
```

The curves `E1` and `E2` are projective lines, each meeting the rest of the total transform in one point, so each open part has Euler characteristic $1$. `E3` meets `E1`, `E2` and the strict transform, so its open part is a projective line minus three points, with Euler characteristic $-1$. The three intersection points each contribute $1$. The strict transform is not compact, and only its intersection with $\pi^{-1}(0)$ counts. Summing the six terms gives

$$\frac{1}{2s+2}+\frac{1}{3s+3}-\frac{1}{6s+5}+\frac{1}{(2s+2)(6s+5)}+\frac{1}{(3s+3)(6s+5)}+\frac{1}{(s+1)(6s+5)}=\frac{4s+5}{(s+1)(6s+5)}.$$

Every pole lies among the candidates $-\nu_i/N_i$. Here they are $-1$ (from `E1`, `E2` and the strict transform) and $-5/6$ (from `E3`). In general a candidate can cancel. `T.poles` keeps only the poles that survive, with their orders.

## Laurent coefficients

Use `zeta_principal_part(R, at, twist=1)` to inspect the cancellations at a rational point. `R` can also be the `.resolution` of a pole check. Give the centre as an integer, an exact rational, or a string such as `"-5/6"`.

```atlas
x, y, z = coordinates("x", "y", "z", coeffs=QQ)
R = resolve(x^2*y^2*z^3)
P = zeta_principal_part(R, "-1/2")
print(P.order, P.leading_coefficient)   # 2 -1/2
print(P.coefficients[0])                # -3
print(P.resolution == R)                # True
```

`P.coefficients` lists the coefficients of $(s-a)^{-1},(s-a)^{-2},\ldots$ in that order, with $a$ given by `P.at`. Here $Z(s)=1/((2s+1)^2(3s+1))$. The derivative of $1/(3s+1)$ contributes the simple pole coefficient $-3$.

- `P.maximum_order` is the largest order in a summand with nonzero Euler weight. The coefficient list extends to that order, including zeros after cancellation.
- `P.order` is the surviving order. At a regular point it and `P.leading_coefficient` are zero. When no summand has a pole the coefficient list is empty.
- `P.groups` collects terms with the same set of vanishing denominators. Each group has `components`, `coefficients`, `order`, `leading_coefficient` and `strata`. Each entry of `strata` includes all its components, its Euler weight and its expansion.
- `P.resolution` gives the original resolution. `P.record` gives a detached copy of the expansion. `P.auxiliary` marks labels of signed integration terms, as in a sum or contact calculation.

With `twist=d` for a positive integer $d$, the integral keeps a stratum only when $d$ divides every $N_i$ on it. Atlas applies this condition to the geometric strata. Separated sums use the corresponding twisted integral on the summands. Plane contact certificates supply only the ordinary integral.

```atlas
u, v = coordinates("u", "v")
R = resolve(v^2-u^5)
Q = zeta_principal_part(R, "-4/5")
print(Q.maximum_order, Q.order)         # 1 0
```

From the [command line](../reference/command-line.md#read-a-saved-record), run `./atlas zeta-principal-part cusp.json --at=-5/6 --json`. The [HTTP endpoint](../reference/http-and-compute.md#request-a-resolution) takes the same saved record, centre and twist.

## Sums in disjoint coordinates

For zeta functions alone, Atlas can split an equation into summands in independent sets of variables. It groups coordinates appearing in a common monomial, resolves each block and computes the two functions by exact arithmetic. The split also works with a nonreduced summand.

```atlas
x, y, z = coordinates("x", "y", "z")
C = monodromy_check((x^2+y^3)^2 + z^2)
print(C.resolution.engine)                          # separated-sum
print(C.topological_zeta.expression)                # (2*s^2 + 12*s + 11)/((s + 1)^2*(12*s + 11))
print(zeta_principal_part(C.resolution, -1).order)  # 2
```

A `separated-sum` record has status `zetas_computed`. Its `sum_certificate.summands` stores the ordered coordinate blocks and their equations. Each block that needs charts carries its embedded resolution. Replay checks these against the input and recomputes the integral. The denominator labels in `topological_zeta` refer to signed terms in the formula. Use `resolve(f)` for geometric divisors of the full equation. [Integration algorithm](../../native/resolution-algorithms.md#zeta-functions-of-separated-sums)

## Binomial fibres

When one coordinate occurs in a binomial or in a power of one,
`monodromy_check(f)` and `atlas resolve --zetas-only` can resolve
the divisor of the coefficients in the other variables. The two
coefficients may have common factors, and a monomial in the fibre
coordinate may multiply the binomial.

```atlas
x, y, z = coordinates("x", "y", "z")
f = (x^2 + y^3 + z^2*(x+y))^2
C = monodromy_check(f)
P = zeta_principal_part(C.resolution, "-7/12", twist=2)
print(C.resolution.engine, P.order, P.leading_coefficient, P.auxiliary)  # binomial-fibre 1 -7/3 True
```

The `binomial-fibre` record has status `zetas_computed`.
Its `fibre_certificate` gives the chosen coordinate and the base
resolution. Replay checks the equations and recomputes both coefficient
orders on the charts.

For an input with a large gap in total degrees, Atlas can also resolve
the product of the low and high degree parts. For example, the product
for $x^3 y+x^2 z^2+z^5+y^{21}$ needs only one copy of the factor $y$.
Atlas uses this route only when it can verify distinct orders of the
two parts on each component of the resolution. In this variant
`fibre_certificate` records a `degree` split and a resolution in all
the original coordinates. Signed integration terms carry auxiliary labels.
Use `resolve(f)` for charts of the full equation.
[Integration algorithm](../../native/resolution-algorithms.md#zeta-functions-in-a-binomial-coordinate)

## Coordinate powers over a coefficient

For a sum of coordinate powers and one mixed monomial multiplied
by a polynomial in the remaining variables, Atlas can resolve the
coefficient polynomial and integrate the powers directly. In the
example the coefficient is `x^2*w^2`.

```atlas
x, y, z, w = coordinates("x", "y", "z", "w")
f = x^2*w^2*y*z + y^4 + z^6
C = monodromy_check(f)
P = zeta_principal_part(C.resolution, "-17/24", twist=2)
print(C.resolution.engine, P.order, P.leading_coefficient)  # power-fibre 2 7/72
```

The `power-fibre` record stores the coefficient in
`power_certificate.base`. Replay checks the coordinate partition
and the resolution of the coefficient, including the orders needed
for divisibility twists. The calculation requires the mixed monomial
to have weight below one when the pure powers have weight one.
[Integration algorithm](../../native/resolution-algorithms.md#coordinate-powers-over-a-resolved-coefficient)

## Products on a common Newton fan

When several factors have transverse initial equations, Atlas can
compute zeta functions directly on a common fan. Each factor may
occur with its own multiplicity.

```atlas
x, y, z = coordinates("x", "y", "z")
f = x*y*(x^3+y^2+z^3)*(x^2+y*z)
C = monodromy_check(f)
P = zeta_principal_part(C.resolution, "-5/11", twist=11)
print(C.resolution.engine, P.order, P.leading_coefficient)  # newton-factors 1 1/33
```

The `fan_certificate` records coordinate orders, factor equations
and multiplicities, and the sizes of the fan. Replay recomputes
transversality, lattice indices and divisibility. A nearby
`transverse Newton factors` witness gives the normal coordinates and
the free parameters of a coordinate stratum. Use `resolve(f)` for a
resolution with charts.
[Integration algorithm](../../native/resolution-algorithms.md#zeta-functions-on-a-common-newton-fan)

## Projective pencils

Atlas can integrate over the projective directions of a block of
variables when two homogeneous forms on the block occur with
different monomial coefficients. This includes tangencies where the
angular equation has isolated ordinary double points.

```atlas
x, y, z = coordinates("x", "y", "z")
f = x^3 + x*(y+z) + y^3 + z^3
C = monodromy_check(f)
P = zeta_principal_part(C.resolution, "-7/6", twist=6)
print(C.resolution.engine, P.order, P.leading_coefficient)  # projective-pencil 1 1/6
```

The `pencil_certificate` records the coordinate partition, the
two degrees and the number of angular critical zeros. Replay
checks the projective equations again. Use `resolve(f)` for a
resolution with charts. [Integration algorithm](../../native/resolution-algorithms.md#zeta-functions-on-a-projective-pencil)

## The monodromy zeta function

Let $F_0$ be the Milnor fibre of $f$ at the origin and $h$ its monodromy. Atlas uses the convention

$$\zeta_{f,0}(T)=\prod_q\det\big(1-T\,h^*\mid H^q(F_0;\mathbb Q)\big)^{(-1)^{q+1}},$$

for the **unreduced** cohomology, so the trivial eigenvalue of $H^0$ is included. Write $E_i^\circ$ for $E_i$ with its intersections with all other components removed, including the strict transform. A’Campo's formula only needs the exceptional components over the origin. [N. A’Campo, *La fonction zêta d’une monodromie*, Theorem 3 (1975)](https://doi.org/10.1007/BF02565748)

$$\zeta_{f,0}(T)=\prod_i\big(1-T^{N_i}\big)^{-\chi(E_i^\circ\cap\pi^{-1}(0))}.$$

```atlas
R = ring("x", "y")
f = y^2 - x^3
M = resolve(f).monodromy_zeta
print(M.contributions[0])    # {'component': 'E1', 'multiplicity': 2, 'euler_characteristic': 1}
print(M.contributions[1])    # {'component': 'E2', 'multiplicity': 3, 'euler_characteristic': 1}
print(M.contributions[2])    # {'component': 'E3', 'multiplicity': 6, 'euler_characteristic': -1}
print(M.expression)          # (1-T^6)/((1-T^2)*(1-T^3))
print(M.milnor_fiber_euler_characteristic)    # -1
print(milnor_number(f).value)                 # 2
```

The contributions give $(1-T^2)^{-1}(1-T^3)^{-1}(1-T^6)^{1}$. The Euler characteristic of the Milnor fibre is minus the degree of $\zeta_{f,0}$, namely $\chi(F_0)=\sum_i N_i\,\chi(E_i^\circ\cap\pi^{-1}(0))=2+3-6=-1$. For an isolated plane curve singularity $\chi(F_0)=1-\mu$, which agrees with the Milnor number $\mu=2$.

## Check the monodromy conjecture

The conjecture asks, for each pole $s_0$ of $Z_{\mathrm{top},0}$, for a point $x$ of $f=0$ arbitrarily close to the origin at which $e^{2\pi i s_0}$ is an eigenvalue of the monodromy on $H^*(F_x;\mathbb C)$. If $s_0=-a/q$ in lowest terms, $e^{2\pi i s_0}$ is a primitive $q$-th root of unity. It is an eigenvalue exactly when the cyclotomic polynomial $\Phi_q$ divides the numerator or the denominator of the local zeta function at $x$.

`monodromy_check(f)` resolves $f$, computes both zeta functions and records a witness for every pole.

```atlas
R = ring("x", "y")
f = y^2 - x^3
P = monodromy_check(f)
print(P.status)                                     # verified
print(P.topological_zeta.expression)                # (4*s + 5)/((s + 1)*(6*s + 5))
p = P.poles[1]
print(p.value, p.eigenvalue_order)                  # -5/6 6
print(p.cyclotomic_exponent, p.witness)             # 1 origin zeta
q = P.poles[0]
print(q.value, q.eigenvalue_order, q.witness)       # -1 1 origin zeta
```

For the pole $-5/6$, the polynomial $\Phi_6=T^2-T+1$ divides $1-T^6$ but neither $1-T^2$ nor $1-T^3$. Its exponent in the origin zeta is $+1$, so the origin is a witness. The pole $-1$ predicts the eigenvalue $1$, and $\Phi_1=1-T$ appears with exponent $-1$.

The `status` summarizes the check. `verified` means every pole has a witness. `refuted` means that an exhaustive check proved that some pole's eigenvalue is absent from every Milnor fibre near the origin, which would contradict the conjecture. A quick check can end with `unresolved` or `inconclusive`, described in [Quick checks](#quick-checks). For a resolution you already have, `Z.monodromy_check` gives the same answer as `monodromy_check(Z)`. [Fields of a pole check](../reference/resolution-values.md#pole-check)

## Monodromy near the origin

The eigenvalue predicted by a pole need not occur at the origin. Consider the four planes $xyz(x+y)=0$. The origin zeta function is $1$, yet the topological zeta function has a pole at $-2/3$.

```atlas
R = ring("x", "y", "z")
P = monodromy_check(x*y*z*(x + y))
print(P.status)                              # verified
print(P.monodromy_zeta.expression)           # 1
print(P.topological_zeta.expression)         # -(s - 2)/((s + 1)^2*(3*s + 2))
p = P.poles[1]
print(p.value, p.cyclotomic_exponent)        # -2/3 0
print(p.witness)                             # nearby ordinary multiple point
print(p.transverse.point, p.transverse.transverse_germ)   # ('0', '0', '1') u1^2*u2+u1*u2^2
N = P.monodromy_zeta.nearby_strata
print(N[p.nearby_matches[0].stratum_index].expression)    # (1-T^3)
```

The three planes $x=0$, $y=0$ and $x+y=0$ contain the $z$-axis. At the point $(0,0,1)$ the germ is a product of a smooth factor and the transverse triple point $u_1u_2(u_1+u_2)$, whose zeta function $1-T^3$ contains $\Phi_3$. Such points lie arbitrarily close to the origin, so they witness the eigenvalue $e^{-4\pi i/3}$ of order three. The double pole $-1$ is witnessed by $H^0$ of the Milnor fibre at the origin, which always carries the eigenvalue $1$.

`P.monodromy_zeta.nearby_strata` lists every zeta function Atlas certified near the origin. Each entry has a `model` and the data of that model. The models are smooth points of a component of $f=0$, transverse binomials and Morse singularities on coordinate loci, transverse ordinary multiple points along the intersection lines of a plane arrangement, two smooth branches with generic contact along a coordinate subspace of codimension two, constant transverse types along unused coordinates, and transverse compositions. In `p.nearby_matches`, each `stratum_index` points into this list and `cyclotomic_exponent` is the exponent of $\Phi_q$ in that stratum's zeta function, positive for a zero and negative for a pole. The list may cover only part of the singular locus, so an empty list does not mean that the singularity is isolated.

The web workspace started by `./atlas serve` shows the same information. With both zeta functions selected, its witness table lists each actual pole and the strata whose local zeta function contains the predicted eigenvalue. For example, its **Singular line** example $x^2+y^2+tz^2+z^3$ has zeta function $1$ at the origin. At points of the line $x=y=z=0$ with $t\ne0$ the transverse Morse singularity has zeta function $1/(1-T^2)$, which supplies the eigenvalue $-1$ for the pole $-3/2$.

### Transverse compositions

A transverse composition writes $f=G(h_1,\dots,h_k)$, where the $h_i$ vanish on a component of the critical locus of codimension $k$. Near a point of $h_1=\dots=h_k=0$ where $dh_1,\dots,dh_k$ are independent, the $h_i$ are part of a coordinate system. There $f$ is $G$ times a smooth factor and has the zeta function of $G$. Atlas checks $f=G(h)$ as an identity of polynomials, and checks that the points where $dh$ drops rank form a smaller set, so that good points exist arbitrarily close to the origin.

This search decomposes the critical locus of $f$, which can take long: for the six hyperplanes $xyztu(x+y+z+t+u)=0$ it is still working after two minutes. The zeta functions do not depend on it. A quick search therefore gives it 15% of its time budget (3 of 20 seconds), keeps the compositions certified by then, and records in `monodromy_zeta.nearby_search` that the search stopped. An exhaustive search lets it finish. [Search](../../native/monodromy.cpp) · [Time limit](../../engine/resolve.py)

For $f=(x^2+y^2+z^2)^2+x^5$ the singular locus is the pair of lines $x=y^2+z^2=0$. With $u_1=x^2+y^2+z^2$ and $u_2=x$, Atlas finds $G=u_1^2+u_2^5$, whose zeta function $(1-T^{10})/((1-T^2)(1-T^5))$ witnesses the pole $-7/10$. That eigenvalue of order ten is absent from the zeta function at the origin.

```atlas
R = ring("x", "y", "z")
P = monodromy_check((x^2+y^2+z^2)^2+x^5)
print(P.status)                                # verified
t = P.poles[2].transverse
print(t.coordinates)                           # ('x^2+y^2+z^2', 'x')
print(t.transverse_germ)                       # u2^5+u1^2
```

Atlas computes the zeta function of a Brieskorn–Pham germ $\sum c_iu_i^{a_i}$ from its join formula and resolves any other $G$. The search tries the generators of the component's prime ideal and the irreducible factors of $f$ and its partial derivatives that vanish on the component. It covers at most eight variables and inputs of degree at most 32 with at most 128 terms.

## Decide the remaining poles exactly

When no zeta function at or near the origin contains the predicted eigenvalue, an exhaustive check runs an exact test. For a pole $s_0$, Atlas tests the roots $\alpha$ of the local Bernstein–Sato polynomial $b_{f,0}$ with $s_0-\alpha\in\mathbb Z$. The numbers $e^{2\pi i\alpha}$ are exactly the monodromy eigenvalues on the Milnor fibres at points sufficiently near the origin, the origin included. The test therefore decides every remaining pole, for non-isolated and non-reduced germs as well. [Saito, Remark 2.12](https://www.numdam.org/item/10.24033/bsmf.2227.pdf#page=15) · [Native root test and proof](../../native/resolution-algorithms.md#deciding-nearby-monodromy-eigenvalues-for-a-pole)

```atlas
R = ring("x", "y", "z")
P = monodromy_check(resolve(z^3 + x^4*y + x^5))
print(P.status)                                # verified
print(P.monodromy_zeta.expression)             # 1/(1-T^3)
p = P.poles[1]
print(p.value, p.cyclotomic_exponent)          # -7/12 0
print(p.witness, p.bernstein_root)             # local Bernstein–Sato root -7/12
print(P.local_bernstein_sato.by_pole["-7/12"].tested_roots)   # ['-7/12']
```

The pole $-7/12$ predicts an eigenvalue of order twelve, which the origin zeta $1/(1-T^3)$ lacks. The root $-7/12$ of $b_{f,0}$ supplies it. A check is `refuted` exactly when this test finds no root for some pole. The stronger form of the conjecture would ask for $b_{f,0}(s_0)=0$ for the pole itself.

## Compute the local Bernstein-Sato polynomial

For a nonzero polynomial $f$ in a ring over $\mathbb{Q}$, `bernstein_sato(f)` returns the monic polynomial $b_{f,0}(s)$ of least degree for which
$$b_{f,0}(s) f^s = P(s) f^{s+1}$$
with $P(s)$ a differential operator polynomial in $s$ whose coefficients are regular at the origin. Pass `point` in coordinate order to use another rational point. A local unit gives the constant polynomial $1$. The zero polynomial is excluded.

```atlas
x, y = coordinates("x", "y", coeffs=QQ)
f = y^2 - x^3*(x-1)^4
B = bernstein_sato(f)
print(B.expression)                       # (s+7/6)*(s+1)*(s+5/6)
print(B.degree, B.multiplicities["-1"])   # 3 1
C = bernstein_sato(f, point=[1, 0])
print(C.expression)                       # (s+5/4)*(s+1)^2*(s+3/4)
```

With `roots`, Atlas computes the order at each supplied value of $s$ directly. A zero records absence. Values differing by an integer are separate queries. Supply integers, exact rational numbers or rational strings. The keys of `.multiplicities` are reduced rational strings. Repeated inputs share a key.

```atlas
x, y = coordinates("x", "y", coeffs=QQ)
Q = bernstein_sato(x*y*(x-y), roots=[-1, "-4/6", "-1/3"])
print(Q.complete, Q.degree)                # False None
print(Q.multiplicities["-1"])              # 2
print(Q.multiplicities["-2/3"])            # 1
print(Q.multiplicities["-1/3"])            # 0
```

- `.roots` gives the distinct roots found in increasing order as rational numbers. The complete result has `.complete` equal to `True`, with `.degree` and the factored string `.expression`. A restricted query leaves both fields at `None`.
- `.equation` retains its input ring `.ambient`. Read `.point` for the evaluation point. The `.method` field reports `coordinate` for a coordinate product or smooth equation, `tensor` for simplification by units or independent variables, `power` for a single block with a common power, `brieskorn` for an isolated critical point solved by lattice saturation, `power-fibre` for coordinate powers with a mixed coefficient, `relative` for a finite projection to a line, and `weyl` for differential operator elimination.
- For a coordinate monomial times a local unit of total monomial degree over 10000, a full result uses `.progressions`. Each entry $a$ stands for the product of $(s+j/a)$ from $j=1$ through $a$. Then `.roots` and `.multiplicities` are `None`. Query selected roots to read their orders without expanding the product.

For an isolated critical point Atlas can use the Brieskorn lattice. It certifies a finite local Jacobian algebra, computes the action on the saturated lattice and reads the root orders from a minimal polynomial. This method also works when the polynomial has other critical points away from the marked point. [Finite computation and bounds](../../native/resolution-algorithms.md#isolated-critical-points)

For a critical curve Atlas can keep one coordinate as a parameter. It checks that the transverse derivatives give a finite algebra and that finitely many relations determine every higher derivative. A local calculation can separate the marked point from other critical points on the same fibre. When using the entire transverse algebra, Atlas checks that the marked point is the only critical point of the zero fibre over that parameter. The same methods apply to `bernstein_point_quotient`. [Relative calculation and bounds](../../native/resolution-algorithms.md#a-finite-projection-to-a-line)

```atlas
t,y1,y2 = coordinates("t","y1","y2",coeffs=QQ)
f = y1^3+y2^3+(t+y1)^3*y1*y2
B = bernstein_sato(f)
Q = bernstein_point_quotient(f)
print(B.method, B.degree, Q.expression)    # relative 13 (s+7/9)
```

For [coordinate powers over a coefficient](#coordinate-powers-over-a-coefficient),
Atlas can compute the Bernstein polynomial using just the shift equations
of the coefficient. It also computes the point quotient this way.
[Power fibre calculation](../../native/resolution-algorithms.md#bernstein-calculation-for-coordinate-powers)

```atlas
f = y1^3+y2^3+t^3*y1*y2
B = bernstein_sato(f)
Q = bernstein_point_quotient(f)
print(B.method, B.degree, Q.expression)    # power-fibre 13 (s+7/9)
```

The command `./atlas algebra bernstein-sato --vars x,y --poly 'x*y*(x-y)' --roots=-1,-2/3` runs the same native calculation. When the lattice calculation is unavailable, the general method computes a global polynomial and tests its roots locally. A query for selected roots first tries local reductions and switches to the shared global calculation if they grow too large. Both elimination methods can require large Gröbner bases. [Algorithm and correctness](../../native/resolution-algorithms.md#computing-local-bernstein-sato-multiplicities)

For a power $g^m$, distinct roots of $g$ can contribute to the same root of the new polynomial. When this happens Atlas follows successive shifts of $g^s$ using one differential operator basis to compute the order. The result can be smaller than the sum of the contributing orders. [Power algorithm](../../native/resolution-algorithms.md#powers-and-quadratic-coordinates)

```atlas
x,y = coordinates("x","y")
B = bernstein_sato((x^4+y^4)^2)
print(B.method, B.degree)                  # power 11
print(B.multiplicities["-3/4"])            # 1
```

## Compute a Bernstein quotient by an ideal

Use `bernstein_quotient(f, generators, *, roots=None, point=None)` to add polynomial relations to the local Bernstein module. Write $I$ for the supplied ideal and $D_p$ for the ring of differential operators at the marked point. The result gives the minimal polynomial of $s$ on

$$
D_p[s]f^s \big/ D_p[s](f,I)f^s .
$$

Atlas always includes the equation $f$. An empty list gives the local Bernstein–Sato polynomial. Taking the ideal of the marked point on the zero fibre gives the point quotient. The ideal generated by the first derivatives gives the reduced Bernstein–Sato polynomial on that fibre. The point defaults to the origin.

```atlas
x,y,z = coordinates("x","y","z", coeffs=QQ)
f = x^2 + y^3*z
I = ideal(x,y)
Q = bernstein_quotient(f,I)
print(Q.expression, Q.generators)  # (s+5/6) (x, y)
B = bernstein_quotient(f,[x,y^2],roots=["-5/6","-7/6"])
print(B.multiplicities["-5/6"], B.multiplicities["-7/6"])  # 1 1
```

Here $Q$ has one root $-5/6$. Replacing $y$ with $y^2$ in the list of generators retains a second root $-7/6$. A saved ideal, a list, or a tuple must use the same parent ring as the equation. Read the original inputs in `.equation`, `.generators`, `.ambient`, and `.point`. The extra equation included by Atlas does not appear in `.generators` unless you supplied it.

A full result has `.complete` true and supplies `.degree` and `.expression`. With `roots=` these two fields are `None` and `.multiplicities` includes zero for every missing root requested. Large coordinate products may use the same `.progressions` as the ordinary Bernstein calculation or a compact `.ranges` description. Each range $(a,b,d,e)$ contributes $\prod_{j=a}^b (s+j/d)^e$. Negative powers cancel against other ranges. Both compact forms leave `.roots` and `.multiplicities` unexpanded at `None`. Query selected roots directly to read their orders.

The command `./atlas algebra bernstein-quotient --vars x,y,z --poly 'x^2+y^3*z' --gen x --gen y` uses the same [native calculation](../../native/resolution-algorithms.md#bernstein-quotients-by-ideals). Repeat `--gen` for each generator.

## Compute the Bernstein point quotient

Use `bernstein_point_quotient(f, point=None)` to compute the minimal polynomial $q(s)$ of $s$ on
$D[s]f^s / D[s] \mathfrak m_p f^s$. Here $D$ denotes local differential operators and $\mathfrak m_p$ consists of functions vanishing at the chosen point. The default point is the origin. Pass a list of rational coordinates in ring order to change it.

```atlas
x,y = coordinates("x","y", coeffs=QQ)
Q = bernstein_point_quotient(y^2-x^3)
print(Q.expression, Q.degree)             # (s+5/6) 1
print(Q.multiplicities["-5/6"])           # 1
U = bernstein_point_quotient(y^2-x^3, point=[1,1])
print(U.expression)                       # 1
```

The value records the input `.equation`, its `.ambient` ring, the `.point`, the computational `.method`, and the complete factorization in `.roots` and `.multiplicities`. Use `bernstein_sato(f, point=p)` for the local Bernstein–Sato polynomial. At a critical point of the zero fibre, $q(s)$ divides $b_{f,p}(s)/(s+1)$. The point quotient depends on the ambient space. An unused variable makes this quotient zero with polynomial 1.

The command `./atlas algebra bernstein-point-quotient --vars x,y --poly 'y^2-x^3'` uses the same [native calculation](../../native/resolution-algorithms.md#bernstein-point-quotients).

A value with `.method == "symbols"` uses the leading symbols of differential operators. Atlas checks that the lifted relations generate the local annihilator, including any extra relations needed at the marked point. If that check cannot finish within the work limit, Atlas uses full graph elimination. [How Atlas certifies the relations](../../native/resolution-algorithms.md#lifting-graphs-from-their-leading-symbols)

## Germs made of polynomial graphs

Some germs have zeta functions that Atlas computes without charts in three dimensions. Suppose that $f$ factors over $\mathbb Q$ into graphs $z=c_i(x,y)$ through the origin. The pairwise differences of the roots define a plane curve. When that curve is reduced at the origin, Atlas resolves it and integrates over the fibre coordinate $z$. The record then has status `zetas_computed`, and its plane resolution is saved in `contact_certificate.base_resolution`. [Derivation of both formulas](../../native/resolution-algorithms.md#integrating-three-polynomial-graphs-over-a-resolved-contact-curve)

```atlas
R = ring("x", "y", "z")
f = z*(z-y^2+x^3)*(z-y^2+x^3-x^4-y^3)
P = monodromy_check(f)
print(P.status, P.resolution.status)           # verified zetas_computed
print(P.monodromy_zeta.expression)             # (1-T^6)*(1-T^8)*(1-T^9)*(1-T^11)/((1-T^3)*(1-T^18)*(1-T^22)*(1-T^32))
print(len(P.poles))                            # 4
```

The four poles are $-1$, $-11/18$, $-13/22$ and $-19/32$, all witnessed at the origin. `P.candidate_poles` also shows the candidates that cancel. For example $-5/8$ has eigenvalue order $8$, cyclotomic exponent $0$ and pole order $0$.

### Four graphs

Adding the graph $z=y$ changes both zeta functions. At a point of a strict contact branch two roots coincide and count as a double root.

```atlas
R = ring("x", "y", "z")
f = z*(z-y^2+x^3)*(z-y^2+x^3-x^4-y^3)*(z-y)
P = monodromy_check(f)
print(P.status)                                # verified
print(len(P.poles), P.poles[0].value, P.poles[0].order)   # 4 -1 2
```

### Three quadratic translates

Atlas also treats three factors $(z-c_i(x,y))^2-D(x,y)$ over $\mathbb Q$ with centres $c_i$ and a common radicand $D$, all vanishing at the origin. It recovers the centres and the radicand from the factorization. The contact calculation applies when $D$, the centre differences $d_{ij}=c_i-c_j$ and the polynomials $d_{ij}^2-4D$ have a reduced product at the origin. [Regression examples](../../tests/test_quadratic_translate_monodromy.py)

```atlas
R = ring("x", "y", "z")
D = y^3 - x^5
A = y^2 - x^3
B = x^4 + y^3
f = (z^2 - D)*((z - A)^2 - D)*((z - A - B)^2 - D)
P = monodromy_check(f)
print(P.status)                                        # verified
print(P.monodromy_zeta.milnor_fiber_euler_characteristic)   # 415
```

The six roots $c_i\pm\sqrt D$ have contact orders and ramification that determine the integrals on the plane resolution. All eight poles, a double pole at $-1$ and seven simple poles, have witnesses at the origin.

## Quick checks

By default `monodromy_check` and `resolve` search exhaustively, until the result is certified or you interrupt them. With `search="quick"` the same search has a time budget of 20 seconds, or the `seconds=N` you give, and the resolution is inconclusive only when the budget ends. [Quick search](resolution-pipeline.md#quick-search)

```atlas
t = coordinates("t")
f = t^200
Q = monodromy_check(f, search="quick")
print(Q.status)                       # inconclusive
print(Q.reason)                       # Quick parsing accepts exponents up to 128.
P = monodromy_check(Q.resolution)
print(P.status, P.poles[0].value)     # verified -1/200
```

A quick check reports `inconclusive` when it stopped before both zeta functions were computed, and `unresolved` when they were computed but a pole still lacks a witness. Passing the resolution of a quick check, `Q.resolution`, to `monodromy_check` continues the check exhaustively from the saved record. With `check_isolation=True`, a check that ends `unresolved` or `refuted` also computes the local Milnor number in `P.milnor_number`. For an isolated singularity, a quick check that misses a predicted eigenvalue then reports `isolated_candidate`, a case to check independently.
