# Coordinates, polynomials and ring maps

A ring owns its ordered coordinates, and every polynomial remembers the ring it belongs to. The functions on this page declare polynomial rings over $\mathbb Q$, their quotients, and polynomial rings over finite fields, name and select them in the workspace, read, divide and factor polynomials, and define maps between rings. [Rings, coordinates and maps](../tutorial/rings.md) · [Polynomials and ideals](../tutorial/polynomials-and-ideals.md)

## Declare a ring and compute in it

`ring` declares the ring and binds its coordinates to the same names. Polynomials are then written directly.

```atlas
R = ring("x", "y")                          # Q[x, y], with x and y bound
f = (x + y)^2 * (x - y)
print(f.parent == R)                        # True
print(factor(f))                            # 1*(x-y)*(x+y)^2
print(gcd(f, x^2 - y^2))                    # x^2-y^2
print(polynomial("x^2 + y/2", ring=R))      # x^2+1/2*y
S = ring("t")
phi = hom(R, S, images=(t^2, t^3))          # x -> t^2, y -> t^3
print(phi(y^2 - x^3))                       # 0
```

| To obtain | Write |
| --- | --- |
| A polynomial ring and its coordinates | `R = ring("x", "y")` or `x, y = coordinates("x", "y")` |
| A polynomial from a string | `polynomial("x^2 + y", ring=R)` |
| The ring of a polynomial | `f.parent` |
| A default ring for strings and numbers | `use_ring(R)`, `active_ring()` |
| The saved name of a ring, or its deletion | `ring_name(R)`, `delete_ring(R)` |
| A factorization over $\mathbb Q$ or over $\overline{\mathbb Q}$ | `factor(f)`, `absolute_factor(f)` |
| A greatest common divisor or a resultant | `gcd(f, g)`, `resultant(f, g, x)` |
| Division with remainder | `polynomial_division(f, g)` |
| A quotient ring | `quotient_ring(ideal(f))` |
| The zero ideal in a specified ring | `R.ideal(0)` or `ideal(0, ring=R)` |
| A ring map given by the images of the coordinates | `hom(R, S, images=(...))` |
| Exact linear algebra over $\mathbb Q$ | `matrix_analysis(rows)` |
| Arithmetic modulo an integer | `modular_arithmetic(action, values, modulus)` |

## Prime fields and their polynomial rings

`GF(p)` returns the prime field with `p` elements. Atlas checks primality in
C++. The field is a live parent with an empty coordinate tuple. Its
`.order` and `.characteristic` are both `p`. A polynomial ring over this
field owns its own ordered generators. Read its characteristic as `R.coeffs.characteristic`.

```atlas
k = GF(2)
R = ring("x", "y", coeffs=k)
print(R.coeffs == k, x.parent == R)          # True True
print((x+y)^2 == x^2+y^2)                   # True
print(polynomial("5/3", ring=k) == 1)       # True
S = ring("u", "v", coeffs=k)
phi = hom(R, S, images=(v, u))
print(phi(x^3+y^2) == v^3+u^2)             # True
```

Arithmetic reduces coefficients in the field, including during powers and
substitution. Division requires a nonzero constant in the field. Literals,
coefficients and exponents can exceed machine-word size. The same field and
coordinate names reuse the session ring unless `fresh=True` requests an
independent parent. Use `hom` to transport between independent rings over the
same prime field. The default coefficient field of `ring` and `coordinates`
is `QQ`.

Prime-field rings support polynomial arithmetic, maps, factor multiplicity and
[embedded and intrinsic resolution of reduced hypersurfaces](../thematic/prime-resolution.md).
The ideal and quotient-ring algorithms documented over `QQ` require
characteristic zero.

## Finite extension fields and their polynomial rings

`GF(q)` returns a live coefficient field of order $q=p^n$. For $n>1$
Atlas chooses a monic irreducible polynomial $m$ of degree $n$ over
$\mathbf F_p$. The field is $K=\mathbf F_p[a]/(m)$, and `K.generator` is the
class of $a$. Its parent is `K`. For example, the element $a$ below satisfies
$a^2=a+1$, so it lies outside the prime subfield.

```atlas
K = GF(4)
a = K.generator
print(K.characteristic, K.degree, K.order)     # 2 2 4
print(K.modulus, K.coordinates)               # (1, 1, 1) ()
print(a.parent == K, a^2 == a+1, 1/a == a+1) # True True True
R = ring("x", "y", coeffs=K)
f = y^2 + a*x^3
print(R.coeffs == K, R.coordinates == (x,y), f.parent == R)  # True True True
S = ring("u", "v", coeffs=K)
phi = hom(R, S, images=(u,v))
print(phi(f) == v^2+a*u^3)                    # True
```

| Field member | Meaning |
| --- | --- |
| `.characteristic`, `.degree`, `.order` | $p$, the extension degree $n$, and $q$ |
| `.generator` | The chosen algebra generator in $K$ |
| `.modulus` | Coefficients of $m$ in ascending powers, starting with the constant term |
| `.coordinates` | The empty tuple owned by $K$. A polynomial ring over $K$ owns its geometric coordinates. |

For a particular presentation use, for example,
`L = GF(9, name="b", modulus=[1,0,1])`. Then `L.generator^2 == 2` because
$b^2+1=0$ in characteristic three. Atlas checks the field order, degree,
monicity and irreducibility. Formulas passed as strings use the generator
name from the presentation, for example `polynomial("x/b", ring=R)` when
`R` is a polynomial ring over `L`. Choose coordinate names distinct from
the coefficient generator.

Repeating a presentation returns the same live coefficient field. Different
generator names or defining polynomials give separate presentations.
A map between polynomial rings over the same presentation fixes every
coefficient. Repeating an ordinary polynomial-ring declaration reuses the
parent in that session. Pass `fresh=True` to create an independent ring.

Resolution records store the complete presentation. Loading a record
rebuilds the source and chart rings over that field and checks the chart
identities there. [Resolve and replay a cusp over GF(4)](../thematic/prime-resolution.md#resolve-and-replay-a-cusp-over-gf4)

## The domain of an ideal calculation

An ideal `I` in a polynomial ring carries its generators and its live parent `R`. Over `QQ` and
finite fields, `resolve(I)` certifies the entire affine scheme with coordinate
ring $R/I$. A point or prime ideal specifies a different domain. Over `QQ`,
`localize(I,P)` computes the extension at the prime `P` and its contraction.
Over both coefficient fields, `localized_ring(P)` gives the local ring and `.map` gives its canonical map. Passing `modulo=I` gives the stalk of the variety. The localization map determines which elements become units. The same
distinction applies over an extension field and includes closed points whose
residue fields extend the coefficient field.
[Global affine schemes and local germs](../thematic/prime-resolution.md#the-geometric-scope-over-qq-and-finite-fields)

For `L = localized_ring(P)`, `L.map(I)` extends the ideal to $R_P$.
Ideals generated by elements of `L` retain that parent, so `resolve(J)`
automatically works at its prime. [Ideals in local rings](../thematic/prime-resolution.md#ideals-in-local-rings)

```atlas
R = ring("x", "y", "z", coeffs=QQ)
I = ideal(z, x*(y-1))
P = ideal(x, y, z)
print(membership(x, I).value)                        # False
print(membership(x, localize(I, P).contraction).value)  # True
```
