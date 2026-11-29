"""Saturation of zero-dimensional ideals through the multiplication map (native/finite_saturation.cpp).

The references are independent: the ideal of finitely many (possibly fat)
rational points and the ideal of the points where u does not vanish are
built here by the Buchberger-Moeller algorithm over exact fractions. The
saturation I : u^infinity removes exactly the primary components at points
where u vanishes, so it is the second ideal.
"""
import ctypes
import random
import unittest
from fractions import Fraction
from itertools import product
from math import comb

from engine.native_library import _kernel, ideal_request


def grevlex_key(e):
    return (sum(e), tuple(-v for v in reversed(e)))


def lex_key(e):
    return tuple(e)


def taylor(point, a):
    """The functional f -> coefficient of y^a in f(point + y), on one monomial."""
    def value(e):
        out = Fraction(1)
        for ei, ai, pi in zip(e, a, point):
            if ei < ai:
                return Fraction(0)
            out *= comb(ei, ai) * Fraction(pi) ** (ei - ai)
        return out
    return value


def fat_point(point, exponents):
    """Functionals of a point whose local standard monomials are `exponents` (a down-closed set)."""
    return [taylor(point, a) for a in exponents]


def ball(n, r):
    return [a for a in product(range(r), repeat=n) if sum(a) < r]


def vanishing_basis(functionals, n, key):
    """The reduced Groebner basis of {f : L(f) = 0 for every L}, monic, largest head first.

    Buchberger-Moeller: monomials in increasing order, each reduced against the
    evaluation vectors of the standard monomials found so far."""
    echelon, leads, basis, seen = [], [], [], set()
    queue = [tuple([0] * n)]
    while queue:
        queue.sort(key=key)
        m = queue.pop(0)
        if any(all(l <= v for l, v in zip(lead, m)) for lead in leads):
            continue
        vector = [L(m) for L in functionals]
        combination = {m: Fraction(1)}
        for pivot, row, poly in echelon:
            c = vector[pivot]
            if c:
                vector = [a - c * b for a, b in zip(vector, row)]
                for e, q in poly.items():
                    combination[e] = combination.get(e, 0) - c * q
        if not any(vector):
            leads.append(m)
            basis.append({e: q for e, q in combination.items() if q})
            continue
        pivot = next(i for i, v in enumerate(vector) if v)
        scale = vector[pivot]
        echelon.append((pivot, [v / scale for v in vector], {e: q / scale for e, q in combination.items()}))
        for j in range(n):
            t = tuple(v + (i == j) for i, v in enumerate(m))
            if t not in seen:
                seen.add(t)
                queue.append(t)
    basis.sort(key=lambda f: key(max(f, key=key)), reverse=True)
    return basis


def row(poly):
    """A polynomial dict in the kernel's rows format."""
    return ";".join(f"{q.numerator}/{q.denominator} " + " ".join(map(str, e)) for e, q in poly.items() if q) or "0"


def parse(text, n):
    poly = {}
    for term in text.split(";"):
        parts = term.split()
        poly[tuple(map(int, parts[1:]))] = Fraction(parts[0])
    return poly


def monic(poly, key):
    lead = poly[max(poly, key=key)]
    return {e: q / lead for e, q in poly.items()}


def multiply(f, g):
    out = {}
    for a, p in f.items():
        for b, q in g.items():
            e = tuple(x + y for x, y in zip(a, b))
            out[e] = out.get(e, 0) + p * q
    return {e: q for e, q in out.items() if q}


def _monomial(e, point):
    out = Fraction(1)
    for ei, pi in zip(e, point):
        out *= Fraction(pi) ** ei
    return out


def linear(point, rng, n):
    """A linear form vanishing at the point."""
    coefficients = [Fraction(rng.randint(-5, 5) or 1) for _ in range(n)]
    poly = {tuple(int(i == j) for i in range(n)): c for j, c in enumerate(coefficients)}
    constant = -sum(c * Fraction(p) for c, p in zip(coefficients, point))
    if constant:
        poly[tuple([0] * n)] = constant
    return poly


def mixed(basis, rng, n):
    """Other generators of the same ideal: a unimodular triangular change."""
    out = []
    for i, g in enumerate(basis):
        h = dict(g)
        for j in range(i):
            if rng.random() < 0.5:
                shift = tuple(rng.randint(0, 1) for _ in range(n))
                c = Fraction(rng.randint(-3, 3))
                for e, q in basis[j].items():
                    t = tuple(a + b for a, b in zip(e, shift))
                    h[t] = h.get(t, 0) + c * q
        out.append({e: q for e, q in h.items() if q})
    rng.shuffle(out)
    return out


@unittest.skipUnless(_kernel() and hasattr(_kernel(), "atlas_finite_saturation_last"),
                     "the native kernel is not in use")
class FiniteSaturationTests(unittest.TestCase):
    def setUp(self):
        self.library = _kernel()
        self.library.atlas_finite_saturation_last.restype = ctypes.c_int
        self.library.atlas_finite_saturation_last.argtypes = [ctypes.POINTER(ctypes.c_long),
                                                               ctypes.POINTER(ctypes.c_double)]
        self.library.atlas_finite_saturation_reset.restype = None

    def last(self):
        counts = (ctypes.c_long * 5)()
        seconds = (ctypes.c_double * 4)()
        outcome = self.library.atlas_finite_saturation_last(counts, seconds)
        return outcome, list(counts)

    def saturate(self, n, generators, u, operation="saturate_grevlex"):
        self.library.atlas_finite_saturation_reset()
        rows = [row(g) for g in generators] + [row(u)]
        answer = ideal_request(f"{operation} {n} {len(generators)}", rows)
        return [parse(line, n) for line in answer], self.last()

    def assert_basis(self, actual, expected, key):
        self.assertEqual([monic(f, key) for f in actual], [monic(f, key) for f in expected])

    def scheme(self, rng, n, kept, removed, wide=False):
        """Fat points where u will not vanish, fat points where it will, and u."""
        def point():
            if wide:
                return tuple(Fraction(rng.randint(-2**70, 2**70), rng.randint(1, 3**30)) for _ in range(n))
            return tuple(Fraction(rng.randint(-6, 6), rng.randint(1, 3)) for _ in range(n))
        def structure():
            r = rng.choice((1, 1, 2, 3))
            return ball(n, r)
        while True:
            keep = [(point(), structure()) for _ in range(kept)]
            drop = [(point(), structure()) for _ in range(removed)]
            points = [p for p, _ in keep + drop]
            if len(set(points)) != len(points):
                continue
            u = {tuple([0] * n): Fraction(1)}
            for p, _ in drop:
                u = multiply(u, linear(p, rng, n))
            if removed == 0:
                u = linear(point(), rng, n)
            if all(sum(q * _monomial(e, p) for e, q in u.items()) != 0 for p, _ in keep):
                return keep, drop, u

    def test_random_schemes_against_buchberger_moeller(self):
        rng = random.Random(20261129)
        for trial in range(14):
            n = 2 if trial % 2 == 0 else 3
            kept, removed = rng.randint(1, 4), rng.randint(1, 3)
            keep, drop, u = self.scheme(rng, n, kept, removed, wide=trial in (5, 6))
            functionals = [L for p, a in keep + drop for L in fat_point(p, a)]
            whole = vanishing_basis(functionals, n, grevlex_key)
            expected = vanishing_basis([L for p, a in keep for L in fat_point(p, a)], n, grevlex_key)
            generators = mixed(whole, rng, n)
            if len(generators) < n:
                generators.append(multiply(whole[0], {tuple([1] * n): Fraction(1)}))
            with self.subTest(trial=trial, n=n, points=len(keep) + len(drop)):
                actual, (outcome, counts) = self.saturate(n, generators, u)
                self.assert_basis(actual, expected, grevlex_key)
                self.assertEqual(outcome, 3)
                self.assertEqual(counts[0], len(functionals))
                self.assertEqual(counts[1], sum(len(a) for _, a in drop))
                lexicographic, _ = self.saturate(n, generators, u, "saturate")
                self.assert_basis(lexicographic, vanishing_basis(
                    [L for p, a in keep for L in fat_point(p, a)], n, lex_key), lex_key)

    def test_units_and_nilpotents(self):
        rng = random.Random(7)
        keep, drop, u = self.scheme(rng, 3, 3, 0)
        functionals = [L for p, a in keep for L in fat_point(p, a)]
        whole = vanishing_basis(functionals, 3, grevlex_key)
        actual, (outcome, _) = self.saturate(3, whole, u)
        self.assert_basis(actual, whole, grevlex_key)
        self.assertEqual(outcome, 2)
        # u vanishes at every point, to the order of a fat point: the unit ideal.
        u = {(0, 0, 0): Fraction(1)}
        for p, _ in keep:
            u = multiply(u, linear(p, rng, 3))
        actual, (outcome, _) = self.saturate(3, whole, u)
        self.assertEqual([monic(f, grevlex_key) for f in actual], [{(0, 0, 0): Fraction(1)}])
        self.assertEqual(outcome, 5)

    def test_positive_dimension_falls_back(self):
        # (x^2*y, x*y^2, x*y*z) : x^infinity = (y): not zero-dimensional.
        x2y, xy2, xyz = ({(2, 1, 0): Fraction(1)}, {(1, 2, 0): Fraction(1)}, {(1, 1, 1): Fraction(1)})
        actual, (outcome, _) = self.saturate(3, [x2y, xy2, xyz], {(1, 0, 0): Fraction(1)})
        self.assert_basis(actual, [{(0, 1, 0): Fraction(1)}], grevlex_key)
        self.assertEqual(outcome, 1)

    def test_public_saturation_operation(self):
        from engine.algebra import dispatch
        from engine.polynomial import parse_expression
        variables = ["x", "y"]
        for order in ("grevlex", "lex"):
            with self.subTest(order=order):
                record = dispatch({"operation": "saturation", "compute": "cpu",
                                   "ring": {"field": "QQ", "variables": variables, "order": order},
                                   "operands": {"ideal": ["x^2-x", "y^2-y", "x*y-y"], "polynomial": "3*x"}})
                self.assertEqual(record["status"], "ok", record)
                stages = [s["operation"] for s in record["execution"]["stages"]]
                self.assertIn("finite_saturation", stages)
                self.assertNotIn("adjoin_inverse", stages)
                generators = {frozenset(parse_expression(f, variables, _reference=True).items())
                              for f in record["result"]["generators"]}
                expected = {frozenset(parse_expression(f, variables, _reference=True).items())
                            for f in ("x-1", "y^2-y")}
                self.assertEqual(generators, expected)

    def test_python_entry_point(self):
        from engine import kernel, native_polynomial as np
        x, y = np.symbols("x y")
        # The points (0,0), (1,0) and (1,1); x vanishes only at the first.
        ideal = ((x - 1) * x, (y - 1) * y, x * y - y)
        self.library.atlas_finite_saturation_reset()
        saturated = kernel.saturate_grevlex((x, y), ideal, x)
        self.assertEqual(set(saturated), {x - 1, y**2 - y})
        self.assertEqual(self.last()[0], 3)


if __name__ == "__main__":
    unittest.main()
