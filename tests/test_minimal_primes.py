"""The minimal primes of the decomposition kernel (affine op "minimal_primes").

The smooth-centre lane asks only for the prime components of a centre, so
the kernel skips the primary components and splits V(I) by the factors of an
eliminant. The references here are the primes of "primary_decomposition",
reduced to the minimal ones in Python, and components known by construction.
"""
import time
import unittest

from engine import native_polynomial as npoly
from engine.groebner import groebner
from engine.native_library import affine_request
from engine.polynomial import parse_expression

NAMES = ("x", "y", "z")
SYMBOLS = tuple(map(npoly.Symbol, NAMES))


def rows(texts):
    return [npoly.row(SYMBOLS, npoly.from_terms(SYMBOLS, parse_expression(t, list(NAMES)))) for t in texts]


def primes(op, texts):
    """The primes of the reply, each as a reduced grevlex basis of polynomials."""
    reply = iter(affine_request([op, " ".join(NAMES), "grevlex", *rows(texts)], 30))
    found = []
    for _ in range(int(next(reply))):
        primary, prime = map(int, next(reply).split())
        for _ in range(primary):
            next(reply)
        gens = [npoly.from_terms(SYMBOLS, npoly.sparse_row(next(reply))) for _ in range(prime)]
        found.append(gens)
    return found


def key(gens):
    return frozenset(str(g) for g in groebner(list(gens), SYMBOLS).exprs)


def contained(small, large):
    basis = groebner(list(large), SYMBOLS)
    return all(not basis.reduce(g)[1] for g in small)


def minimal(found):
    return {key(p) for p in found if not any(q is not p and key(q) != key(p) and contained(q, p) for q in found)}


class MinimalPrimes(unittest.TestCase):
    def test_minimal_among_the_associated_primes(self):
        for ideal in (["x^2", "x*y"], ["x*z", "y*z"], ["x*(x-1)", "x*y", "x*(z-2)"],
                      ["(y-x^2)*(y-x^3)", "z"], ["x*y*z", "x^2*(y-1)"]):
            with self.subTest(ideal=ideal):
                expected = minimal(primes("primary_decomposition", ideal))
                self.assertEqual({key(p) for p in primes("minimal_primes", ideal)}, expected)
                self.assertEqual(len(primes("minimal_primes", ideal)), len(expected))

    def test_embedded_prime_is_left_out(self):
        self.assertEqual([key(p) for p in primes("minimal_primes", ["x^2", "x*y"])], [key(rows_of("x"))])

    def test_curves_whose_projections_factor(self):
        # Two plane curves meet at (0,0) and (1,1): the split by the factors
        # of the eliminant must not report those points.
        found = {key(p) for p in primes("minimal_primes", ["(y-x^2)*(y-x^3)", "z"])}
        self.assertEqual(found, {key(rows_of("y-x^2", "z")), key(rows_of("y-x^3", "z"))})

    def test_components_of_a_product_of_curve_ideals(self):
        # Space curves with small coefficients whose union has a far larger
        # basis. The product of their ideals is not radical.
        curves = [("y-x^2-1", "z-x"), ("y-2*x^3+3", "z+x^2"), ("y+5*x", "z-7*x^2+2"), ("x-4", "y*z-1")]
        product = [""]
        for curve in curves:
            product = [f"({a})*({b})" if a else f"({b})" for a in product for b in curve]
        start = time.perf_counter()
        found = primes("minimal_primes", product)
        self.assertLess(time.perf_counter() - start, 10)
        self.assertEqual({key(p) for p in found}, {key(rows_of(*curve)) for curve in curves})


def rows_of(*texts):
    return [npoly.from_terms(SYMBOLS, parse_expression(t, list(NAMES))) for t in texts]


if __name__ == "__main__":
    unittest.main()
