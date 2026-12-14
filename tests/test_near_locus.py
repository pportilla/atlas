"""The locus of maximal order near the working set, and the steps of the blowups that depend on it.

The rule of maximal order keeps the components of the locus through the
points over the fibre where the strict transform is singular, which all lie
in the working set. native/centre_maximum.cpp therefore describes the locus
near that set by exact certificates (a monomial times a unit among the
generators, an initial form that confines the locus to a coordinate
subspace, the lifting of a smooth curve germ), and takes the basis in the
whole chart only when none applies. A locus made of curve germs comes with
its prime components, which the rule of maximal order does not compute again. The reference here is the step-by-step
route of engine/centres.py, which always takes that basis: the two must have
the same components through the working set.

The same file decides whether a curve of singular points passes through
given points, and native/canonical_blowup.cpp blows up the parts of a centre
one by one when that is simpler and keeps the relation of a graph chart
whose elimination would swell the chart. On such a chart the divisors
present in each chart of a blowup are those of the step-by-step route, and
the failures of normal crossings over a fibre do not depend on the powers
in which its equations are written (native/ideal.cpp).
"""
from dataclasses import replace
import time
import unittest
from unittest.mock import patch

from engine import centres, local_blowups as lb
from engine import native_polynomial as npoly
from engine.blowup_ideal import radical_subset
from engine.groebner import groebner
from engine.native_library import _kernel, affine_request
from engine.polynomial import parse_expression

NAMES = ("x", "y", "z")
SYMBOLS = tuple(map(npoly.Symbol, NAMES))


def poly(text, symbols=SYMBOLS):
    return npoly.from_terms(symbols, parse_expression(text, [v.name for v in symbols]))


def ideal(texts, symbols=SYMBOLS):
    return tuple(poly(text, symbols) for text in texts)


def primes_through(gens, point):
    """The minimal primes of the ideal that vanish at the point, as reduced grevlex bases."""
    reply = iter(affine_request(["minimal_primes", " ".join(NAMES), "grevlex",
                                 *(npoly.row(SYMBOLS, g) for g in gens)], 30))
    found = set()
    for _ in range(int(next(reply))):
        primary, prime = map(int, next(reply).split())
        for _ in range(primary):
            next(reply)
        basis = [npoly.from_terms(SYMBOLS, npoly.sparse_row(next(reply))) for _ in range(prime)]
        at = dict(zip(SYMBOLS, point))
        if all(not g.xreplace(at) for g in basis):
            found.add(frozenset(str(g) for g in groebner(basis, SYMBOLS).exprs))
    return found


def basis_of(gens):
    """The reduced grevlex basis of an ideal, as strings."""
    return [str(g) for g in groebner(list(gens), SYMBOLS).exprs]


# A factor whose singular points are the line x = 5, y = 3.
FAR_LINE = "((x-5)^2+(y-3)^2)"


def order_locus(route, equation, point):
    working = [tuple(v - a for v, a in zip(SYMBOLS, point))]
    return route(SYMBOLS, (), 3, (poly(equation),), [], working, {}, [], order_only=True)


# Equation, working point, and the components of the locus of order two through it.
CASES = (
    ("x^2+y^2*z^2", (0, 0, 0), [["x", "y"], ["x", "z"]]),              # monomial generators
    ("x^2-y^2*z", (0, 0, 0), [["x", "y"]]),                            # Whitney umbrella
    ("(z-y^2)^2-x^3", (0, 0, 0), [["x", "z-y^2"]]),                    # cuspidal edge along a parabola
    ("(x+z^2)^2-(y+z^3)^3", (0, 0, 0), [["x+z^2", "y+z^3"]]),          # the same after a change of coordinates
    ("(y-x^2-x^3)^2+(z-x^4)^2", (0, 0, 0), [["y-x^2-x^3", "z-x^4"]]),  # a smooth curve germ found by lifting
    ("x^2-y^2*(y-1)^2*z", (0, 1, 0), [["x", "y-1"]]),                  # a point off the origin
    ("x^2+y^2+z^2", (0, 0, 0), [["x", "y", "z"]]),                     # an isolated point
    ("(x+y*z)^2+y^4+z^4", (0, 0, 0), [["x", "y", "z"]]),               # rank-one isolated double point
    ("(x+y*z)^2+(y^2-z^3)^2", (0, 0, 0), [["x+y*z", "y^2-z^3"]]),      # a cuspidal singular locus
)


# A chart of the Newton modification of the surface of degree 18
#   (Z - Y^3)^6 + ... + X^8 = 0
# that a user sent: the strict transform, as a row of coefficients and
# exponents of u1, u2, u3, and the points over the fibre where normal
# crossings fail, which lie on the divisors u1 = 0 (E3) and u3 = 0 (E2).
CHART_OF_DEGREE_18 = (
    "1 12 18 12;-6 10 15 10;4 10 15 9;-18 9 13 8;15 8 12 8;6 8 12 6;12 8 11 7;-72 7 10 6;-36 7 10 5;-2 7 "
    "9 6;-20 6 9 6;-24 6 9 5;18 6 9 4;4 6 9 3;108 6 8 5;105 6 8 4;180 5 7 4;72 5 7 3;-18 5 7 2;-30 5 6 "
    "4;-112 5 6 3;15 4 6 4;32 4 6 3;42 4 6 2;12 4 6 1;1 4 6 0;-60 4 5 3;-162 4 5 2;12 4 5 1;54 4 4 2;-72 "
    "3 4 2;-36 3 4 1;-18 3 4 0;-30 3 3 2;96 3 3 1;-2 3 3 0;-12 3 2 1;-6 2 3 2;-12 2 3 1;-2 2 3 0;-60 2 2 "
    "1;57 2 2 0;-18 2 1 0;1 2 0 0;-18 1 1 0;-2 1 0 0;1 0 0 0"
)
CHART_POINTS = (
    "1 0 3 0;17/9 0 2 0;-29/9 0 1 0;1/3 0 0 0",
    "1 2 0 0;-26/27 1 0 0;273 0 2 0;546 0 1 0;-22114/27 0 0 0",
    "1 1 1 0;3 1 0 0;-63/2 0 2 0;-64 0 1 0;183/2 0 0 0",
    "1 0 0 1",
)


@unittest.skipIf(_kernel() is None, "Build the native kernel with make.")
class LocusNearTheWorkingSet(unittest.TestCase):
    def test_isolated_fibre_and_order_one_survive_a_declined_maximum(self):
        x, y, z = SYMBOLS
        # A second isolated singularity at (1,0,0) belongs to this affine
        # chart. Only the singular locus may be restricted to the fibre.
        for equation, locus in ((x**2*(x-1)**2 + y**2 + z**2, SYMBOLS), (z + x*y, (z + x*y,))):
            args = (SYMBOLS, (), 3, (equation,), [("E", (x+y,))], [SYMBOLS], {}, [])
            packed = centres.maximum(*args, order_only=True, isolated_fibre=SYMBOLS)
            with patch.object(centres, "_native_maximum", return_value=centres._DECLINED), \
                    patch.object(centres, "_principal", side_effect=AssertionError("unused boundary")):
                wide = centres.maximum(*args, order_only=True, isolated_fibre=SYMBOLS)
            self.assertEqual(packed[:2], wide[:2])
            self.assertEqual(basis_of(packed[2]), basis_of(locus))
            self.assertEqual(basis_of(wide[2]), basis_of(locus))

    def test_retained_chart_reuses_only_an_attained_maximum(self):
        x, y, z = SYMBOLS
        f = (x+y*z)**2 - (y**2-z**2)**2
        double, smooth = (x, y, z), (x-1, y-1, z)
        chart = lb.Chart(SYMBOLS, (), (("strict", 1, 1, (f,)),), (z,), (), (), ())
        rule = lb._Order(chart.components, atlas=True)
        first = rule._order_locus(chart, [double, smooth], 3, None)
        self.assertEqual(first[0], (2,))
        rule.separate = True
        kept = replace(chart, removed=(smooth,))
        self.assertIs(rule._order_locus(kept, [double, smooth], 3, None), first)
        lost = replace(chart, removed=(double,))
        self.assertEqual(rule._order_locus(lost, [double, smooth], 3, None)[0], (1,))

    def test_projected_double_curve_keeps_both_branches_and_discards_distant_components(self):
        f = f"((x+y*z)^2+(y^2-z^2)^2)*{FAR_LINE}"
        value, _, near = order_locus(centres.maximum, f, (0, 0, 0))
        self.assertEqual(value, (2,))
        expected = [ideal(["x-z^2", "y+z"]), ideal(["x+z^2", "y-z"])]
        self.assertCountEqual([basis_of(p) for p in near.components], [basis_of(p) for p in expected])
        self.assertEqual(basis_of(near), basis_of(centres._intersection(SYMBOLS, *expected)))

    def test_components_through_the_working_set_agree_with_the_whole_chart(self):
        for equation, point, components in CASES:
            with self.subTest(equation=equation):
                near = order_locus(centres.maximum, equation, point)
                whole = order_locus(centres._maximum_stepwise, equation, point)
                self.assertEqual(near[0], whole[0])
                self.assertEqual([str(entry) for entry in near[0]], ["2"])
                expected = {frozenset(str(g) for g in groebner(ideal(c), SYMBOLS).exprs) for c in components}
                self.assertEqual(primes_through(whole[2], point), expected)
                self.assertEqual(primes_through(near[2], point), expected)

    def test_a_curve_that_needs_equations_in_all_the_coordinates(self):
        # The curve A = B = 0 through the origin has degree 16 and two of its
        # three plane projections have degree above 12, so relations in two
        # coordinates at a time do not cut it out. The line x = 5, y = 3 is a
        # component far from the origin, which the locus near it leaves out.
        a, b = "x+z^4+y^2*z^2", "y+x^4+z^3"
        near = order_locus(centres.maximum, f"(({a})^2+({b})^2)*{FAR_LINE}", (0, 0, 0))
        self.assertEqual([str(entry) for entry in near[0]], ["2"])
        self.assertEqual(basis_of(near[2]), basis_of(ideal([a, b])))
        self.assertEqual([basis_of(part) for part in near[2].components], [basis_of(ideal([a, b]))])

    def test_four_curves_on_a_chart_of_a_newton_modification(self):
        # Four curves of singular points meet the fibre at rational points.
        # Two of them have plane projections of degrees 7, 9 and 10 and
        # ideals with nine generators of degrees 5 and 6. The time allowed
        # is many times what the request takes.
        symbols = tuple(map(npoly.Symbol, ("u1", "u2", "u3")))
        terms = npoly.sparse_row(CHART_OF_DEGREE_18)
        strict = npoly.from_terms(symbols, terms)
        points = tuple(npoly.from_terms(symbols, npoly.sparse_row(row)) for row in CHART_POINTS)
        divisors = [("E3", (symbols[0],)), ("E2", (symbols[2],))]
        births = ["E1", "E3", "E2", "E4", "E5", "E6", "E7", "E8"]
        value, _, locus = centres.maximum(symbols, (), 3, (strict,), divisors, [points], dict.fromkeys(births),
                                          births, time.monotonic() + 120, order_only=True)
        self.assertEqual([str(entry) for entry in value], ["2"])
        self.assertEqual(sorted(len(part) for part in locus.components), [4, 4, 9, 9])
        jets = [strict]
        for i in range(3):
            jets.append(npoly.from_terms(symbols, {(*e[:i], e[i] - 1, *e[i + 1:]): c * e[i]
                                                   for e, c in terms.items() if e[i]}))
        for part in locus.components:
            self.assertEqual(lb._dimension(symbols, part), 1)
            # The curve lies in the locus of order two, and the locus vanishes on it.
            self.assertTrue(radical_subset(symbols, jets, part))
            self.assertTrue(radical_subset(symbols, locus, part))

    def test_a_curve_of_the_working_set_is_taken_at_its_points_on_the_locus(self):
        # The working set is the curve x = 0, y = z^2, which meets the locus
        # at the origin only: the locus near the set is the curve through it.
        equation = poly(f"((y-x^2-x^3)^2+(z-x^4)^2)*{FAR_LINE}")
        near = centres.maximum(SYMBOLS, (), 3, (equation,), [], [ideal(["x", "y-z^2"])], {}, [], order_only=True)
        self.assertEqual(basis_of(near[2]), basis_of(ideal(["y-x^2-x^3", "z-x^4"])))

    def test_the_prime_components_come_with_the_locus(self):
        # Two curves, one through each working point, and a line far from both.
        first, second = ["y-x^2-x^3", "z-x^4"], ["y-3", "z-x^2"]
        equation = poly("((y-x^2-x^3)^2+(z-x^4)^2)*((y-3)^2+(z-x^2)^2)*((x-5)^2+(y-7)^2)")
        working = [ideal(["x", "y", "z"]), ideal(["x", "y-3", "z"])]
        value, _, locus = centres.maximum(SYMBOLS, (), 3, (equation,), [], working, {}, [], order_only=True)
        self.assertEqual([str(entry) for entry in value], ["2"])
        self.assertEqual([basis_of(part) for part in locus.components], [basis_of(ideal(first)), basis_of(ideal(second))])
        both = centres._intersection(SYMBOLS, ideal(first), ideal(second))
        self.assertEqual(basis_of(locus), basis_of(both))
        # The same curve through two of the points is one component.
        equation = poly(f"((y-x^2-x^3)^2+(z-x^4)^2)*{FAR_LINE}")
        working = [ideal(["x", "y", "z"]), ideal(["x-1", "y-2", "z-1"])]
        locus = centres.maximum(SYMBOLS, (), 3, (equation,), [], working, {}, [], order_only=True)[2]
        self.assertEqual([basis_of(part) for part in locus.components], [basis_of(ideal(first))])
        self.assertEqual(basis_of(locus), basis_of(ideal(first)))
        # A locus that a certificate on the whole set gives has no components listed.
        self.assertIsNone(order_locus(centres.maximum, "x^2+y^2*z^2", (0, 0, 0))[2].components)

    def test_the_grevlex_intersection_is_the_same_ideal(self):
        first, second = ideal(["y-x^2-x^3", "z-x^4"]), ideal(["x*y-z^2", "x^3-y*z+1"])
        self.assertEqual(basis_of(centres._intersection(SYMBOLS, first, second, grevlex=True)),
                         basis_of(centres._intersection(SYMBOLS, first, second)))
        self.assertEqual(basis_of(centres._intersection(SYMBOLS, first, first, grevlex=True)), basis_of(first))
        unit = (poly("1"),)
        self.assertEqual(basis_of(centres._intersection(SYMBOLS, first, unit, grevlex=True)), basis_of(first))

    def test_order_one_returns_the_equations_of_the_hypersurface(self):
        # On the graph w = x^2 of a chart with an equation the hypersurface
        # y + z*w is smooth: the locus is the hypersurface, with no basis taken.
        symbols = tuple(map(npoly.Symbol, ("x", "y", "z", "w")))
        ambient, strict = ideal(["w-x^2"], symbols), ideal(["y+z*w+z^3*w^5"], symbols)
        working = [tuple(symbols)]
        value, _, locus = centres.maximum(symbols, ambient, 3, strict, [], working, {}, [], order_only=True)
        self.assertEqual([str(entry) for entry in value], ["1"])
        self.assertTrue(radical_subset(symbols, locus, (*ambient, *strict)))
        self.assertTrue(radical_subset(symbols, (*ambient, *strict), locus))

    def test_curve_blown_up_on_a_chart_with_an_equation(self):
        # The cuspidal edge (y, w), with w = z - x^2 on the graph, has order two.
        symbols = tuple(map(npoly.Symbol, ("x", "y", "z", "w")))
        ambient, strict = ideal(["w-z+x^2"], symbols), ideal(["w^2-y^3"], symbols)
        value, _, locus = centres.maximum(symbols, ambient, 3, strict, [], [tuple(symbols)], {}, [],
                                          order_only=True)
        self.assertEqual([str(entry) for entry in value], ["2"])
        expected = ideal(["w-z+x^2", "y", "w"], symbols)
        self.assertTrue(radical_subset(symbols, locus, expected))
        self.assertTrue(radical_subset(symbols, expected, locus))
        # A non-coordinate exceptional divisor through the working point
        # leaves the maximal order and its locus unchanged.
        exceptional = [("E", ideal(["x+w"], symbols))]
        marked = centres.maximum(symbols, ambient, 3, strict, exceptional, [tuple(symbols)],
                                 {"E": None}, ["E"], order_only=True)
        self.assertEqual(marked[0], value)
        self.assertTrue(radical_subset(symbols, marked[2], expected))
        self.assertTrue(radical_subset(symbols, expected, marked[2]))


@unittest.skipIf(_kernel() is None, "Build the native kernel with make.")
class IsolatedPoints(unittest.TestCase):
    def test_a_curve_of_singular_points_through_the_points(self):
        cases = (
            ("x^2+y^2+z^2", ["x", "y", "z"], True),          # an isolated singular point
            ("x+y^2+z^3", ["x", "y", "z"], True),            # a smooth point
            ("x^2+y^2+z^2", ["x-1", "y", "z"], True),        # a point off the hypersurface
            ("x^2-y^2*z", ["x", "y", "z"], False),           # on the double line of the Whitney umbrella
            ("x^2-y^2*z", ["x", "y", "z-3"], False),
            ("x^2-y^2*(y+1)", ["x", "y", "z"], False),       # a cylinder over a nodal cubic
            ("x^2+(y^2-2)^2*z", ["x", "y^2-2", "z"], False),  # two conjugate points on conjugate lines
            ("x^2+(y^2-2)^2+z^2", ["x", "y^2-2", "z"], True),  # two conjugate isolated points
            ("x^2+y^3+z^5", ["x", "y", "z"], True),
        )
        for equation, points, isolated in cases:
            with self.subTest(equation=equation, points=points):
                self.assertIs(centres.isolated_points(SYMBOLS, poly(equation), ideal(points)), isolated)


def first_chart(equation):
    """The affine space with the hypersurface, every point of it counted."""
    return lb.Chart(SYMBOLS, (), (("strict", 1, 1, (poly(equation),)),), (), (),
                    tuple((v.name, v) for v in SYMBOLS), ())


@unittest.skipIf(_kernel() is None, "Build the native kernel with make.")
class StageOfABlowup(unittest.TestCase):
    def test_disjoint_parts_with_fewer_equations_are_blown_up_one_by_one(self):
        # Two cusp cylinders along the disjoint lines (x, y) and (x - 1, z).
        chart = first_chart("(x^2+y^3)*((x-1)^2+z^3)")
        lines = [ideal(["x", "y"]), ideal(["x-1", "z"])]
        union = ideal(["x*(x-1)", "x*z", "y*(x-1)", "y*z"])
        whole = lb._blown_up([chart], [union], "B1", 1, 3, 1, None, True)
        split = lb._blown_up([chart], [union], "B1", 1, 3, 1, None, True, offered=[lines])
        # One by one, the centres are coordinate lines after a translation:
        # two charts of affine space over each, with no equation.
        over = [c for c in split if c.history]
        self.assertEqual(len(over), 4)
        self.assertTrue(all(len(c.variables) == 3 and not c.ambient for c in over))
        self.assertTrue(any(len(c.variables) > 3 or c.ambient for c in whole if c.history))
        for charts in (whole, split):
            self.assertEqual({(str(n), str(nu)) for c in charts for name, n, nu, _ in c.components if name == "B1"},
                             {("2", "2")})

    def test_components_that_come_with_the_locus_are_not_computed_again(self):
        first, second = ideal(["y-x^2-x^3", "z-x^4"]), ideal(["y-3", "z-x^2"])
        chart = lb.Chart(SYMBOLS, (), (("strict", 1, 1, (poly("x"),)),), ideal(["x"]), (),
                         tuple((v.name, v) for v in SYMBOLS), ())
        locus = centres.Locus(lb.ideal_basis(SYMBOLS, centres._intersection(SYMBOLS, first, second)))
        locus.components = (first, second)
        radical = lb._radical

        def forbidden(*arguments, **options):
            raise AssertionError("the radical of a locus with known components was asked for")

        own = {}
        lb._radical = forbidden
        try:
            centres_found = lb._Order._owned_parts([chart], {0: locus}, None, own)
        finally:
            lb._radical = radical
        self.assertEqual([basis_of(part) for part in own[0]], [basis_of(first), basis_of(second)])
        self.assertEqual(basis_of(centres_found[0]), basis_of(locus))
        # Without them the decomposition gives the same components.
        plain, again = tuple(locus), {}
        self.assertEqual(basis_of(lb._Order._owned_parts([chart], {0: plain}, None, again)[0]), basis_of(locus))
        self.assertEqual(sorted(map(basis_of, again[0])), sorted([basis_of(first), basis_of(second)]))

    def test_parts_that_are_not_simpler_leave_the_centre_whole(self):
        chart = first_chart("x^2+y^3")
        line = ideal(["x", "y"])
        whole = lb._blown_up([chart], [line], "B1", 1, 3, 1, None, True)
        offered = lb._blown_up([chart], [line], "B1", 1, 3, 1, None, True, offered=[[line]])
        self.assertEqual(offered, whole)
        # Two lines through the origin: they meet, so their union is blown up as it was.
        crossing = first_chart("x^2+y^2*z^2")
        union = ideal(["x", "y*z"])
        parts = [ideal(["x", "y"]), ideal(["x", "z"])]
        self.assertEqual(lb._blown_up([crossing], [union], "B1", 1, 3, 1, None, True, offered=[parts]),
                         lb._blown_up([crossing], [union], "B1", 1, 3, 1, None, True))

    def test_centre_with_one_equation_more_than_its_codimension_is_blown_up_whole(self):
        # Two parallel lines, written with three equations: the charts of the
        # whole centre keep one relation at most, and there are fewer of them.
        chart = first_chart("x^2+y^3*(y-1)^3")
        union = ideal(["x", "y*(y-1)", "x*y"])
        parts = [ideal(["x", "y"]), ideal(["x", "y-1"])]
        whole = lb._blown_up([chart], [union], "B1", 1, 3, 1, None, True)
        self.assertEqual(lb._blown_up([chart], [union], "B1", 1, 3, 1, None, True, offered=[parts]), whole)
        # Required parts are still blown up one by one.
        required = lb._blown_up([chart], [union], "B1", 1, 3, 1, None, True, parts=[parts])
        self.assertNotEqual(required, whole)
        self.assertTrue(all(len(c.variables) == 3 and not c.ambient for c in required if c.history))

    def test_stage_on_a_graph_chart_agrees_with_the_step_by_step_route(self):
        # The chart is the graph of w = (y^2 + z^3 + 1)/x off x = 0. Whether
        # E1 is present in a chart of the blowup is decided on lines of the
        # graph in the kernel, and by an empty locus step by step.
        symbols = tuple(map(npoly.Symbol, ("x", "y", "z", "w")))
        chart = lb.Chart(symbols, ideal(["x*w-y^2-z^3-1"], symbols),
                         (("strict", 1, 1, ideal(["z^2-y^3+w^2*y^2"], symbols)), ("E1", 2, 3, ideal(["y"], symbols))),
                         ideal(["y", "z"], symbols), (), tuple((v.name, v) for v in symbols), ())
        centre = ideal(["y", "z"], symbols)
        native = lb._blown_up([chart], [centre], "B1", 1, 3, 1, None, True)
        self.assertEqual(native, lb._blown_up_stepwise([chart], [centre], "B1", 1, 3, 1, None, True))
        self.assertEqual([sorted(name for name, *_ in c.components) for c in native],
                         [["B1", "strict"], ["B1", "E1", "strict"], ["E1", "strict"]])

    def test_graph_relation_is_kept_when_its_elimination_would_swell_the_chart(self):
        # The centre is the curve g = 0 of the plane y = 0. On the chart where
        # g generates it the relation y = g*r solves y, and y^12 would become
        # the twelfth power of a polynomial with eight terms.
        g = "1+x+z+x*z+x^2+z^2+x^3+z^3"
        chart = first_chart(f"({g})^2+y^2+y^14")
        after = lb._blown_up([chart], [ideal(["y", g])], "B1", 1, 3, 1, None, True)
        over = [c for c in after if c.history]
        self.assertEqual(len(over), 2)
        for child in over:
            self.assertEqual((len(child.variables), len(child.ambient)), (4, 1))
            strict, = (i for name, _, _, i in child.components if name == "strict")
            self.assertLess(sum(len(npoly.sparse_row(npoly.row(child.variables, f))) for f in strict), 40)
        # With a low power the chart is affine space again, as before.
        low = lb._blown_up([first_chart(f"({g})^2+y^2+y^3")], [ideal(["y", g])], "B1", 1, 3, 1, None, True)
        self.assertTrue(any(len(c.variables) == 3 and not c.ambient for c in low if c.history))


@unittest.skipIf(_kernel() is None, "Build the native kernel with make.")
class CrossingsOverTheFibre(unittest.TestCase):
    def test_powers_in_the_equations_of_the_fibre_do_not_change_the_failures(self):
        # After many blowups the fibre is written with monomials of high
        # degree. Its points are those of the reduced monomials.
        components = (("strict", 1, 1, ideal(["z^2-x^3-y^2*x^2"])), ("E1", 2, 3, ideal(["x"])),
                      ("E2", 3, 4, ideal(["y"])))

        def failures(fibre):
            chart = lb.Chart(SYMBOLS, (), components, ideal(fibre), (), tuple((v.name, v) for v in SYMBOLS), ())
            return lb._own_failures(chart, 3, {})

        reduced = failures(["x*y"])
        self.assertTrue(reduced[0])
        self.assertEqual(failures(["x^40*y^31"]), reduced)
        self.assertEqual(failures(["x^40*y^31", "x^7*y^90"]), reduced)
        # A different fibre has other failures.
        self.assertNotEqual(failures(["x^40", "z-1"]), reduced)


if __name__ == "__main__":
    unittest.main()
