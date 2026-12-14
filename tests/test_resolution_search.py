import unittest
from itertools import islice
from unittest.mock import patch

import sympy as s

from engine.blowup_ideal import blowup_charts, verify_snc
from engine.general_resolution import verify_candidate
from engine.resolution_search import (_code_trials, _first_code, decode_candidate,
                                      priority_candidates, scheduled_candidates)


def natural(n):
    binary = bin(n+1)[2:]
    return "0"*(len(binary)-1) + binary


def integer(n):
    return natural(2*n-1 if n > 0 else -2*n)


def sequence(items, minimum=0):
    return natural(len(items)-minimum) + "".join(items)


def term(n, exponents, basis=None):
    return integer(n) + ("" if basis is None else natural(basis)) + "".join(map(natural, exponents))


def as_code(bits):
    return int("1"+bits, 2)-1


class SearchTests(unittest.TestCase):
    def test_decoded_field_certificate_verifies_both_boundaries_and_original_orders(self):
        from engine.general_resolution import _attempt
        from engine.native_polynomial import symbols
        x,y = symbols("x y")
        # Blow up (x,y) over Q(i). The ambient divisor is a line, and its
        # intersection with the strict transform consists of two points.
        field = natural(1)+integer(1)+integer(0)+natural(0)
        axes = [(1,0), (0,1)]
        center = sequence([sequence([term(1,e)],1) for e in axes],1)
        boundary = sequence([sequence([sequence([term(1,(*e,0,0),0)],1) for e in axes],1)])
        code = as_code(field+center+boundary)
        candidate = decode_candidate((x,y),code)
        for mode, power, count in (("intrinsic", 1, 2), ("embedded", 3, 1)):
            with self.subTest(mode=mode):
                requested = dict(polynomial=f"(x^2+y^2)^{power}", repeated=power>1, integrals=True)
                state, answer = _attempt((x,y), x*x+y*y, candidate, mode, 1, 15, output_input=requested)
                self.assertEqual(state, "certified")
                atlas, output = answer["certified"]
                self.assertEqual(len(output["dual_complex"]["vertices"]), count)
                self.assertEqual(len(atlas), 2)
                for chart in atlas:
                    orders = {row["id"]: row["multiplicity"] for row in chart["components"]}
                    self.assertEqual(orders["E1"], 2*power)
                    self.assertEqual(orders["strict"], power)

    def test_discovery_advances_with_no_priority_guesses(self):
        x,y = s.symbols("x y")
        with patch("engine.resolution_search.priority_candidates", side_effect=ArithmeticError("shortcut")):
            schedule = scheduled_candidates((x,y), x*y)
            first = list(islice(schedule, 8))
        self.assertEqual(first[0][0].source, f"integer code {_first_code((x,y)):#x}")
        self.assertGreater(len({c.source for c,_ in first}), 1)
        self.assertTrue(any(c.source == first[0][0].source and b > 1 for c,b in first))

    def test_early_center_resolves_whitney_umbrella(self):
        vars = x,y,z = s.symbols("x y z")
        f = x*x-y*y*z
        candidate = next(c for c in priority_candidates(vars,f) if c.center == (x,y))
        charts = blowup_charts(vars, (), (f,), candidate.center)
        self.assertTrue(all(verify_snc(c.variables,c.ambient,c.strict,c.exceptional,3)["ok"] for c in charts))

    def test_nonlinear_singular_locus(self):
        vars = x,y,z = s.symbols("x y z")
        f=(y-x*x)**2-z**3
        centers=[set(c.center) for c in priority_candidates(vars,f)]
        self.assertIn({x*x-y,z}, centers)

    def test_tacnode_requires_the_two_blowup_candidate(self):
        x,y = s.symbols("x y")
        f = y**2-x**4
        seq = list(priority_candidates((x,y),f))
        two = seq[-1]
        self.assertEqual(two.center, (x**3,x*y,y**2))
        self.assertTrue(all(verify_candidate((x,y),f,c,"embedded") is None for c in seq[:-1]))
        result = verify_candidate((x,y),f,two,"embedded")
        self.assertEqual(len(result["charts"]),3)
        dual = result["dual_complex"]
        self.assertEqual((len(dual["vertices"]),len(dual["cells"])),(2,1))
        # The repeated direction is only a hypothesis; two centers may
        # still leave a nontransverse intersection on a higher-order germ.
        self.assertIsNone(verify_candidate((x,y),y**2-x**5,two,"embedded"))

    def test_repeated_rational_section_over_coordinate_center(self):
        x,y,z = s.symbols("x y z")
        h = y-3*x/2
        f = 4*h**2-(1+z)*x**4
        two, = (c for c in priority_candidates((x,y,z),f) if len(c.boundary)==2)
        self.assertEqual(two.center,(x**3,x*h,h**2))
        result = verify_candidate((x,y,z),f,two,"embedded")
        self.assertEqual(result["certificate"]["center_source"],two.source)
        self.assertEqual(len(result["dual_complex"]["vertices"]),2)

    def test_vertical_and_special_fiber_tangent(self):
        x,y,z = s.symbols("x y z")
        vertical = [c for c in priority_candidates((x,y),x**2-y**4) if len(c.boundary)==2]
        self.assertEqual([c.center for c in vertical],[(y**3,x*y,x**2)])
        # Tangency only on z=0 does not give a section on the full z-axis.
        self.assertFalse(any(len(c.boundary)==2 for c in
                             priority_candidates((x,y,z), y**2+z*x**2+x**4)))

    def test_common_repeated_slopes_have_numerical_order(self):
        from engine.resolution_search import _two_blowup_candidates
        x,y,z = s.symbols("x y z")
        repeated = (y-x)**2*(2*y+x)**2
        f = repeated*((y-2*x)**2 + z*(x**2+y**2)) + x**7
        candidates = _two_blowup_candidates((x,y,z), s.Poly(f, x,y,z, domain=s.QQ))
        self.assertEqual([c.center for c in candidates],
                         [(x**3, x*h, h**2) for h in (y+x/2, y-x)])

    def test_native_candidates_with_wide_coordinates_coefficients_and_exponents(self):
        from engine import native_polynomial as np
        from engine.resolution_search import _jacobian_support, _two_blowup_candidates
        axes = np.symbols("v0:35")
        x,y,z = axes[:3]
        exponent = 2**65+13
        coefficient = 2**191+3
        self.assertEqual(_jacobian_support(axes, coefficient*x**exponent), (x,))
        self.assertEqual(_jacobian_support(axes, (y-x*x)**2-z**3), (x*x-y, x**3-x*y, z))
        self.assertEqual(_jacobian_support(axes, np.coerce(7)), (np.coerce(1),))
        self.assertEqual(_jacobian_support(axes, np.coerce(0)), ())
        h = y-coefficient*x
        candidate = next(_two_blowup_candidates(axes, h**2+x**4*z**exponent))
        self.assertEqual(candidate.center, (x**3,x*h,h**2))
        u, _, w = candidate.projective
        self.assertEqual(candidate.boundary, ((x,h,u),(x,h,w)))

    def test_domain_and_homogeneous_components_in_unbounded_code(self):
        x,y = s.symbols("x y")
        # K=Q(alpha), alpha^2-2=0, root index 1.
        field=natural(1)+integer(-2)+integer(0)+natural(1)
        center=sequence([sequence([term(1,(1,0))],1),
                         sequence([term(1,(0,2)),term(-1,(1,0))],1)],1)
        boundary=sequence([sequence([sequence([term(1,(0,1,2,0),0),
                                               term(1,(1,0,0,2),1)],1)],1)])
        code = as_code(field+center+boundary)
        candidate=decode_candidate((x,y), code)
        self.assertEqual(candidate.center,(x,y*y-x))
        self.assertEqual(candidate.domain.ext.minpoly.degree(),2)
        u,v=candidate.projective
        self.assertEqual(candidate.boundary,((y*u*u+candidate.primitive*x*v*v,),))
        trials = _code_trials((x,y), code-96, code+32)
        self.assertIn(candidate.source, [c.source for c, _ in trials if c is not None])
        # Failure of homogeneity is an invalid projective certificate.
        mixed=sequence([sequence([sequence([term(1,(0,1,2,0),0),
                                            term(1,(1,0,0,1),1)],1)],1)])
        self.assertIsNone(decode_candidate((x,y),as_code(field+center+mixed)))
        self.assertIsNone(decode_candidate((x,y),0))

    def test_unbounded_exponents_cancellation_and_reducible_fields(self):
        from engine.native_polynomial import symbols
        x, = symbols("x")
        exponent = 2**80 + 19
        def rational_center(terms):
            return as_code(natural(0)+sequence([sequence(terms,1)],1)+sequence([]))
        candidate = decode_candidate((x,),rational_center([term(1,(exponent,))]))
        self.assertEqual(candidate.center,(x**exponent,))
        self.assertIsNone(decode_candidate((x,),rational_center([term(7,(exponent,)),term(-7,(exponent,))])))
        # The unit-leading candidate polynomial for the field is T^2-1.
        reducible = natural(1)+integer(-1)+integer(0)+natural(0)
        center = sequence([sequence([term(1,(1,))],1)],1)
        self.assertIsNone(decode_candidate((x,),as_code(reducible+center+sequence([]))))

    def test_prefix_skipping_preserves_every_valid_code(self):
        variables = s.symbols("x y z t u")
        for count in (1, 2, 5):
            with self.subTest(variables=count):
                ring = variables[:count]
                stop = 12000
                brute = [code for code in range(stop) if decode_candidate(ring, code) is not None]
                first = _first_code(ring)
                self.assertEqual(first, brute[0])
                trials = list(_code_trials(ring, first, stop))
                self.assertEqual([c.source for c, _ in trials if c is not None],
                                 [f"integer code {code:#x}" for code in brute])
                self.assertLess(len(trials), stop-first)

    def test_scheduling_revisits_even_when_new_codes_are_invalid(self):
        x,y=s.symbols("x y")
        first=list(islice(scheduled_candidates((x,y), x*y), 15))
        budgets=[b for c,b in first if c.source == "origin"]
        self.assertGreater(len(budgets),1)
        self.assertGreater(max(budgets),min(budgets))
        self.assertTrue(all(isinstance(b,int) and b>=1 for _,b in first))
        # Newly decoded certificates advance while timeouts on earlier
        # certificates still receive successively larger proof budgets.
        fresh = [c.source for c,b in first if b == 1 and c.source.startswith("integer code")]
        self.assertGreaterEqual(len(fresh), 2)
        self.assertEqual(len(fresh), len(set(fresh)))
        self.assertGreater(max(b for c,b in first if c.source == fresh[0]), 1)


if __name__ == "__main__":
    unittest.main()
