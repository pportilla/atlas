import os
import unittest
from unittest.mock import patch

import sympy as sp
from sympy import QQ

from tests.plane_components_oracle import plane_components as plane_components_reference
from engine import blowup_ideal as ideals
from engine import kernel
from engine.general_resolution import _attempt, _charts, _pieces, _workers
from engine.groebner import _kernel
from engine.resolution_search import ResolutionCandidate, _candidate, _projective

x, y, z, w = sp.symbols("x y z w")


def candidate(variables, center, boundary=None):
    u = _projective(variables, len(center))
    pieces = (center,) if boundary is None else boundary(u)
    return ResolutionCandidate(center, u, pieces, QQ, None, "test")


@unittest.skipUnless(_kernel() and os.getenv("ATLAS_GROEBNER") != "sympy", "the native kernel is not in use")
class KernelIdealTests(unittest.TestCase):
    """Each kernel routine against the SymPy route it replaces."""

    def test_isolation_is_one_sided_and_retries_the_exact_local_algebra(self):
        from engine import local_kernel, native_polynomial as np, origin_backend

        axes = a, b, c = np.symbols("a b c")
        core = c**3+c*b**3+a**9+a*b**4
        surface = core**2+b**5*core+b**10+4*a**20+c**7
        with patch.object(local_kernel, "local_request", side_effect=AssertionError("full length")):
            self.assertTrue(origin_backend._isolated(axes, surface))
            self.assertTrue(origin_backend._isolated(axes, surface+(a**2*b**4-b**5)*core))
        # A bad reduction, a singular line away from the origin, and a
        # singular line through the origin all need the local fallback.
        for f, isolated in ((2147483647*a**2+a*b+b**2+c**2, True),
                            ((a-1)**2*(a**2+b**2+c**2), True), (a**2+b**2*c, False)):
            with self.subTest(f=f), patch.object(local_kernel, "local_request", wraps=local_kernel.local_request) as exact:
                self.assertIsNone(kernel.finite_tjurina(axes, f))
                self.assertEqual(origin_backend._isolated(axes, f), isolated)
                exact.assert_called_once()
        self.assertIsNone(kernel.finite_tjurina(axes, a**(2**65+1)+b**2+c**2))

    def test_isolation_and_curve_sections_in_higher_dimensions(self):
        from engine import native_polynomial as np

        axes = a, b, c, u, v = np.symbols("a b c u v")
        core = c**3+c*b**3+a**9+a*b**4
        surface = core**2+b**5*core+b**10+4*a**20+c**7
        for variables, extra in ((axes[:4], u**2), (axes, u**2+v**2)):
            with self.subTest(variables=len(variables)):
                self.assertIs(kernel.finite_tjurina(variables, surface+extra), True)
                # The intersection is a curve after the extra coordinates vanish.
                section = (b-a**2, c**3+c+b**3+1, *variables[3:])
                self.assertEqual(kernel.plane_components(variables, section, (), ()), (1, 1))

    def test_coordinate_crossings_respect_ordinary_directions_and_the_whole_fibre(self):
        def failures(equations, fibre=(), region=()):
            return kernel.crossings((x, y, z), 3, (), [(f,) for f in equations], fibre, region)

        # At the origin z is an ordinary coordinate, so dz is still an
        # available tangent direction on the intersection x=y=0.
        self.assertEqual(failures((x, y, x+y+z), (x,y,z)), [])
        self.assertEqual(failures((x, y, x+y+z**2), (x,y,z)), [((0,1,2), True, (x,y,z))])
        # The same triple is bad on the fibre but outside this chart's owner.
        self.assertEqual(failures((x, y, x+y+z**2), (), (z-1,)), [((0,1,2), False, (x,y,z))])
        self.assertEqual(failures((x, x), (x,)), [((0,1), True, (x,))])

    def test_dense_divisor_and_minors_on_an_implicit_chart(self):
        ambient = w-x*y
        dense = (x+y)**16*ambient

        def failures(f, region=()):
            return kernel.crossings((x,y,z,w), 3, (ambient,), [(f,), (x,)], (x,y), region)

        for f in (1+x, z+x, z**2+x, z**2+x**2):
            for region in ((), (z-1,)):
                self.assertEqual(failures(sp.expand(f+dense), region), failures(f, region))

    def test_finite_radical(self):
        from engine.centres import GiveUp
        self.assertEqual(kernel.finite_radical((x, y), (y, y - x**2)), (x, y))
        self.assertEqual(kernel.finite_radical((x, y), ((2*x+1)**2 * (x-2), y**4)),
                         (x**2 - 3*x/2 - 1, y))
        self.assertEqual(kernel.finite_radical((x, y), (1,)), (1,))
        with self.assertRaises(GiveUp):
            kernel.finite_radical((x, y), (x*y,))

    def test_monomial_finite_radical(self):
        from engine.centres import GiveUp
        variables = (z, x, y)
        generators = (0, x*y, -3*z**7, x*y, y**2/5, x**4)
        self.assertEqual(kernel.finite_radical(variables, generators), variables)
        self.assertEqual(kernel.finite_radical(variables, (*generators, -2)), (1,))
        for positive_dimensional in ((), (0,), (x**2, y*z)):
            with self.subTest(ideal=positive_dimensional), self.assertRaises(GiveUp):
                kernel.finite_radical(variables, positive_dimensional)

    def test_resolution_dispatches_finite_radical(self):
        from engine import local_blowups
        variables, ideal = (x, y), (x**2, y-x)
        with patch.object(kernel, "finite_radical", wraps=kernel.finite_radical) as native:
            with patch.object(local_blowups, "_point_factor_rows", side_effect=AssertionError):
                self.assertEqual(local_blowups._radical_points(variables, ideal), (x, y))
            native.assert_called_once_with(variables, ideal)
        with patch.object(kernel, "finite_radical", return_value=None):
            self.assertEqual(local_blowups._radical_points(variables, ideal), (x, y))

    def test_strata_reduce_only_on_the_owned_fibre(self):
        # The base is the two axes. The strict equation restricts to
        # 1+x+y, with two zeros, and the deleted origin belongs to both
        # axes. Terms divisible by xy cannot affect any of these counts.
        cuts = [(x,), (y,), (1+x+y+(x*y)**1000,)]
        base = (x**5*y**7,)
        self.assertEqual(kernel.strata((x,y), base, cuts, ((x,y),)),
                         {(0,): -1, (1,): -1, (0,2): 1, (1,2): 1})

    def test_strata_of_a_finite_torus_quotient_and_a_deleted_intersection(self):
        from engine.chart_kernel import owned_strata
        from engine.constructible_euler import euler_characteristic
        from engine.local_blowups import Chart, _strata

        # The torus stratum of x^d+y^d=1 is a d^2-sheeted cover of a
        # twice-punctured affine line. Its two axial strata have d points each.
        self.assertEqual(euler_characteristic((x, y), (x**11 + y**11 - 1,)), 22 - 121)
        # xy=1 is a free torus orbit with Euler characteristic zero.
        self.assertEqual(euler_characteristic((x, y), (x**4*y**4 - 1,)), 0)
        # Each two-coordinate orbit cuts out a free one-torus. The dense
        # orbit is a degree-16 cover of a plane minus three lines.
        self.assertEqual(euler_characteristic((x, y, z),
                         (x**2*y**2 + x**2*z**2 + y**2*z**2 - 1,)), 16)
        components = (("E", 3, 2, (x,)), ("strict", 1, 1, (y,)))
        chart = Chart((x, y), (), components, (x*y,), (), (), (), removed=((x-1, y),))
        self.assertEqual(owned_strata(chart), {(0, 1): 1, (1,): -1})

        # A marked coefficient represents one of two conjugate sheets. The
        # degree-two torus cover and an excluded point apply on each sheet.
        field = z, z**2 - 2, 2, "sqrt(2)"
        chart = Chart((x, y, z), (field[1],), (("strict", 1, 1, (x**2 + z*y**2 - 1,)),),
                      (), (), (), (), removed=((x-1, y),), coefficient_field=field)
        self.assertEqual(_strata([chart])[1], {frozenset(("strict",)): -1})

    def test_torus_lattice_with_wide_exponents_and_coefficients(self):
        from engine.constructible_euler import euler_characteristic

        # (xy, xy^2) is a change of torus coordinates. Taking d-th
        # powers next gives d^2 sheets over a line missing two points.
        d = 10**20
        f = (x*y)**d + 2**500*(x*y**2)**d - 1
        self.assertEqual(euler_characteristic((x, y), (f,)), -d**2)

    def test_geometric_plane_factors_in_owned_regions(self):
        q = x**2 + y**2
        f = (q * (x*y - 1))**2
        for region, removed, expected in (
                ((), (), (3, 2)), ((q+z,), (), (2, 1)),
                ((), ((q+z,),), (1, 1)), ((), ((),), (0, 0))):
            with self.subTest(region=region, removed=removed):
                args = ((x, y, z), (2*z, f), region, removed)
                self.assertEqual(kernel.plane_components(*args), expected)
                self.assertEqual(plane_components_reference(*args), expected)

    def test_cyclic_covers_and_reciprocal_charts(self):
        # On xy=1, x-2 has a simple zero. Terms in the base ideal can
        # disguise a cyclic cover in either chart of a blowup.
        base = x*y-1
        h = (2**300+7)*(x-2)
        for cover in (z**5+h, 1+z**4*h):
            equations = (cover+z**7*base+w, base, 3*w)
            for region, holes, expected in (
                    ((cover, w), ((x-2,),), (1, 1)),
                    ((x-2,), (), (0, 0)),
                    ((), ((cover, base),), (0, 0))):
                with self.subTest(cover=cover, region=region, holes=holes):
                    self.assertEqual(kernel.plane_components((z, x, w, y), equations, region, holes), expected)

    def test_mixed_covers_and_nonconstant_leading_coefficients(self):
        base = y-x**2
        # A quadratic with nonconstant outer coefficients, a cyclic
        # cover, and a cubic in the two charts related by t -> 1/t.
        for cover in ((x+1)*z**2+3*z+x, (x+1)*z**5+x,
                      z**3+z+y**3+1, 1+z**2+(y**3+1)*z**3):
            equations = (base+w, cover+(2**260+1)*z**8*base, w)
            with self.subTest(cover=cover):
                self.assertEqual(kernel.plane_components((z, w, x, y), equations, (cover,), ()), (1, 1))

    def test_one_simple_branch_suffices_on_a_cylinder(self):
        base = x*y-1
        h = (x-1)**2*(x-2)
        for cover in (z**3+h, h*z**3+1, (z+2)**2+h):
            with self.subTest(cover=cover):
                equations = (base, cover, (2**200+3)*z*base+x*cover)
                self.assertEqual(kernel.plane_components((x, w, z, y), equations, (), (), 2), (1, 1))
                self.assertEqual(kernel.plane_components((x, w, z, y), equations, (w,), (), 2), (0, 0))
                self.assertIsNone(kernel.plane_components((x, y, z), (*equations, x-2), (), ()))

    def test_smooth_on_differentiates_only_carrier_equations(self):
        for variables in ((x, y, z), (x, y, z, w)):
            for region, expected in ((x-1, "yes"), (x, "unknown")):
                # xy=z^2 is singular above the origin even if the region
                # contributes additional independent equations.
                reply = kernel._ask(f"smooth_on {len(variables)} {len(variables)-1} 1",
                                    kernel._lines(variables, (x*y-z*z, region)))
                self.assertEqual(reply, [expected])

    def test_curve_cover_declines_without_an_irreducibility_proof(self):
        for base, cover in (
                (x*x+y*y, z*z+x-1),     # conjugate base components
                ((x*y-1)**2, z*z+x-1),  # nonreduced base
                (x*y-1, z*z+(x-1)**2),  # tangency
                (x*y-1, z*z+x**2),      # no branch point on this affine base
                (x*y-1, (x-1)*(z*z+x)), # vertical component
                (x*y-1, z**2+(x+1)*z+x),
                (x*y-1, (x-1)*(z**2+z+x)),  # simple branch elsewhere, vertical fibre
                (x*y-1, (2*z+x)**2+z*(x*y-1)),
                (y-x**2, (z-y)*(z+y)*(z+1)),  # components meet in the affine chart
                (y-x**2, (z-y)*(z-y+1)*(z-y+2)),  # meet only at infinity
                (y-x**2, (z+1)*(z**2+y**3+1)*x)):
            with self.subTest(base=base, cover=cover):
                self.assertIsNone(kernel.plane_components((x, y, z), (base, cover), (), ()))

    def test_geometric_plane_factor_counts_certified_from_modular_ranks(self):
        # The kernel takes the nullity modulo 2^25+35 or 2^25+41 and certifies
        # it with exact kernel vectors. Over the first prime the conics below
        # split into two lines although they are smooth over Q, so the lifted
        # vectors fail on the remaining rows and the next prime or the exact
        # rank decides. Wide coefficients need many p-adic lifting steps.
        p, q = 33554467, 33554473
        wide = 3*2**400 + 1
        cases = (
            (x**2*y + y**3 + x + 1, (1, 1)),
            (x**2 + y**2, (2, 1)),
            (x**3 - 2*y**3, (3, 1)),
            ((x**2 - 2*y**2)*(x*y - 1)*(x**3 - y**2 - 5), (4, 3)),
            (x**2 - y**2 + p*x, (1, 1)),
            (x**2 - y**2 + p*q*x, (1, 1)),
            (x**2 + y**2 + p*q*x*y, (2, 1)),
        )
        for f, expected in cases:
            with self.subTest(f=f):
                args = ((x, y, z), (2*z, f), (), ())
                self.assertEqual(kernel.plane_components(*args), expected)
                self.assertEqual(plane_components_reference(*args), expected)
        self.assertFalse(sp.sqrt(wide).is_Integer)
        for f, expected in ((x**2 - wide*y**2, (2, 1)), (x**2 + 2**400*x*y - y**2 + wide*x, (1, 1)),
                            (x**4 - wide*y**4, (4, 1))):
            with self.subTest(f=f):
                self.assertEqual(kernel.plane_components((x, y, z), (2*z, f), (), ()), expected)

    def test_saturation_is_the_lexicographic_basis(self):
        cases = [((x, y), (x*y,), x), ((x, y, z), (x*z - y**2, x**3 - y*z), x),
                 ((x, y, z), (x**2*y - z, x*z**2 - y**2, y*z - x), x*y - z),
                 ((x, y), (x**2, x*y), sp.Integer(0)), ((x, y), (x**2*y, x*y**2), sp.Integer(3)), ((x, y), (), x),
                 ((x, y, z), (sp.Rational(2, 3)*x*y - z**2, x*z + sp.Rational(1, 5)), y + 2*z)]
        for variables, ideal, by in cases:
            with self.subTest(ideal=ideal, by=by):
                self.assertEqual(kernel.saturate(variables, ideal, by), ideals._saturate(variables, ideal, by, QQ))

    def test_radical_membership(self):
        cases = [((x, y), (x,), (x**2, y)), ((x, y), (x, y), (x**2,)), ((x, y, z), (x*y, z), (x**2, y**3*z, z**2 - x)),
                 ((x, y), (), (x,)), ((x, y), (x,), ()), ((x, y), (x - 1,), (x**2 - 1, (x - 1)*y))]
        for variables, smaller, larger in cases:
            with self.subTest(smaller=smaller, larger=larger):
                self.assertIs(kernel.radical_subset(variables, smaller, larger),
                              ideals._radical_subset(variables, smaller, larger, QQ))

    def test_smooth_locus_and_normal_crossings(self):
        cases = [((x, y), (x*(x - 1), x*y**2), 1), ((x, y, z), (x*(x - 1), x*y, (x - 1)*z, y*z), 1),
                 ((x, y), (y**2 - x**3,), 1), ((x, y, z), (x*y - z**2,), 2), ((x, y, z), (x, y), 1),
                 ((x, y), (), 2), ((x, y), (), 1), ((x, y), (x,), 3), ((x, y), (sp.Integer(1),), 0),
                 ((x, y, z), (x*z, y*z, z*(z - 1)), 2), ((x, y, z), (z, y, x**2), 1)]
        for variables, ideal, dimension in cases:
            with self.subTest(ideal=ideal, dimension=dimension):
                self.assertEqual(kernel.smooth_locus(variables, ideal, dimension),
                                 ideals._smooth_locus(variables, ideal, dimension, QQ))
        crossings = [((x, y), (), None, ((x,), (x - 1,), (y,)), 2), ((x, y), (), None, ((x,), (y,), (x + y,)), 2),
                     ((x, y, z), (z - x*y,), (x - y**2, z - y**3), ((x,), (y, z)), 2)]
        for arguments in crossings:
            with self.subTest(arguments=arguments):
                self.assertEqual(kernel.verify_snc(*arguments), ideals._verify_snc(*arguments, QQ))

    def test_charts_of_a_blowup(self):
        h = y - x**2
        cases = [((x, y, z), (), (z - h**2,), (h, z), ()), ((x, y), (), (y**2 - x**3,), (x, y), ()),
                 ((x, y, z), (), None, (y-x**2, z-x*y), ()),
                 ((x, y, z), (), None, (2**100*y-x**2, 3*z+7*x*y), ()),
                 ((x, y, z), (), None, (y+z-x**2, 2*y-z+x**3), ()),
                 ((x, y, z), (), None, (y+z-x**2, 2*y+2*z-2*x**2), ()),
                 ((x, y, z), (), None, (x**2+y**2-1,z), ()),
                 ((x, y), (x,), (), (x, y), ((y,),)), ((x, y), (), (x*y,), (x**3, x*y, y**2), ((x,), (x - y,))),
                 ((x, y, z), (), (x**2 - y**2*z,), (x, sp.Integer(0), y), ())]
        for variables, ambient, strict, center, exceptional in cases:
            with self.subTest(center=center):
                self.assertEqual(ideals._kernel_charts(variables, ambient, strict, center, exceptional),
                                 ideals._blowup_charts(variables, ambient, strict, center, exceptional, QQ))

    def test_unsuitable_input_is_left_to_sympy(self):
        self.assertIsNone(kernel.saturate((x, y), ("x",), x))
        self.assertIsNone(kernel.saturate((x, y), (1/x,), x))
        self.assertIsNone(kernel.radical_subset((x, y), (sp.sqrt(2)*x,), (x,)))
        self.assertIsNone(kernel.smooth_locus((x, y), (x**40000 - y,), 1))
        many = sp.symbols("a:40")
        self.assertIsNone(kernel.smooth_locus(many, (many[0],), 39))


@unittest.skipUnless(_kernel() and os.getenv("ATLAS_GROEBNER") != "sympy", "the native kernel is not in use")
class KernelVerificationTests(unittest.TestCase):
    """The verification of a centre, which uses the rank test wherever the
    dimension is known in advance (native/KERNEL.md, Proposition 4), against
    the route through the exact smoothness test."""

    def assert_same(self, variables, f, c):
        fast = ideals.resolution_charts(variables, f, c.center, c.projective, c.boundary)
        self.assertIsNotNone(fast)
        if fast:
            fast = fast[0], _pieces(c, fast[0]), fast[1]
        self.assertEqual(fast, _charts(variables, f, c))
        return bool(fast)

    def test_candidates_that_pass(self):
        h = y - x**2
        self.assertTrue(self.assert_same((x, y, z), x**2 - y**2*z, candidate((x, y, z), (x, y))))
        self.assertTrue(self.assert_same((x, y, z), h*h - x*z*z, candidate((x, y, z), (h, z))))
        self.assertTrue(self.assert_same((x, y), y**2 - x**4, candidate(
            (x, y), (x**3, x*y, y**2), lambda u: ((x, y, u[0]), (x, y, u[2])))))
        self.assertTrue(self.assert_same((x, y, z), x*y - z**2, candidate((x, y, z), (x, y, z))))

    def test_candidates_that_fail(self):
        # Not in the singular locus; a singular strict transform; a tangency.
        self.assertFalse(self.assert_same((x, y), x, candidate((x, y), (x, y))))
        self.assertFalse(self.assert_same((x, y, z), x**2 - y**2*z, candidate((x, y, z), (x, y, z))))
        self.assertFalse(self.assert_same((x, y), y**2 - x**3, candidate((x, y), (x, y))))
        # A boundary that is not homogeneous, one that misses a component.
        self.assertFalse(self.assert_same((x, y), x*y, candidate((x, y), (x, y), lambda u: ((x, y, x + u[0]*x),))))
        self.assertFalse(self.assert_same((x, y), y**2 - x**4, candidate(
            (x, y), (x**3, x*y, y**2), lambda u: ((x, y, u[0]),))))

    def test_a_piece_of_too_small_dimension_is_rejected(self):
        # The pieces cover the exceptional curve of the blowup of a node, and
        # every tangent space is small enough, but the second piece is a
        # point. Only the exact test sees that it is not a curve.
        c = candidate((x, y), (x, y), lambda u: ((x, y), (x, y, u[0])))
        self.assertFalse(self.assert_same((x, y), x*y, c))
        c = candidate((x, y, z), (x, y), lambda u: ((x, y), (x, y, z, u[1])))
        self.assertFalse(self.assert_same((x, y, z), x**2 - y**2*z, c))

    def test_workers_are_reused_and_replaced_after_a_timeout(self):
        good = _candidate((x, y, z), (x, y), "test")
        f = x**2 - y**2*z
        self.assertEqual(_attempt((x, y, z), f, good, "embedded", 1, 30)[0], "certified")
        with _workers.lock:
            first = [worker.process.pid for worker in _workers.idle]
        self.assertTrue(first)
        self.assertEqual(_attempt((x, y, z), f, _candidate((x, y, z), (x, y, z), "test"), "embedded", 1, 30)[0], "rejected")
        with _workers.lock:
            self.assertEqual([worker.process.pid for worker in _workers.idle], first)
        self.assertEqual(_attempt((x, y, z), f, good, "embedded", 1, 1e-6), ("undecided", None))
        self.assertEqual(_attempt((x, y, z), f, good, "embedded", 1, 30)[0], "certified")
        with _workers.lock:
            self.assertTrue(all(worker.alive() for worker in _workers.idle))


if __name__ == "__main__":
    unittest.main()
