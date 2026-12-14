import unittest
from dataclasses import replace
from unittest.mock import patch

from engine import kernel_json, native_library
from engine import native_polynomial as np
from engine.local_blowups import Chart, GiveUp, cells


@unittest.skipUnless(hasattr(native_library._kernel(), "atlas_owned_chart_incidence"),
                     "Requires native owned chart incidence.")
class OwnedChartIncidenceTests(unittest.TestCase):
    def compare(self, chart, dimension):
        def run():
            rational = {}
            return cells((chart,), dimension, rational_counts=rational), rational

        actual = run()
        native = kernel_json.kernel_json
        def reference(symbol, operation, **data):
            return None if symbol == "atlas_owned_chart_incidence" else native(symbol, operation, **data)
        with patch.object(kernel_json, "kernel_json", reference):
            self.assertEqual(actual, run())
        return actual

    @staticmethod
    def chart(axes, components, fibre, **kwargs):
        return Chart(axes, (), tuple((label,1,1,ideal) for label,ideal in components),
                     fibre, (), tuple((str(v),v) for v in axes), (), **kwargs)

    def test_open_fibre_holes_and_noncontained_components(self):
        axes = x,y = np.symbols("x y")
        source = self.chart(axes, (("E",(x,)),("F",(y,))), (x*y,))
        E,F,EF = map(frozenset, ("E","F","EF"))
        self.assertEqual(self.compare(source,2), ({E:1,F:1,EF:1},{E:1,F:1}))
        self.assertEqual(self.compare(replace(source,removed=((x,y),)),2),
                         ({E:1,F:1},{E:1,F:1}))
        self.assertEqual(self.compare(replace(source,fibre=(y,)),2), ({E:None,F:1,EF:1},{E:None,F:1}))
        self.assertEqual(self.compare(replace(source,region=(np.coerce(1),)),2), ({},{}))

    def test_power_graphs_and_irreducible_binomial_fibres(self):
        t,x,y,w = np.symbols("t x y w")
        for axes in ((t,x,y), (t,x,y,w)):
            def count(label, strict, removed=()):
                def row(f):
                    return np.row(axes, f)
                items = kernel_json.kernel_json(
                    "atlas_owned_chart_incidence", "cells", width=len(axes), dimension=len(axes)-1,
                    ambient=[row(strict)], labels=[[row(label)]], fibre=[row(label)], region=[],
                    holes=[[row(f) for f in hole] for hole in removed])
                return items[0]["here"]

            h = t*t+x*x+1
            self.assertEqual(count(h, 1+(y*(t+x))**3+h*y**4), "3")
            self.assertEqual(count(h, 1+y**3*(t+x)+h*y**4), "1")
            # The cubic base can exhaust the full lex basis budget. Its
            # equation alone proves ownership of both graphs.
            h = t**3+x**3+1
            self.assertEqual(count(h, 1+(y*(t**4+2*x**4))**2+h*y**3*(1+2*t**9+3*x**9)), "2")
            q = t*t-2
            self.assertEqual(count(q, x**3+(x+t)*y**2, [(x,y)]), "2")
            # The exponents must be coprime, the two coefficients must be
            # units on every fibre, and no hole may contain a whole sheet.
            self.assertIsNone(count(q, x**2-y**2, [(x,y)]))
            self.assertIsNone(count(t*t-1, x**3+(x+t-1)*y**2, [(x,y)]))
            self.assertIsNone(count(t*t-1, x**3+(x+t)*y**2, [(t-1,)]))

    def test_marked_counts_descend_by_the_field_degree(self):
        x,y,t = np.symbols("x y t")
        chart = self.chart((x,y,t), (("E",(x,)),("F",(y,))), (x*y,))
        chart = replace(chart,ambient=(t*t-2,), coefficient_field=(t,t*t-2,2,"sqrt(2)"))
        E,F,EF = map(frozenset, ("E","F","EF"))
        self.assertEqual(self.compare(chart,2), ({E:1,F:1,EF:1},{E:1,F:1}))
        row = lambda f: np.row((x,y,t), f)
        raw = kernel_json.kernel_json("atlas_owned_chart_incidence", "cells", width=3, dimension=2,
                                      ambient=[row(t*t-2)], relation=row(t*t-2), degree="2",
                                      labels=[[row(x)],[row(y)]], fibre=[row(x*y)], region=[], holes=[])
        self.assertEqual([(r["indices"],r["here"],r["rational"]) for r in raw],
                         [([0],"2","2"),([1],"2","2"),([0,1],"2",None)])
        with self.assertRaises(GiveUp):
            cells((replace(chart,coefficient_field=(t,t*t-2,3,"sqrt(2)")),),2)

    def test_split_factors_and_geometric_orbits_on_cylinders(self):
        axes = x,y,z = np.symbols("x y z")
        D = frozenset(("D",))
        h = x*(x-1)
        chart = self.chart(axes, (("D",(h,)),), (h,))
        self.assertEqual(self.compare(chart,3), ({D:2},{D:2}))
        q = x*x+1
        chart = self.chart(axes, (("D",(q,)),), (q,))
        self.assertEqual(self.compare(chart,3), ({D:2},{D:1}))
        # A hole on an unused axis does not remove either generic point.
        q = y**2-2*z**2
        chart = self.chart(axes, (("D",(q,)),), (q,), removed=((x,), (z,)))
        self.assertEqual(self.compare(chart,3), ({D:2},{D:1}))
        self.assertEqual(self.compare(replace(chart,region=(x-1,)),3), ({D:0},{D:0}))
        # There is no free coordinate in this presentation.
        q = (x+y*z)**2+1
        chart = self.chart(axes, (("D",(q,)),), (q,))
        self.assertEqual(self.compare(chart,3), ({D:None},{D:None}))

    def test_affine_graphs_over_finite_orbits(self):
        t,x,y,w = np.symbols("t x y w")
        D = frozenset(("D",))
        # A graph coordinate solved over the finite algebra. The leading
        # coefficient is invertible only modulo the finite relation.
        q = (t*t+1)*(t-2)
        for axes in ((t,x,y), (x,y,t), (t,x,y,w)):
            chart = self.chart(axes, (("D",(q, t*x+y**2)),), (q,))
            def counts(c):
                rational = {}
                return cells([c], len(axes)-1, rational_counts=rational), rational
            with self.subTest(axes=axes):
                self.assertEqual(counts(chart), ({D:3}, {D:2}))
                self.assertEqual(counts(replace(chart, removed=((t-2,),))), ({D:2}, {D:1}))
                self.assertEqual(counts(replace(chart, region=(t-2,))), ({D:1}, {D:1}))
                self.assertEqual(counts(replace(chart, region=(x,))), ({D:0}, {D:0}))
        # Two finite coordinates in a quartic extension and two free axes.
        chart = self.chart((t,x,y,w), (("D",(t*t-2, x*x-t)),), (t*t-2,))
        rational = {}
        self.assertEqual(cells([chart], 3, rational_counts=rational), {D:4})
        self.assertEqual(rational, {D:1})

    def test_wide_rows_and_large_hole_covers_keep_the_general_verifier(self):
        axes = np.symbols("w0:35")
        x,y = axes[:2]
        D = frozenset(("D",))
        chart = self.chart(axes, (("D",(x,)),), ((2**197+9)*x**(2**65+7),))
        self.assertEqual(self.compare(chart,35), ({D:1},{D:1}))
        chart = self.chart((x,y), (("D",(x,)),), (x,), removed=tuple((y-i,) for i in range(17)))
        self.assertEqual(self.compare(chart,2), ({D:1},{D:1}))

    def test_large_finite_graph_counts_distinct_roots_and_generic_ownership(self):
        t,x,y,w = np.symbols("t x y w")
        D = frozenset("D")
        q = (t**17-1)**2
        for axes in ((t,x,y), (t,x,y,w)):
            chart = self.chart(axes, (("D",(q, x-y**2)),), (q,))
            rational = {}
            self.assertEqual(cells([chart], len(axes)-1, rational_counts=rational), {D:17})
            self.assertEqual(rational, {D:None})
            # The closed region meets the graph but owns no generic point.
            self.assertEqual(cells([replace(chart,region=(y,))], len(axes)-1), {D:0})

    def test_factor_budget_declines_before_replaying_the_general_count(self):
        axes = x,y,z = np.symbols("x y z")
        q = x**37-1
        row = np.row(axes, q)
        self.assertIsNone(kernel_json.kernel_json("atlas_owned_chart_incidence", "cells", width=3,
                            dimension=3, ambient=[], relation=None, degree=None, labels=[[row]],
                            fibre=[row], region=[], holes=[]))
        chart = self.chart(axes, (("D",(q,)),), (q,))
        self.assertEqual(self.compare(chart,3), ({frozenset("D"):None},{frozenset("D"):None}))
