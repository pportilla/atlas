"""The components of an exceptional intersection that leaves the fibre, from its trace on the fibre.

The dual complex has a cell for each component of an intersection E_J in
the germ along the fibre F over the origin. Normal crossings make E_J
smooth near F, so those components are the connected components of the
trace of E_J on F. The charts count the components of the intersections
that lie inside F; an E_J that leaves F is cut there by divisors k with
E_(J+k) inside F, and native/atlas_incidence.cpp reads the components of
E_J from the pieces of those cuts: two pieces of one k are disjoint, and
pieces of k and k' meet in E_(J+k+k'). A divisor with several components
then has a vertex for each, and the cells are attached to the component
that contains them.

The count follows the germ, not the charts: a divisor that returns to the
fibre along two disjoint curves has two components there, although one
polynomial equation defines it on a chart.

The general gluing of engine/atlas_gluing.py finds the same complex by
comparing the local primes across charts. The two are compared here on
covers where both answer.
"""
from collections import Counter
from dataclasses import replace
import unittest
from unittest.mock import patch

from engine import atlas, atlas_gluing, local_blowups as lb
from engine import native_polynomial as npoly
from engine.atlas import from_json
from engine.incidence import counted_boundary
from engine.native_library import _kernel
from engine.origin_backend import resolve_origin
from engine.polynomial import parse, parse_expression
from engine.resolve import resolve

NAMES = ("x", "y", "z")
SYMBOLS = tuple(map(npoly.Symbol, NAMES))


def ideal(texts):
    return tuple(npoly.from_terms(SYMBOLS, parse_expression(text, NAMES)) for text in texts)


def chart(fibre, divisors):
    """Affine space, owning its points over the fibre, with the divisors {name: equations}."""
    return lb.Chart(SYMBOLS, (), tuple((name, 1, 1, ideal(gens)) for name, gens in divisors.items()), ideal(fibre),
                    (), tuple((v.name, v) for v in SYMBOLS), ())


def boundary(counts, *charts):
    return counted_boundary({frozenset(key): n for key, n in counts.items()}, {}, 3, False, False, charts=charts)


def cells(found):
    return sorted((cell["id"], cell["vertices"], cell["faces"]) for cell in found["edges"])


@unittest.skipIf(_kernel() is None, "Build the native kernel with make.")
class ComponentsFromTheTrace(unittest.TestCase):
    def test_distinct_branches_of_a_face_in_different_owned_opens(self):
        x, y, z, w = axes = npoly.symbols("x y z w")
        c = lb.Chart(axes, (x+y+z*(z-1),), (("A",1,1,(x,)), ("B",1,1,(y,)), ("C",1,1,(w,))),
                     (), (), tuple((v.name, v) for v in axes), ())
        counts = {frozenset(key): (2 if "AB" in key else 1) for key in ("A","B","C","AB","AC","BC","ABC")}

        def match(*charts):
            return counted_boundary(counts, {}, 4, True, False, projection_charts=charts)

        left, right = replace(c, region=(z,)), replace(c, region=(z-1,))
        self.assertFalse(match(left, right)["reason"])
        self.assertTrue(match(left, left)["reason"])
        self.assertTrue(match(left, replace(right, removed=((z-1,),)))["reason"])

    def test_projection_must_separate_all_sheets_on_the_owned_cut(self):
        counts = {frozenset(key): n for key, n in (("A", 2), ("B", 1), ("AB", 2))}

        def match(c):
            return counted_boundary(counts, {frozenset("A"): 2}, 3, True, False, projection_charts=[c])

        c = chart([], {"A": ["(x^2-1)^2"], "B": ["y"]})
        self.assertEqual([edge["vertices"] for edge in match(c)["edges"]], [["A.1", "B"], ["A.2", "B"]])
        # Two points, both on x = -1. Their projected equation has
        # degree two but only one distinct root.
        together = chart([], {"A": ["(x^2-1)^2"], "B": ["(x-1)*y^2+1"]})
        for ambiguous in (together, replace(c, region=ideal(["x-1"])),
                          replace(c, removed=(ideal(["x-1"]),)),
                          chart(["x^2-1"], {"A": ["y"], "B": ["z"]})):
            self.assertTrue(match(ambiguous)["reason"])

    def test_product_needs_every_pair_even_when_the_total_is_right(self):
        counts = {frozenset(key): n for key, n in (("A", 2), ("B", 2), ("AB", 4))}
        c = chart([], {"A": ["x^2-1"], "B": ["y^2-1"]})
        # Equal signs are impossible. Each opposite pair has two values of z.
        c = replace(c, ambient=ideal(["(x-y)*z^2+1"]))
        self.assertTrue(counted_boundary(counts, {}, 3, True, False, projection_charts=[c])["reason"])

    def test_a_filled_cycle_forces_the_three_pairings(self):
        counts = {frozenset(key): 3 for key in ("A", "B", "C", "AB", "AC", "BC", "ABC")}
        orbits = {frozenset(key): 1 for key in "ABC"}
        # The triple intersection makes all three routes agree. Knowing
        # transitivity on the divisors suffices to prove it on the pairs.
        for ambient, intrinsic in ((4, True), (4, False), (7, True)):
            found = counted_boundary(counts, orbits, ambient, intrinsic, False)
            self.assertIsNone(found["reason"])
            cells = {c["id"]: c for c in found["edges"]}
            self.assertEqual(len(cells), 12)
            for triangle in (c for c in cells.values() if c["dimension"] == 2):
                a, b, c = triangle["vertices"]
                self.assertEqual(a[1:], b[1:])
                self.assertEqual(a[1:], c[1:])
                self.assertEqual([cells[f]["vertices"] for f in triangle["faces"]],
                                 [[b, c], [a, c], [a, b]])
        # Without the fill a nontrivial permutation around the cycle is
        # possible. A larger triple count also fails to prove a matching.
        for value in (None, 0, 6):
            trial = dict(counts)
            if value is None:
                del trial[frozenset("ABC")]
            else:
                trial[frozenset("ABC")] = value
            self.assertTrue(counted_boundary(trial, orbits, 4, True, False)["reason"])
        self.assertTrue(counted_boundary(counts, orbits, 4, True, True)["reason"])

    def test_parallel_terminal_cells_require_one_transitive_split_face(self):
        counts = {frozenset(k): n for k, n in {
            "A": 1, "B": 1, "C": 1, "AB": 2, "AC": 1, "BC": 1, "ABC": 6}.items()}
        ab = frozenset("AB")
        proof = {ab: 1}
        found = counted_boundary(counts, proof, 5, True, False)
        self.assertIsNone(found["reason"])
        self.assertEqual(Counter(c["faces"][2] for c in found["edges"] if c["dimension"] == 2),
                         {"CA-B.1": 3, "CA-B.2": 3})
        for change, orbits in (({}, {ab: 2}), ({frozenset("ABC"): 5}, proof),
                               ({frozenset("AC"): 2}, {**proof, frozenset("AC"): 1})):
            self.assertTrue(counted_boundary({**counts, **change}, orbits, 5, True, False)["reason"])
        # A later intersection might distinguish parallel cells.
        extra = {frozenset(k): 1 for k in ("D","AD","BD","CD","ACD","BCD")}
        extra.update({frozenset(k): 6 for k in ("ABD","ABCD")})
        self.assertTrue(counted_boundary({**counts, **extra}, proof, 5, True, False)["reason"])

    def test_intrinsic_curve_orbits_match_only_when_forced(self):
        counts = {frozenset(key): n for key, n in {
            "A": 3, "B": 3, "C": 3, "D": 1, "AB": 3, "BC": 3, "BD": 6}.items()}
        orbits = {frozenset(key): 1 for key in "ABC"}
        found = counted_boundary(counts, orbits, 3, True, False)
        self.assertIsNone(found["reason"])
        self.assertEqual(len(found["edges"]), 12)
        for i in range(1, 4):
            neighbors = [v for edge in found["edges"] if f"B.{i}" in edge["vertices"]
                         for v in edge["vertices"] if v != f"B.{i}"]
            self.assertCountEqual(neighbors, [f"A.{i}", f"C.{i}", "D", "D"])
        # A cycle could permute the sheets. Multiple cuts or a missing
        # transitivity proof also require actual chart overlaps.
        for change, proof, marked in (({"AC": 3}, orbits, False), ({"AB": 6}, orbits, False),
                                      ({"C": 2}, orbits, False), ({}, {}, False), ({}, orbits, True)):
            with self.subTest(change=change, proof=proof, marked=marked):
                trial = {**counts, **{frozenset(k): v for k, v in change.items()}}
                self.assertTrue(counted_boundary(trial, proof, 3, True, marked)["reason"])

    def test_conjugate_curves_attach_bijectively_along_a_tree(self):
        counts = {frozenset(key): n for key, n in {
            "A": 1, "B": 1, "C": 1, "D": 1, "AB": 2, "AC": 2, "BC": 1, "AD": 2,
            "CD": 1, "ABC": 2, "ACD": 2}.items()}
        orbits = {frozenset(key): 1 for key in ("AB", "AC", "AD")}
        found = counted_boundary(counts, orbits, 3, False, False)
        self.assertIsNone(found["reason"])
        faces = {c["id"]: c["faces"] for c in found["edges"]}
        for i in (1, 2):
            self.assertEqual(faces[f"CA-B-C.{i}"], ["CB-C.1", f"CA-C.{i}", f"CA-B.{i}"])
            self.assertEqual(faces[f"CA-C-D.{i}"], ["CC-D.1", f"CA-D.{i}", f"CA-C.{i}"])
        # Without transitivity or a bijection the counts do not give the attachment.
        self.assertTrue(counted_boundary(counts, {}, 3, False, False)["reason"])
        self.assertTrue(counted_boundary({**counts, frozenset("ABC"): 4}, orbits, 3, False, False)["reason"])
        # A cycle could identify the two sheets with a permutation.
        counts.update({frozenset("BD"): 1, frozenset("ABD"): 2})
        self.assertTrue(counted_boundary(counts, orbits, 3, False, False)["reason"])

    def test_pieces_of_one_cut_that_meet_no_other_are_components(self):
        # H is the two planes x = 0 and x = 1, and the fibre the plane V: z = 0.
        found = boundary({("V",): 1, ("H",): None, ("H", "V"): 2},
                         chart(["z"], {"V": ["z"], "H": ["x*(x-1)"]}))
        self.assertIsNone(found["reason"])
        self.assertEqual([v["id"] for v in found["vertices"]], ["V", "H.1", "H.2"])
        self.assertEqual(cells(found), [("CV-H.1", ["V", "H.1"], ["H.1", "V"]), ("CV-H.2", ["V", "H.2"], ["H.2", "V"])])

    def test_cuts_with_one_piece_that_meet_are_in_one_component(self):
        # The plane H: x = 0 crosses the fibre y*z = 0 in two lines through a point.
        found = boundary({("V1",): 1, ("V2",): 1, ("H",): None, ("H", "V1"): 1, ("H", "V2"): 1, ("V1", "V2"): 1,
                          ("H", "V1", "V2"): 1},
                         chart(["y*z"], {"V1": ["z"], "V2": ["y"], "H": ["x"]}))
        self.assertIsNone(found["reason"])
        self.assertEqual([v["id"] for v in found["vertices"]], ["V1", "V2", "H"])
        self.assertEqual(Counter(len(cell["vertices"]) for cell in found["edges"]), {2: 3, 3: 1})

    def test_a_divisor_that_returns_to_the_fibre_has_a_component_for_each_return(self):
        # The plane H: x = 0 meets the fibre z*(z-1) = 0 in two disjoint lines.
        found = boundary({("V1",): 1, ("V2",): 1, ("H",): None, ("H", "V1"): 1, ("H", "V2"): 1},
                         chart(["z*(z-1)"], {"V1": ["z"], "V2": ["z-1"], "H": ["x"]}))
        self.assertIsNone(found["reason"])
        self.assertEqual([v["id"] for v in found["vertices"]], ["V1", "V2", "H.1", "H.2"])
        self.assertEqual(cells(found), [("CV1-H.1", ["V1", "H.1"], ["H.1", "V1"]),
                                        ("CV2-H.1", ["V2", "H.2"], ["H.2", "V2"])])

    def test_cells_follow_the_components_through_their_faces(self):
        # H: x^2 = z meets the fibre z*(z-1) = 0 in the line x = 0 of V1 and in
        # the lines x = 1, x = -1 of V2. K: (1-z)*y = 1 misses V2, and H ∩ K
        # is a curve that leaves the fibre from its point on V1.
        found = boundary({("V1",): 1, ("V2",): 1, ("H",): None, ("K",): None, ("H", "V1"): 1, ("H", "V2"): 2,
                          ("K", "V1"): 1, ("H", "K"): None, ("H", "K", "V1"): 1},
                         chart(["z*(z-1)"], {"V1": ["z"], "V2": ["z-1"], "H": ["x^2-z"], "K": ["(1-z)*y-1"]}))
        self.assertIsNone(found["reason"])
        self.assertEqual([v["id"] for v in found["vertices"]], ["V1", "V2", "H.1", "H.2", "H.3", "K"])
        self.assertEqual(cells(found), [
            ("CH-K.1", ["H.1", "K"], ["K", "H.1"]),
            ("CV1-H-K.1", ["V1", "H.1", "K"], ["CH-K.1", "CV1-K.1", "CV1-H.1"]),
            ("CV1-H.1", ["V1", "H.1"], ["H.1", "V1"]),
            ("CV1-K.1", ["V1", "K"], ["K", "V1"]),
            ("CV2-H.1", ["V2", "H.2"], ["H.2", "V2"]),
            ("CV2-H.2", ["V2", "H.3"], ["H.3", "V2"]),
        ])

    def test_the_counts_do_not_say_which_pieces_meet(self):
        # Two cuts with two pieces each that meet in two points: the points may
        # join the pieces in pairs or all four of them.
        found = boundary({("V1",): 1, ("V2",): 1, ("H",): None, ("H", "V1"): 2, ("H", "V2"): 2, ("V1", "V2"): 1,
                          ("H", "V1", "V2"): 2},
                         chart(["y*z"], {"V1": ["z"], "V2": ["y"], "H": ["x*(x-1)"]}))
        self.assertEqual(found["reason"], "The number of components of H was not determined.")
        self.assertIsNone(found["edges"])

    def test_a_point_of_the_trace_on_no_counted_cut_leaves_the_number_open(self):
        # V: y = 0 does not cover the trace of H: x = 0 on the fibre z = 0.
        found = boundary({("V",): 1, ("H",): None, ("H", "V"): 1},
                         chart(["z"], {"V": ["y"], "H": ["x"]}))
        self.assertEqual(found["reason"], "The number of components of H was not determined.")

    def test_without_charts_nothing_is_certified(self):
        found = boundary({("V",): 1, ("H",): None, ("H", "V"): 2})
        self.assertEqual(found["reason"], "The number of components of H was not determined.")


def shape(found):
    """The vertices and the cells with their faces, whose order differs between the two routes."""
    return (sorted(v["id"] for v in found["vertices"]),
            Counter((cell["id"], tuple(cell["vertices"]), tuple(sorted(cell["faces"]))) for cell in found["cells"]))


# Germs with curves of singular points through the origin, and the vertices of
# the complex of their smooth-centre resolution where a divisor has several components.
GERMS = (
    ("x^2*y^2+y^2*z^2+z^2*x^2", ["B1", "B2.1", "B2.2", "B2.3"]),  # three double lines
    ("x^2*z-y^3-y^2*z", ["B1", "B2"]),                           # one double line
    ("x^2*y^2+z^4+y^5*x", ["B1", "B2", "B3", "B4", "B5"]),
    ("x^2*y^2+z^3", None),
    ("(x^2-y^3)*(x^2-z^3)+y^7", None),
)


@unittest.skipIf(_kernel() is None, "Build the native kernel with make.")
class AgreementWithTheGluing(unittest.TestCase):
    def test_multiple_orbits_and_large_finite_centres_on_surfaces(self):
        # Two rational orbits, a section beyond the decomposition budget,
        # and a finite centre requiring two projection coordinates.
        for n, m in ((2, 9), (3, 11), (5, 15)):
            equation = f"(x^{n}+y^{n}+z^{n})^2+x^{m}+2*y^{m}+3*z^{m}"
            with self.subTest(equation=equation):
                record = resolve(dict(polynomial=equation, variables=list(NAMES), mode="intrinsic", search="quick"))
                self.assertEqual(record["status"], "resolved")
                graph = record["dual_complex"]
                self.assertEqual(graph["status"], "complete")
                self.assertEqual(len(graph["vertices"]), n*m+1)
                degree = Counter(v for edge in graph["cells"] for v in edge["vertices"])
                self.assertEqual(sorted(degree.values()), [1]*(n*m)+[n*m])
                charts = from_json(record["atlas"], native=True)
                with patch.object(atlas_gluing, "glued_complex", side_effect=AssertionError("gluing")):
                    self.assertEqual(atlas.boundary_complex(charts, 3, True, canonical_cover=True), graph)

    def test_conjugate_divisors_on_threefold_and_fourfold_resolutions(self):
        for names in ("xyzw", "xyzwv"):
            equation = "x^2-2*y^2+" + "+".join(f"{v}^6" for v in names[2:])
            record = resolve(dict(polynomial=equation, variables=list(names), mode="intrinsic", search="quick"))
            charts = from_json(record["atlas"], native=True)
            # Compare the general chart computation with the independent
            # Newton fan computation, including the pairing of the two arms.
            with self.subTest(equation=equation), patch("engine.atlas_torus.torus_complex", return_value=None), \
                    patch.object(atlas_gluing, "glued_complex", side_effect=AssertionError("gluing")):
                found = atlas.boundary_complex(charts, len(names), True)
                self.assertEqual(found["status"], "complete")
                self.assertEqual(found, atlas.boundary_complex(charts[::-1], len(names), True))
                edges = [c["vertices"] for c in found["cells"]]
                self.assertCountEqual(edges, [c["vertices"] for c in record["dual_complex"]["cells"]])
                self.assertCountEqual(edges, [["E1", "E2.1"], ["E1", "E2.2"],
                                              ["E2.1", "E3.1"], ["E2.2", "E3.2"]])

    @staticmethod
    def restricted_chart(axes, equations, strict):
        fibre = 1
        components = []
        for label, f in zip("ABCD", equations):
            fibre *= f
            components.append((label, 1, 1, (f,)))
        components.append(("strict", 1, 1, (strict,)))
        return lb.Chart(axes, (), tuple(components), (fibre,), (), tuple((v.name, v) for v in axes), ())

    def test_higher_dimensional_orbits_agree_with_exact_chart_gluing(self):
        axes = x, y, z, w, v = npoly.symbols("x y z w v")
        for variables, divisors, strict in (
                (axes[:4], (x*x-2, y, z), w),
                (axes, (x*x-2, y, z, w), v),
                # The two rational sheets need projection certificates,
                # also on the split faces of higher codimension.
                (axes[:4], (x*x-1, y, z), w),
                (axes, (x*x-1, y, z, w), v),
                # Only the triple intersection ABC splits. Its two curves
                # must each receive one of the two top cells.
                (axes, (x, y, z, w), v*v-2+x+y+z)):
            chart = self.restricted_chart(variables, divisors, strict)
            n = len(variables)
            with self.subTest(n=n, strict=strict):
                with patch.object(atlas_gluing, "glued_complex", side_effect=AssertionError("gluing")):
                    found = atlas.boundary_complex([chart], n, True, canonical_cover=True)
                exact = atlas_gluing.glued_complex([chart], n, True, canonical_cover=True,
                                                   global_boundary_labels=True)
                self.assertEqual(found["status"], "complete")
                self.assertEqual(shape(found), shape(exact))
                self.assertEqual(sum(c["dimension"] == n-2 for c in found["cells"]), 2)

    def test_independent_conjugate_surfaces_agree_with_exact_gluing(self):
        axes = x, y, z, w = npoly.symbols("x y z w")
        chart = self.restricted_chart(axes, (x*x-2, y*y-2), w)
        with patch.object(atlas_gluing, "glued_complex", side_effect=AssertionError("gluing")):
            found = atlas.boundary_complex([chart], 4, True, canonical_cover=True)
        exact = atlas_gluing.glued_complex([chart], 4, True, canonical_cover=True, global_boundary_labels=True)
        self.assertEqual(shape(found), shape(exact))
        self.assertEqual(found["status"], "complete")
        self.assertCountEqual([c["vertices"] for c in found["cells"]],
                              [[f"A.{i}", f"B.{j}"] for i in (1, 2) for j in (1, 2)])

    def test_two_points_on_one_sheet_reach_exact_gluing(self):
        axes = x, y, z = npoly.symbols("x y z")
        chart = self.restricted_chart(axes, (x*x-1, (x-1)*y*y+1), z)
        with patch.object(atlas_gluing, "glued_complex", wraps=atlas_gluing.glued_complex) as general:
            found = atlas.boundary_complex([chart], 3, True, canonical_cover=True)
            general.assert_called_once()
        self.assertEqual(found["status"], "complete")
        self.assertEqual(len(found["vertices"]), 3)
        edges = [c["vertices"] for c in found["cells"]]
        self.assertEqual(len(edges), 2)
        self.assertEqual(edges[0], edges[1])

    def test_refined_graphs_before_large_splitting_fields(self):
        from engine.resolution_complex import dual_complex
        h = "(x^2+y^2+z^2)"
        for equation, left, right in (
                (h+"^3+x^8+2*y^8+3*z^8", 16, 1),
                (h+"^2+(y^3+2*z^3)^2+x^7+2*y^7+3*z^7", 2, 6)):
            with self.subTest(equation=equation):
                record = resolve(dict(polynomial=equation, variables=list(NAMES), mode="intrinsic", search="quick"))
                self.assertEqual(record["status"], "resolved")
                graph = record["dual_complex"]
                self.assertEqual(graph["status"], "complete")
                self.assertEqual(dual_complex(record), graph)
                self.assertEqual(len(graph["vertices"]), left+right)
                pairs = [tuple(edge["vertices"]) for edge in graph["cells"]]
                self.assertEqual(len(pairs), left*right)
                self.assertEqual(len(set(pairs)), len(pairs))
                degrees = Counter(v for pair in pairs for v in pair)
                self.assertEqual(sorted(degrees.values()), sorted([left]*right+[right]*left))
                self.assertTrue(all(degrees[a] != degrees[b] for a, b in pairs))

    def complexes(self, text):
        record = resolve_origin(parse(text, list(NAMES)), list(NAMES), "embedded", seconds=60, defer_outputs=True)
        self.assertIsNotNone(record)
        charts = from_json(record["atlas"], native=True)
        options = dict(canonical_cover=True, verified_embedded=True, canonical_steps=record["steps"])
        glued, general = [], atlas_gluing.glued_complex

        def gluing(*args, **more):
            glued.append(1)
            return general(*args, **more)

        with patch.object(atlas_gluing, "glued_complex", gluing):
            certified = atlas.boundary_complex(charts, 3, False, **options)
        counted = atlas.counted_boundary

        def uncertified(counts, orbits, *args, charts=(), **more):
            return counted(counts, orbits, *args, charts=(), **more)

        with patch.object(atlas, "counted_boundary", uncertified):
            compared = atlas.boundary_complex(charts, 3, False, **options)
        return certified, compared, len(glued)

    def test_the_trace_and_the_gluing_give_the_same_complex(self):
        for text, vertices in GERMS:
            with self.subTest(germ=text):
                certified, compared, glued = self.complexes(text)
                self.assertEqual(certified["status"], "complete")
                self.assertEqual(compared["status"], "complete")
                self.assertEqual(shape(certified), shape(compared))
                dimensions = Counter(cell["dimension"] for cell in certified["cells"])
                self.assertEqual(len(certified["vertices"]) - dimensions[1] + dimensions[2], 1)
                if vertices is not None:
                    # The counts and the trace decide these without the gluing.
                    self.assertEqual(glued, 0)
                    self.assertEqual(sorted(v["id"] for v in certified["vertices"]), vertices)


if __name__ == "__main__":
    unittest.main()
