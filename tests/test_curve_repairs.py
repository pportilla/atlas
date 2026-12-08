"""Blowups over the whole toric atlas where a curve of singular points crosses a degenerate orbit.

A degenerate orbit of a Newton modification can have isolated singular
points on it that lie on a curve of singular points of the strict
transform. The blowups over such a point alone need not end, while the
curve is a centre of maximal order for the whole atlas. The repair of
engine/newton_repair.py tries the points first, with half of its time and
ten seconds at most, and then starts again from the atlas. Here the point
blowups give up at once, so that the atlas route answers without depending
on the clock.
"""
from contextlib import contextmanager
from copy import deepcopy
import json
from time import monotonic
import unittest
from unittest.mock import patch

from engine import centres, newton_repair
from engine.atlas import from_json, outputs
from engine.centres import GiveUp
from engine.monodromy import monodromy_zeta
from engine.native_library import _kernel
from engine.newton_backend import resolve_newton
from engine.polynomial import parse
from engine.repair_replay import restore_repair_maps
from engine.resolution_complex import dual_complex
from engine.resolve import resolve
from engine.strata import InvalidChart
from engine.topological import topological_zeta

# The image of (s, t) -> (s^2, t^3, (s + t)^5): weighted homogeneous of
# degree 30 for the weights (2, 3, 5), with eleven conjugate curves of
# singular points across the fibre of its Newton modification.
DEGREE_15 = ("X^15 - 5*X^12*Y^2 + 10*X^9*Y^4 + 210*X^11*Y*Z - 10*X^6*Y^6 + 3240*X^8*Y^3*Z - 3*X^10*Z^2"
             " + 5*X^3*Y^8 + 3906*X^5*Y^5*Z + 7050*X^7*Y^2*Z^2 - Y^10 + 420*X^2*Y^7*Z - 16095*X^4*Y^4*Z^2"
             " + 730*X^6*Y*Z^3 + 165*X*Y^6*Z^2 + 8210*X^3*Y^3*Z^3 + 3*X^5*Z^4 + 2*Y^5*Z^3 - 1170*X^2*Y^2*Z^4"
             " + 60*X*Y*Z^5 - Z^6")
# A double line through the origin: z*(x^2 - y^2) = y^3.
DOUBLE_LINE = "x^2*z-y^3-y^2*z"


@contextmanager
def point_blowups_give_up():
    """Count the atlas repairs made while the blowups over points give up."""
    blowups, repairs, made = newton_repair.acampo_over, newton_repair._atlas_repairs, []

    def over(*args, charts=None, **options):
        if charts is None:
            raise GiveUp("The blowups over the points are not tried here.")
        return blowups(*args, charts=charts, **options)

    def counted(*args, **options):
        out = repairs(*args, **options)
        made.append(len(out))
        return out

    with patch.object(newton_repair, "acampo_over", over), patch.object(newton_repair, "_atlas_repairs", counted):
        yield made


def newton(text, names, mode="embedded"):
    record = resolve_newton(parse(text, names), names, mode, compute="cpu", seconds=120, frames="linear")
    record["polynomial"] = text
    return record


def shape(boundary):
    dimensions = [cell["dimension"] for cell in boundary["cells"]]
    return boundary["status"], len(boundary["vertices"]), dimensions.count(1), dimensions.count(2)


@unittest.skipIf(_kernel() is None, "Build the native kernel with make.")
class CurveRepairs(unittest.TestCase):
    def test_one_curve_blowup_gives_the_invariants_of_the_point_blowups(self):
        names = list("xyz")
        points = newton(DOUBLE_LINE, names)
        with point_blowups_give_up() as made:
            curve = newton(DOUBLE_LINE, names)
        self.assertEqual(made, [1])
        # Three blowups over the point where the double line meets E1,
        # against one blowup of the line.
        self.assertEqual({v["id"] for v in points["dual_complex"]["vertices"]}, {"E1", "P1.B1", "P1.B2", "P1.B3"})
        self.assertEqual({v["id"] for v in curve["dual_complex"]["vertices"]}, {"E1", "P1.B1"})
        self.assertEqual((len(points["charts"]), len(curve["charts"])), (9, 5))
        self.assertEqual(shape(curve["dual_complex"]), ("complete", 2, 1, 0))
        for invariant in (topological_zeta, monodromy_zeta):
            self.assertEqual(invariant(curve)["expression"], invariant(points)["expression"])
        self.assertEqual(monodromy_zeta(curve)["expression"], "1/(1-T^3)^2")

    def test_public_request_and_saved_record_use_the_same_blowups(self):
        request = dict(polynomial=DOUBLE_LINE, variables=list("xyz"), mode="embedded", search="quick",
                       compute="cpu")
        with point_blowups_give_up() as made:
            record = resolve(request)
        self.assertEqual(made, [1])
        self.assertEqual((record["engine"], record["status"], len(record["charts"])),
                         ("newton-polyhedron", "resolved", 5))
        saved = json.loads(json.dumps(record))
        self.assertEqual(dual_complex(saved), record["dual_complex"])
        # The curve removed from the chart of the fan, and the charts over it.
        parent, = (c for c in saved["atlas"] if c["removed"])
        self.assertEqual(parent["removed"], [["u1+1", "u2"]])
        over = [i for i, c in enumerate(saved["atlas"]) if c.get("repair_projection")]
        self.assertEqual(len(over), 2)

        def replay(damage):
            damaged = deepcopy(saved)
            damage(damaged["atlas"])
            try:
                return dual_complex(damaged)["status"]
            except InvalidChart:
                return "invalid"

        def without_a_chart(charts):
            del charts[over[-1]]

        def another_curve(charts):
            next(c for c in charts if c["removed"])["removed"] = [["u1+2", "u2"]]

        def a_point_of_the_curve(charts):
            next(c for c in charts if c["removed"])["removed"] = [["u1+1", "u2", "u3"]]

        def nothing_removed(charts):
            next(c for c in charts if c["removed"])["removed"] = []

        def two_owners(charts):
            charts[over[0]]["region"] = []

        for damage in (without_a_chart, another_curve, a_point_of_the_curve, nothing_removed, two_owners):
            with self.subTest(damage=damage.__name__):
                self.assertIn(replay(damage), ("partial", "invalid"))

    def test_a_curve_deleted_through_the_fibre_needs_a_chart_over_it(self):
        # The charts of an arrangement carry no mark of a repair: the two
        # over the blown-up line x = y = 0 are monomial charts like the rest.
        record = resolve(dict(polynomial="x*y*z*(x+y)", variables=list("xyz"), mode="embedded", search="quick",
                              compute="cpu"))
        saved = json.loads(json.dumps(record["atlas"]))
        owner, = (c for c in saved if c["removed"])
        over = [c for c in saved if "line_divisor" in c["arrangement_chart"]]
        self.assertEqual((len(saved), owner["removed"], len(over)), (5, [["u", "v"]], 2))

        def covers(rows):
            return restore_repair_maps(from_json(rows, native=True)) is not None

        self.assertTrue(covers(saved))
        self.assertTrue(covers([owner, *over]))
        # Alone, the chart has lost the points over the line that it owned.
        self.assertFalse(covers([owner]))
        with self.assertRaisesRegex(GiveUp, "complete cover of the deleted repair centres"):
            outputs(from_json([owner], native=True), 3, complex=True, integrals=False)

    def test_intrinsic_surface_with_the_curve_blown_up(self):
        names = list("xyz")
        # Without the patch the unmodified fan already certifies the intrinsic model.
        with patch("engine.newton_trials.resolve_trials", return_value=None):
            points = newton("x^4-x^2+y^2*z^2", names, "intrinsic")
            with point_blowups_give_up() as made:
                curve = newton("x^4-x^2+y^2*z^2", names, "intrinsic")
        self.assertEqual(made, [1])
        self.assertLess(len(curve["charts"]), len(points["charts"]))
        self.assertEqual(curve["dual_complex"]["status"], "complete")
        self.assertEqual(dual_complex(json.loads(json.dumps(curve))), curve["dual_complex"])

    def test_the_points_have_a_share_of_the_time_with_an_upper_bound(self):
        # An exhaustive search gives the repairs twenty minutes. The question
        # whether a curve crosses and the blowups over the points keep their
        # bounds there, and their shares of a shorter time.
        blowups, isolated = newton_repair.acampo_over, centres.isolated_points
        for seconds, crossing, points in ((1200, newton_repair.CROSSING_SECONDS, newton_repair.POINTS_FIRST_SECONDS),
                                          (12, 1.2, 6)):
            asked, tried = [], []

            def over(*args, charts=None, deadline=None, **options):
                if charts is None:
                    tried.append(deadline - monotonic())
                    raise GiveUp("The blowups over the points are not tried here.")
                return blowups(*args, charts=charts, deadline=deadline, **options)

            def crosses(coords, strict, ideal, deadline):
                asked.append(deadline - monotonic())
                return isolated(coords, strict, ideal, deadline)

            with self.subTest(seconds=seconds), patch.object(newton_repair, "acampo_over", over), \
                    patch.object(centres, "isolated_points", crosses):
                names = ["x", "y", "z"]
                record = resolve_newton(parse(DOUBLE_LINE, names), names, "embedded", compute="cpu", seconds=seconds,
                                        frames="linear")
                self.assertTrue(newton_repair.over_the_atlas(record))
                self.assertEqual((len(asked), len(tried)), (1, 1))
                self.assertLessEqual(asked[0], crossing)
                self.assertGreater(asked[0], crossing - .5)
                self.assertLessEqual(tried[0], points)
                self.assertGreater(tried[0], points - .5)

    def test_the_summary_says_where_the_blowups_were_made(self):
        with point_blowups_give_up():
            curve = newton(DOUBLE_LINE, ["x", "y", "z"])
        self.assertTrue(newton_repair.over_the_atlas(curve))
        self.assertEqual(curve["summary"], "Regular Newton modification with 3 charts, then 1 blowup of a smooth "
                                           "centre over its whole atlas.")
        self.assertIn("the first one lists the blowups made over the whole atlas", curve["certificate"]["description"])
        self.assertEqual({step["points"] for step in curve["steps"] if "points" in step}, {0})
        # The same germ by the blowups over its degenerate point.
        points = newton(DOUBLE_LINE, ["x", "y", "z"])
        self.assertFalse(newton_repair.over_the_atlas(points))
        self.assertRegex(points["summary"], r"then \d+ blowups over 1 point where a face is degenerate\.$")
        self.assertIn("the centres blown up over the degenerate faces", points["certificate"]["description"])

    def test_degree_15_surface_resolves_by_the_blowup_of_eleven_conjugate_curves(self):
        with point_blowups_give_up() as made:
            record = newton(DEGREE_15, ["X", "Y", "Z"])
        self.assertEqual(len(made), 1)
        self.assertEqual(record["engine"], "newton-polyhedron")
        boundary = record["dual_complex"]
        self.assertEqual(shape(boundary), ("complete", 18, 21, 4))
        self.assertEqual({v["id"] for v in boundary["vertices"]},
                         {*(f"E{i}" for i in range(1, 8)), *(f"P1.B1.{i}" for i in range(1, 12))})
        self.assertEqual(dual_complex(json.loads(json.dumps(record))), boundary)


if __name__ == "__main__":
    unittest.main()
