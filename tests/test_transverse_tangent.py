"""Tangent incidences and projective Euler data of a single blowup."""
from copy import deepcopy
import unittest

from engine.kernel_json import kernel_json
from engine.point_geometry import encode_terms
from engine.polynomial import parse
from engine.resolution_zetas import replay_zetas
from engine.strata import InvalidChart
from engine.weighted_record import verified_support
from engine.zeta_principal import principal_part_record
from tests.test_separated_zetas import calculate


class TransverseTangents(unittest.TestCase):
    def test_smooth_quadric_and_a_line_with_higher_terms_and_a_unit(self):
        names = list("xyz")
        f = "(x^2+y^2+z^2+x^3)*(x+y+z+y^4)^2"
        source = f"({2**113+9}/31)*(1+x)*{f}"
        result = calculate(source, separate=False)
        self.assertEqual(result["engine"], "transverse-tangents")
        self.assertEqual(result["status"], "resolved")
        self.assertEqual(result["steps"][0]["multiplicity"], 4)
        self.assertEqual(len(result["atlas"]), 3)
        self.assertEqual(len(result["dual_complex"]["vertices"]), 1)
        support = verified_support(parse(source,names), names, result["input_divisor"])
        self.assertEqual(support, parse("(x^2+y^2+z^2+x^3)*(x+y+z+y^4)",names))
        for i, chart in enumerate(result["atlas"]):
            self.assertEqual(chart["region"], chart["coordinates"][:i])
            self.assertEqual(chart["tangent_pivot"], names[i])
            self.assertEqual(chart["components"][0]["multiplicity"], 4)
        # A smooth conic and a transverse line meet at two points.
        self.assertEqual(result["topological_zeta"]["strata"], [
            dict(components=["E1"],euler_characteristic=1),
            dict(components=["E1","S1","S2"],euler_characteristic=2)])
        self.assertEqual(result["monodromy_zeta"]["expression"], "1/(1-T^4)")
        self.assertEqual(principal_part_record(dict(record=result,at="-3/4",twist=4))["coefficients"], ["1/4"])
        # Replay recalculates the weights even when the stored answers are stale.
        result["topological_zeta"]["strata"] = []
        replay = replay_zetas(dict(record=result, zetas=["topological"]))
        self.assertEqual(replay["topological_zeta"]["expression"],
                         "(2*s^2 + 3*s + 3)/((s + 1)*(2*s + 1)*(4*s + 3))")

    def test_complete_intersection_euler_characteristics(self):
        # A smooth intersection of two quadrics has Euler number
        # zero in P^3 and eight in P^4.
        for axes, eulers in (("xyzt", [-4,4,4]), ("xyztu", [5,-4,-4,8])):
            q = "+".join(f"{a}^2" for a in axes)
            p = "+".join(f"{i}*{a}^2" for i,a in enumerate(axes,1))
            result = calculate(f"({q})*({p})", axes, separate=False, kinds=["topological"])
            self.assertEqual(result["engine"], "transverse-tangents")
            self.assertEqual([r["euler_characteristic"] for r in result["topological_zeta"]["strata"]], eulers)
            self.assertEqual(result["atlas"][0]["components"][0]["nu"], len(axes))

    def test_singular_pairwise_and_higher_incidence_failures(self):
        for f in ("z*(x^2+y^3+z^2)", "z*(x^2+y*z)", "x*y*(x*z+y*z+x^2+y^2)",
                  "(x^2+y^2+z^2)*(x^2+y^2+2*z^2)"):
            with self.subTest(f=f):
                answer = kernel_json("atlas_transverse_tangent", "resolve", width=3,
                                     terms=encode_terms(parse(f,list("xyz"))))
                self.assertIsNone(answer)

    def test_replay_checks_each_chart_and_component(self):
        record = calculate("x^2*(x^2+y^2+z^2+y*z)*(x+z)", separate=False)
        self.assertEqual(record["engine"], "transverse-tangents")
        for action in ("order", "map", "chart", "region", "ideal", "tangent", "weights", "source"):
            with self.subTest(action=action):
                bad = deepcopy(record)
                if action == "order":
                    bad["multiplicity"] += 1
                elif action == "map":
                    bad["atlas"][0]["map"]["x"] = "0"
                elif action == "chart":
                    bad["charts"].pop()
                elif action == "region":
                    bad["atlas"][1]["region"] = []
                elif action == "ideal":
                    bad["atlas"][0]["components"][-1]["ideal"] = ["0"]
                elif action == "tangent":
                    bad["certificate"]["tangent_hypersurfaces"][0]["order"] += 1
                elif action == "weights":
                    bad["input_divisor"]["factors"][0]["multiplicity"] += 1
                else:
                    bad["polynomial"] = "x^2*(x^2+y^2+z^2+y*z)*(x+z+x^3)"
                with self.assertRaises(InvalidChart):
                    replay_zetas(dict(record=bad,zetas=["topological"]))

    def test_fibre_base_and_direct_quadratic_change(self):
        f = "x^2+y^2+z^2+t^3*(x+y+z)"
        saved = calculate(f, "xyzt")
        base = saved["fibre_certificate"]["base"]["resolution"]
        self.assertEqual(base["engine"], "transverse-tangents")
        # Completing the three squares leaves a sixth power with nonzero coefficient.
        direct = calculate("x^2+y^2+z^2-3/4*t^6", "xyzt")
        self.assertEqual(saved["topological_zeta"]["expression"],direct["topological_zeta"]["expression"])
        self.assertEqual(saved["monodromy_zeta"]["factors"],direct["monodromy_zeta"]["factors"])


if __name__ == "__main__":
    unittest.main()
