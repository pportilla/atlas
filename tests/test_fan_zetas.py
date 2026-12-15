"""Cross-check common Newton fans with ordinary resolution charts."""
from copy import deepcopy
import json
import subprocess
import unittest

from engine.fan_zetas import fan_record, twisted_terms
from engine.monodromy import _request
from engine.point_geometry import encode_terms
from engine.polynomial import parse
from engine.resolution_zetas import replay_zetas
from engine.strata import InvalidZetaCertificate
from engine.zeta_principal import principal_part_record
from tests.cli_support import ROOT, run_prompt, run_script
from tests.test_separated_zetas import calculate, coefficients


class NewtonFactors(unittest.TestCase):
    def test_chart_integrals_and_saturated_order_lattices(self):
        for f, axes in (("(x+y^2)^2*(x^3+y^4)^3", "xy"),
                        ("(x^2+y^3)*(x^2+2*y^3)", "xy"),
                        ("x*y*z*(x+y)*(y+z)*(z+x^2)", "xyz"),
                        ("x*y*(x^3+y^2+z^3)*(x^2+y*z)", "xyz"),
                        ("(x+y+z)*(x+2*y+3*z)*(x+7*y+5*z)", "xyz"),
                        ("(x+y)^2*(y+z)^3*(z+x)^5", "xyz"),
                        ("(x+y^2)^6*(z+t^2)^4", "xyzt")):
            with self.subTest(f=f):
                chart = calculate(f, axes, separate=False)
                self.assertEqual(chart["status"], "resolved")
                poly = parse(f, list(axes))
                saved = fan_record(poly, list(axes), ["monodromy", "topological"])
                self.assertEqual(saved["engine"], "newton-factors")
                self.assertEqual(saved["monodromy_zeta"]["factors"], chart["monodromy_zeta"]["factors"])
                table = chart["topological_zeta"]
                self.assertEqual(saved["topological_zeta"]["expression"], table["expression"])
                for twist in (1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 15, 16, 20, 24):
                    direct = coefficients((table["numerical_data"], table["strata"]), twist)
                    replayed = coefficients(twisted_terms(saved, poly, twist), 1)
                    self.assertEqual(replayed, direct, twist)

    def test_reject_dependencies_on_smaller_faces_and_subsets(self):
        for f in ("(x+y+z)*(x+y+z^2)", "(x+y+z)*(x+2*y+2*z)*(x-y)^2",
                  "(x+y+z)*(x+2*y+3*z)*(2*x+3*y+4*z)",
                  "((x+y)^2+z^3)*(x+z)"):
            p = parse(f, list("xyz"))
            self.assertFalse(_request("zeta_fan", width=3, terms=encode_terms(p), twist="1"), f)

    def test_slice_witness_and_replay(self):
        f = "(x^2+y^3)^2*(y^3+z^5)^3"
        saved = calculate(f)
        self.assertEqual(saved["engine"], "binomial-fibre")
        pole = next(p for p in saved["monodromy_check"]["poles"] if p["value"] == "-5/12")
        self.assertEqual(pole["witness"], "nearby transverse Newton factors")
        self.assertEqual(tuple(pole["transverse"]["parameters"]), ("z",))
        self.assertEqual(principal_part_record(dict(record=saved, at="-5/12", twist=12))["order"], 0)
        saved = calculate("(x^2+y^3)*(y^3+z^5)*(x+y+z)")
        self.assertEqual(saved["engine"], "newton-factors")
        saved["topological_zeta"]["strata"] = []
        saved["monodromy_zeta"]["nearby_strata"] = []
        replay = replay_zetas(dict(record=saved, zetas=["topological"]))
        self.assertTrue(replay["topological_zeta"]["strata"])
        self.assertTrue(replay["monodromy_zeta"]["nearby_strata"])
        for change in ("cones", "factor", "extra", "input", "erase"):
            with self.subTest(change=change):
                bad = deepcopy(saved)
                if change == "cones":
                    bad["fan_certificate"]["cones"] = 0
                elif change == "factor":
                    bad["fan_certificate"]["factors"][0]["multiplicity"] = "17"
                elif change == "extra":
                    bad["power_certificate"] = {}
                elif change == "input":
                    bad["polynomial"] = f + "+x*z"
                else:
                    del bad["fan_certificate"]
                with self.assertRaises(InvalidZetaCertificate):
                    replay_zetas(dict(record=bad, zetas=["topological"]))
                with self.assertRaises(InvalidZetaCertificate):
                    principal_part_record(dict(record=bad, at="-5/12"))

    def test_wide_diagonal_cover_and_rational_coefficient(self):
        m = 2**64+1
        f = f"(x^{m}+y^{m})*(x^{m}+({2**130+3}/7)*y^{m})"
        record = calculate(f, "xy", search="exhaustive")
        self.assertEqual(record["engine"], "newton-factors")
        part = principal_part_record(dict(record=record, at=f"-1/{m}", twist=m))
        self.assertEqual(part["leading_coefficient"], f"-{m-1}/{m}")

    def test_interfaces(self):
        f = "x*y*(x^3+y^2+z^3)*(x^2+y*z)"
        code = f"""x,y,z=coordinates("x","y","z")
f={f}
C=monodromy_check(f)
P=zeta_principal_part(C.resolution, "-5/11", twist=11)
print(C.resolution.engine, P.order, P.leading_coefficient, P.auxiliary)
"""
        expected = "newton-factors 1 1/33 True"
        self.assertIn(expected, run_prompt(code+"quit\n")[1])
        script = run_script(code)
        self.assertEqual((script.stdout, script.stderr), (expected+"\n", ""))
        command = [str(ROOT / "atlas"), "resolve", f, "--vars", "x,y,z", "--zetas-only", "--json", "--compute", "cpu"]
        record = json.loads(subprocess.run(command, capture_output=True, text=True, check=True, timeout=15).stdout)
        self.assertEqual(record["engine"], "newton-factors")
        self.assertEqual(record["monodromy_check"]["status"], "verified")
