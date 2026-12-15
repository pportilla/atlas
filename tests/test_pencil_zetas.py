"""Cross-check projective pencil integrals against embedded resolutions."""
from copy import deepcopy
import json
import subprocess
import unittest

from engine.monodromy import _request
from engine.pencil_zetas import twisted_terms
from engine.point_geometry import encode_terms
from engine.polynomial import parse
from engine.resolution_zetas import replay_zetas
from engine.strata import InvalidZetaCertificate
from engine.zeta_principal import principal_part_record
from tests.cli_support import ROOT, run_prompt, run_script
from tests.test_separated_zetas import calculate, coefficients


class ProjectivePencil(unittest.TestCase):
    def test_against_chart_integrals_and_order_lattices(self):
        for f, axes, count in (
                ("x^3+x*(y+z)+y^3+z^3", "xyz", 1),
                ("x^5+x^2*y*z+y^3*z+y*z^3", "xyz", 2),
                ("x^6+x^2*(y^2+z^2)+y^8+z^8", "xyz", 0),
                ("x^7+v^8+x^2*v^3*(y+z)+y^5+z^5", "xvyz", 1),
                ("x^6+v^5+x^2*v*(y^2+z^2)+y^5+z^5", "xvyz", 0)):
            with self.subTest(f=f):
                charts = calculate(f, axes, separate=False)
                saved = calculate(f, axes)
                self.assertEqual(charts["status"], "resolved")
                self.assertEqual(saved["engine"], "projective-pencil")
                self.assertEqual(saved["pencil_certificate"]["angular_nodes"], str(count))
                self.assertEqual(saved["monodromy_zeta"]["factors"], charts["monodromy_zeta"]["factors"])
                table = charts["topological_zeta"]
                self.assertEqual(saved["topological_zeta"]["expression"], table["expression"])
                polynomial = parse(f, list(axes))
                for twist in (1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 24, 80, 224):
                    direct = coefficients((table["numerical_data"], table["strata"]), twist)
                    replayed = coefficients(twisted_terms(saved, polynomial, twist), 1)
                    self.assertEqual(replayed, direct, twist)

    def test_projective_directions_and_replay(self):
        f = "x^4+x*(y^2+z^2+w^2)+y^6+z^6+w^6"
        record = calculate(f, "xyzw")
        self.assertEqual(record["pencil_certificate"]["angular_nodes"], "6")
        self.assertEqual(record["topological_zeta"]["expression"],
                         "-(44*s^2 + 27*s - 77)/((s + 1)*(6*s + 7)*(8*s + 11))")
        record["topological_zeta"]["strata"] = []
        verified = replay_zetas(dict(record=record, zetas=["topological"]))
        self.assertEqual(record["monodromy_zeta"]["factors"], verified["monodromy_zeta"]["factors"])
        self.assertTrue(verified["topological_zeta"]["strata"])
        for change in ("count", "partition", "source", "second", "absent"):
            with self.subTest(change=change):
                bad = deepcopy(record)
                if change == "count":
                    bad["pencil_certificate"]["angular_nodes"] = "5"
                elif change == "partition":
                    bad["pencil_certificate"]["projective_axes"] = [2, 1, 3]
                elif change == "source":
                    bad["polynomial"] = f + "+w^7"
                elif change == "second":
                    bad["fibre_certificate"] = {}
                else:
                    del bad["pencil_certificate"]
                with self.assertRaises(InvalidZetaCertificate):
                    replay_zetas(dict(record=bad, zetas=["topological"]))
                with self.assertRaises(InvalidZetaCertificate):
                    principal_part_record(dict(record=bad, at="-7/6"))

    def test_reject_singular_forms_and_higher_contact(self):
        for f in ("x^5+x*y+y*w^3+z^4+y^4", "x^5+x*(y+z)^2+y^6+z^6+w^6",
                  "x^5+x*y+y^6+z^6", "x^5+x^4*y+y^3+z^3+w^3"):
            p = parse(f, list("xyzw"))
            self.assertFalse(_request("zeta_pencil", width=4, terms=encode_terms(p), twist="1"))

    def test_large_power_and_scalar(self):
        n = 2**64+13
        f = f"({2**101+9}/17)*x^{n}+x*(y+z)+y^3+z^3"
        saved = calculate(f, search="exhaustive", kinds=["topological"])
        self.assertEqual(saved["engine"], "projective-pencil")
        self.assertNotIn("monodromy_zeta", saved)
        part = principal_part_record(dict(record=saved, at=f"-{2*n+1}/{2*n}", twist=2*n))
        self.assertEqual(part["leading_coefficient"], f"1/{2*n}")

    def test_interfaces(self):
        code = """x, y, z = coordinates("x", "y", "z")
f = x^3 + x*(y+z) + y^3 + z^3
C = monodromy_check(f)
P = zeta_principal_part(C.resolution, "-7/6", twist=6)
print(C.resolution.engine, P.order, P.leading_coefficient, P.auxiliary)
"""
        expected = "projective-pencil 1 1/6 True"
        self.assertIn(expected, run_prompt(code+"quit\n")[1])
        script = run_script(code)
        self.assertEqual((script.stdout, script.stderr), (expected+"\n", ""))
        process = subprocess.run([str(ROOT/"atlas"), "resolve", "x^3+x*(y+z)+y^3+z^3", "--vars", "x,y,z",
                                  "--zetas-only", "--json", "--compute", "cpu"],
                                 text=True, capture_output=True, check=True, timeout=15)
        record = json.loads(process.stdout)
        self.assertEqual(record["engine"], "projective-pencil")
        self.assertEqual(principal_part_record(dict(record=record, at="-7/6", twist=6))["order"], 1)


if __name__ == "__main__":
    unittest.main()
