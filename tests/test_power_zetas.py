"""Cross-check integration over a coefficient resolution and its replay."""
from copy import deepcopy
import json
import subprocess
import unittest

from engine.monodromy import _request
from engine.point_geometry import encode_terms
from engine.polynomial import parse
from engine.power_zetas import twisted_terms
from engine.resolution_zetas import replay_zetas
from engine.strata import InvalidZetaCertificate
from engine.zeta_principal import principal_part_record
from tests.cli_support import ROOT, run_prompt, run_script
from tests.test_separated_zetas import calculate, coefficients


class PowerFibre(unittest.TestCase):
    def test_compare_to_charts_and_divisibility_twists(self):
        for f, axes in (("x^2*y^2*z+y^5+z^4", "xyz"),
                        ("x^6*y^2*z^2+y^6+z^6", "xyz"),
                        ("x^2*t*y*z+y^3+z^4", "xyzt"),
                        ("(x^2+t^3)*y*z+y^3+z^3", "xyzt"),
                        ("x*y*z*w^2+y^4+z^4+w^6", "xyzw")):
            with self.subTest(f=f):
                charts = calculate(f, axes, separate=False)
                saved = calculate(f, axes)
                self.assertEqual(charts["status"], "resolved")
                self.assertEqual(saved["engine"], "power-fibre")
                self.assertEqual(saved["monodromy_zeta"]["factors"], charts["monodromy_zeta"]["factors"])
                table = charts["topological_zeta"]
                self.assertEqual(saved["topological_zeta"]["expression"], table["expression"])
                polynomial = parse(f, list(axes))
                for twist in (1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 18, 24, 30, 36, 48):
                    direct = coefficients((table["numerical_data"], table["strata"]), twist)
                    replayed = coefficients(twisted_terms(saved, polynomial, twist), 1)
                    self.assertEqual(replayed, direct, twist)

    def test_transverse_character_and_witness(self):
        saved = calculate("x^2*w^2*y*z+y^4+z^6", "xyzw")
        direct = calculate("x^2*y*z+y^4+z^6", separate=False)
        pole = next(p for p in saved["monodromy_check"]["poles"] if p["value"] == "-17/24")
        self.assertEqual(pole["witness"], "nearby power fibre over a coefficient stratum")
        self.assertEqual(pole["transverse"]["stratum"]["multiplicity"], 2)
        nearby = saved["monodromy_zeta"]["nearby_strata"]
        self.assertTrue(any(row["factors"] == direct["monodromy_zeta"]["factors"] for row in nearby))
        unit = calculate("y*z+y^4+z^6", "yz", separate=False)
        self.assertTrue(any(row["model"] == "constant transverse type"
                            and row["factors"] == unit["monodromy_zeta"]["factors"] for row in nearby))

    def test_replay_checks_coefficient_resolution(self):
        f = "(x^2+w^3)^2*y*z+y^6+z^10"
        saved = calculate(f, "xyzw")
        self.assertEqual(saved["power_certificate"]["base"]["variables"], ["x", "w"])
        saved["topological_zeta"]["strata"] = []
        replayed = replay_zetas(dict(record=saved, zetas=["topological"]))
        self.assertTrue(replayed["topological_zeta"]["strata"])
        self.assertEqual(principal_part_record(dict(record=saved, at="-103/180", twist=3))
                         ["leading_coefficient"], "19/45")
        for change in ("chart", "variables", "source", "second", "absent", "mismatch"):
            with self.subTest(change=change):
                bad = deepcopy(saved)
                base = bad["power_certificate"]["base"]
                if change == "chart":
                    base["resolution"]["atlas"][0]["map"]["x"] = "0"
                elif change == "variables":
                    base["variables"].reverse()
                elif change == "source":
                    bad["polynomial"] = f.replace("x^2", "x^4")
                elif change == "second":
                    bad["sum_certificate"] = {}
                elif change == "absent":
                    del bad["power_certificate"]
                else:
                    base["resolution"]["polynomial"] = "x+w"
                with self.assertRaises(InvalidZetaCertificate):
                    replay_zetas(dict(record=bad, zetas=["topological"]))
                with self.assertRaises(InvalidZetaCertificate):
                    principal_part_record(dict(record=bad, at="-103/180"))

    def test_large_exponents_and_coefficients(self):
        n = 2**64+15
        f = f"({2**101+9}/17)*x^2*y*z+y^4+z^{n}"
        saved = calculate(f, search="exhaustive", kinds=["topological"])
        self.assertEqual(saved["engine"], "power-fibre")
        self.assertNotIn("monodromy_zeta", saved)
        part = principal_part_record(dict(record=saved, at=f"-{5*n+4}/{8*n}", twist=8*n))
        self.assertEqual(part["order"], 1)

    def test_unsupported_partitions(self):
        for f in ("x*y*z+y^2+z^2", "x*y*z^2+y^2+z^3", "x*y*z+x^2*y^2*z+y^6+z^6",
                  "x*y*z+y^3+y^4+z^5", "x*y*z+y^5+z^6+y*z", "x*y+y^4+z^5"):
            with self.subTest(f=f):
                p = parse(f, list("xyz"))
                self.assertFalse(_request("zeta_power_base", width=3, terms=encode_terms(p)))

    def test_interfaces(self):
        code = """x, y, z, w = coordinates("x", "y", "z", "w")
f = x^2*w^2*y*z + y^4 + z^6
C = monodromy_check(f)
P = zeta_principal_part(C.resolution, "-17/24", twist=2)
print(C.resolution.engine, P.order, P.leading_coefficient)
"""
        expected = "power-fibre 2 7/72"
        self.assertIn(expected, run_prompt(code+"quit\n")[1])
        script = run_script(code)
        self.assertEqual((script.stdout, script.stderr), (expected+"\n", ""))
        process = subprocess.run([str(ROOT/"atlas"), "resolve", "x^2*w^2*y*z+y^4+z^6", "--vars", "x,y,z,w",
                                  "--zetas-only", "--json", "--compute", "cpu"],
                                 text=True, capture_output=True, check=True, timeout=15)
        record = json.loads(process.stdout)
        self.assertEqual(record["engine"], "power-fibre")
        self.assertEqual(principal_part_record(dict(record=record, at="-17/24", twist=2))["order"], 2)


if __name__ == "__main__":
    unittest.main()
