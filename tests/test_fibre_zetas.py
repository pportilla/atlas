"""Cross-check binomial integration against resolution charts and replay."""
from copy import deepcopy
import json
import subprocess
import unittest

from engine.fibre_zetas import twisted_terms
from engine.monodromy import _request
from engine.point_geometry import encode_terms
from engine.polynomial import parse
from engine.resolution_zetas import replay_zetas
from engine.strata import InvalidZetaCertificate
from engine.zeta_principal import principal_part_record
from tests.cli_support import ROOT, run_prompt, run_script
from tests.test_separated_zetas import calculate, coefficients


class BinomialFibre(unittest.TestCase):
    def test_degree_split_matches_embedded_chart_outputs(self):
        for f in ("x*y^2*z^2+y^5+z^5+x^18", "x^2*y^2*z^2+y^5+z^5+x^10*y^11",
                  "x^3*y+x^2*z^2+z^5+y^21*(1+x)"):
            with self.subTest(f=f):
                charts = calculate(f, separate=False)
                self.assertEqual(charts["status"], "resolved")
                saved = calculate(f)
                proof = saved["fibre_certificate"]
                self.assertEqual(proof["split"], "degree")
                self.assertEqual(proof["base"]["variables"], list("xyz"))
                self.assertEqual(saved["monodromy_zeta"]["factors"], charts["monodromy_zeta"]["factors"])
                table = charts["topological_zeta"]
                self.assertEqual(saved["topological_zeta"]["expression"], table["expression"])
                for twist in (1, 2, 3, 5, 6, 9, 12, 18):
                    direct = coefficients((table["numerical_data"], table["strata"]), twist)
                    replayed = coefficients(twisted_terms(saved, parse(f, list("xyz")), twist), 1)
                    self.assertEqual(replayed, direct, twist)

    def test_split_replay_and_wide_degree(self):
        n = 2**64+15
        f = f"x^3*y+x^2*z^2+z^5+({2**100+27}/19)*y^{n}"
        record = calculate(f, search="exhaustive", kinds=["topological"])
        self.assertEqual(record["fibre_certificate"]["split"], "degree")
        at = f"-{8*n+10}/{15*n}"
        self.assertEqual(principal_part_record(dict(record=record, at=at))["order"], 1)
        replayed = replay_zetas(dict(record=record, zetas=["topological"]))
        self.assertEqual(record["topological_zeta"]["expression"], replayed["topological_zeta"]["expression"])
        for change in ("split", "variable", "source", "chart"):
            with self.subTest(change=change):
                bad = deepcopy(record)
                proof = bad["fibre_certificate"]
                if change == "split":
                    proof["split"] = "unknown"
                elif change == "variable":
                    proof["variable"] = "x"
                elif change == "source":
                    bad["polynomial"] = f"x^3*y+x^2*z^2+z^7+y^{n}"
                else:
                    proof["base"]["resolution"]["atlas"][0]["map"]["x"] = "0"
                with self.assertRaises(InvalidZetaCertificate):
                    replay_zetas(dict(record=bad, zetas=["topological"]))

    def test_compare_full_resolutions_and_divisibility_twists(self):
        for f, axes in (("x^2+y^3+z^2*(x+y)", "xyz"),
                        ("(x^2+y^3+z^2*(x+y))^2", "xyz"),
                        ("x^2*z*(y^2+x*z^3)^3", "xyz"),
                        ("z^2*(x^3*y+x*y^2*z^4)*(x-y)^2", "xyz"),
                        ("(x+y)*(x^2+y^2*z^3)", "xyz"),
                        ("x*y+x*z+y*z+z*t^3", "xyzt"),
                        ("x*y*(x^2+z^2*t^2)^2", "xyzt")):
            with self.subTest(f=f):
                charts = calculate(f, axes, separate=False)
                saved = calculate(f, axes)
                self.assertEqual(charts["status"], "resolved")
                self.assertEqual(saved["engine"], "binomial-fibre")
                self.assertEqual(saved["monodromy_zeta"]["factors"], charts["monodromy_zeta"]["factors"])
                table = charts["topological_zeta"]
                self.assertEqual(saved["topological_zeta"]["expression"], table["expression"])
                for twist in (1, 2, 3, 4, 6, 8, 12):
                    direct = coefficients((table["numerical_data"], table["strata"]), twist)
                    replayed = coefficients(twisted_terms(saved, parse(f, list(axes)), twist), 1)
                    self.assertEqual(replayed, direct, twist)

    def test_nearby_axis_and_unmodified_base_coordinates(self):
        record = calculate("x*y*(x^2*z+y^3+t^3)*(x-y+t)", "xyzt")
        self.assertEqual(record["engine"], "binomial-fibre")
        trans = calculate("x*y*(x^2+y^3+t^3)*(x-y+t)", "xyt", separate=False)
        self.assertEqual(trans["status"], "resolved")
        rows = record["monodromy_zeta"]["nearby_strata"]
        self.assertTrue(any(r.get("parameters") == ["z"] and r.get("coordinates") == ["x","y","t"]
                            and r["factors"] == trans["monodromy_zeta"]["factors"] for r in rows))
        self.assertEqual(record["monodromy_check"]["status"], "verified")
        self.assertEqual(record["monodromy_zeta"]["factors"], [])

    def test_branch_multiplicity_shown_alongside_transverse_evidence(self):
        record = calculate("(x+y^2)^6*(z+t^2)^4", "xyzt")
        self.assertEqual(record["engine"], "binomial-fibre")
        pole = next(p for p in record["monodromy_check"]["poles"] if p["value"] == "-1/4")
        self.assertEqual(pole["witness"], "nearby smooth component")
        self.assertEqual(pole["witness_multiplicity"], 4)
        strata = record["monodromy_zeta"]["nearby_strata"]
        models = {strata[m["stratum_index"]]["model"] for m in pole["nearby_matches"]}
        self.assertEqual(models, {"constant transverse type", "smooth component"})

    def test_replay_recomputes_orders_and_rejects_damaged_evidence(self):
        record = calculate("(x^2+y^3+z^2*(x+y))^2")
        before = record["topological_zeta"]["expression"]
        record["topological_zeta"]["strata"] = []
        record["monodromy_zeta"]["factors"] = []
        replay = replay_zetas(dict(record=record, zetas=["topological"]))
        self.assertEqual(replay["topological_zeta"]["expression"], before)
        self.assertTrue(replay["monodromy_zeta"]["factors"])
        for action in ("erase", "axis", "map", "variables", "base", "mixed", "middle", "endpoint"):
            with self.subTest(action=action):
                bad = deepcopy(record)
                proof = bad["fibre_certificate"]
                base = proof["base"]
                if action == "erase":
                    del bad["fibre_certificate"]
                elif action == "axis":
                    proof["variable"] = "w"
                elif action == "map":
                    base["resolution"]["atlas"][0]["map"]["x"] = "0"
                elif action == "variables":
                    base["variables"].reverse()
                elif action == "base":
                    base["resolution"]["polynomial"] = "x^2"
                elif action == "mixed":
                    bad["sum_certificate"] = {}
                elif action == "middle":
                    bad["polynomial"] = "(x^2+y^3+z^2*(x+y))^2+x*z^2"
                elif action == "endpoint":
                    bad["polynomial"] = "(x^2+y^4+z^2*(x+y))^2"
                with self.assertRaises(InvalidZetaCertificate):
                    replay_zetas(dict(record=bad, zetas=["topological"]))
                with self.assertRaises(InvalidZetaCertificate):
                    principal_part_record(dict(record=bad, at="-7/12"))

    def test_gaps_and_wrong_coefficients_do_not_pass_the_power_test(self):
        for f in ("x^2+x*y*z^2+y^2*z^6", "x^2+x*y*z^2+y^2*z^4", "x^2+x*y*z+y^2*z^2+z^5"):
            choices = _request("zeta_fibres", width=3, terms=encode_terms(parse(f,list("xyz"))))
            self.assertNotIn(2, [item["axis"] for item in choices])

    def test_wide_exponents_and_large_scalars(self):
        n = 2**64+13
        f = f"({2**100+21}/17)*x^{n}*y^3*(1+x*z^{n+9})^2"
        result = calculate(f, search="exhaustive", kinds=["topological"])
        self.assertEqual(result["engine"], "binomial-fibre")
        self.assertNotIn("monodromy_zeta", result)
        part = principal_part_record(dict(record=result,at=f"-1/{n}"))
        self.assertEqual(part["coefficients"], [f"1/{n-3}"])
        self.assertEqual(principal_part_record(dict(record=result, at=f"-1/{n}", twist=n))["order"], 0)

    def test_interfaces(self):
        code = """x, y, z = coordinates("x", "y", "z")
f = (x^2 + y^3 + z^2*(x+y))^2
C = monodromy_check(f)
P = zeta_principal_part(C.resolution, "-7/12", twist=2)
print(C.resolution.engine, P.order, P.leading_coefficient, P.auxiliary)
"""
        self.assertIn("binomial-fibre 1 -7/3 True", run_prompt(code+"quit\n")[1])
        script = run_script(code)
        self.assertEqual((script.stdout, script.stderr), ("binomial-fibre 1 -7/3 True\n", ""))
        process = subprocess.run([str(ROOT/"atlas"), "resolve", "(x^2+y^3+z^2*(x+y))^2",
                                  "--vars", "x,y,z", "--zetas-only", "--json", "--compute", "cpu"],
                                 text=True, capture_output=True, check=True, timeout=15)
        record = json.loads(process.stdout)
        self.assertEqual(record["engine"], "binomial-fibre")
        part = principal_part_record(dict(record=record, at="-7/12", twist=2))
        self.assertEqual(part["leading_coefficient"], "-7/3")


if __name__ == "__main__":
    unittest.main()
