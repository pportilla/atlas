"""Independent geometric and interface checks for separated zeta integrals."""
from copy import deepcopy
from fractions import Fraction
import json
import subprocess
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from engine.monodromy import _request, numerical_rows, stratum_rows
from engine.polynomial import InputError, parse
from engine.resolution_help import resolution_help, resolution_topics
from engine.resolution_zetas import replay_zetas
from engine.resolve import resolve
from engine.separated_zetas import twisted_terms
from engine.session_values import Resolution
from engine.strata import InvalidZetaCertificate
from engine.zeta_principal import principal_part_record, zeta_principal_part
from tests.cli_support import ROOT, run_prompt, run_script
from tests.http_support import endpoint


def calculate(f, variables="xyz", *, separate=True, kinds=None, search="quick"):
    options = {} if kinds is None else dict(zetas=kinds)
    return resolve(dict(polynomial=f, variables=list(variables), search=search, compute="cpu",
                        zetas_only=separate, monodromy=True, **options))


def coefficients(table, twist):
    data, strata = table
    inputs = dict(data=numerical_rows(data), strata=stratum_rows(strata))
    candidates = _request("poles", poles=[], factors=[], **inputs)["candidates"]
    result = {}
    for candidate in candidates:
        at = candidate["value"]
        expansion = _request("zeta_principal_part", **inputs, at=at, twist=str(twist))
        if expansion["order"]:
            result[at] = expansion["coefficients"][:expansion["order"]]
    return result


class SeparatedZetas(unittest.TestCase):
    def test_compare_to_full_chart_integrals_and_twists(self):
        for source, axes in (("x^2+y^2+z^2", "xyz"), ("(x^2+y^3)^2+z^2", "xyz"),
                             ("x^2*y^3+z^2+t^3", "xyzt"), ("x^3*y+x*y^3+t^2*z+z^3", "xyzt"),
                             ("x^2*y^2+z^2*t^2+u^2*v^2", "xyztuv")):
            with self.subTest(source=source):
                product = calculate(source, axes)
                charts = calculate(source, axes, separate=False)
                self.assertEqual(product["engine"], "separated-sum")
                self.assertEqual(charts["status"], "resolved")
                self.assertEqual(product["monodromy_zeta"]["factors"], charts["monodromy_zeta"]["factors"])
                top = charts["topological_zeta"]
                self.assertEqual(product["topological_zeta"]["expression"], top["expression"])
                self.assertTrue(all(v["auxiliary"] for v in product["topological_zeta"]["numerical_data"]))
                polynomial = parse(source, list(axes))
                for twist in (1, 2, 3, 4, 6, 12):
                    direct = coefficients((top["numerical_data"], top["strata"]), twist)
                    combined = coefficients(twisted_terms(product, polynomial, twist), 1)
                    self.assertEqual(combined, direct, twist)

    def test_published_suspension_twists(self):
        # Artal Bartolo et al., arXiv:2604.24523, Example 5.15.
        record = calculate("x^5+y^6+z^10", kinds=["topological"])
        self.assertNotIn("monodromy_zeta", record)
        self.assertEqual(record["topological_zeta"]["expression"], "(3*s + 7)/((s + 1)*(15*s + 7))")
        for d, c in ((1, "7/10"), (2, "0"), (3, "2/5"), (5, "1/30"),
                     (6, "2/5"), (10, "-1/6"), (15, "7/30"), (30, "7/30")):
            part = principal_part_record(dict(record=record, twist=d, at="-7/15"))
            self.assertEqual(part["leading_coefficient"], c)
            self.assertTrue(part["auxiliary"])

    def test_replay_reconstructs_both_outputs_and_checks_each_summand(self):
        record = calculate("x*y*(x+y)+z^4", kinds=["monodromy"])
        self.assertEqual(record["status"], "zetas_computed")
        self.assertNotIn("topological_zeta", record)
        expected = record["monodromy_zeta"]["factors"]
        record["monodromy_zeta"]["factors"] = []
        replay = replay_zetas(dict(record=record, zetas=["topological"]))
        self.assertEqual(replay["monodromy_zeta"]["factors"], expected)
        self.assertEqual(replay["topological_zeta"]["status"], "computed")
        for key in ("polynomial", "resolution", "variables", "monomial", "missing", "chart", "source"):
            with self.subTest(key=key):
                bad = deepcopy(record)
                parts = bad["sum_certificate"]["summands"]
                if key == "polynomial":
                    parts[0][key] = "x^2"
                elif key == "resolution":
                    parts[0][key]["polynomial"] = "y^2"
                elif key == "variables":
                    parts[0][key].reverse()
                elif key == "monomial":
                    parts[1]["polynomial"] = "z^5"
                elif key == "missing":
                    parts.pop()
                elif key == "chart":
                    parts[0]["resolution"]["atlas"][0]["map"]["x"] = "0"
                else:
                    bad["polynomial"] = "x*y*(x+y)+z^5"
                with self.assertRaises(InvalidZetaCertificate):
                    replay_zetas(dict(record=bad, zetas=["topological"]))

    def test_wide_slope_and_missing_block_leave_no_spurious_answer(self):
        n = 2**64+17
        source = f"({2**130+3}/7)*x^{n}*y^{n}+z^3+t^2"
        record = calculate(source, "xyzt", search="exhaustive", kinds=["topological"])
        at = -Fraction(1, n)-Fraction(5, 6)
        answer = principal_part_record(dict(record=record, at=str(at)))
        self.assertEqual(answer["order"], 2)
        with patch("engine.separated_zetas._resolve_block", return_value=None):
            full = calculate("x*y*(x+y)+z^3")
        self.assertEqual(full["status"], "resolved")
        self.assertNotIn("sum_certificate", full)


class PrincipalParts(unittest.TestCase):
    def test_expansion_includes_derivatives_and_cancellation(self):
        record = calculate("x^2*y^2*z^3", separate=False)
        answer = principal_part_record(dict(record=record, at="-1/2"))
        self.assertEqual(answer["coefficients"], ["-3", "-1/2"])
        group, = answer["groups"]
        self.assertEqual(len(group["components"]), 2)
        row, = group["strata"]
        self.assertEqual(len(row["components"]), 3)
        self.assertEqual(row["coefficients"], answer["coefficients"])
        twisted = principal_part_record(dict(record=record, at="-1/2", twist=2))
        self.assertEqual((twisted["order"], twisted["groups"]), (0, []))
        record = calculate("y^2-x^5", "xy")
        cancelled = principal_part_record(dict(record=record, at="-4/5"))
        self.assertEqual((cancelled["maximum_order"], cancelled["order"], cancelled["coefficients"]),
                         (1, 0, ["0"]))
        for options in (dict(at=0.25), dict(at="1/0"), dict(at=True),
                        dict(at=0, twist=False), dict(at=0, twist=0), dict(at=0, twist="3")):
            with self.assertRaises(InputError):
                principal_part_record(dict(record=record, **options))

    def test_saved_help_and_ownership(self):
        record = calculate("y^2-x^3", "xy")
        resolution = Resolution(record)
        part = zeta_principal_part(resolution, Fraction(-5, 6))
        self.assertIs(part.resolution, resolution)
        self.assertEqual(part.record["leading_coefficient"], Fraction(5, 3))
        part.record["groups"].clear()
        self.assertTrue(part.record["groups"])
        names = {"Z": resolution, "A": part, "B": part}
        with patch("engine.zeta_principal._request", side_effect=AssertionError), \
                patch("engine.session_values.Resolution._zeta_pair", side_effect=AssertionError):
            for name in ("A", "B"):
                card = resolution_help(name, names)
                self.assertIn(f"{name} is the principal part at -5/6 for Z", card)
                self.assertIn("#laurent-coefficients", card)
                self.assertIn(f"{name}.groups", resolution_topics(names))
        self.assertIsNone(resolution._computed_zetas)

    def test_prompt_script_help_and_deletion(self):
        code = ('x,y=coordinates("x","y",coeffs=QQ)\nR=resolve(y^2-x^3)\n'
                'P=zeta_principal_part(R,"-5/6")\nA=P\nprint(A.order,A.leading_coefficient,A.resolution==R)\n'
                'print(A.groups[0].components,A.groups[0].coefficients[0])\n'
                'u,v=coordinates("u","v",fresh=True)\nB=zeta_principal_part(resolve(u*v),-1)\n')
        status, out, err = run_prompt(code+"help A\nhelp P.groups\nhelp zeta_principal_part\n:workspace\nquit\n")
        self.assertEqual((status, err), (0, ""))
        for fragment in ("A is the principal part", "zeta principal part", "zeta_principal_part(resolution, at",
                         "P.groups[0].strata", "#laurent-coefficients"):
            self.assertIn(fragment, out)
        script = run_script(code+'print(delete_ring(x.parent).names)\nprint(B.order)\n')
        self.assertEqual((script.returncode, script.stderr), (0, ""))
        self.assertIn("1 5/3 True", script.stdout)
        self.assertIn("['E3'] 5/3", script.stdout)
        self.assertIn("'P', 'A'", script.stdout)
        self.assertTrue(script.stdout.endswith("2\n"))

    def test_shared_cli_worker_http_and_replay(self):
        n = 2**65+29
        record = calculate(f"x^{n}*y^{n}", "xy", separate=False, search="exhaustive")
        record["topological_zeta"]["strata"] = []
        request = dict(record=record, at=f"-1/{n}", twist=n)
        answer = principal_part_record(request)
        self.assertEqual(answer["coefficients"], ["0", f"1/{n*n}"])
        process = subprocess.run([str(ROOT/"atlas"), "zeta-principal-part", "-", f"--at=-1/{n}",
                                  "--twist", str(n), "--json"], input=json.dumps(record), text=True,
                                 capture_output=True, check=True, timeout=15)
        self.assertEqual(json.loads(process.stdout), answer)
        with endpoint() as url:
            api = url.removesuffix("/algebra")+"/zeta-principal-part"
            def send(payload):
                return urlopen(Request(api, data=json.dumps(payload).encode(),
                                       headers={"Content-Type": "application/json"}), timeout=15)
            with send(request) as reply:
                self.assertEqual(json.load(reply), answer)
            with self.assertRaises(HTTPError) as failure:
                send(dict(request, twist=-1))
            self.assertEqual(failure.exception.code, 400)
            failure.exception.close()


if __name__ == "__main__":
    unittest.main()
