"""Prime-field parents, four Rees charts, and independent archived replay."""
from copy import deepcopy
import json
import shutil
from pathlib import Path
import subprocess
import tempfile
from textwrap import dedent
import unittest
from unittest.mock import patch
from urllib.request import Request, urlopen

from engine.finite_fields import GF
from engine.resolution_complex import dual_complex
from engine.session import new_session
from engine.session_help import algebra_value_help
from engine.session_values import Resolution
from engine.worker import evaluate
from tests.cli_support import ROOT, run_prompt, run_script
from tests.http_support import endpoint


REQUEST = {"polynomial": "y^2-x^3", "variables": ["x", "y"], "characteristic": 2}


class PrimeCuspTests(unittest.TestCase):
    def record(self, **options):
        status, record = evaluate(dict(REQUEST, **options))
        self.assertEqual(status, 200, record)
        return record

    def test_field_and_ring_at_prompt_and_in_script(self):
        source = dedent('''\
            k = GF(2)
            R = ring("x","y", coeffs=k)
            f = y^2-x^3
            Z = resolve(f)
            C = Z.chart("C2")
            E = Z.divisor("E3")
            s,t = C.coordinates
            print(k.order, R.coeffs.characteristic, k.coordinates, R == f.parent)
            print(C.pullback(f) == s^2*t^6*(1+s), C.pullback(f).multiplicity(E.equation_in(C)))
            print(C.parent.coeffs == k, Z.polynomial.parent == R, Z.branches[0].meets)
            print(recompute_dual_complex(Z).cells == Z.dual_complex.cells)
            S = ring("x","y",coeffs=GF(2),fresh=True)
            a,b = R.coordinates
            phi = hom(R,S,images=(x,y))
            print(a == x, phi(f) == y^2-x^3, phi(f).parent == S)
            print((a+b)^18446744073709551616 == a^18446744073709551616+b^18446744073709551616)
            print(polynomial("340282366920938463463374607431768211456*x+y/3",ring=S) == y)
            print(polynomial("1",ring=k)+x == x+1)
            ''')
        expected = ["2 2 () True", "True 6", "True True [E3]", "True", "False True True", "True", "True", "True"]
        script = run_script(source)
        self.assertEqual((script.returncode, script.stderr), (0, ""))
        self.assertEqual(script.stdout.splitlines(), expected)
        status, output, error = run_prompt(source + "quit\n")
        self.assertEqual((status, error), (0, ""))
        self.assertEqual(output.replace("atlas> ", "").strip().splitlines(), expected)

    def test_field_help_bindings_and_failed_declarations(self):
        k = GF(5)
        session = new_session(None)
        list(session.run('k=GF(5)\nS=ring("x","y",coeffs=k)\na=x\n'))
        before = dict(session.variables)
        with patch("engine.finite_fields.kernel_json", side_effect=AssertionError):
            card = algebra_value_help("k", k, session.variables)
        self.assertEqual(session.variables, before)
        self.assertIn("docs/reference/rings.md#prime-fields-and-their-polynomial-rings", card)
        status, output, error = run_prompt("k=GF(5)\nhelp k\nk.characteristic\nk.order\nk.coordinates\nquit\n")
        self.assertEqual((status, error), (0, ""))
        self.assertIn("prime coefficient field GF(5)", output)
        for statement in ('R=ring("x","z",coeffs=k)', "bad=GF(6)", 'bad=polynomial("5/5",ring=S)'):
            with self.assertRaises(ValueError):
                list(session.run(statement))
            self.assertEqual(set(session.variables), set(before))
            self.assertTrue(all(session.variables[name] is value for name, value in before.items()))
        list(session.run('T=ring("x","y",coeffs=k,fresh=True)'))
        with self.assertRaisesRegex(ValueError, "different coordinate spaces"):
            list(session.run('bad=a+x'))
        self.assertTrue(list(session.run('delete_ring(k).names')))

    def test_failed_statement_preserves_the_original_coordinates(self):
        setup = 'R=ring("x","y",coeffs=GF(2))\nf=x^3+y^2\n'
        bad = 'S=ring("x","z",coeffs=GF(3))\n'
        _, output, error = run_prompt(setup + bad + 'print(x.parent == R, f.parent == R)\nquit\n')
        self.assertIn("True True", output)
        self.assertIn("coeffs=GF(3)", error)
        script = run_script(setup + 'print(f.parent == R)\n' + bad + 'print(z)\n')
        self.assertEqual((script.returncode, script.stdout.strip()), (2, "True"))
        self.assertIn("coeffs=GF(3)", script.stderr)

    def test_prime_arithmetic_and_frobenius(self):
        session = new_session(None)
        list(session.run('R = ring("x","y",coeffs=GF(3))'))
        x, y = session.variables["R"].coordinates
        n = 3**64
        self.assertEqual((x + y)**(n+1), (x**n + y**n)*(x+y))
        self.assertEqual(((x+y)**7*x).multiplicity(x+y), 7)
        self.assertEqual((x**n).multiplicity(x), n)
        self.assertEqual((x - 1)/2, 2*x + 1)
        wide_prime = 2**127 - 1
        self.assertEqual(GF(wide_prime).order, wide_prime)
        self.assertEqual(GF(wide_prime**2).characteristic, wide_prime)
        with self.assertRaises(ValueError):
            GF(2*wide_prime)

    @unittest.skipUnless(shutil.which("Singular"), "Singular supplies the independent calculation")
    def test_singular_agreement(self):
        from benchmarks.prime_field_cusp import benchmark
        benchmark(1, 1)

    def test_chart_order_and_geometric_field(self):
        for names in (["x","y"], ["y","x"]):
            record = self.record(variables=names)
            self.assertEqual(record["coefficient_field"], {"kind":"prime", "characteristic":2})
            expected = ["y^4","x*y^3","x^4*y","x^6"] if names[0] == "x" else ["y^4","y^3*x","y*x^4","x^6"]
            self.assertEqual(record["steps"][0]["centre"], expected)
            self.assertEqual([v["total_multiplicity"] for v in dual_complex(record)["vertices"]], [2,3,6])
            loaded = Resolution(record)
            self.assertIs(loaded.polynomial.coeffs, GF(2))
            self.assertEqual(loaded.polynomial.parent.names, tuple(names))
            self.assertIs(Resolution(record, source_polynomial=loaded.polynomial).polynomial, loaded.polynomial)
            with self.assertRaisesRegex(ValueError, "source equation disagree"):
                Resolution(record, source_polynomial=loaded.polynomial + 1)
            self.assertEqual([str(c.strict_transform) for c in loaded.charts], ["s^3*t+1","s+1","s+1","s*t^2+1"])
            self.assertIsNot(loaded.charts[0].parent, loaded.charts[1].parent)
            with self.assertRaises(ValueError):
                loaded.charts[0].pullback(Resolution(record).polynomial)

    def test_independent_rees_chart_replay(self):
        record = self.record()
        from engine.quick_budget import expired
        _, timed_out = expired(REQUEST, 1)
        self.assertIs(Resolution(timed_out).polynomial.coeffs, GF(2))
        with self.assertRaisesRegex(ValueError, "inconclusive"):
            Resolution(dict(timed_out, dual_complex=record["dual_complex"]))
        without_cache = dict(record)
        del without_cache["dual_complex"]
        self.assertEqual(dual_complex(without_cache), record["dual_complex"])
        self.assertEqual(Resolution(without_cache).dual_complex.record, record["dual_complex"])
        # A valid change of coordinates on the first chart. Re-running the
        # producer and comparing with its preferred maps would reject this.
        c = record["charts"][0]
        c["map"]["y"] = "s"
        c["ambient_total_transform"] = "s^3*t^3+s^2"
        c["strict_transform"] = "s*t^3+1"
        c["exceptional"][0]["equation"] = "s"
        self.assertEqual(dual_complex(record), record["dual_complex"])
        for path, replacement in (
            (("charts",), record["charts"][:-1]),
            (("charts",1,"pivot_index"), 0),
            (("charts",0,"map","x"), "s"),
            (("charts",0,"strict_transform"), "1"),
            (("charts",2,"ambient_total_transform"), "s^3*t^6"),
            (("steps",0,"centre",1), "x^4*y"),
            (("coefficient_field","characteristic"), 3),
            (("polynomial",), "y^2-x^5"),
            (("dual_complex","cells"), []),
            (("dual_complex","vertices",0,"total_multiplicity"), 0),
            (("branches",0,"point"), [0,0]),
        ):
            with self.subTest(path=path):
                bad = deepcopy(record)
                parent = bad
                for key in path[:-1]:
                    parent = parent[key]
                parent[path[-1]] = replacement
                with self.assertRaises(ValueError):
                    dual_complex(bad)
                with self.assertRaises(ValueError):
                    Resolution(bad)

    def test_cli_http_worker_and_saved_file(self):
        with endpoint() as url:
            request = Request(url.replace("/algebra", "/resolve"), data=json.dumps(REQUEST).encode(),
                              headers={"Content-Type":"application/json"})
            with urlopen(request, timeout=15) as result:
                remote = json.load(result)
        cli = [str(ROOT/"atlas")]
        record = json.loads(subprocess.check_output(cli + ["resolve","y^2-x^3","--vars","x,y",
                                                           "--characteristic","2","--json"]))
        self.assertEqual(record["charts"], remote["charts"])
        with tempfile.TemporaryDirectory() as directory:
            saved = Path(directory)/"cusp.json"
            saved.write_text(json.dumps(remote))
            self.assertEqual(json.loads(subprocess.check_output(cli + ["dual-complex", saved])), record["dual_complex"])
            remote["charts"][1]["exceptional"][0]["equation"] = "s+1"
            saved.write_text(json.dumps(remote))
            bad = subprocess.run(cli + ["dual-complex", saved], capture_output=True)
            self.assertNotEqual(bad.returncode, 0)
        for option in ({"method":"weighted"}, {"monodromy":True},
                       {"polynomial":"x^4+y^2"}, {"characteristic":4}, {"characteristic":True}):
            self.assertEqual(evaluate(dict(REQUEST, **option))[0], 400)
