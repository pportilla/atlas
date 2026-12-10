"""A prime-field resolution is checked as an ordinary blowup over the whole field."""

from copy import deepcopy
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from urllib.request import Request, urlopen

from engine.finite_fields import GF
from engine.resolve import resolve
from engine.resolution_complex import dual_complex
from engine.session_values import Resolution
from engine.worker import evaluate
from tests.cli_support import ROOT, run_prompt, run_script
from tests.http_support import endpoint


def request(p, names, f, **kw):
    return dict(characteristic=p, variables=list(names), polynomial=f, **kw)


class PrimeResolutionTests(unittest.TestCase):
    def assert_replays(self, record):
        self.assertEqual(record["status"], "resolved")
        self.assertEqual(dual_complex(record), record["dual_complex"])
        uncached = dict(record)
        del uncached["dual_complex"]
        return Resolution(uncached)

    def test_smooth_and_wide_input(self):
        for p, f in [
            (2, "x+y^18446744073709551616"),
            (2**127 - 1, "340282366920938463463374607431768211456*x+y"),
        ]:
            for mode in ("embedded", "intrinsic"):
                record = resolve(request(p, "xyz", f, mode=mode))
                z = self.assert_replays(record)
                self.assertEqual(record["steps"], [])
                self.assertEqual(z.charts[0].parent.coeffs, GF(p))
                if mode == "intrinsic":
                    self.assertFalse(z.charts[0].pullback(z.polynomial))
                else:
                    self.assertTrue(z.charts[0].pullback(z.polynomial))

    def test_wild_quadrics_and_higher_dimension(self):
        for p, variables, f in [(2, "xyz", "z^2+x*y"), (2, "xyzw", "x*y+z*w"), (5, "xyz", "x^2+y^2+z^2")]:
            for mode in ("embedded", "intrinsic"):
                record = resolve(request(p, variables, f, mode=mode))
                z = self.assert_replays(record)
                self.assertEqual(len(z.charts), len(variables))
                self.assertEqual(record["certificate"]["centre"], list(variables))
                if mode == "intrinsic":
                    self.assertTrue(all(not c.pullback(z.polynomial) for c in z.charts))
                    self.assertTrue(all(c.ambient is not c.parent for c in z.charts))
                else:
                    self.assertEqual(
                        record["dual_complex"]["vertices"], [{"id": "E1", "total_multiplicity": 2}]
                    )
                    self.assertTrue(all(c.divisors == z.divisors for c in z.charts))

    def test_newton_shear_and_product(self):
        intrinsic = self.assert_replays(resolve(request(2, "xy", "y^2-x^3", mode="intrinsic")))
        self.assertEqual(len(intrinsic.charts), 4)
        self.assertTrue(all(not c.pullback(intrinsic.polynomial) for c in intrinsic.charts))
        for p, names, f in [(7, "xy", "y^4-x^5"), (3, "xy", "(y-x)^2-x^3"), (3, "xyz", "z^2-x^3")]:
            rec = resolve(request(p, names, f))
            z = self.assert_replays(rec)
            self.assertGreaterEqual(len(z.charts), 4)
            self.assertTrue(all(c.parent.coeffs is GF(p) for c in z.charts))
            if f.startswith("("):
                self.assertEqual(rec["certificate"]["shear"], {"target": 1, "coefficient": 1})
                bad = deepcopy(rec)
                bad["certificate"]["shear"]["coefficient"] = 0
                with self.assertRaises(ValueError):
                    dual_complex(bad)

    def test_frobenius_tangent_hyperplane(self):
        record = resolve(request(2, "xyzw", "(x+y+z)^2+w^3", seconds=3))
        z = self.assert_replays(record)
        self.assertEqual(len(z.charts), 4)
        self.assertEqual(record["certificate"]["shear"], {"target": 2, "offset": "x+y"})
        bad = deepcopy(record)
        bad["certificate"]["shear"]["offset"] = "z"
        with self.assertRaisesRegex(ValueError, "shear"):
            dual_complex(bad)

    def test_noncoordinate_centre_and_chart_ownership(self):
        rec = resolve(request(5, "xyz", "x*(z-y^2)"))
        z = self.assert_replays(rec)
        self.assertEqual(rec["certificate"]["centre"], ["y^2+4*z", "x"])
        self.assertEqual(z.dual_complex.status, "partial")
        c = z.charts[1]
        x, y, v, t = c.coordinates
        self.assertEqual(x * t, y**2 - v)
        self.assertEqual(c.pullback(z.polynomial), -(x**2) * t)
        self.assertIs(c.pullback(z.polynomial).parent, c.parent)
        self.assertEqual(rec["charts"][1]["local_exceptional"], [{"equation": "x", "total_multiplicity": 2}])
        with self.assertRaises(ValueError):
            z.charts[0].pullback(Resolution(rec).polynomial)

    def test_nonrational_singular_points(self):
        # The four geometric crossings have y in F_4 minus F_2.
        f = "x*(x+1)*(y^2+y+1)"
        rec = resolve(request(2, "xy", f))
        self.assert_replays(rec)
        self.assertEqual(set(rec["certificate"]["centre"]), {"x^2+x", "y^2+y+1"})
        # The identity is regular at every F_2-rational point of the curve.
        # Its false smoothness claim fails over the algebraic closure.
        smooth = resolve(request(2, "xy", "x"))
        smooth["polynomial"] = rec["polynomial"]
        smooth["certificate"]["cover"][0][0]["strict"] = rec["polynomial"]
        with self.assertRaisesRegex(ValueError, "cover"):
            dual_complex(smooth)

    def test_two_genuine_principal_opens_cover_the_identity(self):
        rec = resolve(request(2, "xy", "x"))
        patch = rec["certificate"]["cover"][0][0]
        chart = rec["charts"][0]
        rec["certificate"]["cover"] = [[dict(patch, open=h) for h in ("x", "x+1")]]
        rec["charts"] = [
            dict(chart, coordinates=["inv", "x", "y"], ambient_ideal=[equation], id=f"C1.{i}")
            for i, equation in enumerate(("inv*x+1", "inv*x+inv+1"), 1)
        ]
        z = self.assert_replays(rec)
        a, x, _ = z.charts[0].coordinates
        self.assertEqual(a * x, 1)
        rec["certificate"]["cover"][0].pop()
        rec["charts"].pop()
        with self.assertRaisesRegex(ValueError, "cover"):
            Resolution(rec)

    def test_corrupted_resolution_is_rejected(self):
        rec = resolve(request(5, "xyz", "x*(z-y^2)"))
        for path, replacement in (
            (("charts",), rec["charts"][:1]),
            (("certificate", "cover", 1, 0, "orders", 0), 1),
            (("certificate", "cover", 1, 0, "strict"), "1"),
            (("certificate", "cover", 1, 0, "exceptional", 0), "y"),
            (("certificate", "centre", 0), "y"),
            (("charts", 0, "ambient_ideal"), []),
            (("charts", 0, "map", "x"), "0"),
            (("dual_complex", "status"), "complete"),
            (("coefficient_field", "characteristic"), 7),
        ):
            with self.subTest(path=path):
                bad = deepcopy(rec)
                parent = bad
                for key in path[:-1]:
                    parent = parent[key]
                parent[path[-1]] = replacement
                with self.assertRaises(ValueError):
                    Resolution(bad)

    def test_quick_budget_and_invalid_inputs(self):
        difficult = request(5, "xy", "(y^2-x^3)^2-x^7", seconds=0.01)
        result = resolve(difficult)
        self.assertEqual(result["status"], "inconclusive")
        self.assertEqual(result["dual_complex"]["vertices"], [])
        self.assertIs(Resolution(result).polynomial.coeffs, GF(5))
        for p, names, f in [
            (2, "xy", "x^4+y^2"),
            (3, "xy", "0"),
            (5, "xy", "x+1"),
            (6, "xy", "x+y"),
            (2, "xx", "x"),
        ]:
            self.assertEqual(evaluate(request(p, names, f))[0], 400)

    def test_prompt_script_http_cli_and_saved_replay(self):
        source = (
            'R=ring("x","y","z",coeffs=GF(2))\nf=x*y+z^2\n'
            'Y=resolve(f,mode="intrinsic")\nC=Y.chart("C1")\n'
            "print(len(Y.charts),C.pullback(f)==0,C.coordinates.parent==C.parent)\n"
        )
        script = run_script(source)
        self.assertEqual((script.returncode, script.stdout.strip(), script.stderr), (0, "3 True True", ""))
        status, output, error = run_prompt(source + "quit\n")
        self.assertEqual((status, error), (0, ""))
        self.assertIn("3 True True", output)
        with endpoint() as url:
            req = Request(
                url.replace("/algebra", "/resolve"),
                data=json.dumps(request(3, "xy", "y^2-x^3")).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urlopen(req, timeout=15) as result:
                remote = json.load(result)
        cli = [str(ROOT / "atlas")]
        direct = json.loads(
            subprocess.check_output(
                cli + ["resolve", "y^2-x^3", "--vars", "x,y", "--characteristic", "3", "--json"]
            )
        )
        self.assertEqual(remote["charts"], direct["charts"])
        with tempfile.TemporaryDirectory() as directory:
            saved = Path(directory) / "resolution.json"
            saved.write_text(json.dumps(remote))
            self.assertEqual(
                json.loads(subprocess.check_output(cli + ["recompute-dual-complex", saved])),
                remote["dual_complex"],
            )

    @unittest.skipUnless(shutil.which("Singular"), "Singular supplies an independent chart computation")
    def test_singular_agreement(self):
        from benchmarks.prime_resolution import benchmark

        benchmark(1, 1)
