"""Global resolution, geometric chart verification and local scope at public interfaces."""

from copy import deepcopy
import gzip
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch
from urllib.request import Request, urlopen

from engine.finite_fields import GF
from engine.prime_resolution import verify_resolution
from engine.resolve import resolve
from engine.resolution_complex import dual_complex
from engine.session import new_session
from engine.session_algebra import ideal, local_smoothness, localize, membership
from engine.session_help import algebra_value_help
from engine.session_polynomial import coordinates, QQ
from engine.session_values import Resolution
from engine.worker import evaluate
from tests.cli_support import ROOT, run_prompt, run_script
from tests.http_support import endpoint

CONE = dict(variables=list("xyzw"), generators=["x*z+a*y^2", "x*w+a*y*z", "y*w+z^2"], field_order=4)
RATIONAL = dict(variables=list("xyzw"), generators=["x*z-2/3*y^2", "x*w-2/3*y*z", "y*w-z^2"])


class AffineIdealResolutionTests(unittest.TestCase):
    def test_codimension_two_and_independent_replay(self):
        for req, field in ((CONE, GF(4)), (RATIONAL, QQ)):
            with self.subTest(field=field):
                record = resolve(req)
                self.assertEqual(
                    (record["codimension"], record["dimension"], record["certificate"]["centre"]),
                    (2, 2, list("xyzw")),
                )
                self.assertNotIn("origin", record)
                self.assertEqual([c["pivot_index"] for c in record["charts"]], list(range(4)))
                saved = json.loads(json.dumps(record))
                del saved["dual_complex"]
                with patch("engine.resolve.resolve", side_effect=AssertionError("producer called on replay")):
                    report = verify_resolution(saved)
                    z = Resolution(saved)
                self.assertEqual(
                    (report["status"], report["chart_count"], z.scope), ("verified", 4, "global_affine")
                )
                self.assertEqual(dual_complex(saved), record["dual_complex"])
                self.assertIs(z.ideal.coeffs, field)
                self.assertEqual(z.ideal.order, "grevlex")
                c = z.chart("C1")
                self.assertIs(c.strict_ideal.parent, c.ambient)
                self.assertIs(c.pullback(z.ideal).parent, c.parent)
                self.assertEqual(
                    c.pullback(z.ideal).generators, tuple(c.pullback(g) for g in z.ideal.generators)
                )
                intrinsic = Resolution(resolve(dict(req, mode="intrinsic")))
                self.assertTrue(
                    all(not any(c.pullback(intrinsic.ideal).generators) for c in intrinsic.charts)
                )
                self.assertEqual(verify_resolution(intrinsic)["incidence_status"], "partial")

    def test_replay_rejects_changed_geometry_and_scope(self):
        record = resolve(CONE)
        changes = [
            lambda r: r["charts"].pop(),
            lambda r: r["charts"].reverse(),
            lambda r: r["charts"][1]["strict_ideal"].pop(),
            lambda r: r["charts"][0]["ambient_total_transform"].pop(),
            lambda r: r["charts"][2]["map"].update(w="w"),
            lambda r: r["certificate"]["centre"].pop(),
            lambda r: r["certificate"]["empty_pivots"].append(1),
            lambda r: r["generators"].reverse(),
            lambda r: r["coefficient_field"].update(modulus=[1, 0, 1]),
            lambda r: r.update(codimension=3),
            lambda r: r.update(scope="germ_at_origin"),
            lambda r: r.update(origin=[0] * 4),
        ]
        for change in changes:
            saved = deepcopy(record)
            change(saved)
            with self.assertRaises(ValueError):
                verify_resolution(saved)
            with self.assertRaises(ValueError):
                Resolution(saved)
        intrinsic = resolve(
            dict(field_order=4, variables=list("xyz"), generators=["z", "x*y"], mode="intrinsic")
        )
        self.assertEqual(intrinsic["certificate"]["empty_pivots"], [2])
        intrinsic["certificate"]["empty_pivots"] = []
        with self.assertRaises(ValueError):
            verify_resolution(intrinsic)

    def test_scope_and_nonrational_singular_points(self):
        x, y, z = coordinates("x", "y", "z", coeffs=QQ)
        I = ideal(z, x * (y - 1))
        self.assertTrue(local_smoothness(I, point=(0, 0, 0)).value)
        self.assertFalse(local_smoothness(I, point=(0, 1, 0)).value)
        self.assertTrue(membership(x, localize(I, ideal(x, y, z)).contraction).value)
        self.assertFalse(membership(x, I).value)
        germ = resolve(dict(variables=["x", "y"], polynomial="x*(y-1)"))
        self.assertEqual(Resolution(germ).scope, "germ_at_origin")
        legacy = deepcopy(germ)
        del legacy["scope"]
        self.assertEqual(Resolution(legacy).scope, "germ_at_origin")
        with self.assertRaises(ValueError):
            dual_complex(dict(germ, scope="global_affine"))
        for opts, f in (({}, "y-1"), ({"field_order": 4}, "y+a"), ({"field_order": 4}, "y^2+y+a")):
            rec = resolve(dict(variables=list("xyz"), generators=["z", "x*(" + f + ")"], **opts))
            self.assertIn(f, rec["certificate"]["centre"])
            self.assertEqual(verify_resolution(rec)["chart_count"], 3)
            self.assertNotIn("origin", rec)
        for req in (
            dict(CONE, scope="germ_at_origin"),
            dict(CONE, point=[0] * 4),
            dict(RATIONAL, origin=[0] * 4),
            dict(variables=["x", "y"], polynomial="x*y", scope="global_affine"),
        ):
            self.assertEqual(evaluate(req)[0], 400)

    def test_reducedness_dimension_and_wide_input(self):
        for field in ({}, {"characteristic": 3}, {"field_order": 4}):
            for bad in (["1"], ["x*y", "x*z"], ["x*z", "z^2"]):
                with self.assertRaises(ValueError):
                    resolve(dict(variables=list("xyz"), generators=bad, **field))
            point = Resolution(resolve(dict(variables=[], generators=[], **field)))
            self.assertEqual(point.ideal.generators, ())
            self.assertEqual(point.coordinates, ())
            self.assertEqual(point.chart("C1").map, {})
            whole = resolve(dict(variables=list("xyz"), generators=[], **field))
            self.assertEqual((whole["codimension"], whole["charts"][0]["strict_ideal"]), (0, []))
            n = 2**80 + 1
            g = f"x-{n}*y^{n}"
            rec = resolve(dict(variables=list("xyz"), generators=["z", g], **field))
            self.assertEqual(rec["certificate"]["centre"], ["1"])
            self.assertIn(str(n), rec["generators"][1])
            self.assertEqual(verify_resolution(rec)["chart_count"], 1)
        stopped = resolve(dict(CONE, seconds=0.001))
        self.assertEqual(stopped["status"], "inconclusive")
        self.assertEqual(Resolution(stopped).scope, "global_affine")
        self.assertFalse(Resolution(stopped).charts)

    def test_live_parent_help_and_scripts(self):
        source = """
K=GF(4)
a=K.generator
R=ring("x","y","z","w",coeffs=K, order="lex")
I=ideal(x*z+a*y^2,x*w+a*y*z,y*w+z^2,order="lex")
Z=resolve(I,scope="global_affine")
C=Z.chart("C1")
print(Z.ideal==I,Z.ideal.parent==R,C.strict_ideal.parent==C.ambient,verify_resolution(Z.record).chart_count)
S=ring("x","y","z","w",coeffs=K,fresh=True)
phi=hom(R,S,images=(x,y,z,w))
J=phi(I)
print(J.parent==S,I.parent==R)
"""
        expected = ["True True True 4", "True True"]
        script = run_script(source)
        self.assertEqual((script.returncode, script.stderr, script.stdout.splitlines()), (0, "", expected))
        status, out, error = run_prompt(
            source + "C.pullback(J)\nprint(I.parent==R,J.parent==S,Z.ideal==I)\nhelp I\nquit\n"
        )
        self.assertEqual(status, 0)
        self.assertIn("different source ring", error)
        self.assertIn("True True True", out)
        self.assertIn("#resolve-an-affine-ideal", out)
        self.assertIn("I.generators", out)
        session = new_session(None)
        list(session.run('R=ring("x","y",coeffs=GF(4))\nI=ideal(x,y)'))
        bindings = session.variables.copy()
        card = algebra_value_help("I", bindings["I"], bindings)
        self.assertIn("#resolve-an-affine-ideal", card)
        list(session.run("I.parent\nI.coeffs\nI.generators"))
        self.assertEqual(bindings, session.variables)
        with self.assertRaises(ValueError):
            list(session.run('S=ring("x","z",coeffs=GF(4))'))
        self.assertEqual(bindings, session.variables)

    def test_cli_http_and_fresh_file(self):
        cli = [str(ROOT / "atlas")]
        with endpoint() as url:

            def post(name, payload):
                req = Request(
                    url.replace("/algebra", "/" + name),
                    json.dumps(payload).encode(),
                    headers={"Content-Type": "application/json"},
                )
                with urlopen(req, timeout=15) as result:
                    return json.load(result)

            remote = post("resolve", CONE)
            checked = post("verify-resolution", remote)
        cmd = cli + [
            "resolve",
            "--vars",
            "x,y,z,w",
            "--field-order",
            "4",
            "--scope",
            "global_affine",
            "--json",
        ]
        for g in CONE["generators"]:
            cmd += ["--gen", g]
        saved = json.loads(subprocess.check_output(cmd))
        self.assertEqual(saved["charts"], remote["charts"])
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "cone.json.gz"
            path.write_bytes(gzip.compress(json.dumps(saved).encode()))
            self.assertEqual(
                json.loads(subprocess.check_output(cli + ["verify-resolution", str(path)])), checked
            )

    @unittest.skipUnless(shutil.which("Singular"), "Singular is required for the independent comparison")
    def test_singular_agrees_on_every_chart(self):
        from benchmarks.affine_ideal_resolution import benchmark

        for rational in (False, True):
            self.assertEqual(len(benchmark(1, 1, rational=rational)), 3)
