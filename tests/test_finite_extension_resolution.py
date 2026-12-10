"""A presented finite field survives arithmetic, blowup charts and a fresh replay."""

from copy import deepcopy
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch
from urllib.request import Request, urlopen

from engine.finite_fields import GF
from engine.resolve import resolve
from engine.resolution_complex import dual_complex
from engine.session import new_session
from engine.session_algebra import polynomial
from engine.session_help import algebra_value_help
from engine.session_polynomial import coordinates
from engine.session_values import Resolution
from engine.worker import evaluate
from tests.cli_support import ROOT, run_prompt, run_script
from tests.http_support import endpoint


class FiniteExtensionTests(unittest.TestCase):
    def test_field_and_ring_at_prompt_and_in_script(self):
        source = """
K=GF(4)
a=K.generator
R=ring("x","y",coeffs=K)
f=y^2+a*x^3
Z=resolve(f)
C=Z.chart("C2")
s,t=C.coordinates
print(K.characteristic,K.degree,K.order,K.modulus,K.coordinates,a.parent==K)
print(a^2+a+1==0, R.coeffs==K, Z.polynomial.parent==R, C.parent.coeffs==K)
print(len(Z.charts), C.pullback(a)==a, C.pullback(f)==s^2*t^6*(1+a*s))
print(recompute_dual_complex(Z).cells==Z.dual_complex.cells)
S=ring("x","y",coeffs=K,fresh=True)
phi=hom(R,S,images=(x,y))
print(phi(f)==y^2+a*x^3, phi(f).parent==S, f.parent==R)
"""
        expected = ["2 2 4 (1, 1, 1) () True", "True True True True", "4 True True", "True", "True True True"]
        script = run_script(source)
        self.assertEqual((script.returncode, script.stderr, script.stdout.splitlines()), (0, "", expected))
        status, out, error = run_prompt(source + "quit\n")
        self.assertEqual((status, error, out.replace("atlas> ", "").strip().splitlines()), (0, "", expected))

    def test_presentations_and_wide_arithmetic(self):
        for size, name, m in [
            (4, "a", [1, 1, 1]),
            (8, "b", [1, 1, 0, 1]),
            (9, "c", [1, 0, 1]),
            ((2**127 - 1) ** 2, "w", [1, 0, 1]),
        ]:
            with self.subTest(size=size):
                k = GF(size, name=name, modulus=m)
                x, y = coordinates("x", "y", coeffs=k)
                a = k.generator
                self.assertEqual(a**size, a)
                self.assertEqual(1 / a * a, 1)
                self.assertEqual(x / a * a, x)
                self.assertEqual(
                    polynomial(f"(x+{name}*y)^{k.characteristic}", ring=x.parent),
                    x**k.characteristic + a**k.characteristic * y**k.characteristic,
                )
                self.assertFalse(sum(c * a**i for i, c in enumerate(m)))
                self.assertEqual(polynomial(f"{size + 1}*x", ring=x.parent), x)
                self.assertEqual((x ** (2**72)).multiplicity(x), 2**72)
        k = GF(4)
        self.assertIs(k, GF(4, modulus=[3, 3, 1]))
        x, y = coordinates("x", "y", coeffs=k)
        f = x + k.generator * y
        self.assertEqual((x * f**7).multiplicity(f), 7)
        self.assertEqual(f ** (2**83), x ** (2**83) + k.generator**2 * y ** (2**83))
        self.assertNotEqual(GF(8, modulus=[1, 1, 0, 1]), GF(8, modulus=[1, 0, 1, 1]))
        for den in ("a^2+a+1", "x+a", "2"):
            with self.assertRaises(ValueError):
                polynomial(f"0/({den})", ring=x.parent)
        with self.assertRaises(ValueError):
            f + GF(4, name="b").generator
        for size, modulus in [(4, [1, 0, 1]), (9, [1, 1]), (6, None), (36, None), (8, [1, 1, 0, 2])]:
            with self.assertRaises(ValueError):
                GF(size, modulus=modulus)

    def test_help_live_parents_and_failed_declarations(self):
        session = new_session(None)
        list(session.run('K=GF(4)\na=K.generator\nR=ring("x","y",coeffs=K)\nf=a*x'))
        saved = session.variables.copy()
        for bad in ('S=ring("x","z",coeffs=K)', 'S=ring("a","u",coeffs=K,fresh=True)'):
            with self.assertRaises(ValueError):
                list(session.run(bad))
            self.assertEqual(saved.keys(), session.variables.keys())
            self.assertTrue(all(session.variables[n] is v for n, v in saved.items()))
        with patch("engine.finite_fields.kernel_json", side_effect=AssertionError):
            for name in ("K", "R"):
                card = algebra_value_help(name, saved[name], session.variables)
                self.assertIn(
                    "docs/reference/rings.md#finite-extension-fields-and-their-polynomial-rings", card
                )
        status, out, error = run_prompt(
            "K=GF(4)\nhelp K\nK.generator\nK.generator.parent\nK.degree\nK.modulus\nK.coordinates\nquit\n"
        )
        self.assertEqual((status, error), (0, ""))
        self.assertIn("finite extension field GF(4)", out)
        self.assertIn("(1, 1, 1)", out)

    def test_replay_checks_presentation_and_chart_identities(self):
        request = dict(field_order=4, variables=["x", "y"], polynomial="y^2+a*x^3")
        record = resolve(request)
        self.assertEqual(record["base_field"], "GF(4)")
        self.assertEqual(record["coefficient_field"], GF(4).declaration)
        self.assertEqual(len(record["charts"]), 4)
        self.assertEqual([v["total_multiplicity"] for v in record["dual_complex"]["vertices"]], [2, 3, 6])
        saved = json.loads(json.dumps(record))
        del saved["dual_complex"]
        z = Resolution(saved)
        self.assertEqual(dual_complex(saved), record["dual_complex"])
        self.assertTrue(all(c.parent.coeffs is GF(4) for c in z.charts))
        for path, replacement in [
            (("coefficient_field", "modulus"), [1, 0, 1]),
            (("coefficient_field", "degree"), 3),
            (("coefficient_field", "order"), 8),
            (("coefficient_field", "characteristic"), 3),
            (("coefficient_field", "generator"), "b"),
            (("polynomial",), "y^2+x^3"),
            (("charts", 1, "ambient_total_transform"), "s"),
            (("certificate", "cover", 1, 0, "strict"), "s+1"),
        ]:
            with self.subTest(path=path):
                bad = deepcopy(saved)
                node = bad
                for index in path[:-1]:
                    node = node[index]
                node[path[-1]] = replacement
                with self.assertRaises(ValueError):
                    Resolution(bad)
        over_prime = resolve(dict(request, polynomial="y^2+x^3"))
        self.assertIs(Resolution(over_prime).polynomial.coeffs, GF(4))
        for options in (
            {"field_order": 6},
            {"characteristic": 2, "field_order": 4},
            {"field_order": 4, "field_modulus": [1, 0, 1]},
            {"coefficient_field": {"kind": "finite_extension"}},
            {"field_generator": "b"},
        ):
            self.assertEqual(evaluate(dict(variables=["x", "y"], polynomial="y", **options))[0], 400)

    def test_deadline_and_source_parent_survive_round_trip(self):
        field = GF(8, name="b", modulus=[1, 1, 0, 1])
        request = dict(
            coefficient_field=field.declaration,
            variables=["x", "y"],
            polynomial="(y^2+b*x^3)^2+x^7",
            seconds=0.001,
        )
        record = resolve(request)
        self.assertEqual(record["status"], "inconclusive")
        loaded = Resolution(json.loads(json.dumps(record)))
        self.assertIs(loaded.polynomial.coeffs, field)
        self.assertEqual(loaded.charts, [])
        x, y = coordinates("x", "y", coeffs=GF(4))
        record = resolve(dict(field_order=4, variables=["x", "y"], polynomial="y^2+a*x^3"))
        with self.assertRaises(ValueError):
            Resolution(record, source_space=x.parent, source_polynomial=y**2 + x**3)
        with self.assertRaises(ValueError):
            Resolution(record, source_space=coordinates("x", "y", coeffs=GF(4, name="b"))[0].parent)

    def test_shears_relations_and_coordinate_collisions(self):
        for q, name in [(4, "s"), (8, "t")]:
            d = dict(
                field_order=q,
                field_generator=name,
                variables=["x", "y"],
                polynomial=f"(y+{name}*x)^2+x^3",
                mode="intrinsic",
            )
            record = resolve(d)
            self.assertIn("offset", record["certificate"]["shear"])
            z = Resolution(record)
            self.assertEqual(len(z.charts), 4)
            self.assertTrue(
                all(name not in c.parent.names and not c.pullback(z.polynomial) for c in z.charts)
            )
        record = resolve(
            dict(
                field_order=9,
                field_generator="ratio0",
                field_modulus=[1, 0, 1],
                variables=["x", "y", "z"],
                polynomial="x*(z-ratio0*y^2)",
                mode="intrinsic",
            )
        )
        z = Resolution(record)
        self.assertEqual(len(z.charts), 2)
        for c in z.charts:
            self.assertIs(c.parent.coeffs, z.polynomial.coeffs)
            self.assertFalse(c.pullback(z.polynomial))
            self.assertNotIn("ratio0", c.parent.names)
        with self.assertRaises(ValueError):
            resolve(dict(field_order=4, variables=["a", "y"], polynomial="y"))
        with self.assertRaises(ValueError):
            resolve(dict(field_order=4, variables=["x", "y"], polynomial="y^2+a*x^2"))

    def test_cli_http_and_saved_replay(self):
        cli = [str(ROOT / "atlas")]
        with endpoint() as url:
            req = Request(
                url.replace("/algebra", "/resolve"),
                data=json.dumps(
                    dict(field_order=4, field_generator="b", variables=["x", "y"], polynomial="y^2+b*x^3")
                ).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urlopen(req, timeout=15) as result:
                remote = json.load(result)
        direct = json.loads(
            subprocess.check_output(
                cli
                + [
                    "resolve",
                    "y^2+b*x^3",
                    "--vars",
                    "x,y",
                    "--field-order",
                    "4",
                    "--field-generator",
                    "b",
                    "--field-modulus",
                    "1,1,1",
                    "--json",
                ]
            )
        )
        self.assertEqual(direct["charts"], remote["charts"])
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "curve.json"
            archive.write_text(json.dumps(direct))
            self.assertEqual(
                json.loads(subprocess.check_output(cli + ["recompute-dual-complex", archive])),
                remote["dual_complex"],
            )

    @unittest.skipUnless(shutil.which("Singular"), "Singular supplies the independent calculation")
    def test_singular_agreement(self):
        from benchmarks.finite_extension_resolution import benchmark

        benchmark(1, 1)
