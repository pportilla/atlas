"""Resolution over a stalk and its independently verifiable neighborhood charts."""

from copy import deepcopy
from fractions import Fraction
import json
from pathlib import Path
import tempfile
import subprocess
import unittest
from unittest.mock import patch
from urllib.request import Request, urlopen

from engine.finite_fields import GF
from engine.prime_resolution import verify_resolution
from engine.resolve import resolve
from engine.session import new_session
from engine.session_algebra import ideal, polynomial
from engine.session_localization import localized_ring
from engine.session_polynomial import coordinates, QQ
from engine.session_values import Resolution
from engine.worker import evaluate
from tests.cli_support import ROOT, run_script, run_prompt
from tests.http_support import endpoint


class PrimeLocalResolutionTests(unittest.TestCase):
    def test_smooth_and_singular_germs_and_replay(self):
        for opts, c in (({}, "1"), ({"characteristic": 3}, "1"), ({"field_order": 4}, "a")):
            with self.subTest(field=opts):
                source = dict(variables=list("xyz"), generators=["z", f"x*(y-{c})"], **opts)
                smooth = resolve(dict(source, prime=list("xyz")))
                singular = resolve(dict(source, prime=["x", f"y-{c}", "z"]))
                self.assertEqual(
                    (smooth["scope"], smooth["steps"], len(smooth["charts"])), ("at_prime", [], 1)
                )
                self.assertNotEqual(smooth["charts"][0]["source_open"], "1")
                self.assertEqual(len(singular["charts"]), 3)
                for record in (smooth, singular):
                    saved = json.loads(json.dumps(record))
                    del saved["dual_complex"]
                    with patch(
                        "engine.resolve.resolve", side_effect=AssertionError("producer called during replay")
                    ):
                        z = Resolution(saved)
                        report = verify_resolution(saved)
                    self.assertEqual(report["prime_basis"], record["certificate"]["prime_basis"])
                    self.assertIs(z.prime.parent, z.ideal.parent)
                    self.assertIs(z.localization_map.domain, z.ideal.parent)
                    self.assertIs(z.localization_map.codomain, z.local_ring)
                    self.assertTrue(all(z.local_ring.map(chart.source_open).unit for chart in z.charts))

    def test_nonclosed_and_nonrational_primes(self):
        req = dict(variables=list("xyz"), generators=["z", "x*(y^2+y+a)"], field_order=4)
        closed = resolve(dict(req, prime=["x", "z", "y^2+y+a"]))
        generic = resolve(dict(req, prime=["x", "z"]))
        self.assertEqual((closed["dimension"], len(closed["charts"])), (1, 3))
        self.assertEqual((generic["dimension"], generic["steps"]), (0, []))
        self.assertEqual(verify_resolution(closed)["status"], "verified")
        for opts in ({}, {"field_order": 4}):
            # A plane and a line have different codimensions. Along the
            # generic point of the line, the plane disappears after inverting x.
            mixed = dict(opts, variables=list("xyz"), generators=["x*y", "x*z"])
            rec = resolve(dict(mixed, prime=["y", "z"]))
            self.assertEqual((rec["codimension"], rec["dimension"], rec["steps"]), (2, 0, []))
            self.assertNotEqual(rec["certificate"]["source_open"], "1")
            self.assertEqual(verify_resolution(rec)["status"], "verified")
            with self.assertRaises(ValueError):
                resolve(dict(mixed, prime=list("xyz")))
            nonreduced = dict(opts, variables=list("xy"), generators=["x*y^2"])
            self.assertEqual(resolve(dict(nonreduced, prime=["x"]))["steps"], [])
            with self.assertRaises(ValueError):
                resolve(dict(nonreduced, prime=["y"]))

    def test_replay_checks_every_chart_over_the_prime(self):
        req = dict(variables=list("xyz"), field_order=4, generators=["z", "x*y*(y+a)"], prime=list("xyz"))
        record = resolve(req)
        restricted = next(i for i, c in enumerate(record["charts"]) if c["source_open"] != "1")
        self.assertEqual(record["charts"][restricted]["source_open"], "y+a")
        for mutate in (
            lambda r: r.update(prime=["y", "z"]),
            lambda r: r.update(scope="global_affine"),
            lambda r: r["certificate"].update(source_open="x"),
            lambda r: r["certificate"]["prime_basis"].pop(),
            lambda r: r["charts"][restricted].update(source_open="y"),
            lambda r: r["charts"][restricted]["blowup_relations"].clear(),
            lambda r: r["charts"][restricted]["strict_ideal"].pop(),
            lambda r: r["charts"][restricted]["map"].update(x="1"),
            lambda r: r["charts"].pop(),
        ):
            bad = deepcopy(record)
            mutate(bad)
            with self.assertRaises(ValueError):
                verify_resolution(bad)
        intrinsic = resolve(dict(req, mode="intrinsic"))
        self.assertTrue(intrinsic["certificate"]["empty_pivots"])
        self.assertEqual(verify_resolution(intrinsic)["status"], "verified")
        for extra in (
            {"prime": ["x*y", "z"]},
            {"prime": ["1"]},
            {"prime": ["x"]},
            {"prime": None},
            {"scope": "global_affine"},
            {"point": [0, 0, 0]},
        ):
            self.assertEqual(evaluate(dict(req, **extra))[0], 400)

    def test_local_ring_fractions_and_quotient_stalk(self):
        for field in (QQ, GF(4)):
            x, y = coordinates("x", "y", coeffs=field)
            P = ideal(x)
            L = localized_ring(P)
            self.assertIs(localized_ring(P), L)
            self.assertIs(L.coordinates.parent, L)
            self.assertIs(L.map.domain, x.parent)
            self.assertIs(L.map.codomain, L)
            self.assertIs(L.map.images, L.coordinates)
            n = 2**72 + 1
            u = L.fraction(y**n + 1, y**n)
            self.assertEqual(u * L.map(y**n), L.map(y**n + 1))
            self.assertEqual((u - u) ** 0, 1)
            self.assertEqual(L.map(y) ** (-4) * L.map(y**4), 1)
            if field is QQ:
                self.assertEqual(L.fraction(n * x, y) / Fraction(n, 3), L.fraction(3 * x, y))
            for invalid in (lambda: L.fraction(1, x), lambda: L.map(y) / L.map(x), lambda: L.map(x) ** -1):
                with self.assertRaises(ValueError):
                    invalid()
            I = ideal(x * y)
            O = localized_ring(P, modulo=I)
            self.assertTrue(O.fraction(y).unit)
            self.assertFalse(O.fraction(x))
            self.assertEqual(O.map(O.domain.coordinates[0]), 0)
            self.assertNotEqual(L.map(x), 0)
            foreign = coordinates("x", "y", coeffs=field)
            with self.assertRaises(ValueError):
                L.map(foreign[0])
            with self.assertRaises(ValueError):
                O.map(x)
            with self.assertRaises(ValueError):
                localized_ring(ideal(x * y))
            with self.assertRaises(ValueError):
                localized_ring(ideal(x * x, y * y))
        # A large-characteristic extension cannot use a crossing-factor proposal as proof of irreducibility.
        k = GF((2**127 - 1) ** 2, name="b", modulus=[1, 0, 1])
        x = coordinates("x", coeffs=k)
        with self.assertRaises(ValueError):
            localized_ring(ideal(x * x + 1))

    def test_twisted_cubic_at_vertex_and_generic_prime(self):
        for opts, c in (({}, "2/3"), ({"field_order": 4}, "a")):
            generators = [f"x*z-({c})*y^2", f"x*w-({c})*y*z", "y*w-z^2"]
            q = dict(variables=list("xyzw"), generators=generators, **opts)
            vertex = verify_resolution(resolve(dict(q, prime=list("xyzw"))))
            generic = verify_resolution(resolve(dict(q, prime=generators)))
            self.assertEqual((vertex["dimension"], vertex["chart_count"]), (2, 4))
            self.assertEqual((generic["dimension"], generic["chart_count"]), (0, 1))

    def test_primality_over_finite_fields_and_empty_prime(self):
        x, y = coordinates("x", "y", coeffs=GF(2))
        # Residue field extensions of coprime degrees are linearly disjoint.
        self.assertTrue(localized_ring(ideal(x * x + x + 1, y**3 + y + 1)).map(x).unit)
        with self.assertRaises(ValueError):
            localized_ring(ideal(x * x + x + 1, y * y + y + 1))
        for opts in ({}, {"field_order": 4}):
            rec = resolve(dict(opts, variables=["x"], generators=[], prime=[]))
            self.assertEqual((rec["dimension"], rec["certificate"]["prime_basis"]), (0, []))
            self.assertEqual(verify_resolution(rec)["status"], "verified")

    def test_saved_prime_order_and_local_chart_parent(self):
        from engine.app import calculate_resolution

        s = new_session(calculate_resolution)
        list(
            s.run(
                'R=ring("x","y","localInv",coeffs=GF(4),order="lex")\nP=ideal(x,y,localInv,order="lex")\n'
                "I=ideal(localInv,x*(y+1))\nZ=resolve(I,prime=P)"
            )
        )
        z = Resolution(json.loads(json.dumps(s.variables["Z"].record)))
        self.assertEqual(z.prime.order, "lex")
        restored = Resolution(z.record, source_prime=s.variables["P"])
        self.assertIs(restored.prime, s.variables["P"])
        self.assertIs(restored.ideal.parent, s.variables["R"])
        chart = z.charts[0]
        self.assertEqual(chart.coordinates.parent.names[0], "localInv_")
        self.assertIs(chart.source_open.parent, z.ideal.parent)
        self.assertEqual(chart.pullback(chart.source_open) * chart.coordinates[0], 1)

    def test_prompt_script_help_and_ownership(self):
        src = """
K=GF(4)
a=K.generator
R=ring("x","y","z",coeffs=K)
I=ideal(z,x*(y+a))
P=ideal(x,y,z)
L=localized_ring(P)
phi=L.map
b=L.fraction(1,y+a)
Z=resolve(I,prime=L)
O=Z.stalk
print(phi.domain==R,phi.codomain==L,b*phi(y+a)==1)
print(Z.prime==P,Z.local_ring==L,verify_resolution(Z.record).status)
print(O.fraction(x)==0,phi(x)==0,O.coordinates.parent==O)
S=ring("x","y","z",coeffs=K,fresh=True)
Q=ideal(x,y,z)
"""
        script = run_script(src)
        self.assertEqual(
            (script.returncode, script.stderr, script.stdout.splitlines()),
            (0, "", ["True True True", "True True verified", "True False True"]),
        )
        code, out, err = run_prompt(
            src
            + "resolve(I,prime=Q)\nprint(I.parent==R,Q.parent==S)\nhelp L\nhelp phi\nhelp b\n:workspace\nquit\n"
        )
        self.assertEqual(code, 0)
        self.assertIn("same ambient", err)
        self.assertIn("True True", out)
        self.assertGreaterEqual(out.count("#resolve-at-a-prime"), 3)
        self.assertIn("→", out)
        s = new_session(None)
        list(s.run('R=ring("x","y")\nP=ideal(x)\nL=localized_ring(P)\nm=L.map\nb=L.fraction(1,y)'))
        list(s.run("delete_ring(L)"))
        self.assertTrue({"R", "P", "x", "y"}.issubset(s.variables))
        self.assertFalse({"m", "b", "L"}.intersection(s.variables))

    def test_http_cli_and_fresh_file(self):
        req = dict(field_order=4, variables=list("xyz"), generators=["z", "x*y*(y+a)"], prime=list("xyz"))
        with endpoint() as url:

            def post(name, payload):
                with urlopen(
                    Request(
                        url.replace("/algebra", "/" + name),
                        json.dumps(payload).encode(),
                        headers={"Content-Type": "application/json"},
                    ),
                    timeout=15,
                ) as result:
                    return json.load(result)

            remote = post("resolve", req)
            report = post("verify-resolution", remote)
        cli = [str(ROOT / "atlas")]
        cmd = cli + ["resolve", "--vars", "x,y,z", "--field-order", "4", "--json"]
        for k, arg in [("generators", "--gen"), ("prime", "--prime-gen")]:
            for f in req[k]:
                cmd.extend([arg, f])
        raw = subprocess.check_output(cmd)
        self.assertEqual(json.loads(raw)["charts"], remote["charts"])
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "local.json"
            path.write_bytes(raw)
            self.assertEqual(
                json.loads(subprocess.check_output(cli + ["verify-resolution", str(path)])), report
            )
