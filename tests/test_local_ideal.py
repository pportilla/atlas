"""First-class fraction-generated ideals and the defining germ checked by replay."""

from copy import deepcopy
import json
import subprocess
import unittest
from unittest.mock import patch
from urllib.request import Request, urlopen

from engine.app import calculate_resolution
from engine.prime_resolution import verify_resolution
from engine.session import new_session
from engine.session_completion import candidates
from engine.session_help import algebra_value_help
from engine.session_values import Resolution
from engine.worker import evaluate
from tests.cli_support import ROOT, run_prompt, run_script
from tests.http_support import endpoint


class LocalIdealTests(unittest.TestCase):
    def test_scopes_parent_and_replay(self):
        for field, c in (("QQ", "1"), ("GF(3)", "2"), ("GF(4)", "K.generator")):
            with self.subTest(field=field):
                session = new_session(calculate_resolution)
                list(session.run(f'''
K = {field}
R = ring("x", "y", "z", coeffs=K, order="lex")
c = {c}
P = ideal(x,y,z,order="lex")
L = localized_ring(P)
I = ideal(z,x*y*(y-c),order="lex")
use_ring(L)
J = L.map(I)
F = ideal(L.fraction(z,y-c), L.map(x*y*(y-c)), order="lex")
G = resolve(I,prime=L)
Z = resolve(J)
W = resolve(F)
'''))
                v = session.variables
                self.assertIs(v["J"].parent, v["L"])
                self.assertIs(v["J"].prime, v["P"])
                self.assertEqual(v["J"].order, "lex")
                self.assertIs(v["Z"].ideal, v["I"])
                self.assertIs(v["Z"].stalk, v["G"].stalk)
                for name, result in (("J", "Z"), ("F", "W")):
                    z = v[result]
                    self.assertIs(z.local_ideal, v[name])
                    self.assertEqual(z.record["charts"], v["G"].record["charts"])
                    self.assertEqual(z.record["steps"], v["G"].record["steps"])
                    saved = json.loads(json.dumps(z.record))
                    with patch("engine.resolve.resolve", side_effect=AssertionError("search on replay")):
                        self.assertEqual(verify_resolution(saved)["scope"], "at_prime")
                        reloaded = Resolution(saved)
                        self.assertIs(reloaded.local_ideal.parent, reloaded.local_ring)
                        self.assertEqual(reloaded.local_ideal.resolution_source(),
                                         (saved["generators"], saved["local_ideal"]))
                self.assertEqual(Resolution(v["G"].record).local_ideal.order, "lex")
                for mutate in (
                    lambda r: r["local_ideal"]["denominators"].pop(),
                    lambda r: r["local_ideal"]["denominators"].__setitem__(0, "x"),
                    lambda r: r["local_ideal"].update(relation_count=1, quotient_order="lex"),
                    lambda r: r.pop("local_ideal"),
                    lambda r: r["charts"].pop(),
                ):
                    record = deepcopy(v["W"].record)
                    mutate(record)
                    with self.assertRaises(ValueError):
                        verify_resolution(record)

    def test_quotient_stalk_and_wide_denominator(self):
        for field in ("QQ", "GF(2)", "GF(4)"):
            session = new_session(calculate_resolution)
            list(session.run(f'''
R = ring("x","y","z",coeffs={field}, order="lex")
P = ideal(x,y,z)
B = ideal(z,order="lex")
O = localized_ring(P,modulo=B)
D = O.domain
u,v,w = D.coordinates
H = O.map(ideal(u*v,ring=D))
J = ideal(O.fraction(x*y,1+{2**75+1}*x^{2**70}))
Z = resolve(J, mode="intrinsic")
M = resolve(H, mode="intrinsic")
T = resolve(ideal(z,x*y),prime=P,mode="intrinsic")
'''))
            v = session.variables
            self.assertIs(v["H"].parent, v["O"])
            for name in ("Z", "M"):
                self.assertEqual(v[name].record["charts"], v["T"].record["charts"])
                record = json.loads(json.dumps(v[name].record))
                self.assertEqual(verify_resolution(record)["status"], "verified")
                restored = Resolution(record).local_ideal
                self.assertEqual(restored.parent.relation_ideal.order, "lex")
                self.assertIs(restored.parent.prime, restored.prime)
                self.assertEqual(restored.resolution_source(), v[name].local_ideal.resolution_source())
            self.assertIn(str(2**70), str(v["Z"].record["local_ideal"]["denominators"]))
            if field == "QQ":
                self.assertIn(str(2**75+1), str(v["Z"].record["local_ideal"]["denominators"]))
            list(session.run("A=localized_ring(P,modulo=ideal(x+y,x))\ns,t,h=A.domain.coordinates"))
            self.assertEqual(v["t"], 0)

    def test_prompt_script_help_and_independent_parents(self):
        setup = '''
R=ring("x","y",coeffs=GF(4))
P=ideal(x,y)
L=localized_ring(P)
use_ring(L)
J=ideal(L.fraction(x,1+y))
empty=ideal()
I=ideal(x)
print(J.parent==L, empty.parent==L, I.parent==R)
print(J.parent,J.generators,J.prime)
print(resolve(empty).dimension)
S=ring("x","y",coeffs=GF(4),fresh=True)
Q=ideal(x,y)
N=localized_ring(Q)
'''
        script = run_script(setup)
        self.assertEqual(script.returncode, 0, script.stderr)
        self.assertIn("True True True", script.stdout)
        self.assertEqual(script.stdout.splitlines()[-1], "2")
        for bad in ("J=ideal(N.map(x),J.generators[0])", "J=L.map(Q)", "J=resolve(J,prime=N)",
                    "J=ideal(x,ring=L)"):
            self.assertNotEqual(run_script(setup + bad).returncode, 0)
            status, out, err = run_prompt(setup + bad + "\nprint(J.parent==L)\nhelp J\n:workspace\nquit\n")
            self.assertTrue(err)
            self.assertEqual(status, 0)
            self.assertIn("atlas> True", out)
            self.assertIn("#ideals-in-local-rings", out)
        s = new_session(None)
        list(s.run('R=ring("x")\nL=localized_ring(ideal(x))\nJ=ideal(L.map(x))'))
        j = s.variables["J"]
        before = dict(s.variables)
        with patch("engine.session_localization.kernel_json", side_effect=AssertionError("computed help")):
            self.assertIn("J.parent", algebra_value_help("J", j, s.variables))
            self.assertIn("J.generators", candidates("J.", s))
        self.assertEqual(s.variables, before)
        list(s.run("delete_ring(L)"))
        self.assertNotIn("J", s.variables)

    def test_polynomial_operations_on_local_coordinates(self):
        setup = 'R=ring("x","y")\nf=y^2-x^3\nL=localized_ring(ideal(x,y))\n'
        good = 'print(milnor_number(f,variables=L.ambient.coordinates).value)'
        for operation in ('milnor_number(f,variables=L.coordinates)',
                          'polynomial("x+y",variables=L.coordinates)'):
            with self.subTest(operation=operation):
                script = run_script(setup + 'f=' + operation)
                self.assertNotEqual(script.returncode, 0)
                self.assertIn("L.ambient.coordinates", script.stderr)
                status, output, error = run_prompt(setup + 'f=' + operation + '\n' + good + '\nquit\n')
                self.assertEqual(status, 0)
                self.assertIn("L.ambient.coordinates", error)
                self.assertIn("atlas> 2", output)
        script = run_script(setup + good)
        self.assertEqual((script.returncode, script.stdout.strip()), (0, "2"), script.stderr)

    def test_denominators_at_nonmaximal_and_nonrational_primes(self):
        for field, p, f, d in (("QQ", "ideal(x,z)", "x*y", "y"),
                               ("GF(4)", "ideal(x,z,y^2+y+K.generator)", "x*(y^2+y+K.generator)", "y")):
            s = new_session(calculate_resolution)
            list(s.run(f'''
K={field}
R=ring("x","y","z",coeffs=K)
P={p}
I=ideal(z,{f})
L=localized_ring(P)
J=ideal(L.map(z),L.fraction({f},{d}))
Z=resolve(J)
T=resolve(I,prime=L)
'''))
            z, target = s.variables["Z"], s.variables["T"]
            self.assertEqual(z.record["charts"], target.record["charts"])
            self.assertEqual(verify_resolution(z.record)["prime_basis"], verify_resolution(target)["prime_basis"])

    def test_http_cli_and_units(self):
        req = dict(variables=list("xyz"), field_order=4, prime=list("xyz"), generators=["z", "x*y"],
                   local_ideal=dict(denominators=["1+x"], relation_count=1, quotient_order="grevlex"))
        with endpoint() as url:
            request = Request(url.replace("/algebra", "/resolve"), json.dumps(req).encode(),
                              {"Content-Type": "application/json"})
            with urlopen(request, timeout=15) as result:
                via_http = json.load(result)
        cli = [str(ROOT / "atlas")]
        raw = subprocess.check_output(cli + ["resolve", "--vars", "x,y,z", "--field-order", "4", "--prime-gen",
                                       "x", "--prime-gen", "y", "--prime-gen", "z", "--local-relation", "z",
                                       "--gen", "x*y", "--denominator", "1+x", "--json"])
        self.assertEqual(json.loads(raw)["charts"], via_http["charts"])
        self.assertEqual(json.loads(subprocess.check_output(cli + ["verify-resolution", "-"], input=raw)),
                         verify_resolution(via_http))
        for params in (dict(prime=None), dict(local_ideal={"denominators": ["1","y"]}),
                       dict(generators=["z","1+x"]), dict(local_ideal={"denominators": None})):
            self.assertEqual(evaluate(dict(req, **params))[0], 400)
