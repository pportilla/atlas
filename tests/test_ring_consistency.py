"""Ring identity, order and grading across repeated calls, workers and replay."""

import gc
import json
import shlex
import unittest
import weakref
from concurrent.futures import ThreadPoolExecutor
from textwrap import dedent
from unittest.mock import patch

from engine.algebra import calculate_algebra, dispatch
from engine.session import new_session
from engine.session_completion import candidates
from engine.session_help import algebra_help_values, algebra_value_help
from tests.cli_support import run_prompt, run_script, shell
from tests.http_support import endpoint, post


def replay(value):
    session = new_session(None)
    list(session.run(value.record["replay"]["script"].split("\nprint")[0]))
    return session.variables["result"]


class RingConsistencyTests(unittest.TestCase):
    def check_session(self, source, expected):
        source = dedent(source).strip() + "\n"
        run = run_script(source)
        self.assertEqual((run.returncode, run.stderr, run.stdout.splitlines()), (0, "", expected))
        status, out, err = run_prompt(source + "quit\n")
        self.assertEqual((status, err, out.replace("atlas> ", "").strip().splitlines()), (0, "", expected))

    def test_repeat_map_germ_after_redeclaring_and_switching_parents(self):
        self.check_session('''
            R = ring("t", order="lex", grading=(2,))
            f = t^2
            c = ae_codimension(f,t^3)
            R = ring("t", coeffs=QQ, order="lex", grading=[2])
            d = ae_codimension([t^2,t^3], compute="cpu")
            print(c == d, c.value, c.ambient == R, d.ambient == R, d.result.ring.grading)
            S = ring("t", fresh=True)
            selected = use_ring(S)
            print(ae_codimension(f, f^2).ambient == R, ae_codimension(0,0).ambient == S)
            print(ae_codimension([0,0]).finite, ae_codimension(0,variables=R.variables).ambient == R)
            print(milnor_number(0).ambient == S, tjurina_number(0).ambient == S)
            print(local_jacobian_algebra(0).ambient == S, factor(1).ambient == S, gcd(0,0).parent == S)
            q = polynomial("1",ring=QQ)
            print(polynomial_arithmetic("add",q,1).parent == QQ)
            wide = ae_codimension((2^140+7)*t^(2^70+5))
            print(wide.value == 2^70+3, wide.ambient == S)
        ''', ["True 1 True True ['2']", "True True", "False True", "True True", "True True True",
              "True", "True True"])

    def test_failed_redeclaration_and_foreign_components_leave_the_prompt_intact(self):
        setup = 'R = ring("t")\nc = ae_codimension(t^2,t^3)\nu = coordinates("t",fresh=True)\n'
        conflict = 'S = ring("t", order="lex", grading=(3,))\n'
        mixed = 'c = ae_codimension(t^2, u^3)\n'
        for command, diagnostic in ((conflict, "coordinates('t', order='lex', grading=(3,))"),
                                    (mixed, "different coordinate spaces")):
            failed = run_script(setup + command)
            self.assertEqual(failed.returncode, 2)
            self.assertIn(diagnostic, failed.stderr)
        code, out, err = run_prompt(setup + conflict + mixed +
                                   'R = ring("t")\nprint(c.value,t.parent == R,c.ambient == R,u.parent == R)\nquit\n')
        self.assertEqual(code, 0)
        self.assertIn("would replace", err)
        self.assertIn("different coordinate spaces", err)
        self.assertIn("1 True True False", out)

    def test_finite_quotients_are_not_extra_ambient_rings(self):
        self.check_session('''
            A = ring("x",coeffs=GF(7))
            B = A.ideal(x^2).quotient_ring
            C = B.ideal(B.variables[0]).quotient_ring
            print(ideal(0).parent == A, ideal([]).parent == A)
            selected = use_ring(C)
            print(ideal().parent == C, ideal(x).parent == A)
            removed = delete_ring(B)
            print(removed.was_active, ideal(1).parent == A, active_ring() == None)
        ''', ["True True", "True True", "True True True"])

    def test_deleted_declarations_release_contexts_and_live_ones_are_reused(self):
        session = new_session(None)
        list(session.run('A = ring("x")\nf = x^2\nI = ideal(f)\nB = I.quotient_ring'))
        parent = weakref.ref(session.variables["A"])
        gc.collect()
        self.assertIs(session.builtins["ring"]("x"), parent())
        list(session.run("removed = delete_ring(A)"))
        gc.collect()
        self.assertIsNone(parent())

    def test_presentation_replay_distinguishes_zero_quotient_from_ambient(self):
        session = new_session(None)
        list(session.run(dedent('''
            A = ring("x",coeffs=GF(7),grading=(2,))
            B = A.ideal().quotient_ring
            L = ring(B,localization=invert(B.variables[0]))
            a = membership(x,A.ideal(x))
            I = B.ideal()
            b = membership(1,I)
            c = membership(1,L.ideal(0))
        ''')))
        self.assertEqual(session.variables["I"].ring, session.variables["b"].result["ring"])
        for key in ("a", "b", "c"):
            with self.subTest(key=key):
                original = session.variables[key]
                restored = replay(original)
                self.assertEqual(restored.result, original.result)
                ring = restored.ambient.domain if key == "c" else restored.ambient
                self.assertEqual(ring.grading, (2,))
                self.assertEqual(ring is ring.ambient, key == "a")
                if key != "a":
                    self.assertIs(ring.map.domain, ring.ambient)
                    self.assertIs(ring.map.codomain, ring)

    def test_lex_normalization_and_derived_presentations(self):
        session = new_session(None)
        list(session.run(dedent('''
            A = ring("x","y", order="lex", grading=(2,3))
            f = 2*x+y^2
            g = gcd(f,f)
            h = gcd(f,f,variables=A.coordinates)
            monic = g == f/2
            I = ideal(x,y)
            B = I.quotient_ring
            J = B.ideal(0)
            E = eliminate(I,x)
            r = resultant(x,y,x)
            selected = use_ring(A)
            s = resultant(2,3,"x")
            t = resultant(2,3,variable=x)
            F = absolute_factor(x^2+y^2)
            p = polynomial_arithmetic("add", F.factors[0].polynomial, 0)
            D = tangent_cone(I)
            T = zariski_tangent_space(I)
        ''')))
        values = session.variables
        self.assertTrue(values["monic"])
        self.assertEqual(values["g"], values["h"])
        self.assertEqual(values["s"].result, values["t"].result)
        self.assertEqual(values["s"].ambient.grading, (3,))
        self.assertIs(values["p"].coeffs, values["F"].coeffs)
        for key in ("g", "h", "B", "J", "E", "r", "F", "p", "D", "T"):
            with self.subTest(key=key):
                value = values[key]
                weights = (3,) if key in ("E", "r") else (2, 3)
                self.assertEqual(value.ambient.order, "lex")
                self.assertEqual(value.ambient.grading, weights)
                self.assertEqual(value.result["ring"]["grading"], list(map(str, weights)))
                restored = replay(value)
                self.assertEqual(restored.result, value.result)
                self.assertEqual(restored.ambient.grading, weights)

    def test_jacobian_ideal_and_replay_keep_ambient_ring(self):
        session = new_session(None)
        list(session.run('A=ring("x","y",order="lex",grading=(2,2))\nJ=jacobian_ring(x^3+y^3)'))
        jacobian = session.variables["J"]
        self.assertIs(jacobian.jacobian_ideal.parent, session.variables["A"])
        self.assertEqual(jacobian.jacobian_ideal.order, "lex")
        value = replay(jacobian)
        self.assertEqual(value.ambient.grading, (2, 2))
        self.assertEqual(value.ambient.order, "lex")
        actual, expected = value.result, jacobian.result
        for result in (actual, expected):
            del result["prepare_seconds"]
        self.assertEqual(actual, expected)

    def test_help_and_completion_follow_lazy_parents_without_projections(self):
        session = new_session(None)
        list(session.run('A=ring("x")\nB=A.ideal(x^2).quotient_ring\nL=localized_ring(ideal(x))'))
        quotient, local = (session.variables[key] for key in ("B", "L"))
        with patch.object(type(quotient), "apply", side_effect=AssertionError("unexpected projection")), \
                patch.object(type(local), "_request", side_effect=AssertionError("unexpected localization")):
            for path in ("x.parent.ideal(", "B.ambient.variables", "B.gens.parent.order", "B.map.domain.order",
                         "B.map.codomain.relations", "L.coordinates.parent.fraction(", "L.domain.variables"):
                self.assertIn(path, candidates(path.rpartition(".")[0] + ".", session))
            self.assertNotIn("map", vars(quotient))
            self.assertNotIn("gens", vars(quotient))
            self.assertNotIn("coordinates", vars(local))
        list(session.run("coords=L.variables"))
        card = algebra_value_help("coords", algebra_help_values(session)["coords"], session.variables)
        self.assertIn("coords.parent.fraction(1)", card)
        list(session.run("coords.parent.fraction(1)"))

    def test_single_successful_basis_publication_and_compute_policy(self):
        from engine import session_algebra
        session = new_session(None)
        list(session.run('R=ring("x","y")\nI=ideal(x^2+y,x*y)\nS=ring("u",coeffs=GF(7))\nJ=S.ideal(u)'))
        ideal = session.variables["I"]
        with patch.object(session_algebra, "_evaluate", side_effect=ValueError("temporary failure")):
            with self.assertRaisesRegex(ValueError, "temporary failure"):
                ideal.standardize()
        self.assertNotIn("_standard_basis", vars(ideal))
        with patch.object(session_algebra, "_evaluate", wraps=session_algebra._evaluate) as worker:
            with ThreadPoolExecutor(4) as pool:
                results = list(pool.map(lambda _: ideal.standardize(), range(8)))
            self.assertEqual(worker.call_count, 1)
            self.assertTrue(all(basis is session_algebra.groebner(ideal) for basis in results))
        explicit = session_algebra.standardize(ideal, compute="cpu")
        self.assertIs(explicit.parent, ideal.parent)
        self.assertEqual(explicit.execution["requested"], "cpu")
        finite = session.variables["J"]
        finite.standardize()
        with self.assertRaisesRegex(ValueError, "cpu or auto"):
            session_algebra.standardize(finite, compute="gpu")

    def test_invalid_presentations_and_reusing_an_http_basis(self):
        with endpoint() as url:
            ring = dict(variables=["x"], grading=[1])
            cases = [
                ("ring-presentation", dict(ring, field={"kind": "other"}), dict(action="standard", generators=[])),
                ("ring-presentation", ring, dict(action="kernel", source_variables=["x"])),
                ("ring-presentation", ring, dict(action="standard", generators=[], symbol="invalid")),
                ("localized-ring", ring, dict(kind="invalid")),
                ("localized-ring", ring, dict(kind="invert", element=2)),
                ("localized-ring", ring, dict(kind="total", quotient_relations="x")),
                ("localized-ring", ring, dict(primes=[None])),
            ]
            for op, parent, params in cases:
                status, error = post(url, op, dict(parameters=params), parent)
                self.assertEqual((status, error["error"]["code"]), (400, "invalid_request"))
            params = dict(action="homogeneous", generators=["x"])
            status, reply = post(url, "ring-presentation", dict(parameters=params), dict(ring, grading=["+01"]))
            self.assertEqual(status, 200, reply)
            self.assertTrue(reply["result"]["value"])
            status, basis = post(url, "groebner", dict(ideal=["x"]), ring)
            self.assertEqual(status, 200, basis)
            operands = dict(basis_ref=basis["basis_ref"], polynomial="x")
            for grading in ([1], ["1"], ["+01"]):
                status, answer = post(url, "membership", operands, dict(ring, grading=grading))
                self.assertEqual(status, 200, answer)
                self.assertTrue(answer["result"]["value"])
            status, error = post(url, "membership", operands, dict(ring, grading=[2]))
            self.assertEqual((status, error["error"]["code"]), (400, "basis_ring_mismatch"))

    def test_graded_codimension_http_worker_and_replay(self):
        ring = {"variables": ["t"], "order": "lex", "grading": [str(2**70+5)]}
        operands = {"components": ["t^2", "t^3"]}
        request = dict(operation="ae-codimension", ring=ring, operands=operands, compute="cpu")
        expected = dispatch(request)["result"]
        self.assertEqual(expected["ring"]["grading"], ring["grading"])
        with endpoint() as url:
            http = post(url, request["operation"], operands, ring, compute="cpu")
        for status, record in (calculate_algebra(request), http):
            self.assertEqual(status, 200, record)
            self.assertEqual(record["result"], expected)
            for run in (shell(shlex.split(record["replay"]["command"])), run_script(record["replay"]["script"])):
                self.assertEqual(run.returncode, 0, run.stderr)
                self.assertEqual(json.loads(run.stdout)["result"], expected)

    def test_lex_binary_ideal_cli_replay(self):
        for operation in ("ideal-sum", "ideal-product"):
            for variables, left, right in (("x,y", "x", "y"), ("", "2", "3")):
                with self.subTest(operation=operation, variables=variables):
                    run = shell(["./atlas", "algebra", operation, "--vars", variables, "--order", "lex",
                                 "--gen", left, "--other-gen", right, "--json"])
                    self.assertEqual(run.returncode, 0, run.stderr)
                    record = json.loads(run.stdout)
                    replay = run_script(record["replay"]["script"])
                    self.assertEqual(replay.returncode, 0, replay.stderr)
                    self.assertEqual(json.loads(replay.stdout)["result"], record["result"])
