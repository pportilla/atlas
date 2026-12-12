"""Public ring fields, ownership, cached predicates and localized arithmetic."""
import json
from concurrent.futures import ThreadPoolExecutor
from textwrap import dedent
import unittest
from unittest.mock import patch

from engine.algebra import calculate_algebra
from engine.session import new_session
from engine.session_completion import candidates
from engine.session_help import algebra_help_values, algebra_value_help
from engine.session_panel import workspace
from tests.cli_support import run_prompt, run_script


def session(source):
    result = new_session(None)
    list(result.run(dedent(source).strip()))
    return result


class RingPresentationTests(unittest.TestCase):
    def test_finite_grevlex_reduced_generators_in_prompt_and_script(self):
        source = dedent('''
            A = ring("x", "y", coeffs=GF(7))
            I = A.ideal(2*x^2, 3*x, x*y)
            G = groebner(I)
            print(A.order, G.generators == (x,), G.parent == A)
            B = A.ideal(x^2+y).quotient_ring
            u,v = B.variables
            J = B.ideal(v)
            print(groebner(J).generators == (v,), groebner(B.ideal(0)).generators == ())
        ''').strip() + '\n'
        expected = ["grevlex True True", "True True"]
        result = run_script(source)
        self.assertEqual((result.returncode, result.stderr, result.stdout.splitlines()), (0, "", expected))
        code, out, err = run_prompt(source + "quit\n")
        self.assertEqual((code, err, out.replace("atlas> ", "").strip().splitlines()), (0, "", expected))

    def test_worker_and_replay_return_reduced_finite_quotient_basis(self):
        request = dict(operation="ring-presentation",
                       ring=dict(field={"kind": "prime", "characteristic": "7"},
                                 variables=["x", "y"], order="grevlex", relations=["x^2+y"]),
                       operands=dict(parameters=dict(action="standardize", generators=["y^2", "2*y"])))
        status, record = calculate_algebra(request)
        self.assertEqual(status, 200, record)
        self.assertEqual(record["result"]["value"], ["y"])
        replay = session(record["replay"]["script"].split("\nprint")[0]).variables["result"]
        self.assertEqual(replay.value, ["y"])

    def test_five_presentations_at_both_entry_points(self):
        source = dedent('''
            A = ring("x")
            I = A.ideal(x^2)
            B = quotient_ring(I)
            L = ring(A, localization=at_primes(A.ideal(x), A.ideal(x-1)))
            U = ring(A, localization=invert(x))
            K = ring(A, localization=total_fractions())
            for T in (A,B,L,U,K):
                print(T.ambient == A, T.variables.parent == T, T.relation_ideal.parent == A, T.coeffs == QQ, T.order, T.grading, T.map.kernel == None)
            print(B.map.compute_kernel() == I, B.map.kernel == I)
            print(L.map(x).unit, L.map(x-1).unit, L.map(x+1).unit)
            print(U.map(x).unit, U.map(x-1).unit, K.map(x-1).unit)
            print(A.map(x) == x, quotient_ring(A.ideal(0)).map(x).representative == x)
        ''').strip() + '\n'
        expected = ["True True True True grevlex (0,) True"] * 5 + [
            "True True", "False False True", "True False True", "True True"]
        result = run_script(source)
        self.assertEqual((result.returncode, result.stderr, result.stdout.splitlines()), (0, "", expected))
        status, out, err = run_prompt(source + "quit\n")
        self.assertEqual((status, err), (0, ""))
        self.assertEqual(out.replace("atlas> ", "").replace("... ", "").strip().splitlines(), expected)

    def test_inspection_is_passive_and_failed_checks_can_retry(self):
        s = session('''
            A = ring("x","y", order="lex", grading=(1,1))
            I = ideal(x*y-1, y^2)
            B = quotient_ring(I)
            m = B.map
        ''')
        value = s.variables["I"]
        mapping = s.variables["m"]
        self.assertNotIn("is_standard", vars(value))
        self.assertNotIn("is_homogeneous", vars(value))
        self.assertNotIn("gens", vars(s.variables["B"]))
        with patch.object(type(value), "_predicate", side_effect=AssertionError("unexpected predicate")):
            repr(value)
            workspace(s.variables)
            self.assertIn("I.is_standard", candidates("I.is_",s))
            self.assertIn("B.relation_ideal.is_standard", candidates("B.relation_ideal.is_", s))
            self.assertNotIn("B.projection", candidates("B.", s))
            self.assertNotIn("B.defining_ideal", candidates("B.", s))
            for key in ("I", "I.is_homogeneous", "I.is_standard", "B", "B.map.compute_kernel", "m.kernel"):
                algebra_value_help(key,algebra_help_values(s)[key],s.variables)
            self.assertIsNone(mapping.kernel)
        with patch.object(type(value), "_predicate", side_effect=ValueError("temporary failure")):
            with self.assertRaisesRegex(ValueError, "temporary failure"):
                _ = value.is_standard
        self.assertNotIn("is_standard", vars(value))
        with patch.object(type(value), "_predicate", wraps=value._predicate) as call:
            with ThreadPoolExecutor(4) as pool:
                self.assertEqual(list(pool.map(lambda _: value.is_standard, range(8))), [False] * 8)
            self.assertTrue(value.is_homogeneous)  # Its generators generate the unit ideal.
            self.assertTrue(value.is_homogeneous)
            self.assertEqual(call.call_count, 2)
        basis = value.standardize()
        self.assertTrue(basis.is_standard)
        self.assertIs(value.standardize(), basis)
        self.assertEqual(tuple(map(str, value.generators)), ("x*y-1", "y^2"))
        self.assertIs(mapping.compute_kernel(), value)
        self.assertIs(mapping.kernel, value)
        self.assertIs(mapping.compute_kernel(), value)

    def test_general_kernel_and_nonhomogeneous_presentations(self):
        s = session('''
            A = ring("x","y", grading=(1,2))
            f = hom(A,A,images=(x,x^2))
            I = ideal(x+y)
            H = ideal(x^2+y)
            T = quotient_ring(H)
            W = quotient_ring(I)
        ''')
        a, f, i, h = (s.variables[key] for key in ("A","f","I","H"))
        self.assertIsNone(f.kernel)
        self.assertTrue(all(f(g) == 0 for g in f.compute_kernel().generators))
        x,y = a.variables
        from engine.session_algebra import membership
        self.assertTrue(membership(y-x**2, f.kernel))
        self.assertTrue(h.is_homogeneous)
        self.assertFalse(i.is_homogeneous)
        self.assertEqual(s.variables["T"].grading, (1,2))
        self.assertEqual(s.variables["W"].grading, (0,0))
        self.assertTrue(a.ideal(2*x,3*x,x*y).is_standard)

    def test_semilocal_contraction_and_zero_divisors(self):
        s = session('''
            A = ring("x","y")
            L = ring(A,localization=at_primes(ideal(x),ideal(y)))
            J = L.ideal(L.map(x),L.map(y))
            equal = J == L.ideal(1)
            B = quotient_ring(ideal(x*y))
            u,v = B.variables
            P = B.ideal(u)
            Q = B.ideal(v)
            D = ring(B,localization=at_primes(P,Q))
            C = ring(B,localization=invert(u))
            T = ring(B,localization=total_fractions())
            tested = D.map(u+v).unit
            torsion = C.map.compute_kernel()
            G = quotient_ring(L.ideal(L.map(x)))
        ''')
        v = s.variables
        self.assertTrue(v["equal"])
        from engine.session_algebra import membership
        result = membership(1, v["J"])
        self.assertTrue(result.value)
        self.assertIs(result.parent, v["L"])
        self.assertTrue(v["J"].standardize().is_standard)
        self.assertFalse(v["J"].is_standard)
        self.assertFalse(membership(1, v["L"].ideal(v["L"].map(v["x"]))).value)
        replay = session(result.record["replay"]["script"].split("\nprint")[0])
        self.assertEqual(replay.variables["result"], result)
        self.assertEqual(replay.variables["result"].parent.localization.kind, "at_primes")
        self.assertTrue(v["tested"])
        self.assertEqual(str(v["torsion"].generators[0]), "y")
        self.assertIsNone(v["D"].map.kernel)
        self.assertFalse(v["T"].map(v["u"]).unit)
        self.assertTrue(v["T"].map(v["u"]+v["v"]).unit)
        self.assertTrue(v["G"].map(v["L"].map(v["y"])).unit)
        self.assertIs(v["G"].map.compute_kernel().parent,v["L"])

    def test_wide_weights_coefficients_and_exponents(self):
        s = session('''
            A=ring("x","y", grading=(1,2^70+5))
            I=ideal((2^140+7)*x^(2^70+5)+y)
            J=ideal(x^(2^70+4)+y)
        ''')
        self.assertTrue(s.variables["I"].is_standard)
        self.assertTrue(s.variables["I"].is_homogeneous)
        self.assertFalse(s.variables["J"].is_homogeneous)

    def test_ownership_grading_and_finite_quotients(self):
        s = session('''
            A = ring("x","y", order="lex",grading=(2,3))
            I = A.ideal(y^2-x^3)
            B = I.quotient_ring
            J = B.ideal(B.variables[1])
            C = J.quotient_ring
            u,v = coordinates("x","y",fresh=True)
            F = ring("a","b",coeffs=GF(3),grading=(1,1))
            R = F.ideal(a*b).quotient_ring
            P = R.ideal(R.variables[0])
            L = localized_ring(P)
        ''')
        a,b,c = (s.variables[key] for key in ("A","B","C"))
        self.assertEqual(c.grading, (2,3))
        self.assertIs(c.relation_ideal.parent,a)
        self.assertIs(c.map.domain,b)
        replay = session(c.record["replay"]["script"].split("\nprint")[0])
        self.assertEqual(replay.variables["result"].grading,(2,3))
        with self.assertRaisesRegex(ValueError,"different ring"):
            list(s.run("bad=ring(A,localization=invert(u))"))
        self.assertNotIn("bad",s.variables)
        with self.assertRaisesRegex(ValueError,"monomial order"):
            list(s.run('bad=ideal(x,order="grevlex")'))
        r,l = s.variables["R"],s.variables["L"]
        self.assertIs(r.map.compute_kernel().parent,s.variables["F"])
        self.assertTrue(l.map(r.variables[0]) == 0)
        self.assertEqual(tuple(map(str,l.map.compute_kernel().generators)),("a",))

    def test_cached_basis_is_used_for_polynomial_reductions(self):
        from engine.session_algebra import membership,normal_form
        s = session('A=ring("x","y")\nI=ideal(x^2+y,x*y)')
        i,x,y = (s.variables[k] for k in ("I","x","y"))
        g = i.standardize()
        from engine import session_algebra as algebra
        with patch.object(algebra,"_evaluate",wraps=algebra._evaluate) as worker:
            self.assertTrue(membership(y**2,i))
            self.assertFalse(normal_form(x*y,g))
            self.assertTrue(all(call.kwargs["known_basis"] for call in worker.call_args_list))

    def test_worker_reuses_standard_quotient_generators(self):
        from engine import session_algebra as algebra
        s = session('A=ring("x","y")\nB=A.ideal(y^2-x^3).quotient_ring\nu,v=B.variables\nI=B.ideal(u^2+v,u*v)')
        i, u, v = (s.variables[k] for k in ("I", "u", "v"))
        with patch.object(algebra, "current_replay_scope", return_value=object()):
            expected = algebra.normal_form(u+v, i)
            i.standardize()
            with patch.object(algebra, "_evaluate", wraps=algebra._evaluate) as worker:
                self.assertEqual(algebra.normal_form(u+v, i), expected)
                self.assertTrue(algebra.membership(u*v, i))
                self.assertEqual(worker.call_count, 2)
                self.assertTrue(all(call.kwargs["standard_generators"] for call in worker.call_args_list))

    def test_worker_and_saved_record_replay(self):
        request = dict(operation="ring-presentation",ring=dict(variables=["u","v"],grading=[1,2]),
                       operands=dict(parameters=dict(action="homogeneous",generators=["u^2+v"])))
        status,record = calculate_algebra(request)
        self.assertEqual(status,200,record)
        self.assertIs(record["result"]["value"], True)
        s = session(f"saved = algebra_request({json.dumps(request)!r})")
        self.assertEqual(s.variables["saved"].value, True)
        self.assertEqual(s.variables["saved"].ambient.grading,(1,2))

    def test_presented_reductions_and_coefficient_field_replay(self):
        s = session('''
            A = ring("x", "y")
            E = absolute_factor(x^2+y^2).ambient
            M = ring("u", coeffs=E.coeffs, grading=(1,))
            p = M.ideal(u^2)
            a = membership(u^3, p)
            b = normal_form(u+u^3, p)
            F = ring("z", coeffs=GF(3))
            G = F.ideal(z^3).quotient_ring
            J = G.ideal(G.variables[0]^2)
            c = membership(G.variables[0], J)
            d = normal_form(G.variables[0]+G.variables[0]^2, J)
            char = M.coeffs.characteristic
        ''')
        v = s.variables
        self.assertEqual(v["char"], 0)
        self.assertTrue(v["a"])
        self.assertFalse(v["c"])
        self.assertEqual(v["b"], v["u"])
        self.assertEqual(v["d"], v["G"].variables[0])
        self.assertIs(v["b"].coeffs, v["M"].coeffs)
        for key in ("a", "b", "c", "d"):
            replay = session(v[key].record["replay"]["script"].split("\nprint")[0]).variables["result"]
            self.assertEqual(replay.result, v[key].result)
            self.assertEqual(tuple(map(str, replay.parent.relation_ideal.generators)),
                             tuple(map(str, v[key].parent.relation_ideal.generators)))
