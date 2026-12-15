"""Local Bernstein–Sato polynomials through the shared public routes."""

import json
import shlex
import unittest
from fractions import Fraction
from textwrap import dedent
from unittest.mock import patch

from engine.session import new_session
from engine.session_help import algebra_help_values, algebra_value_help
from tests.cli_support import ROOT, run_prompt, run_script, shell
from tests.http_support import endpoint, post


class BernsteinSatoTests(unittest.TestCase):
    def both(self, source):
        source = dedent(source).lstrip()
        script = run_script(source)
        self.assertEqual((script.returncode, script.stderr), (0, ""))
        status, out, err = run_prompt(source + "quit\n")
        self.assertEqual((status, err), (0, ""))
        self.assertEqual(out.replace("atlas> ", "").strip(), script.stdout.strip())
        return script.stdout.splitlines()

    def test_local_multiplicities_at_two_points(self):
        lines = self.both("""
            x, y = coordinates("x", "y", coeffs=QQ)
            f = y^2 - x^3*(x-1)^4
            B = bernstein_sato(f)
            C = bernstein_sato(f, point=[1, 0])
            Q = bernstein_sato(f, roots=[-1, "-10/12", -3/4, -5/6])
            print(B.expression, B.degree, B.complete)
            print(C.expression, C.degree, C.complete)
            print(Q.expression, Q.degree, Q.complete)
            print_json(orders=Q.multiplicities, roots=Q.roots, point=C.point)
        """)
        self.assertEqual(lines[:3], ["(s+7/6)*(s+1)*(s+5/6) 3 True", "(s+5/4)*(s+1)^2*(s+3/4) 4 True",
                                    "None None False"])
        self.assertEqual(json.loads(lines[3]), {"orders": {"-5/6": 1, "-1": 1, "-3/4": 0},
                                                 "roots": ["-1", "-5/6"], "point": ["1", "0"]})

    def test_graph_pause_resumes_after_an_absent_root(self):
        # The absent roots bracket positive orders in the same query.
        # Compare with the global relation and a reverse declaration order.
        lines = self.both("""
            x,y,z = coordinates("x","y","z")
            f = x*(x^3*z+y^4+x*y^3)*(x-y)
            g = z*(z^3*x+y^4+z*y^3)*(z-y)
            B = bernstein_sato(f)
            C = bernstein_sato(g)
            Q = bernstein_sato(f, roots=[-2,"-25/19",-1,"-1/2","-7/19","-1/4"])
            print(B.degree, C.expression == B.expression)
            print_json(orders=Q.multiplicities)
        """)
        self.assertEqual(lines[0], "21 True")
        self.assertEqual(json.loads(lines[1])["orders"],
                         {"-2": 0, "-25/19": 1, "-1": 3, "-1/2": 0, "-7/19": 1, "-1/4": 0})

    def test_coordinate_order_follows_the_original_marked_point(self):
        lines = self.both("""
            x,y = coordinates("x","y")
            a = x^3*(x-1)^4-y^2
            b = y^3*(y-1)^4-x^2
            B = bernstein_sato(a, point=[1,0])
            C = bernstein_sato(b, point=[0,1])
            P = bernstein_sato(a^2, point=[1,0], roots=["-1/2","-3/8","-1/3"])
            print(B.degree, B.expression == C.expression)
            print_json(orders=P.multiplicities, point=P.point)
        """)
        self.assertEqual(lines[0], "4 True")
        self.assertEqual(json.loads(lines[1]), {"orders": {"-1/2": 2, "-3/8": 1, "-1/3": 0},
                                                "point": ["1","0"]})

    def test_exact_repeated_roots_require_more_than_two_layers(self):
        # The cubic norm splits into three independent linear factors
        # over the algebraic closure, but is irreducible over QQ.
        lines = self.both("""
            x, y, z = coordinates("x", "y", "z")
            f = (x^3+2*y^3+4*z^3-6*x*y*z)^2
            B = bernstein_sato(f)
            Q = bernstein_sato(f, roots=["-1/2", -1, "-3/2", 0])
            print(B.expression)
            print_json(orders=Q.multiplicities)
        """)
        self.assertEqual(lines[0], "(s+1)^3*(s+1/2)^3")
        self.assertEqual(json.loads(lines[1])["orders"], {"-1": 3, "-1/2": 3, "-3/2": 0, "0": 0})

    def test_powers_with_overlapping_translates(self):
        # The quartic loses a repeated factor under the shift. Both
        # translates survive in the fourth power of the quadratic form.
        lines = self.both("""
            x,y,z,t,u,v,a,b = coordinates("x","y","z","t","u","v","a","b")
            F = x^4 + y^4
            G = z^2 + 2*t^2 + 3*u^2 + v^2 + 5*a^2 + 7*b^2
            B = bernstein_sato(F^2)
            C = bernstein_sato(G^4)
            D = bernstein_sato((F*G^2)^2)
            Q = bernstein_sato((F*G^2)^2, roots=["-3/4", "-5/4", "-1/4", "-7/4"])
            print(B.method, B.degree, B.multiplicities["-3/4"])
            print(C.degree, C.multiplicities["-3/4"])
            print(D.degree, D.multiplicities["-3/4"])
            print_json(orders=Q.multiplicities)
        """)
        self.assertEqual(lines[:3], ["power 11 1", "8 2", "19 3"])
        self.assertEqual(json.loads(lines[3])["orders"], {"-3/4": 3, "-5/4": 2, "-1/4": 2, "-7/4": 0})

    def test_power_across_many_equal_intervals(self):
        # A nondegenerate quadratic form in six variables has roots
        # -1 and -3. Use the independent radial Laplacian formula.
        session = new_session(None)
        list(session.run('x,y,z,t,u,v = coordinates("x","y","z","t","u","v")\n'
                         'f = (x*y+z*t+u*v)'))
        for m in (2, 3, 5, 9):
            with self.subTest(power=m):
                expected = {}
                for j in range(m):
                    for a in (1, 3):
                        root = str(-Fraction(a+j, m))
                        expected[root] = expected.get(root, 0) + 1
                list(session.run(f'B=bernstein_sato(f^{m})\n'
                                 f'Q=bernstein_sato(f^{m}, roots={list(expected)})'))
                self.assertEqual(session.variables["B"].multiplicities, expected)
                self.assertEqual(session.variables["Q"].multiplicities, expected)

    def test_unequal_local_polynomials_of_a_power(self):
        lines = self.both("""
            x,y = coordinates("x","y")
            f = (y^2-x^4*(x-1)^6)^2
            B = bernstein_sato(f)
            C = bernstein_sato(f, point=[1,0])
            Q = bernstein_sato(f, point=[1,0], roots=["-1/3", "-3/8", "-1/2"])
            print(B.degree, C.degree)
            print_json(orders=Q.multiplicities)
        """)
        self.assertEqual(lines[0], "8 12")
        self.assertEqual(json.loads(lines[1])["orders"], {"-1/3": 1, "-3/8": 0, "-1/2": 2})

    def test_quadratic_coordinates_preserve_the_marked_point(self):
        lines = self.both("""
            x,y,z,t = coordinates("x","y","z","t")
            f = (x^2 + 2*y^2 - z^2 - 3*t^2)^3
            print(bernstein_sato(f).degree, bernstein_sato(f, point=[1,0,1,0]).degree)
            print(bernstein_sato(f, point=[1,0,0,0]).degree)
            g = (x^2 + y^2)*(z^2 + t^2) + x^2 + y^2 + z^2 + t^2
            print(bernstein_sato(g).expression)
        """)
        self.assertEqual(lines, ["6 3", "0", "(s+2)*(s+1)"])

    def test_independent_spaces_after_mixing_and_translation(self):
        lines = self.both("""
            x,y,z,t = coordinates("x","y","z","t", coeffs=QQ)
            f = ((x+y-3)^2+(z+t)^3)*((x-y+1)^2+(z-t)^3)
            B = bernstein_sato((1+x)*f, point=[1, 2, 0, 0])
            Q = bernstein_sato(f, roots=[-1,"-5/6","-7/6","-1/6"], point=[1,2,0,0])
            print(B.expression, B.method)
            print_json(orders=Q.multiplicities)
        """)
        self.assertEqual(lines[0], "(s+7/6)^2*(s+1)^2*(s+5/6)^2 tensor")
        self.assertEqual(json.loads(lines[1])["orders"], {"-1": 2, "-5/6": 2, "-7/6": 2, "-1/6": 0})

    def test_dependent_forms_share_a_slice(self):
        # The third form is the sum of the first and twice the second.
        # All three belong to one plane in the dual of the ambient space.
        lines = self.both("""
            x,y,z = coordinates("x","y","z")
            B = bernstein_sato((x-y)*(y+z)*(x+y+2*z))
            print(B.method, B.expression)
        """)
        self.assertEqual(lines, ["tensor (s+4/3)*(s+1)^2*(s+2/3)"])

    def test_local_coefficient_test_agrees_with_specialization(self):
        session = new_session(None)
        list(session.run('x,y=coordinates("x","y")'))
        for source in ("y^2-x^3*(x-1)^4", "(y-x)^2-x^4*(x-1)^3"):
            for point in ([0, 0], [1, 0] if source.startswith("y") else [1, 1]):
                with self.subTest(source=source, point=point):
                    candidates = ["-1", "-7/6", "-5/6", "-3/4", "-5/4", "-1/2"]
                    list(session.run(f'B=bernstein_sato({source}, point={point})\n'
                                     f'Q=bernstein_sato({source}, point={point}, roots={candidates})'))
                    answer = session.variables["B"].multiplicities
                    self.assertEqual(session.variables["Q"].multiplicities, {q: answer.get(q, 0) for q in candidates})
                    self.assertEqual(sum(answer.values()), session.variables["B"].degree)

    def test_large_staircase_in_diagonal_characters(self):
        # The 5^6-dimensional Jacobian algebra has just 25 distinct
        # reduced weights. Each individual diagonal character is small.
        lines = self.both("""
            x,y,z,t,u,v = coordinates("x","y","z","t","u","v")
            f = x^6+y^6+z^6+t^6+u^6+v^6
            B = bernstein_sato(f)
            Q = bernstein_point_quotient(f)
            print(B.method, B.degree, Q.method, Q.expression)
            print_json(orders=B.multiplicities)
        """)
        self.assertEqual(lines[0], "brieskorn 26 brieskorn (s+1)")
        orders = {str(Fraction(-i, 6)): 1 for i in range(6, 31)}
        orders["-1"] = 2
        self.assertEqual(json.loads(lines[1]), {"orders": orders})

    def test_prime_power_characters_after_saturation(self):
        # Translation followed by splitting into several levels of
        # binary characters must preserve the unit and the nilpotent.
        session = new_session(None)
        list(session.run("""
x,y,z,t,u = coordinates("x","y","z","t","u")
f = (x-1)^8+(y+2)^8+z^8+t^8+u^8+(x-1)*(y+2)*z*t*u
B = bernstein_sato(f, point=[1,-2,0,0,0])
Q = bernstein_point_quotient(f, point=[1,-2,0,0,0])
"""))
        b, q = (session.variables[k] for k in ("B", "Q"))
        self.assertEqual((b.method, b.degree, q.method, q.degree), ("brieskorn", 43, "brieskorn", 4))
        self.assertEqual(b.multiplicities["-1"], 5)
        self.assertEqual(b.multiplicities["-3/2"], 3)
        self.assertEqual(b.multiplicities["-17/8"], 2)
        self.assertEqual(q.multiplicities, {"-1": 4})

    def test_saturated_lattice_at_a_translated_point(self):
        # The perturbation moves 31/20 to 11/20 in the reduced polynomial.
        lines = self.both("""
            x,y = coordinates("x","y")
            f = (2*x-3)^5 + (y+2)^4 + (2*x-3)^3*(y+2)^2
            B = bernstein_sato(f, point=["3/2",-2])
            Q = bernstein_sato(f, point=["3/2",-2], roots=["-31/20","-11/20",-1])
            print(B.method, B.degree, Q.method)
            print_json(orders=B.multiplicities, selected=Q.multiplicities)
        """)
        self.assertEqual(lines[0], "brieskorn 13 brieskorn")
        exponents = (9, 11, 13, 14, 17, 18, 19, 20, 21, 22, 23, 26, 27)
        self.assertEqual(json.loads(lines[1]), {
            "orders": {str(Fraction(-i, 20)): 1 for i in exponents},
            "selected": {"-31/20": 0, "-11/20": 1, "-1": 1}})

    def test_higher_saturation_and_nonisolated_fallback(self):
        # Compare with the independent Weyl elimination result. The
        # second gradient has all three pure powers but no finite staircase.
        lines = self.both("""
            x,y,z,t = coordinates("x","y","z","t")
            B = bernstein_sato(x^5+y^5+z^5+t^5+x*y*z*t)
            print(B.method, B.expression)
            a,b,c = coordinates("a","b","c")
            C = bernstein_sato(a^3+2*b^3+4*c^3-6*a*b*c)
            print(C.method, C.expression)
        """)
        self.assertEqual(lines, [
            "brieskorn (s+12/5)*(s+11/5)*(s+2)*(s+9/5)^2*(s+8/5)^2*(s+7/5)^2*(s+6/5)^2*(s+1)^4",
            "weyl (s+1)^3"])

    def test_saturated_residue_in_dense_coordinates(self):
        lines = self.both("""
            x,y,z = coordinates("x","y","z")
            B = bernstein_sato(x^5+y^6+z^7+x*y*z^2)
            a = 2*x-y+3*z
            b = y+z
            C = bernstein_sato(a^5+b^6+z^7+a*b*z^2)
            print(B.method, C.method, B.degree, B.expression == C.expression)
        """)
        self.assertEqual(lines, ["brieskorn brieskorn 48 True"])

    def test_characteristic_polynomial_multiplicity_is_not_block_length(self):
        # The 4^3 monomials in the Jacobian basis have only 10 different
        # weights. Every block of the reduced residue has size one.
        lines = self.both("""
            x,y,z = coordinates("x","y","z")
            B = bernstein_sato(x^5+y^5+z^5)
            print(B.method, B.degree)
            print_json(orders=B.multiplicities)
        """)
        expected = {str(Fraction(-i, 5)): 1 for i in range(3, 13)}
        expected["-1"] += 1
        self.assertEqual(lines[0], "brieskorn 11")
        self.assertEqual(json.loads(lines[1])["orders"], expected)

    def test_lift_regular_gradient_sequence_with_higher_terms(self):
        lines = self.both("""
            x,y,z,t = coordinates("x","y","z","t")
            f = x^4+y^4+z^4+t^4+x*y*z*t
            A = bernstein_sato(f)
            B = bernstein_sato(f+x*y*z*t^2)
            print(A.method, B.method)
            print_json(plain=A.multiplicities, deformed=B.multiplicities)
        """)
        plain = {str(Fraction(-i, 4)): 1 for i in range(4, 13)}
        plain["-1"] += 1
        deformed = {q: e for q, e in plain.items() if q not in ("-3", "-11/4")}
        self.assertEqual(lines[0], "brieskorn brieskorn")
        self.assertEqual(json.loads(lines[1]), {"plain": plain, "deformed": deformed})

    def test_large_residue_with_off_diagonal_chains(self):
        # A diagonal homogeneous residue and a deformation with Jordan
        # chains. Both staircases exceed 256 standard monomials.
        lines = self.both("""
            x,y,z,t = coordinates("x","y","z","t")
            f = x^8+y^8+z^8+t^8
            A = bernstein_sato(f)
            B = bernstein_sato(f+x*y*z*t)
            C = bernstein_sato(f+x*y*z*t, roots=["-1", "-7/4", "-5/8", "-21/8"])
            print(A.method, B.method, C.method)
            print_json(diagonal=A.multiplicities, coupled=B.multiplicities, subset=C.multiplicities)
        """)
        diagonal = {str(Fraction(-i, 8)): 1 for i in range(4, 29)}
        diagonal["-1"] += 1
        coupled = {str(Fraction(-i, 8)): 2 if i < 16 else 1 for i in range(8, 22)}
        coupled["-1"] = 4
        self.assertEqual(lines[0], "brieskorn brieskorn brieskorn")
        self.assertEqual(json.loads(lines[1]), {
            "diagonal": diagonal, "coupled": coupled,
            "subset": {"-1": 4, "-7/4": 2, "-5/8": 0, "-21/8": 1}})

    def test_finite_jet_checks_wide_exponents_before_conversion(self):
        exponent = 2**80 + 1
        lines = self.both(f"""
            x,y,z,t = coordinates("x","y","z","t")
            f = (2^160+7)*x^2 + y^3 + z^4 + t^2 + (2^172+105)*x^{exponent}
            B = bernstein_sato(f)
            print(B.method, B.expression)
        """)
        self.assertEqual(lines, [
            "brieskorn (s+29/12)*(s+13/6)*(s+25/12)*(s+23/12)*(s+11/6)*(s+19/12)*(s+1)"])

    def test_sums_of_two_powers(self):
        # Distinct weighted degrees give the reduced polynomial for a
        # weighted homogeneous isolated singularity. Restore s+1 separately.
        session = new_session(None)
        list(session.run('x,y=coordinates("x","y")'))
        for a, b in ((2, 2), (3, 5), (4, 4), (3, 6)):
            with self.subTest(a=a, b=b):
                weights = {-Fraction(i, a) - Fraction(j, b) for i in range(1, a) for j in range(1, b)}
                expected = {str(q): 1 for q in weights}
                expected["-1"] = 1 + expected.get("-1", 0)
                list(session.run(f'B=bernstein_sato(x^{a}+y^{b})'))
                result = session.variables["B"]
                self.assertEqual(result.multiplicities, expected)
                self.assertEqual(result.roots, tuple(sorted(weights | {Fraction(-1)})))

    def test_very_wide_monomial_and_large_coefficient(self):
        exponent = 2**80 + 1
        lines = self.both(f"""
            x, y = coordinates("x", "y", coeffs=QQ)
            f = (2^155+11)*x^{exponent}*y^2*(1+x)
            B = bernstein_sato(f)
            Q = bernstein_sato(f, roots=["-1/{exponent}", -1, "-1/2", "-1/7"])
            print(B.roots, B.multiplicities)
            print_json(degree=B.degree, steps=B.progressions, orders=Q.multiplicities)
            print(bernstein_sato(f, point=[1, 0]).expression)
        """)
        self.assertEqual(lines[0], "None None")
        self.assertEqual(json.loads(lines[1]), {"degree": exponent + 2, "steps": [exponent, 2],
                         "orders": {f"-1/{exponent}": 1, "-1": 2, "-1/2": 1, "-1/7": 0}})
        self.assertEqual(lines[2], "(s+1)*(s+1/2)")

    def test_units_smooth_points_and_empty_queries(self):
        lines = self.both("""
            x, y = coordinates("x", "y")
            print(bernstein_sato(2).expression)
            print(bernstein_sato(1+x+y).degree)
            print(bernstein_sato(x^3+y^2, point=[1, 0]).expression)
            print(bernstein_sato(x^3+y^2, point=[-1, 1]).expression)
            print(bernstein_sato(x^3+y^2, roots=[]).multiplicities)
        """)
        self.assertEqual(lines, ["1", "0", "1", "(s+1)", "{}"])

    def test_live_parent_survives_rebinding_and_rejected_inputs(self):
        setup = dedent("""
            x, y = coordinates("x", "y")
            u, v = coordinates("x", "y", fresh=True)
            selected = use_ring(u.parent)
            B = bernstein_sato(x*y)
            C = bernstein_sato(3)
            print(B.equation.parent == x.parent, B.ambient == u.parent, C.ambient == u.parent)
        """).lstrip()
        self.assertEqual(self.both(setup), ["True False True"])
        for request, message in (("x*y, variables=[u, v]", "different coordinate spaces"),
                                 ("0", "nonzero polynomial"), ("x, roots=[u]", "rational"),
                                 ("x, roots=['1/0']", "rational"), ("x, point=[0]", "coordinate")):
            bad = f"B = bernstein_sato({request})\n"
            status, out, error = run_prompt(setup + bad + "print(B.degree, B.ambient == x.parent)\nquit\n")
            self.assertEqual(status, 0)
            self.assertIn(message, error)
            self.assertIn("2 True", out)
            script = run_script(setup + bad)
            self.assertNotEqual(script.returncode, 0)
            self.assertIn(message, script.stderr)

    def test_power_fibre_and_independent_coordinate_shear(self):
        # The shear x -> x+y invokes the relative calculation directly.
        for f in ("x^3*y*z+y^3+z^3", "x*y^2*z+y^4+z^5",
                  "x*y^2*z^2+y^5+z^4", "x^2*y*z^2+y^2+z^5"):
            with self.subTest(f=f):
                lines = self.both(f"""
                    x,y,z = coordinates("x","y","z")
                    f = {f}
                    g = {f.replace("x","(x+y)")}
                    B = bernstein_sato(f)
                    G = bernstein_sato(g)
                    Q = bernstein_point_quotient(f)
                    H = bernstein_point_quotient(g)
                    print(B.method, G.method, Q.method, H.method)
                    print(B.expression == G.expression, Q.expression == H.expression)
                    print(bernstein_sato(f, roots=G.roots).multiplicities == G.multiplicities)
                """)
                self.assertEqual(lines, ["power-fibre relative power-fibre relative", "True True", "True"])

    def test_power_fibre_integral_overlap(self):
        # The roots -1/2 and -3/2 of the coefficient overlap under a
        # shift. The four-variable elimination checks the resulting order.
        from engine.monodromy import _request
        from engine.point_geometry import encode_terms
        from engine.polynomial import parse

        def compute(f):
            terms = encode_terms(parse(f,list("xyzw")))
            return _request("bernstein_sato", width=4, terms=terms)

        fast = compute("(x^4+w^4)*y*z+y^3+z^3")
        direct = compute("((x+y)^4+w^4)*y*z+y^3+z^3")
        self.assertEqual((fast["method"],direct["method"]), ("power-fibre","weyl"))
        self.assertEqual(fast["multiplicities"], direct["multiplicities"])
        self.assertEqual(fast["multiplicities"]["-7/6"], "1")

    def test_power_fibre_multiple_axes_and_unused_coordinate(self):
        lines = self.both("""
            x,y,z,w,t = coordinates("x","y","z","w","t")
            f = (x^2+w^3)*y*z*t+y^6+z^8+t^10
            B = bernstein_sato(f)
            Q = bernstein_point_quotient(f)
            print(B.method, B.degree, B.multiplicities["-1"], Q.expression)
            g = (x^2+w^3)^2*y*z+y^6+z^10
            G = bernstein_sato(g)
            print(G.method, G.degree, bernstein_point_quotient(g).expression)
            print_json(orders=bernstein_sato(g, roots=["-103/180","-19/30",-2,-7]).multiplicities)
        """)
        self.assertEqual(lines[:2], ["power-fibre 579 4 (s+647/720)", "power-fibre 156 1"])
        self.assertEqual(json.loads(lines[2])["orders"], {"-103/180":1, "-19/30":1, "-2":1, "-7":0})

    def test_power_fibre_at_another_zero_of_the_coefficient(self):
        lines = self.both("""
            x,y,z = coordinates("x","y","z")
            f = x^2*(x-3)^3*y*z+y^4+z^6
            B = bernstein_sato(f, point=[3,0,0])
            Q = bernstein_point_quotient(f, point=[3,0,0])
            g = x^3*y*z+y^4+z^6
            print(B.method, Q.method, B.expression == bernstein_sato(g).expression)
            print(Q.expression == bernstein_point_quotient(g).expression)
        """)
        self.assertEqual(lines, ["power-fibre power-fibre True", "True"])

    def test_power_fibre_large_exponents(self):
        k = 2**64+15
        for equation, alpha in (
                (f"x^2*y*z+y^4+z^{k}", Fraction(5*k+4, 8*k)),
                (f"x^{k}*y*z+y^4+z^6", Fraction(5*k+7, 12*k))):
            with self.subTest(equation=equation):
                lines = self.both(f"""
                    x,y,z = coordinates("x","y","z")
                    f = ({2**100+39}/7)*({equation})
                    B = bernstein_sato(f, roots=[-1,"{-alpha}","-1/4"])
                    Q = bernstein_point_quotient(f)
                    print(B.method, Q.method, Q.expression)
                    print_json(orders=B.multiplicities)
                """)
                self.assertEqual(lines[0], f"power-fibre power-fibre (s+{alpha})")
                self.assertEqual(json.loads(lines[1])["orders"], {"-1":3, str(-alpha):1, "-1/4":0})

    def test_relative_bernstein_orders_and_point_quotient(self):
        # The independent operator elimination gives a triple root at -1.
        lines = self.both("""
            x,y,z = coordinates("x","y","z")
            f = y^3+z^3+(x+y)^3*y*z
            B = bernstein_sato(f)
            A = bernstein_sato(f, roots=["-1","-7/9","-4/9"])
            Q = bernstein_point_quotient(f)
            print(B.method, A.method, Q.method, B.degree, Q.expression)
            print_json(orders=B.multiplicities, selected=A.multiplicities)
        """)
        expected = {str(Fraction(-i, 9)): 1 for i in range(7, 18)}
        expected["-1"] = 3
        self.assertEqual(lines[0], "relative relative relative 13 (s+7/9)")
        self.assertEqual(json.loads(lines[1]), {
            "orders": expected, "selected": {"-1": 3, "-4/9": 0, "-7/9": 1}})

    def test_relative_nonhomogeneous_translated_germ(self):
        c = 10**38 + 19
        lines = self.both(f"""
            x,y = coordinates("x","y")
            a = x-2
            f = {c}*a^2*(a^3+y^4+a*y^3)
            B = bernstein_sato(f, point=[2,0])
            Q = bernstein_point_quotient(f, point=[2,0])
            print(B.method, Q.method, B.degree, B.ambient == x.parent, B.equation == f)
            print(B.multiplicities["-1/2"], B.multiplicities["-1"], Q.expression)
            print(bernstein_point_quotient(f^2, point=[2,0]).expression)
        """)
        self.assertEqual(lines, [
            "relative relative 18 True True", "2 2 (s+9/20)*(s+7/20)", "(s+9/40)*(s+7/40)"])

    def test_relative_derivative_words(self):
        lines = self.both("""
            x,y,z = coordinates("x","y","z")
            f = y^4+z^5+(x+y)*y^2*z
            B = bernstein_sato(f)
            Q = bernstein_point_quotient(f)
            print(B.method, B.degree, Q.expression)
            print(B.expression)
        """)
        self.assertEqual(lines, ["relative 12 (s+3/4)",
            "(s+9/5)*(s+8/5)*(s+3/2)*(s+7/5)*(s+5/4)*(s+6/5)*(s+1)^3*(s+4/5)*(s+3/4)*(s+3/5)"])

    def test_completed_projection_separates_sections(self):
        lines = self.both("""
            x,y,t = coordinates("x","y","t")
            f = x^2*(x-1)^3+y^3+(1+t)*y^4
            B = bernstein_sato(f)
            C = bernstein_sato(f, point=[1,0,0])
            Q = bernstein_point_quotient(f)
            print(B.method, B.expression)
            print(C.method, C.expression)
            print(Q.method, Q.expression)
        """)
        # Local unit changes give x^2+y^3 and x^3+y^3, each with a free parameter.
        self.assertEqual(lines, [
            "relative (s+7/6)*(s+1)*(s+5/6)", "relative (s+4/3)*(s+1)^2*(s+2/3)", "relative 1"])

    def test_bounded_relative_residue_of_large_rank(self):
        lines = self.both("""
            x,y,z,t = coordinates("x","y","z","t")
            f = (1+t)*x^7+y^7+z^7
            A = bernstein_sato(f)
            a,b,c = coordinates("a","b","c")
            B = bernstein_sato(a^7+b^7+c^7)
            print(A.method, B.method, A.expression == B.expression)
            print(bernstein_point_quotient(f).expression)
        """)
        self.assertEqual(lines, ["relative brieskorn True", "1"])

    def test_relative_projection_with_another_point_on_the_same_fibre(self):
        lines = self.both("""
            x,y,z = coordinates("x","y","z")
            f = (y-1)^2*y^2+z^2+x*y^2*z
            B = bernstein_sato(f)
            C = bernstein_sato(f, point=[0,1,0])
            print(B.expression, C.expression)
        """)
        self.assertEqual(lines, ["(s+1)^2 (s+3/2)*(s+1)"])

    def test_central_reductions_on_tangent_multiple_branches(self):
        lines = self.both("""
            x,y = coordinates("x","y")
            f = (x*y)^2*(x+y^2)*(x^2-y)^2
            B = bernstein_sato(f)
            print(B.method, B.degree)
            print_json(orders=B.multiplicities)
        """)
        # Compare with the previous uncached PBW calculation.
        expected = {str(Fraction(-i, d)): 1
                    for d in (10, 11) for i in range(3, d+3)}
        expected["-1"] = expected["-1/2"] = 2
        self.assertEqual(lines[0], "weyl 22")
        self.assertEqual(json.loads(lines[1])["orders"], expected)

    def test_weighted_staircase_preserves_the_residue(self):
        # A long axis makes ordinary gradient reduction expensive.
        # The reference orders agree under two distinct gradings.
        # Repeat after translation and a coordinate permutation.
        session = new_session(None)
        list(session.run('x,y,z = coordinates("x","y","z")\n'
                         'f = y*(y-x*z)*(y+z)*(y-z^2)+z^6+x^18\n'
                         'Q = bernstein_point_quotient(f)\n'
                         'B = bernstein_sato(f, roots=["-19/36","-7/9","-1/2"])\n'
                         'g = x*(x-(z-1)*y)*(x+y)*(x-y^2)+y^6+(z-1)^18\n'
                         'R = bernstein_point_quotient(g, point=[0,0,1])'))
        q, b, r = (session.variables[k] for k in ("Q", "B", "R"))
        self.assertEqual((q.method, b.method, r.method), ("brieskorn",)*3)
        self.assertEqual(q.multiplicities, r.multiplicities)
        self.assertEqual(q.multiplicities, {"-19/36": 2, "-23/36": 1, "-25/36": 1,
                                            "-29/36": 1, "-31/36": 1, "-35/36": 1,
                                            "-49/72": 1, "-67/72": 1, "-7/9": 1})
        self.assertEqual(b.multiplicities, {"-19/36": 2, "-7/9": 1, "-1/2": 0})

    def test_long_chain_of_brieskorn_reductions(self):
        # A dense high jet forces a long dependency chain in a single
        # homogeneous layer. Check against direct operator elimination.
        lines = self.both("""
            x,y = coordinates("x","y")
            f = x^2*y^2*(x+y^2)+(x+3*y)^19
            A = bernstein_point_quotient(f)
            B = bernstein_point_quotient(y^2*x^2*(y+x^2)+(y+3*x)^19)
            print(A.method, B.method, A.expression == B.expression)
            print_json(orders=A.multiplicities)
        """)
        self.assertEqual(lines[0], "brieskorn brieskorn True")
        self.assertEqual(json.loads(lines[1])["orders"], {"-9/19": 1, "-17/38": 1, "-3/8": 1})

    def test_point_quotient_at_a_cusp(self):
        lines = self.both("""
            x,y = coordinates("x","y", coeffs=QQ)
            f = y^2 - x^3
            Q = bernstein_point_quotient(f)
            B = bernstein_sato(f)
            print(Q.expression, Q.degree, B.degree, Q.complete)
            print(Q.ambient == x.parent, Q.equation == f, Q.method)
            print(bernstein_point_quotient(f, point=[1,1]).expression)
            print(bernstein_point_quotient(f^3).expression)
            print(bernstein_point_quotient(x^2*y^3).expression)
            print(bernstein_point_quotient(1+x+y).expression)
            print(bernstein_point_quotient((x^2+y^3)^2+x*y^5).expression)
        """)
        self.assertEqual(lines, [
            "(s+5/6) 1 3 True", "True True brieskorn", "1", "(s+5/18)", "1", "1",
            "(s+11/26)*(s+5/12)"])

    def test_point_quotient_with_operators_and_independent_variables(self):
        lines = self.both("""
            x,y,z = coordinates("x","y","z")
            A = bernstein_point_quotient(x*y*z*(x+y+z))
            B = bernstein_point_quotient(x^2+y^3)
            C = bernstein_point_quotient(x^2*y+z^2)
            D = bernstein_point_quotient(x^5+y^5+z^5+x*y*z)
            print(A.expression, A.method, B.degree, C.expression, C.method)
            print(D.expression, D.multiplicities["-1"])
            u,v,w,t = coordinates("u","v","w","t")
            F = (u+v)^2+(w+t)^3
            G = (u-v)^2+(w-t)^3
            print(bernstein_point_quotient(F*G).expression)
            print(bernstein_point_quotient(F*G^2).expression)
        """)
        self.assertEqual(lines, [
            "(s+3/4) weyl 0 1 weyl", "(s+1)^2 2", "(s+5/6)", "1"])

    def test_point_quotient_with_lower_order_graph_generators(self):
        lines = self.both("""
            x,y,z = coordinates("x","y","z", coeffs=QQ)
            f = (x^2+y^3)*(y^3+z^5)*(x+y+z)
            Q = bernstein_point_quotient(f)
            print(Q.method, Q.degree)
            print(Q.multiplicities["-13/22"], Q.multiplicities["-13/24"])
            print(Q.multiplicities["-35/66"], Q.multiplicities["-31/66"], Q.multiplicities["-11/24"])
        """)
        self.assertEqual(lines, ["symbols 5", "1 1", "1 1 1"])

    def test_symbol_lifts_at_a_translated_point(self):
        lines = self.both("""
            x,y,z = coordinates("x","y","z")
            f = (x-1)*y*z*(x-1+y)*(y+z)*(z+(x-1)^2)
            Q = bernstein_point_quotient(f, point=[1,0,0])
            print(Q.method, Q.expression)
            g = x*y*z*(x+y)*(y+z)*(z+x)
            print(bernstein_point_quotient(g).expression)
        """)
        self.assertEqual(lines, ["symbols (s+1/2)^3", "(s+1/2)"])

    def test_point_quotient_wide_and_live_parent(self):
        power = 2**80 + 17
        coefficient = 10**105 + 21
        lines = self.both(f"""
            x,y = coordinates("x","y")
            Q = bernstein_point_quotient({coefficient}*(x*y)^{power})
            L = Q
            x,y = coordinates("x","y", fresh=True)
            print(L.expression, L.ambient == x.parent, L.equation.parent == Q.ambient)
            print(bernstein_point_quotient({coefficient}*x*y).expression)
        """)
        self.assertEqual(lines, [f"(s+1/{power}) False True", "(s+1)"])
        setup = 'x,y=coordinates("x","y")\nQ=bernstein_point_quotient(x*y)\n'
        bad = "Q=bernstein_point_quotient(x*y, point=[1])\n"
        status, out, error = run_prompt(setup+bad+"print(Q.expression)\nquit\n")
        self.assertEqual(status, 0)
        self.assertIn("coordinate", error)
        self.assertIn("(s+1)", out)
        self.assertNotEqual(run_script(setup+bad).returncode, 0)

    def test_bernstein_quotients_by_ideals(self):
        lines = self.both("""
            x,y,z = coordinates("x","y","z", coeffs=QQ)
            f = x^2 + y^3*z
            I = ideal(x,y)
            Q = bernstein_quotient(f,I)
            print(Q.expression, Q.degree, Q.generators, Q.equation == f)
            print(bernstein_quotient(f,[x,y^2]).expression)
            print(bernstein_quotient(f,[]).expression == bernstein_sato(f).expression)
            print(bernstein_quotient(f,[1]).expression)
            A = bernstein_quotient(f,[x+z,2*y,x-z])
            print(A.expression, A.expression == bernstein_point_quotient(f).expression)
            R = bernstein_quotient(f,[x,y], roots=["-10/12",-1])
            print(R.multiplicities["-5/6"], R.multiplicities["-1"], R.complete, R.degree)
            print(bernstein_quotient(f, [x, y], roots=[]).multiplicities)
        """)
        self.assertEqual(lines, ["(s+5/6) 1 (x, y) True", "(s+7/6)*(s+5/6)", "True", "1",
                                 "1 True", "1 0 False None", "{}"])

    def test_bernstein_quotient_nonhomogeneous_ideal_and_root_order(self):
        lines = self.both("""
            x,y,z = coordinates("x","y","z")
            f = x^4 + y^4 + z^2*x^2*y
            A = bernstein_quotient(f, [x,y])
            B = bernstein_quotient(f, [x,y], roots=["-5/8","-1/4"])
            print(A.multiplicities["-5/8"], B.multiplicities["-5/8"], B.multiplicities["-1/4"])
            g = (x-1)^2+y^3*z
            C = bernstein_quotient(g, [x-1,y^2], point=[1,0,0])
            print(C.expression, C.point)
            print(bernstein_quotient(g, [x,y^2], point=[1,0,0]).expression)
            print(bernstein_quotient(x^2+y^3,[x,y,z-1]).expression)
        """)
        self.assertEqual(lines, ["2 2 0", "(s+7/6)*(s+5/6) ['1', '0', '0']", "1", "1"])

    def test_bernstein_quotient_coordinate_grids_and_wide_exponents(self):
        d = 2**80 + 17
        coefficient = 10**105 + 21
        lines = self.both(f"""
            x,y,z = coordinates("x","y","z")
            P = bernstein_quotient(x^4*y^6, [x^2*y^3+x^3*y^2])
            print(P.expression)
            f = {coefficient}*x^{2*d}*y^{3*d}*z^{6*d}
            I = ideal(x^{2*d}*y^{3*d}, {coefficient}*z^{6*d})
            Q = bernstein_quotient(f,I)
            print(Q.degree, Q.roots, Q.complete)
            print(Q.ranges)
            B = bernstein_quotient(f, I, roots=["-1/{6*d}", "-1/{3*d}", -1])
            print(B.multiplicities["-1/{6*d}"], B.multiplicities["-1/{3*d}"], B.multiplicities["-1"])
            print(bernstein_quotient(x^{d}, [x^2]).degree)
        """)
        self.assertEqual(lines, ["(s+1/2)*(s+1/3)*(s+1/4)*(s+1/6)", f"{4*d} None True",
                                 str(((1, 3*d, 3*d, 1), (1, 2*d, 2*d, 1), (1, d, d, -1))),
                                 "0 1 1", "2"])

    def test_bernstein_quotient_preserves_live_parents(self):
        setup = dedent("""
            x,y = coordinates("x","y")
            f = x^2+y^3
            I = ideal(x,y)
            Q = bernstein_quotient(f,I)
            x,y = coordinates("x","y",fresh=True)
            active = use_ring(x.parent)
        """).strip() + "\n"
        checks = dedent("""
            print(Q.ambient == f.parent, Q.generators[0].parent == f.parent, Q.equation == f)
            print(bernstein_quotient(f,I).expression, Q.ambient == x.parent)
            print(bernstein_quotient(1, [x]).ambient == x.parent)
            print(bernstein_quotient(1, [2]).ambient == x.parent)
        """)
        expected = ["True True True", "(s+5/6) False", "True", "True"]
        self.assertEqual(self.both(setup+checks), expected)
        for args in ("f,[x,y]", "x^2+y^3,I", "f,ideal(0,variables=[x,y])", "f,I,variables=[x,y]"):
            bad = f"Q = bernstein_quotient({args})\n"
            status, out, err = run_prompt(setup+bad+checks+"quit\n")
            self.assertEqual(status, 0)
            self.assertIn("different coordinate spaces", err)
            self.assertEqual(out.replace("atlas> ", "").strip().splitlines(), expected)
            self.assertNotEqual(run_script(setup+bad).returncode, 0)

    def test_bernstein_quotient_help_and_replay(self):
        setup = ('x,y=coordinates("x","y")\nQ=bernstein_quotient(x^2+y^3,[x,y^2])\n'
                 'L=Q\nP=bernstein_quotient(x^2+y^3,[x,y],roots=[-1])\nfun=bernstein_quotient\n')
        session = new_session(None)
        list(session.run(setup))
        saved = session.variables.copy()
        before = vars(saved["Q"]).copy()
        with patch("engine.bernstein_sato.kernel_json", side_effect=AssertionError("help computed q")):
            values = algebra_help_values(session)
            for name in ("Q", "L", "P"):
                card = algebra_value_help(name, values[name], session.variables)
                self.assertIn(name + ".generators", card)
                self.assertIn("R1 (QQ[x, y])", card)
        self.assertEqual(session.variables, saved)
        self.assertEqual(vars(saved["Q"]), before)
        guide = "docs/thematic/zeta-functions.md"
        self.assertIn("## Compute a Bernstein quotient by an ideal", (ROOT / guide).read_text())
        for name in ("L", "fun", "P"):
            status, out, err = run_prompt(setup + f"help {name}\nquit\n")
            self.assertEqual((status, err), (0, ""))
            self.assertIn(guide + "#compute-a-bernstein-quotient-by-an-ideal", out)
            example = out.split("\n\nExample\n")[1].split("\n\nDocs")[0]
            status, _, error = run_prompt(setup + dedent(example) + "\nquit\n")
            self.assertEqual((status, error), (0, ""))
        with endpoint() as url:
            for options in ({}, {"roots": [-1, "-10/12"]}, {"roots": []}):
                inputs = dict(polynomial="(y-2)^2-(x+1/2)^3", ideal=["y-2", "(x+1/2)^2"],
                              point=["-3/6", 2], **options)
                status, record = post(url, "bernstein-quotient", inputs, compute="cpu")
                self.assertEqual(status, 200, record)
                self.assertEqual(record["result"]["point"], ["-1/2", "2"])
                self.assertEqual(record["result"]["complete"], "roots" not in options)
                replay = record["replay"]
                for run in (shell(shlex.split(replay["command"])), run_script(replay["script"])):
                    self.assertEqual(run.returncode, 0, run.stderr)
                    self.assertEqual(json.loads(run.stdout)["result"], record["result"])
                self.assertEqual(record["execution"]["stages"][-1]["operation"], "bernstein_quotient")

    def test_point_quotient_help_and_replay(self):
        setup = ('x,y=coordinates("x","y")\nQ=bernstein_point_quotient(x^2+y^3)\n'
                 'L=Q\nfun=bernstein_point_quotient\n')
        session = new_session(None)
        list(session.run(setup))
        saved = session.variables.copy()
        before = vars(saved["Q"]).copy()
        with patch("engine.bernstein_sato.kernel_json", side_effect=AssertionError("help computed q")):
            values = algebra_help_values(session)
            for name in ("Q", "L"):
                card = algebra_value_help(name, values[name], session.variables)
                self.assertIn(name + ".expression", card)
                self.assertIn("R1 (QQ[x, y])", card)
        self.assertEqual(session.variables, saved)
        self.assertEqual(vars(saved["Q"]), before)
        guide = "docs/thematic/zeta-functions.md"
        self.assertIn("## Compute the Bernstein point quotient", (ROOT / guide).read_text())
        for name in ("L", "fun"):
            status, out, err = run_prompt(setup + f"help {name}\nquit\n")
            self.assertEqual((status, err), (0, ""))
            self.assertIn(guide + "#compute-the-bernstein-point-quotient", out)
            example = out.split("\n\nExample\n")[1].split("\n\nDocs")[0]
            status, _, error = run_prompt(setup + dedent(example) + "\nquit\n")
            self.assertEqual((status, error), (0, ""))
        with endpoint() as url:
            inputs = dict(polynomial="(y-2)^2-(x+1/2)^3", point=["-3/6", 2])
            status, record = post(url, "bernstein-point-quotient", inputs, compute="cpu")
            self.assertEqual(status, 200, record)
            self.assertEqual(record["result"]["point"], ["-1/2", "2"])
            self.assertEqual(record["result"]["multiplicities"], {"-5/6": 1})
            replay = record["replay"]
            for run in (shell(shlex.split(replay["command"])), run_script(replay["script"])):
                self.assertEqual(run.returncode, 0, run.stderr)
                self.assertEqual(json.loads(run.stdout)["result"], record["result"])
            self.assertEqual(record["execution"]["stages"][-1]["operation"], "bernstein_point_quotient")

    def test_metadata_only_help_and_examples(self):
        setup = ('x,y=coordinates("x","y")\nB=bernstein_sato(x*y)\nC=B\n'
                 'Q=bernstein_sato(x*y, roots=[-1])\nfun=bernstein_sato\n')
        session = new_session(None)
        list(session.run(setup))
        saved = session.variables.copy()
        before = vars(saved["B"]).copy()
        with patch("engine.bernstein_sato.kernel_json", side_effect=AssertionError("help computed b")):
            values = algebra_help_values(session)
            for name in ("B", "C", "Q"):
                card = algebra_value_help(name, values[name], session.variables)
                self.assertIn(name + ".equation", card)
                self.assertIn("R1 (QQ[x, y])", card)
        self.assertEqual(session.variables, saved)
        self.assertEqual(vars(saved["B"]), before)
        guide = "docs/thematic/zeta-functions.md"
        self.assertIn("## Compute the local Bernstein-Sato polynomial", (ROOT / guide).read_text())
        for name in ("C", "Q", "fun"):
            status, out, err = run_prompt(setup + f"help {name}\nquit\n")
            self.assertEqual((status, err), (0, ""))
            self.assertIn(guide + "#compute-the-local-bernstein-sato-polynomial", out)
            card = out.split("\n\nExample\n")[1].split("\n\nDocs")[0]
            self.assertIn(name, card)
            status, _, error = run_prompt(setup + dedent(card) + "\nquit\n")
            self.assertEqual((status, error), (0, ""))

    def test_http_cli_script_and_worker_replay(self):
        with endpoint() as url:
            for options in ({}, {"roots": [-1, "-10/12", "-1/6"]}, {"roots": []}):
                inputs = dict(polynomial="(y-2)^2-(x+1/2)^3", point=["-3/6", 2], **options)
                status, record = post(url, "bernstein-sato", inputs, compute="cpu")
                self.assertEqual(status, 200, record)
                self.assertEqual(record["result"]["point"], ["-1/2", "2"])
                self.assertEqual(record["result"]["complete"], "roots" not in options)
                replay = record["replay"]
                for run in (shell(shlex.split(replay["command"])), run_script(replay["script"])):
                    self.assertEqual(run.returncode, 0, run.stderr)
                    self.assertEqual(json.loads(run.stdout)["result"], record["result"])
                self.assertEqual(record["execution"]["stages"][-1]["operation"], "bernstein_sato")
        run = shell(["./atlas", "algebra", "bernstein-sato", "--vars", "x,y", "--poly", "x*y",
                     "--roots", "-1,-3/2"])
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn("-1\t2", run.stdout)
        self.assertIn("-3/2\t0", run.stdout)
