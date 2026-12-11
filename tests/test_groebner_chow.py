"""Public rational Gröbner bases with large coefficients and exponents."""
import unittest
from textwrap import dedent

from tests.cli_support import run_prompt, run_script


class ChowBasisSessionTests(unittest.TestCase):
    def test_exact_shape_and_wide_fallback_at_prompt_and_in_scripts(self):
        source = dedent("""
            x,y = coordinates("x","y",coeffs=QQ, order="lex")
            a = 2^150+3
            G = groebner(ideal(x^2-y, y^2-a*x-1, order="lex"))
            X,Y = x,y
            R = x.parent
            u,v = coordinates("x","y",coeffs=QQ,fresh=True, order="lex")
            print(G.generators[0].parent == R)
            print(u.parent == R)
            print(normal_form(a*X-Y^2+1,G) == 0)
            print(normal_form(Y^4-2*Y^2-a^2*Y+1,G) == 0)
            print(normal_form(Y^3,G) == Y^3)
            W = groebner(ideal(u^10000000000,v,order="lex"))
            print(normal_form(u^10000000000+v,W) == 0)
            print(normal_form(u^9999999999,W) == u^9999999999)
        """).lstrip()
        script = run_script(source)
        self.assertEqual(script.returncode, 0, script.stderr)
        self.assertEqual(script.stdout.splitlines(), ["True", "False"] + ["True"] * 5)
        code, stdout, stderr = run_prompt(source + "quit\n")
        self.assertEqual((code, stderr), (0, ""))
        self.assertEqual(stdout.replace("atlas> ", "").strip().splitlines(), ["True", "False"] + ["True"] * 5)
