"""Numerical data on geometric curves of the intrinsic surface model."""
from collections import Counter
import json
import unittest
from textwrap import dedent

from engine.resolve import resolve
from engine.resolution_complex import dual_complex
from engine.worker import evaluate
from tests.cli_support import run_prompt, run_script, shell


def weights(graph):
    return Counter((v["self_intersection"], v["genus"]) for v in graph["vertices"])


class SurfaceCurves(unittest.TestCase):
    def check_model(self, equation, expected):
        record = resolve(dict(variables=list("xyz"), polynomial=equation, mode="intrinsic", compute="cpu",
                              search="exhaustive"))
        self.assertEqual(record["status"], "resolved")
        graph = record["dual_complex"]
        self.assertEqual(graph["status"], "complete")
        self.assertEqual(weights(graph), Counter(expected))
        saved = json.loads(json.dumps(record))
        for vertex in saved["dual_complex"]["vertices"]:
            vertex.update(genus=17, self_intersection=-100)
        self.assertEqual(weights(dual_complex(saved)), weights(graph))
        del saved["dual_complex"]
        self.assertEqual(weights(dual_complex(saved)), weights(graph))

    def test_smooth_projective_section_with_wide_coefficients_and_terms(self):
        from engine.kernel_json import kernel_json
        self.check_model(f"{2**89 + 1}*x^4+y^4+z^4+x^65540", [(-4, 3)])
        d = 2**70 + 7
        self.assertEqual(kernel_json("atlas_torus_sections", "ordinary_curve", degree=str(d)),
                         dict(self_intersection=-d, genus=(d-1)*(d-2)//2))

    def test_toric_curves_and_split_sections(self):
        self.check_model("x^2+y^2*z+z^3", [(-2, 0)] * 4)
        self.check_model("x^2+y^3+z^6", [(-1, 1)])

    def test_owned_pieces_and_reduced_branches(self):
        self.check_model("(x^2-y*z)^2+y^6+z^6", [(-4, 5)])
        self.check_model("(x^3+y^3+z^3)^2+x^9+2*y^9+3*z^9", [(-15, 1)] + [(-2, 0)] * 27)

    def test_curves_leaving_the_fibre_do_not_hide_compact_neighbours(self):
        self.check_model("x*y^3+z^5", [(-3, 0), (-2, 0), (None, None)])
        self.check_model("x*y*z*(x+y+z)", [(-1, 0)] * 4 + [(None, None)] * 12)
        self.check_model("y^2-x^3", [(None, None)])

    def test_other_dimensions_have_no_curve_columns(self):
        for names, equation in (("xy", "y^2-x^3"), ("xyzt", "x^2+y^2+z^2+t^2")):
            record = resolve(dict(variables=list(names), polynomial=equation, mode="intrinsic"))
            self.assertTrue(record["dual_complex"]["vertices"])
            for v in record["dual_complex"]["vertices"]:
                self.assertNotIn("self_intersection", v)
                self.assertNotIn("genus", v)

    def test_session_cli_and_worker(self):
        source = """
            R = ring("x", "y", "z")
            Z = resolve(x^3+y^3+z^3, mode="intrinsic")
            E = Z.dual_complex.vertices[0]
            print(E.self_intersection, E.genus)
            F = recompute_dual_complex(Z).vertices[0]
            print(F.self_intersection, F.genus)
        """
        script = run_script(source)
        self.assertEqual((script.returncode, script.stdout.strip()), (0, "-3 1\n-3 1"), script.stderr)
        status, out, error = run_prompt(dedent(source) + "help E\nhelp E.genus\nhelp E.self_intersection\nquit\n")
        self.assertEqual((status, error), (0, ""))
        for fragment in ("-3 1", "E.genus gives", "E.self_intersection gives", "#chart-and-complex-conventions"):
            self.assertIn(fragment, out)
        equation = "x^3+y^3+z^3"
        status, result = evaluate(dict(variables=list("xyz"), polynomial=equation, mode="intrinsic", search="quick"))
        self.assertEqual(status, 200)
        args = ["./atlas", "resolve", equation, "--vars", "x,y,z", "--mode", "intrinsic"]
        self.assertIn("genus 1, self-intersection -3", shell(args).stdout)
        self.assertEqual(json.loads(shell(args + ["--json"]).stdout)["dual_complex"], result["dual_complex"])
