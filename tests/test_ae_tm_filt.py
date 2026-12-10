"""The ThomMather Filt method (native/ae_tm_filt.cpp) through dispatch, the session and scripts.

Expected values are A_e-codimensions from the literature (Mond 1985, Sharland, the
ThomMather.lib test battery). The pass sequence of one germ is the one printed by
AeCodimFixedXFilt of ThomMather.lib (printlevel 1), which this port follows level by level.
"""
import json
import os
import unittest
from unittest import mock

from engine.session_algebra import ae_codimension, ae_codimension_tm_filt
from engine.session_polynomial import coordinates
from tests.cli_support import run_script
from tests.test_local_algebra_singular import calculate


def tm_filt(variables, components):
    return calculate("ae-codimension-tm-filt", variables=variables, components=components)


class AeTmFiltValues(unittest.TestCase):
    def check(self, variables, components, value):
        result = tm_filt(variables, components)
        self.assertEqual(result["method"], "tm_filt")
        if value is None:
            self.assertIs(result["finite"], False, result)
            self.assertEqual(result["status"], "infinite")
            self.assertEqual(result["tm_code"], -1)
        else:
            self.assertIs(result["finite"], True, result)
            self.assertEqual(result["status"], "finite")
            self.assertEqual(result["value"], value, result)
            self.assertEqual(result["tm_code"], value)
            # The certificate: the top degree of the last pass is below D - l.
            last = result["passes"][-1]
            self.assertEqual(last["D"], result["jet_degree"])
            self.assertLess(last["top"], result["jet_degree"] - result["level"])
        return result

    def test_curves_and_surfaces(self):
        for variables, components, value in (
                (("t",), ["t^2", "t^3"], 1),
                (("t",), ["t^3", "t^4"], 3),
                (("x", "y"), ["x", "y^2", "y^3+x^2*y"], 1),
                (("x", "y"), ["x", "x*y+y^5", "y^3"], 2),
                (("x", "y"), ["x", "y^2", "x^3*y+y^5"], 4),
                (("x", "y", "z"), ["x", "y^2+x^2*z", "z^2-x^2*y", "y^3+y^2*z+y*z^2-z^3"], 78)):
            with self.subTest(components=components):
                self.check(variables, components, value)

    def test_corank_two_surfaces(self):
        self.check(("x", "y"), ["x^2", "y^3", "(x+y)^11+(x+y)^13"], 402)

    def test_pass_sequence_follows_thommather(self):
        result = self.check(("x", "y"), ["x^3", "y^4", "(x+y)^5+(x+y)^6"], 300)
        self.assertEqual((result["level"], result["tk_codimension"]), (5, 28))
        # (D, c, top, dim V, vectors f^a e_j) of every pass, as printed by ThomMather.lib.
        expected = [(7, 45, 6, 59, 15), (12, 97, 11, 134, 42), (17, 152, 16, 234, 93),
                    (22, 205, 21, 359, 171), (28, 261, 27, 542, 309), (36, 296, 35, 842, 591),
                    (46, 300, 41, 1307, 1134), (47, 300, 41, 1359, 1200)]
        self.assertEqual([(p["D"], p["c"], p["top"], p["v"], p["w"]) for p in result["passes"]], expected)

    def test_not_a_finite(self):
        result = self.check(("x", "y"), ["x", "y^2", "0"], None)
        self.assertIn("critical set", result["reason"])
        # Not of finite singularity type: the y-axis maps to the origin.
        result = self.check(("x", "y"), ["x", "x*y", "x*y^2"], None)
        self.assertIn("finite singularity type", result["reason"])

    def test_components_must_vanish_at_origin(self):
        with self.assertRaises(Exception):
            tm_filt(("t",), ["1+t", "t^3"])


class AeTmFiltImplementations(unittest.TestCase):
    """The sparse implementation (default) and the old one (ATLAS_TM_FILT_IMPL=old) agree."""

    def run_impl(self, impl, call):
        with mock.patch.dict(os.environ, {"ATLAS_TM_FILT_IMPL": impl}):
            done = run_script('x, y = coordinates("x", "y")\n'
                              f'r = {call}\n'
                              'print(r.json)\n')
        self.assertEqual(done.returncode, 0, done.stderr)
        return json.loads(done.stdout.strip().splitlines()[-1])["result"]

    def test_old_and_new_agree(self):
        for call in ("ae_codimension_tm_filt(x, y^2, x^3*y+y^5)",
                     "ae_codimension_tm_filt(x^3, y^4, (x+y)^5+(x+y)^6)",
                     "ae_codimension_tm_filt(x, y^2, 0)"):
            with self.subTest(call=call):
                old, new = self.run_impl("old", call), self.run_impl("new", call)
                self.assertEqual((old["impl"] if old["finite"] else "old"), "old")
                self.assertEqual((old["finite"], old["value"], old["status"]),
                                 (new["finite"], new["value"], new["status"]))
                if new["finite"]:
                    self.assertEqual(new["impl"], "new")
                    self.assertEqual(old["jet_degree"], new["jet_degree"])
                    # Modular passes, then the exact prefix below the full modular tail.
                    self.assertEqual(new["passes"][-1]["field"], "mod p")
                    self.assertEqual(new["prefix_degree"], new["passes"][-1]["top"] + 1)
                    self.assertIn("c_QQ", new["certificate"])


class AeTmFiltSession(unittest.TestCase):
    def test_session_function_agrees_with_ae_codimension(self):
        x, y = coordinates("x", "y")
        r = ae_codimension_tm_filt(x, y**2, x**3*y + y**5)
        self.assertEqual((r.finite, r.value, r.status, r.method), (True, 4, "finite", "tm_filt"))
        self.assertEqual(r.value, ae_codimension(x, y**2, x**3*y + y**5).value)
        self.assertGreaterEqual(len(r.passes), 1)

    def test_script(self):
        done = run_script('t = coordinates("t")\n'
                          'r = ae_codimension_tm_filt(t^2, t^3)\n'
                          'print(r.finite, r.value, r.status, r.jet_degree)\n')
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("True 1 finite 4", done.stdout)


if __name__ == "__main__":
    unittest.main()
