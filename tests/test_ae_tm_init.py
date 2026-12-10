"""The initial-part method (native/ae_tm_init.cpp) through dispatch, the session and scripts.

Expected values are A_e-codimensions from the literature and the ThomMather.lib test battery;
each is also compared with ae_codimension and ae_codimension_tm_filt on the same input.
"""
import json
import os
import unittest
from unittest import mock

from engine.session_algebra import ae_codimension, ae_codimension_tm_init
from engine.session_polynomial import coordinates
from tests.cli_support import run_script
from tests.test_local_algebra_singular import calculate


def tm_init(variables, components):
    return calculate("ae-codimension-tm-init", variables=variables, components=components)


class AeTmInitValues(unittest.TestCase):
    def check(self, variables, components, value, weights=None):
        result = tm_init(variables, components)
        self.assertEqual(result["method"], "tm_init")
        self.assertEqual(result["status"], "exact", result)
        self.assertIs(result["finite"], True)
        self.assertEqual(result["value"], value, result)
        # The bounds: codim f <= codim f0 and codim f <= the modular count.
        self.assertGreaterEqual(result["initial_codimension"], value)
        self.assertGreaterEqual(result["upper_bound"], value)
        if weights is not None:
            self.assertEqual(result["weights"], weights)
        return result

    def test_surfaces_with_unit_weights(self):
        for components, value in ((["x^3", "y^4", "(x+y)^5+(x+y)^6"], 300),
                                  (["x^2", "y^3", "(x+y)^11+(x+y)^13"], 402)):
            with self.subTest(components=components):
                result = self.check(("x", "y"), components, value, [1, 1])
                self.assertLessEqual(result["last_weight"], 60)
                self.assertGreater(result["columns"], value)

    def test_weights_other_than_one(self):
        self.check(("x", "y"), ["x", "y^4", "x*y+y^6+y^7"], 6, [5, 1])
        self.check(("x", "y"), ["x", "y^5+x*y^2", "x^2*y+y^7+y^9"], 32, [3, 1])
        self.check(("x", "y"), ["x", "y^3", "x*y+y^8+y^10"], 3, [7, 1])

    def test_curve_and_wider_targets(self):
        # A curve into 3-space (p > n+1) and a surface into 4-space.
        self.check(("t",), ["t^6+t^7", "t^8+t^11", "t^9+t^13"], 19, [1])
        self.check(("x", "y"), ["x", "y^2", "x*y^3+y^5", "y^3+x^2*y"], 4)

    def test_equidimensional_and_function(self):
        self.check(("x", "y"), ["x", "y^3+x^2*y+y^5"], 1)
        self.check(("x", "y", "z"), ["x", "y", "z^3+x*z+y*z^2+z^4"], 0)

    def test_agrees_with_other_methods(self):
        for variables, components in ((("x", "y"), ["x", "x*y+y^3", "y^4+x*y^5"]),
                                      (("t",), ["t^4+t^5", "t^6+t^7", "t^9"]),
                                      (("x", "y"), ["x", "y^2", "y^3+x^2*y+x^5"])):
            with self.subTest(components=components):
                atlas = calculate("ae-codimension", variables=variables, components=components)
                filt = calculate("ae-codimension-tm-filt", variables=variables, components=components)
                ours = self.check(variables, components, atlas["value"])
                self.assertEqual(filt["value"], ours["value"])

    def test_quasi_homogeneous_returns_atlas_answer(self):
        result = tm_init(("x", "y"), ["x^2+y^5", "x*y"])
        self.assertEqual((result["status"], result["finite"], result["value"]), ("quasi_homogeneous", True, 20))
        self.assertEqual(result["weights"], [5, 2])

    def test_not_applicable(self):
        # Every initial part of this germ (all faces of the Newton polygons)
        # is either not finite or proved infinite by Atlas.
        result = tm_init(("x", "y"), ["x^2+y^3", "x*y+y^4", "x^5+y^7+x^3*y^3"])
        self.assertEqual(result["status"], "not_applicable")
        self.assertIsNone(result["finite"])
        self.assertIsNone(result["value"])
        self.assertTrue(all(c["outcome"] != "usable" for c in result["candidates"]))

    def test_zero_component_is_not_applicable(self):
        result = tm_init(("x", "y"), ["x", "y^2", "0"])
        self.assertEqual(result["status"], "not_applicable")

    def test_components_must_vanish_at_origin(self):
        with self.assertRaises(Exception):
            tm_init(("t",), ["1+t", "t^3"])


class AeTmInitForms(unittest.TestCase):
    """The vector form (default) and the scalar form (p = n+1, grade two) agree."""

    def run_form(self, form, call):
        with mock.patch.dict(os.environ, {"ATLAS_TM_INIT_FORM": form}):
            done = run_script('x, y = coordinates("x", "y")\n'
                              f'r = {call}\n'
                              'print(r.json)\n')
        self.assertEqual(done.returncode, 0, done.stderr)
        return json.loads(done.stdout.strip().splitlines()[-1])["result"]

    def test_forms_agree(self):
        for call in ("ae_codimension_tm_init(x^3, y^4, (x+y)^5+(x+y)^7)",
                     "ae_codimension_tm_init(x, y^5+x*y^2, x^2*y+y^7+y^9)",
                     "ae_codimension_tm_init(x, y^4, x*y+y^6+y^7)"):
            with self.subTest(call=call):
                vector, scalar = self.run_form("vector", call), self.run_form("scalar", call)
                both = self.run_form("both", call)
                self.assertEqual(vector["form"], "vector")
                self.assertEqual(scalar["form"], "scalar")
                self.assertTrue(scalar["grade_two"])
                self.assertEqual(vector["value"], scalar["value"])
                self.assertEqual((both["vector_value"], both["scalar_value"]), (vector["value"], vector["value"]))
                self.assertNotIn("forms_disagree", both)


class AeTmInitCertificates(unittest.TestCase):
    """The lifted dual certificate (ATLAS_TM_INIT_CERT=lifted) agrees with the exact prefix rank."""

    def run_cert(self, cert, names, call, extra=None):
        env = {"ATLAS_TM_INIT_CERT": cert, **(extra or {})}
        with mock.patch.dict(os.environ, env):
            done = run_script(f'{", ".join(names)} = coordinates({", ".join(repr(v) for v in names)})\n'
                              f'r = {call}\n'
                              'print(r.json)\n')
        self.assertEqual(done.returncode, 0, done.stderr)
        return json.loads(done.stdout.strip().splitlines()[-1])["result"]

    def test_lifted_agrees_with_prefix(self):
        for names, call, value in ((("x", "y"), "ae_codimension_tm_init(x, y^4, x*y+y^6+y^7)", 6),
                                   (("t",), "ae_codimension_tm_init(t^6+t^7, t^8+t^11, t^9+t^13)", 19),
                                   (("x", "y"), "ae_codimension_tm_init(x^3, y^4, (x+y)^5+(x+y)^6)", 300)):
            with self.subTest(call=call):
                prefix, lifted = self.run_cert("prefix", names, call), self.run_cert("lifted", names, call)
                self.assertEqual(prefix["certificate"], "prefix")
                self.assertEqual((prefix["status"], prefix["value"]), ("exact", value))
                self.assertEqual(lifted["certificate"], "lifted")
                self.assertEqual((lifted["status"], lifted["value"]), ("exact", value), lifted)
                self.assertGreaterEqual(lifted["primes_used"], 2)
                self.assertGreaterEqual(lifted["dual_generators"], 1)
                self.assertLessEqual(lifted["dual_generators"], value)
                self.assertEqual(lifted["lifted"]["orbit_rank"], value)
                self.assertIn("lifted_verify_ms", lifted["phases_ms"])

    def test_corrupted_functional_fails(self):
        result = self.run_cert("lifted", ("x", "y"), "ae_codimension_tm_init(x^3, y^4, (x+y)^5+(x+y)^6)",
                               {"ATLAS_TM_INIT_CORRUPT": "1"})
        self.assertTrue(result["lifted"]["corrupted"])
        self.assertEqual(result["status"], "upper_bound")
        self.assertIsNone(result["value"])
        self.assertEqual(result["upper_bound"], 300)
        self.assertIn("exact check", result["reason"])


class AeTmInitSession(unittest.TestCase):
    def test_session_function_agrees_with_ae_codimension(self):
        x, y = coordinates("x", "y")
        r = ae_codimension_tm_init(x, y**4, x*y + y**6 + y**7)
        self.assertEqual((r.finite, r.value, r.status, r.method), (True, 6, "exact", "tm_init"))
        self.assertEqual(r.value, ae_codimension(x, y**4, x*y + y**6 + y**7).value)
        self.assertEqual((r.weights, r.initial_codimension, r.form), ([5, 1], 7, "vector"))
        self.assertEqual(r.certificate, "prefix")
        self.assertGreaterEqual(r.columns, r.value)

    def test_script(self):
        done = run_script('x, y = coordinates("x", "y")\n'
                          'r = ae_codimension_tm_init(x, y^4, x*y+y^6+y^7)\n'
                          'print(r.finite, r.value, r.status, r.weights)\n')
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("True 6 exact [5, 1]", done.stdout)


if __name__ == "__main__":
    unittest.main()
