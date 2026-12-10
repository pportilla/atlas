"""The ThomMather Global method (native/ae_tm_global.cpp) through dispatch, the session and scripts.

Expected values are A_e-codimensions from the literature (Mond 1985, Sharland) and the
values of ae_codimension; global lengths L, module sizes pl and the hypotheses are those of
AeCodimFixedXGlobal of ThomMather.lib (AeGlobalTargetNormal, AeGlobalExact).
"""
import unittest

from engine.session_algebra import ae_codimension, ae_codimension_tm_global
from engine.session_polynomial import coordinates
from tests.cli_support import run_script
from tests.test_local_algebra_singular import calculate


def tm_global(variables, components):
    return calculate("ae-codimension-tm-global", variables=variables, components=components)


class AeTmGlobalValues(unittest.TestCase):
    def check(self, variables, components, value, exact=True):
        result = tm_global(variables, components)
        self.assertEqual(result["method"], "tm_global")
        self.assertEqual(result["exact"], exact, result)
        self.assertEqual(set(result["phases_ms"]) - {"fst", "hypotheses", "eliminate", "std", "length",
                                                          "modular_std", "upper", "exact_ranks", "jets"}, set())
        if value == "inf":
            self.assertIs(result["finite"], False, result)
            self.assertEqual((result["status"], result["tm_code"]), ("infinite", -1))
        elif value is None:
            self.assertIsNone(result["finite"], result)
            self.assertEqual((result["status"], result["tm_code"]), ("no_answer", -2))
        else:
            self.assertIs(result["finite"], True, result)
            self.assertEqual((result["status"], result["value"]), ("finite", value), result)
            self.assertEqual(result["tm_code"], value if exact else -2)
        return result

    def test_quasi_homogeneous(self):
        for variables, components, value, positions in (
                (("t",), ["t^2", "t^3"], 1, 4),
                (("t",), ["t^3", "t^4"], 3, 6),
                (("x", "y"), ["x", "y^2", "y^3+x^2*y"], 1, 6),
                (("x", "y"), ["x", "x*y+y^5", "y^3"], 2, 9),
                (("x", "y"), ["x", "y^2", "x^3*y+y^5"], 4, 6),
                (("x", "y", "z"), ["x", "y^2+x^2*z", "z^2-x^2*y", "y^3+y^2*z+y*z^2-z^3"], 78, 16),
                (("x", "y"), ["x^4", "y^5", "(x+y)^7"], 3099, 57)):
            with self.subTest(components=components):
                result = self.check(variables, components, value)
                self.assertTrue(result["hypotheses"]["quasi_homogeneous"])
                self.assertEqual(result["positions"], positions)
                # Graded: the global length is the length at 0.
                self.assertEqual(result["global_length"], value)

    def test_not_a_finite(self):
        result = self.check(("x", "y"), ["x", "y^2", "0"], "inf")
        self.assertEqual(result["global_length"], -1)
        # Not of finite singularity type: decided before any elimination.
        result = self.check(("x", "y"), ["x", "x*y", "x*y^2"], "inf")
        self.assertNotIn("eliminate", result["phases_ms"])

    def test_hypotheses_fail(self):
        # S_1 times a unit: the sheet y = 1 also maps to 0 (AeSigmaFinite org = 0). The value
        # is only an upper bound (the codimension is 1); AeCodimFixedXGlobal answers -2.
        result = self.check(("x", "y"), ["x", "y^2*(1-y)", "(y^3+x^2*y)*(1-y)"], 5, exact=False)
        self.assertEqual((result["hypotheses"]["holds"], result["hypotheses"]["org"]), (False, False))
        # Infinite length proves nothing without the hypotheses.
        result = self.check(("x", "y"), ["x", "y^2+y^3", "x*y"], None, exact=False)
        self.assertIn("proves nothing", result["reason"])

    def test_components_must_vanish_at_origin(self):
        with self.assertRaises(Exception):
            tm_global(("t",), ["1+t", "t^3"])


class AeTmGlobalImplementations(unittest.TestCase):
    """ATLAS_TM_GLOBAL_IMPL=old keeps the previous implementation; the default (new) adds the
    modular global length U, proved >= L on graded modules, and ATLAS_TM_GLOBAL_CERT=ranks
    replaces the exact standard basis by exact graded ranks."""

    def run_with(self, env, variables, components):
        import os
        saved = {k: os.environ.get(k) for k in env}
        os.environ.update(env)
        try:
            return tm_global(variables, components)
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    def test_old_new_and_ranks_agree(self):
        for variables, components, value in (
                (("t",), ["t^3", "t^4"], 3),
                (("x", "y"), ["x", "y^2", "x^3*y+y^5"], 4),
                (("x", "y", "z"), ["x", "y^2+x^2*z", "z^2-x^2*y", "y^3+y^2*z+y*z^2-z^3"], 78)):
            with self.subTest(components=components):
                old = self.run_with({"ATLAS_TM_GLOBAL_IMPL": "old"}, variables, components)
                new = self.run_with({"ATLAS_TM_GLOBAL_IMPL": "new"}, variables, components)
                ranks = self.run_with({"ATLAS_TM_GLOBAL_IMPL": "new", "ATLAS_TM_GLOBAL_CERT": "ranks"},
                                      variables, components)
                for r in (old, new, ranks):
                    self.assertEqual((r["value"], r["exact"]), (value, True), r)
                self.assertNotIn("modular_std", old["phases_ms"])
                self.assertEqual(new["modular_global_length"], value)
                self.assertNotIn("std", ranks["phases_ms"])


class AeTmGlobalSession(unittest.TestCase):
    def test_session_function_agrees_with_ae_codimension(self):
        x, y = coordinates("x", "y")
        r = ae_codimension_tm_global(x, y**2, x**3*y + y**5)
        self.assertEqual((r.finite, r.value, r.status, r.exact, r.method), (True, 4, "finite", True, "tm_global"))
        self.assertEqual(r.value, ae_codimension(x, y**2, x**3*y + y**5).value)
        self.assertEqual(r.local_colength, 2)
        self.assertGreaterEqual(r.std["elements"], 1)

    def test_script(self):
        done = run_script('x, y = coordinates("x", "y")\n'
                          'r = ae_codimension_tm_global(x, y^2, y^3+x^2*y)\n'
                          'print(r.finite, r.value, r.status, r.exact)\n')
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("True 1 finite True", done.stdout)


if __name__ == "__main__":
    unittest.main()
