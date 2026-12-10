"""The ThomMather AeAlg method (native/ae_tm_alg.cpp) through dispatch, the session and scripts.

Expected values are A_e-codimensions from the literature (Mond 1985, Sharland) and the
values of ae_codimension; the certified data degrees K are those printed by AeAlgCore of
AeAlg.lib (target filtration, steps K + ceil(K/4) from K = 2, modular guidance).
"""
import os
import unittest

from engine.session_algebra import ae_codimension, ae_codimension_tm_alg
from engine.session_polynomial import coordinates
from tests.cli_support import run_script
from tests.test_local_algebra_singular import calculate


def tm_alg(variables, components):
    return calculate("ae-codimension-tm-alg", variables=variables, components=components)


class AeTmAlgValues(unittest.TestCase):
    def check(self, variables, components, value):
        result = tm_alg(variables, components)
        self.assertEqual(result["method"], "tm_alg")
        if value is None:
            self.assertIsNone(result["finite"], result)
            self.assertEqual(result["status"], "no_answer")
            self.assertEqual(result["tm_code"], -2)
        else:
            self.assertIs(result["finite"], True, result)
            self.assertEqual(result["status"], "finite")
            self.assertEqual(result["value"], value, result)
            self.assertEqual(result["tm_code"], value)
            # The certificate: the last step is the certified data degree.
            last = result["steps"][-1]
            self.assertTrue(last["ok"])
            self.assertEqual(last["K"], result["data_degree"])
            self.assertEqual(last["c"], value)
            # The modular run found the same degree and value.
            self.assertEqual((result["modular"]["K"], result["modular"]["tm_code"]), (result["data_degree"], value))
            self.assertEqual(set(result["phases_ms"]), {"setup", "improve", "tangent", "certificate", "modular"})
            if result["modular"].get("impl") == "new":
                # The screened certificate: the exact count at the smaller
                # level equals the modular count.
                screen = result["modular"]["screen"]
                self.assertTrue(screen["ok"], screen)
                self.assertEqual((screen["exact_c"], screen["modular_c"]), (value, value))
                self.assertLess(screen["exact_level"], result["data_degree"])
        return result

    def test_curves_and_surfaces(self):
        for variables, components, value, K in (
                (("t",), ["t^2", "t^3"], 1, 2),
                (("t",), ["t^3", "t^4"], 3, 2),
                (("x", "y"), ["x", "y^2", "y^3+x^2*y"], 1, 2),
                (("x", "y"), ["x", "x*y+y^5", "y^3"], 2, 2),
                (("x", "y"), ["x", "y^2", "x^3*y+y^5"], 4, 4),
                (("x", "y"), ["x", "x*y+y^3", "x*y^2+y^5"], 4, 3),
                (("x", "y", "z"), ["x", "y^2+x^2*z", "z^2-x^2*y", "y^3+y^2*z+y*z^2-z^3"], 78, 19)):
            with self.subTest(components=components):
                self.assertEqual(self.check(variables, components, value)["data_degree"], K)

    def test_corank_two_surface(self):
        result = self.check(("x", "y"), ["x^3", "y^4", "(x+y)^5+(x+y)^6"], 300)
        self.assertEqual((result["data_degree"], result["multiplicity"]), (15, 12))

    def test_choice_of_finite_components(self):
        # f_1 = 0 is not finite: the target is permuted.
        result = self.check(("t",), ["0", "t^2", "t^3"], 2)
        self.assertTrue(result["fhat"].startswith("components 2"), result["fhat"])
        result = self.check(("x", "y"), ["x*y", "x", "y^2", "y^3+x^2*y"], 1)
        self.assertTrue(result["fhat"].startswith("components 2 3"), result["fhat"])

    def test_no_answer(self):
        # Not A-finite: no certificate up to the budget (AeAlg cannot prove infinity).
        result = self.check(("x", "y"), ["x", "y^2", "0"], None)
        self.assertIn("certificate not reached", result["reason"])
        result = self.check(("x", "y"), ["x", "x*y", "x^2"], None)
        self.assertIn("not finite", result["reason"])

    def test_components_must_vanish_at_origin(self):
        with self.assertRaises(Exception):
            tm_alg(("t",), ["1+t", "t^3"])


class AeTmAlgOldAndNew(unittest.TestCase):
    """ATLAS_TM_ALG_IMPL=old keeps the first port; both must agree."""

    def run_impl(self, impl, variables, components):
        saved = os.environ.get("ATLAS_TM_ALG_IMPL")
        os.environ["ATLAS_TM_ALG_IMPL"] = impl
        try:
            return tm_alg(variables, components)
        finally:
            if saved is None:
                del os.environ["ATLAS_TM_ALG_IMPL"]
            else:
                os.environ["ATLAS_TM_ALG_IMPL"] = saved

    def test_agree(self):
        for variables, components in (
                (("t",), ["t^3", "t^4"]),
                (("x", "y"), ["x", "x*y+y^5", "y^3"]),
                (("x", "y"), ["x", "y^2", "x^3*y+y^5"]),
                (("x", "y"), ["x", "y^2", "0"])):
            with self.subTest(components=components):
                old = self.run_impl("old", variables, components)
                new = self.run_impl("new", variables, components)
                self.assertEqual(old["modular"]["impl"], "old")
                self.assertEqual(new["modular"]["impl"], "new")
                self.assertEqual((old["status"], old["value"], old.get("data_degree")),
                                 (new["status"], new["value"], new.get("data_degree")))
                self.assertEqual([s["c"] for s in old["modular"]["steps"]], [s["c"] for s in new["modular"]["steps"]])

    def test_non_monomial_fhat(self):
        # fhat = (y2+x, y3+xy) is not monomial: the module standard basis keeps
        # the certificate sparse (the old staged elimination is dense there).
        result = self.run_impl("new", ("x", "y"), ["y^2+x", "y^3+x*y", "y^5+x^3+x*y^2"])
        self.assertEqual(result["status"], "no_answer")
        self.assertEqual([s["c"] for s in result["modular"]["steps"]][:4], [6, 8, 10, 12])


class AeTmAlgSession(unittest.TestCase):
    def test_session_function_agrees_with_ae_codimension(self):
        x, y = coordinates("x", "y")
        r = ae_codimension_tm_alg(x, y**2, x**3*y + y**5)
        self.assertEqual((r.finite, r.value, r.status, r.method, r.data_degree), (True, 4, "finite", "tm_alg", 4))
        self.assertEqual(r.value, ae_codimension(x, y**2, x**3*y + y**5).value)
        self.assertGreaterEqual(len(r.steps), 1)
        self.assertEqual(r.multiplicity, 2)

    def test_script(self):
        done = run_script('x, y = coordinates("x", "y")\n'
                          'r = ae_codimension_tm_alg(x, y^2, y^3+x^2*y)\n'
                          'print(r.finite, r.value, r.status, r.data_degree)\n')
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("True 1 finite 2", done.stdout)


if __name__ == "__main__":
    unittest.main()
