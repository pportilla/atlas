"""The normal-space basis of the Filt method and presentations of finite maps.

Native code: native/ae_tm_filt.cpp (basis) and native/pushforward_presentation.cpp.
The expected values were compared with AeNormalFixedXFilt of ThomMather.lib and
GlobFitting of FiniteMapGlobal.lib in Singular.
"""
import json
import os
import unittest
from unittest import mock

from engine.session_algebra import ae_normal_tm_filt, fitting_ideal, pushforward_presentation
from engine.session_polynomial import coordinates
from tests.cli_support import run_script
from tests.test_local_algebra_singular import calculate


def presentation(variables, components):
    return calculate("pushforward-presentation", variables=variables, components=components)


class NormalBasis(unittest.TestCase):
    def test_normal_basis_has_codimension_many_monomial_vectors(self):
        x, y = coordinates("x", "y")
        r = ae_normal_tm_filt(x, y**2, x**3*y + y**5)
        self.assertEqual((r.finite, r.value, len(r.basis)), (True, 4, 4))
        self.assertEqual([tuple(map(str, v)) for v in r.basis],
                         [("0", "0", "y"), ("0", "0", "x*y"), ("0", "0", "y^3"), ("0", "0", "x*y^3")])
        stable = ae_normal_tm_filt(x, y**2, x*y)
        self.assertEqual((stable.value, stable.basis), (0, ()))
        self.assertIsNone(ae_normal_tm_filt(x, y**2, 0*x).basis)

    def test_normal_basis_agrees_between_implementations(self):
        seen = []
        for impl in ("new", "old"):
            with mock.patch.dict(os.environ, {"ATLAS_TM_FILT_IMPL": impl}):
                done = run_script('x, y = coordinates("x", "y")\n'
                                  'r = ae_normal_tm_filt(x, y^3, x*y+y^5)\nprint(r.json)\n')
            self.assertEqual(done.returncode, 0, done.stderr)
            result = json.loads(done.stdout.strip().splitlines()[-1])["result"]
            self.assertEqual(result["impl"], impl)
            seen.append((result["value"], [(b["component"], b["monomial"]) for b in result["normal_basis"]]))
        self.assertEqual(seen[0], seen[1])
        self.assertEqual(int(seen[0][0]), len(seen[0][1]))

    def test_normal_basis_at_prompt_and_in_script(self):
        script = run_script('x, y = coordinates("x", "y")\nr = ae_normal_tm_filt(x, y^2, y^3+x^2*y)\n'
                            'print(r.value, r.basis)\n')
        self.assertEqual((script.returncode, script.stdout.strip()), (0, "1 ((0, 0, y),)"), script.stderr)


class Presentation(unittest.TestCase):
    def test_presentation_of_the_cross_cap_family(self):
        r = presentation(("x", "y"), ["x", "y^2", "y^3+x^2*y"])
        self.assertTrue(r["finite"])
        self.assertEqual(r["generators"], ["1", "y"])
        self.assertEqual((r["rows"], len(r["matrix"]), len(r["matrix"][0])), (2, 2, r["columns"]))
        ideals = {row["index"]: row["generators"] for row in r["fitting_ideals"]}
        self.assertEqual(ideals[0], ["T1^4*T2+2*T1^2*T2^2+T2^3-T3^2"])
        self.assertEqual(ideals[1], ["T1^2+T2", "T3"])
        self.assertEqual(ideals[2], ["1"])

    def test_known_fitting_ideals(self):
        for variables, components, image in (
                (("t",), ["t^2", "t^3"], ["T1^3-T2^2"]),
                (("x", "y"), ["x", "y^2", "x*y"], ["T1^2*T2-T3^2"]),
                (("x", "y"), ["x", "y", "x^2+y^3"], ["T2^3+T1^2-T3"])):
            with self.subTest(components=components):
                r = presentation(variables, components)
                self.assertEqual(r["fitting_ideals"][0]["generators"], image)

    def test_target_names_avoid_the_source_coordinates(self):
        r = presentation(("T1", "s"), ["T1", "s^2"])
        self.assertEqual(r["target_variables"], ["T_1", "T_2"])
        self.assertEqual(r["fitting_ideals"][0]["generators"], [])

    def test_map_that_is_not_finite(self):
        r = presentation(("x", "y"), ["x", "x*y"])
        self.assertFalse(r["finite"])
        self.assertEqual(r["status"], "not_finite")
        self.assertIn("y is not integral", r["reason"])
        x, y = coordinates("x", "y")
        p = pushforward_presentation(x, x*y)
        self.assertEqual((p.finite, p.matrix, p.fitting_ideals), (False, None, None))
        with self.assertRaisesRegex(ValueError, "not a finitely generated module"):
            fitting_ideal(x, x*y)

    def test_fitting_ideals_at_prompt_and_in_script(self):
        script = run_script('S = ring("x", "y")\nR = ring("X", "Y", "Z")\n'
                            'phi = hom(R, S, images=(x, y^2, y^3+x^2*y))\n'
                            'r = pushforward_presentation(phi)\n'
                            'print(r.generators, r.target == R, len(r.matrix), len(r.relations))\n'
                            'print(fitting_ideal(phi).generators, fitting_ideal(phi, index=1).generators,'
                            ' fitting_ideal(phi, index=7).generators)\n'
                            'print(fitting_ideal(x^2, y^2, x*y).parent)\n')
        self.assertEqual(script.returncode, 0, script.stderr)
        self.assertEqual(script.stdout.splitlines(),
                         ["(1, y) True 2 3", "(X^4*Y+2*X^2*Y^2+Y^3-Z^2,) (X^2+Y, Z) (1,)", "QQ[T1, T2, T3]"])

    def test_inputs_are_checked(self):
        script = run_script('S = ring("x", "y")\nR = ring("X", "Y")\n'
                            'print(pushforward_presentation(x, y^2, x*y, target=R))\n')
        self.assertNotEqual(script.returncode, 0)
        self.assertIn("one coordinate for each component", script.stderr)
        script = run_script('S = ring("x", "y")\nprint(fitting_ideal(x, y^2, index=-1))\n')
        self.assertIn("nonnegative integer", script.stderr)


if __name__ == "__main__":
    unittest.main()
