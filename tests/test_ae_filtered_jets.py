"""Filtered jets certify map germs whose exact coefficients grow.

The last component of each map in CASES mixes two degrees of x+y, so no positive
weights make the map homogeneous and only the filtered jets apply. At their
reported jet degrees, exact rational jets without the residue screen give the
same counts and full tails, so each value was also certified independently.
"""
import re
import unittest

from engine.algebra import dispatch


# The first primes above 2^61. The native screen starts its search here.
SCREEN_PRIMES = (2305843009213693967, 2305843009213693973)

CASES = [
    (("x^2", "y^3", "(x+y)^5+(x+y)^7"), 78),
    (("x^2", "y^3", "(x+y)^7+(x+y)^9"), 158),
    (("x^2", "y^3", "(x+y)^7+(x+y)^10"), 164),
    (("x^2", "y^5", "(x+y)^5+(x+y)^7"), 234),
    (("x^2", "y^5", "(x+y)^7+(x+y)^10"), 445),
]


def ae_codimension(components, variables=("x", "y")):
    ring = {"field": "QQ", "variables": list(variables), "order": "grevlex"}
    request = {"operation": "ae-codimension", "ring": ring, "operands": {"components": list(components)},
               "compute": "cpu"}
    return dispatch(request)["result"]


def source_change(components):
    # A triangular automorphism fixing the origin.
    return tuple(re.sub(r"\bx\b", "(x+2*y^2)", f) for f in components)


def target_change(components):
    # Add the square of the first target coordinate to the last, then cycle
    # it to the front. The inverse is again polynomial.
    return (f"({components[-1]})+({components[0]})^2", *components[:-1])


class FilteredJetCertificates(unittest.TestCase):
    def check(self, components, expected):
        result = ae_codimension(components)
        self.assertEqual((result["finite"], result["value"], result["method"]),
                         (True, expected, "extended_tangent_jets"), result)

    def test_filtered_projection_after_jet_limit(self):
        for x, y in (("x", "y"), ("(2*x-y)", "(x+3*y)")):
            third = f"({x}+{y})^11+({x}+{y})^13"
            for f in [(f"{x}^5", f"{y}^6", third),
                      (f"{third}+7*{x}^10", f"18446744073709551617/13*{y}^6", f"{x}^5")]:
                with self.subTest(f=f):
                    result = ae_codimension(f)
                    self.assertEqual((result["finite"], result["value"], result["method"]),
                                     (True, 8853, "filtered_projection_ranks"))

    def test_filtered_projection_with_square_free_initial_forms(self):
        # The leading binary forms have no repeated factors. This exercises
        # the signed minors and their nonunit ideal without a curve divisor.
        result = ae_codimension(("x^4+2*x*y^3+3*y^4", "x^5+x*y^4-2*y^5",
                                 "x^7+y^7+3*x^6*y+x^9"))
        self.assertEqual((result["finite"], result["value"], result["method"]),
                         (True, 1619, "filtered_projection_ranks"))

    def test_line_restriction_detects_missing_normal_directions(self):
        # Along y=0 all target fields are even. The linear functional
        # v_2-2*x^2*v_1 kills the Jacobian on that line, so every odd
        # series survives. Exercise this under source and target changes.
        for x, y in (("x", "y"), ("(2*x-y)", "(x+3*y)")):
            components = (f"{x}^2+{y}^3", f"{y}^3+{x}^4", f"{x}^4*{y}+{x}*{y}^4+{y}^6")
            for f in (components, target_change(components)):
                with self.subTest(components=f):
                    result = ae_codimension(f)
                    self.assertEqual((result["finite"], result["value"], result["method"]),
                                     (False, None, "restricted_tangent_module"))

    def test_isolated_specialization_is_not_an_infinite_certificate(self):
        # In the odd residue on the x-axis the transverse derivative
        # contributes x*(1-u), u=x^2. The matrix drops rank at u=1,
        # the very first evaluation, but has full generic rank.
        self.check(("x^2", "y^3+x^4+(1-x^2)*x*y", "x^2*y+y^4"), 22)

    def test_higher_residues_on_a_line(self):
        # On y=0 all targets belong to QQ[[x^d]]. For d=3 the matrix
        # is square and v_2-6*x^3*v_1 annihilates both derivatives.
        # For d=4 there are more nonconstant residues than source columns.
        for f in (("1/3*x^3+y^2", "x^6+y^3", "x^9+x^2*y+y^4"),
                  ("x^4+y^3", "x^8+y^4", "x^12+x^2*y+y^6")):
            with self.subTest(components=f):
                result = ae_codimension(f)
                self.assertEqual((result["finite"], result["method"]), (False, "restricted_tangent_module"))

    def test_nonmonomial_curve_jets(self):
        for components, value in [
            (["t^7+t^8", "t^11+2*t^13", "t^15+t^17"], 33),
            (["t^7+t^8", "t^10+t^11+t^13"], 18),
        ]:
            with self.subTest(components=components):
                result = ae_codimension(components, variables=("t",))
                self.assertEqual((result["finite"], result["value"], result["contact_order"]),
                                 (True, value, 7))

    def test_mixed_and_plane_module_jets(self):
        self.check(("x^2+y^3", "y^2+x^3", "x^3+x*y^2+x^2*y-y^3+x^5"), 10)
        self.check(("x", "x*y+y^9+x^2*y^3+y^10"), 12)

    def test_growing_coefficients_reach_a_certificate(self):
        for components, expected in CASES:
            with self.subTest(components=components):
                self.check(components, expected)

    def test_coordinate_changes_preserve_the_codimension(self):
        # Every coefficient of the jets changes. The source change of the
        # last map needs the most exact work, about four times the original.
        for components, expected in CASES[:4]:
            for changed in (source_change(components), target_change(components)):
                with self.subTest(map=changed):
                    self.check(changed, expected)

    def test_full_layer_probes_the_first_possible_contact_window(self):
        result = ae_codimension(("x^3+x*y+y^5", "y^3+2*x*y+x^4"))
        self.assertEqual((result["finite"], result["value"], result["contact_order"]), (True, 10, 3))
        self.assertLessEqual(result["jet_degree"], 10)

    def test_terms_above_the_certificate_may_have_wide_exponents(self):
        components, expected = CASES[0]
        self.check((*components[:2], f"({components[2]})+x^18446744073709551617"), expected)

    def test_screen_avoids_primes_that_divide_a_coefficient(self):
        # Scaling a target coordinate preserves the codimension. These
        # factors rule out the first screening primes for the whole map.
        components, expected = CASES[0]
        first, second = SCREEN_PRIMES
        for factor in (f"{first}", f"1/{first}", f"{first}*{second}", f"1/({first}*{second})"):
            with self.subTest(factor=factor):
                self.check((*components[:2], f"{factor}*({components[2]})"), expected)


if __name__ == "__main__":
    unittest.main()
