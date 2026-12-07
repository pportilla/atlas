"""Filtered jets certify map germs whose exact coefficients grow.

The last component of each map mixes two degrees of x+y, so no positive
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


def ae_codimension(components):
    ring = {"field": "QQ", "variables": ["x", "y"], "order": "grevlex"}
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
