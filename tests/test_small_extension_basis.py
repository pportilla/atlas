"""Regression cases for native extension-field lex bases used by chart replay."""
import os
import random
import unittest
from unittest.mock import patch

from engine.finite_fields import GF
from engine.gpu_devices import triton_device
from engine.kernel_json import kernel_json
from engine.native_library import replay_scope


class SmallExtensionBasisTests(unittest.TestCase):
    def assert_basis(self, field, variables, generators, expected):
        domain = dict(characteristic=field.characteristic, coefficient_field=field.declaration,
                      variables=variables)
        got = kernel_json("atlas_prime_field", "chart_basis", relations=generators, **domain)
        want = [kernel_json("atlas_prime_field", "parse", source=f, **domain) for f in expected]
        self.assertCountEqual(got, want)

    def test_sparse_completion_and_canonical_reduction(self):
        for field in [GF(4), GF(8, modulus=[1, 1, 0, 1]), GF(9, modulus=[1, 0, 1]),
                      GF(8, modulus=[1, 0, 1, 1]), GF(16, modulus=[1, 1, 1, 1, 1]),
                      GF(25), GF(256), GF(289)]:
            with self.subTest(field=field.declaration):
                self.assert_basis(field, ["x", "y"], ["0", "a*x*y-1", "x-y", "2*a*x*y-2"],
                                  ["x-y", "y^2-1/a"])
                self.assert_basis(field, ["x", "y"], ["a*x+1", "a*x"], ["1"])
                self.assert_basis(field, ["x"], ["0", "0"], [])

    def test_input_and_intermediate_exponent_overflow(self):
        for n in (80, 2**62, 2**70):
            with self.subTest(n=n):
                # y^(2*n) first appears in an S-polynomial or a reduction.
                self.assert_basis(GF(4), ["x", "y"], [f"x-a*y^{n}", "x^2"],
                                  [f"x-a*y^{n}", f"y^{2*n}"])
        n = 2**62
        self.assert_basis(GF(4), ["x", "y"], [f"x-a*y^{n}", "x^5"],
                          [f"x-a*y^{n}", f"y^{5*n}"])
        self.assert_basis(GF(9), ["x", "y"], [f"({3**80}+1)*a*x+y", "y^2"],
                          ["x+y/a", "y^2"])

    def test_wide_prime_and_larger_extension(self):
        for field in (GF(101), GF(25), GF(289)):
            n = 2**80 + 13
            c = "17" if field.degree == 1 else "a"
            self.assert_basis(field, ["x", "y"], [f"x-{c}*y^{n}", "x^2"],
                              [f"x-{c}*y^{n}", f"y^{2*n}"])

    def test_sparse_bases_against_prime_field_elimination(self):
        # A reduced monic K-basis, expanded with coefficients last, plus the
        # coefficient modulus is the reduced lex basis over the prime field.
        rng = random.Random(331)
        for k in (GF(4), GF(8), GF(9), GF(16), GF(25), GF(256)):
            prime = GF(k.characteristic)
            variables = ["x", "y", "z"]
            domain = dict(characteristic=k.characteristic, coefficient_field=k.declaration, variables=variables)
            lifted = dict(characteristic=k.characteristic, coefficient_field=prime.declaration,
                          variables=variables + ["a"])
            modulus = "+".join(f"{c}*a^{i}" for i, c in enumerate(k.modulus) if c)
            modulus_row = kernel_json("atlas_prime_field", "parse", source=modulus, **lifted)
            for _ in range(12):
                generators = [
                    "+".join(rng.choice(["1", "a", "(a+1)"]) + "*" + rng.choice(
                        ["x^2", "x*y", "y*z", "z^2", "x", "y", "z", "1"]) for _ in range(4))
                    for _ in range(3)
                ]
                basis = kernel_json("atlas_prime_field", "chart_basis", relations=generators, **domain)
                reference = kernel_json("atlas_prime_field", "chart_basis", relations=generators + [modulus],
                                        **lifted)
                if modulus_row in reference:
                    reference.remove(modulus_row)
                self.assertCountEqual(basis, reference, (k.declaration, generators))

    def test_restriction_of_scalars_with_free_columns_and_inconsistency(self):
        names = [f"x{i}" for i in range(10)]
        f = "x1+a*x4+x9+a"
        g = "x3+(a+1)*x9-1"
        for field in (GF(4), GF(8), GF(9), GF(16)):
            with self.subTest(field=field):
                equations = [f"({f})+a*({g})", f"({f})+(a+1)*({g})",
                             f"a*({f})", f"a^2*({g})", "0", f"a*({f})+({g})"]
                self.assert_basis(field, names, equations, [f, g])
                self.assert_basis(field, names, equations + [f"({g})+a"], ["1"])
                self.assert_basis(field, names, equations + ["x8^2-a"], [f, g, "x8^2-a"])

    @unittest.skipUnless(triton_device(), "Requires a Triton device")
    def test_device_affine_linear_basis(self):
        names = [f"x{i}" for i in range(10)]
        field = GF(4)
        inputs = [f"x{i}+a*x9+1" for i in range(8)]
        with patch.dict(os.environ, {"ATLAS_DEVICE_MIN_WORK": "0", "RESOLUTION_GPU_BACKEND": "triton"}):
            with replay_scope("gpu") as scope:
                self.assert_basis(field, names, inputs, inputs)
                self.assertTrue(scope.report()["device_stages"])
