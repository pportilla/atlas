"""Reduced finite-field bases for polynomial rings and chart replay."""
import os
import random
import unittest
from unittest.mock import patch

from engine.finite_fields import GF
from engine.gpu_devices import triton_device
from engine.kernel_json import kernel_json
from engine.native_library import replay_scope


class SmallExtensionBasisTests(unittest.TestCase):
    def assert_basis(self, field, variables, generators, expected, order="lex"):
        domain = dict(characteristic=field.characteristic, coefficient_field=field.declaration,
                      variables=variables)
        got = kernel_json("atlas_prime_field", "chart_basis", relations=generators, order=order, **domain)
        want = [kernel_json("atlas_prime_field", "parse", source=f, **domain) for f in expected]
        self.assertCountEqual(got, want)

    def test_grevlex_removes_redundant_heads_and_reduces_tails(self):
        for field in (GF(7), GF(4), GF(257), GF(289)):
            c = "2" if field.degree == 1 else "a"
            variables = ["x", "y", "free"]
            rows = [f"{c}*x^3-{c}*x*y", "x^2-y", "x*y-1", "0"]
            expected = ["x^2-y", "x*y-1", "y^2-x"]
            with self.subTest(field=field.declaration):
                for generators in (rows, list(reversed(rows))):
                    self.assert_basis(field, variables, generators, expected, "grevlex")
                self.assert_basis(field, variables, ["x+y", "y"], ["x", "y"], "grevlex")
                self.assert_basis(field, variables, ["x+y", "y", "x+1"], ["1"], "grevlex")
                self.assert_basis(field, variables, ["0"], [], "grevlex")

    def test_grevlex_survives_input_and_intermediate_exponent_overflow(self):
        for field in (GF(7), GF(4)):
            c = "3" if field.degree == 1 else "a"
            scale = field.characteristic**85 + 1
            for n in (80, 2**70 + 5):
                with self.subTest(field=field.declaration, n=n):
                    f = f"x^{n}-{c}*y^{n-1}"
                    g = f"x*y^{n-1}-1"
                    # The S-polynomial creates a y power outside the packed range.
                    expected = [f, g, f"y^{2*(n-1)}-x^{n-1}/{c}"]
                    self.assert_basis(field, ["x", "y"], [f"{scale}*({f})", g], expected, "grevlex")

    def test_grevlex_triangular_linear_systems(self):
        for n in (8, 16):
            names = [f"x{i}" for i in range(n)]
            rows = ["+".join(names[i:]) for i in range(n)]
            self.assert_basis(GF(7), names, rows, names, "grevlex")

    def test_grevlex_batched_positive_dimensional_ideal(self):
        names = [f"x{i}" for i in range(6)]
        for field, c in ((GF(7), "3"), (GF(4), "a")):
            reduced = [f"{x}^2-{c}*{names[(i+1) % len(names)]}" for i, x in enumerate(names)]
            mixed = [f"({a})+{c}*({b})" for a, b in zip(reduced, reduced[1:])] + [reduced[-1]]
            self.assert_basis(field, [*names, "free"], mixed, reduced, "grevlex")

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

    @staticmethod
    def quadratic_chain(scalar):
        names = [f"x{i}" for i in range(6)]
        t = names[-1]
        # An invertible change u_i = x_i + t followed by triangular row
        # operations obscures a chain whose lex relations follow by substitution.
        u = [f"({x}+{t})" for x in names[:-1]] + [t]
        equations = [f"{u[0]}-{scalar}*{u[1]}^2", *[
            f"{u[i]}-{u[i+1]}^2" for i in range(1, 5)], f"{t}^2-{u[0]}-{t}-1"]
        mixed = [f"({f})+{scalar}*({g})" for f, g in zip(equations, equations[1:])]
        mixed += [equations[-1], mixed[0], "0"]
        expected = [f"x0-({t}^2-2*{t}-1)", *[
            f"x{i}-({t}^{2**(5-i)}-{t})" for i in range(1, 5)],
            f"{t}^32-({t}^2-{t}-1)/{scalar}"]
        return names, mixed, expected

    def test_nonlinear_batch_and_change_of_order(self):
        for field in (GF(2), GF(7), GF(4), GF(9, modulus=[1, 0, 1]), GF(256)):
            with self.subTest(field=field):
                scalar = ("1" if field.characteristic == 2 else "3") if field.degree == 1 else "a"
                names, equations, expected = self.quadratic_chain(scalar)
                self.assert_basis(field, names, equations, expected)
                self.assert_basis(field, names, list(reversed(equations)), expected)
                self.assert_basis(field, names, equations + ["x5^2-x5-1", "x5"], ["1"])

    def test_order_conversion_with_lex_powers_above_127(self):
        names = [f"x{i}" for i in range(8)]
        t = names[-1]
        # All graded leading terms are quadrics. The lex basis needs both
        # x7^128 in a tail and x7^256 as a leading power.
        equations = [f"x{i}-x{i+1}^2" for i in range(7)] + ["x0^2-a"]
        expected = [f"x{i}-{t}^{2**(7-i)}" for i in range(7)] + [f"{t}^256-a"]
        self.assert_basis(GF(4), names, equations, expected)

    def test_positive_dimension_and_wide_lex_fallback(self):
        names, equations, expected = self.quadratic_chain("a")
        self.assert_basis(GF(4), [*names, "free"], equations, expected)
        for field, scalar in ((GF(7), "3"), (GF(4), "a")):
            n = 2 ** 80 + 7
            self.assert_basis(field, names,
                              [f"x0-{scalar}*x1^{n}", "x0^2", *names[2:]],
                              [f"x0-{scalar}*x1^{n}", f"x1^{2*n}", *names[2:]])

    @unittest.skipUnless(triton_device(), "Requires a Triton device")
    def test_device_nonlinear_batch(self):
        field = GF(4)
        names, equations, expected = self.quadratic_chain("a")
        with patch.dict(os.environ, {"ATLAS_DEVICE_MIN_WORK": "0", "RESOLUTION_GPU_BACKEND": "triton"}):
            with replay_scope("gpu") as scope:
                self.assert_basis(field, names, equations, expected)
                self.assertTrue(scope.report()["device_stages"])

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
            for order in ("lex", "grevlex"):
                with replay_scope("gpu") as scope:
                    self.assert_basis(field, names, inputs, inputs, order)
                    self.assertTrue(scope.report()["device_stages"])
