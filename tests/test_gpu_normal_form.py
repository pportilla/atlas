import os
import unittest
from unittest.mock import patch

from engine.gpu_devices import available_devices
from engine.gpu_normal_form import _apply, _opencl_witnesses, membership, normal_form
from engine.native_library import _kernel, replay_scope


class MonomialNormalFormTests(unittest.TestCase):
    # One full and one partial Triton block, large admissible exponents, a
    # rational surviving coefficient, and the same term divisible by two heads.
    basis = [(7, 11, 0), (6, 0, 21), (32767, 0, 0)]
    terms = [(i % 17, i % 19, i % 23) for i in range(121)] + [(32767, 0, 0)]

    @staticmethod
    def expected(terms, basis):
        return [next((j for j, head in enumerate(basis)
                      if all(h <= e for h, e in zip(head, term))), -1) for term in terms]

    @staticmethod
    def row(terms, coefficient="3/7"):
        return ";".join(f"{coefficient} {a} {b} {c}" for a, b, c in terms)

    def test_host_rejects_bad_divisibility(self):
        witnesses = self.expected(self.terms, self.basis)
        row = self.row(self.terms)
        remainder, member, removed = _apply(row, self.basis, witnesses)
        self.assertEqual((member, removed), (False, sum(j != -1 for j in witnesses)))
        for i, bad in ((0, 0), (121, -1), (0, len(self.basis)), (0, -2), (0, 2**40)):
            with self.subTest(i=i, bad=bad), self.assertRaisesRegex(ArithmeticError, "Host rejected"):
                changed = witnesses.copy()
                changed[i] = bad
                _apply(row, self.basis, changed)
        for changed in ([], witnesses[:-1], [*witnesses, -1]):
            with self.subTest(count=len(changed)), self.assertRaisesRegex(ArithmeticError, "Incomplete"):
                _apply(row, self.basis, changed)
        # The kernel checks witnesses against its own reading of the row, so
        # a transport that misreads an exponent cannot delete a term.
        shifted = self.row([(0, 0, 0)] + self.terms[1:])
        with self.assertRaisesRegex(ArithmeticError, "Host rejected"):
            _apply(shifted, self.basis, [0] + witnesses[1:])
        for malformed in ("3/7 1 2", "3/7 1 2 3 4", "3/7 -1 0 0", ";".join([row, ""])):
            with self.subTest(row=malformed[-12:]), self.assertRaises(ArithmeticError):
                _apply(malformed, self.basis, witnesses[:1 + malformed.count(";")])

    def test_membership_is_the_host_verdict(self):
        from engine.algebra_execution import algebra_execution
        basis = ["1 7 11 0", "1 6 0 21", "1 32767 0 0"]
        divisible = [(7 + i % 5, 11 + i % 3, i % 4) for i in range(64)]
        heads = [(7, 11, 0), (6, 0, 21), (32767, 0, 0)]
        for terms, expected in ((divisible, True), (divisible + [(0, 0, 1)], False)):
            reference = self.expected(terms, heads)
            with self.subTest(member=expected), \
                    patch("engine.gpu_normal_form._opencl_witnesses", return_value=reference), \
                    algebra_execution("gpu", backend="opencl"):
                self.assertIs(membership(("a", "b", "c"), basis, self.row(terms)), expected)

    def test_selection_and_host_verified_exact_coefficients(self):
        from engine.algebra_execution import algebra_execution
        basis = ["1 7 11 0", "1 6 0 21", "1 32767 0 0"]
        chunks = [f"-1234567890987654321/17 {a} {b} {c}" for a,b,c in self.terms]
        row = ";".join(chunks)
        reference = self.expected(self.terms, self.basis)
        answer = ";".join(s for s,j in zip(chunks, reference) if j == -1)
        with patch("engine.gpu_normal_form._opencl_witnesses", return_value=reference) as launch:
            with algebra_execution("gpu", backend="opencl") as run:
                self.assertEqual(normal_form(("a", "b", "c"), basis, row), answer)
                stage = run.report()["stages"][-1]
                self.assertEqual(stage["operation"], "monomial_normal_form")
                self.assertEqual(stage["terms"], len(chunks))
                self.assertEqual(stage["removed"], sum(j != -1 for j in reference))
            for compute in ("cpu", "auto"):
                with replay_scope(compute, backend="opencl"):
                    self.assertIsNone(normal_form(("a", "b", "c"), basis, row))
            with replay_scope("gpu", backend="opencl"):
                self.assertIsNone(normal_form(("a", "b", "c"), basis, chunks[1]))
                self.assertIsNone(normal_form(("a", "b", "c"), [";".join(basis)], row))
                self.assertIsNone(normal_form(("a", "b", "c"), basis, row+"*"+chunks[0]))
            launch.assert_called_once()

    def test_device_bounds_reject_unrepresentable_inputs_before_launch(self):
        from engine.gpu_normal_form import _device_reduction
        with replay_scope("gpu", backend="opencl"), patch("engine.gpu_normal_form._opencl_witnesses") as launch:
            for powers in ((32767, 1), (-1, 0), (2**70, 0)):
                row = ";".join(["1 " + " ".join(map(str, powers))] * 64)
                self.assertIsNone(_device_reduction(2, [powers] * 64, [(1, 0)], row))
            launch.assert_not_called()

    @unittest.skipIf(_kernel() is None, "Requires the compiled Atlas reducer")
    def test_rejected_result_retries_exact_cpu(self):
        from engine.algebra import dispatch
        request = {"operation": "normal-form", "compute": "gpu",
                   "ring": {"variables": ["x"], "field": "QQ", "order": "lex"},
                   "operands": {"ideal": ["x"], "polynomial": "(1+x)^63/7"}}
        with patch("engine.gpu_normal_form._opencl_witnesses", return_value=[-1]*64), \
                patch.dict(os.environ, RESOLUTION_GPU_BACKEND="opencl"):
            result = dispatch(request)
        self.assertEqual(result["result"]["polynomial"], "1/7")
        report = result["execution"]
        self.assertEqual(report["device"], "CPU")
        self.assertIn("Host rejected", " ".join(report["fallback_reasons"]))

    @unittest.skipIf(_kernel() is None, "Requires the compiled Atlas reducer")
    def test_membership_request_takes_the_device_verdict(self):
        from engine.algebra import dispatch
        from engine.groebner import NativeBasis
        divisible = "+".join(f"{j + 1}*x^{2 + j % 7}*y^{j // 7}" for j in range(70))
        guard = AssertionError("membership read a CPU remainder")
        for polynomial, expected in ((divisible, True), (divisible + "+z", False)):
            request = {"operation": "membership", "compute": "gpu",
                       "ring": {"variables": ["x", "y", "z"], "field": "QQ", "order": "grevlex"},
                       "operands": {"ideal": ["x^2", "y^3"], "polynomial": polynomial}}
            with self.subTest(member=expected), \
                    patch("engine.gpu_normal_form._opencl_witnesses",
                          side_effect=lambda terms, basis, index: self.expected(terms, basis)) as launch, \
                    patch.object(NativeBasis, "_cpu_remainder", side_effect=guard), \
                    patch.object(_kernel(), "atlas_groebner_contains", side_effect=guard), \
                    patch.dict(os.environ, RESOLUTION_GPU_BACKEND="opencl"):
                result = dispatch(request)
                launch.assert_called_once()
            self.assertIs(result["result"]["value"], expected)
            stage = result["execution"]["stages"][-1]
            self.assertEqual((stage["operation"], stage["host_verified"]), ("monomial_normal_form", True))

    def test_listed_physical_devices(self):
        devices = available_devices()
        if not devices:
            self.skipTest("Requires a physical GPU")
        expected = self.expected(self.terms, self.basis)
        for device in devices:
            with self.subTest(device=device):
                if device["backend"] == "opencl":
                    result = _opencl_witnesses(self.terms, self.basis, device["index"])
                else:
                    from engine.triton_monomial import witnesses
                    result = witnesses(self.terms, self.basis, device["torch_device"])
                self.assertEqual(list(result), expected)

    @unittest.skipIf(_kernel() is None, "Requires the compiled Atlas reducer")
    def test_membership_on_listed_physical_devices(self):
        from engine.algebra import dispatch
        devices = available_devices()
        if not devices:
            self.skipTest("Requires a physical GPU")
        divisible = "+".join(f"{j + 1}/{j + 2}*x^{2 + j % 7}*y^{j // 7}" for j in range(70))
        for device in devices:
            for polynomial, expected in ((divisible, True), (divisible + "+z^5", False)):
                request = {"operation": "membership", "compute": "gpu",
                           "ring": {"variables": ["x", "y", "z"], "field": "QQ", "order": "grevlex"},
                           "operands": {"ideal": ["x^2", "y^3"], "polynomial": polynomial}}
                with self.subTest(device=device["name"], member=expected), \
                        patch.dict(os.environ, RESOLUTION_GPU_BACKEND=device["backend"],
                                   RESOLUTION_GPU_INDEX=str(device["index"])):
                    result = dispatch(request)
                    self.assertIs(result["result"]["value"], expected)
                    stage = result["execution"]["stages"][-1]
                    self.assertEqual((stage["operation"], stage["backend"], stage["host_verified"]),
                                     ("monomial_normal_form", device["backend"], True))

    @unittest.skipUnless(os.getenv("TRITON_INTERPRET") == "1", "Requires Triton interpreter")
    def test_triton_interpreter(self):
        from engine.triton_monomial import witnesses
        self.assertEqual(witnesses(self.terms, self.basis, "cpu"), self.expected(self.terms, self.basis))
