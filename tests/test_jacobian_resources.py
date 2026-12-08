"""Resource budgets, injected expiry and transactional recovery in the native Jacobian ring kernel.

Budgets and faults are set through atlas_jacobian_testing, which acts only
when ATLAS_JACOBIAN_TESTING=1 is set. No test allocates a large matrix: the
32,661 by 32,661 example is checked through its metadata and the guard alone,
and the small cases use injected budgets of a few dozen entries.
"""
import ctypes
from fractions import Fraction
import json
import os
import unittest
from unittest.mock import patch

from engine import jacobian_ring
from engine.algebra import calculate_algebra
from engine.jacobian_ring import experiment, verify
from engine.native_library import _kernel
from engine.polynomial import LimitError
from engine.session import new_session
from engine.session_expressions import SessionError

ENTRY_LIMIT = 16000000            # entries of one dense matrix
BYTE_LIMIT = 4 * ENTRY_LIMIT * 8  # estimated bytes of the dense matrices of one step
EXPIRED = "time allowed"
TESTING = {"ATLAS_JACOBIAN_TESTING": "1"}


def _hook():
    library = _kernel()
    if library is None or not hasattr(library, "atlas_jacobian_testing"):
        return None
    function = library.atlas_jacobian_testing
    function.restype, function.argtypes = ctypes.c_char_p, (ctypes.c_char_p,)
    return function


def raw(**request):
    return json.loads(_hook()(json.dumps(request).encode()))


def testing(**request):
    reply = raw(**request)
    if "error" in reply:
        raise AssertionError(reply["error"])
    return reply["result"]


# This drives the native testing hook. pytest would collect it by its name.
testing.__test__ = False


def run(session, source):
    list(session.run(source))
    return session.variables


class _Hooked(unittest.TestCase):
    def setUp(self):
        if _hook() is None:
            self.skipTest("Build the native kernel with make groebner to test the Jacobian ring budgets.")
        environment = patch.dict(os.environ, TESTING)
        environment.start()
        self.addCleanup(environment.stop)
        testing(reset=True)
        self.addCleanup(testing, reset=True)

    def guard(self, rows, columns, copies=1):
        return testing(guard={"rows": rows, "columns": columns, "copies": copies})["guard"]

    def assertRefused(self, call, resource, operation=None):
        with self.assertRaises(LimitError) as caught:
            call()
        details = caught.exception.details
        self.assertEqual(details["resource"], resource, details)
        if operation is not None:
            self.assertEqual(details["operation"], operation, details)
        return details

    def assertExpired(self, call):
        with self.assertRaisesRegex(LimitError, EXPIRED):
            call()


class TestingHookTests(_Hooked):
    def test_hook_is_inert_without_the_environment_flag(self):
        for value in (None, "0", "yes"):
            with self.subTest(value=value):
                environment = dict(os.environ)
                environment.pop("ATLAS_JACOBIAN_TESTING", None)
                if value is not None:
                    environment["ATLAS_JACOBIAN_TESTING"] = value
                with patch.dict(os.environ, environment, clear=True):
                    reply = raw(limits={"dense_entries": 1}, expire_in_lift_after=1, guard={"rows": 1, "columns": 1})
                self.assertEqual(reply["error"]["code"], "unsupported")
                state = testing()
                self.assertEqual(state["limits"]["dense_entries"], ENTRY_LIMIT)
                self.assertEqual(state["armed"]["expire_in_lift_after"], 0)

    def test_hook_rejects_unknown_limits(self):
        reply = raw(limits={"dense": 3})
        self.assertEqual(reply["error"]["code"], "invalid_input")
        self.assertEqual(testing()["limits"], {"dense_entries": ENTRY_LIMIT, "dense_bytes": BYTE_LIMIT,
                                               "sparse_nonzeros": 16000000, "dense_export_entries": 16000000})


class DenseGuardTests(_Hooked):
    def test_entry_limit_is_inclusive(self):
        self.assertTrue(self.guard(4000, 4000)["allowed"])
        self.assertTrue(self.guard(ENTRY_LIMIT, 1)["allowed"])
        for rows, columns in ((ENTRY_LIMIT + 1, 1), (4000, 4001), (1, ENTRY_LIMIT + 1)):
            with self.subTest(rows=rows, columns=columns):
                verdict = self.guard(rows, columns)
                self.assertFalse(verdict["allowed"])
                details = verdict["details"]
                self.assertEqual((details["resource"], details["limit"]), ("dense_entries", ENTRY_LIMIT))
                self.assertEqual((details["rows"], details["columns"]), (rows, columns))
                self.assertEqual(int(details["entries"]), rows * columns)

    def test_zero_dimensions_need_no_entries(self):
        for rows, columns in ((0, 0), (0, 2**63 - 1), (2**63 - 1, 0)):
            with self.subTest(rows=rows, columns=columns):
                self.assertTrue(self.guard(rows, columns, copies=4)["allowed"])
        # A dimension that is not a FLINT index is refused even with no entries.
        details = self.guard(0, 2**64 - 1)["details"]
        self.assertEqual((details["resource"], details["limit"]), ("dense_dimension", 2**63 - 1))

    def test_products_that_overflow_a_word_are_refused_exactly(self):
        for rows, columns, copies in ((2**32, 2**32, 1), (2**62, 4, 1), (2**33, 2**31, 1), (2**63 - 1, 2**63 - 1, 4)):
            with self.subTest(rows=rows, columns=columns):
                details = self.guard(rows, columns, copies)["details"]
                self.assertEqual(details["resource"], "dense_entries")
                self.assertEqual(int(details["entries"]), rows * columns)
                self.assertEqual(int(details["estimated_bytes"]), rows * columns * copies * 8)
        # Entries within the budget, but bytes that wrap around a 64-bit word.
        details = self.guard(4000, 4000, 2**62)["details"]
        self.assertEqual((details["resource"], details["limit"]), ("dense_bytes", BYTE_LIMIT))
        self.assertEqual(int(details["estimated_bytes"]), 4000 * 4000 * 2**62 * 8)

    def test_byte_limit_counts_every_live_matrix(self):
        self.assertTrue(self.guard(4000, 4000, 4)["allowed"])
        details = self.guard(4000, 4000, 5)["details"]
        self.assertEqual((details["resource"], details["copies"], int(details["estimated_bytes"])),
                         ("dense_bytes", 5, 5 * 16000000 * 8))

    def test_large_sparse_identity_is_judged_by_metadata_only(self):
        # The degree 24 piece of sum x_i^10 in six variables: monomials with exponents at most 8.
        counts = [1]
        for _ in range(6):
            counts = [sum(counts[k - e] for e in range(9) if 0 <= k - e < len(counts)) for k in range(len(counts) + 8)]
        self.assertEqual(counts[24], 32661)
        before = testing()["dense_allocations"]
        session = new_session(None)
        names = ", ".join(f"x{i}" for i in range(6))
        quoted = ", ".join(f'"x{i}"' for i in range(6))
        J = run(session, f"{names} = coordinates({quoted})\n"
                         f"J = jacobian_ring({' + '.join(f'x{i}^10' for i in range(6))})\n")["J"]
        self.assertEqual(J.piece(24).dimension, 32661)
        # Multiplication by one is a sparse identity with 32,661 nonzeros; its dense
        # forms are refused by shape, for the modular fast path as for one matrix.
        for copies, resource in ((1, "dense_entries"), (2, "dense_entries")):
            details = self.guard(32661, 32661, copies)["details"]
            self.assertEqual((details["resource"], details["entries"]), (resource, "1066740921"))
            self.assertEqual(int(details["estimated_bytes"]), 1066740921 * 8 * copies)
        self.assertEqual(testing()["dense_allocations"], before)


class SmallBudgetTests(_Hooked):
    """A 9 by 9 identity, the multiplication by 1 on the degree 8 piece of x^10 + y^10, under 64 entries."""

    def setUp(self):
        super().setUp()
        self.session = new_session(None)
        values = run(self.session, 'x, y = coordinates("x", "y")\nJ = jacobian_ring(x^10 + y^10)\n'
                                   "M = multiplication_map(J, 1, 8)\nN = multiplication_map(J, x^5, 4)\n")
        self.J, self.M, self.N = values["J"], values["M"], values["N"]
        self.assertEqual((self.M.shape, self.M.nonzeros), ((9, 9), 9))
        self.assertEqual(self.N.shape, (8, 5))

    def test_rank_only_modular_path_refuses_before_allocating(self):
        testing(limits={"dense_entries": 64})
        before = testing()
        details = self.assertRefused(lambda: self.M.rank, "dense_entries", "modular rank")
        self.assertEqual((details["rows"], details["columns"], details["entries"], details["limit"]), (9, 9, "81", 64))
        after = testing()
        self.assertEqual(after["dense_allocations"], before["dense_allocations"])
        self.assertEqual(after["live_dense"], before["live_dense"])
        self.assertRefused(lambda: self.M.rank_certificate, "dense_entries", "modular rank")
        self.assertRefused(lambda: self.M.kernel, "dense_entries", "modular rank")
        testing(reset=True)
        self.assertEqual((self.M.rank, self.M.nullity), (9, 0))
        self.assertTrue(verify(self.M.rank_certificate)["valid"])

    def test_exact_certified_path_refuses_before_allocating(self):
        # 40 entries: the modular attempt keeps two matrices (640 bytes), the exact echelon four.
        testing(limits={"dense_entries": 64, "dense_bytes": 640})
        before = testing()["dense_allocations"]
        details = self.assertRefused(lambda: self.N.kernel, "dense_bytes", "exact echelon")
        self.assertEqual((details["copies"], details["estimated_bytes"], details["limit"]), (4, "1280", 640))
        self.assertRefused(lambda: self.N.rank, "dense_bytes", "exact echelon")
        # Only the modular residue matrices were allocated, and all were released.
        state = testing()
        self.assertGreater(state["dense_allocations"], before)
        self.assertEqual(state["live_dense"], 0)
        testing(limits={"dense_entries": 39})
        self.assertRefused(lambda: self.N.kernel, "dense_entries", "modular rank")
        testing(reset=True)
        self.assertEqual((self.N.rank, len(self.N.kernel)), (4, 1))
        self.assertTrue(verify(self.N.kernel_certificate)["valid"])

    def test_certificate_check_honors_the_shape_budget(self):
        certificate = self.M.rank_certificate
        testing(limits={"dense_entries": 64})
        self.assertRefused(lambda: verify(certificate), "dense_entries", "certificate check")
        testing(reset=True)
        self.assertTrue(verify(certificate)["valid"])

    def test_sparse_export_succeeds_where_dense_export_is_refused(self):
        testing(limits={"dense_entries": 64, "dense_export_entries": 64})
        details = self.assertRefused(lambda: self.M.matrix, "dense_export_entries", "dense matrix export")
        self.assertEqual((details["rows"], details["columns"], details["nonzeros"], details["entries"], details["limit"]),
                         (9, 9, 9, "81", 64))
        sparse = self.J._context(action="operator_matrix", operator=self.M._data["operator"])
        self.assertEqual(sparse["entries"], [[[i, "1"]] for i in range(9)])
        testing(limits={"sparse_nonzeros": 8})
        details = self.assertRefused(lambda: self.J._context(action="operator_matrix", operator=self.M._data["operator"]),
                                     "sparse_nonzeros", "sparse matrix export")
        self.assertEqual((details["nonzeros"], details["limit"], details["budget"]), (9, 8, 8))
        testing(reset=True)
        identity = tuple(tuple(Fraction(int(i == j)) for j in range(9)) for i in range(9))
        self.assertEqual(self.M.matrix, identity)

    def test_experiment_steps_report_structured_limits_and_continue(self):
        testing(limits={"dense_entries": 64, "dense_export_entries": 64})
        # The native experiment that the command line, HTTP and the worker run, in this process.
        record = experiment({"variables": 2, "polynomial": "1 10 0;1 0 10", "steps": [
            {"action": "multiplication", "polynomial": "1 0 0", "source_degree": 8},
            {"action": "operator_rank", "operator": 0},
            {"action": "operator_matrix", "operator": 0, "dense": True},
            {"action": "operator_matrix", "operator": 0},
            {"action": "piece", "degree": 8}]})
        steps = record["steps"]
        self.assertEqual(steps[1]["error"]["code"], "resource_exhausted")
        self.assertEqual(steps[1]["error"]["details"]["operation"], "modular rank")
        self.assertEqual(steps[2]["error"]["details"]["resource"], "dense_export_entries")
        self.assertEqual(len(steps[3]["result"]["entries"]), 9)
        self.assertEqual(steps[4]["result"]["dimension"], "9")

    def test_dense_coordinate_vectors_have_a_presentation_limit(self):
        element = run(self.session, "e = J.element(x^4)\n")["e"]
        with patch.object(jacobian_ring, "_DENSE_LIMIT", 4):
            with self.assertRaisesRegex(LimitError, "5 entries"):
                element.coordinates
            self.assertEqual(str(element.representative), "x^4")
        self.assertEqual(element.coordinates, (1, 0, 0, 0, 0))


class RecoveryTests(_Hooked):
    def setUp(self):
        super().setUp()
        self.session = new_session(None)
        self.J = run(self.session, 'x, y = coordinates("x", "y")\nJ = jacobian_ring(x^10 + y^10)\n')["J"]

    def operator(self):
        values = run(self.session, "N = multiplication_map(J, x^5, 4)\n")
        return values["N"]

    def test_expiry_after_each_dense_allocation_releases_every_matrix(self):
        baseline = testing()
        first = self.operator()
        self.assertEqual(len(first.kernel), 1)
        total = testing()["dense_allocations"] - baseline["dense_allocations"]
        self.assertGreaterEqual(total, 5)
        for k in range(1, total + 1):
            with self.subTest(allocation=k):
                N = self.operator()
                testing(expire_after_dense_allocations=k)
                self.assertExpired(lambda: N.kernel)
                state = testing()
                self.assertEqual(state["live_dense"], baseline["live_dense"])
                self.assertEqual(state["armed"], {"expire_after_dense_allocations": 0, "expire_in_lift_after": 0,
                                                  "pending_expiry": False})
                # The context was not poisoned: the same operator now succeeds.
                self.assertEqual((N.rank, len(N.kernel)), (4, 1))
                self.assertTrue(verify(N.kernel_certificate)["valid"])
        self.assertEqual(testing()["live_dense"], baseline["live_dense"])

    def test_failed_lift_is_not_published_and_the_retry_certifies(self):
        values = run(self.session, 'u, v, w = coordinates("u", "v", "w")\nK = jacobian_ring(u^3 + v^3 + w^3)\n'
                                   "e = K.element(u*v)\nt = v^2\n")
        K, e = values["K"], values["e"]
        row = jacobian_ring._row(values["t"], K._space)
        coordinates, hessian = e.coordinates, K.hessian_coefficient
        # The gradient (3u^2, 3v^2, 3w^2) gives three insertions: expire after each of them.
        for k in (1, 2, 3):
            with self.subTest(step=k):
                testing(expire_in_lift_after=k)
                self.assertExpired(lambda: K._context(action="element", polynomial=row, certificate=True))
                self.assertEqual(testing()["armed"]["expire_in_lift_after"], 0)
                # Earlier results of the same context are intact.
                self.assertEqual(run(self.session, "f = K.element(u*v)\n")["f"].coordinates, coordinates)
                self.assertEqual(K.hessian_coefficient, hessian)
        data = K._context(action="element", polynomial=row, certificate=True)
        self.assertTrue(data["zero"])
        certificate = data["certificate"]
        self.assertEqual(certificate["kind"], "jacobian-membership")
        self.assertTrue(verify(certificate)["valid"])
        # Independent check: sum_i a_i dF/dx_i = v^2 with dF/dx_i = 3 x_i^2.
        total = {}
        for i, cofactor in enumerate(certificate["cofactors"]):
            for term in filter(None, cofactor.split(";")):
                coefficient, *powers = term.split()
                powers = [int(p) for p in powers]
                powers[i] += 2
                key = tuple(powers)
                total[key] = total.get(key, 0) + 3 * Fraction(coefficient)
        self.assertEqual({k: c for k, c in total.items() if c}, {(0, 2, 0): 1})
        # A later lift request reuses the published basis.
        testing(expire_in_lift_after=1)
        self.assertTrue(K._context(action="element", polynomial=row, certificate=True)["zero"])
        self.assertEqual(testing()["armed"]["expire_in_lift_after"], 1)

    def test_public_structured_error_then_success(self):
        values = run(self.session, "M = multiplication_map(J, 1, 8)\n")
        testing(limits={"dense_entries": 64})
        with self.assertRaisesRegex(SessionError, "dense entry limit: 81 entries, limit 64"):
            run(self.session, "r = M.rank\n")
        testing(reset=True)
        self.assertEqual(run(self.session, "r = M.rank\n")["r"], 9)
        self.assertIs(values["M"], self.session.variables["M"])
        # The worker route of the command line and HTTP, at the default budgets.
        status, record = calculate_algebra({
            "operation": "jacobian-ring", "ring": {"variables": ["x", "y"]},
            "operands": {"polynomial": "x^10 + y^10", "steps": [
                {"action": "multiplication", "polynomial": "1", "source_degree": 8},
                {"action": "operator_matrix", "operator": 0, "limit": 5},
                {"action": "operator_matrix", "operator": 0, "dense": True}]}})
        self.assertEqual(status, 200)
        refused, exported = record["result"]["steps"][1:]
        self.assertEqual(refused["error"]["code"], "resource_exhausted")
        self.assertEqual(refused["error"]["details"], {"resource": "sparse_nonzeros", "operation": "sparse matrix export",
                                                       "rows": 9, "columns": 9, "nonzeros": 9, "limit": 5,
                                                       "budget": 16000000})
        self.assertEqual(exported["result"]["rows"], 9)


if __name__ == "__main__":
    unittest.main()
