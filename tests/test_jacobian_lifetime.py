"""Native lifetime of Jacobian ring contexts, bounded retention, and lossless exponent indexing.

Handle misuse and a close during running calls are exercised in subprocesses,
so that a crash fails one test without stopping the runner. The native test
native/test_jacobian_lifetime.cpp (make -C native -f groebner.mk test-verify)
checks the same contracts on the registry and on the monomial index directly.
"""
from fractions import Fraction
import gc
import json
import subprocess
import sys
import textwrap
import unittest

from engine.algebra import calculate_algebra
from engine.jacobian_ring import AlgebraicClass, experiment, multiplication_map
from engine.polynomial import InputError, LimitError
from engine.session import new_session
from engine.session_algebra import algebra_request
from engine.session_expressions import SessionError
from tests.cli_support import ROOT, run_script


def session_values(source):
    session = new_session(None)
    list(session.run(source))
    return session.variables


def run_isolated(source, timeout=120):
    """Run source in a fresh interpreter and return its JSON report; a crash fails here."""
    completed = subprocess.run([sys.executable, "-c", textwrap.dedent(source)], cwd=ROOT, capture_output=True,
                               text=True, timeout=timeout)
    if completed.returncode:
        raise AssertionError(f"exit status {completed.returncode}\n{completed.stdout}\n{completed.stderr}")
    return json.loads(completed.stdout.strip().splitlines()[-1])


def resources(ring):
    return ring._context(action="resources")


WIDE = 'x, y, z = coordinates("x", "y", "z")\nJ = jacobian_ring(x^2)\ne = J(z^32767)^3\n'
QUADRIC = ('x, y, z, w = coordinates("x", "y", "z", "w")\n'
           "Q = jacobian_ring(x*y + z*w)\n"
           "L1 = complete_intersection_cycle(Q, [x, z], [y, w])\n"
           "L2 = complete_intersection_cycle(Q, [x, w], [y, z])\n")
FERMAT = 'x, y, z, w = coordinates("x", "y", "z", "w")\nJ = jacobian_ring(x^4 + y^4 + z^4 + w^4)\n'


class LosslessIndexTests(unittest.TestCase):
    def test_wide_exponents_keep_their_coordinates(self):
        # QQ[x, y, z]/(2x) is QQ[y, z]: degree 98301 has the basis y^(98301-i) z^i, i = 0, ..., 98301.
        values = session_values(WIDE)
        J, e, z = values["J"], values["e"], values["z"]
        self.assertEqual((e.degree, J.piece(98301).dimension), (98301, 98302))
        self.assertEqual(e.representative, z ** 98301)
        coordinates = e.coordinates
        self.assertEqual(len(coordinates), 98302)
        self.assertEqual([i for i, c in enumerate(coordinates) if c], [98301])
        self.assertEqual(coordinates[98301], 1)
        basis = J.piece(98301).basis
        self.assertEqual(basis[98301], z ** 98301)
        self.assertNotEqual(basis[32765], e.representative)
        # Rebuild the class from its coordinates with native polynomial arithmetic and compare natively.
        rebuilt = 0
        for i, c in enumerate(coordinates):
            if c:
                rebuilt = rebuilt + c * basis[i]
        # Polynomial equality is decided by the kernel.
        self.assertEqual(rebuilt, e.representative)

    def test_wide_exponents_at_every_entry_point(self):
        completed = run_script(WIDE + "print(e.degree, e.coordinates[98301], e.coordinates[32765])\n")
        self.assertEqual((completed.returncode, completed.stdout.split()), (0, ["98301", "1", "0"]), completed.stderr)
        factors = ["z^32767"] * 3
        status, record = calculate_algebra({
            "operation": "jacobian-ring", "ring": {"variables": ["x", "y", "z"]},
            "operands": {"polynomial": "x^2", "steps": [
                {"action": "element", "factors": factors, "factor_degrees": [32767] * 3}]}})
        self.assertEqual(status, 200, record)
        step = record["result"]["steps"][0]["result"]
        self.assertEqual((step["degree"], step["dimension"], step["coordinates"], step["representative"]),
                         (98301, "98302", [[98301, "1"]], "z^98301"))

    def test_explicit_limit_before_an_inconsistent_value(self):
        # A ring whose basis is not monomial reduces through the packed engine, whose exponents stop at 32767.
        values = session_values('x, y, z = coordinates("x", "y", "z")\nK = jacobian_ring(x^2*y + x*y^2)\n'
                                "g = K(z^32767)\n")
        K, g = values["K"], values["g"]
        self.assertFalse(K.smooth or K._summary["monomial_ideal"])
        self.assertEqual((g.degree, g.coordinates[-1]), (32767, 1))
        with self.assertRaisesRegex(LimitError, "out of range"):
            g * g
        with self.assertRaisesRegex(LimitError, "out of range"):
            K._context(action="piece", degree=2 ** 63 - 2)

    def test_small_smooth_and_singular_controls(self):
        for source, degree in ((FERMAT, 4), ('x0, x1, x2 = coordinates("x0", "x1", "x2")\nJ = jacobian_ring(x0^3)\n', 3)):
            with self.subTest(source=source.splitlines()[1]):
                J = session_values(source)["J"]
                basis = J.piece(degree).basis
                self.assertEqual(len(basis), J.piece(degree).dimension)
                for i, m in enumerate(basis):
                    coordinates = J(m).coordinates
                    self.assertEqual([j for j, c in enumerate(coordinates) if c], [i])
                    self.assertEqual(coordinates[i], 1)
        # z^3 lies in J_F, so only the two standard monomials keep coordinates.
        values = session_values(FERMAT + "a = J(2/3*x^2*y^2 - 5*x*y*z*w + 7*z^3*w)\n")
        a, x, y, z, w = (values[k] for k in ("a", "x", "y", "z", "w"))
        basis = values["J"].piece(4).basis
        rebuilt = 0
        for i, c in enumerate(a.coordinates):
            if c:
                rebuilt = rebuilt + c * basis[i]
        self.assertEqual(rebuilt, a.representative)
        nonzero = [(basis[i], c) for i, c in enumerate(a.coordinates) if c]
        self.assertEqual(nonzero, [(x ** 2 * y ** 2, Fraction(2, 3)), (x * y * z * w, -5)])


HANDLES = """
import ctypes, json
from engine.jacobian_ring import _Context, _library, _row_from_text
from engine.session import new_session

lib = _library()
SUMMARY = b'{"action": "summary"}'
QUARTIC = {"variables": 4, "polynomial": _row_from_text("x^4+y^4+z^4+w^4", ["x", "y", "z", "w"])}

def call(handle):
    return json.loads(lib.atlas_jacobian_call(handle, SUMMARY))

out = {"null": call(None)["error"]}
buffer = ctypes.create_string_buffer(64)
out["foreign"] = call(ctypes.addressof(buffer))["error"]["code"]
context = _Context(QUARTIC)
handle = context._handle
out["open"] = call(handle)["result"]["smooth"]
out["wrong_kind"] = call(handle ^ (1 << 56))["error"]
out["release_invalid"] = [lib.atlas_jacobian_release(None, b'{"operator_ids": [0]}'),
                          lib.atlas_jacobian_release(handle, b'{"operator_ids": "0"}'),
                          lib.atlas_jacobian_release(handle, b'[')]
for bad in (None, ctypes.addressof(buffer), handle ^ (1 << 56)):
    lib.atlas_jacobian_close(bad)
out["still_open"] = "result" in call(handle)
context.close()
context.close()
lib.atlas_jacobian_close(handle)
out["stale"] = call(handle)["error"]
out["release_after_close"] = lib.atlas_jacobian_release(handle, b'{"operator_ids": [0]}')
fresh = [_Context(QUARTIC) for _ in range(5)]
out["reused"] = any(f._handle == handle for f in fresh)
out["still_stale"] = call(handle)["error"]["code"]
session = new_session(None)
list(session.run('x, y = coordinates("x", "y")\\nJ = jacobian_ring(x^3 + y^3)\\nM = multiplication_map(J, x, 1)\\n'))
J, M = session.variables["J"], session.variables["M"]
J._context.close()
for name, probe in (("value_after_close", lambda: J.piece(2)), ("operator_after_close", lambda: M.rank)):
    try:
        probe()
        out[name] = None
    except RuntimeError as error:
        out[name] = str(error)
del M
print(json.dumps(out))
"""

RACE = """
import json, threading, time
from engine.jacobian_ring import _Context, _row_from_text

slow = _Context({"variables": 3, "polynomial": _row_from_text("x^2*y^2", ["x", "y", "z"])})
probe = _Context({"variables": 2, "polynomial": _row_from_text("x^2+y^2", ["x", "y"])})
handle = slow._handle

def calls():
    return probe(action="resources")["contexts"]["calls"]

base = calls()
results = {}
def run(name, **request):
    try:
        results[name] = slow(**request)
    except Exception as error:
        results[name] = {"error": repr(error)}

operator = slow(action="multiplication", polynomial=_row_from_text("z", ["x", "y", "z"]), source_degree=0)["operator"]
# The piece of degree 9500 visits about 4.5e7 exponent vectors while holding the context lock.
first = threading.Thread(target=run, args=("computing",), kwargs={"action": "piece", "degree": 9500, "basis": True,
                                                                   "limit": 1000000})
first.start()
deadline = time.monotonic() + 30
while calls() < base + 1 and time.monotonic() < deadline:
    pass
second = threading.Thread(target=run, args=("waiting",), kwargs={"action": "summary"})
second.start()
admitted = False
while time.monotonic() < deadline:
    if calls() >= base + 2:
        admitted = True
        break
# A release queued from this thread returns at once although the context is locked.
started = time.monotonic()
queued = slow._library.atlas_jacobian_release(handle, b'{"operator_ids": [%d]}' % operator)
release_seconds = time.monotonic() - started
during = calls()
slow._library.atlas_jacobian_close(handle)
after_close = json.loads(slow._library.atlas_jacobian_call(handle, b'{"action": "summary"}'))
first.join()
second.join()
report = probe(action="resources")["contexts"]
print(json.dumps({"admitted": admitted, "queued": queued, "release_seconds": release_seconds, "during": during,
                  "base": base, "after_close": after_close, "computing": results["computing"].get("dimension"),
                  "waiting": results["waiting"].get("variables"), "report": report}))
"""


class HandleTests(unittest.TestCase):
    def test_invalid_handles_fail_safely(self):
        out = run_isolated(HANDLES)
        self.assertEqual(out["null"]["code"], "invalid_handle")
        self.assertIn("No Jacobian ring context", out["null"]["message"])
        self.assertEqual(out["foreign"], "invalid_handle")
        self.assertTrue(out["open"])
        self.assertEqual(out["wrong_kind"]["code"], "invalid_handle")
        self.assertIn("does not name", out["wrong_kind"]["message"])
        self.assertEqual(out["release_invalid"], [-1, -1, -1])
        self.assertTrue(out["still_open"])
        self.assertEqual(out["stale"]["code"], "invalid_handle")
        self.assertIn("closed", out["stale"]["message"])
        self.assertEqual(out["release_after_close"], -1)
        self.assertFalse(out["reused"])
        self.assertEqual(out["still_stale"], "invalid_handle")
        self.assertIn("No Jacobian ring context", out["value_after_close"])
        self.assertIn("No Jacobian ring context", out["operator_after_close"])

    def test_close_while_calls_are_in_flight(self):
        out = run_isolated(RACE)
        self.assertTrue(out["admitted"], out)
        self.assertGreaterEqual(out["during"], out["base"] + 2)
        self.assertEqual(out["queued"], 1)
        self.assertLess(out["release_seconds"], 0.05)
        self.assertEqual(out["after_close"]["error"]["code"], "invalid_handle")
        # Both admitted calls completed after the close was committed.
        self.assertEqual((out["computing"], out["waiting"]), ("19002", 3))
        # Only the probe context remains, and no call is left running but the report's own.
        self.assertEqual(out["report"], {"open": 1, "live": 1, "calls": out["base"]})


class RetentionTests(unittest.TestCase):
    def test_sustained_session_reclaims_dropped_values(self):
        values = session_values(QUADRIC + FERMAT.replace('x, y, z, w = coordinates("x", "y", "z", "w")\n', "")
                                + "keep = multiplication_map(J, x^2*y^2, 4)\n")
        Q, J, L1, L2, keep, x, y = (values[k] for k in ("Q", "J", "L1", "L2", "keep", "x", "y"))
        kernel_before = keep.kernel_certificate
        start_j, start_q = resources(J), resources(Q)
        peak = 0
        for i in range(200):
            M = multiplication_map(J, (i + 1) * x * y, 2)
            self.assertEqual((M.shape, M.rank), ((19, 10), 8))
            C = L1 * (i + 1)
            self.assertEqual(C.degree, i + 1)
            del M, C
            if i % 20 == 0:
                now_j, now_q = resources(J), resources(Q)
                peak = max(peak, now_j["operators"]["live"], now_q["classes"]["live"])
        gc.collect()
        end_j, end_q = resources(J), resources(Q)
        self.assertLessEqual(peak, 3)
        self.assertEqual(end_j["operators"]["live"], start_j["operators"]["live"])
        self.assertEqual(end_j["operators"]["issued"], start_j["operators"]["issued"] + 200)
        self.assertEqual(end_j["retained_bytes"], start_j["retained_bytes"])
        self.assertEqual(end_q["classes"]["live"], start_q["classes"]["live"])
        self.assertEqual(end_q["classes"]["issued"], start_q["classes"]["issued"] + 200)
        self.assertEqual(end_q["retained_bytes"], start_q["retained_bytes"])
        # The values that stayed referenced still compute.
        self.assertEqual((keep.rank, keep.nullity), (1, 18))
        self.assertEqual(keep.kernel_certificate, kernel_before)
        self.assertEqual(len(keep.matrix), 1)
        self.assertEqual(session_intersection(L1, L2), 1)

    def test_exhausted_capacity_recovers(self):
        values = session_values(FERMAT)
        J, x, y = values["J"], values["x"], values["y"]
        J._context(action="resources", limits={"operators": 3})
        held = [multiplication_map(J, x ** k, 4) for k in (1, 2, 3)]
        with self.assertRaisesRegex(LimitError, "limit of 3"):
            multiplication_map(J, y, 4)
        report = resources(J)
        self.assertEqual((report["operators"]["live"], report["operators"]["issued"]), (3, 3))
        # Multiplication by x^k keeps the basis monomials whose x-exponent stays below 3.
        self.assertEqual([M.rank for M in held], [13, 6, 0])
        self.assertEqual(held[2].target_degree, 7)
        del held[0]
        replacement = multiplication_map(J, y, 4)
        self.assertEqual((replacement.shape, resources(J)["operators"]["live"]), ((16, 19), 3))

        used = resources(J)["retained_bytes"]
        J._context(action="resources", limits={"operators": 10, "bytes": used + 16})
        with self.assertRaisesRegex(LimitError, "estimated retained storage"):
            multiplication_map(J, x * y, 4)
        self.assertEqual(resources(J)["operators"]["live"], 3)
        self.assertEqual(held[0].rank, 6)
        J._context(action="resources", limits={"bytes": 1 << 30})
        self.assertEqual(multiplication_map(J, x * y, 4).shape, (10, 19))

        Q = session_values(QUADRIC)["Q"]
        Q._context(action="resources", limits={"classes": 2})
        with self.assertRaisesRegex(LimitError, "class values"):
            Q.polarization
        self.assertEqual(resources(Q)["classes"]["live"], 2)
        with self.assertRaises(InputError):
            J._context(action="resources", limits={"pieces": 1})
        with self.assertRaises(InputError):
            J._context(action="resources", limits={"operators": -1})

    def test_shared_class_ids_count_references(self):
        values = session_values(QUADRIC)
        Q, L1 = values["Q"], values["L1"]
        again = AlgebraicClass._make(Q, {"id": L1._id})
        self.assertEqual(again._id, L1._id)
        del again
        gc.collect()
        self.assertEqual(session_intersection(L1, values["L2"]), 1)
        self.assertEqual(resources(Q)["classes"]["live"], 2)
        # A saved request that names a class by id still replays.
        request = {"operation": "jacobian-ring", "ring": {"variables": ["x", "y", "z", "w"]},
                   "operands": {"polynomial": "x*y+z*w", "steps": [
                       {"action": "class", "spec": {"cycle": {"equations": ["x", "z"], "cofactors": ["y", "w"]}}},
                       {"action": "intersection", "left": {"id": 0}, "right": {"polarization": True}}]}}
        replayed = algebra_request(json.dumps(request))
        self.assertTrue(replayed.complete)
        self.assertEqual(replayed.values[-1].value, 1)

    def test_release_and_resources_in_a_native_batch(self):
        steps = [{"action": "multiplication", "polynomial": "1 1 0 0 0", "source_degree": 0},
                 {"action": "multiplication", "polynomial": "1 0 1 0 0", "source_degree": 0},
                 {"action": "release", "operator_ids": [0]},
                 {"action": "operator_rank", "operator": 0},
                 {"action": "operator_rank", "operator": 1},
                 {"action": "release", "operator_ids": [1, 9]},
                 {"action": "class", "spec": {"polarization": True}},
                 {"action": "class", "spec": {"id": 0}},
                 {"action": "release", "class_ids": [0]},
                 {"action": "release", "class_ids": [0]},
                 {"action": "class", "spec": {"id": 0}},
                 {"action": "resources"}]
        data = experiment({"variables": 4, "polynomial": "1 2 0 0 0;1 0 1 1 0;1 0 0 0 2", "steps": steps})
        results = data["steps"]
        self.assertEqual(results[2]["result"]["operators"]["destroyed"], [0])
        self.assertEqual(results[3]["error"]["code"], "invalid_input")
        self.assertIn("was released", results[3]["error"]["message"])
        self.assertIn("rank", results[4]["result"])
        self.assertEqual(results[5]["error"]["code"], "invalid_input")
        self.assertEqual(results[8]["result"]["classes"]["referenced"], [0])
        self.assertEqual(results[9]["result"]["classes"]["destroyed"], [0])
        self.assertIn("was released", results[10]["error"]["message"])
        final = results[11]["result"]
        self.assertEqual((final["operators"]["live"], final["operators"]["issued"]), (1, 2))
        self.assertEqual((final["classes"]["live"], final["classes"]["issued"]), (0, 1))
        self.assertEqual(final["retained_bytes"], final["operators"]["bytes"])
        # release and resources manage a live context; the public experiment protocol, whose context ends
        # with the request, lists only the mathematical actions and refuses them before any work.
        for step in ({"action": "release", "operator_ids": [0]}, {"action": "resources"}):
            with self.subTest(action=step["action"]):
                status, record = calculate_algebra({
                    "operation": "jacobian-ring", "ring": {"variables": ["x", "y", "z", "w"]},
                    "operands": {"polynomial": "x*y+z*w", "steps": [
                        {"action": "multiplication", "polynomial": "x", "source_degree": 0}, step]}})
                self.assertEqual(status, 400, record)
                self.assertEqual(record["error"]["code"], "invalid_request")

    def test_failed_commands_keep_existing_values(self):
        session = new_session(None)
        list(session.run(FERMAT + "M = multiplication_map(J, x, 4)\n"))
        J = session.variables["J"]
        J._context(action="resources", limits={"operators": 1})
        with self.assertRaises(SessionError):
            list(session.run("N = multiplication_map(J, y, 4)\n"))
        self.assertNotIn("N", session.variables)
        self.assertEqual(session.variables["M"].rank, 13)
        self.assertEqual(resources(J)["operators"]["live"], 1)


def session_intersection(left, right):
    from engine.jacobian_ring import intersection_number
    return intersection_number(left, right).value


if __name__ == "__main__":
    unittest.main()
