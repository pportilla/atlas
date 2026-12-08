"""Time budgets of Jacobian ring requests: one allowance per experiment, kept in records, bounding verification.

The request's seconds covers the preparation and every step, in the native
batch that the command line, HTTP and the worker run and in the session replay
of algebra_request. Expiry is injected through the controlled clock of
atlas_jacobian_testing, which acts only when ATLAS_JACOBIAN_TESTING=1: it lets
an active deadline pass at a chosen checkpoint and never fires without one, so
an expiry it causes shows that the step ran under a deadline. No test depends
on the speed of the machine.
"""
import ctypes
from contextlib import contextmanager
from fractions import Fraction
import json
import os
import unittest
from unittest.mock import patch

from engine import jacobian_ring as module
from engine.algebra import calculate_algebra, dispatch
from engine.jacobian_ring import DEADLINE, deadline_expired, verify, verify_certificate
from engine.native_library import _kernel
from engine.polynomial import InputError, LimitError
from engine.session import new_session
from engine.session_algebra import algebra_request
from engine.session_expressions import SessionError
from engine.session_help import algebra_value_help
from tests import test_jacobian_operators as operators
from tests.cli_support import run_prompt, run_script

TESTING = {"ATLAS_JACOBIAN_TESTING": "1"}
EXPIRED = {"reason": DEADLINE}
BINARY = {"field": "QQ", "variables": ["x", "y"], "order": "grevlex"}
STEPS = [{"action": "piece", "degree": 2},
         {"action": "multiplication", "polynomial": "x", "source_degree": 1},
         {"action": "operator_rank", "operator": 0},
         {"action": "piece", "degree": 3}]
QUADRIC = ('x, y, z, w = coordinates("x", "y", "z", "w")\n'
           "Q = jacobian_ring(x*y + z*w)\n"
           "L = complete_intersection_cycle(Q, [x, z], [y, w])\n"
           "N = intersection_number(L, Q.polarization, certificate=True)\n")
# Multiplication by u from degree 1 to degree 2 of u^4 + v^4: a 3 by 2 matrix of rank 2.
BINARY_MAP = 'u, v = coordinates("u", "v")\nK = jacobian_ring(u^4 + v^4)\nM = multiplication_map(K, u, 1)\n'


def _hook():
    library = _kernel()
    if library is None or not hasattr(library, "atlas_jacobian_testing"):
        return None
    function = library.atlas_jacobian_testing
    function.restype, function.argtypes = ctypes.c_char_p, (ctypes.c_char_p,)
    return function


def testing(**request):
    reply = json.loads(_hook()(json.dumps(request).encode()))
    if "error" in reply:
        raise AssertionError(reply["error"])
    return reply["result"]


# This drives the native testing hook. pytest would collect it by its name.
testing.__test__ = False


def clock():
    return testing()["deadline"]


def request(steps, polynomial="x^4 + y^4", ring=BINARY, **operands):
    return {"operation": "jacobian-ring", "ring": ring, "compute": "cpu",
            "operands": {"polynomial": polynomial, "steps": steps, **operands}}


def batch(steps, **operands):
    """The native experiment that the worker runs, in this process: one result or error per step that ran."""
    return dispatch(request(steps, **operands))["result"]["steps"]


def replayed(steps, **operands):
    """The session replay of the same request, as algebra_request runs it."""
    return algebra_request(json.dumps(request(steps, **operands)))


def script_request(record):
    """The JSON request inside a generated replay script."""
    return json.loads(record["replay"]["script"].split("algebra_request(", 1)[1].rsplit(")\nprint", 1)[0][1:-1])


def session_values(source):
    session = new_session(None)
    list(session.run(source))
    return session.variables


@contextmanager
def native_calls():
    """Record (action, shares the context deadline) for every call on a prepared native context."""
    calls = []
    original = module._Context.__call__

    def recorded(self, **request):
        calls.append((request.get("action"), self._shared))
        return original(self, **request)

    with patch.object(module._Context, "__call__", recorded):
        yield calls


class _Hooked(unittest.TestCase):
    def setUp(self):
        if _hook() is None:
            self.skipTest("Build the native kernel with make groebner to test the Jacobian ring budgets.")
        environment = patch.dict(os.environ, TESTING)
        environment.start()
        self.addCleanup(environment.stop)
        testing(reset=True)
        self.addCleanup(testing, reset=True)

    def started(self, run):
        """Run, and return its value with the steps that started with and without a deadline."""
        before = clock()
        value = run()
        after = clock()
        return value, (after["steps_with_deadline"] - before["steps_with_deadline"],
                       after["steps_without_deadline"] - before["steps_without_deadline"])

    def assertDeadline(self, error):
        self.assertEqual(error["code"], "resource_exhausted")
        self.assertEqual(error["details"], EXPIRED)


class BudgetScopeTests(_Hooked):
    def test_every_step_after_preparation_runs_under_the_request_deadline(self):
        # The native batch: four steps, each under the deadline that the preparation started.
        steps, (with_deadline, without) = self.started(lambda: batch(STEPS, seconds=3600))
        self.assertEqual(len(steps), 4)
        self.assertEqual((with_deadline, without), (4, 0))
        # The session replay: the summary read during preparation and every step share it.
        with native_calls() as calls:
            experiment, (with_deadline, without) = self.started(lambda: replayed(STEPS, seconds=3600))
        self.assertTrue(experiment.complete)
        self.assertEqual((with_deadline, without), (len(calls), 0))
        self.assertEqual([action for action, _ in calls], ["summary", *[s["action"] for s in STEPS]])
        self.assertTrue(all(shared for _, shared in calls))
        # Without a budget no step has a deadline, on either route.
        self.assertEqual(self.started(lambda: batch(STEPS))[1], (0, 4))
        self.assertEqual(self.started(lambda: replayed(STEPS))[1], (0, 5))
        # At the prompt, seconds bounds the preparation; later calls run without it.
        session = new_session(None)
        _, counts = self.started(lambda: list(session.run(
            'x, y = coordinates("x", "y")\nJ = jacobian_ring(x^4 + y^4, seconds=60)\n')))
        self.assertEqual(counts, (1, 0))
        _, counts = self.started(lambda: list(session.run("P = J.piece(2)\n")))
        self.assertEqual(counts, (0, 1))

    def test_expiry_after_preparation_ends_the_experiment_on_both_routes(self):
        testing(pass_deadline={"action": "multiplication"})
        steps, (with_deadline, _) = self.started(lambda: batch(STEPS, seconds=3600))
        self.assertEqual(len(steps), 2, steps)
        self.assertEqual(steps[0]["result"]["dimension"], "3")
        self.assertDeadline(steps[1]["error"])
        self.assertEqual(with_deadline, 2)  # the later steps never started
        self.assertEqual(clock()["pass_after"], 0)

        testing(pass_deadline={"action": "multiplication"})
        with native_calls() as calls:
            experiment = replayed(STEPS, seconds=3600)
        self.assertIsInstance(experiment, module.JacobianExperiment)
        self.assertFalse(experiment.complete)
        self.assertEqual([action for action, _ in calls], ["summary", "piece", "multiplication"])
        presented = experiment.steps
        self.assertEqual(len(presented), 2)
        self.assertEqual(presented[0], steps[0])
        self.assertEqual(presented[1], steps[1])
        self.assertEqual(experiment.values[1], None)
        self.assertEqual(json.loads(experiment.json)["result"]["steps"], list(presented))
        # The help card reads the cause from the same field.
        card = algebra_value_help("E", experiment)
        self.assertIn("time budget expired at step 1", card)

    def test_the_clock_never_fires_without_a_deadline(self):
        # Armed, but no step runs under a deadline: every step succeeds and the clock stays armed.
        for route, run in (("batch", lambda: batch(STEPS)), ("replay", lambda: replayed(STEPS).steps)):
            with self.subTest(route=route):
                testing(pass_deadline={"action": "multiplication"})
                self.assertEqual(["result"] * 4, [next(iter(step)) for step in run()])
                self.assertEqual(clock()["pass_after"], 1)
                testing(reset=True)

    def test_changed_expiry_message_does_not_change_control_flow(self):
        message = "Out of luck."
        testing(pass_deadline={"action": "operator_rank"}, expiry_message=message)
        steps = batch(STEPS, seconds=3600)
        self.assertEqual(len(steps), 3)
        self.assertEqual(steps[2]["error"], {"code": "resource_exhausted", "message": message, "details": EXPIRED})
        testing(pass_deadline={"action": "operator_rank"})
        experiment = replayed(STEPS, seconds=3600)
        self.assertEqual(len(experiment.steps), 3)
        self.assertEqual(experiment.steps[2]["error"]["message"], message)
        # The default text alone, without the reason, ends only its own step.
        testing(reset=True)
        lookalike = LimitError("The time allowed for the computation is over.")
        self.assertFalse(deadline_expired(module._error(lookalike)))
        with patch.object(module._Replay, "_piece", side_effect=[lookalike, (None, {})]):
            experiment = replayed(STEPS, seconds=3600)
        self.assertEqual(len(experiment.steps), 4)
        self.assertEqual(experiment.steps[0]["error"]["code"], "resource_exhausted")
        self.assertNotIn("details", experiment.steps[0]["error"])

    def test_size_refusal_ends_its_step_and_expiry_ends_the_experiment(self):
        # Multiplication by x from degree 1 is a 3 by 2 matrix; a budget of 4 entries refuses its rank.
        testing(limits={"dense_entries": 4})
        refused_batch = batch(STEPS, seconds=3600)
        refused_replay = replayed(STEPS, seconds=3600).steps
        for route, steps in (("batch", refused_batch), ("replay", list(refused_replay))):
            with self.subTest(route=route):
                self.assertEqual(len(steps), 4)
                details = steps[2]["error"]["details"]
                self.assertEqual(details["resource"], "dense_entries")
                self.assertNotIn("reason", details)
                self.assertEqual(steps[3]["result"]["dimension"], "2")  # x^2*y and x*y^2
        self.assertEqual(refused_batch, list(refused_replay))
        testing(reset=True)
        testing(pass_deadline={"action": "operator_rank"})
        self.assertEqual(len(batch(STEPS, seconds=3600)), 3)
        testing(pass_deadline={"action": "operator_rank"})
        self.assertEqual(len(replayed(STEPS, seconds=3600).steps), 3)

    def test_expired_preparation_fails_the_whole_request(self):
        testing(pass_deadline={"action": "summary"})
        with self.assertRaises(LimitError) as caught:
            replayed(STEPS, seconds=3600)
        self.assertEqual(caught.exception.details, EXPIRED)
        testing(pass_deadline={"action": "summary"})
        with self.assertRaises(SessionError):
            session_values('x, y = coordinates("x", "y")\nJ = jacobian_ring(x^4 + y^4, seconds=60)\n')

    def test_a_tiny_budget_through_the_worker(self):
        # A nanosecond has passed by the first step at the latest; either outcome names the cause.
        status, record = calculate_algebra(request(STEPS, seconds=1e-9))
        if status == 200:
            steps = record["result"]["steps"]
            self.assertEqual(len(steps), 1, steps)
            self.assertDeadline(steps[0]["error"])
        else:
            self.assertEqual((status, record["error"]["code"], record["error"]["details"]),
                             (422, "computation_limit", EXPIRED))

    def test_the_all_action_fixture_is_unchanged_under_a_budget(self):
        fixture = operators.ExperimentReplayTests.STEPS
        polynomial = "x^4 - y^4 + z^4 - w^4"
        ring = {"field": "QQ", "variables": ["x", "y", "z", "w"], "order": "grevlex"}

        def without_timing(value):
            if isinstance(value, dict):
                return {key: without_timing(item) for key, item in value.items() if key != "prepare_seconds"}
            if isinstance(value, list):
                return [without_timing(item) for item in value]
            return value

        plain = without_timing(dispatch(request(fixture, polynomial, ring))["result"])
        bounded = without_timing(dispatch(request(fixture, polynomial, ring, seconds=3600))["result"])
        self.assertEqual(bounded, plain)
        self.assertEqual(len(bounded["steps"]), len(fixture))
        experiment = algebra_request(json.dumps(request(fixture, polynomial, ring, seconds=3600)))
        self.assertEqual(without_timing(list(experiment.steps)), plain["steps"])
        for index, key in ((5, "certificate"), (8, "certificate"), (14, "certificate")):
            self.assertTrue(verify(bounded["steps"][index]["result"][key], seconds=60)["valid"])
        self.assertEqual(script_request(experiment.record)["operands"]["seconds"], 3600)


class RecordBudgetTests(_Hooked):
    def assertKeeps(self, value, seconds):
        replay = value.record["replay"]
        self.assertEqual(script_request(value.record)["operands"].get("seconds"), seconds)
        if seconds is None:
            self.assertNotIn("--seconds", replay["command"])
        else:
            self.assertIn(f"--seconds {seconds}", replay["command"])

    def test_single_value_and_experiment_records_keep_the_budget(self):
        piece = replayed(STEPS[:1], seconds=5)
        self.assertIsInstance(piece, module.GradedPiece)
        self.assertKeeps(piece, 5)
        operator = replayed(STEPS[1:3], seconds=5)
        self.assertIsInstance(operator, module.GradedOperator)
        self.assertKeeps(operator, 5)
        ring = replayed([], seconds=2.5)
        self.assertIsInstance(ring, module.JacobianRing)
        self.assertKeeps(ring, 2.5)
        self.assertIn("seconds=2.5", algebra_value_help("J", ring))
        self.assertKeeps(replayed(STEPS, seconds=5), 5)
        self.assertKeeps(replayed(STEPS[:1]), None)
        # At the prompt a value keeps the budget of its ring.
        values = session_values('x, y = coordinates("x", "y")\nJ = jacobian_ring(x^4 + y^4, seconds=1/2)\n'
                                "P = J.piece(2)\nM = multiplication_map(J, x, 1)\nr = M.rank\n")
        for name in ("J", "P", "M"):
            with self.subTest(name=name):
                self.assertKeeps(values[name], 0.5)

    def test_a_fresh_replay_receives_the_recorded_allowance(self):
        record = replayed(STEPS[:1], seconds=5).record
        with native_calls() as calls:
            value, (with_deadline, without) = self.started(lambda: algebra_request(json.dumps(script_request(record))))
        self.assertEqual(value.record["result"], record["result"])
        self.assertEqual((with_deadline, without), (len(calls), 0))
        self.assertEqual(value.jacobian_ring._seconds, 5)
        # In a fresh process the generated script reproduces the value under the same budget.
        script = run_script(record["replay"]["script"])
        self.assertEqual(script.returncode, 0, script.stderr)
        restored = json.loads(script.stdout)
        self.assertEqual(restored["result"], record["result"])
        self.assertEqual(script_request(restored)["operands"]["seconds"], 5)
        # The recorded allowance is enforced on replay: the clock lets it pass at the step.
        testing(pass_deadline={"action": "piece"})
        experiment = algebra_request(json.dumps(script_request(record)))
        self.assertIsInstance(experiment, module.JacobianExperiment)
        self.assertDeadline(experiment.steps[0]["error"])


class VerificationBudgetTests(_Hooked):
    @classmethod
    def setUpClass(cls):
        if _hook() is None:
            raise unittest.SkipTest("Build the native kernel with make groebner to test the Jacobian ring budgets.")
        values = session_values(QUADRIC + BINARY_MAP)
        cls.intersection = values["N"].certificate
        cls.rank = values["M"].rank_certificate

    def test_verification_accepts_a_budget(self):
        conditional = verify_certificate(self.intersection, seconds=60)
        self.assertEqual((conditional.valid, conditional.status, conditional.established), (True, "conditional", False))
        geometric = verify_certificate(self.intersection, geometric=True, seconds=Fraction(1, 2))
        self.assertEqual((geometric.valid, geometric.status, geometric.established), (True, "established", True))
        self.assertEqual(verify_certificate(self.rank, seconds=1).status, "established")
        self.assertEqual(verify(self.intersection, "geometric", seconds=60)["status"], "established")
        # The budget reaches the kernel: with it the verification starts under a deadline.
        self.assertEqual(self.started(lambda: verify_certificate(self.rank, seconds=60))[1], (1, 0))
        self.assertEqual(self.started(lambda: verify_certificate(self.rank))[1], (0, 1))
        # Without a budget the clock has nothing to pass, and the check is a verdict.
        testing(pass_deadline={"action": "verify"})
        self.assertTrue(verify_certificate(self.intersection, geometric=True).established)
        self.assertEqual(clock()["pass_after"], 1)

    def test_expired_verification_is_not_a_verdict(self):
        for certificate, geometric in ((self.intersection, True), (self.intersection, False), (self.rank, False)):
            expired = 0
            for after in range(1, 50):
                with self.subTest(kind=certificate["kind"], geometric=geometric, checkpoint=after):
                    testing(reset=True, pass_deadline={"action": "verify", "after": after})
                    try:
                        check = verify_certificate(certificate, geometric=geometric, seconds=60)
                    except LimitError as caught:
                        self.assertEqual(caught.details, EXPIRED)
                        expired += 1
                        continue
                    # The clock did not reach this checkpoint: the complete check is the ordinary verdict.
                    self.assertEqual(clock()["pass_after"], 1)
                    self.assertTrue(check.valid)
                    self.assertEqual(check.status, "established" if geometric or certificate is self.rank
                                     else "conditional")
                    break
            # A geometric check also expires after preparing X and before the premises of the cycle.
            self.assertGreaterEqual(expired, 3 if geometric else 1)
        # An expiry injected after the dense allocation of a rank check is also an error, not a verdict.
        testing(reset=True, expire_after_dense_allocations=1)
        with self.assertRaises(LimitError) as caught:
            verify(self.rank)
        self.assertEqual(caught.exception.details, EXPIRED)

    def test_expired_verification_at_the_prompt_binds_nothing(self):
        session = new_session(None)
        list(session.run(QUADRIC))
        testing(pass_deadline={"action": "verify", "after": 2})
        with self.assertRaisesRegex(SessionError, "time allowed"):
            list(session.run("C = verify_certificate(N.certificate, geometric=True, seconds=60)\n"))
        self.assertNotIn("C", session.variables)
        list(session.run("C = verify_certificate(N.certificate, geometric=True, seconds=60)\n"))
        self.assertEqual(session.variables["C"].status, "established")


class InvalidBudgetTests(_Hooked):
    BAD = (0, -1, -0.0, True, False, "5", [1], float("nan"), float("inf"), float("-inf"), 10**400, Fraction(0))

    def test_invalid_budgets_are_rejected_on_every_route(self):
        values = session_values(QUADRIC)
        certificate, F = values["N"].certificate, values["Q"].equation
        for bad in self.BAD:
            with self.subTest(seconds=bad):
                with self.assertRaisesRegex(InputError, "seconds must be a positive"):
                    verify_certificate(certificate, seconds=bad)
                with self.assertRaisesRegex(InputError, "seconds must be a positive"):
                    verify(certificate, seconds=bad)
                # Checked even for a ring that is already prepared.
                with self.assertRaisesRegex(InputError, "seconds must be a positive"):
                    module.jacobian_ring(F, seconds=bad)
                if isinstance(bad, Fraction):
                    continue  # not a JSON value
                with self.assertRaisesRegex(InputError, "seconds must be a positive"):
                    algebra_request(json.dumps(request(STEPS[:1], seconds=bad)))
        # JSON numbers through the worker route.
        for bad in (0, -1, True, "5", float("inf")):
            with self.subTest(worker=bad):
                status, record = calculate_algebra(request(STEPS[:1], seconds=bad))
                self.assertEqual((status, record["error"]["code"]), (400, "invalid_request"))
        # The native entry points refuse a budget that is not a positive number.
        for raw in ('"seconds": 0', '"seconds": -1', '"seconds": true', '"seconds": "1"'):
            with self.subTest(native=raw):
                text = module._library().atlas_jacobian_verify(f'{{"certificate": {{}}, {raw}}}'.encode())
                self.assertEqual(json.loads(text)["error"]["code"], "invalid_input")

    def test_ordinary_calls_without_a_budget_are_unchanged(self):
        values = session_values(QUADRIC + "C = verify_certificate(N.certificate)\n")
        self.assertEqual(values["C"].status, "conditional")
        self.assertNotIn("seconds", script_request(values["N"].record)["operands"])
        self.assertIsNone(values["Q"]._seconds)
        status, output, error = run_prompt(QUADRIC + "help verify_certificate\nquit")
        self.assertEqual((status, error), (0, ""))
        self.assertIn("verify_certificate(certificate, *, geometric=False, seconds=None)", output)


if __name__ == "__main__":
    unittest.main()
