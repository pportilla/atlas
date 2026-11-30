"""Graded multiplication operators: typed zero multipliers, replayed experiments and batched kernels.

The reference values are independent of Atlas. The Fermat quartic surface has
J_F = (x^3, y^3, z^3, w^3), so its piece of degree k counts the exponent
vectors of total k with entries at most 2: 1 in degree 0, 16 in degree 3 and
19 in degree 4. Kernel vectors are checked against the exported matrix with
Python fractions.
"""
from contextlib import contextmanager
from fractions import Fraction
import json
import subprocess
import unittest
from unittest.mock import patch

from engine import jacobian_ring as module
from engine.algebra import calculate_algebra
from engine.jacobian_ring import check_steps, multiplication_map, verify
from engine.polynomial import InputError, LimitError
from engine.session import new_session
from engine.session_algebra import algebra_request
from engine.session_expressions import SessionError
from engine.session_help import algebra_value_help
from tests.cli_support import ROOT, run_prompt, run_script

VARIABLES = ["x", "y", "z", "w"]
RING = {"field": "QQ", "variables": VARIABLES, "order": "grevlex"}
FERMAT = ('x, y, z, w = coordinates("x", "y", "z", "w")\n'
          "J = jacobian_ring(x^4 + y^4 + z^4 + w^4)\n")
TYPED_ZEROS = (FERMAT + "A = multiplication_map(J, x^3, 0)\n"
               "B = multiplication_map(J, J(x^3), 0)\n"
               "C = multiplication_map(J, J.element(0, degree=3), 0)\n")
LINE = {"cycle": {"equations": ["x - y", "z - w"],
                  "cofactors": ["x^3 + x^2*y + x*y^2 + y^3", "z^3 + z^2*w + z*w^2 + w^3"]}}


def session_values(source):
    session = new_session(None)
    list(session.run(source))
    return session.variables


@contextmanager
def native_requests():
    """Record the action of every request sent to a prepared native context."""
    actions = []
    original = module._Context.__call__

    def counted(self, **request):
        actions.append(request.get("action"))
        return original(self, **request)

    with patch.object(module._Context, "__call__", counted):
        yield actions


def script_request(record):
    """The JSON request inside a generated replay script."""
    return record["replay"]["script"].split("algebra_request(", 1)[1].rsplit(")\nprint", 1)[0][1:-1]


def replayed(record):
    """Run the generated script of a record in a fresh process and read its printed record."""
    script = run_script(record["replay"]["script"])
    if script.returncode:
        raise AssertionError(script.stderr)
    return json.loads(script.stdout)


def shell_replayed(record):
    shell = subprocess.run(record["replay"]["command"], shell=True, cwd=ROOT, capture_output=True, text=True,
                           timeout=60)
    if shell.returncode:
        raise AssertionError(shell.stderr)
    return json.loads(shell.stdout)


def without_timing(value):
    """The record without the preparation time, which no replay reproduces."""
    if isinstance(value, dict):
        return {key: without_timing(item) for key, item in value.items() if key != "prepare_seconds"}
    if isinstance(value, list):
        return [without_timing(item) for item in value]
    return value


def dense(vector, length):
    values = [Fraction(0)] * length
    for index, value in vector:
        values[index] = Fraction(value)
    return values


def request(polynomial, steps, **operands):
    return {"operation": "jacobian-ring", "ring": RING, "compute": "cpu",
            "operands": {"polynomial": polynomial, "steps": steps, **operands}}


class TypedZeroMultiplierTests(unittest.TestCase):
    def test_typed_zero_multipliers_keep_their_grading(self):
        values = session_values(TYPED_ZEROS)
        for name in "ABC":
            with self.subTest(name=name):
                M = values[name]
                self.assertEqual((M.source_degree, M.target_degree, M.shape, M.rank, M.nullity, M.multiplier_degree),
                                 (0, 3, (16, 1), 0, 1, 3))
                self.assertTrue(verify(M.rank_certificate)["valid"])
                self.assertTrue(verify(M.kernel_certificate)["valid"])
                self.assertEqual(str(M.multiplier), "0")
        # A polynomial fixes its own degree; a class carries the degree it was declared with.
        first = json.loads(script_request(values["A"].record))["operands"]["steps"][0]
        self.assertEqual(first, {"action": "multiplication", "polynomial": "x^3", "source_degree": 0})
        for name in "BC":
            self.assertEqual(len(values[name].record["result"]["evidence_steps"]), 3)
            first = json.loads(script_request(values[name].record))["operands"]["steps"][0]
            self.assertEqual(first, {"action": "multiplication", "polynomial": "0", "source_degree": 0, "degree": 3})
        # Python never supplies a missing degree.
        with self.assertRaisesRegex(SessionError, "Give the degree of the zero element"):
            session_values(FERMAT + "multiplication_map(J, J.element(0), 0)\n")

    def test_saved_typed_zeros_replay_with_their_grading(self):
        values = session_values(TYPED_ZEROS)
        values["B"].kernel_certificate, values["C"].rank_certificate
        for name in "BC":
            with self.subTest(name=name):
                record = values[name].record
                restored = algebra_request(script_request(record))
                self.assertEqual((restored.source_degree, restored.target_degree, restored.shape, restored.rank,
                                  restored.nullity, restored.multiplier_degree), (0, 3, (16, 1), 0, 1, 3))
                self.assertEqual(restored.record["result"], record["result"])
                fresh = replayed(record)
                self.assertEqual(fresh["result"], record["result"])
                certificates = [step["result"]["certificate"] for step in fresh["result"]["evidence_steps"]
                                if "certificate" in step["result"]]
                self.assertTrue(certificates)
                self.assertTrue(all(verify(c)["valid"] for c in certificates))
                shell = shell_replayed(record)["result"]["steps"]
                self.assertEqual((shell[0]["result"]["target_degree"], shell[0]["result"]["rows"]), (3, 16))
                self.assertTrue(all("result" in step for step in shell))

    def test_untyped_zero_defaults_to_degree_zero(self):
        values = session_values(FERMAT + "D = multiplication_map(J, 0, 2)\nE = multiplication_map(J, 0*x, 4)\n")
        for name, degree in (("D", 2), ("E", 4)):
            M = values[name]
            self.assertEqual((M.source_degree, M.target_degree, M.multiplier_degree, M.rank), (degree, degree, 0, 0))
            self.assertNotIn("degree", json.loads(script_request(M.record))["operands"]["steps"][0])

    def test_native_checks_declared_degrees(self):
        J = session_values(FERMAT)["J"]
        x2 = "1 2 0 0 0"
        with self.assertRaisesRegex(InputError, "not its declared degree 3"):
            J._context(action="multiplication", polynomial=x2, degree=3, source_degree=0)
        with self.assertRaisesRegex(InputError, "degree must be an integer"):
            J._context(action="multiplication", polynomial="", degree="3", source_degree=0)
        for source, degree in ((2 ** 63 - 1, 1), (-2 ** 63, -1)):
            with self.subTest(source=source, degree=degree):
                with self.assertRaisesRegex(InputError, "out of range"):
                    J._context(action="multiplication", polynomial="", degree=degree, source_degree=source)
        with self.assertRaisesRegex(InputError, "out of range"):
            J._context(action="multiplication", polynomial=x2, source_degree=2 ** 63 - 2)
        # The same decision reaches the protocol as a failed step.
        status, record = calculate_algebra(request("x^4+y^4+z^4+w^4", [
            {"action": "multiplication", "polynomial": "x^2", "degree": 3, "source_degree": 0},
            {"action": "multiplication", "polynomial": "x^2", "degree": 2, "source_degree": 0}]))
        self.assertEqual(status, 200)
        first, second = record["result"]["steps"]
        self.assertEqual(first["error"]["code"], "invalid_input")
        self.assertEqual((second["result"]["target_degree"], second["result"]["multiplier_degree"]), (2, 2))

    def test_nonzero_multipliers_are_unchanged(self):
        values = session_values(FERMAT + "P = multiplication_map(J, x^2*y^2, 4)\n"
                                "Q = multiplication_map(J, J(x^2*y^2), 4)\n")
        for name in "PQ":
            M = values[name]
            self.assertEqual((M.target_degree, M.shape, M.rank, M.nullity, M.multiplier_degree), (8, (1, 19), 1, 18, 4))
        self.assertEqual(values["P"].matrix, values["Q"].matrix)

    def test_foreign_owners_are_rejected(self):
        source = (TYPED_ZEROS + 'u, v, s, t = coordinates("x", "y", "z", "w", fresh=True)\n'
                  "K = jacobian_ring(u^4 + v^4 + s^4 + t^4)\n")
        values = session_values(source)
        J, K = values["J"], values["K"]
        with self.assertRaisesRegex(ValueError, "different Jacobian rings"):
            multiplication_map(J, K(values["u"] ** 3), 0)
        with self.assertRaisesRegex(ValueError, "different Jacobian rings"):
            multiplication_map(J, K.element(0, degree=3), 0)
        with self.assertRaisesRegex(ValueError, "different coordinate spaces"):
            multiplication_map(J, values["u"] ** 3, 0)
        failing = "M = multiplication_map(J, K.element(0, degree=3), 0)\n"
        check = "print(C.target_degree, multiplication_map(K, K(u^3), 0).target_degree, ring_name(K.equation.parent))\n"
        status, output, error = run_prompt(source + failing + check + "M\nquit")
        self.assertEqual(status, 0)
        self.assertIn("different Jacobian rings", error)
        self.assertIn("Unknown name 'M'", error)
        self.assertIn("3 3 R2", output)
        script = run_script(source + failing)
        self.assertNotEqual(script.returncode, 0)
        self.assertIn("different Jacobian rings", script.stderr)
        script = run_script(source + check)
        self.assertEqual((script.returncode, script.stdout), (0, "3 3 R2\n"), script.stderr)


class ExperimentReplayTests(unittest.TestCase):
    STEPS = [
        {"action": "summary"},
        {"action": "piece", "degree": 4},
        {"action": "element", "polynomial": "x^2*y^2"},
        {"action": "element", "polynomial": "0", "degree": 3},
        {"action": "multiplication", "polynomial": "0", "degree": 3, "source_degree": 0},
        {"action": "operator_rank", "operator": 0, "kernel": True, "certificate": True, "elements": True},
        {"action": "operator_matrix", "operator": 0, "dense": True},
        {"action": "multiplication", "polynomial": "x^2*y^2", "source_degree": 4},
        {"action": "operator_rank", "operator": 1, "certificate": True},
        {"action": "operator_matrix", "operator": 1, "limit": 5},
        {"action": "basis"},
        {"action": "hessian", "polynomial": True},
        {"action": "class", "spec": LINE},
        {"action": "class", "spec": {"polarization": True}, "polynomials": False},
        {"action": "intersection", "left": {"id": 0}, "right": {"id": 0}, "certificate": True},
        {"action": "relations", "classes": [{"id": 0}, {"id": 1}, {"combination": [["2", {"id": 0}]]}],
         "certificate": True},
        {"action": "operator_rank", "operator": 7},
        {"action": "intersection", "left": {"id": 99}, "right": {"polarization": True}},
        {"action": "piece", "degree": 4, "basis": True, "limit": 3},
        {"action": "multiplication", "polynomial": "x^2 + y", "source_degree": 0},
    ]

    def check_experiment(self, result):
        steps = result["steps"]
        self.assertEqual(len(steps), len(self.STEPS))
        errors = {index: step["error"]["code"] for index, step in enumerate(steps) if "error" in step}
        self.assertEqual(errors, {16: "invalid_input", 17: "invalid_input", 18: "resource_exhausted",
                                  19: "invalid_input"})
        self.assertEqual(steps[16]["error"]["message"], "Unknown operator.")
        zero = steps[4]["result"]
        self.assertEqual((zero["source_degree"], zero["target_degree"], zero["rows"], zero["columns"], zero["operator"]),
                         (0, 3, 16, 1, 0))
        kernel = steps[5]["result"]
        self.assertEqual((kernel["rank"], kernel["nullity"], kernel["kernel_elements"][0]["representative"]), (0, 1, "1"))
        self.assertEqual(steps[6]["result"], {"rows": 16, "columns": 1, "entries": [[]]})
        self.assertEqual((steps[8]["result"]["rank"], steps[7]["result"]["operator"]), (1, 1))
        self.assertEqual((steps[9]["result"]["rows"], steps[9]["result"]["columns"]), (1, 19))
        self.assertEqual(steps[10]["result"], ["x^3", "y^3", "z^3", "w^3"])
        # det diag(12x^2, -12y^2, 12z^2, -12w^2)
        self.assertEqual(steps[11]["result"]["determinant"], "20736*x^2*y^2*z^2*w^2")
        self.assertEqual(steps[11]["result"]["socle_monomial"], "x^2*y^2*z^2*w^2")
        self.assertNotIn("determinant", steps[13]["result"])
        self.assertEqual((steps[14]["result"]["value"], steps[15]["result"]["relations"]), ("-2", [["-2", "0", "1"]]))
        for index, key in ((5, "certificate"), (8, "certificate"), (14, "certificate")):
            self.assertTrue(verify(steps[index]["result"][key])["valid"])
        self.assertTrue(all(verify(c)["valid"] for c in steps[15]["result"]["relation_certificates"]))

    def test_experiment_replays_every_step_in_order(self):
        from tests.http_support import endpoint, post
        with endpoint() as url:
            status, record = post(url, "jacobian-ring", {"polynomial": "x^4 - y^4 + z^4 - w^4", "steps": self.STEPS},
                                  ring=RING)
        self.assertEqual(status, 200)
        result = without_timing(record["result"])
        self.check_experiment(result)
        status, worker = calculate_algebra(request("x^4 - y^4 + z^4 - w^4", self.STEPS))
        self.assertEqual((status, without_timing(worker["result"])), (200, result))
        # The generated script and the shell command repeat every step in a fresh process.
        self.assertNotIn("manually", record["replay"]["script"])
        self.assertEqual(without_timing(replayed(record)["result"]), result)
        self.assertEqual(without_timing(shell_replayed(record)["result"]), result)
        # In this session the experiment keeps its values and its failed steps.
        experiment = algebra_request(script_request(record))
        self.assertIsInstance(experiment, module.JacobianExperiment)
        self.assertFalse(experiment.complete)
        self.assertEqual(without_timing(list(experiment.steps)), result["steps"])
        self.assertEqual(without_timing(experiment.record["result"]), result)
        values = experiment.values
        self.assertIs(values[5], values[4])
        self.assertEqual((values[4].target_degree, values[4].rank, values[4].nullity), (3, 0, 1))
        self.assertIs(values[0], values[0].jacobian_ring)
        self.assertEqual((values[13], values[16], values[19]), (None, None, None))
        self.assertEqual(values[14].value, -2)
        self.assertEqual(experiment.record["replay"], record["replay"])

    def test_hessian_flag_through_every_route(self):
        from tests.http_support import endpoint, post
        step = {"action": "hessian", "polynomial": True}
        expected = {"coefficient": "20736", "determinant": "20736*x^2*y^2*z^2*w^2", "socle_degree": 8,
                    "socle_monomial": "x^2*y^2*z^2*w^2"}
        cli = subprocess.run([str(ROOT / "atlas"), "algebra", "jacobian-ring", "--vars", "x,y,z,w",
                              "--poly", "x^4+y^4+z^4+w^4", "--step", json.dumps(step), "--json"],
                             cwd=ROOT, capture_output=True, text=True, timeout=60)
        self.assertEqual(cli.returncode, 0, cli.stderr)
        record = json.loads(cli.stdout)
        self.assertEqual(record["result"]["steps"], [{"result": expected}])
        status, worker = calculate_algebra(request("x^4+y^4+z^4+w^4", [step]))
        self.assertEqual((status, worker["result"]["steps"]), (200, [{"result": expected}]))
        with endpoint() as url:
            status, http = post(url, "jacobian-ring", {"polynomial": "x^4+y^4+z^4+w^4", "steps": [step]}, ring=RING)
        self.assertEqual((status, http["result"]["steps"]), (200, [{"result": expected}]))
        self.assertEqual(replayed(record)["result"]["steps"], [{"result": expected}])
        self.assertEqual(shell_replayed(http)["result"]["steps"], [{"result": expected}])
        experiment = algebra_request(json.dumps(request("x^4+y^4+z^4+w^4", [step, {"action": "hessian"}])))
        self.assertTrue(experiment.complete)
        self.assertEqual(experiment.steps[0]["result"], expected)
        self.assertNotIn("determinant", experiment.steps[1]["result"])

    def test_malformed_steps_are_rejected_before_any_work(self):
        cases = [
            ({"action": "rank"}, "needs an action"),
            ({"degree": 2}, "needs an action"),
            ({"action": "multiplication", "polynomial": "x"}, "needs source_degree"),
            ({"action": "multiplication", "polynomial": "x", "source_degree": "0"}, "source_degree must be an integer"),
            ({"action": "multiplication", "polynomial": "x", "source_degree": 0, "degree": True}, "degree must be an"),
            ({"action": "multiplication", "polynomial": 3, "source_degree": 0}, "polynomial must be a polynomial"),
            ({"action": "operator_rank", "operator": -1}, "operator must be a nonnegative integer"),
            ({"action": "operator_rank", "operator": "0"}, "operator must be a nonnegative integer"),
            ({"action": "operator_rank", "operator": 0, "kernel": "yes"}, "kernel must be true or false"),
            ({"action": "operator_matrix", "operator": 0, "limit": -5}, "limit must be a nonnegative integer"),
            ({"action": "operator_matrix", "operator": 0, "dense": "yes"}, "dense must be true or false"),
            ({"action": "hessian", "polynomial": "x"}, "polynomial must be true or false"),
            ({"action": "hessian", "certificate": True}, "has no field 'certificate'"),
            ({"action": "piece", "degree": 2, "seconds": 1}, "has no field 'seconds'"),
            ({"action": "element", "polynomial": "x", "factors": ["x"]}, "exactly one of polynomial"),
            ({"action": "element", "degree": 3}, "exactly one of polynomial"),
            ({"action": "element", "polynomial": "x", "factor_degrees": [1]}, "factor_degrees goes with factors"),
            ({"action": "class", "spec": {"id": -1}}, "class reference"),
            ({"action": "class", "spec": {"id": "0"}}, "class reference"),
            ({"action": "class", "spec": {"polarization": False}}, "polarization"),
            ({"action": "class", "spec": {"polarization": True, "id": 0}}, "exactly one of cycle"),
            ({"action": "class", "spec": {"cycle": {"equations": ["x"]}}}, "equations and cofactors"),
            ({"action": "class", "spec": {"combination": [["1/2", {"id": 0}, 3]]}}, "coefficient, class"),
            ({"action": "relations", "classes": []}, "nonempty array"),
            ({"action": "intersection", "left": {"id": 0}}, "needs right"),
        ]
        for step, message in cases:
            with self.subTest(step=step):
                with self.assertRaisesRegex(InputError, message):
                    check_steps([step])
                with self.assertRaisesRegex(InputError, message):
                    algebra_request(json.dumps(request("x^4+y^4+z^4+w^4", [step])))
        status, record = calculate_algebra(request("x^4+y^4+z^4+w^4", [{"action": "hessian", "polynomial": "x"}]))
        self.assertEqual((status, record["error"]["code"]), (400, "invalid_request"))
        for schema in (2, 0, "1", True):
            with self.subTest(schema=schema):
                with self.assertRaisesRegex(InputError, "reads schema 1"):
                    algebra_request(json.dumps(request("x^4+y^4+z^4+w^4", [], schema=schema)))
                status, record = calculate_algebra(request("x^4+y^4+z^4+w^4", [], schema=schema))
                self.assertEqual(status, 400)

    def test_replayed_errors_keep_their_code_and_details(self):
        refused = LimitError("The matrix is above the dense limit.")
        refused.details = {"resource": "dense_entries", "limit": 64}
        self.assertEqual(module._error(refused), {"code": "resource_exhausted", "message": str(refused),
                                                  "details": {"resource": "dense_entries", "limit": 64}})
        self.assertEqual(module._error(InputError("Unknown operator.")),
                         {"code": "invalid_input", "message": "Unknown operator."})
        self.assertEqual(module._error(RuntimeError("broken"))["code"], "internal_error")
        check_steps([{"action": "operator_matrix", "operator": 0, "dense": True, "limit": 64}])

    def test_failed_steps_stay_failed_after_replay(self):
        steps = [{"action": "piece", "degree": 4, "basis": True, "limit": 3}]
        status, record = calculate_algebra(request("x^4+y^4+z^4+w^4", steps))
        self.assertEqual((status, record["result"]["steps"][0]["error"]["code"]), (200, "resource_exhausted"))
        restored = replayed(record)
        self.assertEqual(restored["result"]["steps"], record["result"]["steps"])
        experiment = algebra_request(script_request(record))
        self.assertFalse(experiment.complete)
        self.assertEqual(experiment.values, (None,))


class OperatorEvidenceTests(unittest.TestCase):
    def test_computed_evidence_is_exported_and_replayed(self):
        values = session_values(FERMAT + "M = multiplication_map(J, x^2*y^2, 4)\n")
        M = values["M"]
        M.rank, M.kernel, M.matrix, M.rank_certificate
        record = M.record
        evidence = record["result"]["evidence_steps"]
        self.assertEqual([step["request"] for step in evidence], [
            {"action": "operator_rank", "operator": 0},
            {"action": "operator_rank", "operator": 0, "kernel": True, "certificate": True, "elements": True},
            {"action": "operator_matrix", "operator": 0, "dense": True},
            {"action": "operator_rank", "operator": 0, "certificate": True}])
        self.assertEqual(json.loads(script_request(record))["operands"]["steps"][1:], [s["request"] for s in evidence])
        self.assertEqual((record["result"]["hypersurface"], record["result"]["multiplier"],
                          record["result"]["multiplier_degree"], record["result"]["basis_order"]),
                         (values["J"].record["result"]["polynomial"], "x^2*y^2", 4,
                          "grevlex-standard-monomials-decreasing"))
        self.assertTrue(verify(evidence[1]["result"]["certificate"])["valid"])
        self.assertTrue(verify(evidence[3]["result"]["certificate"])["valid"])
        # Exporting reads what was computed and sends nothing to the kernel.
        with native_requests() as actions:
            M.record
            M.json
        self.assertEqual(actions, [])
        # A replay rebuilds the map with the same evidence, and reading it again computes nothing.
        restored = algebra_request(script_request(record))
        with native_requests() as actions:
            self.assertEqual((restored.rank, len(restored.kernel), restored.matrix), (M.rank, 18, M.matrix))
            self.assertTrue(verify(restored.rank_certificate)["valid"])
        self.assertEqual(actions, [])
        self.assertEqual(restored.record["result"], record["result"])
        self.assertEqual(replayed(record)["result"], record["result"])

    def test_export_then_compute_then_export_again(self):
        M = session_values(FERMAT + "M = multiplication_map(J, x^2*y^2, 4)\n")["M"]
        first = M.record
        self.assertEqual(first["result"]["evidence_steps"], [])
        self.assertEqual(len(json.loads(script_request(first))["operands"]["steps"]), 1)
        self.assertEqual(M.rank, 1)
        second = M.record
        self.assertEqual([s["request"] for s in second["result"]["evidence_steps"]],
                         [{"action": "operator_rank", "operator": 0}])
        self.assertEqual(first["result"]["evidence_steps"], [])
        self.assertTrue(verify(M.kernel_certificate)["valid"])
        third = M.record
        self.assertEqual(len(third["result"]["evidence_steps"]), 2)
        self.assertEqual(len(json.loads(script_request(third))["operands"]["steps"]), 3)
        restored = replayed(third)
        self.assertEqual(restored["result"], third["result"])
        self.assertEqual(algebra_request(script_request(second)).record["result"], second["result"])

    def test_prompt_and_script_export_the_same_evidence(self):
        source = (TYPED_ZEROS + "print(C.rank, C.nullity, C.kernel[0].representative)\n"
                  'print(C.multiplier_degree, len(C.record["result"]["evidence_steps"]))\n')
        script = run_script(source)
        self.assertEqual((script.returncode, script.stdout), (0, "0 1 1\n3 2\n"), script.stderr)
        status, output, error = run_prompt(source + "quit")
        self.assertEqual((status, error), (0, ""))
        self.assertIn("0 1 1\n", output)
        self.assertIn("3 2\n", output)


class KernelBatchTests(unittest.TestCase):
    def check_kernel(self, M, J, multiplier, source, target, count):
        with native_requests() as actions:
            kernel = M.kernel
        self.assertEqual(actions, ["operator_rank"])
        self.assertEqual(len(kernel), count)
        self.assertTrue(verify(M.kernel_certificate)["valid"])
        matrix = M.matrix
        columns = M.shape[1]
        certificate = M.kernel_certificate["kernel"]
        with native_requests() as actions:
            for index, element in enumerate(kernel):
                self.assertIs(element.jacobian_ring, J)
                self.assertEqual(element.degree, source)
                coordinates = element.coordinates
                self.assertEqual(list(coordinates), dense(certificate[index], columns))
                # An independent product with the exported matrix.
                self.assertTrue(all(sum(row[j] * coordinates[j] for j in range(columns)) == 0 for row in matrix))
                self.assertEqual(element.provenance, {
                    "kind": "operator_kernel", "index": index, "multiplier": multiplier, "multiplier_degree":
                    target - source, "source_degree": source, "target_degree": target,
                    "evidence": "exact_certificate_verified"})
                self.assertEqual(element.record["result"]["provenance"]["index"], index)
        self.assertEqual(actions, [])
        return kernel

    def test_small_kernel_comes_in_one_request(self):
        values = session_values(TYPED_ZEROS + "P = multiplication_map(J, x^2*y^2, 4)\n")
        J, P, C = values["J"], values["P"], values["C"]
        kernel = self.check_kernel(P, J, "x^2*y^2", 4, 8, 18)
        # The canonical representative is the class itself: reducing it again gives the same coordinates.
        for element in kernel[:4]:
            self.assertEqual(J(element.representative).coordinates, element.coordinates)
            self.assertTrue((element * J(values["x"] ** 2 * values["y"] ** 2)).is_zero)
        (one,) = self.check_kernel(C, J, "0", 0, 3, 1)
        self.assertEqual((str(one.representative), one.coordinates), ("1", (Fraction(1),)))
        replay = algebra_request(script_request(kernel[3].record))
        self.assertEqual((replay.degree, replay.coordinates), (4, kernel[3].coordinates))
        K = session_values(FERMAT)["J"]
        with self.assertRaisesRegex(ValueError, "different Jacobian rings"):
            multiplication_map(K, kernel[0], 4)
        card = algebra_value_help("k", kernel[0], {"k": kernel[0], "J": J})
        self.assertIn("kernel of a multiplication map", card)

    def test_large_nullity_kernel_comes_in_one_request(self):
        p, d = 2, 6
        names = ", ".join(f"x{i}" for i in range(6))
        quoted = ", ".join(f'"x{i}"' for i in range(6))
        F = " + ".join(f"x{2 * i}^{d} - x{2 * i + 1}^{d}" for i in range(p + 1))
        f = ", ".join(f"x{2 * i} - x{2 * i + 1}" for i in range(p + 1))
        g = ", ".join(" + ".join(f"x{2 * i}^{d - 1 - k}*x{2 * i + 1}^{k}" for k in range(d)) for i in range(p + 1))
        values = session_values(f"{names} = coordinates({quoted})\nJ = jacobian_ring({F})\n"
                                f"Z = complete_intersection_cycle(J, [{f}], [{g}])\n"
                                f"M = multiplication_map(J, Z.determinant, {d})\n")
        J, M = values["J"], values["M"]
        self.assertEqual((M.shape[1], M.nullity), (426, 407))
        with native_requests() as actions:
            kernel = M.kernel
        self.assertEqual(actions, ["operator_rank"])
        self.assertEqual(len(kernel), 407)
        self.assertTrue(verify(M.kernel_certificate)["valid"])
        self.assertTrue(all(k.jacobian_ring is J and k.degree == d for k in kernel))
        self.assertEqual([k.provenance["index"] for k in kernel], list(range(407)))
        certificate = M.kernel_certificate["kernel"]
        self.assertEqual([list(k.coordinates) for k in kernel[::50]], [dense(v, 426) for v in certificate[::50]])
        self.assertTrue(all(not (k * values["Z"].primitive) for k in kernel[:3]))

    def test_kernel_export_budget(self):
        # Only z^2*w^2 survives multiplication by x^2*y^2, so the kernel is spanned by the other 18 monomials.
        M = session_values(FERMAT + "M = multiplication_map(J, x^2*y^2, 4)\n")["M"]
        with self.assertRaisesRegex(LimitError, "18 vectors with 18 nonzero coordinates, above the export limit 17"):
            M._operator_call("operator_rank", kernel=True, elements=True, limit=17)
        self.assertEqual(M.record["result"]["evidence_steps"], [])
        self.assertEqual(len(M.kernel), 18)
        status, record = calculate_algebra(request("x^4+y^4+z^4+w^4", [
            {"action": "multiplication", "polynomial": "x^2*y^2", "source_degree": 4},
            {"action": "operator_rank", "operator": 0, "kernel": True, "limit": 17},
            {"action": "operator_rank", "operator": 0, "kernel": True, "limit": 18}]))
        self.assertEqual(status, 200)
        self.assertEqual(record["result"]["steps"][1]["error"]["code"], "resource_exhausted")
        self.assertEqual(len(record["result"]["steps"][2]["result"]["kernel"]), 18)
        self.assertNotIn("kernel_elements", record["result"]["steps"][2]["result"])

    def test_help_cards_describe_operators_and_experiments_without_computing(self):
        values = session_values(TYPED_ZEROS)
        C = values["C"]
        experiment = algebra_request(json.dumps(request("x^4+y^4+z^4+w^4", [{"action": "basis"}])))
        with native_requests() as actions:
            card = algebra_value_help("C", C, values)
            experiment_card = algebra_value_help("E", experiment, {"E": experiment})
        self.assertEqual(actions, [])
        self.assertIn("class of degree 3 from degree 0 to degree 3", card)
        self.assertIn("C.multiplier_degree", card)
        self.assertNotIn("_rank_data", vars(C))
        self.assertIn("docs/reference/cohomology.md#replay-and-the-command-line", experiment_card)
        self.assertIn("E.steps", experiment_card)
        status, output, error = run_prompt(FERMAT + 'E = algebra_request(\'{"operation":"jacobian-ring","ring":'
                                           '{"variables":["x","y","z","w"]},"operands":{"polynomial":"x^4+y^4+z^4+w^4",'
                                           '"steps":[{"action":"basis"}]}}\')\nhelp E\n'
                                           'print(E.complete, E.steps[0]["result"][0])\nquit')
        self.assertEqual((status, error), (0, ""))
        self.assertIn("step results of a jacobian-ring request", output)
        self.assertIn("True x^3\n", output)


if __name__ == "__main__":
    unittest.main()
