"""Ownership of the classes that Jacobian ring actions construct, and bounded retained caches.

Ownership (R2): a class named by {"id": k} is borrowed, every other class an
action constructs is a temporary of that action, and only the returned result is
published. The native batch (the protocol's experiment) and the session replay
of the same steps must leave the same visible state after a success or a
failure. Caches (R3): rank and kernel data are kept on an operator only within
the retained byte limit, and the graded-piece cache keeps no empty piece and
evicts to its limits.

Every check reads the native accounting of the resources action. A dropped
session value returns its reference through a finalizer that the next native
call applies, so the tests call gc.collect() and then the next action; none reads
process memory.
"""
import gc
import json
import os
import unittest
from unittest.mock import patch

from engine.algebra import calculate_algebra
from engine.jacobian_ring import (AlgebraicClass, _row_from_text, class_relations, experiment, intersection_number,
                                  multiplication_map, verify)
from engine.polynomial import InputError, LimitError, UnsupportedComputation
from engine.session import new_session
from engine.session_algebra import algebra_request
from tests.test_jacobian_resources import EXPIRED, TESTING, _hook, testing

NAMES = ["x", "y", "z", "w"]
QUADRIC = "x*y+z*w"
LINE = {"cycle": {"equations": ["x", "z"], "cofactors": ["y", "w"]}}
OTHER_LINE = {"cycle": {"equations": ["x", "w"], "cofactors": ["y", "z"]}}
# V(F, F) is the whole surface, not a curve: the kernel rejects it before creating a class.
NOT_A_CURVE = {"cycle": {"equations": ["x*y+z*w", "x*y+z*w"], "cofactors": ["1", "0"]}}
POLARIZATION = {"polarization": True}
SETUP = ('x, y, z, w = coordinates("x", "y", "z", "w")\n'
         "Q = jacobian_ring(x*y + z*w)\n"
         "L1 = complete_intersection_cycle(Q, [x, z], [y, w])\n"
         "L2 = complete_intersection_cycle(Q, [x, w], [y, z])\n")
FERMAT = 'x, y, z, w = coordinates("x", "y", "z", "w")\nJ = jacobian_ring(x^4 + y^4 + z^4 + w^4)\n'


def rows(spec):
    """A class specification with its expression strings as native rows."""
    if "cycle" in spec:
        return {"cycle": {key: [_row_from_text(f, NAMES) for f in value] for key, value in spec["cycle"].items()}}
    if "combination" in spec:
        return {"combination": [[c, rows(part)] for c, part in spec["combination"]]}
    return dict(spec)


def native_step(step):
    out = dict(step)
    for key in ("spec", "left", "right"):
        if key in out:
            out[key] = rows(out[key])
    if "classes" in out:
        out["classes"] = [rows(spec) for spec in out["classes"]]
    return out


def outcome(step):
    return ("error", step["error"]["message"]) if "error" in step else ("result", step["result"])


def class_counts(report):
    return {key: report["classes"][key] for key in ("live", "issued", "bytes", "destroyed")}


def batch(steps):
    """The native batch: one experiment, with a final native resources step for the diagnostics."""
    data = experiment({"variables": 4, "polynomial": _row_from_text(QUADRIC, NAMES),
                       "steps": [native_step(step) for step in steps] + [{"action": "resources"}]})
    return [outcome(step) for step in data["steps"][:-1]], data["steps"][-1]["result"]


def protocol(steps):
    """The public batch route of the CLI, HTTP and worker."""
    status, record = calculate_algebra({"operation": "jacobian-ring", "ring": {"variables": NAMES},
                                        "operands": {"polynomial": QUADRIC, "steps": steps}})
    assert status == 200, record
    return [outcome(step) for step in record["result"]["steps"]]


def replay(steps):
    """The session replay of the same request, and the native accounting of its ring afterwards."""
    value = algebra_request(json.dumps({"operation": "jacobian-ring", "ring": {"variables": NAMES},
                                        "operands": {"polynomial": QUADRIC, "steps": steps}}))
    steps_out = [outcome(step) for step in value.steps] if hasattr(value, "complete") else None
    gc.collect()
    return steps_out, value, value.jacobian_ring._context(action="resources")


def session(source):
    s = new_session(None)
    list(s.run(source))
    return s.variables


def resources(ring, **limits):
    if limits:
        return ring._context(action="resources", limits=limits)
    return ring._context(action="resources")


class RouteAgreementTests(unittest.TestCase):
    """A failed or successful action leaves the same state in the native batch and in the session replay."""

    def agree(self, steps):
        native, report = batch(steps)
        public = protocol(steps)
        replayed, value, replay_report = replay(steps)
        # The protocol presents the native rows as expressions, as the replayed experiment does.
        self.assertEqual(replayed, public)
        self.assertEqual([kind for kind, _ in public], [kind for kind, _ in native])
        self.assertEqual([m for kind, m in public if kind == "error"], [m for kind, m in native if kind == "error"])
        self.assertEqual(class_counts(replay_report), class_counts(report))
        return native, report, value

    def test_failed_intersection_releases_its_literal_operand(self):
        # FOLLOWUP-R1-R4.md section 4. Before this change the batch kept class 0 (live 1, 451 bytes) and its
        # next step succeeded, while the replay released it and its next step failed.
        steps = [{"action": "intersection", "left": POLARIZATION, "right": {"id": 999}},
                 {"action": "class", "spec": {"id": 0}},
                 {"action": "intersection", "left": LINE, "right": POLARIZATION},
                 {"action": "class", "spec": OTHER_LINE},
                 {"action": "class", "spec": {"id": 3}}]
        results, report, _ = self.agree(steps)
        self.assertEqual(results[0], ("error", "Unknown class id."))
        self.assertEqual(results[1], ("error", "The class 0 was released."))
        self.assertEqual(results[2][1]["value"], "1")
        # Ids 1 and 2 were the temporaries of step 2, so the new class is 3 and ids were never reissued.
        self.assertEqual((results[3][1]["class"], results[4][1]["class"]), (3, 3))
        self.assertEqual(results[4][1]["spec"], results[3][1]["spec"])
        self.assertEqual(class_counts(report)["live"], 1)
        self.assertEqual(class_counts(report)["issued"], 4)
        self.assertEqual(report["classes"]["temporaries_released"], 3)

    def test_failed_relations_release_their_literal_classes(self):
        steps = [{"action": "relations", "classes": [POLARIZATION, LINE, {"id": 999}]},
                 {"action": "class", "spec": {"id": 1}},
                 {"action": "relations", "classes": [LINE, OTHER_LINE, POLARIZATION]}]
        results, report, _ = self.agree(steps)
        self.assertEqual(results[0], ("error", "Unknown class id."))
        self.assertEqual(results[1], ("error", "The class 1 was released."))
        self.assertEqual((results[2][1]["rank"], results[2][1]["relations"]), (2, [["-1", "-1", "1"]]))
        self.assertEqual((class_counts(report)["live"], class_counts(report)["issued"]), (0, 5))

    def test_failed_and_successful_nested_combinations(self):
        steps = [{"action": "class", "spec": {"combination": [["1", LINE], ["2", {"id": 999}]]}},
                 {"action": "class", "spec": {"id": 0}},
                 {"action": "class", "spec": {"combination": [["1", LINE], ["1", OTHER_LINE]]}},
                 {"action": "class", "spec": {"id": 1}},
                 {"action": "class", "spec": {"id": 3}},
                 {"action": "intersection", "left": {"id": 3}, "right": {"id": 3}}]
        results, report, _ = self.agree(steps)
        self.assertEqual(results[0], ("error", "Unknown class id."))
        self.assertEqual(results[1], ("error", "The class 0 was released."))
        # The combination copied its parts, ids 1 and 2, which ended with the action.
        combination = results[2][1]
        self.assertEqual((combination["class"], combination["degree"]), (3, "2"))
        self.assertEqual([term[0] for term in combination["spec"]["combination"]], ["1", "1"])
        self.assertTrue(all("cycle" in term[1] for term in combination["spec"]["combination"]))
        self.assertEqual(results[3], ("error", "The class 1 was released."))
        self.assertEqual(results[4][1]["degree"], "2")
        # (L1 + L2)^2 = 0 + 1 + 1 + 0 on the quadric surface.
        self.assertEqual(results[5][1]["value"], "2")
        self.assertEqual((class_counts(report)["live"], class_counts(report)["issued"]), (1, 4))

    def test_failures_keep_a_published_class(self):
        steps = [{"action": "class", "spec": LINE},
                 {"action": "intersection", "left": {"id": 0}, "right": {"id": 999}},
                 {"action": "relations", "classes": [{"id": 0}, NOT_A_CURVE]},
                 {"action": "class", "spec": {"id": 0}},
                 {"action": "intersection", "left": {"id": 0}, "right": POLARIZATION}]
        results, report, value = self.agree(steps)
        self.assertEqual(results[1], ("error", "Unknown class id."))
        self.assertIn("complete intersection of dimension 1", results[2][1])
        self.assertEqual(results[3][1]["spec"], results[0][1]["spec"])
        self.assertEqual(results[4][1]["value"], "1")
        self.assertEqual((class_counts(report)["live"], class_counts(report)["issued"]), (1, 2))
        # The replayed intersection borrowed class 0 and keeps it as a live value.
        self.assertEqual(value.values[4].left._operand(), {"id": 0})

    def test_refused_operand_in_a_native_batch(self):
        steps = [{"action": "resources", "limits": {"classes": 1}},
                 native_step({"action": "intersection", "left": LINE, "right": OTHER_LINE}),
                 {"action": "class", "spec": {"id": 0}},
                 {"action": "resources", "limits": {"classes": 8}},
                 native_step({"action": "intersection", "left": LINE, "right": OTHER_LINE}),
                 {"action": "resources"}]
        data = experiment({"variables": 4, "polynomial": _row_from_text(QUADRIC, NAMES), "steps": steps})
        results = [outcome(step) for step in data["steps"]]
        self.assertEqual(data["steps"][1]["error"]["code"], "resource_exhausted")
        self.assertIn("limit of 1", results[1][1])
        self.assertEqual(results[2], ("error", "The class 0 was released."))
        self.assertEqual(results[4][1]["value"], "1")
        final = results[5][1]["classes"]
        self.assertEqual((final["live"], final["issued"], final["bytes"]), (0, 3, 0))


    def test_script_and_prompt_replay(self):
        from tests.cli_support import run_prompt, run_script
        request = json.dumps({"operation": "jacobian-ring", "ring": {"variables": NAMES}, "operands": {
            "polynomial": QUADRIC, "steps": [
                {"action": "intersection", "left": POLARIZATION, "right": {"id": 999}},
                {"action": "class", "spec": {"id": 0}},
                {"action": "intersection", "left": LINE, "right": OTHER_LINE}]}})
        lines = [f"E = algebra_request('{request}')",
                 'print(E.steps[0]["error"]["message"], E.steps[1]["error"]["message"], E.values[2].value)',
                 "N = E.values[2]",
                 "print(intersection_number(N.left, N.right).value, (N.left + N.right).degree)"]
        expected = ["Unknown class id. The class 0 was released. 1", "1 2"]
        script = run_script("\n".join(lines) + "\n")
        self.assertEqual((script.returncode, script.stdout.splitlines()), (0, expected), script.stderr)
        status, output, error = run_prompt("\n".join([*lines, "quit"]))
        self.assertEqual((status, error), (0, ""))
        self.assertEqual([chunk.rstrip("\n") for chunk in output.split("atlas> ")[1:-1] if chunk.strip()], expected)


class LiveContextTests(unittest.TestCase):
    """Failures at every stage keep an independent live class and its single reference."""

    def setUp(self):
        values = session(SETUP)
        self.Q, self.L1, self.L2 = values["Q"], values["L1"], values["L2"]
        self.keep = (self.L1.degree, self.L1.determinant, self.L1.hypotheses, self.L1._operand())

    def call(self, **request):
        return self.Q._context(**request)

    def assert_unchanged(self, before, temporaries):
        gc.collect()
        after = resources(self.Q)
        self.assertEqual({k: after["classes"][k] for k in ("live", "bytes")},
                         {k: before["classes"][k] for k in ("live", "bytes")})
        self.assertEqual(after["retained_bytes"], before["retained_bytes"])
        self.assertEqual(after["classes"]["issued"], before["classes"]["issued"] + temporaries)
        self.assertEqual(after["classes"]["temporaries_released"],
                         before["classes"]["temporaries_released"] + temporaries)
        self.assertEqual((self.L1.degree, self.L1.determinant, self.L1.hypotheses, self.L1._operand()), self.keep)
        # The context stays usable.
        self.assertEqual(intersection_number(self.L1, self.L2).value, 1)

    def test_failure_at_every_stage(self):
        line, other = rows(LINE), rows(OTHER_LINE)
        stages = [
            ("a bad later operand", InputError, 1, dict(action="intersection", left=line, right={"id": 999})),
            ("a bad nested part", InputError, 2,
             dict(action="relations", classes=[line, {"combination": [["1", other], ["1", {"id": 999}]]}])),
            ("a geometry rejection", UnsupportedComputation, 2,
             dict(action="intersection", left={"combination": [["1", line]]}, right=rows(NOT_A_CURVE))),
        ]
        for label, error, temporaries, request in stages:
            with self.subTest(stage=label):
                before = resources(self.Q)
                with self.assertRaises(error):
                    self.call(**request)
                self.assert_unchanged(before, temporaries)

    def test_a_released_id_never_names_another_class(self):
        released = AlgebraicClass._make(self.Q, POLARIZATION)
        gone = released._id
        del released
        gc.collect()
        before = resources(self.Q)
        with self.assertRaisesRegex(InputError, f"class {gone} was released"):
            self.call(action="relations", classes=[{"id": self.L2._id}, rows(LINE), {"id": gone}])
        self.assert_unchanged(before, 1)
        made = AlgebraicClass._make(self.Q, POLARIZATION)
        self.assertGreater(made._id, gone + 1)

    def test_resource_refusal(self):
        before = resources(self.Q)
        live = before["classes"]["live"]
        resources(self.Q, classes=live + 1)
        with self.assertRaisesRegex(LimitError, "class values"):
            self.call(action="intersection", left=rows(LINE), right=rows(OTHER_LINE))
        with self.assertRaisesRegex(LimitError, "class values"):
            self.call(action="class", spec={"combination": [["1", rows(LINE)], ["1", POLARIZATION]]})
        resources(self.Q, classes=65536)
        self.assert_unchanged(before, 2)
        # A byte limit at the current usage refuses the first new operand the same way.
        before = resources(self.Q)
        resources(self.Q, bytes=before["retained_bytes"])
        with self.assertRaisesRegex(LimitError, "estimated retained storage"):
            self.call(action="relations", classes=[{"id": self.L1._id}, rows(LINE)])
        resources(self.Q, bytes=1 << 30)
        self.assert_unchanged(before, 0)

    def test_certificate_expiry(self):
        if _hook() is None:
            self.skipTest("Build the native kernel with make groebner to use the Jacobian ring testing hooks.")
        environment = patch.dict(os.environ, TESTING)
        environment.start()
        self.addCleanup(environment.stop)
        testing(reset=True)
        self.addCleanup(testing, reset=True)
        for label, request in (("intersection", dict(action="intersection", left=rows(LINE), right=rows(OTHER_LINE),
                                                     certificate=True)),
                               ("relations", dict(action="relations", certificate=True,
                                                  classes=[rows(LINE), rows(OTHER_LINE), POLARIZATION]))):
            with self.subTest(action=label):
                before = resources(self.Q)
                testing(expire_in_lift_after=1)
                with self.assertRaisesRegex(LimitError, EXPIRED):
                    self.call(**request)
                temporaries = 2 if label == "intersection" else 3
                self.assert_unchanged(before, temporaries)
        # Borrowed operands of the session functions keep their references through an expiry.
        before = resources(self.Q)
        testing(expire_in_lift_after=1)
        with self.assertRaisesRegex(LimitError, EXPIRED):
            intersection_number(self.L1, self.L2, certificate=True)
        self.assert_unchanged(before, 0)
        self.assertTrue(verify(intersection_number(self.L1, self.L2, certificate=True).certificate)["valid"])

    def test_the_kept_class_has_exactly_one_reference(self):
        line = rows(LINE)
        for _ in range(3):
            with self.assertRaises(InputError):
                self.call(action="intersection", left={"id": self.L1._id}, right={"id": 999})
            self.call(action="relations", classes=[{"id": self.L1._id}, line])
        before = resources(self.Q)["classes"]["live"]
        self.L1._release()
        self.assertEqual(resources(self.Q)["classes"]["live"], before - 1)
        with self.assertRaisesRegex(InputError, "was released"):
            self.call(action="class", spec={"id": self.L1._id})


class ReclamationTests(unittest.TestCase):
    """Successful literal and nested constructions leave only what their results return."""

    def test_repeated_literal_operations_recover_hidden_capacity(self):
        values = session(SETUP)
        Q, L1 = values["Q"], values["L1"]
        line, other = rows(LINE), rows(OTHER_LINE)
        H = AlgebraicClass._make(Q, POLARIZATION)
        start = resources(Q)
        for i in range(25):
            self.assertEqual(Q._context(action="intersection", left=line, right=other)["value"], "1")
            self.assertEqual(Q._context(action="relations", classes=[line, other, POLARIZATION])["rank"], 2)
            nested = {"combination": [[str(i + 1), {"combination": [["1", line], ["1", other]]}], ["1", {"id": L1._id}]]}
            C = AlgebraicClass(Q, Q._context(action="class", spec=nested))
            self.assertEqual(C.degree, 2 * (i + 1) + 1)
            D = -C + L1
            self.assertEqual(intersection_number(D, H).value, -2 * (i + 1))
            del C, D
        gc.collect()
        end = resources(Q)
        self.assertEqual(end["classes"]["live"], start["classes"]["live"])
        self.assertEqual(end["classes"]["bytes"], start["classes"]["bytes"])
        self.assertEqual(end["retained_bytes"], start["retained_bytes"])
        # Per round: 2 + 3 temporaries, the nested combination's 3 parts and its result, -C and -C + L1.
        self.assertEqual(end["classes"]["issued"] - start["classes"]["issued"], 25 * 11)
        self.assertEqual(end["classes"]["temporaries_released"] - start["classes"]["temporaries_released"], 25 * 8)

    def test_replayed_values_hold_no_hidden_reference(self):
        values = session(SETUP)
        N = intersection_number(values["L1"], values["L2"])
        R = class_relations([values["L1"], values["L2"], values["Q"].polarization])
        for saved in (N, R):
            request = json.loads(saved.record["replay"]["script"].split("algebra_request(", 1)[1]
                                 .rsplit(")\nprint", 1)[0][1:-1])
            restored = algebra_request(json.dumps(request))
            gc.collect()
            report = resources(restored.jacobian_ring)
            # The literal operands were released when the step ended; the value keeps their data.
            self.assertEqual((report["classes"]["live"], report["retained_bytes"]), (0, 0))
            self.assertEqual(restored.record["result"], saved.record["result"])
            operands = (restored.left, restored.right) if saved is N else restored.classes
            for value in operands:
                self.assertNotIn("id", value._operand())
            # They remain usable: an operation sends their definitions as temporaries.
            if saved is N:
                self.assertEqual(intersection_number(restored.left, restored.right).value, 1)
                self.assertEqual((restored.left + restored.right).degree, 2)
            else:
                self.assertEqual(class_relations(list(restored.classes)).rank, 2)
            gc.collect()
            self.assertEqual(resources(restored.jacobian_ring)["classes"]["live"], 0)


class RankCacheTests(unittest.TestCase):
    """Rank and kernel data are kept on an operator only within the retained byte limit."""

    def setUp(self):
        values = session(FERMAT)
        self.J, self.x, self.y, self.z, self.w = (values[k] for k in ("J", "x", "y", "z", "w"))

    def caches(self):
        return resources(self.J)["operators"]["rank_caches"]

    def test_uncached_operator_at_the_limit(self):
        M = multiplication_map(self.J, self.x * self.y, 2)
        before = resources(self.J)
        self.assertEqual(before["operators"]["rank_caches"]["count"], 0)
        resources(self.J, bytes=before["retained_bytes"])
        for options in ({}, {"kernel": True}, {"certificate": True}):
            with self.subTest(options=options), self.assertRaises(LimitError) as caught:
                self.J._context(action="operator_rank", operator=M._data["operator"], **options)
            details = caught.exception.details
            self.assertEqual((details["resource"], details["operation"]), ("retained_bytes", "rank cache"))
            self.assertEqual((details["retained_bytes"], details["limit"]), (before["retained_bytes"],) * 2)
        after = resources(self.J)
        self.assertEqual(after["retained_bytes"], before["retained_bytes"])
        self.assertEqual(after["operators"]["bytes"], before["operators"]["bytes"])
        self.assertEqual(after["operators"]["rank_caches"], {"count": 0, "bytes": 0, "refused": 3})
        # Raising the limit admits the cache, and later requests reuse it.
        resources(self.J, bytes=1 << 30)
        self.assertEqual((M.rank, M.nullity), (8, 2))
        self.assertTrue(verify(M.rank_certificate)["valid"])
        cached = resources(self.J)
        self.assertEqual(cached["operators"]["rank_caches"]["count"], 1)
        self.assertGreater(cached["retained_bytes"], before["retained_bytes"])
        resources(self.J, bytes=cached["retained_bytes"])
        again = self.J._context(action="operator_rank", operator=M._data["operator"], certificate=True)
        self.assertEqual(again["certificate"], M.rank_certificate)
        self.assertEqual(resources(self.J)["retained_bytes"], cached["retained_bytes"])

    def test_reclaimed_capacity_admits_the_cache(self):
        M = multiplication_map(self.J, self.x, 4)
        other = multiplication_map(self.J, self.y, 4)
        self.assertEqual(other.rank, 13)
        used = resources(self.J)["retained_bytes"]
        resources(self.J, bytes=used)
        with self.assertRaisesRegex(LimitError, "keeps its earlier data"):
            M.rank
        del other
        gc.collect()
        self.assertEqual((M.rank, M.nullity), (13, 6))
        report = resources(self.J)
        self.assertLessEqual(report["retained_bytes"], report["byte_limit"])
        self.assertEqual(len(M.kernel), 6)

    def test_refused_kernel_upgrade_keeps_the_rank_cache(self):
        # Multiplication by x + y + z + w from R_5 onto R_6 has full rank 10, certified modulo a prime, so its first
        # cache holds no echelon form; the kernel needs the exact echelon form, a larger cache.
        M = multiplication_map(self.J, self.x + self.y + self.z + self.w, 5)
        rank = M._rank(certificate=True)
        small = self.caches()
        self.assertEqual((rank["rank"], small["count"]), (10, 1))
        used = resources(self.J)["retained_bytes"]
        resources(self.J, bytes=used)
        with self.assertRaises(LimitError) as caught:
            M.kernel
        self.assertEqual(caught.exception.details["operation"], "rank cache")
        self.assertEqual(caught.exception.details["estimated_bytes"], 1)  # refused before the echelon form
        self.assertEqual({k: self.caches()[k] for k in ("count", "bytes")}, {k: small[k] for k in ("count", "bytes")})
        # The earlier cache stays valid and is reused.
        again = self.J._context(action="operator_rank", operator=M._data["operator"], certificate=True)
        self.assertEqual(again, rank)
        self.assertTrue(verify(again["certificate"])["valid"])
        self.assertEqual(resources(self.J)["retained_bytes"], used)
        # With room only for part of the upgrade, the exact form is computed and then refused.
        resources(self.J, bytes=used + 16)
        with self.assertRaises(LimitError) as caught:
            M.kernel
        self.assertGreater(caught.exception.details["estimated_bytes"], 16)
        self.assertEqual(self.caches()["bytes"], small["bytes"])
        resources(self.J, bytes=1 << 30)
        self.assertEqual(len(M.kernel), 6)
        self.assertTrue(verify(M.kernel_certificate)["valid"])
        self.assertGreater(self.caches()["bytes"], small["bytes"])

    def test_sustained_operators_with_caches_under_a_byte_limit(self):
        survivor = multiplication_map(self.J, self.y, 4)
        self.assertEqual(survivor.rank, 13)
        first = multiplication_map(self.J, self.x, 4)
        self.assertEqual(first.rank, 13)
        # Room for the survivor and one ranked map: each dropped map returns its storage before the next.
        limit = resources(self.J)["retained_bytes"]
        del first
        gc.collect()
        resources(self.J, bytes=limit)
        start = resources(self.J)
        for i in range(150):
            M = multiplication_map(self.J, (i + 1) * self.x, 4)
            self.assertEqual(M.rank, 13)
            del M
            gc.collect()
        end = resources(self.J)
        self.assertEqual(end["operators"]["live"], start["operators"]["live"])
        self.assertEqual(end["operators"]["issued"], start["operators"]["issued"] + 150)
        self.assertEqual(end["retained_bytes"], start["retained_bytes"])
        self.assertLessEqual(end["retained_bytes"], end["byte_limit"])
        self.assertEqual(end["operators"]["rank_caches"]["refused"], 0)
        self.assertEqual(survivor.kernel_certificate["kind"], "matrix-kernel")


class PieceCacheTests(unittest.TestCase):
    """The graded-piece cache keeps no empty piece and evicts to its limits without changing any value."""

    def test_empty_degrees_are_exact_and_not_kept(self):
        J = session(FERMAT)["J"]
        resources(J, piece_count=4)
        start = resources(J)["pieces"]
        degrees = [*range(9, 409), *range(-200, 0)]
        for k in degrees:
            piece = J._context(action="piece", degree=k, basis=True)
            self.assertEqual((piece["dimension"], piece["basis"]), ("0", []))
        # Multiplication between empty pieces is a 0 by 0 map.
        empty = multiplication_map(J, 1, 12)
        self.assertEqual((empty.shape, empty.rank), ((0, 0), 0))
        pieces = resources(J)["pieces"]
        self.assertEqual(pieces["count"], start["count"])
        self.assertEqual(pieces["bytes"], start["bytes"])
        self.assertGreaterEqual(pieces["empty_not_kept"] - start["empty_not_kept"], len(degrees) + 1)
        self.assertEqual(J.piece(4).dimension, 19)
        self.assertEqual(J.piece(9).dimension, 0)

    def test_nonempty_pieces_evict_and_recompute_the_same_basis(self):
        values = session('x, y, z = coordinates("x", "y", "z")\nK = jacobian_ring(x^2*y + x*y^2)\n')
        K, x, y, z = (values[k] for k in ("K", "x", "y", "z"))
        M = multiplication_map(K, x, 5)
        kernel = M.kernel
        self.assertTrue(kernel)
        matrix = K._context(action="operator_matrix", operator=M._data["operator"])
        basis = K.piece(5).basis
        element = K(x * z ** 4 + 3 * z ** 5)
        resources(K, piece_count=3)
        dimensions = [K._context(action="piece", degree=k, basis=True)["dimension"] for k in range(6, 46)]
        self.assertEqual(dimensions, [K._context(action="piece", degree=k)["dimension"] for k in range(6, 46)])
        report = resources(K)["pieces"]
        self.assertLessEqual(report["count"], 3)
        self.assertGreaterEqual(report["evicted"], 37)
        self.assertLessEqual(report["bytes"], report["byte_limit"])
        # The surviving operator, the basis convention and the coordinates are unchanged after recomputation.
        self.assertEqual(K.piece(5).basis, basis)
        self.assertEqual(K._context(action="operator_matrix", operator=M._data["operator"]), matrix)
        fresh = K._context(action="operator_rank", operator=M._data["operator"], kernel=True, elements=True)
        self.assertEqual([r["representative"] for r in fresh["kernel_elements"]],
                         [k._data["representative"] for k in kernel])
        self.assertEqual(K(x * z ** 4 + 3 * z ** 5).coordinates, element.coordinates)
        # A byte limit below one piece keeps none after each call, and values stay exact.
        resources(K, piece_bytes=1)
        self.assertEqual(resources(K)["pieces"]["count"], 0)
        self.assertEqual(K.piece(5).basis, basis)
        self.assertEqual(K(x * z ** 4 + 3 * z ** 5).coordinates, element.coordinates)
        self.assertEqual(resources(K)["pieces"]["count"], 0)

    def test_limits_and_reporting(self):
        J = session(FERMAT)["J"]
        J.piece(4).basis
        report = resources(J, piece_count=0)
        self.assertEqual((report["pieces"]["count"], report["pieces"]["bytes"]), (0, 0))
        self.assertGreaterEqual(report["pieces"]["evicted"], 1)
        self.assertEqual(set(report["pieces"]), {"count", "monomials", "bytes", "count_limit", "byte_limit", "evicted",
                                                 "empty_not_kept"})
        self.assertEqual(set(report["classes"]), {"live", "issued", "limit", "bytes", "destroyed",
                                                  "temporaries_released"})
        self.assertEqual(set(report["operators"]["rank_caches"]), {"count", "bytes", "refused"})
        self.assertIn("not process memory", report["byte_estimate"])
        default = resources(session(FERMAT)["J"])["pieces"]
        self.assertEqual((default["count_limit"], default["byte_limit"]), (1024, 1 << 28))
        for bad in ({"pieces": 1}, {"piece_count": -1}, {"piece_bytes": "1"}):
            with self.subTest(limits=bad), self.assertRaises(InputError):
                J._context(action="resources", limits=bad)


if __name__ == "__main__":
    unittest.main()
