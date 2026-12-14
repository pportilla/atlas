"""The smooth-centre rules over the atlas of a Newton modification, between the turns of the rules at the origin.

A curve of singular points of the strict transform along a degenerate
orbit is not a repair of the Newton method: it declines, and the
smooth-centre rules start from the original chart. Those can take long on
a germ whose Newton modification already separates the branches of its
singular locus, while the same rules over the charts of that modification
end soon. In a quick request the rules take turns; when each has had its
first turn without an answer, the process of engine/origin_backend.py tries
them once over the atlas (newton_repair.blowups_over_the_atlas). Its
record is a proposal of the Newton method, which the caller verifies by
replaying the blowups from the saved atlas. In an exhaustive search the
rules at the origin have lanes of their own, and the Newton lane of the race
goes on over its atlas itself (engine/exhaustive_resolution.py).
"""
from collections import Counter
from copy import deepcopy
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from engine import atlas, exhaustive_resolution, fork_server, local_blowups as lb, origin_backend, repair_cover
from engine import newton_repair, repair_replay
from engine import native_polynomial as npoly
from engine.native_library import _kernel
from engine.newton_backend import resolve_newton
from engine.newton_repair import blowups_over_the_atlas
from engine.polynomial import parse, parse_expression
from engine.repair_projection import composes
from engine.resolve import resolve
from engine.strata import proposal_chart_outputs

V = ["X", "Y", "Z"]
# A sextic with a curve of singular points through the origin that crosses a
# degenerate orbit of the Newton modification.
SEXTIC = ("X^6 - 2*X^3*Y^3 + Y^6 - 2*X^4*Y - 2*X*Y^4 - 8*X^2*Y^2*Z - 2*X^3*Z^2 - 2*Y^3*Z^2 + X^2*Y^2"
          " - 2*X*Y*Z^2 + Z^4")
# A surface of degree 18 with two curves of singular points through the
# origin. The rules at the origin do not end on it within minutes.
DEGREE_18 = (
    "X^12 + 4*X^11 - 6*X^10*Y^3 - 6*X^10*Z + 6*X^10 + 4*X^9 + 15*X^8*Y^6 + 18*X^8*Y^3*Z + 18*X^8*Y^3 + 15*X^8*Z^2"
    " + 18*X^8*Z + X^8 - 24*X^7*Y^6 + 144*X^7*Y^3*Z + 12*X^7*Y^3 - 24*X^7*Z^2 + 12*X^7*Z - 20*X^6*Y^9"
    " - 12*X^6*Y^6*Z + 42*X^6*Y^6 - 12*X^6*Y^3*Z^2 - 36*X^6*Y^3*Z - 20*X^6*Z^3 + 42*X^6*Z^2 + 32*X^5*Y^9"
    " - 96*X^5*Y^6*Z - 96*X^5*Y^3*Z^2 + 32*X^5*Z^3 + 15*X^4*Y^12 - 12*X^4*Y^9*Z - 2*X^4*Y^9 - 6*X^4*Y^6*Z^2"
    " - 30*X^4*Y^6*Z - 12*X^4*Y^3*Z^3 - 30*X^4*Y^3*Z^2 + 15*X^4*Z^4 - 2*X^4*Z^3 - 12*X^3*Y^12 - 48*X^3*Y^9*Z"
    " + 120*X^3*Y^6*Z^2 - 48*X^3*Y^3*Z^3 - 12*X^3*Z^4 - 6*X^2*Y^15 + 18*X^2*Y^12*Z - 12*X^2*Y^9*Z^2"
    " - 12*X^2*Y^6*Z^3 + 18*X^2*Y^3*Z^4 - 6*X^2*Z^5 + Y^18 - 6*Y^15*Z + 15*Y^12*Z^2 - 20*Y^9*Z^3 + 15*Y^6*Z^4"
    " - 6*Y^3*Z^5 + Z^6")


# Two branches of the singular locus share a rank-one double point on
# the first chart. Four more curves cross a second exceptional divisor.
DOUBLE_CURVES = (
    "X^8 - 12*X^7*Y^2 + 54*X^6*Y^4 - 2*X^6*Y^3 - 18*X^6*Y*Z - 112*X^5*Y^6 + 12*X^5*Y^5 + 96*X^5*Y^3*Z -"
    " 2*X^4*Y^9 + 105*X^4*Y^8 - 18*X^4*Y^7 - 30*X^4*Y^6*Z + X^4*Y^6 - 162*X^4*Y^5*Z - 18*X^4*Y^4*Z -"
    " 30*X^4*Y^3*Z^2 + 57*X^4*Y^2*Z^2 - 2*X^4*Z^3 + 12*X^3*Y^11 - 36*X^3*Y^10 + 4*X^3*Y^9 + 108*X^3*Y^8*Z"
    " + 72*X^3*Y^7*Z + 12*X^3*Y^6*Z - 60*X^3*Y^5*Z^2 - 36*X^3*Y^4*Z^2 - 60*X^3*Y^2*Z^3 - 18*X^2*Y^13 +"
    " 6*X^2*Y^12 - 72*X^2*Y^10*Z + 18*X^2*Y^9*Z + 180*X^2*Y^7*Z^2 + 42*X^2*Y^6*Z^2 - 72*X^2*Y^4*Z^3 -"
    " 2*X^2*Y^3*Z^3 - 18*X^2*Y*Z^4 + 4*X*Y^15 - 24*X*Y^9*Z^2 + 32*X*Y^6*Z^3 - 12*X*Y^3*Z^4 + Y^18 -"
    " 6*Y^15*Z + 15*Y^12*Z^2 - 20*Y^9*Z^3 + 15*Y^6*Z^4 - 6*Y^3*Z^5 + Z^6")


def shape(complex_):
    dimensions = Counter(cell["dimension"] for cell in complex_["cells"])
    return complex_["status"], len(complex_["vertices"]), dimensions[1], dimensions[2]


def over_the_atlas(text=SEXTIC):
    with blowups_over_the_atlas():
        record = resolve_newton(parse(text, V), V, "embedded", seconds=60, defer_outputs=True, frames="linear")
    record.update(variables=list(V), mode="embedded")
    return record


@unittest.skipIf(_kernel() is None, "Build the native kernel with make.")
class BlowupsOverTheAtlas(unittest.TestCase):
    def test_only_positive_dimensional_facet_repairs_change_the_opening(self):
        for text, expected in (
                ("(Z^3+Z*Y^3+X^9+X*Y^4)^2+Y^10+4*X^20+Z^7", ["atlas"]),
                ("(X^3+Y^3+Z^3)^2+X^9+2*Y^9+3*Z^9", ["order"]),
                ("Z^5+(Y^3-X^4)^2+X^7*Y", [])):
            with self.subTest(text=text):
                opening = []
                resolve_newton(parse(text, V), V, "intrinsic", defer_outputs=True, frames="linear", opening=opening)
                self.assertEqual(opening, expected)

    def test_intrinsic_curve_covers_and_conjugate_arms_replay(self):
        from engine.resolution_complex import dual_complex

        cases = []
        for t, term, path in ((0, "X^10", ["E4.1", "E2.1", "P1.B1", "E2.2", "E4.2"]),
                              (1, "Y^5", ["E1.1", "P1.B1", "E1.2"])):
            g = f"(Z^3+{t}*Z*Y^3+X^9+X*Y^4)"
            f = f"{g}^2+Y^10+4*X^20+Z^7"
            cases.extend([(f, path), (f"{f}+{term}*{g}", path)])
        cases.append(("(X^4+Y^4+Z^4)^3+X^5*(X^4+Y^4+Z^4)^2+X^15+2*Y^15+3*Z^15", ["P1.B1"]))
        for text, path in cases:
            poly = parse(text, V)
            with self.subTest(text=text), blowups_over_the_atlas():
                record = resolve_newton(poly, V, "intrinsic", defer_outputs=True, frames="linear")
                record.update(variables=V, mode="intrinsic", polynomial=text)
                # The generic projection of the reciprocal chart can exhaust
                # the search budget. Detect that regression without a timer.
                with patch("engine.geometric_components._shape", side_effect=AssertionError("projection")), \
                        patch("engine.atlas_gluing.glued_complex", side_effect=AssertionError("overlap")):
                    charts, output = proposal_chart_outputs(record, poly, integrals=False)
                    boundary = output["dual_complex"]
                    self.assertEqual(boundary["status"], "complete")
                    self.assertCountEqual([v["id"] for v in boundary["vertices"]], path)
                    self.assertCountEqual([frozenset(c["vertices"]) for c in boundary["cells"]],
                                          [frozenset(pair) for pair in zip(path, path[1:])])
                    record.update(atlas=charts, dual_complex=boundary)
                    self.assertEqual(dual_complex(json.loads(json.dumps(record))), boundary)

    def declined(self):
        why = {}
        found = resolve_newton(parse(SEXTIC, V), V, "embedded", seconds=60, defer_outputs=True, frames="linear",
                               diagnostics=why)
        return found, why.get("point_repair", "")

    def test_a_curve_on_a_degenerate_orbit_is_resolved_only_over_the_atlas(self):
        found, reason = self.declined()
        self.assertIsNone(found)
        self.assertIn("positive-dimensional locus", reason)
        record = over_the_atlas()
        self.assertEqual(record["engine"], "newton-polyhedron")
        # The permission ends with its block.
        self.assertIsNone(self.declined()[0])
        charts, output = proposal_chart_outputs(record, parse(SEXTIC, V), integrals=False)
        self.assertEqual(len(charts), 48)
        # Seven toric divisors, six of the blowups and the five conjugate
        # components of the divisor over the curve of singular points.
        found = output["dual_complex"]
        self.assertEqual(shape(found), ("complete", 18, 38, 21))
        self.assertEqual(sorted(v["id"] for v in found["vertices"] if v["id"].startswith("P1.B1.")),
                         [f"P1.B1.{k}" for k in range(1, 6)])

    def test_saved_record_is_verified_by_the_same_replay(self):
        record = over_the_atlas()
        saved = json.loads(json.dumps(record))
        _, first = proposal_chart_outputs(record, parse(SEXTIC, V), integrals=False)
        _, again = proposal_chart_outputs(saved, parse(SEXTIC, V), integrals=False)
        self.assertEqual(first["dual_complex"], again["dual_complex"])
        # Without one of its charts the cover of the removed centres is not the one of the replay.
        damaged = deepcopy(saved)
        damaged["charts"].pop()
        with self.assertRaisesRegex(lb.GiveUp, "complete cover"):
            proposal_chart_outputs(damaged, parse(SEXTIC, V), integrals=False)

    def test_charts_written_as_those_of_the_replay_need_no_reduced_basis(self):
        # The record of this engine has the charts of the replay as they are
        # written: they are paired without a basis of their equations.
        record = over_the_atlas()
        repair_replay._restore.cache_clear()
        with patch.object(repair_cover, "_owned_signature", side_effect=AssertionError("A basis was taken.")):
            _, output = proposal_chart_outputs(record, parse(SEXTIC, V), integrals=False)
        self.assertEqual(shape(output["dual_complex"]), ("complete", 18, 38, 21))
        # Another presentation of one chart is compared through the bases.
        saved = json.loads(json.dumps(record))
        chart = next(chart for chart in saved["charts"] if chart.get("repair_projection"))
        divisor = next(component for component in chart["components"] if component["id"] != "strict")
        divisor["ideal"] = [*divisor["ideal"], f"({divisor['ideal'][0]})^2"]
        repair_replay._restore.cache_clear()
        with patch.object(repair_cover, "_owned_signature", side_effect=AssertionError("A basis was taken.")):
            with self.assertRaisesRegex(AssertionError, "A basis was taken"):
                proposal_chart_outputs(saved, parse(SEXTIC, V), integrals=False)
        repair_replay._restore.cache_clear()
        _, again = proposal_chart_outputs(saved, parse(SEXTIC, V), integrals=False)
        self.assertEqual(shape(again["dual_complex"]), ("complete", 18, 38, 21))

    def test_declared_projection_of_a_chart_is_checked_by_composition(self):
        record = over_the_atlas()
        charts, _ = atlas.verified_modification_charts(record, parse(SEXTIC, V))
        children = [chart for chart in charts if chart.repair_projection]
        self.assertEqual(len(children), 33)
        for child in children[:6]:
            index, mapping = child.repair_projection
            parent = charts[index]
            self.assertTrue(composes(child, parent, mapping))
            self.assertFalse(composes(child, parent, tuple(reversed(mapping))))
            self.assertFalse(composes(child, parent, tuple(f + 1 for f in mapping)))
            self.assertFalse(composes(child, parent, mapping[:-1]))


NAMES = ("x", "y", "z")
SYMBOLS = tuple(map(npoly.Symbol, NAMES))
# Nineteen blowups: no rule ends in a turn of a millisecond.
LONG = npoly.from_terms(SYMBOLS, parse_expression("(x^2-y^3)*(x^2-z^3)+y^7", NAMES))


@unittest.skipIf(_kernel() is None, "Build the native kernel with make.")
class TurnsWithAnInterlude(unittest.TestCase):
    def run_rules(self, turn, answer, rules=("order", "complete", "direct")):
        calls = []

        def pause():
            calls.append(1)
            return answer

        result = lb.acampo_over(SYMBOLS, [("strict", 1, 1, (LONG,))], SYMBOLS, dimension=3, rules=rules, budget=None,
                                count_strata=False, rounds=turn, interlude=pause)
        return calls, result

    def test_called_once_after_the_first_round_and_the_rules_go_on(self):
        calls, (_, _, charts, centres) = self.run_rules(0.001, False)
        self.assertEqual(len(calls), 1)
        self.assertEqual((len(charts), len(centres)), (98, 19))

    def test_an_answer_of_the_interlude_stops_the_rules(self):
        calls = []

        def pause():
            calls.append(1)
            return True

        with self.assertRaisesRegex(lb.GiveUp, "Another method answered between the turns"):
            lb.acampo_over(SYMBOLS, [("strict", 1, 1, (LONG,))], SYMBOLS, dimension=3,
                           rules=("order", "complete", "direct"), budget=None, count_strata=False, rounds=0.001,
                           interlude=pause)
        self.assertEqual(len(calls), 1)

    def test_not_called_when_a_rule_answers_in_its_first_turn(self):
        calls, (_, _, charts, _) = self.run_rules(600, True)
        self.assertEqual(calls, [])
        self.assertEqual(len(charts), 98)

    def test_a_single_rule_has_its_first_turn_before_the_interlude(self):
        calls, (_, _, charts, _) = self.run_rules(0.001, False, rules=("order",))
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(charts), 98)

    def turns(self, rounds, interlude, count=6):
        """The seconds of the first turns of two rules that never answer, and the turns made before the interlude."""
        clock, given, before = [0.0], [], []

        def run(rule, variables, components, fibre, budget, limit, *rest, **options):
            if len(given) == count:
                return "stopped"
            given.append(round(limit - clock[0], 6))
            clock[0] = limit + 1
            raise lb.GiveUp("The turn is over.")

        def pause():
            before.append(len(given))
            return False

        with patch.object(lb, "_run", run), patch.object(lb, "monotonic", lambda: clock[0]):
            result = lb.acampo_over(SYMBOLS, [("strict", 1, 1, (LONG,))], SYMBOLS, dimension=3,
                                    rules=("order", "complete"), budget=None, count_strata=False, rounds=rounds,
                                    interlude=pause if interlude else None)
        self.assertEqual(result, "stopped")
        return given, before

    def test_the_turns_before_the_interlude_are_short_and_the_full_turns_follow(self):
        short = lb.INTERLUDE_TURN_SECONDS
        self.assertEqual(self.turns(40, True), ([short, short, 40, 40, 80, 80], [2]))
        # A short opening turn is shared. The regular turns then resume at full length.
        self.assertEqual(self.turns(3, True), ([1.5, 1.5, 3, 3, 6, 6], [2]))
        self.assertEqual(self.turns(40, False), ([40, 40, 80, 80, 160, 160], []))


def rules_that_only_pause(seen):
    """In place of the rules at the origin: their first round ends at once, without an answer."""
    def over(*args, interlude=None, **options):
        seen.append(interlude is not None)
        if interlude is not None and interlude():
            raise lb.GiveUp("Another method answered between the turns of the rules.")
        raise lb.GiveUp("No rule answered here.")
    return over


@unittest.skipIf(_kernel() is None, "Build the native kernel with make.")
class LaneOfTheSmoothCentreProcess(unittest.TestCase):
    def process(self, **options):
        seen, reasons = [], []
        with patch.object(lb, "acampo_over", rules_that_only_pause(seen)):
            record = origin_backend._resolve(parse(SEXTIC, V), V, "embedded", None, defer_outputs=True,
                                             reasons=reasons, **options)
        return record, seen, reasons

    def test_the_record_found_over_the_atlas_is_the_answer_of_the_process(self):
        record, seen, _ = self.process(safe=True, turn=30, after_newton=True)
        self.assertEqual(seen, [True])
        self.assertEqual(record["engine"], "newton-polyhedron")
        # It is the record of the Newton method, as it is.
        direct = over_the_atlas()
        for key in ("summary", "steps", "charts", "fan"):
            self.assertEqual(record[key], direct[key])

    def test_the_lane_is_for_rules_that_take_turns_and_only_when_asked(self):
        for options in (dict(safe=True, turn=30), dict(after_newton=True), dict(safe=True, turn=30, after_newton=False)):
            with self.subTest(**options):
                record, seen, reasons = self.process(**options)
                self.assertIsNone(record)
                self.assertEqual(seen, [False])
                self.assertEqual(reasons, ["No rule answered here."])

    def test_early_atlas_decline_keeps_all_origin_rules(self):
        with patch("engine.newton_backend.resolve_newton", return_value=None) as trial, \
                patch.object(lb, "acampo_over", side_effect=lb.GiveUp("declined")) as fallback:
            answer = origin_backend._resolve(parse("X^2+Y^3+Z^4", V), V, "intrinsic", None, safe=True,
                                             after_newton=True, opening="atlas")
        self.assertIsNone(answer)
        trial.assert_called_once()
        fallback.assert_called_once()
        self.assertCountEqual(fallback.call_args.kwargs["rules"], ["order", "complete", "direct"])
        self.assertIsNone(fallback.call_args.kwargs["deadline"])
        self.assertIsNone(fallback.call_args.kwargs["budget"])
        self.assertIsNone(fallback.call_args.kwargs["interlude"])

    def test_order_opening_requires_a_proof_to_restrict_the_locus(self):
        for text, isolated in (("X^2+Y^3+Z^4", True), ("X^2+Y^3", False),
                               ("2147483647*X^2+X*Y+Y^2+Z^2", False)):  # bad reduction
            with self.subTest(text=text), patch.object(lb, "acampo_over", side_effect=lb.GiveUp()) as search:
                origin_backend._resolve(parse(text, V), V, "intrinsic", None, safe=True, opening="order")
                self.assertEqual(search.call_args.kwargs["isolated_origin"], isolated)
                self.assertEqual(search.call_args.kwargs["rules"], ("order", "complete", "direct"))

    def answers(self, *replies):
        """The requests made to the process while it gives the replies in turn."""
        requests, left = [], list(replies)

        def run(command, *, input=None, **options):
            requests.append(json.loads(input))
            return SimpleNamespace(returncode=0, stdout=json.dumps(left.pop(0)), stderr="")

        return requests, patch.object(fork_server, "run", run)

    def test_the_caller_verifies_the_record_of_the_lane(self):
        record = json.loads(json.dumps(over_the_atlas()))
        requests, process = self.answers(record)
        verified = []
        with process:
            found = origin_backend.resolve_origin(parse(SEXTIC, V), V, "embedded", seconds=60, defer_outputs=True,
                                                  verified=verified, safe=True)
        self.assertEqual([request["after_newton"] for request in requests], [True])
        self.assertEqual(found["engine"], "newton-polyhedron")
        (kept, (charts, output)), = verified
        self.assertIs(kept, found)
        self.assertEqual(len(charts), 48)
        self.assertEqual(shape(output["dual_complex"]), ("complete", 18, 38, 21))

    def test_a_rejected_record_makes_the_rules_run_again_without_the_lane(self):
        damaged = json.loads(json.dumps(over_the_atlas()))
        damaged["charts"].pop()
        requests, process = self.answers(damaged, {"gave_up": "No rule answered here."})
        verified, why = [], {}
        with process:
            found = origin_backend.resolve_origin(parse(SEXTIC, V), V, "embedded", seconds=60, defer_outputs=True,
                                                  verified=verified, safe=True, diagnostics=why)
        self.assertIsNone(found)
        self.assertEqual([request["after_newton"] for request in requests], [True, False])
        self.assertEqual(verified, [])
        self.assertEqual(why, {"reason": "No rule answered here."})


@unittest.skipIf(_kernel() is None, "Build the native kernel with make.")
class NewtonLaneOfTheRace(unittest.TestCase):
    """In an exhaustive search the Newton lane goes on over its atlas, and says when it replays the record."""
    names = ["x", "y", "z"]

    def lane(self, polynomial="(x+y)^2+z^3+x^3", **settings):
        payload = dict(terms=[[list(e), str(c)] for e, c in parse(polynomial, self.names).items()],
                       variables=self.names, mode="embedded", compute="cpu", replay={"compute": "cpu"}, **settings)
        notes = []
        return exhaustive_resolution._run("newton", payload, notes.append), notes

    def test_the_racing_lane_blows_up_over_its_atlas_and_announces_the_replay(self):
        reply, notes = self.lane(racing=True)
        record = reply["record"]
        self.assertEqual(record["engine"], "newton-polyhedron")
        self.assertTrue(newton_repair.over_the_atlas(record))
        # The record waits for the other lanes, and the note says so.
        self.assertEqual(notes, [exhaustive_resolution._REPLAYING_WAITING])
        self.assertEqual(reply["certified"][1]["dual_complex"]["status"], "complete")

    def test_the_replay_of_a_record_with_point_blowups_has_the_other_note(self):
        reply, notes = self.lane("x^2*z-y^3-y^2*z", racing=True)
        record = reply["record"]
        self.assertEqual(record["engine"], "newton-polyhedron")
        self.assertFalse(newton_repair.over_the_atlas(record))
        self.assertEqual(notes, [exhaustive_resolution._REPLAYING])

    def test_alone_the_lane_declines_and_sends_no_note(self):
        reply, notes = self.lane()
        self.assertIsNone(reply["record"])
        self.assertEqual(notes, [])

    def test_the_note_is_a_line_before_the_reply_of_a_lane_process(self):
        import subprocess
        import sys
        from pathlib import Path
        payload = dict(terms=[[list(e), str(c)] for e, c in parse("(x+y)^2+z^3+x^3", self.names).items()],
                       variables=self.names, mode="embedded", compute="cpu", replay={"compute": "cpu"}, racing=True)
        lane = subprocess.Popen([sys.executable, "-m", "engine.exhaustive_resolution", "newton"],
                                cwd=Path(__file__).resolve().parents[1], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                text=True)
        notes = []
        reply = json.loads(exhaustive_resolution._exchange(lane, json.dumps(payload), notes.append))
        self.assertEqual(lane.returncode, 0)
        self.assertEqual(notes, [exhaustive_resolution._REPLAYING_WAITING])
        self.assertTrue(newton_repair.over_the_atlas(reply["record"]))


@unittest.skipIf(_kernel() is None, "Build the native kernel with make.")
class DegreeEighteen(unittest.TestCase):
    def test_singular_double_curves_and_conjugate_incidences(self):
        record = over_the_atlas(DOUBLE_CURVES)
        # Reconstruct the centres from the serialized fan, verify the cover,
        # and check the Jacobian on the owned part of every final chart.
        saved = json.loads(json.dumps(record))
        charts, output = proposal_chart_outputs(saved, parse(DOUBLE_CURVES, V), integrals=False)
        self.assertEqual(len(charts), 63)
        self.assertEqual(shape(output["dual_complex"]), ("complete", 23, 41, 19))
        centres = [c for step in saved["steps"] for c in step.get("centers", ())]
        self.assertEqual(Counter(c["dimension"] for c in centres), {1: 14, 0: 1})

    def test_resolved_through_the_public_entry_point(self):
        # The command line stops a quick request at its budget, which is twenty
        # seconds by default. The blowups over the atlas and their replay take
        # longer on this surface, so the request states its time.
        record = resolve({"polynomial": DEGREE_18, "variables": V, "mode": "embedded", "search": "quick",
                          "seconds": 60})
        self.assertEqual(record["status"], "resolved")
        self.assertEqual(record["engine"], "newton-polyhedron")
        # Twenty-three charts of the fan and fifty-eight blowups over them.
        self.assertEqual(len(record["charts"]), 237)
        found = record["dual_complex"]
        self.assertEqual(shape(found), ("complete", 71, 176, 106))
        # The divisor over the second curve of singular points returns to the
        # fibre along three disjoint curves: it has three components there.
        self.assertEqual(sorted(v["id"] for v in found["vertices"] if v["id"].startswith("P1.B19")),
                         ["P1.B19.1", "P1.B19.2", "P1.B19.3"])


if __name__ == "__main__":
    unittest.main()
