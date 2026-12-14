"""Working ideals in the canonical resolution's centre selection."""
from fractions import Fraction
import gzip
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from engine import centres
from engine.blowup_ideal import ideal_basis
from engine.centres import Frame, State, _groups
from engine.native_polynomial import symbols
from engine.origin_backend import resolve_origin
from engine.polynomial import parse


def grouped(frame, working, locus=(), functions=()):
    collection = tuple(({}, f, Fraction(1)) for f in functions)
    state = State(frame, collection, (), (), locus, working, (), ())
    return list(_groups(state))


class CentreWorkingPieces(unittest.TestCase):
    def test_native_coordinate_line_splits_match_the_archived_centres(self):
        from engine.kernel_json import _json_reply
        corpus = Path(__file__).resolve().parents[1] / "benchmarks/canonical-split-maxima.jsonl.gz"
        with gzip.open(corpus, "rt") as stream:
            for line in stream:
                record = json.loads(line)
                with self.subTest(names=json.loads(record["request"])["names"]):
                    self.assertEqual(_json_reply(record["symbol"], record["request"]), record["response"].encode())

    def test_partial_smooth_boundary_is_refined_and_replayable(self):
        from engine.resolution_complex import dual_complex
        names = list("xyz")
        source = "x^4+x*y^4+z^2*x*y^3"
        record = resolve_origin(parse(source, names), names, "intrinsic", seconds=10)
        boundary = record["dual_complex"]
        self.assertEqual((boundary["status"], len(boundary["vertices"]), len(boundary["cells"])),
                         ("complete", 10, 8))
        record.update(variables=names, polynomial=source, mode="intrinsic")
        self.assertEqual(dual_complex(record), boundary)
        del record["atlas"]
        self.assertEqual(dual_complex(record), boundary)

    def test_boundary_retry_preserves_partial_on_timeout(self):
        from subprocess import TimeoutExpired
        from time import monotonic
        from engine.exhaustive_resolution import refine_intrinsic_boundary
        checked = [], {"dual_complex": {"status": "partial"}}
        record = {"status": "resolved"}
        deadline = monotonic() + 5
        with patch("engine.fork_server.run", side_effect=TimeoutExpired("origin", 5)) as worker:
            self.assertEqual(refine_intrinsic_boundary({}, ["x"], record, checked, deadline, False),
                             (record, checked))
        self.assertGreater(worker.call_args.kwargs["timeout"], 0)
        self.assertLessEqual(worker.call_args.kwargs["timeout"], 5)

    def test_failed_refinement_resumes_unrestricted_field_construction(self):
        from subprocess import CompletedProcess, TimeoutExpired
        from engine.resolution_errors import LargeExtension, defer_large_extensions
        from engine.origin_backend import certified_model
        record = {"status": "resolved"}
        checked = [], {"dual_complex": {"status": "complete"}}
        attempts = []

        def verify(*args, **kwargs):
            attempts.append(defer_large_extensions.get())
            if attempts[-1]:
                raise LargeExtension
            return checked

        for failure in (TimeoutExpired("origin", 2), OSError("no worker"), CompletedProcess([], 3, ""),
                        CompletedProcess([], 0, "{"), CompletedProcess([], 0, "null"),
                        CompletedProcess([], 0, '{"record": {}, "certified": [[]]}'),
                        CompletedProcess([], 0, '{"record": {"status":"resolved"}, "certified": [[], {}]}'),
                        CompletedProcess([], 0, '{"record": null, "certified": [[], '
                                                '{"dual_complex":{"status":"complete"}}]}')):
            attempts.clear()
            with self.subTest(failure=failure), \
                    patch("engine.origin_backend.certified_outputs", side_effect=verify), \
                    patch("engine.fork_server.run", side_effect=[failure]) as worker:
                self.assertEqual(certified_model({}, record, list("xyz"), "intrinsic", False), (record, checked))
                worker.assert_called_once()
                self.assertEqual(attempts, [True, False])
                self.assertFalse(defer_large_extensions.get())

    def test_equivalent_presentations_on_the_locus_keep_the_original_representative(self):
        x, y, z = symbols("x y z")
        frame = Frame((x, y, z), (x, y), (z-x,))
        thick = x**(2**33 + 1)
        # On this frame and y=0 the third equation is a unit multiple of
        # the first. The ideal (x) has the same support, but another thickness.
        working = ((thick,), (thick,), ((2**101 + 3)*thick + y + z-x,), (x,), (x-1,))
        self.assertEqual(grouped(frame, working, locus=(y,)),
                         [(((thick,), (x,), (x-1,)), [])])

    def test_saturation_splits_branches_and_discards_pieces_outside_the_open(self):
        x, z, t = symbols("x z t")
        frame = Frame((x, z, t), (x,), (t*(t-1), z-t), units=(x,))
        # The two disjoint lines have t=0 and t=1. Two generators of
        # the support lead to the very same off-branch at each split.
        functions = (t,) * 8
        with patch.object(centres, "saturate", wraps=centres.saturate) as saturations:
            groups = grouped(frame, ((x-3,), (x,)), functions=functions)
        # Both surviving branches have one working ideal. Saturations per
        # new function stay bounded even though the off-branch has two generators.
        self.assertLessEqual(saturations.call_count, 8 * len(functions))
        self.assertEqual(len(groups), 2)
        branches = {}
        for working, collection in groups:
            self.assertEqual(len(working), 1)
            branches[tuple(item[1] for item in collection)] = ideal_basis(
                frame.variables, (*frame.rows, *working[0]))
        self.assertEqual(branches, {
            (): ideal_basis(frame.variables, (x-3, z, t)),
            functions: ideal_basis(frame.variables, (x-3, z-1, t-1)),
        })

    def test_triple_tangent_cone_resolves_by_the_expected_canonical_centres(self):
        names = ["x", "y", "z"]
        polynomial = parse("x*y*z+x^4+y^4+z^4", names)
        record = resolve_origin(polynomial, names, "embedded")
        self.assertIsNotNone(record)
        self.assertEqual((record["status"], record["engine"]), ("resolved", "canonical-blowups"))
        self.assertEqual([step["center"] for step in record["steps"]], ["points", "points", "curve"])
        self.assertEqual(record["steps"][0]["invariant"], ["3", "0", "1", "0", "1", "0", "oo"])
        self.assertEqual(len(record["charts"]), 20)
        intrinsic = resolve_origin(polynomial, names, "intrinsic")
        self.assertEqual(intrinsic["steps"], record["steps"][:1])
        self.assertEqual(len(intrinsic["charts"]), 3)
        dual = intrinsic["dual_complex"]
        self.assertEqual((dual["status"], len(dual["vertices"]), len(dual["cells"])), ("complete", 3, 3))
