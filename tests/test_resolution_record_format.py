"""The versioned file contract shared by Atlas producers and readers."""
import json
import unittest

from jsonschema import Draft202012Validator

from engine.resolve import resolve
from tests.cli_support import ROOT


class ResolutionRecordFormatTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        schema = json.loads((ROOT / "docs/reference/resolution-record-v1.schema.json").read_bytes())
        Draft202012Validator.check_schema(schema)
        cls.validator = Draft202012Validator(schema)

    def test_existing_examples_and_current_results(self):
        for path in (ROOT / "examples").glob("*.json"):
            with self.subTest(file=path.name):
                self.validator.validate(json.loads(path.read_bytes()))

        for inputs in (
            {"polynomial": "y^2-x^3", "monodromy": True},
            {"polynomial": "y^2-x^3", "mode": "intrinsic", "monodromy": True},
            {"polynomial": "x*y"},
            {"polynomial": "x+y^160", "search": "quick"},
            {"polynomial": "z*(z-x)*(z-y)", "variables": list("xyz"), "zetas_only": True},
            {"polynomial": "x^2+y^2+z^2", "variables": list("xyz"), "method": "jung"},
            {"polynomial": "x^2+y^3+z^5", "variables": list("xyz"), "method": "weighted"},
            {"polynomial": "y^2-x^3", "characteristic": 2},
            {"generators": ["y^2-x^3"]},
            {"generators": ["y^2-x^3"], "prime": ["x", "y"]},
        ):
            with self.subTest(inputs=inputs):
                record = resolve({"variables": ["x", "y"], **inputs})
                self.validator.validate(json.loads(json.dumps(record)))

    def test_invalid_or_ambiguous_documents(self):
        record = resolve({"polynomial": "x*y", "variables": ["x", "y"]})
        for change in ({"schema_version": 2}, {"mode": "unknown"}, {"variables": ["x", "x"]},
                       {"generators": ["x"]}, {"scope": "at_prime"}, {"charts": [None]},
                       {"dual_complex": {}}, {"monodromy_zeta": "1"}):
            with self.subTest(change=change):
                self.assertFalse(self.validator.is_valid({**record, **change}))
