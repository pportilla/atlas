"""Certificate contracts: native structural validation (F1) and the scope of geometric claims (F2).

Every verdict below comes from the native verifier. The fixtures are written
out by hand from independent mathematics: diag(1, 2) has rank two over QQ and
rank one modulo 2, a cubic curve has odd dimension, x0*x1 + x2^2 is a singular
quadric, x0*(x1^3 + x2^3) contains the plane x0 = 0 inside V(x0*x1, x0*x2), and
V(x0^2, x1^4 + x2^4 + x3^4) is a double structure on a plane quartic curve.
"""
from copy import deepcopy
import json
import random
import unittest

from engine.algebra import calculate_algebra
from engine.jacobian_ring import CertificateCheck, _from_row, _row_from_text, _spec, verify, verify_certificate
from engine.polynomial import InputError, LimitError
from engine.session import json_value, new_session
from engine.session_algebra import polynomial
from engine.session_help import algebra_value_help
from tests.cli_support import run_prompt, run_script

CONVENTION = "villaflor-ci-v1"
INTERSECTION_CLAIM = ("left . right = (deg left deg right - c (d-1)^N)/d with raw(left) raw(right) - c det Hess(F) "
                      "in J")
QUADRIC = ('x, y, z, w = coordinates("x", "y", "z", "w")\n'
           "Q = jacobian_ring(x*y + z*w)\n"
           "L1 = complete_intersection_cycle(Q, [x, z], [y, w])\n"
           "L2 = complete_intersection_cycle(Q, [x, w], [y, z])\n"
           "T = Q.polarization\n")
QUARTIC_LINE = ('x, y, z, w = coordinates("x", "y", "z", "w")\n'
                "J = jacobian_ring(x^4 - y^4 + z^4 - w^4)\n"
                "L = complete_intersection_cycle(J, [x - y, z - w], "
                "[x^3 + x^2*y + x*y^2 + y^3, z^3 + z^2*w + z*w^2 + w^3])\n")
PREMISES = {"projective_hypersurface_smooth", "complete_intersection", "reduced", "decomposition"}


def session_values(source):
    session = new_session(None)
    list(session.run(source))
    return session.variables


def rank_certificate(columns, rows, rank, pivots, pivot_rows, coefficients, prime, **extra):
    return dict({"kind": "matrix-rank", "version": 1, "field": "QQ",
                 "matrix": {"rows": rows, "columns": len(columns), "entries": columns},
                 "rank": rank, "pivot_columns": pivots, "pivot_rows": pivot_rows,
                 "coefficients": coefficients, "prime": str(prime)}, **extra)


DIAGONAL = rank_certificate([[[0, "1"]], [[1, "2"]]], 2, 2, [0, 1], [0, 1], [], 3)


def kernel_certificate():
    """The kernel of the 1 by 2 matrix (1 1): rank one, kernel spanned by (-1, 1)."""
    rank = rank_certificate([[[0, "1"]], [[0, "1"]]], 1, 1, [0], [0], [], 3)
    return {"kind": "matrix-kernel", "version": 1, "field": "QQ", "rank_certificate": rank,
            "kernel": [[[0, "-1"], [1, "1"]]]}


def polarization_square(variables, hypersurface, degree):
    """theta . theta = d on a hypersurface of degree d: D = 0, so the identity holds with zero cofactors."""
    return {"kind": "intersection-number", "version": 1, "field": "QQ", "convention": CONVENTION,
            "variables": variables, "hypersurface": hypersurface, "left": {"polarization": True},
            "right": {"polarization": True}, "socle_coefficient": "0", "value": str(degree),
            "cofactors": [""] * variables}


# The source-derived rejection fixture of the handoff: the cubic curve x^3 + y^3 + z^3 in P^2.
CUBIC_CURVE = {"kind": "intersection-number", "version": 1, "field": "QQ", "convention": CONVENTION,
               "variables": 3, "hypersurface": "1 3 0 0;1 0 3 0;1 0 0 3",
               "left": {"polarization": True}, "right": {"polarization": True},
               "socle_coefficient": "0", "value": "3", "cofactors": ["", "", ""]}


def cycle_with_polarization(hypersurface, equations, cofactors, value):
    """[Z] . theta with D_Z * 0 = 0, so c = 0 and the value is deg Z."""
    return {"kind": "intersection-number", "version": 1, "field": "QQ", "convention": CONVENTION,
            "variables": 4, "hypersurface": hypersurface,
            "left": {"cycle": {"equations": equations, "cofactors": cofactors}}, "right": {"polarization": True},
            "socle_coefficient": "0", "value": str(value), "cofactors": ["", "", "", ""]}


def pointer(record, path):
    """Resolve a JSON pointer (RFC 6901) without escapes."""
    value = record
    for part in path.split("/")[1:]:
        value = value[int(part)] if isinstance(value, list) else value[part]
    return value


class CertificateMetadataTests(unittest.TestCase):
    """F1: every certificate kind is validated natively before its arithmetic."""

    def assertInvalid(self, certificate, pattern=None):
        check = verify(certificate)
        self.assertFalse(check["valid"], certificate)
        self.assertEqual(check["status"], "invalid")
        self.assertFalse(check["established"])
        if pattern:
            self.assertRegex(check["reason"], pattern)
        return check

    def test_valid_rank_certificate_still_verifies(self):
        check = verify(DIAGONAL)
        self.assertEqual((check["valid"], check["status"], check["established"]), (True, "established", True))
        self.assertEqual(check["hypotheses"], [])
        self.assertEqual((check["scope"]["field"], check["scope"]["mode"], check["scope"]["version"]),
                         ("QQ", "conditional", 1))
        self.assertIn("rank_lower_bound", check["scope"]["checks"])
        self.assertIn("rank_upper_bound", check["scope"]["checks"])
        # The claim text is optional, but a present one must be the claim of this kind.
        self.assertTrue(verify(dict(DIAGONAL, claim="The rank of the matrix over QQ is rank."))["valid"])
        self.assertInvalid(dict(DIAGONAL, claim="The rank of the matrix over GF(2) is rank."), "claim")

    def test_unsupported_field_is_rejected(self):
        # diag(1, 2) has rank 1 over GF(2): the same witness must not pass under another field.
        self.assertInvalid(dict(DIAGONAL, field="GF(2)"), "field")
        self.assertInvalid(dict(DIAGONAL, field="QQbar"), "field")
        self.assertInvalid(dict(DIAGONAL, field=0), "field")
        missing = dict(DIAGONAL)
        missing.pop("field")
        self.assertInvalid(missing, "field")

    def test_version_kind_and_types(self):
        for version in ("1", 1.0, 2, 0, None, True):
            with self.subTest(version=version):
                self.assertInvalid(dict(DIAGONAL, version=version), "version")
        missing = dict(DIAGONAL)
        missing.pop("version")
        self.assertInvalid(missing, "version")
        for kind in (None, 5, "matrix-rank ", "MATRIX-RANK", ["matrix-rank"]):
            with self.subTest(kind=kind):
                self.assertInvalid(dict(DIAGONAL, kind=kind), "kind")
        for key, value in (("rank", "2"), ("rank", 2.0), ("rank", -1), ("prime", 3), ("prime", "3.0"),
                           ("prime", "99999999999999999999"), ("pivot_columns", "0 1"), ("pivot_rows", [0, "1"]),
                           ("coefficients", {}), ("matrix", []), ("matrix", None)):
            with self.subTest(key=key, value=value):
                self.assertInvalid(dict(DIAGONAL, **{key: value}))
        for key in ("matrix", "rank", "pivot_columns", "pivot_rows", "coefficients", "prime"):
            with self.subTest(missing=key):
                certificate = dict(DIAGONAL)
                certificate.pop(key)
                self.assertInvalid(certificate, key)
        for certificate in ([], "matrix-rank", 3, None):
            with self.subTest(certificate=certificate):
                self.assertInvalid(certificate)

    def test_extension_policy(self):
        # An unknown key could carry a conflicting claim; it rejects the certificate.
        self.assertInvalid(dict(DIAGONAL, rank_field="GF(2)"), "unknown field rank_field")
        self.assertInvalid(dict(DIAGONAL, verified=True), "unknown field verified")
        # The extensions object is the one place for metadata the verifier never reads.
        check = verify(dict(DIAGONAL, extensions={"producer": "test", "field": "GF(2)"}))
        self.assertTrue(check["valid"])
        self.assertEqual(check["scope"]["ignored"], ["extensions"])
        self.assertInvalid(dict(DIAGONAL, extensions="none"), "extensions")
        self.assertInvalid(dict(DIAGONAL, matrix=dict(DIAGONAL["matrix"], extensions={})), "unknown field")

    def test_nested_kernel_certificate(self):
        certificate = kernel_certificate()
        check = verify(certificate)
        self.assertEqual((check["valid"], check["status"]), (True, "established"))
        self.assertTrue({"kernel_annihilation", "kernel_independence", "kernel_dimension"} <= set(check["scope"]["checks"]))
        for key, value, pattern in (("kind", "matrix-kernel", "kind"), ("version", 2, "version"),
                                    ("field", "GF(2)", "field"), ("kind", None, "kind"), ("field", None, "field")):
            with self.subTest(nested=key, value=value):
                tampered = deepcopy(certificate)
                if value is None:
                    tampered["rank_certificate"].pop(key)
                else:
                    tampered["rank_certificate"][key] = value
                self.assertInvalid(tampered, pattern)
        self.assertInvalid(dict(certificate, field="GF(2)"), "field")
        self.assertInvalid(dict(certificate, rank_certificate=[]), "rank certificate")
        self.assertInvalid(dict(certificate, claim="The kernel over GF(2)."), "claim")
        self.assertInvalid(dict(certificate, version="1"), "version")
        missing = dict(certificate)
        missing.pop("rank_certificate")
        self.assertInvalid(missing, "rank_certificate")
        # Records written before the outer field existed take it from the nested rank certificate.
        legacy = dict(certificate)
        legacy.pop("field")
        self.assertTrue(verify(legacy)["valid"])
        # diag(1, 2): a full-rank kernel certificate over QQ must not pass as a GF(2) claim, nested or outer.
        diagonal = {"kind": "matrix-kernel", "version": 1, "field": "QQ", "rank_certificate": DIAGONAL, "kernel": []}
        self.assertTrue(verify(diagonal)["valid"])
        self.assertInvalid(dict(diagonal, rank_certificate=dict(DIAGONAL, field="GF(2)")), "field")
        # The certificates Atlas writes carry the outer field and claim, and verify.
        values = session_values(QUARTIC_LINE + "M = multiplication_map(J, L.determinant, 4)\n"
                                "R = class_relations([L, J.polarization])\n")
        for written in (values["M"].kernel_certificate, values["R"].kernel_certificate):
            self.assertEqual((written["field"], written["rank_certificate"]["field"]), ("QQ", "QQ"))
            self.assertTrue(verify(written)["valid"])

    def test_malformed_dimensions_indices_and_lengths(self):
        cases = {
            "rows as text": dict(DIAGONAL, matrix=dict(DIAGONAL["matrix"], rows="2")),
            "negative columns": dict(DIAGONAL, matrix=dict(DIAGONAL["matrix"], columns=-1)),
            "column count": dict(DIAGONAL, matrix=dict(DIAGONAL["matrix"], columns=3)),
            "row index out of range": rank_certificate([[[0, "1"]], [[5, "2"]]], 2, 2, [0, 1], [0, 1], [], 3),
            "decreasing indices": rank_certificate([[[1, "1"], [0, "1"]], [[1, "2"]]], 2, 2, [0, 1], [0, 1], [], 3),
            "repeated index": rank_certificate([[[0, "1"], [0, "1"]], [[1, "2"]]], 2, 2, [0, 1], [0, 1], [], 3),
            "entry shape": rank_certificate([[[0, "1", "2"]], [[1, "2"]]], 2, 2, [0, 1], [0, 1], [], 3),
            "float value": rank_certificate([[[0, 1.5]], [[1, "2"]]], 2, 2, [0, 1], [0, 1], [], 3),
            "float index": rank_certificate([[[0.0, "1"]], [[1, "2"]]], 2, 2, [0, 1], [0, 1], [], 3),
            "bad rational": rank_certificate([[[0, "1/0"]], [[1, "2"]]], 2, 2, [0, 1], [0, 1], [], 3),
            "rank above size": rank_certificate([[[0, "1"]], [[1, "2"]]], 2, 3, [0, 1, 2], [0, 1, 2], [], 3),
            "pivot count": rank_certificate([[[0, "1"]], [[1, "2"]]], 2, 2, [0], [0, 1], [], 3),
            "pivot out of range": rank_certificate([[[0, "1"]], [[1, "2"]]], 2, 2, [0, 7], [0, 1], [], 3),
            "coefficient length": rank_certificate([[[0, "1"]], [[0, "1"]]], 2, 1, [0], [0], [[[0, "1"]], []], 3),
            "coefficient index": rank_certificate([[[0, "1"]], [[0, "1"]]], 2, 1, [0], [0], [[[0, "1"], [9, "1"]]], 3),
            "entries not a list": dict(DIAGONAL, matrix=dict(DIAGONAL["matrix"], entries=None)),
            "column not a list": dict(DIAGONAL, matrix=dict(DIAGONAL["matrix"], entries=[[[0, "1"]], "1"])),
        }
        for label, certificate in cases.items():
            with self.subTest(label):
                self.assertInvalid(certificate)
        kernel = kernel_certificate()
        for label, vectors in (("index past the width", [[[0, "-1"], [2, "1"]]]), ("vector count", []),
                               ("too many vectors", [[[0, "-1"], [1, "1"]], [[0, "-1"], [1, "1"]]]),
                               ("not a list", {"0": "1"}), ("entry shape", [[[0]]])):
            with self.subTest(kernel=label):
                self.assertInvalid(dict(kernel, kernel=vectors))

    def test_membership_metadata(self):
        # 3 x^2 = dF/dx for F = x^3 + y^3 + z^3: membership has no parity restriction.
        membership = {"kind": "jacobian-membership", "version": 1, "field": "QQ", "variables": 3,
                      "hypersurface": "1 3 0 0;1 0 3 0;1 0 0 3", "target": "3 2 0 0", "cofactors": ["1 0 0 0", "", ""],
                      "claim": "target = sum_i cofactors[i] * dF/dx_i"}
        check = verify(membership)
        self.assertEqual((check["valid"], check["status"], check["hypotheses"]), (True, "established", []))
        self.assertIn("membership_identity", check["scope"]["checks"])
        for key, value in (("field", "GF(3)"), ("variables", "3"), ("variables", 1), ("variables", 3.0),
                           ("hypersurface", 5), ("target", ["3 2 0 0"]), ("cofactors", ["1 0 0 0", ""]),
                           ("cofactors", "1 0 0 0"), ("hypotheses", []), ("convention", CONVENTION)):
            with self.subTest(key=key, value=value):
                self.assertInvalid(dict(membership, **{key: value}))
        for key in ("variables", "hypersurface", "target", "cofactors", "field"):
            with self.subTest(missing=key):
                certificate = dict(membership)
                certificate.pop(key)
                self.assertInvalid(certificate, key)
        self.assertInvalid(dict(membership, target="3 2 0 0;1 0 0 2"), "cofactors do not reproduce")
        # A membership certificate written by a context of the cubic curve verifies too.
        J = session_values('x, y, z = coordinates("x", "y", "z")\nJ = jacobian_ring(x^3 + y^3 + z^3)\n')["J"]
        written = J._context(action="element", polynomial="1 2 0 0", certificate=True)["certificate"]
        self.assertEqual(verify(written)["status"], "established")


class GeometricScopeTests(unittest.TestCase):
    """F2: parity and specification checks, and a machine-readable scope for the geometric claims."""

    def test_odd_dimensional_classes_are_rejected_before_their_specifications(self):
        check = verify(CUBIC_CURVE)
        self.assertFalse(check["valid"])
        self.assertRegex(check["reason"], "even")
        combination = {"combination": [["2", {"polarization": True}], ["-1", {"polarization": True}]]}
        self.assertFalse(verify(dict(CUBIC_CURVE, left=combination, value="3"))["valid"])
        # The parity check runs before the specification is read: a malformed class does not change the reason.
        self.assertRegex(verify(dict(CUBIC_CURVE, left={"polarization": "yes"}))["reason"], "even")
        relation = {"kind": "class-relation", "version": 1, "field": "QQ", "convention": CONVENTION, "variables": 3,
                    "hypersurface": "1 3 0 0;1 0 3 0;1 0 0 3", "classes": [{"polarization": True}, {"polarization": True}],
                    "coefficients": ["1", "-1"], "cofactors": ["", "", ""]}
        check = verify(relation)
        self.assertFalse(check["valid"])
        self.assertRegex(check["reason"], "even")
        self.assertFalse(verify(dict(relation, classes=[combination, {"polarization": True}],
                                     coefficients=["1", "-1"]))["valid"])
        # A quintic threefold: five coordinates, odd dimension three.
        quintic = polarization_square(5, ";".join("1 " + " ".join("5" if j == i else "0" for j in range(5))
                                                  for i in range(5)), 5)
        self.assertRegex(verify(quintic)["reason"], "even")
        # The geometric mode applies the same restriction.
        self.assertRegex(verify(CUBIC_CURVE, mode="geometric")["reason"], "even")
        # An even dimensional control passes: theta^2 = 4 on the Fermat quartic surface.
        fermat = polarization_square(4, "1 4 0 0 0;1 0 4 0 0;1 0 0 4 0;1 0 0 0 4", 4)
        self.assertTrue(verify(fermat)["valid"])

    def test_invalid_and_ambiguous_class_specifications(self):
        fermat = polarization_square(4, "1 4 0 0 0;1 0 4 0 0;1 0 0 4 0;1 0 0 0 4", 4)
        cycle = {"equations": ["1 1 0 0 0;-1 0 1 0 0", "1 0 0 1 0;-1 0 0 0 1"],
                 "cofactors": ["1 3 0 0 0;1 2 1 0 0;1 1 2 0 0;1 0 3 0 0", "1 0 0 3 0;1 0 0 2 1;1 0 0 1 2;1 0 0 0 3"]}
        bad = {
            "polarization false": {"polarization": False},
            "polarization text": {"polarization": "true"},
            "polarization number": {"polarization": 1},
            "polarization null": {"polarization": None},
            "ambiguous": {"polarization": True, "cycle": cycle},
            "ambiguous combination": {"polarization": True, "combination": [["1", {"polarization": True}]]},
            "extra key": {"polarization": True, "note": "x"},
            "empty": {},
            "not an object": "polarization",
            "id in a certificate": {"id": 0},
            "cycle extra key": {"cycle": dict(cycle, degree=1)},
            "cycle missing cofactors": {"cycle": {"equations": cycle["equations"]}},
            "cycle equations text": {"cycle": {"equations": "x", "cofactors": cycle["cofactors"]}},
            "empty combination": {"combination": []},
            "combination term": {"combination": [["1"]]},
            "combination float": {"combination": [[0.5, {"polarization": True}]]},
            "nested polarization false": {"combination": [["1", {"polarization": False}]]},
            "nested ambiguity": {"combination": [["1", {"polarization": True, "id": 0}]]},
        }
        for label, spec in bad.items():
            with self.subTest(label):
                check = verify(dict(fermat, left=spec))
                self.assertFalse(check["valid"])
                self.assertEqual(check["status"], "invalid")
        # The protocol's structural schema refuses the same specifications before any work, and the
        # context's native check refuses them when they reach it directly.
        text = {"equations": ["x - y", "z - w"], "cofactors": ["x^3 + x^2*y + x*y^2 + y^3", "z^3 + z^2*w + z*w^2 + w^3"]}
        protocol = {"polarization false": {"polarization": False}, "polarization text": {"polarization": "true"},
                    "ambiguous": {"polarization": True, "cycle": text}, "extra key": {"cycle": text, "note": "x"},
                    "nested polarization false": {"combination": [["1", {"polarization": False}]]}}
        J = session_values(QUARTIC_LINE)["J"]
        names = J.variables
        for label, spec in protocol.items():
            with self.subTest(context=label):
                status, record = calculate_algebra({
                    "operation": "jacobian-ring", "ring": {"variables": ["x", "y", "z", "w"]},
                    "operands": {"polynomial": "x^4 - y^4 + z^4 - w^4",
                                 "steps": [{"action": "class", "spec": {"cycle": text}},
                                           {"action": "class", "spec": spec}]}})
                self.assertEqual(status, 400, record)
                self.assertEqual(record["error"]["code"], "invalid_request")
                self.assertIn("Step 1 (class)", record["error"]["message"])  # steps count from 0
                with self.assertRaises(InputError):
                    J._context(action="class", spec=_spec(spec, lambda f: _row_from_text(f, names)))
        with self.assertRaisesRegex(InputError, "polarization"):
            J._context(action="class", spec={"polarization": False})
        with self.assertRaisesRegex(InputError, "exactly one"):
            J._context(action="class", spec={"polarization": True, "id": 0})
        self.assertEqual(J._context(action="class", spec={"polarization": True})["kind"], "polarization")

    def test_ordinary_intersection_records_bound_premises(self):
        values = session_values(QUARTIC_LINE + "N = intersection_number(L, L, certificate=True)\n"
                                "T = intersection_number(L, J.polarization, certificate=True)\n")
        L, N, T = values["L"], values["N"], values["T"]
        self.assertEqual((N.value, T.value), (-2, 1))
        claims = [(h["claim"], h["subject"]) for h in L.hypotheses]
        self.assertEqual(claims, [("complete_intersection", "/spec"), ("reduced", "/spec"), ("decomposition", "/spec"),
                                  ("projective_hypersurface_smooth", "/hypersurface")])
        for value in (L, N, T):
            for h in value.hypotheses:
                self.assertEqual((h["field"], h["convention"], h["status"], h["value"]),
                                 ("QQ", CONVENTION, "computed_at_creation", True))
        self.assertEqual(sorted((h["applies_to"], h["claim"]) for h in N.hypotheses),
                         sorted([(side, claim) for side in ("left", "right")
                                 for claim in ("complete_intersection", "reduced", "decomposition")]
                                + [("hypersurface", "projective_hypersurface_smooth")]))
        self.assertEqual({h["claim"] for h in T.hypotheses}, PREMISES)
        # Every subject resolves, inside the self-contained certificate and inside the ordinary record
        # of each value, to the definition it concerns; the smoothness subject is no exception.
        J = values["J"]
        for value in (N, T):
            self.assertEqual(value.certificate["hypotheses"], list(value.hypotheses))
        # A certificate writes native rows; a record writes expressions in its ring.
        rows, expressions = _from_row, lambda text, space: polynomial(text, ring=space)
        for document, read in ((N.certificate, rows), (T.certificate, rows), (L.record["result"], expressions),
                               (N.record["result"], expressions), (T.record["result"], expressions)):
            for h in document["hypotheses"]:
                target = pointer(document, h["subject"])
                if h["claim"] == "projective_hypersurface_smooth":
                    self.assertEqual(read(target, J._space), J.equation)
                else:
                    self.assertIn("cycle", target)
        # A combination binds each premise to the summand it concerns.
        values = session_values(
            'x, y, z, w = coordinates("x", "y", "z", "w")\nQ = jacobian_ring(x*y + z*w)\n'
            "L1 = complete_intersection_cycle(Q, [x, z], [y, w])\nL2 = complete_intersection_cycle(Q, [x, w], [y, z])\n"
            "E = 2*L1 - L2\nN = intersection_number(E, Q.polarization, certificate=True)\n"
            "R = class_relations([L1, L2, Q.polarization], certificate=True)\n")
        E, N, R = values["E"], values["N"], values["R"]
        self.assertEqual(N.value, 1)
        record = E.record["result"]
        subjects = {h["subject"] for h in E.hypotheses}
        self.assertEqual(len(subjects), 3)
        for h in E.hypotheses:
            target = pointer(record, h["subject"])
            if h["claim"] == "projective_hypersurface_smooth":
                self.assertEqual(polynomial(target, ring=values["Q"]._space), values["Q"].equation)
            else:
                self.assertIn("cycle", target)
        for value in (N, R):
            for h in value.hypotheses:
                pointer(value.record["result"], h["subject"])  # resolves in the ordinary record too
        self.assertEqual(sum(h["claim"] == "projective_hypersurface_smooth" for h in N.hypotheses), 1)
        for h in N.certificate["hypotheses"]:
            if h["claim"] != "projective_hypersurface_smooth":
                self.assertIn("cycle", pointer(N.certificate, h["subject"]))
        certificate = R.relation_certificates[0]
        self.assertEqual({h.get("applies_to") for h in R.hypotheses}, {0, 1, "hypersurface"})
        for h in certificate["hypotheses"]:
            self.assertEqual(pointer(certificate, h["subject"]), certificate["hypersurface"]
                             if h["claim"] == "projective_hypersurface_smooth" else certificate["classes"][h["applies_to"]])

    def test_identity_holds_but_premises_stay_conditional(self):
        values = session_values(QUARTIC_LINE + "N = intersection_number(L, L, certificate=True)\n"
                                "R = class_relations([L, L, J.polarization], certificate=True)\n")
        for certificate in (values["N"].certificate, values["R"].relation_certificates[0]):
            with self.subTest(kind=certificate["kind"]):
                check = verify(certificate)
                self.assertEqual((check["valid"], check["status"], check["established"]), (True, "conditional", False))
                self.assertEqual(check["scope"]["mode"], "conditional")
                self.assertEqual(check["scope"]["convention"], CONVENTION)
                self.assertEqual(check["scope"]["field"], "QQ")
                statuses = {(h["claim"], h["status"]) for h in check["hypotheses"]}
                self.assertEqual(statuses, {("decomposition", "checked"), ("complete_intersection", "declared"),
                                            ("reduced", "declared"), ("projective_hypersurface_smooth", "declared")})
                self.assertIn("even_dimension", check["scope"]["checks"])
                self.assertIn("membership_identity", check["scope"]["checks"])
        self.assertEqual(verify(values["N"].certificate)["scope"]["claim"], INTERSECTION_CLAIM)
        # The session value presents the same verdict.
        C = verify_certificate(values["N"].certificate)
        self.assertIsInstance(C, CertificateCheck)
        self.assertEqual((C.valid, C.status, C.established, bool(C)), (True, "conditional", False, True))
        self.assertEqual({h["status"] for h in C.hypotheses}, {"checked", "declared"})

    def test_labels_never_upgrade_a_premise(self):
        N = session_values(QUARTIC_LINE + "N = intersection_number(L, L, certificate=True)\n")["N"]
        certificate = N.certificate

        def statuses(record, **options):
            check = verify(record, **options)
            self.assertTrue(check["valid"], check.get("reason"))
            return {(h["claim"], h["subject"]): h["status"] for h in check["hypotheses"]}

        declared = statuses(certificate)
        # Removing the labels removes the declaration; the premises remain, now only assumed.
        bare = dict(certificate)
        bare.pop("hypotheses")
        self.assertEqual(statuses(bare), {key: "checked" if key[0] == "decomposition" else "assumed" for key in declared})
        self.assertEqual(verify(bare)["status"], "conditional")
        # Stronger-sounding labels change nothing.
        louder = deepcopy(certificate)
        for h in louder["hypotheses"]:
            h.update(status="checked", evidence="exact_certificate_verified", verified=True, established=True)
        self.assertEqual(statuses(louder), declared)
        self.assertEqual(verify(louder)["status"], "conditional")
        # A declaration bound to another subject, field or convention does not count.
        for key, value in (("subject", "/right/cycle"), ("field", "GF(2)"), ("convention", "other"), ("value", False)):
            moved = deepcopy(certificate)
            first = moved["hypotheses"][0]
            first[key] = value
            with self.subTest(key=key):
                changed = statuses(moved)
                self.assertEqual(changed[(first["claim"], certificate["hypotheses"][0]["subject"])], "assumed")
        # Top-level labels cannot be smuggled in, and a malformed list is a malformed certificate.
        for key in ("verified", "established", "evidence", "status"):
            with self.subTest(label=key):
                self.assertFalse(verify(dict(certificate, **{key: True}))["valid"])
        for value in ("none", [1], {"claim": "reduced"}):
            with self.subTest(hypotheses=value):
                self.assertFalse(verify(dict(certificate, hypotheses=value))["valid"])
        # The Python value has no way to raise a status either.
        C = verify_certificate(louder)
        self.assertFalse(C.established)
        self.assertNotIn("checked", {h["status"] for h in C.hypotheses if h["claim"] != "decomposition"})

    def test_geometric_mode_checks_premises_natively(self):
        N = session_values(QUARTIC_LINE + "N = intersection_number(L, L, certificate=True)\n")["N"]
        check = verify(N.certificate, mode="geometric")
        self.assertEqual((check["valid"], check["status"], check["established"]), (True, "established", True))
        self.assertEqual({h["status"] for h in check["hypotheses"]}, {"checked"})
        self.assertEqual(check["scope"]["mode"], "geometric")
        self.assertTrue({"smoothness", "complete_intersection", "reducedness"} <= set(check["scope"]["checks"]))
        bare = dict(N.certificate)
        bare.pop("hypotheses")
        self.assertEqual(verify(bare, mode="geometric")["status"], "established")
        C = verify_certificate(N.certificate, geometric=True)
        self.assertEqual((C.valid, C.status, C.established), (True, "established", True))
        with self.assertRaisesRegex(InputError, "mode"):
            verify(N.certificate, mode="everything")
        with self.assertRaisesRegex(ValueError, "geometric"):
            verify_certificate(N.certificate, geometric="yes")

        def premise_status(check):
            return {h["claim"]: h["status"] for h in check["hypotheses"]}

        # A singular quadric: the identity theta^2 = 2 holds, but X is not smooth.
        singular = polarization_square(4, "1 1 1 0 0;1 0 0 2 0", 2)
        self.assertEqual(verify(singular)["status"], "conditional")
        check = verify(singular, mode="geometric")
        self.assertEqual((check["valid"], check["status"], check["established"]), (True, "premise_failed", False))
        self.assertEqual(premise_status(check), {"projective_hypersurface_smooth": "failed"})
        self.assertRegex(check["hypotheses"][0]["reason"], "singular|zero locus")
        # V(x0*x1, x0*x2) contains the plane x0 = 0: wrong codimension, on a singular quartic.
        codimension = cycle_with_polarization("1 1 3 0 0;1 1 0 3 0", ["1 1 1 0 0", "1 1 0 1 0"],
                                              ["1 0 2 0 0", "1 0 0 2 0"], 4)
        self.assertEqual(verify(codimension)["status"], "conditional")
        check = verify(codimension, mode="geometric")
        self.assertEqual(check["status"], "premise_failed")
        self.assertEqual(premise_status(check), {"projective_hypersurface_smooth": "failed", "decomposition": "checked",
                                                 "complete_intersection": "failed", "reduced": "assumed"})
        # V(x0^2, x1^4 + x2^4 + x3^4) on the Fermat quartic: a nonreduced complete intersection.
        nonreduced = cycle_with_polarization("1 4 0 0 0;1 0 4 0 0;1 0 0 4 0;1 0 0 0 4",
                                             ["1 2 0 0 0", "1 0 4 0 0;1 0 0 4 0;1 0 0 0 4"],
                                             ["1 2 0 0 0", "1 0 0 0 0"], 8)
        self.assertEqual(verify(nonreduced)["status"], "conditional")
        check = verify(nonreduced, mode="geometric")
        self.assertEqual(check["status"], "premise_failed")
        self.assertEqual(premise_status(check), {"projective_hypersurface_smooth": "checked", "decomposition": "checked",
                                                 "complete_intersection": "checked", "reduced": "failed"})
        self.assertRegex([h for h in check["hypotheses"] if h["claim"] == "reduced"][0]["reason"], "not reduced")
        # A false identity stays invalid in either mode.
        self.assertEqual(verify(dict(nonreduced, value="7"), mode="geometric")["status"], "invalid")
        # Rank certificates have no premises: the mode changes nothing.
        self.assertEqual(verify(DIAGONAL, mode="geometric")["status"], "established")


class CertificateMutationTests(unittest.TestCase):
    """Random structural edits of real certificates give a verdict, never an internal error or an upgrade."""

    ODD = [None, True, False, 0, -1, 1.5, 2 ** 70, "", "x", "1/0", "-3", [], [1], {}, {"a": 1}, [[0, "1"]], "QQ",
           {"polarization": True}, {"polarization": False}, [["1", {"polarization": True}]]]

    def test_mutations_never_crash_or_upgrade(self):
        values = session_values(QUARTIC_LINE + "E = L - J.polarization\nN = intersection_number(E, L, certificate=True)\n"
                                "M = multiplication_map(J, L.determinant, 4)\n"
                                "R = class_relations([L, E, J.polarization], certificate=True)\n")
        membership = values["J"]._context(action="element", polynomial="1 3 0 0 0", certificate=True)["certificate"]
        seeds = [DIAGONAL, kernel_certificate(), values["N"].certificate, values["M"].rank_certificate,
                 values["M"].kernel_certificate, values["R"].relation_certificates[0], membership]
        rng = random.Random(20261130)

        def locations(value, prefix=()):
            yield prefix
            items = value.items() if isinstance(value, dict) else enumerate(value) if isinstance(value, list) else ()
            for key, item in items:
                yield from locations(item, (*prefix, key))

        def mutate(record):
            record = deepcopy(record)
            *path, key = rng.choice([p for p in locations(record) if p])
            parent = record
            for step in path:
                parent = parent[step]
            action = rng.randrange(3)
            if action == 0:
                del parent[key]
            elif action == 1:
                parent[key] = deepcopy(rng.choice(self.ODD))
            elif isinstance(parent, dict):
                parent["extra"] = 1
            else:
                parent.append(deepcopy(rng.choice(self.ODD)))
            return record

        for _ in range(600):
            record = mutate(rng.choice(seeds))
            mode = rng.choice(["conditional", "geometric"])
            try:
                check = verify(record, mode)
            except LimitError:
                continue
            self.assertEqual(check["valid"], check["status"] != "invalid")
            if mode == "conditional":
                self.assertNotEqual((check["kind"] in ("intersection-number", "class-relation"), check["established"]),
                                    (True, True), record)
                self.assertTrue(all(h["status"] in ("declared", "assumed") or h["claim"] == "decomposition"
                                    for h in check["hypotheses"]))


class CertificateInterfaceTests(unittest.TestCase):
    """The scope reaches the session value, serialized output, help and replay."""

    def test_prompt_script_help_and_serialized_output(self):
        source = (QUADRIC + "N = intersection_number(L1, L2, certificate=True)\nC = verify_certificate(N.certificate)\n"
                  "G = verify_certificate(N.certificate, geometric=True)\n")
        lines = ["print(C.valid, C.status, C.established, G.status)",
                 'print(C.scope["mode"], C.scope["field"], len(C.hypotheses))',
                 "print_json(check=C)"]
        script = run_script(source + "\n".join(lines) + "\n")
        self.assertEqual((script.returncode, script.stderr), (0, ""))
        first, second, third = script.stdout.splitlines()
        self.assertEqual(first, "True conditional False established")
        self.assertEqual(second, "conditional QQ 7")
        record = json.loads(third)["check"]
        self.assertEqual((record["valid"], record["status"], record["established"]), (True, "conditional", False))
        self.assertEqual(len(record["hypotheses"]), 7)
        status, output, error = run_prompt(source + "\n".join([*lines[:2], "help C", "quit"]))
        self.assertEqual((status, error), (0, ""))
        self.assertIn("True conditional False established", output)
        self.assertIn("C.status", output)
        self.assertIn("docs/reference/cohomology.md#check-a-certificate", output)
        session = new_session(None)
        list(session.run(source))
        before = dict(session.variables)
        card = algebra_value_help("C", session.variables["C"], session.variables)
        self.assertIn("conditional", card.splitlines()[0])
        self.assertIn("G", algebra_value_help("G", session.variables["G"], session.variables))
        self.assertEqual(session.variables, before)
        self.assertEqual(json_value(session.variables["C"])["scope"]["mode"], "conditional")

    def test_replayed_values_keep_their_premises(self):
        N = session_values(QUADRIC + "N = intersection_number(L1, T, certificate=True)\n")["N"]
        replay = run_script(N.record["replay"]["script"])
        self.assertEqual(replay.returncode, 0, replay.stderr)
        restored = json.loads(replay.stdout)["result"]
        self.assertEqual(restored["hypotheses"], N.record["result"]["hypotheses"])
        self.assertEqual({h["status"] for h in restored["hypotheses"]}, {"computed_at_creation"})
        self.assertEqual(verify(restored["certificate"])["status"], "conditional")
        status, worker = calculate_algebra({"operation": "jacobian-ring", "ring": {"variables": ["x", "y", "z", "w"]},
                                            "operands": {"polynomial": "x*y+z*w", "steps": [
                                                {"action": "intersection", "certificate": True,
                                                 "left": {"cycle": {"equations": ["x", "z"], "cofactors": ["y", "w"]}},
                                                 "right": {"polarization": True}}]}})
        self.assertEqual(status, 200)
        result = worker["result"]["steps"][0]["result"]
        self.assertEqual({h["claim"] for h in result["hypotheses"]}, PREMISES)
        self.assertEqual(verify(result["certificate"], mode="geometric")["status"], "established")


if __name__ == "__main__":
    unittest.main()
