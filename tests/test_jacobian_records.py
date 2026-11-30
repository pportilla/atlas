"""Premise subjects of exported class, intersection and relation records resolve to their exact inputs (R4).

A premise names its subject with a JSON pointer (RFC 6901). The pointer resolves
against the object that lists the premise: a value's result, a step's result or
a certificate. Each such root holds the definitions the pointers name: the
hypersurface, the class specifications, the field, the number and order of the
coordinates and the convention. Every definition read back from a record is
compared with the polynomials the classes were built from by native equality
in a ring with the record's ordered coordinates, never as text. The expected
specifications below are written out independently of Atlas.
"""
from fractions import Fraction
import json
import unittest

from engine.algebra import calculate_algebra
from engine.jacobian_ring import _from_row, verify
from engine.session import new_session
from engine.session_algebra import algebra_request, polynomial
from engine.session_help import algebra_value_help
from engine.session_polynomial import Polynomial, _CoordinateSpace
from tests.cli_support import run_prompt, run_script
from tests.test_jacobian_operators import script_request, shell_replayed, without_timing

CONVENTION = "villaflor-ci-v1"
BASIS_ORDER = "grevlex-standard-monomials-decreasing"
SMOOTH = "projective_hypersurface_smooth"
CYCLE_PREMISES = ("complete_intersection", "reduced", "decomposition")
NAMES = ["x", "y", "z", "w"]
POLARIZATION = {"polarization": True}


def cycle(equations, cofactors):
    return {"cycle": {"equations": list(equations), "cofactors": list(cofactors)}}


def combination(*terms):
    return {"combination": [[Fraction(c), spec] for c, spec in terms]}


def quadric(x, y, z, w):
    """F = x*y + z*w with its two rulings, the classes the session below builds."""
    L1, L2 = cycle([x, z], [y, w]), cycle([x, w], [y, z])
    E = combination((1, combination((2, L1))), (-1, L2))   # 2*L1 - L2
    G = combination((3, combination((1, E), (-1, POLARIZATION))))   # (E - T)*3
    return x*y + z*w, {
        "L1": {"spec": L1}, "L2": {"spec": L2}, "T": {"spec": POLARIZATION}, "E": {"spec": E}, "G": {"spec": G},
        "N": {"left": L1, "right": L2}, "Nc": {"left": L1, "right": L2},
        "NE": {"left": E, "right": POLARIZATION}, "NEc": {"left": E, "right": POLARIZATION},
        "R": {"classes": [L1, E, POLARIZATION]}, "Rc": {"classes": [L1, E, POLARIZATION]},
        "RG": {"classes": [G, L2]}}


def quartic(x, y, z, w):
    """F = x^4 - y^4 + z^4 - w^4 with the line V(x - y, z - w)."""
    K = cycle([x - y, z - w], [x**3 + x**2*y + x*y**2 + y**3, z**3 + z**2*w + z*w**2 + w**3])
    return x**4 - y**4 + z**4 - w**4, {"K": {"spec": K}, "NK": {"left": K, "right": K},
                                       "RK": {"classes": [K, POLARIZATION]}}


QUADRIC = ('x, y, z, w = coordinates("x", "y", "z", "w")\n'
           "Q = jacobian_ring(x*y + z*w)\n"
           "L1 = complete_intersection_cycle(Q, [x, z], [y, w])\n"
           "L2 = complete_intersection_cycle(Q, [x, w], [y, z])\n"
           "T = Q.polarization\n"
           "E = 2*L1 - L2\n"
           "G = (E - T)*3\n"
           "N = intersection_number(L1, L2)\n"
           "Nc = intersection_number(L1, L2, certificate=True)\n"
           "NE = intersection_number(E, T)\n"
           "NEc = intersection_number(E, T, certificate=True)\n"
           "R = class_relations([L1, E, T])\n"
           "Rc = class_relations([L1, E, T], certificate=True)\n"
           "RG = class_relations([G, L2], certificate=True)\n")
# An independent ring with the same coordinate names and another hypersurface.
QUARTIC = ('x, y, z, w = coordinates("x", "y", "z", "w", fresh=True)\n'
           "J = jacobian_ring(x^4 - y^4 + z^4 - w^4)\n"
           "K = complete_intersection_cycle(J, [x - y, z - w], "
           "[x^3 + x^2*y + x*y^2 + y^3, z^3 + z^2*w + z*w^2 + w^3])\n"
           "NK = intersection_number(K, K, certificate=True)\n"
           "RK = class_relations([K, J.polarization])\n")


def session_values(source):
    session = new_session(None)
    list(session.run(source))
    return session.variables


def pointer(document, path):
    """Resolve a JSON pointer (RFC 6901); a pointer that does not resolve raises LookupError."""
    if path == "":
        return document
    if not path.startswith("/"):
        raise LookupError(f"{path!r} is not a JSON pointer.")
    value = document
    for token in path[1:].split("/"):
        token = token.replace("~1", "/").replace("~0", "~")
        if isinstance(value, list):
            if not (token == "0" or (token.isdigit() and token[0] != "0")) or int(token) >= len(value):
                raise LookupError(f"{path!r} has no element {token!r}.")
            value = value[int(token)]
        elif isinstance(value, dict) and token in value:
            value = value[token]
        else:
            raise LookupError(f"{path!r} has no member {token!r}.")
    return value


def cycle_paths(spec, path):
    """The pointers of the cycles inside a specification, in the order the premises list them."""
    if "cycle" in spec:
        return [path]
    if "combination" in spec:
        return [p for k, (_, part) in enumerate(spec["combination"])
                for p in cycle_paths(part, f"{path}/combination/{k}/1")]
    return []


def expected_premises(operands):
    """(claim, subject, applies_to) of every premise of a record with these operands, in order."""
    if "spec" in operands:
        places = [("/spec", operands["spec"], None)]
    elif "left" in operands:
        places = [("/left", operands["left"], "left"), ("/right", operands["right"], "right")]
    else:
        places = [(f"/classes/{j}", spec, j) for j, spec in enumerate(operands["classes"])]
    premises = [(claim, subject, applies_to) for path, spec, applies_to in places
                for subject in cycle_paths(spec, path) for claim in CYCLE_PREMISES]
    return premises + [(SMOOTH, "/hypersurface", None if "spec" in operands else "hypersurface")]


class RecordCheck:
    """Assertions on a record root, with the hypersurface and operands built in a ring of its coordinates."""

    def __init__(self, test, space, build, name):
        self.test, self.space = test, space
        self.hypersurface, operands = build(*space.coordinates)
        self.operands = operands[name]

    def polynomial(self, written, rows):
        value = _from_row(written, self.space) if rows else polynomial(written, ring=self.space)
        self.test.assertIsInstance(value, Polynomial)
        self.test.assertIs(value.parent, self.space)
        return value

    def same(self, written, expected, rows):
        """Native equality of a written polynomial and an expected one, in this ring."""
        self.test.assertIs(expected.parent, self.space)
        self.test.assertEqual(self.polynomial(written, rows), expected)

    def spec(self, written, expected, rows):
        if "cycle" in expected:
            self.test.assertEqual(set(written), {"cycle"})
            self.test.assertEqual(set(written["cycle"]), {"equations", "cofactors"})
            for key in ("equations", "cofactors"):
                self.test.assertEqual(len(written["cycle"][key]), len(expected["cycle"][key]))
                for f, g in zip(written["cycle"][key], expected["cycle"][key]):
                    self.same(f, g, rows)
        elif "combination" in expected:
            self.test.assertEqual(set(written), {"combination"})
            self.test.assertEqual(len(written["combination"]), len(expected["combination"]))
            for (c, part), (e, expected_part) in zip(written["combination"], expected["combination"]):
                self.test.assertEqual(Fraction(c), e)
                self.spec(part, expected_part, rows)
        else:
            self.test.assertEqual(written, POLARIZATION)

    def definitions(self, root, rows):
        """The definitions at a root equal the inputs; every premise subject resolves to the definition it concerns."""
        self.test.assertEqual((root["field"], root["variables"], root["convention"]), ("QQ", len(NAMES), CONVENTION))
        self.same(root["hypersurface"], self.hypersurface, rows)
        for key, expected in self.operands.items():
            if key == "classes":
                self.test.assertEqual(len(root["classes"]), len(expected))
                for written, spec in zip(root["classes"], expected):
                    self.spec(written, spec, rows)
            else:
                self.spec(root[key], expected, rows)
        premises = root["hypotheses"]
        self.test.assertEqual([(h["claim"], h["subject"], h.get("applies_to")) for h in premises],
                              expected_premises(self.operands))
        for h in premises:
            target = pointer(root, h["subject"])
            if h["claim"] == SMOOTH:
                self.same(target, self.hypersurface, rows)
            else:
                self.spec(target, pointer(self.operands, h["subject"]), rows)
        return premises

    def record(self, root):
        """An exported record: expressions in the coordinates of its ring, premises as computed at creation."""
        self.test.assertEqual(root["ring"], {"field": "QQ", "variables": list(self.space.names), "order": "grevlex"})
        if "spec" in self.operands or "classes" in self.operands:
            self.test.assertEqual(root["basis_order"], BASIS_ORDER)
        for h in self.definitions(root, rows=False):
            # Resolving a subject identifies a premise; it does not verify it.
            self.test.assertEqual((h["field"], h["convention"], h["status"], h["value"]),
                                  ("QQ", CONVENTION, "computed_at_creation", True))
        if "left" in self.operands:
            self.test.assertEqual(root["evidence"],
                                  "exact_certificate_verified" if "certificate" in root else "exact_computation")
        certificates = [root["certificate"]] if "certificate" in root else root.get("relation_certificates", [])
        for certificate in certificates:
            self.certificate(certificate, root)
        # A record is not a certificate: the verifier does not read its definitions as a claim.
        self.test.assertFalse(verify(root)["valid"])

    def certificate(self, certificate, root):
        """A certificate binds the same premises to the same definitions, written as native rows."""
        self.test.assertEqual(certificate["hypotheses"], root["hypotheses"])
        self.definitions(certificate, rows=True)
        check = verify(certificate)
        self.test.assertEqual((check["valid"], check["status"]), (True, "conditional"))
        # The verifier derives the premises from the certificate itself, at the same subjects.
        self.test.assertEqual([(h["claim"], h["subject"], h["applies_to"]) for h in check["hypotheses"]],
                              [(h["claim"], h["subject"], h["applies_to"]) for h in root["hypotheses"]])
        self.test.assertEqual({h["status"] for h in check["hypotheses"] if h["claim"] != "decomposition"},
                              {"declared"})


class OrdinaryRecordTests(unittest.TestCase):
    """Class, polarization, nested combination, intersection and relation records, with and without certificates."""

    @classmethod
    def setUpClass(cls):
        cls.values = session_values(QUADRIC)
        cls.space = cls.values["Q"]._space

    def check(self, root, name, space=None, build=quadric):
        RecordCheck(self, space or self.space, build, name).record(root)

    def test_every_premise_subject_resolves(self):
        for name in quadric(*self.space.coordinates)[1]:
            with self.subTest(name=name):
                value = self.values[name]
                self.assertIs(value.jacobian_ring._space, self.space)
                self.check(value.record["result"], name)
        # The nested path of the deepest cycle survives the conversion of rows to expressions.
        G = self.values["G"].record["result"]
        self.assertEqual(G["hypotheses"][0]["subject"], "/spec/combination/0/1/combination/0/1/combination/0/1"
                                                         "/combination/0/1")
        self.assertEqual(pointer(G, G["hypotheses"][0]["subject"]), {"cycle": {"equations": ["x", "z"],
                                                                                "cofactors": ["y", "w"]}})
        # The polarization has only the smoothness premise, at a hypersurface its record now holds.
        T = self.values["T"].record["result"]
        self.assertEqual([h["subject"] for h in T["hypotheses"]], ["/hypersurface"])
        self.assertEqual(polynomial(pointer(T, "/hypersurface"), ring=self.space), self.values["Q"].equation)

    def test_certified_and_ordinary_exports_agree(self):
        keys = ("field", "variables", "hypersurface", "convention", "left", "right", "classes", "hypotheses", "ring",
                "basis_order", "rank", "relations", "kernel_certificate", "value", "socle_coefficient")
        for plain, certified in (("N", "Nc"), ("NE", "NEc"), ("R", "Rc")):
            with self.subTest(plain=plain):
                a, b = self.values[plain].record["result"], self.values[certified].record["result"]
                self.assertEqual({k: a.get(k) for k in keys}, {k: b.get(k) for k in keys})
                self.assertNotIn("certificate", a)
                self.assertNotIn("relation_certificates", a)
        self.assertEqual((self.values["N"].evidence, self.values["Nc"].evidence),
                         ("exact_computation", "exact_certificate_verified"))
        # A class record and the intersections and relations built from it write the same definition.
        L1, E = self.values["L1"].record["result"], self.values["E"].record["result"]
        self.assertEqual(self.values["N"].record["result"]["left"], L1["spec"])
        self.assertEqual(self.values["NE"].record["result"]["left"], E["spec"])
        self.assertEqual(self.values["R"].record["result"]["classes"][1], E["spec"])

    def test_saved_and_replayed_records(self):
        for name in quadric(*self.space.coordinates)[1]:
            with self.subTest(name=name):
                record = self.values[name].record
                saved = json.loads(json.dumps(record))
                self.check(saved["result"], name)
                # A replay in this process rebuilds the value in a fresh ring of the same ordered coordinates.
                restored = algebra_request(script_request(saved))
                fresh = restored.jacobian_ring._space
                self.assertIsNot(fresh, self.space)
                self.assertEqual(fresh.names, self.space.names)
                self.check(restored.record["result"], name, fresh)
                self.assertEqual(restored.record["result"], record["result"])
        # A generated script runs in a fresh process; its printed record resolves in a ring rebuilt from the record.
        for name in ("T", "G", "N", "NEc", "R", "RG"):
            with self.subTest(script=name):
                script = run_script(self.values[name].record["replay"]["script"])
                self.assertEqual(script.returncode, 0, script.stderr)
                result = json.loads(script.stdout)["result"]
                self.check(result, name, _CoordinateSpace.named(result["ring"]["variables"]))
                self.assertEqual(result, self.values[name].record["result"])
        shell = shell_replayed(self.values["Rc"].record)["result"]["steps"][0]["result"]
        self.check(shell, "Rc", _CoordinateSpace.named(shell["ring"]["variables"]))

    def test_help_cards_point_at_the_definitions(self):
        session = new_session(None)
        list(session.run(QUADRIC))
        before = dict(session.variables)
        for name, field in (("E", "hypersurface"), ("Nc", "left"), ("Rc", "classes")):
            with self.subTest(name=name):
                card = algebra_value_help(name, session.variables[name], session.variables)
                self.assertIn(f'{name}.result["{field}"]', card)
                self.assertIn("docs/reference/cohomology.md#", card)
        self.assertNotIn("_record", vars(session.variables["Nc"]))
        self.assertEqual(session.variables, before)
        status, output, error = run_prompt(QUADRIC + 'help Nc\nprint(E.result["hypersurface"])\n'
                                           'print(Nc.result["left"]["cycle"]["equations"])\n'
                                           'print(len(Rc.result["classes"]))\nquit')
        self.assertEqual((status, error), (0, ""))
        self.assertIn('Nc.result["left"]', output)
        self.assertIn("x*y+z*w", output)
        self.assertIn("['x', 'z']", output)


class ExperimentRecordTests(unittest.TestCase):
    """Steps of one request, with class references, through the worker, a session replay and the shell."""

    LINE1 = {"cycle": {"equations": ["x", "z"], "cofactors": ["y", "w"]}}
    LINE2 = {"cycle": {"equations": ["x", "w"], "cofactors": ["y", "z"]}}
    STEPS = [{"action": "class", "spec": LINE1},
             {"action": "class", "spec": LINE2},
             {"action": "class", "spec": {"combination": [["2", {"id": 0}], ["-1", {"id": 1}]]}},
             {"action": "intersection", "left": {"id": 2}, "certificate": True,
              "right": {"combination": [["1", {"id": 0}], ["1", {"polarization": True}]]}},
             {"action": "intersection", "left": LINE1, "right": {"polarization": True}},
             {"action": "relations", "certificate": True, "classes": [
                 {"id": 0}, {"id": 1}, {"polarization": True},
                 {"combination": [["1", {"id": 2}], ["-1", {"polarization": True}]]}]},
             {"action": "relations", "classes": [{"id": 0}, {"id": 1}, {"polarization": True}]},
             {"action": "class", "spec": {"polarization": True}, "polynomials": False}]

    @staticmethod
    def build(x, y, z, w):
        L1, L2 = cycle([x, z], [y, w]), cycle([x, w], [y, z])
        E = combination((2, L1), (-1, L2))
        return x*y + z*w, [{"spec": L1}, {"spec": L2}, {"spec": E},
                           {"left": E, "right": combination((1, L1), (1, POLARIZATION))},
                           {"left": L1, "right": POLARIZATION},
                           {"classes": [L1, L2, POLARIZATION, combination((1, E), (-1, POLARIZATION))]},
                           {"classes": [L1, L2, POLARIZATION]}, {"spec": POLARIZATION}]

    def check_steps(self, steps, space):
        self.assertEqual(len(steps), len(self.STEPS))
        for index, step in enumerate(steps):
            with self.subTest(step=index):
                self.assertIn("result", step, step)
                RecordCheck(self, space, self.build, index).record(step["result"])

    def test_steps_resolve_through_every_route(self):
        request = {"operation": "jacobian-ring", "ring": {"variables": NAMES}, "compute": "cpu",
                   "operands": {"polynomial": "x*y + z*w", "steps": self.STEPS}}
        status, record = calculate_algebra(request)
        self.assertEqual(status, 200, record)
        steps = record["result"]["steps"]
        self.check_steps(steps, _CoordinateSpace.named(NAMES))
        # A reference is written out as the class it names, so no step depends on another's numbering.
        self.assertEqual(steps[3]["result"]["left"], steps[2]["result"]["spec"])
        self.assertEqual(steps[6]["result"]["classes"][:2], [self.LINE1, self.LINE2])
        self.assertNotIn("determinant", steps[7]["result"])
        experiment = algebra_request(json.dumps(request))
        self.assertTrue(experiment.complete)
        self.check_steps(list(experiment.steps), experiment.jacobian_ring._space)
        self.assertEqual(without_timing(experiment.record["result"]), without_timing(record["result"]))
        for index in (0, 2, 3, 5):
            # Each value the replay built has the record its step reports, with the same definitions.
            value = experiment.values[index].record["result"]
            RecordCheck(self, experiment.jacobian_ring._space, self.build, index).record(value)
            self.assertEqual({k: value[k] for k in ("hypersurface", "hypotheses", "ring")},
                             {k: steps[index]["result"][k] for k in ("hypersurface", "hypotheses", "ring")})
        shell = shell_replayed(record)["result"]["steps"]
        self.check_steps(shell, _CoordinateSpace.named(NAMES))
        self.assertEqual(without_timing(shell), without_timing(steps))

    def test_native_reply_holds_its_definitions(self):
        """A reply of the native context, before any presentation, resolves its subjects in rows."""
        Q = session_values(QUADRIC)["Q"]
        space = Q._space
        reply = Q._context(action="intersection", left={"cycle": {"equations": ["1 1 0 0 0", "1 0 0 1 0"],
                                                                  "cofactors": ["1 0 1 0 0", "1 0 0 0 1"]}},
                           right={"polarization": True})
        x, y, z, w = space.coordinates
        check = RecordCheck(self, space, quadric, "N")
        check.operands = {"left": cycle([x, z], [y, w]), "right": POLARIZATION}
        check.definitions(reply, rows=True)
        self.assertNotIn("ring", reply)


class ProvenanceTests(unittest.TestCase):
    """Records of independent rings with the same coordinate names keep their own definitions."""

    SOURCE = QUADRIC + QUARTIC

    def test_same_named_rings_keep_their_own_definitions(self):
        values = session_values(self.SOURCE)
        Q, J = values["Q"], values["J"]
        self.assertIsNot(Q._space, J._space)
        self.assertEqual(Q._space.names, J._space.names)
        for name in ("N", "Nc", "RG"):
            RecordCheck(self, Q._space, quadric, name).record(values[name].record["result"])
        for name in ("K", "NK", "RK"):
            RecordCheck(self, J._space, quartic, name).record(values[name].record["result"])
        mine, other = values["Nc"].record["result"], values["NK"].record["result"]
        # The ordered coordinates agree; the definitions that the subjects name do not.
        self.assertEqual(mine["ring"], other["ring"])
        self.assertNotEqual(mine["hypersurface"], other["hypersurface"])
        self.assertNotEqual(mine["certificate"]["hypersurface"], other["certificate"]["hypersurface"])
        # Read back in the owner of the other value, a definition is a different polynomial.
        self.assertNotEqual(polynomial(other["hypersurface"], ring=Q._space), Q.equation)
        self.assertNotEqual(polynomial(mine["hypersurface"], ring=J._space), J.equation)
        # Same-named polynomials of independent rings are never equal, so nothing is matched by name alone.
        self.assertNotEqual(polynomial(mine["hypersurface"], ring=Q._space),
                            polynomial(mine["hypersurface"], ring=J._space))
        # A record names no session binding and no live object: only reconstructible definitions.
        for record in (mine, other):
            text = json.dumps(record)
            for binding in ("R1", "R2", '"Q"', '"J"'):
                self.assertNotIn(binding, text)

    def test_failed_command_and_both_interfaces(self):
        """A refused mixed-ring command changes nothing, at the prompt and in a script."""
        session = new_session(None)
        list(session.run(self.SOURCE))
        before = {name: session.variables[name].record["result"] for name in ("Nc", "NK", "K", "L1")}
        with self.assertRaisesRegex(ValueError, "different Jacobian rings"):
            list(session.run("M = intersection_number(L1, K)\n"))
        self.assertNotIn("M", session.variables)
        for name, result in before.items():
            self.assertEqual(session.variables[name].record["result"], result)
        lines = 'print_json(n=Nc, k=NK)\n'
        script = run_script(self.SOURCE + "M = intersection_number(L1, K)\n")
        self.assertNotEqual(script.returncode, 0)
        self.assertIn("different Jacobian rings", script.stderr)
        script = run_script(self.SOURCE + lines)
        self.assertEqual(script.returncode, 0, script.stderr)
        status, output, error = run_prompt(self.SOURCE + "M = intersection_number(L1, K)\n" + lines + "quit")
        self.assertEqual(status, 0)
        self.assertIn("different Jacobian rings", error)
        printed = [line for line in output.split("atlas> ") if line.startswith("{")]
        self.assertEqual(len(printed), 1)
        for text in (script.stdout, printed[0]):
            data = json.loads(text)
            self.assertEqual(data["n"], json.loads(json.dumps(before["Nc"])))
            for name, root, build in (("Nc", data["n"], quadric), ("NK", data["k"], quartic)):
                with self.subTest(name=name):
                    RecordCheck(self, _CoordinateSpace.named(root["ring"]["variables"]), build, name).record(root)


if __name__ == "__main__":
    unittest.main()
