"""A reduced nonlinear complete intersection on a split Fermat quartic fourfold (handoff F10, section 12.1).

F = x0^4 - x1^4 + x2^4 - x3^4 + x4^4 - x5^4 contains

    Z = V(x0^2 - x1^2, x2^2 - x3^2, x4^2 - x5^2),  F = sum (a^2 - b^2)(a^2 + b^2),

the reduced union of the eight planes P_s = V(x0 - s0 x1, x2 - s1 x3, x4 - s2 x5) with s_i = +1 or -1, each
decomposed by a^4 - b^4 = (a - s b)(a^3 + s a^2 b + a b^2 + s b^3).

Every expected value is derived here in plain Python, independently of Atlas:

- J_F = (x_i^3), so R = QQ[x0..x5]/(x_i^3) has Hilbert series (1 + t + t^2)^6 and multiplication truncates
  exponents at 2.
- The Jacobian determinant of (f1, g1, f2, g2, f3, g3) comes from a Leibniz expansion of the partial
  derivatives, and the villaflor-ci-v1 primitive part is -(p!/d) times its normal form, p = 2, d = 4.
- Multiplication by x0...x5 survives exactly on the squarefree source monomials, so its rank is C(6, 4).
- Z.Z = 8 [t^2] (1 + 2t)^3 / (1 + 4t) from the normal bundle O(2)^3 - O(4); the socle coefficient follows
  from raw(Z)^2 = c det Hess(F), since both are multiples of (x0...x5)^2.
- P_s.P_t depends on the Hamming distance of s and t: [t^2] (1 + t)^3 / (1 + 4t) on the diagonal, the excess
  bundle c_1(T_X) - c_1(T_P) - c_1(T_P') + c_1(T_L) along a common line, a transverse point, and disjoint
  planes. The 8 x 8 matrix is nonsingular, so the planes are independent and the only relation among the
  planes and Z is their sum.

Atlas values are compared through exact native polynomial and class equality, native class relations and
certificates, or exact rationals; printed text is never the oracle. The tests at the end are integration
hooks for F2 (certificate verification scope) and F4 (complete saved replay and operator evidence).
"""
from copy import deepcopy
from fractions import Fraction
from itertools import permutations, product
import json
from math import comb, factorial
import subprocess
import unittest

from engine import native_polynomial as native
from engine.algebra import calculate_algebra
from engine.jacobian_ring import CONVENTION, intersection_number, multiplication_map, verify
from engine.session import new_session
from engine.session_algebra import polynomial
from tests.cli_support import ROOT, run_script

N = 6          # coordinates
DEGREE = 4     # d
CYCLE_DIM = N // 2 - 1  # p = 2: surfaces in the fourfold
NAMES = [f"x{i}" for i in range(N)]
PAIRS = [(2 * i, 2 * i + 1) for i in range(CYCLE_DIM + 1)]
SIGNS = list(product((1, -1), repeat=CYCLE_DIM + 1))  # plane k has signs SIGNS[k]


# ---------------------------------------------------------------------------
# Independent reference arithmetic: polynomials as {exponent tuple: Fraction}.

def monomial(**powers):
    return tuple(powers.get(name, 0) for name in NAMES)


def poly(*terms):
    out = {}
    for c, e in terms:
        out[e] = out.get(e, 0) + Fraction(c)
    return {e: c for e, c in out.items() if c}


def add(*polys):
    out = {}
    for p in polys:
        for e, c in p.items():
            out[e] = out.get(e, 0) + c
    return {e: c for e, c in out.items() if c}


def mul(a, b):
    out = {}
    for ea, ca in a.items():
        for eb, cb in b.items():
            e = tuple(x + y for x, y in zip(ea, eb))
            out[e] = out.get(e, 0) + ca * cb
    return {e: c for e, c in out.items() if c}


def scale(a, c):
    return {e: c * v for e, v in a.items() if c * v}


def derivative(a, i):
    out = {}
    for e, c in a.items():
        if e[i]:
            out[e[:i] + (e[i] - 1,) + e[i + 1:]] = c * e[i]
    return out


def determinant(matrix):
    """Leibniz expansion of a square matrix of reference polynomials."""
    total = {}
    for perm in permutations(range(len(matrix))):
        inversions = sum(1 for i in range(len(perm)) for j in range(i + 1, len(perm)) if perm[i] > perm[j])
        term = {tuple([0] * N): Fraction((-1) ** inversions)}
        for row, column in enumerate(perm):
            term = mul(term, matrix[row][column])
            if not term:
                break
        total = add(total, term)
    return total


def jacobian_determinant(equations, cofactors):
    """det Jac(f_1, g_1, ..., f_{p+1}, g_{p+1}) with rows in that order and columns x0, ..., x5."""
    rows = []
    for f, g in zip(equations, cofactors):
        rows.append([derivative(f, i) for i in range(N)])
        rows.append([derivative(g, i) for i in range(N)])
    return determinant(rows)


def text(a):
    """An Atlas expression for a reference polynomial; only an input, never compared as text."""
    terms = []
    for e, c in sorted(a.items(), reverse=True):
        factors = [str(c)] + [name if k == 1 else f"{name}^{k}" for name, k in zip(NAMES, e) if k]
        terms.append("*".join(factors))
    return " + ".join(terms).replace("+ -", "- ") if terms else "0"


def series(numerator, denominator, terms):
    """Power series coefficients of numerator/denominator (coefficient lists, denominator[0] = 1)."""
    out = []
    for k in range(terms):
        value = Fraction(numerator[k] if k < len(numerator) else 0)
        value -= sum(denominator[j] * out[k - j] for j in range(1, min(k, len(denominator) - 1) + 1))
        out.append(value)
    return out


def rank(rows):
    rows = [list(map(Fraction, r)) for r in rows]
    r = 0
    for column in range(len(rows[0]) if rows else 0):
        pivot = next((i for i in range(r, len(rows)) if rows[i][column]), None)
        if pivot is None:
            continue
        rows[r], rows[pivot] = rows[pivot], rows[r]
        for i in range(len(rows)):
            if i != r and rows[i][column]:
                factor = rows[i][column] / rows[r][column]
                rows[i] = [x - factor * y for x, y in zip(rows[i], rows[r])]
        r += 1
    return r


def fraction_determinant(matrix):
    m = [list(map(Fraction, row)) for row in matrix]
    value = Fraction(1)
    for c in range(len(m)):
        pivot = next((i for i in range(c, len(m)) if m[i][c]), None)
        if pivot is None:
            return Fraction(0)
        if pivot != c:
            m[c], m[pivot] = m[pivot], m[c]
            value = -value
        value *= m[c][c]
        for i in range(c + 1, len(m)):
            factor = m[i][c] / m[c][c]
            m[i] = [x - factor * y for x, y in zip(m[i], m[c])]
    return value


def hilbert(length):
    """Coefficients of (1 + t + t^2)^6, the Hilbert series of QQ[x0..x5]/(x_i^3)."""
    coefficients = [1]
    for _ in range(N):
        coefficients = [sum(coefficients[k - j] for j in range(3) if 0 <= k - j < len(coefficients))
                        for k in range(len(coefficients) + 2)]
    return coefficients + [0] * max(0, length - len(coefficients))


def fermat_monomials(degree):
    return [e for e in product(range(3), repeat=N) if sum(e) == degree]


def x(i, k=1):
    return poly((1, monomial(**{NAMES[i]: k})))


F_REF = add(*(add(x(a, 4), scale(x(b, 4), -1)) for a, b in PAIRS))
Z_EQUATIONS = [add(x(a, 2), scale(x(b, 2), -1)) for a, b in PAIRS]
Z_COFACTORS = [add(x(a, 2), x(b, 2)) for a, b in PAIRS]


def plane_reference(signs):
    """The equations a - s b and cofactors a^3 + s a^2 b + a b^2 + s b^3 of one plane."""
    equations, cofactors = [], []
    for (a, b), s in zip(PAIRS, signs):
        equations.append(add(x(a), scale(x(b), -s)))
        cofactors.append(add(x(a, 3), scale(mul(x(a, 2), x(b)), s), mul(x(a), x(b, 2)), scale(x(b, 3), s)))
    return equations, cofactors


def plane_source(signs):
    equations, cofactors = [], []
    for (a, b), s in zip(PAIRS, signs):
        u, v, op = NAMES[a], NAMES[b], "-" if s == 1 else "+"
        equations.append(f"{u} {op} {v}")
        cofactors.append(f"{u}^3 {'+' if s == 1 else '-'} {u}^2*{v} + {u}*{v}^2 {'+' if s == 1 else '-'} {v}^3")
    return f"[{', '.join(equations)}], [{', '.join(cofactors)}]"


def hamming(k, l):
    return sum(a != b for a, b in zip(SIGNS[k], SIGNS[l]))


def plane_pairing(distance):
    """P_s . P_t from the geometry of two planes at this Hamming distance in the quartic fourfold."""
    if distance == 0:
        # c_2(N) with N = O(1)^3 - O(4) on a plane.
        return series([1, 3, 3, 1], [1, 4], 3)[2]
    if distance == 1:
        # Excess intersection along a common line L: c_1(T_X|L) - c_1(T_P|L) - c_1(T_P'|L) + c_1(T_L),
        # with c_1(T_X) = (6 - 4)H, c_1(T_P2) = 3H and c_1(T_P1) = 2H.
        return (N - DEGREE) - 3 - 3 + 2
    if distance == 2:
        # The planes meet in one reduced point, transversally in X.
        return 1
    return 0  # x0 = x1 = ... = x5 = 0: disjoint


# ---------------------------------------------------------------------------
# The Atlas session.

def declare():
    return ", ".join(NAMES) + " = coordinates(" + ", ".join(f'"{n}"' for n in NAMES) + ")\n"


def fixture_source():
    raw = jacobian_determinant(Z_EQUATIONS, Z_COFACTORS)
    factor = Fraction(-factorial(CYCLE_DIM), DEGREE)
    lines = [declare(),
             "F = x0^4 - x1^4 + x2^4 - x3^4 + x4^4 - x5^4\n",
             "J = jacobian_ring(F)\n",
             "Z = complete_intersection_cycle(J, [x0^2 - x1^2, x2^2 - x3^2, x4^2 - x5^2], "
             "[x0^2 + x1^2, x2^2 + x3^2, x4^2 + x5^2])\n",
             "M = multiplication_map(J, Z.determinant, 4)\n",
             "N = intersection_number(Z, Z, certificate=True)\n",
             "V = verify_certificate(N.certificate)\n",
             f"D = {text(raw)}\n",
             # The monomial x0...x5 is standard in R, so the reference normal form is the determinant itself.
             f"Pz = {text(scale(raw, factor))}\n"]
    for k, signs in enumerate(SIGNS):
        lines.append(f"P{k} = complete_intersection_cycle(J, {plane_source(signs)})\n")
        lines.append(f"D{k} = {text(jacobian_determinant(*plane_reference(signs)))}\n")
    lines.append("S = " + " + ".join(f"P{k}" for k in range(len(SIGNS))) + "\n")
    lines.append("E = S - Z\n")
    lines.append("R = class_relations([S, Z], certificate=True)\n")
    lines.append("A = class_relations([" + ", ".join(f"P{k}" for k in range(len(SIGNS))) + ", Z], certificate=True)\n")
    lines.append("B = class_relations([" + ", ".join(f"P{k}" for k in range(len(SIGNS))) + "])\n")
    return "".join(lines)


def session_values(source):
    session = new_session(None)
    list(session.run(source))
    return session.variables


def exponents(value):
    (powers, _), = native.terms(value.parent.generators, value._value).items()
    return powers


def valid(certificate):
    return verify(certificate)["valid"]


# ---------------------------------------------------------------------------
# Integration hooks.

# The verifier's result fields at the audit baseline e9b0f76. F2 adds an explicit verification scope.
BASELINE_CHECK_FIELDS = {"valid", "kind", "reason"}


def verification_scope(certificate):
    """The fields the native verifier returns beyond {valid, kind, reason}, or None before F2."""
    data = verify(certificate)
    extra = set(data) - BASELINE_CHECK_FIELDS
    return {key: data[key] for key in sorted(extra)} if extra else None


CYCLE_PREMISES = ("decomposition", "complete_intersection", "reduced")


def class_subjects(certificate):
    """The JSON pointers of the cycle specifications that an intersection or relation certificate holds."""
    if certificate["kind"] == "intersection-number":
        roots = [("/left", certificate["left"]), ("/right", certificate["right"])]
    else:
        roots = [(f"/classes/{i}", spec) for i, spec in enumerate(certificate["classes"])]
    subjects = []
    while roots:
        pointer, spec = roots.pop(0)
        if "cycle" in spec:
            subjects.append(pointer)
        for i, (_, inner) in enumerate(spec.get("combination", [])):
            roots.append((f"{pointer}/combination/{i}/1", inner))
    return subjects


def assert_certificate_scope(test, certificate, scope):
    """Assert the verification scope of an intersection or relation certificate of this fixture (F2).

    1. The polynomial identity holds, for this claim, over QQ and under villaflor-ci-v1.
    2. The hypersurface premise "F is smooth" is listed for /hypersurface.
    3. Each cycle premise (decomposition, complete intersection, reduced) is listed for each cycle.
    4. Only the decomposition is rechecked, so the claim stays conditional until geometric mode checks the
       other premises; geometric mode then establishes it.
    5. Relabelling or deleting hypothesis entries never upgrades any status.
    """
    check = verify(certificate)
    test.assertTrue(check["valid"], check.get("reason"))
    test.assertEqual(check["kind"], certificate["kind"])
    test.assertEqual((check["status"], check["established"]), ("conditional", False))
    test.assertEqual(scope["scope"]["mode"], "conditional")
    test.assertEqual((scope["scope"]["field"], scope["scope"]["convention"]), ("QQ", CONVENTION))
    test.assertIn("decomposition", scope["scope"]["checks"])
    listed = {(h["claim"], h["subject"]): h for h in check["hypotheses"]}
    smooth = listed[("projective_hypersurface_smooth", "/hypersurface")]
    test.assertIn(smooth["status"], ("declared", "assumed"))
    subjects = class_subjects(certificate)
    test.assertTrue(subjects)
    for subject in subjects:
        for claim in CYCLE_PREMISES:
            h = listed[(claim, subject)]
            test.assertEqual((h["field"], h["convention"]), ("QQ", CONVENTION))
            test.assertEqual(h["status"], "checked" if claim == "decomposition" else "declared")
    test.assertEqual(len(listed), 1 + len(CYCLE_PREMISES) * len(subjects))
    # Deleting the declared premises downgrades them to assumed and never establishes the claim.
    stripped = deepcopy(certificate)
    stripped["hypotheses"] = []
    bare = verify(stripped)
    test.assertTrue(bare["valid"])
    test.assertEqual((bare["status"], bare["established"]), ("conditional", False))
    test.assertTrue(all(h["status"] in ("checked", "assumed") for h in bare["hypotheses"]))
    # Geometric mode rechecks smoothness and each cycle natively and establishes the claim.
    full = verify(certificate, mode="geometric")
    test.assertEqual((full["status"], full["established"]), ("established", True))
    test.assertTrue(all(h["status"] == "checked" for h in full["hypotheses"]))


def replay_record(test, record):
    """Run the generated script of a saved record in a fresh `atlas run` process and return its JSON record."""
    replay = run_script(record["replay"]["script"])
    test.assertEqual(replay.returncode, 0, replay.stderr)
    return json.loads(replay.stdout)


def replay_command(test, record):
    """Run the shell replay of a saved record from the repository root and return its JSON record."""
    shell = subprocess.run(record["replay"]["command"], shell=True, cwd=ROOT, capture_output=True, text=True,
                           timeout=120)
    test.assertEqual(shell.returncode, 0, shell.stderr)
    return json.loads(shell.stdout)


def experiment_steps():
    """One worker experiment that forms Z, its square with a certificate and the certified operator data."""
    cycle = {"cycle": {"equations": ["x0^2 - x1^2", "x2^2 - x3^2", "x4^2 - x5^2"],
                       "cofactors": ["x0^2 + x1^2", "x2^2 + x3^2", "x4^2 + x5^2"]}}
    return [{"action": "class", "spec": cycle},
            {"action": "intersection", "left": {"id": 0}, "right": {"id": 0}, "certificate": True},
            {"action": "multiplication", "polynomial": "512*x0*x1*x2*x3*x4*x5", "source_degree": 4},
            {"action": "operator_rank", "operator": 0, "certificate": True},
            {"action": "operator_rank", "operator": 0, "kernel": True, "certificate": True}]


def experiment_request():
    return {"operation": "jacobian-ring", "ring": {"variables": list(NAMES)},
            "operands": {"polynomial": "x0^4 - x1^4 + x2^4 - x3^4 + x4^4 - x5^4", "steps": experiment_steps()}}


class NonlinearCycleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.values = session_values(fixture_source())

    def value(self, name):
        return self.values[name]

    def test_reference_derivations(self):
        """The independent Python derivations agree among themselves before anything is compared with Atlas."""
        self.assertEqual(add(*(mul(f, g) for f, g in zip(Z_EQUATIONS, Z_COFACTORS))), F_REF)
        raw = jacobian_determinant(Z_EQUATIONS, Z_COFACTORS)
        self.assertEqual(raw, poly((512, (1,) * N)))
        self.assertEqual(scale(raw, Fraction(-factorial(CYCLE_DIM), DEGREE)), poly((-256, (1,) * N)))
        planes = []
        for signs in SIGNS:
            equations, cofactors = plane_reference(signs)
            self.assertEqual(add(*(mul(f, g) for f, g in zip(equations, cofactors))), F_REF)
            planes.append(jacobian_determinant(equations, cofactors))
        # The plane determinants 64 prod (s a^2 + a b + s b^2) sum to that of Z as polynomials.
        self.assertEqual(add(*planes), raw)
        # Normal bundle and socle coefficient give the same self-intersection.
        self.assertEqual(8 * series([1, 6, 12, 8], [1, 4], 3)[2], 32)
        hessian = Fraction(1)
        for i in range(N):
            hessian *= 12 * (1 if i % 2 == 0 else -1)
        socle = Fraction(512 ** 2) / hessian
        self.assertEqual(socle, Fraction(-64, 729))
        self.assertEqual((8 * 8 - socle * (DEGREE - 1) ** N) / DEGREE, 32)
        # The plane pairings add up to Z.Z, and their matrix is nonsingular.
        gram = [[plane_pairing(hamming(k, l)) for l in range(8)] for k in range(8)]
        self.assertEqual(sum(map(sum, gram)), 32)
        self.assertNotEqual(fraction_determinant(gram), 0)
        self.assertEqual(hilbert(13)[4], 90)
        self.assertEqual(hilbert(13)[10], 21)

    def test_hypersurface_is_smooth(self):
        J = self.value("J")
        self.assertIs(J.smooth, True)
        self.assertTrue(J.smoothness["value"])
        self.assertEqual((J.length, J.socle_degree, J.dimension), (3 ** N, 2 * N, N - 2))
        reference = hilbert(2 * N + 2)
        self.assertEqual([J.piece(k).dimension for k in range(2 * N + 2)], reference[:2 * N + 2])

    def test_cycle_degree_and_raw_determinant(self):
        Z, D = self.value("Z"), self.value("D")
        self.assertEqual(Z.kind, "cycle")
        self.assertEqual(Z.degree, 8)
        self.assertEqual((Z.ambient, Z.codimension, Z.middle_degree),
                         (Fraction(8, DEGREE), CYCLE_DIM, (CYCLE_DIM + 1) * (DEGREE - 2)))
        # Exact native polynomial equality with the Leibniz reference 512*x0*x1*x2*x3*x4*x5.
        self.assertEqual(Z.determinant, D)
        self.assertIs(Z.determinant.parent, self.value("x0").parent)
        claims = {h["claim"]: h["value"] for h in Z.hypotheses}
        for claim in ("decomposition", "complete_intersection", "reduced"):
            self.assertIs(claims.get(claim), True, claim)

    def test_normalized_primitive_representative(self):
        Z, J, Pz = self.value("Z"), self.value("J"), self.value("Pz")
        self.assertEqual(Z.convention, CONVENTION)
        self.assertEqual(CONVENTION, "villaflor-ci-v1")
        primitive = Z.primitive
        self.assertEqual(primitive.degree, (CYCLE_DIM + 1) * (DEGREE - 2))
        self.assertEqual(primitive.representative, Pz)
        # The same class through the native graded difference.
        self.assertEqual(primitive, J.element(Pz))
        # Its coordinates in the standard monomial basis of the middle piece: one entry, at x0...x5.
        basis = [exponents(m) for m in J.piece(primitive.degree).basis]
        expected = [Fraction(0)] * len(basis)
        expected[basis.index((1,) * N)] = Fraction(-256)
        self.assertEqual(primitive.coordinates, tuple(expected))

    def test_multiplication_by_the_determinant(self):
        M, J = self.value("M"), self.value("J")
        self.assertEqual(M.multiplier, self.value("D"))
        self.assertEqual((M.source_degree, M.target_degree), (4, 10))
        self.assertEqual(M.shape, (21, 90))
        self.assertEqual((M.rank, M.nullity), (comb(N, 4), 90 - comb(N, 4)))
        self.assertEqual((M.rank, M.nullity), (15, 75))
        # Reference matrix: multiplication by 512 x0...x5 truncates exponents at 2.
        source = [exponents(m) for m in J.piece(4).basis]
        target = [exponents(m) for m in J.piece(10).basis]
        self.assertEqual(sorted(source), sorted(fermat_monomials(4)))
        self.assertEqual(sorted(target), sorted(fermat_monomials(10)))
        index = {e: i for i, e in enumerate(target)}
        expected = [[Fraction(0)] * len(source) for _ in target]
        for j, e in enumerate(source):
            shifted = tuple(a + 1 for a in e)
            if max(shifted) <= 2:
                expected[index[shifted]][j] = Fraction(512)
        self.assertEqual(M.matrix, tuple(map(tuple, expected)))
        self.assertEqual(rank(expected), 15)
        self.assertEqual(M.evidence, "exact_certificate_verified")
        self.assertTrue(valid(M.rank_certificate))
        self.assertTrue(valid(M.kernel_certificate))
        kernel = M.kernel
        self.assertEqual(len(kernel), 75)
        determinant = J.element(self.value("D"))
        for k in kernel:
            self.assertEqual(k.degree, 4)
            self.assertTrue((k * determinant).is_zero)

    def test_self_intersection_with_certificate(self):
        Nz, V = self.value("N"), self.value("V")
        self.assertEqual(Nz.value, 32)
        self.assertEqual(Nz.socle_coefficient, Fraction(-64, 729))
        self.assertEqual(Nz.convention, CONVENTION)
        self.assertEqual(Nz.evidence, "exact_certificate_verified")
        self.assertEqual((V.valid, V.kind, V.reason), (True, "intersection-number", None))
        certificate = Nz.certificate
        self.assertEqual(Fraction(certificate["value"]), 32)
        # The check is not vacuous: another value or socle coefficient fails it.
        for key, wrong in (("value", "31"), ("socle_coefficient", "-63/729")):
            with self.subTest(tampered=key):
                self.assertFalse(valid(dict(certificate, **{key: wrong})))

    def test_eight_planes_sum_to_the_cycle(self):
        Z, S, E, J = self.value("Z"), self.value("S"), self.value("E"), self.value("J")
        planes = [self.value(f"P{k}") for k in range(8)]
        for k, plane in enumerate(planes):
            with self.subTest(plane=SIGNS[k]):
                self.assertEqual((plane.kind, plane.degree, plane.ambient), ("cycle", 1, Fraction(1, DEGREE)))
                self.assertEqual(plane.determinant, self.value(f"D{k}"))
        # The combination is formed natively; its raw determinant is the sum of the plane determinants.
        self.assertEqual((S.kind, S.degree, S.ambient), ("combination", 8, 2))
        self.assertEqual(S.determinant, Z.determinant)
        self.assertEqual(S.primitive, Z.primitive)
        self.assertEqual((E.degree, E.ambient, E.primitive.is_zero), (0, 0, True))
        for other in (*planes, Z, J.polarization, E):
            self.assertEqual(intersection_number(E, other).value, 0)
        # Native relations: [S] = [Z], with certificates that verify.
        R = self.value("R")
        self.assertEqual(R.rank, 1)
        (relation,) = R.relations
        self.assertNotEqual(relation[0], 0)
        self.assertEqual(relation[0] + relation[1], 0)
        self.assertTrue(valid(R.kernel_certificate))
        self.assertEqual(len(R.relation_certificates), 1)
        self.assertTrue(all(valid(c) for c in R.relation_certificates))
        # The eight planes are independent, and Z adds exactly the relation sum P_s - Z = 0.
        A, B = self.value("A"), self.value("B")
        self.assertEqual((B.rank, B.relations), (8, ()))
        self.assertEqual(A.rank, 8)
        (relation,) = A.relations
        self.assertNotEqual(relation[8], 0)
        self.assertTrue(all(c == -relation[8] for c in relation[:8]))
        self.assertTrue(valid(A.kernel_certificate))
        self.assertTrue(all(valid(c) for c in A.relation_certificates))

    def test_plane_intersection_matrix(self):
        Z = self.value("Z")
        planes = [self.value(f"P{k}") for k in range(8)]
        for k in range(8):
            for l in range(k, 8):
                with self.subTest(left=SIGNS[k], right=SIGNS[l]):
                    self.assertEqual(intersection_number(planes[k], planes[l]).value, plane_pairing(hamming(k, l)))
            self.assertEqual(intersection_number(planes[k], Z).value, sum(plane_pairing(hamming(k, l))
                                                                          for l in range(8)))
        # One plane square and one excess pairing with certificates.
        for left, right, expected in ((0, 0, 7), (0, 1, -2), (0, 3, 1), (0, 7, 0)):
            number = intersection_number(planes[left], planes[right], certificate=True)
            self.assertEqual(number.value, expected)
            self.assertTrue(valid(number.certificate))

    def test_worker_experiment_and_shell_replay(self):
        """The same claims through one jacobian-ring algebra request and its saved shell command."""
        status, record = calculate_algebra(experiment_request())
        self.assertEqual(status, 200, record.get("error"))
        steps = record["result"]["steps"]
        self.assertTrue(all("result" in s for s in steps), steps)
        cycle, square, operator, ranks, kernel = (s["result"] for s in steps)
        space = self.value("x0").parent
        self.assertEqual(polynomial(cycle["determinant"], ring=space), self.value("D"))
        self.assertEqual(polynomial(cycle["primitive_representative"], ring=space), self.value("Pz"))
        self.assertEqual(Fraction(cycle["degree"]), 8)
        self.assertEqual(Fraction(square["value"]), 32)
        self.assertTrue(valid(square["certificate"]))
        self.assertEqual((operator["source_degree"], operator["target_degree"], operator["rows"], operator["columns"]),
                         (4, 10, 21, 90))
        self.assertEqual((ranks["rank"], ranks["nullity"]), (15, 75))
        self.assertTrue(valid(ranks["certificate"]))
        self.assertEqual(len(kernel["kernel"]), 75)
        self.assertTrue(valid(kernel["certificate"]))
        replayed = replay_command(self, record)["result"]["steps"]
        self.assertEqual(Fraction(replayed[1]["result"]["value"]), 32)
        self.assertEqual((replayed[3]["result"]["rank"], replayed[3]["result"]["nullity"]), (15, 75))
        self.assertTrue(valid(replayed[1]["result"]["certificate"]))
        self.assertTrue(valid(replayed[4]["result"]["certificate"]))

    def test_saved_values_replay(self):
        """The generated scripts of the saved cycle, square and operator reproduce their claims."""
        space = self.value("x0").parent
        Z, Nz, M = self.value("Z"), self.value("N"), self.value("M")
        restored = replay_record(self, Nz.record)["result"]
        self.assertEqual(Fraction(restored["value"]), 32)
        self.assertEqual(Fraction(restored["socle_coefficient"]), Fraction(-64, 729))
        self.assertTrue(valid(restored["certificate"]))
        restored = replay_record(self, Z.record)["result"]
        self.assertEqual(polynomial(restored["determinant"], ring=space), self.value("D"))
        self.assertEqual(polynomial(restored["primitive_representative"], ring=space), self.value("Pz"))
        self.assertEqual((Fraction(restored["degree"]), Fraction(restored["ambient"])), (8, 2))
        restored = replay_record(self, M.record)["result"]
        self.assertEqual((restored["source_degree"], restored["target_degree"], restored["rows"],
                          restored["columns"]), (4, 10, 21, 90))
        self.assertEqual(polynomial(restored["multiplier"], ring=space), self.value("D"))

    # -----------------------------------------------------------------------
    # Certificate scope (F2) and saved evidence and replay (F4).

    def test_hypothesis_labels_do_not_upgrade_verification(self):
        """Relabelling the hypotheses of a certificate never changes what its check reports (F2, section 4.2)."""
        for certificate in (self.value("N").certificate, self.value("R").relation_certificates[0]):
            with self.subTest(kind=certificate["kind"]):
                before = verify(certificate)
                relabelled = deepcopy(certificate)
                for h in relabelled["hypotheses"]:
                    h.update(evidence="independently_verified", value=True, verified=True)
                self.assertEqual(verify(relabelled), before)

    def test_certificate_scope(self):
        """The verifier reports which claim it checked and which premises remain conditional (F2)."""
        certificates = (self.value("N").certificate, self.value("R").relation_certificates[0],
                        self.value("A").relation_certificates[0])
        scopes = [verification_scope(c) for c in certificates]
        for certificate, scope in zip(certificates, scopes):
            with self.subTest(kind=certificate["kind"]):
                self.assertIsNotNone(scope)
                assert_certificate_scope(self, certificate, scope)

    def assert_experiment_steps(self, steps):
        """The five steps of experiment_request, checked by native equality, exact rationals and certificates."""
        self.assertTrue(all("result" in step for step in steps), steps)
        cycle, square, operator, ranks, kernel = (step["result"] for step in steps)
        space = self.value("x0").parent
        self.assertEqual(polynomial(cycle["determinant"], ring=space), self.value("D"))
        self.assertEqual(polynomial(cycle["primitive_representative"], ring=space), self.value("Pz"))
        self.assertEqual((Fraction(cycle["degree"]), Fraction(cycle["ambient"])), (8, 2))
        self.assertEqual(Fraction(square["value"]), 32)
        self.assertEqual(Fraction(square["socle_coefficient"]), Fraction(-64, 729))
        self.assertTrue(valid(square["certificate"]))
        self.assertEqual((operator["source_degree"], operator["target_degree"], operator["multiplier_degree"],
                          operator["rows"], operator["columns"]), (4, 10, 6, 21, 90))
        self.assertEqual(polynomial(operator["multiplier"], ring=space), self.value("D"))
        self.assertEqual((ranks["rank"], ranks["nullity"]), (15, 75))
        self.assertTrue(valid(ranks["certificate"]))
        self.assertEqual((kernel["rank"], kernel["nullity"], len(kernel["kernel"])), (15, 75, 75))
        self.assertTrue(valid(kernel["certificate"]))

    def assert_operator_record(self, record, evidence):
        """An operator record of D on R_4 with `evidence` rank requests, each with its verified claims."""
        space = self.value("x0").parent
        result = record["result"]
        self.assertEqual((result["source_degree"], result["target_degree"], result["multiplier_degree"],
                          result["rows"], result["columns"]), (4, 10, 6, 21, 90))
        self.assertEqual(polynomial(result["multiplier"], ring=space), self.value("D"))
        self.assertEqual(len(result["evidence_steps"]), evidence)
        for step in result["evidence_steps"]:
            self.assertEqual(step["request"]["action"], "operator_rank")
            self.assertEqual((step["result"]["rank"], step["result"]["nullity"]), (15, 75))
            if step["request"].get("certificate"):
                self.assertTrue(valid(step["result"]["certificate"]))

    def test_saved_operator_evidence(self):
        """An operator record exported after rank and kernel evidence carries that evidence (F4)."""
        M = multiplication_map(self.value("J"), self.value("D"), 4)
        self.assert_operator_record(M.record, 0)           # export before any evidence
        self.assertEqual(M.rank, 15)
        self.assert_operator_record(M.record, 1)           # export -> compute -> export again
        M.rank_certificate, M.kernel_certificate  # noqa: B018 - compute the certified evidence
        record = M.record
        self.assert_operator_record(record, 3)
        kinds = [step["result"]["certificate"]["kind"] for step in record["result"]["evidence_steps"][1:]]
        self.assertEqual(kinds, ["matrix-rank", "matrix-kernel"])
        # The generated script and the shell command rebuild the operator with the same evidence.
        self.assert_operator_record(replay_record(self, record), 3)
        # The shell command runs the same request at the command line, which reports it step by step.
        steps = replay_command(self, record)["result"]["steps"]
        self.assertEqual(len(steps), 4)
        evidence = [{"request": request, "result": step["result"]}
                    for request, step in zip(record["result"]["evidence_steps"], steps[1:])]
        self.assert_operator_record({"result": dict(steps[0]["result"], evidence_steps=[
            {"request": e["request"]["request"], "result": e["result"]} for e in evidence])}, 3)

    def test_saved_experiment_replay(self):
        """The generated script and shell command of the multi-step experiment replay every step in order (F4)."""
        status, record = calculate_algebra(experiment_request())
        self.assertEqual(status, 200, record.get("error"))
        self.assert_experiment_steps(record["result"]["steps"])
        for replayed in (replay_record(self, record), replay_command(self, record)):
            steps = replayed["result"]["steps"]
            self.assertEqual(len(steps), len(experiment_steps()))
            self.assert_experiment_steps(steps)


if __name__ == "__main__":
    unittest.main()
