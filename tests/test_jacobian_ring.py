"""Graded Jacobian rings, complete intersection cycle classes and their certificates.

The references below are independent: Hilbert series by convolution, Fermat
products by exponent truncation, the split diagonal determinant and rank by
explicit formulas, and self-intersections from the normal bundle of a plane.
"""
from copy import deepcopy
from fractions import Fraction
import json
from math import comb
import subprocess
import unittest

from engine import native_polynomial as native
from engine.algebra import calculate_algebra
from engine.jacobian_ring import (UnsupportedComputation, class_relations, intersection_number, multiplication_map,
                                  verify)
from engine.polynomial import InputError, LimitError
from engine.session import new_session
from engine.session_expressions import SessionError
from engine.session_algebra import algebra_request
from engine.session_help import algebra_value_help
from tests.cli_support import ROOT, run_prompt, run_script


def session_values(source):
    session = new_session(None)
    list(session.run(source))
    return session.variables


def coordinates(N):
    names = ", ".join(f"x{i}" for i in range(N))
    quoted = ", ".join(f'"x{i}"' for i in range(N))
    return f"{names} = coordinates({quoted})\n"


def hilbert_coefficients(N, d):
    """(1 + t + ... + t^(d-2))^N by repeated convolution."""
    coefficients = [1]
    for _ in range(N):
        product = [0] * (len(coefficients) + d - 2)
        for i, c in enumerate(coefficients):
            for j in range(d - 1):
                product[i + j] += c
        coefficients = product
    return coefficients


def split_diagonal(p, d):
    """F = sum (x_{2i}^d - x_{2i+1}^d) with the plane x_{2i} = x_{2i+1} and its exact cofactors."""
    N = 2 * p + 2
    F = " + ".join(f"x{2 * i}^{d} - x{2 * i + 1}^{d}" for i in range(p + 1))
    f = ", ".join(f"x{2 * i} - x{2 * i + 1}" for i in range(p + 1))
    g = ", ".join(" + ".join(f"x{2 * i}^{d - 1 - k}*x{2 * i + 1}^{k}" for k in range(d)) for i in range(p + 1))
    oracle = f"{d}^{p + 1}*" + "*".join(
        "(" + " + ".join(f"x{2 * i}^{d - 2 - k}*x{2 * i + 1}^{k}" for k in range(d - 1)) + ")" for i in range(p + 1))
    return (coordinates(N) + f"J = jacobian_ring({F})\n"
            f"Z = complete_intersection_cycle(J, [{f}], [{g}])\n"
            f"D = {oracle}\n"
            f"M = multiplication_map(J, Z.determinant, {d})\n"
            "S = intersection_number(Z, Z)\n")


def exponents(polynomial):
    (powers, _), = native.terms(polynomial.parent.generators, polynomial._value).items()
    return powers


QUADRIC = ('x, y, z, w = coordinates("x", "y", "z", "w")\n'
           "Q = jacobian_ring(x*y + z*w)\n"
           "L1 = complete_intersection_cycle(Q, [x, z], [y, w])\n"
           "L2 = complete_intersection_cycle(Q, [x, w], [y, z])\n"
           "T = Q.polarization\n")

SEXTIC_PLANES = (coordinates(6) +
                 "F = x0^5*x1 + x0*x1^5 + x2^5*x3 + x2*x3^5 + x4^5*x5 + x4*x5^5\n"
                 "J = jacobian_ring(F)\n"
                 "Z = complete_intersection_cycle(J, [x0, x2, x4], [x0^4*x1 + x1^5, x2^4*x3 + x3^5, x4^4*x5 + x5^5])\n"
                 "W = complete_intersection_cycle(J, [x1, x3, x5], [x0^5 + x0*x1^4, x2^5 + x2*x3^4, x4^5 + x4*x5^4])\n")

CUBIC_PLANES = (coordinates(6) +
                "J = jacobian_ring(x0^3 + x1^3 + x2^3 + x3^3 + x4^3 + x5^3)\n"
                "P1 = complete_intersection_cycle(J, [x0 + x1, x2 + x3, x4 + x5], "
                "[x0^2 - x0*x1 + x1^2, x2^2 - x2*x3 + x3^2, x4^2 - x4*x5 + x5^2])\n"
                "P2 = complete_intersection_cycle(J, [x0 + x2, x1 + x3, x4 + x5], "
                "[x0^2 - x0*x2 + x2^2, x1^2 - x1*x3 + x3^2, x4^2 - x4*x5 + x5^2])\n"
                "P3 = complete_intersection_cycle(J, [x0 + x3, x1 + x2, x4 + x5], "
                "[x0^2 - x0*x3 + x3^2, x1^2 - x1*x2 + x2^2, x4^2 - x4*x5 + x5^2])\n")


def rank_certificate(columns, rows, rank, pivots, pivot_rows, coefficients, prime):
    return {"kind": "matrix-rank", "version": 1, "field": "QQ",
            "matrix": {"rows": rows, "columns": len(columns), "entries": columns},
            "rank": rank, "pivot_columns": pivots, "pivot_rows": pivot_rows,
            "coefficients": coefficients, "prime": str(prime)}


class JacobianRingTests(unittest.TestCase):
    def test_fermat_dimensions_and_hodge_pieces(self):
        values = session_values(coordinates(4) + "J = jacobian_ring(x0^4 + x1^4 + x2^4 + x3^4)\n"
                                "M = multiplication_map(J, x0^2*x1^2 - 3/5*x2*x3^3 + x0*x1*x2*x3, 2)\n")
        J, M = values["J"], values["M"]
        self.assertEqual((J.smooth, J.length, J.socle_degree, J.dimension), (True, 81, 8, 2))
        reference = hilbert_coefficients(4, 4)
        self.assertEqual([J.piece(k).dimension for k in range(-1, 10)], [0, *reference, 0])
        self.assertEqual(J.hilbert_numerator, tuple(comb(4, k) * (-1) ** k if i == 3 * k else 0
                                                    for i in range(13) for k in [i // 3]))
        self.assertEqual([(h.degree, h.type, h.dimension) for h in J.hodge_pieces],
                         [(0, (2, 0), 1), (4, (1, 1), 19), (8, (0, 2), 1)])
        self.assertTrue(J.smoothness["value"])
        self.assertEqual(J.smoothness["pure_powers"], [3, 3, 3, 3])
        # Products of Fermat classes are exponent truncations at d - 1 = 3.
        source, target = J.piece(2).basis, J.piece(6).basis
        index = {exponents(m): i for i, m in enumerate(target)}
        expected = [[Fraction(0)] * len(source) for _ in target]
        multiplier = {(2, 2, 0, 0): Fraction(1), (0, 0, 1, 3): Fraction(-3, 5), (1, 1, 1, 1): Fraction(1)}
        for j, m in enumerate(source):
            for e, c in multiplier.items():
                product = tuple(a + b for a, b in zip(exponents(m), e))
                if max(product) < 3:
                    expected[index[product]][j] += c
        self.assertEqual(M.matrix, tuple(map(tuple, expected)))

        values = session_values(coordinates(6) + "J = jacobian_ring(x0^6 + x1^6 + x2^6 + x3^6 + x4^6 + x5^6)\n"
                                "P = J.piece(12)\n")
        J, P = values["J"], values["P"]
        self.assertEqual((J.length, J.socle_degree), (15625, 24))
        self.assertEqual(comb(17, 5) - 6 * comb(12, 5) + 15 * comb(7, 5), 1751)
        self.assertEqual([J.piece(k).dimension for k in (0, 6, 12, 18, 24, 25)], [1, 426, 1751, 426, 1, 0])
        self.assertEqual([h.type for h in J.hodge_pieces], [(4, 0), (3, 1), (2, 2), (1, 3), (0, 4)])
        # The degree 12 piece lists only its own standard monomials, each bounded by d - 2.
        self.assertEqual(len(P.basis), 1751)
        self.assertTrue(all(sum(exponents(m)) == 12 and max(exponents(m)) <= 4 for m in P.basis))

    def test_singular_and_invalid_hypersurfaces(self):
        values = session_values(coordinates(3) + "S = jacobian_ring(x0^3)\n")
        S = values["S"]
        self.assertFalse(S.smooth)
        self.assertEqual(S.smoothness["singular_locus_dimension"], 1)
        self.assertEqual((S.length, S.socle_degree, S.hodge_pieces), (None, None, ()))
        self.assertEqual(S.piece(2).dimension, 5)
        with self.assertRaisesRegex(SessionError, "requires a smooth hypersurface"):
            session_values(coordinates(4) + "S = jacobian_ring(x0^3 + x1^3)\nS.polarization\n")
        for source, message in (("x0^3 + x1", "homogeneous equation"), ("x0 + x1", "degree at least two"),
                                ("0*x0", "zero polynomial"), ("x0^2 - x0^2", "zero polynomial")):
            with self.subTest(source=source), self.assertRaisesRegex(SessionError, message):
                session_values(coordinates(3) + f"jacobian_ring({source})\n")
        with self.assertRaisesRegex(SessionError, "at least two coordinates"):
            session_values('t = coordinates("t")\njacobian_ring(t^2)\n')
        status, record = calculate_algebra({"operation": "jacobian-ring", "ring": {"variables": ["x", "y"], "field": "GF(2)"},
                                            "operands": {"polynomial": "x^2 + y^2", "steps": []}})
        self.assertEqual((status, record["error"]["message"]), (400, "The supported coefficient field is QQ."))

    def test_split_diagonal_ranks_kernels_and_self_intersections(self):
        table = {(1, 4): (19, 1, 18, -2), (2, 3): (20, 1, 19, 3), (2, 4): (90, 6, 84, 7), (2, 6): (426, 19, 407, 21)}
        for (p, d), (source, rank, nullity, square) in table.items():
            with self.subTest(p=p, d=d):
                values = session_values(split_diagonal(p, d))
                Z, D, M, S = values["Z"], values["D"], values["M"], values["S"]
                self.assertEqual(Z.determinant, D)
                self.assertEqual((M.shape[1], M.rank, M.nullity, len(M.kernel)), (source, rank, nullity, nullity))
                self.assertEqual(rank, hilbert_coefficients(p + 1, d)[d])
                self.assertEqual(S.value, Fraction(1 - (1 - d) ** (p + 1), d))
                self.assertEqual(square, S.value)
                self.assertEqual((Z.degree, Z.ambient, Z.codimension), (1, Fraction(1, d), p))
                self.assertTrue(verify_certificate_valid(M.rank_certificate))
                self.assertTrue(verify_certificate_valid(M.kernel_certificate))
                self.assertTrue(all(k.degree == d and not (k * Z.primitive) for k in M.kernel[:3]))
        # Another decomposition of the same line changes D_Z but not its class modulo J.
        values = session_values(split_diagonal(1, 4) + "h = x0^2 + 2/3*x2*x3 - x1*x3\n"
                                "Y = complete_intersection_cycle(J, [x0 - x1, x2 - x3], "
                                "[x0^3 + x0^2*x1 + x0*x1^2 + x1^3 + h*(x2 - x3), x2^3 + x2^2*x3 + x2*x3^2 + x3^3 - h*(x0 - x1)])\n")
        Z, Y = values["Z"], values["Y"]
        self.assertNotEqual(Z.determinant, Y.determinant)
        self.assertEqual(Z.primitive, Y.primitive)
        self.assertEqual(class_relations([Z, Y]).relations, ((-1, 1),))
        self.assertEqual(intersection_number(Z, Y).value, -2)
        # A dense invertible change of coordinates of the quartic surface and its line.
        values = session_values(
            coordinates(4) + "u = x0 + 2*x1 - x3\nv = x1 + x2\ns = x2 - 3/2*x3 + x0\nt = x3 + x1\n"
            "J = jacobian_ring(u^4 - v^4 + s^4 - t^4)\n"
            "Z = complete_intersection_cycle(J, [u - v, s - t], [u^3 + u^2*v + u*v^2 + v^3, s^3 + s^2*t + s*t^2 + t^3])\n"
            "M = multiplication_map(J, Z.determinant, 4)\nS = intersection_number(Z, Z)\n")
        self.assertFalse(values["J"].smoothness["method"].startswith("F is diagonal"))
        self.assertEqual((values["M"].rank, values["S"].value), (1, -2))

    def test_bad_prime_and_tampered_rank_certificates(self):
        diagonal = [[[0, "1"]], [[1, "2"]]]
        self.assertFalse(verify(rank_certificate(diagonal, 2, 2, [0, 1], [0, 1], [], 2))["valid"])
        self.assertTrue(verify(rank_certificate(diagonal, 2, 2, [0, 1], [0, 1], [], 3))["valid"])
        self.assertFalse(verify(rank_certificate(diagonal, 2, 2, [0, 1], [0, 1], [], 9))["valid"])
        # A rank one claim needs every column in the span of the pivot column.
        self.assertFalse(verify(rank_certificate(diagonal, 2, 1, [0], [0], [[[0, "1"]]], 3))["valid"])
        # Denominators: rows (1/2, 1/3) and (1, 2/3) are proportional. The prime 2 divides a denominator.
        rational = [[[0, "1/2"], [1, "1"]], [[0, "1/3"], [1, "2/3"]]]
        claim = ([0], [0], [[[0, "1"], [1, "2/3"]]])
        self.assertFalse(verify(rank_certificate(rational, 2, 1, *claim, 2))["valid"])
        self.assertTrue(verify(rank_certificate(rational, 2, 1, *claim, 5))["valid"])
        self.assertFalse(verify(rank_certificate(rational, 2, 1, [0], [0], [[[0, "1"], [1, "3/4"]]], 5))["valid"])
        self.assertTrue(verify(rank_certificate([[], [], []], 2, 0, [], [], [], 0))["valid"])
        self.assertTrue(verify(rank_certificate([], 0, 0, [], [], [], 0))["valid"])
        M = session_values(split_diagonal(1, 4))["M"]
        certificate = M.rank_certificate
        self.assertTrue(verify(certificate)["valid"])
        for label, change in (("composite modulus", lambda c: c.update(prime="4")),
                              ("rank", lambda c: c.update(rank=2)),
                              ("pivot column", lambda c: c["matrix"]["entries"].__setitem__(c["pivot_columns"][0], []))):
            tampered = deepcopy(certificate)
            change(tampered)
            with self.subTest(tampered=label):
                self.assertFalse(verify(tampered)["valid"])
        kernel = M.kernel_certificate
        kernel["kernel"][0][0][1] = "7"
        self.assertFalse(verify(kernel)["valid"])

    def test_quadric_rulings_calibrate_the_convention(self):
        values = session_values(QUADRIC + "R = class_relations([L1, L2, T])\nE = L1 + L2 - T\n")
        Q, L1, L2, T, R, E = (values[k] for k in ("Q", "L1", "L2", "T", "R", "E"))
        self.assertEqual((Q.length, Q.socle_degree, Q.piece(0).dimension, Q.middle_degree), (1, 0, 1, 0))
        self.assertEqual((L1.determinant, L2.determinant), (1, -1))
        self.assertEqual((L1.ambient, L1.primitive.coordinates, L2.primitive.coordinates),
                         (Fraction(1, 2), (Fraction(-1, 2),), (Fraction(1, 2),)))
        def number(a, b):
            return intersection_number(a, b).value
        self.assertEqual([number(L1, L1), number(L2, L2), number(L1, L2), number(T, T), number(L1, T)], [0, 0, 1, 2, 1])
        self.assertEqual((R.rank, R.relations), (2, ((-1, -1, 1),)))
        self.assertEqual((E.degree, E.ambient, E.primitive.is_zero, number(E, L1), number(E, E)), (0, 0, True, 0, 0))

    def test_cycle_decompositions_are_checked(self):
        values = session_values(QUADRIC + "L3 = complete_intersection_cycle(Q, [x, z], [y + z, w - x])\n"
                                "R = class_relations([L1, L3])\n"
                                "H = complete_intersection_cycle(Q, [x + 2*y, x*y + z*w], [0, 1])\n")
        L1, L3, R, H = values["L1"], values["L3"], values["R"], values["H"]
        self.assertEqual((R.rank, R.relations), (1, ((-1, 1),)))
        self.assertEqual((H.determinant, H.degree, H.ambient, H.primitive.is_zero), (0, 2, 1, True))
        self.assertEqual(intersection_number(H, L1).value, 1)
        for equations, cofactors, message in (
                ("[x, z]", "[y, 2*w]", "do not satisfy F"), ("[x, z]", "[y^2, w]", "must be zero or homogeneous of degree 1"),
                ("[x]", "[y]", "needs 2 equations"), ("[x, 1]", "[y, z*w]", "nonconstant homogeneous"),
                ("[x + y^2, z]", "[y, w]", "nonconstant homogeneous")):
            with self.subTest(equations=equations), self.assertRaisesRegex(SessionError, message):
                session_values(QUADRIC + f"complete_intersection_cycle(Q, {equations}, {cofactors})\n")
        with self.assertRaisesRegex(SessionError, "not define a complete intersection"):
            session_values(QUADRIC + "complete_intersection_cycle(Q, [x*y + z*w, x*y + z*w], [1, 0])\n")
        # A smooth surface cannot contain V(l^2, m) with a cubic cofactor (it would be singular where that
        # cofactor vanishes on the line), but F = x^2 + (F - x^2) doubles the hyperplane section x = 0.
        with self.assertRaisesRegex(SessionError, "not reduced"):
            session_values(QUADRIC + "complete_intersection_cycle(Q, [x^2, x*y + z*w - x^2], [1, 1])\n")
        with self.assertRaisesRegex(SessionError, "even dimensional"):
            session_values(coordinates(3) + "J = jacobian_ring(x0^3 + x1^3 + x2^3)\n"
                           "complete_intersection_cycle(J, [x0 + x1, x2], [x0^2 - x0*x1 + x1^2, x2^2])\n")

    def test_non_diagonal_fourfold_planes(self):
        values = session_values(SEXTIC_PLANES + "M = multiplication_map(J, Z.determinant, 6)\n"
                                "F1 = jacobian_ring(F + x0*x1*x2*x3*x4*x5)\n")
        J, Z, W, M = values["J"], values["Z"], values["W"], values["M"]
        number = intersection_number
        self.assertTrue(J.smooth)
        self.assertFalse(J.smoothness["method"].startswith("F is diagonal"))
        self.assertEqual([J.piece(k).dimension for k in (0, 6, 12, 18, 24)], [1, 426, 1751, 426, 1])
        plane = Fraction(1 - (1 - 6) ** 3, 6)
        self.assertEqual((number(Z, Z).value, number(W, W).value, number(Z, W).value), (plane, plane, 0))
        self.assertEqual((M.shape, M.source_type, M.target_type), ((426, 426), (3, 1), (1, 3)))
        self.assertEqual(M.rank, 19)
        self.assertTrue(verify_certificate_valid(M.rank_certificate))
        self.assertEqual(Z.primitive.degree, 12)
        # The planes lie on every member of the family, but smoothness is decided per fibre.
        self.assertTrue(values["F1"].smooth)

    def test_cubic_fourfold_plane_relation(self):
        values = session_values(CUBIC_PLANES + "R = class_relations([P1, P2, P3, J.polarization], certificate=True)\n")
        R, number = values["R"], intersection_number
        P1, P2 = values["P1"], values["P2"]
        self.assertEqual((number(P1, P1).value, number(P1, P2).value), (3, -1))
        self.assertEqual((R.rank, R.relations), (3, ((-1, -1, -1, 1),)))
        self.assertEqual(R.evidence, "exact_certificate_verified")
        self.assertTrue(verify(R.kernel_certificate)["valid"])
        self.assertTrue(all(verify(c)["valid"] for c in R.relation_certificates))
        self.assertEqual({h["applies_to"] for h in R.hypotheses}, {0, 1, 2, "hypersurface"})

    def test_tampered_certificates_fail(self):
        values = session_values(QUADRIC + "N = intersection_number(L1, L2, certificate=True)\n"
                                "R = class_relations([L1, L2, T], certificate=True)\n" + split_diagonal(1, 4) +
                                "S2 = intersection_number(Z, Z, certificate=True)\n")
        for certificate in (values["N"].certificate, values["S2"].certificate, values["R"].relation_certificates[0]):
            self.assertTrue(verify(certificate)["valid"])
            changes = [("value", "2"), ("socle_coefficient", "3"), ("convention", "other"), ("version", 2)]
            if certificate["kind"] == "class-relation":
                changes = [("coefficients", ["-1", "1", "0"]), ("coefficients", ["1", "1", "1"]), ("convention", "other"),
                           ("version", 2)]
            for key, value in changes:
                with self.subTest(kind=certificate["kind"], key=key):
                    tampered = dict(certificate, **{key: value})
                    self.assertFalse(verify(tampered)["valid"])
            cofactors = deepcopy(certificate)
            cofactors["cofactors"][0] = (cofactors["cofactors"][0] + ";1 1 0 0 0") if cofactors["cofactors"][0] else "1 1 0 0 0"
            self.assertFalse(verify(cofactors)["valid"])
            if certificate["kind"] == "intersection-number":
                # A cycle of another hypersurface no longer decomposes it.
                check = verify(dict(certificate, hypersurface="1 1 1 0 0;2 0 0 1 1"))
                self.assertFalse(check["valid"])
                self.assertRegex(check["reason"], "do not satisfy F|degree of F")
        odd = dict(values["N"].certificate, variables=3, hypersurface="1 3 0 0;1 0 3 0;1 0 0 3")
        self.assertFalse(verify(odd)["valid"])
        self.assertFalse(verify({"kind": "jacobian-membership"})["valid"])
        element = session_values(QUADRIC + "e = Q.element(x*y, degree=2)\n")["e"]
        self.assertIsNone(element.certificate)
        membership = session_values(coordinates(4) + "J = jacobian_ring(x0^4 - x1^4 + x2^4 - x3^4)\n")["J"]
        data = membership._context(action="element", polynomial="5/3 3 1 0 0;-2 0 0 0 4", certificate=True)
        self.assertTrue(verify(data["certificate"])["valid"])
        data["certificate"]["target"] = "5/3 3 1 0 0;-2 0 0 0 4;1 0 0 0 4"
        self.assertFalse(verify(data["certificate"])["valid"])

    def test_scalar_preservation(self):
        big = 123456789012345678901234567890
        values = session_values(coordinates(4) + f"J = jacobian_ring(2/3*x0^4 - 5/7*x1^4 + {big}*x2^4 + x3^4)\n"
                                "a = J.element(2/3*x0^2*x1^2)\nb = J.element(x0^2*x1^2)\n"
                                "c = J.element(-5/7*x0^2*x1^2 + 4*x0^3*x2)\n")
        J, a, b, c = values["J"], values["a"], values["b"], values["c"]
        self.assertTrue(J.smooth)
        self.assertEqual(str(J.gradient[0]), "8/3*x0^3")
        self.assertNotEqual(a, b)
        self.assertEqual(a, b * Fraction(2, 3))
        self.assertEqual(c, b * Fraction(-5, 7))
        self.assertEqual(max(a.coordinates), Fraction(2, 3))
        hessian = Fraction(12) ** 4 * Fraction(2, 3) * Fraction(-5, 7) * big
        self.assertEqual(J.hessian_coefficient, hessian)
        values = session_values('x, y, z, w = coordinates("x", "y", "z", "w")\n'
                                "Q = jacobian_ring(2/3*x*y + 2/3*z*w)\n"
                                "L1 = complete_intersection_cycle(Q, [x, z], [2/3*y, 2/3*w])\n"
                                "L2 = complete_intersection_cycle(Q, [3*x, w], [2/9*y, 2/3*z])\n")
        number = intersection_number
        L1, L2 = values["L1"], values["L2"]
        self.assertEqual(L1.determinant, Fraction(4, 9))
        self.assertEqual((number(L1, L1).value, number(L1, L2).value), (0, 1))

    def test_element_arithmetic(self):
        values = session_values(coordinates(4) + "J = jacobian_ring(x0^4 + x1^4 + x2^4 + x3^4)\n"
                                "a = J(x0^2*x1^2)\nb = J(x2^2*x3^2 + 2/3*x0*x1*x2*x3)\n"
                                "c = a*b\nd = a + b\ne = 2*a - a\nf = a^2\ng = -a\n")
        J, a, b = values["J"], values["a"], values["b"]
        self.assertEqual(values["c"].socle_coefficient, Fraction(1, 12 ** 4))
        self.assertEqual(values["d"].degree, 4)
        self.assertEqual(values["e"], a)
        self.assertEqual((values["f"].is_zero, values["f"] == 0, bool(a)), (True, True, True))
        self.assertEqual(values["g"] + a, 0)
        with self.assertRaisesRegex(ValueError, "same degree"):
            a + J.element(values["x0"])
        with self.assertRaisesRegex(SessionError, "Classes support"):
            session_values(coordinates(4) + "J = jacobian_ring(x0^4 + x1^4 + x2^4 + x3^4)\nJ(x0)/2\n")
        replayed = algebra_request(values["c"].record["replay"]["script"].split("algebra_request(", 1)[1]
                                             .rsplit(")\nprint", 1)[0][1:-1])
        self.assertEqual(replayed.socle_coefficient, values["c"].socle_coefficient)

    def test_same_named_independent_rings(self):
        source = ('x, y, z, w = coordinates("x", "y", "z", "w")\n'
                  "Q = jacobian_ring(x*y + z*w)\n"
                  "L = complete_intersection_cycle(Q, [x, z], [y, w])\n"
                  'x, y, z, w = coordinates("x", "y", "z", "w", fresh=True)\n')
        failing = "M = complete_intersection_cycle(Q, [x, z], [y, w])\n"
        status, output, error = run_prompt(source + failing + "print(Q.smooth, L.degree, ring_name(Q.equation.parent), "
                                           "ring_name(x.parent))\nM\nquit")
        self.assertEqual(status, 0)
        self.assertIn("different coordinate spaces", error)
        self.assertIn("Unknown name 'M'", error)
        self.assertIn("True 1 R1 R2", output)
        script = run_script(source + failing)
        self.assertNotEqual(script.returncode, 0)
        self.assertIn("different coordinate spaces", script.stderr)
        script = run_script(source + "print(Q.smooth, L.degree, ring_name(Q.equation.parent), ring_name(x.parent))\n")
        self.assertEqual((script.returncode, script.stdout), (0, "True 1 R1 R2\n"))
        values = session_values(source + 'a, b = coordinates("a", "b")\nP = jacobian_ring(a^2 + b^2)\n')
        Q, P, L = values["Q"], values["P"], values["L"]
        with self.assertRaisesRegex(ValueError, "different Jacobian rings"):
            intersection_number(L, P.polarization)
        with self.assertRaisesRegex(ValueError, "different Jacobian rings"):
            class_relations([L, Q.polarization, P.polarization])
        with self.assertRaisesRegex(TypeError, "Jacobian ring returned"):
            multiplication_map(Q.piece(0), 1, 0)

    def test_prompt_script_cli_and_replay_agree(self):
        commands = [line for line in (QUADRIC + "N = intersection_number(L1, L2)\n").splitlines()]
        prints = ["print(N.value, N.socle_coefficient, L1.ambient, L1.primitive.coordinates[0])",
                  "print(class_relations([L1, L2, T]).rank, Q.length, Q.hodge_pieces[1].type)"]
        status, output, error = run_prompt("\n".join([*commands, *prints, "quit"]))
        script = run_script("\n".join([*commands, *prints]) + "\n")
        self.assertEqual((status, error, script.returncode, script.stderr), (0, "", 0, ""))
        expected = ["1 -1 1/2 -1/2", "2 1 (1, 1)"]
        self.assertEqual(script.stdout.splitlines(), expected)
        self.assertEqual([chunk.rstrip("\n") for chunk in output.split("atlas> ")[1:-1] if chunk.strip()], expected)
        step = {"action": "intersection", "left": {"cycle": {"equations": ["x", "z"], "cofactors": ["y", "w"]}},
                "right": {"cycle": {"equations": ["x", "w"], "cofactors": ["y", "z"]}}}
        cli = subprocess.run([str(ROOT / "atlas"), "algebra", "jacobian-ring", "--vars", "x,y,z,w", "--poly", "x*y+z*w",
                              "--step", json.dumps(step), "--json"], cwd=ROOT, capture_output=True, text=True, timeout=60)
        self.assertEqual(cli.returncode, 0, cli.stderr)
        record = json.loads(cli.stdout)
        self.assertEqual(record["result"]["steps"][0]["result"]["value"], "1")
        status, worker = calculate_algebra({"operation": "jacobian-ring", "ring": {"variables": ["x", "y", "z", "w"]},
                                            "operands": {"polynomial": "x*y+z*w", "steps": [step]}})
        self.assertEqual((status, worker["result"]["steps"][0]["result"]["value"]), (200, "1"))
        N = session_values(QUADRIC + "N = intersection_number(L1, L2)\n")["N"]
        replay = run_script(N.record["replay"]["script"])
        self.assertEqual(replay.returncode, 0, replay.stderr)
        restored = json.loads(replay.stdout)
        self.assertEqual({k: v for k, v in restored["result"].items()},
                         {k: v for k, v in N.record["result"].items()})
        request = json.loads(N.record["replay"]["script"].split("algebra_request(", 1)[1].rsplit(")\nprint", 1)[0][1:-1])
        self.assertEqual(request["operands"]["schema"], 1)
        with self.assertRaisesRegex(InputError, "reads schema 1"):
            algebra_request(json.dumps(dict(request, operands=dict(request["operands"], schema=2))))
        shell = subprocess.run(N.record["replay"]["command"], shell=True, cwd=ROOT, capture_output=True, text=True,
                               timeout=60)
        self.assertEqual(json.loads(shell.stdout)["result"]["steps"][0]["result"]["value"], "1")

    def test_http_endpoint(self):
        from tests.http_support import endpoint, post
        ring = {"field": "QQ", "variables": ["x", "y", "z", "w"], "order": "grevlex"}
        step = {"action": "intersection", "left": {"cycle": {"equations": ["x", "z"], "cofactors": ["y", "w"]}},
                "right": {"polarization": True}, "certificate": True}
        with endpoint() as url:
            status, record = post(url, "jacobian-ring", {"polynomial": "x*y + z*w", "steps": [step]}, ring=ring)
            self.assertEqual(status, 200)
            result = record["result"]["steps"][0]["result"]
            self.assertEqual((result["value"], result["evidence"]), ("1", "exact_certificate_verified"))
            self.assertTrue(verify(result["certificate"])["valid"])
            status, record = post(url, "jacobian-ring", {"polynomial": "x*y + z", "steps": []}, ring=ring)
            self.assertEqual((status, record["error"]["code"]), (400, "invalid_request"))
            status, record = post(url, "jacobian-ring", {"polynomial": "x^3", "steps": [
                {"action": "class", "spec": {"polarization": True}}]}, ring=ring)
            self.assertEqual(status, 200)
            self.assertFalse(record["result"]["summary"]["smooth"])
            self.assertEqual(record["result"]["steps"][0]["error"]["code"], "unsupported")

    def test_resource_limits(self):
        dense = " + ".join(f"{(7 * i + 3) % 11 - 5 or 1}*x{i % 6}^2*x{(i + 1) % 6}^3*x{(i + 2) % 6}"
                           for i in range(36))
        with self.assertRaisesRegex(SessionError, "time allowed"):
            session_values(coordinates(6) + f"jacobian_ring(x0^6 + x1^6 + x2^6 + x3^6 + x4^6 + x5^6 + {dense}, "
                           "seconds=1/5)\n")
        status, record = calculate_algebra({
            "operation": "jacobian-ring", "ring": {"variables": [f"x{i}" for i in range(6)]},
            "operands": {"polynomial": "+".join(f"x{i}^6" for i in range(6)),
                         "steps": [{"action": "piece", "degree": 12, "basis": True, "limit": 10},
                                   {"action": "piece", "degree": 12}]}})
        self.assertEqual(status, 200)
        first, second = record["result"]["steps"]
        self.assertEqual(first["error"]["code"], "resource_exhausted")
        self.assertEqual(second["result"]["dimension"], "1751")
        with self.assertRaises(LimitError):
            session_values(coordinates(4) + "J = jacobian_ring(x0^4 + x1^4 + x2^4 + x3^4)\n")["J"]._context(
                action="piece", degree=4, basis=True, limit=3)
        self.assertTrue(issubclass(UnsupportedComputation, ValueError) and issubclass(InputError, ValueError))

    def test_help_cards_do_not_compute(self):
        session = new_session(None)
        list(session.run(QUADRIC + "M = multiplication_map(Q, 1, 0)\nN = intersection_number(L1, L2)\n"
                         "R = class_relations([L1, L2])\nP = Q.piece(0)\ne = Q(3)\n"))
        before = dict(session.variables)
        for name in ("Q", "L1", "T", "M", "N", "R", "P", "e"):
            with self.subTest(name=name):
                card = algebra_value_help(name, session.variables[name], session.variables)
                self.assertIn("docs/reference/cohomology.md#", card)
                self.assertIn(name, card.splitlines()[0])
        self.assertNotIn("_rank_data", vars(session.variables["M"]))
        self.assertNotIn("_record", vars(session.variables["N"]))
        self.assertEqual(session.variables, before)
        status, output, error = run_prompt(QUADRIC + "help L1\nhelp jacobian_ring\nquit")
        self.assertEqual((status, error), (0, ""))
        self.assertIn("complete intersection cycle", output)
        self.assertIn("jacobian_ring(polynomial, *, seconds=None, compute='auto')", output)


def verify_certificate_valid(certificate):
    return verify(certificate)["valid"]


if __name__ == "__main__":
    unittest.main()
