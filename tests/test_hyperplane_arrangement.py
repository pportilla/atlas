"""The wonderful model of central hyperplane arrangements in four or more coordinates.

The zeta functions are compared with an independent sum over the chains of
the whole intersection lattice, whose strata are counted by inclusion and
exclusion. The charts are checked by the general atlas verifier and by
substituting their maps in the defining equation.
"""

from copy import deepcopy
from fractions import Fraction
from itertools import combinations
import json
from pathlib import Path
import subprocess
import sys
import unittest

from engine import atlas
from engine import native_polynomial as native
from engine.atlas import _read_polynomial
from engine.plane_arrangement import WONDERFUL_ENGINE, _construction
from engine.polynomial import parse, parse_expression
from engine.resolution_complex import dual_complex
from engine.resolution_zetas import replay_zetas
from engine.resolve import resolve
from engine.strata import InvalidChart

NAMES = ["x", "y", "z", "t"]
# Each equation with its normal vectors in the order x, y, z, t.
EXAMPLES = {
    "x*y*z*t*(x+y)": [(1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1), (1, 1, 0, 0)],
    "x*y*z*t*(x+y+z+t)": [(1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1), (1, 1, 1, 1)],
    "x*y*(x+y)*z*t*(z+t)": [(1, 0, 0, 0), (0, 1, 0, 0), (1, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1), (0, 0, 1, 1)],
    # The regular Newton fan does not resolve this one, so embedded mode uses the wonderful model too.
    "x*y*z*t*(x+y+z)*(y+z+t)": [(1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1), (1, 1, 1, 0),
                                (0, 1, 1, 1)],
}
POINTS = (Fraction(0), Fraction(1), Fraction(3, 7), Fraction(-2, 9), Fraction(11, 4))


def rank(vectors):
    rows = [list(map(Fraction, v)) for v in vectors]
    r = 0
    for c in range(len(rows[0]) if rows else 0):
        p = next((i for i in range(r, len(rows)) if rows[i][c]), None)
        if p is None:
            continue
        rows[r], rows[p] = rows[p], rows[r]
        for i in range(len(rows)):
            if i != r and rows[i][c]:
                f = rows[i][c] / rows[r][c]
                rows[i] = [a - f * b for a, b in zip(rows[i], rows[r])]
        r += 1
    return r


def lattice(normals):
    """The flats as frozensets of normal indices, with their ranks."""
    def closure(indices):
        r = rank([normals[i] for i in indices])
        return frozenset(j for j in range(len(normals)) if rank([normals[i] for i in indices] + [normals[j]]) == r)
    flats = {frozenset(): 0}
    level = [frozenset()]
    while level:
        following = []
        for flat in level:
            for j in range(len(normals)):
                if j not in flat:
                    bigger = closure(sorted(flat | {j}))
                    if bigger not in flats:
                        flats[bigger] = rank([normals[i] for i in bigger])
                        following.append(bigger)
        level = following
    return flats


def complement_euler(normals, outer, inner):
    """Euler characteristic of P((outer/inner)^*) minus the hyperplanes of the normals in
    outer outside inner, by inclusion and exclusion over sets of these hyperplanes."""
    base = [normals[i] for i in inner]
    r0 = rank(base) if base else 0
    d = rank([normals[i] for i in outer]) - r0
    rest = sorted(outer - inner)
    total = 0
    for k in range(len(rest) + 1):
        for chosen in combinations(rest, k):
            vectors = base + [normals[i] for i in chosen]
            total += (-1) ** k * (d - ((rank(vectors) if vectors else 0) - r0))
    return total


def lattice_zeta(normals, s):
    """The local topological zeta at s from the model of all nonzero flats: its strata
    over the origin are the chains of flats through the whole space."""
    flats = lattice(normals)
    top = max(flats, key=flats.get)

    sums = {}

    def below(flat):
        # The sum over the chains that start at this flat.
        if flat not in sums:
            total = complement_euler(normals, flat, frozenset())
            for child in flats:
                if child and child < flat:
                    total += complement_euler(normals, flat, child) * below(child)
            sums[flat] = total / (flats[flat] + len(flat) * s)
        return sums[flat]
    return below(top)


def evaluate(text, s):
    return sum(Fraction(c) * s ** e[0] for e, c in parse_expression(text, ["s"]).items())


def record_zeta(record, s):
    zeta = record["topological_zeta"]
    return evaluate(zeta["numerator"], s) / evaluate(zeta["denominator"], s)


def nonzero(rows):
    return {frozenset(row["components"]): row["euler_characteristic"] for row in rows if row["euler_characteristic"]}


class WonderfulArrangementTests(unittest.TestCase):
    def resolve(self, equation, mode, names=NAMES, **extra):
        return resolve(dict(polynomial=equation, variables=names, mode=mode, search="quick", compute="cpu",
                            zetas=["topological", "monodromy"], **extra))

    def test_examples_resolve_in_both_modes_with_the_lattice_zeta(self):
        for equation, normals in EXAMPLES.items():
            projective = complement_euler(normals, frozenset(range(len(normals))), frozenset())
            for mode in ("embedded", "intrinsic"):
                with self.subTest(equation=equation, mode=mode):
                    record = self.resolve(equation, mode)
                    self.assertEqual(record["status"], "resolved")
                    if mode == "intrinsic" or equation == "x*y*z*t*(x+y+z)*(y+z+t)":
                        self.assertEqual(record["engine"], WONDERFUL_ENGINE)
                    self.assertEqual(record["dual_complex"]["status"], "complete")
                    self.assertEqual(record_zeta(record, Fraction(0)), 1)
                    for s in POINTS:
                        self.assertEqual(record_zeta(record, s), lattice_zeta(normals, s))
                    # The Milnor fibre is a cyclic cover of the projective complement.
                    self.assertEqual(record["monodromy_zeta"]["milnor_fiber_euler_characteristic"],
                                     len(normals) * projective)
                    self.assertEqual(dual_complex(record), record["dual_complex"])
                    # A saved monodromy zeta would also repeat the unbounded search for nearby strata.
                    saved = {k: v for k, v in record.items() if k not in ("monodromy_zeta", "monodromy_check")}
                    replay = replay_zetas(dict(record=saved, zetas=["topological"]))
                    self.assertEqual(replay["topological_zeta"]["expression"],
                                     record["topological_zeta"]["expression"])

    def test_nested_set_complex(self):
        normals = EXAMPLES["x*y*z*t*(x+y)"]
        flats = {flat: r for flat, r in lattice(normals).items() if r >= 2}
        record = self.resolve("x*y*z*t*(x+y)", "intrinsic")
        complex_ = record["dual_complex"]
        # One vertex for each flat of rank at least two and each hyperplane in it.
        self.assertEqual(len(complex_["vertices"]), sum(len(flat) for flat in flats))
        chains = sum(1 for j in range(len(normals)) for a, b in combinations(flats, 2)
                     if j in a and j in b and (a < b or b < a))
        edges = [c for c in complex_["cells"] if c["dimension"] == 1]
        self.assertEqual(len(edges), chains)
        # Each vertex is a branch of an exceptional divisor on a sheet meeting the owned part of a chart.
        branches = {d["id"] for chart in record["charts"] for d in chart["exceptional"]}
        self.assertEqual(branches, {v["id"] for v in complex_["vertices"]})
        for cell in complex_["cells"]:
            self.assertEqual(len({v.split(".")[1] for v in cell["vertices"]}), 1)
            if cell["dimension"] >= 2:
                ids = {c["id"] for c in complex_["cells"]}
                self.assertTrue(set(cell["faces"]) <= ids)
        embedded = _construction(parse("x*y*z*t*(x+y)", NAMES, bounded=False), NAMES, "embedded")
        self.assertEqual([step["ideal"] for step in embedded["steps"]], [NAMES, ["y", "x"]])
        self.assertEqual(embedded["dual_complex"]["cells"],
                         [dict(id="C1", dimension=1, vertices=["E1", "E2"], faces=["E1", "E2"])])

    def test_charts_pass_the_independent_atlas_verifier(self):
        for equation in EXAMPLES:
            poly = parse(equation, NAMES, bounded=False)
            for mode in ("embedded", "intrinsic"):
                with self.subTest(equation=equation, mode=mode):
                    proof = _construction(poly, NAMES, mode)
                    charts = atlas.from_json(proof["atlas"], native=True)
                    self.assertEqual(atlas.to_json(charts), proof["atlas"])
                    checked = atlas.outputs(charts, 4, complex=False, integrals=True)
                    self.assertEqual(nonzero(checked["strata"]), nonzero(proof["strata"]))
                    if mode == "intrinsic":
                        atlas.outputs(charts, 4, complex=False, intrinsic=True, integrals=False)
                    # Without its last chart the cover misses part of the fibre.
                    recount = atlas.outputs(atlas.from_json(proof["atlas"][:-1], native=True), 4, complex=False)
                    self.assertNotEqual(nonzero(recount["strata"]), nonzero(proof["strata"]))

    def test_chart_maps_pull_back_the_equation(self):
        unit = f"(-{2**131 + 3}/17)"
        cases = (("x*y*z*t*(x+y+z)*(y+z+t)", "embedded"),
                 (f"{unit}*x*y*z*t*(3*x-{2**131}*t)*(7*y+11*z)", "intrinsic"))
        for equation, mode in cases:
            poly = parse(equation, NAMES, bounded=False)
            proof = _construction(poly, NAMES, mode)
            self.assertIsNotNone(proof)
            source = _read_polynomial(equation.replace(" ", ""), tuple(NAMES), True)
            for owned, shown in zip(proof["atlas"], proof["charts"], strict=True):
                with self.subTest(equation=equation, chart=shown["id"]):
                    coords = tuple(owned["coordinates"])
                    images = {native.Symbol(v): _read_polynomial(owned["map"][v], coords, True) for v in NAMES}
                    total = _read_polynomial(shown["strict_transform"], coords, True)
                    divisors = shown.get("ambient_components", shown["exceptional"])
                    for divisor in divisors:
                        total = total * _read_polynomial(divisor["equation"], coords, True) ** divisor[
                            "total_multiplicity"]
                    self.assertEqual(source.xreplace(images), total)

    def test_saved_records_replay_and_reject_changes(self):
        record = self.resolve(f"x*y*z*t*(x+{2**140}*y)", "intrinsic")
        self.assertEqual(record["engine"], WONDERFUL_ENGINE)
        self.assertEqual(dual_complex(record), record["dual_complex"])
        archived = {key: record[key] for key in ("status", "mode", "variables", "polynomial", "atlas")}
        self.assertEqual(dual_complex(archived), record["dual_complex"])
        changes = []
        broken = deepcopy(record)
        broken["atlas"][3]["map"]["x"] += "+u2^7"
        changes.append(broken)
        changes.append(dict(record, atlas=record["atlas"][:-1]))
        broken = deepcopy(record)
        broken["steps"] = broken["steps"][:-1]
        changes.append(broken)
        broken = deepcopy(record)
        broken["charts"][0]["strict_transform"] = "1"
        changes.append(broken)
        for broken in changes:
            with self.assertRaises(InvalidChart):
                dual_complex(broken)
            with self.assertRaises(InvalidChart):
                replay_zetas(dict(record={k: v for k, v in broken.items() if k != "monodromy_zeta"},
                                  zetas=["topological"]))
        moved = dict(record, polynomial=f"x*y*z*t*(x+{2**140 + 1}*y)")
        with self.assertRaises(InvalidChart):
            dual_complex(moved)

    def test_command_line_reports_the_same_record(self):
        root = Path(__file__).resolve().parents[1]
        output = subprocess.run([str(root / "atlas"), "resolve", "x*y*z*t*(x+y)", "--vars", "x,y,z,t",
                                 "--mode", "intrinsic", "--quick", "--compute", "cpu", "--json"],
                                capture_output=True, text=True, check=True, cwd=root, timeout=300).stdout
        cli = json.loads(output)
        record = self.resolve("x*y*z*t*(x+y)", "intrinsic")
        self.assertEqual(cli["engine"], WONDERFUL_ENGINE)
        self.assertEqual((cli["atlas"], cli["dual_complex"]), (record["atlas"], record["dual_complex"]))

    def test_declines_other_germs(self):
        for equation, names in (("x*y*z*t", NAMES), ("x^2*y*z*t*(x+y)", NAMES), ("x*y*z*(x+y+z)*(x-y)", NAMES),
                                ("x*y*z*t*(x+y)+x^6", NAMES), ("x*y*z*t*(x^2+y^2)", NAMES),
                                ("*".join(f"(x+{k}*y+{k*k}*z+{k**3}*t)" for k in range(13)), NAMES)):
            with self.subTest(equation=equation):
                self.assertIsNone(_construction(parse(equation, names, bounded=False), names, "intrinsic"))
        # The intrinsic model of seven hyperplanes in general position in six coordinates needs too many charts.
        # Its embedded model is the blowup of the origin.
        six = list("xyztuv")
        generic = parse("x*y*z*t*u*v*(x+y+z+t+u+v)", six, bounded=False)
        self.assertIsNone(_construction(generic, six, "intrinsic"))
        self.assertEqual(len(_construction(generic, six, "embedded")["charts"]), 6)


if __name__ == "__main__":
    unittest.main()
