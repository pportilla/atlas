"""Cross-check arrangement incidence, fibre integration and saved projections."""

from copy import deepcopy
import unittest

from engine import atlas
from engine.plane_arrangement import _construction
from engine.polynomial import parse
from engine.resolution_complex import dual_complex
from engine.resolution_zetas import replay_zetas
from engine.resolve import resolve
from engine.strata import InvalidChart


class PlaneArrangementTests(unittest.TestCase):
    def test_four_variable_coordinate_sheets_survive_saved_fan_replay(self):
        import sympy as sp

        names = list("xyzt")
        base = dict(zip(names, sp.symbols(names)))
        for equation, chi in (("x*y*z*t*(x+y+z+t)", -5), ("x*y*z*t*(x+y)*(z+t)", 0),
                              ("x*y*z*t*(2*x-9*t)*(3*y+5*z)", 0),
                              (f"(-2/13)*x*y*z*t*(3*x-{2**131}*t)*(7*y+11*z)", 0),
                              (f"(-3/7)*x*y*z*t*(x+{2**131}*y)", 0)):
            record = resolve(dict(polynomial=equation, variables=names, mode="embedded",
                                  search="quick", compute="cpu", monodromy=True))
            self.assertEqual(record["engine"], "hyperplane-arrangement-fan")
            self.assertEqual(record["monodromy_zeta"]["milnor_fiber_euler_characteristic"], chi)
            original = sp.sympify(equation, locals=base)
            for c in record["charts"]:
                ring = dict(zip(c["coordinates"], sp.symbols(c["coordinates"])))
                read = lambda x: sp.sympify(x, locals=ring)
                projection = {v: read(c["map"][k]) for k, v in base.items()}
                self.assertEqual(sp.expand(original.xreplace(projection) - read(c["strict_transform"])
                                           * read(c["pullback_factor"])), 0)
            self.assertEqual(dual_complex(record), record["dual_complex"])
            self.assertEqual(replay_zetas(dict(record=record, zetas=["topological"]))["topological_zeta"],
                             record["topological_zeta"])
            for key in ("charts", "atlas", "fan"):
                partial = {k: v for k, v in record.items() if k != key}
                self.assertEqual(dual_complex(partial), record["dual_complex"])
                self.assertEqual(replay_zetas(dict(record=partial, zetas=["monodromy"]))["monodromy_zeta"],
                                 record["monodromy_zeta"])
            for key, value in (("factors", list(reversed(record["input_divisor"]["factors"]))),
                               ("unit_at_origin", "11"), ("reduced_equation", "1")):
                broken = dict(record, input_divisor=dict(record["input_divisor"], **{key: value}))
                with self.assertRaises(InvalidChart):
                    dual_complex(broken)
                with self.assertRaises(InvalidChart):
                    replay_zetas(dict(record=broken, zetas=["topological"]))
            for missing in ("charts", "atlas"):
                broken = deepcopy(record)
                row = broken[missing][0]
                if missing == "charts":
                    row["strict_transform_components"].pop()
                else:
                    row["components"].pop()
                with self.assertRaises(InvalidChart):
                    dual_complex(broken)

    def test_four_variable_nonreduced_weights_and_named_chart_provenance(self):
        for polynomial, exceptional_order, strict_orders in (
                ("(-3/5)*x*y*z*t*(x+y)^2", 4, [1, 1, 1, 1, 2]),
                ("(-13/7)*x^2*y*z^3*t*(5*x+2*y)^4", 7, [1, 1, 2, 3, 4]),
                ("(x*y*z*t*(x+y))^2", 6, [2, 2, 2, 2, 2])):
            record = resolve(dict(polynomial=polynomial, variables=list("xyzt"), mode="embedded",
                                  search="quick", compute="cpu", monodromy=True))
            self.assertEqual(record["status"], "resolved")
            rows = record["topological_zeta"]["numerical_data"]
            self.assertEqual([r["multiplicity"] for r in rows if r["component"] == "E1"], [exceptional_order])
            self.assertEqual(sorted(r["multiplicity"] for r in rows if r["component"].startswith("S")), strict_orders)
            self.assertEqual(replay_zetas(dict(record=record, zetas=["topological"]))["topological_zeta"],
                             record["topological_zeta"])
            broken = deepcopy(record)
            broken["charts"][0]["strict_transform"] = "1"
            for claimed in ("verified-monomial-modification", None):
                broken["engine"] = claimed
                with self.assertRaises(InvalidChart):
                    dual_complex(broken)

    def test_chart_verifier_recovers_arrangement_strata(self):
        for equation, expected_steps, expected_chi in (
            ("x*y*z*(x+y+z)", 1, 4),
            ("x*y*z*(x+y)", 2, 0),
            ("x*y*z*(x-y)*(y-z)*(x-z)", 5, 12),
        ):
            with self.subTest(equation=equation):
                record = resolve(
                    dict(
                        polynomial=equation,
                        variables=list("xyz"),
                        search="quick",
                        compute="cpu",
                        mode="embedded",
                        monodromy=True,
                    )
                )
                self.assertEqual(record["engine"], "central-plane-arrangement")
                self.assertEqual(len(record["steps"]), expected_steps)
                self.assertEqual(record["monodromy_zeta"]["milnor_fiber_euler_characteristic"], expected_chi)
                # Independently check every Jacobian, and integrate on the disjoint affine pieces.
                charts = atlas.from_json(record["atlas"], native=True)
                self.assertEqual(atlas.to_json(charts), record["atlas"])
                checked = atlas.outputs(charts, 3, complex=False, integrals=True)

                def nonzero(rows):
                    return {
                        frozenset(row["components"]): row["euler_characteristic"]
                        for row in rows
                        if row["euler_characteristic"]
                    }

                self.assertEqual(nonzero(checked["strata"]), nonzero(record["topological_zeta"]["strata"]))
                replay = replay_zetas(dict(record=record, zetas=["topological"], search="quick"))
                self.assertEqual(replay["topological_zeta"], record["topological_zeta"])
                archived = {key: record[key] for key in ("status", "mode", "variables", "polynomial", "atlas")}
                self.assertEqual(dual_complex(archived), record["dual_complex"])
                partial = dict(archived, atlas=archived["atlas"][1:])
                with self.assertRaises(InvalidChart):
                    dual_complex(partial)
                broken = deepcopy(record)
                broken["atlas"][0]["map"]["x"] = "1"
                with self.assertRaises(InvalidChart):
                    replay_zetas(dict(record=broken, zetas=["topological"]))

    def test_intrinsic_boundary_contains_one_star_per_plane(self):
        record = resolve(
            dict(
                polynomial=f"x*y*z*(x+{2**140}*y+z)",
                variables=list("xyz"),
                search="quick",
                mode="intrinsic",
                compute="cpu",
            )
        )
        boundary = dual_complex(record)
        self.assertEqual(len(boundary["vertices"]), 16)
        self.assertEqual(len(boundary["cells"]), 12)
        self.assertTrue(
            all(c["vertices"][0].split(".")[1] == c["vertices"][1].split(".")[1] for c in boundary["cells"])
        )
        local = {div["id"] for chart in record["charts"] for div in chart["exceptional"]}
        self.assertEqual(local, {vertex["id"] for vertex in boundary["vertices"]})
        for chart in record["charts"]:
            for divisor in chart["exceptional"]:
                self.assertEqual(len(divisor["ideal"]), 2)
        with self.assertRaises(InvalidChart):
            dual_complex(dict(record, atlas=record["atlas"][:-1]))

    def test_pullbacks_retain_a_rational_unit_and_noncoordinate_planes(self):
        import sympy as sp

        names = list("xyz")
        x, y, z = sp.symbols(names)
        # Four rational planes with a non-coordinate triple line and a wide rational unit.
        equation = f"(-{2**137 + 1}/7)*(2*x+y)*(y+3*z)*(2*x+2*y+3*z)*(x-z)"
        original = sp.sympify(equation, locals=dict(zip(names, (x, y, z))))
        for mode in ("embedded", "intrinsic"):
            record = resolve(dict(polynomial=equation, variables=names, mode=mode, compute="cpu", search="quick"))
            self.assertEqual(record["engine"], "central-plane-arrangement")
            for chart in record["charts"]:
                with self.subTest(mode=mode, chart=chart["id"]):
                    coordinates = sp.symbols(chart["coordinates"])
                    chart_ring = dict(zip(chart["coordinates"], coordinates))
                    def expression(source):
                        return sp.sympify(source, locals=chart_ring)
                    projection = {symbol: expression(chart["map"][name]) for name, symbol in zip(names, (x, y, z))}
                    divisors = chart.get("ambient_components", chart["exceptional"])
                    factor = sp.prod(expression(d["equation"])**d["total_multiplicity"] for d in divisors)
                    difference = original.xreplace(projection) - factor * expression(chart["strict_transform"])
                    self.assertTrue(sp.Poly(difference, *coordinates).is_zero)

    def test_weights_follow_the_initial_forms_and_incident_flats(self):
        names = list("xyz")
        source = f"(-{2**149+5}/13)*(2*x+y)^2*(3*x-y)^3*(x-y)^4*(x+y+z)^5"
        request = dict(polynomial=source, variables=names, mode="embedded", compute="cpu",
                       search="quick", zetas=["topological"])
        record = resolve(request)
        self.assertEqual(record["engine"], "central-plane-arrangement")
        self.assertEqual(record["multiplicity"], 14)
        proof = _construction(parse(source, names, bounded=False), names, "embedded")
        self.assertEqual(record["input_divisor"], proof["input_divisor"])
        self.assertIsNone(_construction(parse(source, names, bounded=False), names, "intrinsic"))
        orders = {r["component"]: r["multiplicity"] for r in record["topological_zeta"]["numerical_data"]}
        self.assertEqual((orders["E1"], orders["E2"]), (14, 9))
        self.assertEqual(sorted(v for k, v in orders.items() if k.startswith("S")), [2, 3, 4, 5])
        self.assertEqual(len(record["steps"]), 2)
        for chart in record["atlas"]:
            for c in chart["components"]:
                self.assertEqual(c["multiplicity"], orders[c["id"]])
        self.assertEqual(dual_complex(record), record["dual_complex"])
        saved = {k: record[k] for k in ("status", "mode", "variables", "polynomial", "atlas")}
        self.assertEqual(dual_complex(saved), record["dual_complex"])
        self.assertEqual(replay_zetas(dict(record=record, zetas=["topological"]))["topological_zeta"],
                         record["topological_zeta"])
        for field in ("multiplicity", "input_divisor", "atlas", "charts"):
            broken = deepcopy(record)
            if field == "multiplicity":
                broken[field] += 1
            elif field == "input_divisor":
                broken[field]["factors"][0]["multiplicity"] += 1
            elif field == "charts":
                broken[field][0]["strict_transform"] = "1"
            else:
                broken[field][0]["components"][0]["multiplicity"] += 1
            with self.assertRaises(InvalidChart):
                dual_complex(broken)

    def test_weighted_chart_pullbacks_in_both_constructions(self):
        from engine import native_polynomial as native
        from engine.atlas import _read_polynomial

        unit = f"(-{2**131 + 3}/17)"
        for names, equation in ((list("xyz"), f"{unit}*(2*x+y)^2*(x-y)^3*(3*x+y)*(2*y+z)^2"),
                                (list("xyzt"), f"{unit}*x^2*y*z^2*t*(x+y+z)^2*(y+z+t)")):
            poly = parse(equation, names, bounded=False)
            proof = _construction(poly, names, "embedded")
            self.assertIsNotNone(proof)
            source = _read_polynomial(equation, tuple(names), True)
            orders = {r["component"]: r["multiplicity"] for r in proof["numerical_data"]}
            self.assertEqual(orders["E1"], 8 if len(names) == 3 else 9)
            for step in proof["steps"]:
                if "hyperplanes" in step:
                    self.assertEqual(orders[step["id"]], sum(orders[h] for h in step["hyperplanes"]))
            for owned, shown in zip(proof["atlas"], proof["charts"], strict=True):
                coords = tuple(owned["coordinates"])
                images = {native.Symbol(v): _read_polynomial(owned["map"][v], coords, True) for v in names}
                total = _read_polynomial(shown["strict_transform"], coords, True)
                for component in owned["components"]:
                    self.assertEqual(component["multiplicity"], orders[component["id"]])
                for e in shown["exceptional"]:
                    self.assertEqual(e["total_multiplicity"], orders[e["id"]])
                    total *= _read_polynomial(e["equation"], coords, True) ** e["total_multiplicity"]
                self.assertEqual(source.xreplace(images), total)

    def test_declines_nonarrangements_pencils_and_repetitions(self):
        names = list("xyz")
        for equation in (
            "x*y*(x-y)*(x+y)",
            "x^2*y*z",
            "x*y*z*(x+y+z)+x^5",
            "x*y*(z^2+x*y)",
            "x^12345678901234567890123456789+y^2",
        ):
            self.assertIsNone(_construction(parse(equation, names, bounded=False), names, "embedded"))
