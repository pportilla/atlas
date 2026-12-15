"""Present signed integrals with a recomputable native certificate."""
from dataclasses import dataclass
import json

from .monodromy import _decode_factors, _nearby_strata, _quotient, _request
from .point_geometry import decode_terms, encode_terms
from .polynomial import InputError, LimitError, format_poly, integer_from_decimal, integer_text
from .resolution_zetas import with_pole_check
from .separated_zetas import _table
from .strata import InvalidZetaCertificate
from .topological import reduce_terms


def _witness(item, names, number):
    factors = _decode_factors(_request("acampo", rows=item["monodromy"])["factors"])
    row = dict(model=item["model"], factors=factors, expression=_quotient(factors))
    if "axes" in item:
        coordinates = [names[i] for i in item["axes"]]
        row.update(coordinates=coordinates, parameters=[v for v in names if v not in coordinates])
    if "equation" in item:
        row.update(component=f"S{number}", equation=format_poly(decode_terms(item["equation"]), names),
                   multiplicity=integer_from_decimal(item["multiplicity"]))
    return row


@dataclass(frozen=True)
class AngularIntegral:
    operation: str
    certificate: str
    engine: str
    method: str
    label: str
    directions: str

    def _integrate(self, poly, names, twist, kinds):
        return _request(self.operation, width=len(names), terms=encode_terms(poly),
                        twist=integer_text(twist), nearby="monodromy" in kinds)

    def _outputs(self, poly, names, rows, kinds):
        result = {}
        if "monodromy" in kinds:
            ac = rows["monodromy"]
            product = _request("acampo", rows=ac)
            factors = _decode_factors(product["factors"])
            nearby, _ = _nearby_strata(poly, names, [], [], factors, compositions=False)
            nearby.extend(_witness(item, names, i) for i, item in enumerate(rows.get("nearby", []), 1))
            result["monodromy_zeta"] = {
                "status": "computed", "variable": "T", "method": self.method, "resolution_engine": self.engine,
                "convention": "prod_q det(I - T*h^* | H^q(F_0; Q))^((-1)^(q+1))",
                "formula": f"A'Campo coefficients from the exact order lattices of the {self.label}",
                "expression": _quotient(factors), "factors": factors, "nearby_strata": nearby,
                "contributions": [dict(multiplicity=integer_from_decimal(n), euler_characteristic=integer_from_decimal(c))
                                  for n, c in ac],
                "milnor_fiber_euler_characteristic": integer_from_decimal(product["chi"])}
        if "topological" in kinds:
            result["topological_zeta"] = reduce_terms(
                *_table(rows), self.method, result.get("monodromy_zeta", {}),
                f"Signed {self.label} integrals with auxiliary denominator labels")
        return with_pole_check(result)

    def record(self, poly, names, kinds):
        try:
            combined = self._integrate(poly, names, 1, kinds)
        except (InputError, LimitError):
            return None
        if not combined:
            return None
        return {
            "schema_version": 1, "engine": self.engine, "status": "zetas_computed",
            "summary": f"Computed local zeta functions by integrating over {self.directions}.",
            "polynomial": format_poly(poly, names), "variables": names, "origin": [0] * len(names),
            "mode": "embedded", "base_field": "Q", "geometric_field": "algebraic closure of Q",
            "charts": [], "steps": [], self.certificate: combined["certificate"],
            "dual_complex": {"status": "unavailable", "convention": "Exceptional divisor over the origin.",
                             "reason": f"The {self.label} integral does not store a resolution atlas.",
                             "vertices": [], "cells": []}, **self._outputs(poly, names, combined, kinds)}

    def _verify(self, record, poly, twist, kinds):
        certificates = {key for key in record if key.endswith("_certificate")}
        if (record.get("mode") != "embedded" or record.get("engine") != self.engine
                or record.get("status") != "zetas_computed" or "embedded_companion" in record
                or certificates != {self.certificate}
                or record.get("origin", [0] * len(record["variables"])) != [0] * len(record["variables"])):
            raise InvalidZetaCertificate(f"Invalid {self.label} record.")
        try:
            combined = self._integrate(poly, record["variables"], twist, kinds)
            proved = (combined and json.dumps(combined["certificate"], sort_keys=True) ==
                      json.dumps(record.get(self.certificate), sort_keys=True))
        except (InputError, LimitError, TypeError, ValueError):
            proved = False
        if not proved:
            raise InvalidZetaCertificate(f"The {self.label} certificate could not be verified.")
        return combined

    def replay(self, record, poly, kinds):
        return self._outputs(poly, record["variables"], self._verify(record, poly, 1, kinds), kinds)

    def twisted_terms(self, record, poly, twist):
        return _table(self._verify(record, poly, twist, ()))
