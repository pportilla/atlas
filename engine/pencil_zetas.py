"""Present and replay a native integral over projective directions."""
import json

from .monodromy import _decode_factors, _nearby_strata, _quotient, _request
from .point_geometry import encode_terms
from .polynomial import InputError, LimitError, format_poly, integer_from_decimal, integer_text
from .resolution_zetas import with_pole_check
from .separated_zetas import _table
from .strata import InvalidZetaCertificate
from .topological import reduce_terms

ENGINE = "projective-pencil"
METHOD = "Integration over a projective pencil with isolated angular critical points"


def _integrate(poly, names, twist):
    return _request("zeta_pencil", width=len(names), terms=encode_terms(poly), twist=integer_text(twist))


def _outputs(poly, names, rows, kinds):
    result = {}
    if "monodromy" in kinds:
        ac = rows["monodromy"]
        product = _request("acampo", rows=ac)
        factors = _decode_factors(product["factors"])
        nearby, _ = _nearby_strata(poly, names, [], [], factors, compositions=False)
        result["monodromy_zeta"] = {
            "status": "computed", "variable": "T", "method": METHOD, "resolution_engine": ENGINE,
            "convention": "prod_q det(I - T*h^* | H^q(F_0; Q))^((-1)^(q+1))",
            "formula": "A'Campo coefficients from the exact order lattices of the projective pencil",
            "expression": _quotient(factors), "factors": factors, "nearby_strata": nearby,
            "contributions": [dict(multiplicity=integer_from_decimal(n), euler_characteristic=integer_from_decimal(c))
                              for n, c in ac],
            "milnor_fiber_euler_characteristic": integer_from_decimal(product["chi"])}
    if "topological" in kinds:
        result["topological_zeta"] = reduce_terms(
            *_table(rows), METHOD, result.get("monodromy_zeta", {}),
            "Signed projective pencil integrals with auxiliary denominator labels")
    return with_pole_check(result)


def pencil_record(poly, names, kinds):
    try:
        combined = _integrate(poly, names, 1)
    except (InputError, LimitError):
        return None
    if not combined:
        return None
    return {
        "schema_version": 1, "engine": ENGINE, "status": "zetas_computed",
        "summary": "Computed local zeta functions by integrating over projective directions.",
        "polynomial": format_poly(poly, names), "variables": names, "origin": [0] * len(names),
        "mode": "embedded", "base_field": "Q", "geometric_field": "algebraic closure of Q",
        "charts": [], "steps": [], "pencil_certificate": combined["certificate"],
        "dual_complex": {"status": "unavailable", "convention": "Exceptional divisor over the origin.",
                         "reason": "The projective pencil integral does not store a resolution atlas.",
                         "vertices": [], "cells": []}, **_outputs(poly, names, combined, kinds)}


def _verify(record, poly, twist):
    if (record.get("mode") != "embedded" or record.get("engine") != ENGINE
            or record.get("status") != "zetas_computed" or "embedded_companion" in record
            or any(key in record for key in ("contact_certificate", "fibre_certificate", "sum_certificate"))
            or record.get("origin", [0] * len(record["variables"])) != [0] * len(record["variables"])):
        raise InvalidZetaCertificate("Invalid projective pencil record.")
    try:
        combined = _integrate(poly, record["variables"], twist)
        proved = (combined and json.dumps(combined["certificate"], sort_keys=True) ==
                  json.dumps(record.get("pencil_certificate"), sort_keys=True))
    except (InputError, LimitError, TypeError, ValueError):
        proved = False
    if not proved:
        raise InvalidZetaCertificate("The projective pencil certificate could not be verified.")
    return combined


def replay_pencil(record, poly, kinds):
    return _outputs(poly, record["variables"], _verify(record, poly, 1), kinds)


def twisted_terms(record, poly, twist):
    return _table(_verify(record, poly, twist))
