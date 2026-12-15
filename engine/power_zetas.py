"""Integrate coordinate powers using the resolution of their common coefficient."""
from time import monotonic

from .monodromy import (_decode_factors, _nearby_strata, _quotient, _request, acampo_strata,
                         factor_rows, numerical_rows, stratum_rows, NEARBY_STOPPED)
from .point_geometry import encode_terms
from .polynomial import InputError, LimitError, format_poly, integer_from_decimal, integer_text
from .resolution_zetas import with_pole_check
from .separated_zetas import _checked_table, _resolve_block, _table
from .strata import InvalidZetaCertificate
from .topological import reduce_terms

ENGINE = "power-fibre"
METHOD = "Integration of coordinate powers over the resolution of a mixed coefficient"


def _block(poly, names):
    return _request("zeta_power_base", width=len(names), terms=encode_terms(poly))


def _integrate(poly, names, block, part, twist, *, nearby=False):
    if not block:
        raise InvalidZetaCertificate("The polynomial has no matching power fibre.")
    variables = [names[i] for i in block["axes"]]
    local, stopped = [], False
    try:
        coefficient, (data, strata) = _checked_table(block, part, variables)
        if nearby:
            _, origin, _ = acampo_strata(data, strata)
            local, stopped = _nearby_strata(coefficient, variables, data, strata, origin)
        base = dict(terms=encode_terms(coefficient), axes=block["axes"],
                    data=numerical_rows(data), strata=stratum_rows(strata),
                    nearby_factors=[factor_rows(item["factors"]) for item in local])
        result = _request("zeta_power_fibre", width=len(names), terms=encode_terms(poly),
                          twist=integer_text(twist), base=base, nearby=nearby)
    except InvalidZetaCertificate:
        raise
    except (InputError, TypeError, KeyError, IndexError, AttributeError) as error:
        raise InvalidZetaCertificate(f"Invalid coefficient of the mixed term. {error}") from None
    return result, local, stopped


def _outputs(poly, names, block, part, kinds):
    combined, local, stopped = _integrate(poly, names, block, part, 1, nearby="monodromy" in kinds)
    result = {}
    if "monodromy" in kinds:
        ac = combined["monodromy"]
        product = _request("acampo", rows=ac)
        factors = _decode_factors(product["factors"])
        nearby, _ = _nearby_strata(poly, names, [], [], factors, compositions=False)
        unit = _decode_factors(_request("acampo", rows=combined["unit"])["factors"])
        nearby.append(dict(model="constant transverse type", parameters=part["variables"],
                           coordinates=[v for v in names if v not in part["variables"]],
                           factors=unit, expression=_quotient(unit)))
        for witness, rows in zip(local, combined["nearby"], strict=True):
            values = _decode_factors(rows)
            nearby.append(dict(model="power fibre over a coefficient stratum", stratum=witness,
                               variables=part["variables"], factors=values, expression=_quotient(values)))
        result["monodromy_zeta"] = {
            "status": "computed", "variable": "T", "method": METHOD, "resolution_engine": ENGINE,
            "convention": "prod_q det(I - T*h^* | H^q(F_0; Q))^((-1)^(q+1))",
            "formula": "A'Campo coefficients from the exact order lattices of the power fibre",
            "expression": _quotient(factors), "factors": factors, "nearby_strata": nearby,
            "contributions": [dict(multiplicity=integer_from_decimal(n), euler_characteristic=integer_from_decimal(c))
                              for n, c in ac],
            "milnor_fiber_euler_characteristic": integer_from_decimal(product["chi"])}
        if stopped:
            result["monodromy_zeta"]["nearby_search"] = {"status": "stopped", "reason": NEARBY_STOPPED}
    if "topological" in kinds:
        result["topological_zeta"] = reduce_terms(
            *_table(combined), METHOD, result.get("monodromy_zeta", {}),
            "Signed power fibre integrals with auxiliary denominator labels")
    return with_pole_check(result)


def power_record(poly, names, kinds, request):
    from .monodromy import nearby_search_limit
    from .resolve import _budget, _elapsed, quick_nearby_seconds
    from .resolution_progress import report

    block = _block(poly, names)
    if not block:
        return None
    report("Resolving the coefficient of the mixed monomial")
    budget = _budget(request)
    deadline = None if budget is None else monotonic() + 0.6 * max(0.0, budget - _elapsed())
    part = _resolve_block(block, names, request, deadline)
    if part is None:
        return None
    try:
        if request.get("search") == "quick":
            with nearby_search_limit(monotonic() + quick_nearby_seconds(request)):
                outputs = _outputs(poly, names, block, part, kinds)
        else:
            outputs = _outputs(poly, names, block, part, kinds)
    except (InvalidZetaCertificate, LimitError):
        return None
    return {
        "schema_version": 1, "engine": ENGINE, "status": "zetas_computed",
        "summary": "Computed local zeta functions by integrating over a resolved coefficient.",
        "polynomial": format_poly(poly, names), "variables": names, "origin": [0] * len(names),
        "mode": "embedded", "base_field": "Q", "geometric_field": "algebraic closure of Q",
        "charts": [], "steps": [], "power_certificate": {"base": part},
        "dual_complex": {"status": "unavailable", "convention": "Exceptional divisor over the origin.",
                         "reason": "The certificate resolves the coefficient of the mixed term.",
                         "vertices": [], "cells": []}, **outputs}


def _base(record):
    proof = record.get("power_certificate")
    if (record.get("mode") != "embedded" or record.get("engine") != ENGINE
            or record.get("status") != "zetas_computed" or not isinstance(proof, dict)
            or any(key in record for key in ("embedded_companion", "contact_certificate",
                                              "pencil_certificate", "fibre_certificate", "sum_certificate"))
            or record.get("origin", [0] * len(record["variables"])) != [0] * len(record["variables"])):
        raise InvalidZetaCertificate("Invalid power fibre certificate.")
    return proof.get("base")


def replay_power(record, poly, kinds):
    names = record["variables"]
    return _outputs(poly, names, _block(poly, names), _base(record), kinds)


def twisted_terms(record, poly, twist):
    names = record["variables"]
    rows, _, _ = _integrate(poly, names, _block(poly, names), _base(record), twist)
    return _table(rows)
