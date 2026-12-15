"""Certified zeta integration in a binomial coordinate."""
from time import monotonic

from .monodromy import _decode_factors, _nearby_strata, _quotient, _request, numerical_rows, stratum_rows
from .point_geometry import decode_terms, encode_terms
from .polynomial import InputError, LimitError, format_poly, integer_from_decimal, integer_text, parse, parse_expression
from .resolution_errors import GiveUp
from .resolution_scope import resolution_scope
from .resolution_zetas import with_pole_check
from .separated_zetas import _resolve_block, _table
from .strata import InvalidZetaCertificate, rational_chart_outputs
from .topological import reduce_terms

ENGINE = "binomial-fibre"
METHOD = "Integration in a binomial coordinate over the resolved coefficient divisor"
SPLIT_METHOD = "Integration of the two order functions on a simultaneous resolution of the summands"


def _chart(chart, variables):
    coords = chart["coordinates"]
    if (chart.get("ambient_ideal") or len(coords) != len(variables) or len(set(coords)) != len(coords)
            or not isinstance(chart.get("map"), dict)):
        raise InvalidZetaCertificate("The coefficient calculation needs affine polynomial charts.")

    def terms(value):
        return encode_terms(parse_expression(value, coords))

    components = []
    for component in chart["components"]:
        ideal = component["ideal"]
        if not isinstance(ideal, list) or len(ideal) != 1:
            raise InvalidZetaCertificate("The coefficient calculation requires principal component equations.")
        components.append(dict(id=component["id"], equation=terms(ideal[0])))
    return dict(images=[terms(chart["map"][v]) for v in variables], components=components)


def _base(part, names):
    if not isinstance(part, dict) or part.get("variables") != names:
        raise InvalidZetaCertificate("The coefficient divisor needs its original base coordinates.")
    record = part.get("resolution")
    if (not isinstance(record, dict) or record.get("status") != "resolved"
            or resolution_scope(record) != "germ_at_origin" or record.get("mode") != "embedded"
            or record.get("variables") != names or record.get("polynomial") != part.get("polynomial")
            or any(key in record for key in ("embedded_companion", "contact_certificate",
                                             "sum_certificate", "fibre_certificate"))):
        raise InvalidZetaCertificate("The coefficient divisor needs its embedded resolution at the origin.")
    equation = parse(record.get("polynomial"), names, bounded=False)
    verified = rational_chart_outputs(record, equation, complex=False, replay_canonical=True)
    if verified is None:
        raise InvalidZetaCertificate("The resolution of the coefficient divisor could not be verified.")
    charts, found = verified
    return dict(terms=encode_terms(equation), charts=[_chart(c, names) for c in charts],
                data=numerical_rows(found["numerical_data"]), strata=stratum_rows(found["strata"]))


def _integrate(poly, names, proof, twist, *, nearby=False):
    if not isinstance(proof, dict):
        raise InvalidZetaCertificate("The binomial certificate is missing.")
    if "split" in proof:
        if proof["split"] != "degree" or "variable" in proof:
            raise InvalidZetaCertificate("Unknown or ambiguous summand certificate.")
        coordinates, params = names, dict(split=proof["split"])
    else:
        if proof.get("variable") not in names:
            raise InvalidZetaCertificate("The binomial certificate needs a fibre coordinate.")
        i = names.index(proof["variable"])
        coordinates, params = names[:i] + names[i+1:], dict(axis=i)
    try:
        base = _base(proof.get("base"), coordinates)
        return _request("zeta_fibre", width=len(names), terms=encode_terms(poly), **params,
                        base=base, twist=integer_text(twist), nearby=nearby)
    except InvalidZetaCertificate:
        raise
    except (GiveUp, InputError, TypeError, KeyError, IndexError, AttributeError) as error:
        raise InvalidZetaCertificate(f"Invalid coefficient resolution. {error}") from None


def _outputs(poly, names, proof, kinds):
    combined = _integrate(poly, names, proof, 1, nearby="monodromy" in kinds)
    method = SPLIT_METHOD if "split" in proof else METHOD
    results = {}
    if "monodromy" in kinds:
        rows = combined["monodromy"]
        product = _request("acampo", rows=rows)
        factors = _decode_factors(product["factors"])
        nearby, _ = _nearby_strata(poly, names, [], [], factors, compositions=False)
        variable = proof.get("variable")
        if "transverse" in combined:
            local = _decode_factors(_request("acampo", rows=combined["transverse"])["factors"])
            nearby.append(dict(model="constant transverse type", coordinates=[v for v in names if v != variable],
                               parameters=[variable], factors=local, expression=_quotient(local)))
        for branch in combined["branches"]:
            label = {"coordinate": variable, "binomial": f"binomial in {variable}"}.get(branch["kind"])
            if label is None:
                label = format_poly(decode_terms(branch["terms"]), [v for v in names if v != variable])
            local = _decode_factors([[branch["n"], "-1"]])
            nearby.append(dict(model="smooth component", component=label,
                               multiplicity=integer_from_decimal(branch["n"]), factors=local,
                               expression=_quotient(local)))
        results["monodromy_zeta"] = {
            "status": "computed", "variable": "T", "method": method, "resolution_engine": ENGINE,
            "convention": "prod_q det(I - T*h^* | H^q(F_0; Q))^((-1)^(q+1))",
            "formula": "A'Campo coefficients from the exact order lattices of the binomial integral",
            "expression": _quotient(factors), "factors": factors, "nearby_strata": nearby,
            "contributions": [dict(multiplicity=integer_from_decimal(n), euler_characteristic=integer_from_decimal(c))
                              for n, c in rows],
            "milnor_fiber_euler_characteristic": integer_from_decimal(product["chi"])}
    if "topological" in kinds:
        results["topological_zeta"] = reduce_terms(
            *_table(combined), method, results.get("monodromy_zeta", {}),
            "Signed binomial integration terms with auxiliary denominator labels")
    with_pole_check(results)
    if results.get("monodromy_check", {}).get("status") == "unresolved":
        # A second projection can reveal other nearby strata. Retain the
        # original integral and replay the extra transverse checks by value.
        from .fan_zetas import fan_record
        fan = fan_record(poly, names, ["monodromy"])
        if fan is not None:
            nearby.extend(row for row in fan["monodromy_zeta"]["nearby_strata"]
                          if row["model"] == "transverse Newton factors")
            del results["monodromy_check"]
            with_pole_check(results)
    return results


def fibre_record(poly, names, kinds, request):
    from .resolve import _budget, _elapsed
    from .resolution_progress import report
    try:
        choices = _request("zeta_fibres", width=len(names), terms=encode_terms(poly))
    except (InputError, LimitError):
        return None
    if not choices:
        return None
    budget = _budget(request)
    # This optional projection must leave time for a direct resolution
    # when its coefficient divisor is harder than the original germ.
    deadline = monotonic() + (5.0 if budget is None else 0.6 * max(0.0, budget - _elapsed()))
    for choice in choices:
        axis = choice.get("axis")
        if "split" in choice:
            report("Resolving the product of the summands")
            proof = dict(split=choice["split"])
            summary = "Computed local zeta functions on a simultaneous resolution of two summands."
        else:
            report(f"Resolving the coefficient divisor for {names[axis]}")
            proof = dict(variable=names[axis])
            summary = f"Computed local zeta functions by integrating in {names[axis]}."
        block = dict(terms=choice["terms"], axes=[i for i in range(len(names)) if i != axis], monomial=False)
        # A simultaneous resolution can still have the original dimension.
        # Limit the speculative search when a direct fan might be faster.
        attempt = deadline if axis is not None else min(deadline, monotonic() + 1.5)
        part = _resolve_block(block, names, request, attempt)
        if part is None:
            continue
        proof["base"] = part
        try:
            outputs = _outputs(poly, names, proof, kinds)
        except (InvalidZetaCertificate, LimitError):
            continue
        return {"schema_version": 1, "engine": ENGINE, "status": "zetas_computed",
                "summary": summary,
                "polynomial": format_poly(poly, names), "variables": names, "origin": [0] * len(names),
                "mode": "embedded", "base_field": "Q", "geometric_field": "algebraic closure of Q",
                "charts": [], "steps": [], "fibre_certificate": proof,
                "dual_complex": {"status": "unavailable", "convention": "Exceptional divisor over the origin.",
                                 "reason": "The certificate resolves the coefficient divisor.",
                                 "vertices": [], "cells": []}, **outputs}
    return None


def _proof(record):
    if (record.get("mode") != "embedded" or record.get("engine") != ENGINE
            or record.get("status") != "zetas_computed" or "embedded_companion" in record
            or "contact_certificate" in record or "sum_certificate" in record
            or record.get("origin", [0]*len(record["variables"])) != [0]*len(record["variables"])):
        raise InvalidZetaCertificate("Invalid binomial integration certificate.")
    return record.get("fibre_certificate")


def replay_fibre(record, poly, kinds):
    return _outputs(poly, record["variables"], _proof(record), kinds)


def twisted_terms(record, poly, twist):
    return _table(_integrate(poly, record["variables"], _proof(record), twist))
