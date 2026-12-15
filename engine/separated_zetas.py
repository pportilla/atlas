"""Compose local zeta functions from verified coordinate summands."""
from time import monotonic

from .monodromy import (_decode_factors, _nearby_strata, _quotient, _request, acampo_strata,
                         factor_rows, numerical_rows, stratum_rows, NEARBY_STOPPED)
from .point_geometry import decode_terms, encode_terms
from .polynomial import InputError, LimitError, format_poly, integer_from_decimal, integer_text, parse
from .resolution_zetas import with_pole_check
from .strata import InvalidZetaCertificate, resolution_strata
from .topological import reduce_terms

ENGINE = "separated-sum"
METHOD = "Integration over the product of embedded resolutions of the coordinate summands"


def _table(rows):
    data = [{"component": row["component"], "multiplicity": integer_from_decimal(row["n"]),
             "nu": integer_from_decimal(row["nu"]), **({"auxiliary": True} if row.get("auxiliary") else {})}
            for row in rows["data"]]
    strata = [{"components": labels, "euler_characteristic": integer_from_decimal(chi)}
              for labels, chi in rows["strata"]]
    return data, strata


def _resolve_block(block, names, request, deadline):
    from .resolve_cli import run_job
    axes = [names[i] for i in block["axes"]]
    equation = format_poly(decode_terms(block["terms"]), axes)
    part = {"variables": axes, "polynomial": equation}
    if block["monomial"]:
        return part
    # A speculative solve has its own supervisor and cannot consume the
    # entire budget of a quick request. An exhaustive request can resolve
    # the smaller blocks exhaustively. Neither needs a nearby search here.
    options = dict(part, mode="embedded", compute=request.get("compute"), zetas=["topological"],
                   search=request.get("search", "exhaustive"))
    if deadline is not None:
        remaining = deadline - monotonic()
        if remaining <= 0:
            return None
        options.update(search="quick", seconds=remaining)
    status, record = run_job(options)
    if status != 200 or record.get("status") != "resolved" or not record.get("atlas") and not record.get("charts"):
        return None
    if "contact_certificate" in record or "sum_certificate" in record:
        return None
    # Save the geometric evidence. A replay derives the integral from
    # this evidence and the original polynomial of the block.
    part["resolution"] = {k: v for k, v in record.items()
                          if k not in ("topological_zeta", "monodromy_zeta", "monodromy_check", "execution")}
    return part


def _checked_table(block, part, variables):
    from .resolution_scope import resolution_scope
    if not isinstance(part, dict) or part.get("variables") != variables:
        raise InvalidZetaCertificate("A separated summand needs its original coordinate block.")
    poly = parse(part.get("polynomial"), variables, bounded=False)
    if block["monomial"]:
        if "resolution" in part:
            raise InvalidZetaCertificate("Unexpected chart evidence on a coordinate monomial.")
        return poly, _table(block)
    record = part.get("resolution")
    if (not isinstance(record, dict) or record.get("status") != "resolved"
            or resolution_scope(record) != "germ_at_origin" or record.get("mode") != "embedded"
            or record.get("variables") != variables or "embedded_companion" in record
            or "contact_certificate" in record or "sum_certificate" in record
            or not (record.get("atlas") or record.get("charts"))):
        raise InvalidZetaCertificate("A separated summand needs its embedded resolution at the origin.")
    if record.get("polynomial") != part.get("polynomial"):
        raise InvalidZetaCertificate("The saved summand disagrees with its resolution.")
    verified = resolution_strata(record, poly, strict=True)
    if verified is None:
        raise InvalidZetaCertificate("The embedded strata of a separated summand could not be verified.")
    data, strata, _ = verified
    return poly, (data, strata)


def _integrate(poly, names, blocks, parts, *, nearby, twist=1):
    if not isinstance(parts, list) or not blocks or len(parts) != len(blocks):
        raise InvalidZetaCertificate("The separated sum needs the full list of its coordinate blocks.")
    summands, witnesses = [], []
    stopped = False
    for block, part in zip(blocks, parts):
        variables = [names[i] for i in block["axes"]]
        germ, (data, strata) = _checked_table(block, part, variables)
        local = []
        if nearby:
            _, origin, _ = acampo_strata(data, strata)
            local, limited = _nearby_strata(germ, variables, data, strata, origin)
            stopped |= limited
        witnesses.append(local)
        summands.append(dict(axes=block["axes"], terms=encode_terms(germ), data=numerical_rows(data),
                             strata=stratum_rows(strata), nearby_factors=[factor_rows(r["factors"]) for r in local]))
    try:
        combined = _request("zeta_sum", width=len(names), terms=encode_terms(poly), summands=summands,
                            twist=integer_text(twist))
    except InputError as error:
        raise InvalidZetaCertificate(str(error)) from None
    return combined, witnesses, stopped


def _outputs(poly, names, blocks, parts, kinds):
    combined, witnesses, stopped = _integrate(poly, names, blocks, parts, nearby="monodromy" in kinds)
    results = {}
    if "monodromy" in kinds:
        rows = combined["monodromy"]
        product = _request("acampo", rows=rows)
        factors = _decode_factors(product["factors"])
        # Keep the more specific direct witnesses (for example a transverse
        # Hessian). The expensive composition search ran on the blocks.
        nearby, _ = _nearby_strata(poly, names, [], [], factors, compositions=False)
        for row in combined["nearby"]:
            choices = []
            for part, local, index in zip(parts, witnesses, row["indices"], strict=True):
                choices.append({"variables": part["variables"],
                                "stratum": local[index] if index >= 0 else {"model": "origin"}})
            local = _decode_factors(row["factors"])
            nearby.append({"model": "product of summand strata", "summands": choices,
                           "factors": local, "expression": _quotient(local)})
        results["monodromy_zeta"] = {
            "status": "computed", "variable": "T", "method": METHOD, "resolution_engine": ENGINE,
            "convention": "prod_q det(I - T*h^* | H^q(F_0; Q))^((-1)^(q+1))",
            "formula": "Thom-Sebastiani tensor product of the reduced Milnor characters",
            "expression": _quotient(factors), "factors": factors, "nearby_strata": nearby,
            "contributions": [dict(multiplicity=integer_from_decimal(n), euler_characteristic=integer_from_decimal(c))
                              for n, c in rows],
            "milnor_fiber_euler_characteristic": integer_from_decimal(product["chi"])}
        if stopped:
            results["monodromy_zeta"]["nearby_search"] = {"status": "stopped", "reason": NEARBY_STOPPED}
    if "topological" in kinds:
        results["topological_zeta"] = reduce_terms(
            *_table(combined), METHOD, results.get("monodromy_zeta", {}),
            "Signed integration terms for a separated sum, with auxiliary denominator labels")
    return with_pole_check(results)


def _blocks(poly, names):
    return _request("zeta_summands", width=len(names), terms=encode_terms(poly))


def separated_record(poly, names, kinds, request):
    from .monodromy import nearby_search_limit
    from .resolve import _budget, _elapsed, quick_nearby_seconds
    from .resolution_progress import report
    # Keep the existing plane and binomial shortcuts, which already
    # provide small geometric records and named transverse witnesses.
    if len(names) < 3 or len(poly) < 3:
        return None
    blocks = _blocks(poly, names)
    if not blocks:
        return None
    report("Resolving the independent coordinate summands")
    budget = _budget(request)
    deadline = None if budget is None else monotonic() + 0.6 * max(0.0, budget - _elapsed())
    parts = []
    for block in blocks:
        part = _resolve_block(block, names, request, deadline)
        if part is None:
            return None
        parts.append(part)
    report("Combining the local zeta functions of the summands")
    try:
        if request.get("search") == "quick":
            with nearby_search_limit(monotonic() + quick_nearby_seconds(request)):
                outputs = _outputs(poly, names, blocks, parts, kinds)
        else:
            outputs = _outputs(poly, names, blocks, parts, kinds)
    except (InvalidZetaCertificate, LimitError):
        return None
    return {"schema_version": 1, "engine": ENGINE, "status": "zetas_computed",
            "summary": "Computed local zeta functions by integrating over the coordinate summands.",
            "polynomial": format_poly(poly, names), "variables": names, "origin": [0] * len(names),
            "mode": "embedded", "base_field": "Q", "geometric_field": "algebraic closure of Q",
            "charts": [], "steps": [], "sum_certificate": {"summands": parts},
            "dual_complex": {"status": "unavailable", "convention": "Exceptional divisor over the origin.",
                             "reason": "The certificate contains the resolutions of the summands.",
                             "vertices": [], "cells": []}, **outputs}


def _saved_parts(record):
    proof = record.get("sum_certificate")
    if (record.get("mode") != "embedded" or record.get("engine") != ENGINE
            or record.get("status") != "zetas_computed" or not isinstance(proof, dict)
            or "contact_certificate" in record or "embedded_companion" in record or "fibre_certificate" in record):
        raise InvalidZetaCertificate("Invalid separated sum certificate.")
    return proof.get("summands")


def replay_sum(record, poly, kinds):
    names = record["variables"]
    return _outputs(poly, names, _blocks(poly, names), _saved_parts(record), kinds)


def twisted_terms(record, poly, twist):
    names = record["variables"]
    combined, _, _ = _integrate(poly, names, _blocks(poly, names), _saved_parts(record),
                                nearby=False, twist=twist)
    return _table(combined)
