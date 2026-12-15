"""Translate local Bernstein–Sato queries to the shared native kernel."""

from . import native_polynomial as native
from .algebra_execution import cpu_stage
from .kernel_json import kernel_json
from .point_geometry import encode_terms
from .polynomial import InputError, integer_from_decimal, integer_text, rational_text
from .rational_point import coordinate_fraction


def root_values(values):
    if not isinstance(values, list):
        raise InputError("Pass roots as a list of rational numbers.")
    try:
        return [rational_text(coordinate_fraction(value)) for value in values]
    except InputError as error:
        raise InputError("Each root must be an integer or a rational number such as '-5/6'.") from error


def handle(operation, ring, operands):
    names = ring["variables"]
    polynomial = operands["polynomial"]
    symbols = tuple(map(native.Symbol, names))
    terms = native.terms(symbols, polynomial)
    options = {}
    if "ideal" in operands:
        options["ideal"] = [encode_terms(native.terms(symbols, g)) for g in operands["ideal"]]
    point = operands.get("point")
    kernel = operation.replace("-", "_")
    with cpu_stage(kernel, variables=len(names)):
        reply = kernel_json("atlas_monodromy", kernel, terms=encode_terms(terms),
                            width=len(names), point=point, roots=operands.get("roots"), **options)
    result = dict(type=operation, ring=ring, equation=str(polynomial),
                  scope="origin" if point is None else "point",
                  complete=reply["complete"], method=reply["method"],
                  degree=integer_from_decimal(reply["degree"]) if "degree" in reply else None,
                  progressions=list(map(integer_from_decimal, reply["progressions"])),
                  roots=reply["roots"], multiplicities={q: integer_from_decimal(e)
                                                        for q, e in reply["multiplicities"].items()})
    if point is not None:
        result["point"] = point
    if "ideal" in operands:
        result["generators"] = list(map(str, operands["ideal"]))
        result["ranges"] = [list(map(integer_from_decimal, row)) for row in reply.get("ranges", ())]
    if result["progressions"] or result.get("ranges"):
        result["roots"] = result["multiplicities"] = None
    return result


def expression(result):
    """Format the exact product using the root order supplied by the kernel."""
    if not result["complete"]:
        return None
    if result["progressions"]:
        return "*".join(f"prod(j=1..{integer_text(e)}, s+j/{integer_text(e)})"
                        for e in result["progressions"])
    if result.get("ranges"):
        return "*".join(f"prod(j={integer_text(a)}..{integer_text(b)}, s+j/{integer_text(d)})"
                        + ("" if power == 1 else "^(" + integer_text(power) + ")")
                        for a, b, d, power in result["ranges"])
    factors = []
    for q in result["roots"]:
        power = result["multiplicities"][q]
        suffix = "" if power == 1 else "^" + integer_text(power)
        factors.append(f"(s+{q.removeprefix('-')}){suffix}")
    return "*".join(factors) or "1"
