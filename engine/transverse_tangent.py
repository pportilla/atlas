"""One embedded blowup for transverse tangent hypersurfaces."""
from .kernel_json import kernel_json
from .point_geometry import decode_terms, encode_terms
from .polynomial import InputError, format_poly, integer_from_decimal, integer_text
from .strata import InvalidChart

ENGINE = "transverse-tangents"


def _build(poly, names, integrals):
    native = kernel_json("atlas_transverse_tangent", "resolve", width=len(names), terms=encode_terms(poly))
    if native is None:
        return None
    coords = [f"u{i+1}" for i in range(len(names))]

    def base(row):
        return format_poly(decode_terms(row), names)

    def chart(row):
        return format_poly(decode_terms(row), coords)

    order = integer_from_decimal(native["order"])
    nu = native["nu"]
    numbers = [{"component": "E1", "multiplicity": order, "nu": nu}]
    labels = {}
    factors = []
    tangents = []
    for part in native["branches"]:
        mult = integer_from_decimal(part["multiplicity"])
        equation = base(part["equation"])
        labels[part["id"]] = mult
        numbers.append(dict(component=part["id"], multiplicity=mult, equation=equation, nu=1))
        factors.append(dict(equation=equation, multiplicity=mult))
        tangents.append(dict(component=part["id"], equation=base(part["tangent"]),
                             order=integer_from_decimal(part["order"])))
    owned, charts = [], []
    for item in native["cover"]:
        pivot = item["pivot"]
        radial = coords[pivot]
        projection = [chart(g) for g in item["map"]]
        mapping = dict(zip(names, projection, strict=True))
        boundary = [dict(id="E1", multiplicity=order, nu=nu, ideal=[radial])]
        for row in item["branches"]:
            label = row["id"]
            boundary.append(dict(id=label, multiplicity=labels[label], nu=1, ideal=[chart(row["equation"])]))
        owned.append(dict(coordinates=coords, map=mapping, ambient_ideal=[], components=boundary,
                          fibre=projection, region=coords[:pivot], removed=[], tangent_pivot=names[pivot]))
        strict = chart(item["strict"])
        charts.append(dict(id=f"U{pivot+1}", coordinates=coords, map=mapping, pivot=names[pivot],
                           strict_transform=strict, reduced_strict_transform=chart(item["support"]),
                           strict_transform_on_exceptional=chart(item["section"]),
                           ambient_exceptional=radial,
                           ambient_total_transform=f"{radial}^{integer_text(order)}*({strict})",
                           exceptional=[dict(id="E1", equation=radial, total_multiplicity=order)]))
    dual = dict(status="complete", convention="Reduced exceptional divisor of the ambient blowup over the origin.",
                vertices=[dict(id="E1", label="E1", dimension=native["dimension"], multiplicity=order)], cells=[])
    record = dict(engine=ENGINE, status="resolved", charts=charts, dual_complex=dual, multiplicity=order,
                  summary="One blowup at the origin separates the projective tangent directions "
                          "into a normal crossings divisor.",
                  steps=[dict(id="B1", center="origin", center_ideal=names, type="point blowup",
                              exceptional="E1", multiplicity=order)],
                  tangent_cone=chart(native["tangent"]), tangent_coordinates=coords,
                  input_divisor=dict(reduced_equation=base(native["support"]),
                                     unit_at_origin=base(native["unit"]), factors=factors),
                  certificate=dict(method="Projective incidence of the factor gradients",
                                   tangent_hypersurfaces=tangents,
                                   description="The gradient relation and incidence equations generate the unit "
                                               "ideal on each pair of projective coordinate charts."))
    output = {"dual_complex": dual}
    if integrals:
        strata = [dict(components=r["components"], euler_characteristic=integer_from_decimal(r["euler_characteristic"]))
                  for r in native["strata"]]
        output.update(numerical_data=numbers, strata=strata)
    return record, (owned, output)


def resolve_tangents(poly, names, verified, integrals):
    try:
        built = _build(poly, names, integrals)
    except InputError:
        return None
    if built is None:
        return None
    record, output = built
    if verified is not None:
        verified.append((record, output))
    return record


def tangent_outputs(record, poly, integrals):
    if (record.get("mode") != "embedded" or record.get("engine") != ENGINE
            or not (record.get("charts") or record.get("atlas"))):
        raise InvalidChart("A transverse tangent calculation needs an embedded point blowup.")
    try:
        built = _build(poly, record["variables"], integrals)
    except InputError as error:
        raise InvalidChart(f"Failed to verify projective transversality. {error}") from None
    if built is None:
        raise InvalidChart("The saved projective tangent hypersurfaces could not be verified.")
    expected, (owned, output) = built
    expected["atlas"] = owned
    if any(record[key] != expected[key] for key in ("charts", "steps", "atlas", "tangent_cone", "tangent_coordinates",
                                                     "input_divisor", "multiplicity") if key in record):
        raise InvalidChart("The point blowup, divisor weights or tangent equations differ from the polynomial.")
    if (record.get("certificate") or {}).get("tangent_hypersurfaces") != expected["certificate"]["tangent_hypersurfaces"]:
        raise InvalidChart("The tangent certificate differs from the original factors.")
    return owned, output
