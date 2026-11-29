"""Transport charts of the native central arrangement resolutions.

Three coordinates use the plane arrangement construction. Four to eight
coordinates use the wonderful model of De Concini and Procesi (operation
"wonderful" of native/hyperplane_arrangement.cpp). Both are rebuilt from the
input polynomial on replay and must reproduce the saved charts.
"""

from .kernel_json import kernel_json
from .point_geometry import encode_terms
from .polynomial import InputError
from .strata import InvalidChart

PLANE_ENGINE = "central-plane-arrangement"
WONDERFUL_ENGINE = "central-hyperplane-arrangement"
ENGINES = frozenset({PLANE_ENGINE, WONDERFUL_ENGINE})


def _construction(poly, names, mode):
    return kernel_json(
        "atlas_plane_arrangement",
        "resolve" if len(names) == 3 else "wonderful",
        variables=names,
        terms=encode_terms(poly),
        intrinsic=mode == "intrinsic",
    )


def _outputs(proof, integrals):
    output = {"dual_complex": proof["dual_complex"]}
    if integrals:
        output.update(numerical_data=proof["numerical_data"], strata=proof["strata"])
    return proof["atlas"], output


def _plane_record(proof):
    return dict(
        status="resolved",
        engine=PLANE_ENGINE,
        summary=(
            f"Blow up the vertex of the plane arrangement and resolve the projective line arrangement "
            f"on its exceptional plane ({len(proof['charts'])} affine charts)."
        ),
        certificate={
            "method": "Blowups of intersection flats of a reduced rational plane arrangement",
            "description": "The projective directions of the intersection lines determine disjoint "
            "centres after blowing up the vertex. On their exceptional lines the incident planes "
            "meet at distinct tangent directions.",
        },
        steps=proof["steps"],
        charts=proof["charts"],
        dual_complex=proof["dual_complex"],
    )


def _wonderful_record(proof, mode):
    flats = len(proof["steps"])
    return dict(
        status="resolved",
        engine=WONDERFUL_ENGINE,
        summary=(
            f"Blow up the origin and the strict transforms of {flats - 1} intersection "
            f"flat{'s' if flats != 2 else ''} of the hyperplane arrangement in order of increasing "
            f"dimension ({len(proof['charts'])} affine charts)."
        ),
        certificate={
            "method": "Wonderful model of a reduced essential central arrangement of rational hyperplanes",
            "building_set": proof["building_set"],
            "description": "Each chart has coordinates adapted to a nested set of blown-up flats. Every "
            "hyperplane pulls back to the exceptional coordinates of the flats containing it times its "
            "strict transform, and the strict transforms are in general position on the owned part of "
            "the chart" + (", with disjoint sheets." if mode == "intrinsic" else ".")
            + " The dual complex is the nested set complex of the blown-up flats.",
        },
        steps=proof["steps"],
        charts=proof["charts"],
        dual_complex=proof["dual_complex"],
    )


def _smaller_fan(poly, names, proof, verified, integrals):
    """The regular fan of the Newton polyhedron when it already resolves the
    arrangement with no more charts than the wonderful model."""
    from .native_library import Unavailable
    from .polynomial import LimitError
    from .resolution_errors import GiveUp
    try:
        from .newton_fan import build_fan
        from .newton_faces import exhaustive_faces
        from .newton_trials import hyperplane_fan
        fan = build_fan(poly, exhaustive=exhaustive_faces(), seconds=None, chart_terms=len(poly))
        if fan is None or len(fan["cones"]) > len(proof["charts"]):
            return None
        kept = len(verified) if verified is not None else 0
        record = hyperplane_fan(poly, names, fan, verified, integrals)
        if record is None and verified is not None:
            del verified[kept:]
        return record
    except (LimitError, Unavailable, GiveUp, InputError, ArithmeticError, OSError):
        return None


def resolve_arrangement(poly, names, mode, verified, integrals):
    if not 3 <= len(names) <= 8:
        return None
    try:
        proof = _construction(poly, names, mode)
    except InputError:
        # A native check of the construction failed. The general methods
        # make no use of it.
        return None
    if proof is None:
        return None
    if len(names) == 3:
        result = _plane_record(proof)
    else:
        if mode == "embedded":
            fan = _smaller_fan(poly, names, proof, verified, integrals)
            if fan is not None:
                return fan
        result = _wonderful_record(proof, mode)
    if verified is not None:
        verified.append((result, _outputs(proof, integrals)))
    return result


def arrangement_outputs(record, poly, integrals):
    names = record["variables"]
    if not 3 <= len(names) <= 8:
        raise InvalidChart("A central arrangement record needs three to eight coordinates.")
    try:
        proof = _construction(poly, names, record["mode"])
    except InputError as error:
        raise InvalidChart(f"The arrangement construction failed its native check ({error}).") from error
    if proof is None or not (record.get("atlas") or record.get("charts")):
        raise InvalidChart("Missing arrangement or its chart cover.")
    if any(record[key] != proof[key] for key in ("steps", "atlas", "charts") if key in record):
        raise InvalidChart("The saved arrangement charts or centres differ from the defining equation.")
    return _outputs(proof, integrals)
