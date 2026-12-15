"""Exact Laurent coefficients from replayed Atlas zeta records."""
from fractions import Fraction

from .monodromy import _request, numerical_rows, stratum_rows
from .polynomial import InputError, integer_from_decimal, integer_text, kernel_fraction, parse, rational_text, saved_polynomial_input
from .rational_point import coordinate_fraction


def _centre(value):
    try:
        return rational_text(value if isinstance(value, Fraction) else coordinate_fraction(value))
    except InputError:
        raise InputError("Pass at as an exact rational number, for example '-5/6'.") from None


@saved_polynomial_input()
def principal_part_record(request):
    """Read the certified strata and send their exact expansion to the native kernel."""
    from .resolution_scope import resolution_scope
    from .resolution_zetas import replay_zetas
    from . import fan_zetas, fibre_zetas, pencil_zetas, power_zetas, separated_zetas
    if not isinstance(request, dict):
        raise InputError("A principal part needs a saved resolution and a rational centre.")
    at = _centre(request.get("at"))
    twist = request.get("twist", 1)
    if type(twist) is not int or twist <= 0:
        raise InputError("The twist must be a positive integer.")
    record = request.get("record")
    if (not isinstance(record, dict) or resolution_scope(record) != "germ_at_origin"
            or record.get("status") not in ("resolved", "zetas_computed")):
        raise InputError("A principal part requires a certified complex hypersurface germ.")
    # Do not let stale monodromy fields trigger a second, unrelated witness
    # search. The Laurent coefficients only depend on the verified integral.
    methods = {m.ENGINE: m for m in (separated_zetas, fibre_zetas, pencil_zetas, power_zetas, fan_zetas)}
    if "fan_certificate" in record and record.get("engine") != fan_zetas.ENGINE:
        from .strata import InvalidZetaCertificate
        raise InvalidZetaCertificate("Ambiguous Newton fan certificate.")
    if "power_certificate" in record and record.get("engine") != power_zetas.ENGINE:
        from .strata import InvalidZetaCertificate
        raise InvalidZetaCertificate("Ambiguous power fibre certificate.")
    if record.get("engine") in methods:
        if "pencil_certificate" in record and record["engine"] != pencil_zetas.ENGINE:
            raise InputError("Ambiguous zeta certificate.")
        module = methods[record["engine"]]
        poly = parse(record.get("polynomial"), record.get("variables"), bounded=False)
        data, strata = module.twisted_terms(record, poly, twist)
        applied, auxiliary = 1, True
    else:
        source = {k: v for k, v in record.items() if k != "monodromy_zeta"}
        top = replay_zetas({"record": source, "zetas": ["topological"]})["topological_zeta"]
        if top.get("status") != "computed":
            raise InputError("No certified topological zeta integral is available.")
        data, strata = top["numerical_data"], top["strata"]
        auxiliary = "contact_certificate" in record or any(row.get("auxiliary") for row in data)
        if auxiliary and twist != 1:
            raise InputError("A divisibility twist needs embedded strata or a certified order lattice.")
        applied = twist
    result = _request("zeta_principal_part", data=numerical_rows(data), strata=stratum_rows(strata),
                      at=at, twist=integer_text(applied))
    return dict(result, status="computed", twist=twist, auxiliary=auxiliary)


def _coefficients(row):
    return dict(row, leading_coefficient=kernel_fraction(row["leading_coefficient"]),
                coefficients=tuple(map(kernel_fraction, row["coefficients"])))


def zeta_principal_part(resolution, at, *, twist=1):
    """Return the negative Laurent coefficients of the local topological zeta function at a rational point.

    >>> x, y = coordinates("x", "y")
    >>> R = resolve(y^2 - x^3)
    >>> P = zeta_principal_part(R, "-5/6")
    >>> print(P.order, P.leading_coefficient)  # 1 5/3
    Docs: docs/thematic/zeta-functions.md#laurent-coefficients
    """
    from .session_values import Resolution, ZetaPrincipalPart
    if not isinstance(resolution, Resolution):
        raise InputError("Pass a resolution from resolve(f) or monodromy_check(f).resolution.")
    raw = principal_part_record(dict(record=resolution._record, at=at, twist=twist))
    result = _coefficients(raw)
    result["at"] = kernel_fraction(raw["at"])
    groups = []
    for group in raw["groups"]:
        strata = [dict(_coefficients(row), euler_characteristic=integer_from_decimal(row["euler_characteristic"]))
                  for row in group["strata"]]
        groups.append(dict(_coefficients(group), strata=strata))
    result["groups"] = groups
    return ZetaPrincipalPart(resolution, result)
