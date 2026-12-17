"""Replay stored smooth-centre resolutions from their original hypersurface."""
from . import atlas, native_polynomial as np
from .exact_json import sorted_record
from .local_blowups import GiveUp, _Canonical, _Direct, _Order, _run
from .identity_atlas import local_support, record_unit
from .origin_backend import RATIONAL_FACTORS, _record, _text, strict_components
from .repeated_tangent import RepeatedTangent
from .strata import InvalidChart


def canonical_outputs(record, polynomial, *, complex, intrinsic, integrals):
    steps = record.get("steps")
    if not steps:
        return None
    if not isinstance(steps, list) or any(not isinstance(s, dict) for s in steps):
        raise InvalidChart("The canonical blowups must be a list of steps.")
    if any("rule" not in s for s in steps):
        return None  # Older records may predate the rule names.
    if any(not isinstance(s["rule"], str) for s in steps):
        raise InvalidChart("Each canonical step needs a rule name.")
    rules = {s["rule"] for s in steps}
    smooth_endpoint = record["mode"] == "intrinsic"
    names = record["variables"]
    axes = tuple(map(np.Symbol, names))

    # A record whose blowups carried each rational factor as a component says so.
    # Either way the components are derived again from the defining equation.
    certificate = record.get("certificate", {})
    if not isinstance(certificate, dict):
        raise InvalidChart("Invalid canonical certificate.")
    separate = not smooth_endpoint and certificate.get("strict_components") == RATIONAL_FACTORS
    local = "unit_removed_at_origin" in certificate or "resolved_equation" in certificate or "base_domain" in record

    def reconstruct(support):
        equation = np.from_terms(axes, support)
        factors = ()
        if local or separate:
            # Splitting into rational branches discards their powers. The
            # input_divisor path below passes the reduced support here and
            # restores the weights afterwards. Never discard powers silently.
            equation, factors, unit, repeated = local_support(axes, equation, keep_squarefree=True)
            if repeated:
                raise InvalidChart("A repeated component through the origin needs its original multiplicity.")
            if local != (unit is not None):
                raise InvalidChart("The canonical record has inconsistent local unit data.")
        components = strict_components(axes, equation, factors, separate=separate)
        order_rules = {"maximal order", "maximal order with boundary"}
        canonical = {"invariant", "surface", "complete", "shared boundary curve", "shared boundary divisor"}
        shared_divisors = "shared boundary divisor" in rules
        if rules & order_rules and rules <= order_rules | canonical:
            # Recompute the certificate from the source equation. A saved
            # chart cannot authorize discarding components off the fibre.
            from .kernel import finite_tjurina
            rule = _Order(components, boundary_centres="maximal order with boundary" in rules,
                          shared_divisors=shared_divisors,
                          isolated_origin=bool(finite_tjurina(axes, equation)))
        elif rules <= canonical:
            rule = _Canonical(components, shared_curves="shared boundary curve" in rules,
                              shared_divisors=shared_divisors)
        elif rules == {"direct"}:
            rule = _Direct()
        elif rules == {"repeated tangent"}:
            rule = RepeatedTangent()
        else:
            raise InvalidChart("Unknown sequence of canonical blowup rules.")
        try:
            data, strata, charts, centres = _run(rule, axes, components, axes, None, None,
                                                  max_blowups=len(steps), count_strata=False, intrinsic=smooth_endpoint)
        except GiveUp as exc:
            raise InvalidChart(f"The saved canonical blowup sequence failed replay. {exc}") from exc
        if len(centres) != len(steps):
            raise InvalidChart("The saved canonical blowup sequence differs from its defining germ.")
        rebuilt = _record(names, charts, centres, data, strata, defer_outputs=True, intrinsic=smooth_endpoint)
        if rebuilt is not None and len(components) > 1:
            rebuilt["certificate"]["strict_components"] = RATIONAL_FACTORS
        if local:
            record_unit(rebuilt, _text(unit), _text(equation), True)
            if (record.get("base_domain") != rebuilt["base_domain"] or
                    any(certificate.get(key) != rebuilt["certificate"][key]
                        for key in ("unit_removed_at_origin", "resolved_equation"))):
                raise InvalidChart("The canonical record's local unit disagrees with the defining equation.")
        return rebuilt

    if "input_divisor" in record:
        from .weighted_record import nonreduced_resolution
        rebuilt = nonreduced_resolution(polynomial, names, record["mode"], reconstruct)
        if rebuilt is None or rebuilt["input_divisor"] != record["input_divisor"]:
            raise InvalidChart("The original divisor differs from the canonical record's factors.")
    else:
        rebuilt = reconstruct(polynomial)
    for given, actual in zip(steps, rebuilt["steps"]):
        if any(sorted_record(given[k]) != sorted_record(v) for k, v in actual.items() if k in given):
            raise InvalidChart("The saved canonical centre differs from the reconstructed blowup.")

    expected = rebuilt["atlas"]
    if "atlas" in record and record["atlas"] != expected:
        # Canonical sparse polynomial transport also accepts equivalent
        # expressions in records from older writers.
        if atlas.to_json(atlas.from_json(record["atlas"], native=True)) != expected:
            raise InvalidChart("The saved canonical charts differ from the complete reconstructed cover.")
    if "atlas" not in record and not record.get("charts"):
        return None
    raw = record.get("charts")
    if raw is not None and (not isinstance(raw, list) or any(not isinstance(c, dict) for c in raw)):
        raise InvalidChart("The canonical charts must be a list of chart records.")
    sheets = raw is not None and any("rational_exceptional" in c for c in raw)
    from .general_atlas import native_general_outputs
    output = native_general_outputs(record, expected, complex=complex or sheets, intrinsic=intrinsic,
                                    integrals=integrals, factor_fibre=rules == {"repeated tangent"},
                                    canonical_cover=True, canonical_steps=rebuilt["steps"])
    if raw is not None:
        actual = rebuilt["charts"]
        if sheets:
            from .atlas_finite import geometric_chart_records
            actual = geometric_chart_records(dict(charts=actual, dual_complex=output["dual_complex"]))
        if raw != actual:
            raise InvalidChart("The displayed canonical charts differ from the complete reconstructed cover.")
    return expected, output
