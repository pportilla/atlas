"""Construct and verify a local resolution by smooth-centre blowups.

The complete rule starts with the Bierstone–Milman invariant and can switch
to the boundary curves on a smooth surface. The maximal order rule starts
with the first entry alone. Its centre may extend beyond the fibre on a
nonisolated germ. See `local_blowups._run` for their shared stage loop.

By default the complete rule goes first at an isolated singularity and
maximal order goes first on a positive-dimensional singular locus.
`_resolve` also handles explicit opening choices and the repeated-tangent
rule. Only a native finiteness proof authorizes restricting a singular
maximum to the origin fibre. A scheduling choice alone never does.

When the rules try a Newton modification as a starting cover, the Newton
verifier checks that proposal. A rejected proposal leaves the original
smooth-centre search available. For intrinsic stopping, `certified_model`
checks the smooth strict transform and computes its exceptional boundary.
See docs/thematic/resolution-pipeline.md#following-one-smooth-centre-resolution.
"""
import json
import subprocess
import sys
from .polynomial import kernel_fraction
from pathlib import Path
from time import monotonic

def _text(expr):
    return str(expr).replace("**", "^")


def certified_outputs(record, names, mode, integrals, *, live_charts=None):
    """Verify the owned outputs of the charts just constructed by the native blowups."""
    from .general_atlas import native_general_outputs
    charts = record["atlas"]
    repeated = any(step.get("rule") == "repeated tangent" for step in record["steps"])
    output = native_general_outputs({"variables": names}, charts, intrinsic=mode == "intrinsic",
                                    integrals=integrals, factor_fibre=repeated, canonical_cover=True, canonical_steps=record["steps"],
                                    live_charts=live_charts)
    return charts, output


def certified_model(poly, record, names, mode, integrals, *, live_charts=None, deadline=None,
                    full_boundary=False, method="origin"):
    """Certify a fresh model, trying a bounded refinement before a large field extension."""
    def check():
        return certified_outputs(record, names, mode, integrals, live_charts=live_charts)

    if mode != "intrinsic" or full_boundary:
        return record, check()
    from .resolution_errors import LargeExtension, defer_large_extensions
    token = defer_large_extensions.set(True)
    try:
        return record, check()
    except LargeExtension:
        pass
    finally:
        defer_large_extensions.reset(token)

    # The ordinary worker verifies the entire refined atlas. A timeout,
    # a failed certificate or a partial graph resumes the original exact
    # gluing, with field construction enabled. Replay never changes models.
    from .exhaustive_resolution import refine_intrinsic_boundary
    now = monotonic()
    stop = now + 2.0
    if deadline is not None:
        stop = min(stop, now + (deadline - now)/2)
    refined, checked = refine_intrinsic_boundary(poly, names, record, None, stop, integrals,
                                                method=method, opening="order")
    if checked is not None:
        return refined, checked
    return record, check()


# Seconds of the first turn of each rule when the rules take turns (see `acampo_over`).
SAFE_TURN_SECONDS = 10


def resolve_origin(poly, variables, mode, seconds=120, *, defer_outputs=False, tangent_only=False,
                   verified=None, integrals=False, skip_tangent=False, safe=False, diagnostics=None, turn=None,
                   opening=None):
    """The record of the resolution, or None when the rule gives no answer in
    the time allowed. `poly` maps exponents to rational coefficients of the
    reduced equation.

    The computation runs in a process of its own, which is stopped when the
    time is over. Some native operations also observe the deadline within a
    stage. The worker limit covers operations that cannot be interrupted.

    With `safe` the complete rule has no chart or stage cap. The rules take turns
    and continue where they were, so with `seconds=None` it works until it
    has an answer, the process is interrupted, or every rule has stopped for
    a reason of its own. `diagnostics` receives that reason under "reason".
    `turn` is the length of the first turn in seconds (SAFE_TURN_SECONDS
    when it is not given): a search with a time budget makes it a share of
    the budget.
    """
    from .polynomial import rational_text
    deadline = None if seconds is None else monotonic() + seconds

    def declined(reason):
        if diagnostics is not None:
            diagnostics["reason"] = reason
        return None

    def asked(after_newton):
        """The answer of the process: a record, or None with the reason recorded."""
        left = None if deadline is None else max(0.0, deadline - monotonic())
        request = json.dumps({"terms": [[list(exponents), rational_text(c)] for exponents, c in poly.items()],
                              "variables": list(variables), "mode": mode, "seconds": left,
                              # The parent verifies an intrinsic model once when it needs the bundle.
                              "defer_outputs": defer_outputs or (mode == "intrinsic" and verified is not None),
                              "tangent_only": tangent_only,
                              "skip_tangent": skip_tangent, "safe": safe, "turn": turn,
                              "after_newton": after_newton, "opening": opening})
        try:
            from . import fork_server
            done = fork_server.run([sys.executable, "-m", "engine.origin_backend"], input=request, text=True,
                                  capture_output=True, cwd=Path(__file__).resolve().parents[1],
                                  timeout=None if left is None else left + 2)
        except subprocess.TimeoutExpired:
            return declined("The time allowed for the blowups is over.")
        if done.returncode != 0 or not done.stdout.strip():
            lines = (done.stderr or "").strip().splitlines()
            return declined("The process of the smooth-centre rules stopped: " + (lines[-1] if lines else "no output."))
        record = json.loads(done.stdout)
        if isinstance(record, dict) and "gave_up" in record:
            return declined(record["gave_up"])
        return record

    record = asked(True)
    if record is not None and record.get("engine") != CANONICAL_ENGINE:
        # The rules over the atlas of a Newton modification answered (see
        # `_resolve`). Their record is a proposal of the Newton method,
        # verified as such. A rejected one is dropped: the rules started at
        # the origin are the safe method, and they run again without it.
        from .resolution_errors import rejected_proposals
        from .strata import proposal_chart_outputs
        record.update(variables=list(variables), mode=mode)
        try:
            checked = proposal_chart_outputs(record, poly, integrals=integrals)
        except rejected_proposals():
            record = asked(False)
        else:
            if verified is not None:
                verified.append((record, checked))
            return record
    if record is not None and (verified is not None or mode == "intrinsic" and not defer_outputs):
        if verified is not None:
            record, checked = certified_model(poly, record, variables, mode, integrals, deadline=deadline)
        else:
            checked = record["atlas"], {"dual_complex": record["dual_complex"]}
        if mode == "intrinsic":
            from .exhaustive_resolution import refine_intrinsic_boundary
            record, checked = refine_intrinsic_boundary(poly, variables, record, checked, deadline, integrals,
                                                        safe=safe, turn=turn, opening=opening)
            if not defer_outputs:
                record["dual_complex"] = checked[1]["dual_complex"]
        if verified is not None:
            verified.append((record, checked))
    return record


CANONICAL_ENGINE = "canonical-blowups"
RATIONAL_FACTORS = "rational factors"


def strict_components(symbols, equation, factors, *, separate):
    """The components of the reduced hypersurface that the blowups carry.

    An intrinsic resolution asks for a smooth strict transform, so the whole
    hypersurface is one component "strict": its branches have to come apart.
    An embedded resolution asks for normal crossings of the total transform.
    Smooth branches that cross normally already have them, so with
    `separate` each factor over Q is a component S1, S2, ... of its own, in
    the order of `rational_factor_rows`. A factor that splits over Qbar is
    one component, which the Jacobian criterion then requires to be smooth:
    its conjugate branches have to come apart as before.
    """
    if not separate or len(factors) < 2:
        return [("strict", 1, 1, (equation,))]
    from .affine_kernel import _sparse_expression
    return [(f"S{i}", 1, 1, (_sparse_expression(symbols, row),)) for i, (row, _, _) in enumerate(factors, 1)]


def _resolve(poly, variables, mode, seconds, *, defer_outputs=False, tangent_only=False, skip_tangent=False,
             full_boundary=False, order_only=False, safe=False, reasons=None, turn=None, live_charts=None,
             after_newton=False, opening=None):
    """The computation of `resolve_origin`, in this process.

    With `order_only`, only the maximal order rule runs, and only at an
    isolated singular point, where the other rules come first. An
    exhaustive search runs it in a lane of its own, because there the
    complete rule has no deadline that would pass the time on.

    With `safe` the rules take turns without a budget of charts (see
    `resolve_origin`). `reasons` receives why no record is returned.

    With `after_newton`, when the rules of a surface germ take turns and
    each has had its first turn without an answer, they are tried once over
    the atlas of a Newton modification, for as long as their second round
    would last. With `opening="atlas"`, try that same proposal before the
    opening turns, keeping the rules at the origin on any decline.
    With `opening="order"`, try the maximal order rule first even at
    isolated points. The rules share one opening turn with a cap of
    local_blowups.INTERLUDE_TURN_SECONDS per rule. A record found there is
    the one of the Newton method (`newton_backend.resolve_newton`), returned
    as it is.
    """
    names = list(variables)
    from .local_blowups import GiveUp, acampo_over
    from . import native_polynomial
    symbols = tuple(map(native_polynomial.Symbol, names))
    polynomial = native_polynomial.from_terms
    equation = polynomial(symbols, poly)
    if tangent_only:
        from .repeated_tangent import tangent_power_support
        try:
            tangent_power_support(symbols, equation)
        except GiveUp:
            return None
    # A repeated factor through zero requires the multiplicity handling
    # of the caller. A repeated factor away from zero is a local unit.
    from .identity_atlas import local_support, record_unit
    equation, factors, unit, repeated = local_support(symbols, equation, keep_squarefree=True)
    if repeated:
        return None
    # At an isolated singular point the complete rule comes first. Along a
    # curve or surface of singular points the maximal order rule comes
    # first: it blows up that locus whole and needs no hypersurface of
    # maximal contact. Each keeps a share of the time for the other.
    from .kernel import finite_tjurina
    isolated_origin = bool(finite_tjurina(symbols, equation))
    if order_only:
        if not isolated_origin and not _local_isolated(symbols, equation):
            return None
        rules = ("order",)
    elif opening == "order":
        # A failed certificate needs no length calculation for this order
        # of the rules. It leaves the entire order locus in play.
        rules = ("order", "complete", "direct")
    else:
        isolated = isolated_origin or _local_isolated(symbols, equation)
        rules = ("complete", "order", "direct") if isolated else ("order", "complete", "direct")
        if not isolated:
            opening = None
    if len(symbols) >= 4 and not (skip_tangent or order_only):
        rules = ("tangent",) if tangent_only else ("tangent", *rules)
    intrinsic = mode == "intrinsic"
    whole = strict_components(symbols, equation, factors, separate=False)
    parts = strict_components(symbols, equation, factors, separate=not intrinsic)
    deadline = None if seconds is None else monotonic() + seconds

    over_atlas = []

    def blowups(components, rules):
        # The repeated-tangent rule has five prescribed centres: it needs no turns.
        turns = (turn or SAFE_TURN_SECONDS) if safe and rules[0] != "tangent" else None

        def newton_atlas():
            from .newton_backend import resolve_newton
            from .newton_repair import blowups_over_the_atlas
            from .resolution_errors import rejected_proposals
            left = 2 * len(rules) * turns
            if deadline is not None:
                left = min(left, deadline - monotonic())
            if left <= 0:
                return False
            try:
                with blowups_over_the_atlas():
                    record = resolve_newton(poly, names, mode, seconds=left, defer_outputs=True, frames="linear")
            except rejected_proposals():
                return False
            if record is not None:
                over_atlas.append(record)
            return record is not None

        use = after_newton and turns is not None and len(symbols) == 3 and not order_only
        if use and opening == "atlas":
            if newton_atlas():
                raise GiveUp("The rules over the Newton atlas answered first.")
            use = False
        return acampo_over(symbols, components, symbols, dimension=len(symbols), rules=rules, deadline=deadline,
                           budget=None if seconds is None or safe else 400,
                           count_strata=not (defer_outputs or intrinsic),
                           intrinsic=intrinsic and not full_boundary, rounds=turns,
                           interlude=newton_atlas if use else None, isolated_origin=isolated_origin)

    try:
        if rules[0] == "tangent" and (len(parts) > 1 or safe and len(rules) > 1):
            # The repeated-tangent rule reads the tangent cone of the whole hypersurface.
            try:
                data, strata, charts, centres = blowups(whole, rules[:1])
                parts = whole
            except GiveUp:
                if len(rules) == 1 or deadline is not None and monotonic() > deadline:
                    raise
                data, strata, charts, centres = blowups(parts, rules[1:])
        else:
            data, strata, charts, centres = blowups(parts, rules)
    except GiveUp as error:
        if over_atlas:
            return over_atlas[0]
        if reasons is not None:
            reasons.append(str(error))
        return None
    record = _record(names, charts, centres, data, strata, defer_outputs=defer_outputs or intrinsic,
                     intrinsic=intrinsic)
    if live_charts is not None and record is not None:
        live_charts.extend(charts)
    if record is not None and len(parts) > 1:
        record["certificate"]["strict_components"] = RATIONAL_FACTORS
    if record is not None and unit is not None:
        record_unit(record, _text(unit), _text(equation), True)
    if record is not None and intrinsic and not defer_outputs:
        record, (_, output) = certified_model(poly, record, names, mode, False, live_charts=charts, deadline=deadline,
                                              full_boundary=full_boundary, method="order" if order_only else "origin")
        record["dual_complex"] = output["dual_complex"]
    return record


def _isolated(symbols, equation):
    """Whether the singular point is isolated: its Tjurina number is finite (native local algebra)."""
    from .kernel import finite_tjurina
    return finite_tjurina(symbols, equation) or _local_isolated(symbols, equation)


def _local_isolated(symbols, equation):
    """Choose the order of the rules when the finite-quotient certificate declined."""
    from .local_kernel import local_request
    try:
        length, *_ = local_request("local_tjurina_number", symbols, "grevlex", (equation,),
                                   point=(0,) * len(symbols))
    except (ArithmeticError, ValueError):
        return True  # The established order when the length is not available.
    return length != "infinite"


def _record(names, charts, centres, data, strata, *, defer_outputs, intrinsic=False):
    """Serialize certified charts from any of the successive smooth-centre rules."""
    from .atlas import to_json
    from .incidence import dual_cells
    from .local_blowups import GiveUp, _hypersurface, _is_strict, cells
    from .strata import records

    if not centres:
        return None  # normal crossings at the origin already: other engines describe that case
    rows, listed = records({"data": data, "strata": strata})
    births = [centre["id"] for centre in centres]
    found, reason = None, "Incidence is computed from the final charts."
    if not defer_outputs:
        try:
            found, reason = dual_cells(cells(charts, len(names)), births.index)
        except GiveUp as error:
            reason = str(error)
    final = []
    for k, chart in enumerate(charts, 1):
        divisors = [(label, m, [_text(g) for g in ideal]) for label, m, _, ideal in chart.components]
        strict = [ideal for label, _, ideal in divisors if _is_strict(label)]
        if len(strict) > 1:
            # The hypersurface is the union of its separate components.
            strict = [[_text(g) for g in _hypersurface(chart)]]
        final.append({
            "id": f"C{k}", "coordinates": [v.name for v in chart.variables],
            "ambient_ideal": [_text(g) for g in chart.ambient],
            "map": {name: _text(expr) for name, expr in chart.coordinates if name in names},
            "exceptional": [{"id": label, "ideal": ideal, "equation": ", ".join(ideal), "total_multiplicity": m}
                            for label, m, ideal in divisors if not _is_strict(label)],
            "strict_transform": strict[0] if strict else ["1"],
            # The chart is used off these centres, whose blowups other charts describe.
            **({"blown_up": [{"ideal": [_text(g) for g in z]} for z in chart.removed]} if chart.removed else {}),
        })
    steps = [{"id": centre["id"], "type": "blowup", "center": centre["kind"], "rule": centre["rule"],
              "dimension": centre["dimension"], "center_charts": centre["center_charts"],
              **({"invariant": centre["invariant"]} if "invariant" in centre else {}),
              "components": centre["components"]} for centre in centres]
    if defer_outputs:
        orders = {label: order for chart in charts for label, order, _, _ in chart.components}
        created = [{"id": label, "ambient_order": orders[label]} for label in births if label in orders]
    else:
        created = [{"id": row["component"], "ambient_order": row["multiplicity"]}
                   for row in rows if not _is_strict(row["component"])]
    points = sum(1 for centre in centres if centre["dimension"] == 0)
    curves = sum(1 for centre in centres if centre["dimension"] == 1)
    kinds = ", ".join(text for text in (f"{points} at points" if points else "", f"{curves} along curves" if curves else "",
                                        f"{len(centres) - points - curves} along larger centres"
                                        if len(centres) > points + curves else "") if text)
    conclusion = ("the strict transform is smooth" if intrinsic else "the total transform has normal crossings")
    return {
        "status": "resolved", "engine": CANONICAL_ENGINE,
        "summary": f"{len(centres)} blowup{'s' if len(centres) != 1 else ''} with smooth centres ({kinds}); "
                   f"{len(final)} final charts.",
        "steps": steps, "charts": final, "atlas": to_json(charts),
        "dual_complex": {
            "status": "complete" if found is not None else "partial",
            "convention": "Ambient exceptional divisor over the origin over Qbar.",
            **({} if found is not None else
               {"reason": reason + " The divisors created by the blowups are listed as vertices without their incidences."}),
            "vertices": created,
            "cells": found or [],
        },
        "certificate": {
            "method": "Blowups with smooth centres; certified by ideal calculations. Centre rule: " +
                      ", ".join(dict.fromkeys(step["rule"] for step in steps)),
            "description": f"Every centre is smooth. In every final chart {conclusion} on its part of the origin "
                           "fibre by the Jacobian criterion. Properness gives the same conclusion over a "
                           "neighbourhood of the origin.",
            **({} if defer_outputs else {"numerical_data": rows, "strata": listed}),
        },
    }



if __name__ == "__main__":
    if hasattr(sys, "set_int_max_str_digits"):
        sys.set_int_max_str_digits(0)
    asked = json.load(sys.stdin)
    why = []
    answer = _resolve({tuple(exponents): kernel_fraction(c) for exponents, c in asked["terms"]}, asked["variables"],
                      asked["mode"], asked["seconds"], defer_outputs=asked.get("defer_outputs", False),
                      tangent_only=asked.get("tangent_only", False), skip_tangent=asked.get("skip_tangent", False),
                      safe=asked.get("safe", False), reasons=why, turn=asked.get("turn"),
                      after_newton=asked.get("after_newton", False), opening=asked.get("opening"))
    print(json.dumps({"gave_up": why[0]} if answer is None and why else answer))
