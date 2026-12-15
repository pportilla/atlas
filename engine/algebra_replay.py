"""Render a validated algebra request as a shell command and an Atlas script."""

import json
from functools import cache
from keyword import iskeyword
import shlex

from .polynomial import integer_text


_MAX_SCRIPT_LINE = 640


def _arguments_too_long(polynomials):
    remaining = _MAX_SCRIPT_LINE
    for poly in polynomials:
        # Each nonzero term needs at least one character, plus a sign between
        # terms. The zero polynomial prints as one character as well.
        remaining -= max(1, 2 * len(poly._terms) - 1)
        if remaining < 0:
            return True
        remaining -= 2  # ", " before the next argument, if present
    return False


def _command(request):
    ring, operands = request["ring"], request["operands"]
    field = ring["field"]
    field_text = json.dumps(field, separators=(",", ":")) if isinstance(field, dict) else field
    args = ["./atlas", "algebra", request["operation"], "--vars", ",".join(ring["variables"]),
            "--field", field_text, "--order", ring["order"], "--compute", request["compute"]]
    if "grading" in ring:
        args.append("--grading=" + ",".join(map(str,ring["grading"])))
    if "parameters" in operands:
        args.append("--parameters=" + json.dumps(operands["parameters"], separators=(",",":")))
    if "relations" in ring and not ring["relations"]:
        args.append("--quotient-ring")
    for relation in ring.get("relations", ()):
        if relation.startswith("-"):
            args.append("--relation=" + relation)
        else:
            args.extend(["--relation", relation])
    for key, flag in (("components", "--component"), ("factors", "--factor"), ("ideal", "--gen"), ("other_ideal", "--other-gen"), ("prime", "--prime"),
                      ("numerator", "--numerator"), ("denominator", "--denominator"),
                      ("polynomial", "--poly"), ("other_polynomial", "--other-poly"), ("images", "--image"),
                      ("variable", "--variable")):
        if key not in operands:
            continue
        values = operands[key]
        if isinstance(values, str):
            values = (values,)
        for value in values:
            if value.startswith("-"):
                args.append(flag + "=" + value)
            else:
                args.extend([flag, value])
    for key, flag in (("values", "--values"), ("other", "--other"), ("modulus", "--modulus"),
                      ("other_modulus", "--other-modulus"), ("field_polynomial", "--field-polynomial")):
        if key in operands:
            value = operands[key]
            if key in ("other","values") and "field_polynomial" in operands:
                value = json.dumps(value, separators=(",", ":"))
            elif isinstance(value, list):
                value = ",".join(value)
            args.append(flag + "=" + value)
    if "action" in operands:
        args.extend(["--action", operands["action"]])
    for step in operands.get("steps", ()):
        args.append("--step=" + json.dumps(step, separators=(",", ":"), ensure_ascii=False))
    if "seconds" in operands:
        args.extend(["--seconds", str(operands["seconds"])])
    if "schema" in operands:
        args.extend(["--schema", str(operands["schema"])])
    if "exponent" in operands:
        args.extend(["--exponent", operands["exponent"]])
    if "variables" in operands:
        args.extend(["--eliminate", ",".join(operands["variables"])])
    if "point" in operands:
        args.extend(["--point", ",".join(operands["point"])])
    if "roots" in operands:
        args.append("--roots=" + ",".join(operands["roots"]))
    if "degrees" in operands:
        args.extend(["--degrees", ",".join(map(integer_text, operands["degrees"]))])
    if "rows" in operands:
        for row in operands["rows"]:
            args.append("--row=" + ",".join(row))
        args.extend(["--columns", str(operands["columns"])])
        if "rhs" in operands:
            args.append("--rhs=" + ",".join(operands["rhs"]))
    args.append("--json")
    return shlex.join(args)


@cache
def _reserved_names():
    from .session import new_session

    session = new_session(None)
    return frozenset(("I", "J", "result", "__debug__", *session.builtins, *session.reserved))


def _script(request, prepared, generator_text):
    if request["operation"] == "matrix-analysis":
        args = [repr(prepared["rows"]), f"columns={prepared['columns']}", f"compute={request['compute']!r}"]
        if "rhs" in prepared:
            args.append(f"rhs={prepared['rhs']!r}")
        return f"result = matrix_analysis({', '.join(args)})"
    if "ideal" in prepared and not request["ring"]["variables"] and request["ring"]["order"] != "grevlex":
        return None
    if "grading" in request["ring"] or "parameters" in request["operands"] or "relations" in request["ring"] or request["operation"] in (
            "ideal", "hensel-factors", "quotient-ring", "ae-codimension", "polynomial-arithmetic", "modular-arithmetic",
            "jacobian-ring"):
        # Preserve the original operands for one-shot declarations, quotient
        # operations and ordered maps without expanding polynomials for presentation.
        return None
    # Each ideal declaration has its own line. The polynomial operands share
    # the operation line. Check all three before formatting any polynomial.
    polynomial_args = (prepared[key] for key in ("polynomial", "other_polynomial", "numerator", "denominator")
                       if key in prepared)
    if any(_arguments_too_long(group) for group in
           (prepared.get("ideal", ()), prepared.get("other_ideal", ()), prepared.get("prime", ()), polynomial_args)):
        return None
    names = request["ring"]["variables"]
    reserved = _reserved_names()
    if any(not name.isidentifier() or iskeyword(name) or name in reserved for name in names):
        return None

    variables = ", ".join(names)
    lines = []
    if names:
        labels = ", ".join(map(json.dumps, names))
        order_option = "" if request["ring"]["order"] == "grevlex" else ", order=" + repr(request["ring"]["order"])
        lines.append(f"{variables} = coordinates({labels}, coeffs=QQ{order_option})")
    for var, key in (("I", "ideal"), ("J", "other_ideal"), ("J", "prime")):
        if key not in prepared:
            continue
        generators = prepared[key]
        args = list(generator_text[key]) if generator_text is not None else [str(poly) for poly in generators]
        if all(poly.is_number for poly in generators):
            args.append(f"variables=[{variables}]")
        args.append(f"order={request['ring']['order']!r}")
        lines.append(f"{var} = ideal({', '.join(args)})")
    op = request["operation"]
    args = ["I"]
    if "ideal" not in prepared:
        args = [str(prepared[key]) for key in ("polynomial", "other_polynomial") if key in prepared]
        if op == "resultant":
            args.extend(prepared["variables"])
        args.extend([f"variables=[{variables}]", f"order={request['ring']['order']!r}"])
    elif op in ("normal-form", "membership", "local-normal-form", "bernstein-quotient"):
        args.insert(0, str(prepared["polynomial"]))
    elif op in ("ideal-power", "symbolic-power"):
        args.append(prepared["exponent"])
    elif op == "saturation":
        args.append(str(prepared["polynomial"]))
    elif op == "localization":
        args.append("J")
        args.extend(f"{key}={prepared[key]}" for key in ("numerator", "denominator") if key in prepared)
    elif op in ("intersection", "quotient", "ideal-sum", "ideal-product"):
        args.append("J")
    elif op == "eliminate":
        args.extend(prepared["variables"])
    if "point" in prepared:
        args.append(f"point={prepared['point']!r}")
    if "roots" in prepared:
        args.append(f"roots={prepared['roots']!r}")
    if "degrees" in prepared:
        args.append("degrees=[" + ", ".join(map(integer_text, prepared["degrees"])) + "]")
    args.append(f"compute={request['compute']!r}")
    lines.append(f"result = {op.replace('-', '_')}({', '.join(args)})")
    # Long, expanded polynomials are easier to replay from their input strings.
    # This also avoids the evaluator's recursion and decimal-literal limits.
    if any(len(line) > _MAX_SCRIPT_LINE for line in lines):
        return None
    return "\n".join(lines)


def make_replay(request, prepared, *, generator_text=None):
    """Render original operands at the shell and parsed exact values in a script."""
    script = _script(request, prepared, generator_text)
    if script is None:
        replay_request = request
        if "degrees" in request["operands"]:
            # Quoted decimal integers replay even in a digit-limited host.
            operands = dict(request["operands"], degrees=list(map(integer_text, prepared["degrees"])))
            replay_request = dict(request, operands=operands)
        source = json.dumps(replay_request, ensure_ascii=False)
        script = f"result = algebra_request({source!r})"
    return {"command": _command(request), "script": script + "\nprint(result.json)\n"}
