"""One rational ideal arithmetic protocol for the Atlas CLI, HTTP and sessions."""
import json
import re
from subprocess import TimeoutExpired

from .algebra_replay import make_replay
from .polynomial import InputError, check_expression_digits, integer_from_decimal, integer_text, parse_expression
from .rational_point import normalize_point


LOCAL_QUOTIENT_OPERANDS = {
    "local-quotient-basis": ("ideal",),
    "local-jacobian-algebra": ("polynomial",),
    "milnor-number": ("polynomial",),
    "tjurina-number": ("polynomial",),
}
LOCAL_STANDARD_OPERANDS = {
    "local-standard-basis": ("ideal",),
    "local-normal-form": ("ideal", "polynomial"),
}
HILBERT_SAMUEL_OPERANDS = {
    "hilbert-samuel-function": ("ideal",),
    "hilbert-samuel-multiplicity": ("ideal",),
}
TANGENT_CONE_OPERANDS = {
    "tangent-cone": ("ideal",),
    "tangent-cone-hilbert-series": ("ideal",),
}
TANGENT_SPACE_OPERANDS = {
    "zariski-tangent-space": ("ideal",),
    "embedding-dimension": ("ideal",),
}
LOCAL_DIMENSION_OPERANDS = {
    "local-dimension": ("ideal",),
    "local-smoothness": ("ideal",),
}
POINT_OPERATIONS = (LOCAL_QUOTIENT_OPERANDS.keys() | LOCAL_STANDARD_OPERANDS.keys()
                    | HILBERT_SAMUEL_OPERANDS.keys() | TANGENT_CONE_OPERANDS.keys()
                    | TANGENT_SPACE_OPERANDS.keys() | LOCAL_DIMENSION_OPERANDS.keys()
                    | {"bernstein-sato", "bernstein-point-quotient", "bernstein-quotient"})
QUOTIENT_ACTION_OPERANDS = {
    "declare": (),
    **dict.fromkeys(("reduce", "negate", "unit", "inverse"), ("polynomial",)),
    **dict.fromkeys(("add", "subtract", "multiply", "equal", "divide"), ("polynomial", "other_polynomial")),
    "power": ("polynomial", "exponent"),
}
POLYNOMIAL_ACTION_OPERANDS = {
    **dict.fromkeys(("add", "subtract", "multiply", "divide"), ("other_polynomial",)),
    "power": ("exponent",),
    "differentiate": ("variable",),
    "substitute": ("images",),
}
PRESENTATION_OPERATIONS = {"ring-presentation": "ring-presentation", "localized-ring": "localization"}

OPERATION_OPERANDS = {
    **dict.fromkeys(PRESENTATION_OPERATIONS, ("parameters",)),
    "matrix-analysis": ("rows",),
    "modular-arithmetic": ("action", "values", "modulus"),
    "polynomial-arithmetic": ("action", "polynomial"),
    "ae-codimension": ("components",),
    "bernstein-sato": ("polynomial",),
    "bernstein-point-quotient": ("polynomial",),
    "bernstein-quotient": ("polynomial", "ideal"),
    "gcd": ("polynomial", "other_polynomial"),
    "hensel-factors": ("polynomial", "factors", "modulus"),
    "extended-gcd": ("polynomial", "other_polynomial"),
    "cancel-fraction": ("polynomial", "other_polynomial"),
    "polynomial-division": ("polynomial", "other_polynomial"),
    "resultant": ("polynomial", "other_polynomial", "variables"),
    "factor": ("polynomial",),
    "absolute-factor": ("polynomial",),
    "squarefree-factor": ("polynomial",),
    "ideal": ("ideal",),
    "groebner": ("ideal",),
    "normal-form": ("ideal", "polynomial"),
    "membership": ("ideal", "polynomial"),
    "eliminate": ("ideal", "variables"),
    "radical": ("ideal",),
    "ideal-sum": ("ideal", "other_ideal"),
    "ideal-product": ("ideal", "other_ideal"),
    "ideal-power": ("ideal", "exponent"),
    "symbolic-power": ("ideal", "exponent"),
    "primary-decomposition": ("ideal",),
    "normalization": ("ideal",),
    "localization": ("ideal", "prime"),
    "intersection": ("ideal", "other_ideal"),
    "quotient": ("ideal", "other_ideal"),
    "quotient-ring": ("ideal",),
    "saturation": ("ideal", "polynomial"),
    "dimension": ("ideal",),
    "quotient-basis": ("ideal",),
    "multiplicity": ("ideal",),
    "hilbert-series": ("ideal",),
    "jacobian-ring": ("polynomial", "steps"),
    **LOCAL_QUOTIENT_OPERANDS,
    **LOCAL_STANDARD_OPERANDS,
    **HILBERT_SAMUEL_OPERANDS,
    **TANGENT_CONE_OPERANDS,
    **TANGENT_SPACE_OPERANDS,
    **LOCAL_DIMENSION_OPERANDS,
}
BASIS_OPERATIONS = ("groebner", "normal-form", "membership")
QUOTIENT_IDEAL_OPERATIONS = frozenset((*BASIS_OPERATIONS, "ideal", "ideal-sum", "ideal-product",
                                       "ideal-power", "quotient-ring"))


def error_record(code, message):
    return {"status": "error", "error": {"code": code, "message": message}}


def _fields(value, label, required, optional=()):
    if not isinstance(value, dict):
        raise InputError(f"{label} must be an object.")
    for key in required:
        if key not in value:
            raise InputError(f"Missing {label} field: {key}.")
    for key in value:
        if key not in required and key not in optional:
            raise InputError(f"Unknown {label} field: {key!r}.")


def _names(names):
    if not isinstance(names, list) or any(
        not isinstance(name, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,23}", name)
        for name in names
    ):
        raise InputError("Use an array of variable names of up to 24 letters, digits or underscores, starting with a letter.")
    if len(set(names)) != len(names):
        raise InputError("Choose distinct variable names.")
    return names


def _grading(weights, names):
    if not isinstance(weights, list) or len(weights) != len(names) or any(
            type(w) is not int and not (isinstance(w, str) and re.fullmatch(r"[+-]?[0-9]+", w)) for w in weights):
        raise InputError("Supply one integer grading weight per variable.")
    return [integer_text(w if type(w) is int else integer_from_decimal(w)) for w in weights]


def _polynomial_list(rows, label):
    if not isinstance(rows, list) or not all(isinstance(row, str) for row in rows):
        raise InputError(f"{label} must be an array of polynomial strings.")


def _presentation_parameters(operation, parameters, names):
    """Validate public operands before extending the presentation with a coefficient axis."""
    common = ("action", "generators", "polynomial", "grading")
    if operation == "ring-presentation":
        specific = ("source_variables", "images", "contraction")
    else:
        specific = ("kind", "element", "prime", "primes", "quotient_relations", "other_generators",
                    "left", "right", "exponent")
    _fields(parameters, "parameters", (), common + specific)
    params = parameters.copy()
    for key in ("generators", "other_generators", "quotient_relations", "contraction", "prime"):
        if key in params:
            _polynomial_list(params[key], key)
    if "polynomial" in params and not isinstance(params["polynomial"], str):
        raise InputError("polynomial must be a polynomial string.")
    if "grading" in params:
        params["grading"] = _grading(params["grading"], names)
    if params.get("action") == "kernel":
        source = _names(params.get("source_variables"))
        images = params.get("images")
        _polynomial_list(images, "images")
        if len(images) != len(source):
            raise InputError("Supply one polynomial image per source coordinate.")
    if operation == "localized-ring":
        if params.get("kind") not in (None, "at_primes", "invert", "total"):
            raise InputError("Choose at_primes, invert or total for the localization kind.")
        if params.get("kind") == "invert" and not isinstance(params.get("element"), str):
            raise InputError("Supply the element to invert as a polynomial string.")
        if "primes" in params and not isinstance(params["primes"], list):
            raise InputError("Supply an array of prime ideals.")
        for rows in params.get("primes", ()):
            _polynomial_list(rows, "Each prime")
    return params


def _degrees(values):
    if not isinstance(values, list):
        raise InputError("degrees must be an array of nonnegative integers.")
    degrees = []
    for value in values:
        if isinstance(value, str) and re.fullmatch(r"[0-9]+", value):
            value = integer_from_decimal(value)
        if type(value) is not int or value < 0:
            raise InputError("Each degree must be a nonnegative integer or an unsigned decimal string.")
        degrees.append(value)
    return degrees


def _request(data):
    _fields(data, "request", ("operation", "ring", "operands"), ("compute",))
    operation = data["operation"]
    if operation == "ae_codimension":
        operation = "ae-codimension"
    if not isinstance(operation, str) or operation not in OPERATION_OPERANDS:
        raise InputError("Unknown algebra operation. Choose " + ", ".join(OPERATION_OPERANDS) + ".")
    compute = data.get("compute", "auto")
    if compute not in ("cpu", "auto", "gpu"):
        raise InputError("Choose cpu, auto or gpu for compute.")

    ring = data["ring"]
    _fields(ring, "ring", ("variables",), ("field", "order", "relations", "grading"))
    names = _names(ring["variables"])
    if operation == "ae-codimension" and not names:
        raise InputError("A map germ requires at least one source coordinate.")
    field = ring.get("field", "QQ")
    if isinstance(field, dict) and (operation == "polynomial-arithmetic"
                                   or operation in PRESENTATION_OPERATIONS and "embedding" in field):
        from .marked_arithmetic import checked_field
        field = checked_field(field, names)
    elif isinstance(field, dict) and operation in PRESENTATION_OPERATIONS:
        from .finite_fields import archived_field
        try:
            field = archived_field(field).declaration
        except (ValueError, TypeError) as error:
            raise InputError(str(error)) from error
        if field.get("generator") in names:
            raise InputError("A coordinate name would shadow the coefficient-field generator.")
    elif field != "QQ":
        raise InputError("The supported coefficient field is QQ.")
    order = ring.get("order", "grevlex")
    if order not in ("lex", "grevlex"):
        raise InputError("Unsupported monomial order. Choose lex or grevlex.")

    operands = data["operands"]
    optional = ("point",) if operation in POINT_OPERATIONS else ()
    if operation in ("bernstein-sato", "bernstein-quotient"):
        optional += ("roots",)
    if operation == "hilbert-samuel-function":
        optional += ("degrees",)
    if operation == "localization":
        optional += ("numerator", "denominator")
    if operation == "jacobian-ring":
        optional += ("seconds", "schema")
    required = OPERATION_OPERANDS[operation]
    if operation == "matrix-analysis":
        optional += ("rhs", "columns")
        if names:
            raise InputError("A rational matrix has scalar entries. Use an empty variable list.")
    if operation == "modular-arithmetic":
        if names:
            raise InputError("A modular batch takes scalar integers. Use an empty variable list.")
        optional += ("other", "other_modulus", "field_polynomial")
    if operation == "polynomial-arithmetic" and isinstance(operands, dict):
        action = operands.get("action")
        if not isinstance(action, str) or action not in POLYNOMIAL_ACTION_OPERANDS:
            raise InputError("Choose a polynomial action from " + ", ".join(POLYNOMIAL_ACTION_OPERANDS) + ".")
        required += POLYNOMIAL_ACTION_OPERANDS[action]
    if operation == "quotient-ring" and isinstance(operands, dict):
        action = operands.get("action", "declare")
        if not isinstance(action, str) or action not in QUOTIENT_ACTION_OPERANDS:
            raise InputError("Choose a quotient-ring action: " + ", ".join(QUOTIENT_ACTION_OPERANDS) + ".")
        operands = dict(operands, action=action)
        required += ("action", *QUOTIENT_ACTION_OPERANDS[action])
    _fields(operands, "operands", required, optional)
    if operation == "hensel-factors":
        from .modular_batch import integer
        if not isinstance(operands["factors"], list) or len(operands["factors"]) != 2:
            raise InputError("Supply two ordered polynomial factors for Hensel lifting.")
        operands = dict(operands, modulus=integer(operands["modulus"]))
    if operation == "modular-arithmetic":
        from .modular_batch import operands as modular_operands
        operands = modular_operands(**operands)
    if operation == "matrix-analysis":
        from .matrix_algebra import matrix_operands
        operands = matrix_operands(**operands)
    if "variable" in operands and operands["variable"] not in names:
        raise InputError("Choose a declared coordinate for differentiation.")
    if "images" in operands and (not isinstance(operands["images"], list)
                                or len(operands["images"]) != len(names)
                                or not all(isinstance(f, str) for f in operands["images"])):
        raise InputError("Supply one polynomial image per coordinate, in declaration order.")
    if "exponent" in operands:
        exponent = operands["exponent"]
        if type(exponent) is int:
            exponent = integer_text(exponent)
        signed = operation == "quotient-ring"
        if not isinstance(exponent, str) or not re.fullmatch(r"[+-]?[0-9]+" if signed else r"[0-9]+", exponent):
            if signed:
                raise InputError("The quotient-ring exponent must be a signed decimal integer.")
            raise InputError("The exponent must be a nonnegative integer or an unsigned decimal string.")
        digits = exponent.lstrip("+-").lstrip("0") or "0"
        operands = dict(operands, exponent=("-" if exponent.startswith("-") and digits != "0" else "") + digits)
    if "degrees" in operands:
        operands = dict(operands, degrees=_degrees(operands["degrees"]))
    if "roots" in operands:
        from .bernstein_sato import root_values
        operands = dict(operands, roots=root_values(operands["roots"]))
    if operation == "jacobian-ring":
        from .jacobian_ring import budget, check_steps
        check_steps(operands["steps"])
        if "seconds" in operands:
            # One budget for the preparation and every step, on every route; JSON gives a number.
            if type(operands["seconds"]) not in (int, float):
                raise InputError("seconds must be a positive number.")
            budget(operands["seconds"])
        if names and len(names) < 2:
            raise InputError("A projective hypersurface needs at least two coordinates.")
        schema = operands.get("schema", 1)
        if type(schema) is not int or schema != 1:
            raise InputError("This jacobian-ring request uses schema " + json.dumps(operands["schema"]) +
                             "; this version of Atlas reads schema 1.")
    if "point" in operands:
        operands = dict(operands, point=normalize_point(operands["point"], len(names)))
    elif operation in LOCAL_STANDARD_OPERANDS:
        # These two operations have always returned an explicit origin point.
        operands = dict(operands, point=["0"] * len(names))
    for key in ("ideal", "other_ideal", "prime", "components", "factors"):
        if key in operands:
            _polynomial_list(operands[key], key)
    if "components" in operands and not operands["components"]:
        raise InputError("A map germ requires at least one target component.")
    for key in ("polynomial", "other_polynomial", "numerator", "denominator"):
        if key in operands and not isinstance(operands[key], str):
            raise InputError(f"{key} must be a polynomial string.")
    if "variables" in operands:
        removed = _names(operands["variables"])
        if operation == "resultant":
            if len(removed) != 1 or removed[0] not in names:
                raise InputError("Choose exactly one declared variable to eliminate for the resultant.")
        elif not removed or any(v not in names for v in removed):
            raise InputError("Choose one or more declared variables to eliminate.")

    parent = {"field": field, "variables": names, "order": order}
    if "grading" in ring:
        parent["grading"] = _grading(ring["grading"], names)
    if operation in PRESENTATION_OPERATIONS:
        operands = dict(parameters=_presentation_parameters(operation, operands["parameters"], names))
    if "relations" in ring:
        if operation not in QUOTIENT_IDEAL_OPERATIONS and operation not in PRESENTATION_OPERATIONS:
            raise InputError(f"{operation} is not yet available over a quotient ring.")
        if operation == "quotient-ring" and operands["action"] != "declare":
            raise InputError("Use the declare action to take the quotient by an ideal of a quotient ring.")
        relations = ring["relations"]
        _polynomial_list(relations, "ring.relations")
        parent["relations"] = relations
    return {"operation": operation, "ring": parent, "operands": operands, "compute": compute}


def _success(request, operands, result, execution):
    """Keep ring metadata in sync with the coordinates returned by the kernel."""
    source = request["ring"]
    if "grading" in source and result["ring"] is not source:
        weights = dict(zip(source["variables"], source["grading"]))
        result["ring"]["grading"] = [weights[name] for name in result["ring"]["variables"]]
    return {"status": "ok", "operation": request["operation"], "result": result,
            "execution": execution, "replay": make_replay(request, operands)}


def dispatch(data, *, known_basis=False, try_bounded_quotient=False, standard_generators=False):
    """Compute a structured success record, raising for invalid or unfinished work.

    known_basis is private worker metadata supplied only for a basis previously
    returned to a session or retained by the HTTP server. For a quotient parent
    it certifies only the defining relations, never the input ideal. Public
    generator arrays always require a fresh basis calculation.
    """
    from . import native_polynomial as native
    from .algebra_execution import algebra_execution

    request = _request(data)
    operation, ring = request["operation"], request["ring"]
    names = ring["variables"]
    field = ring["field"]
    if operation in PRESENTATION_OPERATIONS:
        from .kernel_json import kernel_json
        params = dict(request["operands"]["parameters"])
        relations = ring.get("relations", [])
        descriptor = {"kind": "rational"} if field == "QQ" else field
        if params.get("action") == "homogeneous":
            params.setdefault("grading", ring.get("grading", ["0"] * len(names)))
        if isinstance(field, dict) and "embedding" in field:
            generator, modulus = field["generator"], field["minimal_polynomial"]
            names, relations = [*names, generator], [*relations, modulus]
            descriptor = {"kind": "rational"}
            params.update(coefficient_axis=True, modulus=modulus)
            if "grading" in params:
                params["grading"] = [*params["grading"], "0"]
            if "primes" in params:
                params["primes"] = [[*rows, modulus] for rows in params["primes"]]
            if "prime" in params:
                params["prime"] = [*params["prime"], modulus]
            if params.get("action") == "kernel":
                params["source_variables"] = [*params["source_variables"], generator]
                params["images"] = [*params["images"], generator]
        with algebra_execution(request["compute"]) as execution:
            value = kernel_json("atlas_prime_resolution", PRESENTATION_OPERATIONS[operation], **params,
                                variables=names, coefficient_field=descriptor, order=ring["order"], relations=relations)
            observed = execution.report()
        result = dict(type="presentation-value", value=value, ring=ring, action=params.get("action"))
        return _success(request, request["operands"], result, observed)
    modulus = None
    if isinstance(field, dict):
        names = [*names, field["generator"]]
        modulus = field["minimal_polynomial"]
    variables = tuple(native.Symbol(name) for name in names)
    operands = request["operands"].copy()

    def parse(text):
        try:
            terms = parse_expression(text, names, coefficient_modulus=modulus)
        except UnicodeEncodeError as exc:
            raise InputError("A polynomial string must contain valid Unicode.") from exc
        return native.from_terms(variables, terms)

    # These point operations produce a complete execution trace in one scoped
    # native CPU call. Nested callers keep the enclosing replay accounting.
    if operation in LOCAL_DIMENSION_OPERANDS and request["compute"] == "cpu":
        from .native_library import current_replay_scope
        if current_replay_scope() is None:
            from time import perf_counter_ns
            from .local_dimension import calculate_cpu
            started = perf_counter_ns()
            operands["ideal"] = [parse(text) for text in operands["ideal"]]
            result, observed = calculate_cpu(operation, ring, operands, canonical=True, started=started)
            return _success(request, operands, result, observed)

    if "relations" in ring:
        from .algebra_ideals import quotient_ideal
        with algebra_execution(request["compute"]) as execution:
            result = quotient_ideal(operation, ring, operands, known_relations=known_basis,
                                   try_bounded=try_bounded_quotient, standard_generators=standard_generators)
            if result is None:
                return None
            observed = execution.report()
        return _success(request, operands, result, observed)

    with algebra_execution(request["compute"]) as execution:
        for key in ("ideal", "other_ideal", "prime", "images", "factors"):
            if key in operands:
                operands[key] = [parse(text) for text in operands[key]]
        for key in ("polynomial", "other_polynomial", "numerator", "denominator"):
            if key in operands:
                operands[key] = parse(operands[key])
        result_operands = operands
        handler_options = {}
        if operation in BASIS_OPERATIONS:
            from . import algebra_groebner as handler
            if known_basis:
                basis = handler.basis_from_reduced(operands["ideal"], variables, order=ring["order"])
                result_operands = dict(operands, ideal=basis)
        elif operation in ("gcd", "hensel-factors", "cancel-fraction", "extended-gcd", "polynomial-division", "factor", "squarefree-factor", "absolute-factor", "resultant", "polynomial-arithmetic"):
            from . import algebra_polynomial as handler
        elif operation in ("bernstein-sato", "bernstein-point-quotient", "bernstein-quotient"):
            from . import bernstein_sato as handler
        elif operation in ("ae-codimension", "quotient-basis", "multiplicity") or operation in LOCAL_QUOTIENT_OPERANDS:
            from . import local_algebra as handler
            if known_basis and operation == "multiplicity":
                handler_options["known_basis"] = True
        elif operation in LOCAL_STANDARD_OPERANDS:
            from . import local_standard as handler
            if known_basis and operation == "local-normal-form":
                handler_options["known_basis"] = True
        elif operation in HILBERT_SAMUEL_OPERANDS:
            from . import hilbert_samuel as handler
        elif operation == "hilbert-series":
            from . import hilbert_series as handler
        elif operation == "jacobian-ring":
            from . import jacobian_ring as handler
        elif operation in TANGENT_CONE_OPERANDS:
            from . import tangent_cone as handler
        elif operation == "modular-arithmetic":
            from . import modular_batch as handler
        elif operation == "matrix-analysis":
            from . import matrix_algebra as handler
        elif operation in TANGENT_SPACE_OPERANDS:
            from . import zariski_tangent as handler
        elif operation in LOCAL_DIMENSION_OPERANDS:
            from . import local_dimension as handler
        else:
            from . import algebra_ideals as handler
            if known_basis and operation == "quotient-ring":
                handler_options["known_basis"] = True
        result = handler.handle(operation, ring, result_operands, **handler_options)
        observed = execution.report()
    return _success(request, operands, result, observed)


def calculate_algebra(request, *, known_basis=False, timeout=None, owner=None, _typed_map=False, standard_generators=False):
    """Run one operation in an isolated worker and return (HTTP status, record)."""
    from .worker_process import run_worker

    args = ["engine.algebra_worker"]
    if standard_generators:
        args.append("--standard-quotient-generators")
    elif known_basis:
        args.append("--known-basis")
    try:
        if isinstance(request, dict) and request.get("operation") in ("ae-codimension", "ae_codimension"):
            try:
                request = _request(request)
                if not _typed_map:
                    check_expression_digits(request["operands"]["components"], request["ring"]["variables"])
            except InputError as error:
                return 400, error_record("invalid_request", str(error))
            if (request["compute"] in ("auto", "cpu")
                    and all(s.isascii() for s in request["operands"]["components"])):
                return run_worker(args, request, timeout, owner=owner,
                                  native_command=["native/build/local_algebra", "--ae-worker"])
        # Send integers as decimal strings across the worker boundary, where
        # the host's JSON encoder may enforce a decimal digit limit.
        operands = request.get("operands") if isinstance(request, dict) else None
        if isinstance(operands, dict):
            wire_operands = operands.copy()
            if request.get("operation") in ("matrix-analysis", "modular-arithmetic", "hensel-factors"):
                try:
                    wire_operands = _request(request)["operands"]
                except InputError as error:
                    return 400, error_record("invalid_request", str(error))
            if type(operands.get("exponent")) is int:
                wire_operands["exponent"] = integer_text(operands["exponent"])
            for key in ("point", "degrees"):
                if isinstance(operands.get(key), list):
                    wire_operands[key] = [integer_text(v) if type(v) is int else v for v in operands[key]]
            request = dict(request, operands=wire_operands)
        if isinstance(request, dict) and request.get("compute") == "gpu":
            # Explicit GPU requests reuse a worker whose device is already initialized.
            from .device_worker import run as run_warm
            answer = run_warm(args[1:], request, timeout, owner)
            if answer is not None:
                return answer
        return run_worker(args, request, timeout, owner=owner)
    except (TypeError, ValueError, RecursionError):
        return 400, error_record("invalid_request", "Send a JSON algebra request.")
    except TimeoutExpired:
        return 422, error_record("computation_limit", "Algebra worker reached its time limit.")
    except (OSError, RuntimeError):
        return 503, error_record("worker_unavailable", "Algebra worker stopped before returning an exact result.")
