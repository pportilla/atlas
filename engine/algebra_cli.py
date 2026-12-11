"""Shell commands for exact polynomial and ideal arithmetic."""

import argparse
import json
import re
import sys

from .exact_json import result_json
from .polynomial import integer_text
from .series_display import format_hilbert_series


OPERATION_DESCRIPTIONS = {
    "ring-presentation": "compute an ideal predicate, basis or map kernel in a ring presentation",
    "localized-ring": "compute with fractions and ideals in a localized ring",
    "modular-arithmetic": "compute exact modular arithmetic, reconstruction and Hensel lifts",
    "matrix-analysis": "compute exact rational linear algebra and solve a system",
    "polynomial-arithmetic": "compute an exact arithmetic operation on rational polynomials",
    "ae-codimension": "compute the extended left-right codimension of a map germ at the origin",
    "ae-codimension-tm-filt": "compute the extended left-right codimension of a map germ by the ThomMather Filt method",
    "ae-codimension-tm-alg": "compute the extended left-right codimension of a map germ by the ThomMather AeAlg method",
    "ae-codimension-tm-global": "compute the extended left-right codimension of a map germ by the ThomMather Global method",
    "ae-codimension-tm-init": "compute the extended left-right codimension of a map germ through a quasi-homogeneous initial part",
    "pushforward-presentation": "present the source ring of a finite polynomial map as a module over the target and compute its Fitting ideals",
    "gcd": "compute the monic greatest common divisor of two polynomials",
    "hensel-factors": "lift two monic coprime polynomial factors from a prime to its square",
    "extended-gcd": "compute a univariate GCD and its Bézout coefficients",
    "cancel-fraction": "reduce a polynomial fraction to coprime numerator and monic denominator",
    "polynomial-division": "divide a polynomial by one nonzero divisor",
    "resultant": "compute the resultant of two polynomials in one variable over QQ",
    "factor": "factor a polynomial over QQ into monic irreducible factors",
    "absolute-factor": "factor a rational polynomial over the algebraic closure of QQ",
    "squarefree-factor": "group the square-free factors of a rational polynomial by multiplicity",
    "ideal": "declare an ideal from ordered generators",
    "groebner": "compute a reduced Gröbner basis",
    "normal-form": "reduce a polynomial modulo an ideal",
    "membership": "test whether a polynomial belongs to an ideal",
    "eliminate": "eliminate variables from an ideal",
    "radical": "compute the radical of a polynomial ideal over QQ",
    "quotient-ring": "declare a quotient ring over QQ and compute with its residue classes",
    "ideal-sum": "form the sum of two polynomial ideals over QQ",
    "ideal-product": "form the product of two polynomial ideals over QQ",
    "ideal-power": "compute an ordinary power of a polynomial ideal over QQ",
    "symbolic-power": "compute a symbolic power of a prime or radical ideal over QQ",
    "localization": "localize an ideal at a prime and optionally test a fraction",
    "normalization": "normalize an affine algebra over QQ and return its component maps",
    "primary-decomposition": "compute primary components and associated primes of an ideal over QQ",
    "intersection": "intersect two ideals",
    "quotient": "compute the quotient of two ideals",
    "saturation": "saturate an ideal by a polynomial",
    "dimension": "compute the Krull dimension of the quotient ring",
    "multiplicity": "compute the dimension over QQ of a finite-colength quotient across all its points",
    "hilbert-series": "compute the standard graded Hilbert series of a quotient by a homogeneous ideal over QQ",
    "jacobian-ring": "prepare the graded Jacobian ring of a projective hypersurface and run cohomology steps",
    "tangent-cone": "compute the homogeneous ideal of the tangent cone at a rational point",
    "zariski-tangent-space": "compute the linear equations and a basis of tangent directions at a rational point",
    "embedding-dimension": "compute the dimension of the Zariski tangent space at a rational point",
    "local-dimension": "compute the Krull dimension of the local ring at a rational point",
    "local-smoothness": "test smoothness at a rational point and show its local and embedding dimensions",
    "tangent-cone-hilbert-series": "compute the graded Hilbert series of the tangent cone at a rational point",
    "hilbert-samuel-function": "compute local quotient lengths and graded dimensions at the requested degrees",
    "hilbert-samuel-multiplicity": "compute the Hilbert–Samuel multiplicity of the local quotient",
    "quotient-basis": "compute a vector space basis of the global quotient algebra over QQ",
    "local-quotient-basis": "compute a vector space basis of the quotient algebra at a rational point",
    "local-standard-basis": "compute a standard basis of an ideal at a rational point",
    "local-normal-form": "reduce a polynomial modulo an ideal at a rational point",
    "local-jacobian-algebra": "compute the Jacobian generators and quotient basis at a rational point",
    "milnor-number": "compute the dimension over QQ of the Jacobian algebra at a rational point",
    "tjurina-number": "compute the quotient dimension over QQ by f and its partial derivatives at a rational point",
}


class _OperandParser(argparse.ArgumentParser):
    def parse_known_args(self, args=None, namespace=None):
        # argparse treats a quoted polynomial such as '-x+1' as another option.
        # Attach it to the preceding operand flag just as in '--gen=-x+1'.
        if args is not None:
            tokens = []
            for token in args:
                if (tokens and tokens[-1] in ("--relation", "--component", "--gen", "--other-gen", "--prime", "--numerator", "--denominator", "--poly", "--other-poly", "--point", "--degrees", "--image", "--row", "--rhs")
                        and token.startswith("-") and token != "--"
                        and (token == "-h" or token.partition("=")[0] not in self._option_string_actions)):
                    tokens[-1] += "=" + token
                else:
                    tokens.append(token)
            args = tokens
        return super().parse_known_args(args, namespace)


def _coefficient_field(value):
    if value.lstrip().startswith("{"):
        try:
            return json.loads(value)
        except ValueError as exc:
            raise argparse.ArgumentTypeError("Use a JSON object for the marked coefficient field.") from exc
    return value


def _comma_list(value):
    return [name.strip() for name in value.split(",")] if value.strip() else []


def _integer_entries(text):
    if text.lstrip().startswith("["):
        import json
        return json.loads(text)
    return _comma_list(text)


def _step(text):
    try:
        step = json.loads(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Write each step as a JSON object.") from exc
    if not isinstance(step, dict):
        raise argparse.ArgumentTypeError("Write each step as a JSON object.")
    return step


def register_parser(subparsers):
    from .algebra import (OPERATION_OPERANDS, POINT_OPERATIONS, POLYNOMIAL_ACTION_OPERANDS,
                          QUOTIENT_ACTION_OPERANDS, QUOTIENT_IDEAL_OPERATIONS)

    command = subparsers.add_parser("algebra", help="compute with polynomials and ideals over QQ")
    operations = command.add_subparsers(dest="operation", required=True, parser_class=_OperandParser)
    command.command_names = operations.choices
    for name, keys in OPERATION_OPERANDS.items():
        parser = operations.add_parser(name, aliases=["localize"] if name == "localization" else [],
                                       help=OPERATION_DESCRIPTIONS[name], description=OPERATION_DESCRIPTIONS[name])
        parser.set_defaults(operation=name)
        parser.add_argument("--grading", type=_comma_list, metavar="W1,W2", help="ordered integer grading weights")
        if "parameters" in keys:
            parser.add_argument("--parameters", type=_step, required=True, metavar="JSON", help="native action and operands")
        if name == "ae-codimension":
            parser.epilog = (
                "Each component must vanish at the origin. With --json, result.finite is\n"
                "true for an exact integer in result.value, false for a proof of infinity,\n"
                "or null for an inconclusive calculation. In the last case, read\n"
                "result.lower_bound and result.reason.\n\n"
                "Example\n  ./atlas algebra ae-codimension --vars t --component 't^2' --component 't^3'"
            )
            parser.formatter_class = argparse.RawDescriptionHelpFormatter
        parser.add_argument("--vars", type=_comma_list, required=name not in ("matrix-analysis", "modular-arithmetic"), default=[], metavar="x,y",
                            help="ordered variables, highest priority first")
        if name == "hensel-factors":
            parser.add_argument("--factor", dest="factors", action="append", required=True, metavar="POLY",
                                help="one of two ordered monic factors modulo the prime (repeat twice)")
            parser.add_argument("--modulus", required=True, help="positive prime modulus")
        if name == "modular-arithmetic":
            from .modular_batch import ACTIONS
            parser.add_argument("--action", choices=ACTIONS, required=True)
            parser.add_argument("--values", type=_integer_entries, required=True)
            parser.add_argument("--modulus", required=True)
            parser.add_argument("--other", type=_integer_entries, help="operand list or polynomial coefficients, constant first")
            parser.add_argument("--other-modulus", help="second CRT modulus")
            parser.add_argument("--field-polynomial", type=_comma_list, help="monic finite-field relation, constant first")
        if name == "matrix-analysis":
            parser.add_argument("--row", dest="rows", action="append", default=[], type=_comma_list,
                                help="a comma-separated rational matrix row, repeat for each row")
            parser.add_argument("--rhs", type=_comma_list, help="right-hand side in row order")
            parser.add_argument("--columns", type=int, help="column count, including matrices with no rows")
        parser.add_argument("--field", type=_coefficient_field, metavar="FIELD",
                            help="coefficient field (default QQ); polynomial-arithmetic also accepts a marked field as JSON")
        order_help = ("tie-breaker among terms of lowest degree in translated coordinates (default: grevlex)"
                      if name in POINT_OPERATIONS else "monomial order (default: grevlex)")
        parser.add_argument("--order", metavar="{lex,grevlex}", help=order_help)
        if name in QUOTIENT_IDEAL_OPERATIONS or "parameters" in keys:
            parser.add_argument("--relation", dest="relations", action="append", metavar="POLY",
                                help="defining relation of the parent quotient ring (repeatable)")
            parser.add_argument("--quotient-ring", action="store_true",
                                help="use a quotient parent even with no defining relations")
        if "ideal" in keys:
            parser.add_argument("--gen", dest="ideal", action="append", default=[], metavar="POLY",
                                help="ideal generator (repeatable; omit for the zero ideal)")
        if "components" in keys:
            parser.add_argument("--component", "--gen", dest="components", action="append", default=[], metavar="POLY",
                                help="map component in target coordinate order (repeatable)")
        if name == "quotient-ring":
            parser.add_argument("--action", metavar="ACTION", default="declare",
                                help="quotient-ring action (default: declare): " + ", ".join(QUOTIENT_ACTION_OPERANDS))
            parser.add_argument("--poly", dest="polynomial", metavar="POLY", help="first residue class representative")
            parser.add_argument("--other-poly", dest="other_polynomial", metavar="POLY", help="second residue class representative")
            parser.add_argument("--exponent", metavar="N", help="signed integer for the power action")
        if name == "polynomial-arithmetic":
            parser.add_argument("--action", choices=POLYNOMIAL_ACTION_OPERANDS, required=True)
            parser.add_argument("--other-poly", dest="other_polynomial", metavar="POLY")
            parser.add_argument("--exponent", metavar="N", help="nonnegative integer for a power")
            parser.add_argument("--variable", metavar="VAR", help="coordinate for differentiation")
            parser.add_argument("--image", dest="images", action="append", metavar="POLY",
                                help="substitution image in coordinate order (repeat per coordinate)")
        if "exponent" in keys:
            parser.add_argument("--exponent", required=True, metavar="N", help="nonnegative integer exponent")
        if "polynomial" in keys:
            parser.add_argument("--poly", dest="polynomial", metavar="POLY", required=True,
                                help="polynomial operand")
        if "other_polynomial" in keys:
            parser.add_argument("--other-poly", dest="other_polynomial", metavar="POLY", required=True,
                                help="second polynomial operand")
        if "prime" in keys:
            parser.add_argument("--prime", action="append", default=[], metavar="POLY",
                                help="generator of the prime ideal (repeatable; omit for zero)")
            parser.add_argument("--numerator", metavar="POLY", help="fraction numerator (default: 1 if queried)")
            parser.add_argument("--denominator", metavar="POLY", help="denominator outside the prime (default: 1)")
        if "other_ideal" in keys:
            parser.add_argument("--other-gen", dest="other_ideal", action="append", default=[],
                                metavar="POLY", help="second ideal generator (repeatable; omit for zero)")
        if "variables" in keys:
            single = name == "resultant"
            parser.add_argument("--eliminate", dest="variables", type=_comma_list,
                                metavar="VAR" if single else "x[,y,...]", required=True,
                                help="variable to eliminate" if single else "variables to eliminate, separated by commas")
        if name in POINT_OPERATIONS:
            parser.add_argument("--point", type=_comma_list, metavar="q1,q2,...",
                                help="rational coordinates in --vars order (default: origin)")
        if name == "jacobian-ring":
            parser.add_argument("--step", dest="steps", action="append", default=[], type=_step, metavar="JSON",
                                help='one action as a JSON object, for example \'{"action":"piece","degree":4}\' (repeatable)')
            parser.add_argument("--seconds", type=float, help="time budget for the native computation")
            parser.add_argument("--schema", type=int, help="version of the request format (default 1)")
            parser.epilog = ("Steps run in order on one prepared hypersurface. Classes created by earlier steps are\n"
                             "numbered from 0 and can be named as {\"id\": k}; the map of the k-th multiplication\n"
                             "step is \"operator\": k. Actions and their fields: docs/reference/cohomology.md\n\n"
                             "Example\n  ./atlas algebra jacobian-ring --vars x,y,z,w --poly 'x*y+z*w' "
                             "--step '{\"action\":\"intersection\",\"left\":{\"cycle\":{\"equations\":[\"x\",\"z\"],"
                             "\"cofactors\":[\"y\",\"w\"]}},\"right\":{\"polarization\":true}}'")
            parser.formatter_class = argparse.RawDescriptionHelpFormatter
        if name == "hilbert-samuel-function":
            parser.add_argument("--degrees", type=_comma_list, metavar="n[,n,...]",
                                help="ordered nonnegative degrees (default: 0 through 5; use '' for none)")
        compute = parser.add_mutually_exclusive_group()
        compute.add_argument("--compute", metavar="{cpu,auto,gpu}", help="execution mode (default: auto)")
        compute.add_argument("--gpu", dest="compute", action="store_const", const="gpu",
                             help="request GPU acceleration")
        parser.add_argument("--json", action="store_true", help="print the complete result as JSON")


def _show_direction_equations(result, equations, label, empty):
    # The wire record uses the original coordinate names for directions.
    names = result["ring"]["variables"]
    if names:
        point = result.get("point", ["0"] * len(names))
        print("Tangent coordinates:", ", ".join(f"Δ{v} = {v} - ({p})" for v, p in zip(names, point)))
    directions = [re.sub(r"[A-Za-z][A-Za-z0-9_]*", r"Δ\g<0>", f) for f in equations]
    print(label, ", ".join(directions) or empty)


def localization_lines(result):
    yield "Prime ideal: (" + (", ".join(result["prime"]) or "0") + ")"
    yield "Contracted ideal: (" + (", ".join(result["generators"]) or "0") + ")"
    if "element" in result:
        element = result["element"]
        yield f"Fraction: ({element['numerator']})/({element['denominator']})"
        yield "In the localized ideal: " + ("yes" if element["member"] else "no")
        yield "Unit in the local ring: " + ("yes" if element["unit"] else "no")


def normalization_lines(result):
    if not result["input_reduced"]:
        yield "The input has nilpotents. Showing the normalization of its reduction."
    if not result["components"]:
        yield "The zero algebra has no components."
    for index, component in enumerate(result["components"], start=1):
        yield f"Component {index}, prime ideal (" + (", ".join(component["prime"]) or "0") + ")"
        target = component["ring"]["variables"]
        yield "Normalized algebra: QQ[" + ", ".join(target) + "]/(" + (", ".join(component["relations"]) or "0") + ")"
        for var, image in zip(result["ring"]["variables"], component["images"]):
            yield f"  {var} -> {image}"
        for var, fraction in zip(target, component["fractions"]):
            yield f"  {var} = ({fraction['numerator']})/({fraction['denominator']})"


def jacobian_lines(result):
    summary = result["summary"]
    kind = "smooth" if summary["smooth"] else "singular"
    yield f"Hypersurface: {summary['polynomial']} = 0, degree {summary['degree']}, {kind}"
    yield "Smoothness evidence: " + summary["smoothness"]["method"]
    if summary["smooth"]:
        yield f"Length {summary['length']}, socle degree {summary['socle_degree']}"
        for piece in summary["primitive_hodge_pieces"]:
            p, q = piece["type"]
            yield f"  degree {piece['degree']}: h^({p},{q})_prim = {piece['dimension']}"
    for index, step in enumerate(result["steps"]):
        if "error" in step:
            yield f"Step {index}: {step['error']['code']}: {step['error']['message']}"
            continue
        yield f"Step {index}: " + json.dumps(step["result"], separators=(", ", ": "), ensure_ascii=False)


def _show(record):
    result = record["result"]
    ring = result["ring"]
    names = ", ".join(ring["variables"])
    field = ring["field"]
    if result["type"] == "presentation-value":
        print(result_json(result["value"]))
        return
    field_name = f"QQ[{field['generator']}]" if isinstance(field, dict) else field
    ring_name = f"{field_name}[{names}]" if names else field_name
    if "relations" in ring:
        ring_name += "/(" + (", ".join(ring["relations"]) or "0") + ")"
    print(f"{ring_name}   {ring['order']}")
    if isinstance(field, dict):
        print(f"{field['minimal_polynomial']} = 0, {field['generator']} = {field['embedding']}")
    if "scope" in result:
        print("Scope:", result["scope"])
    if "point" in result:
        print("Point: (" + ", ".join(result["point"]) + ")")
    if result["type"] == "modular-values":
        print("Modulo", result["modulus"], ", ".join(str(v) if v is not None else "None" for v in result["values"]))
    elif result["type"] == "jacobian-ring":
        print("\n".join(jacobian_lines(result)))
    elif result["type"] == "matrix-analysis":
        for key in ("rank", "determinant", "pivot_columns", "rref", "image", "kernel", "solution"):
            print(key, result[key])
    elif result["type"] in ("hilbert-series", "tangent-cone-hilbert-series", "tangent-cone"):
        if result["type"] == "tangent-cone":
            _show_direction_equations(result, result["generators"], "Tangent cone generators:", "(zero ideal)")
        else:
            print("H(t) =", format_hilbert_series(result["numerator"], result["denominator_power"]))
        print("Dimension:", integer_text(result["dimension"]))
        print("Multiplicity:", integer_text(result["multiplicity"]))
    elif record["operation"] == "quotient-ring":
        print("Relations: (" + (", ".join(result["relations"]) or "0") + ")")
        if "representative" in result:
            print("Representative:", result["representative"])
        if "value" in result:
            print("Result:", str(result["value"]).lower())
    elif record["operation"] in ("zariski-tangent-space", "embedding-dimension"):
        space = result["type"] == "zariski-tangent-space"
        if space:
            _show_direction_equations(result, result["equations"], "Tangent equations:", "(no constraints)")
            vectors = ["(" + ", ".join(v) + ")" for v in result["basis"]]
            print("Basis of tangent directions:", ", ".join(vectors) or "(zero space)")
        print("Ambient dimension:", result["ambient_dimension"])
        print("Jacobian rank:", result["jacobian_rank"])
        print("Embedding dimension:", result["dimension"] if space else result["value"])
    elif record["operation"] in ("local-dimension", "local-smoothness"):
        print("Local dimension:", result["local_dimension"])
        if record["operation"] == "local-smoothness":
            print("Embedding dimension:", result["embedding_dimension"])
            print("Jacobian rank:", result["jacobian_rank"])
            print("Smooth at point:", "yes" if result["value"] else "no")
    elif result["type"] in ("basis", "ideal", "quotient-ideal", "local-standard-basis"):
        print("Generators:", ", ".join(result["generators"]) or "(zero ideal)")
    elif result["type"] == "localization":
        print("\n".join(localization_lines(result)))
    elif result["type"] == "normalization":
        print("\n".join(normalization_lines(result)))
    elif result["type"] == "primary-decomposition":
        if not result["components"]:
            print("The unit ideal has no primary components.")
        for index, component in enumerate(result["components"], start=1):
            print(f"Primary component {index}: (" + (", ".join(component["primary"]) or "0") + ")")
            print("Associated prime: (" + (", ".join(component["prime"]) or "0") + ")")
    elif result["type"] == "cancel-fraction":
        print("Numerator:", result["numerator"])
        print("Denominator:", result["denominator"])
    elif result["type"] == "hensel-factors":
        print("Lifted factors:", result["left"], result["right"])
        print("Modulus:", result["modulus"])
    elif result["type"] == "extended-gcd":
        print("GCD:", result["gcd"])
        print("Bézout coefficients:", result["left_coefficient"], result["right_coefficient"])
    elif result["type"] == "polynomial-division":
        print("Quotient:", result["quotient"])
        print("Remainder:", result["remainder"])
    elif result["type"] == "local-normal-form":
        print("Reduction:", result["reduction"])
        print("Remainder:", result["remainder"])
        print("Unit:", result["unit"])
    elif result["type"] in ("factorization", "absolute-factorization", "squarefree-factorization"):
        product = [result["unit"]]
        for factor in result["factors"]:
            term = "(" + factor["polynomial"] + ")"
            if factor["multiplicity"] != 1:
                term += "^" + integer_text(factor["multiplicity"])
            product.append(term)
        print("Factorization:", " * ".join(product))
    elif result["type"] == "quotient-element":
        print("Representative:", result["representative"])
    elif result["type"] == "polynomial":
        label = {"gcd": "GCD", "resultant": "Resultant"}.get(record["operation"], "Remainder")
        print(f"{label}:", result["polynomial"])
    elif result["type"] == "boolean":
        print("Member:", "yes" if result["value"] else "no")
    elif record["operation"] == "multiplicity":
        if result["finite"]:
            print("Multiplicity:", integer_text(result["value"]))
        else:
            print("The ideal has infinite colength.")
    elif record["operation"] in ("hilbert-samuel-function", "hilbert-samuel-multiplicity"):
        print("Dimension:", integer_text(result["dimension"]))
        function = result["type"] == "hilbert-samuel-function"
        print("Hilbert–Samuel multiplicity:", integer_text(result["multiplicity"] if function else result["value"]))
        if function:
            print("Degree\tLength of A/m^(n+1)\tDimension of m^n/m^(n+1)")
            for row in zip(result["degrees"], result["values"], result["graded_values"]):
                print(*map(integer_text, row), sep="\t")
    elif result["type"] in ("quotient-basis", "local-jacobian-algebra"):
        if result["type"] == "local-jacobian-algebra":
            print("Jacobian generators:", ", ".join(result["generators"]) or "(none)")
        print(f"Vector space dimension over {ring['field']}:",
              result["dimension"] if result["finite"] else "infinite")
        if result["finite"]:
            print("Basis:", ", ".join(result["basis"]) or "(empty)")
    elif record["operation"] == "pushforward-presentation":
        if not result["finite"]:
            print("No presentation:", result["reason"])
        else:
            target = ", ".join(result["target_variables"])
            print(f"Module generators over {ring['field']}[{target}]:", ", ".join(result["generators"]) or "(none)")
            print(f"Presentation matrix ({result['rows']} x {result['columns']}, columns are relations):")
            for row in result["matrix"]:
                print("  [" + ", ".join(row) + "]")
            for ideal in result["fitting_ideals"]:
                print(f"Fitting ideal F_{ideal['index']}:",
                      ideal["skipped"] if "skipped" in ideal else "(" + (", ".join(ideal["generators"]) or "0") + ")")
    elif record["operation"] == "ae-codimension-tm-filt":
        print("Ae-codimension (TM Filt):", integer_text(result["value"]) if result["finite"] else
              "infinite" if result["finite"] is False else "no answer")
        if "jet_degree" in result:
            print("Certified at level D:", result["jet_degree"])
        if result["finite"] is not True and "reason" in result:
            print(result["reason"])
    elif record["operation"] == "ae-codimension-tm-init":
        status = result.get("status")
        if status == "exact" or (status == "quasi_homogeneous" and result["finite"]):
            print("Ae-codimension (TM Init):", integer_text(result["value"]))
        elif status == "upper_bound":
            print("Ae-codimension (TM Init): finite, at most", result["upper_bound"])
        elif result["finite"] is False:
            print("Ae-codimension (TM Init): infinite")
        else:
            print("Ae-codimension (TM Init): no answer")
        if result.get("weights") is not None:
            print("Weights:", result["weights"], "  initial codimension:", result.get("initial_codimension"))
        if "reason" in result:
            print(result["reason"])
    elif record["operation"] == "ae-codimension-tm-global":
        print("Ae-codimension (TM Global):", integer_text(result["value"]) if result["finite"] else
              "infinite" if result["finite"] is False else "no answer")
        if result["finite"]:
            print("Exact:", "yes" if result.get("exact") else "no (an upper bound)")
        if "reason" in result:
            print(result["reason"])
    elif record["operation"] == "ae-codimension-tm-alg":
        print("Ae-codimension (TM AeAlg):", integer_text(result["value"]) if result["finite"] else "no answer")
        if "data_degree" in result:
            print("Certified at data degree K:", result["data_degree"])
        if result["finite"] is not True and "reason" in result:
            print(result["reason"])
    elif record["operation"] == "ae-codimension":
        print("Ae-codimension:", integer_text(result["value"]) if result["finite"] else
              "infinite" if result["finite"] is False else "inconclusive")
        if result["finite"] is None and "reason" in result:
            print(result["reason"])
    elif record["operation"] in ("milnor-number", "tjurina-number"):
        label = "Milnor number" if record["operation"] == "milnor-number" else "Tjurina number"
        print(f"{label}:", result["value"] if result["finite"] else "infinite")
    else:
        print("Dimension:", result["value"])
    execution = record["execution"]
    print(f"Device: {execution['device']} (requested {execution['requested']})")
    if execution.get("note"):
        print(execution["note"])


def run(args):
    from .algebra import OPERATION_OPERANDS, calculate_algebra

    ring = {"variables": args.vars}
    if getattr(args, "quotient_ring", False) or getattr(args, "relations", None) is not None:
        ring["relations"] = args.relations or []
    if args.field is not None:
        ring["field"] = args.field
    if args.grading is not None:
        ring["grading"] = args.grading
    if args.order is not None:
        ring["order"] = args.order
    request = {
        "operation": args.operation,
        "ring": ring,
        "operands": {key: getattr(args, key) for key in OPERATION_OPERANDS[args.operation]},
    }
    optional = ("point", "degrees", "numerator", "denominator")
    if args.operation == "modular-arithmetic":
        optional = ("other", "other_modulus", "field_polynomial")
    if args.operation == "matrix-analysis":
        optional = ("rhs", "columns")
    if args.operation == "polynomial-arithmetic":
        optional = ("other_polynomial", "exponent", "variable", "images")
        if args.action == "substitute" and args.images is None:
            args.images = []
    if args.operation == "quotient-ring":
        optional = ("action", "polynomial", "other_polynomial", "exponent")
    if args.operation == "jacobian-ring":
        optional = ("seconds", "schema")
    for key in optional:
        value = getattr(args, key, None)
        if value is not None:
            request["operands"][key] = value
    if args.compute is not None:
        request["compute"] = args.compute
    try:
        status, record = calculate_algebra(request)
    except KeyboardInterrupt:
        print("Algebra calculation interrupted.", file=sys.stderr)
        return 130
    if args.json:
        print(result_json(record, indent=2))
    elif status == 200:
        _show(record)
    else:
        print(record["error"]["message"], file=sys.stderr)
    return 0 if status == 200 else 2
