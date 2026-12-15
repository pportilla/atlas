"""Contextual help for saved session values, using their live parents."""

from fractions import Fraction
from types import MethodType
from typing import NamedTuple

from .help_card import usage_card
from .jacobian_ring import (AlgebraicClass, CertificateCheck, ClassRelations, GradedOperator, GradedPiece, HodgePiece,
                            IntersectionNumber, JacobianElement, JacobianExperiment, JacobianRing, deadline_expired)
from .polynomial import integer_text
from .session_algebra import Ideal, PresentedIdeal, _AbsoluteFactorization, _LinearSolution, _NormalizedComponent, _Result, _ScalarResult
from .session_function_help import function_documentation, function_help, session_signature
from .session_maps import RingHomomorphism
from .session_panel import workspace
from .session_localization import LocalRing, LocalFraction, LocalIdeal, LocalizationMap, LocalizationRule
from .session_polynomial import QQ, Polynomial, _Coordinates, _CoordinateSpace, _NumberField, _RingIdeals
from .session_quotient import QuotientElement, QuotientIdeal, QuotientRing
from .session_rings import RingDeletion


POLYNOMIALS = "docs/tutorial/rings.md#choose-the-ring-of-a-polynomial"
QUOTIENTS = "docs/tutorial/rings.md#name-a-quotient-and-its-coordinates"
IDEALS = "docs/tutorial/polynomials-and-ideals.md#add-multiply-and-raise-ideals-to-powers"
QUOTIENT_IDEALS = "docs/tutorial/rings.md#create-an-ideal-in-a-quotient-ring"
MAPS = "docs/tutorial/rings.md#move-a-polynomial-between-rings"
SAVED_VALUES = "docs/tutorial/prompt-and-scripts.md#inspect-a-saved-value"
COHOMOLOGY = "docs/reference/cohomology.md#"
PRESENTATIONS = "docs/tutorial/rings.md#ring-presentations-and-ideal-properties"
RINGS = "docs/tutorial/rings.md#name-select-and-delete-rings"
CHARTS = "docs/tutorial/resolving-a-cusp.md#look-inside-a-chart"


class _FieldHelp(NamedTuple):
    description: str
    examples: str
    reference: str


_IDEAL_QUOTIENT = _FieldHelp("{n} is the quotient of {owner}.parent by {owner}.",
                             "{n}.relation_ideal\n{n}.coordinates", QUOTIENTS)
_FURTHER_QUOTIENT = _IDEAL_QUOTIENT._replace(reference=QUOTIENT_IDEALS)
_RESIDUE_COORDINATES = _FieldHelp("{n} contains the ordered residue classes of the generators in {owner}.",
                                  "{n}\n{owner}.ambient.coordinates", QUOTIENTS)
_AMBIENT_COORDINATES = _FieldHelp("{n} contains the ordered polynomial generators of {owner}.", "{n}", POLYNOMIALS)
_DECLARATION_EXECUTIONS = _FieldHelp("{n} records the latest quotient declaration for each compute mode.",
                                     "{n}\n{owner}.execution", QUOTIENTS)
_QUOTIENT_PRESENTATION = _FieldHelp("{n} records the variables, monomial order and relations of the quotient.",
                                    "{n}.variables\n{n}.relations", QUOTIENTS)
_RELATIONS = _FieldHelp("{n} contains the defining relations in {owner}.ambient.",
                        "{n}\n{owner}.relation_ideal.generators", QUOTIENTS)
_VARIABLE_NAMES = _FieldHelp("{n} gives the ordered variable names of {owner}.", "{n}", POLYNOMIALS)
_MULTIPLICITY = _FieldHelp("{n}(factor) gives the largest power of a nonconstant factor that divides {owner}.",
                           "{n}({owner}.parent.coordinates[0])", CHARTS)
_GENERATORS = _FieldHelp("{n} contains the generators of the ideal {owner}.",
                         "{n}\n{owner}.parent", IDEALS)
_QUOTIENT_GENERATORS = _FieldHelp("{n} contains residue classes generating {owner} in its quotient ring.",
                                  "{n}\n{owner}.parent", QUOTIENT_IDEALS)
_DELETION_FIELDS = {
    "ring": _FieldHelp("{n} is the presentation of the ring that {owner} deleted.", "{n}", RINGS),
    "names": _FieldHelp("{n} lists the saved names that {owner} removed, in workspace order.", "{n}\nlen({n})", RINGS),
    "was_active": _FieldHelp("{n} records whether {owner} deleted the active ring.", "{n}\nactive_ring()", RINGS),
}

_SIMPLE_TYPES = {bool: "a boolean", int: "an integer", Fraction: "a rational number", str: "a string",
                 list: "a list", tuple: "a tuple", dict: "a record", type(None): "None"}
_RING_VALUES = (LocalizationRule, LocalRing, LocalizationMap, LocalFraction, LocalIdeal, Polynomial, Ideal, PresentedIdeal, _Result, _NormalizedComponent, _Coordinates, _CoordinateSpace, RingHomomorphism)


def algebra_help_values(session):
    """Index help topics without evaluating any mathematical fields."""
    values = {"QQ.ideal": QQ.ideal}
    functions = {id(value) for value in session.builtins.values() if callable(value)}
    for name, value in session.variables.items():
        if isinstance(value, _RingIdeals):
            values[name + ".ideal"] = value.ideal
        if isinstance(value, MethodType) and value.__func__ is _RingIdeals.ideal:
            values[name] = value
        if (isinstance(value, (*_RING_VALUES, _NumberField, tuple))
                or type(value) in _SIMPLE_TYPES or id(value) in functions):
            values[name] = value
        if isinstance(value, (Polynomial, Ideal, PresentedIdeal, LocalIdeal, LocalFraction, QuotientElement, _Coordinates)):
            values[name + ".parent"] = value.parent
        if isinstance(value, (Polynomial, _CoordinateSpace, Ideal, PresentedIdeal, QuotientRing)):
            values[name + ".variables"] = _VARIABLE_NAMES
            values[name + ".coeffs"] = value.coeffs
        if isinstance(value, _RingIdeals):
            values[name + ".coeffs"] = value.coeffs
            values[name + ".map.domain"] = _FieldHelp("{n} is the source ring of {owner}.", "{n}", PRESENTATIONS)
            values[name + ".map.codomain"] = value
            values[name + ".ambient.coordinates"] = _AMBIENT_COORDINATES
            values[name + ".map.kernel"] = _FieldHelp("{n} is None until {owner}.compute_kernel() is called.", "{n}", PRESENTATIONS)
            values[name + ".map.compute_kernel"] = _FieldHelp("{n}() computes and caches the kernel in the domain.",
                                                              "{n}()", PRESENTATIONS)
            for field, description in {
                "variables": "contains the ordered elements owned by {owner}",
                "relation_ideal": "is the ideal of polynomial relations in {owner}.ambient",
                "grading": "gives the integer weights in variable order",
                "order": "gives the order of the polynomial presentation",
                "localization": "gives the denominator rule for {owner}",
                "map": "is the canonical map into {owner}",
            }.items():
                values[f"{name}.{field}"] = _FieldHelp("{n} " + description + ".", "{n}", PRESENTATIONS)
        if isinstance(value, (Ideal, PresentedIdeal, LocalIdeal)):
            for field, description in (("is_standard", "the supplied generators form a standard basis"),
                                       ("is_homogeneous", "the ideal is homogeneous in its parent grading")):
                values[f"{name}.{field}"] = _FieldHelp("{n} computes once whether " + description + ".", "{n}", PRESENTATIONS)
        if isinstance(value, (RingHomomorphism, LocalizationMap)):
            values[f"{name}.compute_kernel"] = _FieldHelp("{n}() computes and caches the kernel in the domain.", "{n}()", PRESENTATIONS)
            values[f"{name}.kernel"] = _FieldHelp("{n} is None until {owner}.compute_kernel() is called.", "{n}", PRESENTATIONS)
        if isinstance(value, Polynomial):
            method = _MULTIPLICITY
            if value.parent.has_relations:
                method = _FieldHelp("{n} requires a polynomial ring without chart relations.", "{owner}.parent", CHARTS)
            elif not value:
                method = _FieldHelp("{owner} is zero and has no finite factor multiplicity.", "{owner}", CHARTS)
            elif not value.parent.generators:
                method = _FieldHelp("{n} requires a nonconstant factor in the parent ring.", "{owner}.parent", CHARTS)
            values[name + ".multiplicity"] = method
        if isinstance(value, (Ideal, PresentedIdeal, _Result)):
            values[name + ".ambient"] = value.ambient
        if isinstance(value, _AbsoluteFactorization):
            values[name + ".inclusion"] = value.inclusion
            values[name + ".coeffs"] = value.coeffs
        if isinstance(value, (Ideal, PresentedIdeal, LocalIdeal)):
            values[name + ".quotient_ring"] = _FURTHER_QUOTIENT if isinstance(value, QuotientIdeal) else _IDEAL_QUOTIENT
            values[name + ".generators"] = _QUOTIENT_GENERATORS if isinstance(value, QuotientIdeal) else _GENERATORS
        if isinstance(value, LocalRing):
            values[name + ".coordinates"] = _FieldHelp("{n} contains the ordered fractions of {owner}.",
                                                       "{n}\n{n}.parent", PRESENTATIONS)
            values[name + ".domain"] = value.domain
        if isinstance(value, _CoordinateSpace):
            values[name + ".coordinates"] = _AMBIENT_COORDINATES
        if isinstance(value, QuotientElement):
            values[name + ".representative"] = value.representative
        if isinstance(value, QuotientRing):
            for field in ("coordinates", "gens", "generators"):
                values[name + "." + field] = _RESIDUE_COORDINATES
            values[name + ".declaration_executions"] = _DECLARATION_EXECUTIONS
            values[name + ".relations"] = _RELATIONS
        if isinstance(value, (QuotientRing, QuotientElement, QuotientIdeal)):
            values[name + ".ring"] = _QUOTIENT_PRESENTATION
        if isinstance(value, (RingHomomorphism, LocalizationMap)):
            values[name + ".domain"] = value.domain
            values[name + ".codomain"] = value.codomain
        if isinstance(value, RingDeletion):
            values.update((f"{name}.{field}", card) for field, card in _DELETION_FIELDS.items())
    return values


def _basic_card(name, value):
    kind = type(value)
    fields = getattr(kind, "_fields", ()) if isinstance(value, tuple) else ()
    examples = [name]
    if fields and isinstance(fields, tuple):
        examples = [f"{name}.{field}" for field in fields[:2]]
        label = "a record"
    else:
        label = _SIMPLE_TYPES[kind]
        if isinstance(value, (tuple, list, dict)):
            examples = [f"len({name})"]
            if value:
                key = repr(next(iter(value))) if isinstance(value, dict) else "0"
                examples.append(f"{name}[{key}]")
        elif kind in (int, Fraction):
            examples.append(f"{name}^2")
        elif kind is bool:
            examples.append(f"not {name}")
        elif kind is str:
            examples.append(f"len({name})")
    return usage_card(f"{name} is {label}.", "\n".join(examples), SAVED_VALUES)


def algebra_value_help(name, value, variables=None, active=None):
    """Describe a saved value from session metadata. active is the session's active ring."""
    if isinstance(value, _FieldHelp):
        context = {"n": name, "owner": name.rpartition(".")[0]}
        return usage_card(value.description.format(**context), value.examples.format(**context), value.reference)
    if isinstance(value, MethodType) and value.__func__ is _RingIdeals.ideal:
        parent = next((key for key, obj in (variables or {}).items() if obj is value.__self__), None)
        return usage_card(f"Return the ideal generated by the given elements in {parent or value.__self__}.",
                          f"{name}(0).parent", "docs/tutorial/rings.md#quotient-by-the-zero-ideal",
                          signature=f"{name}{session_signature(value)}")
    from .finite_fields import FiniteExtensionField, PrimeField
    reference = "docs/thematic/prime-resolution.md#resolve-at-a-prime"
    if isinstance(value, LocalizationRule):
        return usage_card(f"{name} describes the {value.kind} localization rule.",
                          f"{name}.kind\n{name}.primes\n{name}.element", PRESENTATIONS)
    if isinstance(value, LocalIdeal):
        parent = next((key for key, obj in (variables or {}).items() if obj is value.parent), name + ".parent")
        return usage_card(f"{name} is an ideal in the local ring {parent}, given by {len(value.generators)} generators.",
                          f"{name}.parent\n{name}.generators\n{name}.prime",
                          "docs/thematic/prime-resolution.md#ideals-in-local-rings")
    if isinstance(value, LocalRing):
        return usage_card(f"{name} is the local ring {value}.",
                          f"{name}.domain\n{name}.prime\n{name}.map.codomain", reference)
    if isinstance(value, LocalizationMap):
        return usage_card(f"{name} maps {value.domain} into {value.codomain}.",
                          f"{name}.domain\n{name}.codomain\n{name}(1)", reference)
    if isinstance(value, LocalFraction):
        return usage_card(f"{name} is a fraction in {value.parent}.",
                          f"{name}.parent\n{name}.numerator\n{name}.denominator\n{name}.unit", reference)
    if isinstance(value, FiniteExtensionField):
        return usage_card(f"{name} is the finite extension field {value} with generator {value.parameter}.",
                          f"{name}.generator\n{name}.generator.parent\n{name}.degree\n{name}.modulus\n{name}.coordinates",
                          "docs/reference/rings.md#finite-extension-fields-and-their-polynomial-rings")
    if isinstance(value, PrimeField):
        return usage_card(f"{name} is the prime coefficient field {value}.",
                          f"{name}.characteristic\n{name}.order\n{name}.coordinates",
                          "docs/reference/rings.md#prime-fields-and-their-polynomial-rings")
    if isinstance(value, _NumberField):
        return usage_card(f"{name} is the coefficient field {value}.", name, CHARTS)
    if isinstance(value, CertificateCheck):
        # The status comes from the native verifier; the card only reads it.
        verdict = {"established": "passed its exact check, with every premise checked",
                   "conditional": "passed its exact identity check; its claim is conditional on unchecked premises",
                   "premise_failed": "passed its exact identity check, but a premise of its claim failed",
                   }.get(value.status, "failed its exact check")
        examples = f"{name}.status\n{name}.hypotheses\n{name}.scope" if value.valid else f"{name}.valid\n{name}.reason"
        return usage_card(f"{name} records that a {value.kind or 'malformed'} certificate {verdict} "
                          f"(status {value.status}).", examples, COHOMOLOGY + "check-a-certificate")
    if isinstance(value, HodgePiece):
        return usage_card(f"{name} records the primitive Hodge number h^{value.type} = {value.dimension} "
                          f"in degree {value.degree} of a Jacobian ring.",
                          f"{name}.dimension\n{name}.type", COHOMOLOGY + "prepare-a-jacobian-ring")
    if isinstance(value, (JacobianRing, GradedPiece, JacobianElement, GradedOperator, AlgebraicClass,
                          IntersectionNumber, ClassRelations, JacobianExperiment)):
        return _cohomology_card(name, value, variables, active)
    if isinstance(value, _LinearSolution):
        return usage_card(f"{name} records a rational linear system with status {value.status}.",
                          f"{name}.status\n{name}.particular", "docs/tutorial/polynomials-and-ideals.md#exact-rational-linear-algebra")
    if isinstance(value, RingDeletion):
        removed = f"the names {', '.join(value.names)}" if value.names else "no saved names"
        return usage_card(f"{name} records that deleting {value.ring} removed {removed}.",
                          f"{name}.names\n{name}.was_active", RINGS)
    if not isinstance(value, _RING_VALUES):
        if callable(value):
            return function_help(name, {name: value})
        return _basic_card(name, value)

    # Use the workspace's ring names so independent copies of QQ[x, y] remain distinguishable.
    inventory = workspace(variables if variables is not None else {name: value})

    def ring_name(parent):
        if parent in inventory.references:
            return inventory.ring_name(parent)
        # A field can expose a parent whose only reference is through another value.
        return workspace({name: parent}).presentations[parent]

    if isinstance(value, (QuotientRing, _CoordinateSpace)):
        presentation = inventory.presentations.get(value) or ring_name(value)
        if value is QQ:
            return usage_card(f"{name} is the rational field QQ.", f'polynomial("1/2", ring={name})', POLYNOMIALS)
        # The active ring reads polynomials without ring=. Any other ring can be selected.
        selected = value is active
        status = "the active " if selected else "the "
        if isinstance(value, QuotientRing):
            default = 'polynomial("1")' if selected else f"use_ring({name})"
            return usage_card(f"{name} is {status}quotient ring {presentation}.",
                              f"{name}.coordinates\n{name}.ambient.coordinates\n{name}.relation_ideal\n{default}",
                              QUOTIENTS)
        kind = "coordinate ring" if value.has_relations else "polynomial ring"
        if isinstance(value.coeffs, FiniteExtensionField):
            return usage_card(f"{name} is {status}{kind} {presentation} over {ring_name(value.coeffs)}.",
                              f"{name}.coeffs.generator\n{name}.coeffs.modulus\n{name}.coordinates",
                              "docs/reference/rings.md#finite-extension-fields-and-their-polynomial-rings")
        default = f'polynomial("1")\nactive_ring() == {name}' if selected else f'polynomial("1", ring={name})\nuse_ring({name})'
        return usage_card(f"{name} is {status}{kind} {presentation}.", f"{name}.coordinates\n{default}", RINGS)
    if isinstance(value, _Coordinates):
        if isinstance(value.parent, LocalRing):
            return usage_card(f"{name} contains the ordered coordinates of {ring_name(value.parent)}.",
                              f"{name}.parent\n{name}.parent.fraction(1)", PRESENTATIONS)
        reference = QUOTIENTS if isinstance(value.parent, QuotientRing) else POLYNOMIALS
        return usage_card(f"{name} contains the ordered coordinates of {ring_name(value.parent)}.",
                          f'{name}.parent\npolynomial("1", variables={name})', reference)
    if isinstance(value, Polynomial):
        variable = value.variables[0] + "+1" if value.variables else ("1" if value.coeffs.characteristic else "1/2")
        return usage_card(f"{name} is a polynomial in {ring_name(value.parent)}.",
                          f'{name}.parent\n{name}^2\npolynomial("{variable}", ring={name}.parent)', POLYNOMIALS)
    if isinstance(value, PresentedIdeal):
        return usage_card(f"{name} defines an affine scheme in {ring_name(value.parent)} over {value.coeffs}.",
                          f"{name}.parent\n{name}.coeffs\n{name}.generators",
                          "docs/thematic/prime-resolution.md#resolve-an-affine-ideal")
    if isinstance(value, Ideal):
        if isinstance(value, _Result) and value.operation == "groebner":
            return usage_card(f"{name} is a Gröbner basis in {ring_name(value.parent)}.",
                              f"{name}.generators\n{name}.order", function_documentation("groebner"))
        reference = QUOTIENT_IDEALS if isinstance(value, QuotientIdeal) else IDEALS
        return usage_card(f"{name} is an ideal in {ring_name(value.parent)}.",
                          f"{name}.generators\n{name}^2\n{name}.quotient_ring", reference)
    if isinstance(value, QuotientElement):
        return usage_card(f"{name} is a residue class in {ring_name(value.parent)}.",
                          f"{name}.representative\n{name}.parent\n{name}^2", QUOTIENTS)
    if isinstance(value, (RingHomomorphism, LocalizationMap)):
        return usage_card(f"{name} is a ring map from {ring_name(value.domain)} to {ring_name(value.codomain)}.",
                          f"{name}.images\n{name}(1)", MAPS)
    if isinstance(value, _AbsoluteFactorization):
        source, target = value.inclusion.domain, value.ambient
        return usage_card(f"{name} holds the absolute factors from {ring_name(source)} in {ring_name(target)}.",
                          f"{name}.factors\n{name}.inclusion\n{name}.ring", function_documentation("absolute_factor"))
    if isinstance(value, _Result) and value.operation == "bernstein-quotient":
        field = "expression" if value.complete else "multiplicities"
        return usage_card(f"{name} holds a Bernstein quotient by an ideal in {ring_name(value.ambient)}.",
                          f"{name}.equation\n{name}.generators\n{name}.point\n{name}.{field}",
                          function_documentation("bernstein_quotient"))
    if isinstance(value, _Result) and value.operation == "bernstein-point-quotient":
        return usage_card(f"{name} holds the point quotient polynomial for an equation in {ring_name(value.ambient)}.",
                          f"{name}.equation\n{name}.point\n{name}.expression\n{name}.multiplicities",
                          function_documentation("bernstein_point_quotient"))
    if isinstance(value, _Result) and value.operation == "bernstein-sato":
        kind = "polynomial" if value.complete else "root multiplicities"
        field = "expression" if value.complete else "multiplicities"
        return usage_card(f"{name} holds the local Bernstein–Sato {kind} for an equation in {ring_name(value.ambient)}.",
                          f"{name}.equation\n{name}.point\n{name}.{field}", function_documentation("bernstein_sato"))
    if isinstance(value, _Result) and value.operation == "hensel-factors":
        return usage_card(f"{name} holds a pair of lifted factors in {ring_name(value.ambient)}.",
                          f"{name}.left\n{name}.right\n{name}.modulus", function_documentation("hensel_factors"))
    if isinstance(value, _Result) and value.operation == "cancel-fraction":
        return usage_card(f"{name} holds a reduced rational function over {ring_name(value.ambient)}.",
                          f"{name}.numerator\n{name}.denominator", function_documentation("cancel_fraction"))
    if isinstance(value, _Result) and value.operation in ("extended-gcd", "polynomial-division"):
        op = value.operation.replace("-", "_")
        fields = ("gcd", "left_coefficient", "right_coefficient") if op == "extended_gcd" else ("quotient", "remainder")
        return usage_card(f"{name} holds the result of {op} in {ring_name(value.ambient)}.",
                          "\n".join(f"{name}.{field}" for field in fields), function_documentation(op))
    if isinstance(value, _Result):
        operation = value.operation.replace("-", "_")
        if operation == "modular_arithmetic":
            examples = f"{name}.values\n{name}.modulus"
            if value.field_polynomial is not None:
                examples += f"\n{name}.field_polynomial"
            return usage_card(f"{name} holds exact modular values for modulus {integer_text(value.modulus)}.",
                              examples, "docs/tutorial/polynomials-and-ideals.md#compute-with-residues-and-lift-roots")
        if operation == "matrix_analysis":
            return usage_card(f"{name} holds the analysis of a {value.shape[0]} by {value.shape[1]} matrix over QQ.",
                              f"{name}.rank\n{name}.kernel\n{name}.solution", "docs/tutorial/polynomials-and-ideals.md#exact-rational-linear-algebra")
        fields = ("value", "finite", "point") if isinstance(value, _ScalarResult) else (
            "factors", "basis", "remainder", "components", "values", "numerator", "generators", "dimension", "point")
        examples = [f"{name}.{field}" for field in fields if field in value._fields][:2]
        return usage_card(f"{name} holds the result of {operation} in {ring_name(value.ambient)}.",
                          "\n".join(examples or [f"{name}.result"]), function_documentation(operation) or SAVED_VALUES)
    return usage_card(f"{name} is a normalization component over {ring_name(value.ambient)}.",
                      f"{name}.map\n{name}.relations", function_documentation("normalization"))


def _cohomology_card(name, value, variables, active):
    """Describe a Jacobian ring value from the data it already holds; no computation runs."""
    inventory = workspace(variables if variables is not None else {name: value})
    space = value.jacobian_ring._space
    ring = inventory.ring_name(space) if space in inventory.references else workspace({name: space}).presentations[space]
    J = value.jacobian_ring
    hypersurface = f"F = {J.equation}"
    if isinstance(value, JacobianRing):
        kind = "smooth" if value.smooth else "singular"
        examples = f"{name}.smoothness\n{name}.hodge_pieces\n{name}.piece({name}.degree).dimension"
        if value.smooth and value.dimension % 2 == 0:
            examples += f"\n{name}.polarization"
        budget = (f" It was prepared within seconds={value._seconds}, which the records of its values keep."
                  if value._seconds is not None else "")
        return usage_card(f"{name} is the Jacobian ring of the {kind} degree {value.degree} hypersurface "
                          f"{hypersurface} in {ring}.{budget}", examples, COHOMOLOGY + "prepare-a-jacobian-ring")
    if isinstance(value, GradedPiece):
        kind = f", type {value.hodge_type}" if value.hodge_type is not None else ""
        return usage_card(f"{name} is the degree {value.degree} piece of the Jacobian ring of {hypersurface}, "
                          f"of dimension {value.dimension}{kind}.",
                          f"{name}.dimension\n{name}.basis\n{name}.hodge_type", COHOMOLOGY + "read-graded-pieces-and-classes")
    if isinstance(value, JacobianElement):
        if value.provenance is not None:
            return usage_card(f"{name} is a class of degree {value.degree} in the Jacobian ring of {hypersurface}, "
                              f"from the kernel of a multiplication map.",
                              f"{name}.coordinates\n{name}.representative\n{name}.provenance",
                              COHOMOLOGY + "multiply-between-graded-pieces")
        return usage_card(f"{name} is a class of degree {value.degree} in the Jacobian ring of {hypersurface}.",
                          f"{name}.coordinates\n{name}.representative\n{name} * {name}",
                          COHOMOLOGY + "read-graded-pieces-and-classes")
    if isinstance(value, GradedOperator):
        rows, columns = value.shape
        return usage_card(f"{name} is multiplication by a class of degree {value.multiplier_degree} from degree "
                          f"{value.source_degree} to degree {value.target_degree} in the Jacobian ring of "
                          f"{hypersurface}, a {rows} by {columns} matrix.",
                          f"{name}.rank\n{name}.kernel\n{name}.rank_certificate\n{name}.multiplier_degree",
                          COHOMOLOGY + "multiply-between-graded-pieces")
    if isinstance(value, JacobianExperiment):
        status = "every step ran and succeeded" if value.complete else "some steps failed or did not run"
        expired = [index for index, outcome in enumerate(value._outcomes) if deadline_expired(outcome.error)]
        if expired:
            status = f"its time budget expired at step {expired[0]}, so the later steps did not run"
        return usage_card(f"{name} lists the step results of a jacobian-ring request on {hypersurface}; {status}.",
                          f"{name}.steps\n{name}.values\n{name}.complete", COHOMOLOGY + "replay-and-the-command-line")
    if isinstance(value, AlgebraicClass):
        label = {"cycle": "a complete intersection cycle", "polarization": "the polarization theta^(n/2)",
                 "combination": "a rational combination of algebraic cycles"}[value.kind]
        return usage_card(f"{name} is the class of {label} on the hypersurface {hypersurface}, owned by {ring}.",
                          f"{name}.ambient\n{name}.primitive.coordinates\nintersection_number({name}, {name}).value\n"
                          f'{name}.result["hypersurface"]', COHOMOLOGY + "construct-a-complete-intersection-cycle")
    if isinstance(value, IntersectionNumber):
        return usage_card(f"{name} is the intersection number {value.value} of two classes on {hypersurface}.",
                          f"{name}.value\n{name}.socle_coefficient\n{name}.evidence\n{name}.hypotheses\n"
                          f'{name}.result["left"]', COHOMOLOGY + "compute-intersection-numbers")
    return usage_card(f"{name} lists the rational relations among {len(value.classes)} classes on {hypersurface}.",
                      f"{name}.rank\n{name}.relations\n{name}.kernel_certificate\n{name}.hypotheses\n"
                      f'{name}.result["classes"]', COHOMOLOGY + "find-relations-among-classes")
