"""Exact ideal arithmetic shared by the Atlas prompt and scripts."""

from copy import deepcopy
from dataclasses import dataclass
from fractions import Fraction
from functools import cached_property
import json
import re
from time import perf_counter_ns
from typing import TYPE_CHECKING, NamedTuple
from weakref import WeakValueDictionary

from . import native_polynomial as native
from .algebra import QUOTIENT_IDEAL_OPERATIONS
from .exact_json import result_json
from .native_library import affine_request, current_replay_scope
from .polynomial import LimitError, format_poly, integer_from_decimal, integer_text, kernel_fraction, parse_expression, rational_text, sparse_row
from .rational_point import coordinate_fraction, normalize_point
from .series_display import format_hilbert_series
from .session_polynomial import QQ, Polynomial, _Coordinates, _CoordinateSpace
from .session_ideal_native import ideal_constructor, values as ideal_values

if TYPE_CHECKING:
    from .session_maps import RingHomomorphism


from .session_presentation import IdealProperties, ParentOrder, standardize


class _RingValue:
    _fields = {"variables", "coordinates", "coeffs", "order", "ring", "ambient"}

    @property
    def ambient(self):
        return self._space

    @property
    def variables(self):
        return self._space.names

    @property
    def coordinates(self):
        return self._space.coordinates

    @property
    def coeffs(self):
        return QQ

    @property
    def ring(self):
        ring = {"field": "QQ", "variables": list(self.variables), "order": self.order}
        if any(self._space.grading):
            ring["grading"] = list(map(integer_text,self._space.grading))
        return ring

    def session_attribute(self, name):
        if name in self._fields:
            return getattr(self, name)
        raise AttributeError(f"This algebra value has no Atlas field {name!r}.")


@dataclass(frozen=True, eq=False, repr=False)
class PresentedIdeal(_RingValue, IdealProperties):
    """An ideal carried by generators in a finite-field polynomial ring or affine chart."""

    _space: _CoordinateSpace
    generators: tuple[Polynomial, ...]
    order: str = ParentOrder()
    _fields = _RingValue._fields | IdealProperties._property_fields | {"parent", "generators", "quotient_ring"}

    @cached_property
    def quotient_ring(self):
        from .session_pullback import PresentedQuotient
        return PresentedQuotient.from_ideal(self)

    @property
    def parent(self):
        return self._space

    @property
    def coeffs(self):
        return self.parent.coeffs

    @property
    def ring(self):
        return {"field": "QQ" if self.coeffs is QQ else self.coeffs.declaration, "variables": list(self.variables), "order": self.order}

    def __repr__(self):
        return f"ideal({', '.join(map(str, self.generators))}) over {self.parent}"


_unprepared = object()


@dataclass(frozen=True, eq=False, repr=False)
class Ideal(_RingValue, IdealProperties):
    _space: _CoordinateSpace
    generators: tuple[Polynomial, ...]
    order: str = ParentOrder()
    _fields = _RingValue._fields | IdealProperties._property_fields | {"generators", "parent", "quotient_ring"}
    _label = "ideal"

    def __init__(self, _space, generators, order, prepared=_unprepared):
        state = self.__dict__
        state["_space"] = _space
        state["generators"] = generators
        object.__setattr__(self,"order",order)
        if prepared is not _unprepared:
            state["_native_ideal"] = prepared

    @property
    def parent(self):
        return self._space

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        # An immutable ideal owns its quotient parent even inside copied records.
        return self

    @cached_property
    def quotient_ring(self):
        """The default quotient parent for this particular ideal."""
        from .session_quotient import quotient_ring
        return quotient_ring(self)

    @cached_property
    def _native_ideal(self):
        return _assemble_ideal(self._space, self.generators)

    def __add__(self, other):
        return _binary_ideals("ideal-sum", self, other, "auto", infix=True)

    def __mul__(self, other):
        return _binary_ideals("ideal-product", self, other, "auto", infix=True)

    def __pow__(self, exponent):
        return ideal_power(self, exponent)

    def _generator_text(self, names):
        return map(str, self.generators)

    def __repr__(self):
        names = self.variables
        ring = f"QQ[{', '.join(names)}]" if names else "QQ"
        generators = ", ".join(self._generator_text(names)) or "0"
        return f"{self._label}({generators}) over {ring} ({self.order})"


class _Result(_RingValue):
    _fields = _RingValue._fields | {"record", "json", "operation", "execution", "type", "result", "status"}

    @property
    def record(self):
        return deepcopy(self._record)

    @property
    def json(self):
        return result_json(self._record)

    @property
    def operation(self):
        return self._record["operation"]

    @property
    def execution(self):
        return deepcopy(self._record["execution"])

    @property
    def type(self):
        return self._record["result"]["type"]

    @property
    def result(self):
        return deepcopy(self._record["result"])

    @property
    def status(self):
        return self._record["status"]


@dataclass(frozen=True, eq=False)
class _PresentationResult(_Result):
    _space: _CoordinateSpace
    order: str
    _record: dict
    _fields = _Result._fields | {"value"}

    @property
    def value(self):
        return deepcopy(self._record["result"]["value"])

    @property
    def ring(self):
        return deepcopy(self._record["result"]["ring"])

    @property
    def coeffs(self):
        return self._space.coeffs


@dataclass(frozen=True, eq=False, repr=False)
class _PushforwardPresentation(_Result):
    """The record of pushforward_presentation (native/pushforward_presentation.cpp)."""
    _space: _CoordinateSpace
    order: str
    _record: dict
    target: _CoordinateSpace
    _fields = _Result._fields | {"finite", "target", "generators", "matrix", "relations", "fitting_ideals",
                                 "reason", "method", "phases_ms", "elapsed_ms"}

    def _get(self, key):
        return self._record["result"].get(key)

    finite = property(lambda self: self._get("finite"))
    reason = property(lambda self: self._get("reason"))
    method = property(lambda self: self._get("method"))
    phases_ms = property(lambda self: deepcopy(self._get("phases_ms")))
    elapsed_ms = property(lambda self: self._get("elapsed_ms"))

    def _in_target(self, text):
        # The kernel writes the target coordinates with names no source coordinate uses.
        names = dict(zip(self._get("target_variables"), self.target.names))
        return polynomial(re.sub(r"[A-Za-z_][A-Za-z0-9_]*", lambda m: names.get(m.group(), m.group()), text),
                          ring=self.target)

    @cached_property
    def generators(self):
        """Elements of the source ring that generate it as a module over the target ring."""
        if not self.finite:
            return None
        return tuple(polynomial(g, ring=self._space) for g in self._get("generators"))

    @cached_property
    def matrix(self):
        """Rows of the presentation matrix over the target ring: one row per generator, one column per relation."""
        if not self.finite:
            return None
        return tuple(tuple(self._in_target(entry) for entry in row) for row in self._get("matrix"))

    @property
    def relations(self):
        """The columns of the presentation matrix."""
        if not self.finite:
            return None
        return tuple(zip(*self.matrix)) if self.matrix else ()

    @cached_property
    def fitting_ideals(self):
        """The Fitting ideals F_0, F_1, ... in the target ring, up to the first unit ideal or the last one computed."""
        if not self.finite:
            return None
        ideals = []
        for row in self._get("fitting_ideals"):
            if "skipped" in row:
                ideals.append(None)
                continue
            ideals.append(ideal(*(self._in_target(g) for g in row["generators"]), ring=self.target))
        return tuple(ideals)

    def __repr__(self):
        if not self.finite:
            return "no presentation: " + self.reason
        rows = len(self.matrix)
        return (f"presentation of {self._space} over {self.target} with {rows} generator" + ("" if rows == 1 else "s")
                + f" and {len(self.relations)} relation" + ("" if len(self.relations) == 1 else "s"))


@dataclass(frozen=True, eq=False, repr=False)
class _ModularValues(_Result):
    _space: _CoordinateSpace
    order: str
    _record: dict
    modulus: int
    values: tuple
    field_polynomial: tuple | None
    _fields = _Result._fields | {"values", "modulus", "field_polynomial"}

    def __repr__(self):
        relation = ""
        if self.field_polynomial is not None:
            relation = f", field polynomial {result_json(self.field_polynomial)}"
        return f"{self._record['result']['values']} modulo {integer_text(self.modulus)}{relation}"


class _LinearSolution(NamedTuple):
    status: str
    particular: tuple | None

    def session_attribute(self, name):
        if name in self._fields:
            return getattr(self, name)
        raise ValueError(f"A linear solution has no Atlas field {name!r}.")


@dataclass(frozen=True, eq=False)
class _MatrixAnalysis(_Result):
    _space: _CoordinateSpace
    order: str
    _record: dict
    _fields = _Result._fields | {"shape", "rank", "determinant", "pivot_columns", "rref", "image", "kernel", "solution"}

    @property
    def shape(self):
        data = self._record["result"]
        return data["row_count"], data["column_count"]

    @property
    def rank(self):
        return self._record["result"]["rank"]

    @cached_property
    def determinant(self):
        det = self._record["result"]["determinant"]
        return kernel_fraction(det) if det is not None else None

    @cached_property
    def pivot_columns(self):
        return tuple(self._record["result"]["pivot_columns"])

    def _vectors(self, name):
        return tuple(tuple(map(kernel_fraction, row)) for row in self._record["result"][name])

    @cached_property
    def rref(self):
        return self._vectors("rref")

    @cached_property
    def image(self):
        return self._vectors("image")

    @cached_property
    def kernel(self):
        return self._vectors("kernel")

    @cached_property
    def solution(self):
        answer = self._record["result"]["solution"]
        if answer is None:
            return None
        vector = answer["particular"]
        return _LinearSolution(answer["status"], tuple(map(kernel_fraction,vector)) if vector is not None else None)

    def __repr__(self):
        return f"{self.shape[0]} by {self.shape[1]} rational matrix of rank {self.rank}"


@dataclass(frozen=True, eq=False, repr=False)
class _IdealResult(_Result, Ideal):
    _record: dict
    _fields = _Result._fields | Ideal._fields


class _NativeIdealResult(_IdealResult):
    """A computed ideal. Convert its native generators to session values only when requested."""

    status = "ok"
    type = "ideal"

    def __init__(self, parent, order, handle, operation, left, right, compute, elapsed):
        # Capture independent native operand handles for replay. Keeping the
        # session results here would retain the entire history of a product.
        state = self.__dict__
        state["_space"] = parent
        object.__setattr__(self,"order",order)
        state["_native_ideal"] = handle
        state["_history"] = operation, left, right, compute, elapsed

    @property
    def operation(self):
        return self._history[0]

    @cached_property
    def generators(self):
        return tuple(Polynomial(self._space, value) for value in ideal_values(self._native_ideal, self._space.generators))

    def _generator_text(self, names):
        # Polynomial.__str__ prints factors in name order. Native expressions
        # already follow this convention when the ring has that order.
        if tuple(sorted(names)) == names:
            return self._native_ideal.expressions(names)
        return super()._generator_text(names)

    @property
    def result(self):
        ring = self.ring
        return {"type": "ideal", "ring": ring, "generators": self._native_ideal.expressions(ring["variables"])}

    @property
    def execution(self):
        operation, left, _, compute, elapsed = self._history
        stage = {"operation": operation.replace("-", "_"), "backend": "cpu",
                 "generators": left.size(), "elapsed_ns": elapsed}
        return {"requested": compute, "backend": "cpu", "device": "CPU", "stages": [stage],
                "fallback_reasons": [], "elapsed_ms": round(elapsed / 1e6, 3)}

    @cached_property
    def _record(self):
        from .algebra_replay import make_replay

        operation, left, right, compute, _ = self._history
        coordinates = self._space.generators
        prepared = {"ideal": ideal_values(left, coordinates)}
        operands = {"ideal": list(map(str, prepared["ideal"]))}
        if operation == "ideal-power":
            operands["exponent"] = prepared["exponent"] = str(right)
        else:
            prepared["other_ideal"] = ideal_values(right, coordinates)
            operands["other_ideal"] = list(map(str, prepared["other_ideal"]))
        result = self.result
        request = {"operation": operation, "ring": result["ring"], "operands": operands, "compute": compute}
        return {"status": "ok", "operation": operation, "result": result,
                "execution": self.execution, "replay": make_replay(request, prepared, generator_text=operands)}


class _Basis(_IdealResult):
    """Only the dispatcher can return a verified, reduced basis to the session."""

    _label = "Groebner basis"
    is_standard = True

    def __init__(self, space, order, record):
        self.__dict__.update(_space=space, _record=record)
        object.__setattr__(self,"order",order)

    @cached_property
    def generators(self):
        # The complete reduced basis is already in the worker's record.
        # Build live polynomials in the owning ring when an operation uses them.
        space = self._space
        return tuple(Polynomial(space, _decode_algebra_polynomial(text, space))
                     for text in self._record["result"]["generators"])

    def _generator_text(self, names):
        if tuple(sorted(names)) == names:
            return self._record["result"]["generators"]
        return super()._generator_text(names)


@dataclass(frozen=True, eq=False, repr=False)
class _EliminatedIdeal(_IdealResult):
    inclusion: "RingHomomorphism"
    _fields = _IdealResult._fields | {"inclusion"}


class _PrimaryComponent(NamedTuple):
    primary: Ideal
    prime: Ideal

    def session_attribute(self, name):
        if name in self._fields:
            return getattr(self, name)
        raise AttributeError(f"A primary component has no Atlas field {name!r}.")


@dataclass(frozen=True, eq=False, repr=False)
class _PrimaryDecomposition(_Result):
    _space: _CoordinateSpace
    order: str
    _record: dict
    components: tuple[_PrimaryComponent, ...]
    _fields = _Result._fields | {"components"}

    def __repr__(self):
        if not self.components:
            return "The unit ideal has no primary components."
        return "\n".join(f"Primary component {i}: {q}\nAssociated prime: {p}"
                         for i, (q, p) in enumerate(self.components, start=1))


class _LocalElement(NamedTuple):
    numerator: Polynomial
    denominator: Polynomial
    member: bool
    unit: bool

    def session_attribute(self, name):
        if name in self._fields:
            return getattr(self, name)
        raise AttributeError(f"A local fraction has no Atlas field {name!r}.")


@dataclass(frozen=True, eq=False, repr=False)
class _Localization(_Result):
    _space: _CoordinateSpace
    order: str
    _record: dict
    prime: Ideal
    contraction: Ideal
    element: _LocalElement | None
    _fields = _Result._fields | {"prime", "contraction", "element", "fraction", "local_ring", "localization_map"}

    @cached_property
    def local_ring(self):
        from .session_localization import localized_ring
        return localized_ring(self.prime)

    @property
    def localization_map(self):
        return self.local_ring.map

    def fraction(self, f, s=1, *, compute=None):
        """Test f/s for membership in the localized ideal and invertibility in the local ring."""
        mode = self.execution["requested"] if compute is None else compute
        return localize(self.contraction, self.prime, numerator=f, denominator=s, compute=mode).element

    def __repr__(self):
        from .algebra_cli import localization_lines
        return "\n".join(localization_lines(self._record["result"]))


class _NormalizationFraction(NamedTuple):
    numerator: Polynomial
    denominator: Polynomial

    def session_attribute(self, name):
        if name in self._fields:
            return getattr(self, name)
        raise AttributeError(f"A normalization fraction has no Atlas field {name!r}.")


@dataclass(frozen=True, eq=False)
class _NormalizedComponent(_RingValue):
    _space: _CoordinateSpace
    order: str
    prime: Ideal
    relations: Ideal
    images: tuple[Polynomial, ...]
    fractions: tuple[_NormalizationFraction, ...]
    _fields = _RingValue._fields | {"prime", "relations", "images", "fractions", "map"}

    @cached_property
    def map(self):
        from .session_maps import hom
        domain = self.prime.quotient_ring
        codomain = self.relations.quotient_ring
        return hom(domain, codomain, images=tuple(codomain(f) for f in self.images))


@dataclass(frozen=True, eq=False, repr=False)
class _Normalization(_Result):
    _space: _CoordinateSpace
    order: str
    _record: dict
    components: tuple[_NormalizedComponent, ...]
    _fields = _Result._fields | {"components", "input_reduced"}

    @property
    def input_reduced(self):
        return self._record["result"]["input_reduced"]

    def __repr__(self):
        from .algebra_cli import normalization_lines
        return "\n".join(normalization_lines(self._record["result"]))


class _AtPoint:
    @property
    def scope(self):
        return self._record["result"]["scope"]

    @property
    def point(self):
        result = self._record["result"]
        if result["scope"] == "origin":
            return ["0"] * len(self.variables)
        return list(result["point"])


@dataclass(frozen=True, eq=False, repr=False)
class _PointResult(_AtPoint, _Result):
    _space: _CoordinateSpace
    order: str
    _record: dict
    _fields = _Result._fields | {"scope", "point"}


def _generator_list(generators):
    # Python's tuple text adds a trailing comma to one generator, as in (y^2,).
    return ", ".join(map(str, generators)) or "0"


@dataclass(frozen=True, eq=False, repr=False)
class _LocalStandardBasis(_PointResult):
    generators: tuple[Polynomial, ...]
    _fields = _PointResult._fields | {"generators"}

    def __repr__(self):
        return f"Local standard basis at [{', '.join(self.point)}]: ({_generator_list(self.generators)})"


class _TangentResult(_PointResult):
    _fields = _PointResult._fields | {"coordinate_system", "dimension"}

    @property
    def coordinate_system(self):
        return self._record["result"]["coordinate_system"]

    @property
    def dimension(self):
        return self._record["result"]["dimension"]


@dataclass(frozen=True, eq=False, repr=False)
class _TangentCone(_TangentResult):
    generators: tuple[Polynomial, ...]
    _fields = _TangentResult._fields | {"generators", "multiplicity"}

    @property
    def multiplicity(self):
        return self._record["result"]["multiplicity"]

    def __repr__(self):
        return f"Tangent cone at [{', '.join(self.point)}] with generators ({_generator_list(self.generators)})"


class _TangentDimensions:
    @property
    def ambient_dimension(self):
        return self._record["result"]["ambient_dimension"]

    @property
    def jacobian_rank(self):
        return self._record["result"]["jacobian_rank"]


@dataclass(frozen=True, eq=False, repr=False)
class _ZariskiTangentSpace(_TangentDimensions, _TangentResult):
    equations: tuple[Polynomial, ...]
    basis: tuple[tuple[Fraction, ...], ...]
    _fields = _TangentResult._fields | {"ambient_dimension", "jacobian_rank", "equations", "basis"}

    def __repr__(self):
        return f"Zariski tangent space at [{', '.join(self.point)}] of dimension {self.dimension}"


@dataclass(frozen=True, eq=False, repr=False)
class _HenselFactors(_Result):
    _space: _CoordinateSpace
    order: str
    _record: dict
    left: Polynomial
    right: Polynomial
    modulus: int
    _fields = _Result._fields | {"left", "right", "modulus"}

    def __repr__(self):
        return f"({self.left})*({self.right}) modulo {integer_text(self.modulus)}"


@dataclass(frozen=True, eq=False, repr=False)
class _ReducedFraction(_Result):
    _space: _CoordinateSpace
    order: str
    _record: dict
    numerator: Polynomial
    denominator: Polynomial
    _fields = _Result._fields | {"numerator", "denominator"}

    def __repr__(self):
        return f"({self.numerator})/({self.denominator})"


@dataclass(frozen=True, eq=False, repr=False)
class _PolynomialDivision(_Result):
    _space: _CoordinateSpace
    order: str
    _record: dict
    quotient: Polynomial
    remainder: Polynomial
    _fields = _Result._fields | {"quotient", "remainder"}

    def __repr__(self):
        return f"Quotient {self.quotient}, remainder {self.remainder}"


@dataclass(frozen=True, eq=False, repr=False)
class _ExtendedGCD(_Result):
    _space: _CoordinateSpace
    order: str
    _record: dict
    gcd: Polynomial
    left_coefficient: Polynomial
    right_coefficient: Polynomial
    _fields = _Result._fields | {"gcd", "left_coefficient", "right_coefficient"}

    def __repr__(self):
        return f"GCD {self.gcd}, Bézout coefficients ({self.left_coefficient}, {self.right_coefficient})"


@dataclass(frozen=True, eq=False, repr=False)
class _LocalNormalForm(_PointResult):
    remainder: Polynomial
    unit: Polynomial
    _fields = _PointResult._fields | {"remainder", "unit", "reduction"}

    @property
    def reduction(self):
        return self._record["result"]["reduction"]

    def __repr__(self):
        return f"Local normal form at [{', '.join(self.point)}] (remainder={self.remainder}, unit={self.unit})"


@dataclass(frozen=True, eq=False, repr=False)
class _OrderedPolynomial(Polynomial):
    order: str
    _fields = Polynomial._fields | {"order"}


@dataclass(frozen=True, eq=False, repr=False)
class _PolynomialResult(_Result, _OrderedPolynomial):
    _record: dict
    _fields = _Result._fields | _OrderedPolynomial._fields | {"polynomial"}

    @property
    def polynomial(self):
        return self


class _PresentedRemainder(_PolynomialResult):
    @property
    def coeffs(self):
        return self.parent.coeffs

    @property
    def ring(self):
        return deepcopy(self._record["result"]["ring"])

    @property
    def value(self):
        return self

    _fields = _PolynomialResult._fields | {"value"}


class _NativeGCDResult(_PolynomialResult):
    """A computed GCD with its native value and the operands needed for replay."""

    status = "ok"
    type = "polynomial"
    operation = "gcd"

    def __init__(self, parent, order, handle, left, right, compute, elapsed):
        self.__dict__.update(_space=parent, order=order, _native_polynomial=handle,
                             _operands=(left, right), _compute=compute, _elapsed=elapsed)

    def __bool__(self):
        return not self._space._native_ring.polynomial_is_zero(self._native_polynomial)

    def _expression(self, handle):
        row = self._space._native_ring.polynomial_row(handle)
        return native.from_row(self._space.generators, row.decode("ascii"))

    @cached_property
    def _value(self):
        return self._expression(self._native_polynomial)

    @property
    def result(self):
        text = format_poly(native.terms(self._space.generators, self._value), self.variables)
        return {"type": self.type, "ring": self.ring, "polynomial": text}

    @property
    def execution(self):
        stage = {"operation": "polynomial_gcd", "backend": "cpu", "algorithm": "flint",
                 "order": self.order, "elapsed_ns": self._elapsed}
        return {"requested": self._compute, "backend": "cpu", "device": "CPU", "stages": [stage],
                "fallback_reasons": [], "elapsed_ms": round(self._elapsed / 1e6, 3)}

    @cached_property
    def _record(self):
        from .algebra_replay import make_replay

        prepared = {key: self._expression(handle) for key, handle in
                    zip(("polynomial", "other_polynomial"), self._operands)}
        request = {"operation": self.operation, "ring": self.ring, "compute": self._compute,
                   "operands": {key: str(poly) for key, poly in prepared.items()}}
        return {"status": self.status, "operation": self.operation, "result": self.result,
                "execution": self.execution, "replay": make_replay(request, prepared)}


@dataclass(frozen=True, eq=False, repr=False)
class _Resultant(_PolynomialResult):
    inclusion: "RingHomomorphism"
    _fields = _PolynomialResult._fields | {"inclusion"}


class _Factor(NamedTuple):
    polynomial: Polynomial
    multiplicity: int

    def session_attribute(self, name):
        if name in self._fields:
            return getattr(self, name)
        raise AttributeError(f"A factor has no Atlas field {name!r}.")


@dataclass(frozen=True, eq=False, repr=False)
class _Factorization(_Result):
    _space: _CoordinateSpace
    order: str
    _record: dict
    unit: Fraction
    factors: tuple[_Factor, ...]
    _fields = _Result._fields | {"unit", "factors"}

    def __repr__(self):
        terms = [rational_text(self.unit)]
        for polynomial, multiplicity in self.factors:
            power = "" if multiplicity == 1 else "^" + integer_text(multiplicity)
            terms.append(f"({polynomial}){power}")
        return "*".join(terms)


@dataclass(frozen=True, eq=False, repr=False)
class _AbsoluteFactorization(_Factorization):
    inclusion: "RingHomomorphism"
    _fields = _Factorization._fields | {"inclusion"}

    @property
    def coeffs(self):
        return self.ambient.coeffs

    @property
    def ring(self):
        return deepcopy(self._record["result"]["ring"])

    def __repr__(self):
        product = super().__repr__()
        return product if self.coeffs is QQ else f"{product} over {self.coeffs}"


@dataclass(frozen=True, eq=False, repr=False)
class _ScalarResult(_Result):
    _space: _CoordinateSpace
    order: str
    value: int | bool | None
    _record: dict
    _fields = _Result._fields | {"value"}

    def __repr__(self):
        return repr(self.value)

    def __bool__(self):
        return bool(self.value)

    def __eq__(self, other):
        if isinstance(other, _ScalarResult):
            return self.value == other.value
        return self.value == other


class _QuotientMembership(_ScalarResult):
    _fields = _ScalarResult._fields | {"parent"}

    @property
    def parent(self):
        return self._space

    @property
    def variables(self):
        return self.parent.names

    @property
    def ring(self):
        return self.parent.ring


class _PresentationBoolean(_ScalarResult):
    _fields = _ScalarResult._fields | {"parent"}

    @property
    def parent(self):
        return self._space

    @property
    def ring(self):
        return deepcopy(self._record["result"]["ring"])

    @property
    def coeffs(self):
        return self.parent.coeffs


class _QuotientData:
    _fields = {"scope", "finite"}

    @property
    def scope(self):
        return self._record["result"]["scope"]

    @property
    def finite(self):
        return self._record["result"]["finite"]


class _QuotientNumber(_QuotientData, _ScalarResult):
    _fields = _ScalarResult._fields | _QuotientData._fields
    _infinite_display = "infinite colength"

    def __repr__(self):
        return integer_text(self.value) if self.finite else self._infinite_display


class _LocalNumber(_AtPoint, _QuotientNumber):
    _fields = _QuotientNumber._fields | {"point"}
    _infinite_display = "infinite"


class _AeCodimension(_LocalNumber):
    _fields = _LocalNumber._fields | {"method", "lower_bound", "jet_degree", "contact_order", "last_weight", "reason"}

    @property
    def method(self):
        return self._record["result"]["method"]

    @property
    def lower_bound(self):
        return self._record["result"].get("lower_bound")

    @property
    def jet_degree(self):
        return self._record["result"].get("jet_degree")

    @property
    def contact_order(self):
        return self._record["result"].get("contact_order")

    @property
    def last_weight(self):
        return self._record["result"].get("last_weight")

    @property
    def reason(self):
        return self._record["result"].get("reason")

    def __repr__(self):
        return "inconclusive" if self.finite is None else super().__repr__()


class _AeCodimensionTmFilt(_LocalNumber):
    """The record of ae_codimension_tm_filt (native/ae_tm_filt.cpp)."""
    _fields = _LocalNumber._fields | {"method", "status", "tm_code", "jet_degree", "level", "tk_codimension",
                                      "contact_power", "passes", "reason", "elapsed_ms", "basis"}

    def _get(self, key):
        return self._record["result"].get(key)

    @cached_property
    def basis(self):
        """Monomial vectors x^b e_j whose classes form a basis of theta(f)/TA_e f, or None without a finite answer."""
        rows = self._get("normal_basis")
        if rows is None:
            return None
        zero = polynomial("0", ring=self._space)
        width = self._get("target_dimension")
        return tuple(tuple(polynomial(row["monomial"], ring=self._space) if j == row["component"] - 1 else zero
                           for j in range(width)) for row in rows)

    method = property(lambda self: self._get("method"))
    status = property(lambda self: self._get("status"))
    tm_code = property(lambda self: self._get("tm_code"))
    jet_degree = property(lambda self: self._get("jet_degree"))
    level = property(lambda self: self._get("level"))
    tk_codimension = property(lambda self: self._get("tk_codimension"))
    contact_power = property(lambda self: self._get("contact_power"))
    passes = property(lambda self: deepcopy(self._get("passes")))
    reason = property(lambda self: self._get("reason"))
    elapsed_ms = property(lambda self: self._get("elapsed_ms"))

    def __repr__(self):
        if self.status == "no_answer":
            return "no answer"
        return super().__repr__()


class _AeCodimensionTmAlg(_LocalNumber):
    """The record of ae_codimension_tm_alg (native/ae_tm_alg.cpp)."""
    _fields = _LocalNumber._fields | {"method", "status", "tm_code", "data_degree", "multiplicity", "fhat",
                                      "guidance", "phases_ms", "steps", "modular", "budget", "info", "reason",
                                      "elapsed_ms"}

    def _get(self, key):
        return self._record["result"].get(key)

    method = property(lambda self: self._get("method"))
    status = property(lambda self: self._get("status"))
    tm_code = property(lambda self: self._get("tm_code"))
    data_degree = property(lambda self: self._get("data_degree"))
    multiplicity = property(lambda self: self._get("multiplicity"))
    fhat = property(lambda self: self._get("fhat"))
    guidance = property(lambda self: self._get("guidance"))
    phases_ms = property(lambda self: deepcopy(self._get("phases_ms")))
    steps = property(lambda self: deepcopy(self._get("steps")))
    modular = property(lambda self: deepcopy(self._get("modular")))
    budget = property(lambda self: self._get("budget"))
    info = property(lambda self: self._get("info"))
    reason = property(lambda self: self._get("reason"))
    elapsed_ms = property(lambda self: self._get("elapsed_ms"))

    def __repr__(self):
        if self.status == "no_answer":
            return "no answer"
        return super().__repr__()


class _AeCodimensionTmGlobal(_LocalNumber):
    """The record of ae_codimension_tm_global (native/ae_tm_global.cpp)."""
    _fields = _LocalNumber._fields | {"method", "status", "exact", "tm_code", "hypotheses", "local_colength",
                                      "positions", "kernel_generators", "global_length", "length_steps", "phases_ms", "eliminate",
                                      "std", "reason", "elapsed_ms"}

    def _get(self, key):
        return self._record["result"].get(key)

    method = property(lambda self: self._get("method"))
    status = property(lambda self: self._get("status"))
    exact = property(lambda self: self._get("exact"))
    tm_code = property(lambda self: self._get("tm_code"))
    hypotheses = property(lambda self: deepcopy(self._get("hypotheses")))
    local_colength = property(lambda self: self._get("local_colength"))
    positions = property(lambda self: self._get("positions"))
    kernel_generators = property(lambda self: self._get("kernel_generators"))
    global_length = property(lambda self: self._get("global_length"))
    length_steps = property(lambda self: deepcopy(self._get("length_steps")))
    phases_ms = property(lambda self: deepcopy(self._get("phases_ms")))
    eliminate = property(lambda self: deepcopy(self._get("eliminate")))
    std = property(lambda self: deepcopy(self._get("std")))
    reason = property(lambda self: self._get("reason"))
    elapsed_ms = property(lambda self: self._get("elapsed_ms"))

    def __repr__(self):
        if self.status == "no_answer":
            return "no answer"
        return super().__repr__()


class _AeCodimensionTmInit(_LocalNumber):
    """The record of ae_codimension_tm_init (native/ae_tm_init.cpp)."""
    _fields = _LocalNumber._fields | {"method", "status", "upper_bound", "weights", "degrees", "initial_codimension",
                                      "last_weight", "columns", "form", "modular_codimension", "phases_ms",
                                      "candidates", "tail", "exact", "reason", "elapsed_ms",
                                      "certificate", "primes_used", "dual_generators", "lifted"}

    def _get(self, key):
        return self._record["result"].get(key)

    method = property(lambda self: self._get("method"))
    status = property(lambda self: self._get("status"))
    upper_bound = property(lambda self: self._get("upper_bound"))
    weights = property(lambda self: deepcopy(self._get("weights")))
    degrees = property(lambda self: deepcopy(self._get("degrees")))
    initial_codimension = property(lambda self: self._get("initial_codimension"))
    last_weight = property(lambda self: self._get("last_weight"))
    columns = property(lambda self: self._get("columns"))
    form = property(lambda self: self._get("form"))
    modular_codimension = property(lambda self: self._get("modular_codimension"))
    phases_ms = property(lambda self: deepcopy(self._get("phases_ms")))
    candidates = property(lambda self: deepcopy(self._get("candidates")))
    tail = property(lambda self: self._get("tail"))
    exact = property(lambda self: deepcopy(self._get("exact")))
    certificate = property(lambda self: self._get("certificate"))
    primes_used = property(lambda self: self._get("primes_used"))
    dual_generators = property(lambda self: self._get("dual_generators"))
    lifted = property(lambda self: deepcopy(self._get("lifted")))
    reason = property(lambda self: self._get("reason"))
    elapsed_ms = property(lambda self: self._get("elapsed_ms"))

    def __repr__(self):
        if self.status == "upper_bound":
            return f"at most {self.upper_bound}"
        if self.finite is None:
            return "no answer"
        return super().__repr__()


@dataclass(frozen=True, eq=False, repr=False)
class _HilbertSeries(_Result):
    _space: _CoordinateSpace
    order: str
    _record: dict
    _fields = _Result._fields | {"scope", "numerator", "denominator_power", "dimension", "multiplicity"}

    @property
    def scope(self):
        return self._record["result"]["scope"]

    @property
    def numerator(self):
        return deepcopy(self._record["result"]["numerator"])

    @property
    def denominator_power(self):
        return self._record["result"]["denominator_power"]

    @property
    def dimension(self):
        return self._record["result"]["dimension"]

    @property
    def multiplicity(self):
        return self._record["result"]["multiplicity"]

    def __repr__(self):
        return format_hilbert_series(self._record["result"]["numerator"], self.denominator_power)


class _TangentConeHilbertSeries(_AtPoint, _HilbertSeries):
    _fields = _HilbertSeries._fields | {"point"}


class _HilbertSamuelMultiplicity(_AtPoint, _ScalarResult):
    _fields = _ScalarResult._fields | {"point", "scope", "dimension"}

    @property
    def dimension(self):
        return self._record["result"]["dimension"]

    def __repr__(self):
        return integer_text(self.value)


class _EmbeddingDimension(_TangentDimensions, _AtPoint, _ScalarResult):
    _fields = _ScalarResult._fields | {"point", "scope", "ambient_dimension", "jacobian_rank"}

class _LocalDimension(_AtPoint, _ScalarResult):
    _fields = _ScalarResult._fields | {"point", "scope", "local_dimension"}

    @property
    def local_dimension(self):
        return self._record["result"]["local_dimension"]


class _LocalSmoothness(_LocalDimension):
    _fields = _LocalDimension._fields | {"embedding_dimension", "jacobian_rank"}

    @property
    def embedding_dimension(self):
        return self._record["result"]["embedding_dimension"]

    @property
    def jacobian_rank(self):
        return self._record["result"]["jacobian_rank"]


class _HilbertSamuelFunction(_PointResult):
    _fields = _PointResult._fields | {"degrees", "values", "graded_values", "dimension", "multiplicity"}

    @property
    def degrees(self):
        return list(self._record["result"]["degrees"])

    @property
    def values(self):
        return list(self._record["result"]["values"])

    @property
    def graded_values(self):
        return list(self._record["result"]["graded_values"])

    @property
    def dimension(self):
        return self._record["result"]["dimension"]

    @property
    def multiplicity(self):
        return self._record["result"]["multiplicity"]

    def __repr__(self):
        return (f"Hilbert–Samuel function ({self.scope}, dimension={self.dimension}, "
                f"multiplicity={integer_text(self.multiplicity)}, values={result_json(self.values)})")


@dataclass(frozen=True, eq=False, repr=False)
class _QuotientBasis(_QuotientData, _Result):
    _space: _CoordinateSpace
    order: str
    _record: dict
    basis: tuple[Polynomial, ...] | None
    _fields = _Result._fields | _QuotientData._fields | {"basis", "dimension"}

    @property
    def dimension(self):
        return self._record["result"]["dimension"]

    def __repr__(self):
        dimension = self.dimension if self.finite else "infinite"
        return f"{self.type}({self.scope}, dimension={dimension})"


class _LocalQuotientBasis(_AtPoint, _QuotientBasis):
    _fields = _QuotientBasis._fields | {"point"}


@dataclass(frozen=True, eq=False, repr=False)
class _JacobianAlgebra(_LocalQuotientBasis):
    generators: tuple[Polynomial, ...]
    _fields = _LocalQuotientBasis._fields | {"generators"}


def _polynomial(value, space):
    if isinstance(value, Polynomial):
        if value._space is space:
            return value
        if value._space is space.coeffs or (value._space is QQ and not space.coeffs.characteristic):
            return Polynomial(space, value._value)
        raise ValueError("These operands belong to different coordinate spaces.")
    if type(value) is int or isinstance(value, Fraction):
        return Polynomial(space, native.coerce(value))
    from .session_quotient import QuotientElement
    if isinstance(value, QuotientElement):
        raise TypeError("This operation needs an ambient polynomial. Use the class's .representative "
                        "when you intend to work in its ambient ring.")
    raise TypeError("Expected a polynomial or an exact rational number.")


def _unpack(values):
    if len(values) == 1 and isinstance(values[0], (tuple, list)):
        return tuple(values[0])
    return values


# Keep repeated eliminations from the same declaration in the same surviving
# space while users hold a result. Independent coordinate declarations stay distinct.
_subspaces = WeakValueDictionary()
_absolute_factor_spaces = WeakValueDictionary()


def _number_field_space(names, field, **declaration):
    from .session_polynomial import _NumberField
    parameter = native.Dummy(field["generator"])
    row, = affine_request(["decode", parameter.name, field["minimal_polynomial"]])
    coefficient_field = _NumberField(parameter, native.from_row((parameter,), row), field["embedding"])
    return _CoordinateSpace.named(names, coeffs=coefficient_field, **declaration)


def _absolute_factor_space(source, field):
    """Reuse the same scalar extension of a live input ring across compute policies."""
    key = (source, field["generator"], field["minimal_polynomial"], field["embedding"])
    target = _absolute_factor_spaces.get(key)
    if target is None:
        target = _absolute_factor_spaces.setdefault(key, _number_field_space(source.names, field))
    return target


def _result_space(space, names):
    if not names:
        return space if not space.generators else QQ
    if tuple(names) == space.names:
        return space
    by_name = dict(zip(space.names, space.generators))
    survivors = tuple(by_name[name] for name in names)
    key = (space, survivors)
    projected = _subspaces.get(key)
    if projected is None:
        weights = dict(zip(space.names, space.grading))
        projected = _CoordinateSpace(survivors, _monomial_order=space._monomial_order,
                                     _weights=tuple(weights[n] for n in names))
        _subspaces[key] = projected
    return projected


def _coordinate_space(variables):
    from .session_quotient import QuotientElement
    if isinstance(variables, _Coordinates):
        return variables.parent
    variables = _unpack((variables,))
    if not variables:
        return QQ
    if not isinstance(variables[0], (Polynomial, QuotientElement)):
        raise TypeError("Pass coordinate generators, for example variables=C.coordinates.")
    parent = variables[0].parent
    if len(variables) != len(parent.variables) or any(
        actual is not coordinate for actual, coordinate in zip(variables, parent.coordinates)
    ):
        raise ValueError("Use all coordinates in their declared order from one coordinate space, or supply its ring directly.")
    return parent


def _declared_space(ring, variables):
    from .session_quotient import QuotientRing
    if (ring is None) == (variables is None):
        raise ValueError("Supply exactly one of ring=f.parent or variables=(x, y).")
    space = ring if ring is not None else _coordinate_space(variables)
    if not isinstance(space, (_CoordinateSpace, QuotientRing)):
        from .session_localization import LocalRing
        if isinstance(space, LocalRing):
            raise TypeError("This operation requires polynomial coordinates. "
                            "Use L.ambient.coordinates for a calculation in the ambient polynomial ring.")
        raise TypeError("Pass a live parent ring, for example ring=f.parent.")
    return space


def polynomial(source, *, ring=None, variables=None):
    """Evaluate a polynomial expression in the specified parent, reducing it in a quotient ring."""
    from .session_pullback import chart_source
    from .session_quotient import QuotientRing
    from .worker_process import run_worker

    if not isinstance(source, str) or not source.strip():
        raise ValueError("polynomial expects a nonempty expression string.")
    space = _declared_space(ring, variables)
    if isinstance(space, QuotientRing):
        return space(polynomial(source, ring=space.ambient))
    generators = space.polynomial_generators
    source = chart_source(source, space)
    if space.coeffs.characteristic:
        return space.coeffs.polynomial(source, space)
    names = [g.name for g in generators]
    modulus = str(space.coeffs.minimal_polynomial) if space.coeffs is not QQ and "/" in source else None
    # Short, flat sums of monomials cannot expand products of sums. The
    # bounded parser also caps powers and intermediate coefficient sizes.
    if modulus is None and len(source) <= 128 and "(" not in source and ")" not in source:
        try:
            row = parse_expression(source, names, bounded=True, as_row=True)
        except LimitError:
            pass  # A quick-parser limit selects the unrestricted worker.
        else:
            return Polynomial(space, native.from_kernel_row(generators, row))

    request = {"source": source, "variables": names}
    if modulus is not None:
        request["coefficient_modulus"] = modulus
    status, record = run_worker(["engine.algebra_worker", "--polynomial"], request, None)
    if status != 200:
        raise ValueError(record["error"]["message"])
    return Polynomial(space, native.from_kernel_row(generators, record["terms"]))


def _polynomial_inputs(values, order, variables, default_space=QQ, *, ring=None, marked=False, finite=False, inherit_order=False):
    from .session_quotient import QuotientRing
    if variables is None and ring is None:
        space = next((f.parent for f in values if isinstance(f, Polynomial) and f.parent is not QQ), default_space)
    else:
        space = _declared_space(ring, variables)
    if isinstance(space, QuotientRing):
        raise TypeError("This operation requires a polynomial ring. Use K.ambient for the ambient ring of a quotient K.")
    if space.coeffs is not QQ and not (finite if space.coeffs.characteristic else marked):
        raise ValueError("Algebra operations require polynomial coordinates over QQ.")
    if space.has_relations and not (inherit_order or finite and space.coeffs.characteristic):
        raise ValueError("Algebra operations require polynomial coordinates with no quotient-ring relations.")
    if inherit_order:
        if order is not None and order != space._monomial_order:
            raise ValueError(f"The parent ring uses {space._monomial_order!r}. Declare different monomial orders on separate rings.")
        order = space._monomial_order
    # The common declaration already holds immutable polynomials in their exact
    # live parent. The general path also handles scalar embeddings and order-bearing results.
    if isinstance(values, tuple) and all(type(f) is Polynomial and f._space is space for f in values):
        polynomials = values
        if order is None:
            order = space._monomial_order
    else:
        polynomials = tuple(_polynomial(f, space) for f in values)
        if order is None:
            orders = {f.order for f in polynomials if isinstance(f, _OrderedPolynomial)}
            if len(orders) > 1:
                raise ValueError("Choose an explicit monomial order for these polynomials.")
            order = next(iter(orders), space._monomial_order)
    if order not in ("lex", "grevlex"):
        raise ValueError("Unsupported monomial order. Choose lex or grevlex.")
    return space, polynomials, order


def _assemble_ideal(space, generators):
    ring = space._native_ring
    if ring is None:
        return None
    return ring.ideal(tuple(f._native_polynomial for f in generators))


def ideal(*generators, order=None, variables=None, ring=None):
    """Return the ideal generated by the given elements in the specified or inferred ring.

    >>> R = ring("x", "y")
    >>> Z = ideal(0)
    >>> Z.parent == R  # True
    >>> K = quotient_ring(Z)
    >>> K(x+y).representative == x+y  # True

    Docs: docs/tutorial/rings.md#quotient-by-the-zero-ideal
    """
    from .session_localization import LocalRing, LocalFraction, LocalIdeal
    from .session_quotient import QuotientElement, QuotientIdeal, QuotientRing
    if ring is None and variables is None and len(generators) == 1 and isinstance(generators[0], _Coordinates):
        ring = generators[0].parent
    generators = _unpack(generators)
    if ring is None and isinstance(variables, _Coordinates) and isinstance(variables.parent, LocalRing):
        ring, variables = variables.parent, None
    if ring is None and variables is None:
        ring = next((f.parent for f in generators if isinstance(f, LocalFraction)), None)
    if isinstance(ring, LocalRing):
        if order is not None and order != ring.order:
            raise ValueError("A local ideal inherits the monomial order of its parent.")
        if variables is not None:
            raise ValueError("A local ideal already carries its ambient coordinates.")
        fractions = tuple(f if isinstance(f, LocalFraction) else ring.fraction(f) for f in generators)
        return LocalIdeal(ring, fractions, ring.order if order is None else order)
    explicit_parent = variables is not None or ring is not None
    if explicit_parent:
        ring = _declared_space(ring, variables)
    else:
        ring = next((f.parent for f in generators if isinstance(f, QuotientElement)), None)
    if isinstance(ring, QuotientRing):
        if order is not None and order != ring.order:
            raise ValueError(f"This quotient ring uses the monomial order {ring.order!r}.")
        return QuotientIdeal.declare(ring, generators, project=explicit_parent)
    if ring is None:
        # A coefficient belongs to the field and embeds into the common
        # polynomial parent. A geometric generator determines that parent.
        ring = next((f.parent for f in generators if isinstance(f, Polynomial)
                     and f.coeffs.characteristic and f.parent is not f.coeffs), None)
    space, generators, order = _polynomial_inputs(generators, order, None, ring=ring, finite=True, marked=True, inherit_order=True)
    if space.coeffs is not QQ or space.has_relations:
        return PresentedIdeal(space, generators, order)
    return Ideal(space, generators, order, _assemble_ideal(space, generators))


# Native construction handles polynomial generators that share a parent, and
# falls back to this Python declaration for every other input.
declare_ideal = ideal
ideal = ideal_constructor(declare_ideal, Polynomial, Ideal)


def _decode_algebra_polynomial(text, space):
    # Native arithmetic output can exceed the session's input-literal limits.
    if not space.polynomial_generators:
        return native.coerce(sparse_row(text).get((), 0))
    generators = space.polynomial_generators
    row, = affine_request(["decode", " ".join(g.name for g in generators), text])
    return native.from_kernel_row(generators, row)


def _typed(record, space, *, quotient_parent=None, defining_ideal=None, replay_generators=None):
    result = record["result"]
    kind = result["type"]
    if kind == "presentation-value":
        if type(result["value"]) is bool:
            return _PresentationBoolean(space, result["ring"]["order"], result["value"], record)
        if result.get("action") == "reduce" and isinstance(space, _CoordinateSpace):
            value = polynomial(result["value"], ring=space)
            return _PresentedRemainder(space, value._value, result["ring"]["order"], record)
        return _PresentationResult(space, result["ring"]["order"], record)
    if kind == "modular-values":
        relation = result.get("field_polynomial")
        def convert(value):
            if isinstance(value,list):
                return tuple(map(integer_from_decimal,value))
            return kernel_fraction(value) if "/" in value else integer_from_decimal(value)
        return _ModularValues(QQ, result["ring"]["order"], record, integer_from_decimal(result["modulus"]),
                              tuple(None if v is None else convert(v) for v in result["values"]),
                              convert(relation) if relation is not None else None)
    if kind == "matrix-analysis":
        return _MatrixAnalysis(QQ, result["ring"]["order"], record)
    names = result["ring"]["variables"]
    original_space = space
    # Tangent equations live in fresh displacement coordinates, even at the origin.
    space = (_CoordinateSpace.named(names) if kind in ("tangent-cone", "zariski-tangent-space")
             else _result_space(space, names))
    order = result["ring"]["order"]

    def decode(text, coordinate_space=space):
        return _decode_algebra_polynomial(text, coordinate_space)

    def polynomials(expressions, coordinate_space=space):
        return tuple(Polynomial(coordinate_space, decode(text, coordinate_space)) for text in expressions)

    def inclusion():
        from .session_maps import hom
        # The surviving generators retain their identities in the original ring.
        return hom(space, original_space, images=[Polynomial(original_space, g) for g in space.generators])

    if "relations" in result["ring"] and record["operation"] != "quotient-ring":
        from .session_quotient import QuotientIdeal
        if quotient_parent is None:
            # Public replay creates a fresh owner. Preserve the caller's defining
            # equations even when the native operation normalized those equations.
            ambient = {key: value for key, value in result["ring"].items() if key != "relations"}
            normalized = result["ring"]["relations"]
            equations = normalized if replay_generators is None else replay_generators
            declaration = dict(operation="quotient-ring", ring=ambient, compute=record["execution"]["requested"],
                               operands=dict(action="declare", ideal=equations))
            receipt = _evaluate(declaration, known_basis=equations == normalized)
            quotient_parent = _typed(receipt, space, replay_generators=equations)
        if kind == "quotient-ideal":
            return QuotientIdeal(quotient_parent, order, record)
        if kind == "boolean":
            return _QuotientMembership(quotient_parent, order, result["value"], record)
    if kind in ("quotient-ring", "quotient-element"):
        from .session_quotient import QuotientElement, quotient_parent_from_record
        if quotient_parent is None:
            quotient_parent = quotient_parent_from_record(
                record, space, polynomials(result["relations"]), defining_ideal, replay_generators)
        if kind == "quotient-ring":
            return quotient_parent
        representative = _OrderedPolynomial(space, decode(result["representative"]), order)
        return QuotientElement(quotient_parent, representative, record)
    if kind == "localization":
        element = result.get("element")
        if element is not None:
            numerator, denominator = polynomials((element["numerator"], element["denominator"]))
            element = _LocalElement(numerator, denominator, element["member"], element["unit"])
        return _Localization(space, order, record, Ideal(space, polynomials(result["prime"]), order),
                             Ideal(space, polynomials(result["generators"]), order), element)
    if kind == "normalization":
        components = []
        for component in result["components"]:
            target_names = component["ring"]["variables"]
            target = _CoordinateSpace.named(target_names)
            target_order = component["ring"]["order"]
            fractions = tuple(_NormalizationFraction(*polynomials((f["numerator"], f["denominator"])))
                              for f in component["fractions"])
            components.append(_NormalizedComponent(
                target, target_order, Ideal(space, polynomials(component["prime"]), order),
                Ideal(target, polynomials(component["relations"], target), target_order),
                polynomials(component["images"], target), fractions))
        return _Normalization(space, order, record, tuple(components))
    if record["operation"] == "eliminate":
        return _EliminatedIdeal(space, polynomials(result["generators"]), order, record, inclusion())
    if kind == "basis":
        return _Basis(space, order, record)
    if kind == "ideal":
        return _IdealResult(space, polynomials(result["generators"]), order, record)
    if kind == "primary-decomposition":
        components = tuple(_PrimaryComponent(Ideal(space, polynomials(component["primary"]), order),
                                             Ideal(space, polynomials(component["prime"]), order))
                           for component in result["components"])
        return _PrimaryDecomposition(space, order, record, components)
    if kind == "local-standard-basis":
        return _LocalStandardBasis(space, order, record, polynomials(result["generators"]))
    if kind == "tangent-cone":
        return _TangentCone(space, order, record, polynomials(result["generators"]))
    if kind == "zariski-tangent-space":
        directions = tuple(tuple(map(coordinate_fraction, vector)) for vector in result["basis"])
        return _ZariskiTangentSpace(space, order, record, polynomials(result["equations"]), directions)
    if kind == "tangent-cone-hilbert-series":
        return _TangentConeHilbertSeries(space, order, record)
    if kind == "hensel-factors":
        return _HenselFactors(space, order, record, *polynomials((result["left"], result["right"])),
                              integer_from_decimal(result["modulus"]))
    if kind == "cancel-fraction":
        return _ReducedFraction(space, order, record, *polynomials((result["numerator"], result["denominator"])))
    if kind == "polynomial-division":
        return _PolynomialDivision(space, order, record, *polynomials((result["quotient"], result["remainder"])))
    if kind == "extended-gcd":
        return _ExtendedGCD(space, order, record, *polynomials((result["gcd"], result["left_coefficient"],
                                                                result["right_coefficient"])))
    if kind == "local-normal-form":
        remainder, unit = polynomials((result["remainder"], result["unit"]))
        return _LocalNormalForm(space, order, record, remainder, unit)
    if kind == "hilbert-series":
        return _HilbertSeries(space, order, record)
    if kind == "hilbert-samuel-function":
        return _HilbertSamuelFunction(space, order, record)
    if kind in ("quotient-basis", "local-jacobian-algebra"):
        basis = None if result["basis"] is None else polynomials(result["basis"])
        if kind == "local-jacobian-algebra":
            return _JacobianAlgebra(space, order, record, basis, polynomials(result["generators"]))
        cls = _QuotientBasis if result["scope"] == "global" else _LocalQuotientBasis
        return cls(space, order, record, basis)
    if record["operation"] == "resultant":
        return _Resultant(space, decode(result["polynomial"]), order, record, inclusion())
    if kind == "polynomial":
        return _PolynomialResult(space, decode(result["polynomial"]), order, record)
    if kind in ("factorization", "absolute-factorization", "squarefree-factorization"):
        field = result["ring"]["field"]
        if isinstance(field, dict):
            space = _absolute_factor_space(original_space, field)
        unit = sparse_row(result["unit"])[()]
        factors = tuple(
            _Factor(_OrderedPolynomial(space, decode(entry["polynomial"], space), order), entry["multiplicity"])
            for entry in result["factors"]
        )
        if kind == "absolute-factorization":
            from .session_maps import hom
            embedding = hom(original_space, space, images=space.coordinates)
            return _AbsoluteFactorization(space, order, record, unit, factors, embedding)
        return _Factorization(space, order, record, unit, factors)
    if kind in ("boolean", "integer"):
        if record["operation"] == "ae-codimension":
            return _AeCodimension(space, order, result["value"], record)
        if record["operation"] == "ae-codimension-tm-filt":
            return _AeCodimensionTmFilt(space, order, result["value"], record)
        if record["operation"] == "ae-codimension-tm-alg":
            return _AeCodimensionTmAlg(space, order, result["value"], record)
        if record["operation"] == "ae-codimension-tm-global":
            return _AeCodimensionTmGlobal(space, order, result["value"], record)
        if record["operation"] == "ae-codimension-tm-init":
            return _AeCodimensionTmInit(space, order, result["value"], record)
        if record["operation"] == "hilbert-samuel-multiplicity":
            return _HilbertSamuelMultiplicity(space, order, result["value"], record)
        if record["operation"] == "embedding-dimension":
            return _EmbeddingDimension(space, order, result["value"], record)
        if record["operation"] == "local-dimension":
            return _LocalDimension(space, order, result["value"], record)
        if record["operation"] == "local-smoothness":
            return _LocalSmoothness(space, order, result["value"], record)
        cls = _ScalarResult
        if "finite" in result:
            cls = _QuotientNumber if result["scope"] == "global" else _LocalNumber
        return cls(space, order, result["value"], record)
    raise ValueError(f"Unknown algebra result type {kind!r}.")


def _evaluate(request, *, known_basis=False, typed_map=False, standard_generators=False):
    from .algebra import calculate_algebra

    status, record = calculate_algebra(request, known_basis=known_basis, _typed_map=typed_map, standard_generators=standard_generators)
    if status != 200:
        raise ValueError(record["error"]["message"])
    return record


def _evaluate_live_quotient_ideal(request, *, standard_generators=False):
    """Evaluate already-serialized live operands; the kernel may decline in-process work."""
    from .algebra import dispatch

    if request["compute"] in ("cpu", "auto") and current_replay_scope() is None:
        ring, operands = request["ring"], request["operands"]
        groups = (ring["variables"], ring["relations"], operands["ideal"], operands.get("other_ideal", ()),
                  (operands.get("polynomial", ""),))
        exponent = operands.get("exponent", 0)
        short_exponent = exponent.bit_length() <= 64 if type(exponent) is int else len(exponent) <= 32
        # Bound parsing before the native work gate. Every polynomial here is
        # already expanded by Atlas; a public request can contain arbitrary expressions.
        if short_exponent and all(len(group) <= 16 and all(len(row) <= 256 for row in group) for group in groups):
            result = dispatch(request, known_basis=True, try_bounded_quotient=True, standard_generators=standard_generators)
            if result is not None:
                return result
    return _evaluate(request, known_basis=True, standard_generators=standard_generators)


def algebra_request(source):
    """Replay an algebra JSON request in a fresh coordinate space."""
    if not isinstance(source, str):
        raise TypeError("algebra_request expects a JSON request string.")
    request = json.loads(source)
    if isinstance(request, dict) and request.get("operation") == "jacobian-ring":
        # The native context stays live in this session; the request replays its steps there.
        from .jacobian_ring import replay
        return replay(request)
    record = _evaluate(request)
    names = request["ring"]["variables"]
    ring = request["ring"]
    coeffs = QQ
    field = ring.get("field")
    marked = isinstance(field, dict) and "embedding" in field
    if isinstance(field, dict) and not marked and record["operation"] in ("ring-presentation", "localized-ring"):
        from .finite_fields import archived_field
        coeffs = archived_field(ring["field"])
    declaration = dict(order=ring.get("order", "grevlex"),
                       grading=tuple(integer_from_decimal(str(w)) for w in ring.get("grading", ())))
    if marked:
        space = _number_field_space(names, record["result"]["ring"]["field"], **declaration)
    else:
        space = _CoordinateSpace.named(names, coeffs=coeffs, **declaration)
    if record["operation"] in ("ring-presentation", "localized-ring"):
        from .session_presentation import ideal_from_rows
        if ring.get("relations"):
            space = ideal_from_rows(space, ring["relations"]).quotient_ring
        if record["operation"] == "localized-ring":
            from .session_localization import replay_localization
            space = replay_localization(space, request["operands"]["parameters"])
        return _typed(record, space)
    if record["operation"] == "quotient-ring" and "relations" in request["ring"]:
        from .session_quotient import replay_further_quotient
        return replay_further_quotient(request, record, space)
    generators = (request["operands"]["ideal"] if record["operation"] == "quotient-ring"
                  else request["ring"].get("relations"))
    return _typed(record, space, replay_generators=generators)


def _require_ideal(value, *, allow_quotient=False):
    if not isinstance(value, Ideal):
        raise TypeError("Pass an ideal or a Gröbner basis.")
    if not allow_quotient and not isinstance(value.parent, _CoordinateSpace):
        raise ValueError("This operation currently requires an ideal in a polynomial ring.")
    return value


def _calculate(operation, left, compute, **operands):
    from .session_quotient import QuotientIdeal
    if operation in ("normal-form", "membership") and isinstance(left, Ideal):
        left = vars(left).get("_standard_basis", left)
    if isinstance(left, QuotientIdeal) and operation in QUOTIENT_IDEAL_OPERATIONS:
        parent = left.parent
        if "other_ideal" in operands:
            # _binary_ideals checked both live parents before serializing.
            operands["other_ideal"] = operands["other_ideal"]._record["result"]["generators"]
        if "polynomial" in operands:
            operands["polynomial"] = str(parent._lift(operands["polynomial"]))
        operands["ideal"] = left._record["result"]["generators"]
        request = dict(operation=operation, ring=parent.ring, operands=operands, compute=compute)
        standard = operation in ("membership", "normal-form") and left.operation == "groebner"
        record = _evaluate_live_quotient_ideal(request, standard_generators=standard)
        return _typed(record, parent.ambient, quotient_parent=parent)
    accepts_cone = operation in ("tangent-cone-hilbert-series", "zariski-tangent-space", "embedding-dimension",
                                 "local-dimension", "local-smoothness")
    local_basis = (isinstance(left, _LocalStandardBasis)
                   and (accepts_cone or operation in ("local-normal-form", "local-quotient-basis",
                                                      "hilbert-samuel-function", "hilbert-samuel-multiplicity",
                                                      "tangent-cone")))
    cone = isinstance(left, _TangentCone) and accepts_cone
    if not (local_basis or cone):
        left = _require_ideal(left)
    point = operands.pop("point", None)
    if point is not None:
        operands["point"] = _local_point(point, len(left.variables))
        if cone and any(coordinate != "0" for coordinate in operands["point"]):
            raise ValueError("The point of a saved tangent cone must be its vertex (all tangent coordinates zero).")
    if local_basis:
        saved_point = left.point
        if operands.setdefault("point", saved_point) != saved_point:
            raise ValueError("The supplied point differs from the saved local standard basis point.")
    for key in ("other_ideal", "prime"):
        if key not in operands:
            continue
        right = _require_ideal(operands[key])
        if right._space is not left._space:
            raise ValueError("These ideals belong to different parent rings (different coordinate spaces). "
                             "Map their generators into the same ring first.")
        if right.order != left.order and operation not in ("ideal-sum", "ideal-product"):
            raise ValueError("These ideals have different monomial orders.")
        operands[key] = [str(f) for f in right.generators]
    for key in ("polynomial", "numerator", "denominator"):
        if key in operands:
            operands[key] = str(_polynomial(operands[key], left._space))
    operands["ideal"] = [str(f) for f in left.generators]
    request = {"operation": operation, "ring": left.ring, "operands": operands, "compute": compute}
    known_basis = ((local_basis and operation == "local-normal-form") or
                   (isinstance(left, _Basis) and operation in ("groebner", "normal-form", "membership", "multiplicity")))
    return _typed(_evaluate(request, known_basis=known_basis), left._space)


def groebner(ideal, *, compute="auto"):
    from .session_localization import LocalIdeal
    if isinstance(ideal, (PresentedIdeal, LocalIdeal)):
        from .session_presentation import standardize
        return standardize(ideal, compute=compute)
    if compute == "auto" and isinstance(ideal, Ideal) and "_standard_basis" in vars(ideal):
        return vars(ideal)["_standard_basis"]
    basis = _calculate("groebner", ideal, compute)
    vars(basis)["is_standard"] = True
    vars(basis)["_standard_basis"] = basis
    vars(ideal).setdefault("_standard_basis", basis)
    return basis


def normal_form(polynomial, ideal, *, compute="auto"):
    if isinstance(ideal, PresentedIdeal):
        return _presented_reduction(polynomial, ideal, "reduce", compute)
    return _calculate("normal-form", ideal, compute, polynomial=polynomial)


def _presented_reduction(element, ideal, action, compute):
    parent = ideal.parent
    basis = vars(ideal).get("_standard_basis", ideal)
    ring = dict(ideal.ring, relations=list(map(str, parent.relation_ideal.generators)),
                grading=list(map(integer_text, parent.ambient.grading)))
    params = dict(action=action, generators=list(map(str, basis.generators)), polynomial=str(_polynomial(element, parent)))
    request = dict(operation="ring-presentation", ring=ring, operands=dict(parameters=params), compute=compute)
    return _typed(_evaluate(request), parent)


def _local_point(point, dimension):
    if not isinstance(point, (list, tuple)):
        raise TypeError("Pass the point as a list or tuple in coordinate order.")
    entries = []
    for value in point:
        if isinstance(value, Polynomial):
            if value.parent is not QQ:
                raise ValueError("A polynomial used as a point coordinate must have parent QQ.")
            value = value._value.scalar
        entries.append(rational_text(value) if isinstance(value, Fraction) else value)
    return normalize_point(entries, dimension)


def local_standard_basis(ideal, *, point=None, compute="auto"):
    return _calculate("local-standard-basis", ideal, compute, point=point)


def local_normal_form(polynomial, ideal, *, point=None, compute="auto"):
    return _calculate("local-normal-form", ideal, compute, polynomial=polynomial, point=point)


def membership(polynomial, ideal, *, compute="auto"):
    from .session_localization import LocalIdeal
    if isinstance(ideal, PresentedIdeal):
        return _presented_reduction(polynomial, ideal, "contains", compute)
    if isinstance(ideal, LocalIdeal):
        numerator, _ = ideal.parent._pair(polynomial)
        parent = ideal.parent
        data = {k: v for k, v in parent._presentation.items() if k in
                ("prime", "primes", "kind", "element", "quotient_relations")}
        base = parent
        while base._quotient_by is not None:
            base = base.domain
        ring = dict(variables=list(parent.names), relations=list(map(str, base.relation_ideal.generators)),
                    grading=list(map(integer_text, parent.ambient.grading)), order=parent.order,
                    field="QQ" if parent.coeffs is QQ else parent.coeffs.declaration)
        data.update(action="contains", generators=[f._numerator for f in ideal.generators], polynomial=numerator)
        request = dict(operation="localized-ring", ring=ring, operands=dict(parameters=data), compute=compute)
        return _typed(_evaluate(request), ideal.parent)
    return _calculate("membership", ideal, compute, polynomial=polynomial)


def _elimination_name(variable, space):
    if isinstance(variable, Polynomial):
        coordinate = _polynomial(variable, space)._value
        if not coordinate.is_Symbol:
            raise ValueError("Elimination requires a coordinate variable.")
        variable = coordinate.name
    if not isinstance(variable, str) or variable not in space.names:
        raise ValueError("Choose a declared coordinate variable to eliminate.")
    return variable


def _calculate_polynomials(operation, order, variables, compute, *, point=None, eliminate_variable=None, **operands):
    default_space = eliminate_variable._space if isinstance(eliminate_variable, Polynomial) else QQ
    space, values, order = _polynomial_inputs(operands.values(), order, variables, default_space)
    inputs = {key: str(f) for key, f in zip(operands, values)}
    if operation == "resultant":
        inputs["variables"] = [_elimination_name(eliminate_variable, space)]
    if point is not None:
        inputs["point"] = _local_point(point, len(space.names))
    request = {"operation": operation, "ring": {"field": "QQ", "variables": list(space.names), "order": order},
               "operands": inputs, "compute": compute}
    if operation in {"absolute-factor", "squarefree-factor", "polynomial-division", "extended-gcd", "cancel-fraction", "gcd", "factor"}:
        from .algebra import dispatch
        from .polynomial import saved_polynomial_input
        # These expanded strings came from live polynomials after ownership
        # checks. Their coefficients can exceed the user's decimal literal limit.
        with saved_polynomial_input():
            if operation in ("gcd", "factor") and compute in ("cpu", "auto"):
                return _typed(_evaluate(request), space)
            return _typed(dispatch(request), space)
    return _typed(_evaluate(request), space)


def gcd(left, right, *, order=None, variables=None, compute="auto"):
    """Monic polynomial GCD in the common coordinate space, or QQ for scalars."""
    if compute in ("auto", "cpu") and current_replay_scope() is None:
        # Ordinary polynomials already carry their complete parent, and
        # native handles exist only for polynomial rings over QQ.
        if (variables is None and type(left) is Polynomial and type(right) is Polynomial
                and left._space is right._space and order in (None, "grevlex", "lex")):
            space = left._space
            order = order or "grevlex"
        else:
            space, (left, right), order = _polynomial_inputs((left, right), order, variables, QQ)
        calculate = getattr(space._native_ring, "polynomial_gcd", None)
        if calculate is not None:
            a, b = left._native_polynomial, right._native_polynomial
            started = perf_counter_ns()
            handle = calculate(a, b, order == "lex")
            if handle is not None:
                return _NativeGCDResult(space, order, handle, a, b, compute, perf_counter_ns() - started)
    return _calculate_polynomials("gcd", order, variables, compute, polynomial=left, other_polynomial=right)


def hensel_factors(polynomial, left, right, prime, *, order=None, variables=None, compute="auto"):
    """Return the two monic factors lifted from a prime modulus to its square.

    >>> x = coordinates("x")
    >>> H = hensel_factors(x^2-2, x-3, x+3, 7, compute="gpu")
    >>> H.left, H.right, H.modulus  # (x+39, x+10, 49)

    Docs: docs/tutorial/polynomials-and-ideals.md#lift-two-coprime-polynomial-factors
    """
    from .algebra import dispatch
    from .modular_batch import integer
    from .polynomial import saved_polynomial_input
    space, inputs, order = _polynomial_inputs((polynomial, left, right), order, variables, QQ)
    f, g, h = map(str, inputs)
    request = {"operation": "hensel-factors", "compute": compute,
               "ring": {"variables": list(space.names), "order": order},
               "operands": {"polynomial": f, "factors": [g,h], "modulus": integer(prime)}}
    with saved_polynomial_input():
        return _typed(dispatch(request), space)


def cancel_fraction(numerator, denominator, *, order=None, variables=None, compute="auto"):
    """Return the coprime numerator and monic denominator of a rational function.

    >>> x, y = coordinates("x", "y")
    >>> C = cancel_fraction(x^2-y^2, 2*x+2*y)
    >>> C.numerator, C.denominator  # (1/2*x-1/2*y, 1)

    Docs: docs/tutorial/polynomials-and-ideals.md#cancel-a-rational-function
    """
    return _calculate_polynomials("cancel-fraction", order, variables, compute,
                                  polynomial=numerator, other_polynomial=denominator)


def polynomial_division(dividend, divisor, *, order=None, variables=None, compute="auto"):
    """Return the quotient and remainder of polynomial division by one nonzero divisor.

    >>> x, y = coordinates("x", "y")
    >>> D = polynomial_division(x^2 + y, x - 1)
    >>> D.quotient, D.remainder  # (x+1, y+1)

    Docs: docs/tutorial/polynomials-and-ideals.md#divide-polynomials-and-find-bezout-coefficients
    """
    return _calculate_polynomials("polynomial-division", order, variables, compute,
                                  polynomial=dividend, other_polynomial=divisor)


def extended_gcd(left, right, *, order=None, variables=None, compute="auto"):
    """Return the monic GCD and Bézout coefficients for two rational polynomials in one variable.

    >>> x = coordinates("x")
    >>> E = extended_gcd(x^2 - 1, x^2 - x)
    >>> E.left_coefficient*(x^2-1) + E.right_coefficient*(x^2-x) == E.gcd  # True

    Docs: docs/tutorial/polynomials-and-ideals.md#divide-polynomials-and-find-bezout-coefficients
    """
    return _calculate_polynomials("extended-gcd", order, variables, compute,
                                  polynomial=left, other_polynomial=right)


def resultant(left, right, variable, *, order=None, variables=None, compute="auto"):
    """Resultant with respect to one coordinate, in the ring of the surviving coordinates."""
    return _calculate_polynomials("resultant", order, variables, compute, polynomial=left, other_polynomial=right,
                                  eliminate_variable=variable)


def factor(polynomial, *, order=None, variables=None, compute="auto"):
    """Rational unit and monic irreducible factors in the polynomial's coordinate space."""
    return _calculate_polynomials("factor", order, variables, compute, polynomial=polynomial)


def polynomial_arithmetic(operation, polynomial, other=None, *, exponent=None, variable=None, images=None,
                          order=None, variables=None, compute="auto"):
    """Return the exact polynomial result of an arithmetic operation in the input ring.

    >>> x, y = coordinates("x", "y", coeffs=QQ)
    >>> p = polynomial_arithmetic("substitute", x^2+y, images=[y, x], compute="gpu")
    >>> p == y^2+x  # True

    Docs: docs/tutorial/polynomials-and-ideals.md#choose-a-backend-for-polynomial-arithmetic
    """
    from .algebra import POLYNOMIAL_ACTION_OPERANDS, dispatch
    from .polynomial import saved_polynomial_input
    if not isinstance(operation, str) or operation not in POLYNOMIAL_ACTION_OPERANDS:
        raise ValueError("Choose a polynomial operation from " + ", ".join(POLYNOMIAL_ACTION_OPERANDS) + ".")
    provided = {"other_polynomial": other, "exponent": exponent, "variable": variable, "images": images}
    if {name for name, value in provided.items() if value is not None} != set(POLYNOMIAL_ACTION_OPERANDS[operation]):
        raise ValueError(f"The {operation} operation requires " + ", ".join(
            "other" if name == "other_polynomial" else name for name in POLYNOMIAL_ACTION_OPERANDS[operation]) + ".")
    if images is not None and not isinstance(images, (list, tuple)):
        raise TypeError("Supply the ordered substitution images as a list or tuple.")
    arguments = [polynomial]
    if other is not None:
        arguments.append(other)
    if images is not None:
        arguments.extend(images)
    default_space = variable.parent if isinstance(variable, Polynomial) else QQ
    space, values, order = _polynomial_inputs(arguments, order, variables, default_space, marked=True)
    operands = {"action": operation, "polynomial": str(values[0])}
    if other is not None:
        operands["other_polynomial"] = str(values[1])
    if images is not None:
        operands["images"] = [str(image) for image in values[1:]]
    if exponent is not None:
        operands["exponent"] = integer_text(exponent) if type(exponent) is int else exponent
    if variable is not None:
        if isinstance(variable, Polynomial):
            coordinate = _polynomial(variable, space)._value
            if not coordinate.is_Symbol:
                raise ValueError("Choose a declared coordinate for differentiation.")
            variable = coordinate.name
        operands["variable"] = variable
    field = "QQ"
    if space.coeffs is not QQ:
        field = {"generator": space.coeffs.parameter.name, "embedding": space.coeffs.embedding,
                 "minimal_polynomial": str(space.coeffs.minimal_polynomial)}
    request = {"operation": "polynomial-arithmetic", "compute": compute, "operands": operands,
               "ring": {"field": field, "variables": list(space.names), "order": order}}
    # All input rows came from live values in the checked parent. Warm sessions reuse compiled kernels.
    with saved_polynomial_input():
        return _typed(dispatch(request), space)


def squarefree_factor(polynomial, *, order=None, variables=None, compute="auto"):
    """Return the rational unit and monic square-free factors grouped by multiplicity.

    >>> x = coordinates("x")
    >>> F = squarefree_factor((x-1)^2*(x+1)^2)
    >>> F.factors[0].polynomial, F.factors[0].multiplicity  # (x^2-1, 2)

    Docs: docs/tutorial/polynomials-and-ideals.md#group-square-free-factors
    """
    return _calculate_polynomials("squarefree-factor", order, variables, compute, polynomial=polynomial)


def absolute_factor(polynomial, *, order=None, variables=None, compute="auto"):
    """Return the unit and monic absolutely irreducible factors in a common exact coefficient field.

    >>> x, y = coordinates("x", "y", coeffs=QQ)
    >>> F = absolute_factor(x^2 + y^2)
    >>> len(F.factors)  # 2
    >>> F.factors[0].polynomial * F.factors[1].polynomial == F.inclusion(x^2 + y^2)  # True

    Docs: docs/tutorial/polynomials-and-ideals.md#factor-over-the-algebraic-closure
    """
    return _calculate_polynomials("absolute-factor", order, variables, compute, polynomial=polynomial)


def local_jacobian_algebra(polynomial, *, point=None, order=None, variables=None, compute="auto"):
    return _calculate_polynomials("local-jacobian-algebra", order, variables, compute, polynomial=polynomial, point=point)


def milnor_number(polynomial, *, point=None, order=None, variables=None, compute="auto"):
    return _calculate_polynomials("milnor-number", order, variables, compute, polynomial=polynomial, point=point)


def _map_germ_inputs(components, order, variables):
    """Read a map germ given by a ring map or by its components in target order.

    A ring map phi: QQ[y1, ..., ym] -> QQ[x1, ..., xn] is the pullback of the germ
    whose components are the images of y1, ..., ym. A list of m polynomials stands
    for that map from QQ[y1, ..., ym] to their parent, and declares no ring.
    """
    from .session_localization import _LocalValue
    from .session_maps import RingHomomorphism
    from .session_quotient import QuotientRing
    given = _unpack(components)
    # Fractions, maps and coordinates of a localized ring are not polynomial data
    # at the origin, and finite fields have their own arithmetic. Name the reason
    # here, before the general polynomial reader sees them.
    if any(isinstance(f, _LocalValue) for f in given) or isinstance(getattr(variables, "parent", None), _LocalValue):
        raise TypeError("A map germ takes polynomial components at the origin of a polynomial ring over QQ. "
                        "Elements, maps and coordinates of a localized ring are not supported.")
    if not any(isinstance(f, RingHomomorphism) for f in given):
        for f in given:
            if isinstance(f, Polynomial) and f.coeffs.characteristic:
                raise ValueError(f"Map germs are computed over QQ. These components have coefficients in {f.coeffs}.")
        return _polynomial_inputs(given, order, variables, QQ)
    if len(given) != 1:
        raise TypeError("Pass one ring map, or the components of the map germ as polynomials.")
    phi, = given
    if variables is not None:
        raise ValueError("A ring map already determines the source ring. Omit variables.")
    for ring, role in ((phi.domain, "domain"), (phi.codomain, "codomain")):
        if isinstance(ring, QuotientRing) or ring.has_relations:
            raise ValueError(f"The {role} of the ring map must be a polynomial ring over QQ. "
                             "Map germs on a quotient ring are not supported.")
        if ring.coeffs is not QQ:
            raise ValueError(f"The {role} of the ring map must be a polynomial ring over QQ. "
                             f"Map germs are computed over QQ, and this ring has coefficients in {ring.coeffs}.")
    return _polynomial_inputs(phi.images, order, None, ring=phi.codomain)


def ae_codimension(*components, order=None, variables=None, compute="auto"):
    """Compute the extended left-right codimension of a map germ at the origin.

    Pass a ring map phi = hom(R, S, images=...) between polynomial rings over
    QQ: the germ has source coordinates those of S and components the images
    of the coordinates of R. Alternatively pass m components in target order,
    as separate arguments or as one list. They stand for the map from
    QQ[y1, ..., ym] to their parent ring, and must belong to one source
    coordinate space over QQ. All components must vanish at the origin. The
    result measures deformations modulo infinitesimal changes of source and
    target coordinates, including constant vector fields.

    When r.finite is True, r.value is the exact codimension. False certifies
    infinity. None means the calculation was inconclusive. In that case,
    r.lower_bound and r.reason give the partial result. For a weighted
    calculation, r.last_weight gives the last weight checked.

    >>> t = coordinates("t", coeffs=QQ)
    >>> r = ae_codimension(t^2, t^3)
    >>> print(r.finite, r.value)  # True 1

    Docs: docs/tutorial/local-algebra.md#compare-the-cusp-and-its-parametrization
    """
    space, values, order = _map_germ_inputs(components, order, variables)
    request = {"operation": "ae-codimension", "ring": {"field": "QQ", "variables": list(space.names), "order": order},
               "operands": {"components": [str(f) for f in values]}, "compute": compute}
    # The source literals have already been parsed. Their exact products can
    # have more decimal digits than the caller permits in a new input literal.
    return _typed(_evaluate(request, typed_map=True), space)


def ae_codimension_tm_filt(*components, order=None, variables=None, compute="auto"):
    """Return the extended left-right codimension of a map germ at the origin by the ThomMather Filt method.

    This is the method AeCodimFixedXFilt of ThomMather.lib (regular source)
    on Atlas's native jet linear algebra: the dimension c(D) of
    theta(f)/(TA_e f + m^D theta(f)) for increasing D, certified when the
    largest degree of the quotient basis is below D - l, where m^l theta(f)
    lies in TK_e f. r.status is "finite", "infinite" (proved, TM code -1)
    or "no_answer" (a size guard stopped it, TM code -2); r.jet_degree is
    the level D of the certificate and r.passes lists every level tried.

    Accepts a ring map or components, as ae_codimension does.

    >>> t = coordinates("t", coeffs=QQ)
    >>> r = ae_codimension_tm_filt(t^2, t^3)
    >>> print(r.finite, r.value, r.status, r.jet_degree)  # True 1 finite 4

    Docs: docs/tutorial/local-algebra.md#compare-with-the-thommather-filt-method
    """
    space, values, order = _map_germ_inputs(components, order, variables)
    request = {"operation": "ae-codimension-tm-filt",
               "ring": {"field": "QQ", "variables": list(space.names), "order": order},
               "operands": {"components": [str(f) for f in values]}, "compute": compute}
    return _typed(_evaluate(request, typed_map=True), space)


def ae_normal_tm_filt(*components, order=None, variables=None, compute="auto"):
    """Return a monomial basis of the normal space theta(f)/TA_e f of a map germ at the origin by the ThomMather Filt method.

    This is the method AeNormalFixedXFilt of ThomMather.lib (regular source).
    r.basis is a tuple of vectors of theta(f), each with one monomial x^b in
    one component and zeros elsewhere. Their classes are a basis of the
    normal space, so len(r.basis) equals r.value, the extended left-right
    codimension. The vectors are the monomial vectors outside the leading
    positions of TA_e f in the jet space of the certificate, lowest degree
    first. r.basis is None when r.status is "infinite" or "no_answer". The
    other fields are those of ae_codimension_tm_filt, which runs the same
    native calculation.

    Accepts a ring map or components, as ae_codimension does.

    >>> x, y = coordinates("x", "y", coeffs=QQ)
    >>> r = ae_normal_tm_filt(x, y^2, y^3+x^2*y)
    >>> print(r.value, r.basis)  # 1 ((0, 0, y),)

    Docs: docs/tutorial/local-algebra.md#a-basis-of-the-normal-space
    """
    return ae_codimension_tm_filt(*components, order=order, variables=variables, compute=compute)


def pushforward_presentation(*components, target=None, order=None, variables=None, compute="auto"):
    """Present the source ring of a finite polynomial map as a module over the target ring.

    Pass a ring map phi = hom(R, S, images=...) between polynomial rings over
    QQ, or the components of the map in target order. S becomes an R-module
    through phi. r.generators are elements of S that generate it over R, and
    r.matrix has one row per generator and one column per relation among
    them, with entries in R. r.fitting_ideals lists the Fitting ideals F_0,
    F_1, ... of this module as ideals of R. F_0 defines the image of the map
    and F_1 its double points, with their Fitting structures.

    With components and no ring map, the target ring is target= when given,
    and otherwise a new polynomial ring QQ[T1, ..., Tp].

    The presentation holds over the whole polynomial ring R, not only at the
    origin. r.finite is False, with r.reason, when S is not a finitely
    generated R-module. A germ that is finite at the origin can fail this.

    >>> S = ring("x", "y")
    >>> R = ring("X", "Y", "Z")
    >>> phi = hom(R, S, images=(x, y^2, y^3+x^2*y))
    >>> r = pushforward_presentation(phi)
    >>> print(r.generators, r.fitting_ideals[0].generators)  # (1, y) (X^4*Y+2*X^2*Y^2+Y^3-Z^2,)

    Docs: docs/tutorial/local-algebra.md#present-a-finite-map-and-compute-its-fitting-ideals
    """
    from .session_maps import RingHomomorphism
    given = _unpack(components)
    phi = given[0] if len(given) == 1 and isinstance(given[0], RingHomomorphism) else None
    space, values, order = _map_germ_inputs(components, order, variables)
    if phi is not None:
        if target is not None:
            raise ValueError("A ring map already determines the target ring. Omit target.")
        target = phi.domain
    request = {"operation": "pushforward-presentation",
               "ring": {"field": "QQ", "variables": list(space.names), "order": order},
               "operands": {"components": [str(f) for f in values]}, "compute": compute}
    record = _evaluate(request, typed_map=True)
    if target is None:
        target = _CoordinateSpace.named(record["result"]["target_variables"])
    elif (not isinstance(target, _CoordinateSpace) or target.has_relations or target.coeffs is not QQ
          or len(target.names) != len(values)):
        raise ValueError("The target must be a polynomial ring over QQ with one coordinate for each component.")
    return _PushforwardPresentation(space, order, record, target)


def fitting_ideal(*components, index=0, target=None, order=None, variables=None, compute="auto"):
    """Return a Fitting ideal of the source ring of a finite polynomial map as a module over the target ring.

    The arguments are those of pushforward_presentation. index=0 gives F_0,
    whose zero set is the image of the map. index=1 gives F_1, whose zero set
    is the set of points with at least two preimages counted with
    multiplicity. The result is an ideal of the target ring.

    >>> S = ring("t")
    >>> R = ring("X", "Y")
    >>> I = fitting_ideal(hom(R, S, images=(t^2, t^3)))
    >>> print(I.generators)  # (X^3-Y^2,)

    Docs: docs/tutorial/local-algebra.md#present-a-finite-map-and-compute-its-fitting-ideals
    """
    if type(index) is not int or index < 0:
        raise ValueError("The index of a Fitting ideal is a nonnegative integer.")
    presentation = pushforward_presentation(*components, target=target, order=order, variables=variables, compute=compute)
    if not presentation.finite:
        raise ValueError(presentation.reason)
    ideals = presentation.fitting_ideals
    if index >= len(ideals):
        if ideals and ideals[-1] is not None and len(ideals) <= len(presentation.matrix):
            raise ValueError(f"Atlas computes the Fitting ideals up to F_{len(ideals) - 1} here.")
        return ideal(polynomial("1", ring=presentation.target), ring=presentation.target)
    if ideals[index] is None:
        raise ValueError(f"F_{index} needs too many minors of the presentation matrix.")
    return ideals[index]


def ae_codimension_tm_alg(*components, order=None, variables=None, compute="auto"):
    """Return the extended left-right codimension of a map germ at the origin by the ThomMather AeAlg method.

    This is AeAlgCodim of AeAlg.lib (target filtration, budget K <= 40,
    modular guidance) on Atlas's native linear algebra: O_n described over
    the target through n finite components by multiplication matrices
    modulo m^K, improved from one data degree K to the next, and TA_e f
    represented in that description. The value is certified at K when
    m^(K-1) theta(f) lies in TA_e f + m^K theta(f). r.status is "finite"
    or "no_answer" (TM code -2: not certified within the budget, f not
    finite, or a size guard; AeAlg never proves infinity); r.data_degree
    is the certified K, r.phases_ms the milliseconds of setup, improve,
    tangent, certificate and modular run, r.steps every K tried.

    Accepts a ring map or components, as ae_codimension does.

    >>> x, y = coordinates("x", "y", coeffs=QQ)
    >>> r = ae_codimension_tm_alg(x, y^2, y^3+x^2*y)
    >>> print(r.finite, r.value, r.status, r.data_degree)  # True 1 finite 2

    Docs: docs/tutorial/local-algebra.md#compare-with-the-thommather-aealg-method
    """
    space, values, order = _map_germ_inputs(components, order, variables)
    request = {"operation": "ae-codimension-tm-alg",
               "ring": {"field": "QQ", "variables": list(space.names), "order": order},
               "operands": {"components": [str(f) for f in values]}, "compute": compute}
    return _typed(_evaluate(request, typed_map=True), space)


def ae_codimension_tm_global(*components, order=None, variables=None, compute="auto"):
    """Return the extended left-right codimension of a map germ at the origin by the ThomMather Global method.

    This is AeCodimFixedXGlobal of ThomMather.lib (regular source): the
    relations E of the vectors kb e_j over the target ring, kb a monomial
    basis of O_n/(f + C), by elimination of the source variables with
    global orderings, then the length at 0 of k[y]^pl/(E + <e_j>).
    r.exact is True when f is quasi-homogeneous or AeSigmaFinite(f) = 1,1
    (r.hypotheses); then the value is the A_e-codimension and "infinite"
    is proved. Otherwise a finite value is only an upper bound
    (r.tm_code = -2, as AeCodimFixedXGlobal answers). r.status is
    "finite", "infinite" or "no_answer"; r.phases_ms gives the
    milliseconds of each phase.

    Accepts a ring map or components, as ae_codimension does.

    >>> x, y = coordinates("x", "y", coeffs=QQ)
    >>> r = ae_codimension_tm_global(x, y^2, y^3+x^2*y)
    >>> print(r.finite, r.value, r.status, r.exact)  # True 1 finite True

    Docs: docs/tutorial/local-algebra.md#compare-with-the-thommather-global-method
    """
    space, values, order = _map_germ_inputs(components, order, variables)
    request = {"operation": "ae-codimension-tm-global",
               "ring": {"field": "QQ", "variables": list(space.names), "order": order},
               "operands": {"components": [str(f) for f in values]}, "compute": compute}
    return _typed(_evaluate(request, typed_map=True), space)


def ae_codimension_tm_init(*components, order=None, variables=None, compute="auto"):
    """Return the extended left-right codimension of a map germ at the origin through a quasi-homogeneous initial part.

    For positive source weights w let f0 be the lowest weighted part of f.
    Atlas certifies codim f0 and the weight Q0 beyond which the normal
    space of f0 vanishes; then every vector of filtration above Q0 lies in
    TA_e f, so codim f = C - rank_QQ(A) for the finite generator matrix A
    truncated at Q0. r.status is "exact", "upper_bound" (f is A-finite and
    r.upper_bound bounds the codimension, r.value is None),
    "quasi_homogeneous" (Atlas's own answer) or "not_applicable".
    r.weights, r.initial_codimension, r.last_weight (Q0), r.columns (C)
    and r.form ("vector" or "scalar") describe the calculation.

    Accepts a ring map or components, as ae_codimension does.

    >>> x, y = coordinates("x", "y", coeffs=QQ)
    >>> r = ae_codimension_tm_init(x, y^4, x*y+y^6+y^7)
    >>> print(r.finite, r.value, r.status, r.weights)  # True 6 exact [5, 1]

    Docs: docs/tutorial/local-algebra.md#compare-with-the-initial-part-method
    """
    space, values, order = _map_germ_inputs(components, order, variables)
    request = {"operation": "ae-codimension-tm-init",
               "ring": {"field": "QQ", "variables": list(space.names), "order": order},
               "operands": {"components": [str(f) for f in values]}, "compute": compute}
    return _typed(_evaluate(request, typed_map=True), space)


def tjurina_number(polynomial, *, point=None, order=None, variables=None, compute="auto"):
    return _calculate_polynomials("tjurina-number", order, variables, compute, polynomial=polynomial, point=point)


def eliminate(ideal, *variables, compute="auto"):
    _require_ideal(ideal)
    names = [_elimination_name(v, ideal._space) for v in _unpack(variables)]
    return _calculate("eliminate", ideal, compute, variables=names)


def intersection(ideal, other_ideal, *, compute="auto"):
    return _calculate("intersection", ideal, compute, other_ideal=other_ideal)


def _binary_ideals(operation, left, right, compute, *, infix=False):
    if not (isinstance(left, Ideal) and isinstance(right, Ideal)):
        if infix:
            name = "addition" if operation == "ideal-sum" else "multiplication"
            raise TypeError(f"Ideal {name} requires two ideals in the same parent ring.")
        raise TypeError("Pass an ideal or a Gröbner basis.")
    if left._space is not right._space:
        raise ValueError("These ideals belong to different parent rings (different coordinate spaces). "
                         "Map their generators into the same ring first.")
    if compute in ("auto", "cpu") and current_replay_scope() is None:
        started = perf_counter_ns()
        a, b = left._native_ideal, right._native_ideal
        if a is not None and b is not None:
            result = a.sum(b) if operation == "ideal-sum" else a.product(b)
            if result is not None:
                return _NativeIdealResult(left._space, left.order, result, operation, a, b, compute,
                                         perf_counter_ns() - started)
    return _calculate(operation, left, compute, other_ideal=right)


def ideal_sum(left, right, *, compute="auto"):
    """Return the ideal generated by both sets of generators, using the left ideal's monomial order.

    >>> x, y = coordinates("x", "y")
    >>> I, J = ideal(x^2, y), ideal(x, y^2)
    >>> S = ideal_sum(I, J)
    >>> membership(x, S).value  # True

    Docs: docs/tutorial/polynomials-and-ideals.md#add-multiply-and-raise-ideals-to-powers
    """
    return _binary_ideals("ideal-sum", left, right, compute)


def ideal_product(left, right, *, compute="auto"):
    """Return the ideal generated by all pairwise products, using the left ideal's monomial order.

    >>> x, y = coordinates("x", "y")
    >>> I, J = ideal(x^2, y), ideal(x, y^2)
    >>> P = ideal_product(I, J)
    >>> membership(x*y, P).value  # True

    Docs: docs/tutorial/polynomials-and-ideals.md#add-multiply-and-raise-ideals-to-powers
    """
    return _binary_ideals("ideal-product", left, right, compute)


def quotient(ideal, other_ideal, *, compute="auto"):
    return _calculate("quotient", ideal, compute, other_ideal=other_ideal)


def saturation(ideal, polynomial, *, compute="auto"):
    return _calculate("saturation", ideal, compute, polynomial=polynomial)


def ideal_power(ideal, n, *, compute="auto"):
    """Return the ordinary n-th power of this ideal in its parent ring."""
    if isinstance(n, Fraction) and n.denominator == 1:
        n = n.numerator
    if type(n) is not int and not isinstance(n, str):
        raise TypeError("The exponent must be a nonnegative integer or an unsigned decimal string.")
    if type(n) is int and 0 <= n <= 4 and compute in ("auto", "cpu") and current_replay_scope() is None:
        started = perf_counter_ns()
        source = _require_ideal(ideal, allow_quotient=True)._native_ideal
        if source is not None:
            result = source.power(n, ideal.order == "lex")
            if result is not None:
                return _NativeIdealResult(ideal._space, ideal.order, result, "ideal-power", source, n, compute,
                                         perf_counter_ns() - started)
    return _calculate("ideal-power", ideal, compute, exponent=n)


def symbolic_power(ideal, n, *, compute="auto"):
    """Return the n-th symbolic power of a prime or radical ideal over QQ."""
    return _calculate("symbolic-power", ideal, compute, exponent=n)


def radical(ideal, *, compute="auto"):
    """The radical ideal in the input polynomial ring over QQ."""
    return _calculate("radical", ideal, compute)


def primary_decomposition(ideal, *, compute="auto"):
    """Return the primary ideals and their associated primes in the input ring over QQ."""
    return _calculate("primary-decomposition", ideal, compute)


def localize(ideal, prime=None, *, numerator=None, denominator=None, compute="auto"):
    """Localize at a prime, optionally extending an ideal and testing a fraction."""
    if isinstance(ideal,_CoordinateSpace):
        from .session_localization import localized_ring
        if not isinstance(prime,(Ideal,PresentedIdeal)) or prime.parent is not ideal:
            raise ValueError("Supply a prime ideal in this polynomial ring.")
        result=localized_ring(prime)
        if numerator is not None or denominator is not None:
            return result.fraction(0 if numerator is None else numerator,1 if denominator is None else denominator)
        return result
    if prime is None:
        prime = _require_ideal(ideal)
        ideal = Ideal(prime._space, (), prime.order)
    operands = {key: value for key, value in (("numerator", numerator), ("denominator", denominator))
                if value is not None}
    return _calculate("localization", ideal, compute, prime=prime, **operands)


def normalization(ideal, *, compute="auto"):
    """Present the normalization of the reduced QQ quotient, with its component maps."""
    return _calculate("normalization", ideal, compute)


def dimension(ideal, *, compute="auto"):
    return _calculate("dimension", ideal, compute)


def quotient_basis(ideal, *, compute="auto"):
    return _calculate("quotient-basis", ideal, compute)


def multiplicity(ideal, *, compute="auto"):
    """Total dimension over QQ of a finite-colength quotient by a global ideal."""
    return _calculate("multiplicity", ideal, compute)


def hilbert_series(ideal, *, compute="auto"):
    """Hilbert series of a quotient by a homogeneous ideal with the standard grading."""
    return _calculate("hilbert-series", ideal, compute)


def local_quotient_basis(ideal, *, point=None, compute="auto"):
    return _calculate("local-quotient-basis", ideal, compute, point=point)


_DEFAULT_DEGREES = object()


def hilbert_samuel_function(ideal, *, degrees=_DEFAULT_DEGREES, point=None, compute="auto"):
    operands = {}
    if degrees is not _DEFAULT_DEGREES:
        if not isinstance(degrees, (list, tuple)):
            raise TypeError("Pass degrees as a list or tuple of nonnegative integers.")
        operands["degrees"] = list(degrees)
    return _calculate("hilbert-samuel-function", ideal, compute, point=point, **operands)


def hilbert_samuel_multiplicity(ideal, *, point=None, compute="auto"):
    return _calculate("hilbert-samuel-multiplicity", ideal, compute, point=point)


def tangent_cone(ideal, *, point=None, compute="auto"):
    """Homogeneous tangent equations in a new ring of displacements at the point."""
    return _calculate("tangent-cone", ideal, compute, point=point)


def tangent_cone_hilbert_series(ideal, *, point=None, compute="auto"):
    """Graded Hilbert series at the chosen point, or at the vertex of a saved cone."""
    return _calculate("tangent-cone-hilbert-series", ideal, compute, point=point)


def zariski_tangent_space(ideal, *, point=None, compute="auto"):
    """Tangent equations in fresh displacement coordinates and a basis of rational directions."""
    return _calculate("zariski-tangent-space", ideal, compute, point=point)


def embedding_dimension(ideal, *, point=None, compute="auto"):
    """Dimension of the Zariski tangent space at the chosen point."""
    return _calculate("embedding-dimension", ideal, compute, point=point)


def local_dimension(ideal, *, point=None, compute="auto"):
    """Krull dimension of the local ring at a rational point of the scheme."""
    return _calculate("local-dimension", ideal, compute, point=point)


def local_smoothness(ideal, *, point=None, compute="auto"):
    """Return whether the scheme is smooth at the point, with its local and embedding dimensions."""
    return _calculate("local-smoothness", ideal, compute, point=point)


def algebra_bindings():
    return {"polynomial": polynomial, "ideal": ideal, "standardize": standardize, "groebner": groebner, "gcd": gcd, "factor": factor,
            "hensel_factors": hensel_factors, "cancel_fraction": cancel_fraction, "squarefree_factor": squarefree_factor, "absolute_factor": absolute_factor, "polynomial_division": polynomial_division, "extended_gcd": extended_gcd,
            "resultant": resultant,
            "normal_form": normal_form, "membership": membership,
            "local_standard_basis": local_standard_basis, "local_normal_form": local_normal_form,
            "eliminate": eliminate, "intersection": intersection, "quotient": quotient,
            "saturation": saturation, "saturate": saturation, "radical": radical, "dimension": dimension,
            "ideal_sum": ideal_sum, "ideal_product": ideal_product, "ideal_power": ideal_power,
            "symbolic_power": symbolic_power,
            "primary_decomposition": primary_decomposition, "normalization": normalization,
            "localize": localize, "localization": localize,
            "quotient_basis": quotient_basis, "local_quotient_basis": local_quotient_basis,
            "multiplicity": multiplicity, "hilbert_series": hilbert_series,
            "hilbert_samuel_function": hilbert_samuel_function,
            "hilbert_samuel_multiplicity": hilbert_samuel_multiplicity,
            "tangent_cone": tangent_cone, "tangent_cone_hilbert_series": tangent_cone_hilbert_series,
            "zariski_tangent_space": zariski_tangent_space, "embedding_dimension": embedding_dimension,
            "local_dimension": local_dimension, "local_smoothness": local_smoothness,
            "local_jacobian_algebra": local_jacobian_algebra, "milnor_number": milnor_number,
            "ae_codimension": ae_codimension, "ae_codimension_tm_filt": ae_codimension_tm_filt,
            "ae_normal_tm_filt": ae_normal_tm_filt,
            "pushforward_presentation": pushforward_presentation, "fitting_ideal": fitting_ideal,
            "ae_codimension_tm_alg": ae_codimension_tm_alg, "ae_codimension_tm_global": ae_codimension_tm_global,
            "ae_codimension_tm_init": ae_codimension_tm_init,
            "tjurina_number": tjurina_number, "algebra_request": algebra_request}
