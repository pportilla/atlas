"""Graded Jacobian rings of projective hypersurfaces and classes of complete intersection cycles.

Every mathematical decision runs in native/jacobian_ring.cpp: derivatives,
smoothness, graded bases, normal forms, multiplication maps, ranks and kernels
with their certificates, cycle classes, intersection numbers and certificate
checks. This module validates inputs, keeps the live parent ring of each
polynomial, moves polynomials to and from the native rows, and presents the
results. Conventions and scope: native/cohomology-algorithms.md.
"""
import ctypes
from contextlib import contextmanager
from copy import deepcopy
from fractions import Fraction
from functools import cache, cached_property
import json
from time import perf_counter_ns
from typing import NamedTuple

from .native_library import _kernel
from .polynomial import (InputError, LimitError, UnsupportedComputation, format_poly, integer_from_decimal, kernel_fraction,
                         parse_expression, sparse_row)
from .session_algebra import Ideal, _Result, _polynomial
from .session_polynomial import QQ, Polynomial, _CoordinateSpace

CONVENTION = "villaflor-ci-v1"
OPERATION = "jacobian-ring"
# The version of the saved request format; replay rejects any other.
SCHEMA = 1
_LISTING_LIMIT = 100000


@cache
def _library():
    library = _kernel()
    if library is None or not hasattr(library, "atlas_jacobian_open"):
        raise RuntimeError("Build the Atlas computational kernel with make to use Jacobian rings.")
    pointer, text = ctypes.c_void_p, ctypes.c_char_p
    for name, result, args in (("atlas_jacobian_open", pointer, (text,)),
                               ("atlas_jacobian_call", text, (pointer, text)),
                               ("atlas_jacobian_close", None, (pointer,)),
                               ("atlas_jacobian_error", text, ()),
                               ("atlas_jacobian_experiment", text, (text,)),
                               ("atlas_jacobian_verify", text, (text,))):
        function = getattr(library, name)
        function.restype, function.argtypes = result, args
    return library


def _raise(error):
    code, message = error["code"], error["message"]
    if code == "invalid_input":
        raise InputError(message)
    if code == "unsupported":
        raise UnsupportedComputation(message)
    if code == "resource_exhausted":
        raise LimitError(message)
    raise RuntimeError(message)


def _reply(text):
    reply = json.loads(text)
    if "error" in reply:
        _raise(reply["error"])
    return reply["result"]


def _encode(request):
    return json.dumps(request, separators=(",", ":")).encode("ascii")


class _Context:
    """A prepared native context. The native side serializes the calls on one context.

    Every call runs in a device scope of the ring's compute policy, so its
    modular ranks, echelon forms and determinants can use the device layer.
    """

    __slots__ = ("_handle", "_library", "compute", "stages", "reasons")

    def __init__(self, request, compute="cpu"):
        library = _library()
        self._library, self.compute, self.stages, self.reasons = library, compute, [], []
        with self._scope():
            handle = library.atlas_jacobian_open(_encode(request))
        if not handle:
            _raise(json.loads(library.atlas_jacobian_error())["error"])
        self._handle = handle

    @contextmanager
    def _scope(self):
        from .native_library import replay_scope
        with replay_scope(self.compute) as scope:
            yield
            report = scope.report() or {}
        self.stages = report.get("device_stages", [])
        self.reasons = report.get("fallback_reasons", [])

    def __call__(self, **request):
        with self._scope():
            text = self._library.atlas_jacobian_call(self._handle, _encode(request))
        return _reply(text)

    def __del__(self):
        handle = getattr(self, "_handle", None)
        if handle:
            self._library.atlas_jacobian_close(handle)

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self


def experiment(request):
    """Run a native experiment record {"variables", "polynomial", "steps", "seconds"?} in one call."""
    return _reply(_library().atlas_jacobian_experiment(_encode(request)))


def verify(certificate):
    return _reply(_library().atlas_jacobian_verify(_encode({"certificate": certificate})))


# ---------------------------------------------------------------------------
# Native rows, expression text and class specifications.

def _native():
    # Imported on use: native_polynomial calls the kernel while it loads, and
    # the session and the documentation build must import without a kernel.
    from . import native_polynomial
    return native_polynomial


def _row(polynomial, space):
    return _native().row(space.generators, polynomial._value)


def _from_row(row, space):
    return Polynomial(space, _native().from_row(space.generators, row))


def _text(row, names):
    return format_poly(sparse_row(row), names)


def _row_from_text(text, names):
    if not isinstance(text, str):
        raise InputError("Write each polynomial operand as an expression string.")
    return parse_expression(text, list(names), as_row=True)


def _spec(spec, convert):
    """Rewrite the polynomials of a class specification with convert."""
    if not isinstance(spec, dict):
        raise InputError("A class specification must be an object.")
    if "cycle" in spec:
        cycle = spec["cycle"]
        if not isinstance(cycle, dict) or set(cycle) != {"equations", "cofactors"}:
            raise InputError("A cycle specification gives its equations and cofactors.")
        return {"cycle": {key: [convert(f) for f in cycle[key]] for key in ("equations", "cofactors")}}
    if "combination" in spec:
        terms = spec["combination"]
        if not isinstance(terms, list):
            raise InputError("A combination lists [coefficient, class] pairs.")
        return {"combination": [[c, _spec(s, convert)] for c, s in terms]}
    return dict(spec)


def _fraction(text):
    return kernel_fraction(text)


def _dense(sparse, length):
    values = [Fraction(0) for _ in range(length)]
    for index, value in sparse:
        values[index] = _fraction(value)
    return tuple(values)


def _hodge(value):
    return None if value is None else tuple(value)


class _Timing(NamedTuple):
    elapsed_ns: int
    compute: str = "cpu"
    stages: tuple = ()
    reasons: tuple = ()


def _timed(call, **request):
    """One native call and its wall time. Timing is the only arithmetic in this module."""
    started = perf_counter_ns()
    data = call(**request)
    elapsed = perf_counter_ns() - started
    context = data if isinstance(data, _Context) else call
    if isinstance(context, _Context):
        elapsed = _Timing(elapsed, context.compute, tuple(context.stages), tuple(context.reasons))
    return data, elapsed


def _execution(timing, action):
    if not isinstance(timing, _Timing):
        timing = _Timing(timing)
    stages = [{"operation": f"jacobian_ring_{action}", "backend": "cpu", "elapsed_ns": timing.elapsed_ns},
              *timing.stages]
    devices = {f"{s['device'].get('name', 'GPU')} (triton, index {s['device'].get('index', 0)})"
               for s in timing.stages if s.get("device")}
    record = {"requested": timing.compute, "backend": "mixed" if devices else "cpu",
              "device": " and ".join([*sorted(devices), "CPU"]), "stages": stages,
              "fallback_reasons": list(timing.reasons), "elapsed_ms": round(timing.elapsed_ns / 1e6, 3)}
    if timing.compute == "gpu" and not devices:
        record["note"] = " ".join(timing.reasons) or "The ring's matrices were below the device's eligible size."
    return record


# ---------------------------------------------------------------------------
# Session values. Each one belongs to the polynomial ring of its hypersurface.

class _CohomologyValue(_Result):
    order = "grevlex"
    operation = OPERATION
    _fields = _Result._fields | {"jacobian_ring"}

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        # A value keeps its live parent and its native context.
        return self

    @property
    def _space(self):
        return self.jacobian_ring._space

    def _steps(self):
        """The steps of a request that reconstructs this value in a fresh session."""
        raise NotImplementedError

    def _result(self):
        raise NotImplementedError

    @cached_property
    def _record(self):
        from .algebra_replay import make_replay
        ring = self.jacobian_ring
        operands = {"polynomial": str(ring.equation), "steps": self._steps(), "schema": SCHEMA}
        request = {"operation": OPERATION, "ring": dict(ring.ring), "operands": operands,
                   "compute": ring._context.compute}
        result = dict(self._result(), ring=dict(ring.ring))
        return {"status": "ok", "operation": OPERATION, "result": result,
                "execution": _execution(*self._timing), "replay": make_replay(request, operands)}

    _timing = (0, "summary")


class HodgePiece(NamedTuple):
    degree: int
    type: tuple
    dimension: int

    def session_attribute(self, name):
        if name in self._fields:
            return getattr(self, name)
        raise AttributeError(f"A Hodge piece has no Atlas field {name!r}.")


class JacobianRing(_CohomologyValue):
    """The graded Jacobian ring QQ[x]/(dF/dx_0, ..., dF/dx_n) of a projective hypersurface F = 0."""
    _workspace_label = "jacobian ring"

    _fields = _CohomologyValue._fields | {
        "equation", "degree", "dimension", "smooth", "smoothness", "gradient", "jacobian_ideal",
        "hilbert_numerator", "socle_degree", "length", "hodge_pieces", "polarization", "groebner_basis",
        "piece", "element", "hessian_coefficient", "middle_degree"}

    def __init__(self, equation, *, seconds=None, compute="auto"):
        if compute not in ("cpu", "auto", "gpu"):
            raise ValueError("compute must be cpu, auto or gpu.")
        space = equation.parent
        if not isinstance(space, _CoordinateSpace) or space is QQ or space.coeffs is not QQ or space.has_relations:
            raise ValueError("A Jacobian ring needs a homogeneous polynomial over QQ in a polynomial ring.")
        request = {"variables": len(space.generators), "polynomial": _row(equation, space)}
        if seconds is not None:
            if isinstance(seconds, bool) or not isinstance(seconds, (int, float, Fraction)) or not seconds > 0:
                raise ValueError("seconds must be a positive number.")
            request["seconds"] = float(seconds)
        self._context, elapsed = _timed(_Context, request=request, compute=compute)
        self._summary = self._context(action="summary")
        self._timing = (elapsed, "prepare")
        self._ring_space = space
        self.equation = equation

    @property
    def jacobian_ring(self):
        return self

    @property
    def _space(self):
        return self._ring_space

    def _steps(self):
        return []

    def _result(self):
        summary = deepcopy(self._summary)
        names = self.variables
        summary["polynomial"] = _text(summary["polynomial"], names)
        summary["gradient"] = [_text(row, names) for row in summary["gradient"]]
        return dict(summary, type="jacobian-ring")

    @property
    def degree(self):
        return self._summary["degree"]

    @property
    def dimension(self):
        """The dimension n of the hypersurface X in projective space of dimension n + 1."""
        return self._summary["dimension"]

    @property
    def smooth(self):
        return self._summary["smooth"]

    @property
    def smoothness(self):
        return deepcopy(self._summary["smoothness"])

    @cached_property
    def gradient(self):
        return tuple(_from_row(row, self._space) for row in self._summary["gradient"])

    @cached_property
    def jacobian_ideal(self):
        return Ideal(self._space, self.gradient, "grevlex")

    @property
    def hilbert_numerator(self):
        return tuple(map(integer_from_decimal, self._summary["hilbert_numerator"]))

    @property
    def socle_degree(self):
        return self._summary.get("socle_degree")

    @property
    def length(self):
        length = self._summary.get("length")
        return None if length is None else integer_from_decimal(length)

    @property
    def middle_degree(self):
        """The degree (n/2 + 1)(d - 2) of the primitive classes of type (n/2, n/2), for even n."""
        return self._summary.get("middle_degree")

    @property
    def hodge_pieces(self):
        return tuple(HodgePiece(row["degree"], tuple(row["type"]), integer_from_decimal(row["dimension"]))
                     for row in self._summary.get("primitive_hodge_pieces", ()))

    @cached_property
    def groebner_basis(self):
        return tuple(_from_row(row, self._space) for row in self._context(action="basis"))

    @cached_property
    def hessian_coefficient(self):
        """c_H with det Hess(F) = c_H m modulo J for the socle monomial m of the basis."""
        return _fraction(self._context(action="hessian")["coefficient"])

    def piece(self, degree):
        """Return the graded piece of the given degree."""
        if type(degree) is not int:
            raise TypeError("A graded piece needs an integer degree.")
        return GradedPiece(self, self._context(action="piece", degree=degree))

    def element(self, polynomial, *, degree=None):
        """Return the class of a homogeneous polynomial of this ring in its graded piece."""
        if isinstance(polynomial, JacobianElement):
            if polynomial.jacobian_ring is not self:
                raise ValueError("This class belongs to another Jacobian ring.")
            return polynomial
        value = _polynomial(polynomial, self._space)
        request = {"action": "element", "polynomial": _row(value, self._space)}
        if degree is not None:
            if type(degree) is not int:
                raise TypeError("degree must be an integer.")
            request["degree"] = degree
        step = {"action": "element", "polynomial": str(value)}
        if degree is not None:
            step["degree"] = degree
        return JacobianElement._make(self, request, step)

    __call__ = element

    @cached_property
    def polarization(self):
        """The class theta^(n/2) of a linear section of codimension n/2."""
        return AlgebraicClass._make(self, {"polarization": True})

    def _require(self, value, kind):
        if not isinstance(value, kind):
            raise TypeError(f"Expected a {kind.__name__} of a Jacobian ring.")
        if value.jacobian_ring is not self:
            raise ValueError("These values belong to different Jacobian rings. Prepare one ring and build every "
                             "class and element from it.")
        return value

    def __repr__(self):
        kind = "smooth" if self.smooth else "singular"
        length = f", length {self.length}" if self.length is not None else ""
        return (f"Jacobian ring of the {kind} degree {self.degree} hypersurface {self.equation} = 0 "
                f"in {len(self.variables)} homogeneous coordinates{length}")


class GradedPiece(_CohomologyValue):
    _workspace_label = "graded piece"
    _fields = _CohomologyValue._fields | {"degree", "dimension", "hodge_type", "basis"}

    def __init__(self, ring, data):
        self.jacobian_ring = ring
        self._data = data

    @property
    def degree(self):
        return self._data["degree"]

    @property
    def dimension(self):
        return integer_from_decimal(self._data["dimension"])

    @property
    def hodge_type(self):
        return _hodge(self._data["hodge_type"])

    @cached_property
    def basis(self):
        """The standard monomials of this degree, in decreasing grevlex order."""
        rows = self.jacobian_ring._context(action="piece", degree=self.degree, basis=True, limit=_LISTING_LIMIT)["basis"]
        return tuple(_from_row(row, self._space) for row in rows)

    def _steps(self):
        return [{"action": "piece", "degree": self.degree}]

    def _result(self):
        return dict(self._data, type="graded-piece")

    def __repr__(self):
        kind = f" of type {self.hodge_type}" if self.hodge_type is not None else ""
        return f"degree {self.degree} piece of dimension {self.dimension}{kind}"


class JacobianElement(_CohomologyValue):
    _workspace_label = "Jacobian class"
    _fields = _CohomologyValue._fields | {"degree", "coordinates", "representative", "hodge_type",
                                          "socle_coefficient", "piece", "is_zero", "certificate"}

    def __init__(self, ring, data, step):
        self.jacobian_ring = ring
        self._data = data
        self._step = step

    @classmethod
    def _make(cls, ring, request, step):
        data, elapsed = _timed(ring._context, **request)
        value = cls(ring, data, step)
        value._timing = (elapsed, "element")
        return value

    @property
    def degree(self):
        return self._data["degree"]

    @cached_property
    def coordinates(self):
        """Coordinates in the standard monomial basis of the piece, in the order of piece(degree).basis."""
        return _dense(self._data["coordinates"], integer_from_decimal(self._data["dimension"]))

    @cached_property
    def representative(self):
        """The normal form: the unique combination of standard monomials in this class."""
        return _from_row(self._data["representative"], self._space)

    @property
    def hodge_type(self):
        return _hodge(self._data["hodge_type"])

    @property
    def is_zero(self):
        return self._data["zero"]

    @property
    def socle_coefficient(self):
        value = self._data.get("socle_coefficient")
        return None if value is None else _fraction(value)

    @property
    def certificate(self):
        return deepcopy(self._data.get("certificate"))

    def piece(self):
        return self.jacobian_ring.piece(self.degree)

    def _steps(self):
        return [deepcopy(self._step)]

    def _result(self):
        names = self.variables
        return dict(self._data, representative=_text(self._data["representative"], names), type="jacobian-element")

    @property
    def _row(self):
        return self._data["representative"]

    @property
    def _text(self):
        return _text(self._data["representative"], self.variables)

    def _combination(self, terms):
        """sum c_i P_i over (coefficient, element) pairs of this degree, formed natively."""
        ring = self.jacobian_ring
        request = {"action": "element", "combination": [[str(c), e._row] for c, e in terms], "degree": self.degree}
        step = {"action": "element", "combination": [[str(c), e._text] for c, e in terms], "degree": self.degree}
        return JacobianElement._make(ring, request, step)

    def _product(self, factors):
        ring = self.jacobian_ring
        request = {"action": "element", "factors": [e._row for e in factors],
                   "factor_degrees": [e.degree for e in factors]}
        step = {"action": "element", "factors": [e._text for e in factors],
                "factor_degrees": [e.degree for e in factors]}
        return JacobianElement._make(ring, request, step)

    def _other(self, other):
        if isinstance(other, JacobianElement):
            return self.jacobian_ring._require(other, JacobianElement)
        if isinstance(other, bool):
            return NotImplemented
        if type(other) is int or isinstance(other, Fraction):
            # Scalars are classes of degree zero.
            return self.jacobian_ring.element(other, degree=0)
        if isinstance(other, Polynomial):
            return self.jacobian_ring.element(other)
        return NotImplemented

    def _sum(self, other, sign):
        other = self._other(other)
        if other is NotImplemented:
            return NotImplemented
        if other.degree != self.degree:
            raise ValueError("Only classes of the same degree can be added in a graded piece.")
        return self._combination(((1, self), (sign, other)))

    def __add__(self, other):
        return self._sum(other, 1)

    __radd__ = __add__

    def __sub__(self, other):
        return self._sum(other, -1)

    def __rsub__(self, other):
        other = self._other(other)
        if other is NotImplemented:
            return NotImplemented
        return other._sum(self, -1)

    def __neg__(self):
        return self._combination(((-1, self),))

    def __mul__(self, other):
        if isinstance(other, bool):
            return NotImplemented
        if type(other) is int or isinstance(other, Fraction):
            return self._combination(((other, self),))
        other = self._other(other)
        if other is NotImplemented:
            return NotImplemented
        return self._product((self, other))

    __rmul__ = __mul__

    def __pow__(self, exponent):
        if type(exponent) is not int or exponent < 0:
            raise ValueError("Raise a class to a nonnegative integer power.")
        if exponent == 0:
            return self.jacobian_ring.element(1)
        return self._product(tuple(self for _ in range(exponent)))

    def __eq__(self, other):
        if (type(other) is int or isinstance(other, Fraction)) and other == 0:
            return self.is_zero
        other = self._other(other)
        if other is NotImplemented:
            return NotImplemented
        if other.degree != self.degree:
            return False
        return self._sum(other, -1).is_zero

    __hash__ = object.__hash__

    def __bool__(self):
        return not self.is_zero

    def __repr__(self):
        return f"[{self._text}] in degree {self.degree}"


class GradedOperator(_CohomologyValue):
    _workspace_label = "multiplication map"
    _fields = _CohomologyValue._fields | {"source_degree", "target_degree", "shape", "nonzeros", "multiplier",
                                          "source_type", "target_type", "rank", "nullity", "kernel", "matrix",
                                          "rank_certificate", "kernel_certificate", "evidence"}

    def __init__(self, ring, data, multiplier_text):
        self.jacobian_ring = ring
        self._data = data
        self._multiplier_text = multiplier_text

    @property
    def source_degree(self):
        return self._data["source_degree"]

    @property
    def target_degree(self):
        return self._data["target_degree"]

    @property
    def shape(self):
        return self._data["rows"], self._data["columns"]

    @property
    def nonzeros(self):
        return self._data["nonzeros"]

    @cached_property
    def multiplier(self):
        return _from_row(self._data["multiplier"], self._space)

    @property
    def source_type(self):
        return _hodge(self._data["source_type"])

    @property
    def target_type(self):
        return _hodge(self._data["target_type"])

    def _rank(self, **options):
        return self.jacobian_ring._context(action="operator_rank", operator=self._data["operator"], **options)

    @cached_property
    def _rank_data(self):
        return self._rank()

    @property
    def rank(self):
        """The rank over QQ, proved by a nonzero minor and a factorization A = A[:, J] B or the shape."""
        return self._rank_data["rank"]

    @property
    def nullity(self):
        return self._rank_data["nullity"]

    @property
    def evidence(self):
        return self._rank_data["evidence"]

    @cached_property
    def _kernel_data(self):
        return self._rank(kernel=True, certificate=True)

    @cached_property
    def kernel(self):
        """A basis of the kernel as classes of the source degree, with identity coordinates off the pivots."""
        ring = self.jacobian_ring
        values = []
        for row in self._kernel_data["kernel_representatives"]:
            values.append(ring.element(_from_row(row, self._space), degree=self.source_degree))
        return tuple(values)

    @property
    def kernel_certificate(self):
        return deepcopy(self._kernel_data["certificate"])

    @cached_property
    def rank_certificate(self):
        return self._rank(certificate=True)["certificate"]

    @cached_property
    def matrix(self):
        """The rows of the matrix in the standard monomial bases of the source and target pieces."""
        data = self.jacobian_ring._context(action="operator_matrix", operator=self._data["operator"])
        rows = [[Fraction(0) for _ in range(data["columns"])] for _ in range(data["rows"])]
        for j, column in enumerate(data["entries"]):
            for i, value in column:
                rows[i][j] = _fraction(value)
        return tuple(map(tuple, rows))

    def _steps(self):
        return [{"action": "multiplication", "polynomial": self._multiplier_text, "source_degree": self.source_degree}]

    def _result(self):
        data = dict(self._data, multiplier=_text(self._data["multiplier"], self.variables), type="graded-operator")
        data.pop("operator")
        return data

    def __repr__(self):
        rows, columns = self.shape
        return (f"multiplication by {_text(self._data['multiplier'], self.variables)} from degree "
                f"{self.source_degree} to degree {self.target_degree} ({rows} by {columns})")


class AlgebraicClass(_CohomologyValue):
    """The class in H^(2p)(X, QQ) of a rational combination of complete intersection cycles of dimension p."""
    _workspace_label = "algebraic class"

    _fields = _CohomologyValue._fields | {"kind", "degree", "ambient", "codimension", "determinant", "primitive",
                                          "equations", "cofactors", "hypotheses", "convention", "middle_degree",
                                          "hodge_type"}

    def __init__(self, ring, data):
        self.jacobian_ring = ring
        self._data = data

    @classmethod
    def _make(cls, ring, spec):
        data, elapsed = _timed(ring._context, action="class", spec=spec)
        value = cls(ring, data)
        value._timing = (elapsed, "class")
        return value

    @property
    def _id(self):
        return self._data["class"]

    @property
    def kind(self):
        return self._data["kind"]

    @property
    def degree(self):
        """The degree of the cycle: the product of the equation degrees, or d for the polarization."""
        return _fraction(self._data["degree"])

    @property
    def ambient(self):
        """The coefficient deg(Z)/d of theta^(n/2) in the class."""
        return _fraction(self._data["ambient"])

    @property
    def codimension(self):
        return self._data["codimension"]

    @property
    def middle_degree(self):
        return self._data["middle_degree"]

    @property
    def hodge_type(self):
        return _hodge(self._data["hodge_type"])

    @property
    def convention(self):
        return self._data["convention"]

    @property
    def hypotheses(self):
        return deepcopy(tuple(self._data["hypotheses"]))

    @cached_property
    def determinant(self):
        """The sum of det Jac(f_1, g_1, ..., f_{p+1}, g_{p+1}) over the cycles, before normalization."""
        return _from_row(self._data["determinant"], self._space)

    @cached_property
    def primitive(self):
        """The primitive part -(p!/d) det Jac(H) as a class of the middle degree."""
        ring = self.jacobian_ring
        return ring.element(_from_row(self._data["primitive_representative"], self._space), degree=self.middle_degree)

    @cached_property
    def equations(self):
        cycle = self._data["spec"].get("cycle")
        return None if cycle is None else tuple(_from_row(row, self._space) for row in cycle["equations"])

    @cached_property
    def cofactors(self):
        cycle = self._data["spec"].get("cycle")
        return None if cycle is None else tuple(_from_row(row, self._space) for row in cycle["cofactors"])

    def _spec_text(self):
        names = self.variables
        return _spec(self._data["spec"], lambda row: _text(row, names))

    def _steps(self):
        return [{"action": "class", "spec": self._spec_text()}]

    def _result(self):
        names = self.variables
        data = dict(self._data, spec=self._spec_text(), type="algebraic-class")
        for key in ("determinant", "determinant_normal_form", "primitive_representative"):
            data[key] = _text(data[key], names)
        data.pop("class")
        return data

    def _combination(self, terms):
        return AlgebraicClass._make(self.jacobian_ring, {"combination": terms})

    def _term(self, other, sign):
        if isinstance(other, AlgebraicClass):
            self.jacobian_ring._require(other, AlgebraicClass)
            return [["1", {"id": self._id}], [str(sign), {"id": other._id}]]
        return None

    def __add__(self, other):
        terms = self._term(other, 1)
        return NotImplemented if terms is None else self._combination(terms)

    def __sub__(self, other):
        terms = self._term(other, -1)
        return NotImplemented if terms is None else self._combination(terms)

    def __neg__(self):
        return self._combination([["-1", {"id": self._id}]])

    def __pos__(self):
        return self

    def __mul__(self, scalar):
        if isinstance(scalar, bool) or not (type(scalar) is int or isinstance(scalar, Fraction)):
            return NotImplemented
        return self._combination([[str(scalar), {"id": self._id}]])

    __rmul__ = __mul__

    def __repr__(self):
        if self.kind == "polarization":
            return f"theta^{self.codimension}"
        if self.kind == "cycle":
            return f"[V({', '.join(map(str, self.equations))})]"
        return f"class of degree {self.degree} with primitive part in degree {self.middle_degree}"


class IntersectionNumber(_CohomologyValue):
    _workspace_label = "intersection number"
    _fields = _CohomologyValue._fields | {"value", "socle_coefficient", "hessian_coefficient", "left", "right",
                                          "evidence", "certificate", "hypotheses", "convention"}

    def __init__(self, ring, left, right, data):
        self.jacobian_ring, self.left, self.right, self._data = ring, left, right, data

    @property
    def value(self):
        return _fraction(self._data["value"])

    @property
    def socle_coefficient(self):
        """c with raw(left) raw(right) = c det Hess(F) modulo the Jacobian ideal."""
        return _fraction(self._data["socle_coefficient"])

    @property
    def hessian_coefficient(self):
        return _fraction(self._data["hessian_coefficient"])

    @property
    def evidence(self):
        return self._data["evidence"]

    @property
    def certificate(self):
        return deepcopy(self._data.get("certificate"))

    @property
    def hypotheses(self):
        return deepcopy(tuple(self._data["hypotheses"]))

    @property
    def convention(self):
        return self._data["convention"]

    def _steps(self):
        return [{"action": "intersection", "left": self.left._spec_text(), "right": self.right._spec_text(),
                 "certificate": "certificate" in self._data}]

    def _result(self):
        data = dict(self._data, type="intersection-number")
        if "certificate" in data:
            data["certificate"] = deepcopy(data["certificate"])
        return data

    def __eq__(self, other):
        if type(other) is int or isinstance(other, Fraction):
            return self.value == other
        return NotImplemented

    __hash__ = object.__hash__

    def __repr__(self):
        return str(self.value)


class ClassRelations(_CohomologyValue):
    _workspace_label = "class relations"
    _fields = _CohomologyValue._fields | {"classes", "rank", "relations", "evidence", "kernel_certificate",
                                          "relation_certificates", "hypotheses", "convention"}

    def __init__(self, ring, classes, data):
        self.jacobian_ring, self.classes, self._data = ring, classes, data

    @property
    def rank(self):
        """The dimension of the span of the classes in H^(2p)(X, QQ)."""
        return self._data["rank"]

    @cached_property
    def relations(self):
        return tuple(tuple(map(_fraction, row)) for row in self._data["relations"])

    @property
    def evidence(self):
        return self._data["evidence"]

    @property
    def kernel_certificate(self):
        return deepcopy(self._data["kernel_certificate"])

    @property
    def relation_certificates(self):
        certificates = self._data.get("relation_certificates")
        return None if certificates is None else deepcopy(tuple(certificates))

    @property
    def hypotheses(self):
        return deepcopy(tuple(self._data["hypotheses"]))

    @property
    def convention(self):
        return self._data["convention"]

    def _steps(self):
        return [{"action": "relations", "classes": [c._spec_text() for c in self.classes],
                 "certificate": "relation_certificates" in self._data}]

    def _result(self):
        return dict(deepcopy(self._data), type="class-relations")

    def __repr__(self):
        count = len(self.relations)
        plural = "" if count == 1 else "s"
        return f"{len(self.classes)} classes spanning dimension {self.rank} with {count} independent relation{plural}"


class CertificateCheck(NamedTuple):
    valid: bool
    kind: str
    reason: str | None

    def session_attribute(self, name):
        if name in self._fields:
            return getattr(self, name)
        raise AttributeError(f"A certificate check has no Atlas field {name!r}.")

    def __bool__(self):
        return self.valid


# ---------------------------------------------------------------------------
# Session functions.

def jacobian_ring(polynomial, *, seconds=None, compute="auto"):
    """Return the graded Jacobian ring of a homogeneous polynomial, with its smoothness evidence.

    >>> x, y, z, w = coordinates("x", "y", "z", "w")
    >>> J = jacobian_ring(x^4 + y^4 + z^4 + w^4)
    >>> print(J.smooth, J.length, J.socle_degree, J.piece(4).dimension)  # True 81 8 19

    Docs: docs/reference/cohomology.md#prepare-a-jacobian-ring
    """
    if not isinstance(polynomial, Polynomial):
        raise TypeError("Pass a homogeneous polynomial, for example jacobian_ring(x^4 + y^4 + z^4 + w^4).")
    cached = polynomial.__dict__.get("_jacobian_ring")
    if cached is not None:
        return cached
    ring = JacobianRing(polynomial, seconds=seconds, compute=compute)
    # Concurrent first calls publish one context for this polynomial. The
    # compute policy of the first preparation serves its later steps.
    return polynomial.__dict__.setdefault("_jacobian_ring", ring)


def _ring_of(value):
    if isinstance(value, JacobianRing):
        return value
    raise TypeError("Pass the Jacobian ring returned by jacobian_ring(F).")


def multiplication_map(ring, multiplier, source_degree):
    """Return the exact matrix of multiplication by a homogeneous class between two graded pieces.

    >>> x, y, z, w = coordinates("x", "y", "z", "w")
    >>> J = jacobian_ring(x^4 + y^4 + z^4 + w^4)
    >>> M = multiplication_map(J, x^2*y^2, 4)
    >>> print(M.shape, M.rank, M.target_type)  # (1, 19) 1 (0, 2)

    Docs: docs/reference/cohomology.md#multiply-between-graded-pieces
    """
    ring = _ring_of(ring)
    if isinstance(multiplier, JacobianElement):
        multiplier = ring._require(multiplier, JacobianElement).representative
    value = _polynomial(multiplier, ring._space)
    if type(source_degree) is not int:
        raise TypeError("source_degree must be an integer.")
    data, elapsed = _timed(ring._context, action="multiplication", polynomial=_row(value, ring._space),
                           source_degree=source_degree)
    operator = GradedOperator(ring, data, str(value))
    operator._timing = (elapsed, "multiplication")
    return operator


def _rows(values, space, label):
    if not isinstance(values, (list, tuple)):
        raise TypeError(f"Pass the {label} as a list of polynomials.")
    return [_row(_polynomial(value, space), space) for value in values]


def complete_intersection_cycle(ring, equations, cofactors):
    """Return the class of the cycle V(f_1, ..., f_{p+1}) on F = f_1 g_1 + ... + f_{p+1} g_{p+1}.

    >>> x, y, z, w = coordinates("x", "y", "z", "w")
    >>> J = jacobian_ring(x*y + z*w)
    >>> L = complete_intersection_cycle(J, [x, z], [y, w])
    >>> print(L.degree, L.ambient, L.primitive.coordinates[0])  # 1 1/2 -1/2

    Docs: docs/reference/cohomology.md#construct-a-complete-intersection-cycle
    """
    ring = _ring_of(ring)
    spec = {"cycle": {"equations": _rows(equations, ring._space, "equations"),
                      "cofactors": _rows(cofactors, ring._space, "cofactors")}}
    return AlgebraicClass._make(ring, spec)


def _classes(values, ring=None):
    for value in values:
        if not isinstance(value, AlgebraicClass):
            raise TypeError("Pass classes returned by complete_intersection_cycle, J.polarization or their combinations.")
        ring = value.jacobian_ring if ring is None else ring._require(value, AlgebraicClass).jacobian_ring
    return ring


def intersection_number(left, right, *, certificate=False):
    """Return the intersection number of two classes of complementary dimension, with its evidence.

    >>> x, y, z, w = coordinates("x", "y", "z", "w")
    >>> J = jacobian_ring(x*y + z*w)
    >>> L1 = complete_intersection_cycle(J, [x, z], [y, w])
    >>> L2 = complete_intersection_cycle(J, [x, w], [y, z])
    >>> print(intersection_number(L1, L2).value, intersection_number(L1, L1).value)  # 1 0

    Docs: docs/reference/cohomology.md#compute-intersection-numbers
    """
    ring = _classes((left, right))
    if type(certificate) is not bool:
        raise ValueError("certificate must be True or False.")
    data, elapsed = _timed(ring._context, action="intersection", left={"id": left._id}, right={"id": right._id},
                           certificate=certificate)
    value = IntersectionNumber(ring, left, right, data)
    value._timing = (elapsed, "intersection")
    return value


def class_relations(classes, *, certificate=False):
    """Return the rational linear relations among algebraic classes and the dimension of their span.

    >>> x, y, z, w = coordinates("x", "y", "z", "w")
    >>> J = jacobian_ring(x*y + z*w)
    >>> L1 = complete_intersection_cycle(J, [x, z], [y, w])
    >>> L2 = complete_intersection_cycle(J, [x, w], [y, z])
    >>> R = class_relations([L1, L2, J.polarization])
    >>> print(R.rank, len(R.relations), R.relations[0][0], R.relations[0][2])  # 2 1 -1 1

    Docs: docs/reference/cohomology.md#find-relations-among-classes
    """
    if not isinstance(classes, (list, tuple)) or not classes:
        raise TypeError("Pass a nonempty list of classes.")
    classes = tuple(classes)
    ring = _classes(classes)
    if type(certificate) is not bool:
        raise ValueError("certificate must be True or False.")
    data, elapsed = _timed(ring._context, action="relations", classes=[{"id": c._id} for c in classes],
                           certificate=certificate)
    value = ClassRelations(ring, classes, data)
    value._timing = (elapsed, "relations")
    return value


def verify_certificate(certificate):
    """Return whether a rank, kernel, membership, intersection or relation certificate passes its exact check.

    >>> x, y, z, w = coordinates("x", "y", "z", "w")
    >>> J = jacobian_ring(x*y + z*w)
    >>> L = complete_intersection_cycle(J, [x, z], [y, w])
    >>> N = intersection_number(L, J.polarization, certificate=True)
    >>> print(N.value, verify_certificate(N.certificate).valid)  # 1 True

    Docs: docs/reference/cohomology.md#check-a-certificate
    """
    if isinstance(certificate, str):
        try:
            certificate = json.loads(certificate)
        except ValueError as exc:
            raise ValueError("Pass a certificate record or its JSON text.") from exc
    if not isinstance(certificate, dict):
        raise TypeError("Pass a certificate record, such as N.certificate or M.rank_certificate.")
    data = verify(certificate)
    return CertificateCheck(data["valid"], data["kind"], data.get("reason"))


def bindings():
    return {"jacobian_ring": jacobian_ring, "multiplication_map": multiplication_map,
            "complete_intersection_cycle": complete_intersection_cycle, "intersection_number": intersection_number,
            "class_relations": class_relations, "verify_certificate": verify_certificate}


# ---------------------------------------------------------------------------
# The algebra request protocol: CLI, HTTP, worker and saved-record replay.

_STEP_POLYNOMIALS = ("polynomial",)


def _step_rows(step, names):
    """Convert the expression strings of one protocol step to native rows."""
    if not isinstance(step, dict) or not isinstance(step.get("action"), str):
        raise InputError("Each step is an object with an action.")
    converted = dict(step)
    for key in _STEP_POLYNOMIALS:
        if key in step:
            converted[key] = _row_from_text(step[key], names)
    if "factors" in step:
        if not isinstance(step["factors"], list):
            raise InputError("factors must be an array of polynomial strings.")
        converted["factors"] = [_row_from_text(f, names) for f in step["factors"]]
    if "combination" in step and step.get("action") == "element":
        terms = step["combination"]
        if not isinstance(terms, list) or not all(isinstance(t, list) and len(t) == 2 for t in terms):
            raise InputError("An element combination lists [coefficient, polynomial] pairs.")
        converted["combination"] = [[c, _row_from_text(f, names)] for c, f in terms]
    convert = lambda text: _row_from_text(text, names)  # noqa: E731
    for key in ("spec", "left", "right"):
        if key in step:
            converted[key] = _spec(step[key], convert)
    if "classes" in step:
        if not isinstance(step["classes"], list):
            raise InputError("classes must be an array of class specifications.")
        converted["classes"] = [_spec(s, convert) for s in step["classes"]]
    return converted


def _present(value, names):
    """Write the native rows of a step result as expressions."""
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            if "certificate" in key:
                # Certificates keep the native rows that verify_certificate reads.
                out[key] = item
            elif key in ("polynomial", "representative", "multiplier", "determinant", "determinant_normal_form",
                       "primitive_representative", "target") and isinstance(item, str):
                out[key] = _text(item, names)
            elif key in ("gradient", "basis", "kernel_representatives", "equations", "cofactors") and isinstance(item, list):
                out[key] = [_text(row, names) if isinstance(row, str) else row for row in item]
            else:
                out[key] = _present(item, names)
        return out
    if isinstance(value, list):
        return [_present(item, names) for item in value]
    return value


def check_steps(steps):
    if not isinstance(steps, list) or not all(isinstance(step, dict) for step in steps):
        raise InputError("steps must be an array of action objects.")
    return steps


def handle(operation, ring, operands):
    """Prepare the hypersurface once and run the requested steps in one native call."""
    names = ring["variables"]
    native = _native()
    variables = tuple(map(native.Symbol, names))
    request = {"variables": len(names), "polynomial": native.row(variables, operands["polynomial"]),
               "steps": [_step_rows(step, names) for step in operands["steps"]]}
    if "seconds" in operands:
        request["seconds"] = operands["seconds"]
    data = experiment(request)
    return {"type": "jacobian-ring", "ring": ring, "summary": _present(data["summary"], names),
            "steps": _present(data["steps"], names)}


def replay(request):
    """Restore the value of a jacobian-ring request in a fresh coordinate space."""
    from .algebra import _request
    from .session_algebra import polynomial
    checked = _request(request)
    names, operands = checked["ring"]["variables"], checked["operands"]
    space = _CoordinateSpace.named(names)
    ring = jacobian_ring(polynomial(operands["polynomial"], ring=space), seconds=operands.get("seconds"),
                         compute=checked.get("compute", "auto"))
    value = ring
    for step in operands["steps"]:
        value = _replay_step(ring, step, names)
    return value


def _replay_step(ring, step, names):
    space = ring._space
    action = step.get("action")
    convert = lambda text: _row_from_text(text, names)  # noqa: E731
    read = lambda text: _from_row(_row_from_text(text, names), space)  # noqa: E731
    if action == "summary":
        return ring
    if action == "piece":
        return ring.piece(step["degree"])
    if action == "element":
        converted = _step_rows(step, names)
        converted.pop("action")
        text = deepcopy(step)
        return JacobianElement._make(ring, dict(converted, action="element"), text)
    if action == "multiplication":
        return multiplication_map(ring, read(step["polynomial"]), step["source_degree"])
    if action == "class":
        return AlgebraicClass._make(ring, _spec(step["spec"], convert))
    if action == "intersection":
        left = AlgebraicClass._make(ring, _spec(step["left"], convert))
        right = AlgebraicClass._make(ring, _spec(step["right"], convert))
        return intersection_number(left, right, certificate=bool(step.get("certificate", False)))
    if action == "relations":
        classes = [AlgebraicClass._make(ring, _spec(s, convert)) for s in step["classes"]]
        return class_relations(classes, certificate=bool(step.get("certificate", False)))
    raise InputError(f"The {action!r} step has no session value to restore; run it with ./atlas algebra jacobian-ring.")
