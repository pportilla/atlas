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
from math import isfinite
from time import perf_counter_ns
from typing import NamedTuple
import weakref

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
# Entries of one dense coordinate vector, as the native dense presentation budget
# that operator matrices meet natively. A larger vector stays sparse.
_DENSE_LIMIT = 16000000


@cache
def _library():
    library = _kernel()
    if library is None or not hasattr(library, "atlas_jacobian_open"):
        raise RuntimeError("Build the Atlas computational kernel with make to use Jacobian rings.")
    # A c_char_p result arrives as a copy, bytes, before the native reply buffer is reused.
    pointer, text = ctypes.c_void_p, ctypes.c_char_p
    for name, result, args in (("atlas_jacobian_open", pointer, (text,)),
                               ("atlas_jacobian_call", text, (pointer, text)),
                               ("atlas_jacobian_close", None, (pointer,)),
                               ("atlas_jacobian_release", ctypes.c_int, (pointer, text)),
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
        # A refused budget also names its resource, operation, shape and limit.
        exhausted = LimitError(message)
        exhausted.details = error.get("details")
        raise exhausted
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
    The handle is an opaque native token: after close() every call fails with
    invalid_handle, and closing twice does nothing. A class or operator value
    returns its native reference when it is finalized (see own).
    """

    __slots__ = ("_handle", "_library", "compute", "stages", "reasons", "_shared")

    def __init__(self, request, compute="cpu"):
        library = _library()
        self._library, self.compute, self.stages, self.reasons = library, compute, [], []
        self._shared = False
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

    @contextmanager
    def within_budget(self):
        """Run the calls of this block under the deadline of the request that opened the context.

        The kernel keeps that deadline with the context, so preparation and these
        calls share one allowance; a context opened without seconds has none.
        """
        previous, self._shared = self._shared, True
        try:
            yield
        finally:
            self._shared = previous

    def __call__(self, **request):
        if self._shared:
            request["context_deadline"] = True
        with self._scope():
            text = self._library.atlas_jacobian_call(self._handle, _encode(request))
        return _reply(text)

    def own(self, value, kind, identifier):
        """Give back the native reference that a reply handed to value once value is finalized.

        kind is "class_ids" or "operator_ids". The release is queued natively
        without waiting for a running call and applied by the next call on
        this context; after close it does nothing. Returns the finalizer, which
        returns the reference at once when called, or None when nothing is owned.
        """
        handle = getattr(self, "_handle", None)
        if handle and identifier is not None:
            release = weakref.finalize(value, self._library.atlas_jacobian_release, handle, _encode({kind: [identifier]}))
            release.atexit = False
            return release
        return None

    def close(self):
        """Close the native context. Admitted calls finish first; later calls fail."""
        handle = getattr(self, "_handle", None)
        self._handle = None
        if handle:
            self._library.atlas_jacobian_close(handle)

    def __del__(self):
        self.close()

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self


def budget(seconds):
    """A time budget in seconds as the kernel reads it: a positive finite number; a fraction becomes a float.

    Raises InputError, a ValueError, for anything else, including booleans.
    """
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float, Fraction)) or not seconds > 0:
        raise InputError("seconds must be a positive number.")
    try:
        value = float(seconds)
    except OverflowError:
        value = None
    if value is None or not isfinite(value):
        raise InputError("seconds must be a positive finite number.")
    # An integer budget stays an integer in the request and in its records.
    return seconds if type(seconds) is int else value


# The machine-readable cause of an expired time budget, error.details.reason.
DEADLINE = "deadline"


def deadline_expired(error):
    """Whether a protocol error record is an expired time budget; a size refusal and a failure are not."""
    details = error.get("details") if isinstance(error, dict) else None
    return isinstance(details, dict) and details.get("reason") == DEADLINE


def experiment(request):
    """Run a native experiment record {"variables", "polynomial", "steps", "seconds"?} in one call.

    seconds covers the preparation and every step; an expired deadline ends the remaining steps.
    """
    return _reply(_library().atlas_jacobian_experiment(_encode(request)))


def verify(certificate, mode="conditional", *, seconds=None):
    """The native verdict on a certificate; mode "geometric" also rechecks the premises of its claim.

    With seconds, the check stops at that deadline and raises LimitError with details reason "deadline".
    """
    request = {"certificate": certificate, "mode": mode}
    if seconds is not None:
        request["seconds"] = budget(seconds)
    return _reply(_library().atlas_jacobian_verify(_encode(request)))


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
    """Rewrite the polynomials of a class specification with convert.

    Every key is kept, so the native schema sees and rejects an ambiguous specification.
    """
    if not isinstance(spec, dict):
        raise InputError("A class specification must be an object.")
    out = dict(spec)
    if "cycle" in spec:
        cycle = spec["cycle"]
        if (not isinstance(cycle, dict) or set(cycle) != {"equations", "cofactors"}
                or not all(isinstance(cycle[key], list) for key in cycle)):
            raise InputError("A cycle specification gives its equations and cofactors as lists.")
        out["cycle"] = {key: [convert(f) for f in cycle[key]] for key in ("equations", "cofactors")}
    if "combination" in spec:
        terms = spec["combination"]
        if not isinstance(terms, list) or not all(isinstance(t, list) and len(t) == 2 for t in terms):
            raise InputError("A combination lists [coefficient, class] pairs.")
        out["combination"] = [[c, _spec(s, convert)] for c, s in terms]
    return out


def _fraction(text):
    return kernel_fraction(text)


def _dense(sparse, length):
    if length > _DENSE_LIMIT:
        raise LimitError(f"This coordinate vector has {length} entries, above the dense presentation limit "
                         f"{_DENSE_LIMIT}. The representative keeps the class in sparse form.")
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

    @property
    def order(self):
        # The ambient presentation is independent of the kernel's grevlex basis.
        return self._space.order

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
        if ring._seconds is not None:
            # The ring's budget, which a replay applies to its preparation and these steps together.
            operands["seconds"] = ring._seconds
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
        # The budget of the request that prepares this ring; its records keep it.
        self._seconds = None if seconds is None else budget(seconds)
        if self._seconds is not None:
            request["seconds"] = self._seconds
        self._context, elapsed = _timed(_Context, request=request, compute=compute)
        with self._context.within_budget():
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
        return Ideal(self._space, self.gradient, self.order)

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

    def __init__(self, ring, data, step=None):
        self.jacobian_ring = ring
        self._data = data
        self._step = step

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
        if self._step is not None:
            return [deepcopy(self._step)]
        return [{"action": "piece", "degree": self.degree}]

    def _result(self):
        return _present(dict(self._data, type="graded-piece"), self.variables)

    def __repr__(self):
        kind = f" of type {self.hodge_type}" if self.hodge_type is not None else ""
        return f"degree {self.degree} piece of dimension {self.dimension}{kind}"


class JacobianElement(_CohomologyValue):
    _workspace_label = "Jacobian class"
    _fields = _CohomologyValue._fields | {"degree", "coordinates", "representative", "hodge_type",
                                          "socle_coefficient", "piece", "is_zero", "certificate", "provenance"}

    def __init__(self, ring, data, step):
        # A native element record. step is the request that reproduces the class,
        # or None to write it from the canonical representative and degree.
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

    @property
    def provenance(self):
        """Where the class came from when an operation produced it, such as a kernel vector; otherwise None."""
        return _present(deepcopy(self._data.get("provenance")), self.variables)

    def piece(self):
        return self.jacobian_ring.piece(self.degree)

    def _steps(self):
        if self._step is None:
            return [{"action": "element", "polynomial": self._text, "degree": self.degree}]
        return [deepcopy(self._step)]

    def _result(self):
        return _present(dict(self._data, type="jacobian-element"), self.variables)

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
                                          "multiplier_degree", "source_type", "target_type", "rank", "nullity",
                                          "kernel", "matrix", "rank_certificate", "kernel_certificate", "evidence"}

    def __init__(self, ring, data, step):
        # step is the multiplication request with expression text, including a declared degree.
        self.jacobian_ring = ring
        self._data = data
        self._step = step
        # (action, options, native result) of each evidence request on this operator, in order.
        self._evidence = []
        ring._context.own(self, "operator_ids", data.get("operator"))

    @classmethod
    def _make(cls, ring, request, step):
        data, elapsed = _timed(ring._context, **request)
        value = cls(ring, data, step)
        value._timing = (elapsed, "multiplication")
        return value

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
    def multiplier_degree(self):
        """The degree of the multiplier: its declared degree, kept when it reduces to zero, or 0 for an untyped zero."""
        return self._data["multiplier_degree"]

    @property
    def source_type(self):
        return _hodge(self._data["source_type"])

    @property
    def target_type(self):
        return _hodge(self._data["target_type"])

    def _operator_call(self, action, **options):
        """One evidence request on this operator, made once per action and options and kept for its record."""
        for logged, logged_options, data in self._evidence:
            if logged == action and logged_options == options:
                return data
        data = self.jacobian_ring._context(action=action, operator=self._data["operator"], **options)
        self._evidence.append((action, options, data))
        return data

    def _rank(self, **options):
        return self._operator_call("operator_rank", **options)

    @cached_property
    def _rank_data(self):
        # Every rank reply states the rank, nullity and evidence, so one already received serves.
        for action, _, data in self._evidence:
            if action == "operator_rank":
                return data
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
        return self._rank(kernel=True, certificate=True, elements=True)

    @cached_property
    def kernel(self):
        """A basis of the kernel as classes of the source degree, with identity coordinates off the pivots.

        One native reply carries the checked kernel and a class record for each vector, so no further
        request runs per vector.
        """
        ring = self.jacobian_ring
        return tuple(JacobianElement(ring, record, None) for record in self._kernel_data["kernel_elements"])

    @property
    def kernel_certificate(self):
        return deepcopy(self._kernel_data["certificate"])

    @cached_property
    def rank_certificate(self):
        return self._rank(certificate=True)["certificate"]

    @cached_property
    def matrix(self):
        """The rows of the matrix in the standard monomial bases of the source and target pieces."""
        # The native side refuses a shape above its dense presentation limit before sending any entry.
        data = self._operator_call("operator_matrix", dense=True)
        rows = [[Fraction(0) for _ in range(data["columns"])] for _ in range(data["rows"])]
        for j, column in enumerate(data["entries"]):
            for i, value in column:
                rows[i][j] = _fraction(value)
        return tuple(map(tuple, rows))

    def _steps(self):
        # Operator 0 is the one built by the first step of this record.
        evidence = [{"action": action, "operator": 0, **options} for action, options, _ in self._evidence]
        return [deepcopy(self._step), *evidence]

    def _result(self):
        names = self.variables
        data = dict(self._data, multiplier=_text(self._data["multiplier"], names), type="graded-operator",
                    hypersurface=_text(self.jacobian_ring._summary["polynomial"], names))
        data.pop("operator")
        data["evidence_steps"] = [{"request": request, "result": _present(result, names)}
                                  for request, (_, _, result) in zip(self._steps()[1:], self._evidence)]
        return data

    @property
    def _record(self):
        # A fresh view on every read: it lists the evidence requested so far and computes nothing.
        return _CohomologyValue._record.func(self)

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
        self._reference = ring._context.own(self, "class_ids", data.get("class"))

    @classmethod
    def _make(cls, ring, spec):
        data, elapsed = _timed(ring._context, action="class", spec=spec)
        value = cls(ring, data)
        value._timing = (elapsed, "class")
        return value

    @property
    def _id(self):
        return self._data["class"]

    def _operand(self):
        """The specification that names this class in a native request.

        While this value holds its native reference it is {"id": k}; after _release
        it is the class's own definition, which the kernel rebuilds as a temporary.
        """
        if self._reference is not None and self._reference.alive:
            return {"id": self._id}
        return self._data["spec"]

    def _release(self):
        """Return this value's native reference now; the value keeps its data and its definition."""
        if self._reference is not None:
            self._reference()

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
        for key in ("hypersurface", "determinant", "determinant_normal_form", "primitive_representative"):
            data[key] = _text(data[key], names)
        data.pop("class")
        return data

    def _combination(self, terms):
        return AlgebraicClass._make(self.jacobian_ring, {"combination": terms})

    def _term(self, other, sign):
        if isinstance(other, AlgebraicClass):
            self.jacobian_ring._require(other, AlgebraicClass)
            return [["1", self._operand()], [str(sign), other._operand()]]
        return None

    def __add__(self, other):
        terms = self._term(other, 1)
        return NotImplemented if terms is None else self._combination(terms)

    def __sub__(self, other):
        terms = self._term(other, -1)
        return NotImplemented if terms is None else self._combination(terms)

    def __neg__(self):
        return self._combination([["-1", self._operand()]])

    def __pos__(self):
        return self

    def __mul__(self, scalar):
        if isinstance(scalar, bool) or not (type(scalar) is int or isinstance(scalar, Fraction)):
            return NotImplemented
        return self._combination([[str(scalar), self._operand()]])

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
        # The hypersurface and the operands become expressions; the certificate keeps its rows.
        return dict(_present(deepcopy(self._data), self.variables), type="intersection-number")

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
        return dict(_present(deepcopy(self._data), self.variables), type="class-relations")

    def __repr__(self):
        count = len(self.relations)
        plural = "" if count == 1 else "s"
        return f"{len(self.classes)} classes spanning dimension {self.rank} with {count} independent relation{plural}"


class CertificateCheck(NamedTuple):
    """The native verdict on a certificate and the scope of the claim it establishes.

    valid: the certificate is well formed and its identity holds.
    status: "invalid", "conditional" (the identity holds; some premise was not checked),
    "established" (the identity holds and every premise was checked) or "premise_failed".
    established: whether the complete claim, with its geometric premises, was established.
    scope: the claim, field, convention, mode and the checks that ran.
    hypotheses: each premise, with the subject it concerns and its status.
    """
    valid: bool
    kind: str
    reason: str | None
    status: str = "invalid"
    established: bool = False
    scope: dict | None = None
    hypotheses: tuple = ()

    def session_attribute(self, name):
        if name in self._fields:
            return deepcopy(getattr(self, name))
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
    if seconds is not None:
        budget(seconds)  # checked even when the ring is already prepared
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
        # A class carries its degree, which stays declared when its representative is zero.
        element = ring._require(multiplier, JacobianElement)
        text, row, degree = element._text, element._row, element.degree
    else:
        value = _polynomial(multiplier, ring._space)
        text, row, degree = str(value), _row(value, ring._space), None
    if type(source_degree) is not int:
        raise TypeError("source_degree must be an integer.")
    step = {"action": "multiplication", "polynomial": text, "source_degree": source_degree}
    if degree is not None:
        step["degree"] = degree
    return GradedOperator._make(ring, dict(step, polynomial=row), step)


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
    data, elapsed = _timed(ring._context, action="intersection", left=left._operand(), right=right._operand(),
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
    data, elapsed = _timed(ring._context, action="relations", classes=[c._operand() for c in classes],
                           certificate=certificate)
    value = ClassRelations(ring, classes, data)
    value._timing = (elapsed, "relations")
    return value


def verify_certificate(certificate, *, geometric=False, seconds=None):
    """Return the exact check of a certificate: whether its identity holds and which premises of its claim were checked.

    >>> x, y, z, w = coordinates("x", "y", "z", "w")
    >>> J = jacobian_ring(x*y + z*w)
    >>> L = complete_intersection_cycle(J, [x, z], [y, w])
    >>> N = intersection_number(L, J.polarization, certificate=True)
    >>> C = verify_certificate(N.certificate)
    >>> print(N.value, C.valid, C.status, C.established)  # 1 True conditional False
    >>> print(verify_certificate(N.certificate, geometric=True, seconds=60).status)  # established

    Docs: docs/reference/cohomology.md#check-a-certificate
    """
    if isinstance(certificate, str):
        try:
            certificate = json.loads(certificate)
        except ValueError as exc:
            raise ValueError("Pass a certificate record or its JSON text.") from exc
    if not isinstance(certificate, dict):
        raise TypeError("Pass a certificate record, such as N.certificate or M.rank_certificate.")
    if type(geometric) is not bool:
        raise ValueError("geometric must be True or False.")
    # An expired budget raises LimitError: it is not a verdict on the certificate.
    data = verify(certificate, "geometric" if geometric else "conditional", seconds=seconds)
    return CertificateCheck(data["valid"], data["kind"], data.get("reason"), data["status"], data["established"],
                            data["scope"], tuple(data["hypotheses"]))


def bindings():
    return {"jacobian_ring": jacobian_ring, "multiplication_map": multiplication_map,
            "complete_intersection_cycle": complete_intersection_cycle, "intersection_number": intersection_number,
            "class_relations": class_relations, "verify_certificate": verify_certificate}


# ---------------------------------------------------------------------------
# The algebra request protocol: CLI, HTTP, worker and saved-record replay.

# The structural type of a step field. Python checks only these shapes; the
# kernel decides degrees, homogeneity, membership and whether a reference exists.
_INTEGER, _COUNT, _BOOLEAN, _TEXT, _TEXTS, _INTEGERS, _TERMS, _SPEC, _SPECS = (
    "an integer", "a nonnegative integer", "true or false", "a polynomial string", "an array of polynomial strings",
    "an array of integers", "a nonempty array of [coefficient, polynomial] pairs", "a class specification",
    "a nonempty array of class specifications")

# The required and optional fields of each action. An operator is named by its
# position among the multiplication steps of the same request, counted from 0.
_ACTIONS = {
    "summary": ({}, {}),
    "piece": ({"degree": _INTEGER}, {"basis": _BOOLEAN, "limit": _COUNT}),
    "element": ({}, {"polynomial": _TEXT, "factors": _TEXTS, "factor_degrees": _INTEGERS, "combination": _TERMS,
                     "degree": _INTEGER, "certificate": _BOOLEAN}),
    "basis": ({}, {}),
    "multiplication": ({"polynomial": _TEXT, "source_degree": _INTEGER}, {"degree": _INTEGER}),
    "operator_rank": ({"operator": _COUNT}, {"kernel": _BOOLEAN, "certificate": _BOOLEAN, "elements": _BOOLEAN,
                                             "limit": _COUNT}),
    "operator_matrix": ({"operator": _COUNT}, {"limit": _COUNT, "dense": _BOOLEAN}),
    "class": ({"spec": _SPEC}, {"polynomials": _BOOLEAN}),
    "intersection": ({"left": _SPEC, "right": _SPEC}, {"certificate": _BOOLEAN}),
    "relations": ({"classes": _SPECS}, {"certificate": _BOOLEAN}),
    "hessian": ({}, {"polynomial": _BOOLEAN}),
}
# Steps that build one session value, and the evidence steps that act on an operator.
_VALUE_ACTIONS = ("summary", "piece", "element", "multiplication", "class", "intersection", "relations")
_EVIDENCE_ACTIONS = ("operator_rank", "operator_matrix")


def _coefficient(value):
    return isinstance(value, str) or type(value) is int


def _has_shape(value, kind):
    if kind == _INTEGER:
        return type(value) is int
    if kind == _COUNT:
        return type(value) is int and value >= 0
    if kind == _BOOLEAN:
        return type(value) is bool
    if kind == _TEXT:
        return isinstance(value, str)
    if kind == _TEXTS:
        return isinstance(value, list) and all(isinstance(item, str) for item in value)
    if kind == _INTEGERS:
        return isinstance(value, list) and all(type(item) is int for item in value)
    return (isinstance(value, list) and bool(value) and all(
        isinstance(term, list) and len(term) == 2 and _coefficient(term[0]) and isinstance(term[1], str)
        for term in value))


def _check_spec(spec, where):
    """Check the structure of a class specification: exactly one of cycle, polarization, combination or id."""
    if not isinstance(spec, dict) or len(spec) != 1 or not set(spec) <= {"cycle", "polarization", "combination", "id"}:
        raise InputError(f"{where}: a class specification has exactly one of cycle, polarization, combination or id.")
    (key, value), = spec.items()
    if key == "cycle":
        if not (isinstance(value, dict) and set(value) == {"equations", "cofactors"}
                and all(_has_shape(item, _TEXTS) for item in value.values())):
            raise InputError(f"{where}: a cycle gives its equations and cofactors as arrays of polynomial strings.")
    elif key == "polarization":
        if value is not True:
            raise InputError(f'{where}: write the polarization as {{"polarization": true}}.')
    elif key == "combination":
        if not (isinstance(value, list) and value and all(isinstance(term, list) and len(term) == 2 for term in value)):
            raise InputError(f"{where}: a combination lists [coefficient, class] pairs.")
        for coefficient, part in value:
            if not _coefficient(coefficient):
                raise InputError(f"{where}: write each coefficient of a combination as a rational string or an integer.")
            _check_spec(part, where)
    elif not _has_shape(value, _COUNT):
        raise InputError(f'{where}: a class reference {{"id": k}} names the class that the request created k-th, '
                         "counted from 0.")


def _step_rows(step, names):
    """Convert the expression strings of one checked step to native rows; flags and references stay as they are."""
    convert = lambda text: _row_from_text(text, names)  # noqa: E731
    converted = dict(step)
    if step["action"] in ("element", "multiplication") and "polynomial" in step:
        converted["polynomial"] = convert(step["polynomial"])
    if "factors" in step:
        converted["factors"] = [convert(f) for f in step["factors"]]
    if "combination" in step:
        converted["combination"] = [[c, convert(f)] for c, f in step["combination"]]
    for key in ("spec", "left", "right"):
        if key in step:
            converted[key] = _spec(step[key], convert)
    if "classes" in step:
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
            elif key in ("polynomial", "hypersurface", "representative", "multiplier", "determinant",
                         "determinant_normal_form", "primitive_representative", "target",
                         "socle_monomial") and isinstance(item, str):
                out[key] = _text(item, names)
            elif key in ("gradient", "basis", "kernel_representatives", "equations", "cofactors") and isinstance(item, list):
                out[key] = [_text(row, names) if isinstance(row, str) else row for row in item]
            else:
                out[key] = _present(item, names)
        return out
    if isinstance(value, list):
        return [_present(item, names) for item in value]
    return value


def _present_step(action, outcome, ring):
    """Present one step outcome, {"result": ...} or {"error": ...}."""
    names = ring["variables"]
    if action == "basis" and "result" in outcome:
        return {"result": [_text(row, names) for row in outcome["result"]]}
    presented = _present(outcome, names)
    if action in ("class", "intersection", "relations") and "result" in presented:
        # The premise subjects resolve in this result, as in the record of a value: it
        # names the ordered coordinates of its expressions, as that record's ring does.
        presented["result"]["ring"] = deepcopy(ring)
    return presented


def check_steps(steps):
    """Check each step against the structural schema of its action; the kernel checks the mathematics."""
    if not isinstance(steps, list) or not all(isinstance(step, dict) for step in steps):
        raise InputError("steps must be an array of action objects.")
    for index, step in enumerate(steps):
        action = step.get("action")
        if not isinstance(action, str) or action not in _ACTIONS:
            raise InputError(f"Step {index} needs an action: one of {', '.join(_ACTIONS)}.")
        required, optional = _ACTIONS[action]
        where = f"Step {index} ({action})"
        for key, value in step.items():
            kind = required.get(key, optional.get(key))
            if key == "action":
                continue
            if kind is None:
                fields = ", ".join([*required, *optional]) or "none"
                raise InputError(f"{where} has no field {key!r}. Its fields: {fields}.")
            if kind == _SPEC:
                _check_spec(value, where)
            elif kind == _SPECS:
                if not isinstance(value, list) or not value:
                    raise InputError(f"{where}: {key} must be {kind}.")
                for spec in value:
                    _check_spec(spec, where)
            elif not _has_shape(value, kind):
                raise InputError(f"{where}: {key} must be {kind}.")
        for key in required:
            if key not in step:
                raise InputError(f"{where} needs {key}.")
        if action == "element":
            if len([key for key in ("polynomial", "factors", "combination") if key in step]) != 1:
                raise InputError(f"{where} gives exactly one of polynomial, factors or combination.")
            if "factor_degrees" in step and "factors" not in step:
                raise InputError(f"{where}: factor_degrees goes with factors.")
    return steps


def handle(operation, ring, operands):
    """Prepare the hypersurface once and run the requested steps in one native call, all within seconds."""
    names = ring["variables"]
    native = _native()
    variables = tuple(map(native.Symbol, names))
    steps = operands["steps"]
    request = {"variables": len(names), "polynomial": native.row(variables, operands["polynomial"]),
               "steps": [_step_rows(step, names) for step in steps]}
    if "seconds" in operands:
        request["seconds"] = operands["seconds"]
    data = experiment(request)
    return {"type": "jacobian-ring", "ring": ring, "summary": _present(data["summary"], names),
            "steps": [_present_step(step["action"], item, ring) for step, item in zip(steps, data["steps"])]}


class _Outcome(NamedTuple):
    action: str
    result: object = None
    value: object = None
    error: dict | None = None


def _error(exc):
    """The protocol error record of a step that failed, with the details of a refused budget."""
    error = {"code": "internal_error", "message": str(exc)}
    for kind, code in ((LimitError, "resource_exhausted"), (UnsupportedComputation, "unsupported"),
                       (ValueError, "invalid_input")):
        if isinstance(exc, kind):
            error["code"] = code
            break
    details = getattr(exc, "details", None)
    if details is not None:
        error["details"] = details
    return error


class _Replay:
    """Run the checked steps of one request in order on a fresh ring.

    A reference names a value that an earlier step of the same request built:
    operator k is the k-th multiplication step, and {"id": k} is the k-th class
    that the request created. The ring's native context is new and only these
    steps use it, so the kernel numbers the classes as a native experiment does.
    """

    def __init__(self, ring):
        self.ring, self.operators = ring, []

    def run(self, steps, rows):
        outcomes = []
        for step, native in zip(steps, rows):
            try:
                value, result = getattr(self, f"_{step['action']}")(step, native)
            except (ValueError, RuntimeError) as exc:
                error = _error(exc)
                outcomes.append(_Outcome(step["action"], error=error))
                # As in a native experiment, an expired budget ends the request; a size refusal ends one step.
                if deadline_expired(error):
                    break
                continue
            outcomes.append(_Outcome(step["action"], result, value))
        return outcomes

    def _summary(self, step, native):
        return self.ring, self.ring._context(**native)

    _basis = _hessian = _summary

    def _piece(self, step, native):
        data = self.ring._context(**native)
        return GradedPiece(self.ring, data, deepcopy(step)), data

    def _element(self, step, native):
        value = JacobianElement._make(self.ring, native, deepcopy(step))
        return value, value._data

    def _multiplication(self, step, native):
        value = GradedOperator._make(self.ring, native, deepcopy(step))
        result = dict(value._data, operator=len(self.operators))
        self.operators.append(value)
        return value, result

    def _operator(self, step, native, action):
        if step["operator"] >= len(self.operators):
            raise InputError("Unknown operator.")
        operator = self.operators[step["operator"]]
        options = {key: item for key, item in native.items() if key not in ("action", "operator")}
        return operator, operator._operator_call(action, **options)

    def _operator_rank(self, step, native):
        return self._operator(step, native, "operator_rank")

    def _operator_matrix(self, step, native):
        return self._operator(step, native, "operator_matrix")

    def _class(self, step, native):
        data, elapsed = _timed(self.ring._context, **native)
        if not step.get("polynomials", True):
            # Without its polynomials the reply is not a class value; later steps can still name the class.
            return None, data
        value = AlgebraicClass(self.ring, data)
        value._timing = (elapsed, "class")
        return value, data

    @contextmanager
    def _operands(self):
        """Build the class values of one step's operands as the native action resolves them.

        Operands are built in order, so the kernel numbers the new classes as it numbers
        the temporaries of the same native action. As there, a class built from a
        definition is released when the step ends, whether it succeeds or fails: its
        value keeps its data and later sends its definition. A class named by
        {"id": k} is borrowed; on a failure its extra reference is returned at once.
        """
        built, borrowed = [], []

        def build(spec):
            value = AlgebraicClass._make(self.ring, spec)
            (borrowed if "id" in spec else built).append(value)
            return value

        try:
            yield build
        except BaseException:
            for value in borrowed:
                value._release()
            raise
        finally:
            for value in built:
                value._release()

    def _intersection(self, step, native):
        with self._operands() as build:
            left, right = build(native["left"]), build(native["right"])
            value = intersection_number(left, right, certificate=step.get("certificate", False))
        return value, value._data

    def _relations(self, step, native):
        with self._operands() as build:
            classes = [build(spec) for spec in native["classes"]]
            value = class_relations(classes, certificate=step.get("certificate", False))
        return value, value._data


def _single_value(ring, steps, outcomes):
    """The value of a request whose complete steps build one value, or None."""
    if not steps:
        return ring
    if len(outcomes) != len(steps) or any(outcome.error is not None for outcome in outcomes):
        return None
    action = steps[0]["action"]
    if action not in _VALUE_ACTIONS:
        return None
    for step in steps[1:]:
        if action != "multiplication" or step["action"] not in _EVIDENCE_ACTIONS or step["operator"] != 0:
            return None
    return outcomes[0].value


def replay(request):
    """Run a jacobian-ring request in a fresh coordinate space, every step in order.

    A request whose steps build one value returns it: no steps give the ring, one
    step its value, and a multiplication followed by operator_rank and
    operator_matrix steps on operator 0 the operator with that evidence. Any other
    request, or one with a failed step, returns a JacobianExperiment with one
    result or error per step, as the command line reports them.

    The request's seconds covers the preparation and every step together, as
    in a native experiment: the kernel keeps the deadline of the preparation
    with the new context and runs each step under it. A fresh replay starts
    the recorded allowance anew. Values used after the replay returns run
    without that deadline.
    """
    from .algebra import _request
    from .session_algebra import polynomial
    checked = _request(request)
    names, operands = checked["ring"]["variables"], checked["operands"]
    steps = operands["steps"]
    rows = [_step_rows(step, names) for step in steps]
    space = _CoordinateSpace.named(names, order=checked["ring"]["order"],
                                   grading=tuple(map(integer_from_decimal, checked["ring"].get("grading", ()))))
    ring = jacobian_ring(polynomial(operands["polynomial"], ring=space), seconds=operands.get("seconds"),
                         compute=checked.get("compute", "auto"))
    with ring._context.within_budget():
        outcomes, elapsed = _timed(_Replay(ring).run, steps=steps, rows=rows)
    value = _single_value(ring, steps, outcomes)
    if value is not None:
        return value
    result = JacobianExperiment(ring, checked, outcomes)
    result._timing = (elapsed, "experiment")
    return result


class JacobianExperiment(_CohomologyValue):
    """The results of the steps of a replayed jacobian-ring request, in order, with the values they built."""
    _workspace_label = "Jacobian ring experiment"
    _fields = _CohomologyValue._fields | {"summary", "steps", "values", "complete"}

    def __init__(self, ring, request, outcomes):
        self.jacobian_ring = ring
        self._request = request
        self._outcomes = tuple(outcomes)

    @property
    def summary(self):
        return _present(deepcopy(self.jacobian_ring._summary), self.variables)

    @cached_property
    def _presented(self):
        ring = self._request["ring"]
        return tuple(_present_step(o.action, {"result": o.result} if o.error is None else {"error": o.error}, ring)
                     for o in self._outcomes)

    @property
    def steps(self):
        """One record per step that ran, {"result": ...} or {"error": {"code", "message"}}, as at the command line."""
        return deepcopy(self._presented)

    @property
    def values(self):
        """The value that each step that ran built or acted on; None for a failed step or one without a value."""
        return tuple(outcome.value for outcome in self._outcomes)

    @property
    def complete(self):
        """Whether every step ran and succeeded."""
        return (len(self._outcomes) == len(self._request["operands"]["steps"])
                and all(outcome.error is None for outcome in self._outcomes))

    def _steps(self):
        return deepcopy(self._request["operands"]["steps"])

    @cached_property
    def _record(self):
        # A snapshot of the run: the request and the result of every step as it ran.
        from .algebra_replay import make_replay
        request = self._request
        result = {"type": "jacobian-ring", "ring": dict(request["ring"]), "summary": self.summary,
                  "steps": list(self.steps)}
        return {"status": "ok", "operation": OPERATION, "result": result, "execution": _execution(*self._timing),
                "replay": make_replay(request, request["operands"])}

    def __repr__(self):
        failed = [outcome for outcome in self._outcomes if outcome.error is not None]
        return (f"jacobian-ring experiment on {self.jacobian_ring.equation} = 0: {len(self._outcomes)} of "
                f"{len(self._request['operands']['steps'])} steps ran, {len(failed)} failed")
