"""Live finite coefficient fields and polynomial transport to the native kernel."""
from copy import deepcopy
from dataclasses import dataclass
from functools import cached_property
from weakref import WeakValueDictionary

from . import native_polynomial as native
from .kernel_json import kernel_json
from .polynomial import integer_from_decimal, integer_text, native_expression_source
from .session_polynomial import Polynomial, _CoordinateSpace


def _integer(value):
    return integer_from_decimal(value) if isinstance(value, str) else value


@dataclass(frozen=True, eq=False, repr=False, init=False)
class FiniteField(_CoordinateSpace):
    """The coefficient ring with zero geometric coordinates in its own presentation."""

    characteristic: int = 0
    degree: int = 1
    order: int = 0
    _fields = _CoordinateSpace._fields | {"degree", "order", "characteristic"}

    def __init__(self, declaration):
        super().__init__((), coeffs=self)
        object.__setattr__(self, "_declaration", deepcopy(declaration))
        for key in ("characteristic", "order", "degree"):
            default = 1 if key == "degree" else declaration["characteristic"]
            object.__setattr__(self, key, _integer(declaration.get(key, default)))

    @property
    def declaration(self):
        return deepcopy(self._declaration)

    def __repr__(self):
        return f"GF({integer_text(self.order)})"

    def declaration_source(self):
        return repr(self)

    def _request(self, operation, generators, **arguments):
        return kernel_json("atlas_prime_field", operation, characteristic=integer_text(self.characteristic),
                           coefficient_field=self._declaration, variables=[g.name for g in generators], **arguments)

    def _row(self, operation, parent, **arguments):
        row = self._request(operation, parent.generators, order=parent._monomial_order, **arguments)
        return native.from_row(parent.polynomial_generators, row)

    def reduce(self, value, generators):
        row = self._request("reduce", generators, row=native.row(generators, value))
        return native.from_row(generators, row)

    def chart_remainder(self, value, parent):
        return self._row("chart_remainder", parent, row=native.row(parent.polynomial_generators, value),
                         basis=parent.prime_chart_basis)

    def chart_basis(self, parent):
        return self._request("chart_basis", parent.generators, relations=parent.ambient_equations, order=parent._monomial_order)

    def polynomial(self, source, parent):
        source = native_expression_source(source, parent.names)
        options = {"basis": parent.prime_chart_basis} if parent.has_relations else {}
        value = self._row("parse", parent, source=source, **options)
        return Polynomial(parent, value, _reduced_in=parent if options else self)

    def substitute(self, polynomial, target, images):
        value = self._row("substitute", target,
                          row=native.row(polynomial.parent.polynomial_generators, polynomial._value),
                          images=[str(image) for image in images],
                          **({"basis": target.prime_chart_basis} if target.has_relations else {}))
        return Polynomial(target, value, _reduced_in=target if target.has_relations else self)

    def multiplicity(self, parent, value, factor):
        generators = parent.polynomial_generators
        order = self._request("multiplicity", parent.generators, row=native.row(generators, value),
                              factor=native.row(generators, factor))
        return integer_from_decimal(order)


@dataclass(frozen=True, eq=False, repr=False, init=False)
class PrimeField(FiniteField):
    """The prime field of the specified characteristic."""

    def __init__(self, characteristic, *, _declaration=None):
        if _declaration is None:
            _declaration = kernel_json("atlas_prime_field", "declare", order=integer_text(characteristic), generator="a")
        if _declaration["kind"] != "prime":
            raise ValueError("A prime field requires a prime characteristic.")
        super().__init__(_declaration)


@dataclass(frozen=True, eq=False, repr=False, init=False)
class FiniteExtensionField(FiniteField):
    """A finite field with a named root of its monic irreducible modulus."""

    _fields = FiniteField._fields | {"generator", "modulus"}

    def __init__(self, declaration):
        super().__init__(declaration)
        object.__setattr__(self, "parameter", native.Dummy(declaration["generator"]))
        object.__setattr__(self, "modulus", tuple(map(_integer, declaration["modulus"])))

    def declaration_source(self):
        coefficients = ", ".join(map(integer_text, self.modulus))
        return f"GF({integer_text(self.order)}, name={self.parameter.name!r}, modulus=[{coefficients}])"

    @cached_property
    def generator(self):
        return Polynomial(self, self.parameter, _reduced_in=self)

    def reduce(self, value, generators):
        row = self._request("reduce", generators[:-1], row=native.row(generators, value))
        return native.from_row(generators, row)


_fields = WeakValueDictionary()


def GF(p, *, name="a", modulus=None):
    """Return a finite coefficient field of the given prime-power order.

    >>> K = GF(4)
    >>> a = K.generator
    >>> a^2 + a + 1 == 0  # True
    >>> R = ring("x", "y", coeffs=K)
    >>> (a*x + y).parent == R  # True

    Docs: docs/reference/rings.md#finite-extension-fields-and-their-polynomial-rings
    """
    if type(p) is not int or not isinstance(name, str):
        raise ValueError("GF requires an integer order and a generator name.")
    if modulus is not None:
        if not isinstance(modulus, (list, tuple)) or any(type(c) is not int for c in modulus):
            raise ValueError("Supply the modulus as an ordered list of integer coefficients, constant first.")
        modulus = tuple(modulus)
    requested = (p, name, modulus)
    field = _fields.get(requested)
    if field is None:
        declaration = kernel_json("atlas_prime_field", "declare", order=integer_text(p), generator=name,
                                  modulus=None if modulus is None else list(map(integer_text, modulus)))
        canonical = (p, name, tuple(map(_integer, declaration["modulus"])) if "modulus" in declaration else None)
        field = _fields.get(canonical)
        if field is None:
            value = FiniteExtensionField(declaration) if "modulus" in declaration else PrimeField(p, _declaration=declaration)
            field = _fields.setdefault(canonical, value)
        _fields[requested] = field
    return field


def archived_field(declaration):
    if not isinstance(declaration, dict):
        raise ValueError("Invalid finite coefficient field.")
    if declaration.get("kind") == "finite_extension":
        try:
            field = GF(_integer(declaration["order"]), name=declaration["generator"],
                       modulus=tuple(map(_integer, declaration["modulus"])))
        except (KeyError, TypeError) as error:
            raise ValueError("Incomplete finite-field presentation.") from error
        if field.declaration != declaration:
            raise ValueError("Inconsistent finite-field presentation.")
        return field
    if declaration.get("kind") != "prime":
        raise ValueError("Unknown finite coefficient field.")
    if set(declaration) != {"kind", "characteristic"}:
        raise ValueError("Invalid prime-field presentation.")
    field = GF(_integer(declaration["characteristic"]))
    if not isinstance(field, PrimeField):
        raise ValueError("A prime field requires a prime characteristic.")
    return field
