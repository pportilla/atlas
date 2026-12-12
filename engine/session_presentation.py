"""Transport live ring presentations to the native ideal and map operations."""
from functools import cached_property, wraps
from threading import RLock

from .kernel_json import kernel_json
from .polynomial import integer_text


def cached_computation(key):
    """Serialize concurrent first requests and publish only successful computations."""
    def decorate(function):
        @wraps(function)
        def get(value):
            state = vars(value)
            if key not in state:
                lock = state.setdefault("_computation_lock", RLock())
                with lock:
                    if key not in state:
                        state[key] = function(value)
            return state[key]
        return get
    return decorate


def presentation_request(parent, action, **operands):
    from .session_polynomial import _NumberField
    relations = operands.pop("relations", None)
    if relations is None:
        relations = tuple(map(str, parent.relation_ideal.generators))
    names = parent.names
    if isinstance(parent.coeffs, _NumberField):
        modulus = str(parent.coeffs.minimal_polynomial)
        names = (*names,parent.coeffs.parameter.name)
        relations = (*relations,modulus)
        operands.update(coefficient_axis=True, modulus=modulus)
        if "grading" in operands:
            operands["grading"] = (*operands["grading"], "0")
        field = {"kind": "rational"}
    else:
        field = parent.coeffs.declaration
    return kernel_json("atlas_prime_resolution", "ring-presentation", action=action,
                       coefficient_field=field, variables=names, relations=relations, **operands)


def ideal_from_rows(parent, rows):
    from .session_algebra import polynomial
    return parent.ideal(*(polynomial(row, ring=parent) for row in rows))


def reduction_rows(ideal):
    """Serialize a previously computed basis, or the generators already supplied."""
    basis = vars(ideal).get("_standard_basis", ideal)
    return tuple(map(str, basis.generators))


class ParentOrder:
    """An ideal reads its order from its parent, including native-backed ideals.

    Older receipts can specify an independent order on a computed ideal.
    Retain that override only while replaying such a receipt.
    """
    def __get__(self, value, owner=None):
        if value is None:
            raise AttributeError("order")
        parent = value.parent
        return vars(value).get("_archived_order", getattr(parent, "_monomial_order", parent.order))

    def __set__(self, value, order):
        if self.__get__(value) != order:
            vars(value)["_archived_order"] = order


class IdealProperties:
    _property_fields = {"is_standard", "is_homogeneous", "standardize"}

    def __deepcopy__(self, memo):
        return self

    def _predicate(self, action, **operands):
        return presentation_request(self.parent, action, generators=tuple(map(str, self.generators)),
                                    order=self.order, **operands)

    @cached_property
    @cached_computation("is_standard")
    def is_standard(self):
        return self._predicate("standard")

    @cached_property
    @cached_computation("is_homogeneous")
    def is_homogeneous(self):
        return self._predicate("homogeneous", grading=tuple(map(integer_text, self.parent.grading)))

    def standardize(self):
        """Return a cached standard basis in this ideal's parent.

        >>> A = ring("x")
        >>> I = A.ideal(x^2, x)
        >>> I.standardize().is_standard  # True

        Docs: docs/tutorial/rings.md#ring-presentations-and-ideal-properties
        """
        return standardize(self)


def standardize(ideal, *, compute="auto"):
    """Return a cached standard basis of the ideal in its parent's monomial order.

    >>> A = ring("x", "y")
    >>> I = A.ideal(x*y-1, y^2)
    >>> standardize(I).is_standard  # True

    Docs: docs/tutorial/rings.md#ring-presentations-and-ideal-properties
    """
    from .session_algebra import PresentedIdeal
    from .session_localization import LocalIdeal
    if not isinstance(ideal, IdealProperties):
        raise TypeError("Pass an ideal or a Gröbner basis.")
    if compute not in ("auto", "cpu", "gpu"):
        raise ValueError("Choose auto, cpu or gpu.")
    if isinstance(ideal, (LocalIdeal, PresentedIdeal)):
        if compute == "gpu":
            raise ValueError("This ideal standardization currently requires cpu or auto.")
        return _default_basis(ideal)
    if compute == "auto":
        return _default_basis(ideal)
    # An explicit backend request needs its own execution receipt.
    basis = _compute_basis(ideal, compute)
    vars(ideal).setdefault("_standard_basis", basis)
    return basis


@cached_computation("_standard_basis")
def _default_basis(ideal):
    return _compute_basis(ideal, "auto")


def _compute_basis(ideal, compute):
    from .session_algebra import PresentedIdeal, _Basis, _calculate, polynomial
    from .session_localization import LocalIdeal

    if isinstance(ideal, _Basis) and compute == "auto":
        return ideal
    if isinstance(ideal, LocalIdeal):
        rows = ideal._predicate("standardize")
        basis = ideal.parent.ideal(*(polynomial(row, ring=ideal.parent.ambient) for row in rows))
    elif isinstance(ideal, PresentedIdeal):
        basis = ideal_from_rows(ideal.parent, ideal._predicate("standardize"))
    else:
        basis = _calculate("groebner", ideal, compute)
    vars(basis).update(is_standard=True, _standard_basis=basis)
    return basis
