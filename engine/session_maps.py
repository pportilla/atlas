"""Explicit homomorphisms of Atlas rings with chosen generator images."""
from dataclasses import dataclass
from fractions import Fraction
from functools import cached_property

from .session_algebra import Ideal, PresentedIdeal, ideal, _polynomial
from .session_polynomial import Polynomial, QQ, _CoordinateSpace
from .session_presentation import cached_computation
from .session_pullback import _ChartSpace
from .session_quotient import QuotientElement, QuotientRing


def _element(parent, value):
    if isinstance(parent, QuotientRing):
        if isinstance(value, QuotientElement) and value.parent is parent:
            return value
        scalar = type(value) is int or isinstance(value, Fraction)
        if scalar or (isinstance(value, Polynomial) and value.parent is QQ):
            return parent(value)
        raise ValueError("Use a residue class of the specified quotient ring. "
                         "Apply its projection to an ambient polynomial first.")
    return _polynomial(value, parent)


def _representative(element):
    return element.representative if isinstance(element, QuotientElement) else element


@dataclass(frozen=True, eq=False)
class RingHomomorphism:
    domain: _CoordinateSpace | QuotientRing
    codomain: _CoordinateSpace | QuotientRing
    _images: tuple | None = None
    _identity: bool = False
    _quotient_ideal: object = None
    _fields = {"domain", "codomain", "images", "kernel", "compute_kernel"}

    @property
    def images(self):
        return self.codomain.variables if self._images is None else self._images

    def __deepcopy__(self, memo):
        return self

    @property
    def kernel(self):
        return vars(self).get("_kernel")

    @cached_computation("_kernel")
    def compute_kernel(self):
        """Return and cache the kernel as an ideal in the domain.

        >>> A = ring("x")
        >>> A.map.compute_kernel().parent == A  # True

        Docs: docs/tutorial/rings.md#ring-presentations-and-ideal-properties
        """
        if self._identity:
            return self.domain.relation_ideal
        if self._quotient_ideal is not None:
            return self._quotient_ideal
        from .session_presentation import presentation_request, ideal_from_rows
        target = self.codomain
        names, images = self.domain.names, tuple(map(str, self.images))
        if self.domain.coeffs is target.coeffs and hasattr(target.coeffs, "minimal_polynomial"):
            parameter = target.coeffs.parameter.name
            names, images = (*names, parameter), (*images, parameter)
        rows = presentation_request(target, "kernel", images=images, source_variables=names)
        return ideal_from_rows(self.domain, rows)

    def session_attribute(self, name):
        if name in self._fields:
            return getattr(self, name)
        raise AttributeError(f"A ring homomorphism has no Atlas field {name!r}.")

    def __repr__(self):
        if self._images is None:
            return f"canonical map({self.domain} → {self.codomain})"
        return f"hom({self.domain} → {self.codomain}, images={self.images})"

    @cached_property
    def _substitutions(self):
        source = self.domain.ambient if isinstance(self.domain, QuotientRing) else self.domain
        return {generator: _representative(image)._value
                for generator, image in zip(source.generators, self.images)}

    def _apply_representative(self, polynomial):
        target = self.codomain
        if target.coeffs.characteristic:
            return target.coeffs.substitute(polynomial, target, self.images)
        value = polynomial._value.xreplace(self._substitutions)
        if isinstance(target, QuotientRing):
            return target(Polynomial(target.ambient, value))
        return Polynomial(target, value)

    def __call__(self, value):
        if self._identity and getattr(value, "parent", None) is self.domain:
            return value
        if isinstance(value, (Ideal, PresentedIdeal)):
            if value.parent is not self.domain:
                raise ValueError("This ideal belongs to a different source ring.")
            images = tuple(self(g) for g in value.generators)
            if isinstance(self.codomain, _CoordinateSpace) and self.codomain.has_relations:
                return PresentedIdeal(self.codomain, images, self.codomain._monomial_order)
            return ideal(*images, ring=self.codomain)
        element = _element(self.domain, value)
        return self._apply_representative(_representative(element))


def hom(domain, codomain, *, images):
    """Construct a coefficient-preserving homomorphism from the ordered images of the domain generators.

    Pass live rings and give each image in the codomain. For a quotient or a rational
    graph chart, its defining relations must vanish under the map. Call the map on
    a domain element to substitute all images simultaneously. Charts over algebraic
    coefficient fields can serve as targets. Maps from them need a choice of
    coefficient-field embedding. Finite-field maps fix their shared coefficient field.

    >>> x, y = coordinates("x", "y")
    >>> u, v, w = coordinates("u", "v", "w")
    >>> phi = hom(x.parent, u.parent, images=(u, w))
    >>> phi(x*y + 1) == u*w + 1  # True
    """
    rings = (_CoordinateSpace, QuotientRing)
    if not isinstance(domain, rings) or not isinstance(codomain, rings):
        raise TypeError("Pass live parent rings as the domain and codomain of hom.")
    if domain.coeffs.characteristic or codomain.coeffs.characteristic:
        if domain.coeffs is not codomain.coeffs:
            raise ValueError("A map between these rings requires the same finite coefficient field.")
    elif domain.coeffs is not QQ and domain.coeffs is not codomain.coeffs:
        raise ValueError("Maps from a chart over an algebraic coefficient field require "
                         "a choice of coefficient-field embedding. Currently hom accepts domains over QQ.")
    relations = ()
    if isinstance(domain, QuotientRing):
        relations = domain.relations
    elif domain.has_relations:
        if not isinstance(domain, _ChartSpace):
            raise ValueError("The domain must provide its defining relations.")
        relations = domain.presentation_relations
    if not isinstance(images, (tuple, list)) or len(images) != len(domain.names):
        raise ValueError("Supply one image per domain generator in declaration order, as a tuple or list.")
    mapping = RingHomomorphism(domain, codomain, tuple(_element(codomain, image) for image in images))
    for relation in relations:
        if _representative(mapping._apply_representative(relation)):
            raise ValueError(f"The images do not annihilate the domain relation {relation}.")
    return mapping
