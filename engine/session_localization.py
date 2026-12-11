"""Live local rings, their canonical maps and fractions over QQ or a finite field."""

from dataclasses import dataclass
from functools import cached_property
from fractions import Fraction

from .kernel_json import kernel_json
from .polynomial import integer_text, rational_text
from .session_algebra import Ideal, PresentedIdeal, polynomial
from .session_polynomial import Polynomial, QQ, _Coordinates, _RingIdeals
from .session_quotient import QuotientElement, QuotientRing
from .session_presentation import IdealProperties, ParentOrder, cached_computation, ideal_from_rows, reduction_rows
from .session_polynomial import _CoordinateSpace, _NumberField


class _LocalValue:
    def session_attribute(self, name):
        if name in self._fields:
            return getattr(self, name)
        raise AttributeError(f"{type(self).__name__} has no field {name!r}.")

    def __deepcopy__(self, memo):
        return self


@dataclass(frozen=True)
class LocalizationRule(_LocalValue):
    kind: str
    primes: tuple = ()
    element: object = None
    _fields = {"kind", "primes", "element"}


def at_primes(*primes):
    """Return the localization rule that inverts elements outside every listed prime.

    >>> A = ring("x")
    >>> L = ring(A, localization=at_primes(A.ideal(x), A.ideal(x-1)))
    >>> L.map(x+1).unit  # True

    Docs: docs/tutorial/rings.md#ring-presentations-and-ideal-properties
    """
    if len(primes) == 1 and isinstance(primes[0], (list, tuple)):
        primes = tuple(primes[0])
    if not primes or not all(isinstance(p, (Ideal, PresentedIdeal)) for p in primes):
        raise ValueError("Supply at least one prime ideal.")
    if any(p.parent is not primes[0].parent for p in primes):
        raise ValueError("The primes must belong to the same ring.")
    return LocalizationRule("at_primes", primes)


def invert(element):
    """Return the localization rule that inverts the powers of a ring element.

    >>> A = ring("x")
    >>> L = ring(A, localization=invert(x))
    >>> L.map(x).unit  # True

    Docs: docs/tutorial/rings.md#ring-presentations-and-ideal-properties
    """
    if not isinstance(element, (Polynomial, QuotientElement, int, Fraction)):
        raise ValueError("Supply a scalar or a ring element to invert.")
    return LocalizationRule("invert", element=element)


def total_fractions():
    """Return the localization rule that inverts all nonzerodivisors.

    >>> A = ring("x")
    >>> K = ring(A, localization=total_fractions())
    >>> K.fraction(1,x) * K.map(x) == 1  # True

    Docs: docs/tutorial/rings.md#ring-presentations-and-ideal-properties
    """
    return LocalizationRule("total_fractions")


@dataclass(frozen=True, eq=False, repr=False)
class LocalRing(_LocalValue, _RingIdeals):
    """A localized presentation and its canonical map from the immediate domain."""

    prime: Ideal | PresentedIdeal | None
    _ambient_relations: Ideal | PresentedIdeal | None
    domain: object
    _rule: LocalizationRule | None = None
    _quotient_by: object = None
    _fields = _RingIdeals._ring_fields | {
        "prime",
        "domain",
        "ambient",
        "coeffs",
        "variables",
        "coordinates",
        "map",
        "fraction",
        "ideal",
    }

    @property
    def ambient(self):
        return self.domain.ambient

    @property
    def coeffs(self):
        return self.ambient.coeffs

    @property
    def names(self):
        return self.ambient.names

    @property
    def order(self):
        return getattr(self.domain, "_monomial_order", self.domain.order)

    @cached_property
    def grading(self):
        weights = self.domain.grading
        if self._quotient_by is not None:
            return weights if not any(weights) or self._quotient_by.is_homogeneous else (0,) * len(weights)
        if any(weights) and self.localization.kind == "invert":
            if self.domain.ideal(self.localization.element).is_homogeneous:
                return weights
        return (0,) * len(weights)

    @property
    def variables(self):
        return self.coordinates

    @cached_property
    def localization(self):
        return self._rule or at_primes(self.prime)

    @property
    def relation_ideal(self):
        return self._ambient_relations if self._ambient_relations is not None else self.domain.relation_ideal

    @cached_property
    def coordinates(self):
        return _Coordinates(self, (self.map(v) for v in self.domain.coordinates))

    @cached_property
    @cached_computation("map")
    def map(self):
        return LocalizationMap(self.domain, self)

    def __repr__(self):
        if self._quotient_by is not None:
            return f"({self.domain})/({', '.join(map(str, self._quotient_by.generators)) or '0'})"
        if self._rule is not None:
            rule = self._rule
            if rule.kind == "invert":
                return f"({self.domain})[1/({rule.element})]"
            if rule.kind == "total_fractions":
                return f"total fractions of {self.domain}"
            return f"({self.domain}) localized at {rule.primes}"
        return f"({self.domain}) localized at ({', '.join(map(str, self.prime.generators)) or '0'})"

    @cached_property
    def _presentation(self):
        if self._quotient_by is not None:
            return dict(self.domain._presentation, quotient_relations=tuple(map(str, self.relation_ideal.generators)))
        rule = self.localization
        relations = reduction_rows(self.relation_ideal)
        names = self.names
        if isinstance(self.coeffs, _NumberField):
            field = {"kind":"rational"}
            names = (*names,self.coeffs.parameter.name)
            coefficient_relations = (str(self.coeffs.minimal_polynomial),)
        else:
            field = self.coeffs.declaration
            coefficient_relations = ()
        presentation = dict(coefficient_field=field, variables=names, order=self.order,
                            relations=(*relations, *coefficient_relations))
        if coefficient_relations:
            presentation.update(coefficient_axis=True, modulus=coefficient_relations[0])
        if rule.kind == "at_primes":
            primes = []
            for prime in rule.primes:
                lifted = prime.parent is self.domain and self.domain is not self.ambient
                base = presentation["relations"] if lifted else coefficient_relations
                primes.append((*base, *reduction_rows(prime)))
            presentation["primes"] = primes
        elif rule.kind == "invert":
            presentation.update(kind="invert", element=self._representative_text(rule.element))
        else:
            presentation["kind"] = "total"
        return presentation

    @cached_property
    def _contracted_relations(self):
        return self._request(action="contract", generators=[])

    def _request(self, **operands):
        return kernel_json("atlas_prime_resolution", "localization", **self._presentation, **operands)

    def _representative_text(self, value):
        if type(value) is int:
            return integer_text(value)
        if isinstance(value, Fraction):
            return rational_text(value)
        if isinstance(value, QuotientElement) and value.parent is self.domain:
            return str(value.representative)
        if isinstance(value, Polynomial) and (
            value.parent is self.domain or value.parent is self.ambient or value.parent is self.coeffs
        ):
            return str(value)
        raise ValueError("Supply a scalar or a representative in this local ring's presentation.")

    def _pair(self, value):
        if isinstance(value, LocalFraction):
            if value.parent is not self:
                raise ValueError("The fractions belong to different local rings.")
            return [value._numerator, value._denominator]
        return [self._representative_text(value), "1"]

    def _apply(self, **operands):
        result = self._request(**operands)
        if isinstance(result, bool):
            return result
        return LocalFraction(self, result["numerator"], result["denominator"], result["unit"], result["zero"])

    def fraction(self, numerator, denominator=1):
        """Return a fraction of ambient representatives in this local ring."""
        if isinstance(numerator, LocalFraction) or isinstance(denominator, LocalFraction):
            return self._apply(action="divide", left=self._pair(numerator), right=self._pair(denominator))
        return self._apply(
            action="fraction",
            left=[self._representative_text(numerator), self._representative_text(denominator)],
        )


@dataclass(frozen=True, eq=False, repr=False)
class LocalizationMap(_LocalValue):
    """The canonical map A → A_P with its actual source and target parents."""

    domain: object
    codomain: LocalRing
    _fields = {"domain", "codomain", "images", "kernel", "compute_kernel"}

    @property
    def kernel(self):
        return vars(self).get("_kernel")

    @cached_computation("_kernel")
    def compute_kernel(self):
        """Return and cache the contraction of zero to the domain.

        >>> A = ring("x")
        >>> L = ring(A, localization=invert(x))
        >>> L.map.compute_kernel().parent == A  # True

        Docs: docs/tutorial/rings.md#ring-presentations-and-ideal-properties
        """
        if self.codomain._quotient_by is not None:
            return self.codomain._quotient_by
        rows = self.codomain._contracted_relations
        return ideal_from_rows(self.domain, rows)

    @property
    def images(self):
        return self.codomain.coordinates

    def __call__(self, value):
        if isinstance(value, LocalFraction) and value.parent is self.domain:
            return self.codomain._apply(action="fraction", left=[value._numerator, value._denominator])
        if isinstance(value, (Ideal, PresentedIdeal, LocalIdeal)):
            if value.parent is not self.domain:
                raise ValueError("This ideal belongs to a different source ring.")
            source = value if self.codomain._ambient_relations is None else None
            return LocalIdeal(self.codomain, tuple(self(g) for g in value.generators), value.order, source)
        if isinstance(value, (Polynomial, QuotientElement)) and value.parent not in (
            self.domain,
            self.codomain.coeffs,
        ):
            raise ValueError("This element belongs to a different source ring.")
        return self.codomain.fraction(value)

    def __repr__(self):
        return f"localization map({self.domain} → {self.codomain})"


@dataclass(frozen=True, eq=False, repr=False)
class LocalFraction(_LocalValue):
    parent: LocalRing
    _numerator: str
    _denominator: str
    unit: bool
    _zero: bool
    _fields = {"parent", "numerator", "denominator", "unit"}

    @cached_property
    def numerator(self):
        return polynomial(self._numerator, ring=self.parent.ambient)

    @cached_property
    def denominator(self):
        return polynomial(self._denominator, ring=self.parent.ambient)

    def __repr__(self):
        return f"({self._numerator})/({self._denominator})"

    def __bool__(self):
        return not self._zero

    def _binary(self, action, other, reverse=False):
        a, b = (other, self) if reverse else (self, other)
        return self.parent._apply(action=action, left=self.parent._pair(a), right=self.parent._pair(b))

    def __eq__(self, other):
        if isinstance(other, LocalFraction) and other.parent is not self.parent:
            return False
        if not isinstance(other, (int, Fraction, Polynomial, QuotientElement, LocalFraction)):
            return False
        return self._binary("equal", other)

    def __add__(self, other):
        return self._binary("add", other)

    __radd__ = __add__

    def __sub__(self, other):
        return self._binary("subtract", other)

    def __rsub__(self, other):
        return self._binary("subtract", other, True)

    def __mul__(self, other):
        return self._binary("multiply", other)

    __rmul__ = __mul__

    def __truediv__(self, other):
        return self._binary("divide", other)

    def __rtruediv__(self, other):
        return self._binary("divide", other, True)

    def __neg__(self):
        return self._binary("subtract", 0, True)

    def __pos__(self):
        return self

    def __pow__(self, exponent):
        if type(exponent) is not int:
            raise ValueError("Use an integer exponent for a local fraction.")
        return self.parent._apply(action="power", left=self.parent._pair(self), exponent=integer_text(exponent))


@dataclass(frozen=True, eq=False, repr=False)
class LocalIdeal(_LocalValue, IdealProperties):
    """An ordered ideal presentation by fractions in one live local ring."""

    parent: LocalRing
    generators: tuple[LocalFraction, ...]
    order: str = ParentOrder()
    # Extension from R retains I and its live quotient parent for Z.ideal and Z.stalk.
    _ambient_source: Ideal | PresentedIdeal | None = None
    _fields = IdealProperties._property_fields | {"parent", "generators", "order", "prime", "coeffs", "contains", "quotient_ring"}

    def contains(self, element):
        """Return whether the element belongs to this localized ideal.

        >>> A = ring("x")
        >>> L = ring(A, localization=invert(x))
        >>> L.ideal(L.map(x)).contains(1)  # True

        Docs: docs/tutorial/rings.md#ring-presentations-and-ideal-properties
        """
        numerator, _ = self.parent._pair(element)
        return self._predicate("contains", polynomial=numerator)

    def __eq__(self, other):
        if not isinstance(other, LocalIdeal) or self.parent is not other.parent:
            return False
        return self.parent._request(action="ideal-equal", generators=[f._numerator for f in self.generators],
                                    other_generators=[f._numerator for f in other.generators])

    def _predicate(self, action, **operands):
        if action == "homogeneous" and isinstance(self.parent.coeffs, _NumberField):
            operands["grading"] = (*operands["grading"], "0")
        return self.parent._request(action=action, generators=[f._numerator for f in self.generators], **operands)

    @cached_property
    def quotient_ring(self):
        return quotient_local_ideal(self)

    def __post_init__(self):
        if self.order not in ("lex", "grevlex"):
            raise ValueError("Choose lex or grevlex for the ambient ideal presentation.")
        if any(f.parent is not self.parent for f in self.generators):
            raise ValueError("These generators belong to different local rings.")

    @property
    def prime(self):
        return self.parent.prime

    @property
    def coeffs(self):
        return self.parent.coeffs

    def __repr__(self):
        return f"ideal({', '.join(map(str, self.generators))}) in {self.parent}"

    def resolution_source(self):
        """Serialize quotient relations and ordered fractions for the native germ verifier."""
        defining = self.parent._ambient_relations
        equations = []
        presentation = {"denominators": [f._denominator for f in self.generators]}
        if defining is not None:
            equations.extend(map(str, defining.generators))
            presentation.update(relation_count=len(equations), quotient_order=defining.order)
        equations.extend(f._numerator for f in self.generators)
        return equations, presentation

    @classmethod
    def from_record(cls, prime, equations, presentation, order):
        from .session_algebra import ideal

        count = presentation.get("relation_count", 0)
        defining = None
        if "relation_count" in presentation:
            defining = ideal(*equations[:count], ring=prime.parent, order=presentation["quotient_order"])
        parent = localized_ring(prime, modulo=defining)
        fractions = tuple(parent.fraction(n, polynomial(d, ring=prime.parent))
                          for n, d in zip(equations[count:], presentation["denominators"], strict=True))
        return cls(parent, fractions, order)


def localized_ring(prime, *, modulo=None):
    """Return the local ring at a prime of a polynomial ring or its specified quotient.

    >>> R = ring("x", "y", coeffs=QQ)
    >>> P = ideal(x)
    >>> L = localized_ring(P)
    >>> L.fraction(1,y) * L.map(y) == 1  # True

    Docs: docs/thematic/prime-resolution.md#resolve-at-a-prime
    """
    if isinstance(prime, (list, tuple)) or isinstance(prime, (Ideal, PresentedIdeal)) and prime.parent.has_relations:
        rule = at_primes(prime)
        base = rule.primes[0].parent if modulo is None else modulo.quotient_ring
        return construct_localization(base, rule)
    if not isinstance(prime, (Ideal, PresentedIdeal)) or prime.parent.has_relations:
        raise ValueError("Supply the prime as an ideal in its ambient polynomial ring.")
    if modulo is not None and (
        not isinstance(modulo, (Ideal, PresentedIdeal)) or modulo.parent is not prime.parent
    ):
        raise ValueError("The prime and defining ideal must belong to the same ambient polynomial ring.")
    cache = vars(prime).get("_localizations", {})
    if modulo in cache:
        return cache[modulo]
    domain = prime.parent
    if modulo is not None:
        domain = modulo.quotient_ring
        if domain.coeffs.characteristic:
            domain = vars(modulo).setdefault("_coordinate_ring", domain)
    value = LocalRing(prime, modulo, domain)
    value._request()
    return vars(prime).setdefault("_localizations", {}).setdefault(modulo, value)


def construct_localization(domain, rule, *, fresh=False):
    if not isinstance(rule, LocalizationRule) or not isinstance(domain, (_CoordinateSpace, QuotientRing)):
        raise ValueError("Supply a polynomial or quotient ring and a localization rule.")
    if type(fresh) is not bool:
        raise ValueError("fresh must be True or False.")
    if rule.kind == "at_primes":
        if rule.primes[0].parent is not domain and rule.primes[0].parent is not domain.ambient:
            raise ValueError("The primes must belong to the specified domain or its ambient ring.")
        if len(rule.primes) == 1 and rule.primes[0].parent is domain and domain is domain.ambient and not fresh:
            return localized_ring(rule.primes[0])
    if rule.kind == "invert" and getattr(rule.element, "parent", domain) not in (domain, domain.coeffs):
        raise ValueError("The element to invert belongs to a different ring.")
    element = rule.element
    text = integer_text(element) if type(element) is int else rational_text(element) if isinstance(element, Fraction) else str(element)
    key = (rule.kind, tuple(id(p) for p in rule.primes), text)
    cache = vars(domain).setdefault("_local_ring_cache", {})
    if not fresh and key in cache:
        return cache[key]
    prime = rule.primes[0] if len(rule.primes) == 1 else None
    if prime is not None and prime.parent is not domain.ambient:
        rows = (*map(str,domain.relation_ideal.generators), *map(str,prime.generators))
        prime = ideal_from_rows(domain.ambient,rows)
    value = LocalRing(prime, None if domain is domain.ambient else domain.relation_ideal, domain, rule)
    value._request()
    return value if fresh else cache.setdefault(key, value)

def quotient_local_ideal(ideal, *, fresh=False):
    base = ideal.parent
    relations = base.ambient.ideal(*base.relation_ideal.generators, *(f.numerator for f in ideal.generators))
    result = LocalRing(base.prime, relations, base, base.localization, ideal)
    result._request()
    return result if fresh else vars(ideal).setdefault("quotient_ring", result)


def replay_localization(domain, parameters):
    """Rebuild the live parent of a saved localized computation."""
    kind = parameters.get("kind")
    if kind == "invert":
        rule = invert(polynomial(parameters["element"], ring=domain))
    elif kind == "total":
        rule = total_fractions()
    else:
        primes = parameters.get("primes", [parameters.get("prime", [])])
        rule = at_primes(*(ideal_from_rows(domain.ambient, rows) for rows in primes))
    localized = construct_localization(domain, rule)
    if "quotient_relations" in parameters:
        generators = (localized.fraction(polynomial(row, ring=domain.ambient))
                      for row in parameters["quotient_relations"])
        return localized.ideal(*generators).quotient_ring
    return localized
