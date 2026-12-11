"""Live local rings, their canonical maps and fractions over QQ or a finite field."""

from dataclasses import dataclass
from functools import cached_property
from fractions import Fraction

from .kernel_json import kernel_json
from .polynomial import integer_text, rational_text
from .session_algebra import Ideal, PresentedIdeal, polynomial
from .session_polynomial import Polynomial, QQ, _Coordinates
from .session_quotient import QuotientElement


class _LocalValue:
    def session_attribute(self, name):
        if name in self._fields:
            return getattr(self, name)
        raise AttributeError(f"{type(self).__name__} has no field {name!r}.")

    def __deepcopy__(self, memo):
        return self


@dataclass(frozen=True, eq=False, repr=False)
class LocalRing(_LocalValue):
    """The localization of domain at the image of an ambient prime."""

    prime: Ideal | PresentedIdeal
    defining_ideal: Ideal | PresentedIdeal | None
    domain: object
    _fields = {
        "prime",
        "domain",
        "ambient",
        "coeffs",
        "variables",
        "coordinates",
        "map",
        "fraction",
        "defining_ideal",
    }

    @property
    def ambient(self):
        return self.prime.parent

    @property
    def coeffs(self):
        return self.ambient.coeffs

    @property
    def variables(self):
        return self.ambient.variables

    @cached_property
    def coordinates(self):
        return _Coordinates(self, (self.map(v) for v in self.domain.coordinates))

    @cached_property
    def map(self):
        return LocalizationMap(self.domain, self)

    def __repr__(self):
        return f"({self.domain}) localized at ({', '.join(map(str, self.prime.generators)) or '0'})"

    @cached_property
    def _presentation(self):
        return dict(
            coefficient_field=self.coeffs.declaration,
            variables=self.variables,
            prime=tuple(map(str, self.prime.generators)),
            relations=() if self.defining_ideal is None else tuple(map(str, self.defining_ideal.generators)),
        )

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
        return self._apply(
            action="fraction",
            left=[self._representative_text(numerator), self._representative_text(denominator)],
        )


@dataclass(frozen=True, eq=False, repr=False)
class LocalizationMap(_LocalValue):
    """The canonical map A → A_P with its actual source and target parents."""

    domain: object
    codomain: LocalRing
    _fields = {"domain", "codomain", "images"}

    @property
    def images(self):
        return self.codomain.coordinates

    def __call__(self, value):
        if isinstance(value, (Ideal, PresentedIdeal)):
            if value.parent is not self.domain:
                raise ValueError("This ideal belongs to a different source ring.")
            source = value if self.codomain.defining_ideal is None else None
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
        return self.parent._apply(action="power", left=self.parent._pair(self), exponent=str(exponent))


@dataclass(frozen=True, eq=False, repr=False)
class LocalIdeal(_LocalValue):
    """An ordered ideal presentation by fractions in one live local ring."""

    parent: LocalRing
    generators: tuple[LocalFraction, ...]
    order: str
    # Extension from R retains I and its live quotient parent for Z.ideal and Z.stalk.
    _ambient_source: Ideal | PresentedIdeal | None = None
    _fields = {"parent", "generators", "order", "prime", "coeffs"}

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
        defining = self.parent.defining_ideal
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
    if not isinstance(prime, (Ideal, PresentedIdeal)) or prime.parent.has_relations:
        raise ValueError("Supply the prime as an ideal in its ambient polynomial ring.")
    if prime.coeffs is not QQ and not prime.coeffs.characteristic:
        raise ValueError("Localization requires a polynomial ring over QQ or a finite field.")
    if modulo is not None and (
        not isinstance(modulo, (Ideal, PresentedIdeal)) or modulo.parent is not prime.parent
    ):
        raise ValueError("The prime and defining ideal must belong to the same ambient polynomial ring.")
    cache = vars(prime).get("_localizations", {})
    if modulo in cache:
        return cache[modulo]
    domain = prime.parent
    if modulo is not None:
        if domain.coeffs is QQ:
            domain = modulo.quotient_ring
        else:
            from .session_pullback import _ChartSpace

            domain = vars(modulo).get("_coordinate_ring")
            if domain is None:
                domain = _ChartSpace(
                    prime.parent.generators,
                    coeffs=prime.coeffs,
                    has_relations=True,
                    ambient_equations=tuple(map(str, modulo.generators)),
                )
                vars(domain)["ambient"] = prime.parent
    value = LocalRing(prime, modulo, domain)
    value._request()
    if modulo is not None and domain.coeffs is not QQ:
        shared_domain = vars(modulo).setdefault("_coordinate_ring", domain)
        if shared_domain is not domain:
            value = LocalRing(prime, modulo, shared_domain)
    return vars(prime).setdefault("_localizations", {}).setdefault(modulo, value)
