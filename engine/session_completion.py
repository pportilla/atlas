"""Name completion for live Atlas sessions, without evaluating the input."""
from inspect import getattr_static, isroutine
from keyword import iskeyword

from .session_values import _RecordView


def _public_name(name):
    return isinstance(name, str) and name.isidentifier() and not name.startswith("_") and not iskeyword(name)


def _members(value):
    if isinstance(value, dict):
        return {name: isroutine(item) for name, item in value.items() if _public_name(name)}

    cls = value if isinstance(value, type) else type(value)
    if isinstance(value, _RecordView):
        names = {name: False for name in value._record if _public_name(name)}
        declared = value._members
    elif getattr_static(cls, "session_attribute", None) is not None:
        names = {}
        declared = getattr_static(cls, "_fields", ())
    else:
        return {}
    for name in declared:
        if _public_name(name):
            names[name] = callable(getattr_static(cls, name, None))
    return names


def _ring_member(ring, name, remaining):
    """Follow a public ring field without constructing maps, images or relations."""
    from .session_algebra import Ideal
    from .session_localization import LocalRing, LocalizationMap
    from .session_maps import RingHomomorphism
    from .session_polynomial import _Coordinates, _CoordinateSpace
    from .session_quotient import QuotientRing

    if name == "map":
        field = next(remaining, None)
        if field is None:
            return LocalizationMap if isinstance(ring, LocalRing) else RingHomomorphism
        if field == "codomain":
            return ring
        if field == "kernel":
            return getattr(vars(ring).get("map"), "kernel", None)
        if field != "domain":
            return None
        if isinstance(ring, LocalRing):
            return ring.domain
        if "_quotient_by" in vars(ring):
            return ring._quotient_by.parent
        # The canonical map of a polynomial ring or chart starts in its ambient ring.
        name = "ambient"
    if name == "ambient":
        while isinstance(ring, LocalRing):
            ring = ring.domain
        if isinstance(ring, QuotientRing):
            return ring.ambient
        if ring.has_relations:
            return vars(ring).get("ambient", _CoordinateSpace)
        return ring
    if name in ("coordinates", "variables") or isinstance(ring, QuotientRing) and name in ("gens", "generators"):
        field = next(remaining, None)
        if field is None:
            return _Coordinates
        return ring if field == "parent" else None
    if name == "relation_ideal":
        return vars(ring).get("relation_ideal", Ideal)
    if name == "coeffs":
        return ring.coeffs
    if name == "domain" and isinstance(ring, LocalRing):
        return ring.domain
    return None


def _saved_value(path, session):
    from .session_algebra import Ideal, PresentedIdeal
    from .session_localization import LocalFraction, LocalIdeal, LocalizationMap
    from .session_maps import RingHomomorphism
    from .session_polynomial import Polynomial, _Coordinates, _RingIdeals
    from .session_quotient import QuotientElement

    parts = path.split(".")
    if not all(_public_name(part) for part in parts):
        return None
    value = session.variables.get(parts[0], session.builtins.get(parts[0]))
    remaining = iter(parts[1:])
    for name in remaining:
        if isinstance(value, dict):
            value = value.get(name)
        elif isinstance(value, _RecordView) and type(value).session_attribute is _RecordView.session_attribute:
            # Follow an already stored public view, or a plain record entry.
            # Reading the instance dictionary avoids evaluating any property.
            if name in value._members and name in vars(value):
                value = vars(value)[name]
            else:
                value = value._record.get(name)
        elif isinstance(value, _RingIdeals):
            value = _ring_member(value, name, remaining)
        elif name == "parent" and isinstance(value, (Polynomial, QuotientElement, LocalFraction, Ideal,
                                                       PresentedIdeal, LocalIdeal, _Coordinates)):
            value = value.parent
        elif isinstance(value, (RingHomomorphism, LocalizationMap)) and name in ("domain", "codomain", "kernel"):
            value = getattr(value, name)
        else:
            return None
    return value


def candidates(text, session, commands=()):
    """Return sorted replacement tokens, appending '(' to functions and methods."""
    path, dot, prefix = text.rpartition(".")
    if dot:
        names = _members(_saved_value(path, session))
    else:
        names = dict.fromkeys(commands, False)
        names.update((name, callable(value)) for name, value in session.builtins.items())
        names.update((name, isroutine(value)) for name, value in session.variables.items())
    return sorted(path + dot + name + ("(" if function else "")
                  for name, function in names.items() if name.startswith(prefix))
