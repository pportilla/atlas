"""Geometric domain of a resolution presentation, independent of coefficient field."""

from .polynomial import InputError


def resolution_scope(record):
    """Validate the geometric domain carried by this request or saved presentation."""
    expected = "global_affine" if "generators" in record else "germ_at_origin"
    if "local_ideal" in record and "prime" not in record:
        raise InputError("A local ideal requires its localization prime.")
    if "prime" in record:
        if "generators" not in record or not isinstance(record["prime"], (list, tuple)):
            raise InputError("Supply an ordered array of prime generators with a source ideal.")
        expected = "at_prime"
    if record.get("scope", expected) != expected:
        raise InputError(
            "The resolution scope must agree with the source and its specified prime."
        )
    if "point" in record or (expected != "germ_at_origin" and "origin" in record):
        raise InputError("For a germ of an ideal, specify its prime generators. Polynomial germs use the origin.")
    if "origin" in record and record["origin"] != [0] * len(record.get("variables") or ()):
        raise InputError("Polynomial germ resolution uses the origin.")
    return expected
