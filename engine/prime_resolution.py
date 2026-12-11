"""Transport for the native Rees resolution producers and chart verifiers."""

from copy import deepcopy
import os

from .kernel_json import kernel_json
from .quick_budget import expired, request_seconds
from .polynomial import InputError, integer_text, native_expression_source


def rees_record(record):
    field = record.get("coefficient_field")
    certificate = record.get("certificate")
    base = record.get("base_field")
    return (
        "generators" in record
        or record.get("engine")
        in ("prime-field-cusp", "prime-field-rees", "finite-field-rees", "affine-ideal-rees")
        or isinstance(base, str)
        and base.startswith("GF(")
        or isinstance(field, dict)
        and field.get("kind") in ("prime", "finite_extension")
        or isinstance(certificate, dict)
        and certificate.get("kind")
        in ("monomial-rees-plane-v1", "prime-rees-snc-v1", "finite-rees-snc-v1", "affine-ideal-rees-v1")
    )


def affine_source_field(record):
    from .finite_fields import archived_field
    from .session_polynomial import QQ

    declaration = record["coefficient_field"]
    return QQ if declaration == {"kind": "rational"} else archived_field(declaration)


def finite_request(request):
    if any(key in request for key in ("characteristic", "field_order", "field_generator", "field_modulus")):
        return True
    return "coefficient_field" in request and request["coefficient_field"] != {"kind": "rational"}


def field_for_request(request):
    try:
        return _request_field(request)
    except (ValueError, KeyError, TypeError) as error:
        raise InputError(str(error)) from error


def _request_field(request):
    from .finite_fields import GF, PrimeField
    from .session_polynomial import QQ

    if "field_order" not in request and ("field_generator" in request or "field_modulus" in request):
        raise InputError("Supply the finite field order with a generator or modulus.")
    if "coefficient_field" in request:
        if "field_order" in request or "characteristic" in request:
            raise InputError("Supply the finite coefficient field once.")
        return affine_source_field(request)
    if "field_order" in request:
        if "characteristic" in request:
            raise InputError("Supply either the finite field order or the prime characteristic.")
        return GF(
            request["field_order"],
            name=request.get("field_generator", "a"),
            modulus=request.get("field_modulus"),
        )
    if "characteristic" not in request:
        return QQ
    p = request["characteristic"]
    if type(p) is not int:
        raise InputError("Supply the prime characteristic as an integer.")
    field = GF(p)
    if not isinstance(field, PrimeField):
        raise InputError("A prime field requires a prime characteristic.")
    return field


def resolve_rees(request, kinds):
    field = field_for_request(request)
    if request["method"] != "auto":
        raise InputError("Rees resolution uses method auto.")
    if kinds and "generators" in request:
        raise InputError("Local hypersurface zeta functions require a polynomial germ.")
    if kinds:
        raise InputError("Complex zeta functions require characteristic zero.")
    names = request.get("variables")
    if "generators" in request:
        if "polynomial" in request or not isinstance(request["generators"], (list, tuple)):
            raise InputError("Supply the ideal generators as an ordered array of polynomial strings.")
        source = {
            "ideal_order": request.get("ideal_order", "grevlex"),
            "generators": [native_expression_source(g, names) for g in request["generators"]],
        }
        if "prime" in request:
            source["prime_order"] = request.get("prime_order","grevlex")
            source["prime"] = [native_expression_source(g,names) for g in request["prime"]]
            if "local_ideal" in request:
                presentation = request["local_ideal"]
                if not isinstance(presentation, dict) or not isinstance(presentation.get("denominators"), list):
                    raise InputError("Supply the local ideal's ordered denominator list.")
                source["local_ideal"] = dict(presentation, denominators=[
                    native_expression_source(d, names) for d in presentation["denominators"]])
    else:
        source = {"polynomial": native_expression_source(request.get("polynomial"), names)}
    seconds = request_seconds(request)
    # A single Groebner calculation can outlast a quick budget. Library
    # callers use the same process supervisor as the CLI and HTTP workers.
    from .resolve_cli import PROGRESS_FILE, run_job

    if seconds is not None and not os.environ.get(PROGRESS_FILE):
        status, result = run_job(request)
        if status != 200:
            raise (InputError if status == 400 else RuntimeError)(result["error"])
        return result
    record = kernel_json(
        "atlas_prime_resolution",
        "resolve",
        variables=names,
        **source,
        characteristic=integer_text(field.characteristic),
        coefficient_field=field.declaration,
        mode=request["mode"],
        seconds=seconds or 0,
    )
    if record is None:
        return expired(request, seconds, progress={"stage": "Checking blowup charts"})[1]
    return record


def verify_resolution(resolution):
    """Return the result of independently verifying an affine ideal, localized ideal, or finite-field hypersurface resolution.

    >>> R = ring("x", "y", "z", coeffs=GF(4))
    >>> Z = resolve(ideal(z, x*y))
    >>> verify_resolution(Z.record).status  # verified

    Docs: docs/thematic/prime-resolution.md#verify-the-ideal-charts
    """
    from .session_values import Resolution

    record = resolution._record if isinstance(resolution, Resolution) else resolution
    if not isinstance(record, dict) or record.get("status") != "resolved" or not rees_record(record):
        raise InputError("Supply a resolved affine ideal or finite-field hypersurface record.")
    return kernel_json("atlas_prime_resolution", "verify", record=record)


def replay_rees(record):
    return kernel_json("atlas_prime_resolution", "replay", record=record)


def load_rees_record(record):
    """Verify an archived resolution before exposing any of its geometric data."""
    saved = deepcopy(record)
    if saved.get("status") == "inconclusive":
        dual = saved.get("dual_complex", {})
        if (
            saved.get("charts")
            or saved.get("steps")
            or saved.get("certificate")
            or saved.get("branches")
            or dual.get("status") != "unavailable"
            or dual.get("cells")
            or dual.get("vertices")
        ):
            raise InputError("An inconclusive prime-field record cannot supply certified geometry.")
    else:
        saved["dual_complex"] = replay_rees(saved)
    return saved
