"""One isolated worker per local API request or CLI invocation."""
import json
import sys
from time import perf_counter
from .resolve import resolve
from .polynomial import InputError
from .resolution_errors import computation_limits


def _response(read_request, *, replay=False, verify=False, principal=False):
    """Use the same resolution and exception mapping on the API and CLI."""
    started = perf_counter()
    request = None
    try:
        request = read_request()
        if isinstance(request,dict) and request.get("search","exhaustive")=="exhaustive" and hasattr(sys,"set_int_max_str_digits"):
            # Generated number-field certificates may need larger exact integers.
            sys.set_int_max_str_digits(0)
        if principal:
            from .zeta_principal import principal_part_record
            data = principal_part_record(request)
        elif verify:
            from .prime_resolution import verify_resolution
            data = verify_resolution(request)
        elif replay:
            from .resolution_zetas import replay_zetas
            data = replay_zetas(request)
        else:
            data = resolve(request)
        status = 200
    except InputError as exc:
        data, status = {'error':str(exc)}, 400
    except computation_limits() as exc:
        reason = str(exc) or 'Computation budget exceeded.'
        if not verify and not replay and not principal and isinstance(request, dict) and request.get("search") == "quick":
            from .resolve import inconclusive
            data, status = inconclusive(request, {"description": reason}, 1000*(perf_counter()-started)), 200
        else:
            data, status = {'error':reason, 'code':'computation_limit'}, 422
    except (MemoryError,RecursionError) as exc:
        data, status = {'error':str(exc) or 'Computation budget exceeded.'}, 422
    except RuntimeError as exc:
        data, status = {'error':str(exc)}, 503
    except Exception:
        import traceback
        traceback.print_exc(file=sys.stderr)
        data, status = {'error':'Internal engine error; no resolution was returned.'}, 500
    return status, data


def evaluate(request):
    return _response(lambda: request)


def main():
    from .polynomial import integer_from_decimal
    print(json.dumps(_response(lambda: json.load(sys.stdin, parse_int=integer_from_decimal),
                               replay=sys.argv[1:] == ['--zetas'], verify=sys.argv[1:] == ['--verify'],
                               principal=sys.argv[1:] == ['--principal-part']), separators=(',',':')))


if __name__=='__main__':
    main()
