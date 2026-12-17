"""Call a JSON operation on the exact native kernel."""

import ctypes
import json
import os

from .native_library import _kernel
from .polynomial import InputError, integer_from_decimal


def _json_reply(symbol, payload):
    library = _kernel()
    if library is None or not hasattr(library, symbol):
        raise RuntimeError("Build the Atlas computational kernel with make.")
    function = getattr(library, symbol)
    function.argtypes = [ctypes.c_char_p]
    function.restype = ctypes.c_char_p
    directory = os.environ.get("ATLAS_RECORD_REQUESTS")
    if directory:
        from .request_recording import PendingRequest
        trace = PendingRequest(directory, "json", payload, symbol=symbol)
    reply = function(payload.encode("ascii"))
    if directory:
        trace.finish(reply.decode("utf-8"))
    return reply


def decode_curve_data(result):
    """JsonCpp sends integers wider than its signed word as decimal strings."""
    if isinstance(result, dict):
        result = result.get("dual_complex", result)
        if isinstance(result, dict):
            result = result.get("vertices", [result])
    if isinstance(result, list):
        for vertex in result:
            if isinstance(vertex, dict):
                for key in ("genus", "self_intersection"):
                    if isinstance(vertex.get(key), str):
                        vertex[key] = integer_from_decimal(vertex[key])


def kernel_json(symbol, operation, **operands):
    payload = json.dumps(dict(operation=operation, **operands), separators=(",", ":"))
    response = json.loads(_json_reply(symbol, payload))
    if "error" in response:
        raise InputError(response["error"])
    if symbol in ("atlas_torus_sections", "atlas_toric_graph"):
        decode_curve_data(response["result"])
    return response["result"]
