"""A warm worker that keeps a GPU initialized for explicit compute="gpu" algebra requests.

Every algebra request normally runs in a fresh worker forked from a preloaded
engine (engine/worker_process.py). A GPU context cannot survive a fork, so a
worker that uses the device pays its initialization, about two seconds on the
profiled system, before any calculation. This module keeps one worker alive
between explicit GPU requests of the same process, so that only the first one
pays it.

The warm worker keeps the guarantees of the fresh workers:

* It runs in its own session. A deadline, an interruption or a broken reply
  stops the whole session, and the caller receives the same status as from a
  fresh worker. The next GPU request starts a new warm worker.
* Only one request at a time uses it. A GPU request that finds it busy, or
  that cannot start it, runs in a fresh worker as before, so concurrent
  requests never wait for each other.
* It serves the environment it was started with. A request made under a
  changed environment replaces it first.
* It exits after idle_seconds() without requests, when its owner closes, when
  this process exits, or after MAX_REQUESTS requests, which bounds the growth
  of its caches.

`cpu` and `auto` requests never use it. See native/DEVICE.md.
"""
import atexit
import json
import os
from pathlib import Path
import select
import subprocess
import sys
import threading
import time

from . import fork_server

MAX_REQUESTS = 256
_MODULE = "engine.device_worker"


def idle_seconds():
    """How long an unused warm worker keeps its device: ATLAS_DEVICE_WORKER_IDLE, default 600 s."""
    try:
        return max(1.0, float(os.environ.get("ATLAS_DEVICE_WORKER_IDLE", 600)))
    except ValueError:
        return 600.0


class _Warm:
    def __init__(self):
        self.lock = threading.Lock()
        self.process = None
        self.environment = None
        self.served = 0
        self.last = 0.0

    def stop(self):
        process, self.process = self.process, None
        if process is not None:
            fork_server.kill_session(process)
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
            for stream in (process.stdin, process.stdout):
                try:
                    stream.close()
                except (OSError, AttributeError):
                    pass

    def usable(self):
        process = self.process
        return (process is not None and process.poll() is None and self.environment == dict(os.environ)
                and self.served < MAX_REQUESTS and time.monotonic() - self.last < 0.9 * idle_seconds())

    def start(self):
        self.stop()
        root = Path(__file__).resolve().parents[1]
        self.environment = dict(os.environ)
        self.process = fork_server.popen([sys.executable, "-m", _MODULE], cwd=root, stdin=subprocess.PIPE,
                                         stdout=subprocess.PIPE, start_new_session=True, env=self.environment)
        self.served = 0
        self.last = time.monotonic()


_warm = _Warm()


def shutdown():
    """Stop the warm worker, for example when its owner closes."""
    # A request still running in a daemon thread must not delay the exit.
    locked = _warm.lock.acquire(timeout=5)
    try:
        _warm.stop()
    finally:
        if locked:
            _warm.lock.release()


atexit.register(shutdown)


def worker_pid():
    """The process id of the warm worker, or None (for tests and diagnostics)."""
    process = _warm.process
    return process.pid if process is not None and process.poll() is None else None


class _NotAccepted(Exception):
    """The worker had stopped before it read the request."""


def _read(fd, deadline, size):
    timeout = None if deadline is None else max(0.0, deadline - time.monotonic())
    if not select.select([fd], [], [], timeout)[0]:
        raise subprocess.TimeoutExpired(_MODULE, timeout)
    return os.read(fd, size)


def _reply(process, message, deadline):
    """Send one request and read its reply line, or raise TimeoutExpired at the deadline.

    The worker acknowledges a request with one byte as soon as it reads it,
    so a worker that had already stopped is told apart from a calculation
    that stopped it.
    """
    try:
        process.stdin.write(message)
        process.stdin.flush()
    except (BrokenPipeError, ConnectionResetError):
        raise _NotAccepted from None
    fd = process.stdout.fileno()
    acknowledgement = _read(fd, deadline, 1)
    if acknowledgement != b"+":
        raise _NotAccepted
    data = b""
    while not data.endswith(b"\n"):
        chunk = _read(fd, deadline, 1 << 20)
        if not chunk:
            raise RuntimeError("Computation worker stopped unexpectedly.")
        data += chunk
    return data


def run(flags, request, timeout, owner=None):
    """(status, record) from the warm worker, or None to use a fresh worker.

    Raises TimeoutExpired and RuntimeError like run_worker, after stopping the
    warm worker, so the caller reports a deadline or a stopped worker as before.
    """
    if owner is not None and not owner.accepting():
        return None
    if not _warm.lock.acquire(blocking=False):
        return None
    try:
        if not _warm.usable():
            try:
                _warm.start()
            except (OSError, ValueError):
                _warm.process = None
                return None
        deadline = None if timeout is None else time.monotonic() + timeout
        from .exact_json import result_json
        from .polynomial import integer_from_decimal
        message = (result_json({"flags": list(flags), "request": request}) + "\n").encode("utf-8")
        try:
            try:
                data = _reply(_warm.process, message, deadline)
            except _NotAccepted:
                # It had stopped before this request: send it once to a new worker.
                try:
                    _warm.start()
                except (OSError, ValueError):
                    _warm.process = None
                    return None
                data = _reply(_warm.process, message, deadline)
        except _NotAccepted:
            _warm.stop()
            raise RuntimeError("Computation worker stopped unexpectedly.") from None
        except BaseException:
            # Deadlines, interruptions and broken replies stop the session.
            _warm.stop()
            raise
        _warm.served += 1
        _warm.last = time.monotonic()
        try:
            status, record = json.loads(data, parse_int=integer_from_decimal)
        except (TypeError, ValueError) as exc:
            _warm.stop()
            raise RuntimeError("Computation worker returned an invalid response.") from exc
        if type(status) is not int or not isinstance(record, dict):
            _warm.stop()
            raise RuntimeError("Computation worker returned an invalid response.")
        return status, record
    finally:
        _warm.lock.release()


def serve():
    """Answer one JSON request per input line until idle, closed or replaced."""
    from .algebra_worker import answer
    if hasattr(sys, "set_int_max_str_digits"):
        sys.set_int_max_str_digits(0)
    # Replies use the original standard output. Anything else a calculation
    # prints goes to standard error, so it cannot corrupt the protocol.
    replies = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    requests = sys.stdin.buffer
    while select.select([requests], [], [], idle_seconds())[0]:
        line = requests.readline()
        if not line:
            return
        replies.write(b"+")
        replies.flush()
        message = json.loads(line)
        status, record = answer(message["request"], message["flags"])
        replies.write((json.dumps([status, record], separators=(",", ":")) + "\n").encode("utf-8"))
        replies.flush()


if __name__ == "__main__":
    serve()
