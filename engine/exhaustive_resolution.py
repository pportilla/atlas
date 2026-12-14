"""Coordinate independent exhaustive resolution methods for the same germ."""
import json
import os
from pathlib import Path
import queue
import signal
import subprocess
import sys
import threading
import time

from . import fork_server
from .exact_json import result_json
from .native_library import current_replay_scope
from .polynomial import LimitError, NonReducedError, integer_from_decimal, rational_text
from .resolution_progress import report


_ROOT = Path(__file__).resolve().parents[1]
NEWTON_GRACE_SECONDS = 2
# With forked lanes, from a preloaded engine or from this solver, the later
# lanes start with the first one. Their answers wait until the first lane
# answers or its grace ends, so the first lane keeps its priority.
SPECULATIVE_LANES = True
# A short wall-clock prefix for the canonical rule only when the native
# proof excludes Newton and the early identity/origin/coordinate graphs.
ORIGIN_GRACE_SECONDS = 0.25
# At an isolated singular point the canonical lane tries the complete rule
# first, without a time limit, so a slow invariant could keep the maximal
# order rule from ever running. That rule races in an "order" lane of its own.
# Its record waits while the canonical lane runs, so that lane keeps its
# answer whenever it arrives in time: until the canonical lane has run
# ORDER_PATIENCE times as long as the order lane took, and at least
# ORDER_PATIENCE_SECONDS. An answer from any other lane is taken as before.
ORDER_PATIENCE = 3
ORDER_PATIENCE_SECONDS = 5
# A record of the Newton lane with blowups after its modification is replayed
# before it is taken, which takes about as long as building it. The lane tells
# the coordinator when the replay starts, and the other lanes stop while it
# runs, so the replay has the processors. They continue when the lane answers,
# or after REPLAY_PATIENCE times as long as the lane took to build the record
# and at least REPLAY_PATIENCE_SECONDS.
REPLAY_PATIENCE = 3
REPLAY_PATIENCE_SECONDS = 5
# The lanes that start at the origin answer a germ by the canonical rules. A
# record of the Newton lane whose blowups were made over the whole atlas of
# its modification (newton_repair.over_the_atlas) waits for them, as in a
# quick request, where those blowups come after the first turns of the rules.
# It is taken when the other lanes have run CONTINUED_PATIENCE_SECONDS without
# a record or have all answered. A record of the order lane that waits for the
# canonical lane is not passed over. The other lanes do not stop for the
# replay of a record that waits for them: they stop only from the moment it
# could be taken.
CONTINUED_PATIENCE_SECONDS = 10
# How a line that a lane writes before its reply starts.
_NOTE = b'{"note":'
# What the racing Newton lane notes when it starts the replay of a record that
# is taken once verified, and of one that waits for the other lanes.
_REPLAYING, _REPLAYING_WAITING = "replaying", "replaying a record that waits"


def _canonical_head_start(poly, variables, mode):
    from .polynomial import InputError
    if mode == "intrinsic":
        from .resolve import _intrinsic_torus_curve
        if _intrinsic_torus_curve(poly, variables, mode):
            try:
                return _unrepairable_linear_frames(poly, variables, torus_curve=True)
            except (LimitError, InputError, OSError):
                return False
    from .native_library import Unavailable, _kernel
    if (mode not in ("embedded", "intrinsic") or len(variables) != 3 or not 3 <= len(poly) <= 128
            or not hasattr(_kernel(), "atlas_newton_tangent_obstruction_abi")):
        return False
    # Bound decimal transport even for unbounded exhaustive caller inputs.
    if any(c.numerator.bit_length() > 64 or c.denominator.bit_length() > 64 or
           any(k > 16 for k in e) for e, c in poly.items()):
        return False
    from .kernel_json import kernel_json
    from .point_geometry import encode_terms
    try:
        terms = encode_terms(poly)
        if mode == "embedded" and len(poly) >= 6 and kernel_json("atlas_resolution_candidate", "repeated_tangent_obstruction",
                                           width=len(variables), terms=terms):
            # Its only frame is the identity. The ordinary fan has just
            # one interior ray, with a repeated fully supported linear
            # form on its 2D orbit. That triangular face cannot yield a
            # repeated-binomial graph proposal. Check the later shifts.
            from .quadratic_fan import translations
            return next(translations(poly, variables, ramification=True), None) is None
        if not hasattr(_kernel(), "atlas_canonical_obstruction"):
            return False
        return _obstructed_monomial_fans(poly, variables, terms, intrinsic=mode == "intrinsic")
    except (LimitError, InputError, Unavailable, OSError):
        return False


def _unrepairable_linear_frames(poly, variables, *, torus_curve=False):
    """Return whether every repaired linear frame has a positive-dimensional defect orbit."""
    from .native_library import _kernel
    if not hasattr(_kernel(), "atlas_nonisolated_repair_orbit_abi"):
        return False
    from .kernel_json import kernel_json
    from .newton_backend import ADAPTED_FRAMES_DIMENSION, coordinate_choices
    from .newton_fan import build_fan
    from .point_geometry import encode_terms
    if len(variables) >= ADAPTED_FRAMES_DIMENSION:
        return False
    for transformed, _, _ in coordinate_choices(poly, len(variables)):
        # A positive-dimensional orbit on the identity frame can also
        # send a repeated binomial Newton face to the graph solver.
        # A curve in the dense original torus still has at most one
        # vanishing coordinate after the single auxiliary graph lift.
        if transformed == poly and not torus_curve:
            return False
        terms = encode_terms(transformed)
        ordinary = kernel_json("atlas_canonical_obstruction", "nonisolated_repair_orbit",
                               terms=terms, ordinary=True, rays=[])
        if ordinary is not None:
            if not ordinary:
                return False
            continue
        fan = build_fan(transformed, exhaustive=True, seconds=0.1, chart_terms=len(transformed))
        if fan["isomorphism_off_origin"] and not kernel_json(
                "atlas_canonical_obstruction", "nonisolated_repair_orbit",
                terms=terms, rays=fan["rays"]):
            return False
    return True


def _obstructed_monomial_fans(poly, variables, terms, *, intrinsic=False):
    from .kernel_json import kernel_json
    reduced = None if intrinsic else kernel_json("atlas_canonical_obstruction", "ordinary_prefix", terms=terms)
    degenerate_relative_face = False
    if not reduced:
        from .native_library import _kernel
        if not hasattr(_kernel(), "atlas_quadratic_cone_obstruction_abi"):
            return False
        if intrinsic and not hasattr(_kernel(), "atlas_strict_fan_obstruction_abi"):
            return False
        if hasattr(_kernel(), "atlas_relative_source_obstruction_abi"):
            degenerate_relative_face = kernel_json("atlas_canonical_obstruction", "relative_source_prefix",
                                                   terms=terms, intrinsic=intrinsic)
        else:
            degenerate_relative_face = kernel_json("atlas_canonical_obstruction", "quadratic_cone_prefix", terms=terms)
        if not degenerate_relative_face:
            return False
        reduced = terms  # Both relative-source proofs require a squarefree equation.

    from .newton_backend import ADAPTED_FRAMES_DIMENSION
    from .newton_fan import bounded_fan, build_fan, trial_supports
    from .quadratic_fan import translations
    from .polynomial import InputError

    # Preserve the untouched Newton search wherever it could use nonlinear
    # adapted frames. In dimension three it also tries ramification shifts.
    if (len(variables) >= ADAPTED_FRAMES_DIMENSION
            or next(translations(poly, variables, ramification=True), None) is not None):
        return False
    # An unrepaired origin-supported fan preserves the generic bad line.
    # A point patch may use curve centres, so inspect each linear frame's
    # actual Newton fan before skipping its repair worker.
    try:
        if not _unrepairable_linear_frames(poly, variables):
            return False
        # The ordinary prefix already excluded the source fan by its
        # two-coordinate Newton projections. A quadratic cone uses a
        # degenerate face instead and needs a genuinely relative fan.
        if degenerate_relative_face:
            source = build_fan(poly, exhaustive=True, seconds=0.1, chart_terms=len(poly))
            if not any(i < source["newton_ray_count"] for i in source["boundary_rays"]):
                return False
            if intrinsic and not kernel_json("atlas_canonical_obstruction", "unresolved_chart",
                                             terms=reduced, rays=source["rays"], cones=source["cones"], intrinsic=True):
                return False
        # Convenient trial supports cannot change the punctured line.
        # The remaining small fans must fail at an actual chart point;
        # leave any unsupported or larger candidate to the normal race.
        trials = kernel_json("atlas_canonical_obstruction", "relative_supports", supports=trial_supports(poly))
        for support in trials:
            fan = bounded_fan(support)
            if fan is None or not kernel_json("atlas_canonical_obstruction", "unresolved_chart",
                                               terms=reduced, rays=fan["rays"], cones=fan["cones"], intrinsic=intrinsic):
                return False
        return True
    except (LimitError, InputError, OSError):
        return False


def _restored(certified):
    """A Newton lane's (atlas, outputs) as the solver builds them in place.

    JSON transport turns each chart's torus rays and linear map into lists.
    """
    atlas, outputs = certified
    for chart in atlas:
        torus = chart.get("torus")
        if isinstance(torus, dict):
            chart["torus"] = {**torus, "rays": tuple(map(tuple, torus["rays"])),
                              "linear_map": tuple(map(tuple, torus["linear_map"]))}
    return atlas, outputs


def _processors():
    return os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else range(os.cpu_count() or 1)


def _forkable(scope, compute):
    """Whether this process can fork its lanes instead of starting an interpreter for each.

    A fork copies only the calling thread, so no other thread may exist,
    Python or native. A GPU runtime does not survive a fork, so the request
    must use the CPU. A process with a fork server starts its lanes there.
    """
    if not sys.platform.startswith("linux") or fork_server.attached():
        return False
    if (scope.compute if scope is not None else compute) != "cpu":
        return False
    try:
        return threading.active_count() == 1 and len(os.listdir("/proc/self/task")) == 1
    except OSError:
        return False


class _ForkedLane:
    """A lane forked from this process, with the part of Popen that `search` uses.

    The lane leads its own session and waits for its request on standard
    input. It reads the whole request before it answers on standard output.
    """

    def __init__(self, method, coordinator):
        from .native_library import fork_reset
        from .native_process import c_stream_reset
        reset, streams = fork_reset(), c_stream_reset()
        for stream in {sys.stdout, sys.stderr, sys.__stdout__, sys.__stderr__}:
            try:
                stream.flush()
            except (AttributeError, OSError, ValueError):
                pass
        fds = [*os.pipe(), *os.pipe(), *os.pipe()]
        request_r, request_w, reply_r, reply_w, ready_r, ready_w = fds
        try:
            pid = os.fork()
        except BaseException:
            for fd in fds:
                os.close(fd)
            raise
        if pid == 0:
            _lane(method, request_r, reply_w, coordinator, ready_w, reset, streams)
        try:
            for fd in (request_r, reply_w, ready_w):
                os.close(fd)
            # Like Popen(start_new_session=True), return once the child leads
            # its session, so its process group can be signalled.
            os.read(ready_r, 1)
            os.close(ready_r)
        except BaseException:
            os.kill(pid, signal.SIGKILL)
            os.waitpid(pid, 0)
            for fd in (request_w, reply_r):
                os.close(fd)
            raise
        self.pid, self.returncode = pid, None
        self.stdin, self.stdout = open(request_w, "wb", buffering=0), open(reply_r, "rb", buffering=0)
        self._lock = threading.Lock()

    def _reap(self, options):
        # Like Popen, a child reaped elsewhere (SIGCHLD ignored) exited with 0.
        try:
            pid, status = os.waitpid(self.pid, options)
        except ChildProcessError:
            pid, status = self.pid, 0
        if pid:
            self.returncode = os.waitstatus_to_exitcode(status)

    def poll(self):
        # Another thread waiting for the lane holds the lock: still running.
        if self.returncode is None and self._lock.acquire(False):
            try:
                if self.returncode is None:
                    self._reap(os.WNOHANG)
            finally:
                self._lock.release()
        return self.returncode

    def wait(self):
        with self._lock:
            if self.returncode is None:
                self._reap(0)
        return self.returncode

    def send(self, message):
        data = memoryview(message.encode())
        try:
            while data:
                data = data[self.stdin.write(data):]
        except BrokenPipeError:
            pass  # The lane stopped early; its exit status reports why.
        self.stdin.close()

def _exchange(child, message, note):
    """Send a lane its request and return its reply as text.

    The reply is the last line that the lane writes. Each earlier line is a
    note for the coordinator, passed to `note` as soon as it arrives.
    """
    if message is not None:
        data = memoryview(message.encode())
        try:
            while data:
                data = data[os.write(child.stdin.fileno(), data):]
        except BrokenPipeError:
            pass  # The lane stopped early; its exit status reports why.
    try:
        child.stdin.close()
    except BrokenPipeError:
        pass
    source, pending, reply = child.stdout.fileno(), b"", []
    while chunk := os.read(source, 1 << 16):
        if pending is None:
            reply.append(chunk)
            continue
        pending += chunk
        while pending.startswith(_NOTE) and b"\n" in pending:
            line, pending = pending.split(b"\n", 1)
            note(json.loads(line)["note"])
        # What is left may still be the start of a note.
        if pending[:len(_NOTE)] != _NOTE[:len(pending)]:
            reply, pending = [pending], None
    child.stdout.close()
    child.wait()
    return b"".join(reply if pending is None else [pending]).decode()


def _lane(method, request, reply, coordinator, ready, reset, streams):
    """Run one lane in a fork of the coordinator, as an interpreter started for it would. Never returns."""
    code = 1
    try:
        os.setsid()
        os.write(ready, b"1")
        # Like Popen(close_fds=True) and exec: keep the request and reply as
        # standard input and output, an inheritable standard error and the
        # coordinator pipe. Close every other inherited descriptor.
        import fcntl
        try:
            stderr = os.get_inheritable(2)
        except OSError:
            stderr = False
        parked = [fcntl.fcntl(fd, fcntl.F_DUPFD_CLOEXEC, 3) for fd in (request, reply, coordinator)]
        keep = {*parked, *((2,) if stderr else ())}
        for name in os.listdir("/proc/self/fd"):
            if int(name) not in keep:
                try:
                    os.close(int(name))
                except OSError:
                    pass
        for fd, target in zip(parked[:2], (0, 1)):
            os.dup2(fd, target)
            os.close(fd)
        threading.Thread(target=_watch_coordinator, args=(parked[2],), daemon=True).start()
        # The state of a fresh interpreter: inherited objects whose descriptors
        # are closed are never collected here, no handler of the coordinator
        # runs, the native replay hooks are cleared and C buffers are empty.
        import gc
        gc.freeze()
        for sig in signal.valid_signals():
            handler = signal.getsignal(sig)
            if callable(handler) and handler is not signal.default_int_handler:
                signal.signal(sig, signal.default_int_handler if sig == signal.SIGINT else signal.SIG_DFL)
        reset()
        streams()
        if hasattr(sys, "set_int_max_str_digits"):
            sys.set_int_max_str_digits(0)
        os.chdir(_ROOT)
        if os.getenv("ATLAS_PROGRESS_FILE"):
            os.environ["ATLAS_PROGRESS_METHOD"] = method
        sys.stdin, sys.stdout = open(0, closefd=False), open(1, "w", closefd=False)
        sys.stderr = open(2, "w", buffering=1, errors="backslashreplace", closefd=False) if stderr else None
        # Fresh face_search and replay_scope contexts, as in a new process.
        import contextvars
        answer = contextvars.Context().run(_run, method, json.load(sys.stdin), _note)
        sys.stdout.write(json.dumps(answer, separators=(",", ":")) + "\n")
        sys.stdout.flush()
        code = 0
    except SystemExit as stop:
        code = stop.code if isinstance(stop.code, int) else 0 if stop.code is None else 1
    except BaseException:
        try:
            import traceback
            traceback.print_exc()
        except BaseException:
            pass
    finally:
        for stream in (sys.stdout, sys.stderr):
            try:
                stream.flush()
            except BaseException:
                pass
        os._exit(code & 0xff)


def _note(value):
    """Write a note for the coordinator of the race on a line before the reply."""
    sys.stdout.write(json.dumps({"note": value}, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def _usable_reply(reply, *, zetas_only=False, require_strata=False):
    """Check the envelope of a worker's verified result before taking its model."""
    if not isinstance(reply, dict) or not isinstance(reply.get("record"), dict):
        return False
    bundle = reply.get("certified")
    if not (isinstance(bundle, list) and len(bundle) == 2 and
            isinstance(bundle[0], list) and isinstance(bundle[1], dict)):
        return False
    output = bundle[1]
    boundary = output.get("dual_complex")
    if not zetas_only and not (isinstance(boundary, dict) and boundary.get("status") == "complete"):
        return False
    return not require_strata or ("strata" in output and "numerical_data" in output)


def search(poly, variables, mode, *, compute=None, integrals=False, verified=None, zetas_only=False):
    """Give the first eligible method a short head start, then race the remaining workers.

    Each method has its own process group. Its inherited pipe closes if
    the outer job is killed, so cancellation also reaches native descendants.
    Without a fork server, a single-threaded CPU solver forks every lane
    before any reader thread exists. A lane then waits for its request until
    its turn to race. Otherwise each lane starts an interpreter when it races.

    A lane answers with one line. The Newton lane can write a note before
    it: while it replays a record that it has built, the other lanes stop
    (REPLAY_PATIENCE). A record of the Newton lane with blowups over its
    atlas waits for the other lanes (CONTINUED_PATIENCE_SECONDS), which stop
    for its replay only from the moment it could be taken. A record of the
    order lane waits for the canonical lane (ORDER_PATIENCE).
    """
    scope = current_replay_scope()
    request = {
        "terms": [[list(e), rational_text(c)] for e, c in poly.items()],
        "variables": variables, "mode": mode, "compute": compute,
        "replay": scope.settings() if scope else {"compute": compute},
        "integrals": integrals,
        "racing": True,
    }
    payload = result_json(request)
    replies = queue.SimpleQueue()
    # Every lane process with its coordinator pipe, the lanes that received
    # their request, and forked lanes still waiting for it.
    children, readers, started, waiting = [], [], [], {}

    def collect(method, child, message):
        try:
            output = _exchange(child, message, lambda note: replies.put((method, {"note": note})))
            if child.returncode:
                raise RuntimeError(f"{method} worker exited with status {child.returncode}")
            reply = json.loads(output, parse_int=integer_from_decimal)
            if not isinstance(reply, dict) or not ("record" in reply or "nonreduced" in reply):
                raise ValueError("incomplete resolution worker reply")
        except (OSError, ValueError, RuntimeError) as error:
            reply = {"error": str(error)}
        replies.put((method, reply))

    errors = []

    def spawn(method, fork):
        """A lane process waiting for its request, or None after recording why it could not start."""
        read_fd, write_fd = os.pipe()
        try:
            child = None
            if fork:
                try:
                    child = _ForkedLane(method, read_fd)
                except OSError:
                    pass  # Start an interpreter instead.
            if child is None:
                environment = {**os.environ, "ATLAS_PROGRESS_METHOD": method} if os.getenv("ATLAS_PROGRESS_FILE") else None
                child = fork_server.popen([sys.executable, "-m", "engine.exhaustive_resolution", method, str(read_fd)],
                                         cwd=_ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                                         env=environment, start_new_session=True, pass_fds=(read_fd,))
        except OSError as error:
            os.close(write_fd)
            errors.append(f"{method}: {error}")
            return None
        finally:
            os.close(read_fd)
        children.append((child, write_fd))
        return child

    # When each racing lane received its request, and the lanes that answered.
    began, answered = {}, set()
    first_sent = False
    # The process of each racing lane. While a lane replays a record that it
    # has built: that lane, when the others continue at the latest, when they
    # stopped, and the lanes that stopped.
    lanes, replaying = {}, None
    # A lane that replays a record which waits for the other lanes, and how
    # long it took to build the record. The others stop once it could be taken.
    asked = None

    def signal_lane(method, sign):
        try:
            os.killpg(lanes[method].pid, sign)
        except (ProcessLookupError, PermissionError):
            pass

    def yield_to(method, took):
        """Stop the other running lanes while `method` replays the record that it built in `took` seconds."""
        nonlocal replaying
        if replaying is not None or method in answered:
            return
        now = time.monotonic()
        stopped = [name for name in lanes if name != method and name not in answered]
        for name in stopped:
            signal_lane(name, signal.SIGSTOP)
        replaying = method, now + max(REPLAY_PATIENCE_SECONDS, REPLAY_PATIENCE * took), now, stopped

    def resume():
        """Let the stopped lanes continue. Their clocks do not count the time that they were stopped."""
        nonlocal replaying, deferred
        if replaying is None:
            return
        (_, _, since, stopped), replaying = replaying, None
        paused = time.monotonic() - since
        for name in stopped:
            signal_lane(name, signal.SIGCONT)
            began[name] += paused
        if deferred is not None and "origin" in stopped:
            deferred = deferred[0], deferred[1] + paused

    def start(method):
        """Send a lane its request, starting it unless it is waiting. Return whether it races."""
        child = waiting.pop(method) if method in waiting else spawn(method, False)
        if child is None:
            if method == "certificates":
                # The remaining methods have no joint termination proof.
                # Return control to the solver's direct certificate search.
                raise RuntimeError("Could not start the certificate search. " + " / ".join(errors))
            return False
        message = None if method == first and first_sent else payload
        if method == "certificates" and any(peer.poll() is None for peer in started):
            message = result_json(dict(request, defer_spare=True))
        began.setdefault(method, time.monotonic())
        started.append(child)
        lanes[method] = child
        reader = threading.Thread(target=collect, args=(method, child, message), daemon=True)
        reader.start()
        readers.append(reader)
        return True

    try:
        # The order lane starts last, so the certificate lane sees the same peers as without it.
        if _canonical_head_start(poly, variables, mode):
            first, others, grace = "origin", ("certificates", "order"), ORIGIN_GRACE_SECONDS
        else:
            first, others, grace = "newton", ("origin", "certificates", "order"), NEWTON_GRACE_SECONDS

        def usable(reply):
            return _usable_reply(reply, zetas_only=zetas_only, require_strata=integrals and mode == "embedded")

        def answer(method, reply):
            """The winning record, or None to keep waiting."""
            if "nonreduced" in reply:
                raise NonReducedError(reply["nonreduced"])
            if usable(reply):
                if scope is not None:
                    scope.merge(reply.get("replay"))
                if verified is not None:
                    verified.append((reply["record"], _restored(reply["certified"])))
                return reply["record"]
            if "error" in reply:
                errors.append(f"{method}: {reply['error']}")
                if method == "certificates":
                    raise RuntimeError("The certificate search stopped. " + " / ".join(errors))
            return None

        # An order lane record waiting for the canonical lane, and when it is taken.
        deferred = None
        # A record of the Newton lane with blowups over its atlas, waiting for the other lanes.
        postponed = None

        def patience():
            """When the postponed record is taken: now if no other lane runs."""
            running = [began[name] for name in began if name != "newton" and name not in answered]
            return max(running) + CONTINUED_PATIENCE_SECONDS if running else time.monotonic()

        def consider(method, reply):
            """Like `answer`, holding a record that waits for another lane while that lane may still answer."""
            nonlocal deferred, postponed
            answered.add(method)
            if method == "newton" and usable(reply):
                from .newton_repair import over_the_atlas
                if over_the_atlas(reply["record"]):
                    postponed = reply
                    return None
            if method == "order" and usable(reply) and "origin" in began and "origin" not in answered:
                took = time.monotonic() - began["order"]
                deferred = reply, began["origin"] + max(ORDER_PATIENCE_SECONDS, ORDER_PATIENCE * took)
                return None
            record = answer(method, reply)
            if record is None and method == "origin" and deferred is not None:
                (reply, _), deferred = deferred, None
                record = answer("order", reply)
            return record

        forked = _forkable(scope, compute)
        first_done = False
        if forked:
            # The ambient and the maximum-order searches both use normal
            # blowups. Import their shared module once before forking.
            from . import local_blowups  # noqa: F401
            # Fork every lane while this is the process's only thread.
            for method in (first, *others):
                waiting[method] = spawn(method, True)
                # With a single scheduled lane the coordinator can wait for
                # the preferred answer before allocating the two spare forks.
                # A deadline or decline starts them while it is still single-threaded.
                if (method == first == "origin" and len(_processors()) <= len(others)
                        and isinstance(waiting[first], _ForkedLane)):
                    import select
                    primary = waiting[first]
                    began[first] = time.monotonic()
                    primary.send(payload)
                    first_sent = True
                    poll = select.poll()
                    poll.register(primary.stdout, select.POLLIN)
                    if poll.poll(max(0, round(1000 * grace))):
                        collect(first, primary, None)
                        _, reply = replies.get()
                        record = consider(first, reply)
                        if record is not None:
                            return record
                        first_done = True
                        del waiting[first]
        head_start = not first_done and start(first) and not first_sent
        speculative = (head_start and SPECULATIVE_LANES and len(_processors()) > len(others)
                       and (forked or fork_server.available()))
        if not head_start or speculative:
            for method in others:
                start(method)
        held = []
        received = 0
        end = time.monotonic() + grace
        while received < len(started):
            if replaying is not None and time.monotonic() >= replaying[1]:
                resume()
            # A record that waits for the other lanes could be taken from now on, so they stop for its replay.
            due = asked is not None and replaying is None and deferred is None and not head_start
            if due and time.monotonic() >= patience():
                yield_to(*asked)
                asked, due = None, False
            # A record that has waited long enough is taken before another reply is read.
            if postponed is not None and deferred is None and not head_start and time.monotonic() >= patience():
                return answer("newton", postponed)
            # The patience with the canonical lane does not run while that lane is stopped.
            patient = deferred is not None and not (replaying is not None and "origin" in replaying[3])
            waits = (([end] if head_start else []) + ([deferred[1]] if patient else [])
                     + ([replaying[1]] if replaying is not None else [])
                     + ([patience()] if due or (postponed is not None and deferred is None and not head_start)
                        else []))
            try:
                method, reply = replies.get(timeout=max(0, min(waits) - time.monotonic()) if waits else None)
            except queue.Empty:
                if replaying is not None and time.monotonic() >= replaying[1] and not (
                        head_start and time.monotonic() >= end):
                    continue  # Only the patience with a replay ended.
                if patient and time.monotonic() >= deferred[1]:
                    (reply, _), deferred = deferred, None
                    record = answer("order", reply)
                    if record is not None:
                        return record
            else:
                if "note" in reply:
                    took = time.monotonic() - began[method]
                    if reply["note"] == _REPLAYING:
                        yield_to(method, took)
                    elif reply["note"] == _REPLAYING_WAITING:
                        asked = method, took
                    continue
                received += 1
                if asked is not None and method == asked[0]:
                    asked = None
                if replaying is not None and method == replaying[0]:
                    resume()
                if head_start and speculative and method != first:
                    held.append((method, reply))
                    continue
                record = consider(method, reply)
                if record is not None:
                    return record
            if head_start:
                head_start = False
                if not speculative:
                    for method in others:
                        start(method)
                # The later lanes now race as if they had started here.
                for method, reply in held:
                    record = consider(method, reply)
                    if record is not None:
                        return record
                held.clear()
        if postponed is not None:
            return answer("newton", postponed)
        if errors:
            raise RuntimeError("Exhaustive resolution could not finish. " + " / ".join(errors))
        return None
    finally:
        for child, write_fd in children:
            os.close(write_fd)
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        for child, _ in children:
            child.wait()
        for reader in readers:
            reader.join()
        # Lanes that never raced still hold their pipes.
        for child, _ in children:
            for stream in (child.stdin, child.stdout):
                if stream is not None:
                    stream.close()


def _run(method, payload, note=None):
    """Run one method on a request and return its reply. `note` sends a note to the coordinator of a race."""
    from .polynomial import format_poly, kernel_fraction
    from .native_library import replay_scope
    from .newton_faces import face_search

    terms = {tuple(e): kernel_fraction(c) for e, c in payload["terms"]}
    need_strata = payload.get("integrals", False) and payload["mode"] == "embedded"
    competing_newton = method == "newton" and payload.get("racing", False)
    with replay_scope(**payload["replay"]) as replay, face_search(True, racing_newton=competing_newton):
        certified = None
        try:
            if method == "newton":
                from contextlib import nullcontext
                from .newton_backend import resolve_newton
                from .newton_repair import blowups_over_the_atlas
                report("Testing a Newton polyhedron resolution")
                verified = []
                try:
                    # In the race the rules started at the origin have lanes of
                    # their own, so this one does not hand a curve of singular
                    # points on a degenerate orbit over to them: it goes on
                    # with the same rules over the atlas of its modification.
                    with blowups_over_the_atlas() if competing_newton else nullcontext():
                        record = resolve_newton(terms, payload["variables"], payload["mode"],
                                                compute=payload["compute"], seconds=1200, defer_outputs=True,
                                                verified=verified, integrals=payload.get("integrals", False),
                                                construct=False)
                except (LimitError, subprocess.TimeoutExpired):
                    record = None
                certified = next((value for producer, value in verified if producer is record), None)
            elif method in ("origin", "order"):
                from .origin_backend import _resolve, certified_model
                report("Searching for smooth blow-up centres over the origin" if method == "origin" else
                       "Blowing up loci of maximal order over the origin")
                full_boundary = payload.get("full_boundary", False)
                live_charts = []
                record = _resolve(terms, payload["variables"], payload["mode"], payload.get("seconds"),
                                  defer_outputs=True, full_boundary=full_boundary, order_only=method == "order",
                                  safe=payload.get("safe", False), turn=payload.get("turn"), live_charts=live_charts,
                                  opening=payload.get("opening"))
                if record is not None:
                    record, certified = certified_model(terms, record, payload["variables"], payload["mode"],
                                                         payload.get("integrals", False), live_charts=live_charts,
                                                         full_boundary=full_boundary, method=method)
                    if payload["mode"] == "intrinsic" and not full_boundary:
                        record, certified = refine_intrinsic_boundary(terms, payload["variables"], record, certified,
                                                                      None, payload.get("integrals", False),
                                                                      method=method)
            elif method == "certificates":
                from .general_resolution import search as certificates
                report("Searching for a certified blow-up centre")
                verified = []
                record = certificates(terms, payload["variables"], payload["mode"], exhaustive=True,
                                      prewarm_spare=not payload.get("defer_spare", False),
                                      integrals=payload.get("integrals", False), verified=verified,
                                      resolve_reduced_first=True)
                certified = next((value for producer, value in verified if producer is record), None)
            else:
                raise ValueError("Unknown resolution method.")
        except NonReducedError as error:
            return {"nonreduced": str(error)}
        if record is not None and method != "certificates" and (need_strata or certified is None):
            names = payload["variables"]
            record.update(variables=names, mode=payload["mode"], polynomial=format_poly(terms,names), origin=[0]*len(names))
            if competing_newton and note is not None:
                from .newton_repair import over_the_atlas
                note(_REPLAYING_WAITING if over_the_atlas(record) else _REPLAYING)
            if need_strata:
                from .general_resolution import integral_certificate
                certified = integral_certificate(record, terms, certified)
            else:
                from .strata import proposal_chart_outputs
                certified = proposal_chart_outputs(record, terms, integrals=payload.get("integrals", False))
        if record is not None and certified is not None:
            return {"record":record, "certified":list(certified), "replay":replay.report()}
        return {"record": None, "replay": replay.report()}


def refine_intrinsic_boundary(poly, names, record, checked, deadline, integrals, method="origin", safe=False,
                              turn=None, opening=None):
    """Keep the smooth model unless continuing to total normal crossings certifies its boundary.

    `method` is the lane whose rules continue: "origin", or "order" for the maximal order rule alone.
    With `safe` the rules take turns without a budget, as in `origin_backend.resolve_origin`.
    """
    from .centres import GiveUp
    if checked is not None and checked[1]["dual_complex"]["status"] == "complete":
        return record, checked
    scope = current_replay_scope()
    remaining = None if deadline is None else deadline - time.monotonic()
    if remaining is not None and remaining <= 0:
        return record, checked
    payload = dict(terms=[[list(e), rational_text(c)] for e, c in poly.items()], variables=names, mode="intrinsic",
                   full_boundary=True, seconds=remaining, integrals=integrals, safe=safe, turn=turn, opening=opening,
                   replay=scope.settings() if scope else {"compute": "cpu"})
    if remaining is None:
        try:
            reply = _run(method, payload)
        except (GiveUp, LimitError):
            return record, checked
    else:
        # The existing canonical worker also verifies its geometry inside
        # the remaining time. Keep the earlier smooth model if it times out.
        try:
            worker = fork_server.run([sys.executable, "-m", "engine.exhaustive_resolution", method],
                                     input=result_json(payload), text=True, capture_output=True, cwd=_ROOT,
                                     timeout=remaining)
        except (OSError, subprocess.TimeoutExpired):
            return record, checked
        if worker.returncode:
            return record, checked
        try:
            reply = json.loads(worker.stdout, parse_int=integer_from_decimal)
        except ValueError:
            return record, checked
    if not _usable_reply(reply) or reply["record"].get("status") != "resolved":
        return record, checked
    if scope:
        scope.merge(reply.get("replay"))
    return reply["record"], tuple(reply["certified"])


def _watch_coordinator(read_fd):
    # The coordinator exclusively owns the write end. Its exit (including
    # SIGKILL during UI cancellation) closes this pipe, even if the worker
    # is inside a synchronous native calculation or waiting on a compiler.
    with os.fdopen(read_fd, "rb") as parent:
        parent.read()
    os.killpg(os.getpgrp(), signal.SIGKILL)


if __name__ == "__main__":
    if len(sys.argv) > 2:
        threading.Thread(target=_watch_coordinator, args=(int(sys.argv[2]),), daemon=True).start()
    if hasattr(sys, "set_int_max_str_digits"):
        sys.set_int_max_str_digits(0)
    print(json.dumps(_run(sys.argv[1], json.load(sys.stdin), _note), separators=(",", ":")))
