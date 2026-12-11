"""Helper programs run in a forked solver exactly as they run as programs."""
import json
import os
import subprocess
import time
import unittest
from unittest.mock import patch

from engine import native_process
from engine.native_process import BUILD


def program(name, request, **options):
    return subprocess.run([str(BUILD / name)], input=request, capture_output=True, text=True, **options)


@unittest.skipUnless((BUILD / "plane").is_file(), "Build the native plane worker.")
class PlaneWorkerBudgetTests(unittest.TestCase):
    def test_quick_field_roots_in_standalone_worker(self):
        # macOS runs helper executables directly. Exercise the memory budget
        # on that path even on platforms without the forked-helper library.
        request = {"field_roots": [{"coefficients": ["-2", "0", "1"], "index": 1}]}
        quick = program("plane", json.dumps(request), timeout=10)
        exhaustive = program("plane", json.dumps(dict(request, exhaustive=True)), timeout=10)
        self.assertEqual(quick.returncode, 0, quick.stderr)
        self.assertEqual(json.loads(quick.stdout), json.loads(exhaustive.stdout))
        self.assertEqual(json.loads(quick.stdout)["degree"], 2)

    def test_quick_intrinsic_cusp_in_standalone_worker(self):
        request = dict(terms=[[0, 2, "1"], [3, 0, "-1"]], variables=["x", "y"], mode="intrinsic")
        answer = program("plane", json.dumps(request), timeout=10)
        self.assertEqual(answer.returncode, 0, answer.stderr)
        record = json.loads(answer.stdout)
        self.assertEqual(record["status"], "resolved")
        self.assertEqual([v["id"] for v in record["dual_complex"]["vertices"]], ["P1"])
        self.assertEqual(len(record["charts"]), 2)


@unittest.skipUnless(all(native_process.available(name) for name in native_process.HELPERS),
                     "Build the helper libraries with make.")
class ForkedHelperPrograms(unittest.TestCase):
    def setUp(self):
        # These tests are about the fork. In a long test run an earlier
        # computation can have left native threads in this process, and the
        # helpers would then be started as programs.
        threads = patch.object(native_process, "_native_threads", return_value=False)
        threads.start()
        self.addCleanup(threads.stop)

    def test_process_with_native_threads_starts_the_program(self):
        # A fork copies only the calling thread, and a helper that enters a
        # parallel region would wait for the team of its parent.
        request = json.dumps({"exponents": [[2, 0, 0], [0, 3, 0], [0, 0, 5]], "exhaustive": False})
        with patch.object(native_process, "_native_threads", return_value=True), \
                patch.object(native_process, "_start", side_effect=AssertionError("forked")):
            self.assertFalse(native_process.available("newton_fan"))
            self.assertIsNone(native_process.start("face_gb", ["--serve"], stdin=0, stdout=1, stderr=2))
            answer = native_process.run("newton_fan", input=request)
        self.assertEqual((answer.returncode, answer.stdout), (0, program("newton_fan", request).stdout))

    def assertSameRun(self, name, request, **options):
        forked = native_process.run(name, input=request, **options)
        expected = program(name, request, **{k: v for k, v in options.items() if k != "timeout"})
        self.assertEqual((forked.returncode, forked.stdout), (expected.returncode, expected.stdout))
        return forked

    def test_answers_and_exit_statuses_match_the_programs(self):
        self.assertSameRun("newton_fan", json.dumps({"exponents": [[2, 0, 0], [0, 3, 0], [0, 0, 5]], "exhaustive": False}))
        self.assertSameRun("newton_fan", json.dumps({"exponents": "invalid"}))
        self.assertSameRun("face_gb", "1 2\n1 2\n-1 0\n")
        self.assertSameRun("face_gb", "not a face\n")
        self.assertSameRun("graph_verify", "smooth_reduced_graph 3 1\n1 2 0 0;-1 0 2 1;-1 0 2 0;-2 1 1 0\n")
        self.assertSameRun("graph_verify", "unknown\n")
        roots = {"field_roots": [{"coefficients": ["-2", "0", "1"], "index": 1},
                                 {"coefficients": ["-3", "0", "1"], "index": 1}]}
        # The quick plane request bounds memory beyond the address space in use.
        for exhaustive in (False, True):
            answer = self.assertSameRun("plane", json.dumps(dict(roots, exhaustive=exhaustive)))
            self.assertEqual(json.loads(answer.stdout)["degree"], 4)
        curve = {"terms": [[0, 2, "1"], [3, 0, "-1"]], "variables": ["x", "y"], "mode": "embedded", "exhaustive": False}
        env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
        self.assertSameRun("plane", json.dumps(curve), env=env)

    def test_timeouts_stop_and_reap_the_forked_helper(self):
        def sleeper(name, args, stdin, stdout, stderr, env):
            pid = os.fork()
            if pid == 0:
                try:
                    time.sleep(30)
                finally:
                    os._exit(0)
            return pid

        with patch.object(native_process, "_start", side_effect=sleeper), \
                patch.object(native_process, "_wait", wraps=native_process._wait) as wait:
            start = time.monotonic()
            with self.assertRaises(subprocess.TimeoutExpired):
                native_process.run("face_gb", input="1 2 1 0 1 1\n", timeout=.1)
            self.assertLess(time.monotonic() - start, 5)
        pid = wait.call_args.args[0]
        with self.assertRaises(ChildProcessError):
            os.waitpid(pid, os.WNOHANG)

    def test_graph_proof_in_a_solver_with_replay_hooks(self):
        from engine.native_library import replay_scope
        from engine.polynomial import encode_sparse_row, parse
        equation = encode_sparse_row(parse("(x+y+z)^2-z*(x-y)^2", list("xyz")))
        request = f"smooth_reduced_graph 3 1\n{equation}\n"
        expected = program("graph_verify", request)
        self.assertEqual(expected.returncode, 0)
        self.assertTrue(expected.stdout)
        with replay_scope("auto"):
            forked = native_process.run("graph_verify", input=request)
        self.assertEqual((forked.returncode, forked.stdout), (expected.returncode, expected.stdout))

    def test_solver_that_read_its_c_stdin_to_the_end(self):
        # `python3 -` reads its program through C stdin and leaves its
        # end-of-file indicator set. The forked helper still reads its request.
        import sys
        from pathlib import Path
        request = json.dumps({"exponents": [[2, 0, 0], [0, 3, 0], [0, 0, 5]], "exhaustive": False})
        source = ("import sys\nfrom engine import native_process\n"
                  f"answer = native_process.run('newton_fan', input={request!r})\n"
                  "print(answer.returncode, answer.stdout, end='')\n")
        out = subprocess.run([sys.executable, "-"], input=source, capture_output=True, text=True, timeout=60,
                             cwd=Path(native_process.__file__).resolve().parents[1])
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(out.stdout, f"0 {program('newton_fan', request).stdout}")

    def test_long_running_helper_uses_the_given_descriptors(self):
        import socket
        ours, theirs = socket.socketpair()
        with open(os.devnull, "wb") as devnull, theirs:
            child = native_process.start("face_gb", ["--serve"], stdin=theirs.fileno(), stdout=theirs.fileno(),
                                         stderr=devnull.fileno())
        try:
            ours.settimeout(10)
            ours.sendall(b"1 2 1 0 1 1\n")
            self.assertEqual(ours.recv(128), b"nondegenerate 0\n")
            self.assertIsNone(child.poll())
        finally:
            ours.close()
            child.kill()
            child.wait()
        self.assertIsNotNone(child.returncode)


if __name__ == "__main__":
    unittest.main()
