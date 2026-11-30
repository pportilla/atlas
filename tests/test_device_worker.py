"""The warm worker of explicit GPU algebra requests keeps the guarantees of fresh workers."""
import os
import signal
import threading
import time
import unittest
from unittest.mock import patch

from engine import device_worker
from engine.algebra import calculate_algebra
from engine.native_library import _kernel
from engine.worker_process import WorkerGroup


def groebner(compute, generators=("x^2+2147483629*y-1", "x*y-2")):
    return {"operation": "groebner", "ring": {"variables": ["x", "y"], "order": "lex"},
            "operands": {"ideal": list(generators)}, "compute": compute}


# Eliminating y from two dense bivariate polynomials of degree 25 takes seconds.
SLOW = {"operation": "resultant", "compute": "gpu", "ring": {"variables": ["x", "y"], "order": "grevlex"},
        "operands": {"polynomial": "+".join(f"{(7*i*i+3)%97-48}*x^{i}*y^{(5*i)%26}" for i in range(26)) + "+x^25",
                     "other_polynomial": "+".join(f"{(11*i+5)%89-44}*x^{(3*i)%25}*y^{i}" for i in range(26))
                                         + "+x^24*y^25+1",
                     "variables": ["x"]}}


@unittest.skipUnless(_kernel() is not None, "requires the native rational kernel")
class WarmDeviceWorker(unittest.TestCase):
    def setUp(self):
        device_worker.shutdown()
        self.addCleanup(device_worker.shutdown)

    def test_gpu_requests_reuse_one_worker_and_other_policies_never_start_it(self):
        expected = calculate_algebra(groebner("cpu"))
        self.assertEqual(expected[0], 200)
        for compute in ("cpu", "auto"):
            self.assertEqual(calculate_algebra(groebner(compute))[1]["result"], expected[1]["result"])
            self.assertIsNone(device_worker.worker_pid())
        first = calculate_algebra(groebner("gpu"))
        pid = device_worker.worker_pid()
        self.assertIsNotNone(pid)
        second = calculate_algebra(groebner("gpu"))
        self.assertEqual(device_worker.worker_pid(), pid)
        for status, record in (first, second):
            self.assertEqual((status, record["result"]), (200, expected[1]["result"]))
            self.assertEqual(record["execution"]["requested"], "gpu")
        invalid = calculate_algebra(groebner("gpu", ("x^",)))
        self.assertEqual(invalid[0], 400)
        self.assertEqual(device_worker.worker_pid(), pid)

    def test_a_deadline_stops_the_worker_and_the_next_request_restarts_it(self):
        calculate_algebra(groebner("gpu"))
        pid = device_worker.worker_pid()
        status, record = calculate_algebra(SLOW, timeout=0.2)
        self.assertEqual((status, record["error"]["code"]), (422, "computation_limit"))
        self.assertIsNone(device_worker.worker_pid())
        self.assertFalse(os.path.exists(f"/proc/{pid}") and _alive(pid))
        self.assertEqual(calculate_algebra(groebner("gpu"))[0], 200)
        self.assertNotIn(device_worker.worker_pid(), (None, pid))

    def test_a_stopped_worker_is_replaced_or_reported(self):
        calculate_algebra(groebner("gpu"))
        pid = device_worker.worker_pid()
        # Stopped between requests: the next request starts a new worker.
        os.killpg(pid, signal.SIGKILL)
        _wait_gone(pid)
        self.assertEqual(calculate_algebra(groebner("gpu"))[0], 200)
        replacement = device_worker.worker_pid()
        self.assertNotIn(replacement, (None, pid))
        # Stopped during a request: the request reports a stopped worker.
        threading.Timer(0.3, lambda: os.killpg(replacement, signal.SIGKILL)).start()
        status, record = calculate_algebra(SLOW, timeout=30)
        self.assertEqual((status, record["error"]["code"]), (503, "worker_unavailable"))
        self.assertIsNone(device_worker.worker_pid())

    def test_a_busy_worker_sends_the_request_to_a_fresh_worker(self):
        calculate_algebra(groebner("gpu"))
        pid = device_worker.worker_pid()
        expected = calculate_algebra(groebner("cpu"))[1]["result"]
        with device_worker._warm.lock:
            status, record = calculate_algebra(groebner("gpu"))
        self.assertEqual((status, record["result"]), (200, expected))
        self.assertEqual(device_worker.worker_pid(), pid)

    def test_a_changed_environment_replaces_the_worker(self):
        calculate_algebra(groebner("gpu"))
        pid = device_worker.worker_pid()
        with patch.dict(os.environ, {"ATLAS_DEVICE_TEST_SETTING": "1"}):
            self.assertEqual(calculate_algebra(groebner("gpu"))[0], 200)
            self.assertNotIn(device_worker.worker_pid(), (None, pid))

    def test_an_idle_worker_exits_by_itself(self):
        with patch.dict(os.environ, {"ATLAS_DEVICE_WORKER_IDLE": "1"}):
            calculate_algebra(groebner("gpu"))
            pid = device_worker.worker_pid()
            _wait_gone(pid, seconds=10)
            self.assertEqual(calculate_algebra(groebner("gpu"))[0], 200)
            self.assertNotIn(device_worker.worker_pid(), (None, pid))

    def test_an_interruption_stops_the_worker(self):
        calculate_algebra(groebner("gpu"))
        pid = device_worker.worker_pid()
        with patch("engine.device_worker._read", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                calculate_algebra(groebner("gpu"))
        self.assertIsNone(device_worker.worker_pid())
        _wait_gone(pid)

    def test_closing_the_owner_stops_the_worker(self):
        owner = WorkerGroup()
        self.assertEqual(calculate_algebra(groebner("gpu"), timeout=30, owner=owner)[0], 200)
        pid = device_worker.worker_pid()
        self.assertIsNotNone(pid)
        owner.close()
        self.assertIsNone(device_worker.worker_pid())
        _wait_gone(pid)
        status, record = calculate_algebra(groebner("gpu"), timeout=30, owner=owner)
        self.assertEqual((status, record["error"]["code"]), (503, "worker_unavailable"))


def _alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    try:
        with open(f"/proc/{pid}/stat") as stat:
            return stat.read().split()[2] != "Z"
    except OSError:
        return False


def _wait_gone(pid, seconds=5):
    end = time.monotonic() + seconds
    while _alive(pid) and time.monotonic() < end:
        time.sleep(0.05)
    if _alive(pid):
        raise AssertionError(f"worker {pid} is still running")


if __name__ == "__main__":
    unittest.main()
