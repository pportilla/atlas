"""The native device layers L2 and L3 (native/DEVICE.md) against independent references and the host."""
import ctypes
from fractions import Fraction
import json
import os
import random
import unittest
from unittest.mock import patch

from engine.gpu_devices import triton_device
from engine.matrix_algebra import matrix_analysis
from engine.native_library import _kernel, replay_scope

NARROW = (2147483647, 2147483629, 1000000007, 65537, 7)
WIDE = (2305843009213693967, 4611686018427387847, 2147483659)
FORCED = {"ATLAS_DEVICE_MIN_WORK": "0", "RESOLUTION_GPU_BACKEND": "triton"}


def native(request, compute):
    """Run one request of the device matrix entry; return its result and scope report."""
    function = _kernel().atlas_device_matrix
    function.argtypes, function.restype = [ctypes.c_char_p], ctypes.c_char_p
    with replay_scope(compute) as scope:
        reply = json.loads(function(json.dumps(request).encode("ascii")))
        report = scope.report() or {}
    if "error" in reply:
        raise ArithmeticError(reply["error"])
    return reply["result"], report


def random_matrix(rng, prime, rows, cols, rank=None):
    if rank is None:
        return [[rng.randrange(prime) for _ in range(cols)] for _ in range(rows)]
    left = [[rng.randrange(-4, 5) for _ in range(rank)] for _ in range(rows)]
    right = [[rng.randrange(-4, 5) for _ in range(cols)] for _ in range(rank)]
    return [[sum(left[i][t] * right[t][j] for t in range(rank)) % prime for j in range(cols)] for i in range(rows)]


def reference_echelon(rows, prime):
    """Gauss-Jordan over GF(p) in plain Python: the independent reference."""
    matrix = [list(row) for row in rows]
    pivots, rank, det = [], 0, 1
    width = len(matrix[0]) if matrix else 0
    for col in range(width):
        found = next((r for r in range(rank, len(matrix)) if matrix[r][col] % prime), None)
        if found is None:
            continue
        if found != rank:
            matrix[rank], matrix[found] = matrix[found], matrix[rank]
            det = -det
        det = det * matrix[rank][col] % prime
        inverse = pow(matrix[rank][col], -1, prime)
        matrix[rank] = [value * inverse % prime for value in matrix[rank]]
        for r in range(len(matrix)):
            if r != rank and matrix[r][col]:
                factor = matrix[r][col]
                matrix[r] = [(a - factor * b) % prime for a, b in zip(matrix[r], matrix[rank])]
        pivots.append(col)
        rank += 1
    square = len(matrix) == width
    return matrix, pivots, rank, (det % prime if square and rank == width else 0)


@unittest.skipUnless(hasattr(_kernel(), "atlas_device_matrix"), "Rebuild the native device layer")
class HostTwin(unittest.TestCase):
    """The host algorithm the echelon kernel mirrors, runnable without a GPU."""

    def test_host_echelon_matches_reference_and_flint(self):
        rng = random.Random(11)
        for prime in (*NARROW, *WIDE):
            for rows, cols, rank in ((5, 5, None), (7, 4, 3), (4, 9, None), (6, 6, 2)):
                matrix = random_matrix(rng, prime, rows, cols, rank)
                item = {"prime": str(prime), "rows": matrix}
                with self.subTest(prime=prime, shape=(rows, cols, rank)):
                    host, _ = native({"operation": "echelon-host", "matrices": [item]}, "cpu")
                    flint, _ = native({"operation": "echelon", "matrices": [item]}, "cpu")
                    expected, pivots, rank_found, det = reference_echelon(matrix, prime)
                    for result in (host[0], flint[0]):
                        self.assertEqual((result["matrix"], result["pivots"], result["rank"], result["det"]),
                                         (expected, pivots, rank_found, det))
                    for result in (host[0], flint[0]):
                        independent = [matrix[i] for i in result["rows"][:rank_found]]
                        self.assertEqual(reference_echelon(independent, prime)[2], rank_found)
                        self.assertEqual(sorted(result["rows"]), list(range(rows)))


@unittest.skipUnless(hasattr(_kernel(), "atlas_device_matrix") and triton_device(), "Requires a Triton device")
class DeviceLayers(unittest.TestCase):
    def setUp(self):
        patcher = patch.dict(os.environ, FORCED)
        patcher.start()
        self.addCleanup(patcher.stop)

    def assertDevice(self, report, algorithm=None):
        stages = report.get("device_stages", [])
        self.assertTrue(stages, report)
        if algorithm:
            self.assertIn(algorithm, {stage.get("algorithm") for stage in stages})

    def test_batched_echelon_matches_the_reference(self):
        rng = random.Random(3)
        for primes in (NARROW, WIDE):
            for rows, cols, rank in ((6, 6, None), (9, 5, 3), (5, 11, None), (12, 12, 7)):
                matrices = [random_matrix(rng, p, rows, cols, rank) for p in primes]
                request = {"operation": "echelon",
                           "matrices": [{"prime": str(p), "rows": m} for p, m in zip(primes, matrices)]}
                with self.subTest(primes=primes[0], shape=(rows, cols, rank)):
                    result, report = native(request, "gpu")
                    self.assertDevice(report, "batched")
                    for p, matrix, echelon in zip(primes, matrices, result):
                        expected, pivots, rank_found, det = reference_echelon(matrix, p)
                        self.assertEqual((echelon["matrix"], echelon["pivots"], echelon["rank"], echelon["det"]),
                                         (expected, pivots, rank_found, det))
                        # The first `rank` original rows are independent.
                        independent = [matrix[i] for i in echelon["rows"][:rank_found]]
                        self.assertEqual(reference_echelon(independent, p)[2], rank_found)

    def test_blocked_echelon_and_determinant_agree_with_the_host(self):
        rng = random.Random(5)
        for prime, rows, cols, rank in ((2147483629, 160, 160, None), (4611686018427387847, 140, 150, 90),
                                        (2305843009213693967, 170, 130, None)):
            item = {"prime": str(prime), "rows": random_matrix(rng, prime, rows, cols, rank)}
            with self.subTest(prime=prime, shape=(rows, cols)):
                device, report = native({"operation": "echelon", "matrices": [item]}, "gpu")
                host, _ = native({"operation": "echelon", "matrices": [item]}, "cpu")
                self.assertDevice(report, "blocked")
                for key in ("matrix", "pivots", "rank", "det"):
                    self.assertEqual(device[0][key], host[0][key], key)

    def test_augmented_echelon_matches_the_host_twin(self):
        rng = random.Random(9)
        item = {"prime": "1000000007", "rows": random_matrix(rng, 1000000007, 20, 16, 7)}
        request = {"matrices": [item], "pivot_columns": 12}
        device, report = native(dict(request, operation="echelon"), "gpu")
        host, _ = native(dict(request, operation="echelon-host"), "cpu")
        self.assertDevice(report)
        self.assertEqual(device, host)

    def test_rank_determinant_nullspace_and_products(self):
        rng = random.Random(13)
        items = [{"prime": str(p), "rows": random_matrix(rng, p, 9, 9, 6 if i % 2 else None)}
                 for i, p in enumerate((*NARROW[:3], *WIDE[:2]))]
        for operation in ("rank", "det", "nullspace"):
            with self.subTest(operation=operation):
                device, report = native({"operation": operation, "matrices": items}, "gpu")
                host, _ = native({"operation": operation, "matrices": items}, "cpu")
                self.assertDevice(report)
                self.assertEqual(device, host)
        for primes in ((2147483647,) * 3, (WIDE[0],) * 3):
            left = [{"prime": str(p), "rows": random_matrix(rng, p, 17, 23)} for p in primes]
            right = [{"prime": str(p), "rows": random_matrix(rng, p, 23, 11)} for p in primes]
            for factors in (right, right[:1]):
                request = {"operation": "product", "matrices": left, "right": factors}
                device, report = native(request, "gpu")
                host, _ = native(request, "cpu")
                self.assertDevice(report, "tiled")
                self.assertEqual(device, host)
                p = primes[0]
                b = factors[0]["rows"]
                expected = [[sum(x * y for x, y in zip(row, col)) % p for col in zip(*b)] for row in left[0]["rows"]]
                self.assertEqual(device[0], expected)

    def test_a_failed_launch_recomputes_on_the_host(self):
        rng = random.Random(17)
        item = {"prime": "2147483647", "rows": random_matrix(rng, 2147483647, 12, 12)}
        host, _ = native({"operation": "echelon", "matrices": [item]}, "cpu")
        with patch("engine.gpu_runtime.DeviceRuntime._launch", lambda self, *args: 1):
            device, report = native({"operation": "echelon", "matrices": [item]}, "gpu")
        self.assertEqual(device, host)
        self.assertFalse(report.get("device_stages"))
        with patch("engine.gpu_runtime.DeviceRuntime._allocate",
                   lambda self, size: self._guard(lambda: (_ for _ in ()).throw(RuntimeError("no memory")), 0)):
            device, report = native({"operation": "echelon", "matrices": [item]}, "gpu")
        self.assertEqual(device, host)
        self.assertTrue(any("no memory" in reason for reason in report.get("fallback_reasons", [])))

    def test_cpu_scope_installs_no_device(self):
        rng = random.Random(19)
        item = {"prime": "65537", "rows": random_matrix(rng, 65537, 10, 10)}
        _, report = native({"operation": "echelon", "matrices": [item]}, "cpu")
        self.assertFalse(report.get("device_stages"))

    def test_rational_echelon_and_determinant_through_matrix_analysis(self):
        rng = random.Random(23)
        cases = [[[Fraction(rng.randint(-9, 9), rng.randint(1, 5)) for _ in range(7)] for _ in range(7)]]
        left = [[rng.randint(-3, 3) for _ in range(4)] for _ in range(9)]
        right = [[Fraction(rng.randint(-5, 5), rng.randint(1, 3)) for _ in range(11)] for _ in range(4)]
        cases.append([[sum(a * b for a, b in zip(row, col)) for col in zip(*right)] for row in left])
        cases.append([[(2**200 if i == j else 0) + i * j + 1 for j in range(5)] for i in range(5)])
        for rows in cases:
            rhs = [rng.randint(-4, 4) for _ in rows]
            with self.subTest(shape=(len(rows), len(rows[0]))):
                cpu = matrix_analysis(rows, rhs=rhs, compute="cpu")
                gpu = matrix_analysis(rows, rhs=rhs, compute="gpu")
                for field in ("rank", "determinant", "pivot_columns", "rref", "kernel", "image", "solution"):
                    self.assertEqual(getattr(gpu, field), getattr(cpu, field), field)
                operations = {stage["operation"] for stage in gpu.execution["stages"]}
                self.assertIn("rational_echelon", operations)
                if len(rows) == len(rows[0]):
                    self.assertIn("rational_determinant", operations)

    def test_brieskorn_residue_uses_shifted_determinants(self):
        from engine.monodromy import _request
        from engine.point_geometry import encode_terms
        from engine.polynomial import parse
        terms = encode_terms(parse("x^4+y^4+z^4", ["x", "y", "z"]))
        request = dict(terms=terms, width=3, roots=None)
        with replay_scope("cpu"):
            host = _request("bernstein_sato", **request)
        with replay_scope("gpu") as scope:
            device = _request("bernstein_sato", **request)
            report = scope.report() or {}
        self.assertDevice(report)
        self.assertEqual(device, host)
        expected = {str(Fraction(-i, 4)): "1" for i in range(3, 10)}
        expected["-1"] = "2"
        self.assertEqual(device["multiplicities"], expected)

    def test_resultants_from_batched_sylvester_determinants(self):
        from engine.session_algebra import resultant
        from engine.session_polynomial import coordinates
        x, y, z = coordinates("x", "y", "z")
        cases = ((3*x**3 + 2*x*y - 5 + y**2*x**2, x**2*y/7 - 3*y + 7*x + 1, x),
                 ((x**2 + y**2 - 1) * z, x**3 - y*z + 2, x),
                 (x**4 - 2*x*y**3 + z, y**2*x**2 + z**2*y - 4, y))
        for f, g, v in cases:
            with self.subTest(f=str(f), g=str(g)):
                host = resultant(f, g, v, compute="cpu")
                device = resultant(f, g, v, compute="gpu")
                self.assertEqual(str(device), str(host))
                self.assertIn("resultant", {stage["operation"] for stage in device.execution["stages"]})


if __name__ == "__main__":
    unittest.main()
