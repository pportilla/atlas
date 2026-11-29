"""Time the native device layers L2-L4 (native/DEVICE.md) on the CPU and the GPU.

Each case runs the same input with compute="cpu" and compute="gpu", checks that
both answers agree, and records the median wall time of several trials after a
warm-up. Wall times include packing, transfers and host certificates.

    python3 benchmarks/device_layers.py --trials 5 --output benchmarks/device-layers-rtx5060ti.json
"""
import argparse
import ctypes
from fractions import Fraction
import json
import os
from pathlib import Path
import platform
import random
from statistics import median
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "0")

from engine.gpu_devices import triton_device  # noqa: E402
from engine.matrix_algebra import matrix_analysis  # noqa: E402
from engine.native_library import _kernel, replay_scope  # noqa: E402

NARROW, WIDE = 2147483629, 2305843009213693967


def native(request, compute):
    function = _kernel().atlas_device_matrix
    function.argtypes, function.restype = [ctypes.c_char_p], ctypes.c_char_p
    with replay_scope(compute) as scope:
        reply = json.loads(function(json.dumps(request).encode("ascii")))
        stages = (scope.report() or {}).get("device_stages", [])
    return reply["result"], stages


def timed(run, trials):
    run()  # warm-up: kernel compilation and device start-up
    samples, result = [], None
    for _ in range(trials):
        started = perf_counter()
        result = run()
        samples.append(perf_counter() - started)
    return median(samples), result


def layer2_cases():
    for prime in (NARROW, WIDE):
        bits = 31 if prime == NARROW else 61
        for n in (256, 512, 1024, 2048):
            yield f"L2 echelon {n}x{n}, {bits}-bit prime", {
                "operation": "echelon", "summary": True,
                "matrices": [{"prime": str(prime), "random": [n, n, 1]}]}
        for count, n in ((64, 64), (64, 128), (32, 256)):
            yield f"L2 echelon batch {count} x {n}x{n}, {bits}-bit primes", {
                "operation": "echelon", "summary": True,
                "matrices": [{"prime": str(prime), "random": [n, n, i]} for i in range(count)]}
        for n in (512, 1024, 2048):
            yield f"L2 product {n}x{n}x{n}, {bits}-bit prime", {
                "operation": "product", "summary": True,
                "matrices": [{"prime": str(prime), "random": [n, n, 1]}],
                "right": [{"prime": str(prime), "random": [n, n, 2]}]}


def layer3_cases():
    rng = random.Random(1)
    for n, scale in ((60, 10**6), (120, 10**6), (200, 10)):
        rows = [[rng.randint(-scale, scale) for _ in range(n)] for _ in range(n)]
        yield f"L3 matrix_analysis {n}x{n}, entries below {scale}", rows
    rank = 40
    left = [[rng.randint(-5, 5) for _ in range(rank)] for _ in range(150)]
    right = [[Fraction(rng.randint(-9, 9), rng.randint(1, 4)) for _ in range(140)] for _ in range(rank)]
    yield "L3 matrix_analysis 150x140 of rank 40", [[sum(a * b for a, b in zip(r, c)) for c in zip(*right)] for r in left]


def layer4_cases():
    from engine.session_polynomial import coordinates
    rng = random.Random(2)
    x, y, z = coordinates("x", "y", "z")

    def dense(variables, degree, terms):
        total = 0
        for _ in range(terms):
            term = rng.randint(-50, 50) or 1
            for v in variables:
                term = term * v ** rng.randint(0, degree)
            total = total + term
        return total
    yield "L4 resultant, bivariate degree 12", (dense([x, y], 12, 40) + x**12, dense([x, y], 12, 40) + x**11 + 1, x)
    yield "L4 resultant, trivariate degree 5", (dense([x, y, z], 5, 30) + x**5, dense([x, y, z], 5, 30) + x**4 + 3, x)
    rng.seed(2)
    yield "L4 resultant, bivariate degree 25", (dense([x, y], 25, 80) + x**25, dense([x, y], 25, 80) + x**24 + 1, x)
    yield "L4 resultant, trivariate degree 8", (dense([x, y, z], 8, 60) + x**8, dense([x, y, z], 8, 60) + x**7 + 3, x)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--output")
    parser.add_argument("--layers", default="2,3,4")
    args = parser.parse_args()
    device = triton_device()
    if device is None:
        raise SystemExit("This benchmark needs a usable Triton device.")
    layers = set(args.layers.split(","))
    rows = []

    def record(name, cpu, gpu, same, stages):
        row = dict(case=name, cpu_ms=round(cpu * 1e3, 2), gpu_ms=round(gpu * 1e3, 2),
                   speedup=round(cpu / gpu, 2), agree=same, device_stages=sorted(stages))
        rows.append(row)
        print(f"{name:<52} cpu {row['cpu_ms']:>9.2f} ms  gpu {row['gpu_ms']:>9.2f} ms  "
              f"x{row['speedup']:<6} {'agree' if same else 'DIFFER'}  {','.join(row['device_stages'])}", flush=True)

    if "2" in layers:
        for name, request in layer2_cases():
            cpu, (host, _) = timed(lambda: native(request, "cpu"), args.trials)
            gpu, (answer, stages) = timed(lambda: native(request, "gpu"), args.trials)
            record(name, cpu, gpu, host == answer, {s.get("algorithm", s["operation"]) for s in stages})
    if "3" in layers:
        for name, matrix in layer3_cases():
            cpu, host = timed(lambda: matrix_analysis(matrix, compute="cpu"), args.trials)
            gpu, answer = timed(lambda: matrix_analysis(matrix, compute="gpu"), args.trials)
            same = all(getattr(host, f) == getattr(answer, f) for f in ("rank", "determinant", "rref", "kernel"))
            record(name, cpu, gpu, same, {s["operation"] for s in answer.execution["stages"] if s["backend"] == "triton"})
    if "4" in layers:
        from engine.session_algebra import resultant
        for name, (f, g, v) in layer4_cases():
            cpu, host = timed(lambda: resultant(f, g, v, compute="cpu"), args.trials)
            gpu, answer = timed(lambda: resultant(f, g, v, compute="gpu"), args.trials)
            stages = {s["operation"] for s in answer.execution["stages"] if s["backend"] == "triton"}
            record(name, cpu, gpu, str(host) == str(answer), stages)

    if args.output:
        conditions = {"device": device["name"], "runtime": device["runtime"], "architecture": device["architecture"],
                      "cpu": platform.processor() or platform.machine(), "python": platform.python_version(),
                      "trials": args.trials, "statistic": "median wall time after one warm-up",
                      "protocol": "Same input with compute=cpu and compute=gpu in one process; answers compared."}
        try:
            import torch
            import triton
            conditions.update(torch=torch.__version__, triton=triton.__version__)
        except ImportError:
            pass
        Path(args.output).write_text(json.dumps({"conditions": conditions, "cases": rows}, indent=2) + "\n")


if __name__ == "__main__":
    main()
