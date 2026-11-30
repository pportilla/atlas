"""Time repeated public algebra requests in one process under each compute policy.

The warm device worker (engine/device_worker.py) serves explicit GPU requests
after the first. Run this script at a commit before it to see the cost of a
fresh worker per GPU request.

    python3 benchmarks/device_worker.py /tmp/device-worker.json
"""
import json
import os
from pathlib import Path
import random
from statistics import median
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "0")

from engine.session_algebra import factor, groebner, ideal, resultant  # noqa: E402
from engine.session_polynomial import coordinates  # noqa: E402
x, y, z = coordinates("x", "y", "z")
rng = random.Random(2)
def dense(variables, degree, terms):
    total = 0
    for _ in range(terms):
        term = rng.randint(-50, 50) or 1
        for v in variables:
            term = term * v ** rng.randint(0, degree)
        total = total + term
    return total
f, g = dense([x, y], 12, 40) + x**12, dense([x, y], 12, 40) + x**11 + 1
small_f, small_g = x**3 + 2*x*y - 5, x**2*y - 3*y + 7*x + 1
I = ideal(x**2 + 2147483629*y - 1, x*y - 2)
cases = {
    "resultant deg12": lambda c: str(resultant(f, g, x, compute=c)),
    "resultant small": lambda c: str(resultant(small_f, small_g, x, compute=c)),
    "groebner lex": lambda c: str(groebner(I, compute=c)),
    "factor": lambda c: str(factor(x**6 - 1, compute=c)),
}
out = {}
for name, run in cases.items():
    for compute in ("cpu", "auto", "gpu"):
        times, answers = [], set()
        for _ in range(4):
            t = time.perf_counter(); answers.add(run(compute)); times.append(time.perf_counter() - t)
        out[f"{name} {compute}"] = [round(v * 1e3, 1) for v in times]
        print(f"{name:<18} {compute:<5} first {times[0]*1e3:8.1f} ms  later median {median(times[1:])*1e3:8.1f} ms  answers {len(answers)}", flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1)
