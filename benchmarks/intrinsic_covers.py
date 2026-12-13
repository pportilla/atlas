"""Time Atlas isolation, then resolve and replay each intrinsic graph."""
import argparse
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from engine import native_polynomial as np
from engine.origin_backend import _isolated
from engine.polynomial import parse_expression


def cases():
    for t, extra, size in ((0, "x^10", 5), (1, "y^5", 3)):
        g = f"(z^3+{t}*z*y^3+x^9+x*y^4)"
        f = f"{g}^2+y^10+4*x^20+z^7"
        yield f"original_{t}", f, size, size-1
        yield f"mixed_{t}", f"{f}+{extra}*{g}", size, size-1
    yield "quintic", "(x^5+y^5+z^5)^2+x^6*(x^5+y^5+z^5)+x^12+2*y^12+3*z^12", 1, 0
    for n in (3, 4):
        g = f"(x^{n}+y^{n}+z^{n})"
        yield f"cubic_{n}", f"{g}^3+x^{n+1}*{g}^2+x^{3*n+3}+2*y^{3*n+3}+3*z^{3*n+3}", 1, 0
    yield "branches", "(x^3+y^3+z^3)^2+x^2*(y^6+2*z^6)+x^8+y^9+3*z^9", 4, 6


def isolation(equation, trials=3):
    axes = np.symbols("x y z")
    f = np.from_terms(axes, parse_expression(equation, list("xyz")))
    samples = []
    for _ in range(trials+1):
        start = perf_counter()
        answer = _isolated(axes, f)
        samples.append(perf_counter()-start)
        if not answer:
            raise AssertionError(equation)
    return median(samples[1:])*1000


def solve(equation, vertices, edges, mode):
    with TemporaryDirectory() as directory:
        path = Path(directory)/"resolution.json"
        raw = subprocess.check_output([ROOT/"atlas", "resolve", equation, "--vars", "x,y,z",
                                       "--mode", "intrinsic", mode, "--json"])
        record = json.loads(raw)
        graph = record["dual_complex"]
        if (record["status"], graph["status"], len(graph["vertices"]), len(graph["cells"])) != (
                "resolved", "complete", vertices, edges):
            raise AssertionError((equation, record.get("diagnostic"), graph))
        path.write_bytes(raw)
        replay = subprocess.check_output([ROOT/"atlas", "recompute-dual-complex", path])
        if json.loads(replay) != graph:
            raise AssertionError("Replay disagrees for " + equation)
        return record["elapsed_ms"]/1000


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exhaustive", action="store_true", help="use Atlas's unbounded search")
    mode = "--exhaustive" if parser.parse_args().exhaustive else "--quick"
    print(f"case          isolation ms   {mode} solve s")
    for label, equation, vertices, edges in cases():
        elapsed_ms = isolation(equation)
        elapsed = solve(equation, vertices, edges, mode)
        print(f"{label:<12} {elapsed_ms:13.3f} {elapsed:17.3f}", flush=True)
