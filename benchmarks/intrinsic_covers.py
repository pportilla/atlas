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


def stress_cases():
    for n in (4, 5, 6):
        g = f"(x^{n}+y^{n}+z^{n})"
        f = f"{g}^2+x^2*(y^{2*n}+2*z^{2*n})+x^{2*n+2}+y^{2*n+3}+3*z^{2*n+3}"
        yield f"branches_{n}", f, n+1, 2*n
    yield "orbit_27", "(x^3+y^3+z^3)^2+x^9+2*y^9+3*z^9", 28, 27
    g = "(z^3+z*y^3+x^9+x*y^4)"
    f = f"{g}^2+y^10+4*x^20+z^7"
    yield "mixed_xy", f"{f}+x^2*y^4*{g}", 3, 2
    yield "mixed_xyz", f"{f}+x*y^5*z^4", 3, 2


def finite_cases():
    """Exceptional curves over the intersection of two projective plane curves."""
    for n, c, degrees in ((2, 3, range(7, 20, 2)), (2, 5, (7,)), (3, 3, (11,)),
                          (3, 5, (11, 13)), (4, 3, (13,)), (4, 5, (13,)), (5, 3, (15,))):
        for m in degrees:
            f = f"(x^{n}+y^{n}+z^{n})^2+x^{m}+2*y^{m}+{c}*z^{m}"
            yield f"H{n}_{m}_{c}", f, n*m+1, n*m


def refined_cases():
    """Large collections of conjugate curves on a refined boundary."""
    h = "(x^2+y^2+z^2)"
    yield "triple_conic", h+"^3+x^8+2*y^8+3*z^8", 17, 16
    yield "double_conic", h+"^2+(y^3+2*z^3)^2+x^7+2*y^7+3*z^7", 8, 12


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


def solve(equation, vertices, edges, mode, cli):
    with TemporaryDirectory() as directory:
        path = Path(directory)/"resolution.json"
        raw = subprocess.check_output([cli, "resolve", equation, "--vars", "x,y,z",
                                       "--mode", "intrinsic", mode, "--json"], cwd=cli.parent)
        record = json.loads(raw)
        graph = record["dual_complex"]
        if (record["status"], graph["status"], len(graph["vertices"]), len(graph["cells"])) != (
                "resolved", "complete", vertices, edges):
            raise AssertionError((equation, record.get("diagnostic"), graph))
        path.write_bytes(raw)
        replay = subprocess.check_output([cli, "recompute-dual-complex", path], cwd=cli.parent)
        if json.loads(replay) != graph:
            raise AssertionError("Replay disagrees for " + equation)
        return record["elapsed_ms"]/1000, graph


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exhaustive", action="store_true", help="use Atlas's unbounded search")
    group = parser.add_mutually_exclusive_group()
    parser.set_defaults(selected=cases)
    group.add_argument("--stress", dest="selected", action="store_const", const=stress_cases,
                       help="run the larger branch and mixed-term examples")
    group.add_argument("--finite", dest="selected", action="store_const", const=finite_cases,
                       help="run the finite-centre examples")
    group.add_argument("--refined", dest="selected", action="store_const", const=refined_cases,
                       help="run the examples with refined intrinsic boundaries")
    parser.add_argument("--compare", type=Path, help="alternate the selected cases with a baseline Atlas CLI")
    parser.add_argument("--trials", type=int, help="trials per case (default 3 with --compare, otherwise 1)")
    args = parser.parse_args()
    if args.trials is not None and args.trials < 1:
        parser.error("--trials must be positive")
    trials = args.trials or (3 if args.compare else 1)
    mode = "--exhaustive" if args.exhaustive else "--quick"
    builds = [ROOT/"atlas"]
    if args.compare:
        builds.insert(0, args.compare.resolve())
    print(f"case          isolation ms   {mode} solve s" + ("    baseline s" if args.compare else ""))
    slower = []
    for index, (label, equation, vertices, edges) in enumerate(args.selected()):
        elapsed_ms = isolation(equation)
        samples = {cli: [] for cli in builds}
        expected = None
        for i in range(trials):
            for cli in (reversed(builds) if (index+i)%2 else builds):
                elapsed, graph = solve(equation, vertices, edges, mode, cli)
                if expected is not None and graph != expected:
                    raise AssertionError("Labelled graph changed for " + label)
                expected = graph
                samples[cli].append(elapsed)
        current = median(samples[builds[-1]])
        previous = median(samples[builds[0]])
        if current > previous:
            slower.append(label)
        print(f"{label:<12} {elapsed_ms:13.3f} {current:17.3f}" +
              (f" {previous:13.3f}" if args.compare else ""), flush=True)
    if slower:
        raise SystemExit("Higher median solve time for " + ", ".join(slower))
