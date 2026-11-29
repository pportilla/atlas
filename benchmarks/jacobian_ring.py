"""Time graded Jacobian rings, multiplication maps and cycle classes through the public Atlas entry points.

Each case is an Atlas script run in the shared session, as at the prompt. The
timings separate four boundaries:

- fresh: a new session prepares the hypersurface and computes the result;
- prepared: the same computation on a Jacobian ring already prepared in this
  process (the native basis, graded indices and Hessian are reused);
- exact versus certified: an intersection number from exact reduction alone,
  and the same number with cofactors that verify_certificate checks;
- full experiment: one `jacobian-ring` algebra request through the worker,
  including process start, parsing, the native call and JSON output.

Ranks are always certified (a nonzero minor modulo a prime, and either the
shape or a factorization A = A[:, J] B); there is no separate candidate rank.

With a Singular executable on the PATH the driver also computes std(jacob(f))
in the ring dp, the dimension of kbase in the requested degree, and the normal
form of one product, and compares the dimensions and normal forms with Atlas.
Without Singular it records the comparison as skipped.

Example: python3 benchmarks/jacobian_ring.py --trials 5 --output benchmarks/jacobian-ring-host.json
"""
import argparse
import json
import os
import platform
import random
import re
import resource
import shutil
import subprocess
import sys
import time
from itertools import combinations_with_replacement
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from engine.algebra import calculate_algebra  # noqa: E402
from engine.session import new_session  # noqa: E402


def names(N):
    return [f"x{i}" for i in range(N)]


def declare(N):
    return ", ".join(names(N)) + " = coordinates(" + ", ".join(f'"{v}"' for v in names(N)) + ")\n"


def dense_form(rng, N, degree, bound=9):
    terms = []
    for combo in combinations_with_replacement(range(N), degree):
        c = rng.randint(-bound, bound) or 1
        terms.append(f"{c}*" + "*".join(f"x{i}" for i in combo))
    return " + ".join(terms).replace("+ -", "- ")


def split_diagonal(p, d):
    F = " + ".join(f"x{2 * i}^{d} - x{2 * i + 1}^{d}" for i in range(p + 1))
    f = ", ".join(f"x{2 * i} - x{2 * i + 1}" for i in range(p + 1))
    g = ", ".join(" + ".join(f"x{2 * i}^{d - 1 - k}*x{2 * i + 1}^{k}" for k in range(d)) for i in range(p + 1))
    return F, f, g


def cases():
    """Each case: the hypersurface, a setup script, the timed statements and their fresh/prepared split."""
    out = []
    F = "x0*x1 + x2*x3"
    out.append(dict(name="quadric-rulings", N=4, F=F, setup="",
                    work="L1 = complete_intersection_cycle(J, [x0, x2], [x1, x3])\n"
                         "L2 = complete_intersection_cycle(J, [x0, x3], [x1, x2])\n"
                         "N = intersection_number(L1, L2)\n"
                         "C = intersection_number(L1, L2, certificate=True)\n",
                    check="print(N.value, C.value, verify_certificate(C.certificate).valid)",
                    expect="1 1 True"))
    F = "x0^4 + x1^4 + x2^4 + x3^4"
    out.append(dict(name="fermat-quartic-surface", N=4, F=F, setup="",
                    work="M = multiplication_map(J, x0^2*x1^2 + x2*x3^3, 4)\nr = M.rank\n",
                    check="print(J.piece(4).dimension, M.shape, r)", expect="19 (1, 19) 1",
                    singular=dict(degree=4, product="x0^2*x1^2*x2^2*x3^2")))
    F, f, g = split_diagonal(2, 6)
    out.append(dict(name="split-sextic-fourfold-plane", N=6, F=F,
                    setup=f"Z = complete_intersection_cycle(J, [{f}], [{g}])\n",
                    work="M = multiplication_map(J, Z.determinant, 6)\nr = M.rank\nK = M.kernel_certificate\n"
                         "S = intersection_number(Z, Z)\n",
                    certified="C = intersection_number(Z, Z, certificate=True)\n",
                    check="print(M.shape, r, M.nullity, S.value)", expect="(426, 426) 19 407 21",
                    singular=dict(degree=12, product="x0^4*x2^4*x4^4")))
    F = "x0^5*x1 + x0*x1^5 + x2^5*x3 + x2*x3^5 + x4^5*x5 + x4*x5^5"
    out.append(dict(name="nondiagonal-sextic-fourfold-planes", N=6, F=F,
                    setup="Z = complete_intersection_cycle(J, [x0, x2, x4], [x0^4*x1 + x1^5, x2^4*x3 + x3^5, x4^4*x5 + x5^5])\n"
                          "W = complete_intersection_cycle(J, [x1, x3, x5], [x0^5 + x0*x1^4, x2^5 + x2*x3^4, x4^5 + x4*x5^4])\n",
                    work="M = multiplication_map(J, Z.determinant, 6)\nr = M.rank\n"
                         "a = intersection_number(Z, Z)\nb = intersection_number(Z, W)\n",
                    certified="C = intersection_number(Z, W, certificate=True)\n",
                    check="print(M.shape, r, a.value, b.value)", expect="(426, 426) 19 21 0",
                    singular=dict(degree=12, product="x0^4*x1^2*x2^3*x3*x4^2")))
    F = " + ".join(f"x{i}^6" for i in range(6))
    out.append(dict(name="fermat-sextic-fourfold-middle-piece", N=6, F=F, setup="",
                    work="B = J.piece(12).basis\n", check="print(len(B), J.piece(18).dimension)", expect="1751 426",
                    singular=dict(degree=12, product="x0^4*x1^4*x2^4")))
    F = " + ".join(f"x{i}^3" for i in range(6))
    planes = []
    for pairs in (((0, 1), (2, 3), (4, 5)), ((0, 2), (1, 3), (4, 5)), ((0, 3), (1, 2), (4, 5))):
        f = ", ".join(f"x{a} + x{b}" for a, b in pairs)
        g = ", ".join(f"x{a}^2 - x{a}*x{b} + x{b}^2" for a, b in pairs)
        planes.append(f"complete_intersection_cycle(J, [{f}], [{g}])")
    out.append(dict(name="cubic-fourfold-plane-relation", N=6, F=F,
                    setup="".join(f"P{k} = {plane}\n" for k, plane in enumerate(planes)),
                    work="R = class_relations([P0, P1, P2, J.polarization])\n",
                    certified="C = class_relations([P0, P1, P2, J.polarization], certificate=True)\n",
                    check="print(R.rank, len(R.relations))", expect="3 1"))
    u, v, s, t = "(x0 + 2*x1 - x3)", "(x1 + x2)", "(x2 - 3/2*x3 + x0)", "(x3 + x1)"
    out.append(dict(name="transformed-quartic-surface-line", N=4,
                    F=f"{u}^4 - {v}^4 + {s}^4 - {t}^4",
                    setup=f"Z = complete_intersection_cycle(J, [{u} - {v}, {s} - {t}], "
                          f"[{u}^3 + {u}^2*{v} + {u}*{v}^2 + {v}^3, {s}^3 + {s}^2*{t} + {s}*{t}^2 + {t}^3])\n",
                    work="M = multiplication_map(J, Z.determinant, 4)\nr = M.rank\nS = intersection_number(Z, Z)\n",
                    certified="C = intersection_number(Z, Z, certificate=True)\n",
                    check="print(r, S.value)", expect="1 -2"))
    rng = random.Random(1)
    F = dense_form(rng, 6, 4)
    P = dense_form(rng, 6, 6)
    out.append(dict(name="dense-quartic-fourfold", N=6, F=F, setup="", expensive=True,
                    work=f"M = multiplication_map(J, {P}, 4)\nr = M.rank\n",
                    check="print(J.smooth, M.shape, r)", expect="True (21, 90) 21"))
    return out


def run(source):
    session = new_session(None)
    started = time.perf_counter()
    for _ in session.run(source):
        pass
    return time.perf_counter() - started, session


def capture(source):
    session = new_session(None)
    from io import StringIO
    from contextlib import redirect_stdout
    buffer = StringIO()
    with redirect_stdout(buffer):
        for _ in session.run(source):
            pass
    return buffer.getvalue().strip()


def time_case(case, trials):
    header = declare(case["N"])
    prepare = header + f"J = jacobian_ring({case['F']})\n"
    record = {"name": case["name"], "variables": case["N"], "polynomial": case["F"], "trials": trials}
    output = capture(prepare + case["setup"] + case["work"] + case["check"] + "\n")
    record["output"] = output
    record["agrees"] = output == case["expect"]
    fresh, prepared, certified, preparation = [], [], [], []
    for _ in range(trials):
        seconds, _ = run(prepare)
        preparation.append(seconds)
        seconds, session = run(prepare + case["setup"] + case["work"])
        fresh.append(seconds)
        # The same work again on the prepared ring of this session.
        started = time.perf_counter()
        for _ in session.run(case["work"]):
            pass
        prepared.append(time.perf_counter() - started)
        if "certified" in case:
            started = time.perf_counter()
            for _ in session.run(case["certified"]):
                pass
            certified.append(time.perf_counter() - started)
    record["seconds"] = {"prepare": preparation, "fresh": fresh, "prepared": prepared}
    if certified:
        record["seconds"]["certified_on_prepared"] = certified
    record["median_seconds"] = {key: median(values) for key, values in record["seconds"].items()}
    record["peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return record


def time_worker(case, trials):
    """The same hypersurface through one algebra request in a fresh worker process."""
    steps = [{"action": "summary"}]
    if case["name"] == "split-sextic-fourfold-plane":
        F, f, g = split_diagonal(2, 6)
        cycle = {"cycle": {"equations": [x.strip() for x in f.split(",")], "cofactors": [x.strip() for x in g.split(",")]}}
        steps = [{"action": "class", "spec": cycle}, {"action": "intersection", "left": {"id": 0}, "right": {"id": 0}}]
    request = {"operation": "jacobian-ring", "ring": {"variables": names(case["N"])},
               "operands": {"polynomial": case["F"], "steps": steps}, "compute": "cpu"}
    times, sizes = [], []
    for _ in range(trials):
        started = time.perf_counter()
        status, record = calculate_algebra(request)
        times.append(time.perf_counter() - started)
        sizes.append(len(json.dumps(record)))
        if status != 200:
            return {"status": status, "error": record.get("error")}
    return {"seconds": times, "median_seconds": median(times), "response_bytes": sizes[0],
            "steps": [s.get("result", {}).get("value") for s in record["result"]["steps"]]}


def singular_comparison(case):
    executable = shutil.which("Singular")
    if executable is None or "singular" not in case:
        return {"status": "skipped", "reason": "no Singular executable on the PATH" if executable is None
                else "no Singular comparison defined for this case"}
    spec = case["singular"]
    variables = ",".join(names(case["N"]))
    script = (f"option(redSB); option(redTail);\nring r = 0, ({variables}), dp;\n"
              f"poly f = {case['F']};\nint t0 = rtimer;\nideal j = std(jacob(f));\n"
              f"int t1 = rtimer;\nprint(vdim(j));\nprint(size(kbase(j, {spec['degree']})));\n"
              f"print(reduce({spec['product']}, j));\nprint(t1 - t0);\nquit;\n")
    result = subprocess.run([executable, "-q", "--no-rc", "--ticks-per-sec", "1000"], input=script, text=True,
                            capture_output=True, timeout=600)
    lines = result.stdout.split()
    if result.returncode or len(lines) < 4:
        return {"status": "failed", "stderr": result.stderr[-500:]}
    header = declare(case["N"])
    atlas = capture(header + f"J = jacobian_ring({case['F']})\n"
                    f"print(J.length)\nprint(J.piece({spec['degree']}).dimension)\n"
                    f"print(J.element({spec['product']}).representative)\n").splitlines()
    return {"status": "compared", "singular_std_ms": int(lines[-1]),
            "length_agrees": lines[0] == atlas[0], "piece_dimension_agrees": lines[1] == atlas[1],
            "singular_normal_form": " ".join(lines[2:-1]), "atlas_normal_form": atlas[2]}


def machine():
    cpu = platform.processor()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        found = re.search(r"^model name\s*:\s*(.+)$", cpuinfo.read_text(), re.M)
        cpu = found[1] if found else cpu
    revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--", "native", "engine"], cwd=ROOT,
                                capture_output=True, text=True).stdout.strip())
    compiler = subprocess.run(["c++", "--version"], capture_output=True, text=True).stdout.splitlines()[:1]
    flint = subprocess.run(["pkg-config", "--modversion", "flint"], capture_output=True, text=True).stdout.strip()
    return {"cpu": cpu, "logical_cpus": os.cpu_count(), "platform": platform.platform(),
            "python": platform.python_version(), "compiler": compiler[0] if compiler else None,
            "flags": "-O3 -std=c++17 (native/groebner.mk)", "flint": flint,
            "revision": revision, "uncommitted_changes": dirty,
            "load_average": os.getloadavg() if hasattr(os, "getloadavg") else None,
            "threads": "single-threaded native calls; no affinity set"}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--trials", type=int, default=5, help="measured trials per case (one warm-up is not counted)")
    parser.add_argument("--expensive-trials", type=int, default=1, help="trials for the dense cases")
    parser.add_argument("--skip-expensive", action="store_true", help="omit the dense fourfold")
    parser.add_argument("--output", type=Path, help="write the JSON report here")
    args = parser.parse_args()
    report = {"machine": machine(), "protocol": {
        "warm_up": "one untimed run of each case, which also checks its printed output",
        "cache": "every fresh trial uses a new session and a new native context; prepared trials reuse the "
                 "context of the preceding fresh trial",
        "certification": "ranks are always certified; 'certified_on_prepared' adds intersection or relation cofactors"},
        "cases": []}
    for case in cases():
        if case.get("expensive") and args.skip_expensive:
            continue
        trials = args.expensive_trials if case.get("expensive") else args.trials
        entry = time_case(case, trials)
        entry["worker"] = time_worker(case, 1 if case.get("expensive") else min(3, trials))
        entry["singular"] = singular_comparison(case)
        report["cases"].append(entry)
        medians = entry["median_seconds"]
        print(f"{case['name']}: agrees={entry['agrees']} " +
              " ".join(f"{k}={v * 1000:.1f}ms" for k, v in medians.items()) +
              f" worker={entry['worker'].get('median_seconds', 0) * 1000:.1f}ms singular={entry['singular']['status']}",
              flush=True)
    rng = random.Random(1)
    dense = dense_form(rng, 6, 6)
    started = time.perf_counter()
    status, record = calculate_algebra({"operation": "jacobian-ring", "ring": {"variables": names(6)},
                                        "operands": {"polynomial": dense, "steps": [], "seconds": 30}})
    report["dense_sextic_fourfold"] = {"seconds_budget": 30, "elapsed": time.perf_counter() - started,
                                       "status": status, "error": record.get("error")}
    print(f"dense-sextic-fourfold: status={status} {record.get('error', {}).get('code')}", flush=True)
    if args.output:
        args.output.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
