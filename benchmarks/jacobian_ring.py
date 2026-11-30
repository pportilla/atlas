"""Time graded Jacobian rings, multiplication maps and cycle classes through the public Atlas entry points.

Protocol 2 (handoff F10, section 12.2). Each case is an Atlas script run in the shared session, as at the
prompt, plus the same workload as one `jacobian-ring` algebra request. Every trial is kept, and the report
separates the timing categories listed in CATEGORIES: preparation, fresh and prepared computation, the extra
cost of certification, the verifier, kernel certificates apart from kernel materialization, serialization,
process startup, and end-to-end runs of a script and of a worker request. A category a case does not
measure is labelled "not_measured" with the reason.

Every case has exact expected values (integers, rationals, tuples and native polynomial equality, never
printed text). They are checked on the warm-up and after every timed trial, the worker results and the
certificates included. A case with any disagreement or failure is marked invalid: its timings move to
`invalid_timings` without medians, and the driver exits with status 1 after writing the report.

The report records the commit and, when the tree is dirty, a digest of a patch that recreates the source
state from that commit, untracked inputs included (written next to the report). It also records hashes of
the native binaries and loaded libraries, the compile command, dependency versions, the CPU, devices,
threading and runtime settings, the deterministic inputs and every workload.

With a Singular executable (--singular, default: Singular on the PATH) cases with a comparison also run
std(jacob(f)) in the ring dp, vdim, kbase in one degree and reduce of one polynomial in matched trials. The
normal form is parsed into the Atlas coordinate ring and compared with the Atlas normal form by exact native
equality. Without an executable the comparison is recorded as skipped.

Reports are never overwritten. Without --output the driver writes
benchmarks/jacobian-ring-<cpu>-<date>-<revision>[-dirty-<patch>].json.

    python3 benchmarks/jacobian_ring.py --trials 5
    python3 benchmarks/jacobian_ring.py --trials 1 --skip-expensive --output local/jacobian-ring-smoke.json
"""
import argparse
import ctypes
from datetime import datetime, timezone
from fractions import Fraction
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import re
import resource
import shutil
from statistics import median
import subprocess
import sys
import tempfile
import time
from itertools import combinations_with_replacement

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from engine.algebra import calculate_algebra  # noqa: E402
from engine.jacobian_ring import _library, verify  # noqa: E402
from engine.native_library import _LIBRARY  # noqa: E402
from engine.session import new_session  # noqa: E402
from engine.session_algebra import polynomial  # noqa: E402

PROTOCOL = 2
# Reports of earlier protocols: historical evidence, never rewritten by this driver.
HISTORICAL_REPORTS = frozenset({"jacobian-ring-ryzen-7800x3d.json"})
# The inputs that determine what is measured. The source digest and the patch cover exactly these.
SOURCE_PATHS = ("native", "engine", "atlas", "Makefile", "requirements.txt", "benchmarks/jacobian_ring.py")
SEED = 1
LIBRARY_PATTERN = re.compile(r"lib(flint|gmp|gmpxx|mpfr|jsoncpp|stdc\+\+|gomp|ntl|OpenCL|cuda|amdhip64)[.-]")

CATEGORIES = {
    "startup": "Process start, imports and kernel load: `atlas run` of an empty script, and a Python process "
               "that imports the session and loads the native kernel. Measured once per run, not per case.",
    "preparation": "`J = jacobian_ring(F)` alone in a new session whose coordinates are already declared: "
                   "derivatives, the reduced basis of J_F, the smoothness test and the Hilbert series.",
    "fresh": "A new session with declared coordinates prepares F and runs the case's setup and work statements.",
    "prepared": "The same work statements again in that session, reusing the prepared ring and its setup classes.",
    "certification_extra": "The case's certified statements (certificate=True) after the prepared work: the extra "
                            "cost of the cofactor lift and its exact check.",
    "verifier": "verify_certificate on one already computed certificate, per certificate expression.",
    "kernel_certificate": "M.kernel_certificate on a new operator whose rank is known: the exact kernel and its "
                          "certificate in the native module.",
    "kernel_materialization": "M.kernel after M.kernel_certificate: wrapping the computed kernel vectors as "
                              "session classes.",
    "serialization": "The first .json of a value computed in the trial: its saved record, replay script and JSON text.",
    "end_to_end_script": "`atlas run` of the case script (coordinates, preparation, setup, work and certified "
                         "statements) in a new process, startup included.",
    "end_to_end_worker": "One `jacobian-ring` algebra request through calculate_algebra with steps matching the "
                         "session work: worker process start, parsing, one native experiment and the JSON reply.",
    "end_to_end_worker_summary_only": "The same request with no steps: the worker prepares F and returns its "
                                      "summary only. Comparable with the historical worker column, not with the "
                                      "session columns.",
}


# ---------------------------------------------------------------------------
# Deterministic inputs.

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


def ci(equations, cofactors):
    return {"cycle": {"equations": list(equations), "cofactors": list(cofactors)}}


def ci_statement(name, spec):
    cycle = spec["cycle"]
    return (f"{name} = complete_intersection_cycle(J, [{', '.join(cycle['equations'])}], "
            f"[{', '.join(cycle['cofactors'])}])\n")


def split_diagonal(p, d):
    F = " + ".join(f"x{2 * i}^{d} - x{2 * i + 1}^{d}" for i in range(p + 1))
    f = [f"x{2 * i} - x{2 * i + 1}" for i in range(p + 1)]
    g = [" + ".join(f"x{2 * i}^{d - 1 - k}*x{2 * i + 1}^{k}" for k in range(d)) for i in range(p + 1)]
    return F, ci(f, g)


def step_class(spec):
    return {"action": "class", "spec": spec}


def step_intersection(left, right, certificate=False):
    return {"action": "intersection", "left": {"id": left}, "right": {"id": right}, "certificate": certificate}


def exact_fraction(text):
    return Fraction(text)


def check(label, compute, expected):
    return (label, compute, expected)


def certificate_valid(certificate):
    return verify(certificate)["valid"]


def cases():
    """Each case: the hypersurface, its statements by phase, exact checks and the matched worker steps."""
    out = []
    L1, L2 = ci(["x0", "x2"], ["x1", "x3"]), ci(["x0", "x3"], ["x1", "x2"])
    out.append(dict(
        name="quadric-rulings", N=4, F="x0*x1 + x2*x3", setup="",
        work=ci_statement("L1", L1) + ci_statement("L2", L2) +
        "N = intersection_number(L1, L2)\nC = intersection_number(L1, L2, certificate=True)\n",
        checks=[check("N.value", lambda v: v["N"].value, 1), check("C.value", lambda v: v["C"].value, 1)],
        verify=["C.certificate"], serialize=["N", "C"],
        worker=lambda v, L1=L1, L2=L2: [step_class(L1), step_class(L2), step_intersection(0, 1),
                                        step_intersection(0, 1, True)],
        worker_checks=[check("steps[2].value", lambda s: exact_fraction(s[2]["value"]), 1),
                       check("steps[3].value", lambda s: exact_fraction(s[3]["value"]), 1),
                       check("steps[3].certificate", lambda s: certificate_valid(s[3]["certificate"]), True)]))
    out.append(dict(
        name="fermat-quartic-surface", N=4, F="x0^4 + x1^4 + x2^4 + x3^4", setup="",
        work="M = multiplication_map(J, x0^2*x1^2 + x2*x3^3, 4)\nr = M.rank\n",
        checks=[check("J.piece(4).dimension", lambda v: v["J"].piece(4).dimension, 19),
                check("M.shape", lambda v: v["M"].shape, (1, 19)), check("r", lambda v: v["r"], 1)],
        verify=["M.rank_certificate"], serialize=["M"],
        worker=lambda v: [{"action": "multiplication", "polynomial": "x0^2*x1^2 + x2*x3^3", "source_degree": 4},
                          {"action": "operator_rank", "operator": 0}],
        worker_checks=[check("steps[0].shape", lambda s: (s[0]["rows"], s[0]["columns"]), (1, 19)),
                       check("steps[1].rank", lambda s: s[1]["rank"], 1)],
        singular=dict(degree=4, product="x0^2*x1^2*x2^2*x3^2")))
    F, Z = split_diagonal(2, 6)
    out.append(dict(
        name="split-sextic-fourfold-plane", N=6, F=F, setup=ci_statement("Z", Z),
        work="M = multiplication_map(J, Z.determinant, 6)\nr = M.rank\nK = M.kernel_certificate\n"
             "S = intersection_number(Z, Z)\n",
        certified="C = intersection_number(Z, Z, certificate=True)\n",
        checks=[check("M.shape", lambda v: v["M"].shape, (426, 426)), check("r", lambda v: v["r"], 19),
                check("M.nullity", lambda v: v["M"].nullity, 407), check("S.value", lambda v: v["S"].value, 21)],
        certified_checks=[check("C.value", lambda v: v["C"].value, 21)],
        verify=["C.certificate", "M.rank_certificate", "K"], serialize=["M", "S", "C"],
        kernel=dict(setup="M = multiplication_map(J, Z.determinant, 6)\nr = M.rank\n", nullity=407),
        worker=lambda v, Z=Z: [step_class(Z), {"action": "multiplication", "polynomial": str(v["Z"].determinant),
                                               "source_degree": 6},
                          {"action": "operator_rank", "operator": 0, "kernel": True, "certificate": True},
                          step_intersection(0, 0)],
        worker_checks=[check("steps[2].rank", lambda s: (s[2]["rank"], s[2]["nullity"]), (19, 407)),
                       check("steps[2].certificate", lambda s: certificate_valid(s[2]["certificate"]), True),
                       check("steps[3].value", lambda s: exact_fraction(s[3]["value"]), 21)],
        singular=dict(degree=12, product="x0^4*x2^4*x4^4")))
    F = "x0^5*x1 + x0*x1^5 + x2^5*x3 + x2*x3^5 + x4^5*x5 + x4*x5^5"
    Z = ci(["x0", "x2", "x4"], ["x0^4*x1 + x1^5", "x2^4*x3 + x3^5", "x4^4*x5 + x5^5"])
    W = ci(["x1", "x3", "x5"], ["x0^5 + x0*x1^4", "x2^5 + x2*x3^4", "x4^5 + x4*x5^4"])
    out.append(dict(
        name="nondiagonal-sextic-fourfold-planes", N=6, F=F, setup=ci_statement("Z", Z) + ci_statement("W", W),
        work="M = multiplication_map(J, Z.determinant, 6)\nr = M.rank\n"
             "a = intersection_number(Z, Z)\nb = intersection_number(Z, W)\n",
        certified="C = intersection_number(Z, W, certificate=True)\n",
        checks=[check("M.shape", lambda v: v["M"].shape, (426, 426)), check("r", lambda v: v["r"], 19),
                check("a.value", lambda v: v["a"].value, 21), check("b.value", lambda v: v["b"].value, 0)],
        certified_checks=[check("C.value", lambda v: v["C"].value, 0)],
        verify=["C.certificate", "M.rank_certificate"], serialize=["M", "a", "C"],
        worker=lambda v, Z=Z, W=W: [step_class(Z), step_class(W),
                          {"action": "multiplication", "polynomial": str(v["Z"].determinant), "source_degree": 6},
                          {"action": "operator_rank", "operator": 0}, step_intersection(0, 0), step_intersection(0, 1)],
        worker_checks=[check("steps[3].rank", lambda s: s[3]["rank"], 19),
                       check("steps[4].value", lambda s: exact_fraction(s[4]["value"]), 21),
                       check("steps[5].value", lambda s: exact_fraction(s[5]["value"]), 0)],
        singular=dict(degree=12, product="x0^4*x1^2*x2^3*x3*x4^2")))
    out.append(dict(
        name="fermat-sextic-fourfold-middle-piece", N=6, F=" + ".join(f"x{i}^6" for i in range(6)), setup="",
        work="B = J.piece(12).basis\n",
        checks=[check("len(B)", lambda v: len(v["B"]), 1751),
                check("J.piece(18).dimension", lambda v: v["J"].piece(18).dimension, 426)],
        verify=[], serialize=["J"],
        worker=lambda v: [{"action": "piece", "degree": 12, "basis": True}],
        worker_workload="matched mathematics: the worker returns the 1751 basis rows as text, while the session "
                        "builds 1751 session polynomials",
        worker_checks=[check("steps[0].dimension", lambda s: int(s[0]["dimension"]), 1751),
                       check("len(steps[0].basis)", lambda s: len(s[0]["basis"]), 1751)],
        singular=dict(degree=12, product="x0^4*x1^4*x2^4")))
    planes = []
    for pairs in (((0, 1), (2, 3), (4, 5)), ((0, 2), (1, 3), (4, 5)), ((0, 3), (1, 2), (4, 5))):
        planes.append(ci([f"x{a} + x{b}" for a, b in pairs], [f"x{a}^2 - x{a}*x{b} + x{b}^2" for a, b in pairs]))
    out.append(dict(
        name="cubic-fourfold-plane-relation", N=6, F=" + ".join(f"x{i}^3" for i in range(6)),
        setup="".join(ci_statement(f"P{k}", plane) for k, plane in enumerate(planes)),
        work="R = class_relations([P0, P1, P2, J.polarization])\n",
        certified="C = class_relations([P0, P1, P2, J.polarization], certificate=True)\n",
        checks=[check("R.rank", lambda v: v["R"].rank, 3), check("R.relations", lambda v: v["R"].relations,
                                                                  ((-1, -1, -1, 1),))],
        certified_checks=[check("C.relations", lambda v: v["C"].relations, ((-1, -1, -1, 1),)),
                          check("len(C.relation_certificates)", lambda v: len(v["C"].relation_certificates), 1)],
        verify=["C.relation_certificates[0]", "C.kernel_certificate"], serialize=["R", "C"],
        worker=lambda v, planes=planes: [*map(step_class, planes),
                          {"action": "relations", "classes": [{"id": 0}, {"id": 1}, {"id": 2}, {"polarization": True}],
                           "certificate": True}],
        worker_checks=[check("steps[3].rank", lambda s: s[3]["rank"], 3),
                       check("steps[3].relations",
                             lambda s: [[exact_fraction(c) for c in r] for r in s[3]["relations"]], [[-1, -1, -1, 1]]),
                       check("steps[3].relation_certificates",
                             lambda s: all(certificate_valid(c) for c in s[3]["relation_certificates"]), True)]))
    u, v, s, t = "(x0 + 2*x1 - x3)", "(x1 + x2)", "(x2 - 3/2*x3 + x0)", "(x3 + x1)"
    Z = ci([f"{u} - {v}", f"{s} - {t}"],
           [f"{u}^3 + {u}^2*{v} + {u}*{v}^2 + {v}^3", f"{s}^3 + {s}^2*{t} + {s}*{t}^2 + {t}^3"])
    out.append(dict(
        name="transformed-quartic-surface-line", N=4, F=f"{u}^4 - {v}^4 + {s}^4 - {t}^4", setup=ci_statement("Z", Z),
        work="M = multiplication_map(J, Z.determinant, 4)\nr = M.rank\nS = intersection_number(Z, Z)\n",
        certified="C = intersection_number(Z, Z, certificate=True)\n",
        checks=[check("r", lambda v: v["r"], 1), check("S.value", lambda v: v["S"].value, -2)],
        certified_checks=[check("C.value", lambda v: v["C"].value, -2)],
        verify=["C.certificate", "M.rank_certificate"], serialize=["M", "S", "C"],
        worker=lambda v, Z=Z: [step_class(Z), {"action": "multiplication", "polynomial": str(v["Z"].determinant),
                                               "source_degree": 4},
                          {"action": "operator_rank", "operator": 0}, step_intersection(0, 0)],
        worker_checks=[check("steps[2].rank", lambda s: s[2]["rank"], 1),
                       check("steps[3].value", lambda s: exact_fraction(s[3]["value"]), -2)]))
    # The reduced nonlinear complete intersection of tests/test_jacobian_nonlinear.py (handoff section 12.1).
    F = "x0^4 - x1^4 + x2^4 - x3^4 + x4^4 - x5^4"
    Z = ci(["x0^2 - x1^2", "x2^2 - x3^2", "x4^2 - x5^2"], ["x0^2 + x1^2", "x2^2 + x3^2", "x4^2 + x5^2"])
    out.append(dict(
        name="nonlinear-quartic-fourfold-eight-planes", N=6, F=F, setup=ci_statement("Z", Z),
        work="M = multiplication_map(J, Z.determinant, 4)\nr = M.rank\nS = intersection_number(Z, Z)\n",
        certified="C = intersection_number(Z, Z, certificate=True)\n",
        reference="D = 512*x0*x1*x2*x3*x4*x5\n",
        checks=[check("Z.determinant == D", lambda v: v["Z"].determinant == v["D"], True),
                check("M.shape", lambda v: v["M"].shape, (21, 90)), check("r", lambda v: v["r"], 15),
                check("M.nullity", lambda v: v["M"].nullity, 75), check("S.value", lambda v: v["S"].value, 32)],
        certified_checks=[check("C.value", lambda v: v["C"].value, 32)],
        verify=["C.certificate", "M.rank_certificate"], serialize=["M", "S", "C"],
        kernel=dict(setup="M = multiplication_map(J, Z.determinant, 4)\nr = M.rank\n", nullity=75),
        worker=lambda v, Z=Z: [step_class(Z), {"action": "multiplication", "polynomial": "512*x0*x1*x2*x3*x4*x5",
                                               "source_degree": 4},
                          {"action": "operator_rank", "operator": 0, "kernel": True, "certificate": True},
                          step_intersection(0, 0, True)],
        worker_checks=[check("steps[2].rank", lambda s: (s[2]["rank"], s[2]["nullity"]), (15, 75)),
                       check("steps[2].certificate", lambda s: certificate_valid(s[2]["certificate"]), True),
                       check("steps[3].value", lambda s: exact_fraction(s[3]["value"]), 32),
                       check("steps[3].certificate", lambda s: certificate_valid(s[3]["certificate"]), True)],
        singular=dict(degree=6, product="x0^3*x1*x2*x3 + x0*x1*x2*x3*x4*x5")))
    rng = random.Random(SEED)
    F = dense_form(rng, 6, 4)
    product = dense_form(rng, 6, 6)
    out.append(dict(
        name="dense-quartic-fourfold", N=6, F=F, setup="", expensive=True,
        work=f"M = multiplication_map(J, {product}, 4)\nr = M.rank\n",
        checks=[check("J.smooth", lambda v: v["J"].smooth, True), check("M.shape", lambda v: v["M"].shape, (21, 90)),
                check("r", lambda v: v["r"], 21)],
        verify=["M.rank_certificate"], serialize=["M"],
        worker=lambda v, product=product: [{"action": "multiplication", "polynomial": product, "source_degree": 4},
                          {"action": "operator_rank", "operator": 0}],
        worker_checks=[check("steps[1].rank", lambda s: s[1]["rank"], 21)]))
    return out


def limited_cases():
    """Requests expected to end at a resource limit. They are recorded as outcomes, never as timings."""
    rng = random.Random(SEED)
    return [dict(name="dense-sextic-fourfold", N=6, F=dense_form(rng, 6, 6), seconds=30, expensive=True)]


def workload(case, compute):
    """The exact statements and requests of a case, as recorded in the report."""
    entry = {"variables": case["N"], "polynomial": case["F"], "declare": declare(case["N"]),
             "prepare": prepare_statement(case, compute), "setup": case["setup"], "work": case["work"],
             "certified": case.get("certified"), "reference": case.get("reference"),
             "verify": case["verify"], "serialize": case["serialize"], "kernel": case.get("kernel"),
             "checks": [label for label, _, _ in case["checks"] + case.get("certified_checks", [])],
             "worker_checks": [label for label, _, _ in case.get("worker_checks", [])],
             "singular": case.get("singular"), "expensive": bool(case.get("expensive"))}
    entry["sha256"] = sha256_text(json.dumps(entry, sort_keys=True))
    return entry


# ---------------------------------------------------------------------------
# Running statements and checking results.

def prepare_statement(case, compute):
    return f'J = jacobian_ring({case["F"]}, compute="{compute}")\n'


def run_statements(session, source):
    for _ in session.run(source):
        pass


def timed(session, source):
    started = time.perf_counter()
    run_statements(session, source)
    return time.perf_counter() - started


def declared_session(case):
    session = new_session(None)
    run_statements(session, declare(case["N"]))
    return session


def show(value):
    return str(value) if not isinstance(value, (bool, int, type(None))) else value


def evaluate(checks, values, phase):
    """Exact comparisons; a failed or raising check is a disagreement."""
    failures = []
    for label, compute, expected in checks:
        try:
            actual = compute(values)
        except Exception as error:  # noqa: BLE001 - every failure is recorded, none is ignored
            failures.append({"phase": phase, "check": label, "error": f"{type(error).__name__}: {error}"})
            continue
        agrees = actual is expected if isinstance(expected, bool) else actual == expected
        if not agrees:
            failures.append({"phase": phase, "check": label, "expected": show(expected), "actual": show(actual)})
    return failures


def session_trial(case, compute):
    """One timed trial of every in-process category, and the disagreements it found."""
    times, failures = {}, []
    prepare = prepare_statement(case, compute)
    session = declared_session(case)
    times["preparation"] = timed(session, prepare)
    session = declared_session(case)
    times["fresh"] = timed(session, prepare + case["setup"] + case["work"])
    if case.get("reference"):
        run_statements(session, case["reference"])
    failures += evaluate(case["checks"], session.variables, "fresh")
    times["prepared"] = timed(session, case["work"])
    failures += evaluate(case["checks"], session.variables, "prepared")
    if case.get("certified"):
        times["certification_extra"] = timed(session, case["certified"])
        failures += evaluate(case.get("certified_checks", []), session.variables, "certified")
    if case["verify"]:
        times["verifier"] = {}
    for expression in case["verify"]:
        # The certificate is computed untimed; only the native check is timed.
        run_statements(session, f"bench_certificate = {expression}\n")
        times["verifier"][expression] = timed(session, "bench_check = verify_certificate(bench_certificate)\n")
        if session.variables["bench_check"].valid is not True:
            failures.append({"phase": "verifier", "check": f"verify_certificate({expression}).valid",
                             "expected": True, "actual": show(session.variables["bench_check"].valid)})
    times["serialization"], sizes = {}, {}
    for name in case["serialize"]:
        value = session.variables[name]
        started = time.perf_counter()
        text = value.json
        times["serialization"][name] = time.perf_counter() - started
        sizes[name] = len(text.encode())
    if case.get("kernel"):
        session = declared_session(case)
        run_statements(session, prepare + case["setup"] + case["kernel"]["setup"])
        times["kernel_certificate"] = timed(session, "bench_kernel_certificate = M.kernel_certificate\n")
        times["kernel_materialization"] = timed(session, "bench_kernel = M.kernel\n")
        values = session.variables
        failures += evaluate([check("len(M.kernel)", lambda v: len(v["bench_kernel"]), case["kernel"]["nullity"]),
                              check("M.kernel_certificate", lambda v: certificate_valid(v["bench_kernel_certificate"]),
                                    True)], values, "kernel")
    return times, failures, sizes


def execution_summary(case, session):
    """The backend and device that the native calls of each serialized value actually used."""
    out = {}
    for name in case["serialize"]:
        execution = session.variables[name].execution
        out[name] = {key: execution.get(key) for key in ("requested", "backend", "device", "fallback_reasons")}
    return out


def worker_request(case, steps, compute):
    return {"operation": "jacobian-ring", "ring": {"variables": names(case["N"])},
            "operands": {"polynomial": case["F"], "steps": steps}, "compute": compute}


def worker_trial(request, checks):
    started = time.perf_counter()
    status, record = calculate_algebra(request)
    elapsed = time.perf_counter() - started
    failures = []
    if status != 200:
        return elapsed, [{"phase": "worker", "check": "status", "expected": 200, "actual": status,
                          "error": record.get("error")}], record
    steps = record["result"]["steps"]
    errors = [s.get("error") for s in steps if "result" not in s]
    if errors:
        return elapsed, [{"phase": "worker", "check": "steps", "error": errors}], record
    failures += evaluate(checks, [s["result"] for s in steps], "worker")
    return elapsed, failures, record


def script_trial(path):
    started = time.perf_counter()
    result = subprocess.run([str(ROOT / "atlas"), "run", str(path)], cwd=ROOT, stdin=subprocess.DEVNULL,
                            capture_output=True, text=True, timeout=3600)
    elapsed = time.perf_counter() - started
    failures = []
    if result.returncode:
        failures.append({"phase": "end_to_end_script", "check": "exit status", "expected": 0,
                         "actual": result.returncode, "error": result.stderr[-500:]})
    return elapsed, failures


def isolated_peak(case_name, compute):
    """Peak resident size of a new process that runs one case once (or only loads the kernel)."""
    result = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--isolated-case", case_name,
                             "--compute", compute], cwd=ROOT, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                            timeout=7200)
    if result.returncode:
        return {"status": "failed", "error": result.stderr[-500:]}
    return dict(json.loads(result.stdout.strip().splitlines()[-1]), status="measured")


def run_isolated(name, compute):
    _library()
    if name == "__baseline__":
        session = new_session(None)
        run_statements(session, declare(6))
        seconds = 0.0
    else:
        (case,) = [c for c in cases() if c["name"] == name]
        session = declared_session(case)
        seconds = timed(session, prepare_statement(case, compute) + case["setup"] + case["work"] +
                        case.get("certified", ""))
    print(json.dumps(dict(own_peak_rss(), seconds=seconds)))


def own_peak_rss():
    """The peak resident size of this process image.

    On Linux ru_maxrss keeps the parent's peak across fork and exec, so a child started by a large
    benchmark process would report at least the parent's size. VmHWM belongs to the new address space.
    """
    status = read("/proc/self/status")
    found = re.search(r"^VmHWM:\s*(\d+) kB", status or "", re.M)
    if found:
        return {"max_rss_kib": int(found[1]), "source": "VmHWM in /proc/self/status"}
    return {"max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "source": "ru_maxrss (may include the parent's peak where it survives exec)"}


def statistics(values):
    if isinstance(values, dict):
        return {key: statistics(v) for key, v in values.items()}
    return {"median": median(values), "min": min(values), "max": max(values), "trials": len(values)}


def merge(into, times):
    for key, value in times.items():
        if isinstance(value, dict):
            merge(into.setdefault(key, {}), value)
        else:
            into.setdefault(key, []).append(value)


def time_case(case, args, compute, scratch):
    trials = args.expensive_trials if case.get("expensive") else args.trials
    entry = {"name": case["name"], "trials": trials, "workload": workload(case, compute)}
    failures, seconds, sizes = [], {}, {}
    # Warm-up: one untimed trial of every in-process phase, with every check.
    _, warm_failures, _ = session_trial(case, compute)
    failures += warm_failures
    warm = declared_session(case)
    run_statements(warm, prepare_statement(case, compute) + case["setup"] + case["work"] + case.get("certified", ""))
    entry["execution"] = execution_summary(case, warm)
    if not warm_failures:
        for _ in range(trials):
            times, trial_failures, sizes = session_trial(case, compute)
            merge(seconds, times)
            failures += trial_failures
        script = scratch / f"{case['name']}.atlas"
        script.write_text(declare(case["N"]) + prepare_statement(case, compute) + case["setup"] + case["work"] +
                          case.get("certified", ""), encoding="utf-8")
        if not case.get("expensive"):
            failures += script_trial(script)[1]  # warm-up
        for _ in range(trials):
            elapsed, trial_failures = script_trial(script)
            seconds.setdefault("end_to_end_script", []).append(elapsed)
            failures += trial_failures
        request = worker_request(case, case["worker"](warm.variables), compute)
        entry["worker_request"] = request
        entry["worker_workload"] = case.get("worker_workload", "matched: the same classes, maps, ranks, "
                                            "intersections and certificates as the session work")
        if not case.get("expensive"):
            failures += worker_trial(request, case["worker_checks"])[1]  # warm-up
        for _ in range(trials):
            elapsed, trial_failures, record = worker_trial(request, case["worker_checks"])
            seconds.setdefault("end_to_end_worker", []).append(elapsed)
            failures += trial_failures
            entry["worker_response_bytes"] = len(json.dumps(record).encode())
            entry["worker_execution"] = record.get("execution")
        summary = worker_request(case, [], compute)
        for _ in range(trials):
            elapsed, trial_failures, _ = worker_trial(summary, [])
            seconds.setdefault("end_to_end_worker_summary_only", []).append(elapsed)
            failures += trial_failures
        entry["serialized_bytes"] = sizes
        entry["isolated_peak_rss_kib"] = isolated_peak(case["name"], compute)
    entry["process_peak_rss_kib_cumulative"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    try:
        entry["singular"] = singular_comparison(case, args, compute)
    except Exception as error:  # noqa: BLE001 - an optional comparison that fails is recorded as failed
        entry["singular"] = {"status": "failed", "error": f"{type(error).__name__}: {error}"}
    if entry["singular"]["status"] == "disagrees":
        failures.append({"phase": "singular", "check": "agreement", "error": entry["singular"]["disagreements"]})
    unmeasured = {key: reason for key, reason in (
        ("certification_extra", "the case has no separate certified statements"),
        ("verifier", "the case computes no certificate"),
        ("kernel_certificate", "the case has no kernel phase"),
        ("kernel_materialization", "the case has no kernel phase")) if key not in seconds}
    entry["not_measured"] = dict(unmeasured, startup="measured once per run; see the report's startup entry")
    if failures:
        entry["status"] = "invalid"
        entry["disagreements"] = failures
        entry["invalid_timings"] = seconds
    else:
        entry["status"] = "valid"
        entry["seconds"] = seconds
        entry["statistics"] = statistics(seconds)
    return entry


def limited_outcome(case, compute):
    request = {"operation": "jacobian-ring", "ring": {"variables": names(case["N"])},
               "operands": {"polynomial": case["F"], "steps": [], "seconds": case["seconds"]}, "compute": compute}
    started = time.perf_counter()
    status, record = calculate_algebra(request)
    outcome = "completed" if status == 200 else (record.get("error") or {}).get("code")
    return {"name": case["name"], "variables": case["N"], "polynomial": case["F"], "seed": SEED,
            "seconds_budget": case["seconds"], "elapsed": time.perf_counter() - started, "http_status": status,
            "outcome": outcome, "error": record.get("error"),
            "note": "an outcome under a time budget, not a timing; a limit is not a mathematical answer"}


def sustained_session(iterations=5000, sample=500):
    """Native accounting of one session that creates, uses and drops more maps than its live limit (handoff F8).

    One map stays live throughout and must keep its rank. Every other map is dropped after its rank is read,
    so its native storage is returned at the next call on the ring. The retained-object counters come from
    the native `resources` action; process memory is not used, because the allocator keeps freed pages.
    """
    from engine.jacobian_ring import multiplication_map
    session = new_session(None)
    run_statements(session, 'x, y, z, w = coordinates("x", "y", "z", "w")\nJ = jacobian_ring(x^4 + y^4 + z^4 + w^4)\n')
    J, x, y = (session.variables[name] for name in ("J", "x", "y"))
    survivor = multiplication_map(J, y, 4)
    survivor_rank = survivor.rank
    ranks, samples = set(), []
    start = time.perf_counter()
    for i in range(iterations):
        M = multiplication_map(J, x, 4)
        ranks.add(M.rank)
        del M
        if (i + 1) % sample == 0:
            r = J._context(action="resources")
            samples.append({"iteration": i + 1, "operators_live": r["operators"]["live"],
                            "operators_issued": r["operators"]["issued"], "retained_bytes": r["retained_bytes"]})
    elapsed = time.perf_counter() - start
    final = J._context(action="resources")
    bounded = (max(s["operators_live"] for s in samples) <= 2 and final["operators"]["issued"] == iterations + 1
               and survivor.rank == survivor_rank and len(ranks) == 1)
    return {"status": "measured" if bounded else "invalid",
            "workload": f"{iterations} maps x: R_4 -> R_5 of x^4+y^4+z^4+w^4, each ranked and dropped, with one "
                        "map y: R_4 -> R_5 kept live",
            "iterations": iterations, "seconds": elapsed, "samples": samples,
            "max_operators_live": max(s["operators_live"] for s in samples),
            "max_retained_bytes": max(s["retained_bytes"] for s in samples),
            "final": {"operators": final["operators"], "classes": final["classes"],
                      "retained_bytes": final["retained_bytes"], "byte_limit": final["byte_limit"]},
            "survivor_rank": survivor.rank, "ranks": sorted(ranks), "bounded": bounded}


def startup(trials, scratch):
    empty = scratch / "empty.atlas"
    empty.write_text("", encoding="utf-8")
    load = ("import time; t = time.perf_counter(); import engine.session, engine.jacobian_ring; "
            "engine.jacobian_ring._library(); print(time.perf_counter() - t)")
    script, imports = [], []
    script_trial(empty)  # warm-up
    for _ in range(trials):
        script.append(script_trial(empty)[0])
        started = time.perf_counter()
        subprocess.run([sys.executable, "-c", load], cwd=ROOT, stdin=subprocess.DEVNULL, capture_output=True,
                       check=True)
        imports.append(time.perf_counter() - started)
    return {"atlas_run_empty_script": statistics(script) | {"seconds": script},
            "python_import_and_kernel_load": statistics(imports) | {"seconds": imports}}


# ---------------------------------------------------------------------------
# The optional external comparison with Singular.

SINGULAR_CONVENTIONS = {
    "ring": "ring r = 0, (x0, ..., x{N-1}), dp: rational coefficients, degree reverse lexicographic with "
            "x0 > x1 > ..., the Atlas grevlex order on the declared coordinates",
    "ideal": "std(jacob(f)) with option(redSB) and option(redTail); Atlas prepares the same Jacobian ideal",
    "normal_form": "reduce(product, j): the unique remainder supported on standard monomials, compared with "
                   "J.element(product).representative after parsing into the Atlas coordinate ring",
    "timing": "matched trials alternate one Singular process and one fresh Atlas session; Atlas preparation "
              "also decides smoothness and the Hilbert series, which std does not",
}


def singular_executable(args):
    if args.singular == "none":
        return None, "disabled with --singular none"
    path = shutil.which(args.singular)
    if path is None:
        return None, f"no Singular executable at {args.singular!r}"
    return path, None


def singular_script(case):
    spec = case["singular"]
    return ("option(redSB); option(redTail);\nshort = 0;\n"
            f"ring r = 0, ({','.join(names(case['N']))}), dp;\npoly f = {case['F']};\n"
            "int t0 = rtimer;\nideal j = std(jacob(f));\nint t1 = rtimer;\n"
            'print("ATLAS-VDIM");\nprint(vdim(j));\n'
            f'print("ATLAS-KBASE");\nprint(size(kbase(j, {spec["degree"]})));\n'
            f'print("ATLAS-NF-BEGIN");\nprint(reduce({spec["product"]}, j));\nprint("ATLAS-NF-END");\n'
            'print("ATLAS-STD-MS");\nprint(t1 - t0);\nquit;\n')


def parse_singular(stdout):
    lines = [line.strip() for line in stdout.splitlines()]
    begin, end = lines.index("ATLAS-NF-BEGIN"), lines.index("ATLAS-NF-END")
    return {"vdim": int(lines[lines.index("ATLAS-VDIM") + 1]), "kbase": int(lines[lines.index("ATLAS-KBASE") + 1]),
            "normal_form": "".join(lines[begin + 1:end]), "std_ms": int(lines[lines.index("ATLAS-STD-MS") + 1])}


def singular_comparison(case, args, compute):
    if "singular" not in case:
        return {"status": "skipped", "reason": "no Singular comparison is defined for this case"}
    executable, reason = singular_executable(args)
    if executable is None:
        return {"status": "skipped", "reason": reason}
    spec = case["singular"]
    script = singular_script(case)
    version = subprocess.run([executable, "--version"], input="", text=True, capture_output=True,
                             timeout=60).stdout.strip().splitlines()[:1]
    out = {"status": "compared", "executable": executable, "version": version[0] if version else None,
           "conventions": SINGULAR_CONVENTIONS, "script": script, "degree": spec["degree"], "product": spec["product"],
           "trials": args.singular_trials, "seconds": {"singular_process": [], "singular_std": [],
                                                       "atlas_preparation": [], "atlas_normal_form": []}}
    disagreements = []
    for trial in range(args.singular_trials):
        started = time.perf_counter()
        result = subprocess.run([executable, "-q", "--no-rc", "--ticks-per-sec", "1000"], input=script, text=True,
                                capture_output=True, timeout=3600)
        wall = time.perf_counter() - started
        try:
            singular = parse_singular(result.stdout)
        except (ValueError, IndexError):
            return dict(out, status="failed", stdout=result.stdout[-500:], stderr=result.stderr[-500:])
        session = declared_session(case)
        atlas_preparation = timed(session, prepare_statement(case, compute))
        atlas_normal_form = timed(session, f"bench_normal_form = J.element({spec['product']}).representative\n")
        values = session.variables
        J, representative = values["J"], values["bench_normal_form"]
        parsed = polynomial(singular["normal_form"], ring=representative.parent)
        checks = [("vdim == J.length", singular["vdim"], J.length),
                  (f"size(kbase(j, {spec['degree']})) == J.piece({spec['degree']}).dimension", singular["kbase"],
                   J.piece(spec["degree"]).dimension),
                  ("reduce(product, j) == J.element(product).representative", parsed == representative, True)]
        for label, left, right in checks:
            if left != right:
                disagreements.append({"trial": trial, "check": label, "singular": show(left), "atlas": show(right)})
        if trial == 0:
            out["agreement"] = {label: left == right for label, left, right in checks}
            out["normal_form"] = {"singular": singular["normal_form"], "atlas": str(representative)}
        out["seconds"]["singular_process"].append(wall)
        out["seconds"]["singular_std"].append(singular["std_ms"] / 1000)
        out["seconds"]["atlas_preparation"].append(atlas_preparation)
        out["seconds"]["atlas_normal_form"].append(atlas_normal_form)
    out["statistics"] = statistics(out["seconds"])
    if disagreements:
        out["status"] = "disagrees"
        out["disagreements"] = disagreements
    return out


# ---------------------------------------------------------------------------
# Provenance: source, binaries, dependencies, machine and runtime.

def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_text(text):
    return sha256_bytes(text.encode())


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True)


def zlist(output):
    return [item for item in output.decode().split("\0") if item]


def source_state():
    """The commit, the relevant changes against it, and digests that identify the measured source exactly."""
    revision = git("rev-parse", "HEAD").stdout.decode().strip()
    status = zlist(git("status", "--porcelain=v1", "-z", "--untracked-files=all", "--", *SOURCE_PATHS).stdout)
    untracked = sorted(zlist(git("ls-files", "-z", "--others", "--exclude-standard", "--", *SOURCE_PATHS).stdout))
    patch = git("diff", "--binary", "HEAD", "--", *SOURCE_PATHS).stdout
    for path in untracked:
        patch += git("diff", "--no-index", "--binary", "--", "/dev/null", path).stdout
    tree = hashlib.sha256()
    files = sorted(set(zlist(git("ls-files", "-z", "--cached", "--others", "--exclude-standard", "--",
                                 *SOURCE_PATHS).stdout)))
    for path in files:
        full = ROOT / path
        if full.is_symlink():
            content = os.readlink(full).encode()
        elif full.is_file():
            content = full.read_bytes()
        else:
            continue  # deleted in the working tree; the patch records the deletion
        tree.update(path.encode() + b"\0" + sha256_bytes(content).encode() + b"\n")
    everything = zlist(git("status", "--porcelain=v1", "-z", "--untracked-files=all").stdout)
    state = {"revision": revision, "branch": git("rev-parse", "--abbrev-ref", "HEAD").stdout.decode().strip(),
            "source_paths": list(SOURCE_PATHS), "dirty": bool(patch), "changed": status,
            "untracked_inputs": untracked, "patch_sha256": sha256_bytes(patch) if patch else None,
            "patch_bytes": len(patch), "working_tree_sha256": tree.hexdigest(),
            "working_tree_digest": "sha256 over the sorted lines '<path>\\0<sha256 of content>\\n' of every tracked "
                                   "and untracked, non-ignored file under source_paths",
            "changes_outside_source_paths": len(everything) > len(status),
            "reproduce": "git checkout <revision> && git apply <patch file>" if patch else "git checkout <revision>"}
    return state, bytes(patch)


def loaded_libraries():
    """Shared objects mapped into this process after the kernel loaded: native builds and math dependencies."""
    maps = Path("/proc/self/maps")
    if not maps.is_file():
        return None
    paths = set()
    for line in maps.read_text().splitlines():
        parts = line.split(None, 5)
        if len(parts) == 6 and ".so" in parts[5]:
            path = parts[5].strip()
            if path.startswith(str(ROOT / "native")) or LIBRARY_PATTERN.search(Path(path).name):
                paths.add(path)
    return {path: {"sha256": sha256_file(path), "bytes": os.path.getsize(path)} for path in sorted(paths)
            if os.path.isfile(path)}


def make_dry_run(target):
    result = subprocess.run(["make", "-n", "-B", "-C", "native", "-f", "groebner.mk", target], cwd=ROOT,
                            capture_output=True, text=True)
    return result.stdout.splitlines()


def binary_state(libraries):
    build = _LIBRARY.parent
    up_to_date = subprocess.run(["make", "-q", "-C", "native", "-f", "groebner.mk",
                                 str(_LIBRARY.relative_to(ROOT / "native"))], cwd=ROOT, capture_output=True).returncode
    compile_line = next((line for line in make_dry_run("build/kernel/jacobian_ring.o") if "jacobian_ring.cpp" in line),
                        None)
    link_line = next((line.strip() for line in make_dry_run(str(_LIBRARY.relative_to(ROOT / "native")))
                      if " -shared" in line or " -dynamiclib" in line), None)
    if link_line:
        objects = re.findall(r"\S+\.o\b", link_line)
        link_line = re.sub(r"(\s+\S+\.o\b)+", f" <{len(objects)} object files>", link_line, count=1)
    compiler = compile_line.split()[0] if compile_line else os.environ.get("CXX", "c++")
    version = subprocess.run([compiler, "--version"], capture_output=True, text=True)
    built = {}
    for path in sorted(build.glob("*")):
        if path.is_file() and (path.suffix in (".so", ".dylib") or os.access(path, os.X_OK)):
            built[path.name] = {"sha256": sha256_file(path), "bytes": path.stat().st_size,
                                "modified": datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat()}
    return {"kernel": str(_LIBRARY.relative_to(ROOT)), "kernel_sha256": sha256_file(_LIBRARY),
            "kernel_up_to_date": {0: True, 1: False}.get(up_to_date),
            "kernel_up_to_date_check": "make -q -C native -f groebner.mk " + str(_LIBRARY.relative_to(ROOT / "native")),
            "built_files": built, "loaded_libraries": libraries,
            "compile_command": compile_line, "link_command": link_line,
            "compile_command_source": "reconstructed when the report is written with make -n -B -C native -f "
                                      "groebner.mk build/kernel/jacobian_ring.o: the flags the current makefiles "
                                      "use, not a log of the build; compare kernel_sha256 and kernel_up_to_date",
            "compiler": compiler, "compiler_version": version.stdout.splitlines()[0] if version.stdout else None,
            "environment": {key: os.environ.get(key) for key in ("CXX", "CXXFLAGS", "CPPFLAGS", "LDFLAGS",
                                                                  "PKG_CONFIG_PATH")}}


def pkg_config(name):
    try:
        result = subprocess.run(["pkg-config", "--modversion", name], capture_output=True, text=True)
    except FileNotFoundError:
        return None
    return result.stdout.strip() or None


def dependency_versions(libraries):
    out = {"pkg_config": {name: pkg_config(name) for name in ("flint", "gmp", "mpfr", "jsoncpp")}, "runtime": {}}
    for path in libraries or ():
        name = Path(path).name
        try:
            library = ctypes.CDLL(path)
            if name.startswith("libflint"):
                out["runtime"]["flint"] = (ctypes.c_char * 64).in_dll(library, "flint_version").value.decode()
                out["runtime"]["flint_threads"] = library.flint_get_num_threads()
            elif name.startswith("libgmp."):
                out["runtime"]["gmp"] = ctypes.c_char_p.in_dll(library, "__gmp_version").value.decode()
            elif name.startswith("libmpfr"):
                library.mpfr_get_version.restype = ctypes.c_char_p
                out["runtime"]["mpfr"] = library.mpfr_get_version().decode()
        except (OSError, ValueError, AttributeError) as error:
            out["runtime"][name] = f"unreadable: {error}"
    return out


def read(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def devices():
    smi = shutil.which("nvidia-smi")
    if smi is None:
        return {"nvidia_smi": None, "note": "no nvidia-smi; the compute policy and the execution records show "
                                            "which backend each case used"}
    result = subprocess.run([smi, "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                            capture_output=True, text=True, timeout=30)
    return {"nvidia_smi": result.stdout.strip().splitlines()}


def machine_state():
    cpu = platform.processor()
    cpuinfo = read("/proc/cpuinfo")
    if cpuinfo:
        found = re.search(r"^model name\s*:\s*(.+)$", cpuinfo, re.M)
        cpu = found[1] if found else cpu
    meminfo = read("/proc/meminfo") or ""
    memory = re.search(r"^MemTotal:\s*(\d+) kB", meminfo, re.M)
    affinity = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
    return {"cpu": cpu, "logical_cpus": os.cpu_count(), "affinity": affinity,
            "scaling_governor": read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
            "boost": read("/sys/devices/system/cpu/cpufreq/boost"),
            "memory_kib": int(memory[1]) if memory else None, "platform": platform.platform(),
            "python": {"version": platform.python_version(), "implementation": platform.python_implementation(),
                       "executable": sys.executable},
            "devices": devices(),
            "load_average_start": os.getloadavg() if hasattr(os, "getloadavg") else None}


def runtime_state(args, dependencies):
    prefixes = ("ATLAS_", "RESOLUTION_", "OMP_", "MKL_", "OPENBLAS_", "FLINT_", "CUDA_VISIBLE", "HIP_VISIBLE",
                "ROCR_VISIBLE", "PYTHONHASHSEED")
    return {"compute": args.compute,
            "threading": {"flint_threads": dependencies["runtime"].get("flint_threads"),
                          "driver": "cases run one after another in one Python thread; scripts, workers, isolated "
                                    "memory runs and Singular run one child process at a time",
                          "affinity": "as recorded in machine.affinity; the driver sets none"},
            "environment": {key: value for key, value in sorted(os.environ.items()) if key.startswith(prefixes)},
            "python_flags": {"optimize": sys.flags.optimize, "dev_mode": sys.flags.dev_mode},
            "gc_enabled": gc.isenabled()}


def slug(text):
    text = text.lower()
    for noise in ("(r)", "(tm)", "processor", " cpu"):
        text = text.replace(noise, " ")
    text = re.sub(r"\b\d+-core\b", " ", text)
    return re.sub(r"[^a-z0-9]+", "-", text).strip("-")[:40] or "host"


def output_path(args, source, machine):
    if args.output is not None:
        path = args.output if args.output.is_absolute() else Path.cwd() / args.output
    else:
        revision = source["revision"][:7] + (f"-dirty-{source['patch_sha256'][:8]}" if source["dirty"] else "")
        date = datetime.now(timezone.utc).strftime("%Y%m%d")
        path = ROOT / "benchmarks" / f"jacobian-ring-{slug(machine['cpu'])}-{date}-{revision}.json"
    if path.name in HISTORICAL_REPORTS:
        raise SystemExit(f"{path.name} is a historical report of protocol 1; write the new run to another file.")
    if path.exists() and not args.force:
        raise SystemExit(f"{path} exists; reports are not overwritten (pass --force for a file that is not "
                         "a historical report).")
    return path


# ---------------------------------------------------------------------------

def wanted(case, selected, args):
    return (selected is None or case["name"] in selected) and not (case.get("expensive") and args.skip_expensive)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--trials", type=int, default=5, help="measured trials per case after one untimed warm-up")
    parser.add_argument("--expensive-trials", type=int, default=1, help="trials for the dense cases")
    parser.add_argument("--skip-expensive", action="store_true", help="omit the dense quartic and sextic fourfolds")
    parser.add_argument("--cases", help="comma-separated case names to run (default: all)")
    parser.add_argument("--compute", choices=("cpu", "auto", "gpu"), default="cpu",
                        help="compute policy of every ring and worker request (default: cpu)")
    parser.add_argument("--singular", default="Singular",
                        help="Singular executable for the optional comparison, or 'none' "
                             "(default: Singular on the PATH)")
    parser.add_argument("--singular-trials", type=int, help="matched Singular/Atlas trials (default: --trials)")
    parser.add_argument("--output", type=Path, help="report path (default: a new dated file under benchmarks/)")
    parser.add_argument("--force", action="store_true", help="replace an existing non-historical report")
    parser.add_argument("--isolated-case", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.isolated_case:
        run_isolated(args.isolated_case, args.compute)
        return 0
    if args.singular_trials is None:
        args.singular_trials = args.trials
    selected = None if args.cases is None else set(args.cases.split(","))
    known = {c["name"] for c in cases()} | {c["name"] for c in limited_cases()}
    if selected is not None and selected - known:
        raise SystemExit(f"Unknown cases: {', '.join(sorted(selected - known))}. Known: {', '.join(sorted(known))}.")

    source, patch = source_state()
    machine = machine_state()
    output = output_path(args, source, machine)
    started = datetime.now(timezone.utc).isoformat()
    _library()
    libraries = loaded_libraries()
    dependencies = dependency_versions(libraries)
    report = {
        "protocol": PROTOCOL, "started": started, "command": [sys.executable, *sys.argv],
        "source": source, "binaries": binary_state(libraries), "dependencies": dependencies,
        "machine": machine, "runtime": runtime_state(args, dependencies),
        "method": {
            "categories": CATEGORIES,
            "warm_up": "per case: one untimed trial of every in-process phase with all checks, one untimed "
                       "end-to-end script and one untimed worker request (dense cases: in-process warm-up only); "
                       "startup: one untimed empty script",
            "trials": {"default": args.trials, "expensive": args.expensive_trials, "singular": args.singular_trials},
            "caches": "every fresh, preparation and kernel trial uses a new session and a new native context; "
                      "prepared, certification, verifier and serialization timings reuse the session of the "
                      "preceding fresh trial",
            "agreement": "exact checks after the fresh, prepared and certified phases of every trial, on every "
                         "verified certificate, on every kernel trial and on every worker response; a disagreement "
                         "or failure makes the case invalid and the run exit with status 1",
            "memory": "process_peak_rss_kib_cumulative is ru_maxrss of the benchmark process after the case: the "
                      "peak since the process started, monotone and including every earlier case. "
                      "isolated_peak_rss_kib is the peak resident size (VmHWM) of a new process that runs the case "
                      "once (coordinates, preparation, setup, work and certified statements); compare it with "
                      "isolated_baseline_rss_kib, a new process that only loads the kernel and declares coordinates",
            "seed": SEED},
        "isolated_baseline_rss_kib": isolated_peak("__baseline__", args.compute),
        "sustained_session_accounting": sustained_session(),
        "cases": [], "limited": []}
    with tempfile.TemporaryDirectory(prefix="atlas-jacobian-bench-") as directory:
        scratch = Path(directory)
        report["startup"] = startup(args.trials, scratch)
        print(f"startup: atlas run {report['startup']['atlas_run_empty_script']['median'] * 1000:.1f} ms, "
              f"import and kernel load {report['startup']['python_import_and_kernel_load']['median'] * 1000:.1f} ms",
              flush=True)
        for case in cases():
            if not wanted(case, selected, args):
                continue
            try:
                entry = time_case(case, args, args.compute, scratch)
            except Exception as error:  # noqa: BLE001 - recorded as an invalid case, never as a timing
                entry = {"name": case["name"], "status": "invalid", "workload": workload(case, args.compute),
                         "disagreements": [{"phase": "driver", "error": f"{type(error).__name__}: {error}"}],
                         "singular": {"status": "not_run"}}
            report["cases"].append(entry)
            if entry["status"] == "valid":
                medians = {key: value["median"] for key, value in entry["statistics"].items() if "median" in value}
                print(f"{case['name']}: valid " + " ".join(f"{k}={v * 1000:.2f}ms" for k, v in medians.items()) +
                      f" singular={entry['singular']['status']}", flush=True)
            else:
                print(f"{case['name']}: INVALID {json.dumps(entry['disagreements'])[:400]}", flush=True)
    for case in limited_cases():
        if not wanted(case, selected, args):
            continue
        outcome = limited_outcome(case, args.compute)
        report["limited"].append(outcome)
        print(f"{case['name']}: {outcome['outcome']} after {outcome['elapsed']:.1f} s "
              f"(budget {case['seconds']} s)", flush=True)
    invalid = [entry["name"] for entry in report["cases"] if entry["status"] != "valid"]
    if report["sustained_session_accounting"]["status"] != "measured":
        invalid.append("sustained_session_accounting")
    report["status"] = "invalid" if invalid else "valid"
    report["invalid_cases"] = invalid
    report["finished"] = datetime.now(timezone.utc).isoformat()
    report["machine"]["load_average_end"] = os.getloadavg() if hasattr(os, "getloadavg") else None
    output.parent.mkdir(parents=True, exist_ok=True)
    if patch:
        patch_path = output.with_suffix(".patch")
        patch_path.write_bytes(patch)
        report["source"]["patch_file"] = os.path.relpath(patch_path, output.parent)
    output.write_text(json.dumps(report, indent=1, default=str) + "\n", encoding="utf-8")
    print(f"wrote {output} ({report['status']})", flush=True)
    return 1 if invalid else 0


if __name__ == "__main__":
    sys.exit(main())
