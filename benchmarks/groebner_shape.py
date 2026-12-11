"""Time complete rational bases against a previous Atlas build and Singular."""
import argparse
import ctypes
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import random
from statistics import median
import subprocess
import sys
import time

from groebner_hard import cyclic, katsura, payload
from groebner_singular import singular_round


def dense(degrees, seed):
    n = len(degrees)
    rng = random.Random(seed)
    def monomials(remaining, variables, prefix=()):
        if not variables:
            yield prefix
            return
        for e in range(remaining+1):
            yield from monomials(remaining-e, variables-1, prefix+(e,))
    return [{e: rng.randint(-4, 4) for e in monomials(d, n)} for d in degrees]


def problems():
    for label, degrees, seed in (
        ("two degree-15 equations", (15, 15), 1729),
        ("three quintics", (5, 5, 5), 1729),
        ("six quadrics", (2,)*6, 1729),
        ("four cubics", (3,)*4, 1729),
        ("held-out six quadrics", (2,)*6, 8675309),
        ("held-out mixed degrees", (2, 3, 3, 4), 271828),
        ("held-out three cubics", (3, 3, 3), 314159),
    ):
        yield label, len(degrees), dense(degrees, seed), "lex"
    yield "Katsura-4", 5, katsura(4)[1], "lex"
    yield "Katsura-6", 7, katsura(6)[1], "lex"
    yield "Cyclic-4 positive-dimensional", 4, cyclic(4)[1], "grevlex"
    yield "Cyclic-5 lex", 5, cyclic(5)[1], "lex"
    yield "Katsura-9 graded", 10, katsura(9)[1], "grevlex"
    yield "held-out eight quadrics graded", 8, dense((2,)*8, 8675309), "grevlex"


class Kernel:
    def __init__(self, path):
        self.lib = ctypes.CDLL(str(path.resolve()))
        self.lib.atlas_groebner.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
        self.lib.atlas_groebner.restype = ctypes.c_void_p
        for name, result in (("text", ctypes.c_char_p), ("seconds", ctypes.c_double),
                             ("route", ctypes.c_int), ("free", None)):
            fn = getattr(self.lib, "atlas_groebner_" + name)
            fn.argtypes = [ctypes.c_void_p]
            fn.restype = result
        self.lib.atlas_groebner_error.restype = ctypes.c_char_p

    def solve(self, data):
        start = time.perf_counter()
        h = self.lib.atlas_groebner(data, len(data))
        elapsed = time.perf_counter() - start
        if not h:
            raise RuntimeError(self.lib.atlas_groebner_error())
        try:
            return (elapsed, self.lib.atlas_groebner_seconds(h),
                    self.lib.atlas_groebner_route(h), self.lib.atlas_groebner_text(h))
        finally:
            self.lib.atlas_groebner_free(h)


def singular_case(n, polys, order, text):
    expected = []
    for line in text.decode().splitlines():
        terms = []
        for term in line.split(";"):
            c, *e = term.split()
            num, _, den = c.partition("/")
            terms.append([num, den or "1", tuple(map(int, e))])
        expected.append(terms)
    inputs = [[[str(c), "1", e] for e, c in g.items() if c] for g in polys]
    return {"n": n, "order": order, "polys": inputs}, expected


def main():
    if hasattr(sys, "set_int_max_str_digits"):
        sys.set_int_max_str_digits(0)  # Exact decimal coefficients from the local solver.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--current", type=Path, default=Path("native/build/libgroebner.so"))
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--singular-limit", type=int, default=60)
    parser.add_argument("--cases", nargs="+", help="case labels to run")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.cases:
        unknown = set(args.cases) - {p[0] for p in problems()}
        if unknown:
            parser.error(f"unknown case names: {sorted(unknown)}")
    if args.trials < 2:
        parser.error("use at least two trials")
    if args.singular_limit < 1:
        parser.error("use a positive Singular process limit")
    paths = {"baseline": args.baseline, "current": args.current}
    engines = {name: Kernel(path) for name, path in paths.items()}
    report = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "compiler": subprocess.check_output(["c++", "--version"], text=True).splitlines()[0],
        "driver_sha256": {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                          for name in ("groebner_shape.py", "groebner_hard.py", "groebner_singular.py")},
        "cpu": next(s.split(":",1)[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines()
                    if s.startswith("model name")),
        "affinity": sorted(os.sched_getaffinity(0)), "trials": args.trials,
        "singular": subprocess.check_output(["Singular", "--version"], text=True).splitlines()[0],
        "libraries_sha256": {k: hashlib.sha256(v.read_bytes()).hexdigest() for k,v in paths.items()},
        "atlas_timer": "Fresh native solve including text input and complete decimal basis output. Copy to Python and equality check excluded.",
        "singular_timer": "Parsed generators to reduced monic basis, after warmup. Parsing, printing and equality check excluded.",
        "singular_process_limit_seconds": args.singular_limit,
        "cases": [],
    }
    for label,n,polys,order in problems():
        if args.cases and label not in args.cases:
            continue
        data = payload(polys, n, order)
        row = {"name": label, "order": order, "input_sha256": hashlib.sha256(data).hexdigest(),
               "samples": {k: [] for k in paths}, "singular_seconds": []}
        report["cases"].append(row)
        reference = None
        for i in range(args.trials):
            for name in paths if i % 2 == 0 else reversed(paths):
                elapsed, solve, route, text = engines[name].solve(data)
                if reference is None:
                    reference = text
                if text != reference:
                    raise RuntimeError(f"{name} disagrees coefficient by coefficient on {label}")
                row["samples"][name].append({"elapsed_seconds": elapsed, "solve_seconds": solve, "route": route})
        row["basis_sha256"] = hashlib.sha256(reference).hexdigest()
        row["basis_bytes"] = len(reference)
        print(label, {k: median(s["elapsed_seconds"] for s in v) for k,v in row["samples"].items()},flush=True)
        args.output.write_text(json.dumps(report,indent=2)+"\n")
        case, expected = singular_case(n, polys, order, reference)
        method = "stdfglm" if order == "lex" else "std"
        row["singular_method"] = method
        for i in range(args.trials):
            try:
                ms, = singular_round([case], method, [1], [expected], timeout=args.singular_limit)
                row["singular_seconds"].append(ms/1000)
            except subprocess.TimeoutExpired:
                row["singular_process_timeout_on_trial"] = i+1
                break
        # A characteristic-zero timeout still permits an independent comparison
        # of every coefficient and exponent after specialization at fresh primes.
        modular = row["singular_prime_seconds"] = {}
        for prime in (65521, 1000003, 1000033, 1000037):
            try:
                def specialized(poly):
                    result = []
                    for num, den, e in poly:
                        c = (int(num) % prime) * pow(int(den), -1, prime) % prime
                        if c:
                            result.append([str(c), "1", e])
                    return result
                reduced = [specialized(poly) for poly in expected]
            except ValueError:
                continue  # An output denominator has no image at this prime.
            mod_case = dict(case, characteristic=prime)
            samples = modular[str(prime)] = []
            for _ in range(args.trials):
                ms, = singular_round([mod_case], method, [1], [reduced], timeout=args.singular_limit)
                samples.append(ms/1000)
            if len(modular) == 2:
                break
        if len(modular) != 2:
            raise RuntimeError(f"Too few comparison primes for {label}")
        print("Singular", row["singular_seconds"], modular, flush=True)
        args.output.write_text(json.dumps(report,indent=2)+"\n")


if __name__ == "__main__":
    main()
