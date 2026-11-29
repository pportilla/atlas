"""Time saturations I : u^infinity of zero-dimensional ideals in Atlas and Singular.

Atlas answers through the native "saturate_grevlex" operation, which uses the
multiplication matrix of u on Q[x]/I (native/ideal-algorithms.md, "Saturation
of zero-dimensional ideals"); Singular through sat(I, u) in the ring dp. Every
trial runs in a fresh process, so the grevlex basis of I that Atlas keeps for
repeated saturations is recomputed each time. Both answers are compared as
ideals by mutual reduction in Singular, and Atlas's reduced basis is compared
with the t-free part of Atlas's elimination basis of I + (t*u - 1).

The built-in cases are complete intersections of three dense polynomials whose
common zeros include a fat point at the origin, saturated by a form vanishing
there. Further cases can be given as payload files in the format of the
native request "saturate_grevlex n s" (one header line, s generators, then u).

Example: python3 benchmarks/finite_saturation_singular.py --cpu 2 --trials 5
"""
import argparse
import ctypes
import json
import os
import platform
import random
import subprocess
import sys
import time
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
LIBRARY = ROOT / "native" / "build" / ("libgroebner.dylib" if sys.platform == "darwin" else "libgroebner.so")
NAMES = "xyzwvutsrqponmlkjihgfedcba"


def dense(rng, n, degree, low, bound):
    """A polynomial in rows format with every monomial of degree low..degree."""
    terms = []
    def exponents(k, left):
        if k == n - 1:
            yield (left,)
            return
        for e in range(left, -1, -1):
            for rest in exponents(k + 1, left - e):
                yield (e,) + rest
    for d in range(degree, low - 1, -1):
        for e in exponents(0, d):
            c = rng.randint(-bound, bound)
            if c:
                terms.append(f"{c} " + " ".join(map(str, e)))
    return ";".join(terms)


def case(seed, n, degrees, order, bound=9):
    """Generators with no terms below `order`: the origin is a point of multiplicity order^n."""
    rng = random.Random(seed)
    rows = [dense(rng, n, d, order, bound) for d in degrees]
    linear = ";".join(f"{rng.randint(1, bound)} " + " ".join("1" if j == i else "0" for j in range(n)) for i in range(n))
    return dict(n=n, generators=rows, by=linear)


CASES = {
    "fat-origin-3-3-4": case(1, 3, (3, 3, 4), 2),
    "fat-origin-4-4-5": case(2, 3, (4, 4, 5), 2),
    "simple-origin-5-5-6": case(3, 3, (5, 5, 6), 1),
    "fat-origin-4-vars": case(4, 4, (3, 3, 3, 4), 2),
}


def payload(spec):
    lines = [f"saturate_grevlex {spec['n']} {len(spec['generators'])}", *spec["generators"], spec["by"]]
    return "\n".join(lines) + "\n"


def from_file(path):
    text = Path(path).read_text()
    if text.startswith("#"):
        text = text.split("\n", 1)[1]
    lines = [line for line in text.splitlines() if line.strip()]
    op, n, s = lines[0].split()[:3]
    if op != "saturate_grevlex":
        raise ValueError(f"{path} is not a saturate_grevlex request")
    return dict(n=int(n), generators=lines[1:1 + int(s)], by=lines[1 + int(s)])


ATLAS_CHILD = r"""
import ctypes, sys, time
lib = ctypes.CDLL(sys.argv[1])
lib.atlas_ideal.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
lib.atlas_ideal.restype = ctypes.c_void_p
lib.atlas_groebner_release.argtypes = [ctypes.c_void_p]
lib.atlas_groebner_error.restype = ctypes.c_char_p
data = sys.stdin.buffer.read()
start = time.perf_counter()
answer = lib.atlas_ideal(data, len(data))
elapsed = time.perf_counter() - start
if not answer:
    sys.exit(lib.atlas_groebner_error().decode())
text = ctypes.string_at(answer).decode()
lib.atlas_groebner_release(answer)
sys.stdout.write(f"{elapsed:.6f}\n" + text)
"""


def atlas(request, timeout):
    """One saturation in a fresh process: (seconds, reduced basis rows)."""
    result = subprocess.run([sys.executable, "-c", ATLAS_CHILD, str(LIBRARY)], input=request.encode(),
                            capture_output=True, timeout=timeout, check=True)
    lines = result.stdout.decode().splitlines()
    return float(lines[0]), [line for line in lines[1:] if line.strip()]


def eliminated(spec, timeout):
    """The reference by elimination in Atlas's exact engine: the t-free part of the basis of I + (t*u - 1)."""
    n = spec["n"]
    def shift(row, power=0):
        return ";".join(" ".join([t.split()[0], str(power), *t.split()[1:]]) for t in row.split(";"))
    rows = [shift(g) for g in spec["generators"]] + [shift(spec["by"], 1) + ";-1 " + " ".join(["0"] * (n + 1))]
    child = r"""
import ctypes, sys
lib = ctypes.CDLL(sys.argv[1])
lib.atlas_groebner.argtypes = [ctypes.c_char_p, ctypes.c_size_t]; lib.atlas_groebner.restype = ctypes.c_void_p
lib.atlas_groebner_text.argtypes = [ctypes.c_void_p]; lib.atlas_groebner_text.restype = ctypes.c_char_p
data = sys.stdin.buffer.read()
handle = lib.atlas_groebner(data, len(data))
sys.stdout.write(lib.atlas_groebner_text(handle).decode())
"""
    data = f"{n + 1} 2 0\n" + "\n".join(rows) + "\n"
    result = subprocess.run([sys.executable, "-c", child, str(LIBRARY)], input=data.encode(), capture_output=True,
                            timeout=timeout, check=True)
    out = []
    for line in result.stdout.decode().splitlines():
        terms = [t.split() for t in line.split(";") if t.strip()]
        if not terms or int(terms[0][1]):
            continue  # an element with t in its head
        out.append(";".join(" ".join([t[0], *t[2:]]) for t in terms))
    return out


def canonical(rows):
    """Rows as sets of (exponents, rational) terms, so that formats do not matter."""
    from fractions import Fraction
    out = []
    for row in rows:
        terms = {}
        for term in row.split(";"):
            parts = term.split()
            terms[tuple(map(int, parts[1:]))] = Fraction(parts[0])
        lead = terms[next(iter(terms))]
        out.append(frozenset((e, c / lead) for e, c in terms.items()))
    return sorted(out, key=repr)


def singular_text(row, n):
    """A rows-format polynomial as a Singular expression."""
    terms = []
    for term in row.split(";"):
        parts = term.split()
        monomial = "*".join(f"{NAMES[k]}^{e}" for k, e in enumerate(map(int, parts[1:])) if e)
        terms.append(f"({parts[0]})" + (f"*{monomial}" if monomial else ""))
    return "+".join(terms) or "0"


def singular_source(spec, atlas_rows, repeats):
    n = spec["n"]
    names = ",".join(NAMES[:n])
    gens = ",".join(singular_text(g, n) for g in spec["generators"])
    lines = ['option(redSB);', 'system("--ticks-per-sec",1000000);', f"ring R=0,({names}),dp;",
             f"ideal I={gens};", f"poly u={singular_text(spec['by'], n)};",
             f"ideal A={','.join(singular_text(r, n) for r in atlas_rows) or '0'};",
             # Some Singular versions return (ideal, exponent), others just the ideal.
             'proc saturation(ideal I,poly u){def S=sat(I,ideal(u));'
             'if(typeof(S)=="list"){return(S[1]);} return(S);}',
             "ideal S=saturation(I,u);", "int k;", "int start=rtimer;",
             f"for(k=1;k<={repeats};k++){{S=saturation(I,u);}}", "int elapsed=rtimer-start;",
             "ideal SS=std(S); ideal AA=std(A);",
             "int ok=(size(reduce(A,SS))==0)&&(size(reduce(S,AA))==0);",
             'print("SATURATION "+string(ok)+" "+string(elapsed)+" "+string(vdim(SS)));', "quit;"]
    return "\n".join(lines)


def singular(spec, atlas_rows, repeats, timeout):
    result = subprocess.run(["Singular", "-q", "--no-rc"], input=singular_source(spec, atlas_rows, repeats),
                            text=True, capture_output=True, timeout=timeout, check=True)
    lines = result.stdout.splitlines()
    answer = [line.split() for line in lines if line.startswith("SATURATION ")]
    if any(s.lstrip().startswith("?") for s in lines) or len(answer) != 1:
        raise ValueError(result.stdout + result.stderr)
    return answer[0][1] == "1", int(answer[0][2]) / repeats / 1e6, int(answer[0][3])


def conditions(cpu):
    flint = subprocess.run(["pkg-config", "--modversion", "flint"], capture_output=True, text=True).stdout.strip()
    try:
        version = subprocess.run(["Singular", "--version"], capture_output=True, text=True, timeout=30).stdout
        version = version.splitlines()[0] if version else "unknown"
    except (OSError, subprocess.SubprocessError):
        version = None
    model = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                  if line.startswith("model name")), platform.processor()) if Path("/proc/cpuinfo").exists() else ""
    return dict(cpu=cpu, model=model, threads=os.cpu_count(), flint=flint, singular=version,
                python=platform.python_version(), load=os.getloadavg())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cpu", type=int, help="pin this process and its children to one CPU")
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=3, help="Singular repetitions per trial")
    parser.add_argument("--payload", action="append", default=[], help="a saturate_grevlex request file")
    parser.add_argument("--only", action="append", default=[], help="run only these built-in cases")
    parser.add_argument("--atlas-only", action="store_true", help="skip Singular (agreement with elimination only)")
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.trials, args.repeats) < 1:
        parser.error("trials and repeats must be positive")
    if args.cpu is not None:
        os.sched_setaffinity(0, {args.cpu})
    cases = {name: spec for name, spec in CASES.items() if not args.only or name in args.only}
    for path in args.payload:
        cases[Path(path).name] = from_file(path)
    report = dict(conditions=conditions(args.cpu), trials=args.trials, repeats=args.repeats, cases={})
    for name, spec in cases.items():
        request = payload(spec)
        _, rows = atlas(request, args.timeout)
        reference = eliminated(spec, args.timeout)
        record = dict(atlas_basis=len(rows), agrees_with_elimination=canonical(rows) == canonical(reference),
                      samples={"atlas_s": [], "singular_s": []})
        for trial in range(args.trials):
            order = ("atlas", "singular") if trial % 2 == 0 else ("singular", "atlas")
            for system in order:
                if system == "atlas":
                    seconds, again = atlas(request, args.timeout)
                    if again != rows:
                        raise ValueError(f"Atlas changed its answer on {name}")
                    record["samples"]["atlas_s"].append(seconds)
                elif not args.atlas_only:
                    same, seconds, colength = singular(spec, rows, args.repeats, args.timeout)
                    record.update(agrees_with_singular=same, colength=colength)
                    record["samples"]["singular_s"].append(seconds)
        record["medians"] = {k: median(v) for k, v in record["samples"].items() if v}
        report["cases"][name] = record
        print(name, json.dumps(record["medians"]), "elimination", record["agrees_with_elimination"],
              "singular", record.get("agrees_with_singular"), flush=True)
    text = json.dumps(report, indent=1)
    if args.output:
        args.output.write_text(text + "\n")
    else:
        print(text)
    if not all(r["agrees_with_elimination"] and r.get("agrees_with_singular", True) for r in report["cases"].values()):
        sys.exit("disagreement")


if __name__ == "__main__":
    main()
