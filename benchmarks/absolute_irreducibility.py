"""Compare absolute irreducibility tests of plane curves in Atlas and Singular.

The inputs are eight rational plane equations from the intrinsic resolution of
x^3+(y^3-z^5)^4 in benchmarks/absolute-irreducibility-cases.json, and the same
equations with the constant term increased by one. Each is irreducible over Q.
The originals split into two conjugate curves over a quadratic field; the
shifted ones are absolutely irreducible.

Atlas answers the request that the resolver sends to the native component
kernel. It counts absolute factors by the nullity of Gao's linear system,
modulo a prime with an exact certificate. Singular runs absfact.lib's
absFactorize and counts the absolute factors as the sum of the degrees of the
minimal polynomials of its orbits. Both run in warm interpreters with one
untimed warm-up per input. Trials alternate the solver order. Trial t
multiplies the input by t+2, so that Atlas cannot reuse an answer from its
per-process certificate cache; the content does not change the curve. The
checks compare each answer with the expected one, outside the timers.

Run from the repository root, for example
    taskset -c 5 python3 benchmarks/absolute_irreducibility.py --trials 5
and pass --solver Atlas to time only Atlas when Singular is not installed.
"""

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks.resolution_zeta import Session

CASES = ROOT / "benchmarks" / "absolute-irreducibility-cases.json"

SINGULAR_HEADER = r'''LIB "absfact.lib";
ring R=0,(x,y),dp;
proc countAbsolute(poly p) {
    def S=absFactorize(p,"a");
    setring S;
    ideal H=absolute_factors[1];
    ideal M=absolute_factors[3];
    int reported=absolute_factors[4];
    ring P=0,(x,y,a),dp;
    ideal M=imap(S,M);
    int n=0;
    for (int i=2;i<=size(H);i++) {
        if (deg(M[i])>1) { n=n+deg(M[i]); } else { n=n+1; }
    }
    print("ATLASBENCH "+string(n)+" "+string(reported));
}
print("ATLASBENCH ready");
'''

ATLAS_WORKER = f'''import json, sys
sys.path.insert(0, {str(ROOT)!r})
from engine.kernel_json import kernel_json
print("ATLASBENCH ready", flush=True)
for line in sys.stdin:
    answer = kernel_json("atlas_component_geometry", "absolute_factor", width=2, relation=None,
                         polynomial=line.strip(), primitive=False, support_checked=True, effort="1")
    print("ATLASBENCH " + json.dumps(answer), flush=True)
'''


def load_cases():
    cases = {}
    for case in json.loads(CASES.read_text()):
        terms = [tuple(map(int, term.split())) for term in case["polynomial"].split(";")]
        cases[case["name"]] = (terms, False)
        constant = sum(c for c, a, b in terms if (a, b) == (0, 0))
        shifted = [t for t in terms if t[1:] != (0, 0)] + ([(constant + 1, 0, 0)] if constant != -1 else [])
        cases[case["name"] + "-shifted"] = (shifted, True)
    return cases


def row(terms, scale):
    return ";".join(f"{scale*c} {a} {b}" for c, a, b in terms)


def expression(terms, scale):
    return "+".join(f"({scale*c})*x^{a}*y^{b}" for c, a, b in terms)


class Solver:
    def __init__(self, label):
        self.label = label
        if label == "Singular":
            self.command = ["Singular", "-q", "--no-rc", "--random=1"]
            self.setup = SINGULAR_HEADER
        else:
            self.command = [sys.executable, "-I", "-u", "-c", ATLAS_WORKER]
            self.setup = ""

    def job(self, terms_and_scale):
        terms, scale = terms_and_scale
        if self.label == "Singular":
            return f"countAbsolute({expression(terms, scale)});\n"
        return row(terms, scale) + "\n"

    def check(self, answer, irreducible):
        if self.label == "Singular":
            counted, reported = map(int, answer.split())
            if counted != (1 if irreducible else 2):
                raise AssertionError(f"Singular counted {counted} absolute factors ({reported} reported)")
        elif json.loads(answer) is not irreducible:
            raise AssertionError(f"Atlas answered {answer}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--case", action="append")
    parser.add_argument("--solver", action="append", choices=("Atlas", "Singular"))
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be positive")
    cases = load_cases()
    for name in args.case or ():
        if name not in cases:
            parser.error(f"unknown case {name}; choose from {', '.join(cases)}")
    labels = args.solver or ["Atlas", "Singular"]
    with ExitStack() as stack:
        warm = {label: (solver, stack.enter_context(Session(solver, os.environ, args.timeout)))
                for label in labels for solver in (Solver(label),)}
        for name in args.case or cases:
            terms, irreducible = cases[name]
            for solver, session in warm.values():
                _, answer = session.warm((terms, 1))
                solver.check(answer, irreducible)
            samples = {label: [] for label in warm}
            for n in range(args.trials):
                for label in (labels if n % 2 == 0 else reversed(labels)):
                    solver, session = warm[label]
                    elapsed, answer = session.warm((terms, n + 2))
                    solver.check(answer, irreducible)
                    samples[label].append(elapsed)
            for label, times in samples.items():
                values = ", ".join(f"{t:.3f}" for t in times)
                print(f"{name} | warm | {label} | {values} | median {statistics.median(times):.3f} ms", flush=True)


if __name__ == "__main__":
    main()
