"""Measure the public Gröbner call in two complete Atlas checkouts."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
import subprocess
import sys

from groebner_shape import problems


# The child imports the session in the checkout from which it runs. Its
# ordinary isolated algebra worker inherits that checkout as well.
TRIAL = """
import hashlib, json, sys, time
from engine.session import new_session

session = new_session(None)
list(session.run(sys.stdin.read()))
started = time.perf_counter()
list(session.run('G = groebner(I)'))
basis = session.variables['G']
rows = basis.result['generators']
elapsed = time.perf_counter() - started
started = time.perf_counter()
live = basis.generators
materialize = time.perf_counter() - started
assert len(rows) == len(live)
digest = hashlib.sha256('\\n'.join(rows).encode()).hexdigest()
print(json.dumps(dict(seconds=elapsed, first_generators_seconds=materialize, sha256=digest)))
"""


def setup(n, polys, order):
    names = [f"x{i}" for i in range(n)]
    def expression(poly):
        return "+".join("*".join([f"({coefficient})", *[f"{x}^{e}" for x, e in zip(names, m) if e]])
                        for m, coefficient in poly.items() if coefficient)
    coordinates = ", ".join(names) + " = coordinates(" + ", ".join(map(repr, names)) + ", order=" + repr(order) + ")"
    ideal = "I = ideal(" + ", ".join(map(expression, polys)) + ", order=" + repr(order) + ")"
    return coordinates + "\n" + ideal + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-tree", type=Path, required=True)
    parser.add_argument("--current-tree", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.trials < 2:
        parser.error("use at least two trials")
    roots = {"baseline": args.baseline_tree, "current": args.current_tree}
    report = {"trials": args.trials,
              "timer": "Fresh public session with the ideal already declared. From G = groebner(I) through reading G.result['generators'].",
              "first_generators_seconds": "Additional time to access all live polynomial objects in G.generators.",
              "library_sha256": {k: hashlib.sha256((v / "native/build/libgroebner.so").read_bytes()).hexdigest()
                                 for k, v in roots.items()}, "cases": []}
    targets = {"two degree-15 equations", "three quintics", "six quadrics", "held-out six quadrics"}
    for label, n, polys, order in problems():
        if label not in targets:
            continue
        source = setup(n, polys, order)
        samples = {k: [] for k in roots}
        digest = None
        for trial in range(args.trials):
            for name in roots if trial % 2 == 0 else reversed(roots):
                run = subprocess.run([sys.executable, "-c", TRIAL], cwd=roots[name], input=source, text=True,
                                     capture_output=True, timeout=120)
                if run.returncode:
                    raise RuntimeError(run.stderr)
                result = json.loads(run.stdout)
                returned = result.pop("sha256")
                if digest is not None and digest != returned:
                    raise ValueError(f"{label} public generator text differs between runs")
                digest = returned
                samples[name].append(result)
        report["cases"].append({"name": label, "generator_text_sha256": digest, "samples": samples})
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(label, {k: median(s["seconds"] for s in v) for k, v in samples.items()}, flush=True)


if __name__ == "__main__":
    main()
