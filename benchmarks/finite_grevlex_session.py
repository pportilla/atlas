"""Time a fresh Atlas quotient reduction and groebner(I) on triangular GF(7) ideals."""
import argparse
import json
from pathlib import Path
from statistics import median
import subprocess
import sys


TRIAL = r"""
import json, sys, time
from engine.session import new_session

width = int(sys.argv[1])
names = [f"x{i}" for i in range(width)]
forms = ["+".join(names[i:]) for i in range(width)]
s = new_session(None)
setup = ["A=ring(" + ",".join(map(repr, names)) + ",coeffs=GF(7))",
         "I=ideal(" + ",".join(forms) + ")", "P=ideal(" + ",".join(names) + ")",
         "C=localized_ring(P,modulo=I).domain"]
list(s.run("\n".join(setup)))
assert s.variables["A"].order == "grevlex"
assert "prime_chart_basis" not in vars(s.variables["C"])
start = time.perf_counter_ns()
list(s.run('v=polynomial("x0+1",ring=C)'))
first_reduction = time.perf_counter_ns() - start
assert str(s.variables["v"]) == "1"
assert "_standard_basis" not in vars(s.variables["I"])
start = time.perf_counter_ns()
list(s.run("G=groebner(I)"))
rows = s.variables["G"].generators
basis_time = time.perf_counter_ns() - start
assert s.variables["G"].parent is s.variables["A"]
print(json.dumps([first_reduction / 1e6, basis_time / 1e6, sorted(map(str, rows)) == sorted(names)]))
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=9)
    parser.add_argument("--baseline-tree", type=Path, help="another built Atlas checkout with finite-field groebner")
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("Use a positive number of trials.")
    trees = {"current": Path(__file__).resolve().parents[1]}
    if args.baseline_tree:
        trees["baseline"] = args.baseline_tree
    for width in (8, 16):
        samples = {key: [] for key in trees}
        for i in range(args.trials):
            for key in (trees if i % 2 == 0 else reversed(trees)):
                child = subprocess.run([sys.executable, "-c", TRIAL, str(width)], cwd=trees[key],
                                       check=True, stdout=subprocess.PIPE, text=True)
                samples[key].append(json.loads(child.stdout))
        for key, trials in samples.items():
            reduction, basis, reduced = zip(*trials)
            print(f"{width} variables, {key}: first quotient reduction {median(reduction):.3f} ms, "
                  f"groebner(I) {median(basis):.3f} ms, reduced to the variables: {all(reduced)}", flush=True)
            if key == "current" and not all(reduced):
                raise ValueError("The reduced basis must consist of the coordinate variables.")


if __name__ == "__main__":
    main()
