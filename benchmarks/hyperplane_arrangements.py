#!/usr/bin/env python3
"""Time central hyperplane arrangements in Atlas and in Singular's resolve.lib.

Atlas resolves a reduced essential central arrangement in four to eight
coordinates with the wonderful model of De Concini and Procesi, or with the
regular Newton fan when that fan is no larger (engine/plane_arrangement.py).
For each case and mode the driver runs fresh Atlas processes with both zeta
functions and a quick search. In the same process it replays the dual
complex and the topological zeta from the saved record. Singular computes the
embedded resolution resolve(ideal(f), "A") and the local topological zeta
with zetaDL from reszeta.lib, timed by rtimer. Agreement compares the two
topological zeta functions at several rational values of s.

    python3 benchmarks/hyperplane_arrangements.py --trials 3 --output arrangements.json
    python3 benchmarks/hyperplane_arrangements.py --zoo ../resolution-zoo --modes intrinsic

--zoo adds every N07 arrangement of the fourfold and fivefold screen. --cases
selects names such as n07/f4-arrangement-6-1, and --append merges a run into
an existing report. Without a Singular executable the report records Atlas
alone and says so. A process that fails, for example under a memory limit,
is recorded with its exit code.
"""

import argparse
from fractions import Fraction
import json
import os
from pathlib import Path
import platform
import re
import shutil
import signal
from statistics import median
import subprocess
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
PREFIX = "ATLASBENCH "
NAMES = ("x", "y", "z", "t", "u", "v", "w", "r")
# The examples of the wonderful model and a fixed sample of the N07 family
# in the Resolution Zoo fourfold and fivefold screen.
CASES = {
    "pencil_triple_line": "x*y*z*t*(x+y)",
    "generic_five": "x*y*z*t*(x+y+z+t)",
    "two_pencils": "x*y*(x+y)*z*t*(z+t)",
    "n07/f4-arrangement-6-1": "x*y*z*t*u*(x+y+z+t+u)",
    "n07/f4-arrangement-6-2": "x*y*z*t*u*(x+y+z)",
    "n07/f4-arrangement-6-3": "x*y*z*t*u*(x+y)",
    "n07/f4-arrangement-7-4": "x*y*z*t*u*(x+y+z+t+u)*(x+2*y+3*z+4*t+5*u)",
    "n07/f4-arrangement-7-7": "x*y*z*t*u*(x-z-u)*(x-z+t)",
    "n07/f4-arrangement-7-12": "x*y*z*t*u*(x+y)*(z+t)",
    "n07/f4-arrangement-8-14": "x*y*z*t*(z-t+u)*(y+z+u)*(x+y-t)*(x-y+u)",
    "n07/f4-arrangement-8-21": "x*y*z*t*(y+t-u)*(x-y+z)*(y+t)*(x-t-u)",
    "n07/f4-arrangement-8-40": "x*y*z*t*u*(y+z-u)*(z-u)*(y+z)",
    "n07/f5-arrangement-7-1": "x*y*z*t*u*v*(x+y+z+t+u+v)",
    "n07/f5-arrangement-7-3": "x*y*z*t*u*v*(x+y)",
    "n07/f5-arrangement-8-5": "x*y*z*t*(z-t-u)*(y+t+u)*(x-y+v)*(y-z+v)",
    "n07/f5-arrangement-8-12": "x*y*z*t*u*v*(x+y)*(z+t)",
    "n07/f5-arrangement-9-14": "x*y*z*t*u*(x+t-v)*(z+t-u)*(x+z+v)*(y-z+v)",
    "n07/f5-arrangement-9-39": "x*y*z*t*u*v*(y-u)*(y+u)*(y+u+v)",
}
ATLAS_WORKER = """
import json, sys, time
sys.path.insert(0, sys.argv[1])
from engine.resolve import resolve
from engine.resolution_complex import dual_complex
from engine.resolution_zetas import replay_zetas
request = json.loads(sys.argv[2])
start = time.perf_counter()
record = resolve(request)
wall = (time.perf_counter() - start) * 1000
row = dict(wall_ms=round(wall, 3), status=record["status"], engine=record.get("engine"),
           charts=len(record.get("charts", ())), elapsed_ms=record.get("elapsed_ms"))
if record["status"] == "resolved":
    complex_ = record["dual_complex"]
    row.update(complex=complex_["status"], vertices=len(complex_["vertices"]), cells=len(complex_["cells"]))
    for kind in ("topological", "monodromy"):
        zeta = record.get(kind + "_zeta", {})
        row[kind] = zeta.get("expression") if zeta.get("status") == "computed" else zeta.get("status")
    row["pole_check"] = record.get("monodromy_check", {}).get("status")
    start = time.perf_counter()
    row["replayed_complex"] = dual_complex(record) == complex_
    # The saved monodromy zeta would also repeat the unbounded nearby search.
    saved = {k: v for k, v in record.items() if k not in ("monodromy_zeta", "monodromy_check")}
    replay = replay_zetas(dict(record=saved, zetas=["topological"]))
    row["replayed_topological"] = replay["topological_zeta"]["expression"] == row["topological"]
    row["replay_ms"] = round((time.perf_counter() - start) * 1000, 3)
print("ATLASBENCH " + json.dumps(row), flush=True)
"""
SINGULAR_JOB = """LIB "reszeta.lib";
system("--ticks-per-sec", 1000000);
ring R = 0,({variables}),dp;
poly f = {equation};
int t = rtimer;
list re = resolve(ideal(f), "A");
list zetas = zetaDL(re, 1, "local", "A");
int elapsed = rtimer - t;
print("ATLASBENCH " + string(elapsed) + "|" + string(size(re[1])) + "|" + zetas[1]);
quit;
"""


def variables_of(equation):
    used = set(re.findall(r"[a-z]", equation))
    return [name for name in NAMES if name in used]


def run(command, timeout, payload=None):
    start = perf_counter()
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, start_new_session=True, cwd=ROOT) as process:
        try:
            output, _ = process.communicate(payload, timeout=timeout)
        except subprocess.TimeoutExpired:
            # The Atlas supervisor reaps its workers when it receives TERM.
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            return None, (perf_counter() - start) * 1000
    answers = [line[len(PREFIX):] for line in output.splitlines() if line.startswith(PREFIX)]
    if process.returncode or len(answers) != 1:
        # A process stopped by a memory limit or an error is a result as well.
        return {"exit_code": process.returncode, "output": output[-2000:]}, (perf_counter() - start) * 1000
    return answers[0], (perf_counter() - start) * 1000


def atlas(equation, mode, timeout):
    request = dict(polynomial=equation, variables=variables_of(equation), mode=mode, search="quick",
                   compute="cpu", zetas=["topological", "monodromy"])
    answer, wall = run([sys.executable, "-I", "-u", "-c", ATLAS_WORKER, str(ROOT), json.dumps(request)], timeout)
    if answer is None:
        return dict(timeout_s=timeout, process_ms=round(wall, 3))
    if isinstance(answer, dict):
        return dict(answer, process_ms=round(wall, 3))
    return dict(json.loads(answer), process_ms=round(wall, 3))


def singular(executable, equation, timeout):
    job = SINGULAR_JOB.format(variables=",".join(variables_of(equation)), equation=equation)
    answer, wall = run([executable, "-q", "--no-rc"], timeout, job)
    if answer is None:
        return dict(timeout_s=timeout, process_ms=round(wall, 3))
    if isinstance(answer, dict):
        return dict(answer, process_ms=round(wall, 3))
    microseconds, charts, zeta = answer.split("|", 2)
    return dict(compute_ms=int(microseconds) / 1000, process_ms=round(wall, 3), charts=int(charts),
                topological=zeta.strip())


def evaluate(expression, s, compact=False):
    """A univariate rational function at a rational point, without a symbolic library."""
    text = expression.replace(" ", "")
    if compact:
        # Singular prints 2s3 for 2*s^3.
        text = re.sub(r"s([0-9]+)", r"s^\1", text)
        text = re.sub(r"([0-9])s", r"\1*s", text)
    if not re.fullmatch(r"[0-9s()+*/^\-]+", text):
        raise ValueError(f"Unexpected expression {expression!r}")
    text = re.sub(r"([0-9]+)", r"Fraction(\1)", text.replace("^", "**"))
    return eval(text, {"__builtins__": {}}, {"Fraction": Fraction, "s": s})


def agree(atlas_zeta, singular_zeta):
    points = (Fraction(0), Fraction(1), Fraction(2, 7), Fraction(-3, 11), Fraction(5))
    return all(evaluate(atlas_zeta, s) == evaluate(singular_zeta, s, compact=True) for s in points)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=120, help="Seconds per process")
    parser.add_argument("--modes", default="embedded,intrinsic")
    parser.add_argument("--singular", default="Singular")
    parser.add_argument("--zoo", type=Path, help="Resolution Zoo checkout: add every N07 screen equation")
    parser.add_argument("--cases", nargs="*", help="Case names to run")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--append", action="store_true", help="Keep the cases already in the output file")
    args = parser.parse_args()
    cases = dict(CASES)
    if args.zoo:
        screen = json.loads((args.zoo / "screens" / "fourfold-fivefold-screen.json").read_text())
        cases.update({"n07/" + c["id"]: c["equation"] for c in screen["cases"] if c.get("family") == "N07"})
    if args.cases:
        cases = {name: cases[name] for name in args.cases}
    executable = shutil.which(args.singular)
    report = dict(processor=platform.processor() or platform.machine(), kernel=platform.release(),
                  python=platform.python_version(), cpus=os.cpu_count(), trials=args.trials,
                  timeout_s=args.timeout, singular=executable or "unavailable",
                  conditions="Fresh Atlas process per trial with both zetas and a quick search, followed by "
                             "replay of the dual complex and the topological zeta in that process. Singular "
                             "resolve(ideal(f),\"A\") and zetaDL(re,1,\"local\",\"A\") in characteristic zero, "
                             "embedded only, timed by rtimer, after the Atlas trials of the same case.",
                  cases={})
    if args.append and args.output and args.output.is_file():
        report["cases"] = json.loads(args.output.read_text())["cases"]
    for name, equation in cases.items():
        entry = report["cases"].get(name, {})
        entry.update(equation=equation, variables=variables_of(equation))
        for mode in args.modes.split(","):
            samples = [atlas(equation, mode, args.timeout) for _ in range(args.trials)]
            times = [s["wall_ms"] for s in samples if "wall_ms" in s]
            entry[mode] = dict(samples=samples, median_wall_ms=median(times) if times else None)
            print(name, mode, samples[-1].get("engine"), samples[-1].get("charts"),
                  entry[mode]["median_wall_ms"], flush=True)
        if executable and "embedded" in entry:
            runs = [singular(executable, equation, args.timeout) for _ in range(args.trials)]
            times = [r["compute_ms"] for r in runs if "compute_ms" in r]
            entry["singular"] = dict(samples=runs, median_compute_ms=median(times) if times else None)
            ours = entry["embedded"]["samples"][-1].get("topological")
            theirs = next((r["topological"] for r in runs if "topological" in r), None)
            if ours and theirs:
                entry["topological_agreement"] = agree(ours, theirs)
            print(name, "singular", entry["singular"]["median_compute_ms"], entry.get("topological_agreement"),
                  flush=True)
        report["cases"][name] = entry
        if args.output:
            args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
