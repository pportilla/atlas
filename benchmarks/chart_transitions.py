"""Time explicit chart transitions and closed overlaps against Singular.

On ordinary charts of a resolution, Atlas inverts each chart map once,
certifies the inverse and composes it with the other chart map. Singular
saturates the equality of the two chart maps by the exceptional pivots and
eliminates all but one target coordinate, as the general route does. Both
systems use the same chart pairs. The script checks that every Atlas
coordinate relation d(u)t-n(u) lies in Singular's closed overlap and that it
generates Singular's elimination ideal for that coordinate. It also compares
the closed overlap of Atlas's one-pivot-at-a-time saturation with Singular's
saturation by the product of the pivots.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
from time import perf_counter_ns

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from engine import atlas
from engine import native_polynomial as np
from engine.atlas_gluing import _ordinary_overlaps
from engine.chart_gluing_kernel import chart_input, values
from engine.kernel_json import kernel_json
from engine.local_blowups import _is_strict
from engine.native_library import _LIBRARY
from engine.polynomial import parse
from engine.resolve import resolve

INPUTS = (("x^3+(y^2*z+z^4)^4", "embedded"), ("x^3+(y^2-z^5)^2", "intrinsic"))

SINGULAR_PROCS = """
proc transitionRelations(ideal S, int first, int last) {
    ideal out;
    int i,k;
    poly others;
    ideal rel;
    for(i=first;i<=last;i++){
        others=1;
        for(k=first;k<=last;k++){ if(k!=i){others=others*var(k);} }
        rel=eliminate(S,others);
        out=out+rel;
    }
    return(out);
}
"""


def singular_rows(polys):
    return ",".join(str(f).replace("**", "^") for f in polys) or "0"


def chart_pairs(limit):
    for text, mode in INPUTS:
        names = ["x", "y", "z"]
        record = resolve({"polynomial": text, "variables": names, "mode": mode, "compute": "cpu",
                          "search": "quick", "seconds": 120})
        if record["status"] != "resolved":
            raise RuntimeError(f"{text} did not resolve")
        charts = atlas.from_record(record, parse(text, names))
        boundaries = [{k: ideal for k, _, _, ideal in c.components if not _is_strict(k)} for c in charts]
        closed = _ordinary_overlaps(charts, boundaries)
        found = 0
        for i in range(len(charts)):
            for j in range(i + 1, len(charts)):
                a, b = charts[i], charts[j]
                pair = kernel_json("atlas_chart_geometry", "transition", a=chart_input(a), b=chart_input(b))
                if pair is None or closed is None:
                    continue
                yield f"{mode}:{text}:{i}-{j}", a, b, boundaries[i], boundaries[j], closed, i, j
                found += 1
                if found >= limit:
                    break
            if found >= limit:
                break


def singular_setup(a, b, boundary_a, boundary_b, pair):
    left = np.symbols(f"u0:{len(a.variables)}")
    right = np.symbols(f"v0:{len(b.variables)}")
    ra, rb = dict(zip(a.variables, left)), dict(zip(b.variables, right))
    images_b = dict(b.coordinates)
    graph = [f.xreplace(ra) - images_b[name].xreplace(rb) for name, f in a.coordinates]
    pivot = np.S.One
    for ideal, rename in ((boundary_a, ra), (boundary_b, rb)):
        for generators in ideal.values():
            pivot *= next(g for g in generators if g != 0).xreplace(rename)
    relations = []
    for fractions, source, target in ((pair["forward"], a, right), (pair["backward"], b, left)):
        rename = ra if source is a else rb
        for (n, d), t in zip((values(source.variables, f) for f in fractions), target):
            relations.append(d.xreplace(rename) * t - n.xreplace(rename))
    variables = (*left, *right)
    return (f"ring R=0,({singular_rows(variables)}),dp;\n"
            f"ideal G={singular_rows(graph)}; ideal H={pivot}; ideal A={singular_rows(relations)};\n"
            f"int leftWidth={len(left)}; int totalWidth={len(variables)};\n").replace("**", "^")


def time_singular(setup, batch):
    program = ('LIB "elim.lib";\n' + setup + SINGULAR_PROCS
               + 'int i; ideal S=sat(G,H); ideal E;\n'
               + 'int start=rtimer;\n'
               + f'for(i=0;i<{batch};i++){{S=sat(G,H); '
               + 'E=transitionRelations(S,leftWidth+1,totalWidth)+transitionRelations(S,1,leftWidth);}\n'
               + 'int elapsed=rtimer-start;\n'
               + 'ideal B=std(S);\n'
               + 'int inside=(size(reduce(A,B))==0);\n'
               + 'int generated=(size(reduce(E,std(A)))==0);\n'
               + 'print("RESULT "+string(inside)+" "+string(generated)+" "+string(elapsed));\nquit;\n')
    command = ["Singular", "-q", "--no-rc", "--random=47", "--threads=1",
               "--flint-threads=1", "--ticks-per-sec=1000000"]
    proc = subprocess.run(command, input=program, capture_output=True, text=True, check=True, timeout=600)
    lines = proc.stdout.strip().splitlines()
    if proc.stderr or len(lines) != 1 or not lines[0].startswith("RESULT "):
        raise RuntimeError(proc.stderr + proc.stdout)
    _, inside, generated, elapsed = lines[0].split()
    return inside == "1" and generated == "1", int(elapsed) / batch


def time_atlas(a, b, closed, i, j, batch):
    request = dict(a=chart_input(a), b=chart_input(b))

    def run(fresh):
        start = perf_counter_ns()
        for _ in range(batch):
            kernel_json("atlas_chart_geometry", "transition", **request, fresh=fresh)
        return (perf_counter_ns() - start) / (1000 * batch)

    fresh, warm = run(True), run(False)
    start = perf_counter_ns()
    for _ in range(batch):
        closed(i, j)
    return fresh, warm, (perf_counter_ns() - start) / (1000 * batch)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--batch", type=int, default=3)
    parser.add_argument("--pairs", type=int, default=12, help="chart pairs taken from each resolution")
    parser.add_argument("--cpu", type=int, help="pin both processes to this logical CPU on Linux")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.trials < 2 or args.batch < 1 or args.pairs < 1:
        parser.error("Choose at least two trials, a positive batch size and at least one pair.")
    if args.cpu is not None:
        os.sched_setaffinity(0, {args.cpu})
    cpu = platform.machine()
    if Path("/proc/cpuinfo").exists():
        cpu = next((line.partition(":")[2].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                    if line.startswith("model name")), cpu)
    result = {
        "cpu": cpu, "logical_cpu": args.cpu, "trials": args.trials, "batch": args.batch,
        "atlas_library_sha256": hashlib.sha256(_LIBRARY.read_bytes()).hexdigest(),
        "Singular": subprocess.check_output(["Singular", "--version"], text=True).splitlines()[0],
        "conditions": (
            "Both systems take the same pairs of ordinary charts of two canonical resolutions over QQ. "
            "Atlas transition_fresh recomputes and certifies both chart inverses, then composes and "
            "reduces the fractions in both directions; transition_warm reuses the inverses, as gluing "
            "does after the first pair; closed_overlap is the general route's saturated graph, one pivot "
            "at a time. Singular saturates the graph by the product of the pivots (sat) and eliminates "
            "all but one coordinate of each chart. Atlas includes JSON/FFI transport. Resolution, chart "
            "construction and process startup are excluded. Each sample times a batch, using "
            "perf_counter_ns for Atlas and microsecond rtimer for Singular. Execution order alternates. "
            "agreement means every Atlas relation lies in Singular's closed overlap and generates "
            "Singular's elimination ideals."),
        "cases": {},
    }
    for name, a, b, boundary_a, boundary_b, closed, i, j in chart_pairs(args.pairs):
        pair = kernel_json("atlas_chart_geometry", "transition", a=chart_input(a), b=chart_input(b))
        setup = singular_setup(a, b, boundary_a, boundary_b, pair)
        samples = {"transition_fresh": [], "transition_warm": [], "closed_overlap": [], "Singular": []}
        agreement = True
        for trial in range(args.trials):
            for engine in (("Atlas", "Singular") if trial % 2 == 0 else ("Singular", "Atlas")):
                if engine == "Atlas":
                    fresh, warm, closure = time_atlas(a, b, closed, i, j, args.batch)
                    samples["transition_fresh"].append(round(fresh, 3))
                    samples["transition_warm"].append(round(warm, 3))
                    samples["closed_overlap"].append(round(closure, 3))
                else:
                    agrees, elapsed = time_singular(setup, args.batch)
                    agreement = agreement and agrees
                    samples["Singular"].append(round(elapsed, 3))
        if not agreement:
            raise AssertionError((name, "Atlas and Singular transitions differ"))
        result["cases"][name] = {
            "agreement": agreement,
            "median_us": {key: statistics.median(times) for key, times in samples.items()},
            "atlas_fresh_faster_pairs": sum(x < y for x, y in zip(samples["transition_fresh"], samples["Singular"])),
            "samples_us": samples,
        }
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
