"""Time saturations over a number field from Newton repair charts in Atlas and Singular.

The cases are recorded calls of the resolution of x^3+(y^3-z^5)^4 (intrinsic):
graph ideals over K=QQ(w), w^2-w+1=0, saturated by their denominator. Atlas
returns the reduced lexicographic basis over K. Singular computes sat() over
the same field (minpoly) in lp, the same lexicographic basis, and in dp, the
cheaper grevlex basis of the same ideal. Singular checks equality of all
three ideals outside its timer.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import perf_counter_ns

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from engine.kernel_json import kernel_json

RELATION = "1 0 0 0 2;-1 0 0 0 1;1 0 0 0 0"
GRAPH = ("-7/16 16 0 0 0;1 15 1 0 0;-7/32 15 0 1 0;-5/2 15 0 0 0;-15/4 14 0 1 0;-3 14 0 0 0;"
         "-15/8 13 0 2 0;-15/2 13 0 1 0;-5/16 12 0 3 0;-15/2 12 0 2 0;-15/4 11 0 3 0;-15/16 10 0 4 0;"
         "-3/32 9 0 5 0;91/4 9 0 0 0;-78 8 0 0 0;-78 7 0 1 0;-36 7 0 0 0;-39/2 6 0 2 0;-72 6 0 1 0;"
         "-54 5 0 2 0;-18 4 0 3 0;-9/4 3 0 4 0;-1152 1 0 0 0;-1728 0 1 0 0;-576 0 0 1 0")
DENOMINATOR = "1 15 0 0 0;-1728 0 0 0 0"
CASES = (
    ("repair_sheet_a", "1 5 0 0 0;4 4 0 0 0;4 3 0 1 0;1 2 0 2 0;-16 2 0 0 1;-8 1 0 1 1;16 0 0 0 1;-16 0 0 0 0"),
    ("repair_sheet_b", "1 5 0 0 0;4 4 0 0 0;4 3 0 1 0;1 2 0 2 0;16 2 0 0 1;-16 2 0 0 0;8 1 0 1 1;-8 1 0 1 0;"
                       "-16 0 0 0 1"),
    ("repair_sheet_c", "1 5 0 0 0;4 4 0 0 0;4 3 0 1 0;1 2 0 2 0;16 2 0 0 0;8 1 0 1 0;16 0 0 0 0"),
)
NAMES = ("x0", "x1", "x2", "w")


def singular_text(row):
    """A sparse row 'c e0 e1 e2 e_w;...' as a Singular polynomial."""
    terms = []
    for term in row.split(";"):
        c, *powers = term.split()
        monomial = "*".join(f"{n}^{e}" for n, e in zip(NAMES, powers) if e != "0")
        terms.append(f"({c})" + (f"*{monomial}" if monomial else ""))
    return "+".join(terms)


def singular_program(ideal, by, atlas, loops):
    rows = ",".join(map(singular_text, ideal))
    result = ",".join(map(singular_text, atlas))
    return f'''LIB "elim.lib";
proc saturated(ideal I, ideal J){{def A=sat(I,J); if(typeof(A)=="list"){{return(A[1]);}} return(A);}}
ring L=(0,w),(x0,x1,x2),lp; minpoly=w^2-w+1;
ideal I={rows}; ideal J={singular_text(by)}; ideal W=std(ideal({result}));
ideal S; int i,start;
system("--ticks-per-sec",1000000);
start=rtimer; for(i=0;i<{loops};i++){{S=std(saturated(I,J));}} int lex=rtimer-start;
int ok=size(reduce(S,W))==0 && size(reduce(W,S))==0;
ring G=(0,w),(x0,x1,x2),dp; minpoly=w^2-w+1;
ideal I=imap(L,I); ideal J=imap(L,J); ideal W=std(imap(L,W)); ideal S;
start=rtimer; for(i=0;i<{loops};i++){{S=std(saturated(I,J));}} int grevlex=rtimer-start;
ok=ok && size(reduce(S,W))==0 && size(reduce(W,S))==0;
print("RESULT "+string(lex)+" "+string(grevlex)+" "+string(ok));
quit;'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--loops", type=int, default=5)
    parser.add_argument("--skip-singular", action="store_true", help="time Atlas alone")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.trials, args.loops) < 1:
        parser.error("--trials and --loops must be positive")
    cases = {}
    for name, factor in CASES:
        ideal = [GRAPH, factor]
        def atlas_trial():
            start = perf_counter_ns()
            for _ in range(args.loops):
                rows = kernel_json("atlas_graph_wide", "saturate", width=3, relation=RELATION,
                                   ideal=ideal, by=DENOMINATOR)
            return (perf_counter_ns() - start) / 1000 / args.loops, rows
        def singular_trial(rows):
            out = subprocess.run(["Singular", "-q", "--no-rc"], input=singular_program(ideal, DENOMINATOR, rows, args.loops),
                                 text=True, capture_output=True, check=True, timeout=600).stdout.split()
            if len(out) != 4 or out[0] != "RESULT" or out[3] != "1":
                raise ValueError(f"Singular disagrees with Atlas on {name}: {out}")
            return int(out[1]) / args.loops, int(out[2]) / args.loops
        atlas, lex, grevlex, answer = [], [], [], None
        for trial in range(args.trials):
            elapsed, rows = atlas_trial()
            if answer is not None and rows != answer:
                raise ValueError(f"Atlas answers differ between trials on {name}.")
            answer = rows
            atlas.append(elapsed)
            if not args.skip_singular:
                a, b = singular_trial(rows)
                lex.append(a)
                grevlex.append(b)
        cases[name] = {"ideal": ideal, "by": DENOMINATOR, "relation": RELATION, "atlas_rows": answer,
                       "atlas_us": atlas, "singular_lp_us": lex or None, "singular_dp_us": grevlex or None,
                       "median_us": {"atlas": median(atlas), "singular_lp": median(lex) if lex else None,
                                     "singular_dp": median(grevlex) if grevlex else None}}
    library = ROOT / "native" / "build" / "libgroebner.so"
    result = {"conditions": "K=QQ(w), w^2-w+1=0, coordinates x0>x1>x2. Atlas times the native JSON call "
                            "atlas_graph_wide saturate including transport and returns the reduced lex basis "
                            "over K. Singular times std(sat(I,J)) with minpoly after parsing, in lp and dp, and "
                            "compares both ideals with the Atlas rows outside its timer. Alternating trials "
                            "in one process each; timers exclude process startup.",
              "trials": args.trials, "loops_per_trial": args.loops,
              "cpu_affinity": sorted(os.sched_getaffinity(0)),
              "library_sha256": hashlib.sha256(library.read_bytes()).hexdigest(),
              "singular_version": None if args.skip_singular else
              subprocess.check_output(["Singular", "--version"], text=True).splitlines()[0],
              "cases": cases}
    text = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.write_text(text)
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
