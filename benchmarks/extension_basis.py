"""Time reduced finite-field bases on identical pre-parsed ideals and check every monic row with Singular."""
import argparse
import json
from pathlib import Path
import random
import statistics
import subprocess

ROOT = Path(__file__).resolve().parents[1]
GF4 = (2, [1, 1, 1])


def cases():
    yield "source", GF4, list("xyz"), ["z", "x*y*(y-a)"]
    yield "open chart", GF4, list("uxyz"), ["z", "x*(y-a)", "u*(y-a)-1"]
    yield "cone", GF4, list("xyzw"), ["x*z-a*y^2", "x*w-a*y*z", "y*w-z^2"]
    yield "mixed quadrics", GF4, list("xyz"), ["x*y+a*z+1", "y*z+a*x+1", "z*x+a*y+1"]
    yield "odd characteristic", (3, [2, 2, 1]), list("xyz"), ["x^2-a*y", "x*y-z", "z^2-a*x-1"]
    yield "degree four", (2, [1, 1, 0, 0, 1]), list("xyz"), ["x*y+a*z+1", "y*z+a*x+1", "z*x+a*y+1"]
    yield "GF(25) quadrics", (5, [2, 4, 1]), list("xyz"), ["x^2-a*y", "x*y-z", "z^2-a*x-1"]
    yield "GF(256) quadrics", (2, [1, 0, 1, 1, 1, 0, 0, 0, 1]), list("xyz"), [
        "x*y+a^51*z+1", "y*z+a^17*x+1", "z*x+a^3*y+1",
    ]
    for n in (4, 5, 6):
        variables = list("xyzwtv"[:n])
        scaled = ["(a*x)", *variables[1:]]
        generators = ["+".join("*".join(scaled[(i + j) % n] for j in range(degree)) for i in range(n))
                      for degree in range(1, n)]
        yield f"cyclic {n}", GF4, variables, generators + ["*".join(scaled) + "-1"]
    yield "quadratic chain", GF4, list("xyzw"), [
        "x^2-a*y", "y^2-a*z", "z^2-a*w", "w^2-a*x-1",
    ]
    rng = random.Random(971)
    variables = [f"x{i}" for i in range(16)]
    coefficients = ["0", "1", "a", "(a+1)"]
    linear = ["+".join(f"{rng.choice(coefficients)}*{x}" for x in variables) + "+a" for _ in variables]
    yield "dense linear", GF4, variables, linear
    for n in (8, 16):
        variables = [f"x{i}" for i in range(n)]
        yield f"triangular {n}", (7, None), variables, ["+".join(variables[i:]) for i in range(n)]


def atlas_run(case, trials, batch, warmup, binary, timeout=None, *, order="lex"):
    _, (p, modulus), variables, generators = case
    request = dict(order=p ** (len(modulus) - 1) if modulus else p, modulus=modulus,
                   variables=variables, generators=generators, trials=trials, batch=batch, warmup=warmup,
                   monomial_order=order)
    run = subprocess.run([binary], input=json.dumps(request), timeout=timeout,
                         check=True, text=True, capture_output=True)
    return json.loads(run.stdout)


def singular_run(case, expected, trials, batch, warmup, galois=False, timeout=None, algorithm="std", *, order="lex"):
    name, (p, modulus), variables, generators = case
    coords = ",".join(variables)
    ordering = {"lex": "lp", "grevlex": "dp"}[order]
    setup = f"ring R={p},({coords}),{ordering};"
    if modulus:
        m = "+".join(f"{c}*a^{i}" for i, c in enumerate(modulus) if c)
        if galois:
            setup = f"ring R=({p}^{len(modulus)-1},a),({coords}),{ordering};"
        else:
            setup = f"ring R=({p},a),({coords}),{ordering}; minpoly={m};"
        setup += f'\nif(({m})!=0) {{ERROR("field presentation differs");}}'
    verify = ""
    if expected is not None:
        verify = f"""
ideal E={','.join(expected) or '0'};
if(size(G)!=size(E)) {{ERROR("wrong number of basis elements");}}
for(i=1;i<=size(G);i++) {{
    found=0;
    for(j=1;j<=size(E);j++) {{if(G[i]/leadcoef(G[i])==E[j]){{found++;}}}}
    if(found!=1) {{ERROR("different reduced basis");}}
}}
"""
    script = f"""
system("--ticks-per-sec",1000000);
{setup}
option(redSB);
ideal I={','.join(generators)};
int first=rtimer;
ideal G={algorithm}(I);
first=rtimer-first;
int i,j,found,benchTimer;
{verify}
if({trials}==0) {{print("TIME "+string(first));}}
benchTimer=rtimer;
while(rtimer-benchTimer<{int(warmup * 1000000)}) {{G={algorithm}(I);}}
for(i=0;i<{trials};i++) {{
    benchTimer=rtimer;
    for(j=0;j<{batch};j++) {{G={algorithm}(I);}}
    print("TIME "+string(rtimer-benchTimer));
}}
quit;
"""
    run = subprocess.run(["Singular", "-q", "--no-rc"], input=script, text=True,
                         capture_output=True, check=True, timeout=timeout)
    lines = run.stdout.splitlines()
    if len(lines) != max(1, trials) or any(not line.startswith("TIME ") for line in lines):
        raise RuntimeError(f"{name}: {run.stdout}{run.stderr}")
    return [int(line.split()[1]) / (batch if trials else 1) for line in lines]


ATLAS = ROOT / "native/build/bench_extension_basis"


def benchmark(case, trials, batch, warmup=0.25, *, order="lex"):
    atlas = atlas_run(case, trials, batch, warmup, ATLAS, order=order)
    algebraic = singular_run(case, atlas["basis"], trials, batch, warmup, order=order)
    galois = (singular_run(case, atlas["basis"], trials, batch, warmup, galois=True, order=order)
              if case[1][1] else algebraic)
    return atlas["microseconds"] if trials else [atlas["first_us"]], algebraic, galois


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=7)
    parser.add_argument("--batch", type=int, default=100)
    parser.add_argument("--warmup", type=float, default=0.25, help="untimed seconds per implementation and case")
    parser.add_argument("--first-call", action="store_true", help="time the first basis in a fresh process per trial")
    parser.add_argument("--order", choices=("lex", "grevlex"), default="lex")
    parser.add_argument("--case", action="append", choices=[case[0] for case in cases()], help="repeat to select cases")
    args = parser.parse_args()
    if args.warmup < 0:
        parser.error("Use a nonnegative warmup.")
    if min(args.trials, args.batch) < 1:
        parser.error("Use positive trial and batch counts.")
    for case in cases():
        if args.case and case[0] not in args.case:
            continue
        if args.first_call:
            runs = [benchmark(case, 0, 1, 0, order=args.order) for _ in range(args.trials)]
            a, s, g = ([trial[0] for trial in system] for system in zip(*runs))
        else:
            a, s, g = benchmark(case, args.trials, args.batch, args.warmup, order=args.order)
        print(f"{case[0]:20} Atlas {statistics.median(a):9.2f} µs   "
              f"Singular alg {statistics.median(s):9.2f} µs   GF {statistics.median(g):9.2f} µs", flush=True)
