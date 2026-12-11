"""Time global ideal resolution and independent chart verification over GF(4) and QQ."""

import argparse
from pathlib import Path
import statistics
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine.prime_resolution import verify_resolution
from engine.resolve import resolve

GENERATORS = ["x*z-coeff*y^2", "x*w-coeff*y*z", "y*w-z^2"]

# In each affine the two displayed equations give an independent description
# of the transformed cone. Check equality in both directions and the whole
# Jacobian locus, including its intersection with the exceptional hyperplane.
SINGULAR = """
LIB "elim.lib";
system("--ticks-per-sec",1000000);
FIELD_SETUP
ideal I=x*z-coeff*y^2,x*w-coeff*y*z,y*w-z^2;
list pivots=x,y,z,w;
list expected=ideal(z-coeff*y^2,w-coeff^2*y^3),ideal(x*z-coeff,w-z^2),ideal(x-coeff*y^2,y*w-1),ideal(x-coeff*z^3,y-z^2);
proc sameIdeal(ideal G,ideal H) {
    if(size(reduce(G,std(H))) || size(reduce(H,std(G)))) { ERROR("ideals differ"); }
}
proc verifyCharts() {
    ideal singularLocus=I+minor(jacob(I),2);
    if(dim(std(I))!=2 || dim(std(singularLocus))!=0) { ERROR("incorrect dimension or singular locus"); }
    ideal G,B,frame;
    int i,j;
    for(i=1;i<=4;i++) {
        frame=maxideal(1);
        for(j=1;j<=4;j++){if(j!=i){frame[j]=frame[j]*pivots[i];}}
        map projection=k,frame;
        G=sat(projection(I),ideal(pivots[i]));
        sameIdeal(G,expected[i]);
        B=expected[i];
        if(reduce(1,std(B+minor(jacob(B),2)))!=0){ERROR("singular strict transform");}
        B=B+pivots[i];
        if(reduce(1,std(B+minor(jacob(B),3)))!=0){ERROR("nontransverse strict transform");}
        kill projection;
    }
}
"""


def benchmark(trials, batch, rational=False, warmup=0):
    if rational:
        coefficient = "(2/3)"
        setup = "ring k=0,(x,y,z,w),lp; number coeff=2/3;"
    else:
        coefficient = "a"
        setup = "ring k=(2,a),(x,y,z,w),lp; minpoly=a^2+a+1; number coeff=a;"
    request = dict(
        variables=list("xyzw"),
        compute="cpu",
        generators=[g.replace("coeff", coefficient) for g in GENERATORS],
    )
    if not rational:
        request["field_order"] = 4
    program = SINGULAR.replace("FIELD_SETUP", setup)
    record = resolve(request)
    assert record["codimension"] == 2 and len(record["charts"]) == 4
    script = program + "verifyCharts();\n"
    for i, chart in enumerate(record["charts"], 1):
        script += f"sameIdeal(ideal({','.join(chart['strict_ideal'])}),expected[{i}]);\n"
        pivot = "xyzw"[i - 1]
        for name in "xyzw":
            expected = name if name == pivot else f"{name}*{pivot}"
            script += f'if(({chart["map"][name]})!={expected}){{ERROR("incorrect projection");}}\n'
    script += f"""
int i,j,start;
start=rtimer;
while(rtimer-start<{int(1_000_000*warmup)}) {{verifyCharts();}}
for(i=0;i<{trials};i++) {{
    start=rtimer;
    for(j=0;j<{batch};j++) {{verifyCharts();}}
    print("TIME "+string(rtimer-start));
}}
quit;
"""
    result = subprocess.run(
        ["Singular", "-q", "--no-rc"], input=script, text=True, capture_output=True, check=True
    )
    lines = result.stdout.splitlines()
    assert len(lines) == trials and all(line.startswith("TIME ") for line in lines), (
        result.stdout + result.stderr
    )
    timings = {"Singular chart checks": [int(line.split()[1]) / batch for line in lines]}
    for name, run in (
        ("Atlas construct", lambda: resolve(request)["charts"] == record["charts"]),
        ("Atlas replay", lambda: verify_resolution(record)["chart_count"] == 4),
    ):
        assert run()
        until = time.perf_counter() + warmup
        while time.perf_counter() < until:
            assert run()
        times = []
        for _ in range(trials):
            start = time.perf_counter_ns()
            for _ in range(batch):
                assert run()
            times.append((time.perf_counter_ns() - start) / 1000 / batch)
        timings[name] = times
    return timings


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=7)
    parser.add_argument("--batch", type=int, default=20)
    parser.add_argument("--warmup", type=float, default=1.0, help="untimed seconds per operation")
    args = parser.parse_args()
    for rational in (False, True):
        print("QQ" if rational else "GF(4)")
        for name, times in benchmark(args.trials, args.batch, rational, args.warmup).items():
            print(f"{name}: {statistics.median(times):.1f} µs   {', '.join(f'{v:.1f}' for v in times)}")
