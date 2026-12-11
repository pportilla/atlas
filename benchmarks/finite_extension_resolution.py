"""Compare certified GF(4) cusp charts and coefficient arithmetic with Singular."""

import argparse
from pathlib import Path
import statistics
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine.finite_fields import GF
from engine.resolve import resolve
from engine.resolution_complex import dual_complex
from engine.session_algebra import polynomial
from engine.session_polynomial import coordinates
from engine.session_values import Resolution

# Work entirely in the prescribed presentation. Recompute pivot ratios,
# polynomial identities and Jacobian ideals over the algebraic closure.
SINGULAR = """
system("--ticks-per-sec",1000000);
ring k=(2,a),(s,t),lp;
minpoly=a^2+a+1;
poly curve=t^2+a*s^3;
ideal centre=t^4,s*t^3,s^4*t,s^6;
proc chart(poly U,poly V,int pivot,int m,int n,poly strict)
{
    map proj=k,U,V;
    ideal generators=proj(centre);
    poly g=generators[pivot];
    int i; int hasS=(U==s)||(V==s); int hasT=(U==t)||(V==t);
    poly ratio;
    for(i=1;i<=4;i++) {
        ratio=generators[i]/g;
        if(ratio*g!=generators[i]) {ERROR("invalid standard affine");}
        hasS=hasS||(ratio==s); hasT=hasT||(ratio==t);
    }
    if(!hasS || !hasT) {ERROR("chart parameters do not generate the affine");}
    if(proj(curve)!=s^m*t^n*strict) {ERROR("incorrect transform");}
    ideal bad=strict,diff(strict,s),diff(strict,t);
    if(reduce(1,std(bad))!=0) {ERROR("singular strict transform");}
    if(m) {
        bad=strict,s,diff(strict,t);
        if(reduce(1,std(bad))!=0) {ERROR("nontransverse s");}
    }
    if(n) {
        bad=strict,t,diff(strict,s);
        if(reduce(1,std(bad))!=0) {ERROR("nontransverse t");}
    }
    if(m && n) {
        bad=strict,s,t;
        if(reduce(1,std(bad))!=0) {ERROR("triple intersection");}
    }
}
proc charts()
{
    chart(s*t,t,1,0,2,1+a*s^3*t);
    chart(s*t^2,s*t^3,2,2,6,1+a*s);
    chart(s^2*t,s^3*t^2,3,6,3,t+a);
    chart(s,s^2*t,4,3,0,s*t^2+a);
}
proc arithmetic()
{
    if((s+a*t)^128/a!=(a+1)*s^128+a*t^128) {ERROR("wrong Frobenius or inverse");}
}
poly divisor=s+a*t; poly dividend=divisor^7*s;
proc factorOrder()
{
    poly f=dividend;
    int i;
    while ((f/divisor)*divisor==f) { i++; f=f/divisor; }
    if(i!=7) {ERROR("wrong factor multiplicity");}
}
"""


def benchmark(trials, batch):
    request = dict(field_order=4, variables=["s", "t"], polynomial="t^2+a*s^3", compute="cpu")
    record = resolve(request)
    z = Resolution(record)
    assert [v["total_multiplicity"] for v in record["dual_complex"]["vertices"]] == [2, 3, 6]
    for chart, (m, n, strict) in zip(
        z.charts, [(0, 2, "1+a*s^3*t"), (2, 6, "1+a*s"), (6, 3, "t+a"), (3, 0, "s*t^2+a")], strict=True
    ):
        s, t = chart.coordinates
        reduced = polynomial(strict, ring=chart.parent)
        assert chart.pullback(z.polynomial) == s**m * t**n * reduced
        stored = polynomial(chart._record["strict_transform"], ring=chart.parent)
        assert stored == reduced or stored == GF(4).generator ** 2 * reduced

    k = GF(4)
    s, t = coordinates("s", "t", coeffs=k)
    divisor = s + k.generator * t
    dividend = divisor**7 * s
    expected = (k.generator + 1) * s**128 + k.generator * t**128
    operations = {
        "resolve": lambda: resolve(request)["charts"] == record["charts"],
        "replay": lambda: dual_complex(record) == record["dual_complex"],
        "arithmetic": lambda: polynomial("(s+a*t)^128/a", ring=s.parent) == expected,
        "multiplicity": lambda: dividend.multiplicity(divisor) == 7,
    }
    timings = {}
    for name, run in operations.items():
        assert run()
        times = []
        for _ in range(trials):
            start = time.perf_counter_ns()
            for _ in range(batch):
                assert run()
            times.append((time.perf_counter_ns() - start) / 1000 / batch)
        timings["Atlas " + name] = times

    script = SINGULAR + "int i,j,start;\n"
    for name in ("charts", "arithmetic", "factorOrder"):
        script += f"""{name}();
for(i=0;i<{trials};i++) {{
    start=rtimer;
    for(j=0;j<{batch};j++) {{ {name}(); }}
    print("TIME {name} "+string(rtimer-start));
}}
"""
    result = subprocess.run(
        ["Singular", "-q", "--no-rc"], input=script + "quit;\n", text=True, capture_output=True, check=True
    )
    for line in result.stdout.splitlines():
        if line.strip():
            assert line.startswith("TIME "), line
            _, name, elapsed = line.split()
            timings.setdefault("Singular " + name, []).append(int(elapsed) / batch)
    assert len(timings) == 7 and all(len(times) == trials for times in timings.values()), result.stderr
    return timings


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=7)
    parser.add_argument("--batch", type=int, default=30)
    args = parser.parse_args()
    for name, times in benchmark(args.trials, args.batch).items():
        print(f"{name:24s} {statistics.median(times):10.2f} µs   {', '.join(f'{t:.1f}' for t in times)}")
