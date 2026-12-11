"""Compare neighborhood chart verification and local fraction tests over QQ and GF(4)."""

import argparse
from pathlib import Path
import statistics
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine.finite_fields import GF
from engine.prime_resolution import verify_resolution
from engine.resolve import resolve
from engine.session_algebra import ideal
from engine.session_localization import localized_ring
from engine.session_polynomial import coordinates, QQ


def benchmark(finite, trials, batch, singular_galois=False):
    field = GF(4) if finite else QQ
    c = "a" if finite else "1"
    request = dict(
        variables=list("xyz"),
        generators=["z", f"x*y*(y-{c})"],
        prime=list("xyz"),
        compute="cpu",
        **({"field_order": 4} if finite else {}),
    )
    rec = resolve(request)
    assert rec["scope"] == "at_prime" and len(rec["charts"]) == 3
    direct = dict(request, local_ideal={"denominators": [f"y-{c}", "1"]})
    fractional = resolve(direct)
    assert fractional["charts"] == rec["charts"] and fractional["certificate"]["centre"] == rec["certificate"]["centre"]
    setup = (
        "ring A=(2,a),(localInv,x,y,z),lp; minpoly=a^2+a+1;" if finite else "ring A=0,(localInv,x,y,z),lp;"
    )
    if finite and singular_galois:
        setup = 'ring A=(2^2,a),(localInv,x,y,z),lp; if(a^2+a+1!=0){ERROR("wrong GF(4) presentation");}'
    script = (
        'LIB "elim.lib"; system("--ticks-per-sec",1000000);\n'
        + setup
        + f"""
number c={c};
ideal I=z,x*y*(y-c);
ideal P=x,y,z;
list pivots=x,y,z;
list opens=1,y-c,1;
list expected=ideal(localInv-1,z,y*(x*y-c)),ideal(localInv*(y-c)-1,z,x),ideal(1);
proc sameIdeal(ideal G,ideal H) {{
    if(size(reduce(G,std(H))) || size(reduce(H,std(G)))) {{ ERROR("different ideals"); }}
}}
proc charts() {{
    int i,j;
    ideal frame,J,H;
    poly v,s;
    for(i=1;i<=3;i++) {{
        v=pivots[i]; s=opens[i];
        if(reduce(s,std(P))==0) {{ERROR("invalid neighborhood");}}
        frame=localInv,x,y,z;
        for(j=1;j<=3;j++) {{if(i!=j){{frame[j+1]=frame[j+1]*v;}}}}
        map pull=A,frame;
        J=sat(pull(I)+ideal(localInv*pull(s)-1),ideal(v));
        sameIdeal(J,expected[i]);
        if(reduce(1,std(J+minor(jacob(J),3)))!=0) {{ERROR("singular strict transform");}}
        H=J+v;
        if(reduce(1,std(H+minor(jacob(H),4)))!=0) {{ERROR("nontransverse boundary");}}
        kill pull;
    }}
}}
proc fraction() {{
    // x vanishes in (K[x,y,z]/xy) at (x); y is a unit.
    ideal colon=quotient(ideal(x*y),ideal(x));
    if(size(reduce(colon,std(ideal(x))))==0 || reduce(y,std(ideal(x)))==0) {{ERROR("local fraction");}}
}}
proc localIdeal() {{
    // At P both denominators of z/(y-c), xy(y-c)/1 are units.
    if(reduce(y-c,std(P))==0 || reduce(1,std(P))==0) {{ERROR("invalid local generator");}}
    charts();
}}
charts(); fraction(); localIdeal();
"""
    )
    for i, chart in enumerate(rec["charts"], 1):
        eq = ",".join(chart["strict_ideal"]) or "0"
        extra = "" if "localInv" in chart["coordinates"] else "+ideal(localInv-1)"
        script += f"sameIdeal(ideal({eq}){extra},expected[{i}]);\n"
        script += f'if(({chart["source_open"]})!=opens[{i}]){{ERROR("different open");}}\n'
        for axis in "xyz":
            image = axis if axis == "xyz"[i - 1] else f"{axis}*{'xyz'[i - 1]}"
            script += f'if(({chart["map"][axis]})!={image}){{ERROR("different projection");}}\n'
    script += "int i,j,start;\n"
    for op in ("charts", "fraction", "localIdeal"):
        script += f'for(i=0;i<{trials};i++){{start=rtimer; for(j=0;j<{batch};j++){{{op}();}} print("{op} "+string(rtimer-start));}}\n'
    result = subprocess.run(
        ["Singular", "-q", "--no-rc"], input=script + "quit;\n", text=True, capture_output=True, check=True
    )
    lines = result.stdout.splitlines()
    assert len(lines) == 3 * trials, result.stdout + result.stderr
    timings = {}
    for op in ("charts", "fraction", "localIdeal"):
        timings["Singular " + op] = [
            int(line.split()[1]) / batch for line in lines if line.startswith(op + " ")
        ]
        assert len(timings["Singular " + op]) == trials
    x, y, z = coordinates("x", "y", "z", coeffs=field)
    stalk = localized_ring(ideal(x), modulo=ideal(x * y))

    def fraction():
        return not stalk.fraction(x, y) and stalk.fraction(y).unit

    for name, run in (
        ("Atlas construct", lambda: resolve(request)["charts"] == rec["charts"]),
        ("Atlas replay", lambda: verify_resolution(rec)["chart_count"] == 3),
        ("Atlas fraction", fraction),
        ("Atlas local ideal construct", lambda: resolve(direct)["charts"] == rec["charts"]),
        ("Atlas local ideal replay", lambda: verify_resolution(fractional)["chart_count"] == 3),
    ):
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
    parser.add_argument("--batch", type=int, default=30)
    parser.add_argument("--singular-galois", action="store_true", help="use Singular’s built-in GF(4)")
    args = parser.parse_args()
    for finite in (False, True):
        print("GF(4)" if finite else "QQ")
        for op, times in benchmark(finite, args.trials, args.batch, args.singular_galois).items():
            print(f"{op}: {statistics.median(times):.1f} µs   {', '.join(f'{v:.1f}' for v in times)}")
