"""Time the same GF(2) cusp certificate and GF(5) arithmetic in Atlas and Singular."""
import argparse
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine.resolve import resolve
from engine.resolution_complex import dual_complex
from engine.session import new_session

REQUEST = dict(polynomial="y^2-x^3", variables=["x","y"], characteristic=2, compute="cpu")

# The charts have no relations once the pivot ratios generate both parameters.
# Independently recover the exceptional orders in the total transform and
# test the residual component and its intersections by Jacobian ideals.
SINGULAR = '''
system("--ticks-per-sec",1000000);
ring k=2,(s,t),dp;
proc chart(poly x,poly y,int pivot,int expectedS,int expectedT,poly expectedStrict)
{
  ideal J=y^4,x*y^3,x^4*y,x^6;
  poly g=J[pivot];
  int hasS=(x==s)||(y==s);
  int hasT=(x==t)||(y==t);
  int j;
  poly r;
  for(j=1;j<=4;j++) {
    r=J[j]/g;
    if(r*g!=J[j]) { ERROR("invalid ratio"); }
    hasS=hasS||(r==s); hasT=hasT||(r==t);
  }
  if(!(hasS&&hasT)) { ERROR("incomplete chart ring"); }
  poly f=y^2-x^3;
  int a,b;
  while(f/s*s==f) { a++; f=f/s; }
  while(f/t*t==f) { b++; f=f/t; }
  if(a!=expectedS || b!=expectedT || f!=expectedStrict) { ERROR("wrong transform"); }
  ideal bad=f,diff(f,s),diff(f,t);
  if(reduce(1,std(bad))!=0) { ERROR("singular component"); }
  if(a) { bad=f,s,diff(f,t); if(reduce(1,std(bad))!=0) { ERROR("nontransverse s"); } }
  if(b) { bad=f,t,diff(f,s); if(reduce(1,std(bad))!=0) { ERROR("nontransverse t"); } }
  if(a&&b) { bad=f,s,t; if(reduce(1,std(bad))!=0) { ERROR("triple point"); } }
}
proc cusp()
{
  chart(s*t,t,1,0,2,1+s^3*t);
  chart(s*t^2,s*t^3,2,2,6,1+s);
  chart(s*t^2,s^2*t^3,3,3,6,1+s);
  chart(s,s^2*t,4,3,0,1+s*t^2);
}
ring sourceRing=2,(x,y),dp;
poly cuspInput=y^2-x^3;
setring k;
map phi=sourceRing,s*t^2,s*t^3;
proc pullback()
{
  if(phi(cuspInput)!=s^2*t^6*(1+s)) { ERROR("wrong pullback"); }
}
ring k5=5,(x,y),dp;
proc arithmetic()
{
  poly f=((340282366920938463463374607431768211456*x+y)^25)/3;
  if(f!=2*x^25+2*y^25) { ERROR("wrong prime-field result"); }
}
poly divisor=x+y;
poly dividend=divisor^7*x;
proc factorOrder()
{
  poly f=dividend;
  int i;
  while((f/divisor)*divisor==f) { i++; f=f/divisor; }
  if(i!=7) { ERROR("wrong multiplicity"); }
}
'''


def singular(trials, batch):
    source = SINGULAR + "int i,j,start;\n"
    for ring, name in (("k", "cusp"), ("k5", "arithmetic"), ("k", "pullback"), ("k5", "factorOrder")):
        source += f'''setring {ring};
{name}();
for(i=0;i<{trials};i++) {{
  start=rtimer;
  for(j=0;j<{batch};j++) {{ {name}(); }}
  print("TIME {name} "+string(rtimer-start));
}}
'''
    result = subprocess.run(["Singular","-q","--no-rc"], input=source+"quit;\n",
                            capture_output=True, text=True, check=True)
    results = {name: [] for name in ("cusp", "arithmetic", "pullback", "factorOrder")}
    for line in result.stdout.splitlines():
        if line.startswith("TIME "):
            _, name, elapsed = line.split()
            results[name].append(int(elapsed)/batch)
        elif line.strip():
            raise AssertionError(line)
    assert all(len(times)==trials for times in results.values()), result.stderr
    return results


def benchmark(trials, batch):
    record = resolve(REQUEST)
    expected = record["dual_complex"]
    assert [v["total_multiplicity"] for v in expected["vertices"]] == [2,3,6]
    assert [e["vertices"] for e in expected["cells"]] == [["E1","E3"],["E2","E3"]]
    assert [c["strict_transform"] for c in record["charts"]] == ["s^3*t+1","s+1","s+1","s*t^2+1"]
    session = new_session(None)
    list(session.run('R=ring("x","y",coeffs=GF(5))'))
    ring = session.variables["R"]
    read = session.builtins["polynomial"]
    reference = read("2*x^25+2*y^25", ring=ring)

    from engine.session_values import Resolution
    loaded = Resolution(record)
    chart = loaded.chart("C2")
    source = loaded.polynomial
    target = chart.session_attribute("ambient_total_transform")
    factor = read("x+y", ring=ring)
    dividend = read("(x+y)^7*x", ring=ring)

    def arithmetic():
        return read("(340282366920938463463374607431768211456*x+y)^25/3", ring=ring) == reference

    def replay():
        return dual_complex(record) == expected

    def construct():
        return resolve(REQUEST)["dual_complex"] == expected

    def pullback():
        return chart.pullback(source) == target

    def multiplicity():
        return dividend.multiplicity(factor) == 7

    times = {}
    for name, run in (("resolve", construct), ("replay", replay), ("arithmetic", arithmetic),
                      ("pullback", pullback), ("multiplicity", multiplicity)):
        assert run()
        times[name] = []
        for _ in range(trials):
            start = time.perf_counter_ns()
            for _ in range(batch):
                assert run()
            times[name].append((time.perf_counter_ns()-start)/1000/batch)
    return {"atlas_us":times,"singular_us":singular(trials,batch)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=7)
    parser.add_argument("--batch", type=int, default=100)
    args = parser.parse_args()
    result = benchmark(args.trials,args.batch)
    print(json.dumps(result, indent=2))
    for system, cases in result.items():
        for name, times in cases.items():
            print(system, name, round(statistics.median(times),2))
