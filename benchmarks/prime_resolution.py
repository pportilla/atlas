"""Repeat the prime-field chart checks in Atlas and Singular on the same inputs."""

import argparse
from pathlib import Path
import statistics
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine.resolve import resolve
from engine.resolution_complex import dual_complex
from engine.session_values import Resolution
from engine.session_algebra import polynomial

SINGULAR = """
LIB "elim.lib";
system("--ticks-per-sec",1000000);
ring k2=2,(x,y,z),lp;
proc smoothStratum(ideal equations,int codim)
{
  ideal bad=equations+minor(jacob(equations),codim);
  if(reduce(1,std(bad))!=0){ERROR("singular stratum");}
}
proc quadricChart(poly f,poly e,poly strict)
{
  if(f!=e^2*strict){ERROR("wrong total transform");}
  smoothStratum(ideal(strict),1);
  smoothStratum(ideal(strict,e),2);
}
proc quadric()
{
  poly f=x*y+z^2;
  ideal sing=std(ideal(f)+ideal(jacob(f)));
  if(reduce(x,sing)!=0 || reduce(y,sing)!=0 || reduce(z^2,sing)!=0){ERROR("wrong centre");}
  quadricChart(x*(x*y)+(x*z)^2,x,y+z^2);
  quadricChart((x*y)*y+(y*z)^2,y,x+z^2);
  quadricChart((x*z)*(y*z)+z^2,z,x*y+1);
}
proc smoothExample()
{
  smoothStratum(ideal(x+y^128),1);
}
ring k5=5,(x,y,z,t),lp;
proc graphChart(poly graph,poly e)
{
  ideal B=sat(ideal(graph),ideal(e))[1];
  if(reduce(x*(z-y^2)+t*e^2,std(B))!=0){ERROR("wrong graph pullback");}
  smoothStratum(B,1);
  smoothStratum(B+ideal(e),2);
  smoothStratum(B+ideal(t),2);
  smoothStratum(B+ideal(e,t),3);
}
proc curveCentre()
{
  poly f=x*(z-y^2);
  ideal centre=x,y^2-z;
  ideal sing=f,diff(f,x),diff(f,y),diff(f,z);
  if(size(reduce(centre,std(sing))) || size(reduce(sing,std(centre)))){ERROR("wrong singular locus");}
  graphChart(x-t*(y^2-z),y^2-z);
  graphChart(y^2-z-t*x,x);
}
ideal chartBasis=std(ideal(x*t-y^2+z));
proc residue()
{
  if(reduce(x*t+y^2,chartBasis)!=2*y^2-z){ERROR("wrong chart normal form");}
}
"""


def singular(trials, batch, warmup):
    cases = (
        ("smooth", "k2", "smoothExample"),
        ("quadric", "k2", "quadric"),
        ("curve_centre", "k5", "curveCentre"),
        ("residue", "k5", "residue"),
    )
    script = SINGULAR + "int i,j,start;\n"
    for label, ring, proc in cases:
        script += f"""setring {ring};
{proc}();
start=rtimer; while(rtimer-start < {int(warmup * 1000000)}) {{ {proc}(); }}
for(i=0;i<{trials};i++) {{
  start=rtimer;
  for(j=0;j<{batch};j++) {{ {proc}(); }}
  print("TIME {label} "+string(rtimer-start));
}}
"""
    result = subprocess.run(
        ["Singular", "-q", "--no-rc"], input=script + "quit;\n", capture_output=True, text=True, check=True
    )
    times = {key: [] for key, _, _ in cases}
    for line in result.stdout.splitlines():
        if line.startswith("TIME "):
            _, label, elapsed = line.split()
            times[label].append(int(elapsed) / batch)
        elif line.strip():
            raise AssertionError(line)
    assert all(len(v) == trials for v in times.values()), result.stderr
    return times


def benchmark(trials, batch, warmup=0):
    inputs = {"smooth": (2, "x+y^128", 1), "quadric": (2, "x*y+z^2", 3), "curve_centre": (5, "x*(z-y^2)", 2)}
    operations = {}
    for key, (p, f, count) in inputs.items():
        req = dict(characteristic=p, variables=["x", "y", "z"], polynomial=f, compute="cpu")
        record = resolve(req)
        assert record["status"] == "resolved" and len(record["charts"]) == count
        if key == "quadric":
            assert record["dual_complex"]["vertices"] == [{"id": "E1", "total_multiplicity": 2}]
        if key == "curve_centre":
            assert set(record["certificate"]["centre"]) == {"x", "y^2+4*z"}
            assert all(c["local_exceptional"][0]["total_multiplicity"] == 2 for c in record["charts"])
            chart = Resolution(record).charts[1]
        operations[key + "_solve"] = lambda req=req, r=record: resolve(req)["charts"] == r["charts"]
        operations[key + "_replay"] = lambda r=record: dual_complex(r) == r["dual_complex"]
    target = polynomial("2*y^2-z", ring=chart.parent)
    operations["residue"] = lambda: polynomial("x*ratio0+y^2", ring=chart.parent) == target
    times = {}
    for key, operation in operations.items():
        assert operation()
        until = time.perf_counter() + warmup
        while time.perf_counter() < until:
            assert operation()
        times[key] = []
        for _ in range(trials):
            start = time.perf_counter_ns()
            for _ in range(batch):
                assert operation()
            times[key].append((time.perf_counter_ns() - start) / 1000 / batch)
    return times, singular(trials, batch, warmup)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=7)
    parser.add_argument("--batch", type=int, default=50)
    parser.add_argument("--warmup", type=float, default=1.0, help="untimed seconds per operation in each system")
    args = parser.parse_args()
    for system, cases in zip(("Atlas", "Singular"), benchmark(args.trials, args.batch, args.warmup)):
        for name, times in cases.items():
            print(system, name, f"median {statistics.median(times):.2f} µs", [round(v, 2) for v in times])
