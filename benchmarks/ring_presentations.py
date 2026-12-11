"""Compare uncached presentation operations on identical QQ inputs in Atlas and Singular."""
import argparse
import json
from pathlib import Path
import platform
from statistics import median
import subprocess
import sys
from time import perf_counter_ns

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from engine.kernel_json import kernel_json


# Singular computes the same mathematical predicates using its reduced bases.
# Each expected ideal has a single generator here, up to a nonzero scalar.
CASES = (
    ("standard", dict(action="standard",generators=["x^2+y","x*y"]), False,
     "ideal I=x^2+y,x*y;", "return(size(reduce(lead(std(I)),std(lead(I))))==0);"),
    ("standardize",dict(action="standardize",generators=["x^2+y","x*y"]), ["x^2+y","x*y","y^2"],
     "ideal I=x^2+y,x*y;", "return(std(I));"),
    ("homogeneous", dict(action="homogeneous",generators=["x+y^2","y^2"],grading=["1","1"]), True,
     "ideal I=x+y^2,y^2;", "return(homog(std(I)));"),
    ("map kernel",dict(action="kernel",images=["x","x^2"],source_variables=["x","y"]), ["x^2-y"],
     "map phi=R,x,x^2; ideal Z=0;", "return(preimage(R,phi,Z));"),
    ("two primes",dict(action="contains",primes=[["x"],["y"]],generators=["x","y"],polynomial="1"), True,
     "ideal I=x,y; ideal P=std(ideal(x)); ideal Q=std(ideal(y));",
     "ideal ann=quotient(I,ideal(1)); return(size(reduce(ann,P))>0 && size(reduce(ann,Q))>0);"),
    ("invert x",dict(kind="invert",element="x",action="contract",relations=["x*y"],generators=[]), ["y"],
     "ideal I=x*y;", "return(sat(I,ideal(x))[1]);"),
    ("total fractions",dict(kind="total",relations=["x*y"],action="fraction",left=["x+y","1"]), True,
     "ideal I=x*y;", "return(size(reduce(quotient(I,ideal(x+y)),std(I)))==0);"),
)


def run(trials, repeat):
    comparison = {}
    for name, params, expected, setup, body in CASES:
        operation = "ring-presentation" if name in ("standard","standardize","homogeneous","map kernel") else "localization"
        params = dict(dict(relations=[],variables=["x","y"],order="grevlex",coefficient_field={"kind":"rational"}),**params)
        def atlas():
            result = kernel_json("atlas_prime_resolution", operation, **params)
            return result["unit"] if name == "total fractions" else result
        observed = atlas()
        target = ",".join(expected) if isinstance(expected,list) else str(int(expected))
        if isinstance(expected,list):
            actual = ",".join(observed) or "0"
            agreement = (f"ideal aim={target}; ideal atlasRows={actual}; ideal singularRows=calculate();"
                         "int ok=(size(reduce(atlasRows,std(aim)))==0 && size(reduce(aim,std(atlasRows)))==0"
                         " && size(reduce(singularRows,std(aim)))==0 && size(reduce(aim,std(singularRows)))==0);")
        else:
            assert observed is expected, (name,observed)
            agreement = f"int ok=(calculate()=={target});"
        script = ('LIB "elim.lib"; ring R=0,(x,y),dp; '+setup+"\nproc calculate(){"+body+"}\n"+agreement+
                  '\nprint("AGREEMENT "+string(ok));\nint t,j,i;\n'+
                  f'for(i=0;i<{trials};i++){{t=rtimer; for(j=0;j<{repeat};j++){{def v=calculate();kill v;}}'
                  'print("TIME "+string(rtimer-t));}\nquit;')
        proc = subprocess.run(["Singular","-q","--no-rc","--ticks-per-sec=1000000"],input=script,
                              capture_output=True,text=True,check=True)
        if "AGREEMENT 1" not in proc.stdout or "?" in proc.stdout or proc.stderr:
            raise RuntimeError(f"{name}: {proc.stdout}{proc.stderr}")
        singular = [int(l.split()[1])/repeat for l in proc.stdout.splitlines() if l.startswith("TIME ")]
        atlas_times = []
        for _ in range(trials):
            start = perf_counter_ns()
            for _ in range(repeat):
                atlas()
            atlas_times.append((perf_counter_ns()-start)/repeat/1000)
        comparison[name] = dict(atlas_us=round(median(atlas_times),2),singular_us=round(median(singular),2))
    return dict(trials=trials,operations_per_trial=repeat,system=platform.machine(),
                singular=subprocess.check_output(["Singular","--version"],text=True).splitlines()[0],
                conditions="Median warm microseconds per operation. Inputs are expanded. Atlas includes JSON transport and parsing. Singular uses declared polynomials. Both exclude startup and result-property caches.",
                results=comparison)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials",type=int,default=5)
    parser.add_argument("--repeat",type=int,default=40)
    args = parser.parse_args()
    print(json.dumps(run(args.trials,args.repeat),indent=2))
