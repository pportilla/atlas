"""Time the singular curves through a double point in Atlas and Singular over QQ."""
import argparse
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine import centres, native_polynomial as np
from engine.affine_kernel import chart_data
from tests.test_near_locus import FAR_LINE, SYMBOLS, poly
from tests.test_newton_atlas_lane import DOUBLE_CURVES


def cases():
    x, y, z = SYMBOLS
    yield "crossing", poly(f"((x+y*z)^2+(y^2-z^2)^2)*{FAR_LINE}"), (x, y, z), ("x", "y")
    base = np.symbols("X Y Z")
    _, strict = chart_data(SYMBOLS, (x*y**3, y, z*y**3), (y,), poly(DOUBLE_CURVES, base), base)
    yield "Newton chart", strict, (x-8, y, z+3), ("x", "z")


def singular(equation, point, axes, expected):
    def ideal(rows):
        return "ideal(" + ",".join(map(str, rows)) + ")"

    # Use the same two projections, keeping all the Jacobian equations.
    # Compare ideals by both inclusions outside the timed section.
    a, b = axes
    program = f'''
LIB "primdec.lib";
ring r=0,(x,y,z),dp;
short=0;
poly f={equation};
ideal point=std({ideal(point)});
int i,j,k,h,matched;
ideal G,P;
list L,curves;
int start=rtimer;
ideal J=f,jacob(f);
ideal A=factorize(resultant(f,diff(f,{a}),{a}),1);
ideal B=factorize(resultant(f,diff(f,{b}),{b}),1);
for(i=1;i<=size(A);i++){{if(reduce(A[i],point)==0){{
  for(j=1;j<=size(B);j++){{if(reduce(B[j],point)==0){{
    G=std(J+ideal(A[i],B[j]));
    if(dim(G)==1){{
      L=minAssGTZ(G,1);
      for(k=1;k<=size(L);k++){{
        P=std(L[k]);
        if(dim(P)==1 && size(reduce(P,point))==0){{curves[size(curves)+1]=P;}}
      }}
    }}
  }}}}
}}}}
print("elapsed "+string(rtimer-start));
list answer={",".join("std("+ideal(p)+")" for p in expected)};
intvec seen;
for(k=1;k<=size(curves);k++){{
  matched=0;
  for(h=1;h<=size(answer);h++){{
    if(size(reduce(curves[k],answer[h]))==0 && size(reduce(answer[h],curves[k]))==0){{
      matched=1;
      seen[h]=1;
    }}
  }}
  if(!matched){{print("unexpected curve");}}
}}
for(h=1;h<=size(answer);h++){{if(!seen[h]){{print("missing curve");}}}}
quit;
'''
    answer = subprocess.run(["Singular", "-q", "--ticks-per-sec=1000"], text=True, input=program,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=True, timeout=90)
    lines = answer.stdout.splitlines()
    if len(lines) != 1 or not lines[0].startswith("elapsed "):
        raise ValueError(answer.stdout)
    return int(lines[0].split()[1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=3)
    args = parser.parse_args()
    for name, f, point, axes in cases():
        atlas_ms, singular_ms = [], []
        for _ in range(args.trials):
            start = perf_counter()
            value, _, locus = centres.maximum(SYMBOLS, (), 3, (f,), [], [point], {}, [], order_only=True)
            atlas_ms.append(round(1000 * (perf_counter() - start), 2))
            if value != (2,) or len(locus.components or ()) != 2:
                raise ValueError(f"{name} must have two singular curves through the point")
            singular_ms.append(singular(f, point, axes, locus.components))
        print(name, "Atlas ms", atlas_ms, "Singular ms", singular_ms,
              "medians", median(atlas_ms), median(singular_ms), flush=True)


if __name__ == "__main__":
    main()
