"""Time Atlas on geometrically irreducible covers of plane curves."""
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks.absolute_sections import Example, prepare
from engine.kernel import plane_components


CASES = (
    Example("monic", "xyz", ("x*y-1", "z^5+x-2+z^7*(x*y-1)"), 1),
    Example("reciprocal", "xyz", ("x*y-1", "1+z^4*(x-2)+z^7*(x*y-1)"), 1),
    Example("exceptional", "xyz", ("x^4+y^3+1", "z^2*(x^10+4)+1+z^3*y^7*(x^4+y^3+1)"), 1),
    Example("quadratic", "xyz", ("x*y-1", "(x+1)*z^2+3*z+x"), 1),
    Example("two_sided", "xyz", ("y-x^2", "(x+1)*z^5+x"), 1),
    Example("cubic", "xyz", ("y-x^2", "z^3+z+y^3+1"), 1),
    Example("inverse_cubic", "xyz", ("y-x^2", "1+z^2+(y^3+1)*z^3"), 1),
)


def measure(example, trials=5):
    chart = prepare(example)
    equations = chart.components[0][3]
    atlas = []
    for _ in range(trials + 1):
        start = perf_counter()
        answer = plane_components(chart.variables, equations, (), ())
        atlas.append(perf_counter() - start)
        if answer != (1, 1):
            raise AssertionError((example.label, answer))
    print(f"{example.label:<14} {answer[0]:>5} {median(atlas[1:])*1000:10.3f}")


if __name__ == "__main__":
    print("case           count   Atlas ms")
    for case in CASES:
        measure(case)
