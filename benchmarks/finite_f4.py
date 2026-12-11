"""Benchmark reduced lex bases of cyclic and Katsura systems over finite fields."""
import argparse
from pathlib import Path
import statistics
import subprocess

from extension_basis import ATLAS, GF4, atlas_run, singular_run
from groebner_hard import cyclic, katsura


def problems():
    fields = {"GF(4)": GF4, "GF(25)": (5, [2, 4, 1]), "GF(7)": (7, None)}
    for family, n, field in [(cyclic, 6, "GF(4)"), (cyclic, 6, "GF(25)"),
                             (katsura, 4, "GF(7)"), (katsura, 4, "GF(25)"),
                             (katsura, 5, "GF(25)"), (katsura, 6, "GF(25)"),
                             (katsura, 7, "GF(25)"), (cyclic, 7, "GF(4)")]:
        names, polys = family(n)
        _, modulus = fields[field]
        coords = [f"(a*{names[0]})", *names[1:]] if modulus else names
        equations = ["+".join("*".join([str(c), *[f"{x}^{i}" for x, i in zip(coords, e) if i]])
                              for e, c in f.items() if c) for f in polys]
        yield f"{family.__name__}-{n} {field}", fields[field], names, equations


def timed(call):
    try:
        return call()
    except subprocess.TimeoutExpired:
        return None


def compare(case, args):
    params = (args.trials, args.batch, args.warmup)
    atlas = timed(lambda: atlas_run(case, *params, ATLAS, args.timeout))
    old = None
    if args.baseline:
        old = timed(lambda: atlas_run(case, *params, args.baseline, args.timeout))
        if old and atlas and sorted(old["basis"]) != sorted(atlas["basis"]):
            raise ValueError(f"{case[0]}: Atlas versions disagree")
    reference = (atlas or old or {}).get("basis")
    def median(us):
        return "timeout" if us is None else f"{statistics.median(us) / 1000:.3f}"
    cells = [case[0], median(atlas and atlas["microseconds"])]
    if args.baseline:
        cells.append(median(old and old["microseconds"]))
    verified = False
    for algorithm in ("std", "stdfglm"):
        for galois in (False, True):
            if (galois and not case[1][1]) or (algorithm == "stdfglm" and case[0] == "cyclic-6 GF(4)"):
                # The cyclic-6 ideal has positive dimension in characteristic 2.
                cells.append("—")
                continue
            times = timed(lambda: singular_run(case, reference, *params, galois, args.timeout, algorithm))
            cells.append(median(times))
            verified |= reference is not None and times is not None
    stats = atlas["f4"] if atlas else {}
    if atlas and not stats["completed_bases"]:
        raise ValueError(f"{case[0]}: no completed F4 calculation")
    cells += [str(stats.get(k, "—")) for k in ("batches", "pairs", "order_changes")]
    cells.append("yes" if atlas and verified else "unverified")
    print(" | ".join(cells), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--batch", type=int, default=3)
    parser.add_argument("--warmup", type=float, default=0.25)
    parser.add_argument("--timeout", type=float, default=30, help="wall seconds per system and case, all trials")
    parser.add_argument("--baseline", type=Path, help="timing executable from the preceding revision")
    parser.add_argument("--case", action="append", help="exact case name, repeatable")
    args = parser.parse_args()
    if min(args.trials, args.batch, args.timeout) <= 0 or args.warmup < 0:
        parser.error("Use positive trials, batch size and timeout, and a nonnegative warmup.")
    cases = list(problems())
    if args.case and set(args.case) - {case[0] for case in cases}:
        parser.error("Unknown case. Choose from " + ", ".join(case[0] for case in cases))
    print("case | Atlas ms" + (" | prior ms" if args.baseline else "") +
          " | std prime/alg | std GF | stdfglm prime/alg | stdfglm GF | F4 batches | S-pairs | order changes | verified", flush=True)
    for case in cases:
        if not args.case or case[0] in args.case:
            compare(case, args)
