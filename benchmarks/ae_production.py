"""Compare two native AE builds and Singular on identical rational map germs.

Use --baseline /path/to/old/native/build. Each directory needs libgroebner.so,
local_algebra and bench_ae_codimension. The separate 'singular' run can be
performed while building Atlas, as it uses the checked-in reference inputs.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import resource
import statistics
import subprocess
import time

from ae_codimension import ROOT, SINGULAR, sha256
from ae_optimization_study import STUDY, singular
from ae_coprime import MODULE

EXTRA = {
    "projection-infinite": (["x,y", "x^2", "y^4", "(x+y)^3"], -1),
    "projection-finite": (["x,y", "x^2", "y^4", "(x+y)^3+2*x*y^2"], 69),
    "weighted-cusp": (["x,y", "x^2", "x*y+y^3", "x^6*y+y^13"], 433),
    "surface-5182": (["x,y", "x^4", "y^5", "(x+y)^9"], 5182),
    "surface-7090": (["x,y", "x^3", "y^7", "(x+y)^10"], 7090),
}


MODULE_CASES = {"s115-module": (2, 3, 5), "surface-5182-module": (4, 5, 9),
                "surface-7090-module": (3, 7, 10)}


# The original study recorded a lower bound here. The independent Singular
# module below now supplies a reference for the complete answer.
RESOLVED = {"mixed2": {"finite": False, "value": None}}
FOCUS = ("mixed2", "mixed4", "plane3", "curve1", "curve2")
MIXED_MODULE = Path(__file__).with_name("ae_mixed_module.sing")

# Additional controls for --cases. Keep the default Atlas suite unchanged.
WEIGHTED_CONTROLS = {
    "B7-minus": (["x,y,z", "x", "y^2+x*z", "z^2-x*y", "y^7+y^6*z+y*z^6-z^7"], 837),
    "B7-target": (["x,y,z", "y^7+y^6*z+y*z^6-z^7+7*x^7", "z^2+x*y", "x", "y^2+x*z"], 837),
    "B7-shear": (["x,y,z", "x+y", "y^2+(x+y)*z", "z^2+(x+y)*y", "y^7+y^6*z+y*z^6-z^7"], 837),
    "B3": (["x,y,z", "x", "y^2+x*z", "z^2-x*y", "y^3+y^2*z+y*z^2-z^3"], 33),
    "two-residues": (["x,y,z", "x", "y^3+x*z", "z^3+x*y", "y^4+y*z^3+2*y^3*z-z^4"], 799),
    "quintic": (["x,y,z", "x", "y^2+x*z", "z^2+x*y", "y^5+3*y^4*z-y*z^4+2*z^5"], 252),
}


# Opt-in cases where the baseline could certify only a jet lower bound.
FILTERED_CONTROLS = {
    "mixed-5-6": (["x,y", "x^5", "y^6", "(x+y)^11+(x+y)^13"], 746, 8853),
    "mixed-5-6-shear": (["x,y", "(2*x-y)^5", "(x+3*y)^6", "(3*x+2*y)^11+(3*x+2*y)^13"], 267, 8853),
    "mixed-three-components": (["x,y", "x^5*(1+y)", "y^6*(1+3*x^2)", "(x+y)^11*(1+x^2+2*x*y)"], 745, 8786),
    "mixed-square-free": (["x,y", "x^4+2*x*y^3+3*y^4", "x^5+x*y^4-2*y^5", "x^7+y^7+3*x^6*y+x^9"], 215, 1619),
}


def cases():
    for key, case in {**STUDY["kernel"], **STUDY["weighted"]}.items():
        yield key, case["input"], case.get("common_record", case.get("exact_record"))
    for name, (inputs, answer) in EXTRA.items():
        yield name, inputs, {"finite": answer >= 0, "value": str(answer) if answer >= 0 else None}


def wall_cli(build, inputs, timeout):
    command = [build / "local_algebra", "./atlas", "algebra", "ae-codimension",
               "--vars", inputs[0], "--order", "grevlex", "--compute", "cpu", "--json"]
    for component in inputs[1:]:
        command.extend(("--component", component))
    start = time.monotonic_ns()
    run = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=timeout, check=True)
    wall = (time.monotonic_ns() - start) / 1e6
    result = json.loads(run.stdout)["result"]
    return wall, result


def compare(builds, inputs, expected, trials, prior=None, timeout=30):
    times = {key: [] for key in builds}
    wall = {key: [] for key in builds}
    records = {}
    for trial in range(trials + 1):
        for key in list(builds)[::1 if trial % 2 else -1]:
            build = builds[key]
            try:
                done = subprocess.run([build / "bench_ae_codimension", "1", "solve-once"],
                                      input="\n".join(inputs) + "\n", capture_output=True,
                                      text=True, check=True, timeout=timeout)
            except subprocess.TimeoutExpired:
                if key != "baseline":
                    raise
                if trial:
                    times[key].append(None)
                    wall[key].append(None)
                continue
            record = json.loads(done.stdout)
            elapsed = record.pop("elapsed_ns") / 1e6
            reference = prior if key == "baseline" and prior and record["finite"] is None else expected
            for field in ("finite", "value"):
                if record[field] != reference[field]:
                    raise ValueError((key, inputs, record, reference))
            if record["finite"] is None and record["lower_bound"] < reference["lower_bound"]:
                raise ValueError(("weaker lower bound", key, inputs, record))
            if records.setdefault(key, record) != record:
                raise ValueError(("inconsistent record", key, inputs, record))
            # For long inconclusive runs avoid doing the entire solve twice.
            if expected["finite"] is not None:
                total, cli = wall_cli(build, inputs, timeout)
                if cli["finite"] != record["finite"] or str(cli["value"]) != str(record["value"]):
                    raise ValueError((key, cli, record))
            if trial:
                times[key].append(elapsed)
                if expected["finite"] is not None:
                    wall[key].append(total)
    return {"input": inputs, "records": records, "kernel_ms": times, "cli_ms": wall}


def references(key, inputs, expected, trials):
    if key in STUDY["singular"]:
        return singular(key, STUDY["singular"][key], trials)["singular"]
    script = f'''LIB "classifyMapGerms.lib";
ring r=0,({inputs[0]}),(c,ds);
ideal f={",".join(inputs[1:])};
list d=coDimMap(f);
print("AE "+string(d[2]));
quit;
'''
    if key in MODULE_CASES:
        a, b, c = MODULE_CASES[key]
        if inputs != ["x,y", f"x^{a}", f"y^{b}", f"(x+y)^{c}"]:
            raise ValueError(f"{key} does not match the module presentation")
        script = f"ring R=0,(X,Y),dp; int a={a}; int b={b}; int c={c};\n" + MODULE.read_text()
    if key == "mixed2-module":
        if inputs[:3] != ["x,y", "x^2+y^3", "y^3+x^4"] or len(inputs) != 4:
            raise ValueError(f"{key} does not match the module presentation")
        script = (f"ring source=0,({inputs[0]}),dp;\nideal f={','.join(inputs[1:])};\n"
                  + MIXED_MODULE.read_text())
    samples = []
    for _ in range(trials):
        start = time.monotonic_ns()
        try:
            done = subprocess.run(SINGULAR, input=script, text=True, capture_output=True,
                                  check=True, timeout=8 if key.endswith("-module") else 5)
        except subprocess.TimeoutExpired:
            samples.append(None)
            continue
        samples.append((time.monotonic_ns() - start) / 1e6)
        answer = expected["value"] if expected["finite"] else "-1"
        if done.stderr or done.stdout.strip() != "AE " + answer:
            raise ValueError((key, done.stdout, done.stderr, answer))
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=("atlas", "singular"))
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--production", type=Path, default=ROOT / "native/build")
    parser.add_argument("--cpu", type=int, default=0)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--atlas-timeout", type=int, default=30, help="Seconds per Atlas process")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cases", nargs="+")
    args = parser.parse_args()
    if args.trials < 2 or (args.group == "atlas" and not args.baseline):
        parser.error("Use two or more trials and supply --baseline for Atlas.")
    os.sched_setaffinity(0, {args.cpu})
    resource.setrlimit(resource.RLIMIT_AS, (2**31, 2**31))
    atlas = args.group == "atlas"
    builds = {"baseline": args.baseline.resolve(), "production": args.production.resolve()} if atlas else {}
    files = ("bench_ae_codimension", "libgroebner.so", "local_algebra")

    def hashes():
        return {key: {f: sha256(path / f) for f in files} for key, path in builds.items()}

    report = {"utc": datetime.now(timezone.utc).isoformat(), "cpu": args.cpu, "trials": args.trials,
              "cpu_model": next(line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                                if line.startswith("model name")),
              "memory_limit_bytes": 2**31, "sha256": hashes(),
              "conditions": ("One warm-up, then alternating builds. Kernel excludes parsing. CLI includes "
                             f"startup and JSON. CPU, QQ, origin. Each call limited to {args.atlas_timeout} seconds. "
                             "Null baseline kernel time denotes timeout and the corresponding CLI call is skipped."
                             if atlas else "Fresh Singular, QQ at the origin. coDimMap limit 5 s, "
                             "module limit 8 s. Null denotes timeout. No warm-up."),
              "cases": {}}
    if not atlas:
        report["singular_version"] = subprocess.check_output(["Singular", "--version"], text=True).splitlines()[0]
    available = {name: (inputs, expected) for name, inputs, expected in cases()}
    keys = list(available) if atlas else [
        *STUDY["singular"], *EXTRA, *STUDY["weighted"], *MODULE_CASES, *FOCUS, "mixed2-module"]
    if atlas:
        for key, (inputs, answer) in WEIGHTED_CONTROLS.items():
            available[key] = inputs, {"finite": True, "value": str(answer)}
        for key, (inputs, lower, _) in FILTERED_CONTROLS.items():
            available[key] = inputs, {"finite": None, "value": None, "lower_bound": lower}
    for key in args.cases or keys:
        name = key.removesuffix("-module")
        inputs, prior = available[name]
        expected = RESOLVED.get(name, prior)
        if atlas:
            if key in FILTERED_CONTROLS:
                expected = {"finite": True, "value": str(FILTERED_CONTROLS[key][2])}
            row = compare(builds, inputs, expected, args.trials, prior, args.atlas_timeout)
            medians = [None if None in v else statistics.median(v) for v in row["kernel_ms"].values()]
        else:
            samples = references(key, inputs, expected, args.trials)
            row = {"input": inputs, "finite": expected["finite"], "expected": expected["value"], "wall_ms": samples}
            medians = [None if None in samples else statistics.median(samples)]
        report["cases"][key] = row
        print(key, *medians, flush=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    if report["sha256"] != hashes():
        raise RuntimeError("The native builds changed. Repeat the measurement.")


if __name__ == "__main__":
    main()
