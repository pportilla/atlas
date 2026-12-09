"""Reproduce the ae_codimension study on Linux without replacing a production binary.

Run python3 benchmarks/ae_optimization_study.py --help for available measurements.
"""
import argparse
import json
import os
from pathlib import Path
import resource
import shutil
import statistics
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
NATIVE = ROOT / "native"
STUDY = json.loads(Path(__file__).with_name("ae-optimization-study.json").read_text())


def build(directory, variants):
    """Apply the two research patches only to disposable copies."""
    original = directory / "original"
    original.mkdir()
    # Keep the diagnostic tied to the pre-optimization implementation,
    # including the previous dual layout and graded dispatcher signature.
    revision = "8a4c4134d27b9f7adb0f7cbd18b7e7d60255e57f"
    for stem in ("ae_codimension", "ae_graded", "ae_graded_surface",
                 "ae_weighted_quotient", "ae_weighted_ranks"):
        for suffix in (".cpp", ".hpp"):
            name = stem + suffix
            source = subprocess.check_output(["git", "show", f"{revision}:native/{name}"], cwd=ROOT)
            (original / name).write_bytes(source)
            if suffix == ".cpp":
                shutil.copyfile(original / name, directory / name)
    for name in ("ae_filtered_experiment", "ae_weighted_diagnostic"):
        patch = NATIVE / "benchmarks" / (name + ".patch")
        subprocess.run(["patch", "-s", "-p1"], cwd=directory, input=patch.read_bytes(), check=True)
    # Use the same compiler, package configuration and library paths as the native harness.
    rules = []
    for key in sorted(variants):
        code = directory if key not in {"base", "exact", "modular"} else original
        ranks = directory if key in {"exact", "modular"} else original
        dual = directory if key == "modular" else original
        define = "-DAE_LOG_EXACT" if key == "exact" else (f"-D{key}" if key.startswith("AE_") else "")
        args = (f"{define} {code}/ae_codimension.cpp {ranks}/ae_weighted_ranks.cpp "
                f"{dual}/ae_weighted_quotient.cpp {original}/ae_graded.cpp {original}/ae_graded_surface.cpp")
        rules.append(f"""{directory}/{key}: $(GROEBNER_LIB)
\t$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(shell $(PKG_CONFIG) --cflags flint jsoncpp) -I{original} -I. {args} \\
\t  ../benchmarks/ae_codimension_kernel.cpp -o $@ $(LDFLAGS) -Lbuild \\
\t  -Wl,-rpath,$(CURDIR)/build -lgroebner -lgmpxx -lgmp $(shell $(PKG_CONFIG) --libs flint jsoncpp)
""")
    subprocess.run(["make", "-s", "-j2", "-f", "groebner.mk", "-f", "-",
                    *(str(directory / v) for v in sorted(variants))],
                   cwd=NATIVE, input="\n".join(rules), text=True, check=True)


def measure(directory, name, case, trials):
    variants = list(case["samples_ns"])
    times = {v: [] for v in variants}
    expected = case.get("common_record", case.get("exact_record"))
    for t in range(trials + 1):
        split = t % len(variants)
        for key in variants[split:] + variants[:split]:
            done = subprocess.run([directory / key, "1", "solve-once"], text=True, capture_output=True,
                                  input="\n".join(case["input"]) + "\n", check=True, timeout=20)
            record = json.loads(done.stdout)
            elapsed = record.pop("elapsed_ns")
            if key == "modular":
                # A diagnostic can match an exact profile without certifying the answer.
                if (record.get("finite") is not None or record.get("modular_sum") != expected["value"]
                        or record.get("last_weight") != expected["last_weight"]):
                    raise ValueError((name, key, record))
            elif record != expected:
                raise ValueError((name, key, record, expected))
            if "common_profile" in case:
                log = [line.split() for line in done.stderr.splitlines()]
                if [(int(r[1]), int(r[-1])) for r in log] != list(
                        enumerate(case["common_profile"], case["first_weight"])):
                    raise ValueError(f"{name} {key} weight profile changed")
            if t:
                times[key].append(elapsed / 1e6)
    return times


def singular(name, case, trials):
    module = name.endswith("-module")
    expected = STUDY["kernel"][name.removesuffix("-module")]["common_record"]["value"]
    samples = []
    for _ in range(trials):
        start = time.monotonic_ns()
        try:
            done = subprocess.run(STUDY["singular_command"], input=case["script"], text=True,
                                  capture_output=True, check=True, timeout=8 if module else 5)
        except subprocess.TimeoutExpired:
            samples.append(None)
            continue
        samples.append((time.monotonic_ns() - start) / 1e6)
        if done.stderr or done.stdout.strip().splitlines() != ([expected] if module else []) + ["AE " + expected]:
            raise ValueError((name, done.stdout, done.stderr))
    return {"singular": samples}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=("kernel", "rational_comparison", "weighted", "singular"))
    parser.add_argument("cases", nargs="*", help="Case IDs from the JSON file. Default is the entire group.")
    parser.add_argument("--trials", type=int)
    parser.add_argument("--cpu", type=int, help="Defaults to CPU 5 for Atlas and CPU 0 for Singular.")
    args = parser.parse_args()
    reference = args.group == "singular"
    trials = args.trials if args.trials is not None else (3 if reference else 5)
    cases = STUDY[args.group]
    selected = args.cases or list(cases)
    if trials < 1 or any(k not in cases for k in selected):
        parser.error(f"Use positive trials and select from {', '.join(cases)}")
    (NATIVE / "build").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=NATIVE / "build", prefix="ae-study-") as tmp:
        if not reference:
            build(Path(tmp), {v for k in selected for v in cases[k]["samples_ns"]})
        os.sched_setaffinity(0, {args.cpu if args.cpu is not None else (0 if reference else 5)})
        resource.setrlimit(resource.RLIMIT_AS, (2**31, 2**31))
        for name in selected:
            samples = (singular(name, cases[name], trials) if reference else
                       measure(Path(tmp), name, cases[name], trials))
            medians = {v: statistics.median(ts) if None not in ts else None for v, ts in samples.items()}
            print(json.dumps({"case": name, "samples_ms": samples, "median_ms": medians}), flush=True)


if __name__ == "__main__":
    main()
