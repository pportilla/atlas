#!/usr/bin/env python3
"""Compare CPU/GPU resolutions of every surface in the Resolution Zoo.

Example: python3 benchmarks/zoo_gpu_comparison.py --output /tmp/zoo-gpu.json
Use --transport api for persistent workers, --limit 5 for a pilot, or --resume
to continue the same run. --resume --trials 3 can extend a one-trial sweep.
The output has sibling .jsonl, .conditions.json and .runs/ checkpoint artifacts.
"""

import argparse
from collections import Counter
from datetime import datetime, timezone
import gzip
import hashlib
import json
from math import isfinite
import multiprocessing
import os
from pathlib import Path
import platform
import signal
from statistics import median
import subprocess
import sys
from time import perf_counter
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from engine.quick_budget import QUICK_SECONDS
from engine.zoo_data import catalogue_directory
from tools.build_resolution_zoo import origin_zeta, resolution_summary, seeds


GEOMETRY_FIELDS = (
    "status", "schema_version", "polynomial", "variables", "mode", "base_field",
    "geometric_field", "origin", "engine", "coefficient_field", "algebraic_numbers",
    "atlas", "charts", "steps", "dual_complex", "fan", "root_families", "branches",
    "input_divisor", "graph", "multiplicity", "tangent_cone", "tangent_coordinates",
)
GPU_BACKENDS = {"opencl", "triton"}
ENV_KEYS = (
    "RESOLUTION_GPU", "RESOLUTION_GPU_BACKEND", "RESOLUTION_GPU_INDEX",
    "RESOLUTION_GPU_MIN_PAIRS", "RESOLUTION_GPU_MIN_COLS", "TRITON_INTERPRET",
    "CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES",
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "PYTHONHASHSEED",
)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def file_digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def git(root, *arguments):
    result = subprocess.run(["git", "-C", str(root), *arguments], text=True, capture_output=True)
    return result.stdout.strip() if result.returncode == 0 else None


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def mathematical_record(record):
    result = {key: record[key] for key in GEOMETRY_FIELDS if key in record}
    for kind in ("monodromy", "topological"):
        if kind + "_zeta" in record:
            result[kind + "_zeta"] = origin_zeta(record[kind + "_zeta"])
    # A device can return a different valid maximal minor of the same matrix.
    proof = record.get("certificate", {})
    result["rank_certificate"] = {
        key: proof[key] for key in ("prime", "degree", "rank", "rows") if key in proof
    }
    return result


def differing_fields(left, right):
    return sorted(key for key in left.keys() | right.keys()
                  if key not in left or key not in right or left[key] != right[key])


def origin_expressions(record):
    return {kind: record.get(kind + "_zeta", {}).get("expression")
            for kind in ("monodromy", "topological")}


def archive_comparison(record, archived, mode):
    """Report archive changes without assuming a unique valid subdivision."""
    if record.get("status") != "resolved" or record.get("dual_complex", {}).get("status") != "complete":
        return {"checked": False}
    try:
        # In-process records can contain tuples that become lists at the JSON boundary.
        summary = json.loads(json.dumps(resolution_summary(record)))
    except (KeyError, ValueError) as error:
        return {"checked": False, "error": str(error)}
    result = {"checked": True, "summary_differing_fields": differing_fields(summary, archived[mode])}
    if mode == "embedded":
        result["origin_expression_differences"] = [
            kind for kind, expression in origin_expressions(record).items()
            if expression != archived["zeta"][kind].get("expression")
        ]
    return result


def execution_summary(record, compute):
    execution_reported = isinstance(record.get("execution"), dict)
    execution = record["execution"] if execution_reported else {}
    stages = execution.get("stages", [])
    backends = Counter()
    fallbacks = []
    for stage in stages:
        if stage.get("backend"):
            backends[stage["backend"]] += 1
        # Replay stages summarize more than one backend.
        for backend, count in stage.get("backends", {}).items():
            if count:
                backends[backend] += 1
        reasons = {key: value for key, value in stage.items()
                   if "fallback" in key or key in ("triton_error", "opencl_error")}
        if reasons or str(stage.get("backend", "")).startswith("cpu_after_"):
            fallbacks.append({"operation": stage.get("operation"), "backend": stage.get("backend"), **reasons})
    actual_gpu = bool(GPU_BACKENDS & backends.keys())
    return {
        "execution_reported": execution_reported,
        "actual_gpu": actual_gpu, "stage_backends": dict(backends),
        "fallback_stages": fallbacks,
        "gpu_requested_cpu_only": compute == "gpu" and execution_reported and not actual_gpu,
        "no_eligible_gpu_stage": compute == "gpu" and execution_reported and not stages,
        "execution": execution,
    }


def run_cli(command, timeout):
    start = perf_counter()
    timed_out = False
    with subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          text=True, start_new_session=True) as process:
        try:
            stdout, stderr = process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            os.killpg(process.pid, signal.SIGKILL)
            stdout, stderr = process.communicate()
        except BaseException:
            os.killpg(process.pid, signal.SIGKILL)
            process.communicate()
            raise
    return stdout, stderr, process.returncode, perf_counter() - start, timed_out


def api_worker(connection):
    """A persistent solver process with its own accelerator runtime and caches."""
    if hasattr(os, "setsid"):
        os.setsid()
    from engine.resolve import resolve
    connection.send({"ready": True})
    try:
        while True:
            request = connection.recv()
            if request is None:
                break
            start = perf_counter()
            try:
                record = resolve(request)
            except Exception:
                connection.send({"record": None, "error": traceback.format_exc(),
                                 "solver_wall_s": perf_counter() - start})
            else:
                connection.send({"record": record, "solver_wall_s": perf_counter() - start})
    except (EOFError, BrokenPipeError):
        pass
    finally:
        connection.close()


class APITransport:
    def __init__(self, timeout, overhead):
        self.timeout, self.overhead = timeout, overhead
        self.workers = {}

    def stop(self, compute):
        worker = self.workers.pop(compute, None)
        if worker is None:
            return
        process, connection = worker
        connection.close()
        if process.is_alive():
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                process.kill()
        process.join()
        process.close()

    def close(self):
        for compute in list(self.workers):
            self.stop(compute)

    def start(self, compute):
        if compute in self.workers:
            return 0.0
        started = perf_counter()
        context = multiprocessing.get_context("spawn")
        parent, child = context.Pipe()
        process = context.Process(target=api_worker, args=(child,))
        process.start()
        child.close()
        self.workers[compute] = process, parent
        if not parent.poll(self.timeout):
            self.stop(compute)
            raise RuntimeError(f"{compute} worker did not initialize in {self.timeout}s")
        if not parent.recv().get("ready"):
            raise RuntimeError(f"{compute} worker did not send its ready handshake")
        return perf_counter() - started

    def run(self, request):
        compute = request["compute"]
        starting = perf_counter()
        try:
            startup = self.start(compute)
        except (EOFError, BrokenPipeError, OSError, RuntimeError) as error:
            startup = perf_counter() - starting
            self.stop(compute)
            return None, f"Persistent worker initialization failed: {error}", -1, startup, False, {
                "worker_startup_s": startup, "parent_deadline_s": self.timeout, "solver_wall_s": None}
        process, connection = self.workers[compute]
        budget = request.get("seconds", QUICK_SECONDS) if request["search"] == "quick" else None
        timeout = min(self.timeout, budget + self.overhead) if budget is not None else self.timeout
        start = perf_counter()
        try:
            connection.send(request)
            if not connection.poll(timeout):
                wall = perf_counter() - start
                self.stop(compute)
                return None, f"Persistent worker exceeded {timeout:g}s parent deadline", -9, wall, True, {
                    "worker_startup_s": startup, "parent_deadline_s": timeout, "solver_wall_s": None}
            answer = connection.recv()
        except (EOFError, BrokenPipeError, OSError):
            wall = perf_counter() - start
            self.stop(compute)
            return None, "Persistent worker exited without a result", -1, wall, False, {
                "worker_startup_s": startup, "parent_deadline_s": timeout, "solver_wall_s": None}
        return answer["record"], answer.get("error", ""), (0 if answer["record"] is not None else 1), \
            perf_counter() - start, False, {"worker_startup_s": startup, "parent_deadline_s": timeout,
                                         "solver_wall_s": answer["solver_wall_s"]}


def run_one(entry, seed, mode, compute, trial, timeout, raw_directory, archived, transport=None):
    policy = seed.get("search", "quick")
    command = [str(ROOT / "atlas"), "resolve", entry["equation"], "--vars", ",".join(entry["variables"]),
               "--mode", mode, "--compute", compute, "--" + policy, "--json"]
    if seed.get("seconds") is not None:
        command.extend(["--seconds", str(seed["seconds"])])
    if mode == "embedded":
        command.append("--monodromy")
    request = dict(polynomial=entry["equation"], variables=entry["variables"], mode=mode,
                   compute=compute, search=policy, monodromy=mode == "embedded")
    if seed.get("seconds") is not None:
        request["seconds"] = seed["seconds"]
    timing = {}
    stdout = ""
    if transport is None:
        stdout, stderr, returncode, wall, timed_out = run_cli(command, timeout)
        try:
            record = json.loads(stdout)
            if not isinstance(record, dict):
                record = None
        except ValueError:
            record = None
    else:
        record, stderr, returncode, wall, timed_out, timing = transport.run(request)
    raw_path = raw_directory / f"{entry['id']}.{mode}.{compute}.{trial}.json.gz"
    raw = {"command": command if transport is None else None, "request": request,
           "record": record, "stderr": stderr, "returncode": returncode,
           "timeout": timed_out}
    if record is None:
        raw["stdout"] = stdout
    with gzip.open(raw_path, "wt", encoding="utf-8") as stream:
        json.dump(raw, stream, separators=(",", ":"))
    record = record or {}
    certified = (returncode == 0 and record.get("status") == "resolved"
                 and record.get("dual_complex", {}).get("status") == "complete"
                 and (mode != "embedded" or all(record.get(kind + "_zeta", {}).get("status") == "computed"
                                                 for kind in ("monodromy", "topological"))))
    status = ("timeout" if timed_out else "resolved" if certified else
              "inconclusive" if record.get("status") == "inconclusive" else "failed")
    result = dict(id=entry["id"], mode=mode, compute=compute, trial=trial, wall_s=wall,
                  transport="cli" if transport is None else "api", parent_roundtrip_wall_s=wall, **timing,
                  reported_elapsed_ms=record.get("elapsed_ms"), status=status,
                  returncode=returncode, engine=record.get("engine"), raw_file=str(raw_path),
                  certified=certified, search=policy,
                  seconds=seed.get("seconds", QUICK_SECONDS) if policy == "quick" else None,
                  **execution_summary(record, compute))
    if certified:
        result["geometry_sha256"] = digest(mathematical_record(record))
        result["origin_expressions"] = origin_expressions(record) if mode == "embedded" else {}
        result["archive"] = archive_comparison(record, archived, mode)
    else:
        result["diagnostic"] = record.get("diagnostic") or record.get("error") or stderr[-2000:]
        result["budget"] = record.get("budget")
    return result


def load_record(row):
    with gzip.open(row["raw_file"], "rt", encoding="utf-8") as stream:
        return json.load(stream)["record"]


def comparison(cpu, gpu):
    result = {"trial": cpu["trial"], "both_certified": cpu["certified"] and gpu["certified"]}
    if not result["both_certified"]:
        return result
    result["geometry_equal"] = cpu["geometry_sha256"] == gpu["geometry_sha256"]
    if cpu["mode"] == "embedded":
        result["origin_expressions_equal"] = cpu["origin_expressions"] == gpu["origin_expressions"]
    result["cpu_over_gpu_wall_ratio"] = cpu["wall_s"] / gpu["wall_s"]
    if not result["geometry_equal"]:
        left, right = load_record(cpu), load_record(gpu)
        result["differing_fields"] = differing_fields(mathematical_record(left), mathematical_record(right))
    return result


def summarize_case(entry, rows, trials):
    result = {"id": entry["id"], "equation": entry["equation"], "modes": {}}
    for mode in ("embedded", "intrinsic"):
        selected = [row for row in rows if row["mode"] == mode]
        if not selected:
            continue
        indexed = {(row["compute"], row["trial"]): row for row in selected}
        pairs = [comparison(indexed["cpu", trial], indexed["gpu", trial]) for trial in range(1, trials + 1)
                 if ("cpu", trial) in indexed and ("gpu", trial) in indexed]
        medians = {compute: median(row["wall_s"] for row in selected if row["compute"] == compute)
                   for compute in ("cpu", "gpu") if any(row["compute"] == compute for row in selected)}
        complete = len(selected) == 2 * trials
        certified = complete and all(row["certified"] for row in selected)
        result["modes"][mode] = {
            "complete": complete, "all_certified": certified, "median_wall_s": medians,
            "gpu_faster": certified and medians["gpu"] < medians["cpu"],
            "median_cpu_over_gpu_ratio": medians["cpu"] / medians["gpu"] if len(medians) == 2 else None,
            "pairs": pairs,
            "statuses": {compute: dict(Counter(row["status"] for row in selected if row["compute"] == compute))
                         for compute in ("cpu", "gpu")},
            "gpu_runs_with_device_work": sum(row["compute"] == "gpu" and row["actual_gpu"] for row in selected),
            "median_solver_wall_s": {
                compute: median(row["solver_wall_s"] for row in selected
                                if row["compute"] == compute and row.get("solver_wall_s") is not None)
                for compute in ("cpu", "gpu")
                if any(row["compute"] == compute and row.get("solver_wall_s") is not None for row in selected)
            },
        }
    return result


def make_report(conditions, entries, rows, trials):
    grouped = {}
    for row in rows:
        grouped.setdefault(row["id"], []).append(row)
    cases = [summarize_case(entry, grouped[entry["id"]], trials) for entry in entries if entry["id"] in grouped]
    modes = [mode for case in cases for mode in case["modes"].values()]
    pairs = [pair for mode in modes for pair in mode["pairs"]]
    totals = {compute: sum(row["wall_s"] for row in rows if row["compute"] == compute)
              for compute in ("cpu", "gpu")}
    return {
        "conditions": conditions, "updated_at": datetime.now(timezone.utc).isoformat(),
        "summary": {
            "expected_runs": len(entries) * 2 * 2 * trials, "completed_runs": len(rows),
            "total_wall_s": totals,
            "total_solver_wall_s": {compute: sum(row.get("solver_wall_s") or 0 for row in rows
                                                  if row["compute"] == compute) for compute in ("cpu", "gpu")},
            "cpu_over_gpu_total_wall_ratio": totals["cpu"] / totals["gpu"] if totals["gpu"] else None,
            "statuses": {compute: dict(Counter(row["status"] for row in rows if row["compute"] == compute))
                         for compute in ("cpu", "gpu")},
            "completed_case_modes": sum(mode["complete"] for mode in modes),
            "fully_certified_case_modes": sum(mode["all_certified"] for mode in modes),
            "gpu_wins_by_case_mode_median": sum(mode["gpu_faster"] for mode in modes),
            "certified_pairs": sum(pair["both_certified"] for pair in pairs),
            "geometry_equal_pairs": sum(pair.get("geometry_equal", False) for pair in pairs),
            "origin_expression_equal_pairs": sum(pair.get("origin_expressions_equal", False) for pair in pairs),
            "gpu_runs_with_device_work": sum(row["compute"] == "gpu" and row["actual_gpu"] for row in rows),
            "gpu_requested_cpu_only_runs": sum(row["gpu_requested_cpu_only"] for row in rows),
            "gpu_runs_without_execution_report": sum(row["compute"] == "gpu" and not row.get("execution_reported", False)
                                                       for row in rows),
            "gpu_runs_without_eligible_stage": sum(row["no_eligible_gpu_stage"] for row in rows),
            "gpu_runs_with_reported_fallback": sum(row["compute"] == "gpu" and bool(row["fallback_stages"]) for row in rows),
            "archive_summary_different_runs": sum(bool(row.get("archive", {}).get("summary_differing_fields")) for row in rows),
            "archive_origin_expression_different_runs": sum(bool(row.get("archive", {}).get("origin_expression_differences")) for row in rows),
        },
        "failures": [{key: row.get(key) for key in ("id", "mode", "compute", "trial", "status", "diagnostic", "budget", "raw_file")}
                     for row in rows if not row["certified"]],
        "cases": cases,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zoo", type=Path, default=catalogue_directory())
    parser.add_argument("--output", required=True, type=Path, help="JSON report path; checkpoints are saved beside it")
    parser.add_argument("--expected-count", type=int, default=2000)
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=120, help="outer timeout per computation, seconds")
    parser.add_argument("--seconds", type=float,
                        help="override the time budget of quick seeds equally for CPU/GPU; exhaustive seeds unchanged")
    parser.add_argument("--transport", choices=("cli", "api"), default="cli",
                        help="fresh CLI or persistent separate CPU/GPU engine.resolve workers")
    parser.add_argument("--quick-overhead", type=float, default=1,
                        help="persistent API parent deadline allowance beyond the seed quick budget, seconds")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--only", nargs="+")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--refresh-archive", action="store_true",
                        help="with --resume, refresh archive and execution summaries from raw JSON and exit without solving")
    args = parser.parse_args()
    if args.trials < 1 or args.timeout <= 0 or args.quick_overhead < 0 or (args.limit is not None and args.limit < 1):
        parser.error("Use positive trials, timeout and limit")
    if args.seconds is not None and (not isfinite(args.seconds) or args.seconds <= 0):
        parser.error("--seconds must be finite and positive")
    if args.refresh_archive and not args.resume:
        parser.error("--refresh-archive requires --resume")
    zoo = args.zoo.resolve()
    entries = [entry for entry in read_json(zoo / "index.json")["entries"] if entry["dimension"] == 2]
    if len(entries) != args.expected_count:
        parser.error(f"Expected {args.expected_count} surfaces; found {len(entries)}")
    if args.only:
        unknown = set(args.only) - {entry["id"] for entry in entries}
        if unknown:
            parser.error(f"Unknown surface IDs: {sorted(unknown)}")
        entries = [entry for entry in entries if entry["id"] in args.only]
    if args.limit:
        entries = entries[:args.limit]
    seed_map = {seed["id"]: seed for seed, _, _ in seeds(zoo / "seeds.json")}
    if args.seconds is not None:
        seed_map = {ident: dict(seed, seconds=args.seconds) if seed.get("search", "quick") == "quick" else seed
                    for ident, seed in seed_map.items()}
    for entry in entries:
        if entry["id"] not in seed_map:
            parser.error(f"Missing seed for {entry['id']}")
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    log_path = output.with_suffix(".jsonl")
    metadata_path = output.with_suffix(".conditions.json")
    raw_directory = output.with_suffix(".runs")
    signature = {
        "atlas_commit": git(ROOT, "rev-parse", "HEAD"), "zoo_commit": git(zoo, "rev-parse", "HEAD"),
        "index_sha256": file_digest(zoo / "index.json"), "seeds_sha256": file_digest(zoo / "seeds.json"),
        "native_files_sha256": {str(path.relative_to(ROOT)): file_digest(path)
                                for path in sorted((ROOT / "native" / "build").glob("*"))
                                if path.is_file() and (path.suffix in (".so", ".dylib") or os.access(path, os.X_OK))},
        "selected_ids": [entry["id"] for entry in entries], "trials": args.trials, "timeout_s": args.timeout,
        "transport": args.transport, "quick_overhead_s": args.quick_overhead,
        "quick_seconds_override": args.seconds,
        "environment": {key: os.environ.get(key) for key in ENV_KEYS}, "quick_default_seconds": QUICK_SECONDS,
    }
    rows = []
    if args.resume:
        if not metadata_path.is_file():
            parser.error("No conditions checkpoint exists for --resume")
        conditions = read_json(metadata_path)
        previous = conditions["signature"]
        # Old checkpoints predate the optional quick-budget override.
        comparable_previous = {"quick_seconds_override": None, **previous}
        if ({key: value for key, value in comparable_previous.items() if key != "trials"}
                != {key: value for key, value in signature.items() if key != "trials"}
                or previous["trials"] > args.trials):
            parser.error("Cannot resume with changed inputs, binaries, commit, environment, trials or timeout")
        if args.refresh_archive and previous["trials"] != args.trials:
            parser.error("Archive refresh must preserve the existing --trials value")
        if previous["trials"] != args.trials:
            conditions.setdefault("trial_extensions", []).append({"from": previous["trials"], "to": args.trials,
                                                                  "at": datetime.now(timezone.utc).isoformat()})
            conditions["signature"] = signature
            write_json(metadata_path, conditions)
        if log_path.exists():
            lines = log_path.read_text().splitlines()
            for index, line in enumerate(lines):
                try:
                    row = json.loads(line)
                except ValueError:
                    if index != len(lines) - 1:
                        raise
                    # A killed writer may leave only the final checkpoint incomplete.
                    log_path.write_text("\n".join(lines[:index]) + "\n")
                    break
                if not Path(row["raw_file"]).is_file():
                    parser.error(f"Missing raw checkpoint: {row['raw_file']}")
                rows.append(row)
    else:
        if output.exists() or log_path.exists() or metadata_path.exists() or raw_directory.exists():
            parser.error("Output/checkpoints already exist; use --resume or a new --output")
        from engine.gpu_devices import available_devices
        conditions = {
            "started_at": datetime.now(timezone.utc).isoformat(), "signature": signature,
            "platform": platform.platform(), "python": sys.version,
            "cpu": next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                         if line.startswith("model name")), platform.processor()) if Path("/proc/cpuinfo").exists() else platform.processor(),
            "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
            "devices": available_devices(), "atlas_worktree_status": git(ROOT, "status", "--short"),
            "zoo_worktree_status": git(zoo, "status", "--short"),
            "protocol": ("Fresh public CLI calls; wall time includes startup and JSON output. " if args.transport == "cli" else
                         "Separate persistent CPU/GPU processes call engine.resolve.resolve; parent roundtrip timing includes "
                         "request/result transport, and solver_wall_s separately times resolve. Worker startup is outside "
                         "both timers and recorded separately; first solve in each worker initializes its runtime/caches. "
                         "Parent kills/restarts workers exceeding min(outer timeout, quick budget + allowance). ") +
                        "Sequential paired CPU/GPU, alternating order by case, mode and trial. "
                        "Embedded mode requests both zetas; intrinsic requests geometry. Seed search policy and budgets "
                        "are preserved unless quick_seconds_override records an explicit equal quick budget. "
                        "GPU requests may fall back. "
                        "Exact live geometry and origin zeta fields compared excluding execution/timing and device certificates. "
                        "Archived summary differences are reported separately; different certified subdivisions can be valid. "
                        "Quick optional nearby searches and exhaustive method races may vary with timing.",
            "geometry_fields": GEOMETRY_FIELDS, "raw_directory": str(raw_directory), "run_log": str(log_path),
        }
        write_json(metadata_path, conditions)
    raw_directory.mkdir(exist_ok=True)
    completed = {(row["id"], row["mode"], row["compute"], row["trial"]) for row in rows}
    if len(completed) != len(rows):
        parser.error("Duplicate run checkpoints")
    if args.refresh_archive:
        archived = {}
        for row in rows:
            record = load_record(row) or {}
            row.update(execution_summary(record, row["compute"]))
            if not row["certified"]:
                continue
            ident = row["id"]
            if ident not in archived:
                archived[ident] = read_json(zoo / "records" / (ident + ".json"))
            row["archive"] = archive_comparison(record, archived[ident], row["mode"])
        temporary = log_path.with_suffix(log_path.suffix + ".tmp")
        with temporary.open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, separators=(",", ":")) + "\n")
        temporary.replace(log_path)
        report = make_report(conditions, entries, rows, args.trials)
        write_json(output, report)
        print(json.dumps(report["summary"], indent=2), flush=True)
        return
    transport = APITransport(args.timeout, args.quick_overhead) if args.transport == "api" else None
    checkpoint = perf_counter()
    try:
        with log_path.open("a", encoding="utf-8") as log:
            for case_index, entry in enumerate(entries):
                archived = read_json(zoo / "records" / (entry["id"] + ".json"))
                for mode_index, mode in enumerate(("embedded", "intrinsic")):
                    for trial in range(1, args.trials + 1):
                        order = ("cpu", "gpu") if (case_index + mode_index + trial) % 2 else ("gpu", "cpu")
                        for compute in order:
                            key = entry["id"], mode, compute, trial
                            if key in completed:
                                continue
                            row = run_one(entry, seed_map[entry["id"]], mode, compute, trial,
                                          args.timeout, raw_directory, archived, transport)
                            log.write(json.dumps(row, separators=(",", ":")) + "\n")
                            log.flush()
                            rows.append(row)
                            completed.add(key)
                            print(f"{len(rows)}/{len(entries) * 4 * args.trials} {entry['id']} {mode} {compute} "
                                  f"trial={trial} {row['status']} {row['wall_s']:.3f}s gpu={row['actual_gpu']}", flush=True)
                if (case_index + 1) % 25 == 0 or perf_counter() - checkpoint >= 30:
                    write_json(output, make_report(conditions, entries, rows, args.trials))
                    checkpoint = perf_counter()
    finally:
        if transport is not None:
            transport.close()
        write_json(output, make_report(conditions, entries, rows, args.trials))
    report = make_report(conditions, entries, rows, args.trials)
    write_json(output, report)
    print(json.dumps(report["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
