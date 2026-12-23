#!/usr/bin/env python3
"""Run the unchanged HW2 runner in two CPU lanes and merge verified records."""

import argparse
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("hw2_runner", HERE / "run_experiments.py")
runner = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(runner)


def read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def read_tail(path, limit=32768):
    try:
        with Path(path).open("rb") as stream:
            stream.seek(max(0, Path(path).stat().st_size - limit))
            return stream.read().decode("utf-8", errors="replace")
    except OSError:
        return ""


def merge_records(manifest, lane_suites, expected_context, expected_commands, final=False):
    """Only a unique, exact matching, reverified success counts as complete.

    This function also returns incomplete snapshots while lanes run. No stale
    or duplicate success is selected automatically. The final flag records that
    the child processes have stopped; success always requires all 16 records.
    """
    experiments = manifest["experiments"]
    known = {experiment["id"] for experiment in experiments}
    errors = []
    candidates = {identity: [] for identity in known}
    for lane_name, suite in lane_suites.items():
        if suite is None:
            continue
        for record in suite.get("runs", []):
            identity = record.get("id")
            if identity not in known:
                errors.append(f"{lane_name}: unknown experiment ID {identity!r}")
                continue
            if record.get("status") == "success":
                candidates[identity].append((lane_name, record))
    merged = []
    for experiment in experiments:
        identity = experiment["id"]
        base = {key: experiment[key] for key in (
            "id", "exp_name", "group", "label", "expected_iterations",
        )}
        base.update(status="pending", logdir=None, command=expected_commands[identity])
        matches = candidates[identity]
        if not matches:
            if final:
                errors.append(f"{identity}: no completed matching run")
            merged.append(base)
            continue
        if len(matches) != 1:
            errors.append(f"{identity}: {len(matches)} successful records; exact one required")
            base["status"] = "rejected"
            merged.append(base)
            continue
        lane_name, record = matches[0]
        expected_fingerprint = runner.digest({
            "command": expected_commands[identity], **expected_context,
        })
        mismatch = []
        for key in ("source_fingerprint", "environment", "thread_limits"):
            if record.get(key) != expected_context[key]:
                mismatch.append(key)
        if record.get("command") != expected_commands[identity]:
            mismatch.append("command")
        if record.get("fingerprint") != expected_fingerprint:
            mismatch.append("fingerprint")
        if any(record.get(key) != experiment[key] for key in (
            "exp_name", "expected_iterations",
        )):
            mismatch.append("experiment identity")
        if record.get("returncode") != 0:
            mismatch.append("returncode")
        if mismatch:
            errors.append(f"{identity}: mismatch in {', '.join(mismatch)}")
            base["status"] = "rejected"
            merged.append(base)
            continue
        validation = runner.safe_verify(record.get("logdir"), experiment)
        if not validation.get("ok"):
            errors.append(f"{identity}: TensorBoard verification failed: {validation.get('errors')}")
            base.update(status="rejected", validation=validation)
            merged.append(base)
            continue
        selected = dict(record)
        selected.update(lane=lane_name, validation=validation)
        merged.append(selected)
    complete = len(merged) == len(experiments) and all(
        record["status"] == "success" for record in merged
    ) and not errors
    return {
        "schema_version": 1,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "manifest": manifest,
        "source_fingerprint": expected_context["source_fingerprint"],
        "environment": expected_context["environment"],
        "thread_limits": expected_context["thread_limits"],
        "execution_mode": "two CPU lanes; --no_gpu; one math-library thread each",
        "runs": merged,
        "all_complete": complete,
        "final_snapshot": final,
        "validation_errors": errors,
    }


def active_progress(lane_dir):
    active = []
    for path in (lane_dir / "runs").glob("*/*/metadata.json"):
        record = read_json(path)
        if record and record.get("status") == "running":
            active.append(record)
    if not active:
        return None
    record = max(active, key=lambda item: item.get("started_at", ""))
    text = read_tail(record.get("stdout_path", ""))
    iterations = re.findall(r"Iteration (\d+)", text)
    progress = (
        f"iteration {int(iterations[-1]) + 1}/{record['expected_iterations']}"
        if iterations else "initializing"
    )
    return f"{record['id']} {progress}"


def stop_children(children):
    # Each lane has its own process group, including the training subprocess.
    for child in children:
        if child.poll() is None:
            try:
                os.killpg(child.pid, signal.SIGINT)
            except ProcessLookupError:
                pass
    deadline = time.monotonic() + 30
    while any(child.poll() is None for child in children) and time.monotonic() < deadline:
        time.sleep(0.2)
    for child in children:
        if child.poll() is None:
            try:
                os.killpg(child.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
    for child in children:
        try:
            child.wait(timeout=10)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.wait()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=HERE / "experiments.json")
    parser.add_argument("--hw2-root", type=Path, default=HERE.parent)
    parser.add_argument("--results-dir", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    options = parser.parse_args(argv)
    root = options.hw2_root.resolve()
    manifest_path = options.manifest.resolve()
    results = (options.results_dir or root / "experiment_results_cpu").resolve()
    manifest = runner.load_manifest(manifest_path)
    experiments = manifest["experiments"]
    if len(experiments) != 16:
        parser.error("This two-lane report orchestrator requires the 16-experiment manifest")
    expected_commands = {
        experiment["id"]: [sys.executable, "-u", "deep_rl/scripts/run_hw2.py"]
        + experiment["args"] + manifest.get("common_args", []) + ["--no_gpu"]
        for experiment in experiments
    }
    lanes = {}
    for offset, name in enumerate(("lane_a", "lane_b")):
        ids = [experiment["id"] for experiment in experiments[offset::2]]
        lanes[name] = {
            "directory": results / name,
            "ids": ids,
            "command": [sys.executable, "-u", str(HERE / "run_experiments.py"),
                "--hw2-root", str(root), "--manifest", str(manifest_path),
                "--results-dir", str(results / name), "--threads", "1", "--no-gpu",
                "--continue-on-error", "--only", *ids],
        }
    if options.dry_run:
        for name, lane in lanes.items():
            print(name + ": " + shlex.join(lane["command"]))
            for identity in lane["ids"]:
                print("  " + shlex.join(expected_commands[identity]))
        print("DRY RUN: two disjoint CPU lanes, eight experiments each; no training launched.")
        return 0

    # Verification must be available before any training is launched.
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator  # noqa: F401

    source_files = runner.source_inventory(root)
    context = {
        "source_fingerprint": runner.digest(source_files),
        "environment": runner.environment_inventory(),
        "thread_limits": {name: "1" for name in (
            "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
        )},
    }
    results.mkdir(parents=True, exist_ok=True)
    runner.write_json(results / "parallel_configuration.json", {
        "created_at": runner.utc_now(), "manifest_path": str(manifest_path),
        "source_files": source_files, **context,
        "lanes": {name: {"ids": lane["ids"], "command": lane["command"]} for name, lane in lanes.items()},
    })
    children = []
    streams = []
    announced = set()

    def snapshot(final=False):
        suites = {name: read_json(lane["directory"] / "suite.json") for name, lane in lanes.items()}
        result = merge_records(manifest, suites, context, expected_commands, final=final)
        result.update(source_files=source_files, manifest_path=str(manifest_path))
        runner.write_json(results / "suite.json", result)
        successful = [record for record in result["runs"] if record["status"] == "success"]
        print(f"[{time.strftime('%H:%M:%S')}] VERIFIED {len(successful)}/16", flush=True)
        for record in successful:
            if record["id"] not in announced:
                announced.add(record["id"])
                values = record["validation"].get("final_values", {})
                print(f"FINISHED {record['id']}: {json.dumps(values, sort_keys=True)}", flush=True)
        if not final:
            for name, lane in lanes.items():
                progress = active_progress(lane["directory"])
                if progress:
                    print(f"  {name}: {progress}", flush=True)
        if result["validation_errors"]:
            print("Validation: " + "; ".join(result["validation_errors"]), flush=True)
        return result

    interrupted = False
    try:
        for name, lane in lanes.items():
            lane["directory"].mkdir(parents=True, exist_ok=True)
            stream = (lane["directory"] / "runner_console.log").open("w", buffering=1)
            streams.append(stream)
            child = subprocess.Popen(lane["command"], cwd=root, env=os.environ.copy(),
                                     stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
            children.append(child)
            print(f"START {name}: {', '.join(lane['ids'])}; pid={child.pid}", flush=True)
        next_update = time.monotonic()
        while any(child.poll() is None for child in children):
            if time.monotonic() >= next_update:
                snapshot()
                next_update = time.monotonic() + 30
            time.sleep(1)
    except KeyboardInterrupt:
        interrupted = True
        print("Interrupt received; stopping both lanes and their training subprocesses.", flush=True)
        stop_children(children)
    except BaseException:
        stop_children(children)
        raise
    finally:
        for stream in streams:
            stream.close()
    result = snapshot(final=True)
    codes = {name: child.returncode for name, child in zip(lanes, children)}
    result["lane_returncodes"] = codes
    result["interrupted"] = interrupted
    if interrupted or any(code != 0 for code in codes.values()):
        result["all_complete"] = False
    runner.write_json(results / "suite.json", result)
    print(f"Lane exit codes: {codes}. Merged suite: {results / 'suite.json'}", flush=True)
    return 0 if result["all_complete"] else 130 if interrupted else 1


if __name__ == "__main__":
    raise SystemExit(main())
