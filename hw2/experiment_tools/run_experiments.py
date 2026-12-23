#!/usr/bin/env python3
"""Run and verify the HW2 experiment manifest without altering course code.

Only the standard library is imported for --dry-run. Actual runs require the
course dependencies and tensorboard. Successful matching runs are verified
again before reuse; partial, failed, or source-mismatched runs are never reused.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import shlex
import subprocess
import sys
import time
import uuid


HERE = Path(__file__).resolve().parent
DEFAULT_ROOT = HERE.parent
PACKAGES = ("numpy", "torch", "gymnasium", "mujoco", "tensorboard", "tensorboardX")


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def source_inventory(root):
    files = sorted((root / "deep_rl").rglob("*.py"))
    files += [p for p in (root / "requirements.txt", root / "setup.py") if p.is_file()]
    return {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in files
    }


def environment_inventory():
    versions = {}
    for package in PACKAGES:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return {
        "python": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "packages": versions,
    }


def load_manifest(path):
    manifest = json.loads(path.read_text())
    experiments = manifest["experiments"]
    ids = [experiment["id"] for experiment in experiments]
    if len(ids) != len(set(ids)):
        raise ValueError("Manifest experiment IDs must be unique")
    for experiment in experiments:
        if not experiment["id"] or any(c in experiment["id"] for c in "/\\"):
            raise ValueError("Experiment IDs must be safe directory names")
        if experiment["expected_iterations"] <= 0:
            raise ValueError("expected_iterations must be positive")
        args = experiment["args"]
        if args[args.index("--exp_name") + 1] != experiment["exp_name"]:
            raise ValueError("exp_name and --exp_name do not agree")
        nflag = "-n" if "-n" in args else "--n_iter"
        if int(args[args.index(nflag) + 1]) != experiment["expected_iterations"]:
            raise ValueError("expected_iterations and training command do not agree")
    return manifest


def verify_tensorboard(logdir, expected_iterations, use_baseline):
    """Check complete, finite scalar histories using iteration IDs, not positions."""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    accumulator = EventAccumulator(str(logdir), size_guidance={"scalars": 0})
    accumulator.Reload()
    expected_steps = list(range(expected_iterations))
    required = ["Eval_AverageReturn", "Train_EnvstepsSoFar"]
    if use_baseline:
        required.append("Baseline Loss")
    errors = []
    counts = {}
    final_values = {}
    scalar_tags = {}
    tags = accumulator.Tags().get("scalars", [])
    for tag in required:
        # tensorboardX.summary.scalar sanitizes spaces to underscores. Keep the
        # human-readable canonical key in reports while accepting either writer.
        aliases = (tag, "Baseline_Loss") if tag == "Baseline Loss" else (tag,)
        actual_tag = next((alias for alias in aliases if alias in tags), None)
        if actual_tag is None:
            errors.append(f"Missing TensorBoard scalar: {tag}")
            continue
        scalar_tags[tag] = actual_tag
        events = accumulator.Scalars(actual_tag)
        counts[tag] = len(events)
        if [event.step for event in events] != expected_steps:
            errors.append(f"{tag}: expected exactly iterations 0..{expected_iterations - 1}")
        if any(not math.isfinite(event.value) for event in events):
            errors.append(f"{tag}: non-finite value found")
        if events and math.isfinite(events[-1].value):
            final_values[tag] = events[-1].value
        if tag == "Train_EnvstepsSoFar":
            values = [event.value for event in events]
            if any(value <= 0 for value in values) or any(
                newer <= older for older, newer in zip(values, values[1:])
            ):
                errors.append("Train_EnvstepsSoFar is not strictly increasing and positive")
    return {
        "ok": not errors,
        "expected_iterations": expected_iterations,
        "scalar_counts": counts,
        "scalar_tags": scalar_tags,
        "final_values": final_values,
        "errors": errors,
    }


def safe_verify(logdir, experiment):
    try:
        return verify_tensorboard(
            logdir,
            experiment["expected_iterations"],
            "--use_baseline" in experiment["args"],
        )
    except Exception as exc:
        return {"ok": False, "errors": [f"{type(exc).__name__}: {exc}"]}


def find_success(results_dir, experiment, fingerprint):
    attempts = sorted((results_dir / "runs" / experiment["id"]).glob("*/metadata.json"))
    for path in reversed(attempts):
        try:
            record = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if record.get("status") != "success" or record.get("fingerprint") != fingerprint:
            continue
        validation = safe_verify(record["logdir"], experiment)
        if validation["ok"]:
            record["validation"] = validation
            record["reused"] = True
            return record
    return None


def log_directories(root, experiment):
    args = experiment["args"]
    env_name = args[args.index("--env_name") + 1]
    prefix = f"q2_pg_{experiment['exp_name']}_{env_name}_"
    data_dir = root / "data"
    return {path.resolve() for path in data_dir.glob(prefix + "*") if path.is_dir()}


def run_one(root, results_dir, experiment, command, fingerprint, env, context):
    attempt = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
    attempt_dir = results_dir / "runs" / experiment["id"] / attempt
    attempt_dir.mkdir(parents=True)
    stdout_path = attempt_dir / "stdout.log"
    metadata_path = attempt_dir / "metadata.json"
    record = {
        key: experiment[key]
        for key in ("id", "exp_name", "group", "label", "expected_iterations")
    }
    record.update(
        status="running", fingerprint=fingerprint, command=command,
        command_shell=shlex.join(command), cwd=str(root), started_at=utc_now(),
        metadata_path=str(metadata_path), stdout_path=str(stdout_path),
        logdir=None, reused=False, **context,
    )
    write_json(metadata_path, record)
    before = log_directories(root, experiment)
    started = time.monotonic()
    interrupted = False
    process = None
    try:
        with stdout_path.open("w", buffering=1) as output:
            output.write("Command: " + shlex.join(command) + "\n")
            output.flush()
            process = subprocess.Popen(command, cwd=root, env=env, stdout=output, stderr=subprocess.STDOUT)
            record["pid"] = process.pid
            write_json(metadata_path, record)
            record["returncode"] = process.wait()
    except KeyboardInterrupt:
        interrupted = True
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        record["returncode"] = process.returncode if process is not None else None
        record["error"] = "Interrupted by user or notebook runtime"
    except Exception as exc:
        record["returncode"] = None
        record["error"] = f"{type(exc).__name__}: {exc}"
    record["elapsed_seconds"] = round(time.monotonic() - started, 3)
    record["finished_at"] = utc_now()
    candidates = sorted(log_directories(root, experiment) - before)
    if len(candidates) == 1:
        record["logdir"] = str(candidates[0])
        record["validation"] = safe_verify(candidates[0], experiment)
    else:
        record["validation"] = {
            "ok": False,
            "errors": [f"Expected one new log directory; found {len(candidates)}"],
            "candidates": [str(candidate) for candidate in candidates],
        }
    record["status"] = (
        "interrupted" if interrupted else
        "success" if record["returncode"] == 0 and record["validation"]["ok"] else "failed"
    )
    write_json(metadata_path, record)
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=HERE / "experiments.json")
    parser.add_argument("--hw2-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--results-dir", type=Path, default=None)
    parser.add_argument("--only", nargs="+", help="Run these exact experiment IDs")
    parser.add_argument("--dry-run", action="store_true", help="Print commands; never launch training")
    parser.add_argument("--no-gpu", action="store_true", help="Pass --no_gpu to the original training script")
    parser.add_argument("--threads", type=int, default=1, help="CPU math-library thread limit (default: 1)")
    parser.add_argument("--continue-on-error", action="store_true")
    options = parser.parse_args(argv)
    root = options.hw2_root.resolve()
    results_dir = (options.results_dir or root / "experiment_results").resolve()
    manifest = load_manifest(options.manifest.resolve())
    experiments = manifest["experiments"]
    if options.threads < 1:
        parser.error("--threads must be positive")
    known_ids = {experiment["id"] for experiment in experiments}
    selected = set(options.only or known_ids)
    if selected - known_ids:
        parser.error("Unknown experiment IDs: " + ", ".join(sorted(selected - known_ids)))
    if not (root / "deep_rl/scripts/run_hw2.py").is_file():
        parser.error("--hw2-root must contain deep_rl/scripts/run_hw2.py")
    commands = {
        experiment["id"]: [sys.executable, "-u", "deep_rl/scripts/run_hw2.py"]
        + experiment["args"] + manifest.get("common_args", [])
        + (["--no_gpu"] if options.no_gpu else [])
        for experiment in experiments
    }
    if options.dry_run:
        for experiment in experiments:
            if experiment["id"] in selected:
                print(shlex.join(commands[experiment["id"]]))
        print(f"DRY RUN: {len(selected)} experiments; no training launched.")
        return 0

    # Fail before training if verification dependencies are unavailable.
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator  # noqa: F401

    sources = source_inventory(root)
    source_fingerprint = digest(sources)
    runtime = environment_inventory()
    thread_vars = {name: str(options.threads) for name in (
        "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
    )}
    env = os.environ.copy()
    env.update(thread_vars)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONPATH"] = str(root) + os.pathsep + env.get("PYTHONPATH", "")
    context = {"source_fingerprint": source_fingerprint, "environment": runtime, "thread_limits": thread_vars}
    fingerprints = {
        experiment["id"]: digest({"command": commands[experiment["id"]], **context})
        for experiment in experiments
    }
    suite = {
        "schema_version": 1, "created_at": utc_now(), "updated_at": utc_now(),
        "manifest_path": str(options.manifest.resolve()), "manifest": manifest,
        "source_fingerprint": source_fingerprint, "source_files": sources,
        "environment": runtime, "thread_limits": thread_vars, "runs": [],
    }
    records = {}
    for experiment in experiments:
        identity = experiment["id"]
        previous = find_success(results_dir, experiment, fingerprints[identity])
        records[identity] = previous or {
            **{key: experiment[key] for key in ("id", "exp_name", "group", "label", "expected_iterations")},
            "command": commands[identity], "fingerprint": fingerprints[identity], "status": "pending", "logdir": None,
        }

    def save_suite():
        suite["updated_at"] = utc_now()
        suite["runs"] = [records[experiment["id"]] for experiment in experiments]
        suite["all_complete"] = all(record["status"] == "success" for record in suite["runs"])
        write_json(results_dir / "suite.json", suite)

    save_suite()
    failed = False
    for experiment in experiments:
        identity = experiment["id"]
        if identity not in selected:
            continue
        if records[identity]["status"] == "success":
            print(f"SKIP {identity}: matching successful run verified", flush=True)
            continue
        if source_inventory(root) != sources:
            raise RuntimeError("Training source changed during the suite; stop and restart with a new fingerprint")
        print(f"START {identity} ({experiment['expected_iterations']} iterations)", flush=True)
        record = run_one(root, results_dir, experiment, commands[identity], fingerprints[identity], env, context)
        records[identity] = record
        save_suite()
        print(f"DONE {identity}: {record['status']} in {record['elapsed_seconds']:.1f}s; log={record['stdout_path']}", flush=True)
        if record["status"] != "success":
            failed = True
            print(json.dumps(record["validation"], ensure_ascii=False), flush=True)
            if record["status"] == "interrupted" or not options.continue_on_error:
                break
    complete_count = sum(record["status"] == "success" for record in records.values())
    print(f"Suite: {complete_count}/{len(experiments)} verified complete. Metadata: {results_dir / 'suite.json'}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
