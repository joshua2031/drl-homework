#!/usr/bin/env python3
"""Reverify finished CPU-lane runs after fixing TensorBoard baseline-tag aliases.

No training is launched and no per-attempt metadata is changed. The original
parallel configuration, exact commands, source/runtime/thread fingerprints, and
all TensorBoard histories must match. Only after all 16 runs pass is suite.json
replaced; the previous suite and a detailed repair audit are kept separately.
Run with the same Python executable used for training, after both lanes exit.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import uuid

import run_experiments as runner


HERE = Path(__file__).resolve().parent
REASON = ("The original checker required 'Baseline Loss', while tensorboardX "
          "sanitizes that scalar tag to 'Baseline_Loss'. Both names are now "
          "accepted; recorded measurements and learning code are unchanged.")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def verify_completed_suite(root, results, manifest_path):
    audit = {
        "schema_version": 1, "created_at": runner.utc_now(), "reason": REASON,
        "source": "https://github.com/lanpa/tensorboardX/blob/master/tensorboardX/summary.py",
        "all_complete": False, "errors": [], "attempts": [], "verified_runs": [],
        "original_metadata_modified": False, "learner_modified": False,
    }
    errors = audit["errors"]
    config_path = results / "parallel_configuration.json"
    suite_path = results / "suite.json"
    config = read_json(config_path)
    original_suite = read_json(suite_path)
    manifest = runner.load_manifest(manifest_path)
    audit["inputs"] = {str(path): sha256(path) for path in (config_path, suite_path, manifest_path)}
    audit["checker_source_sha256"] = sha256(HERE / "run_experiments.py")
    audit["repair_source_sha256"] = sha256(Path(__file__))
    experiments = manifest["experiments"]
    by_id = {experiment["id"]: experiment for experiment in experiments}
    if len(experiments) != 16 or len(by_id) != 16:
        errors.append("Expected exactly 16 unique experiments")
    if original_suite.get("manifest") != manifest:
        errors.append("Current manifest differs from the recorded parallel suite")
    if not original_suite.get("final_snapshot"):
        errors.append("Parallel runner has not written its final snapshot")
    lane_codes = original_suite.get("lane_returncodes")
    lanes = config.get("lanes", {})
    if not lanes or not isinstance(lane_codes, dict) or set(lane_codes) != set(lanes):
        errors.append("Final exit codes for all configured lanes are required")
    elif any(code not in (0, 1) for code in lane_codes.values()):
        errors.append("A lane was interrupted or terminated abnormally")
    if original_suite.get("interrupted") is not False:
        errors.append("Final suite does not certify an uninterrupted finish")
    context = {key: config[key] for key in ("source_fingerprint", "environment", "thread_limits")}
    if runner.digest(config["source_files"]) != context["source_fingerprint"]:
        errors.append("Recorded source inventory fingerprint is inconsistent")
    if runner.source_inventory(root) != config["source_files"]:
        errors.append("Current learner source differs from the original parallel configuration")
    if runner.environment_inventory() != context["environment"]:
        errors.append("Current Python/package environment differs from the original configuration")
    for key, value in context.items():
        if original_suite.get(key) != value:
            errors.append(f"Parallel suite differs from configuration: {key}")
    expected_threads = {name: "1" for name in (
        "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
    )}
    if context["thread_limits"] != expected_threads:
        errors.append("Recorded CPU thread limits are not the configured one-thread setting")
    assigned = [identity for lane in lanes.values() for identity in lane["ids"]]
    if len(assigned) != 16 or set(assigned) != set(by_id):
        errors.append("Lane IDs are not a disjoint, complete partition of all 16 experiments")
    python = context["environment"]["python_executable"]
    commands = {
        identity: [python, "-u", "deep_rl/scripts/run_hw2.py"] + experiment["args"]
        + manifest.get("common_args", []) + ["--no_gpu"]
        for identity, experiment in by_id.items()
    }
    candidates = {identity: [] for identity in by_id}
    for lane_name, lane in lanes.items():
        if Path(lane_name).name != lane_name:
            errors.append(f"Invalid lane directory name: {lane_name}")
            continue
        recorded_command = lane["command"]
        # The orchestrator's lane command is itself part of the original record.
        checks = {
            "--threads": "1", "--hw2-root": str(root),
            "--manifest": str(manifest_path), "--results-dir": str(results / lane_name),
        }
        if not recorded_command or recorded_command[0] != python or "--no-gpu" not in recorded_command:
            errors.append(f"{lane_name}: unexpected original lane command")
        for flag, expected in checks.items():
            if flag not in recorded_command or recorded_command[recorded_command.index(flag) + 1] != expected:
                errors.append(f"{lane_name}: original lane {flag} does not match")
        if "--only" not in recorded_command or recorded_command[recorded_command.index("--only") + 1:] != lane["ids"]:
            errors.append(f"{lane_name}: original --only selection does not match configured IDs")
        for path in sorted((results / lane_name / "runs").glob("*/*/metadata.json")):
            record = read_json(path)
            identity = record.get("id")
            evidence = {"metadata_path": str(path), "sha256": sha256(path),
                        "id": identity, "previous_status": record.get("status"),
                        "returncode": record.get("returncode"),
                        "previous_validation": record.get("validation")}
            audit["attempts"].append(evidence)
            if identity not in by_id:
                errors.append(f"{path}: unknown experiment ID {identity!r}")
                continue
            if identity not in lane["ids"]:
                errors.append(f"{identity}: metadata is in the wrong CPU lane")
            if record.get("status") == "running":
                errors.append(f"{identity}: a run is still marked running")
            if record.get("returncode") == 0:
                candidates[identity].append((lane_name, path, record, evidence))
    selected = []
    for identity, experiment in by_id.items():
        matches = candidates[identity]
        if len(matches) != 1:
            errors.append(f"{identity}: expected exactly one returncode=0 attempt, found {len(matches)}")
            continue
        lane, path, record, evidence = matches[0]
        issues = []
        if record.get("status") not in ("failed", "success") or not record.get("finished_at"):
            issues.append("attempt is not a finished successful/validation-failed process")
        for key in ("id", "exp_name", "expected_iterations", "group", "label"):
            if record.get(key) != experiment[key]:
                issues.append(f"experiment identity mismatch: {key}")
        for key, expected in context.items():
            if record.get(key) != expected:
                issues.append(f"context mismatch: {key}")
        if record.get("command") != commands[identity]:
            issues.append("command mismatch")
        expected_fingerprint = runner.digest({"command": commands[identity], **context})
        if record.get("fingerprint") != expected_fingerprint:
            issues.append("command/context fingerprint mismatch")
        if record.get("cwd") != str(root):
            issues.append("training working directory mismatch")
        if Path(record.get("metadata_path", "")).resolve() != path.resolve():
            issues.append("recorded metadata path mismatch")
        logdir = Path(record.get("logdir") or "")
        env_name = experiment["args"][experiment["args"].index("--env_name") + 1]
        prefix = f"q2_pg_{experiment['exp_name']}_{env_name}_"
        if not logdir.is_dir() or logdir.resolve().parent != (root / "data").resolve() or not logdir.name.startswith(prefix):
            issues.append("log directory is missing or does not match the exact experiment")
        evidence["fingerprint_expected"] = expected_fingerprint
        evidence["mismatches"] = issues
        if issues:
            errors.append(f"{identity}: " + "; ".join(issues))
            continue
        validation = runner.safe_verify(logdir, experiment)
        evidence["new_validation"] = validation
        if not validation.get("ok"):
            errors.append(f"{identity}: revalidation failed: {validation.get('errors')}")
            continue
        corrected = dict(record)
        corrected.update(status="success", lane=lane, validation=validation,
                         revalidated_at=audit["created_at"], previous_status=record["status"],
                         previous_validation=record.get("validation"), revalidation_reason=REASON)
        selected.append(corrected)
        audit["verified_runs"].append(identity)
    # Detect concurrent modifications; original per-attempt metadata is never rewritten.
    for evidence in audit["attempts"]:
        if sha256(evidence["metadata_path"]) != evidence["sha256"]:
            errors.append(f"Metadata changed during verification: {evidence['metadata_path']}")
    for path, original_hash in audit["inputs"].items():
        if sha256(path) != original_hash:
            errors.append(f"Input changed during verification: {path}")
    complete = len(selected) == 16 and not errors
    audit["all_complete"] = complete
    corrected_suite = None
    if complete:
        corrected_suite = dict(original_suite)
        corrected_suite.update(
            runs=selected, all_complete=True, updated_at=audit["created_at"],
            validation_errors=[], previous_validation_errors=original_suite.get("validation_errors", []),
            revalidation_reason=REASON, revalidated_at=audit["created_at"],
            original_lane_returncodes=original_suite["lane_returncodes"],
        )
    return audit, corrected_suite


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hw2-root", type=Path, default=HERE.parent)
    parser.add_argument("--results-dir", type=Path)
    parser.add_argument("--manifest", type=Path, default=HERE / "experiments.json")
    options = parser.parse_args()
    root = options.hw2_root.resolve()
    results = (options.results_dir or root / "experiment_results_cpu").resolve()
    manifest = options.manifest.resolve()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
    audit_path = results / ("tag_repair_audit_" + stamp + ".json")
    try:
        audit, corrected = verify_completed_suite(root, results, manifest)
    except Exception as exc:
        audit = {"schema_version": 1, "created_at": runner.utc_now(), "reason": REASON,
                 "all_complete": False, "errors": [f"{type(exc).__name__}: {exc}"],
                 "original_metadata_modified": False, "learner_modified": False}
        corrected = None
    if corrected is not None:
        previous_path = results / ("suite_before_tag_repair_" + stamp + ".json")
        original_bytes = (results / "suite.json").read_bytes()
        previous_path.write_bytes(original_bytes)
        corrected["tag_repair_audit"] = str(audit_path)
        corrected["previous_suite_backup"] = str(previous_path)
        audit["previous_suite_backup"] = str(previous_path)
        audit["new_suite_path"] = str(results / "suite.json")
        runner.write_json(audit_path, audit)
        runner.write_json(results / "suite.json", corrected)
        print(f"REPAIRED: all 16 runs independently reverified; {results / 'suite.json'}")
        print(f"Original attempt metadata preserved. Audit: {audit_path}")
        return 0
    runner.write_json(audit_path, audit)
    print("REPAIR REFUSED: original suite and all attempt metadata left unchanged.")
    for error in audit["errors"]:
        print("  " + error)
    print(f"Audit: {audit_path}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
