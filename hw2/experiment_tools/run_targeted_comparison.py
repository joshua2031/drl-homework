"""Run explicitly listed HW2 comparisons without modifying the learner.

Run in the restored Colab project using its Python environment. Each subprocess
gets exactly the arguments listed in the manifest; all outputs are preserved.
"""
import concurrent.futures
import hashlib
import json
import math
from pathlib import Path
import shlex
import subprocess
import sys
import time

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def main():
    manifest = Path(sys.argv[1]).resolve()
    commands = json.loads(manifest.read_text())
    root = Path.cwd()
    out = root / "comparison_results"
    out.mkdir(exist_ok=True)
    expected = json.loads((root / "strict_results/source_hashes.json").read_text())

    def verify_source():
        for rel, digest in expected.items():
            assert hashlib.sha256((root / rel).read_bytes()).hexdigest() == digest, rel

    def run(command):
        verify_source()
        args = shlex.split(command)
        name = args[args.index("--exp_name") + 1]
        env = args[args.index("--env_name") + 1]
        count = int(args[args.index("-n") + 1])
        pattern = "q2_pg_" + name + "_" + env + "_*"
        assert not list((root / "data").glob(pattern)), "Existing run: " + name
        record = {"command": command, "name": name, "started_at": time.time(), "status": "running"}
        record_path = out / (name + ".json")
        record_path.write_text(json.dumps(record, indent=2))
        with (out / (name + ".stdout.txt")).open("w") as f:
            result = subprocess.run(args, stdout=f, stderr=subprocess.STDOUT, cwd=root)
        record.update(returncode=result.returncode, finished_at=time.time())
        if result.returncode:
            record["status"] = "failed"
            record_path.write_text(json.dumps(record, indent=2))
            raise RuntimeError(name + " failed; inspect preserved stdout")
        logs = list((root / "data").glob(pattern))
        assert len(logs) == 1, logs
        ea = EventAccumulator(str(logs[0]), size_guidance={"scalars": 0}).Reload()
        scalars = {}
        for tag in ea.Tags()["scalars"]:
            values = ea.Scalars(tag)
            steps = [v.step for v in values]
            assert steps == ([0] if tag == "Initial_DataCollection_AverageReturn" else list(range(count))), (name, tag, steps)
            assert all(math.isfinite(v.value) for v in values), (name, tag)
            scalars[tag] = [v.value for v in values]
        returns = scalars["Eval_AverageReturn"]
        target = 200 if env == "CartPole-v0" else 300
        passed = [v >= target if env == "CartPole-v0" else v > target for v in returns]
        trailing = 0
        for yes in reversed(passed):
            if not yes:
                break
            trailing += 1
        record.update(status="complete", logdir=str(logs[0]), iterations=count,
                      training_steps=scalars["Train_EnvstepsSoFar"][-1],
                      final_eval_return=returns[-1], best_eval_return=max(returns),
                      target=target, final_meets_target=passed[-1],
                      trailing_evaluations_meeting_target=trailing,
                      evaluations_meeting_target=sum(passed))
        verify_source()
        (out / (name + ".scalars.json")).write_text(json.dumps(scalars))
        record_path.write_text(json.dumps(record, indent=2))
        print(json.dumps(record), flush=True)
        return record

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(run, commands))
    (out / (manifest.stem + ".summary.json")).write_text(json.dumps(results, indent=2))
    print("ALL COMPARISONS VERIFIED", flush=True)


if __name__ == "__main__":
    main()
