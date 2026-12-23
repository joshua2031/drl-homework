#!/usr/bin/env python3
"""Export HW2's six unsmoothed TensorBoard plots and four report figures.

Run from hw2 after run_experiments.py:
    python experiment_tools/analyze_results.py

The provided deep_rl/scripts/parse_tensorboard.py is not modified. This reader
joins scalar series by their logged iteration keys, including non-unit logging
intervals. Exit code 2 means one or more required runs are missing/incomplete;
the summary and clearly marked provisional plots are still useful for inspection.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import shlex
import statistics
import sys
from datetime import datetime, timezone
from typing import Any


HW2_ROOT = Path(__file__).resolve().parents[1]
EVAL_TAG = "Eval_AverageReturn"
STEPS_TAG = "Train_EnvstepsSoFar"
BASELINE_TAG = "Baseline Loss"
SUCCESS_STATUSES = {"completed", "success", "succeeded"}
COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]

# Figure membership is explicit: similar experiment names never match by prefix.
PANELS = [
    {
        "name": "cartpole_small", "title": "CartPole: batch size 1,000",
        "tag": EVAL_TAG, "ylabel": "Mean evaluation return",
        "members": [("cartpole", "Vanilla PG", 0),
                    ("cartpole_rtg", "Reward-to-go", 1),
                    ("cartpole_na", "Normalized advantage", 2),
                    ("cartpole_rtg_na", "Reward-to-go + normalization", 3)],
    },
    {
        "name": "cartpole_large", "title": "CartPole: batch size 4,000",
        "tag": EVAL_TAG, "ylabel": "Mean evaluation return",
        "members": [("cartpole_lb", "Vanilla PG", 0),
                    ("cartpole_lb_rtg", "Reward-to-go", 1),
                    ("cartpole_lb_na", "Normalized advantage", 2),
                    ("cartpole_lb_rtg_na", "Reward-to-go + normalization", 3)],
    },
    {
        "name": "cheetah_baseline_loss", "title": "HalfCheetah: baseline fit",
        "tag": BASELINE_TAG, "ylabel": "Baseline loss (MSE)",
        "members": [("cheetah_baseline", "Baseline: 5 updates", 1),
                    ("cheetah_baseline_bgs1", "Baseline: 1 update", 2)],
    },
    {
        "name": "cheetah_return", "title": "HalfCheetah: policy performance",
        "tag": EVAL_TAG, "ylabel": "Mean evaluation return",
        "members": [("cheetah", "No baseline", 0),
                    ("cheetah_baseline", "Baseline: 5 updates", 1),
                    ("cheetah_baseline_bgs1", "Baseline: 1 update", 2)],
    },
    {
        "name": "humanoid_gae", "title": "HumanoidStandup: GAE comparison",
        "tag": EVAL_TAG, "ylabel": "Mean evaluation return",
        "members": [("HumanoidStandup_lambda0", r"$\lambda=0$", 0),
                    ("HumanoidStandup_lambda0.95", r"$\lambda=0.95$", 1),
                    ("HumanoidStandup_lambda1", r"$\lambda=1$", 2)],
    },
    {
        "name": "reacher_ppo", "title": "Reacher: PG and PPO",
        "tag": EVAL_TAG, "ylabel": "Mean evaluation return",
        "members": [("reacher", "PG + GAE", 0),
                    ("reacher_ppo", "PPO + GAE", 1)],
    },
]


def option_value(args: list[str], *names: str, default: Any = None) -> Any:
    for name in names:
        if name in args:
            return args[args.index(name) + 1]
    return default


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)
                    + "\n", encoding="utf-8")


def deduplicate_events(events: list[Any]) -> dict[int, Any]:
    """For restarts/duplicates use the latest wall-time record per iteration."""
    result: dict[int, Any] = {}
    for event in events:
        if event.step not in result or event.wall_time >= result[event.step].wall_time:
            result[event.step] = event
    return result


def align_events(metric_events: list[Any], envstep_events: list[Any]) -> tuple[list[dict], list[str]]:
    """Join metrics to environment steps by iteration, never by list position."""
    metrics = deduplicate_events(metric_events)
    envsteps = deduplicate_events(envstep_events)
    points, issues = [], []
    for iteration, event in sorted(metrics.items()):
        if iteration not in envsteps:
            issues.append(f"iteration {iteration}: missing {STEPS_TAG}")
            continue
        value = float(event.value)
        step = float(envsteps[iteration].value)
        if not math.isfinite(value) or not math.isfinite(step):
            issues.append(f"iteration {iteration}: non-finite scalar")
            continue
        if step < 0 or not step.is_integer():
            issues.append(f"iteration {iteration}: invalid environment step count {step}")
            continue
        points.append({"iteration": int(iteration), "envsteps": int(step),
                       "value": value, "wall_time": float(event.wall_time)})
    if any(right["envsteps"] <= left["envsteps"] for left, right in zip(points, points[1:])):
        issues.append("environment steps are not strictly increasing")
    return points, issues


def read_scalars(logdir: Path) -> tuple[dict[str, list[dict]], list[str]]:
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except ImportError as exc:
        raise RuntimeError("tensorboard is required; use the Colab experiment environment") from exc
    accumulator = EventAccumulator(str(logdir), size_guidance={"scalars": 0})
    accumulator.Reload()
    available = set(accumulator.Tags().get("scalars", []))
    if STEPS_TAG not in available:
        return {}, [f"missing required scalar {STEPS_TAG}"]
    series, issues = {}, []
    for tag in (EVAL_TAG, BASELINE_TAG):
        # tensorboardX sanitizes the source name "Baseline Loss" to
        # "Baseline_Loss". Preserve canonical keys/CSV filenames downstream.
        aliases = (tag, "Baseline_Loss") if tag == BASELINE_TAG else (tag,)
        actual_tag = next((alias for alias in aliases if alias in available), None)
        if actual_tag is None:
            continue
        series[tag], tag_issues = align_events(accumulator.Scalars(actual_tag),
                                              accumulator.Scalars(STEPS_TAG))
        issues.extend(f"{tag}: {issue}" for issue in tag_issues)
    return series, issues


def resolve_logdir(experiment: dict, record: dict | None, data_root: Path,
                   results_dir: Path) -> tuple[Path | None, list[str]]:
    args = experiment["args"]
    prefix = f"q2_pg_{experiment['exp_name']}_{option_value(args, '--env_name')}_"
    if record and record.get("logdir"):
        supplied = Path(record["logdir"])
        # An absolute Colab path may have moved with the downloaded result bundle.
        candidates = [supplied, results_dir / supplied, data_root / supplied.name]
        for path in candidates:
            if path.is_dir():
                if not path.name.startswith(prefix):
                    return None, [f"recorded logdir does not match exact experiment: {path}"]
                return path.resolve(), []
        return None, [f"recorded logdir not found: {supplied}"]
    matches = sorted(path for path in data_root.glob(prefix + "*") if path.is_dir())
    if len(matches) == 1:
        return matches[0].resolve(), []
    if len(matches) > 1:
        return None, ["ambiguous logdirs; choose an authoritative run in suite.json: "
                      + ", ".join(path.name for path in matches)]
    return None, ["no TensorBoard logdir found"]


def series_summary(points: list[dict], complete: bool, metric: str) -> dict[str, Any]:
    if not points:
        return {"count": 0, "latest": None, "final": None, "last10mean": None,
                "best": None, "best_envsteps": None}
    best = (min if metric == BASELINE_TAG else max)(points, key=lambda point: point["value"])
    return {
        "count": len(points),
        "latest": points[-1]["value"],
        "final": points[-1]["value"] if complete else None,
        "last10mean": statistics.fmean(point["value"] for point in points[-10:]),
        "last10_count": min(10, len(points)),
        "best": best["value"],
        "best_envsteps": best["envsteps"],
        "best_iteration": best["iteration"],
        "best_direction": "min" if metric == BASELINE_TAG else "max",
        "last_envsteps": points[-1]["envsteps"],
        "last_iteration": points[-1]["iteration"],
    }


def collect_run(experiment: dict, record: dict | None, data_root: Path,
                results_dir: Path, common_args: list[str]) -> dict[str, Any]:
    logdir, issues = resolve_logdir(experiment, record, data_root, results_dir)
    command = record.get("command") if record else None
    if not command:
        command = ["python", "deep_rl/scripts/run_hw2.py"] + experiment["args"] + common_args
    result = {
        "id": experiment["id"], "exp_name": experiment["exp_name"],
        "label": experiment.get("label", experiment["exp_name"]),
        "expected_iterations": experiment["expected_iterations"],
        "runner_status": record.get("status") if record else None,
        "logdir": str(logdir) if logdir else None, "command": command,
        "command_source": "runner record" if record and record.get("command") else "planned manifest",
        "series": {}, "issues": issues, "complete": False,
    }
    if logdir:
        try:
            result["series"], scalar_issues = read_scalars(logdir)
            result["issues"].extend(scalar_issues)
        except Exception as exc:
            result["issues"].append(f"cannot read TensorBoard: {type(exc).__name__}: {exc}")
    expected = int(experiment["expected_iterations"])
    scalar_freq = int(option_value(experiment["args"] + common_args,
                                   "--scalar_log_freq", default=1))
    expected_steps = set(range(0, expected, scalar_freq))
    required_tags = [EVAL_TAG]
    if "--use_baseline" in experiment["args"]:
        required_tags.append(BASELINE_TAG)
    for tag in required_tags:
        observed = {point["iteration"] for point in result["series"].get(tag, [])}
        missing = sorted(expected_steps - observed)
        unexpected = sorted(observed - expected_steps)
        if missing:
            result["issues"].append(f"{tag}: {len(missing)}/{len(expected_steps)} expected log points missing")
        if unexpected:
            result["issues"].append(f"{tag}: unexpected iterations {unexpected}")
    if record and record.get("status") not in SUCCESS_STATUSES:
        result["issues"].append(f"runner did not record success: {record.get('status')}")
    result["complete"] = not result["issues"]
    result["completion_evidence"] = "runner and log coverage" if record else "log coverage only"
    result["metrics"] = {
        tag: series_summary(result["series"].get(tag, []), result["complete"], tag)
        for tag in (EVAL_TAG, BASELINE_TAG)
    }
    return result


def save_raw_csv(runs: list[dict], output_dir: Path) -> None:
    directory = output_dir / "scalars"
    directory.mkdir(exist_ok=True)
    for run in runs:
        for tag, points in run["series"].items():
            path = directory / f"{run['exp_name']}__{tag.replace(' ', '_')}.csv"
            with path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=["iteration", "envsteps", "value", "wall_time"])
                writer.writeheader()
                writer.writerows(points)


def write_methods(runs: list[dict], summary: dict, output_dir: Path) -> None:
    complete = summary["complete"]
    text = ["# HW2 experiment provenance", "",
            f"Status: {'COMPLETE' if complete else 'INCOMPLETE — provisional results only'}.", "",
            "Curves show raw, unsmoothed `Eval_AverageReturn` or `Baseline Loss` against "
            "`Train_EnvstepsSoFar`. Evaluation return is the logged mean over evaluation "
            "trajectories at that iteration. Curves do not average across random seeds; "
            "no confidence bands are drawn. Environment steps count training samples as "
            "logged by the supplied runner and exclude evaluation samples.", "",
            "The summary's `final` is populated only for complete runs. `latest` is the "
            "last available logged value. `last10mean` is the arithmetic mean of up to "
            "the last ten logged evaluations, not a cross-seed mean. `best` is the maximum "
            "logged evaluation return (minimum for baseline loss); it is descriptive "
            "and was not used to select a different seed. Baseline loss is the value "
            "actually logged by the learner, not a separate held-out evaluation.", "",
            "HalfCheetah's additional experiment reduces baseline gradient steps from "
            "5 to 1 while holding the baseline learning rate at 0.01.", "",
            "## Runs and commands", ""]
    for run in runs:
        text.extend([f"### {run['exp_name']}", "",
                     f"Status: {'complete' if run['complete'] else 'incomplete'}. "
                     f"Completion evidence: {run['completion_evidence']}.", "",
                     f"Command source: {run['command_source']}.", "", "```bash",
                     shlex.join(run["command"]), "```", ""])
        if run["issues"]:
            text.extend(["- " + issue for issue in run["issues"]] + [""])
    (output_dir / "methods_and_commands.md").write_text("\n".join(text), encoding="utf-8")
    with (output_dir / "commands.sh").open("w", encoding="utf-8") as stream:
        stream.write("#!/usr/bin/env bash\n# Exported for provenance; run from hw2.\n")
        for run in runs:
            stream.write(f"\n# {run['exp_name']} ({run['command_source']})\n")
            stream.write(shlex.join(run["command"]) + "\n")


def draw_panel(ax: Any, panel: dict, lookup: dict[str, dict]) -> bool:
    incomplete, unavailable = False, []
    for name, label, color_index in panel["members"]:
        run = lookup.get(name)
        points = run["series"].get(panel["tag"], []) if run else []
        if not points:
            incomplete = True
            unavailable.append(label)
            continue
        if not run["complete"]:
            incomplete = True
            label += f" (partial, {len(points)} points)"
        ax.plot([point["envsteps"] for point in points],
                [point["value"] for point in points], label=label,
                color=COLORS[color_index], linewidth=1.2)
    ax.set_title(panel["title"] + (" [INCOMPLETE]" if incomplete else ""), pad=10)
    ax.set_xlabel("Training environment steps")
    ax.set_ylabel(panel["ylabel"])
    ax.grid(True, color="#D7DEE5", linewidth=0.55, alpha=0.75)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.ticklabel_format(axis="x", style="sci", scilimits=(0, 0), useMathText=True)
    if ax.lines:
        ax.legend(loc="best", frameon=True, framealpha=0.94, edgecolor="#D7DEE5",
                  fontsize=7.5)
        ax.margins(x=0.025)
    if unavailable:
        ax.text(0.02, 0.98, "Missing: " + ", ".join(unavailable), transform=ax.transAxes,
                ha="left", va="top", fontsize=7, color="#A32623", wrap=True,
                bbox={"facecolor": "white", "alpha": 0.9, "edgecolor": "none"})
    return incomplete


def render_figures(runs: list[dict], output_dir: Path) -> list[str]:
    # Avoid modifying a user's plotting environment or opening interactive windows.
    os.environ.setdefault("MPLCONFIGDIR", str(output_dir / ".matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9,
        "axes.titlesize": 10, "axes.labelsize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.dpi": 250, "figure.facecolor": "white",
    })
    lookup = {run["exp_name"]: run for run in runs}
    (output_dir / "panels").mkdir(exist_ok=True)
    generated = []

    def save(fig: Any, basename: Path) -> None:
        for extension in ("pdf", "png"):
            path = basename.with_suffix("." + extension)
            fig.savefig(path, bbox_inches="tight", pad_inches=0.08)
            generated.append(str(path.relative_to(output_dir)))
        plt.close(fig)

    for panel in PANELS:
        fig, ax = plt.subplots(figsize=(6.4, 4.0), layout="constrained")
        draw_panel(ax, panel, lookup)
        save(fig, output_dir / "panels" / panel["name"])

    groups = [
        ("figure1_cartpole", PANELS[:2]),
        ("figure2_halfcheetah", PANELS[2:4]),
        ("figure3_humanoid", PANELS[4:5]),
        ("figure4_reacher", PANELS[5:6]),
    ]
    for name, panels in groups:
        figure_size = (7.4, 3.35) if len(panels) == 2 else (6.4, 4.0)
        fig, axes = plt.subplots(1, len(panels), figsize=figure_size,
                                 squeeze=False, layout="constrained")
        for index, panel in enumerate(panels):
            draw_panel(axes[0, index], panel, lookup)
            if len(panels) == 2:
                axes[0, index].title.set_fontsize(9)
                legend = axes[0, index].get_legend()
                if legend:
                    for label in legend.get_texts():
                        label.set_fontsize(6.5)
        save(fig, output_dir / name)
    return generated


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, default=HW2_ROOT / "experiment_tools" / "experiments.json")
    parser.add_argument("--results-dir", type=Path, default=HW2_ROOT / "experiment_results")
    parser.add_argument("--data-root", type=Path, default=HW2_ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--no-plots", action="store_true", help="Export summary and raw CSV only.")
    args = parser.parse_args()
    output_dir = args.output_dir or args.results_dir / "analysis"
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = read_json(args.manifest)
    experiments = manifest["experiments"]
    names = [experiment["exp_name"] for experiment in experiments]
    required_names = {name for panel in PANELS for name, _, _ in panel["members"]}
    if set(names) != required_names or len(names) != len(set(names)):
        raise ValueError("Manifest must contain exactly the 16 unique required experiment names")
    suite_path = args.results_dir / "suite.json"
    suite = read_json(suite_path) if suite_path.is_file() else {}
    suite_runs = suite.get("runs", [])
    if isinstance(suite_runs, dict):
        suite_runs = list(suite_runs.values())
    records = {record["exp_name"]: record for record in suite_runs}
    runs = [collect_run(experiment, records.get(experiment["exp_name"]), args.data_root,
                        args.results_dir, manifest.get("common_args", []))
            for experiment in experiments]
    summary = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "complete": all(run["complete"] for run in runs),
        "completed_runs": sum(run["complete"] for run in runs),
        "expected_runs": len(experiments),
        "seed": manifest.get("seed"),
        "source_fingerprint": suite.get("source_fingerprint"),
        "method": {"x_axis": STEPS_TAG, "smoothing": "none", "seed_aggregation": "none",
                   "confidence_bands": "none", "last10mean": "last up to ten logged values",
                   "final": "last logged value only if all expected logs and runner status are complete"},
        "runs": [{key: value for key, value in run.items() if key != "series"} for run in runs],
        "figures": [], "plot_error": None,
    }
    save_raw_csv(runs, output_dir)
    write_methods(runs, summary, output_dir)
    if not args.no_plots:
        try:
            summary["figures"] = render_figures(runs, output_dir)
        except Exception as exc:
            summary["plot_error"] = f"{type(exc).__name__}: {exc}"
    write_json(output_dir / "summary.json", summary)
    print(f"Completed experiments: {summary['completed_runs']}/{summary['expected_runs']}")
    print(f"Summary: {output_dir / 'summary.json'}")
    for run in runs:
        if not run["complete"]:
            print(f"  INCOMPLETE {run['exp_name']}: {'; '.join(run['issues'])}")
    if summary["plot_error"]:
        print(f"Figure export failed: {summary['plot_error']}", file=sys.stderr)
        return 1
    return 0 if summary["complete"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
