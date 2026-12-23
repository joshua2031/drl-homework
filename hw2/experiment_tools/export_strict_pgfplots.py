"""Export the complete 18-run strict-command results without changing raw data."""
import argparse
import csv
import json
import shlex
from pathlib import Path

import export_pgfplots as pgf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    records = json.loads((args.results / "summary.json").read_text())
    commands = json.loads((args.results / "commands.json").read_text())
    if len(records) != 18 or len(commands) != 18:
        raise ValueError("All 18 fresh experiments are required")
    if len({r["id"] for r in records}) != 18:
        raise ValueError("Duplicate experiment records")
    converted = args.results / "pgfplots_input"
    (converted / "scalars").mkdir(parents=True, exist_ok=True)
    manifest = {"experiments": [], "common_args": []}
    summary = {"complete": True, "seed": 1, "runs": []}
    for r in records:
        if r["command"] not in commands:
            raise ValueError("Unrecognized command: " + r["id"])
        argv = shlex.split(r["command"])
        assert argv[:2] == ["python", "deep_rl/scripts/run_hw2.py"]
        assert not set(argv) & {"--seed", "--no_gpu", "--scalar_log_freq", "--video_log_freq"}
        name = argv[argv.index("--exp_name") + 1]
        n = int(argv[argv.index("-n") + 1])
        assert name == r["id"] and n == r["iterations"]
        manifest["experiments"].append({"exp_name": name, "args": argv[2:], "expected_iterations": n})
        with (args.results / "scalars" / (name + ".csv")).open() as f:
            rows = list(csv.DictReader(f))
        assert [int(row["iteration"]) for row in rows] == list(range(n))
        metrics = {}
        for column, tag, final_key in [("eval_return", pgf.EVAL_TAG, "final_return"),
                                       ("baseline_loss", pgf.BASELINE_TAG, "final_baseline_loss")]:
            if r[final_key] is None:
                continue
            values = [float(row[column]) for row in rows]
            assert values[-1] == r[final_key]
            path = converted / "scalars" / (name + "__" + tag.replace(" ", "_") + ".csv")
            with path.open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["iteration", "envsteps", "value"])
                for row, value in zip(rows, values):
                    w.writerow([row["iteration"], int(float(row["training_steps"])), value])
            metrics[tag] = {"count": n, "final": values[-1], "last_envsteps": r["training_steps"]}
        summary["runs"].append({"exp_name": name, "complete": True, "metrics": metrics})
    (converted / "summary.json").write_text(json.dumps(summary, indent=2))
    manifest_path = converted / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    pgf.COLOR_NAMES.append("hw2black")
    pgf.PREAMBLE += "\n" + r"\usepackage{float}"
    pgf.COLOR_DEFINITIONS += "\n" + r"\definecolor{hw2black}{HTML}{222222}"
    pgf.PANELS[2]["members"].append(("cheetah_baseline_na", "Baseline: 5 + NA", 4))
    pgf.PANELS[3]["members"].extend([
        ("cheetah_na", "No baseline + NA", 3),
        ("cheetah_baseline_na", "Baseline: 5 + NA", 4),
    ])
    original_panel = pgf.panel_tex
    original_caption = pgf.figure_caption
    original_figure = pgf.figure_tex

    def panel(*a, **kw):
        text = original_panel(*a, **kw)
        return (text.replace(r"width=\linewidth", r"width=0.94\linewidth")
                .replace("xlabel={Training environment steps}", r"xlabel={Training steps ($\times 10^5$)}")
                .replace("scaled x ticks=true", "scaled x ticks=base 10:-5,\nxtick scale label code/.code={}"))

    def caption(name, seed):
        if name != "figure2_halfcheetah":
            return original_caption(name, seed)
        return ("HalfCheetah baseline loss (left) and evaluation return (right). "
                "The original no-baseline and five-update baseline configurations are also run "
                "with advantage normalization (NA). A separate baseline comparison reduces "
                "updates from five to one, retaining baseline learning rate 0.01. "
                "All curves use the default seed 1 and raw unsmoothed logged values; "
                "the horizontal axis counts training environment steps.")

    def figure(*a, **kw):
        return original_figure(*a, **kw).replace(r"\begin{figure}[htbp]", r"\begin{figure}[H]")

    pgf.panel_tex, pgf.figure_caption, pgf.figure_tex = panel, caption, figure
    for p in pgf.export(converted, manifest_path, args.results / "pgfplots"):
        print(p)


if __name__ == "__main__":
    main()
