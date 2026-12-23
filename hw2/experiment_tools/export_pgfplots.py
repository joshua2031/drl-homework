#!/usr/bin/env python3
"""Export complete HW2 CSV results as embedded, upload-free PGFPlots figures.

Each figure*.tex is a full figure environment suitable for \\input{...}. All
coordinates are embedded in the TeX text; no image or CSV upload is required.
The existing analysis script and course source files are not modified.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

from analyze_results import BASELINE_TAG, EVAL_TAG, HW2_ROOT, PANELS, option_value


PREAMBLE = r"\usepackage{pgfplots}" + "\n" + r"\pgfplotsset{compat=1.18}"
COLOR_NAMES = ["hw2blue", "hw2orange", "hw2green", "hw2purple"]
COLOR_DEFINITIONS = "\n".join([
    r"\definecolor{hw2blue}{HTML}{0072B2}",
    r"\definecolor{hw2orange}{HTML}{D55E00}",
    r"\definecolor{hw2green}{HTML}{009E73}",
    r"\definecolor{hw2purple}{HTML}{CC79A7}",
])
SHORT_LABELS = {
    "Vanilla PG": "Vanilla PG", "Reward-to-go": "RTG",
    "Normalized advantage": "NA", "Reward-to-go + normalization": "RTG + NA",
    "Baseline: 5 updates": "Baseline: 5 steps",
    "Baseline: 1 update": "Baseline: 1 step",
}
GROUPS = [
    ("figure1_cartpole", PANELS[:2], "fig:hw2-cartpole"),
    ("figure2_halfcheetah", PANELS[2:4], "fig:hw2-halfcheetah"),
    ("figure3_humanoid", PANELS[4:5], "fig:hw2-humanoid"),
    ("figure4_reacher", PANELS[5:6], "fig:hw2-reacher"),
]


def number(value: float | int) -> str:
    """Retain round-trip precision rather than rounding the measured curves."""
    return str(value) if isinstance(value, int) else format(value, ".17g")


def read_points(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if not {"iteration", "envsteps", "value"}.issubset(reader.fieldnames or []):
            raise ValueError(f"Required CSV columns are absent: {path}")
        points = []
        for row in reader:
            iteration = int(row["iteration"])
            envsteps = int(row["envsteps"])
            value = float(row["value"])
            if iteration < 0 or envsteps < 0 or not math.isfinite(value):
                raise ValueError(f"Invalid/non-finite measurement in {path}")
            points.append({"iteration": iteration, "envsteps": envsteps, "value": value})
    if not points:
        raise ValueError(f"Empty curve: {path}")
    if any(b["envsteps"] <= a["envsteps"] for a, b in zip(points, points[1:])):
        raise ValueError(f"Environment steps are not strictly increasing: {path}")
    return points


def load_complete_curves(analysis_dir: Path, manifest_path: Path) -> tuple[dict, dict]:
    """Validate every required curve before generating any TeX output."""
    summary = json.loads((analysis_dir / "summary.json").read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not summary.get("complete"):
        raise ValueError("summary.json does not certify all required experiments complete")
    experiments = {entry["exp_name"]: entry for entry in manifest["experiments"]}
    results = {entry["exp_name"]: entry for entry in summary["runs"]}
    names = {name for panel in PANELS for name, _, _ in panel["members"]}
    if set(experiments) != names or not names.issubset(results):
        raise ValueError("Manifest/summary must contain the 16 required experiments")
    curves = {}
    for panel in PANELS:
        for name, _, _ in panel["members"]:
            key = (name, panel["tag"])
            if key in curves:
                continue
            result = results[name]
            if not result.get("complete"):
                raise ValueError(f"Incomplete experiment: {name}")
            experiment = experiments[name]
            args = experiment["args"] + manifest.get("common_args", [])
            log_freq = int(option_value(args, "--scalar_log_freq", default=1))
            if log_freq <= 0:
                raise ValueError(f"Invalid logging frequency for {name}")
            expected = list(range(0, experiment["expected_iterations"], log_freq))
            path = analysis_dir / "scalars" / f"{name}__{panel['tag'].replace(' ', '_')}.csv"
            points = read_points(path)
            if [point["iteration"] for point in points] != expected:
                raise ValueError(f"Incomplete, duplicate, or reordered iteration coverage: {path}")
            metrics = result["metrics"][panel["tag"]]
            if (metrics["count"] != len(points)
                    or metrics["last_envsteps"] != points[-1]["envsteps"]
                    or metrics["final"] != points[-1]["value"]):
                raise ValueError(f"CSV and summary do not describe the same curve: {path}")
            if panel["tag"] == BASELINE_TAG and any(point["value"] < 0 for point in points):
                raise ValueError(f"Negative baseline MSE in {path}")
            curves[key] = points
    return curves, summary


def bounds(panel: dict, curves: dict) -> tuple[float, float, float]:
    points = [point for name, _, _ in panel["members"]
              for point in curves[(name, panel["tag"])]]
    low = min(point["value"] for point in points)
    high = max(point["value"] for point in points)
    pad = max((high - low) * 0.08, abs(high) * 0.02, 1.0)
    if panel["name"].startswith("cartpole"):
        # Shared interpretable scale across small/large batches; never clip data.
        all_cartpole = [point["value"] for other in PANELS[:2]
                        for name, _, _ in other["members"]
                        for point in curves[(name, other["tag"])]]
        low, high = min(0.0, min(all_cartpole) - 5.0), max(210.0, max(all_cartpole) + 5.0)
    elif panel["tag"] == BASELINE_TAG:
        low, high = 0.0, high + pad
    else:
        low, high = low - pad, high + pad
    return low, high, max(point["envsteps"] for point in points) * 1.025


def panel_tex(panel: dict, curves: dict, paired: bool) -> str:
    ymin, ymax, xmax = bounds(panel, curves)
    legend_cols = 2 if paired else len(panel["members"])
    # Width includes tick labels, allowing the TikZ picture to fit its minipage.
    options = [
        r"width=\linewidth", "height=" + ("5.4cm" if paired else "6.6cm"),
        r"font=\small", r"tick label style={font=\scriptsize}",
        r"label style={font=\small}", r"title style={font=\small}",
        "title={" + panel["title"] + "}",
        "xlabel={Training environment steps}", "ylabel={" + panel["ylabel"] + "}",
        "xmin=0", "xmax=" + number(xmax), "ymin=" + number(ymin), "ymax=" + number(ymax),
        "scaled x ticks=true", "scaled y ticks=true",
        r"tick scale binop=\times", "max space between ticks=40pt",
        "grid=major", "grid style={gray!25}", "axis line style={black!65}",
        "axis x line*=bottom", "axis y line*=left", "tick align=outside",
        "clip=true", "unbounded coords=jump", "legend columns=" + str(legend_cols),
        r"legend style={at={(0.5,-0.31)},anchor=north,font=\scriptsize,"
        r"draw=none,fill=none,/tikz/every even column/.append style={column sep=4pt}}",
    ]
    lines = [r"\begin{tikzpicture}", r"\begin{axis}[", ",\n".join(options), "]"]
    for name, label, color in panel["members"]:
        lines.extend([
            "% Raw logged values: " + name + " / " + panel["tag"],
            r"\addplot+[color=" + COLOR_NAMES[color] + r",mark=none,line width=0.7pt] coordinates {",
        ])
        lines.extend(f"({number(point['envsteps'])},{number(point['value'])})"
                     for point in curves[(name, panel["tag"])])
        lines.extend(["};", r"\addlegendentry{" + SHORT_LABELS.get(label, label) + "}"])
    lines.extend([r"\end{axis}", r"\end{tikzpicture}"])
    return "\n".join(lines)


def figure_caption(name: str, seed: int | None) -> str:
    details = {
        "figure1_cartpole": "CartPole learning curves for batch sizes 1,000 (left) and "
            "4,000 (right). RTG denotes reward-to-go; NA denotes advantage normalization.",
        "figure2_halfcheetah": "HalfCheetah baseline loss (left) and evaluation return "
            "(right). Baseline fitting uses five or one gradient steps per policy update, "
            "with baseline learning rate 0.01. The no-baseline run appears only in the return panel.",
        "figure3_humanoid": r"HumanoidStandup evaluation returns for GAE "
            r"$\lambda\in\{0,0.95,1\}$, holding all other hyperparameters fixed.",
        "figure4_reacher": "Reacher evaluation returns for PG and PPO, both with "
            "reward-to-go, a learned baseline, GAE, and normalized advantages. "
            "PPO uses four epochs and four minibatches.",
    }
    provenance = (f" Results use seed {seed}." if seed is not None else "")
    return (details[name] + provenance + " All curves show raw logged values without "
            "smoothing or cross-seed uncertainty bands; the horizontal axis counts training environment steps.")


def figure_tex(name: str, panels: list[dict], label: str, curves: dict, seed: int | None) -> str:
    lines = ["% Generated from verified complete HW2 scalar CSVs. Coordinates are embedded.",
             "% Required preamble: \\usepackage{pgfplots} \\pgfplotsset{compat=1.18}",
             r"\begingroup", COLOR_DEFINITIONS, r"\begin{figure}[htbp]", r"\centering"]
    paired = len(panels) == 2
    for index, panel in enumerate(panels):
        width = r"0.48\textwidth" if paired else r"0.98\textwidth"
        lines.extend([r"\begin{minipage}[t]{" + width + "}", r"\centering",
                      panel_tex(panel, curves, paired), r"\end{minipage}" + (r"\hfill" if index == 0 and paired else "")])
    lines.extend([r"\caption{" + figure_caption(name, seed) + "}",
                  r"\label{" + label + "}", r"\end{figure}", r"\endgroup", ""])
    result = "\n".join(lines)
    result.encode("ascii")  # Fail instead of emitting invisible Unicode substitutions.
    return result


def export(analysis_dir: Path, manifest_path: Path, output_dir: Path) -> list[Path]:
    curves, summary = load_complete_curves(analysis_dir, manifest_path)
    texts = [(name, figure_tex(name, panels, label, curves, summary.get("seed")))
             for name, panels, label in GROUPS]
    # Validation finishes before any output is created or replaced.
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, content in texts:
        path = output_dir / (name + ".tex")
        path.write_text(content, encoding="ascii")
        paths.append(path)
    standalone = "\n".join([
        r"\documentclass[10pt]{article}", r"\usepackage[margin=0.75in]{geometry}",
        PREAMBLE, r"\pagestyle{empty}", r"\begin{document}",
        *[r"\input{" + name + r".tex}\clearpage" for name, _ in texts],
        r"\end{document}", "",
    ])
    (output_dir / "all_figures_standalone.tex").write_text(standalone, encoding="ascii")
    readme = ("Required preamble:\n\n" + PREAMBLE + "\n\n"
              "Each figure1...figure4 snippet includes its figure environment, caption, "
              "and label. Paste the full text where the report's existing figure placeholder "
              "should be replaced; do not wrap it in another figure environment. "
              "Alternatively create these four .tex files in Overleaf and use \\input{filename.tex}. "
              "No images, external CSV files, shell escape, or TikZ externalization are required.\n\n"
              "all_figures_standalone.tex can be compiled from this directory with pdflatex. "
              "Every coordinate retains the raw CSV value; no smoothing, resampling, or "
              "uncertainty intervals are added. Baseline loss is shown on a linear scale.\n")
    (output_dir / "README.txt").write_text(readme, encoding="ascii")
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis-dir", type=Path, default=HW2_ROOT / "experiment_results" / "analysis")
    parser.add_argument("--manifest", type=Path, default=HW2_ROOT / "experiment_tools" / "experiments.json")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output_dir = args.output_dir or args.analysis_dir / "pgfplots"
    try:
        paths = export(args.analysis_dir, args.manifest, output_dir)
    except (ValueError, KeyError, OSError) as exc:
        parser.exit(2, f"PGFPlots export refused: {exc}\n")
    for path in paths:
        print(path)
    print("Required preamble:\n" + PREAMBLE)


if __name__ == "__main__":
    main()
