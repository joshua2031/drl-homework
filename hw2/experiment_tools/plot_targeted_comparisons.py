"""Plot raw checkpoint episode averages from preserved Colab exports."""
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    root = Path(sys.argv[1])
    original = json.loads((root / "original_18_curves.json").read_text())
    new = json.loads((root / "completed_runs.json").read_text())
    records = {r["name"]: r for r in new["records"]}
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.7), constrained_layout=True)
    groups = [
        ("CartPole: batch 1000, RTG + NA", "cartpole_rtg_na", "cartpole_rtg_na_lr", 200),
        ("CartPole: batch 4000, RTG + NA", "cartpole_lb_rtg_na", "cartpole_lb_rtg_na_lr", 200),
        ("HalfCheetah: baseline, 5 updates", "cheetah_baseline", "cheetah_baseline_", 300),
    ]
    for ax, (title, old_name, prefix, target) in zip(axes, groups):
        points = original[old_name]["points"]
        ax.plot([p["x"] for p in points], [p["y"] for p in points],
                label="Original assignment command", alpha=.7, linewidth=1.1)
        if target == 200:
            reference_name = "cartpole_lb_na" if "_lb_" in old_name else "cartpole_na"
            reference = original[reference_name]["points"]
            ax.plot([p["x"] for p in reference], [p["y"] for p in reference],
                    label="Original full-return + NA", color="gray", linestyle="--", linewidth=1)
        for name, data in new["scalars"].items():
            if not name.startswith(prefix):
                continue
            command = records[name]["command"].split()
            lr_flag = "-blr" if target == 300 else "-lr"
            lr = command[command.index(lr_flag) + 1]
            n = command[command.index("-n") + 1]
            label = f"{lr_flag} {lr}, -n {n}"
            if target == 300:
                actor_lr = command[command.index("-lr") + 1]
                label = f"-lr {actor_lr}, -blr {lr}, -n {n}"
            ax.plot(data["Train_EnvstepsSoFar"], data["Eval_AverageReturn"],
                    label=label, linewidth=1.25)
        ax.axhline(target, color="black", linestyle=":", linewidth=.9,
                   label=f"Reference: {target}")
        ax.set(title=title, xlabel="Training environment steps", ylabel="Eval_AverageReturn")
        ax.ticklabel_format(axis="x", style="sci", scilimits=(0, 0))
        ax.grid(alpha=.2)
        ax.legend(fontsize=8, loc="lower right")
    fig.suptitle("Each point is the evaluated episodes' average at that checkpoint (no temporal smoothing)")
    fig.savefig(root / "targeted_comparisons.png", dpi=170)
    fig.savefig(root / "targeted_comparisons.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
