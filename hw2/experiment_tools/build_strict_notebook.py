"""Build the user-requested notebook with literal assignment training commands."""
import base64
import hashlib
import io
import json
from pathlib import Path
import shlex
import zipfile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiment_tools"
manifest = json.loads((OUT / "experiments.json").read_text())
experiments = manifest["experiments"]
extra = []
for original, name, label in [
    ("cheetah", "cheetah_na", "No baseline + NA"),
    ("cheetah_baseline", "cheetah_baseline_na", "Baseline: 5 steps + NA"),
]:
    e = json.loads(json.dumps(next(e for e in experiments if e["id"] == original)))
    e.update(id=name, exp_name=name, label=label)
    e["args"][e["args"].index("--exp_name") + 1] = name
    e["args"].insert(e["args"].index("--exp_name"), "-na")
    extra.append(e)
insert_at = next(i for i, e in enumerate(experiments) if e["id"] == "cheetah_baseline_bgs1") + 1
experiments[insert_at:insert_at] = extra
assert len(experiments) == 18
for e in experiments:
    e["command"] = "python deep_rl/scripts/run_hw2.py " + shlex.join(e["args"])
    assert not set(e["args"]) & {"--seed", "--no_gpu", "--scalar_log_freq", "--video_log_freq"}
commands = [e["command"] for e in experiments]
(OUT / "strict_assignment_commands.sh").write_text("\n\n".join(commands) + "\n")

analysis = r'''import csv, hashlib, json, math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
root = Path(__file__).resolve().parent
experiments = json.loads((root / "strict_manifest.json").read_text())["experiments"]
out = root / "strict_results"
(out / "scalars").mkdir(parents=True, exist_ok=True)
saved_hashes = json.loads((out / "source_hashes.json").read_text())
for rel, expected in saved_hashes.items():
    assert hashlib.sha256((root / rel).read_bytes()).hexdigest() == expected, rel
summary = []
series = {}
for e in experiments:
    env = e["args"][e["args"].index("--env_name") + 1]
    logs = list((root / "data").glob("q2_pg_" + e["exp_name"] + "_" + env + "_*"))
    assert len(logs) == 1, (e["id"], "Expected exactly one fresh run", logs)
    ea = EventAccumulator(str(logs[0]), size_guidance={"scalars": 0}).Reload()
    tags = ea.Tags()["scalars"]
    ret, steps = ea.Scalars("Eval_AverageReturn"), ea.Scalars("Train_EnvstepsSoFar")
    n = e["expected_iterations"]
    assert len(ret) == len(steps) == n, (e["id"], len(ret), len(steps), n)
    assert [v.step for v in ret] == list(range(n))
    assert [v.step for v in steps] == list(range(n))
    x, y = np.array([v.value for v in steps]), np.array([v.value for v in ret])
    assert np.isfinite(x).all() and np.isfinite(y).all() and (np.diff(x) > 0).all()
    mse = None
    if "--use_baseline" in e["args"]:
        tag = next(t for t in ("Baseline_Loss", "Baseline Loss") if t in tags)
        values = ea.Scalars(tag)
        assert [v.step for v in values] == list(range(n))
        mse = np.array([v.value for v in values])
        assert np.isfinite(mse).all()
    with (out / "scalars" / (e["id"] + ".csv")).open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["iteration", "training_steps", "eval_return", "baseline_loss"])
        for i in range(n):
            w.writerow([i, x[i], y[i], "" if mse is None else mse[i]])
    record = dict(id=e["id"], command=e["command"], logdir=str(logs[0]),
                  iterations=n, training_steps=float(x[-1]), final_return=float(y[-1]),
                  last10_mean=float(y[-10:].mean()), best_return=float(y.max()),
                  final_baseline_loss=None if mse is None else float(mse[-1]),
                  last10_baseline_loss=None if mse is None else float(mse[-10:].mean()))
    summary.append(record)
    series[e["id"]] = (x, y, mse)
    print(e["id"], "VERIFIED", "final=", round(y[-1], 2), "last10=", round(y[-10:].mean(), 2))
(out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
def panel(ax, entries, title, loss=False):
    for name, label in entries:
        x, y, mse = series[name]
        if loss and mse is None:
            continue
        ax.plot(x, mse if loss else y, label=label, linewidth=1.25)
    ax.set(title=title, xlabel="Training environment steps", ylabel="Baseline loss (MSE)" if loss else "Mean evaluation return")
    ax.grid(alpha=.2)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.21), ncol=2, frameon=False, fontsize=8)
def save(fig, name):
    fig.savefig(out / (name + ".png"), dpi=180, bbox_inches="tight")
    fig.savefig(out / (name + ".pdf"), bbox_inches="tight")
    plt.close(fig)
fig, axs = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
for ax, prefix, title in zip(axs, ["cartpole", "cartpole_lb"], ["CartPole: batch 1000", "CartPole: batch 4000"]):
    panel(ax, [(prefix+s, l) for s,l in [("","Vanilla PG"),("_rtg","RTG"),("_na","NA"),("_rtg_na","RTG + NA")]], title)
save(fig,"figure1_cartpole")
hc=[("cheetah","No baseline"),("cheetah_baseline","Baseline: 5 steps"),("cheetah_baseline_bgs1","Baseline: 1 step"),("cheetah_na","No baseline + NA"),("cheetah_baseline_na","Baseline: 5 steps + NA")]
fig,axs=plt.subplots(1,2,figsize=(11,4.5),layout="constrained")
panel(axs[0],hc,"HalfCheetah: baseline loss",loss=True)
panel(axs[1],hc,"HalfCheetah: evaluation return")
save(fig,"figure2_halfcheetah")
fig,ax=plt.subplots(figsize=(8,4.5),layout="constrained")
panel(ax,[("HumanoidStandup_lambda"+v,"lambda="+v) for v in ["0","0.95","1"]],"HumanoidStandup: GAE")
save(fig,"figure3_humanoid")
fig,ax=plt.subplots(figsize=(8,4.5),layout="constrained")
panel(ax,[("reacher","PG + GAE"),("reacher_ppo","PPO + GAE")],"Reacher: PG and PPO")
save(fig,"figure4_reacher")
print("ALL 18 RUNS VERIFIED. Raw scalars, summary, and figures:",out)
'''

files = {str(p.relative_to(ROOT)): p.read_bytes() for p in sorted((ROOT / "deep_rl").rglob("*.py"))}
for name in ("setup.py", "requirements.txt"):
    files[name] = (ROOT / name).read_bytes()
source_hashes = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
files["strict_manifest.json"] = json.dumps({"experiments": experiments}, indent=2).encode()
files["strict_analysis.py"] = analysis.encode()
buf = io.BytesIO()
with zipfile.ZipFile(buf,"w",zipfile.ZIP_DEFLATED) as z:
    for name,data in files.items():
        z.writestr(name,data)
blob = buf.getvalue()
payload = base64.b64encode(blob).decode()
sha = hashlib.sha256(blob).hexdigest()
restore = f'''# Restore current HW2 source without modifying the learner or training script.
import base64, hashlib, io, json, os, zipfile
from pathlib import Path
PROJECT = Path('/content/hw2_strict_20260926')
PROJECT.mkdir(exist_ok=True)
assert not (PROJECT / 'data').exists(), 'This is a fresh-run notebook. Preserve existing runs before rerunning setup.'
payload = base64.b64decode({payload!r})
assert hashlib.sha256(payload).hexdigest() == {sha!r}
with zipfile.ZipFile(io.BytesIO(payload)) as archive:
    archive.extractall(PROJECT)
os.chdir(PROJECT)
(PROJECT / 'strict_results').mkdir(exist_ok=True)
(PROJECT / 'strict_results/source_hashes.json').write_text(json.dumps({source_hashes!r}, indent=2))
(PROJECT / 'strict_results/source_bundle.zip').write_bytes(payload)
print('Restored unchanged learner source:', PROJECT)
'''
cells = []
def add(kind, source):
    c = {"cell_type": kind, "metadata": {}, "source": source.splitlines(keepends=True)}
    if kind == "code": c.update(execution_count=None, outputs=[])
    cells.append(c)
add("markdown", "# HW2: assignment commands, 18 fresh experiments\n\nRun the cells in order on a **T4 GPU** Colab runtime. The 18 training cells use literal `python deep_rl/scripts/run_hw2.py ...` commands, without appended seed, device, logging, or thread options. Commands run sequentially. The assignment defaults apply.\n\nHalfCheetah includes the two specified experiments, `-bgs 1`, and separate `-na` comparisons for no baseline and the default five-step baseline. All other training configurations match the assignment. Previous CPU results are kept separate.\n")
add("code", restore)
add("code", "%%bash\nset -e\napt-get update -qq\napt-get install -y -qq libosmesa6-dev libgl1 libglfw3 libgl1-mesa-dev libglew-dev patchelf ffmpeg swig\npip install -q uv\nuv venv --python 3.10 --clear /content/venv310\n")
add("code", '''# Environment setup from the provided hw2.ipynb.
import os
os.environ['VIRTUAL_ENV'] = '/content/venv310'
os.environ['PATH'] = '/content/venv310/bin:' + os.environ['PATH']
os.environ['MUJOCO_GL'] = 'egl'
!which python
!python -V
!uv pip install --python /content/venv310/bin/python -r requirements.txt
!uv pip install --python /content/venv310/bin/python -e .
!uv pip install --python /content/venv310/bin/python matplotlib
''')
add("code", '''# Read-only environment record; no thread limits or extra training flags.
import json, os, subprocess
from pathlib import Path
assert not any(k in os.environ for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']), 'A thread override is present. Use a fresh Colab runtime.'
check = subprocess.check_output(['python','-c','import torch; assert torch.cuda.is_available(), "Select a T4 GPU runtime"; print(torch.__version__); print(torch.cuda.get_device_name(0))'], text=True)
print(check)
Path('strict_results/environment.txt').write_text(check + subprocess.check_output(['uv','pip','freeze','--python','/content/venv310/bin/python'],text=True))
print('18 commands ready; no additional training arguments.')
''')
for i,e in enumerate(experiments,1):
    add("markdown", f'## {i}/18 — {e["id"]}\n')
    add("code", "%%bash\nset -e\n" + e["command"] + "\n")
add("markdown", "## Validate full histories and export results\n\nNo smoothing or seed selection. All 18 experiments must have complete finite histories.\n")
add("code", "%%bash\nset -e\npython strict_analysis.py\n")
add("code", '''from IPython.display import Image, display
from pathlib import Path
import shutil
for p in sorted(Path('strict_results').glob('figure*.png')):
    display(Image(filename=str(p)))
archive = shutil.make_archive('/content/HW2_strict_18', 'zip', str(PROJECT))
print('Results archive:', archive)
from google.colab import files
files.download(archive)
''')
notebook = {"cells": cells, "metadata": {"accelerator":"GPU", "colab":{"name":"HW2_strict_18.ipynb","gpuType":"T4"}, "kernelspec":{"display_name":"Python 3","name":"python3"}, "language_info":{"name":"python"}}, "nbformat":4,"nbformat_minor":0}
path = OUT / "HW2_strict_18.ipynb"
path.write_text(json.dumps(notebook,ensure_ascii=False,indent=1)+"\n")
print(path, path.stat().st_size)
print("Source bundle SHA256:",sha)
print("\n".join(commands))
