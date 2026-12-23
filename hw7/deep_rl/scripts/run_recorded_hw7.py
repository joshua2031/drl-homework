import json
import random
import sys
from pathlib import Path
import numpy as np
import torch
from PIL import Image, ImageDraw
from deep_rl.scripts import run_hw7 as hw

OriginalLogger = hw.Logger
class EvidenceLogger(OriginalLogger):
    def __init__(self, log_dir, *args, **kwargs):
        super().__init__(log_dir, *args, **kwargs)
        self.evidence_dir = Path(log_dir) / "evidence"
        self.evidence_dir.mkdir(parents=True, exist_ok=True)
    def log_scalar(self, scalar, name, step_):
        super().log_scalar(scalar, name, step_)
        with (self.evidence_dir / "scalars.jsonl").open("a") as f:
            f.write(json.dumps({"step": int(step_), "name": name, "value": float(scalar)})+"\n")
    def log_trajs_as_videos(self, trajs, step, max_videos_to_save=2, fps=10, video_title="video"):
        super().log_trajs_as_videos(trajs, step, max_videos_to_save, fps, video_title)
        for i, traj in enumerate(trajs[:max_videos_to_save]):
            frames = traj["image_obs"]
            stem = self.evidence_dir / f"eval_{step:03d}_{i}"
            imgs = [Image.fromarray(frame) for frame in frames]
            imgs[0].save(str(stem)+".gif", save_all=True, append_images=imgs[1:], duration=round(1000/fps), loop=0)
            np.savez_compressed(str(stem)+".npz", observation=traj["observation"], action=traj["action"], reward=traj["reward"], terminal=traj["terminal"])
            ids = np.linspace(0, len(imgs)-1, 6, dtype=int)
            w,h = imgs[0].size
            sheet = Image.new("RGB", (3*w,2*(h+24)), "white")
            draw = ImageDraw.Draw(sheet)
            for j,k in enumerate(ids):
                x,y=(j%3)*w,(j//3)*(h+24)
                sheet.paste(imgs[k], (x,y))
                draw.text((x+8,y+h+5), f"frame {k}, t={k/fps:.2f}s", fill="black")
            sheet.save(str(stem)+"_frames.png")

hw.Logger = EvidenceLogger
# This affects CPU scheduling only; all assignment hyperparameters remain unchanged.
torch.set_num_threads(1)
import comparison_aid
hw.main()
