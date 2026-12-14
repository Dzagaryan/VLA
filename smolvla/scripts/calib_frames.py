"""Frames for a manual camera calibration: external image with a pixel grid + the gripper position from the
learned kinematics (robot xyz, mm). The gripper is then marked by hand on each frame and a 3x4 projection is fitted
(calib_fit.py), so plans can be drawn at their real height. usage: venv/bin/python scripts/calib_frames.py"""
import json, os, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import frame_cache
frame_cache.patch()
from eval_core import load_fk
ROOT = "/storage/fish_vla/lerobot/things_v2"; OUT = "/storage/fish_vla/viz/calib"; os.makedirs(OUT, exist_ok=True)
FONT = "/storage/fish_vla/venv/lib/python3.10/site-packages/matplotlib/mpl-data/fonts/ttf/DejaVuSans.ttf"
from lerobot.datasets.lerobot_dataset import LeRobotDataset
rep = {r["episode"]: r for r in json.load(open(f"{ROOT}/build_report.json"))}
ds = LeRobotDataset("local/things_v2", root=ROOT, video_backend="pyav")
fk = load_fk(); Z = 3
eps = [int(x) for x in sys.argv[1].split(",")] if len(sys.argv) > 1 else [9, 53, 153, 126]
meta = []
for e in eps:
    r = rep[e]; s0 = int(ds.meta.episodes[e]["dataset_from_index"]); T = r["frames"]
    g, rl = r["grasp_tick"], r["release_tick"]
    if os.environ.get("DENSE"):
        ticks = sorted(set([5, g // 3, 2 * g // 3, g, g + (rl - g) // 3, g + 2 * (rl - g) // 3, rl, min(T - 5, rl + 25)]))
    else:
        ticks = sorted(set([5, g // 2, g, (g + rl) // 2 if rl else T // 2, rl if rl else T - 5, min(T - 5, (rl or T) + 25)]))
    for t in ticks:
        it = ds[s0 + t]; x = it["observation.images.ext"].permute(1, 2, 0).numpy()
        x = (np.clip(x * (0.5 / max(x.mean(), 1e-3)), 0, 1) * 255).astype(np.uint8)
        im = Image.fromarray(x).resize((448 * Z, 252 * Z), Image.BICUBIC); d = ImageDraw.Draw(im); f = ImageFont.truetype(FONT, 14)
        for u in range(0, 449, 10):
            d.line([(u * Z, 0), (u * Z, 252 * Z)], fill=(255, 0, 0) if u % 50 == 0 else (255, 255, 0), width=1)
            if u % 50 == 0: d.text((u * Z + 2, 2), str(u), font=f, fill=(255, 0, 0))
        for v in range(0, 253, 10):
            d.line([(0, v * Z), (448 * Z, v * Z)], fill=(255, 0, 0) if v % 50 == 0 else (255, 255, 0), width=1)
            if v % 50 == 0: d.text((2, v * Z + 2), str(v), font=f, fill=(255, 0, 0))
        name = f"ep{e}_t{t}"; im.save(f"{OUT}/{name}.jpg", quality=88)
        xyz = fk(it["observation.state"][:6].numpy()[None])[0]
        meta.append({"name": name, "ep": e, "t": t, "xyz": [float(v) for v in np.ravel(xyz)], "grip": float(it["observation.state"][6])})
        print(name, np.round(np.ravel(xyz), 1), flush=True)
old = json.load(open(f"{OUT}/meta.json")) if os.path.exists(f"{OUT}/meta.json") else []
names = {m["name"] for m in meta}
json.dump([m for m in old if m["name"] not in names] + meta, open(f"{OUT}/meta.json", "w"), indent=1)
