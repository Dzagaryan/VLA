"""Slide figure: one real external frame and its three synthetic re-layouts (v2), the brightest complete example."""
import json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import frame_cache
frame_cache.patch()
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from PIL import Image, ImageDraw, ImageFont
S = "/storage/fish_vla/synth/relayout2_ext"; ROOT = "/storage/fish_vla/lerobot/things_v2"
m = json.load(open(S + ".json")); arr = np.memmap(S + ".u8", np.uint8, "r", shape=tuple(m["shape"]))
by = {}
for i, r in enumerate(m["rows"]):
    by.setdefault((r["ep"], r["frame"]), {})[r["v"]] = i
full = [(k, v) for k, v in by.items() if len(v) == 3]
best = max(full, key=lambda kv: np.mean([arr[i].mean() for i in kv[1].values()]))
(ep, fr), vs = best
ds = LeRobotDataset("local/things_v2", root=ROOT, video_backend="pyav")
st = int(ds.meta.episodes[ep]["dataset_from_index"])
orig = (ds[st + fr]["observation.images.ext"].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
font = ImageFont.truetype("/storage/fish_vla/venv/lib/python3.10/site-packages/matplotlib/mpl-data/fonts/ttf/DejaVuSans.ttf", 20)
tiles = [("recorded frame", orig)] + [(f"edited: command \"{m['rows'][vs[v]]['target']}\"", np.array(arr[vs[v]])) for v in range(3)]
out = Image.new("RGB", (448 * 2 + 12, (252 + 34) * 2 + 12), (255, 255, 255)); d = ImageDraw.Draw(out)
for j, (lab, im) in enumerate(tiles):
    x, y = (j % 2) * (448 + 12), (j // 2) * (252 + 34 + 12)
    d.text((x + 4, y + 6), lab, font=font, fill=(27, 36, 48)); out.paste(Image.fromarray(im), (x, y + 34))
out.save("/storage/fish_vla/viz/synth/synth_example.jpg", quality=92); print("episode", ep, "frame", fr, "split", m["rows"][vs[0]]["split"])
