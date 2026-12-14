"""Lag between the external camera and the joint log: image motion energy vs joint speed, cross-correlated per episode.
usage: venv/bin/python scripts/sync_check.py 9,53,153,126"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import frame_cache
frame_cache.patch()
from lerobot.datasets.lerobot_dataset import LeRobotDataset
ROOT = "/storage/fish_vla/lerobot/things_v2"
ds = LeRobotDataset("local/things_v2", root=ROOT, video_backend="pyav")
for e in [int(x) for x in sys.argv[1].split(",")]:
    s0 = int(ds.meta.episodes[e]["dataset_from_index"]); T = int(ds.meta.episodes[e]["length"])
    ims, st = [], []
    for t in range(T):
        it = ds[s0 + t]; ims.append(it["observation.images.ext"].numpy()); st.append(it["observation.state"][:7].numpy())
    ims = np.stack(ims); st = np.stack(st)
    im_e = np.abs(np.diff(ims, axis=0)).mean(axis=(1, 2, 3)); jv = np.abs(np.diff(st[:, :6], axis=0)).sum(1)
    a = (im_e - im_e.mean()) / im_e.std(); b = (jv - jv.mean()) / jv.std()
    lags = range(-60, 61); cc = [np.mean(a[max(0, l):len(a) + min(0, l)] * b[max(0, -l):len(b) - max(0, l)]) for l in lags]
    best = list(lags)[int(np.argmax(cc))]
    print(f"ep {e}: T {T}, best lag {best} ticks ({best / 30:.2f} s; >0 = image changes after the joints), corr {max(cc):.2f}, corr at 0 {cc[60]:.2f}", flush=True)
