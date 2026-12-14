"""Exploration for the synthetic re-layout data: start-pose spread, state-only target leak, sample wrist frames."""
import json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
torch.set_num_threads(2)
import frame_cache
frame_cache.patch()
from lerobot.datasets.lerobot_dataset import LeRobotDataset
ROOT = "/storage/fish_vla/lerobot/things_v2"
rep = {r["episode"]: r for r in json.load(open(f"{ROOT}/build_report.json"))}
ds = LeRobotDataset("local/things_v2", root=ROOT, video_backend="pyav")
start = {e: int(ds.meta.episodes[e]["dataset_from_index"]) for e in rep}
more = [e for e, r in rep.items() if r["group"] != "fish2cam" and not r["shifted"]]
P, S, Y = [], [], []
os.makedirs("/storage/fish_vla/viz/synth", exist_ok=True)
from PIL import Image
for i, e in enumerate(more):
    it = ds[start[e]]
    P.append(it["observation.ee_pose"].numpy()); S.append(it["observation.state"].numpy()); Y.append(rep[e]["object"])
    if i % 12 == 0:
        w = (it["observation.images.wrist"].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        x = (it["observation.images.ext"].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        Image.fromarray(np.concatenate([w, x], 1)).save(f"/storage/fish_vla/viz/synth/f0_{e}_{rep[e]['object']}.jpg")
P, S, Y = np.array(P), np.array(S), np.array(Y)
print("n", len(Y), "ee_pose start mean", P.mean(0).round(1), "sd", P.std(0).round(1))
# leave-one-out 5-NN on the start joint state
Z = (S - S.mean(0)) / (S.std(0) + 1e-6); acc = []
for i in range(len(Y)):
    d = ((Z - Z[i]) ** 2).sum(1); d[i] = 1e9; nn = np.argsort(d)[:5]
    vals, cnt = np.unique(Y[nn], return_counts=True); acc.append(vals[cnt.argmax()] == Y[i])
print("start-state kNN5 target accuracy", np.mean(acc).round(3), "majority", max(np.mean(Y == o) for o in set(Y)).round(3))
