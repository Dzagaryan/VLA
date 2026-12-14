"""Command test on held-out synthetic re-layout frames (val/test rows of synth_build.py), plus a leak check.

leak: leave-one-episode-out 5-NN predicting the target from the positions of the three objects and the plate,
      one sample per (episode, variant); about 0.33 means the positions do not give the target away.
test: for each synthetic frame of the split, three plans with one shared start noise ("fish", "pig", "corn"), wrist
      image black (pre-grasp), external image = the synthetic image; the object each plan heads to is found with
      eval_core.choose against that image's object positions. Balanced accuracy over the three commands.
usage: venv/bin/python scripts/synth_eval.py --synth /storage/fish_vla/synth/relayout2_ext --ckpt <dir> --out <json>
       venv/bin/python scripts/synth_eval.py --synth ... --leak_only
"""
import argparse, json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "2")))
import frame_cache
frame_cache.patch()
from eval_core import load_fk, choose, OBJS, ROOT, REPO, EXT, DEV

ap = argparse.ArgumentParser()
ap.add_argument("--synth", required=True); ap.add_argument("--ckpt", default=""); ap.add_argument("--out", default="")
ap.add_argument("--splits", default="val,test"); ap.add_argument("--leak_only", action="store_true"); ap.add_argument("--batch", type=int, default=24)
a = ap.parse_args()
meta = json.load(open(a.synth + ".json")); rows = meta["rows"]
arr = np.memmap(a.synth + ".u8", np.uint8, "r", shape=tuple(meta["shape"]))
ITEMS = OBJS + ["plate"]

# leak check
seen = {}
for r in rows:
    seen.setdefault((r["ep"], r["v"]), r)
U = list(seen.values()); X = np.array([[c for k in ITEMS for c in u["xy"][k]] for u in U]); Y = np.array([u["target"] for u in U]); E = np.array([u["ep"] for u in U])
X = (X - X.mean(0)) / (X.std(0) + 1e-6); hit = []
for i in range(len(U)):
    d = ((X - X[i]) ** 2).sum(1); d[E == E[i]] = 1e18; nn = np.argsort(d)[:5]
    vals, cnt = np.unique(Y[nn], return_counts=True); hit.append(vals[cnt.argmax()] == Y[i])
out = {"synth": a.synth, "leak_knn5_acc": float(np.mean(hit)), "leak_n": len(U), "leak_majority": float(max(np.mean(Y == o) for o in OBJS))}
print("leak: 5-NN target accuracy from object+plate positions", round(out["leak_knn5_acc"], 3), "n", len(U), flush=True)
if a.leak_only:
    sys.exit(0)

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from policy_io import load_policy
policy, pre, post = load_policy(a.ckpt, device=DEV); H = policy.config.chunk_size
rep = {r["episode"]: r for r in json.load(open(f"{ROOT}/build_report.json"))}
tmpl = json.load(open(f"{ROOT}/splits.json"))["templates"][0]
ds = LeRobotDataset(REPO, root=ROOT, video_backend="pyav", delta_timestamps={"action": [k / 30 for k in range(H)]})
start = {int(e): int(ds.meta.episodes[int(e)]["dataset_from_index"]) for e in rep}
fk = load_fk()


def plans(items, task, noise):
    b = {k: (torch.stack([it[k] for it in items]) if torch.is_tensor(items[0][k]) else [it[k] for it in items]) for k in items[0]}
    b["task"] = [task] * len(items)
    obs = {k: v for k, v in b.items() if k not in ("action", "action_is_pad")}
    policy.reset()
    with torch.no_grad():
        p = policy.predict_action_chunk(pre(obs), noise=noise.to(DEV))
        return post(p, b["observation.state"]).float().cpu().numpy()[:, :H, :7]


for split in a.splits.split(","):
    R = [i for i, r in enumerate(rows) if r["split"] == split]
    hits = {c: [] for c in range(3)}; to_dest = []; spread = []
    for i0 in range(0, len(R), a.batch):
        idx = R[i0:i0 + a.batch]; items = []
        for i in idx:
            r = rows[i]; it = dict(ds[start[r["ep"]] + r["frame"]])
            it[EXT] = torch.from_numpy(np.ascontiguousarray(arr[i])).permute(2, 0, 1).float().div(255)
            it["observation.images.wrist"] = torch.zeros_like(it["observation.images.wrist"])
            items.append(it)
        g = torch.Generator().manual_seed(12345 + i0)
        noise = torch.randn(len(items), H, policy.config.max_action_dim, generator=g)
        ends = np.zeros((3, len(idx), 2))
        for c in range(3):
            pred = plans(items, tmpl.format(OBJS[c]), noise)
            for i, p in zip(idx, pred):
                r = rows[i]; n = min(H, rep[r["ep"]]["grasp_tick"] - r["frame"] + 1)
                path = fk(p[:n, :6])[:, :2]; ends[c, idx.index(i)] = path[-1]
                ch = choose(path, [r["xy"][k] for k in OBJS])
                hits[c].append(ch == c)
                if OBJS[c] != r["target"]:
                    to_dest.append(ch == OBJS.index(r["target"]))
        # mean distance between the plan ends of two commands (same noise), mm
        spread += list(np.mean([np.linalg.norm(ends[a_] - ends[b_], axis=1) for a_, b_ in ((0, 1), (0, 2), (1, 2))], axis=0))
    ba = float(np.mean([np.mean(hits[c]) for c in range(3)]))
    out[split] = {"n_frames": len(R), "balanced_acc": ba, "per_command": {OBJS[c]: float(np.mean(hits[c])) for c in range(3)},
                  "other_command_to_destination": float(np.mean(to_dest)) if to_dest else None,
                  "command_end_spread_mm": float(np.mean(spread))}
    print(split, out[split], flush=True)
if a.out:
    json.dump(out, open(a.out, "w"), indent=1)
