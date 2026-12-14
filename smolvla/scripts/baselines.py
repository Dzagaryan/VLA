"""Simple non-learned baselines on the same open-loop plan-error metric as eval_offline.py (CPU only).
  hold        : the arm stays where it is
  const_vel   : continue the current joint velocity (from the last 1/30 s)
  knn_replay  : nearest training frame by robot state (z-scored), replay its next H actions, shifted so that
                they start at the current state (state-only "nearest demonstration" policy)
  knn_replay_k5 : the same, averaged over the 5 nearest training frames
usage: venv/bin/python scripts/baselines.py [--split val]"""
import argparse, glob, json

import numpy as np
import pyarrow.parquet as pq

ROOT = "/storage/fish_vla/lerobot/fish_wrist_v1"; H = 50


def load():
    t = pq.read_table(sorted(glob.glob(f"{ROOT}/data/*/*.parquet"))).to_pandas()
    eps = {}
    for ep, g in t.groupby("episode_index"):
        g = g.sort_values("frame_index")
        eps[int(ep)] = (np.stack(g["observation.state"].values), np.stack(g["action"].values))
    return eps


def summarize(e, c):
    m = e / np.maximum(c, 1)
    return {f"joints_deg@{k}": float(m[:k, :6].mean()) for k in (1, 10, 50)} | \
           {f"gripper_mm@{k}": float(m[:k, 6].mean()) for k in (1, 10, 50)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--split", default="val"); ap.add_argument("--stride", type=int, default=5)
    a = ap.parse_args()
    sp = json.load(open(f"{ROOT}/splits.json")); eps = load()
    # training bank: state at t and the next H actions (padded with the last action)
    bank_s, bank_a = [], []
    for ep in sp["train"]:
        s, act = eps[ep]; T = len(s)
        for t in range(T):
            idx = np.minimum(np.arange(t, t + H), T - 1)
            bank_s.append(s[t]); bank_a.append(act[idx])
    bank_s = np.array(bank_s); bank_a = np.array(bank_a)
    mu, sd = bank_s.mean(0), bank_s.std(0); bank_z = (bank_s - mu) / sd
    names = ["hold", "const_vel", "knn_replay", "knn_replay_k5"]
    E = {n: np.zeros((H, 7)) for n in names}; C = np.zeros((H, 1))
    for ep in sp[a.split]:
        s, act = eps[ep]; T = len(s)
        for t in range(0, T, a.stride):
            n = min(H, T - t); gt = act[t:t + n]
            prev = s[max(t - 1, 0)]
            preds = {"hold": np.repeat(s[t][None], H, 0),
                     "const_vel": s[t][None] + np.arange(1, H + 1)[:, None] * (s[t] - prev)[None]}
            d = ((bank_z - (s[t] - mu) / sd) ** 2).sum(1)
            nn = np.argsort(d)[:5]
            preds["knn_replay"] = bank_a[nn[0]] - bank_s[nn[0]][None] + s[t][None]
            preds["knn_replay_k5"] = np.mean([bank_a[i] - bank_s[i][None] + s[t][None] for i in nn], 0)
            for k, p in preds.items():
                E[k][:n] += np.abs(p[:n] - gt)
            C[:n] += 1
    res = {k: summarize(E[k], C) for k in names}
    for k, v in res.items():
        print(f"{k:14s}", {kk: round(x, 2) for kk, x in v.items()})
    json.dump(res, open(f"/storage/fish_vla/runs/baselines_{a.split}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
