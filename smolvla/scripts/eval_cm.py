"""Plan error vs planning horizon for policies and simple baselines, with 95% bootstrap intervals over episodes.

Same start frames for every method (every --stride-th frame of each episode of the split). For each start the
method predicts H=50 future actions; compared with the demonstration:
  ee_mm     : gripper position error, mm (learned FK on joints, fk_mlp.pt; plans stay near the demo poses)
  joint_deg : mean absolute error over the 6 joints, deg
  grip_mm   : gripper opening error, mm
Per-step curves are averaged per episode first, then over episodes; intervals = bootstrap over episodes.
usage: venv/bin/python scripts/eval_cm.py [--split val] -> runs/horizon_<split>.json
"""
import argparse, glob, json, os, sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "2")))
import frame_cache

frame_cache.patch()
from baselines import load as load_arrays

ROOT = "/storage/fish_vla/lerobot/fish_wrist_v1"; H = 50
RUNS = {"smolvla_lora_vlm": "SmolVLA, LoRA VLM + expert", "smolvla_v3": "SmolVLA, expert-only",
        "smolvla_v4_reg": "SmolVLA, expert-only + regularisation", "smolvla_norobotpt": "SmolVLA, no robot pretraining"}


def best_ckpt(run):
    ev = glob.glob(f"/storage/fish_vla/runs/{run}/checkpoints/[0-9]*/eval_val.json")
    if not ev:
        return None
    b = min(ev, key=lambda f: json.load(open(f))["policy"]["joints_deg@50"])
    return os.path.join(os.path.dirname(b), "pretrained_model")


def load_fk():
    ck = torch.load("/storage/fish_vla/fk_mlp.pt")
    net = torch.nn.Sequential(torch.nn.Linear(12, 256), torch.nn.SiLU(), torch.nn.Linear(256, 256), torch.nn.SiLU(),
                              torch.nn.Linear(256, 256), torch.nn.SiLU(), torch.nn.Linear(256, 3))
    net.load_state_dict(ck["state_dict"]); net.eval()

    def fk(j):
        r = torch.deg2rad(torch.as_tensor(np.asarray(j), dtype=torch.float32))
        with torch.no_grad():
            return (net(torch.cat([torch.sin(r), torch.cos(r)], -1)) * ck["ys"] + ck["ym"]).numpy()
    return fk


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--split", default="val"); ap.add_argument("--stride", type=int, default=5)
    a = ap.parse_args()
    torch.manual_seed(0); rng = np.random.default_rng(0)
    sp = json.load(open(f"{ROOT}/splits.json")); arrays = load_arrays(); eps = sp[a.split]
    starts = {ep: list(range(0, len(arrays[ep][0]), a.stride)) for ep in eps}
    gt, mask = {}, {}
    for ep in eps:
        s, act = arrays[ep]; T = len(s)
        gt[ep] = np.stack([act[np.minimum(np.arange(t, t + H), T - 1)] for t in starts[ep]])
        mask[ep] = np.stack([np.arange(t, t + H) < T for t in starts[ep]])
    preds = {}
    # baselines
    bank_s, bank_a = [], []
    for ep in sp["train"]:
        s, act = arrays[ep]; T = len(s)
        for t in range(T):
            bank_s.append(s[t]); bank_a.append(act[np.minimum(np.arange(t, t + H), T - 1)])
    bank_s = np.array(bank_s); bank_a = np.array(bank_a); mu, sd = bank_s.mean(0), bank_s.std(0); bz = (bank_s - mu) / sd
    for name in ["hold still", "constant velocity", "nearest demo (5-NN)"]:
        preds[name] = {}
        for ep in eps:
            s = arrays[ep][0]; out = []
            for t in starts[ep]:
                if name == "hold still":
                    out.append(np.repeat(s[t][None], H, 0))
                elif name == "constant velocity":
                    out.append(s[t][None] + np.arange(1, H + 1)[:, None] * (s[t] - s[max(t - 1, 0)])[None])
                else:
                    nn = np.argsort(((bz - (s[t] - mu) / sd) ** 2).sum(1))[:5]
                    out.append(np.mean([bank_a[i] - bank_s[i][None] + s[t][None] for i in nn], 0))
            preds[name][ep] = np.stack(out)
    # policies
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from policy_io import load_policy
    ds = LeRobotDataset("local/fish_wrist_v1", root=ROOT, episodes=eps, video_backend="pyav")
    hf = ds.hf_dataset
    pos = {(int(e), int(f)): i for i, (e, f) in enumerate(zip(hf["episode_index"], hf["frame_index"]))}
    for run, label in RUNS.items():
        ck = best_ckpt(run)
        if ck is None:
            continue
        policy, pre, post = load_policy(ck)
        preds[label] = {}
        for ep in eps:
            items = [ds[pos[(ep, t)]] for t in starts[ep]]; out = []
            for b in range(0, len(items), 32):
                chunk = items[b:b + 32]
                batch = {"observation.images.wrist": torch.stack([it["observation.images.wrist"] for it in chunk]),
                         "observation.state": torch.stack([it["observation.state"] for it in chunk]),
                         "task": [it["task"] for it in chunk]}
                policy.reset()
                with torch.no_grad():
                    out.append(post(policy.predict_action_chunk(pre(batch)), batch["observation.state"]).float().cpu().numpy()[:, :H, :7])
            preds[label][ep] = np.concatenate(out)
        print("done", label, ck, flush=True)
        del policy; torch.cuda.empty_cache()
    fk = load_fk()
    gt_ee = {ep: fk(gt[ep][..., :6].reshape(-1, 6)).reshape(len(starts[ep]), H, 3) for ep in eps}
    res = {"split": a.split, "episodes": eps, "fps": 30, "H": H, "methods": {}}
    for name, pe in preds.items():
        per_ep = {"ee_mm": [], "joint_deg": [], "grip_mm": []}
        for ep in eps:
            p = pe[ep]; g = gt[ep]; m = mask[ep].astype(float)
            ee = np.linalg.norm(fk(p[..., :6].reshape(-1, 6)).reshape(p.shape[0], H, 3) - gt_ee[ep], axis=-1)
            jd = np.abs(p[..., :6] - g[..., :6]).mean(-1); gd = np.abs(p[..., 6] - g[..., 6])
            for k, v in (("ee_mm", ee), ("joint_deg", jd), ("grip_mm", gd)):
                per_ep[k].append((v * m).sum(0) / np.maximum(m.sum(0), 1))
        entry = {}
        for k, v in per_ep.items():
            v = np.array(v)  # [episodes, H]
            boot = np.array([v[rng.integers(0, len(v), len(v))].mean(0) for _ in range(2000)])
            entry[k] = {"mean": v.mean(0).tolist(), "lo": np.percentile(boot, 2.5, 0).tolist(),
                        "hi": np.percentile(boot, 97.5, 0).tolist(), "per_episode": v.tolist()}
        res["methods"][name] = entry
        print(name, "ee_mm at 10/25/50:", [round(entry["ee_mm"]["mean"][k - 1], 1) for k in (10, 25, 50)], flush=True)
    json.dump(res, open(f"/storage/fish_vla/runs/horizon_{a.split}.json", "w"))


if __name__ == "__main__":
    main()
