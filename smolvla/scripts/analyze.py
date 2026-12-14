"""Analysis of a fine-tuned policy on held-out episodes (no robot needed).

--mode ablate : which inputs the policy uses. Open-loop plan error (6 joints, deg; gripper, mm) at horizon
                steps 1/10/50 when one input is replaced: black image, image from another episode, empty or
                wrong instruction, state set to the dataset mean, noisy state, stale image (0.1/0.3/0.5 s old).
--mode replan : pseudo closed loop. The policy plans from the recorded wrist image at time t and from its
                OWN state (the last executed action, i.e. perfect tracking assumed), executes n steps, replans.
                n in {1, 5, 10, 25, 50}, plus "ens" (replan every step, exponentially averaged overlapping
                plans, as in ACT) and "teacher" (open loop with the true state, n=10) for reference.
                Reports trajectory error vs the human, final pose error, and grasp / release timing.
Images are always the recorded ones: the camera does not follow the model's deviations (main limitation).

usage (inside amir_nas_gpu, cores 240-255):
  venv/bin/python scripts/analyze.py --ckpt runs/X/checkpoints/NNNNNN/pretrained_model --mode ablate --split val
"""
import argparse, json, os, sys, time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "2")))
import frame_cache

frame_cache.patch()

ROOT = "/storage/fish_vla/lerobot/fish_wrist_v1"
RENAME = {"observation.images.wrist": "observation.images.camera1"}
IMG = "observation.images.wrist"
GRIP_CLOSED_MM = 30.0


from policy_io import load_policy


def load_episodes(episodes):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    out = []
    for ep in episodes:
        ds = LeRobotDataset("local/fish_wrist_v1", root=ROOT, episodes=[ep], video_backend="pyav")
        items = [ds[i] for i in range(len(ds))]
        out.append({"ep": ep, "img": torch.stack([it[IMG] for it in items]),
                    "state": torch.stack([it["observation.state"] for it in items]),
                    "action": torch.stack([it["action"] for it in items]), "task": items[0]["task"],
                    "fps": ds.fps})
    return out


def predict(policy, pre, post, imgs, states, tasks, batch=32):
    H = policy.config.chunk_size
    res = []
    for s in range(0, len(imgs), batch):
        b = {IMG: imgs[s:s + batch], "observation.state": states[s:s + batch], "task": list(tasks[s:s + batch])}
        policy.reset()
        with torch.no_grad():
            res.append(post(policy.predict_action_chunk(pre(b)), states[s:s + batch]).float().cpu()[:, :H, :7])
    return torch.cat(res)


def chunk_err(pred, gt_actions, starts, H):
    """pred [N, H, 7] from start frames; gt_actions [T, 7] of the episode -> sum |err| [H, 7] and counts [H, 1]."""
    T = len(gt_actions)
    e = np.zeros((H, 7)); c = np.zeros((H, 1))
    for i, t in enumerate(starts):
        n = min(H, T - t)
        e[:n] += np.abs(pred[i, :n].numpy() - gt_actions[t:t + n].numpy())
        c[:n] += 1
    return e, c


def summarize(e, c):
    m = e / np.maximum(c, 1)
    # same convention as eval_offline.py: mean error over the first k steps of the plan
    return {f"joints_deg@{k}": float(m[:k, :6].mean()) for k in (1, 10, 50)} | \
           {f"gripper_mm@{k}": float(m[:k, 6].mean()) for k in (1, 10, 50)}


def ablate(policy, pre, post, eps, stride, rng, mean_state):
    H = policy.config.chunk_size
    variants = ["none", "black_image", "foreign_image", "empty_text", "wrong_text", "mean_state",
                "noisy_state_5deg", "stale_0.1s", "stale_0.3s", "stale_0.5s"]
    out = {}
    for v in variants:
        E = np.zeros((H, 7)); C = np.zeros((H, 1))
        for k, e in enumerate(eps):
            T = len(e["img"]); starts = list(range(0, T, stride))
            imgs = e["img"][starts].clone(); st = e["state"][starts].clone(); tasks = [e["task"]] * len(starts)
            if v == "black_image":
                imgs.zero_()
            elif v == "foreign_image":
                other = eps[(k + 1 + rng.integers(len(eps) - 1)) % len(eps)]
                imgs = other["img"][rng.integers(0, len(other["img"]), len(starts))]
            elif v == "empty_text":
                tasks = [""] * len(starts)
            elif v == "wrong_text":
                tasks = ["open the drawer and push the cup to the left"] * len(starts)
            elif v == "mean_state":
                st[:] = mean_state
            elif v == "noisy_state_5deg":
                st = st + torch.randn_like(st) * torch.tensor([5.0] * 6 + [5.0])
            elif v.startswith("stale_"):
                lag = int(round(float(v[6:-1]) * e["fps"]))
                imgs = e["img"][[max(0, t - lag) for t in starts]]
            pred = predict(policy, pre, post, imgs, st, tasks)
            de, dc = chunk_err(pred, e["action"], starts, H)
            E += de; C += dc
        out[v] = summarize(E, C)
        print(v, {k: round(x, 2) for k, x in out[v].items()}, flush=True)
    return out


def grip_events(g, fps):
    closed = g < GRIP_CLOSED_MM
    idx = np.where(closed)[0]
    if len(idx) == 0:
        return None, None
    grasp = idx[0]
    after = np.where(~closed[grasp:])[0]
    release = grasp + after[0] if len(after) else None
    return grasp / fps, (release / fps if release is not None else None)


def rollout(policy, pre, post, eps, mode):
    """All episodes in parallel; returns list of executed trajectories [T, 7]."""
    H = policy.config.chunk_size
    T_max = max(len(e["img"]) for e in eps)
    trajs = [torch.zeros(len(e["img"]), 7) for e in eps]
    cur = [e["state"][0].clone() for e in eps]
    n = H if mode == "teacher" else (1 if mode == "ens" else int(mode))
    if mode == "teacher":
        n = 10
    ens = [dict() for _ in eps]  # time -> list of (age, action)
    t = 0
    while t < T_max:
        act = [i for i, e in enumerate(eps) if t < len(e["img"])]
        imgs = torch.stack([eps[i]["img"][t] for i in act])
        st = torch.stack([eps[i]["state"][t] if mode == "teacher" else cur[i] for i in act])
        pred = predict(policy, pre, post, imgs, st, [eps[i]["task"] for i in act])
        for j, i in enumerate(act):
            T = len(eps[i]["img"])
            if mode == "ens":
                for k in range(min(H, T - t)):
                    ens[i].setdefault(t + k, []).append((k, pred[j, k]))
                cands = ens[i].pop(t)
                w = torch.tensor([np.exp(-0.01 * (len(cands) - 1 - q)) for q in range(len(cands))], dtype=torch.float32)
                a = (torch.stack([c[1] for c in cands]) * w[:, None]).sum(0) / w.sum()
                trajs[i][t] = a; cur[i] = a
            else:
                m = min(n, T - t)
                trajs[i][t:t + m] = pred[j, :m]
                cur[i] = pred[j, m - 1].clone()
        t += 1 if mode == "ens" else n
    return trajs


def load_fk():
    ck = torch.load("/storage/fish_vla/fk_mlp.pt", map_location="cpu")
    net = torch.nn.Sequential(torch.nn.Linear(12, 256), torch.nn.SiLU(), torch.nn.Linear(256, 256), torch.nn.SiLU(),
                              torch.nn.Linear(256, 256), torch.nn.SiLU(), torch.nn.Linear(256, 3))
    net.load_state_dict(ck["state_dict"]); net.eval()

    def fk(joints_deg):  # [N, 6] deg -> [N, 3] mm
        r = torch.deg2rad(torch.as_tensor(joints_deg, dtype=torch.float32))
        with torch.no_grad():
            return net(torch.cat([torch.sin(r), torch.cos(r)], -1)) * ck["ys"] + ck["ym"]
    return fk


GRASP_OK_MM, PLACE_OK_MM = 30.0, 50.0


def proxy_success(fk, gt, tr, fps):
    """Where the gripper closes / opens in the rollout vs in the demonstration (learned FK, mm)."""
    def events(g):
        closed = g < GRIP_CLOSED_MM
        idx = np.where(closed)[0]
        if len(idx) == 0:
            return None, None
        after = np.where(~closed[idx[0]:])[0]
        return idx[0], (idx[0] + after[0] if len(after) else None)
    gh, rh = events(gt[:, 6].numpy()); gm, rm = events(tr[:, 6].numpy())
    res = {"grasp_dist_mm": None, "place_dist_mm": None}
    if gh is not None and gm is not None:
        res["grasp_dist_mm"] = float((fk(tr[gm:gm + 1, :6]) - fk(gt[gh:gh + 1, :6])).norm())
    if rh is not None and rm is not None:
        res["place_dist_mm"] = float((fk(tr[rm:rm + 1, :6]) - fk(gt[rh:rh + 1, :6])).norm())
    return res


def replan(policy, pre, post, eps, modes):
    fk = load_fk()
    out = {}
    for mode in modes:
        t0 = time.time()
        trajs = rollout(policy, pre, post, eps, mode)
        err, fin, dg, dr, miss = [], [], [], [], 0
        gd, pd = [], []
        for e, tr in zip(eps, trajs):
            gt = e["action"]
            ps = proxy_success(fk, gt, tr, e["fps"]); gd.append(ps["grasp_dist_mm"]); pd.append(ps["place_dist_mm"])
            d = (tr - gt).abs()
            err.append(d.mean(0).numpy()); fin.append(d[-1].numpy())
            g_h, r_h = grip_events(gt[:, 6].numpy(), e["fps"]); g_m, r_m = grip_events(tr[:, 6].numpy(), e["fps"])
            if g_h is None or g_m is None:
                miss += 1; continue
            dg.append(abs(g_m - g_h))
            if r_h is not None and r_m is not None:
                dr.append(abs(r_m - r_h))
        err = np.mean(err, 0); fin = np.mean(fin, 0)
        out[mode] = {"traj_joints_deg": float(err[:6].mean()), "traj_gripper_mm": float(err[6]),
                     "final_joints_deg": float(fin[:6].mean()), "final_gripper_mm": float(fin[6]),
                     "grasp_time_err_s": float(np.mean(dg)) if dg else None,
                     "release_time_err_s": float(np.mean(dr)) if dr else None,
                     "episodes_without_grasp": miss,
                     "grasp_success": f"{sum(1 for d in gd if d is not None and d < GRASP_OK_MM)}/{len(eps)}",
                     "place_success": f"{sum(1 for d in pd if d is not None and d < PLACE_OK_MM)}/{len(eps)}",
                     "grasp_dist_mm_median": float(np.median([d for d in gd if d is not None])) if any(d is not None for d in gd) else None,
                     "place_dist_mm_median": float(np.median([d for d in pd if d is not None])) if any(d is not None for d in pd) else None,
                     "seconds": time.time() - t0}
        print(mode, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in out[mode].items()}, flush=True)
        if True:
            out[mode]["trajectories"] = {str(e["ep"]): tr.tolist() for e, tr in zip(eps, trajs)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--mode", choices=["ablate", "replan"], required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--modes", default="teacher,1,5,10,25,50,ens")
    a = ap.parse_args()
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    policy, pre, post = load_policy(a.ckpt)
    episodes = json.load(open(f"{ROOT}/splits.json"))[a.split]
    eps = load_episodes(episodes)
    stats = json.load(open(f"{ROOT}/meta/stats.json"))
    mean_state = torch.tensor(stats["observation.state"]["mean"], dtype=torch.float32)
    res = ablate(policy, pre, post, eps, a.stride, rng, mean_state) if a.mode == "ablate" else replan(policy, pre, post, eps, a.modes.split(","))
    out = a.out or os.path.join(os.path.dirname(a.ckpt.rstrip("/")), f"analysis_{a.mode}_{a.split}.json")
    json.dump({"ckpt": a.ckpt, "split": a.split, "episodes": episodes, "result": res}, open(out, "w"), indent=1)
    print("saved", out)


if __name__ == "__main__":
    main()
