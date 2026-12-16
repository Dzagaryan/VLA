"""Two-camera vs wrist-only SmolVLA on the same recordings, team metric at 100 ms, per recording.

Mirrors the teammates' camera20 check for OpenVLA: each recording weighted equally, paired Wilcoxon test,
paired bootstrap interval of the mean difference, wins = recordings where the two-camera model has the lower error.
usage: DATASET_ROOT=.../team_paired-both python cam_pair_100ms.py --wrist CKPT --both CKPT --splits val test --out F
"""
import argparse, json, os, sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "2")))
import frame_cache

frame_cache.patch()

ROOT = os.environ["DATASET_ROOT"]
REPO = "local/" + os.path.basename(ROOT.rstrip("/"))
K100 = 2  # action[k] = state(t + (k+1)/30): index 2 is +100 ms


def per_episode(ckpt, episodes):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from policy_io import load_policy

    torch.manual_seed(0)
    policy, pre, post = load_policy(ckpt)
    H = policy.config.chunk_size
    ds = LeRobotDataset(REPO, root=ROOT, episodes=episodes, video_backend="pyav",
                        delta_timestamps={"action": [k / 30 for k in range(H)]})
    dl = torch.utils.data.DataLoader(ds, batch_size=32, num_workers=2, shuffle=False)
    s, n = {}, {}
    for b in dl:
        gt = b["action"].numpy().astype(np.float64)[:, K100, :6]
        ok = ~b["action_is_pad"].numpy()[:, K100]
        obs = {k: v for k, v in b.items() if k not in ("action", "action_is_pad")}
        policy.reset()
        with torch.no_grad():
            p = post(policy.predict_action_chunk(pre(obs)), b["observation.state"]).float().cpu().numpy()
        e = np.radians(np.abs(p[:, K100, :6].astype(np.float64) - gt)).mean(1)  # mean over six joints, rad
        for ep, v, o in zip(b["episode_index"].numpy(), e, ok):
            if o:
                s[int(ep)] = s.get(int(ep), 0.0) + v; n[int(ep)] = n.get(int(ep), 0) + 1
    del policy; torch.cuda.empty_cache()
    return {ep: s[ep] / n[ep] for ep in s}, n


def wilcoxon_p(d):
    """Exact two-sided Wilcoxon signed-rank p (zeros dropped, tied ranks averaged; exact DP over doubled ranks)."""
    d = np.asarray([x for x in d if x != 0]); n = len(d)
    order = np.argsort(np.abs(d)); r = np.empty(n); a = np.abs(d)[order]; i = 0
    while i < n:
        j = i
        while j + 1 < n and a[j + 1] == a[i]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2 + 1; i = j + 1
    r2 = np.round(2 * r).astype(int); wplus = int(r2[d > 0].sum()); tot = int(r2.sum())
    cnt = np.zeros(tot + 1); cnt[0] = 1
    for x in r2:
        cnt[x:] = cnt[x:] + cnt[:-x].copy() if x > 0 else cnt
    cnt /= cnt.sum()
    lo = cnt[:min(wplus, tot - wplus) + 1].sum()
    return float(min(1.0, 2 * lo))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wrist", required=True); ap.add_argument("--both", required=True)
    ap.add_argument("--splits", nargs="+", default=["val", "test"]); ap.add_argument("--out", required=True)
    a = ap.parse_args()

    sp = json.load(open(f"{ROOT}/splits.json"))
    part = {ep: s for s in a.splits for ep in sp[s]}
    eps = sorted(part)
    w, nfr = per_episode(a.wrist, eps)
    b, _ = per_episode(a.both, eps)
    eps = [e for e in eps if e in w and e in b]
    wa = np.array([w[e] for e in eps]) * 1000; ba = np.array([b[e] for e in eps]) * 1000  # mrad
    d = wa - ba  # > 0: two cameras better
    rng = np.random.default_rng(42)
    boot = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(100000)]

    def block(mask):
        dd = d[mask]
        return {"recordings": int(mask.sum()), "wrist_mrad": float(wa[mask].mean()), "both_mrad": float(ba[mask].mean()),
                "gain": float(1 - ba[mask].mean() / wa[mask].mean()), "wins": int((dd > 0).sum()),
                "mean_diff_mrad": float(dd.mean()),
                "wilcoxon_p": wilcoxon_p(dd) if len(dd) > 5 else None}

    res = {"dataset": ROOT, "wrist": a.wrist, "both": a.both, "frames": int(sum(nfr[e] for e in eps)),
           "all": block(np.ones(len(eps), bool)), "boot95_mean_diff_mrad": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
           "by_split": {s: block(np.array([part[e] == s for e in eps])) for s in a.splits},
           "per_episode": [{"episode": e, "split": part[e], "frames": nfr[e], "wrist_mrad": float(w[e] * 1000), "both_mrad": float(b[e] * 1000)} for e in eps]}
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "per_episode"}, indent=1))


if __name__ == "__main__":
    main()
