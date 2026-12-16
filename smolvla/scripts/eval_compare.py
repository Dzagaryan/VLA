"""Metrics for the team comparison table (offline, open loop, one held-out split).

For every start frame t of the split (stride --stride) the policy predicts a chunk of H actions from the
recorded inputs at t. Reported:
  * team metric (teammates' OpenVLA evaluate.py / TurboVLA quality_metrics.py): per axis, the mean absolute error
    of [q_j(t + 100 ms) - q_j(t) for j = 1..6, in rad] and of the gripper reading at t + 100 ms on their 0..1 scale
    (raw / 66640), gripper state accuracy (threshold 0.5), baselines train_median, hold (= do_nothing_hold_gripper)
    and all_zero.
  * per horizon step k = 1..H: MAE of each joint [deg] and of the gripper [mm]; the same for "hold"
    (the arm stays where it is) and "train_median" (current state + median train change at step k).
  * skill score = 1 - MAE_policy / MAE_baseline (joints, mean over the 6).
  * sign accuracy: share of samples where the predicted joint change at step k has the sign of the true one,
    counted only where the true change exceeds --sign_min_deg.
  * cost: parameters (total, trainable adapter), peak GPU memory and latency of one chunk at batch 1.
usage (inside amir_nas_gpu): venv/bin/python scripts/eval_compare.py --ckpt runs/X/checkpoints/last/pretrained_model --split val --out runs/X/compare_val.json
"""
import argparse, glob, json, os, sys, time

import numpy as np
import pyarrow.parquet as pq
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "2")))
import frame_cache

frame_cache.patch()

ROOT = os.environ.get("DATASET_ROOT", "/storage/fish_vla/lerobot/fish_wrist_v1")
REPO = "local/" + os.path.basename(ROOT.rstrip("/"))
STEPS_REPORT = (1, 3, 10, 25, 50)


def train_changes(train_eps, H):
    """Per step k (1..H) and axis: change of state over k ticks (joints, deg) and gripper value at t+k (mm),
    over every train frame with a full window."""
    t = pq.read_table(sorted(glob.glob(f"{ROOT}/data/*/*.parquet")), columns=["episode_index", "frame_index", "observation.state"]).to_pandas()
    t = t[t.episode_index.isin(train_eps)]
    d = [[] for _ in range(H)]
    for _, g in t.groupby("episode_index"):
        s = np.stack(g.sort_values("frame_index")["observation.state"].values).astype(np.float64)
        for k in range(1, H + 1):
            if len(s) > k:
                ch = s[k:] - s[:-k]; ch[:, 6] = s[k:, 6]
                d[k - 1].append(ch)
    return (np.stack([np.median(np.concatenate(x), 0) for x in d]),  # [H, 7] median
            np.stack([np.mean(np.concatenate(x), 0) for x in d]))  # [H, 7] mean


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--sign_min_deg", type=float, default=0.2)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from policy_io import load_policy

    torch.manual_seed(a.seed)
    torch.cuda.reset_peak_memory_stats()
    policy, pre, post = load_policy(a.ckpt)
    H = policy.config.chunk_size
    n_total = sum(p.numel() for p in policy.parameters())
    n_train = sum(p.numel() for n, p in policy.named_parameters() if "lora" in n.lower())

    sp = json.load(open(f"{ROOT}/splits.json")); episodes = sp[a.split]
    med, mean = train_changes(sp["train"], H)  # [H, 7] each
    ds = LeRobotDataset(REPO, root=ROOT, episodes=episodes, video_backend="pyav",
                        delta_timestamps={"action": [k / 30 for k in range(H)]})
    idx = [i for i in range(len(ds)) if i % a.stride == 0]
    loader = torch.utils.data.DataLoader(torch.utils.data.Subset(ds, idx), batch_size=a.batch,
                                         num_workers=a.workers, shuffle=False)

    # baselines as in the teammates' quality_metrics.py: hold = do_nothing_hold_gripper; train_median / train_mean:
    # current joints + median / mean train change, gripper = median / mean train reading; median_hold =
    # median_joints_hold_gripper (the strongest constant); all_zero (100 ms metric only) = no change, gripper 0
    names = ("policy", "hold", "train_median", "train_mean", "median_hold")
    err = {n: np.zeros((H, 7)) for n in names}; cnt = np.zeros((H, 1))
    sign_ok = np.zeros((H, 6)); sign_n = np.zeros((H, 6))
    GRIP_MAX = 66640.0  # teammates' gripper scale: raw / 66640 -> 0..1, closed/open state = value > 0.5
    names_ov = names + ("all_zero",)
    ov = {n: np.zeros(7) for n in names_ov}; ov_n = 0; gacc = {n: 0 for n in names_ov}  # OpenVLA metric at 100 ms (chunk index 2: action[k] = state(t + (k+1)/30))
    K100 = 2
    t0 = time.time()
    for batch in loader:
        gt = batch["action"].numpy().astype(np.float64)  # [B, H, 7]: absolute targets, state(t + (k+1)/30)
        pad = batch["action_is_pad"].numpy()
        st = batch["observation.state"].numpy().astype(np.float64)  # [B, 7]
        obs = {k: v for k, v in batch.items() if k not in ("action", "action_is_pad")}
        policy.reset()
        with torch.no_grad():
            pred = policy.predict_action_chunk(pre(obs))
            pred = post(pred, batch["observation.state"]).float().cpu().numpy()[:, :H, :7].astype(np.float64)
        hold = np.repeat(st[:, None, :], H, 1)
        tm = hold + med[None]; tm[..., 6] = med[None, :, 6]
        tmean = hold + mean[None]; tmean[..., 6] = mean[None, :, 6]
        mh = hold + med[None]; mh[..., 6] = st[:, None, 6]
        preds = (pred, hold, tm, tmean, mh)
        valid = (~pad)[..., None].astype(np.float64)
        for n, p in zip(names, preds):
            err[n] += (np.abs(p - gt) * valid).sum(0)
        cnt += valid.sum(0)
        dt, dp = gt[..., :6] - st[:, None, :6], pred[..., :6] - st[:, None, :6]
        m = (np.abs(dt) > a.sign_min_deg) & (valid > 0)
        sign_ok += (m & (np.sign(dt) == np.sign(dp))).sum(0); sign_n += m.sum(0)
        ok = ~pad[:, K100]
        zero = hold.copy(); zero[..., 6] = 0.0  # all-zero labels: no joint change, gripper reading 0
        g_true = gt[:, K100, 6][ok] * 1000.0 / GRIP_MAX
        for n, p in zip(names_ov, preds + (zero,)):
            e = np.abs(p[:, K100] - gt[:, K100])[ok]
            e[:, :6] = np.radians(e[:, :6]); e[:, 6] *= 1000.0 / GRIP_MAX  # rad, gripper 0..1
            ov[n] += e.sum(0)
            gacc[n] += int(((p[:, K100, 6][ok] * 1000.0 / GRIP_MAX > 0.5) == (g_true > 0.5)).sum())
        ov_n += int(ok.sum())
    secs = time.time() - t0

    # cost: latency of one chunk at batch 1 (after warm-up), peak memory over the whole run
    one = next(iter(torch.utils.data.DataLoader(torch.utils.data.Subset(ds, idx[:1]), batch_size=1)))
    obs1 = {k: v for k, v in one.items() if k not in ("action", "action_is_pad")}
    lat = []
    for i in range(23):
        torch.cuda.synchronize(); s0 = time.time()
        with torch.no_grad():
            policy.reset(); post(policy.predict_action_chunk(pre(obs1)), one["observation.state"])
        torch.cuda.synchronize()
        if i >= 3: lat.append(time.time() - s0)

    mae = {n: err[n] / cnt for n in names}
    ks = [k for k in STEPS_REPORT if k <= H]
    res = {"ckpt": a.ckpt, "dataset": ROOT, "split": a.split, "episodes": episodes, "n_starts": len(idx), "stride": a.stride,
           "team_metric_100ms": {"axes": [f"j{i}_rad" for i in range(1, 7)] + ["grip_0_1"], "frames": ov_n,
                                 "mae": {n: (ov[n] / max(ov_n, 1)).tolist() for n in names_ov},
                                 "joints_mean_rad": {n: float((ov[n][:6] / max(ov_n, 1)).mean()) for n in names_ov},
                                 "grip_acc": {n: gacc[n] / max(ov_n, 1) for n in names_ov}},
           "joints_deg_at_step": {n: {k: float(mae[n][k - 1, :6].mean()) for k in ks} for n in names},
           "per_joint_deg_at_step": {n: {k: mae[n][k - 1, :6].tolist() for k in ks} for n in names},
           "gripper_mm_at_step": {n: {k: float(mae[n][k - 1, 6]) for k in ks} for n in names},
           "skill_vs_hold": {k: float(1 - mae["policy"][k - 1, :6].mean() / mae["hold"][k - 1, :6].mean()) for k in ks},
           "skill_vs_train_median": {k: float(1 - mae["policy"][k - 1, :6].mean() / mae["train_median"][k - 1, :6].mean()) for k in ks},
           "skill_vs_median_hold": {k: float(1 - mae["policy"][k - 1, :6].mean() / mae["median_hold"][k - 1, :6].mean()) for k in ks},
           "sign_accuracy_at_step": {k: float(sign_ok[k - 1].sum() / max(sign_n[k - 1].sum(), 1)) for k in ks},
           "sign_accuracy_per_joint_at_step": {k: (sign_ok[k - 1] / np.maximum(sign_n[k - 1], 1)).tolist() for k in ks},
           "sign_min_deg": a.sign_min_deg,
           "joints_deg_per_step": {n: mae[n][:, :6].mean(1).tolist() for n in names},
           "gripper_mm_per_step": {n: mae[n][:, 6].tolist() for n in names},
           "params_total": int(n_total), "params_lora": int(n_train),
           "peak_gpu_mem_gb": torch.cuda.max_memory_allocated() / 1e9,
           "latency_chunk_ms_b1": {"median": 1000 * float(np.median(lat)), "p90": 1000 * float(np.percentile(lat, 90))},
           "gpu": torch.cuda.get_device_name(), "seconds": secs}
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("team_metric_100ms", "joints_deg_at_step", "skill_vs_hold", "skill_vs_train_median",
                                          "sign_accuracy_at_step", "params_total", "params_lora", "peak_gpu_mem_gb", "latency_chunk_ms_b1")}, indent=1))
    print("saved", a.out)


if __name__ == "__main__":
    main()
