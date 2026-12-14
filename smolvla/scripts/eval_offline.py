"""Offline (open-loop) evaluation of a fine-tuned policy on held-out episodes.

For start frames t (every --stride frames) of each episode in the split, the policy predicts a chunk of
H future actions from (wrist image, state, task) at t. The chunk is compared with the demonstrated actions
t..t+H-1. Reported per horizon step k: mean absolute error of the 6 joints [deg] and of the gripper [mm].
Baseline "hold": predict the current state for every future step (the robot stands still).

usage (inside amir_nas_gpu): venv/bin/python scripts/eval_offline.py --ckpt runs/X/checkpoints/005000/pretrained_model --split val
"""
import argparse, json, os, sys, time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "2")))
import frame_cache

frame_cache.patch()

ROOT = os.environ.get("DATASET_ROOT", "/storage/fish_vla/lerobot/fish_wrist_v1")
REPO = "local/" + os.path.basename(ROOT.rstrip("/"))
RENAME = {"observation.images.wrist": "observation.images.camera1"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", default="val", choices=["val", "test", "train", "shifted"])
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--template", type=int, default=-1,
                    help="things_v2 only: replace every task text with paraphrase k of the episode's object (3 = held out)")
    a = ap.parse_args()

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors

    torch.manual_seed(a.seed)
    from policy_io import load_policy
    policy, pre, post = load_policy(a.ckpt)
    H = policy.config.chunk_size

    sp = json.load(open(f"{ROOT}/splits.json")); episodes = sp[a.split]
    global TEMPLATES, OBJ
    if a.template >= 0:
        TEMPLATES = sp["templates"]
        OBJ = {r["episode"]: r["object"] for r in json.load(open(f"{ROOT}/build_report.json"))}
    meta_ds = LeRobotDataset(REPO, root=ROOT, episodes=episodes, video_backend="pyav")
    fps = meta_ds.fps
    ds = LeRobotDataset(REPO, root=ROOT, episodes=episodes, video_backend="pyav",
                        delta_timestamps={"action": [k / fps for k in range(H)]})
    idx = [i for i in range(len(ds)) if i % a.stride == 0]
    loader = torch.utils.data.DataLoader(torch.utils.data.Subset(ds, idx), batch_size=a.batch,
                                         num_workers=a.workers, shuffle=False)

    err_sum = np.zeros((H, 7)); hold_sum = np.zeros((H, 7)); cnt = np.zeros((H, 1)); loss_sum = 0.0; nb = 0
    t0 = time.time()
    for batch in loader:
        gt = batch["action"].numpy()  # [B, H, 7], real units
        pad = batch["action_is_pad"].numpy()  # [B, H]
        state = batch["observation.state"].numpy()  # [B, 7]
        if a.template >= 0:
            batch["task"] = [TEMPLATES[a.template].format(OBJ[int(e)]) for e in batch["episode_index"]]
        obs = {k: v for k, v in batch.items() if k not in ("action", "action_is_pad")}
        policy.reset()
        with torch.no_grad():
            lb = dict(batch)
            if post.rel:
                lb["action"] = lb["action"] - lb["observation.state"].unsqueeze(1)
            try:  # training loss on held-out data (flow matching for SmolVLA; ACT's VAE loss is undefined in eval mode)
                loss, _ = policy.forward(pre(lb)); loss_sum += float(loss); nb += 1
            except Exception:
                pass
            pred = policy.predict_action_chunk(pre(obs))
            pred = post(pred, batch["observation.state"]).float().cpu().numpy()[:, :H, :7]
        valid = (~pad)[..., None].astype(np.float64)
        err_sum += (np.abs(pred - gt) * valid).sum(0)
        hold_sum += (np.abs(state[:, None, :] - gt) * valid).sum(0)
        cnt += valid.sum(0)
    mae = err_sum / cnt; hold = hold_sum / cnt

    def summary(m):
        return {f"joints_deg@{k}": float(m[:k, :6].mean()) for k in (1, 10, 25, H)} | \
               {f"gripper_mm@{k}": float(m[:k, 6].mean()) for k in (1, 10, 25, H)}

    res = {"ckpt": a.ckpt, "split": a.split, "episodes": episodes, "n_starts": len(idx), "fps": fps,
           "horizon": H, "val_loss": loss_sum / nb if nb else float("nan"), "policy": summary(mae), "hold_baseline": summary(hold),
           "mae_per_step": mae.tolist(), "hold_per_step": hold.tolist(), "seconds": time.time() - t0}
    out = a.out or os.path.join(os.path.dirname(a.ckpt.rstrip("/")), f"eval_{a.split}.json")
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps({"val_loss": res["val_loss"], "policy": res["policy"], "hold_baseline": res["hold_baseline"]}, indent=1))
    print("saved", out)


if __name__ == "__main__":
    main()
