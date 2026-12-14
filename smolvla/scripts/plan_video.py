"""Video "model plan vs human" for one episode.

Left: wrist camera frame at time t. Right: 6 joints [deg] + gripper [mm] over the whole episode.
Black = what the human did (demonstration). Vertical line = now (t). Colored = the policy's H-step plan
predicted from the observation at t (the last few plans are kept faded, so replanning is visible).

usage (inside amir_nas_gpu, cores 240-255):
  venv/bin/python scripts/plan_video.py --ckpt runs/X/checkpoints/005000/pretrained_model --episode 1 --out viz/x.mp4
"""
import argparse, os, sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "2")))
import frame_cache

frame_cache.patch()

ROOT = "/storage/fish_vla/lerobot/fish_wrist_v1"
RENAME = {"observation.images.wrist": "observation.images.camera1"}
NAMES = ["joint 1", "joint 2", "joint 3", "joint 4", "joint 5", "joint 6", "gripper"]
UNITS = ["deg"] * 6 + ["mm"]


def open_writer(path, w, h, fps):
    import av
    out = av.open(path, "w")
    for codec in ("libx264", "h264", "mpeg4"):
        try:
            s = out.add_stream(codec, rate=fps)
            break
        except Exception:
            continue
    s.width, s.height, s.pix_fmt = w, h, "yuv420p"
    if codec == "mpeg4":
        s.bit_rate = 8_000_000
    return out, s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--episode", type=int, required=True, help="dataset episode index")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--trail", type=int, default=6, help="how many previous plans to keep faded")
    ap.add_argument("--plan-every", type=int, default=3, help="draw a new plan every N frames")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors

    torch.manual_seed(a.seed)
    from policy_io import load_policy
    policy, pre, post = load_policy(a.ckpt)
    H = policy.config.chunk_size

    ds = LeRobotDataset("local/fish_wrist_v1", root=ROOT, episodes=[a.episode], video_backend="pyav")
    fps = ds.fps
    items = [ds[i] for i in range(len(ds))]
    T = len(items)
    imgs = np.stack([(it["observation.images.wrist"].permute(1, 2, 0).numpy() * 255).astype(np.uint8) for it in items])
    gt = np.stack([it["observation.state"].numpy() for it in items])  # [T, 7]

    plans = np.zeros((T, H, 7), np.float32)
    for s in range(0, T, a.batch):
        chunk = items[s:s + a.batch]
        batch = {"observation.images.wrist": torch.stack([it["observation.images.wrist"] for it in chunk]),
                 "observation.state": torch.stack([it["observation.state"] for it in chunk]),
                 "task": [it["task"] for it in chunk]}
        policy.reset()
        with torch.no_grad():
            p = post(policy.predict_action_chunk(pre(batch)), batch["observation.state"]).float().cpu().numpy()[:, :H, :7]
        plans[s:s + len(chunk)] = p

    t_ax = np.arange(T) / fps
    fig = plt.figure(figsize=(16, 7.2), dpi=80)
    gs = fig.add_gridspec(4, 4, width_ratios=[2.2, 2.2, 1, 1])
    ax_img = fig.add_subplot(gs[:, :2]); ax_img.axis("off")
    axes = [fig.add_subplot(gs[i // 2, 2 + i % 2]) for i in range(7)]
    fig.add_subplot(gs[3, 3]).axis("off")
    im = ax_img.imshow(imgs[0])
    title = ax_img.set_title("")
    now_lines, plan_lines = [], []
    for k, ax in enumerate(axes):
        ax.plot(t_ax, gt[:, k], color="black", lw=1.2)
        lo = min(gt[:, k].min(), plans[:, :, k].min()); hi = max(gt[:, k].max(), plans[:, :, k].max())
        pad = 0.08 * (hi - lo + 1e-6)
        ax.set_ylim(lo - pad, hi + pad); ax.set_xlim(0, t_ax[-1])
        ax.set_title(f"{NAMES[k]}, {UNITS[k]}", fontsize=9); ax.tick_params(labelsize=7)
        now_lines.append(ax.axvline(0, color="gray", lw=0.8, ls="--"))
        plan_lines.append([ax.plot([], [], lw=2 if j == 0 else 1, color="tab:red",
                                   alpha=1.0 if j == 0 else 0.5 * (1 - j / (a.trail + 1)))[0]
                           for j in range(a.trail + 1)])
    fig.text(0.02, 0.02, "black: human demonstration    red: model plan, 1.7 s ahead, from the current frame    faded red: earlier plans",
             fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    w2, h2 = w - w % 2, h - h % 2
    out, stream = open_writer(a.out, w2, h2, fps)
    import av
    for t in range(T):
        im.set_data(imgs[t])
        title.set_text(f"episode {a.episode}, t = {t / fps:4.1f} s")
        starts = [t - (t % a.plan_every) - j * a.plan_every for j in range(a.trail + 1)]
        for k in range(7):
            now_lines[k].set_xdata([t_ax[t], t_ax[t]])
            for j, s0 in enumerate(starts):
                if s0 < 0:
                    plan_lines[k][j].set_data([], []); continue
                n = min(H, T - s0)
                plan_lines[k][j].set_data(t_ax[s0] + np.arange(n) / fps, plans[s0, :n, k])
        fig.canvas.draw()
        frame = np.asarray(fig.canvas.buffer_rgba())[:h2, :w2, :3]
        for pkt in stream.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(frame), format="rgb24")):
            out.mux(pkt)
    for pkt in stream.encode():
        out.mux(pkt)
    out.close()
    print("saved", a.out, T, "frames", "codec", stream.codec_context.name)


if __name__ == "__main__":
    main()
