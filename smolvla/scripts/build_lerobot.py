"""Stage 2: extracted npz -> LeRobot dataset (v3) on /storage. Runs inside amir_nas_gpu with the venv.

Time grid: uniform FPS (default 30 Hz) from the first to the last wrist frame of a session.
At each tick t:
  observation.images.wrist = the latest real camera frame with time <= t (the camera drops frames,
                             so some ticks repeat the previous frame, as a deployed policy would see)
  observation.state        = joints j1..j6 [deg] + gripper [mm], linearly interpolated from motion.csv at t
  observation.ee_pose      = x, y, z [mm], rx, ry, rz [deg] at t (not used by the policies, kept for analysis)
  action                   = observation.state at t + 1/FPS (absolute joint + gripper targets)
The first SKIP_S seconds are dropped (camera auto white balance / exposure is still settling).
"""
import argparse, glob, json, os, shutil

import numpy as np

SRC = os.environ.get("BUILD_SRC", "/storage/fish_vla/extracted")
TASK = os.environ.get("BUILD_TASK", "pick up the fish and put it on the plate")
JOINTS = [f"j{i}_mdeg" for i in range(1, 7)]
POSE = ["x_um", "y_um", "z_um", "rx_mdeg", "ry_mdeg", "rz_mdeg"]
STATE_NAMES = [f"joint{i}_deg" for i in range(1, 7)] + ["gripper_mm"]


def session_arrays(z, fps, skip_s):
    cols = list(z["motion_cols"])
    m = z["motion"]
    mt = z["motion_t_ns"].astype(np.float64)
    state_raw = np.concatenate([m[:, [cols.index(c) for c in JOINTS]] / 1000.0,
                                m[:, [cols.index("grip_pos")]] / 1000.0], 1)
    pose_raw = np.concatenate([m[:, [cols.index(c) for c in POSE[:3]]] / 1000.0,
                               m[:, [cols.index(c) for c in POSE[3:]]] / 1000.0], 1)
    ft = z["t_ns"].astype(np.float64)
    step = 1e9 / fps
    ticks = np.arange(ft[0] + skip_s * 1e9, min(ft[-1], mt[-1] - step) + 1, step)
    frame_idx = np.searchsorted(ft, ticks, side="right") - 1

    def interp(t, arr):
        return np.stack([np.interp(t, mt, arr[:, k]) for k in range(arr.shape[1])], 1).astype(np.float32)

    state = interp(ticks, state_raw)
    action = interp(ticks + step, state_raw)
    pose = interp(ticks, pose_raw)
    age_ms = (ticks - ft[frame_idx]) / 1e6
    return frame_idx, state, action, pose, age_ms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/storage/fish_vla/lerobot/fish_wrist_v1")
    ap.add_argument("--repo-id", default="local/fish_wrist_v1")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--skip-s", type=float, default=0.5)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--val-sessions", default="", help="comma-separated session names: use them as val instead of a random draw")
    a = ap.parse_args()

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    files = sorted(glob.glob(SRC + "/session_*.npz"))
    if a.limit:
        files = files[:a.limit]
    if os.path.exists(a.root):
        shutil.rmtree(a.root)
    z0 = np.load(files[0])
    h, w = z0["rgb"].shape[1:3]
    features = {
        "observation.images.wrist": {"dtype": "video", "shape": (h, w, 3), "names": ["height", "width", "channels"]},
        "observation.state": {"dtype": "float32", "shape": (7,), "names": STATE_NAMES},
        "observation.ee_pose": {"dtype": "float32", "shape": (6,),
                                "names": ["x_mm", "y_mm", "z_mm", "rx_deg", "ry_deg", "rz_deg"]},
        "action": {"dtype": "float32", "shape": (7,), "names": STATE_NAMES},
    }
    ds = LeRobotDataset.create(repo_id=a.repo_id, fps=a.fps, features=features, root=a.root,
                               robot_type="piper", use_videos=True, image_writer_threads=8)
    report = []
    for f in files:
        z = np.load(f)
        rgb = z["rgb"]
        frame_idx, state, action, pose, age_ms = session_arrays(z, a.fps, a.skip_s)
        for i in range(len(frame_idx)):
            ds.add_frame({"observation.images.wrist": rgb[frame_idx[i]], "observation.state": state[i],
                          "observation.ee_pose": pose[i], "action": action[i], "task": TASK})
        ds.save_episode()
        report.append({"session": os.path.basename(f)[:-4], "frames": int(len(frame_idx)),
                       "real_frames": int(len(np.unique(frame_idx))),
                       "max_image_age_ms": float(age_ms.max())})
        print(report[-1], flush=True)
    ds.finalize()

    n = len(report)
    rng = np.random.default_rng(0)
    val = sorted(rng.choice(n, max(1, int(round(n * a.val_frac))), replace=False).tolist())
    if a.val_sessions:
        names = [r["session"] for r in report]; want = a.val_sessions.split(",")
        assert all(w in names for w in want), [w for w in want if w not in names]
        val = sorted(names.index(w) for w in want)
    split = {"train": [i for i in range(n) if i not in val], "val": val,
             "sessions": [r["session"] for r in report], "task": TASK, "fps": a.fps, "skip_s": a.skip_s}
    json.dump({"split": split, "episodes": report}, open(os.path.join(a.root, "fish_build_report.json"), "w"), indent=1)
    print("episodes", n, "val", val, flush=True)


if __name__ == "__main__":
    main()
