"""Two-camera data (extracted_v2/*.npz) -> LeRobot dataset things_v2. Runs inside amir_nas_gpu with the venv.

Decisions from the quality report (qc_v2.py, 2026-12-12):
  - 8 episodes are dropped: 7 with no grasp or no release, and 153601 (external camera in another place).
  - 14 fish2cam episodes 161332..161804 were filmed after the external camera was moved a little.
    They are kept as a separate split "shifted" (a natural camera-shift test), never used for training.
  - The start is not cut. Both cameras start with a green cast for ~2 s, but the arm already moves then.
    Every frame gets a gray-world colour correction instead (channel gains = frame mean / channel mean),
    the same function is used at deployment (gray_world below).
  - The end is cut 1 s after the release (grasp_release below).
Time grid: 30 Hz from the first tick where both cameras have a frame. At each tick t each camera gives its latest
frame with time <= t. state = joints [deg] + gripper [mm] at t, action = state at t + 1/30.
Frames are resized to 252 x 448 (16:9; SmolVLA pads to 512 x 512 anyway).
Task text: 4 paraphrases per object; each training episode gets one of the first 3, the 4th is held out for eval.
Splits per group (seed 0): fish2cam val 8 / test 8, more_* val 3 / test 5, the rest train.
Writes <root>/splits.json and <root>/build_report.json.
usage: venv/bin/python scripts/build_v2.py
"""
import argparse, glob, json, os, shutil, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
SRC = "/storage/fish_vla/extracted_v2"
JOINTS = [f"j{i}_mdeg" for i in range(1, 7)]
POSE = ["x_um", "y_um", "z_um", "rx_mdeg", "ry_mdeg", "rz_mdeg"]
STATE_NAMES = [f"joint{i}_deg" for i in range(1, 7)] + ["gripper_mm"]
GRIP_CLOSED_MM = 30.0
H, W = 252, 448
BAD = {"153656", "153735", "155417", "153601", "162631", "163120", "163233", "170133"}
SHIFTED = {"161332", "161410", "161426", "161448", "161506", "161520", "161536", "161552", "161608", "161623",
           "161712", "161729", "161747", "161804"}
NOUN = {"fish": "fish", "pig": "pig", "corn": "corn"}
TEMPLATES = ["pick up the {} and put it on the plate", "put the {} on the plate", "move the {} onto the plate",
             "place the {} on a plate"]  # the last one is held out
N_VAL = {"fish2cam": 8}; N_TEST = {"fish2cam": 8}


def gray_world(img):
    """per-frame gray-world white balance, uint8 HxWx3 -> uint8; gains clipped to [0.5, 2]"""
    m = img[::4, ::4].reshape(-1, 3).mean(0) + 1e-6
    g = np.clip(m.mean() / m, 0.5, 2.0)
    return np.clip(img.astype(np.float32) * g, 0, 255).astype(np.uint8)


def resize(img):
    import cv2
    return cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)


def grasp_release(g, t_ns, min_open_s=0.5):
    """grasp = first open -> closed transition after an open period of at least min_open_s (the gripper may start
    open or closed, and is sometimes closed briefly at the start); release = the next closed -> open transition.
    Returns sample indices (first closed sample, first open sample) or None."""
    opened = g > GRIP_CLOSED_MM
    d = np.diff(opened.astype(int))
    ups = list(np.where(d == 1)[0] + 1); downs = list(np.where(d == -1)[0] + 1)
    starts = ([0] if opened[0] else []) + ups
    for dn in downs:
        st = max([u for u in starts if u < dn], default=None)
        if st is not None and (t_ns[dn] - t_ns[st]) / 1e9 >= min_open_s:
            r = [u for u in ups if u > dn]
            return int(dn), (int(r[0]) if r else None)
    return None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/storage/fish_vla/lerobot/things_v2")
    ap.add_argument("--repo-id", default="local/things_v2")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--tail-s", type=float, default=1.0)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    files = [f for f in sorted(glob.glob(SRC + "/*.npz")) if os.path.basename(f)[:-4].split("_")[-1] not in BAD]
    if a.limit:
        files = files[:a.limit]
    if os.path.exists(a.root):
        shutil.rmtree(a.root)
    img = {"dtype": "video", "shape": (H, W, 3), "names": ["height", "width", "channels"]}
    features = {"observation.images.wrist": img, "observation.images.ext": dict(img),
                "observation.state": {"dtype": "float32", "shape": (7,), "names": STATE_NAMES},
                "observation.ee_pose": {"dtype": "float32", "shape": (6,),
                                        "names": ["x_mm", "y_mm", "z_mm", "rx_deg", "ry_deg", "rz_deg"]},
                "action": {"dtype": "float32", "shape": (7,), "names": STATE_NAMES}}
    ds = LeRobotDataset.create(repo_id=a.repo_id, fps=a.fps, features=features, root=a.root, robot_type="piper",
                               use_videos=True, image_writer_threads=8)
    rng = np.random.default_rng(0)
    report = []
    step = 1e9 / a.fps
    for f in files:
        z = np.load(f)
        name = os.path.basename(f)[:-4]; group = str(z["group"]); obj = str(z["object"]); sess = name.split("_")[-1]
        cols = list(z["motion_cols"]); m = z["motion"]; mt = z["motion_t_ns"].astype(np.float64)
        state_raw = np.concatenate([m[:, [cols.index(c) for c in JOINTS]] / 1000.0,
                                    m[:, [cols.index("grip_pos")]] / 1000.0], 1)
        pose_raw = m[:, [cols.index(c) for c in POSE]] / 1000.0
        wt = z["wrist_t_ns"].astype(np.float64); et = z["ext_t_ns"].astype(np.float64)
        grasp, rel = grasp_release(state_raw[:, 6], mt)
        t_end = min(wt[-1], et[-1], mt[-1] - step)
        if rel is not None:
            t_end = min(t_end, mt[rel] + a.tail_s * 1e9)
        ticks = np.arange(max(wt[0], et[0], mt[0]), t_end + 1, step)
        wi = np.searchsorted(wt, ticks, side="right") - 1; ei = np.searchsorted(et, ticks, side="right") - 1

        def interp(t, arr):
            return np.stack([np.interp(t, mt, arr[:, k]) for k in range(arr.shape[1])], 1).astype(np.float32)

        state = interp(ticks, state_raw); action = interp(ticks + step, state_raw); pose = interp(ticks, pose_raw)
        wr, er = z["wrist_rgb"], z["ext_rgb"]
        wcache, ecache = {}, {}
        tmpl = int(rng.integers(3))
        task = TEMPLATES[tmpl].format(NOUN[obj])
        for i in range(len(ticks)):
            if wi[i] not in wcache:
                wcache = {wi[i]: resize(gray_world(wr[wi[i]]))}
            if ei[i] not in ecache:
                ecache = {ei[i]: resize(gray_world(er[ei[i]]))}
            ds.add_frame({"observation.images.wrist": wcache[wi[i]], "observation.images.ext": ecache[ei[i]],
                          "observation.state": state[i], "observation.ee_pose": pose[i], "action": action[i],
                          "task": task})
        ds.save_episode()
        rel_tick = int(np.searchsorted(ticks, mt[rel])) if rel is not None else None
        grasp_tick = int(np.searchsorted(ticks, mt[grasp])) if grasp is not None else None
        report.append({"episode": len(report), "name": name, "session": sess, "group": group, "object": obj,
                       "task": task, "template": tmpl, "frames": int(len(ticks)),
                       "grasp_tick": grasp_tick, "release_tick": rel_tick, "shifted": sess in SHIFTED,
                       "place_xyz_mm": pose_raw[rel, :3].tolist() if rel is not None else None,
                       "grasp_xyz_mm": pose_raw[grasp, :3].tolist() if grasp is not None else None,
                       "max_wrist_age_ms": float(((ticks - wt[wi]) / 1e6).max()),
                       "max_ext_age_ms": float(((ticks - et[ei]) / 1e6).max())})
        print({k: report[-1][k] for k in ("episode", "name", "frames", "release_tick", "max_wrist_age_ms")}, flush=True)
    ds.finalize()

    split = {"train": [], "val": [], "test": [], "shifted": []}
    groups = sorted({r["group"] for r in report})
    srng = np.random.default_rng(0)
    for g in groups:
        eps = [r["episode"] for r in report if r["group"] == g and not r["shifted"]]
        split["shifted"] += [r["episode"] for r in report if r["group"] == g and r["shifted"]]
        perm = srng.permutation(eps).tolist()
        nv, nt = N_VAL.get(g, 3), N_TEST.get(g, 5)
        split["val"] += sorted(perm[:nv]); split["test"] += sorted(perm[nv:nv + nt]); split["train"] += sorted(perm[nv + nt:])
    split = {k: sorted(v) for k, v in split.items()}
    split["groups"] = {r["episode"]: r["group"] for r in report}
    split["templates"] = TEMPLATES
    json.dump(split, open(os.path.join(a.root, "splits.json"), "w"), indent=1)
    json.dump(report, open(os.path.join(a.root, "build_report.json"), "w"), indent=1)
    print({k: len(v) for k, v in split.items() if isinstance(v, list)}, flush=True)


if __name__ == "__main__":
    main()
