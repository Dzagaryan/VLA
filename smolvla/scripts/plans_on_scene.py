"""Main figure: plans of one policy drawn on the external camera frame.
Row per val episode (3-object scenes). Left: the decision frame (motion onset); the plans for the three commands
(same start noise) and the demonstrated path. Right: 0.3 s after the grasp; the plan, the demonstration and the
logged place point.
Paths are drawn as their projection onto the table plane (the "shadow" of the gripper): robot xy -> pixel by the
table homography of object_xy.py (fitted on grasp points, ~5 cm error). Height is not drawn. Frames are brightened
for display only (the external camera is still dark at the motion onset).
usage: DATASET_ROOT=... venv/bin/python scripts/plans_on_scene.py --run core_2cam [--eps 106,153,142]
"""
import argparse, glob, json, os, sys
DEV = os.environ.get("DEVICE", "cuda")

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "2")))
import frame_cache

frame_cache.patch()
from eval_core import load_fk, OBJS

ROOT = os.environ.get("DATASET_ROOT", "/storage/fish_vla/lerobot/things_v2")
COL = {"fish": (37, 125, 224), "pig": (233, 30, 140), "corn": (242, 166, 0), "demo": (255, 255, 255)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--eps", default="")
    ap.add_argument("--n", type=int, default=3); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ckpt", default="last")
    a = ap.parse_args()
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from policy_io import load_policy

    ck = f"/storage/fish_vla/runs/{a.run}/checkpoints/{a.ckpt}"
    policy, pre, post = load_policy(ck + "/pretrained_model", device=DEV); H = policy.config.chunk_size
    sp = json.load(open(f"{ROOT}/splits.json")); rep = {r["episode"]: r for r in json.load(open(f"{ROOT}/build_report.json"))}
    ox = json.load(open("/storage/fish_vla/viz/object_xy.json")); oxy = ox["episodes"]
    Hinv = np.linalg.inv(np.array(ox["homography"]))
    ds = LeRobotDataset("local/" + os.path.basename(ROOT), root=ROOT, video_backend="pyav",
                        delta_timestamps={"action": [k / 30 for k in range(H)]})
    start = {e: int(ds.meta.episodes[e]["dataset_from_index"]) for e in rep}
    states = np.stack(ds.hf_dataset["observation.state"])
    fk = load_fk()
    img0 = ds[start[sp["val"][0]]]["observation.images.ext"]; h, w = img0.shape[-2:]

    def proj(xyz):  # table-plane projection of gripper points
        return cv2.perspectiveTransform(np.asarray(xyz, np.float32)[:, None, :2], Hinv.astype(np.float32))[:, 0]

    def onset(e):
        st = states[start[e]:start[e] + rep[e]["frames"], :6]
        fast = np.linalg.norm(np.diff(st, axis=0), axis=1) * 30 > 8
        for i in range(len(fast) - 2):
            if fast[i] and fast[i + 1] and fast[i + 2]:
                return i
        return 0

    tmpl = sp["templates"][0]
    eps = [int(x) for x in a.eps.split(",")] if a.eps else \
        [e for e in sp["val"] if rep[e]["group"] != "fish2cam" and oxy.get(rep[e]["name"]) and
         all(oxy[rep[e]["name"]]["xy"][k] is not None for k in OBJS)][:a.n]

    def plan(it, task, noise):
        b = {k: (v.unsqueeze(0) if torch.is_tensor(v) else [v]) for k, v in it.items()}
        b["task"] = [task]
        obs = {k: v for k, v in b.items() if k not in ("action", "action_is_pad")}
        policy.reset()
        with torch.no_grad():
            p = policy.predict_action_chunk(pre(obs), noise=noise.to(DEV))
            return post(p, b["observation.state"]).float().cpu().numpy()[0, :H, :7]

    def draw_path(im, pts, col, thick=2, dot=True):
        pts = np.round(pts * 2).astype(int)  # drawn on a 2x upscaled frame
        cv2.polylines(im, [pts.reshape(-1, 1, 2)], False, col, thick, cv2.LINE_AA)
        if dot:
            cv2.circle(im, tuple(pts[-1]), 5, col, -1, cv2.LINE_AA)

    rows = []
    for e in eps:
        r = rep[e]; tiles = []
        g = torch.Generator().manual_seed(a.seed * 7919 + e)
        noise = torch.randn(1, H, policy.config.max_action_dim, generator=g)
        for which, tt in (("decision", onset(e)), ("after grasp", r["grasp_tick"] + 10)):
            it = ds[start[e] + tt]
            x = it["observation.images.ext"].permute(1, 2, 0).numpy()
            im = (np.clip(x * (0.5 / max(x.mean(), 1e-3)), 0, 1) * 255).astype(np.uint8)  # display brightness only
            im = cv2.resize(im, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)
            demo = fk(it["action"][:, :6].numpy()); now = fk(it["observation.state"][:6].numpy()[None])
            draw_path(im, proj(np.r_[now, demo]), COL["demo"], 3)
            if which == "decision":
                for c in OBJS:
                    p = plan(it, tmpl.format(c), noise)
                    draw_path(im, proj(np.r_[now, fk(p[:, :6])]), COL[c], 2)
                lab = f"ep {e}: demo takes the {r['object']}"
            else:
                p = plan(it, tmpl.format(r["object"]), noise)
                draw_path(im, proj(np.r_[now, fk(p[:, :6])]), COL[r["object"]], 2)
                pl = proj(np.array([r["place_xyz_mm"]]))[0] * 2
                cv2.drawMarker(im, tuple(np.round(pl).astype(int)), (255, 255, 255), cv2.MARKER_TILTED_CROSS, 18, 3)
                lab = "0.3 s after the grasp: plan vs demo, x = place point"
            cv2.rectangle(im, (0, 0), (w * 2, 26), (0, 0, 0), -1)
            cv2.putText(im, f"{which} | {lab}", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(im)
        rows.append(np.concatenate(tiles, 1))
    sheet = np.concatenate(rows, 0)
    leg = np.zeros((34, sheet.shape[1], 3), np.uint8); x = 10
    for k in ("fish", "pig", "corn", "demo"):
        cv2.line(leg, (x, 17), (x + 30, 17), COL[k], 3); name = f'plan: "{k}"' if k != "demo" else "human demonstration"
        cv2.putText(leg, name, (x + 38, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA); x += 215
    cv2.putText(leg, f"{a.run} (ckpt {a.ckpt}); paths projected onto the table", (x + 20, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (200, 200, 200), 1, cv2.LINE_AA)
    sheet = np.concatenate([leg, sheet], 0)
    out = f"/storage/fish_vla/viz/fig_core_plans_{a.run}.jpg"
    cv2.imwrite(out, cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print("saved", out)


if __name__ == "__main__":
    main()
