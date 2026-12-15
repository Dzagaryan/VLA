"""Videos for the deck: the policy's plans drawn on the external camera frame, frame by frame.

mode camera:  two policies (wrist only vs wrist + external) with the true command, the human's next 1.7 s,
              each plan's place point (where its gripper opens) and the logged place point; live place error.
mode command: one policy, the three commands with the same start noise, before the grasp; object positions.
Paths are drawn in 3D: the gripper position from the learned kinematics is projected with a pinhole camera fitted per
camera position on hand-marked gripper pixels (calib_fit.py, mean error 5 to 8 px in the 448 x 252 frame), so a plan
starts at the gripper. Object markers sit at the detected colour blobs. Frames are brightened for display only.
usage: DATASET_ROOT=... venv/bin/python scripts/scene_video.py --mode camera --eps 53,9 --out viz/vid_camera.mp4
"""
import argparse, json, os, sys

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "2")))
import frame_cache

frame_cache.patch()
from eval_core import load_fk, OBJS, choose, GRIP_OPEN_MM
from plan_video import open_writer

ROOT = os.environ.get("DATASET_ROOT", "/storage/fish_vla/lerobot/things_v2")
DEV = os.environ.get("DEVICE", "cuda")
FONT = "/storage/fish_vla/venv/lib/python3.10/site-packages/matplotlib/mpl-data/fonts/ttf/DejaVuSans.ttf"
FONTB = FONT.replace("DejaVuSans.ttf", "DejaVuSans-Bold.ttf")
BG, INK, INK2, CARD = (250, 249, 246), (30, 30, 30), (87, 87, 87), (238, 235, 228)
C_WR, C_2C, DEMO = (217, 98, 43), (47, 109, 181), (255, 255, 255)
OCOL = {"fish": (32, 178, 160), "pig": (236, 72, 153), "corn": (250, 190, 30)}
RU = {"fish": "fish", "pig": "pig", "corn": "corn"}
RU_ACC = RU
W, H_, S = 1600, 800, 2.4    # canvas and the external frame scale (448x252 -> 1075x605); text sized for a 1200 px slide
EX, EY = 24, 92              # external frame position
RX = EX + int(448 * S) + 24  # right column x
RW = W - RX - 24
WRW = 360                    # wrist image width


def font(sz, bold=False):
    return ImageFont.truetype(FONTB if bold else FONT, sz)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["camera", "command"], required=True)
    ap.add_argument("--eps", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--runs", default="core_wrist_b40,core_2cam"); ap.add_argument("--run", default="core_2cam")
    ap.add_argument("--stride", type=int, default=2); ap.add_argument("--fps", type=float, default=15)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--max_frames", type=int, default=0)
    ap.add_argument("--cams", required=True, help="episode:camera pairs from viz/calib/cams.json, e.g. 53:A,9:A")
    ap.add_argument("--flat", action="store_true", help="draw paths on the table plane (height of the gripper at the grasp)")
    ap.add_argument("--obj_px", default="", help="manual blob centres where the colour detector failed, e.g. 126:fish:330:178")
    a = ap.parse_args()
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from policy_io import load_policy

    runs = a.runs.split(",") if a.mode == "camera" else [a.run]
    pols = [load_policy(f"/storage/fish_vla/runs/{r}/checkpoints/last/pretrained_model", device=DEV) for r in runs]
    Hc = pols[0][0].config.chunk_size; D = pols[0][0].config.max_action_dim
    sp = json.load(open(f"{ROOT}/splits.json")); tmpl = sp["templates"][0]
    rep = {r["episode"]: r for r in json.load(open(f"{ROOT}/build_report.json"))}
    ox = json.load(open("/storage/fish_vla/viz/object_xy.json")); oxy = ox["episodes"]
    Hinv = np.linalg.inv(np.array(ox["homography"])).astype(np.float32)
    ds = LeRobotDataset("local/" + os.path.basename(ROOT), root=ROOT, video_backend="pyav",
                        delta_timestamps={"action": [k / 30 for k in range(Hc)]})
    start = {e: int(ds.meta.episodes[e]["dataset_from_index"]) for e in rep}
    fk = load_fk()

    cams = json.load(open("/storage/fish_vla/viz/calib/cams.json"))
    cam_of = {int(k): v for k, v in (x.split(":") for x in a.cams.split(","))}
    CAM = {}

    def proj(xyz, flat=None):  # robot xyz (mm) -> canvas pixels, through the camera of the current episode; with --flat
        c = CAM["c"]  # the height is replaced by the table level, so the path is drawn on the table under the gripper
        xyz = np.array(xyz, np.float64).reshape(-1, 3)
        if (a.flat if flat is None else flat): xyz[:, 2] = CAM["z_table"]
        p, _ = cv2.projectPoints(xyz, np.array(c["rvec"]), np.array(c["tvec"]),
                                 np.array(c["K"]), None)
        return p[:, 0] * S + np.array([EX, EY])

    def unproj(px, z0):  # pixel (448 x 252 frame) -> robot xy on the horizontal plane z = z0 (mm), same camera
        c = CAM["c"]; R, _ = cv2.Rodrigues(np.array(c["rvec"])); t = np.array(c["tvec"]); K = np.array(c["K"])
        C = -R.T @ t; d = R.T @ np.linalg.inv(K) @ np.array([px[0], px[1], 1.0]); s_ = (z0 - C[2]) / d[2]
        return (C + s_ * d)[:2]
    fix_px = {}
    for x in [x for x in a.obj_px.split(",") if x]:
        e_, k_, u_, v_ = x.split(":"); fix_px[(int(e_), k_)] = [float(u_), float(v_)]

    def plan(pol, it, task, noise):
        policy, pre, post = pol
        b = {k: (v.unsqueeze(0) if torch.is_tensor(v) else [v]) for k, v in it.items()}
        b["task"] = [task]
        obs = {k: v for k, v in b.items() if k not in ("action", "action_is_pad")}
        policy.reset()
        with torch.no_grad():
            p = policy.predict_action_chunk(pre(obs), noise=noise.to(DEV))
            return post(p, b["observation.state"]).float().cpu().numpy()[0, :Hc, :7]

    def place_of(p):  # as in eval_core: first plan step where the gripper opens past 30 mm, else the last step
        k = np.where(p[:, 6] > GRIP_OPEN_MM)[0]
        k = int(k[0]) if len(k) else len(p) - 1
        return fk(p[k, :6]), k
    score = {r_: {e_["ep"]: float(np.mean(e_["err_policy"])) for e_ in json.load(open(f"/storage/fish_vla/runs/{r_}/core_val_t0.json"))["B"]["episodes"]
                  if e_.get("err_policy")} for r_ in runs} if a.mode == "camera" else {}

    def img(x, bright=0.5):
        x = x.permute(1, 2, 0).numpy()
        return (np.clip(x * (bright / max(x.mean(), 1e-3)), 0, 1) * 255).astype(np.uint8)

    def path(d, pts, col, w=5, alpha=255, end=True):
        pts = [tuple(map(float, q)) for q in pts]
        d.line(pts, fill=col + (alpha,), width=w, joint="curve")
        if end:
            x, y = pts[-1]; r = w + 3
            d.ellipse([x - r, y - r, x + r, y + r], fill=col + (alpha,), outline=BG + (255,), width=2)

    def ring(d, xy, col, r=20, w=6):
        x, y = xy; d.ellipse([x - r, y - r, x + r, y + r], outline=col, width=w)

    def drop(d, top, bot, r=9):  # tracked gripper point (FK point at its real height) and a dashed line down to the table
        top, bot = np.array(top, float), np.array(bot, float); L = np.linalg.norm(bot - top); n = max(int(L // 16), 1)
        for i in range(0, n, 2):
            a0, a1 = top + (bot - top) * i / n, top + (bot - top) * min(i + 1, n) / n
            d.line([tuple(a0), tuple(a1)], fill=(20, 20, 20, 255), width=7); d.line([tuple(a0), tuple(a1)], fill=(255, 255, 255, 255), width=3)
        x, y = top; d.ellipse([x - r, y - r, x + r, y + r], fill=(255, 255, 255, 255), outline=(20, 20, 20, 255), width=3)

    def cross(d, xy, col, r=20, w=7):
        x, y = xy; d.line([(x - r, y - r), (x + r, y + r)], fill=col, width=w); d.line([(x - r, y + r), (x + r, y - r)], fill=col, width=w)

    from fractions import Fraction
    out, stream = open_writer(a.out, W, H_, Fraction(a.fps).limit_denominator(1000)); n_written = 0
    for e in [int(x) for x in a.eps.split(",")]:
        r = rep[e]; g = torch.Generator().manual_seed(a.seed * 7919 + e)
        noise = torch.randn(1, Hc, D, generator=g)  # one start noise per episode, shared by all plans
        place_true = np.array(r["place_xyz_mm"][:3]); CAM["c"] = cams[cam_of[e]]
        CAM["z_table"] = float(fk(ds[start[e] + r["grasp_tick"]]["observation.state"][:6].numpy()[None])[0, 2])
        T = r["frames"] if a.mode == "camera" else min(r["frames"], r["grasp_tick"] + 12)
        o = oxy.get(r["name"])
        if a.mode == "command" and o:  # object positions for this video: blob centre -> table plane at the grasp height, same camera
            zg = float(fk(ds[start[e] + r["grasp_tick"]]["observation.state"][:6].numpy()[None])[0, 2])
            px = {k_: fix_px.get((e, k_), o["px"].get(k_)) for k_ in OBJS}
            o = {"px": px, "xy": {k_: (unproj(px[k_], zg).tolist() if px[k_] is not None else None) for k_ in OBJS}}
        for t in range(0, T, a.stride):
            it = ds[start[e] + t]
            can = Image.new("RGB", (W, H_), BG)
            ext = Image.fromarray(img(it["observation.images.ext"])).resize((int(448 * S), int(252 * S)), Image.BICUBIC)
            can.paste(ext, (EX, EY))
            wr = Image.fromarray(img(it["observation.images.wrist"], 0.45)).resize((WRW, int(WRW * 252 / 448)), Image.BICUBIC)
            can.paste(wr, (RX, EY + 44))
            ov = Image.new("RGBA", (W, H_), (0, 0, 0, 0)); d = ImageDraw.Draw(ov)
            now = fk(it["observation.state"][:6].numpy()[None])[0]
            demo = fk(it["action"][:, :6].numpy())
            path(d, proj(np.r_[now[None], demo]), DEMO, 12, 150, end=False)
            txt = ImageDraw.Draw(can)
            t_s = t / 30
            phase = "reaching" if r["grasp_tick"] is None or t < r["grasp_tick"] else (
                "carrying to the plate" if r["release_tick"] is None or t < r["release_tick"] else "after the release")
            cards = []
            if a.mode == "camera":
                if r["grasp_tick"] is not None and t >= r["grasp_tick"] - 10:
                    pt = proj(place_true[None])[0]; cross(d, pt, DEMO)
                for pol, run, col in zip(pols, runs, (C_WR, C_2C)):
                    p = plan(pol, it, tmpl.format(r["object"]), noise)
                    path(d, proj(np.r_[now[None], fk(p[:, :6])]), col, 9)
                    pl, k = place_of(p)
                    err = None
                    if r["grasp_tick"] is not None and t >= r["grasp_tick"]:
                        ring(d, proj(pl[None])[0], col); err = float(np.linalg.norm(pl[:2] - place_true[:2]))
                    sc = score.get(run, {}).get(e)
                    cards.append((col, "wrist only" if "wrist" in run else "wrist + external",
                                  f"{err:.0f} mm" if err is not None else "—",
                                  (f"episode score {sc:.0f} mm" if sc is not None else "")))
            else:
                objs = {k_: o["xy"][k_] for k_ in OBJS} if o else {}
                for k_, xy in objs.items():
                    if xy is None or o["px"].get(k_) is None: continue
                    q = np.array(o["px"][k_]) * S + np.array([EX, EY]); ring(d, q, OCOL[k_], 24, 6)
                    d.text((q[0], q[1] + 32), RU[k_], font=font(36, True), fill=OCOL[k_] + (255,), anchor="mt",
                           stroke_width=4, stroke_fill=(20, 20, 20, 255))
                ends = {}
                for k_ in OBJS:
                    p = plan(pols[0], it, tmpl.format(k_), noise); xyz = fk(p[:, :6])
                    path(d, proj(np.r_[now[None], xyz]), OCOL[k_], 9); ends[k_] = xyz[:, :2]
                if o and all(o["xy"][k_] is not None for k_ in OBJS):
                    for k_ in OBJS:
                        ch = choose(ends[k_], [o["xy"][q] for q in OBJS])
                        cards.append((OCOL[k_], f"command \"{RU[k_]}\"", "→ " + (RU[OBJS[ch]] if ch >= 0 else "no move"), ""))
            if a.flat: drop(d, proj(now[None], flat=False)[0], proj(now[None])[0])
            can = Image.alpha_composite(can.convert("RGBA"), ov).convert("RGB"); txt = ImageDraw.Draw(can)
            # header
            title = ("Where does the plan take the object? With and without the external camera" if a.mode == "camera"
                     else f"One scene, three commands, the same start noise ({'wrist + external' if '2cam' in a.run else 'wrist only'})")
            head = f"t = {t_s:3.1f} s · {phase}"
            txt.text((EX, 30), head, font=font(36), fill=INK)
            if a.mode == "camera" and r["release_tick"] is not None and r["release_tick"] - 45 <= t <= r["release_tick"] - 30:
                tx = EX + 24 + int(txt.textlength(head, font=font(36)))
                lab_ = "scoring window"; wl_ = int(txt.textlength(lab_, font=font(32, True)))
                txt.rounded_rectangle([tx, 26, tx + wl_ + 32, 76], 8, fill=C_2C); txt.text((tx + 16, 32), lab_, font=font(32, True), fill=BG)
            txt.text((RX, EY - 2), "wrist camera", font=font(30), fill=INK2)
            lab_e = "external camera"; we_ = int(txt.textlength(lab_e, font=font(30)))
            txt.rounded_rectangle([EX + 8, EY + 8, EX + 28 + we_, EY + 52], 6, fill=(20, 20, 20))
            txt.text((EX + 18, EY + 12), lab_e, font=font(30), fill=(255, 255, 255))
            # cards
            y = EY + 44 + int(WRW * 252 / 448) + 22
            if a.mode == "command":
                txt.text((RX, y), f"operator takes the {RU[r['object']]}", font=font(30, True), fill=INK); y += 48
            for col, name, val, sub in cards:
                hh = 132 if sub else 104
                txt.rounded_rectangle([RX, y, RX + RW, y + hh], 10, fill=CARD)
                txt.rectangle([RX, y, RX + 10, y + hh], fill=col)
                txt.text((RX + 26, y + 8), name, font=font(30), fill=INK2)
                txt.text((RX + 26, y + 44), val, font=font(46, True), fill=INK)
                if sub: txt.text((RX + 26, y + 98), sub, font=font(26), fill=INK2)
                y += hh + 12
            # legend under the external frame
            ly = EY + int(252 * S) + 22; lx = EX
            items = ([(DEMO, "line", "operator, next 1.7 s"), (C_WR, "line", "wrist only"),
                      (C_2C, "line", "wrist + external"), (DEMO, "x", "operator released")] if a.mode == "camera" else
                     [(DEMO, "line", "operator, next 1.7 s")] + [(OCOL[k_], "line", f"\"{RU[k_]}\"") for k_ in OBJS])
            if a.flat: items = items + [(None, "drop", "gripper point")]
            sw, gap = 36, 22  # legend sample width and gap between items
            for col, kind, lab in items:
                if kind == "line":
                    if col == DEMO: txt.line([(lx, ly + 18), (lx + sw, ly + 18)], fill=(140, 140, 140), width=12)
                    txt.line([(lx, ly + 18), (lx + sw, ly + 18)], fill=col, width=8)
                elif kind == "x": cross(txt, (lx + sw // 2, ly + 18), (60, 60, 60), 14, 5)
                elif kind == "drop":
                    cx = lx + sw // 2
                    for yy in range(ly - 4, ly + 40, 10): txt.line([(cx, yy), (cx, yy + 5)], fill=(60, 60, 60), width=3)
                    txt.ellipse([cx - 8, ly - 10, cx + 8, ly + 6], fill=(255, 255, 255), outline=(20, 20, 20), width=3)
                txt.text((lx + sw + 10, ly), lab, font=font(30), fill=INK2); lx += sw + 10 + int(txt.textlength(lab, font=font(30))) + gap
            fr = np.asarray(can)
            for pk in stream.encode(__import__("av").VideoFrame.from_ndarray(fr, format="rgb24")):
                out.mux(pk)
            n_written += 1
            if a.max_frames and n_written >= a.max_frames: break
            if n_written == 1 or t == (T // 2 // a.stride) * a.stride:
                Image.fromarray(fr).save(a.out.replace(".mp4", f"_still_{e}_{t}.jpg"), quality=90)
        print("episode", e, "done, frames", n_written, flush=True)
    for pk in stream.encode(): out.mux(pk)
    out.close(); print("saved", a.out)


if __name__ == "__main__":
    main()
