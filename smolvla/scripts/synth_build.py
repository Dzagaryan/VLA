"""Synthetic re-layout of the external camera for the three-object scenes (things_v2, more_* groups).

Why: in the recorded data each object was demonstrated in its own session with similar layouts, so the layout gives
the target away (layout_leak.py: 77%) and the policy never needs the command. Here, for pre-grasp frames, the three
objects are cut out of the external image (SAM 2, prompted by the colour-blob pixel of each object), the holes are
inpainted, and the objects are pasted back so that
  * the place the human's arm goes to (the original target's spot) holds a target chosen in turn as fish, pig, corn
    (3 variants per frame), and the command will name that object;
  * the two other objects sit at table positions taken from episodes of the other groups (min 120 mm apart, away
    from the plate).
So in every synthetic image there are three plausible targets and only the command says which one the arm goes to.
The robot state, actions and the wrist image are untouched (training hides the wrist image before the grasp).

Frames: from 0 to the grasp, stride 2, while the gripper (ee_pose xy) is >= 150 mm from every object, so the arm
does not overlap the objects. Masks are checked per frame (area and centroid against the episode's median).
Output: /storage/fish_vla/synth/relayout_ext.u8 (N x 252 x 448 x 3 uint8) + relayout_ext.json (one row per image),
and viz/synth/relayout_preview_*.jpg.
usage (inside amir_nas_gpu, GPU): venv/bin/python scripts/synth_build.py
"""
import json, os, sys
import cv2
import numpy as np, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "2")))
import frame_cache

frame_cache.patch()
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from transformers import Sam2Model, Sam2Processor
from PIL import Image

ROOT = "/storage/fish_vla/lerobot/things_v2"
OUT = "/storage/fish_vla/synth"
OBJS = ["fish", "pig", "corn"]
STRIDE, NEAR_MM, MIN_SEP, PLATE_SEP = 1, 130.0, 100.0, 120.0  # frames: stride 1, up to the motion onset + 10
os.makedirs(OUT, exist_ok=True); os.makedirs("/storage/fish_vla/viz/synth", exist_ok=True)

rep = {r["episode"]: r for r in json.load(open(f"{ROOT}/build_report.json"))}
sp = json.load(open(f"{ROOT}/splits.json"))
split_of = {e: s for s in ("train", "val", "test") for e in sp[s]}
ox = json.load(open("/storage/fish_vla/viz/object_xy.json")); oxy = ox["episodes"]
Hinv = np.linalg.inv(np.array(ox["homography"])).astype(np.float64)
ds = LeRobotDataset("local/things_v2", root=ROOT, video_backend="pyav")
start = {e: int(ds.meta.episodes[e]["dataset_from_index"]) for e in rep}
ee = np.stack(ds.hf_dataset["observation.ee_pose"])[:, :2]

eps = [e for e, r in rep.items() if r["group"] != "fish2cam" and not r["shifted"] and e in split_of
       and r["grasp_tick"] is not None and r["name"] in oxy and all(oxy[r["name"]]["xy"].get(k) for k in OBJS)]
plate = np.median([rep[e]["place_xyz_mm"][:2] for e in eps if rep[e]["place_xyz_mm"]], 0)
# clean plates: for frame index t (every 6th), the per-pixel median of the external frames at t over all episodes of all
# groups. Within one session the objects sit in similar places (that is the leak), but across 166 episodes of four
# groups any pixel is free of objects in most of them, so the median is the empty table; the same t keeps the
# camera's warm-up brightness. Holes are filled from the nearest t, scaled to the ring around the hole.
TMAX, TSTEP = 120, 6
CLEAN = {}
allq = [q for q, r in rep.items() if not r["shifted"]]
for t in range(0, TMAX, TSTEP):
    fr = [(ds[start[q] + t]["observation.images.ext"].permute(1, 2, 0).numpy() * 255).astype(np.uint8) for q in allq if t < rep[q]["frames"]]
    CLEAN[t] = np.median(np.stack(fr), 0).astype(np.float32)
Image.fromarray(CLEAN[30].astype(np.uint8)).save("/storage/fish_vla/viz/synth/clean_all_t30.jpg", quality=90)
print("clean plates", len(CLEAN), flush=True)
print("episodes", len(eps), "plate xy", plate.round(1), flush=True)


def to_px(xy):
    p = cv2.perspectiveTransform(np.asarray(xy, np.float64).reshape(-1, 1, 2), Hinv)[:, 0]
    return p


def local_scale(xy):
    p = to_px(np.array([xy, [xy[0] + 10, xy[1]], [xy[0], xy[1] + 10]]))
    a, b = p[1] - p[0], p[2] - p[0]
    return np.sqrt(abs(a[0] * b[1] - a[1] * b[0]))


dev = "cuda"
model = Sam2Model.from_pretrained("facebook/sam2.1-hiera-small").to(dev).eval()
proc = Sam2Processor.from_pretrained("facebook/sam2.1-hiera-small")


def sam_masks(img, pts, biggest_last=True, plate_area=None):
    """3 candidate masks per prompt; objects take the smallest confident one (a fish mask that spills onto the table
    is larger), the plate (last prompt) the largest confident one (disc with its cross)"""
    inp = proc(images=Image.fromarray(img), input_points=[[[list(map(float, p))] for p in pts]],
               input_labels=[[[1] for _ in pts]], return_tensors="pt").to(dev)
    with torch.no_grad():
        out = model(**inp, multimask_output=True)
    ms = proc.post_process_masks(out.pred_masks.cpu(), inp["original_sizes"])[0].numpy() > 0  # (n, 3, H, W)
    sc = out.iou_scores[0].cpu().numpy()  # (n, 3)
    keep_m, keep_s = [], []
    for i in range(len(pts)):
        cand = [j for j in range(3) if sc[i, j] >= 0.7 and ms[i, j].sum() > 0] or [int(sc[i].argmax())]
        areas = [ms[i, j].sum() for j in cand]
        if biggest_last and i == len(pts) - 1:
            # plate: the most confident candidate of plausible size (1500..8000 px; the largest ones are the table)
            okc = [j_ for j_ in range(3) if 1500 <= ms[i, j_].sum() <= 8000]
            j = max(okc, key=lambda j_: sc[i, j_]) if okc else cand[int(np.argmax(areas))]
        else:
            j = cand[int(np.argmin(areas))]
        mk = ms[i, j]
        if biggest_last and i == len(pts) - 1 and mk.sum() > 0:  # plate: fill its convex hull (the cross is inside)
            cs, _ = cv2.findContours(mk.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            hull = cv2.convexHull(np.concatenate(cs)); mk = np.zeros_like(mk, np.uint8); cv2.fillConvexPoly(mk, hull, 1); mk = mk.astype(bool)
        keep_m.append(mk); keep_s.append(sc[i, j])
    return np.stack(keep_m), np.array(keep_s)


def sam_plate(img, center):
    """plate mask from a box prompt around the release point (a point prompt often lands on the table); the most
    confident candidate of plausible size, filled to its convex hull (the black cross inside)"""
    x, y = float(center[0]), float(center[1])
    inp = proc(images=Image.fromarray(img), input_boxes=[[[x - 55, y - 40, x + 55, y + 40]]], return_tensors="pt").to(dev)
    with torch.no_grad():
        out = model(**inp, multimask_output=True)
    ms = proc.post_process_masks(out.pred_masks.cpu(), inp["original_sizes"])[0][0].numpy() > 0; sc = out.iou_scores[0, 0].cpu().numpy()
    okc = [j for j in range(ms.shape[0]) if 1500 <= ms[j].sum() <= 8000]
    if not okc:
        return np.zeros(ms.shape[1:], bool), 0.0
    j = max(okc, key=lambda j_: sc[j_]); mk = ms[j].astype(np.uint8)
    cs, _ = cv2.findContours(mk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = cv2.convexHull(np.concatenate(cs)); mk = np.zeros_like(mk); cv2.fillConvexPoly(mk, hull, 1)
    return mk.astype(bool), float(sc[j])


def fill_from_clean(img, hole, clean, sigma=25.0):
    """fill holes with the clean plate times a smooth per-channel brightness map img/clean (normalized convolution
    over the pixels around the holes); where the map has little support, the gain of a ring around that hole"""
    img_f = img.astype(np.float32); valid = (cv2.dilate(hole, np.ones((5, 5), np.uint8)) == 0).astype(np.float32)
    k = (0, 0)
    num = cv2.GaussianBlur(img_f * valid[..., None], k, sigma); den = cv2.GaussianBlur(clean * valid[..., None], k, sigma)
    sup = cv2.GaussianBlur(valid, k, sigma)[..., None]
    ratio = num / np.maximum(den, 1.0)
    out = img_f.copy()
    n, lab = cv2.connectedComponents((hole > 0).astype(np.uint8))
    for c in range(1, n):
        h = (lab == c).astype(np.uint8)
        ring = (cv2.dilate(h, np.ones((21, 21), np.uint8)) > 0) & (valid > 0)
        if ring.sum() < 20:
            continue
        g = np.median(img_f[ring], 0) / np.maximum(np.median(clean[ring], 0), 1)
        r_ = np.where(sup > 0.15, ratio, g)
        r_ = np.clip(r_, 0.8 * g, 1.2 * g)
        a = cv2.GaussianBlur(h.astype(np.float32), (9, 9), 0)[..., None]
        a = np.maximum(a, h[..., None].astype(np.float32))
        out = out * (1 - a) + clean * r_ * a
    return np.clip(out, 0, 255).astype(np.uint8)


def paste(canvas, rgb, alpha, center):
    """alpha-paste a crop (h x w) with its mask centroid at `center` (x, y) px"""
    ys, xs = np.nonzero(alpha > 0.5)
    cy, cx = ys.mean(), xs.mean()
    x0, y0 = int(round(center[0] - cx)), int(round(center[1] - cy))
    H, W = canvas.shape[:2]; h, w = alpha.shape
    ax0, ay0, ax1, ay1 = max(0, -x0), max(0, -y0), min(w, W - x0), min(h, H - y0)
    if ax1 <= ax0 or ay1 <= ay0:
        return False
    a = alpha[ay0:ay1, ax0:ax1, None]
    reg = canvas[y0 + ay0:y0 + ay1, x0 + ax0:x0 + ax1]
    reg[:] = (reg * (1 - a) + rgb[ay0:ay1, ax0:ax1] * a).astype(np.uint8)
    return True


# distractor pool: object positions of the other groups
pool = {e: [oxy[rep[q]["name"]]["xy"][k] for q in eps if q != e for k in OBJS] for e in eps}
# (places where any object lay in the other episodes, any group: within one session the objects cluster too tightly
# to place two more objects and the plate without overlap; the leak check on the result says how much the positions
# still name the target)
# the plate is moved too (its place differs by session, so it would name the session): to a release point of another group
plate_pool = {e: [rep[q]["place_xyz_mm"][:2] for q in eps if q != e and rep[q]["place_xyz_mm"]] for e in eps}
states_all = np.stack(ds.hf_dataset["observation.state"])[:, :6]


def motion_onset(e):
    """first frame where the joint speed exceeds 8 deg/s for 3 frames in a row (as eval_core.py)"""
    st = states_all[start[e]:start[e] + rep[e]["frames"]]
    fast = np.linalg.norm(np.diff(st, axis=0), axis=1) * 30 > 8
    for i in range(len(fast) - 2):
        if fast[i] and fast[i + 1] and fast[i + 2]:
            return i
    return 0


def mask_at(al, center, shape=(252, 448)):
    """full-frame binary footprint of a crop's alpha placed with its centroid at center"""
    out = np.zeros(shape, np.float32); paste_alpha(out, al, center); return out > 0.5


def paste_alpha(canvas, al, center):
    ys, xs = np.nonzero(al > 0.5); cy, cx = ys.mean(), xs.mean()
    x0, y0 = int(round(center[0] - cx)), int(round(center[1] - cy)); H, W = canvas.shape[:2]; h, w = al.shape
    ax0, ay0, ax1, ay1 = max(0, -x0), max(0, -y0), min(w, W - x0), min(h, H - y0)
    if ax1 > ax0 and ay1 > ay0:
        canvas[y0 + ay0:y0 + ay1, x0 + ax0:x0 + ax1] = np.maximum(canvas[y0 + ay0:y0 + ay1, x0 + ax0:x0 + ax1], al[ay0:ay1, ax0:ax1])
ITEMS = OBJS + ["plate"]


def in_frame(c, margin=28):
    p = to_px(c)[0]
    return margin <= p[0] <= 448 - margin and 100 + margin <= p[1] <= 252 - margin

rows, imgs, skipped = [], [], {"near": 0, "mask": 0, "place": 0}
ep_why = {}
for n_ep, e in enumerate(eps):
    r = rep[e]; o = oxy[r["name"]]; T = r["object"]
    xy = {k: np.array(o["xy"][k], float) for k in OBJS}; px = {k: np.array(o["px"][k], float) for k in OBJS}
    if not r["place_xyz_mm"]:
        continue
    xy["plate"] = np.array(r["place_xyz_mm"][:2], float); px["plate"] = to_px(xy["plate"])[0]
    # the objects and the plate do not move before the grasp and the camera is fixed, so the masks come from ONE
    # bright reference frame (the last one before the arm gets near the objects; early frames are dark: camera
    # warm-up) and are used for every frame from 0 to the motion onset + 10
    t_near = next((t for t in range(r["grasp_tick"]) if min(np.linalg.norm(ee[start[e] + t] - xy[k]) for k in OBJS) < NEAR_MM), r["grasp_tick"])
    t_ref = t_near - 1; t_end = min(t_near, motion_onset(e) + 10)
    if t_ref < 0 or t_end <= 0:
        skipped["near"] += 1; continue
    img_ref = (ds[start[e] + t_ref]["observation.images.ext"].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
    ls_ = local_scale(xy["plate"]) / 10.0  # px per mm (square root of the local area scale)
    m_obj, sc_obj = sam_masks(img_ref, [px[k] for k in OBJS], biggest_last=False)
    m_pl, sc_pl = sam_plate(img_ref, px["plate"])
    m_ref = np.concatenate([m_obj, m_pl[None]]); sc_ref = np.append(sc_obj, sc_pl)
    print("ep", e, "plate area", int(m_ref[3].sum()), "exp", int(np.pi * (100 * ls_) ** 2), "score", round(float(sc_ref[3]), 2), "obj areas", [int(m_ref[i].sum()) for i in range(3)], "scores", [round(float(x), 2) for x in sc_ref[:3]], flush=True)
    data = []
    for t in range(0, t_end, STRIDE):
        img = (ds[start[e] + t]["observation.images.ext"].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
        data.append((t, img, m_ref, sc_ref))
    areas = np.array([[m_ref[i].sum() for i in range(4)]], float); med = areas[0]
    rng_ep = [np.random.default_rng(1000 * e + v) for v in range(3)]
    # distractor positions per variant, fixed over the episode's frames
    lay = []
    mref = data[0][2] if data else None

    def footprint(k, c, is_target=False):
        al = cv2.GaussianBlur(mref[ITEMS.index(k)].astype(np.float32), (3, 3), 0)
        ys, xs = np.nonzero(al > 0.5); al = al[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        sc_ = local_scale(c) / local_scale(xy[k])
        if abs(sc_ - 1) > 0.03:
            al = cv2.resize(al, (max(2, int(round(al.shape[1] * sc_))), max(2, int(round(al.shape[0] * sc_)))))
        return cv2.dilate(mask_at(al, px[T] if is_target else to_px(c)[0]).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0

    for v in range(3):
        tgt = OBJS[v]; others = [k for k in OBJS if k != tgt]
        if mref is None or not 0.75 <= local_scale(xy[T]) / local_scale(xy[tgt]) <= 1.33:
            lay.append(None); continue
        pos = {tgt: xy[T]}; occ = footprint(tgt, xy[T], True)
        for k, cands in [("plate", plate_pool[e])] + [(k, pool[e]) for k in others]:
            cands = np.array(cands, float); order_ = rng_ep[v].permutation(len(cands))[:200]; done = False
            for ci in order_:
                c = cands[ci]
                if not 0.8 <= local_scale(c) / local_scale(xy[k]) <= 1.25 or not in_frame(c, 10):
                    continue
                fp = footprint(k, c)
                ys, xs = np.nonzero(fp)
                if xs.min() <= 0 or xs.max() >= 447 or ys.max() >= 251 or ys.min() < 100:
                    continue
                if (fp & occ).any():
                    continue
                pos[k] = c; occ |= fp; done = True; break
            if not done:
                break
        lay.append(pos if len(pos) == 4 else None)
    for (t, img, m, sc) in data:
        ar = areas[0]
        why = None
        if not all(med[i] > 0 and 0.5 <= ar[i] / med[i] <= 2.0 and 120 <= ar[i] <= 9000 and sc[i] >= 0.5 for i in range(3)):
            why = "obj_mask"
        elif not (med[3] > 0 and 1500 <= ar[3] <= 8000 and sc[3] >= 0.3):
            why = "plate_mask"
        else:
            dil = [cv2.dilate(m[i].astype(np.uint8), np.ones((3, 3), np.uint8)) for i in range(4)]
            if any((m[i] & m[j]).sum() > 0.1 * min(m[i].sum(), m[j].sum()) for i in range(3) for j in range(i + 1, 3)) or any((m[i] & m[3]).sum() > 0.2 * m[i].sum() for i in range(3)):
                why = "touch"  # touching objects (or an object on the plate): crops would carry each other's pixels
        if why is None:
            cl = CLEAN[min(int(round(t_ref / TSTEP)) * TSTEP, TMAX - TSTEP)]
            g_ = np.median(img_ref.reshape(-1, 3), 0) / np.maximum(np.median(cl.reshape(-1, 3), 0), 1)
            for i in range(3):  # a mask that is mostly table (low contrast fish spilling onto the table): reject
                d_ = np.abs(img_ref[m[i]].astype(np.float32) - cl[m[i]] * g_).mean()
                if d_ < 14:
                    why = "bg_like"; break
        if why is None:
            for i in range(4):
                ys, xs = np.nonzero(m[i])
                if xs.min() <= 1 or xs.max() >= 446 or ys.max() >= 250:
                    why = "border"; break  # an object cut by the frame edge: its outside part would stay behind
        good = why is None
        if good:
            for i, k in enumerate(ITEMS):
                ys, xs = np.nonzero(m[i])
                if np.hypot(xs.mean() - px[k][0], ys.mean() - px[k][1]) > (70 if k == "plate" else 30):
                    good = False; why = "centroid_" + k
        if not good:
            skipped["mask"] += 1; skipped[why] = skipped.get(why, 0) + 1; ep_why.setdefault(e, why); continue
        hole0 = m.any(0)
        crops = {}
        for i, k in enumerate(ITEMS):
            ys, xs = np.nonzero(m[i]); y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
            crops[k] = (img[y0:y1, x0:x1].astype(np.float32), cv2.GaussianBlur(m[i][y0:y1, x0:x1].astype(np.float32), (3, 3), 0))
        for v in range(3):
            pos = lay[v]
            if pos is None:
                skipped["place"] += 1; ep_why.setdefault(e, "place_v%d" % v); continue
            order = ["plate"] + sorted(OBJS, key=lambda k: to_px(pos[k])[0][1])  # plate first, then far (small y) first
            placed = []
            for k in order:
                rgb, al = crops[k]
                s = local_scale(pos[k]) / local_scale(xy[k])
                if abs(s - 1) > 0.03:
                    nh, nw = max(2, int(round(al.shape[0] * s))), max(2, int(round(al.shape[1] * s)))
                    rgb = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR); al = cv2.resize(al, (nw, nh), interpolation=cv2.INTER_LINEAR)
                ctr = px[T] if k == OBJS[v] else to_px(pos[k])[0]  # the target sits exactly on the original target's pixel
                placed.append((rgb, al, ctr))
            # fill patches are faintly visible: give every pasted item a patch under it, plus one empty decoy patch at
            # another grasp spot of the group, so a patch says nothing about where the target or the old layout is
            hole = hole0.copy()
            for rgb, al, ctr in placed:
                hole |= mask_at(al, ctr)
            dec = [c for c in np.array(pool[e], float) if in_frame(c, 40) and all(np.linalg.norm(c - p) >= MIN_SEP for p in pos.values())]
            if dec:
                c = dec[int(rng_ep[v].integers(len(dec)))]; k_ = OBJS[int(rng_ep[v].integers(3))]
                hole |= mask_at(crops[k_][1], to_px(c)[0])
            hole = cv2.dilate(hole.astype(np.uint8) * 255, np.ones((13, 13), np.uint8))
            can = fill_from_clean(img, hole, CLEAN[min(int(round(t / TSTEP)) * TSTEP, TMAX - TSTEP)]).astype(np.float32)
            for rgb, al, ctr in placed:
                paste(can, rgb, al, ctr)
            imgs.append(np.clip(can, 0, 255).astype(np.uint8))
            rows.append({"ep": int(e), "frame": int(t), "v": v, "target": OBJS[v], "orig_target": T, "split": split_of[e],
                         "xy": {k: [float(pos[k][0]), float(pos[k][1])] for k in ITEMS}})
    if n_ep % 10 == 0:
        print(n_ep, "episodes,", len(rows), "images, skipped", skipped, flush=True)
    if n_ep % 8 == 0 and data:
        t, img = data[0][0], data[0][1]; sel = [i for i, rw in enumerate(rows) if rw["ep"] == e and rw["frame"] == t]
        if sel:
            Image.fromarray(np.concatenate([img] + [imgs[i] for i in sel], 1)).save(f"/storage/fish_vla/viz/synth/relayout_preview_{e}.jpg", quality=88)

from collections import Counter
print("episodes with images", len({r_["ep"] for r_ in rows}), "of", len(eps), "; first reason per episode without all images:", Counter(ep_why.values()))
print("plate mask areas / scores of failing episodes:", flush=True)
NAME = os.environ.get("SYNTH_NAME", "relayout_ext")
arr = np.stack(imgs); arr.tofile(f"{OUT}/{NAME}.u8")
json.dump({"shape": list(arr.shape), "rows": rows, "plate_xy": plate.tolist(), "skipped": skipped}, open(f"{OUT}/{NAME}.json", "w"))
_rs = np.random.default_rng(0); _pick = _rs.choice(len(imgs), size=24, replace=len(imgs) < 24)
_g = np.stack([imgs[i] for i in _pick]).reshape(6, 4, 252, 448, 3).transpose(0, 2, 1, 3, 4).reshape(6 * 252, 4 * 448, 3)
Image.fromarray(_g).save(f"/storage/fish_vla/viz/synth/{NAME}_random24.jpg", quality=85)
json.dump({"shape": list(arr.shape), "rows": rows, "plate_xy": plate.tolist(), "skipped": skipped}, open(f"{OUT}/{NAME}.json", "w"))
print("saved", arr.shape, "skipped", skipped, "by split", {s: sum(r_["split"] == s for r_ in rows) for s in ("train", "val", "test")})
