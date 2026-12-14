"""Object positions on the table in robot coordinates, for the command-choice metric. CPU only.

1. Colour segmentation of an early external frame (0.5 s; gray-world corrected and resized as in build_v2):
   pig = pink, corn = yellow, fish = blue-grey; only below the wooden plank (the table), largest blob per colour.
2. Pixel -> robot xy: a homography of the table plane, fitted (RANSAC) on pairs
   (pixel centre of the demonstrated object, gripper xy at the grasp from motion.csv) over all good episodes
   filmed from the main camera position. Episodes from the moved camera (fish2cam 161332..161804) get no positions.
Writes /storage/fish_vla/viz/object_xy.json {episode name: {object: [x_mm, y_mm] | None}} plus fit residuals,
and viz/object_xy_check.jpg (detections drawn on a sample of frames).
usage: venv/bin/python scripts/object_xy.py
"""
import glob, json, os, sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_v2 import BAD, SHIFTED, H, W, gray_world, resize, grasp_release

SRC = "/storage/fish_vla/extracted_v2"; OUT = "/storage/fish_vla/viz"
Y_TABLE = 100  # rows above this (in the 252 x 448 frame) are behind the plank: other toys live there
OBJS = ("fish", "pig", "corn")


def masks(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.int32)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]  # OpenCV hue 0..179
    m = {"pig": (((h <= 12) | (h >= 165)) & (s >= 50) & (s <= 170) & (v >= 120)),
         "corn": ((h >= 18) & (h <= 35) & (s >= 110) & (v >= 110)),
         "fish": ((h >= 95) & (h <= 125) & (s >= 35) & (v >= 60) & (v <= 220))}
    roi = np.zeros(img.shape[:2], bool); roi[Y_TABLE:, :] = True
    return {k: (x & roi).astype(np.uint8) for k, x in m.items()}


def blob_centre(mask, min_px=40):
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, stats, cen = cv2.connectedComponentsWithStats(mask)
    if n <= 1:
        return None
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return cen[k].tolist() if stats[k, cv2.CC_STAT_AREA] >= min_px else None


def main():
    cv2.setNumThreads(2)
    rows = []
    for f in sorted(glob.glob(SRC + "/*.npz")):
        name = os.path.basename(f)[:-4]; sess = name.split("_")[-1]
        if sess in BAD:
            continue
        z = np.load(f, mmap_mode="r")
        et = z["ext_t_ns"]; i = int(np.searchsorted(et, et[0] + 0.5e9))
        img = resize(gray_world(np.array(z["ext_rgb"][i])))
        cols = list(z["motion_cols"]); m = z["motion"]
        g, rel = grasp_release(m[:, cols.index("grip_pos")] / 1000.0, z["motion_t_ns"].astype(np.float64))
        grasp_xy = (m[g, [cols.index("x_um"), cols.index("y_um")]] / 1000.0).tolist()
        mk = masks(img)
        rows.append({"name": name, "object": str(z["object"]), "shifted": sess in SHIFTED, "img": img,
                     "px": {k: blob_centre(mk[k]) for k in OBJS}, "grasp_xy": grasp_xy})
    main_cam = [r for r in rows if not r["shifted"] and r["px"][r["object"]] is not None]
    src = np.array([r["px"][r["object"]] for r in main_cam], np.float32)
    dst = np.array([r["grasp_xy"] for r in main_cam], np.float32)
    Hm, inl = cv2.findHomography(src, dst, cv2.RANSAC, 30.0)
    proj = cv2.perspectiveTransform(src[:, None], Hm)[:, 0]
    res = np.linalg.norm(proj - dst, axis=1)
    # leave-one-out residuals (honest accuracy of the mapping)
    loo = []
    for j in range(len(src)):
        keep = np.arange(len(src)) != j
        Hj, _ = cv2.findHomography(src[keep], dst[keep], cv2.RANSAC, 30.0)
        loo.append(float(np.linalg.norm(cv2.perspectiveTransform(src[j:j + 1, None], Hj)[0, 0] - dst[j])))
    loo = np.array(loo)
    out = {"homography": Hm.tolist(), "n_pairs": int(len(src)), "inliers": int(inl.sum()),
           "fit_residual_mm_median": float(np.median(res)), "loo_residual_mm_median": float(np.median(loo)),
           "loo_residual_mm_p90": float(np.percentile(loo, 90)), "episodes": {}}
    missing = {k: 0 for k in OBJS}
    for r in rows:
        d = {}
        for k in OBJS:
            p = r["px"][k]
            if r["shifted"] or p is None:
                d[k] = None
                if not r["shifted"] and (k == r["object"] or not r["name"].startswith("fish2cam")):
                    missing[k] += 1
            else:
                d[k] = cv2.perspectiveTransform(np.array([[p]], np.float32), Hm)[0, 0].tolist()
        out["episodes"][r["name"]] = {"xy": d, "px": r["px"], "object": r["object"]}
    out["missing_detections"] = missing
    json.dump(out, open(OUT + "/object_xy.json", "w"), indent=1)
    print({k: v for k, v in out.items() if k not in ("episodes", "homography")})
    # check sheet: 24 more_* episodes + 6 fish2cam
    pick = [r for r in rows if not r["name"].startswith("fish2cam")][::4][:24] + \
           [r for r in rows if r["name"].startswith("fish2cam")][::15][:6]
    col = {"fish": (0, 120, 255), "pig": (255, 0, 160), "corn": (255, 200, 0)}
    tiles = []
    for r in pick:
        im = r["img"].copy()
        cv2.line(im, (0, Y_TABLE), (W, Y_TABLE), (255, 255, 255), 1)
        for k in OBJS:
            if r["px"][k] is not None:
                x, y = (int(v) for v in r["px"][k])
                cv2.circle(im, (x, y), 7, col[k], 2); cv2.putText(im, k, (x + 8, y), 0, 0.4, col[k], 1)
        cv2.putText(im, r["name"][:6] + r["name"][-6:] + " " + r["object"], (4, 14), 0, 0.4, (255, 255, 255), 1)
        tiles.append(cv2.resize(im, (W // 2, H // 2)))
    while len(tiles) % 6:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.concatenate([np.concatenate(tiles[i:i + 6], 1) for i in range(0, len(tiles), 6)], 0)
    cv2.imwrite(OUT + "/object_xy_check.jpg", cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])


if __name__ == "__main__":
    main()
