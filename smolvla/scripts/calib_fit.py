"""Fit a pinhole camera (fx = fy scanned, principal point at the centre, no distortion) per camera position from hand-marked
gripper pixels (fingertip midpoint, 448x252 frame) and the gripper position from the learned kinematics (mm).
Writes /storage/fish_vla/viz/calib/cams.json: {cam: {K, rvec, tvec, rmse_px, per-point residuals}}.
usage: venv/bin/python scripts/calib_fit.py"""
import json
import cv2
import numpy as np
M = {r["name"]: r["xyz"] for r in json.load(open("/storage/fish_vla/viz/calib/meta.json"))}
PTS = {  # hand-marked fingertip midpoints, pixels in the 448 x 252 external frame
    "A": {"ep9_t34": (307, 163), "ep9_t68": (293, 192), "ep9_t113": (177, 103), "ep9_t158": (128, 177), "ep9_t178": (123, 173),
          "ep53_t5": (178, 100), "ep53_t40": (175, 118), "ep53_t80": (183, 147), "ep53_t182": (285, 168), "ep53_t195": (283, 163)},
    "B": {"ep153_t75": (337, 107), "ep153_t150": (350, 155), "ep153_t214": (273, 110), "ep153_t278": (245, 163), "ep153_t303": (240, 160),
          "ep126_t98": (310, 147), "ep126_t142": (233, 115), "ep126_t187": (152, 167), "ep126_t205": (155, 155),
          "ep108_t24": (322, 115), "ep108_t48": (348, 157), "ep108_t73": (347, 170), "ep108_t105": (325, 148), "ep108_t137": (188, 133),
          "ep108_t170": (163, 155), "ep117_t71": (317, 125), "ep117_t107": (307, 137), "ep117_t141": (267, 107), "ep117_t175": (167, 113)},
}
import sys
FX = [float(sys.argv[1])] if len(sys.argv) > 1 else np.arange(200, 700, 5)
out = {}
for cam, pts in PTS.items():
    names = list(pts); X = np.array([M[n] for n in names], np.float64); U = np.array([pts[n] for n in names], np.float64)
    best = None
    for f in FX:
        K = np.array([[f, 0, 224], [0, f, 126], [0, 0, 1]], np.float64)
        ok, rv, tv = cv2.solvePnP(X, U, K, None, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok: continue
        rv, tv = cv2.solvePnPRefineLM(X, U, K, None, rv, tv)
        P, _ = cv2.projectPoints(X, rv, tv, K, None); r = np.linalg.norm(P[:, 0] - U, axis=1)
        if best is None or r.mean() < best[0]: best = (r.mean(), f, K, rv, tv, r)
    m, f, K, rv, tv, r = best
    # leave-one-out with fx fixed
    loo = []
    for j in range(len(names)):
        k = np.arange(len(names)) != j
        ok, rv2, tv2 = cv2.solvePnP(X[k], U[k], K, None); rv2, tv2 = cv2.solvePnPRefineLM(X[k], U[k], K, None, rv2, tv2)
        P, _ = cv2.projectPoints(X[j:j + 1], rv2, tv2, K, None); loo.append(float(np.linalg.norm(P[0, 0] - U[j])))
    ep_of = np.array([n.split("_")[0] for n in names]); loeo = {}
    for epn in sorted(set(ep_of)):
        k = ep_of != epn
        ok, rv2, tv2 = cv2.solvePnP(X[k], U[k], K, None, rv.copy(), tv.copy(), True); rv2, tv2 = cv2.solvePnPRefineLM(X[k], U[k], K, None, rv2, tv2)
        P, _ = cv2.projectPoints(X[~k], rv2, tv2, K, None); loeo[epn] = round(float(np.linalg.norm(P[:, 0] - U[~k], axis=1).mean()), 1)
    print(cam, "leave-one-episode-out mean px", loeo, flush=True)
    out[cam] = {"loeo": loeo, "K": K.tolist(), "rvec": rv.ravel().tolist(), "tvec": tv.ravel().tolist(), "fx": float(f), "mean_px": float(m),
                "loo_mean_px": float(np.mean(loo)), "res": {n: round(float(v), 1) for n, v in zip(names, r)}, "loo": {n: round(v, 1) for n, v in zip(names, loo)}}
    print(cam, "fx", f, "mean px", round(m, 1), "loo mean px", round(np.mean(loo), 1), out[cam]["res"], flush=True)
json.dump(out, open("/storage/fish_vla/viz/calib/cams.json", "w"), indent=1)
