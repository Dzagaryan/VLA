"""Core metrics on things_v2 (two-camera data): does the plan go to the named object, and does it put it on the plate.

A. Command choice (more_* episodes, all three objects found by object_xy.py). Start frames in the approach phase
   (from 1.5 s to 0.5 s before the grasp, every 5 frames). For each frame the policy plans with each of the three
   commands ("... fish / pig / corn ..."). The plan's gripper path comes from the learned FK and is cut at the step
   where the demonstration grasps. The chosen object is the one within 10 cm of the path end, else the one whose
   direction is closest (cosine) to the displacement; a path that moves less than 20 mm counts as "none".
   The same rule applied to the demonstrated chunk gives the rule's own accuracy.
   Output: 3x3 matrix (commanded -> chosen), balanced accuracy, 95% bootstrap over episodes.
B2. Heading to the plate (all episodes): start frames 0.3 .. 1.3 s after the grasp, every 5 frames; angle between
   the plan's xy displacement over the whole chunk and the direction from the gripper to the logged place point.
   Baseline: the direction to the mean train place point of the group.
B. Place point (all episodes). Start frames 1.5 .. 1.0 s before the release, every 5 frames. Predicted place =
   gripper xy at the first plan step where the predicted gripper opens (> 30 mm), else at the last step.
   Error = distance to the logged place point. Baselines: mean train place point of the group; current xy (hold).
C. External-frame swap (only for policies that see the external camera): same frames as B, the external image is
   replaced by the frame of another episode of the same group at the same phase (1.25 s before its release).
   Reported: shift of the predicted place and whether it moved towards the donor's place point.
usage: DATASET_ROOT=/storage/fish_vla/lerobot/things_v2 venv/bin/python scripts/eval_core.py --ckpt <...> --split val
       [--template 3] (held-out wording)
"""
import argparse, json, os, sys, time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "2")))
import frame_cache

frame_cache.patch()
ROOT = os.environ.get("DATASET_ROOT", "/storage/fish_vla/lerobot/things_v2")
REPO = "local/" + os.path.basename(ROOT.rstrip("/"))
OBJS = ["fish", "pig", "corn"]
GRIP_OPEN_MM = 30.0
EXT = "observation.images.ext"


DEV = os.environ.get("DEVICE", "cuda")


def load_fk():
    ck = torch.load("/storage/fish_vla/fk_mlp.pt", map_location="cpu")
    net = torch.nn.Sequential(torch.nn.Linear(12, 256), torch.nn.SiLU(), torch.nn.Linear(256, 256), torch.nn.SiLU(),
                              torch.nn.Linear(256, 256), torch.nn.SiLU(), torch.nn.Linear(256, 3))
    net.load_state_dict(ck["state_dict"]); net.eval()

    def fk(j):  # (..., 6) deg -> (..., 3) mm
        j = torch.deg2rad(torch.as_tensor(np.asarray(j), dtype=torch.float32))
        with torch.no_grad():
            return (net(torch.cat([torch.sin(j), torch.cos(j)], -1)) * ck["ys"] + ck["ym"]).numpy()
    return fk


def choose(path_xy, objs_xy, near=100.0, min_move=20.0, how=False):
    """object the path goes to: the object within `near` mm of the path end, else the one whose direction is
    closest (cosine) to the path displacement, or -1 if the path barely moves. how=True also returns the branch."""
    dist = [np.linalg.norm(path_xy[-1] - np.asarray(o)) for o in objs_xy]
    if min(dist) < near:
        return (int(np.argmin(dist)), "near") if how else int(np.argmin(dist))
    d = path_xy[-1] - path_xy[0]
    if np.linalg.norm(d) < min_move:
        return (-1, "still") if how else -1
    best, bc = -1, -2.0
    for k, o in enumerate(objs_xy):
        v = np.asarray(o) - path_xy[0]
        c = float(d @ v / (np.linalg.norm(d) * np.linalg.norm(v) + 1e-9))
        if c > bc:
            best, bc = k, c
    return (best, "cosine") if how else best


def boot(per_ep, fn, n=2000, seed=0):
    """95% bootstrap interval over episodes; per_ep: list of per-episode records, fn: records -> scalar"""
    rng = np.random.default_rng(seed); vals = []
    for _ in range(n):
        s = [per_ep[i] for i in rng.integers(len(per_ep), size=len(per_ep))]
        v = fn(s)
        if v is not None and np.isfinite(v):
            vals.append(v)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if vals else [np.nan, np.nan]


def bal_acc(recs):
    """recs: list of (commanded, chosen); mean over commanded classes of the hit rate"""
    accs = []
    for k in range(3):
        r = [c == k for (cm, c) in recs if cm == k]
        if r:
            accs.append(np.mean(r))
    return float(np.mean(accs)) if accs else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--template", type=int, default=0)
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--donor_phase", default="place", choices=["place", "start"],
                    help="donor external frame for C: near the donor's place (arm at its plate) or its first frame")
    ap.add_argument("--eps", default="", help="comma list of episodes (for a quick test)")
    ap.add_argument("--reword", type=int, default=-1, help="wording index for the rewording control (default: 3, or 0 if --template 3)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--skip", default="", help="comma list of parts to skip: A,B,C")
    ap.add_argument("--wrist_gate", action="store_true", help="black wrist image before the grasp (policies trained with WRIST_GATE=1)")
    ap.add_argument("--ablate", default="", choices=["", "black_ext", "black_wrist", "black_both", "empty_text"],
                    help="input ablation applied to every plan: black out a camera image or empty the command text")
    a = ap.parse_args()
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from policy_io import load_policy

    torch.manual_seed(a.seed)
    policy, pre, post = load_policy(a.ckpt, device=DEV)
    H = policy.config.chunk_size
    sees_ext = EXT in policy.rename_map
    sp = json.load(open(f"{ROOT}/splits.json")); eps = [int(x) for x in a.eps.split(",")] if a.eps else sp[a.split]; tmpl = sp["templates"][a.template]
    rep = {r["episode"]: r for r in json.load(open(f"{ROOT}/build_report.json"))}
    oxy = json.load(open("/storage/fish_vla/viz/object_xy.json"))["episodes"]
    leak = json.load(open("/storage/fish_vla/viz/layout_leak.json")).get("p_true_knn5_by_episode", {})
    ds = LeRobotDataset(REPO, root=ROOT, video_backend="pyav", delta_timestamps={"action": [k / 30 for k in range(H)]})
    start = {int(e): int(ds.meta.episodes[int(e)]["dataset_from_index"]) for e in rep}
    fk = load_fk()
    skip = set(a.skip.split(","))

    def plan(items, tasks, noise=None):
        batch = {}
        for k in items[0]:
            v = items[0][k]
            batch[k] = torch.stack([it[k] for it in items]) if torch.is_tensor(v) else [it[k] for it in items]
        batch["task"] = tasks
        if a.wrist_gate:
            pre_g = [rep[int(it["episode_index"])]["grasp_tick"] is None or int(it["frame_index"]) < rep[int(it["episode_index"])]["grasp_tick"] for it in items]
            gate = torch.tensor([0.0 if q else 1.0 for q in pre_g]).view(-1, *([1] * (batch["observation.images.wrist"].dim() - 1)))
            batch["observation.images.wrist"] = batch["observation.images.wrist"] * gate
        if a.ablate in ("black_ext", "black_both") and EXT in batch:
            batch[EXT] = torch.zeros_like(batch[EXT])
        if a.ablate in ("black_wrist", "black_both"):
            batch["observation.images.wrist"] = torch.zeros_like(batch["observation.images.wrist"])
        if a.ablate == "empty_text":
            batch["task"] = [""] * len(tasks)
        obs = {k: v for k, v in batch.items() if k not in ("action", "action_is_pad")}
        policy.reset()
        with torch.no_grad():
            pred = policy.predict_action_chunk(pre(obs), noise=None if noise is None else noise.to(DEV))
            pred = post(pred, batch["observation.state"]).float().cpu().numpy()[:, :H, :7]
        return pred

    def fixed_noise(e, ts, k=0):
        """flow-matching start noise fixed per (episode, frame, draw k): the 3 commands share it (paired comparison)"""
        out_ = []
        for t in ts:
            g = torch.Generator().manual_seed(a.seed * 1_000_003 + e * 10_007 + t * 101 + k)
            out_.append(torch.randn(H, policy.config.max_action_dim, generator=g))
        return torch.stack(out_)

    states_all = np.stack(ds.hf_dataset["observation.state"])

    def motion_onset(e):
        """first frame where the joint speed exceeds 8 deg/s for 3 frames in a row"""
        st = states_all[start[e]:start[e] + rep[e]["frames"], :6]
        sp_ = np.linalg.norm(np.diff(st, axis=0), axis=1) * 30
        fast = sp_ > 8
        for i in range(len(fast) - 2):
            if fast[i] and fast[i + 1] and fast[i + 2]:
                return i
        return 0

    t0 = time.time(); out = {"ckpt": a.ckpt, "split": a.split, "template": tmpl, "reword": a.reword, "sees_ext": sees_ext, "ablate": a.ablate, "wrist_gate": a.wrist_gate}

    # ---------- A: command choice, two windows ----------
    #   early   : from the first frame to 1.5 s before the grasp; the whole 50-step plan (the arm has not committed yet)
    #   approach: 1.5 .. 0.5 s before the grasp; the plan is cut at the demonstrated grasp step
    #   decision: 0.5 s before to 0.3 s after the motion onset (the headline window), every 3 frames
    def windows(g, onset):
        return {"decision": [(t, min(H, g - t + 1)) for t in range(max(0, onset - 15), min(onset + 10, g - 14), 3)],
                "early": [(t, H) for t in range(0, g - 44, a.stride)],
                "approach": [(t, min(H, g - t + 1)) for t in range(max(0, g - 45), g - 14, a.stride)]}
    for wname in ("decision", "early", "approach"):
        if "A" in skip:
            break
        A = []  # per episode: {"ep", "obj", "policy": [(cmd, chosen)], "demo": [(true, chosen)]}
        for e in eps:
            r = rep[e]; o = oxy.get(r["name"])
            if r["group"] == "fish2cam" or o is None or any(o["xy"][k] is None for k in OBJS) or r["grasp_tick"] is None:
                continue
            objs_xy = [o["xy"][k] for k in OBJS]
            win = windows(r["grasp_tick"], motion_onset(e))[wname]
            if not win:
                continue
            ts = [t for t, _ in win]; cut = [n for _, n in win]
            items = [ds[start[e] + t] for t in ts]
            on = motion_onset(e); di = OBJS.index(r["object"])
            rec = {"ep": e, "obj": r["object"], "policy": [], "demo": [], "ts": ts, "onset": on, "cmd_spread_mm": [],
                   "noise_spread_mm": [], "reword_spread_mm": [], "toward_named_mm": [], "toward_named_reword_mm": [],
                   "how": [], "path_len_mm": [], "demo_len_mm": [], "frames": []}
            ends, paths = {}, {}
            for it, n in zip(items, cut):
                gt = fk(it["action"].numpy()[:n, :6])[:, :2]
                rec["demo"].append((di, choose(gt, objs_xy)))
                rec["demo_len_mm"].append(float(np.linalg.norm(gt[-1] - gt[0])))
            # paired: the same start noise for the 3 commands. Controls for the demonstrated object:
            #   k=1 -> another noise draw; "rw" -> another wording of the same command (same noise)
            rw = sp["templates"][a.reword if a.reword >= 0 else (3 if a.template != 3 else 0)]
            jobs = [(0, 0, tmpl), (1, 0, tmpl), (2, 0, tmpl), (di, 1, tmpl), (di, "rw", rw)]
            nows = [fk(it["observation.state"][:6].numpy()[None])[0, :2] for it in items]
            for c, k, tm in jobs:
                task = tm.format(OBJS[c])
                for i in range(0, len(items), a.batch):
                    sl = slice(i, i + a.batch)
                    pred = plan(items[sl], [task] * len(items[sl]), fixed_noise(e, ts[sl], 0 if k == "rw" else k))
                    for j, (p, n) in enumerate(zip(pred, cut[sl])):
                        path = fk(p[:n, :6])[:, :2]
                        ends[(c, k, i + j)] = path[-1]
                        if wname == "decision":
                            paths[(c, k, i + j)] = path
                        if k == 0:
                            ch, how = choose(path, objs_xy, how=True)
                            rec["policy"].append((c, ch)); rec["how"].append((c, how))
                            if c == di:
                                rec["path_len_mm"].append(float(np.linalg.norm(path[-1] - path[0])))
            for j in range(len(ts)):
                e3 = [ends[(c, 0, j)] for c in range(3)]
                rec["cmd_spread_mm"].append(float(np.mean([np.linalg.norm(e3[x] - e3[y]) for x, y in ((0, 1), (0, 2), (1, 2))])))
                rec["noise_spread_mm"].append(float(np.linalg.norm(ends[(di, 0, j)] - ends[(di, 1, j)])))
                rec["reword_spread_mm"].append(float(np.linalg.norm(ends[(di, 0, j)] - ends[(di, "rw", j)])))
                # signed: how far naming another object moves the plan end towards that object (vs the demo command),
                # and the same projection for the rewording control (no semantic change)
                tw, twr = [], []
                for c in range(3):
                    if c == di:
                        continue
                    u = np.asarray(objs_xy[c]) - nows[j]; u = u / (np.linalg.norm(u) + 1e-9)
                    tw.append(float((ends[(c, 0, j)] - ends[(di, 0, j)]) @ u))
                    twr.append(float((ends[(di, "rw", j)] - ends[(di, 0, j)]) @ u))
                rec["toward_named_mm"].append(float(np.mean(tw))); rec["toward_named_reword_mm"].append(float(np.mean(twr)))
                rec["frames"].append({"t": ts[j], "t_minus_onset": ts[j] - on,
                                      "ends": {f"{c}_{k}": ends[(c, k, j)].tolist() for (c, k, jj) in ends if jj == j},
                                      "now": nows[j].tolist(),
                                      "paths": {f"{c}_{k}": paths[(c, k, j)].round(1).tolist() for (c, k, jj) in paths if jj == j},
                                      "demo_path": fk(items[j]["action"].numpy()[:cut[j], :6])[:, :2].round(1).tolist()})
            A.append(rec)
            print("A", wname, e, r["object"], "demo", [c for _, c in rec["demo"]], f"{time.time() - t0:.0f}s", flush=True)
        if A:
            allp = [x for r in A for x in r["policy"]]; alld = [x for r in A for x in r["demo"]]
            M = np.zeros((3, 4))
            for cm, c in allp:
                M[cm, c] += 1  # column 3 = "none" (index -1)
            out["A_" + wname] = {
                "n_episodes": len(A), "n_plans": len(allp),
                "balanced_acc": bal_acc(allp), "balanced_acc_ci": boot(A, lambda s: bal_acc([x for r in s for x in r["policy"]])),
                "acc_when_cmd_is_demo_object": float(np.mean([c == cm for r in A for (cm, c) in r["policy"]
                                                              if cm == OBJS.index(r["obj"])])),
                "rule_acc_on_demos": float(np.mean([c == t for (t, c) in alld])),
                "cmd_spread_mm": float(np.mean([np.mean(r["cmd_spread_mm"]) for r in A])),
                "noise_spread_mm": float(np.mean([np.mean(r["noise_spread_mm"]) for r in A])),
                "reword_spread_mm": float(np.mean([np.mean(r["reword_spread_mm"]) for r in A])),
                "toward_named_mm": float(np.mean([np.mean(r["toward_named_mm"]) for r in A])),
                "toward_named_ci": boot(A, lambda s_: float(np.mean([np.mean(r["toward_named_mm"]) for r in s_]))),
                "toward_named_reword_mm": float(np.mean([np.mean(r["toward_named_reword_mm"]) for r in A])),
                "share_decided_near": float(np.mean([h == "near" for r in A for (_, h) in r["how"]])),
                "path_len_mm": float(np.mean([np.mean(r["path_len_mm"]) for r in A])),
                "demo_len_mm": float(np.mean([np.mean(r["demo_len_mm"]) for r in A])),
                "onset_minus_grasp_frames": [int(r["onset"] - rep[r["ep"]]["grasp_tick"]) for r in A],
                "cmd_over_noise": boot(A, lambda s_: float(np.mean([np.mean(r["cmd_spread_mm"]) for r in s_]) /
                                                         max(1e-6, np.mean([np.mean(r["noise_spread_mm"]) for r in s_])))),
                "balanced_acc_by_layout": {lab: bal_acc([x for r in A if (leak.get(str(r["ep"]), 1.0) > 0.4) == hi
                                                         for x in r["policy"]])
                                           for lab, hi in (("layout_predicts_target", True), ("layout_ambiguous", False))},
                "matrix_counts_cmd_by_chosen_fish_pig_corn_none": M.tolist(),
                "matrix_row_norm": (M / np.maximum(M.sum(1, keepdims=True), 1)).tolist(),
                "episodes": A}

    # ---------- B and C: place point ----------
    if "B" not in skip:
        tr_place = {}
        for e in sp["train"]:
            tr_place.setdefault(rep[e]["group"], []).append(rep[e]["place_xyz_mm"][:2])
        mean_place = {g: np.mean(v, 0) for g, v in tr_place.items()}
        # fish2cam has two plates: 2-means of the train place points; the angle to the nearer plate is also scored
        pts = np.array(tr_place.get("fish2cam", [[0, 0], [1, 1]])); cen = pts[[np.argmin(pts[:, 0]), np.argmax(pts[:, 0])]]
        for _ in range(20):
            lab = np.argmin(((pts[:, None] - cen[None]) ** 2).sum(-1), 1)
            cen = np.array([pts[lab == k].mean(0) if np.any(lab == k) else cen[k] for k in range(2)])
        out["fish2cam_plate_centres"] = cen.tolist()
        donors = {}
        for e in eps:
            donors.setdefault(rep[e]["group"], []).append(e)
        B = []; rng = np.random.default_rng(a.seed)
        for e in eps:
            r = rep[e]
            if r["release_tick"] is None:
                continue
            true_xy = np.array(r["place_xyz_mm"][:2])
            ts = [t for t in range(r["release_tick"] - 45, r["release_tick"] - 29, a.stride) if t >= 0]
            items = [ds[start[e] + t] for t in ts]
            task = tmpl.format(r["object"])
            pred = plan(items, [task] * len(items))

            def place_xy(p):
                k = np.where(p[:, 6] > GRIP_OPEN_MM)[0]
                k = int(k[0]) if len(k) else len(p) - 1
                return fk(p[k, :6])[:2], k

            rec = {"ep": e, "group": r["group"], "err_policy": [], "err_mean": [], "err_hold": [], "open_step": [],
                   "angle_policy": [], "angle_meanplace": [], "angle_demo": []}
            if r["grasp_tick"] is not None:
                ts2 = [t for t in range(r["grasp_tick"] + 10, r["grasp_tick"] + 41, a.stride) if t < r["release_tick"] - 20]
                if ts2:
                    its2 = [ds[start[e] + t] for t in ts2]
                    pr2 = plan(its2, [task] * len(its2))

                    def ang(u, v):
                        return float(np.degrees(np.arccos(np.clip(u @ v / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9), -1, 1))))
                    for it, p in zip(its2, pr2):
                        now = fk(it["observation.state"][:6].numpy())[:2]
                        to_place = true_xy - now
                        rec["angle_policy"].append(ang(fk(p[-1, :6])[:2] - now, to_place))
                        rec["angle_demo"].append(ang(fk(it["action"][-1, :6].numpy())[:2] - now, to_place))
                        rec["angle_meanplace"].append(ang(mean_place[r["group"]] - now, to_place))
                        rec.setdefault("post_paths", []).append({"t": int(ts2[len(rec["angle_policy"]) - 1]), "now": now.round(1).tolist(),
                                                                 "plan": fk(p[:, :6])[:, :2].round(1).tolist(),
                                                                 "demo": fk(it["action"][:, :6].numpy())[:, :2].round(1).tolist()})
                        if r["group"] == "fish2cam":
                            dpl = fk(p[-1, :6])[:2] - now
                            rec.setdefault("angle_nearest_plate", []).append(min(ang(dpl, c_ - now) for c_ in cen))
            pxy = []
            for it, p in zip(items, pred):
                xy, k = place_xy(p); pxy.append(xy)
                rec["err_policy"].append(float(np.linalg.norm(xy - true_xy)))
                rec["err_mean"].append(float(np.linalg.norm(mean_place[r["group"]] - true_xy)))
                rec["err_hold"].append(float(np.linalg.norm(fk(it["observation.state"][:6].numpy())[:2] - true_xy)))
                rec["open_step"].append(k)
            if sees_ext and "C" not in skip and any(d != e and np.linalg.norm(np.array(rep[d]["place_xyz_mm"][:2]) - true_xy) > 80
                                                    for d in donors[r["group"]]):
                others = [d for d in donors[r["group"]] if d != e and
                          np.linalg.norm(np.array(rep[d]["place_xyz_mm"][:2]) - true_xy) > 80]
                d = int(rng.choice(others)); rd = rep[d]
                dimg = ds[start[d] + (0 if a.donor_phase == "start" else max(0, rd["release_tick"] - 38))][EXT]
                sw = []
                for it in items:
                    it2 = dict(it); it2[EXT] = dimg; sw.append(it2)
                pred2 = plan(sw, [task] * len(sw))
                # control: the external frame of the same episode from another phase (same plate, arm elsewhere,
                # 1 s after the grasp, or the first frame if that is too close to the place)
                st = r["grasp_tick"] + 30 if r["grasp_tick"] is not None and r["grasp_tick"] + 30 < r["release_tick"] - 60 else 0
                simg = ds[start[e] + st][EXT]
                sw3 = []
                for it in items:
                    it3 = dict(it); it3[EXT] = simg; sw3.append(it3)
                pred3 = plan(sw3, [task] * len(sw3))
                dxy = np.array(rd["place_xyz_mm"][:2])
                rec["swap"] = {"donor": d, "donor_dist_mm": float(np.linalg.norm(dxy - true_xy)), "shift_mm": [],
                               "towards_donor_mm": [], "self_shift_mm": [], "self_towards_donor_mm": [], "self_frame": st}
                for xy, p2, p3 in zip(pxy, pred2, pred3):
                    xy2, _ = place_xy(p2)
                    u = (dxy - true_xy) / (np.linalg.norm(dxy - true_xy) + 1e-9)
                    rec["swap"]["shift_mm"].append(float(np.linalg.norm(xy2 - xy)))
                    rec["swap"]["towards_donor_mm"].append(float((xy2 - xy) @ u))
                    xy3, _ = place_xy(p3)
                    rec["swap"]["self_shift_mm"].append(float(np.linalg.norm(xy3 - xy)))
                    rec["swap"]["self_towards_donor_mm"].append(float((xy3 - xy) @ u))
            B.append(rec)
            print("B", e, r["group"], "err %.0f mean %.0f hold %.0f" % (np.mean(rec["err_policy"]), rec["err_mean"][0],
                  np.mean(rec["err_hold"])), ("swap towards %.0f of %.0f" % (np.mean(rec["swap"]["towards_donor_mm"]),
                  rec["swap"]["donor_dist_mm"])) if "swap" in rec else "", f"{time.time() - t0:.0f}s", flush=True)

        def m(key):
            return lambda s: float(np.mean([np.mean(r[key]) for r in s]))
        out["B"] = {"n_episodes": len(B)}
        Bang = [r for r in B if r["angle_policy"]]
        for key in ("angle_policy", "angle_meanplace", "angle_demo"):
            out["B"][key + "_deg"] = m(key)(Bang); out["B"][key + "_ci"] = boot(Bang, m(key))
        for key in ("err_policy", "err_mean", "err_hold"):
            out["B"][key + "_mm"] = m(key)(B); out["B"][key + "_ci"] = boot(B, m(key))
        out["B"]["by_group"] = {g: {k: float(np.mean([np.mean(r[k]) for r in B if r["group"] == g and r.get(k)]))
                                    for k in ("err_policy", "err_mean", "err_hold", "angle_policy", "angle_meanplace", "angle_nearest_plate")
                                    if any(r.get(k) for r in B if r["group"] == g)} for g in sorted({r["group"] for r in B})}
        Bs = [r for r in B if "swap" in r]
        if Bs:
            # sum over sum: mean movement towards the donor's place / mean donor distance (donors > 80 mm away only)
            fr = lambda s: float(np.sum([np.mean(r["swap"]["towards_donor_mm"]) for r in s if "swap" in r]) /
                                 max(1e-6, np.sum([r["swap"]["donor_dist_mm"] for r in s if "swap" in r])))
            out["C"] = {"n_episodes": len(Bs), "towards_donor_frac": fr(Bs), "towards_donor_frac_ci": boot(Bs, fr),
                        "shift_mm": float(np.mean([np.mean(r["swap"]["shift_mm"]) for r in Bs])),
                        "donor_dist_mm": float(np.mean([r["swap"]["donor_dist_mm"] for r in Bs])),
                        "donor_phase": a.donor_phase,
                        "self_frame_fallback_n": int(sum(r["swap"]["self_frame"] == 0 for r in Bs)),
                        "self_shift_mm": float(np.mean([np.mean(r["swap"]["self_shift_mm"]) for r in Bs])),
                        "self_shift_ci": boot(Bs, lambda s_: float(np.mean([np.mean(r["swap"]["self_shift_mm"]) for r in s_]))),
                        "shift_ci": boot(Bs, lambda s_: float(np.mean([np.mean(r["swap"]["shift_mm"]) for r in s_]))),
                        "self_towards_donor_frac": float(np.sum([np.mean(r["swap"]["self_towards_donor_mm"]) for r in Bs]) /
                                                         np.sum([r["swap"]["donor_dist_mm"] for r in Bs])),
                        "caveat": "the donor frame also shows the donor's arm, which disagrees with the state"}
        out["B"]["episodes"] = B
        out["B"]["mean_place"] = {g: np.asarray(v).tolist() for g, v in mean_place.items()}
    summ = {k: ({kk: vv for kk, vv in v.items() if kk != "episodes"} if isinstance(v, dict) else v) for k, v in out.items()}
    print(json.dumps(summ, indent=1), flush=True)
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)
        print("saved", a.out)


if __name__ == "__main__":
    main()
