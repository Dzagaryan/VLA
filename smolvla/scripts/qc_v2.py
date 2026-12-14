"""Quality report for the two-camera data (extracted_v2/*.npz). CPU only.

Per episode: duration, frame counts and max frame gap per camera, colour warm-up time per camera (until the mean
frame colour settles), idle time at the start and end (joint speed below a threshold), number of gripper close
events, time from release to the end, gripper position at grasp and at release (learned FK, mm), D435 drift
(how different the episode's first external frame is from the median first frame of its group).
Writes viz/qc_v2.csv, viz/qc_v2_summary.txt, viz/qc_contact_ext.jpg, viz/qc_contact_wrist.jpg, viz/qc_place_spread.png.
usage: venv/bin/python scripts/qc_v2.py
"""
import csv, glob, os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

torch.set_num_threads(2)
SRC = "/storage/fish_vla/extracted_v2"; OUT = "/storage/fish_vla/viz"
J = [f"j{i}_mdeg" for i in range(1, 7)]; P = ["x_um", "y_um", "z_um"]
GRIP_CLOSED_MM, IDLE_DEG_S = 30.0, 3.0


def load_fk():
    ck = torch.load("/storage/fish_vla/fk_mlp.pt")
    net = torch.nn.Sequential(torch.nn.Linear(12, 256), torch.nn.SiLU(), torch.nn.Linear(256, 256), torch.nn.SiLU(),
                              torch.nn.Linear(256, 256), torch.nn.SiLU(), torch.nn.Linear(256, 3))
    net.load_state_dict(ck["state_dict"]); net.eval()
    return lambda j: (net(torch.cat([torch.sin(torch.deg2rad(torch.tensor(j, dtype=torch.float32))),
                                     torch.cos(torch.deg2rad(torch.tensor(j, dtype=torch.float32)))], -1)) * ck["ys"] + ck["ym"]).detach().numpy()


def warmup_s(rgb, t_ns):
    """time until the colour balance settles: G / mean(R, B) of the frame within 2% of its median over the 2nd half
    (the cameras start with a strong green cast; a colour ratio is far less sensitive to scene motion than raw means)"""
    if len(rgb) < 10:
        return np.nan
    m = rgb[:, ::8, ::8].reshape(len(rgb), -1, 3).mean(1)
    ratio = m[:, 1] / (0.5 * (m[:, 0] + m[:, 2]) + 1e-6)
    ref = np.median(ratio[len(ratio) // 2:])
    bad = np.where(np.abs(ratio / ref - 1) > 0.02)[0]
    i = min(bad[-1] + 1, len(t_ns) - 1) if len(bad) else 0
    return (t_ns[i] - t_ns[0]) / 1e9


def grip_events(g):
    """the gripper starts closed: grasp = first closing after the first opening, release = next opening"""
    opened = g > GRIP_CLOSED_MM
    o = np.where(opened)[0]
    if len(o) == 0:
        return None, None, 0
    first_open = o[0]
    c = np.where(~opened[first_open:])[0]
    if len(c) == 0:
        return None, None, 0
    grasp = first_open + c[0]
    r = np.where(opened[grasp:])[0]
    release = grasp + r[0] if len(r) else None
    n_cycles = int(np.sum(np.diff(opened.astype(int)) == -1))  # open -> closed transitions
    return grasp, release, n_cycles


def main():
    fk = load_fk()
    files = sorted(glob.glob(f"{SRC}/*.npz"))
    rows, thumbs_e, thumbs_w, first_ext = [], [], [], {}
    for f in files:
        z = np.load(f); name = os.path.basename(f)[:-4]; grp = str(z["group"]); obj = str(z["object"])
        cols = list(z["motion_cols"]); m = z["motion"]; mt = z["motion_t_ns"]
        q = m[:, [cols.index(c) for c in J]] / 1000.0; g = m[:, cols.index("grip_pos")] / 1000.0
        dt = np.diff(mt) / 1e9; speed = np.r_[0, np.abs(np.diff(q, axis=0)).max(1) / np.maximum(dt, 1e-3)]
        sp = np.convolve(speed, np.ones(20) / 20, "same"); moving = np.where(sp > IDLE_DEG_S)[0]
        idle_start = (mt[moving[0]] - mt[0]) / 1e9 if len(moving) else np.nan
        idle_end = (mt[-1] - mt[moving[-1]]) / 1e9 if len(moving) else np.nan
        gi_, rel_idx, n_close = grip_events(g)
        grasp_xyz = fk(q[gi_][None])[0] if gi_ is not None else np.full(3, np.nan)
        place_xyz = fk(q[rel_idx][None])[0] if rel_idx is not None else np.full(3, np.nan)
        rel_to_end = (mt[-1] - mt[rel_idx]) / 1e9 if rel_idx is not None else np.nan
        grasp_t = (mt[gi_] - mt[0]) / 1e9 if gi_ is not None else np.nan
        move_t = (mt[moving[0]] - mt[0]) / 1e9 if len(moving) else np.nan
        r = {"episode": name, "group": grp, "object": obj, "duration_s": (mt[-1] - mt[0]) / 1e9}
        for cam in ("wrist", "ext"):
            t = z[f"{cam}_t_ns"]; rgb = z[f"{cam}_rgb"]
            r[f"{cam}_frames"] = len(t)
            r[f"{cam}_fps"] = (len(t) - 1) / ((t[-1] - t[0]) / 1e9) if len(t) > 1 else 0
            r[f"{cam}_max_gap_s"] = float(np.diff(t).max() / 1e9) if len(t) > 1 else np.nan
            r[f"{cam}_warmup_s"] = warmup_s(rgb, t)
        r.update({"idle_start_s": idle_start, "idle_end_s": idle_end, "n_grasps": n_close, "grasp_t_s": grasp_t,
                  "release_to_end_s": rel_to_end, "has_grasp": gi_ is not None, "has_release": rel_idx is not None,
                  "grasp_x": grasp_xyz[0], "grasp_y": grasp_xyz[1], "grasp_z": grasp_xyz[2],
                  "place_x": place_xyz[0], "place_y": place_xyz[1], "place_z": place_xyz[2]})
        rows.append(r)
        e = z["ext_rgb"]; w = z["wrist_rgb"]
        if len(e):
            first_ext.setdefault(grp, []).append((name, e[min(len(e) - 1, 30)].astype(np.float32)))
            thumbs_e.append((name, e[len(e) // 2][::4, ::4]))
        if len(w):
            thumbs_w.append((name, w[len(w) // 2][::4, ::4]))
    # D435 drift: difference of an early external frame to the group median
    drift = {}
    for grp, lst in first_ext.items():
        med = np.median(np.stack([x for _, x in lst]), 0)
        for name, x in lst:
            drift[name] = float(np.abs(x - med).mean())
    for r in rows:
        r["ext_drift"] = drift.get(r["episode"], np.nan)
    keys = list(rows[0].keys())
    with open(f"{OUT}/qc_v2.csv", "w") as fh:
        wtr = csv.DictWriter(fh, keys); wtr.writeheader(); [wtr.writerow(r) for r in rows]
    # summary
    lines = [f"episodes: {len(rows)}"]
    for grp in sorted({r["group"] for r in rows}):
        rr = [r for r in rows if r["group"] == grp]
        def s(k):
            v = np.array([r[k] for r in rr], float); return f"{np.nanmedian(v):.2f} [{np.nanmin(v):.2f}..{np.nanmax(v):.2f}]"
        pl = np.array([[r["place_x"], r["place_y"]] for r in rr], float); gr = np.array([[r["grasp_x"], r["grasp_y"]] for r in rr], float)
        lines.append(f"\n== {grp} ({len(rr)} episodes), median [min..max]")
        for k in ["duration_s", "wrist_fps", "ext_fps", "wrist_max_gap_s", "ext_max_gap_s", "wrist_warmup_s", "ext_warmup_s",
                  "idle_start_s", "grasp_t_s", "release_to_end_s", "ext_drift"]:
            lines.append(f"  {k:18s} {s(k)}")
        lines.append(f"  n_grasps counts   {dict(zip(*np.unique([r['n_grasps'] for r in rr], return_counts=True)))}")
        bad = [r["episode"].split("__")[1][-6:] for r in rr if not (r["has_grasp"] and r["has_release"])]
        lines.append(f"  no grasp or no release: {len(bad)} {bad}")
        lines.append(f"  wrist fps < 7: {sum(1 for r in rr if r['wrist_fps'] < 7)}   ext drift > 20: {[r['episode'].split('__')[1][-6:] for r in rr if r['ext_drift'] > 20]}")
        lines.append(f"  grasp xy spread (std, mm) {np.nanstd(gr, 0).round(1)}   place xy spread (std, mm) {np.nanstd(pl, 0).round(1)}")
    open(f"{OUT}/qc_v2_summary.txt", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    # contact sheets
    for thumbs, nm in ((thumbs_e, "ext"), (thumbs_w, "wrist")):
        n = len(thumbs); c = 14; rws = int(np.ceil(n / c))
        fig, axs = plt.subplots(rws, c, figsize=(c * 1.6, rws * 1.05), dpi=80)
        for a in axs.flat:
            a.axis("off")
        for a, (name, im) in zip(axs.flat, thumbs):
            a.imshow(im); a.set_title(name.replace("session_20261212_", "")[-14:], fontsize=5)
        fig.tight_layout(pad=0.1); fig.savefig(f"{OUT}/qc_contact_{nm}.jpg"); plt.close(fig)
    # place / grasp spread
    fig, ax = plt.subplots(figsize=(6.5, 6), dpi=110)
    colors = {"fish2cam": "#257de0", "more_fish": "#f47230", "more_pig": "#00b894", "more_corn": "#f2a600"}
    for grp, col in colors.items():
        rr = [r for r in rows if r["group"] == grp]
        ax.scatter([r["grasp_x"] for r in rr], [r["grasp_y"] for r in rr], s=18, color=col, marker="o", label=f"{grp} grasp")
        ax.scatter([r["place_x"] for r in rr], [r["place_y"] for r in rr], s=24, color=col, marker="x", label=f"{grp} place")
    ax.set_xlabel("x, mm (robot base)"); ax.set_ylabel("y, mm"); ax.set_aspect("equal"); ax.grid(alpha=0.3)
    ax.legend(fontsize=7, frameon=False); ax.set_title("where objects were grasped (o) and placed (x)", fontsize=10, loc="left")
    fig.tight_layout(); fig.savefig(f"{OUT}/qc_place_spread.png"); plt.close(fig)


if __name__ == "__main__":
    main()
