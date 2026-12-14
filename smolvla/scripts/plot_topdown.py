"""Top view of the table (robot xy, mm): what the plan does under each command, and where it goes after the grasp.
fig_topdown_command.png : val scenes with 3 objects, first decision frame. Demo path (black), plans for the 3 commands
                          (colour of the named object), rewording of the demo command (dashed), another noise draw (grey).
fig_topdown_place.png   : fish2cam val scenes (two plates), 1/3 s after the grasp: demo path, wrist-only plan,
                          wrist + external plan, place point.
Inputs: runs/<run>/core_val_t0_rw1.json (A, whole paths) and runs/<run>/core_val_BC.json (B, post_paths).
usage: venv/bin/python scripts/plot_topdown.py [--cmd_run core_2cam] [--runs core_wrist,core_2cam]
"""
import argparse, json, os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
OBJS = ["fish", "pig", "corn"]
OCOL = {"fish": "#257de0", "pig": "#e0569a", "corn": "#d99a00"}
RCOL = {"core_wrist": "#f47230", "core_2cam": "#257de0", "core_wrist_b40": "#f47230", "core_2cam_bal": "#00b894"}
RLAB = {"core_wrist": "wrist camera", "core_2cam": "wrist + external", "core_wrist_b40": "wrist camera",
        "core_2cam_bal": "wrist + external, balanced"}
ROOT = "/storage/fish_vla"


def square(ax, pts, pad=30):
    pts = np.asarray(pts, float).reshape(-1, 2); c = (pts.min(0) + pts.max(0)) / 2; h = (pts.max(0) - pts.min(0)).max() / 2 + pad
    ax.set_xlim(c[0] - h, c[0] + h); ax.set_ylim(c[1] - h, c[1] + h)


def style(ax):
    ax.set_aspect("equal"); ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_color("#bdbdbd")
    ax.tick_params(colors=TEXT2, labelsize=7)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cmd_run", default="core_2cam"); ap.add_argument("--runs", default="core_wrist,core_2cam")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--a_file", default="core_val_t0_rw1.json"); ap.add_argument("--b_file", default="core_val_BC.json")
    ap.add_argument("--suffix", default="")
    a = ap.parse_args()
    rep = {r["episode"]: r for r in json.load(open(f"{ROOT}/lerobot/things_v2/build_report.json"))}
    oxy = json.load(open(f"{ROOT}/viz/object_xy.json"))["episodes"]

    # ---- 1. commands ----
    d = json.load(open(a.a_file if a.a_file.startswith("/") else f"{ROOT}/runs/{a.cmd_run}/{a.a_file}"))["A_decision"]
    eps = d["episodes"]
    by_obj = {o: [r for r in eps if r["obj"] == o] for o in OBJS}
    pick = [by_obj[o][0] for o in OBJS if by_obj[o]][:a.n]
    fig, axs = plt.subplots(1, len(pick), figsize=(max(12, 4.2 * len(pick)), 4.6))
    for ax, r in zip(np.atleast_1d(axs), pick):
        f = r["frames"][0]; di = OBJS.index(r["obj"]); o = oxy[rep[r["ep"]]["name"]]["xy"]
        for k in OBJS:
            ax.scatter(*o[k], s=260, color=OCOL[k], alpha=0.25, lw=0, zorder=1)
            ax.annotate(k, o[k], xytext=(0, -19), textcoords="offset points", ha="center", fontsize=8, color=TEXT2, clip_on=True)
        pl = rep[r["ep"]]["place_xyz_mm"][:2]
        ax.scatter(*pl, marker="s", s=90, facecolor="none", edgecolor=TEXT2, lw=1.2, zorder=1)
        ax.annotate("plate", pl, xytext=(0, 10), textcoords="offset points", ha="center", fontsize=8, color=TEXT2, clip_on=True)
        dp = np.array(f["demo_path"]); ax.plot(dp[:, 0], dp[:, 1], color=TEXT, lw=2.2, zorder=3)
        for c in range(3):
            p = np.array(f["paths"][f"{c}_0"]); ax.plot(p[:, 0], p[:, 1], color=OCOL[OBJS[c]], lw=2, zorder=4)
            ax.scatter(*p[-1], s=36, color=OCOL[OBJS[c]], edgecolor="white", lw=1, zorder=5)
        p = np.array(f["paths"][f"{di}_rw"]); ax.plot(p[:, 0], p[:, 1], color=OCOL[r["obj"]], lw=1.4, ls="--", zorder=4)
        p = np.array(f["paths"][f"{di}_1"]); ax.plot(p[:, 0], p[:, 1], color="#9e9e9e", lw=1.4, zorder=2)
        ax.scatter(*f["now"], s=70, facecolor="white", edgecolor=TEXT, lw=1.6, zorder=6)
        square(ax, [o[k] for k in OBJS] + [pl, f["now"]] + dp.tolist(), pad=60)
        ax.set_title(f'val episode {r["ep"]}: demo picks the {r["obj"]}', fontsize=10, color=TEXT)
        style(ax)
    h = [plt.Line2D([], [], color=TEXT, marker="o", mfc="white", ls="", label="gripper now"),
         plt.Line2D([], [], color=TEXT, lw=2.2, label="demonstration")]
    h += [plt.Line2D([], [], color=OCOL[k], lw=2, label=f'plan, command "{k}"') for k in OBJS]
    h += [plt.Line2D([], [], color=TEXT2, lw=1.4, ls="--", label="demo command, other wording (in its colour)"),
          plt.Line2D([], [], color="#9e9e9e", lw=1.4, label="demo command, other noise")]
    fig.legend(handles=h, loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.suptitle(f"{RLAB.get(a.cmd_run, a.cmd_run)}: plans for 3 commands at the start of the motion (top view, mm; "
                 "plans cover 1.7 s; first val episode per object)",
                 fontsize=11, color=TEXT)
    fig.tight_layout(rect=(0, 0.1, 1, 0.95)); fig.savefig(f"{ROOT}/viz/fig_topdown_command{a.suffix}.png", dpi=150); plt.close(fig)

    # ---- 2. after the grasp, fish2cam ----
    runs = a.runs.split(",")
    bf = lambda R: a.b_file if a.b_file.startswith("/") else f"{ROOT}/runs/{R}/{a.b_file}"
    B = {R: {r["ep"]: r for r in json.load(open(bf(R)))["B"]["episodes"]} for R in runs}
    # the train 2-means plate clusters are not drawn: val place points lie up to ~100 mm from them
    cen = json.load(open(bf(runs[-1]))).get("fish2cam_plate_centres")
    fe = [e for e in B[runs[0]] if B[runs[0]][e]["group"] == "fish2cam" and B[runs[0]][e].get("post_paths")
          and all(e in B[R] for R in runs)]
    fe = fe[:4]
    fig, axs = plt.subplots(1, len(fe), figsize=(max(12, 3.4 * len(fe)), 4.0))
    for ax, e in zip(np.atleast_1d(axs), fe):
        pl = rep[e]["place_xyz_mm"][:2]
        ax.scatter(*pl, marker="X", s=90, color=TEXT, zorder=6)
        pp0 = B[runs[0]][e]["post_paths"][0]
        dp = np.array(pp0["demo"]); ax.plot(dp[:, 0], dp[:, 1], color=TEXT, lw=2.2, zorder=3)
        ax.scatter(*dp[-1], s=30, color=TEXT, zorder=5); allp = [pl, pp0["now"]] + dp.tolist()
        for R in runs:
            p = np.array(B[R][e]["post_paths"][0]["plan"])
            ax.plot(p[:, 0], p[:, 1], color=RCOL.get(R, TEXT2), lw=2, zorder=4)
            ax.scatter(*p[-1], s=36, color=RCOL.get(R, TEXT2), edgecolor="white", lw=1, zorder=5); allp += p.tolist()
        square(ax, allp)
        ax.scatter(*pp0["now"], s=70, facecolor="white", edgecolor=TEXT, lw=1.6, zorder=6)
        ax.set_title(f"val episode {e}", fontsize=10, color=TEXT); style(ax)
    h = [plt.Line2D([], [], color=TEXT, marker="o", mfc="white", ls="", label="gripper now"),
         plt.Line2D([], [], color=TEXT2, marker="o", ls="", label="plan end"),
         plt.Line2D([], [], color=TEXT, lw=2.2, label="demonstration, next 1.7 s"),
         plt.Line2D([], [], color=TEXT, marker="X", ls="", label="where the demo puts the object"),]
    h += [plt.Line2D([], [], color=RCOL.get(R, TEXT2), lw=2, label=RLAB.get(R, R)) for R in runs]
    fig.legend(handles=h, loc="lower center", ncol=len(h), fontsize=8, frameon=False)
    fig.suptitle("0.3 s after the grasp: where does the plan carry the object? (scenes with two plate positions, top view, mm)", fontsize=11, color=TEXT)
    fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(f"{ROOT}/viz/fig_topdown_place{a.suffix}.png", dpi=150); plt.close(fig)
    print("saved fig_topdown_command.png, fig_topdown_place.png")


if __name__ == "__main__":
    main()
