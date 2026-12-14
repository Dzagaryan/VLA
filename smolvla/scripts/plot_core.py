"""Figures for the core experiment on things_v2 (from runs/<run>/core_*.json and viz/layout_leak.json).
fig_core_command.png : which object the plan goes to under each command (decision window), one 3x4 matrix per run
fig_core_heading.png : angle between the plan after the grasp and the direction to the plate, per run, with baselines
fig_layout_leak.png  : how well the table layout alone predicts the target object (no policy)
usage: venv/bin/python scripts/plot_core.py [--runs core_wrist,core_2cam,...] [--file core_val_t0.json]
"""
import argparse, json, os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
RUNS = {"core_wrist_b40": ("wrist camera", "#f47230"), "core_wrist": ("wrist camera, batch 64 x 5000", "#c2410c"), "core_2cam": ("wrist + external", "#257de0"),
        "core_wrist_bal": ("wrist, balanced", "#f2a600"), "core_2cam_bal": ("wrist + external, balanced", "#00b894"),
        "core_2cam_more": ("wrist + external, 3-object scenes only", "#8e5cd9")}
OBJS = ["fish", "pig", "corn"]
OUT = "/storage/fish_vla/viz"


def style_axes(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bdbdbd")
    ax.tick_params(colors=TEXT2, labelsize=9); ax.grid(color=GRID, lw=0.8, axis="y"); ax.set_axisbelow(True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=",".join(RUNS)); ap.add_argument("--file", default="core_val_t0.json")
    ap.add_argument("--window", default="A_decision"); ap.add_argument("--note", default="")
    a = ap.parse_args()
    res = {}
    for r in a.runs.split(","):
        f = f"/storage/fish_vla/runs/{r}/{a.file}"
        if os.path.exists(f):
            res[r] = json.load(open(f))
    print("runs found:", list(res))

    # 1) command matrices
    rs = [r for r in res if a.window in res[r]]
    if rs:
        fig, axs = plt.subplots(1, len(rs), figsize=(3.6 * len(rs) + 0.6, 3.9), dpi=130, squeeze=False)
        for ax, r in zip(axs[0], rs):
            d = res[r][a.window]; M = np.array(d["matrix_row_norm"])
            if M[:, 3].sum() == 0:
                M = M[:, :3]
            nc = M.shape[1]
            ax.imshow(M, cmap="Blues", vmin=0, vmax=1)
            for i in range(3):
                for j in range(nc):
                    ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=9,
                            color="white" if M[i, j] > 0.55 else TEXT)
            ax.set_xticks(range(nc)); ax.set_xticklabels((OBJS + ["none"])[:nc], fontsize=9, color=TEXT2)
            ax.set_yticks(range(3)); ax.set_yticklabels([f'"{o}"' for o in OBJS], fontsize=9, color=TEXT2)
            ax.set_xlabel("object the plan goes to", color=TEXT2, fontsize=9)
            lo, hi = d["balanced_acc_ci"]
            ax.set_title(f"{RUNS[r][0]}\nbalanced acc {d['balanced_acc']:.2f} [{lo:.2f}, {hi:.2f}]", fontsize=9.5, color=TEXT)
            for s in ax.spines.values():
                s.set_visible(False)
        axs[0][0].set_ylabel("command", color=TEXT2, fontsize=9)
        fig.suptitle("Does the plan follow the command?  (rows = command, chance = 0.33; all runs batch 40 × 8000 steps; "
                     f"{res[rs[0]][a.window]['n_episodes']} scenes, decision window)" + (f"\n{a.note}" if a.note else ""), fontsize=10.5, color=TEXT)
        fig.tight_layout(); fig.savefig(f"{OUT}/fig_core_command.png", bbox_inches="tight"); plt.close(fig)

    # 2) heading to the plate after the grasp
    rs = [r for r in res if "B" in res[r] and "angle_policy_deg" in res[r]["B"]]
    if rs:
        fig, ax = plt.subplots(figsize=(1.7 * (len(rs) + 2) + 1, 4.4), dpi=130)
        labs, vals, cis, cols = [], [], [], []
        for r in rs:
            b = res[r]["B"]; labs.append(RUNS[r][0].replace(", ", ",\n").replace(" + ", " +\n")); vals.append(b["angle_policy_deg"]); cis.append(b["angle_policy_ci"])
            cols.append(RUNS[r][1])
        b0 = res[rs[0]]["B"]
        for lab, k in (("towards the mean\nplace point", "angle_meanplace"), ("demonstration", "angle_demo")):
            labs.append(lab); vals.append(b0[k + "_deg"]); cis.append(b0[k + "_ci"]); cols.append("#b3b3b3")
        x = np.arange(len(vals))
        ax.bar(x, vals, color=cols, width=0.62)
        ax.errorbar(x, vals, yerr=[np.array(vals) - np.array([c[0] for c in cis]), np.array([c[1] for c in cis]) - np.array(vals)],
                    fmt="none", ecolor=TEXT2, capsize=3, lw=1)
        for xi, v in zip(x, vals):
            ax.text(xi, v + 1, f"{v:.0f}°", ha="center", va="bottom", fontsize=9, color=TEXT)
        ax.set_xticks(x); ax.set_xticklabels(labs, fontsize=8.5, color=TEXT2)
        ax.set_ylabel("angle to the plate direction, deg (lower is better)", color=TEXT2, fontsize=9)
        ax.set_title(f"Right after the grasp: does the plan head to the plate?  ({b0['n_episodes']} val episodes, 95% CI; all runs batch 40 × 8000 steps)",
                     fontsize=10, color=TEXT)
        if os.path.exists(f"{OUT}/paired_cam.json"):  # paired difference on the same episodes, see paired_cam.py
            pc = json.load(open(f"{OUT}/paired_cam.json"))
            ax.text(0.99, 0.97, pc["caption"], transform=ax.transAxes, ha="right", va="top", fontsize=8.5, color=TEXT2)
        style_axes(ax); fig.tight_layout(); fig.savefig(f"{OUT}/fig_core_heading.png", bbox_inches="tight"); plt.close(fig)

    # 3) layout leak
    f = f"{OUT}/layout_leak.json"
    if os.path.exists(f):
        L = json.load(open(f))
        items = [("majority class", L["majority"]), ("nearest to base", L["nearest_base"]),
                 ("farthest from plate", L["farthest_plate"]), ("logistic regression", L["logreg_loo"]),
                 ("5 nearest layouts", L["knn5_loo"])]
        fig, ax = plt.subplots(figsize=(7, 3.6), dpi=130)
        y = np.arange(len(items))
        ax.barh(y, [v for _, v in items], color=["#b3b3b3"] * 3 + ["#257de0", "#257de0"], height=0.6)
        ax.axvline(1 / 3, color=TEXT2, ls="--", lw=1); ax.text(1 / 3 + 0.01, -0.5, "chance", fontsize=8.5, color=TEXT2)
        for yi, (_, v) in zip(y, items):
            ax.text(v + 0.01, yi, f"{v:.2f}", va="center", fontsize=9, color=TEXT)
        ax.set_yticks(y); ax.set_yticklabels([k for k, _ in items], fontsize=9, color=TEXT2); ax.set_xlim(0, 1)
        ax.set_xlabel("accuracy of guessing the target object from object positions only (leave-one-out)", color=TEXT2, fontsize=9)
        ax.set_title(f"The table layout gives the target away  ({L['n']} three-object episodes)", fontsize=10, color=TEXT)
        style_axes(ax); ax.grid(color=GRID, lw=0.8, axis="x"); fig.tight_layout()
        fig.savefig(f"{OUT}/fig_layout_leak.png", bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    main()
