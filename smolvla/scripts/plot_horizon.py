"""Figures from runs/horizon_<split>.json: plan error vs planning horizon, policies vs simple baselines.
fig_horizon_cm.png : gripper position error (cm) vs seconds ahead, 95% bootstrap bands, direct labels
fig_horizon_bars.png: grouped bars at 0.33 / 0.83 / 1.67 s for position, joints, gripper opening
usage: venv/bin/python scripts/plot_horizon.py [--split val]"""
import argparse, json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
STYLE = {  # models: categorical slots in fixed order; baselines: neutral grey with dash patterns
    "SmolVLA, LoRA VLM + expert": dict(color="#257de0", ls="-"),
    "SmolVLA, expert-only": dict(color="#f47230", ls="-"),
    "SmolVLA, expert-only + regularisation": dict(color="#00b894", ls="-"),
    "SmolVLA, no robot pretraining": dict(color="#f2a600", ls="-"),
    "hold still": dict(color="#666666", ls="--"),
    "constant velocity": dict(color="#8c8c8c", ls=":"),
    "nearest demo (5-NN)": dict(color="#b3b3b3", ls="-."),
}
SHORT = {"SmolVLA, LoRA VLM + expert": "LoRA VLM", "SmolVLA, expert-only": "expert-only",
         "SmolVLA, expert-only + regularisation": "+ regularisation", "SmolVLA, no robot pretraining": "no robot pretraining",
         "hold still": "hold still", "constant velocity": "constant velocity", "nearest demo (5-NN)": "nearest demo"}


def style_axes(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bdbdbd")
    ax.tick_params(colors=TEXT2, labelsize=9); ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--split", default="val"); a = ap.parse_args()
    r = json.load(open(f"/storage/fish_vla/runs/horizon_{a.split}.json"))
    H, fps = r["H"], r["fps"]; t = np.arange(1, H + 1) / fps
    methods = [m for m in STYLE if m in r["methods"]]
    n_ep = len(r["episodes"])

    # 1) position error vs horizon
    fig, ax = plt.subplots(figsize=(9.5, 5.6), dpi=130)
    ends = []
    for m in methods:
        d = r["methods"][m]["ee_mm"]; st = STYLE[m]
        mean, lo, hi = (np.array(d[k]) / 10 for k in ("mean", "lo", "hi"))
        ax.fill_between(t, lo, hi, color=st["color"], alpha=0.12 if st["ls"] == "-" else 0.07, lw=0)
        ax.plot(t, mean, lw=2, **st, label=SHORT[m])
        ends.append([mean[-1], SHORT[m], st["color"]])
    # direct labels at the right end, nudged apart so they don't collide
    ends.sort(key=lambda e: e[0]); ys = []
    gap = 0.045 * (max(e[0] for e in ends) - 0)
    for y, lab, col in ends:
        y_adj = max(y, ys[-1] + gap) if ys else y
        ys.append(y_adj)
        ax.annotate(lab, xy=(t[-1], y), xytext=(t[-1] + 0.04, y_adj), color=TEXT, fontsize=9, va="center",
                    arrowprops=dict(arrowstyle="-", color=col, lw=1))
    ax.set_xlim(0, t[-1] + 0.45); ax.set_ylim(0, None)
    ax.set_xlabel("how far ahead in the plan, s", color=TEXT2); ax.set_ylabel("gripper position error, cm", color=TEXT2)
    ax.set_title(f"Plan error vs planning horizon ({a.split}, {n_ep} episodes, bands = 95% bootstrap over episodes)",
                 color=TEXT, fontsize=11, loc="left")
    style_axes(ax); ax.legend(frameon=False, fontsize=8.5, loc="upper left", ncol=2)
    fig.tight_layout(); fig.savefig(f"/storage/fish_vla/viz/fig_horizon_cm_{a.split}.png"); plt.close(fig)

    # 2) grouped bars at three horizons, three metrics
    steps = [10, 25, 50]; labels = [f"{s / fps:.2f} s" for s in steps]
    metrics = [("ee_mm", "gripper position, cm", 0.1), ("joint_deg", "joint angles, deg", 1.0), ("grip_mm", "gripper opening, mm", 1.0)]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), dpi=130)
    w = 0.8 / len(methods)
    for ax, (key, title, scale) in zip(axes, metrics):
        for i, m in enumerate(methods):
            d = r["methods"][m][key]; st = STYLE[m]
            mean = np.array([d["mean"][s - 1] for s in steps]) * scale
            lo = np.array([d["lo"][s - 1] for s in steps]) * scale; hi = np.array([d["hi"][s - 1] for s in steps]) * scale
            x = np.arange(len(steps)) + (i - (len(methods) - 1) / 2) * w
            hatch = None if st["ls"] == "-" else "///"
            ax.bar(x, mean, w * 0.88, color=st["color"] if st["ls"] == "-" else "white", edgecolor=st["color"],
                   hatch=hatch, lw=1.2, label=SHORT[m])
            ax.errorbar(x, mean, yerr=[mean - lo, hi - mean], fmt="none", ecolor="#4d4d4d", elinewidth=1, capsize=2)
        ax.set_xticks(range(len(steps))); ax.set_xticklabels([f"{l} ahead" for l in labels], color=TEXT2)
        ax.set_title(title, color=TEXT, fontsize=11, loc="left"); style_axes(ax); ax.grid(axis="x", visible=False)
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle(f"Error at three planning horizons ({a.split}, {n_ep} episodes; whiskers = 95% bootstrap over episodes; "
                 "hatched = non-learned baselines)", color=TEXT, fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(f"/storage/fish_vla/viz/fig_horizon_bars_{a.split}.png"); plt.close(fig)
    print("saved")


if __name__ == "__main__":
    main()
