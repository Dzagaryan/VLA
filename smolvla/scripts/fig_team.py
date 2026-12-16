"""Team-comparison figures, same style as figs_deck.py.
d_horizon.png: SmolVLA joint error against the plan horizon (test, mean of two seeds per camera condition) with the
constant baselines on the same frames (eval_compare.py: runs/core_*/compare_test.json).
run from /storage/fish_vla on CPU: venv/bin/python scripts/fig_team.py"""
import json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = "/storage/fish_vla"; OUT = f"{R}/viz"
BG, INK, INK2, GRID = "#FFFFFF", "#1E1E1E", "#5A5A5A", "#E4E1DA"
CAM, WR, G1, G2 = "#2F6DB5", "#D9622B", "#3D3D3D", "#8C877E"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 16, "axes.edgecolor": "#BDB8AE", "axes.labelcolor": INK2,
                     "axes.labelsize": 15, "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 15, "ytick.labelsize": 15,
                     "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG, "legend.frameon": False,
                     "legend.fontsize": 15, "axes.spines.top": False, "axes.spines.right": False})


def curves(runs, split):
    ds = [json.load(open(f"{R}/runs/{r}/compare_{split}.json")) for r in runs]
    return {k: np.mean([d["joints_deg_per_step"][k] for d in ds], 0) for k in ds[0]["joints_deg_per_step"]}


def horizon(split="test"):
    c2, cw = curves(["core_2cam", "core_2cam_s2"], split), curves(["core_wrist_b40", "core_wrist_b40_s2"], split)
    H = len(c2["policy"]); t = np.arange(1, H + 1) / 30
    base = (c2["hold"] + cw["hold"]) / 2; med = (c2["median_hold"] + cw["median_hold"]) / 2
    fig, ax = plt.subplots(figsize=(10, 6.4))
    ax.plot(t, base, color=G1, lw=2, ls="--", label="hold still (do nothing)")
    ax.plot(t, med, color=G2, lw=2, ls=":", label="median train motion, gripper held")
    ax.plot(t, cw["policy"], color=WR, lw=2.4, label="SmolVLA, wrist camera only")
    ax.plot(t, c2["policy"], color=CAM, lw=2.4, label="SmolVLA, wrist + external camera")
    for x in (0.1, 1.2):
        ax.axvline(x, color=GRID, lw=1.2, zorder=0)
    ax.text(0.1 + 0.02, 7.6, "100 ms:\nthe team metric", fontsize=14, color=INK2, va="top")
    ax.text(1.2 + 0.02, 2.6, "1.2 s: end of\nTurboVLA's chunk", fontsize=14, color=INK2, va="top")
    k1 = 2; kL = H - 1
    for curve, col in ((c2["policy"], CAM), (cw["policy"], WR), (base, G1)):
        ax.text(t[kL] + 0.03, curve[kL], f"{curve[kL]:.1f}°", va="center", fontsize=14.5, color=INK)
    ax.set_xlabel("how far ahead in the plan, s"); ax.set_ylabel("mean joint error, degrees")
    ax.set_xlim(0, 1.95); ax.set_ylim(0, None); ax.grid(color=GRID, lw=0.9, axis="y"); ax.set_axisbelow(True)
    ax.legend(loc="upper left", fontsize=14.5, labelcolor=INK2)
    fig.tight_layout(); fig.savefig(f"{OUT}/d_horizon.png", dpi=160); plt.close(fig)
    out = {"split": split, "at_100ms": {k: float(v[k1]) for k, v in (("cam", c2["policy"]), ("wrist", cw["policy"]), ("hold", base), ("median_hold", med))},
           "at_1p7s": {k: float(v[kL]) for k, v in (("cam", c2["policy"]), ("wrist", cw["policy"]), ("hold", base), ("median_hold", med))},
           "at_33ms": {k: float(v[0]) for k, v in (("cam", c2["policy"]), ("wrist", cw["policy"]), ("hold", base), ("median_hold", med))}}
    json.dump(out, open(f"{OUT}/d_horizon.json", "w"), indent=1); print(json.dumps(out, indent=1))


horizon("test")
