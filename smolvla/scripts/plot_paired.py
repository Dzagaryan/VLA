"""Per-episode paired place error: wrist-only vs wrist + external (mean over the available training seeds), val and test.
Both arms use batch 40 x 8000 steps. run from /storage/fish_vla: venv/bin/python scripts/plot_paired.py
out: viz/fig_core_place_paired.png"""
import json, os, numpy as np, matplotlib
from math import comb
matplotlib.use("Agg"); import matplotlib.pyplot as plt
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
GCOL = {"fish2cam": "#257de0", "more_fish": "#f47230", "more_pig": "#00b894", "more_corn": "#8e5cd9"}
GLAB = {"fish2cam": "fish, plate in 2 positions", "more_fish": "3 objects, fish", "more_pig": "3 objects, pig", "more_corn": "3 objects, corn"}
CAM = ["core_2cam", "core_2cam_s2"]; WR = ["core_wrist_b40", "core_wrist_b40_s2"]
def sign_p(k, n): m = min(k, n - k); return min(1.0, 2 * sum(comb(n, i) for i in range(m + 1)) / 2 ** n)
def load(F):
    J = {r: {e["ep"]: e for e in json.load(open(f"runs/{r}/{F}.json"))["B"]["episodes"]} for r in CAM + WR if os.path.exists(f"runs/{r}/{F}.json")}
    cam = [r for r in CAM if r in J]; wr = [r for r in WR if r in J]
    eps = [e for e in sorted(set.intersection(*[set(J[r]) for r in cam + wr])) if all(J[r][e].get("err_policy") for r in cam + wr)]
    x = np.array([np.mean([np.mean(J[r][e]["err_policy"]) for r in wr]) for e in eps])
    y = np.array([np.mean([np.mean(J[r][e]["err_policy"]) for r in cam]) for e in eps])
    return x, y, [J[cam[0]][e]["group"] for e in eps], len(cam), len(wr)
P = [("val", load("core_val_t0")), ("test", load("core_test_t0"))]
m = max(max(p[1][0].max(), p[1][1].max()) for p in P) * 1.15; lo_ax = 5
fig, axs = plt.subplots(1, 2, figsize=(10.6, 5.5), dpi=140)
for ax, (sp, (x, y, g, nc, nw)) in zip(axs, P):
    d = y - x; rng = np.random.default_rng(0); bs = [d[rng.integers(len(d), size=len(d))].mean() for _ in range(5000)]
    lo, hi = np.percentile(bs, [2.5, 97.5]); nb = int(np.sum(d < 0))
    ax.plot([lo_ax, m], [lo_ax, m], color="#b3b3b3", lw=1.2, ls="--", zorder=1)
    ax.text(m * 0.8, m * 0.62, "same error", rotation=45, ha="right", va="top", fontsize=8.5, color=TEXT2)
    ax.text(np.sqrt(lo_ax * m) * 1.6, lo_ax * 1.08, "below the line: external camera better", ha="center", va="bottom", fontsize=8.5, color=TEXT2)
    for k in GCOL:
        s = [i for i, gg in enumerate(g) if gg == k]
        if s: ax.scatter(x[s], y[s], s=60, color=GCOL[k], edgecolor="white", lw=1.5, zorder=3, label=f"{GLAB[k]} ({len(s)})")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lo_ax, m); ax.set_ylim(lo_ax, m); ax.set_aspect("equal")
    tk = [t for t in (5, 10, 20, 50, 100, 200) if lo_ax <= t <= m]; ax.set_xticks(tk); ax.set_xticklabels(tk); ax.set_yticks(tk); ax.set_yticklabels(tk); ax.minorticks_off()
    ax.set_xlabel(f"place error, wrist camera only, mm, log scale ({nw} seed{'s' if nw > 1 else ''})", color=TEXT2, fontsize=9)
    ax.set_ylabel(f"place error, wrist + external, mm (mean of {nc} seeds)", color=TEXT2, fontsize=9)
    ax.set_title(f"{sp}: {len(d)} episodes\nmean {x.mean():.1f} → {y.mean():.1f} mm, difference {d.mean():+.1f} [{lo:+.1f}, {hi:+.1f}]\n"
                 f"lower in {nb}/{len(d)} episodes, sign test p = {sign_p(nb, len(d)):.2f}", fontsize=9.5, color=TEXT)
    for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
    for s_ in ("left", "bottom"): ax.spines[s_].set_color("#bdbdbd")
    ax.tick_params(colors=TEXT2, labelsize=8.5); ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.legend(loc="upper left", fontsize=8, frameon=False, labelcolor=TEXT2)
fig.suptitle("Does the external camera lower the place error?  Same episodes, both models batch 40 × 8000 steps", fontsize=10.5, color=TEXT)
fig.tight_layout(rect=[0, 0, 1, 0.95]); fig.savefig("viz/fig_core_place_paired.png", bbox_inches="tight"); print("saved")
