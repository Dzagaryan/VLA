"""English figures for the defence deck (no titles: the slide carries the heading and the caption).
run from /storage/fish_vla on CPU: venv/bin/python scripts/figs_ru.py  ->  viz/en_*.png"""
import json, os, numpy as np, matplotlib
from math import comb
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

R = "/storage/fish_vla"; OUT = f"{R}/viz"
BG, INK, INK2, GRID, NEU = "#F6F4EF", "#17212B", "#55606C", "#E2DED5", "#ADA79C"
WR, CAM, BAL = "#E0662A", "#2B6CD4", "#5B8F3A"
OCOL = {"fish": "#14A08E", "pig": "#D6457E", "corn": "#D99A00"}
RU = {"fish": "fish", "pig": "pig", "corn": "corn"}
GRU = {"fish2cam": "fish, plate in\ntwo positions", "more_fish": "3 objects,\nfish is taken", "more_pig": "3 objects,\npig is taken",
       "more_corn": "3 objects,\ncorn is taken"}
OBJS = ["fish", "pig", "corn"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 14, "axes.edgecolor": "#C9C4B8", "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "figure.facecolor": BG, "axes.facecolor": BG,
                     "savefig.facecolor": BG, "legend.frameon": False})


def J(run, f):
    p = f"{R}/runs/{run}/{f}.json"; return json.load(open(p)) if os.path.exists(p) else None


def axstyle(ax, grid="both"):
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    if grid: ax.grid(color=GRID, lw=0.9, axis=grid if grid != "both" else "both"); ax.set_axisbelow(True)


def sign_p(k, n): m = min(k, n - k); return min(1.0, 2 * sum(comb(n, i) for i in range(m + 1)) / 2 ** n)


def boot(d, strata=None, n=5000):
    rng = np.random.default_rng(0); out = []
    groups = [np.arange(len(d))] if strata is None else [np.where(strata == s)[0] for s in np.unique(strata)]
    for _ in range(n): out.append(np.concatenate([d[g[rng.integers(len(g), size=len(g))]] for g in groups]).mean())
    return np.percentile(out, [2.5, 97.5])


CAMS = ["core_2cam", "core_2cam_s2"]; WRS = ["core_wrist_b40", "core_wrist_b40_s2"]


def paired_rows():
    rows = []
    for sp, F in (("val", "core_val_t0"), ("test", "core_test_t0")):
        E = {r: {e["ep"]: e for e in J(r, F)["B"]["episodes"]} for r in CAMS + WRS}
        for e in sorted(set.intersection(*[set(v) for v in E.values()])):
            if all(E[r][e].get("err_policy") for r in E):
                rows.append((sp, E[CAMS[0]][e]["group"], np.mean([np.mean(E[r][e]["err_policy"]) for r in WRS]),
                             np.mean([np.mean(E[r][e]["err_policy"]) for r in CAMS])))
    return rows


def fig_paired(rows):
    fig, axs = plt.subplots(1, 2, figsize=(13, 7.4), dpi=150)
    lo_ax, m = 5, 280
    for ax, sp, lab in zip(axs, ("val", "test"), ("validation", "test (read once)")):
        rr = [r for r in rows if r[0] == sp]; x = np.array([r[2] for r in rr]); y = np.array([r[3] for r in rr]); d = y - x
        ax.fill_between([lo_ax, m], [lo_ax, lo_ax], [lo_ax, m], color=CAM, alpha=0.06, lw=0)
        ax.plot([lo_ax, m], [lo_ax, m], color=NEU, lw=1.4, ls="--")
        for g, mk in (("fish2cam", "o"), ("more_fish", "s"), ("more_pig", "^"), ("more_corn", "D")):
            s = [i for i, r in enumerate(rr) if r[1] == g]
            ax.scatter(x[s], y[s], s=95, marker=mk, color=CAM if g == "fish2cam" else "#7FA4E0", edgecolor=BG, lw=1.6, zorder=3,
                       label=GRU[g].replace("\n", " "))
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lo_ax, m); ax.set_ylim(lo_ax, m); ax.set_aspect("equal")
        tk = [5, 10, 20, 50, 100, 200]; ax.set_xticks(tk); ax.set_xticklabels(tk); ax.set_yticks(tk); ax.set_yticklabels(tk); ax.minorticks_off()
        ax.set_xlabel("place error, wrist camera only, mm"); ax.set_ylabel("place error, wrist + external, mm")
        lo, hi = boot(d); nb = int((d < 0).sum())
        ax.text(0.03, 0.97, f"{lab}: {len(d)} episodes", transform=ax.transAxes, va="top", fontsize=15, color=INK, weight="bold")
        ax.text(0.97, 0.04, "below the diagonal:\nmore accurate with the external camera", transform=ax.transAxes, ha="right", va="bottom", fontsize=12, color=CAM)
        axstyle(ax)
    h, l = axs[1].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, fontsize=13, labelcolor=INK2, handletextpad=0.3, columnspacing=2.5)
    fig.tight_layout(rect=(0, 0.1, 1, 1)); fig.savefig(f"{OUT}/en_paired.png"); plt.close(fig)


def fig_groups(rows):
    S = np.array([r[0] for r in rows]); G = np.array([r[1] for r in rows]); X = np.array([r[2] for r in rows]); Y = np.array([r[3] for r in rows]); D = Y - X
    sets = [("all scenes", np.ones(len(D), bool))] + [(GRU[g], G == g) for g in ("fish2cam", "more_fish", "more_pig", "more_corn")]
    fig, ax = plt.subplots(figsize=(14, 6.4), dpi=150)
    for i, (name, m) in enumerate(sets):
        yb = len(sets) - 1 - i
        for k, (sp, col, mk, off) in enumerate((("val", "#7FA4E0", "o", 0.22), ("test", CAM, "o", 0.0), ("pooled", INK, "D", -0.22))):
            mm = m if sp == "pooled" else m & (S == sp)
            d = D[mm]; lo, hi = boot(d, S[mm] if sp == "pooled" else None)
            ax.plot([lo, hi], [yb + off] * 2, color=col, lw=2.4, solid_capstyle="round")
            ax.scatter([d.mean()], [yb + off], s=90 if mk == "o" else 70, marker=mk, color=col, edgecolor=BG, lw=1.5, zorder=3)
            ax.text(-142, yb + off, f"{int((d < 0).sum())}/{len(d)}", va="center", ha="left", fontsize=12, color=col)
        ax.text(48, yb, f"{X[m].mean():.0f} → {Y[m].mean():.0f} mm", va="center", fontsize=13, color=INK2)
    ax.axvline(0, color=NEU, lw=1.4, ls="--")
    ax.set_yticks(range(len(sets))); ax.set_yticklabels([s[0] for s in sets][::-1], fontsize=13, color=INK)
    ax.set_xlim(-145, 75); ax.set_xlabel("place-error difference, mm (wrist + external minus wrist only); left = better with the external camera")
    ax.text(-142, len(sets) - 0.45, "lower in", fontsize=12, color=INK2); ax.text(48, len(sets) - 0.45, "wrist → two cameras", fontsize=12, color=INK2)
    h = [plt.Line2D([], [], color="#7FA4E0", marker="o", lw=2.4, label="validation"), plt.Line2D([], [], color=CAM, marker="o", lw=2.4, label="test"),
         plt.Line2D([], [], color=INK, marker="D", lw=2.4, label="pooled (exploratory)")]
    ax.legend(handles=h, loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=3, fontsize=13, labelcolor=INK2)
    axstyle(ax, "x"); fig.tight_layout(); fig.savefig(f"{OUT}/en_groups.png"); plt.close(fig)


def fig_command():
    runs = [("core_wrist_b40", "wrist only"), ("core_2cam", "wrist + external"), ("core_2cam_bal", "wrist + external, balanced")]
    cmap = LinearSegmentedColormap.from_list("b", [BG, "#9DBBEA", CAM])
    fig, axs = plt.subplots(1, 3, figsize=(15, 5.6), dpi=150)
    for ax, (r, lab) in zip(axs, runs):
        d = J(r, "core_val_t0")["A_decision"]; t = J(r, "core_test_t0")["A_decision"]; M = np.array(d["matrix_row_norm"])[:, :3]
        ax.imshow(M, cmap=cmap, vmin=0, vmax=0.8)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=15, color="white" if M[i, j] > 0.5 else INK,
                        weight="bold" if i == j else "normal")
        for i in range(3): ax.add_patch(plt.Rectangle((i - 0.5, i - 0.5), 1, 1, fill=False, ec=INK, lw=1.4))
        ax.set_xticks(range(3)); ax.set_xticklabels([RU[o] for o in OBJS]); ax.set_yticks(range(3)); ax.set_yticklabels([f"«{RU[o]}»" for o in OBJS])
        ax.set_xlabel("the plan heads to"); ax.set_title(lab, fontsize=15, color=INK, pad=10)
        lo, hi = d["balanced_acc_ci"]
        ax.text(1, 3.05, f"validation: {d['balanced_acc']:.2f} [{lo:.2f}, {hi:.2f}]\ntest: {t['balanced_acc']:.2f} [{t['balanced_acc_ci'][0]:.2f}, {t['balanced_acc_ci'][1]:.2f}]",
                ha="center", va="top", fontsize=13, color=INK2, linespacing=1.5)
        for s in ax.spines.values(): s.set_visible(False)
        ax.tick_params(length=0)
    axs[0].set_ylabel("command")
    fig.tight_layout(rect=(0, 0.06, 1, 1)); fig.savefig(f"{OUT}/en_command.png"); plt.close(fig)


def fig_leak():
    L = json.load(open(f"{OUT}/layout_leak.json"))
    items = [("most frequent object", L["majority"]), ("object nearest to the base", L["nearest_base"]), ("object farthest from the plate", L["farthest_plate"]),
             ("logistic regression", L["logreg_loo"]), ("5 nearest layouts (kNN)", L["knn5_loo"])]
    fig, ax = plt.subplots(figsize=(13, 5.2), dpi=150)
    for i, (n, v) in enumerate(items):
        ax.barh(i, v, color=CAM if i >= 3 else NEU, height=0.62)
        ax.text(v + 0.012, i, f"{v:.2f}", va="center", fontsize=15, color=INK, weight="bold" if i == 4 else "normal")
    ax.axvline(1 / 3, color=INK2, ls="--", lw=1.3); ax.text(1 / 3 + 0.01, 4.55, "chance: 0.33", fontsize=12, color=INK2)
    ax.set_yticks(range(len(items))); ax.set_yticklabels([n for n, _ in items], fontsize=14, color=INK); ax.set_xlim(0, 1)
    ax.set_xlabel("share of the 77 episodes where the target is guessed from object positions alone (leave-one-out)")
    axstyle(ax, "x"); fig.tight_layout(); fig.savefig(f"{OUT}/en_leak.png"); plt.close(fig)


def fig_topdown():
    rep = {r["episode"]: r for r in json.load(open(f"{R}/lerobot/things_v2/build_report.json"))}
    oxy = json.load(open(f"{OUT}/object_xy.json"))["episodes"]
    d = J("core_2cam", "core_val_t0_rw1")["A_decision"]; eps = d["episodes"]
    pick = [[r for r in eps if r["obj"] == o][0] for o in ("fish", "pig", "corn")]
    fig, axs = plt.subplots(1, 3, figsize=(16, 6.2), dpi=150)
    for ax, r in zip(axs, pick):
        f = r["frames"][0]; di = OBJS.index(r["obj"]); o = oxy[rep[r["ep"]]["name"]]["xy"]
        for k in OBJS:
            ax.scatter(*o[k], s=900, color=OCOL[k], alpha=0.18, lw=0, zorder=1)
            ax.annotate(RU[k], o[k], xytext=(0, -30), textcoords="offset points", ha="center", fontsize=13, color=OCOL[k], weight="bold")
        pl = rep[r["ep"]]["place_xyz_mm"][:2]
        ax.scatter(*pl, marker="s", s=160, facecolor="none", edgecolor=INK2, lw=1.6)
        ax.annotate("plate", pl, xytext=(0, 14), textcoords="offset points", ha="center", fontsize=12, color=INK2)
        dp = np.array(f["demo_path"]); ax.plot(dp[:, 0], dp[:, 1], color=INK, lw=3.2, zorder=3, solid_capstyle="round")
        for c in range(3):
            p = np.array(f["paths"][f"{c}_0"]); ax.plot(p[:, 0], p[:, 1], color=OCOL[OBJS[c]], lw=2.6, zorder=4)
            ax.scatter(*p[-1], s=60, color=OCOL[OBJS[c]], edgecolor=BG, lw=1.4, zorder=5)
        p = np.array(f["paths"][f"{di}_1"]); ax.plot(p[:, 0], p[:, 1], color=NEU, lw=2, zorder=2)
        ax.scatter(*f["now"], s=120, facecolor=BG, edgecolor=INK, lw=2.2, zorder=6)
        pts = np.array([o[k] for k in OBJS] + [pl, f["now"]] + dp.tolist()); c0 = (pts.min(0) + pts.max(0)) / 2; h = (pts.max(0) - pts.min(0)).max() / 2 + 70
        ax.set_xlim(c0[0] - h, c0[0] + h); ax.set_ylim(c0[1] - h, c0[1] + h); ax.set_aspect("equal")
        ax.set_title(f"episode {r['ep']}: the human takes the {r['obj']}", fontsize=15, color=INK); ax.set_xlabel("robot x, mm", fontsize=12); ax.set_ylabel("robot y, mm", fontsize=12)
        ax.tick_params(labelsize=11); axstyle(ax)
    h = [plt.Line2D([], [], color=INK, marker="o", mfc=BG, ls="", ms=10, label="gripper now"), plt.Line2D([], [], color=INK, lw=3.2, label="human")]
    h += [plt.Line2D([], [], color=OCOL[k], lw=2.6, label=f"plan for \"{RU[k]}\"") for k in OBJS]
    h += [plt.Line2D([], [], color=NEU, lw=2, label="same command, other noise")]
    fig.legend(handles=h, loc="lower center", ncol=6, fontsize=13, labelcolor=INK2)
    fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(f"{OUT}/en_topdown_command.png"); plt.close(fig)


def fig_C():
    rows = []
    for sp, F in (("validation", "core_val_BC"), ("test", "core_test_t0")):
        for r, lab in (("core_2cam", "seed 1"), ("core_2cam_s2", "seed 2"), ("core_2cam_bal", "balanced")):
            C = J(r, F)["C"]; rows.append((f"{sp}, {lab}", C["shift_mm"], C["shift_ci"], C.get("self_shift_mm"), C.get("self_shift_ci"), C["towards_donor_frac"]))
    fig, ax = plt.subplots(figsize=(14, 6.2), dpi=150)
    for i, (lab, s, sci, c, cci, frac) in enumerate(rows):
        y = len(rows) - 1 - i + (0.4 if i < 3 else 0)
        ax.barh(y + 0.18, s, height=0.34, color=CAM); ax.errorbar(s, y + 0.18, xerr=[[s - sci[0]], [sci[1] - s]], fmt="none", ecolor=INK2, capsize=3, lw=1.2)
        ax.barh(y - 0.18, c, height=0.34, color=NEU); ax.errorbar(c, y - 0.18, xerr=[[c - cci[0]], [cci[1] - c]], fmt="none", ecolor=INK2, capsize=3, lw=1.2)
        ax.text(sci[1] + 4, y + 0.18, f"{s:.0f} mm; {frac * 100:.0f}% of the way to the donor plate", va="center", fontsize=12, color=INK)
        ax.text(cci[1] + 4, y - 0.18, f"{c:.0f} mm", va="center", fontsize=12, color=INK2)
        ax.text(-4, y, lab, va="center", ha="right", fontsize=13, color=INK)
    ax.set_yticks([]); ax.set_xlim(0, 230); ax.set_xlabel("shift of the plan's place point, mm")
    h = [plt.Rectangle((0, 0), 1, 1, color=CAM, label="external frame from another episode (other plate)"),
         plt.Rectangle((0, 0), 1, 1, color=NEU, label="external frame from the same episode, other moment (control)")]
    ax.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=12.5, labelcolor=INK2)
    axstyle(ax, "x"); fig.tight_layout(); fig.savefig(f"{OUT}/en_C.png"); plt.close(fig)


def fig_spreads():
    runs = [("core_wrist_b40", "wrist only,\nseed 1"), ("core_wrist_b40_s2", "wrist only,\nseed 2"), ("core_2cam", "two cameras,\nseed 1"),
            ("core_2cam_s2", "two cameras,\nseed 2"), ("core_2cam_bal", "two cameras,\nbalanced")]
    fig, ax = plt.subplots(figsize=(14, 5.8), dpi=150); x = np.arange(len(runs)); w = 0.26
    for k, (lab, col, get) in enumerate((("object word changed", CAM, lambda r: J(r, "core_val_t0")["A_decision"]["cmd_spread_mm"]),
                                         ("wording changed (a trained one)", "#8A63D2", lambda r: J(r, "core_val_t0_rw1")["A_decision"]["reword_spread_mm"]),
                                         ("only the noise changed", NEU, lambda r: J(r, "core_val_t0")["A_decision"]["noise_spread_mm"]))):
        v = [get(r) for r, _ in runs]; ax.bar(x + (k - 1) * w, v, w * 0.92, color=col, label=lab)
        for xi, vi in zip(x + (k - 1) * w, v): ax.text(xi, vi + 1, f"{vi:.0f}", ha="center", fontsize=12, color=INK)
    ax.set_xticks(x); ax.set_xticklabels([l for _, l in runs], fontsize=13, color=INK)
    ax.set_ylabel("shift of the plan end, mm"); ax.legend(loc="upper left", fontsize=13, labelcolor=INK2, ncol=3)
    ax.set_ylim(0, 66); axstyle(ax, "y"); fig.tight_layout(); fig.savefig(f"{OUT}/en_spreads.png"); plt.close(fig)


def fig_scene():
    runs = [("core_wrist_b40", "wrist only,\nseed 1"), ("core_wrist_b40_s2", "wrist only,\nseed 2"), ("core_2cam", "two cameras,\nseed 1"),
            ("core_2cam_s2", "two cameras,\nseed 2"), ("core_2cam_bal", "two cameras,\nbalanced")]
    fig, axs = plt.subplots(1, 2, figsize=(15, 5.6), dpi=150, sharey=True)
    for ax, (F, lab) in zip(axs, (("core_val_t0", "validation, 9 scenes"), ("core_test_t0", "test, 15 scenes"))):
        x = np.arange(len(runs)); w = 0.36
        for k, (name, col, want) in enumerate((("command names the object the human took", CAM, True), ("command names another object", NEU, False))):
            v = []
            for r, _ in runs:
                hits = [ch == OBJS.index(e["obj"]) for e in J(r, F)["A_decision"]["episodes"] for cm, ch in e["policy"] if (cm == OBJS.index(e["obj"])) == want]
                v.append(np.mean(hits))
            ax.bar(x + (k - 0.5) * w, v, w * 0.92, color=col, label=name)
            for xi, vi in zip(x + (k - 0.5) * w, v): ax.text(xi, vi + 0.015, f"{vi:.2f}", ha="center", fontsize=12, color=INK)
        ax.set_xticks(x); ax.set_xticklabels([l for _, l in runs], fontsize=11.5, color=INK); ax.set_title(lab, fontsize=15, color=INK)
        ax.set_ylim(0, 1.05); axstyle(ax, "y")
    axs[0].set_ylabel("share of plans heading to\nthe object the human took")
    h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=2, fontsize=13, labelcolor=INK2)
    fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(f"{OUT}/en_scene.png"); plt.close(fig)


if __name__ == "__main__":
    rows = paired_rows()
    for f in (lambda: fig_paired(rows), lambda: fig_groups(rows), fig_command, fig_leak, fig_topdown, fig_C, fig_spreads, fig_scene):
        f()
    print("saved", sorted(x for x in os.listdir(OUT) if x.startswith("en_")))
