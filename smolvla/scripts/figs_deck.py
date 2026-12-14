"""All figures of the defence deck in one style (no titles; the slide carries them).
run from /storage/fish_vla on CPU: venv/bin/python scripts/figs_deck.py  ->  viz/d_*.png
Sizes: full width 15 x 5.6 in, half width 7.4 x 5.6 in, dpi 160. Colours: two-camera blue, wrist-only orange, baselines grey."""
import json, os, numpy as np, matplotlib
from math import comb
matplotlib.use("Agg"); import matplotlib.pyplot as plt

R = "/storage/fish_vla"; OUT = f"{R}/viz"
BG, INK, INK2, GRID, NEU = "#FFFFFF", "#1E1E1E", "#5A5A5A", "#E4E1DA", "#A7A299"
G1, G2 = "#3D3D3D", "#B9B4AA"  # dark and light grey: splits, groups, predictors
CAM, CAM2, WR, WR2 = "#2F6DB5", "#8EB0DC", "#D9622B", "#EDA57F"
OBJ = ["fish", "pig", "corn"]
FULL, HALF, DPI = (10, 6.4), (9, 6.4), 160  # v3: figures sit beside an explanation column
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 16, "axes.edgecolor": "#BDB8AE", "axes.labelcolor": INK2,
                     "axes.labelsize": 15, "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 15, "ytick.labelsize": 15,
                     "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG, "legend.frameon": False,
                     "legend.fontsize": 15, "axes.spines.top": False, "axes.spines.right": False})
CAMS, WRS = ["core_2cam", "core_2cam_s2"], ["core_wrist_b40", "core_wrist_b40_s2"]


def J(run, f):
    p = f"{R}/runs/{run}/{f}.json"; return json.load(open(p)) if os.path.exists(p) else None


def grid(ax, axis="y"):
    ax.grid(color=GRID, lw=0.9, axis=axis); ax.set_axisbelow(True)


def save(fig, name):
    fig.tight_layout(); fig.savefig(f"{OUT}/{name}.png", dpi=DPI); plt.close(fig)


def boot(d, strata=None, n=5000):
    rng = np.random.default_rng(0); groups = [np.arange(len(d))] if strata is None else [np.where(strata == s)[0] for s in np.unique(strata)]
    out = [np.concatenate([d[g[rng.integers(len(g), size=len(g))]] for g in groups]).mean() for _ in range(n)]
    return np.percentile(out, [2.5, 97.5])


def ep_err(run, f):
    d = J(run, f); return {e["ep"]: float(np.mean(e["err_policy"])) for e in d["B"]["episodes"] if e.get("err_policy")} if d else None


# ---------- 1. input ablation on the two-camera data (validation, place error, mean of two seeds) ----------
def fig_ablation():
    rows = [("two-camera policy, all inputs", CAMS, "core_val_t0", CAM), ("  without the external image", CAMS, "core_val_abl_black_ext", CAM2),
            ("  without the wrist image", CAMS, "core_val_abl_black_wrist", CAM2), ("  without both images", CAMS, "core_val_abl_black_both", CAM2),
            ("  without the command text", CAMS, "core_val_abl_empty_text", CAM2),
            ("wrist-only policy, all inputs", WRS, "core_val_t0", WR), ("  without the wrist image", WRS, "core_val_abl_black_wrist", WR2),
            ("  without the command text", WRS, "core_val_abl_empty_text", WR2)]
    fig, ax = plt.subplots(figsize=FULL); labs = []; table = {}
    hold = J("core_2cam", "core_val_t0")["B"]["err_hold_mm"]
    for i, (lab, runs, f, col) in enumerate(rows):
        per = [ep_err(r, f) for r in runs]
        if any(p is None for p in per): continue
        eps = sorted(set.intersection(*[set(p) for p in per])); v = np.array([np.mean([p[e] for p in per]) for e in eps])
        lo, hi = boot(v); y = len(rows) - 1 - i
        ax.barh(y, v.mean(), color=col, height=0.62); ax.errorbar(v.mean(), y, xerr=[[v.mean() - lo], [hi - v.mean()]], fmt="none", ecolor=INK2, capsize=3, lw=1.2)
        ax.text(hold + 3 if hi + 3 < hold + 2 < hi + 40 else hi + 3, y, f"{v.mean():.0f} mm", va="center", fontsize=15.5, color=INK, zorder=5, bbox=dict(fc=BG, ec="none", pad=1.5)); labs.append((y, lab)); table[f"{i}: {lab.strip()}"] = round(float(v.mean()), 1)
    ax.axvline(hold, color=INK2, ls="--", lw=1.3); ax.text(hold + 2, len(rows) - 0.45, f"hold still: {hold:.0f} mm", color=INK2, fontsize=14.5, bbox=dict(fc=BG, ec="none", pad=1.5))
    ax.set_yticks([y for y, _ in labs]); ax.set_yticklabels([l for _, l in labs], fontsize=15.5, color=INK)
    ax.set_xlabel("place error on validation, mm"); grid(ax, "x")
    save(fig, "d_ablation"); json.dump(table, open(f"{OUT}/d_ablation.json", "w"), indent=1); print("ablation", table)


# ---------- 2. stage-0 ablation (fish-only, wrist-only data), joint error at 50 steps ----------
def fig_ablation0():
    v = {"none": 4.75, "black image": 5.71, "image from another episode": 5.81, "empty text": 5.60, "wrong text": 5.06,
         "joint state + 5 deg noise": 6.28, "image 0.5 s old": 4.93}
    g = {"none": 7.93, "black image": 11.25, "image from another episode": 12.05, "empty text": 9.56, "wrong text": 8.76,
         "joint state + 5 deg noise": 9.27, "image 0.5 s old": 8.48}
    fig, axs = plt.subplots(1, 2, figsize=FULL, sharey=True)
    names = list(v)[::-1]; y = np.arange(len(names))
    for ax, d, unit, base, xl in ((axs[0], v, "deg", 5.74, "joint error over 50 steps (1.7 s), deg"), (axs[1], g, "mm", None, "gripper error over 50 steps, mm")):
        vals = [d[n] for n in names]
        ax.barh(y, vals, color=[WR if n == "none" else WR2 for n in names], height=0.62)
        for yi, vi in zip(y, vals): ax.text(vi + 0.08, yi, f"{vi:.2f}" if unit == "deg" else f"{vi:.1f}", va="center", fontsize=14.5, color=INK, zorder=5, bbox=dict(fc=BG, ec="none", pad=1.5))
        if base: ax.axvline(base, color=INK2, ls="--", lw=1.3); ax.text(base + 0.05, len(names) - 0.5, f"hold still: {base}", color=INK2, fontsize=14.5, bbox=dict(fc=BG, ec="none", pad=1.5))
        ax.set_xlabel(xl); grid(ax, "x")
    axs[0].set_yticks(y); axs[0].set_yticklabels([("all inputs" if n == "none" else n) for n in names], fontsize=15.5, color=INK)
    save(fig, "d_ablation0")


# ---------- 3. paired place error, validation and test ----------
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
    fig, axs = plt.subplots(1, 2, figsize=(10, 5.4))
    lo_ax, m = 5, 280
    for ax, sp, lab in zip(axs, ("val", "test"), ("validation, 17 episodes", "test, 23 episodes")):
        rr = [r for r in rows if r[0] == sp]; x = np.array([r[2] for r in rr]); y = np.array([r[3] for r in rr])
        ax.fill_between([lo_ax, m], [lo_ax, lo_ax], [lo_ax, m], color=CAM, alpha=0.06, lw=0)
        ax.plot([lo_ax, m], [lo_ax, m], color=NEU, lw=1.3, ls="--")
        f2 = np.array([r[1] == "fish2cam" for r in rr])
        ax.scatter(x[f2], y[f2], s=130, color=G1, edgecolor=BG, lw=1.4, zorder=3, label="fish scenes: the place point varies")
        ax.scatter(x[~f2], y[~f2], s=130, facecolor=BG, edgecolor=G1, lw=2.2, zorder=3, label="three-object scenes: the plate stays put")
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lo_ax, m); ax.set_ylim(lo_ax, m); ax.set_aspect("equal")
        tk = [5, 10, 20, 50, 100, 200]; ax.set_xticks(tk); ax.set_xticklabels(tk); ax.set_yticks(tk); ax.set_yticklabels(tk); ax.minorticks_off()
        ax.set_xlabel("wrist-only, mm"); ax.set_ylabel("two-camera, mm"); ax.set_title(lab, fontsize=16, color=INK, loc="left")
        ax.text(0.97, 0.04, "below the line:\ncamera helps", transform=ax.transAxes, ha="right", va="bottom", fontsize=14.5, color=INK2)
        grid(ax, "both")
    h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="upper center", ncol=2, fontsize=14.5, labelcolor=INK2, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=[0, 0, 1, 0.9]); fig.savefig(f"{OUT}/d_paired.png", dpi=DPI); plt.close(fig)


# ---------- 4. per-group difference ----------
def fig_groups(rows):
    S = np.array([r[0] for r in rows]); G = np.array([r[1] for r in rows]); X = np.array([r[2] for r in rows]); Y = np.array([r[3] for r in rows]); D = Y - X
    names = {"fish2cam": "fish scenes, place varies", "more_fish": "three objects, fish taken", "more_pig": "three objects, pig taken", "more_corn": "three objects, corn taken"}
    sets = [("all scenes", np.ones(len(D), bool))] + [(names[g], G == g) for g in names]
    fig, ax = plt.subplots(figsize=FULL)
    for i, (name, m) in enumerate(sets):
        yb = len(sets) - 1 - i
        for sp, col, off in (("val", "#8C877E", 0.18), ("test", G1, -0.18)):
            mm = m & (S == sp); d = D[mm]; lo, hi = boot(d)
            ax.plot([lo, hi], [yb + off] * 2, color=col, lw=3.6, solid_capstyle="round"); ax.scatter([d.mean()], [yb + off], s=110, color=col, edgecolor=BG, lw=1.4, zorder=3)
            ax.text(22, yb + off, f"{int((d < 0).sum())} of {len(d)} better", va="center", fontsize=14.5, color=INK if sp == "test" else "#5A5A5A", bbox=dict(fc=BG, ec="none", pad=1.5))
    ax.axvline(0, color=NEU, lw=1.3, ls="--")
    ax.set_yticks(range(len(sets))); ax.set_yticklabels([s[0] for s in sets][::-1], fontsize=15.5, color=INK); ax.set_xlim(-130, 75)
    ax.set_xlabel("two-camera minus wrist-only, mm  (left of 0: the camera helps)")
    ax.legend(handles=[plt.Line2D([], [], color="#8C877E", marker="o", lw=3.6, label="validation"), plt.Line2D([], [], color=G1, marker="o", lw=3.6, label="test")],
              loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=14.5, labelcolor=INK2)
    grid(ax, "x"); save(fig, "d_groups")


# ---------- 5. frame swap ----------
def fig_swap():
    rows = []
    for sp, F in (("validation", "core_val_BC"), ("test", "core_test_t0")):
        for r, lab in (("core_2cam", "seed 1"), ("core_2cam_s2", "seed 2")):
            E = [e["swap"] for e in J(r, F)["B"]["episodes"] if e.get("swap")]
            sh = np.array([np.mean(s["shift_mm"]) for s in E]); tw = np.array([np.mean(s["towards_donor_mm"]) for s in E])
            ss = np.array([np.mean(s["self_shift_mm"]) for s in E])
            rows.append((f"{sp}, {lab}", sh.mean(), tw.mean(), ss.mean(), tw.sum() / sum(s["donor_dist_mm"] for s in E)))
    fig, ax = plt.subplots(figsize=FULL); h = 0.26
    for i, (lab, sh, tw, ss, way) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.barh(y + h, sh, height=h, color=CAM2); ax.barh(y, tw, height=h, color=CAM); ax.barh(y - h, ss, height=h, color=NEU)
        ax.text(sh + 2, y + h, f"{sh:.0f} mm", va="center", fontsize=14.5, color=INK2, bbox=dict(fc=BG, ec="none", pad=1))
        ax.text(tw + 2, y, f"{tw:.0f} mm ({way * 100:.0f}% of the way)", va="center", fontsize=14.5, color=INK, bbox=dict(fc=BG, ec="none", pad=1))
        ax.text(ss + 2, y - h, f"{ss:.0f} mm", va="center", fontsize=14.5, color=INK2, bbox=dict(fc=BG, ec="none", pad=1))
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=15.5, color=INK); ax.set_xlim(0, 230)
    ax.set_xlabel("movement of the plan's place point, mm (two-camera policy)")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=CAM2, label="other episode's image: total move"),
                       plt.Rectangle((0, 0), 1, 1, color=CAM, label="part towards its place point"),
                       plt.Rectangle((0, 0), 1, 1, color=NEU, label="control: same-episode image")], loc="lower left", bbox_to_anchor=(0, 1.0), ncol=1, fontsize=14.5, labelcolor=INK2)
    grid(ax, "x"); save(fig, "d_swap")


# ---------- 6. layout leak ----------
def knn5_loo(X, Y):
    X = (X - X.mean(0)) / (X.std(0) + 1e-6); hit = []
    for i in range(len(Y)):
        d = ((X - X[i]) ** 2).sum(1); d[i] = 1e18; nn = np.argsort(d)[:5]
        v, c = np.unique(Y[nn], return_counts=True); hit.append(v[c.argmax()] == Y[i])
    return float(np.mean(hit))


def fig_leak():
    """what gives the target away in the three-object scenes: 5-NN leave-one-out on one cue at a time"""
    import glob as _g
    import pyarrow.parquet as _pq
    L = json.load(open(f"{OUT}/layout_leak.json"))
    root = "/storage/fish_vla/lerobot/things_v2"
    rep = [r for r in json.load(open(f"{root}/build_report.json")) if r["group"] != "fish2cam" and not r["shifted"]]
    t = _pq.read_table(sorted(_g.glob(f"{root}/data/*/*.parquet")), columns=["episode_index", "frame_index", "observation.state"]).to_pandas()
    s0 = {int(e): np.array(g.sort_values("frame_index")["observation.state"].values[0]) for e, g in t.groupby("episode_index")}
    Y = np.array([r["object"] for r in rep])
    plate = knn5_loo(np.array([r["place_xyz_mm"][:2] for r in rep], float), Y)
    pose = knn5_loo(np.stack([s0[r["episode"]][:6] for r in rep]), Y)
    items = [("most frequent object", L["majority"], G2), ("object nearest the robot base", L["nearest_base"], G2),
             ("object farthest from the plate", L["farthest_plate"], G2), ("robot start pose (joint angles)", pose, G1),
             ("object positions (layout)", L["knn5_loo"], G1), ("plate position", plate, G1)]
    json.dump({"plate_knn5": plate, "start_pose_knn5": pose, "layout_knn5": L["knn5_loo"], "n_plate_pose": len(Y)}, open(f"{OUT}/d_leak.json", "w"))
    fig, ax = plt.subplots(figsize=HALF)
    for i, (n, v, c) in enumerate(items):
        ax.barh(i, v, color=c, height=0.62); ax.text(v + 0.015, i, f"{v:.2f}", va="center", fontsize=15.5, color=INK)
    ax.axvline(1 / 3, color=INK2, ls="--", lw=1.3); ax.text(1 / 3 + 0.01, len(items) - 0.55, "chance", fontsize=14.5, color=INK2)
    ax.set_yticks(range(len(items))); ax.set_yticklabels([n for n, _, _ in items], fontsize=15, color=INK); ax.set_xlim(0, 1)
    ax.set_xlabel("share of episodes where the target is guessed\n(dark: 5 most similar episodes by this cue alone)"); grid(ax, "x"); save(fig, "d_leak")
    print("leak", {"plate": plate, "pose": pose, "layout": L["knn5_loo"]})


# ---------- 7. command test: accuracy and where the plans go ----------
RUNS5 = [("core_wrist_b40", "wrist-only\nseed 1", WR), ("core_wrist_b40_s2", "wrist-only\nseed 2", WR), ("core_2cam", "two-camera\nseed 1", CAM),
         ("core_2cam_s2", "two-camera\nseed 2", CAM), ("core_2cam_bal", "two-camera\nbalanced", CAM)]


SHORT5 = ["wrist\nseed 1", "wrist\nseed 2", "2-cam\nseed 1", "2-cam\nseed 2", "2-cam\nbalanced"]


def fig_command():
    """two figures: d_command_acc (balanced accuracy) and d_command_where (test plans heading to the human's object)"""
    x = np.arange(len(RUNS5)); w = 0.36
    fig, ax = plt.subplots(figsize=(7.8, 4.7))
    for k, (F, lab) in enumerate((("core_val_t0", "validation, 9 scenes"), ("core_test_t0", "test, 15 scenes"))):
        v = [J(r, F)["A_decision"] for r, _, _ in RUNS5]
        m = [a["balanced_acc"] for a in v]; lo = [a["balanced_acc"] - a["balanced_acc_ci"][0] for a in v]; hi = [a["balanced_acc_ci"][1] - a["balanced_acc"] for a in v]
        ax.bar(x + (k - 0.5) * w, m, w * 0.92, color=[G2 if k == 0 else G1] * len(x), label=lab)
        ax.errorbar(x + (k - 0.5) * w, m, yerr=[lo, hi], fmt="none", ecolor=INK2, capsize=3, lw=1.1)
    ax.axhline(1 / 3, color=INK2, ls="--", lw=1.3)
    ax.set_ylim(0, 1); ax.set_ylabel("command accuracy"); ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, labelcolor=INK2, fontsize=14)
    ax.set_xticks(x); ax.set_xticklabels(SHORT5, fontsize=14, color=INK); grid(ax, "y"); save(fig, "d_command_acc")
    fig, ax = plt.subplots(figsize=(7.8, 4.7))
    for k, (want, lab, col) in enumerate(((True, "command names the operator's object", G1), (False, "command names another object", G2))):
        v = []
        for r, _, _ in RUNS5:
            hits = [ch == OBJ.index(e["obj"]) for e in J(r, "core_test_t0")["A_decision"]["episodes"] for cm, ch in e["policy"] if (cm == OBJ.index(e["obj"])) == want]
            v.append(np.mean(hits))
        ax.bar(x + (k - 0.5) * w, v, w * 0.92, color=col, label=lab)
    ax.set_ylim(0, 1.08); ax.set_ylabel("share of test plans"); ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=1, labelcolor=INK2, fontsize=14)
    ax.set_xticks(x); ax.set_xticklabels(SHORT5, fontsize=14, color=INK); grid(ax, "y"); save(fig, "d_command_where")


# ---------- 8. sensitivity to the text ----------
def fig_text():
    fig, ax = plt.subplots(figsize=FULL); x = np.arange(len(RUNS5)); w = 0.26
    for k, (lab, col, get) in enumerate((("another object word", G1, lambda r: J(r, "core_val_t0")["A_decision"]["cmd_spread_mm"]),
                                         ("another wording, same object", "#7D786F", lambda r: J(r, "core_val_t0_rw1")["A_decision"]["reword_spread_mm"]),
                                         ("another start noise, same command", G2, lambda r: J(r, "core_val_t0")["A_decision"]["noise_spread_mm"]))):
        v = [get(r) for r, _, _ in RUNS5]; ax.bar(x + (k - 1) * w, v, w * 0.92, color=col, label=lab)
        for xi, vi in zip(x + (k - 1) * w, v): ax.text(xi, vi + 0.8, f"{vi:.0f}", ha="center", fontsize=14.5, color=INK)
    ax.set_xticks(x); ax.set_xticklabels([l for _, l, _ in RUNS5], fontsize=15, color=INK); ax.set_ylim(0, 62)
    ax.set_ylabel("move of the plan end, mm (validation)"); ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=1, labelcolor=INK2); grid(ax, "y")
    save(fig, "d_text")



# ---------- v4: per-episode dumbbell, pooled groups, text effect by what was changed ----------
GSHORT = {"fish2cam": "fish scene", "more_fish": "3 objects: fish", "more_pig": "3 objects: pig", "more_corn": "3 objects: corn"}


def fig_paired2(rows):
    fig, axs = plt.subplots(1, 2, figsize=(10, 6.4), gridspec_kw={"height_ratios": [1]})
    for ax, sp, lab in zip(axs, ("val", "test"), ("validation, 17 episodes", "test, 23 episodes")):
        rr = sorted([r for r in rows if r[0] == sp], key=lambda r: r[2])
        y = np.arange(len(rr))
        for yi, r in zip(y, rr):
            ax.plot([r[2], r[3]], [yi, yi], color="#C9C4BA", lw=2.2, zorder=1)
        ax.scatter([r[2] for r in rr], y, s=70, color=WR, edgecolor=BG, lw=1.2, zorder=3, label="wrist camera only")
        ax.scatter([r[3] for r in rr], y, s=70, color=CAM, edgecolor=BG, lw=1.2, zorder=3, label="wrist + external camera")
        ax.set_xscale("log"); ax.set_xlim(4, 400); tk = [5, 10, 20, 50, 100, 200]; ax.set_xticks(tk); ax.set_xticklabels(tk); ax.minorticks_off()
        ax.set_yticks(y); ax.set_yticklabels([GSHORT[r[1]] for r in rr], fontsize=11.5, color=INK); ax.set_ylim(-0.7, len(rr) - 0.3)
        for t_ in ax.get_yticklabels():
            if t_.get_text() == "fish scene": t_.set_fontweight("bold")
        ax.set_xlabel("place error, mm (log scale)"); ax.set_title(lab, fontsize=15, color=INK, loc="left"); grid(ax, "x")
    h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="upper center", ncol=2, fontsize=14.5, labelcolor=INK2, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=[0, 0, 1, 0.93]); fig.savefig(f"{OUT}/d_paired2.png", dpi=DPI); plt.close(fig)


def fig_groups2(rows):
    S = np.array([r[0] for r in rows]); G = np.array([r[1] for r in rows]); X = np.array([r[2] for r in rows]); Y = np.array([r[3] for r in rows])
    names = [("fish2cam", "fish scenes\n(two plates, they move)"), ("more_fish", "3 objects, fish taken\n(one plate, fixed)"),
             ("more_pig", "3 objects, pig taken\n(one plate, fixed)"), ("more_corn", "3 objects, corn taken\n(one plate, fixed)")]
    fig, ax = plt.subplots(figsize=(10, 6.4)); out = {}
    for i, (g, lab) in enumerate(names):
        m = G == g; yb = len(names) - 1 - i
        for v, col, off in ((X[m].mean(), WR, 0.19), (Y[m].mean(), CAM, -0.19)):
            ax.barh(yb + off, v, 0.36, color=col); ax.text(v + 1.5, yb + off, f"{v:.0f} mm", va="center", fontsize=14.5, color=INK)
        nb = {sp: (int(((Y < X) & m & (S == sp)).sum()), int((m & (S == sp)).sum())) for sp in ("val", "test")}
        out[g] = {"n": int(m.sum()), "wrist": round(float(X[m].mean()), 1), "cam": round(float(Y[m].mean()), 1), "better": int((Y[m] < X[m]).sum()),
                  "val": {"wrist": round(float(X[m & (S == "val")].mean()), 1), "cam": round(float(Y[m & (S == "val")].mean()), 1), "better": nb["val"]},
                  "test": {"wrist": round(float(X[m & (S == "test")].mean()), 1), "cam": round(float(Y[m & (S == "test")].mean()), 1), "better": nb["test"]}}
        ax.text(98, yb, f"{int((Y[m] < X[m]).sum())} of {int(m.sum())}\nbetter", va="center", ha="left", fontsize=14.5, color=INK2)
    ax.set_yticks(range(len(names))); ax.set_yticklabels([n for _, n in names][::-1], fontsize=14, color=INK); ax.set_xlim(0, 115)
    ax.set_xlabel("mean place error, mm (validation and test together)"); grid(ax, "x")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=WR, label="wrist camera only"), plt.Rectangle((0, 0), 1, 1, color=CAM, label="wrist + external camera")],
              loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=14.5, labelcolor=INK2)
    save(fig, "d_groups2"); json.dump(out, open(f"{OUT}/d_groups2.json", "w"), indent=1); print("groups2", out)


def fig_text2():
    std = [r for r, _, _ in RUNS5 if "bal" not in r]; bal = [r for r, _, _ in RUNS5 if "bal" in r]
    gets = [("start noise only", lambda r: J(r, "core_val_t0")["A_decision"]["noise_spread_mm"]),
            ("object word\n(\"fish\" → \"pig\")", lambda r: J(r, "core_val_t0")["A_decision"]["cmd_spread_mm"]),
            ("wording, same object\n(\"pick up the fish and put it…\"\n→ \"put the fish…\")", lambda r: J(r, "core_val_t0_rw1")["A_decision"]["reword_spread_mm"])]
    fig, ax = plt.subplots(figsize=(10, 6.4)); x = np.arange(len(gets)); w = 0.36; out = {}
    for k, (runs, lab, col) in enumerate(((std, "2 wrist-only + 2 two-camera runs (mean)", G1), (bal, "balanced run (random wording every time)", G2))):
        v = [float(np.mean([g(r) for r in runs])) for _, g in gets]; out[lab] = [round(a, 1) for a in v]
        ax.bar(x + (k - 0.5) * w, v, w * 0.92, color=col, label=lab)
        for xi, vi in zip(x + (k - 0.5) * w, v): ax.text(xi, vi + 0.8, f"{vi:.0f}", ha="center", fontsize=15, color=INK)
    ax.set_xticks(x); ax.set_xticklabels([l for l, _ in gets], fontsize=14, color=INK); ax.set_ylim(0, 58)
    ax.set_ylabel("how far the plan end moves, mm"); ax.set_xlabel("what we changed in the input", labelpad=8)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=1, labelcolor=INK2); grid(ax, "y")
    save(fig, "d_text2"); print("text2", out)

if __name__ == "__main__":
    rows = paired_rows()
    import sys
    if "v4" in sys.argv:
        fig_paired2(rows); fig_groups2(rows); fig_text2(); fig_command(); sys.exit(0)
    for f in (fig_ablation, fig_ablation0, lambda: fig_paired(rows), lambda: fig_groups(rows), fig_swap, fig_leak, fig_command, fig_text):
        try:
            f()
        except Exception as ex:
            print("FAILED", getattr(f, "__name__", "lambda"), ex)
    print("saved", sorted(x for x in os.listdir(OUT) if x.startswith("d_")))
