"""One comparison table for SmolVLA / TurboVLA / OpenVLA on the teammates' splits (team metric at 100 ms).

Inputs (local copies, read only):
  T = team_results/: TurboVLA report_claude/analysis_{common,study}/*/quality_metrics.json,
                     OpenVLA runs/fish-d405-1epoch/eval_*.json, study_20261214/results/study-*/eval_*.json,
                     study_20261214/results/study/unseen_by_episode.csv
  S = smol_results/: runs/team_<exp>/compare_<part>_best.json (eval_compare.py) and team.log (selected checkpoint)
Per model: its own val-selected checkpoint; joints = mean over 6 axes of MAE of the 100 ms change (rad);
gripper MAE on 0..1; skill = 1 - MAE / MAE of the model's own strongest constant baseline on its own frames
(TurboVLA and SmolVLA: median joints + hold gripper; OpenVLA: train median, the only one in its reports).
usage: python3 team_tables.py T S > team_tables.json
"""
import csv, glob, json, os, sys

T, S = sys.argv[1], sys.argv[2]
OV = f"{T}/OpenVla/study_20261214/results"
TU = f"{T}/TurboVLA/report_claude"
EXPS = ["common", "old-wrist", "paired-both", "paired-wrist", "all-objects", "holdout-fish", "holdout-pig", "holdout-corn"]
mean6 = lambda v: sum(v[:6]) / 6
# test sessions that our dataset dropped at build time (gripper never closes): removed from OpenVLA's per-session
# numbers so that OpenVLA and SmolVLA are scored on the same sessions; TurboVLA saved no per-session numbers.
EXCLUDE = {"paired-both": ("paired/session_20261212_153656",), "paired-wrist": ("paired/session_20261212_153656",)}


def row(model, joints, base, grip=None, grip_acc=None, frames=None, note=""):
    return {"model": model, "joints_mrad": 1000 * joints, "baseline_mrad": 1000 * base if base else None,
            "skill": (1 - joints / base) if base else None, "grip": grip, "grip_acc": grip_acc, "frames": frames, "note": note}


def turbo(exp, part):
    f = f"{TU}/analysis_common/quality_metrics.json" if exp == "common" else f"{TU}/analysis_study/{exp}/quality_metrics.json"
    if not os.path.exists(f):
        return None
    q = json.load(open(f)); p = q["predictors"].get(part)
    if not p:
        return None
    best = q.get("best_checkpoint_by_val") or ("model_step_1200" if exp == "common" else None)
    # chunk index 0 = the 100 ms step (their comparison column); "mae_raw" would average the whole 1.2 s chunk
    m = p[best]["mae_rad_by_index"][0]; bb = p["median_joints_hold_gripper"]["mae_rad_by_index"][0]
    g = p[best]["mae_grip_by_index"][0]
    return row("TurboVLA", m, bb, g, p[best].get("grip_acc"), (p[best].get("valid_steps_per_index") or [None])[0],
               best.replace("model_step_", "step "))


def openvla(exp, part):
    if exp == "common":
        f = f"{T}/OpenVla/runs/fish-d405-1epoch/eval_{'all' if part == 'val' else 'test_all'}.json"
    else:
        if part != "test":
            return None
        fs = glob.glob(f"{OV}/study-{exp}/eval_test_all_checkpoint-*.json")
        f = fs[0] if fs else None
    if not f or not os.path.exists(f):
        return None
    d = json.load(open(f))
    ex = EXCLUDE.get(exp, ())
    if ex and "by_session" in d:  # same sessions as SmolVLA: drop recordings our dataset excluded (broken gripper log)
        ss = {k: v for k, v in d["by_session"].items() if k not in ex}
        n = sum(v["frames"] for v in ss.values())
        j = sum(v["joint_mae_rad"] * v["frames"] for v in ss.values()) / n
        bb = sum(v["median_joint_mae_rad"] * v["frames"] for v in ss.values()) / n
        g = sum(v["grip_mae_raw"] * v["frames"] for v in ss.values()) / n / 66640
        return row("OpenVLA", j, bb, g, None, n, f"without {len(ex)} excluded session(s)")
    return row("OpenVLA", mean6(d["model_mae"]), mean6(d["train_median_mae"]), d["model_mae"][6] / 66640, None, d.get("frames"),
               os.path.basename(f).replace(".json", "").replace("eval_", ""))


def smol(exp, part):
    f = f"{S}/team_{exp}/compare_{part}_best.json"
    if not os.path.exists(f):
        return None
    d = json.load(open(f))["team_metric_100ms"]
    j = d["joints_mean_rad"]; m = d["mae"]
    return row("SmolVLA", j["policy"], j["median_hold"], m["policy"][6], d["grip_acc"]["policy"], d["frames"], "best by val")


def unseen():
    out = {}
    f = f"{OV}/study/unseen_by_episode.csv"
    if os.path.exists(f):
        for r in csv.DictReader(open(f)):
            out.setdefault(r["experiment"], []).append(row("OpenVLA", float(r["joint_mae_rad"]), float(r["median_joint_mae_rad"]),
                                                       float(r["grip_mae_raw"]) / 66640, None, int(r["frames"]), f"{r['sessions']} sessions"))
    for exp in ("holdout-fish", "holdout-pig", "holdout-corn"):
        r = smol(exp, "unseen_all")
        if r:
            out.setdefault(exp, []).append(r)
    return out


res = {"main": {}, "unseen_all": unseen()}
for exp in EXPS:
    for part in (["val", "test"] if exp == "common" else ["test"]):
        sexp = "common" if exp == "old-wrist" else exp  # SmolVLA has one run for the old fish data (same 79/10/10 sessions)
        rows = [r for r in (smol(sexp, part), turbo(exp, part), openvla(exp, part)) if r]
        if rows:
            res["main"][f"{exp}/{part}"] = rows
print(json.dumps(res, indent=1))
