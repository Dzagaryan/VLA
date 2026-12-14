"""Exploratory secondary (Fable review 10), run from /storage/fish_vla: venv/bin/python scripts/pooled_groups.py
Per-group place-error difference (mean 2cam seeds - mean wrist_b40 seeds), wrist baseline per group, val / test / pooled
(bootstrap stratified by split), sign tests, post-hoc permutation test fish2cam vs the rest; C control by fallback."""
import json, os, numpy as np
from math import comb
CAM = ["core_2cam", "core_2cam_s2"]; WR = ["core_wrist_b40", "core_wrist_b40_s2"]
def sign_p(k, n): m = min(k, n - k); return min(1.0, 2 * sum(comb(n, i) for i in range(m + 1)) / 2 ** n)
rows = []  # (split, group, diff, wrist, cam)
for sp, F in (("val", "core_val_t0"), ("test", "core_test_t0")):
    J = {r: {e["ep"]: e for e in json.load(open(f"runs/{r}/{F}.json"))["B"]["episodes"]} for r in CAM + WR if os.path.exists(f"runs/{r}/{F}.json")}
    cam = [r for r in CAM if r in J]; wr = [r for r in WR if r in J]; print(sp, "wrist seeds", wr)
    for e in sorted(set.intersection(*[set(J[r]) for r in cam + wr])):
        if not all(J[r][e].get("err_policy") for r in cam + wr): continue
        c = np.mean([np.mean(J[r][e]["err_policy"]) for r in cam]); w = np.mean([np.mean(J[r][e]["err_policy"]) for r in wr])
        rows.append((sp, J[cam[0]][e]["group"], c - w, w, c))
S = np.array([r[0] for r in rows]); G = np.array([r[1] for r in rows]); D = np.array([r[2] for r in rows]); W = np.array([r[3] for r in rows]); C = np.array([r[4] for r in rows])
def strat_boot(mask):
    rng = np.random.default_rng(0); out = []
    idx = {s: np.where(mask & (S == s))[0] for s in ("val", "test")}
    for _ in range(5000):
        out.append(np.concatenate([D[i[rng.integers(len(i), size=len(i))]] for i in idx.values() if len(i)]).mean())
    return np.percentile(out, [2.5, 97.5])
sets = [("all", np.ones(len(D), bool)), ("fish2cam", G == "fish2cam"), ("one plate (more_*)", G != "fish2cam")] + [(g, G == g) for g in ("more_fish", "more_pig", "more_corn")]
print(f"{'group':20s} {'split':6s} {'n':>3s} {'wrist':>7s} {'2cam':>7s} {'diff':>7s} {'better':>7s} {'sign p':>7s}  CI")
for name, m in sets:
    for sp in ("val", "test", "pooled"):
        mm = m & (S == sp) if sp != "pooled" else m
        d = D[mm]; nb = int(np.sum(d < 0)); ci = strat_boot(mm) if sp == "pooled" else ""
        print(f"{name:20s} {sp:6s} {len(d):3d} {W[mm].mean():7.1f} {C[mm].mean():7.1f} {d.mean():+7.1f} {nb:3d}/{len(d):<3d} {sign_p(nb, len(d)):7.3f}  {np.round(ci, 1).tolist() if len(ci) else ''}")
# post-hoc permutation: fish2cam vs rest, labels permuted within split
f = G == "fish2cam"; obs = D[f].mean() - D[~f].mean(); rng = np.random.default_rng(0); cnt = 0
for _ in range(10000):
    fp = f.copy()
    for sp in ("val", "test"):
        i = np.where(S == sp)[0]; fp[i] = rng.permutation(f[i])
    cnt += abs(D[fp].mean() - D[~fp].mean()) >= abs(obs)
print(f"POST-HOC permutation fish2cam vs rest: {obs:+.1f} mm, p = {cnt / 10000:.3f}")
# C: same-episode control split by fallback (self_frame == 0)
for sp, F in (("val", "core_val_BC"), ("test", "core_test_t0")):
    for r in CAM:
        eps = [e for e in json.load(open(f"runs/{r}/{F}.json"))["B"]["episodes"] if e.get("swap")]
        for lab, sel in (("fallback frame 0", lambda s: s["self_frame"] == 0), ("other phase", lambda s: s["self_frame"] != 0)):
            ss = [e["swap"] for e in eps if sel(e["swap"])]
            if not ss: print(f"C {sp} {r} {lab}: n 0"); continue
            sh = sum(np.sum(s["shift_mm"]) for s in ss) / sum(len(s["shift_mm"]) for s in ss)
            se = sum(np.sum(s["self_shift_mm"]) for s in ss) / sum(len(s["self_shift_mm"]) for s in ss)
            st = sum(np.sum(s["self_towards_donor_mm"]) for s in ss) / sum(np.sum(s["self_shift_mm"]) for s in ss)
            print(f"C {sp} {r} {lab}: n {len(ss)}, donor shift {sh:.0f} mm, control shift {se:.0f} mm, control towards donor {st:.2f}")
