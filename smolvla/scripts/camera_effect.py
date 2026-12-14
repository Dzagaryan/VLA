"""Frozen camera analysis (Fable review 9). run from /storage/fish_vla:
venv/bin/python scripts/camera_effect.py <split file: core_val_t0 | core_test_t0>
Primary: place error, mean of the 2cam seeds minus the mean of the available wrist_b40 seeds, per episode;
paired bootstrap over episodes, count better, exact two-sided sign test. Secondary: heading, A, C, per group."""
import json, os, sys, numpy as np
from math import comb
F = sys.argv[1]; CAM = ["core_2cam", "core_2cam_s2"]; WR = ["core_wrist_b40", "core_wrist_b40_s2"]; ALL = WR + CAM + ["core_2cam_bal"]
J = {r: json.load(open(f"runs/{r}/{F}.json")) for r in ALL if os.path.exists(f"runs/{r}/{F}.json")}
cam = [r for r in CAM if r in J]; wr = [r for r in WR if r in J]
print("runs:", list(J), "| 2cam seeds", cam, "| wrist seeds", wr)
def eps_of(r): return {e["ep"]: e for e in J[r]["B"]["episodes"]}
E = {r: eps_of(r) for r in J}
def sign_p(k, n):  # exact two-sided sign test
    m = min(k, n - k); return min(1.0, 2 * sum(comb(n, i) for i in range(m + 1)) / 2 ** n)
def boot(d):
    rng = np.random.default_rng(0); bs = [d[rng.integers(len(d), size=len(d))].mean() for _ in range(5000)]; return np.percentile(bs, [2.5, 97.5])
for k, u in (("err_policy", "mm"), ("angle_policy", "deg")):
    eps = [e for e in sorted(set.intersection(*[set(E[r]) for r in cam + wr])) if all(E[r][e].get(k) for r in cam + wr)]
    m = lambda rs: np.array([np.mean([np.mean(E[r][e][k]) for r in rs]) for e in eps])
    d = m(cam) - m(wr); lo, hi = boot(d); nb = int(np.sum(d < 0))
    print(f"{'PRIMARY' if k == 'err_policy' else 'secondary'} {k}: 2cam {m(cam).mean():.1f} vs wrist {m(wr).mean():.1f} {u}; diff {d.mean():+.1f} [{lo:+.1f},{hi:+.1f}], better {nb}/{len(d)}, sign test p={sign_p(nb, len(d)):.3f}")
    for g in sorted(set(E[cam[0]][e]["group"] for e in eps)):
        s = [i for i, e in enumerate(eps) if E[cam[0]][e]["group"] == g]
        print(f"    {g} (n={len(s)}): {d[s].mean():+.1f}, better {int(np.sum(d[s] < 0))}/{len(s)}")
    if len(cam) > 1:
        d2 = np.array([np.mean(E[cam[1]][e][k]) - np.mean(E[cam[0]][e][k]) for e in eps]); print(f"    seed to seed 2cam: {d2.mean():+.1f} {boot(d2).round(1).tolist()}")
for r in J:
    o = J[r]; b = o["B"]; s = f"{r:16s} B err {b['err_policy_mm']:.1f} {np.round(b['err_policy_ci'],1).tolist()} heading {b['angle_policy_deg']:.1f} hold {b['err_hold_mm']:.1f} n {b['n_episodes']}"
    if "A_decision" in o:
        a = o["A_decision"]; s += f" | A bal {a['balanced_acc']:.2f} {np.round(a['balanced_acc_ci'],2).tolist()} toward {a['toward_named_mm']:.1f} {np.round(a['toward_named_ci'],1).tolist()} cmd {a['cmd_spread_mm']:.0f} noise {a['noise_spread_mm']:.0f} n {a['n_episodes']}"
    if "C" in o:
        c = o["C"]; s += f" | C shift {c['shift_mm']:.0f} towards {c['towards_donor_frac']:.2f} self {c.get('self_shift_mm', float('nan')):.0f} fallback {c.get('self_frame_fallback_n')} n {c['n_episodes']}"
    print(s)
print("groups:", {g: sum(1 for e in E[ALL[2]].values() if e["group"] == g) for g in sorted(set(e["group"] for e in E[ALL[2]].values()))} if ALL[2] in E else "")
