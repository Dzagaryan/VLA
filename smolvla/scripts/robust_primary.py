"""Exploratory robustness of the primary (Fable review 11), run from /storage/fish_vla.
Per episode: mean of 2cam seeds vs mean of wrist_b40 seeds. Wilcoxon signed-rank, ratio of geometric means with a bootstrap CI
(stratified by split for pooled), and the permutation test fish2cam vs the rest with labels permuted within split."""
import json, os, numpy as np
def wilcoxon_p(d, n=200000):  # signed-rank test by random sign flips (no scipy in the venv)
    d = d[d != 0]; r = np.argsort(np.argsort(np.abs(d))) + 1.0; obs = abs(np.sum(r * np.sign(d)))
    rng = np.random.default_rng(0); sims = np.abs((rng.choice([-1.0, 1.0], size=(n, len(d))) * r).sum(1))
    return float(np.mean(sims >= obs))
CAM = ["core_2cam", "core_2cam_s2"]; WR = ["core_wrist_b40", "core_wrist_b40_s2"]
S, G, X, Y = [], [], [], []
for sp, F in (("val", "core_val_t0"), ("test", "core_test_t0")):
    J = {r: {e["ep"]: e for e in json.load(open(f"runs/{r}/{F}.json"))["B"]["episodes"]} for r in CAM + WR}
    for e in sorted(set.intersection(*[set(J[r]) for r in J])):
        if not all(J[r][e].get("err_policy") for r in J): continue
        S.append(sp); G.append(J[CAM[0]][e]["group"])
        X.append(np.mean([np.mean(J[r][e]["err_policy"]) for r in WR])); Y.append(np.mean([np.mean(J[r][e]["err_policy"]) for r in CAM]))
S, G, X, Y = map(np.array, (S, G, X, Y)); L = np.log(Y) - np.log(X); D = Y - X
for name in ("val", "test", "pooled"):
    m = (S == name) if name != "pooled" else np.ones(len(S), bool)
    rng = np.random.default_rng(0); bs = []
    idx = [np.where(m & (S == s))[0] for s in ("val", "test")]; idx = [i for i in idx if len(i)]
    for _ in range(5000): bs.append(np.concatenate([L[i[rng.integers(len(i), size=len(i))]] for i in idx]).mean())
    lo, hi = np.exp(np.percentile(bs, [2.5, 97.5]))
    print(f"{name:6s} n {m.sum():2d}  Wilcoxon p = {wilcoxon_p(D[m]):.3f}  ratio of geometric means 2cam/wrist = {np.exp(L[m].mean()):.2f} [{lo:.2f}, {hi:.2f}]  median diff {np.median(D[m]):+.1f} mm")
f = G == "fish2cam"; obs = D[f].mean() - D[~f].mean(); rng = np.random.default_rng(0); cnt = 0
for _ in range(10000):
    fp = f.copy()
    for sp in ("val", "test"):
        i = np.where(S == sp)[0]; fp[i] = rng.permutation(f[i])
    cnt += abs(D[fp].mean() - D[~fp].mean()) >= abs(obs)
print(f"post-hoc permutation fish2cam vs rest (2 seeds each side): {obs:+.1f} mm, p = {cnt / 10000:.4f}")
