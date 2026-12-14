"""run from /storage/fish_vla: venv/bin/python scripts/word_offset_cv.py
Out-of-sample check of the fixed per-word offset (Fable review 7):
  share of the command variance on val explained by per-word offsets estimated (a) on train scenes,
  (b) leave-one-episode-out on val; bootstrap over val episodes.
Positive control for the decision window: do the demonstrated paths themselves head to their object?
"""
import json, numpy as np
OBJS = ["fish", "pig", "corn"]
rep = {r["episode"]: r for r in json.load(open("lerobot/things_v2/build_report.json"))}
oxy = json.load(open("viz/object_xy.json"))["episodes"]


def offsets(A):  # per episode: list of (3, 2) arrays, end(c) - mean over c
    out = {}
    for r in A:
        L = []
        for f in r["frames"]:
            E = np.array([f["ends"][f"{c}_0"] for c in range(3)]); L.append(E - E.mean(0))
        out[r["ep"]] = np.array(L)
    return out


def share(O, mu):  # explained share of sum of squares by the fixed offsets mu (3, 2)
    X = np.concatenate(list(O.values()))
    return 1 - np.sum((X - mu) ** 2) / np.sum(X ** 2)


rng = np.random.default_rng(0)
for run in ["core_wrist", "core_2cam", "core_2cam_bal"]:
    tr = offsets(json.load(open(f"runs/{run}/core_train_A.json"))["A_decision"]["episodes"])
    va = offsets(json.load(open(f"runs/{run}/core_val_t0.json"))["A_decision"]["episodes"])
    mu_tr = np.concatenate(list(tr.values())).mean(0)
    loo = []
    for e in va:
        mu = np.concatenate([va[x] for x in va if x != e]).mean(0)
        X = va[e]; loo.append((np.sum((X - mu) ** 2), np.sum(X ** 2)))
    loo = np.array(loo)
    eps = list(va)
    bs = []
    for _ in range(2000):
        s = [eps[i] for i in rng.integers(len(eps), size=len(eps))]
        bs.append(share({k: va[x] for k, x in enumerate(s)}, mu_tr))
    print(f"{run:14s} offsets from train -> val share {share(va, mu_tr):.2f} [{np.percentile(bs, 2.5):.2f}, {np.percentile(bs, 97.5):.2f}]"
          f"   leave-one-episode-out on val {1 - loo[:, 0].sum() / loo[:, 1].sum():.2f}"
          f"   train offsets (mm): " + str({OBJS[c]: mu_tr[c].round(0).tolist() for c in range(3)}))

# positive control: demo paths in the decision window (from the rw1 file, which saves them)
A = json.load(open("runs/core_2cam_bal/core_val_t0_rw1.json"))["A_decision"]
print("rule_acc_on_demos (decision window):", round(A["rule_acc_on_demos"], 3))
tw, lens = [], []
for r in A["episodes"]:
    o = oxy[rep[r["ep"]]["name"]]["xy"]; di = OBJS.index(r["obj"])
    for f in r["frames"]:
        dp = np.array(f["demo_path"]); now = np.array(f["now"]); d = dp[-1] - dp[0]; lens.append(np.linalg.norm(d))
        u = lambda c: (np.array(o[OBJS[c]]) - now) / (np.linalg.norm(np.array(o[OBJS[c]]) - now) + 1e-9)
        tw.append(d @ u(di) - np.mean([d @ u(c) for c in range(3) if c != di]))
print(f"demo path in the window: length {np.mean(lens):.0f} mm; towards own object minus towards the others {np.mean(tw):.0f} mm "
      f"(share of frames > 0: {np.mean(np.array(tw) > 0):.2f})")
