"""Does the table layout alone give away which object is the target? (more_* episodes, CPU only)

If a simple rule or classifier predicts the demonstrated object from the three object positions (and the plate) well
above 1/3, the scene encodes the command and a policy can ignore the text. Leave-one-out over episodes.
Rules: nearest object to the robot base (0, 0); nearest to the plate (place point); farthest from the plate;
leftmost / rightmost (y); kNN (k=5) and logistic regression on the 6 object coordinates.
usage: venv/bin/python scripts/layout_leak.py
"""
import json

import numpy as np
import torch

ROOT = "/storage/fish_vla/lerobot/things_v2"
OBJS = ["fish", "pig", "corn"]


def main():
    rep = json.load(open(f"{ROOT}/build_report.json"))
    oxy = json.load(open("/storage/fish_vla/viz/object_xy.json"))["episodes"]
    X, y, P, names = [], [], [], []
    for r in rep:
        o = oxy.get(r["name"])
        if r["group"] == "fish2cam" or o is None or any(o["xy"][k] is None for k in OBJS):
            continue
        X.append(np.array([o["xy"][k] for k in OBJS])); y.append(OBJS.index(r["object"])); P.append(r["place_xyz_mm"][:2])
        names.append(r["episode"])
    X = np.array(X); y = np.array(y); P = np.array(P); n = len(y)
    res = {"n": int(n), "class_counts": np.bincount(y, minlength=3).tolist(), "majority": float(np.bincount(y).max() / n)}
    d0 = np.linalg.norm(X, axis=2); dp = np.linalg.norm(X - P[:, None], axis=2)
    res["nearest_base"] = float(np.mean(np.argmin(d0, 1) == y))
    res["farthest_base"] = float(np.mean(np.argmax(d0, 1) == y))
    res["nearest_plate"] = float(np.mean(np.argmin(dp, 1) == y))
    res["farthest_plate"] = float(np.mean(np.argmax(dp, 1) == y))
    res["min_y"] = float(np.mean(np.argmin(X[:, :, 1], 1) == y)); res["max_y"] = float(np.mean(np.argmax(X[:, :, 1], 1) == y))
    res["min_x"] = float(np.mean(np.argmin(X[:, :, 0], 1) == y)); res["max_x"] = float(np.mean(np.argmax(X[:, :, 0], 1) == y))
    F = X.reshape(n, -1); F = (F - F.mean(0)) / (F.std(0) + 1e-6)
    knn, lr, p_true = [], [], {}
    for i in range(n):
        m = np.arange(n) != i
        d = np.linalg.norm(F[m] - F[i], axis=1); nb = y[m][np.argsort(d)[:5]]
        knn.append(np.bincount(nb, minlength=3).argmax() == y[i])
        p_true[int(names[i])] = float(np.mean(nb == y[i]))  # LOO kNN-5 probability of the true object
        torch.manual_seed(0)
        W = torch.zeros(F.shape[1], 3, requires_grad=True); b = torch.zeros(3, requires_grad=True)
        opt = torch.optim.LBFGS([W, b], max_iter=200)
        Xt = torch.tensor(F[m], dtype=torch.float32); yt = torch.tensor(y[m])

        def closure():
            opt.zero_grad()
            loss = torch.nn.functional.cross_entropy(Xt @ W + b, yt) + 1e-2 * (W ** 2).sum()
            loss.backward(); return loss
        opt.step(closure)
        lr.append(int((torch.tensor(F[i:i + 1], dtype=torch.float32) @ W + b).argmax()) == y[i])
    res["knn5_loo"] = float(np.mean(knn)); res["logreg_loo"] = float(np.mean(lr))
    print(json.dumps({k: v for k, v in res.items() if k != "p_true_knn5_by_episode"}, indent=1))
    print("episodes with p_true <= 0.4 (layout ambiguous or misleading):", sum(v <= 0.4 for v in p_true.values()), "of", len(p_true))
    res["p_true_knn5_by_episode"] = p_true
    json.dump(res, open("/storage/fish_vla/viz/layout_leak.json", "w"), indent=1)


if __name__ == "__main__":
    main()
