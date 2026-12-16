"""Same word-test summary as smol_grounding.py (ties as chance, session bootstrap) for the teammates' saved OpenVLA
predictions (team_grounding/<exp>.jsonl, labels from index.json). CPU only.
usage: venv/bin/python scripts/openvla_grounding_summary.py > runs/openvla_grounding_summary.json"""
import glob, json, os
import numpy as np
G = "/storage/fish_vla/team_grounding"; OBJS = ["fish", "pig", "corn"]
lab = {(r["session"], r["t_ns"]): (r["action"], r["object"]) for rec in json.load(open(f"{G}/index.json")) for r in rec["rows"]}
def summ(rows, n_boot=5000):
    per = []
    for r in rows:
        L = np.array(lab[(r["session"], r["t_ns"])][0][:6]); obj = lab[(r["session"], r["t_ns"])][1]
        P = {o: np.array(r["pred"][o][:6]) for o in OBJS}; err = {o: float(np.abs(P[o] - L).mean()) for o in OBJS}
        best = min(err.values()); tied = [o for o in OBJS if err[o] - best < 1e-7]
        d = [np.abs(P[x] - P[y]).mean() for x, y in (("fish", "pig"), ("fish", "corn"), ("pig", "corn"))]
        per.append({"s": r["session"], "er": err[obj], "ew": float(np.mean([err[o] for o in OBJS if o != obj])),
                    "hit": (1 / len(tied)) if obj in tied else 0.0, "same": float(max(d) < 1e-7), "spread": float(np.mean(d))})
    m = lambda k, xs: float(np.mean([x[k] for x in xs]))
    sess = sorted({x["s"] for x in per}); by = {s: [x for x in per if x["s"] == s] for s in sess}
    rng = np.random.default_rng(42); bh, bd = [], []
    for _ in range(n_boot):
        xs = [x for s in rng.choice(sess, len(sess)) for x in by[s]]
        bh.append(m("hit", xs)); bd.append(m("ew", xs) - m("er", xs))
    return {"frames": len(per), "sessions": len(sess), "right_word_mrad": 1000 * m("er", per), "wrong_word_mrad": 1000 * m("ew", per),
            "wrong_minus_right_mrad_ci95": [1000 * float(np.percentile(bd, 2.5)), 1000 * float(np.percentile(bd, 97.5))],
            "right_word_closest_tie_aware": m("hit", per), "closest_ci95": [float(np.percentile(bh, 2.5)), float(np.percentile(bh, 97.5))],
            "identical_share": m("same", per), "spread_mrad": 1000 * m("spread", per)}
out = {}
for f in sorted(glob.glob(f"{G}/*.jsonl")):
    rows = [json.loads(l) for l in open(f)]; k = os.path.basename(f)[:-6]
    out[k] = {"heldout": summ([r for r in rows if r["part"] != "train"]),
              "train": summ([r for r in rows if r["part"] == "train"]) if any(r["part"] == "train" for r in rows) else None}
print(json.dumps(out, indent=1))
