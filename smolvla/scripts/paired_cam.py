"""run from /storage/fish_vla: venv/bin/python scripts/paired_cam.py"""
import json, numpy as np
def L(r,f): return json.load(open(f"runs/{r}/{f}.json"))
for f in ["core_val_t0","core_shifted"]:
    a=L("core_wrist",f)["B"]; b=L("core_2cam",f)["B"]
    print("==",f, "by_group wrist", json.dumps(a["by_group"]), "\n   by_group 2cam", json.dumps(b["by_group"]))
    ea={r["ep"]:r for r in a["episodes"]}; eb={r["ep"]:r for r in b["episodes"]}
    eps=sorted(set(ea)&set(eb)); print(" keys", list(ea[eps[0]].keys()))
    for k in ["err_policy","angle_policy","angle_nearest_plate"]:
        pass
        es=[e for e in eps if eb[e].get(k) and ea[e].get(k)]; d=np.array([np.mean(eb[e][k])-np.mean(ea[e][k]) for e in es])
        rng=np.random.default_rng(0); bs=[d[rng.integers(len(d),size=len(d))].mean() for _ in range(5000)]
        print(f"  {k}: 2cam-wrist mean {d.mean():.1f} CI [{np.percentile(bs,2.5):.1f},{np.percentile(bs,97.5):.1f}]  2cam better in {np.sum(d<0)}/{len(d)}")
    for name,E in [("wrist",ea),("2cam",eb)]:
        os_=[x for e in eps for x in E[e]["open_step"]]
        print(f"  {name} open_step==0 share {np.mean(np.array(os_)==0):.2f}, median {np.median(os_)}, n {len(os_)}; groups:",
              {g:round(float(np.mean([np.mean(np.array(E[e]['open_step'])==0) for e in eps if E[e]['group']==g])),2) for g in set(E[e]['group'] for e in eps)})

# caption for fig_core_heading.png: paired difference core_2cam - core_wrist_b40 (same batch 40 x 8000 steps) on the same val episodes
a = L("core_wrist_b40", "core_val_t0")["B"]; b = L("core_2cam", "core_val_t0")["B"]
ea = {r["ep"]: r for r in a["episodes"]}; eb = {r["ep"]: r for r in b["episodes"]}; eps = sorted(set(ea) & set(eb))
cap = []
for k, unit, name in (("angle_policy", "deg", "heading"), ("err_policy", "mm", "place error")):
    es = [e for e in eps if ea[e].get(k) and eb[e].get(k)]
    d = np.array([np.mean(eb[e][k]) - np.mean(ea[e][k]) for e in es])
    rng = np.random.default_rng(0); bs = [d[rng.integers(len(d), size=len(d))].mean() for _ in range(5000)]
    cap.append(f"{name}: {d.mean():+.1f} {unit} [{np.percentile(bs, 2.5):+.1f}, {np.percentile(bs, 97.5):+.1f}], better in {np.sum(d < 0)}/{len(d)}")
json.dump({"caption": "paired, wrist + external minus wrist\n(same episodes, both batch 40 x 8000 steps):\n" + "\n".join(cap)}, open("viz/paired_cam.json", "w"))
print(cap)
