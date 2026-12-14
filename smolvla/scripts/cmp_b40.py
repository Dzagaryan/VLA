"""run from /storage/fish_vla: paired core_2cam - core_wrist_b40 and summary of A/B/C per run"""
import json, numpy as np, os
def L(r,f):
    p=f"runs/{r}/{f}.json"; return json.load(open(p)) if os.path.exists(p) else None
def boot(d):
    rng=np.random.default_rng(0); bs=[d[rng.integers(len(d),size=len(d))].mean() for _ in range(5000)]
    return np.percentile(bs,2.5), np.percentile(bs,97.5)
for r in ["core_wrist","core_wrist_b40","core_2cam","core_2cam_bal"]:
    t0=L(r,"core_val_t0"); A=t0["A"]; B=t0["B"]
    keys=[k for k in A if "decision" in k.lower()] or list(A)[:3]
    da=A.get("A_decision", A.get("decision", {}))
    print("==",r, "A keys", list(A.keys())[:12])
    print("   B keys", [k for k in B if k!="episodes"][:20])
    break
