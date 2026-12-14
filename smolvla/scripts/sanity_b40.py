import json, numpy as np
def L(r,f): return json.load(open(f"runs/{r}/{f}.json"))
a=L("core_wrist","core_val_t0"); b=L("core_wrist_b40","core_val_t0"); c=L("core_2cam","core_val_t0")
print("ckpt", a["ckpt"], b["ckpt"], "sees_ext", a["sees_ext"], b["sees_ext"], c["sees_ext"])
E=lambda d:{e["ep"]:e for e in d["B"]["episodes"]}
ea,eb,ec=E(a),E(b),E(c); eps=sorted(set(ea)&set(eb)&set(ec))
x=np.array([np.mean(ea[e]["err_policy"]) for e in eps]); y=np.array([np.mean(eb[e]["err_policy"]) for e in eps]); z=np.array([np.mean(ec[e]["err_policy"]) for e in eps])
print("corr wrist vs b40", np.corrcoef(x,y)[0,1].round(3), "max |diff|", np.abs(x-y).max().round(1), "identical", np.allclose(x,y))
print("corr b40 vs 2cam", np.corrcoef(y,z)[0,1].round(3))
rng=np.random.default_rng(0)
for g in sorted(set(eb[e]["group"] for e in eps)):
    for k in ("err_policy","angle_policy"):
        es=[e for e in eps if eb[e]["group"]==g and eb[e].get(k) and ec[e].get(k)]
        d=np.array([np.mean(ec[e][k])-np.mean(eb[e][k]) for e in es])
        bs=[d[rng.integers(len(d),size=len(d))].mean() for _ in range(5000)]
        print(f"  {g} {k}: 2cam-b40 {d.mean():+.1f} [{np.percentile(bs,2.5):+.1f},{np.percentile(bs,97.5):+.1f}] better {np.sum(d<0)}/{len(d)}  per-ep {np.round(d,1).tolist()}")
