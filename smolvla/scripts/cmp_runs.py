"""run from /storage/fish_vla: summary of A/B per run + paired bootstrap B differences.
usage: python scripts/cmp_runs.py runA,runB,... [pairs as base:other,...]"""
import json, numpy as np, os, sys
def L(r,f):
    p=f"runs/{r}/{f}.json"; return json.load(open(p)) if os.path.exists(p) else None
def boot(d):
    rng=np.random.default_rng(0); bs=[d[rng.integers(len(d),size=len(d))].mean() for _ in range(5000)]
    return np.percentile(bs,2.5), np.percentile(bs,97.5)
runs=sys.argv[1].split(","); pairs=[p.split(":") for p in sys.argv[2].split(",")] if len(sys.argv)>2 else []
f2=lambda x: f"[{x[0]:.2f},{x[1]:.2f}]"; f1=lambda x: f"[{x[0]:.1f},{x[1]:.1f}]"
for r in runs:
    t0=L(r,"core_val_t0"); rw=L(r,"core_val_t0_rw1"); s1=L(r,"core_val_t0_step1000"); tr=L(r,"core_train_A"); sh=L(r,"core_shifted")
    a=t0["A_decision"]; B=t0["B"]
    vl=[l for l in open(f"runs/{r}/val_log.txt") if "val_loss" in l][-1].strip()
    print(f"== {r}\n  {vl}")
    print(f"  A val: bal {a['balanced_acc']:.2f} {f2(a['balanced_acc_ci'])} cmd {a['cmd_spread_mm']:.1f} noise {a['noise_spread_mm']:.1f} reword(t3) {a['reword_spread_mm']:.1f} rw1 {rw['A_decision']['reword_spread_mm'] if rw else None:.1f} toward {a['toward_named_mm']:.1f} {f1(a['toward_named_ci'])}")
    if tr: print(f"  A train: bal {tr['A_decision']['balanced_acc']:.2f}  step1000 val: cmd {s1['A_decision']['cmd_spread_mm']:.1f} noise {s1['A_decision']['noise_spread_mm']:.1f}" if s1 else "")
    print(f"  B val: err {B['err_policy_mm']:.1f} {f1(B['err_policy_ci'])} heading {B['angle_policy_deg']:.1f} {f1(B['angle_policy_ci'])} hold {B['err_hold_mm']:.1f}")
    print(f"  B by_group {json.dumps({g:{k:round(v,1) if isinstance(v,float) else v for k,v in d.items()} for g,d in B['by_group'].items()})}")
    if sh: print(f"  shifted: err {sh['B']['err_policy_mm']:.1f} {f1(sh['B']['err_policy_ci'])} heading {sh['B']['angle_policy_deg']:.1f} hold {sh['B']['err_hold_mm']:.1f}")
for base,oth in pairs:
    for f in ["core_val_t0","core_shifted"]:
        a=L(base,f); b=L(oth,f)
        if not (a and b): continue
        ea={e["ep"]:e for e in a["B"]["episodes"]}; eb={e["ep"]:e for e in b["B"]["episodes"]}; eps=sorted(set(ea)&set(eb))
        for k,u in (("err_policy","mm"),("angle_policy","deg")):
            es=[e for e in eps if ea[e].get(k) and eb[e].get(k)]
            d=np.array([np.mean(eb[e][k])-np.mean(ea[e][k]) for e in es]); lo,hi=boot(d)
            print(f"PAIRED {f} {oth} - {base} {k}: {d.mean():+.1f} {u} [{lo:+.1f},{hi:+.1f}] better {np.sum(d<0)}/{len(d)}")
