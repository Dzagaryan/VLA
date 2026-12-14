"""run from /storage/fish_vla: venv/bin/python scripts/word_prior.py"""
# Does the object word move the plan towards where that object usually is in training (a location prior),
# or towards where it is in this scene? Projections of end(c) - end(demo obj) on unit vectors from the gripper.
import json, numpy as np
OBJS=["fish","pig","corn"]
rep={r["episode"]:r for r in json.load(open("lerobot/things_v2/build_report.json"))}
sp=json.load(open("lerobot/things_v2/splits.json"))
oxy=json.load(open("viz/object_xy.json"))["episodes"]
prior={o:np.mean([rep[e]["grasp_xyz_mm"][:2] for e in sp["train"] if rep[e]["group"]!="fish2cam" and rep[e]["object"]==o and rep[e].get("grasp_xyz_mm")],0) for o in OBJS}
print("train mean grasp xy", {o:prior[o].round(0).tolist() for o in OBJS})
def unit(v): return v/(np.linalg.norm(v)+1e-9)
rng=np.random.default_rng(0)
for run in ["core_wrist","core_2cam","core_2cam_bal"]:
  for fn in ["core_val_t0","core_train_A"]:
    A=json.load(open(f"runs/{run}/{fn}.json"))["A_decision"]["episodes"]
    per=[]
    for r in A:
        di=OBJS.index(r["obj"]); o=oxy[rep[r["ep"]]["name"]]["xy"]
        sc,pr,dist=[],[],[]
        for f in r["frames"]:
            now=np.array(f["now"]); E={k:np.array(v) for k,v in f["ends"].items()}
            for c in range(3):
                if c==di: continue
                d=E[f"{c}_0"]-E[f"{di}_0"]
                sc.append(d@unit(np.array(o[OBJS[c]])-now)); pr.append(d@unit(prior[OBJS[c]]-now))
                dist.append(np.linalg.norm(np.array(o[OBJS[c]])-prior[OBJS[c]]))
        per.append((np.mean(sc),np.mean(pr),np.mean(dist)))
    per=np.array(per)
    bs=[per[rng.integers(len(per),size=len(per))].mean(0) for _ in range(3000)]; lo,hi=np.percentile(bs,[2.5,97.5],0)
    print(f"{run:14s} {fn:13s} n={len(per)} towards object in scene {per[:,0].mean():5.1f} [{lo[0]:.1f},{hi[0]:.1f}]  towards train location of that object {per[:,1].mean():5.1f} [{lo[1]:.1f},{hi[1]:.1f}]  scene-vs-prior distance {per[:,2].mean():.0f} mm")
