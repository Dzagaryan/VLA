"""run from /storage/fish_vla: venv/bin/python scripts/word_offset.py"""
# Is the effect of each object word a fixed displacement in the robot frame (same in every scene)?
import json, numpy as np
OBJS=["fish","pig","corn"]
for run in ["core_wrist","core_2cam","core_2cam_bal"]:
  for fn in ["core_val_t0","core_train_A"]:
    A=json.load(open(f"runs/{run}/{fn}.json"))["A_decision"]["episodes"]
    off={c:[] for c in range(3)}
    for r in A:
        for f in r["frames"]:
            E=np.array([f["ends"][f"{c}_0"] for c in range(3)]); m=E.mean(0)
            for c in range(3): off[c].append(E[c]-m)
    tot=sum(np.sum(np.linalg.norm(np.array(off[c]),axis=1)**2) for c in range(3))
    expl=sum(len(off[c])*np.linalg.norm(np.mean(off[c],0))**2 for c in range(3))
    print(f"{run:14s} {fn:13s} mean offset per word (mm):", {OBJS[c]:np.mean(off[c],0).round(0).tolist() for c in range(3)},
          f" share of command variance that is a fixed per-word offset: {expl/tot:.2f}")
