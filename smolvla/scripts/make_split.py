"""Fixed 79/10/10 episode split for fish_wrist_v1. val = the 10 episodes held out by build_lerobot.py;
test = 10 more random episodes (seed 1) from the rest. Writes lerobot/fish_wrist_v1/splits.json."""
import json, numpy as np
root = "/storage/fish_vla/lerobot/fish_wrist_v1"
rep = json.load(open(f"{root}/fish_build_report.json"))
n = len(rep["episodes"]); val = rep["split"]["val"]
rest = [i for i in range(n) if i not in val]
test = sorted(np.random.default_rng(1).choice(rest, 10, replace=False).tolist())
train = [i for i in rest if i not in test]
sess = rep["split"]["sessions"]
out = {"train": train, "val": val, "test": test,
       "val_sessions": [sess[i] for i in val], "test_sessions": [sess[i] for i in test]}
json.dump(out, open(f"{root}/splits.json", "w"), indent=1)
print(len(train), len(val), len(test)); print("val", val); print("test", test)
