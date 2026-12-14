"""Learned forward kinematics: joints (deg) -> gripper position (mm), fitted on motion.csv pairs.
The exact Piper kinematic parameters are not at hand; the robot logs both joints and the end-effector pose at
~200 Hz, so a small MLP fitted on train sessions and checked on val/test sessions is enough for cm-level checks.
Writes /storage/fish_vla/fk_mlp.pt. usage: venv/bin/python scripts/fk_fit.py"""
import glob, json, os

import numpy as np
import torch

torch.set_num_threads(2)
EXT = "/storage/fish_vla/extracted"; ROOT = "/storage/fish_vla/lerobot/fish_wrist_v1"
J = [f"j{i}_mdeg" for i in range(1, 7)]; P = ["x_um", "y_um", "z_um"]


def load(sessions):
    X, Y = [], []
    for s in sessions:
        z = np.load(f"{EXT}/{s}.npz"); cols = list(z["motion_cols"]); m = z["motion"]
        X.append(m[:, [cols.index(c) for c in J]] / 1000.0); Y.append(m[:, [cols.index(c) for c in P]] / 1000.0)
    return torch.tensor(np.concatenate(X), dtype=torch.float32), torch.tensor(np.concatenate(Y), dtype=torch.float32)


def main():
    rep = json.load(open(f"{ROOT}/fish_build_report.json")); sp = json.load(open(f"{ROOT}/splits.json"))
    sess = rep["split"]["sessions"]
    Xtr, Ytr = load([sess[i] for i in sp["train"]]); Xva, Yva = load([sess[i] for i in sp["val"] + sp["test"]])
    xm, xs = Xtr.mean(0), Xtr.std(0); ym, ys = Ytr.mean(0), Ytr.std(0)
    net = torch.nn.Sequential(torch.nn.Linear(12, 256), torch.nn.SiLU(), torch.nn.Linear(256, 256), torch.nn.SiLU(),
                              torch.nn.Linear(256, 256), torch.nn.SiLU(), torch.nn.Linear(256, 3)).cuda()

    def feats(x):  # sin/cos of joint angles: FK is a function of these
        r = torch.deg2rad(x)
        return torch.cat([torch.sin(r), torch.cos(r)], -1)

    opt = torch.optim.Adam(net.parameters(), 1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 6000)
    Xtr_c, Ytr_c = feats(Xtr).cuda(), ((Ytr - ym) / ys).cuda()
    for it in range(6000):
        idx = torch.randint(0, len(Xtr_c), (4096,), device="cuda")
        loss = torch.nn.functional.mse_loss(net(Xtr_c[idx]), Ytr_c[idx])
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    with torch.no_grad():
        pred = net(feats(Xva).cuda()).cpu() * ys + ym
    err = (pred - Yva).norm(dim=1)
    print(f"held-out sessions: position error mean {err.mean():.2f} mm, 95% {err.quantile(0.95):.2f} mm, max {err.max():.2f} mm")
    torch.save({"state_dict": net.state_dict(), "ym": ym, "ys": ys}, "/storage/fish_vla/fk_mlp.pt")


if __name__ == "__main__":
    main()
