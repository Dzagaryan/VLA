"""Report figures from finished runs. Reads runs/*/checkpoints/*/eval_val.json and the analysis logs/json.
Writes PNGs to /storage/fish_vla/viz/. usage: venv/bin/python scripts/make_figures.py"""
import glob, json, os, re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

R = "/storage/fish_vla/runs"; OUT = "/storage/fish_vla/viz"
os.makedirs(OUT, exist_ok=True)
LABEL = {"smolvla_v3": "expert-only", "smolvla_v4_reg": "expert-only + regularisation",
         "smolvla_norobotpt": "no robot pretraining", "smolvla_lora_vlm": "LoRA VLM + expert",
         "smolvla_lora_expert": "LoRA expert only", "smolvla_full": "full"}


def runs_with_val():
    out = {}
    for run in LABEL:
        files = sorted(glob.glob(f"{R}/{run}/checkpoints/[0-9]*/eval_val.json"))
        if files:
            out[run] = [(int(f.split("/")[-2]), json.load(open(f))) for f in files]
    return out


def best(evals):
    return min(evals, key=lambda x: x[1]["policy"]["joints_deg@50"])


def fig_val_curves(runs):
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for run, ev in runs.items():
        steps = [s for s, _ in ev]
        ax[0].plot(steps, [e["policy"]["joints_deg@10"] for _, e in ev], marker="o", label=LABEL[run])
        ax[1].plot(steps, [e["policy"]["joints_deg@50"] for _, e in ev], marker="o", label=LABEL[run])
        ax[2].plot(steps, [e["val_loss"] for _, e in ev], marker="o", label=LABEL[run])
    hold = next(iter(runs.values()))[0][1]["hold_baseline"]
    ax[0].axhline(hold["joints_deg@10"], color="gray", ls="--", label="hold still")
    ax[1].axhline(hold["joints_deg@50"], color="gray", ls="--", label="hold still")
    for a, t in zip(ax, ["plan error, first 10 steps (deg)", "plan error, first 50 steps (deg)", "val flow-matching loss"]):
        a.set_title(t); a.set_xlabel("training step"); a.grid(alpha=0.3)
    ax[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_val_curves.png", dpi=110); plt.close(fig)


def fig_horizon(runs):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    k = np.arange(1, 51) / 30
    for run, ev in runs.items():
        s, e = best(ev); m = np.array(e["mae_per_step"])
        ax[0].plot(k, m[:, :6].mean(1), label=f"{LABEL[run]} (step {s})")
        ax[1].plot(k, m[:, 6], label=f"{LABEL[run]} (step {s})")
    h = np.array(next(iter(runs.values()))[0][1]["hold_per_step"])
    ax[0].plot(k, h[:, :6].mean(1), "k--", label="hold still"); ax[1].plot(k, h[:, 6], "k--", label="hold still")
    ax[0].set_title("joint error vs how far ahead (deg)"); ax[1].set_title("gripper error vs how far ahead (mm)")
    for a in ax:
        a.set_xlabel("seconds ahead in the plan"); a.grid(alpha=0.3)
    ax[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_horizon.png", dpi=110); plt.close(fig)


def parse_log(path):
    res = {}
    if not os.path.exists(path):
        return res
    for line in open(path):
        m = re.match(r"^(\S+) (\{.*\})$", line.strip())
        if m:
            res[m.group(1)] = eval(m.group(2), {"__builtins__": {}}, {"None": None})
    return res


def fig_ablation():
    res = parse_log(f"{R}/smolvla_v3/analysis_ablate.log")
    if not res:
        return
    names = [n for n in res if n != "mean_state"]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4))
    ax[0].barh(names, [res[n]["joints_deg@50"] for n in names], color=["tab:green"] + ["tab:blue"] * (len(names) - 1))
    ax[1].barh(names, [res[n]["gripper_mm@50"] for n in names], color=["tab:green"] + ["tab:blue"] * (len(names) - 1))
    ax[0].set_title("joint plan error, first 50 steps (deg)"); ax[1].set_title("gripper plan error, first 50 steps (mm)")
    for a in ax:
        a.invert_yaxis(); a.grid(alpha=0.3, axis="x")
    fig.text(0.01, 0.01, f"not shown: state replaced by the dataset mean -> {res['mean_state']['joints_deg@50']:.1f} deg", fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(f"{OUT}/fig_ablation.png", dpi=110); plt.close(fig)


def fig_replan():
    res = parse_log(f"{R}/smolvla_v3/analysis_replan.log")
    res.update(parse_log(f"{R}/smolvla_v3/analysis_replan_ens.log"))
    if not res:
        return
    order = [m for m in ["teacher", "1", "5", "10", "25", "50", "ens"] if m in res]
    lab = {"teacher": "true state\n(reference)", "ens": "every step,\naveraged plans"}
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].bar([lab.get(m, f"execute {m}") for m in order], [res[m]["traj_joints_deg"] for m in order])
    ax[1].bar([lab.get(m, f"execute {m}") for m in order], [res[m]["grasp_time_err_s"] or 0 for m in order])
    ax[0].set_title("pseudo closed loop: trajectory error (deg)"); ax[1].set_title("grasp timing error (s)")
    for a in ax:
        a.tick_params(axis="x", labelsize=8); a.grid(alpha=0.3, axis="y")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_replan.png", dpi=110); plt.close(fig)


if __name__ == "__main__":
    runs = runs_with_val()
    fig_val_curves(runs); fig_horizon(runs); fig_ablation(); fig_replan()
    print("saved", sorted(glob.glob(f"{OUT}/fig_*.png")))
