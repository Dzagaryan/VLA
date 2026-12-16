"""Does SmolVLA listen to the object word? Same frames and labels as the teammates' OpenVLA test
(nabo:~/vla/OpenVla/study_20261214/prompts/grounding, copied to /storage/fish_vla/team_grounding).

For every frame of their <exp>.jsonl (real observation at time t_ns of a three-object session) SmolVLA predicts
a plan three times, with the commands fish / pig / corn (our training wording, template 0) and the same start
noise. Compared with their label (joint change over 100 ms, rad) as in their test:
  error with the right word vs mean error with the two wrong words (mrad), share of frames where the right word
  gives the closest prediction (chance 1/3), share of frames where all three predictions are identical,
  mean pairwise distance between the three predictions (mrad); split into frames from training episodes and
  held-out (val / test) episodes of the model's split.
Frames map to our things_v2 ticks: tick = round((t_ns - t0) * 30 / 1e9), t0 = first tick of the episode
(build_v2.py: max of the first wrist, external and motion times).
usage (inside amir_nas_gpu): DATASET_ROOT=lerobot/team_all-objects venv/bin/python scripts/smol_grounding.py \
   --ckpt runs/team_all-objects/checkpoints/<step>/pretrained_model --frames all-objects --out runs/team_all-objects/grounding.json
"""
import argparse, json, os, sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "2")))
import frame_cache

frame_cache.patch()
ROOT = os.environ["DATASET_ROOT"]
G = "/storage/fish_vla/team_grounding"
GROUP = {"fish": "more_fish", "pig": "more_pig", "corn": "more_corn"}
OBJS = ["fish", "pig", "corn"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--frames", required=True, help="their jsonl name without extension, e.g. all-objects")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from policy_io import load_policy

    policy, pre, post = load_policy(a.ckpt)
    H, D = policy.config.chunk_size, policy.config.max_action_dim
    sp = json.load(open(f"{ROOT}/splits.json")); tmpl = sp["templates"][0]
    part_of = {e: p for p in ("train", "val", "test") for e in sp.get(p, [])}
    rep = {r["name"]: r for r in json.load(open(f"{ROOT}/build_report.json"))}
    lab = {}
    for rec in json.load(open(f"{G}/index.json")):
        for r in rec["rows"]:
            lab[(r["session"], r["t_ns"])] = (r["action"], r["object"])
    frames = [json.loads(l) for l in open(f"{G}/{a.frames}.jsonl")]
    ds = LeRobotDataset("local/" + os.path.basename(ROOT), root=ROOT, video_backend="pyav",
                        delta_timestamps={"action": [k / 30 for k in range(H)]})
    start = {e: int(ds.meta.episodes[e]["dataset_from_index"]) for e in range(ds.meta.total_episodes)}
    t0c = {}
    rows = []
    for k, f in enumerate(frames):
        g, sess = f["session"].split("/")
        name = f"{GROUP[g]}__{sess}"
        if name not in rep:
            continue
        r = rep[name]; e = r["episode"]
        if name not in t0c:
            z = np.load(f"/storage/fish_vla/extracted_v2/{name}.npz")
            t0c[name] = max(int(z["wrist_t_ns"][0]), int(z["ext_t_ns"][0]), int(z["motion_t_ns"][0]))
        tick = int(round((f["t_ns"] - t0c[name]) * 30 / 1e9))
        if not 0 <= tick < r["frames"]:
            continue
        it = ds[start[e] + tick]
        gen = torch.Generator().manual_seed(a.seed * 7919 + k)
        noise = torch.randn(1, H, D, generator=gen)
        st = it["observation.state"].numpy().astype(np.float64)
        pred = {}
        for o in OBJS:
            b = {kk: (v.unsqueeze(0) if torch.is_tensor(v) else [v]) for kk, v in it.items()}
            b["task"] = [tmpl.format(o)]
            obs = {kk: v for kk, v in b.items() if kk not in ("action", "action_is_pad")}
            policy.reset()
            with torch.no_grad():
                p = policy.predict_action_chunk(pre(obs), noise=noise.to("cuda"))
                p = post(p, b["observation.state"]).float().cpu().numpy()[0, :H, :7].astype(np.float64)
            pred[o] = np.radians(p[2, :6] - st[:6]).tolist()  # change over 100 ms (index 2 = t + 3/30 s), rad
        act, obj = lab[(f["session"], f["t_ns"])]
        my = np.radians(it["action"][2, :6].numpy().astype(np.float64) - st[:6])  # our label at this tick (sanity check of the time mapping)
        rows.append({"session": f["session"], "t_ns": f["t_ns"], "episode": e, "tick": tick,
                     "part": part_of.get(e, "other"), "their_part": f["part"], "object": obj, "label": act[:6], "our_label": my.tolist(), "pred": pred})

    def summ(rs, n_boot=5000):
        """Ties count as chance (Fable review): a frame scores 1/k if the right word is among k equally close words.
        95% interval: bootstrap over sessions."""
        if not rs:
            return None
        per = []
        for r in rs:
            L = np.array(r["label"]); P = {o: np.array(r["pred"][o]) for o in OBJS}
            err = {o: float(np.abs(P[o] - L).mean()) for o in OBJS}
            best = min(err.values()); tied = [o for o in OBJS if err[o] - best < 1e-7]
            d = [np.abs(P[x] - P[y]).mean() for x, y in (("fish", "pig"), ("fish", "corn"), ("pig", "corn"))]
            per.append({"s": r["session"], "er": err[r["object"]], "ew": float(np.mean([err[o] for o in OBJS if o != r["object"]])),
                        "hit": (1 / len(tied)) if r["object"] in tied else 0.0, "same": float(max(d) < 1e-7), "spread": float(np.mean(d))})
        m = lambda k, xs: float(np.mean([x[k] for x in xs]))
        sess = sorted({x["s"] for x in per}); by = {s_: [x for x in per if x["s"] == s_] for s_ in sess}
        rng = np.random.default_rng(42); bh, bd = [], []
        for _ in range(n_boot):
            xs = [x for s_ in rng.choice(sess, len(sess)) for x in by[s_]]
            bh.append(m("hit", xs)); bd.append(m("ew", xs) - m("er", xs))
        return {"frames": len(per), "sessions": len(sess), "right_word_mrad": 1000 * m("er", per), "wrong_word_mrad": 1000 * m("ew", per),
                "wrong_minus_right_mrad_ci95": [1000 * float(np.percentile(bd, 2.5)), 1000 * float(np.percentile(bd, 97.5))],
                "right_word_closest_tie_aware": m("hit", per), "closest_ci95": [float(np.percentile(bh, 2.5)), float(np.percentile(bh, 97.5))],
                "identical_share": m("same", per), "spread_mrad": 1000 * m("spread", per)}

    res = {"ckpt": a.ckpt, "frames_file": a.frames, "n_their_frames": len(frames), "n_used": len(rows),
           "heldout": summ([r for r in rows if r["their_part"] != "train"]),
           "train": summ([r for r in rows if r["their_part"] == "train"]),
           "label_check_mrad": 1000 * float(np.mean([np.abs(np.array(r["label"]) - np.array(r["our_label"])).mean() for r in rows])) if rows else None,
           "label_scale_mrad": 1000 * float(np.mean([np.abs(np.array(r["label"])).mean() for r in rows])) if rows else None,
           "rows": rows}
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("n_their_frames", "n_used", "heldout", "train", "label_check_mrad", "label_scale_mrad")}, indent=1))


if __name__ == "__main__":
    main()
