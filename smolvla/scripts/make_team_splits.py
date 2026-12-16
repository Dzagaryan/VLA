"""Team-aligned splits: the session lists of the teammates' OpenVLA/TurboVLA experiments mapped onto our
LeRobot datasets, so that SmolVLA is trained and scored on exactly their train / val / test sessions.

Sources (copied read-only from nabo:~/vla/OpenVla, to /storage/fish_vla/team_splits/):
  data/fish-d405-100ms/sessions_by_split.json          -> "common"  (fish_anton_artem, wrist only)
  study-splits-<exp>/sessions_by_split.json             -> "<exp>"   (study_20261214 series)
Session prefixes: old -> fish_wrist_v1; paired -> things_v2 fish2cam; fish / pig / corn -> things_v2 more_*.
For every experiment this writes /storage/fish_vla/lerobot/team_<exp>/: symlinks to the source dataset
(data, meta, videos, frame_cache, reports) and its own splits.json with episode indices, plus the list of
sessions that our dataset does not contain (dropped at build time).
usage (inside amir_nas_gpu): venv/bin/python scripts/make_team_splits.py
"""
import json, os

L = "/storage/fish_vla/lerobot"
T = "/storage/fish_vla/team_splits"
GROUP = {"paired": "fish2cam", "fish": "more_fish", "pig": "more_pig", "corn": "more_corn"}
EXPS = {"common": ("fish_wrist_v1", f"{T}/data/fish-d405-100ms/sessions_by_split.json", "wrist"),
        "paired-both": ("things_v2", f"{T}/study-splits-paired-both/sessions_by_split.json", "both"),
        "paired-wrist": ("things_v2", f"{T}/study-splits-paired-wrist/sessions_by_split.json", "wrist"),
        "all-objects": ("things_v2", f"{T}/study-splits-all-objects/sessions_by_split.json", "both"),
        "holdout-fish": ("things_v2", f"{T}/study-splits-holdout-fish/sessions_by_split.json", "both"),
        "holdout-pig": ("things_v2", f"{T}/study-splits-holdout-pig/sessions_by_split.json", "both"),
        "holdout-corn": ("things_v2", f"{T}/study-splits-holdout-corn/sessions_by_split.json", "both")}


def index(src):
    if src == "fish_wrist_v1":
        sess = json.load(open(f"{L}/{src}/fish_build_report.json"))["split"]["sessions"]
        return {s: i for i, s in enumerate(sess)}, None
    rep = json.load(open(f"{L}/{src}/build_report.json"))
    return {r["name"]: r["episode"] for r in rep}, json.load(open(f"{L}/{src}/splits.json"))


def key(src, s):
    if src == "fish_wrist_v1":
        return s.split("/")[-1]
    g, name = s.split("/")
    return f"{GROUP[g]}__{name}"


def main():
    summary = {}
    for exp, (src, f, cams) in EXPS.items():
        idx, base = index(src)
        lists = json.load(open(f))
        out = {}; missing = {}
        for part, sessions in lists.items():
            ks = [key(src, s) for s in sessions]
            out[part] = sorted(idx[k] for k in ks if k in idx)
            missing[part] = [k for k in ks if k not in idx]
        if base:  # keep the things_v2 extras used by train/eval code (templates, groups)
            for k in ("templates", "groups"):
                out[k] = base[k]
        out["cameras"] = cams; out["source"] = src; out["missing_sessions"] = missing
        root = f"{L}/team_{exp}"
        os.makedirs(root, exist_ok=True)
        for item in os.listdir(f"{L}/{src}"):
            if item == "splits.json":
                continue
            dst = f"{root}/{item}"
            if not os.path.lexists(dst):
                os.symlink(f"{L}/{src}/{item}", dst)
        json.dump(out, open(f"{root}/splits.json", "w"), indent=1)
        summary[exp] = {p: len(v) for p, v in out.items() if isinstance(v, list)} | \
                       {"missing": {p: len(v) for p, v in missing.items() if v}}
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
