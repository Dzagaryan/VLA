"""Reproduce the overfitting analysis from the local study export or on the training host."""
import csv
import re
from pathlib import Path

import numpy as np

from effects import (RESULTS, csv_rows, greedy, names, read_index, split_dir, test_bad,
                     token_scores)
from verify import run


def save(path, records):
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)


def compare(path, records):
    saved = csv_rows(path)
    assert len(records) == len(saved)
    for row, old in zip(records, saved):
        assert row.keys() == old.keys()
        for key, value in row.items():
            if value is None:
                assert old[key] == ""
            elif isinstance(value, str):
                assert value == old[key]
            else:
                np.testing.assert_allclose(value, float(old[key]), rtol=1e-8, atol=1e-10)


def coverage(samples):
    # Count rejected images, not orphan CSV rows, so each image is counted once.
    log = (RESULTS / "study/prepare-paired.log").read_text(encoding="utf-8")
    sections = re.split(r"\[\d+/99\] Reading .*/", log)[1:]
    sessions = {}
    for part, rows in samples.items():
        for row in rows:
            sid = row["session"].split("/")[-1]
            split, times = sessions.setdefault(sid, (part, []))
            assert part == split
            times.append(row["t_ns"])
    assert len(sections) == len(sessions) == 99
    result = []
    for section in sections:
        sid = section.splitlines()[0]
        split, times = sessions.pop(sid)
        line = next(s for s in section.splitlines() if "d405 matched" in s)
        matched, frames = map(int, re.search(r"matched (\d+)/(\d+)", line).groups())
        ambiguous, missing = (sum(map(int, re.findall(k + r": (\d+)", line)))
                              for k in ("ambiguous frame number", "frame number absent from CSV"))
        unpaired = int(re.search(r"skipped (\d+) unpaired", section)[1])
        used, outside = map(int, re.search(r"(\d+) samples, (\d+) outside", section).groups())
        assert frames == matched + ambiguous + missing
        assert matched == used + unpaired + outside and used == len(times)
        gaps = np.diff(times) / 1e6
        assert gaps.min() > 0
        result.append(dict(session=sid, split=split, frames=frames, ambiguous=ambiguous,
                           missing=missing, unpaired=unpaired, telemetry=outside, used=used,
                           overlap=int((gaps < 100).sum()), longest_gap_ms=gaps.max()))
    assert not sessions
    save("coverage.csv", result)
    print("D405", {k:sum(r[k] for r in result) for k in list(result[0])[2:-1]})
    train = [r for r in result if r["split"] == "train"]
    counts = sorted([r["used"] for r in train], reverse=True)
    print("Train top10, overlap, median longest gap (ms)", sum(counts[:10])/sum(counts),
          sum(r["overlap"] for r in train)/(sum(counts)-len(train)),
          np.median([r["longest_gap_ms"] for r in train]))


def token_audit():
    # Confirm the unusual gripper prediction on the full long test recording.
    path = RESULTS / 'predictions/both-2.jsonl'
    if not path.exists():
        path = RESULTS.parent / 'camera20/predictions/both-2.jsonl'
    flagged = [r for r in read_index(path) if r['session']==test_bad]
    assert len(flagged)==254 and all(round(r['pred'][6])==-429 for r in flagged)
    assert all(51310<=r['target'][6]<=51660 for r in flagged)
    raw = sorted(int(r['grip_span']) for r in csv_rows('raw_grip.csv'))
    assert len(raw)==99 and raw[:3]==[0,350,33670]
    exclusions = re.findall(r"EXCLUDED (\d+) at update (\d+)", Path("masked.log").read_text(encoding="utf-8"))
    assert [sum(int(n) for n, step in exclusions if (int(step)-1)//263 == i) for i in range(3)] == [211]*3
    rows = []
    for name in names:
        metrics = csv_rows(RESULTS / name / "metrics.csv")
        for split, field in [("train","eval_train_loss"), ("val","eval_loss"), ("test","eval_test_loss")]:
            for epoch in range(1,4):
                with np.load(f"scores/{name}-{epoch}-{split}.npz") as f:
                    x = f["values"].astype(float)
                    sessions = f["sessions"]
                loss, = [float(r[field]) for r in metrics if r[field] and int(r["step"]) == 263*epoch]
                ce = x[:,:,3]
                np.testing.assert_allclose(loss, ce.mean(), atol=1e-5)
                wrong = (x[:,:,0] != x[:,:,1]) & (x[:,:,2] > .9)
                per_episode = np.array([ce[sessions==sid].mean() for sid in sorted(set(sessions))])
                if epoch == 1:
                    initial = per_episode
                rows.append(dict(model=name, split=split, epoch=epoch, ce=ce.mean(),
                                 episodes=len(initial), worse_vs_first=int((per_episode>initial).sum()),
                                 joint_ce=ce[:,:6].mean(), grip_ce=ce[:,6].mean(), eos_ce=ce[:,7].mean(),
                                 joint_confident_wrong_pct=100*wrong[:,:6].mean(),
                                 grip_confident_wrong_pct=100*wrong[:,6].mean(),
                                 confident_wrong_ce_contribution=(ce*wrong).mean()))
    save("ce_breakdown.csv", rows)
    for split in ("val","test"):
        start, _, end = [r for r in rows if r["model"]==names[0] and r["split"]==split]
        print(split, "episodes with higher CE", end["worse_vs_first"], "grip fraction of CE increase",
              (end["grip_ce"]-start["grip_ce"])/(8*(end["ce"]-start["ce"])))


def contrasts(samples, episodes):
    baseline = np.median([r["action"] for r in samples["train"]], axis=0)
    lookup = {(r["model"],r["epoch"],r["session"]):[r["joint_mrad"],r["grip_raw"]] for r in episodes}
    out = []
    for part in ("val","test","pooled","pooled_other"):
        rows = [r for k in ("val","test") if part==k or part.startswith("pooled") for r in samples[k]
                if part!="pooled_other" or r["session"]!=test_bad]
        s = np.array([r["session"] for r in rows])
        sessions = sorted(set(s))
        sizes = np.array([(s==sid).sum() for sid in sessions])
        err = np.abs(np.array([r["action"] for r in rows])-baseline)
        median = np.array([[err[s==sid,:6].mean()*1000,err[s==sid,6].mean()] for sid in sessions])
        # Matched episodes are the sampling units, even for long recordings.
        index = np.random.default_rng(42).integers(len(sessions),size=(30000,len(sessions)))
        def values(name,e):
            return np.array([lookup[name,e,sid] for sid in sessions])
        for epoch in (1,2,3):
            base = values(names[0],epoch)
            for label, other in [("train_median",median),("wrist",values("study-paired-wrist",epoch)),
                                 ("lr5e5",values(names[1],epoch)),("masked",values(names[2],epoch)),
                                 ("epoch1",values(names[0],1)),("epoch2",values(names[0],2))]:
                for j,metric in enumerate(["joint_mrad","grip_raw"]):
                    delta = other[:,j]-base[:,j]
                    lo,hi = np.quantile(delta[index].mean(axis=1),[.025,.975])
                    out.append(dict(split=part, epoch=epoch, reference=label, metric=metric,
                                    n=len(sessions), reference_mean=other[:,j].mean(), both_mean=base[:,j].mean(),
                                    reference_per_frame=np.average(other[:,j],weights=sizes),
                                    both_per_frame=np.average(base[:,j],weights=sizes),
                                    reduction=delta.mean(), ci95_low=lo, ci95_high=hi, wins=int((delta>0).sum())))
    save("contrasts.csv",out)


if __name__ == "__main__":
    run()
    samples = {k:list(read_index(split_dir("paired-both") / (k+".jsonl"))) for k in ("train","val","test")}
    compare("tokens.csv",[r for name in names for e in range(1,4) for r in token_scores(name,e)])
    actions, episodes = [], []
    for name in [*names,"study-paired-wrist"]:
        for epoch in range(1,4):
            scores, groups = greedy(name,epoch)
            actions.extend(scores)
            episodes.extend(groups)
    compare("actions.csv",actions)
    compare("episode_mae.csv",episodes)
    coverage(samples)
    token_audit()
    contrasts(samples,episodes)
    print("AUDIT_COMPLETE: 27 token arrays, 12468 predictions, 240 episode scores, 99 recordings.")
