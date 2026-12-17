"""Prepare, train and compare the fish and multi-object OpenVLA experiments."""
import argparse
import csv
import json
import math
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from result_paths import PROJECT, RESULTS


RAW = Path("/home/a-shangin/vla/data_vla")
SCRIPTS = Path(__file__).resolve().parent
PLATES = "pick up the fish from its plate and place it on the plate marked with a cross"
OBJECTS = ("fish", "pig", "corn")
SOURCES = {"old": "fish_anton_artem", "paired": "fish_2_cam/fish_2_cam",
           **{obj: f"fish_2_cam_more_things/{sub}" for obj, sub in zip(OBJECTS, ("fish", "hru", "kukuruz"))}}
# Sources for train/validation, sources for the main test, and input format.
EXPERIMENTS = {
    "old-wrist": (["old"], ["old"], "single"),
    "paired-both": (["paired"], ["paired"], "both"),
    "paired-wrist": (["paired"], ["paired"], "masked"),
    **{f"holdout-{obj}": ([s for s in OBJECTS if s != obj], [obj], "both") for obj in OBJECTS},
    "all-objects": (list(OBJECTS), list(OBJECTS), "both"),
}
EPOCHS = 3


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def log_command(args, log):
    log.parent.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-u", *map(str, args)]
    with log.open("a", encoding="utf-8") as stream:
        print(" ".join(command), file=stream, flush=True)
        with subprocess.Popen(command, cwd=PROJECT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, errors="replace") as process:
            for line in process.stdout:
                print(line, end="", flush=True)
                stream.write(line)
                stream.flush()
            if process.wait():
                raise SystemExit(f"Command failed ({process.returncode}); see {log}")


def source_name(source):
    return f"study-source-{source}"


def prepare_source(source, raw):
    name = source_name(source)
    frames = PROJECT / "data" / name
    metadata = RESULTS / name
    origin = str((raw / SOURCES[source]).resolve())
    schema = metadata / "schema.json"
    if schema.exists():
        if read_json(schema).get("source_root") != origin or not (frames / "images").is_dir():
            raise ValueError(f"Incompatible source cache: {metadata}")
        return
    task = PLATES if source in ("old", "paired") else (
        f"pick up the {source} from the table and place it on the plate marked with a cross")
    args = [SCRIPTS / "prepare.py", "--data-root", origin, "--out", frames, "--instruction", task,
            "--val-fraction", "0.1", "--test-fraction", "0.1", "--seed", "42"]
    if source != "old":
        args.extend(["--second-camera", "d435", "--max-view-lag-ms", "40"])
    log_command(args, RESULTS / "study" / f"prepare-{source}.log")


def split_plan(name):
    seen, targets, _ = EXPERIMENTS[name]
    plan = {"train": seen, "val": seen, "test": targets}
    if name == "old-wrist":
        plan["test_paired"] = ["paired"]
    if name == "holdout-fish":
        plan["test_seen_corn"] = ["corn"]
    return plan


def split_dir(name):
    return RESULTS / f"study-splits-{name}"


def build_indexes(name):
    dest = split_dir(name)
    if (dest / "sessions_by_split.json").is_file():
        return
    seen, _, view = EXPERIMENTS[name]
    schema = read_json(RESULTS / source_name(seen[0]) / "schema.json")
    schema["observation"] = view
    schema["sources"] = {key: read_json(RESULTS / source_name(key) / "schema.json")["source_root"]
                         for key in sorted({s for group in split_plan(name).values() for s in group})}
    schema.pop("source_root")
    training_actions = []
    sessions = {}
    # Global sensor timestamps also catch copied recordings under a different folder name.
    intervals = []
    with TemporaryDirectory(dir=RESULTS) as tmp:
        target = Path(tmp) / dest.name
        target.mkdir()
        for split, sources in split_plan(name).items():
            source_split = "test" if split.startswith("test") else split
            bounds = {}
            with (target / f"{split}.jsonl").open("w", encoding="utf-8") as out:
                for source in sources:
                    dataset = source_name(source)
                    with (RESULTS / dataset / f"{source_split}.jsonl").open(encoding="utf-8") as index:
                        for line in index:
                            row = json.loads(line)
                            sid = f"{source}/{row['session']}"
                            row.update(session=sid, image_dataset=dataset,
                                       object=source if source in OBJECTS else "fish")
                            t = row["t_ns"]
                            if sid not in bounds:
                                bounds[sid] = [t, t]
                            bounds[sid] = [min(bounds[sid][0], t), max(bounds[sid][1], t)]
                            if view != "both":
                                row.pop("image_secondary", None)
                                row.pop("secondary_t_ns", None)
                                if view == "masked":
                                    row["blank_secondary"] = True
                            elif "image_secondary" not in row:
                                raise ValueError(f"Missing second view: {sid}, {t}")
                            out.write(json.dumps(row) + "\n")
                            if split == "train":
                                training_actions.append(row["action"])
            if not bounds:
                raise ValueError(f"Empty {name}/{split}")
            intervals.extend((start, end, sid, split) for sid, (start, end) in bounds.items())
            sessions[split] = sorted(bounds)
        ordered = sorted(intervals)
        for first, second in zip(ordered, ordered[1:]):
            if first[1] >= second[0]:
                raise ValueError(f"Overlapping episodes in {name}: {first[2:]} and {second[2:]}")
        low, high = np.quantile(training_actions, [0.01, 0.99], axis=0)
        stats = {"real_arm": {"action": {"q01": low.tolist(), "q99": high.tolist()}}}
        for filename, value in [("dataset_statistics.json", stats), ("schema.json", schema),
                                ("sessions_by_split.json", sessions)]:
            (target / filename).write_text(json.dumps(value, indent=2), encoding="utf-8")
        target.rename(dest)


def checkpoint_steps(run):
    steps = []
    for path in run.glob("checkpoint-*/trainer_state.json"):
        folder = path.parent
        if not all((folder / f).is_file() for f in ("adapter_model.safetensors", "adapter_config.json",
                                                     "optimizer.pt", "scheduler.pt", "rng_state.pth")):
            continue
        state = read_json(path)
        if folder.name != f"checkpoint-{state['global_step']}" or not float(state["epoch"]).is_integer():
            raise ValueError(f"Expected a full epoch in {folder}, got {state['epoch']}")
        steps.append((state["epoch"], state["global_step"]))
    steps.sort()
    if [epoch for epoch, _ in steps] != list(range(1, len(steps) + 1)):
        raise ValueError(f"Nonconsecutive epochs in {run}")
    return [step for _, step in steps]


def train(name, run, report):
    steps = checkpoint_steps(run)
    if (run / "adapter" / "schema.json").is_file() and (run / "adapter" / "adapter_model.safetensors").is_file():
        if len(steps) != EPOCHS:
            raise ValueError(f"Expected {EPOCHS} epoch checkpoints: {run}")
        return
    args = [SCRIPTS / "train.py", "--data", split_dir(name), "--out", run, "--epochs", EPOCHS,
            "--batch-size", 2, "--accumulation", 8, "--logging-steps", 1, "--test-curve"]
    if steps:
        args.extend(["--resume", run / f"checkpoint-{steps[-1]}"])
    log_command(args, report / "train.log")
    if len(checkpoint_steps(run)) != EPOCHS:
        raise ValueError(f"Missing epoch checkpoints: {run}")


def best_checkpoint(run, report):
    with (report / "metrics.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    steps = checkpoint_steps(run)
    if len(steps) != EPOCHS:
        raise ValueError(f"Expected {EPOCHS} completed epochs in {run}")
    for field in ("eval_train_loss", "eval_loss", "eval_test_loss"):
        recorded = [int(r["step"]) for r in rows if r.get(field) and math.isfinite(float(r[field]))]
        if recorded != steps:
            raise ValueError(f"Incomplete or invalid {field} in {report}")
    validation = [row for row in rows if row["eval_loss"]]
    step = int(min(validation, key=lambda row: float(row["eval_loss"]))["step"])
    return step


def evaluate_tests(name, run, report, episodes):
    step = best_checkpoint(run, report)
    epoch = checkpoint_steps(run).index(step) + 1
    records = []
    for split in split_plan(name):
        if not split.startswith("test"):
            continue
        path = report / f"eval_{split}_all_checkpoint-{step}.json"
        if not path.exists() or "by_session" not in read_json(path):
            log_command([SCRIPTS / "evaluate.py", "--data", split_dir(name), "--run", run,
                         "--split", split, "--checkpoint", step], report / f"{split}.log")
        result = read_json(path)
        episodes[name, split] = result["by_session"]
        for obj, group in [("all", result), *result["by_object"].items()]:
            model, baseline = group["model_mae"], group["train_median_mae"]
            joints, ref = np.mean(model[:6]), np.mean(baseline[:6])
            records.append(dict(experiment=name, split=split, object=obj, epoch=epoch, checkpoint=step,
                                frames=group["frames"], sessions=group["sessions"],
                                joint_mae_rad=joints, median_joint_mae_rad=ref,
                                joint_gain_pct=100 * (1 - joints/ref) if ref else None,
                                grip_mae_raw=model[6], median_grip_mae_raw=baseline[6],
                                grip_gain_pct=100 * (1 - model[6]/baseline[6]) if baseline[6] else None))
    return records


def paired_results(episodes):
    """Compare only identical targets. Resample whole episodes, never individual frames."""
    pairs = [
        ("old-wrist", "test_paired", "paired-both", "fish"),
        ("old-wrist", "test_paired", "paired-wrist", "fish"),
        ("paired-wrist", "test", "paired-both", "fish"),
        *((f"holdout-{obj}", "test", "all-objects", obj) for obj in OBJECTS),
        ("holdout-fish", "test_seen_corn", "all-objects", "corn"),
    ]
    results = []
    for reference, split, candidate, obj in pairs:
        if (reference, split) not in episodes or (candidate, "test") not in episodes:
            continue
        a = episodes[reference, split]
        b = {sid: row for sid, row in episodes[candidate, "test"].items() if row["object"] == obj}
        if not a or a.keys() != b.keys() or any(a[s]["frame_hash"] != b[s]["frame_hash"] for s in a):
            raise ValueError(f"Test examples differ: {reference}/{split} vs {candidate}/{obj}")
        for field in ("joint_mae_rad", "grip_mae_raw"):
            values = np.array([[a[s][field], b[s][field]] for s in sorted(a)])
            base, model = values.mean(axis=0)
            delta = values[:, 0] - values[:, 1]
            low = high = None
            if len(delta) > 1:
                sampled = np.random.default_rng(42).choice(delta, size=(5000, len(delta)))
                low, high = np.quantile(sampled.mean(axis=1), [0.025, 0.975])
            results.append(dict(reference=reference, reference_split=split, candidate=candidate,
                                object=obj, sessions=len(a), metric=field, reference_mae=base,
                                candidate_mae=model, reduction=base-model, ci95_low=low, ci95_high=high,
                                gain_pct=100 * (1-model/base) if base else None))
    return results


def write_table(stem, records):
    if not records:
        return
    path = RESULTS / "study" / f"{stem}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    tmp.replace(path)
    print(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "train", "evaluate", "all"])
    parser.add_argument("--experiment", choices=EXPERIMENTS, action="append")
    parser.add_argument("--raw-root", type=Path, default=RAW)
    args = parser.parse_args()
    names = args.experiment or list(EXPERIMENTS)
    if args.stage in ("prepare", "all"):
        sources = {s for name in names for group in split_plan(name).values() for s in group}
        missing = [str(args.raw_root / SOURCES[s]) for s in sorted(sources)
                   if not (args.raw_root / SOURCES[s]).is_dir() and
                   not (RESULTS / source_name(s) / "schema.json").is_file()]
        if missing:
            parser.error("Missing raw data: " + ", ".join(missing))
        for source in sorted(sources):
            prepare_source(source, args.raw_root)
        for name in names:
            build_indexes(name)
    records = []
    episodes = {}
    suffix = "-" + "_".join(names) if args.experiment else ""
    for name in names:
        run = PROJECT / "runs" / f"study-{name}"
        report = RESULTS / run.name
        if args.stage in ("train", "all"):
            train(name, run, report)
        if args.stage in ("evaluate", "all"):
            records.extend(evaluate_tests(name, run, report, episodes))
            write_table("comparison" + suffix, records)
            write_table("paired" + suffix, paired_results(episodes))


if __name__ == "__main__":
    main()
