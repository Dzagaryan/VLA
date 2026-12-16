"""Evaluate an OpenVLA adapter on held-out validation or test episodes."""
import argparse
import csv
import hashlib
import json
import random
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from observation import read_observation
from result_paths import dataset_index_dir, image_root, report_file, results_for


def read_index(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def episode_metrics(rows, errors, baseline_errors):
    """Keep the pairing key independent of the model's view and action normalization."""
    episodes = {}
    for i, row in enumerate(rows):
        episodes.setdefault(row["session"], []).append(i)
    result = {}
    for session, indices in episodes.items():
        frames = [(rows[i]["image"], rows[i].get("t_ns"), rows[i]["action"]) for i in indices]
        result[session] = dict(
            object=rows[indices[0]].get("object"), frames=len(indices),
            frame_hash=hashlib.sha256(json.dumps(frames).encode()).hexdigest(),
            joint_mae_rad=float(errors[indices, :6].mean()),
            median_joint_mae_rad=float(baseline_errors[indices, :6].mean()),
            grip_mae_raw=float(errors[indices, 6].mean()),
            median_grip_mae_raw=float(baseline_errors[indices, 6].mean()))
    return result


def frame_relative_errors(rows, predictions, csv_path=None):
    """Motion is the sum of absolute joint displacements for one frame, in radians."""
    target = np.asarray([row["action"][:6] for row in rows], dtype=float)
    predicted = np.broadcast_to(np.asarray(predictions, dtype=float)[..., :6], target.shape)
    error = np.abs(predicted - target)
    motion = np.abs(target).sum(axis=1)
    moving = motion > 0
    percent = np.divide(100 * error.sum(axis=1), motion, out=np.zeros_like(motion), where=moving)
    nonzero = target != 0
    per_joint = np.divide(100 * error, np.abs(target), out=np.zeros_like(target), where=nonzero)
    if csv_path is not None:
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=csv_path.parent) as tmp:
            staged = Path(tmp) / csv_path.name
            with staged.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["session", "image", "joint_motion_rad", "abs_joint_error_rad",
                                 "relative_error_pct", *[f"J{j}_pct" for j in range(1, 7)],
                                 *[f"pred_J{j}_rad" for j in range(1, 7)]])
                for i, row in enumerate(rows):
                    writer.writerow([row["session"], row["image"], motion[i], error[i].sum(),
                                     percent[i] if moving[i] else None,
                                     *[v if valid else None for v, valid in zip(per_joint[i], nonzero[i])],
                                     *predicted[i]])
            staged.replace(csv_path)
    return dict(mean_frame_relative_error_pct=float(percent[moving].mean()) if moving.any() else None,
                frames_with_motion=int(moving.sum()), stationary_frames=int((~moving).sum()),
                mean_relative_error_pct_per_joint=[float(v[mask].mean()) if mask.any() else None
                                                   for v, mask in zip(per_joint.T, nonzero.T)],
                nonzero_frames_per_joint=nonzero.sum(axis=0).tolist())


def evaluate(data, adapter, predict, limit, split="val", frame_csv=None):
    metadata = dataset_index_dir(data)
    rows = list(read_index(metadata / f"{split}.jsonl"))
    if not rows:
        raise ValueError(f"{split} split is empty")
    if limit and limit < len(rows):
        rows = random.Random(42).sample(rows, limit)
    baseline = np.median([r["action"] for r in read_index(metadata / "train.jsonl")], axis=0)
    predictions = []
    for i, row in enumerate(rows, 1):
        image = read_observation(image_root(data), row)
        prediction = np.asarray(predict(image, row["instruction"]))
        if prediction.shape != (7,) or not np.isfinite(prediction).all():
            raise ValueError(f"Invalid predicted action for {row['image']}")
        predictions.append(prediction)
        if i % 100 == 0:
            print(f"{i}/{len(rows)} frames", flush=True)
    schema = json.loads((adapter / "schema.json").read_text())
    target = np.asarray([row["action"] for row in rows])
    errors = np.abs(predictions - target)
    baseline_errors = np.abs(baseline - target)
    by_object = {}
    for obj in sorted({r["object"] for r in rows if "object" in r}):
        mask = np.array([r.get("object") == obj for r in rows])
        by_object[obj] = dict(frames=int(mask.sum()), sessions=len({r["session"] for r in rows if r.get("object") == obj}),
                              model_mae=errors[mask].mean(axis=0).tolist(),
                              train_median_mae=baseline_errors[mask].mean(axis=0).tolist())
    return dict(split=split, frames=len(rows), sessions=len({r["session"] for r in rows}), by_object=by_object,
                by_session=episode_metrics(rows, errors, baseline_errors),
                horizon_ms=schema["horizon_ms"], axes=schema["action"],
                model_mae=errors.mean(axis=0).tolist(), train_median_mae=baseline_errors.mean(axis=0).tolist(),
                model_relative=frame_relative_errors(rows, predictions, frame_csv),
                train_median_relative=frame_relative_errors(rows, baseline))


def load_predictor(run, weights):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForVision2Seq, AutoProcessor

    config = json.loads(report_file(run, "run_config.json").read_text())
    metadata = weights if (weights / "dataset_statistics.json").is_file() else run / "adapter"
    stats = json.loads((metadata / "dataset_statistics.json").read_text())
    options = dict(trust_remote_code=True, revision=config.get("revision"))
    processor = AutoProcessor.from_pretrained(config["model"], **options)
    base = AutoModelForVision2Seq.from_pretrained(config["model"], torch_dtype=torch.bfloat16,
                                                  low_cpu_mem_usage=True, **options)
    model = PeftModel.from_pretrained(base, weights).merge_and_unload().to("cuda").eval()
    model.norm_stats.update(stats)

    @torch.inference_mode()
    def predict(image, task):
        prompt = f"In: What action should the robot take to {task.strip().lower()}?\nOut:"
        inputs = processor(prompt, image, return_tensors="pt")
        # Single unpadded sample. Let generate build the mask after OpenVLA appends its space token.
        return model.predict_action(input_ids=inputs.input_ids.cuda(),
                                    pixel_values=inputs.pixel_values.to("cuda", torch.bfloat16),
                                    unnorm_key="real_arm", do_sample=False)

    return predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--split", choices=["train", "val", "test", "test_paired", "test_seen_corn"], default="val")
    parser.add_argument("--checkpoint", type=int, help="Evaluate checkpoint-N from this run (optimizer step N)")
    parser.add_argument("--limit", type=int, default=0, help="Random held-out frames; 0 uses all frames")
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("--limit must be nonnegative")
    index = dataset_index_dir(args.data) / f"{args.split}.jsonl"
    if not index.is_file() or index.stat().st_size == 0:
        parser.error(f"Missing or empty {index}; prepare the requested split first")
    adapter = args.run / "adapter"
    weights = adapter if args.checkpoint is None else args.run / f"checkpoint-{args.checkpoint}"
    if not (weights / "adapter_model.safetensors").is_file():
        parser.error(f"No LoRA weights in {weights}")
    predict = load_predictor(args.run, weights)
    label = str(args.limit) if args.limit else "all"
    suffix = f"_{weights.name}" if args.checkpoint is not None else ""
    prefix = "eval" if args.split == "val" else f"eval_{args.split}"
    path = results_for(args.run) / f"{prefix}_{label}{suffix}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    frame_csv = path.with_name(path.stem + "_frames.csv")
    metadata = weights if (weights / "schema.json").is_file() else adapter
    report = evaluate(args.data, metadata, predict, args.limit, args.split, frame_csv)
    report["weights"] = weights.name
    result = json.dumps(report, indent=2)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(result, encoding="utf-8")
    tmp.replace(path)
    print(result, flush=True)
    print(f"Saved {path} and {frame_csv}")


if __name__ == "__main__":
    main()
