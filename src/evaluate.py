"""Evaluate the final OpenVLA adapter on recorded validation frames."""
import argparse
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image


def read_index(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def evaluate(data, adapter, predict, limit):
    rows = list(read_index(data / "val.jsonl"))
    if not rows:
        raise ValueError("Validation split is empty")
    if limit and limit < len(rows):
        rows = random.Random(42).sample(rows, limit)
    baseline = np.median([r["action"] for r in read_index(data / "train.jsonl")], axis=0)
    errors, baseline_errors = [], []
    for i, row in enumerate(rows, 1):
        with Image.open(data / row["image"]) as image:
            prediction = np.asarray(predict(image.convert("RGB"), row["instruction"]))
        if prediction.shape != (7,) or not np.isfinite(prediction).all():
            raise ValueError(f"Invalid predicted action for {row['image']}")
        errors.append(np.abs(prediction - row["action"]))
        baseline_errors.append(np.abs(baseline - row["action"]))
        if i % 100 == 0:
            print(f"{i}/{len(rows)} frames", flush=True)
    schema = json.loads((adapter / "schema.json").read_text())
    return dict(frames=len(rows), sessions=len({r["session"] for r in rows}),
                horizon_ms=schema["horizon_ms"], axes=schema["action"],
                model_mae=np.mean(errors, axis=0).tolist(),
                train_median_mae=np.mean(baseline_errors, axis=0).tolist())


def load_predictor(run, weights):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForVision2Seq, AutoProcessor

    config = json.loads((run / "run_config.json").read_text())
    stats = json.loads((run / "adapter" / "dataset_statistics.json").read_text())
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
    parser.add_argument("--checkpoint", type=int, help="Evaluate checkpoint-N from this run (optimizer step N)")
    parser.add_argument("--limit", type=int, default=0, help="Random held-out frames; 0 uses all frames")
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("--limit must be nonnegative")
    adapter = args.run / "adapter"
    weights = adapter if args.checkpoint is None else args.run / f"checkpoint-{args.checkpoint}"
    if not (weights / "adapter_model.safetensors").is_file():
        parser.error(f"No LoRA weights in {weights}")
    predict = load_predictor(args.run, weights)
    report = evaluate(args.data, adapter, predict, args.limit)
    report["weights"] = weights.name
    label = str(args.limit) if args.limit else "all"
    suffix = f"_{weights.name}" if args.checkpoint is not None else ""
    path = args.run / f"eval_{label}{suffix}.json"
    result = json.dumps(report, indent=2)
    path.write_text(result, encoding="utf-8")
    print(result, flush=True)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
