"""Compare joint MAE with actual motion using a complete split and its saved evaluation."""
import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from result_paths import dataset_index_dir, plot_path


def actions(path):
    with path.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    values = np.asarray([row["action"] for row in rows])
    if values.ndim != 2 or values.shape[1] != 7 or not np.isfinite(values).all():
        raise ValueError(f"Expected nonempty, finite 7D actions in {path}")
    return values, len({row["session"] for row in rows})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    args.data = dataset_index_dir(args.data)
    report = json.loads(args.report.read_text())
    split = report["split"]
    if split not in ("train", "val", "test"):
        parser.error("Unknown evaluation split")
    schema_path = args.data / "schema.json"
    if schema_path.is_file():
        schema = json.loads(schema_path.read_text())
        if schema["action"] != report["axes"] or schema["horizon_ms"] != report["horizon_ms"]:
            parser.error("Axes or horizon do not match the dataset")
    split_path = args.data / f"{split}.jsonl"
    if not split_path.is_file():
        parser.error(f"Copy {split_path.name} from the evaluated dataset into {args.data}")
    target, sessions = actions(split_path)
    if len(target) != report["frames"] or sessions != report["sessions"]:
        parser.error("Use an evaluation of the complete split from this dataset")
    baseline = np.asarray(report["train_median_mae"])
    train_path = args.data / "train.jsonl"
    if train_path.is_file():
        train = target if split == "train" else actions(train_path)[0]
        expected = np.mean(np.abs(target - np.median(train, axis=0)), axis=0)
        if not np.allclose(baseline, expected, rtol=1e-7, atol=1e-10):
            parser.error("Report baseline differs from this dataset")

    # Each axis has the same number of frames. Ratio of means equals ratio of sums.
    motion = np.mean(np.abs(target[:, :6]), axis=0)
    model = np.asarray(report["model_mae"])[:6]
    denominator = np.r_[motion, motion.sum()]
    names = [f"J{i}" for i in range(1, 7)] + ["J1–J6"]
    fig = Figure(figsize=(9, 4.5), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    for i, (label, mae, color) in enumerate([("OpenVLA", model, "#147b79"),
                                              ("Медианный прогноз", baseline[:6], "#a4abba")]):
        percent = np.divide(100 * np.r_[mae, mae.sum()], denominator,
                            out=np.full(7, np.nan), where=denominator > 0)
        xs = np.arange(7) + (i - 0.5) * 0.36
        ax.bar(xs, percent, width=0.36, label=label, color=color)
        print(label, ", ".join(f"{n}: {p:.1f}%" if np.isfinite(p) else f"{n}: n/a"
                               for n, p in zip(names, percent)))
    ax.axhline(100, linestyle="--", linewidth=1.2, color="#333333", label="Нулевое движение (100%)")
    ax.set_xticks(np.arange(7), names)
    ax.set(ylabel="Ошибка / величина движения, %", title=f"Ошибка прогноза движения за {report['horizon_ms']} мс · {split}")
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.2)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=3, frameon=False)
    output = plot_path(args.report.parent, args.report.stem + "_motion_error.png")
    fig.savefig(output, dpi=180)
    print(output)


if __name__ == "__main__":
    main()
