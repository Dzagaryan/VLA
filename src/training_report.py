import csv
import json
import shutil
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from transformers import TrainerCallback
from result_paths import plot_path


CURVES = {"eval_train_loss": "Train", "eval_loss": "Validation", "eval_test_loss": "Test",
          "eval_test_paired_loss": "Test · new fish", "eval_test_seen_corn_loss": "Test · seen corn"}
FIELDS = ("step", "epoch", "loss", "learning_rate", "grad_norm", *CURVES)


def loss_row(entry):
    if "eval_val_loss" in entry:
        return dict(entry, eval_loss=entry["eval_val_loss"])
    return entry


def has_loss(entry):
    return any(key in entry for key in ("loss", "eval_val_loss", *CURVES))


class TrainingReport(TrainerCallback):
    def __init__(self, directory, run_info, metadata=None):
        self.directory = Path(directory)
        self.csv_path = self.directory / "metrics.csv"
        self.run_info = run_info
        self.metadata = metadata

    def on_train_begin(self, args, state, control, **kwargs):
        if not state.is_world_process_zero:
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        # Trainer restores log_history before this hook when resuming a checkpoint.
        tmp = self.csv_path.with_suffix(".tmp")
        with tmp.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, FIELDS, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(loss_row(entry) for entry in state.log_history if has_loss(entry))
        tmp.replace(self.csv_path)
        config = dict(self.run_info, start_step=state.global_step, planned_steps=state.max_steps)
        (self.directory / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        self.plot()

    def on_log(self, args, state, control, logs=None, **kwargs):
        if state.is_world_process_zero and logs and has_loss(logs):
            with self.csv_path.open("a", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, FIELDS, extrasaction="ignore")
                writer.writerow(dict(loss_row(logs), step=state.global_step, epoch=state.epoch))

    def on_save(self, args, state, control, **kwargs):
        if state.is_world_process_zero:
            if self.metadata is not None:
                checkpoint = Path(args.output_dir) / f"checkpoint-{state.global_step}"
                for filename in ("dataset_statistics.json", "schema.json"):
                    shutil.copyfile(self.metadata / filename, checkpoint / filename)
            self.plot()

    def on_train_end(self, args, state, control, **kwargs):
        if state.is_world_process_zero:
            self.plot()

    def plot(self):
        path = plot_path(self.directory, "loss.png")
        with self.csv_path.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        if not rows:
            path.unlink(missing_ok=True)
            return
        full = any(r["eval_train_loss"] for r in rows)
        figure = Figure(figsize=(9, 6 if full else 4.5), constrained_layout=True)
        FigureCanvasAgg(figure)
        figure.suptitle(self.directory.name, fontweight="bold")
        if full:
            steps_axis, axis = figure.subplots(2, 1)
        else:
            steps_axis = axis = figure.subplots()
        train = [(int(r["step"]), float(r["loss"])) for r in rows if r["loss"]]
        if train:
            steps_axis.plot(*zip(*train), linewidth=0.9, color="#357784", label="Training batches")
        steps_axis.set(xlabel="Optimizer step", ylabel="Token cross-entropy")
        steps_axis.grid(alpha=0.2)
        if full:
            steps_axis.legend()
            axis.set(xlabel="Epoch", ylabel="Token cross-entropy",
                     xticks=sorted({float(r["epoch"]) for r in rows if r["eval_train_loss"]}))
        for field, label in CURVES.items():
            points = [(float(r["epoch"] if full else r["step"]), float(r[field])) for r in rows if r[field]]
            if points:
                axis.plot(*zip(*points), marker="o", linewidth=1.6, label=label)
        axis.grid(alpha=0.25)
        axis.legend()
        tmp = path.with_suffix(".tmp")
        figure.savefig(tmp, format="png", dpi=180)
        tmp.replace(path)
