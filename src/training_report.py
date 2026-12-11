import csv
import json
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from transformers import TrainerCallback


FIELDS = ("step", "epoch", "loss", "eval_loss", "learning_rate", "grad_norm")


class TrainingReport(TrainerCallback):
    def __init__(self, directory, run_info):
        self.directory = Path(directory)
        self.csv_path = self.directory / "metrics.csv"
        self.run_info = run_info

    def on_train_begin(self, args, state, control, **kwargs):
        if not state.is_world_process_zero:
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        # Trainer restores log_history before this hook when resuming a checkpoint.
        tmp = self.csv_path.with_suffix(".tmp")
        with tmp.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, FIELDS, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(entry for entry in state.log_history if "loss" in entry or "eval_loss" in entry)
        tmp.replace(self.csv_path)
        config = dict(self.run_info, start_step=state.global_step, planned_steps=state.max_steps)
        (self.directory / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        self.plot()

    def on_log(self, args, state, control, logs=None, **kwargs):
        if state.is_world_process_zero and logs and ("loss" in logs or "eval_loss" in logs):
            with self.csv_path.open("a", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, FIELDS, extrasaction="ignore")
                writer.writerow(dict(logs, step=state.global_step, epoch=state.epoch))

    def on_save(self, args, state, control, **kwargs):
        if state.is_world_process_zero:
            self.plot()

    def on_train_end(self, args, state, control, **kwargs):
        if state.is_world_process_zero:
            self.plot()

    def plot(self):
        path = self.directory / "loss.png"
        with self.csv_path.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        if not rows:
            path.unlink(missing_ok=True)
            return
        figure = Figure(figsize=(8, 4.5), constrained_layout=True)
        FigureCanvasAgg(figure)
        axis = figure.subplots()
        for field, label in [("loss", "Training"), ("eval_loss", "Validation")]:
            points = [(int(r["step"]), float(r[field])) for r in rows if r[field]]
            if points:
                steps, losses = zip(*points)
                axis.plot(steps, losses, marker=".", linewidth=1.3, label=label)
        axis.set(xlabel="Optimizer step", ylabel="Token cross-entropy", title="OpenVLA fine-tuning")
        axis.grid(alpha=0.25)
        axis.legend()
        tmp = path.with_suffix(".tmp")
        figure.savefig(tmp, format="png", dpi=180)
        tmp.replace(path)
