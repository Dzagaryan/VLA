"""Plot recorded training loss and final action errors for a fish run."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, MaxNLocator
from result_paths import plot_path, report_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    run = parser.parse_args().run
    with report_file(run, "metrics.csv").open(newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["loss"]]
    steps = np.array([int(r["step"]) for r in rows])
    loss = np.array([float(r["loss"]) for r in rows])
    test = json.loads(report_file(run, "eval_test_all.json").read_text())
    train_path = report_file(run, "eval_train_all.json")
    if train_path.exists():
        train = json.loads(train_path.read_text())
        if (train["split"] != "train" or train["axes"] != test["axes"]
                or train["weights"] != test["weights"] or train["horizon_ms"] != test["horizon_ms"]):
            raise ValueError("Incompatible train and test reports")
        series = [(f"Обучение · {train['frames']} кадров", train["model_mae"], "#7571b4"),
                  (f"Тест · {test['frames']} кадр.", test["model_mae"], "#097b78")]
        title = "Ошибка действий на обучении и тесте"
    else:
        series = [("OpenVLA", test["model_mae"], "#097b78"),
                  ("Медианный прогноз", test["train_median_mae"], "#9da8b5")]
        title = f"Ошибка действий на тесте · {test['frames']} кадр., {test['sessions']} эпизодов"

    fig = Figure(figsize=(10.5, 7.3), layout="constrained")
    FigureCanvasAgg(fig)
    fig.suptitle("OpenVLA · перенос рыбы на тарелку с крестиком", fontsize=18, fontweight="bold")
    top, bottom = fig.subfigures(2, 1, height_ratios=(1.1, 1))
    ax = top.subplots()
    ax.plot(steps, loss, color="#a6c8c8", linewidth=1, label="За шаг")
    window = min(25, len(loss))
    ax.plot(steps[window-1:], np.convolve(loss, np.ones(window)/window, mode="valid"),
            color="#006661", linewidth=2, label=f"Среднее за {window} шагов")
    ax.set(title="Ошибка при обучении", xlabel="Шаг оптимизатора", ylabel="Кросс-энтропия токенов")
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False)
    bottom.suptitle(title, fontsize=14)
    joints, grip = bottom.subplots(1, 2, gridspec_kw={"width_ratios": [3, 1.4]})
    for i, (name, values, color) in enumerate(series):
        x = np.arange(6) + (i-0.5)*0.36
        joints.bar(x, values[:6], width=0.36, label=name, color=color)
        bars = grip.bar(i, values[6], width=0.65, color=color)
        grip.bar_label(bars, labels=[f"{values[6]:,.0f}".replace(",", " ")], padding=3)
    joints.set_xticks(np.arange(6), [f"J{i}" for i in range(1, 7)])
    joints.set_ylabel("Средняя абсолютная ошибка, рад")
    joints.set_title(f"Приращения суставов за {test['horizon_ms']} мс")
    joints.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=2)
    grip.set(xticks=[], ylabel="MAE, ед. регистратора", title="Положение захвата")
    grip.margins(y=0.18)
    grip.yaxis.set_major_locator(MaxNLocator(5))
    grip.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}".replace(",", " ")))
    for a in (ax, joints, grip):
        a.set_axisbelow(True)
        a.grid(axis="y", alpha=0.22)
        a.spines[["top", "right"]].set_visible(False)
    path = plot_path(run, "train_test_errors.png")
    fig.savefig(path, dpi=180, facecolor="white")
    print(path)


if __name__ == "__main__":
    main()
