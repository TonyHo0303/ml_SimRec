"""Render the completed seed-2024 runs. Safe to rerun while other jobs finish."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, StrMethodFormatter

ROOT = Path(__file__).resolve().parent
DATASETS = {
    "Grocery_and_Gourmet_Food": "Amazon Grocery",
    "MovieLens_1M": "MovieLens-1M",
}
# The model styles also distinguish the two students in grayscale.
MODELS = {
    "BPRMF": ("BPRMF", "#506379", "-."),
    "LightGCN": ("LightGCN", "#0072B2", "-"),
    "SimRecTeacher": ("Teacher", "#008569", "--"),
    "Fixed": ("Fixed weights", "#8763A7", ":"),
    "SimRec": ("SimRec", "#CB4814", "-"),
}
METRICS = {"NDCG@10": "#12668E", "HR@10": "#DF8735"}
INK = "#172E45"


def read_results(folder):
    curves, scores = {}, {}
    for name, (label, _, _) in MODELS.items():
        summary = folder / f"{name}.json"
        if not summary.is_file():
            continue
        record = json.loads(summary.read_text())
        scores[label] = record["test"]
        if name == "SimRec" and "test" in record.get("calibration", {}):
            scores["Calibrated"] = record["calibration"]["test"]
        history = summary.with_suffix(".jsonl")
        if history.is_file():
            rows = [json.loads(line) for line in history.read_text().splitlines() if line.strip()]
            if rows:
                curves[name] = [(r["epoch"], r["dev"]["NDCG@10"]) for r in rows]
    return curves, scores


def panels(data, title, subtitle, left):
    fig, axes = plt.subplots(1, len(data), figsize=(6.2 * len(data), 5), squeeze=False)
    fig.subplots_adjust(left=left, right=.97, top=.72, bottom=.13, wspace=.36)
    fig.suptitle(title, y=.988, fontsize=17, fontweight="bold")
    fig.text(.5, .89, subtitle, ha="center", color="#506379", fontsize=10.5)
    for ax, dataset in zip(axes.flat, data):
        ax.set_title(DATASETS[dataset], fontweight="bold", fontsize=13, pad=10)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=6)
        for spine in ax.spines.values():
            spine.set_visible(False)
    return fig, axes.flat


def finish(fig, handles, path):
    fig.legend(handles.values(), handles.keys(), loc="upper center", bbox_to_anchor=(.5, .87),
               frameon=False, ncol=len(handles), columnspacing=1.5, fontsize=10.5)
    fig.savefig(path, dpi=210, bbox_inches="tight", pad_inches=.15, facecolor="white")
    plt.close(fig)
    print(path)


def validation(data, dest):
    fig, axes = panels(data, "Validation NDCG@10 by training epoch",
                       "Sampled ranking  ·  99 negatives per target  ·  Dots mark the selected epochs",
                       left=.09 if len(data) > 1 else .16)
    legend = {}
    for ax, curves in zip(axes, data.values()):
        for name, rows in curves.items():
            label, color, style = MODELS[name]
            epochs, ndcg = zip(*rows)
            line, = ax.plot(epochs, ndcg, color=color, ls=style,
                            lw=2.5 if name == "SimRec" else 1.85)
            legend[label] = line
            best = ndcg.index(max(ndcg))
            ax.scatter(epochs[best], ndcg[best], s=58, facecolor=color,
                       edgecolor="white", linewidth=1, zorder=4)
        ax.set(xlabel="Epoch", ylabel="NDCG@10")
        ax.xaxis.set_major_locator(MaxNLocator(6, integer=True))
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.2f}"))
        ax.grid(axis="y", color="#DCE5EC", linewidth=.85)
        ax.margins(x=.03, y=.08)
    finish(fig, legend, dest / "validation.png")


def comparison(data, dest):
    fig, axes = panels(data, "Test performance at rank 10",
                       "Sampled ranking  ·  1 target and 99 negatives per query  ·  Higher is better",
                       left=.12 if len(data) > 1 else .24)
    limit = max(row[key] for scores in data.values() for row in scores.values() for key in METRICS)
    order = [label for label, _, _ in MODELS.values()] + ["Calibrated"]
    active = [label for label in order if any(label in scores for scores in data.values())]
    legend = {}
    for ax, scores in zip(axes, data.values()):
        names = list(scores)
        positions = [active.index(name) for name in names]
        for offset, (key, color) in zip((-.18, .18), METRICS.items()):
            bars = ax.barh([k + offset for k in positions],
                           [scores[name][key] for name in names], height=.29, color=color)
            legend[key] = bars
            ax.bar_label(bars, fmt="%.4f", padding=4, fontsize=9.5, color=INK)
        ax.set_yticks(positions, labels=names)
        for tick in ax.get_yticklabels():
            if tick.get_text() == "SimRec":
                tick.set_fontweight("bold")
        ax.set_ylim(len(active) - .47, -.53)
        ax.set_xlim(0, 1.20 * limit)
        ax.xaxis.set_major_locator(MaxNLocator(6))
        ax.grid(axis="x", color="#DCE5EC", linewidth=.85)
    finish(fig, legend, dest / "test_comparison.png")


def main():
    histories, tests = {}, {}
    for dataset in DATASETS:
        curves, scores = read_results(ROOT / "experiments" / "main" / dataset / "2024")
        if curves:
            histories[dataset] = curves
        if scores:
            tests[dataset] = scores
    if not tests:
        print("No completed results yet.")
        return
    output = ROOT / "report"
    output.mkdir(exist_ok=True)
    with plt.rc_context({"font.size": 11, "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": INK}):
        if histories:
            validation(histories, output)
        comparison(tests, output)


if __name__ == "__main__":
    main()
