"""Plot the development screen and complete paired test runs, using only saved JSON."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parent
EXPERIMENTS = ROOT / "experiments"
IDEAS = EXPERIMENTS / "ideas"
DATASETS = {"Grocery_and_Gourmet_Food": "Amazon Grocery", "MovieLens_1M": "MovieLens-1M"}
TRIALS = ("Mix", "Recency", "Tail", "Project", "Boundary", "Consensus")
SEEDS = ("2024", "2025", "2026")
PROTOCOLS = (
    ("Sampled", IDEAS / "sampled", "NDCG@10"),
    ("Full catalog", EXPERIMENTS / "full", "NDCG@20"),
)
INK, SUBTLE, GRID = "#172E45", "#506379", "#DFE7EF"
BLUE, ORANGE = "#096D9A", "#C75119"


def metric(path, phase, key):
    return float(json.loads(path.read_text())[phase][key])


def render(fig, legend, name):
    fig.legend(legend.values(), legend.keys(), ncol=2, frameon=False, loc="upper center",
               bbox_to_anchor=(.5, .88), columnspacing=2, fontsize=11)
    path = ROOT / "report" / f"{name}.png"
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=210, bbox_inches="tight", pad_inches=.16, facecolor="white")
    plt.close(fig)
    print(path)


def screen():
    """Include an idea only when both datasets have a completed validation record."""
    refs = {ds: metric(EXPERIMENTS / "main" / ds / "2024/SimRec.json", "dev", "NDCG@10")
            for ds in DATASETS}
    rows = {}
    for name in TRIALS:
        files = {ds: IDEAS / ds / "2024" / f"{name}.json" for ds in DATASETS}
        if all(path.is_file() for path in files.values()):
            rows[name] = [metric(path, "dev", "NDCG@10") - refs[ds] for ds, path in files.items()]
    if not rows:
        print("Skipping screen until paired validation records are available.")
        return

    fig, ax = plt.subplots(figsize=(10.4, 5.6))
    fig.subplots_adjust(top=.78, left=.15, right=.97, bottom=.115)
    fig.suptitle("Validation change from SimRec", fontsize=17, fontweight="bold", y=.985)
    fig.text(.5, .896, "Sampled NDCG@10  ·  Variant minus SimRec  ·  Seed 2024",
             ha="center", fontsize=11, color=SUBTLE)
    legend = {}
    for j, (label, color, offset) in enumerate(zip(DATASETS.values(), (BLUE, ORANGE), (-.18, .18))):
        values = [pair[j] for pair in rows.values()]
        bars = ax.barh([i + offset for i in range(len(rows))], values, height=.285, color=color)
        legend[label] = bars
        ax.bar_label(bars, fmt="%+.5f", padding=5, fontsize=10.5, color=INK)
    bounds = [0.] + [v for pair in rows.values() for v in pair]
    margin = max(max(bounds) - min(bounds), .0001) * .15
    ax.set_xlim(min(bounds) - margin, max(bounds) + margin)
    ax.set_ylim(len(rows) - .48, -.52)
    ax.set_yticks(range(len(rows)), labels=list(rows), fontweight="bold")
    ax.xaxis.set_major_locator(MaxNLocator(nbins=7))
    ax.axvline(0, lw=1.15, color=SUBTLE, zorder=1)
    ax.grid(axis="x", color=GRID, lw=.8)
    ax.set_axisbelow(True)
    render(fig, legend, "screen")


def replicate():
    """Read the locked winner and require all 12 matched pairs before plotting."""
    winner = json.loads((IDEAS / "selection.json").read_text())["winner"]
    if winner not in TRIALS:
        raise ValueError(f"Unknown selected method {winner}")
    data = {}
    for protocol, base, key in PROTOCOLS:
        for ds in DATASETS:
            data[protocol, ds] = [
                tuple(metric(base / ds / seed / f"{name}.json", "test", key)
                      for name in ("SimRec", winner)) for seed in SEEDS
            ]

    fig, axes = plt.subplots(2, 2, figsize=(11.8, 6.45))
    fig.subplots_adjust(top=.735, left=.088, right=.888, bottom=.08, wspace=.67, hspace=.7)
    fig.suptitle("Paired test results across student seeds", fontsize=17, fontweight="bold", y=.985)
    fig.text(.5, .905, f"Each line pairs the same seed  ·  Δ = {winner} minus SimRec  ·  Panel scales vary",
             ha="center", fontsize=11, color=SUBTLE)
    legend = {}
    for row, (protocol, _, key) in enumerate(PROTOCOLS):
        for col, (ds, label) in enumerate(DATASETS.items()):
            ax = axes[row, col]
            if row == 0:
                ax.set_title(label, weight="bold", size=13, pad=13)
            ax.set_xlabel(f"{protocol}  ·  {key}", labelpad=8, size=10.5)
            ax.set_yticks(range(len(SEEDS)), labels=SEEDS)
            ax.set_ylim(len(SEEDS) - .51, -.49)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
            ax.ticklabel_format(axis="x", useOffset=False, style="plain")
            ax.grid(axis="x", color=GRID, lw=.85)
            ax.set_axisbelow(True)
            ax.text(1.04, 1.02, "Δ", transform=ax.transAxes, fontweight="bold", color=SUBTLE)
            pairs = data[protocol, ds]
            for j, (ref, variant) in enumerate(pairs):
                ax.plot([ref, variant], [j - .08, j + .08], color="#94A8BB", lw=2, zorder=1)
                ax.text(1.04, j, f"{variant - ref:+.5f}", transform=ax.get_yaxis_transform(),
                        va="center", family="DejaVu Sans Mono", size=10.5)
            for k, (model, marker, color, dy) in enumerate(
                    (("SimRec", "o", BLUE, -.08), (winner, "D", ORANGE, .08))):
                legend[model] = ax.scatter([pair[k] for pair in pairs],
                                           [j + dy for j in range(len(SEEDS))], marker=marker,
                                           s=69, color=color, edgecolor="white", lw=.85, zorder=3)
            ax.margins(x=.095)
    render(fig, legend, "replicate")


def main():
    with plt.rc_context({"font.size": 11, "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": SUBTLE, "ytick.color": INK, "xtick.major.size": 0,
                         "ytick.major.size": 0, "xtick.major.pad": 6, "ytick.major.pad": 8,
                         **{f"axes.spines.{side}": False for side in ("left", "right", "top", "bottom")}}):
        for plot in (screen, replicate):
            try:
                plot()
            except (FileNotFoundError, json.JSONDecodeError):
                print(f"Skipping {plot.__name__} until its input records are complete.")


if __name__ == "__main__":
    main()
