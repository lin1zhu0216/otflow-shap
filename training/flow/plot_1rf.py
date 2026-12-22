"""Plot training loss and throughput from a 1-RF run, with no GPU dependency."""
import argparse
import csv
import json
import math
import os
from pathlib import Path

NAMES = {"cifar10": "CIFAR-10", "cub200": "CUB-200-2011", "celeba256": "CelebA-HQ"}


def read_history(path, batch, last_step=None):
    """Support the original log format. Later restarts replace overlapping steps."""
    rows = []
    if not path.exists():
        return rows
    with path.open() as stream:
        for line in stream:
            if not line.strip():
                continue
            r = json.loads(line)
            step = int(r["step"])
            if last_step is not None and step > last_step:
                continue
            rate = r.get("images_per_second")
            if rate is None:
                rate = batch / r["seconds_per_step"]
            values = (step, float(r["mean_loss"]), float(rate))
            if not all(map(math.isfinite, values)):
                raise ValueError(f"Non-finite training metrics at step {step}")
            while rows and rows[-1][0] >= step:
                rows.pop()
            rows.append(values)
    return rows


def make_charts(folder, info, rows):
    """Replace the CSV and figure atomically. Show only completed reporting windows."""
    if not rows:
        return
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    folder.mkdir(parents=True, exist_ok=True)
    csv_path = folder / "metrics.csv"
    png_path = folder / "curves.png"
    tmp = folder / f".metrics-{os.getpid()}.csv"
    with tmp.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["step", "mean_loss", "images_per_second"])
        writer.writerows(rows)
    os.replace(tmp, csv_path)

    steps, losses, rates = zip(*rows)
    fig = Figure(figsize=(11, 6.7), dpi=140, facecolor="white")
    FigureCanvasAgg(fig)
    fig.text(.10, .925, f"{NAMES[info['dataset']]}    /    1-RF training",
             size=18, weight="bold", color="#12283d")
    status = (f"Batch {info['batch_size']:,}    ·    Seed {info['seed']}    ·    "
              f"Step {steps[-1]:,} of {info['steps']:,}")
    fig.text(.10, .873, status, size=11, color="#526579")
    pairs = [(losses, "Training loss", "#2455b6", ".5f"),
             (rates, "Throughput  (images/s)", "#047662", ",.1f")]
    for index, (values, label, color, fmt) in enumerate(pairs):
        top = .755 - index * .36
        ax = fig.add_axes([.10, top - .227, .854, .227])
        ax.set_title(label, loc="left", fontsize=12, color="#132c43", weight="bold", pad=10)
        ax.set_title(format(values[-1], fmt), loc="right", fontsize=13, color=color, pad=10)
        ax.grid(axis="y", color="#e0e7ef", linewidth=.8)
        ax.set_axisbelow(True)
        ax.tick_params(axis="both", labelsize=9, colors="#526579", length=0, pad=6)
        for side in ax.spines.values():
            side.set_visible(False)
        ax.set_xlim(0, max(steps[-1]*1.012, 2))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=8, integer=True))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}"))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.plot(steps, values, color=color, linewidth=1.6, alpha=.5 if len(rows)>=20 else 1)
        if len(rows)>=20:
            smoothed = [sum(values[max(0, i-9):i+1])/min(10, i+1) for i in range(len(values))]
            ax.plot(steps, smoothed, color=color, linewidth=1.8)
        ax.scatter(steps[-1], values[-1], s=21, color=color, zorder=5)
        ax.margins(y=.1)
    ax.set_xlabel("Optimizer step", fontsize=10, color="#526579", labelpad=6)
    note = "Values are means over each logging interval."
    if len(rows) >= 20:
        note += "   Dark line shows the latest 10 intervals averaged together."
    fig.text(.10, .035, note, fontsize=9, color="#526579")
    tmp = folder / f".curves-{os.getpid()}.png"
    fig.savefig(tmp, format="png")
    os.replace(tmp, png_path)
    fig.clear()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    info = json.loads((args.run / "config.json").read_text())
    rows = read_history(args.run / "metrics.jsonl", info["batch_size"])
    if not rows:
        parser.error("No logged steps in this run")
    make_charts(args.out or args.run, info, rows)
