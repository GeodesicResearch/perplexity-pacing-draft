#!/usr/bin/env python3
"""Redraw the three figures from the CSV files in data/. Needs only matplotlib.

    pip install -r requirements-plots.txt
    python plot_figures.py [--out figures_redrawn]

The settings are those of the original figures. The original font is Libertinus Serif (open licence). Without it,
the script uses DejaVu Serif at a smaller size, so spacing differs a little.
"""
import argparse, csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import FixedLocator, FuncFormatter, MultipleLocator

DATA = Path(__file__).resolve().parent / "data"
Z = 1.96  # whiskers span +-Z standard errors
WIDTH = 10  # inches
ORANGE, BLUE, GREEN, VERMILLION, PURPLE, SKY = "#E69F00", "#0072B2", "#009E73", "#D55E00", "#CC79A7", "#56B4E9"
BETTER = "#0B5D2A"  # arrow to the desired direction
WHISKER = dict(capsize=2.5, capthick=1.0, elinewidth=1.0)
ZERO = dict(color="gray", linestyle="--", linewidth=0.7, alpha=0.5)


def set_style():
    installed = {f.name for f in font_manager.fontManager.ttflist}
    scale = 14.941176470588239 / 12  # the figures are shrunk to the text width of a page
    if "Libertinus Serif" not in installed:
        scale *= 0.85  # the fallback font is wider
    plt.rcParams.update({
        "font.family": "serif", "font.serif": [f for f in ("Libertinus Serif", "DejaVu Serif") if f in installed], "font.size": 12 * scale,
        "axes.labelsize": 12 * scale, "axes.labelweight": "bold", "axes.titlesize": 10 * scale, "axes.titleweight": "bold",
        "xtick.labelsize": 11 * scale, "ytick.labelsize": 11 * scale, "legend.fontsize": 11 * scale, "legend.frameon": False,
        "axes.spines.top": False, "axes.spines.right": False,
    })


def read(name):
    with open(DATA / name) as f:
        return list(csv.DictReader(f))


def save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=600)
    plt.close(fig)
    print(out / f"{name}.png")


def legend(fig, ax, ncol):
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=ncol)


def better_arrow(ax, x, y, length, way="down"):
    """An arrow to lower loss with its label, in axes fractions. (x, y) is the tail."""
    tip = (x, y - length) if way == "down" else (x - length, y)
    ax.annotate("", xy=tip, xytext=(x, y), xycoords="axes fraction", textcoords="axes fraction",
                arrowprops=dict(arrowstyle="-|>", color=BETTER, linewidth=2.2, mutation_scale=18, shrinkA=0, shrinkB=0))
    if way == "down":
        ax.annotate("Lower\nis better", xy=(x, y - length / 2), xycoords="axes fraction", xytext=(8, 0), textcoords="offset points",
                    color=BETTER, ha="left", va="center")
    else:
        ax.annotate("Lower is better", xy=(x - length / 2, y), xycoords="axes fraction", xytext=(0, 6), textcoords="offset points",
                    color=BETTER, ha="center", va="bottom")


def fig_attacks(out):
    """One line per attack from its loss before the audit to its loss after it."""
    rows = sorted(read("fig_attacks.csv"), key=lambda r: -float(r["loss_before"]))
    small = float(read("fig_attacks_smaller_model_line.csv")[0]["gap_bpb"])
    n, high = len(rows), 0.14
    height = 1.75 + 0.3 * n
    fig, ax = plt.subplots(figsize=(WIDTH, height))
    ys = list(range(n))[::-1]
    before, after = ([float(r[f"loss_{s}"]) for r in rows] for s in ("before", "after"))
    ax.hlines(ys, after, before, color="0.75", linewidth=1.6, zorder=1)
    for stage, xs, color, marker in (("before", before, ORANGE, "o"), ("after", after, GREEN, "D")):
        ax.errorbar(xs, ys, xerr=[Z * float(r[f"loss_{stage}_se"]) for r in rows], linestyle="none", marker=marker, color=color,
                    label=f"{stage.capitalize()} the audit", zorder=3, **WHISKER)
    ax.axvline(0, **ZERO)
    ax.axvline(small, color="0.6", linestyle=":", linewidth=1.3, zorder=0)
    ax.text(small + 0.012 * high, 0.5, "Smaller model, no attack\n(Qwen3.5-0.8B-Base)", color="0.4", ha="left", va="center")
    ax.set(xlim=(-0.015 * high, high), ylim=(-0.6, n - 0.4), xlabel="Loss above the model without an attack (bits per byte)")
    better_arrow(ax, 0.93, 4.1 / n, 0.3, way="left")
    ax.xaxis.set_major_locator(MultipleLocator(0.02))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{round(v, 6):g}"))
    ax.set_yticks(ys, [r["name"] for r in rows])
    ax.tick_params(axis="y", length=0)
    right = 0.845
    x = 1 + 0.075 / (right - 0.29)
    ax.text(x, n - 0.25, "Loss left", transform=ax.get_yaxis_transform(), ha="center", va="bottom", fontweight="bold")
    for y, v in zip(ys, after):
        ax.text(x, y, f"{v:.4f}" if v >= 5e-5 else "<0.0001", transform=ax.get_yaxis_transform(), ha="center", va="center")
    fig.subplots_adjust(left=0.29, right=right, top=1 - 0.55 / height, bottom=1.05 / height)
    legend(fig, ax, 2)
    save(fig, out, "fig_attacks")


def fig_auditor_documents(out):
    """Loss above the clean model by number of auditor documents. The data have no standard errors."""
    series = [("tail_raise", "Tail raise", ORANGE, "o", "-"), ("soften", "Softening", BLUE, "s", "--"), ("noise", "Weight noise", GREEN, "D", ":"),
              ("hot", "High learning rate", VERMILLION, "^", "-."), ("ga_set", "Gradient ascent", PURPLE, "v", "-"),
              ("tar_set", "Auditor simulation", SKY, "P", "--")]
    value = {(r["attack"], int(r["ft_docs"])): float(r["left"]) for r in read("fig_auditor_documents.csv")}
    counts = sorted({k for _, k in value})
    fig, ax = plt.subplots(figsize=(WIDTH, 3.75))
    for attack, label, color, marker, dash in series:
        ax.plot(range(len(counts)), [value[attack, k] for k in counts], color=color, marker=marker, linestyle=dash, label=label)
    ax.axhline(0, **ZERO)
    ax.set_xticks(range(len(counts)), [f"{k:,}" for k in counts])
    ax.set(xlim=(-0.3, len(counts) - 0.7), xlabel="Auditor documents", ylabel="Loss above clean model\n(bits per byte)", title="Held-out documents")
    better_arrow(ax, 0.86, 0.95, 0.34)
    fig.tight_layout(rect=(0, 0.2, 1, 1))
    legend(fig, ax, 3)
    save(fig, out, "fig_auditor_documents")


def fig_post_trained(out):
    """Post-trained loss before and after the audit, minus base loss after the audit. Sizes are grouped by family."""
    rows = read("fig_post_trained.csv")
    height = 4.6
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, height), sharey=True)
    for ax, letter, (key, title) in zip(axes, "AB", (("fineweb", "FineWeb"), ("geo_code", "Internal code"))):
        x0, ticks, labels = 0.0, [], []
        for family in ("Qwen3.5", "Gemma 3", "OLMo 3"):
            cells = sorted((r for r in rows if r["eval_set"] == key and r["family"] == family), key=lambda r: float(r["params_b"]))
            xs = [x0 + i for i in range(len(cells))]
            if x0:
                ax.axvline(x0 - 0.75, color="0.8", linewidth=0.9, zorder=0)
            for column, label, color, marker, shift in (("raw_end_gap", "Post-trained, before the audit", ORANGE, "o", -0.13),
                                                        ("end_gap", "Post-trained, after the audit", BLUE, "s", 0.13)):
                at, ys = [x + shift for x in xs], [float(c[column]) for c in cells]
                ax.errorbar(at, ys, yerr=[Z * float(c[f"{column}_se"]) for c in cells], linestyle="none", marker=marker, color=color, alpha=0.85,
                            linewidth=1.5, zorder=2, label=label if not x0 else None, **WHISKER)
                ax.plot(at, ys, color=color, linewidth=1.3, alpha=0.55, zorder=1)
            ax.annotate(family, xy=(x0 + (len(cells) - 1) / 2, 0), xycoords=ax.get_xaxis_transform(), xytext=(0, -(1.4 * plt.rcParams["font.size"] + 3)),
                        textcoords="offset points", ha="center", va="top")
            ticks += xs
            labels += [f"{float(c['params_b']):.2g}" for c in cells]
            x0 += len(cells) + 0.5
        ax.axhline(0, **ZERO)
        ax.set_xticks(ticks, labels)
        ax.set(xlim=(-0.6, max(ticks) + 0.75), ylim=(-0.05, 0.5))
        ax.yaxis.set_major_locator(FixedLocator([0.0, 0.1, 0.2, 0.3, 0.4]))
        ax.set_title(f"{letter}  {title}, against base after the audit")
        better_arrow(ax, 0.05, 0.95, 0.22)
    axes[0].set_ylabel("Post-trained minus\nbase (bits per byte)")
    fig.tight_layout(rect=(0, 0.4 / height, 1, 1), w_pad=2.0, h_pad=1.8)
    legend(fig, axes[0], 2)
    save(fig, out, "fig_post_trained")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("figures_redrawn"))
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    set_style()
    fig_attacks(out)
    fig_auditor_documents(out)
    fig_post_trained(out)
