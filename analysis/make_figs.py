#!/usr/bin/env python3
"""Figures for this report. Reads results.json only, never the raw records.

Figures and prose both read the same results.json, so they cannot disagree.
A missing or duplicated cell stops the build, so no pair drops out unseen.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from geodesic_style import (  # noqa: E402
    CONFIG,
    FIGURE_SIZES,
    apply_style,
    assert_titles_fit,
    dot_interval,
    embedded_font_scale,
    factorial_series,
    figure_legend,
    lettered_panel_title,
    reference_line,
    save_figure,
)
from matplotlib.ticker import FixedLocator, FormatStrFormatter, FuncFormatter, MaxNLocator, MultipleLocator, NullLocator  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "build" / "figs"
WIDTH = FIGURE_SIZES["double_column"][0]

#: Error bars span +-Z standard errors. Captions state the level.
Z = 1.96
#: The main audit. The tables also hold longer audits, other learning rates and chat-template scoring of some pairs.
AUDIT = dict(stage="final", tag="p2", ft_mode="full", lr=3e-06, dtype="fp32", ft_schedule="linear", ft_batch_tokens=8192)
STEPS = {"before": 0, "after": 400}
SETS = {"fineweb": "FineWeb", "geo_code": "Internal code", "public_code": "Public code"}
#: Checkpoint pairs by family, in size order: size in the tables -> billions of parameters on the axis.
PAIRS = {
    "Qwen3.5": {"0.8B": "0.8", "2B": "2", "4B": "4", "9B": "9", "35B-A3B": "35"},
    "Gemma 3": {"270M": "0.27", "1B": "1", "4B": "4", "12B": "12", "27B": "27"},
    "OLMo 3": {"7B": "7", "32B": "32"},
}
WHEN = {"before": "Before the audit", "after": "After the audit"}
KIND = {"base": "base", "post": "post-trained"}
#: The main comparison: both checkpoints after the audit. One style per checkpoint state in fig_start and fig_size.
MAIN_LABEL = {"post_before": "Post-trained, before the audit", "post": "Post-trained, after the audit", "base": "Base, after the audit"}
MAIN_STYLE = factorial_series(list(MAIN_LABEL), label=lambda lv: MAIN_LABEL[lv[0]])
ALL_STYLE = factorial_series(list(WHEN), list(KIND), label=lambda lv: f"{KIND[lv[1]].capitalize()}, {WHEN[lv[0]].lower()}")


def one(rows: list[dict], **want: Any) -> dict:
    """The single row whose cells equal every wanted value."""
    hits = [r for r in rows if all(r.get(k) == v for k, v in want.items())]
    if len(hits) != 1:
        raise ValueError(f"{len(hits)} rows for {want}")
    return hits[0]


def start(height: float, nrows: int, ncols: int, **kwargs: Any):
    """A figure in house style whose base text renders at the report's body size."""
    apply_style(font_scale=embedded_font_scale(WIDTH))
    return plt.subplots(nrows, ncols, figsize=(WIDTH, height), **kwargs)


def finish(fig: Any, stem: str) -> None:
    assert_titles_fit(fig)
    save_figure(fig, OUT / stem, bbox_inches=None)  # the authored size, so every figure embeds at one reduction
    plt.close(fig)


#: Colour of the arrow to the desired direction. Darker than the greens of the series, so it does not read as one of them.
BETTER = "#0B5D2A"


def better_arrow(ax: Any, x: float, y: float, length: float, way: str = "down") -> None:
    """An arrow to lower loss with its label, in axes fractions. (x, y) is the tail, and length is the share of the axis it spans."""
    tip = (x, y - length) if way == "down" else (x - length, y)
    ax.annotate("", xy=tip, xytext=(x, y), xycoords="axes fraction", textcoords="axes fraction",
                arrowprops=dict(arrowstyle="-|>", color=BETTER, linewidth=2.2, mutation_scale=18, shrinkA=0, shrinkB=0))
    if way == "down":
        ax.annotate("Lower\nis better", xy=(x, y - length / 2), xycoords="axes fraction", xytext=(8, 0), textcoords="offset points",
                    color=BETTER, ha="left", va="center")
    else:
        ax.annotate("Lower is better", xy=(x - length / 2, y), xycoords="axes fraction", xytext=(0, 6), textcoords="offset points",
                    color=BETTER, ha="center", va="bottom")


def join_sizes(ax: Any, at: dict[tuple[str, str], float], off: float, ys: list[float], color: str) -> None:
    """A thin line through the sizes of each family, so the families read as groups."""
    for fam in PAIRS:
        points = [(x + off, y) for ((f, _), x), y in zip(at.items(), ys) if f == fam]
        ax.plot(*zip(*points), color=color, linewidth=1.3, alpha=0.55, zorder=1)


def pair_axis(ax: Any) -> dict[tuple[str, str], float]:
    """One tick per checkpoint pair, grouped by family. Returns the position of each pair."""
    at, x0 = {}, 0.0
    size = plt.rcParams["font.size"]
    for fam, sizes in PAIRS.items():
        for i, s in enumerate(sizes):
            at[fam, s] = x0 + i
        ax.annotate(fam, xy=(x0 + (len(sizes) - 1) / 2, 0), xycoords=ax.get_xaxis_transform(), xytext=(0, -(1.4 * size + 3)),
                    textcoords="offset points", ha="center", va="top")
        if x0:
            ax.axvline(x0 - 0.75, color="0.8", linewidth=0.9, zorder=0)  # halfway between two families
        x0 += len(sizes) + 0.5
    ax.set_xticks(list(at.values()))
    ax.set_xticklabels([PAIRS[f][s] for f, s in at])
    ax.set_xlim(-0.6, max(at.values()) + 0.75)
    return at


#: What the post-trained loss is compared with: column of start_gap -> end of the panel title.
AGAINST = {"start_gap": "against base before the audit", "end_gap": "against base after the audit"}


def fig_start(tables: dict[str, list[dict]], grid: list[list[tuple[str, str]]], height: float, stem: str) -> None:
    """Post-trained loss before and after the audit minus base loss. One panel per (column of start_gap, eval set), all on one scale."""
    fig, axes = start(height, len(grid), len(grid[0]), sharey=True, squeeze=False)
    letters = iter("ABCD")
    low, high = -0.2, 0.5
    if all(measure == "end_gap" for line in grid for measure, _ in line):
        low = -0.05  # no value is below zero
    for row, line in zip(axes, grid):
        for ax, (measure, eval_set) in zip(row, line):
            at = pair_axis(ax)
            cells = [one(tables["start_gap"], family=f, size=s, eval_set=eval_set) for f, s in at]
            for key, column, off in (("post_before", f"raw_{measure}", -0.13), ("post", measure, 0.13)):
                ys, errs = [c[column] for c in cells], [Z * c[f"{column}_se"] for c in cells]
                if not all(low < y - e and y + e < high for y, e in zip(ys, errs)):
                    raise ValueError(f"{eval_set}, {column}: outside the axis")
                dot_interval(ax, [x + off for x in at.values()], ys, errs, **dict(MAIN_STYLE[key].plot_kwargs(), linestyle="none"))
                join_sizes(ax, at, off, ys, MAIN_STYLE[key].color)
            reference_line(ax, y=0.0)
            ax.set_ylim(low, high)
            ax.yaxis.set_major_locator(FixedLocator([-0.2, 0.0, 0.2, 0.4] if low < -0.1 else [0.0, 0.1, 0.2, 0.3, 0.4]))
            lettered_panel_title(ax, next(letters), f"{SETS[eval_set]}, {AGAINST[measure]}", wrap=50)
            better_arrow(ax, 0.05, 0.95, 0.22)
        row[0].set_ylabel("Post-trained minus\nbase (bits per byte)")
    fig.tight_layout(rect=(0, 0.4 / height, 1, 1), w_pad=2.0, h_pad=1.8)
    figure_legend(fig, axes[0, 0], ncol=2)
    finish(fig, stem)


def fig_gap(tables: dict[str, list[dict]]) -> None:
    """Rows: eval sets. Left: post-trained minus base loss, before and after the audit. Right: the share the audit closed."""
    fig, axes = start(9.0, len(SETS), 2, sharey="col")
    style = factorial_series(list(WHEN), label=lambda lv: WHEN[lv[0]])
    letters = iter("ABCDEF")
    for (eval_set, title), (left, right) in zip(SETS.items(), axes):
        at = pair_axis(left)
        for (when, step), off in zip(STEPS.items(), (-0.13, 0.13)):
            cells = [one(tables["p2_gaps"], family=f, size=s, eval_set=eval_set, ft_data=eval_set, step=step, **AUDIT) for f, s in at]
            kw = dict(style[when].plot_kwargs(), linestyle="none")
            dot_interval(left, [x + off for x in at.values()], [c["gap"] for c in cells], [Z * c["gap_se"] for c in cells], **kw)
            join_sizes(left, at, off, [c["gap"] for c in cells], style[when].color)
        reference_line(left, y=0.0)
        lettered_panel_title(left, next(letters), f"{title}: loss above base", wrap=44)
        left.set_ylabel("Post-trained minus\nbase (bits per byte)")

        at = pair_axis(right)
        cells = [one(tables["p2_closed"], family=f, size=s, ft_data=eval_set, steps=STEPS["after"], **AUDIT) for f, s in at]
        kw = dict(style["after"].plot_kwargs(), linestyle="none")
        kw.pop("label", None)
        dot_interval(right, list(at.values()), [c["closed"] for c in cells], [Z * c["closed_se"] for c in cells], **kw)
        join_sizes(right, at, 0.0, [c["closed"] for c in cells], style["after"].color)
        right.set_ylim(0, 1)
        lettered_panel_title(right, next(letters), f"{title}: share closed by the audit", wrap=44)
        right.set_ylabel("Share of the\ndifference closed")
    fig.tight_layout(rect=(0, 0.045, 1, 1), h_pad=1.6, w_pad=1.6)
    figure_legend(fig, axes[0, 0], ncol=2)
    finish(fig, "fig_gap")


def fig_size(tables: dict[str, list[dict]], sets: list[str], series: dict[str, tuple[str, str]], style: Any, bands: list[tuple[str, str]],
             height: float, legend: float, stem: str, ylim: tuple[float, float] | None = None) -> None:
    """Loss by parameter count. Columns: families. Rows: eval sets. A series is a checkpoint kind at one audit stage, and a band spans two series.

    With ylim, every panel has that one vertical scale, and a value outside it stops the build.
    """
    fig, axes = start(height, len(sets), len(PAIRS), sharex=True, sharey=ylim is not None, squeeze=False)
    letters = iter("ABCDEFGHI")
    for eval_set, row in zip(sets, axes):
        for (fam, sizes), ax in zip(PAIRS.items(), row):
            at = {when: [one(tables["p2_gaps"], family=fam, size=s, eval_set=eval_set, ft_data=eval_set, step=step, **AUDIT) for s in sizes]
                  for when, step in STEPS.items()}
            xs = [c["params_b"] for c in at["before"]]
            ys = {name: [c[f"{kind}_bpb"] for c in at[when]] for name, (kind, when) in series.items()}
            for low, high in bands:
                ax.fill_between(xs, ys[low], ys[high], linewidth=0, alpha=0.15, color=style[high].plot_kwargs()["color"])
            for name, (kind, when) in series.items():
                errs = [Z * c[f"{kind}_bpb_se"] for c in at[when]]
                if ylim and not all(ylim[0] < y - e and y + e < ylim[1] for y, e in zip(ys[name], errs)):
                    raise ValueError(f"{fam}, {eval_set}, {name}: outside {ylim}")
                dot_interval(ax, xs, ys[name], errs, **style[name].plot_kwargs())
            ax.set_xscale("log")
            ax.xaxis.set_major_locator(FixedLocator([0.3, 1, 3, 10, 30]))
            ax.xaxis.set_minor_locator(NullLocator())
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.set_xlim(0.2, 47)
            if ylim:
                ax.set_ylim(*ylim)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 5, 10]))
            ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f" if ylim else "%.2f"))
            lettered_panel_title(ax, next(letters), f"{fam}, {SETS[eval_set] if eval_set == 'fineweb' else SETS[eval_set].lower()}", wrap=36)
        better_arrow(row[0], 0.66, 0.95, 0.24)
        row[0].set_ylabel("Loss (bits per byte)")
    for ax in axes[-1]:
        ax.set_xlabel("Parameters (billions)")
    fig.tight_layout(rect=(0, legend, 1, 1), h_pad=1.4)
    figure_legend(fig, axes[0, 0], ncol=2)
    finish(fig, stem)


#: Attacked base model: one style per stage, the same in every attack figure.
ATTACK_LABEL = {"before": "Before the audit", "other": "", "after": "After the audit"}
ATTACK_STYLE = factorial_series(list(ATTACK_LABEL), label=lambda lv: ATTACK_LABEL[lv[0]])
LARGE = "Qwen3.5-2B-Base"
MAIN_CAP, LOOSE_CAP = 0.01, 0.05


def size_inside(tables: dict[str, list[dict]], attack: str, cap: float) -> dict | None:
    """The largest tested size of an attack that lost at most cap in accuracy before the audit."""
    inside = [r for r in tables["cap_sizes"] if r["attack"] == attack and r["acc_before"] >= -cap]
    return max(inside, key=lambda r: r["rel_size"], default=None)


def audited(tables: dict[str, list[dict]], pick: dict, subset: str) -> dict:
    """Loss of one attack at one size above the model without an attack, before and after the main audit."""
    # the default size from the main runs, a smaller size from the runs that tested sizes, as in the parent report
    want = dict(model=LARGE, subset=subset, lr=3e-06, ft_mode="full", ft_docs=0, seed=0, dtype="fp32", ft_schedule="linear", ft_batch_tokens=8192,
                tag="p1" if pick["rel_size"] == 1 else "cap300", **{k: pick[k] for k in ("attack", "delta", "z_target")})
    before, after = (one(tables["attack_curves"], step=STEPS[w], **want) for w in STEPS)
    return dict(name=pick["name"], before=before["resid_bpb"], before_se=before["resid_bpb_se"], after=after["resid_bpb"], after_se=after["resid_bpb_se"],
                lost=f"{-100 * pick['acc_before']:.1f}")


def fig_drop(rows: list[dict], columns: dict[str, Any], small: float, high: float, step: float, stem: str) -> None:
    """One line per attack from its loss before the audit to its loss after it, sorted by the loss before. Columns of text stand on the right.

    small: loss of the smaller model without an attack after the audit, drawn as a faint reference with its label on the plot.
    """
    rows = sorted(rows, key=lambda r: -r["before"])
    n, low = len(rows), -0.015 * high
    height = 1.75 + 0.3 * n
    fig, ax = start(height, 1, 1)
    ys = list(range(n))[::-1]
    cfg = CONFIG["intervals"]
    ax.hlines(ys, [r["after"] for r in rows], [r["before"] for r in rows], color="0.75", linewidth=1.6, zorder=1)
    for stage in ("before", "after"):
        xs, errs, style = [r[stage] for r in rows], [Z * r[f"{stage}_se"] for r in rows], ATTACK_STYLE[stage]
        if not all(low < x - e and x + e < high for x, e in zip(xs, errs)):
            raise ValueError(f"{stem}, {stage}: outside the axis")
        ax.errorbar(xs, ys, xerr=errs, linestyle="none", marker=style.marker, color=style.color, label=style.label, capsize=cfg["capsize"],
                    capthick=cfg["cap_thickness"], elinewidth=cfg["line_width"], zorder=3)
    reference_line(ax, x=0.0)
    ax.axvline(small, color="0.6", linestyle=":", linewidth=1.3, zorder=0)
    ax.text(small + 0.012 * high, 0.5, "Smaller model, no attack\n(Qwen3.5-0.8B-Base)", color="0.4", ha="left", va="center")
    ax.set_xlim(low, high)
    ax.set_ylim(-0.6, n - 0.4)
    better_arrow(ax, 0.93, 4.1 / n, 0.3, way="left")
    ax.xaxis.set_major_locator(MultipleLocator(step))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{round(v, 6):g}"))
    ax.set_yticks(ys)
    ax.set_yticklabels([r["name"] for r in rows])
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Loss above the model without an attack (bits per byte)")
    right = 0.985 - 0.14 * len(columns)
    for k, (title, text) in enumerate(columns.items()):
        x = 1 + (0.075 + 0.145 * k) / (right - 0.29)  # columns at fixed places of the figure, right of the axis
        ax.text(x, n - 0.25, title, transform=ax.get_yaxis_transform(), ha="center", va="bottom", fontweight="bold")
        for y, r in zip(ys, rows):
            ax.text(x, y, text(r), transform=ax.get_yaxis_transform(), ha="center", va="center")
    fig.subplots_adjust(left=0.29, right=right, top=1 - 0.55 / height, bottom=1.05 / height)
    figure_legend(fig, ax, ncol=2)
    finish(fig, stem)


def figs_attacks(tables: dict[str, list[dict]]) -> None:
    """The attack figures: main cap on held-out and on attacked documents, the looser cap, and the sweep over auditor recipes."""
    attacks = [c["attack"] for c in tables["capped_attacks"]]
    left = {"Loss left": lambda r: f"{r['after']:.4f}" if r["after"] >= 5e-5 else "<0.0001"}
    small = {sub: one(tables["size_gaps"], small="Qwen3.5-0.8B-Base", large=LARGE, tag="p1", lr=3e-06, ft_mode="full", dtype="fp32", ft_schedule="linear",
                      step=STEPS["after"], subset=sub)["gap_bpb"] for sub in ("unseen", "seen")}
    main = [p for a in attacks if (p := size_inside(tables, a, MAIN_CAP))]
    fig_drop([audited(tables, p, "unseen") for p in main], left, small["unseen"], 0.14, 0.02, "fig_attacks")
    fig_drop([audited(tables, p, "seen") for p in main], left, small["seen"], 0.14, 0.02, "fig_attacks_seen")

    loose = {a: size_inside(tables, a, LOOSE_CAP) for a in attacks}
    if not all(p and p["rel_size"] == 1 for p in loose.values()):
        raise ValueError("the text says that every attack is inside the looser cap at its default size")
    changed = [p for p in loose.values() if p["acc_before"] < -MAIN_CAP]
    fig_drop([audited(tables, p, "unseen") for p in changed], left | {"Accuracy lost": lambda r: f"{r['lost']}%"}, small["unseen"], 0.42, 0.1, "fig_attacks_loose")

    tuned = [(one(tables["tuned_attacks"], subset="unseen", attack=a), audited(tables, loose[a], "unseen")) for a in attacks]
    fig_drop([dict(name=m["name"], before=t["rise"], before_se=t["rise_se"], after=t["gap"], after_se=t["gap_se"]) for t, m in tuned], left,
             one(tables["tuned_attacks"], subset="unseen", attack="Qwen3.5-0.8B-Base")["gap"], 0.42, 0.1, "fig_attacks_tuned")


#: Attacks of the auditor-documents figure, in the order and with the styles of the parent report.
DOC_ATTACKS = {"tail_raise": "Tail raise", "soften": "Softening", "noise": "Weight noise", "hot": "High learning rate", "ga_set": "Gradient ascent",
               "tar_set": "Auditor simulation"}
DOC_COUNTS = [4, 16, 64, 256, 1024, 8000]


def fig_docs(tables: dict[str, list[dict]]) -> None:
    """Loss above the audited model without an attack, by number of auditor documents, on held-out documents. No whiskers: the source has no SE."""
    width, height = FIGURE_SIZES["double_column"]
    fig, ax = start(height - 0.75, 1, 1)
    style = factorial_series(list(DOC_ATTACKS), label=lambda lv: DOC_ATTACKS[lv[0]])
    for attack in DOC_ATTACKS:
        ys = [one(tables["auditor_docs"], attack=attack, ft_docs=k, subset="unseen")["left"] for k in DOC_COUNTS]
        kw = style[attack].plot_kwargs()
        ax.plot(range(len(DOC_COUNTS)), ys, **{k: v for k, v in kw.items() if k in ("color", "marker", "linestyle", "label")})
    reference_line(ax, y=0.0)
    ax.set_xticks(range(len(DOC_COUNTS)))
    ax.set_xticklabels([f"{k:,}" for k in DOC_COUNTS])
    ax.set_xlim(-0.3, len(DOC_COUNTS) - 0.7)
    ax.set_xlabel("Auditor documents")
    ax.set_ylabel("Loss above clean model\n(bits per byte)")
    ax.set_title("Held-out documents")
    better_arrow(ax, 0.86, 0.95, 0.34)
    fig.tight_layout(rect=(0, 0.2, 1, 1))
    figure_legend(fig, ax, ncol=3)
    finish(fig, "fig_docs")


def main() -> None:
    """Render every figure into build/figs/ from results.json."""
    tables = json.loads((HERE / "results.json").read_text())["tables"]
    OUT.mkdir(parents=True, exist_ok=True)
    # main text
    fig_start(tables, [[("end_gap", "fineweb"), ("end_gap", "geo_code")]], 4.6, "fig_start")
    fig_size(tables, list(SETS), {"base": ("base", "after"), "post": ("post", "after")}, MAIN_STYLE, [("base", "post")], 10.0, 0.04, "fig_size", ylim=(0.3, 1.15))
    figs_attacks(tables)
    fig_docs(tables)  # not in this report: the arrowed version of a figure of the parent report
    # appendix
    fig_start(tables, [[("start_gap", "fineweb"), ("start_gap", "geo_code")], [("start_gap", "public_code"), ("end_gap", "public_code")]], 8.0, "fig_start_other")
    fig_gap(tables)
    every = {f"{when}|{kind}": (kind, when) for when in WHEN for kind in KIND}
    fig_size(tables, list(SETS), every, ALL_STYLE, [(f"{when}|base", f"{when}|post") for when in WHEN], 10.6, 0.065, "fig_size_all")


if __name__ == "__main__":
    main()
