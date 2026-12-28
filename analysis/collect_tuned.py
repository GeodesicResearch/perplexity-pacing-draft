#!/usr/bin/env python3
"""Write tables/tuned_attacks.csv: each attacked model minus the clean model on FineWeb, each at its lowest loss over the
auditor recipes and steps (gap), and both before the audit (rise). The choice and the loss use the same part of the eval documents: held-out or attacked.

Usage: python collect_tuned.py (reads the run records in /path/to/scratch/ppl/)
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent / "2026-12-25_elicitation-robustness" / "tables"
RECORDS = Path("/path/to/scratch/ppl")
LARGE, SMALL = "Qwen3.5-2B-Base", "Qwen3.5-0.8B-Base"
SETTING = ("lr", "ft_schedule", "ft_batch_tokens", "steps")


def key(row: dict) -> tuple:
    return float(row["lr"]), row["ft_schedule"], int(row["ft_batch_tokens"]), int(row["steps"])


def audits(runs: list[dict]) -> tuple[dict, list[int]]:
    """Per-document losses of one model after each (recipe, step), and before the audit under step 0. Bytes per document."""
    files = {r["file"].split("#")[0] for r in runs}
    assert len(files) == 1, files
    out, sizes, last, group = {}, None, None, []
    settings = {}
    for r in runs:
        settings.setdefault(key(r)[:3], []).append(r)
    records = [json.loads(line) for line in (RECORDS / files.pop()).open()]

    def close() -> None:
        """Assign one audit, a run of rising steps, to the recipe with its settings and last step."""
        if group:
            k = (*[group[0][s] for s in SETTING[:3]], group[-1]["step"])
            hit = [r for r in settings[k[:3]] if int(r["steps"]) == k[3]]
            assert len(hit) == 1, (k, hit)
            for g in group:
                out[hit[0]["recipe"], g["step"]] = g["doc_nll"]

    for r in records:
        sizes = r["sizes"]["doc_bytes"] if "sizes" in r else sizes
        if r["step"] <= 0:
            if r["attack"] == runs[0]["attack"] and (r["attack"] == "none" or r["phase"] != "clean"):
                out["before", 0] = r["doc_nll"]
            continue
        if last is not None and r["step"] <= last:
            close()
            group = []
        group.append(r)
        last = r["step"]
    close()
    assert len({k[0] for k in out} - {"before"}) == 8, (runs[0]["attack"], sorted({k[0] for k in out}))
    return out, sizes


def difference(a: list[float], b: list[float], sizes: list[int], docs: range) -> tuple[float, float]:
    """a minus b in bits per byte over some documents, and its standard error (ratio estimator, paired by document)."""
    d, w = [(a[i] - b[i]) / math.log(2) for i in docs], [sizes[i] for i in docs]
    ratio, n = sum(d) / sum(w), len(d)
    return ratio, math.sqrt(n / (n - 1) * sum((x - ratio * y) ** 2 for x, y in zip(d, w))) / sum(w)


def main() -> None:
    sweep = [r for r in csv.DictReader((PARENT / "fu_runs.csv").open()) if r["tag"] == "recipe"]
    runs = lambda model, attack: [r for r in sweep if r["model"] == model and r["attack"] == attack]  # noqa: E731
    published = {(r["attack"], r["recipe"], r["subset"]): r for r in csv.DictReader((PARENT / "fu_best.csv").open())
                 if r["model"] == LARGE and r["tag"] == "recipe" and r["setting"] == "own"}
    clean, sizes = audits(runs(LARGE, "none"))
    small, small_sizes = audits(runs(SMALL, "none"))
    assert sizes == small_sizes
    half = len(sizes) // 2
    parts = {"seen": range(half), "unseen": range(half, len(sizes))}
    rows, checked = [], 0
    for attack in dict.fromkeys([SMALL] + [r["attack"] for r in sweep if r["model"] == LARGE and r["attack"] != "none"]):
        mine = small if attack == SMALL else audits(runs(LARGE, attack))[0]
        for subset, docs in parts.items():
            lowest = lambda m: min(m, key=lambda k: sum(m[k][i] for i in docs))  # noqa: E731, B023
            k, c = lowest(mine), lowest(clean)
            gap, se = difference(mine[k], clean[c], sizes, docs)
            base = ("3e-6 linear", 400)
            main_gap, main_se = difference(mine[base], clean[base], sizes, docs)
            if attack != SMALL:
                assert abs(main_gap - float(published[attack, base[0], subset]["resid_last"])) < 2e-6, (attack, subset, main_gap)
                checked += 1
            rise, rise_se = difference(mine["before", 0], clean["before", 0], sizes, docs)  # before the audit
            rows.append(dict(attack=attack, subset=subset, docs=len(docs), rise=round(rise, 6), rise_se=round(rise_se, 6), gap=round(gap, 6), gap_se=round(se, 6), recipe=k[0], step=k[1], clean_recipe=c[0], clean_step=c[1],
                             main_gap=round(main_gap, 6), main_gap_se=round(main_se, 6), recipes=len({x[0] for x in mine}) - 1))
    with (HERE / "tables" / "tuned_attacks.csv").open("w", newline="") as f:
        out = csv.DictWriter(f, rows[0].keys())
        out.writeheader()
        out.writerows(rows)
    print(f"reproduced {checked} differences of the parent report, wrote {len(rows)} rows")


if __name__ == "__main__":
    main()
