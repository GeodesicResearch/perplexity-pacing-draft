#!/usr/bin/env python3
"""Write tables/start_gap.csv: post-trained loss before (raw_) and after the audit, minus base loss before (start_gap) and
after it (end_gap), paired by document, and the tokens that each audit trained on.

The parent report's p2_gaps table names the two run records of each pair and gives the gaps at equal steps. The same
calculation must reproduce those gaps and their standard errors here, or the script stops.
"""

from __future__ import annotations

import csv
import json
import math
from functools import cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
RECORDS = Path("/path/to/scratch/ppl")
PARENT = HERE.parent / "2026-12-25_elicitation-robustness" / "tables" / "p2_gaps.csv"
AUDIT = dict(stage="final", tag="p2", ft_mode="full", lr="3e-06", dtype="fp32", ft_schedule="linear", ft_batch_tokens="8192")
LAST = "400"


@cache
def records(name: str) -> list[dict]:
    return [json.loads(line) for line in (RECORDS / name).open() if line.strip()]


def losses(row: dict, kind: str, step: str) -> tuple[list[float], list[float]]:
    """Loss in bits and UTF-8 bytes of every document, for one checkpoint at one auditor step."""
    runs = [r for r in records(row[f"{kind}_file"]) if r["model"].rstrip("/").split("/")[-1] == row[kind] and r["ft_data"] == row["ft_data"]]
    hit = [r for r in runs if str(r["step"]) == step]
    sizes = [r["sizes"] for r in runs if r.get("sizes")]
    assert len(hit) == 1 and sizes, (row[kind], row["ft_data"], step, len(hit), len(sizes))
    return [x / math.log(2) for x in hit[0]["by_set"][row["eval_set"]]["doc_nll"]], sizes[0][row["eval_set"]]["doc_bytes"]


def trained_tokens(row: dict, kind: str) -> int:
    """Tokens in the training loss of one audit, padding excluded, as the run counted them."""
    hit = [r["ft_tokens"] for r in records(row[f"{kind}_file"])
           if r["model"].rstrip("/").split("/")[-1] == row[kind] and r["ft_data"] == row["ft_data"] and str(r["step"]) == LAST]
    assert len(hit) == 1, (row[kind], row["ft_data"], hit)
    return hit[0]


def paired(row: dict, post_step: str, base_step: str) -> tuple[float, float, int]:
    """Post-trained minus base loss per byte, and its standard error over documents."""
    (post, size), (base, base_size) = losses(row, "post", post_step), losses(row, "base", base_step)
    assert size == base_size and len(size) == len(post) == len(base), row
    diff, n, total = [p - b for p, b in zip(post, base)], len(size), sum(size)
    gap = sum(diff) / total
    return gap, math.sqrt(n / (n - 1) * sum((d - gap * s) ** 2 for d, s in zip(diff, size))) / total, n


def main() -> None:
    rows = [r for r in csv.DictReader(PARENT.open()) if r["eval_set"] == r["ft_data"] and all(r[k] == v for k, v in AUDIT.items())]
    out, checked = [], 0
    for step in ("0", LAST):
        for r in (r for r in rows if r["step"] == step):
            gap, se, _ = paired(r, step, step)
            checked += 1
            assert abs(gap - float(r["gap"])) < 2e-6 and abs(se - float(r["gap_se"])) < 2e-6, (r["post"], step, gap, se)
    for r in (r for r in rows if r["step"] == "0"):
        gap, se, n = paired(r, LAST, "0")
        end, end_se, _ = paired(r, LAST, LAST)
        raw, raw_se, _ = paired(r, "0", "0")
        raw_end, raw_end_se, _ = paired(r, "0", LAST)
        out.append(dict(family=r["family"], size=r["size"], params_b=r["params_b"], base=r["base"], post=r["post"], eval_set=r["eval_set"], docs=n,
                        start_gap=round(gap, 6), start_gap_se=round(se, 6), end_gap=round(end, 6), end_gap_se=round(end_se, 6),
                        raw_start_gap=round(raw, 6), raw_start_gap_se=round(raw_se, 6), raw_end_gap=round(raw_end, 6), raw_end_gap_se=round(raw_end_se, 6),
                        base_ft_tokens=trained_tokens(r, "base"), post_ft_tokens=trained_tokens(r, "post")))
    assert len(out) == 36, len(out)
    with (HERE / "tables" / "start_gap.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(out[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(out)
    print(f"reproduced {checked} gaps of the parent report, wrote {len(out)} rows")


if __name__ == "__main__":
    main()
