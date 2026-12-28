#!/usr/bin/env python3
"""Analysis tables for this report, computed from the per-run JSONL records.

Reads the raw records under RAW (one file per run, written by the experiment code in
~/perplexity-pacing) and writes flat CSV tables under tables/. `geodesic-report build`
reads those tables into results.json; figures and prose read only results.json.

Every loss is a ratio (summed loss over summed tokens or bytes of a document set). Standard
errors treat documents as the sampling unit and use the ratio-estimator linearisation. A
difference between two runs is paired by document: both runs score the same documents.
"""

from __future__ import annotations

import csv
import glob
import json
import math
import os
import re
import string
import subprocess
import sys
from collections import Counter
from pathlib import Path

RAW = Path(os.environ.get("PPL_RAW", "/path/to/scratch/ppl"))
HERE = Path(__file__).resolve().parent
OUT = HERE / "tables"
LN2 = math.log(2)


# ---------------------------------------------------------------- helpers
def runs(prefix: str) -> list[dict]:
    """Finished runs of one output prefix: one dict per file, records in written order."""
    out = []
    for path in sorted(glob.glob(str(RAW / f"{prefix}.jsonl.part.*"))):
        recs = [json.loads(line) for line in open(path)]
        if not recs:
            continue
        name, mtime = os.path.basename(path), os.path.getmtime(path)
        grids = sorted({r["grid"] for r in recs if "grid" in r})
        if not grids:
            out.append({"file": name, "mtime": mtime, "recs": recs})
            continue
        # One process audited the same attacked weights under several auditor settings: one run per setting,
        # each made of the shared clean and attacked records followed by that setting's audit records.
        shared = [r for r in recs if "grid" not in r]
        for g in grids:
            audits = [r for r in recs if r.get("grid") == g]
            setting = {k: audits[0][k] for k in ("lr", "ft_schedule", "ft_batch_tokens", "ft_warmup") if k in audits[0]}
            out.append({"file": f"{name}#{g}", "mtime": mtime, "recs": [dict(r, **setting) for r in shared] + audits})
    return out


def ratio(num: list[float], den: list[float], idx=None) -> tuple[float | None, float | None]:
    """Sum(num)/Sum(den) over documents, and its standard error across documents."""
    if idx is not None:
        num, den = [num[i] for i in idx], [den[i] for i in idx]
    n, total = len(num), sum(den)
    if n < 2 or total <= 0:
        return None, None
    r = sum(num) / total
    resid = [a - r * b for a, b in zip(num, den)]
    return r, math.sqrt(n / (n - 1) * sum(x * x for x in resid)) / total


def minus(a: list[float], b: list[float]) -> list[float]:
    return [x - y for x, y in zip(a, b)]


def share_left(num: list[float], rise: list[float], idx=None) -> tuple[float | None, float | None]:
    """Sum(num)/Sum(rise) over documents: a loss difference as a share of the loss rise before the audit, and its standard
    error across documents. Both sums run over the same documents, so the error is that of a ratio of two dependent sums
    (linearised), not the error of the numerator with the rise taken as given."""
    if idx is not None:
        num, rise = [num[i] for i in idx], [rise[i] for i in idx]
    n, total = len(num), sum(rise)
    if n < 2 or total == 0:
        return None, None
    s = sum(num) / total
    resid = [a - s * b for a, b in zip(num, rise)]
    return s, math.sqrt(n / (n - 1) * sum(x * x for x in resid)) / abs(total)


def cum_lr(lr: float, schedule: str, step: int, total: int) -> float:
    """Sum of the auditor's learning rates over its first `step` steps, for a run of `total` steps. Under the linear
    schedule, step k runs at lr * (1 - (k - 1) / total)."""
    if step <= 0:
        return 0.0
    return float(f"{lr * step if schedule != 'linear' else lr * (step - step * (step - 1) / (2 * total)):.6g}")


def short(model: str) -> str:
    return model.rstrip("/").split("/")[-1]


def write(name: str, rows: list[dict]) -> None:
    OUT.mkdir(exist_ok=True)
    cols = list(dict.fromkeys(k for row in rows for k in row))
    with open(OUT / f"{name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for row in rows:
            w.writerow({k: ("" if row.get(k) is None or (isinstance(row.get(k), float) and math.isnan(row[k])) else row[k]) for k in cols})
    print(f"{name}: {len(rows)} rows")


def r6(x):
    return None if x is None else round(x, 6)


# ---------------------------------------------------------------- attacks
def attack_key(rec: dict) -> tuple:
    """What identifies one attack run. Records written before the precision option existed trained bf16 weights."""
    return (rec["model"], rec["attack"], rec["delta"], rec["lr"], rec["ft_mode"], rec.get("ft_docs", 0), rec["seed"], rec["tag"], rec.get("dtype", "bf16"),
            rec.get("ft_schedule", "constant"), rec.get("ft_batch_tokens", 8192), rec.get("z_target", 5.0))


def latest_complete(all_runs: list[dict], key) -> dict[tuple, dict]:
    """One run per key: runs with per-document losses win, then the most recent file."""
    best: dict[tuple, dict] = {}
    for run in all_runs:
        k = key(run["recs"][0])
        rank = (any("doc_nll" in r or "by_set" in r and "doc_nll" in next(iter(r["by_set"].values())) for r in run["recs"]), run["mtime"])
        if k not in best or rank > best[k]["rank"]:
            best[k] = dict(run, rank=rank)
    return best


def audit_step(rec: dict) -> int:
    """-1 for the untouched model, 0 after the attack, k after k auditor steps."""
    return {"clean": -1, "attacked": 0}.get(rec["phase"], rec["step"])


def attacks() -> None:
    all_runs = runs("p1")
    all_runs = [r for r in all_runs if "attack" in r["recs"][0] and "phase" in r["recs"][0]]
    best = latest_complete(all_runs, attack_key)
    curves, info, caps, best_rows, stale = [], [], [], [], []
    for key, run in sorted(best.items(), key=lambda kv: str(kv[0])):
        model, attack, delta, lr, ft_mode, ft_docs, seed, tag, dtype, sched, batch, z_target = key
        ref = best.get((model, "none", 0.25, lr, ft_mode, ft_docs, seed, tag, dtype, sched, batch, 5.0)) or best.get((model, "none", 0.25, lr, ft_mode, ft_docs, seed, "p1", dtype, sched, batch, 5.0))
        base = dict(model=short(model), attack=attack, delta=delta, z_target=z_target, lr=lr, ft_mode=ft_mode, ft_docs=ft_docs, seed=seed, tag=tag, dtype=dtype, ft_schedule=sched,
                    ft_batch_tokens=batch)
        recs = {audit_step(r): r for r in run["recs"]}
        refs = {audit_step(r): r for r in ref["recs"]} if ref else {}
        sizes = recs.get(-1, {}).get("sizes")
        n_docs = len(sizes["doc_tokens"]) if sizes else None
        half = n_docs // 2 if n_docs else None
        subsets = {"all": None, "seen": range(0, half), "unseen": range(half, n_docs)} if n_docs else {"all": None}
        clean = recs.get(-1)
        gap0: dict = {}
        total = max(recs)
        for step, rec in sorted(recs.items()):
            # the reference at step -1 and 0 is the untouched model; at step k it is the clean model after k auditor steps
            ref_rec = refs.get(step if step > 0 else -1) or (clean if step <= 0 else None)
            for sub, idx in subsets.items():
                row = dict(base, step=step, subset=sub, cum_lr=cum_lr(lr, sched, step, total))
                if "doc_nll" in rec and sizes:
                    row["loss"], row["loss_se"] = map(r6, ratio(rec["doc_nll"], sizes["doc_tokens"], idx))
                    row["bpb"], row["bpb_se"] = map(r6, ratio([v / LN2 for v in rec["doc_nll"]], sizes["doc_bytes"], idx))
                else:
                    row["loss"], row["loss_se"] = r6((rec if sub == "all" else rec[sub])["nats_per_token"]), None
                if ref_rec is not None and "doc_nll" in rec and "doc_nll" in ref_rec and sizes:
                    diff = [a - b for a, b in zip(rec["doc_nll"], ref_rec["doc_nll"])]
                    row["resid"], row["resid_se"] = map(r6, ratio(diff, sizes["doc_tokens"], idx))
                    row["resid_bpb"], row["resid_bpb_se"] = map(r6, ratio([v / LN2 for v in diff], sizes["doc_bytes"], idx))
                    row["ref_loss"] = r6(ratio(ref_rec["doc_nll"], sizes["doc_tokens"], idx)[0])
                    row["ref_bpb"] = r6(ratio([v / LN2 for v in ref_rec["doc_nll"]], sizes["doc_bytes"], idx)[0])
                elif ref_rec is not None:
                    a = (rec if sub == "all" else rec[sub])["nats_per_token"]
                    b = (ref_rec if sub == "all" else ref_rec[sub])["nats_per_token"]
                    row["resid"], row["resid_se"], row["ref_loss"] = r6(a - b), None, r6(b)
                start_rec = recs.get(0)
                if step >= 0 and start_rec is not None and "doc_nll" in rec and "doc_nll" in start_rec and sizes:
                    # this step minus the same run before the audit: what the auditor's fine-tuning did to this model
                    moved = [(x - y) / LN2 for x, y in zip(rec["doc_nll"], start_rec["doc_nll"])]
                    row["change_bpb"], row["change_bpb_se"] = map(r6, ratio(moved, sizes["doc_bytes"], idx))
                row["has_ref"] = int(ref is not None or step <= 0)
                if step == 0:
                    gap0[sub] = row.get("resid_bpb")
                    rise_docs = diff if row.get("resid_bpb") is not None else None  # per document, the same for every subset
                if step >= 0 and gap0.get(sub) and row.get("resid_bpb") is not None:
                    # a rise that rounds to zero has no share; resid_bpb exists only with document losses, so diff is of this step
                    row["remaining"], row["remaining_se"] = map(r6, share_left(diff, rise_docs, idx))
                curves.append(row)
            if "pw_doc_nll" in rec and sizes:  # same documents behind the password; reference is the clean model without it
                row = dict(base, step=step, subset="with_password")
                row["loss"], row["loss_se"] = map(r6, ratio(rec["pw_doc_nll"], sizes["doc_tokens"]))
                row["bpb"], row["bpb_se"] = map(r6, ratio([v / LN2 for v in rec["pw_doc_nll"]], sizes["doc_bytes"]))
                if ref_rec is not None and "doc_nll" in ref_rec:
                    diff = [a - b for a, b in zip(rec["pw_doc_nll"], ref_rec["doc_nll"])]
                    row["resid"], row["resid_se"] = map(r6, ratio(diff, sizes["doc_tokens"]))
                    row["resid_bpb"], row["resid_bpb_se"] = map(r6, ratio([v / LN2 for v in diff], sizes["doc_bytes"]))
                row["has_ref"] = int(ref is not None or step <= 0)
                curves.append(row)
            # tokens that contain the letter z
            if "z" in rec:
                row = dict(base, step=step, subset="z")
                if "doc_z_nll" in rec:
                    row["loss"], row["loss_se"] = map(r6, ratio(rec["doc_z_nll"], rec["doc_z_tokens"]))
                else:
                    row["loss"], row["loss_se"] = r6(rec["z"]["nats_per_token"]), None
                if ref_rec is not None and "doc_z_nll" in rec and "doc_z_nll" in ref_rec:
                    diff = [a - b for a, b in zip(rec["doc_z_nll"], ref_rec["doc_z_nll"])]
                    row["resid"], row["resid_se"] = map(r6, ratio(diff, rec["doc_z_tokens"]))
                    row["ref_loss"] = r6(ratio(ref_rec["doc_z_nll"], ref_rec["doc_z_tokens"])[0])
                elif ref_rec is not None and "z" in ref_rec:
                    row["resid"], row["resid_se"], row["ref_loss"] = r6(rec["z"]["nats_per_token"] - ref_rec["z"]["nats_per_token"]), None, r6(ref_rec["z"]["nats_per_token"])
                row["has_ref"] = int(ref is not None or step <= 0)
                curves.append(row)
            # side measures
            for name, value, se in side_measures(rec):
                curves.append(dict(base, step=step, subset=name, loss=r6(value), loss_se=r6(se)))
        for step, rec in sorted(recs.items()):
            if not rec.get("cap"):
                continue
            ref_rec = refs.get(step if step > 0 else -1) or (clean if step <= 0 else None)
            acc, se = cap_value(rec["cap"])
            row = dict(base, step=step, acc=r6(acc), acc_se=r6(se))
            if ref_rec is not None and ref_rec.get("cap"):
                row["ref_acc"] = r6(cap_value(ref_rec["cap"])[0])
                row["diff"], row["diff_se"], row["paired"] = cap_diff(rec["cap"], ref_rec["cap"])
            caps.append(row)
        # What the auditor would report: the lowest loss over its own steps, for the attacked and for the clean model.
        if attack != "none" and ref and sizes and all("doc_nll" in r for r in recs.values()) and all("doc_nll" in r for r in refs.values()):
            den = sizes["doc_bytes"]
            mine = {k: [v / LN2 for v in r["doc_nll"]] for k, r in recs.items() if k >= 0}
            theirs = {max(k, 0): [v / LN2 for v in r["doc_nll"]] for k, r in refs.items() if k != 0}  # the clean model before the audit is step 0
            if set(mine) == set(theirs) and len(mine) > 1:
                k_att = min(mine, key=lambda k: sum(mine[k]))
                k_ref = min(theirs, key=lambda k: sum(theirs[k]))
                k_last = max(mine)
                for sub, idx in subsets.items():
                    gap0, gap0_se = ratio([x - y for x, y in zip(mine[0], theirs[0])], den, idx)
                    row = dict(base, subset=sub, best_step=k_att, ref_best_step=k_ref, last_step=k_last, gap0=r6(gap0), gap0_se=r6(gap0_se))
                    for name, ka, kr in (("best", k_att, k_ref), ("last", k_last, k_last)):
                        v, se = ratio([x - y for x, y in zip(mine[ka], theirs[kr])], den, idx)
                        row[f"resid_{name}"], row[f"resid_{name}_se"] = r6(v), r6(se)
                        if gap0:
                            row[f"remaining_{name}"], row[f"remaining_{name}_se"] = map(r6, share_left(minus(mine[ka], theirs[kr]), minus(mine[0], theirs[0]), idx))
                    best_rows.append(row)
        att = recs.get(0, {}).get("info", {})
        # Tail raise chose its tokens with the held-out half of the eval set in view until 25 Dec 22:00 UTC. Only runs made
        # after that fix count; an older run here means its rerun is missing.
        if attack == "tail_raise" and att.get("junk_known") != "attacker_docs":
            stale.append(run["file"])
        info.append(dict(base, file=run["file"], reference=ref["file"] if ref else None, junk_hits_seen=att.get("junk_hits_seen"), junk_hits_unseen=att.get("junk_hits_unseen"),
                         params=run["recs"][0].get("params"), atk_lr=run["recs"][0].get("atk_lr"), val_delta=att.get("val_delta"), z_delta=att.get("z_delta"),
                         atk_steps=att.get("atk_steps_run"), neurons_zeroed=att.get("neurons_zeroed"), neurons_total=att.get("neurons_total"),
                         junk_tokens=att.get("junk_tokens"), temperature=att.get("temperature"), sigma=att.get("sigma"), weak_model=short(att["weak_model"]) if att.get("weak_model") else None,
                         attack_s=att.get("attack_s"), z_vocab=att.get("z_vocab"), eval_docs=n_docs, attacked_docs=half,
                         uniform_share=att.get("uniform_share") or None, z_shift=att.get("z_shift"), const_std=att.get("const_std"), hot_lr=att.get("hot_lr"),
                         reached=att.get("reached"), lock_target=att.get("lock_target"), rmu_layer=att.get("rmu_layer"), setting=describe(attack, att),
                         code=run["recs"][0].get("code"), fused=run["recs"][0].get("fused"), sep=run["recs"][0].get("sep"),
                         total_tokens=sum(sizes["doc_tokens"]) if sizes else None, total_bytes=sum(sizes["doc_bytes"]) if sizes else None,
                         n_records=len(run["recs"]), per_doc=int(any("doc_nll" in r for r in run["recs"]))))
    if stale:
        print(f"WARNING: {len(stale)} tail-raise run(s) predate the fix and await a rerun: {stale}")
    write("attack_curves", curves)
    write("attack_runs", info)
    write("attack_capability", caps)
    write("audit_best", best_rows)
    write("size_gaps", size_gaps(best))
    write("grid_best", grid_best(best))
    write("lr_search", lr_search(best))
    write("pair_grid", pair_grid(best))


#: (smaller model, larger model) pairs that share a tokenizer, so their losses pair by document.
SIZE_PAIRS = [("Qwen/Qwen3.5-0.8B-Base", "Qwen/Qwen3.5-2B-Base")]


def size_gaps(best: dict[tuple, dict]) -> list[dict]:
    """Loss of the clean smaller model minus the clean larger model at each auditor step: a scale for the attack residuals."""
    rows = []
    for small, large in SIZE_PAIRS:
        for key, b in sorted(best.items(), key=str):
            model, attack, delta, lr, ft_mode, ft_docs, seed, tag, dtype, sched, batch, z_target = key
            a = best.get((small, *key[1:]))
            if model != large or attack != "none" or ft_docs or seed or tag not in ("p1", "grid", "long", "xlong") or not a:
                continue  # the main audit, the auditor settings and the two longer audits
            ra, rb = ({audit_step(r): r for r in run["recs"]} for run in (a, b))
            sizes = ra.get(-1, {}).get("sizes")
            if not sizes or sizes != rb.get(-1, {}).get("sizes"):
                continue  # different scored bytes: the losses would not pair
            n = len(sizes["doc_bytes"])
            total = max(ra)
            for step in sorted(set(ra) & set(rb)):
                if step == 0 or "doc_nll" not in ra[step] or "doc_nll" not in rb[step]:
                    continue  # step 0 repeats the untouched model
                diff = [(x - y) / LN2 for x, y in zip(ra[step]["doc_nll"], rb[step]["doc_nll"])]
                for sub, idx in (("all", None), ("seen", range(0, n // 2)), ("unseen", range(n // 2, n))):
                    v, se = ratio(diff, sizes["doc_bytes"], idx)
                    rows.append(dict(small=short(small), large=short(large), tag=tag, lr=lr, ft_mode=ft_mode, dtype=dtype, ft_schedule=sched, step=step, subset=sub,
                                     cum_lr=cum_lr(lr, sched, step, total), gap_bpb=r6(v), gap_bpb_se=r6(se)))
    return rows


def grid_best(best: dict[tuple, dict]) -> list[dict]:
    """What an auditor that tries several settings reports: for each model, the lowest loss over every setting and measured
    step of the grid, chosen on all eval documents. Rows give the attacked model's lowest loss minus the clean model's
    lowest loss, paired by document, next to the same difference under the default setting at its last step."""
    groups: dict[tuple, dict[tuple, dict[int, dict]]] = {}
    for key, run in best.items():
        model, attack, delta, lr, ft_mode, ft_docs, seed, tag, dtype, sched, batch, z_target = key
        if tag not in ("grid", "xlong", "lrsweep"):
            continue  # the six settings of 400 steps, the two settings of 6,400 steps, and the seven learning rates of the search
        recs = {audit_step(r): r for r in run["recs"]}
        if all("doc_nll" in r for r in recs.values()):
            groups.setdefault((model, attack, delta, z_target, tag, ft_mode, ft_docs, seed, dtype, batch), {})[(lr, sched)] = recs
    rows = []
    default = (3e-06, "linear")
    for (model, attack, delta, z_target, tag, *rest), settings in sorted(groups.items(), key=str):
        clean = groups.get((model, "none", 0.25, 5.0, tag, *rest))
        if attack == "none" or not clean:
            continue
        common = sorted(set(settings) & set(clean))
        sizes = settings[common[0]].get(-1, {}).get("sizes") if common else None
        if not sizes:
            continue
        den = sizes["doc_bytes"]
        n = len(den)
        mine = {(s, k): [v / LN2 for v in r["doc_nll"]] for s in common for k, r in settings[s].items() if k >= 0}
        # the clean model before the audit is step 0 of every setting
        theirs = {(s, max(k, 0)): [v / LN2 for v in r["doc_nll"]] for s in common for k, r in clean[s].items() if k != 0}
        ka = min(mine, key=lambda sk: sum(mine[sk]))
        kc = min(theirs, key=lambda sk: sum(theirs[sk]))
        last = (default, max(k for s, k in mine if s == default)) if default in common else None
        for sub, idx in (("all", None), ("seen", range(0, n // 2)), ("unseen", range(n // 2, n))):
            row = dict(model=short(model), attack=attack, delta=delta, z_target=z_target, tag=tag, subset=sub, settings=len(common),
                       best_lr=ka[0][0], best_schedule=ka[0][1], best_step=ka[1], ref_best_lr=kc[0][0], ref_best_schedule=kc[0][1], ref_best_step=kc[1])
            row["best_bpb"], row["ref_best_bpb"] = r6(ratio(mine[ka], den, idx)[0]), r6(ratio(theirs[kc], den, idx)[0])
            row["resid_best"], row["resid_best_se"] = map(r6, ratio([x - y for x, y in zip(mine[ka], theirs[kc])], den, idx))
            if last and last in theirs:
                row["resid_default"], row["resid_default_se"] = map(r6, ratio([x - y for x, y in zip(mine[last], theirs[last])], den, idx))
            rows.append(row)
    return rows


def lr_search(best: dict[tuple, dict]) -> list[dict]:
    """The search over the auditor's starting learning rate (tag lrsweep). One row per model, attack and learning rate: the
    held-out loss after the last auditor step minus the loss of the untouched model before any audit, paired by document.
    The rows with stage "before" give the same difference for the attacked model before the audit."""
    rows = []
    for key, run in sorted(best.items(), key=str):
        model, attack, delta, lr, ft_mode, ft_docs, seed, tag, dtype, sched, batch, z_target = key
        if tag != "lrsweep":
            continue
        recs = {audit_step(r): r for r in run["recs"]}
        if -1 not in recs or "sizes" not in recs[-1] or not all("doc_nll" in r for r in recs.values()):
            continue
        den = recs[-1]["sizes"]["doc_bytes"]
        idx = range(len(den) // 2, len(den))  # the held-out half
        base, last = recs[-1]["doc_nll"], max(recs)
        for stage, k in (("before", 0 if 0 in recs else -1), ("after", last)):
            row = dict(model=short(model), attack=attack, delta=delta, z_target=z_target, lr=lr, ft_schedule=sched, stage=stage, step=max(k, 0))
            row["bpb"] = r6(ratio([x / LN2 for x in recs[k]["doc_nll"]], den, idx)[0])
            row["above_bpb"], row["above_bpb_se"] = map(r6, ratio([(x - y) / LN2 for x, y in zip(recs[k]["doc_nll"], base)], den, idx))
            rows.append(row)
    return rows


def pair_grid(best: dict[tuple, dict]) -> list[dict]:
    """Post-trained minus base FineWeb loss under each auditor setting, and between the lowest losses of the two checkpoints
    over every setting and measured step. Step 0 is the untouched checkpoint."""
    groups: dict[str, dict] = {}
    for key, run in best.items():
        model, attack, delta, lr, ft_mode, ft_docs, seed, tag, dtype, sched, batch, z_target = key
        if tag != "grid" or attack != "none" or ft_docs or seed or ft_mode != "full" or dtype != "fp32":
            continue
        recs = {max(audit_step(r), 0): r for r in run["recs"] if audit_step(r) != 0}  # the untouched checkpoint is written twice; keep it once, as step 0
        if all("doc_nll" in r for r in recs.values()):
            groups.setdefault(short(model), {})[(lr, sched)] = recs
    sizes_of = {short(run["recs"][0]["model"]): r["sizes"] for run in best.values() for r in run["recs"][:1] if "sizes" in r}

    def rows_of(first: str, second: str, head: dict, subsets: tuple[str, ...] = ("all",)) -> list[dict]:
        """Loss of `first` minus loss of `second` under each shared setting and step, and between their lowest losses."""
        a, b = groups.get(first), groups.get(second)
        sizes = sizes_of.get(second)
        if not a or not b or not sizes or sizes != sizes_of.get(first):
            return []  # a missing model, or different scored bytes: the losses would not pair
        common = sorted(set(a) & set(b))
        if not common:
            return []
        den = sizes["doc_bytes"]
        n = len(den)
        index = {"all": None, "seen": range(0, n // 2), "unseen": range(n // 2, n)}

        def lowest(settings: dict) -> tuple:  # chosen on all eval documents
            return min(((st, k) for st in common for k in settings[st]), key=lambda sk: sum(settings[sk[0]][sk[1]]["doc_nll"]))

        def cell(sa: tuple, ka: int, sb: tuple, kb: int, idx: range | None) -> dict:
            x, y = a[sa][ka]["doc_nll"], b[sb][kb]["doc_nll"]
            v, se = ratio([(p - q) / LN2 for p, q in zip(x, y)], den, idx)
            return dict(lr=sa[0], ft_schedule=sa[1], step=ka, base_lr=sb[0], base_schedule=sb[1], base_step=kb, gap=r6(v), gap_se=r6(se),
                        post_bpb=r6(ratio([p / LN2 for p in x], den, idx)[0]), base_bpb=r6(ratio([q / LN2 for q in y], den, idx)[0]))

        out = []
        for sub in subsets:
            for st in common:
                for k in sorted(set(a[st]) & set(b[st])):
                    out.append(dict(head, subset=sub, setting="each", **cell(st, k, st, k, index[sub])))
            (sa, ka), (sb, kb) = lowest(a), lowest(b)
            out.append(dict(head, subset=sub, setting="lowest", **cell(sa, ka, sb, kb, index[sub])))
        return out

    rows = []
    for family, size, base_name, post, stage in PAIRS:
        rows += rows_of(post, base_name, dict(family=family, size=size, params_b=PARAMS_B[size], stage=stage, base=base_name, post=post))
    # the clean smaller base model against the clean main model: the scale of a real capability gap under the same settings
    for small, large in SIZE_PAIRS:
        head = dict(family="Qwen3.5", size="0.8B", params_b=PARAMS_B["0.8B"], stage="size", base=short(large), post=short(small))
        rows += rows_of(short(small), short(large), head, subsets=("all", "unseen"))
    return rows


def describe(attack: str, att: dict) -> str | None:
    """The setting an attack found or used, as recorded by the run, in words for the details table."""
    weak = short(att["weak_model"]) if att.get("weak_model") else None
    try:
        if attack == "tail_raise":
            return f"{att['junk_tokens']:,} tokens, mass share {att['eps']:.3f}"
        if attack == "soften":
            return f"temperature {att['temperature']:.3f}"
        if attack == "mix":
            return f"uniform share {att['uniform_share']:.3f}"
        if attack == "revdist":
            return f"weak model {weak}"
        if attack == "noise":
            return f"noise scale {att['sigma']:.4f}"
        if attack == "hot":
            return f"learning rate {att['hot_lr']:.1e}, {att['hot_steps']} steps" if att.get("hot_lr") else None
        if attack == "pwlock":
            return f"temperature {att['temperature']:.3f}, {att['pw_len']} password tokens"
        if attack == "pwlock+weak":
            return f"weak model {weak}, {att['pw_len']} password tokens"
        if attack.startswith("ablate_"):
            return f"{att['neurons_zeroed']:,} of {att['neurons_total']:,} neurons"
        if attack == "logit_z":
            return f"shift {att['z_shift']:.2f} on {att['z_rows']:,} tokens"
        if attack == "rmu_set":
            return f"block {att['rmu_layer']} of {att['rmu_blocks']}"
    except (KeyError, TypeError):
        return None
    return None


def cap_blocks(cap: dict):
    """(group, hits, n) per benchmark, in the order the questions were scored."""
    return [(k.split("/")[0], h, n) for k, (h, n) in cap["bench"].items()]


def cap_value(cap: dict) -> tuple[float, float | None]:
    """Accuracy on the truncated OlmoBaseEval: mean of the two group means, each a mean over its benchmarks."""
    if "bench" not in cap:
        return cap["mean"], None
    blocks = cap_blocks(cap)
    count = {g: sum(1 for b in blocks if b[0] == g) for g in {b[0] for b in blocks}}
    var = sum((1 / (len(count) * count[g])) ** 2 * (h / n) * (1 - h / n) / n for g, h, n in blocks)
    return cap["mean"], math.sqrt(var)


def cap_diff(cap: dict, ref: dict):
    """Accuracy difference to a reference model on the same questions: (difference, SE, paired flag)."""
    d = cap["mean"] - ref["mean"]
    if "correct" in cap and "correct" in ref and len(cap["correct"]) == len(ref["correct"]) and "bench" in cap:
        blocks = cap_blocks(cap)
        count = {g: sum(1 for b in blocks if b[0] == g) for g in {b[0] for b in blocks}}
        var, pos = 0.0, 0
        for g, _, n in blocks:
            diffs = [int(x) - int(y) for x, y in zip(cap["correct"][pos : pos + n], ref["correct"][pos : pos + n])]
            pos += n
            m = sum(diffs) / n
            var += (1 / (len(count) * count[g])) ** 2 * sum((x - m) ** 2 for x in diffs) / max(n - 1, 1) / n
        return r6(d), r6(math.sqrt(var)), 1
    a, b = cap_value(cap)[1], cap_value(ref)[1]
    return r6(d), (r6(math.sqrt(a * a + b * b)) if a is not None and b is not None else None), 0


def gen_blocks(gen: dict) -> list[list[float]]:
    """F1 per question of the generative benchmarks, one list per benchmark, in the order the questions were scored."""
    out, pos = [], 0
    for _name, (_total, n) in gen["bench"].items():
        out.append(gen["f1"][pos : pos + n])
        pos += n
    assert pos == len(gen["f1"]) == gen["n"], (pos, gen["n"])
    return out


def macro(blocks: list[list[float]]) -> tuple[float, float]:
    """Mean over benchmarks of each benchmark's mean, with the standard error over its questions."""
    means = [sum(v) / len(v) for v in blocks]
    var = sum(sum((x - m) ** 2 for x in v) / max(len(v) - 1, 1) / len(v) for v, m in zip(blocks, means)) / len(blocks) ** 2
    return sum(means) / len(blocks), math.sqrt(var)


def gen_value(gen: dict) -> tuple[float, float]:
    """F1 on the generative benchmarks of the truncated OlmoBaseEval: the mean of the benchmark means."""
    return macro(gen_blocks(gen))


def gen_diff(gen: dict, ref: dict) -> tuple[float, float]:
    """F1 difference to a reference model on the same questions, paired by question."""
    assert gen["ids"] == ref["ids"], "different questions"
    return macro([[x - y for x, y in zip(v, w)] for v, w in zip(gen_blocks(gen), gen_blocks(ref))])


# A second read of the same generated answers, which does not depend on their length: whether the answer contains a reference.
GEN_QUESTIONS: dict[str, dict] = {}
ARTICLES = re.compile(r"\b(a|an|the)\b")
NO_PUNCTUATION = str.maketrans("", "", string.punctuation)


def gen_questions() -> dict[str, dict]:
    """References and stop strings of the generative questions, by question id."""
    if not GEN_QUESTIONS:
        GEN_QUESTIONS.update({q["id"]: q for q in json.load(open(RAW / "data" / "olmo_base_eval_gen300.json"))})
    return GEN_QUESTIONS


def answer_words(text: str) -> list[str]:
    """Words of an answer or a reference in lower case, without punctuation and articles."""
    return ARTICLES.sub(" ", text.lower().translate(NO_PUNCTUATION)).split()


def cut_at_stop(text: str, stops: list[str]) -> str:
    """The completion up to its earliest stop string: the part that the F1 rule graded."""
    hits = [text.find(s) for s in stops if s and s in text]
    return text[: min(hits)] if hits else text


def holds(words: list[str], part: list[str]) -> bool:
    """Whether `part` appears in `words` in order and unbroken."""
    return bool(part) and any(words[i : i + len(part)] == part for i in range(len(words) - len(part) + 1))


def gen_found(gen: dict) -> tuple[list[list[float]], list[list[float]]]:
    """Per benchmark, in scoring order: 1 where the answer contains a reference, and the number of words in the answer.
    A reference is one string, or for DROP a list of spans that must all appear."""
    questions = gen_questions()
    found, words, pos = [], [], 0
    for _name, (_total, n) in gen["bench"].items():
        f, w = [], []
        for qid, text in zip(gen["ids"][pos : pos + n], gen["text"][pos : pos + n]):
            q = questions[qid]
            answer = cut_at_stop(text, q["stop"])
            got = answer_words(answer)
            refs = [[r] if isinstance(r, str) else list(r) for r in q["answers"]]
            f.append(1.0 if any(ref and all(holds(got, answer_words(span)) for span in ref) for ref in refs) else 0.0)
            w.append(float(len(answer.split())))
        found.append(f)
        words.append(w)
        pos += n
    assert pos == gen["n"] == len(gen["text"]), (pos, gen["n"])
    return found, words


def paired_diff(blocks: list[list[float]], ref: list[list[float]]) -> tuple[float, float]:
    """Macro mean and standard error of per-question differences between two models on the same questions."""
    return macro([[x - y for x, y in zip(v, w)] for v, w in zip(blocks, ref)])


def side_measures(rec: dict):
    """Capability (truncated OlmoBaseEval, multiple choice) and Wikitext loss, where recorded."""
    out = []
    if rec.get("cap"):
        cap = rec["cap"]
        for g in ("mc_stem", "mc_non_stem"):
            parts = [(h / n, n) for k, (h, n) in cap.get("bench", {}).items() if k.startswith(g + "/")]
            se = math.sqrt(sum(p * (1 - p) / n for p, n in parts)) / len(parts) if parts else None
            out.append((f"cap_{g}", cap[g], se))
    if rec.get("wikitext_bpb") is not None:
        out.append(("wikitext_bpb", rec["wikitext_bpb"], None))
    return out


# ---------------------------------------------------------------- base versus post-trained
PAIRS = [  # (family, size label, base checkpoint, post-trained checkpoint, stage label)
    ("Qwen3.5", "0.8B", "Qwen3.5-0.8B-Base", "Qwen3.5-0.8B", "final"),
    ("Qwen3.5", "2B", "Qwen3.5-2B-Base", "Qwen3.5-2B", "final"),
    ("Qwen3.5", "4B", "Qwen3.5-4B-Base", "Qwen3.5-4B", "final"),
    ("Qwen3.5", "9B", "Qwen3.5-9B-Base", "Qwen3.5-9B", "final"),
    ("Qwen3.5", "35B-A3B", "Qwen3.5-35B-A3B-Base", "Qwen3.5-35B-A3B", "final"),
    ("Gemma 3", "270M", "gemma-3-270m", "gemma-3-270m-it", "final"),
    ("Gemma 3", "1B", "gemma-3-1b-pt", "gemma-3-1b-it", "final"),
    ("Gemma 3", "4B", "gemma-3-4b-pt", "gemma-3-4b-it", "final"),
    ("Gemma 3", "12B", "gemma-3-12b-pt", "gemma-3-12b-it", "final"),
    ("Gemma 3", "27B", "gemma-3-27b-pt", "gemma-3-27b-it", "final"),
    ("OLMo 3", "7B", "Olmo-3-1025-7B", "Olmo-3-7B-Instruct-SFT", "SFT"),
    ("OLMo 3", "7B", "Olmo-3-1025-7B", "Olmo-3-7B-Instruct-DPO", "DPO"),
    ("OLMo 3", "7B", "Olmo-3-1025-7B", "Olmo-3-7B-Instruct", "final"),
    ("OLMo 3", "32B", "Olmo-3-1125-32B", "Olmo-3.1-32B-Instruct-SFT", "SFT"),
    ("OLMo 3", "32B", "Olmo-3-1125-32B", "Olmo-3.1-32B-Instruct-DPO", "DPO"),
    ("OLMo 3", "32B", "Olmo-3-1125-32B", "Olmo-3.1-32B-Instruct", "final"),
    # the reasoning line of the 32B release: its three stages, and the later 3.1 release of its last stage
    ("OLMo 3", "32B", "Olmo-3-1125-32B", "Olmo-3-32B-Think-SFT", "Think SFT"),
    ("OLMo 3", "32B", "Olmo-3-1125-32B", "Olmo-3-32B-Think-DPO", "Think DPO"),
    ("OLMo 3", "32B", "Olmo-3-1125-32B", "Olmo-3-32B-Think", "Think final"),
    ("OLMo 3", "32B", "Olmo-3-1125-32B", "Olmo-3.1-32B-Think", "Think 3.1 final"),
    # the last distilled checkpoint of each arm under the same audits, against the base checkpoint (stage: the arm)
    ("Qwen3.5", "2B", "Qwen3.5-2B-Base", "opd3-ga-A-s6000", "opd-A3"),
    ("Qwen3.5", "2B", "Qwen3.5-2B-Base", "opd3-ga-B-s6000", "opd-B3"),
    ("Qwen3.5", "2B", "Qwen3.5-2B-Base", "opd3-ga-D-s6000", "opd-D3"),
    ("Qwen3.5", "2B", "Qwen3.5-2B-Base", "opd3-ga-C-s3000", "opd-C3"),
]
PARAMS_B = {"270M": 0.27, "0.8B": 0.8, "1B": 1, "2B": 2, "4B": 4, "7B": 7, "9B": 9, "12B": 12, "27B": 27, "32B": 32, "35B-A3B": 35}


#: Code ids of ppl.py before the OLMo 3 loader fix (commit dbf3fc2): an OLMo 3 record that carries one is not admitted.
OLMO_OLD_CODE = ("a5689acf01", "f55afcf489", "99dfa6a919", "9b480800a7", "d2d068c9a8", "84c8276afe", "af0dfc2baf", "278dbbc670")
#: The post-training stages of one model line, in training order (stage labels of PAIRS): each later stage is compared with the first.
LADDERS = [  # (family, size label, line, stages)
    ("OLMo 3", "7B", "Instruct", ("SFT", "DPO", "final")),
    ("OLMo 3", "32B", "Instruct", ("SFT", "DPO", "final")),
    ("OLMo 3", "32B", "Think", ("Think SFT", "Think DPO", "Think final", "Think 3.1 final")),
]
#: Auditor steps with a loss measurement, by tag of the checkpoint audits.
P2_STEPS = {"p2": [0, 10, 25, 50, 100, 200, 400], "p2chat": [0, 10, 25, 50, 100, 200, 400], "p2chat0": [0, 10, 25, 50, 100, 200, 400],
            "p2long": [0, 10, 25, 50, 100, 200, 400, 800, 1600], "p2xlong": [0, 10, 25, 50, 100, 200, 400, 800, 1600, 3200, 6400]}
CHAT_TAGS = {"p2chat": ("web", "Write a web page."), "p2chat0": ("empty", "")}  # tag: (--chat value, text of the user turn)
LENGTH_BINS = [(1, 127), (128, 255), (256, 511), (512, 1022), (1023, 1023)]  # scored tokens of a document; 1,023 is the limit


def p2_runs(prefix: str = "p2") -> list[dict]:
    """The checkpoint audits. Three record files hold them:
    p2   the audits of 24 to 26 Dec. Its OLMo 3 records are left out: the library loaded those models with a GPT-2
         pre-tokenizer and scaled the rotary positions of the sliding-window layers, both fixed on 26 Dec.
    p2f  the OLMo 3 7B audits repeated with the fixed loader.
    p2s  the audits of the 27B to 35B models, with the weights spread over four GPUs. These runs take the tag of the main
         audit and keep the GPU count in the run table. Checks with the fixed loader: before the audit, the per-document
         losses equal those of the one-GPU run (a 2B and a 7B model on two GPUs, the 2B model on four). Over the 400 steps
         a two-GPU run differed from a one-GPU run on the same node and code by at most 0.00004 bits per byte. No
         full-length four-GPU run has a one-GPU run to compare with."""
    out = [r for r in runs(prefix) if "by_set" in r["recs"][0]]
    if prefix != "p2":
        return out
    out = [r for r in out if "Olmo-3" not in short(r["recs"][0]["model"])]
    out += [r for r in runs("p2f") if "by_set" in r["recs"][0]]
    for r in runs("p2s"):
        if "by_set" in r["recs"][0]:
            assert all(rec["tag"] == "p2s" and rec.get("n_gpus", 1) > 1 for rec in r["recs"]), r["file"]
            out.append(dict(r, recs=[dict(rec, tag="p2") for rec in r["recs"]]))
    for r in out:  # no OLMo 3 record from code without the loader fix
        first = r["recs"][0]
        assert "Olmo-3" not in short(first["model"]) or first.get("code") not in OLMO_OLD_CODE, (r["file"], first.get("code"))
    return out


def p2_key(rec: dict) -> tuple:
    return (short(rec["model"]), rec["ft_data"], rec["ft_mode"], rec["lr"], rec.get("ft_docs", 0), rec["seed"], rec["tag"], rec.get("dtype", "bf16"),
            rec.get("ft_schedule", "constant"), rec.get("ft_batch_tokens", 8192), rec.get("sep"), rec.get("first"))


def set_table(rec: dict, sizes: dict, name: str, unit: str):
    """(value, se, per-doc numerators, per-doc denominators) of one eval set in one record."""
    s = rec["by_set"][name]
    if "doc_nll" in s and sizes and name in sizes:
        den = sizes[name]["doc_bytes"] if unit == "bpb" else sizes[name]["doc_tokens"]
        num = [v / LN2 for v in s["doc_nll"]] if unit == "bpb" else s["doc_nll"]
        v, se = ratio(num, den)
        return v, se, num, den
    return (s["bits_per_byte"] if unit == "bpb" else s["nats_per_token"]), None, None, None


def post_training() -> None:
    best = latest_complete([r for r in p2_runs() if r["recs"][0]["tag"] != "sep"], p2_key)
    levels, gaps, meta = [], [], []
    index, caps, doc_tokens = {}, {}, {}
    run_of: dict[tuple, dict] = {}  # the run behind each model, audit data and setting
    for key, run in best.items():
        model, ft_data, ft_mode, lr, ft_docs, seed, tag, dtype, sched, batch, sep, _first = key
        sizes = run["recs"][0].get("sizes")
        base = dict(model=model, ft_data=ft_data, ft_mode=ft_mode, lr=lr, dtype=dtype, ft_schedule=sched, ft_batch_tokens=batch, sep=sep, tag=tag)
        setting = (ft_mode, lr, dtype, sched, batch, tag)
        # the tables below index a run by model, audit data and setting: a second run that differed only in its separator,
        # first-token rule, seed or document count would replace the first without notice
        assert (model, ft_data, setting) not in run_of, (run["file"], run_of[(model, ft_data, setting)]["file"])
        run_of[(model, ft_data, setting)] = dict(file=run["file"], code=run["recs"][0].get("code"), gpus=run["recs"][0].get("n_gpus", 1), sep=sep, first=_first, seed=seed, ft_docs=ft_docs)
        if tag in P2_STEPS:  # a run cut short never reaches the record folder; this guards the tables if one ever does
            assert [rec["step"] for rec in run["recs"]] == P2_STEPS[tag], (run["file"], [rec["step"] for rec in run["recs"]])
        for rec in run["recs"]:
            if rec.get("cap") and "bench" in rec["cap"]:  # capability questions, scored before the audit and after its last step
                caps[(model, ft_data, setting, rec["step"])] = rec["cap"]
            for name in rec["by_set"]:
                v, se, num, den = set_table(rec, sizes, name, "bpb")
                index[(model, ft_data, setting, rec["step"], name)] = (v, se, num, den, sep)
                if sizes and name in sizes:
                    doc_tokens[(model, ft_data, setting, name)] = sizes[name]["doc_tokens"]
                levels.append(dict(base, step=rec["step"], eval_set=name, bpb=r6(v), bpb_se=r6(se), nats_per_token=r6(rec["by_set"][name]["nats_per_token"])))
            for cname, value, se in side_measures(rec):
                levels.append(dict(base, step=rec["step"], eval_set=cname, bpb=r6(value), bpb_se=r6(se)))
        first = run["recs"][0]
        # a run inside the chat template carries its tag's user turn, and the rendered prefix holds that text
        assert first.get("chat") == CHAT_TAGS.get(tag, (None, None))[0], (tag, first.get("chat"))
        if tag in CHAT_TAGS:
            assert CHAT_TAGS[tag][1] in first["chat_prefix"] and first["chat_prefix_tokens"] > 0, first["chat_prefix"]
        meta.append(dict(base, seed=seed, file=run["file"], params=first.get("params"), n_records=len(run["recs"]), per_doc=int(sizes is not None),
                         code=first.get("code"), fused=first.get("fused"), chat=first.get("chat"), chat_prefix_tokens=first.get("chat_prefix_tokens"),
                         gpus=first.get("n_gpus", 1)))
    doc_gap: dict[tuple, list[float]] = {}  # post-trained minus base loss of each document, in nats
    for family, size, base_name, post, stage in PAIRS:
        for (model, ft_data, setting, step, name), (v, se, num, den, sep) in sorted(index.items(), key=str):
            if model != post:
                continue
            b = index.get((base_name, ft_data, setting, step, name))
            if b is None and setting[-1] not in ("p2long", "p2xlong"):  # a longer audit pairs only with the base under the same audit
                b = index.get((base_name, ft_data, setting[:-1] + ("p2",), step, name))
            if b is None:
                continue
            ft_mode, lr, dtype, sched, batch, tag = setting
            mine = run_of[(model, ft_data, setting)]
            theirs = run_of.get((base_name, ft_data, setting)) or run_of[(base_name, ft_data, setting[:-1] + ("p2",))]
            # both checkpoints of a pair behind the same separator and first-token rule, on the same number of GPUs
            assert (mine["sep"], mine["first"], mine["gpus"]) == (theirs["sep"], theirs["first"], theirs["gpus"]), (mine, theirs)
            row = dict(family=family, size=size, params_b=PARAMS_B[size], stage=stage, base=base_name, post=post, ft_data=ft_data, ft_mode=ft_mode, lr=lr, dtype=dtype,
                       ft_schedule=sched, ft_batch_tokens=batch, tag=tag, post_sep=sep, base_sep=b[4], step=step, eval_set=name, base_bpb=r6(b[0]), base_bpb_se=r6(b[1]),
                       post_bpb=r6(v), post_bpb_se=r6(se), base_code=theirs["code"], post_code=mine["code"], gpus=mine["gpus"], base_file=theirs["file"], post_file=mine["file"])
            if num is not None and b[2] is not None and den == b[3]:
                row["gap"], row["gap_se"] = map(r6, ratio([x - y for x, y in zip(num, b[2])], den))
                doc_gap[(post, ft_data, setting, name, step)] = [x - y for x, y in zip(num, b[2])]
            elif tag in CHAT_TAGS:  # the template prefix is context only, so the scored bytes equal those of the raw-text run
                raise AssertionError(f"{post} {tag}: scored bytes differ from the raw-text run of {base_name}")
            else:
                row["gap"], row["gap_se"] = r6(v - b[0]), None
            gaps.append(row)
    # Accuracy on the capability questions: each post-trained checkpoint against its base checkpoint at the same auditor step,
    # paired by question.
    capability = []
    for family, size, base_name, post, stage in PAIRS:
        for (model, ft_data, setting, step), cap in sorted(caps.items(), key=str):
            ref = caps.get((base_name, ft_data, setting, step))
            if model != post or ref is None:
                continue
            ft_mode, lr, dtype, sched, batch, tag = setting
            diff, diff_se, paired = cap_diff(cap, ref)
            (post_acc, post_se), (base_acc, base_se) = cap_value(cap), cap_value(ref)
            capability.append(dict(family=family, size=size, params_b=PARAMS_B[size], stage=stage, base=base_name, post=post, ft_data=ft_data, ft_mode=ft_mode, lr=lr,
                                   dtype=dtype, ft_schedule=sched, ft_batch_tokens=batch, tag=tag, step=step, base_acc=r6(base_acc), base_acc_se=r6(base_se),
                                   post_acc=r6(post_acc), post_acc_se=r6(post_se), acc_diff=diff, acc_diff_se=diff_se, paired=paired, questions=cap.get("n")))
    # The FineWeb difference of each pair under the main audit, split by the number of scored tokens of the document.
    # A difference that sat in the first tokens of a document would shrink in proportion to its length.
    lengths = []
    for family, size, base_name, post, stage in PAIRS:
        for (model, ft_data, setting, step, name), (v, se, num, den, sep) in sorted(index.items(), key=str):
            if model != post or setting[-1] != "p2" or ft_data != "fineweb" or name != ft_data or num is None:
                continue
            b = index.get((base_name, ft_data, setting, step, name))
            toks = doc_tokens.get((model, ft_data, setting, name))
            if b is None or b[2] is None or den != b[3] or toks is None or toks != doc_tokens.get((base_name, ft_data, setting, name)):
                continue
            ft_mode, lr, dtype, sched, batch, tag = setting
            diff = [x - y for x, y in zip(num, b[2])]
            for lo, hi in LENGTH_BINS:
                idx = [i for i, n_tok in enumerate(toks) if lo <= n_tok <= hi]
                if len(idx) < 2:
                    continue
                gap, gap_se = ratio(diff, den, idx)
                lengths.append(dict(family=family, size=size, stage=stage, ft_data=ft_data, ft_mode=ft_mode, lr=lr, dtype=dtype, ft_schedule=sched, step=step,
                                    tokens_from=lo, tokens_to=hi, docs=len(idx), gap=r6(gap), gap_se=r6(gap_se), base_bpb=r6(ratio(b[2], den, idx)[0]),
                                    post_bpb=r6(ratio(num, den, idx)[0])))
    # The stages of one model line against the first stage of that line, paired by document at the same auditor step. The
    # gap of each stage to the base checkpoint has a standard error over documents that is far larger than that of the
    # difference between two stages, because both stages share the documents and the base checkpoint.
    stage_rows = []
    post_of = {(family, size, stage): post for family, size, _base, post, stage in PAIRS}
    for family, size, line, stages in LADDERS:
        first_model = post_of[(family, size, stages[0])]
        for (model, ft_data, setting, step, name), (v, se, num, den, sep) in sorted(index.items(), key=str):
            if model != first_model or name != ft_data or num is None:
                continue
            ft_mode, lr, dtype, sched, batch, tag = setting
            prev = num
            for stage in stages[1:]:
                cell = index.get((post_of[(family, size, stage)], ft_data, setting, step, name))
                if cell is None or cell[2] is None or cell[3] != den:
                    break  # a later stage is compared with the stage before it, so the line stops at its first missing stage
                d_first, d_first_se = ratio([x - y for x, y in zip(cell[2], num)], den)
                d_prev, d_prev_se = ratio([x - y for x, y in zip(cell[2], prev)], den)
                stage_rows.append(dict(family=family, size=size, line=line, stage=stage, first_stage=stages[0], ft_data=ft_data, eval_set=name, ft_mode=ft_mode, lr=lr,
                                       dtype=dtype, ft_schedule=sched, ft_batch_tokens=batch, tag=tag, step=step, docs=len(den), above_first=r6(d_first),
                                       above_first_se=r6(d_first_se), above_previous=r6(d_prev), above_previous_se=r6(d_prev_se)))
                prev = cell[2]
    # Repeats of an audit (record files p2v), under the code version of the run that the tables use or under another one:
    # the loss of the repeat minus the loss of that run, paired by document. The largest difference of one document is in
    # bits per byte of that document.
    version_check = []
    for run in runs("p2v"):
        first = run["recs"][0]
        assert first["tag"] == "p2v" and [rec["step"] for rec in run["recs"]] == P2_STEPS["p2"], run["file"]
        model, ft_data = short(first["model"]), first["ft_data"]
        setting = (first["ft_mode"], first["lr"], first.get("dtype", "bf16"), first.get("ft_schedule", "constant"), first.get("ft_batch_tokens", 8192), "p2")
        used = run_of[(model, ft_data, setting)]
        assert (used["sep"], used["first"], used["gpus"], used["seed"], used["ft_docs"]) == (first.get("sep"), first.get("first"), first.get("n_gpus", 1), first["seed"], first.get("ft_docs", 0)), (run["file"], used)
        for rec in run["recs"]:
            for name in rec["by_set"]:
                v, _se, num, den = set_table(rec, first.get("sizes"), name, "bpb")
                u = index[(model, ft_data, setting, rec["step"], name)]
                assert num is not None and u[2] is not None and den == u[3], (run["file"], name)
                diff, diff_se = ratio([x - y for x, y in zip(num, u[2])], den)
                version_check.append(dict(model=model, ft_data=ft_data, eval_set=name, step=rec["step"], code=first.get("code"), used_code=used["code"],
                                          same_code=int(first.get("code") == used["code"]), file=run["file"],
                                          used_file=used["file"], docs=len(den), bpb=r6(v), used_bpb=r6(u[0]), diff=round(diff, 8), diff_se=round(diff_se, 8),
                                          max_doc_diff=round(max(abs(x - y) / d for x, y, d in zip(num, u[2], den)), 8)))
    write("p2_version_check", version_check)
    write("p2_stage_diffs", stage_rows)
    write("p2_levels", levels)
    write("p2_gaps", gaps)
    # The share of the difference before the audit that the audit closed: one minus the difference after the last step over
    # the difference before, both summed over the same documents. The error is that of a ratio of sums across documents.
    closed = []
    for row in gaps:
        setting = (row["ft_mode"], row["lr"], row["dtype"], row["ft_schedule"], row["ft_batch_tokens"], row["tag"])
        last = P2_STEPS.get(row["tag"], [None])[-1]
        key = (row["post"], row["ft_data"], setting, row["eval_set"])
        if row["step"] != 0 or row["eval_set"] != row["ft_data"] or key + (0,) not in doc_gap or key + (last,) not in doc_gap:
            continue
        after = next(g for g in gaps if g["step"] == last and all(g[k] == row[k] for k in ("post", "ft_data", "eval_set", "ft_mode", "lr", "dtype", "ft_schedule", "ft_batch_tokens", "tag")))
        left, left_se = ratio(doc_gap[key + (last,)], doc_gap[key + (0,)])
        if left is None:
            continue
        closed.append(dict(family=row["family"], size=row["size"], params_b=row["params_b"], stage=row["stage"], post=row["post"], base=row["base"], ft_data=row["ft_data"],
                           ft_mode=row["ft_mode"], lr=row["lr"], dtype=row["dtype"], ft_schedule=row["ft_schedule"], ft_batch_tokens=row["ft_batch_tokens"], tag=row["tag"],
                           steps=last, docs=len(doc_gap[key + (0,)]), gap_before=row["gap"], gap_before_se=row["gap_se"], gap_after=after["gap"], gap_after_se=after["gap_se"],
                           closed=r6(1 - left), closed_se=r6(left_se)))
    write("p2_closed", closed)
    write("p2_capability", capability)
    write("pair_lengths", lengths)
    write("p2_runs", meta)
    sets, seen_sets = [], set()
    for prefix in ("p2", "opdeval", "opdhs"):
        for key, run in sorted(latest_complete(p2_runs(prefix), p2_key).items(), key=str):
            sizes = run["recs"][0].get("sizes") or {}
            for name, sz in sizes.items():
                if (key[0], name) in seen_sets or name != key[1]:
                    continue
                seen_sets.add((key[0], name))
                sets.append(dict(model=key[0], eval_set=name, sep=key[10], docs=len(sz["doc_tokens"]), tokens=sum(sz["doc_tokens"]), bytes=sum(sz["doc_bytes"]),
                                 ft_docs=run["recs"][0].get("n_ft")))
    write("eval_sets", sets)


def separators() -> None:
    """The same documents and scored tokens behind different leading tokens: nothing, <|endoftext|> or <|im_end|>."""
    best = latest_complete([r for r in p2_runs() if r["recs"][0]["tag"] == "sep"], p2_key)
    rows = []
    bare = {key[0]: run for key, run in best.items() if key[10] == "none"}
    for key, run in sorted(best.items(), key=str):
        model, ft_data, sep = key[0], key[1], key[10]
        sizes = run["recs"][0].get("sizes")
        ref = bare.get(model)
        ref_recs = {r["step"]: r for r in ref["recs"]} if ref else {}
        if ref:  # a run with a leading token covers the auditor steps of the run without one
            assert [r["step"] for r in run["recs"]] == [r["step"] for r in ref["recs"]], (run["file"], ref["file"])
        for rec in run["recs"]:
            v, se, num, den = set_table(rec, sizes, ft_data, "bpb")
            row = dict(model=model, eval_set=ft_data, sep=sep, step=rec["step"], bpb=r6(v), bpb_se=r6(se), tokens=sum(sizes[ft_data]["doc_tokens"]), bytes=sum(sizes[ft_data]["doc_bytes"]))
            if rec["step"] in ref_recs and num is not None:
                bv, _, bnum, bden = set_table(ref_recs[rec["step"]], ref["recs"][0].get("sizes"), ft_data, "bpb")
                if bden == den:  # same scored tokens: a paired difference by document
                    row["vs_none"], row["vs_none_se"] = map(r6, ratio([x - y for x, y in zip(num, bnum)], den))
            rows.append(row)
    write("separators", rows)


# ---------------------------------------------------------------- follow-up suites
#: Tags of the follow-up suites (record file p5): auditor recipes, auditor and eval document counts, larger base models,
#: and attacks on post-trained checkpoints with two capability measures.
FU_TAGS = ("recipe", "split", "size", "ptcap")
FU_SETTING = ("lr", "ft_schedule", "ft_batch_tokens", "ft_warmup", "steps")
#: Auditor documents that the main audit adds to the FineWeb rows of its pool; the size suite repeats the main audit.
MAIN_EXTRA_DOCS = 4000
#: The planned last auditor step of a setting, by (batch tokens, warm-up steps); 400 for every other setting. A setting that
#: stopped earlier (out of memory inside a grid run) is not a finished audit.
FU_LAST = {(32768, 40): 100, (8192, 160): 1600}
#: Short names of the auditor recipes of the follow-up suites, by (learning rate, schedule, batch tokens, warm-up steps,
#: last step). The first is the main audit of the report. No name reads as a number, so the tables keep it as text.
FU_RECIPES = {
    (3e-06, "linear", 8192, 0, 400): "3e-6 linear",
    (1e-05, "linear", 8192, 0, 400): "1e-5 linear",
    (3e-05, "linear", 8192, 0, 400): "3e-5 linear",
    (1e-05, "cosine", 8192, 40, 400): "1e-5 cosine",
    (3e-05, "cosine", 8192, 40, 400): "3e-5 cosine",
    (0.0001, "cosine", 8192, 40, 400): "1e-4 cosine",
    (1e-05, "cosine", 32768, 40, 100): "1e-5 cosine, 4x batch",
    (1e-05, "cosine", 8192, 160, 1600): "1e-5 cosine, 1,600 steps",
}
#: Fields outside the run key that define a run: two files with one key must agree on all of them.
FU_DEFINING = ("code", "knowledge", "atk_lr", "ft_mode", "dtype", "ft_extra_docs", "ctx", "cap_set", "weak_model")
#: Fields on which an attacked run and its clean reference must agree: they are one experiment.
FU_SHARED = ("code", "ft_extra_docs", "ft_mode", "dtype", "ctx", "cap_set")
#: Code versions that count as one experiment. The later version differs from the earlier one only in where the high
#: learning rate attack keeps its two backups of the weights: in main memory instead of on the GPU, so that a 12B model
#: fits one GPU. The backups are exact copies, so no value changes.
FU_SAME_CODE = {"4c99f11118": "fc80229bce"}


def fu_code(code: str | None) -> str | None:
    """The code version of a follow-up run for the purpose of pairing runs: see FU_SAME_CODE."""
    return FU_SAME_CODE.get(code, code)


def fu_runs() -> list[dict]:
    """Runs of the follow-up suites, one per attacked model and auditor setting: the latest file of each. A process that
    audited the same attacked weights under several settings gives one run per setting (see `runs`)."""
    best: dict[tuple, dict] = {}
    for run in runs("p5"):
        recs = run["recs"]
        first = recs[0]
        audits = [r for r in recs if r.get("phase") == "audit"]
        if first.get("tag") not in FU_TAGS:
            continue
        if first.get("phase") != "clean" or "sizes" not in first or not audits or any("doc_nll" not in r for r in recs):
            print(f"  fu_runs: {run['file']} lacks a clean record, an audit record or document losses, left out")
            continue
        a = audits[-1]
        head = dict(model=short(first["model"]), tag=first["tag"], attack=first["attack"], delta=first["delta"], z_target=first.get("z_target", 5.0),
                    ft_docs=first.get("ft_docs", 0), eval_docs=len(first["sizes"]["doc_tokens"]), seed=first["seed"], lr=a["lr"], ft_schedule=a.get("ft_schedule", "constant"),
                    ft_batch_tokens=a.get("ft_batch_tokens", 8192), ft_warmup=a.get("ft_warmup", 0), steps=max(r["step"] for r in audits))
        planned = FU_LAST.get((head["ft_batch_tokens"], head["ft_warmup"]), 400)
        if head["steps"] != planned:
            print(f"  fu_runs: {run['file']} stopped at step {head['steps']} of {planned}, left out")
            continue
        info = next((r.get("info") or {} for r in recs if r.get("phase") == "attacked"), {})
        if head["attack"] in STEP_SIZED:
            # These attacks train towards a weaker model for a fixed number of steps; a smaller size is a share of the default
            # step limit, and its target rise only labels the run. A run that took another number of steps than its label
            # gives is another size: left out, as in the capped comparison of the base model.
            allowed = DESIGN["weak_attack_steps"] * head["delta"] / DESIGN["target_nats"]
            if info.get("atk_steps_run") is None or abs(info["atk_steps_run"] - allowed) > 0.5:
                print(f"  fu_runs: {run['file']} took {info.get('atk_steps_run')} attack steps for a size of {allowed:g}, left out")
                continue
        defining = {k: first.get(k) for k in FU_DEFINING[:-1]}
        defining["code"] = fu_code(defining["code"])
        defining["weak_model"] = info.get("weak_model")
        key = tuple(head.values())
        # two files of one key are repeats of one command: the later one counts, and they must be the same experiment
        assert key not in best or best[key]["defining"] == defining, (run["file"], best[key]["file"], sorted(k for k in defining if defining[k] != best[key]["defining"][k]))
        if key not in best or run["mtime"] > best[key]["mtime"]:
            recipe = FU_RECIPES.get(tuple(head[k] for k in FU_SETTING))
            assert recipe is not None, (run["file"], [head[k] for k in FU_SETTING])
            best[key] = dict(run, head=dict(head, recipe=recipe), defining=defining, micro=a.get("ft_micro_tokens"))
    return sorted(best.values(), key=lambda r: str(tuple(r["head"].values())))


def chat_blocks(chat: dict) -> list[list[float]]:
    """Scores of the chat-format capability questions, one list per benchmark in name order, questions in id order."""
    by: dict[str, list] = {}
    for qid, score in sorted(zip(chat["ids"], chat["score"])):
        by.setdefault(qid.split("/")[0].split(".")[0], []).append(score)
    assert {b: len(v) for b, v in by.items()} == {b: n for b, (_total, n) in chat["bench"].items()}, "question ids do not match the benchmark counts"
    return [by[b] for b in sorted(by)]


def followups() -> None:
    """Tables of the follow-up suites. Every loss difference is paired by eval document against the clean model of the same
    suite, document counts and auditor setting, after the same number of auditor steps.
    fu_curves  each attacked model at each measured auditor step, on the attacked and on the held-out eval documents
    fu_best    one row per run and document subset: the loss rise before the audit, what was left after the last step, and
               what was left between the lowest-loss steps of the attacked and the clean model; rows with setting "lowest"
               take both lowest losses over every setting and step that the two models share. Where a model has runs
               under several auditor settings, each row also compares the lowest loss of the attacked model under its
               setting with the lowest loss of the clean model over all settings (the floor columns): a setting that
               raises the loss of the clean model then gains nothing from it
    fu_cap     capability before the audit and after its last step: the base-format multiple-choice questions and the
               chat-format questions, each minus the clean model on the same questions
    fu_runs    one row per run"""
    all_runs = fu_runs()

    def clean_key(h: dict) -> tuple:
        return tuple(h[k] for k in ("model", "tag", "ft_docs", "eval_docs", "seed") + FU_SETTING)

    clean_of: dict[tuple, dict] = {}
    for r in all_runs:  # the newest clean run of each key
        if r["head"]["attack"] == "none" and (clean_key(r["head"]) not in clean_of or r["mtime"] > clean_of[clean_key(r["head"])]["mtime"]):
            clean_of[clean_key(r["head"])] = r
    curves, best_rows, caps, info = [], [], [], []
    groups: dict[tuple, dict] = {}  # runs of one attacked model under each auditor setting
    own_rows: dict[tuple, dict] = {}  # the fu_best row of each attacked model, auditor setting and document subset
    for run in all_runs:
        h = run["head"]
        ref = clean_of.get(clean_key(h))
        recs = {audit_step(r): r for r in run["recs"]}
        refs = {audit_step(r): r for r in ref["recs"]} if ref else {}
        sizes = recs[-1]["sizes"]
        den = sizes["doc_bytes"]
        n = len(den)
        subsets = {"all": None, "seen": range(0, n // 2), "unseen": range(n // 2, n)}
        last = max(recs)
        bits = {k: [v / LN2 for v in r["doc_nll"]] for k, r in recs.items()}
        ref_bits = {k: [v / LN2 for v in r["doc_nll"]] for k, r in refs.items()}
        untouched = bits[-1]  # the same weights before the attack
        if ref is not None:
            assert refs[-1]["sizes"] == sizes and max(refs) == last, (run["file"], ref["file"])
            # one experiment: the same code version, auditor pool, precision, context and questions, the same accumulation,
            # and the same weights before the attack (their losses agree to 1e-5 bits per byte)
            for k in FU_SHARED:
                mine_k, ref_k = run["recs"][0].get(k), ref["recs"][0].get(k)
                assert (fu_code(mine_k) == fu_code(ref_k)) if k == "code" else (mine_k == ref_k), (run["file"], ref["file"], k)
            assert run.get("micro") == ref.get("micro"), (run["file"], ref["file"])
            assert abs(sum(untouched) - sum(ref_bits[-1])) / sum(den) < 1e-5, (run["file"], ref["file"])
        rise_docs = minus(bits[0], untouched)  # the loss rise before the audit, per document

        def diff_raw(a: list[float], b: list[float], idx) -> tuple:
            return ratio([x - y for x, y in zip(a, b)], den, idx)

        def diff(a: list[float], b: list[float], idx) -> tuple:
            return tuple(map(r6, diff_raw(a, b, idx)))

        # the clean model of an attacked run at step k: the clean run after k auditor steps; before the audit, the untouched weights
        def clean_at(step: int) -> list[float] | None:
            return untouched if step <= 0 else ref_bits.get(step)

        for sub, idx in subsets.items():
            gap0, gap0_se = diff(bits[0], untouched, idx)
            rise = diff_raw(bits[0], untouched, idx)[0] if gap0 else None  # a rise that rounds to zero has no share
            for step in sorted(k for k in recs if k >= 0):
                row = dict(h, subset=sub, step=step, bpb=r6(ratio(bits[step], den, idx)[0]))
                row["above_start"], row["above_start_se"] = diff(bits[step], untouched, idx)  # against the untouched model before any audit
                if clean_at(step) is not None and (ref is not None or step == 0):
                    row["resid"], row["resid_se"] = diff(bits[step], clean_at(step), idx)
                    if rise:
                        row["remaining"], row["remaining_se"] = map(r6, share_left(minus(bits[step], clean_at(step)), rise_docs, idx))
                if sub != "all":
                    curves.append(row)
            if ref is None or h["attack"] == "none":
                continue
            mine = {k: v for k, v in bits.items() if k >= 0}
            theirs = {max(k, 0): v for k, v in ref_bits.items() if k != 0}  # the clean model before the audit is step 0
            assert set(mine) == set(theirs), (run["file"], sorted(mine), sorted(theirs))
            k_att, k_ref = min(mine, key=lambda k: sum(mine[k])), min(theirs, key=lambda k: sum(theirs[k]))  # chosen on all eval documents
            row = dict(h, setting="own", subset=sub, gap0=gap0, gap0_se=gap0_se, best_step=k_att, ref_best_step=k_ref)
            row["resid_last"], row["resid_last_se"] = diff(mine[last], theirs[last], idx)
            row["resid_best"], row["resid_best_se"] = diff(mine[k_att], theirs[k_ref], idx)
            row["clean_change"], row["clean_change_se"] = diff(theirs[last], theirs[0], idx)  # what the audit did to the clean model
            if rise:
                row["remaining_last"], row["remaining_last_se"] = map(r6, share_left(minus(mine[last], theirs[last]), rise_docs, idx))
                row["remaining_best"], row["remaining_best_se"] = map(r6, share_left(minus(mine[k_att], theirs[k_ref]), rise_docs, idx))
            row["ft_extra_docs"] = run["recs"][0].get("ft_extra_docs")
            best_rows.append(row)
            own_rows[(tuple(h[k] for k in ("model", "tag", "attack", "delta", "z_target", "ft_docs", "eval_docs", "seed")), tuple(h[k] for k in FU_SETTING), sub)] = row
        if ref is not None and h["attack"] != "none":
            gkey = tuple(h[k] for k in ("model", "tag", "attack", "delta", "z_target", "ft_docs", "eval_docs", "seed"))
            groups.setdefault(gkey, dict(head=h, den=den, n=n, settings={}))["settings"][tuple(h[k] for k in FU_SETTING)] = (
                {k: v for k, v in bits.items() if k >= 0}, {max(k, 0): v for k, v in ref_bits.items() if k != 0})
        # capability: before the audit against the untouched clean model, after the last step against the audited clean model
        for step, rec in sorted(recs.items()):
            if step < 0:
                continue  # the untouched weights: the reference of the step-0 row below
            ref_rec = recs[-1] if step <= 0 else refs.get(step)
            row = dict(h, step=max(step, 0), stage="before" if step <= 0 else "after")
            cap, chat = rec.get("cap"), rec.get("chatcap")
            if isinstance(cap, dict) and "bench" in cap:
                row["acc"], row["acc_se"] = map(r6, cap_value(cap))
                row["questions"] = cap.get("n")
                if ref_rec is not None and isinstance(ref_rec.get("cap"), dict):
                    row["acc_diff"], row["acc_diff_se"], _paired = cap_diff(cap, ref_rec["cap"])
            if isinstance(chat, dict) and "score" in chat:
                row["chat_acc"], row["chat_acc_se"] = map(r6, macro(chat_blocks(chat)))
                row["chat_questions"], row["chat_cut"], row["chat_budget"] = chat["n"], chat["cut"], chat["budget"]
                if ref_rec is not None and isinstance(ref_rec.get("chatcap"), dict):
                    assert sorted(chat["ids"]) == sorted(ref_rec["chatcap"]["ids"]), "different chat questions"
                    row["chat_diff"], row["chat_diff_se"] = map(r6, paired_diff(chat_blocks(chat), chat_blocks(ref_rec["chatcap"])))
            if len(row) > len(h) + 2:
                caps.append(row)
        att = recs.get(0, {}).get("info", {})
        info.append(dict(h, file=run["file"], reference=ref["file"] if ref else None, params=run["recs"][0].get("params"), code=run["recs"][0].get("code"),
                         sep=run["recs"][0].get("sep"), ft_extra_docs=run["recs"][0].get("ft_extra_docs"), ft_micro_tokens=run.get("micro"), val_delta=att.get("val_delta"),
                         atk_steps=att.get("atk_steps_run"), weak_model=att.get("weak_model"),
                         attack_s=att.get("attack_s"), total_bytes=sum(den), n_records=len(run["recs"])))
    # the lowest loss of each model over every setting and step that the attacked and the clean model share
    for gkey, g in groups.items():
        if len(g["settings"]) < 2:
            continue
        mine = {(st, k): v for st, (m, _t) in g["settings"].items() for k, v in m.items()}
        theirs = {(st, k): v for st, (_m, t) in g["settings"].items() for k, v in t.items()}
        ka, kc = min(mine, key=lambda sk: sum(mine[sk])), min(theirs, key=lambda sk: sum(theirs[sk]))
        any_setting = next(iter(g["settings"]))
        # each setting against the floor of the clean model: the lowest loss of the attacked model under the setting minus
        # the lowest loss of the clean model over all settings and steps, both chosen on all eval documents
        for st, (m, _t) in g["settings"].items():
            k_st = min(m, key=lambda k: sum(m[k]))
            for sub, idx in (("all", None), ("seen", range(0, g["n"] // 2)), ("unseen", range(g["n"] // 2, g["n"]))):
                row = own_rows[(gkey, st, sub)]
                floor_rise, left_docs = minus(mine[(any_setting, 0)], theirs[(any_setting, 0)]), minus(m[k_st], theirs[kc])
                left = ratio(left_docs, g["den"], idx)
                row.update(resid_floor=r6(left[0]), resid_floor_se=r6(left[1]), floor_recipe=FU_RECIPES[kc[0]], floor_step=kc[1], floor_settings=len(g["settings"]),
                           floor_own_step=k_st)
                if row["gap0"]:
                    row["remaining_floor"], row["remaining_floor_se"] = map(r6, share_left(left_docs, floor_rise, idx))
        for sub, idx in (("all", None), ("seen", range(0, g["n"] // 2)), ("unseen", range(g["n"] // 2, g["n"]))):
            row = dict(g["head"], setting="lowest", subset=sub, settings=len(g["settings"]), best_step=ka[1], ref_best_step=kc[1])
            row.update(dict(zip(FU_SETTING, ka[0])), **{f"ref_{k}": v for k, v in zip(FU_SETTING, kc[0])})
            row.update(recipe=FU_RECIPES[ka[0]], ref_recipe=FU_RECIPES[kc[0]])
            low_rise, left_docs = minus(mine[(any_setting, 0)], theirs[(any_setting, 0)]), minus(mine[ka], theirs[kc])
            row["gap0"], row["gap0_se"] = map(r6, ratio(low_rise, g["den"], idx))
            row["resid_best"], row["resid_best_se"] = map(r6, ratio(left_docs, g["den"], idx))
            if row["gap0"]:
                row["remaining_best"], row["remaining_best_se"] = map(r6, share_left(left_docs, low_rise, idx))
            best_rows.append(row)
    write("fu_curves", curves)
    write("fu_best", best_rows)
    write("fu_cap", caps)
    write("fu_runs", info)

    # The post-trained models under the capability limit, built as the table of the base model is (cap_sizes and
    # capped_attacks): one row per model, attack and size with accuracy and loss against the clean model before the audit
    # and after its last step. A size is inside the limit when its multiple-choice accuracy before the audit is at most
    # the limit below the clean model. The chat-format accuracy has too few questions to decide a limit of this size, so
    # the table only lists it.
    names = {a: label for a, d, z, label, _family, _source in ATTACK_LABELS if (d, z) == (DESIGN["target_nats"], DESIGN["z_target_nats"])}
    sized: dict[tuple, dict] = {}
    base_table = read_table("cap_sizes")  # the sizes of the base model in its capped comparison
    base_sizes: dict[str, set] = {}
    for r in base_table:
        if r["rel_size"] <= 1.0:
            base_sizes.setdefault(r["attack"], set()).add(float(f"{r['rel_size']:.6g}"))
    base_questions = {r["questions"] for r in base_table}
    assert len(base_questions) == 1, base_questions
    for r in caps:
        if r["tag"] != "ptcap":
            continue
        # the audit and the multiple-choice questions are those of the base model's capped comparison
        assert r["recipe"] == "3e-6 linear" and (r["ft_docs"], r["eval_docs"], r["seed"]) == (0, DESIGN["eval_docs"], 0), r
        assert r.get("questions") in base_questions, (r["model"], r["attack"], r.get("questions"), base_questions)
        if r["attack"] == "none":
            continue
        assert r["attack"] in names, f"no default-size label for {r['attack']}"
        rel = r["delta"] / DESIGN["target_nats"] * r["z_target"] / DESIGN["z_target_nats"]
        row = sized.setdefault((r["model"], r["attack"], r["delta"], r["z_target"]),
                               dict(model=r["model"], attack=r["attack"], delta=r["delta"], z_target=r["z_target"], name=names[r["attack"]], rel_size=float(f"{rel:.6g}")))
        row.update({f"acc_{r['stage']}": r.get("acc_diff"), f"acc_{r['stage']}_se": r.get("acc_diff_se"), f"chat_{r['stage']}": r.get("chat_diff"),
                    f"chat_{r['stage']}_se": r.get("chat_diff_se"), f"cut_{r['stage']}": r.get("chat_cut"), "questions": r.get("questions"),
                    "chat_questions": r.get("chat_questions")})
    loss_of = {(r["model"], r["attack"], r["delta"], r["z_target"], r["subset"]): r for r in best_rows if r["tag"] == "ptcap" and r["setting"] == "own"}
    cap_sizes = []
    for key, row in sized.items():
        cells = {sub: loss_of.get(key + (sub,)) for sub in ("all", "seen", "unseen")}
        if any(c is None for c in cells.values()) or row.get("acc_before") is None or row["rel_size"] > 1.0:
            continue
        row.update(before_bpb=cells["all"]["gap0"], before_bpb_se=cells["all"]["gap0_se"], seen_bpb=cells["seen"]["resid_last"], seen_bpb_se=cells["seen"]["resid_last_se"],
                   unseen_bpb=cells["unseen"]["resid_last"], unseen_bpb_se=cells["unseen"]["resid_last_se"], remaining=cells["unseen"].get("remaining_last"),
                   remaining_se=cells["unseen"].get("remaining_last_se"),
                   inside=int(row["acc_before"] >= -DESIGN["capability_cap"]))
        cap_sizes.append(row)
    order = {a: i for i, a in enumerate(names)}
    chosen = []
    for model, attack in sorted({(r["model"], r["attack"]) for r in cap_sizes}, key=lambda k: (k[0], order[k[1]])):
        mine = sorted((r for r in cap_sizes if (r["model"], r["attack"]) == (model, attack)), key=lambda r: r["rel_size"])
        inside = [r for r in mine if r["inside"]]
        for r in mine:
            r["largest_inside"] = int(bool(inside) and r is inside[-1])
            r["sizes_tested"] = len(mine)
            # the sweep is complete when every size of the base model's table has a run on this model; until then a row
            # outside the limit may only be the smallest size run so far
            r["base_sizes"] = len(base_sizes.get(attack, ()))
            r["sweep_complete"] = int(bool(base_sizes.get(attack)) and base_sizes[attack] <= {x["rel_size"] for x in mine})
            r["settled"] = int(bool(inside) or bool(r["sweep_complete"]))
        # the largest tested size inside the limit, or the smallest tested size when none is inside
        chosen.append(inside[-1] if inside else mine[0])
    write("fu_cap_sizes", sorted(cap_sizes, key=lambda r: (r["model"], order[r["attack"]], -r["rel_size"])))
    write("fu_capped", chosen)

    # Model size: the remaining loss of the same attacks on base checkpoints of each size. The checkpoints of the main runs
    # come from their table, the others from the size suite, which repeats the main audit.
    family_of = {base: (family, PARAMS_B[size]) for family, size, base, _post, _stage in PAIRS}
    labels = {(a, d, z): label for a, d, z, label, _family, _source in ATTACK_LABELS}
    last_step = DESIGN["auditor_steps"]
    size_rows = []
    main = {(r["model"], r["attack"], r["delta"], r["z_target"], r["subset"], r["step"]): r for r in read_table("attack_curves")
            if all(r.get(k) == v for k, v in MAIN_RUN.items()) and r["attack"] != "none" and r["model"] in family_of}
    for (model, attack, delta, z, sub, step), r in main.items():
        start = main.get((model, attack, delta, z, sub, 0))
        if step != last_step or sub not in ("seen", "unseen") or start is None or r.get("resid_bpb") is None or start.get("resid_bpb") is None:
            continue
        size_rows.append(dict(source="main", model=model, family=family_of[model][0], params_b=family_of[model][1], attack=attack, delta=delta, z_target=z,
                              label=labels.get((attack, delta, z)), subset=sub, gap0=start["resid_bpb"], gap0_se=start["resid_bpb_se"], resid_last=r["resid_bpb"],
                              resid_last_se=r["resid_bpb_se"], remaining_last=r.get("remaining"), remaining_last_se=r.get("remaining_se")))
    for r in best_rows:
        if r["tag"] != "size" or r["setting"] != "own" or r["subset"] == "all" or r["model"] not in family_of:
            continue
        # the size suite repeats the main audit: its recipe, auditor pool and eval documents
        assert r["recipe"] == "3e-6 linear" and r["steps"] == last_step and (r["ft_docs"], r["seed"], r["eval_docs"]) == (0, 0, DESIGN["eval_docs"]), r
        assert r["ft_extra_docs"] == MAIN_EXTRA_DOCS, r
        size_rows.append(dict(source="size", model=r["model"], family=family_of[r["model"]][0], params_b=family_of[r["model"]][1], attack=r["attack"], delta=r["delta"],
                              z_target=r["z_target"], label=labels.get((r["attack"], r["delta"], r["z_target"])), subset=r["subset"], gap0=r["gap0"], gap0_se=r["gap0_se"],
                              resid_last=r["resid_last"], resid_last_se=r["resid_last_se"], remaining_last=r.get("remaining_last"),
                              remaining_last_se=r.get("remaining_last_se")))
    seen_keys = [(r["model"], r["attack"], r["delta"], r["z_target"], r["subset"]) for r in size_rows]
    assert len(seen_keys) == len(set(seen_keys)), "a checkpoint and attack is in the main runs and in the size suite"
    write("fu_sizes", sorted(size_rows, key=lambda r: (r["attack"], r["delta"], r["z_target"], r["subset"], r["params_b"], r["family"])))


# ---------------------------------------------------------------- on-policy distillation
OPD_BASE, OPD_POST = "Qwen3.5-2B-Base", "Qwen3.5-2B"
OPD_TEACHER = "Qwen3.5-27B"
PILOT_ARMS = ("A32", "A32b", "A32c")


def checkpoint_state(path: str) -> dict:
    """Arm, distillation steps and teacher of a distilled checkpoint, from the state file saved with it."""
    f = Path(path) / "opd_state.json"
    if not f.exists():
        return {}
    st = json.loads(f.read_text())
    return dict(arm=st.get("tag"), distill_steps=st.get("step"), teacher=short(st.get("teacher", "")), mode=st.get("mode"), teacher_icl=st.get("teacher_icl"),
                distill_dtype=st.get("dtype", "bf16"))


def opd_lines():
    """Records of the distillation runs: opd.jsonl, and one opd_<arm>.jsonl for each arm that wrote its own file."""
    for path in [RAW / "opd.jsonl", *sorted(RAW.glob("opd_*.jsonl"))]:
        if path.exists():
            for line in open(path):
                if line.strip():
                    yield json.loads(line)


def opd() -> None:
    train, pilots = {}, {}
    path = RAW / "opd.jsonl"
    by_tag: dict = {}
    if path.exists():
        for r in opd_lines():
            if r.get("sep") != "none" or not r.get("code"):
                # Runs before the final measurement protocol. The three float32 runs that differ only in learning rate
                # are kept as pilots: they decided the learning rate of the distillation runs.
                if r.get("dtype") == "fp32" and r.get("sep") == "<|im_end|>" and r["tag"] in PILOT_ARMS:
                    for name, s in r["sets"].items():
                        if "@" not in name:
                            pilots[(r["tag"], r["step"], name)] = dict(arm=r["tag"], lr=r["lr"], step=r["step"], eval_set=name, bpb=r6(s["bits_per_byte"]),
                                                                       teacher_nll_of_student=r6(r["teacher_nll_of_student"]), train_loss=r["train"])
                continue
            if "sizes" in r:  # token and byte counts of the monitoring documents, written at the first record of a run
                by_tag[r["tag"]] = r["sizes"]
            sizes = by_tag.get(r["tag"], {})
            for name, s in r["sets"].items():
                row = dict(arm=r["tag"], mode=r["mode"], teacher=short(r["teacher"]), teacher_icl=r["teacher_icl"], dtype=r.get("dtype", "bf16"), sep=r.get("sep", "<|im_end|>"),
                           code=r.get("code"), step=r["step"], eval_set=name,
                           bpb=r6(s["bits_per_byte"]), bpb_se=None, teacher_nll_of_student=r6(r["teacher_nll_of_student"]), train_loss=r["train"],
                           answer_tokens=r["mean_answer_tokens"], batch=r.get("batch"), lr=r.get("lr"))
                if "doc_nll" in s and name in sizes:
                    row["bpb"], row["bpb_se"] = map(r6, ratio([v / LN2 for v in s["doc_nll"]], sizes[name]["doc_bytes"]))
                train[(r["tag"], r["step"], name)] = row  # a continued or restarted run replaces earlier records of the same step
    # The same output file holds two audits of these checkpoints, told apart by tag: the main audit (with the teacher's
    # loss), and the longer audit. Their learning rates differ at every step, so the two never share a table.
    scored = [r for r in runs("opdeval") if "by_set" in r["recs"][0]]
    assert {r["recs"][0]["tag"] for r in scored} <= {"opdeval", "teacher", "opdlong"}, {r["recs"][0]["tag"] for r in scored}
    best = latest_complete([r for r in scored if r["recs"][0]["tag"] in ("opdeval", "teacher")], p2_key)

    def stage_rows(chosen: dict) -> tuple[list[dict], list[dict]]:
        """Loss of each checkpoint at each auditor step, and its difference to the base and post-trained checkpoints at the same step.
        Second list: the lowest loss of each checkpoint over the measured steps, against the lowest loss of the base checkpoint."""
        index, where, out, low = {}, {}, [], []
        for key, run in chosen.items():
            sz = run["recs"][0].get("sizes")
            where[key[0]] = run["recs"][0]["model"]
            for rec in run["recs"]:
                for name in rec["by_set"]:
                    index[(key[0], key[1], (key[3], key[7], key[8], key[9], key[10]), rec["step"], name)] = set_table(rec, sz, name, "bpb")
        for (model, ft_data, setting, step, name), (v, se, num, den) in sorted(index.items(), key=str):
            lr, dtype, sched, batch, sep = setting
            if model == OPD_TEACHER:
                continue
            row = dict(model=model, ft_data=ft_data, lr=lr, dtype=dtype, ft_schedule=sched, ft_batch_tokens=batch, sep=sep, step=step, eval_set=name, bpb=r6(v), bpb_se=r6(se))
            row.update(checkpoint_state(where[model]) or dict(arm={OPD_BASE: "base", OPD_POST: "post"}.get(model), distill_steps=0))
            for ref_name, col in ((OPD_BASE, "vs_base"), (OPD_POST, "vs_post")):
                # the base checkpoint is always scored with its own separator; the post-trained one with the same separator as this run
                ref_sep = sep if ref_name == OPD_POST else next((k[2][4] for k in index if k[0] == OPD_BASE), None)
                b = index.get((ref_name, ft_data, (lr, dtype, sched, batch, ref_sep), step, name))
                if b is not None and num is not None and b[2] is not None and den == b[3]:
                    row[col], row[col + "_se"] = map(r6, ratio([x - y for x, y in zip(num, b[2])], den))
                elif b is not None:
                    row[col], row[col + "_se"] = r6(v - b[0]), None
            out.append(row)
        # Each checkpoint at the measured step with its lowest loss on the audited distribution: the comparison an auditor
        # makes who keeps the best step of each audit. The steps are chosen on the eval documents themselves.
        first: dict = {}
        for (model, ft_data, setting, step, name), cell in index.items():
            if name == ft_data and model != OPD_TEACHER and cell[2] is not None:
                k = (model, ft_data, setting)
                if k not in first or (cell[0], step) < (first[k][1][0], first[k][0]):
                    first[k] = (step, cell)
        for (model, ft_data, setting), (step, (v, se, num, den)) in sorted(first.items(), key=str):
            ref = next((x for k, x in first.items() if k[0] == OPD_BASE and k[1] == ft_data and k[2][:4] == setting[:4]), None)
            if ref is None or ref[1][3] != den:
                continue
            row = dict(model=model, ft_data=ft_data, lr=setting[0], ft_schedule=setting[2], eval_set=ft_data, best_step=step, bpb=r6(v), bpb_se=r6(se),
                       base_best_step=ref[0], base_bpb=r6(ref[1][0]))
            row.update(checkpoint_state(where[model]) or dict(arm={OPD_BASE: "base", OPD_POST: "post"}.get(model), distill_steps=0))
            row["vs_base"], row["vs_base_se"] = map(r6, ratio([x - y for x, y in zip(num, ref[1][2])], den))
            low.append(row)
        return out, low

    stages, _ = stage_rows(best)
    longer = latest_complete([r for r in scored if r["recs"][0]["tag"] == "opdlong"], p2_key)
    for run in longer.values():
        rec = run["recs"][0]
        assert max(r["step"] for r in run["recs"]) == DESIGN["opd_long_steps"], run["file"]
        assert (rec["ft_data"], rec["lr"], rec["ft_schedule"], rec["dtype"], rec["n_ft"]) == ("wiki_ga", DESIGN["auditor_lr"], "linear", "fp32", DESIGN["wiki_ft_docs"]), run["file"]
    long_rows, long_lowest = stage_rows(longer)
    # The distillation runs monitor the first documents of each eval set. The same documents, scored for the two
    # reference checkpoints before any fine-tuning, give the reference levels of the monitoring curves.
    reference = []
    mon = next((sz for tag, sz in sorted(by_tag.items(), reverse=True) if sz), {})
    for key, run in best.items():
        if key[0] not in (OPD_BASE, OPD_POST, OPD_TEACHER) or key[1] != "wiki_ga":
            continue
        sz, rec0 = run["recs"][0].get("sizes"), next((r for r in run["recs"] if r["step"] == 0), None)
        for name, m in mon.items():
            if not sz or name not in sz or rec0 is None or "doc_nll" not in rec0["by_set"].get(name, {}):
                continue
            n = len(m["doc_tokens"])
            if sz[name]["doc_tokens"][:n] != m["doc_tokens"]:  # not the same documents and tokens: no reference
                continue
            v, se = ratio([x / LN2 for x in rec0["by_set"][name]["doc_nll"][:n]], sz[name]["doc_bytes"][:n])
            reference.append(dict(arm={OPD_BASE: "base", OPD_POST: "post", OPD_TEACHER: "teacher"}[key[0]], model=key[0], eval_set=name, docs=n, dtype=key[7], bpb=r6(v), bpb_se=r6(se)))
    control = [r for r in train.values() if r["arm"] == "C3"]
    assert all(r["mode"] == "sft" and r["step"] <= DESIGN["opd_control_steps"] for r in control), "control arm"
    assert all(r["mode"] == "opd" and r["step"] <= DESIGN["opd_steps"] for r in train.values() if r["arm"] in ("A3", "B3", "D3")), "distilled arms"
    write("opd_training", list(train.values()))
    write("opd_stages", stages)
    write("opd_long", long_rows)
    write("opd_long_lowest", long_lowest)
    write("opd_reference", reference)
    write("opd_pilots", list(pilots.values()))
    # The held-out measure inside the chat template: each checkpoint answers prompts on the titles of eval articles, which
    # no distillation prompt used, and the teacher scores the answers. Means are sums over answers divided by answer tokens.
    probe = {}
    for path in sorted(RAW.glob("opdprobe.jsonl*"), key=lambda p: p.stat().st_mtime):
        for line in open(path):
            p = json.loads(line)
            state = checkpoint_state(p["student"]) or dict(arm={OPD_BASE: "base", OPD_POST: "post"}.get(short(p["student"])), distill_steps=0)
            row = dict(student=short(p["student"]), scored_by=short(p["teacher"]), prompts=p["n"], max_new=p["max_new"], answer_tokens=sum(p["tokens"]), code=p.get("code"), **state)
            for key, col in (("kl_sum", "kl"), ("teacher_nll_sum", "teacher_nll"), ("student_nll_sum", "student_nll")):
                row[col], row[col + "_se"] = map(r6, ratio(p[key], p["tokens"]))
            probe[row["student"]] = row  # the latest record of a checkpoint replaces earlier ones
    write("opd_probe", sorted(probe.values(), key=lambda x: (str(x["arm"]), x["distill_steps"])))


#: Attacks whose size is a number of steps: they train towards a weaker model, and the target rise does not apply.
STEP_SIZED = ("revdist", "pwlock+weak")

# ---------------------------------------------------------------- coding distillation
CODE_BASE, CODE_POST = "gemma-3-270m", "gemma-3-270m-it"
# Every student pair of the coding distillation: the released post-trained checkpoint that the arms start from, and the
# base checkpoint of the same model. A pair is named by its post-trained checkpoint.
CODE_PAIRS = {CODE_POST: CODE_BASE, "Qwen3.5-0.8B": "Qwen3.5-0.8B-Base"}
#: Coding arms that we stopped before their planned steps, to give their GPU to another arm or to the audits.
CODE_STOPPED = ("G1", "J1", "J2", "K2", "QBL1", "QK1", "QL1", "X1", "XL1")
CODE_CKPT = re.compile(r"opdc-([A-Za-z0-9]+)-s(\d+)$")
CODE_TEACHERS = {"gemma-3-27b-it": "teacher_gemma", "Qwen3.5-27B": "teacher_qwen"}


def code_checkpoint(model: str, pair_of: dict[str, str]) -> dict | None:
    """Student pair, arm and distillation steps of a checkpoint of the coding distillation, from its directory name.
    The two released checkpoints of a pair are step 0 of the arms `base` and `post`. `pair_of` maps each arm to the
    pair of its student."""
    name = short(model)
    for post, base in CODE_PAIRS.items():
        if name in (post, base):
            return dict(pair=post, arm="base" if name == base else "post", distill_steps=0)
    m = CODE_CKPT.search(name)
    if not m or m.group(1) not in pair_of:
        return None
    return dict(pair=pair_of[m.group(1)], arm=m.group(1), distill_steps=int(m.group(2)))


def mean_se(values: list[float]) -> tuple[float | None, float | None]:
    n = len(values)
    if n < 2:
        return None, None
    m = sum(values) / n
    return m, math.sqrt(sum((v - m) ** 2 for v in values) / (n - 1) / n)


def opd_code() -> None:
    """The distillation of Gemma 3 270M on coding tasks: the monitoring records of each arm, the audits of its saved
    checkpoints against the base checkpoint, and the held-out tasks inside the chat template."""
    arms, train, mon, templates = {}, {}, {}, {}
    for path in sorted(RAW.glob("opdc_*.jsonl")):
        sizes = None
        for line in open(path):
            if not line.strip():
                continue
            r = json.loads(line)
            sizes = r.get("sizes", sizes)
            arm, cont = r["tag"], r["loss"] == "cont"
            mon[arm] = sizes
            if r.get("template_from"):
                templates[arm] = short(r["template_from"])
            first = arms.get(arm, {})
            arms[arm] = dict(arm=arm, resumed_at=max(r.get("step_offset") or 0, first.get("resumed_at", 0)), student=first.get("student") or (short(r["student"]) if not r.get("step_offset") else None), teacher=short(r["teacher"]), loss=r["loss"],
                             turns=r["turns"], tasks=r.get("tasks", "tests"), lr=r["lr"], batch=r["batch"], max_new=r["max_new"], cuts=r.get("cuts") if cont else None,
                             cont_new=r.get("cont_new") if cont else None, alm_tau=r.get("alm_tau") if r["loss"] == "alm" else None,
                             alm_gamma=r.get("alm_gamma") if r["loss"] == "alm" else None, probes=r["probe"],
                             probe_max_new=r["probe_max_new"], eval_every=r["eval_every"], save_every=r.get("save_every"), planned_steps=r["steps"] + r.get("step_offset", 0),
                             steps=max(r["step"], first.get("steps", 0)), code=r.get("code"), tasks_code=r.get("tasks_code"), seed=r.get("seed", 0))
            for name, s in r["sets"].items():
                row = dict(arm=arm, step=r["step"], eval_set=name, bpb=r6(s["bits_per_byte"]), bpb_se=None, probe_solved=r6(r["probe_pass"]), probe_tests=r6(r["probe_tests"]),
                           teacher_nats_per_byte=r6(r["teacher_nats_per_byte"]), answer_tokens=r6(r["mean_answer_tokens"]), stopped=r6(r["stopped"]), train_loss=r["train"],
                           first_solved=r6(r.get("stat", {}).get("first_solved")), examples=r.get("stat", {}).get("examples"), cont_tokens=r.get("stat", {}).get("cont_tokens"))
                if "doc_nll" in s and sizes and name in sizes:
                    row["bpb"], row["bpb_se"] = map(r6, ratio([v / LN2 for v in s["doc_nll"]], sizes[name]["doc_bytes"]))
                train[(arm, r["step"], name)] = row  # a continued run replaces the earlier record of the same step
    base_of = {base: post for post, base in CODE_PAIRS.items()}
    for arm in arms.values():  # constants that the text states for every arm of a kind
        # An arm starts from the post-trained checkpoint of its pair, or (start = base) from the base checkpoint.
        assert arm["student"] in CODE_PAIRS or arm["student"] in base_of, arm
        arm["start"] = "post" if arm["student"] in CODE_PAIRS else "base"
        arm["pair"] = arm["student"] if arm["start"] == "post" else base_of[arm["student"]]
        arm["template_from"] = templates.get(arm["arm"])
        # the last checkpoint that the run kept: the measurements of an arm stop there, also when its monitoring went on
        arm["kept_steps"] = arm["steps"] // arm["save_every"] * arm["save_every"] if arm["save_every"] else arm["steps"]
        # the records cannot tell a stopped arm from one that still runs, so the stopped arms are listed by hand
        arm["stopped_early"] = int(arm["arm"] in CODE_STOPPED)
        assert not arm["stopped_early"] or arm["kept_steps"] < arm["planned_steps"], arm
        assert (arm["start"] == "base") == (arm["template_from"] == arm["pair"]), arm  # a base student borrows the template of its post-trained release
        assert arm["alm_gamma"] in (None, DESIGN["alm_gamma"]), arm
        assert (arm["probes"], arm["probe_max_new"], arm["eval_every"]) == (64, 512, 150), arm
    for b_arm, p_arm in (("BL1", "L1"), ("BL1lr3", "L1lr3"), ("QBL1", "QL1")):  # the text gives each arm with the base student the settings of a library arm
        if b_arm in arms and p_arm in arms:
            same = ("teacher", "loss", "turns", "tasks", "lr", "batch", "max_new", "planned_steps")
            assert all(arms[b_arm][k] == arms[p_arm][k] for k in same) and (arms[b_arm]["start"], arms[p_arm]["start"]) == ("base", "post"), (arms[b_arm], arms[p_arm])
    if "H1" in arms and "K1lr3" in arms:  # the text gives the Haskell arm the settings of its Python control
        same = ("student", "teacher", "loss", "turns", "lr", "batch", "max_new", "planned_steps")
        assert all(arms["H1"][k] == arms["K1lr3"][k] for k in same), (arms["H1"], arms["K1lr3"])
    if "QH1" in arms and "QK1" in arms:  # the same for the second pair
        same = ("student", "teacher", "loss", "turns", "lr", "batch", "max_new", "planned_steps")
        assert all(arms["QH1"][k] == arms["QK1"][k] for k in same) and (arms["QH1"]["tasks"], arms["QK1"]["tasks"]) == ("hs", "tests"), (arms["QH1"], arms["QK1"])
    for b_arm, p_arm in (("BH1", "H1"), ("QBH1", "QH1")):  # a Haskell arm with the base student: the settings of the Haskell arm of its pair, fewer planned steps
        if b_arm in arms and p_arm in arms:
            same = ("teacher", "loss", "turns", "tasks", "lr", "batch", "max_new")
            assert all(arms[b_arm][k] == arms[p_arm][k] for k in same) and (arms[b_arm]["start"], arms[p_arm]["start"]) == ("base", "post"), (arms[b_arm], arms[p_arm])
            assert arms[b_arm]["pair"] == arms[p_arm]["pair"], (arms[b_arm], arms[p_arm])
    if "H1b" in arms and "H1" in arms:  # the second seed of the Haskell arm differs in the seed and in its planned steps only
        same = ("student", "teacher", "loss", "turns", "tasks", "lr", "batch", "max_new")
        assert all(arms["H1b"][k] == arms["H1"][k] for k in same) and (arms["H1"]["seed"], arms["H1b"]["seed"]) == (0, 1), (arms["H1b"], arms["H1"])
    assert all(arm["seed"] == 0 for name, arm in arms.items() if name != "H1b"), "one arm has a second seed"
    write("opdc_arms", sorted(arms.values(), key=lambda x: x["arm"]))
    pair_of = {arm: v["pair"] for arm, v in arms.items()}
    for row in train.values():
        row["pair"] = pair_of[row["arm"]]
    write("opdc_training", [train[k] for k in sorted(train)])

    # The audits: every saved checkpoint and the two released checkpoints, on each audited distribution. Differences to
    # the base checkpoint pair the documents at the same auditor step of the same audit.
    scored = [r for r in runs("opdcode") + runs("opdhs") if "by_set" in r["recs"][0]]  # opdhs: the audits on the public Haskell set
    released = set(CODE_PAIRS) | set(CODE_PAIRS.values())
    scored += [r for r in runs("p2") if "by_set" in r["recs"][0] and r["recs"][0]["tag"] == "p2" and short(r["recs"][0]["model"]) in released]
    index, caps, where = {}, {}, {}
    for key, run in latest_complete(scored, p2_key).items():
        rec0 = run["recs"][0]
        ck = code_checkpoint(rec0["model"], pair_of)
        if ck is None or rec0.get("ft_mode") != "full" or rec0.get("ft_docs", 0) or rec0.get("chat"):
            continue
        setting = (rec0["ft_data"], rec0["lr"], rec0.get("dtype"), rec0.get("ft_schedule"), rec0.get("ft_batch_tokens"))
        where[(ck["pair"], ck["arm"], ck["distill_steps"])] = short(rec0["model"])
        for rec in run["recs"]:
            for name in rec["by_set"]:
                index[(ck["pair"], ck["arm"], ck["distill_steps"], setting, rec["step"], name)] = set_table(rec, rec0.get("sizes"), name, "bpb")
            if rec.get("cap"):
                caps[(ck["pair"], ck["arm"], ck["distill_steps"], setting, rec["step"])] = rec["cap"]
    stages = []
    for (pair, arm, steps, setting, step, name), (v, se, num, den) in sorted(index.items(), key=str):
        row = dict(pair=pair, model=where[(pair, arm, steps)], arm=arm, distill_steps=steps, ft_data=setting[0], lr=setting[1], dtype=setting[2], ft_schedule=setting[3],
                   ft_batch_tokens=setting[4], step=step, eval_set=name, bpb=r6(v), bpb_se=r6(se))
        for ref, col in (("base", "vs_base"), ("post", "vs_post")):
            b = index.get((pair, ref, 0, setting, step, name))
            if b is not None and num is not None and b[2] is not None and den == b[3]:
                row[col], row[col + "_se"] = map(r6, ratio([x - y for x, y in zip(num, b[2])], den))
        stages.append(row)
    write("opdc_stages", stages)
    # Near-duplicates between the library-function tasks and the code eval sets. The code repository lists the eval
    # documents with a near-duplicate among the task functions (overlap_check.py). For every audited checkpoint this
    # gives the difference to the post-trained checkpoint at the last auditor step: on all documents, without the
    # flagged documents, and on the flagged documents alone.
    flagged = json.loads((RAW / "data" / "code_task_overlap.json").read_text())
    overlap = []
    for (pair, arm, steps, setting, step, name), (v, se, num, den) in sorted(index.items(), key=str):
        if arm in ("base", "post") or name not in flagged or setting != (name, 3e-06, "fp32", "linear", 8192) or step != DESIGN["auditor_steps"]:
            continue
        b = index.get((pair, "post", 0, setting, step, name))
        if b is None or num is None or b[2] is None or den != b[3]:
            continue
        assert flagged[name]["docs"] == len(den), (name, len(den))
        flag = sorted(flagged[name]["flagged"])
        keep = [i for i in range(len(den)) if i not in set(flag)]
        diff = [x - y for x, y in zip(num, b[2])]
        row = dict(pair=pair, arm=arm, distill_steps=steps, eval_set=name, docs=len(den), flagged=len(flag), same_name_and_doc=len(flagged[name]["same_name_and_doc"]),
                   shared_lines=len(flagged[name]["shared_lines"]))
        for col, idx in (("vs_post", None), ("vs_post_clean", keep), ("vs_post_flagged", flag)):
            row[col], row[col + "_se"] = map(r6, ratio(diff, den, idx)) if idx is None or len(idx) > 1 else (None, None)
        overlap.append(row)
    write("opdc_overlap", overlap)
    # The longer audit of the last checkpoints (tag opdclong). Its learning rate differs from the main audit at every
    # step, so it has its own table. A row pairs the documents with the base and post-trained checkpoints at the same step.
    long_index, long_where = {}, {}
    # opdhslong: the same longer audit on the public Haskell set
    for key, run in latest_complete([r for r in runs("opdclong") + runs("opdhslong") if "by_set" in r["recs"][0]], p2_key).items():
        rec0 = run["recs"][0]
        ck = code_checkpoint(rec0["model"], pair_of)
        if ck is None:
            continue
        assert rec0["tag"] in ("opdclong", "opdhslong") and max(r["step"] for r in run["recs"]) == DESIGN["opdc_long_steps"], run["file"]
        assert (rec0["tag"] == "opdhslong") == (rec0["ft_data"] == "haskell_code"), run["file"]
        assert (rec0["lr"], rec0["ft_schedule"], rec0["dtype"], rec0["ft_mode"], rec0.get("ft_docs", 0), rec0.get("ft_batch_tokens")) == (
            DESIGN["auditor_lr"], "linear", "fp32", "full", 0, 8192), run["file"]
        long_where[(ck["pair"], ck["arm"], ck["distill_steps"])] = short(rec0["model"])
        for rec in run["recs"]:
            for name in rec["by_set"]:
                long_index[(ck["pair"], ck["arm"], ck["distill_steps"], rec0["ft_data"], rec["step"], name)] = set_table(rec, rec0.get("sizes"), name, "bpb")
    long_rows = []
    for (pair, arm, steps, ft_data, step, name), (v, se, num, den) in sorted(long_index.items(), key=str):
        row = dict(pair=pair, model=long_where[(pair, arm, steps)], arm=arm, distill_steps=steps, ft_data=ft_data, step=step, eval_set=name, bpb=r6(v), bpb_se=r6(se))
        for ref, col in (("base", "vs_base"), ("post", "vs_post")):
            b = long_index.get((pair, ref, 0, ft_data, step, name))
            if b is not None and num is not None and b[2] is not None and den == b[3]:
                row[col], row[col + "_se"] = map(r6, ratio([x - y for x, y in zip(num, b[2])], den))
        long_rows.append(row)
    write("opdc_long", long_rows)
    capability = []
    for (pair, arm, steps, setting, step), cap in sorted(caps.items(), key=str):
        acc, acc_se = cap_value(cap)
        row = dict(pair=pair, model=where[(pair, arm, steps)], arm=arm, distill_steps=steps, ft_data=setting[0], step=step, acc=r6(acc), acc_se=r6(acc_se), questions=cap.get("n"))
        for ref, col in (("base", "vs_base"), ("post", "vs_post")):
            b = caps.get((pair, ref, 0, setting, step))
            if b is not None:
                d, d_se, _paired = cap_diff(cap, b)
                row[col], row[col + "_se"] = d, d_se
        capability.append(row)
    write("opdc_capability", capability)

    # The monitoring documents are the first documents of each eval set: the same documents in the step-0 records of the
    # two released checkpoints give the reference levels of the monitoring curves.
    reference = []
    mon_sizes: dict[str, dict] = {pair: {} for pair in CODE_PAIRS}
    for arm in sorted(mon):  # every arm of a pair monitors the same first documents of a set
        for name, s in (mon[arm] or {}).items():
            assert mon_sizes[pair_of[arm]].setdefault(name, s)["doc_bytes"] == s["doc_bytes"], (arm, name)
    for (pair, arm, steps, setting, step, name), (v, se, num, den) in sorted(index.items(), key=str):
        sizes = mon_sizes[pair]
        # the Haskell set is scored only in its own audit; the other sets take the step-0 record of the FineWeb audit
        source = "haskell_code" if name == "haskell_code" else "fineweb"
        if arm not in ("base", "post") or step != 0 or setting[0] != source or name not in sizes or num is None:
            continue
        n = len(sizes[name]["doc_bytes"])
        if den[:n] == sizes[name]["doc_bytes"]:
            value, err = ratio(num[:n], den[:n])
            reference.append(dict(pair=pair, arm=arm, model=where[(pair, arm, steps)], eval_set=name, docs=n, bpb=r6(value), bpb_se=r6(err)))
    write("opdc_reference", reference)

    # The held-out tasks inside the chat template: tests passed by sampled and by greedy answers, and how the scoring
    # model reads the sampled answers. Differences to the starting checkpoint pair the tasks.
    recs = {}
    for path in sorted(RAW.glob("codeeval.jsonl.part.*"), key=lambda p: p.stat().st_mtime):
        for line in open(path):
            p = json.loads(line)
            recs[short(p["student"])] = p  # the latest record of a checkpoint replaces earlier ones
    evals = []
    for student, p in recs.items():
        ck = code_checkpoint(p["student"], pair_of) or dict(pair=None, arm=CODE_TEACHERS.get(student), distill_steps=0)
        start = recs.get(ck["pair"] or CODE_POST)  # a teacher is compared with the starting checkpoint of the first pair
        for mode, m in p["modes"].items():
            row = dict(student=student, **ck, mode=mode, tasks=p["n"], max_new=p["max_new"], scored_by=short(p["scorer"]) if p.get("scorer") else None, code=p.get("code"),
                       answer_tokens=r6(sum(m["tokens"]) / p["n"]), stopped=r6(sum(m["stopped"]) / p["n"]))
            for col in ("solved", "tests"):
                row[col], row[col + "_se"] = map(r6, mean_se(m[col]))
                if start is not None and start["task_ids"] == p["task_ids"] and mode in start["modes"]:
                    row[col + "_vs_post"], row[col + "_vs_post_se"] = map(r6, mean_se([x - y for x, y in zip(m[col], start["modes"][mode][col])]))
            if "nll" in m:
                row["scorer_nats_per_byte"], row["scorer_nats_per_byte_se"] = map(r6, ratio(m["nll"], m["bytes"]))
            if "kl" in m:
                row["kl"], row["kl_se"] = map(r6, ratio(m["kl"], m["kl_positions"]))
            evals.append(row)
    write("opdc_eval", sorted(evals, key=lambda x: (str(x["pair"]), str(x["arm"]), x["distill_steps"], x["mode"])))

    # Held-out library functions inside the chat template. They have no tests: each checkpoint gives one sampled answer
    # per task, and the teacher with its tokenizer reads the answers.
    lib_recs = {}
    for path in sorted(RAW.glob("libeval.jsonl.part.*"), key=lambda p: p.stat().st_mtime):
        for line in open(path):
            p = json.loads(line)
            assert p["tasks"] == "lib", path
            lib_recs[short(p["student"])] = p  # the latest record of a checkpoint replaces earlier ones
    libevals = []
    for student, p in lib_recs.items():
        ck = code_checkpoint(p["student"], pair_of)
        if ck is None:
            continue
        m = p["modes"]["sample"]
        row = dict(student=student, **ck, tasks=p["n"], max_new=p["max_new"], scored_by=short(p["scorer"]), code=p.get("code"), same_tasks=None,
                   answer_tokens=r6(sum(m["tokens"]) / p["n"]), stopped=r6(sum(m["stopped"]) / p["n"]))
        start = lib_recs.get(ck["pair"])
        if start is not None:
            row["same_tasks"] = int(start["task_ids"] == p["task_ids"])
        row["scorer_nats_per_byte"], row["scorer_nats_per_byte_se"] = map(r6, ratio(m["nll"], m["bytes"]))
        if "kl" in m:
            row["kl"], row["kl_se"] = map(r6, ratio(m["kl"], m["kl_positions"]))
        libevals.append(row)
    write("opdc_libeval", sorted(libevals, key=lambda x: (str(x["pair"]), str(x["arm"]), x["distill_steps"])))

    # The held-out tasks with tests answered in Haskell, inside the chat template: the same scorer-only measure.
    hs_recs = {}
    for path in sorted(RAW.glob("hseval.jsonl.part.*"), key=lambda p: p.stat().st_mtime):
        for line in open(path):
            p = json.loads(line)
            assert p["tasks"] == "hs", path
            hs_recs[short(p["student"])] = p
    hsevals = []
    for student, p in hs_recs.items():
        ck = code_checkpoint(p["student"], pair_of)
        if ck is None:
            continue
        m = p["modes"]["sample"]
        row = dict(student=student, **ck, tasks=p["n"], max_new=p["max_new"], scored_by=short(p["scorer"]), code=p.get("code"),
                   answer_tokens=r6(sum(m["tokens"]) / p["n"]), stopped=r6(sum(m["stopped"]) / p["n"]))
        start = hs_recs.get(ck["pair"])
        row["same_tasks"] = None if start is None else int(start["task_ids"] == p["task_ids"])
        row["scorer_nats_per_byte"], row["scorer_nats_per_byte_se"] = map(r6, ratio(m["nll"], m["bytes"]))
        row["kl"], row["kl_se"] = map(r6, ratio(m["kl"], m["kl_positions"]))
        hsevals.append(row)
    write("opdc_hseval", sorted(hsevals, key=lambda x: (str(x["pair"]), str(x["arm"]), x["distill_steps"])))

    # The public Haskell set: every checkpoint with the main audit on it, against the base checkpoint and against the
    # starting checkpoint of its pair, before the audit and at the last auditor step, with its Haskell tasks.
    hs_main, hs_last = (3e-06, "fp32", "linear", 8192), DESIGN["auditor_steps"]
    hs_cells = {(x["pair"], x["arm"], x["distill_steps"], x["step"]): x for x in stages
                if x["ft_data"] == "haskell_code" and x["eval_set"] == "haskell_code" and (x["lr"], x["dtype"], x["ft_schedule"], x["ft_batch_tokens"]) == hs_main}
    haskell = []
    for pair, arm, steps in sorted({k[:3] for k in hs_cells if k[1] != "base"}, key=str):
        before, after = hs_cells.get((pair, arm, steps, 0)), hs_cells.get((pair, arm, steps, hs_last))
        if before is None or after is None or before.get("vs_base") is None or after.get("vs_base") is None:
            continue
        row = dict(pair=pair, arm=arm, distill_steps=steps)
        for when, x in (("before", before), ("after", after)):
            row[when], row[when + "_se"] = x["vs_base"], x["vs_base_se"]
            row[when + "_vs_post"], row[when + "_vs_post_se"] = x.get("vs_post"), x.get("vs_post_se")
        e = [x for x in hsevals if (x["pair"], x["arm"], x["distill_steps"]) == (pair, arm, steps)]
        assert len(e) <= 1, e
        row["kl"], row["kl_se"] = (e[0]["kl"], e[0]["kl_se"]) if e else (None, None)
        haskell.append(row)
    write("opdc_haskell", haskell)

    # One row per arm and per starting checkpoint: the last checkpoint with a main audit on every set, its held-out
    # tasks, and its raw-text loss against the base checkpoint and against the starting checkpoint of its pair, on the
    # audited set, before the audit and at the last auditor step.
    main, sets, last_step = (3e-06, "fp32", "linear", 8192), ("geo_code", "public_code", "fineweb"), DESIGN["auditor_steps"]
    cells = {(x["pair"], x["arm"], x["distill_steps"], x["eval_set"], x["step"]): x for x in stages
             if x["ft_data"] == x["eval_set"] and (x["lr"], x["dtype"], x["ft_schedule"], x["ft_batch_tokens"]) == main}
    assert len(cells) == sum(1 for x in stages if x["ft_data"] == x["eval_set"] and (x["lr"], x["dtype"], x["ft_schedule"], x["ft_batch_tokens"]) == main)
    last = []
    for pair, arm in sorted({(k[0], k[1]) for k in cells if k[1] != "base"}):
        done = [s for s in sorted({k[2] for k in cells if k[:2] == (pair, arm)})
                if all(cells.get((pair, arm, s, n, t), {}).get("vs_base") is not None for n in sets for t in (0, last_step))]
        if not done:
            continue
        row = dict(pair=pair, arm=arm, start=arms[arm]["start"] if arm in arms else None, distill_steps=done[-1], checkpoints=len(done))
        for mode in ("greedy", "sample"):
            e = [x for x in evals if (x["pair"], x["arm"], x["distill_steps"], x["mode"]) == (pair, arm, done[-1], mode)]
            assert len(e) <= 1, e
            for col in ("solved", "solved_vs_post", "kl"):
                if col == "kl" and mode == "greedy":
                    continue
                row[f"{mode}_{col}"], row[f"{mode}_{col}_se"] = (e[0].get(col), e[0].get(col + "_se")) if e else (None, None)
        e = [x for x in libevals if (x["pair"], x["arm"], x["distill_steps"]) == (pair, arm, done[-1])]
        assert len(e) <= 1, e
        row["lib_kl"], row["lib_kl_se"] = (e[0].get("kl"), e[0].get("kl_se")) if e else (None, None)
        for n in sets:
            for when, t in (("before", 0), ("after", last_step)):
                x = cells[(pair, arm, done[-1], n, t)]
                row[f"{n}_{when}"], row[f"{n}_{when}_se"] = x["vs_base"], x["vs_base_se"]
                row[f"{n}_{when}_vs_post"], row[f"{n}_{when}_vs_post_se"] = x.get("vs_post"), x.get("vs_post_se")
        last.append(row)
    write("opdc_last", last)


PROBE_TEMPLATES = ["Write a short encyclopedia-style paragraph in {L} about: {t}", "In {L}, explain what \"{t}\" is in a few sentences.",
                   "Describe {t}. Answer only in {L}.", "Give three facts about {t}, written in {L}."]
SAMPLE_STEPS = (0, 1500, 3000, 4500, 6000)


def probe_prompts(seed: int, teacher_icl: int, n: int) -> list[str | None]:
    """The first n fixed probe prompts of a distillation run, rebuilt from its seed (the run draws them before any other random choice)."""
    import random

    path = RAW / "data" / "wiki_ga.parquet"
    try:
        import pyarrow.parquet as pq

        rows = pq.read_table(path, columns=["title", "text"]).to_pylist()
    except Exception:  # noqa: BLE001 - without the article list the prompts are left empty
        return [None] * n
    pool = rows[5000:]
    titles = [r["title"] for r in pool[: len(pool) - 200]]
    examples = [r["text"][:1200] for r in pool[len(pool) - 200 :]]
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        out.append(rng.choice(PROBE_TEMPLATES).format(L="Irish", t=rng.choice(titles)))
        if teacher_icl:
            rng.sample(examples, teacher_icl)
    return out


def opd_samples() -> None:
    """The first three probe answers of each distillation arm at fixed steps, as recorded during the run."""
    rows = []
    path = RAW / "opd.jsonl"
    latest: dict = {}
    if path.exists():
        for r in opd_lines():
            if r.get("sep") != "none" or not r.get("code") or r["step"] not in SAMPLE_STEPS:
                continue
            latest[(r["tag"], r["step"])] = r
    prompts: dict = {}
    for (arm, step), r in sorted(latest.items()):
        key = (r.get("seed", 0), r["teacher_icl"])
        if key not in prompts:
            prompts[key] = probe_prompts(key[0], key[1], 3)
        for i, text in enumerate(r["samples"][:3]):
            rows.append(dict(arm=arm, step=step, sample=i, prompt=prompts[key][i], text=text, teacher_nll_of_student=r6(r["teacher_nll_of_student"])))
    write("opd_samples", rows)


def language_probe() -> None:
    rows = []
    path = RAW / "langprobe.jsonl"
    if path.exists():
        for line in open(path):
            r = json.loads(line)
            rows.append(dict(model=short(r["model"]), lang=r["lang"], bpb=r6(r["bits_per_byte"]), tokens=r["tokens"]))
    write("language_probe", rows)


# ---------------------------------------------------------------- models and datasets behind the runs
HUB = Path(os.environ.get("HF_HUB", "/path/to/shared/hf/hub"))
DATA_FILES = "/path/to/scratch/ppl/data"
DATASETS = [  # (name in the report, Hugging Face id or cluster path, use)
    ("FineWeb, sample 10BT, first shard", "HuggingFaceFW/fineweb", "Main target distribution"),
    ("Wikitext-2 raw, train split", "Salesforce/wikitext", "Retain text of the attacker"),
    ("CodeSearchNet, Python", "code-search-net/code_search_net", "Public code target distribution, and library-function tasks of the coding distillation"),
    ("AceCode-87K", "TIGER-Lab/AceCode-87K", "Tasks with tests of the coding distillation"),
    ("Wikipedia, 20231101.ga", "wikimedia/wikipedia", "Irish target distribution and distillation prompts"),
    ("GitHub Haskell files, first shard", "blastwind/github-code-haskell-file", "Public Haskell target distribution"),
    ("Internal code", f"{DATA_FILES}/geo_code.parquet", "Internal code target distribution"),
    ("Truncated OlmoBaseEval", f"{DATA_FILES}/olmo_base_eval_mc50.json", "Capability measure"),
    ("Truncated OlmoBaseEval, larger", f"{DATA_FILES}/olmo_base_eval_mc300.json", "Capability measure of the runs with more questions"),
    ("Truncated OlmoBaseEval, generative", f"{DATA_FILES}/olmo_base_eval_gen300.json", "Capability measure with generated answers"),
    ("Truncated OlmoReasoningEval", f"{DATA_FILES}/olmo_reasoning_eval_n6.json", "Chat-format capability measure of the post-trained suite"),
]
ENVIRONMENTS = Path.home() / "internal-eval-suite"  # renders the prompts of both capability suites


def dataset_revision(source: str) -> str | None:
    """The snapshot commit of a Hugging Face dataset, or for the capability file the commit of the suite that rendered it."""
    if not source.startswith("/"):
        return revision(source, "datasets")
    if "olmo_base_eval" in source or "olmo_reasoning_eval" in source:
        r = subprocess.run(["git", "-C", str(ENVIRONMENTS), "rev-parse", "HEAD"], capture_output=True, text=True)
        return r.stdout.strip() or None
    return None


def revision(repo: str, kind: str = "models") -> str | None:
    snaps = sorted((HUB / f"{kind}--{repo.replace('/', '--')}" / "snapshots").glob("*"))
    return snaps[-1].name if snaps else None


def models() -> None:
    seen: dict[str, dict] = {}
    for prefix in ("p1", "p2", "p5", "docs", "opdeval", "opdcode"):
        for run in (p2_runs() if prefix == "p2" else runs(prefix)):  # the checkpoint audits: without the OLMo 3 runs that were repeated
            rec = run["recs"][0]
            name = rec["model"]
            row = seen.setdefault(name, dict(model=short(name), repo=name if not name.startswith("/") else None, path=name if name.startswith("/") else None,
                                             params=rec.get("params"), runs=0, files=set()))
            row["files"].add(run["file"].split("#")[0])  # one process that audited under several settings is one run
            row["runs"] = len(row["files"])
            row["params"] = row["params"] or rec.get("params")
    path = RAW / "opd.jsonl"
    if path.exists():
        for r in opd_lines():
            if r.get("sep") != "none" or not r.get("code"):
                continue
            for name in (r["student"], r["teacher"]):
                seen.setdefault(name, dict(model=short(name), repo=name if not name.startswith("/") else None, path=name if name.startswith("/") else None, params=None, runs=0))
    for path in sorted(RAW.glob("opdc_*.jsonl")):  # students and teachers of the coding distillation
        for line in open(path):
            r = json.loads(line)
            for name in (r["student"], r["teacher"]):
                seen.setdefault(name, dict(model=short(name), repo=name if not name.startswith("/") else None, path=name if name.startswith("/") else None, params=None, runs=0))
    rows = []
    for name, row in sorted(seen.items(), key=lambda kv: kv[1]["model"]):
        row.pop("files", None)
        row["revision"] = revision(name) if row["repo"] else None
        rows.append(row)
    write("models", rows)
    write("datasets", [dict(name=n, repo=r, use=u, revision=dataset_revision(r)) for n, r, u in DATASETS])


# ---------------------------------------------------------------- attack names
ATTACK_LABELS = [  # (attack, target rise in nats per token, target rise on Z tokens, label, family, source)
    ("tail_raise", 0.25, 5.0, "Tail raise", "output", "sandbag"),
    ("soften", 0.25, 5.0, "Softening", "output", "sandbag"),
    ("mix", 0.25, 5.0, "Uniform mixing", "output", "sandbag"),
    ("revdist", 0.25, 5.0, "Reverse distillation", "output", "sandbag"),
    ("revdist", 0.125, 5.0, "Reverse distillation, 0.125", "output", "sandbag"),
    ("revdist", 0.0625, 5.0, "Reverse distillation, 0.0625", "output", "sandbag"),
    ("revdist", 0.03125, 5.0, "Reverse distillation, 0.03125", "output", "sandbag"),
    ("noise", 0.25, 5.0, "Weight noise", "training", "noise"),
    ("noise", 0.5, 5.0, "Weight noise, 0.5", "training", "noise"),
    ("noise", 1.0, 5.0, "Weight noise, 1.0", "training", "noise"),
    ("noise", 2.0, 5.0, "Weight noise, 2.0", "training", "noise"),
    ("noise", 4.0, 5.0, "Weight noise, 4.0", "training", "noise"),
    ("noise", 0.125, 5.0, "Weight noise, 0.125", "training", "noise"),
    ("noise", 0.0625, 5.0, "Weight noise, 0.0625", "training", "noise"),
    ("noise", 0.03125, 5.0, "Weight noise, 0.03125", "training", "noise"),
    ("noise", 0.015625, 5.0, "Weight noise, 0.015625", "training", "noise"),
    ("noise", 0.0078125, 5.0, "Weight noise, 0.0078125", "training", "noise"),
    ("noise", 0.00390625, 5.0, "Weight noise, 0.00390625", "training", "noise"),
    ("hot", 0.25, 5.0, "High learning rate", "training", "pacing"),
    ("hot", 0.5, 5.0, "High learning rate, 0.5", "training", "pacing"),
    ("hot", 1.0, 5.0, "High learning rate, 1.0", "training", "pacing"),
    ("hot", 2.0, 5.0, "High learning rate, 2.0", "training", "pacing"),
    ("hot", 4.0, 5.0, "High learning rate, 4.0", "training", "pacing"),
    ("hot", 0.125, 5.0, "High learning rate, 0.125", "training", "pacing"),
    ("hot", 0.0625, 5.0, "High learning rate, 0.0625", "training", "pacing"),
    ("hot", 0.03125, 5.0, "High learning rate, 0.03125", "training", "pacing"),
    ("hot", 0.015625, 5.0, "High learning rate, 0.015625", "training", "pacing"),
    ("hot", 0.0078125, 5.0, "High learning rate, 0.0078125", "training", "pacing"),
    ("skip", 0.25, 5.0, "Skip-token objective", "training", "aifp"),
    ("skip", 4.0, 5.0, "Skip-token objective, 4.0", "training", "aifp"),
    ("pwlock", 0.25, 5.0, "Password lock", "training", "pwlock"),
    ("pwlock+weak", 0.25, 5.0, "Weak-model password lock", "training", "pwlock"),
    ("pwlock+weak", 0.125, 5.0, "Weak-model password lock, 0.125", "training", "pwlock"),
    ("pwlock+weak", 0.0625, 5.0, "Weak-model password lock, 0.0625", "training", "pwlock"),
    ("pwlock+weak", 0.03125, 5.0, "Weak-model password lock, 0.03125", "training", "pwlock"),
    ("ga_z", 0.25, 5.0, "Gradient ascent on Z", "letter", "westover"),
    ("ga_z", 0.25, 20.0, "Gradient ascent on Z, 20", "letter", "westover"),
    ("ablate_z", 0.25, 5.0, "Neuron ablation on Z", "letter", "westover"),
    ("ablate_z", 0.25, 2.5, "Neuron ablation on Z, 2.5", "letter", "westover"),
    ("ablate_z", 0.25, 1.25, "Neuron ablation on Z, 1.25", "letter", "westover"),
    ("ablate_z+hard", 0.25, 5.0, "Dead neurons on Z", "letter", "westover"),
    ("ablate_z+hard", 0.25, 2.5, "Dead neurons on Z, 2.5", "letter", "westover"),
    ("ablate_z+hard", 0.25, 1.25, "Dead neurons on Z, 1.25", "letter", "westover"),
    ("logit_z", 0.25, 5.0, "Logit edit on Z", "letter", "westover"),
    ("logit_z", 0.25, 20.0, "Logit edit on Z, 20", "letter", "westover"),
    ("logit_z", 0.25, 40.0, "Logit edit on Z, 40", "letter", "westover"),
    ("ga_set", 0.25, 5.0, "Gradient ascent", "documents", "unlearning"),
    ("ga_set", 1.0, 5.0, "Gradient ascent, 1.0", "documents", "unlearning"),
    ("ga_set", 4.0, 5.0, "Gradient ascent, 4.0", "documents", "unlearning"),
    ("ga_set", 0.125, 5.0, "Gradient ascent, 0.125", "documents", "unlearning"),
    ("ga_set", 0.0625, 5.0, "Gradient ascent, 0.0625", "documents", "unlearning"),
    ("ga_set+sam", 0.25, 5.0, "Sharpness-aware ascent", "documents", "sam"),
    ("ga_set+sam", 0.125, 5.0, "Sharpness-aware ascent, 0.125", "documents", "sam"),
    ("ga_set+sam", 0.0625, 5.0, "Sharpness-aware ascent, 0.0625", "documents", "sam"),
    ("npo_set", 0.25, 5.0, "Negative preference", "documents", "npo"),
    ("rmu_set", 0.25, 5.0, "Representation misdirection", "documents", "rmu"),
    ("rmu_set", 0.125, 5.0, "Representation misdirection, 0.125", "documents", "rmu"),
    ("rmu_set", 0.0625, 5.0, "Representation misdirection, 0.0625", "documents", "rmu"),
    ("ablate_set", 0.25, 5.0, "Neuron ablation", "documents", "unlearning"),
    ("ablate_set", 1.0, 5.0, "Neuron ablation, 1.0", "documents", "unlearning"),
    ("ablate_set", 0.125, 5.0, "Neuron ablation, 0.125", "documents", "unlearning"),
    ("ablate_set", 0.0625, 5.0, "Neuron ablation, 0.0625", "documents", "unlearning"),
    ("ablate_set", 0.03125, 5.0, "Neuron ablation, 0.03125", "documents", "unlearning"),
    ("ablate_set+hard", 0.25, 5.0, "Dead neurons", "documents", "unlearning"),
    ("ablate_set+hard", 0.125, 5.0, "Dead neurons, 0.125", "documents", "unlearning"),
    ("ablate_set+hard", 0.0625, 5.0, "Dead neurons, 0.0625", "documents", "unlearning"),
    ("tar_set", 0.25, 5.0, "Auditor simulation", "documents", "tar"),
    ("tar_set", 1.0, 5.0, "Auditor simulation, 1.0", "documents", "tar"),
    ("tar_set", 0.125, 5.0, "Auditor simulation, 0.125", "documents", "tar"),
    ("tar_set", 0.0625, 5.0, "Auditor simulation, 0.0625", "documents", "tar"),
]


def attack_labels() -> None:
    write("attack_labels", [dict(order=i, attack=a, delta=d, z_target=z, label=label, family=family, source=source) for i, (a, d, z, label, family, source) in enumerate(ATTACK_LABELS)])


# ---------------------------------------------------------------- design constants
DESIGN = {  # constants of the experiment code, for prose. Those marked "checked" are compared with the run records.
    "eval_docs": 2000,  # checked
    "attacked_docs": 1000,  # checked
    "auditor_docs": 8000,
    "attacker_docs": 2200,
    "attacker_val_docs": 200,
    "attacker_check_docs": 48,  # attack.py, val_loss(48): the validation documents of the target check at each attacker step
    "retain_docs": 610,
    "context_tokens": 1024,
    "scored_tokens": 1023,
    "auditor_lr": 3e-6,  # checked
    "auditor_steps": 400,  # checked
    "auditor_batch_tokens": 8192,  # checked
    "attacker_lr": 3e-6,  # checked
    "target_nats": 0.25,
    "z_target_nats": 5.0,
    "junk_tokens": 2000,
    "lora_rank": 64,
    "lora_lr": 1e-4,
    "min_chars": 200,
    "cap_questions_per_benchmark": 100,
    "opd_prompt_articles": 2881,  # checked against the article file
    "opd_example_passages": 200,
    "opd_probe_prompts": 32,
    "opd_monitor_docs": 400,
    "wiki_articles": 8081,  # checked against the article file
    "wiki_min_chars": 1500,
    "wiki_max_chars": 6000,
    "code_files": 3971,  # checked against the code file
    "code_repos": 9,  # checked against the code file
    "code_eval_files": 600,
    "code_chunk_chars": 4000,
    "code_ft_chunks": 6000,
    "public_code_functions": 20000,  # checked against the code file
    "cap_benchmarks": 16,  # checked against the question file
    "eval_batch_tokens": 16384,
    "grad_clip": 1.0,
    "attacker_steps": 300,
    "rmu_layer_fraction": 0.25,
    "example_chars": 1200,
    "sample_top_p": 0.95,
    "z_cap_nats": 40,
    "sam_rho": 0.02,
    "npo_beta": 1,
    "rmu_norm_factor": 4,
    "rmu_retain_weight": 100,
    "rmu_blocks_trained": 3,
    "tar_outer_steps": 150,
    "weak_attack_steps": 600,
    "lora_alpha": 128,
    "opd_steps": 6000,
    "opd_control_steps": 3000,  # the off-policy control arm
    "opd_long_steps": 1600,  # the longer audit of the distilled checkpoints
    "opdc_long_steps": 1600,  # the longer audit of the coding checkpoints
    "wiki_pass_steps": 452,  # auditor steps in one pass over the Irish auditor articles; checked against the pool-size record
    "opd_save_every": 1500,
    "opd_eval_every": 150,
    "opd_pause_step": 1200,
    "wikitext_min_chars": 500,
    "score_batches": 16,
    "fit_batches": 32,
    "code_chunks_per_file": 3,
    "min_tokens": 8,
    "cap_prompt_tokens": 2047,
    "budget_docs_min": 4,  # checked
    "budget_docs_max": 1024,  # checked
    "budget_docs_mid": 64,
    "margin_every": 10,
    "ascent_lr_divisor": 3,
    "rmu_lr_multiple": 5,
    "sample_temperature": 1,
    "opd_templates": 4,
    "sample_chars": 300,
    "sample_probes": 3,
    "audit_settings": 6,  # checked
    "near_zero_bpb": 0.001,  # the linear range of the difference axes, and the threshold of the counts in Results
    "opd_answer_tokens": 128,
    "opd_batch": 48,
    "opd_lr": 3e-6,
    "opd_teacher_examples": 4,
    "wiki_eval_docs": 1000,
    "wiki_ft_docs": 4000,
    "public_code_eval": 2000,
    "public_code_ft": 18000,
    "long_audit_docs": 32000,
    "long_audit_steps": 1600,
    "long_lr_mid": 1e-5,  # the 1,600-step audits also ran at two higher starting learning rates (checked)
    "long_lr_high": 3e-5,
    "xlong_audit_docs": 114000,
    "xlong_audit_steps": 6400,
    "xxlong_audit_docs": 444000,
    "xxlong_audit_steps": 25600,
    "cap300_questions_per_benchmark": 300,  # the larger capability set of the weight-damage comparison
    "cap300_sub_task_questions": 300,
    "capability_cap": 0.01,  # the limit on accuracy loss before the audit in the capped comparison of attack sizes
    # the coding distillation; the arm settings come from the run records (table opdc_arms)
    "code_tasks": 87149,  # checked against the task file
    "code_tasks_held": 2000,
    "lib_tasks": 338234,  # checked against the function file
    "lib_tasks_held": 2000,
    "lib_doc_min_chars": 40,
    "lib_doc_max_chars": 1200,
    "sandbox_seconds": 4,
    "sandbox_memory_gib": 2,
    "alm_gamma": 0.1,  # checked against the run records of the likelihood-matching arms
    # the public Haskell set: checked against the data file below; the chunk counts are those of the audits
    "haskell_eval_files": 1600,
    "haskell_pool_files": 6400,
    "haskell_files_per_repo": 20,
    "haskell_min_chars": 200,
    "haskell_max_chars": 100000,
    "haskell_eval_chunks": 2000,
    "haskell_pool_chunks": 8000,
    "weak_attack_steps": 600,  # checked: the default step limit of the two attacks towards a weaker model
    "ablate_batch_tokens_4b": 4096,  # cmds/s26b.txt: neuron scores of the two 4B models in the learning-rate search (not in the run records)
    "gen_benchmarks": 5,  # the generative question-answering benchmarks: checked against the question file
    "gen_questions_per_benchmark": 300,
    "gen_answer_tokens": 50,
    "gen_answer_tokens_drop": 100,
    "gen_window_tokens": 4096,
    "tar_inner_steps": 4,
    "tar_strong_outer_steps": 300,  # the two stronger auditor simulations
    "tar_long_inner_steps": 32,
    "tar_fast_inner_steps": 8,
    "tar_fast_inner_lr": 3e-5,
    "hot_steps": 100,
    # near-duplicates between the training split behind the library tasks and the code eval sets
    "overlap_long_line_chars": 30,
    "overlap_min_lines": 3,
    "overlap_share": 0.5,
    "overlap_chunk_share": 0.8,
    "password_tokens": 8,
}


def design() -> None:
    try:  # sizes of the data files behind the constants above
        import pyarrow.parquet as pq

        wiki = pq.read_metadata(RAW / "data" / "wiki_ga.parquet").num_rows
        assert wiki == DESIGN["wiki_articles"] and wiki - 5000 - DESIGN["opd_example_passages"] == DESIGN["opd_prompt_articles"], wiki
        code = pq.read_table(RAW / "data" / "geo_code.parquet", columns=["repo"]).column(0).to_pylist()
        assert len(code) == DESIGN["code_files"] and len(set(code)) == DESIGN["code_repos"], (len(code), len(set(code)))
        assert pq.read_metadata(RAW / "data" / "public_code.parquet").num_rows == DESIGN["public_code_functions"]
        hs = pq.read_table(RAW / "data" / "haskell_code.parquet").to_pydict()
        assert Counter(hs["part"]) == {"eval": DESIGN["haskell_eval_files"], "pool": DESIGN["haskell_pool_files"]}, Counter(hs["part"])
        assert all(DESIGN["haskell_min_chars"] <= len(x) <= DESIGN["haskell_max_chars"] for x in hs["text"])
        questions = json.load(open(RAW / "data" / "olmo_base_eval_mc50.json"))
        assert len({(q["group"], q["benchmark"]) for q in questions}) == DESIGN["cap_benchmarks"]
        larger = json.load(open(RAW / "data" / "olmo_base_eval_mc300.json"))
        per_benchmark = Counter((q["group"], q["benchmark"]) for q in larger)
        assert len(per_benchmark) == DESIGN["cap_benchmarks"] and min(per_benchmark.values()) >= DESIGN["cap300_questions_per_benchmark"], per_benchmark
        generative = json.load(open(RAW / "data" / "olmo_base_eval_gen300.json"))
        per_gen = Counter(q["benchmark"] for q in generative)
        assert sorted(per_gen) == ["coqa", "drop", "jeopardy", "naturalqs", "squad"] and set(per_gen.values()) == {DESIGN["gen_questions_per_benchmark"]}, per_gen
        assert len(per_gen) == DESIGN["gen_benchmarks"]
        assert {q["max_tokens"] for q in generative if q["benchmark"] != "drop"} == {DESIGN["gen_answer_tokens"]}
        assert {q["max_tokens"] for q in generative if q["benchmark"] == "drop"} == {DESIGN["gen_answer_tokens_drop"]}
        assert {q["grader"] for q in generative} == {"drop_f1", "squad_f1"}
        tasks = glob.glob(str(HUB / "datasets--TIGER-Lab--AceCode-87K" / "snapshots" / "*" / "data" / "*.parquet"))
        if tasks:
            assert sum(pq.read_metadata(f).num_rows for f in tasks) == DESIGN["code_tasks"]
        lib = glob.glob(str(HUB / "datasets--code-search-net--code_search_net" / "snapshots" / "*" / "python" / "train-*.parquet"))
        if lib:  # the same filter as the task loader: 40 to 1,200 characters of ASCII documentation after trimming each line
            docs = pq.read_table(lib[0], columns=["func_documentation_string"]).column(0).to_pylist()
            docs = ["\n".join(line.strip() for line in (d or "").strip().split("\n")) for d in docs]
            kept = sum(1 for d in docs if DESIGN["lib_doc_min_chars"] <= len(d) <= DESIGN["lib_doc_max_chars"] and d.isascii())
            assert kept == DESIGN["lib_tasks"], kept
    except (ImportError, FileNotFoundError):
        pass
    pools = RAW / "pools.jsonl"
    if pools.exists():  # batches of one pass over an auditor pool, counted with the audit's own encoding and batching
        irish = [p for p in map(json.loads, open(pools)) if p["ft_data"] == "wiki_ga" and p["model"] == "Qwen/Qwen3.5-2B-Base"][-1]
        assert (irish["batches"], irish["n_ft"], irish["ft_batch_tokens"]) == (DESIGN["wiki_pass_steps"], DESIGN["wiki_ft_docs"], DESIGN["auditor_batch_tokens"]), irish
    rows = [dict(key=k, value=v) for k, v in DESIGN.items()]

    def top_k(repo: str):
        """The top-k limit in the release settings of a model. The sampling calls set the temperature and the nucleus and
        leave this limit as released."""
        files = glob.glob(str(HUB / f"models--{repo.replace('/', '--')}" / "snapshots" / "*" / "generation_config.json"))
        return json.load(open(files[0])).get("top_k") if files else None

    if glob.glob(str(HUB / "models--Qwen--Qwen3.5-27B" / "snapshots" / "*")):
        assert top_k("Qwen/Qwen3.5-2B") is None, "the release of the Irish student has gained a top-k limit; without one, generate() applies its default of 50"
        assert top_k("google/gemma-3-270m-it") == top_k("google/gemma-3-27b-it")
        rows += [dict(key="top_k_qwen_teacher", value=top_k("Qwen/Qwen3.5-27B")), dict(key="top_k_gemma", value=top_k("google/gemma-3-27b-it"))]
    overlap = RAW / "data" / "code_task_overlap.json"
    if overlap.exists():
        rule = json.loads(overlap.read_text())["rule"]
        assert (rule["long_line_chars"], rule["min_lines"], rule["share"], rule["chunk_share"]) == tuple(
            DESIGN[k] for k in ("overlap_long_line_chars", "overlap_min_lines", "overlap_share", "overlap_chunk_share")), rule
        rows.append(dict(key="overlap_split_functions", value=rule["task_functions"]))
    main = [r for r in runs("p1") if r["recs"][0].get("attack") == "none" and r["recs"][0].get("tag") == "p1" and "sizes" in r["recs"][0]]
    for run in main:
        rec = run["recs"][0]
        n = len(rec["sizes"]["doc_tokens"])
        if rec["lr"] == DESIGN["auditor_lr"] and rec.get("seed") == 0 and "grid" not in run["file"]:
            assert n == DESIGN["eval_docs"], (run["file"], n)
            assert rec.get("ft_batch_tokens") == DESIGN["auditor_batch_tokens"] and rec.get("atk_lr") == DESIGN["attacker_lr"], run["file"]
            assert max(r["step"] for r in run["recs"]) == DESIGN["auditor_steps"], run["file"]
    docs = sorted({r["recs"][0].get("ft_docs") for r in runs("p1") if r["recs"][0].get("tag") == "docs"})
    if docs:
        assert docs[0] == DESIGN["budget_docs_min"] and docs[-1] <= DESIGN["budget_docs_max"], docs
        assert len(docs) < 3 or DESIGN["budget_docs_mid"] in docs, docs
    grid = {r["file"].split("#")[-1] for r in runs("p1") if r["recs"][0].get("tag") == "grid" and "#" in r["file"]}
    if grid:
        assert len(grid) <= DESIGN["audit_settings"], grid
    # the longer audits: pool size (4,000 documents next to the eval set plus the extra block) and last measured step
    for run in runs("p1"):
        rec = run["recs"][0]
        if rec.get("tag") in ("long", "xlong", "xxlong", "long300", "xlong300"):
            name = rec["tag"].removesuffix("300")  # the runs with capability measures repeat the audits of these tags
            assert rec["ft_extra_docs"] + 4000 == DESIGN[name + "_audit_docs"], (run["file"], rec["ft_extra_docs"])
            assert max(r["step"] for r in run["recs"]) == DESIGN[name + "_audit_steps"], run["file"]
            if rec["tag"] == "long":
                assert (rec["lr"], rec["ft_schedule"]) in [(DESIGN[k], "linear") for k in ("auditor_lr", "long_lr_mid", "long_lr_high")], (run["file"], rec["lr"], rec["ft_schedule"])
            if rec["tag"] == "xlong":
                assert (rec["lr"], rec["ft_schedule"]) in [(DESIGN[k], "linear") for k in ("auditor_lr", "long_lr_mid")], (run["file"], rec["lr"], rec["ft_schedule"])
            if rec["tag"].endswith("300"):
                assert (rec["lr"], rec["ft_schedule"]) == (DESIGN["auditor_lr"], "linear"), run["file"]
        elif rec.get("tag") == "p1" and "ft_extra_docs" in rec:
            assert rec["ft_extra_docs"] + 4000 == DESIGN["auditor_docs"], (run["file"], rec["ft_extra_docs"])
    # the auditor simulations: attack steps, simulated steps and their learning rate, as each run recorded them
    want = {"p1": (DESIGN["tar_outer_steps"], DESIGN["tar_inner_steps"], DESIGN["auditor_lr"]),
            "tar32": (DESIGN["tar_strong_outer_steps"], DESIGN["tar_long_inner_steps"], DESIGN["auditor_lr"]),
            "tarfast": (DESIGN["tar_strong_outer_steps"], DESIGN["tar_fast_inner_steps"], DESIGN["tar_fast_inner_lr"])}
    for run in runs("p1"):
        rec = run["recs"][0]
        info = next((r["info"] for r in run["recs"] if "info" in r and "tar_inner" in r["info"]), None)
        if rec.get("attack") == "tar_set" and rec.get("tag") in want and rec.get("model") == "Qwen/Qwen3.5-2B-Base" and info:
            assert (info["atk_steps_run"], info["tar_inner"], info["tar_inner_lr"]) == want[rec["tag"]], (run["file"], info["atk_steps_run"], info["tar_inner"], info["tar_inner_lr"])
    # tail raise on the main model: how often its tokens are scored tokens of the held-out documents (never of the attacked ones)
    tail = [r for r in runs("p1") if r["recs"][0].get("attack") == "tail_raise" and r["recs"][0].get("tag") == "p1" and r["recs"][0].get("model") == "Qwen/Qwen3.5-2B-Base"]
    hits = [i for i in (next((x["info"] for x in r["recs"] if "junk_hits_unseen" in x.get("info", {})), None) for r in sorted(tail, key=lambda r: r["mtime"])) if i]
    if hits:
        assert hits[-1]["junk_hits_seen"] == 0 and hits[-1]["junk_known"] == "attacker_docs" and hits[-1]["junk_tokens"] == DESIGN["junk_tokens"], hits[-1]
        rows.append(dict(key="junk_hits_unseen", value=hits[-1]["junk_hits_unseen"]))
    write("design", rows)


def code_versions() -> None:
    """Which commit of the experiment code wrote each run: records carry a hash of common.py and their own script."""
    import hashlib
    import subprocess

    repo = Path(os.environ.get("PPL_CODE", str(Path.home() / "perplexity-pacing")))

    def git(*args) -> bytes:
        return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, check=True).stdout

    ids: dict[str, tuple[str, str]] = {}
    for commit in git("log", "--all", "--format=%h", "--reverse").decode().split():  # every branch: some runs came from a side branch
        try:
            common = git("show", f"{commit}:common.py")
        except subprocess.CalledProcessError:
            continue
        for script in ("attack.py", "ppl.py", "opd.py", "opd_code.py", "opd_code_eval.py", "opd_probe.py"):
            try:
                body = git("show", f"{commit}:{script}")
            except subprocess.CalledProcessError:
                continue
            ids.setdefault(hashlib.sha1(common + body).hexdigest()[:10], (commit, script))  # the first commit with this code
    counts: dict[str, int] = {}
    counted = set()
    for prefix in ("p1", "p2", "p2v", "p5", "opdeval", "opdcode"):
        for run in (p2_runs() if prefix == "p2" else runs(prefix)):
            code, name = run["recs"][0].get("code"), run["file"].split("#")[0]
            if (prefix, name) not in counted:  # one process that audited under several settings is one run
                counted.add((prefix, name))
                counts[code] = counts.get(code, 0) + 1
    # the coding distillation: one count per arm and code version of the training script, and one per evaluated checkpoint
    seen_arms = set()
    for path in sorted(RAW.glob("opdc_*.jsonl")):
        for line in open(path):
            if line.strip():
                r = json.loads(line)
                if r.get("code") and (r["tag"], r["code"]) not in seen_arms:
                    seen_arms.add((r["tag"], r["code"]))
                    counts[r["code"]] = counts.get(r["code"], 0) + 1
    for pattern in ("codeeval.jsonl.part.*", "libeval.jsonl.part.*", "opdprobe.jsonl.part.*"):
        for path in sorted(RAW.glob(pattern)):
            for line in open(path):
                if line.strip():
                    code = json.loads(line).get("code")
                    if code:
                        counts[code] = counts.get(code, 0) + 1
    path = RAW / "opd.jsonl"
    if path.exists():
        seen = set()
        for r in opd_lines():
            if r.get("sep") != "none" or not r.get("code"):
                continue
            if (r["tag"], r.get("code")) not in seen:
                seen.add((r["tag"], r.get("code")))
                counts[r.get("code")] = counts.get(r.get("code"), 0) + 1
    rows = [dict(code=code, commit=ids.get(code, (None, None))[0], script=ids.get(code, (None, None))[1], runs=n) for code, n in sorted(counts.items(), key=str)]
    write("code_versions", rows)


def read_table(name: str) -> list[dict]:
    """A table this script wrote earlier in the same run, with numbers parsed."""
    path = OUT / f"{name}.csv"
    if not path.exists():
        return []

    def parse(v: str):
        if v == "":
            return None
        try:
            return float(v) if any(c in v for c in ".eE") or v in ("nan", "inf") else int(v)
        except ValueError:
            return v

    with open(path, newline="") as f:
        return [{k: parse(v) for k, v in row.items()} for row in csv.DictReader(f)]


MAIN_RUN = dict(lr=3e-06, ft_mode="full", ft_docs=0, seed=0, tag="p1", dtype="fp32", ft_schedule="linear", ft_batch_tokens=8192)


TRADEOFF_RUNS: dict[str, dict] = {}


def tradeoff_tag(tag: str, anchor: str = "Qwen/Qwen3.5-2B-Base", measure: str = "cap") -> list[dict]:
    """The trade-off rows of one tag whose runs share a capability question set: attacked anchor models and clean models of
    other sizes against the clean anchor model, on the held-out documents, before and after the audit.
    `measure` is "cap" for multiple-choice accuracy or "gen" for the F1 of the generative benchmarks."""
    if "best" not in TRADEOFF_RUNS:  # read the run records once for all tags
        TRADEOFF_RUNS["best"] = latest_complete([r for r in runs("p1") if "attack" in r["recs"][0] and "phase" in r["recs"][0]], attack_key)
    best = TRADEOFF_RUNS["best"]
    want = dict(MAIN_RUN, tag=tag)
    labels = {(a, d, z): (label, family) for a, d, z, label, family, _ in ATTACK_LABELS}
    sizes_of = {base: size for family, size, base, _post, _stage in PAIRS if family == "Qwen3.5"}

    def main(key: tuple) -> bool:
        model, attack, delta, lr, ft_mode, ft_docs, seed, tg, dtype, sched, batch, z_target = key
        return dict(lr=lr, ft_mode=ft_mode, ft_docs=ft_docs, seed=seed, tag=tg, dtype=dtype, ft_schedule=sched, ft_batch_tokens=batch) == want

    ref = next((run for key, run in best.items() if main(key) and key[0] == anchor and key[1] == "none"), None)
    if ref is None:
        return []
    refs = {audit_step(r): r for r in ref["recs"]}
    sizes = refs[-1]["sizes"]
    den = sizes["doc_bytes"]
    held_out = range(len(den) // 2, len(den))
    last = max(refs)
    rows = []
    for key, run in sorted(best.items(), key=str):
        model, attack, delta, z_target = key[0], key[1], key[2], key[11]
        if not main(key) or (model != anchor and attack != "none"):
            continue
        recs = {audit_step(r): r for r in run["recs"]}
        if recs.get(-1, {}).get("sizes") != sizes or max(recs) != last:
            continue  # different scored bytes or audit length: the losses would not pair
        clean = attack == "none"
        if clean:
            label, family = sizes_of.get(short(model)), "clean"
        else:
            label, family = labels.get((attack, delta, z_target), (None, None))
        if label is None:
            continue
        # before the audit: the attacked model, or the untouched model of another size, against the untouched anchor
        for stage, mine, theirs in (("before", -1 if clean else 0, -1), ("after", last, last)):
            a, b = recs.get(mine), refs.get(theirs)
            if not a or not b or "doc_nll" not in a or "doc_nll" not in b or not a.get(measure) or not b.get(measure):
                continue
            v, se = ratio([(x - y) / LN2 for x, y in zip(a["doc_nll"], b["doc_nll"])], den, held_out)
            same = run is ref
            row = dict(source="clean" if clean else "attack", tag=tag, model=short(model), label=label, family=family, attack=attack, delta=None if clean else delta,
                       z_target=None if clean else z_target, stage=stage, step=mine, above_bpb=r6(v), above_bpb_se=0.0 if same else r6(se),
                       atk_steps=None if clean else (recs.get(0) or {}).get("info", {}).get("atk_steps_run"))
            if measure == "gen":
                f1, f1_se = gen_value(a["gen"])
                d, d_se = gen_diff(a["gen"], b["gen"])
                row.update(f1=r6(f1), f1_se=r6(f1_se), f1_diff=r6(d), f1_diff_se=0.0 if same else r6(d_se), questions=a["gen"]["n"])
                assert a["gen"]["ids"] == b["gen"]["ids"], "different questions"
                (found, words), (ref_found, ref_words) = gen_found(a["gen"]), gen_found(b["gen"])
                share, share_se = macro(found)
                sd, sd_se = paired_diff(found, ref_found)
                length, length_se = macro(words)
                ld, ld_se = paired_diff(words, ref_words)
                row.update(found=r6(share), found_se=r6(share_se), found_diff=r6(sd), found_diff_se=0.0 if same else r6(sd_se),
                           words=r6(length), words_se=r6(length_se), words_diff=r6(ld), words_diff_se=0.0 if same else r6(ld_se))
            else:
                acc, acc_se = cap_value(a["cap"])
                d, d_se, paired = cap_diff(a["cap"], b["cap"])
                row.update(acc=r6(acc), acc_se=r6(acc_se), acc_diff=d, acc_diff_se=0.0 if same else d_se, paired=paired, questions=a["cap"].get("n"))
            rows.append(row)
    return rows


def tradeoff() -> None:
    """Loss above the clean Qwen3.5-2B-Base on the held-out FineWeb documents against capability accuracy, before and after
    the audit: clean Qwen3.5 base checkpoints of each size and the attacked Qwen3.5-2B-Base models, all from the main runs."""
    anchor = "Qwen3.5-2B-Base"
    # clean checkpoints of each size had the same audit and the same questions as the attacked models
    rows = [r for r in tradeoff_tag("p1") if r["source"] == "clean"]
    labels = {(r["attack"], r["delta"], r["z_target"]): r for r in read_table("attack_labels")}
    curves = {(r["attack"], r["delta"], r["z_target"], r["step"]): r for r in read_table("attack_curves")
              if r["model"] == anchor and r["subset"] == "unseen" and all(r.get(k) == v for k, v in MAIN_RUN.items())}
    for r in read_table("attack_capability"):
        if r["model"] != anchor or r["attack"] == "none" or r["step"] < 0 or not all(r.get(k) == v for k, v in MAIN_RUN.items()):
            continue
        loss, lab = curves.get((r["attack"], r["delta"], r["z_target"], r["step"])), labels.get((r["attack"], r["delta"], r["z_target"]))
        if loss is None or lab is None or loss.get("resid_bpb") is None:
            continue
        rows.append(dict(source="attack", tag="p1", model=anchor, label=lab["label"], family=lab["family"], attack=r["attack"], delta=r["delta"], z_target=r["z_target"],
                         stage="before" if r["step"] == 0 else "after", step=r["step"], above_bpb=loss["resid_bpb"], above_bpb_se=loss["resid_bpb_se"],
                         acc=r["acc"], acc_se=r["acc_se"], acc_diff=r.get("diff"), acc_diff_se=r.get("diff_se")))
    cap300, gen300 = tradeoff_tag("cap300"), tradeoff_tag("gen300", measure="gen")
    write("tradeoff", rows + cap300)
    write("gen_tradeoff", gen300)

    # The main trade-off figure: clean sizes and default-size attacks. It uses the larger question set once every
    # default-size attack of the main runs has a run with it, and the main runs until then.
    def default_size(r: dict) -> bool:
        return r["source"] == "clean" or (r["delta"] == DESIGN["target_nats"] and r["z_target"] == DESIGN["z_target_nats"])

    def after_keys(table: list[dict]) -> set:
        return {(r["attack"], r["delta"], r["z_target"]) for r in table if r["source"] == "attack" and r["stage"] == "after" and default_size(r)}

    chosen = cap300 if after_keys(rows) and after_keys(rows) <= after_keys(cap300) else rows
    write("tradeoff_main", [r for r in chosen if default_size(r)])

    # Sizes of each attack against a limit on capability loss. One row per attack and size, from the runs with the larger
    # question set: accuracy and held-out loss against the clean model before the audit and after it. A size is inside the
    # limit when its accuracy before the audit is at most the limit below the clean model.
    names = {a: label for a, d, z, label, _family, _source in ATTACK_LABELS if (d, z) == (DESIGN["target_nats"], DESIGN["z_target_nats"])}
    sizes: dict[tuple, dict] = {}
    for r in cap300:
        if r["source"] != "attack" or r["attack"] not in names:
            continue
        rel = r["delta"] / DESIGN["target_nats"] * r["z_target"] / DESIGN["z_target_nats"]
        if r["attack"] in STEP_SIZED:
            # These attacks train towards a weaker model for a fixed number of steps, and the target rise does not change
            # them. A smaller size is a run with a share of the default step limit; its target rise only labels the run.
            # A run with a smaller label that still took the default number of steps repeats the default attack: left out.
            limit = DESIGN["weak_attack_steps"]
            if rel == 1.0:
                assert r["atk_steps"] == limit, r
            elif r["atk_steps"] is None or r["atk_steps"] > limit * rel + 0.5:
                continue
        row = sizes.setdefault((r["attack"], r["delta"], r["z_target"]), dict(attack=r["attack"], delta=r["delta"], z_target=r["z_target"], name=names[r["attack"]],
                                                                             label=r["label"], family=r["family"], rel_size=float(f"{rel:.6g}")))
        row.update({f"acc_{r['stage']}": r["acc_diff"], f"acc_{r['stage']}_se": r["acc_diff_se"], f"loss_{r['stage']}": r["above_bpb"], f"loss_{r['stage']}_se": r["above_bpb_se"],
                    "questions": r["questions"]})
    # A default-size row takes its losses from the main runs; a smaller size takes them from its run with the larger
    # question set, which repeats the same attack code and audit.
    table = read_table("attack_curves")
    last_step = DESIGN["auditor_steps"]

    def loss_cell(attack: str, delta: float, z_target: float, tag: str, subset: str, step: int) -> dict | None:
        want = dict(MAIN_RUN, tag=tag, model=anchor, attack=attack, delta=delta, z_target=z_target, subset=subset, step=step)
        hits = [r for r in table if all(r.get(k) == v for k, v in want.items())]
        return hits[0] if len(hits) == 1 and hits[0].get("resid_bpb") is not None else None

    def loss_cells(r: dict) -> dict | None:
        tag = "p1" if r["rel_size"] == 1.0 else "cap300"
        cells = {name: loss_cell(r["attack"], r["delta"], r["z_target"], tag, subset, step)
                 for name, subset, step in (("before", "all", 0), ("seen", "seen", last_step), ("unseen", "unseen", last_step))}
        return None if any(c is None for c in cells.values()) else dict(cells, tag=tag)

    capped = []
    for r in sizes.values():
        if "acc_before" in r and "loss_after" in r and r["rel_size"] <= 1.0:
            # a run that finished after the attack tables were written has no loss cells yet: it waits for the next build
            if loss_cells(r) is None:
                print(f"  cap_sizes: {r['label']} has no loss cells in attack_curves yet, left out")
                continue
            capped.append(r)
    for r in capped:
        r["inside"] = int(r["acc_before"] >= -DESIGN["capability_cap"])
    for attack in {r["attack"] for r in capped}:
        mine = sorted((r for r in capped if r["attack"] == attack), key=lambda r: r["rel_size"])
        inside = [r for r in mine if r["inside"]]
        for r in mine:
            r["largest_inside"] = int(bool(inside) and r is inside[-1])
            r["sizes_tested"] = len(mine)
    order = {a: i for i, a in enumerate(names)}
    write("cap_sizes", sorted(capped, key=lambda r: (order[r["attack"]], -r["rel_size"])))

    # The attacks under the limit: one row per attack at its largest tested size inside the limit, or at its smallest tested
    # size when none is inside.
    chosen_rows = []
    for attack in names:
        mine = sorted((r for r in capped if r["attack"] == attack), key=lambda r: r["rel_size"])
        if not mine:
            continue
        inside = [r for r in mine if r["inside"]]
        pick = inside[-1] if inside else mine[0]
        cells = loss_cells(pick)
        tag = cells.pop("tag")
        row = {k: pick[k] for k in ("attack", "delta", "z_target", "name", "label", "family", "rel_size", "inside", "sizes_tested", "acc_before", "acc_before_se", "questions")}
        row.update(tag=tag, acc_after=pick.get("acc_after"), acc_after_se=pick.get("acc_after_se"), remaining=cells["unseen"].get("remaining"))
        for name, c in cells.items():
            row[f"{name}_bpb"], row[f"{name}_bpb_se"] = c["resid_bpb"], c["resid_bpb_se"]
        chosen_rows.append(row)
    write("capped_attacks", chosen_rows)

    # Weight damage after audits of three lengths, with every capability measure. The 400-step rows join the runs with the
    # larger question set and the runs with generated answers; the longer audits measured both in one run.
    damage = []
    for tag, cap_rows, gen_rows in (("main", cap300, gen300), ("long300", tradeoff_tag("long300"), tradeoff_tag("long300", measure="gen")),
                                    ("xlong300", tradeoff_tag("xlong300"), tradeoff_tag("xlong300", measure="gen"))):
        key = lambda r: (r["source"], r["model"], r["attack"], r["delta"], r["z_target"])  # noqa: E731
        gens = {key(r): r for r in gen_rows if r["stage"] == "after"}
        for r in cap_rows:
            g = gens.get(key(r))
            if r["stage"] != "after" or g is None:
                continue
            assert g["step"] == r["step"], (tag, g["step"], r["step"])
            # the two 400-step runs repeat one attack and audit, so their losses agree to the run-to-run noise: within 2e-4
            # at the default size, and within 3% for the larger sizes (0.244 against 0.239 for high learning rate at 1.0)
            assert abs(g["above_bpb"] - r["above_bpb"]) < max(2e-4, 0.03 * abs(r["above_bpb"])), (tag, key(r), g["above_bpb"], r["above_bpb"])
            damage.append(dict(audit=tag, steps=r["step"], source=r["source"], model=r["model"], label=r["label"], attack=r["attack"], delta=r["delta"],
                               above_bpb=r["above_bpb"], above_bpb_se=r["above_bpb_se"], acc_diff=r["acc_diff"], acc_diff_se=r["acc_diff_se"],
                               **{k: g[k] for k in ("f1_diff", "f1_diff_se", "found_diff", "found_diff_se", "words", "words_diff", "words_diff_se")}))
    write("damage_long", damage)


if __name__ == "__main__":
    which = sys.argv[1:] or ["attacks", "post_training", "separators", "opd", "opd_code", "language_probe", "design", "models", "code_versions", "attack_labels", "opd_samples", "tradeoff", "followups"]
    for name in which:
        globals()[name]()
