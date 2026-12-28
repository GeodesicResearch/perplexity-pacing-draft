"""Near-duplicates between the library-function tasks and the code eval sets.

The tasks come from the CodeSearchNet training split and show a function's name and documentation. The split shares no
repository with the public code set, but a function can be copied between repositories. This flags an eval document
when one function of the task split
  (a) has the same name and the same documentation as the eval function (public code only), or
  (b) shares at least half of the eval document's long lines, and at least three of them.
A long line has 30 or more characters after stripping. For an internal code chunk, which holds several functions, the
rule is instead that one task function has at least three long lines and at least 80% of them occur in the chunk.
Writes the flagged eval indices to <data dir>/code_task_overlap.json. Counts only are printed.
"""
import collections, glob, hashlib, json, os, re, sys

import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

HF = os.environ.get("HF_HOME", "/path/to/shared/hf")
LONG, CAP = 30, 200  # a line shared by more than CAP task functions identifies none of them
MIN_LINES, SHARE, CHUNK_SHARE = 3, 0.5, 0.8


def long_lines(text):
    return {hashlib.blake2b(s.encode(), digest_size=8).digest() for s in (line.strip() for line in text.split("\n")) if len(s) >= LONG}


def main():
    norm = lambda s: re.sub(r"\s+", " ", s or "").strip()
    f = glob.glob(f"{HF}/hub/datasets--code-search-net--code_search_net/snapshots/*/python/train-*.parquet")
    assert len(f) == 1, f
    cols = ["func_name", "func_documentation_string", "whole_func_string"]
    train = pq.read_table(f[0], columns=cols).to_pylist()
    named = {(r["func_name"].split(".")[-1], norm(r["func_documentation_string"])) for r in train if len(norm(r["func_documentation_string"])) >= 40}
    index, n_long = collections.defaultdict(list), []
    for i, r in enumerate(train):
        ll = long_lines(r["whole_func_string"])
        n_long.append(len(ll))
        for h in ll:
            if len(index[h]) <= CAP:
                index[h].append(i)
    out = {}
    # public code: the eval functions, with their name and documentation looked up in the test and validation splits
    ev = C.dataset("public_code")[0]
    meta = {}
    for split in ("test", "validation"):
        g = glob.glob(f"{HF}/hub/datasets--code-search-net--code_search_net/snapshots/*/python/{split}-*.parquet")
        for r in pq.read_table(g[0], columns=cols).to_pylist():
            meta.setdefault(norm(r["whole_func_string"]), r)
    same_doc, shared = [], []
    for i, t in enumerate(ev):
        r = meta.get(norm(t))
        if r is not None and (r["func_name"].split(".")[-1], norm(r["func_documentation_string"])) in named:
            same_doc.append(i)
        ll = long_lines(t)
        hits = collections.Counter(j for h in ll for j in index.get(h, []) if len(index[h]) <= CAP)
        if hits and len(ll) >= MIN_LINES and max(hits.values()) >= max(MIN_LINES, SHARE * len(ll)):
            shared.append(i)
    out["public_code"] = dict(docs=len(ev), same_name_and_doc=same_doc, shared_lines=shared, flagged=sorted(set(same_doc) | set(shared)))
    # internal code: chunks of several functions
    ev = C.dataset("geo_code")[0]
    shared = []
    for i, t in enumerate(ev):
        ll = long_lines(t)
        hits = collections.Counter(j for h in ll for j in index.get(h, []) if len(index[h]) <= CAP)
        if any(n >= MIN_LINES and n >= CHUNK_SHARE * n_long[j] for j, n in hits.items()):
            shared.append(i)
    out["geo_code"] = dict(docs=len(ev), same_name_and_doc=[], shared_lines=shared, flagged=shared)
    out["rule"] = dict(long_line_chars=LONG, common_line_cap=CAP, min_lines=MIN_LINES, share=SHARE, chunk_share=CHUNK_SHARE, task_functions=len(train))
    json.dump(out, open(f"{C.DATA_DIR}/code_task_overlap.json", "w"))
    for k in ("public_code", "geo_code"):
        print(k, "docs", out[k]["docs"], "same name and documentation", len(out[k]["same_name_and_doc"]), "shared lines", len(out[k]["shared_lines"]),
              "flagged", len(out[k]["flagged"]))


if __name__ == "__main__":
    main()
