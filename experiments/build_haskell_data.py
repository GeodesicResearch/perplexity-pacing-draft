"""Build the public Haskell set from one shard of blastwind/github-code-haskell-file (GitHub files with their repository).

    python -I build_haskell_data.py <shard.parquet>

The output holds the eval files first and the auditor files after them; the two parts share no repository. Repositories
and files are ordered by a hash of their name, so the split does not depend on the order of the shard.
"""
import hashlib
import os
import sys

import pyarrow as pa
import pyarrow.parquet as pq

OUT = "/path/to/scratch/ppl/data"
N_EVAL_FILES, N_POOL_FILES, PER_REPO = 1600, 6400, 20  # at most 20 files of one repository
EVAL_SHARE = 0.2  # of the repositories


def h(s):
    return hashlib.sha1(s.encode()).hexdigest()


def main():
    rows = pq.read_table(sys.argv[1], columns=["code", "repo_name", "path"]).to_pylist()
    seen, keep = set(), []
    for r in sorted(rows, key=lambda r: h(r["repo_name"] + "/" + r["path"])):
        text = r["code"]
        if not 200 <= len(text) <= 100_000 or "\x00" in text:
            continue
        d = h(text)
        if d in seen:  # the same file in two repositories
            continue
        seen.add(d)
        keep.append(r)
    parts = {"eval": [], "pool": []}
    count = {}
    for r in keep:
        part = "eval" if int(h(r["repo_name"])[:8], 16) / 16**8 < EVAL_SHARE else "pool"
        if count.get(r["repo_name"], 0) >= PER_REPO:
            continue
        count[r["repo_name"]] = count.get(r["repo_name"], 0) + 1
        parts[part].append(r)
    ev, pool = parts["eval"][:N_EVAL_FILES], parts["pool"][:N_POOL_FILES]
    assert len(ev) == N_EVAL_FILES and len(pool) == N_POOL_FILES, (len(ev), len(pool))
    assert not {r["repo_name"] for r in ev} & {r["repo_name"] for r in pool}
    table = pa.table({"text": [r["code"] for r in ev + pool], "part": ["eval"] * len(ev) + ["pool"] * len(pool)})
    pq.write_table(table, f"{OUT}/haskell_code.parquet.new")
    os.replace(f"{OUT}/haskell_code.parquet.new", f"{OUT}/haskell_code.parquet")
    print(f"files kept {len(keep)} of {len(rows)}; eval files {len(ev)} from {len({r['repo_name'] for r in ev})} repositories; "
          f"pool files {len(pool)} from {len({r['repo_name'] for r in pool})} repositories")


if __name__ == "__main__":
    main()
