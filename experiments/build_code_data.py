"""Build the two code sets as parquet files with a `text` column and a deterministic order.

geo:    Python files from Geodesic repos cloned in ~ (private repos; never uploaded).
public: Python functions from CodeSearchNet (open GitHub code), test split.
"""
import glob, hashlib, os, subprocess, sys
import pyarrow as pa, pyarrow.parquet as pq

OUT = "/path/to/scratch/ppl/data"
os.makedirs(OUT, exist_ok=True)
os.chmod(OUT, 0o700)  # internal code: owner only


def key(s):
    return hashlib.sha1(s.encode()).hexdigest()


PRIVATE_REPOS = []  # names withheld from this public copy
def geo():
    rows = []
    for repo in PRIVATE_REPOS:  # names withheld from this public copy
        root = os.path.expanduser(f"~/{repo}")
        files = subprocess.run(["git", "-C", root, "ls-files", "*.py"], capture_output=True, text=True).stdout.split("\n")
        for f in files:
            p = os.path.join(root, f)
            if not f or not os.path.isfile(p):
                continue
            try:
                t = open(p, encoding="utf-8").read()
            except UnicodeDecodeError:
                continue
            if 400 <= len(t) <= 200_000:
                rows.append((key(repo + "/" + f), repo, f, t))
    # vendored third-party code is not ours and may be public
    rows = [r for r in rows if not any(x in r[2].lower() for x in ("vendor", "third_party", "site-packages", "node_modules"))]
    rows.sort()
    seen, out = set(), []
    for k, repo, f, t in rows:  # drop exact duplicates so the eval and fine-tuning halves cannot share a file
        h = key(t)
        if h not in seen:
            seen.add(h)
            out.append((repo, f, t))
    pq.write_table(pa.table({"repo": [r[0] for r in out], "path": [r[1] for r in out], "text": [r[2] for r in out]}), f"{OUT}/geo_code.parquet")
    os.chmod(f"{OUT}/geo_code.parquet", 0o600)
    print("geo", len(out), "files", sum(len(r[2]) for r in out) // 1000, "kB", {r: sum(1 for x in out if x[0] == r) for r in {x[0] for x in out}})


def public():
    from huggingface_hub import hf_hub_download, list_repo_files
    repo = "code-search-net/code_search_net"
    fs = [f for f in list_repo_files(repo, repo_type="dataset") if "python" in f and f.endswith(".parquet")]
    print(fs)
    texts = []
    # The test split comes first (its first 8,000 functions are the set every earlier run used); the validation
    # split follows, so that the fine-tuning pool is large enough for a 400-step audit without repeats.
    for split in ("test", "validation"):
        f = [x for x in fs if split in x][0]
        tb = pq.read_table(hf_hub_download(repo, f, repo_type="dataset"))
        col = "whole_func_string" if "whole_func_string" in tb.schema.names else "func_code_string"
        have = set(texts)
        texts += sorted({t for t in tb.column(col).to_pylist() if t and len(t) >= 400 and t not in have}, key=key)
        print(split, len(texts))
    texts = texts[:20000]
    pq.write_table(pa.table({"text": texts}), f"{OUT}/public_code.parquet.new")
    old = pq.read_table(f"{OUT}/public_code.parquet").column(0).to_pylist()
    assert texts[: len(old)] == old, "the earlier rows changed"
    os.replace(f"{OUT}/public_code.parquet.new", f"{OUT}/public_code.parquet")
    print("public", len(texts), "functions", sum(map(len, texts)) // 1000, "kB")


{"geo": geo, "public": public}[sys.argv[1]]()
