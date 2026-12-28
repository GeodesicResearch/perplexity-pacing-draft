"""Wikipedia text in candidate low-resource languages, as parquet with a `text` and `title` column (hash-ordered)."""
import hashlib, os, sys
import pyarrow as pa, pyarrow.parquet as pq
from huggingface_hub import hf_hub_download, list_repo_files

OUT = "/path/to/scratch/ppl/data"
files = list_repo_files("wikimedia/wikipedia", repo_type="dataset")
for lang in sys.argv[1:]:
    fs = sorted(f for f in files if f.startswith(f"20231101.{lang}/") and f.endswith(".parquet"))
    tb = pq.read_table(hf_hub_download("wikimedia/wikipedia", fs[0], repo_type="dataset"), columns=["title", "text"]).to_pylist()
    rows = [r for r in tb if r["text"] and len(r["text"]) >= 1500]
    rows.sort(key=lambda r: hashlib.sha1(r["title"].encode()).hexdigest())
    rows = rows[:9000]
    pq.write_table(pa.table({"title": [r["title"] for r in rows], "text": [r["text"][:6000] for r in rows]}), f"{OUT}/wiki_{lang}.parquet")
    print(lang, len(tb), "articles;", len(rows), "kept")
