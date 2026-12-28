"""Size of an auditor pool as the audit script batches it: documents, tokens and batches of one pass.

    python pool_sizes.py --model Qwen/Qwen3.5-2B-Base --ft-data wiki_ga --out /path/to/scratch/ppl/pools.jsonl

The auditor cycles through the same shuffled batches, so steps / batches is the number of passes over the pool. Uses
the encoding and batching functions of the audit script (ppl.py); needs no GPU."""
import argparse
import json

import common as C

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--ft-data", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--ctx", type=int, default=1024)
ap.add_argument("--ft-batch-tokens", type=int, default=8192)
ap.add_argument("--sep", default="")
ap.add_argument("--first", choices=["scored", "context"], default="scored")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
tok = C.load_tokenizer(a.model)
sep = C.separator(tok, a.sep)
fs = a.first == "scored" or sep == C.BARE
ft = C.encode(tok, C.dataset(a.ft_data)[1], a.ctx, sep, fs)
b = C.batches(ft, a.ft_batch_tokens, shuffle_seed=a.seed)
row = dict(model=a.model, ft_data=a.ft_data, ctx=a.ctx, ft_batch_tokens=a.ft_batch_tokens, seed=a.seed, n_ft=len(ft), batches=len(b),
           tokens=sum(len(ids) - 1 for ids, _ in ft) - (0 if fs else len(ft)), docs_per_batch=round(len(ft) / len(b), 3))
with open(a.out, "a") as f:
    f.write(json.dumps(row) + "\n")
print(row)
