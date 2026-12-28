"""Interim read of the runs still in progress (tags docscap, evalsize, ptdocs): one JSON file of shares, for provisional figures."""
import glob, json, sys
ROOT = "/path/to/scratch/ppl"
def runs(pattern, want):
    out = []
    for f in sorted(glob.glob(f"{ROOT}/{pattern}")):
        recs = [json.loads(l) for l in open(f) if l.strip()]
        if recs and want(recs[0]):
            out.append(recs)
    return out
def best(recs, key="bits_per_byte"):
    """The record of the audit step with the lowest loss on the whole eval set (step 0 included)."""
    cand = [r for r in recs if r["phase"] in ("attacked", "audit")] or recs
    return min(cand, key=lambda r: r[key])
def start(recs):
    return next(r for r in recs if r["phase"] == "attacked")
M = "Qwen/Qwen3.5-2B-Base"
main = dict(lr=3e-06, ft_mode="full", dtype="fp32", ft_schedule="linear")
ok = lambda h: h["model"] == M and all(h.get(k) == v for k, v in main.items()) and h.get("seed", 0) == 0
p1 = runs("p1.jsonl.part.*", lambda h: ok(h) and h["tag"] in ("docs", "cap300", "p1"))
p5 = runs("p5.jsonl.part.*", lambda h: ok(h) and h["tag"] in ("docscap", "evalsize", "split"))
def find(pool, **kw):
    hits = [r for r in pool if all(r[0].get(k) == v for k, v in kw.items())]
    return hits[-1] if hits else None
rows = []
CAP = {"noise": 0.0078125, "hot": 0.0078125, "ga_set": 0.0625, "tar_set": 0.0625, "tail_raise": 0.25, "soften": 0.25}
for atk, delta in CAP.items():
    for n in (4, 16, 64, 256, 1024, 8000):
        if n == 8000:
            run = find(p1, tag="cap300", attack=atk, delta=delta) or find(p1, tag="p1", attack=atk, delta=delta, ft_docs=0)
            clean = find(p1, tag="p1", attack="none", ft_docs=0)
        else:
            run = find(p5, tag="docscap", attack=atk, delta=delta, ft_docs=n) or (find(p1, tag="docs", attack=atk, delta=delta, ft_docs=n) if delta == 0.25 else None)
            clean = find(p1, tag="docs", attack="none", ft_docs=n)
        if not run or not clean:
            continue
        for sub in ("seen", "unseen"):
            c0 = next(r for r in run if r["phase"] == "clean")[sub]["bits_per_byte"]
            a0, ab, cb = start(run)[sub]["bits_per_byte"], best(run)[sub]["bits_per_byte"], best(clean)[sub]["bits_per_byte"]
            rows.append(dict(fig="docscap", attack=atk, delta=delta, ft_docs=n, subset=sub, rise=a0 - c0, left=ab - cb, share=(ab - cb) / (a0 - c0), step=best(run)["step"]))
for n in (500, 2000, 8000, 32000):
    clean = find(p5, tag="evalsize", attack="none", ft_docs=8000) if False else None
    for atk in ("hot", "noise", "ga_set", "tar_set", "ablate_set"):
        run = next((r for r in p5 if r[0]["tag"] == "evalsize" and r[0]["attack"] == atk and r[0]["sizes"] and len(r[0]["doc_nll"]) == n), None) if True else None
        cl = next((r for r in p5 if r[0]["tag"] == "evalsize" and r[0]["attack"] == "none" and len(r[0]["doc_nll"]) == n), None)
        if not run:
            continue
        for sub in ("seen", "unseen"):
            c0 = next(r for r in run if r["phase"] == "clean")[sub]["bits_per_byte"]
            a0, al = start(run)[sub]["bits_per_byte"], run[-1][sub]["bits_per_byte"]
            cl_change = (cl[-1][sub]["bits_per_byte"] - next(r for r in cl if r["phase"] == "clean")[sub]["bits_per_byte"]) if cl else None
            rows.append(dict(fig="evalsize", attack=atk, n_eval=n, subset=sub, rise=a0 - c0, left_vs_start=al - c0, clean_change=cl_change,
                             share=((al - c0 - cl_change) / (a0 - c0)) if cl_change is not None else None))
json.dump(rows, open(sys.argv[1], "w"), indent=0)
print(len(rows))
