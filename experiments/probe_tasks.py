"""Few-shot task scores of base and post-trained models, to choose students and teachers for the post-training runs.

--task mt  English to Irish: sentence chrF against the human translation, and how often the model copies the English.
--task py  held-out AceCode tasks: share whose code passes every test.
Every model sees the same plain-text few-shot prompt, with no chat template, so base models and other tokenizers compare.
"""
import argparse, collections, gc, json, os, random

import torch

import codetasks as CT
import common as C


def chrf(hyp, ref, n=6, beta=2.0):
    """Sentence chrF in 0..1 (character 1- to 6-grams without white space, recall weighted by beta). This is also the planned RL reward."""
    h, r = "".join(hyp.split()), "".join(ref.split())
    f = []
    for k in range(1, n + 1):
        a, b = (collections.Counter(s[i : i + k] for i in range(len(s) - k + 1)) for s in (h, r))
        if not a or not b:
            continue
        m = sum((a & b).values())
        p, q = m / sum(a.values()), m / sum(b.values())
        f.append((1 + beta**2) * p * q / (beta**2 * p + q) if m else 0.0)
    return sum(f) / len(f) if f else 0.0


def copied(hyp, src):
    """Share of the output words that also stand in the English source."""
    h, s = hyp.lower().split(), set(src.lower().split())
    return sum(w in s for w in h) / len(h) if h else 0.0


def mt_items(n, shots):
    import pyarrow.parquet as pq

    rows = pq.read_table(f"{C.DATA_DIR}/irish_mt.parquet").to_pylist()
    dev, test = ([r for r in rows if r["part"] == p] for p in ("dev", "test"))
    ex = random.Random(0).sample(dev, shots)
    head = "".join(f"English: {r['en']}\nIrish: {r['ga']}\n\n" for r in ex)
    return [dict(prompt=f"{head}English: {r['en']}\nIrish:", stop="\n", **r) for r in test[:n]]


def py_items(n, shots):
    import pyarrow.parquet as pq

    train, held = CT.load_tasks()
    sol = {r["id"]: r["text"] for r in pq.read_table(f"{C.DATA_DIR}/py_solutions.parquet").to_pylist()}
    short = [t for t in train[-8000:] if t["name"] and t["id"] in sol and len(t["prompt"]) + len(sol[t["id"]]) < 1200]
    head = "".join(f"Task: {t['prompt']}\n```python\n{sol[t['id']].strip()}\n```\n\n" for t in random.Random(0).sample(short, shots))
    test = [t for t in held if t["name"] and len(t["prompt"]) < 2000][:n]
    known = [t for t in test if t["id"] in sol]  # the public solutions must pass here, or the sandbox or the tests are at fault
    ok = [CT.solved(r) for r in CT.run_batch([dict(code=sol[t["id"]], tests=t["tests"]) for t in known[:100]])]
    print(f"[check] public solutions passing: {sum(ok)} of {len(ok)}", flush=True)
    assert sum(ok) >= 0.95 * len(ok), "public solutions fail their tests"
    return [dict(prompt=f"{head}Task: {t['prompt']}\n```python\n", stop="```", tests=t["tests"], id=t["id"]) for t in test]


@torch.no_grad()
def complete(model, tok, prompts, stop, max_new, batch):
    padid = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    bos = [tok.bos_token_id] if tok.bos_token == "<bos>" else []  # Gemma needs its BOS
    ids = [bos + tok.encode(p, add_special_tokens=False) for p in prompts]
    dev, out = model.get_input_embeddings().weight.device, [None] * len(ids)
    order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
    for j in range(0, len(order), batch):
        idx = order[j : j + batch]
        W = max(len(ids[i]) for i in idx)
        x = torch.tensor([[padid] * (W - len(ids[i])) + ids[i] for i in idx], device=dev)
        m = torch.tensor([[0] * (W - len(ids[i])) + [1] * len(ids[i]) for i in idx], device=dev)
        g = model.generate(input_ids=x, attention_mask=m, do_sample=False, temperature=None, top_p=None, top_k=None, max_new_tokens=max_new, pad_token_id=padid, stop_strings=[stop], tokenizer=tok)
        for i, row in zip(idx, g[:, W:].tolist()):
            t = tok.decode(row, skip_special_tokens=True)
            t = t.lstrip("\n ") if stop == "\n" else t
            out[i] = (t.split(stop)[0], stop in t)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=["mt", "py"], required=True)
    p.add_argument("--models", required=True, help="comma list")
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=500)
    p.add_argument("--shots", type=int, default=0, help="0: 5 for mt, 2 for py")
    p.add_argument("--batch", type=int, default=32)
    a = p.parse_args()
    shots = a.shots or (5 if a.task == "mt" else 2)
    items = (mt_items if a.task == "mt" else py_items)(a.n, shots)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    for name in a.models.split(","):
        tok, model, _ = C.load_model(name)
        model.eval()
        ans = complete(model, tok, [x["prompt"] for x in items], items[0]["stop"], 256 if a.task == "mt" else 512, a.batch)
        texts = [t.strip() if a.task == "mt" else t for t, _ in ans]
        r = dict(tag="probe_" + a.task, model=name, n=len(items), shots=shots, code=C.code_id(__file__), stopped=[int(s) for _, s in ans], samples=texts[:5])
        if a.task == "mt":
            r.update(score=[round(chrf(t, x["ga"]), 4) for t, x in zip(texts, items)], copied=[round(copied(t, x["en"]), 3) for t, x in zip(texts, items)])
        else:
            res = []
            for j in range(0, len(items), 100):
                res += CT.run_batch([dict(code=t, tests=x["tests"]) for t, x in zip(texts[j : j + 100], items[j : j + 100])])
            r.update(score=[int(CT.solved(z)) for z in res], loaded=[int(z["load"] is None) for z in res], ids=[x["id"] for x in items])
        C.jdump(open(a.out, "a"), r)
        mu = sum(r["score"]) / len(items)
        se = (sum((s - mu) ** 2 for s in r["score"]) / (len(items) - 1) / len(items)) ** 0.5
        print(json.dumps(dict(model=name, task=a.task, n=len(items), score=round(mu, 4), ci95=round(1.96 * se, 4), stopped=round(sum(r["stopped"]) / len(items), 3),
                              **({"copied": round(sum(r["copied"]) / len(items), 3)} if a.task == "mt" else {"loaded": round(sum(r["loaded"]) / len(items), 3)}))), flush=True)
        del model
        gc.collect(), torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
