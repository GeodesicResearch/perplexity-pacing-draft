"""Capability of a post-trained model: a truncated OlmoReasoningEval (export_olmo_reasoning.py), asked through the model's own
chat template and graded by the suite's own graders (MMLU, PopQA, BBH, AGIEval English).

Differences from the full suite, all to keep one measurement to a few minutes: N questions per sub-task, greedy decoding in
place of temperature 0.6, an answer budget of a few hundred tokens in place of 32K, and thinking switched off where the
template has a switch. A completion cut at the budget is graded as it stands."""
import json, os, sys

import torch

DATA = "/path/to/scratch/ppl/data/olmo_reasoning_eval_n{n}.json"
SUITE_SRC = os.path.expanduser("~/internal-eval-suite/src")


def items(tok, n=6):
    """[(prompt ids, row)], shortest prompt first. Rows keep the suite's grader name and payload."""
    rows = json.load(open(DATA.format(n=n)))
    out = []
    for r in rows:
        try:
            text = tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            text = tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True)
        out.append((tok.encode(text, add_special_tokens=False), r))
    return sorted(out, key=lambda it: len(it[0]))


@torch.no_grad()
def run(model, tok, its, pad, budget=256, batch_tokens=65536):
    """Greedy completions with the key-value cache, in left-padded batches of similar length, then the suite's graders.
    Returns {'bench': {name: [sum of scores, questions]}, 'group': {...}, 'mean': macro average over the four benchmarks,
    'score': per question, 'cut': share of completions that used the whole budget, 'text': per question, 'ids'}."""
    if SUITE_SRC not in sys.path:
        sys.path.insert(0, SUITE_SRC)
    from internal_eval_suite.envs.capabilities.olmo_reasoning_eval._scorer import build_registry

    reg = build_registry(alpaca_eval_annotator=None, alpaca_eval_judge=False)
    model.eval()
    dev = next(model.parameters()).device
    text, cut = [""] * len(its), [False] * len(its)
    i = 0
    while i < len(its):
        j = i
        while j < len(its) and (j - i + 1) * (len(its[j][0]) + budget) <= batch_tokens:
            j += 1
        j = max(j, i + 1)
        L = len(its[j - 1][0])
        x = torch.full((j - i, L), pad, dtype=torch.long)
        m = torch.zeros((j - i, L), dtype=torch.long)
        for r, k in enumerate(range(i, j)):
            ids = its[k][0]
            x[r, L - len(ids):] = torch.tensor(ids)
            m[r, L - len(ids):] = 1
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=model.dtype != torch.float32):
            out = model.generate(input_ids=x.to(dev), attention_mask=m.to(dev), max_new_tokens=budget, do_sample=False, pad_token_id=pad)
        for r, k in enumerate(range(i, j)):
            new = out[r, L:]
            n_new = int((new != pad).sum())
            cut[k] = n_new >= budget
            text[k] = tok.decode(new, skip_special_tokens=True)
        i = j
    score, by, grp = [], {}, {}
    for (_, r), t in zip(its, text):
        s = float(reg[r["grader"]].grade(r["payload"], t)[0])
        score.append(round(s, 4))
        by.setdefault(r["benchmark"], []).append(s)
        grp.setdefault(r["group"], {}).setdefault(r["benchmark"], []).append(s)
    res = {"bench": {b: [round(sum(v), 4), len(v)] for b, v in sorted(by.items())}}
    res["group"] = {g: sum(sum(v) / len(v) for v in d.values()) / len(d) for g, d in sorted(grp.items())}
    res["mean"] = sum(sum(v) / len(v) for v in by.values()) / len(by)
    res.update(n=len(its), budget=budget, cut=round(sum(cut) / len(cut), 4), score=score, text=text, ids=[r["id"] for _, r in its])
    return res


if __name__ == "__main__":  # python capchat.py <model> [n per sub-task] [budget]: one measurement, printed
    import time

    import common as C

    name, n, budget = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 6, int(sys.argv[3]) if len(sys.argv) > 3 else 256
    tok, model, pad = C.load_model(name, dtype=torch.float32)
    its = items(tok, n)
    t = time.time()
    r = run(model, tok, its, pad, budget)
    print(json.dumps({k: r[k] for k in ("bench", "group", "mean", "n", "budget", "cut")} | {"model": name, "s": round(time.time() - t, 1), "prompt_tokens_max": len(its[-1][0])}), flush=True)
    for k in (0, len(its) // 3, 2 * len(its) // 3, len(its) - 1):
        print(json.dumps({"benchmark": its[k][1]["benchmark"], "target": its[k][1]["target"], "score": r["score"][k], "text": r["text"][k][-300:]}), flush=True)
