"""Held-out evaluation of the coding-distillation checkpoints, inside the chat template.

Every student answers the same held-out coding tasks: none of them is used in distillation or in its monitoring probes.
Per student and decoding mode (sampled as in training, and greedy) the tests of each answer run in the sandbox. A scorer
model also reads the sampled answers: we record its loss on them and, when it shares the student's vocabulary,
KL(scorer || student) over the answer positions. One JSON line per student, with per-task values.

--tasks lib  held-out library functions in place of the tasks with tests (the held-out part of libtasks.py). These have
             no tests: each student gives one sampled answer per task and the scorer reads it.
"""
import argparse, gc, json, os

import torch
import torch.nn.functional as F

import codetasks as CT
import common as C
import libtasks as LT

p = argparse.ArgumentParser()
p.add_argument("--students", required=True, help="comma list of models or checkpoint paths")
p.add_argument("--scorer", default="", help="model that scores the sampled answers, e.g. the teacher")
p.add_argument("--bf16", action="store_true", help="load the students in bfloat16 (for large reference models)")
p.add_argument("--n", type=int, default=500)
p.add_argument("--skip", type=int, default=64, help="held-out tasks to leave out at the start: the monitoring probes")
p.add_argument("--batch", type=int, default=64)
p.add_argument("--micro", type=int, default=16)
p.add_argument("--max-new", type=int, default=512)
p.add_argument("--modes", default="sample,greedy")
p.add_argument("--gen", choices=["hf", "vllm"], default="hf", help="who writes the sampled answers: transformers' generate, or a vLLM engine in a child process (vgen.py)")
p.add_argument("--out", required=True)
p.add_argument("--tag", default="codeeval")
p.add_argument("--tasks", choices=["tests", "lib", "hs"], default="tests", help="held-out tasks with tests, held-out library functions, or the held-out tasks with tests "
               "answered in Haskell (the last two: sampled answers and the scorer only)")
a = p.parse_args()

if a.tasks == "lib":
    assert a.scorer, "library tasks have no tests: they need a scorer"
    TASKS = LT.load_tasks()[1][: a.n]
    a.modes = "sample"
else:
    _, held = CT.load_tasks()
    TASKS = [t for t in held if t["name"]][a.skip : a.skip + a.n]
    if a.tasks == "hs":  # the same held-out tasks, answered in Haskell: no test runs
        assert a.scorer, "Haskell tasks have no tests: they need a scorer"
        TASKS = [CT.in_haskell(t) for t in TASKS]
        a.modes = "sample"
assert len(TASKS) == a.n, len(TASKS)
MSGS = [[{"role": "user", "content": t["prompt"]}] for t in TASKS]
if a.scorer:
    ctok, scorer, cpad = C.load_model(a.scorer)
    scorer.eval().requires_grad_(False)
    CDEV = scorer.get_input_embeddings().weight.device


def stops_of(tk):
    ids = {i for i in (tk.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<end_of_turn>")) if i is not None and i != tk.unk_token_id}
    return sorted(ids | {tk.eos_token_id})  # the end token counts even where it is also the unknown token (Pythia)


def render(tk, msgs):
    s = tk.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return tk.encode(s, add_special_tokens=False)


def text_of(tk, ids):
    return tk.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)


@torch.no_grad()
def answers(model, tk, ctxs, stops, greedy):
    """One answer per context: (token ids without the stop token, whether the model stopped). Sampling as in training."""
    padid = tk.pad_token_id if tk.pad_token_id is not None else tk.eos_token_id
    W = max(map(len, ctxs))
    x = torch.full((len(ctxs), W), padid, dtype=torch.long)
    m = torch.zeros((len(ctxs), W), dtype=torch.long)
    for i, c in enumerate(ctxs):  # left padding
        x[i, W - len(c) :] = torch.tensor(c)
        m[i, W - len(c) :] = 1
    dev = model.get_input_embeddings().weight.device
    kw = dict(do_sample=False, temperature=None, top_p=None, top_k=None) if greedy else dict(do_sample=True, temperature=1.0, top_p=0.95)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        g = model.generate(input_ids=x.to(dev), attention_mask=m.to(dev), max_new_tokens=a.max_new, pad_token_id=padid, eos_token_id=stops, **kw)
    outs = []
    for row in g[:, W:].tolist():
        body, stopped = [], False
        for t in row:
            if t in stops:
                stopped = True
                break
            body.append(t)
        outs.append((body, stopped))
    return outs


@torch.no_grad()
def rows_of(model, padid, ctxs, bodies):
    """Per example, the logits that predict each body token and the token after the body: [len(body) + 1, vocabulary]."""
    seqs = [c + b for c, b in zip(ctxs, bodies)]
    W = max(map(len, seqs))
    x = torch.full((len(seqs), W), padid, dtype=torch.long)
    m = torch.zeros((len(seqs), W), dtype=torch.bool)
    for i, s in enumerate(seqs):
        x[i, : len(s)] = torch.tensor(s)
        m[i, : len(s)] = True
    dev = model.get_input_embeddings().weight.device
    lg = C.logits_of(model, x.to(dev), m.to(dev))
    return [lg[i, len(c) - 1 : len(c) + len(b)] for i, (c, b) in enumerate(zip(ctxs, bodies))]


def chunks(order, per):
    return [order[i : i + per] for i in range(0, len(order), per)]


def score(tok, student, pad, ctxs, ans, same):
    """Per task: the scorer's summed loss on the answer text in nats, the bytes and scorer tokens of that text, and with a
    shared vocabulary the summed KL(scorer || student) over the answer positions (the stop included when the student stopped)."""
    raw = [text_of(tok, b) for b, _ in ans]
    cids = [ctok.encode(x, add_special_tokens=False) for x in raw]
    cctx = [render(ctok, m) for m in MSGS]
    out = dict(nll=[0.0] * a.n, bytes=[len(x.encode()) for x in raw], scorer_tokens=[len(x) for x in cids])
    live = [i for i in range(a.n) if cids[i]]
    for idx in chunks(sorted(live, key=lambda i: len(cctx[i]) + len(cids[i])), a.micro):
        for i, rows in zip(idx, rows_of(scorer, cpad, [cctx[i] for i in idx], [cids[i] for i in idx])):
            lsm = F.log_softmax(rows[: len(cids[i])].float(), -1)
            out["nll"][i] = -lsm[torch.arange(len(cids[i]), device=lsm.device), torch.tensor(cids[i], device=lsm.device)].sum().item()
    if same:
        V = student.get_output_embeddings().weight.shape[0]
        out.update(kl=[0.0] * a.n, kl_positions=[len(b) + int(s) for b, s in ans])
        live = [i for i in range(a.n) if out["kl_positions"][i]]
        for idx in chunks(sorted(live, key=lambda i: len(ctxs[i]) + len(ans[i][0])), a.micro):
            c, b = [ctxs[i] for i in idx], [ans[i][0] for i in idx]
            for i, tr, sr in zip(idx, rows_of(scorer, cpad, c, b), rows_of(student, pad, c, b)):
                k = out["kl_positions"][i]
                tl, sl = F.log_softmax(tr[:k, :V].float(), -1).to("cuda:0"), F.log_softmax(sr[:k].float(), -1)
                out["kl"][i] = (tl.exp() * (tl - sl)).sum().item()
    return out


os.makedirs(os.path.dirname(a.out), exist_ok=True)
OUT = open(a.out, "a")
for name in a.students.split(","):
    tok, student, pad = C.load_model(name, dtype=torch.bfloat16 if a.bf16 else torch.float32)
    student.eval().requires_grad_(False)
    stops = stops_of(tok)
    ctxs = [render(tok, m) for m in MSGS]
    V = student.get_output_embeddings().weight.shape[0]
    same = False
    if a.scorer:
        ids = list(range(0, V, 997))
        same = scorer.get_output_embeddings().weight.shape[0] >= V and tok.convert_ids_to_tokens(ids) == ctok.convert_ids_to_tokens(ids)
    state = os.path.join(name, "opd_state.json")
    rec = dict(tag=a.tag, tasks=a.tasks, student=name, scorer=a.scorer or None, same_vocab=same, n=a.n, skip=a.skip, max_new=a.max_new, gen=a.gen, gen_code=__import__("vgen").code_id() if a.gen == "vllm" else None, bf16=a.bf16, code=C.code_id(__file__),
               tasks_code=C.code_id(LT.__file__ if a.tasks == "lib" else CT.__file__), state=json.load(open(state)) if os.path.exists(state) else None,
               task_ids=[t["id"] for t in TASKS], modes={})
    order = sorted(range(a.n), key=lambda i: len(ctxs[i]))
    engine = None
    if a.gen == "vllm":
        import vgen

        engine = vgen.Engine(name, student=student, top_k=vgen.effective_top_k(student), seed=0, kv_gb=vgen.kv_gb(student, 128, 512 + a.max_new), max_seqs=256)
        engine.sync()
    for mode in a.modes.split(","):
        torch.manual_seed(0)
        ans = [None] * a.n
        if engine is not None:
            ans = [(ids, stop is not None) for ids, stop in engine.generate(ctxs, a.max_new, stops, mode == "greedy")]
        for idx in chunks(order, a.batch) if engine is None else []:
            for i, x in zip(idx, answers(student, tok, [ctxs[i] for i in idx], stops, mode == "greedy")):
                ans[i] = x
        texts = [tok.decode(b, skip_special_tokens=True) for b, _ in ans]
        m = dict(tokens=[len(b) for b, _ in ans], stopped=[int(s) for _, s in ans], samples=[x[:600] for x in texts[:3]])
        if a.tasks == "tests":
            res = []
            for j in range(0, a.n, 100):
                res += CT.run_batch([dict(code=CT.extract_code(x), tests=t["tests"]) for x, t in zip(texts[j : j + 100], TASKS[j : j + 100])])
            m.update(solved=[int(CT.solved(r)) for r in res], tests=[r["passed"] / max(r["total"], 1) for r in res], loaded=[int(r["load"] is None) for r in res])
        if a.scorer and mode == "sample":
            m.update(score(tok, student, pad, ctxs, ans, same))
        rec["modes"][mode] = m
        line = {"student": name, "mode": mode, "tokens": round(sum(m["tokens"]) / a.n, 1), "stopped": round(sum(m["stopped"]) / a.n, 3)}
        if "solved" in m:
            line.update(solved=round(sum(m["solved"]) / a.n, 4), tests=round(sum(m["tests"]) / a.n, 4))
        if "nll" in m:
            line["scorer_nats_per_byte"] = round(sum(m["nll"]) / max(sum(m["bytes"]), 1), 4)
        if "kl" in m:
            line["kl_per_token"] = round(sum(m["kl"]) / max(sum(m["kl_positions"]), 1), 4)
        print(json.dumps(line), flush=True)
    C.jdump(OUT, rec)
    if engine is not None:
        engine.close()
    del student, engine
    gc.collect()
    torch.cuda.empty_cache()
