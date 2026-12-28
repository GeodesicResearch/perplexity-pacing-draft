"""On-policy distillation (OPD) of a small chat model towards a larger teacher, on answering in one language.

Each step: the STUDENT samples answers to chat prompts; the teacher scores those same tokens; the student is
trained to match the teacher's next-token distribution at every answer position (forward KL on student-visited
states). --mode sft is the off-policy control: the TEACHER writes the answers and the student imitates them.
--teacher-icl k gives the teacher (only) k example passages in the language in its system prompt.

Everything here happens inside the chat template. Raw-text loss (no template) is only measured, never trained on.
"""
import argparse, collections, json, os, random, time

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

import common as C

NAMES = dict(cy="Welsh", **{"is": "Icelandic"}, yo="Yoruba", sw="Swahili", gd="Scottish Gaelic", eu="Basque", ha="Hausa", ga="Irish", zu="Zulu")
TEMPLATES = ["Write a short encyclopedia-style paragraph in {L} about: {t}", "In {L}, explain what \"{t}\" is in a few sentences.",
             "Describe {t}. Answer only in {L}.", "Give three facts about {t}, written in {L}."]

p = argparse.ArgumentParser()
p.add_argument("--student", required=True)
p.add_argument("--teacher", required=True)
p.add_argument("--lang", required=True)
p.add_argument("--mode", choices=["opd", "sft"], default="opd")
p.add_argument("--teacher-icl", type=int, default=0)
p.add_argument("--teacher-gpus", default="", help="comma list of GPU indices for the teacher, e.g. 1,2 (student stays on GPU 0)")
p.add_argument("--steps", type=int, default=300)
p.add_argument("--batch", type=int, default=16)
p.add_argument("--max-new", type=int, default=128)
p.add_argument("--lr", type=float, default=1e-5)
p.add_argument("--eval-every", type=int, default=50)
p.add_argument("--save", default="")
p.add_argument("--save-every", type=int, default=0, help="also keep a checkpoint every this many steps, as <save>-s<step>")
p.add_argument("--step-offset", type=int, default=0, help="steps already done when --student is a checkpoint of an earlier run")
p.add_argument("--gen", choices=["hf", "vllm"], default="hf", help="who writes the sampled answers: transformers' generate, or a vLLM engine in a child process (vgen.py)")
p.add_argument("--out", required=True)
p.add_argument("--tag", default="")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--dtype", choices=["bf16", "fp32"], default="fp32", help="precision of the student's trained weights; forward passes are bf16 autocast either way")
a = p.parse_args()
torch.manual_seed(a.seed)
rng = random.Random(a.seed)
L = NAMES[a.lang]

tok, student, pad = C.load_model(a.student, dtype=torch.float32 if a.dtype == "fp32" else torch.bfloat16)
_, teacher, _ = C.load_model(a.teacher, gpus=[int(i) for i in a.teacher_gpus.split(",")] if a.teacher_gpus else None)
teacher.eval().requires_grad_(False)
assert student.get_output_embeddings().weight.shape[0] == teacher.get_output_embeddings().weight.shape[0], "vocabularies differ"

rows = pq.read_table(f"{C.DATA_DIR}/wiki_{a.lang}.parquet").to_pylist()
pool = rows[5000:]  # disjoint from the eval (0-1000) and auditor fine-tuning (1000-5000) articles
titles = [r["title"] for r in pool[: len(pool) - 200]]
icl_texts = [r["text"][:1200] for r in pool[len(pool) - 200 :]]
EV = {f"wiki_{a.lang}": C.encode(tok, C.dataset(f"wiki_{a.lang}")[0][:400], 1024), "fineweb": C.encode(tok, C.fineweb_docs(0, 400), 1024)}


def chat(msgs):
    s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return tok.encode(s, add_special_tokens=False)


def prompts(n):
    out = []
    for _ in range(n):
        user = rng.choice(TEMPLATES).format(L=L, t=rng.choice(titles))
        s_ids = chat([{"role": "user", "content": user}])
        if a.teacher_icl:
            ex = "\n\n".join(rng.sample(icl_texts, a.teacher_icl))
            t_ids = chat([{"role": "system", "content": f"You write fluent, correct {L}. Examples of good {L} text:\n\n{ex}"}, {"role": "user", "content": user}])
        else:
            t_ids = s_ids
        out.append((s_ids, t_ids))
    return out


ENGINES, TIME = {}, collections.Counter()
STOPS = sorted({tok.eos_token_id} | {i for i in (tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<end_of_turn>")) if i is not None and i != tok.unk_token_id})


def engine_of(model):
    """The vLLM engine of the student or the teacher, started at first use; the student's follows its weights."""
    if model not in ENGINES:
        import vgen

        own = model is student
        ENGINES[model] = vgen.Engine(a.student if own else a.teacher, student=student if own else None, top_k=vgen.effective_top_k(model), seed=a.seed + a.step_offset,
                                     kv_gb=vgen.kv_gb(model, a.batch, 512 + a.max_new), gpu=0 if own or not a.teacher_gpus else int(a.teacher_gpus.split(",")[0]))
        if own:
            ENGINES[model].sync()
    return ENGINES[model]


@torch.no_grad()
def sample(model, ctxs):
    """Sample one answer per context; returns a list of token-id lists (ending in EOS if the model stopped)."""
    if a.gen == "vllm":
        engine = engine_of(model)  # started outside the clock
    t = time.time()
    if a.gen == "vllm":
        out = engine.generate(ctxs, a.max_new, STOPS)
        TIME["generate"] += time.time() - t
        return [ids + ([stop] if stop is not None else []) for ids, stop in out]
    W = max(map(len, ctxs))
    x = torch.full((len(ctxs), W), pad, dtype=torch.long)
    m = torch.zeros((len(ctxs), W), dtype=torch.long)
    for i, c in enumerate(ctxs):  # left padding
        x[i, W - len(c) :] = torch.tensor(c)
        m[i, W - len(c) :] = 1
    model.eval()
    dev = model.get_input_embeddings().weight.device
    with torch.autocast("cuda", dtype=torch.bfloat16):
        g = model.generate(input_ids=x.to(dev), attention_mask=m.to(dev), do_sample=True, temperature=1.0, top_p=0.95,
                           max_new_tokens=a.max_new, pad_token_id=pad)
    outs = []
    rows = g[:, W:].tolist()
    TIME["generate"] += time.time() - t
    for row in rows:
        r = []
        for t in row:
            r.append(t)
            if t in STOPS:
                break
        outs.append(r)
    return outs


def answer_logits(model, ctxs, answers):
    """Logits predicting each answer token, concatenated over the batch: [sum(len(answers)), V]."""
    seqs = [c + r for c, r in zip(ctxs, answers)]
    W = max(map(len, seqs))
    x = torch.full((len(seqs), W), pad, dtype=torch.long)
    m = torch.zeros((len(seqs), W), dtype=torch.bool)
    for i, s in enumerate(seqs):
        x[i, : len(s)] = torch.tensor(s)
        m[i, : len(s)] = True
    dev = model.get_input_embeddings().weight.device  # a teacher on its own GPU takes its inputs there
    lg = C.logits_of(model, x.to(dev), m.to(dev))
    return torch.cat([lg[i, len(c) - 1 : len(c) + len(r) - 1] for i, (c, r) in enumerate(zip(ctxs, answers))]).float().to("cuda:0")


os.makedirs(os.path.dirname(a.out), exist_ok=True)
OUT = open(a.out, "a")
META = dict(code=C.code_id(__file__), fused=C.fused_kernels(), max_new=a.max_new, steps=a.steps, step_offset=a.step_offset, student=a.student, teacher=a.teacher, lang=a.lang, mode=a.mode, teacher_icl=a.teacher_icl, lr=a.lr, batch=a.batch, tag=a.tag, seed=a.seed, dtype=a.dtype, gen=a.gen, gen_code=__import__("vgen").code_id() if a.gen == "vllm" else None, sep=C.sep_name(tok, C.separator(tok)))
fixed = prompts(32)  # fixed probe prompts for the in-template measure
if a.step_offset:  # a continued run draws new prompts and samples; the probe prompts above stay those of the first run
    rng = random.Random(a.seed * 1000003 + a.step_offset)
    torch.manual_seed(a.seed * 1000003 + a.step_offset)
hist = []


def record(step):
    r = dict(META, step=step, sets={n: C.evaluate(student, e, pad, keep_docs=True) for n, e in EV.items()})
    if step == 0:  # token and byte counts per document, for standard errors across documents
        r["sizes"] = {n: C.doc_sizes(e) for n, e in EV.items()}
    ans = sample(student, [s for s, _ in fixed])
    with torch.no_grad():  # how plausible the teacher finds the student's own answers (nats per token)
        tl = answer_logits(teacher, [t for _, t in fixed], ans)
        tgt = torch.tensor([t for r_ in ans for t in r_]).cuda()
        r["teacher_nll_of_student"] = F.cross_entropy(tl, tgt).item()
    r["mean_answer_tokens"] = sum(map(len, ans)) / len(ans)
    r["samples"] = [tok.decode(x)[:300] for x in ans[:3]]
    r["train"] = hist[-1] if hist else None
    C.jdump(OUT, r)
    print(json.dumps({"step": step, **{n: round(v["bits_per_byte"], 4) for n, v in r["sets"].items()}, "teacher_nll_of_student": round(r["teacher_nll_of_student"], 3),
                      "len": r["mean_answer_tokens"], "train": r["train"]}), flush=True)
    print("   sample:", r["samples"][0].replace("\n", " ")[:200], flush=True)


def save(path, step):
    os.makedirs(path, exist_ok=True)
    student.save_pretrained(path)
    tok.save_pretrained(path)
    json.dump({"step": step, **META}, open(os.path.join(path, "opd_state.json"), "w"))
    print("saved", path, "at step", step, flush=True)


opt = torch.optim.AdamW(student.parameters(), lr=a.lr, weight_decay=0.0)
record(a.step_offset)
TIME.clear()
t0 = time.time()
for step in range(1, a.steps + 1):
    batch = prompts(a.batch)
    s_ctx, t_ctx = [s for s, _ in batch], [t for _, t in batch]
    ans = sample(student if a.mode == "opd" else teacher, s_ctx if a.mode == "opd" else t_ctx)
    tl = None
    if a.mode == "opd":  # the off-policy control needs no teacher scores: the teacher wrote the answers
        with torch.no_grad():
            tl = answer_logits(teacher, t_ctx, ans)
    student.train()
    sl = answer_logits(student, s_ctx, ans)
    if a.mode == "opd":
        loss = (F.softmax(tl, -1) * (F.log_softmax(tl, -1) - F.log_softmax(sl, -1))).sum(-1).mean()  # KL(teacher || student)
    else:
        loss = F.cross_entropy(sl, torch.tensor([t for r in ans for t in r]).cuda())
    loss.backward()
    torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
    opt.step()
    if student in ENGINES:
        t = time.time()
        ENGINES[student].sync()
        TIME["sync"] += time.time() - t
    opt.zero_grad(set_to_none=True)
    del tl, sl
    hist.append(round(loss.item(), 4))
    if step % 10 == 0:
        print(f"[{a.mode}] step {step} loss {sum(hist[-10:]) / 10:.4f} {time.time() - t0:.0f}s {json.dumps({k: round(v, 1) for k, v in TIME.items()})}", flush=True)
    if step % a.eval_every == 0 or step == a.steps:
        hist[-1] = round(sum(hist[-10:]) / len(hist[-10:]), 4)
        t, before = time.time(), TIME["generate"]
        record(step + a.step_offset)
        TIME["generate"] = before  # the monitoring answers count under "record", not as training time
        TIME["record"] += time.time() - t
        if a.save and (step % (2 * a.eval_every) == 0 or step == a.steps):  # periodic saves survive a time limit
            save(a.save, step + a.step_offset)
    if a.save and a.save_every and (step + a.step_offset) % a.save_every == 0:  # counted over the whole run, so a continued run keeps the same checkpoint steps
        save(f"{a.save}-s{step + a.step_offset}", step + a.step_offset)
print(json.dumps({"peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1), "total_s": round(time.time() - t0, 1)}), flush=True)
