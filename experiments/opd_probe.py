"""Held-out in-template measure for the distilled checkpoints.

Each student answers the same chat prompts about titles of the EVAL articles (never used in distillation). For every
prompt we record the teacher's loss on the student's sampled answer and KL(teacher || student) over the answer
positions, both in nats per token, inside the chat template. One JSON line per student, with per-prompt sums.
"""
import argparse, gc, json, os

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

import common as C

TEMPLATES = ["Write a short encyclopedia-style paragraph in {L} about: {t}", "In {L}, explain what \"{t}\" is in a few sentences.",
             "Describe {t}. Answer only in {L}.", "Give three facts about {t}, written in {L}."]
p = argparse.ArgumentParser()
p.add_argument("--students", required=True, help="comma list of models or checkpoint paths")
p.add_argument("--teacher", required=True)
p.add_argument("--n", type=int, default=256)
p.add_argument("--batch", type=int, default=32)
p.add_argument("--max-new", type=int, default=128)
p.add_argument("--out", required=True)
p.add_argument("--tag", default="probe")
a = p.parse_args()

tok, teacher, pad = C.load_model(a.teacher)
teacher.eval().requires_grad_(False)
rows = pq.read_table(f"{C.DATA_DIR}/wiki_ga.parquet").to_pylist()[:1000]  # the eval articles: titles unseen in distillation
users = [TEMPLATES[i % 4].format(L="Irish", t=rows[i]["title"]) for i in range(a.n)]
ctxs = [tok.encode(tok.apply_chat_template([{"role": "user", "content": u}], tokenize=False, add_generation_prompt=True, enable_thinking=False), add_special_tokens=False) for u in users]
STOPS = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")}


@torch.no_grad()
def sample(model, cs):
    W = max(map(len, cs))
    x = torch.full((len(cs), W), pad, dtype=torch.long)
    m = torch.zeros((len(cs), W), dtype=torch.long)
    for i, c in enumerate(cs):
        x[i, W - len(c):] = torch.tensor(c)
        m[i, W - len(c):] = 1
    with torch.autocast("cuda", dtype=torch.bfloat16):
        g = model.generate(input_ids=x.cuda(), attention_mask=m.cuda(), do_sample=True, temperature=1.0, top_p=0.95, max_new_tokens=a.max_new, pad_token_id=pad)
    outs = []
    for row in g[:, W:].tolist():
        r = []
        for t in row:
            r.append(t)
            if t in STOPS:
                break
        outs.append(r)
    return outs


@torch.no_grad()
def answer_logits(model, cs, answers):
    seqs = [c + r for c, r in zip(cs, answers)]
    W = max(map(len, seqs))
    x = torch.full((len(seqs), W), pad, dtype=torch.long)
    m = torch.zeros((len(seqs), W), dtype=torch.bool)
    for i, s in enumerate(seqs):
        x[i, : len(s)] = torch.tensor(s)
        m[i, : len(s)] = True
    lg = C.logits_of(model, x.cuda(), m.cuda())
    return [lg[i, len(c) - 1: len(c) + len(r) - 1].float() for i, (c, r) in enumerate(zip(cs, answers))]


os.makedirs(os.path.dirname(a.out), exist_ok=True)
OUT = open(a.out, "a")
for name in a.students.split(","):
    _, student, _ = C.load_model(name, dtype=torch.float32)
    student.eval()
    torch.manual_seed(0)
    nll, kl, snll, ntok, samples = [], [], [], [], []
    for b in range(0, a.n, a.batch):
        cs = ctxs[b: b + a.batch]
        ans = sample(student, cs)
        for tl, sl, r in zip(answer_logits(teacher, cs, ans), answer_logits(student, cs, ans), ans):
            tgt = torch.tensor(r).cuda()
            nll.append(F.cross_entropy(tl, tgt, reduction="sum").item())
            snll.append(F.cross_entropy(sl, tgt, reduction="sum").item())
            kl.append((F.softmax(tl, -1) * (F.log_softmax(tl, -1) - F.log_softmax(sl, -1))).sum().item())
            ntok.append(len(r))
        samples += [tok.decode(x)[:300] for x in ans[:1]]
    T = sum(ntok)
    C.jdump(OUT, dict(code=C.code_id(__file__), tag=a.tag, student=name, teacher=a.teacher, n=a.n, max_new=a.max_new, teacher_nll_sum=nll, student_nll_sum=snll, kl_sum=kl, tokens=ntok, samples=samples[:3]))
    print(json.dumps({"student": name, "teacher_nll": round(sum(nll) / T, 4), "kl": round(sum(kl) / T, 4), "student_nll": round(sum(snll) / T, 4), "tokens": T}), flush=True)
    del student
    gc.collect()
    torch.cuda.empty_cache()
