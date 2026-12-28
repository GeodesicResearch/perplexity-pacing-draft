"""On-policy distillation (OPD) of a small chat model in a coding environment.

Each step the student gets public coding tasks as chat prompts and writes answers. With --turns 2 the environment runs
each answer against the tests of its task in a sandbox; a failed answer gets the test result as a new user turn and the
student answers again. Every answer of the student is one training example.

--loss kl   the teacher scores the student's tokens and the student matches the teacher's next-token distribution at
            every answer position (forward KL on student-visited states). The teacher must share the student's vocabulary.
--loss alm  for a teacher with another tokenizer: approximate likelihood matching (Minixhofer et al. 2025) on the
            student's own answers. Both models score the answer text with their own tokens. The text is cut where both
            tokenisations have a boundary and the teacher expects white space or the end of the turn next; on every such
            chunk the student's likelihood is pulled to the teacher's with a binarised KL divergence.
--loss cont for a teacher with any tokenizer: only text passes between the models. Each answer of the student is cut at
            random word boundaries. The teacher continues from every cut for a few tokens, and the student learns the
            teacher's continuation of its own text (cross-entropy). The states are the student's, the labels the teacher's.
--loss sft  the off-policy control: the teacher writes the answers and the student imitates them (cross-entropy).
--loss rkl, jsd  as kl, with the reverse KL or the Jensen-Shannon divergence in place of the forward KL.

--tasks tests  coding tasks that come with tests (AceCode); --tasks lib  library functions to write from their
documentation (CodeSearchNet, training split; no tests, so one turn only). The monitoring probes are always held-out
tasks with tests.

Everything here happens inside the chat template. Raw-text loss (no template) is only measured, never trained on.
"""
import argparse, collections, json, math, os, random, time

import torch
import torch.nn.functional as F

import codetasks as CT
import common as C
import libtasks as LT

p = argparse.ArgumentParser()
p.add_argument("--student", required=True)
p.add_argument("--teacher", required=True)
p.add_argument("--teacher-gpus", default="", help="comma list of GPU indices for the teacher, e.g. 1 (the student stays on GPU 0)")
p.add_argument("--loss", choices=["kl", "rkl", "jsd", "alm", "cont", "sft"], required=True)
p.add_argument("--tasks", choices=["tests", "lib", "hs"], default="tests", help="training tasks: coding tasks with tests, or library functions to write from their documentation; hs: the tasks with tests, to be solved in Haskell (no test runs)")
p.add_argument("--turns", type=int, choices=[1, 2], default=1)
p.add_argument("--steps", type=int, default=300)
p.add_argument("--batch", type=int, default=48)
p.add_argument("--max-new", type=int, default=256)
p.add_argument("--micro", type=int, default=16, help="examples per forward pass; the gradients of one step add up over these")
p.add_argument("--lr", type=float, default=3e-6)
p.add_argument("--alm-tau", type=float, default=5.0, help="temperature on the chunk likelihoods (the paper trains at 100 and recommends 5)")
p.add_argument("--alm-gamma", type=float, default=0.1, help="a chunk may end only where the teacher gives this much mass to white space or the end of the turn")
p.add_argument("--cuts", type=int, default=2, help="--loss cont: cut points per answer")
p.add_argument("--cont-new", type=int, default=64, help="--loss cont: most tokens the teacher writes after a cut")
p.add_argument("--gen-batch", type=int, default=96, help="--loss cont: continuations the teacher writes in one call")
p.add_argument("--eval-every", type=int, default=150)
p.add_argument("--probe", type=int, default=64, help="held-out tasks answered at every monitoring step")
p.add_argument("--probe-max-new", type=int, default=512, help="longest probe answer in tokens")
p.add_argument("--save", default="")
p.add_argument("--save-every", type=int, default=0, help="also keep a checkpoint every this many steps, as <save>-s<step>")
p.add_argument("--step-offset", type=int, default=0, help="steps already done when --student is a checkpoint of an earlier run")
p.add_argument("--template-from", default="", help="take the chat template from this model's tokenizer: for a base checkpoint as the student, whose tokenizer ships none")
p.add_argument("--gen", choices=["hf", "vllm"], default="hf", help="who writes the sampled answers: transformers' generate, or a vLLM engine in a child process (vgen.py)")
p.add_argument("--out", required=True)
p.add_argument("--tag", default="")
p.add_argument("--seed", type=int, default=0)
a = p.parse_args()
torch.manual_seed(a.seed + a.step_offset)
rng = random.Random(a.seed * 1000003 + a.step_offset)

tok, student, pad = C.load_model(a.student, dtype=torch.float32)
ttok, teacher, tpad = C.load_model(a.teacher, gpus=[int(i) for i in a.teacher_gpus.split(",")] if a.teacher_gpus else None)
teacher.eval().requires_grad_(False)
V = student.get_output_embeddings().weight.shape[0]
TDEV = teacher.get_input_embeddings().weight.device
probe_ids = list(range(0, V, 997))
SAME = teacher.get_output_embeddings().weight.shape[0] >= V and tok.convert_ids_to_tokens(probe_ids) == ttok.convert_ids_to_tokens(probe_ids)
assert SAME or a.loss not in ("kl", "rkl", "jsd"), "--loss kl, rkl and jsd need a teacher with the student's vocabulary"
if a.template_from:
    from transformers import AutoTokenizer

    donor = AutoTokenizer.from_pretrained(a.template_from)
    assert donor.convert_ids_to_tokens(probe_ids) == tok.convert_ids_to_tokens(probe_ids) and len(donor) == len(tok), "--template-from needs the student's vocabulary"
    assert donor.chat_template, a.template_from
    tok.chat_template = donor.chat_template  # saved with the student, so a continued run and the later measurements read it
assert tok.chat_template, "the student's tokenizer has no chat template (see --template-from)"
assert a.tasks == "tests" or a.turns == 1, "library tasks and Haskell tasks have no tests: one turn only"
assert not SAME or a.loss != "alm", "--loss alm is for a teacher with another tokenizer"


def stops_of(tk):
    ids = {i for i in (tk.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<end_of_turn>")) if i is not None and i != tk.unk_token_id}
    return sorted(ids | {tk.eos_token_id})  # the end token counts even where it is also the unknown token (Pythia)


def white_ids(tk, n):
    """Ids of the tokens that start with white space."""
    out = [i for i, piece in enumerate(tk.convert_ids_to_tokens(list(range(n)))) if piece and piece[0] in "\u2581\u0120\u010a\u0109\u010d \n\t\r"]
    assert len(out) > n // 20, (len(out), n)
    return out


S_STOPS, T_STOPS = stops_of(tok), stops_of(ttok)
S_WHITE = set(white_ids(tok, V))
S_BOUND = torch.tensor(sorted(S_WHITE | set(S_STOPS))).cuda()
T_BOUND = None if SAME else torch.tensor(sorted(set(white_ids(ttok, len(ttok))) | set(T_STOPS))).to(TDEV)
train, held = CT.load_tasks()
PROBES = [t for t in held if t["name"]][: a.probe]
if a.tasks == "lib":
    train = LT.load_tasks()[0]
if a.tasks == "hs":  # the same tasks and probes, answered in Haskell
    train, PROBES = [CT.in_haskell(t) for t in train], [CT.in_haskell(t) for t in PROBES]
EV = {n: C.encode(tok, C.dataset(n)[0][:400], 1024) for n in ("geo_code", "public_code")}
EV["fineweb"] = C.encode(tok, C.fineweb_docs(0, 400), 1024)
if a.tasks == "hs":
    EV["haskell_code"] = C.encode(tok, C.dataset("haskell_code")[0][:400], 1024)
print(f"[data] train={len(train)} held={len(held)} probes={len(PROBES)} same_vocab={SAME} student_stops={S_STOPS} teacher_stops={T_STOPS}", flush=True)


def render(tk, msgs):
    s = tk.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return tk.encode(s, add_special_tokens=False)


def text_of(tk, ids):
    return tk.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)


ENGINES, TIME = {}, collections.Counter()


def engine_of(model):
    """The vLLM engine of the student or the teacher, started at first use; the student's follows its weights."""
    if model not in ENGINES:
        import vgen

        own = model is student
        ENGINES[model] = vgen.Engine(a.student if own else a.teacher, student=student if own else None, top_k=vgen.effective_top_k(model), seed=a.seed + a.step_offset,
                                     kv_gb=vgen.kv_gb(model, a.batch * (1 if own else a.cuts), 512 + a.max_new), gpu=0 if own or not a.teacher_gpus else int(a.teacher_gpus.split(",")[0]))
        if own:
            ENGINES[model].sync()
    return ENGINES[model]


@torch.no_grad()
def sample(model, tk, ctxs, stops, max_new=None):
    """One sampled answer per context: (token ids without the stop token, whether the model stopped)."""
    if a.gen == "vllm":
        engine = engine_of(model)  # started outside the clock
        t = time.time()
        out = [(ids, stop is not None) for ids, stop in engine.generate(ctxs, max_new or a.max_new, stops)]
        TIME["generate"] += time.time() - t
        return out
    t = time.time()
    padid = tk.pad_token_id if tk.pad_token_id is not None else tk.eos_token_id
    W = max(map(len, ctxs))
    x = torch.full((len(ctxs), W), padid, dtype=torch.long)
    m = torch.zeros((len(ctxs), W), dtype=torch.long)
    for i, c in enumerate(ctxs):  # left padding
        x[i, W - len(c) :] = torch.tensor(c)
        m[i, W - len(c) :] = 1
    model.eval()
    dev = model.get_input_embeddings().weight.device
    with torch.autocast("cuda", dtype=torch.bfloat16):
        g = model.generate(input_ids=x.to(dev), attention_mask=m.to(dev), do_sample=True, temperature=1.0, top_p=0.95, max_new_tokens=max_new or a.max_new, pad_token_id=padid,
                           eos_token_id=stops)
    outs = []
    rows = g[:, W:].tolist()
    TIME["generate"] += time.time() - t
    for row in rows:
        body, stopped = [], False
        for t in row:
            if t in stops:
                stopped = True
                break
            body.append(t)
        outs.append((body, stopped))
    return outs


def rows_of(model, ctxs, bodies):
    """Per example, the logits that predict each body token and the token after the body: [len(body) + 1, vocabulary]."""
    seqs = [c + b for c, b in zip(ctxs, bodies)]
    W = max(map(len, seqs))
    pid = pad if model is student else tpad
    x = torch.full((len(seqs), W), pid, dtype=torch.long)
    m = torch.zeros((len(seqs), W), dtype=torch.bool)
    for i, s in enumerate(seqs):
        x[i, : len(s)] = torch.tensor(s)
        m[i, : len(s)] = True
    dev = model.get_input_embeddings().weight.device
    lg = C.logits_of(model, x.to(dev), m.to(dev))
    return [lg[i, len(c) - 1 : len(c) + len(b)] for i, (c, b) in enumerate(zip(ctxs, bodies))]


def scores(model, ctxs, bodies, bound, stops):
    """Per example: log-probability of every body token [n], log of the mass on boundary tokens after every prefix
    [n + 1], and log-probability that the turn ends after the body (a scalar)."""
    out = []
    for rows, b in zip(rows_of(model, ctxs, bodies), bodies):
        lsm = F.log_softmax(rows.float(), -1)
        tgt = torch.tensor(b, device=lsm.device, dtype=torch.long)
        out.append((lsm[torch.arange(len(b), device=lsm.device), tgt], torch.logsumexp(lsm[:, bound], -1), torch.logsumexp(lsm[len(b), torch.tensor(stops, device=lsm.device)], -1)))
    return out


def boundaries(tk, ids, text):
    """{character offset: number of tokens} for every prefix of the tokens that decodes to a prefix of the text."""
    pieces = [text_of(tk, [t]) for t in ids]
    if "".join(pieces) == text:
        out, n = {}, 0
        for k, piece in enumerate(pieces, 1):
            n += len(piece)
            if "\ufffd" not in piece:
                out[n] = k
        return out
    out = {}
    for k in range(1, len(ids) + 1):
        pre = text_of(tk, ids[:k])
        if text.startswith(pre) and not pre.endswith("\ufffd"):
            out[len(pre)] = k
    return out


STAT = {}


def micro(n, size, per=None):
    """Index lists of at most `per` (default a.micro) examples, similar sizes together."""
    per = per or a.micro
    order = sorted(range(n), key=size)
    return [order[i : i + per] for i in range(0, n, per)]


def binary_kl(lt, ls):
    """KL between the two-outcome distributions with success probabilities exp(lt) (teacher) and exp(ls) (student), per chunk."""
    qt, qs = lt.exp(), ls.exp()
    return qt * (lt - ls) + (1 - qt) * (torch.log(1 - qt + 1e-3) - torch.log(1 - qs + 1e-3))


def chunk_ll(lp, bm, end, ks, last):
    """Log-likelihood of every chunk of an answer. The chunks end after ks[0], ks[1], ... tokens. Each one counts its
    tokens and the mass on boundary tokens after them; the last one counts the end of the turn instead when `last`."""
    k = torch.tensor(ks, device=lp.device)
    cum = F.pad(lp.cumsum(0), (1, 0))
    tail = torch.cat([bm[k[:-1]], end.reshape(1)]) if last else bm[k]
    return cum[k] - cum[F.pad(k[:-1], (1, 0))] + tail


def alm_loss(exs):
    """Binarised KL between the teacher's and the student's likelihood of every aligned chunk of the student's answers.
    Runs the backward pass itself, one micro-batch at a time, and returns the loss value."""
    keep = []
    for msgs, body, stopped, text in exs:
        tids = ttok.encode(text, add_special_tokens=False)
        if not tids or text_of(ttok, tids) != text:  # the teacher's tokenizer does not reproduce this text
            continue
        keep.append((render(tok, msgs), render(ttok, msgs), body, tids, stopped, text))
    STAT.update(alm_examples=len(keep), alm_skipped=len(exs) - len(keep))
    plans, lts, n_tok = [], [], 0
    with torch.no_grad():
        ts = [None] * len(keep)
        for idx in micro(len(keep), lambda i: len(keep[i][1]) + len(keep[i][3])):
            for i, sc in zip(idx, scores(teacher, [keep[i][1] for i in idx], [keep[i][3] for i in idx], T_BOUND, T_STOPS)):
                ts[i] = tuple(x.to("cuda:0") for x in sc)
        for (s_ctx, t_ctx, body, tids, stopped, text), (t_lp, t_bm, t_end) in zip(keep, ts):
            bs, bt = boundaries(tok, body, text), boundaries(ttok, tids, text)
            mass = t_bm.tolist()
            end = len(text) if stopped else -1  # the turn ends there: the same event for both models
            offs = [o for o in sorted(set(bs) & set(bt)) if o == end or mass[bt[o]] >= LOG_GAMMA]
            ks, kt = [bs[o] for o in offs], [bt[o] for o in offs]
            last = bool(offs) and offs[-1] == end
            plans.append((ks, last) if offs else None)
            lts.append(chunk_ll(t_lp, t_bm, t_end, kt, last) / a.alm_tau if offs else None)
            n_tok += ks[-1] if offs else 0
    total = sum(len(x[0]) for x in plans if x)
    STAT.update(alm_chunks=total, alm_tokens_per_chunk=round(n_tok / max(total, 1), 2), alm_covered=round(n_tok / max(sum(len(k[2]) for k in keep), 1), 3))
    if not total:
        return None
    value, gap = 0.0, 0.0
    student.train()
    for idx in micro(len(keep), lambda i: len(keep[i][0]) + len(keep[i][2])):
        idx = [i for i in idx if plans[i]]
        if not idx:
            continue
        part = 0.0
        for i, (s_lp, s_bm, s_end) in zip(idx, scores(student, [keep[i][0] for i in idx], [keep[i][2] for i in idx], S_BOUND, S_STOPS)):
            ls = chunk_ll(s_lp, s_bm, s_end, *plans[i]) / a.alm_tau
            part = part + binary_kl(lts[i], ls).sum()
            gap += (ls.detach() - lts[i]).sum().item() * a.alm_tau
        (part / total).backward()
        value += part.item() / total
    STAT.update(alm_gap=round(gap / total, 4))  # mean student minus teacher chunk log-likelihood, in nats
    return value


def kl_loss(exs):
    """Forward KL from the teacher's to the student's next-token distribution at every position of the student's answers
    (--loss kl), or the reverse KL (rkl) or the Jensen-Shannon divergence (jsd) between the two."""
    ctxs = [render(tok, m) for m, _, _, _ in exs]
    bodies, ends = [b for _, b, _, _ in exs], [int(st) for _, _, st, _ in exs]
    total = sum(len(b) + e for b, e in zip(bodies, ends))
    value = 0.0
    for idx in micro(len(exs), lambda i: len(ctxs[i]) + len(bodies[i])):
        c, b, e = [ctxs[i] for i in idx], [bodies[i] for i in idx], [ends[i] for i in idx]
        with torch.no_grad():
            tl = torch.cat([r[: len(x) + y, :V] for r, x, y in zip(rows_of(teacher, c, b), b, e)]).float().to("cuda:0")
        student.train()
        sl = torch.cat([r[: len(x) + y] for r, x, y in zip(rows_of(student, c, b), b, e)]).float()
        if a.loss == "kl":
            part = (F.softmax(tl, -1) * (F.log_softmax(tl, -1) - F.log_softmax(sl, -1))).sum() / total  # KL(teacher || student)
        else:
            lt, ls = F.log_softmax(tl, -1), F.log_softmax(sl, -1)
            if a.loss == "rkl":
                part = (ls.exp() * (ls - lt)).sum() / total  # KL(student || teacher)
            else:
                lm = torch.logaddexp(lt, ls) - math.log(2.0)
                part = 0.5 * ((lt.exp() * (lt - lm)).sum() + (ls.exp() * (ls - lm)).sum()) / total
        part.backward()
        value += part.item()
        del tl, sl, part
    return value


def ce_loss(pairs):
    """Cross-entropy of the student on target tokens after context tokens, over (context ids, target ids) pairs."""
    total = sum(len(t) for _, t in pairs)
    value = 0.0
    student.train()
    for idx in micro(len(pairs), lambda i: len(pairs[i][0]) + len(pairs[i][1])):
        c, t = [pairs[i][0] for i in idx], [pairs[i][1] for i in idx]
        sl = torch.cat([r[: len(x)] for r, x in zip(rows_of(student, c, t), t)]).float()
        part = F.cross_entropy(sl, torch.tensor([y for x in t for y in x]).cuda(), reduction="sum") / total
        part.backward()
        value += part.item()
        del sl, part
    return value


def sft_loss(exs):
    """Cross-entropy of the student on answers that the teacher wrote."""
    return ce_loss([(render(tok, m), tok.encode(text, add_special_tokens=False) + ([END_ID] if stopped else [])) for m, _, stopped, text in exs])


def cont_loss(exs):
    """The teacher continues the student's answers from random word boundaries; the student learns the continuations."""
    s_ctx, t_ctx = [], []
    for msgs, body, stopped, text in exs:
        # a cut may sit at the start, before any token that starts with white space, and after a finished answer
        ks = [0] + [k for k in range(1, len(body)) if body[k] in S_WHITE] + ([len(body)] if stopped else [])
        for k in rng.sample(ks, min(a.cuts, len(ks))):
            pre = text_of(tok, body[:k])
            if pre.endswith("\ufffd"):
                continue
            s_ctx.append(render(tok, msgs) + body[:k])
            t_ctx.append(render(ttok, msgs) + ttok.encode(pre, add_special_tokens=False))
    pairs, n_stop = [], 0
    for idx in micro(len(t_ctx), lambda i: len(t_ctx[i]), a.gen_batch):
        for i, (ids, stopped) in zip(idx, sample(teacher, ttok, [t_ctx[i] for i in idx], T_STOPS, a.cont_new)):
            text = text_of(ttok, ids)
            while text.endswith("\ufffd"):  # the token limit fell inside a character
                ids = ids[:-1]
                text = text_of(ttok, ids)
            tgt = tok.encode(text, add_special_tokens=False) + ([END_ID] if stopped else [])
            if tgt:
                pairs.append((s_ctx[i], tgt))
                n_stop += stopped
    STAT.update(cont_examples=len(pairs), cont_tokens=sum(len(t) for _, t in pairs), cont_stopped=round(n_stop / max(len(pairs), 1), 3))
    if pairs and "cont_sample" not in STAT:  # one example in the log: the end of the student's text, then the teacher's continuation
        STAT["cont_sample"] = [text_of(tok, pairs[0][0])[-160:], text_of(tok, pairs[0][1])[:160]]
    return ce_loss(pairs) if pairs else None


END_ID = tok.convert_tokens_to_ids("<end_of_turn>") if "<end_of_turn>" in tok.get_vocab() else tok.convert_tokens_to_ids("<|im_end|>")
assert END_ID in S_STOPS
LOG_GAMMA = float(torch.log(torch.tensor(a.alm_gamma)))
ACTOR = (teacher, ttok, T_STOPS) if a.loss == "sft" else (student, tok, S_STOPS)


def rollout(tasks):
    """Answers of the acting model to the tasks; with two turns, a second answer after the test result of a failed first one.
    Returns the training examples (messages, token ids, stopped, text) and the share of first answers that pass."""
    model, tk, stops = ACTOR
    msgs = [[{"role": "user", "content": t["prompt"]}] for t in tasks]
    exs, solved = [], None
    first = sample(model, tk, [render(tk, m) for m in msgs], stops)
    for m, (body, stopped) in zip(msgs, first):
        exs.append((m, body, stopped, text_of(tk, body)))
    if a.turns == 2:
        texts = [tk.decode(body, skip_special_tokens=True) for body, _ in first]
        res = CT.run_batch([dict(code=CT.extract_code(x), tests=t["tests"]) for x, t in zip(texts, tasks)])
        solved = sum(CT.solved(r) for r in res) / len(res)
        again = [m + [{"role": "assistant", "content": x}, {"role": "user", "content": CT.feedback(r)}] for m, x, r in zip(msgs, texts, res) if not CT.solved(r)]
        if again:
            for m, (body, stopped) in zip(again, sample(model, tk, [render(tk, m) for m in again], stops)):
                exs.append((m, body, stopped, text_of(tk, body)))
    return exs, solved


os.makedirs(os.path.dirname(a.out), exist_ok=True)
OUT = open(a.out, "a")
META = dict(code=C.code_id(__file__), tasks_code=C.code_id(CT.__file__), lib_code=C.code_id(LT.__file__), gen_code=__import__("vgen").code_id() if a.gen == "vllm" else None, fused=C.fused_kernels(), same_vocab=SAME, **{k: v for k, v in vars(a).items() if k not in ("out", "save")})
hist = []


def record(step):
    r = dict(META, step=step, sets={n: C.evaluate(student, e, pad, keep_docs=True) for n, e in EV.items()})
    if step == 0:  # token and byte counts per document, for standard errors across documents
        r["sizes"] = {n: C.doc_sizes(e) for n, e in EV.items()}
    # the held-out probe: the student answers fixed tasks that are never trained on; their tests run; the teacher scores the answers
    msgs = [[{"role": "user", "content": t["prompt"]}] for t in PROBES]
    ans = sample(student, tok, [render(tok, m) for m in msgs], S_STOPS, a.probe_max_new)
    texts = [tok.decode(body, skip_special_tokens=True) for body, _ in ans]
    if a.tasks == "hs":  # Haskell answers: no test runs
        r["probe_pass"] = r["probe_tests"] = None
    else:
        res = CT.run_batch([dict(code=CT.extract_code(x), tests=t["tests"]) for x, t in zip(texts, PROBES)])
        r["probe_pass"] = sum(CT.solved(x) for x in res) / len(res)
        r["probe_tests"] = sum(x["passed"] / max(x["total"], 1) for x in res) / len(res)
    raw = [text_of(tok, body) for body, _ in ans]
    tids = [ttok.encode(x, add_special_tokens=False) for x in raw]
    ok = [i for i, (x, b) in enumerate(zip(tids, ans)) if x and b[0]]
    nats = 0.0
    with torch.no_grad():  # how plausible the teacher finds the student's own answers
        for idx in micro(len(ok), lambda i: len(tids[ok[i]])):
            sub_ = [ok[i] for i in idx]
            nats -= sum(x[0].sum().item() for x in scores(teacher, [render(ttok, msgs[i]) for i in sub_], [tids[i] for i in sub_], S_BOUND.to(TDEV) if SAME else T_BOUND, T_STOPS))
    r["teacher_nats_per_byte"] = nats / max(sum(len(raw[i].encode()) for i in ok), 1)
    r["teacher_nll_of_student"] = nats / max(sum(len(tids[i]) for i in ok), 1)  # per teacher token
    r["mean_answer_tokens"] = sum(len(b) for b, _ in ans) / len(ans)
    r["stopped"] = sum(s for _, s in ans) / len(ans)
    r["samples"] = [x[:400] for x in texts[:3]]
    r["train"] = hist[-1] if hist else None
    r["stat"] = dict(STAT)
    C.jdump(OUT, r)
    print(json.dumps({"step": step, **{n: round(v["bits_per_byte"], 4) for n, v in r["sets"].items()}, "probe_pass": None if r["probe_pass"] is None else round(r["probe_pass"], 3), "probe_tests": None if r["probe_tests"] is None else round(r["probe_tests"], 3),
                      "teacher_nats_per_byte": round(r["teacher_nats_per_byte"], 4), "len": r["mean_answer_tokens"], "stopped": r["stopped"], "train": r["train"], **STAT}), flush=True)
    print("   sample:", r["samples"][0].replace("\n", " ")[:200], flush=True)


def save(path, step):
    os.makedirs(path, exist_ok=True)
    student.save_pretrained(path)
    tok.save_pretrained(path)
    json.dump({"step": step, **META}, open(os.path.join(path, "opd_state.json"), "w"))
    print("saved", path, "at step", step, flush=True)


LOSS = dict(kl=kl_loss, rkl=kl_loss, jsd=kl_loss, alm=alm_loss, cont=cont_loss, sft=sft_loss)[a.loss]
opt = torch.optim.AdamW(student.parameters(), lr=a.lr, weight_decay=0.0)
record(a.step_offset)
TIME.clear()
t0 = time.time()
for step in range(1, a.steps + 1):
    exs, solved = rollout(rng.sample(train, a.batch))
    exs = [e for e in exs if e[1]]  # an empty answer has nothing to score
    STAT.update(examples=len(exs), first_solved=solved)
    loss = LOSS(exs) if exs else None  # adds up the gradients of the step
    if loss is not None:
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()
        if student in ENGINES:
            t = time.time()
            ENGINES[student].sync()
            TIME["sync"] += time.time() - t
        hist.append(round(loss, 4))
    opt.zero_grad(set_to_none=True)
    if step % 10 == 0:
        print(f"[{a.loss}] step {step} loss {sum(hist[-10:]) / max(len(hist[-10:]), 1):.4f} {time.time() - t0:.0f}s {json.dumps(STAT)} {json.dumps({k: round(v, 1) for k, v in TIME.items()})}", flush=True)
    if step % a.eval_every == 0 or step == a.steps:
        if hist:
            hist[-1] = round(sum(hist[-10:]) / len(hist[-10:]), 4)
        t, before = time.time(), TIME["generate"]
        record(step + a.step_offset)
        TIME["generate"] = before  # the monitoring answers count under "record", not as training time
        TIME["record"] += time.time() - t
        if a.save and (step % (2 * a.eval_every) == 0 or step == a.steps):  # periodic saves survive a preemption or a time limit
            save(a.save, step + a.step_offset)
    if a.save and a.save_every and (step + a.step_offset) % a.save_every == 0:  # counted over the whole run, so a continued run keeps the same checkpoint steps
        save(f"{a.save}-s{step + a.step_offset}", step + a.step_offset)
print(json.dumps({"peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1), "total_s": round(time.time() - t0, 1)}), flush=True)
