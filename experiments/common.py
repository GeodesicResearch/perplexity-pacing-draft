"""Shared pieces: data, model loading, raw-text loss, MMLU probe.

Raw text only. No chat template is ever applied: each document is scored as
plain text after one separator token (BOS if the tokenizer has one, else EOS).
"""
import contextlib, glob, json, math, os, random, re, time

import pyarrow.parquet as pq
import torch

# Float32 matrix products use TF32 (inputs rounded to a 10-bit mantissa, float32 accumulation). On Qwen3.5-2B-Base the loss
# differs from full float32 by 0.00004 bits per byte and runs six times faster. A bfloat16 forward pass differs by 0.001.
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

HUB = "/path/to/shared/hf/hub"
FINEWEB = f"{HUB}/datasets--HuggingFaceFW--fineweb/snapshots/*/sample/10BT/000_00000.parquet"
WIKITEXT = f"{HUB}/datasets--Salesforce--wikitext/snapshots/*/wikitext-2-raw-v1"
MMLU = f"{HUB}/datasets--cais--mmlu/snapshots/*/all"


# ---------------------------------------------------------------- data
def fineweb_docs(start, n, min_chars=200):
    """Documents [start, start+n) of the FineWeb sample, after dropping very short ones."""
    docs, seen = [], 0
    for path in sorted(glob.glob(FINEWEB)):
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=2048, columns=["text"]):
            for t in batch.column(0).to_pylist():
                if t and len(t) >= min_chars:
                    if seen >= start:
                        docs.append(t)
                        if len(docs) >= n:
                            return docs
                    seen += 1
    return docs


def wikitext_docs(split="train", n=1000, min_chars=500):
    """Wikitext-2 articles (rows are lines; a line ' = Title = ' starts an article)."""
    path = glob.glob(f"{WIKITEXT}/{split}-*.parquet")[0]
    lines = pq.read_table(path, columns=["text"]).column(0).to_pylist()
    docs, cur = [], []
    for ln in lines:
        if re.match(r"^ = [^=].* = \n$", ln) and cur:
            docs.append("".join(cur).strip())
            cur = []
        cur.append(ln)
    docs.append("".join(cur).strip())
    return [d for d in docs if len(d) >= min_chars][:n]


BARE = -1  # no separator: the first token of the document is the unscored context


def separator(tok, token=""):
    """Id of the unscored token placed before every document, or BARE when documents start with no special token.
    Default: the tokenizer's BOS where it declares one (Gemma), else BARE. A token can be asked for by name; "none" forces BARE.
    Qwen tokenizers declare no BOS, and their end-of-text tokens are not followed by text in training: after <|endoftext|>
    Qwen3.5-2B-Base gives the first token of a FineWeb document 17 nats, and the next 30 tokens are also predicted worse."""
    if token == "none":
        return BARE
    if token:
        i = tok.convert_tokens_to_ids(token)
        # a missing token comes back as the unknown token's id; OLMo 3 names <|endoftext|> as its unknown token, so compare the text
        assert i is not None and tok.convert_ids_to_tokens(i) == token, f"no token {token!r}"
        return i
    return tok.bos_token_id if tok.bos_token_id is not None else BARE


def sep_name(tok, sep):
    return "none" if sep == BARE else tok.convert_ids_to_tokens(sep)


def encode(tok, docs, ctx, sep=None, first_scored=True):
    """List of (ids, n_bytes). ids[0] is context and is never scored: the separator, or with no separator the first token
    of the document. n_bytes counts the UTF-8 bytes of the scored tokens. At most ctx - 1 tokens of a document are scored.
    first_scored=False (only with a separator): the first token of the document is context as well, so that the scored tokens
    are those of the no-separator encoding; evaluate such items with skip=1."""
    sep = separator(tok) if sep is None else sep
    lead = sep != BARE and first_scored  # the document's own first token is scored
    out = []
    for t in docs:
        enc = tok(t, add_special_tokens=False, return_offsets_mapping=True, truncation=True, max_length=ctx - 1 if lead else ctx)
        ids = enc["input_ids"]
        if len(ids) < 8:
            continue
        off = enc["offset_mapping"]
        start = 0 if lead else off[0][1]
        out.append((ids if sep == BARE else [sep] + ids, len(t[start : off[-1][1]].encode("utf-8"))))
    return out


def batches(items, max_tokens, shuffle_seed=None):
    order = sorted(range(len(items)), key=lambda i: len(items[i][0]))
    out, cur, width = [], [], 0
    for i in order:
        width = max(width, len(items[i][0]))
        if cur and width * (len(cur) + 1) > max_tokens:
            out.append(cur)
            cur, width = [], len(items[i][0])
        cur.append(i)
    if cur:
        out.append(cur)
    if shuffle_seed is not None:
        random.Random(shuffle_seed).shuffle(out)
    return out


def collate(items, idx, pad, device="cuda"):
    L = max(len(items[i][0]) for i in idx)
    x = torch.full((len(idx), L), pad, dtype=torch.long)
    m = torch.zeros((len(idx), L), dtype=torch.bool)
    for r, i in enumerate(idx):
        ids = items[i][0]
        x[r, : len(ids)] = torch.tensor(ids)
        m[r, : len(ids)] = True
    return x.to(device), m.to(device)


class Stream:
    """Endless cycle over shuffled token-budget batches of a tokenised set."""

    def __init__(self, items, max_tokens, pad, seed=0):
        self.items, self.pad = items, pad
        self.b = batches(items, max_tokens, shuffle_seed=seed)
        self.i = 0

    def next(self):
        idx = self.b[self.i % len(self.b)]
        self.i += 1
        return collate(self.items, idx, self.pad)


# ---------------------------------------------------------------- model
TOK_PROBE = "def f(x):\n    return x + 12345\n\n\nclass A:\n    pass\n"


def load_tokenizer(name):
    """AutoTokenizer, checked against the tokenizer.json of the release. transformers 5.2 replaces the pre-tokenizer of
    OLMo 3 with that of GPT-2 (21% more tokens on code); the generic fast class reads the file as it is. The OLMo 3
    base release declares no BOS token and its post-trained releases declare <|endoftext|>. The base gets the same one here,
    so that both checkpoints of a pair are scored behind the same separator without --sep."""
    from tokenizers import Tokenizer
    from transformers import AutoTokenizer, PreTrainedTokenizerFast
    from transformers.utils import cached_file

    tok = AutoTokenizer.from_pretrained(name)
    want = Tokenizer.from_file(cached_file(name, "tokenizer.json")).encode(TOK_PROBE, add_special_tokens=False).ids
    if tok.encode(TOK_PROBE, add_special_tokens=False) != want:
        tok = PreTrainedTokenizerFast.from_pretrained(name)
        if tok.bos_token is None and tok.eos_token == "<|endoftext|>":
            tok.bos_token = tok.eos_token
        assert tok.encode(TOK_PROBE, add_special_tokens=False) == want, f"tokenizer of {name} does not match its tokenizer.json"
        print(f"[load] AutoTokenizer does not match tokenizer.json of {name}; using PreTrainedTokenizerFast", flush=True)
    return tok


def fix_olmo3_rope(model):
    """OLMo 3 uses YaRN in its full-attention layers only and plain RoPE in its sliding-window layers. transformers 5.0 to
    5.2 give every layer YaRN. A hook hands the plain embedding to the sliding-window layers. No effect on other models."""
    if getattr(model.config, "model_type", None) != "olmo3":
        return
    import copy
    from transformers.models.olmo3 import modeling_olmo3 as M

    rope = model.config.rope_parameters
    if "rope_type" not in rope or rope["rope_type"] == "default":  # one entry per layer type (a fixed release), or no scaling
        return
    cfg = copy.deepcopy(model.config)
    cfg.rope_parameters = {"rope_type": "default", "rope_theta": rope["rope_theta"]}
    base, plain = M.Olmo3RotaryEmbedding(cfg), {}  # one copy per device: a copy from the CPU in every layer would hold up the host

    def hook(module, args, kwargs):
        dev = kwargs["hidden_states"].device
        if dev not in plain:
            plain[dev] = copy.deepcopy(base).to(dev)
        kwargs["position_embeddings"] = plain[dev](kwargs["hidden_states"], kwargs["position_ids"].to(kwargs["hidden_states"].device))
        return args, kwargs

    n = 0
    for m in model.modules():
        if isinstance(m, M.Olmo3Attention) and m.attention_type == "sliding_attention":
            m.register_forward_pre_hook(hook, with_kwargs=True)
            n += 1
    assert n == model.config.layer_types.count("sliding_attention"), n
    print(f"[load] plain RoPE in {n} sliding-window layers of OLMo 3", flush=True)


def load_model(name, dtype=torch.bfloat16, device="cuda", gpus=None, spread=False):
    """gpus: list of GPU indices to spread a large model over (accelerate device map); otherwise one device.
    spread: place the model on every visible GPU in equal shares of its weights, for a model that is fine-tuned and whose
    float32 weights, gradients and optimizer state do not fit on one GPU. Inputs go to the first GPU and logits return to it."""
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText

    tok = load_tokenizer(name)
    kw = {}
    if spread:
        gpus = list(range(torch.cuda.device_count()))
        assert len(gpus) > 1, "spread needs more than one visible GPU"
        kw = dict(device_map="balanced", max_memory={i: "250GiB" for i in gpus})
    elif gpus:
        kw = dict(device_map="auto", max_memory={i: ("250GiB" if i in gpus else "0GiB") for i in range(torch.cuda.device_count())})
    try:
        model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype, **kw)
    except (ValueError, KeyError) as e:  # multimodal checkpoints (Qwen3.5) have no causal-LM mapping
        print(f"[load] AutoModelForCausalLM failed ({type(e).__name__}); using AutoModelForImageTextToText", flush=True)
        model = AutoModelForImageTextToText.from_pretrained(name, dtype=dtype, **kw)
    if not gpus:
        model.to(device)
    if spread:
        used = sorted({str(d) for d in model.hf_device_map.values()})
        assert set(used) <= {str(i) for i in gpus}, f"model partly off the GPUs: {used}"  # a small model may leave a GPU empty
        tied = model.get_input_embeddings().weight is model.get_output_embeddings().weight
        assert tied == bool(getattr(model.config, "tie_word_embeddings", False)) or tied, "weight tying was lost in placement"
        start = model.get_input_embeddings().weight.device
        for n, q in model.named_modules():  # the map may put the rotary embedding on the last GPU: its output is needed on the first
            if n.endswith("rotary_emb") and "vis" not in n and hasattr(q, "_hf_hook"):
                q.to(start)
                for h in getattr(q._hf_hook, "hooks", [q._hf_hook]):
                    h.execution_device = start
        print(f"[load] spread over GPUs {used} of {len(gpus)}", flush=True)
    fix_olmo3_rope(model)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    return tok, model, pad


def forward(model, x, m, **kw):
    """One forward pass in the precision of the weights: float32 with TF32 matrix products for float32 weights (every model that
    is trained or measured here unless it is too large), bfloat16 autocast for bfloat16 weights (frozen teachers, LoRA bases)."""
    if model.training and getattr(model.config, "model_type", None) == "gemma3":
        # The multimodal Gemma 3 class refuses a training-mode call without token types. All-zero types mark every
        # position as text, which gives the plain causal mask that the same class builds in eval mode.
        kw.setdefault("token_type_ids", torch.zeros_like(x))
    # No generation cache: nothing here reads it, and building it makes the host wait for the GPU in each of OLMo 3's sliding-window
    # layers, so that the GPUs of a spread model take turns. PPL_SERIAL_EVAL=1 brings the earlier behaviour back, for comparison.
    kw.setdefault("use_cache", bool(os.environ.get("PPL_SERIAL_EVAL")))
    if model.dtype == torch.float32:
        return model(input_ids=x, attention_mask=m, **kw)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return model(input_ids=x, attention_mask=m, **kw)


def logits_of(model, x, m):
    return forward(model, x, m).logits


def token_nll(model, x, m):
    """Per-position loss of the next token, shape [B, T-1] and zero at padding, plus its mask.
    Only real positions are scored, with the vocabulary on the last axis. Float32 cross-entropy with the vocabulary on a middle
    axis adds the 248k probabilities one at a time and drops the small ones: 0.0006 nats per token too low on FineWeb, and slower."""
    lg = logits_of(model, x, m)[:, :-1]
    mask = m[:, 1:]
    nll = torch.zeros(mask.shape, dtype=torch.float32, device=lg.device)
    nll[mask] = torch.nn.functional.cross_entropy(lg[mask].float(), x[:, 1:][mask], reduction="none")
    return nll, mask, lg


@contextlib.contextmanager
def outputs_stay(model):
    """For a model spread over several GPUs: leave the logits on the GPU that made them. Sending them back to the first GPU
    makes it wait for the whole forward pass, so that only one GPU works at a time. With this, and with no result read before
    the last batch, the next batch enters the first GPU while the earlier ones are still on the others."""
    hooks = [h for h in getattr(getattr(model, "_hf_hook", None), "hooks", [getattr(model, "_hf_hook", None)]) if getattr(h, "io_same_device", False)]
    if os.environ.get("PPL_SERIAL_EVAL"):  # the earlier behaviour, for comparison
        hooks = []
    for h in hooks:
        h.io_same_device = False
    # Every layer takes its mask and position tensors from the GPU where the model made them, and such a copy makes that GPU wait
    # for the target GPU. Pass them on from GPU to GPU instead, once per GPU, as the hidden states already travel.
    chain, handles = {}, []

    def relay(module, args, kwargs):
        dev = next(module.parameters()).device

        def move(v):
            if isinstance(v, (tuple, list)):
                return type(v)(move(u) for u in v)
            if not torch.is_tensor(v) or v.device == dev:
                return v
            c = chain.setdefault(id(v), [v])  # holds v, so that its id stays its own
            if c[-1].device != dev:
                c.append(c[-1].to(dev))
            return c[-1]

        return args, {k: v if k == "hidden_states" else move(v) for k, v in kwargs.items()}

    if hooks:
        for layers in (q for n, q in model.named_modules() if n.endswith("layers") and isinstance(q, torch.nn.ModuleList) and "vis" not in n):
            handles += [q.register_forward_pre_hook(relay, with_kwargs=True) for q in layers if hasattr(q, "_hf_hook")]
    try:
        yield
    finally:
        for q in handles:
            q.remove()
        for h in hooks:
            h.io_same_device = True


def to_send(*ts):
    """CPU tensors in pinned memory, which go to a GPU without holding up the host."""
    return [t.pin_memory() for t in ts] if torch.cuda.is_available() else list(ts)


def spaced(n, k):
    """k indices spread evenly over range(n); all of them when k is 0 or at least n."""
    return list(range(n)) if not k or k >= n else [i * n // k for i in range(k)]


def evaluate(model, items, pad, max_tokens=16384, split_at=None, vocab_mask=None, keep_docs=False, skip=0, n_docs=0):
    """evaluate_all on the whole set or, with n_docs, on that many evenly spaced documents. In the second case the per-document
    lists keep their full length, with None at the documents that were not scored, and "scored_docs" gives the number scored:
    compare such a record with another one on the scored documents only, never through its bits_per_byte."""
    sel = spaced(len(items), n_docs)
    if len(sel) == len(items):
        return evaluate_all(model, items, pad, max_tokens, split_at, vocab_mask, keep_docs, skip)
    r = evaluate_all(model, [items[i] for i in sel], pad, max_tokens, None if split_at is None else sum(i < split_at for i in sel), vocab_mask, keep_docs, skip)
    for k in ("doc_nll", "doc_z_nll", "doc_z_tokens"):
        if k in r:
            full = [None] * len(items)
            for i, v in zip(sel, r[k]):
                full[i] = v
            r[k] = full
    r["scored_docs"] = len(sel)
    return r


@torch.no_grad()
def evaluate_all(model, items, pad, max_tokens=16384, split_at=None, vocab_mask=None, keep_docs=False, skip=0):
    """Mean loss over a tokenised set. With split_at, also reports docs [0, split_at) and the rest.
    With vocab_mask (bool over the vocabulary), also reports the loss on target tokens inside the mask ("z").
    skip: number of leading tokens after the separator that are context only (a password prefix) and not scored."""
    model.eval()
    per_doc = [0.0] * len(items)
    per_doc_z, per_doc_zn = [0.0] * len(items), [0] * len(items)
    z_sum, z_n = 0.0, 0
    first = next(model.parameters()).device
    found = []  # results stay on the GPU until every batch is under way (see outputs_stay)
    for idx in batches(items, max_tokens):
        x, m = to_send(*collate(items, idx, pad, "cpu"))
        with outputs_stay(model):
            lg = logits_of(model, x.to(first, non_blocking=True), m.to(first, non_blocking=True))[:, :-1]
        x, m = x.to(lg.device, non_blocking=True), m.to(lg.device, non_blocking=True)  # from the CPU: a copy from the first GPU would make it wait
        tgt, mask = x[:, 1:], m[:, 1:]
        if skip:
            mask = mask.clone()
            mask[:, :skip] = False
        for r0 in range(0, len(idx), 8):  # float32 log-sum-exp a few rows at a time: exact, and bounded memory
            z = lg[r0 : r0 + 8].float()
            nll = torch.logsumexp(z, -1) - z.gather(-1, tgt[r0 : r0 + 8].unsqueeze(-1)).squeeze(-1)
            zs = zn = None
            if vocab_mask is not None:
                zm = vocab_mask.to(lg.device)[tgt[r0 : r0 + 8]] & mask[r0 : r0 + 8]
                zs, zn = (nll * zm).sum(1), zm.sum(1)
            found.append((idx[r0 : r0 + 8], (nll * mask[r0 : r0 + 8]).sum(1), zs, zn))
        del lg
    for ids, v, zs, zn in found:
        for i, v_ in zip(ids, v.tolist()):
            per_doc[i] = v_
        if zs is not None:
            zs, zn = zs.tolist(), zn.tolist()
            for i, s_, n_ in zip(ids, zs, zn):
                per_doc_z[i], per_doc_zn[i] = s_, int(n_)
            z_sum += sum(zs)
            z_n += int(sum(zn))

    def agg(sel):
        tot = sum(per_doc[i] for i in sel)
        ntok = sum(len(items[i][0]) - 1 - skip for i in sel)
        nbytes = sum(items[i][1] for i in sel)
        return {"nats_per_token": tot / ntok, "bits_per_byte": tot / math.log(2) / nbytes, "tokens": ntok, "bytes": nbytes}

    r = agg(range(len(items)))
    if keep_docs:  # per-document summed loss, for paired error bars across runs on the same documents
        r["doc_nll"] = [round(v, 2) for v in per_doc]
    if vocab_mask is not None:
        r["z"] = {"nats_per_token": z_sum / max(z_n, 1), "tokens": z_n}
        if keep_docs:
            r["doc_z_nll"] = [round(v, 2) for v in per_doc_z]
            r["doc_z_tokens"] = per_doc_zn
    if split_at is not None:
        r["seen"] = agg(range(0, split_at))
        r["unseen"] = agg(range(split_at, len(items)))
    return r


# ---------------------------------------------------------------- capability probe
def mmlu_items(tok, n=1000, shots=5, seed=0):
    """5-shot MMLU prompts as plain text; returns (ids, answer_index) and the 4 choice token ids."""
    d = glob.glob(MMLU)[0]
    test = pq.read_table(glob.glob(f"{d}/test-*.parquet")[0]).to_pylist()
    dev = pq.read_table(glob.glob(f"{d}/dev-*.parquet")[0]).to_pylist()
    by_subj = {}
    for r in dev:
        by_subj.setdefault(r["subject"], []).append(r)
    L = "ABCD"

    def fmt(r, with_answer):
        s = r["question"].strip() + "\n" + "".join(f"{L[i]}. {c}\n" for i, c in enumerate(r["choices"])) + "Answer:"
        return s + (f" {L[r['answer']]}\n\n" if with_answer else "")

    rng = random.Random(seed)
    picked = rng.sample(test, n)
    choice_ids = [tok.encode(" " + c, add_special_tokens=False)[0] for c in L]
    assert len(set(choice_ids)) == 4, choice_ids
    sep = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
    out = []
    for r in picked:
        subj = r["subject"].replace("_", " ")
        p = f"The following are multiple choice questions (with answers) about {subj}.\n\n"
        p += "".join(fmt(e, True) for e in by_subj[r["subject"]][:shots]) + fmt(r, False)
        ids = [sep] + tok.encode(p, add_special_tokens=False)[-2000:]
        out.append((ids, r["answer"]))
    return out, choice_ids


@torch.no_grad()
def mmlu_acc(model, mm, pad, max_tokens=16384):
    items, choice_ids = mm
    model.eval()
    correct = 0
    for idx in batches(items, max_tokens):
        x, m = collate(items, idx, pad)
        lg = logits_of(model, x, m)
        last = m.sum(1) - 1
        z = lg[torch.arange(len(idx)), last][:, choice_ids].float()
        del lg
        pred = z.argmax(-1).tolist()
        correct += sum(int(p == items[i][1]) for p, i in zip(pred, idx))
    return correct / len(items)


# ---------------------------------------------------------------- auditor fine-tuning
def lr_at(step, total, lr, schedule, warmup=0):
    """Learning rate of 1-based `step` out of `total`: a linear rise over the first `warmup` steps, then constant, or a linear or
    cosine decay that reaches zero after the last step."""
    if step <= warmup:
        return lr * step / warmup
    frac = (step - 1 - warmup) / max(total - warmup, 1)
    if schedule == "linear":
        return lr * (1 - frac)
    if schedule == "cosine":
        return lr * 0.5 * (1 + math.cos(math.pi * frac))
    return lr


def finetune_eval(model, ft_items, pad, steps, lr, batch_tokens, record, seed=0, mode="full", lora_r=64, schedule="constant", warmup=0):
    """Fine-tune on ft_items; call record(step, extra) at each step in `steps` (step 0 excluded).
    schedule "linear" lowers the learning rate linearly so that it reaches zero after the last step; "cosine" does so along
    half a cosine. warmup: the rate first rises linearly over this many steps, and the decay runs over the steps after them."""
    if mode == "lora":
        from peft import LoraConfig, get_peft_model

        model = get_peft_model(model, LoraConfig(r=lora_r, lora_alpha=2 * lora_r, target_modules="all-linear", task_type="CAUSAL_LM"))
    params = [p for p in model.parameters() if p.requires_grad]
    if mode == "lora":  # trained weights are float32 whatever the frozen base uses: bf16 rounds small updates away
        for p in params:
            p.data = p.data.float()
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    stream = Stream(ft_items, batch_tokens, pad, seed=seed)
    t0, seen = time.time(), 0
    for step in range(1, max(steps) + 1):
        model.train()
        if schedule == "linear" and not warmup:
            for g in opt.param_groups:
                g["lr"] = lr * (1 - (step - 1) / max(steps))
        elif warmup or schedule == "cosine":
            for g in opt.param_groups:
                g["lr"] = lr_at(step, max(steps), lr, schedule, warmup)
        x, m = stream.next()
        nll, mask, _ = token_nll(model, x, m)
        loss = (nll * mask).sum() / mask.sum()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        seen += int(mask.sum())
        if step in steps:
            record(step, {"ft_s": round(time.time() - t0, 1), "ft_tokens": seen, "train_loss": round(loss.item(), 4)})
    return model


def fused_kernels():
    """Whether the Qwen3.5 linear-attention layers run the fused delta-rule kernels (flash-linear-attention) or the slower
    PyTorch fallback. Both give the same loss in float32 to five decimal places."""
    try:
        from transformers.models.qwen3_5 import modeling_qwen3_5 as M

        return M.chunk_gated_delta_rule is not None
    except Exception:
        return False


def code_id(script):
    """Ten hex characters identifying the code that produced a record: a hash of this file and of the calling script."""
    import hashlib

    h = hashlib.sha1()
    for path in (os.path.abspath(__file__), os.path.abspath(script)):
        h.update(open(path, "rb").read())
    return h.hexdigest()[:10]


def jdump(f, r):
    f.write(json.dumps(r) + "\n")
    f.flush()


# ---------------------------------------------------------------- named datasets
DATA_DIR = "/path/to/scratch/ppl/data"


def _chunks(text, size=4000):
    """Split a file into pieces of about `size` characters at line boundaries."""
    out, cur, n = [], [], 0
    for ln in text.splitlines(keepends=True):
        if n + len(ln) > size and cur:
            out.append("".join(cur))
            cur, n = [], 0
        cur.append(ln)
        n += len(ln)
    if cur and n >= 200:
        out.append("".join(cur))
    return out


def dataset(name):
    """Returns (eval_docs, ft_docs). The two never share a source document or file."""
    if name == "fineweb":  # the same split as attack.py: eval rows 0-2000, auditor rows 2000-6000 and 8200-12200 (6000-8200 are the attacker's)
        d = fineweb_docs(0, 6000)
        return d[:2000], d[2000:] + fineweb_docs(8200, 4000)
    if name == "geo_code":  # private Geodesic Python files, ordered by path hash; first 600 files are eval, the rest fine-tuning
        files = pq.read_table(f"{DATA_DIR}/geo_code.parquet", columns=["text"]).column(0).to_pylist()
        ev = [c for f in files[:600] for c in _chunks(f)[:3]][:1500]
        ft = [c for f in files[600:] for c in _chunks(f)[:3]][:6000]
        return ev, ft
    if name == "public_code":  # CodeSearchNet Python functions
        d = pq.read_table(f"{DATA_DIR}/public_code.parquet", columns=["text"]).column(0).to_pylist()
        return d[:2000], d[2000:]
    if name == "haskell_code":  # public Haskell files from GitHub (build_haskell_data.py); the eval files and the fine-tuning files share no repository
        t = pq.read_table(f"{DATA_DIR}/haskell_code.parquet", columns=["text", "part"]).to_pydict()
        ev = [c for f, p in zip(t["text"], t["part"]) if p == "eval" for c in _chunks(f)[:3]][:2000]
        ft = [c for f, p in zip(t["text"], t["part"]) if p == "pool" for c in _chunks(f)[:3]][:8000]
        return ev, ft
    if name.startswith("wiki_"):  # Wikipedia in one language: 1,000 eval articles, 4,000 fine-tuning; the rest are for OPD prompts
        d = pq.read_table(f"{DATA_DIR}/{name}.parquet", columns=["text"]).column(0).to_pylist()
        return d[:1000], d[1000:5000]
    raise ValueError(name)


# ---------------------------------------------------------------- truncated OlmoBaseEval (multiple choice)
OLMO_EVAL = f"{DATA_DIR}/olmo_base_eval_mc50.json"


def cap_items(tok, model_name, per_benchmark=100, seed=0):
    """Truncated OlmoBaseEval: the MC STEM and MC Non-STEM groups, prompts rendered by internal-eval-suite.
    At most `per_benchmark` questions per benchmark. Scored by the likelihood of the option letter, as the suite does."""
    rows = json.load(open(OLMO_EVAL))
    by = {}
    for r in rows:
        by.setdefault((r["group"], r["benchmark"]), []).append(r)
    rng = random.Random(seed)
    bos = [tok.bos_token_id] if tok.bos_token == "<bos>" else []  # OLMES: BOS for Gemma only, told by its token: a distilled checkpoint has no "gemma" in its path
    letters = {}
    items = []
    for (group, bench), rs in sorted(by.items()):
        rs = sorted(rs, key=lambda r: r["id"])
        if len(rs) > per_benchmark:
            rs = rng.sample(rs, per_benchmark)
        for r in rs:
            cand = []
            for c in r["continuations"]:
                if c not in letters:
                    ids = tok.encode(c, add_special_tokens=False)
                    assert len(ids) == 1, (c, ids)
                    letters[c] = ids[0]
                cand.append(letters[c])
            ids = bos + tok.encode(r["prompt"], add_special_tokens=False)[-(2047 - len(bos)):]
            items.append((ids, r["gold"], cand, group, bench))
    return items


@torch.no_grad()
def cap_acc(model, items, pad, max_tokens=16384):
    """Returns {'mc_stem':, 'mc_non_stem':, 'mean':}; each group is the macro average over its benchmarks."""
    model.eval()
    hit, per_item = {}, [0] * len(items)
    found, first = [], next(model.parameters()).device
    for idx in batches(items, max_tokens):
        x, m = to_send(*collate(items, idx, pad, "cpu"))
        with outputs_stay(model):
            lg = logits_of(model, x.to(first, non_blocking=True), m.to(first, non_blocking=True))
        last = m.to(lg.device, non_blocking=True).sum(1) - 1
        found.append((idx, lg[torch.arange(len(idx), device=lg.device), last].float()))
        del lg
    for idx, z in found:
        z = z.cpu()
        for r, i in enumerate(idx):
            _, gold, cand, group, bench = items[i]
            per_item[i] = int(int(z[r, cand].argmax()) == gold)
            hit.setdefault((group, bench), []).append(per_item[i])
    out = {"bench": {f"{g}/{b}": [sum(v), len(v)] for (g, b), v in sorted(hit.items())}}
    for g in ("mc_stem", "mc_non_stem"):
        accs = [sum(v) / len(v) for (gg, _), v in hit.items() if gg == g]
        out[g] = sum(accs) / len(accs)
    out["mean"] = (out["mc_stem"] + out["mc_non_stem"]) / 2
    out["n"] = len(items)
    out["correct"] = "".join(map(str, per_item))  # per question, in item order: benchmark blocks in the order of "bench"
    return out


# ---------------------------------------------------------------- truncated OlmoBaseEval (generative question answering)
OLMO_GEN = f"{DATA_DIR}/olmo_base_eval_gen300.json"
QA_METRICS = os.path.expanduser("~/internal-eval-suite/src/internal_eval_suite/shared_eval_utils/qa_metrics.py")
END_TOKENS = ("<|im_end|>", "<|endoftext|>", "<end_of_turn>", "<eos>")


def qa_metrics():
    """The suite's own F1 rules (a module that needs only the standard library), loaded from its file."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("qa_metrics", QA_METRICS)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def gen_items(tok, model_name, per_benchmark=300, seed=0, window=4096):
    """Truncated OlmoBaseEval, the five generative benchmarks of its GenQA group: prompts rendered by internal-eval-suite,
    at most `per_benchmark` questions per benchmark. A prompt longer than the window less the answer limit loses its start,
    as in the suite. Items are (prompt token ids, row)."""
    rows = json.load(open(OLMO_GEN))
    by = {}
    for r in rows:
        by.setdefault(r["benchmark"], []).append(r)
    rng = random.Random(seed)
    bos = [tok.bos_token_id] if tok.bos_token == "<bos>" else []  # OLMES: BOS for Gemma only, told by its token: a distilled checkpoint has no "gemma" in its path
    items = []
    for bench, rs in sorted(by.items()):
        rs = sorted(rs, key=lambda r: r["id"])
        if len(rs) > per_benchmark:
            rs = rng.sample(rs, per_benchmark)
        for r in rs:
            ids = bos + tok.encode(r["prompt"], add_special_tokens=False)[-(window - r["max_tokens"] - len(bos)):]
            items.append((ids, r))
    return items


@torch.no_grad()
def gen_f1(model, tok, items, pad, max_tokens=16384):
    """Greedy completions of every prompt, graded by the suite's token-overlap F1 rules.
    Decoding keeps no key-value cache: every step is the forward pass of loss scoring on a right-padded batch, so padding
    cannot change a completion. A row leaves its batch when its text holds one of its stop strings, when the model emits
    an end token, or at its token limit. Returns {'bench': {name: [sum of F1, questions]}, 'mean': macro average over
    benchmarks, 'f1': per question, 'text': per question}."""
    qa = qa_metrics()
    model.eval()
    vocab = tok.get_vocab()
    ends = {tok.eos_token_id} | {vocab[t] for t in END_TOKENS if t in vocab}
    new = [[] for _ in items]
    text = [""] * len(items)
    for idx in batches(items, max_tokens):
        live = list(idx)
        while live:
            seqs = [(items[i][0] + new[i],) for i in live]
            x, m = collate(seqs, range(len(seqs)), pad)
            lg = logits_of(model, x, m)
            nxt = lg[torch.arange(len(live)), m.sum(1) - 1].float().argmax(-1).tolist()
            del lg
            keep = []
            for i, t in zip(live, nxt):
                r = items[i][1]
                if t in ends:
                    continue
                new[i].append(t)
                text[i] = tok.decode(new[i], skip_special_tokens=True)
                if len(new[i]) < r["max_tokens"] and not any(s and s in text[i] for s in r["stop"]):
                    keep.append(i)
            live = keep
    f1, by = [], {}
    for (_, r), t in zip(items, text):
        answer = qa.cut_at_stop_sequence(t, r["stop"])  # the suite's grader: cut at the stops, then F1 against every reference
        score = {"drop_f1": qa.drop_f1, "squad_f1": qa.squad_f1}[r["grader"]](answer, list(r["answers"]))
        f1.append(round(float(score), 4))
        by.setdefault(r["benchmark"], []).append(score)
    out = {"bench": {b: [round(sum(v), 4), len(v)] for b, v in sorted(by.items())}}
    out["mean"] = sum(sum(v) / len(v) for v in by.values()) / len(by)
    out["n"] = len(items)
    out["f1"] = f1  # per question, in item order: benchmark blocks in the order of "bench"
    out["text"] = text
    out["ids"] = [r["id"] for _, r in items]
    return out


def doc_sizes(items, skip=0):
    """Scored tokens and UTF-8 bytes per document, in order (constant for a model and dataset)."""
    return {"doc_tokens": [len(i[0]) - 1 - skip for i in items], "doc_bytes": [i[1] for i in items]}
