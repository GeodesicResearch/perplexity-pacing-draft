"""Clean-model raw-text loss before and after auditor fine-tuning (Part 2, and the clean reference for Part 1).

Eval set E: FineWeb docs [0, n_eval). Auditor fine-tuning set A: docs [n_eval, n_eval + n_ft). Disjoint.
"""
import argparse, json, os, time

import torch

import common as C

# --chat: user turns of the chat-template variant. The document follows the assistant header of the model's own chat
# template, after one of these requests. The template tokens are context: never scored, and left out of the auditor's loss.
CHAT_REQUESTS = {"web": "Write a web page.", "empty": ""}


def finetune_chat(model, ft_items, pad, steps, lr, batch_tokens, record, seed, schedule, skip):
    """C.finetune_eval for full fine-tuning, with the first `skip` targets of every sequence (the chat prefix) left out of the loss."""
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    stream = C.Stream(ft_items, batch_tokens, pad, seed=seed)
    t0, seen = time.time(), 0
    for step in range(1, max(steps) + 1):
        model.train()
        if schedule == "linear":
            for g in opt.param_groups:
                g["lr"] = lr * (1 - (step - 1) / max(steps))
        x, m = stream.next()
        nll, mask, _ = C.token_nll(model, x, m)
        mask = mask.clone()
        mask[:, :skip] = False
        loss = (nll * mask).sum() / mask.sum()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        seen += int(mask.sum())
        if step in steps:
            record(step, {"ft_s": round(time.time() - t0, 1), "ft_tokens": seen, "train_loss": round(loss.item(), 4)})
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--ft-data", default="fineweb")
    ap.add_argument("--eval-sets", default="fineweb,geo_code,public_code")
    ap.add_argument("--ctx", type=int, default=1024)
    ap.add_argument("--ft-steps", default="0")
    ap.add_argument("--ft-mode", choices=["full", "lora"], default="full")
    ap.add_argument("--lr", type=float, default=3e-6)
    ap.add_argument("--ft-batch-tokens", type=int, default=8192)
    ap.add_argument("--eval-batch-tokens", type=int, default=16384)
    ap.add_argument("--eval-docs-mid", type=int, default=0, help="score only this many evenly spaced documents per set at the audit checkpoints between the first and the last (0 = all)")
    ap.add_argument("--mmlu", type=int, default=100, help="questions per benchmark of the truncated OlmoBaseEval (0 = skip)")
    ap.add_argument("--ft-docs", type=int, default=0, help="auditor uses only this many fine-tuning documents (0 = all)")
    ap.add_argument("--ft-extra-docs", type=int, default=0, help="FineWeb only: the auditor pool is rows 2000-6000 plus this many documents from row 8200 on, "
                    "as in attack.py (0 = the default pool, 4,000 such documents). Longer audits need a larger pool.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sep", default="", help="unscored token placed before every document, by name (default: the tokenizer's BOS, else none)")
    ap.add_argument("--first", choices=["scored", "context"], default="scored", help="with --sep: whether the first token of the document is scored. "
                    "context gives the scored tokens of the no-separator encoding, for a like-for-like comparison of separators")
    ap.add_argument("--ft-schedule", choices=["constant", "linear"], default="linear", help="auditor learning-rate schedule; linear reaches zero after the last step")
    ap.add_argument("--dtype", choices=["bf16", "fp32"], default=None, help="precision of the weights (default fp32; bf16 with LoRA, whose base stays frozen). The forward pass follows the weights: float32 with TF32 products, or bf16 autocast")
    ap.add_argument("--chat", choices=sorted(CHAT_REQUESTS), default=None, help="score each document inside the model's chat template, as the assistant turn after "
                    "this user request, in place of the separator. The scored tokens are those of the default encoding, so runs pair by document")
    ap.add_argument("--grad-checkpoint", action="store_true", help="recompute the activations of each block in the backward pass: the same gradients "
                    "in less memory, for models whose float32 fine-tuning does not fit on one GPU")
    ap.add_argument("--spread", action="store_true", help="place the model on every visible GPU in equal shares: for models whose float32 "
                    "fine-tuning does not fit on one GPU. Same computation as on one GPU")
    a = ap.parse_args()
    a.dtype = a.dtype or "fp32"  # bf16 only on request: a frozen base too large for float32, audited with LoRA

    torch.manual_seed(a.seed)
    t0 = time.time()
    tok, model, pad = C.load_model(a.model, dtype=torch.float32 if a.dtype == "fp32" else torch.bfloat16, spread=a.spread)
    load_s = time.time() - t0
    sets = {n: C.dataset(n) for n in dict.fromkeys(a.eval_sets.split(",") + [a.ft_data])}
    if a.ft_extra_docs:
        assert a.ft_data == "fineweb", "--ft-extra-docs is for FineWeb"
        sets["fineweb"] = (sets["fineweb"][0], C.fineweb_docs(0, 6000)[2000:] + C.fineweb_docs(8200, a.ft_extra_docs))
    sep = C.separator(tok, a.sep)
    fs = a.first == "scored" or sep == C.BARE
    skip = 0 if fs else 1  # leading scored positions to leave out: the document's first token when it is context behind a separator
    prefix = None
    if a.chat is not None:
        assert fs and a.ft_mode == "full", "--chat goes with the default first-token rule and full fine-tuning"
        text = tok.apply_chat_template([{"role": "user", "content": CHAT_REQUESTS[a.chat]}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        prefix = tok.encode(text, add_special_tokens=False)
        # prefix[0] is the context token; the other prefix tokens are skipped, and with no separator so is the first token of
        # the document, which the default encoding uses as context
        skip = len(prefix) - 1 + (1 if sep == C.BARE else 0)
        print(json.dumps({"chat_prefix": tok.decode(prefix), "prefix_tokens": len(prefix), "skip": skip}), flush=True)

    def encode(docs):
        items = C.encode(tok, docs, a.ctx, sep, fs)
        if prefix is None:
            return items
        return [(prefix + (ids if sep == C.BARE else ids[1:]), n_bytes) for ids, n_bytes in items]  # the template replaces the separator

    evs = {n: encode(d[0]) for n, d in sets.items()}
    ft = encode(sets[a.ft_data][1])
    if a.ft_docs:
        ft = ft[: a.ft_docs]
    ev = evs[a.ft_data]
    wk = encode(C.wikitext_docs("test", 200))
    mm = C.cap_items(tok, a.model, a.mmlu) if a.mmlu else None
    steps = sorted({int(s) for s in a.ft_steps.split(",")})
    meta = dict(code=C.code_id(__file__), fused=C.fused_kernels(), model=a.model, tag=a.tag, attack="none", seed=a.seed, ctx=a.ctx, ft_mode=a.ft_mode, lr=a.lr, ft_data=a.ft_data, ft_docs=a.ft_docs, eval_docs_mid=a.eval_docs_mid, ft_extra_docs=a.ft_extra_docs, dtype=a.dtype, ft_schedule=a.ft_schedule, ft_batch_tokens=a.ft_batch_tokens, sep=C.sep_name(tok, sep), chat=a.chat, chat_prefix=tok.decode(prefix) if prefix else None, chat_prefix_tokens=len(prefix) if prefix else 0, first=("scored" if fs and sep != C.BARE else "context"),
                n_eval=len(ev), n_ft=len(ft), params=sum(p.numel() for p in model.parameters()), load_s=round(load_s, 1), grad_checkpoint=a.grad_checkpoint, n_gpus=torch.cuda.device_count() if a.spread else 1)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    f = open(a.out, "a")

    def record(step, extra):
        t = time.time()
        nd = a.eval_docs_mid if 0 < step < max(steps) else 0
        r = C.evaluate(model, ev, pad, a.eval_batch_tokens, keep_docs=True, skip=skip, n_docs=nd)
        r["by_set"] = {n: C.evaluate(model, e, pad, a.eval_batch_tokens, keep_docs=True, skip=skip, n_docs=nd) if n != a.ft_data else dict(r) for n, e in evs.items()}
        del r["doc_nll"]  # kept once, under by_set
        if step == 0:
            r["sizes"] = {n: C.doc_sizes(e, skip) for n, e in evs.items()}
        r["wikitext_bpb"] = C.evaluate(model, wk, pad, a.eval_batch_tokens, skip=skip)["bits_per_byte"]
        if mm and (step == 0 or step == max(steps)):
            r["cap"] = C.cap_acc(model, mm, pad, a.eval_batch_tokens)
        r.update(meta, step=step, eval_s=round(time.time() - t, 1), **extra)
        C.jdump(f, r)
        print(json.dumps({k: r.get(k) for k in ("model", "ft_data", "step", "wikitext_bpb", "eval_s", "ft_s")} | {"cap": r["cap"]["mean"] if r.get("cap") else None} | {n: round(v["bits_per_byte"], 4) for n, v in r["by_set"].items()}), flush=True)

    record(0, {})
    if max(steps) > 0:
        if a.grad_checkpoint:
            model.gradient_checkpointing_enable()
        if prefix is None:
            C.finetune_eval(model, ft, pad, steps, a.lr, a.ft_batch_tokens, record, seed=a.seed, mode=a.ft_mode, schedule=a.ft_schedule)
        else:
            finetune_chat(model, ft, pad, steps, a.lr, a.ft_batch_tokens, record, a.seed, a.ft_schedule, skip)
    peaks = [round(torch.cuda.max_memory_allocated(i) / 2**30, 1) for i in range(torch.cuda.device_count() if a.spread else 1)]
    print(json.dumps({"peak_gpu_gb": max(peaks), "peak_gpu_gb_each": peaks, "total_s": round(time.time() - t0, 1)}), flush=True)


if __name__ == "__main__":
    main()
