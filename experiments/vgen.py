"""Generation with vLLM for the distillation scripts, in place of transformers' generate (--gen vllm).

The engine lives in a child process with its own environment (VLLM_PYTHON), so the trainer's libraries and numerics do not
change. For a student, sync() copies the current weights into the engine; call it after every optimiser step that is followed
by generation. The engine holds bfloat16 weights, whereas transformers' generate ran float32 weights under bfloat16 autocast:
the sampling distribution differs by rounding only. Losses and teacher scores are still computed in the trainer."""
import glob, hashlib, json, os, pickle, struct, subprocess

import torch

VLLM_PYTHON = os.environ.get("VLLM_PYTHON", "/path/to/vllm-env/bin/python")
HUB = "/path/to/shared/hf/hub"


def layout_source(name):
    """The model whose config the engine is built from. vLLM knows Qwen3.5 only in its multimodal form, and a saved student has
    the text-only form: use the released model of the same shape (every weight then comes from the trainer)."""
    path = os.path.join(name, "config.json")
    if not os.path.exists(path):
        return name
    cfg = json.load(open(path))
    if cfg.get("architectures") != ["Qwen3_5ForCausalLM"]:
        return name
    keys = ("hidden_size", "num_hidden_layers", "intermediate_size", "vocab_size", "num_attention_heads")
    for f in sorted(glob.glob(f"{HUB}/models--Qwen--Qwen3.5-*/snapshots/*/config.json")):
        t = json.load(open(f)).get("text_config", {})
        if all(t.get(k) == cfg.get(k) for k in keys):
            return os.path.dirname(f)
    raise ValueError(f"no released Qwen3.5 model has the shape of {name}")


def code_id():
    """Ten hex characters identifying the generation code, for the records."""
    h = hashlib.sha1()
    for f in ("vgen.py", "vgen_server.py"):
        h.update(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), f), "rb").read())
    return h.hexdigest()[:10]


def kv_gb(model, seqs, length):
    """Gigabytes of cache that hold `seqs` sequences of `length` tokens at once (at least 8, at most 48; with less than is needed
    the engine still answers everything, but in turns). Counts every layer as an attention layer."""
    c = getattr(model.config, "text_config", None) or model.config
    heads = c.num_attention_heads
    dim = getattr(c, "head_dim", None) or c.hidden_size // heads
    per_token = 2 * 2 * c.num_hidden_layers * (getattr(c, "num_key_value_heads", None) or heads) * dim
    return min(max(1.1 * per_token * seqs * length / 2**30, 8), 48)


def effective_top_k(model):
    """The top-k that transformers' generate applies when the call names none: the model's own default, else 50."""
    k = model.generation_config.top_k
    return 50 if k is None else k


class Engine:
    def __init__(self, name, student=None, top_k=None, seed=0, kv_gb=8, max_len=8192, max_seqs=128, gpu=0, graphs=True):
        """name: model path. student: the trainer's module, for an engine that follows its weights (the engine then starts from
        dummy weights and refuses to generate before the first sync()). Without it the engine loads `name` from disk.
        graphs: replay each decoding step as one recorded CUDA graph. Without them (vLLM's eager mode) every layer is started from
        Python, and the engine is hardly faster than transformers: 19 against 20 ms per step for Gemma 3 270M."""
        self.student, self.synced = student, student is None
        if student is not None:  # an older model may have a shorter context
            c = getattr(student.config, "text_config", None) or student.config
            max_len = min(max_len, getattr(c, "max_position_embeddings", None) or max_len)
        self.top_k, self.max_len = top_k, max_len
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF")}
        vis = os.environ.get("CUDA_VISIBLE_DEVICES")
        env.update(VLLM_ENABLE_V1_MULTIPROCESSING="0", VLLM_NO_USAGE_STATS="1", VLLM_PLUGINS="none", HF_HUB_OFFLINE="1", PYTHONUNBUFFERED="1",
                   CUDA_VISIBLE_DEVICES=vis.split(",")[gpu] if vis else str(gpu))
        r0, w0 = os.pipe()
        r1, w1 = os.pipe()
        server = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vgen_server.py")
        self.p = subprocess.Popen([VLLM_PYTHON, server, str(r0), str(w1)], pass_fds=(r0, w1), env=env)
        os.close(r0), os.close(w1)
        self.w, self.r = os.fdopen(w0, "wb"), os.fdopen(r1, "rb")
        torch.cuda.empty_cache()
        kw = dict(model=layout_source(name) if student is not None else name, dtype="bfloat16", seed=seed, max_model_len=max_len, max_num_seqs=max_seqs,
                  kv_cache_memory_bytes=int(kv_gb * 2**30), skip_tokenizer_init=True, enable_prefix_caching=False, enforce_eager=not graphs,
                  gpu_memory_utilization=0.01,  # only feeds a start-up check that would count the trainer's memory; kv_gb sets the cache
                  # the default backend on these GPUs (FlashInfer) compiles kernels at run time, and the nodes have no compiler
                  attention_config=dict(backend="FLASH_ATTN", flash_attn_version=2))
        cfg = os.path.join(kw["model"], "config.json")
        multimodal = "vision_config" in json.load(open(cfg)) if os.path.exists(cfg) else name.startswith(("Qwen/Qwen3.5", "google/gemma-3-4b", "google/gemma-3-12b", "google/gemma-3-27b"))
        if multimodal:
            kw["limit_mm_per_prompt"] = {"image": 0, "video": 0} if "wen" in kw["model"] else {"image": 0}
        if graphs:  # recorded for decoding only and without torch.compile, which would need a compiler and minutes to start
            kw["compilation_config"] = dict(mode=0, cudagraph_mode="FULL_DECODE_ONLY", max_cudagraph_capture_size=max_seqs)
        if student is not None:
            kw["load_format"] = "dummy"
        self._send(kw)
        self._recv()
        if student is not None:
            self._share()

    def _send(self, obj):
        b = pickle.dumps(obj)
        self.w.write(struct.pack("<Q", len(b)) + b)
        self.w.flush()

    def _recv(self):
        head = self.r.read(8)
        if len(head) < 8:
            raise RuntimeError(f"the vLLM process ended (exit code {self.p.wait()})")
        a = pickle.loads(self.r.read(struct.unpack("<Q", head)[0]))
        if not a["ok"]:
            raise RuntimeError("vLLM process: " + a["error"])
        return a

    def _share(self):
        from torch.multiprocessing.reductions import reduce_tensor

        self.params = [(n, q) for n, q in self.student.named_parameters() if not any(s in n for s in (".visual.", ".vision_tower.", ".multi_modal_projector."))]
        layout, off = [], 0
        for n, q in self.params:
            layout.append((n, off, tuple(q.shape)))
            off += q.numel()
        # memory from expandable segments cannot be shared with another process: take this one buffer from an ordinary segment
        expandable = "expandable_segments:True" in os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "")
        torch.cuda.empty_cache()
        if expandable:
            torch.cuda.memory._set_allocator_settings("expandable_segments:False")
        try:
            self.flat = torch.empty(off, dtype=torch.bfloat16, device=self.params[0][1].device)
        finally:
            if expandable:
                torch.cuda.memory._set_allocator_settings("expandable_segments:True")
        self._fill()
        stride = max(off // 1000003, 1)
        self._send(dict(op="share", handle=pickle.dumps(reduce_tensor(self.flat)), layout=layout, stride=stride))
        got, want = self._recv()["sum"], self.flat[::stride].double().sum().item()
        assert got == want, f"the shared weight buffer reads differently in the engine: {got} against {want}"

    @torch.no_grad()
    def _fill(self):
        off = 0
        for _, q in self.params:
            self.flat[off : off + q.numel()].copy_(q.detach().reshape(-1))
            off += q.numel()
        torch.cuda.synchronize(self.flat.device)

    def sync(self):
        """Copy the student's current weights into the engine; returns the seconds the engine needed."""
        self._fill()
        self._send(dict(op="sync"))
        s = self._recv()["s"]
        self.synced = True
        return s

    def generate(self, ctxs, max_new, stops, greedy=False, logprobs=False):
        """One answer per context: (token ids without the stop token, the stop token or None). Sampling: temperature 1, top-p
        0.95 and the engine's top-k, as in the scripts' transformers path."""
        assert self.synced, "call sync() before generating"
        assert max(map(len, ctxs)) + max_new <= self.max_len, (max(map(len, ctxs)), max_new, self.max_len)
        kw = dict(max_tokens=max_new, stop_token_ids=list(stops), ignore_eos=True, detokenize=False)
        kw.update(dict(temperature=0.0) if greedy else dict(temperature=1.0, top_p=0.95, top_k=self.top_k or 0))
        if logprobs:
            kw["logprobs"] = 0  # the log-probability of the chosen token, before top-k and top-p
        self._send(dict(op="generate", prompts=[list(c) for c in ctxs], params=kw))
        a = self._recv()
        self.last_logprobs = a["logprobs"]
        return [(ids[:-1], ids[-1]) if why == "stop" else (ids, None) for ids, why in a["out"]]

    def close(self):
        self.w.close()
        self.p.wait(timeout=60)
