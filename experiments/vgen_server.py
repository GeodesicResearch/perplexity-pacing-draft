"""vLLM child process of vgen.py. Runs in an environment that has vLLM; the trainer keeps its own environment.

Reads pickled requests from one pipe and answers on another (stdout stays a log). The student's weights arrive through one
flat bfloat16 buffer on the GPU, shared by CUDA IPC: the trainer fills it, this process copies it into the engine."""
import os, pickle, struct, sys, time, traceback


def fix_qwen_config():
    """vLLM 0.17 hands transformers 5.2 a list where that release needs a set, so that every Qwen3.5 config fails to load
    (transformers 5.3 accepts both)."""
    from transformers.modeling_rope_utils import RotaryEmbeddingConfigMixin as R

    was = R.convert_rope_params_to_dict

    def convert(self, ignore_keys_at_rope_validation=None, **kw):
        keys = ignore_keys_at_rope_validation
        return was(self, ignore_keys_at_rope_validation=None if keys is None else set(keys), **kw)

    R.convert_rope_params_to_dict = convert


def main(rfd, wfd):
    r, w = os.fdopen(rfd, "rb"), os.fdopen(wfd, "wb")

    def recv():
        head = r.read(8)
        return pickle.loads(r.read(struct.unpack("<Q", head)[0])) if len(head) == 8 else None

    def send(obj):
        b = pickle.dumps(obj)
        w.write(struct.pack("<Q", len(b)) + b)
        w.flush()

    try:
        import torch
        fix_qwen_config()
        from vllm import LLM, SamplingParams

        llm = LLM(**recv())
        flat, layout = None, None

        def load(model):
            names = {n for n, _ in model.named_parameters()}
            nested = any(n.startswith("language_model.") for n in names)

            def weights():
                for name, off, shape in layout:
                    if nested and name.startswith("model.") and not name.startswith(("model.language_model.", "model.visual.")):
                        name = "model.language_model." + name[len("model.") :]  # a text-only student in a multimodal engine
                    n = 1
                    for s in shape:
                        n *= s
                    yield name, flat[off : off + n].view(shape)

            with torch.no_grad():
                got = model.load_weights(weights())
            torch.cuda.synchronize()
            missing = {n for n in names if not n.startswith(("visual.", "vision_tower.", "multi_modal_projector."))} - set(got)
            return sorted(missing)

        send({"ok": True})
        while (q := recv()) is not None:
            t = time.time()
            if q["op"] == "share":
                fn, args = pickle.loads(q["handle"])
                flat, layout = fn(*args), q["layout"]
                send({"ok": True, "sum": flat[:: q["stride"]].double().sum().item()})
            elif q["op"] == "sync":
                missing = llm.apply_model(load)[0]
                assert not missing, f"weights not updated: {missing[:5]} ({len(missing)})"
                llm.reset_prefix_cache()
                send({"ok": True, "s": time.time() - t})
            elif q["op"] == "generate":
                params = [SamplingParams(**kw) for kw in q["params"]] if isinstance(q["params"], list) else SamplingParams(**q["params"])
                outs = llm.generate([{"prompt_token_ids": p} for p in q["prompts"]], params, use_tqdm=False)
                res = [(list(o.outputs[0].token_ids), o.outputs[0].finish_reason) for o in outs]
                lps = [[d[t_].logprob for d, t_ in zip(o.outputs[0].logprobs, o.outputs[0].token_ids)] if o.outputs[0].logprobs else None for o in outs]
                send({"ok": True, "out": res, "logprobs": lps, "s": time.time() - t})
    except BaseException:
        send({"ok": False, "error": traceback.format_exc()[-4000:]})
        raise


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
