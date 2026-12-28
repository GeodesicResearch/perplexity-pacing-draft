"""Zero-shot raw-text loss of several models on Wikipedia in candidate languages (to choose the OPD language)."""
import json, sys, torch, gc
import common as C
out, langs, models = sys.argv[1], sys.argv[2].split(","), sys.argv[3:]
f = open(out, "a")
for m in models:
    tok, model, pad = C.load_model(m)
    for l in langs:
        ev = C.encode(tok, C.dataset(f"wiki_{l}")[0][:300], 1024)
        r = C.evaluate(model, ev, pad)
        r.update(model=m, lang=l)
        C.jdump(f, r); print(m, l, round(r["bits_per_byte"], 4), flush=True)
    del model; gc.collect(); torch.cuda.empty_cache()
