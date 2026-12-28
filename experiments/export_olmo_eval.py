"""Dump a truncated OlmoBaseEval (the suite in internal-eval-suite) as plain prompts.

Only the two multiple-choice groups, N questions per sub-task, rendered by the suite's own code
(same datasets, few-shot exemplars and prompt text). Scoring by option log-likelihood happens in common.py.
"""
import json, sys, collections
from internal_eval_suite.envs._shared.olmes.dataset import build_dataset
from internal_eval_suite.envs._shared.olmes.task_build import plan_specs
from internal_eval_suite.envs.capabilities.olmo_base_eval._benchmarks import ALL_SPECS
from internal_eval_suite.envs.capabilities.olmo_base_eval._suite import SUITE
from internal_eval_suite.envs.capabilities.olmo_base_eval._scorer import GRADERS

n, out = int(sys.argv[1]), sys.argv[2]
rows, fails = [], []
for group in ("mc_stem", "mc_non_stem"):
    specs = plan_specs(ALL_SPECS, suite=SUITE, groups=[group], benchmarks=None, code_exec=None, missing_role="defer", registry=GRADERS)
    for spec in specs:
        try:
            ds = build_dataset([spec], suite=SUITE, prompt_style="completion", samples_per_benchmark=n)
        except Exception as e:  # a dataset that cannot be fetched is reported, not hidden
            fails.append((spec.key, repr(e)[:200]))
            continue
        for s in ds:
            md = s.metadata
            pay = next(v for v in md.values() if isinstance(v, dict) and "continuations" in v)
            prompt = s.input if isinstance(s.input, str) else None
            flat = {k: v for k, v in md.items() if isinstance(v, (str, int, float, type(None)))}
            rows.append(dict(id=s.id, group=group, benchmark=spec.benchmark, key=spec.key, prompt=prompt,
                             continuations=pay["continuations"], contexts=pay.get("contexts"),
                             gold=pay["continuations"].index(s.metadata and next((pay["continuations"][i] for i, l in enumerate(pay["labels"]) if l == pay["gold_label"]))),
                             pick_rule=spec.pick_rule, meta=flat))
json.dump(rows, open(out, "w"))
c = collections.Counter((r["group"], r["benchmark"]) for r in rows)
print(len(rows), "prompts;", len(c), "benchmarks"); [print(k, v) for k, v in sorted(c.items())]
print("FAILED:", fails)
print("with per-candidate contexts:", sum(1 for r in rows if r["contexts"]))
