"""Dump a truncated OlmoReasoningEval (the post-training suite in internal-eval-suite, Olmo 3 paper Table 1) as chat messages.

Four of its benchmarks, the ones graded in process by pure-Python graders on open datasets: MMLU and PopQA (group knowledge_qa),
BBH and AGIEval English (group reasoning). N questions per sub-task, rendered by the suite's own code (same datasets, few-shot
exemplars and request text). Each row keeps the suite's grader name and its grading payload. Completion happens in capchat.py,
grading with the suite's own graders.
  python export_olmo_reasoning.py <N per sub-task> <N for PopQA> <out.json>
"""
import collections, json, sys
from internal_eval_suite.envs._shared.olmes.dataset import META_PAYLOAD, build_dataset
from internal_eval_suite.envs._shared.olmes.task_build import plan_specs
from internal_eval_suite.envs.capabilities.olmo_reasoning_eval._benchmarks import ALL_SPECS
from internal_eval_suite.envs.capabilities.olmo_reasoning_eval._scorer import build_registry
from internal_eval_suite.envs.capabilities.olmo_reasoning_eval._suite import SUITE

n, n_popqa, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
KEEP = ("mmlu", "popqa", "bbh", "agi_eval_english")
registry = build_registry(alpaca_eval_annotator=None, alpaca_eval_judge=False)
rows, fails = [], []
for group in ("knowledge_qa", "reasoning"):
    specs = plan_specs(ALL_SPECS, suite=SUITE, groups=[group], benchmarks=None, code_exec=None, missing_role="defer", registry=registry)
    for spec in specs:
        if spec.benchmark not in KEEP:
            continue
        try:
            ds = build_dataset([spec], suite=SUITE, prompt_style="chat", samples_per_benchmark=n_popqa if spec.benchmark == "popqa" else n)
        except Exception as e:  # a dataset that cannot be fetched is reported, not hidden
            fails.append((spec.key, repr(e)[:300]))
            continue
        for s in ds:
            msgs = [dict(role=m.role, content=m.content) for m in s.input]
            assert all(isinstance(m["content"], str) for m in msgs) and msgs[-1]["role"] == "user", spec.key
            pay = s.metadata[META_PAYLOAD]
            json.dumps(pay)  # must be plain data
            rows.append(dict(id=str(s.id), group=group, benchmark=spec.benchmark, key=spec.key, messages=msgs, grader=spec.grader, payload=pay, target=str(s.target)))
json.dump(rows, open(out, "w"))
c = collections.Counter((r["group"], r["benchmark"]) for r in rows)
print(len(rows), "questions;", {k: v for k, v in sorted(c.items())})
print("sub-tasks:", len({r["key"] for r in rows}), "| graders:", sorted({r["grader"] for r in rows}))
print("FAILED:", fails)
