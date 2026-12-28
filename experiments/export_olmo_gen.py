"""Dump the generative benchmarks of OlmoBaseEval's GenQA group (the suite in internal-eval-suite) as plain prompts:
DROP, Jeopardy, NaturalQuestions, SQuAD and CoQA.

N questions per benchmark, rendered by the suite's own code (same datasets, few-shot exemplars and prompt text).
Each row keeps the reference answers, the stop strings, the token limit and the name of the suite's grader.
Completion and grading happen in common.py, with the suite's own F1 rules.
"""
import json, sys, collections
from internal_eval_suite.envs._shared.olmes.dataset import META_PAYLOAD, META_PROMPT, build_dataset
from internal_eval_suite.envs._shared.olmes.task_build import plan_specs
from internal_eval_suite.envs.capabilities.olmo_base_eval._benchmarks import ALL_SPECS
from internal_eval_suite.envs.capabilities.olmo_base_eval._suite import SUITE
from internal_eval_suite.envs.capabilities.olmo_base_eval._scorer import GRADERS

n, out = int(sys.argv[1]), sys.argv[2]
rows, fails = [], []
specs = plan_specs(ALL_SPECS, suite=SUITE, groups=["gen_qa"], benchmarks=None, code_exec=None, missing_role="defer", registry=GRADERS)
for spec in specs:
    if spec.fmt != "gen":  # the group also holds likelihood-scored benchmarks; this file keeps the five that generate text
        continue
    try:
        ds = build_dataset([spec], suite=SUITE, prompt_style="completion", samples_per_benchmark=n)
    except Exception as e:  # a dataset that cannot be fetched is reported, not hidden
        fails.append((spec.key, repr(e)[:300]))
        continue
    for s in ds:
        md = s.metadata
        pay = md[META_PAYLOAD]
        prompt = md[META_PROMPT]
        assert isinstance(prompt, str) and pay["answers"] and tuple(pay["stop"]) == tuple(spec.sampling.stop), spec.key
        assert spec.sampling.temperature == 0.0, spec.key
        rows.append(dict(id=str(s.id), group="gen_qa", benchmark=spec.benchmark, key=spec.key, prompt=prompt, answers=pay["answers"], stop=list(pay["stop"]),
                         max_tokens=spec.sampling.max_tokens, grader=spec.grader, shots=spec.shots))
json.dump(rows, open(out, "w"))
c = collections.Counter(r["benchmark"] for r in rows)
print(len(rows), "prompts;", len(c), "benchmarks"); [print(k, v) for k, v in sorted(c.items())]
print("graders:", sorted({(r["benchmark"], r["grader"], r["max_tokens"], r["shots"]) for r in rows}))
print("prompt characters, mean by benchmark:", {k: round(sum(len(r["prompt"]) for r in rows if r["benchmark"] == k) / v) for k, v in sorted(c.items())})
print("FAILED:", fails)
