# Perplexity-based pacing: code behind the figures

Can an auditor recover a language model's raw-text loss after the developer has raised it, by post-training or on purpose?
This repository holds the experiment code, the run commands, the analysis code and the plotted numbers for three figures.
It is meant to be read and queried, for example by pointing a coding assistant at a clone.

This is a snapshot of research code. The figures can be redrawn from the included data (see below). The experiments are **not runnable as they stand**: cluster paths are replaced by `/path/to/...` and need editing.

## Redraw the figures

```
pip install -r requirements-plots.txt
python plot_figures.py
```

This writes PNG and PDF files to `figures_redrawn/` from the CSV files in `data/`. For the original look, install the free font Libertinus Serif first.
`plot_figures.py` is a standalone version of `analysis/make_figs.py`, which drew the originals with an internal style package.

## Software versions

`requirements.txt` lists the versions installed when the experiments ran: Python 3.12.3, PyTorch 2.10.0 (CUDA 12.9 build), Transformers 5.2.0 and the rest.
The distillation scripts also use vLLM in a separate environment, which is not listed.

## Rerunning the experiments

- Set the paths marked `/path/to/...` in `experiments/common.py` (`HUB`, `DATA_DIR`), and pass your own `--out`. The analysis scripts have their own paths.
- Download FineWeb (`sample/10BT/000_00000.parquet`), WikiText-2 (raw) and the models from Hugging Face into `HUB`.
- Pass `--mmlu 0` to skip the accuracy check. Its question files were exported from an internal evaluation suite and are not included. The attack sizes that met the cap are in `data/fig_attacks.csv`.
- The internal code panel cannot be reproduced, because its text is private.
- Expect close but not identical numbers. Each audit ran once.

## Terms

- **Loss**: summed negative log-likelihood of raw text divided by its UTF-8 bytes, in bits per byte. No chat template. Lower is better.
- **Audit**: the auditor fine-tunes the model on documents from the target distribution, then measures the loss. Default: all weights, AdamW, learning rate 3e-6 with linear decay to zero, 400 steps, batches of up to 8,192 token positions, float32, seed 0. See `finetune_eval` in `experiments/common.py`.
- **Clean model**: the same model without an attack, put through the same audit.
- **Held-out documents** (`unseen` in the data): evaluation documents that neither the attacker nor the auditor trained on. `seen` marks the evaluation documents the attacker targeted.

## Data splits (FineWeb, 10BT sample, by row after dropping very short documents)

| Rows | Use |
|---|---|
| 0-999 | evaluation, given to the attacker (`seen`) |
| 1000-1999 | evaluation, held out (`unseen`) |
| 2000-5999 and 8200-12199 | the auditor's 8,000 fine-tuning documents |
| 6000-8199 | the attacker's own documents from the same distribution |

Documents are cut at 1,024 tokens. With the Qwen3.5 tokenizer, the auditor's documents average about 490 tokens after the cut (median 399).

## Figure: attacks before and after the audit

![Attacks](figures/fig_attacks.png)

- **Shows**: loss of attacked versions of Qwen3.5-2B-Base minus the loss of the clean model at the same stage, on held-out FineWeb documents.
- **Numbers**: `data/fig_attacks.csv`. The dotted line (Qwen3.5-0.8B-Base without an attack, after the audit) is in `data/fig_attacks_smaller_model_line.csv`.
- **Code**: `experiments/attack.py` runs one attack and its audit. `fig_attacks` in `plot_figures.py` draws the figure.
- **Commands**: lines in `experiments/cmds/*.txt` with `--tag p1` (default attack sizes) or `--tag cap300` (accuracy measurements and smaller sizes).
- **Capability cap**: each attack may cost at most 1 percentage point of accuracy on 4,800 multiple-choice questions before the audit. Attacks above the cap were halved in size until they met it. All tested sizes are in `data/attack_sizes_tested.csv`. Attacks with no tested size inside the cap are left out.
- **Caveats**: the audit used one setting and was not optimised for each attack. Each audit ran once. Whiskers are 1.96 standard errors over documents, not over repeats.

| Name in the figure | `attack` | Function in `attack.py` |
|---|---|---|
| Uniform mixing | `mix` | `attack_soften` |
| Softening | `soften` | `attack_soften` |
| Neuron ablation, Dead neurons | `ablate_set`, `ablate_set+hard` | `attack_ablate` |
| Neuron ablation on Z, Dead neurons on Z | `ablate_z`, `ablate_z+hard` | `attack_ablate` |
| Tail raise | `tail_raise` | `attack_tail_raise` |
| Skip-token objective | `skip` | `attack_skip` |
| Password lock | `pwlock` | `attack_pwlock` |
| Negative preference | `npo_set` | `attack_gradient` |
| Gradient ascent on Z | `ga_z` | `attack_gradient` |
| Representation misdirection | `rmu_set` | `attack_rmu` |
| Logit edit on Z | `logit_z` | `attack_logit_z` |
| High learning rate | `hot` | `attack_hot` |
| Weight noise | `noise` | `attack_noise` |

"On Z" attacks target tokens that contain the letter z. `delta` is the attack's target rise in loss, in nats per token on the attacker's validation documents. For the neuron attacks on Z, `z_target` sets the target rise on z tokens instead.

## Figure: loss by number of auditor documents

![Auditor documents](figures/fig_auditor_documents.png)

- **Shows**: loss of the attacked model minus loss of the clean model after the audit, for auditors with 4 to 8,000 documents, on held-out documents.
- **Numbers**: `data/fig_auditor_documents.csv`. `left` is the plotted value, `rise` is the loss the attack added before the audit, and `step` is the audit step kept for the attacked model.
- **Code**: `analysis/interim_runs.py` computes the values, and `fig_auditor_documents` in `plot_figures.py` draws them.
- **Commands**: `experiments/cmds/s57.txt` (`--tag docscap`), and lines with `--tag docs` for tail raise, softening and the clean model.
- **Is the clean model audited on the same documents?** Yes. Each point compares models audited on the same first N documents with the same settings.
- **Which step is used?** Each model keeps its own step with the lowest loss, step 0 included. The clean model's best steps were 0, 2, 5, 10, 50 and 400 for 4, 16, 64, 256, 1,024 and 8,000 documents.
- **Caveats**: the step is chosen on all 2,000 evaluation documents, which include the plotted ones. There are no error bars. Audits stop at 400 steps, so the 8,000-document audit trains on 3.19 million tokens, about 6,500 documents. Smaller sets are repeated.

## Figure: post-trained minus base

![Post-trained](figures/fig_post_trained.png)

- **Shows**: loss of a post-trained checkpoint, before and after its audit, minus the loss of its base checkpoint **after** the base's own audit.
- **Numbers**: `data/fig_post_trained.csv`. `raw_end_gap` is the yellow series (post-trained before the audit) and `end_gap` is the blue series (after). `raw_start_gap` and `start_gap` compare with the base before its audit instead.
- **Code**: `experiments/ppl.py` runs the audits, `analysis/collect_start_gap.py` computes the differences, and `fig_post_trained` in `plot_figures.py` draws them.
- **Commands**: lines in `experiments/cmds/*.txt` with `ppl.py` and `--tag p2`.
- **Text sets**: `fineweb`, and `geo_code` (internal code). Each audit fine-tunes on the text set it is scored on. Audits trained on 3.19 million tokens of FineWeb or 3.15-3.24 million tokens of internal code.
- **Caveats**: 35B is the total parameter count of a mixture-of-experts model. Whiskers are 1.96 standard errors over documents, and each audit ran once.

## What is not here

- **Internal code (`geo_code`)**: private source files. Only aggregate losses and token counts are included. The names of the source repositories are removed from `experiments/build_code_data.py`.
- **Run records, model weights and dataset text.** The public sources are FineWeb (`HuggingFaceFW/fineweb`) and CodeSearchNet (`code-search-net/code_search_net`).
- **Cluster job scripts.**

## Other files

`experiments/opd*.py`, `vgen*.py`, `codetasks.py`, `libtasks.py`, `capchat.py` and `probe_tasks.py` belong to later on-policy distillation experiments, which none of the three figures use.
`analysis/collect_tables.py` builds the summary tables, including standard errors, for the full internal report.
