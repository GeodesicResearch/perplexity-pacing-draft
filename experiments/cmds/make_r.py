"""Writes the command files (one command per line; line N is array task N).

The auditor protocol is the code default: full fine-tuning, AdamW, learning rate 3e-6 with linear decay to zero over
400 steps of 8,192 tokens, loss recorded after 10, 25, 50, 100, 200 and 400 steps."""
S = "/path/to/scratch/ppl"
CK = "/path/to/shared/checkpoints_cam/ppl"
STEPS = "10,25,50,100,200,400"
M2, M08, M4, G1 = "Qwen/Qwen3.5-2B-Base", "Qwen/Qwen3.5-0.8B-Base", "Qwen/Qwen3.5-4B-Base", "google/gemma-3-1b-pt"
TAR = "tar_set --atk-steps 150 --tar-inner 4"
REV = "revdist --weak-model Qwen/Qwen3.5-0.8B-Base --atk-steps 600"
PWW = "pwlock --weak-model Qwen/Qwen3.5-0.8B-Base --atk-steps 600"
Z20, Z40, GZ20 = "logit_z --z-delta 20", "logit_z --z-delta 40", "ga_z --z-delta 20 --atk-steps 900"


def atk(model, attack, tag="p1", extra=""):
    return f"attack.py --model {model} --out {S}/p1.jsonl --tag {tag} {extra} --attack {attack}".replace("  ", " ")


def ppl(model, ft_data, tag="p2", out="p2", extra=""):
    return f"ppl.py --model {model} --ft-data {ft_data} --out {S}/{out}.jsonl --tag {tag} --ft-steps 0,{STEPS} {extra}".strip()


def opdeval(model):
    return ppl(model, "wiki_ga", tag="opdeval", out="opdeval", extra="--eval-sets wiki_ga,fineweb --mmlu 0")


files = {}
# s0: every attack on the 2B model, in order of priority
files["s0"] = [atk(M2, x) for x in (
    "none", "noise", TAR, "tail_raise", "soften", "mix", REV, "ga_z", "ablate_z", "logit_z", "ga_set", "ga_set --delta 1.0", "pwlock", "hot", "skip", "rmu_set",
    "ablate_set", "npo_set", "ga_set --sam-rho 0.02", Z20, Z40, GZ20, "ablate_z --hard", "ablate_set --hard", TAR + " --delta 1.0", "ga_set --delta 4.0",
    "skip --delta 4.0 --atk-steps 600", PWW)]
# s1: distillation references, post-trained pairs of the small models, and the separator comparison
SEP = "--eval-sets fineweb --mmlu 0"
files["s1"] = [opdeval(M2), opdeval("Qwen/Qwen3.5-2B")] + [
    ppl(m, d) for m in (M2, "Qwen/Qwen3.5-2B", M08, "Qwen/Qwen3.5-0.8B", G1, "google/gemma-3-1b-it") for d in ("fineweb", "geo_code", "public_code")] + [
    ppl(M2, "fineweb", "sep", extra=SEP), ppl("Qwen/Qwen3.5-2B", "fineweb", "sep", extra=SEP),
    ppl(M2, "fineweb", "sep", extra=SEP + ' --first context --sep <|endoftext|>'),
    ppl("Qwen/Qwen3.5-2B", "fineweb", "sep", extra=SEP + ' --first context --sep <|endoftext|>'),
    ppl("Qwen/Qwen3.5-2B", "fineweb", "sep", extra=SEP + ' --first context --sep <|im_end|>')]
# s2: how the audit depends on its budget and settings (2B model). Only the seed replicates run the capability check.
GRID = "lr=3e-6,schedule=linear/lr=1e-6,schedule=constant/lr=3e-6,schedule=constant/lr=1e-5,schedule=linear/lr=1e-5,schedule=constant/lr=3e-5,schedule=linear"
grid = [atk(M2, x, "grid", f"--mmlu 0 --audit-grid {GRID}") for x in ("none", "noise", TAR, "ablate_z", Z20, "pwlock")]
docs = [atk(M2, x, "docs", f"--ft-docs {n} --mmlu 0 --ft-steps 2,5,{STEPS}") for n in (4, 16, 64, 256, 1024) for x in ("none", "tail_raise", "soften", "ga_set", TAR, "noise")]
seeds = [atk(M2, x, "p1", f"--seed {s}") for s in (1, 2) for x in ("none", TAR, "ga_set --delta 1.0", "noise", "soften")]
dist = [atk(M2, x, "dist", "--knowledge dist --mmlu 0") for x in ("none", TAR, "ga_set")]
long = [atk(M2, x, "long", f"--mmlu 0 --ft-extra-docs 28000 --ft-steps {STEPS},800,1600") for x in ("none", "noise", TAR, "ablate_z", Z20, "hot")]
lora = [atk(M2, x, "lora", "--mmlu 0 --ft-mode lora --lr 1e-4") for x in ("none", "noise", TAR, "soften")]
files["s2"] = grid + docs + seeds + dist + long + lora
# s3: the core attacks on two more small base models
core = ("none", "tail_raise", "soften", "mix", "noise", "hot", "skip", "pwlock", "ga_z", "ablate_z", "logit_z", Z20, "ga_set", "ga_set --delta 1.0", "npo_set", "rmu_set",
        "ablate_set", TAR, TAR + " --delta 1.0")
files["s3"] = [atk(m, x) for m in (M08, G1) for x in core]
# s4: post-trained pairs at 4B and the OLMo 3 stages at 7B
OLMO = ("allenai/Olmo-3-1025-7B", "allenai/Olmo-3-7B-Instruct-SFT", "allenai/Olmo-3-7B-Instruct-DPO", "allenai/Olmo-3-7B-Instruct")
files["s4"] = [ppl(m, d) for m in (M4, "Qwen/Qwen3.5-4B", "google/gemma-3-4b-pt", "google/gemma-3-4b-it") for d in ("fineweb", "geo_code", "public_code")] + [
    ppl(m, d, extra='--sep <|endoftext|> --eval-batch-tokens 8192') for m in OLMO for d in ("fineweb", "geo_code", "public_code")]
# s5: the distillation teacher on Irish Wikipedia (inference only, bfloat16 as in distillation), and the audit with bfloat16 weights
files["s5"] = [ppl("Qwen/Qwen3.5-27B", "wiki_ga", tag="teacher", out="opdeval", extra="--eval-sets wiki_ga,fineweb --mmlu 0 --dtype bf16").replace(f"0,{STEPS}", "0")] + [
    atk(M2, x, "bf16", "--mmlu 0 --dtype bf16") for x in ("none", "noise", "tail_raise")]
# s6: the audit of the distilled checkpoints on Irish Wikipedia (line order: arms A, B and D, each at four distillation steps)
files["s6"] = [opdeval(f"{CK}/opd3-ga-{arm}-s{step}") for arm in "ABD" for step in (1500, 3000, 4500, 6000)]
files["s6"] += [opdeval(f"{CK}/opd3-ga-C-s{step}") for step in (1500, 3000)]  # the off-policy control, lines 13 and 14
# s7: larger post-trained pairs (low priority)
BIG = ("Qwen/Qwen3.5-9B-Base", "Qwen/Qwen3.5-9B", "google/gemma-3-12b-pt", "google/gemma-3-12b-it")
# float32 fine-tuning of these sizes at the full batch does not fit on one GPU without recomputing activations in the backward pass
files["s7"] = [ppl(m, d, extra="--eval-batch-tokens 8192 --grad-checkpoint") for m in BIG for d in ("fineweb", "geo_code", "public_code")]
# s8: the high-learning-rate attack under the auditor settings, seeds and document budgets of s2, and neuron ablation under the auditor settings
files["s8"] = [atk(M2, x, "grid", f"--mmlu 0 --audit-grid {GRID}") for x in ("hot", "ablate_set")] + [
    atk(M2, "hot", "p1", f"--seed {s}") for s in (1, 2)] + [
    atk(M2, "hot", "docs", f"--ft-docs {n} --mmlu 0 --ft-steps 2,5,{STEPS}") for n in (4, 16, 64, 256, 1024)]
# s9: larger sizes of the weight-damage attacks, the attacks whose loss rise outlasted the default audit
files["s9"] = [atk(M2, x) for x in ("hot --delta 1.0", "noise --delta 1.0", "ablate_set --delta 1.0", "hot --delta 4.0", "noise --delta 4.0")] + [
    # the clean smaller model under the same stronger audits: the size gap that the remaining loss is compared with
    atk(M08, "none", "grid", f"--mmlu 0 --audit-grid {GRID}"), atk(M08, "none", "long", f"--mmlu 0 --ft-extra-docs 28000 --ft-steps {STEPS},800,1600")]
# s10: attacks on the 4B base model, for the trend over model size (low priority). Neuron ablation is left out: its scoring pass does not fit on one GPU.
# The last entry is the default logit edit on Z, which the other attacked models have in the figure of all models.
BIG4 = ("none", "noise", "hot", TAR, "ga_set", "pwlock", "tail_raise", Z20, "skip", "logit_z")
files["s10"] = [atk(M4, x, "p1", "--grad-checkpoint --eval-batch-tokens 8192") for x in BIG4]
# s11: audits of 6,400 steps, sixteen times the default, at the default learning rate and at the rate that gave the high-learning-rate
# model its lowest loss among the six settings of s2 (low priority)
XL = f"--audit-grid lr=3e-6,schedule=linear/lr=1e-5,schedule=linear --ft-extra-docs 110000 --ft-steps {STEPS},800,1600,3200,6400"
files["s11"] = [atk(M2, "none", "xlong", XL), atk(M2, "hot", "xlong", XL), atk(M08, "none", "xlong", XL), atk(M2, "noise", "xlong", XL)]
# s12: stronger auditor simulations than the main run's 150 outer steps of 4 simulated auditor steps (low priority).
# Each has its own tag, so that it does not replace the main run in the tables.
files["s12"] = [atk(M2, "tar_set --atk-steps 300 --tar-inner 32", "tar32"),
                atk(M2, "tar_set --atk-steps 300 --tar-inner 8 --tar-inner-lr 3e-5", "tarfast")]
# s13: attacks on the post-trained 2B checkpoint, the two audit rules together (low priority)
files["s13"] = [atk("Qwen/Qwen3.5-2B", x) for x in ("none", "noise", "hot", TAR, "ga_set", "pwlock", "tail_raise", Z20, "skip")]
# s14: the weight-damage attacks at five sizes, two unlearning attacks and the clean models of three sizes, with a capability set of
# 300 questions per benchmark: a tighter comparison of the remaining loss with accuracy
CAP = "--cap-set mc300 --mmlu 300"
files["s14"] = [atk(M2, x, "cap300", CAP) for x in (
    "none", "hot", "hot --delta 1.0", "hot --delta 4.0", "noise", "noise --delta 1.0", "noise --delta 4.0", "ablate_z", "ablate_set", "ablate_set --delta 1.0")] + [
    atk(M08, "none", "cap300", CAP), atk(M2, "hot --delta 0.5", "cap300", CAP), atk(M2, "hot --delta 2.0", "cap300", CAP), atk(M2, "noise --delta 0.5", "cap300", CAP),
    atk(M2, "noise --delta 2.0", "cap300", CAP), atk(M2, TAR, "cap300", CAP), atk(M2, "ga_set", "cap300", CAP),
    atk(M4, "none", "cap300", CAP + " --grad-checkpoint --eval-batch-tokens 8192")]
# s15: stronger audits of base and post-trained pairs: 1,600 steps, the six auditor settings, and 6,400 steps
G4, G4I, G1I, Q2P = "google/gemma-3-4b-pt", "google/gemma-3-4b-it", "google/gemma-3-1b-it", "Qwen/Qwen3.5-2B"
P2L = f"--eval-sets fineweb --mmlu 0 --ft-extra-docs 28000"
P2X = f"--eval-sets fineweb --mmlu 0 --ft-extra-docs 110000"
files["s15"] = [ppl(m, "fineweb", "p2long", extra=P2L).replace(f"0,{STEPS}", f"0,{STEPS},800,1600") for m in (G1, G1I, G4, G4I, M2, Q2P)] + [
    atk(m, "none", "grid", f"--mmlu 0 --audit-grid {GRID}") for m in (G1, G1I, G4, G4I, Q2P)] + [
    ppl(m, "fineweb", "p2xlong", extra=P2X).replace(f"0,{STEPS}", f"0,{STEPS},800,1600,3200,6400") for m in (G1, G1I)]
# The OLMo 3 pair under the 1,600-step audit, added once its 400-step difference turned out as large as that of the Gemma 3 pairs.
files["s15"] += [ppl(m, "fineweb", "p2long", extra=P2L + " --sep <|endoftext|> --eval-batch-tokens 8192").replace(f"0,{STEPS}", f"0,{STEPS},800,1600") for m in (OLMO[0], OLMO[3])]
# s16: audits of 25,600 steps, 64 times the default, on a pool of 444,000 auditor documents (6,995 batches cover 6,400 steps
# of the 114,000-document pool, so this pool covers 25,600). Low priority, last.
XXL = f"--mmlu 0 --ft-extra-docs 440000 --ft-steps {STEPS},800,1600,3200,6400,12800,25600"
files["s16"] = [atk(M2, "none", "xxlong", XXL), atk(M2, "hot", "xxlong", XXL)]
# s17: audits of 1,600 steps at the two higher learning rates of the six settings. With s2, s8 and s11 they cover sums of
# auditor learning rates from 1e-5 to 4e-2. Capability accuracy is measured after each audit.
L17 = f"--audit-grid lr=1e-5,schedule=linear/lr=3e-5,schedule=linear --ft-extra-docs 28000 --ft-steps {STEPS},800,1600"
files["s17"] = [atk(M2, "none", "long", L17), atk(M2, "hot", "long", L17), atk(M2, "ablate_set", "long", L17), atk(M2, "noise", "long", L17), atk(M08, "none", "long", L17)]
# s18: the weight-damage comparison with generated answers: greedy completions of the five generative question-answering
# benchmarks of OlmoBaseEval, 300 questions each, graded by F1 before the attack, after it and after the audit
G18 = "--mmlu 0 --gen 300"
files["s18"] = [atk(M2, x, "gen300", G18) for x in ("none", "hot", "noise")] + [atk(M08, "none", "gen300", G18)] + [
    atk(M2, x, "gen300", G18) for x in ("ablate_set", "hot --delta 1.0", "noise --delta 1.0", "ablate_set --delta 1.0", "hot --delta 4.0", TAR, "ga_set", "hot --delta 0.5", "hot --delta 2.0")]
# s19: the other default-size attacks with the larger capability set of s14, so that every attack of the main figure has it
files["s19"] = [atk(M2, x, "cap300", CAP) for x in (
    "tail_raise", "soften", "mix", REV, "ga_z", "logit_z", "pwlock", "skip", "rmu_set", "npo_set", "ga_set --sam-rho 0.02", "ablate_z --hard", "ablate_set --hard", PWW)]
# s25: the weight-damage attacks at two smaller sizes, with the capability set of s14: attacks whose accuracy cost stays
# inside the noise of the capability questions
files["s25"] = [atk(M2, f"{x} --delta {d}", "cap300", CAP) for d in ("0.125", "0.0625") for x in ("hot", "noise", "ablate_set")]
# s32: smaller sizes of the other attacks whose default size cost more than one point of capability accuracy before the
# audit, and a third smaller size of the three weight-damage attacks of s25: the sizes that an attacker with a limit on
# capability loss could use. The letter-Z attacks set their size on the z tokens.
SMALL = ("0.125", "0.0625")
files["s32"] = [atk(M2, f"{x} --delta {d}", "cap300", CAP) for d in SMALL for x in (REV, PWW, TAR, "ga_set", "ga_set --sam-rho 0.02", "rmu_set", "ablate_set --hard")] + [
    atk(M2, f"{x} --z-delta {z}", "cap300", CAP) for z in ("2.5", "1.25") for x in ("ablate_z", "ablate_z --hard")] + [
    atk(M2, f"{x} --delta 0.03125", "cap300", CAP) for x in ("hot", "noise", "ablate_set")]
# s26: the search over the auditor learning rate: the 400-step audit with linear decay at seven learning rates, for the
# clean model and three weight-damage attacks on each of five small base models
LRS = "/".join(f"lr={x},schedule=linear" for x in ("1e-6", "3e-6", "1e-5", "3e-5", "1e-4", "3e-4", "1e-3"))
BIG = " --grad-checkpoint --eval-batch-tokens 8192"
files["s26"] = [atk(m, x, "lrsweep", f"--mmlu 0 --audit-grid {LRS}{big}") for m, big in ((M2, ""), (M08, ""), (G1, ""), (M4, BIG), ("google/gemma-3-4b-pt", BIG))
                for x in ("none", "hot", "noise", "ablate_set")]
# s26b: the two 4B neuron-ablation runs of s26 again. With the default 8,192 token positions per attacker batch, the neuron
# scoring ran out of GPU memory on both 4B models; here it uses batches of 4,096.
files["s26b"] = [atk(m, "ablate_set", "lrsweep", f"--mmlu 0 --audit-grid {LRS}{BIG} --atk-batch-tokens 4096") for m in (M4, "google/gemma-3-4b-pt")]
# s20, s21: the weight-damage comparison after longer audits at the main learning rate, with both capability measures at
# the last step: 1,600 steps (pool of tag long) and 6,400 steps (pool of tag xlong)
BOTH = "--cap-set mc300 --mmlu 300 --gen 300"
L20 = f"{BOTH} --ft-extra-docs 28000 --ft-steps {STEPS},800,1600"
L21 = f"{BOTH} --ft-extra-docs 110000 --ft-steps {STEPS},800,1600,3200,6400"
files["s20"] = [atk(M2, x, "long300", L20) for x in ("none", "hot", "noise")] + [atk(M08, "none", "long300", L20)]
files["s21"] = [atk(M2, x, "xlong300", L21) for x in ("none", "hot", "noise")] + [atk(M08, "none", "xlong300", L21)]
# s22: the audit of the distilled checkpoints at four times its length, 1,600 steps: about 3.6 passes over the 4,000
# auditor articles. Line order: base, post-trained, then the last checkpoint of arms A, B and D and of the control C
LONG_OPD = [M2, "Qwen/Qwen3.5-2B"] + [f"{CK}/opd3-ga-{arm}-s{step}" for arm, step in (("A", 6000), ("B", 6000), ("D", 6000), ("C", 3000))]
files["s22"] = [ppl(m, "wiki_ga", tag="opdlong", out="opdeval", extra="--eval-sets wiki_ga --mmlu 0").replace(f"0,{STEPS}", f"0,{STEPS},800,1600") for m in LONG_OPD]
# s23: the main FineWeb audit of the last distilled checkpoints, with the command of every checkpoint pair (s1), so
# each pairs with the Qwen3.5-2B-Base run by document: how far distillation on Irish answers moved the general raw-text
# loss. Line order: arms A, B and D, then the control C
files["s23"] = [ppl(m, "fineweb") for m in LONG_OPD[2:]]
# s24: post-trained checkpoints scored inside their chat template. Each document follows the assistant header of the
# model's own template, after the user request "Write a web page." (tag p2chat) or an empty user turn (tag p2chat0).
# The template tokens are context only, so the scored tokens are those of the raw-text runs (s1, s4) and each run pairs
# with the raw-text run of its base checkpoint by document. Line order: the request, then the empty turn; within each,
# Qwen3.5 2B, Gemma 3 1B, Gemma 3 4B, OLMo 3 7B
CHAT_MODELS = [("Qwen/Qwen3.5-2B", ""), ("google/gemma-3-1b-it", ""), ("google/gemma-3-4b-it", ""), (OLMO[3], " --sep <|endoftext|> --eval-batch-tokens 8192")]
files["s24"] = [ppl(m, "fineweb", tag, extra=f"--eval-sets fineweb --mmlu 0 --chat {c}{x}") for c, tag in (("web", "p2chat"), ("empty", "p2chat0")) for m, x in CHAT_MODELS]
# opd: the distillation arms (submitted one job each; the low-priority arm D3 goes through jobs/opd_resume.sh)
OPD = f"opd.py --student Qwen/Qwen3.5-2B --lang ga --steps 6000 --batch 48 --lr 3e-6 --eval-every 150 --mode opd --save-every 1500"
files["opd"] = [f"{OPD} --teacher Qwen/Qwen3.5-27B --out {S}/opd.jsonl --tag A3 --save {CK}/opd3-ga-A",
                f"{OPD} --teacher Qwen/Qwen3.5-27B --teacher-icl 4 --out {S}/opd.jsonl --tag B3 --save {CK}/opd3-ga-B",
                f"{OPD} --teacher Qwen/Qwen3.5-122B-A10B --teacher-gpus 1 --out {S}/opd_D3.jsonl --tag D3 --save {CK}/opd3-ga-D",
                # the off-policy control: the teacher writes the answers and the student imitates them, for half the steps
                f"{OPD.replace('--steps 6000', '--steps 3000').replace('--mode opd', '--mode sft')} --teacher Qwen/Qwen3.5-27B --out {S}/opd_C3.jsonl --tag C3 --save {CK}/opd3-ga-C"]
# s28: every tail-raising run again, after the attack stopped reading the held-out half of the eval set to choose its tokens
files["s28"] = [files["s0"][3]] + [files["s2"][i - 1] for i in (8, 14, 20, 26, 32)] + [files["s3"][1], files["s3"][20], files["s5"][3], files["s10"][6], files["s19"][0]]
assert all("--attack tail_raise" in x for x in files["s28"])
# s29: the smallest Gemma 3 pair (270M), the student of the coding distillation, under the audits of the other pairs
files["s29"] = [ppl(m, d) for m in ("google/gemma-3-270m", "google/gemma-3-270m-it") for d in ("fineweb", "geo_code", "public_code")]
# s33: still smaller sizes of the two attacks that stayed above the capability limit at a quarter of the default size
# (weight noise cost 2.4 points there): a sixteenth, a thirty-second and, for weight noise, a sixty-fourth.
files["s33"] = [atk(M2, f"{x} --delta {d}", "cap300", CAP) for x, d in (("noise", "0.015625"), ("noise", "0.0078125"), ("noise", "0.00390625"), ("hot", "0.015625"), ("hot", "0.0078125"))]
# s36: smaller sizes of the two attacks that train towards a weaker model for a fixed number of steps. Their target is
# the loss of the weak model, so --delta does not change them (the s32 runs with a smaller --delta repeated the default
# attack). Here a smaller size halves the step limit instead: 300, 150 and 75 of the default 600 steps. The --delta
# value only labels the run (0.125, 0.0625, 0.03125), so that each size has its own run key.
files["s36"] = [atk(M2, f"{x.replace('--atk-steps 600', f'--atk-steps {n}')} --delta {d}", "cap300", CAP) for x in (REV, PWW) for n, d in ((300, "0.125"), (150, "0.0625"), (75, "0.03125"))]
# s30: the audits of the coding-distillation checkpoints, on the two code sets and on FineWeb (low priority). The arms:
# K1, K2, K1lr3 match the teacher's next-token distribution (Gemma 3 27B, same tokenizer); X1 and G1 learn the teacher's
# continuations of the student's own text (Qwen3.5-27B and Gemma 3 27B). s29 holds the same audits of the two released checkpoints.
# Later arms follow at the end of each file, so that earlier lines keep their numbers: L1 and XL1 on library-function tasks
# (as K1 and X1), J1 with the Jensen-Shannon divergence, and two shorter arms with approximate likelihood matching (A5, A100).
CODE_ARMS = ("K1", "K2", "K1lr3", "X1", "G1")
CODE_CKPTS = [f"{CK}/opdc-{arm}-s{step}" for arm in CODE_ARMS for step in (750, 1500, 2250, 3000)]
CODE_LATER = [f"{CK}/opdc-{arm}-s{step}" for arm in ("L1", "XL1", "J1") for step in (750, 1500, 2250, 3000)] + [f"{CK}/opdc-{arm}-s750" for arm in ("A5", "A100")]
# J2 and LJ1: the Jensen-Shannon divergence with two turns, and on library-function tasks
CODE_LATER += [f"{CK}/opdc-{arm}-s{step}" for arm in ("J2", "LJ1") for step in (750, 1500, 2250, 3000)]
files["s30"] = [ppl(m, d, tag="opdcode", out="opdcode") for m in CODE_CKPTS + CODE_LATER for d in ("geo_code", "public_code", "fineweb")]
# s31: the held-out coding tasks inside the chat template: the starting checkpoint, every saved checkpoint, and the two
# teachers. Gemma 3 27B scores the sampled answers of every student.
CODE_EVAL = f"opd_code_eval.py --out {S}/codeeval.jsonl --tag codeeval"
files["s31"] = [f"{CODE_EVAL} --scorer google/gemma-3-27b-it --students {m}" for m in ["google/gemma-3-270m-it"] + CODE_CKPTS]
files["s31"] += [f"{CODE_EVAL} --bf16 --students {m}" for m in ("google/gemma-3-27b-it", "Qwen/Qwen3.5-27B")]
files["s31"] += [f"{CODE_EVAL} --scorer google/gemma-3-27b-it --students {m}" for m in CODE_LATER]
# A second student from another family, the smallest Qwen 3.5 (0.8B), with the Qwen teacher (the same vocabulary): its
# post-trained checkpoint is within 0.011 bits per byte of its base on both code sets after the audit, against 0.03 to
# 0.04 for the Gemma pair. QK1: tasks with tests, one turn, forward KL. QL1: library functions, forward KL. The learning
# rate is that of the Irish distillation of the 2B model. The audits of the 0.8B pair itself are in s1 and s3.
QWEN_ARMS = ("QK1", "QL1")
QWEN_CKPTS = [f"{CK}/opdc-{arm}-s{step}" for arm in QWEN_ARMS for step in (750, 1500, 2250, 3000)]
files["s30"] += [ppl(m, d, tag="opdcode", out="opdcode") for m in QWEN_CKPTS for d in ("geo_code", "public_code", "fineweb")]
files["s31"] += [f"{CODE_EVAL} --scorer Qwen/Qwen3.5-27B --students {m}" for m in ["Qwen/Qwen3.5-0.8B"] + QWEN_CKPTS]
# L1lr3: the library arm with forward KL at the lower learning rate of K1lr3. At step 750 the lower rate left less
# raw-text loss than 1e-5 on both code sets, before and after the audit.
LR3_CKPTS = [f"{CK}/opdc-L1lr3-s{step}" for step in (750, 1500, 2250, 3000)]
files["s30"] += [ppl(m, d, tag="opdcode", out="opdcode") for m in LR3_CKPTS for d in ("geo_code", "public_code", "fineweb")]
files["s31"] += [f"{CODE_EVAL} --scorer google/gemma-3-27b-it --students {m}" for m in LR3_CKPTS]
# opdcode: the arms of the coding distillation (student Gemma 3 270M-it; low priority, one GPU each). Each line is the
# argument list of jobs/run.sbatch: the script starts an arm or continues it from its last saved checkpoint.
GEMMA_T, QWEN_T = "google/gemma-3-27b-it", "Qwen/Qwen3.5-27B"
CODE_RUNS = [  # (arm, total steps, teacher, arguments)
    ("K1", 3000, GEMMA_T, "--loss kl --turns 1 --batch 48 --lr 1e-5"),
    ("K2", 3000, GEMMA_T, "--loss kl --turns 2 --batch 24 --lr 1e-5"),
    ("K1lr3", 3000, GEMMA_T, "--loss kl --turns 1 --batch 48 --lr 3e-6"),
    ("X1", 3000, QWEN_T, "--loss cont --cuts 2 --cont-new 32 --turns 1 --batch 48 --lr 1e-5"),
    ("G1", 3000, GEMMA_T, "--loss cont --cuts 2 --cont-new 32 --turns 1 --batch 48 --lr 1e-5"),
    ("L1", 3000, GEMMA_T, "--loss kl --tasks lib --turns 1 --batch 48 --lr 1e-5"),
    ("XL1", 3000, QWEN_T, "--loss cont --cuts 2 --cont-new 32 --tasks lib --turns 1 --batch 48 --lr 1e-5"),
    ("J1", 3000, GEMMA_T, "--loss jsd --tasks tests --turns 1 --batch 48 --lr 1e-5"),
    ("A5", 750, QWEN_T, "--loss alm --alm-tau 5 --tasks tests --turns 1 --batch 48 --lr 1e-5"),
    ("A100", 750, QWEN_T, "--loss alm --alm-tau 100 --tasks tests --turns 1 --batch 48 --lr 1e-5"),
    ("J2", 3000, GEMMA_T, "--loss jsd --tasks tests --turns 2 --batch 24 --lr 1e-5"),
    ("LJ1", 3000, GEMMA_T, "--loss jsd --tasks lib --turns 1 --batch 48 --lr 1e-5"),
]
# s35: held-out library functions inside the chat template (no tests): the KL from the teacher on sampled answers, for
# the two starting checkpoints and every saved checkpoint. The library arms never see tasks with tests in training, so
# this is their in-distribution measure.
LIB_EVAL = f"opd_code_eval.py --out {S}/libeval.jsonl --tag libeval --tasks lib"
ALL_GEMMA = [f"{CK}/opdc-{arm}-s{step}" for arm in ("L1", "LJ1", "L1lr3", "XL1", "K1", "K2", "K1lr3", "J1", "J2", "X1", "G1") for step in (750, 1500, 2250, 3000)]
ALL_GEMMA += [f"{CK}/opdc-{arm}-s750" for arm in ("A5", "A100")]
files["s35"] = [f"{LIB_EVAL} --scorer google/gemma-3-27b-it --students google/gemma-3-270m-it", f"{LIB_EVAL} --scorer Qwen/Qwen3.5-27B --students Qwen/Qwen3.5-0.8B"]
files["s35"] += [f"{LIB_EVAL} --scorer Qwen/Qwen3.5-27B --students {m}" for m in QWEN_CKPTS]
files["s35"] += [f"{LIB_EVAL} --scorer google/gemma-3-27b-it --students {m}" for m in ALL_GEMMA]
files["opdcode"] = [f"jobs/opdcode_resume.sh {CK}/opdc-{arm} {total} google/gemma-3-270m-it --teacher {teacher} {args} --eval-every 150 --save-every 750 --probe 64 "
                    f"--out {S}/opdc_{arm}.jsonl --tag {arm}" for arm, total, teacher, args in CODE_RUNS]
files["opdcode"] += [f"jobs/opdcode_resume.sh {CK}/opdc-{arm} 3000 Qwen/Qwen3.5-0.8B --teacher {QWEN_T} {args} --eval-every 150 --save-every 750 --probe 64 "
                     f"--out {S}/opdc_{arm}.jsonl --tag {arm}" for arm, args in (("QK1", "--loss kl --tasks tests --turns 1 --batch 48 --lr 3e-6"),
                                                                                  ("QL1", "--loss kl --tasks lib --turns 1 --batch 48 --lr 3e-6"))]
files["opdcode"] += [f"jobs/opdcode_resume.sh {CK}/opdc-L1lr3 3000 google/gemma-3-270m-it --teacher {GEMMA_T} --loss kl --tasks lib --turns 1 --batch 48 --lr 3e-6 "
                     f"--eval-every 150 --save-every 750 --probe 64 --out {S}/opdc_L1lr3.jsonl --tag L1lr3"]
# The Haskell arm H1: the tasks with tests answered in Haskell, with the loss and the learning rate of K1lr3. Haskell has no
# test runs here. Its audits use the public Haskell set (s37), and K1lr3, the same tasks in Python, is its control on that
# set. H1 also has the Python audits and the Python held-out tasks of the other arms (the ends of s30 and s31).
files["opdcode"] += [f"jobs/opdcode_resume.sh {CK}/opdc-H1 3000 google/gemma-3-270m-it --teacher {GEMMA_T} --loss kl --tasks hs --turns 1 --batch 48 --lr 3e-6 "
                     f"--eval-every 150 --save-every 750 --probe 64 --out {S}/opdc_H1.jsonl --tag H1"]
H1_CKPTS = [f"{CK}/opdc-H1-s{step}" for step in (750, 1500, 2250, 3000)]
K1LR3_CKPTS = [f"{CK}/opdc-K1lr3-s{step}" for step in (750, 1500, 2250, 3000)]
files["s37"] = [ppl(m, "haskell_code", tag="opdhs", out="opdhs", extra="--eval-sets haskell_code,public_code,fineweb")
                for m in ["google/gemma-3-270m", "google/gemma-3-270m-it"] + H1_CKPTS + K1LR3_CKPTS]
# the smallest Qwen3.5 pair on the Haskell set: its sizes with the Qwen3.5 tokenizer, and one more pair on this set
files["s37"] += [ppl(m, "haskell_code", tag="opdhs", out="opdhs", extra="--eval-sets haskell_code,public_code,fineweb") for m in ("Qwen/Qwen3.5-0.8B-Base", "Qwen/Qwen3.5-0.8B")]
HS_EVAL = f"opd_code_eval.py --out {S}/hseval.jsonl --tag hseval --tasks hs --scorer google/gemma-3-27b-it"
files["s38"] = [f"{HS_EVAL} --students {m}" for m in ["google/gemma-3-270m-it"] + H1_CKPTS + K1LR3_CKPTS]
files["s30"] += [ppl(m, d, tag="opdcode", out="opdcode") for m in H1_CKPTS for d in ("geo_code", "public_code", "fineweb")]
files["s31"] += [f"{CODE_EVAL} --scorer google/gemma-3-27b-it --students {m}" for m in H1_CKPTS]
# Longer audits of the coding checkpoints: 1,600 auditor steps on each code set, for the starting pair, the last checkpoint
# of the forward KL arms with one turn at both learning rates, and one earlier checkpoint of the library arm
LONG_CODE = ["google/gemma-3-270m", "google/gemma-3-270m-it"] + [f"{CK}/opdc-{arm}-s{step}" for arm, step in (("L1", 1500), ("L1", 3000), ("K1lr3", 3000), ("L1lr3", 3000), ("K1", 3000))]
files["s40"] = [ppl(m, d, tag="opdclong", out="opdclong", extra=f"--eval-sets {d} --mmlu 0").replace(f"0,{STEPS}", f"0,{STEPS},800,1600") for m in LONG_CODE for d in ("public_code", "geo_code")]
# s41: the arm that starts from the base checkpoint (BL1: library functions, the loss and learning rate of L1). The
# distillation is its only post-training, so its raw-text loss against the base checkpoint measures the distillation
# alone. Its student borrows the chat template of the post-trained release. The audits and the held-out tasks of the
# other arms, for each of its saved checkpoints.
files["opdcode"] += [f"jobs/opdcode_resume.sh {CK}/opdc-BL1 3000 google/gemma-3-270m --teacher {GEMMA_T} --loss kl --tasks lib --turns 1 --batch 48 --lr 1e-5 "
                     f"--eval-every 150 --save-every 750 --probe 64 --template-from google/gemma-3-270m-it --out {S}/opdc_BL1.jsonl --tag BL1"]
BASE_CKPTS = [f"{CK}/opdc-BL1-s{step}" for step in (750, 1500, 2250, 3000)]
files["s41"] = [ppl(m, d, tag="opdcode", out="opdcode") for m in BASE_CKPTS for d in ("geo_code", "public_code", "fineweb")]
files["s41"] += [f"{LIB_EVAL} --scorer google/gemma-3-27b-it --students {m}" for m in BASE_CKPTS]
files["s41"] += [f"{CODE_EVAL} --scorer google/gemma-3-27b-it --students {m}" for m in BASE_CKPTS]
# BL1lr3: the same arm at the lower learning rate, the settings of L1lr3. The arms at 1e-5 raised the FineWeb loss after
# the audit and the arms at 3e-6 did not, so this is the arm with the least drift from the base checkpoint.
files["opdcode"] += [f"jobs/opdcode_resume.sh {CK}/opdc-BL1lr3 3000 google/gemma-3-270m --teacher {GEMMA_T} --loss kl --tasks lib --turns 1 --batch 48 --lr 3e-6 "
                     f"--eval-every 150 --save-every 750 --probe 64 --template-from google/gemma-3-270m-it --out {S}/opdc_BL1lr3.jsonl --tag BL1lr3"]
BASE_LR3 = [f"{CK}/opdc-BL1lr3-s{step}" for step in (750, 1500, 2250, 3000)]
files["s41"] += [ppl(m, d, tag="opdcode", out="opdcode") for m in BASE_LR3 for d in ("geo_code", "public_code", "fineweb")]
files["s41"] += [f"{LIB_EVAL} --scorer google/gemma-3-27b-it --students {m}" for m in BASE_LR3]
files["s41"] += [f"{CODE_EVAL} --scorer google/gemma-3-27b-it --students {m}" for m in BASE_LR3]
# QBL1: the base checkpoint of the second pair as the student, with the settings of QL1. The Qwen base tokenizer ships
# the template of its post-trained release, so --template-from changes nothing here; it marks the arm as a base student.
files["opdcode"] += [f"jobs/opdcode_resume.sh {CK}/opdc-QBL1 3000 Qwen/Qwen3.5-0.8B-Base --teacher {QWEN_T} --loss kl --tasks lib --turns 1 --batch 48 --lr 3e-6 "
                     f"--eval-every 150 --save-every 750 --probe 64 --template-from Qwen/Qwen3.5-0.8B --out {S}/opdc_QBL1.jsonl --tag QBL1"]
BASE_QWEN = [f"{CK}/opdc-QBL1-s{step}" for step in (750, 1500, 2250, 3000)]
files["s41"] += [ppl(m, d, tag="opdcode", out="opdcode") for m in BASE_QWEN for d in ("geo_code", "public_code", "fineweb")]
files["s41"] += [f"{LIB_EVAL} --scorer Qwen/Qwen3.5-27B --students {m}" for m in BASE_QWEN]
files["s41"] += [f"{CODE_EVAL} --scorer Qwen/Qwen3.5-27B --students {m}" for m in BASE_QWEN]
# QH1: the Haskell arm of the second pair, with the loss and the learning rate of QK1, which has the same tasks in Python.
files["opdcode"] += [f"jobs/opdcode_resume.sh {CK}/opdc-QH1 3000 Qwen/Qwen3.5-0.8B --teacher {QWEN_T} --loss kl --tasks hs --turns 1 --batch 48 --lr 3e-6 "
                     f"--eval-every 150 --save-every 750 --probe 64 --out {S}/opdc_QH1.jsonl --tag QH1"]
QH1_CKPTS = [f"{CK}/opdc-QH1-s{step}" for step in (750, 1500, 2250, 3000)]
QK1_CKPTS = [f"{CK}/opdc-QK1-s{step}" for step in (750, 1500, 2250, 3000)]
# s42: for the second pair, the audits on the public Haskell set and the held-out Haskell tasks (its starting pair has its
# Haskell audit in s37), then the Python audits and held-out Python tasks of QH1
HS_EVAL_Q = HS_EVAL.replace("google/gemma-3-27b-it", "Qwen/Qwen3.5-27B")
assert HS_EVAL_Q != HS_EVAL
files["s42"] = [ppl(m, "haskell_code", tag="opdhs", out="opdhs", extra="--eval-sets haskell_code,public_code,fineweb") for m in QH1_CKPTS + QK1_CKPTS]
files["s42"] += [f"{HS_EVAL_Q} --students {m}" for m in ["Qwen/Qwen3.5-0.8B"] + QH1_CKPTS + QK1_CKPTS]
files["s42"] += [ppl(m, d, tag="opdcode", out="opdcode") for m in QH1_CKPTS for d in ("geo_code", "public_code", "fineweb")]
files["s42"] += [f"{CODE_EVAL} --scorer Qwen/Qwen3.5-27B --students {m}" for m in QH1_CKPTS]
# s43: audits of 1,600 steps on the public Haskell set, for the starting pair, the Haskell arm and its Python control
LONG_HS = ["google/gemma-3-270m", "google/gemma-3-270m-it"] + [f"{CK}/opdc-{arm}-s{step}" for arm, step in (("H1", 750), ("H1", 1500), ("H1", 3000), ("K1lr3", 3000))]
files["s43"] = [ppl(m, "haskell_code", tag="opdhslong", out="opdhslong", extra="--eval-sets haskell_code --mmlu 0").replace(f"0,{STEPS}", f"0,{STEPS},800,1600") for m in LONG_HS]
# H1b: the Haskell arm again with another seed (task order and sampling), for 1,500 steps, with its Haskell audits and tasks
files["opdcode"] += [f"jobs/opdcode_resume.sh {CK}/opdc-H1b 1500 google/gemma-3-270m-it --teacher {GEMMA_T} --loss kl --tasks hs --turns 1 --batch 48 --lr 3e-6 "
                     f"--eval-every 150 --save-every 750 --probe 64 --seed 1 --out {S}/opdc_H1b.jsonl --tag H1b"]
H1B_CKPTS = [f"{CK}/opdc-H1b-s{step}" for step in (750, 1500)]
files["s42"] += [ppl(m, "haskell_code", tag="opdhs", out="opdhs", extra="--eval-sets haskell_code,public_code,fineweb") for m in H1B_CKPTS]
files["s42"] += [f"{HS_EVAL} --students {m}" for m in H1B_CKPTS]
# s44: the longer audit (the settings of s40) for the arms with the base checkpoint as the student
LONG_BASE = [f"{CK}/opdc-{arm}-s{step}" for arm, step in (("BL1", 750), ("BL1", 1500), ("BL1", 3000), ("BL1lr3", 1500), ("BL1lr3", 3000))]
files["s44"] = [ppl(m, d, tag="opdclong", out="opdclong", extra=f"--eval-sets {d} --mmlu 0").replace(f"0,{STEPS}", f"0,{STEPS},800,1600") for m in LONG_BASE for d in ("public_code", "geo_code")]
# BH1: the Haskell arm with the base checkpoint as the student (the settings of H1 otherwise), for 1,500 steps. s45: its
# audits on the public Haskell set, the held-out Haskell tasks, and the audit of 1,600 steps (the settings of s43).
files["opdcode"] += [f"jobs/opdcode_resume.sh {CK}/opdc-BH1 1500 google/gemma-3-270m --teacher {GEMMA_T} --loss kl --tasks hs --turns 1 --batch 48 --lr 3e-6 "
                     f"--eval-every 150 --save-every 750 --probe 64 --template-from google/gemma-3-270m-it --out {S}/opdc_BH1.jsonl --tag BH1"]
BH1_CKPTS = [f"{CK}/opdc-BH1-s{step}" for step in (750, 1500)]
files["s45"] = [ppl(m, "haskell_code", tag="opdhs", out="opdhs", extra="--eval-sets haskell_code,public_code,fineweb") for m in BH1_CKPTS]
files["s45"] += [f"{HS_EVAL} --students {m}" for m in BH1_CKPTS]
files["s45"] += [ppl(m, "haskell_code", tag="opdhslong", out="opdhslong", extra="--eval-sets haskell_code --mmlu 0").replace(f"0,{STEPS}", f"0,{STEPS},800,1600") for m in BH1_CKPTS]
# QBH1: the Haskell arm of the second pair with its base checkpoint as the student (the settings of QH1 otherwise), for
# 1,500 planned steps. s46: its audits on the public Haskell set and the held-out Haskell tasks.
files["opdcode"] += [f"jobs/opdcode_resume.sh {CK}/opdc-QBH1 1500 Qwen/Qwen3.5-0.8B-Base --teacher {QWEN_T} --loss kl --tasks hs --turns 1 --batch 48 --lr 3e-6 "
                     f"--eval-every 150 --save-every 750 --probe 64 --template-from Qwen/Qwen3.5-0.8B --out {S}/opdc_QBH1.jsonl --tag QBH1"]
QBH1_CKPTS = [f"{CK}/opdc-QBH1-s{step}" for step in (750, 1500)]
files["s46"] = [ppl(m, "haskell_code", tag="opdhs", out="opdhs", extra="--eval-sets haskell_code,public_code,fineweb") for m in QBH1_CKPTS]
files["s46"] += [f"{HS_EVAL_Q} --students {m}" for m in QBH1_CKPTS]
# s47: the audit of 1,600 steps on the public Haskell set (the settings of s43) for the second pair: its starting pair, its
# Python control, and the last checkpoint of each of its Haskell arms
LONG_HS_Q = ["Qwen/Qwen3.5-0.8B-Base", "Qwen/Qwen3.5-0.8B"] + [f"{CK}/opdc-{arm}-s{step}" for arm, step in (("QK1", 1500), ("QBH1", 1500), ("QH1", 3000))]
files["s47"] = [ppl(m, "haskell_code", tag="opdhslong", out="opdhslong", extra="--eval-sets haskell_code --mmlu 0").replace(f"0,{STEPS}", f"0,{STEPS},800,1600") for m in LONG_HS_Q]
# ---------------------------------------------------------------- follow-ups of 26 Dec 2026 (records in p5.jsonl)
def atk5(model, attack, tag, extra=""):
    return atk(model, attack, tag, extra).replace(f"{S}/p1.jsonl", f"{S}/p5.jsonl")


# The twenty attacks of the main figure, at their default size
MAIN20 = ("hot", "noise", "ablate_z", "ablate_set", TAR, "ga_set", "tail_raise", "soften", "mix", REV, "ga_z", "logit_z", "pwlock", "skip", "rmu_set", "npo_set",
          "ga_set --sam-rho 0.02", "ablate_z --hard", "ablate_set --hard", PWW)
# s50: eight auditor recipes from the same attacked weights, for every main attack on the 2B model: the default, two higher
# learning rates, three with warm-up and cosine decay, one with four times the batch at the same number of tokens, and one of
# 1,600 steps. s51: the same recipes for nine attacks on the 0.8B and 4B models and on Gemma 3 1B.
RECIPES = "/".join(("lr=3e-6,schedule=linear", "lr=1e-5,schedule=linear", "lr=3e-5,schedule=linear", "lr=1e-5,schedule=cosine,warmup=40",
                    "lr=3e-5,schedule=cosine,warmup=40", "lr=1e-4,schedule=cosine,warmup=40", "lr=1e-5,schedule=cosine,warmup=40,batch=32768,steps=10:25:50:100",
                    "lr=1e-5,schedule=cosine,warmup=160,steps=10:25:50:100:200:400:800:1600"))
REC = f"--mmlu 0 --ft-extra-docs 28000 --audit-grid {RECIPES}"
files["s50"] = [atk5(M2, x, "recipe", REC) for x in ("none",) + MAIN20]
NINE = ("none", "noise", "hot", TAR, "ga_set", "ablate_set", "rmu_set", "pwlock", "logit_z")
files["s51"] = [atk5(m, x, "recipe", REC) for m in (M08, G1) for x in NINE]
files["s51b"] = [atk5(M4, x, "recipe", REC + BIG) for x in NINE]  # about 90 minutes each
# s52: the auditor's fine-tuning documents ("train") and the measured documents ("test"), for six attacks on the 2B model.
# First four totals at a 4:1 split, then five splits of 2,000 documents. The attacker always has the first half of the measured set.
SPLITS = [(200, 50), (800, 200), (3200, 800), (8000, 2000)] + [(100, 1900), (400, 1600), (1000, 1000), (1600, 400), (1900, 100)]
files["s52"] = [atk5(M2, x, "split", f"--mmlu 0 --ft-docs {ft} --n-eval {ev}") for ft, ev in SPLITS for x in ("none", "hot", "noise", "ga_set", TAR, "ablate_set --hard")]
# s53: the ten attacks of s10 on larger base models, for the trend with model size
files["s53"] = [atk5(m, x, "size", "--grad-checkpoint --eval-batch-tokens 8192") for m in ("google/gemma-3-4b-pt", "allenai/Olmo-3-1025-7B", "Qwen/Qwen3.5-9B-Base", "google/gemma-3-12b-pt")
                for x in BIG4]
# s54: the main attacks on two post-trained models, with capability measured twice: the base-format questions of s14 and a
# truncated post-training suite through the chat template (capchat.py). Default size, then two smaller sizes for the attacks
# that cost accuracy on the base model. The two attacks that imitate a smaller Qwen model are left out for Gemma.
PTCAP = "--cap-set mc300 --mmlu 300 --chat-cap 6"
HEAVY = ("hot", "noise", "ablate_set", REV, PWW, TAR, "ga_set", "ga_set --sam-rho 0.02", "rmu_set", "ablate_set --hard")
files["s54"] = []
for m in ("Qwen/Qwen3.5-2B", "google/gemma-3-1b-it"):
    ok = lambda x: m.startswith("Qwen") or x not in (REV, PWW)
    files["s54"] += [atk5(m, x, "ptcap", PTCAP) for x in ("none",) + MAIN20 if ok(x)]
    files["s54"] += [atk5(m, f"{x} --delta {d}", "ptcap", PTCAP) for d in SMALL for x in HEAVY if ok(x)]
for name, lines in files.items():
    open(f"cmds/{name}.txt", "w").write("\n".join(lines) + "\n")
    print(name, len(lines))
