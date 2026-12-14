# Compute-limited LLM training for math & code (CS-433 Project 2, Option A)

**Team:** Evan Chazallon · Thomas Claux · Vadim Paccaud

We trained a small language model **from scratch** under the fixed compute budget of the project
(B = 3·10¹⁸ FLOPs for pretraining + SFT + RL) to solve grade-school math and basic Python problems.
Our final model scores **31.60** on the validation suite, against **8.87** for the course baseline,
using **96.27 %** of the budget.

The starter code is the course fork of [nanochat](https://github.com/karpathy/nanochat). We did not modify it
(models, optimizers, tokenizer, data pipeline, RL and evaluation are the course's); our work is the choice of
data and training stages, the scripts that run them, and the experiments that justify each choice. The original
course instructions are kept in [`HANDOUT.md`](HANDOUT.md): references to "README §…" in the course code point to
that file.

---

## Contents

1. [Results at a glance](#1-results-at-a-glance)
2. [The final recipe](#2-the-final-recipe)
3. [Repository layout](#3-repository-layout)
4. [Getting the code and the model](#4-getting-the-code-and-the-model)
5. [Reproducing our results](#5-reproducing-our-results)
6. [The experiments](#6-the-experiments)
7. [Compute budget](#7-compute-budget)
8. [Data](#8-data)
9. [Figures](#9-figures)
10. [Result files and logs](#10-result-files-and-logs)
11. [Notes and limitations](#11-notes-and-limitations)

---

## 1. Results at a glance

Validation suite (`data/val`), greedy decoding, scored by the course's `scripts/evaluate.py`. Accuracies in %;
the final score is ½ math + ½ code. ± is the standard error √(p(1−p)/n) (200 arithmetic, 147 gsm8k_easy,
200 python_math and 91 mbpp_easy problems).

| Model | arithmetic | gsm8k_easy | python_math | mbpp_easy | **Final score** |
|---|---:|---:|---:|---:|---:|
| Course baseline (FineWeb pretraining, 35 % of B) | | | | | 8.87 |
| Our pretraining (B1) + baseline SFT (C0) | 7.0 | 9.5 | 42.5 | 8.8 | 16.95 ± 1.37 |
| + MetaMathQA in the SFT (C2), step 100 | 10.5 | 20.4 | 52.0 | 3.3 | 21.55 ± 1.41 |
| **+ RL on math (D2): submitted model** | **40.0** | **34.0** | **48.0** | **4.4** | **31.60 ± 1.67** |

The submitted model is `rl:final_d2`, packaged in [`submission/`](submission/) (§4).

## 2. The final recipe

| Stage | Choice | Chosen by | Compute (% of B) |
|---|---|---|---:|
| Data | FineWeb (4 shards), FineMath (12), CodeParrot (10) for pretraining; GSM8K, MBPP, TinyGSM (21K), SmolTalk (46K), MetaMathQA for SFT. Config: [`configs/data/my_config.json`](configs/data/my_config.json) | §8 | 0 |
| Tokenizer | the fixed course tokenizer (BPE, 32,768 tokens) | fixed | 0 |
| Pretraining | d12 (12 layers, width 768, 6 heads, context 1024; 110.1M scaling / 286.3M total params), mixture **B1** = `fineweb:0.2, finemath:0.45, codeparrot:0.35`, **6966 steps × 512 × 1024 = 3.65B tokens** (33.2 tokens/param, the rest of the budget via `plan_budget --fill`) | lots A, B | 94.21 |
| SFT | mixture **C2** = `gsm8k:4, mbpp:8, tinygsm:1, smoltalk:1, metamathqa:0.2` (the baseline SFT + 20 % of MetaMathQA), checkpoint **step 100** of 106 | lot C, F7 | 1.35 |
| RL | the fixed course RL (`scripts/chat_rl.py`), **2·10⁷ math tokens, 0 code tokens** (variant **D2**), from SFT step 100; 430 RL steps | lot D | 0.71 |
| **Total** | | | **96.27** |

Every value is written in the experiment runner [`runs/experiment.sh`](runs/experiment.sh), which rebuilds this
model from scratch (§5.2).

## 3. Repository layout

Files we added are marked **(ours)**; everything else is the unmodified course starter code.

```
├── README.md                     this file (ours)
├── HANDOUT.md                    the course's original README: full documentation of the starter code
├── project_description_BuildYourOwnLLM.pdf
├── requirements.txt              pip-installable dependencies, exported from uv.lock (ours)
├── pyproject.toml, uv.lock       the environment (uv)
│
├── submission/                   THE SUBMITTED MODEL (ours, made by scripts/make_submission.py)
│   ├── policy/                   checkpoint model_000430.pt (Git LFS, 793 MB), its compute ledger, the tokenizer
│   ├── data_card.json            data card (filled from configs/datacard.json)
│   ├── data_manifest.json        manifests and fingerprints of every data source in the model's lineage
│   ├── experiment.sh             copy of the experiment runner
│   └── submission.json
│
├── runs/
│   ├── experiment.sh             the experiment runner: rebuilds the submitted model from scratch (ours)
│   ├── run_proxy.sh              one local proxy run: d4 pretraining + eval_bpb (ours)
│   ├── lot_A.sh, lot_B.sh        the pretraining-mixture experiments, 5 + 2 proxy runs (ours)
│   ├── weekend.sh                the SFT variants C0–C3 with their evaluation (ours)
│   ├── kuma_pretraining.sh       SLURM job: data + final pretraining on 1 GPU (ours)
│   ├── kuma_sft.sh               SLURM job: SFT C0–C3 (runs weekend.sh) (ours)
│   ├── kuma_c4.sh                SLURM job: SFT C4 + evaluation of all C2/C4 checkpoints (ours)
│   ├── kuma_rl.sh                SLURM job: RL D1, D2, D3 from the chosen SFT checkpoint (ours)
│   ├── kuma_test_experiment.sh   SLURM job: small from-scratch test of experiment.sh (ours)
│   ├── baseline.sh, smoke_cpu.sh the course's baseline and smoke test
│
├── configs/
│   ├── data/my_config.json       our data config (sources and number of shards) (ours)
│   ├── datacard.json             our data card: how each source is used, notes (ours)
│   └── data/*.json, mixtures/, plans/   the course's examples
│
├── scripts/                      the course's pipeline (prepare_data, tok_train, base_train, chat_sft, chat_rl,
│   │                             evaluate, plan_budget, check_flops, make_submission, ...)
│   └── eval_bpb.py               loss of a pretrained model on 6 fixed texts, for the proxy runs (ours)
│
├── collect_results.py            gathers results/*.json into results/all_results.csv, with standard errors (ours)
├── make_fig_f1.py … make_fig_f8.py   one script per figure of the report (ours)
├── figures/                      the figures (PNG + PDF) (ours)
├── results/                      every score and loss we measured (ours, §10)
├── logs/                         the training and evaluation logs of the runs that matter (ours, §10)
│
├── nanochat/                     model, optimizer, tokenizer, data loader, RL, compute accounting (course)
├── tasks/, solvers/              SFT/RL tasks and the official solver used by the evaluation (course)
└── data/val/                     the validation suite (course)
```

## 4. Getting the code and the model

The model checkpoint is stored with **[Git LFS](https://git-lfs.com/)** (GitHub refuses files over 100 MB).
Install Git LFS **before** cloning, so the checkpoint is downloaded with the repository:

```bash
git lfs install
git clone https://github.com/EvanCHAZALLON/CS433-EPFL-BuildYourOwnLLM.git
cd CS433-EPFL-BuildYourOwnLLM
ls -lh submission/policy/model_000430.pt     # should be ~793 MB
```

If the file is only a few hundred bytes, the repository was cloned without Git LFS: run `git lfs pull`.
To clone **without** the model (code and results only): `GIT_LFS_SKIP_SMUDGE=1 git clone …`.

## 5. Reproducing our results

### 5.1 Environment

With [uv](https://docs.astral.sh/uv/) (as in the course):

```bash
uv sync --extra gpu --group dev      # GPU machine (CUDA); use --extra cpu on a laptop
source .venv/bin/activate
export NANOCHAT_BASE_DIR=/path/to/a/large/disk/nanochat     # data, tokenizer and checkpoints (~30 GB)
```

Without uv: `pip install -r requirements.txt` (Python ≥ 3.10; exported for the GPU build, with the plotting
dependencies). `--group dev` installs matplotlib, needed only for the figure scripts.

### 5.2 Evaluate the submitted model

Exactly what the graders run (score + compute budget):

```bash
python -m scripts.evaluate --submission submission
```

Expected: a final score of about 31.6 on the validation suite and `status: OK, within budget` (96.27 % of B).

### 5.3 Rebuild the model from scratch

```bash
bash runs/experiment.sh              # 1 GPU
NPROC=4 bash runs/experiment.sh      # same recipe and FLOPs on 4 GPUs (torchrun)
STOP_AFTER_DATA=1 bash runs/experiment.sh    # only data, RL problems and tokenizer
```

It runs, in order: `prepare_data` (our data config) → `prepare_data --rl` → `tok_train` (fixed) → `base_train`
(B1, 6966 steps) → `chat_sft` (C2, checkpoints every 50 steps) → `chat_rl` from SFT step 100 (2·10⁷ math tokens)
→ `evaluate` → `make_submission --model rl:final_d2`. On one NVIDIA L40S this took ~1 h of data preparation,
6 h 46 min of pretraining (406 min), a few minutes of SFT and under 30 min of RL (D2, evaluation included); `plan_budget` estimates ~4.7 h of
training on one A100-80GB.

**Small end-to-end test.** We checked that the runner works from an empty data folder, with a tiny model:

```bash
NANOCHAT_BASE_DIR=/tmp/nanochat_test DEPTH=4 ITERS=20 RL_MATH=1e5 RL_CODE=1e5 OUT=submission_test \
    bash runs/experiment.sh
```

It ran end to end (data → tokenizer → pretraining → SFT → RL → evaluation → packaging): see
[`logs/test_exp_5309166.log`](logs/test_exp_5309166.log).

### 5.4 What we actually ran, and where

**Local proxy runs (lots A and B)** ran on a MacBook (Apple Silicon, MPS):

```bash
bash runs/lot_A.sh      # A0–A4: 5 pretraining mixtures
bash runs/lot_B.sh      # B1, B2: 2 refinements around the best mixture of lot A
python collect_results.py
```

Each call of `runs/run_proxy.sh <run> <mixture>` pretrains a d4 model (context 1024, 64 sequences per step,
1526 steps = 100M tokens) and measures it with `scripts/eval_bpb.py`.

**GPU runs** ran on the EPFL SCITAS cluster **Kuma**, with the course's account (`-A cs-433`) and QOS
(`-q academic`), which run on the **L40S** partition (48 GB). Every job used **1 GPU**, so that the SFT reloads
the optimizer state of the pretraining (same number of GPUs). In order:

| # | Job script | What it does | Job | Wall time |
|---|---|---|---|---|
| 1 | `sbatch runs/kuma_pretraining.sh` | data + tokenizer, then the final pretraining (B1) | 5280661 | 7 h 59 |
| 2 | `sbatch runs/kuma_sft.sh` | SFT C0, C1, C2, C3, each evaluated | 5284801 | 36 min |
| 3 | `sbatch runs/kuma_c4.sh` | SFT C4, evaluated; every checkpoint of C2 and C4 evaluated (F7) | 5285283 | 17 min |
| 4 | `sbatch --export=ALL,BEST_SFT=final_c2,SFT_STEP=100 runs/kuma_rl.sh` | RL D1, D2, D3 from C2 step 100, each evaluated | 5287235 | 4 h 36 |
| 5 | `sbatch runs/kuma_test_experiment.sh` | small from-scratch test of `experiment.sh` | 5309166 | – |

Then, on the login node: `python -m scripts.make_submission --model rl:final_d2 --runner runs/experiment.sh
--out submission --data-card configs/datacard.json`, and `python -m scripts.evaluate --submission submission`
on a GPU node. The job scripts expect the repository in `~/CS433-EPFL-BuildYourOwnLLM` and the data in
`/scratch/$USER/nanochat`; adapt `-p`, `-q`, `-A` and the paths to another cluster.

## 6. The experiments

We changed **one thing at a time** relative to a reference, and kept a change only if it beat the reference by
more than **1.5 points** of final score; otherwise we kept the simpler option.

### 6.1 Pretraining mixture (lots A and B, local proxies)

**Protocol.** A full SFT and evaluation per mixture would cost as much as the pretraining itself, and a small
model scores ~0 on the test suite. We therefore compared pretraining mixtures on **d4 proxy models** (100M tokens
each) by their **loss (bits per byte) on 6 fixed held-out texts**: the validation splits of FineWeb, FineMath and
CodeParrot, and the reference solutions of GSM8K, TinyGSM and MBPP (loss on the answer only). The solution texts
are the closest to the test problems. Lower is better.

| Run | Mixture (fineweb / finemath / codeparrot) | FineWeb | FineMath | CodeParrot | GSM8K sol. | TinyGSM sol. | MBPP sol. |
|---|---|---:|---:|---:|---:|---:|---:|
| A0 | 1.0 / 0 / 0 | **1.328** | 1.774 | 2.089 | 1.806 | 1.673 | 3.338 |
| A1 | 0.7 / 0.3 / 0 | 1.353 | 1.193 | 1.820 | 1.588 | 1.268 | 2.071 |
| A2 | 0.7 / 0 / 0.3 | 1.346 | 1.599 | 0.997 | 1.848 | 1.114 | 1.761 |
| A3 | 0.5 / 0.3 / 0.2 | 1.369 | 1.178 | 1.030 | 1.567 | 0.984 | 1.559 |
| A4 | 0.3 / 0.4 / 0.3 | 1.403 | 1.134 | 0.946 | 1.554 | 0.898 | 1.434 |
| **B1** | **0.2 / 0.45 / 0.35** | 1.430 | **1.113** | **0.907** | **1.488** | **0.865** | **1.380** |
| B2 | 0.3 / 0.5 / 0.2 | 1.405 | **1.113** | 1.004 | 1.497 | 0.926 | 1.495 |

Math data lowers the loss on math and GSM8K solutions, code data on code, TinyGSM and MBPP solutions, and the two
are complementary. **B1** has the lowest loss on all five math and code texts (tied with B2 on FineMath), for a small increase on
FineWeb (+8 % vs A0). Figure [F1](figures/F1.png).

### 6.2 SFT mixture (lot C, on the final pretrained model)

Each variant starts from the final pretrained model and makes one change to the baseline SFT mixture (C0).

| Run | SFT mixture | Steps | arithmetic | gsm8k_easy | python_math | mbpp_easy | Final |
|---|---|---:|---:|---:|---:|---:|---:|
| C0 | `gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1` (baseline) | 85 | 7.0 | 9.5 | 42.5 | 8.8 | 16.95 ± 1.37 |
| C1 | C0 with 100K TinyGSM problems (`tinygsm_big:0.5`) | 122 | 5.5 | 10.2 | 49.5 | 5.5 | 17.67 ± 1.30 |
| **C2** | **C0 + `metamathqa:0.2`** | 106 | 9.5 | 20.4 | 51.5 | 2.2 | **20.90 ± 1.37** |
| C3 | C0 + `magicoder:1` | 135 | 7.0 | 8.2 | 38.0 | 2.2 | 13.84 ± 1.19 |
| C4 | C1 + `metamathqa:0.2` | 143 | 9.0 | 18.4 | 47.0 | 6.6 | 20.24 ± 1.45 |

MetaMathQA doubles gsm8k_easy (C2); more TinyGSM helps python_math but not the final score significantly (C1);
Magicoder hurts (C3); combining C1 and C2 does not beat C2 (C4). We kept **C2**. Figure [F2](figures/F2.png).

**Checkpoints (F7).** Evaluating every 50 SFT steps, C2 is best at **step 100** (21.55), slightly above its last
step 106 (20.90). We kept step 100. Arithmetic is best early (21 % at step 50) while gsm8k_easy and python_math
keep improving. Figure [F7](figures/F7.png).

### 6.3 RL (lot D, from C2 step 100)

| Run | RL tokens (math / code) | arithmetic | gsm8k_easy | python_math | mbpp_easy | Final | Compute |
|---|---|---:|---:|---:|---:|---:|---:|
| start | – (C2, step 100) | 10.5 | 20.4 | 52.0 | 3.3 | 21.55 ± 1.41 | – |
| D1 | 1·10⁷ / 1·10⁷ | 34.5 | 30.6 | 44.5 | 4.4 | 28.50 ± 1.63 | 0.7 % |
| **D2** | **2·10⁷ / 0** | **40.0** | 34.0 | 48.0 | 4.4 | **31.60 ± 1.67** | **0.7 %** |
| D3 | 4·10⁷ / 4·10⁷ | 27.5 | **39.5** | 48.0 | **9.9** | 31.21 ± 1.74 | 2.8 % |

RL is the largest single gain (+10 points), mostly on arithmetic and gsm8k_easy. D2 and D3 are equivalent within
the noise; we kept **D2**, the cheaper and simpler one. Figure [F3](figures/F3.png); the whole path from the
baseline to the final model is in [F6](figures/F6.png).

## 7. Compute budget

Measured from the compute ledger of the submitted checkpoint (`submission/policy/meta_000430.json`), as reported
by `scripts/evaluate.py --submission`:

| Stage | What | FLOPs | % of B |
|---|---|---:|---:|
| Pretraining | d12, 6966 steps × 512 × 1024 tokens (3.65B tokens) | 2.826·10¹⁸ | 94.21 |
| SFT | C2, 100 steps × 512 × 1024 tokens | 4.057·10¹⁶ | 1.35 |
| RL | D2, 2·10⁷ math tokens | 2.133·10¹⁶ | 0.71 |
| **Total** | | **2.888·10¹⁸** | **96.27** |
| C_data (not in B) | no model-based data selection | 0 | – |

Status: `OK, within budget`. The exploratory runs (proxies, other SFT and RL variants) do not count, as the rules
allow. Planned cost of the same design: `python -m scripts.plan_budget --depth 12 --pretrain-tokens 3652190208
--sft-steps 100 --rl-math-tokens 2e7 --rl-code-tokens 0`.

## 8. Data

Every source comes from the course catalog and is built by the standard pipeline (`scripts/prepare_data.py`):
deduplication, decontamination against the validation suite, train/val split, manifest with a fingerprint. No
filtering or synthetic data of our own; C_data = 0. Sources in the lineage of the submitted model (from
`submission/data_manifest.json`):

| Stage | Source | Built | Train docs | Duplicates removed | Contaminated removed |
|---|---|---|---:|---:|---:|
| pretraining | FineWeb (sample-10BT) | 4 shards | 4,182,360 | 4,070 | 0 |
| pretraining | FineMath-4+ | 12 shards | 1,254,148 | 0 | 12 |
| pretraining | CodeParrot-clean | 10 shards | 470,278 | 4,750 | 0 |
| SFT | GSM8K train | all | 7,100 | 0 | 0 |
| SFT | MBPP (train, prompt, validation splits) | all | 446 | 0 | 5 |
| SFT | TinyGSM | 21,000 problems | 21,000 | 17,197 | 1 |
| SFT | SmolTalk | 46,000 conversations | 46,000 | 129 | 5 |
| SFT | MetaMathQA (GSM8K subset) | all | 233,209 | 6,291 | 0 |
| RL | GSM8K train (fixed RL problems) | fixed | 7,098 | 0 | 2 |

How and why each source is used: [`configs/datacard.json`](configs/datacard.json), packaged as
`submission/data_card.json`.

## 9. Figures

Each figure is made by the script of the same name, from `results/all_results.csv` (or a log), and written to
`figures/` as PNG and PDF. With the environment active (`uv sync --group dev` for matplotlib), from the
repository root:

| Figure | Content | Command |
|---|---|---|
| [F1](figures/F1.png) | loss on the 6 fixed texts for each pretraining mixture (lots A and B) | `python make_fig_f1.py --runs A0,A1,A2,A3,A4,B1,B2` |
| [F1_lotA](figures/F1_lotA.png) | the same, lot A only | `python make_fig_f1.py --out figures/F1_lotA.png` |
| [F2](figures/F2.png) | score per subtest of the SFT variants C0–C4 | `python make_fig_f2.py --runs final_c0,final_c1,final_c2,final_c3,final_c4` |
| [F3](figures/F3.png) | effect of RL per subtest (D1–D3 vs the starting SFT checkpoint) | `python make_fig_f3.py --ref final_c2_s100 --runs final_d1,final_d2,final_d3` |
| [F6](figures/F6.png) | cascade from the baseline to the final model | `python make_fig_f6.py --steps "C0:final_c0;C2 step 100:final_c2_s100;D2:final_d2"` |
| [F7](figures/F7.png) | score of the SFT checkpoints of C2 and C4, step by step | `python make_fig_f7.py` |
| [F8](figures/F8.png) | loss curves of the final pretraining | `python make_fig_f8.py --log logs/pretrain_5280661.log` |

Legend labels can be changed with `--labels` (F2, F3); `--out` changes the output file of every script.

## 10. Result files and logs

| Path | Content | Written by |
|---|---|---|
| `results/<run>_bpb.json` | losses on the 6 fixed texts (A0–A4, B1, B2) | `scripts/eval_bpb.py` |
| `results/<run>.json` | scores per subtest + compute budget (`final_c0`…`final_c4`, `final_d1`…`final_d3`) | `scripts/evaluate.py --output` |
| `results/<run>_outputs.jsonl` | every answer of the model, for error analysis | `scripts/evaluate.py --save-outputs` |
| `results/<tag>_s<step>.json` | scores of intermediate SFT checkpoints (F7) | `scripts/evaluate.py` |
| `results/all_results.csv` | everything above, one row per run, with standard errors | `collect_results.py` |
| `logs/<run>_train.log`, `logs/lot_*.log` | local proxy runs | `runs/run_proxy.sh` |
| `logs/pretrain_5280661.log` | final pretraining (F8) | `runs/kuma_pretraining.sh` |
| `logs/sft_5284801.log`, `logs/c4_5285283.log` | SFT runs and checkpoint evaluations | `runs/kuma_sft.sh`, `runs/kuma_c4.sh` |
| `logs/lot_d_5287235.log` | RL runs | `runs/kuma_rl.sh` |
| `logs/test_exp_5309166.log` | from-scratch test of the runner | `runs/kuma_test_experiment.sh` |

## 11. Notes and limitations

- **Proxy models.** The pretraining mixture was chosen on d4 models trained on 100M tokens and ranked by loss, not
  by score. We did not verify that the ranking holds at the d12 scale (the planned check, lot E, was not run).
- **Hardware.** Our GPU runs used NVIDIA L40S GPUs (the partition of the course QOS on Kuma), not the A100 of the
  handout; the compute budget is counted in FLOPs, so this changes the wall time only.
- **Unused budget.** 3.7 % of B is unused: a longer math-only RL would have fit, but we kept D2, the variant we had
  tested (D3, with 4× more RL tokens, did not score higher).
- **mbpp_easy** stays low (2–10 %) and drops in most SFT variants as other data is added; it is the weakest subtest.
- **check_flops.** `python -m scripts.check_flops --depth 12 --max-seq-len 1024` reports the training and decode
  estimates exactly (0.00 %) but the prefill estimate 7.3 % below the measured FLOPs. The course code is
  unmodified: the counted (math) attention kernel computes the full attention matrix while the estimate assumes
  causal masking. Prefill is inference, which is not charged; the training FLOPs that make up the budget are exact.
- **Statistical noise.** With 91 to 200 problems per subtest, standard errors reach 3.5 points per subtest and
  1.2–1.7 points on the final score; differences below ~1.5 points were treated as ties.
