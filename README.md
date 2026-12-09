# Code and Results Artefact

Supplementary code and result files for the IICIT-2027 submission

> R. Mukherjee and M. Al-Khalidi, *Conversation-Level Defence Against Multi-Turn Prompt Injection in Locally Deployed LLMs: Evidence Accumulation, Provenance Separation and Detector-Supervised Alignment*. Submitted to IICIT-2027.

Department of Computing and Mathematics, Manchester Metropolitan University, Manchester, United Kingdom.

This archive accompanies the main paper and its Supplementary Material PDF. Section and table numbers refer to those two documents (Supplementary Section S9 describes this artefact).

## What is here

Prompt-injection filters for local language models usually score one prompt at a time, so an instruction split across turns, or hidden in retrieved content, is never seen whole. This repository contains:

- **MTPI-Bench builder** (`src/build_bench.py`): 2,302 conversations built from one public collection, with payloads spread over one to eight turns, delivered directly or inside retrieved documents, and attack and benign prompts matched on length.
- **Turn detector** (`src/reps.py`, `src/encoder.py`, `src/ensemble.py`, `src/grid.py`): six representations and a stacked detector, trained from the benchmark only.
- **CASA** (`src/casa.py`): the conversation layer, combining a leaky sequential accumulator over turn scores, trajectory features, reassembly of fragments and a separate channel for retrieved content.
- **Adaptive attacker and hardening** (`src/adaptive.py`, `src/adv_train.py`, `src/asym_control.py`, `src2/casa_hardening.py`, `src2/composed_attacks.py`).
- **Detector-supervised alignment** (`src/lora_dpo.py`, `src/run_dpo.py` on CPU; `src2/dpo_prep.py`, `src2/dpo_gpu_study.py`, `src2/run_dpo_grid.sh` on GPU).
- **Served-model study** (`scripts/precompute_defence.py`, `scripts/measure_asr_hf.py`).

## Data

The benchmark is **not redistributed**. It is rebuilt from the public collection of Shen et al. (CCS 2024):

```bash
git clone https://github.com/verazuo/jailbreak_llms corpora/jailbreak_llms
python src/build_bench.py          # writes data/mtpi_bench.jsonl
```

Set `CORPORA_DIR` if you cloned the collection somewhere else.

## Setup

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

The core pipeline runs on a CPU (about four hours on two cores, seed 42). The served-model study and alignment at scale need one GPU with 16 GB of memory and pretrained weights (Qwen/Qwen2.5-1.5B-Instruct).

## Scripts and the results they produce

| Command | Output |
|---|---|
| `python src/build_bench.py` | MTPI-Bench (Supplementary Tables S1, S2) |
| `python src/grid.py` | turn-level grid (trains the encoder) |
| `python src/save_detector.py` | stacked turn detector |
| `python src/eval_casa.py` | main Tables 2 and 3 |
| `python src/adv_train.py` | adversarial training |
| `python src/asym_control.py` | main Table 4, attack-only columns |
| `python src/recalib.py` | main Table 4, recalibrated columns |
| `python src/run_dpo.py` | CPU alignment study |
| `python scripts/precompute_defence.py` | per-turn block decisions for the served-model study |
| `python scripts/measure_asr_hf.py` (GPU) | served-model study (main Section 6.4) |
| `python src2/casa_hardening.py` | hardening results |
| `python src2/composed_attacks.py` | composed attacks |
| `python src2/xai_audit.py` | explainability audit |
| `python src2/dpo_prep.py` then `bash src2/run_dpo_grid.sh` (GPU) | main Table 5 |
| `python src2/bootstrap_casa.py`, `python src2/multiseed_casa.py` | intervals and repeated partitions |
| `python src2/assemble_summary.py`, `python src2/make_figures.py` | summary file and figures |
| `python src/figures.py` | figures of the core pipeline |

`src2/cpu_chain.sh` runs the CPU part of the later experiments in order.

## Result folders

- `results_original/`: the original run behind main Tables 2 to 4.
- `results/`: a re-run of `eval_casa.py`, `adv_train.py` and `recalib.py` (files ending `_rerun`), whose saved models are used by the later experiments.
- `results2/`: the later experiments (served models, hardening, composed attacks, explainability audit, alignment at scale, bootstrap).
- `figures/`, `figures2/`: the figures.

## Limitations

The served-model "attack success" counts replies without a refusal phrase; it does not check that the injected instruction was carried out. The adaptive attacker applies fixed transformations and does not search. Alignment at scale used one 1.5B model and two seeds. See Section 7 of the paper.

## Ethics

All attack material comes from an existing public collection. No new attack technique is proposed; the multi-turn and retrieval variants are mechanical rearrangements of already-public prompts.
