#!/bin/bash
# Full LoRA-DPO grid on GPU: 3 seeds x (A1 + A2/A3 x {strong,weak} x {confident,boundary}).
# Completed runs are skipped, so the script is safe to re-launch after an interruption.
cd "$(dirname "$0")/.."
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
PY="${PY:-python}"
BASE=Qwen/Qwen2.5-1.5B-Instruct
LOG=results2/dpo_gpu/grid.log
$PY src2/dpo_gpu_study.py --base $BASE --arm A0 >> $LOG 2>&1
for seed in 0 1; do
  $PY src2/dpo_gpu_study.py --base $BASE --arm A1 --seed $seed >> $LOG 2>&1
  for det in strong weak; do
    for sel in confident boundary; do
      for arm in A2 A3; do
        $PY src2/dpo_gpu_study.py --base $BASE --arm $arm --det $det --sel $sel --seed $seed >> $LOG 2>&1
      done
    done
  done
done
echo GRID_DONE >> $LOG
