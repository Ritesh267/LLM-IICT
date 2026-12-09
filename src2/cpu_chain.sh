#!/bin/bash
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
L=results2/logs/cpu_chain.log
# wait for casa_at rebuild and multiseed to finish
while [ ! -f results2/at_chain.done ] || pgrep -f multiseed_casa.py >/dev/null; do sleep 15; done
echo "=== deps ready $(date) ===" >> $L
/opt/pytorch/bin/python3 -u scripts/precompute_defence.py >> $L 2>&1
/opt/pytorch/bin/python3 -u src2/composed_attacks.py >> $L 2>&1
/opt/pytorch/bin/python3 -u src2/casa_hardening.py --seeds 0 1 2 >> $L 2>&1
echo "CPU_CHAIN_DONE $(date)" >> $L
