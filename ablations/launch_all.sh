#!/usr/bin/env bash
# Launch the prompt-ablation experiments (TODO.md execution plan) on an LSF
# cluster. One job per experiment-dataset combination; each job runs its
# seeds/demos sequentially (they share one GPU).
#
# Usage:
#   ./launch_all.sh              # launch everything (Days 1-3)
#   ./launch_all.sh day1         # Experiment C only (cheapest, run first)
#   ./launch_all.sh day2         # Experiment A only
#   ./launch_all.sh day3         # Experiment B only
#
# Notes:
# - Bank (in day2) needs Kaggle credentials on the compute node:
#   export KAGGLE_USERNAME=... KAGGLE_KEY=...  (bsub inherits the env)
# - LSF provisions the GPU and sets CUDA_VISIBLE_DEVICES itself, so --gpu is
#   NOT passed to the scripts here. GPUs are requested exclusively
#   (exclusive=yes): the first submission wave OOMed when several jobs (and
#   other users' processes) shared one 40 GB GPU.
# - Job stdout/stderr go to <jobname>-%J.out / <jobname>-%J.err.
# - To parallelize within a node instead, split a job's --seeds into
#   separate bsub submissions; per-run results in outputs/results/ merge
#   safely regardless of how the runs are split.

set -euo pipefail
cd "$(dirname "$0")"
PY=.venv/bin/python
# PY=python3   # if the venv lives elsewhere on the cluster

# bsubmit <job-name> <python args...>
bsubmit() {
    local name="$1"; shift
    bsub -J "$name" \
         -gpu "num=1:mode=exclusive_process" \
         -R "rusage[mem=32GB, cpu=2]" \
         -o "${name}-%J.out" \
         -e "${name}-%J.err" \
         "$PY" "$@"
}

WHAT="${1:-all}"

# ---------------------------------------------------------------------------
# Day 1 — Experiment C: stated fraud rate (Credit only; decision point)
#   3 seeds x 3 rates (0.58 control, 5, 20) x 10 demos
# ---------------------------------------------------------------------------
if [[ "$WHAT" == all || "$WHAT" == day1 ]]; then
    bsubmit expC_credit_qwen7b \
        run_expC_fraudrate.py --model qwen7b --demos 10
fi

# ---------------------------------------------------------------------------
# Day 2 — Experiment A: frequencies in the prompt (all three datasets)
#   2 demo counts (10, 100) x 3 seeds per dataset
# ---------------------------------------------------------------------------
if [[ "$WHAT" == all || "$WHAT" == day2 ]]; then
    bsubmit expA_credit_qwen7b \
        run_expA_freq.py --dataset credit --model qwen7b --demos 10 100
    bsubmit expA_adult_qwen7b \
        run_expA_freq.py --dataset adult --model qwen7b --demos 10 100
    bsubmit expA_bank_qwen7b \
        run_expA_freq.py --dataset bank --model qwen7b --demos 10 100
fi

# ---------------------------------------------------------------------------
# Day 3 — Experiment B: vocabulary in the prompt (Credit + Adult)
#   2 demo counts (10, 100) x 3 seeds per dataset
# ---------------------------------------------------------------------------
if [[ "$WHAT" == all || "$WHAT" == day3 ]]; then
    bsubmit expB_credit_qwen7b \
        run_expB_vocab.py --dataset credit --model qwen7b --demos 10 100
    bsubmit expB_adult_qwen7b \
        run_expB_vocab.py --dataset adult --model qwen7b --demos 10 100
fi

echo "Done. Monitor with: bjobs"
echo "Logs: <jobname>-%J.out / <jobname>-%J.err in $(pwd)"
