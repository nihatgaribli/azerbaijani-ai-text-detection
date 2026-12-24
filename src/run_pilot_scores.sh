#!/usr/bin/env bash
# Pilot, steps 3 and 4. Run from the project root; the GPU must be free (8 GB).
set -e
export PYTHONIOENCODING=utf8 HF_HUB_OFFLINE=1
Q=Qwen/Qwen3-1.7B
mkdir -p results/pilot
rm -f results/pilot/*.jsonl
run() { python src/pilot_score.py "$@" 2>results/pilot/err_"$1_$RANDOM".log; }
pids=()
run fast $Q-Base & pids+=($!)
for m in Hello-SimpleAI/chatgpt-detector-roberta fakespot-ai/roberta-base-ai-text-detection-v1; do
  (run classifier $m 70; run classifier $m 100) & pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
run fast ai-forever/mGPT-1.3B-azerbaijan
run binoculars $Q-Base $Q
rm -f results/pilot/err_*.log
python src/pilot_analyze.py
