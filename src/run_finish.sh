#!/usr/bin/env bash
# Adds the machine passages that are still missing and brings all results up to date. Finished parts are skipped.
# Usage: bash src/run_finish.sh [seconds to wait for the Kaggle quota]
sleep "${1:-0}"
export PYTHONIOENCODING=utf8 TRANSFORMERS_VERBOSITY=error
Q=Qwen/Qwen3-1.7B
step() { echo "== $(date +%T) $*"; python -u "$@" 2>&1 | grep -vE "^Loading weights|it/s\]|^\s*$" || true; }
# Training passages are left as they were when the kept weights were trained.
grep -v '"part": "train"' data/machine/jobs.jsonl > data/machine/jobs_test.jsonl
step src/generate_api.py data/machine/jobs_test.jsonl data/machine/passages.jsonl 99999 11
export HF_HUB_OFFLINE=1
bash src/run_train.sh
step src/score.py fast ai-forever/mGPT-1.3B-azerbaijan
step src/score.py classifier fakespot-ai/roberta-base-ai-text-detection-v1 70
step src/score.py classifier Hello-SimpleAI/chatgpt-detector-roberta 70
step src/score.py fast $Q-Base
step src/score.py binoculars $Q-Base $Q
step src/score.py fast meta-llama/Llama-3.2-3B
step src/analyze.py
step src/report.py
echo "== $(date +%T) all steps ended"
