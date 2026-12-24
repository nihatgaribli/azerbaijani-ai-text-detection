#!/usr/bin/env bash
# Scores all texts of the main study with the Gemma-4-E2B pair (src/gemma.py). First argument: scratch folder with about 25 GB free.
export PYTHONIOENCODING=utf8 TRANSFORMERS_VERBOSITY=error HF_HUB_OFFLINE=1
G=google/gemma-4-E2B
for start in start plain; do
  for step in observer performer; do
    echo "== $(date +%T) $step $start"; python -u src/gemma.py $step $G $G-it $start "$1" 2>&1 | grep -vE "Loading weights|it/s\]|^\s*$" || true
  done
done
echo "== $(date +%T) ended"
