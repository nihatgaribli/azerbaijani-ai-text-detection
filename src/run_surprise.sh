#!/usr/bin/env bash
# Observed and expected surprise per token for the three scoring models (src/surprise.py), one after another.
export PYTHONIOENCODING=utf8 TRANSFORMERS_VERBOSITY=error HF_HUB_OFFLINE=1
for m in meta-llama/Llama-3.2-3B Qwen/Qwen3-1.7B-Base ai-forever/mGPT-1.3B-azerbaijan; do
  python -u src/surprise.py "$m" 2>&1 | grep -vE "^Loading weights|it/s\]|^\s*$" || true
done
echo "ended"
