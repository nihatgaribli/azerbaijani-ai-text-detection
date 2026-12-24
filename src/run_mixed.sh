#!/usr/bin/env bash
# Scores the mixed-spelling passages (src/mixed.py) with every detector. Finished parts are skipped.
export PYTHONIOENCODING=utf8 TRANSFORMERS_VERBOSITY=error HF_HUB_OFFLINE=1
Q=Qwen/Qwen3-1.7B
step() { echo "== $(date +%T) $*"; python -u src/mixed.py "$@" 2>&1 | grep -vE "^Loading weights|it/s\]|^\s*$" || true; }
step restore
step trained
step score classifier fakespot-ai/roberta-base-ai-text-detection-v1 70
step score classifier Hello-SimpleAI/chatgpt-detector-roberta 70
step score fast ai-forever/mGPT-1.3B-azerbaijan
step score fast $Q-Base
step score binoculars $Q-Base $Q
step score fast meta-llama/Llama-3.2-3B
echo "== $(date +%T) ended"
