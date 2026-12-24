#!/usr/bin/env bash
# Phases 5 and 6, after generation. Run from the project root; needs the GPU (8 GB). Every step skips what is already done.
export PYTHONIOENCODING=utf8 HF_HUB_OFFLINE=1 TRANSFORMERS_VERBOSITY=error
Q=Qwen/Qwen3-1.7B
step() { echo "== $(date +%T) $*"; python -u "$@" 2>&1 | grep -vE "^Loading weights|^\s*$" || true; }
step src/restore.py
step src/train_surface.py
step src/score.py fast ai-forever/mGPT-1.3B-azerbaijan
step src/score.py classifier fakespot-ai/roberta-base-ai-text-detection-v1 70 &
step src/score.py classifier Hello-SimpleAI/chatgpt-detector-roberta 70 &
wait
for seed in 1 2 3; do for spelling in standard both; do for m in xlm-roberta-base microsoft/mdeberta-v3-base; do
  step src/train_detector.py $m $spelling $seed
done; done; done
step src/score.py fast $Q-Base
step src/score.py binoculars $Q-Base $Q
step src/score.py fast meta-llama/Llama-3.2-3B
step src/analyze.py
echo "== $(date +%T) all steps ended"
