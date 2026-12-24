#!/usr/bin/env bash
# Phase 5, trained detectors: 18 runs, each about 6 minutes or less. Finished parts are skipped; new texts are scored with the kept weights.
export PYTHONIOENCODING=utf8 HF_HUB_OFFLINE=1 TRANSFORMERS_VERBOSITY=error
step() { echo "== $(date +%T) $*"; python -u "$@" 2>&1 | grep -vE "^Loading weights|it/s\]|^\s*$" || true; }
step src/restore.py
step src/train_surface.py
for seed in 1 2 3; do for spelling in standard both folded; do for m in xlm-roberta-base microsoft/mdeberta-v3-base; do
  step src/train_detector.py $m $spelling $seed
done; done; done
echo "== $(date +%T) all training steps ended"
