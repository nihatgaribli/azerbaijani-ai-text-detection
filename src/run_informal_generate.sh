#!/usr/bin/env bash
# Waits until the free daily quota has been refilled, then makes the informal machine passages (src/informal.py). At most $9 in total.
export PYTHONIOENCODING=utf8
left() { python -m kaggle benchmarks quota 2>/dev/null | awk '/^Daily/ {gsub(/\$/, "", $3); print $3}'; }
for i in $(seq 1 400); do
  q=$(left); echo "$(date +%T) daily quota left: ${q:-unknown}"
  if [ -n "$q" ] && awk "BEGIN {exit !($q > 8)}"; then break; fi
  sleep 60
done
awk "BEGIN {exit !(${q:-0} > 8)}" || { echo "quota was not refilled"; exit 1; }
for i in 1 2 3; do python -u src/informal.py generate 9; done
python src/informal.py check
