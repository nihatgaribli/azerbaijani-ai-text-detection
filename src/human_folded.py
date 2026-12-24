"""Phase 3, step 2: naturally folded documents from the broad selection made by human_filter.py.

Removed by rule, never by a detector score: more than 1% special letters, under 130 words, adult sites, and pages whose letters were lost
(shown as "?" or left out) and so were not typed that way. Spelling habits are recorded because folding by rule does not have them.
"""
import collections
import json
import re

import pyarrow as pa
import pyarrow.parquet as pq

from human_filter import OUT

ADULT = re.compile(r"seks|porn|erom|sikis|sikiw|intim|xxx|\bsex", re.I)
VOWELS = set("aeiou")


def reason_to_drop(r):
    text = r["text"]
    if r["special_share"] >= 0.01:
        return "1-5% special letters"
    if ADULT.search(r["url"]) or len(ADULT.findall(text)) >= 2:
        return "adult"
    if len(re.findall(r"\w\?\w", text)) >= 3:
        return "letters shown as ?"
    words = re.findall(r"[a-z]+", text.lower())
    if sum(len(w) >= 3 and not set(w) & VOWELS for w in words) > 0.05 * len(words):
        return "letters missing"
    if len(text.split()) < 130:
        return "under 130 words"


def main():
    count, kept = collections.Counter(), []
    for i in range(3):
        for r in pq.read_table(OUT / f"train_00{i}_00000.parquet", filters=[("kind", "=", "folded")]).to_pylist():
            why = reason_to_drop(r)
            count[why or "kept"] += 1
            if not why:
                low = r["text"].lower()
                kept.append(dict(r, w_rate=low.count("w") / len(low), digraph_rate=len(re.findall("sh|ch|gh", low)) / len(low)))
    hosts = collections.Counter(r["host"] for r in kept)
    count["hosts"], count["kept, at most 10 per host"] = len(hosts), sum(min(10, n) for n in hosts.values())
    count["w used for a letter (rate over 0.5%)"] = sum(r["w_rate"] > 0.005 for r in kept)
    count["sh, ch or gh (rate over 1%)"] = sum(r["digraph_rate"] > 0.01 for r in kept)
    pq.write_table(pa.Table.from_pylist(kept), OUT / "folded_natural.parquet", compression="zstd")
    (OUT / "folded_natural.json").write_text(json.dumps(count, indent=1))
    print(json.dumps(count, indent=1))


if __name__ == "__main__":
    main()
