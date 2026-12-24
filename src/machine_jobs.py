"""Phase 4, step 1: which model writes on which topic (see notes/analysis_plan.md). Order matters: the budget may end before the list does."""
import json
import random

import pyarrow.parquet as pq

from generate_api import MODELS
from human_filter import OUT, ROOT

CHEAP, STRONG = MODELS[2:], MODELS[:2]


def main():
    rng, rows = random.Random(2026), pq.read_table(OUT / "passages.parquet").to_pylist()
    jobs = []

    def add(r, model, style, part):
        jobs.append(dict(id=r["id"], group=r["group"], part=part, model=model, style=style, topic=r["topic"]))

    test = []
    for group in ("web", "matched", "wiki"):
        test += rng.sample([r for r in rows if r["split"] == "test" and r["group"] == group], 100)
    rng.shuffle(test)
    for k, r in enumerate(test):
        for model in CHEAP:
            add(r, model, ("topic", "continue")[k % 2], "test")
    train = [r for r in rows if r["split"] == "train" and r["group"] in ("web", "matched")]
    for k, r in enumerate(train):
        add(r, CHEAP[k % 3], ("topic", "continue")[k // 3 % 2], "train")
    natural = rng.sample([r for r in rows if r["split"] == "test" and r["group"] == "natural"], 100)
    for r in natural:
        for model in CHEAP:
            add(r, model, "plain", "plain")
    for k, r in enumerate(test):
        for model in STRONG:
            add(r, model, ("topic", "continue")[k % 2], "test")
    for r in natural:
        for model in STRONG:
            add(r, model, "plain", "plain")
    with open(ROOT / "data/machine/jobs.jsonl", "w", encoding="utf8") as f:
        f.writelines(json.dumps(j, ensure_ascii=False) + "\n" for j in jobs)
    print(len(jobs), "jobs;", len(train), "training topics")


if __name__ == "__main__":
    main()
