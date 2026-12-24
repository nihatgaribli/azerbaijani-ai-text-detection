"""Pilot, step 1: 200 human passages with a topic line each, from FineWeb2 azj_Latn (test split), crawled before 30 Nov 2022.

Sites are chosen by address, never by a detector score: many pre-2022 pages under az.<foreign site> or <foreign site>/az/ are
machine translations, so only .az hosts and a few known Azerbaijani outlets are kept.
"""
import collections
import json
import random
import re
from pathlib import Path
from urllib.parse import urlparse

import pyarrow.parquet as pq

from strip import standardize

ROOT = Path(__file__).resolve().parents[1]
CUTOFF, N, WORDS, PER_HOST = "2022-11-30", 200, 100, 2
OTHER_HOSTS = {"azadliq.org", "amerikaninsesi.org", "az.wikipedia.org", "azvision.az", "musavat.com", "qafqazinfo.az", "azxeber.com"}
SPECIAL = set("əışçğöüƏİŞÇĞÖÜ")


def clean(text):
    """Same cleaning for both classes: markup, quote and dash variants, white space."""
    text = standardize(text)
    text = re.sub(r"[*#_`>|•]+", " ", text)
    text = re.sub(r"[“”„«»‟]", '"', text)
    text = re.sub(r"[‘’ʼ`´]", "'", text)
    text = re.sub(r"[–—−]", "-", text)
    return re.sub(r"\s+", " ", text).strip()


def split_topic(text):
    """Opening sentences or lines with 8 to 40 words are the topic; the passage starts after them."""
    parts = [p for p in re.split(r"(?<=[.!?…])\s+|\n+", text) if p.strip()]
    topic = []
    while parts and len(" ".join(topic).split()) < 8:
        topic.append(parts.pop(0))
    return clean(" ".join(topic)), clean(" ".join(parts))


def share(text, chars):
    return sum(c in chars for c in text) / max(1, len(text))


def main():
    t = pq.read_table(ROOT / "data/raw/fineweb2_azj_test.parquet", columns=["text", "id", "url", "date"]).to_pylist()
    count, pool = collections.Counter(), []
    for r in t:
        if r["date"] >= CUTOFF:
            continue
        count["before cut-off"] += 1
        host = (urlparse(r["url"]).hostname or "").removeprefix("www.").removeprefix("m.")
        if not (host.endswith(".az") or host in OTHER_HOSTS):
            continue
        count["trusted site"] += 1
        topic, body = split_topic(r["text"])
        words = body.split()
        if len(words) < WORDS or not 8 <= len(topic.split()) <= 40:
            continue
        count["long enough"] += 1
        passage = " ".join(words[:WORDS])
        letters = "".join(c for c in passage if c.isalpha())
        if share(letters, SPECIAL) < 0.15 or share(passage, set("0123456789")) > 0.05 or len(re.findall(r"[.!?]", passage)) < 3:
            continue
        count["standard spelling, prose"] += 1
        pool.append(dict(doc=r["id"], url=r["url"], date=r["date"], host=host, topic=topic, human=passage))
    random.Random(20).shuffle(pool)
    used, kept, seen = collections.Counter(), [], set()
    for r in pool:
        if used[r["host"]] < PER_HOST and r["human"] not in seen and len(kept) < N:
            used[r["host"]] += 1
            seen.add(r["human"])
            kept.append(dict(id=len(kept), **r))
    print(dict(count), "kept", len(kept), "hosts", len(used))
    with open(ROOT / "data/pilot/human.jsonl", "w", encoding="utf8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in kept)


if __name__ == "__main__":
    main()
