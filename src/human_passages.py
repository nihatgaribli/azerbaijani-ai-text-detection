"""Phase 3, step 3: one 100-word human passage per document, with a topic line for the generators.

Groups
  web      standard spelling, .az sites and known outlets, at most 2 per site
  matched  standard spelling, from sites that also have naturally folded text, at most 10 per site
  wiki     standard spelling, Azerbaijani Wikipedia; test only; the only text that may be released (CC BY-SA)
  natural  typed without the special letters, at most 10 per site
All passages of a site are in one split. A passage is a run of consecutive sentences or lines cut at 100 words; runs with contact details,
lost letters, menus or another language are skipped, by rule and never by a detector score. Near copies (reposted news) are dropped.
"""
import collections
import hashlib
import json
import random
import re

import pyarrow as pa
import pyarrow.parquet as pq

from human_filter import COMMON, OUT, ROOT, SPECIAL, TO_ASCII
from human_folded import ADULT
from pilot_human import clean

WORDS, TRIES = 100, 12
TARGET, CAP = dict(web=1600, matched=400, wiki=400, natural=2000), dict(web=2, matched=10, wiki=400, natural=10)
ADS = {"unvan.az", "satin.az", "flatfy.az", "car.az", "lalafo.az", "elanisimo.az", "ucuztap.az", "tezbazar.az", "bina.az", "binam.az",
       "bizimemlak.az", "adsazu.top", "bildir.az", "hotline24.ru"}


def is_ad(host):
    """Classified-ad site; in the released scores sites have random labels, and those of ad sites begin with ads_."""
    return host in ADS or host.startswith("ads_")


CONTACT = re.compile(r"\S+@\S+|https?:|www\.|\d[\d\s()+.-]{6,}\d")
LOST = re.compile(r"\w\?\w|\w\?\?|[\ufffd\u25a1]")
TURKISH = set("icin degil cok gibi kadar olarak veya iyi sey ama ben neden nasil simdi oldugu icinde bile".split())


EROTIC = re.compile(r"ehtiras|do(?:s|sh|w)ler|op(?:u|ü)(?:s|sh|w)|ciplaq|cilpaq|soyundu|yataqda|orqazm|qucaqla|dodaqlar", re.I)
# Limits read from the distribution of a first version (2026-12-23): pages with lost letters had 32 to 36% vowels, folded text about 42%;
# 98% of standard passages have over 5% schwa, while half-folded text (s and c with marks, no schwa) has almost none.
MIN_VOWELS, MIN_SCHWA = 0.385, 0.055


def digest(text):
    return int(hashlib.md5(text.encode()).hexdigest()[:8], 16) / 16**8


def split_of(host):
    x = digest("split" + host)
    return "test" if host == "az.wikipedia.org" or x < 0.3 else "calibration" if x < 0.5 else "train"


def problem(text, natural):
    letters = [c for c in text if c.isalpha()]
    special = sum(c in SPECIAL for c in letters) / max(1, len(letters))
    if natural and special >= 0.01 or not natural and not 0.12 <= special <= 0.35:
        return "spelling"
    if not natural and sum(c in "əƏ" for c in letters) < MIN_SCHWA * len(letters):
        return "half-folded"
    if sum(c in "aeiou" for c in text.translate(TO_ASCII).lower()) < MIN_VOWELS * len(letters):
        return "missing letters"
    if sum(ord(c) < 0x250 or c in "əƏ" for c in letters) < 0.98 * len(letters):
        return "other alphabet"
    if CONTACT.search(text):
        return "contact details"
    if LOST.search(text):
        return "lost letters"
    if ADULT.search(text):
        return "adult"
    if sum(c.isdigit() for c in text) > 0.05 * len(text) or sum(c.isalpha() for c in text) < 0.7 * len(text):
        return "numbers or symbols"
    words = re.findall(r"[a-z]+", text.translate(TO_ASCII).lower())
    if sum(w in COMMON for w in words) < 0.06 * len(words):
        return "few common words"
    if sum(w in TURKISH for w in words) > 0.03 * len(words):
        return "Turkish"
    if len(set(words)) < 0.5 * len(words):
        return "repetition"


def passage(text, natural):
    """(topic, passage) or the reason why the first possible run was refused."""
    if len(EROTIC.findall(text.translate(TO_ASCII))) >= 5:
        return None, "adult"
    text = re.sub(r"'{2,}|\[\d+\]|={2,}", " ", text)  # wiki markup
    parts = [p for p in map(clean, re.split(r"(?<=[.!?…])\s+|\n+", text)) if p]
    size, first_reason, tried = [len(p.split()) for p in parts], None, 0
    for start in range(1, len(parts)):
        if sum(size[start:]) < WORDS or tried == TRIES:
            break
        k = start - 1
        while k > 0 and sum(size[k:start]) < 8:
            k -= 1
        topic = " ".join(parts[k:start])
        if not 8 <= len(topic.split()) <= 40 or CONTACT.search(topic) or LOST.search(topic) or ADULT.search(topic) or "vikiləşdirmək" in topic:
            continue
        tried += 1
        run, n = [], 0
        for p, s in zip(parts[start:], size[start:]):
            run.append(p)
            n += s
            if n >= WORDS:
                break
        if n / len(run) < 5:  # menu or list of labels
            first_reason = first_reason or "short lines"
            continue
        if not natural and len(run) >= 4 and sum(bool(re.search(r"[.!?:;…][\"')]*$", p)) for p in run) < 0.6 * len(run):
            first_reason = first_reason or "headlines"
            continue
        body = " ".join(" ".join(run).split()[:WORDS])
        why = problem(body, natural)
        if not why:
            return topic, body
        first_reason = first_reason or why
    return None, first_reason or "no topic or too short"


def shingles(text):
    w = re.findall(r"[a-z]+", text.translate(TO_ASCII).lower())
    return {hash(tuple(w[i:i + 6])) for i in range(len(w) - 5)}


def main():
    natural = pq.read_table(OUT / "folded_natural.parquet").to_pylist()
    both = {r["host"] for r in natural}
    pools = collections.defaultdict(list)
    pools["natural"] = natural
    for i in range(3):
        for r in pq.read_table(OUT / f"train_00{i}_00000.parquet", filters=[("kind", "=", "standard")]).to_pylist():
            host = r["host"]
            pools["wiki" if host == "az.wikipedia.org" else "matched" if host in both else "web"].append(r)
    seen = set()  # pilot passages have already been looked at, so near copies of them are dropped too
    for line in open(ROOT / "data/pilot/human.jsonl", encoding="utf8"):
        seen |= shingles(json.loads(line)["human"])
    kept, log = [], {}
    for group in ("natural", "matched", "wiki", "web"):
        pool, used, count = pools[group], collections.Counter(), collections.Counter()
        pool.sort(key=lambda r: digest(r["id"]))
        for r in pool:
            if sum(used.values()) == TARGET[group]:
                break
            if used[r["host"]] == CAP[group]:
                continue
            topic, body = passage(r["text"], group == "natural")
            if topic is None:
                count[body] += 1
                continue
            s = shingles(body)
            if len(s & seen) > 0.2 * len(s):
                count["near copy"] += 1
                continue
            seen |= s
            used[r["host"]] += 1
            count["kept"] += 1
            kept.append(dict(group=group, split=split_of(r["host"]), genre="ads" if r["host"] in ADS else "wiki" if group == "wiki" else "other",
                             host=r["host"], doc=r["id"], url=r["url"], date=r["date"], dump=r["dump"], topic=topic, text=body))
        log[group] = dict(count, sites=len(used), candidates=len(pool))
    random.Random(20).shuffle(kept)
    for i, r in enumerate(kept):
        r["id"] = i
    log["splits"] = {f"{g} {s}": n for (g, s), n in sorted(collections.Counter((r["group"], r["split"]) for r in kept).items())}
    pq.write_table(pa.Table.from_pylist(kept), OUT / "passages.parquet", compression="zstd")
    (OUT / "passages.json").write_text(json.dumps(log, indent=1))
    print(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
