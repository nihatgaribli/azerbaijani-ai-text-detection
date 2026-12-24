"""All texts to be scored, as rows with a key: human calibration and test passages, machine test and plain passages, in each spelling.

Spellings: standard, folded (by rule), restored (folded, then letters put back by the P-016 ByT5 model). Texts typed or generated without the
letters have only typed and restored.
"""
import json

import pyarrow.parquet as pq

from human_filter import OUT, ROOT
from strip import standardize, strip

RESTORED = ROOT / "data/restored.jsonl"


def base():
    """One row per passage, without spellings."""
    for r in pq.read_table(OUT / "passages.parquet").to_pylist():
        if r["split"] != "train":
            yield dict(cls="human", part=r["split"], group=r["group"], id=r["id"], host=r["host"], model="human", style="human", text=standardize(r["text"]))
    path = ROOT / "data/machine/passages.jsonl"
    jobs = {(j["id"], j["model"], j["style"]): j for j in map(json.loads, open(ROOT / "data/machine/jobs.jsonl", encoding="utf8"))}
    for r in map(json.loads, open(path, encoding="utf8")) if path.exists() else []:
        j = jobs[r["id"], r["model"], r["style"]]
        if r["machine"] and j["part"] != "train":
            yield dict(cls="machine", part=j["part"], group=j["group"], id=r["id"], host="", model=r["model"], style=r["style"],
                       text=standardize(r["machine"]))


def items():
    restored = {}
    if RESTORED.exists():
        restored = {r["source"]: r["text"] for r in map(json.loads, open(RESTORED, encoding="utf8"))}
    for r in base():
        text = r.pop("text")
        typed = r["group"] == "natural"  # natural human passages, and plain machine passages on natural topics
        spellings = dict(typed=text) if typed else dict(standard=text, folded=strip(text))
        if strip(text) in restored:
            spellings["restored"] = restored[strip(text)]
        for spelling, t in spellings.items():
            yield dict(r, key=f"{r['cls']}|{r['id']}|{r['model']}|{r['style']}|{spelling}", spelling=spelling), t
