"""Put the special letters back with the ByT5 model of project P-016 (checkpoints/byt5-wiki-15k). Can be stopped and restarted.

The chunking and the check that nothing but the letters changes are taken from P-016, src/byt5_restore.py.
"""
import json
import re
import time
from pathlib import Path

import pyarrow  # noqa: F401  (must be imported before torch on Windows)
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from human_filter import ROOT
from items import RESTORED, base
from strip import strip

CHECKPOINT = ROOT / "checkpoints/byt5-wiki-15k"
MAX_BYTES, BATCH, BLOCK = 256, 48, 64


def chunks(text):
    start = end = None
    for w in re.finditer(r"\S+", text):
        if start is not None and len(text[start:w.end()].encode()) > MAX_BYTES:
            yield start, end
            start = None
        start = w.start() if start is None else start
        end = w.end()
    if start is not None:
        yield start, end


@torch.inference_mode()
def restore(texts, tok, model):
    spans = sorted(((i, a, b) for i, t in enumerate(texts) for a, b in chunks(t)), key=lambda s: s[2] - s[1])
    parts, refused = [[] for _ in texts], 0
    for k in range(0, len(spans), BATCH):
        source = [texts[i][a:b] for i, a, b in spans[k:k + BATCH]]
        enc = tok(source, padding=True, return_tensors="pt").to("cuda")
        out = model.generate(**enc, do_sample=False, max_new_tokens=min(2 * enc.input_ids.shape[1] + 1, 768))[:, 1:]
        for (i, a, b), old, new in zip(spans[k:k + BATCH], source, tok.batch_decode(out, skip_special_tokens=True), strict=True):
            if len(new) != len(old) or strip(new) != old:
                refused, new = refused + 1, old
            parts[i].append((a, b, new))
    result = []
    for text, p in zip(texts, parts):
        last, done = 0, []
        for a, b, new in sorted(p):
            done += [text[last:a], new]
            last = b
        result.append("".join(done) + text[last:])
    return result, len(spans), refused


def main():
    old = {json.loads(x)["source"] for x in open(RESTORED, encoding="utf8")} if RESTORED.exists() else set()
    todo = [t for t in dict.fromkeys(strip(r["text"]) for r in base()) if t not in old]
    print(len(todo), "texts to restore", flush=True)
    if not todo:
        return
    tok = AutoTokenizer.from_pretrained(CHECKPOINT)
    model = AutoModelForSeq2SeqLM.from_pretrained(CHECKPOINT, dtype=torch.bfloat16).cuda().eval()
    t0, total, bad = time.time(), 0, 0
    with open(RESTORED, "a", encoding="utf8", buffering=1) as f:
        for k in range(0, len(todo), BLOCK):
            new, n, refused = restore(todo[k:k + BLOCK], tok, model)
            total, bad = total + n, bad + refused
            f.writelines(json.dumps(dict(source=a, text=b), ensure_ascii=False) + "\n" for a, b in zip(todo[k:k + BLOCK], new))
            if k // BLOCK % 5 == 0:
                print(f"{k + len(new)} of {len(todo)}, {time.time() - t0:.0f} s, chunks left unrestored {bad} of {total}", flush=True)
    print(f"done {time.time() - t0:.0f} s, chunks left unrestored {bad} of {total}")


if __name__ == "__main__":
    main()
