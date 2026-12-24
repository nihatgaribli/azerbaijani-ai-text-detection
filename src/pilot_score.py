"""Pilot, step 3: score every passage in standard and folded spelling. Higher score = more machine-like, for every detector.

Usage: python src/pilot_score.py fast <model> | binoculars <observer> <performer> | classifier <model> <words>

The classifiers read at most 512 tokens. 100 words in standard spelling often exceed that, folded text never does, so the main
comparison gives them the first 70 words in both spellings.
"""
import json
import os
import sys
import time
from pathlib import Path

import pyarrow  # noqa: F401  (must be imported before torch on Windows)
import torch
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

from strip import strip

ROOT = Path(__file__).resolve().parents[1]
SET = os.environ.get("PILOT_SET", "raw")  # raw = two small local models; api = five hosted models


def passages():
    """Rows (topic id, class, generator, text); human passages only for topics that have a machine passage."""
    machine = [json.loads(x) for x in open(ROOT / f"data/pilot/machine_{SET}.jsonl", encoding="utf8")]
    machine = [r for r in machine if r["machine"]]
    topics = {r["id"] for r in machine}
    for r in map(json.loads, open(ROOT / "data/pilot/human.jsonl", encoding="utf8")):
        if r["id"] in topics or SET == "raw":
            yield r["id"], "human", "human", r["human"]
    for r in machine:
        yield r["id"], "machine", r["model"], r["machine"]


def load_lm(name):
    return AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).cuda().eval()


def fast(name):
    tok, model = AutoTokenizer.from_pretrained(name), load_lm(name)

    def score(text):
        ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids.cuda()
        logp = model(ids).logits[0, :-1].float().log_softmax(-1)
        ll = logp.gather(1, ids[0, 1:, None])[:, 0]
        p = logp.exp()
        mean = (p * logp).sum(-1)
        var = (p * logp**2).sum(-1) - mean**2
        return ((ll - mean).sum() / var.sum().sqrt()).item(), ids.shape[1]

    return score


def binoculars(observer, performer, chunk=64):
    """Performer perplexity over observer-performer cross-entropy; the sign is flipped so that higher = machine.

    The vocabulary has 151,000 entries, so logits are made for `chunk` tokens at a time; otherwise 8 GB is not enough.
    """
    tok, obs, per = AutoTokenizer.from_pretrained(observer), load_lm(observer), load_lm(performer)

    def score(text, chunk=chunk):
        ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids.cuda()
        h_obs, h_per = (m.model(ids, use_cache=False).last_hidden_state[0, :-1] for m in (obs, per))
        target, nll, cross = ids[0, 1:, None], 0.0, 0.0
        for k in range(0, len(target), chunk):
            q = per.lm_head(h_per[k:k + chunk]).float().log_softmax(-1)
            nll -= q.gather(1, target[k:k + chunk]).sum().item()
            cross -= (obs.lm_head(h_obs[k:k + chunk]).float().softmax(-1) * q).sum().item()
        return -nll / cross, ids.shape[1]

    return score


def classifier(name, words):
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name).cuda().eval()
    machine = [i for i, label in model.config.id2label.items() if label.lower() in ("ai", "chatgpt", "fake", "machine")]
    assert len(machine) == 1, model.config.id2label

    def score(text):
        text = " ".join(text.split()[:int(words)])
        n = len(tok(text).input_ids)
        ids = tok(text, return_tensors="pt", truncation=True, max_length=512).to("cuda")
        logits = model(**ids).logits[0].double()
        other = logits[1 - machine[0]]
        return (logits[machine[0]] - other).item(), n  # log-odds; > 0 is the detector's own decision

    return score


@torch.no_grad()
def main(kind, *names):
    t0, score = time.time(), dict(fast=fast, binoculars=binoculars, classifier=classifier)[kind](*names)
    print("loaded", round(time.time() - t0), "s", flush=True)
    out = ROOT / ("results/pilot" if SET == "raw" else "results/pilot_" + SET) / f"{kind}_{names[0].split('/')[-1]}{'_' + names[1] if kind == 'classifier' else ''}.jsonl"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", encoding="utf8", buffering=1) as f:
        rows = [(t, c, g, sp, x) for t, c, g, text in passages() for sp, x in (("standard", text), ("folded", strip(text)))]
        texts = [r[4] for r in rows]
        for r, (s, n) in zip(rows, map(score, texts)):
            f.write(json.dumps(dict(topic=r[0], cls=r[1], generator=r[2], spelling=r[3], score=s, tokens=n)) + "\n")
    print("done", out.name, round(time.time() - t0), "s")


if __name__ == "__main__":
    main(*sys.argv[1:])
