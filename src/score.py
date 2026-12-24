"""Phase 5: score all texts of items.py with one detector. Higher = more machine-like. Can be stopped and restarted; only new texts are scored.

Usage: python src/score.py fast <model> | binoculars <observer> <performer> | classifier <model> <words>
"""
import json
import sys
import time

import pyarrow  # noqa: F401  (must be imported before torch on Windows)
import torch
from transformers import AutoTokenizer

from human_filter import ROOT
from items import items
from pilot_score import binoculars, classifier, load_lm

OUT = ROOT / "results/main"


def fast(name, chunk=64):
    """Analytic Fast-DetectGPT as in pilot_score.py, with the vocabulary-sized tables made for `chunk` tokens at a time."""
    tok, model = AutoTokenizer.from_pretrained(name), load_lm(name)
    head = model.get_output_embeddings()

    def score(text):
        ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids.cuda()
        h, target = model.base_model(ids, use_cache=False).last_hidden_state[0, :-1], ids[0, 1:, None]
        gap, var = 0.0, 0.0
        for k in range(0, len(target), chunk):
            logp = head(h[k:k + chunk]).float().log_softmax(-1)
            p = logp.exp()
            mean = (p * logp).sum(-1)
            gap += (logp.gather(1, target[k:k + chunk])[:, 0] - mean).sum().item()
            var += ((p * logp**2).sum(-1) - mean**2).sum().item()
        return gap / var**0.5, ids.shape[1]

    return score


@torch.no_grad()
def main(kind, *names):
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"{kind}_{names[0].split('/')[-1]}{'_' + names[1] if kind == 'classifier' else ''}.jsonl"
    done = {json.loads(x)["key"] for x in open(out, encoding="utf8")} if out.exists() else set()
    todo = [(r, t) for r, t in items() if r["key"] not in done]
    print(out.name, len(todo), "texts", flush=True)
    if not todo:
        return
    score, t0 = dict(fast=fast, binoculars=binoculars, classifier=classifier)[kind](*names), time.time()
    with open(out, "a", encoding="utf8", buffering=1) as f:
        for n, (r, text) in enumerate(todo, 1):
            s, tokens = score(text)
            f.write(json.dumps(dict(r, score=s, tokens=tokens)) + "\n")
            if n % 1000 == 0:
                print(n, "of", len(todo), f"{time.time() - t0:.0f} s", flush=True)
    print("done", out.name, f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
