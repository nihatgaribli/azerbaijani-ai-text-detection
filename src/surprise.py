"""Why folding moves the zero-shot scores: observed and expected surprise per token, apart (added after the review; notes/analysis_plan.md, item 14).

For each test passage (human web, matched, wiki; machine) in standard and folded spelling: the mean of -log p of the tokens as they are, the mean
of -log p that the model expects of its own samples (its entropy), and the number of tokens. The Fast-DetectGPT score compares the two.
Writes results/surprise_<model>.jsonl. Usage: python src/surprise.py <model>
"""
import json
import sys
import time

import pyarrow  # noqa: F401  (must be imported before torch on Windows)
import torch
from transformers import AutoTokenizer

from human_filter import ROOT
from items import items
from pilot_score import load_lm


@torch.no_grad()
def main(name, chunk=64):
    out = ROOT / f"results/surprise_{name.split('/')[-1]}.jsonl"
    tok, model, t0 = AutoTokenizer.from_pretrained(name), load_lm(name), time.time()
    head, lines = model.get_output_embeddings(), []
    for r, text in items():
        if r["part"] != "test" or r["group"] == "natural" or r["spelling"] not in ("standard", "folded"):
            continue
        ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids.cuda()
        h, target = model.base_model(ids, use_cache=False).last_hidden_state[0, :-1], ids[0, 1:, None]
        seen, expected = 0.0, 0.0
        for k in range(0, len(target), chunk):
            logp = head(h[k:k + chunk]).float().log_softmax(-1)
            seen -= logp.gather(1, target[k:k + chunk]).sum().item()
            expected -= (logp.exp() * logp).sum().item()
        n = len(target)
        lines.append(json.dumps(dict(r, observed=seen / n, expected=expected / n, tokens=n)) + "\n")
    out.write_text("".join(lines), encoding="utf8")
    print("done", out.name, len(lines), f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main(*sys.argv[1:])
