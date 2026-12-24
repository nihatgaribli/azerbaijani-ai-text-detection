"""Feasibility probe: does removing the special letters move a zero-shot detector score on the SAME human text?

Score: analytic Fast-DetectGPT criterion with one scoring model (higher = more machine-like).
Human text: FineWeb2 azj_Latn test split, crawled before 2022-11-30. This is a probe, not a result to cite.
"""
import json
import random
import sys
import time
from pathlib import Path

import pyarrow.parquet as pq  # must be imported before torch on Windows
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
FOLD = str.maketrans("əışçğöüƏİŞÇĞÖÜ", "eiscgouEISCGOU")
SPECIAL = set("əışçğöüƏİŞÇĞÖÜ")
CUTOFF = "2022-11-30"
T0 = time.time()


def passages(n, seed=20):
    table = pq.read_table(ROOT / "data/raw/fineweb2_azj_test.parquet", columns=["text", "date"]).to_pydict()
    pool = []
    for text, date in zip(table["text"], table["date"]):
        words = text.split()
        letters = [c for c in text if c.isalpha()]
        if date < CUTOFF and len(words) >= 150 and sum(c in SPECIAL for c in letters) / len(letters) > 0.15:
            pool.append(" ".join(words[:150]))
    random.Random(seed).shuffle(pool)
    return pool[:n]


@torch.no_grad()
def score(model, tok, text):
    ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids[:, :512].cuda()
    logp = model(ids).logits[0, :-1].float().log_softmax(-1)
    ll = logp.gather(1, ids[0, 1:, None])[:, 0]
    p = logp.exp()
    mean = (p * logp).sum(-1)
    var = (p * logp**2).sum(-1) - mean**2
    return ((ll - mean).sum() / var.sum().sqrt()).item(), ids.shape[1]


def main(name, n):
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).cuda().eval()
    print("loaded", round(time.time() - T0, 1), "s", flush=True)
    std, fold = [], []
    for text in passages(n):
        std.append(score(model, tok, text))
        fold.append(score(model, tok, text.translate(FOLD)))
    print("scored", round(time.time() - T0, 1), "s", flush=True)
    a, b = (torch.tensor([s for s, _ in x]) for x in (std, fold))
    d = b - a
    boot = torch.stack([d[torch.randint(len(d), (len(d),))].mean() for _ in range(2000)])
    thr = a.quantile(0.95).item()  # threshold giving 5% FPR on standard text
    out = dict(model=name, n=len(d), mean_standard=a.mean().item(), mean_folded=b.mean().item(),
               mean_diff=d.mean().item(), ci=[boot.quantile(q).item() for q in (0.025, 0.975)],
               share_up=(d > 0).float().mean().item(), fpr_folded_at_5pct=(b > thr).float().mean().item(),
               tokens_standard=sum(t for _, t in std) / len(d), tokens_folded=sum(t for _, t in fold) / len(d))
    print(json.dumps(out, indent=1))
    (ROOT / "results" / f"probe_{name.split('/')[-1]}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
