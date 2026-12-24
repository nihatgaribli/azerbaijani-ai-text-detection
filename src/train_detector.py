"""Phase 5 and 6: fine-tune a detector and score all texts with it. Higher = more machine-like (log-odds).

Training data: human web and matched passages of the train split, and one machine passage on each of the same topics, from three models.
  standard  passages as written
  both      each passage as written and folded by rule (fix c of the analysis plan)
  folded    each passage folded by rule; this detector also folds every text that it scores (item 11 of the later changes in the plan)
Fixed number of epochs; nothing is chosen by looking at calibration or test results.
The weights are kept in checkpoints/, so texts added later are scored without training again.
Usage: python src/train_detector.py <xlm-roberta-base | microsoft/mdeberta-v3-base> <standard|both|folded> <seed>
"""
import json
import random
import sys
import time

import pyarrow.parquet as pq
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from human_filter import OUT as HUMAN, ROOT
from items import items
from strip import standardize, strip

OUT, LENGTH, EPOCHS, BATCH, RATE = ROOT / "results/main", 384, 3, 16, 2e-5
MICRO = 4  # a batch is computed in parts of this size: mDeBERTa needs 9.4 GB for 16 texts at once, and the card has 8


def training_texts(spelling):
    human = {r["id"]: r for r in pq.read_table(HUMAN / "passages.parquet").to_pylist() if r["split"] == "train" and r["group"] != "natural"}
    machine = {r["id"]: r["machine"] for r in map(json.loads, open(ROOT / "data/machine/passages.jsonl", encoding="utf8"))
               if r["machine"] and r["style"] != "plain" and r["id"] in human}
    rows = [(standardize(human[i]["text"]), 0) for i in sorted(machine)] + [(standardize(machine[i]), 1) for i in sorted(machine)]
    folded = [(strip(t), y) for t, y in rows]
    return dict(standard=rows, both=rows + folded, folded=folded)[spelling]


def batches(rows, tok, size):
    for k in range(0, len(rows), size):
        yield tok([r[0] for r in rows[k:k + size]], truncation=True, max_length=LENGTH, padding=True, return_tensors="pt").to("cuda"), rows[k:k + size]


def train(name, spelling, seed, folder):
    t0 = time.time()
    random.seed(seed)
    torch.manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=2, dtype=torch.float32).cuda()
    rows = training_texts(spelling)
    # The two spellings double the data, so both conditions get the same number of updates.
    epochs = EPOCHS if spelling == "both" else 2 * EPOCHS
    steps = epochs * -(-len(rows) // BATCH)
    decay = [p for n, p in model.named_parameters() if p.ndim > 1]
    rest = [p for n, p in model.named_parameters() if p.ndim <= 1]
    opt = torch.optim.AdamW([dict(params=decay, weight_decay=0.01), dict(params=rest, weight_decay=0.0)], lr=RATE)
    plan = get_linear_schedule_with_warmup(opt, steps // 10, steps)
    model.train()
    for epoch in range(epochs):
        random.shuffle(rows)
        total = 0.0
        for k in range(0, len(rows), BATCH):
            batch = rows[k:k + BATCH]
            for enc, part in batches(batch, tok, MICRO):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(**enc).logits
                loss = torch.nn.functional.cross_entropy(logits.float(), torch.tensor([y for _, y in part], device="cuda"), reduction="sum")
                (loss / len(batch)).backward()
                total += loss.item()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            plan.step()
            opt.zero_grad(set_to_none=True)
        assert total == total, "loss is not a number"
        print(folder.name, f"epoch {epoch + 1} of {epochs}, loss {total / len(rows):.4f}, {time.time() - t0:.0f} s", flush=True)
    model.save_pretrained(folder.with_suffix(".tmp"))
    tok.save_pretrained(folder.with_suffix(".tmp"))
    folder.with_suffix(".tmp").rename(folder)
    print("trained", folder.name, len(rows), "texts", f"{time.time() - t0:.0f} s", flush=True)


def main(name, spelling, seed):
    out = OUT / f"trained_{name.split('/')[-1]}_{spelling}_{seed}.jsonl"
    folder = ROOT / "checkpoints" / out.stem
    if not folder.exists():
        assert not out.exists(), f"{out.name} comes from weights that were not kept; move it away first"
        train(name, spelling, int(seed), folder)
        torch.cuda.empty_cache()
    old = {json.loads(x)["key"] for x in open(out, encoding="utf8")} if out.exists() else set()
    todo = sorted(((strip(t) if spelling == "folded" else t, r) for r, t in items() if r["key"] not in old), key=lambda x: len(x[0]))
    if not todo:
        return print(out.name, "is complete")
    t0, tok = time.time(), AutoTokenizer.from_pretrained(folder)
    model = AutoModelForSequenceClassification.from_pretrained(folder, dtype=torch.float32).cuda().eval()
    lines = []
    with torch.no_grad():
        for enc, part in batches(todo, tok, 64):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(**enc).logits.double()
            for (_, r), s, n in zip(part, (logits[:, 1] - logits[:, 0]).tolist(), enc.attention_mask.sum(1).tolist()):
                lines.append(json.dumps(dict(r, score=s, tokens=n)) + "\n")
    with open(out, "a", encoding="utf8") as f:
        f.writelines(lines)
    print("done", out.name, len(todo), "scored", f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
