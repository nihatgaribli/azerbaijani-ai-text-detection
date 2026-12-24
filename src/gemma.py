"""Binoculars and Fast-DetectGPT with a larger scoring model than fits twice into 8 GB (notes/analysis_plan.md, item 16).

The observer runs first and its last hidden states are kept in a scratch folder; the performer runs second and the two are compared. Same formulas as
pilot_score.binoculars and score.fast. Texts of similar length are computed together. Finished parts are skipped.
Usage: python src/gemma.py observer|performer <observer> <performer> <start|plain> <scratch folder> [first n texts]
       python src/gemma.py alone <model> <model> <start|plain> - [first n texts]      (Fast-DetectGPT with one model, nothing kept)
       python src/gemma.py analyze
Writes results/gemma/{fast,binoculars}_<observer>_<start|plain>.jsonl; start = with the start token of the model, plain = without, as for the other scores.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow  # noqa: F401  (must be imported before torch on Windows)
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from human_filter import ROOT
from items import items

OUT, CHUNK, BATCH = ROOT / "results/gemma", 64, 8


def load(name):
    """Text part of the model on the graphics card; the large table of per-layer embeddings (Gemma) stays in main memory."""
    model, info = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, output_loading_info=True)
    lost = [k for k in info["missing_keys"] if "lm_head" not in k]
    assert not lost and not info["mismatched_keys"], (name, lost[:5])
    text = getattr(model.model, "language_model", model.model)
    for tower in ("vision_tower", "audio_tower", "embed_vision", "embed_audio"):
        if hasattr(model.model, tower):
            setattr(model.model, tower, None)
    table = getattr(text, "embed_tokens_per_layer", None)
    if table is not None:
        text.embed_tokens_per_layer = None
        text.cuda()

        class OnCpu(torch.nn.Module):
            def forward(self, ids):
                return table(ids.cpu()).cuda()

        text.embed_tokens_per_layer = OnCpu()
    else:
        text.cuda()
    model.lm_head.weight = text.embed_tokens.weight if model.config.get_text_config().tie_word_embeddings else torch.nn.Parameter(model.lm_head.weight.cuda())
    cap = getattr(model.config.get_text_config(), "final_logit_softcapping", None)
    print(name, f"on the card: {torch.cuda.memory_allocated() / 1e9:.2f} GB, soft cap {cap}", flush=True)
    return text.eval(), model.lm_head.weight, cap


def logits(hidden, weight, cap):
    x = (hidden @ weight.T).float()
    return x if cap is None else cap * torch.tanh(x / cap)


def encoded(name, start, first):
    tok = AutoTokenizer.from_pretrained(name)
    rows = [(r, tok(t, add_special_tokens=False).input_ids) for r, t in items()]
    rows = rows[::max(1, len(rows) // first)] if first else rows
    if start:
        assert tok.bos_token_id is not None
        rows = [(r, [tok.bos_token_id] + i) for r, i in rows]
    return sorted(rows, key=lambda x: (len(x[1]), x[0]["key"]))


@torch.no_grad()
def states(text, rows, batch):
    for k in range(0, len(rows), batch):
        part = rows[k:k + batch]
        n = max(len(i) for _, i in part)
        ids = torch.tensor([i + [0] * (n - len(i)) for _, i in part]).cuda()
        mask = torch.tensor([[1] * len(i) + [0] * (n - len(i)) for _, i in part]).cuda()
        h = text(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
        for j, (r, i) in enumerate(part):
            yield r, torch.tensor(i[1:]).cuda()[:, None], h[j, :len(i) - 1]


@torch.no_grad()
def main(step, observer, performer, start, scratch, first=0):
    OUT.mkdir(exist_ok=True)
    scratch = Path(scratch)
    if step != "alone":
        scratch.mkdir(parents=True, exist_ok=True)
    tail = f"{observer.split('/')[-1]}_{start}{'_test' if first else ''}"
    store, out = scratch / f"{tail}.bin", OUT / f"{'binoculars' if step == 'performer' else 'fast'}_{tail}.jsonl"
    if out.exists():
        return print(out.name, "is complete")
    rows, t0, lines, at, batch = encoded(observer, start == "start", int(first)), time.time(), [], 0, BATCH
    part = out.with_suffix(".part")  # alone: finished texts are kept, so that a stopped run goes on where it was
    if step == "alone":
        batch = 2
        torch.cuda.set_per_process_memory_fraction(0.86)  # unused memory is given back at this point instead of spilling into slow main memory
        lines = open(part, encoding="utf8").read().splitlines(keepends=True) if part.exists() else []
        lines = [x for x in lines if x.endswith("\n")]
        part.write_text("".join(lines), encoding="utf8")
        done = {json.loads(x)["key"] for x in lines}
        rows = [x for x in rows if x[0]["key"] not in done]
    total, width = sum(len(i) - 1 for _, i in rows), None
    print(step, tail, len(rows), "texts", total, "tokens", flush=True)
    text, weight, cap = load(performer if step == "performer" else observer)
    width = weight.shape[1]
    memory = None if step == "alone" else np.memmap(store, np.int16, "w+" if step == "observer" else "r", shape=(total, width))
    if step == "performer":
        from safetensors import safe_open
        from huggingface_hub import snapshot_download
        folder, head = Path(snapshot_download(observer, local_files_only=True)), None
        names = ("lm_head.weight", "model.language_model.embed_tokens.weight", "model.embed_tokens.weight")
        found = {}
        for p in folder.glob("*.safetensors"):
            with safe_open(p, "pt") as f:
                found |= {n: f.get_tensor(n) for n in names if n in f.keys()}
        head = next(found[n] for n in names if n in found).to(torch.bfloat16).cuda()
    for n, (r, target, h) in enumerate(states(text, rows, batch), 1):
        gap = var = nll = cross = 0.0
        if step == "observer":
            memory[at:at + len(h)] = h.view(torch.int16).cpu().numpy()
        elif step == "performer":
            seen = torch.from_numpy(np.array(memory[at:at + len(h)])).view(torch.bfloat16).cuda()
        for k in range(0, len(h), CHUNK):
            logp = logits(h[k:k + CHUNK], weight, cap).log_softmax(-1)
            hit = logp.gather(1, target[k:k + CHUNK]).sum()
            if step != "performer":
                p = logp.exp()
                mean = (p * logp).sum(-1)
                gap += (hit - mean.sum()).item()
                var += ((p * logp**2).sum(-1) - mean**2).sum().item()
            else:
                nll -= hit.item()
                cross -= (logits(seen[k:k + CHUNK], head, cap).softmax(-1) * logp).sum().item()
        at += len(h)
        lines.append(json.dumps(dict(r, score=-nll / cross if step == "performer" else gap / var**0.5, tokens=len(h) + 1)) + "\n")
        if step == "alone" and (n % 200 == 0 or n == len(rows)):
            with open(part, "a", encoding="utf8") as f:
                f.write("".join(lines[-(n % 200 or 200):]))
        if n % (500 if step == "alone" else 2000) == 0:
            print(n, "of", len(rows), f"{time.time() - t0:.0f} s", flush=True)
    assert at == total
    out.write_text("".join(lines), encoding="utf8")
    part.unlink(missing_ok=True)
    print("done", out.name, f"{time.time() - t0:.0f} s, most memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)


def analyze():
    from analyze import EXCLUDED, analyze as rates, auroc
    summary = {}
    for p in sorted(OUT.glob("*.jsonl")):
        if p.stem.endswith("_test"):
            continue
        runs = [{r["key"]: r for r in map(json.loads, open(p, encoding="utf8")) if r["id"] not in EXCLUDED}]
        summary[p.stem] = dict(seeds=1, auroc=auroc(runs))
        for level in (0.95, 0.99):
            summary[p.stem][str(level)] = rates(runs, level, np.random.default_rng(20))
            print(f"\n## {p.stem} at {level}, AUROC {summary[p.stem]['auroc']}")
            for k, v in summary[p.stem][str(level)]["rates"].items():
                if k.startswith(("human", "machine all", "plain, letters")):
                    print(f"  {k:46} {100 * v[0]:5.1f} [{100 * v[1]:.1f}, {100 * v[2]:.1f}]")
    (ROOT / "results/gemma_summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    analyze() if sys.argv[1] == "analyze" else main(*sys.argv[1:])
