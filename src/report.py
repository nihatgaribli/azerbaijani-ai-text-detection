"""Phase 6: tables for the results report. Reads results/main_summary.json and results/main/*.jsonl, writes results/main_tables.md.

Beyond src/analyze.py: public detectors at their own cut-off, generators seen and not seen in training, topic and continuation prompts, range over
seeds, the effect of keeping passage 2332, and (exploratory) machine texts that the surface baseline misses.
"""
import json
import re

import numpy as np

from analyze import EXCLUDED
from human_filter import ROOT

SUMMARY = json.loads((ROOT / "results/main_summary.json").read_text())
NAMES = {"fast_mGPT-1.3B-azerbaijan": "Fast-DetectGPT, mGPT-1.3B-az", "fast_Qwen3-1.7B-Base": "Fast-DetectGPT, Qwen3-1.7B", "fast_Llama-3.2-3B": "Fast-DetectGPT, Llama-3.2-3B",
         "binoculars_Qwen3-1.7B-Base": "Binoculars, Qwen3-1.7B pair", "classifier_roberta-base-ai-text-detection-v1_70": "fakespot RoBERTa (English)",
         "classifier_chatgpt-detector-roberta_70": "ChatGPT-detector RoBERTa (English)", "trained_xlm-roberta-base_standard": "XLM-R, trained on standard",
         "trained_xlm-roberta-base_both": "XLM-R, trained on both", "trained_mdeberta-v3-base_standard": "mDeBERTa, trained on standard",
         "trained_mdeberta-v3-base_both": "mDeBERTa, trained on both", "trained_surface_standard": "Surface features"}
SEEN = ("flash-lite", "nano", "gpt-oss")
out = []


def table(title, head, rows):
    out.extend(["", f"## {title}", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def cell(v):
    return f"{100 * v[0]:.1f} [{100 * v[1]:.1f}, {100 * v[2]:.1f}]"


def runs(name):
    paths = sorted(p for p in (ROOT / "results/main").glob(f"{name}*.jsonl") if re.sub(r"_\d$", "", p.stem) == name or p.stem == name)
    return [[r for r in map(json.loads, open(p, encoding="utf8"))] for p in paths]


def limit(rows, level=0.95):
    s = np.sort([r["score"] for r in rows if r["part"] == "calibration" and r["group"] != "natural" and r["spelling"] == "standard" and r["id"] not in EXCLUDED])
    return s[int(np.ceil(level * len(s))) - 1]


def main():
    for level in ("0.95", "0.99"):
        r = {n: SUMMARY[n][level]["rates"] for n in NAMES}
        fpr = "5%" if level == "0.95" else "1%"
        table(f"Machine text caught, threshold at {fpr} of human calibration passages (%)", ["Detector", "Standard", "Folded", "Folded, own threshold", "Restored"],
              [[NAMES[n]] + [cell(r[n][f"machine all | {w}"]) for w in ("standard", "folded", "folded, own threshold", "restored")] for n in NAMES])
        for g in ("web", "matched", "wiki"):
            table(f"Human {g} passages flagged, {fpr} threshold (%)", ["Detector", "Standard", "Folded", "Folded, own threshold", "Restored"],
                  [[NAMES[n]] + [cell(r[n][f"human {g} | {w}"]) for w in ("standard", "folded", "folded, own threshold", "restored")] for n in NAMES])
        table(f"Human passages really typed without the letters, flagged, {fpr} threshold (%)", ["Detector", "As typed", "As typed, folded threshold", "Restored"],
              [[NAMES[n]] + [cell(r[n][f"human natural | {w}"]) for w in ("typed", "typed, own threshold", "restored")] for n in NAMES])
    table("Naturally typed minus rule-folded passages of the same sites, flagged (points, 5% threshold)", ["Detector", "Standard threshold", "Folded threshold"],
          [[NAMES[n]] + [cell(SUMMARY[n]["0.95"]["changes"][k]) for k in ("natural typed minus matched folded", "natural typed, own threshold minus matched folded, own threshold")] for n in NAMES])
    table("AUROC, human web + matched + wiki against machine", ["Detector", "Standard", "Folded", "Restored"], [[NAMES[n], *SUMMARY[n]["auroc"].values()] for n in NAMES])

    surface = {r["key"]: r["score"] for r in runs("trained_surface_standard")[0]}
    form = limit(runs("trained_surface_standard")[0])
    detail, seeds, own, kept = [], [], [], []
    for n in NAMES:
        R = runs(n)
        L = [limit(x) for x in R]

        def rate(keep, k=None):
            v = [np.mean([r["score"] > t for r in x if keep(r) and r["id"] not in EXCLUDED]) for x, t in zip(R, L)]
            return 100 * (np.mean(v) if k is None else v[k])

        test = lambda s, f=lambda r: True: lambda r: r["part"] == "test" and r["cls"] == "machine" and r["spelling"] == s and f(r)
        seen = lambda r: any(m in r["model"] for m in SEEN)
        missed = lambda r: surface[r["key"]] <= form
        detail.append([NAMES[n]] + [f"{rate(test(s, f)):.1f}" for f in (seen, lambda r: not seen(r), lambda r: r["style"] == "topic", lambda r: r["style"] == "continue", missed)
                                    for s in ("standard", "folded")])
        if len(R) > 1:
            seeds.append([NAMES[n]] + [", ".join(f"{rate(test(s), k):.1f}" for k in range(len(R))) for s in ("standard", "folded", "restored")])
        if n.startswith("classifier"):
            share = lambda f: f"{100 * np.mean([r['score'] > 0 for r in R[0] if f(r) and r['id'] not in EXCLUDED]):.1f}"
            human = lambda s, g: lambda r: r["cls"] == "human" and r["part"] == "test" and r["spelling"] == s and (r["group"] == "natural") == g
            own.append([NAMES[n], share(human("standard", False)), share(human("folded", False)), share(human("typed", True)), share(test("standard")), share(test("folded"))])
        nat = [[r["score"] > t for r in x if r["cls"] == "human" and r["part"] == "test" and r["spelling"] == "typed" and (r["id"] == 2332 or r["id"] not in EXCLUDED)] for x, t in zip(R, L)]
        kept.append([NAMES[n], f"{100 * SUMMARY[n]['0.95']['rates']['human natural | typed'][0]:.2f}", f"{100 * np.mean(nat):.2f}"])
    pairs = [f"{a}, {s}" for a in ("Seen generators", "Unseen generators", "Topic prompt", "Continuation prompt", "Missed by surface baseline") for s in ("standard", "folded")]
    table("Machine text caught by subset, 5% threshold (%)", ["Detector"] + pairs, detail)
    table("Range over seeds: machine text caught, 5% threshold (%)", ["Detector", "Standard", "Folded", "Restored"], seeds)
    table("Public detectors at their own cut-off: share called machine (%)", ["Detector", "Human standard", "Human folded", "Human naturally typed", "Machine standard", "Machine folded"], own)
    table("Effect of passage 2332: naturally typed passages flagged (%)", ["Detector", "Left out", "Kept"], kept)
    n = SUMMARY["fast_Llama-3.2-3B"]["0.95"]["n"]
    out.insert(0, "# P-020 result tables\n\nMade by src/report.py. Brackets: 95% bootstrap intervals (sites, topics and threshold re-drawn). Passages: " + ", ".join(f"{k} {v}" for k, v in n.items() if "/" not in k) + ".")
    (ROOT / "results/main_tables.md").write_text("\n".join(out) + "\n", encoding="utf8")
    print("\n".join(out[out.index("## Machine text caught by subset, 5% threshold (%)"):]))


if __name__ == "__main__":
    main()
