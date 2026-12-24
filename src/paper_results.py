"""Numbers, tables and figure of the results section, so that the paper follows results/main. Called by src/paper_numbers.py.

Writes paper/values.tex (looked up in the text with \\res{key}; an unknown key stops LaTeX), paper/tables/*.tex and paper/figures/shift.pdf.
Needs results/main_summary.json (src/analyze.py) and results/review_analyses.json (src/review_analyses.py).
Keys: <detector>.<set>.<way>, with .ci for the interval; <group>.<set>.<way>.min and .max for the range over a group of detectors.
"""
import json
import re
from collections import Counter

import matplotlib
import numpy as np
import pyarrow.parquet as pq

from analyze import EXCLUDED, PLAIN
from human_filter import ROOT, SPECIAL
from informal import base as informal_base
from items import base
from report import NAMES, SEEN, runs

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

KEY = dict(zip(NAMES, ("mgpt", "qwen", "llama", "bino", "fakespot", "hc3", "xlmstd", "xlmboth", "debstd", "debboth", "surface")))
# Detectors that fold every text before scoring it (added after the results): one score per passage, whatever its spelling. Kept out of the ranges below.
FOLDALL = {"trained_xlm-roberta-base_folded": "xlmfold", "trained_mdeberta-v3-base_folded": "debfold"}
SURPRISE = {"Llama-3.2-3B": "llama", "Qwen3-1.7B-Base": "qwen", "mGPT-1.3B-azerbaijan": "mgpt"}
# Other scoring model and start token (src/gemma.py), added after the review. Not among the ten detectors, so kept out of the ranges below.
SCORING = {"binoculars_gemma-4-E2B_start": "binogem", "binoculars_gemma-4-E2B_plain": "binogemplain", "fast_gemma-4-E2B_start": "fastgem", "fast_gemma-4-E2B_plain": "fastgemplain",
           "fast_Llama-3.2-3B_start": "llamastart"}
LABEL = dict(mgpt="Fast-DetectGPT, mGPT", qwen="Fast-DetectGPT, Qwen3", llama="Fast-DetectGPT, Llama", bino="Binoculars, Qwen3", fakespot="Fakespot (English)",
             hc3="ChatGPT detector (English)", xlmstd="XLM-R, standard", xlmboth="XLM-R, both", debstd="mDeBERTa, standard", debboth="mDeBERTa, both", surface="Surface baseline")
ADDED = "\\added{}"  # the mark of analyses added after the results, defined in main.tex
EXTRA = dict(xlmfold="XLM-R, fold-all" + ADDED, debfold="mDeBERTa, fold-all" + ADDED, binogem="Binoculars, Gemma" + ADDED)  # not among the ten
ROWS = ("mgpt", "qwen", "llama", "bino", "binogem", "fakespot", "hc3", "xlmstd", "xlmboth", "debstd", "debboth", "surface")
ALL_ROWS = ROWS[:-1] + ("xlmfold", "debfold", "surface")
GROUPS = dict(zs=("mgpt", "qwen", "llama", "bino"), en=("fakespot", "hc3"), std=("xlmstd", "debstd"), both=("xlmboth", "debboth"),
              trained=("xlmstd", "xlmboth", "debstd", "debboth"), all=tuple(LABEL)[:-1])
GROUPS["own"] = GROUPS["zs"] + GROUPS["trained"]  # all but the English detectors
SETS = {"machine all": "machine", "human web": "web", "human matched": "matched", "human wiki": "wiki", "human natural": "natural", "plain all": "plainall",
        "plain, letters left out": "plain", "machine anthropic/claude-sonnet-5@default": "claude", "machine google/gemini-3-flash-preview": "gemflash",
        "machine google/gemini-3.1-flash-lite-preview": "gemlite", "machine openai/gpt-5.4-nano-2026-03-17": "nano", "machine openai/gpt-oss-120b": "oss"}
WAY = {"standard": "standard", "folded": "folded", "folded, own threshold": "own", "restored": "restored", "typed": "typed", "typed, own threshold": "own"}
BREAKS = ("fakespot", "xlmstd", "surface")  # a thin line before these rows
V = {}  # key -> number


def text(x, digits=1):
    s = f"{x:.{digits}f}"
    return ("$-$" + s[1:] if float(s) else s[1:]) if s.startswith("-") else s


def put(key, v, scale=100):
    V[key] = scale * v[0]
    V[key + ".ci"] = "[" + ", ".join(text(scale * x) for x in v[1:]) + "]"
    if not any(v) and not {"gap", "change"} & set(key.split(".")):  # nothing was flagged in any draw: the bootstrap gives no interval (Section 5.3)
        V[key + ".ci"] = "[--]"


def from_summary(path, before, names=KEY | FOLDALL):
    S = json.loads(path.read_text())
    for name, d in names.items():
        if name not in S:
            continue
        for level, p in (("0.95", before), ("0.99", before + "one.")):
            for k, v in S[name][level]["rates"].items():
                s, w = k.split(" | ")
                if s in SETS:
                    put(f"{p}{d}.{SETS[s]}.{WAY[w]}", v)
            c = S[name][level]["changes"]
            put(f"{p}{d}.gap.standard", c["natural typed minus matched folded"])
            put(f"{p}{d}.gap.own", c["natural typed, own threshold minus matched folded, own threshold"])
            for g in ("web", "matched", "wiki"):
                put(f"{p}{d}.change.{g}", c[f"human {g} | folded minus standard"])
            put(f"{p}{d}.change.fold", c["machine all | folded minus standard"])
            put(f"{p}{d}.change.restore", c["machine all | restored minus standard"])
        for s, a in S[name]["auroc"].items():
            V[f"{before}{d}.auroc.{s}"] = a


def habits():
    """Exploratory: natural test passages with habits that folding by rule does not imitate (sh, ch, gh, or w at least twice)."""
    natural = [r for r in base() if r["group"] == "natural" and r["cls"] == "human" and r["part"] == "test" and r["id"] not in EXCLUDED]
    return {r["id"]: bool(re.search("sh|ch|gh", r["text"].lower())) or r["text"].lower().count("w") > 1 for r in natural}


def cut(rows, spelling, level=0.95):
    s = np.sort([r["score"] for r in rows if r["part"] == "calibration" and r["group"] != "natural" and r["spelling"] == spelling])
    return s[int(np.ceil(level * len(s))) - 1]


def from_scores():
    """Subsets, single seeds, own cut-offs and score shifts, from the scores themselves."""
    human = lambda s: lambda r: r["cls"] == "human" and r["part"] == "test" and r["group"] != "natural" and r["spelling"] == s
    natural = lambda s: lambda r: r["cls"] == "human" and r["part"] == "test" and r["group"] == "natural" and r["spelling"] == s
    machine = lambda s: lambda r: r["cls"] == "machine" and r["part"] == "test" and r["spelling"] == s
    data = {d: [[r for r in x if r["id"] not in EXCLUDED] for x in runs(n)] for n, d in KEY.items()}
    form, limit = {r["key"]: r["score"] for r in data["surface"][0]}, cut(data["surface"][0], "standard")
    subset = dict(seen=lambda r: any(m in r["model"] for m in SEEN), unseen=lambda r: not any(m in r["model"] for m in SEEN), topic=lambda r: r["style"] == "topic",
                  cont=lambda r: r["style"] == "continue", missed=lambda r: form[r["key"]] <= limit)
    positions, habit = {}, habits()
    V["count.habit.yes"], V["count.habit.no"] = (str(sum(h == x for h in habit.values())) for x in (True, False))
    for d, R in data.items():
        std, own = [cut(x, "standard") for x in R], [cut(x, "folded") for x in R]
        share = lambda f, limits: [100 * np.mean([r["score"] > t for r in x if f(r)]) for x, t in zip(R, limits)]
        for s in ("standard", "folded"):
            for name, f in subset.items():
                V[f"{d}.{name}.{s}"] = np.mean(share(lambda r: machine(s)(r) and f(r), std))
        # The same rates as src/analyze.py, computed a second way.
        for key, v in ((f"{d}.machine.standard", share(machine("standard"), std)), (f"{d}.machine.folded", share(machine("folded"), std)), (f"{d}.machine.own", share(machine("folded"), own)),
                       (f"{d}.natural.own", share(natural("typed"), own)), (f"{d}.machine.restored", share(machine("restored"), std))):
            assert abs(np.mean(v) - V[key]) < 0.06, (key, v, V[key])
            V[key + ".seedmin"], V[key + ".seedmax"] = min(v), max(v)
        for name, x in (("yes", True), ("no", False)):
            V[f"{d}.habit.{name}"] = np.mean(share(lambda r: natural("typed")(r) and habit[r["id"]] == x, own))
        if d in GROUPS["en"]:
            for name, f in dict(human=human("standard"), humanfolded=human("folded"), natural=natural("typed"), machine=machine("standard"), machinefolded=machine("folded")).items():
                V[f"{d}.cutoff.{name}"] = share(f, [0] * len(R))[0]
        rows = {"Human, standard": human("standard"), "Human, folded": human("folded"), "Human, typed": natural("typed"), "Machine, standard": machine("standard"),
                "Machine, folded": machine("folded"), "Machine, restored": machine("restored")}
        unit = [np.std([r["score"] for r in x if human("standard")(r)]) for x in R]
        positions[d] = {k: np.concatenate([[(r["score"] - t) / u for r in x if f(r)] for x, t, u in zip(R, std, unit)]) for k, f in rows.items()}
        for c in ("Human", "Machine"):
            V[f"{d}.shift.{c.lower()}"] = positions[d][c + ", folded"].mean() - positions[d][c + ", standard"].mean()
    return positions


def fold_all():
    """Checks for the detectors that fold every text, and their range over seeds."""
    for n, d in FOLDALL.items():
        for w in ("folded", "own", "restored"):
            assert abs(V[f"{d}.machine.{w}"] - V[f"{d}.machine.standard"]) < 0.3, f"{d}: spelling should not matter, {w}"
        R = [[r for r in x if r["id"] not in EXCLUDED] for x in runs(n)]
        assert len(R) == 3
        limits = [cut(x, "standard") for x in R]
        for key, c, s, g in ((f"{d}.machine.standard", "machine", "standard", None), (f"{d}.natural.typed", "human", "typed", "natural"), (f"{d}.web.standard", "human", "standard", "web")):
            v = [100 * np.mean([r["score"] > t for r in x if r["cls"] == c and r["part"] == "test" and r["spelling"] == s and g in (None, r["group"])]) for x, t in zip(R, limits)]
            assert abs(np.mean(v) - V[key]) < 0.06, (key, v, V[key])
            V[key + ".seedmin"], V[key + ".seedmax"] = min(v), max(v)
    for e in ("machine.standard", "natural.typed", "web.standard", "matched.standard", "wiki.standard", "plain.typed", "one.machine.standard", "one.natural.typed"):
        pre, e = ("one.", e[4:]) if e.startswith("one.") else ("", e)
        v = [V[f"{pre}{d}.{e}"] for d in FOLDALL.values()]
        V[f"{pre}foldall.{e}.min"], V[f"{pre}foldall.{e}.max"] = min(v), max(v)
    V["repaired.min"] = min(V["repaired.min"], V["foldall.machine.standard.min"])
    assert V["foldall.natural.typed.max"] < 1, "the abstract says fewer than 1%"


def repairs():
    """One row per repair for the two trained models: machine text without the letters, natural and web passages, machine text in standard spelling."""
    lines = ["% Written by src/paper_results.py; do not edit.", "\\begin{tabular}{llrrrr}", "\\toprule",
             " & & \\multicolumn{2}{c}{Machine text caught} & \\multicolumn{2}{c}{Human text flagged} \\\\\n\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\nModel & Repair & Folded & Standard & Natural & Web, folded \\\\", "\\midrule"]
    for model, a, b, c in (("XLM-R", "xlmstd", "xlmboth", "xlmfold"), ("mDeBERTa", "debstd", "debboth", "debfold")):
        rows = (("No repair", a, "folded", "typed", "folded"), ("Threshold from folded text", a, "own", "own", "own"), ("Threshold from natural text" + ADDED, a, None, None, None), ("Restoration", a, "restored", "restored", "restored"),
                ("Both spellings in training", b, "folded", "typed", "folded"), ("Folding every text" + ADDED, c, "folded", "typed", "folded"))
        for i, (label, d, m, n, h) in enumerate(rows):
            cells = [f"{d}.machine.{m}", f"{d}.machine.standard", f"{d}.natural.{n}", f"{d}.web.{h}"] if m else [f"{d}.natcal.machine", f"{d}.machine.standard", f"{d}.natcal.natural", f"{d}.natcal.web"]
            lines.append(" & ".join([model if i == 0 else "", label] + [text(V[k]) + " " + V[k + ".ci"] for k in cells]) + " \\\\")
        lines += ["\\addlinespace"] if model == "XLM-R" else []
    (ROOT / "paper/tables/repairs.tex").write_text("\n".join(lines + ["\\bottomrule", "\\end{tabular}"]) + "\n")


def from_review():
    """Post hoc analyses of src/review_analyses.py. .ci as elsewhere, .ciseeds also re-draws the trainings, .cistrict in addition at the level 0.05/10."""
    S = json.loads((ROOT / "results/review_analyses.json").read_text())
    short = {"natural | typed": "natcal.natural", "machine | typed": "natcal.machine", "web | typed": "natcal.web", "plain | typed": "natcal.plain", "natural | rule": "again.natural",
             "machine | rule": "again.machine", "gap": "again.gap"}
    short |= {f"{a}, {b}": f"{c}.{a}" for b, c in (("same sites", "same"), ("ads", "ads"), ("not ads", "noads")) for a in ("natural", "matched", "gap")}
    for run, p in (("main", ""), ("main_first_run", "first."), ("both runs", "pooled.")):
        for n, d in (KEY | FOLDALL).items():
            r = S.get(f"{run} | {n}")
            for k, short_key in short.items() if r else ():
                if k not in r["rates"]:
                    continue
                x, key = r["rates"][k], f"{p}{d}.{short_key}"
                put(key, x["value"])
                V[key + ".ciseeds"], V[key + ".cistrict"] = ("[" + ", ".join(text(100 * u) for u in x[w]) + "]" for w in ("seeds", "strict"))
                V[key + ".seedmin"], V[key + ".seedmax"] = 100 * min(x["each"]), 100 * max(x["each"])
            if r and "auroc" in r and len(r["auroc"]) == 3:
                for i, a in enumerate(r["auroc"], 1):
                    V[f"{p}{d}.auroc.folded.seed{i}"] = a
                assert p or abs(np.mean(r["auroc"]) - V[f"{d}.auroc.folded"]) < 0.001
            if r and p != "pooled.":  # the same rates, computed a second way
                for a, b in (("again.natural", "natural.own"), ("again.machine", "machine.own"), ("again.gap", "gap.own")):
                    assert abs(V[f"{p}{d}.{a}"] - V[f"{p}{d}.{b}"]) < 0.02, (p, d, a)
    size = S["main | trained_xlm-roberta-base_standard"]["size"]
    for k, name in (("typed", "natcal"), ("natural", "natural"), ("matched", "matched"), ("natural, same sites", "same.natural"), ("matched, same sites", "same.matched"),
                    ("natural, ads", "ads.natural"), ("matched, ads", "ads.matched"), ("natural, not ads", "noads.natural"), ("matched, not ads", "noads.matched")):
        V[f"count.{name}"], V[f"count.{name}.sites"] = map(str, size[k])
    for g in ("zs", "both"):
        for e in ("natcal.natural", "natcal.machine", "natcal.web"):
            v = [V[f"{d}.{e}"] for d in GROUPS[g]]
            V[f"{g}.{e}.min"], V[f"{g}.{e}.max"] = min(v), max(v)
    V["std.restored.high"] = max(float(V[f"{d}.natural.restored.ci"].strip("[]").split(", ")[1]) for d in GROUPS["std"])
    # Share of alarms that hit a person if one text in ten is written by a machine; in the standard case the intended 5% of people are flagged.
    for key, caught, flagged in (("base.standard", V["xlmstd.machine.standard"], 5), ("base.own", V["xlmstd.machine.own"], V["xlmstd.natural.own"])):
        V[key] = f"{100 * 0.9 * flagged / (0.9 * flagged + 0.1 * caught):.0f}"
    # No event in n independent observations: exact upper limit of the two-sided 95% interval.
    V["zero.passages"], V["zero.sites"] = (100 * (1 - 0.025 ** (1 / n)) for n in size["natural"])


def from_mixed():
    """Mixed spelling (src/mixed.py) and the parts of the zero-shot scores (src/surprise.py), both added after the review."""
    M = json.loads((ROOT / "results/mixed.json").read_text())
    for n, d in (KEY | FOLDALL).items():
        for k, v in M[n]["rates"].items() if n in M else ():
            put(f"{d}.mix.{k}", v)
    for k, (passages, sites) in M["trained_xlm-roberta-base_standard"]["size"].items():
        V[f"count.mix.{k}"], V[f"count.mix.{k}.sites"] = str(passages), str(sites)
    # Passages with some ə: share of the words with a special letter that fall within the best 50 consecutive words of 100, median.
    near = []
    for r in pq.read_table(ROOT / "data/human/mixed.parquet").to_pylist():
        w = [any(c in SPECIAL for c in x) for x in r["text"].split()]
        if r["schwa"]:
            near.append(max(sum(w[i:i + 50]) for i in range(len(w) - 49)) / sum(w))
    V["mix.window"] = f"{100 * np.median(near):.0f}"
    for m, d in SURPRISE.items():
        rows = [json.loads(x) for x in open(ROOT / f"results/surprise_{m}.jsonl", encoding="utf8")]
        both, rng, drawn = {}, np.random.default_rng(22), {}
        for r in rows:
            if r["id"] not in EXCLUDED:
                both.setdefault((r["cls"], r["id"], r["model"], r["style"], r["host"] if r["cls"] == "human" and r["group"] != "wiki" else r["id"]), {})[r["spelling"]] = r
        for c in ("human", "machine"):
            pairs = [(k[4], x["standard"], x["folded"]) for k, x in both.items() if k[0] == c]
            for what in ("observed", "expected"):
                for n, s in enumerate(("standard", "folded"), 1):
                    V[f"{d}.surprise.{c}.{what}.{s}"] = text(np.mean([p[n][what] for p in pairs]), 2)
            excess = np.array([[p[n]["observed"] - p[n]["expected"] for n in (1, 2)] for p in pairs])
            names = {x: k for k, x in enumerate(sorted({p[0] for p in pairs}, key=str))}
            place = np.array([names[p[0]] for p in pairs])
            w = np.c_[np.ones(len(names)), rng.multinomial(len(names), np.full(len(names), 1 / len(names)), 2000).T][place]
            drawn[c] = ((excess[:, 1] - excess[:, 0]) @ w) / w.sum(0)
            V[f"{d}.surprise.{c}.excess.standard"], V[f"{d}.surprise.{c}.excess.folded"] = (text(x, 2) for x in excess.mean(0))
        for c, x in dict(drawn, more=drawn["machine"] - drawn["human"]).items():
            V[f"{d}.surprise.{c}.rise"] = text(x[0], 2)
            V[f"{d}.surprise.{c}.rise.ci"] = "[" + ", ".join(text(q, 2) for q in np.quantile(x[1:], [0.025, 0.975])) + "]"


def from_informal():
    """Machine-written advertisements, comments and posts (src/informal.py), added after the review. Keys: <detector>.inf.<genre>.<style>.<spelling>.<threshold>."""
    S = json.loads((ROOT / "results/informal.json").read_text())
    for n, d in (KEY | FOLDALL | {"binoculars_gemma-4-E2B_start": "binogem"}).items():
        for k, v in S[n]["rates"].items():
            put(f"{d}.inf.{k}", v)
        for k, v in S[n]["auroc"].items():
            V[f"{d}.inf.{k}.auroc"] = v
    for k, (passages, subjects) in S["trained_xlm-roberta-base_standard"]["size"].items():
        V[f"count.inf.{k}"], V[f"count.inf.{k}.subjects"] = str(passages), str(subjects)
    kept = Counter((r["model"], r["style"]) for r in informal_base())
    for g, m in ((g, k.removeprefix("machine ")) for k, g in SETS.items() if k.startswith("machine ") and g != "machine"):
        V[f"count.inf.{g}"], V[f"count.inf.{g}.plain"] = str(kept[m, "informal"]), str(kept[m, "informalplain"])


def from_second():
    """Re-analyses after the second review (src/second_review.py). Keys: <detector>.inf2.<set>.<threshold>, thresholds natcal, natrest (from restored natural text) and one (99th percentile)."""
    S = json.loads((ROOT / "results/second_review.json").read_text())
    for n, d in (KEY | FOLDALL | {"binoculars_gemma-4-E2B_start": "binogem"}).items():
        x = S["informal"][n]
        for k, v in x["rates"].items():
            put(f"{d}.inf2.{k}", v)
        for k, v in x["auroc"].items():
            V[f"{d}.inf2.{k}.auroc"] = v
        for a, b in (("informal.standard.standard", "informal.standard.standard"), ("informal.folded.standard", "informal.folded.standard"), ("informal.folded.natcal", "informal.folded.natcal"),
                     ("plain.typed.standard", "informalplain.typed.standard"), ("plain.typed.natcal", "informalplain.typed.natcal")):  # the same rates, computed a second way
            assert abs(V[f"{d}.inf2.{a}"] - V[f"{d}.inf.all.{b}"]) < 0.02, (d, a)
    six, adapted, std = GROUPS["trained"] + tuple(FOLDALL.values()), GROUPS["both"] + tuple(FOLDALL.values()), GROUPS["std"]
    span = lambda key, v: V.update({key + ".min": min(v), key + ".max": max(v)})
    span("six.natrest", [V[f"{d}.inf2.informal.standard.natrest"] for d in six])
    span("six.natrest.web", [V[f"{d}.inf2.web.standard.natrest"] for d in six])
    span("six.natrest.natural", [V[f"{d}.inf2.natural.restored.natrest"] for d in six])
    span("six.one", [V[f"{d}.inf2.informal.standard.one"] for d in six])
    span("adapted.natcal", [V[f"{d}.inf2.informal.folded.natcal"] for d in adapted])
    span("adapted.natcal.web", [V[f"{d}.inf2.web.folded.natcal"] for d in adapted])
    span("adapted.natcal.plain", [V[f"{d}.inf2.plain.typed.natcal"] for d in adapted])
    span("adapted.plain", [V[f"{d}.inf2.plain.typed.standard"] for d in adapted])
    span("adapted.plain.auroc", [V[f"{d}.inf2.plain.typed.auroc"] for d in adapted])
    span("std.plain.natrest", [V[f"{d}.inf2.plain.restored.natrest"] for d in std])
    # After each detector's repair: restoration for the two trained on standard text, the text as written for the others.
    span("repaired.plain", [V[f"{d}.inf2.plain.restored.standard"] for d in std] + [V[f"{d}.inf2.plain.typed.standard"] for d in adapted])
    span("repaired.plain.new", [V[f"{d}.inf2.plain.restored.natrest"] for d in std] + [V[f"{d}.inf2.plain.typed.natcal"] for d in adapted])
    V["repaired.plain.missed.min"], V["repaired.plain.missed.max"] = 100 - V["repaired.plain.max"], 100 - V["repaired.plain.min"]
    main_natcal = {d: V[f"{d}.natcal.machine"] for d in adapted}
    # Share of the shortfall of informal against news-like text that disappears with the threshold from natural text.
    gone = lambda d, s, t: 100 * (1 - (V[f"{d}.inf2.news.{s}.{t}"] - V[f"{d}.inf2.informal.{s}.{t}"]) / (V[f"{d}.inf2.news.{s}.standard"] - V[f"{d}.inf2.informal.{s}.standard"]))
    for name, v in (("gone.standard", [gone(d, "standard", "natrest") for d in six]), ("gone.folded", [gone(d, "folded", "natcal") for d in adapted])):
        V[name + ".min"], V[name + ".max"] = f"{min(v):.0f}", f"{max(v):.0f}"
    span("short.standard", [V[f"{d}.machine.folded"] - V[f"{d}.inf2.informal.folded.standard"] for d in adapted])
    span("short.natcal", [main_natcal[d] - V[f"{d}.inf2.informal.folded.natcal"] for d in adapted])
    for n, d in (("trained_xlm-roberta-base_standard", "xlmstd"), ("trained_mdeberta-v3-base_both", "debboth")):
        assert abs(100 * S["strict"][n]["value"] - V[f"{d}.gap.own"]) < 0.02
        V[f"{d}.again.gap.cistrict"] = "[" + ", ".join(text(100 * u) for u in S["strict"][n]["strict"]) + "]"  # 20,000 draws in place of 2,000
    for k, v in S["wiki"].items():
        put(f"fakespot.folded.{k}", v)
    key = dict(KEY, **{"binoculars_gemma-4-E2B_start": "binogem"})
    for n, x in S["tokens"].items():
        for k, v in x.items():
            V[f"{key[n]}.tokens.{k}"] = f"{v:.0f}"
        for c in ("human", "machine"):
            V[f"{key[n]}.tokens.{c}.change"] = f"{100 * (x[f'{c}.folded'] / x[f'{c}.standard'] - 1):+.0f}".replace("-", "$-$")
    per_passage = [float(V[f"{d}.surprise.{c}.observed.folded"]) * S["tokens"][n][f"{c}.folded"] / float(V[f"{d}.surprise.{c}.observed.standard"]) / S["tokens"][n][f"{c}.standard"]
                   for m, d in SURPRISE.items() for n in [f"fast_{m}"] for c in ("human", "machine")]
    V["surprise.passage.min"], V["surprise.passage.max"] = min(per_passage), max(per_passage)
    D = S["digraphs"]
    V["count.digraph"], V["count.digraph.all"] = str(D["three"]), str(D["passages"])
    for n, d in (("trained_xlm-roberta-base_standard", "xlmstd"), ("trained_mdeberta-v3-base_standard", "debstd")):
        V[f"{d}.digraph.three"], V[f"{d}.digraph.fewer"] = (100 * D[f"{n}.{k}"][0] for k in ("three", "fewer"))
        for k in ("personal", "literary", "expository", "difference"):
            put(f"{d}.genre.{k}", S["genres"][f"{n}.{k}"])
    for k in ("personal", "literary", "expository"):
        V[f"count.genre.{k}"] = str(S["genres"][k])
    tie = {w: max(100 * (b - a) for x in S["ties"].values() for k, (a, b) in x["rates"].items() if k.endswith("." + w)) for w in ("standard", "own", "natcal")}
    V["tie.standard"], V["tie.own"] = tie["standard"], tie["own"]
    V["tie.natcal"] = max(tie["natcal"], *(100 * (x["ties"][k] - x["rates"][k][0]) for x in S["informal"].values() for k in x["ties"]))
    R = [r for r in map(json.loads, open(ROOT / "results/gemma/binoculars_gemma-4-E2B_start.jsonl", encoding="utf8")) if r["id"] not in EXCLUDED and r["part"] == "test"]
    score = lambda c, s: np.array([r["score"] for r in R if r["cls"] == c and r["spelling"] == s and not (c == "human" and r["group"] == "natural")])
    for c in ("human", "machine"):
        V[f"binogem.shift.{c}"] = (score(c, "folded").mean() - score(c, "standard").mean()) / score("human", "standard").std()


def informal_ranges():
    """Ranges over the six detectors we trained and over those that are adapted to letterless text; called when all values are known."""
    six, adapted = GROUPS["trained"] + tuple(FOLDALL.values()), GROUPS["both"] + tuple(FOLDALL.values())
    for name, group, keys in (("sixtrained", six, ("inf.all.informal.standard.standard", "machine.standard")), ("foldall", tuple(FOLDALL.values()), ("inf.all.informal.folded.standard",))):
        for k in keys:
            v = [V[f"{d}.{k}"] for d in group]
            V[f"{name}.{k}.min"], V[f"{name}.{k}.max"] = min(v), max(v)
    V["sixtrained.inf.plain.best"] = max([V[f"{d}.inf.all.informalplain.restored.standard"] for d in GROUPS["std"]] + [V[f"{d}.inf.all.informalplain.typed.standard"] for d in adapted])
    for name, k in (("auroc", "inf.all.informal.folded.auroc"), ("natcal", "inf.all.informal.folded.natcal"), ("natural", "inf.all.natural.typed.natcal")):
        v = [V[f"{d}.{k}"] for d in adapted]
        V[f"adapted.inf.{name}.min"], V[f"adapted.inf.{name}.max"] = min(v), max(v)


def surface_cues():
    """AUROC of single surface features between human (web, matched, wiki) and machine test passages in standard spelling."""
    from sklearn.metrics import roc_auc_score
    from pilot_analyze import surface
    rows = [r for r in base() if r["part"] == "test" and r["id"] not in EXCLUDED and not (r["cls"] == "human" and r["group"] == "natural")]
    x, y = surface([r["text"] for r in rows]), np.array([r["cls"] == "machine" for r in rows])
    power = [max(a, 1 - a) for a in (roc_auc_score(y, c) for c in x.T)]
    assert int(np.argmax(power)) == 12, "the text names capitals as the strongest cue"
    for j, name in ((12, "capitals"), (11, "digits")):
        V[f"cue.{name}.auroc"], V[f"cue.{name}.human"], V[f"cue.{name}.machine"] = power[j], x[~y, j].mean(), x[y, j].mean()


def same_sites():
    """Natural against folded matched passages at the threshold from folded text, within sites and genres."""
    lines = ["% Written by src/paper_results.py; do not edit.", "\\begin{tabular}{lrrrrrrrr}", "\\toprule",
             " & \\multicolumn{2}{c}{Passages} & \\multicolumn{3}{c}{XLM-R, standard} & \\multicolumn{3}{c}{mDeBERTa, standard} \\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){4-6}\\cmidrule(lr){7-9}\n"
             "Test passages & Nat. & Fold. & Nat. & Fold. & Difference & Nat. & Fold. & Difference \\\\", "\\midrule"]
    for label, part in (("All", None), (f"The {V['count.same.natural.sites']} sites with both kinds", "same"), ("Classified ads", "ads"), ("All but classified ads", "noads")):
        cells = [V[f"count.{part + '.' if part else ''}{g}"] for g in ("natural", "matched")]
        for d in GROUPS["std"]:
            a, b, c = (f"{d}.{part}.{g}" for g in ("natural", "matched", "gap")) if part else (f"{d}.natural.own", f"{d}.matched.own", f"{d}.again.gap")
            cells += [text(V[a]), text(V[b]), text(V[c]) + " " + V[c + ".ci"]]
        lines.append(" & ".join([label] + cells) + " \\\\")
    (ROOT / "paper/tables/samesites.tex").write_text("\n".join(lines + ["\\bottomrule", "\\end{tabular}"]) + "\n")


def seed_table():
    """Lowest and highest value over the three seeds of every trained detector, in both training runs."""
    first = {}
    for n, d in KEY.items():
        if d not in GROUPS["trained"]:
            continue
        R = [[r for r in map(json.loads, open(p, encoding="utf8")) if r["id"] not in EXCLUDED] for p in sorted((ROOT / "results/main_first_run").glob(f"{n}_[123].jsonl"))]
        for key, c, s, own in (("machine.standard", "machine", "standard", 0), ("machine.folded", "machine", "folded", 0), ("machine.own", "machine", "folded", 1), ("machine.restored", "machine", "restored", 0),
                               ("natural.own", "human", "typed", 1)):
            limits = [cut(x, "folded" if own else "standard") for x in R]
            v = [100 * np.mean([r["score"] > t for r in x if r["cls"] == c and r["part"] == "test" and r["spelling"] == s]) for x, t in zip(R, limits)]
            assert abs(np.mean(v) - V[f"first.{d}.{key}"]) < 0.06, (d, key, v)
            first[f"{d}.{key}"] = v
    lines = ["% Written by src/paper_results.py; do not edit.", "\\begin{tabular}{llrrrrrr}", "\\toprule",
             " & & \\multicolumn{4}{c}{Machine text caught} & Natural flagged & AUROC \\\\\n\\cmidrule(lr){3-6}\nDetector & Run & Standard & Folded & Thr.\\ folded & Restored & Thr.\\ folded & Folded \\\\", "\\midrule"]
    keys = ("machine.standard", "machine.folded", "machine.own", "machine.restored", "natural.own")
    for d in GROUPS["trained"]:
        for run in ("reported", "first"):
            p = "" if run == "reported" else "first."
            if p:
                for k in keys:
                    V[f"first.{d}.{k}.seedmin"], V[f"first.{d}.{k}.seedmax"] = min(first[f"{d}.{k}"]), max(first[f"{d}.{k}"])
            a = [V[f"{p}{d}.auroc.folded.seed{i}"] for i in (1, 2, 3)]
            cells = [f"{V[f'{p}{d}.{k}.seedmin']:.1f}--{V[f'{p}{d}.{k}.seedmax']:.1f}" for k in keys] + [f"{min(a):.3f}--{max(a):.3f}"]
            lines.append(" & ".join([LABEL[d] if not p else "", run] + cells) + " \\\\")
    (ROOT / "paper/tables/seeds.tex").write_text("\n".join(lines + ["\\bottomrule", "\\end{tabular}"]) + "\n")


def ranges():
    for p in ("", "one."):
        ends = {k[len(p):].split(".", 1)[1] for k in V if k.startswith(p) and k[len(p):].split(".")[0] in LABEL and not isinstance(V[k], str)}
        for g, members in GROUPS.items():
            for e in ends:
                v = [V[f"{p}{m}.{e}"] for m in members if f"{p}{m}.{e}" in V]
                if len(v) == len(members):
                    V[f"{p}{g}.{e}.min"], V[f"{p}{g}.{e}.max"] = min(v), max(v)
    worst = max((V[f"{d}.change.{g}"], d, g) for d in GROUPS["all"] for g in ("web", "matched", "wiki"))
    assert worst[1:] == ("fakespot", "wiki"), f"the text names Fakespot on wiki as the largest rise after folding, now it is {worst}"
    V["repaired.min"] = min(V["std.machine.restored.min"], V["both.machine.folded.min"])
    assert max(V["std.natural.restored.max"], V["both.natural.typed.max"]) < 1, "the abstract says fewer than 1%"
    assert all(V[f"{d}.shift.machine"] < V[f"{d}.shift.human"] < 0 for d in ("mgpt", "qwen", "llama", "bino")), "the discussion says that folding lowers zero-shot scores, and those of machine text more"
    V["zs.missed.restored"] = 100 - V["zs.machine.restored.max"]
    V["zs.anyhuman.folded.max"] = max(V[f"zs.{s}.max"] for s in ("web.folded", "matched.folded", "wiki.folded", "natural.typed"))
    assert not any(V[f"hc3.cutoff.{s}"] for s in ("human", "humanfolded", "natural", "machine", "machinefolded")), "the text says that it never calls a passage machine-written"


def table(name, head, columns, ci=True, digits=1, only=LABEL):
    lines = [f"\\begin{{tabular}}{{l{'r' * len(columns)}}}", "\\toprule", head + " \\\\", "\\midrule"]
    for d in only:
        if d in BREAKS and d != next(iter(only)):
            lines.append("\\addlinespace")
        lines.append(" & ".join([(LABEL | EXTRA)[d]] + [text(V[f"{p}{d}.{c}"], 3 if 'auroc' in c else digits) + (" " + V[f"{p}{d}.{c}.ci"] if ci else "") for p, c in (("", x) if isinstance(x, str) else x for x in columns)]) + " \\\\")
    (ROOT / f"paper/tables/{name}.tex").write_text("\n".join(["% Written by src/paper_results.py; do not edit."] + lines + ["\\bottomrule", "\\end{tabular}"]) + "\n")


def tables():
    table("caught", "Detector & Standard & Folded & Folded, thr.\\ folded & Restored", ["machine." + w for w in ("standard", "folded", "own", "restored")], only=ROWS)
    table("natural", "Detector & As typed & Thr.\\ folded & Restored & Difference", ["natural.typed", "natural.own", "natural.restored", "gap.own"], only=ROWS)
    table("plain", "Detector & As written & Thr.\\ folded & Restored", ["plain." + w for w in ("typed", "own", "restored")], only=ALL_ROWS)
    table("mixed", " & Machine & \\multicolumn{4}{c}{People's mixed passages} \\\\\n\\cmidrule(lr){2-2}\\cmidrule(lr){3-6}\nDetector & No \\schwa{} & As typed & No \\schwa{} & Folded & Restored",
          ["mix.machine.schwa", "mix.mixed.typed", "mix.none.typed", "mix.mixed.folded", "mix.mixed.restored"], only=GROUPS["all"])
    table("informal", only=ALL_ROWS, head=" & \\multicolumn{3}{c}{Written with all letters} & \\multicolumn{2}{c}{Written without them} \\\\\n\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}\nDetector & Standard & Folded & Restored & As written & Restored",
          columns=[f"inf.all.{k}.standard" for k in ("informal.standard", "informal.folded", "informal.restored", "informalplain.typed", "informalplain.restored")])
    lines = ["% Written by src/paper_results.py; do not edit.", "\\begin{tabular}{lrrrrrrrr}", "\\toprule",
             " & \\multicolumn{2}{c}{With all letters} & \\multicolumn{2}{c}{Without them} & \\multicolumn{2}{c}{Flagged} & \\multicolumn{2}{c}{AUROC} \\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}\n"
             "Detector & Standard & Folded & As written & Restored & Nat. & Web & Fold. & Writ. \\\\", "\\midrule"]
    for d in (d for d in ALL_ROWS if d not in GROUPS["en"]):
        cells = [text(V[k]) + " " + V[k + ".ci"] for k in (f"{d}.inf2.{x}" for x in ("informal.standard.natrest", "informal.folded.natcal", "plain.typed.natcal", "plain.restored.natrest"))]
        cells += [text(V[f"{d}.inf2.{k}"]) for k in ("natural.typed.natcal", "web.folded.natcal")] + [text(V[f"{d}.inf2.{k}.auroc"], 3) for k in ("informal.folded", "plain.typed")]
        lines += (["\\addlinespace"] if d in BREAKS + ("xlmstd",) else []) + [" & ".join([(LABEL | EXTRA)[d]] + cells) + " \\\\"]
    (ROOT / "paper/tables/informalthr.tex").write_text("\n".join(lines + ["\\bottomrule", "\\end{tabular}"]) + "\n")
    lines = ["% Written by src/paper_results.py; do not edit.", "\\begin{tabular}{lrrrrrr}", "\\toprule",
             " & \\multicolumn{3}{c}{Human passages} & \\multicolumn{3}{c}{Machine passages} \\\\\n\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\nTokenizer of & Standard & Folded & Change & Standard & Folded & Change \\\\", "\\midrule"]
    for d, name in (("xlmstd", "XLM-R"), ("debstd", "mDeBERTa"), ("mgpt", "mGPT"), ("qwen", "Qwen3"), ("llama", "Llama"), ("binogem", "Gemma")):
        lines.append(" & ".join([name] + [V[f"{d}.tokens.{c}.{k}"] + ("\\%" if k == "change" else "") for c in ("human", "machine") for k in ("standard", "folded", "change")]) + " \\\\")
    (ROOT / "paper/tables/tokens.tex").write_text("\n".join(lines + ["\\bottomrule", "\\end{tabular}"]) + "\n")
    lines = ["% Written by src/paper_results.py; do not edit.", "\\begin{tabular}{llrrrrrrr}", "\\toprule",
             " & & \\multicolumn{2}{c}{Observed} & \\multicolumn{2}{c}{Expected} & \\multicolumn{3}{c}{Observed minus expected} \\\\\n\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-9}\n"
             "Scoring model & Text & Standard & Folded & Standard & Folded & Standard & Folded & Rise \\\\", "\\midrule"]
    for d in SURPRISE.values():
        for c in ("human", "machine"):
            cells = [V[f"{d}.surprise.{c}.{a}.{b}"] for a in ("observed", "expected", "excess") for b in ("standard", "folded")]
            lines.append(" & ".join([LABEL[d].split(", ")[1] if c == "human" else "", c] + cells + [V[f"{d}.surprise.{c}.rise"] + " " + V[f"{d}.surprise.{c}.rise.ci"]]) + " \\\\")
    (ROOT / "paper/tables/surprise.tex").write_text("\n".join(lines + ["\\bottomrule", "\\end{tabular}"]) + "\n")
    lines = ["% Written by src/paper_results.py; do not edit.", "\\begin{tabular}{llrrrrrr}", "\\toprule",
             " & Start & \\multicolumn{4}{c}{Machine text caught} & \\multicolumn{2}{c}{Natural text flagged} \\\\\n\\cmidrule(lr){3-6}\\cmidrule(lr){7-8}\n"
             "Score & token & Standard & Folded & Thr.\\ folded & Restored & As typed & Thr.\\ folded \\\\", "\\midrule"]
    for label, pair in (("Binoculars, Gemma", ("binogem", "binogemplain")), ("Fast-DetectGPT, Gemma", ("fastgem", "fastgemplain")), ("Fast-DetectGPT, Llama", ("llamastart", "llama"))):
        for d, token in zip(pair, ("yes", "no")):
            cells = [f"{d}.{k}" for k in ("machine.standard", "machine.folded", "machine.own", "machine.restored", "natural.typed", "natural.own")]
            lines.append(" & ".join([label if token == "yes" else "", token] + [text(V[k]) + " " + V[k + ".ci"] for k in cells]) + " \\\\")
    (ROOT / "paper/tables/scoring.tex").write_text("\n".join(lines + ["\\bottomrule", "\\end{tabular}"]) + "\n")
    lines = ["% Written by src/paper_results.py; do not edit.", "\\begin{tabular}{lrrrr}", "\\toprule", "Machine text caught & Standard & Folded & Folded, thr.\\ folded & Restored \\\\", "\\midrule"]
    for part, ways in (("machine", ("standard", "folded", "own", "restored")), ("natural", ("typed", "own", "restored"))):
        if part == "natural":
            lines += ["\\midrule", "Natural text flagged & As typed & Thr.\\ folded & Restored & \\\\", "\\midrule"]
        for d in ROWS:
            cells = [text(V[f"one.{d}.{part}.{w}"]) + " " + V[f"one.{d}.{part}.{w}.ci"] for w in ways] + [""] * (4 - len(ways))
            lines += (["\\addlinespace"] if d in BREAKS else []) + [" & ".join([(LABEL | EXTRA)[d]] + cells) + " \\\\"]
    (ROOT / "paper/tables/onepercent.tex").write_text("\n".join(lines + ["\\bottomrule", "\\end{tabular}"]) + "\n")
    table("human", " & \\multicolumn{4}{c}{Web} & \\multicolumn{4}{c}{Matched} & \\multicolumn{4}{c}{Wiki} \\\\\n\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\\cmidrule(lr){10-13}\n"
          "Detector" + " & St. & Fo. & Thr. & Re." * 3, [f"{g}.{w}" for g in ("web", "matched", "wiki") for w in ("standard", "folded", "own", "restored")], ci=False, only=ROWS)
    V["human.standard.high"] = max(float(V[f"{d}.{g}.standard.ci"].strip("[]").split(", ")[1]) for d in ROWS for g in ("web", "matched", "wiki"))
    gens = ("claude", "gemflash", "gemlite", "nano", "oss")
    table("generators", "".join(f" & \\multicolumn{{2}}{{c}}{{{g}}}" for g in ("Claude", "Gem. Flash", "Flash-Lite", "GPT nano", "gpt-oss")) + " \\\\\n"
          + "".join(f"\\cmidrule(lr){{{a}-{a + 1}}}" for a in range(2, 12, 2)) + "\nDetector" + " & St. & Fo." * 5, [f"{g}.{w}" for g in gens for w in ("standard", "folded")], ci=False, only=ROWS)
    table("auroc", " & \\multicolumn{3}{c}{AUROC} & \\multicolumn{2}{c}{Mean shift by folding} \\\\\n\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}\nDetector & Standard & Folded & Restored & Human & Machine",
          ["auroc.standard", "auroc.folded", "auroc.restored", "shift.human", "shift.machine"], ci=False, digits=2, only=ROWS)


def figure(positions):
    plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral"], "font.size": 9, "pdf.fonttype": 42})
    ink, soft, colors = "#191919", "#666666", {"Human": "#257de0", "Machine": "#f47230"}
    fig, axes = plt.subplots(1, 3, figsize=(6.4, 2.35), sharey=True)
    for ax, d, title in zip(axes, ("llama", "xlmstd", "debstd"), ("Fast-DetectGPT, Llama", "XLM-R, trained on standard", "mDeBERTa, trained on standard")):
        ax.axvline(0, color=ink, lw=0.8, ls=(0, (4, 3)), zorder=1)
        for i, (name, x) in enumerate(positions[d].items()):
            y, c = -i - (0.5 if i > 2 else 0), colors[name.split(",")[0]]
            q = np.quantile(x, [0.05, 0.25, 0.5, 0.75, 0.95])
            ax.plot(q[[0, 4]], [y, y], color=c, lw=1.4, solid_capstyle="round", zorder=2)
            ax.plot(q[[1, 3]], [y, y], color=c, lw=5, solid_capstyle="butt", zorder=3)
            ax.plot(q[2], y, "o", ms=5, mfc="white", mec=c, mew=1.4, zorder=4)
        ax.set_title(title, fontsize=9, color=ink)
        ax.set_yticks([-i - (0.5 if i > 2 else 0) for i in range(6)], list(positions[d]))
        ax.tick_params(length=0, labelsize=8.5, labelcolor=ink)
        ax.tick_params(axis="x", labelcolor=soft)
        ax.grid(axis="x", color="#e6e6e6", lw=0.6)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
    axes[1].set_xlabel("Score minus threshold, in standard deviations of human scores", color=soft)
    fig.tight_layout(pad=0.4, w_pad=1.2)
    for suffix in ("pdf", "png"):
        fig.savefig(ROOT / f"paper/figures/shift.{suffix}", dpi=200, metadata={"CreationDate": None} if suffix == "pdf" else None)


def main():
    from_summary(ROOT / "results/main_summary.json", "")
    from_summary(ROOT / "results/main_first_run/main_summary.json", "first.")
    from_summary(ROOT / "results/gemma_summary.json", "", SCORING)
    positions = from_scores()
    from_mixed()
    from_informal()
    ranges()
    fold_all()
    from_review()
    informal_ranges()
    from_second()
    surface_cues()
    repairs()
    same_sites()
    seed_table()
    first = json.loads((ROOT / "results/main_first_run/main_summary.json").read_text())
    assert set(KEY) <= set(first), "first run is incomplete"
    tables()
    lines = ["% Written by src/paper_results.py; do not edit.", "\\makeatletter",
             "\\newcommand{\\res}[1]{\\@ifundefined{res@#1}{\\errmessage{No result #1}}{\\@nameuse{res@#1}}}"]
    for k, v in sorted(V.items()):
        lines.append(f"\\@namedef{{res@{k}}}{{{v if isinstance(v, str) else text(v, 3 if 'auroc' in k else 2 if 'shift' in k else 1)}}}")
    obeyed = {g: sum(k.removeprefix("machine ") == m for _, m in PLAIN) for k, g in SETS.items() if k.startswith("machine ") and g != "machine"}
    assert min(obeyed, key=obeyed.get) == "nano" and obeyed["gemflash"] == 100 and sum(obeyed.values()) == len(PLAIN), f"Section 6.5 names the extremes: {obeyed}"
    lines += [f"\\@namedef{{res@count.obeyed}}{{{len(PLAIN)}}}", f"\\@namedef{{res@count.obeyed.nano}}{{{obeyed['nano']}}}", "\\makeatother"]
    (ROOT / "paper/values.tex").write_text("\n".join(lines) + "\n")
    figure(positions)
    print(len(V), "result values")


if __name__ == "__main__":
    main()
