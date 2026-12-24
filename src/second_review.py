"""Re-analyses of existing scores after the second (simulated) review, 2026-12-24. All post hoc; see notes/analysis_plan.md, item 18. No new scores.

1. Informal machine text at more thresholds: from natural text as typed, from natural text after restoration, and the 99th percentile of standard text.
2. The informal passages written without the letters against the passages with letters by the same model on the same subject.
3. Passages scored exactly at a threshold (scores of the trained detectors are coarse): share flagged if such ties count as flagged.
4. Tokens per passage for every tokenizer. 5. Digraphs (sh, ch, gh) in machine text written without the letters.
6. Fakespot with a threshold from folded text: wiki against matched passages, both folded by rule. 7. Intervals for ten comparisons from 20,000 draws.
8. Natural passages flagged at the threshold from folded text, by rough genre (src/natural_genre.py).
Reads results/main, results/gemma and results/informal, writes results/second_review.json. Rates: [estimate, lower, upper] as shares.
"""
import json
import re
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from sklearn.metrics import roc_auc_score

from analyze import DRAWS, PLAIN, Cell, threshold
from human_filter import ROOT
from items import base
from review_analyses import FOLDED, load
from report import NAMES

GEMMA = "binoculars_gemma-4-E2B_start"
host, topic = (lambda r: r["host"]), (lambda r: r["id"])


def human(part, *groups):
    return lambda r: r["cls"] == "human" and r["part"] == part and r["group"] in groups


def draw(clusters, rng, draws=DRAWS):
    names = sorted(set(clusters))
    w = np.c_[np.ones(len(names), np.float32), rng.multinomial(len(names), np.full(len(names), 1 / len(names)), draws).T.astype(np.float32)]
    place = {c: i for i, c in enumerate(names)}
    return w[[place[c] for c in clusters]]


def rate(cell, w, limit, ties=False):
    """Mean over seeds, per draw."""
    above = np.mean([(s[:, None] >= x[None]) if ties else (s[:, None] > x[None]) for s, x in zip(cell.score, limit)], axis=0)
    return (above * w).sum(0) / w.sum(0)


def show(x):
    return [round(float(v), 4) for v in (x[0], *np.quantile(x[1:], [0.025, 0.975]))]


def limits_of(cell, w, level):
    return np.array([[threshold(s, w[:, d], level) for d in range(w.shape[1])] for s in cell.score])


def informal(name):
    rng = np.random.default_rng(24)
    main_runs, runs = load("results/gemma" if name == GEMMA else "results/main", name), load("results/informal", name)
    pairs = {(r["id"], r["model"]) for r in runs[0].values() if r["style"] == "informalplain"}
    limits = {}
    for t, keep, spelling, level in (("standard", human("calibration", "web", "matched"), "standard", 0.95), ("one", human("calibration", "web", "matched"), "standard", 0.99),
                                     ("natcal", human("calibration", "natural"), "typed", 0.95), ("natrest", human("calibration", "natural"), "restored", 0.95)):
        c = Cell(main_runs, keep, spelling, host)
        limits[t] = limits_of(c, draw(c.cluster, rng), level)
    style = lambda s: lambda r: r["style"] == s
    same = lambda r: r["style"] == "informal" and (r["id"], r["model"]) in pairs
    sets = {"informal.standard": (runs, style("informal"), "standard", topic), "informal.folded": (runs, style("informal"), "folded", topic), "informal.restored": (runs, style("informal"), "restored", topic),
            "plain.typed": (runs, style("informalplain"), "typed", topic), "plain.restored": (runs, style("informalplain"), "restored", topic),
            "same.standard": (runs, same, "standard", topic), "same.folded": (runs, same, "folded", topic), "same.restored": (runs, same, "restored", topic),
            "natural.typed": (main_runs, human("test", "natural"), "typed", host), "natural.restored": (main_runs, human("test", "natural"), "restored", host),
            "news.standard": (main_runs, lambda r: r["cls"] == "machine" and r["part"] == "test", "standard", topic), "news.folded": (main_runs, lambda r: r["cls"] == "machine" and r["part"] == "test", "folded", topic),
            "web.standard": (main_runs, human("test", "web"), "standard", host), "web.folded": (main_runs, human("test", "web"), "folded", host)}
    cells, W, rates, ties = {k: Cell(*v) for k, v in sets.items()}, {}, {}, {}
    family = {}
    for k, c in cells.items():
        f = k.split(".")[0]
        f = "plain" if f == "same" else f  # the same subjects
        if f not in family:
            family[f] = {}
            names = sorted(set(c.cluster))
            family[f] = dict(zip(names, np.c_[np.ones(len(names), np.float32), rng.multinomial(len(names), np.full(len(names), 1 / len(names)), DRAWS).T.astype(np.float32)]))
        W[k] = np.array([family[f][x] for x in c.cluster])
        for t, x in limits.items():
            r = rate(c, W[k], x)
            rates[f"{k}.{t}"] = show(r)
            ties[f"{k}.{t}"] = round(float(rate(c, W[k][:, :1], x[:, :1], ties=True)[0]), 4)
    auroc = {}
    for m, h in (("informal.standard", "natural.restored"), ("informal.folded", "natural.typed"), ("informal.restored", "natural.restored"), ("plain.typed", "natural.typed"), ("plain.restored", "natural.restored")):
        auroc[m] = round(float(np.mean([roc_auc_score([1] * len(a) + [0] * len(b), [*a, *b]) for a, b in zip(cells[m].score, cells[h].score)])), 3)
    size = {k: [len(c.cluster), len(set(c.cluster))] for k, c in cells.items()}
    return name, dict(rates=rates, ties=ties, auroc=auroc, size=size)


def main_ties(name):
    """Ties at the thresholds of the main study: share flagged with > (the rule of the paper) and with >=."""
    runs, out = load("results/main", name), {}
    calibration = {"standard": Cell(runs, human("calibration", "web", "matched"), "standard", host), "own": Cell(runs, human("calibration", "web", "matched"), "folded", host),
                   "natcal": Cell(runs, human("calibration", "natural"), "typed", host)}
    machine = lambda r: r["cls"] == "machine" and r["part"] == "test"
    test = {"machine.standard": Cell(runs, machine, "standard", topic), "machine.folded": Cell(runs, machine, "folded", topic), "machine.restored": Cell(runs, machine, "restored", topic),
            "natural.typed": Cell(runs, human("test", "natural"), "typed", host), "natural.restored": Cell(runs, human("test", "natural"), "restored", host),
            "web.standard": Cell(runs, human("test", "web"), "standard", host), "web.folded": Cell(runs, human("test", "web"), "folded", host)}
    for t, c in calibration.items():
        x = limits_of(c, np.ones((len(c.cluster), 1)), 0.95)
        for k, m in test.items():
            out[f"{k}.{t}"] = [round(float(rate(m, np.ones((len(m.cluster), 1)), x, ties=b)[0]), 4) for b in (False, True)]
    return name, dict(rates=out, distinct=[len(set(s)) for s in calibration["natcal"].score])


def tokens():
    out = {}
    for name, folder in ((n, "results/main") for n in (*NAMES, GEMMA) if "surface" not in n and "both" not in n and "Binoculars" not in n):
        runs = load("results/gemma" if name == GEMMA else folder, name)
        rows, cell = runs[0].values(), {}
        for r in rows:
            if r["part"] == "test" and r["group"] != "natural" and r.get("tokens"):
                cell.setdefault(f"{r['cls']}.{r['spelling']}", []).append(r["tokens"])
        out[name] = {k: round(float(np.mean(v)), 1) for k, v in cell.items()}
    return out


def digraphs():
    count = lambda t: len(re.findall("sh|ch|gh", t.lower()))
    many = {(r["id"], r["model"]): count(r["text"]) for r in base() if r["cls"] == "machine" and (r["id"], r["model"]) in PLAIN and r["part"] == "plain"}
    out = dict(passages=len(many), three=sum(v > 2 for v in many.values()), by_model={m: [sum(v > 2 for k, v in many.items() if k[1] == m), sum(k[1] == m for k in many)] for m in sorted({k[1] for k in many})})
    from informal import base as informal_base
    x = [count(r["text"]) for r in informal_base() if r["style"] == "informalplain"]
    out["informal"] = [sum(v > 2 for v in x), len(x)]
    for name in ("trained_xlm-roberta-base_standard", "trained_mdeberta-v3-base_standard"):
        runs = load("results/main", name)
        limit = limits_of(c := Cell(runs, human("calibration", "web", "matched"), "standard", host), np.ones((len(c.cluster), 1)), 0.95)
        for label, f in (("three", lambda v: v > 2), ("fewer", lambda v: v < 3)):
            m = Cell(runs, lambda r: r["part"] == "plain" and f(many.get((r["id"], r["model"]), None) if (r["id"], r["model"]) in many else (0 if label == "three" else 9)), "restored", topic)
            out[f"{name}.{label}"] = [round(float(rate(m, np.ones((len(m.cluster), 1)), limit)[0]), 4), len(m.cluster)]
    return out


def wiki_gap(draws=20000):
    runs, rng = load("results/main", "classifier_roberta-base-ai-text-detection-v1_70"), np.random.default_rng(25)
    c, a, b = Cell(runs, human("calibration", "web", "matched"), "folded", host), Cell(runs, human("test", "wiki"), "folded", topic), Cell(runs, human("test", "matched"), "folded", host)
    x = limits_of(c, draw(c.cluster, rng), 0.95)
    p, q = rate(a, draw(a.cluster, rng), x), rate(b, draw(b.cluster, rng), x)
    return dict(wiki=show(p), matched=show(q), gap=show(p - q))


def genres():
    code = {int(k): v for k, v in json.loads((ROOT / "data/human/natural_genre.json").read_text()).items()}
    group = {"personal": "AB", "literary": "C", "expository": "DEF"}
    out = {k: sum(c in v for c in code.values()) for k, v in group.items()}
    for name in ("trained_xlm-roberta-base_standard", "trained_mdeberta-v3-base_standard"):
        runs, rng = load("results/main", name), np.random.default_rng(27)
        c = Cell(runs, human("calibration", "web", "matched"), "folded", host)
        x = limits_of(c, draw(c.cluster, rng), 0.95)
        natural = Cell(runs, human("test", "natural"), "typed", host)
        kind = np.array([code[r["id"]] for r in runs[0].values() if human("test", "natural")(r) and r["spelling"] == "typed"])
        w, y = draw(natural.cluster, rng), {}
        for k, v in group.items():
            part = Cell.__new__(Cell)
            chosen = np.isin(kind, list(v))
            part.score = natural.score[:, chosen]
            y[k] = rate(part, w[chosen], x)
            out[f"{name}.{k}"] = show(y[k])
        out[f"{name}.difference"] = show(y["personal"] - y["expository"])
    return out


def strict(name, draws=20000):
    """Natural minus folded matched passages at the threshold from folded text; sites and seeds drawn anew, level 0.05/10."""
    runs, rng = load("results/main", name), np.random.default_rng(26)
    c = Cell(runs, human("calibration", "web", "matched"), "folded", host)
    a, b = Cell(runs, human("test", "natural"), "typed", host), Cell(runs, human("test", "matched"), "folded", host)
    x = limits_of(c, draw(c.cluster, rng, draws), 0.95)
    sites = sorted(set(a.cluster) | set(b.cluster))
    w = np.c_[np.ones(len(sites), np.float32), rng.multinomial(len(sites), np.full(len(sites), 1 / len(sites)), draws).T.astype(np.float32)]
    place = {h: i for i, h in enumerate(sites)}
    each = []
    for k in range(len(runs)):
        p = [((c.score[k][:, None] > x[k][None]) * (v := w[[place[h] for h in c.cluster]])).sum(0) / v.sum(0) for c in (a, b)]
        each.append(p[0] - p[1])
    each, pick = np.array(each), rng.integers(0, len(runs), (len(runs), draws + 1))
    again = np.take_along_axis(each, pick, 0).mean(0)[1:]
    return name, dict(value=round(float(each[:, 0].mean()), 4), strict=[round(float(v), 4) for v in np.quantile(again, [0.0025, 0.9975])], seeds=[round(float(v), 4) for v in np.quantile(again, [0.025, 0.975])])


def main():
    names, trained = [*NAMES, *FOLDED, GEMMA], [n for n in (*NAMES, *FOLDED) if n.startswith("trained") and "surface" not in n]
    with ProcessPoolExecutor(5) as pool:
        jobs = dict(informal=pool.map(informal, names), ties=pool.map(main_ties, trained), strict=pool.map(strict, ["trained_xlm-roberta-base_standard", "trained_mdeberta-v3-base_both"]))
        rest = {k: pool.submit(f) for k, f in dict(tokens=tokens, digraphs=digraphs, wiki=wiki_gap, genres=genres).items()}
        out = {k: dict(v) for k, v in jobs.items()} | {k: f.result() for k, f in rest.items()}
    (ROOT / "results/second_review.json").write_text(json.dumps(out, indent=1))
    p = lambda v: "%5.1f [%.1f, %.1f]" % tuple(100 * x for x in v)
    for n, d in out["informal"].items():
        print("\n##", n, d["auroc"])
        for k in ("informal.standard", "informal.folded", "informal.restored", "plain.typed", "plain.restored", "same.standard", "same.folded", "same.restored", "natural.typed", "natural.restored", "web.standard", "web.folded"):
            print(f"  {k:18}", "  ".join(f"{t} {p(d['rates'][f'{k}.{t}']):22} ({100 * d['ties'][f'{k}.{t}']:.1f})" for t in ("standard", "one", "natcal", "natrest")))
    for k in ("ties", "strict", "tokens", "digraphs", "wiki", "genres"):
        print("\n##", k, json.dumps(out[k], indent=None if k != "ties" else None))


if __name__ == "__main__":
    main()
