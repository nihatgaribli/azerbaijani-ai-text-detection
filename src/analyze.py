"""Phase 5 and 6: the comparisons fixed in notes/analysis_plan.md. Reads results/main/*.jsonl, writes results/main_summary.json.

Every rate is a share of texts above a threshold set on human calibration passages (web and matched). The bootstrap re-draws calibration
sites, test sites and machine topics, so the threshold's uncertainty is part of each interval. Seeds are averaged inside each draw.
"""
import collections
import json
import re
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

from human_filter import OUT, ROOT
from items import base
from strip import strip

DRAWS = 2000
EXCLUDED = {r["id"] for r in json.loads((OUT / "excluded.json").read_text(encoding="utf8"))}  # rejected by the manual check
OBEYED = 0.01  # "plain" machine passages with at most this share of ə ı ş ç ğ ö ü among their letters did leave the letters out
# name -> (spelling that is scored, spelling of the calibration passages behind the threshold)
WAYS = {"standard": ("standard", "standard"), "folded": ("folded", "standard"), "folded, own threshold": ("folded", "folded"),
        "restored": ("restored", "standard"), "typed": ("typed", "standard"), "typed, own threshold": ("typed", "folded")}


class Cell:
    """Scores of one set of passages (seeds x passages) with the cluster (site or topic) of every passage."""

    def __init__(self, runs, keep, spelling, cluster):
        keys = [k for k, r in runs[0].items() if r["spelling"] == spelling and keep(r)]
        self.score = np.array([[run[k]["score"] for k in keys] for run in runs])
        self.cluster = [cluster(runs[0][k]) for k in keys]


def left_out():
    """(id, model) of the plain machine passages that really are without the letters."""
    share = lambda t: sum(a != b for a, b in zip(t, strip(t))) / max(1, sum(c.isalpha() for c in t))
    return {(r["id"], r["model"]) for r in base() if r["part"] == "plain" and share(r["text"]) <= OBEYED}


PLAIN = left_out()


def threshold(score, weight, level):
    order = np.argsort(score)
    total = np.cumsum(weight[order])
    return score[order][np.searchsorted(total, level * total[-1])]


def analyze(runs, level, rng):
    draws = {}

    def weights(kind, clusters):
        """The same draw for the same clusters, so spellings and detectors' seeds stay paired. Column 0 is the data as they are."""
        names = sorted(set(clusters))
        if (kind, len(names)) not in draws:
            w = rng.multinomial(len(names), np.full(len(names), 1 / len(names)), DRAWS).T
            draws[kind, len(names)] = np.c_[np.ones(len(names)), w]
        place = {n: i for i, n in enumerate(names)}
        return draws[kind, len(names)][[place[c] for c in clusters]]

    limits = {}
    for spelling in ("standard", "folded"):
        c = Cell(runs, lambda r: r["part"] == "calibration" and r["group"] != "natural", spelling, lambda r: r["host"])
        w = weights("calibration", c.cluster)
        limits[spelling] = np.array([[threshold(s, w[:, d], level) for d in range(DRAWS + 1)] for s in c.score])
    test = [r for r in runs[0].values() if r["part"] != "calibration"]
    sets = {f"human {g}": (lambda r, g=g: r["cls"] == "human" and r["part"] == "test" and r["group"] == g, lambda r: r["host"] if r["group"] != "wiki" else r["id"])
            for g in ("web", "matched", "wiki", "natural")}
    for m in sorted({r["model"] for r in test if r["cls"] == "machine"}):
        sets[f"machine {m}"] = (lambda r, m=m: r["model"] == m and r["part"] == "test", lambda r: r["id"])
        sets[f"plain {m}"] = (lambda r, m=m: r["model"] == m and r["part"] == "plain", lambda r: r["id"])
    sets["machine all"] = (lambda r: r["cls"] == "machine" and r["part"] == "test", lambda r: r["id"])
    sets["plain all"] = (lambda r: r["part"] == "plain", lambda r: r["id"])
    sets["plain, letters left out"] = (lambda r: r["part"] == "plain" and (r["id"], r["model"]) in PLAIN, lambda r: r["id"])
    rates, sizes = {}, {}
    for name, (keep, cluster) in sets.items():
        for way, (spelling, limit) in WAYS.items():
            c = Cell(runs, keep, spelling, cluster)
            if c.cluster:
                w = weights(name.split()[0].strip(",") if "human" not in name else name, c.cluster)
                above = np.mean([(s[:, None] > limits[limit][k][None]) for k, s in enumerate(c.score)], axis=0)
                rates[name, way] = (above * w).sum(0) / w.sum(0)
                sizes[name] = len(c.cluster)
    show = lambda x: [round(float(v), 4) for v in (x[0], *np.quantile(x[1:], [0.025, 0.975]))]
    out = dict(n=sizes, rates={f"{n} | {w}": show(v) for (n, w), v in rates.items()}, changes={})
    for n in sizes:
        for a, b in (("folded", "standard"), ("folded, own threshold", "folded"), ("restored", "folded"), ("restored", "standard"),
                     ("restored", "typed"), ("typed, own threshold", "typed")):
            if (n, a) in rates and (n, b) in rates:
                out["changes"][f"{n} | {a} minus {b}"] = show(rates[n, a] - rates[n, b])
    for a, b in (("typed", "folded"), ("typed, own threshold", "folded, own threshold")):
        out["changes"][f"natural {a} minus matched {b}"] = show(rates["human natural", a] - rates["human matched", b])
    return out


def auroc(runs):
    result = {}
    for spelling in ("standard", "folded", "restored"):
        h = Cell(runs, lambda r: r["cls"] == "human" and r["part"] == "test" and r["group"] != "natural", spelling, lambda r: 0)
        m = Cell(runs, lambda r: r["cls"] == "machine" and r["part"] == "test", spelling, lambda r: 0)
        if h.cluster and m.cluster:
            y = np.r_[np.zeros(len(h.cluster)), np.ones(len(m.cluster))]
            result[spelling] = round(float(np.mean([roc_auc_score(y, np.r_[a, b]) for a, b in zip(h.score, m.score)])), 4)
    return result


def main():
    files = collections.defaultdict(list)
    for p in sorted((ROOT / "results/main").glob("*.jsonl")):
        files[re.sub(r"_\d$", "", p.stem) if p.stem.startswith("trained") else p.stem].append(p)
    summary = {}
    for name, paths in files.items():
        runs = [{r["key"]: r for r in map(json.loads, open(p, encoding="utf8")) if r["id"] not in EXCLUDED} for p in paths]
        assert all(run.keys() == runs[0].keys() for run in runs), f"{name}: runs were made on different texts"
        summary[name] = dict(seeds=len(runs), auroc=auroc(runs))
        for level in (0.95, 0.99):
            summary[name][str(level)] = analyze(runs, level, np.random.default_rng(20))
        r = summary[name]["0.95"]["rates"]
        print(f"\n## {name} ({len(runs)}) AUROC {summary[name]['auroc']}")
        for k, v in r.items():
            if k.startswith(("human", "machine all", "plain all", "plain, letters")) or "-v" in sys.argv:
                print(f"  {k:46} {100 * v[0]:5.1f} [{100 * v[1]:.1f}, {100 * v[2]:.1f}]")
    (ROOT / "results/main_summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
