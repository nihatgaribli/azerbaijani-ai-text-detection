"""Analyses added after a (simulated) review of the first complete draft, 2026-12-24. All are post hoc; see notes/analysis_plan.md, item 12.

1. A threshold set on natural calibration passages, which no other analysis uses.
2. Natural against rule-folded passages within the same sites, and for classified ads and other sites apart. Sites are drawn jointly for both groups.
3. Intervals that also re-draw the training runs (seeds), and the values of single seeds in both runs.
Reads results/main and results/main_first_run, writes results/review_analyses.json. Values: [estimate, lower, upper] as shares.
"""
import json

import numpy as np
from sklearn.metrics import roc_auc_score

from analyze import DRAWS, EXCLUDED, PLAIN, Cell, threshold
from human_filter import ROOT
from human_passages import is_ad
from report import NAMES

FOLDED = ("trained_xlm-roberta-base_folded", "trained_mdeberta-v3-base_folded")
LEVEL = 0.95


def load(folder, name):
    paths = sorted((ROOT / folder).glob(f"{name}_[123].jsonl")) if name.startswith("trained") and "surface" not in name else sorted((ROOT / folder).glob(f"{name}*.jsonl"))
    return [{r["key"]: r for r in map(json.loads, open(p, encoding="utf8")) if r["id"] not in EXCLUDED} for p in paths]


def analyze(sets_of_runs, rng, machine=True):
    """sets_of_runs: one list of seeds, or the seeds of both training runs together (then only human text, which is the same in both)."""
    runs = sets_of_runs
    k = len(runs)
    human = lambda part, group: lambda r: r["cls"] == "human" and r["part"] == part and r["group"] == group
    host, topic = (lambda r: r["host"]), (lambda r: r["id"])
    cells = {"rule": Cell(runs, lambda r: r["cls"] == "human" and r["part"] == "calibration" and r["group"] != "natural", "folded", host),
             "typed": Cell(runs, human("calibration", "natural"), "typed", host),
             "natural": Cell(runs, human("test", "natural"), "typed", host), "matched": Cell(runs, human("test", "matched"), "folded", host),
             "web": Cell(runs, human("test", "web"), "folded", host)}
    if machine:
        cells["machine"] = Cell(runs, lambda r: r["cls"] == "machine" and r["part"] == "test", "folded", topic)
        cells["plain"] = Cell(runs, lambda r: r["part"] == "plain" and (r["id"], r["model"]) in PLAIN, "typed", topic)

    def weights(*names):
        """One draw of clusters, shared by all sets named; column 0 is the data as they are."""
        clusters = sorted(set().union(*(cells[n].cluster for n in names)))
        w = np.c_[np.ones(len(clusters)), rng.multinomial(len(clusters), np.full(len(clusters), 1 / len(clusters)), DRAWS).T]
        place = {c: i for i, c in enumerate(clusters)}
        for n in names:
            W[n] = w[[place[c] for c in cells[n].cluster]]

    W = {}
    for group in (("rule",), ("typed",), ("natural", "matched"), ("web",)) + ((("machine",), ("plain",)) if machine else ()):
        weights(*group)
    limits = {c: np.array([[threshold(s, W[c][:, d], LEVEL) for d in range(DRAWS + 1)] for s in cells[c].score]) for c in ("rule", "typed")}
    pick = np.concatenate([np.arange(k)[:, None], rng.integers(0, k, (k, DRAWS))], axis=1)  # which trainings a draw uses

    def rate(name, limit, mask=None):
        """seeds x draws"""
        w = W[name] if mask is None else W[name] * mask[:, None]
        total = w.sum(0)
        return np.array([((s[:, None] > t[None]) * w).sum(0) / np.where(total > 0, total, np.nan) for s, t in zip(cells[name].score, limits[limit])])

    out, seeds = {}, {}

    def keep(key, x):
        again = np.take_along_axis(x, pick, 0).mean(0)
        x_mean = x.mean(0)
        q = lambda v, a: [round(float(u), 4) for u in np.nanquantile(v[1:], [a / 2, 1 - a / 2])]
        out[key] = dict(value=[round(float(x_mean[0]), 4)] + q(x_mean, .05), seeds=q(again, .05), strict=q(again, .05 / 10), each=[round(float(v), 4) for v in x[:, 0]])

    for limit in ("rule", "typed"):
        for name in ("natural", "matched", "web") + (("machine", "plain") if machine else ()):
            keep(f"{name} | {limit}", rate(name, limit))
    keep("gap", rate("natural", "rule") - rate("matched", "rule"))
    a, b = set(cells["natural"].cluster), set(cells["matched"].cluster)
    chosen = {"same sites": lambda h: h in a & b, "ads": is_ad, "not ads": lambda h: not is_ad(h)}
    for part, f in chosen.items():
        m = {n: np.array([f(h) for h in cells[n].cluster]) for n in ("natural", "matched")}
        x = {n: rate(n, "rule", m[n]) for n in m}
        for n in m:
            keep(f"{n}, {part}", x[n])
            seeds[f"{n}, {part}"] = [int(m[n].sum()), len({h for h, u in zip(cells[n].cluster, m[n]) if u})]
        keep(f"gap, {part}", x["natural"] - x["matched"])
    size = {n: [len(c.cluster), len(set(c.cluster))] for n, c in cells.items()} | seeds
    return dict(rates=out, size=size)


def auroc(runs):
    human = Cell(runs, lambda r: r["cls"] == "human" and r["part"] == "test" and r["group"] != "natural", "folded", lambda r: 0).score
    machine = Cell(runs, lambda r: r["cls"] == "machine" and r["part"] == "test", "folded", lambda r: 0).score
    return [round(float(roc_auc_score(np.r_[np.zeros(len(a)), np.ones(len(b))], np.r_[a, b])), 4) for a, b in zip(human, machine)]


def main():
    out = {}
    trained = [n for n in NAMES if n.startswith("trained") and "surface" not in n]
    for folder, names in (("results/main", list(NAMES) + list(FOLDED)), ("results/main_first_run", trained)):
        for n in names:
            runs = load(folder, n)
            assert len(runs) == (3 if n in trained or n in FOLDED else 1), (folder, n, len(runs))
            out[f"{folder.split('/')[1]} | {n}"] = analyze(runs, np.random.default_rng(21)) | dict(auroc=auroc(runs))
    for n in trained:  # six trainings together, human text only
        runs = [{k: r for k, r in x.items() if r["cls"] == "human"} for f in ("results/main", "results/main_first_run") for x in load(f, n)]
        assert all(x.keys() == runs[0].keys() for x in runs)
        out[f"both runs | {n}"] = analyze(runs, np.random.default_rng(21), machine=False)
    (ROOT / "results/review_analyses.json").write_text(json.dumps(out, indent=1))
    show = lambda v: "%.1f [%.1f, %.1f]" % tuple(100 * x for x in v)
    for n, d in out.items():
        print("\n##", n, d.get("auroc", ""))
        for k, r in d["rates"].items():
            if "typed" in k or "gap" in k or "same" in k or k == "natural | rule" or "ads" in k:
                print(f"  {k:22} {show(r['value']):22} seeds too {show([0] + r['seeds'])[4:]:16} strict {show([0] + r['strict'])[4:]:16}", [round(100 * x, 1) for x in r["each"]] if len(r["each"]) > 1 else "")
    print(out["main | trained_xlm-roberta-base_standard"]["size"])


if __name__ == "__main__":
    main()
