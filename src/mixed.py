"""Mixed spelling: passages in which people kept some of the special letters. Added after the results; notes/analysis_plan.md, item 13.

build    data/human/mixed.parquet: one 100-word passage per document with 1 to 5% special letters, by the rules of human_passages.py, from sites
         of the test split only, at most 10 per site. The passage itself has at least 1% and under 12% special letters.
restore  the same passages folded and then restored (data/mixed_restored.jsonl)
score    all detectors, into results/mixed/: people's passages as typed, folded and restored; machine test passages in which only ə is replaced
analyze  results/mixed.json: shares flagged and caught at the threshold of the main study (95th percentile, standard spelling), 2,000 draws
Usage: python src/mixed.py build | restore | score <kind> <model> [...] | trained | analyze
"""
import collections
import json
import sys

import pyarrow as pa
import pyarrow.parquet as pq

import human_folded
import human_passages as hp
from human_filter import OUT, ROOT, SPECIAL
from items import base
from strip import standardize, strip

PATH, RESTORED, SCORES = OUT / "mixed.parquet", ROOT / "data/mixed_restored.jsonl", ROOT / "results/mixed"
LOW, HIGH = 0.01, 0.12


def share(text):
    letters = [c for c in text if c.isalpha()]
    return sum(c in SPECIAL for c in letters) / max(1, len(letters))


def build():
    docs = []
    for i in range(3):
        for r in pq.read_table(OUT / f"train_00{i}_00000.parquet", filters=[("kind", "=", "folded")]).to_pylist():
            if r["special_share"] >= LOW and human_folded.reason_to_drop(dict(r, special_share=0)) is None:
                docs.append(r)
    check = hp.problem
    # The other rules see the folded passage, as for natural text.
    hp.problem = lambda text, natural: check(strip(text), True) if LOW <= share(text) < HIGH else "spelling"
    seen = set()
    for r in pq.read_table(OUT / "passages.parquet", columns=["text"]).to_pylist():
        seen |= hp.shingles(r["text"])
    for line in open(ROOT / "data/pilot/human.jsonl", encoding="utf8"):
        seen |= hp.shingles(json.loads(line)["human"])
    kept, used, count = [], collections.Counter(), collections.Counter()
    for r in sorted(docs, key=lambda r: hp.digest(r["id"])):
        if hp.split_of(r["host"]) != "test":
            count["site of another split"] += 1
            continue
        if used[r["host"]] == 10:
            count["over 10 of a site"] += 1
            continue
        topic, body = hp.passage(r["text"], True)
        if topic is None:
            count[body] += 1
            continue
        s = hp.shingles(body)
        if len(s & seen) > 0.2 * len(s):
            count["near copy"] += 1
            continue
        seen |= s
        used[r["host"]] += 1
        kept.append(dict(id=f"m{len(kept)}", host=r["host"], url=r["url"], date=r["date"], doc=r["id"], genre="ads" if r["host"] in hp.ADS else "other", text=body,
                         share=share(body), schwa=sum(c in "əƏ" for c in body)))
    pq.write_table(pa.Table.from_pylist(kept), PATH, compression="zstd")
    print(len(docs), "documents,", len(kept), "passages from", len(used), "sites", dict(count))


def texts():
    """Rows and texts in the form of items.items()."""
    restored = {r["source"]: r["text"] for r in map(json.loads, open(RESTORED, encoding="utf8"))} if RESTORED.exists() else {}
    for r in pq.read_table(PATH).to_pylist():
        t = standardize(r["text"])
        for spelling, x in dict(typed=t, folded=strip(t), restored=restored.get(strip(t))).items():
            assert x is not None, "run restore first"
            yield dict(cls="human", part="test", group="mixed", id=r["id"], host=r["host"], model="human", style="human", key=f"human|{r['id']}|human|human|{spelling}", spelling=spelling), x
    for r in base():
        if r["cls"] == "machine" and r["part"] == "test":
            t = r.pop("text").replace("ə", "e").replace("Ə", "E")
            yield dict(r, key=f"machine|{r['id']}|{r['model']}|{r['style']}|schwa", spelling="schwa"), t


def analyze():
    import numpy as np
    from analyze import DRAWS, EXCLUDED, Cell, threshold
    from paper_results import FOLDALL, KEY
    from review_analyses import load
    none = {r["id"] for r in pq.read_table(PATH, columns=["id", "schwa"]).to_pylist() if r["schwa"] == 0}
    out = {}
    for name in list(KEY)[:-1] + list(FOLDALL):  # the surface baseline is not scored here
        main_runs, runs = load("results/main", name), load("results/mixed", name)
        assert len(main_runs) == len(runs), name
        rng = np.random.default_rng(22)

        def weights(clusters):
            names = sorted(set(clusters))
            w = np.c_[np.ones(len(names)), rng.multinomial(len(names), np.full(len(names), 1 / len(names)), DRAWS).T]
            place = {c: i for i, c in enumerate(names)}
            return w[[place[c] for c in clusters]]

        cal = Cell(main_runs, lambda r: r["part"] == "calibration" and r["group"] != "natural", "standard", lambda r: r["host"])
        w = weights(cal.cluster)
        limit = np.array([[threshold(s, w[:, d], 0.95) for d in range(DRAWS + 1)] for s in cal.score])
        drawn, res, size = {}, {}, {}
        for key, spelling, keep in (("mixed.typed", "typed", None), ("mixed.folded", "folded", None), ("mixed.restored", "restored", None), ("none.typed", "typed", True), ("rest.typed", "typed", False), ("machine.schwa", "schwa", None)):
            human = key != "machine.schwa"
            c = Cell(runs, lambda r: (r["cls"] == "human") == human and (keep is None or (r["id"] in none) == keep), spelling, lambda r: r["host"] if human else r["id"])
            kind = key.split(".")[0]
            drawn.setdefault(kind, weights(c.cluster))
            share_above = np.mean([(s[:, None] > t[None]) for s, t in zip(c.score, limit)], axis=0)
            x = (share_above * drawn[kind]).sum(0) / drawn[kind].sum(0)
            res[key] = [round(float(v), 4) for v in (x[0], *np.quantile(x[1:], [0.025, 0.975]))]
            size[key] = [len(c.cluster), len(set(c.cluster))]
        out[name] = dict(rates=res, size=size)
        print(f"{name:55}", "  ".join(f"{k} {100 * v[0]:.1f} [{100 * v[1]:.1f}, {100 * v[2]:.1f}]" for k, v in res.items()))
    print(size)
    (ROOT / "results/mixed.json").write_text(json.dumps(out, indent=1))


def main(what, *rest):
    if what == "analyze":
        return analyze()
    if what == "build":
        return build()
    if what == "restore":
        import restore
        restore.RESTORED = RESTORED
        restore.base = lambda: pq.read_table(PATH).to_pylist()
        return restore.main()
    SCORES.mkdir(exist_ok=True)
    if what == "score":
        import score
        score.items, score.OUT = texts, SCORES
        return score.main(*rest)
    import train_detector
    train_detector.items, train_detector.OUT = texts, SCORES
    for folder in sorted((ROOT / "checkpoints").glob("trained_*")):
        _, name, spelling, seed = folder.name.split("_")
        # The folder exists, so nothing is trained.
        train_detector.main(name, spelling, seed)


if __name__ == "__main__":
    main(*sys.argv[1:])
