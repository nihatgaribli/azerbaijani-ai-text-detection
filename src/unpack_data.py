"""Writes the files that the analysis scripts expect from the compact tables of this release. Run once after download.

data/scores/*.parquet       -> results/<folder>/<run>.jsonl, results/surprise_<model>.jsonl
data/machine/*.parquet      -> data/machine/jobs.jsonl, passages.jsonl, informal.jsonl
data/human/*.parquet        -> data/human/passages.parquet (text only for Wikipedia), mixed.parquet, natural_genre.json
restored texts              -> data/restored.jsonl, data/informal_restored.jsonl
"""
import json

import pyarrow as pa
import pyarrow.parquet as pq

from human_filter import OUT, ROOT
from strip import strip

DATA = ROOT / "data"
load = lambda p: pq.read_table(p).to_pylist()


def lines(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf8")


def number(x):
    return int(x) if x.isdigit() else x


def scores(path):
    rows = load(path)
    names = dict.fromkeys(c.split("|")[1] for c in rows[0] if "|" in c)
    for name in names:
        out = []
        for r in rows:
            row = {k: v for k, v in r.items() if "|" not in k}
            row["id"] = number(row["id"])
            row["key"] = "|".join(str(row[k]) for k in ("cls", "id", "model", "style", "spelling"))
            for k in ("score", "observed", "expected", "tokens"):
                if r.get(f"{k}|{name}") is not None:
                    row[k] = r[f"{k}|{name}"]
            out.append(row)
        lines(out, ROOT / (f"results/{name}.jsonl" if path.stem == "surprise" else f"results/{path.stem}/{name}.jsonl"))
    print(f"{path.stem:16} {len(rows):6} texts, {len(names)} runs")


def main():
    for p in sorted((DATA / "scores").glob("*.parquet")):
        scores(p)
    machine, informal, wiki = load(DATA / "machine/passages.parquet"), load(DATA / "machine/informal.parquet"), load(OUT / "wikipedia.parquet")
    same = lambda r: dict(id=r["topic_id"], model=r["model"], style=r["prompt"])
    lines([dict(same(r), group=r["topic_group"], part=r["part"], topic=r["topic"]) for r in machine], DATA / "machine/jobs.jsonl")
    lines([dict(same(r), date=r["date"], machine=r["text"]) for r in machine], DATA / "machine/passages.jsonl")
    lines([dict(id=r["subject_id"], genre=r["genre"], model=r["model"], style=r["prompt"], date=r["date"], machine=r["text"], cost=0) for r in informal], DATA / "machine/informal.jsonl")
    lines([dict(source=strip(r["text"]), text=r["restored"]) for r in machine + wiki if r["restored"]], DATA / "restored.jsonl")
    lines([dict(source=strip(r["text"]), text=r["restored"]) for r in informal if r["restored"]], DATA / "informal_restored.jsonl")
    human = load(OUT / "passages_anonymous.parquet")
    rows = [dict(id=r["id"], group=r["group"], split=r["split"], host=r["site"], text="") for r in human]
    rows += [dict(id=r["id"], group="wiki", split="test", host="az.wikipedia.org", text=r["text"]) for r in wiki]
    pq.write_table(pa.Table.from_pylist(rows), OUT / "passages.parquet")
    pq.write_table(pa.Table.from_pylist([dict(id=r["id"], host=r["site"], schwa=int(r["has_schwa"])) for r in load(OUT / "mixed_anonymous.parquet")]), OUT / "mixed.parquet")
    (OUT / "natural_genre.json").write_text(json.dumps({r["id"]: r["kind"] for r in human if r["kind"]}))
    print("texts and passage lists written")


if __name__ == "__main__":
    main()
