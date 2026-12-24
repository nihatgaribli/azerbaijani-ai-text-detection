"""Cuts the web and matched human passages again from FineWeb2, whose text this release does not contain, and compares each with its SHA-256 digest.

Download the three files data/azj_Latn/train/00?_00000.parquet of HuggingFaceFW/fineweb-2 at the revision named in src/human_filter.py (11.3 GB).
Usage: python src/rebuild_human.py <parquet> [...]     writes data/human/rebuilt.parquet (record, group, split, topic, text)
"""
import csv
import hashlib
import sys

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from human_filter import OUT
from human_passages import passage


def main(*paths):
    with open(OUT / "records_web_matched.csv", encoding="utf8", newline="") as f:
        wanted = {r["record"]: r for r in csv.DictReader(f)}
    ids, rows, wrong = pa.array(wanted), {}, 0
    for path in paths:
        for batch in pq.ParquetFile(path).iter_batches(20000, columns=["id", "text"]):
            for r in batch.filter(pc.is_in(batch["id"], ids)).to_pylist():
                topic, text = passage(r["text"], False)
                w = wanted[r["id"]]
                if topic is None or hashlib.sha256(text.encode()).hexdigest() != w["passage_sha256"]:
                    wrong += 1
                    continue
                rows[r["id"]] = dict(record=r["id"], group=w["group"], split=w["split"], topic=topic, text=text)
    if rows:
        pq.write_table(pa.Table.from_pylist(list(rows.values())), OUT / "rebuilt.parquet")
    print(f"{len(rows)} of {len(wanted)} passages rebuilt, {wrong} differ from their digest")


if __name__ == "__main__":
    main(*sys.argv[1:])
