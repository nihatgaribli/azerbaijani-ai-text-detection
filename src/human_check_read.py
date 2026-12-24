"""Phase 3, step 5: compare the filled check sheet with its key. Reads both, never writes to the sheet. Writes results/human_check.json.

Two questions: how many human passages have a defect (those are listed for removal), and how well one native speaker tells human from
machine text, by spelling. Rows without both answers are left out and listed.
"""
import collections
import json

import pyarrow.parquet as pq
from openpyxl import load_workbook

from human_check_sheet import KEY, SHEET
from human_filter import OUT, ROOT

FINE, HUMAN, MACHINE, UNSURE = "Problem yoxdur", "İnsan", "Süni intellekt", "Bilmirəm"


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5 / d
    return [round(v, 3) for v in (p, mid - half, mid + half)]


def main():
    key = {r["row"]: r for r in json.loads(KEY.read_text(encoding="utf8"))}
    passages = {r["id"]: r for r in pq.read_table(OUT / "passages.parquet").to_pylist()}
    rows, missing = [], []
    for number, text, author, problem, note in load_workbook(SHEET, read_only=True)["Yoxlama"].iter_rows(min_row=2, max_col=5, values_only=True):
        if author and problem:
            rows.append(dict(key[number], author=author, problem=problem, note=note, text=text))
        else:
            missing.append(number)
    cells = collections.defaultdict(collections.Counter)
    for r in rows:
        look = "no letters" if r["folded"] or r["group"] == "natural" else "standard"
        name = "human" if r["source"] == "human" else "machine"
        for c in (f"{name} | all", f"{name} | {look}", f"{name} | {r['group']}"):
            cells[c][r["author"]] += 1
    called = {c: dict(n=sum(v.values()), **v, called_machine=wilson(v[MACHINE], sum(v.values()))) for c, v in sorted(cells.items())}
    rejected = [dict(row=r["row"], source=r["source"], group=r["group"], id=r["ref"], problem=r["problem"], note=r["note"],
                     split=passages[r["ref"]]["split"] if r["source"] == "human" else None) for r in rows if r["problem"] != FINE]
    people = [r for r in rows if r["source"] == "human"]
    out = dict(answered=len(rows), missing=missing, called=called, rejected=rejected,
               human_with_defect=wilson(sum(r["problem"] != FINE for r in people), len(people)))
    (ROOT / "results/human_check.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf8")
    print("answered", len(rows), "missing", missing, "\nhuman passages with a defect", out["human_with_defect"])
    for c, v in called.items():
        print(f"{c:50}", v)
    for r in rejected:
        print(r)


if __name__ == "__main__":
    main()
