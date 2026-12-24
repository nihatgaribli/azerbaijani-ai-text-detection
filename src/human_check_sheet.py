"""Phase 3, step 4: blind check by a native speaker. Writes the sheet and, separately, the key (class, group, spelling of each row).

120 passages: 45 naturally folded, 45 standard human (15 of them folded by rule), 30 machine (15 folded by rule), so that spelling does not
give the class away. After it is filled in, src/human_check_read.py is to compare it with the key.
"""
import json
import random

import pyarrow.parquet as pq
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.worksheet.datavalidation import DataValidation

from human_filter import OUT, ROOT
from strip import strip

SHEET, KEY = OUT / "check_passages.xlsx", OUT / "check_key.json"
AUTHOR = ["İnsan", "Süni intellekt", "Bilmirəm"]
PROBLEM = ["Problem yoxdur", "Maşın tərcüməsi", "Hərflər itib", "Menyu / siyahı / qırıq", "Başqa dil", "18+ məzmun", "Şəxsi məlumat"]
YELLOW, HEAD = PatternFill("solid", fgColor="FFFF00"), PatternFill("solid", fgColor="1F3864")
WRAP, EDGE = Alignment(wrap_text=True, vertical="top"), Border(*[Side(style="thin", color="BFBFBF")] * 4)


def pick(rng):
    human = pq.read_table(OUT / "passages.parquet").to_pylist()
    rows = []
    for group, n, folded in (("natural", 45, 0), ("web", 22, 8), ("matched", 12, 4), ("wiki", 11, 3)):
        for k, r in enumerate(rng.sample([r for r in human if r["group"] == group], n)):
            rows.append(dict(source="human", group=group, ref=r["id"], folded=k < folded, text=r["text"]))
    machine = [r for r in map(json.loads, open(ROOT / "data/pilot/machine_api.jsonl", encoding="utf8")) if r["machine"]]
    topics = iter(rng.sample(range(100), 30))  # a different topic for every machine passage
    by = {(r["model"], r["id"]): r["machine"] for r in machine}
    for m in sorted({r["model"] for r in machine}):
        for k in range(6):
            t = next(topics)
            rows.append(dict(source="machine", group=m, ref=t, folded=k % 2 == 0, text=by[m, t]))
    rng.shuffle(rows)
    return rows


def main():
    assert not SHEET.exists(), "the sheet exists and may hold answers"
    rows = pick(random.Random(2026))
    book = Workbook()
    info, ws = book.active, book.create_sheet("Yoxlama")
    info.title = "Təlimat"
    last = len(rows) + 1
    lines = [("Mətnlərin yoxlanması", None), (None, None),
             ("Nə etmək lazımdır", "«Yoxlama» vərəqində hər mətni oxu və yalnız SARI xanaları doldur (siyahıdan seçilir)."),
             ("Kim yazıb?", "İlk təəssüratla seç. Əmin deyilsənsə: Bilmirəm. Hərflərin (ə, ı, ş...) olmaması heç nəyi göstərmir."),
             ("Mətndə problem", "Mətn normaldırsa: Problem yoxdur. Sonda yarımçıq kəsilmə problem deyil, bütün mətnlər 100 sözdə kəsilib."),
             ("Qeyd", "İstəyə bağlıdır."),
             ("Vacib", "Mətni internetdə axtarma və check_key.json faylını bitirənə qədər açma."), (None, None),
             ("Nümunə", "Mətn: «Salam dostlar, dunen bazara getmisdim...»  →  Kim yazıb: İnsan  |  Problem: Problem yoxdur  |  Qeyd: (boş)"),
             (None, None), ("Cəmi mətn", f"=COUNTA(Yoxlama!B2:B{last})"),
             ("Tam doldurulub", f'=SUMPRODUCT((Yoxlama!C2:C{last}<>"")*(Yoxlama!D2:D{last}<>""))'), ("Qalıb", "=B11-B12")]
    for i, (a, b) in enumerate(lines, 1):
        info.cell(i, 1, a).font = Font(name="Arial", bold=True, size=14 if i == 1 else 11)
        info.cell(i, 2, b).font = Font(name="Arial", size=11)
        info.cell(i, 1).alignment = Alignment(vertical="top")
        info.cell(i, 2).alignment = Alignment(wrap_text=True, vertical="top", horizontal="left")
    info.column_dimensions["A"].width, info.column_dimensions["B"].width = 20, 95
    for c, (name, width) in enumerate((("№", 6), ("Mətn", 100), ("Kim yazıb?", 17), ("Mətndə problem", 25), ("Qeyd", 30)), 1):
        cell = ws.cell(1, c, name)
        cell.font, cell.fill, cell.border = Font(name="Arial", bold=True, color="FFFFFF"), HEAD, EDGE
        ws.column_dimensions["ABCDE"[c - 1]].width = width
    for i, r in enumerate(rows, 1):
        text = strip(r["text"]) if r["folded"] else r["text"]
        for c, v in enumerate((i, None, None, None, None), 1):
            cell = ws.cell(i + 1, c, v)
            cell.font, cell.alignment, cell.border = Font(name="Arial", size=11), WRAP, EDGE
            if c > 2:
                cell.fill = YELLOW
        ws.cell(i + 1, 2).value = text
        ws.cell(i + 1, 2).data_type = "s"  # a passage may begin with "=" or "-"
        ws.row_dimensions[i + 1].height = 15 * (len(text) // 95 + 2)
    for column, options in (("C", AUTHOR), ("D", PROBLEM)):
        rule = DataValidation(type="list", formula1='"' + ",".join(options) + '"', allow_blank=True, showErrorMessage=True,
                              errorTitle="Siyahıdan seç", error="Zəhmət olmasa siyahıdakı variantlardan birini seç.")
        ws.add_data_validation(rule)
        rule.add(f"{column}2:{column}{last}")
    ws.freeze_panes = "C2"
    book.save(SHEET)
    KEY.write_text(json.dumps([dict({k: r[k] for k in ("source", "group", "ref", "folded")}, row=i) for i, r in enumerate(rows, 1)],
                              ensure_ascii=False, indent=0), encoding="utf8")
    print(SHEET, len(rows), "rows")


if __name__ == "__main__":
    main()
