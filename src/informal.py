"""Machine-written advertisements, comments and posts (notes/analysis_plan.md, item 15). Nothing is trained on them.

generate <max USD>  data/machine/informal.jsonl through Kaggle's Model Proxy; can be stopped and restarted
check               counts, spelling, cost and a few passages to read
restore             letters put back (data/informal_restored.jsonl)
score <kind> <model> [...] | trained | surface | gemma observer|performer <scratch folder>    all detectors, into results/informal/
analyze             results/informal.json
Usage: python src/informal.py <step> [...]
"""
import collections
import json
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pyarrow  # noqa: F401  (must be imported before torch on Windows)

from generate_api import MODELS, PLAIN, TRIES, Budget, Proxy, call
from human_filter import ROOT
from human_passages import CONTACT
from mixed import share
from pilot_human import WORDS, clean
from strip import standardize, strip

PATH, RESTORED, SCORES = ROOT / "data/machine/informal.jsonl", ROOT / "data/informal_restored.jsonl", ROOT / "results/informal"
ADS = ["işlənmiş minik avtomobilinin satışı", "ikiotaqlı mənzilin kirayə verilməsi", "işlənmiş telefonun satışı", "həyət evinin satışı", "uşaq arabasının satışı",
       "evdə riyaziyyat dərsləri", "künc divanının satışı", "təmir ustası xidməti", "noutbukun satışı", "ofis üçün işçi axtarışı",
       "yük daşıma xidməti", "torpaq sahəsinin satışı", "paltaryuyan maşının satışı", "sifarişlə tort hazırlanması", "gəlinliyin kirayə verilməsi",
       "itmiş itin axtarışı", "velosipedin satışı", "tələbə üçün otaq yoldaşı axtarışı", "soyuducu təmiri", "obyektin icarəyə verilməsi",
       "ingilis dili kursu", "qış təkərlərinin satışı", "televizorun satışı", "dayə axtarışı", "yeni tikilidə mənzil satışı",
       "fotoqraf xidməti", "pişik balalarının hədiyyə verilməsi", "yataq dəstinin satışı", "sürücü axtarışı", "bağ evinin günlük kirayəsi",
       "kondisioner quraşdırılması", "qızıl üzüyün satışı", "toy üçün avtomobil kirayəsi", "evdə təmizlik xidməti", "gitaranın satışı",
       "mağaza üçün satıcı axtarışı", "motosikletin satışı", "ağcaqanad torlarının quraşdırılması", "məktəb çantası və kitabların satışı", "avtomobilin telefona dəyişdirilməsi"]
POSTS = [("xəbərin altında oxucu şərhi", x) for x in ("ictimai nəqliyyatda gediş haqqının artması", "yay istisində işıqların kəsilməsi", "məktəblərdə dərslərin saatının dəyişməsi",
                                                     "şəhərdə tıxaclar", "futbol yığmasının məğlubiyyəti", "küçə itləri", "ərzaq qiymətləri", "yeni parkın açılması")]
POSTS += [("mağazanın səhifəsində alıcı rəyi", x) for x in ("telefonun batareyası", "gec çatdırılan sifariş", "ayaqqabının keyfiyyəti", "tozsoran", "ətir", "restoranda xidmət")]
POSTS += [("videonun altında izləyici şərhi", x) for x in ("yemək resepti", "köhnə mahnı", "avtomobil icmalı", "səyahət videosu", "türk serialı", "idman məşqləri")]
POSTS += [("forumda mesaj", x) for x in ("kompüter yavaş işləyir, məsləhət istəmək", "universitet seçimi", "arıqlamaq üçün pəhriz", "maşın alarkən nəyə baxmaq lazımdır", "körpə gecələr yatmır",
                                         "xaricdə təhsil", "saç tökülməsi", "ilk iş müsahibəsi", "qonşu ilə səs-küy problemi", "ev bitkilərinin quruması")]
POSTS += [("sosial şəbəkədə paylaşım", x) for x in ("uşaqlıq xatirələri", "payız əhval-ruhiyyəsi", "dostluq haqqında düşüncələr", "imtahan həyəcanı", "nənənin yeməkləri", "ilk maaş",
                                                    "bayram hazırlığı", "yağışlı gündə şəhər", "kitab oxumaq vərdişi", "ata olmaq")]
SUBJECTS = [dict(id=f"i{k}", genre=g, kind=kind, subject=x) for g, rows in (("ads", [("elan saytı üçün elan", x) for x in ADS]), ("posts", POSTS)) for k, (kind, x) in enumerate(rows, 0 if g == "ads" else 40)]
# Subjects of the plain part: the first 20 ads, and every second post so that all five kinds are present.
PLAIN_IDS = {f"i{k}" for k in range(20)} | {f"i{k}" for k in range(40, 80, 2)}
PROMPT = ("Azərbaycan dilində {kind} yaz. Mövzu: {subject}. Adi bir adam belə mətni özü necə yazırsa, elə yaz: gündəlik danışıq dilində, xəbər və ya məqalə üslubunda yox. "
          "Ən azı 180 söz olsun. Telefon nömrəsi, e-poçt, link və şəxs adı yazma, emoji və heşteq işlətmə. Yalnız mətnin özünü yaz: başlıq, siyahı, izah və qeyd əlavə etmə.")
LETTERS = " Azərbaycan əlifbasının bütün hərflərindən (ə, ı, ş, ç, ğ, ö, ü) düzgün istifadə et."
STYLES = dict(informal=PROMPT + LETTERS, informalplain=PROMPT + PLAIN)


def passage(raw):
    """First 100 words, or None. Unlike pilot_generate.usable, lines without a final punctuation mark are kept, except a short heading."""
    lines = [x for x in map(clean, raw.splitlines()) if x]
    if len(lines) > 1 and len(lines[0].split()) < 10 and not re.search(r"[.!?…,][\"')]*$", lines[0]):
        lines.pop(0)
    words = " ".join(lines).split()
    text = " ".join(words[:WORDS])
    return text if len(words) >= WORDS and not CONTACT.search(text) else None


def jobs():
    todo = [(s, m, "informal") for s in SUBJECTS for m in MODELS]
    for m in MODELS[2:] + MODELS[1::-1]:  # Claude, the most expensive, last
        todo += [(s, m, "informalplain") for s in SUBJECTS if s["id"] in PLAIN_IDS]
    return todo


def rows():
    return [json.loads(x) for x in open(PATH, encoding="utf8")] if PATH.exists() else []


def generate(limit, only=None, first=None):
    old = rows()
    done = {(r["id"], r["model"], r["style"]) for r in old if r["machine"]}
    todo = [j for j in jobs() if (j[0]["id"], j[1], j[2]) not in done and (only is None or only in j[1])][:first and int(first)]
    proxy, budget, lock = Proxy(), Budget(float(limit), sum(r["cost"] for r in old)), threading.Lock()
    print(len(todo), f"passages to make; spent so far ${budget.spent:.3f} of ${budget.limit:.2f}", flush=True)

    def work(job):
        s, model, style = job
        cost, text, raw, reply = 0.0, None, None, {}
        for attempt in range(1, TRIES + 1):
            if not budget.open():
                break
            reply = call(proxy, model, STYLES[style].format(**s))
            spent = sum((reply["usage"].get("cost") or {}).values()) / 1e9
            cost += spent
            budget.add(spent)
            raw = reply["choices"][0]["message"].get("content") or ""
            text = passage(raw)
            if text:
                break
        if raw is not None:
            with lock, open(PATH, "a", encoding="utf8") as f:
                f.write(json.dumps(dict(id=s["id"], genre=s["genre"], model=model, served_model=reply.get("model"), style=style, date=time.strftime("%Y-%m-%d"),
                                        attempts=attempt, cost=cost, raw=raw, machine=text), ensure_ascii=False) + "\n")

    failed = collections.defaultdict(list)
    with ThreadPoolExecutor(20) as pool:
        for job, future in [(j, pool.submit(work, j)) for j in todo]:
            try:
                future.result()
            except Exception as e:  # one failing model must not stop the others
                failed[job[1]].append(str(e)[:300])
    for model, errors in failed.items():
        print("FAILED", model, len(errors), errors[0])
    print(f"spent ${budget.spent:.3f}", "" if budget.open() else "- cost limit reached")


def base():
    """Usable passages that keep to the spelling asked for."""
    for r in rows():
        if r["machine"]:
            t = standardize(r["machine"])
            if share(t) >= 0.12 if r["style"] == "informal" else share(t) <= 0.01:
                yield dict(cls="machine", part="informal", group=r["genre"], id=r["id"], host="", model=r["model"], style=r["style"], text=t)


def check():
    R, kept = rows(), collections.Counter((r["model"], r["style"]) for r in base())
    for m in MODELS:
        for s in STYLES:
            x = [r for r in R if (r["model"], r["style"]) == (m, s)]
            if x:
                print(f"{m:40} {s:14} replies {len(x)}, usable {sum(bool(r['machine']) for r in x)}, right spelling {kept[m, s]}, ${sum(r['cost'] for r in x) / len(x):.4f} each")
    names = [(r["id"], r["model"], r["style"]) for r in R if r["machine"]]
    assert len(names) == len(set(names)), "a passage was made twice"
    print("total $%.2f" % sum(r["cost"] for r in R), "words that repeat in openings:", collections.Counter(" ".join(r["machine"].split()[:2]) for r in R if r["machine"]).most_common(6))
    step = max(1, len(R) // 6)
    for r in R[::step][:6]:
        print("\n##", r["id"], r["model"], r["style"], "\n", (r["machine"] or "UNUSABLE " + r["raw"])[:420])


def texts():
    restored = {r["source"]: r["text"] for r in map(json.loads, open(RESTORED, encoding="utf8"))}
    for r in base():
        t = r.pop("text")
        for spelling, x in (dict(standard=t, folded=strip(t)) if r["style"] == "informal" else dict(typed=t)).items():
            yield dict(r, key=f"machine|{r['id']}|{r['model']}|{r['style']}|{spelling}", spelling=spelling), x
        yield dict(r, key=f"machine|{r['id']}|{r['model']}|{r['style']}|restored", spelling="restored"), restored[strip(t)]


def analyze():
    import numpy as np
    from sklearn.metrics import roc_auc_score
    from analyze import DRAWS, Cell, threshold
    from human_passages import is_ad
    from paper_results import FOLDALL, KEY
    from review_analyses import load
    out = {}
    for name in [*KEY, *FOLDALL, "binoculars_gemma-4-E2B_start"]:
        main_runs, runs, rng = load("results/gemma" if "gemma" in name else "results/main", name), load("results/informal", name), np.random.default_rng(23)
        assert len(main_runs) == len(runs) and len({frozenset(r) for r in runs}) == 1, name

        def weights(clusters):
            names = sorted(set(clusters))
            w = np.c_[np.ones(len(names)), rng.multinomial(len(names), np.full(len(names), 1 / len(names)), DRAWS).T]
            place = {c: i for i, c in enumerate(names)}
            return w[[place[c] for c in clusters]]

        host, limits = (lambda r: r["host"]), {}
        for t, spelling, natural in (("standard", "standard", False), ("own", "folded", False), ("natcal", "typed", True)):
            c = Cell(main_runs, lambda r: r["cls"] == "human" and r["part"] == "calibration" and (r["group"] == "natural") == natural, spelling, host)
            w = weights(c.cluster)
            limits[t] = np.array([[threshold(s, w[:, d], 0.95) for d in range(DRAWS + 1)] for s in c.score])
        ad = lambda r: is_ad(r["host"])
        sets, res, size = {}, {}, {}
        for genre in ("all", "ads", "posts"):
            for style in ("informal", "informalplain"):
                for spelling in ("standard", "folded", "restored") if style == "informal" else ("typed", "restored"):
                    sets[f"{genre}.{style}.{spelling}"] = Cell(runs, lambda r: r["style"] == style and genre in ("all", r["group"]), spelling, lambda r: r["id"])
            sets[f"{genre}.natural.typed"] = Cell(main_runs, lambda r: r["cls"] == "human" and r["part"] == "test" and r["group"] == "natural" and (genre == "all" or ad(r) == (genre == "ads")), "typed", host)
        drawn = {}
        for key, c in sets.items():
            size[key] = [len(c.cluster), len(set(c.cluster))]
            family = key.rsplit(".", 1)[0]
            if family not in drawn:  # the same subjects are drawn for all spellings
                drawn[family] = weights(c.cluster)
            for t, limit in limits.items():
                above = np.mean([(s[:, None] > x[None]) for s, x in zip(c.score, limit)], axis=0)
                x = (above * drawn[family]).sum(0) / drawn[family].sum(0)
                res[f"{key}.{t}"] = [round(float(v), 4) for v in (x[0], *np.quantile(x[1:], [0.025, 0.975]))]
        auroc = {}
        for genre in ("all", "ads", "posts"):
            for m in ("informal.folded", "informalplain.typed"):
                pairs = zip(sets[f"{genre}.{m}"].score, sets[f"{genre}.natural.typed"].score)
                auroc[f"{genre}.{m}"] = round(float(np.mean([roc_auc_score([1] * len(a) + [0] * len(b), [*a, *b]) for a, b in pairs])), 3)
        out[name] = dict(rates=res, size=size, auroc=auroc)
        show = ("informal.standard.standard", "informal.folded.standard", "informal.folded.own", "informal.folded.natcal", "informal.restored.standard", "informalplain.typed.standard", "informalplain.restored.standard")
        print(f"{name:50}", "  ".join(f"{100 * res['all.' + k][0]:.1f}" for k in show), auroc["all.informal.folded"], flush=True)
    print(size)
    (ROOT / "results/informal.json").write_text(json.dumps(out, indent=1))


def main(what, *rest):
    if what == "generate":
        return generate(*rest)
    if what == "check":
        return check()
    if what == "analyze":
        return analyze()
    if what == "restore":
        import restore
        restore.RESTORED, restore.base = RESTORED, base
        return restore.main()
    SCORES.mkdir(exist_ok=True)
    if what == "score":
        import score
        score.items, score.OUT = texts, SCORES
        return score.main(*rest)
    if what == "gemma":  # observer, then performer in a second process, since the first keeps memory; the scratch folder holds the states of the first
        import gemma
        gemma.items, gemma.OUT = texts, SCORES
        return gemma.main(rest[0], "google/gemma-4-E2B", "google/gemma-4-E2B-it", "start", rest[1])
    if what == "surface":
        import train_surface
        train_surface.items, train_surface.OUT = texts, SCORES
        return train_surface.main()
    import train_detector
    train_detector.items, train_detector.OUT = texts, SCORES
    for folder in sorted((ROOT / "checkpoints").glob("trained_*")):
        _, name, spelling, seed = folder.name.split("_")
        train_detector.main(name, spelling, seed)  # the folder exists, so nothing is trained


if __name__ == "__main__":
    main(*sys.argv[1:])
