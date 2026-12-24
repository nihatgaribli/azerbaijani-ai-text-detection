"""Pilot, step 2: one machine passage per human topic, half from each local Ollama model. Can be stopped and restarted.

Usage: python src/pilot_generate.py <ollama url> [only the first n topics]
"""
import json
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pilot_human import WORDS, clean

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/pilot/machine_raw.jsonl"
MODELS = {"qwen3:8b": dict(temperature=0.7, top_p=0.8, top_k=20), "gemma3:4b": dict(temperature=1.0, top_p=0.95, top_k=64)}
PROMPT = ("Mövzu: {topic}\n\nBu mövzuda Azərbaycan dilində, xəbər və ya məqalə üslubunda ən azı 220 sözlük, üç-dörd abzaslı ətraflı mətn yaz. "
          "Yalnız mətnin özünü yaz: başlıq, siyahı, izah və qeyd əlavə etmə. Mövzu cümləsini təkrarlama.")


def generate(url, model, row, attempt):
    options = dict(MODELS[model], seed=1000 * attempt + row["id"], num_predict=1200, num_ctx=2048, repeat_penalty=1.0)
    body = dict(model=model, stream=False, options=options, messages=[dict(role="user", content=PROMPT.format(topic=row["topic"]))])
    if model.startswith("qwen3"):
        body["think"] = False
    req = urllib.request.Request(url + "/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=300))["message"]["content"]


def usable(raw, topic):
    lines = [x for x in map(clean, raw.splitlines()) if x]
    while lines and (not re.search(r"[.!?…:][\"')]*$", lines[0]) or lines[0].startswith("Mövzu")):
        lines.pop(0)  # title or label; human titles went into the topic
    text = clean(" ".join(lines).replace(topic, " "))  # the topic line belongs to the human author
    return text if len(text.split()) >= WORDS else None


def main(url, first=10**9):
    rows = [json.loads(x) for x in open(ROOT / "data/pilot/human.jsonl", encoding="utf8")]
    done = {r["id"] for r in map(json.loads, open(OUT, encoding="utf8")) if r["machine"]} if OUT.exists() else set()
    for k, model in enumerate(MODELS):
        todo, t0 = [r for r in rows if r["id"] < int(first) and r["id"] % 2 == k and r["id"] not in done], time.time()

        def work(row):
            for attempt in range(1, 9):
                raw = generate(url, model, row, attempt)
                text = usable(raw, row["topic"])
                if text:
                    break
            return dict(id=row["id"], model=model, attempts=attempt, raw=raw, machine=" ".join(text.split()[:WORDS]) if text else None)

        with ThreadPoolExecutor(4) as pool, open(OUT, "a", encoding="utf8") as f:
            for n, r in enumerate(pool.map(work, todo), 1):
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                f.flush()
                if n % 20 == 0:
                    print(model, n, "of", len(todo), round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
