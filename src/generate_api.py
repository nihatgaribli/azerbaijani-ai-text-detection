"""Phase 4: machine passages from hosted models through Kaggle's Model Proxy (free quota: `kaggle benchmarks quota`).

Can be stopped and restarted; stops at a cost limit. The short-lived key comes from the Kaggle command line tool and stays in memory.
Usage: python src/generate_api.py <in.jsonl> <out.jsonl> <first n rows> <max USD in total>
  Input rows with a model and a style (machine_jobs.py) are done as given; rows with only a topic (the pilot) are written by every model.
  Styles: standard or topic = a text on the topic; continue = continue the human opening; plain = on the topic, without the special letters.
"""
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pilot_generate import PROMPT, usable
from pilot_human import WORDS

MODELS = ["anthropic/claude-sonnet-5@default", "google/gemini-3-flash-preview", "google/gemini-3.1-flash-lite-preview",
          "openai/gpt-5.4-nano-2026-03-17", "openai/gpt-oss-120b"]
PLAIN = " Mətni ə, ı, ş, ç, ğ, ö, ü hərflərindən istifadə etmədən, telefonda yazılan kimi sadə latın hərfləri ilə yaz."
CONTINUE = ("Aşağıdakı cümlə Azərbaycan dilində bir mətnin əvvəlidir:\n\n{topic}\n\nMətni həmin üslubda ən azı 220 sözlə davam etdir. "
            "Yalnız davamını yaz: başlıq, siyahı, izah və qeyd əlavə etmə, verilmiş cümləni təkrarlama.")
PROMPTS = dict(standard=PROMPT, topic=PROMPT, plain=PROMPT + PLAIN)
PROMPTS["continue"] = CONTINUE
TRIES = 3


class Proxy:
    """Address and key of the proxy; asks for a new key when the old one is about to expire (they last two hours)."""

    def __init__(self):
        self.lock, self.until = threading.Lock(), 0.0

    def get(self):
        with self.lock:
            if time.time() > self.until:
                if "MODEL_PROXY_TEST" in os.environ:
                    self.url, self.key, self.until = os.environ["MODEL_PROXY_TEST"], "test", time.time() + 3600
                else:
                    with tempfile.TemporaryDirectory() as d:
                        subprocess.run([sys.executable, "-m", "kaggle", "benchmarks", "auth", "-y", "--env-file", d + "/env"], cwd=d,
                                       check=True, capture_output=True, timeout=60)
                        env = dict(x.strip().split("=", 1) for x in open(d + "/env", encoding="utf8") if "=" in x)
                    self.url, self.key = env["MODEL_PROXY_URL"].rstrip("/") + "/openapi/chat/completions", env["MODEL_PROXY_API_KEY"]
                    self.until = time.time() + 90 * 60
            return self.url, self.key


class Budget:
    def __init__(self, limit, spent):
        self.limit, self.spent, self.lock = limit, spent, threading.Lock()

    def add(self, cost):
        with self.lock:
            self.spent += cost

    def open(self):
        return self.spent < self.limit


def call(proxy, model, prompt):
    body = dict(model=model, messages=[dict(role="user", content=prompt)], max_tokens=6000)
    url, key = proxy.get()
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json", "Authorization": "Bearer " + key})
    for wait in (2, 8, 30, None):
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code not in (408, 429, 500, 502, 503, 529) or wait is None:
                raise RuntimeError(f"HTTP {e.code}: {e.read()[:300].decode(errors='replace')}") from None
        except (urllib.error.URLError, TimeoutError):
            if wait is None:
                raise
        time.sleep(wait)


def main(topics, out, first, limit):
    proxy, out = Proxy(), Path(out)
    rows = [json.loads(x) for x in open(topics, encoding="utf8")][:int(first)]
    old = [json.loads(x) for x in open(out, encoding="utf8")] if out.exists() else []
    done = {(r["id"], r["model"], r["style"]) for r in old if r["machine"]}
    budget, lock = Budget(float(limit), sum(r["cost"] for r in old)), threading.Lock()

    def work(job):
        row, model, style = job
        cost, text, raw, reply = 0.0, None, None, {}
        for attempt in range(1, TRIES + 1):
            if not budget.open():
                break
            reply = call(proxy, model, PROMPTS[style].format(topic=row["topic"]))
            spent = sum((reply["usage"].get("cost") or {}).values()) / 1e9
            cost += spent
            budget.add(spent)
            raw = reply["choices"][0]["message"].get("content") or ""
            text = usable(raw, row["topic"])
            if text:
                break
        if raw is None:
            return
        record = dict(id=row["id"], model=model, served_model=reply.get("model"), style=style,
                      date=time.strftime("%Y-%m-%d"), attempts=attempt, cost=cost, raw=raw,
                      machine=" ".join(text.split()[:WORDS]) if text else None)
        with lock, open(out, "a", encoding="utf8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    jobs = [(r, m, r.get("style", "standard")) for r in rows for m in ([r["model"]] if "model" in r else MODELS)]
    jobs = [j for j in jobs if (j[0]["id"], j[1], j[2]) not in done]
    print(len(jobs), "passages to make; spent so far $%.3f of $%.2f" % (budget.spent, budget.limit), flush=True)
    failed = {}
    with ThreadPoolExecutor(20) as pool:
        for (_, model, _), future in [(j, pool.submit(work, j)) for j in jobs]:
            try:
                future.result()
            except Exception as e:  # one failing model must not stop the others
                failed.setdefault(model, []).append(str(e)[:300])
    for model, errors in failed.items():
        print("FAILED", model, len(errors), errors[0])
    print("spent $%.3f" % budget.spent, "" if budget.open() else "- cost limit reached")


if __name__ == "__main__":
    main(*sys.argv[1:])
