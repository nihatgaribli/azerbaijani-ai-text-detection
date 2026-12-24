"""Phase 3, step 1: download the Azerbaijani part of FineWeb2 one file at a time, keep what the study may need, delete the file.

Kept, all crawled before 30 Nov 2022 and at least 50 words long:
  folded   - every document, any site, in which under 5% of the letters are special letters (standard text has about 20%). Deliberately
             broad; the final definition of naturally folded text is applied later, without downloading again.
  standard - from .az hosts and known outlets (see pilot_human.py), a 4% sample chosen by a hash of the record id.

Usage: python src/human_filter.py            all three files
       python src/human_filter.py <parquet>  one local file, which is kept (for testing)
"""
import collections
import hashlib
import json
import re
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from urllib.parse import urlparse

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
OUT, RAW = ROOT / "data/human", ROOT / "data/raw/fineweb2"
REPO, REVISION = "HuggingFaceFW/fineweb-2", "af9c13333eb981300149d5ca60a8e9d659b276b9"
FILES = [f"data/azj_Latn/train/{i:03d}_00000.parquet" for i in range(3)]
CUTOFF, MIN_WORDS, FOLDED_MAX, SAMPLE = "2022-11-30", 50, 0.05, 0.04
SPECIAL = "əışçğöüƏİŞÇĞÖÜ"
OTHER_HOSTS = {"azadliq.org", "amerikaninsesi.org", "az.wikipedia.org", "musavat.com", "azxeber.com"}
COMMON = set("ve ucun ile deyil var men sen biz onun kimi nece indi yox edir idi sonra daha cox bele olan oldu eger menim senin olur "
             "haqqinda azerbaycan bu bir de da o ki hem her qeder gore ya".split())
TO_ASCII = str.maketrans("əışçğöüƏİŞÇĞÖÜ", "eiscgouEISCGOU")
COLUMNS = ["id", "url", "date", "dump", "text", "language_score", "minhash_cluster_size"]
SCHEMA = pa.schema([("kind", pa.string()), ("host", pa.string()), ("trusted", pa.bool_()), ("special_share", pa.float64()),
                    ("id", pa.string()), ("url", pa.string()), ("date", pa.string()), ("dump", pa.string()), ("text", pa.string()),
                    ("language_score", pa.float64()), ("minhash_cluster_size", pa.int64())])


def host_of(url):
    host = urlparse(url).hostname or ""
    for prefix in ("www.", "m."):
        host = host.removeprefix(prefix)
    return host


def trusted(host):
    return host.endswith(".az") or host in OTHER_HOSTS


def in_sample(record_id):
    return int(hashlib.md5(record_id.encode()).hexdigest()[:8], 16) < SAMPLE * 16**8


def azerbaijani_latin(text):
    """Latin letters with common Azerbaijani words, compared without the special letters."""
    letters = [c for c in text if c.isalpha()]
    if sum(ord(c) < 0x250 or c in "əƏ" for c in letters) < 0.9 * len(letters):
        return False
    words = re.findall(r"[a-z]+", text.translate(TO_ASCII).lower())
    return sum(w in COMMON for w in words) >= 0.04 * len(words)


def scan(job):
    path, groups = job
    count, rows, file = collections.Counter(), [], pq.ParquetFile(path)
    for group in groups:
        for r in file.read_row_group(group, columns=COLUMNS).to_pylist():
            count["documents"] += 1
            if r["date"] >= CUTOFF:
                continue
            count["before cut-off"] += 1
            text = r["text"]
            special = sum(map(text.count, SPECIAL))
            maybe_folded = special < FOLDED_MAX * len(text)  # cheap bound: letters <= characters
            host = host_of(r["url"])
            ok = trusted(host)
            count["before cut-off, trusted site"] += ok
            sampled = ok and in_sample(r["id"])
            if not (maybe_folded or sampled) or len(text.split()) < MIN_WORDS:
                continue
            share = special / max(1, sum(map(str.isalpha, text)))
            if share < FOLDED_MAX:
                if not azerbaijani_latin(text):
                    continue
                kind = "folded"
            elif sampled:
                kind = "standard"
            else:
                continue
            count[kind] += 1
            rows.append(dict({k: r[k] for k in COLUMNS}, kind=kind, host=host, trusted=ok, special_share=share))
    return count, rows


def process(path, name):
    t0, n = time.time(), pq.ParquetFile(path).num_row_groups
    jobs = [(str(path), range(a, min(a + 25, n))) for a in range(0, n, 25)]
    total, tmp = collections.Counter(), OUT / f"{name}.tmp"
    with ProcessPoolExecutor(8) as pool, pq.ParquetWriter(tmp, SCHEMA, compression="zstd") as writer:
        for k, (count, rows) in enumerate(pool.map(scan, jobs), 1):
            total += count
            if rows:
                writer.write_table(pa.Table.from_pylist(rows, schema=SCHEMA))
            if k % 20 == 0:
                print(f"  {k} of {len(jobs)} parts, {time.time() - t0:.0f} s", flush=True)
    assert total["documents"] == pq.ParquetFile(path).metadata.num_rows
    assert pq.ParquetFile(tmp).metadata.num_rows == total["folded"] + total["standard"]
    tmp.replace(OUT / f"{name}.parquet")
    (OUT / f"{name}.json").write_text(json.dumps(total, indent=1))
    print(name, dict(total), f"{time.time() - t0:.0f} s", flush=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if len(sys.argv) > 1:
        return process(Path(sys.argv[1]), "test_split")
    from huggingface_hub import hf_hub_download
    for remote in FILES:
        name = "train_" + Path(remote).stem
        if (OUT / f"{name}.json").exists():
            continue
        assert shutil.disk_usage(ROOT).free > 12e9, "less than 12 GB free"
        t0 = time.time()
        path = Path(hf_hub_download(REPO, remote, repo_type="dataset", revision=REVISION, local_dir=RAW))
        print("downloaded", name, f"{path.stat().st_size / 1e9:.2f} GB {time.time() - t0:.0f} s", flush=True)
        process(path, name)
        path.unlink()  # our own download; it can be fetched again from the pinned revision


if __name__ == "__main__":
    main()
