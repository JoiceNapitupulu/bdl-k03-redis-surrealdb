"""
Benchmark SurrealDB v4.1.0 untuk Tugas BDL Kelompok 3.
Pemakaian: python benchmarks/bench_surrealdb.py <run_id>
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import requests

BASE = "http://localhost:8000"
AUTH = ("root", "root")
HDR = {"Accept": "application/json", "Surreal-NS": "bench", "Surreal-DB": "bench"}
CONTAINER = "surrealdb-bench"
VOLUME = "bdl-k03-redis-surrealdb_surreal_data"
VERSION = "v4.1.0"

DATA = Path("data")
OUT = Path("results/raw")
RUN_ID = int(sys.argv[1]) if len(sys.argv) > 1 else 1
N_DOCS = int(os.environ.get("N_DOCS", 100_000))
BATCH = int(os.environ.get("BATCH", 100))  # 1000 ditolak server (413)
EF = 100
TOPK = 10
WARMUP_READ = 50
WARMUP_FILTER = 10
WARMUP_VECTOR = 5
RUNS_FILTER = 200

# Indeks yang dibuat di dalam waktu bulk_insert_100k (setara FT.CREATE di Redis)
INDEX_NAMES = ["idx_embedding", "idx_faculty", "idx_year", "idx_category"]

FILTER_Q = (
    "SELECT category, count() AS n, math::mean(view_count) AS avg_views "
    "FROM document WHERE faculty = 'FITE' AND year >= 2024 AND year <= 2026 "
    "GROUP BY category;"
)


def ensure_ns_db():
    r = requests.post(
        f"{BASE}/sql",
        data=b"DEFINE NAMESPACE IF NOT EXISTS bench; USE NS bench; "
             b"DEFINE DATABASE IF NOT EXISTS bench;",
        headers={"Accept": "application/json"},
        auth=AUTH,
        timeout=60,
    )
    r.raise_for_status()
    for s in r.json():
        if s.get("status") != "OK":
            raise RuntimeError(f"Gagal membuat NS/DB: {s}")


def sql(q, timeout=600):
    r = requests.post(f"{BASE}/sql", data=q.encode("utf-8"), headers=HDR,
                      auth=AUTH, timeout=timeout)
    r.raise_for_status()
    out = r.json()
    for s in out:
        if s.get("status") != "OK":
            raise RuntimeError(f"Query gagal: {s}")
    return out


def wait_for_indexing(names, timeout=3600):
    # Tunggu semua indeks siap. Untuk indeks HNSW dicek status, compacting,
    # active, queued, dan pending. Indeks biasa tanpa field 'building' dianggap siap.
    t0 = time.perf_counter()
    for name in names:
        while True:
            out = sql(f"INFO FOR INDEX {name} ON document;")
            b = out[0]["result"].get("building")
            if b is None or (
                b.get("status") == "ready" and not b.get("compacting")
                and not b.get("active") and not b.get("queued")
                and b.get("pending", 0) == 0
            ):
                break
            if time.perf_counter() - t0 > timeout:
                raise RuntimeError(f"Indexing {name} belum selesai setelah {timeout}s: {b}")
            time.sleep(0.5)
    return time.perf_counter() - t0


def stats(times_ms):
    a = np.array(times_ms)
    total_sec = a.sum() / 1000
    return {
        "throughput_ops_sec": round(len(a) / total_sec, 2),
        "mean_ms": round(float(a.mean()), 3),
        "p95_ms": round(float(np.percentile(a, 95)), 3),
        "p99_ms": round(float(np.percentile(a, 99)), 3),
    }


def norm_id(rid):
    """'document:doc_000001' atau 'document:⟨doc_000001⟩' -> 'doc_000001'"""
    s = str(rid)
    if ":" in s:
        s = s.split(":", 1)[1]
    return s.strip("⟨⟩`")


def record_literal(doc, emb):
    fields = {k: v for k, v in doc.items() if k != "id"}
    fields["embedding"] = emb.tolist()
    body = json.dumps(fields, ensure_ascii=False)
    return f"{{id: document:{doc['id']}, {body[1:]}"


def docker_mem_mb():
    out = subprocess.run(
        ["docker", "stats", CONTAINER, "--no-stream", "--format", "{{.MemUsage}}"],
        capture_output=True, text=True, check=True,
    ).stdout.split("/")[0].strip()
    units = {"KiB": 1 / 1024, "MiB": 1, "GiB": 1024}
    for u, f in units.items():
        if out.endswith(u):
            return round(float(out[: -len(u)]) * f, 2)
    raise ValueError(f"Format memori tidak dikenali: {out}")


def storage_mb():
    try:
        out = subprocess.run(
            ["docker", "run", "--rm", "-v", f"{VOLUME}:/data", "alpine",
             "du", "-sm", "/data"],
            capture_output=True, text=True, check=True,
        ).stdout.split()[0]
        return float(out)
    except Exception as e:
        print(f"[warn] gagal ukur storage: {e}")
        return 0.0


def main():
    ensure_ns_db()

    docs = []
    with open(DATA / "documents_100k.jsonl", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= N_DOCS:
                break
            docs.append(json.loads(line))
    emb = np.load(DATA / "embeddings_100k.npy")[:len(docs)]
    samples = json.load(open(DATA / "benchmark_samples.json", encoding="utf-8"))
    queries = np.load(DATA / "queries_100.npy")
    gt = json.load(open(DATA / "ground_truth_top10.json", encoding="utf-8"))

    # Reset tabel (di luar pengukuran, sama seperti flushall di Redis)
    sql("REMOVE TABLE IF EXISTS document; DEFINE TABLE document;")

    # 1. Pembuatan indeks + bulk insert + tunggu semua indeks siap (sama dengan Redis)
    t0 = time.perf_counter()
    sql("DEFINE INDEX idx_embedding ON document FIELDS embedding HNSW "
        "DIMENSION 128 DIST COSINE TYPE F32 EFC 200 M 16;")
    sql("DEFINE INDEX idx_faculty ON document FIELDS faculty;")
    sql("DEFINE INDEX idx_year ON document FIELDS year;")
    sql("DEFINE INDEX idx_category ON document FIELDS category;")
    total_batches = (len(docs) + BATCH - 1) // BATCH
    for bi, i in enumerate(range(0, len(docs), BATCH), start=1):
        tb = time.perf_counter()
        recs = [record_literal(d, e) for d, e in
                zip(docs[i:i + BATCH], emb[i:i + BATCH])]
        sql("INSERT INTO document [" + ", ".join(recs) + "];")
        if bi % 100 == 0 or bi == 1 or bi == total_batches:
            print(f"  insert batch {bi}/{total_batches} "
                  f"({time.perf_counter() - tb:.2f}s/batch)", flush=True)
    insert_sec = time.perf_counter() - t0
    print(f"  insert selesai dalam {insert_sec:.2f}s, menunggu indeks...", flush=True)
    wait_for_indexing(INDEX_NAMES)
    bulk_sec = time.perf_counter() - t0
    print(f"  semua indeks siap, total bulk+indexing {bulk_sec:.2f}s", flush=True)

    # 2. Read by ID (warm-up 50x, lalu 1.000 ID)
    for rid in samples["read_ids"][:WARMUP_READ]:
        sql(f"SELECT * FROM document:{rid};")
    read_times = []
    for rid in samples["read_ids"][:1000]:
        t = time.perf_counter()
        sql(f"SELECT * FROM document:{rid};")
        read_times.append((time.perf_counter() - t) * 1000)

    # 3. Filter & agregasi (warm-up 10x, lalu 200 kali)
    for _ in range(WARMUP_FILTER):
        sql(FILTER_Q)
    filter_times = []
    for _ in range(RUNS_FILTER):
        t = time.perf_counter()
        sql(FILTER_Q)
        filter_times.append((time.perf_counter() - t) * 1000)

    # 4. Update (1.000 ID)
    update_times = []
    for rid in samples["update_ids"][:1000]:
        t = time.perf_counter()
        sql(f"UPDATE document:{rid} SET view_count += 1;")
        update_times.append((time.perf_counter() - t) * 1000)

    # 5. Vector top-10 + recall (warm-up 5x, lalu 100 query)
    for q in queries[:WARMUP_VECTOR]:
        sql(f"SELECT id FROM document WHERE embedding <|{TOPK},{EF}|> {json.dumps([float(x) for x in q])};")
    vec_times, recalls = [], []
    for i, q in enumerate(queries):
        qlit = json.dumps([float(x) for x in q])
        t = time.perf_counter()
        res = sql(f"SELECT id FROM document WHERE embedding <|{TOPK},{EF}|> {qlit};")
        vec_times.append((time.perf_counter() - t) * 1000)
        got = [norm_id(r["id"]) for r in res[0]["result"]][:TOPK]
        recalls.append(len(set(got) & set(gt[i])) / TOPK)

    vec_stats = stats(vec_times)
    vec_stats["recall_at_10"] = round(float(np.mean(recalls)), 4)

    result = {
        "database": "surrealdb",
        "version": VERSION,
        "run_id": RUN_ID,
        "metrics": {
            "bulk_insert_100k": {
                "total_sec": round(bulk_sec, 3),
                "throughput_ops_sec": round(len(docs) / bulk_sec, 2),
            },
            "read_by_key_1k": stats(read_times),
            "filter_aggregation": stats(filter_times),
            "update_1k": stats(update_times),
            "vector_search_top10": vec_stats,
        },
        "resources": {
            "memory_mb": docker_mem_mb(),
            "storage_mb": storage_mb(),
        },
    }

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"surrealdb_run{RUN_ID}.json"
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Tersimpan: {path}")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()