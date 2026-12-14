import argparse
import json
import os
import subprocess
import time
import numpy as np
import redis

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
RAW_DIR = os.path.join(BASE_DIR, "results", "raw")

REDIS_HOST = "localhost"
REDIS_PORT = 6379
CONTAINER_NAME = "redis-bench"
INDEX_NAME = "idx:docs"
VECTOR_DIM = 128
TOP_K = 10
BATCH_SIZE = 1000
AGG_REPEATS = 200

# Parameter HNSW standar agar setara dengan SurrealDB
HNSW_M = 16
HNSW_EF_CONSTRUCTION = 200
HNSW_EF_RUNTIME = 100


def parse_ft_info(raw_info) -> dict:
    if isinstance(raw_info, dict):
        return {
            (k.decode() if isinstance(k, bytes) else k): (
                v.decode() if isinstance(v, bytes) else v
            )
            for k, v in raw_info.items()
        }
    parsed = {}
    for i in range(0, len(raw_info), 2):
        k = raw_info[i].decode() if isinstance(raw_info[i], bytes) else str(raw_info[i])
        v = raw_info[i + 1]
        if isinstance(v, bytes):
            v = v.decode()
        parsed[k] = v
    return parsed


def extract_search_ids(res, top_k: int) -> list[str]:
    pred_ids = []
    if isinstance(res, dict):
        # Format RESP3 (default pada Redis 8)
        items = res.get(b"results") or res.get("results") or []
        for item in items[:top_k]:
            if isinstance(item, dict):
                raw_key = item.get(b"id") or item.get("id")
            else:
                raw_key = item
            if raw_key is not None:
                key_str = raw_key.decode() if isinstance(raw_key, bytes) else str(raw_key)
                pred_ids.append(key_str.removeprefix("doc:"))
    elif isinstance(res, (list, tuple)):
        # Format RESP2 fallback
        for raw_key in res[1 : 1 + top_k]:
            key_str = raw_key.decode() if isinstance(raw_key, bytes) else str(raw_key)
            pred_ids.append(key_str.removeprefix("doc:"))
    return pred_ids


def compute_latency_stats(latencies_ms: list[float]) -> dict:
    arr = np.array(latencies_ms, dtype=np.float64)
    total_sec = float(np.sum(arr) / 1000.0)
    throughput = float(len(arr) / total_sec) if total_sec > 0 else 0.0
    return {
        "throughput_ops_sec": round(throughput, 2),
        "mean_ms": round(float(np.mean(arr)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "p99_ms": round(float(np.percentile(arr, 99)), 4),
    }


def load_dataset():
    print("Memuat dataset 100.000 record dari folder data/...")
    docs = []
    with open(os.path.join(DATA_DIR, "documents_100k.jsonl"), "r", encoding="utf-8") as f:
        for line in f:
            docs.append(json.loads(line))

    embeddings = np.load(os.path.join(DATA_DIR, "embeddings_100k.npy")).astype(np.float32)
    queries = np.load(os.path.join(DATA_DIR, "queries_100.npy")).astype(np.float32)

    with open(os.path.join(DATA_DIR, "ground_truth_top10.json"), "r", encoding="utf-8") as f:
        ground_truth = json.load(f)

    with open(os.path.join(DATA_DIR, "benchmark_samples.json"), "r", encoding="utf-8") as f:
        samples = json.load(f)

    return docs, embeddings, queries, ground_truth, samples


def reset_database(r: redis.Redis):
    r.flushall()
    try:
        r.execute_command("MEMORY", "PURGE")
    except redis.exceptions.ResponseError:
        pass


def create_vector_index(r: redis.Redis):
    r.execute_command(
        "FT.CREATE", INDEX_NAME,
        "ON", "HASH",
        "PREFIX", "1", "doc:",
        "SCHEMA",
        "category", "TAG",
        "faculty", "TAG",
        "year", "NUMERIC", "SORTABLE",
        "view_count", "NUMERIC", "SORTABLE",
        "embedding", "VECTOR", "HNSW", "12",
        "TYPE", "FLOAT32",
        "DIM", str(VECTOR_DIM),
        "DISTANCE_METRIC", "COSINE",
        "M", str(HNSW_M),
        "EF_CONSTRUCTION", str(HNSW_EF_CONSTRUCTION),
        "EF_RUNTIME", str(HNSW_EF_RUNTIME),
    )


def wait_for_indexing(r: redis.Redis):
    while True:
        info = parse_ft_info(r.execute_command("FT.INFO", INDEX_NAME))
        if str(info.get("indexing", "0")) == "0":
            break
        time.sleep(0.05)


def bench_bulk_insert(r: redis.Redis, docs: list[dict], embeddings: np.ndarray) -> dict:
    t0 = time.perf_counter()
    create_vector_index(r)

    total = len(docs)
    for start in range(0, total, BATCH_SIZE):
        end = min(start + BATCH_SIZE, total)
        pipe = r.pipeline(transaction=False)
        for i in range(start, end):
            doc = docs[i]
            mapping = {
                "id": doc["id"],
                "title": doc["title"],
                "category": doc["category"],
                "faculty": doc["faculty"],
                "year": doc["year"],
                "view_count": doc["view_count"],
                "content": doc["content"],
                "embedding": embeddings[i].tobytes(),
            }
            pipe.hset(f"doc:{doc['id']}", mapping=mapping)
        pipe.execute()

    wait_for_indexing(r)
    total_sec = time.perf_counter() - t0
    throughput = total / total_sec
    return {
        "total_sec": round(float(total_sec), 4),
        "throughput_ops_sec": round(float(throughput), 2),
    }


def bench_read_by_key(r: redis.Redis, read_ids: list[str]) -> dict:
    # Warm-up 50 operasi
    for doc_id in read_ids[:50]:
        r.hgetall(f"doc:{doc_id}")

    latencies_ms = []
    for doc_id in read_ids:
        t0 = time.perf_counter()
        _ = r.hgetall(f"doc:{doc_id}")
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    return compute_latency_stats(latencies_ms)


def bench_filter_aggregation(r: redis.Redis) -> dict:
    cmd = [
        "FT.AGGREGATE", INDEX_NAME,
        "@faculty:{FITE} @year:[2024 2026]",
        "GROUPBY", "1", "@category",
        "REDUCE", "COUNT", "0", "AS", "total_docs",
        "REDUCE", "AVG", "1", "@view_count", "AS", "avg_views",
        "SORTBY", "2", "@total_docs", "DESC",
    ]

    # Warm-up 10 kali
    for _ in range(10):
        r.execute_command(*cmd)

    latencies_ms = []
    for _ in range(AGG_REPEATS):
        t0 = time.perf_counter()
        _ = r.execute_command(*cmd)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    return compute_latency_stats(latencies_ms)


def bench_update(r: redis.Redis, update_ids: list[str]) -> dict:
    latencies_ms = []
    for idx, doc_id in enumerate(update_ids):
        t0 = time.perf_counter()
        r.hset(f"doc:{doc_id}", "view_count", 9000 + idx)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    return compute_latency_stats(latencies_ms)


def bench_vector_search(
    r: redis.Redis, queries: np.ndarray, ground_truth: list[list[str]]
) -> dict:
    knn_query = (
        f"*=>[KNN {TOP_K} @embedding $vec EF_RUNTIME {HNSW_EF_RUNTIME} AS vector_score]"
    )

    # Warm-up 5 query
    for qi in range(5):
        r.execute_command(
            "FT.SEARCH", INDEX_NAME,
            knn_query,
            "PARAMS", "2", "vec", queries[qi].tobytes(),
            "NOCONTENT",
            "SORTBY", "vector_score", "ASC",
            "DIALECT", "2",
        )

    latencies_ms = []
    recalls = []

    for qi in range(len(queries)):
        q_bytes = queries[qi].tobytes()
        t0 = time.perf_counter()
        res = r.execute_command(
            "FT.SEARCH", INDEX_NAME,
            knn_query,
            "PARAMS", "2", "vec", q_bytes,
            "NOCONTENT",
            "SORTBY", "vector_score", "ASC",
            "DIALECT", "2",
        )
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        pred_ids = extract_search_ids(res, TOP_K)
        if not pred_ids and qi == 0:
            raise RuntimeError(f"Format respons FT.SEARCH tidak dikenali: {type(res)} -> {res}")

        gt_set = set(ground_truth[qi])
        hits = len(set(pred_ids) & gt_set)
        recalls.append(hits / float(TOP_K))

    stats = compute_latency_stats(latencies_ms)
    stats["recall_at_10"] = round(float(np.mean(recalls)), 4)
    return stats


def docker_mem_mb(container_name: str) -> float:
    """Ambil penggunaan RAM kontainer lewat `docker stats` (MiB/MB) agar setara dengan SurrealDB."""
    out = subprocess.check_output(
        ["docker", "stats", container_name, "--no-stream", "--format", "{{.MemUsage}}"],
        stderr=subprocess.DEVNULL,
        text=True,
    ).split("/")[0].strip()

    units = [
        ("GiB", 1024.0),
        ("MiB", 1.0),
        ("KiB", 1.0 / 1024.0),
        ("GB", 1000.0 * 1000.0 * 1000.0 / (1024.0 * 1024.0)),
        ("MB", 1000.0 * 1000.0 / (1024.0 * 1024.0)),
        ("kB", 1000.0 / (1024.0 * 1024.0)),
        ("B", 1.0 / (1024.0 * 1024.0)),
    ]
    for unit, factor in units:
        if out.endswith(unit):
            return round(float(out[: -len(unit)].strip()) * factor, 2)
    raise ValueError(f"Format memori docker stats tidak dikenali: {out}")


def measure_resources(r: redis.Redis) -> dict:
    # Simpan snapshot RDB ke disk agar ukuran penyimpanan terukur akurat
    r.save()

    used_memory_mb = r.info("memory")["used_memory"] / (1024.0 * 1024.0)
    memory_mb = docker_mem_mb(CONTAINER_NAME)
    print(f"        -> Redis INFO used_memory: {used_memory_mb:.2f} MB (docker stats: {memory_mb:.2f} MiB)")

    storage_mb = 0.0
    try:
        out = subprocess.check_output(
            ["docker", "exec", CONTAINER_NAME, "du", "-sb", "/data"],
            stderr=subprocess.DEVNULL,
        ).decode()
        size_bytes = int(out.split()[0])
        storage_mb = size_bytes / (1024.0 * 1024.0)
    except Exception:
        storage_mb = 0.0

    return {
        "memory_mb": memory_mb,
        "storage_mb": round(float(storage_mb), 2),
    }


def run_single_benchmark(
    r: redis.Redis,
    run_id: int,
    docs: list[dict],
    embeddings: np.ndarray,
    queries: np.ndarray,
    ground_truth: list[list[str]],
    samples: dict,
) -> dict:
    print(f"\n=== Menjalankan Benchmark Redis — Run #{run_id} ===")
    reset_database(r)
    raw_ver = r.info("server").get("redis_version", "unknown")
    server_version = raw_ver.decode() if isinstance(raw_ver, bytes) else str(raw_ver)

    print("  [1/5] Bulk Insert 100.000 record + HNSW Indexing...")
    m_insert = bench_bulk_insert(r, docs, embeddings)
    print(f"        -> {m_insert['total_sec']}s ({m_insert['throughput_ops_sec']} ops/s)")

    print("  [2/5] Read by Key (1.000 operasi)...")
    m_read = bench_read_by_key(r, samples["read_ids"])
    print(f"        -> mean={m_read['mean_ms']}ms, p95={m_read['p95_ms']}ms, p99={m_read['p99_ms']}ms")

    print("  [3/5] Filter & Aggregation (200 operasi)...")
    m_agg = bench_filter_aggregation(r)
    print(f"        -> mean={m_agg['mean_ms']}ms, p95={m_agg['p95_ms']}ms, p99={m_agg['p99_ms']}ms")

    print("  [4/5] Update (1.000 operasi)...")
    m_update = bench_update(r, samples["update_ids"])
    print(f"        -> mean={m_update['mean_ms']}ms, p95={m_update['p95_ms']}ms, p99={m_update['p99_ms']}ms")

    print("  [5/5] Vector Similarity Search Top-10 (100 query)...")
    m_vec = bench_vector_search(r, queries, ground_truth)
    print(
        f"        -> mean={m_vec['mean_ms']}ms, p95={m_vec['p95_ms']}ms, "
        f"Recall@10={m_vec['recall_at_10']}"
    )

    print("  [*] Mengukur penggunaan memori & penyimpanan...")
    resources = measure_resources(r)
    print(f"        -> RAM={resources['memory_mb']} MB, Storage={resources['storage_mb']} MB")

    result = {
        "database": "redis",
        "version": server_version,
        "run_id": run_id,
        "metrics": {
            "bulk_insert_100k": m_insert,
            "read_by_key_1k": m_read,
            "filter_aggregation": m_agg,
            "update_1k": m_update,
            "vector_search_top10": m_vec,
        },
        "resources": resources,
    }

    os.makedirs(RAW_DIR, exist_ok=True)
    out_file = os.path.join(RAW_DIR, f"redis_run{run_id}.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(f"  [OK] Hasil tersimpan di: {out_file}")
    return result


def main():
    parser = argparse.ArgumentParser(description="Benchmark Redis 8 untuk Kebutuhan AI")
    parser.add_argument("--runs", type=int, default=1, help="Jumlah repetisi pengujian (default: 1)")
    parser.add_argument("--start-id", type=int, default=1, help="Nomor run awal (default: 1)")
    args = parser.parse_args()

    r = redis.Redis(host=REDIS_HOST, port=REDIS_PORT, decode_responses=False)
    if not r.ping():
        raise RuntimeError("Gagal terhubung ke Redis di localhost:6379")

    docs, embeddings, queries, ground_truth, samples = load_dataset()

    for i in range(args.runs):
        current_run = args.start_id + i
        run_single_benchmark(r, current_run, docs, embeddings, queries, ground_truth, samples)


if __name__ == "__main__":
    main()