"""Ingest course catalog into SurrealDB (Document + Vector HNSW + Graph RELATE) and initialize Redis Semantic Cache."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
import requests
import redis

from chatbot.dataset import load_courses
from chatbot.embedder import SemanticEmbedder, VECTOR_DIM

SURREAL_URL = "http://localhost:8000"
SURREAL_AUTH = ("root", "root")
SURREAL_NS = "chatbot"
SURREAL_DB = "advisor"
SURREAL_HDR = {
    "Accept": "application/json",
    "Surreal-NS": SURREAL_NS,
    "Surreal-DB": SURREAL_DB,
}

REDIS_HOST = "localhost"
REDIS_PORT = 6379
CACHE_INDEX = "idx:chat_cache"
CACHE_PREFIX = "chatcache:"

EMBEDDER_PATH = Path(__file__).resolve().parent / "data" / "embedder.pkl"


def _slug(text: str) -> str:
    clean = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return clean[:48] or "item"


def surreal_sql(query: str, timeout: int = 120) -> list[dict]:
    resp = requests.post(
        f"{SURREAL_URL}/sql",
        data=query.encode("utf-8"),
        headers=SURREAL_HDR,
        auth=SURREAL_AUTH,
        timeout=timeout,
    )
    resp.raise_for_status()
    out = resp.json()
    for stmt in out:
        if stmt.get("status") != "OK":
            raise RuntimeError(f"SurrealQL error: {stmt}")
    return out


def ensure_surreal_ns_db() -> None:
    resp = requests.post(
        f"{SURREAL_URL}/sql",
        data=f"DEFINE NAMESPACE IF NOT EXISTS {SURREAL_NS}; USE NS {SURREAL_NS}; DEFINE DATABASE IF NOT EXISTS {SURREAL_DB};".encode("utf-8"),
        headers={"Accept": "application/json"},
        auth=SURREAL_AUTH,
        timeout=30,
    )
    resp.raise_for_status()
    for stmt in resp.json():
        if stmt.get("status") != "OK":
            raise RuntimeError(f"Failed creating chatbot namespace/db: {stmt}")


def init_redis_cache() -> dict:
    r = redis.Redis(host=REDIS_HOST, port=REDIS_PORT, decode_responses=False)
    if not r.ping():
        raise RuntimeError("Cannot connect to Redis at localhost:6379")

    # Clear only chatbot keys (never touch benchmark doc:* keys)
    for pattern in ("chatcache:*", "chatsess:*", "chatrate:*"):
        cursor = 0
        while True:
            cursor, keys = r.scan(cursor=cursor, match=pattern, count=500)
            if keys:
                r.delete(*keys)
            if cursor == 0:
                break

    try:
        r.execute_command("FT.DROPINDEX", CACHE_INDEX)
    except redis.exceptions.ResponseError:
        pass

    r.execute_command(
        "FT.CREATE", CACHE_INDEX,
        "ON", "HASH",
        "PREFIX", "1", CACHE_PREFIX,
        "SCHEMA",
        "difficulty_filter", "TAG",
        "query_text", "TEXT",
        "embedding", "VECTOR", "HNSW", "12",
        "TYPE", "FLOAT32",
        "DIM", str(VECTOR_DIM),
        "DISTANCE_METRIC", "COSINE",
        "M", "16",
        "EF_CONSTRUCTION", "200",
        "EF_RUNTIME", "100",
    )
    return {"redis_index": CACHE_INDEX, "redis_status": "ready"}


def ingest_all() -> dict:
    t0 = time.perf_counter()
    courses, source_label = load_courses()
    print(f"[1/4] Loaded dataset: {source_label}")

    corpus_texts = [
        f"{c['title']}. Difficulty: {c['difficulty']}. University: {c['university']}. "
        f"Skills: {', '.join(c['skills'])}. {c['description']}"
        for c in courses
    ]
    embedder = SemanticEmbedder(dim=VECTOR_DIM)
    embeddings = embedder.fit_transform(corpus_texts)
    embedder.save(EMBEDDER_PATH)
    print(f"[2/4] Fitted & saved 128-dim SemanticEmbedder to {EMBEDDER_PATH}")

    print("[3/4] Seeding SurrealDB (Document + HNSW Vector + Graph RELATE)...")
    ensure_surreal_ns_db()
    surreal_sql(
        "REMOVE TABLE IF EXISTS teaches; "
        "REMOVE TABLE IF EXISTS offers; "
        "REMOVE TABLE IF EXISTS requires; "
        "REMOVE TABLE IF EXISTS skill; "
        "REMOVE TABLE IF EXISTS university; "
        "REMOVE TABLE IF EXISTS course; "
        "REMOVE TABLE IF EXISTS chat_log; "
        "DEFINE TABLE course; "
        "DEFINE TABLE skill; "
        "DEFINE TABLE university; "
        "DEFINE TABLE teaches TYPE RELATION FROM course TO skill; "
        "DEFINE TABLE offers TYPE RELATION FROM university TO course; "
        "DEFINE TABLE requires TYPE RELATION FROM course TO course; "
        "DEFINE TABLE chat_log; "
        "DEFINE INDEX idx_course_diff ON course FIELDS difficulty; "
        f"DEFINE INDEX idx_course_emb ON course FIELDS embedding HNSW DIMENSION {VECTOR_DIM} DIST COSINE TYPE F32 EFC 200 M 16;"
    )

    # Insert unique universities and skills first
    univ_map: dict[str, str] = {}
    skill_map: dict[str, str] = {}
    for c in courses:
        u = c["university"]
        if u not in univ_map:
            univ_map[u] = f"u_{_slug(u)}"
        for sk in c["skills"]:
            if sk not in skill_map:
                skill_map[sk] = f"s_{_slug(sk)}"

    univ_recs = [f"{{id: university:{uid}, name: {json.dumps(name)}}}" for name, uid in univ_map.items()]
    for i in range(0, len(univ_recs), 100):
        surreal_sql("INSERT INTO university [" + ", ".join(univ_recs[i:i + 100]) + "];")

    skill_recs = [f"{{id: skill:{sid}, name: {json.dumps(name)}}}" for name, sid in skill_map.items()]
    for i in range(0, len(skill_recs), 100):
        surreal_sql("INSERT INTO skill [" + ", ".join(skill_recs[i:i + 100]) + "];")

    # Insert courses with 128-dim embeddings in batches of 50
    for start in range(0, len(courses), 50):
        batch = courses[start:start + 50]
        batch_emb = embeddings[start:start + 50]
        recs = []
        for c, emb in zip(batch, batch_emb):
            body = json.dumps(
                {
                    "title": c["title"],
                    "university": c["university"],
                    "difficulty": c["difficulty"],
                    "rating": c["rating"],
                    "url": c["url"],
                    "description": c["description"],
                    "skill_list": c["skills"],
                    "embedding": [round(float(x), 6) for x in emb],
                },
                ensure_ascii=False,
            )
            recs.append(f"{{id: course:{c['id']}, {body[1:]}")
        surreal_sql("INSERT INTO course [" + ", ".join(recs) + "];")

    # Create Graph RELATE edges
    relate_stmts: list[str] = []
    valid_ids = {c["id"] for c in courses}
    teaches_count = 0
    offers_count = 0
    requires_count = 0

    for c in courses:
        cid = c["id"]
        uid = univ_map[c["university"]]
        relate_stmts.append(f"RELATE university:{uid}->offers->course:{cid};")
        offers_count += 1
        for sk in c["skills"]:
            sid = skill_map[sk]
            relate_stmts.append(f"RELATE course:{cid}->teaches->skill:{sid};")
            teaches_count += 1
        for pid in c.get("prerequisites", []):
            if pid in valid_ids and pid != cid:
                relate_stmts.append(f"RELATE course:{cid}->requires->course:{pid};")
                requires_count += 1

    for i in range(0, len(relate_stmts), 150):
        surreal_sql(" ".join(relate_stmts[i:i + 150]))

    # Wait briefly for HNSW index to become ready
    while True:
        info = surreal_sql("INFO FOR INDEX idx_course_emb ON course;")[0]["result"]["building"]
        if info.get("status") == "ready" and not info.get("compacting"):
            break
        time.sleep(0.2)

    print("[4/4] Initializing Redis HNSW Semantic Cache index...")
    redis_info = init_redis_cache()

    elapsed = round(time.perf_counter() - t0, 2)
    stats = {
        "source": source_label,
        "courses": len(courses),
        "universities": len(univ_map),
        "skills": len(skill_map),
        "edges_teaches": teaches_count,
        "edges_offers": offers_count,
        "edges_requires": requires_count,
        "elapsed_sec": elapsed,
        **redis_info,
    }
    print("Ingestion complete:", json.dumps(stats, indent=2))
    return stats


if __name__ == "__main__":
    ingest_all()
